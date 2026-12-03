"""Safe Responses API completion diagnostics and truncated-output rejection."""

import json
import logging
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from processing_fixtures import responses_result


@pytest.fixture(autouse=True)
def processing_only(runtime_mode):
    if runtime_mode == 'client':
        pytest.skip('LLM processing requires the tool extra')


def prompter_client(monkeypatch, responses):
    from people_gator.engines import llm
    create = Mock(side_effect=responses)
    monkeypatch.setattr(llm, 'OpenAI', Mock(return_value=NS(responses=NS(create=create))))
    return llm, create


@pytest.mark.parametrize('text', ['', '{"entities": [', '{"entities": []}'])
def test_output_token_limit_is_not_json_error_or_identically_retried(text, monkeypatch, caplog):
    response = responses_result(status='incomplete', incomplete_details=NS(reason='max_output_tokens'), output_text=text)
    llm, create = prompter_client(monkeypatch, [response])
    request = {'max_output_tokens': 1500}
    with caplog.at_level(logging.DEBUG):
        assert llm.LLMPrompter._send_request('https://example.invalid', 'secret', request, 3, None) is None
    assert create.call_count == 1
    assert request == {'max_output_tokens': 1500}
    assert 'MAX_OUTPUT_TOKENS=1500' in caplog.text
    assert 'reasoning tokens' in caplog.text
    assert 'JSONDecodeError' not in caplog.text
    assert 'secret' not in caplog.text


def test_incomplete_response_never_returns_previous_invalid_candidate(monkeypatch, caplog):
    llm, create = prompter_client(monkeypatch, [responses_result(status='completed', output_text='{"private": "sensitive"}'),
        responses_result(status='incomplete', incomplete_details=NS(reason='max_output_tokens'), output_text='')])
    assert llm.LLMPrompter._send_request('https://example.invalid', 'secret', {'max_output_tokens': 1500},
        3, {'type': 'object', 'required': ['required']}) is None
    assert create.call_count == 2
    assert 'sensitive' not in caplog.text


def test_http_json_error_has_distinct_safe_diagnostic(monkeypatch, caplog):
    llm, create = prompter_client(monkeypatch, [json.JSONDecodeError('bad', 'private response', 0)] * 2)
    assert llm.LLMPrompter._send_request('https://example.invalid', 'secret', {}, 2, None) is None
    assert create.call_count == 2
    assert 'HTTP response decoding' in caplog.text
    assert 'private response' not in caplog.text


def test_model_json_error_and_safe_token_metadata(monkeypatch, caplog):
    llm, create = prompter_client(monkeypatch, [responses_result(status='completed', output_text='private response',
        usage=NS(output_tokens=25, output_tokens_details=NS(reasoning_tokens=10)))])
    with caplog.at_level(logging.DEBUG):
        assert llm.LLMPrompter._send_request('https://example.invalid', 'secret', {}, 1, None) is None
    assert 'model output decoding' in caplog.text
    assert 'text characters=16, output tokens=25, reasoning tokens=10' in caplog.text
    assert 'private response' not in caplog.text


@pytest.mark.parametrize('incomplete_first', [False, True])
def test_complete_json_response_without_usage(monkeypatch, caplog, incomplete_first):
    responses = [responses_result(status='completed', output_text='{"entities": []}')]
    if incomplete_first:
        responses.insert(0, responses_result(status='incomplete'))
    llm, create = prompter_client(monkeypatch, responses)
    with caplog.at_level(logging.DEBUG):
        assert llm.LLMPrompter._send_request('https://example.invalid', 'secret', {}, 3, None) == {'entities': []}
    assert create.call_count == len(responses)
    assert ('returned an incomplete response; retrying' in caplog.text) == incomplete_first
    assert 'output tokens=None, reasoning tokens=None' in caplog.text


@pytest.mark.parametrize('kind', ['json', 'schema', 'transport', 'http-json', 'incomplete', 'token-limit'])
@pytest.mark.parametrize('parallel', [False, True])
def test_opt_in_failure_types_preserve_request_vs_content(kind, parallel, monkeypatch, caplog):
    from people_gator.engines import llm
    from test_llm_prompts import InlinePool
    invalid = {
        'json': responses_result(status='completed', output_text='private invalid JSON'),
        'schema': responses_result(status='completed', output_text='{"private": "data"}'),
        'transport': OSError('private transport'),
        'http-json': json.JSONDecodeError('bad', 'private HTTP', 0),
        'incomplete': responses_result(status='incomplete', incomplete_details=NS(reason='other')),
        'token-limit': responses_result(status='incomplete', incomplete_details=NS(reason='max_output_tokens')),
    }[kind]
    create = Mock(side_effect=invalid if isinstance(invalid, Exception) else None, return_value=invalid)
    monkeypatch.setattr(llm, 'OpenAI', Mock(return_value=NS(responses=NS(create=create))))
    monkeypatch.setattr(llm.multiprocessing, 'Pool', InlinePool)
    prompter = llm.LLMPrompter('https://example.invalid', 'private-key', 'mock',
        prompt_template_user='{{ entities }}', json_schema={'type': 'object', 'required': ['clusters']},
        max_attempts=2, raise_on_failure=True)
    error = llm.LLMResponseError if kind in ['json', 'schema'] else llm.LLMRequestError
    with pytest.raises(error) as caught:
        if parallel:
            prompter.process_parallel([{'entities': 'private OCR'}])
        else:
            prompter({'entities': 'private OCR'})
    assert create.call_count == (1 if kind == 'token-limit' else 2)
    assert 'private' not in str(caught.value) + caplog.text


@pytest.mark.parametrize('status', ['failed', 'cancelled', 'queued', 'in_progress', 'unknown', None])
@pytest.mark.parametrize('text', ['', '{"ok": true}'])
@pytest.mark.parametrize('strict', [False, True])
def test_noncompleted_status_is_request_failure_before_parsing(status, text, strict, monkeypatch, caplog):
    response = responses_result(status=status, output_text=text)
    llm, create = prompter_client(monkeypatch, [response, response])
    with caplog.at_level(logging.DEBUG):
        if strict:
            with pytest.raises(llm.LLMRequestError):
                llm.LLMPrompter._send_request('https://example.invalid', 'private-key', {}, 2, None,
                                             raise_on_failure=True)
        else:
            assert llm.LLMPrompter._send_request('https://example.invalid', 'private-key', {}, 2, None) is None
    assert create.call_count == 2
    assert 'non-completed response' in caplog.text
    assert 'JSONDecodeError' not in caplog.text
    assert 'text characters=' not in caplog.text
    assert 'LLM request completed' not in caplog.text
    assert 'private-key' not in caplog.text


@pytest.mark.parametrize('strict', [False, True])
def test_noncompleted_status_retries_until_completed(monkeypatch, strict):
    llm, create = prompter_client(monkeypatch, [responses_result(status='failed', output_text='{"unusable": true}'),
        responses_result(status='completed', output_text='{"ok": true}')])
    assert llm.LLMPrompter._send_request('https://example.invalid', 'private-key', {}, 2, None,
                                       raise_on_failure=strict) == {'ok': True}
    assert create.call_count == 2


@pytest.mark.parametrize('strict', [False, True])
def test_failed_status_discards_previous_invalid_content(monkeypatch, strict):
    llm, create = prompter_client(monkeypatch, [responses_result(status='completed', output_text='{"private": true}'),
        responses_result(status='failed', output_text='')])
    schema = {'type': 'object', 'required': ['ok']}
    if strict:
        with pytest.raises(llm.LLMRequestError):
            llm.LLMPrompter._send_request('https://example.invalid', 'private-key', {}, 2, schema,
                                         raise_on_failure=True)
    else:
        assert llm.LLMPrompter._send_request('https://example.invalid', 'private-key', {}, 2, schema) is None
    assert create.call_count == 2


@pytest.mark.parametrize('strict', [False, True])
def test_missing_status_is_not_completed(monkeypatch, strict):
    llm, create = prompter_client(monkeypatch, [NS(output_text='{"ok": true}')])
    if strict:
        with pytest.raises(llm.LLMRequestError):
            llm.LLMPrompter._send_request('https://example.invalid', 'private-key', {}, 1, None,
                                         raise_on_failure=True)
    else:
        assert llm.LLMPrompter._send_request('https://example.invalid', 'private-key', {}, 1, None) is None
    assert create.call_count == 1


def test_failed_status_does_not_access_output_text(monkeypatch):
    from unittest.mock import PropertyMock
    response = Mock(status='failed')
    output = PropertyMock(side_effect=AssertionError('Output must not be read'))
    type(response).output_text = output
    llm, create = prompter_client(monkeypatch, [response])
    with pytest.raises(llm.LLMRequestError):
        llm.LLMPrompter._send_request('https://example.invalid', 'private-key', {}, 1, None,
                                     raise_on_failure=True)
    output.assert_not_called()


def test_pydantic_fields_and_unknown_keys_are_safe(monkeypatch, caplog):
    from pydantic import BaseModel, ConfigDict

    class Item(BaseModel):
        item_id: int
        reason: str
        model_config = ConfigDict(extra='forbid', strict=True)

    class Response(BaseModel):
        items: list[Item]

    invalid = {'items': [{'item_id': 'private-value', 'private-key': 'private-value'}]}
    valid = {'items': [{'item_id': 3, 'reason': 'private-reason'}]}
    llm, create = prompter_client(monkeypatch, [
        responses_result(status='completed', output_text=json.dumps(value))
        for value in (invalid, valid)
    ])
    prompter = llm.LLMPrompter('https://example.invalid', 'private-token', 'mock',
                              prompt_template_user='{{ text }}')
    with caplog.at_level(logging.DEBUG):
        assert prompter.process({'text': 'private-prompt'}, response_model=Response) == Response.model_validate(valid)
    assert create.call_count == 2
    assert create.call_args_list[0] == create.call_args_list[1]
    assert 'LLM attempt 1/3: response schema validation failed (schema=Response' in caplog.text
    assert 'field=items.0.item_id, type=int_type' in caplog.text
    assert 'field=items.0.reason, type=missing' in caplog.text
    assert 'field=items.0.<unknown>, type=extra_forbidden' in caplog.text
    assert 'private-' not in caplog.text


@pytest.mark.parametrize('value, expected', [
    ({'items': [{'item_id': 'private-payload'}]}, 'field=items.0.item_id, rule=type'),
    ({'items': [{'private-key': 'private-payload'}]}, 'field=items.0.item_id, rule=required'),
    ({'items': [{'item_id': 1, 'private-key': 'private-payload'}]}, 'field=items.0, rule=additionalProperties'),
])
def test_json_schema_diagnostics_preserve_retries_and_return_value(value, expected, monkeypatch, caplog):
    schema = {'type': 'object', 'properties': {'items': {'type': 'array', 'items': {
        'type': 'object', 'properties': {'item_id': {'type': 'integer'}},
        'required': ['item_id'], 'additionalProperties': False}}}}
    llm, create = prompter_client(monkeypatch, [
        responses_result(status='completed', output_text=json.dumps(value)),
    ] * 2)
    with caplog.at_level(logging.DEBUG):
        assert llm.LLMPrompter._send_request('https://example.invalid', 'private-token', {}, 2, schema) == value
    assert create.call_count == 2
    assert 'response schema validation failed (schema=response' in caplog.text
    assert expected in caplog.text
    assert 'LLM request exhausted 2 attempts' in caplog.text
    assert 'private-' not in caplog.text
