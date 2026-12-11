"""Safe Responses API completion diagnostics and adaptive output-token retries."""

import json
import logging
import multiprocessing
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


@pytest.mark.parametrize('attempts', [0, -1, 1.5, '2', True])
def test_direct_prompter_requires_positive_integer_attempt_limit(monkeypatch, attempts):
    llm, create = prompter_client(monkeypatch, [])
    with pytest.raises(ValueError, match='MAX_ATTEMPTS must be a positive integer'):
        llm.LLMPrompter('https://example.invalid', 'secret', 'mock', max_attempts=attempts)
    create.assert_not_called()


@pytest.mark.parametrize('multiplier', [-1.0, 0.0, 1.0, float('nan'), float('inf'), float('-inf'), '1.5'])
def test_direct_prompter_requires_finite_increasing_multiplier(monkeypatch, multiplier):
    llm, create = prompter_client(monkeypatch, [])
    with pytest.raises(ValueError, match=r'OUTPUT_TOKENS_MULTIPLIER must be a finite number greater than 1\.0'):
        llm.LLMPrompter('https://example.invalid', 'secret', 'mock', output_tokens_multiplier=multiplier)
    create.assert_not_called()


def test_single_attempt_accepts_multiplier_just_above_one(monkeypatch):
    partial = responses_result(status='incomplete', incomplete_details=NS(reason='max_output_tokens'))
    llm, create = prompter_client(monkeypatch, [partial])
    prompter = llm.LLMPrompter('https://example.invalid', 'secret', 'mock',
                              max_attempts=1, output_tokens_multiplier=1.0000000000000002)
    assert prompter.process({}) is None
    create.assert_called_once()
    assert create.call_args.kwargs['max_output_tokens'] == 1000


@pytest.mark.parametrize('text', ['', '{"entities": [', '{"entities": []}'])
def test_output_token_exhaustion_uses_all_five_attempts_without_parsing_partial_output(
        text, monkeypatch, caplog):
    response = responses_result(status='incomplete', incomplete_details=NS(reason='max_output_tokens'), output_text=text)
    llm, create = prompter_client(monkeypatch, [response] * 5)
    prompter = llm.LLMPrompter('https://example.invalid', 'secret', 'mock', max_output_tokens=6000)
    with caplog.at_level(logging.INFO):
        assert prompter.process({}) is None
    assert [call.kwargs['max_output_tokens'] for call in create.call_args_list] == [
        6000, 9000, 13500, 20250, 30375]
    assert prompter.max_output_tokens == 6000
    assert 'LLM attempt 5/5 exhausted its allowance of 30375 output tokens' in caplog.text
    assert 'reasoning tokens' in caplog.text
    assert 'Increasing LLM output-token allowance from 20250 to 30375 for attempt 5/5' in caplog.text
    assert caplog.text.count('Increasing LLM output-token allowance') == 4
    assert 'LLM request exhausted 5 attempts' in caplog.text
    assert 'JSONDecodeError' not in caplog.text
    assert 'secret' not in caplog.text


@pytest.mark.parametrize('failure_fields', [
    pytest.param(None, id='transport'),
    pytest.param({'status': 'failed', 'incomplete_details': NS(reason='max_output_tokens')}, id='failed-status'),
    pytest.param({'status': 'incomplete', 'incomplete_details': NS(reason='other')}, id='other-incomplete-status'),
    pytest.param({'status': 'completed', 'output_text': 'private invalid JSON'}, id='json'),
    pytest.param({'status': 'completed', 'output_text': '{"private": "invalid schema"}'}, id='schema'),
])
def test_other_failures_preserve_current_allowance_and_next_request_restarts(
        failure_fields, monkeypatch, caplog):
    failure = OSError('private transport') if failure_fields is None else responses_result(**failure_fields)
    partial = responses_result(status='incomplete', incomplete_details=NS(reason='max_output_tokens'),
                               output_text='{"entities": ["private partial response"]}')
    completed = responses_result(status='completed', output_text='{"entities": []}')
    llm, create = prompter_client(monkeypatch, [failure, partial, failure, completed, completed])
    prompter = llm.LLMPrompter('https://example.invalid', 'private-key', 'mock',
        max_output_tokens=1001, prompt_template_user='{{ text }}',
        json_schema={'type': 'object', 'required': ['entities']})
    interactions = []
    assert prompter.process({'text': 'private prompt'}, interactions=interactions) == {'entities': []}
    assert [call.kwargs['max_output_tokens'] for call in create.call_args_list] == [1001, 1001, 1502, 1502]
    failed_output = None if isinstance(failure, Exception) else failure.output_text
    assert interactions == [
        {'prompt': '[user]\nprivate prompt', 'response': output, 'accepted': accepted}
        for output, accepted in [(failed_output, False), (partial.output_text, False),
                                 (failed_output, False), (completed.output_text, True)]
    ]
    assert prompter.process({'text': 'next prompt'}) == {'entities': []}
    assert create.call_args.kwargs['max_output_tokens'] == 1001
    assert 'private' not in caplog.text


@pytest.mark.parametrize('real_pool', [
    False,
    pytest.param(True, marks=pytest.mark.skipif(
        'fork' not in multiprocessing.get_all_start_methods(), reason='requires POSIX fork')),
])
@pytest.mark.parametrize('stop_on_failure', [False, True])
def test_parallel_requests_keep_independent_allowances_and_ordered_histories(monkeypatch, real_pool, stop_on_failure):
    from test_llm_prompts import InlinePool

    def create(**request):
        name = request['input'][0]['content'][0]['text']
        allowance = request['max_output_tokens']
        output = json.dumps({'name': name, 'allowance': allowance})
        if name == 'exhausted' or (name == 'recovers' and allowance == 1001):
            return responses_result(status='incomplete', incomplete_details=NS(reason='max_output_tokens'),
                                    output_text=output)
        return responses_result(status='completed', output_text=output)

    llm, _ = prompter_client(monkeypatch, create)
    pool = multiprocessing.get_context('fork').Pool if real_pool else InlinePool
    monkeypatch.setattr(llm.multiprocessing, 'Pool', pool)
    prompter = llm.LLMPrompter('https://example.invalid', 'secret', 'mock',
        max_output_tokens=1001, max_attempts=3, output_tokens_multiplier=1.25, num_processes=2,
        prompt_template_user='{{ name }}')
    interactions = []
    names_and_allowances = [('recovers', [1001, 1252]), ('immediate', [1001])]
    expected = [{'name': 'recovers', 'allowance': 1252}, {'name': 'immediate', 'allowance': 1001}]
    if stop_on_failure:
        names_and_allowances.append(('next', [1001]))
        expected.append({'name': 'next', 'allowance': 1001})
    else:
        names_and_allowances.insert(1, ('exhausted', [1001, 1252, 1565]))
        expected.insert(1, None)
    requests = [{'name': name} for name, _ in names_and_allowances]
    assert prompter.process_parallel(requests, interactions=interactions,
                                     stop_on_failure=stop_on_failure) == expected
    assert interactions == [
        [{'prompt': f'[user]\n{name}', 'response': json.dumps({'name': name, 'allowance': allowance}),
          'accepted': name != 'exhausted' and (name != 'recovers' or allowance > 1001)}
         for allowance in allowances]
        for name, allowances in names_and_allowances
    ]


@pytest.mark.skipif('fork' not in multiprocessing.get_all_start_methods(), reason='requires POSIX fork')
@pytest.mark.parametrize('capture', [False, True])
def test_fail_fast_observes_later_failure_before_waiting_for_earlier_request(monkeypatch, capture):
    context = multiprocessing.get_context('fork')
    earlier_started = context.Event()
    release_earlier = context.Event()
    earlier_finished = context.Event()

    def create(**request):
        name = request['input'][0]['content'][0]['text']
        if name == 'earlier':
            earlier_started.set()
            assert release_earlier.wait(10), 'dispatcher waited for input order'
            earlier_finished.set()
            return responses_result(status='completed', output_text='{"ok": true}')
        if name == 'failure':
            assert earlier_started.wait(10), 'requests did not overlap'
            return responses_result(status='failed', output_text='raw failed response')
        raise AssertionError('a request beyond the initial worker window reached the provider')

    llm, _ = prompter_client(monkeypatch, create)
    monkeypatch.setattr(llm.multiprocessing, 'Pool', context.Pool)

    def log_stop(message, unsent):
        assert not earlier_finished.is_set()
        assert unsent == 2
        release_earlier.set()

    log = Mock(side_effect=log_stop)
    monkeypatch.setattr(llm.logger, 'info', log)
    prompter = llm.LLMPrompter('https://example.invalid', 'secret', 'mock',
                              max_attempts=1, num_processes=2, prompt_template_user='{{ name }}')
    prior = [{'prompt': 'previous', 'response': None}]
    interactions = [prior] if capture else None
    requests = [{'name': name} for name in ('earlier', 'failure', 'unsent first', 'unsent second')]
    assert prompter.process_parallel(requests, interactions=interactions, stop_on_failure=True) == [
        {'ok': True}, None, None, None]
    assert earlier_finished.is_set()
    log.assert_called_once()
    if capture:
        assert interactions == [
            prior, [{'prompt': '[user]\nearlier', 'response': '{"ok": true}', 'accepted': True}],
            [{'prompt': '[user]\nfailure', 'response': 'raw failed response', 'accepted': False}], [], []]


def test_incomplete_response_never_returns_previous_invalid_candidate(monkeypatch, caplog):
    partial = responses_result(status='incomplete', incomplete_details=NS(reason='max_output_tokens'),
                               output_text='{"required": true}')
    llm, create = prompter_client(monkeypatch, [
        responses_result(status='completed', output_text='{"private": "sensitive"}'), partial, partial])
    request = {'max_output_tokens': 1500}
    assert llm.LLMPrompter._send_request('https://example.invalid', 'secret', request,
        3, {'type': 'object', 'required': ['required']}, output_tokens_multiplier=1.5) is None
    assert [call.kwargs['max_output_tokens'] for call in create.call_args_list] == [1500, 1500, 2250]
    assert request == {'max_output_tokens': 1500}
    assert 'sensitive' not in caplog.text


def test_http_json_error_has_distinct_safe_diagnostic(monkeypatch, caplog):
    llm, create = prompter_client(monkeypatch, [json.JSONDecodeError('bad', 'private response', 0)] * 2)
    assert llm.LLMPrompter._send_request(
        'https://example.invalid', 'secret', {}, 2, None, output_tokens_multiplier=1.5) is None
    assert create.call_count == 2
    assert 'HTTP response decoding' in caplog.text
    assert 'private response' not in caplog.text


def test_model_json_error_and_safe_token_metadata(monkeypatch, caplog):
    llm, create = prompter_client(monkeypatch, [responses_result(status='completed', output_text='private response',
        usage=NS(output_tokens=25, output_tokens_details=NS(reasoning_tokens=10)))])
    with caplog.at_level(logging.DEBUG):
        assert llm.LLMPrompter._send_request(
            'https://example.invalid', 'secret', {}, 1, None, output_tokens_multiplier=1.5) is None
    assert 'model output decoding' in caplog.text
    assert 'text characters=16, output tokens=25, reasoning tokens=10' in caplog.text
    assert 'private response' not in caplog.text


@pytest.mark.parametrize('bad_usage', [
    pytest.param(NS(output_tokens_details=NS(reasoning_tokens=10)), id='missing-output-tokens'),
    pytest.param(NS(output_tokens=25, output_tokens_details=NS()), id='missing-reasoning-tokens'),
])
@pytest.mark.parametrize('recovers', [False, True])
def test_malformed_provider_usage_retries_until_success_or_exhaustion(
        bad_usage, recovers, monkeypatch, caplog):
    bad_text = '{"private": "malformed usage response"}'
    invalid = responses_result(status='completed', output_text=bad_text, usage=bad_usage)
    valid = responses_result(status='completed', output_text='{"ok": true}')
    llm, create = prompter_client(monkeypatch, [invalid, valid if recovers else invalid])
    prompter = llm.LLMPrompter('https://example.invalid', 'secret', 'mock', max_attempts=2)
    interactions = []
    with caplog.at_level(logging.WARNING):
        result = prompter.process({}, interactions=interactions)
    assert result == ({'ok': True} if recovers else None)
    assert create.call_count == 2
    assert [attempt['response'] for attempt in interactions] == [
        bad_text, valid.output_text if recovers else bad_text]
    assert 'LLM attempt 1/2 returned an unusable provider response (AttributeError)' in caplog.text
    assert ('LLM request exhausted 2 attempts' in caplog.text) == (not recovers)
    assert 'malformed usage response' not in caplog.text


@pytest.mark.parametrize('incomplete_first', [False, True])
def test_complete_json_response_without_usage(monkeypatch, caplog, incomplete_first):
    responses = [responses_result(status='completed', output_text='{"entities": []}')]
    if incomplete_first:
        responses.insert(0, responses_result(status='incomplete'))
    llm, create = prompter_client(monkeypatch, responses)
    with caplog.at_level(logging.DEBUG):
        assert llm.LLMPrompter._send_request(
            'https://example.invalid', 'secret', {}, 3, None, output_tokens_multiplier=1.5) == {'entities': []}
    assert create.call_count == len(responses)
    assert ('returned an incomplete response' in caplog.text) == incomplete_first
    assert 'output tokens=None, reasoning tokens=None' in caplog.text


@pytest.mark.parametrize('kind', ['json', 'schema', 'transport', 'http-status', 'http-json', 'incomplete', 'token-limit'])
@pytest.mark.parametrize('parallel', [False, True])
def test_failed_requests_return_none(kind, parallel, monkeypatch, caplog):
    import httpx
    from openai import APIConnectionError, APIStatusError

    request = httpx.Request('POST', 'https://example.invalid')
    from people_gator.engines import llm
    from test_llm_prompts import InlinePool
    invalid = {
        'json': responses_result(status='completed', output_text='private invalid JSON'),
        'schema': responses_result(status='completed', output_text='{"private": "data"}'),
        'transport': APIConnectionError(message='private transport', request=request),
        'http-status': APIStatusError('private body', response=httpx.Response(503, request=request), body=None),
        'http-json': json.JSONDecodeError('bad', 'private HTTP', 0),
        'incomplete': responses_result(status='incomplete', incomplete_details=NS(reason='other')),
        'token-limit': responses_result(status='incomplete', incomplete_details=NS(reason='max_output_tokens')),
    }[kind]
    create = Mock(side_effect=invalid if isinstance(invalid, Exception) else None, return_value=invalid)
    monkeypatch.setattr(llm, 'OpenAI', Mock(return_value=NS(responses=NS(create=create))))
    monkeypatch.setattr(llm.multiprocessing, 'Pool', InlinePool)
    prompter = llm.LLMPrompter('https://example.invalid', 'private-key', 'mock',
        prompt_template_user='{{ entities }}', json_schema={'type': 'object', 'required': ['clusters']},
        max_attempts=2)
    if parallel:
        assert prompter.process_parallel([{'entities': 'private OCR'}]) == [None]
    else:
        assert prompter({'entities': 'private OCR'}) is None
    assert [call.kwargs['max_output_tokens'] for call in create.call_args_list] == (
        [1000, 1500] if kind == 'token-limit' else [1000, 1000])
    if kind == 'schema':
        assert 'response schema validation failed (schema=response, ValidationError)' in caplog.text
    assert 'private' not in caplog.text


@pytest.mark.parametrize('status', ['failed', 'cancelled', 'queued', 'in_progress', 'unknown', None])
@pytest.mark.parametrize('text', ['', '{"ok": true}'])
def test_noncompleted_status_is_request_failure_before_parsing(status, text, monkeypatch, caplog):
    response = responses_result(status=status, output_text=text)
    llm, create = prompter_client(monkeypatch, [response, response])
    with caplog.at_level(logging.DEBUG):
        assert llm.LLMPrompter._send_request(
            'https://example.invalid', 'private-key', {}, 2, None, output_tokens_multiplier=1.5) is None
    assert create.call_count == 2
    assert 'non-completed response' in caplog.text
    assert 'JSONDecodeError' not in caplog.text
    assert 'text characters=' not in caplog.text
    assert 'LLM request completed' not in caplog.text
    assert 'private-key' not in caplog.text


def test_noncompleted_status_retries_until_completed(monkeypatch):
    llm, create = prompter_client(monkeypatch, [responses_result(status='failed', output_text='{"unusable": true}'),
        responses_result(status='completed', output_text='{"ok": true}')])
    assert llm.LLMPrompter._send_request(
        'https://example.invalid', 'private-key', {}, 2, None, output_tokens_multiplier=1.5) == {'ok': True}
    assert create.call_count == 2


@pytest.mark.parametrize('failure_fields', [
    pytest.param({'status': 'failed'}, id='failed-status'),
    pytest.param({'status': 'completed', 'output_text': 'invalid JSON'}, id='json'),
    pytest.param(None, id='transport'),
])
def test_later_failure_discards_previous_invalid_content(monkeypatch, failure_fields):
    later_failure = OSError('private transport') if failure_fields is None else responses_result(**failure_fields)
    llm, create = prompter_client(monkeypatch, [responses_result(status='completed', output_text='{"private": true}'),
        later_failure])
    schema = {'type': 'object', 'required': ['ok']}
    assert llm.LLMPrompter._send_request(
        'https://example.invalid', 'private-key', {}, 2, schema, output_tokens_multiplier=1.5) is None
    assert create.call_count == 2


@pytest.mark.parametrize('bad_response', [None, 'private gateway response'])
def test_unusable_http_response_is_retried_without_exposing_body(bad_response, monkeypatch, caplog):
    llm, create = prompter_client(monkeypatch, [bad_response,
        responses_result(status='completed', output_text='{"ok": true}')])
    prompter = llm.LLMPrompter('https://example.invalid', 'secret', 'mock', max_attempts=2)
    interactions = []
    assert prompter.process({}, interactions=interactions) == {'ok': True}
    assert [attempt['response'] for attempt in interactions] == [None, '{"ok": true}']
    assert create.call_count == 2
    assert 'unusable provider response' in caplog.text
    assert 'private gateway response' not in caplog.text


def test_provider_response_omitting_status_is_not_completed(monkeypatch):
    from openai.types.responses import Response

    response = Response.model_construct()
    llm, create = prompter_client(monkeypatch, [response])
    assert llm.LLMPrompter._send_request(
        'https://example.invalid', 'private-key', {}, 1, None, output_tokens_multiplier=1.5) is None
    assert create.call_count == 1


def test_failed_status_does_not_access_output_text(monkeypatch):
    from unittest.mock import PropertyMock
    response = Mock(status='failed')
    output = PropertyMock(side_effect=AssertionError('Output must not be read'))
    type(response).output_text = output
    llm, create = prompter_client(monkeypatch, [response])
    assert llm.LLMPrompter._send_request(
        'https://example.invalid', 'private-key', {}, 1, None, output_tokens_multiplier=1.5) is None
    output.assert_not_called()


@pytest.mark.parametrize('empty', [{}, []])
def test_valid_empty_json_completes_on_first_attempt(empty, monkeypatch, caplog):
    schema = {'type': 'object' if isinstance(empty, dict) else 'array'}
    llm, create = prompter_client(monkeypatch, [responses_result(status='completed', output_text=json.dumps(empty))])
    prompter = llm.LLMPrompter('https://example.invalid', 'secret', 'mock', json_schema=schema)
    assert prompter.process({}) == empty
    create.assert_called_once()
    assert 'exhausted' not in caplog.text


def test_unexpected_error_is_not_treated_as_request_failure(monkeypatch):
    error = RuntimeError('programming defect')
    llm, create = prompter_client(monkeypatch, [error])
    prompter = llm.LLMPrompter('https://example.invalid', 'secret', 'mock')
    with pytest.raises(RuntimeError) as caught:
        prompter.process({})
    assert caught.value is error
    create.assert_called_once()
