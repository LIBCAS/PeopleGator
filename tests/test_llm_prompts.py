"""Shared LLM prompt configuration and template/data diagnostics regressions."""

import builtins
from configparser import ConfigParser
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from processing_fixtures import UNKNOWN_PERSON_FIELDS, responses_result


ENGINE_METHODS = ['LLM_FACE_ASSIGNMENT', 'LLM_BATCH_FACE_ASSIGNMENT', 'ENTITY_MATCHING', 'TEXT_ENTITY_DETECTION', 'TEXT_ENTITY_CLUSTERING']


BAD_PROMPTS = [
    'missing-path', 'empty-path', 'whitespace-path', 'missing-file', 'unreadable-file',
    'empty-file', 'invalid-json', 'invalid-encoding', 'empty-object', 'no-roles',
    'null-roles', 'empty-roles', 'whitespace-roles', 'non-string-role',
    'non-object-json', 'invalid-jinja',
]


@pytest.fixture(autouse=True)
def processing_only(runtime_mode):
    if runtime_mode == 'client':
        pytest.skip('Text detector prompts require processing extras')


def invalid_configuration(tmp_path, case, monkeypatch, method="TEXT_ENTITY_DETECTION"):
    config = ConfigParser()
    config.read_dict({'ENGINE_1': {'METHOD': method}})
    path = tmp_path / 'prompt.json'
    if case == 'missing-path':
        return config
    config['ENGINE_1']['PROMPT_TEMPLATE_PATH'] = 'prompt.json'
    if case in ('empty-path', 'whitespace-path'):
        config['ENGINE_1']['PROMPT_TEMPLATE_PATH'] = '' if case == 'empty-path' else '  \t '
        return config
    if case == 'missing-file':
        config['ENGINE_1']['PROMPT_TEMPLATE_PATH'] = 'private-prompt-contents.json'
        return config
    content = {
        'empty-file': '', 'invalid-json': '{"user": "private-prompt-contents',
        'invalid-encoding': b'\xff\xfe', 'empty-object': {}, 'no-roles': {'other': 'private-prompt-contents'},
        'null-roles': {'system': None, 'user': None},
        'empty-roles': {'system': '', 'user': ''},
        'whitespace-roles': {'system': '  \n\t', 'user': '\n  '},
        'non-string-role': {'system': ['private-prompt-contents'], 'user': '{{ text }}'},
        'non-object-json': ['private-prompt-contents'],
        'invalid-jinja': {'user': '{{ private-prompt-contents'},
        'unreadable-file': {'user': '{{ text }}'},
    }[case]
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content if isinstance(content, str) else json.dumps(content), encoding='utf-8')
    if case == 'unreadable-file':
        original = builtins.open
        def deny_prompt(file, *args, **kwargs):
            if Path(file) == path:
                raise PermissionError('private-prompt-contents')
            return original(file, *args, **kwargs)
        monkeypatch.setattr(builtins, 'open', deny_prompt)
    return config


@pytest.mark.parametrize('method', ENGINE_METHODS)
@pytest.mark.parametrize('case', BAD_PROMPTS)
def test_invalid_prompt_fails_initialization_before_prompter(method, case, tmp_path, monkeypatch):
    from people_gator.core.document_parser import engine_factory
    from people_gator.engines import llm
    from people_gator.engines.llm import LLMPromptConfigurationError
    config = invalid_configuration(tmp_path, case, monkeypatch, method)
    prompter = Mock()
    client = Mock()
    monkeypatch.setattr(llm, 'LLMPrompter', prompter)
    monkeypatch.setattr(llm, 'OpenAI', client)
    with pytest.raises(LLMPromptConfigurationError) as caught:
        engine_factory(config['ENGINE_1'], config_path=str(tmp_path), device='cpu')
    assert 'PROMPT_TEMPLATE_PATH' in str(caught.value) or 'system/user' in str(caught.value)
    assert 'private-prompt-contents' not in str(caught.value)
    prompter.assert_not_called()
    client.assert_not_called()


@pytest.mark.parametrize('case', BAD_PROMPTS)
def test_invalid_prompt_cli_is_safe_and_loads_no_pages(case, tmp_path, monkeypatch, caplog, capsys):
    from user_scripts import detect_text_entities as cli
    from people_gator.engines import llm
    config = invalid_configuration(tmp_path, case, monkeypatch)
    path = tmp_path / 'config.ini'
    with path.open('w', encoding='utf-8') as stream:
        config.write(stream)
    loader, prompter, client = Mock(), Mock(), Mock()
    monkeypatch.setattr(cli, 'load_document', loader)
    monkeypatch.setattr(llm, 'LLMPrompter', prompter)
    monkeypatch.setattr(llm, 'OpenAI', client)
    output = tmp_path / 'output.json'
    output.write_text('earlier result')
    assert cli.main(['--config', str(path), '--input-alto-path', str(tmp_path / 'not-loaded'),
                     '--output-path', str(output)]) == 1
    assert capsys.readouterr().out == ''
    assert 'PROMPT_TEMPLATE_PATH' in caplog.text or 'system/user' in caplog.text
    assert 'private-prompt-contents' not in caplog.text
    assert output.read_text() == 'earlier result'
    loader.assert_not_called()
    prompter.assert_not_called()
    client.assert_not_called()


@pytest.mark.parametrize('method', ENGINE_METHODS)
@pytest.mark.parametrize('content,roles', [
    ({'user': '{{ text }}'}, ['user']),
    ({'system': 'Extract from {{ text }}'}, ['system']),
    ({'system': 'Extract beings.', 'user': '{{ text }}'}, ['system', 'user']),
    ({'system': ' \n\t', 'user': '{{ text }}'}, ['user']),
    ({'system': '{{ text }}', 'user': ''}, ['system']),
])
def test_valid_prompt_uses_text_and_preserves_shared_configuration(method, content, roles, tmp_path, monkeypatch):
    from people_gator.core.document_parser import engine_factory
    from people_gator.engines import llm
    (tmp_path / 'prompt.json').write_text(json.dumps(content), encoding='utf-8')
    config = ConfigParser()
    config.read_dict({'ENGINE_1': {'METHOD': method, 'PROMPT_TEMPLATE_PATH': 'prompt.json'}})
    client = Mock()
    monkeypatch.setattr(llm, 'OpenAI', client)
    detector = engine_factory(config['ENGINE_1'], config_path=str(tmp_path), device='cpu')
    request = detector.llm_prompter._prepare_request_args({'text': 'Unicode OCR 😀'})
    assert [message['role'] for message in request['input']] == roles
    assert any('Unicode OCR 😀' in message['content'][0]['text'] for message in request['input'])
    assert all(message['content'][0]['text'].strip() for message in request['input'])
    client.assert_not_called()


@pytest.mark.parametrize('method', ENGINE_METHODS)
@pytest.mark.parametrize('settings, allowances', [
    ({}, [1000, 1500, 2250, 3375, 5063]),
    ({'MAX_OUTPUT_TOKENS': '1001', 'MAX_ATTEMPTS': '3', 'OUTPUT_TOKENS_MULTIPLIER': '1.25'},
     [1001, 1252, 1565]),
    ({'MAX_ATTEMPTS': '1', 'OUTPUT_TOKENS_MULTIPLIER': '1.0000000000000002'}, [1000]),
])
def test_engine_factory_passes_shared_retry_configuration(method, settings, allowances, tmp_path, monkeypatch):
    from people_gator.core.document_parser import engine_factory
    from people_gator.engines import llm

    (tmp_path / 'prompt.json').write_text('{"user": "{{ text }}"}', encoding='utf-8')
    config = ConfigParser()
    config.read_dict({'ENGINE_1': {'METHOD': method, 'PROMPT_TEMPLATE_PATH': 'prompt.json', **settings}})
    create = Mock(return_value=responses_result(
        status='incomplete', incomplete_details=NS(reason='max_output_tokens')))
    monkeypatch.setattr(llm, 'OpenAI', Mock(return_value=NS(responses=NS(create=create))))

    engine = engine_factory(config['ENGINE_1'], config_path=str(tmp_path), device='cpu')
    assert engine.llm_prompter.process({'text': 'sample'}) is None
    assert [call.kwargs['max_output_tokens'] for call in create.call_args_list] == allowances


@pytest.mark.parametrize('option,value,message', [
    ('MAX_ATTEMPTS', '0', 'must be a positive integer'),
    ('MAX_ATTEMPTS', '-1', 'must be a positive integer'),
    ('NUM_PROCESSES', '0', 'must be a positive integer'),
    ('NUM_PROCESSES', '-1', 'must be a positive integer'),
    ('OUTPUT_TOKENS_MULTIPLIER', '0.5', r'must be a finite number greater than 1\.0'),
    ('OUTPUT_TOKENS_MULTIPLIER', '1', r'must be a finite number greater than 1\.0'),
    ('OUTPUT_TOKENS_MULTIPLIER', 'nan', r'must be a finite number greater than 1\.0'),
    ('OUTPUT_TOKENS_MULTIPLIER', 'inf', r'must be a finite number greater than 1\.0'),
])
def test_engine_factory_rejects_invalid_llm_configuration(option, value, message, tmp_path, monkeypatch):
    from people_gator.core.document_parser import engine_factory
    from people_gator.engines import llm

    (tmp_path / 'prompt.json').write_text('{"user": "{{ text }}"}', encoding='utf-8')
    config = ConfigParser()
    config.read_dict({'ENGINE_1': {'METHOD': 'TEXT_ENTITY_DETECTION',
                                  'PROMPT_TEMPLATE_PATH': 'prompt.json', option: value}})
    client = Mock()
    monkeypatch.setattr(llm, 'OpenAI', client)

    with pytest.raises(ValueError, match=f'{option} {message}'):
        engine_factory(config['ENGINE_1'], config_path=str(tmp_path), device='cpu')
    client.assert_not_called()


def test_all_inheritors_use_shared_validation():
    from people_gator.engines.llm import LLMBasedEngine
    from people_gator.engines.face_assignment import LLMFaceAssignmentEngine, LLMBatchFaceAssignmentEngine
    from people_gator.engines.entity_matching import EntityMatchingEngine
    from people_gator.engines.text_entity_detection import LLMTextEntityDetectionEngine
    from people_gator.engines.text_entity_clustering import LLMTextEntityClusteringEngine
    for cls in (LLMFaceAssignmentEngine, LLMBatchFaceAssignmentEngine, EntityMatchingEngine, LLMTextEntityDetectionEngine, LLMTextEntityClusteringEngine):
        assert cls.load_prompt_template is LLMBasedEngine.load_prompt_template


@pytest.mark.parametrize('method,options', [
    ('TEXT_ENTITY_DETECTION', {'MENTION_MATCH_SCORE_CUTOFF': 'bad-cutoff'}),
    ('TEXT_ENTITY_DETECTION', {'CHUNKING_MAX_CHARS': '0'}),
    ('TEXT_ENTITY_CLUSTERING', {'NAME_WEIGHT': 'bad-weight'}),
])
@pytest.mark.parametrize('base_error', ['prompt', 'schema'])
def test_shared_configuration_errors_precede_specialized_options(tmp_path, monkeypatch, method, options, base_error):
    from people_gator.core.document_parser import engine_factory
    from people_gator.engines import llm
    (tmp_path / 'prompt.json').write_text(json.dumps({'user': '{{ text }}'}))
    config = ConfigParser()
    config.read_dict({'ENGINE_1': {'METHOD': method, 'PROMPT_TEMPLATE_PATH': 'prompt.json', **options}})
    if base_error == 'prompt':
        config['ENGINE_1']['PROMPT_TEMPLATE_PATH'] = ''
        error = llm.LLMPromptConfigurationError
    else:
        config['ENGINE_1']['JSON_SCHEMA_PATH'] = 'missing-schema.json'
        error = FileNotFoundError
    prompter = Mock()
    monkeypatch.setattr(llm, 'LLMPrompter', prompter)
    with pytest.raises(error):
        engine_factory(config['ENGINE_1'], config_path=str(tmp_path), device='cpu')
    prompter.assert_not_called()


@pytest.mark.parametrize('method', ['TEXT_ENTITY_DETECTION', 'TEXT_ENTITY_CLUSTERING'])
def test_text_engines_retain_inherited_configuration(tmp_path, method):
    from people_gator.core.document_parser import engine_factory
    (tmp_path / 'prompt.json').write_text(json.dumps({'user': '{{ text }}'}))
    (tmp_path / 'schema.json').write_text('{"type": "object"}')
    config = ConfigParser()
    config.read_dict({'ENGINE_1': {
        'METHOD': method, 'PROMPT_TEMPLATE_PATH': 'prompt.json', 'JSON_SCHEMA_PATH': 'schema.json',
        'API_URL': 'https://example.invalid/v1', 'API_KEY': 'test-key', 'MODEL_NAME': 'mock',
        'REASONING_EFFORT': 'high', 'MAX_OUTPUT_TOKENS': '2345'}})
    section = config['ENGINE_1']
    engine = engine_factory(section, config_path=str(tmp_path), device='cpu')
    assert engine.config is section and engine.device == 'cpu' and engine.config_path == str(tmp_path)
    assert engine.logger.name == type(engine).__module__
    prompter = engine.llm_prompter
    assert (prompter.api_url, prompter.api_key, prompter.model_name) == (
        'https://example.invalid/v1', 'test-key', 'mock')
    assert prompter.reasoning_effort == 'high' and prompter.max_output_tokens == 2345
    assert prompter.prompt_template_user.render(text='OCR') == 'OCR'
    assert engine.json_schema == prompter.json_schema == {'type': 'object'}


class InlinePool:
    """Run prepared parallel requests locally while preserving the pool call shape."""

    def __init__(self, processes):
        self.processes = processes

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def starmap(self, function, arguments):
        return [function(*args) for args in arguments]

    def apply_async(self, function, args, callback, error_callback):
        result = function(*args)
        callback(result)
        return NS(get=lambda: result)


@pytest.mark.parametrize('method', [method for method in ENGINE_METHODS if method != 'ENTITY_MATCHING'])
@pytest.mark.parametrize('mode', [None, 'SeQuEnTiAl', 'PaGe_PaRaLlEl', 'DoCuMeNt_PaRaLlEl', 'unknown'])
def test_engine_processing_mode_configuration(method, mode, tmp_path):
    from people_gator.core.document_parser import engine_factory
    from people_gator.enums import ProcessingMode

    (tmp_path / 'prompt.json').write_text('{"user": "Prompt"}', encoding='utf-8')
    options = {'METHOD': method, 'PROMPT_TEMPLATE_PATH': 'prompt.json'}
    if mode is not None:
        options['PROCESSING_MODE'] = mode
    config = ConfigParser()
    config.read_dict({'ENGINE_1': options})
    if mode == 'unknown' or (mode == 'PaGe_PaRaLlEl' and method.startswith('TEXT_')):
        with pytest.raises(ValueError, match='processing mode|PROCESSING_MODE'):
            engine_factory(config['ENGINE_1'], config_path=str(tmp_path), device='cpu')
    else:
        engine = engine_factory(config['ENGINE_1'], config_path=str(tmp_path), device='cpu')
        assert engine.processing_mode is ProcessingMode[(mode or 'sequential').upper()]


@pytest.mark.parametrize('method', ENGINE_METHODS)
@pytest.mark.parametrize('count', [None, 1, 3])
def test_shared_worker_count_reaches_pool(method, count, tmp_path, monkeypatch):
    from people_gator.core.document_parser import engine_factory
    from people_gator.engines import llm

    (tmp_path / 'prompt.json').write_text('{"user": "Prompt"}', encoding='utf-8')
    config = ConfigParser()
    config.read_dict({'ENGINE_1': {'METHOD': method, 'PROMPT_TEMPLATE_PATH': 'prompt.json'}})
    if count is not None:
        config['ENGINE_1']['NUM_PROCESSES'] = str(count)
    pool = Mock(side_effect=InlinePool)
    monkeypatch.setattr(llm.multiprocessing, 'Pool', pool)
    create = Mock(return_value=responses_result(status='completed', output_text='{}'))
    monkeypatch.setattr(llm, 'OpenAI', Mock(return_value=NS(responses=NS(create=create))))
    engine = engine_factory(config['ENGINE_1'], config_path=str(tmp_path), device='cpu')
    assert engine.llm_prompter.process({}) == {}
    pool.assert_not_called()
    assert engine.llm_prompter.process_parallel([{}]) == [{}]
    pool.assert_called_once_with(processes=4 if count is None else count)


@pytest.mark.parametrize('parallel', [False, True])
@pytest.mark.parametrize('system,user,data,missing,unused', [
    (None, '{{ texxt }}', {'text': 'private-payload-value'}, {'texxt'}, {'text'}),
    ('{{ context }}', '{{ text }}', {'context': 'private-payload-value', 'text': 'private-payload-value'}, set(), set()),
    ('{{ shared }} {{ context }}', '{{ shared }} {{ text }}',
     {'shared': 'private-payload-value', 'context': 'private-payload-value', 'text': 'private-payload-value'}, set(), set()),
    ('{{ first }} {{ second }}', '{{ first }} {{ third }}',
     {'extra1': 'private-payload-value', 'extra2': 'private-payload-value'}, {'first', 'second', 'third'}, {'extra1', 'extra2'}),
    (None, "{{ absent | default('fallback') }}", {}, {'absent'}, set()),
    ('{% for i in range(count) %}{{ i }}{% endfor %}', '{{ text }}',
     {'count': 2, 'text': 'private-payload-value'}, set(), set()),
])
def test_template_data_warnings_are_shared_nonfatal_and_safe(system, user, data, missing, unused,
                                                            parallel, monkeypatch, caplog):
    import logging
    from types import SimpleNamespace as NS
    from people_gator.engines import llm
    create = Mock(return_value=responses_result(status='completed', output_text='{"ok": true}'))
    monkeypatch.setattr(llm, 'OpenAI', Mock(return_value=NS(responses=NS(create=create))))
    monkeypatch.setattr(llm.multiprocessing, 'Pool', InlinePool)
    prompter = llm.LLMPrompter('https://example.invalid', 'private-api-value', 'mock',
                              prompt_template_system=system, prompt_template_user=user)
    count = 2 if parallel else 1
    with caplog.at_level(logging.WARNING, logger=llm.__name__):
        if parallel:
            assert prompter.process_parallel([data, data]) == [{'ok': True}, {'ok': True}]
        else:
            assert prompter(data) == {'ok': True}
    expected = [f'LLM template placeholder {name} is missing from data' for name in sorted(missing)]
    expected += [f'LLM data key {name} is unused by system/user templates' for name in sorted(unused)]
    records = [record for record in caplog.records if record.name == llm.__name__]
    assert len(records) == len(expected) * count
    assert all(record.levelno == logging.WARNING for record in records)
    for message in expected:
        assert [record.getMessage() for record in records].count(message) == count
    assert create.call_count == count
    assert 'private-payload-value' not in caplog.text
    assert 'private-api-value' not in caplog.text
    if 'texxt' in missing:
        assert create.call_args.kwargs['input'][0]['content'][0]['text'] == ''
    if 'absent' in missing:
        assert create.call_args.kwargs['input'][0]['content'][0]['text'] == 'fallback'


@pytest.mark.parametrize('method', ENGINE_METHODS)
@pytest.mark.parametrize('parallel', [False, True])
def test_all_engine_response_models_keep_existing_shared_request_contract(method, parallel, tmp_path,
                                                                        monkeypatch, caplog):
    import logging
    from types import SimpleNamespace as NS
    from people_gator.core.document_parser import engine_factory
    from people_gator.engines import llm
    from people_gator.engines.face_assignment import FaceAssignmentResult, BatchFaceAssignmentResult
    from people_gator.engines.entity_matching import EntityMatchingResult
    from people_gator.engines.text_entity_detection import TextEntityDetectionResult
    from people_gator.engines.text_entity_clustering import TextEntityClusteringResult
    cases = {
        'TEXT_ENTITY_CLUSTERING': (TextEntityClusteringResult, {'entities': 'private-payload-value'}, {'clusters': []}),
        'LLM_FACE_ASSIGNMENT': (FaceAssignmentResult,
            {'face_coordinates': (0, 0, 1, 1), 'context_text': 'private-payload-value', 'caption_text': ''},
            {'name_normalized': 'Candidate', 'name_in_text': None}),
        'LLM_BATCH_FACE_ASSIGNMENT': (BatchFaceAssignmentResult,
            {'faces': [], 'context_text': 'private-payload-value', 'caption_text': ''}, {'faces': []}),
        'ENTITY_MATCHING': (EntityMatchingResult,
            {'name': 'private-payload-value', 'context': '', 'entities': []},
            {'action': 'unresolved', 'source_is_person': True, 'item_id': None, 'name': None,
             'reason': 'Insufficient evidence', 'short_description': '', 'description': '', **UNKNOWN_PERSON_FIELDS}),
        'TEXT_ENTITY_DETECTION': (TextEntityDetectionResult, {'text': 'private-payload-value'}, {'entities': []}),
    }
    model, data, payload = cases[method]
    (tmp_path / 'prompt.json').write_text(json.dumps({'user': ' '.join('{{ ' + key + ' }}' for key in data)}))
    config = ConfigParser()
    config.read_dict({'ENGINE_1': {'METHOD': method, 'PROMPT_TEMPLATE_PATH': 'prompt.json',
                                  'API_URL': 'https://example.invalid', 'API_KEY': 'private-api-value', 'MODEL_NAME': 'mock'}})
    engine = engine_factory(config['ENGINE_1'], config_path=str(tmp_path), device='cpu')
    create = Mock(return_value=responses_result(status='completed', output_text=json.dumps(payload)))
    monkeypatch.setattr(llm, 'OpenAI', Mock(return_value=NS(responses=NS(create=create))))
    monkeypatch.setattr(llm.multiprocessing, 'Pool', InlinePool)
    with caplog.at_level(logging.WARNING, logger=llm.__name__):
        results = engine.llm_prompter.process_parallel([data, data], response_model=model) if parallel else [
            engine.llm_prompter(data, response_model=model)]
    assert all(isinstance(result, model) and result.model_dump() == payload for result in results)
    assert create.call_count == (2 if parallel else 1)
    assert create.call_args.kwargs['text']['format']['schema'] == model.model_json_schema()
    assert not [record for record in caplog.records if record.name == llm.__name__]
