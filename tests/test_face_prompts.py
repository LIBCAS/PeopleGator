"""Face-local raw LLM diagnostics, parallel association and opt-in JSON export."""

from configparser import ConfigParser
from copy import deepcopy
import json
import multiprocessing
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from processing_fixtures import UNKNOWN_PERSON_FIELDS, responses_result


@pytest.fixture(autouse=True)
def processing_only(runtime_mode):
    if runtime_mode == 'client':
        pytest.skip('Face diagnostics require processing extras')


def install_provider(monkeypatch, create):
    from people_gator.engines import llm
    monkeypatch.setattr(llm, 'OpenAI', Mock(return_value=NS(responses=NS(create=create))))
    return llm


def rendered(request):
    return '\n'.join('[' + m['role'] + ']\n' + '\n'.join(
        c['text'] for c in m['content'] if c['type'] == 'input_text')
        for m in request['input'] if any(c['type'] == 'input_text' for c in m['content']))


def test_metadata_lists_checkpoint_fidelity_and_separate_persistence(tmp_path):
    from test_entity_matching import face_only, identity
    from people_gator.core.checkpoints import save_checkpoint, load_checkpoint
    doc = face_only(identity(), identity())
    a, b = doc.faces
    assert a.face_metadata.prompts == b.face_metadata.prompts == []
    assert a.face_metadata.prompts is not b.face_metadata.prompts
    before = deepcopy(a.face_metadata.to_dict())
    record = dict(engine='LLM_FACE_ASSIGNMENT', prompt='[user]\nČapek', response='{bad JSON')
    a.face_metadata.prompts.append(record)
    assert b.face_metadata.prompts == []
    assert a.face_metadata.to_dict() == before
    stage = tmp_path / "stage"
    save_checkpoint(stage, doc, {"next_step": 1})
    restored, _ = load_checkpoint(stage)
    assert restored.faces[0].face_metadata.prompts == [record]
    assert restored.faces[1].face_metadata.prompts == []
    assert restored.faces[0].face_metadata.prompts is not a.face_metadata.prompts


@pytest.mark.parametrize('parallel', [False, True])
@pytest.mark.parametrize('failure', ['malformed', 'schema', 'transport', 'failed', 'incomplete', 'token-limit'])
def test_raw_attempts_are_retained_when_request_returns_none(monkeypatch, parallel, failure):
    from test_llm_prompts import InlinePool
    from people_gator.engines.llm import LLMPrompter
    invalid = {
        'malformed': responses_result(status='completed', output_text=' ```json\n{Čapek\n``` '),
        'schema': responses_result(status='completed', output_text='{"wrong": "Čapek"}'),
        'transport': OSError('do not export this exception or API key'),
        'failed': responses_result(status='failed', output_text='raw failed output'),
        'incomplete': responses_result(status='incomplete', output_text='raw partial output', incomplete_details=NS(reason='other')),
        'token-limit': responses_result(status='incomplete', output_text='raw token-limited output', incomplete_details=NS(reason='max_output_tokens')),
    }[failure]
    create = Mock(side_effect=[invalid, invalid])
    llm = install_provider(monkeypatch, create)
    monkeypatch.setattr(llm.multiprocessing, 'Pool', InlinePool)
    prompter = LLMPrompter('https://example.invalid', 'private-api-key', 'mock',
        prompt_template_system='Use {{ name }}.', prompt_template_user='Name {{ name }}',
        json_schema={'type': 'object', 'required': ['ok']}, max_attempts=2)
    interactions = []
    operation = lambda: prompter.process_parallel(
        [{'name': 'Čapek'}], images_list=[{'crop label': 'data:image/jpeg;base64,PRIVATE'}],
        interactions=interactions) if parallel else prompter.process(
            {'name': 'Čapek'}, images={'crop label': 'data:image/jpeg;base64,PRIVATE'}, interactions=interactions)
    assert operation() == ([None] if parallel else None)
    assert [call.kwargs['max_output_tokens'] for call in create.call_args_list] == (
        [1000, 1500] if failure == 'token-limit' else [1000, 1000])
    records = interactions[0] if parallel else interactions
    assert records == [dict(prompt='[system]\nUse Čapek.\n[user]\nName Čapek\n[user]\ncrop label',
                            response=None if failure == 'transport' else invalid.output_text, accepted=False)] * 2
    assert 'PRIVATE' not in json.dumps(records) and 'private-api-key' not in json.dumps(records)


def diagnostic_document():
    from test_face_assignment_text_entities import engine_document
    from test_entity_matching import page_identity
    from people_gator.core.layout import PeopleGatorFaceRegionLayout, PeopleGatorFaceMetadata, Position
    doc, _ = engine_document()
    p, q = doc.page_layouts
    copies = deepcopy([r for r in p.regions if isinstance(r, PeopleGatorFaceRegionLayout)][:2])
    copies[0].source_region.graphical_metadata.title = 'Caption Č'
    q.regions.extend(copies)
    for pg in doc.page_layouts:
        for f in pg.regions:
            if isinstance(f, PeopleGatorFaceRegionLayout):
                f.face_metadata = PeopleGatorFaceMetadata(f.id, 'MODS_' + f.id, page_identity(), *[Position(1, 1) for _ in range(5)])
    return doc


@pytest.mark.parametrize('mode', ['single', 'sequential', 'page_parallel', 'document_parallel'])
def test_assignment_modes_attach_exact_attempts_to_only_participating_faces(tmp_path, monkeypatch, mode):
    from test_face_assignment_text_entities import make_engine
    from test_llm_prompts import InlinePool
    from people_gator.core.layout import PeopleGatorFaceRegionLayout
    engine = make_engine(tmp_path, mode)
    from jinja2 import Template
    engine.llm_prompter.prompt_template_system = Template('Identify {{ caption_text }}')
    engine.llm_prompter.prompt_template_user = Template('{{ face_coordinates | default(faces) }}')
    doc = diagnostic_document()
    requests = []
    counts = {}

    def create(**request):
        prompt = rendered(request)
        requests.append(request)
        count = counts[prompt] = counts.get(prompt, 0) + 1
        if count == 1:
            return responses_result(status='completed', output_text='malformed Čapek')
        if count == 2:
            raise OSError('private transport error')
        raw = json.dumps({'name_normalized': None, 'name_in_text': None, 'faces': [], 'prompt': prompt}, ensure_ascii=False)
        return responses_result(status='completed', output_text=raw)

    llm = install_provider(monkeypatch, create)
    monkeypatch.setattr(llm.multiprocessing, 'Pool', InlinePool)
    assert engine.process_document(doc) is doc
    for pg in doc.page_layouts:
        for face in (r for r in pg.regions if isinstance(r, PeopleGatorFaceRegionLayout)):
            records = face.face_metadata.prompts
            assert len(records) == 3
            method = 'LLM_FACE_ASSIGNMENT' if mode == 'single' else 'LLM_BATCH_FACE_ASSIGNMENT'
            assert all(set(r) == {'engine', 'prompt', 'response'} and r['engine'] == method for r in records)
            assert all(face.source_region.graphical_metadata.title in r['prompt'] for r in records)
            assert records[0]['response'] == 'malformed Čapek'
            assert records[1]['response'] is None
            assert json.loads(records[2]['response'])['prompt'] == records[2]['prompt']
            assert any(records[2]['prompt'] == rendered(request) for request in requests)
            assert records[0]['prompt'] == records[1]['prompt'] == records[2]['prompt']
            assert 'data:image' not in json.dumps(records)
    faces = [f for p in doc.page_layouts for f in p.regions if isinstance(f, PeopleGatorFaceRegionLayout)]
    faces[0].face_metadata.prompts[0]['response'] = 'changed'
    assert all(f.face_metadata.prompts[0]['response'] == 'malformed Čapek' for f in faces[1:])
    assert len(requests) == (18 if mode == 'single' else 9)


@pytest.mark.skipif('fork' not in multiprocessing.get_all_start_methods(), reason='POSIX fork smoke test')
@pytest.mark.parametrize('mode', ['document_parallel', 'single_page_parallel', 'single_document_parallel'])
def test_real_pool_returns_worker_records_to_original_faces(tmp_path, monkeypatch, mode):
    from test_face_assignment_text_entities import make_engine
    engine = make_engine(tmp_path, mode)
    engine.llm_prompter.num_processes = 2
    raw = ('{"name_normalized": null, "name_in_text": null}' if mode.startswith('single')
           else '{"faces": []}')
    llm = install_provider(monkeypatch, Mock(return_value=responses_result(status='completed', output_text=raw)))
    monkeypatch.setattr(llm.multiprocessing, 'Pool', multiprocessing.get_context('fork').Pool)
    doc = diagnostic_document()
    faces = doc.faces
    assert engine.process_document(doc) is doc
    assert all(original is current for original, current in zip(faces, doc.faces))
    assert len(faces) == 6
    assert all(len(f.face_metadata.prompts) == 1 for f in faces)
    assert all(f.face_metadata.prompts[0]['response'] == raw for f in faces)


@pytest.mark.parametrize('fail', [False, True])
def test_matching_multiple_faces_text_only_and_unrelated_units(tmp_path, monkeypatch, fail):
    from test_entity_matching import face_only, identity, add_cluster
    from people_gator.engines.entity_matching import EntityMatchingEngine
    shared = identity()
    doc = face_only(shared, shared, identity(''), identity('Protected', 'keep'))
    a, b, unnamed, protected = doc.faces
    earlier = dict(engine='LLM_FACE_ASSIGNMENT', prompt='[user]\nearlier', response='earlier')
    a.face_metadata.prompts.append(earlier)
    if not fail:
        add_cluster(doc, name='Ada Lovelace')
    prompt = tmp_path / 'matching.json'
    prompt.write_text(json.dumps({'system': 'Resolve {{ name }}', 'user': '{{ context }} {{ entities }}'}))
    config = ConfigParser()
    config.read_dict({'ENGINE': {'PROMPT_TEMPLATE_PATH': str(prompt)}})
    db = Mock()
    db.search_people.return_value = {'items': []}
    engine = EntityMatchingEngine(config['ENGINE'], 'cpu', str(tmp_path), db_api_service=db)
    raw = '{bad Čapek' if fail else json.dumps(dict(
        action='unresolved', source_is_person=True, item_id=None, name=None,
        reason='No matching evidence.', short_description='', description='', **UNKNOWN_PERSON_FIELDS))
    create = Mock(return_value=responses_result(status='completed', output_text=raw))
    install_provider(monkeypatch, create)
    assert engine.process_document(doc) is doc
    expected_count = 5 if fail else 1
    assert a.face_metadata.prompts == [earlier, *b.face_metadata.prompts]
    assert len(b.face_metadata.prompts) == expected_count
    assert all(r['engine'] == 'ENTITY_MATCHING' and r['response'] == raw for r in b.face_metadata.prompts)
    assert all('Ada Lovelace' not in r['prompt'] for r in b.face_metadata.prompts)
    assert unnamed.face_metadata.prompts == protected.face_metadata.prompts == []
    assert create.call_count == (5 if fail else 2)
    db.create_person.assert_not_called()


@pytest.mark.parametrize('fmt', ['alto', 'page'])
def test_export_every_face_unique_stable_unicode_and_no_xml_changes(tmp_path, fmt):
    from test_entity_matching import document, face
    from user_scripts.parse_folder import save_face_prompts
    doc = document(fmt)
    if fmt == 'alto':
        import shutil
        source_dir = tmp_path / 'source'
        source_dir.mkdir()
        fixture = Path(__file__).parent / 'resources' / 'text_chunking' / 'input.alto.xml'
        for page in doc.page_layouts:
            shutil.copyfile(fixture, source_dir / (page.id + '.xml'))
        doc.alto_xmls_dir = str(source_dir)
    for page in doc.page_layouts:
        face(page)
    first = doc.faces[0]
    original = [dict(engine='ENTITY_MATCHING', prompt='[user]\nČapek', response='raw Žluťoučký')]
    writer = doc.to_altoxml if fmt == 'alto' else doc.to_pagexml
    before_dir, after_dir = tmp_path / 'before', tmp_path / 'after'
    before_dir.mkdir(); after_dir.mkdir()
    writer(before_dir)
    first.face_metadata.prompts.extend(original)
    writer(after_dir)
    from lxml import etree
    def normalized(directory):
        result = {}
        for path in directory.glob('*.xml'):
            root = etree.parse(str(path))
            for element in root.iter():
                if etree.QName(element).localname in ('Created', 'LastChange', 'recordCreationDate', 'processingDateTime'):
                    element.text = 'TIMESTAMP'
                if 'date' in element.attrib:
                    element.set('date', 'TIMESTAMP')
            result[path.name] = etree.tostring(root)
        return result
    assert normalized(before_dir) == normalized(after_dir)
    # Repeated page and face IDs, escaped delimiters and absent metadata.
    for page in doc.page_layouts:
        page.id = '../same_page'
        faces = page.faces
        faces[0].face_metadata.tag_id = '../face_tag'
    extra = deepcopy(first)
    extra.face_metadata = None
    doc.page_layouts[0].regions.append(extra)
    out = tmp_path / 'nested' / 'prompts'
    save_face_prompts(doc, out)
    files = sorted(out.glob('*.json'))
    assert len(files) == len(doc.faces)
    stem = '..%2Fsame%5Fpage_..%2Fface%5Ftag'
    assert {f.name for f in files} >= {f'{stem}.json', f'{stem}_2.json'}
    assert json.loads((out / f'{stem}.json').read_text(encoding='utf-8')) == original
    assert json.loads((out / f'{stem}_2.json').read_text(encoding='utf-8')) == []
    content = {f.name: f.read_text(encoding='utf-8') for f in files}
    lists = [json.loads(value) for value in content.values()]
    assert lists.count(original) == 1
    assert lists.count([]) == len(files) - 1
    assert any('Čapek' in value and 'Žluťoučký' in value for value in content.values())
    assert all('/' not in name and '\\' not in name for name in content)
    save_face_prompts(doc, out)
    assert {f.name: f.read_text(encoding='utf-8') for f in out.glob('*.json')} == content
    assert all('prompts' not in r.face_metadata.to_dict() for r in doc.faces if r.face_metadata)


def test_prompt_filename_uses_tag_region_or_literal_fallback(tmp_path):
    from people_gator.core.layout import PeopleGatorDocument, PeopleGatorPageLayout
    from test_entity_matching import face, identity
    from user_scripts.parse_folder import save_face_prompts

    page = PeopleGatorPageLayout('page_1')
    tagged = face(page, identity())
    tagged.face_metadata.tag_id = 'tag_1'
    untagged = face(page, identity())
    untagged.face_metadata.tag_id = None
    untagged.id = 'region_2'
    no_metadata = face(page, identity())
    no_metadata.face_metadata = None
    no_metadata.id = 'region_3'
    unnamed = face(page, identity())
    unnamed.face_metadata = None
    unnamed.id = None

    save_face_prompts(PeopleGatorDocument(page_layouts=[page]), tmp_path)

    assert {path.name: json.loads(path.read_text()) for path in tmp_path.iterdir()} == {
        'page%5F1_tag%5F1.json': [],
        'page%5F1_region%5F2.json': [],
        'page%5F1_region%5F3.json': [],
        'page%5F1_face.json': [],
    }


@pytest.mark.parametrize('mode', ['absent', 'empty', 'ini', 'override', 'disable', 'resume'])
def test_cli_ini_precedence_disabled_output_and_final_processed_document(tmp_path, monkeypatch, mode):
    from test_entity_matching import face_only, identity
    from user_scripts import parse_folder
    doc = face_only(identity(), identity())
    doc.faces[0].face_metadata.prompts.append(dict(engine='ENTITY_MATCHING', prompt='Čapek', response='raw'))
    ini = tmp_path / 'ini-output'
    cli = tmp_path / 'cli-output'
    config = ConfigParser()
    config['PARSE_FOLDER'] = {}
    if mode in ('ini', 'override', 'disable', 'resume'):
        config['PARSE_FOLDER']['OUTPUT_FACE_PROMPTS_PATH'] = str(ini)
    elif mode == 'empty':
        config['PARSE_FOLDER']['OUTPUT_FACE_PROMPTS_PATH'] = ''
    path = tmp_path / 'pipeline.ini'
    with path.open('w') as stream:
        config.write(stream)
    args = ['peoplegator', '--config', str(path)]
    if mode == 'override': args += ['--output-face-prompts-path', str(cli)]
    if mode == 'disable': args += ['--output-face-prompts-path=']
    if mode == 'resume': args += ['--resume-from-checkpoint', 'trusted-checkpoint']
    monkeypatch.setattr(sys, 'argv', args)
    parser = Mock()
    parser.process_document.return_value = doc
    monkeypatch.setattr(parse_folder, 'create_document_parser', Mock(return_value=parser))
    loader = Mock(return_value=object())
    monkeypatch.setattr(parse_folder, 'load_document', loader)
    assert parse_folder.main() == 0
    target = cli if mode == 'override' else ini
    if mode in ('absent', 'empty', 'disable'):
        assert not ini.exists() and not cli.exists()
    else:
        assert sorted((json.loads(f.read_text()) for f in target.glob('*.json')), key=len) == [[], doc.faces[0].face_metadata.prompts]
        assert not (ini if mode == 'override' else cli).exists()
    if mode == 'resume':
        loader.assert_not_called()
        assert parser.process_document.call_args.args == (None,)


def test_checkpoint_resume_can_enable_or_relocate_prompt_output(tmp_path, monkeypatch):
    from test_entity_matching import face_only, identity
    from test_checkpoints import pipeline, snapshots
    from people_gator.core import document_parser
    from user_scripts import parse_folder
    parser, engines, config = pipeline(tmp_path, monkeypatch)
    doc = face_only(identity())
    record = dict(engine='LLM_FACE_ASSIGNMENT', prompt='[user]\nČapek', response='raw')
    doc.faces[0].face_metadata.prompts.append(record)
    parser.process_document(doc)
    path = snapshots(tmp_path)[-1]
    ini = tmp_path / 'pipeline.ini'
    with ini.open('w') as stream:
        config.write(stream)
    monkeypatch.setattr(document_parser, 'engine_factory', Mock(side_effect=engines * 2))
    for destination in ('new-output', 'relocated-output'):
        output = tmp_path / destination
        monkeypatch.setattr(sys, 'argv', ['peoplegator', '--config', str(ini), '--device', 'cpu',
            '--resume-from-checkpoint', str(path), '--output-face-prompts-path', str(output)])
        assert parse_folder.main() == 0
        assert [json.loads(p.read_text()) for p in output.glob('*.json')] == [[record]]


def test_app_face_payload_is_identical_with_or_without_diagnostics():
    from test_entity_matching import face_only, identity
    from people_gator.core.db import DatabaseApiService
    service = DatabaseApiService.__new__(DatabaseApiService)
    service.api_url = 'https://app.example.invalid'
    service.connector = Mock()
    service.connector.post.return_value = NS(status_code=201, json=lambda: {'id': 'created'})
    face = face_only(identity(entity_id='existing')).faces[0]
    assert service.create_face(face, 'page-source') == {'id': 'created'}
    before = deepcopy(service.connector.post.call_args.kwargs)
    face.face_metadata.prompts.append(dict(engine='ENTITY_MATCHING', prompt='private OCR', response='private response'))
    assert service.create_face(face, 'page-source') == {'id': 'created'}
    assert service.connector.post.call_args.kwargs == before
    assert 'private' not in repr(service.connector.post.call_args.kwargs)


@pytest.mark.parametrize('method', ['process', '__call__', 'process_parallel'])
def test_explicit_collection_preserves_existing_entries_and_is_request_local(monkeypatch, method):
    from test_llm_prompts import InlinePool
    from people_gator.engines.llm import LLMPrompter
    create = Mock(return_value=responses_result(status='completed', output_text=' {"ok": "Čapek"}\n'))
    llm = install_provider(monkeypatch, create)
    monkeypatch.setattr(llm.multiprocessing, 'Pool', InlinePool)
    prompter = LLMPrompter('https://example.invalid', 'private-key', 'mock', prompt_template_user='{{ name }}')
    prior = {'prompt': 'earlier', 'response': 'earlier'}
    parallel = method == 'process_parallel'
    interactions = [[prior]] if parallel else [prior]
    argument = [{'name': 'first'}] if parallel else {'name': 'first'}
    operation = {
        'process': prompter.process,
        '__call__': prompter,
        'process_parallel': prompter.process_parallel,
    }[method]
    expected = [{'ok': 'Čapek'}] if parallel else {'ok': 'Čapek'}
    assert operation(argument, interactions=interactions) == expected
    first = {'prompt': '[user]\nfirst', 'response': ' {"ok": "Čapek"}\n', 'accepted': True}
    assert interactions == ([[prior], [first]] if parallel else [prior, first])
    # Calls without a sink neither retain diagnostics nor mutate an earlier sink.
    saved = deepcopy(interactions)
    assert operation(argument) == expected
    assert interactions == saved
    separate = []
    other = [{'name': 'second'}] if parallel else {'name': 'second'}
    assert operation(other, interactions=separate) == expected
    second = {'prompt': '[user]\nsecond', 'response': ' {"ok": "Čapek"}\n', 'accepted': True}
    assert separate == ([[second]] if parallel else [second])
    assert interactions == saved
    assert operation(other, interactions=interactions) == expected
    assert interactions == saved + ([[second]] if parallel else [second])
    assert create.call_count == 4


@pytest.mark.parametrize('real_pool', [
    False,
    pytest.param(True, marks=pytest.mark.skipif(
        'fork' not in multiprocessing.get_all_start_methods(), reason='POSIX fork pool')),
])
@pytest.mark.parametrize('failure', ['json', 'usage'])
def test_parallel_capture_preserves_all_request_groups_on_failure(monkeypatch, real_pool, failure):
    from test_llm_prompts import InlinePool
    from people_gator.engines.llm import LLMPrompter

    bad_text = 'invalid Čapek' if failure == 'json' else '{"name": "Čapek"}'
    bad_usage = NS(output_tokens_details=NS(reasoning_tokens=10)) if failure == 'usage' else None

    def create(**request):
        name = rendered(request).splitlines()[-1]
        if name == 'bad':
            return responses_result(status='completed', output_text=bad_text, usage=bad_usage)
        return responses_result(status='completed', output_text=json.dumps({'name': name}))

    llm = install_provider(monkeypatch, Mock(side_effect=create))
    pool = multiprocessing.get_context('fork').Pool if real_pool else InlinePool
    monkeypatch.setattr(llm.multiprocessing, 'Pool', pool)
    prompter = LLMPrompter('https://example.invalid', 'private-key', 'mock',
        prompt_template_user='{{ name }}', max_attempts=2)
    prior = [{'prompt': 'earlier', 'response': None}]
    interactions = [prior]
    requests = [{'name': 'first'}, {'name': 'bad'}, {'name': 'last'}]
    assert prompter.process_parallel(requests, interactions=interactions) == [
        {'name': 'first'}, None, {'name': 'last'}]
    assert interactions == [prior,
        [{'prompt': '[user]\nfirst', 'response': '{"name": "first"}', 'accepted': True}],
        [{'prompt': '[user]\nbad', 'response': bad_text, 'accepted': False}] * 2,
        [{'prompt': '[user]\nlast', 'response': '{"name": "last"}', 'accepted': True}]]


def test_empty_parallel_requests_do_not_change_the_output_collection(monkeypatch):
    from test_llm_prompts import InlinePool
    from people_gator.engines.llm import LLMPrompter
    create = Mock()
    llm = install_provider(monkeypatch, create)
    monkeypatch.setattr(llm.multiprocessing, 'Pool', InlinePool)
    prompter = LLMPrompter('https://example.invalid', 'private-key', 'mock', prompt_template_user='empty')
    prior = [{'prompt': 'earlier', 'response': None}]
    interactions = [prior]
    assert prompter.process_parallel([], interactions=interactions) == []
    assert interactions == [prior]
    create.assert_not_called()


@pytest.mark.parametrize('mode, pool_sizes', [
    ('single', []), ('single_page_parallel', [4, 2]), ('single_document_parallel', [6]),
    ('sequential', []), ('page_parallel', [2, 1]), ('document_parallel', [3]),
])
def test_assignment_preserves_failed_faces_and_applies_successes(tmp_path, monkeypatch, mode, pool_sizes, caplog):
    from jinja2 import Template
    from test_face_assignment_text_entities import make_engine
    from test_llm_prompts import InlinePool

    engine = make_engine(tmp_path, mode)
    engine.llm_prompter.max_attempts = 2
    engine.llm_prompter.prompt_template_system = None
    single = mode.startswith('single')
    engine.llm_prompter.prompt_template_user = Template(
        '{{ face_coordinates | tojson }}' if single else '{{ faces | tojson }}')
    attempts = []

    def create(**request):
        payload = json.loads(rendered(request).splitlines()[-1])
        attempts.append(request)
        if len(attempts) in (2, 3):
            return responses_result(status='completed', output_text='private invalid JSON')
        name = f'Assigned {len(attempts)}'
        prediction = {'name_in_text': name, 'name_normalized': name}
        result = prediction if single else {'faces': [
            dict(id=face['id'], coordinates=face['coordinates'], **prediction) for face in payload]}
        return responses_result(status='completed', output_text=json.dumps(result))

    llm = install_provider(monkeypatch, create)
    monkeypatch.setattr(llm.multiprocessing, 'Pool', InlinePool)
    process_parallel = Mock(wraps=engine.llm_prompter.process_parallel)
    monkeypatch.setattr(engine.llm_prompter, 'process_parallel', process_parallel)
    doc = diagnostic_document()
    faces = doc.faces
    identities = [face.face_metadata.page_identity.identity for face in faces]
    original_names = [identity.name for identity in identities]
    assert engine.process_document(doc) is doc
    assert [len(call.kwargs['data_list']) for call in process_parallel.call_args_list] == pool_sizes

    batch_size = 1 if single else 2
    failed = faces[batch_size:2 * batch_size]
    expected_names = (['Assigned 1', original_names[1], 'Assigned 4', 'Assigned 5', 'Assigned 6', 'Assigned 7']
                      if single else ['Assigned 1'] * 2 + original_names[2:4] + ['Assigned 4'] * 2)
    assert [face.face_metadata.page_identity.identity for face in faces] == identities
    assert [identity.name for identity in identities] == expected_names
    for face in faces:
        records = face.face_metadata.prompts
        if face in failed:
            assert [record['response'] for record in records] == ['private invalid JSON'] * 2
            assert face.id in caplog.text
        else:
            assert len(records) == 1
            assert json.loads(records[0]['response'])
    assignment_warnings = [record for record in caplog.records
                           if record.name == 'people_gator.engines.face_assignment' and record.levelname == 'WARNING']
    warning, = assignment_warnings
    assert 'preserving existing identit' in warning.message
    assert 'private invalid JSON' not in caplog.text
