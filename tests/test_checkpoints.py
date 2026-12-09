"""Per-engine checkpoint pairs, trusted inspection and resume using local fixtures."""

from configparser import ConfigParser
from copy import copy
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import pickle
import re
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from people_gator.core.checkpoints import load_checkpoint, save_checkpoint


@pytest.fixture(autouse=True)
def processing_only(runtime_mode):
    if runtime_mode == 'client':
        pytest.skip('Checkpoint tests require processing extras')


def pipeline(tmp_path, monkeypatch, model='original', device='cpu'):
    from people_gator.core import document_parser
    config = ConfigParser()
    config['PARSE_FOLDER'] = {'PROCESSING_CHECKPOINTS': str(tmp_path / 'snapshots')}
    engines = []
    for i in range(3):
        config[f'ENGINE_{i}'] = {'METHOD': 'TEXT_ENTITY_DETECTION', 'MODEL_NAME': model}
        engine = Mock()
        engine.process_document.side_effect = lambda doc, i=i: mark(doc, i)
        engines.append(engine)
    monkeypatch.setattr(document_parser, 'engine_factory', Mock(side_effect=engines))
    return document_parser.DocumentParser(config, device, str(tmp_path)), engines, config


def mark(doc, index):
    result = copy(doc)
    result.name = f'{doc.name} {index}'
    return result


def snapshots(tmp_path):
    return sorted((tmp_path / 'snapshots').rglob('checkpoint.json'))


@pytest.mark.parametrize('fmt', ['alto', 'page'])
def test_native_checkpoint_pair(tmp_path, fmt):
    import cv2
    import numpy as np
    from people_gator.core.document_parser import DocumentParser
    from test_entity_matching import document, face, identity
    person = identity(entity_id='app-person')
    doc = document(fmt, linked=person)
    page, lazy_page = doc.page_layouts
    original_mention = page.text_entities[0]
    [(original_line, start, end)] = original_mention.spans
    region = page.regions[0]
    saved_face = face(page, person, source=region)
    doc.distribute_text_entity_identities()
    doc.consolidate_page_identities()
    saved_face.face_metadata.prompts.append({'prompt': 'Čapek', 'response': 'raw'})
    doc.extra = {'source_line': region.lines[0]}
    doc.entity_linking_journal.append({'state': 'created', 'targets': [doc.text_entity_clusters[0]]})
    pixels = np.full((8, 12, 3), 42, dtype=np.uint8)
    doc.page_images_dir = str(tmp_path)
    doc.page_images[page.id] = pixels
    assert cv2.imwrite(str(tmp_path / f'{lazy_page.id}.jpg'), pixels)
    stage = tmp_path / 'stage'
    metadata = {'next_step': 1, 'notes': ['Čapek', None]}
    save_checkpoint(stage, doc, metadata)

    assert {p.name for p in stage.iterdir()} == {'document.pkl', 'checkpoint.json'}
    with (stage / 'document.pkl').open('rb') as stream:
        assert pickle.load(stream).text_entities[0].name == 'Karel Čapek'
    _, info = load_checkpoint(stage / 'checkpoint.json')
    assert info == metadata
    parser = DocumentParser(ConfigParser(), 'cpu', str(tmp_path))
    restored = parser.process_document(None, resume_from_checkpoint=stage)
    page, lazy_page = restored.page_layouts
    cluster = restored.text_entity_clusters[0]
    assert cluster.text_entities[0] is page.text_entities[0]
    assert cluster.text_entities[1] is lazy_page.text_entities[0]
    assert restored.entity_linking_journal[0]['targets'][0] is cluster
    wrapper = page.faces[0].face_metadata.page_identity
    assert wrapper is page.text_entities[0].page_identity
    assert wrapper.identity is cluster.identity
    assert lazy_page.text_entities[0].page_identity is not wrapper
    assert lazy_page.text_entities[0].page_identity.identity is cluster.identity
    assert page.faces[0].source_region is page.regions[0]
    assert restored.extra['source_line'] is page.regions[0].lines[0]
    assert restored.extra['source_line'].transcription == region.lines[0].transcription
    restored_line = next(line for line in page.lines_iterator() if line.id == original_line.id)
    restored_mention = page.text_entities[0]
    assert restored_mention.context == original_mention.context
    assert restored_mention.spans == [(restored_line, start, end)]
    assert page.faces[0].face_metadata.prompts == saved_face.face_metadata.prompts
    assert set(restored.page_images) == {page.id}
    np.testing.assert_array_equal(restored.get_page_image(page), pixels)
    np.testing.assert_array_equal(restored.get_page_image(lazy_page), pixels)


@pytest.mark.parametrize('checkpoint_index', [0, 2])
def test_resume_with_current_settings_and_export(tmp_path, monkeypatch, checkpoint_index, caplog):
    from people_gator.core import document_parser
    from people_gator.core.layout import PeopleGatorDocument
    from people_gator.core.services import DateTimeService
    now = Mock(return_value=datetime(2026, 12, 3, 13, 38, 7, tzinfo=timezone.utc))
    monkeypatch.setattr(DateTimeService, 'get_datetime_now', now)
    parser, engines, _ = pipeline(tmp_path, monkeypatch)
    parser.db_api_service = Mock()
    imported = PeopleGatorDocument(id='doc', name='imported')
    app_import = Mock(return_value=imported)
    app_export = Mock()
    monkeypatch.setattr(document_parser, 'import_document', app_import)
    monkeypatch.setattr(document_parser, 'export_document', app_export)
    initial = PeopleGatorDocument()
    full = parser.process_document(initial, import_from_app=True, export_to_app=True)
    app_import.assert_called_once_with(initial, parser.db_api_service)
    app_export.assert_called_once_with(full, parser.db_api_service, drop_existing_annotations=False)
    assert full.name == 'imported 0 1 2'
    paths = snapshots(tmp_path)
    assert len(paths) == 3
    run_dir, = {path.parents[1] for path in paths}
    assert re.fullmatch(r'2026-12-03-13-38-07_[0-9a-f]{32}', run_dir.name)
    now.assert_called_once_with()
    for index, path in enumerate(paths):
        assert path.parent.name == f'{index + 1:04d}-Mock'
        result, metadata = load_checkpoint(path)
        assert result.name == engines[index].process_document.call_args.args[0].name + f' {index}'
        assert metadata == {'next_step': index + 1, 'last_completed': index, 'engine': 'Mock', 'document_id': 'doc'}
    copied = tmp_path / '6c0dc6f0478f4e3a9c61491fa82b1234' / paths[checkpoint_index].parent.name
    shutil.copytree(paths[checkpoint_index].parent, copied)
    # Only the copied pair is available at the resume path.
    (tmp_path / 'snapshots').rename(tmp_path / 'archived')
    resumed, engines, config = pipeline(tmp_path, monkeypatch, model='revised', device='gpu')
    resumed.db_api_service = parser.db_api_service
    config['PARSE_FOLDER']['PROCESSING_CHECKPOINTS'] = str(tmp_path / 'resumed')
    now.return_value = datetime(2026, 12, 3, 13, 38, 8, tzinfo=timezone.utc)
    clock_values = [10.0, 11.25, 30.0, 32.5] if checkpoint_index == 0 else []
    monkeypatch.setattr(document_parser, 'perf_counter', Mock(side_effect=clock_values))
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=document_parser.__name__):
        restored = resumed.process_document(None, resume_from_checkpoint=copied, import_from_app=checkpoint_index == 0,
                                            export_to_app=True, drop_existing_annotations=True)
    expected_durations = [
        'Document doc: engine Mock completed in 1.25 s',
        'Document doc: engine Mock completed in 2.50 s',
    ] if checkpoint_index == 0 else []
    assert [message for message in caplog.messages if 'engine Mock completed' in message] == expected_durations
    assert restored.name == full.name
    assert app_import.call_count == 1
    app_export.assert_called_with(restored, parser.db_api_service, drop_existing_annotations=True)
    assert [engine.process_document.call_count for engine in engines] == [int(i > checkpoint_index) for i in range(3)]
    resumed_paths = sorted((tmp_path / 'resumed').rglob('checkpoint.json'))
    assert len(resumed_paths) == 2 - checkpoint_index
    if resumed_paths:
        resumed_run_dir, = {path.parents[1] for path in resumed_paths}
        assert re.fullmatch(r'2026-12-03-13-38-08_[0-9a-f]{32}', resumed_run_dir.name)
        assert [path.parent.name for path in resumed_paths] == ['0002-Mock', '0003-Mock']
    assert not (tmp_path / 'snapshots').exists()


def test_independent_runs_and_skipped_engine_sections(tmp_path, monkeypatch):
    from people_gator.core import document_parser, services
    from people_gator.core.layout import PeopleGatorDocument
    earlier = datetime(2026, 12, 3, 13, 38, 7, 100000, tzinfo=timezone.utc)
    later = datetime(2026, 12, 3, 13, 38, 8, tzinfo=timezone.utc)
    same_second = earlier.replace(microsecond=900000)
    clock = Mock()
    clock.now.side_effect = [later, earlier, same_second]
    monkeypatch.setattr(services, 'datetime', clock)
    config = ConfigParser()
    config.read_dict({'PARSE_FOLDER': {'PROCESSING_CHECKPOINTS': str(tmp_path / 'snapshots')},
                      'ENGINE_0': {}, 'ENGINE_1': {'METHOD': 'TEXT_ENTITY_DETECTION'}})
    engine = Mock()
    engine.process_document.side_effect = lambda doc: doc
    monkeypatch.setattr(document_parser, 'engine_factory', Mock(side_effect=[None, engine]))
    parser = document_parser.DocumentParser(config, 'cpu', str(tmp_path))
    for name in ('later', 'earlier', 'same second'):
        parser.process_document(PeopleGatorDocument(name=name))
    assert clock.now.call_args_list == [call(timezone.utc)] * 3
    first, second, third = snapshots(tmp_path)
    for path in (first, second):
        assert re.fullmatch(r'2026-12-03-13-38-07_[0-9a-f]{32}', path.parents[1].name)
    assert first.parents[1] != second.parents[1]
    assert re.fullmatch(r'2026-12-03-13-38-08_[0-9a-f]{32}', third.parents[1].name)
    restored = list(map(load_checkpoint, (first, second, third)))
    assert {doc.name for doc, _ in restored[:2]} == {'earlier', 'same second'}
    assert restored[2][0].name == 'later'
    assert [info['next_step'] for _, info in restored] == [1, 1, 1]


@pytest.mark.parametrize('failure', ['engine', 'save'])
def test_failure_leaves_previous_stage_usable(tmp_path, monkeypatch, failure, caplog):
    from people_gator.core import document_parser
    from people_gator.core.layout import PeopleGatorDocument
    parser, engines, _ = pipeline(tmp_path, monkeypatch)
    engine_error = RuntimeError('engine failed')

    def fail(doc):
        doc.name = 'partial'
        if failure == 'engine':
            raise engine_error
        doc.unpickleable = lambda: None
        return doc

    engines[1].process_document.side_effect = fail
    with caplog.at_level(logging.INFO, logger=document_parser.__name__):
        with pytest.raises(RuntimeError if failure == 'engine' else (AttributeError, pickle.PicklingError)) as error:
            parser.process_document(PeopleGatorDocument(id='doc', name='before'))
    completions = [message for message in caplog.messages if message.startswith('Document doc: engine Mock completed')]
    assert len(completions) == (1 if failure == 'engine' else 2)
    if failure == 'engine':
        assert error.value is engine_error
    engines[2].process_document.assert_not_called()
    path, = snapshots(tmp_path)
    assert load_checkpoint(path)[0].name == 'before 0'
    engines[1].process_document.side_effect = lambda doc: mark(doc, 1)
    assert parser.process_document(None, resume_from_checkpoint=path).name == 'before 0 1 2'


@pytest.mark.parametrize('filename,contents,error', [
    ('document.pkl', None, FileNotFoundError), ('document.pkl', b'invalid', pickle.UnpicklingError),
    ('checkpoint.json', b'{', json.JSONDecodeError), ('checkpoint.json', b'{}', KeyError),
])
def test_resume_surfaces_read_errors(tmp_path, monkeypatch, filename, contents, error):
    from people_gator.core.layout import PeopleGatorDocument
    parser, engines, _ = pipeline(tmp_path, monkeypatch)
    stage = tmp_path / 'stage'
    save_checkpoint(stage, PeopleGatorDocument(), {'next_step': 1})
    damaged = stage / filename
    if contents is None:
        damaged.unlink()
    else:
        damaged.write_bytes(contents)
    with pytest.raises(error):
        parser.process_document(None, resume_from_checkpoint=stage)
    assert not any(engine.process_document.called for engine in engines)


def test_inspect_pair_without_processing(tmp_path, monkeypatch, capsys):
    from test_entity_matching import document, face, identity
    from user_scripts import inspect_checkpoint as cli
    person = identity(entity_id='app-person')
    doc = document(linked=person)
    page = doc.page_layouts[0]
    face(page, person, source=page.regions[0])
    stage = tmp_path / '6c0dc6f0478f4e3a9c61491fa82b1234' / '0001-FaceDetectionYoloEngine'
    save_checkpoint(stage, doc, {'next_step': 1})
    before = {p: p.read_bytes() for p in stage.iterdir()}
    output = tmp_path / 'diagnostics' / 'selected.json'
    monkeypatch.setattr(sys, 'argv', ['inspect_checkpoint', str(stage), '--details', 'entities', '--output-path', str(output)])
    assert cli.main() == 0
    selected = json.loads(output.read_text())
    assert output.read_text(encoding='utf-8') == json.dumps(selected, ensure_ascii=True, indent=2) + '\n'
    assert selected['clusters'][0]['mentions'] == [0, 1]
    assert selected['pages'][0]['mentions'][0]['source_spans'] == [
        dict(line_id='l3', start=0, end=len(doc.text_entities[0].name))]
    assert 'ocr' not in selected['pages'][0]
    assert 'regions' not in selected['pages'][0]
    monkeypatch.setattr(sys, 'argv', ['inspect_checkpoint', str(stage / 'checkpoint.json')])
    assert cli.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report['next_step'] == 1
    assert report['summary']['faces'] == 1
    assert report['pages'][0]['ocr'][0]['text'] == page.regions[0].lines[0].transcription
    assert report['pages'][0]['faces'][0]['source_region_id'] == page.regions[0].id
    assert report['pages'][0]['faces'][0]['entity_id'] == 'app-person'
    alias = tmp_path / 'report.json'
    alias.hardlink_to(stage / 'document.pkl')
    for input_file in (*before, alias):
        monkeypatch.setattr(sys, 'argv', ['inspect_checkpoint', str(stage), '--output-path', str(input_file)])
        with pytest.raises(SystemExit):
            cli.main()
    monkeypatch.setattr(sys, 'argv', ['inspect_checkpoint', str(stage), '--output-path', str(output.parent)])
    with pytest.raises(OSError):
        cli.main()
    assert {p: p.read_bytes() for p in stage.iterdir()} == before


def test_inspect_geometry_and_optional_face_and_entity_fields(tmp_path):
    import numpy as np
    from test_entity_matching import add_cluster, document, face, identity, page_identity
    from people_gator.core.layout import Position
    from user_scripts.inspect_checkpoint import inspect_checkpoint

    doc = document(linked=identity(entity_id='cluster'))
    first, second = doc.page_layouts
    first.text_entities[0].page_identity = page_identity(identity(entity_id='mention'))
    second.text_entities[0].page_identity = page_identity()
    second.text_entities[0].page_identity.identity = None
    add_cluster(doc, name='Unlinked')
    source = first.regions[0]
    line = source.lines[0]
    line.polygon = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.int32)
    line.baseline = [(1, 4), (3, 4)]
    line.heights = None
    linked = face(first, identity('Linked face', 'face'), source=source)
    meta = linked.face_metadata
    meta.left_eye_position = Position(np.int32(1), np.float32(2.5))
    meta.right_eye_position = Position(3, 4)
    meta.nose_position = None
    meta.left_mouth_corner_position = Position(5, 6)
    meta.right_mouth_corner_position = Position(7, 8)
    face(first, suffix='no-metadata').face_metadata = None
    face(first, suffix='no-page-identity').face_metadata.page_identity = None
    face(first, suffix='no-identity').face_metadata.page_identity.identity = None

    stage = tmp_path / 'stage'
    save_checkpoint(stage, doc, {'next_step': 1})
    report = json.loads(json.dumps(inspect_checkpoint(stage), allow_nan=False))
    assert report['summary']['resolved_identities'] == 3
    assert [c['entity_id'] for c in report['clusters']] == ['cluster', None]
    assert [m['entity_id'] for p in report['pages'] for m in p['mentions']] == ['mention', None, None]
    page = report['pages'][0]
    ocr = page['ocr'][0]
    assert ocr['polygon'] == [[1, 2], [3, 4], [5, 6]]
    assert ocr['baseline'] == [[1, 4], [3, 4]]
    assert ocr['heights'] is None
    assert [(r['id'], r['source_region_id']) for r in page['regions']] == [
        (region.id, source.id if region is linked else None) for region in first.regions]
    linked_face, no_metadata, no_page_identity, no_identity = page['faces']
    assert linked_face == {
        'id': linked.id, 'name': 'Linked face', 'entity_id': 'face', 'source_region_id': source.id,
        'landmarks': {'left_eye_position': {'x': 1, 'y': 2.5}, 'right_eye_position': {'x': 3, 'y': 4},
                      'nose_position': None, 'left_mouth_corner_position': {'x': 5, 'y': 6},
                      'right_mouth_corner_position': {'x': 7, 'y': 8}},
    }
    for unlinked in (no_metadata, no_page_identity, no_identity):
        assert unlinked['name'] is None and unlinked['entity_id'] is None and unlinked['source_region_id'] is None
    assert no_metadata['landmarks'] == dict.fromkeys(linked_face['landmarks'])
    assert no_page_identity['landmarks']['nose_position'] == no_identity['landmarks']['nose_position'] == {'x': 10, 'y': 10}


@pytest.mark.parametrize('mode', ['cli', 'ini', 'override', 'empty', 'absent', 'disable'])
def test_cli_configuration_and_resume_outputs(tmp_path, monkeypatch, mode):
    from people_gator.core import document_parser
    from user_scripts import parse_folder
    source_dir = tmp_path / 'input'
    source_dir.mkdir()
    source = Path(__file__).parent / 'resources' / 'text_chunking' / 'input.page.xml'
    shutil.copyfile(source, source_dir / 'input.xml')
    config = ConfigParser()
    config.read_dict({'PARSE_FOLDER': {'INPUT_XML_PATH': str(source_dir)},
                     'ENGINE_A': {'METHOD': 'TEXT_ENTITY_DETECTION'},
                     'ENGINE_B': {'METHOD': 'TEXT_ENTITY_DETECTION'}})
    ini_dir = tmp_path / 'ini-checkpoints'
    cli_dir = tmp_path / 'cli-checkpoints'
    if mode in ('ini', 'override', 'disable'): config['PARSE_FOLDER']['PROCESSING_CHECKPOINTS'] = str(ini_dir)
    if mode == 'empty': config['PARSE_FOLDER']['PROCESSING_CHECKPOINTS'] = ''
    config_path = tmp_path / 'pipeline.ini'
    with config_path.open('w') as target: config.write(target)
    engines = []
    def factory(*args, **kwargs):
        engine = Mock()
        engine.process_document.side_effect = lambda d: d
        engines.append(engine)
        return engine
    monkeypatch.setattr(document_parser, 'engine_factory', factory)
    args = ['peoplegator', '--config', str(config_path), '--output-xml-path', str(tmp_path / 'output')]
    if mode in ('cli', 'override'): args += ['--processing-checkpoints=' + str(cli_dir)]
    if mode == 'disable': args += ['--processing-checkpoints', '']
    monkeypatch.setattr(sys, 'argv', args)
    assert parse_folder.main() == 0
    expected = cli_dir if mode in ('cli', 'override') else ini_dir
    paths = sorted(expected.rglob('checkpoint.json'))
    assert len(paths) == (2 if mode in ('cli', 'ini', 'override') else 0)
    if mode in ('cli', 'override', 'empty', 'absent', 'disable'):
        assert not ini_dir.exists()
    if paths:
        monkeypatch.setattr(parse_folder, 'load_document', Mock(side_effect=AssertionError('must not reload XML')))
        monkeypatch.setattr(sys, 'argv', ['peoplegator', '--config', str(config_path),
            '--resume-from-checkpoint', str(paths[0]), '--processing-checkpoints', '',
            '--output-xml-path', str(tmp_path / 'resumed')])
        assert parse_folder.main() == 0
        assert [e.process_document.call_count for e in engines[-2:]] == [0, 1]
        from lxml import etree
        original = next((tmp_path / 'output').glob('*.xml'))
        resumed = next((tmp_path / 'resumed').glob('*.xml'))
        def normalized(path):
            tree = etree.parse(str(path))
            for element in tree.findall('.//{*}Metadata'): element.getparent().remove(element)
            return etree.tostring(tree, method='c14n')
        assert normalized(original) == normalized(resumed)
        assert len(list(expected.rglob('checkpoint.json'))) == 2


@pytest.mark.parametrize('fmt', ['alto', 'page'])
@pytest.mark.parametrize('state', ['created', 'uncertain'])
def test_creation_receipt_preserves_post_descriptions_on_checkpoint_resume(tmp_path, monkeypatch, fmt, state):
    from test_entity_matching import candidate, decision, document
    from people_gator.core.db import DatabaseApiService
    from people_gator.core.document_parser import DocumentParser, engine_factory
    from people_gator.core import document_parser
    prompt = tmp_path / 'link.json'
    prompt.write_text(json.dumps({'user': '{{ name }} {{ context }} {{ entities }}'}))
    config = ConfigParser()
    config.read_dict({'PARSE_FOLDER': {'PROCESSING_CHECKPOINTS': str(tmp_path / 'snapshots')},
        'ENGINE_LINK': {'METHOD': 'ENTITY_MATCHING', 'PROMPT_TEMPLATE_PATH': str(prompt),
                        'API_KEY': 'private-key-123456', 'API_URL': 'https://example.invalid', 'MODEL_NAME': 'mock'}})
    db = object.__new__(DatabaseApiService)
    db.api_url = 'https://example.invalid'
    db.connector = Mock()
    db.connector.get.return_value = SimpleNamespace(status_code=200, json=lambda: {'items': []})
    doc = document(fmt)
    receipt_snapshots = []

    def post(url, *, json):
        receipt_snapshots.extend(dict(receipt) for receipt in doc.entity_linking_journal)
        if state == 'uncertain':
            raise TimeoutError('outcome unknown')
        created = candidate('created', description='Karel Čapek byl český spisovatel.',
                            short_description='Český spisovatel.')
        return SimpleNamespace(status_code=201, json=lambda: created)

    db.connector.post.side_effect = post
    engine = engine_factory(config['ENGINE_LINK'], str(tmp_path), 'cpu', db)
    engine.llm_prompter = Mock(return_value=decision('create'))
    monkeypatch.setattr(document_parser, 'engine_factory', Mock(return_value=engine))
    parser = DocumentParser(config, 'cpu', str(tmp_path))
    parser.process_document(doc)
    assert db.connector.post.call_count == 1
    payload = db.connector.post.call_args.kwargs['json']
    at_post, = receipt_snapshots
    assert at_post['state'] == 'uncertain' and at_post['entity_id'] is None
    assert at_post['description'] == payload['description'] == 'Karel Čapek byl český spisovatel.'
    assert at_post['short_description'] == payload['short_description'] == 'Český spisovatel.'
    path, = snapshots(tmp_path)
    engine.process_document = Mock(side_effect=AssertionError('completed linker must not rerun'))
    restored = parser.process_document(None, resume_from_checkpoint=path)
    cluster = restored.text_entity_clusters[0]
    receipt, = restored.entity_linking_journal
    expected_id = 'created' if state == 'created' else None
    assert receipt['targets'][0] is cluster
    assert receipt['state'] == state and receipt['entity_id'] == expected_id
    assert receipt['source']['description'] == 'Czech writer'
    assert receipt['source']['short_description'] == 'writer'
    assert receipt['description'] == payload['description']
    assert receipt['short_description'] == payload['short_description']
    assert (cluster.identity.peoplegator_id if cluster.identity is not None else None) == expected_id
    assert db.connector.post.call_count == 1


def test_unfinished_checkpoint_wrong_engine_warns_and_uses_next_step(tmp_path, monkeypatch, caplog):
    from people_gator.core.layout import PeopleGatorDocument

    stage = tmp_path / 'unfinished'
    save_checkpoint(stage, PeopleGatorDocument(name='before'),
                    {'engine': 'LLMTextEntityDetectionEngine', 'unfinished': True,
                     'last_completed': 0, 'next_step': 1})
    parser, engines, _ = pipeline(tmp_path, monkeypatch)

    result = parser.process_document(None, resume_from_checkpoint=stage)

    engines[0].process_document.assert_not_called()
    assert result.name == 'before 1 2'
    assert any(record.levelno == logging.WARNING
               and 'next_step=1 does not point to a text detection engine' in record.message
               for record in caplog.records)


@pytest.mark.parametrize('error', [PermissionError('read-only checkpoint storage'),
                                   pickle.PicklingError('cannot serialize document')])
def test_unfinished_checkpoint_write_failure_keeps_detection_context(tmp_path, monkeypatch, caplog, error):
    from people_gator.engines.text_entity_detection import TextEntityDetectionError
    from test_text_entity_detection import document, engine

    detector = engine(MAX_ATTEMPTS='1')
    parser, engines, _ = pipeline(tmp_path, monkeypatch)
    detector.llm_prompter = Mock(return_value=None)
    parser.engines = [detector, engines[1]]
    if isinstance(error, PermissionError):
        monkeypatch.setattr(Path, 'mkdir', Mock(side_effect=error))
    else:
        monkeypatch.setattr(pickle, 'dump', Mock(side_effect=error))

    with pytest.raises(type(error)) as raised:
        parser.process_document(document('Karel came'))

    assert raised.value is error
    assert isinstance(raised.value.__context__, TextEntityDetectionError)
    assert 'chunk 0' in str(raised.value.__context__)
    assert 'Saved unfinished text detection checkpoint' not in caplog.text
    engines[1].process_document.assert_not_called()
    assert not snapshots(tmp_path)


def test_cli_detection_failure_skips_output_and_disabled_saving(tmp_path, monkeypatch):
    from people_gator.engines import llm
    from test_text_entity_detection import document
    from user_scripts import parse_folder

    prompt = Path(__file__).parent / 'resources' / 'text_entity_detection' / 'prompt.json'
    config = tmp_path / 'pipeline.ini'
    config.write_text(f'[PARSE_FOLDER]\nPROCESSING_CHECKPOINTS = {tmp_path / "snapshots"}\n'
                      f'[ENGINE_1]\nMETHOD = TEXT_ENTITY_DETECTION\n'
                      f'PROMPT_TEMPLATE_PATH = {prompt}\nMAX_ATTEMPTS = 1\n', encoding='utf-8')
    doc = document('Karel came')
    monkeypatch.setattr(parse_folder, 'load_document', Mock(return_value=doc))
    provider = Mock(side_effect=OSError('provider unavailable'))
    monkeypatch.setattr(llm, 'OpenAI', Mock(return_value=SimpleNamespace(responses=SimpleNamespace(create=provider))))
    output = tmp_path / 'output'
    monkeypatch.setattr(sys, 'argv', ['peoplegator', '--config', str(config), '--processing-checkpoints', '',
                                     '--output-xml-path', str(output)])

    with pytest.raises(RuntimeError, match='chunk 0'):
        parse_folder.main()

    assert not output.exists()
    assert not snapshots(tmp_path)
    chunk, = doc.text_chunks.chunks
    assert len(chunk.llm_interactions) == 1
    assert chunk.llm_interactions[0]['accepted'] is False
