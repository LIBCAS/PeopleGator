"""Per-unit recovery, safe reasons and normal final output after linking failures."""

from copy import deepcopy
import json
import logging
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from processing_fixtures import UNKNOWN_PERSON_FIELDS, responses_result

from test_entity_matching import (
    engine, processing_only, add_cluster, candidate, decision, document, face,
    face_only, identity, page_identity,
)


@pytest.mark.parametrize('bad, entity_type, reason', [
    ({'item_id': 1}, 'person', 'invalid/unavailable candidate index'),
    ({'name': 'private-wrong-name'}, 'person', 'candidate name mismatch'),
    ({}, 'organization', 'non-person candidate'),
    ({'action': 'create', 'item_id': None, 'name': 'private-wrong-name'},
     'person', 'invalid create proposal'),
    ({'action': 'unsupported-private-action'}, 'person', 'invalid/unusable LLM decision schema'),
])
def test_unit_12_safe_validation_reason_and_later_success(engine, caplog, bad, entity_type, reason):
    doc = face_only(*(identity('private-manual', f'manual-{i}') for i in range(12)),
                    identity('private-proposal'), identity('private-later'))
    before = [deepcopy(f.face_metadata.to_dict()) for f in doc.faces]
    hit = candidate(entity_id='first-hit', name='private-candidate', entity_type=entity_type)
    later_hit = dict(hit, entity_id='existing', entity_type='person')
    engine.db_api_service.search_people.side_effect = [{'items': [hit]}, {'items': [later_hit]}]
    engine.db_api_service.get_person_info.side_effect = [hit, later_hit]
    payload = dict(action='select', source_is_person=True, item_id=0,
                   name=hit['name'], reason='private-reason OCR caption',
                   short_description='Český spisovatel.', description='Karel Čapek byl český spisovatel.',
                   **UNKNOWN_PERSON_FIELDS)
    engine.llm_prompter.side_effect = [dict(payload, **bad), dict(payload)]
    with caplog.at_level(logging.DEBUG):
        assert engine.process_document(doc) is doc
    assert [f.face_metadata.to_dict() for f in doc.faces[:13]] == before[:13]
    assert doc.faces[-1].face_metadata.page_identity.identity.peoplegator_id == 'existing'
    assert f'Entity unit 12: LLM decision failed (_MatchingValidationError): {reason}' in caplog.text
    if bad.get('action') != 'create':
        assert 'candidate_count=1' in caplog.text
    if reason in ('candidate name mismatch', 'non-person candidate'):
        assert 'candidate_index=0' in caplog.text
    assert '14 processed; 13 linked; 1 failed; 0 skipped' in caplog.text
    assert 'private-' not in caplog.text
    engine.db_api_service.create_person.assert_not_called()
    assert engine.llm_prompter.call_count == 2


@pytest.mark.parametrize('failure, expected_stage, expected_reason', [
    ('search', 'candidate retrieval', 'external request or response processing error'),
    ('search_payload', 'candidate retrieval', 'invalid candidate search response'),
    ('search_hit', 'candidate retrieval', 'invalid candidate search hit'),
    ('details', 'candidate retrieval', 'external request or response processing error'),
    ('details_payload', 'candidate retrieval', 'invalid candidate details response'),
    ('llm_request', 'LLM decision', 'LLM request exhausted without a usable response'),
    ('llm_response', 'LLM decision', 'invalid/unusable LLM response after retries'),
    ('pydantic', 'LLM decision', 'invalid/unusable response schema'),
    ('create', 'entity creation', 'external request or response processing error'),
    ('create_payload', 'entity creation', 'invalid entity create response'),
])
def test_request_failures_preserve_unit_and_continue_without_fallback(
        engine, caplog, failure, expected_stage, expected_reason):
    from people_gator.engines.entity_matching import EntityMatchingResult
    from people_gator.engines.llm import LLMRequestError, LLMResponseError
    from pydantic import ValidationError
    from requests.exceptions import ConnectionError

    person = identity()
    doc = document(linked=person)
    first = doc.text_entity_clusters[0]
    first.text_entities[0].page_identity = page_identity(person)
    attached = face(doc.page_layouts[0], person)
    timestamp = '2026-01-01T00:00:00+00:00'
    attached.face_metadata.creation_date_time = timestamp
    attached.face_metadata.page_identity.creation_date_time = timestamp
    before = deepcopy(attached.face_metadata.to_dict())
    wrapper = first.text_entities[0].page_identity
    later = add_cluster(doc, name='private-later')
    later_decision = decision('create', name=later.identity.name,
                              short_description='Francouzský malíř.', description='Byl francouzským malířem.')
    error = ConnectionError('private-credential private-OCR private-caption private-response')
    engine.llm_prompter.side_effect = [decision('create'), later_decision]
    engine.db_api_service.create_person.side_effect = [{'entity_id': 'first'}, {'entity_id': 'later'}]
    if failure.startswith('search'):
        bad = error if failure == 'search' else None if failure == 'search_payload' else {'items': [None]}
        engine.db_api_service.search_people.side_effect = [bad, {'items': []}]
    if failure.startswith('details'):
        engine.db_api_service.search_people.side_effect = [{'items': [{'entity_id': 'bad'}]}, {'items': []}]
        engine.db_api_service.get_person_info.side_effect = [error if failure == 'details' else {'private': 'OCR'}]
    if failure.startswith('search') or failure.startswith('details'):
        engine.llm_prompter.side_effect = [later_decision]
        engine.db_api_service.create_person.side_effect = [{'entity_id': 'later'}]
    if failure in ('llm_request', 'llm_response', 'pydantic'):
        if failure == 'pydantic':
            try:
                EntityMatchingResult.model_validate({'private': 'private-response'})
            except ValidationError as exc:
                error = exc
        else:
            error = (LLMRequestError if failure == 'llm_request' else LLMResponseError)('private-payload')
        engine.llm_prompter.side_effect = [error, later_decision]
        engine.db_api_service.create_person.side_effect = [{'entity_id': 'later'}]
    if failure.startswith('create'):
        engine.db_api_service.create_person.side_effect = [error if failure == 'create' else None, {'entity_id': 'later'}]
    with caplog.at_level(logging.DEBUG):
        assert engine.process_document(doc) is doc
    assert first.identity is person and person.peoplegator_id is None
    assert first.text_entities[0].page_identity is wrapper and wrapper.identity is person
    assert first.text_entities[1].page_identity.identity.peoplegator_id is None
    assert attached.face_metadata.to_dict() == before
    assert later.identity.peoplegator_id == 'later'
    assert expected_stage + ' failed (' in caplog.text and expected_reason in caplog.text
    assert '2 processed; 1 linked; 1 failed; 0 skipped' in caplog.text
    assert 'private-' not in caplog.text and 'Karel Čapek' not in caplog.text
    if failure in ('search', 'details', 'create'):
        assert 'ConnectionError' in caplog.text
    assert 'HTTP status=' not in caplog.text
    if failure.startswith('create'):
        receipt = doc.entity_linking_journal[0]
        assert receipt['state'] == 'uncertain' and receipt['entity_id'] is None
        assert 'manual reconciliation' in caplog.text
        assert engine.db_api_service.create_person.call_count == 2
        engine.process_document(doc)
        assert engine.db_api_service.create_person.call_count == 2
        assert receipt is doc.entity_linking_journal[0] and first.identity.peoplegator_id is None
        assert '2 processed; 1 linked; 0 failed; 1 skipped' in caplog.text
    else:
        engine.db_api_service.create_person.assert_called_once_with(
            name=later.identity.name, aliases=[], description='Byl francouzským malířem.',
            short_description='Francouzský malíř.', **UNKNOWN_PERSON_FIELDS)


@pytest.mark.parametrize('failure', ['status', 'invalid-json', 'invalid-entity', 'transport'])
def test_failed_description_patch_preserves_link_and_previous_candidate_state(engine, caplog, failure):
    from people_gator.core.db import DatabaseApiService

    doc = document()
    later = add_cluster(doc, description='Czech writer')
    record = candidate(birth_date='1890')
    service = object.__new__(DatabaseApiService)
    service.api_url = 'https://example.invalid/'
    service.connector = Mock()
    search = NS(status_code=200, json=lambda: {'items': [{'entity_id': 'existing'}]})
    service.connector.get.side_effect = [search, NS(status_code=200, json=lambda: record), search]
    if failure == 'transport':
        service.connector.patch.side_effect = OSError('private-patch-response')
    elif failure == 'invalid-entity':
        service.connector.patch.return_value = NS(status_code=200, json=lambda: dict(record, entity_id='different'), text=json.dumps(record))
    else:
        service.connector.patch.return_value = NS(
            status_code=503 if failure == 'status' else 200,
            text='synthetic PATCH failure response',
            json=Mock(side_effect=ValueError('private-patch-response')),
        )
    engine.db_api_service = service
    engine.llm_prompter.side_effect = [
        decision('select', 0, birth_date='1890-01'),
        decision('select', 0, short_description='Český spisovatel.', description='Byl českým spisovatelem.',
                 birth_date='1890-01'),
    ]

    engine.process_document(doc)

    assert doc.text_entity_clusters[0].identity.peoplegator_id == later.identity.peoplegator_id == 'existing'
    assert service.connector.patch.call_count == 2
    assert any('Entity unit 0: person update failed' in record.message and record.levelno >= logging.WARNING
               for record in caplog.records)
    assert 'private-patch-response' not in caplog.text
    later_candidate = engine.llm_prompter.call_args.kwargs['data']['entities'][0]
    assert later_candidate['description'] == 'Czech writer' and later_candidate['short_description'] == ''
    assert later_candidate['birth_date'] == later.identity.birth_date == '1890'


@pytest.mark.parametrize('interrupt', [KeyboardInterrupt, SystemExit])
def test_interrupts_still_propagate(engine, interrupt):
    doc = document()
    engine.llm_prompter.side_effect = interrupt()
    with pytest.raises(interrupt):
        engine.process_document(doc)
    engine.db_api_service.create_person.assert_not_called()


@pytest.mark.parametrize('fmt', ['alto', 'page'])
@pytest.mark.parametrize('failure', ['selection', 'request', 'response'])
def test_parse_folder_exports_failed_face_diagnostics_and_normal_outputs(
        tmp_path, monkeypatch, caplog, fmt, failure):
    import shutil
    import sys
    import cv2
    import numpy as np
    from lxml import etree
    from people_gator.core import document_parser
    from user_scripts import parse_folder
    from test_face_prompts import install_provider
    from pathlib import Path
    doc = document(fmt)
    doc.text_entity_clusters = []
    for page in doc.page_layouts:
        page.text_entities = []
        face(page)
        doc.page_images[page.id] = np.full((*page.page_size, 3), 255, dtype=np.uint8)
    first, later = doc.faces
    later.face_metadata.page_identity.identity.name = 'private-later'
    earlier = dict(engine='LLM_FACE_ASSIGNMENT', prompt='private-earlier', response='private-earlier')
    first.face_metadata.prompts.append(earlier)
    # ALTO enrichment reads the original tree. PAGE fixtures use PAGE output;
    # source-less face ALTO conversion has a documented, unrelated namespace bug.
    if fmt == 'alto':
        source = tmp_path / 'source'
        source.mkdir()
        for page in doc.page_layouts:
            shutil.copyfile(Path(__file__).parent / 'resources/text_chunking/input.alto.xml', source / (page.id + '.xml'))
        doc.alto_xmls_dir = str(source)
    hit = candidate()
    db = Mock()
    db.search_people.return_value = {'items': [hit]}
    db.get_person_info.return_value = hit
    monkeypatch.setattr(document_parser, 'DatabaseApiService', Mock(return_value=db))
    valid = dict(action='select', source_is_person=True, item_id=0, name=hit['name'], reason='private-reason',
                 short_description='Český spisovatel.', description='Karel Čapek byl český spisovatel.',
                   **UNKNOWN_PERSON_FIELDS)
    invalid = dict(valid, name='private-mismatched-name')
    raw = json.dumps(invalid, ensure_ascii=False) if failure == 'selection' else '{private-malformed-response'
    attempts = 1 if failure == 'selection' else 3
    failed_response = OSError('private-provider-payload') if failure == 'request' else responses_result(status='completed', output_text=raw)
    provider = Mock(side_effect=[*[failed_response] * attempts, responses_result(status='completed', output_text=json.dumps(valid))])
    install_provider(monkeypatch, provider)
    config = tmp_path / 'config.ini'
    prompt = tmp_path / 'prompt.json'
    prompt.write_text(json.dumps({'user': '{{ name }} {{ context }} {{ entities }}'}))
    outputs = {name: tmp_path / name for name in ('xml', 'alto', 'renders', 'prompts')}
    config.write_text(f'''[PARSE_FOLDER]
OUTPUT_XML_PATH = {outputs['xml']}
OUTPUT_ALTO_PATH = {outputs['alto'] if fmt == 'alto' else ''}
OUTPUT_RENDER_PATH = {outputs['renders']}
OUTPUT_FACE_PROMPTS_PATH = {outputs['prompts']}
[DB_API]
API_URL = https://example.invalid
[ENGINE_1]
METHOD = ENTITY_MATCHING
PROMPT_TEMPLATE_PATH = {prompt}
API_KEY = private-api-key
''')
    monkeypatch.setattr(sys, 'argv', ['peoplegator', '--config', str(config), '--device', 'cpu', '--console-logging-level', 'DEBUG'])
    monkeypatch.setattr(parse_folder, 'load_document', Mock(return_value=doc))
    with caplog.at_level(logging.DEBUG):
        assert parse_folder.main() == 0
    assert first.face_metadata.page_identity.identity.peoplegator_id is None
    assert later.face_metadata.page_identity.identity.peoplegator_id == 'existing'
    records = first.face_metadata.prompts
    assert records[0] == earlier and len(records) == attempts + 1
    assert all(r['response'] == (None if failure == 'request' else raw) for r in records[1:])
    assert all(r['engine'] == 'ENTITY_MATCHING' and 'Karel Čapek' in r['prompt'] for r in records[1:])
    exported = [json.loads(p.read_text(encoding='utf-8')) for p in outputs['prompts'].glob('*.json')]
    assert records in exported and later.face_metadata.prompts in exported and len(exported) == 2
    for name in (('xml', 'alto') if fmt == 'alto' else ('xml',)):
        files = list(outputs[name].glob('*.xml'))
        assert len(files) == 2
        for path in files:
            etree.parse(str(path))
    for page in doc.page_layouts:
        assert cv2.imread(str(outputs['renders'] / (page.id + '.jpg'))) is not None
    db.create_person.assert_not_called()
    assert 'private-' not in caplog.text and 'Karel Čapek' not in caplog.text
    assert '2 processed; 1 linked; 1 failed; 0 skipped' in caplog.text


def test_zero_candidates_invalid_selection_and_summary_skips(engine, caplog):
    doc = face_only(identity('first'), identity('later'), identity('unknown'), identity('protected', 'keep'))
    engine.llm_prompter.side_effect = [decision('select', 0), decision()]
    with caplog.at_level(logging.DEBUG):
        assert engine.process_document(doc) is doc
    assert 'invalid/unavailable candidate index; candidate_count=0; candidate_index=0' in caplog.text
    assert '4 processed; 1 linked; 1 failed; 2 skipped' in caplog.text
    engine.db_api_service.create_person.assert_not_called()


@pytest.mark.parametrize('operation', ['search_people', 'get_person_info', 'create_person'])
def test_app_status_is_reported_safely_at_the_database_boundary(caplog, operation):
    from requests import Response
    from people_gator.core.db import DatabaseApiService

    service = object.__new__(DatabaseApiService)
    service.api_url = 'https://example.invalid/'
    service.connector = Mock()
    response = Response()
    response.status_code = 503
    response.reason = 'private-response'
    service.connector.get.return_value = service.connector.post.return_value = response
    request = {
        'search_people': service.search_people,
        'get_person_info': service.get_person_info,
        'create_person': service.create_person,
    }[operation]

    assert request('private-query') is None
    assert f'Database operation {operation} failed (HTTP 503)' in caplog.text
    assert 'private' not in caplog.text


@pytest.mark.parametrize('llm_fails', [False, True])
def test_face_interaction_storage_failure_propagates(engine, caplog, llm_fails):
    from people_gator.engines.llm import LLMRequestError
    doc = face_only(identity(), identity('Later'))
    storage_error = RuntimeError('private-storage-payload')
    storage = Mock()
    storage.extend.side_effect = storage_error
    doc.faces[0].face_metadata.prompts = storage
    record = dict(prompt='[user]\nprivate-prompt', response='private-response')

    def request(*, interactions, **kwargs):
        interactions.append(record)
        if llm_fails:
            raise LLMRequestError('private-request-payload')
        return decision()

    engine.llm_prompter.side_effect = request
    with pytest.raises(RuntimeError) as failure:
        engine.process_document(doc)
    assert failure.value is storage_error
    storage.extend.assert_called_once()
    assert list(storage.extend.call_args.args[0]) == [dict(engine='ENTITY_MATCHING', **record)]
    assert engine.llm_prompter.call_count == 1
    engine.db_api_service.create_person.assert_not_called()
    assert doc.faces[1].face_metadata.prompts == []
    assert all(f.face_metadata.page_identity.identity.peoplegator_id is None for f in doc.faces)
    assert 'private-' not in caplog.text
