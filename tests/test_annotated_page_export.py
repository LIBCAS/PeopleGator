"""Replay annotated PAGE files through the CLI and authenticated app client."""

from html import escape
import json
import logging
import sys
from unittest.mock import Mock, call

import pytest


API = 'https://example.invalid/api/v1'
PERSON_ID = 'ed8bae46-adff-4c10-81d7-2b03c210cc3e'
EXISTING_ID = '4812610d-85c3-4400-af58-dce19d9e8a5f'
SOURCE_IDS = {'p1': 'e41b380b-e1f9-457b-a4c8-50db3a06328b',
              'p2': '18c5737b-8815-4ae5-9fef-e6571e0b667d'}
POINTS = [(5, 5), (10, 5), (7, 8), (5, 11), (9, 11)]
POINT_NAMES = ['left_eye', 'right_eye', 'nose', 'left_mouth_corner', 'right_mouth_corner']


@pytest.fixture(autouse=True)
def processing_only(runtime_mode):
    if runtime_mode == 'client':
        pytest.skip('PAGE export requires processing extras')


def face_xml(face_id, person_id, name, other_ids=None):
    metadata = {
        'tag_id': face_id,
        'mods_id': 'MODS_' + face_id,
        'page_identity': {
            'tag_id': 'person_' + face_id,
            'mods_id': 'MODS_person_' + face_id,
            'identity': {'peoplegator_id': person_id, 'name': name, 'other_ids': other_ids},
        },
    }
    metadata.update({key + '_position': {'x': x, 'y': y}
                     for key, (x, y) in zip(POINT_NAMES, POINTS)})
    custom = escape(json.dumps({'category': 'face', 'metadata': metadata,
                                'source_region': 'photo'}), quote=True)
    return (f'<ImageRegion id="{face_id}" custom="{custom}">'
            '<Coords points="3,3 13,3 13,14 3,14"/></ImageRegion>')


@pytest.fixture
def run_cli(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    from people_gator.core import db, document_parser
    from user_scripts import parse_folder

    config = tmp_path / 'export.ini'
    config.write_text('[DB_API]\napi_url = https://example.invalid\n'
                      'username = test\npassword = test\n', encoding='utf-8')
    metadata = tmp_path / 'metadata.json'
    metadata.write_text(json.dumps({'document': {'id': 'doc', 'name': 'Test book',
                                                  'library': 'library'}}), encoding='utf-8')
    images, pages = tmp_path / 'images', tmp_path / 'pages'
    images.mkdir()
    pages.mkdir()
    monkeypatch.setattr(sys, 'argv', [
        'peoplegator', '--config', str(config), '--input-image-path', str(images),
        '--input-xml-path', str(pages), '--input-metadata-path', str(metadata), '--export-to-app',
    ])
    connector = Mock()
    monkeypatch.setattr(db, 'Connector', Mock(return_value=connector))
    engine_factory = Mock(side_effect=AssertionError('unexpected processing engine'))
    app_import = Mock(side_effect=AssertionError('unexpected app import'))
    monkeypatch.setattr(document_parser, 'engine_factory', engine_factory)
    monkeypatch.setattr(document_parser, 'import_document', app_import)
    monkeypatch.setattr(parse_folder, 'setup_logging', Mock())
    export_document = document_parser.export_document

    def checked_export(document, *args, **kwargs):
        def identities():
            return [(face.id, face.face_metadata.page_identity.identity.to_dict())
                    for face in document.faces]

        before = identities()
        assert all(face.source_region.id == 'photo' for face in document.faces)
        export_document(document, *args, **kwargs)
        assert identities() == before

    exported = Mock(side_effect=checked_export)
    monkeypatch.setattr(document_parser, 'export_document', exported)

    def run(faces):
        for page, regions in faces.items():
            assert cv2.imwrite(str(images / f'{page}.jpg'), np.zeros((32, 32, 3), dtype=np.uint8))
            (pages / f'{page}.xml').write_text(
                f'<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">'
                f'<Page imageFilename="{page}.jpg" imageWidth="32" imageHeight="32">'
                '<ImageRegion id="photo"><Coords points="0,0 31,0 31,31 0,31"/></ImageRegion>'
                + ''.join(regions) + '</Page></PcGts>',
                encoding='utf-8')
        original_xml = {p: p.read_bytes() for p in pages.glob('*.xml')}

        assert parse_folder.main() == 0
        engine_factory.assert_not_called()
        app_import.assert_not_called()
        assert original_xml == {p: p.read_bytes() for p in original_xml}
        return exported.call_args.args[0]

    return connector, run


def response(status, data=None):
    result = Mock(status_code=status)
    result.json.return_value = data
    return result


def person(entity_id, name):
    return {'entity_id': entity_id, 'entity_type': 'person', 'name': name}


@pytest.mark.parametrize('name, put_status', [(' Karel Čapek ', 201), (None, 201), ('', 201), ('Recorded', 200)])
def test_replay_looks_up_every_face_and_creates_missing_person_once(run_cli, name, put_status):
    connector, run = run_cli
    existing = person(EXISTING_ID, 'Stored name')
    people = {EXISTING_ID: existing}
    doc = {'source_id': 'app-document'}
    registered_pages = {}

    def get(url, params=None):
        if url == API + '/face-models':
            return response(200, {'items': []})
        if url == API + '/documents/lookup':
            return response(200, doc) if registered_pages else response(404)
        if url == API + '/pages/lookup':
            page = registered_pages.get(params['page_id'])
            return response(200, page) if page else response(404)
        assert url in {f'{API}/entities/{entity_id}' for entity_id in (PERSON_ID, EXISTING_ID)}
        entity = people.get(url.rsplit('/', 1)[1])
        return response(200, entity) if entity else response(404)

    def post(url, json):
        if url == API + '/documents':
            assert json == {'library': 'library', 'document_id': 'doc', 'name': 'Test book'}
            return response(201, doc)
        if url == API + '/pages':
            assert json['library'] == 'library' and json['document_id'] == 'doc'
            page = json['page_id']
            registered_pages[page] = {'source_id': SOURCE_IDS[page]}
            return response(201, registered_pages[page])
        assert url == API + '/faces'
        assert json['entity_id'] in people
        return response(201, {'detection_id': 'created'})

    def put(url, **kwargs):
        if url.endswith(('/image', '/page-layout')):
            return response(200, {'uploaded': True})
        assert url == f'{API}/entities/{PERSON_ID}'
        people[PERSON_ID] = person(PERSON_ID, kwargs['json']['name'])
        return response(put_status, people[PERSON_ID])

    connector.get.side_effect = get
    connector.post.side_effect = post
    connector.put.side_effect = put
    other_ids = {'wikidata_id': 'Q155855', 'nlcr_authority_id': 'jk01021023', 'viaf': '123'}
    faces = {
        'p1': [face_xml('first', PERSON_ID, name, other_ids),
               face_xml('second', PERSON_ID, 'Different recorded name'),
               face_xml('existing', EXISTING_ID, 'Different from database')],
        'p2': [face_xml('third', PERSON_ID, name, other_ids)],
    }
    for first_run in (True, False):
        connector.reset_mock()
        document = run(faces)
        assert next(f for f in document.faces if f.id == 'first').face_metadata.page_identity.identity.name == name
        creation = call.put(f'{API}/entities/{PERSON_ID}', json={
            'entity_type': 'person', 'name': '' if name is None else name,
            'wikidata_id': 'Q155855', 'nlcr_authority_id': 'jk01021023'})
        export_calls = [c for c in connector.method_calls
                        if '/entities' in c.args[0] or c.args[0] == API + '/faces']
        face_calls = [c for c in export_calls if c.args[0] == API + '/faces']
        expected_calls = []
        create_missing = first_run
        for face_call in face_calls:
            entity_id = face_call.kwargs['json']['entity_id']
            expected_calls.append(call.get(f'{API}/entities/{entity_id}'))
            if create_missing and entity_id == PERSON_ID:
                expected_calls.append(creation)
                create_missing = False
            expected_calls.append(face_call)
        assert export_calls == expected_calls
        payloads = {c.kwargs['json']['identifier']: c.kwargs['json'] for c in face_calls}
        assert len(face_calls) == 4
        for face_id, source, entity_id in [
            ('first', 'p1', PERSON_ID), ('second', 'p1', PERSON_ID),
            ('third', 'p2', PERSON_ID), ('existing', 'p1', EXISTING_ID),
        ]:
            payload = payloads[face_id]
            assert payload['entity_id'] == entity_id
            assert 'embeddings' not in payload
            assert payload['entity_link_state'] == 'automatic'
            assert payload['source_id'] == SOURCE_IDS[source]
            assert payload['bounding_box'] == {'x': 3, 'y': 3, 'width': 10, 'height': 11}
            assert payload['keypoints'] == [{'type': key, 'x': x, 'y': y}
                                            for key, (x, y) in zip(POINT_NAMES, POINTS)]
        uploads = [c.args[0] for c in connector.put.call_args_list if '/pages/' in c.args[0]]
        assert sorted(uploads) == sorted(f'{API}/pages/{source}/{suffix}'
                                        for source in SOURCE_IDS.values() for suffix in ('image', 'page-layout'))
        assert people[EXISTING_ID] == person(EXISTING_ID, 'Stored name')


def test_failed_put_skips_only_the_affected_face(run_cli, caplog):
    connector, run = run_cli

    def get(url, params=None):
        if url == API + '/face-models':
            return response(200, {'items': []})
        if url == API + '/documents/lookup':
            return response(200, {'source_id': 'doc'})
        if url == API + '/pages/lookup':
            return response(200, {'source_id': SOURCE_IDS[params['page_id']]})
        if url == f'{API}/entities/{EXISTING_ID}':
            return response(200, person(EXISTING_ID, 'Already stored'))
        assert url == f'{API}/entities/{PERSON_ID}'
        return response(404)

    connector.get.side_effect = get
    connector.put.side_effect = [response(409), response(200, {'uploaded': True}),
                                 response(200, {'uploaded': True})]
    connector.post.return_value = response(201, {'detection_id': 'created'})
    with caplog.at_level(logging.DEBUG):
        run({'p1': [face_xml('skipped', PERSON_ID, 'Recorded'),
                    face_xml('linked', EXISTING_ID, 'Recorded'),
                    face_xml('unlinked', None, 'Recorded'),
                    face_xml('legacy', 'invalid-uuid', 'Recorded')]})
    assert [c.args[0] for c in connector.put.call_args_list] == (
        [f'{API}/entities/{PERSON_ID}']
        + [f'{API}/pages/{SOURCE_IDS["p1"]}/{suffix}' for suffix in ('image', 'page-layout')])
    assert [c.args[0] for c in connector.post.call_args_list] == [API + '/faces'] * 3
    payloads = [c.kwargs['json'] for c in connector.post.call_args_list]
    assert [(p['identifier'], p.get('entity_id')) for p in payloads] == [
        ('linked', EXISTING_ID), ('unlinked', None), ('legacy', 'invalid-uuid')]
    assert 'Failed to resolve entity' in caplog.text
    assert 'Created face skipped' not in caplog.text


@pytest.mark.parametrize('outcome', ['confirmed', 'not_found', 'invalid'])
def test_export_only_refreshes_linked_text_once_and_exports_on_lookup_failure(run_cli, outcome, caplog):
    connector, run = run_cli
    record = {
        'entity_id': PERSON_ID, 'entity_type': 'person', 'name': 'Confirmed name',
        'description': 'Confirmed description', 'short_description': 'Confirmed summary',
        'wikidata_id': 'Q155855', 'nlcr_authority_id': None,
        'first_name': 'Confirmed', 'middle_names': None, 'surname': 'name',
        'birth_date': '1875-03', 'death_date': '1938',
    }
    source_id_to_payload = {}

    def text_region(page_id):
        entry = {
            'mention_id': 'occurrence-1', 'type': 'person', 'name': 'OCR name', 'start': 0, 'end': 8,
            'page_identity': {
                'tag_id': 'person-' + page_id, 'mods_id': 'MODS_PERSON-' + page_id,
                'record_identifier': 'record-' + page_id, 'confidence': .9,
                'identity': {'name': 'Stale name', 'peoplegator_id': PERSON_ID,
                             'description': 'Old description', 'short_description': 'Old summary',
                             'other_ids': {'wikidata_id': 'Q1'}},
            },
        }
        custom = escape(json.dumps({'text_entities': [entry]}), quote=True)
        return ('<TextRegion id="ocr"><Coords points="0,0 30,0 30,16 0,16"/>'
                f'<TextLine id="line" custom="{custom}"><Coords points="1,1 29,1 29,12 1,12"/>'
                '<Baseline points="1,9 29,9"/><TextEquiv><Unicode>OCR name</Unicode></TextEquiv>'
                '</TextLine></TextRegion>')

    def get(url, params=None):
        if url == API + '/documents/lookup':
            return response(200, {'source_id': 'app-document'})
        if url == API + '/pages/lookup':
            return response(200, {'source_id': SOURCE_IDS[params['page_id']]})
        if url == API + '/face-models':
            return response(200, {'items': []})
        assert url == f'{API}/people/{PERSON_ID}'
        if outcome == 'not_found':
            return response(404)
        return response(200, record if outcome == 'confirmed' else dict(record, entity_type='organization'))

    def post(url, json):
        assert url == API + '/text-mentions'
        source_id_to_payload[json['source_id']] = json
        return response(201, dict(json, mention_id=EXISTING_ID))

    connector.get.side_effect = get
    connector.post.side_effect = post
    connector.put.return_value = response(200, {})
    with caplog.at_level(logging.WARNING):
        document = run({page_id: [text_region(page_id)] for page_id in SOURCE_IDS})

    assert connector.get.call_args_list.count(call(f'{API}/people/{PERSON_ID}')) == 1
    cluster, = document.text_entity_clusters
    assert len(cluster.text_entities) == 2
    for page, mention in zip(document.page_layouts, cluster.text_entities, strict=True):
        assert mention.page_identity.identity is cluster.identity
        assert mention.page_identity.tag_id == 'person-' + page.id
        assert mention.page_identity.mods_id == 'MODS_PERSON-' + page.id
        assert mention.page_identity.record_identifier == 'record-' + page.id
        assert mention.page_identity.confidence == .9
        assert mention.spans == [(page.regions[0].lines[0], 0, 8)]
        assert source_id_to_payload[SOURCE_IDS[page.id]] == {
            'name': 'OCR name', 'context': None, 'entity_id': PERSON_ID,
            'source_id': SOURCE_IDS[page.id], 'entity_link_state': 'automatic',
        }
    if outcome == 'confirmed':
        assert cluster.identity.name == 'Confirmed name'
        assert cluster.identity.birth_date == '1875-03' and cluster.identity.death_date == '1938'
        assert cluster.identity.description == 'Confirmed description'
        assert cluster.identity.short_description == 'Confirmed summary'
        assert cluster.identity.other_ids == {'wikidata_id': 'Q155855'}
    else:
        assert cluster.identity.name == 'Stale name'
        assert cluster.identity.description == 'Old description'
        assert cluster.identity.short_description == 'Old summary'
        assert cluster.identity.other_ids == {'wikidata_id': 'Q1'}
        assert 'linked text identity refresh' in caplog.text.lower()


def test_app_face_import_uses_full_authority_keys():
    from people_gator.core.document_parser import import_document
    from people_gator.core.layout import PeopleGatorDocument, PeopleGatorPageLayout

    page = PeopleGatorPageLayout('p1', (32, 32))
    document = PeopleGatorDocument(id='doc', name='Document', library='library', page_layouts=[page])
    service = Mock()
    service.get_document_info.return_value = {'source_id': 'app-document'}
    service.get_page_info.return_value = {'source_id': SOURCE_IDS['p1']}
    service.get_faces_for_page.return_value = {'items': [{
        'identifier': 'face_1', 'entity_id': PERSON_ID, 'confidence': .9,
        'bounding_box': {'x': 3, 'y': 3, 'width': 10, 'height': 11},
        'keypoints': [{'type': key, 'x': x, 'y': y}
                      for key, (x, y) in zip(POINT_NAMES, POINTS, strict=True)],
    }]}
    service.get_entity_info.return_value = {
        'entity_id': PERSON_ID, 'entity_type': 'person', 'name': 'Canonical name',
        'description': 'Confirmed details', 'short_description': 'Confirmed summary',
        'wikidata_id': 'Q155855', 'nlcr_authority_id': 'jk01021023',
    }

    assert import_document(document, service) is document

    portrait, = page.faces
    identity = portrait.face_metadata.page_identity.identity
    assert (identity.peoplegator_id, identity.name) == (PERSON_ID, 'Canonical name')
    assert (identity.description, identity.short_description) == ('Confirmed details', 'Confirmed summary')
    assert identity.other_ids == {'wikidata_id': 'Q155855', 'nlcr_authority_id': 'jk01021023'}
    service.get_entity_info.assert_called_once_with(PERSON_ID)
