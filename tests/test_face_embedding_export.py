"""Exercise app export of real face embeddings, including alongside CLI file output."""

from configparser import ConfigParser
import json
import sys
from unittest.mock import Mock, call

import pytest

from test_annotated_page_export import API, EXISTING_ID, POINT_NAMES, response
from test_entity_matching import face, identity


MODEL_STUB = 'vit_small_patch8_gap_112.cosface_ms1mv3'
CONFIGURED_MODEL = f'gaunernst/{MODEL_STUB}'
UNSUPPORTED_MODEL = f'other-account/{MODEL_STUB}'


@pytest.fixture(autouse=True)
def processing_only(runtime_mode):
    if runtime_mode == 'client':
        pytest.skip('Face embedding export requires processing extras')


@pytest.fixture
def service(monkeypatch):
    from people_gator.core import db

    connector = Mock()
    monkeypatch.setattr(db, 'Connector', Mock(return_value=connector))
    config = ConfigParser()
    config['DB_API'] = {'api_url': 'https://example.invalid'}
    return db.DatabaseApiService(config['DB_API'])


def test_list_face_models_follows_get_response_conventions(service, caplog):
    from people_gator.core.db import FaceModelListResponse

    payload = {'items': [{'model_stub': MODEL_STUB, 'embedding_dim': 512}]}
    service.connector.get.return_value = response(200, payload)
    assert service.get_face_models() == payload
    service.connector.get.assert_called_once_with(f'{API}/face-models')
    assert service.get_face_models(response_model=FaceModelListResponse).model_dump() == payload

    service.connector.get.return_value = response(200, {'items': []})
    assert service.get_face_models(response_model=FaceModelListResponse).items == []

    service.connector.get.return_value = response(403)
    assert service.get_face_models() is None
    service.connector.get.return_value.json.assert_not_called()

    invalid = {'items': [{'model_stub': MODEL_STUB}]}
    service.connector.get.return_value = response(200, invalid)
    service.connector.get.return_value.text = json.dumps(invalid)
    assert service.get_face_models(response_model=FaceModelListResponse) is None
    assert 'invalid response model (ValidationError, HTTP 200)' in caplog.text
    assert 'validation error count: 1; API response: ' + json.dumps(invalid) in caplog.text
    service.connector.get.return_value.json.side_effect = ValueError('invalid JSON')
    with pytest.raises(ValueError, match='invalid JSON'):
        service.get_face_models(response_model=FaceModelListResponse)


def add_embedding(page, region, model, vector):
    from anno_page.core.embedding import ObjectEmbedding, ProcessingInfo

    record = ObjectEmbedding(
        id=region.id, tag_id=region.id, page_uuid=page.id, category='face', embedding=vector,
        processing_info=ProcessingInfo(datetime='2026-01-01T00:00:00Z', model=model,
                                       decimal_places=None, precision='torch.float32'),
    )
    region.embeddings.append(record)
    return record


@pytest.fixture
def document():
    import numpy as np
    from people_gator.core.layout import PeopleGatorDocument, PeopleGatorPageLayout

    pages = [PeopleGatorPageLayout(f'p{i}', (24, 24)) for i in range(2)]
    return PeopleGatorDocument(
        id='book', name='Test book', library='library', page_layouts=pages,
        page_images={p.id: np.zeros((24, 24, 3), dtype=np.uint8) for p in pages},
    )


def mock_export(service, *registries):
    from people_gator.core.connector import AuthenticationError
    from requests.exceptions import RequestException

    results = iter(registries)

    def get(url, params=None):
        if url == f'{API}/face-models':
            result = next(results)
            if isinstance(result, (RequestException, AuthenticationError)):
                raise result
            return result
        if url == f'{API}/documents/lookup':
            return response(200, {'source_id': 'document'})
        if url == f'{API}/pages/lookup':
            return response(200, {'source_id': params['page_id']})
        assert url == f'{API}/entities/{EXISTING_ID}'
        return response(200, {'entity_id': EXISTING_ID, 'entity_type': 'person', 'name': 'Karel Čapek'})

    service.connector.get.side_effect = get
    service.connector.post.return_value = response(201, {'detection_id': 'created'})
    def put(url, *, json=None, files=None):
        return response(200, {
            'source_id': url.split('/')[-2], 'uploaded_at': '2026-01-01T00:00:00Z',
            'size_bytes': 120, 'media_type': 'image/jpeg' if files else 'application/json',
        })

    service.connector.put.side_effect = put


def test_each_document_export_reads_registry_and_filters_face_payloads(service, document, caplog):
    from people_gator.core.document_parser import export_document

    first, second = document.page_layouts
    mixed = face(first, identity(entity_id=EXISTING_ID), suffix='mixed')
    unsupported = face(first, suffix='unsupported')
    empty = face(second, suffix='empty')
    add_embedding(first, mixed, 'other-model', [-0.12, 0.34])
    add_embedding(first, mixed, UNSUPPORTED_MODEL, [0.5] * 512)
    add_embedding(first, mixed, CONFIGURED_MODEL, [0.123456789012345, -0.5] * 256)
    add_embedding(first, mixed, 'dimension-mismatch', [0.25, 0.43])
    add_embedding(first, unsupported, UNSUPPORTED_MODEL, [0.75] * 512)
    original_records = mixed.embeddings.copy()
    original_values = [record.model_dump() for record in original_records]
    mock_export(
        service,
        response(200, {'items': [
            {'model_stub': CONFIGURED_MODEL, 'embedding_dim': 512},
            {'model_stub': 'other-model', 'embedding_dim': 2},
            {'model_stub': 'dimension-mismatch', 'embedding_dim': 1},
        ]}),
        response(200, {'items': [{'model_stub': UNSUPPORTED_MODEL, 'embedding_dim': 512}]}),
    )

    export_document(document, service)
    expected = {
        'source_id': first.id,
        'identifier': mixed.id,
        'bounding_box': {'x': 0, 'y': 0, 'width': 20, 'height': 20},
        'keypoints': [{'type': name, 'x': 10, 'y': 10} for name in POINT_NAMES],
        'confidence': 1,
        'entity_id': EXISTING_ID,
        'entity_link_state': 'automatic',
        'embeddings': [
            {'model_identifier': 'other-model', 'vector': [-0.12, 0.34]},
            {'model_identifier': CONFIGURED_MODEL, 'vector': [0.123456789012345, -0.5] * 256},
        ],
    }
    assert service.connector.post.call_args_list[0] == call(f'{API}/faces', json=expected)
    payloads = [request.kwargs['json'] for request in service.connector.post.call_args_list[1:]]
    assert [(p['identifier'], p['source_id']) for p in payloads] == [
        (unsupported.id, first.id), (empty.id, second.id),
    ]
    assert all('embeddings' not in p for p in payloads)
    for region in (mixed, unsupported):
        assert f'Face {region.id} has an embedding from unsupported model {UNSUPPORTED_MODEL}' in caplog.messages

    another_document = type(document)(
        id='another-book', name=document.name, library=document.library,
        page_layouts=document.page_layouts, page_images=document.page_images,
    )
    export_document(another_document, service)
    expected['embeddings'] = [{'model_identifier': UNSUPPORTED_MODEL, 'vector': [0.5] * 512}]
    assert service.connector.post.call_args_list[3] == call(f'{API}/faces', json=expected)
    assert service.connector.post.call_args_list[4].kwargs['json']['embeddings'] == [
        {'model_identifier': UNSUPPORTED_MODEL, 'vector': [0.75] * 512},
    ]

    registry_and_face_calls = [request for request in service.connector.method_calls
                               if request.args[0] in {f'{API}/face-models', f'{API}/faces'}]
    posts = service.connector.post.call_args_list
    assert len(posts) == 6 and all(request.args == (f'{API}/faces',) for request in posts)
    assert registry_and_face_calls == (
        [call.get(f'{API}/face-models')] + [call.post(*c.args, **c.kwargs) for c in posts[:3]]
        + [call.get(f'{API}/face-models')] + [call.post(*c.args, **c.kwargs) for c in posts[3:]]
    )
    assert len(mixed.embeddings) == len(original_records)
    assert all(current is original for current, original in zip(mixed.embeddings, original_records))
    assert [record.model_dump() for record in mixed.embeddings] == original_values


@pytest.mark.parametrize('outcome', ['empty', 'http', 'transport', 'auth', 'invalid-json', 'invalid-shape'])
def test_empty_registry_and_lookup_failure_continue_export(service, document, caplog, outcome):
    from people_gator.core.connector import AuthenticationError
    from people_gator.core.document_parser import export_document
    from requests.exceptions import ConnectionError

    first, second = document.page_layouts
    embedded_faces = [face(page, suffix=page.id) for page in document.page_layouts]
    for page, region in zip(document.page_layouts, embedded_faces):
        add_embedding(page, region, 'model', [0.25, -0.5])
    invalid_json = response(200)
    invalid_json.json.side_effect = ValueError('invalid JSON')
    mock_export(service, {
        'empty': response(200, {'items': []}),
        'http': response(503),
        'transport': ConnectionError('unreachable'),
        'auth': AuthenticationError('could not refresh'),
        'invalid-json': invalid_json,
        'invalid-shape': response(200, {'items': [{'model_stub': 'model', 'embedding_dim': '2'}]}),
    }[outcome])

    export_document(document, service)

    posts = service.connector.post.call_args_list
    assert [request.args for request in posts] == [(f'{API}/faces',)] * 2
    assert [request.kwargs['json']['identifier'] for request in posts] == [
        region.id for region in embedded_faces
    ]
    assert all('embeddings' not in request.kwargs['json'] for request in posts)
    assert service.connector.get.call_args_list.count(call(f'{API}/face-models')) == 1
    assert [request.args[0] for request in service.connector.put.call_args_list] == [
        f'{API}/pages/{page.id}/{suffix}'
        for page in (first, second) for suffix in ('image', 'page-layout')
    ]
    failure = 'Could not retrieve face models for document book. Exporting without embeddings.'
    if outcome == 'empty':
        assert failure not in caplog.messages
        for region in embedded_faces:
            assert f'Face {region.id} has an embedding from unsupported model model' in caplog.messages
    else:
        assert caplog.messages.count(failure) == 1
        assert 'unsupported model' not in caplog.text


def test_export_skips_zero_vectors_and_keeps_first_eligible_vector_per_model(service, document, caplog):
    from people_gator.core.document_parser import export_document

    first, second = document.page_layouts
    mixed = face(first, suffix='mixed')
    zero_only = face(second, suffix='zero-only')
    add_embedding(first, mixed, 'other-model', [0.5])
    add_embedding(first, mixed, CONFIGURED_MODEL, [0.0, -0.0])
    add_embedding(first, mixed, CONFIGURED_MODEL, [0.25, -0.25])
    add_embedding(first, mixed, 'other-model', [-0.5, 0.75])
    add_embedding(first, mixed, CONFIGURED_MODEL, [0.75, 0.5])
    add_embedding(second, zero_only, 'other-model', [0.0, 0.0])
    originals = [(region.embeddings.copy(), [record.model_dump() for record in region.embeddings])
                 for region in (mixed, zero_only)]
    mock_export(service, response(200, {'items': [
        {'model_stub': CONFIGURED_MODEL, 'embedding_dim': 2},
        {'model_stub': 'other-model', 'embedding_dim': 2},
    ]}))

    export_document(document, service)

    posts = service.connector.post.call_args_list
    assert [request.args for request in posts] == [(f'{API}/faces',)] * 2
    mixed_payload, zero_payload = [request.kwargs['json'] for request in posts]
    assert mixed_payload['identifier'] == mixed.id
    assert mixed_payload['embeddings'] == [
        {'model_identifier': CONFIGURED_MODEL, 'vector': [0.25, -0.25]},
        {'model_identifier': 'other-model', 'vector': [-0.5, 0.75]},
    ]
    assert zero_payload['identifier'] == zero_only.id
    assert 'embeddings' not in zero_payload
    warnings = [record.getMessage() for record in caplog.records if record.levelname == 'WARNING']
    assert warnings == [
        f'Face {mixed.id} has an all-zero embedding for model {CONFIGURED_MODEL}',
        f'Face {mixed.id} has a duplicate embedding for model {CONFIGURED_MODEL}',
        f'Face {zero_only.id} has an all-zero embedding for model other-model',
    ]
    for region, (records, values) in zip((mixed, zero_only), originals):
        assert len(region.embeddings) == len(records)
        assert all(current is original for current, original in zip(region.embeddings, records))
        assert [record.model_dump() for record in region.embeddings] == values


def test_export_sends_both_model_identifiers_when_registered(service, document):
    from people_gator.core.document_parser import export_document

    page = document.page_layouts[0]
    region = face(page, suffix='direct')
    add_embedding(page, region, CONFIGURED_MODEL, [0.75, -0.25])
    add_embedding(page, region, MODEL_STUB, [-0.5, 0.25])
    mock_export(service, response(200, {'items': [
        {'model_stub': MODEL_STUB, 'embedding_dim': 2},
        {'model_stub': CONFIGURED_MODEL, 'embedding_dim': 2},
    ]}))

    export_document(document, service)

    service.connector.post.assert_called_once()
    request = service.connector.post.call_args
    assert request.args == (f'{API}/faces',)
    assert request.kwargs['json']['embeddings'] == [
        {'model_identifier': CONFIGURED_MODEL, 'vector': [0.75, -0.25]},
        {'model_identifier': MODEL_STUB, 'vector': [-0.5, 0.25]},
    ]


@pytest.mark.parametrize('registry_available', [True, False], ids=['subset-supported', 'registry-fails'])
def test_cli_file_export_preserves_embeddings_during_app_export(
    tmp_path, monkeypatch, service, document, caplog, registry_available,
):
    from user_scripts import parse_folder

    first, second = document.page_layouts
    mixed = face(first, suffix='mixed')
    unsupported = face(second, suffix='unsupported')
    supported_vector = [0.123456789012345, -0.5]
    add_embedding(first, mixed, CONFIGURED_MODEL, [0.75, -0.25])
    add_embedding(first, mixed, MODEL_STUB, supported_vector)
    add_embedding(first, mixed, UNSUPPORTED_MODEL, [0.25, 0.75])
    add_embedding(second, unsupported, UNSUPPORTED_MODEL, [-0.75, 0.25])
    originals = [
        (region.embeddings, tuple(region.embeddings), [record.model_dump() for record in region.embeddings])
        for region in (mixed, unsupported)
    ]

    registry = response(200, {'items': [{'model_stub': MODEL_STUB, 'embedding_dim': 2}]})
    mock_export(service, registry if registry_available else response(503))
    config = tmp_path / 'config.ini'
    config.write_text('[DB_API]\nAPI_URL = https://example.invalid\n', encoding='utf-8')
    output = tmp_path / 'embeddings.json'
    monkeypatch.setattr(parse_folder, 'load_document', Mock(return_value=document))
    monkeypatch.setattr(sys, 'argv', [
        'peoplegator', '--config', str(config), '--export-to-app', '--output-embeddings-file', str(output),
    ])

    assert parse_folder.main() == 0

    assert service.connector.get.call_args_list.count(call(f'{API}/face-models')) == 1
    posts = service.connector.post.call_args_list
    assert [request.args for request in posts] == [(f'{API}/faces',)] * 2
    mixed_payload, unsupported_payload = [request.kwargs['json'] for request in posts]
    assert [mixed_payload['identifier'], unsupported_payload['identifier']] == [mixed.id, unsupported.id]
    if registry_available:
        assert mixed_payload['embeddings'] == [{'model_identifier': MODEL_STUB, 'vector': supported_vector}]
        assert f'Face {mixed.id} has an embedding from unsupported model {CONFIGURED_MODEL}' in caplog.messages
    else:
        assert 'embeddings' not in mixed_payload
    assert 'embeddings' not in unsupported_payload

    assert json.loads(output.read_text(encoding='utf-8')) == [
        value for _, _, values in originals for value in values
    ]
    for region, (collection, records, values) in zip((mixed, unsupported), originals):
        assert region.embeddings is collection
        assert len(collection) == len(records)
        assert all(current is original for current, original in zip(collection, records))
        assert [record.model_dump() for record in collection] == values
