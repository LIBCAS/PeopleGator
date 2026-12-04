"""Per-occurrence app export through the real document model and mocked HTTP."""

from configparser import ConfigParser
from copy import deepcopy
import logging
from unittest.mock import Mock, call
from uuid import UUID

import pytest

from processing_fixtures import mention_fields


ENTITY = 'ed8bae46-adff-4c10-81d7-2b03c210cc3e'
SOURCES = ['4812610d-85c3-4400-af58-dce19d9e8a5f', 'e41b380b-e1f9-457b-a4c8-50db3a06328b']
MENTION = '18c5737b-8815-4ae5-9fef-e6571e0b667d'
PRIVATE = 'private-credential-and-ocr'


@pytest.fixture(autouse=True)
def processing_only(runtime_mode):
    if runtime_mode == 'client':
        pytest.skip('Text mention export requires processing extras')


@pytest.fixture
def document():
    import numpy as np
    from people_gator.core.layout import PeopleGatorDocument, PeopleGatorPageLayout
    pages = [PeopleGatorPageLayout('archive-page-' + str(i), (30, 30)) for i in range(2)]
    return PeopleGatorDocument(id='archive-doc', name='Test document', library='test-library',
        page_layouts=pages, page_images={p.id: np.zeros((30, 30, 3), dtype=np.uint8) for p in pages})


def mention(name=' K. Čapek ', context='K. Čapek\npíše.', entity_id=ENTITY):
    from people_gator.core.layout import PeopleGatorIdentity, PeopleGatorPageIdentity, PeopleGatorTextEntityMention
    identity = PeopleGatorPageIdentity('person', 'MODS_PERSON', PeopleGatorIdentity('Canonical name', entity_id))
    return PeopleGatorTextEntityMention(name, context, page_identity=identity,
        proposed_name='Normalized name', description=PRIVATE)


@pytest.fixture
def service():
    from people_gator.core.db import DatabaseApiService
    result = Mock(spec=DatabaseApiService)
    result.get_document_info.return_value = {'source_id': 'document-source'}
    result.get_face_models.return_value = None
    result.get_page_info.side_effect = lambda doc, page, library: {'source_id': SOURCES[int(page[-1])]}
    result.create_text_mention.return_value = response_payload()
    return result


def response_payload(**changes):
    return dict(mention_id=MENTION, name=' K. Čapek ', context='K. Čapek\npíše.',
                entity_id=ENTITY, source_id=SOURCES[0]) | changes


@pytest.fixture
def api():
    from people_gator.core.db import DatabaseApiService
    result = object.__new__(DatabaseApiService)
    result.api_url = 'https://example.invalid/'
    result.connector = Mock()
    result.connector.post.return_value = Mock(status_code=201)
    result.connector.post.return_value.json.return_value = response_payload()
    return result


def test_every_occurrence_uses_page_source_and_preserves_data(document, service):
    import numpy as np

    from people_gator.core.document_parser import export_document
    from people_gator.core.layout import PeopleGatorTextEntityCluster
    from pero_ocr.core.layout import RegionLayout, TextLine

    first, second, third = mention(), mention(), mention(context=None)
    document.page_layouts[0].text_entities = [first, second]
    document.page_layouts[1].text_entities = [third]
    document.text_entity_clusters = [PeopleGatorTextEntityCluster([first, second, third], name='Canonical name')]
    members = [first, second, third]
    for page in document.page_layouts:
        polygon = np.array([(1, 1), (29, 1), (29, 10), (1, 10)])
        region = RegionLayout('r', polygon)
        line = TextLine(id='l', transcription=' K. Čapek  K. Čapek ', polygon=polygon,
                        baseline=np.array([(1, 8), (29, 8)]), heights=np.array([7, 2]))
        region.lines.append(line)
        page.regions.append(region)
        for start, item in zip((0, 10), page.text_entities):
            item.spans = [(line, start, start + len(item.name))]
    evidence = [mention_fields(m)[:-1] for m in members]
    locations = [list(m.spans) for m in members]
    identities = deepcopy([m.page_identity.identity.to_dict() for m in members])
    spans = [m.spans for m in members]
    wrappers = [m.page_identity for m in members]
    clusters = document.text_entity_clusters

    assert export_document(document, service) is None
    assert service.create_text_mention.call_args_list == [
        call(name=m.name, context=m.context, entity_id=ENTITY, source_id=source)
        for m, source in zip(members, [SOURCES[0], SOURCES[0], SOURCES[1]])]
    for m, saved, identity, span, wrapper in zip(members, evidence, identities, spans, wrappers):
        assert m.spans is span
        assert m.page_identity is wrapper
        assert mention_fields(m)[:-1] == saved
        assert m.page_identity.identity.to_dict() == identity
    assert [m.spans for m in members] == locations
    assert document.text_entity_clusters is clusters
    service.create_entity.assert_not_called()
    service.create_face.assert_not_called()
    assert service.put_page_image.call_count == service.put_page_layout.call_count == 2


def test_distinct_mentions_in_one_page_keep_their_own_names_and_links(document, service):
    from people_gator.core.document_parser import export_document
    document.page_layouts.pop()
    second_id = '2157f6c9-cb6e-4864-a91e-a26ac08327d5'
    items = [mention(), mention(name='Josef Čapek', context='Josef maluje.', entity_id=second_id)]
    document.page_layouts[0].text_entities = items
    export_document(document, service)
    assert service.create_text_mention.call_args_list == [
        call(name=m.name, context=m.context, entity_id=m.page_identity.identity.peoplegator_id,
             source_id=SOURCES[0]) for m in items]
    service.create_entity.assert_not_called()


@pytest.mark.parametrize('bad', ['', ' ', 'not-a-uuid', 123, True])
def test_invalid_non_null_ids_are_skipped(document, service, caplog, bad):
    from people_gator.core.document_parser import export_document
    item = mention(entity_id=bad)
    document.page_layouts[0].text_entities = [item]
    with caplog.at_level(logging.DEBUG):
        export_document(document, service)
    service.create_text_mention.assert_not_called()
    service.create_entity.assert_not_called()
    assert 'skipped 1 invalid text mentions' in caplog.text
    assert PRIVATE not in caplog.text
    assert service.put_page_layout.call_count == 2


@pytest.mark.parametrize('name', [None, '', '  \n\t', '\u2003', 123])
def test_unusable_names_are_skipped(document, service, caplog, name):
    from people_gator.core.document_parser import export_document
    item = mention(name=name)
    document.page_layouts[0].text_entities = [item]
    export_document(document, service)
    service.create_text_mention.assert_not_called()
    service.create_entity.assert_not_called()
    assert item.name == name
    assert 'skipped 1 invalid text mentions' in caplog.text


@pytest.mark.parametrize('with_text', [True, False])
def test_mixed_and_face_only_keep_faces_and_artifacts(document, service, with_text):
    import numpy as np
    from people_gator.core.document_parser import export_document
    from people_gator.core.layout import PeopleGatorFaceRegionLayout
    face = PeopleGatorFaceRegionLayout('face', np.array([(0, 0), (10, 0), (10, 10)]), None, None)
    page = document.page_layouts[0]
    page.regions.append(face)
    if with_text:
        page.text_entities.append(mention())
    export_document(document, service)
    service.create_face.assert_called_once_with(face, SOURCES[0], accepted_face_models=None)
    assert service.create_text_mention.call_count == int(with_text)
    assert service.put_page_image.call_args_list == [call(document.page_images[p.id], source)
                                                    for p, source in zip(document.page_layouts, SOURCES)]
    assert service.put_page_layout.call_args_list == [call(p.to_app_dict(), source)
                                                     for p, source in zip(document.page_layouts, SOURCES)]


def test_page_and_document_creation_and_missing_page(document, service):
    from people_gator.core.document_parser import export_document
    for page in document.page_layouts:
        page.text_entities.append(mention())
    service.get_document_info.return_value = None
    service.create_document.return_value = {'source_id': 'document-source'}
    service.get_page_info.side_effect = [None, None]
    service.create_page.side_effect = [None, {'source_id': SOURCES[1]}]
    export_document(document, service)
    service.create_document.assert_called_once_with('archive-doc', 'Test document', library='test-library')
    assert service.create_page.call_args_list == [
        call(p.id, document.id, library=document.library, page_number=i)
        for i, p in enumerate(document.page_layouts, start=1)]
    service.create_text_mention.assert_called_once_with(name=' K. Čapek ', context='K. Čapek\npíše.', entity_id=ENTITY, source_id=SOURCES[1])
    service.put_page_layout.assert_called_once_with(document.page_layouts[1].to_app_dict(), SOURCES[1])
    assert [c[0] for c in service.method_calls] == ['get_document_info', 'create_document',
        'get_face_models',
        'get_page_info', 'create_page', 'get_page_info', 'create_page', 'create_text_mention',
        'put_page_image', 'put_page_layout']


@pytest.mark.parametrize('existing_number', [None, 42])
def test_new_app_pages_use_absolute_positions(document, service, existing_number):
    from people_gator.core.document_parser import export_document
    from people_gator.core.layout import PeopleGatorPageLayout

    existing, failed = document.page_layouts
    created = PeopleGatorPageLayout('third-page', existing.page_size)
    document.page_layouts.append(created)
    document.page_images[created.id] = document.page_images[existing.id]
    existing_record = {'source_id': SOURCES[0], 'page_number': existing_number}
    service.get_page_info.side_effect = [existing_record, None, None]
    service.create_page.side_effect = [None, {'source_id': SOURCES[1]}]

    export_document(document, service)

    assert service.create_page.call_args_list == [
        call(failed.id, document.id, library=document.library, page_number=2),
        call(created.id, document.id, library=document.library, page_number=3),
    ]
    assert [entry[0] for entry in service.method_calls] == [
        'get_document_info', 'get_face_models', 'get_page_info', 'put_page_image', 'put_page_layout',
        'get_page_info', 'create_page', 'get_page_info', 'create_page', 'put_page_image', 'put_page_layout',
    ]
    assert existing_record['page_number'] == existing_number


@pytest.mark.parametrize('page_number', [{}, {'page_number': None}, {'page_number': 7}])
def test_create_page_payload_and_existing_positional_arguments(api, page_number):
    model = Mock()
    assert api.create_page(3, 10, 'archive', '/custom/pages', model, **page_number) is model.return_value
    expected = {'library': 'archive', 'document_id': '10', 'page_id': '3'}
    if page_number.get('page_number') is not None:
        expected.update(page_number)
    api.connector.post.assert_called_once_with('https://example.invalid/custom/pages', json=expected)
    model.assert_called_once_with(**response_payload())


def test_parser_entry_point_and_reexport_keeps_every_occurrence(document, service, monkeypatch):
    from people_gator.core import document_parser
    document.page_layouts[0].text_entities = [mention(), mention(entity_id=None)]
    monkeypatch.setattr(document_parser, 'DatabaseApiService', Mock(return_value=service))
    config = ConfigParser()
    config.read_dict({'DB_API': {}})
    parser = document_parser.DocumentParser(config, 'cpu', '.')
    for _ in range(2):
        assert parser.process_document(document, export_to_app=True, drop_existing_annotations=True) is document
    assert [entry.kwargs['entity_id'] for entry in service.create_text_mention.call_args_list] == [
        ENTITY, None, ENTITY, None,
    ]
    assert service.delete_document_annotations.call_args_list == [call(document.id, library=document.library)] * 2
    service.get_text_mentions_for_page.assert_not_called()
    service.get_text_mentions_for_document.assert_not_called()


@pytest.mark.parametrize('context', [None, ''])
def test_linked_and_unlinked_occurrences_export_independently(document, service, caplog, context):
    from people_gator.core.document_parser import export_document
    linked = mention()
    without_page_identity = mention(context='Včera K. Čapek četl.')
    without_page_identity.page_identity = None
    without_app_id = mention(entity_id=None, context=context)
    wrapper = without_app_id.page_identity
    identity = wrapper.identity
    document.page_layouts[1].text_entities = [
        linked, without_page_identity, mention(name=' '), without_app_id,
    ]

    with caplog.at_level(logging.INFO):
        export_document(document, service)

    assert service.create_text_mention.call_args_list == [
        call(name=' K. Čapek ', context='K. Čapek\npíše.', entity_id=ENTITY, source_id=SOURCES[1]),
        call(name=' K. Čapek ', context='Včera K. Čapek četl.', entity_id=None, source_id=SOURCES[1]),
        call(name=' K. Čapek ', context=None, entity_id=None, source_id=SOURCES[1]),
    ]
    assert without_page_identity.page_identity is None
    assert without_app_id.page_identity is wrapper
    assert wrapper.identity is identity
    assert identity.peoplegator_id is None
    assert without_app_id.context == context
    service.create_entity.assert_not_called()
    service.put_person_entity.assert_not_called()
    assert 'archive-page-1: exported 3 text mentions; 0 failed; 1 skipped' in caplog.text


def test_missing_identity_inside_page_wrapper_exports_unlinked(document, service):
    from people_gator.core.document_parser import export_document
    item = mention()
    wrapper = item.page_identity
    wrapper.identity = None
    document.page_layouts[0].text_entities = [item]

    export_document(document, service)

    service.create_text_mention.assert_called_once_with(
        name=item.name, context=item.context, entity_id=None, source_id=SOURCES[0])
    assert item.page_identity is wrapper
    assert wrapper.identity is None


def test_empty_document_preserves_existing_flow(document, service):
    from people_gator.core.document_parser import export_document
    document.page_layouts.clear()
    export_document(document, service)
    service.get_page_info.assert_not_called()
    service.create_text_mention.assert_not_called()
    service.put_page_image.assert_not_called()


def test_deletion_helper_still_removes_faces_only(api):
    pages, faces = Mock(status_code=200), Mock(status_code=200)
    pages.json.return_value = {'items': [{'page_id': 'archive-page', 'source_id': SOURCES[0]}]}
    faces.json.return_value = {'items': [{'detection_id': 'face'}]}
    api.connector.get.side_effect = [pages, faces]
    api.connector.delete.return_value = Mock(status_code=204)
    assert api.delete_document_annotations('document', 'library') is True
    api.connector.delete.assert_called_once_with('https://example.invalid/api/v1/faces/face')
    assert len(api.connector.get.call_args_list) == 2
    assert all('text-mentions' not in c.args[0] for c in api.connector.get.call_args_list)


def test_sending_payload_and_optional_model(api):
    from pydantic import BaseModel
    class Response(BaseModel):
        mention_id: UUID
    result = api.create_text_mention(' K. Čapek ', ENTITY, SOURCES[0], context='K. Čapek\npíše.')
    assert result == response_payload()
    api.connector.post.assert_called_once_with('https://example.invalid/api/v1/text-mentions', json={
        'name': ' K. Čapek ', 'entity_id': ENTITY, 'source_id': SOURCES[0],
        'context': 'K. Čapek\npíše.', 'entity_link_state': 'automatic'})
    assert isinstance(api.create_text_mention(' K. Čapek ', ENTITY, SOURCES[0], response_model=Response), Response)


def test_unlinked_payload_omits_entity_fields_and_accepts_null_response_id(api):
    response = response_payload(entity_id=None, entity_link_state=None, context=None)
    api.connector.post.return_value.json.return_value = response

    assert api.create_text_mention(' K. Čapek ', None, SOURCES[0]) == response
    api.connector.post.assert_called_once_with('https://example.invalid/api/v1/text-mentions', json={
        'name': ' K. Čapek ', 'context': None, 'source_id': SOURCES[0],
    })


@pytest.mark.parametrize('entity_id', ['malformed', 'missing'])
def test_unlinked_response_still_requires_a_valid_entity_id_field(api, entity_id):
    response = response_payload(entity_id='invalid-uuid')
    if entity_id == 'missing':
        del response['entity_id']
    api.connector.post.return_value.json.return_value = response

    assert api.create_text_mention(' K. Čapek ', None, SOURCES[0]) is None


@pytest.mark.parametrize('status', [200, 400, 401, 422, 500, 503])
def test_only_http_201_is_success(api, status):
    api.connector.post.return_value.status_code = status
    assert api.create_text_mention(' K. Čapek ', ENTITY, SOURCES[0]) is None
    api.connector.post.return_value.json.assert_not_called()


@pytest.mark.parametrize('failure', ['http', 'json', 'model', 'connector', 'empty', 'array', 'missing', 'invalid-id',
                                      'invalid-source', 'invalid-entity', 'invalid-name', 'invalid-context'])
def test_service_failure_conventions(api, caplog, failure):
    import requests
    response = api.connector.post.return_value
    response.text = "synthetic text-mention failure response"
    options = {}
    raises = None
    if failure == 'http':
        response.status_code = 422
    elif failure == 'json':
        response.json.side_effect = ValueError(PRIVATE)
        raises = ValueError
    elif failure == 'model':
        options['response_model'] = Mock(side_effect=ValueError(PRIVATE))
    elif failure == 'connector':
        api.connector.post.side_effect = requests.ConnectionError(PRIVATE)
        raises = requests.ConnectionError
    else:
        response.json.return_value = {'empty': None, 'array': [], 'missing': {'error': PRIVATE},
            'invalid-id': response_payload(mention_id=PRIVATE),
            'invalid-source': response_payload(source_id=PRIVATE),
            'invalid-entity': response_payload(entity_id=None),
            'invalid-name': response_payload(name=' '),
            'invalid-context': response_payload(context={})}[failure]
    with caplog.at_level(logging.DEBUG):
        if raises:
            with pytest.raises(raises):
                api.create_text_mention(' K. Čapek ', ENTITY, SOURCES[0], **options)
        else:
            assert api.create_text_mention(' K. Čapek ', ENTITY, SOURCES[0], **options) is None
    assert PRIVATE not in caplog.text
    assert ("API response: " + response.text in caplog.text) == (failure != "connector")
    if failure == 'http':
        response.json.assert_not_called()


@pytest.mark.parametrize('failure', ['http', 'json', 'invalid', 'connector'])
def test_failed_mention_does_not_stop_other_mentions_faces_or_uploads(document, service, api, caplog, failure):
    import requests
    import numpy as np
    from people_gator.core.document_parser import export_document
    from people_gator.core.layout import PeopleGatorFaceRegionLayout
    first = Mock(status_code=503 if failure == 'http' else 201)
    first.json.return_value = []
    if failure == 'json':
        first.json.side_effect = ValueError(PRIVATE)
    second = api.connector.post.return_value
    second.json.return_value = response_payload(entity_id=None, entity_link_state=None)
    api.connector.post.side_effect = [requests.ConnectionError(PRIVATE) if failure == 'connector' else first, second]
    service.create_text_mention.side_effect = api.create_text_mention
    document.page_layouts[0].text_entities = [mention(), mention(name=' '), mention(entity_id=None)]
    face = PeopleGatorFaceRegionLayout('face', np.array([(0, 0), (10, 0), (10, 10)]), None, None)
    document.page_layouts[1].regions.append(face)
    with caplog.at_level(logging.DEBUG):
        export_document(document, service)
    assert api.connector.post.call_count == 2
    assert 'exported 1 text mentions; 1 failed; 1 skipped' in caplog.text
    assert 'page archive-page-0: text mention #1 export failed' in caplog.text
    assert 'page archive-page-0: text mention #2 skipped; recorded name is missing' in caplog.text
    assert PRIVATE not in caplog.text
    service.create_face.assert_called_once_with(face, SOURCES[1], accepted_face_models=None)
    assert service.put_page_image.call_count == service.put_page_layout.call_count == 2
