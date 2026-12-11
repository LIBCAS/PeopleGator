"""Document-wide app linking with source evidence and failure-safe mutations."""

from configparser import ConfigParser
from copy import deepcopy
import json
import logging
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from processing_fixtures import UNKNOWN_PERSON_FIELDS, responses_result


@pytest.fixture(autouse=True)
def processing_only(runtime_mode):
    if runtime_mode == 'client':
        pytest.skip('Entity linking requires processing extras')


@pytest.fixture
def engine(tmp_path):
    from people_gator.core.document_parser import engine_factory
    prompt = tmp_path / 'linking.json'
    prompt.write_text(json.dumps({'system': 'Use only supplied evidence. Never infer identity from a name or score.',
                                  'user': '{{ name }} {{ context }} {{ entities }}'}))
    config = ConfigParser()
    config.read_dict({'ENGINE_1': {'METHOD': 'ENTITY_MATCHING', 'PROMPT_TEMPLATE_PATH': str(prompt),
        'API_URL': 'https://example.invalid', 'API_KEY': 'private-credential', 'MODEL_NAME': 'mock'}})
    db = Mock()
    db.search_people.return_value = {'items': []}
    db.create_person.return_value = candidate(
        'created', description='Karel Čapek byl český spisovatel.', short_description='Český spisovatel.')
    instance = engine_factory(config['ENGINE_1'], str(tmp_path), 'cpu', db)
    instance.llm_prompter = Mock(return_value=decision('create'))
    return instance


def decision(action='unresolved', index=None, name='Karel Čapek', person=True,
             short_description=None, description=None, **person_fields):
    if short_description is None:
        short_description = '' if action == 'unresolved' else 'Český spisovatel.'
    if description is None:
        description = '' if action == 'unresolved' else 'Karel Čapek byl český spisovatel.'
    return dict(action=action, source_is_person=person, item_id=index,
                name=name if action != 'unresolved' else None, reason='Supplied evidence supports this outcome.',
                short_description=short_description, description=description,
                **(UNKNOWN_PERSON_FIELDS | person_fields))


def candidate(entity_id='existing', name='Karel Čapek', description='Czech writer', **options):
    return {'entity_id': entity_id, 'name': name, 'entity_type': 'person',
            'aliases': ['K. Čapek'], 'description': description, 'short_description': '',
            'wikidata_id': None, 'nlcr_authority_id': None, **UNKNOWN_PERSON_FIELDS, **options}


@pytest.mark.parametrize('portrait_on_member', [False, True])
def test_confirmed_create_preserves_shared_face_and_text_identity(engine, monkeypatch, portrait_on_member):
    doc = document()
    cluster, = doc.text_entity_clusters
    identity = cluster.identity
    identity.other_ids = {'wikidata_id': 'Q1', 'nlcr_authority_id': 'old', 'viaf': '123'}
    first, second = cluster.text_entities
    first.page_identity.identity = identity
    second.page_identity.identity.other_ids = {'wikidata_id': 'Q2', 'isni': '456'}
    portrait_identity = second.page_identity.identity if portrait_on_member else identity
    portrait = face(doc.page_layouts[0], portrait_identity)
    face_wrapper = portrait.face_metadata.page_identity
    portrait.face_metadata.creation_date_time = '2026-01-01T00:00:00+00:00'
    face_wrapper.creation_date_time = '2026-01-01T00:00:00+00:00'
    before_face = deepcopy(portrait.face_metadata.to_dict())
    expected_authorities = {'wikidata_id': 'Q42', 'viaf': '123', 'isni': '456'}
    engine.db_api_service.create_person.return_value = candidate(
        'created', description='App-confirmed long description', first_name='Karel',
        middle_names=None, surname='Čapek', birth_date='1890-01-09', death_date='1938',
        wikidata_id='Q42', nlcr_authority_id=None) | {'short_description': 'Confirmed summary'}
    distribute = doc.distribute_text_entity_identities

    def checked_distribution(clusters, *, shared_identity):
        assert clusters == [cluster] and shared_identity is identity
        assert second.page_identity.identity is not identity
        assert face_wrapper.identity is portrait_identity
        assert identity.other_ids == expected_authorities
        assert (identity.description, identity.short_description) == (
            'App-confirmed long description', 'Confirmed summary')
        return distribute(clusters, shared_identity=shared_identity)

    distribute_once = Mock(side_effect=checked_distribution)
    monkeypatch.setattr(doc, 'distribute_text_entity_identities', distribute_once)
    engine.process_document(doc)

    assert cluster.identity is identity
    assert (identity.first_name, identity.middle_names, identity.surname, identity.birth_date, identity.death_date) == (
        'Karel', None, 'Čapek', '1890-01-09', '1938')
    assert (identity.peoplegator_id, identity.name) == ('created', 'Karel Čapek')
    assert all(mention.page_identity.identity is identity for mention in doc.text_entities)
    assert portrait.face_metadata.page_identity is face_wrapper and face_wrapper.identity is identity
    before_face['page_identity']['identity'] = identity.to_dict()
    assert portrait.face_metadata.to_dict() == before_face
    distribute_once.assert_called_once_with([cluster], shared_identity=identity)
    engine.db_api_service.get_person_info.assert_not_called()


def test_create_receipt_survives_deferred_local_authority_reconciliation(engine, caplog):
    doc = document()
    cluster, = doc.text_entity_clusters
    wrappers = [member.page_identity for member in cluster.text_entities]
    original_people = [wrapper.identity for wrapper in wrappers]
    original_people[0].other_ids = {'viaf': '123'}
    original_people[1].other_ids = {'viaf': '456'}
    record = candidate('created', wikidata_id='Q42', nlcr_authority_id='jk01021023',
                       first_name='Karel', birth_date='1890-01', death_date='1938')
    engine.db_api_service.create_person.return_value = record
    engine.db_api_service.get_person_info.return_value = record

    with caplog.at_level(logging.INFO):
        engine.process_document(doc)
    receipt, = doc.entity_linking_journal
    assert receipt['state'] == 'created' and receipt['entity_id'] == 'created'
    assert cluster.identity.peoplegator_id is None
    assert [wrapper.identity for wrapper in wrappers] == original_people
    assert all(person.peoplegator_id is None for person in original_people)
    assert [person.other_ids for person in original_people] == [{'viaf': '123'}, {'viaf': '456'}]
    assert 'distribution deferred due to conflicting authority IDs' in caplog.text
    assert '1 processed; 0 linked; 0 failed; 1 skipped' in caplog.text

    original_people[1].other_ids['viaf'] = '123'
    with caplog.at_level(logging.INFO):
        engine.process_document(doc)
    assert cluster.identity.peoplegator_id == 'created'
    assert cluster.identity.other_ids == {'wikidata_id': 'Q42', 'nlcr_authority_id': 'jk01021023', 'viaf': '123'}
    assert (cluster.identity.first_name, cluster.identity.birth_date, cluster.identity.death_date) == (
        'Karel', '1890-01', '1938')
    assert all(wrapper.identity is cluster.identity for wrapper in wrappers)
    assert '1 processed; 1 linked; 0 failed; 0 skipped' in caplog.text
    engine.db_api_service.create_person.assert_called_once()
    engine.db_api_service.get_person_info.assert_called_once_with('created')
    engine.llm_prompter.assert_called_once()


def test_incomplete_app_authorities_leave_local_identities_and_receipt_unconfirmed(engine, caplog):
    doc = document()
    cluster, = doc.text_entity_clusters
    original = cluster.identity
    members = [member.page_identity.identity for member in cluster.text_entities]
    cluster.identity.other_ids = {'wikidata_id': 'Q42', 'nlcr_authority_id': 'jk01021023'}
    engine.db_api_service.create_person.return_value = {
        key: value for key, value in candidate('created').items()
        if key not in ('wikidata_id', 'nlcr_authority_id')
    }

    engine.process_document(doc)
    engine.process_document(doc)

    assert cluster.identity is original and original.peoplegator_id is None
    assert cluster.identity.other_ids == {'wikidata_id': 'Q42', 'nlcr_authority_id': 'jk01021023'}
    for member, identity in zip(cluster.text_entities, members, strict=True):
        assert member.page_identity.identity is identity
    assert doc.entity_linking_journal[0]['state'] == 'uncertain'
    assert 'invalid entity create response' in caplog.text
    engine.db_api_service.create_person.assert_called_once()
    engine.db_api_service.get_person_info.assert_not_called()


@pytest.mark.parametrize('update_succeeds', [False, True])
def test_selection_shares_confirmed_person_and_only_confirmed_description_updates(engine, update_succeeds):
    doc = document()
    cluster, = doc.text_entity_clusters
    identity = cluster.identity
    identity.other_ids = {'nlcr_authority_id': 'old'}
    selected = candidate('existing', 'Canonical app name', description='Stored details',
                         wikidata_id='Q42', nlcr_authority_id='jk01021023') | {'short_description': 'Stored summary'}
    updated = selected | {'description': 'New details', 'short_description': 'New summary'}
    engine.db_api_service.search_people.return_value = {'items': [selected]}
    engine.db_api_service.get_person_info.return_value = selected
    engine.db_api_service.update_person.return_value = updated if update_succeeds else None
    engine.llm_prompter.return_value = decision('select', 0, name=selected['name'],
                                               description='New details', short_description='New summary')

    engine.process_document(doc)

    expected = updated if update_succeeds else selected
    assert cluster.identity is identity
    assert (identity.peoplegator_id, identity.name) == ('existing', 'Canonical app name')
    assert (identity.description, identity.short_description) == (expected['description'], expected['short_description'])
    assert identity.other_ids == {'wikidata_id': 'Q42', 'nlcr_authority_id': 'jk01021023'}
    assert all(mention.page_identity.identity is identity for mention in doc.text_entities)
    engine.db_api_service.get_person_info.assert_called_once_with('existing')
    engine.db_api_service.update_person.assert_called_once_with(
        'existing', description='New details', short_description='New summary')


def identity(name='Karel Čapek', entity_id=None):
    from people_gator.core.layout import PeopleGatorIdentity
    return PeopleGatorIdentity(name, entity_id, {'wikidata_id': 'Q155855'})


def page_identity(person=None, suffix='old'):
    from people_gator.core.layout import PeopleGatorPageIdentity
    return PeopleGatorPageIdentity('person_' + suffix, 'MODS_PERSON_' + suffix, person or identity(),
                                   used_ai_models={'manual': 'review'}, confidence=.95)


def document(fmt='alto', names=('Karel Čapek', 'K. Čapek'), linked=None):
    from people_gator.core.layout import (
        PeopleGatorDocument, PeopleGatorIdentity, PeopleGatorTextEntityMention, PeopleGatorTextEntityCluster,
        PeopleGatorPageLayout,
    )
    from people_gator.text import LineAwareTextChunker
    root = Path(__file__).parent / 'resources' / 'text_chunking' / ('input.' + fmt + '.xml')
    pages = []
    for i in range(2):
        page = PeopleGatorPageLayout()
        if fmt == 'alto':
            page.from_altoxml(str(root))
        else:
            page.from_pagexml(str(root))
        page.id = 'p' + str(i)
        pages.append(page)
    doc = PeopleGatorDocument(page_layouts=pages)
    for page, name in zip(doc.page_layouts, names):
        first = LineAwareTextChunker(max_chars=10000).chunk_document(
            PeopleGatorDocument(page_layouts=[page])).chunks[0].mappings[0].line
        first.transcription = name + ', Czech writer.'
    chunks = LineAwareTextChunker(max_chars=10000).chunk_document(doc).chunks
    members = []
    for page, chunk, name in zip(doc.page_layouts, chunks, names):
        first = next(m for m in chunk.mappings if m.line is not None)
        line = first.line
        detected = PeopleGatorIdentity('Karel Čapek', None, description='Czech writer')
        m = PeopleGatorTextEntityMention(name, chunk.text[first.start:first.end],
                [(line, 0, len(name))], page_identity(detected, suffix='detected'))
        page.text_entities.append(m)
        members.append(m)
    consolidated = linked if linked is not None else PeopleGatorIdentity('Karel Čapek', None)
    consolidated.description = 'Czech writer'
    consolidated.short_description = 'writer'
    cluster = PeopleGatorTextEntityCluster(members, consolidated)
    doc.text_entity_clusters = [cluster]
    return doc


def face(page, person=None, source=None, suffix='1'):
    import numpy as np
    from people_gator.core.layout import PeopleGatorFaceRegionLayout, PeopleGatorFaceMetadata, Position
    meta = PeopleGatorFaceMetadata('face_' + suffix, 'MODS_FACE_' + suffix, page_identity(person, suffix),
                                  *[Position(10, 10) for _ in range(5)])
    result = PeopleGatorFaceRegionLayout('face_' + suffix, np.array([(0, 0), (20, 0), (20, 20), (0, 20)]), meta, source)
    page.regions.append(result)
    return result


def face_only(*persons):
    from people_gator.core.layout import PeopleGatorDocument, PeopleGatorPageLayout
    page = PeopleGatorPageLayout('p1', (100, 100))
    for i, person in enumerate(persons):
        face(page, person, suffix=str(i))
    return PeopleGatorDocument(page_layouts=[page])


def add_cluster(doc, name='Karel Čapek', description='French painter', person=None):
    from people_gator.core.layout import PeopleGatorIdentity, PeopleGatorTextEntityMention, PeopleGatorTextEntityCluster
    detected = PeopleGatorIdentity(name, None, description=description)
    m = PeopleGatorTextEntityMention(name, description, page_identity=page_identity(detected, suffix='added'))
    doc.page_layouts[-1].text_entities.append(m)
    consolidated = person if person is not None else PeopleGatorIdentity(name, None, description=description)
    c = PeopleGatorTextEntityCluster([m], consolidated)
    doc.text_entity_clusters.append(c)
    return c


@pytest.mark.parametrize('fmt', ['alto', 'page'])
def test_text_only_cross_page_aliases_rerun_and_xml(engine, fmt, tmp_path):
    from lxml import etree
    doc = document(fmt)
    cluster = doc.text_entity_clusters[0]
    members = list(cluster.text_entities)
    before = [(m.name, m.context, tuple(m.spans)) for m in members]
    wrappers = [m.page_identity for m in members]
    local_ids = [(wrapper.tag_id, wrapper.mods_id) for wrapper in wrappers]
    consolidated = cluster.identity
    cluster_list = doc.text_entity_clusters
    assert engine.process_document(doc) is doc
    assert doc.text_entity_clusters is cluster_list
    assert cluster.identity is consolidated and consolidated.peoplegator_id == 'created'
    assert all(m.page_identity.identity is consolidated for m in members)
    assert [(m.name, m.context, tuple(m.spans)) for m in members] == before
    for member, wrapper, ids in zip(members, wrappers, local_ids, strict=True):
        assert member.page_identity is wrapper
        assert (wrapper.tag_id, wrapper.mods_id) == ids
    receipt, = doc.entity_linking_journal
    assert receipt['source']['name'] == 'Karel Čapek'
    assert [record['provenance'] for record in receipt['source']['sources']] == ['text', 'text']
    engine.db_api_service.search_people.assert_called_once_with(query=['Karel Čapek', 'K. Čapek', 'writer', 'Czech writer'])
    engine.db_api_service.create_person.assert_called_once_with(name='Karel Čapek', aliases=['K. Čapek'],
                                                               description='Karel Čapek byl český spisovatel.',
                                                               short_description='Český spisovatel.', **UNKNOWN_PERSON_FIELDS)
    data = engine.llm_prompter.call_args.kwargs['data']
    sources = data['context']['sources']
    assert sources == [dict(name=m.name, context=m.context, proposed_name='Karel Čapek',
                            description='Czech writer', cluster=dict(name='Karel Čapek',
                                short_description='writer', description='Czech writer',
                                provisional=True, **UNKNOWN_PERSON_FIELDS), **UNKNOWN_PERSON_FIELDS) for m in members]
    engine.process_document(doc)
    assert [m.page_identity for m in members] == wrappers
    engine.db_api_service.create_person.assert_called_once()
    out = tmp_path / 'xml'
    out.mkdir()
    if fmt == 'alto':
        doc.to_altoxml(str(out))
    else:
        doc.to_pagexml(str(out))
    assert len(list(out.glob('*.xml'))) == 2
    for page, wrapper in zip(doc.page_layouts, wrappers, strict=True):
        tree = etree.parse(str(out / f'{page.id}.xml'))
        if fmt == 'alto':
            ns = {'alto': 'http://www.loc.gov/standards/alto/ns-v4#', 'mods': 'http://www.loc.gov/mods/v3'}
            tag, = tree.findall('alto:Tags/alto:NamedEntityTag', ns)
            assert tag.get('ID') == wrapper.tag_id
            assert tag.find('alto:XmlData/mods:mods', ns).get('ID') == wrapper.mods_id
            assert tree.findall(f'.//alto:String[@TAGREFS="{wrapper.tag_id}"]', ns)
    assert doc.text_entity_clusters is cluster_list


@pytest.mark.parametrize('count', [1, 3])
def test_ambiguous_candidates_never_create_or_overwrite(engine, count):
    doc = document()
    candidates = [candidate(str(i)) for i in range(count)]
    engine.db_api_service.search_people.return_value = {'items': candidates}
    engine.db_api_service.get_person_info.side_effect = lambda i: candidates[int(i)]
    engine.llm_prompter.return_value = decision()
    engine.process_document(doc)
    assert doc.text_entity_clusters[0].identity.peoplegator_id is None
    assert all(m.page_identity.identity.peoplegator_id is None for m in doc.text_entities)
    engine.db_api_service.create_person.assert_not_called()
    assert engine.llm_prompter.call_count == 1


def test_one_hit_still_uses_llm_with_hydrated_context(engine):
    doc = document()
    c = candidate()
    engine.db_api_service.search_people.return_value = {'items': [dict(c, score=999, item_id=99)]}
    engine.db_api_service.get_person_info.return_value = c
    engine.llm_prompter.return_value = decision('select', 0)
    engine.process_document(doc)
    assert doc.text_entity_clusters[0].identity.peoplegator_id == 'existing'
    engine.db_api_service.create_person.assert_not_called()
    supplied = engine.llm_prompter.call_args.kwargs['data']['entities']
    assert supplied[0]['item_id'] == 0 and 'score' not in supplied[0]
    assert supplied[0]['aliases'] == ['K. Čapek']


@pytest.mark.parametrize('bad', [
    None, {}, {'item_id': 0, 'name': 'Karel Čapek'},
    {'action': 'select', 'source_is_person': True, 'item_id': True, 'name': 'Karel Čapek', 'reason': 'x'},
    {'action': 'create', 'source_is_person': True, 'item_id': None, 'name': 'Karel Čapek', 'reason': ''},
])
def test_malformed_model_results_continue_without_creation(engine, bad):
    doc = document()
    engine.llm_prompter.return_value = bad
    assert engine.process_document(doc) is doc
    engine.db_api_service.create_person.assert_not_called()
    assert doc.text_entity_clusters[0].identity.peoplegator_id is None


@pytest.mark.parametrize('invalid', [
    {'item_id': 5}, {'item_id': -1}, {'item_id': None}, {'item_id': True},
    {'item_id': 0.0}, {'item_id': '0'}, {'name': 'Invented'}, {'name': ''},
    {'action': 'create', 'item_id': 0},
    {'action': 'create', 'item_id': None, 'name': 'Invented'},
    {'action': 'create', 'item_id': None, 'name': '   '},
    {'action': 'create', 'item_id': None, 'source_is_person': False},
    {'source_is_person': False}, {'source_is_person': 'true'},
    {'action': 'unresolved', 'name': None},
    {'action': 'unresolved', 'item_id': None},
    {'action': 'merge'}, {'reason': ''}, {'reason': '   '}, {'reason': 1},
    {'evidence': []},
])
def test_invalid_decisions_never_select_or_fall_through_to_create(engine, invalid):
    doc = document()
    engine.db_api_service.search_people.return_value = {'items': [candidate()]}
    engine.db_api_service.get_person_info.return_value = candidate()
    payload = {'action': 'select', 'source_is_person': True, 'item_id': 0,
               'name': 'Karel Čapek', 'reason': 'Supplied source context supports this person.'}
    engine.llm_prompter.return_value = dict(payload, **invalid)
    assert engine.process_document(doc) is doc
    engine.db_api_service.create_person.assert_not_called()
    assert doc.text_entity_clusters[0].identity.peoplegator_id is None


def test_positive_different_being_evidence_can_create(engine):
    doc = document()
    engine.db_api_service.search_people.return_value = {'items': [candidate(description='French painter')]}
    engine.db_api_service.get_person_info.return_value = candidate(description='French painter')
    engine.llm_prompter.return_value = decision('create')
    engine.process_document(doc)
    assert doc.text_entity_clusters[0].identity.peoplegator_id == 'created'


@pytest.mark.parametrize('response', [None, {}, {'items': None}, {'items': [None]}, {'items': [{'entity_id': ''}]}])
def test_bad_search_is_not_empty_search(engine, response):
    doc = document()
    engine.db_api_service.search_people.return_value = response
    assert engine.process_document(doc) is doc
    engine.llm_prompter.assert_not_called()
    engine.db_api_service.create_person.assert_not_called()


@pytest.mark.parametrize('detail', [None, {}, candidate(entity_id='wrong'), candidate(entity_type=None),
                                         candidate(aliases=[1]), candidate(description=42),
                                         candidate(entity_type='organization')])
def test_invalid_hydration_stops_before_decision_or_creation(engine, detail, caplog):
    doc = document()
    engine.db_api_service.search_people.return_value = {'items': [{'entity_id': 'existing'}]}
    engine.db_api_service.get_person_info.return_value = detail
    assert engine.process_document(doc) is doc
    engine.db_api_service.create_person.assert_not_called()
    engine.llm_prompter.assert_not_called()
    assert doc.text_entity_clusters[0].identity.peoplegator_id is None
    assert 'candidate retrieval failed' in caplog.text
    assert 'invalid candidate details response' in caplog.text



def test_non_person_candidate_cannot_be_selected(engine):
    engine.llm_prompter.return_value = decision('select', 0)
    with pytest.raises(ValueError, match='non-person candidate'):
        engine.match_entity('Karel Čapek', {}, [candidate(entity_type='organization')])


def test_shared_faces_resolve_once_and_unnamed_faces_stay_unchanged(engine):
    person = identity()
    doc = face_only(person, person, identity(None), identity('  '))
    before = [deepcopy(f.face_metadata.to_dict()) for f in doc.faces]
    engine.process_document(doc)
    assert [f.face_metadata.page_identity.identity.peoplegator_id for f in doc.faces] == ['created', 'created', None, None]
    engine.db_api_service.create_person.assert_called_once()
    for f, original in zip(doc.faces[2:], before[2:]):
        assert f.face_metadata.to_dict() == original


def test_protected_link_consolidates_agreeing_faces_and_mentions_without_requests(engine):
    doc = document()
    first_page, second_page = doc.page_layouts
    cluster, = doc.text_entity_clusters
    person = cluster.identity
    person.peoplegator_id = 'confirmed'
    portrait_person = deepcopy(person)
    first, duplicate, homonym, unresolved, off_page = [
        face(page, snapshot, suffix=str(index)) for index, (page, snapshot) in enumerate((
            (first_page, portrait_person), (first_page, deepcopy(person)),
            (first_page, deepcopy(person)), (first_page, identity(None)),
            (second_page, portrait_person),
        ))
    ]
    homonym.face_metadata.page_identity.identity.peoplegator_id = 'other-id'
    original = first.face_metadata.page_identity
    original.record_identifier = 'original-record'
    original.used_ai_models = {'record-source': 'first'}
    mention = first_page.text_entities[0]
    other_wrapper = second_page.text_entities[0].page_identity
    unresolved_wrapper = unresolved.face_metadata.page_identity
    distinct_wrapper = homonym.face_metadata.page_identity
    unresolved_before = unresolved_wrapper.to_dict()
    before = (mention.name, mention.context, tuple(mention.spans))
    engine.process_document(doc)

    assert first.face_metadata.page_identity is duplicate.face_metadata.page_identity is mention.page_identity is original
    assert original.record_identifier == 'original-record'
    assert original.used_ai_models == {'record-source': 'first'}
    assert original.identity is person is cluster.identity
    assert (mention.name, mention.context, tuple(mention.spans)) == before
    assert off_page.face_metadata.page_identity is second_page.text_entities[0].page_identity
    assert off_page.face_metadata.page_identity is not original
    assert off_page.face_metadata.page_identity.identity is person
    assert second_page.text_entities[0].page_identity is not other_wrapper
    assert homonym.face_metadata.page_identity is distinct_wrapper
    assert unresolved.face_metadata.page_identity is unresolved_wrapper
    assert unresolved_wrapper.to_dict() == unresolved_before
    engine.db_api_service.create_person.assert_not_called()
    engine.db_api_service.get_person_info.assert_not_called()
    engine.db_api_service.search_people.assert_not_called()
    engine.llm_prompter.assert_not_called()


def test_explicit_face_text_identity_reuses_one_resolution(engine):
    person = identity()
    doc = document(linked=person)
    f = face(doc.page_layouts[1], person)
    wrapper = f.face_metadata.page_identity
    engine.process_document(doc)
    assert doc.text_entity_clusters[0].identity is person
    assert wrapper.identity is person and person.peoplegator_id == 'created'
    engine.db_api_service.create_person.assert_called_once()


def caption_page(text):
    from people_gator.core.layout import PeopleGatorPageLayout
    from pero_ocr.core.layout import TextLine, RegionLayout
    from anno_page.core.layout import AnnoPageRegionLayout
    from anno_page.core.metadata import GraphicalObjectMetadata, RelatedLinesMetadata
    import numpy as np

    p = PeopleGatorPageLayout('p', (100, 100))
    polygon = np.array([(0, 0), (90, 0), (90, 10), (0, 10)])
    ln = TextLine(id='l', transcription=text, polygon=polygon)
    region = RegionLayout('r', polygon=polygon)
    region.lines = [ln]
    p.regions.append(region)
    refs = RelatedLinesMetadata('caption', 'MODS_CAPTION', [ln], relation=None)
    src = AnnoPageRegionLayout('image', polygon, graphical_metadata=GraphicalObjectMetadata(
        'image', 'MODS_IMAGE', title=text, caption_lines_metadata=refs))
    return p, ln, src


def caption_document():
    from people_gator.core.layout import (
        PeopleGatorDocument, PeopleGatorIdentity, PeopleGatorTextEntityMention, PeopleGatorTextEntityCluster,
    )

    p, ln, src = caption_page('Karel Čapek, Czech writer.')
    detected = PeopleGatorIdentity(None, None, description='Czech writer')
    m = PeopleGatorTextEntityMention('Karel Čapek', ln.transcription, [(ln, 0, 11)], page_identity(detected))
    p.text_entities.append(m)
    c = PeopleGatorTextEntityCluster([m], PeopleGatorIdentity('Karel Čapek', None, description='Czech writer'))
    doc = PeopleGatorDocument(page_layouts=[p], text_entity_clusters=[c])
    f = face(p, source=src)
    return doc, c, f


def test_caption_support_reconciles_named_face_and_cluster(engine):
    doc, cluster, f = caption_document()
    wrapper = f.face_metadata.page_identity
    engine.db_api_service.create_person.return_value = candidate('created', wikidata_id='Q155855')
    engine.process_document(doc)
    assert cluster.identity.peoplegator_id == 'created'
    assert f.face_metadata.page_identity is wrapper
    assert wrapper.identity is cluster.identity and wrapper.identity.other_ids == {'wikidata_id': 'Q155855'}
    engine.db_api_service.create_person.assert_called_once()


def test_caption_merge_preserves_face_evidence_in_document_order(engine):
    doc, cluster, first_face = caption_document()
    cluster.identity = identity()
    later_page, _, later_source = caption_page('A second portrait')
    later_page.id = 'later'
    doc.page_layouts.append(later_page)
    later_face = face(later_page, person=cluster.identity, source=later_source)

    engine.process_document(doc)

    evidence = engine.llm_prompter.call_args.kwargs['data']['context']
    assert evidence['captions'] == ['Karel Čapek, Czech writer.', 'A second portrait']
    assert first_face.face_metadata.page_identity.identity.peoplegator_id == 'created'
    assert later_face.face_metadata.page_identity.identity.peoplegator_id == 'created'
    engine.db_api_service.create_person.assert_called_once()


@pytest.mark.parametrize('with_face', [False, True], ids=['text-only', 'caption-reconciled'])
def test_normalized_text_proposal_reaches_entity_creation(with_face, monkeypatch):
    from people_gator.core.document_parser import engine_factory
    from people_gator.core.layout import PeopleGatorDocument, PeopleGatorIdentity
    from people_gator.engines import llm

    canonical_name = 'Jan Novák'
    original_names = ['JAN NOVÁK', 'J. NOVÁK']
    contexts = ['JAN NOVÁK vystoupil.', 'Poté promluvil J. NOVÁK.']
    text = ' '.join(contexts)
    page, line, source = caption_page(text)
    doc = PeopleGatorDocument(page_layouts=[page])
    if with_face:
        person = PeopleGatorIdentity(canonical_name, peoplegator_id=None)
        face(page, person, source=source)

    detection = {'entities': [dict(
        name=canonical_name, type='being', info=None, first_name=None, middle_names=None,
        surname=None, birth_date=None, death_date=None,
        mentions=[dict(name=name, context=context) for name, context in zip(original_names, contexts)])]}
    clustering = {'clusters': [dict(name=canonical_name, entity_indices=[1, 2],
                                    short_description=None, long_description=None,
                                    first_name='Jan', middle_names=None, surname='Novák',
                                    birth_date=None, death_date=None)]}
    matching = decision('create', name=canonical_name, short_description='', description='',
                        first_name='Jan', surname='Novák')
    create_response = Mock(side_effect=[
        responses_result(status='completed', output_text=json.dumps(payload))
        for payload in (detection, clustering, matching)
    ])
    monkeypatch.setattr(llm, 'OpenAI', Mock(return_value=NS(responses=NS(create=create_response))))
    db = Mock()
    db.search_people.return_value = {'items': []}
    db.create_person.return_value = candidate('created', canonical_name, description='',
                                             aliases=['J. NOVÁK'], first_name='Jan', surname='Novák')
    resources = Path(__file__).resolve().parents[1] / 'resources'
    config = ConfigParser()
    config.read(resources / 'config.example.ini')

    engine_factory(config['ENGINE_TEXT_DETECTION'], str(resources), 'cpu').process_document(doc)
    mentions = list(page.text_entities)
    assert [m.page_identity.identity.name for m in mentions] == [canonical_name, canonical_name]
    engine_factory(config['ENGINE_TEXT_CLUSTERING'], str(resources), 'cpu').process_document(doc)
    cluster, = doc.text_entity_clusters
    assert cluster.identity.name == canonical_name
    assert cluster.text_entities == mentions
    engine_factory(config['ENGINE_ENTITY_MATCHING'], str(resources), 'cpu', db).process_document(doc)

    assert create_response.call_count == 3
    db.create_person.assert_called_once_with(name=canonical_name, aliases=['J. NOVÁK'],
                                             description='', short_description='',
                                             first_name='Jan', middle_names=None, surname='Novák',
                                             birth_date=None, death_date=None)
    assert cluster.identity.peoplegator_id == 'created'
    assert cluster.identity.first_name == 'Jan' and cluster.identity.surname == 'Novák'
    rendered = create_response.call_args.kwargs['input'][1]['content'][0]['text']
    evidence = json.loads(rendered.split('SOURCE EVIDENCE: ', 1)[1].split('CANDIDATES: ', 1)[0])
    assert not (UNKNOWN_PERSON_FIELDS.keys() & evidence.keys())
    assert all(record['first_name'] is None for record in evidence['sources'])
    assert all(record['cluster']['first_name'] == 'Jan' for record in evidence['sources'])
    if with_face:
        assert doc.faces[0].face_metadata.page_identity.identity is cluster.identity
    assert page.text_entities == mentions
    assert line.transcription == text
    assert [(m.name, m.context) for m in mentions] == list(zip(original_names, contexts))
    for mention, name in zip(mentions, original_names):
        start = text.index(name)
        end = start + len(name)
        assert mention.spans == [(line, start, end)]


@pytest.mark.parametrize('ambiguous', [False, True])
def test_same_name_on_page_or_ambiguous_caption_does_not_reconcile(engine, ambiguous):
    doc, cluster, f = caption_document()
    if ambiguous:
        add_cluster(doc)
        # A second caption occurrence from another cluster shares the exact source.
        doc.text_entity_clusters[-1].text_entities[0].spans = cluster.text_entities[0].spans
        doc.text_entity_clusters[-1].text_entities[0].context = cluster.text_entities[0].context
    else:
        f.source_region.graphical_metadata.title = None
    engine.llm_prompter.side_effect = [decision('create'), *[decision() for _ in range(2 if ambiguous else 1)]]
    engine.process_document(doc)
    assert cluster.identity.peoplegator_id == 'created'
    assert f.face_metadata.page_identity.identity.peoplegator_id is None
    # Prior same-name create is offered as a candidate despite search-index lag.
    assert engine.llm_prompter.call_args.kwargs['data']['entities'][0]['item_id'] == 0
    assert 'entity_id' not in engine.llm_prompter.call_args.kwargs['data']['entities'][0]
    engine.db_api_service.create_person.assert_called_once()


def test_distinct_homonymous_clusters_not_collapsed(engine):
    doc = document()
    other = add_cluster(doc)
    engine.db_api_service.create_person.side_effect = [candidate('writer'), candidate('painter')]
    engine.llm_prompter.side_effect = [decision('create'), decision('create')]
    original_clusters = list(doc.text_entity_clusters)
    engine.process_document(doc)
    assert doc.text_entity_clusters == original_clusters
    assert [c.identity.peoplegator_id for c in doc.text_entity_clusters] == ['writer', 'painter']
    assert other.text_entities[0].page_identity.identity.peoplegator_id == 'painter'
    assert engine.db_api_service.create_person.call_count == 2


def test_search_lag_reuses_created_entity_only_with_context(engine):
    doc = document()
    other = add_cluster(doc, description='Czech writer')
    engine.llm_prompter.side_effect = [decision('create'), decision('select', 0)]
    engine.process_document(doc)
    assert other.identity.peoplegator_id == doc.text_entity_clusters[0].identity.peoplegator_id == 'created'
    assert len(doc.text_entity_clusters) == 2
    engine.db_api_service.create_person.assert_called_once()


def test_protected_ids_and_local_identity_metadata_survive(engine):
    doc = document(linked=identity(entity_id='manual'))
    m = doc.text_entities[0]
    m.page_identity = page_identity(identity('source spelling', 'manual'))
    wrapper, person = m.page_identity, m.page_identity.identity
    before = deepcopy(wrapper.to_dict())
    f = face(doc.page_layouts[0], doc.text_entity_clusters[0].identity)
    engine.process_document(doc)
    assert m.page_identity is wrapper and wrapper.identity is person
    assert wrapper.to_dict() == before
    assert doc.text_entities[1].page_identity.identity.peoplegator_id is None
    assert f.face_metadata.page_identity.identity.peoplegator_id == 'manual'
    engine.db_api_service.search_people.assert_not_called()
    engine.db_api_service.create_person.assert_not_called()


def test_conflicting_protected_cluster_members_remain_untouched(engine):
    doc = document(linked=identity(entity_id='one'))
    m = doc.text_entities[0]
    m.page_identity = page_identity(identity(entity_id='two'))
    engine.process_document(doc)
    doc.distribute_text_entity_identities()
    assert doc.text_entity_clusters[0].identity.peoplegator_id == 'one'
    assert m.page_identity.identity.peoplegator_id == 'two'
    assert doc.text_entities[1].page_identity.identity.peoplegator_id is None
    engine.db_api_service.search_people.assert_not_called()


@pytest.mark.parametrize('response', [
    None, {}, {'entity_id': ''}, {'entity_id': 1}, {'entity_id': 'created'},
    candidate('created', entity_type='organization'), candidate('created', name='different person'),
    {key: value for key, value in candidate('created').items() if key != 'birth_date'},
    candidate('created', surname=42), candidate('created', aliases=[42]),
])
def test_uncertain_write_is_journaled_and_not_retried(engine, response):
    doc = document()
    engine.db_api_service.create_person.return_value = response
    assert engine.process_document(doc) is doc
    assert doc.entity_linking_journal[0]['state'] == 'uncertain'
    assert all(m.page_identity.identity.peoplegator_id is None for m in doc.text_entities)
    engine.process_document(doc)
    engine.db_api_service.create_person.assert_called_once()
    engine.db_api_service.get_person_info.assert_not_called()
    engine.llm_prompter.assert_called_once()


@pytest.mark.parametrize('operation', ['search_people', 'get_person_info', 'llm', 'create_person'])
def test_failures_keep_private_payloads_out_and_never_fabricate_success(engine, operation, caplog):
    doc = document()
    if operation == 'get_person_info':
        engine.db_api_service.search_people.return_value = {'items': [{'entity_id': 'existing'}]}
    target = {
        'llm': engine.llm_prompter,
        'search_people': engine.db_api_service.search_people,
        'get_person_info': engine.db_api_service.get_person_info,
        'create_person': engine.db_api_service.create_person,
    }[operation]
    target.side_effect = RuntimeError('private-credential OCR name provider body')
    assert engine.process_document(doc) is doc
    assert 'private-credential' not in caplog.text
    assert doc.text_entity_clusters[0].identity.peoplegator_id is None
    assert all(m.page_identity.identity.peoplegator_id is None for m in doc.text_entities)
    if operation != 'create_person':
        engine.db_api_service.create_person.assert_not_called()
    else:
        engine.process_document(doc)
        engine.db_api_service.create_person.assert_called_once()


def test_partial_retry_preserves_success_and_does_not_repeat_creation(engine):
    doc = document()
    other = add_cluster(doc, name='Ada Lovelace', description='mathematician')
    engine.llm_prompter.side_effect = [decision('create'), RuntimeError('private')]
    assert engine.process_document(doc) is doc
    assert doc.text_entity_clusters[0].identity.peoplegator_id == 'created'
    assert other.identity.peoplegator_id is None
    engine.db_api_service.create_person.return_value = candidate('ada', 'Ada Lovelace')
    engine.llm_prompter.side_effect = None
    engine.llm_prompter.return_value = decision('create', name='Ada Lovelace')
    engine.process_document(doc)
    assert other.identity.peoplegator_id == 'ada'
    assert engine.db_api_service.create_person.call_count == 2


def test_receipt_replays_after_in_memory_propagation_failure(engine, monkeypatch):
    doc = document()
    engine.db_api_service.get_person_info.return_value = candidate('created')
    apply = engine._apply
    monkeypatch.setattr(engine, '_apply', Mock(side_effect=RuntimeError('private')))
    with pytest.raises(RuntimeError):
        engine.process_document(doc)
    assert doc.entity_linking_journal[0]['state'] == 'created'
    monkeypatch.setattr(engine, '_apply', apply)
    engine.process_document(doc)
    assert doc.text_entity_clusters[0].identity.peoplegator_id == 'created'
    engine.db_api_service.create_person.assert_called_once()


@pytest.mark.parametrize('name', [None, '', '   ', 'unknown', '1234'])
def test_unusable_names_do_not_mutate_app(engine, name):
    doc = face_only(identity(name))
    engine.process_document(doc)
    engine.db_api_service.search_people.assert_not_called()
    engine.db_api_service.create_person.assert_not_called()


def test_non_person_source_with_no_candidates_stays_unresolved(engine):
    doc = face_only(identity('A company'))
    engine.llm_prompter.return_value = decision(person=False)
    engine.process_document(doc)
    engine.db_api_service.create_person.assert_not_called()


def test_empty_and_missing_db(engine):
    from people_gator.core.layout import PeopleGatorDocument
    engine.process_document(PeopleGatorDocument())
    engine.db_api_service.search_people.assert_not_called()
    engine.db_api_service = None
    doc = document()
    assert engine.process_document(doc) is doc
    assert doc.text_entity_clusters[0].identity.peoplegator_id is None


@pytest.mark.parametrize('with_db', [False, True])
def test_document_parser_config_omits_optional_face_assignment_stage(engine, monkeypatch, tmp_path, with_db):
    from people_gator.core import document_parser
    prompt = tmp_path / 'prompt.json'
    prompt.write_text(json.dumps({'user': '{{ name }} {{ context }} {{ entities }}'}))
    cfg = ConfigParser()
    cfg.read_dict({'ENGINE_1': {'METHOD': 'ENTITY_MATCHING', 'PROMPT_TEMPLATE_PATH': str(prompt)}})
    if with_db:
        cfg.read_dict({'DB_API': {'API_URL': 'https://example.invalid'}})
    monkeypatch.setattr(document_parser, 'DatabaseApiService', Mock(return_value=engine.db_api_service))
    parser = document_parser.DocumentParser(cfg, 'cpu', str(tmp_path))
    parser.engines[0].llm_prompter = engine.llm_prompter
    doc = document()
    assert parser.process_document(doc) is doc
    assert len(parser.engines) == 1
    assert (doc.text_entity_clusters[0].identity.peoplegator_id is not None) == with_db


def test_db_helpers_preserve_string_query_and_support_multi_term_metadata():
    from people_gator.core.db import DatabaseApiService
    service = object.__new__(DatabaseApiService)
    service.api_url = 'https://example.invalid/'
    service.connector = Mock()
    service.connector.get.return_value = NS(status_code=200, json=lambda: {'items': []})
    service.search_entities('Karel')
    assert service.connector.get.call_args.kwargs['params'] == {'query.text': 'Karel'}
    service.search_entities(['Karel', ' Karel ', '', 'writer'])
    assert service.connector.get.call_args.kwargs['params'] == {'query.text': ['Karel', 'writer']}
    service.connector.post.return_value = NS(status_code=201, json=lambda: {'entity_id': 'new'})
    assert service.create_entity('Karel', aliases=['K.', 'K.'], description='writer', short_description='author') == {'entity_id': 'new'}
    payload = service.connector.post.call_args.kwargs['json']
    assert payload['entity_type'] == 'person' and payload['aliases'] == ['K.']
    assert payload['description'] == 'writer' and payload['short_description'] == 'author'
    service.create_entity('Karel')
    payload = service.connector.post.call_args.kwargs['json']
    assert payload['aliases'] == [] and payload['description'] == payload['short_description'] == ''


@pytest.mark.parametrize('stored', [None, '', 'He was a Czech writer.',
                                  'Karel Čapek byl český spisovatel a napsal R.U.R.'])
def test_selected_descriptions_patch_only_changed_fields_and_reach_later_units(engine, stored):
    from people_gator.core.db import DatabaseApiService

    doc = document()
    doc.text_entity_clusters[0].identity.description = 'Wrote R.U.R.'
    later = add_cluster(doc, description='Czech writer')
    long = 'Karel Čapek byl český spisovatel a napsal R.U.R.'
    short = 'Český spisovatel a dramatik.'
    selected = candidate(description=stored, birth_date='1890')
    service = object.__new__(DatabaseApiService)
    service.api_url = 'https://example.invalid/'
    service.connector = Mock()
    search = NS(status_code=200, json=lambda: {'items': [{'entity_id': 'existing'}]})
    details = NS(status_code=200, json=lambda: selected)
    service.connector.get.side_effect = [search, details, search]
    service.connector.patch.return_value = NS(
        status_code=200, json=lambda: dict(selected, description=long, short_description=short, birth_date='1890-01', death_date='1938'))
    engine.db_api_service = service
    engine.llm_prompter.return_value = decision('select', 0, short_description=short, description=long, birth_date='1890-01')

    engine.process_document(doc)

    assert doc.text_entity_clusters[0].identity.peoplegator_id == later.identity.peoplegator_id == 'existing'
    expected = {'short_description': short, 'birth_date': '1890-01'}
    if stored != long:
        expected['description'] = long
    service.connector.patch.assert_called_once_with('https://example.invalid/api/v1/people/existing', json=expected)
    service.connector.post.assert_not_called()
    first, second = [call.kwargs['data']['entities'][0] for call in engine.llm_prompter.call_args_list]
    assert first['description'] == stored and first['short_description'] == ''
    assert second['description'] == long and second['short_description'] == short
    assert selected['description'] == stored and selected['short_description'] == ''
    assert (first['birth_date'], first['death_date']) == ('1890', None)
    assert (second['birth_date'], second['death_date']) == ('1890-01', '1938')
    assert (later.identity.birth_date, later.identity.death_date) == ('1890-01', '1938')
    assert service.connector.get.call_count == 3


@pytest.mark.parametrize('outcome', ['updated', 'patch_failure', 'authority_conflict'])
def test_separate_clusters_share_confirmed_person_after_later_match(engine, tmp_path, outcome, caplog):
    from lxml import etree

    doc = document(fmt='page')
    first, = doc.text_entity_clusters
    original = first.identity
    first.identity.other_ids = {'viaf': '123'}
    later = add_cluster(doc, description='Additional evidence')
    member, = later.text_entities
    line = first.text_entities[-1].spans[0][0]
    start = len(line.transcription) + 1
    line.transcription += ' ' + member.name
    member.spans = [(line, start, len(line.transcription))]
    later.identity.other_ids = {'viaf': '456'} if outcome == 'authority_conflict' else {'isni': '456'}
    clusters = [first, later]
    memberships = [tuple(cluster.text_entities) for cluster in clusters]
    wrappers = [member.page_identity for member in doc.text_entities]
    spans = [tuple(member.spans) for member in doc.text_entities]
    later_person = later.identity
    selected = candidate(description='Initial details', wikidata_id='Q42', nlcr_authority_id=None)
    selected['short_description'] = 'Initial summary'
    updated = selected | {'description': 'Updated details', 'short_description': 'Updated summary'}
    engine.db_api_service.search_people.return_value = {'items': [selected]}
    engine.db_api_service.get_person_info.return_value = selected
    engine.db_api_service.update_person.return_value = None if outcome == 'patch_failure' else updated
    engine.llm_prompter.side_effect = [
        decision('select', 0, description=selected['description'], short_description=selected['short_description']),
        decision('select', 0, description=updated['description'], short_description=updated['short_description']),
    ]

    with caplog.at_level(logging.INFO):
        engine.process_document(doc)

    assert doc.text_entity_clusters == clusters
    assert [tuple(cluster.text_entities) for cluster in clusters] == memberships
    expected_wrappers = wrappers if outcome == 'authority_conflict' else [*wrappers[:2], wrappers[1]]
    assert [member.page_identity for member in doc.text_entities] == expected_wrappers
    assert [tuple(member.spans) for member in doc.text_entities] == spans
    assert first.identity is original
    engine.db_api_service.get_person_info.assert_called_once_with('existing')
    engine.db_api_service.update_person.assert_called_once_with(
        'existing', description='Updated details', short_description='Updated summary')
    if outcome == 'authority_conflict':
        assert later.identity is later_person and later.identity.peoplegator_id is None
        assert later.identity.other_ids == {'viaf': '456'}
        assert wrappers[-1].identity is not original
        assert original.description == selected['description']
        assert '2 processed; 1 linked; 0 failed; 1 skipped' in caplog.text
        return

    assert later.identity is original
    assert all(member.page_identity.identity is original for member in doc.text_entities)
    assert original.other_ids == {'wikidata_id': 'Q42', 'viaf': '123', 'isni': '456'}
    expected = updated if outcome == 'updated' else selected
    assert (original.description, original.short_description) == (expected['description'], expected['short_description'])
    assert '2 processed; 2 linked; 0 failed; 0 skipped' in caplog.text

    doc.to_pagexml(str(tmp_path))
    persisted = []
    for path in sorted(tmp_path.glob('*.xml')):
        for line in etree.parse(str(path)).xpath('//*[local-name()="TextLine" and @custom]'):
            persisted.extend(entry['page_identity']['identity']
                             for entry in json.loads(line.attrib['custom']).get('text_entities', []))
    assert persisted == [original.to_dict()] * len(wrappers)


def test_created_descriptions_are_sent_in_post_and_offered_during_search_lag(engine):
    from people_gator.core.db import DatabaseApiService

    doc = document()
    later = add_cluster(doc, description='Czech writer')
    service = object.__new__(DatabaseApiService)
    service.api_url = 'https://example.invalid/'
    service.connector = Mock()
    service.connector.get.return_value = NS(status_code=200, json=lambda: {'items': []})
    structured = dict(first_name='Karel', middle_names=None, surname='Čapek', birth_date='1890', death_date='1938-12-25')
    supplied = decision('create', **structured)
    service.connector.post.return_value = NS(status_code=201, json=lambda: candidate(
        'created', description=supplied['description'], **structured) | {'short_description': supplied['short_description']})
    engine.db_api_service = service
    engine.llm_prompter.side_effect = [supplied, decision('select', 0, **structured)]

    engine.process_document(doc)

    assert doc.text_entity_clusters[0].identity.peoplegator_id == later.identity.peoplegator_id == 'created'
    service.connector.post.assert_called_once_with('https://example.invalid/api/v1/people', json={
        'name': 'Karel Čapek', 'aliases': ['K. Čapek'], 'wikidata_id': None,
        'nlcr_authority_id': None, **structured, 'description': 'Karel Čapek byl český spisovatel.',
        'short_description': 'Český spisovatel.',
    })
    second = engine.llm_prompter.call_args.kwargs['data']['entities'][0]
    assert second['description'] == 'Karel Čapek byl český spisovatel.'
    assert second['short_description'] == 'Český spisovatel.'
    assert {key: second[key] for key in structured} == structured
    assert (later.identity.birth_date, later.identity.death_date) == ('1890', '1938-12-25')
    service.connector.patch.assert_not_called()


@pytest.mark.parametrize('action', ['select', 'unresolved'])
def test_blank_descriptions_without_evidence_do_not_mutate_entities(engine, action):
    doc = face_only(identity())
    record = candidate(description=None)
    unrelated = candidate(entity_id='unrelated', name='Another Person', description='French painter')
    engine.db_api_service.search_people.return_value = {'items': [record, unrelated]}
    engine.db_api_service.get_person_info.side_effect = [record, unrelated]
    engine.llm_prompter.return_value = decision(action, 0 if action == 'select' else None,
                                               short_description='', description='')

    engine.process_document(doc)

    expected = 'existing' if action == 'select' else None
    assert doc.faces[0].face_metadata.page_identity.identity.peoplegator_id == expected
    engine.db_api_service.update_person.assert_not_called()
    engine.db_api_service.create_person.assert_not_called()


@pytest.mark.parametrize('invalid', [{'short_description': '   '}, {'description': None},
                                     {'description': 'Invalid\x00description'}, {'description': ''}])
def test_invalid_consolidation_cannot_erase_existing_descriptions(engine, invalid):
    doc = face_only(identity())
    record = candidate()
    engine.db_api_service.search_people.return_value = {'items': [record]}
    engine.db_api_service.get_person_info.return_value = record
    engine.llm_prompter.return_value = dict(decision('select', 0), **invalid)

    engine.process_document(doc)

    assert doc.faces[0].face_metadata.page_identity.identity.peoplegator_id is None
    assert record['description'] == 'Czech writer'
    engine.db_api_service.update_person.assert_not_called()
    engine.db_api_service.create_person.assert_not_called()


def test_llm_unresolved_name_only_candidate_does_not_create(engine):
    doc = face_only(identity())
    engine.db_api_service.search_people.return_value = {'items': [candidate(description='')]}
    engine.db_api_service.get_person_info.return_value = candidate(description='')
    engine.llm_prompter.return_value = decision()
    engine.process_document(doc)
    assert doc.faces[0].face_metadata.page_identity.identity.peoplegator_id is None
    engine.db_api_service.create_person.assert_not_called()


def test_mention_evidence_survives_until_linking_reuses_the_original_wrapper(engine):
    doc = document()
    cluster = doc.text_entity_clusters[0]
    cluster.identity.description = cluster.identity.short_description = None
    m = doc.text_entities[0]
    m.page_identity = page_identity(identity('K. Čapek'))
    wrapper, person = m.page_identity, m.page_identity.identity
    original = (m.name, m.context, tuple(m.spans), wrapper.tag_id, wrapper.mods_id)
    engine.process_document(doc)
    assert wrapper is m.page_identity and wrapper.identity is cluster.identity
    assert wrapper.identity is not person and person.peoplegator_id is None
    assert (m.name, m.context, tuple(m.spans), wrapper.tag_id, wrapper.mods_id) == original
    assert engine.llm_prompter.call_args.kwargs['data']['context']['descriptions'] == ['Czech writer']
    assert engine.db_api_service.create_person.call_args.kwargs['description'] == 'Karel Čapek byl český spisovatel.'
    assert cluster.identity.peoplegator_id == 'created'


def test_no_source_descriptions_still_supports_reliable_zero_hit_creation(engine):
    doc = document()
    c = doc.text_entity_clusters[0]
    c.identity.description = c.identity.short_description = None
    for m in c.text_entities:
        m.page_identity.identity.description = None
    engine.llm_prompter.return_value = decision('create', short_description='', description='')
    engine.process_document(doc)
    assert c.identity.peoplegator_id == 'created'
    payload = engine.db_api_service.create_person.call_args.kwargs
    assert payload['short_description'] == payload['description'] == ''


def test_conflicting_protected_caption_links_are_not_merged(engine):
    doc, cluster, f = caption_document()
    cluster.identity = identity(entity_id='text-manual')
    f.face_metadata.page_identity.identity.peoplegator_id = 'face-manual'
    engine.process_document(doc)
    assert f.face_metadata.page_identity.identity.peoplegator_id == 'face-manual'
    assert cluster.identity.peoplegator_id == 'text-manual'
    engine.db_api_service.search_people.assert_not_called()


def test_repeated_cluster_and_shared_cluster_identity_resolve_once_in_stable_order(engine):
    doc = document(linked=identity())
    person = doc.text_entity_clusters[0].identity
    second = add_cluster(doc, name='Other alias', description='Czech writer', person=person)
    doc.text_entity_clusters.insert(1, doc.text_entity_clusters[0])
    f = face(doc.page_layouts[0], person)
    engine.process_document(doc)
    assert person.peoplegator_id == second.identity.peoplegator_id == 'created'
    assert f.face_metadata.page_identity.identity is person
    assert engine.llm_prompter.call_args.kwargs['data']['name'] == 'Karel Čapek'
    engine.db_api_service.create_person.assert_called_once()


def test_local_text_ids_avoid_existing_region_and_face_identity_metadata(engine):
    from anno_page.core.layout import AnnoPageRegionLayout
    from anno_page.core.metadata import GraphicalObjectMetadata

    doc = document()
    page = doc.page_layouts[0]
    page.text_entities[0].page_identity = None
    page.regions[0].id = 'person_text_001'
    f = face(page, identity(None))
    f.face_metadata.page_identity.mods_id = 'MODS_PERSON_TEXT_0002'
    page.regions.extend([
        AnnoPageRegionLayout('untagged-image', f.polygon),
        AnnoPageRegionLayout('tagged-image', f.polygon, graphical_metadata=GraphicalObjectMetadata(
            'person_text_003', 'MODS_IMAGE')),
    ])
    engine.process_document(doc)
    m = doc.text_entities[0]
    assert m.page_identity.tag_id == 'person_text_004'
    assert m.page_identity.mods_id == 'MODS_PERSON_TEXT_0004'
    assert f.face_metadata.page_identity.identity.peoplegator_id is None


def test_multiline_and_single_line_mentions_keep_provenance_and_original_objects(engine):
    from people_gator.core.layout import PeopleGatorTextEntityMention
    doc = document()
    c = doc.text_entity_clusters[0]
    page = doc.page_layouts[0]
    region = next(r for r in page.regions if len(r.lines) > 1)
    a, b = region.lines[:2]
    a.transcription, b.transcription = 'Karel', 'Čapek'
    spans = [(a, 0, 5), (b, 0, 5)]
    multiline = PeopleGatorTextEntityMention('Karel\nČapek', 'Karel\nČapek', spans)
    single = PeopleGatorTextEntityMention('Karel', 'Karel', [(a, 0, 5)])
    page.text_entities.extend([multiline, single])
    c.text_entities.extend([multiline, single])
    engine.process_document(doc)
    assert multiline.spans == spans
    assert single.spans == [(a, 0, 5)]
    assert multiline.name == 'Karel\nČapek' and single.name == 'Karel'
    assert all(m.page_identity.identity.peoplegator_id == 'created' for m in c.text_entities)
    assert multiline.page_identity is single.page_identity is page.text_entities[0].page_identity
    assert c.text_entities[1].page_identity is not multiline.page_identity


def test_uncertain_write_also_blocks_other_same_name_sources_on_retry(engine):
    doc = document()
    other = add_cluster(doc)
    engine.db_api_service.create_person.side_effect = RuntimeError('lost response')
    assert engine.process_document(doc) is doc
    engine.process_document(doc)
    assert other.identity.peoplegator_id is None
    engine.db_api_service.create_person.assert_called_once()


def test_one_page_document_uncertain_write_journal_survives_retry(engine, tmp_path):
    from people_gator.core.checkpoints import load_checkpoint, save_checkpoint

    pending = tmp_path / 'pending'
    save_checkpoint(pending, face_only(identity()), {'next_step': 0})
    doc, _ = load_checkpoint(pending)
    assert doc.entity_linking_journal == []

    engine.db_api_service.create_person.return_value = None
    assert engine.process_document(doc) is doc
    engine.process_document(doc)
    completed = tmp_path / 'completed'
    save_checkpoint(completed, doc, {'next_step': 1})
    restored, _ = load_checkpoint(completed)
    engine.process_document(restored)
    engine.db_api_service.create_person.assert_called_once()

    engine.process_document(face_only(identity()))
    assert engine.db_api_service.create_person.call_count == 2


@pytest.mark.parametrize('missing', ['face_metadata', 'page_identity', 'identity'])
def test_face_with_incomplete_identity_is_ignored(engine, missing):
    doc = face_only(identity())
    face = doc.faces[0]
    if missing == 'face_metadata':
        face.face_metadata = None
    elif missing == 'page_identity':
        face.face_metadata.page_identity = None
    else:
        face.face_metadata.page_identity.identity = None
    assert engine.process_document(doc) is doc
    engine.db_api_service.search_people.assert_not_called()


@pytest.mark.parametrize('invalid', ['foreign', 'overlap', 'empty'])
def test_invalid_cluster_membership_aborts_before_app_mutation(engine, invalid):
    doc = document()
    if invalid == 'empty':
        doc.text_entity_clusters[0].text_entities = []
    elif invalid == 'overlap':
        other = add_cluster(doc)
        other.text_entities.append(doc.text_entities[0])
    else:
        doc.text_entity_clusters[0].text_entities.append(deepcopy(doc.text_entities[0]))
    with pytest.raises(ValueError, match='original cluster members'):
        engine.process_document(doc)
    engine.db_api_service.search_people.assert_not_called()


@pytest.mark.parametrize('invalid', [
    {'item_id': True}, {'item_id': -1}, {'item_id': None},
    {'source_is_person': False}, {'action': 'create', 'item_id': 0},
])
def test_strict_schema_and_decision_validation_reject_forged_model_instances(engine, invalid):
    from people_gator.engines.entity_matching import EntityMatchingResult
    doc = document()
    engine.db_api_service.search_people.return_value = {'items': [candidate()]}
    engine.db_api_service.get_person_info.return_value = candidate()
    payload = decision('select', 0)
    engine.llm_prompter.side_effect = lambda response_model, **_: response_model.model_construct(
        **dict(payload, **invalid))
    assert engine.process_document(doc) is doc
    engine.db_api_service.create_person.assert_not_called()
    assert doc.text_entity_clusters[0].identity.peoplegator_id is None
    schema = EntityMatchingResult.model_json_schema()
    assert schema['additionalProperties'] is False
    assert schema['properties']['action']['enum'] == ['select', 'create', 'unresolved']
    assert set(schema['required']) == {
        'action', 'source_is_person', 'item_id', 'name', 'reason', 'short_description', 'description',
    } | UNKNOWN_PERSON_FIELDS.keys()
    for key in UNKNOWN_PERSON_FIELDS:
        assert schema['properties'][key]['anyOf'] == [{'type': 'string'}, {'type': 'null'}]
    assert set(schema['properties']) == set(schema['required'])


@pytest.mark.parametrize('action, with_candidates, expected', [
    ('select', True, 'existing'), ('create', True, 'created'),
    ('unresolved', True, None), ('create', False, 'created'),
])
def test_documented_external_prompt_renders_new_context_and_typed_provider_schema(
        engine, monkeypatch, tmp_path, action, with_candidates, expected):
    from people_gator.engines import llm
    from people_gator.engines.entity_matching import EntityMatchingResult
    prompt = Path(__file__).parents[1] / 'resources' / 'prompts' / 'entity_matching.json'
    config = ConfigParser()
    config.read_dict({'ENGINE_1': {'METHOD': 'ENTITY_MATCHING', 'PROMPT_TEMPLATE_PATH': str(prompt),
                                  'API_URL': 'https://example.invalid', 'API_KEY': 'private', 'MODEL_NAME': 'mock'}})
    from people_gator.core.document_parser import engine_factory
    e = engine_factory(config['ENGINE_1'], str(tmp_path), 'cpu', engine.db_api_service)
    if with_candidates:
        engine.db_api_service.search_people.return_value = {'items': [candidate()]}
        engine.db_api_service.get_person_info.return_value = candidate(first_name='Karel', birth_date='1890')
    payload = decision(action, 0 if action == 'select' else None)
    create = Mock(return_value=responses_result(status='completed', output_text=json.dumps(payload)))
    monkeypatch.setattr(llm, 'OpenAI', Mock(return_value=NS(responses=NS(create=create))))
    doc = document()
    cluster, = doc.text_entity_clusters
    cluster.identity.birth_date = '1890-01'
    doc.text_entities[0].page_identity.identity.birth_date = '1890-01-09'
    doc.text_entities[1].page_identity = None
    e.process_document(doc)
    request = create.call_args.kwargs
    schema = request['text']['format']['schema']
    expected_schema = EntityMatchingResult.model_json_schema()
    for key in ('type', 'properties', 'required', 'additionalProperties'):
        assert schema[key] == expected_schema[key]
    rendered = request['input'][1]['content'][0]['text']
    evidence = json.loads(rendered.split('SOURCE EVIDENCE: ', 1)[1].split('CANDIDATES: ', 1)[0])
    assert set(evidence) == {'aliases', 'short_description', 'description', 'descriptions', 'captions', 'sources'}
    assert [record['context'] for record in evidence['sources']] == [
        'Karel Čapek, Czech writer.', 'K. Čapek, Czech writer.']
    for record in evidence['sources']:
        assert set(record) == {'name', 'context', 'proposed_name', 'description', 'cluster'} | UNKNOWN_PERSON_FIELDS.keys()
    first, second = evidence['sources']
    assert first['birth_date'] == '1890-01-09' and first['cluster']['birth_date'] == '1890-01'
    assert second['birth_date'] is None and second['cluster']['birth_date'] == '1890-01'
    assert first['cluster']['description'] == second['cluster']['description'] == 'Czech writer'
    assert all(record['cluster']['provisional'] for record in (first, second))
    assert all(part['type'] == 'input_text' for message in request['input'] for part in message['content'])
    if with_candidates:
        candidate_data = json.loads(rendered.split('CANDIDATES: ', 1)[1])
        assert candidate_data[0]['item_id'] == 0
        assert 'entity_id' not in candidate_data[0]
        assert candidate_data[0]['description'] == 'Czech writer'
        assert candidate_data[0]['aliases'] == ['K. Čapek']
        assert candidate_data[0]['first_name'] == 'Karel' and candidate_data[0]['birth_date'] == '1890'
    else:
        assert 'CANDIDATES: []' in rendered
    system = request['input'][0]['content'][0]['text']
    assert 'return unresolved' in system and 'genuinely different person' in system
    assert all(field not in system for field in ('entity_id', 'page provenance', 'source spans'))
    assert 'equal descriptions do not prove identity' in system
    assert 'different descriptions do not prove distinct people' in system
    assert 'equivalent duplicate records' in system
    assert '1875 may become 1875-03' in system and 'keep 1875-03 against 1875-06-15' in system
    assert 'null for all five structured fields' in system and 'For create, use source evidence only' in system
    result = doc.text_entity_clusters[0].identity
    assert (result.peoplegator_id if result else None) == expected


@pytest.mark.parametrize('fmt', ['alto', 'page'])
def test_mixed_linking_preserves_ocr_and_face_xml_contract(engine, fmt, tmp_path):
    from lxml import etree
    doc = document(fmt, linked=identity())
    shared = doc.text_entity_clusters[0].identity
    shared.other_ids['nlcr_authority_id'] = 'jk01021023'
    engine.db_api_service.create_person.return_value = candidate(
        'created', description=shared.description, short_description=shared.short_description,
        wikidata_id='Q155855', nlcr_authority_id='jk01021023')
    f = face(doc.page_layouts[0], shared)
    another_face = face(doc.page_layouts[0], shared, suffix='2')
    f.face_metadata.creation_date_time = '2026-01-01T00:00:00+00:00'
    f.face_metadata.page_identity.creation_date_time = '2026-01-01T00:00:00+00:00'
    original_metadata = deepcopy(f.face_metadata.to_dict())
    original_ocr = [[ln.transcription for r in p.regions for ln in r.lines] for p in doc.page_layouts]
    original_spans = [tuple(m.spans) for m in doc.text_entities]
    source_strings = None
    if fmt == 'alto':
        # Normal ALTO processing enriches the original namespaced source tree.
        source_dir = tmp_path / 'alto-source'
        source_dir.mkdir()
        fixture = Path(__file__).parent / 'resources' / 'text_chunking' / 'input.alto.xml'
        for page in doc.page_layouts:
            source_tree = etree.parse(str(fixture))
            line = page.text_entities[0].spans[0][0]
            source_tree.xpath('//*[local-name()="TextLine" and @ID="' + line.id + '"]/*[local-name()="String"]')[0].set('CONTENT', line.transcription)
            source_tree.write(str(source_dir / (page.id + '.xml')), encoding='utf-8')
        doc.alto_xmls_dir = str(source_dir)
        source_strings = etree.parse(str(source_dir / 'p0.xml')).xpath('//*[local-name()="String"]/@CONTENT')
    engine.process_document(doc)
    wrapper = f.face_metadata.page_identity
    assert another_face.face_metadata.page_identity is doc.page_layouts[0].text_entities[0].page_identity is wrapper
    out = tmp_path / 'mixed-output'
    out.mkdir()
    if fmt == 'alto':
        doc.to_altoxml(str(out))
    else:
        doc.to_pagexml(str(out))
    tree = etree.parse(str(out / 'p0.xml'))
    if fmt == 'alto':
        assert tree.xpath('//*[local-name()="String"]/@CONTENT') == source_strings
        assert tree.xpath('//*[local-name()="nameIdentifier" and @type="peoplegator"]/text()') == ['uuid:created']
        assert tree.xpath('//*[local-name()="nameIdentifier" and @type="wikidata"]/text()') == ['Q155855']
        assert tree.xpath('//*[local-name()="nameIdentifier" and @type="nacr"]/text()') == ['jk01021023']
        face_links = tree.xpath('//*[local-name()="relatedItem" and @otherType="info"]/@IDREF')
        assert face_links == [wrapper.mods_id, wrapper.mods_id]
    else:
        region = tree.xpath('//*[local-name()="ImageRegion" and @id="face_1"]')[0]
        payload = json.loads(region.attrib['custom'])['metadata']['page_identity']
        assert payload['identity']['peoplegator_id'] == 'created'
        assert payload['identity']['other_ids'] == {'wikidata_id': 'Q155855', 'nlcr_authority_id': 'jk01021023'}
        assert payload['tag_id'] == original_metadata['page_identity']['tag_id']
    assert [[ln.transcription for r in p.regions for ln in r.lines] for p in doc.page_layouts] == original_ocr
    assert [tuple(m.spans) for m in doc.text_entities] == original_spans
    expected = deepcopy(original_metadata)
    expected['page_identity']['identity']['peoplegator_id'] = 'created'
    assert f.face_metadata.to_dict() == expected
    assert len(doc.text_entity_clusters) == 1


@pytest.mark.parametrize('description', [
    'Czech writer', 'Unrelated short database description',
    'Czech writer.\nWorks include R.U.R.; česky: spisovatel.', '', None,
])
@pytest.mark.parametrize('action', ['select', 'create', 'unresolved'])
def test_llm_decision_controls_linking_without_description_comparisons(engine, description, action):
    doc = document()
    c = candidate(description=description)
    engine.db_api_service.search_people.return_value = {'items': [c]}
    engine.db_api_service.get_person_info.return_value = c
    # No quoted evidence is part of the revised response contract. The LLM owns
    # the semantic assessment even when descriptions match, differ or are absent.
    engine.llm_prompter.return_value = decision(action, 0 if action == 'select' else None)
    assert engine.process_document(doc) is doc
    result = doc.text_entity_clusters[0].identity
    expected = {'select': 'existing', 'create': 'created', 'unresolved': None}[action]
    assert (result.peoplegator_id if result else None) == expected
    data = engine.llm_prompter.call_args.kwargs['data']
    assert data['entities'][0]['description'] == description
    assert data['entities'][0]['aliases'] == ['K. Čapek']
    assert data['context']['description'] == 'Czech writer'
    assert data['context']['sources'][0]['context'] == doc.text_entities[0].context
    if action == 'create':
        engine.db_api_service.create_person.assert_called_once()
    else:
        engine.db_api_service.create_person.assert_not_called()


def test_equivalent_duplicate_app_records_can_be_selected_without_merging(engine):
    doc = document()
    candidates = [candidate('duplicate-a'), candidate('duplicate-b')]
    engine.db_api_service.search_people.return_value = {'items': candidates}
    engine.db_api_service.get_person_info.side_effect = lambda i: next(c for c in candidates if c['entity_id'] == i)
    for record in candidates:
        record.update(short_description='Český spisovatel.', description='Karel Čapek byl český spisovatel.')
    engine.llm_prompter.return_value = decision('select', 1)
    engine.process_document(doc)
    cluster = doc.text_entity_clusters[0]
    assert cluster.identity.peoplegator_id == 'duplicate-b'
    assert all(m.page_identity.identity.peoplegator_id == 'duplicate-b' for m in cluster.text_entities)
    assert len(engine.llm_prompter.call_args.kwargs['data']['entities']) == 2
    assert all(name in {'search_people', 'get_person_info'} for name, _, _ in engine.db_api_service.mock_calls)



def test_selection_without_search_hits_fails_without_creation(engine):
    doc = document()
    engine.llm_prompter.return_value = decision('select', 0)
    assert engine.process_document(doc) is doc
    assert doc.text_entity_clusters[0].identity.peoplegator_id is None
    engine.db_api_service.create_person.assert_not_called()


@pytest.mark.parametrize('stored_name, source_name, consolidated_name, stored_date, source_date, consolidated_date', [
    (None, 'Karel', 'Karel', '1890', '1890-01', '1890-01'),
    ('Karel', 'Josef', 'Karel', '1890-01', '1890-02-09', '1890-01'),
    ('Karel', None, 'Karel', '1890-01-09', '1890', '1890-01-09'),
    ('Karel', 'Karel', 'Karel', '1890-01', '1890-01-09', '1890-01-09'),
    ('Karel', None, None, '1890', None, None),
])
def test_select_face_passes_existing_evidence_and_updates_only_changed_fields(
        engine, stored_name, source_name, consolidated_name, stored_date, source_date, consolidated_date):
    person = identity()
    person.first_name, person.birth_date = source_name, source_date
    person.other_ids = {'viaf': '123', 'wikidata_id': 'old'}
    doc = face_only(person)
    wrapper = doc.faces[0].face_metadata.page_identity
    stored = candidate(first_name=stored_name, birth_date=stored_date, description='')
    consolidated = {'first_name': consolidated_name, 'birth_date': consolidated_date}
    changes = {key: value for key, value in consolidated.items() if value is not None and value != stored[key]}
    updated = stored | changes | {'wikidata_id': 'Q42', 'middle_names': 'Josef', 'death_date': '1938'}
    engine.db_api_service.search_people.return_value = {'items': [stored]}
    engine.db_api_service.get_person_info.return_value = stored
    engine.db_api_service.update_person.return_value = updated
    engine.llm_prompter.return_value = decision('select', 0, short_description='', description='', **consolidated)

    engine.process_document(doc)

    evidence = engine.llm_prompter.call_args.kwargs['data']
    assert evidence['context']['sources'] == []
    assert (evidence['context']['first_name'], evidence['context']['birth_date']) == (source_name, source_date)
    assert (evidence['entities'][0]['first_name'], evidence['entities'][0]['birth_date']) == (stored_name, stored_date)
    engine.db_api_service.get_person_info.assert_called_once_with('existing')
    if changes:
        engine.db_api_service.update_person.assert_called_once_with('existing', **changes)
    else:
        engine.db_api_service.update_person.assert_not_called()
    confirmed = updated if changes else stored
    assert doc.faces[0].face_metadata.page_identity is wrapper and wrapper.identity is person
    assert person.peoplegator_id == 'existing'
    assert (person.first_name, person.birth_date, person.middle_names, person.death_date) == (
        confirmed['first_name'], confirmed['birth_date'], confirmed['middle_names'], confirmed['death_date'])
    assert person.other_ids == ({'viaf': '123', 'wikidata_id': 'Q42'} if changes else {'viaf': '123'})


def test_unresolved_matching_rejects_non_null_structured_values(engine, caplog):
    doc = document()
    original = doc.text_entity_clusters[0].identity
    engine.llm_prompter.return_value = decision('unresolved', birth_date='1890')

    engine.process_document(doc)

    assert doc.text_entity_clusters[0].identity is original and original.peoplegator_id is None
    engine.db_api_service.update_person.assert_not_called()
    engine.db_api_service.create_person.assert_not_called()
    assert 'invalid/unusable LLM decision schema' in caplog.text


@pytest.mark.parametrize('lookup_fails', [False, True])
def test_face_only_replays_completed_create_on_original_identity(engine, monkeypatch, caplog, lookup_fails):
    person = identity()
    person.birth_date = '1890'
    doc = face_only(person)
    wrapper = doc.faces[0].face_metadata.page_identity
    created = candidate('created')
    confirmed = candidate('created', 'Confirmed name', description='Confirmed details',
                          short_description='Confirmed summary', first_name='Karel', middle_names='Josef',
                          surname='Čapek', birth_date='1890-01-09', death_date='1938-12',
                          wikidata_id='Q42', nlcr_authority_id='jk01021023')
    engine.db_api_service.create_person.return_value = created
    if lookup_fails:
        engine.db_api_service.get_person_info.side_effect = ConnectionError('private response')
    else:
        engine.db_api_service.get_person_info.return_value = confirmed

    with monkeypatch.context() as patch:
        patch.setattr(engine, '_apply', Mock(side_effect=RuntimeError('interrupted local application')))
        with pytest.raises(RuntimeError, match='interrupted local application'):
            engine.process_document(doc)

    receipt, = doc.entity_linking_journal
    assert receipt['state'] == 'created' and receipt['entity_id'] == 'created'
    assert person.peoplegator_id is None
    engine.process_document(doc)

    assert doc.faces[0].face_metadata.page_identity is wrapper and wrapper.identity is person
    assert person.peoplegator_id == 'created'
    if lookup_fails:
        assert person.name == 'Karel Čapek' and person.birth_date == '1890'
        assert person.death_date is None and person.other_ids == {'wikidata_id': 'Q155855'}
        assert any('Completed create replay could not refresh' in entry.message and entry.levelno >= logging.WARNING
                   for entry in caplog.records)
        assert 'private response' not in caplog.text
    else:
        from people_gator.core.db import AppPersonResponse

        expected = AppPersonResponse.model_validate(confirmed)
        assert person.to_dict() == expected.to_identity(expected.authority_ids()).to_dict()
    engine.db_api_service.create_person.assert_called_once()
    engine.db_api_service.get_person_info.assert_called_once_with('created')
    engine.llm_prompter.assert_called_once()
