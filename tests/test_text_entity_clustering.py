"""Document-wide fuzzy candidates, typed partitions and protected provenance."""

from configparser import ConfigParser
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from processing_fixtures import mention_fields, responses_result


@pytest.fixture(autouse=True)
def processing_only(runtime_mode):
    if runtime_mode == 'client':
        pytest.skip('Text clustering requires processing extras')


@pytest.fixture
def engine(tmp_path):
    from people_gator.core.document_parser import engine_factory

    def create(**options):
        prompt = tmp_path / 'clustering.json'
        prompt.write_text(json.dumps({'user': '{{ entities }}'}), encoding='utf-8')
        config = ConfigParser()
        config.read_dict({'ENGINE_1': {'METHOD': 'TEXT_ENTITY_CLUSTERING',
            'PROMPT_TEMPLATE_PATH': str(prompt), 'API_URL': 'https://example.invalid',
            'API_KEY': 'private-key', 'MODEL_NAME': 'mock', **options}})
        return engine_factory(config['ENGINE_1'], str(tmp_path), 'cpu')
    return create


def mention(name='Karel Čapek', proposed=None, description='spisovatel', **options):
    from people_gator.core.layout import PeopleGatorIdentity, PeopleGatorPageIdentity, PeopleGatorTextEntityMention
    if 'page_identity' not in options:
        options['page_identity'] = PeopleGatorPageIdentity(
            'tag', 'mods', PeopleGatorIdentity(proposed, None, description=description))
    return PeopleGatorTextEntityMention(name, f'context: {name}', **options)


def document(*pages):
    from people_gator.core.layout import PeopleGatorDocument
    return PeopleGatorDocument(page_layouts=[NS(id='repeated', text_entities=list(ms), regions=[]) for ms in pages])


UNKNOWN_PERSON_FIELDS = dict(first_name=None, middle_names=None, surname=None, birth_date=None, death_date=None)


def cluster(indices, name='Karel Čapek', **options):
    return {'name': name, 'short_description': 'spisovatel', 'long_description': None,
            'entity_indices': indices, **(UNKNOWN_PERSON_FIELDS | options)}


def membership(doc):
    return [c.text_entities for c in doc.text_entity_clusters]


def assert_partition(doc):
    expected = [id(m) for p in doc.page_layouts for m in p.text_entities]
    actual = [id(m) for c in doc.text_entity_clusters for m in c.text_entities]
    assert sorted(actual) == sorted(expected)
    assert len(actual) == len(set(actual))


@pytest.mark.parametrize('pages', [(), ([],), ([], [])])
def test_empty_documents(engine, pages):
    doc = document(*pages)
    e = engine()
    e.llm_prompter = Mock()
    assert e.process_document(doc) is doc
    assert doc.text_entity_clusters == []
    e.llm_prompter.assert_not_called()


def test_singleton_creates_consolidated_identity_without_llm(engine):
    m = mention('K. Čapek', 'Karel Čapek')
    doc, e = document([m]), engine()
    e.llm_prompter = Mock()
    e.process_document(doc)
    result = doc.text_entity_clusters[0]
    assert result.text_entities == [m]
    assert not {'name', 'description', 'short_description'} & vars(result).keys()
    consolidated = result.identity
    assert consolidated is not m.page_identity.identity
    assert (consolidated.name, consolidated.description) == ('Karel Čapek', 'spisovatel')
    assert consolidated.peoplegator_id is consolidated.short_description is None
    e.llm_prompter.assert_not_called()


def test_singleton_retains_original_person_fields(engine):
    member = mention('K. Čapek', 'Karel Čapek', description='Novelist and playwright')
    wrapper = member.page_identity
    original = wrapper.identity
    original.short_description = 'Writer'
    original.other_ids = {'wikidata_id': 'Q155855'}
    original.first_name = 'Karel'
    original.middle_names = 'Antonín'
    original.surname = 'Čapek'
    original.birth_date = '1890-01-09'
    original.death_date = '1938'
    before = original.to_dict()
    doc, e = document([member]), engine()
    e.llm_prompter = Mock()

    e.process_document(doc)

    cluster, = doc.text_entity_clusters
    assert cluster.text_entities == [member]
    assert cluster.identity is not original and cluster.identity.to_dict() == before
    assert member.page_identity is wrapper and wrapper.identity is original
    assert original.to_dict() == before
    e.llm_prompter.assert_not_called()


@pytest.mark.parametrize('options', [
    {'CLUSTER_THRESHOLD': x} for x in ['-1', '101', 'nan', 'inf', '-inf', 'no']
] + [{'NAME_WEIGHT': x} for x in ['-1', 'nan', 'inf', '-inf', 'bad']]
  + [{'MENTION_WEIGHT': x} for x in ['-1', 'nan', 'inf', '-inf', 'bad']]
  + [{'NAME_WEIGHT': '0', 'MENTION_WEIGHT': '0'},
     {'NAME_WEIGHT': '1e308', 'MENTION_WEIGHT': '1e308'},
     {'SIMILARITY_AGGREGATION': 'median'}, {'SIMILARITY_AGGREGATION': 'MAX'}])
def test_invalid_options(engine, options):
    with pytest.raises(ValueError):
        engine(**options)


def test_defaults_and_lowercase_options(engine):
    e = engine()
    assert (e.threshold, e.name_weight, e.mention_weight, e.aggregation) == (92, .7, .3, 'max')
    e = engine(cluster_threshold='100', name_weight='1', mention_weight='0', similarity_aggregation='min')
    assert (e.threshold, e.name_weight, e.mention_weight, e.aggregation) == (100, 1, 0, 'min')


@pytest.mark.parametrize('aggregation', ['max', 'mean', 'min'])
def test_supported_numeric_config_values(engine, aggregation):
    e = engine(CLUSTER_THRESHOLD=' 0.0 ', NAME_WEIGHT='0', MENTION_WEIGHT='1e308',
               SIMILARITY_AGGREGATION=aggregation)
    assert (e.threshold, e.name_weight, e.mention_weight, e.aggregation) == (0, 0, 1e308, aggregation)


@pytest.mark.parametrize('name', ['Čapek Karel', 'Čapek', 'K. Čapek', 'Ｋａｒｅｌ  Čapek', 'Karel\n  Čapek'])
def test_obvious_variants_are_candidates(engine, name):
    e = engine()
    first, second = mention(), mention(name)
    assert e.similarity(first, second) >= 92
    assert e._candidate_groups([first, second]) == [[first, second]]


def test_weighted_alias_scores_aggregation_and_close_nonmatches(engine):
    a, b = mention('Ada', 'Ada Lovelace'), mention('Ada', 'Grace Hopper')
    assert engine().similarity(a, b) < 92
    assert engine(NAME_WEIGHT='0', MENTION_WEIGHT='1').similarity(a, b) == 100
    canonical = mention('unrelated', 'Ada Lovelace')
    assert engine().similarity(a, canonical) == 100
    assert engine(SIMILARITY_AGGREGATION='mean').similarity(a, canonical) < 100
    assert engine(SIMILARITY_AGGREGATION='min').similarity(a, canonical) < 92
    assert engine().similarity(mention('Karel Čapek'), mention('Josef Čapek')) < 92
    assert engine(CLUSTER_THRESHOLD='90').similarity(mention(), mention('Kare1 Čapek')) >= 90
    assert len(engine(CLUSTER_THRESHOLD='90')._candidate_groups([mention(), mention('Kare1 Čapek')])) == 1
    exact = engine(CLUSTER_THRESHOLD='100')
    assert len(exact._candidate_groups([mention(), mention('Kare1 Čapek')])) == 2
    assert engine(NAME_WEIGHT='1e308', MENTION_WEIGHT='0').similarity(a, canonical) == 100


def test_reference_weight_formula_and_threshold_connectivity(engine):
    from rapidfuzz.fuzz import partial_token_sort_ratio
    from people_gator.engines.text_entity_clustering import _normalized_name
    a, b = mention('K. Čapek', 'Karel Čapek'), mention('Kare1 Čapek', 'Čapek Karel')
    for aggregation in ['max', 'mean', 'min']:
        e = engine(SIMILARITY_AGGREGATION=aggregation)
        left, right = [a.page_identity.identity.name, a.name], [b.page_identity.identity.name, b.name]
        weights = [.7, .3]
        scores = [partial_token_sort_ratio(_normalized_name(x), _normalized_name(y)) *
                  (weights[i] + weights[j]) / 1.4
                  for i, x in enumerate(left) for j, y in enumerate(right)]
        expected = {'max': max(scores), 'min': min(scores), 'mean': sum(scores) / len(scores)}
        assert e.similarity(a, b) == pytest.approx(expected[aggregation])
    e = engine()
    third = mention('Zeus')
    e.similarity = Mock(side_effect=[92, 0, 92])
    assert e._candidate_groups([a, b, third]) == [[a, b, third]]


def test_cross_page_partition_evidence_and_reruns(engine):
    from people_gator.engines.text_entity_clustering import TextEntityClusteringResult
    a, b, c = mention('K. Čapek', 'Karel Čapek'), mention(), mention('Zeus')
    doc, e = document([a], [], [b, c]), engine()
    e.llm_prompter = Mock(return_value=TextEntityClusteringResult.model_validate(
        {'clusters': [cluster([2, 1], long_description='spisovatel a dramatik')]}))
    wrappers = [m.page_identity for m in (a, b, c)]
    original_identities = [wrapper.identity for wrapper in wrappers]
    assert e.process_document(doc) is doc
    assert membership(doc) == [[a, b], [c]]
    result = doc.text_entity_clusters[0]
    assert result.identity.peoplegator_id is None and result.identity.short_description == 'spisovatel'
    assert result.identity.description == 'spisovatel a dramatik'
    evidence = json.loads(e.llm_prompter.call_args.args[0]['entities'])
    assert evidence == [
        dict(index=1, name='Karel Čapek', aliases=['K. Čapek'], description=a.page_identity.identity.description, context=a.context,
             **UNKNOWN_PERSON_FIELDS),
        dict(index=2, name='Karel Čapek', aliases=[], description=b.page_identity.identity.description, context=b.context,
             **UNKNOWN_PERSON_FIELDS),
    ]
    assert e.llm_prompter.call_args.kwargs['response_model'] is TextEntityClusteringResult
    previous = doc.text_entity_clusters[:]
    e.process_document(doc)
    assert doc.text_entity_clusters == previous
    assert e.llm_prompter.call_count == 1
    for member, wrapper, identity in zip((a, b, c), wrappers, original_identities, strict=True):
        assert member.page_identity is wrapper and wrapper.identity is identity
    assert all(result.identity is not identity for identity in original_identities)
    assert_partition(doc)
    new = mention('Karel')
    doc.page_layouts[0].text_entities.append(new)
    e.process_document(doc)
    assert membership(doc) == [[a, b], [new], [c]]
    assert doc.text_entity_clusters[0] is result
    assert_partition(doc)


@pytest.mark.parametrize('first_birth, second_birth, result_birth', [
    (None, None, '1875'),            # Extracted from the member description.
    ('1875', None, '1875'),          # Preserve known evidence.
    ('1875', '1875-03', '1875-03'),  # Prefer compatible month precision.
    ('1875-03', '1875-03-12', '1875-03-12'),
    ('1890', '1875', '1875'),        # Conflict resolved using the description.
    ('1875-03', '1875-05', None),    # Unresolved conflict in the month.
])
def test_structured_evidence_flows_through_partition(engine, first_birth, second_birth, result_birth):
    author = mention(description='Author born in 1875.')
    alias = mention('K. Čapek', 'Karel Čapek', description='Author')
    sailor = mention(description='Sailor')
    sailor.context = 'The sailor Karel Čapek died in 1960.'
    author_identity = author.page_identity.identity
    author_identity.first_name = 'Karel'
    author_identity.birth_date = first_birth
    alias_identity = alias.page_identity.identity
    alias_identity.surname = 'Čapek'
    alias_identity.birth_date = second_birth
    alias_identity.death_date = '1938'
    before = [mention_fields(m) for m in (author, sailor, alias)]
    doc, e = document([author, sailor], [alias]), engine()
    e.llm_prompter = Mock(return_value={'clusters': [
        cluster([2], first_name='Karel', surname='Čapek', death_date='1960',
                short_description='Sailor', long_description='Sailor'),
        cluster([3, 1], first_name='Karel', surname='Čapek', birth_date=result_birth, death_date='1938'),
    ]})

    e.process_document(doc)

    assert membership(doc) == [[author, alias], [sailor]]
    writer, seafarer = (c.identity for c in doc.text_entity_clusters)
    assert (writer.first_name, writer.middle_names, writer.surname, writer.birth_date, writer.death_date) == (
        'Karel', None, 'Čapek', result_birth, '1938')
    assert (seafarer.first_name, seafarer.middle_names, seafarer.surname,
            seafarer.birth_date, seafarer.death_date) == ('Karel', None, 'Čapek', None, '1960')
    e.llm_prompter.assert_called_once()
    records = json.loads(e.llm_prompter.call_args.args[0]['entities'])
    assert [r['description'] for r in records] == ['Author born in 1875.', 'Sailor', 'Author']
    assert [r['birth_date'] for r in records] == [first_birth, None, second_birth]
    assert records[1]['context'] == sailor.context
    assert [mention_fields(m) for m in (author, sailor, alias)] == before
    assert author.page_identity.identity is author_identity
    assert alias.page_identity.identity is alias_identity
    assert_partition(doc)


@pytest.mark.parametrize('payload', [
    {}, [], 'bad', {'clusters': None}, {'clusters': []},
    {'clusters': [cluster([]), cluster([1, 2])]},
    {'clusters': [cluster([1])]}, {'clusters': [cluster([1, 1])]},
    {'clusters': [cluster([0, 1])]}, {'clusters': [cluster([1, 3])]},
    {'clusters': [cluster([1, '2'])]}, {'clusters': [cluster([1, 2.0])]},
    {'clusters': [cluster([True, 2])]}, {'clusters': [cluster([1, 2]), cluster([2])]},
    {'clusters': [cluster([1, 2], name='invented person')]},
    {'clusters': [cluster([1, 2], name=' ')]},
    {'clusters': [cluster([1, 2], short_description=' ')]},
    {'clusters': [cluster([1, 2], long_description='bad\x00text')]},
    {'clusters': [cluster([1, 2], aliases=['invented'])]},
    {'clusters': [{key: value for key, value in cluster([1, 2]).items() if key != 'birth_date'}]},
    {'clusters': [cluster([1, 2], birth_date=1890)]},
    {'clusters': [cluster([1, 2])], 'extra': 'field'},
])
def test_invalid_partitions_fallback_atomically_to_singletons(engine, payload, caplog):
    a, b = mention(), mention()
    original = a.page_identity.identity
    original.first_name = 'Karel'
    original.middle_names = 'Antonín'
    original.surname = 'Čapek'
    original.birth_date = '1890-01'
    original.death_date = '1938'
    before = original.to_dict()
    doc, e = document([a], [b]), engine()
    e.llm_prompter = Mock(return_value=payload)
    e.process_document(doc)
    assert membership(doc) == [[a], [b]]
    assert all(c.identity.peoplegator_id is None and c.identity.description == 'spisovatel' for c in doc.text_entity_clusters)
    assert doc.text_entity_clusters[0].identity.to_dict() == (before | {'name': a.name})
    assert doc.text_entity_clusters[1].identity.to_dict() == (b.page_identity.identity.to_dict() | {'name': b.name})
    assert a.page_identity.identity is original and original.to_dict() == before
    e.llm_prompter.assert_called_once()
    assert 'singletons' in caplog.text
    assert 'Karel' not in caplog.text
    assert_partition(doc)


def test_name_must_be_supported_by_its_own_members(engine):
    a, b = mention(), mention('K. Čapek')
    doc, e = document([a, b]), engine()
    e.llm_prompter = Mock(return_value={'clusters': [cluster([1], name=b.name), cluster([2], name=a.name)]})
    e.process_document(doc)
    assert [c.identity.name for c in doc.text_entity_clusters] == [a.name, b.name]


@pytest.mark.parametrize('failure', [None, RuntimeError('private OCR'), OSError('private key')])
def test_transport_failure_no_partial_commit(engine, failure, caplog):
    from people_gator.core.layout import PeopleGatorIdentity, PeopleGatorTextEntityCluster
    original = mention('Manual')
    a, b, c, d = mention(), mention(), mention('Ada Lovelace'), mention('Ada Lovelace')
    doc, e = document([original, a, b], [c, d]), engine()
    protected = PeopleGatorTextEntityCluster([original], PeopleGatorIdentity('Manual', None))
    doc.text_entity_clusters = [protected]
    original_list = doc.text_entity_clusters
    before = [mention_fields(m) for m in [original, a, b, c, d]]
    e.llm_prompter = Mock(side_effect=[{'clusters': [cluster([1, 2])]}, failure])
    with pytest.raises(RuntimeError, match='Text clustering failed'):
        e.process_document(doc)
    assert e.llm_prompter.call_count == 2
    assert doc.text_entity_clusters is original_list
    assert doc.text_entity_clusters == [protected]
    assert [mention_fields(m) for m in [original, a, b, c, d]] == before
    assert 'private' not in caplog.text


def test_linked_manual_and_existing_cluster_protection(engine):
    from people_gator.core.layout import PeopleGatorIdentity, PeopleGatorPageIdentity, PeopleGatorTextEntityCluster
    a, b, c, d = [mention() for _ in range(4)]
    ids = [PeopleGatorIdentity('manual', value, first_name='Manual', birth_date='1900') for value in ['id-one', 'id-two', None]]
    for m, identity in zip([a, b, c], ids):
        m.page_identity = PeopleGatorPageIdentity('tag', 'mods', identity)
    doc, e = document([a, b], [c, d]), engine()
    old = PeopleGatorTextEntityCluster([d], PeopleGatorIdentity('manual cluster', None, description='protected'))
    doc.text_entity_clusters = [old]
    before = [m.page_identity for m in [a, b, c, d]]
    protected_fields = [identity.to_dict() for identity in (*ids[:2], old.identity)]
    old_identity = old.identity
    e.llm_prompter = Mock()
    e.process_document(doc)
    assert membership(doc) == [[a], [b], [c], [d]]
    assert doc.text_entity_clusters[0].identity is ids[0]
    assert doc.text_entity_clusters[1].identity is ids[1]
    assert doc.text_entity_clusters[2].identity is not ids[2]
    assert doc.text_entity_clusters[2].identity.name == ids[2].name
    assert doc.text_entity_clusters[2].identity.peoplegator_id is None
    assert doc.text_entity_clusters[-1] is old and old.identity is old_identity
    assert [identity.to_dict() for identity in (*ids[:2], old.identity)] == protected_fields
    assert [m.page_identity for m in [a, b, c, d]] == before
    e.process_document(doc)
    e.llm_prompter.assert_not_called()
    assert_partition(doc)


def test_repeated_cluster_reference_is_rejected_without_replacing_prior_groups(engine):
    from people_gator.core.layout import PeopleGatorTextEntityCluster
    m = mention()
    doc = document([m])
    existing = PeopleGatorTextEntityCluster([m])
    original = doc.text_entity_clusters = [existing, existing]
    e = engine()
    e.llm_prompter = Mock()
    with pytest.raises(ValueError, match='duplicate membership'):
        e.process_document(doc)
    assert doc.text_entity_clusters is original
    e.llm_prompter.assert_not_called()


@pytest.mark.parametrize('case', ['duplicate', 'foreign', 'empty', 'overlap', 'conflict', 'cluster-conflict', 'repeated-input'])
def test_ambiguous_existing_clusters_rejected_without_mutation(engine, case):
    from people_gator.core.layout import PeopleGatorIdentity, PeopleGatorPageIdentity, PeopleGatorTextEntityCluster
    a, b = mention(), mention()
    doc, e = document([a, b]), engine()
    members = {'duplicate': [a, a], 'foreign': [mention()], 'empty': []}.get(case, [a, b])
    old = PeopleGatorTextEntityCluster(members)
    doc.text_entity_clusters = [old]
    if case == 'overlap':
        doc.text_entity_clusters.append(PeopleGatorTextEntityCluster([a]))
    if case in ['conflict', 'cluster-conflict']:
        a.page_identity = PeopleGatorPageIdentity('t', 'm', PeopleGatorIdentity('manual', 'one'))
        if case == 'conflict':
            b.page_identity = PeopleGatorPageIdentity('t', 'm', PeopleGatorIdentity('manual', 'two'))
        else:
            old.identity = PeopleGatorIdentity('manual', 'two')
    if case == 'repeated-input':
        doc.page_layouts[0].text_entities.append(a)
    previous = doc.text_entity_clusters
    e.llm_prompter = Mock()
    with pytest.raises(ValueError):
        e.process_document(doc)
    assert doc.text_entity_clusters is previous
    e.llm_prompter.assert_not_called()


def test_multiline_unicode_provenance_ocr_faces_images_preserved(engine):
    from pero_ocr.core.layout import TextLine

    a, b = mention('😀 Karel\nČapek', 'Karel Čapek'), mention('Kare1 Čapek', 'Karel Čapek')
    a.spans = [(TextLine(id='l', transcription='😀 Karel'), 2, 7),
               (TextLine(id='l', transcription='Čapek'), 0, 5)]
    line = TextLine(id='l', transcription=b.name)
    b.spans = [(line, 0, 11)]
    doc, e = document([a], [b]), engine()
    face, image = object(), object()
    doc.page_layouts[0].regions.append(face)
    doc.page_images['p'] = image
    before = [mention_fields(m) for m in [a, b]]
    e.llm_prompter = Mock(return_value={'clusters': [cluster([1, 2])]})
    e.process_document(doc)
    assert membership(doc) == [[a, b]]
    assert [mention_fields(m) for m in [a, b]] == before
    assert doc.page_layouts[0].regions == [face]
    assert doc.page_images['p'] is image
    assert all(span[0] is original_span[0]
               for span, original_span in zip(a.spans, before[0][2], strict=True))
    assert b.spans[0][0] is line
    assert line.transcription == 'Kare1 Čapek'


def test_typed_schema_external_template_and_warnings(engine, caplog):
    from people_gator.engines.text_entity_clustering import TextEntityClusteringResult
    e = engine()
    e.llm_prompter.prompt_template_user = __import__('jinja2').Template('{{ typo }}')
    e.llm_prompter._template_variables = {'typo'}
    request = e.llm_prompter._prepare_request_args({'entities': 'private OCR'}, response_model=TextEntityClusteringResult)
    schema = request['text']['format']['schema']
    assert schema == TextEntityClusteringResult.model_json_schema()
    assert schema['required'] == ['clusters']
    model = schema['$defs']['TextEntityClusterResult']
    assert set(model['required']) == {'name', 'short_description', 'long_description', 'entity_indices',
                                      *UNKNOWN_PERSON_FIELDS}
    for field in UNKNOWN_PERSON_FIELDS:
        assert model['properties'][field]['anyOf'] == [{'type': 'string'}, {'type': 'null'}]
    assert model['properties']['entity_indices']['items']['type'] == 'integer'
    assert e.json_schema is None
    assert 'typo is missing' in caplog.text and 'entities is unused' in caplog.text
    assert 'private OCR' not in caplog.text


@pytest.mark.parametrize('format', ['alto', 'page'])
def test_detection_then_clustering_parser_xml(format, engine, tmp_path, monkeypatch):
    from people_gator.core.document_parser import DocumentParser
    from people_gator.core.layout import PeopleGatorDocument, PeopleGatorFaceRegionLayout
    from people_gator.engines.llm import LLMPrompter
    from people_gator.engines.text_entity_detection import TextEntityDetectionResult
    from people_gator.engines.text_entity_clustering import TextEntityClusteringResult
    fixtures = Path(__file__).parent / 'resources' / 'text_chunking'
    for i in range(2):
        (tmp_path / f'p{i}.xml').write_text((fixtures / f'input.{format}.xml').read_text())
    doc = PeopleGatorDocument(**{'alto_xmls_dir' if format == 'alto' else 'page_xmls_dir': str(tmp_path)})
    face = PeopleGatorFaceRegionLayout(id='face', polygon=[[0, 0], [1, 1], [1, 0]], category='face', face_metadata=None, source_region=None)
    doc.page_layouts[0].regions.append(face)
    original_pages = doc.page_layouts[:]
    original_regions = [r for p in doc.page_layouts for r in p.regions]
    lines = [l for r in original_regions for l in r.lines]
    before = deepcopy([(l.id, l.transcription) for l in lines])
    config = ConfigParser()
    config.read_dict({
        'ENGINE_9': {'METHOD': 'TEXT_ENTITY_DETECTION', 'PROMPT_TEMPLATE_PATH': str(Path(__file__).parent / 'resources' / 'text_entity_detection' / 'prompt.json')},
        'ENGINE_1': {'METHOD': 'TEXT_ENTITY_CLUSTERING', 'PROMPT_TEMPLATE_PATH': engine().prompt_template_path}})
    seen = []
    def predict(self, data, response_model):
        seen.append(response_model)
        if response_model is TextEntityDetectionResult:
            return {'entities': [{'name': 'Karel Čapek', 'type': 'being', 'info': 'spisovatel',
                'first_name': None, 'middle_names': None, 'surname': None,
                'birth_date': None, 'death_date': None,
                'mentions': [{'name': 'Čapek', 'context': 'Čapek 😀'}]}]}
        return {'clusters': [cluster([1, 2])]}
    monkeypatch.setattr(LLMPrompter, '__call__', predict)
    parser = DocumentParser(config, 'cpu', str(tmp_path))
    # Every real engine receives the original instance in configured order.
    for e in parser.engines:
        e.process_document = Mock(wraps=e.process_document)
    assert parser.process_document(doc) is doc
    assert [e.config.name for e in parser.engines] == ['ENGINE_9', 'ENGINE_1']
    assert all(e.process_document.call_args.args[0] is doc for e in parser.engines)
    assert seen == [TextEntityDetectionResult, TextEntityDetectionResult, TextEntityClusteringResult]
    assert len(doc.text_entity_clusters) == 1
    assert_partition(doc)
    members = doc.text_entity_clusters[0].text_entities
    assert members == [p.text_entities[0] for p in doc.page_layouts]
    for member, page in zip(members, doc.page_layouts, strict=True):
        assert any(member.spans[0][0] is line for region in page.regions for line in region.lines)
    assert doc.page_layouts == original_pages
    assert [r for p in doc.page_layouts for r in p.regions] == original_regions
    assert [(l.id, l.transcription) for l in lines] == before
    assert doc.page_layouts[0].faces == [face]
    assert doc.page_images == {}


def test_real_responses_typed_retry_invalid_partition_and_service_failure(engine, monkeypatch):
    from people_gator.engines import llm
    e = engine()
    responses = Mock(side_effect=[responses_result(status='completed', output_text='bad JSON'), responses_result(status='completed', output_text=json.dumps({'clusters': [cluster([1, 2])]}))])
    monkeypatch.setattr(llm, 'OpenAI', Mock(return_value=NS(responses=NS(create=responses))))
    a, b = mention(), mention()
    doc = document([a, b])
    e.process_document(doc)
    assert responses.call_count == 2 and membership(doc) == [[a, b]]
    responses.side_effect = None
    responses.return_value = responses_result(status='completed', output_text=json.dumps({'clusters': [cluster([1, 1])]}))
    doc = document([a, b])
    e.process_document(doc)
    assert membership(doc) == [[a], [b]]
    responses.return_value = responses_result(status='completed', output_text='{"clusters": [null]}')
    doc = document([a, b])
    e.process_document(doc)
    assert membership(doc) == [[a], [b]]
    responses.return_value = responses_result(status='completed', output_text='bad JSON')
    doc = document([a, b])
    e.process_document(doc)
    assert membership(doc) == [[a], [b]]
    for failure in [OSError('private OCR'),
                    responses_result(status='incomplete', incomplete_details=NS(reason='max_output_tokens'))]:
        responses.side_effect = failure if isinstance(failure, Exception) else None
        responses.return_value = failure
        doc = document([a, b])
        original = doc.text_entity_clusters
        with pytest.raises(RuntimeError):
            e.process_document(doc)
        assert doc.text_entity_clusters is original


def test_prior_invalid_content_cannot_mask_later_transport_failure(engine, monkeypatch):
    from people_gator.engines import llm
    e = engine()
    responses = Mock(side_effect=[responses_result(status='completed', output_text='{"clusters": [null]}'),
                                  OSError('private transport'), OSError('private transport')])
    monkeypatch.setattr(llm, 'OpenAI', Mock(return_value=NS(responses=NS(create=responses))))
    doc = document([mention(), mention()])
    before = doc.text_entity_clusters
    with pytest.raises(RuntimeError):
        e.process_document(doc)
    assert doc.text_entity_clusters is before


def test_typed_result_is_revalidated_and_logs_only_counts(engine, caplog):
    from people_gator.engines.text_entity_clustering import TextEntityClusteringResult
    typed = TextEntityClusteringResult.model_validate({'clusters': [cluster([1, 2])]})
    typed.clusters[0].entity_indices = [True, 2]
    e = engine()
    e.llm_prompter = Mock(return_value=typed)
    doc = document([mention(), mention()])
    caplog.set_level('DEBUG')
    e.process_document(doc)
    assert len(doc.text_entity_clusters) == 2
    assert 'singletons' in caplog.text
    assert not any(value in caplog.text for value in ['Karel', 'Čapek', 'spisovatel', 'context:', 'private-key'])


def test_generated_schema_takes_precedence_over_optional_file(engine, tmp_path):
    from people_gator.engines.text_entity_clustering import TextEntityClusteringResult
    schema_path = tmp_path / 'schema.json'
    schema_path.write_text('{"type": "object", "properties": {"unrelated": {"type": "string"}}}')
    e = engine(JSON_SCHEMA_PATH=str(schema_path))
    request = e.llm_prompter._prepare_request_args({'entities': '[]'}, response_model=TextEntityClusteringResult)
    assert request['text']['format']['schema'] == TextEntityClusteringResult.model_json_schema()
    assert request['text']['format']['schema'] != e.json_schema


@pytest.mark.parametrize('key', ['cluster_threshold', 'name_weight', 'mention_weight'])
def test_boolean_numeric_strings_rejected_through_config_section(engine, key):
    with pytest.raises(ValueError):
        engine(**{key: 'True'})


@pytest.mark.parametrize('text', ['', json.dumps({'clusters': [cluster([1, 2], name='Ada Lovelace')]})])
def test_failed_response_on_later_group_preserves_original_cluster_list(engine, monkeypatch, caplog, text):
    from people_gator.core.layout import PeopleGatorIdentity, PeopleGatorTextEntityCluster
    from people_gator.engines import llm
    e = engine()
    manual = mention('Manual')
    mentions = [manual, mention(), mention(), mention('Ada Lovelace'), mention('Ada Lovelace')]
    doc = document(mentions[:3], mentions[3:])
    protected = PeopleGatorTextEntityCluster([manual], PeopleGatorIdentity('protected', None))
    doc.text_entity_clusters = [protected]
    original = doc.text_entity_clusters
    before = [mention_fields(m) for m in mentions]
    successful = responses_result(status='completed', output_text=json.dumps({'clusters': [cluster([1, 2])]}))
    failed = responses_result(status='failed', output_text=text)
    responses = Mock(side_effect=[successful, failed, failed, failed])
    monkeypatch.setattr(llm, 'OpenAI', Mock(return_value=NS(responses=NS(create=responses))))
    caplog.set_level('DEBUG')
    with pytest.raises(RuntimeError, match='Text clustering failed'):
        e.process_document(doc)
    assert responses.call_count == 4
    assert doc.text_entity_clusters is original
    assert doc.text_entity_clusters == [protected]
    assert [mention_fields(m) for m in mentions] == before
    assert 'singletons' not in caplog.text
    assert 'Text clustering completed' not in caplog.text
    assert not any(value in caplog.text for value in ['Ada', 'Karel', 'private-key'])
