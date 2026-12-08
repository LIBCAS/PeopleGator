"""Mocked text extraction, evidence matching, atomicity and parser regressions."""

from configparser import ConfigParser
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from processing_fixtures import responses_result


@pytest.fixture(autouse=True)
def processing_only(runtime_mode):
    if runtime_mode == 'client':
        pytest.skip('Text detection requires processing extras')


def engine(**options):
    from people_gator.core.document_parser import engine_factory
    config = ConfigParser()
    config.read_dict({'ENGINE_1': {'METHOD': 'TEXT_ENTITY_DETECTION',
        'PROMPT_TEMPLATE_PATH': str(Path(__file__).parent / 'resources' / 'text_entity_detection' / 'prompt.json'),
        **options}})
    return engine_factory(config['ENGINE_1'], '.', 'cpu')


def document(*texts):
    from people_gator.core.layout import PeopleGatorDocument
    doc = PeopleGatorDocument()
    doc.page_layouts = [NS(id='p', reading_order=None, text_entities=[],
                          regions=[NS(id='r', category='text', lines=[NS(id='l', transcription=t) for t in texts])])]
    return doc


def entity(name='Karel', context='Karel came', proposed='Karel Čapek'):
    return {'name': proposed, 'type': 'being', 'info': 'spisovatel',
            'first_name': None, 'middle_names': None, 'surname': None,
            'birth_date': None, 'death_date': None,
            'mentions': [{'name': name, 'context': context}]}


def test_single_line_metadata_and_idempotence():
    from people_gator.core.layout import PeopleGatorTextEntityMention, PeopleGatorPageIdentity, PeopleGatorIdentity
    doc = document('Karel came')
    detector = engine()
    detector.llm_prompter = Mock(return_value={'entities': [entity()]})
    assert detector.process_document(doc) is doc
    mention = doc.page_layouts[0].text_entities[0]
    assert (mention.name, mention.context) == ('Karel', 'Karel came')
    line = doc.page_layouts[0].regions[0].lines[0]
    assert mention.spans == [(line, 0, 5)]
    assert not {'line', 'span', 'source_spans', 'text', 'proposed_name', 'description'} & vars(mention).keys()
    wrapper = mention.page_identity
    proposed = wrapper.identity
    assert (proposed.name, proposed.description, proposed.peoplegator_id) == ('Karel Čapek', 'spisovatel', None)
    assert proposed.short_description is proposed.other_ids is None
    repr(mention)
    detector.process_document(doc)
    assert doc.page_layouts[0].text_entities == [mention]
    assert mention.page_identity is wrapper and wrapper.identity is proposed
    doc.build_text_entity_clusters()
    assert doc.text_entity_clusters == []
    identity = PeopleGatorIdentity('Manual', 'id')
    manual = PeopleGatorTextEntityMention('Karel', 'manual', [(line, 0, 5)],
                                         PeopleGatorPageIdentity('t', 'm', identity))
    doc.page_layouts[0].text_entities[:] = [manual]
    detector.process_document(doc)
    assert doc.page_layouts[0].text_entities == [manual]
    assert manual.identity_name == 'Manual'


def test_manual_deduplication_uses_line_objects_with_repeated_ids():
    from people_gator.core.layout import PeopleGatorTextEntityMention
    doc = document('Karel came', 'Karel left')
    page = doc.page_layouts[0]
    first, second = page.regions[0].lines
    manual = PeopleGatorTextEntityMention('Karel', 'manual', [(second, 0, 5)])
    page.text_entities.append(manual)
    detector = engine()
    detector.llm_prompter = Mock(return_value={'entities': [entity(), entity(context='Karel left')]})

    detector.process_document(doc)
    detector.process_document(doc)

    assert page.text_entities[0] is manual
    assert len(page.text_entities) == 2
    detected = page.text_entities[1]
    assert detected.spans == [(first, 0, 5)]
    assert manual.spans == [(second, 0, 5)] and manual.context == 'manual'


def test_detection_keeps_original_pages_and_lines_when_ids_repeat_or_are_missing():
    doc = document('Karel came')
    for page_id in ('p', None, None):
        other, = document('Karel came').page_layouts
        other.id = page_id
        doc.page_layouts.append(other)
    detector = engine()
    detector.llm_prompter = Mock(return_value={'entities': [entity()]})

    assert detector.process_document(doc) is doc
    detector.process_document(doc)

    for page in doc.page_layouts:
        mention, = page.text_entities
        (line, start, end), = mention.spans
        assert line is page.regions[0].lines[0]
        assert (start, end) == (0, 5)
    assert len({id(page.text_entities[0]) for page in doc.page_layouts}) == 4


@pytest.mark.parametrize('offsets', [(0,), ([], 5)], ids=['missing-end', 'unhashable-start'])
def test_malformed_existing_offsets_do_not_interrupt_detection(offsets):
    from people_gator.core.layout import PeopleGatorTextEntityMention

    doc = document('Karel came')
    page = doc.page_layouts[0]
    line = page.regions[0].lines[0]
    malformed = PeopleGatorTextEntityMention('Manual', 'existing context', [(line, *offsets)])
    page.text_entities.append(malformed)
    detector = engine()
    detector.llm_prompter = Mock(return_value={'entities': [entity()]})

    detector.process_document(doc)
    detector.process_document(doc)

    existing, detected = page.text_entities
    assert existing is malformed
    assert existing.spans == [(line, *offsets)]
    assert detected.spans == [(line, 0, 5)]


@pytest.mark.parametrize('text,name,context,expected', [
    ('Karel came; Karel left', 'Karel', 'Karel left', (12, 17)),
    ('Karel came; Karel left', 'Karel', 'Karel', None),
    ('Karel Karel', 'Karel', 'Karel Karel', None),
    ('Čapek 😀 came', 'Čapek 😀', 'Čapek 😀 came', (0, 7)),
    ('Kar-\nel Čapek', 'Karel Čapek', 'Karel Čapek', (0, 13)),
    ('Karel   Čapek', 'karel čapek', 'karel čapek', (0, 13)),
    ('Kare1 Čapek came', 'Karel Čapek', 'Karel Čapek came', (0, 11)),
    ('Kare1 Čapek; KareI Čapek', 'Karel Čapek', 'Karel Čapek', None),
    ('Karel came', 'Zeus', 'Zeus came', None),
])
def test_matching(text, name, context, expected):
    from people_gator.engines.text_entity_detection import match_mention
    result = match_mention(text, name, context)
    assert (result[:2] if result else None) == expected


def test_multiline_and_original_offsets():
    doc = document('😀 Karel', 'Čapek came')
    detector = engine()
    detector.llm_prompter = Mock(return_value=[entity('Karel\nČapek', '😀 Karel\nČapek came')])
    detector.process_document(doc)
    mention = doc.page_layouts[0].text_entities[0]
    assert mention.name == 'Karel\nČapek'
    first, second = doc.page_layouts[0].regions[0].lines
    assert mention.spans == [(first, 2, 7), (second, 0, 5)]
    assert mention.context == '😀 Karel\nČapek came'
    detector.process_document(doc)
    assert doc.page_layouts[0].text_entities == [mention]
    assert mention.page_identity.identity.peoplegator_id is None
    repr(mention)


def test_overlap_distinct_positions_and_repeated_runs():
    doc = document('Karel came Karel left')
    detector = engine(CHUNKING_MAX_CHARS='17', CHUNKING_OVERLAP_CHARS='11')
    def predict(data, **kwargs):
        return {'entities': [entity('Karel', context) for context in ('Karel came', 'Karel left') if context in data['text']]}
    detector.llm_prompter = Mock(side_effect=predict)
    detector.process_document(doc)
    detector.process_document(doc)
    mentions = doc.page_layouts[0].text_entities
    assert [m.spans[0][1:] for m in mentions] == [(0, 5), (11, 16)]


@pytest.mark.parametrize('options', [
    {'MENTION_MATCH_SCORE_CUTOFF': x} for x in ('no', 'True', 'nan', 'inf', '-inf', '-1', '101')
] + [{'CHUNKING_MAX_CHARS': '0'}, {'CHUNKING_BAD': '1'}, {'CHUNKING_METHOD': 'BAD'}])
def test_invalid_config(options):
    with pytest.raises(ValueError):
        engine(**options)


def test_config_defaults_lowercase_and_isolation():
    detector = engine(chunking_max_chars='17', model_name='mock')
    assert (detector.chunker.max_chars, detector.chunker.overlap_chars) == (17, 0)
    assert detector.model_name == 'mock'
    assert engine().match_cutoff == 80


@pytest.mark.parametrize('cutoff', ['0', '100', ' 87.5 '])
def test_supported_numeric_config_values(cutoff):
    detector = engine(mention_match_score_cutoff=cutoff)
    assert detector.match_cutoff == float(cutoff)


@pytest.mark.parametrize('response', [[], {'entities': []}, {'entities': [None, {'type': 'place'}]}])
def test_empty_and_invalid_candidates(response):
    doc = document('Karel came')
    detector = engine()
    detector.llm_prompter = Mock(return_value=response)
    detector.process_document(doc)
    assert not doc.page_layouts[0].text_entities


def test_partial_invalid_and_safe_logs(caplog):
    doc = document('Karel came')
    detector = engine(API_KEY='secret')
    caplog.set_level('DEBUG')
    detector.llm_prompter = Mock(return_value={'entities': [None, entity(), {**entity(), 'type': 'place'},
        {**entity(), 'mentions': [None, {'name': 'Invented', 'context': 'Invented'}, {'name': 'Karel', 'context': 'Karel came'}]}]})
    detector.process_document(doc)
    assert len(doc.page_layouts[0].text_entities) == 1
    assert all(value not in caplog.text for value in ('Karel', 'secret', 'Invented'))


@pytest.mark.parametrize('failure', [None, {}, 'unparseable'])
def test_failure_atomicity(failure, caplog):
    doc = document('Karel came', 'Karel came')
    detector = engine(CHUNKING_MAX_CHARS='10')
    detector.llm_prompter = Mock(side_effect=[{'entities': [entity()]}, failure])
    with pytest.raises(RuntimeError, match='chunk 1'):
        detector.process_document(doc)
    assert not doc.page_layouts[0].text_entities
    assert 'text detection page=p chunk=1 failed' in caplog.text


@pytest.mark.parametrize('mode', ['sequential', 'document_parallel'])
def test_failed_detection_stops_parser_after_previous_checkpoint(tmp_path, monkeypatch, caplog, mode):
    from people_gator.core.checkpoints import load_checkpoint
    from people_gator.core.layout import PeopleGatorTextEntityMention
    from people_gator.engines import llm
    from test_checkpoints import pipeline, snapshots
    from test_llm_prompts import InlinePool

    doc = document('Karel came', 'Karel left', 'Karel came')
    page, = doc.page_layouts
    manual = PeopleGatorTextEntityMention('Manual', 'existing annotation', [(page.regions[0].lines[2], 0, 5)])
    page.text_entities.append(manual)
    detector = engine(CHUNKING_MAX_CHARS='10', PROCESSING_MODE=mode, NUM_PROCESSES='1')
    parser, engines, _ = pipeline(tmp_path, monkeypatch)
    parser.engines[1] = detector
    success = responses_result(status='completed', output_text=json.dumps({'entities': [entity()]}))
    invalid = responses_result(status='completed', output_text='private invalid JSON')
    create = Mock(side_effect=[success] + [invalid] * 5)
    monkeypatch.setattr(llm, 'OpenAI', Mock(return_value=NS(responses=NS(create=create))))
    monkeypatch.setattr(llm.multiprocessing, 'Pool', InlinePool)

    with pytest.raises(RuntimeError, match='page p, chunk 1'):
        parser.process_document(doc)

    assert create.call_count == 6
    assert page.text_entities == [manual]
    assert page.text_entities[0] is manual
    engines[2].process_document.assert_not_called()
    previous, = snapshots(tmp_path)
    saved, metadata = load_checkpoint(previous)
    assert metadata['next_step'] == 1
    assert [mention.name for mention in saved.page_layouts[0].text_entities] == ['Manual']
    assert 'text detection page=p chunk=1 failed' in caplog.text
    assert 'private invalid JSON' not in caplog.text


def test_no_source_no_request():
    detector = engine()
    detector.llm_prompter = Mock()
    from people_gator.core.layout import PeopleGatorDocument
    for doc in (PeopleGatorDocument(), document(), document('', None, '  ')):
        detector.process_document(doc)
    detector.llm_prompter.assert_not_called()


@pytest.mark.parametrize('format', ['alto', 'page'])
def test_document_parser_xml(format, tmp_path, monkeypatch):
    from people_gator.core.document_parser import DocumentParser
    from people_gator.core.layout import PeopleGatorDocument, PeopleGatorFaceRegionLayout
    from people_gator.engines.llm import LLMPrompter
    fixtures = Path(__file__).parent / 'resources' / 'text_chunking'
    for index in range(2):
        (tmp_path / f'p{index}.xml').write_text((fixtures / f'input.{format}.xml').read_text())
    doc = PeopleGatorDocument(**{'alto_xmls_dir' if format == 'alto' else 'page_xmls_dir': str(tmp_path)})
    face = PeopleGatorFaceRegionLayout(id='face', polygon=[[0, 0], [1, 1], [1, 0]], category='face', face_metadata=None, source_region=None)
    doc.page_layouts[0].regions.append(face)
    before = deepcopy([[(l.id, l.transcription) for r in p.regions for l in r.lines] for p in doc.page_layouts])
    config = ConfigParser()
    settings = {'METHOD': 'TEXT_ENTITY_DETECTION', 'PROMPT_TEMPLATE_PATH':
                str(Path(__file__).parent / 'resources' / 'text_entity_detection' / 'prompt.json')}
    config.read_dict({'ENGINE_2': settings, 'ENGINE_1': settings})
    monkeypatch.setattr(LLMPrompter, '__call__', Mock(return_value={'entities': [entity('Čapek', 'Čapek 😀')]}))
    parser = DocumentParser(config, 'cpu', str(tmp_path))
    assert [e.config.name for e in parser.engines] == ['ENGINE_2', 'ENGINE_1']
    assert parser.process_document(doc) is doc
    for page in doc.page_layouts:
        assert len(page.text_entities) == 1
        assert any(page.text_entities[0].spans[0][0] is line for region in page.regions for line in region.lines)
    assert doc.page_layouts[0].faces == [face]
    assert before == [[(l.id, l.transcription) for r in p.regions for l in r.lines] for p in doc.page_layouts]
    assert doc.page_images == {}


def test_responses_retry_empty_and_partial(monkeypatch):
    import people_gator.engines.llm as llm
    detector = engine(API_URL='https://example.invalid', API_KEY='secret', MODEL_NAME='mock')
    responses = Mock(side_effect=[responses_result(status='completed', output_text='bad json'), responses_result(status='completed', output_text='{}'),
                                 responses_result(status='completed', output_text='{"entities": []}')])
    monkeypatch.setattr(llm, 'OpenAI', Mock(return_value=NS(responses=NS(create=responses))))
    doc = document('Karel came')
    detector.process_document(doc)
    assert responses.call_count == 3
    assert not doc.page_layouts[0].text_entities
    responses.side_effect = None
    responses.return_value = responses_result(status='completed', output_text='```json\n{"entities": [null]}\n```')
    detector.process_document(doc)
    assert responses.call_count == 4
    responses.return_value = responses_result(status='completed', output_text='{}')
    with pytest.raises(RuntimeError):
        detector.process_document(doc)
    responses.side_effect = OSError('private')
    with pytest.raises(RuntimeError):
        detector.process_document(doc)


def test_configured_template_and_model_schema(tmp_path):
    import json
    from people_gator.engines.text_entity_detection import TextEntityDetectionResult

    (tmp_path / 'prompt.json').write_text(json.dumps({'system': 'custom', 'user': '{{ text }}'}))
    # Shared LLM configuration still supports this path, but response_model takes
    # precedence as in the existing face/entity engines.
    schema = {'type': 'object', 'properties': {'unrelated': {'type': 'string'}}}
    (tmp_path / 'schema.json').write_text(json.dumps(schema))
    detector = engine(PROMPT_TEMPLATE_PATH=str(tmp_path / 'prompt.json'), JSON_SCHEMA_PATH=str(tmp_path / 'schema.json'))
    request = detector.llm_prompter._prepare_request_args({'text': 'OCR'}, response_model=TextEntityDetectionResult)
    assert request['input'][0]['content'][0]['text'] == 'custom'
    assert request['input'][1]['content'][0]['text'] == 'OCR'
    assert request['text']['format']['schema'] == TextEntityDetectionResult.model_json_schema()
    assert request['text']['format']['schema'] != schema
    assert request['text']['format']['name'] == 'TextEntityDetectionResult'


def test_no_built_in_prompt_or_schema():
    detector = engine()
    assert detector.prompt_template_user == '{{ text }}'
    assert detector.json_schema is None
    assert detector.llm_prompter.prompt_template_user.render(text='OCR') == 'OCR'
    assert detector.llm_prompter.json_schema is None


def test_pydantic_models_filter_candidates_without_losing_valid_mentions():
    from pydantic import BaseModel
    from people_gator.engines.text_entity_detection import (
        TextEntityDetectionResult, TextEntityResult, TextEntityMentionResult,
    )
    assert all(issubclass(model, BaseModel) for model in (
        TextEntityDetectionResult, TextEntityResult, TextEntityMentionResult))
    good = entity(' Karel\nČapek ', ' Karel\nČapek came ')
    raw = {'entities': [None, {**entity(), 'type': 'place'}, {**entity(), 'name': 3},
                        {**entity(), 'name': '  '},
                        {**good, 'mentions': [None, {'name': 3, 'context': 'bad'},
                                             {'name': 'Karel', 'context': '  '}, *good['mentions']]}]}
    before = deepcopy(raw)
    result = TextEntityDetectionResult.model_validate(raw)
    assert raw == before
    assert result._rejected_candidates == 7
    assert len(result.entities) == 1
    assert isinstance(result.entities[0], TextEntityResult)
    mention = result.entities[0].mentions[0]
    assert isinstance(mention, TextEntityMentionResult)
    assert mention.name == good['mentions'][0]['name']
    assert mention.context == good['mentions'][0]['context']
    assert result.model_dump() == {'entities': [good]}
    assert TextEntityDetectionResult.model_validate(result) is result
    legacy = TextEntityDetectionResult.model_validate([entity()])
    assert legacy.entities[0].type == 'being'
    missing_info = entity()
    del missing_info['info']
    assert TextEntityDetectionResult.model_validate([missing_info]).entities[0].info is None


@pytest.mark.parametrize('payload', [None, {}, {'entities': None}, {'entities': 'invalid'}, {'entities': [], 'extra': True}])
def test_pydantic_response_rejects_invalid_envelopes(payload):
    from pydantic import ValidationError
    from people_gator.engines.text_entity_detection import TextEntityDetectionResult
    with pytest.raises(ValidationError):
        TextEntityDetectionResult.model_validate(payload)


def test_model_schema_has_typed_required_fields_only():
    from people_gator.engines.text_entity_detection import TextEntityDetectionResult
    schema = TextEntityDetectionResult.model_json_schema()
    assert schema['required'] == ['entities']
    assert schema['additionalProperties'] is False
    assert schema['properties']['entities']['items'] == {'$ref': '#/$defs/TextEntityResult'}
    candidate = schema['$defs']['TextEntityResult']
    structured_fields = {'first_name', 'middle_names', 'surname', 'birth_date', 'death_date'}
    assert set(candidate['required']) == {'name', 'type', 'info', 'mentions'} | structured_fields
    assert set(candidate['properties']) == set(candidate['required'])
    for field in structured_fields:
        assert candidate['properties'][field]['anyOf'] == [{'type': 'string'}, {'type': 'null'}]
    assert candidate['properties']['type']['const'] == 'being'
    assert candidate['properties']['mentions']['items'] == {'$ref': '#/$defs/TextEntityMentionResult'}
    assert set(schema['$defs']['TextEntityMentionResult']['required']) == {'name', 'context'}
    assert '_rejected' not in str(schema)


def test_engine_passes_response_class_and_consumes_typed_result():
    from people_gator.engines.text_entity_detection import TextEntityDetectionResult
    detector = engine()
    typed = TextEntityDetectionResult.model_validate({'entities': [entity()]})
    detector.llm_prompter = Mock(return_value=typed)
    doc = document('Karel came')
    detector.process_document(doc)
    assert detector.llm_prompter.call_args.args[0] == {'text': 'Karel came'}
    assert detector.llm_prompter.call_args.kwargs['response_model'] is TextEntityDetectionResult
    assert doc.page_layouts[0].text_entities[0].page_identity.identity.name == 'Karel Čapek'


@pytest.mark.parametrize('mode', ['sequential', 'document_parallel'])
def test_conflicting_metadata_first_wins_and_long_line_offsets(mode):
    doc = document('xxxxx Zeus came and Sherlock left', '  ')
    line = doc.page_layouts[0].regions[0].lines[0]
    detector = engine(CHUNKING_MAX_CHARS='15', CHUNKING_OVERLAP_CHARS='12', PROCESSING_MODE=mode)
    def predict(data, **kwargs):
        assert data['text'].strip()
        result = []
        for name, context in [('Zeus', 'Zeus came'), ('Sherlock', 'Sherlock left')]:
            if context in data['text']:
                result.extend([entity(name, context, name), entity(name, context, 'conflict')])
        return result
    detector.llm_prompter = Mock(side_effect=predict)
    detector.llm_prompter.process_parallel.side_effect = lambda requests, response_model, stop_on_failure: [
        predict(data) for data in requests]
    detector.process_document(doc)
    mentions = doc.page_layouts[0].text_entities
    assert [(m.spans[0][1:], m.page_identity.identity.name) for m in mentions] == [((6, 10), 'Zeus'), ((20, 28), 'Sherlock')]
    assert [m.page_identity.tag_id for m in mentions] == ['person_text_001', 'person_text_002']
    assert [m.page_identity.mods_id for m in mentions] == ['MODS_PERSON_TEXT_0001', 'MODS_PERSON_TEXT_0002']
    assert all(m.page_identity.identity.peoplegator_id is None for m in mentions)
    assert all(m.spans[0][0] is line for m in mentions)
    if mode == 'document_parallel':
        detector.llm_prompter.assert_not_called()
        assert detector.llm_prompter.process_parallel.call_args.kwargs['stop_on_failure'] is True


def test_multiline_identity_helpers():
    from people_gator.core.layout import (
        PeopleGatorDocument, PeopleGatorIdentity, PeopleGatorPageLayout, PeopleGatorTextEntityCluster,
        PeopleGatorTextEntityMention,
    )
    doc = PeopleGatorDocument(page_layouts=[PeopleGatorPageLayout('p0')])
    mention = PeopleGatorTextEntityMention('name', 'context')
    identity = PeopleGatorIdentity('Resolved later', 'id')
    doc.page_layouts[0].text_entities.append(mention)
    doc.text_entity_clusters = [PeopleGatorTextEntityCluster([mention], identity)]
    doc.distribute_text_entity_identities()
    assert mention.identity_name == 'Resolved later'
    doc.build_text_entity_clusters(drop_mentions_identities=True)
    assert mention.identity_name is None
    assert doc.text_entity_clusters[0].identity is identity
