"""Image-local text evidence, external prompts and face request correspondence."""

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
        pytest.skip('Face assignment requires processing extras')


def polygon(x=0, y=0, width=40, height=10):
    return [(x, y), (x + width, y), (x + width, y + height), (x, y + height)]


def line(text, x=0, y=0):
    return NS(id='repeated-line', transcription=text, polygon=polygon(x, y), heights=(5, 5))


def page(*lines):
    from people_gator.core.layout import PeopleGatorPageLayout
    result = PeopleGatorPageLayout('repeated-page', (120, 120))
    result.regions = [NS(id='repeated-region', category='text', lines=list(lines))]
    result.reading_order = {}
    result.lines_iterator = lambda: iter(lines)
    return result


def mention(page, li=0, name=None, context=None):
    from people_gator.core.layout import PeopleGatorIdentity, PeopleGatorPageIdentity, PeopleGatorTextEntityMention
    ln = page.regions[0].lines[li]
    name = name or ln.transcription
    start = ln.transcription.index(name)
    identity = PeopleGatorIdentity('Proposed ' + name, None, description='source description')
    wrapper = PeopleGatorPageIdentity('tag', 'mods', identity)
    m = PeopleGatorTextEntityMention(name, context or ln.transcription,
                                    [(ln, start, start + len(name))], wrapper)
    page.text_entities.append(m)
    return m


def source(title=None, caption_lines=None, bounds=(0, 0, 50, 70)):
    import numpy as np
    from anno_page.core.layout import AnnoPageRegionLayout
    from anno_page.core.metadata import GraphicalObjectMetadata, RelatedLinesMetadata

    references = (RelatedLinesMetadata('caption', 'MODS_CAPTION', caption_lines, relation=None)
                  if caption_lines is not None else None)
    metadata = GraphicalObjectMetadata(
        'image', 'MODS_IMAGE', title=title, caption_lines_metadata=references)
    left, top, right, bottom = bounds
    return AnnoPageRegionLayout('image', np.array(polygon(left, top, right - left, bottom - top)),
                                graphical_metadata=metadata)


def select(pages, src=None, clusters=(), bbox=(0, 0, 50, 50)):
    from people_gator.engines.face_assignment import select_entity_context
    from people_gator.core.utils import assigned_caption
    from people_gator.core.layout import PeopleGatorDocument
    src = src or source()
    doc = PeopleGatorDocument(page_layouts=pages, text_entity_clusters=list(clusters))
    return select_entity_context(pages[0], src, bbox, assigned_caption(src), doc)


def names(records):
    return [record['name'] for record in records]


@pytest.mark.parametrize('kind', ['no_source', 'text_region', 'image_without_metadata'])
def test_missing_graphical_metadata_has_no_assigned_caption(kind):
    import numpy as np
    from anno_page.core.layout import AnnoPageRegionLayout
    from pero_ocr.core.layout import RegionLayout
    from people_gator.core.utils import assigned_caption, caption_mentions

    bounds = np.array(polygon(0, 0))
    region = {
        'no_source': None,
        'text_region': RegionLayout('text', bounds),
        'image_without_metadata': AnnoPageRegionLayout('image', bounds),
    }[kind]
    p = page(line('Alice Smith'))
    original = mention(p)
    occurrences = p.resolve_text_entities()
    assert assigned_caption(region) is None
    assert caption_mentions(p, region, None, occurrences) == []
    assert caption_mentions(p, region, 'Alice Smith', occurrences)[0][0] is original


def test_caption_association_returns_original_objects_and_resolved_spans():
    from people_gator.core.utils import caption_mentions
    p = page(line('Straße'))
    original = mention(p)
    occurrences = p.resolve_text_entities()
    associated = caption_mentions(p, source(), 'Straße', occurrences)
    assert associated[0][1] is occurrences[0][1]
    assert associated[0][0] is original
    source_line, start, end = associated[0][1][0]
    assert source_line is p.regions[0].lines[0]
    assert (start, end) == (0, len(source_line.transcription))


def test_fallback_only_resolves_local_occurrences(monkeypatch):
    from people_gator.core.layout import PeopleGatorDocument, PeopleGatorIdentity, PeopleGatorTextEntityCluster
    from people_gator.engines.face_assignment import select_entity_context
    p, q, r = page(line('Local')), page(line('Alias'), line('Homonym')), page(line('Other alias'))
    a, b, c, d = mention(p), mention(q), mention(q, 1), mention(r)
    cluster = PeopleGatorTextEntityCluster([b, d], PeopleGatorIdentity('Person', None))
    doc = PeopleGatorDocument(page_layouts=[p, q, r], text_entity_clusters=[cluster])
    spies = []
    for m in [a, b, c, d]:
        spy = Mock(wraps=m.validated_spans)
        monkeypatch.setattr(m, 'validated_spans', spy)
        spies.append(spy)
    result = select_entity_context(p, source('No title match'), (0, 0, 50, 50), 'No title match', doc)
    assert names(result['surrounding_entities']) == ['Local']
    assert [spy.call_count for spy in spies] == [1, 0, 0, 0]
    assert set(result) == {'caption_entities', 'surrounding_entities', 'page_entities'}


def test_caption_source_objects_override_same_names_and_titles():
    from people_gator.core.layout import PeopleGatorIdentity, PeopleGatorTextEntityCluster
    p = page(line('Karel Čapek'), line('Karel Čapek', y=80), line('Ada Lovelace', y=100))
    a, b, c = [mention(p, i) for i in range(3)]
    off = page(line('Off page'))
    mention(off)
    cluster = PeopleGatorTextEntityCluster([a], PeopleGatorIdentity('Karel', None, short_description='writer'))
    result = select([p, off], source('Karel Čapek', [p.regions[0].lines[0]]), [cluster])
    assert names(result['caption_entities']) == ['Karel Čapek']
    record = result['caption_entities'][0]
    assert record == {
        'name': a.name, 'context': a.context, 'proposed_name': a.page_identity.identity.name, 'description': a.page_identity.identity.description,
        'cluster': {'name': 'Karel', 'short_description': 'writer', 'description': None, 'provisional': True}}
    assert all(result[k] == [] for k in ['surrounding_entities', 'page_entities'])
    assert names(select([p], source('Ada Lovelace', [p.regions[0].lines[2]]))['caption_entities']) == [c.name]
    # A foreign line with a reused XML ID has no association.
    assert select([p], source('Karel Čapek', [line('Karel Čapek')]))['caption_entities'] == []


@pytest.mark.parametrize('title', [None, '', 'An unnamed photograph'])
def test_fallback_keeps_surrounding_and_remaining_page_disjoint(title):
    p = page(line('Local'), line('Other on page', y=80))
    local, other = mention(p), mention(p, 1)
    off = page(line('Off page'))
    mention(off)
    result = select([p, off], source(title))
    assert result['caption_entities'] == []
    assert names(result['surrounding_entities']) == [local.name]
    assert names(result['page_entities']) == [other.name]
    assert 'Off page' not in json.dumps(result, ensure_ascii=False)


def test_text_only_caption_uses_complete_context_not_proposed_names():
    p = page(line('Left: Karel Čapek.'), line('Elsewhere Karel Čapek.', y=80), line('Ann', y=100))
    mention(p, name='Karel Čapek')
    mention(p, 1, name='Karel Čapek')
    mention(p, 2)
    result = select([p], source('Left: Karel Čapek.'))
    assert names(result['caption_entities']) == ['Karel Čapek']
    assert result['caption_entities'][0]['context'] == 'Left: Karel Čapek.'
    for title in ['Proposed Karel Čapek', 'JoAnn', 'Karel Čapek']:
        assert select([p], source(title))['caption_entities'] == []
    p.regions[0].lines.append(line('Left: Karel Čapek.', y=120))
    mention(p, 3, name='Karel Čapek')
    assert select([p], source('Left: Karel Čapek.'))['caption_entities'] == []


def test_multiline_unicode_hyphenation_and_repeated_ids():
    from people_gator.core.layout import PeopleGatorTextEntityMention

    first, second = line('Karel Ča-'), line('pek 😀', y=10)
    p = page(first, second)
    m = PeopleGatorTextEntityMention('Karel Ča-\npek', 'Karel Ča-\npek 😀', [(first, 0, 9), (second, 0, 3)])
    p.text_entities = [m]
    result = select([p], source('Karel Čapek 😀'))
    assert names(result['caption_entities']) == [m.name]
    assert result['caption_entities'][0]['context'] == m.context
    assert names(select([p], bbox=(0, 12, 20, 17))['surrounding_entities']) == [m.name]
    # A foreign line's reused XML ID does not make it local.
    m.spans = [(line(first.transcription), 0, 5)]
    assert select([p])['surrounding_entities'] == []
    assert select([p], source('Karel Čapek 😀'))['caption_entities'] == []


def test_fallback_keeps_identical_occurrences_and_cross_page_cluster_summary():
    from people_gator.core.layout import PeopleGatorIdentity, PeopleGatorTextEntityCluster
    p = page(line('Ada'), line('Ada', y=20), line('Ada', y=80))
    q = page(line('Off-page alias'))
    first, second, third = [mention(p, i) for i in range(3)]
    background = mention(q)
    cluster = PeopleGatorTextEntityCluster([first, background], PeopleGatorIdentity(
        'Ada Lovelace', None, short_description='Mathematician', description='Wrote notes'))
    result = select([p, q], clusters=[cluster])
    assert names(result['surrounding_entities']) == [first.name, second.name]
    assert names(result['page_entities']) == [third.name]
    summary = result['surrounding_entities'][0]['cluster']
    assert summary == dict(name='Ada Lovelace', short_description='Mathematician',
                           description='Wrote notes', provisional=True)
    assert 'cluster' not in result['surrounding_entities'][1]
    assert 'Off-page alias' not in json.dumps(result)


@pytest.mark.parametrize('case', ['page', 'document', 'empty', 'missing'])
def test_empty_locality_and_absent_stages(case):
    p, q = page(line('Page', y=90)), page(line('Background'))
    if case == 'page':
        mention(p)
    if case == 'document':
        mention(q)
    if case == 'missing':
        del p.text_entities
        with pytest.raises(AttributeError, match='text_entities'):
            select([p, q])
        return
    result = select([p, q])
    assert result['surrounding_entities'] == []
    assert names(result['page_entities']) == (['Page'] if case == 'page' else [])
    assert 'Background' not in json.dumps(result)


def make_engine(tmp_path, mode='single'):
    from people_gator.engines.face_assignment import LLMFaceAssignmentEngine, LLMBatchFaceAssignmentEngine
    prompt = tmp_path / 'prompt.json'
    prompt.write_text(json.dumps({'system': 'Use source evidence.', 'user': '{{ caption_entities }}'}))
    config = ConfigParser()
    processing_mode = mode.removeprefix('single_') if mode != 'single' else 'sequential'
    config.read_dict({'engine': {'PROMPT_TEMPLATE_PATH': str(prompt), 'PROCESSING_MODE': processing_mode}})
    cls = LLMFaceAssignmentEngine if mode.startswith('single') else LLMBatchFaceAssignmentEngine
    return cls(config['engine'], 'cpu', str(tmp_path))


def face_metadata():
    from people_gator.core.layout import (PeopleGatorFaceMetadata, PeopleGatorIdentity,
                                         PeopleGatorPageIdentity, Position)
    identity = PeopleGatorPageIdentity('person', 'MODS_PERSON', PeopleGatorIdentity(None, None))
    return PeopleGatorFaceMetadata('face', 'MODS_FACE', identity, *[Position(0, 0) for _ in range(5)])


def engine_document():
    import numpy as np
    from people_gator.core.layout import PeopleGatorFaceRegionLayout
    p = page(line('Caption A'), line('Caption B', x=70), line('Article', y=90))
    q = page(line('Background'))
    for i in range(3):
        mention(p, i)
    mention(q)
    regions = []
    for index, title in enumerate(['Caption A', 'Caption B']):
        region = source(title, bounds=(index * 60, 0, index * 60 + 50, 70))
        regions.append(region)
        for j in range(2):
            face = PeopleGatorFaceRegionLayout(id=f'f{index}{j}', polygon=np.array(polygon(index * 60 + j * 15, 20, 10, 10)), category='face',
                                              source_region=region, face_metadata=face_metadata())
            p.regions.append(face)
    image = np.zeros((120, 120, 3), dtype=np.uint8)
    from people_gator.core.layout import PeopleGatorDocument
    doc = PeopleGatorDocument(id='document', page_layouts=[p, q], page_images={p.id: image})
    return doc, regions


@pytest.mark.parametrize('mode', ['single', 'sequential'])
@pytest.mark.parametrize('branch', ['caption', 'fallback', 'mixed'])
def test_preparation_reuses_sources_and_selection_across_faces_and_images(tmp_path, monkeypatch, mode, branch):
    from people_gator.engines import face_assignment as assignment
    doc, regions = engine_document()
    page, other = doc.page_layouts
    image = next(doc.pages_iterator())[0]
    if branch != 'caption':
        regions[1].graphical_metadata.title = 'Unassigned title'
    if branch == 'fallback':
        regions[0].graphical_metadata.title = 'Unassigned title'
    expected = [assignment.select_entity_context(
        page, src, src.get_polygon_bounding_box(), src.graphical_metadata.title, doc) for src in regions]
    local = Mock(wraps=page.resolve_text_entities)
    off_page = Mock(wraps=other.resolve_text_entities)
    membership = Mock(wraps=doc.text_entity_membership)
    captions = Mock(wraps=assignment.caption_mentions)
    monkeypatch.setattr(page, 'resolve_text_entities', local)
    monkeypatch.setattr(other, 'resolve_text_entities', off_page)
    monkeypatch.setattr(doc, 'text_entity_membership', membership)
    monkeypatch.setattr(assignment, 'caption_mentions', captions)
    engine = make_engine(tmp_path, mode)
    data = engine.prepare_face_data(image, page, doc)
    assert len(data) == (4 if mode == 'single' else 2)
    for i, item in enumerate(data):
        assert item.entity_context == expected[i // 2 if mode == 'single' else i]
    assert local.call_count == 1 and captions.call_count == 2
    assert membership.call_count == 1
    off_page.assert_not_called()
    # Reusing a selection must not alias mutable records between requests.
    key = 'caption_entities' if branch != 'fallback' else 'surrounding_entities'
    data[0].entity_context[key][0]['name'] = 'changed'
    for i, item in enumerate(data[1:], 1):
        assert item.entity_context == expected[i // 2 if mode == 'single' else i]
    page.text_entities[0].page_identity.identity.description = 'updated source description'
    again = engine.prepare_face_data(image, page, doc)
    assert again[0].entity_context[key][0]['description'] == 'updated source description'
    assert local.call_count == 2  # Reuse ends at the preparation boundary.


def test_document_parallel_prepares_independent_face_crops(tmp_path):
    import numpy as np

    doc, _ = engine_document()
    image, page_layout = next(doc.pages_iterator())
    image[:] = np.arange(image.shape[1], dtype=image.dtype)[None, :, None]
    engine = make_engine(tmp_path, 'single_document_parallel')

    prepared = engine.prepare_face_data(image, page_layout, doc)

    assert len(prepared) == len(page_layout.faces) == 4
    for item, face in zip(prepared, page_layout.faces):
        assert item.face_region is face
        left, top, right, bottom = face.get_polygon_bounding_box()
        np.testing.assert_array_equal(item.face_image, image[top:bottom, left:right])
        assert not np.shares_memory(item.face_image, image)


def test_multi_selection_keeps_crop_specific_surrounding_evidence(monkeypatch):
    from people_gator.engines import face_assignment as assignment
    doc, regions = engine_document()
    page = doc.page_layouts[0]
    captions = Mock(wraps=assignment.caption_mentions)
    monkeypatch.setattr(assignment, 'caption_mentions', captions)
    contexts = assignment.select_entity_contexts(page, [
        (regions[0], (0, 0, 50, 50), None),
        (regions[0], (65, 0, 120, 50), None)], doc)
    assert [names(c['surrounding_entities']) for c in contexts] == [['Caption A'], ['Caption B']]
    assert captions.call_count == 1


def test_caption_mapping_uses_page_local_ocr_without_artificial_chunk(monkeypatch):
    from people_gator.core import utils
    p = page(line('Alice'))
    original = mention(p)
    occurrences = [(original, original.validated_spans(p))]
    builder = Mock(wraps=utils.page_text)
    monkeypatch.setattr(utils, 'page_text', builder)
    monkeypatch.setattr(utils, 'TextChunk', Mock(side_effect=AssertionError('artificial chunk')), raising=False)
    result = utils.caption_mentions(p, source(), 'Alice', occurrences)
    assert result[0][0] is original
    builder.assert_called_once_with(p, lines=None)


@pytest.mark.parametrize('with_cluster', [False, True])
def test_mention_evidence_serialization_is_shared_and_independent(with_cluster):
    from people_gator.core.layout import PeopleGatorIdentity, PeopleGatorTextEntityCluster
    p = page(line('Alice'))
    original = mention(p)
    original.page_identity.identity.first_name = 'Alice'
    original.page_identity.identity.birth_date = '1875'
    cluster = PeopleGatorTextEntityCluster(
        [original], PeopleGatorIdentity('Alice', None, short_description='writer',
                                        first_name='Alice', birth_date='1875-03')) if with_cluster else None
    first = original.to_evidence_record(cluster)
    second = original.to_evidence_record(cluster)
    assert first == second
    assert set(first) == {'name', 'context', 'proposed_name', 'description'} | (
        {'cluster'} if with_cluster else set())
    if with_cluster:
        assert first['cluster'] == {'name': 'Alice', 'short_description': 'writer', 'description': None, 'provisional': True}
        first['cluster']['name'] = 'changed'
        assert second['cluster']['name'] == cluster.identity.name == 'Alice'


@pytest.mark.parametrize('mode', [
    'single', 'single_page_parallel', 'single_document_parallel',
    'sequential', 'page_parallel', 'document_parallel',
])
@pytest.mark.parametrize('caption', [True, False])
@pytest.mark.parametrize('multipage', [False, True])
def test_all_engine_modes_exact_requests_and_null_preservation(mode, caption, multipage, caplog, monkeypatch):
    from people_gator.core.layout import PeopleGatorIdentity, PeopleGatorTextEntityCluster, PeopleGatorTextEntityMention
    from people_gator.engines import llm
    from people_gator.engines.face_assignment import FaceAssignmentResult, BatchFaceAssignmentResult
    single = mode.startswith('single')
    doc, sources = engine_document()
    p, background = doc.page_layouts
    if multipage:
        doc.page_layouts = [background, p]
        cluster = PeopleGatorTextEntityCluster(
            [p.text_entities[0], *background.text_entities], PeopleGatorIdentity('Cross-page cluster', None))
        background.text_entities.extend(PeopleGatorTextEntityMention(f'Background {n}', '')
                                        for n in range(2000))
        doc.text_entity_clusters.append(cluster)
    else:
        doc.page_layouts = [p]
    if not caption:
        for src in sources:
            src.graphical_metadata.title = 'Unnamed'
    prompt = Path(__file__).resolve().parents[1] / 'resources' / 'prompts' / (
        'face_assignment.json' if single else 'batch_face_assignment.json')
    engine = make_engine_from_prompt(prompt, mode)
    from test_llm_prompts import InlinePool

    prepare = engine.llm_prompter._prepare_request_args
    requests = []
    before = [mention_fields(m) for m in doc.text_entities]
    original_lines = [(ln, ln.transcription) for pg in doc.page_layouts for ln in pg.lines_iterator()]

    def capture(data, images, response_model):
        requests.append((deepcopy(data), images, response_model))
        return prepare(data, images, response_model)

    def respond(**request):
        data, images, response_model = requests[create.call_count - 1]
        text = request['input'][1]['content'][0]['text']
        assert 'DOCUMENT_ENTITIES' not in text
        assert 'Background' not in text
        assert 'document_entities' not in data
        keys = ['caption_entities'] if caption else ['surrounding_entities', 'page_entities']
        for key in keys:
            actual, _ = json.JSONDecoder().raw_decode(text.split(key.upper() + ':\n', 1)[1].lstrip())
            assert actual == data[key]
            for field in ('page_index', 'region_index', 'line_index', 'page_id', 'region_id',
                          'line_id', 'source_spans', 'provenance'):
                assert json.dumps(field) + ':' not in json.dumps(actual)
        content = request['input'][1]['content']
        assert [item['image_url'] for item in content[1:]] == [llm.encode_image_to_base64(image) for image in images]
        assert request['text']['format']['schema'] == response_model.model_json_schema()
        unnamed = dict(name_in_text=None, name_normalized=None)
        if single:
            assert response_model is FaceAssignmentResult
            result = unnamed
        else:
            assert response_model is BatchFaceAssignmentResult
            system = request['input'][0]['content'][0]['text']
            assert 'Each target face is marked with a colored bounding box.' in system
            assert 'differently colored' not in system
            assert 'Colors can repeat in larger batches, so use the coordinates as well.' in system
            faces, _ = json.JSONDecoder().raw_decode(text.split('FACES:', 1)[1].lstrip())
            result = {'faces': [dict(unnamed, id=f['id'], coordinates=f['coordinates']) for f in faces]}
        return responses_result(status='completed', output_text=json.dumps(result))

    create = Mock(side_effect=respond)
    monkeypatch.setattr(engine.llm_prompter, '_prepare_request_args', capture)
    monkeypatch.setattr(llm, 'OpenAI', Mock(return_value=NS(responses=NS(create=create))))
    monkeypatch.setattr(llm.multiprocessing, 'Pool', InlinePool)
    assert engine.process_document(doc) is doc
    assert create.call_count == len(requests) == (4 if single else 2)
    for index, (data, images, model) in enumerate(requests):
        source_index = index // 2 if single else index
        if caption:
            assert data['caption_text'] == f'Caption {"AB"[source_index]}'
            assert names(data['caption_entities']) == [data['caption_text']]
            assert data['page_entities'] == data['surrounding_entities'] == []
        else:
            assert data['caption_entities'] == []
            assert names(data['surrounding_entities']) == [f'Caption {"AB"[source_index]}']
            assert names(data['page_entities']) == [f'Caption {"BA"[source_index]}', 'Article']
        record, = data['caption_entities'] if caption else data['surrounding_entities']
        if multipage and source_index == 0:
            assert record['cluster']['name'] == 'Cross-page cluster'
        assert record['context'] == f'Caption {"AB"[source_index]}'
        assert len(images) == (2 if single else 1)
        assert images[-1].shape == (70, 50, 3)
        if single:
            assert data['face_coordinates'] == ((10 if index % 2 == 0 else 40), 36)
        else:
            assert [(f['id'], f['coordinates'], f['color_name']) for f in data['faces']] == [(0, (10, 36), 'red'), (1, (40, 36), 'green')]
    assert [mention_fields(m) for m in doc.text_entities] == before
    assert all(ln.transcription == text for ln, text in original_lines)
    assert all(face.face_metadata.page_identity.identity.name is None for face in p.regions[1:])
    assert not caplog.records


@pytest.mark.parametrize('mode', ['single', 'sequential', 'page_parallel', 'document_parallel'])
def test_missing_ocr_and_earlier_engines_still_make_image_requests(tmp_path, mode):
    from people_gator.engines.face_assignment import FaceAssignmentResult, BatchFaceAssignmentResult
    doc, _ = engine_document()
    for p in doc.page_layouts:
        p.text_entities = []
        p.regions[0].lines = []
        p.lines_iterator = lambda: iter(())
    engine = make_engine(tmp_path, mode)
    result = FaceAssignmentResult(name_in_text=None, name_normalized=None) if mode == 'single' else BatchFaceAssignmentResult(faces=[])
    engine.llm_prompter = Mock(return_value=result)
    engine.llm_prompter.process.return_value = result
    engine.llm_prompter.process_parallel.side_effect = lambda data_list, **kwargs: [result] * len(data_list)
    assert engine.process_document(doc) is doc
    prepared = engine.prepare_face_data(__import__('numpy').zeros((120, 120, 3), dtype='uint8'), doc.page_layouts[0], doc)
    assert all(all(v == [] for v in item.entity_context.values()) for item in prepared)


@pytest.mark.parametrize('mode', ['single', 'sequential', 'page_parallel', 'document_parallel'])
def test_result_correspondence_images_and_partial_predictions(tmp_path, mode):
    import numpy as np
    from people_gator.engines.face_assignment import FaceAssignmentResult, BatchFaceAssignmentResult
    doc, _ = engine_document()
    p = doc.page_layouts[0]
    image = next(doc.pages_iterator())[0]
    doc.pages_iterator = lambda: iter([(image, p)])
    engine = make_engine(tmp_path, mode)
    requests = []

    def respond(data, images, response_model, interactions=None):
        requests.append(data)
        if mode == 'single':
            # Independent per-face decisions in the original face order.
            name = data['caption_text'] if len(requests) % 2 == 0 else None
            return FaceAssignmentResult(name_in_text=name, name_normalized=name)
        # Provider output order differs, only one prediction is positive.
        faces = [dict(id=f['id'], coordinates=f['coordinates'], name_in_text=data['caption_text'] if f['id'] else None,
                      name_normalized=data['caption_text'] if f['id'] else None) for f in reversed(data['faces'])]
        faces += [dict(id=999, coordinates=[10, 36], name_in_text='wrong', name_normalized='wrong'),
                  dict(id=0, coordinates=[10], name_in_text='partial', name_normalized='partial')]
        return BatchFaceAssignmentResult(faces=faces)

    engine.llm_prompter = Mock(side_effect=respond)
    engine.llm_prompter.process.side_effect = respond
    engine.llm_prompter.process_parallel.side_effect = lambda data_list, images_list, response_model, interactions=None: [respond(d, i, response_model) for d, i in zip(data_list, images_list)]
    engine.process_document(doc)
    assert [f.face_metadata.page_identity.identity.name for f in p.regions[1:]] == [None, 'Caption A', None, 'Caption B']
    assert np.count_nonzero(image) == 0  # Markers only modify copied crops.
    data = engine.prepare_face_data(image, p, doc)
    if mode == 'single':
        assert tuple(data[0].context_image[20, 0]) == (0, 255, 0)
    else:
        assert tuple(data[0].context_image[20, 0]) == (0, 0, 255)
        assert tuple(data[0].context_image[20, 15]) == (0, 255, 0)


def batch_ordering_document(boxes):
    import numpy as np
    from people_gator.core.layout import PeopleGatorFaceRegionLayout

    p = page()
    src = source(bounds=(10, 10, 110, 110))
    faces = []
    for index, (left, top, right, bottom) in enumerate(boxes):
        faces.append(PeopleGatorFaceRegionLayout(
            id=f'f{index}', category='face', source_region=src,
            polygon=np.array(polygon(left + 10, top + 10, right - left, bottom - top)),
            face_metadata=face_metadata()))
    p.regions.extend(faces)
    image = np.zeros((120, 120, 3), dtype=np.uint8)
    from people_gator.core.layout import PeopleGatorDocument
    doc = PeopleGatorDocument(id='document', page_layouts=[p])
    doc.pages_iterator = lambda: iter([(image, p)])
    return doc, image, faces


@pytest.mark.parametrize(('boxes', 'order', 'coordinates'), [
    # The wide box's center (40) is right of the narrow box's center (35).
    ([(0, 20, 80, 30), (30, 20, 40, 30), (70, 50, 90, 60)],
     [1, 0, 2], [(35, 25), (40, 25), (80, 55)]),
    # Equal horizontal centers retain page-region order, irrespective of width/y.
    ([(35, 20, 45, 30), (0, 40, 80, 50), (70, 60, 90, 70)],
     [0, 1, 2], [(40, 25), (40, 45), (80, 65)]),
    ([(70, 50, 90, 60), (0, 20, 10, 30)], [1, 0], [(5, 25), (80, 55)]),
    ([(30, 20, 40, 30)], [0], [(35, 25)]),
    ([(i * 13, 20, i * 13 + 5, 30) for i in range(7)],
     list(range(7)), [(round(i * 13 + 2.5), 25) for i in range(7)]),
    ([], [], []),
], ids=['unequal-widths', 'equal-centers', 'reversed', 'one-face', 'repeated-marker', 'zero-faces'])
@pytest.mark.parametrize('mode', ['sequential', 'page_parallel', 'document_parallel'])
def test_batch_horizontal_center_order_and_result_mapping(tmp_path, mode, boxes, order, coordinates, caplog):
    import numpy as np
    from people_gator.engines.face_assignment import BatchFaceAssignmentResult

    doc, image, faces = batch_ordering_document(boxes)
    p = doc.page_layouts[0]
    original_regions = list(p.regions)
    engine = make_engine(tmp_path, mode)
    engine.max_people = 7
    # Render the real request data through the shared prompter without a model.
    prompt = Path(__file__).resolve().parents[1] / 'resources/prompts/batch_face_assignment.json'
    renderer = make_engine_from_prompt(prompt, mode).llm_prompter
    prepared = engine.prepare_face_data(image, p, doc)
    assert len(prepared) == bool(boxes)
    palette = ['red', 'green', 'blue', 'yellow', 'magenta', 'cyan']
    descriptors = [dict(id=i, coordinates=xy, color_name=palette[i % len(palette)])
                   for i, xy in enumerate(coordinates)]
    if boxes:
        item, = prepared
        assert all(actual is faces[index] for actual, index in zip(item.face_regions, order))
        assert len(item.face_regions) == len(faces)
        assert item.faces == descriptors
        assert item.context_image.shape == (100, 100, 3)
        for index, descriptor in zip(order, descriptors):
            left, top, right, bottom = boxes[index]
            # Midpoint of each left edge avoids overlapping horizontal borders.
            assert tuple(item.context_image[(top + bottom) // 2, left]) == engine.colors[descriptor['color_name']][::-1]

    requests = []

    def respond(data, images, response_model, interactions=None):
        requests.append(data)
        assert data['faces'] == descriptors
        request = renderer._prepare_request_args(data, response_model=response_model)
        text = request['input'][1]['content'][0]['text']
        rendered, _ = json.JSONDecoder().raw_decode(text.split('FACES:\n', 1)[1].lstrip())
        assert rendered == json.loads(json.dumps(descriptors))
        assert response_model is BatchFaceAssignmentResult
        assert np.array_equal(images[0], prepared[0].context_image)
        # Shuffled responses must still update the original region for each ID.
        return BatchFaceAssignmentResult(faces=[
            dict(id=f['id'], coordinates=f['coordinates'],
                 name_in_text=f"Person {f['id']}", name_normalized=f"Person {f['id']}")
            for f in reversed(data['faces'])])

    engine.llm_prompter = Mock()
    engine.llm_prompter.process.side_effect = respond
    engine.llm_prompter.process_parallel.side_effect = lambda data_list, images_list, response_model, interactions=None: [
        respond(data, images, response_model) for data, images in zip(data_list, images_list)]
    assert engine.process_document(doc) is doc
    assert len(requests) == bool(boxes)
    for index, face in enumerate(faces):
        assert face.face_metadata.page_identity.identity.name == f'Person {order.index(index)}'
    assert all(actual is original for actual, original in zip(p.regions, original_regions))
    assert len(p.regions) == len(original_regions)
    assert np.count_nonzero(image) == 0
    assert not caplog.records


@pytest.mark.parametrize('mode', ['single', 'sequential'])
def test_missing_transcription_is_not_joined_or_rewritten(tmp_path, mode):
    import numpy as np
    doc, _ = engine_document()
    p = doc.page_layouts[0]
    p.regions[0].lines[0].transcription = None
    p.text_entities = []
    engine = make_engine(tmp_path, mode)
    data = engine.prepare_face_data(np.zeros((120, 120, 3), dtype='uint8'), p, doc)
    assert data[0].context_text is None
    assert p.regions[0].lines[0].transcription is None


@pytest.mark.parametrize('key', ['czech', 'english', 'other', 'empty'])
def test_caption_language_dictionaries_shared_between_engines(key):
    from anno_page.enums.language import Language
    from people_gator.core.utils import assigned_caption
    values = {'czech': {Language.ENGLISH: 'English', Language.CZECH: 'Česky'},
              'english': {Language.ENGLISH: 'English'}, 'other': {None: 'Other'}, 'empty': {}}
    assert assigned_caption(source(values[key])) == {'czech': 'Česky', 'english': 'English', 'other': 'Other', 'empty': None}[key]


@pytest.mark.parametrize('branch', ['caption', 'fallback', 'empty'])
@pytest.mark.parametrize('mode', ['single', 'sequential'])
def test_external_face_prompt_rendering_schema_and_warnings(tmp_path, caplog, branch, mode):
    from people_gator.engines.face_assignment import FaceAssignmentResult, BatchFaceAssignmentResult

    fixture = Path(__file__).parent / 'resources' / 'face_assignment' / 'migration_fragment.json'
    prompt = json.loads(fixture.read_text(encoding='utf-8'))
    data = {'caption_text': 'Source', 'context_text': 'OCR',
            'caption_entities': [], 'surrounding_entities': [], 'page_entities': []}
    if mode == 'single':
        prompt['user'] = prompt['user'].replace(
            'FACES: {{ faces | tojson }}', 'FACE_COORDINATES: {{ face_coordinates | tojson }}')
        data['face_coordinates'] = [10, 36]
        label, value, model = 'FACE_COORDINATES', data['face_coordinates'], FaceAssignmentResult
    else:
        data['faces'] = [{'id': 0, 'coordinates': [10, 36], 'color_name': 'red'}]
        label, value, model = 'FACES', data['faces'], BatchFaceAssignmentResult
    path = tmp_path / 'prompt.json'
    path.write_text(json.dumps(prompt))
    engine = make_engine_from_prompt(path, mode)

    expected = {label: value, 'CAPTION_TEXT': 'Source', 'SURROUNDING_TEXT': 'OCR'}
    if branch == 'caption':
        data['caption_entities'] = [{'name': 'Čapek'}]
        expected['CAPTION_ENTITIES'] = data['caption_entities']
    else:
        if branch == 'fallback':
            data['surrounding_entities'] = [{'name': 'Nearby'}]
            data['page_entities'] = [{'name': 'Elsewhere on page'}]
        expected['SURROUNDING_ENTITIES'] = data['surrounding_entities']
        expected['PAGE_ENTITIES'] = data['page_entities']

    request = engine.llm_prompter._prepare_request_args(data, response_model=model)
    system, user = request['input']
    assert (system['role'], user['role']) == ('system', 'user')
    policy = system['content'][0]['text']
    for instruction in (
        'CAPTION_ENTITIES has highest priority',
        'use SURROUNDING_ENTITIES for mentions intersecting the context crop',
        'then PAGE_ENTITIES for the remaining same-page mentions',
        'Require positive evidence connecting each face to its source name',
        'Return null for both names when the association is uncertain or ambiguous',
        'Decide each face independently',
        'Preserve the document spelling in name_in_text',
        'Use conservative normalization in name_normalized',
    ):
        assert instruction in policy
    assert 'off-page' not in policy
    fields = [line.split(': ', 1) for line in user['content'][0]['text'].splitlines()]
    assert [(key, json.loads(raw_value)) for key, raw_value in fields] == list(expected.items())
    assert request['text']['format']['schema'] == model.model_json_schema()
    assert not caplog.records

    engine.llm_prompter._prepare_request_args(dict(data, unused_field='private value'), response_model=model)
    assert 'unused_field is unused' in caplog.text
    assert 'private value' not in caplog.text


def make_engine_from_prompt(path, mode):
    from people_gator.engines.face_assignment import LLMFaceAssignmentEngine, LLMBatchFaceAssignmentEngine
    config = ConfigParser()
    processing_mode = mode.removeprefix('single_') if mode != 'single' else 'sequential'
    config.read_dict({'engine': {'PROMPT_TEMPLATE_PATH': str(path), 'PROCESSING_MODE': processing_mode}})
    cls = LLMFaceAssignmentEngine if mode.startswith('single') else LLMBatchFaceAssignmentEngine
    return cls(config['engine'], 'cpu', str(path.parent))


def test_text_only_caption_is_bound_to_original_character_occurrence():
    from people_gator.core.layout import PeopleGatorTextEntityMention
    p = page(line('Article Karel; caption: Karel and Ada.'))
    ln = p.regions[0].lines[0]
    for spelling, start in [('Karel', 8), ('Karel', 24), ('Ada', 34)]:
        # Detection context can be wider than the title; exact source positions
        # still distinguish identical names on the same original OCR line.
        p.text_entities.append(PeopleGatorTextEntityMention(spelling, ln.transcription,
            [(ln, start, start + len(spelling))]))
    title = 'caption: Karel and Ada.'
    result = select([p], source(title))
    assert names(result['caption_entities']) == ['Karel', 'Ada']
    # If only the unrelated article occurrence was detected, do not borrow it.
    p.text_entities = p.text_entities[:1]
    assert select([p], source(title))['caption_entities'] == []


@pytest.mark.parametrize('format', ['alto', 'page'])
def test_real_document_parser_detection_clustering_then_face_context(tmp_path, monkeypatch, format):
    import numpy as np
    from anno_page.core.layout import AnnoPageRegionLayout
    from anno_page.core.metadata import GraphicalObjectMetadata
    from people_gator.core.document_parser import DocumentParser
    from people_gator.core.layout import PeopleGatorDocument, PeopleGatorFaceRegionLayout
    from people_gator.engines.face_assignment import FaceAssignmentResult
    from people_gator.engines.llm import LLMPrompter
    from people_gator.engines.text_entity_detection import TextEntityDetectionResult
    from people_gator.engines.text_entity_clustering import TextEntityClusteringResult
    fixtures = Path(__file__).parent / 'resources' / 'text_chunking'
    xml_dir = tmp_path / 'xml'
    xml_dir.mkdir()
    for i in range(2):
        (xml_dir / f'p{i}.xml').write_text((fixtures / f'input.{format}.xml').read_text())
    doc = PeopleGatorDocument(**{'alto_xmls_dir' if format == 'alto' else 'page_xmls_dir': str(xml_dir)})
    for p in doc.page_layouts:
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        doc.page_images[p.id] = image
        src = AnnoPageRegionLayout('photo', np.array(polygon(0, 0, 60, 60)), category='image',
                                   graphical_metadata=GraphicalObjectMetadata('tag', 'mods', title='Čapek 😀'))
        face = PeopleGatorFaceRegionLayout('face', np.array(polygon(10, 20, 10, 10)), category='face',
                                          source_region=src, face_metadata=face_metadata())
        p.regions.extend([src, face])
    original_regions = [region for p in doc.page_layouts for region in p.regions]
    ocr = [(ln, ln.transcription) for p in doc.page_layouts for ln in p.lines_iterator()]
    prompt = tmp_path / 'external.json'
    prompt.write_text(json.dumps({'system': 'Externally supplied', 'user': '{{ text }}'}))
    config = ConfigParser()
    config.read_dict({f'ENGINE_{i}': {'METHOD': method, 'PROMPT_TEMPLATE_PATH': str(prompt)}
                      for i, method in enumerate(['TEXT_ENTITY_DETECTION', 'TEXT_ENTITY_CLUSTERING', 'LLM_FACE_ASSIGNMENT'])})
    seen = []
    face_requests = []

    def predict(self, data, response_model, images=None, interactions=None):
        seen.append(response_model)
        if response_model is TextEntityDetectionResult:
            return {'entities': [{'name': 'Karel Čapek', 'type': 'being', 'info': 'writer',
                                  'first_name': None, 'middle_names': None, 'surname': None,
                                  'birth_date': None, 'death_date': None,
                                  'mentions': [{'name': 'Čapek', 'context': 'Čapek 😀'}]}]}
        if response_model is TextEntityClusteringResult:
            return {'clusters': [{'name': 'Karel Čapek', 'short_description': 'writer',
                                  'long_description': None, 'entity_indices': [1, 2],
                                  'first_name': 'Karel', 'middle_names': None, 'surname': 'Čapek',
                                  'birth_date': None, 'death_date': None}]}
        face_requests.append(data)
        return FaceAssignmentResult(name_in_text=None, name_normalized=None)

    monkeypatch.setattr(LLMPrompter, '__call__', predict)
    parser = DocumentParser(config, 'cpu', str(tmp_path))
    for engine in parser.engines:
        engine.process_document = Mock(wraps=engine.process_document)
    assert parser.process_document(doc) is doc
    assert seen == [TextEntityDetectionResult] * 2 + [TextEntityClusteringResult] + [FaceAssignmentResult] * 2
    assert all(engine.process_document.call_args.args[0] is doc for engine in parser.engines)
    assert len(face_requests) == 2
    for p, data in zip(doc.page_layouts, face_requests):
        record = data['caption_entities'][0]
        assert record['name'] == 'Čapek' and record['cluster']['name'] == 'Karel Čapek'
        assert p.text_entities[0].spans[0][0] is next(
            line for line in p.lines_iterator() if line.id == 'l3')
        assert 'document_entities' not in data
    assert [region for p in doc.page_layouts for region in p.regions] == original_regions
    assert all(ln.transcription == text for ln, text in ocr)
    assert all(np.count_nonzero(image) == 0 for image in doc.page_images.values())


def test_text_only_metadata_evidence_retains_multiline_ocr():
    p = page(line('Karel\nČapek'))
    mention(p)
    # Metadata may add wording absent from OCR; use complete source evidence,
    # never a canonical proposal, while retaining the original source spelling.
    src = source('Portrait of Karel Čapek.')
    record = select([p], src)['caption_entities'][0]
    assert record['name'] == 'Karel\nČapek'
    assert record['context'] == 'Karel\nČapek'


@pytest.mark.parametrize('mode', ['single', 'sequential', 'page_parallel', 'document_parallel'])
@pytest.mark.parametrize('unresolved_name', [None, '', '   ', '\t\r\n', '\u00a0\u2003'])
def test_unresolved_predictions_preserve_existing_face_identities(tmp_path, mode, unresolved_name):
    from people_gator.engines.face_assignment import FaceAssignmentResult, BatchFaceAssignmentResult
    doc, _ = engine_document()
    faces = doc.page_layouts[0].regions[1:]
    identities = [f.face_metadata.page_identity.identity for f in faces]
    for i, identity in enumerate(identities):
        identity.name = f'Existing {i}' if i % 2 == 0 else None
        identity.peoplegator_id = f'app-{i}'
        identity.other_ids = {'authority': str(i)}
    before = [deepcopy(identity.to_dict()) for identity in identities]
    engine = make_engine(tmp_path, mode)

    def predict(data, images, response_model, interactions=None):
        if mode == 'single':
            positive = data['face_coordinates'][0] == 40
            name = f" {data['caption_text']} " if positive else unresolved_name
            return FaceAssignmentResult(name_in_text=data['caption_text'] if positive else None, name_normalized=name)
        return BatchFaceAssignmentResult(faces=[dict(id=f['id'], coordinates=f['coordinates'],
            name_in_text=data['caption_text'] if f['id'] else None,
            name_normalized=f" {data['caption_text']} " if f['id'] else unresolved_name) for f in reversed(data['faces'])])

    engine.llm_prompter = Mock(side_effect=predict)
    engine.llm_prompter.process.side_effect = predict
    engine.llm_prompter.process_parallel.side_effect = lambda data_list, images_list, response_model, interactions=None: [
        predict(d, i, response_model) for d, i in zip(data_list, images_list)]
    assert engine.process_document(doc) is doc
    assert [identity.name for identity in identities] == ['Existing 0', ' Caption A ', 'Existing 2', ' Caption B ']
    for i, (face, identity) in enumerate(zip(faces, identities)):
        assert face.face_metadata.page_identity.identity is identity
        if i % 2 == 0:
            assert identity.to_dict() == before[i]
        else:
            assert identity.peoplegator_id == before[i]['peoplegator_id']
            assert identity.other_ids == before[i]['other_ids']


@pytest.mark.parametrize('mode', [
    'single', 'single_page_parallel', 'single_document_parallel', 'sequential', 'page_parallel', 'document_parallel',
])
@pytest.mark.parametrize('sharing', ['wrapper', 'person', 'other_page', 'cluster'])
def test_face_proposal_leaves_other_owners_of_person_unchanged(tmp_path, mode, sharing):
    from people_gator.core.layout import PeopleGatorTextEntityCluster
    from people_gator.engines.face_assignment import FaceAssignmentResult, BatchFaceAssignmentResult

    doc, _ = engine_document()
    first_page, other_page = doc.page_layouts
    unresolved, assigned, _, _ = first_page.faces
    wrapper = unresolved.face_metadata.page_identity
    other_mention = other_page.text_entities[0]
    other_wrapper = other_mention.page_identity
    if sharing == 'cluster':
        person = deepcopy(other_wrapper.identity)
    elif sharing == 'other_page':
        person = other_wrapper.identity
    else:
        person = wrapper.identity
    person.name = 'Existing name'
    person.peoplegator_id = 'existing-app-id'
    person.other_ids = {'wikidata_id': 'Q42'}
    person.description = 'Existing description'
    wrapper.record_identifier = 'original face record'
    if sharing == 'wrapper':
        assigned.face_metadata.page_identity = wrapper
    else:
        assigned.face_metadata.page_identity.tag_id = 'person_001'
        assigned.face_metadata.page_identity.mods_id = 'MODS_PERSON_0001'
        assigned.face_metadata.page_identity.identity = person

    local_mention = first_page.text_entities[0]
    local_mention.page_identity = wrapper
    if sharing != 'cluster':
        other_wrapper.identity = person
    cluster = PeopleGatorTextEntityCluster([local_mention, other_mention], person)
    if sharing != 'other_page':
        doc.text_entity_clusters = [cluster]
    assigned_wrapper = assigned.face_metadata.page_identity
    before_wrapper = assigned_wrapper.to_dict()
    before = person.to_dict()

    engine = make_engine(tmp_path, mode)

    def predict(data, images, response_model, interactions=None):
        if data['caption_text'] != 'Caption A':
            return None
        if mode.startswith('single'):
            if data['face_coordinates'][0] != 40:
                return None
            return FaceAssignmentResult(name_in_text='New name', name_normalized='New name')
        return BatchFaceAssignmentResult(faces=[
            dict(id=entry['id'], coordinates=entry['coordinates'], name_in_text=None,
                 name_normalized='New name' if entry['id'] else None)
            for entry in data['faces']
        ])

    engine.llm_prompter = Mock(side_effect=predict)
    engine.llm_prompter.process.side_effect = predict
    engine.llm_prompter.process_parallel.side_effect = lambda data_list, images_list, response_model, interactions=None: [
        predict(data, images, response_model) for data, images in zip(data_list, images_list)]

    assert engine.process_document(doc) is doc

    result = assigned.face_metadata.page_identity
    assert (result is assigned_wrapper) is (sharing != 'wrapper')
    assert result.identity is not person
    assert result.identity.to_dict() == before | {'name': 'New name'}
    assert result.record_identifier == before_wrapper['record_identifier']
    assert result.used_ai_models == before_wrapper['used_ai_models']
    if sharing == 'wrapper':
        assert (result.tag_id, result.mods_id) == ('person_001', 'MODS_PERSON_0001')
    else:
        assert (result.tag_id, result.mods_id) == (before_wrapper['tag_id'], before_wrapper['mods_id'])
    assert unresolved.face_metadata.page_identity is local_mention.page_identity is wrapper
    assert other_mention.page_identity is other_wrapper
    if sharing != 'cluster':
        assert other_wrapper.identity is person
    if sharing in ('wrapper', 'person'):
        assert wrapper.identity is person
    if sharing != 'other_page':
        assert cluster.identity is person
    assert person.to_dict() == before


@pytest.mark.parametrize('mode', ['single', 'document_parallel'])
@pytest.mark.parametrize('sharing', ['wrapper', 'person'])
def test_successive_face_assignments_update_ownership_without_rescanning_document(tmp_path, monkeypatch, mode, sharing):
    from people_gator.core import layout
    from people_gator.engines.face_assignment import FaceAssignmentResult, BatchFaceAssignmentResult

    doc, _ = engine_document()
    first_page, other_page = doc.page_layouts
    first, second, _, _ = first_page.faces
    second_wrapper = second.face_metadata.page_identity
    original_person = second_wrapper.identity
    original_person.name = 'Original'
    original_person.peoplegator_id = 'original-app-id'
    if sharing == 'wrapper':
        first.face_metadata.page_identity = second_wrapper
    else:
        first.face_metadata.page_identity.identity = original_person
    first_wrapper = first.face_metadata.page_identity

    visits = Mock(wraps=layout._identity_occurrences)
    monkeypatch.setattr(layout, '_identity_occurrences', visits)
    engine = make_engine(tmp_path, mode)

    def predict(data, images, response_model, interactions=None):
        if data['caption_text'] != 'Caption A':
            return None
        if mode == 'single':
            name = 'Second' if data['face_coordinates'][0] == 40 else 'First'
            return FaceAssignmentResult(name_in_text=name, name_normalized=name)
        return BatchFaceAssignmentResult(faces=[
            dict(id=entry['id'], coordinates=entry['coordinates'], name_in_text=None,
                 name_normalized='Second' if entry['id'] else 'First')
            for entry in data['faces']
        ])

    engine.llm_prompter = Mock(side_effect=predict)
    engine.llm_prompter.process_parallel.side_effect = lambda data_list, images_list, response_model, interactions=None: [
        predict(data, images, response_model) for data, images in zip(data_list, images_list)]

    assert engine.process_document(doc) is doc

    result = first.face_metadata.page_identity
    assert (result is first_wrapper) is (sharing == 'person')
    assert result.identity is not original_person
    assert (result.identity.name, result.identity.peoplegator_id) == ('First', 'original-app-id')
    assert second.face_metadata.page_identity is second_wrapper
    assert second_wrapper.identity is original_person
    assert (original_person.name, original_person.peoplegator_id) == ('Second', 'original-app-id')
    pages_visited = [args[0] for args, _ in visits.call_args_list]
    assert pages_visited.count(other_page) == 1
    if sharing == 'person':
        # No wrapper allocation is needed in this case.
        assert pages_visited == [first_page, other_page]


def test_assigned_captions_sharing_one_ocr_line_select_only_their_characters():
    text = 'Image A: Alice Smith. Image B: Bob Jones.'
    p = page(line(text))
    mention(p, name='Alice Smith')
    mention(p, name='Bob Jones')
    for title, name in [('Image A: Alice Smith.', 'Alice Smith'), ('Image B: Bob Jones.', 'Bob Jones')]:
        result = select([p], source(title, [p.regions[0].lines[0]]))
        assert names(result['caption_entities']) == [name]
        assert all(result[key] == [] for key in ['surrounding_entities', 'page_entities'])


@pytest.mark.parametrize('title', [None, 'A paraphrased caption', 'Portrait: Alice.'])
def test_caption_lines_without_unique_character_association_use_fallback(title):
    p = page(line('Portrait: Alice. Portrait: Alice.'))
    mention(p, name='Alice')
    second = mention(p, name='Alice')
    start = p.regions[0].lines[0].transcription.rindex('Alice')
    second.spans[0] = (p.regions[0].lines[0], start, start + len('Alice'))
    result = select([p], source(title, [p.regions[0].lines[0]]))
    assert result['caption_entities'] == []
    assert names(result['surrounding_entities']) == ['Alice', 'Alice']
    assert result['page_entities'] == []


@pytest.mark.parametrize('kind', ['empty', 'foreign', 'stale', 'untranscribed', 'none'])
@pytest.mark.parametrize('repeated', [False, True])
def test_unusable_caption_lines_try_title_mapping_without_weakening_ambiguity(kind, repeated):
    p = page(line('Image A: Alice Smith.'), line('Image B: Bob Jones.', y=90))
    if repeated:
        p.regions[0].lines.append(line('Image A: Alice Smith.', y=100))
    refs = []
    if kind == 'foreign':
        refs = [line('Image A: Alice Smith.')]
    elif kind == 'stale':
        old = p.regions[0].lines[0]
        p.regions[0].lines[0] = line(old.transcription)
        refs = [old]
    elif kind == 'untranscribed':
        empty = line(None)
        p.regions[0].lines.append(empty)
        refs = [empty]
    mention(p, name='Alice Smith')
    mention(p, 1, name='Bob Jones')
    if repeated:
        mention(p, 2, name='Alice Smith')
    src = source('Image A: Alice Smith.', refs)
    if kind == 'none':
        src.graphical_metadata.caption_lines_metadata.lines = None
    result = select([p], src)
    assert names(result['caption_entities']) == ([] if repeated else ['Alice Smith'])
    if repeated:
        assert names(result['surrounding_entities']) == ['Alice Smith']
        assert names(result['page_entities']) == ['Bob Jones', 'Alice Smith']


def test_unusable_caption_lines_allow_safe_text_evidence_fallback():
    p = page(line('Alice Smith'))
    mention(p)
    assert names(select([p], source('Portrait of Alice Smith.', []))['caption_entities']) == ['Alice Smith']


def test_usable_caption_references_do_not_borrow_another_lines_title():
    p = page(line('Image A: Alice Smith.'), line('Image B: Bob Jones.', y=90))
    mention(p, name='Alice Smith')
    mention(p, 1, name='Bob Jones')
    result = select([p], source('Image B: Bob Jones.', [p.regions[0].lines[0]]))
    assert result['caption_entities'] == []
    assert names(result['page_entities']) == ['Bob Jones']


@pytest.mark.parametrize('mode', ['single', 'sequential', 'page_parallel', 'document_parallel'])
def test_noncontiguous_caption_lines_in_all_engine_modes(tmp_path, mode):
    from people_gator.core.layout import PeopleGatorTextEntityMention
    from people_gator.engines.face_assignment import FaceAssignmentResult, BatchFaceAssignmentResult
    doc, sources = engine_document()
    p = doc.page_layouts[0]
    first, last, article = p.regions[0].lines
    p.regions[0].lines = [first, article, last]
    p.lines_iterator = lambda: iter(p.regions[0].lines)
    multiline = PeopleGatorTextEntityMention('Caption A\nCaption B', 'Caption A\nCaption B',
                                             p.text_entities[0].spans + p.text_entities[1].spans)
    p.text_entities.append(multiline)
    for src in sources:
        src.graphical_metadata.title = 'Caption A Caption B'
        # Reference-list order/duplicates and foreign references cannot override OCR order.
        src.graphical_metadata.caption_lines_metadata = NS(lines=[last, first, first, line('Article')])
    before = [mention_fields(m) for m in p.text_entities]
    requests = []
    engine = make_engine(tmp_path, mode)

    def predict(data, images, response_model, interactions=None):
        requests.append(data)
        return FaceAssignmentResult(name_in_text=None, name_normalized=None) if mode == 'single' else BatchFaceAssignmentResult(faces=[])

    engine.llm_prompter = Mock(side_effect=predict)
    engine.llm_prompter.process.side_effect = predict
    engine.llm_prompter.process_parallel.side_effect = lambda data_list, images_list, response_model, interactions=None: [
        predict(d, i, response_model) for d, i in zip(data_list, images_list)]
    assert engine.process_document(doc) is doc
    assert len(requests) == (4 if mode == 'single' else 2)
    for data in requests:
        assert names(data['caption_entities']) == ['Caption A', 'Caption B', 'Caption A\nCaption B']
        assert data['caption_entities'][-1]['context'] == 'Caption A\nCaption B'
        assert data['surrounding_entities'] == data['page_entities'] == []
    assert [mention_fields(m) for m in p.text_entities] == before
    assert [ln.transcription for ln in p.regions[0].lines] == ['Caption A', 'Article', 'Caption B']


def test_noncontiguous_caption_reconstruction_keeps_repeated_title_ambiguous():
    p = page(line('Alice'), line('Article'), line('Bob'), line('Alice'), line('Bob'))
    for i in [0, 2, 3, 4]:
        mention(p, i)
    refs = [p.regions[0].lines[i] for i in [0, 2, 3, 4]]
    result = select([p], source('Alice Bob', refs))
    assert result['caption_entities'] == []
    assert names(result['surrounding_entities']) == ['Alice', 'Bob', 'Alice', 'Bob']
    assert result['page_entities'] == []


def test_foreign_line_mention_remains_page_evidence():
    p = page(line('Alice Smith'), line('Bob Jones'))
    mention(p)
    foreign = page(line('Bob Jones'))
    p.text_entities.append(mention(foreign))
    result = select([p])
    assert names(result['surrounding_entities']) == ['Alice Smith']
    assert names(result['page_entities']) == ['Bob Jones']
    assert result['page_entities'][0]['context'] == 'Bob Jones'


def test_caption_view_retains_region_reading_order_offsets_and_dehyphenation():
    from people_gator.core.layout import PeopleGatorTextEntityMention
    first = line('Left: Karel Ča-')
    last = line('pek. Image B: Bob Jones.')
    article = line('Ada Lovelace')
    p = page()
    # Layout order differs from OCR reading order.
    p.regions = [NS(id='end', category='text', lines=[last]),
                 NS(id='article', category='text', lines=[article]),
                 NS(id='start', category='text', lines=[first])]
    p.reading_order = {'start': 0, 'article': 1, 'end': 2}
    spans = [(first, 6, len(first.transcription)), (last, 0, 3)]
    m = PeopleGatorTextEntityMention('Karel Ča-\npek', 'Karel Ča-\npek', spans)
    bob_start = last.transcription.index('Bob Jones')
    bob = PeopleGatorTextEntityMention('Bob Jones', last.transcription,
                                       [(last, bob_start, bob_start + len('Bob Jones'))])
    p.text_entities = [m, bob]
    result = select([p], source('Karel Čapek.', [last, first, line(article.transcription)]))
    assert names(result['caption_entities']) == [m.name]
    assert result['caption_entities'][0]['context'] == m.context
    assert m.spans == spans
    assert [r.lines[0].transcription for r in p.regions] == [last.transcription, article.transcription, first.transcription]
