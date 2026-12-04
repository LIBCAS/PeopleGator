import json
import logging
import os

import pytest


NAMESPACE = 'http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15'
NS = {'pc': NAMESPACE}
LINE_TEXT = '😀 Jan Novák & Jan Novák'
ORIGINAL_CUSTOM = {'heights': [7.123, 2.678], 'category': 'caption',
                   'ocr': {'reviewed': True, 'labels': ['a&b', None]}}
IDENTITY = {
    'tag_id': 'person_1', 'mods_id': 'MODS_PERSON_1', 'mods_uuid': 'mods-uuid',
    'record_identifier': 'record-id', 'used_ai_models': {'model.entity-matching': 'test'},
    'creation_date_time': '2026-10-19T12:00:00+00:00', 'confidence': 0.9,
    'identity': {'name': 'Jan Novák', 'peoplegator_id': 'ed8bae46-adff-4c10-81d7-2b03c210cc3e',
                 'other_ids': {'wikidata': 'Q1'}},
}


@pytest.fixture(autouse=True)
def processing_only(runtime_mode):
    if runtime_mode == 'client':
        pytest.skip('PAGE layout requires processing extras')


def page_xml(image='p1.jpg', include_face=False):
    from lxml import etree

    root = etree.Element(f'{{{NAMESPACE}}}PcGts', nsmap={None: NAMESPACE})
    page = etree.SubElement(root, 'Page', imageFilename=image, imageWidth='200', imageHeight='100')
    region = etree.SubElement(page, 'TextRegion', id='r1')
    etree.SubElement(region, 'Coords', points='2,2 198,2 198,98 2,98')
    texts = [LINE_TEXT, 'Novák yesterday.', 'He met Jan', 'No names.']
    customs = [json.dumps(ORIGINAL_CUSTOM), None, None, json.dumps(ORIGINAL_CUSTOM)]
    for i, (text, custom) in enumerate(zip(texts, customs), start=1):
        line = etree.SubElement(region, 'TextLine', id=f'l{i}')
        if custom is not None:
            line.set('custom', custom)
        y = 20 * i
        etree.SubElement(line, 'Coords', points=f'4,{y-10} 196,{y-10} 196,{y+5} 4,{y+5}')
        etree.SubElement(line, 'Baseline', points=f'4,{y} 196,{y}')
        etree.SubElement(etree.SubElement(line, 'TextEquiv'), 'Unicode').text = text
    if include_face:
        from test_annotated_page_export import face_xml

        photo = etree.SubElement(page, 'ImageRegion', id='photo', custom=json.dumps({
            'category': 'Photograph', 'detection_confidence': 0.85,
            'metadata': {'tag_id': 'photo_tag', 'mods_id': 'MODS_PHOTO',
                         'description': 'A photograph', 'creation_date_time': IDENTITY['creation_date_time']},
        }))
        etree.SubElement(photo, 'Coords', points='0,0 31,0 31,31 0,31')
        face = etree.fromstring(face_xml('face_1', IDENTITY['identity']['peoplegator_id'], 'Jan Novák'))
        custom = json.loads(face.get('custom'))
        custom['metadata']['creation_date_time'] = IDENTITY['creation_date_time']
        custom['metadata']['page_identity'] = IDENTITY
        face.set('custom', json.dumps(custom))
        page.append(face)
    return etree.fromstring(etree.tostring(root))


def parse_layout(root):
    from lxml import etree
    from people_gator.core.layout import PeopleGatorPageLayout

    page = PeopleGatorPageLayout()
    page.from_pagexml_string(etree.tostring(root, encoding='unicode'))
    return page


def serialized_page(page, **options):
    from lxml import etree

    return etree.fromstring(page.to_pagexml_string(**options).encode())


def line_elements(root):
    return root.findall('.//pc:TextLine', NS)


def line_customs(root):
    return [json.loads(line.get('custom', '{}')) for line in line_elements(root)]


@pytest.fixture
def annotated_page():
    from people_gator.core.layout import PeopleGatorPageIdentity, PeopleGatorTextEntityMention
    from people_gator.text import SourceLine, SourceSpan

    page = parse_layout(page_xml(include_face=True))
    region = page.regions[0]
    line1, line2, line3, _ = region.lines
    identity = PeopleGatorPageIdentity.from_dict(IDENTITY)
    page.text_entities = [
        PeopleGatorTextEntityMention('Jan Novák', 'discard detection context', line1, (2, 11),
                                     identity, proposed_name='discard proposal', description='discard description'),
        PeopleGatorTextEntityMention('Jan Novák', '', line1, (14, 23)),
        # The source order intentionally differs from the serialized XML line order.
        PeopleGatorTextEntityMention(
            'Jan Novák', 'discard multiline context', page_identity=identity, source_spans=(
                SourceSpan(SourceLine(0, page.id, 0, region.id, 2, line3.id), 7, 10),
                SourceSpan(SourceLine(0, page.id, 0, region.id, 1, line2.id), 0, 5),
            )),
    ]
    return page


@pytest.mark.parametrize('validate_id', [False, True])
def test_page_mentions_extend_native_custom_and_round_trip(annotated_page, validate_id):
    from lxml import etree
    from pero_ocr.core.layout import PageLayout

    native_xml = PageLayout.to_pagexml_string(annotated_page, validate_id=validate_id)
    native = etree.fromstring(native_xml.encode())
    native_customs = line_customs(native)
    output = serialized_page(annotated_page, validate_id=validate_id)
    assert etree.QName(output).namespace == NAMESPACE
    source = page_xml(include_face=True)
    for before, after in zip(line_elements(source), line_elements(output), strict=True):
        assert after.get('id') == ('id_' if validate_id else '') + before.get('id')
        for child in ('Coords', 'Baseline'):
            assert after.find(f'pc:{child}', NS).attrib == before.find(f'pc:{child}', NS).attrib
        assert after.findtext('pc:TextEquiv/pc:Unicode', namespaces=NS) == before.findtext(
            'pc:TextEquiv/pc:Unicode', namespaces=NS)

    first, second, third, fourth = line_customs(output)
    assert [
        {key: value for key, value in custom.items() if key != 'text_entities'}
        for custom in (first, second, third, fourth)
    ] == native_customs
    assert first['heights'] != ORIGINAL_CUSTOM['heights']
    assert 'ocr' not in first
    assert line_elements(output)[3].get('custom') == line_elements(native)[3].get('custom')
    linked, unresolved = first['text_entities']
    assert linked == {'mention_id': linked['mention_id'], 'type': 'person', 'name': 'Jan Novák',
                      'start': 2, 'end': 11, 'page_identity': IDENTITY}
    assert unresolved == {'mention_id': unresolved['mention_id'], 'type': 'person', 'name': 'Jan Novák',
                          'start': 14, 'end': 23, 'page_identity': None}
    part1, part0 = second['text_entities'][0], third['text_entities'][0]
    assert len({linked['mention_id'], unresolved['mention_id'], part0['mention_id']}) == 3
    assert part0 == {'mention_id': part0['mention_id'], 'type': 'person', 'name': 'Jan Novák',
                     'start': 7, 'end': 10, 'part': 0, 'part_count': 2, 'page_identity': IDENTITY}
    assert part1 == dict(part0, start=0, end=5, part=1)

    reloaded = parse_layout(output)
    first_mention, second_mention, multiline = reloaded.text_entities
    line = reloaded.regions[0].lines[0]
    assert first_mention is not second_mention
    assert first_mention.line is second_mention.line is line
    assert first_mention.span == (2, 11)
    assert second_mention.span == (14, 23)
    assert first_mention.page_identity.to_dict() == IDENTITY
    assert second_mention.page_identity is None
    assert multiline.page_identity.to_dict() == IDENTITY
    assert [(span.source.line_index, span.start, span.end)
            for span in multiline.source_spans] == [(2, 7, 10), (1, 0, 5)]
    assert all(mention.text == '' and mention.proposed_name is None and mention.description is None
               for mention in reloaded.text_entities)
    face, = reloaded.faces
    assert face.source_region.id == 'photo'
    assert face.source_region.graphical_metadata.description == 'A photograph'
    assert face.face_metadata.to_dict() == annotated_page.faces[0].face_metadata.to_dict()
    assert line_customs(serialized_page(reloaded)) == [first, second, third, fourth]

    reloaded.text_entities.remove(first_mention)
    second_mention.name = 'Jan'
    second_mention.span = (14, 17)
    first, *_ = line_customs(serialized_page(reloaded))
    assert len(first['text_entities']) == 1
    edited = first['text_entities'][0]
    assert (edited['name'], edited['start'], edited['end']) == ('Jan', 14, 17)
    assert {key: value for key, value in first.items() if key != 'text_entities'} == native_customs[0]

    reloaded.text_entities.remove(second_mention)
    assert line_customs(serialized_page(reloaded))[0] == native_customs[0]


def test_page_output_validates_against_official_2019_schema(annotated_page):
    from lxml import etree

    path = os.environ.get('PAGE_2019_XSD')
    if not path:
        pytest.skip('Set PAGE_2019_XSD to the official 2019 pagecontent.xsd')
    schema = etree.XMLSchema(etree.parse(path))
    schema.assertValid(serialized_page(annotated_page))


@pytest.mark.parametrize('raw', ['broken {', 'heights_v2:[7,2]'])
def test_native_readable_malformed_custom_warns_during_import(raw, caplog):
    from lxml import etree
    from pero_ocr.core.layout import PageLayout

    root = page_xml()
    line_elements(root)[0].set('custom', raw)
    native = PageLayout()
    native.from_pagexml_string(etree.tostring(root, encoding='unicode'))
    with caplog.at_level(logging.WARNING):
        page = parse_layout(root)
    assert not page.text_entities
    assert page.regions[0].lines[0].metadata == native.regions[0].lines[0].metadata
    native_output = etree.fromstring(native.to_pagexml_string().encode())
    assert line_elements(serialized_page(page))[0].get('custom') == line_elements(native_output)[0].get('custom')
    assert caplog.text.count('malformed or non-object custom metadata') == 1


@pytest.mark.parametrize('raw', ['broken {', 'null', '[1, 2]'])
def test_malformed_emitted_custom_is_unchanged_and_omits_whole_mention(annotated_page, raw, caplog):
    def supply_malformed_output(layout, page):
        page.find("TextRegion/TextLine[@id='l3']").set('custom', raw)

    annotated_page.to_pagexml_regions_ended += supply_malformed_output
    with caplog.at_level(logging.WARNING):
        output = serialized_page(annotated_page)

    first, second, third, _ = line_elements(output)
    assert len(json.loads(first.get('custom'))['text_entities']) == 2
    assert 'text_entities' not in json.loads(second.get('custom'))
    assert third.get('custom') == raw
    assert 'PAGE output line l3 has malformed or non-object custom metadata' in caplog.text


def test_writer_changes_only_the_mention_member_of_emitted_custom(annotated_page):
    annotated_page.text_entities = annotated_page.text_entities[:1]
    unrelated = {'ocr': {'reviewed': True}, 'heights': [9.123, 3.456]}
    untouched = '{  "heights": [7.0, 2.0] }'

    def supply_output_attributes(layout, page):
        lines = page.findall('TextRegion/TextLine')
        del lines[0].attrib['custom']
        lines[1].set('custom', json.dumps(dict(unrelated, text_entities=[{'mention_id': 'old'}])))
        lines[2].set('custom', untouched)
        del lines[3].attrib['custom']

    annotated_page.to_pagexml_regions_ended += supply_output_attributes
    first, second, third, fourth = line_elements(serialized_page(annotated_page))
    first_custom = json.loads(first.get('custom'))
    assert set(first_custom) == {'text_entities'}
    assert len(first_custom['text_entities']) == 1
    assert json.loads(second.get('custom')) == unrelated
    assert third.get('custom') == untouched
    assert fourth.get('custom') is None


def test_native_writer_failure_propagates(annotated_page):
    from pero_ocr.core.layout import PageLayout

    annotated_page.regions[0].lines[0].heights = 5
    with pytest.raises(TypeError) as native:
        PageLayout.to_pagexml_string(annotated_page)
    with pytest.raises(TypeError) as peoplegator:
        annotated_page.to_pagexml_string()
    assert str(peoplegator.value) == str(native.value)


@pytest.mark.parametrize('raw, error_type', [
    ('null', AttributeError), ('[1, 2]', AttributeError), ('heights_v2:bad', json.JSONDecodeError),
])
def test_native_custom_parse_failures_propagate(raw, error_type):
    from lxml import etree
    from pero_ocr.core.layout import PageLayout

    root = page_xml()
    line_elements(root)[0].set('custom', raw)
    with pytest.raises(error_type) as native:
        PageLayout().from_pagexml_string(etree.tostring(root, encoding='unicode'))
    with pytest.raises(error_type) as peoplegator:
        parse_layout(root)
    assert str(peoplegator.value) == str(native.value)


def test_post_load_callback_matches_existing_regions_and_lines_by_id(annotated_page):
    from lxml import etree
    from people_gator.core.layout import PeopleGatorPageLayout, pagexml_load_text_entities

    source = serialized_page(annotated_page)
    first_region = source.find('pc:Page/pc:TextRegion', NS)
    second_region = etree.Element(f'{{{NAMESPACE}}}TextRegion', id='r2')
    etree.SubElement(second_region, f'{{{NAMESPACE}}}Coords',
                     points=first_region.find('pc:Coords', NS).get('points'))
    first_region.addnext(second_region)
    _, _, third_line, fourth_line = line_elements(source)
    second_region.extend([third_line, fourth_line])
    third_custom = json.loads(third_line.get('custom'))
    third_custom.update(heights=[9.123, 3.456], review='confirmed')
    third_line.set('custom', json.dumps(third_custom))
    fourth_line.set('custom', 'broken {')
    original_xml = etree.tostring(source)

    page = PeopleGatorPageLayout()
    existing_lines = {}
    original_page_metadata = page.metadata.copy()
    original_line_metadata = {}

    def reverse_layout(layout, page_tree):
        assert etree.tostring(page_tree) == original_xml
        assert layout.metadata == original_page_metadata
        assert not layout.text_entities
        assert layout.faces[0].source_region.id == 'photo'
        r1, r2 = layout.regions[:2]
        layout.regions[:2] = [r2, r1]
        for region in (r1, r2):
            region.lines.reverse()
            for line in region.lines:
                line.metadata['processing'] = {'reviewed': True}
                existing_lines[line.id] = line
                original_line_metadata[line.id] = line.metadata.copy()

    def verify_original_xml(layout, page_tree):
        assert etree.tostring(page_tree) == original_xml
        assert layout.metadata == original_page_metadata
        assert {line_id: line.metadata for line_id, line in existing_lines.items()} == original_line_metadata

    page.from_pagexml_ended -= pagexml_load_text_entities
    page.from_pagexml_ended += reverse_layout
    page.from_pagexml_ended += pagexml_load_text_entities
    page.from_pagexml_ended += verify_original_xml
    page.from_pagexml_string(original_xml.decode('utf-8'))

    first, second, multiline = page.text_entities
    assert first.line is second.line is existing_lines['l1']
    (_, first_part), (_, second_part) = multiline.resolve_sources(page, 0)
    assert first_part is existing_lines['l3']
    assert second_part is existing_lines['l2']


def test_invalid_source_mappings_are_skipped_as_whole_occurrences(annotated_page, caplog):
    from dataclasses import replace
    from people_gator.core.layout import PeopleGatorTextEntityMention

    good, legacy, multiline = annotated_page.text_entities
    first, last = multiline.source_spans
    legacy.span = (14, 99)
    stale = PeopleGatorTextEntityMention(
        'Jan Novák', '', source_spans=(first, replace(last, source=replace(last.source, line_id='missing'))))
    invalid_type = PeopleGatorTextEntityMention('Jan Novák', '', legacy.line, (14.0, 23))
    annotated_page.text_entities = [good, legacy, stale, invalid_type]
    with caplog.at_level(logging.WARNING):
        first, second, third, _ = line_customs(serialized_page(annotated_page))
    assert len(first['text_entities']) == 1
    assert 'text_entities' not in second and 'text_entities' not in third
    assert caplog.text.count('invalid source mapping') == 3


def test_invalid_import_fragment_does_not_restore_partial_mention(annotated_page, caplog):
    output = serialized_page(annotated_page)
    line = line_elements(output)[2]
    custom = json.loads(line.get('custom'))
    custom['text_entities'][0]['end'] = 999
    line.set('custom', json.dumps(custom))
    with caplog.at_level(logging.WARNING):
        reloaded = parse_layout(output)
    assert len(reloaded.text_entities) == 2
    assert 'could not load complete text mention' in caplog.text


@pytest.mark.parametrize('bad_span', [(14,), (14, 23, 24), 14, (True, 11), ('14', 23)])
def test_malformed_legacy_span_warns_and_other_occurrences_export(annotated_page, bad_span, caplog):
    valid, malformed, _ = annotated_page.text_entities
    malformed.span = bad_span
    with caplog.at_level(logging.WARNING):
        output = serialized_page(annotated_page)

    assert [entry['start'] for entry in line_customs(output)[0]['text_entities']] == [valid.span[0]]
    assert len(parse_layout(output).text_entities) == 2
    assert caplog.text.count('invalid source mapping') == 1


@pytest.mark.parametrize('part_count, missing_part', [(2, 1), (3, 0), (3, 1), (3, 2)])
def test_missing_fragment_omits_entire_occurrence(annotated_page, part_count, missing_part, caplog):
    _, single, multipart = annotated_page.text_entities
    if part_count == 3:
        third, = single.resolve_sources(annotated_page, 0)
        multipart.source_spans += (third[0],)
    output = serialized_page(annotated_page)
    lines = line_elements(output)
    for line, custom in zip(lines, line_customs(output), strict=True):
        if 'text_entities' in custom:
            custom['text_entities'] = [
                entry for entry in custom['text_entities'] if entry.get('part') != missing_part
            ]
            line.set('custom', json.dumps(custom))

    with caplog.at_level(logging.WARNING):
        reloaded = parse_layout(output)
    assert [mention.span for mention in reloaded.text_entities] == [(2, 11), (14, 23)]
    assert caplog.text.count('could not load complete text mention') == 1


@pytest.mark.parametrize('field, value', [
    ('part_count', None), ('part_count', 1), ('part_count', 3),
    ('part_count', 2.0), ('part_count', True), ('part_count', '2'),
    ('part', None), ('part', 1), ('part', -1), ('part', 2),
    ('part', 0.0), ('part', False), ('part', '0'),
])
def test_invalid_multipart_fields_omit_entire_occurrence(annotated_page, field, value, caplog):
    output = serialized_page(annotated_page)
    # Part zero occurs later in XML order. Mutating it leaves the first declaration valid.
    line = line_elements(output)[2]
    custom = json.loads(line.get('custom'))
    entry = custom['text_entities'][0]
    if value is None:
        del entry[field]
    else:
        entry[field] = value
    line.set('custom', json.dumps(custom))

    with caplog.at_level(logging.WARNING):
        reloaded = parse_layout(output)
    assert [mention.span for mention in reloaded.text_entities] == [(2, 11), (14, 23)]
    assert caplog.text.count('could not load complete text mention') == 1


@pytest.mark.parametrize('field_path, value', [
    ((), []), (('tag_id',), None), (('mods_id',), 3),
    (('mods_uuid',), []), (('record_identifier',), {}), (('creation_date_time',), 1),
    (('used_ai_models',), []), (('confidence',), '0.5'), (('confidence',), True),
    (('identity',), []), (('identity', 'name'), 9), (('identity', 'peoplegator_id'), []),
    (('identity', 'other_ids'), []), (('identity', 'other_ids'), {'wikidata': 1}),
])
def test_invalid_page_identity_is_skipped_during_document_load(annotated_page, field_path, value, tmp_path, caplog):
    from lxml import etree
    from people_gator.core.layout import PeopleGatorDocument

    output = serialized_page(annotated_page)
    line = line_elements(output)[0]
    custom = json.loads(line.get('custom'))
    fields = ('page_identity', *field_path)
    entry = custom['text_entities'][0]
    for field in fields[:-1]:
        entry = entry[field]
    entry[fields[-1]] = value
    line.set('custom', json.dumps(custom))
    etree.ElementTree(output).write(tmp_path / 'p1.xml', encoding='utf-8')

    with caplog.at_level(logging.WARNING):
        document = PeopleGatorDocument(page_xmls_dir=str(tmp_path))
    assert [mention.span for mention in document.text_entities] == [(14, 23), None]
    assert caplog.text.count('could not load complete text mention') == 1


@pytest.mark.parametrize('missing_field', ['mention_id', 'tag_id', 'mods_id', 'identity'])
def test_missing_required_mention_field_warns_without_interrupting_import(annotated_page, missing_field, caplog):
    output = serialized_page(annotated_page)
    line = line_elements(output)[0]
    custom = json.loads(line.get('custom'))
    entry = custom['text_entities'][0]
    if missing_field == 'mention_id':
        del entry['mention_id']
        warning = 'invalid text mention identifier'
    else:
        del entry['page_identity'][missing_field]
        warning = 'could not load complete text mention'
    line.set('custom', json.dumps(custom))

    with caplog.at_level(logging.WARNING):
        reloaded = parse_layout(output)

    assert [mention.span for mention in reloaded.text_entities] == [(14, 23), None]
    assert caplog.text.count(warning) == 1


def test_page_identity_import_preserves_typed_values_and_optional_defaults(annotated_page):
    output = serialized_page(annotated_page)
    line = line_elements(output)[0]
    custom = json.loads(line.get('custom'))
    expected = {
        'tag_id': '', 'mods_id': 'mods', 'mods_uuid': 'arbitrary text',
        'record_identifier': 'record', 'creation_date_time': 'as written',
        'used_ai_models': {'example': {'version': 3}}, 'confidence': 2,
        'identity': {'name': None, 'peoplegator_id': 'not a UUID', 'other_ids': {'other': 'any value'}},
    }
    linked, unresolved = custom['text_entities']
    linked['page_identity'] = expected
    unresolved['page_identity'] = {'tag_id': 'local', 'mods_id': 'mods', 'identity': {},
                                   'record_identifier': None, 'used_ai_models': None}
    line.set('custom', json.dumps(custom))

    imported, defaulted, _ = parse_layout(output).text_entities
    assert imported.page_identity.to_dict() == expected
    defaulted_data = defaulted.page_identity.to_dict()
    assert defaulted_data['mods_uuid'] and defaulted_data['record_identifier']
    assert defaulted_data['creation_date_time']
    assert defaulted_data['used_ai_models'] == {}
    assert defaulted_data['confidence'] is None
    assert defaulted_data['identity'] == {'name': None, 'peoplegator_id': None, 'other_ids': None}


def test_old_and_empty_page_are_readable_without_annotations():
    root = page_xml()
    old = parse_layout(root)
    assert not old.text_entities
    assert len(old.regions[0].lines) == 4
    assert all('text_entities' not in custom for custom in line_customs(serialized_page(old)))
    root.find('pc:Page', NS).remove(root.find('pc:Page/pc:TextRegion', NS))
    empty = parse_layout(root)
    assert empty.regions == empty.text_entities == []
    assert line_elements(serialized_page(empty)) == []


def test_document_reload_rebases_multiline_spans_to_page_position_and_id(annotated_page, tmp_path, caplog):
    from dataclasses import replace
    from lxml import etree
    from people_gator.core.layout import PeopleGatorDocument, PeopleGatorTextEntityMention

    output = tmp_path / 'output'
    output.mkdir()
    root = serialized_page(annotated_page)
    for page_id in ('p0', 'p1'):
        root.find('pc:Page', NS).set('imageFilename', f'{page_id}.jpg')
        etree.ElementTree(root).write(tmp_path / f'{page_id}.xml', encoding='utf-8')
    metadata = tmp_path / 'metadata.json'
    metadata.write_text('{"page_order": ["p1", "p0"]}', encoding='utf-8')
    doc = PeopleGatorDocument(page_xmls_dir=str(tmp_path), metadata_path=metadata)
    assert [page.id for page in doc.page_layouts] == ['p1', 'p0']
    assert doc.page_order == ['p1', 'p0']
    assert doc.text_entity_clusters[0].text_entities == [
        mention for page in doc.page_layouts for mention in page.text_entities if mention.page_identity]

    for index, page in enumerate(doc.page_layouts):
        multiline = next(mention for mention in page.text_entities if mention.source_spans)
        assert {(span.source.page_index, span.source.page_id)
                for span in multiline.source_spans} == {(index, page.id)}
        assert len(multiline.resolve_sources(page, index)) == 2
        wrong_page = tuple(replace(span, source=replace(span.source, page_index=1 - index))
                           for span in multiline.source_spans)
        page.text_entities.append(PeopleGatorTextEntityMention('Wrong page', '', source_spans=wrong_page))
    with caplog.at_level(logging.WARNING):
        doc.to_pagexml(str(output))
    assert caplog.text.count('invalid source mapping') == 2
    for page_id in ('p0', 'p1'):
        reloaded = parse_layout(etree.parse(output / f'{page_id}.xml').getroot())
        assert len(reloaded.text_entities) == 3
        assert any(mention.source_spans for mention in reloaded.text_entities)


@pytest.mark.parametrize('legacy', [False, True])
def test_checkpoint_resume_keeps_page_order_and_loaded_sources(annotated_page, tmp_path, legacy):
    from configparser import ConfigParser
    from lxml import etree

    from people_gator.core.checkpoints import save_checkpoint
    from people_gator.core.document_parser import DocumentParser
    from people_gator.core.layout import PeopleGatorDocument

    xml_dir = tmp_path / 'xml'
    xml_dir.mkdir()
    root = serialized_page(annotated_page)
    for stem, page_id in [('a', 'first-file'), ('z', 'last-file')]:
        root.find('pc:Page', NS).set('imageFilename', f'{page_id}.jpg')
        etree.ElementTree(root).write(xml_dir / f'{stem}.xml', encoding='utf-8')
    metadata = tmp_path / 'metadata.json'
    metadata.write_text('{"page_order": ["z", "a"]}', encoding='utf-8')
    doc = PeopleGatorDocument(page_xmls_dir=xml_dir, metadata_path=metadata)
    expected_spans = [mention.source_spans for mention in doc.text_entities]
    if legacy:
        del doc.page_order

    checkpoint = tmp_path / 'checkpoint'
    save_checkpoint(checkpoint, doc, {'next_step': 0})
    metadata.unlink()
    xml_dir.rename(tmp_path / 'unavailable-xml')

    parser = DocumentParser(ConfigParser(), 'cpu', str(tmp_path))
    restored = parser.process_document(None, resume_from_checkpoint=checkpoint)
    if not legacy:
        assert restored.page_order == ['z', 'a']
    assert [page.id for page in restored.page_layouts] == ['last-file', 'first-file']
    assert [mention.source_spans for mention in restored.text_entities] == expected_spans
    for index, page in enumerate(restored.page_layouts):
        assert {span.source.page_index for mention in page.text_entities for span in mention.source_spans} == {index}


def test_page_round_trip_keeps_structured_identity_in_faces_and_mention_fragments(annotated_page):
    attributes = dict(first_name='Jan', middle_names='Josef Matěj', surname='Novák',
                      birth_date='1875-03-12', death_date='1945-06-14')
    for identity in (annotated_page.text_entities[0].page_identity.identity,
                     annotated_page.faces[0].face_metadata.page_identity.identity):
        identity.first_name = 'Jan'
        identity.middle_names = 'Josef Matěj'
        identity.surname = 'Novák'
        identity.birth_date = '1875-03-12'
        identity.death_date = '1945-06-14'
    output = serialized_page(annotated_page)
    for custom in line_customs(output)[1:3]:
        identity = custom['text_entities'][0]['page_identity']['identity']
        assert identity == dict(IDENTITY['identity'], **attributes)
    restored = parse_layout(output)
    assert restored.text_entities[0].page_identity.identity.to_dict() == dict(IDENTITY["identity"], **attributes)
    assert restored.text_entities[1].page_identity is None
    assert restored.text_entities[2].page_identity.identity.to_dict() == dict(IDENTITY["identity"], **attributes)
    assert restored.faces[0].face_metadata.page_identity.identity.to_dict() == dict(IDENTITY["identity"], **attributes)


def test_person_models_initialize_structured_instance_attributes():
    from people_gator.core.layout import PeopleGatorIdentity, PeopleGatorTextEntityCluster, PeopleGatorTextEntityMention

    unknown = dict(first_name=None, middle_names=None, surname=None, birth_date=None, death_date=None)
    identity = PeopleGatorIdentity('Jan Novák', None)
    assert unknown.items() <= vars(identity).items()
    attributes = dict(unknown, first_name='Jan', middle_names='Josef Matěj', surname='Novák', birth_date='1875-03-12')
    identity = PeopleGatorIdentity('Jan Novák', None, **attributes)
    assert attributes.items() <= vars(identity).items()
    assert attributes.items() <= vars(PeopleGatorIdentity.from_dict(identity.to_dict())).items()

    mention = PeopleGatorTextEntityMention('Jan Novák', 'Jan Novák')
    cluster = PeopleGatorTextEntityCluster([mention])
    assert vars(mention)['person_attributes'] is None
    assert vars(cluster)['person_attributes'] is None
    evidence = {'birth_date': '1875-03-12'}
    mention = PeopleGatorTextEntityMention('Jan Novák', 'Jan Novák', person_attributes=evidence)
    cluster = PeopleGatorTextEntityCluster([mention], person_attributes=evidence.copy())
    assert vars(mention)['person_attributes'] == vars(cluster)['person_attributes'] == evidence
