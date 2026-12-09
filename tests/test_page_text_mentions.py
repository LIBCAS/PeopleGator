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
                 'other_ids': {'wikidata_id': 'Q1'}, 'description': 'Czech writer and journalist',
                 'short_description': 'Writer'},
}


@pytest.fixture(autouse=True)
def processing_only(runtime_mode):
    if runtime_mode == 'client':
        pytest.skip('PAGE layout requires processing extras')


def test_identity_dictionary_without_optional_person_details():
    from people_gator.core.layout import PeopleGatorIdentity

    data = {'name': 'Jan Novák', 'peoplegator_id': None, 'other_ids': {'wikidata_id': 'Q1'}}
    identity = PeopleGatorIdentity.from_dict(data)
    assert identity.description is identity.short_description is None
    assert identity.first_name is identity.middle_names is identity.surname is None
    assert identity.birth_date is identity.death_date is None
    assert identity.to_dict() == data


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

    page = parse_layout(page_xml(include_face=True))
    region = page.regions[0]
    line1, line2, line3, _ = region.lines
    identity = PeopleGatorPageIdentity.from_dict(IDENTITY)
    page.text_entities = [
        PeopleGatorTextEntityMention('Jan Novák', 'discard detection context', [(line1, 2, 11)],
                                     identity),
        PeopleGatorTextEntityMention('Jan Novák', '', [(line1, 14, 23)]),
        # The source order intentionally differs from the serialized XML line order.
        PeopleGatorTextEntityMention(
            'Jan Novák', 'discard multiline context', [(line3, 7, 10), (line2, 0, 5)],
            page_identity=identity),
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
    assert first_mention.spans == [(line, 2, 11)]
    assert second_mention.spans == [(line, 14, 23)]
    assert first_mention.page_identity.to_dict() == IDENTITY
    assert second_mention.page_identity is None
    assert multiline.page_identity.to_dict() == IDENTITY
    lines = reloaded.regions[0].lines
    assert multiline.spans == [(lines[2], 7, 10), (lines[1], 0, 5)]
    assert all(mention.context == '' for mention in reloaded.text_entities)
    face, = reloaded.faces
    assert first_mention.page_identity is multiline.page_identity is face.face_metadata.page_identity
    assert face.source_region.id == 'photo'
    assert face.source_region.graphical_metadata.description == 'A photograph'
    assert face.face_metadata.to_dict() == annotated_page.faces[0].face_metadata.to_dict()
    assert line_customs(serialized_page(reloaded)) == [first, second, third, fourth]

    reloaded.text_entities.remove(first_mention)
    second_mention.name = 'Jan'
    second_mention.spans[0] = (line, 14, 17)
    first, *_ = line_customs(serialized_page(reloaded))
    assert len(first['text_entities']) == 1
    edited = first['text_entities'][0]
    assert (edited['name'], edited['start'], edited['end']) == ('Jan', 14, 17)
    assert {key: value for key, value in first.items() if key != 'text_entities'} == native_customs[0]

    reloaded.text_entities.remove(second_mention)
    assert line_customs(serialized_page(reloaded))[0] == native_customs[0]


def test_structured_identity_round_trips_in_page_mentions_and_faces(annotated_page):
    from people_gator.core.layout import PeopleGatorIdentity

    expected = dict(IDENTITY['identity'], first_name='Jan', middle_names='Antonín Josef',
                    surname='Novák', birth_date='1875-03', death_date='1942-06-20')
    person = PeopleGatorIdentity.from_dict(expected)
    first, _, multiline = annotated_page.text_entities
    face, = annotated_page.faces
    first.page_identity.identity = person
    face.face_metadata.page_identity.identity = person
    assert multiline.page_identity.identity is person
    assert person.to_dict() == expected

    output = serialized_page(annotated_page)
    for custom in line_customs(output)[:3]:
        fragment = custom['text_entities'][0]
        assert fragment['page_identity'] == dict(IDENTITY, identity=expected)

    reloaded = parse_layout(output)
    first, _, multiline = reloaded.text_entities
    face, = reloaded.faces
    for wrapper in (first.page_identity, multiline.page_identity, face.face_metadata.page_identity):
        assert wrapper.to_dict() == dict(IDENTITY, identity=expected)
        assert wrapper.identity.first_name == 'Jan'
        assert wrapper.identity.middle_names == 'Antonín Josef'
        assert wrapper.identity.surname == 'Novák'
        assert wrapper.identity.birth_date == '1875-03'
        assert wrapper.identity.death_date == '1942-06-20'
    lines = reloaded.regions[0].lines
    assert multiline.spans == [(lines[2], 7, 10), (lines[1], 0, 5)]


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
    assert first.spans[0][0] is second.spans[0][0] is existing_lines['l1']
    (first_part, _, _), (second_part, _, _) = multiline.validated_spans(page)
    assert first_part is existing_lines['l3']
    assert second_part is existing_lines['l2']


def test_invalid_source_mappings_are_skipped_as_whole_occurrences(annotated_page, caplog):
    from copy import copy
    from people_gator.core.layout import PeopleGatorTextEntityMention

    good, bad_offsets, multiline = annotated_page.text_entities
    first, (last_line, start, end) = multiline.spans
    line = bad_offsets.spans[0][0]
    bad_offsets.spans = [(line, 14, 99)]
    foreign = PeopleGatorTextEntityMention('Jan Novák', '', [first, (copy(last_line), start, end)])
    invalid_type = PeopleGatorTextEntityMention('Jan Novák', '', [(line, 14.0, 23)])
    annotated_page.text_entities = [good, bad_offsets, foreign, invalid_type]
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
def test_malformed_span_warns_and_other_occurrences_export(annotated_page, bad_span, caplog):
    valid, malformed, _ = annotated_page.text_entities
    line = malformed.spans[0][0]
    malformed.spans[0] = (line, *bad_span) if isinstance(bad_span, tuple) else bad_span
    with caplog.at_level(logging.WARNING):
        output = serialized_page(annotated_page)

    assert [entry['start'] for entry in line_customs(output)[0]['text_entities']] == [valid.spans[0][1]]
    assert len(parse_layout(output).text_entities) == 2
    assert caplog.text.count('invalid source mapping') == 1


@pytest.mark.parametrize('part_count, missing_part', [(2, 1), (3, 0), (3, 1), (3, 2)])
def test_missing_fragment_omits_entire_occurrence(annotated_page, part_count, missing_part, caplog):
    _, single, multipart = annotated_page.text_entities
    if part_count == 3:
        multipart.spans.extend(single.spans)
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
    assert [mention.spans[0][1:] for mention in reloaded.text_entities] == [(2, 11), (14, 23)]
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
    assert [mention.spans[0][1:] for mention in reloaded.text_entities] == [(2, 11), (14, 23)]
    assert caplog.text.count('could not load complete text mention') == 1


@pytest.mark.parametrize('field_path, value', [
    ((), []), (('tag_id',), None), (('mods_id',), 3),
    (('mods_uuid',), []), (('record_identifier',), {}), (('creation_date_time',), 1),
    (('used_ai_models',), []), (('confidence',), '0.5'), (('confidence',), True),
    (('identity',), []), (('identity', 'name'), 9), (('identity', 'peoplegator_id'), []),
    (('identity', 'other_ids'), []), (('identity', 'other_ids'), {'wikidata_id': 1}),
    (('identity', 'description'), 1), (('identity', 'short_description'), ['Writer']),
    (('identity', 'middle_names'), ['Antonín']), (('identity', 'birth_date'), 1875),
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
    assert [[(start, end) for _, start, end in mention.spans]
            for mention in document.text_entities] == [[(14, 23)], [(7, 10), (0, 5)]]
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

    assert [[(start, end) for _, start, end in mention.spans]
            for mention in reloaded.text_entities] == [[(14, 23)], [(7, 10), (0, 5)]]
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
    unresolved['page_identity'] = {'tag_id': 'local', 'mods_id': 'other-mods', 'identity': {},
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


def test_page_2013_restores_shared_face_wrappers(annotated_page):
    from copy import copy, deepcopy
    from pero_ocr.core.layout import PAGEVersion

    face, = annotated_page.faces
    other = copy(face)
    other.id = 'face_2'
    other.face_metadata = deepcopy(face.face_metadata)
    other.face_metadata.tag_id = 'face_2'
    other.face_metadata.mods_id = 'MODS_FACE_0002'
    other.face_metadata.page_identity.tag_id = 'person_002'
    other.face_metadata.page_identity.mods_id = 'MODS_PERSON_0002'
    annotated_page.regions.append(other)

    restored = parse_layout(serialized_page(annotated_page, version=PAGEVersion.PAGE_2013_07_15))

    first, second = restored.faces
    assert first.face_metadata.page_identity is second.face_metadata.page_identity
    assert first.face_metadata.page_identity.to_dict() == face.face_metadata.page_identity.to_dict()
    assert first.source_region is second.source_region
    assert restored.text_entities == []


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


def test_document_reload_derives_multiline_addresses_from_page_position_and_id(annotated_page, tmp_path, caplog):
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
    cluster = doc.text_entity_clusters[0]
    assert all(mention.page_identity.identity is cluster.identity for mention in cluster.text_entities)

    for index, page in enumerate(doc.page_layouts):
        multiline = next(mention for mention in page.text_entities if len(mention.spans) == 2)
        assert multiline.spans == [(page.regions[0].lines[2], 7, 10), (page.regions[0].lines[1], 0, 5)]
        assert multiline.validated_spans(page) == multiline.spans
        wrong_page = doc.page_layouts[1 - index]
        page.text_entities.append(PeopleGatorTextEntityMention(
            'Wrong page', '', [(wrong_page.regions[0].lines[2], 7, 10)]))
    with caplog.at_level(logging.WARNING):
        doc.to_pagexml(str(output))
    assert caplog.text.count('invalid source mapping') == 2
    for page_id in ('p0', 'p1'):
        reloaded = parse_layout(etree.parse(output / f'{page_id}.xml').getroot())
        assert len(reloaded.text_entities) == 3
        assert any(len(mention.spans) == 2 for mention in reloaded.text_entities)


@pytest.mark.parametrize('changed', [
    {'name': 'Different canonical name'}, {'description': 'Different description'},
    {'other_ids': {'wikidata_id': 'Q2'}},
    {'first_name': 'Jan'}, {'middle_names': 'Antonín Josef'}, {'surname': 'Novák'},
    {'birth_date': '1875-03'}, {'death_date': '1942-06-20'},
])
def test_document_reload_keeps_inconsistent_linked_snapshots(annotated_page, tmp_path, caplog, changed):
    from lxml import etree
    from people_gator.core.layout import PeopleGatorDocument, PeopleGatorIdentity

    output = tmp_path / 'output'
    output.mkdir()
    original_identity = annotated_page.text_entities[0].page_identity.identity
    before = original_identity.to_dict()
    after = before | changed
    for page_id, values in [('p0', before), ('p1', after)]:
        for mention in annotated_page.text_entities:
            if mention.page_identity is not None:
                mention.page_identity.identity = PeopleGatorIdentity.from_dict(values)
        root = serialized_page(annotated_page)
        root.find('pc:Page', NS).set('imageFilename', f'{page_id}.jpg')
        etree.ElementTree(root).write(tmp_path / f'{page_id}.xml', encoding='utf-8')

    with caplog.at_level(logging.WARNING):
        document = PeopleGatorDocument(page_xmls_dir=str(tmp_path))
    cluster, = document.text_entity_clusters
    assert cluster.identity is None
    assert len(cluster.text_entities) == 4
    assert [member.page_identity.identity.to_dict() for member in cluster.text_entities] == [before, before, after, after]
    assert 'inconsistent linked snapshots' in caplog.text
    document.to_pagexml(str(output))
    for page_id, expected in [('p0', before), ('p1', after)]:
        layout = parse_layout(etree.parse(output / f'{page_id}.xml').getroot())
        assert [m.page_identity.identity.to_dict() for m in layout.text_entities if m.page_identity] == [expected] * 2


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
    expected_spans = [[(line.id, start, end) for line, start, end in mention.validated_spans(page)]
                      for page in doc.page_layouts for mention in page.text_entities]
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
    restored_spans = []
    for page in restored.page_layouts:
        for mention in page.text_entities:
            sources = mention.validated_spans(page)
            assert len(sources) == len(mention.spans)
            for line, _, _ in sources:
                assert line is next(candidate for candidate in page.lines_iterator() if candidate.id == line.id)
            restored_spans.append([(line.id, start, end) for line, start, end in sources])
    assert restored_spans == expected_spans


@pytest.mark.parametrize('outcome', ['confirmed', 'lookup_failure', 'missing_field', 'authority_conflict'])
def test_app_processing_refreshes_loaded_clusters_before_engines(
        annotated_page, tmp_path, outcome, caplog):
    from configparser import ConfigParser
    from unittest.mock import Mock, call

    from lxml import etree

    from people_gator.core.document_parser import DocumentParser
    from people_gator.core.layout import PeopleGatorDocument, PeopleGatorPageIdentity

    xml_dir = tmp_path / 'xml'
    xml_dir.mkdir()
    output_dir = tmp_path / 'output'
    output_dir.mkdir()
    first, _, multiline = annotated_page.text_entities
    multiline.page_identity = PeopleGatorPageIdentity.from_dict(first.page_identity.to_dict())
    multiline.page_identity.identity.peoplegator_id = '4b9e646a-8e72-4399-8f25-d77f5782ecd2'
    first_id = first.page_identity.identity.peoplegator_id
    second_id = multiline.page_identity.identity.peoplegator_id
    for page_id, name in [('p0', 'First snapshot'), ('p1', 'Second snapshot')]:
        identity = first.page_identity.identity
        identity.name = name
        identity.other_ids = {'wikidata_id': 'Q1' if page_id == 'p0' else 'Q2',
                              'nlcr_authority_id': 'old'}
        if page_id == 'p0':
            identity.other_ids['viaf'] = '123'
        elif outcome == 'authority_conflict':
            identity.other_ids['viaf'] = '456'
        root = serialized_page(annotated_page)
        root.find('pc:Page', NS).set('imageFilename', f'{page_id}.jpg')
        etree.ElementTree(root).write(xml_dir / f'{page_id}.xml', encoding='utf-8')

    document = PeopleGatorDocument(page_xmls_dir=str(xml_dir))
    conflicting, consistent = document.text_entity_clusters
    shared = consistent.identity
    face_wrapper = document.faces[0].face_metadata.page_identity
    face_wrapper.identity = shared
    before = [member.page_identity for member in conflicting.text_entities]
    snapshots = [wrapper.identity for wrapper in before]
    original_spans = [tuple(member.spans) for member in conflicting.text_entities]
    original_people = [person.to_dict() for person in snapshots]
    assert conflicting.identity is None
    assert [person.name for person in snapshots] == ['First snapshot', 'Second snapshot']

    def detail(entity_id):
        if entity_id == first_id and outcome == 'lookup_failure':
            raise ConnectionError('private response')
        response = dict(entity_id=entity_id, entity_type='person', name='Confirmed ' + entity_id,
                        description='Current details', short_description='Current summary',
                        wikidata_id='Q42', nlcr_authority_id=None, first_name='Jan',
                        middle_names='Josef', surname='Novák', birth_date='1875-03-15', death_date=None)
        if entity_id == first_id and outcome == 'missing_field':
            del response['nlcr_authority_id']
        return response

    parser = DocumentParser(ConfigParser(), 'cpu', str(tmp_path))
    parser.db_api_service = Mock()
    parser.db_api_service.get_person_info.side_effect = detail

    def observe(current):
        assert current is document
        assert consistent.identity is shared and face_wrapper.identity is shared
        assert all(m.page_identity.identity is shared for m in consistent.text_entities)
        assert face_wrapper.identity.name == 'Confirmed ' + second_id
        assert (shared.first_name, shared.middle_names, shared.surname) == ('Jan', 'Josef', 'Novák')
        assert (shared.birth_date, shared.death_date) == ('1875-03-15', None)
        if outcome != 'confirmed':
            assert conflicting.identity is None
            assert all(wrapper.identity is person for wrapper, person in zip(before, snapshots, strict=True))
            assert [person.to_dict() for person in snapshots] == original_people
        else:
            assert conflicting.identity.name == 'Confirmed ' + first_id
            assert conflicting.identity.description == 'Current details'
            assert conflicting.identity.other_ids == {'wikidata_id': 'Q42', 'viaf': '123'}
            assert all(wrapper.identity is conflicting.identity for wrapper in before)
        return current

    engine = Mock()
    engine.process_document.side_effect = observe
    parser.engines = [engine]
    with caplog.at_level(logging.WARNING):
        assert parser.process_document(document) is document
    engine.process_document.assert_called_once_with(document)
    assert [member.page_identity for member in conflicting.text_entities] == before
    assert [tuple(member.spans) for member in conflicting.text_entities] == original_spans
    assert ('refresh failed' in caplog.text) == (outcome in {'lookup_failure', 'missing_field'})
    assert ('distribution deferred due to conflicting authority IDs' in caplog.text) == (outcome == 'authority_conflict')
    assert 'private response' not in caplog.text

    document.to_pagexml(str(output_dir))
    assert parser.db_api_service.get_person_info.call_args_list == [call(first_id), call(second_id)]
    assert sorted(p.name for p in output_dir.iterdir()) == ['p0.xml', 'p1.xml']


def test_offline_cluster_rebuild_preserves_explicit_face_member_identity(annotated_page):
    from people_gator.core.layout import PeopleGatorDocument, PeopleGatorPageIdentity

    first, _, multiline = annotated_page.text_entities
    multiline.page_identity = PeopleGatorPageIdentity.from_dict(first.page_identity.to_dict())
    portrait = annotated_page.faces[0]
    face_wrapper = portrait.face_metadata.page_identity
    face_wrapper.identity = multiline.page_identity.identity
    original_wrapper = multiline.page_identity
    doc = PeopleGatorDocument(page_layouts=[annotated_page])

    doc.build_text_entity_clusters()

    cluster, = doc.text_entity_clusters
    assert cluster.text_entities == [first, multiline]
    assert cluster.identity is first.page_identity.identity
    assert multiline.page_identity is original_wrapper and original_wrapper.identity is cluster.identity
    assert portrait.face_metadata.page_identity is face_wrapper and face_wrapper.identity is cluster.identity


def test_page_load_keeps_conflicting_face_and_mention_snapshots(annotated_page, caplog):
    from copy import deepcopy

    original = annotated_page.text_entities[0].page_identity
    conflicting = deepcopy(original.identity)
    conflicting.description = 'Different confirmed description'
    annotated_page.faces[0].face_metadata.page_identity.identity = conflicting

    reloaded = parse_layout(serialized_page(annotated_page))

    face_wrapper = reloaded.faces[0].face_metadata.page_identity
    first, _, multiline = reloaded.text_entities
    assert face_wrapper.identity.to_dict() == conflicting.to_dict()
    assert first.page_identity.identity.to_dict() == original.identity.to_dict()
    assert first.page_identity is not face_wrapper
    assert multiline.page_identity is not face_wrapper
    assert multiline.page_identity is not first.page_identity
    assert 'inconsistent linked snapshots' in caplog.text


def test_detaching_mentions_does_not_clear_a_shared_face_link(annotated_page):
    from people_gator.core.layout import PeopleGatorDocument

    page = parse_layout(serialized_page(annotated_page))
    doc = PeopleGatorDocument(page_layouts=[page])
    first, unresolved, multiline = page.text_entities
    wrapper = page.faces[0].face_metadata.page_identity
    assert first.page_identity is multiline.page_identity is wrapper
    before = wrapper.to_dict()

    doc.build_text_entity_clusters(drop_mentions_identities=True)

    cluster, = doc.text_entity_clusters
    assert cluster.text_entities == [first, multiline]
    assert cluster.identity is wrapper.identity
    assert wrapper.to_dict() == before
    assert first.page_identity.identity is multiline.page_identity.identity is None
    assert unresolved.page_identity is None
    assert len({wrapper.tag_id, first.page_identity.tag_id, multiline.page_identity.tag_id}) == 3
    assert len({wrapper.mods_id, first.page_identity.mods_id, multiline.page_identity.mods_id}) == 3


def test_detaching_shared_text_wrappers_allows_independent_distribution(annotated_page):
    from people_gator.core.layout import (
        PeopleGatorDocument, PeopleGatorIdentity, PeopleGatorTextEntityCluster,
    )

    annotated_page.regions.remove(annotated_page.faces[0])
    page = parse_layout(serialized_page(annotated_page))
    doc = PeopleGatorDocument(page_layouts=[page])
    first, unresolved, multiline = page.text_entities
    wrapper = first.page_identity
    assert multiline.page_identity is wrapper
    before = wrapper.to_dict()

    doc.build_text_entity_clusters(drop_mentions_identities=True)

    cluster, = doc.text_entity_clusters
    assert cluster.text_entities == [first, multiline]
    assert cluster.identity.to_dict() == before['identity']
    assert multiline.page_identity is wrapper
    assert first.page_identity is not wrapper
    assert first.page_identity.identity is multiline.page_identity.identity is None
    assert unresolved.page_identity is None
    assert first.page_identity.to_dict() == before | {
        'tag_id': 'person_text_001', 'mods_id': 'MODS_PERSON_TEXT_0001', 'identity': None,
    }
    assert wrapper.to_dict() == before | {'identity': None}

    first_cluster = PeopleGatorTextEntityCluster([first], PeopleGatorIdentity('First', 'first-app-id'))
    second_cluster = PeopleGatorTextEntityCluster([multiline], PeopleGatorIdentity('Second', 'second-app-id'))
    doc.text_entity_clusters = [first_cluster, second_cluster]

    assert doc.distribute_text_entity_identities([first_cluster])
    assert first.page_identity.identity is first_cluster.identity
    assert multiline.page_identity.identity is None
    assert doc.distribute_text_entity_identities([second_cluster])
    assert first.page_identity.identity is first_cluster.identity
    assert multiline.page_identity.identity is second_cluster.identity


def test_refresh_shares_same_app_person_across_separate_clusters(annotated_page, tmp_path):
    from configparser import ConfigParser
    from unittest.mock import Mock

    from people_gator.core.document_parser import DocumentParser
    from people_gator.core.layout import (
        PeopleGatorDocument, PeopleGatorIdentity, PeopleGatorPageIdentity, PeopleGatorTextEntityCluster,
    )

    first, _, multiline = annotated_page.text_entities
    first_wrapper = first.page_identity
    multiline.page_identity = PeopleGatorPageIdentity.from_dict(first_wrapper.to_dict())
    second_wrapper = multiline.page_identity
    entity_id = first_wrapper.identity.peoplegator_id
    original = PeopleGatorIdentity('First cluster', entity_id, {'viaf': '123'})
    later = PeopleGatorIdentity('Second cluster', entity_id, {'isni': '456'})
    clusters = [PeopleGatorTextEntityCluster([first], original), PeopleGatorTextEntityCluster([multiline], later)]
    portrait = annotated_page.faces[0]
    face_wrapper = portrait.face_metadata.page_identity
    face_wrapper.identity = second_wrapper.identity
    doc = PeopleGatorDocument(page_layouts=[annotated_page], text_entity_clusters=clusters)
    parser = DocumentParser(ConfigParser(), 'cpu', str(tmp_path))
    parser.db_api_service = Mock()
    parser.db_api_service.get_person_info.return_value = {
        'entity_id': entity_id, 'entity_type': 'person', 'name': 'Confirmed name',
        'description': 'Confirmed details', 'short_description': 'Confirmed summary',
        'wikidata_id': 'Q42', 'nlcr_authority_id': None,
        'first_name': 'Jan', 'middle_names': None, 'surname': 'Novák', 'birth_date': '1875', 'death_date': '1938-01',
    }

    parser.process_document(doc)

    assert doc.text_entity_clusters == clusters
    assert [cluster.text_entities for cluster in clusters] == [[first], [multiline]]
    assert all(cluster.identity is original for cluster in clusters)
    assert first.page_identity is first_wrapper and multiline.page_identity is second_wrapper
    assert first_wrapper.identity is second_wrapper.identity is original
    assert portrait.face_metadata.page_identity is face_wrapper and face_wrapper.identity is original
    assert original.other_ids == {'wikidata_id': 'Q42', 'viaf': '123', 'isni': '456'}
    assert original.description == 'Confirmed details'
    parser.db_api_service.get_person_info.assert_called_once_with(entity_id)
    output = serialized_page(annotated_page)
    assert [entry['page_identity']['identity']
            for custom in line_customs(output) for entry in custom.get('text_entities', [])
            if entry['page_identity'] is not None] == [original.to_dict()] * 3
