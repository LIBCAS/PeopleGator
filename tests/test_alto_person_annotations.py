import logging

import pytest


ALTO = 'http://www.loc.gov/standards/alto/ns-v4#'
MODS = 'http://www.loc.gov/mods/v3'
PG = 'https://orbis.lib.cas.cz/ns/people-gator'
NS = {'alto': ALTO, 'mods': MODS, 'pg': PG}


@pytest.mark.parametrize('preserve_source', [False, True], ids=['generated', 'source'])
def test_alto_person_annotations(runtime_mode, tmp_path, caplog, preserve_source):
    if runtime_mode == 'client':
        pytest.skip('ALTO output requires processing extras')

    import numpy as np
    from lxml import etree
    from pero_ocr.core.layout import ALTOVersion, RegionLayout, TextLine
    from anno_page.core.layout import AnnoPagePageLayout, AnnoPageRegionLayout
    from anno_page.core.metadata import GraphicalObjectMetadata
    from people_gator.core.layout import (
        PeopleGatorDocument, PeopleGatorPageLayout, PeopleGatorTextEntityMention,
    )
    from test_entity_matching import face, identity, page_identity

    page = PeopleGatorPageLayout('p1', (100, 100))
    region = RegionLayout('region', [(0, 0), (100, 0), (100, 70), (0, 70)])
    page.regions.append(region)
    for index, transcription in enumerate(('Od  Karla\tČapka.', 'Marie  Nová-', 'ková přišla.', 'Bez výstupu')):
        y = 20 * index
        line = TextLine(id=f'text{index}', transcription=transcription,
                        baseline=np.array([[0, y + 8], [90, y + 8]]), heights=[8, 2],
                        polygon=np.array([[0, y], [90, y], [90, y + 10], [0, y + 10]]))
        region.lines.append(line)
    first, second, third, missing = region.lines
    missing.transcription_confidence = -1
    photo_metadata = GraphicalObjectMetadata('photo', 'MODS_PHOTO', creation_date_time='2026-01-01T00:00:00Z')
    photo = AnnoPageRegionLayout('source_photo', np.array([(0, 0), (50, 0), (50, 50), (0, 50)]),
                                 category='Photograph', graphical_metadata=photo_metadata)
    page.regions.append(photo)

    source_dir = tmp_path / 'source'
    source_dir.mkdir()
    source_path = source_dir / 'p1.xml'
    native_page = AnnoPagePageLayout(page.id, page.page_size)
    native_page.regions = page.regions
    native_page.to_altoxml(str(source_path), version=ALTOVersion.ALTO_v4_4)
    native = etree.parse(str(source_path))
    if preserve_source:
        native.find('.//alto:String[@CONTENT="Karla"]', NS).set('TAGREFS', 'photo')
        native.find('.//alto:String[@CONTENT="Karla"]', NS).set('WC', '0.97')
        native.write(source_path, encoding='utf-8')
        page = PeopleGatorPageLayout()
        page.from_altoxml(str(source_path))
        region, photo = page.regions
        first, second, third = region.lines
        region.lines.append(missing)

    canonical = identity('Čapek, Karel', 'app-mixed')
    canonical.birth_date = '1890-01-09'
    linked_face = face(page, canonical, source=photo, suffix='linked')
    shared = linked_face.face_metadata.page_identity
    face(page, canonical, source=photo, suffix='second').face_metadata.page_identity = shared
    unnamed = face(page, identity(None, 'app-face-only'), suffix='unnamed')
    face(page, identity('Provisional'), source=photo, suffix='unresolved')
    no_wrapper = face(page, suffix='no_wrapper')
    no_wrapper.face_metadata.page_identity = None
    text_only = page_identity(identity('Čapek, Karel', 'app-text-only'), suffix='text_only')
    invalid = page_identity(identity(entity_id='app-invalid'), suffix='invalid')

    karla_start = first.transcription.index('Karla')
    capka_start = first.transcription.index('Čapka')
    capka_end = len(first.transcription) - 1
    page.text_entities.extend([
        PeopleGatorTextEntityMention('Karla Čapka', '', [(first, karla_start, capka_end)], shared),
        PeopleGatorTextEntityMention('Čapka', '', [(first, capka_start, capka_end)], shared),
        PeopleGatorTextEntityMention('Karla', '', [(first, karla_start, karla_start + len('Karla'))], text_only),
        PeopleGatorTextEntityMention('Marie Nováková', '', [(second, 0, len(second.transcription)), (third, 0, 4)], text_only),
        PeopleGatorTextEntityMention('Od', '', [(first, 0, 2)], page_identity(identity(), suffix='unlinked')),
        PeopleGatorTextEntityMention('Od Bez', '', [(first, 0, 2), (missing, 0, 3)], invalid),
        PeopleGatorTextEntityMention('přišla', '', [(third, 5, 50)], invalid),
    ])

    document = PeopleGatorDocument(page_layouts=[page])
    if preserve_source:
        document.alto_xmls_dir = str(source_dir)
    output = tmp_path / 'out'
    output.mkdir()
    with caplog.at_level(logging.WARNING, logger='people_gator.core.layout'):
        document.to_altoxml(str(output))
    assert caplog.messages.count('ALTO p1: skipping text mention with invalid source mapping') == 2

    tree = etree.parse(str(output / 'p1.xml'))
    assert tree.getroot().tag == f'{{{ALTO}}}alto'
    persons = {element.get('ID'): element for element in tree.findall('alto:Tags/alto:NamedEntityTag', NS)}
    unnamed_wrapper = unnamed.face_metadata.page_identity
    assert len(tree.findall('alto:Tags/alto:NamedEntityTag', NS)) == len(persons) == 3
    assert set(persons) == {shared.tag_id, text_only.tag_id, unnamed_wrapper.tag_id}
    for wrapper in (shared, text_only, unnamed_wrapper):
        element = persons[wrapper.tag_id]
        assert element.get('LABEL') == 'person'
        mods = element.find('alto:XmlData/mods:mods', NS)
        assert mods.get('ID') == wrapper.mods_id
        assert mods.findtext('mods:name/mods:nameIdentifier[@type="peoplegator"]', namespaces=NS) == (
            f'uuid:{wrapper.identity.peoplegator_id}')
    assert persons[shared.tag_id].get('DESCRIPTION') == 'Čapek, Karel, 1890-'
    assert persons[text_only.tag_id].get('DESCRIPTION') == 'Čapek, Karel'
    assert persons[unnamed_wrapper.tag_id].get('DESCRIPTION') is None

    blocks = tree.findall('.//alto:ComposedBlock[@TYPE="Face"]', NS)
    assert [block.get('TAGREFS') for block in blocks] == [
        f'{shared.tag_id} face_linked', f'{shared.tag_id} face_second',
        f'{unnamed_wrapper.tag_id} face_unnamed', 'face_unresolved', 'face_no_wrapper',
    ]
    assert len(set(tree.xpath('//@ID'))) == len(tree.xpath('//@ID'))
    tags = tree.findall('alto:Tags/alto:LayoutTag[@LABEL="face"]', NS)
    assert [tag.get('DESCRIPTION') for tag in tags] == ['Čapek, Karel'] * 2 + [None] * 3
    for tag in tags:
        assert tag.get('TYPE') == 'Structural'
        mods = tag.find('alto:XmlData/mods:mods', NS)
        assert mods.findtext('mods:physicalDescription/mods:extent', namespaces=NS) == '20x20'
        assert mods.find('mods:recordInfo', NS) is not None
        name = tag.get('DESCRIPTION')
        titles = mods.findall('mods:titleInfo', NS)
        if name is None:
            assert titles == []
        else:
            title, = titles
            assert title.attrib == {'supplied': 'yes'}
            assert title.findtext('mods:title', namespaces=NS) == name
        points = tag.findall('alto:XmlData/pg:people-gator/pg:key-points/pg:points', NS)
        assert [point.get('key') for point in points] == [
            'left-eye', 'right-eye', 'nose', 'left-mouth-corner', 'right-mouth-corner',
        ]
        assert all((point.get('x'), point.get('y'), point.get('unit')) == ('10.00', '10.00', 'pixels')
                   for point in points)
    assert tree.xpath('//mods:relatedItem[@otherType="info"]/@IDREF', namespaces=NS) == [
        shared.mods_id, shared.mods_id, unnamed_wrapper.mods_id,
    ]
    for suffix in ('linked', 'second', 'unresolved'):
        assert tree.xpath(f'//mods:mods[@ID="MODS_FACE_{suffix}"]/mods:relatedItem[@type="host"]/@IDREF',
                          namespaces=NS) == ['MODS_PHOTO']
    assert tree.xpath('//mods:relatedItem[@type="constituent"] | //@PROCESSINGREFS', namespaces=NS) == []

    strings = tree.findall('.//alto:String', NS)
    assert [(string.get('CONTENT'), string.get('TAGREFS')) for string in strings] == [
        ('Od', None),
        ('Karla', ('photo ' if preserve_source else '') + f'{shared.tag_id} {text_only.tag_id}'),
        ('Čapka.', shared.tag_id),
        ('Marie', text_only.tag_id),
        ('Nová-', text_only.tag_id),
        ('ková', text_only.tag_id),
        ('přišla.', None),
    ]
    assert [string.get('SUBS_TYPE') for string in strings[4:6]] == ['HypPart1', 'HypPart2']
    for actual, expected in zip(strings, native.findall('.//alto:String', NS), strict=True):
        assert {k: v for k, v in actual.attrib.items() if k != 'TAGREFS'} == {
            k: v for k, v in expected.attrib.items() if k != 'TAGREFS'
        }
    assert etree.tostring(tree.find('alto:Tags/alto:LayoutTag[@ID="photo"]', NS), with_tail=False) == etree.tostring(
        native.find('alto:Tags/alto:LayoutTag[@ID="photo"]', NS), with_tail=False)


def test_alto_version_reaches_both_writers(runtime_mode, tmp_path, monkeypatch):
    if runtime_mode == 'client':
        pytest.skip('ALTO output requires processing extras')

    from unittest.mock import Mock
    from pero_ocr.core.layout import ALTOVersion
    from people_gator.core import layout

    page = layout.PeopleGatorPageLayout('p1', (100, 100))
    document = layout.PeopleGatorDocument(page_layouts=[page])
    selected = ALTOVersion.ALTO_v2_x
    generated = Mock()
    monkeypatch.setattr(page, 'to_altoxml', generated)
    document.to_altoxml(str(tmp_path), alto_version=selected)
    generated.assert_called_once_with(str(tmp_path / 'p1.xml'), version=selected)

    source = tmp_path / 'source'
    source.mkdir()
    (source / 'p1.xml').write_text(f'<alto xmlns="{ALTO}"/>', encoding='utf-8')
    document.alto_xmls_dir = str(source)
    enrich = Mock(side_effect=lambda page_layout, alto, version: alto)
    monkeypatch.setattr(layout, 'add_page_layout_to_alto', enrich)
    document.to_altoxml(str(tmp_path), alto_version=selected)
    actual_page, root, version = enrich.call_args.args
    assert actual_page is page and root.tag == f'{{{ALTO}}}alto' and version is selected


def test_alto_adds_tags_before_native_reading_order(runtime_mode, tmp_path):
    if runtime_mode == 'client':
        pytest.skip('ALTO output requires processing extras')

    from lxml import etree
    from people_gator.core.layout import PeopleGatorDocument, PeopleGatorPageLayout, PeopleGatorTextEntityMention
    from test_entity_matching import identity, page_identity

    source = tmp_path / 'source'
    source.mkdir()
    original = source / 'p1.xml'
    original.write_text(f"""
<alto xmlns="{ALTO}" SCHEMAVERSION="4.4">
  <Description><MeasurementUnit>pixel</MeasurementUnit></Description>
  <Styles><TextStyle ID="style" FONTSIZE="12"/></Styles>
  <ReadingOrder>
    <OrderedGroup ID="order"><ElementRef ID="entry" REF="block"/></OrderedGroup>
  </ReadingOrder>
  <Layout><Page ID="id_p1" PHYSICAL_IMG_NR="1" WIDTH="30" HEIGHT="20">
    <PrintSpace HPOS="1" VPOS="1" WIDTH="20" HEIGHT="10">
      <TextBlock ID="block" HPOS="1" VPOS="1" WIDTH="20" HEIGHT="10" STYLEREFS="style">
        <TextLine ID="line" HPOS="1" VPOS="1" WIDTH="20" HEIGHT="10">
          <String CONTENT="Čapek"/>
        </TextLine>
      </TextBlock>
    </PrintSpace>
  </Page></Layout>
</alto>
""", encoding='utf-8')
    page = PeopleGatorPageLayout()
    page.from_altoxml(str(original))
    line, = page.regions[0].lines
    wrapper = page_identity(identity(entity_id='linked'))
    page.text_entities.append(PeopleGatorTextEntityMention('Čapek', '', [(line, 0, 5)], wrapper))
    document = PeopleGatorDocument(page_layouts=[page])
    document.alto_xmls_dir = str(source)
    document.to_altoxml(str(tmp_path))

    tree = etree.parse(str(tmp_path / 'p1.xml'))
    assert [etree.QName(element).localname for element in tree.getroot()] == [
        'Description', 'Styles', 'Tags', 'ReadingOrder', 'Layout',
    ]
    assert tree.find('alto:Description/alto:Processing', NS) is not None
    assert tree.find('alto:Tags/alto:NamedEntityTag/alto:XmlData/mods:mods', NS).get('ID') == wrapper.mods_id
    string = tree.find('.//alto:String', NS)
    assert string.attrib == {'CONTENT': 'Čapek', 'TAGREFS': wrapper.tag_id}

    parser = etree.XMLParser(remove_blank_text=True)
    source_tree = etree.parse(str(original), parser)
    enriched_tree = etree.parse(str(tmp_path / 'p1.xml'), parser)
    del enriched_tree.find('.//alto:String', NS).attrib['TAGREFS']
    for name in ('Styles', 'ReadingOrder', 'Layout'):
        assert etree.tostring(enriched_tree.find(f'alto:{name}', NS), with_tail=False) == etree.tostring(
            source_tree.find(f'alto:{name}', NS), with_tail=False)


def test_alto_enrichment_reserves_all_source_ids(runtime_mode, tmp_path):
    if runtime_mode == 'client':
        pytest.skip('ALTO output requires processing extras')

    from lxml import etree
    from people_gator.core.layout import PeopleGatorDocument, PeopleGatorPageLayout, PeopleGatorTextEntityMention
    from test_entity_matching import face, identity, page_identity

    source = tmp_path / 'source'
    source.mkdir()
    original = source / 'p1.xml'
    original.write_text(f"""
<alto xmlns="{ALTO}" xmlns:mods="{MODS}" SCHEMAVERSION="4.4">
  <Description><MeasurementUnit>pixel</MeasurementUnit></Description>
  <Tags>
    <OtherTag ID="PeopleGator" LABEL="source"/>
    <OtherTag ID="face_001" LABEL="existing face ID"/>
    <OtherTag ID="person_text_001" LABEL="existing text identity ID"/>
    <OtherTag ID="person_001" LABEL="existing tag"/>
    <OtherTag ID="person_002" LABEL="existing tag"/>
    <NamedEntityTag ID="person_004" LABEL="unrelated person">
      <XmlData><mods:mods ID="MODS_PERSON_0001"><mods:name><mods:namePart>Someone else</mods:namePart>
      </mods:name></mods:mods></XmlData>
    </NamedEntityTag>
    <OtherTag ID="id_p1_GE0002" LABEL="existing graphical ID">
      <XmlData>
        <mods:mods ID="MODS_PERSON_0002"/><mods:mods ID="MODS_PERSON_0004"/>
        <mods:mods ID="MODS_FACE_0001"/><mods:mods ID="id_p1_CB0004"/>
      </XmlData>
    </OtherTag>
  </Tags>
  <Layout><Page ID="id_p1" PHYSICAL_IMG_NR="1" WIDTH="100" HEIGHT="100">
    <PrintSpace HPOS="0" VPOS="0" WIDTH="100" HEIGHT="100">
      <TextBlock ID="id_p1_CB0001" HPOS="0" VPOS="0" WIDTH="100" HEIGHT="20">
        <TextLine ID="id_p1_GE0001" HPOS="0" VPOS="0" WIDTH="100" HEIGHT="20">
          <String ID="id_p1_CB0002" CONTENT="Karel" TAGREFS="person_001"/>
          <String CONTENT="Marie" TAGREFS="person_004"/>
          <String CONTENT="Adam"/>
        </TextLine>
      </TextBlock>
    </PrintSpace>
  </Page></Layout>
</alto>
""", encoding='utf-8')
    page = PeopleGatorPageLayout()
    page.from_altoxml(str(original))
    line, = page.regions[0].lines
    person = identity('Karel', 'shared-app')
    first = face(page, person, suffix='001').face_metadata
    second = face(page, person, suffix='002').face_metadata
    first.mods_id = 'MODS_FACE_0001'
    second.mods_id = 'MODS_FACE_0002'
    shared = first.page_identity
    shared.mods_id = 'MODS_PERSON_0001'
    second.page_identity = shared
    text_only = page_identity(identity('Marie', 'text-app'), suffix='text_001')
    text_only.mods_id = 'MODS_PERSON_TEXT_0001'
    mods_collision = page_identity(identity('Adam', 'adam-app'), suffix='text_003')
    mods_collision.mods_id = 'MODS_PERSON_0004'
    page.text_entities.extend([
        PeopleGatorTextEntityMention('Karel', '', [(line, 0, 5)], shared),
        PeopleGatorTextEntityMention('Marie', '', [(line, 6, 11)], text_only),
        PeopleGatorTextEntityMention('Adam', '', [(line, 12, 16)], mods_collision),
    ])
    records = (first, second, shared, text_only, mods_collision)
    original_record_ids = [(record.tag_id, record.mods_id) for record in records]
    document = PeopleGatorDocument(page_layouts=[page])
    document.alto_xmls_dir = str(source)
    document.to_altoxml(str(tmp_path))

    parser = etree.XMLParser(remove_blank_text=True)
    before = etree.parse(str(original), parser)
    tree = etree.parse(str(tmp_path / 'p1.xml'), parser)
    all_ids = tree.xpath('//@ID')
    assert set(before.xpath('//@ID')) <= set(all_ids)
    assert len(set(all_ids)) == len(all_ids)
    for original_tag in before.find('alto:Tags', NS):
        preserved = tree.find(f'alto:Tags/*[@ID="{original_tag.get("ID")}"]', NS)
        assert etree.tostring(preserved) == etree.tostring(original_tag)
    assert tree.find('alto:Description/alto:Processing', NS).get('ID') == 'PeopleGator_001'
    blocks = tree.findall('.//alto:ComposedBlock[@TYPE="Face"]', NS)
    assert [(block.get('ID'), block.get('TAGREFS')) for block in blocks] == [
        ('id_p1_CB0003', 'person_003 face_003'),
        ('id_p1_CB0005', 'person_003 face_002'),
    ]
    assert [block.find('alto:GraphicalElement', NS).get('ID') for block in blocks] == [
        'id_p1_GE0003', 'id_p1_GE0004',
    ]
    for tag_id, mods_id in (
        ('person_003', 'MODS_PERSON_0003'),
        ('person_text_002', text_only.mods_id),
        (mods_collision.tag_id, 'MODS_PERSON_TEXT_0002'),
        ('face_003', 'MODS_FACE_0003'),
        ('face_002', second.mods_id),
    ):
        mods = tree.find(f'alto:Tags/*[@ID="{tag_id}"]/alto:XmlData/mods:mods', NS)
        assert mods.get('ID') == mods_id
    assert tree.xpath('//mods:relatedItem[@otherType="info"]/@IDREF', namespaces=NS) == ['MODS_PERSON_0003'] * 2
    assert tree.xpath('//alto:String/@TAGREFS', namespaces=NS) == [
        'person_001 person_003', 'person_004 person_text_002', 'person_text_003',
    ]
    assert tree.xpath('//mods:nameIdentifier[@type="peoplegator"]/text()', namespaces=NS) == [
        'uuid:shared-app', 'uuid:text-app', 'uuid:adam-app',
    ]
    assert [(record.tag_id, record.mods_id) for record in records] == original_record_ids
    assert first.page_identity is second.page_identity is page.text_entities[0].page_identity is shared
