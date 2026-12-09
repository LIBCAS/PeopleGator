import pytest


@pytest.mark.parametrize(('name', 'birth_date', 'death_date', 'life_years', 'description'), [
    ('Novák, Jan Antonín', '1875-03', '1942-06-20', '1875-1942', 'Novák, Jan Antonín, 1875-1942'),
    ('Novák, Jan Antonín', '1875', None, '1875-', 'Novák, Jan Antonín, 1875-'),
    ('Novák, Jan Antonín', None, '1942-06', '-1942', 'Novák, Jan Antonín, -1942'),
    ('Novák, Jan Antonín', None, None, None, 'Novák, Jan Antonín'),
    (None, '1875', '1942', '1875-1942', None),
])
def test_alto_identity_name_parts_and_authority_ids(runtime_mode, name, birth_date, death_date,
                                                   life_years, description):
    if runtime_mode == 'client':
        pytest.skip('ALTO identity serialization requires processing extras')

    from lxml import etree
    from people_gator.core.layout import PeopleGatorIdentity, PeopleGatorPageIdentity
    from people_gator.globals import mods_xml_namespace

    person = PeopleGatorIdentity(
        name, 'app-id', {'wikidata_id': 'Q1', 'nlcr_authority_id': 'jk01021023', 'viaf_id': '123'},
        description='Biography', first_name='Jan', middle_names='Antonín' if birth_date and death_date else None,
        surname='Novák', birth_date=birth_date, death_date=death_date,
    )
    page_identity = PeopleGatorPageIdentity('person_1', 'MODS_PERSON_1', person)
    tags = etree.Element('Tags')
    before = person.to_dict()
    page_identity.to_altoxml(tags)

    assert person.to_dict() == before
    tag = tags.find('NamedEntityTag')
    assert tag.attrib == {'ID': 'person_1', 'LABEL': 'person'} | (
        {'DESCRIPTION': description} if description is not None else {})
    namespaces = {'mods': mods_xml_namespace}
    mods = tag.find('XmlData/mods:mods', namespaces)
    assert mods.attrib == {'ID': 'MODS_PERSON_1'}
    name = mods.find('mods:name', namespaces)
    assert name.attrib == {'type': 'personal', 'authority': 'peoplegator'}

    expected_parts = [(None, person.name)] if person.name is not None else []
    expected_parts.append(('given', 'Jan'))
    if birth_date and death_date:
        expected_parts.append(('middle', 'Antonín'))
    expected_parts.append(('family', 'Novák'))
    if life_years is not None:
        expected_parts.append(('date', life_years))
    if birth_date is not None:
        expected_parts.append(('birth-date', birth_date))
    if death_date is not None:
        expected_parts.append(('death-date', death_date))
    assert [(part.get('type'), part.text) for part in name.findall('mods:namePart', namespaces)] == expected_parts
    assert [(item.get('type'), item.text) for item in name.findall('mods:nameIdentifier', namespaces)] == [
        ('peoplegator', 'uuid:app-id'), ('wikidata', 'Q1'), ('nacr', 'jk01021023'), ('viaf_id', '123'),
    ]


def test_page_identity_ids_avoid_face_text_and_related_graphical_records(runtime_mode):
    if runtime_mode == 'client':
        pytest.skip('Identity serialization requires processing extras')
    from anno_page.core.layout import AnnoPageRegionLayout
    from anno_page.core.metadata import GraphicalObjectMetadata, RelatedLinesMetadata
    from people_gator.core.layout import (
        PeopleGatorTextEntityMention, get_next_mods_id, get_next_region_id, new_text_identity_ids,
    )
    from test_entity_matching import face, face_only, identity, page_identity

    doc = face_only(identity(entity_id='first'))
    page, = doc.page_layouts
    first = page.faces[0].face_metadata.page_identity
    first.tag_id, first.mods_id = 'person_001', 'MODS_PERSON_0001'
    text = page_identity(identity(entity_id='second'))
    text.tag_id, text.mods_id = 'person_002', 'MODS_PERSON_0002'
    page.text_entities.append(PeopleGatorTextEntityMention('name', '', page_identity=text))
    graphical = GraphicalObjectMetadata(
        'person_003', 'MODS_PERSON_0003',
        caption_lines_metadata=RelatedLinesMetadata('face_001', 'MODS_FACE_0001', [], relation=None),
        reference_lines_metadata=RelatedLinesMetadata('person_text_001', 'MODS_PERSON_TEXT_0002', [], relation=None),
    )
    page.regions.append(AnnoPageRegionLayout('photo', page.faces[0].polygon, graphical_metadata=graphical))

    assert get_next_region_id(page, 'person') == 'person_004'
    assert get_next_mods_id(page, 'MODS_PERSON') == 'MODS_PERSON_0004'
    assert get_next_region_id(page, 'face') == 'face_002'
    assert get_next_mods_id(page) == 'MODS_FACE_0002'
    assert new_text_identity_ids(page) == ('person_text_003', 'MODS_PERSON_TEXT_0003')

    repeated = face(page, identity(entity_id='third'), suffix='3').face_metadata.page_identity
    repeated.tag_id, repeated.mods_id = first.tag_id, graphical.mods_id
    later = face(page, identity(entity_id='fourth'), suffix='4').face_metadata.page_identity
    later.tag_id, later.mods_id = 'person_004', 'MODS_PERSON_0004'
    page.consolidate_page_identities()

    assert (first.tag_id, first.mods_id) == ('person_001', 'MODS_PERSON_0001')
    assert (text.tag_id, text.mods_id) == ('person_002', 'MODS_PERSON_0002')
    assert (later.tag_id, later.mods_id) == ('person_004', 'MODS_PERSON_0004')
    assert (repeated.tag_id, repeated.mods_id) == ('person_005', 'MODS_PERSON_0005')
    assert (graphical.tag_id, graphical.mods_id) == ('person_003', 'MODS_PERSON_0003')
