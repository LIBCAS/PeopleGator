import pytest


@pytest.mark.parametrize(('birth_date', 'death_date', 'life_years'), [
    ('1875-03', '1942-06-20', '1875-1942'),
    ('1875', None, '1875-'),
    (None, '1942-06', '-1942'),
    (None, None, None),
])
def test_alto_identity_name_parts_and_authority_ids(runtime_mode, birth_date, death_date, life_years):
    if runtime_mode == 'client':
        pytest.skip('ALTO identity serialization requires processing extras')

    from lxml import etree
    from people_gator.core.layout import PeopleGatorIdentity, PeopleGatorPageIdentity
    from people_gator.globals import mods_xml_namespace

    person = PeopleGatorIdentity(
        'Jan Antonín Novák', 'app-id', {'wikidata_id': 'Q1', 'nlcr_authority_id': 'jk01021023'},
        first_name='Jan', middle_names='Antonín' if birth_date and death_date else None,
        surname='Novák', birth_date=birth_date, death_date=death_date,
    )
    page_identity = PeopleGatorPageIdentity('person_1', 'MODS_PERSON_1', person)
    tags = etree.Element('Tags')
    before = person.to_dict()
    page_identity.to_altoxml(tags)

    assert person.to_dict() == before
    tag = tags.find('NamedEntityTag')
    assert tag.get('ID') == 'person_1'
    namespaces = {'mods': mods_xml_namespace}
    mods = tag.find('XmlData/mods:mods', namespaces)
    assert mods.get('ID') == 'MODS_PERSON_1'
    name = mods.find('mods:name', namespaces)
    assert name.attrib == {'type': 'personal', 'authority': 'peoplegator'}

    expected_parts = [(None, 'Jan Antonín Novák'), ('given', 'Jan')]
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
        ('peoplegator', 'uuid:app-id'), ('wikidata_id', 'Q1'), ('nlcr_authority_id', 'jk01021023'),
    ]
