software_name = "PeopleGator"
software_version = "0.0.1"
software_fullname = f"{software_name} v{software_version}"
software_creator = "Orbis Pictus"

mods_xml_namespace = "http://www.loc.gov/mods/v3"
mods_xml_prefix = "mods"

peoplegator_xml_namespace = "https://orbis.lib.cas.cz/ns/people-gator"
peoplegator_xml_prefix = "pg"

page_xml_namespace = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"
page_xml_prefix = "pc"

PERSON_ATTRIBUTE_FIELDS = frozenset({"first_name", "middle_names", "surname", "birth_date", "death_date"})
