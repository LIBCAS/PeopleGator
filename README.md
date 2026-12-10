# PeopleGator

PeopleGator is output of the project Orbis Pictus – book revival for cultural and creative sectors (ID:DH23P03OVV033) funded by Ministry of Culture of the Czech Republic from research programme NAKI III. More info at [https://orbis.lib.cas.cz/](https://orbis.lib.cas.cz/).

PeopleGator is a Python tool for annotating digitized documents that already have OCR and page layouts. It detects faces and facial landmarks in page regions, extracts person mentions from OCR, groups mentions across pages, and uses image and text evidence to propose names for faces. It can link occurrences to person records in PeopleGatorApp.

The [PeopleGator documentation](Documentation.md) covers installation, processing options and output examples, followed by architecture, engine internals, data formats and integration contracts.

## Installation

Install all components from GitHub with Python 3.12 or newer and Git in an activated virtual environment.

```bash
pip install "people-gator[full] @ git+https://github.com/LIBCAS/PeopleGator.git"
```

See the [installation guide and component extras](Documentation.md#availability-and-installation).

## Development

- [Testing and package checks](docs/TESTING.md)
- [Issue workflow](docs/ISSUE_WORKFLOW.md)
- [Agent development instructions](AGENTS.md) and [isolated implementation clones](docs/AGENT_TEMP_CLONES.md)
- [Release workflow](docs/RELEASE_WORKFLOW.md)
