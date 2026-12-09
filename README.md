# PeopleGator

PeopleGator is a Python tool for annotating digitized documents that already have OCR and page layouts. It detects faces and facial landmarks in page regions, extracts person mentions from OCR, groups mentions across pages, and uses image and text evidence to propose names for faces. It can link occurrences to person records in PeopleGatorApp.

- [User manual](docs/USER_MANUAL.md) — installation, input preparation, engine selection, local and server workflows, and how to read results.
- [Technical manual](docs/TECHNICAL_MANUAL.md) — architecture, data models, engines, LLM and serialization contracts, integrations, testing and extension.

## Installation

Install the local tool with Python 3.12 or newer and Git using `python -m pip install '.[tool]'` from the repository root in an activated virtual environment. See the [installation guide and component extras](docs/USER_MANUAL.md#installation).

## Development

- [Testing and package checks](docs/TESTING.md)
- [Issue workflow](docs/ISSUE_WORKFLOW.md)
- [Agent development instructions](AGENTS.md) and [isolated implementation clones](docs/AGENT_TEMP_CLONES.md)
- [Release workflow](docs/RELEASE_WORKFLOW.md)
