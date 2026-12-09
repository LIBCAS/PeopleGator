# PeopleGator

PeopleGator is a **Python document-processing tool** for detecting faces on scanned document pages, proposing person names from image/text context, and connecting them with person identities in [PeopleGatorApp](https://github.com/DCGM/PeopleGatorApp).

## Key features

- **Face detection:** detect faces in graphical regions of digitized pages using a configurable YOLO model, recording face coordinates, confidence and facial landmarks.
- **Face embeddings:** optionally compute normalized 512-dimensional vectors for existing faces, retain them in processing checkpoints, and export them as JSON or JSON Lines. See [engine configuration](docs/engines/face_embedding.md#configuration) and [file output](docs/OUTPUT_FORMATS.md#face-embeddings).
- **Person identification:** use page imagery, nearby OCR text and available captions to propose person names with single-face or batch LLM processing.
- **Text entity detection and clustering:** extract source-mapped OCR mentions and group them across a document using LLM-assisted detection and disambiguation before app linking. See the specifications for [detection](docs/engines/text_entity_detection.md) and [clustering](docs/engines/text_entity_clustering.md).
- **Entity matching:** resolve proposed names against person records through the PeopleGatorApp API and associate detected faces with identities.
- **Document annotation:** enrich ALTO XML or PAGE XML with face regions, identity references and processing metadata, and optionally generate annotated page previews.
- **Database integration:** import face records from PeopleGatorApp and export document/page/face data and linked text mentions through its HTTP API.
- **Job processing:** provide a DocAPI-based processing API, worker and CLI client for submitting document jobs and retrieving results.
- **Optional processing checkpoints:** save the complete document after successful engines or a controlled text detection failure and resume from a trusted Pickle/JSON pair. See [configuration and recovery](docs/CHECKPOINTS.md).

## Repository structure

```text
people_gator/
├── core/             # Document models, layouts, XML serialization, app API access
├── engines/          # Face/text processing and entity matching
├── text/             # OCR chunking and source mappings
├── enums/            # Enum definitions
└── globals.py        # Project metadata and XML namespaces
processing_api/       # DocAPI processing API, client and worker
user_scripts/         # Local processing and diagnostic CLIs
resources/            # Example configuration and prompt templates
docs/                 # Architecture, processing, output and testing guides
AGENTS.md             # Instructions for AI-assisted development
README.md             # Project overview and usage
```

The `people_gator/core/layout.py` and `people_gator/core/document_parser.py` modules are the main starting points for understanding document representations and engine orchestration.

## Architecture overview

The [architecture guide](docs/ARCHITECTURE.md) explains the DocAPI client/worker flow, the `PeopleGatorDocument` processing pipeline, PeopleGatorApp integration, and the document models. The local CLI can process documents without DocAPI.


- [AGENTS.md](AGENTS.md) — instructions for Codex and other coding agents.
- [Creating issues](docs/ISSUE_WORKFLOW.md) — turning a plain-language request into a reviewable GitHub issue.
- [Release workflow](docs/RELEASE_WORKFLOW.md) — preparing, promoting and publishing a PeopleGator release.
- [Architecture](docs/ARCHITECTURE.md) — modules, data flow and service boundaries.
- [Processing](docs/PROCESSING.md) — input assumptions, engines and configuration.
- [Example pipeline INI](resources/config.example.ini) and [prompt resources](resources/README.md) —
  explicit per-engine prompt paths, including the supplied face and clustering prompts.
- [Output formats](docs/OUTPUT_FORMATS.md) — XML/app output and current gaps.
- [Testing](docs/TESTING.md) — test suites, environment modes and validation commands.

## Related projects

PeopleGator uses OCR layout primitives from [pero-ocr](https://github.com/DCGM/pero-ocr) and the page-layout/metadata abstractions of [AnnoPage](https://github.com/LIBCAS/AnnoPage). [PeopleGatorApp](https://github.com/DCGM/PeopleGatorApp) owns the separate application/database API; [DocAPI](https://github.com/DCGM/DocAPI) manages jobs.

## Installation

Use Python 3.12 or newer and Git for the pinned DocAPI, AnnoPage and pero-ocr dependencies. From a checkout of this repository, create an environment and explicitly select the components you need. For local processing and entity merging, install the `tool` extra:

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install '.[tool]'
~~~

The base package (`pip install .`) installs the Python modules and command wrappers without runtime dependencies. Select optional components as needed:

~~~bash
python -m pip install '.[tool]'      # local processing and entity merging
python -m pip install '.[api]'       # processing API server
python -m pip install '.[client]'    # job submission and result retrieval
python -m pip install '.[worker]'    # DocAPI worker wrapper
python -m pip install '.[full]'      # all application components
python -m pip install -e '.[full,test]'  # editable development install and test/build tools
~~~

The `api`, `client` and `worker` extras select the corresponding DocAPI
components without installing the PeopleGator processing stack. Standalone
`api` uses `opencv-python-headless`. The `client`, `worker`, `tool` and `full`
extras use `opencv-python`. Keep standalone `api` in a separate environment
from those extras because the two OpenCV distributions provide the same
`cv2` module.

Use `.[full]` for the server alongside processing, client or worker components.
It selects DocAPI's client and worker extras and explicitly includes the
remaining server dependencies so the server can use the same `opencv-python`
installation as the processing stack. Use `.[worker,tool]` or `.[full]` to run
the worker's PeopleGator processing subprocess. The `test` extra adds test
and build tooling and can be combined with any supported installation.

PeopleGator reads its runtime version from the installed distribution metadata.
After changing the version in `pyproject.toml`, rerun the editable installation
command to refresh that metadata.

Upstream Git dependencies are pinned to commits; published dependencies use compatible requirements rather than a complete lock file. The selected PyTorch build must support your Python version and CPU/CUDA platform. OpenCV may require system graphics libraries on Linux.

Prepare a compatible face/keypoint model and an INI configuration for the stages you intend to run. Models, prompts, credentials, the PeopleGatorApp service, and the DocAPI server's database configuration are supplied separately; installing an extra does not start a service.

Installed commands delegate to the existing `main()` functions and retain the module CLI arguments:

| Command | Existing module | Installation |
| --- | --- | --- |
| `peoplegator` | `user_scripts.parse_folder` | `tool` or `full` |
| `peoplegator_merge_document_entities` | `user_scripts.merge_document_entities` | `tool` or `full` |
| `peoplegator_api` | `processing_api.api` | `api` or `full` |
| `peoplegator_client` | `processing_api.client` | `client` or `full` |
| `peoplegator_worker` | `processing_api.worker` | `worker` or `full` |

All command wrappers are installed with the base package; running each command requires the extra listed above. `peoplegator_api` starts DocAPI using environment configuration and has no `--help` interface. The other commands support `--help`.

`peoplegator_client` exits with status `0` on success, `1` when engine
listing or the job pipeline fails, and `2` for invalid command-line arguments.
A successful engine listing with no available engines exits with status `0`.

For an existing DocAPI database, follow the pinned revision’s [schema upgrade instructions](https://github.com/DCGM/DocAPI/blob/f4e54148a4fd9728f63b64f867c77efa7e3b44de/doc_api/README.md#database-compatibility-and-migrations). Its startup defaults require the schema revision to match.

With the `tool` extra installed, inspect the local CLI options:

~~~bash
peoplegator --help
peoplegator_merge_document_entities --help
~~~

The existing `python -m user_scripts.parse_folder` invocation remains available. See [Testing](docs/TESTING.md) for package build and validation commands.

## Example local invocation

Provide a model returning face boxes and five landmarks and a local INI file:

~~~ini
[ENGINE_FACE_DETECTION]
METHOD = FACE_DETECTION_YOLO
MODEL_PATH = /absolute/path/to/compatible-face-model.pt
~~~

For the text/person pipeline, adapt [config.example.ini](resources/config.example.ini):
provide service settings, review the supplied prompts, and remove unused engine
sections (choose single or batch face assignment). Then run
`python -m user_scripts.parse_folder --config ./resources/config.example.ini ...` with the
input/output arguments below. Prompt paths resolve from the INI directory and
may point to any valid external JSON file without code changes. Deploy that INI
and its referenced resources together, including on worker hosts; installed
wheels do not provision these repository examples automatically.

Provide page JPEGs named `<page-id>.jpg` and corresponding source layout XML:

~~~bash
peoplegator \
  --config ./local-config.ini \
  --input-image-path ./sample/images \
  --input-alto-path ./sample/alto \
  --output-alto-path ./output/alto \
  --device cpu
~~~

For PAGE XML use `--input-xml-path` and `--output-xml-path`. `--output-render-path` adds visual annotations.
Processing logs default to `WARNING` on stderr. Use `--log-file-path` to append
to a file and set each destination's threshold independently. See the [logging
options](docs/PROCESSING.md#logging).
`--output-face-prompts-path ./output/face-prompts` optionally saves one rendered
LLM prompt/raw-response JSON list per face, including failed attempts; see
[face diagnostics](docs/OUTPUT_FORMATS.md#face-llm-diagnostics). App import/export requires separate `[DB_API]` configuration and appropriate document metadata; see [Processing](docs/PROCESSING.md). The example illustrates the current CLI arguments; adapt the paths and model configuration for your local data.

For text-only inspection with a configured `TEXT_ENTITY_DETECTION` engine, use:

```bash
python -m user_scripts.detect_text_entities --config ./config.ini --input-alto-path ./sample/alto
```

Use `--input-xml-path` for PAGE XML and `--output-path ./output/entities.json`
to save UTF-8 JSON grouped by source page (including pages with no mentions), containing exact OCR mentions and source spans. See the
[diagnostic CLI contract](docs/engines/text_entity_detection.md#standalone-text-detection-inspection-cli)
for configuration, output fields and failure behavior.
