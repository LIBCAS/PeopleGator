# PeopleGator user manual

PeopleGator annotates digitized books, periodicals and other documents supplied with OCR layouts. It can detect faces, compute face embeddings, find person names in OCR, propose names for faces from captions and nearby text, and link those occurrences to people in PeopleGatorApp. Run it locally on a document or use a DocAPI server to distribute jobs to workers.

1. [Installation](#installation)
2. [Prepare a document](#prepare-a-document)
3. [Configure and run local processing](#configure-and-run-local-processing)
4. [Read the results](#read-the-results)
5. [Submit a DocAPI job](#submit-a-docapi-job)
6. [Use PeopleGatorApp](#use-peoplegatorapp)
7. [Inspect processing and resume](#inspect-processing-and-resume)

See the [technical manual](TECHNICAL_MANUAL.md) for the architecture and detailed contracts.

## Installation

Use Python 3.12 or newer and Git. From the repository root, create and activate a virtual environment and install the extra for the components you will run. The example uses a POSIX shell.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install '.[tool]'
peoplegator --help
```

| Extra | Installed command and runtime use |
| --- | --- |
| `tool` | `peoplegator` for local processing and `peoplegator_merge_document_entities` for merging stored app entities. |
| `api` | `peoplegator_api` for a standalone DocAPI server. |
| `client` | `peoplegator_client` for listing server engines and submitting and retrieving jobs. |
| `worker` | `peoplegator_worker` for the worker wrapper. Install `.[worker,tool]` on a processing worker so it can also run `peoplegator`. |
| `full` | All five commands and their runtime dependencies. Use this extra when hosting the server in the same environment as other components. |

A plain `pip install .` installs the command wrappers and package with no runtime dependencies. Use a separate environment for standalone `api`, which uses `opencv-python-headless`. The client, tool, worker and full environments use `opencv-python`. OpenCV may require system graphics libraries on Linux. For local inference, use a PyTorch build for your CPU or CUDA environment. `peoplegator` defaults to CPU. With `--device gpu`, provide an optional CUDA index using `--gpu-id`.

Supply the resources required by the engines you enable. For face detection this is a YOLO model returning boxes and five landmarks. For embeddings it is a timm model and its pretrained weights. For LLM stages provide an OpenAI-compatible Responses endpoint, a key, a model and a prompt JSON file. Face assignment needs a model that accepts images. For app operations and job execution, configure the external services described below. Keep the example INI and prompt files from the repository or deploy your configured copies alongside your environment. See the [engine specifications](PROCESSING.md#current-engines) and [example resources](../resources/README.md).

## Prepare a document

Arrange one input directory per file type. Select ALTO or PAGE XML for a run. Provide the JPEG for each page when an engine or output needs its pixels. The image lookup uses the page ID read from the layout with a `.jpg` suffix. Using the same stem for the JPEG, XML file and page ID is suitable for both local runs and jobs.

```text
input/
  images/
    P0001.jpg
    P0002.jpg
  alto/
    P0001.xml
    P0002.xml
  metadata.json
```

The layout supplies page regions, coordinates and OCR lines. Photograph region metadata can supply captions for face assignment. Processing preserves page order from an explicit root-level `page_order` array of XML filename stems. Without it, local input follows lexicographic XML filename order. Use `document.id`, `document.name` and `document.library` to identify a document for app export. Use `pages_metadata` to associate metadata by layout page ID. See [metadata and page order](PROCESSING.md#document-metadata-and-page-order).

```json
{
  "document": {"id": "issue-42", "name": "Digitized periodical, issue 42", "library": "example-library"},
  "page_order": ["P0001", "P0002"]
}
```

## Configure and run local processing

The INI selects the processing stages. They run in the order of the `[ENGINE_*]` sections, with one `METHOD` per section. Include the sections for the stages you intend to run. The optional `[PARSE_FOLDER]` section supplies input and output paths, app flags, logging and checkpoint settings. CLI path values override the corresponding INI values. Document paths resolve from the working directory. Relative engine prompt and YOLO model paths resolve from the INI's directory. See the [local command and INI reference](PROCESSING.md#processing-script).

| Goal | Engine selection and order |
| --- | --- |
| Detect and review faces | `FACE_DETECTION_YOLO`. |
| Compute vectors | `FACE_EMBEDDING` after face detection or on faces already loaded from PAGE. |
| Find and group person mentions | `TEXT_ENTITY_DETECTION`, then `TEXT_ENTITY_CLUSTERING` when grouping across pages. |
| Propose names for faces | Load or detect faces, then choose `LLM_FACE_ASSIGNMENT` for one face per request or `LLM_BATCH_FACE_ASSIGNMENT` for faces in a shared source region. Run text detection and optional clustering before assignment to supply mention evidence. |
| Link occurrences to app people | Put `ENTITY_MATCHING` after clustering or face naming, with `[DB_API]` configured. |

The [example INI](../resources/config.example.ini) shows the whole pipeline. Copy it alongside its `prompts/` directory, retain the stages you need, choose one face assignment mode, and supply model paths, endpoints and credentials. See the [shared LLM settings](PROCESSING.md#shared-llm-prompt-configuration-and-data-diagnostics) and the [per-engine options and defaults](PROCESSING.md#current-engines).

### Detect faces and review the page overlay

Save this configuration as `face-detection.ini` and point `MODEL_PATH` at a compatible model. Use the ALTO/JPEG input prepared above.

```ini
[ENGINE_FACE_DETECTION]
METHOD = FACE_DETECTION_YOLO
MODEL_PATH = /absolute/path/to/face-keypoint-model.pt
```

```bash
peoplegator --config ./face-detection.ini \
  --input-image-path ./input/images --input-alto-path ./input/alto \
  --input-metadata-path ./input/metadata.json \
  --output-alto-path ./output/alto --output-render-path ./output/renders
```

Open the matching JPEGs under `output/renders` to review face boxes and five landmark markers. To work with PAGE input and output instead, use `--input-xml-path` and `--output-xml-path`.

```mermaid
flowchart LR
    L["ALTO or PAGE layout"] --> R["Source region and bounding box"]
    J["Matching page JPEG"] --> C["Region crop"]
    R --> C
    C --> Y["YOLO face and landmark detection"]
    Y --> P["Face boxes and five landmarks in page pixels"]
    P --> X["XML face annotation"]
    P --> I["JPEG overlay on the original page image"]
```

The detector uses each region's bounding box to crop the page and converts detections back to page coordinates. See the [YOLO engine specification](engines/face_detection_yolo.md).

### Run a layout-only example

From the repository root, use the bundled PAGE fixture to exercise layout loading and writing with the same local command. An INI with only `[PARSE_FOLDER]` runs zero engines.

```bash
mkdir -p input/fixture-page
cp tests/resources/text_chunking/input.page.xml input/fixture-page/
printf '[PARSE_FOLDER]\n' > layout-only.ini
peoplegator --config layout-only.ini --input-xml-path input/fixture-page \
  --output-xml-path output/page
```

Open `output/page/repeated-page.xml` to see the PAGE layout and its OCR text. This example needs only the local installation and the PAGE fixture.

## Read the results

| Result | How to use it |
| --- | --- |
| [ALTO XML](OUTPUT_FORMATS.md#alto-xml) | Read the face geometry, landmarks and metadata. Follow shared person tags from linked face blocks and OCR Strings. |
| [PAGE XML](OUTPUT_FORMATS.md#page-xml) | Read face regions and linked identities in `custom` metadata. Read OCR occurrences and character spans from the line annotations. Use annotated PAGE for a later processing run or app export. |
| JPEG overlays | Review boxes and landmarks. When a face has a name, the overlay displays it above the box. |
| [Embedding JSON or JSON Lines](OUTPUT_FORMATS.md#face-embeddings) | Read each face ID, its bounding box and the stored model/vector records. Choose one file for the document or one file per page. |
| [PeopleGatorApp records](OUTPUT_FORMATS.md#peoplegatorapp-face-export) | Review document, page, face and text-mention records and their person links. |
| [Diagnostics and checkpoints](#inspect-processing-and-resume) | Examine engine activity, face prompt attempts, source-mapped mentions or the state at a saved engine boundary. |

An OCR mention retains its verbatim spelling and source spans. A proposed name is a normalized candidate. A linked identity has a PeopleGatorApp person UUID, which can associate a face and OCR occurrences with the same person. See the [XML and app examples](OUTPUT_FORMATS.md).

## Submit a DocAPI job

On the server, install `.[api]` and configure DocAPI with a PostgreSQL connection, storage paths and administrative credentials. Set `DATABASE_URL` using the `postgresql+asyncpg://` scheme, set `BASE_DIR` to a writable data directory and configure `ADMIN_KEY` with the selected key prefix. Start `peoplegator_api` with that environment. The PeopleGator wrapper defaults to listening on `0.0.0.0:8000`. Use the deployment settings and database instructions for the pinned DocAPI revision. See the [DocAPI deployment reference](https://github.com/DCGM/DocAPI/blob/f4e54148a4fd9728f63b64f867c77efa7e3b44de/doc_api/README.md) and [environment example](https://github.com/DCGM/DocAPI/blob/f4e54148a4fd9728f63b64f867c77efa7e3b44de/doc_api/.env_example).

Use the server's interactive API documentation at `/docs` with a management key.

1. Create a key with role `user` and another with role `worker` using `POST /v1/admin/keys`.
2. Register an engine using `POST /v1/admin/engines`. For example, use the following registration values.
3. Put the face detection INI in a ZIP as `config.ini` at the archive root. Include the model file at the path specified by the INI, or use an absolute path accessible on the worker. Upload the archive with `PUT /v1/admin/engines/faces/1/files`.

```json
{"name": "faces", "version": "1", "description": "YOLO face detection", "active": true, "public": true}
```

Start a worker with `.[worker,tool]` installed. In these examples, set `DOCAPI_URL`, `DOCAPI_WORKER_KEY` and `DOCAPI_USER_KEY` to your own service URL and credentials in the respective environments.

```bash
peoplegator_worker --api-url "$DOCAPI_URL" --api-key "$DOCAPI_WORKER_KEY" --device cpu
```

On the client, install `.[client]`. Use the CLI to list engines and to submit jobs that use the engine's configured processing options. The client uploads inputs, polls for completion and extracts the results archive into `--output` (default `./`). Use `--page-xmls` for PAGE input, or `--alto-xmls` for ALTO. Include `--metadata` to upload the document metadata. With no `--engine-name`, DocAPI selects its default engine.

```bash
peoplegator_client --api-url "$DOCAPI_URL" --api-key "$DOCAPI_USER_KEY" --list-engines
peoplegator_client --api-url "$DOCAPI_URL" --api-key "$DOCAPI_USER_KEY" \
  --engine-name faces --images input/images --alto-xmls input/alto \
  --metadata input/metadata.json --output output/job
```

To select XML and JPEG files for the result archive, use the inherited Python client and pass `engine_settings` with the job. It handles the same submission, waiting and download steps.

```python
import os

from doc_api.connector import Connector
from processing_api.client import PeopleGatorClient

client = PeopleGatorClient(
    api_url=os.environ["DOCAPI_URL"],
    connector=Connector(os.environ["DOCAPI_USER_KEY"], user_agent="PeopleGatorExample/1.0"),
    polling_interval=1.0,
)
job = client.run_job_pipeline(
    images_dir="input/images",
    alto_dir="input/alto",
    meta_file="input/metadata.json",
    result_dir="output/job",
    engine_name="faces",
    engine_settings={"outputs": {"alto": True, "renders": True}},
)
if job is None:
    raise SystemExit(1)
```

This job requests `output/job/alto` and `output/job/renders`. See the [worker output contract](PROCESSING.md#docapi-worker) for the available settings. The CLI's `--polling-interval` defaults to one second and `--logging-level` to `INFO`. Its exit status is `0` for success, including an empty engine listing, `1` for failed listing or job processing, and `2` for invalid command-line arguments.

## Use PeopleGatorApp

Configure the PeopleGatorApp URL, username and password in `[DB_API]`. Use `--import-from-app` to retrieve existing face occurrences and identities before engines run. Enable `ENTITY_MATCHING` to resolve named faces and clustered text mentions against the app. Use `--export-to-app` with the document metadata and JPEGs to write page artifacts, faces and eligible mentions. The app supplies its own account permissions and face model registry. See the [connection and person operations](PROCESSING.md#database-api), [face import contract](OUTPUT_FORMATS.md#peoplegatorapp-face-import) and [pre-annotated PAGE export example](PROCESSING.md#export-pre-annotated-page-xml).

`peoplegator_merge_document_entities` is a separate command for merging already stored app entities page by page. Supply `--config` with `[DB_API]`, `--metadata` with the document fields, `--prompt` with a JSON prompt, and the LLM `--api-url`, `--api-key` and `--model`. It applies the returned groups to PeopleGatorApp. See the [merge utility contract](TECHNICAL_MANUAL.md#app-entity-merge-utility).

## Inspect processing and resume

- Set `--console-logging-level INFO` to see engine completion and timing. Use `--log-file-path` and `--file-logging-level` to retain more detailed diagnostics separately. See [logging](PROCESSING.md#logging).
- Use `--output-face-prompts-path` to save a JSON list per face with rendered roles, raw responses and attempts. See [face diagnostics](OUTPUT_FORMATS.md#face-llm-diagnostics).
- Use `python -m user_scripts.detect_text_entities --config config.ini --input-alto-path input/alto --output-path output/mentions.json` to inspect text detection independently. The report groups verbatim names, context and line spans by page. See the [text inspection command](engines/text_entity_detection.md#standalone-text-detection-inspection-cli).
- Set `--processing-checkpoints DIR` to save document state at engine boundaries. Pass a trusted stage to `--resume-from-checkpoint` with the intended engine configuration and output paths. The inspection command can show OCR, regions, mentions and clusters from a saved stage. See the [save, inspect and resume examples](CHECKPOINTS.md).
