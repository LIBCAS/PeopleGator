# PeopleGator documentation

**[Part I — User documentation](#part-i--user-documentation)**

1. [General information](#1-general-information)
2. [PeopleGator processing tool](#2-peoplegator-processing-tool)
3. [Processing engines](#3-processing-engines)
4. [Distributed document processing](#4-distributed-document-processing)
5. [Example outputs](#5-example-outputs)

**[Part II — Technical documentation](#part-ii--technical-documentation)**

1. [System architecture](#1-system-architecture)
2. [Data model](#2-data-model)
3. [Document processing](#3-document-processing)
4. [Processing engines](#4-processing-engines)
5. [LLM integration](#5-llm-integration)
6. [Data serialization](#6-data-serialization)
7. [External integrations](#7-external-integrations)

## Part I — User documentation

### 1. General information

PeopleGator annotates digitized documents supplied with page layouts and OCR. It detects faces and facial landmarks in page regions, computes vectors for faces, locates names in OCR and groups mentions by person. It uses captions, OCR and images to propose names for faces and can associate occurrences with existing or newly created person records in PeopleGatorApp. The local tool and the distributed service use the same processing engines.

#### Availability and installation

The [PeopleGator repository](https://github.com/LIBCAS/PeopleGator) contains the implementation, an example pipeline INI and prompt templates. To install all components directly from GitHub, run the following in a Python virtual environment.

```bash
pip install "people-gator[full] @ git+https://github.com/LIBCAS/PeopleGator.git"
```

This command installs the repository's default branch, `main`. To install selected components, replace `full` with the corresponding extra.

| Installation extra | Component |
| --- | --- |
| `tool` | Local `peoplegator` processing command and its runtime. |
| `api` | Standalone `peoplegator_api` processing server. |
| `client` | `peoplegator_client` for listing engines, submitting jobs and downloading results. |
| `worker` | `peoplegator_worker` job wrapper. Install `.[worker,tool]` on a processing host to include the local command it invokes. |
| `full` | All component runtimes in one environment. |

The base package installs entry points with no runtime dependencies. Use a separate environment for the standalone `api` extra, which uses headless OpenCV. Use `full` when running the API with the processing runtime or other components in one environment.

#### License

PeopleGator is distributed under the GNU General Public License, version 3. [License text](LICENSE)

#### Software and hardware requirements

Use Python 3.12 or newer, pip and Git. Local processing and workers can run on a CPU. GPU processing requires a CUDA-capable GPU and a PyTorch build with CUDA support. Memory requirements depend on the selected models and page sizes.

Supply a compatible YOLO face/keypoint model for detection and timm pretrained weights for embeddings. LLM engines need an OpenAI-compatible Responses service, an API key, a model and a prompt file. Face assignment needs a model that accepts images. The distributed server uses PostgreSQL. App export requires access to a PeopleGatorApp deployment. Deploy the INI and referenced prompt files with the processing environment, including on worker hosts. [Example INI and prompt resources](resources/README.md)

### 2. PeopleGator processing tool

`peoplegator` processes the pages of one document. It loads a directory of source layouts, runs the configured stages in order and writes the selected outputs. Stages that use page pixels load matching JPEGs. A layout-only run can use an INI containing only a `[PARSE_FOLDER]` section.

#### Command-line parameters

| Parameter | Effect |
| --- | --- |
| `-h`, `--help` | Show the command reference. |
| `--config FILE` | Required INI file. |
| `--input-image-path DIR` | Directory of page JPEGs. |
| `--input-alto-path DIR`, `--input-xml-path DIR` | Input ALTO or PAGE XML layouts respectively. Use one format per run. |
| `--input-metadata-path FILE` | UTF-8 document and page metadata JSON. |
| `--output-alto-path DIR`, `--output-xml-path DIR` | Write ALTO or PAGE XML. Both outputs may be selected. |
| `--output-render-path DIR` | Write page JPEGs overlaid with face boxes, landmarks and available names. |
| `--output-embeddings-path DIR`, `--output-embeddings-file FILE` | Write embeddings per page or in one document file. Use one destination. |
| `--embeddings-jsonlines` | Write one embedding record per line. The default is a JSON array. |
| `--output-face-prompts-path DIR` | Write one JSON list of LLM prompt and response attempts per face. |
| `--device {cpu,gpu}`, `--gpu-id ID` | Use CPU (default), claim a GPU, or select an explicit CUDA index. |
| `--console-logging-level LEVEL`, `--file-logging-level LEVEL`, `--log-file-path FILE` | Set thresholds for stderr and an optional append-only UTF-8 log. Defaults are `WARNING` and `DEBUG`. Levels are `DEBUG`, `INFO`, `WARNING`, `ERROR` and `CRITICAL`. |
| `--processing-checkpoints DIR`, `--resume-from-checkpoint STAGE` | Save stage pairs, or load a trusted stage directory or its `checkpoint.json`. An empty checkpoint output path disables saving. |
| `--export-to-app`, `--drop-existing-annotations` | Enable app export or delete existing stored faces before export. Both default to disabled. |
| `--import-from-app` | Select the optional app face input mode described under [external integrations](#7-external-integrations). Defaults to disabled. |

#### Input data

Use one XML file per page. ALTO includes OCR and geometries in the ALTO layout. PAGE includes the page's regions, lines and transcriptions. Existing PAGE face regions and PAGE 2019 text annotations can supply PeopleGator occurrences. For the image lookup, the XML-derived page ID names the JPEG as `<page-id>.jpg`. Use matching stems across the XML filename, layout page ID and JPEG to keep input and output filenames aligned.

A metadata file may set the document's ID, name and library. Its `pages_metadata` object associates additional metadata by layout page ID. The optional `page_order` array lists each source XML filename stem once, in reading order. With no array, local loading sorts the XML filenames lexicographically.

```json
{
  "document": {"id": "issue-42", "name": "Digitized periodical, issue 42", "library": "example-library"},
  "page_order": ["P0001", "P0002"],
  "pages_metadata": {"P0001": {"section": "Illustrated supplement"}}
}
```

#### Processing configuration

Each `[ENGINE_*]` section names one stage by `METHOD`. Section order is execution order. Include the sections needed for the document and the results you intend to produce. A face-only configuration can contain just the following stage.

```ini
[ENGINE_FACE_DETECTION]
METHOD = FACE_DETECTION_YOLO
MODEL_PATH = ./models/face-keypoints.pt
CATEGORIES = ["photograph"]
```

Place the model at the path relative to the INI, or supply an absolute path. With an ALTO layout and matching JPEG, this configuration writes enriched ALTO and a visual overlay.

```bash
peoplegator --config face-detection.ini --input-image-path input/images \
  --input-alto-path input/alto --output-alto-path output/alto \
  --output-render-path output/renders
```

Optional `[PARSE_FOLDER]` settings use the CLI names in uppercase with underscores, for input and output paths, app flags, checkpoint saving and logging. Use `yes` or `no` for app flags. CLI values override corresponding paths and logging settings, and a supplied app flag enables the operation. Document input and output paths resolve from the working directory. Prompt resources and the YOLO model path resolve from the INI directory. A typical LLM section supplies its own model, endpoint, API key and UTF-8 JSON template with Jinja `system` or `user` roles, or both. [Example pipeline INI](resources/config.example.ini)

#### Output data and PeopleGatorApp export

| Output | Contents |
| --- | --- |
| ALTO XML | Face blocks, landmarks, provenance and references from linked face and OCR occurrences to the same person annotation. |
| PAGE XML | Face regions, geometry and JSON metadata, including OCR occurrence spans and person identities. |
| JPEG overlays | Face rectangles, landmark markers and available names in page coordinates. |
| Embedding JSON or JSON Lines | AnnoPage records with face and page identifiers, model metadata and vectors. Per-page files are named `<page-id>.json` or `<page-id>.jsonl`. |
| Face prompt JSON | Rendered role text and raw response for each captured face-associated LLM attempt. |

For export, supply the matching JPEGs, metadata with all three `document` fields, and a destination account in `[DB_API]`.

```ini
[DB_API]
API_URL = https://peoplegator-app.example.invalid
USERNAME = your-app-account
PASSWORD = your-app-password
```

```bash
peoplegator --config export.ini --input-xml-path input/page \
  --input-image-path input/images --input-metadata-path input/metadata.json --export-to-app
```

With only the connection section, the command exports the occurrences already present in the PAGE layouts. It registers the document and pages, uploads images and layouts, and creates faces and eligible text mentions. A resolved person UUID links an occurrence to an app person. Embeddings included with faces use models registered in the destination app. See [example outputs](#5-example-outputs) for local results and [external integrations](#7-external-integrations) for the transfer contract.

### 3. Processing engines

The following settings go in the section with the corresponding `METHOD`. Run detection before embedding or face naming when those stages need newly detected faces. Run text detection before clustering and before face naming when using OCR mention evidence. Place entity matching after the stages that supply clusters or names.

#### Shared LLM settings

| Setting | Meaning |
| --- | --- |
| `API_URL`, `API_KEY`, `MODEL_NAME` | Service base URL, key and model for this stage. |
| `PROMPT_TEMPLATE_PATH` | Required template path. Supply a shipped template or a JSON file with the same task inputs and response contract. |
| `REASONING_EFFORT`, `MAX_OUTPUT_TOKENS` | Reasoning effort and initial token allowance, default `low` and `1000`. |
| `MAX_ATTEMPTS`, `OUTPUT_TOKENS_MULTIPLIER` | Attempt count, default `5`, and multiplier after output-token exhaustion, default `1.5`. |
| `PROCESSING_MODE`, `NUM_PROCESSES` | Where supported, select request dispatch and parallel worker count. Defaults are `sequential` and `4`. |

#### Face detection — `FACE_DETECTION_YOLO`

Detects faces and five landmarks in selected layout regions. Provide `MODEL_PATH` for a YOLO model returning boxes and five keypoints. `DETECTION_THRESHOLD` is the minimum detection confidence (default `0.2`). `IMAGE_SIZE` is the inference size (default `640`), and `AGNOSTIC_NMS` enables class-agnostic suppression (default `False`). Optional `CATEGORIES` is a JSON list matched case-insensitively against region categories. Omit it to process all eligible regions. The output contains face geometry, detection confidence and landmark positions in page pixels. See the [processing configuration example](#processing-configuration) and [rendered output](#annotated-page-image).

#### Face embedding — `FACE_EMBEDDING`

Reads face regions and page pixels and appends a normalized vector record to each processed face. Set `MODEL` to a timm model identifier. For example, `gaunernst/vit_small_patch8_gap_112.cosface_ms1mv3` produces a 512-value vector at the default `ALIGNMENT_SIZE = [112, 112]` (width and height). `PRECISION` defaults to `float32` and also accepts `float16`, `bfloat16` and their abbreviations. `ALIGNMENT_METHOD` defaults to `DCGM` and accepts `OPENCV`. `ALIGNMENT_REFERENCE_LANDMARKS` can replace the five default ArcFace points using a JSON list in left eye, right eye, nose, left mouth corner and right mouth corner order. `DECIMAL_PLACES` is optional and rounds the normalized vector when set.

#### Text entity detection — `TEXT_ENTITY_DETECTION`

Reads OCR in page order and sends source-mapped chunks to the LLM. It records exact OCR names and spans with proposed canonical names and person attributes. Use [the text entity detection prompt](resources/prompts/text_entity_detection.json) and the shared settings. `CHUNKING_METHOD` defaults to `LINES` (alias `LINE_AWARE`), `CHUNKING_MAX_CHARS` to `4096`, `CHUNKING_OVERLAP_CHARS` to `0` and `MENTION_MATCH_SCORE_CUTOFF` to `80` on a 0–100 scale. Use `sequential` or `document_parallel`.

#### Text entity clustering — `TEXT_ENTITY_CLUSTERING`

Groups original text mentions across the document and creates a consolidated identity for each resolved group. Use [the text clustering prompt](resources/prompts/text_entity_clustering.json). `CLUSTER_THRESHOLD` defaults to `92` on a 0–100 scale. `NAME_WEIGHT` and `MENTION_WEIGHT` weight canonical names and OCR aliases with defaults `0.7` and `0.3`. `SIMILARITY_AGGREGATION` defaults to `max` and also accepts `mean` and `min`. Use `sequential` or `document_parallel`.

#### Single-face name assignment — `LLM_FACE_ASSIGNMENT`

Proposes a name for each face from a close crop, marked surrounding image, caption and available OCR evidence. Use [the single-face prompt](resources/prompts/face_assignment.json) and a model that accepts text and images. `HORIZONTAL_OFFSET` and `VERTICAL_OFFSET` are context margins in units of median OCR line height and default to `0`. It supports `sequential`, `page_parallel` and `document_parallel`. A returned usable name updates the face's person proposal.

#### Batch face name assignment — `LLM_BATCH_FACE_ASSIGNMENT`

Proposes names for faces in the same source region using one marked context image per eligible region. Use [the batch face prompt](resources/prompts/batch_face_assignment.json) and the same offset and dispatch settings as single-face assignment. `MAX_PEOPLE` defaults to `3` and limits the number of faces in a region eligible for assignment.

#### Entity matching — `ENTITY_MATCHING`

Resolves named faces and consolidated text clusters against PeopleGatorApp. Set `[DB_API]` as for export and use [the entity matching prompt](resources/prompts/entity_matching.json). It runs sequentially. The result is a selected or newly created app person, or an unresolved occurrence. Linked faces and mentions retain the person UUID for output.

### 4. Distributed document processing

PeopleGator can run as a document-processing service with a DocAPI-based REST API, a worker, and a client. The client submits documents and retrieves result archives through the API. The worker takes jobs from the API, runs the same [local `peoplegator` command](#2-peoplegator-processing-tool) with each job's inputs and engine configuration, and uploads the results.

```mermaid
sequenceDiagram
    participant C as Client
    participant A as PeopleGator API (DocAPI)
    participant W as Worker
    C->>A: Create job and upload inputs
    W->>A: Poll for job
    A-->>W: Job, input files and engine archive
    W->>W: Run peoplegator with engine configuration
    W->>A: Upload results and report completion
    C->>A: Poll and download result archive
```

#### PeopleGator REST API

Install `.[api]` for a standalone server. Set `DATABASE_URL` to a `postgresql+asyncpg://` connection, `BASE_DIR` to a writable data directory and `ADMIN_KEY` to a key for the configured prefix. Run `peoplegator_api` with that environment. The wrapper supplies these defaults for unset or empty values.

| Setting | Default |
| --- | --- |
| `SERVER_NAME`, `APP_VERSION` | `PeopleGatorAPI`, `1.0.0` (service metadata) |
| `APP_HOST`, `APP_PORT` | `0.0.0.0`, `8000` |
| `PRODUCTION`, `KEY_PREFIX`, `BASE_DIR` | `False`, `peoplegator`, `./peoplegator_api_data` |

Interactive API documentation is served at `/docs`. DocAPI manages keys, engine records, jobs and storage. [Pinned deployment settings](https://github.com/DCGM/DocAPI/blob/f4e54148a4fd9728f63b64f867c77efa7e3b44de/doc_api/README.md)

#### Engine registration and configuration

Use a management key to create keys with roles `user` and `worker` at `POST /v1/admin/keys`. Register an engine at `POST /v1/admin/engines`. For example, register the face detection configuration with the following fields.

```json
{"name": "faces", "version": "1", "description": "YOLO face detection", "active": true, "public": true}
```

Put the INI at the ZIP root as `config.ini` with any relative resources at their configured paths. Models may also be installed at absolute paths on the worker. Upload the ZIP with `PUT /v1/admin/engines/faces/1/files`. Job-level `engine_settings.outputs` selects `alto`, `page` and `renders` directories in the result archive. The engine registration supplies the configuration and files used by the worker.

#### Worker

Install `.[worker,tool]` and run the worker with its DocAPI URL and worker key. Set the environment variables in the example to your own service and credentials.

```bash
peoplegator_worker --api-url "$DOCAPI_URL" --api-key "$DOCAPI_WORKER_KEY" --device cpu
```

`--base-dir` defaults to `peoplegator_worker_data` and contains the job and engine directories. `--jobs-dir` and `--engines-dir` override their locations. `--polling-interval` defaults to one second. `--cleanup-job-dir` removes successful job directories and `--cleanup-old-engines` removes previous versions when downloading a replacement. The worker defaults to GPU and accepts `--device cpu` and `--gpu-id`. It accepts `--logging-level` (default `INFO`), `--logging-format`, `--logging-date-format` and `--log-file-path`.

#### Client

Install `.[client]`. Use a user key to list available engine names or submit input directories and optional metadata. With no `--engine-name`, DocAPI selects its default. The polling interval defaults to one second and the client log level to `INFO`. It extracts completed results into `--output` (default `./`).

```bash
peoplegator_client --api-url "$DOCAPI_URL" --api-key "$DOCAPI_USER_KEY" --list-engines
peoplegator_client --api-url "$DOCAPI_URL" --api-key "$DOCAPI_USER_KEY" \
  --engine-name faces --images input/images --alto-xmls input/alto \
  --metadata input/metadata.json --output output/job
```

Use `--page-xmls` for PAGE input. For explicit job output selection, use the Python client with `engine_settings`. This example requests enriched ALTO and annotated JPEGs.

```python
import os

from doc_api.connector import Connector
from processing_api.client import PeopleGatorClient

client = PeopleGatorClient(
    api_url=os.environ["DOCAPI_URL"],
    connector=Connector(os.environ["DOCAPI_USER_KEY"]),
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

### 5. Example outputs

#### Annotated page image

A representative page with a photograph and caption is shown below before and after the PeopleGator renderer. The annotated page uses a face region with sample landmark coordinates and a name supplied in the layout. The renderer draws a blue bounding box, marks the two eyes, nose and two mouth corners, and prints the recorded name above the box when present. The overlay is drawn on a copy of the input image.

![Original example page with a NASA portrait and caption, alongside the PeopleGator JPEG output with a blue face box and five colored landmark markers.](docs/images/face-render-example.jpg)

Photograph from NASA's public-domain collection, distributed as [scikit-image's astronaut sample](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut).

#### ALTO XML

This complete ALTO 4.4 example uses the page shown above, with an illustrative PeopleGatorApp identity. The face block references both its face `LayoutTag` and the person's `NamedEntityTag`. The two OCR `String` elements covered by the mention also reference that person tag. The face MODS record links to the photograph and the person MODS record, which contains the canonical name and app UUID.

```xml
<?xml version='1.0' encoding='utf-8'?>
<alto xmlns:xlink="http://www.w3.org/1999/xlink" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xmlns="http://www.loc.gov/standards/alto/ns-v4#">
  <Description>
    <MeasurementUnit>pixel</MeasurementUnit>
    <sourceImageInformation>
      <fileName>P0001</fileName>
    </sourceImageInformation>
    <Processing ID="IdOcr">
      <processingDateTime>2026-12-10T10:04:37.305229+00:00</processingDateTime>
      <processingSoftware>
        <softwareCreator>Project PERO</softwareCreator>
        <softwareName>PERO OCR</softwareName>
        <softwareVersion>v0.1.0</softwareVersion>
      </processingSoftware>
    </Processing>
    <Processing ID="AnnoPage">
      <processingDateTime>2026-12-10T10:04:37.305258+00:00</processingDateTime>
      <processingSoftware>
        <softwareCreator>Orbis Pictus</softwareCreator>
        <softwareName>AnnoPage</softwareName>
        <softwareVersion>0.0.1</softwareVersion>
      </processingSoftware>
    </Processing>
    <Processing ID="PeopleGator">
      <processingDateTime>2026-12-10T10:04:37.306583+00:00</processingDateTime>
      <processingSoftware>
        <softwareCreator>Orbis Pictus</softwareCreator>
        <softwareName>PeopleGator</softwareName>
        <softwareVersion>0.0.1</softwareVersion>
      </processingSoftware>
    </Processing>
  </Description>
  <Tags>
    <LayoutTag ID="photograph_001" TYPE="Structural" LABEL="Photograph">
      <XmlData>
        <mods:mods xmlns:mods="http://www.loc.gov/mods/v3" ID="MODS_PICT_0001">
          <mods:typeOfResource>still image</mods:typeOfResource>
          <mods:genre altRepGroup="genre-1" lang="eng">photograph</mods:genre>
          <mods:genre altRepGroup="genre-1" lang="cze">fotografie</mods:genre>
          <mods:physicalDescription>
            <mods:extent unit="pixels">512x512</mods:extent>
          </mods:physicalDescription>
          <mods:identifier type="uuid">uuid:cbcfae15-05ae-415f-a340-28e1e71e2a5b</mods:identifier>
          <mods:recordInfo>
            <mods:recordCreationDate>2026-10-19T12:00:00+00:00</mods:recordCreationDate>
            <mods:recordContentSource>AnnoPage v0.0.1</mods:recordContentSource>
            <mods:descriptionStandard>StandardNDK</mods:descriptionStandard>
            <mods:recordOrigin>machine-generated</mods:recordOrigin>
            <mods:recordInfoNote type="confidence">0.990</mods:recordInfoNote>
            <mods:recordIdentifier source="AnnoPage">uuid:94f33a4e-dc23-404b-b573-e2141454b513</mods:recordIdentifier>
            <mods:languageOfCataloging>
              <mods:languageTerm authority="iso639-2b">eng</mods:languageTerm>
              <mods:languageTerm authority="iso639-2b">cze</mods:languageTerm>
            </mods:languageOfCataloging>
          </mods:recordInfo>
        </mods:mods>
      </XmlData>
    </LayoutTag>
    <LayoutTag ID="face_001" TYPE="Structural" LABEL="face" DESCRIPTION="Eileen Collins">
      <XmlData>
        <mods:mods xmlns:mods="http://www.loc.gov/mods/v3" ID="MODS_FACE_0001">
          <mods:physicalDescription>
            <mods:extent unit="pixels">99x115</mods:extent>
          </mods:physicalDescription>
          <mods:typeOfResource>person faces</mods:typeOfResource>
          <mods:genre altRepGroup="genre-1">face</mods:genre>
          <mods:genre altRepGroup="genre-1" lang="eng">face</mods:genre>
          <mods:genre altRepGroup="genre-1" lang="cze">obličej</mods:genre>
          <mods:titleInfo supplied="yes">
            <mods:title>Eileen Collins</mods:title>
          </mods:titleInfo>
          <mods:relatedItem IDREF="MODS_PERSON_0001" otherType="info"/>
          <mods:relatedItem IDREF="MODS_PICT_0001" type="host"/>
          <mods:identifier type="uuid">uuid:4812610d-85c3-4400-af58-dce19d9e8a5f</mods:identifier>
          <mods:recordInfo>
            <mods:recordCreationDate>2026-10-19T12:00:00+00:00</mods:recordCreationDate>
            <mods:recordContentSource>PeopleGator</mods:recordContentSource>
            <mods:descriptionStandard>StandardNDK</mods:descriptionStandard>
            <mods:recordOrigin>machine-generated</mods:recordOrigin>
            <mods:recordInfoNote type="confidence">0.879</mods:recordInfoNote>
            <mods:recordInfoNote type="model.face-detection">yolo</mods:recordInfoNote>
            <mods:recordIdentifier source="AnnoPage">uuid:859199af-7f62-468b-a087-e3357cc63f0d</mods:recordIdentifier>
            <mods:languageOfCataloging>
              <mods:languageTerm authority="iso639-2b">eng</mods:languageTerm>
              <mods:languageTerm authority="iso639-2b">cze</mods:languageTerm>
            </mods:languageOfCataloging>
          </mods:recordInfo>
        </mods:mods>
        <pg:people-gator xmlns:pg="https://orbis.lib.cas.cz/ns/people-gator">
          <pg:key-points>
            <pg:points key="left-eye" x="233.00" y="151.00" unit="pixels"/>
            <pg:points key="right-eye" x="278.00" y="152.00" unit="pixels"/>
            <pg:points key="nose" x="258.00" y="176.00" unit="pixels"/>
            <pg:points key="left-mouth-corner" x="239.00" y="192.00" unit="pixels"/>
            <pg:points key="right-mouth-corner" x="273.00" y="193.00" unit="pixels"/>
          </pg:key-points>
        </pg:people-gator>
      </XmlData>
    </LayoutTag>
    <NamedEntityTag ID="person_001" LABEL="person" DESCRIPTION="Eileen Collins">
      <XmlData>
        <mods:mods xmlns:mods="http://www.loc.gov/mods/v3" ID="MODS_PERSON_0001">
          <mods:name type="personal" authority="peoplegator">
            <mods:namePart>Eileen Collins</mods:namePart>
            <mods:namePart type="given">Eileen</mods:namePart>
            <mods:namePart type="family">Collins</mods:namePart>
            <mods:nameIdentifier type="peoplegator">uuid:c5b07a71-cddf-4f4f-91ec-9dd365bac92c</mods:nameIdentifier>
          </mods:name>
          <mods:recordInfo>
            <mods:recordCreationDate>2026-10-19T12:00:00+00:00</mods:recordCreationDate>
            <mods:recordContentSource>PeopleGator</mods:recordContentSource>
            <mods:descriptionStandard>StandardNDK</mods:descriptionStandard>
            <mods:recordOrigin>machine-generated</mods:recordOrigin>
            <mods:recordIdentifier source="AnnoPage">uuid:4fa3717a-0c1f-494b-8bd9-5fbdd5c3fe5b</mods:recordIdentifier>
            <mods:languageOfCataloging>
              <mods:languageTerm authority="iso639-2b">eng</mods:languageTerm>
              <mods:languageTerm authority="iso639-2b">cze</mods:languageTerm>
            </mods:languageOfCataloging>
          </mods:recordInfo>
        </mods:mods>
      </XmlData>
    </NamedEntityTag>
  </Tags>
  <Layout>
    <Page ID="id_P0001" PHYSICAL_IMG_NR="1" HEIGHT="620" WIDTH="576">
      <TopMargin HEIGHT="48" WIDTH="576" VPOS="0" HPOS="0"/>
      <LeftMargin HEIGHT="620" WIDTH="32" VPOS="0" HPOS="0"/>
      <RightMargin HEIGHT="620" WIDTH="0" VPOS="0" HPOS="576"/>
      <BottomMargin HEIGHT="0" WIDTH="576" VPOS="620" HPOS="0"/>
      <PrintSpace HEIGHT="572" WIDTH="544" VPOS="48" HPOS="32">
        <ComposedBlock ID="id_P0001_CB0001" TYPE="Photograph" HEIGHT="512" WIDTH="512" VPOS="48" HPOS="32" TAGREFS="photograph_001">
          <GraphicalElement ID="id_P0001_GE0001" HEIGHT="512" WIDTH="512" VPOS="48" HPOS="32"/>
        </ComposedBlock>
        <TextBlock ID="block_caption_001" HEIGHT="40" WIDTH="512" VPOS="565" HPOS="32">
          <TextLine ID="line_001" BASELINE="32,589 440,589" VPOS="568" HPOS="32" HEIGHT="28" WIDTH="408">
            <String CONTENT="Eileen" HEIGHT="28" WIDTH="110" VPOS="568" HPOS="32" TAGREFS="person_001"/>
            <String CONTENT="Collins," HEIGHT="28" WIDTH="110" VPOS="568" HPOS="142" TAGREFS="person_001"/>
            <String CONTENT="NASA" HEIGHT="28" WIDTH="110" VPOS="568" HPOS="252"/>
            <String CONTENT="astronaut" HEIGHT="28" WIDTH="110" VPOS="568" HPOS="362"/>
          </TextLine>
        </TextBlock>
        <ComposedBlock ID="id_P0001_CB0002" TYPE="Face" HEIGHT="115" WIDTH="99" VPOS="117" HPOS="206" TAGREFS="person_001 face_001">
          <GraphicalElement ID="id_P0001_GE0002" HEIGHT="115" WIDTH="99" VPOS="117" HPOS="206"/>
        </ComposedBlock>
      </PrintSpace>
    </Page>
  </Layout>
</alto>
```

#### PAGE XML

This PAGE 2019 example represents the same page. The face's `ImageRegion` stores its polygon in `Coords` and its landmarks and page identity in `custom`. The OCR line's `TextLine/@custom` stores the mention with the same page identity. Its half-open span `[0, 14)` covers `Eileen Collins` in the transcription. The JSON attributes are formatted for readability.

```xml
<?xml version='1.0' encoding='utf-8'?>
<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15/pagecontent.xsd">
  <Metadata>
    <Creator>Pero OCR</Creator>
    <Created>2026-12-10T10:04:37.307168+00:00</Created>
    <LastChange>2026-12-10T10:04:37.307168+00:00</LastChange>
    <MetadataItem type="processingStep" name="Layout and text recognition" value="Pero OCR" date="2026-12-10T10:04:37.307168+00:00"/>
    <MetadataItem type="processingStep" name="Non-textual elements detection and analysis" value="AnnoPage v0.0.1" date="2026-12-10T10:04:37.307192+00:00"/>
    <MetadataItem type="processingStep" name="Face detection and analysis and named entity recognition" value="PeopleGator v0.0.1" date="2026-12-10T10:04:37.307200+00:00"/>
  </Metadata>
  <Page imageFilename="P0001" imageWidth="576" imageHeight="620">
    <ImageRegion id="photograph_001"
      custom='{
        "category": "Photograph",
        "detection_confidence": 0.99,
        "metadata": {
          "tag_id": "photograph_001",
          "mods_id": "MODS_PICT_0001",
          "mods_uuid": "cbcfae15-05ae-415f-a340-28e1e71e2a5b",
          "record_identifier": "94f33a4e-dc23-404b-b573-e2141454b513",
          "used_ai_models": {},
          "creation_date_time": "2026-10-19T12:00:00+00:00",
          "confidence": 0.99,
          "description": null,
          "caption": null,
          "topics": null,
          "color": null,
          "title": null,
          "tag_description": null,
          "continuing_line": null,
          "caption_lines_metadata": null,
          "reference_lines_metadata": null
        }
      }'>
      <Coords points="32,48 32,560 544,560 544,48 32,48"/>
    </ImageRegion>
    <TextRegion id="caption_001">
      <Coords points="32,565 32,605 544,605 544,565 32,565"/>
      <TextLine id="line_001" index="0"
        custom='{
          "heights": [
            20.0,
            6.0
          ],
          "text_entities": [
            {
              "mention_id": "text_mention_001",
              "type": "person",
              "name": "Eileen Collins",
              "start": 0,
              "end": 14,
              "page_identity": {
                "tag_id": "person_001",
                "mods_id": "MODS_PERSON_0001",
                "mods_uuid": "e41b380b-e1f9-457b-a4c8-50db3a06328b",
                "record_identifier": "4fa3717a-0c1f-494b-8bd9-5fbdd5c3fe5b",
                "used_ai_models": {},
                "creation_date_time": "2026-10-19T12:00:00+00:00",
                "confidence": null,
                "identity": {
                  "name": "Eileen Collins",
                  "peoplegator_id": "c5b07a71-cddf-4f4f-91ec-9dd365bac92c",
                  "other_ids": null,
                  "first_name": "Eileen",
                  "surname": "Collins"
                }
              }
            }
          ]
        }'>
        <Coords points="32,568 32,596 440,596 440,568 32,568"/>
        <Baseline points="32,589 440,589"/>
        <TextEquiv>
          <Unicode>Eileen Collins, NASA astronaut</Unicode>
        </TextEquiv>
      </TextLine>
    </TextRegion>
    <ImageRegion id="face_001"
      custom='{
        "category": "face",
        "detection_confidence": 0.879,
        "metadata": {
          "tag_id": "face_001",
          "mods_id": "MODS_FACE_0001",
          "mods_uuid": "4812610d-85c3-4400-af58-dce19d9e8a5f",
          "record_identifier": "859199af-7f62-468b-a087-e3357cc63f0d",
          "used_ai_models": {
            "model.face-detection": "yolo"
          },
          "creation_date_time": "2026-10-19T12:00:00+00:00",
          "confidence": 0.879,
          "left_eye_position": {"x": 233, "y": 151},
          "right_eye_position": {"x": 278, "y": 152},
          "nose_position": {"x": 258, "y": 176},
          "left_mouth_corner_position": {"x": 239, "y": 192},
          "right_mouth_corner_position": {"x": 273, "y": 193},
          "page_identity": {
            "tag_id": "person_001",
            "mods_id": "MODS_PERSON_0001",
            "mods_uuid": "e41b380b-e1f9-457b-a4c8-50db3a06328b",
            "record_identifier": "4fa3717a-0c1f-494b-8bd9-5fbdd5c3fe5b",
            "used_ai_models": {},
            "creation_date_time": "2026-10-19T12:00:00+00:00",
            "confidence": null,
            "identity": {
              "name": "Eileen Collins",
              "peoplegator_id": "c5b07a71-cddf-4f4f-91ec-9dd365bac92c",
              "other_ids": null,
              "first_name": "Eileen",
              "surname": "Collins"
            }
          }
        },
        "source_region": "photograph_001"
      }'>
      <Coords points="206,117 206,232 305,232 305,117 206,117"/>
    </ImageRegion>
  </Page>
</PcGts>
```

#### Face embeddings

The following is a face embedding record with a short illustrative vector. The writer emits a list of these records in JSON mode, or one complete record per line in JSON Lines mode.

```json
{
  "id": "uuid:4812610d-85c3-4400-af58-dce19d9e8a5f",
  "tag_id": "face_001",
  "page_uuid": "P0001",
  "category": "face",
  "source": null,
  "embedding": [0.6, 0.8],
  "processing_info": {
    "system": "PeopleGator", "version": "0.0.1",
    "datetime": "2026-10-19T12:00:00+00:00", "model": "example-model",
    "decimal_places": null, "precision": "torch.float32"
  }
}
```

## Part II — Technical documentation

### 1. System architecture

| Component | Responsibility and dependencies |
| --- | --- |
| Local command and parser | `user_scripts/parse_folder.py` resolves CLI and INI settings and writes file outputs. `people_gator/core/document_parser.py` owns the engine pipeline, app stages and checkpoint boundaries. |
| Layout and OCR | `people_gator/core/layout.py` represents documents and annotations and serializes layouts. pero-ocr supplies OCR primitives and native XML operations. AnnoPage supplies graphical-region metadata, provenance and embedding records. |
| Processing engines | `people_gator/engines/` owns detection, embedding, evidence selection, name assignment and person linking. `people_gator/text/` supplies reusable OCR chunking and source-offset mappings. |
| Inference | Ultralytics YOLO supplies face boxes and keypoints. timm and PyTorch perform local embedding inference. The shared LLM prompter uses the OpenAI SDK and engine-defined Pydantic response models. |
| App transport | `Connector` manages HTTP sessions and token refresh. `DatabaseApiService` owns endpoint payloads and response interpretation. PeopleGatorApp owns persisted document, annotation and person records. |
| Processing jobs | `processing_api/` wraps DocAPI. DocAPI owns key and engine administration, job state, worker leases, input storage and result download. The PeopleGator worker prepares and invokes the local processing subprocess. |

The local tool reads its software version from installed distribution metadata. Dependency revisions and the installed commands are declared in [package metadata](pyproject.toml).

### 2. Data model

A document owns ordered page layouts and text clusters. A page owns source regions and their OCR lines, plus face regions and text mentions. This relationship diagram shows where annotations retain references to their source data.

```mermaid
flowchart TD
    D["PeopleGatorDocument"] --> P["PeopleGatorPageLayout"]
    D --> C["PeopleGatorTextEntityCluster"]
    P --> R["Source region"]
    P --> F["PeopleGatorFaceRegionLayout"]
    P --> M["PeopleGatorTextEntityMention"]
    F -->|source_region| R
    F --> H["PeopleGatorFaceMetadata"]
    H --> W["PeopleGatorPageIdentity"]
    R -->|text region lines| L["Original OCR line"]
    M -->|source spans| L
    M -->|optional page identity| W
    C -->|original members| M
    C -->|consolidated person| I["PeopleGatorIdentity"]
    W -->|person| I
    I -.->|optional person UUID| A["PeopleGatorApp person"]
```

A face stores a polygon, detection confidence, original source region, facial landmarks and provenance. Optional embedding records belong to the face region. A mention stores the verbatim OCR name and context and one ordered span for each participating line. A span is a reference to the original `TextLine` and two half-open offsets into its transcription. The cluster holds the original mentions and a consolidated person identity.

The page identity holds page-local XML tag and MODS IDs and a reference to a person identity. The person holds the canonical name, optional name parts, life dates, descriptions, an app person UUID and authority IDs. Linking can share a person object across clusters and pages. On each page, agreeing occurrences with the same linked UUID share the first page identity in face-then-mention order after matching or PAGE loading. Individual faces, mentions and source spans keep their separate occurrence data. Distinct pages retain their own wrappers.

### 3. Document processing

The local CLI constructs a `PeopleGatorDocument` from layouts and optional metadata or loads a saved document. The parser builds engines from supported `METHOD` values in INI order and passes the original document to each engine through `process_document(document: PeopleGatorDocument) -> PeopleGatorDocument`. A single page uses the same interface with a single-page document. Page-granular algorithms run inside their engine.

```mermaid
flowchart LR
    L["Source layouts and metadata"] --> D["Document"]
    C["Saved checkpoint"] --> D
    D --> A["Optional app input and linked-person refresh"]
    A --> E["Configured engines in INI order"]
    E -.-> S["Optional stage checkpoints"]
    E --> X["Optional app export"]
    X --> F["Requested file outputs"]
```

The parser refreshes each distinct linked text person once when app access is configured. A completed engine returns the document for the next stage and the parser records its elapsed time. Checkpoints capture stage boundaries before final export. On resume, the saved index selects the next engine in the current configuration. The parser skips the initial app import on a resumed run and still performs linked-person refresh. At the end, app export uses the returned document, and the CLI writes XML, images and JSON according to the requested destinations.

### 4. Processing engines

#### Face localization and embedding

The YOLO stage batches the nonempty bounding-box crops of the selected regions on each page. It adds the crop origin to the resulting box and five keypoint coordinates, attaches the detected face to the original region and initializes an unnamed person identity.

The embedding stage aligns faces to the five-point ArcFace reference. The default DCGM path derives scale from landmark distances and rotation by singular value decomposition. It applies the inverse affine transform to the crop and resizes it with antialiased bilinear interpolation. The OpenCV path estimates a partial affine transform and warps directly to the target size. For an unusable landmark alignment, the engine resizes the bounding-box crop with bicubic interpolation. Inference uses RGB values scaled to `[-1, 1]`, the configured device and dtype and an evaluation-mode timm model. The output is L2-normalized in float32 and optionally rounded before storage. The default ArcFace points, in output pixels, are `[[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]]`.

#### OCR extraction and grouping

The line-aware chunker preserves reading order, treats line separators as synthetic characters and keeps a mapping from chunk intervals to the original lines. Chunks obey a character budget and can overlap within a page. The detector resolves each proposed name and context against original text using exact matching, offset-preserving normalization and bounded fuzzy matching, in that order. Normalization handles case, whitespace and line-break hyphenation. An accepted hit stores actual OCR substrings, and its span key consists of original line references and offsets. Existing occurrences take precedence and overlapping chunks resolving to the same span key contribute one occurrence. The engine publishes new mentions after the required chunk requests complete.

Clustering compares normalized canonical names and OCR aliases using RapidFuzz's `partial_token_sort_ratio`. It aggregates weighted name and alias scores and forms connected candidate groups above or at the configured threshold. The LLM partitions multi-mention groups using OCR context and other evidence. Singletons are represented locally. Existing clusters and linked mentions are protected. New cluster identities hold consolidated fields while member occurrences retain their original data.

#### Face evidence and name application

Caption evidence is derived from the assigned caption and original OCR span references. In the fallback branch, mentions whose original line polygons intersect the context crop form the surrounding collection. Other mentions on the page form the page collection. A prompt mention record contains the exact OCR `name` and `context`, nullable `proposed_name` and `description`, and an optional `cluster` with its consolidated name and descriptions and `provisional: true`. Each original face stays associated with its request in sequential, page-parallel and document-parallel dispatch.

A nonblank normalized name updates the target face. A null or blank proposal leaves the current assignment intact. A changed proposal on a shared identity gives the target face its own snapshot and, when needed, a new page-local wrapper. The snapshot retains existing app and authority IDs.

#### Person resolution

Matching processes eligible clusters and independently named faces in stable document order. Explicitly shared person objects resolve as a unit. A named face can join one relevant caption cluster when original caption spans establish the association and the face name matches a cluster name or alias. It searches app people by observed names and descriptions and reads complete records for retrieved candidates. The chosen candidate is determined by the structured decision, rather than a search score. The engine applies confirmed app records to the associated wrappers. The document retains creation receipts used to resolve retries of a matching unit.

### 5. LLM integration

`LLMBasedEngine` reads each configured UTF-8 prompt as a JSON object with at least one usable string role. Jinja renders the system and user templates with engine-owned evidence. Text and any image inputs form the Responses API messages. The request includes the model, reasoning effort and output-token allowance and uses a strict JSON schema generated from the engine's Pydantic response class. The base engine can load an optional `JSON_SCHEMA_PATH` relative to the INI. A supplied response class takes precedence, as it does for the five registered LLM engines.

| Engine | Template inputs and images | Structured response |
| --- | --- | --- |
| Text detection | `text`, the exact source-mapped chunk including line breaks. | `entities` contains `name`, `type: "being"`, nullable `info` and structured person fields, and `mentions` with verbatim `name` and contiguous `context`. |
| Text clustering | `entities`, a serialized JSON array of records with request-local one-based `index`, `name`, `aliases`, `description`, `context` and structured person fields. | `clusters` contains `name`, `short_description`, `long_description`, structured person fields and `entity_indices`. The indices partition the requested group. |
| Single-face assignment | `face_coordinates`, `caption_text`, `context_text`, `caption_entities`, `surrounding_entities`, `page_entities`. Images are the target crop followed by the surrounding image with a box around the target. | Nullable `name_in_text` and `name_normalized`. |
| Batch face assignment | Same caption and OCR evidence. `faces` replaces `face_coordinates` with descriptors `id`, `coordinates` and `color_name` in horizontal order. One image shows all marked targets. | `faces` entries echo the request ID and coordinate pair and return both nullable name fields. The engine correlates responses by ID and coordinates. |
| Entity matching | `name` with the source name, `context` with aliases, captions, descriptions and original occurrence details, and `entities` with hydrated app candidates indexed by zero-based `item_id`. | `action` is `select`, `create` or `unresolved`. The schema also supplies `source_is_person`, `item_id`, `name`, `reason`, `short_description`, `description` and the structured person fields. |

The shared structured person fields are `first_name`, `middle_names`, `surname`, `birth_date` and `death_date`. Dates use the supported precision `YYYY`, `YYYY-MM` or `YYYY-MM-DD`, and unavailable values are null. Matching verifies selected IDs, exact names and person type against the supplied candidates. Hydrated candidate evidence includes `entity_type`, `name`, `aliases`, short and long descriptions and the structured person fields. Creation uses the source name and evidence. The supplied matching prompt returns short and long Czech descriptions from the source and selected candidate facts. Face coordinates in LLM requests are integer percentages in the context image. The single and batch face templates use caption mentions when present and otherwise render the surrounding and remaining-page collections.

The prompter decodes completed responses and validates the JSON against the response model. Each request can use up to the configured attempt count. An incomplete response with the explicit `max_output_tokens` reason increases the next attempt's token allowance by the configured multiplier, rounded up. Parallel dispatch returns results in request order. Detection stages mentions until the required responses are usable. Clustering retains affected mentions as singletons when a usable partition is absent. Face assignment preserves existing names for requests without an accepted name, and matching can leave individual units unresolved. The original face can retain the rendered roles and raw response for each associated attempt.

### 6. Data serialization

#### Layout input and XML output

Layout loading retains the resolved order and original OCR line references. The page ID used to locate images is separate from the filename stem used in `page_order`. PAGE reload reconstructs face regions from `ImageRegion` annotations, restores text occurrences from PAGE 2019 line metadata, and rebuilds linked text clusters across pages by app UUID.

The default ALTO writer uses version 4.4. When enriching original ALTO it keeps OCR, layout IDs and references from the source. It appends a structural `LayoutTag` for each face block and a page-local `NamedEntityTag` for each linked person. The face's MODS record links to the source photograph when available and to the linked person's MODS record. Landmark coordinates are stored as PeopleGator extension elements. A linked mention adds the person tag to all existing `String` elements covered by its source spans. The tag and MODS IDs are allocated with existing source IDs reserved.

The PAGE writer uses PAGE 2019 by default. A face's JSON `custom` value carries its category, confidence, source-region ID and nested face metadata, including landmarks and page identity. A text occurrence is stored in the `text_entities` array of each participating `TextLine/@custom`. Each fragment contains `mention_id`, `type`, `name`, half-open `start` and `end` offsets, and `page_identity` or null. A multipart occurrence also stores zero-based `part` and `part_count`. Parts share an occurrence ID and repeat the same full OCR name and identity. The reader reassembles ordered spans and a page identity from the fragments.

The XML identifiers address page records. The app UUID identifies the person across pages and formats. ALTO MODS stores the canonical name, given/middle/family parts, dates and authority IDs in its person record. In MODS, the app ID uses identifier type `peoplegator` and the `uuid:` prefix, while Wikidata and NLCR IDs use `wikidata` and `nacr`. PAGE stores name parts, dates and identifiers in the nested person record. Life dates retain their stored precision. [Complete XML examples and field definitions](docs/OUTPUT_FORMATS.md)

#### JSON and checkpoints

The embedding writer emits the full AnnoPage `ObjectEmbedding` record with its software, model, precision and rounding metadata. Output order is page, face and embedding order. The face interaction writer emits an ordered list of `engine`, `prompt` and `response` records for each face, including an empty list for a face with no interactions. These vectors and interaction lists have separate JSON outputs and are retained in native checkpoints. The standalone text detection report groups source spans and names by original page.

When checkpointing is enabled, each stage directory includes `document.pkl` and `checkpoint.json`. The Pickle retains document objects, including source references, shared identities, cluster membership, linking receipts and any cached images. It must come from a trusted source and compatible PeopleGator installation. The JSON contains `document_id`, `engine`, zero-based `last_completed` and `next_step`; the latter controls resume. With checkpointing enabled, a controlled terminal text detection failure saves an unfinished stage with `unfinished: true` and `next_step` pointing to detection. Detection reuses accepted saved chunk responses that pass current validation and requests the remaining chunks before publishing mentions. [Stage layout and inspection options](docs/CHECKPOINTS.md)

### 7. External integrations

#### PeopleGatorApp communication

PeopleGator uses `/token/login` and `/token/refresh` for the authenticated app session. App face import looks up the document by its ID and library, then looks up each page by layout ID. It uses the returned source UUID to list faces and reads the linked entity for each face with a recorded entity ID. The layout model reconstructs geometry, landmarks and person snapshots. The parser appends the faces to their corresponding pages.

| Operation | Request and identity contract |
| --- | --- |
| Search and link a person | `GET /api/v1/search-people` retrieves candidates, and `GET /api/v1/people/{entity_id}` returns complete person data. Matching uses `POST /api/v1/people` to create and `PATCH /api/v1/people/{entity_id}` for changed person fields. |
| Register document and pages | Export looks up external document and page IDs within a library and creates missing records. The one-based document position becomes the page number on creation. Later requests address the returned page `source_id`. |
| Export faces | `POST /api/v1/faces` sends the page source ID, face identifier, pixel bounding box, five typed keypoints and export confidence `1`. Linked faces send the app person UUID and `entity_link_state: automatic`. Export checks the recorded person UUID with `GET /api/v1/entities/{entity_id}` and can use PUT at that UUID to create or replace the person record. |
| Export text mentions | `POST /api/v1/text-mentions` sends the page source ID, exact OCR name and context for each eligible occurrence. A linked occurrence includes the app person UUID and automatic link state. |
| Upload page artifacts | `PUT /api/v1/pages/{source_id}/image` uploads the JPEG, and `PUT /api/v1/pages/{source_id}/page-layout` sends the app layout payload. |
| Select embeddings for export | `GET /api/v1/face-models` supplies destination model identifiers and vector dimensions. Face export includes the first eligible nonzero vector per exact registered model identifier and matching dimension. |

The app person endpoints retain supported life-date precision. Matching applies confirmed fields and authority data to linked occurrences. The separate `peoplegator_merge_document_entities` command reads already stored entities by page, uses a structured LLM response to group entity positions, then sends the associated UUIDs and consolidated descriptions to `POST /api/v1/entities/{target_entity_id}:merge-batch`.

#### DocAPI communication

The API entry point sets PeopleGator environment defaults and delegates to DocAPI. The client creates a job, uploads the supplied images, selected XML format and metadata, polls job state and retrieves the result ZIP. The CLI returns status `0` for success, `1` for a failed listing or job pipeline and `2` for invalid command-line arguments. The worker wrapper handles leases and prepares the input and engine directories. PeopleGator's worker reads the engine's `config.ini` and passes paths and the device setting to the installed `peoplegator` command.

When a delivered metadata file contains `page_order`, the worker passes it through. Otherwise it adds an array of image filename stems in ascending DocAPI image order to a separate metadata file. DocAPI delivers metadata for jobs with `meta_json_required`. The worker passes ALTO or PAGE XML according to the job input flags and adds the selected `alto`, `page` and `renders` result paths from job settings. A zero subprocess exit status reports success. A nonzero status is recorded as a failed worker result with the command and exit status. DocAPI handles archiving, upload and job state changes.
