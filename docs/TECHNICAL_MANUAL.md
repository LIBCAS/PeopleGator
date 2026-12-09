# PeopleGator technical manual

The [user manual](USER_MANUAL.md) covers installation and operation. Read the technical chapters below in order to follow a document from source layouts through the processing engines to its serialized outputs and external records.

| Chapter | Contents |
| --- | --- |
| [Architecture and data model](ARCHITECTURE.md) | Component ownership, service boundaries, job and processing diagrams, object relationships and identity lifecycle. |
| [Processing](PROCESSING.md) | Engine interface and selection, LLM request infrastructure, OCR chunking and face evidence, app operations, local and worker interfaces, and logging. |
| [Engine specifications](PROCESSING.md#current-engines) | Configuration, algorithms, input and output contracts, and exact request fields and response handling for each registered engine. |
| [Output formats](OUTPUT_FORMATS.md) | ALTO and PAGE parsing and serialization, identity and provenance, app writes, embedding files and per-face interaction records. |
| [Checkpoints](CHECKPOINTS.md) | Native document state, stage metadata, controlled text detection recovery, resume and inspection. |
| [Testing and extension](#testing-and-extension) | Development setup, regression suites and engine registration. |

## Interfaces and dependencies

[Package metadata](../pyproject.toml) defines the installed entry points, dependency extras and pinned upstream revisions. PeopleGator reads its runtime version from installed distribution metadata. Reinstall an editable package after a version change.

| Boundary | Ownership and contract |
| --- | --- |
| Local tool | `user_scripts.parse_folder.main()` reads local options, creates or resumes a document and writes file outputs after the parser returns. See the [local CLI reference](PROCESSING.md#processing-script). |
| XML and layout | pero-ocr supplies OCR layout primitives and ALTO utilities. AnnoPage supplies page, region and region-metadata models. PeopleGator adds its face and text annotations and identity serialization. See [output formats](OUTPUT_FORMATS.md). |
| Model execution | Ultralytics YOLO detects faces and landmarks. timm and PyTorch compute embeddings. The shared LLM prompter uses the OpenAI client with the configured Responses endpoint. See the [engine specifications](PROCESSING.md#current-engines). |
| Processing server | `processing_api.api.main()` provides environment defaults, then invokes DocAPI. DocAPI owns keys, engine registration, job state, input storage, worker leases and result download. See the [pinned server guide](https://github.com/DCGM/DocAPI/blob/f4e54148a4fd9728f63b64f867c77efa7e3b44de/doc_api/README.md). |
| Client and worker | `PeopleGatorClient` inherits DocAPI's submission and retrieval pipeline. `PeopleGatorWorker` inherits its polling, file preparation and reporting, then supplies a PeopleGator subprocess, effective metadata and output arguments for each leased job. See the [worker contract](PROCESSING.md#docapi-worker). |
| Person database | PeopleGatorApp owns person records and stored document annotations. `Connector` handles authentication and transport. `DatabaseApiService` owns endpoint payloads and response parsing. The parser and matching engine own the app workflows. See the [person operations](PROCESSING.md#person-api-operations) and [export contracts](OUTPUT_FORMATS.md#peoplegatorapp-face-export). |

The server applies the following values for unset or empty environment settings. `APP_VERSION` here identifies the API service. The Python distribution version comes from `pyproject.toml`.

| Variable | Wrapper default |
| --- | --- |
| `SERVER_NAME` | `PeopleGatorAPI` |
| `APP_VERSION` | `1.0.0` |
| `APP_HOST` / `APP_PORT` | `0.0.0.0` / `8000` |
| `PRODUCTION` | `False` |
| `KEY_PREFIX` | `peoplegator` |
| `BASE_DIR` | `./peoplegator_api_data` |

### App entity merge utility

`user_scripts.merge_document_entities.main()` looks up app pages by document ID and library, then reads each page's entities. Its JSON prompt supplies `system` and `user` templates. The prompter passes the `entities` array to Jinja with `id` (zero-based position), `name`, `short_description` and `long_description` per entity. The CLI takes the model and endpoint parameters directly and defaults to reasoning effort `low`, an initial output limit of `1000` and logging level `INFO`.

The structured response contains `groups`. Each group supplies `entity_ids`, `name`, `short_description` and `long_description`. Groups require at least two distinct positions, and a position can appear in at most one group. The first referenced entity provides the target UUID. The remaining UUIDs and the two consolidated descriptions go to `POST /api/v1/entities/{target_entity_id}:merge-batch`.

```json
{
  "source_entity_ids": ["b4d7e89a-91ee-4296-84d0-41aae470b0fc"],
  "description": "Consolidated description of the person.",
  "short_description": "Short description."
}
```

## Testing and extension

Use the [development installation and test modes](TESTING.md#how-to-run-tests). The guides there link regressions for layouts, LLM schemas, identity resolution, XML, checkpoints, app transfers and packaging. Regression tests use synthetic layouts and substitute model or service responses at the boundary. The runtime suite also invokes installed commands and an actual processing subprocess with synthetic input.

To extend the engine set, implement `DocumentProcessingEngine.process_document()` in the engine module and register its `METHOD` in `engine_factory()` in `people_gator/core/document_parser.py`. The base initializer supplies the configuration section, resource path base, device and logger. Use `LLMBasedEngine` for shared prompt loading and request handling when the engine uses an LLM. Keep engine-specific evidence and response application in the engine. Supply a per-engine specification and exercise the registered engine with representative layouts and the relevant model or service boundary mocked. See [processing responsibilities](ARCHITECTURE.md#processing-implementation-principles) and [test guidance](TESTING.md#how-to-write-new-tests).

Repository development follows the [issue workflow](ISSUE_WORKFLOW.md) and [release workflow](RELEASE_WORKFLOW.md).
