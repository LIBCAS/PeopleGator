# Architecture

PeopleGator processes digitized pages to detect faces, associate them with person identities, and export enriched document annotations. Planned development work is tracked in [TODO.md](TODO.md).

## Processing API

The processing API uses [DocAPI](https://github.com/DCGM/DocAPI). The client submits page images, ALTO/PAGE XML, and optional document metadata. A worker polls for jobs, obtains the inputs and processing configuration, runs PeopleGator, and returns the resulting files through the API.

```mermaid
flowchart LR
    C["Client"] -->|"Submit document"| A["Processing API (DocAPI)"]
    A -->|"Job + inputs"| W["Worker"]
    W -->|"Run processing"| P["PeopleGator"]
    P -->|"Result files"| W
    W -->|"Upload results"| A
    A -->|"Download results"| C
```

The entry points are `processing_api/client.py`, `processing_api/api.py`, and `processing_api/worker.py`.

## Database API

The database API is implemented in [PeopleGatorApp](https://github.com/DCGM/PeopleGatorApp). PeopleGator communicates with it over HTTP through `DatabaseApiService` in `people_gator/core/db.py`.

| Operation | Purpose |
| --- | --- |
| Import | Load previously stored face occurrences and assigned identities before processing. |
| Search and match | Find person entities using names proposed by the processing engines. |
| Export | Create document, page, face and linked text-mention records and upload page images and layout data. |

The service owns individual API operations and interprets their responses; `Connector` owns HTTP transport and authentication. Import/export and processing decisions remain with the calling workflow. For example, in [#76](https://github.com/LIBCAS/PeopleGator/issues/76) / [PR #77](https://github.com/LIBCAS/PeopleGator/pull/77), a GET wrapper and a UUID-addressed PUT wrapper belong in `DatabaseApiService`, while GET → conditional PUT → face export belongs in `export_document()`. The service may interpret or expose HTTP outcomes (including distinguishing not-found from request failure); the caller decides whether to create an entity after a confirmed not-found result. This describes ownership, not a change to the existing decoded-response-or-`None` contract: #76 deliberately defers distinguishing lookup failures from not-found.

Entity matching uses `DatabaseApiService.search_people()`, `get_person_info()`,
`create_person()` and `update_person()`. The service sends life dates as supplied
at year, month or day precision. The app returns complete person records on
successful person reads and writes. The matching engine decides which fields to
send and the document model applies confirmed records to shared identities.

The `[DB_API]` configuration defines the connection. The CLI switches `--import-from-app` and `--export-to-app` enable the corresponding stages. See [Database API](PROCESSING.md#database-api) for the connection settings.

## Processing architecture

The local script loads the INI configuration and constructs a `PeopleGatorDocument` from page images, source ALTO/PAGE XML, and optional JSON metadata. `DocumentParser` creates and runs the configured engines in INI section order.

When `[PARSE_FOLDER] PROCESSING_CHECKPOINTS` or `--processing-checkpoints` names
a directory, the parser saves the returned document and the next engine index after each
successful engine. For a controlled text detection failure, it also saves the
unfinished document with the failed engine as the next step.
`--resume-from-checkpoint` loads a trusted Pickle/JSON pair,
skips initial XML loading and app import, and runs the remaining engines using
the current configuration. See [Processing checkpoints and recovery](CHECKPOINTS.md).

```mermaid
flowchart TD
    CFG["INI configuration"] --> DP["DocumentParser"]
    IN["ALTO/PAGE XML + page images + metadata"] --> DOC["PeopleGatorDocument"]
    DOC --> IMP{"Import from app?"}
    IMP -->|Yes| LOAD["Import faces and identities"]
    IMP -->|No| DP
    LOAD --> DP
    DP --> ENG["Run configured engines"]
    ENG --> EXP{"Export to app?"}
    EXP -->|Yes| SAVE["Export document, pages, faces and linked text mentions"]
    EXP -->|No| XML["Write ALTO/PAGE XML"]
    SAVE --> XML
```

The available engines perform text entity detection and clustering, face detection, face embedding computation, LLM-assisted naming, and entity matching. See the [engine specifications](PROCESSING.md#current-engines).

### Processing implementation principles

The intended direction of processing responsibilities is:

```text
DocumentParser
    -> configured document-processing engines
        -> existing document/page/mention/cluster/identity models
        -> small shared utilities and existing service infrastructure
```

The parser orchestrates import, ordered engine execution, checkpoint boundaries
and export. Every document-processing engine has one external processing
entry point, `process_document(self, document: PeopleGatorDocument) -> PeopleGatorDocument`.
The engine receives the original document, which may contain a single page,
and returns the document for the next stage. Engines may process pages
internally and pass the original document to operations that use cross-page
context. Engine-specific decisions, evidence selection and final prompt
construction belong to that engine's module;
shared LLM infrastructure handles common template, request and response
operations, not specialized processing decisions.

Use existing domain models for genuine data access, manipulation and common
record serialization, and small stateless functions for reusable operations.
Engines should not depend on another engine's internal processing or prompt
construction. Avoid intermediary processing layers that only relocate complexity.

The independent `people_gator/text/` package owns reusable OCR chunking, source
mappings and normalization. Its chunker supplies source-mapped OCR chunks to the
text detection engine without mutating the document. The detector owns
`PeopleGatorDocument.text_chunks`, response reuse and mention publication. Each
chunk keeps its own history of shared prompter attempts and references to its
original page and OCR lines. The detector releases the chunks after successful
publication. See [chunker inputs, outputs and configuration](PROCESSING.md#reusable-text-chunking)
and [implementation rules](../AGENTS.md#implementation-style-and-scope).

## Data model

The main in-memory objects and their relationships are:

```mermaid
flowchart TD
    D["PeopleGatorDocument"] -->|"pages"| P["PeopleGatorPageLayout"]
    P -->|"regions"| S["Source region / photograph"]
    P -->|"regions"| F["PeopleGatorFaceRegionLayout"]
    F -->|"source_region"| S
    F -->|"face_metadata"| M["PeopleGatorFaceMetadata"]
    M -->|"page_identity"| I["PeopleGatorPageIdentity"]
    P -->|"OCR occurrences"| T["PeopleGatorTextEntityMention"]
    D -->|"clusters"| C["PeopleGatorTextEntityCluster"]
    C -->|"original members"| T
    T -->|"page_identity"| I
    C -->|"consolidated identity"| N["PeopleGatorIdentity"]
    I -->|"identity"| N
    N -.->|"optional peoplegator_id"| E["Person entity (PeopleGatorApp)"]
```

| Object | Important fields |
| --- | --- |
| Document | `id`, `name`, `library`, page layouts, text-entity clusters |
| Page layout | Page ID, image size, regions, text-entity mentions |
| Face region | Polygon, confidence, source-region reference, optional embedding records |
| Face metadata | Five landmarks, MODS/tag identifiers, provenance, page identity |
| Text mention | Verbatim OCR name and context, ordered original line spans, optional page identity |
| Text cluster | Original mention references and consolidated identity |
| Page identity | Page-local XML identifiers, provenance and a person identity reference shared by linked occurrences on the page |
| Person identity | Canonical name, optional parsed names, life dates and descriptions, optional app entity ID and external authority identifiers |


At the end of entity matching and after PAGE loading, each page shares the
first existing wrapper for each linked app ID whose person snapshots agree.
The page model owns this operation and local identifier allocation. The
document keeps existing person-level sharing across clusters and pages.
Face regions and OCR mentions retain their individual data and source references.
The document isolates a changed name proposal to the target face when person
information is shared. Explicit mention detachment leaves each detached
mention with its own wrapper for later independent assignment.

## Original object references

Use original objects throughout processing. Store the references an operation
needs and read their intrinsic attributes directly. At the output boundary,
derive the identifiers required by the consumer. An exception for stored
indices, copied IDs or other indirect references requires explicit requester
approval and a documented purpose, consumer, concrete failure, alternatives and
reason that direct references are insufficient.

A text chunk holds its original page, and OCR mappings and mention spans hold
the original line with half-open transcription offsets. These references
preserve occurrence identity when XML IDs repeat or are missing. Engines use
the references to select OCR and semantic context for requests. Model responses
use request-local identifiers for correlation.

## Repository responsibilities

| Component | Responsibility |
| --- | --- |
| `DocumentParser` and import/export functions (`people_gator/core/document_parser.py`) | Document import/export, the pre-engine refresh of existing linked text identities, configured engine orchestration and checkpoints. |
| Data models (`people_gator/core/layout.py` and other existing model modules) | Data representation, operations on their own data, relevant serialization (including ALTO/PAGE I/O) and existing layout/rendering functionality; not external service orchestration. |
| `people_gator/core/checkpoints.py` | Native Pickle/JSON checkpoint save and load. |
| `user_scripts/inspect_checkpoint.py` | Read-only CLI for selected JSON diagnostics from a checkpoint. |
| Processing engines (`people_gator/engines/`) | Their own processing algorithms, evidence selection and domain decisions; not another engine's internal algorithms or unrelated workflows. |
| `people_gator/engines/base.py` | Common processing-engine interfaces. |
| `people_gator/text/` | Reusable OCR chunking, canonical page mappings, offset-preserving normalization and text validation; independent of processing engines. |
| `people_gator/engines/face_detection.py` | YOLO detection in selected image regions; boxes and five landmarks. |
| `people_gator/engines/embedding.py` | Face alignment, local timm inference and structured embedding records on original face regions. |
| `people_gator/engines/face_assignment.py` | LLM-supported single/batch naming using images, captions and OCR text. |
| `people_gator/engines/entity_matching.py` | Candidate lookup, LLM identity decisions and consolidation of Czech descriptions, parsed names and life dates. Decides when to create or update an app person and which fields to send. |
| `people_gator/engines/llm.py` | Shared required-prompt validation, template/data key diagnostics, prompt assembly and structured LLM responses. |
| `Connector` (`people_gator/core/connector.py`) | HTTP transport, authenticated session and token refresh; not domain-specific entity, processing or export decisions. |
| Database API (`people_gator/core/db.py`) | Individual PeopleGatorApp operations, endpoint URLs, request payloads and response interpretation, including the fields returned by person operations. |
| `user_scripts/parse_folder.py` | Local processing entry point. |
| `processing_api/api.py`, `client.py`, `worker.py` | Processing job API, CLI client and worker based on DocAPI. |

## Related software and services

- [pero-ocr](https://github.com/DCGM/pero-ocr) supplies OCR layout primitives, regions and ALTO utilities.
- [AnnoPage](https://github.com/LIBCAS/AnnoPage) supplies page/layout and non-textual-region metadata, including contextual information such as captions.
- [DocAPI](https://github.com/DCGM/DocAPI) supplies job creation, upload/download, server administration, and worker/client wrappers.
- [PeopleGatorApp](https://github.com/DCGM/PeopleGatorApp) provides the person/face database API and the interface for reviewing and correcting assigned identities.
- The configured YOLO and LLM engines supply detection and contextual identification.

The pipeline links source-mapped text mentions and document-level clusters with faces and person identities. See the [processing overview](PROCESSING.md) for orchestration, the [engine specifications](PROCESSING.md#current-engines) for engine options and contracts, and [Output formats](OUTPUT_FORMATS.md) for ALTO/PAGE, in-memory and app persistence boundaries. Optional [checkpoints](CHECKPOINTS.md) preserve document state at an engine boundary. PAGE persists text occurrences and their page identities. Checkpoints also preserve cluster membership.
