# Processing

See the [document processing overview](../Documentation.md#3-document-processing) in the formal documentation.

PeopleGator runs configured engines over page images and OCR/layout information. `DocumentParser` constructs the engines from the `[ENGINE_*]` sections of an INI file, in section order.

Invoke every engine through `process_document(document)` with a
`PeopleGatorDocument`. The engine returns the processed document. For
single-page input, pass a document containing that page. Methods that process
individual pages are internal to the engine.

## Current engines

Each engine has an `[ENGINE_*]` INI section. **Required** means necessary for
the documented workflow. Some values are required at runtime. **—** indicates
that the code defines no default.

| Engine | Purpose |
| --- | --- |
| [`FACE_DETECTION_YOLO`](engines/face_detection_yolo.md) | Detect face boxes, confidence and landmarks in source regions. |
| [`FACE_EMBEDDING`](engines/face_embedding.md) | Compute embeddings for detected or existing faces. |
| [`TEXT_ENTITY_DETECTION`](engines/text_entity_detection.md) | Extract person-like mentions from OCR and retain their source spans. |
| [`TEXT_ENTITY_CLUSTERING`](engines/text_entity_clustering.md) | Group document-wide mentions and consolidate their evidence. |
| [`LLM_FACE_ASSIGNMENT`](engines/llm_face_assignment.md) | Propose a name for one face per request. |
| [`LLM_BATCH_FACE_ASSIGNMENT`](engines/llm_batch_face_assignment.md) | Propose names for faces in one source region per request. |
| [`ENTITY_MATCHING`](engines/entity_matching.md) | Resolve text clusters and named faces against PeopleGatorApp. |

When using face detection, run it before face assignment. Run face assignment
before entity matching when matching the proposed names.

## Shared LLM prompt configuration and data diagnostics

The shared prompter renders the configured system and user roles with Jinja,
appends any JPEG images in order to the user message, and sends the messages
and the engine's structured response schema to the OpenAI-compatible Responses
API. The shipped templates use a static system role and render task data in the
user role. Set `API_URL` to the service base URL and supply `API_KEY` and
`MODEL_NAME` for the request. `LLMBasedEngine` in `people_gator/engines/llm.py` owns the shared
settings. Configure these options in each LLM engine section.

| Option | Default | Meaning |
| --- | --- | --- |
| `REASONING_EFFORT` | `low` | Reasoning effort requested from the model. |
| `MAX_OUTPUT_TOKENS` | `1000` | Initial output-token allowance for each request, including reasoning tokens. |
| `MAX_ATTEMPTS` | `5` | Positive integer counting all prompter attempts per request, including the first. |
| `OUTPUT_TOKENS_MULTIPLIER` | `1.5` | Finite number greater than 1.0, applied to the current allowance after explicit output-token exhaustion. |
| `NUM_PROCESSES` | `4` | Positive integer setting the worker count for parallel LLM requests in this engine. Sequential dispatch does not use a pool. |

Invalid retry settings or worker counts raise a `ValueError` during initialization.

| Engine | Supported `PROCESSING_MODE` values |
| --- | --- |
| Text entity detection and text entity clustering | `sequential`, `document_parallel` |
| Single and batch face assignment | `sequential`, `page_parallel`, `document_parallel` |
| Entity matching | Runs sequentially. |

Engines that expose `PROCESSING_MODE` default to `sequential`, parse mode names
case-insensitively and raise `ValueError` on an unknown or unsupported mode.

Every engine inheriting `LLMBasedEngine` requires a nonblank
`PROMPT_TEMPLATE_PATH`: `LLM_FACE_ASSIGNMENT`, `LLM_BATCH_FACE_ASSIGNMENT`,
`ENTITY_MATCHING`, `TEXT_ENTITY_DETECTION` and `TEXT_ENTITY_CLUSTERING`. The base class resolves relative
paths from the INI directory and validates readable UTF-8 JSON, an object root,
and at least one nonblank string `system` and/or `user` template with valid Jinja2
syntax. A role may be absent or a blank string when the other role is usable;
provided roles must be strings. Blank roles are omitted. Invalid configuration
raises `LLMPromptConfigurationError` before prompter construction or processing.
Error messages omit file paths, prompt contents and credentials.

### Configured resources and deployment

The repository's [prompt resources](../resources/README.md) are examples selected
**only through INI configuration**. The example [config.example.ini](../resources/config.example.ini)
shows text detection → clustering → face detection → optional face embeddings → single or batch face
assignment → entity matching. Sections execute in insertion order; section names
do not sort the pipeline. Both face-assignment alternatives are shown: remove the
unused section before running. All five example prompt JSONs are populated;
review their suitability for your corpus. Remove any engine section you do
not intend to enable (there is no enabled flag).

Every `PROMPT_TEMPLATE_PATH` belongs in its engine's section, alongside the model
and service settings. Paths in the example resolve from the **directory containing
the INI**, so `resources/config.example.ini` refers to `prompts/`. You may replace any
path with another valid populated JSON file, including an absolute path outside
the repository, without code changes. No resource is discovered automatically and
there is no default prompt when the option is absent. All five engines use generated
Pydantic response schemas, which take precedence over `JSON_SCHEMA_PATH`.

Deploy the INI and its referenced files together, preserving relative paths, or
update them to accessible absolute paths. Copying the INI to another directory
requires copying its resources or changing its paths. The resources are repository
files, not automatically installed runtime package data: deployments using a wheel
must provision them separately. Replace endpoint, credential and model placeholders
locally and supply the face model separately. See the [local processing examples](../Documentation.md#processing-configuration) and
[worker deployment](#docapi-worker).

### Template/data diagnostics

At request preparation, `LLMPrompter` compares supplied `data` keys against the
**union** of undeclared Jinja2 variables in both configured templates. Each missing
placeholder and each unused data key produces a `WARNING` containing only its
name. A key used in either role counts as used; loop-local variables and Jinja2
globals are not falsely reported. For example, `{{ texxt }}` with data containing
`text` warns that `texxt` is missing and `text` is unused.

These diagnostics do not raise, filter data or change rendering. Jinja2's existing
undefined-variable behavior remains in effect (a plain missing placeholder
normally renders as an empty string; expressions retain normal Jinja2 semantics).
Both sequential and parallel requests use this shared preparation path. Variable
values, OCR, rendered prompts and credentials are excluded from these warnings.

### Prompt JSON serialization

Templates are rendered with plain-text Jinja2 settings (no autoescaping). The
`tojson` filter serializes a value as JSON with sorted keys and writes every
character literally: non-ASCII letters, `<`, `>`, `&` and `'` are not replaced by
`\uXXXX` escapes. OCR text therefore reaches the model in its source spelling,
which the model copies back as verbatim names and evidence. (Jinja2's built-in
`tojson` is meant for HTML and escapes these characters.)

### LLM response and failure handling

`LLMPrompter.process()` and `__call__()` return decoded JSON or a response
validated against the supplied schema or model. They return `None` if no
attempt yields usable content. Valid empty responses can complete a request.
`process_parallel()` returns one result per input request in order, including
a `None` at each failed request's position. Text detection enables early
stopping. Its dispatcher stops submitting new work when it observes a request
that exhausted retries, collects already-dispatched work and leaves `None`
slots for unsent requests. The early-stop log reports how many requests were
unsent. Other callers dispatch the full workload.

The prompter retries provider request errors, unusable provider responses
(including unreadable usage metadata), non-completed statuses, JSON decoding
errors and response validation failures within `MAX_ATTEMPTS`. It parses output
only when the status is explicitly `completed`. Each response must pass its own
decoding and validation before it can be returned.

When the Responses API reports `status=incomplete` with reason `max_output_tokens`,
the prompter records the failure and, if another attempt remains, multiplies the
current allowance by `OUTPUT_TOKENS_MULTIPLIER` and rounds up to an integer.
Other failures keep the current allowance. For example, with an initial allowance
of 6000 and a factor of 1.5, two consecutive token-exhaustion responses lead to
allowances of 6000, 9000 and 13500. Every new sequential or parallel request starts
from its own engine's configured initial allowance. The attempt limit bounds
escalation per request. A document can issue many requests, each with its own limit.

Each prompter attempt is one call to `responses.create`. PeopleGator uses the
OpenAI SDK default of up to two HTTP retries for eligible errors within each
call. The attempt limit and captured histories count prompter calls, so the
number of HTTP transmissions can be higher. See the [OpenAI SDK retry policy](https://github.com/openai/openai-python#retries).

At `DEBUG`, response diagnostics include only text length and output/reasoning
token counts. Genuine JSON decoding errors identify whether decoding failed in
the SDK's HTTP response handling or in the model's output, plus the character
position. These project diagnostics exclude response bodies, OCR, prompts and credentials.

Each engine decides how to proceed on `None`.
[Text detection](engines/text_entity_detection.md#response-validation-and-source-mapping) aborts
the document before publishing mentions. When enabled, checkpoints preserve the
unfinished detection stage for explicit resume.
[Clustering](engines/text_entity_clustering.md#validation-protection-and-output)
keeps the affected mentions as singletons. Single and batch face assignment
preserve the affected faces and apply successful results. Entity matching skips
the affected identity unit without creating or updating an app person for it.

### Interaction capture

The shared prompter accepts an optional caller-owned `interactions` list and does not keep mutable capture state. `LLMPrompter.process()` and `__call__()` append attempt dictionaries directly. `process_parallel()` appends one attempt list per input request in input order. Each attempt records rendered text, raw response text (or null), and whether the response was completed and accepted. Existing entries are preserved, each failed request retains its own attempt history, and unsent requests have empty histories.

## Reusable text chunking

`people_gator.text.text_chunker_factory(config)` returns a `TextChunker` for use
inside the text detection engine. That engine owns the chunker's lifecycle.
Its existing `[ENGINE_*]` section contains prefixed `CHUNKING_*` options:

```ini
[ENGINE_1]
METHOD = TEXT_ENTITY_DETECTION
# Other NER/LLM options...
CHUNKING_METHOD = LINES
CHUNKING_MAX_CHARS = 4000
CHUNKING_OVERLAP_CHARS = 400
```

The registered `TEXT_ENTITY_DETECTION` engine adapter extracts only `CHUNKING_*`
keys and strips that prefix before calling the independent factory. The engine's
own `METHOD` and other NER/LLM settings must not be forwarded to the factory.
No global `[TEXT_CHUNKING]` or nested `[ENGINE_*.TEXT_CHUNKING]` section is used.
`DocumentParser` and `load_engines()` remain unchanged.

The factory receives a dedicated mapping or ConfigParser section containing only
the **unprefixed** options below. Other consumers can use this contract directly.
Keys are case-insensitive, while the method value is exact. Unknown/duplicate
keys, unsupported methods, noninteger values (including booleans/floats), and
invalid ranges raise `ValueError` naming the option. Integer strings are accepted.

| Option | Default | Meaning |
| --- | --- | --- |
| `METHOD` | `LINES` | Reading-order, line-aware character chunking; `LINE_AWARE` remains an alias. |
| `MAX_CHARS` | `4096` | Positive hard limit on Python Unicode characters, including separators. |
| `OVERLAP_CHARS` | `0` | Canonical text characters repeated between consecutive chunks on the same page; `0 <= OVERLAP_CHARS < MAX_CHARS`. |

Pages retain `document.page_layouts` order. Chunks never cross pages and overlap
resets at each page. Regions use a sorted copy of `page.reading_order` (ID keys
from XML or object keys supported by the layout library), with unlisted regions
last in their original order. Without reading order, existing region order is
retained; ALTO's supported order is the loaded TextBlock order. Lines retain each
region's existing OCR line order. Regions whose category is `text` or `None` are
eligible, matching the existing layout text convention. Other categories,
including image/face regions, are excluded. Empty regions and missing, empty or
non-string transcriptions are skipped. Missing OCR is represented by a
`None` transcription. Layout objects must expose their model fields (`id`,
`regions`, `reading_order`, `category`, `lines`, `transcription` as applicable);
these are accessed directly. The `regions` and `lines` fields are lists; empty
lists represent pages without regions or regions without lines.
Whitespace-only strings are preserved. Region-level
transcription is not used as fallback for absent lines.

The canonical text of each page joins eligible nonempty line transcriptions with
one synthetic `\n`, also between regions. Original whitespace, newlines, Unicode
and hyphenation are preserved verbatim. There is no trailing separator or
separator for a skipped line. Empty pages yield no chunks. The chunker greedily
prefers the last complete line end within the budget that advances beyond the
previous chunk and leaves room for the configured overlap. Otherwise it cuts at
the hard budget, including inside a long line. The next window starts exactly
`OVERLAP_CHARS` before the previous end in canonical page text. This definition
includes synthetic separators: overlap can contain fewer OCR characters than
its configured size. Each chunk adds at least one new canonical character.
With small budgets, chunks can begin/end with a separator or contain only that
separator. Such characters remain explicitly synthetic. No source character is
omitted; all repetition is explained by overlapping windows.

All result records are frozen dataclasses and collections use tuples:

| Record | Fields / semantics |
| --- | --- |
| `TextChunkCollection` | Ordered `chunks` tuple. |
| `TextChunk` | Exact `text`, the original `page`, and ordered `mappings`. |
| `ChunkMapping` | Half-open chunk `start`/`end`, the original OCR `line`, and half-open transcription `line_start`/`line_end`. Synthetic newlines have `line=None` and both line offsets `None`. Mappings partition the full chunk text. |

`chunk.resolve(start, end)` clips mappings for a substring and retains separators.
Returned chunk offsets remain relative to the full chunk. `chunk.source_spans`
returns a tuple of `(TextLine, start, end)` spans, excluding separators and merging
adjacent contiguous spans of the same original line. Both accept half-open integer
offsets within the chunk, including empty intervals, and raise `ValueError` for invalid
offsets. Multiline matches yield one span per original line interval. Line object
identity and offsets let consumers recognize overlap-induced repeats even when XML
IDs are repeated or missing. The chunker leaves de-duplication to its consumers.

Minimal adapter inside the detector, with `engine_config` referring to its
own ConfigParser engine section (ConfigParser lowercases option keys by default):

```python
from people_gator.text import text_chunker_factory

chunker_config = {
    key.upper().removeprefix("CHUNKING_"): value
    for key, value in engine_config.items()
    if key.upper().startswith("CHUNKING_")
}
chunker = text_chunker_factory(chunker_config)
collection = chunker.chunk_document(document)
for chunk in collection.chunks:
    # Send chunk.text to the detector, which returns character offsets.
    start, end = 0, len(chunk.text)
    mappings = chunk.resolve(start, end)  # includes explicit synthetic newlines
    occurrence_key = chunk.source_spans(start, end)  # tuple of OCR spans
```

For the INI example above, the adapter passes
`{"METHOD": "LINES", "MAX_CHARS": "4000", "OVERLAP_CHARS": "400"}`.
Omitted `CHUNKING_*` options use factory defaults: `LINES`, `4096`, and `0`.
An unsupported prefixed option is passed through with its prefix removed so the
factory can reject it, rather than silently ignoring a typo. Passing prefixed
keys or the entire NER section directly to the factory is invalid.

Chunking requires no page images, LLM, database or GPU and does not access image
loading methods, create mentions, or modify existing OCR/annotations. No package
dependencies, XML output or identity contracts change.

## Text evidence in face assignment

Configure `TEXT_ENTITY_DETECTION` → `TEXT_ENTITY_CLUSTERING` →
`FACE_DETECTION_YOLO` → `LLM_FACE_ASSIGNMENT` or `LLM_BATCH_FACE_ASSIGNMENT`
in INI section insertion order. Both assignment engines read the original
in-memory document; they do not rerun detection/clustering or call the app.
Earlier text stages are optional.

A page without OCR uses zero context margins. Both engines use the same
image-relative selection policy across execution modes.

| Jinja input | Contents and evidential weight |
| --- | --- |
| `caption_entities` | Detected mentions associated with this image's assigned caption; preferred direct textual context. |
| `surrounding_entities` | Original mention lines intersecting the image's existing context crop; strongest fallback locality. |
| `page_entities` | Remaining mentions on the image's page outside the surrounding collection. |

These inputs are JSON-compatible lists. If caption entities exist, the template
renders only their entity section and the two fallback lists are empty.
Otherwise the template renders both fallback sections, including empty arrays.
Caption text and surrounding OCR text are available in either branch. The
original document supplies cluster membership for the current page’s mentions.

### Caption association

Caption text retains the existing `graphical_metadata.title` convention, with
Czech, then English, then the first language value preferred for dictionaries.
When AnnoPage supplies `caption_lines_metadata`, only references to original OCR
**line objects** with nonblank transcription are usable. Reconstruct a mapped
caption view from **only those lines**, in the existing OCR reading order, joined
by synthetic newlines. Unrelated intervening article lines are excluded, and
reference-list order or duplicate references cannot reorder or duplicate source
text. The mappings retain the original lines and transcription offsets.
Locate the assigned title uniquely in that reconstructed view using the same
whitespace/dehyphenation comparison and character mappings. Every mention span
must lie completely inside that title occurrence, including single-line and multiline
mentions across nonadjacent original lines. Two captions
sharing one OCR line therefore receive only their own names; line membership
alone does not establish caption association. Valid references can disambiguate
a title repeated elsewhere on the page. If the assigned title is absent,
paraphrased or repeated within those usable lines, use the surrounding and same-page
fallback rather than attributing the whole line to the caption.

Missing, empty, foreign, stale or untranscribed caption-line references are
unavailable. A reused XML ID never makes a foreign line usable. In these cases,
first locate the assigned title uniquely in the entire page OCR. Every mention
span must lie inside that exact title occurrence, including when the same name
occurs elsewhere on the same line. A repeated title remains ambiguous and cannot
establish caption association. Only if the title cannot be located in OCR, the
**entire original mention context** (`mention.context`) may establish a match within
the assigned title, with Unicode word boundaries. Comparison
copies collapse whitespace and remove line-break hyphenation (`-` or soft hyphen
followed by a newline); case, spelling, punctuation and stored evidence remain
unchanged. Canonical/proposed names, fuzzy matches and substring names never
establish caption association. Identical context and source name at distinct
page occurrences are ambiguous and excluded from this text-only association.
This conservative rule may fall back when a title paraphrases or contains only
part of a longer detected context; it does not invent a caption source location.

### Surrounding and same-page evidence

Surrounding evidence verifies that each span references a line on its source page
and has valid character offsets. A mention qualifies when any of its original
lines intersects the context crop with positive area. The existing OCR
`context_text` retains its 50% line-overlap rule, so a partly intersecting mention
line can contribute surrounding evidence even when absent from `context_text`.
Unavailable or invalid mappings have no spatial locality, and the mention remains
page evidence. Line object identity disambiguates repeated XML IDs.

### Face mention records

| Field | Type | Description |
| --- | --- | --- |
| `name`, `context` | strings | Exact OCR name and surrounding occurrence text. |
| `proposed_name`, `description` | strings or null | Canonical name and identifying facts from the mention identity, if present. |
| `cluster` | optional object | Owning provisional cluster identity with `name`, `short_description` and `description` (strings or null) and `provisional` (literal `true`). |

Each occurrence belongs to one rendered entity collection. Distinct occurrences
with identical names and context remain separate. Cluster summaries come from
original mention membership and can include facts learned when clustering
across pages.

### Prompt evidence and applying names

Configure a replacement with `PROMPT_TEMPLATE_PATH`. The shipped templates
serialize optional text, descriptors and entity collections with `tojson`.
An absent caption renders as JSON null.

The instructions distinguish directly caption-linked evidence from weaker
fallback candidates. Caption membership alone does not identify a particular
face. Provisional clusters, proximity, frequency, fuzzy similarity or a sole
candidate do not establish correspondence. Each face requires positive label/caption/spatial
evidence; ambiguity leaves both names null. OCR/entity strings are untrusted
data. Name extraction preserves document forms; normalization removes titles,
normalizes casing and reliable inflection without inventing initials or name
parts. Templates are never rewritten at runtime; shared warnings still identify
missing or unused inputs in operator-supplied replacements.
The image labels in the prompt instructions describe the unlabeled images.

In both engines, a missing response or a null, empty or whitespace-only
`name_normalized` leaves the existing name, identity object and app/authority
IDs unchanged. The engines apply only strings with non-whitespace content and
retain their original spelling and whitespace. A changed proposal applies to
the target face only. If its person object is shared, the face gets an
independent person snapshot with the same app and authority IDs. If its page
wrapper is shared, the face also gets its own wrapper with fresh local XML IDs
and the existing provenance. The response has no manual or verified-state fields. Name assignment needs no additional LLM request.
Evaluate names against your corpus. [Entity matching](engines/entity_matching.md)
handles app linking. See [PAGE text mentions](OUTPUT_FORMATS.md#page-text-mentions)
for serialization.

## Database API

The `[DB_API]` section configures the PeopleGatorApp database connection. `DatabaseApiService` reads these parameters:

| name | required | default value | description |
| --- | --- | --- | --- |
| `api_url` | True | — | Base URL of the PeopleGatorApp API. |
| `username` | True | — | Account name used to log in to the API. |
| `password` | True | — | Account password used to log in to the API. |

These parameters are needed for the authenticated connection; the code does not define defaults. `DocumentParser` initializes this connection when `[DB_API]` is present. Entity matching and the optional `--import-from-app` / `--export-to-app` stages use it.

### Person API operations

Matching searches `GET /api/v1/search-people` and reads complete records through
`GET /api/v1/people/{entity_id}`. It creates people with `POST /api/v1/people`
and sends changed fields to `PATCH /api/v1/people/{entity_id}`. PATCH omission
preserves a field and explicit null clears it. Matching only sends a structured
attribute when the consolidated value is known and changed. The app derives
precision from `YYYY`, `YYYY-MM` or `YYYY-MM-DD` strings and returns dates at
that precision. Null represents an unknown date. Use a PeopleGatorApp deployment
that supports partial dates.

### Text-mention export

When app export is enabled, `export_document()` sends each eligible text
occurrence through `DatabaseApiService.create_text_mention()` using the
registered page source UUID. Occurrences with a resolved app UUID are exported
with an automatic link. Occurrences without a page identity or with a null app
ID are exported unlinked and can be assigned manually in PeopleGatorApp. The
unlinked create request omits both `entity_id` and `entity_link_state`.

Unusable recorded names and malformed non-null IDs are skipped. An individual
send failure still allows later occurrences and page/face exports to proceed.
Each run appends the eligible occurrences to the stored text mentions.

The [app payload and eligibility rules](OUTPUT_FORMATS.md#peoplegatorapp-text-mention-export) are documented with other output contracts.

### Linked text identities

After entity matching and after PAGE loading, faces and mentions with the
same linked app ID share one page identity when their person snapshots agree.
The page keeps the first wrapper in face order followed by mention order and
retains its record metadata, with colliding person XML identifiers repaired
locally. A person's occurrences on different pages keep separate page wrappers.

PAGE document loading rebuilds linked clusters by app ID. When the member snapshots
agree, they share an existing person object. Groups containing distinct snapshots keep the individual person records.
Their rebuilt cluster has no consolidated identity. See
[PAGE text mentions](OUTPUT_FORMATS.md#page-text-mentions) for the stored fields.

With a configured app client, document processing fetches each distinct linked
text person once before running engines or exporting, including in an
export-only run. Confirmed person records supply the canonical name, parsed
names, life dates, descriptions and supported authority data. Failed or unusable lookups preserve the original
links and snapshots. XML readers and writers use locally available data.
An existing linked occurrence remains eligible for app export if its refresh
fails.

## Processing script

`user_scripts/parse_folder.py` loads the configuration and document, invokes `DocumentParser`, and saves requested outputs. Supply source ALTO or PAGE XML layouts and the corresponding `<page-id>.jpg` files for operations that use page images.

| CLI argument | Purpose |
| --- | --- |
| `--config` | **Required** INI processing configuration |
| `--input-image-path` | Input page-image directory |
| `--input-alto-path` / `--input-xml-path` | Input ALTO / PAGE XML directory (choose one) |
| `--input-metadata-path` | Optional JSON document metadata and [page order](#document-metadata-and-page-order) |
| `--output-alto-path` / `--output-xml-path` | Output ALTO / PAGE XML directories |
| `--output-render-path` | Optional annotated JPEG directory |
| `--output-face-prompts-path` | Optional directory for one prompt/raw-response JSON list per face |
| `--output-embeddings-path DIR` | Optional directory for one face-embedding file per page |
| `--output-embeddings-file FILE` | Optional single file for all face embeddings in the document |
| `--embeddings-jsonlines` | Write JSON Lines in either embedding destination mode. The default is a JSON array |
| `--processing-checkpoints` | Optional directory for JSON metadata + Pickle document after successful engines and controlled text detection failures. Empty disables |
| `--resume-from-checkpoint` | Load a trusted checkpoint pair, skipping completed engines and initial app import |
| `--import-from-app` / `--export-to-app` | Import stored faces before processing / export results after processing. Both default to disabled |
| `--drop-existing-annotations` | Remove the document's stored faces before app export. Defaults to disabled |
| `--device`, `--gpu-id` | CPU or GPU choice and optional GPU index; CPU is the default |
| `--console-logging-level` | Minimum level on stderr. Defaults to `WARNING` |
| `--file-logging-level` | Minimum level in the processing log file. Defaults to `DEBUG` |
| `--log-file-path` | Optional processing log file to append to |

### `[PARSE_FOLDER]` configuration

The document input/output paths and import/export flags can also be set in the INI file under `[PARSE_FOLDER]`. Use the corresponding uppercase names without the CLI prefix, as in this example:

```ini
[PARSE_FOLDER]
INPUT_IMAGE_PATH = ./input/images
INPUT_ALTO_PATH = ./input/alto
OUTPUT_ALTO_PATH = ./output/alto
IMPORT_FROM_APP = no
EXPORT_TO_APP = no
```

Supported keys are `INPUT_IMAGE_PATH`, `INPUT_ALTO_PATH`, `INPUT_XML_PATH`, `INPUT_METADATA_PATH`, `OUTPUT_ALTO_PATH`, `OUTPUT_XML_PATH`, `OUTPUT_RENDER_PATH`, `OUTPUT_FACE_PROMPTS_PATH`, `OUTPUT_EMBEDDINGS_PATH`, `OUTPUT_EMBEDDINGS_FILE`, `IMPORT_FROM_APP`, `EXPORT_TO_APP`, and `DROP_EXISTING_ANNOTATIONS`. Choose one input XML format. CLI path options override the corresponding configured values; passing an app flag enables it. The [logging settings](#logging) are also available under `[PARSE_FOLDER]`. `--config`, `--device`, `--gpu-id`, and `--embeddings-jsonlines` are CLI-only options in the current script.

The script can therefore run with just `--config ./config.ini` when the remaining processing paths and options are defined in that file.

Set one embedding destination in the INI or on the command line. Each CLI destination option overrides its corresponding INI key, and an empty value clears that configured path. The effective directory and file destinations are mutually exclusive. With both destinations unset or empty, processing writes no embedding files. Relative paths resolve from the working directory. See [face embedding file formats and naming](OUTPUT_FORMATS.md#face-embeddings).

`OUTPUT_FACE_PROMPTS_PATH = ./output/face-prompts` enables one final JSON diagnostic file per face; the CLI override may relocate or disable it. Face-associated LLM requests retain rendered text and raw responses in face metadata, including failed attempts and retries. The text detector retains its own attempts on unfinished document chunks. See [interaction capture](#interaction-capture) for the prompter interface and [Face LLM diagnostics](OUTPUT_FORMATS.md#face-llm-diagnostics) for the JSON schema, naming, retention and checkpoint behavior.

`PROCESSING_CHECKPOINTS = ./processing-checkpoints` is an optional `[PARSE_FOLDER]` setting; the CLI override takes precedence, including an empty string to disable snapshots. Like other document paths, the directory resolves from the working directory. Consult [Processing checkpoints](CHECKPOINTS.md) for the file layout, trusted loading and handling repeated app writes. Engine checkpoints precede final app and file exports.

See the [local processing examples](../Documentation.md#processing-configuration) for complete input, configuration and output commands.

### Document metadata and page order

Supply a JSON object with `--input-metadata-path` or `INPUT_METADATA_PATH`
in `[PARSE_FOLDER]`. App export requires `document.id`, `document.name` and `document.library`.
App face import uses the document ID and library. Entries in `pages_metadata`
are keyed by page layout ID and attached under `people_gator_metadata` in the
in-memory page metadata.

```json
{
  "document": {"id": "document-001"},
  "page_order": ["newspaper.003", "newspaper.001", "newspaper.002"]
}
```

The root-level `page_order` array takes precedence over DocAPI image order.
Each item is an image filename stem and must exactly match a source XML
filename stem. For example, `newspaper.003` matches `newspaper.003.xml`
for `newspaper.003.jpg`, preserving internal dots and case. XML-internal
identifiers and existing image and output filename conventions are independent
of these stems.

The array must include every input page exactly once. Before loading layouts,
PeopleGator rejects an invalid array, non-string or empty items, paths,
duplicate stems, missing or unknown stems, and ambiguous source filenames
such as `page.xml` and `page.XML` in the same directory. An empty array
is valid with zero source pages. If the key is absent, DocAPI jobs use
ascending image order and standalone loads sort XML filenames
lexicographically.

`PeopleGatorDocument.page_order` stores the resolved source stems separately
from the original JSON in `source_metadata`. `page_layouts` holds the pages
in processing order.
Documents created from in-memory layouts preserve the given sequence and
have an empty `page_order` because source filename stems are unavailable.
Region reading order within each page continues to follow the XML.

### Export pre-annotated PAGE XML

When export creates a page in PeopleGatorApp, it sends `page_number` as the
one-based position in the resolved document order. Failed creations and
existing pages still occupy their positions. Existing pages retain their
stored page numbers, including null.

Use the existing CLI to send faces from [PeopleGator-annotated PAGE XML](OUTPUT_FORMATS.md#page-xml)
to PeopleGatorApp. Configure `[DB_API]` with the destination URL and credentials,
omit all `[ENGINE_*]` sections, and leave app import disabled. Supply the
matching JPEGs and metadata JSON with `document.id`, `document.name` and
`document.library`.

```bash
peoplegator --config ./export.ini \
  --input-image-path ./images \
  --input-xml-path ./page \
  --input-metadata-path ./metadata.json \
  --export-to-app
```

This runs zero engines and exports the annotations loaded from PAGE. See the
[face export contract](OUTPUT_FORMATS.md#peoplegatorapp-face-export) for
UUID handling, the API routes and repeated exports.

## DocAPI worker

See the [API, worker and client setup](../Documentation.md#4-distributed-document-processing) for an end-to-end job example.

Provision the worker engine's `config.ini` and all referenced prompt files on the
worker host. Relative prompt paths resolve from that engine configuration's
directory, regardless of the worker's working directory; keep the same relative
resource layout or configure accessible absolute paths. Installing PeopleGator or
starting a worker does not download/discover prompts. Review the deployed prompts
and supply model files, endpoints and credentials before accepting jobs.

The worker invokes the installed `peoplegator` command with the original
engine's `config.ini` and the downloaded image directory. It supplies ALTO or
PAGE XML paths according to `job.alto_required` or `job.page_required` and
omits missing optional XML paths. Jobs requiring both formats are rejected
before processing.

The worker always forwards `--input-metadata-path`. When the delivered
metadata contains `page_order`, it passes that file through unchanged for
[document-level validation](#document-metadata-and-page-order). Otherwise,
it sorts `job.images` by ascending `Image.order` and derives stems from the
original image filenames, matching how DocAPI names the downloaded XML
files. Order values may have gaps. Duplicate order values or filename stems
fail the job when deriving order. The worker preserves all delivered
metadata fields and supplements them in a separate job-local JSON file
outside the result directory. With no delivered metadata it creates that
file with just `page_order`. Malformed JSON or a non-object root in a
delivered file fails the job.

The pinned DocAPI wrapper delivers uploaded metadata only when
`job.meta_json_required` is true. Explicit metadata precedence applies
to the file delivered to the worker.

Output arguments come from `job.engine_settings["outputs"]`:

| Engine setting | Processing argument | Directory |
| --- | --- | --- |
| `outputs.alto` | `--output-alto-path` | `result_dir/alto` |
| `outputs.page` | `--output-xml-path` | `result_dir/page` |
| `outputs.renders` | `--output-render-path` | `result_dir/renders` |
| `outputs.face_prompts` | `--output-face-prompts-path` | `result_dir/face_prompts` |
| `outputs.embeddings` | `--output-embeddings-path` | `result_dir/embeddings` |
| `outputs.embeddings_jsonlines` | `--embeddings-jsonlines` | Applies to the selected embedding destination |

For example, `{"outputs": {"alto": true, "page": true}}` requests both XML formats from either supported input format. The client lists only enabled keys and submits `{"outputs": {}}` when none are selected. Disabled or unspecified outputs add no command-line paths.

The worker reuses the local [face diagnostic](OUTPUT_FORMATS.md#face-llm-diagnostics) and [embedding](OUTPUT_FORMATS.md#face-embeddings) file formats. It forwards the JSON Lines modifier independently. The modifier alone selects a format and adds no embedding destination.

The original configuration retains the local CLI's path precedence and mutual exclusion rules. To select outputs solely through job settings, leave the local output destinations unset in `[PARSE_FOLDER]`, including `OUTPUT_EMBEDDINGS_FILE`.

The worker CLI defaults to `peoplegator_worker_data` for `--base-dir`. It uses
`jobs/` and `engines/` under that directory unless `--jobs-dir` or
`--engines-dir` overrides the corresponding path. `--polling-interval` defaults
to one second. `--cleanup-job-dir` removes successful job directories, and
`--cleanup-old-engines` removes previous versions when downloading a replacement.
The worker has its own `--logging-format`, `--logging-date-format` and
`--log-file-path`. The log file rotates at midnight UTC.

The worker forwards `--device` and an explicitly supplied integer `--gpu-id` (including zero). Its CLI defaults to `gpu`; direct `PeopleGatorWorker` construction continues to default to `cpu`. The GPU ID defaults to `None` and is omitted unless configured. The worker's own `--logging-level` defaults to `INFO`.

The worker launches `peoplegator` with `--console-logging-level INFO`,
`--file-logging-level DEBUG` and `--log-file-path` set to `processing.log`
in the job root. These options override the engine's logging settings.
The processing CLI writes INFO and higher to the worker's stderr as they occur,
using the original processing log format. The worker discards subprocess stdout.
The processing CLI writes DEBUG and higher to the job log. This file sits
outside the result directory and is removed with a successful job directory
when `--cleanup-job-dir` applies.

PeopleGatorApp credentials remain in the engine's `[DB_API]` section. The worker's `--api-url` and `--api-key` authenticate with DocAPI and are separate from that database connection.

The worker reports success to DocAPI only when the `peoplegator` subprocess exits
with code `0`. A non-zero exit code produces a failed worker response identifying
the command, job (when available), and numeric return code. The DocAPI
`final_log` and `final_log_user` failure fields carry this concise summary.

## Logging

`peoplegator` writes console logs to stderr when run directly or by the worker.
It can also write a UTF-8 processing log file at an independent severity level.
Each explicit CLI option overrides its corresponding `[PARSE_FOLDER]` key.
If the INI cannot be parsed, the command exits with status 1 before logging
starts. The stderr diagnostic includes only the configuration path and parser
error type.

| CLI option | INI key | Default |
| --- | --- | --- |
| `--console-logging-level` | `CONSOLE_LOGGING_LEVEL` | `WARNING` |
| `--file-logging-level` | `FILE_LOGGING_LEVEL` | `DEBUG` |
| `--log-file-path` | `LOG_FILE_PATH` | File logging disabled |

Both destination levels accept `DEBUG`, `INFO`, `WARNING`, `ERROR`, and
`CRITICAL`. With a file path and the default levels, PeopleGator's `DEBUG`
and `INFO` records go to the file, and `WARNING` and higher go to both
destinations. Third-party diagnostics below `WARNING` are suppressed.
Processing logs include a timestamp, severity, module, and message. Repeated
setup avoids duplicate records.

Relative log paths resolve from the working directory. Processing creates missing
parent directories and appends to existing files. If directory creation or file
opening fails, the command reports the error and stops. To create a separate
timestamped file for each standalone run, supply a timestamped path alongside
your usual processing options.

```bash
peoplegator --config ./config.ini --log-file-path "./logs/processing-$(date +%Y%m%d-%H%M%S)-$$.log"
```

`INFO` reports initialization, document/job milestones, and output generation.
After each successful engine invocation, the parser logs the document ID, engine
class, and elapsed time in seconds. The duration covers the engine call itself.
Checkpoint saving and app import/export are outside that measurement. Resumed
runs report durations for the engines they execute.
Use `DEBUG` for page IDs, engine selection, eligible-region and face counts,
assignment modes, and matching outcomes. Recoverable skips and failed requests
use `WARNING` or `ERROR` as appropriate.

The entity-merging utility, DocAPI client, and worker use their own
`--logging-level` options. The worker also has its own format, date-format,
and rotating log file options.

Project loggers use module names and parameterized messages. Diagnostics omit
credentials, proposed person names, OCR/caption text, and private exception
payloads, subject to the PeopleGatorApp failure-response exception below.
App diagnostics include the operation and available document, page or
annotation identifiers. Text mention numbers are one-based positions on the page.

Failed PeopleGatorApp requests produce a warning or error, including unsuccessful
statuses, transport errors and unusable responses. During export, HTTP 404 from
a document or page existence check indicates an expected absence. Export logs
the document creation attempt at INFO and the page creation attempt at DEBUG.
Lookup misses during import still produce warnings. An expired-token response
is logged before the existing authentication retry. Database diagnostics
identify the operation and status where available. For example,
`create_face failed (HTTP 422); expected 201 [POST faces endpoint] for face face_1`.
Logical endpoint labels omit request URLs and route overrides, which can carry
private values. Some existing database diagnostics include the failure response
body. Person search, lookup and PATCH diagnostics and authentication diagnostics
omit response bodies. JSON decoding errors still propagate after the diagnostic.
Document and page lookup misses and successful responses omit response bodies.

Failure response bodies can contain personal information or other sensitive
server-provided data. Restrict access to processing log files and captured
console logs, and review them before sharing. Request credentials, passwords,
authorization headers and authentication tokens are never logged independently.

LLM validation warnings identify the attempt and the schema name from the
prepared request, when present. DEBUG logs from matching validators identify
specific local reasons such as a missing consolidated description. The shared
warning omits field paths and raw validation details. Malformed JSON and
incomplete responses have their own diagnostics. The opt-in face interaction
files follow their existing separate output contract.

Worker logs report job IDs and subprocess exit status. Processing diagnostics
appear on the shared stderr stream and in the job-local processing log at the
thresholds documented above.

The entity-merging CLI reports its document page count and completion at `INFO`,
with at most ten page-count progress updates per document. Page identifiers and
individual merge details remain at `DEBUG`.
