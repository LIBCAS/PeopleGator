# `TEXT_ENTITY_DETECTION`

`LLMTextEntityDetectionEngine` receives and returns the same document, runs the
independent chunker when the document has no saved chunks, and attaches unresolved
mentions to page layouts after all required requests succeed. It
needs processing extras and the configured OpenAI-compatible Responses service;
it never loads images or requires GPU inference or PeopleGatorApp credentials.

## Configuration

Configure it in ordinary engine order, for example in an INI under `resources/`:

```ini
[ENGINE_1]
METHOD = TEXT_ENTITY_DETECTION
API_URL = https://example.invalid/v1
API_KEY = your-service-key
MODEL_NAME = your-model
PROMPT_TEMPLATE_PATH = ./prompts/text_entity_detection.json
REASONING_EFFORT = low
MAX_OUTPUT_TOKENS = 2000
MAX_ATTEMPTS = 5
OUTPUT_TOKENS_MULTIPLIER = 1.5
PROCESSING_MODE = sequential
NUM_PROCESSES = 4
CHUNKING_METHOD = LINES
CHUNKING_MAX_CHARS = 4000
CHUNKING_OVERLAP_CHARS = 400
MENTION_MATCH_SCORE_CUTOFF = 80
```

This example starts each chunk request at `2000` output tokens. The default
initial allowance is `1000`, and `REASONING_EFFORT` defaults to `low`. The
`MAX_ATTEMPTS` setting accepts positive integers and defaults to five.
`OUTPUT_TOKENS_MULTIPLIER` accepts finite numbers greater than 1.0 and defaults
to `1.5`. It applies after explicit output-token exhaustion if another attempt
remains. See
[shared retry behavior](../PROCESSING.md#llm-response-and-failure-handling).
`PROCESSING_MODE` accepts `sequential` (the default) and `document_parallel`.
In document-parallel mode, `NUM_PROCESSES` limits concurrent chunk requests
across the document and defaults to 4.
The engine passes only `CHUNKING_*` options to the
[chunker factory](../PROCESSING.md#reusable-text-chunking), stripping the prefix.
Omitted options retain the factory defaults. Unknown chunking keys raise an
error. `MENTION_MATCH_SCORE_CUTOFF` defaults to `80` and must be finite and
numeric in 0–100.

Prompt configuration validation is inherited from `LLMBasedEngine`, as for all
LLM engines. `LLMTextEntityDetectionEngine` has no prompt-loading override or
separate path checks. Missing/broken prompts fail during initialization before
prompter construction or OCR loading, with safe actionable errors. There is no
built-in fallback prompt. See the
[shared prompt contract](../PROCESSING.md#shared-llm-prompt-configuration-and-data-diagnostics).

`TextEntityMentionResult`, `TextEntityResult` and `TextEntityDetectionResult` are
Pydantic models in `people_gator/engines/text_entity_detection.py`. The engine
passes the **class** `TextEntityDetectionResult` to `LLMPrompter(response_model=...)`,
which derives the Responses API JSON schema using `model_json_schema()` and
returns a validated model instance. No separate `JSON_SCHEMA_PATH` is needed;
model-generated schemas take precedence over that inherited shared setting,
matching the existing face/entity engines.

## LLM request and response

[Prompt template](../../resources/prompts/text_entity_detection.json)

Extract person-like beings and their exact OCR occurrences in one request per
nonblank chunk without a usable accepted response. The request has no images, and `text` is its only template
variable.

| Placeholder | Description |
| --- | --- |
| `{{ text \| tojson }}` | Exact chunk text, including Unicode, whitespace and line breaks. |

| Field | Type | Description |
| --- | --- | --- |
| `entities` | array | Detected beings. Empty when none are found. |
| `entities[].name` | string | Canonical name proposed from OCR. |
| `entities[].type` | literal `"being"` | Covers real, fictional and mythological beings. |
| `entities[].info` | string or null | Source-grounded identifying description in the source language. |
| `entities[].first_name` | string or null | First name supported by the OCR chunk. |
| `entities[].middle_names` | string or null | Middle names supported by the OCR chunk, in one string. |
| `entities[].surname` | string or null | Surname supported by the OCR chunk. |
| `entities[].birth_date` | string or null | Birth date normalized by the model to the precision supported by the chunk. |
| `entities[].death_date` | string or null | Death date normalized by the model to the precision supported by the chunk. |
| `entities[].mentions` | array | Original occurrences, each with a verbatim `name` and contiguous `context` string. |

The response schema requires all five structured fields. The model uses
`YYYY-MM-DD` when year, month and day are known, `YYYY-MM` when only year and
month are known, and `YYYY` when only the year is known. Unknown name components,
unsupported dates, incomplete years and date ranges are null.

The prompt treats OCR as untrusted data, includes real, fictional and
mythological beings, and asks for an empty `entities` array when none occur.
`info` holds a concise identifying description grounded in the chunk and written
in the source language, or null when the chunk supplies no identifying facts. Mention names retain the OCR spelling;
contexts must be contiguous source substrings containing the occurrence, with
enough context to locate repeated names uniquely, including multiline evidence.
The prompt asks for standard capitalization, removal of titles, ranks
and honorifics, and linguistically reliable citation forms in the canonical
proposal. For example, it asks for `Jan Novák` as the proposal while preserving
`JAN NOVÁK` as the OCR mention.

## Response validation and source mapping

Models require strings without coercing numbers to text, nonblank names/evidence,
and the literal type `being`. Strings retain original Unicode and whitespace.
The provider contract requires nullable `info`; runtime validation also accepts
omitted `info` as `None`. Unsupported types and malformed entities/mentions are
filtered individually by model validators, retaining valid predictions and safe
rejection counts. Private counts are excluded from generated schemas and JSON.
Malformed envelopes fail validation and retry; empty arrays remain valid.
A legacy top-level array is normalized to the same model semantics. No
intermediate JSON files are needed.

Matching searches contiguous context first, then names inside that context. Exact
matches take precedence; repeated contexts are accepted only if they identify one
unique name occurrence. Otherwise the prediction is rejected. Normalized matching
casefolds Unicode, collapses whitespace and removes line-break hyphenation while
retaining original offsets. The final fuzzy fallback uses standard-library
`SequenceMatcher` similarity and the configured score cutoff. It accepts only one
winning word-boundary interval with no alternative within two score points.
Fuzzy evidence must be 5–512 normalized characters, windows must be 80–120% of
evidence length, and searches are bounded to 512 word starts and 32 ends per start.
Larger or ambiguous searches are rejected. Both context and name need supported
evidence; an unrelated context is never reconstructed from a guessed name.
This is intentionally more conservative than the development reference's final
name-only fallback. Evidence wholly lost across a non-overlapping chunk boundary
cannot be recovered; configure sufficient overlap for expected mentions.

Accepted `name` and `context` store actual OCR substrings, including Unicode,
hyphenation and synthetic inter-line newlines. A mention's ordered `spans` list
contains `(TextLine, start, end)` tuples with direct references to the original
lines and half-open transcription offsets. A single-line mention has one tuple
and a multiline mention has one tuple per original line interval. Synthetic
separators have no span. Consumers use the original line for OCR and spatial
association. Each new detection gets a page identity with unique page-local
tag and MODS IDs. Its person identity holds the canonical name, supporting
description and five structured values as returned by the model, with a null app
ID. Imported occurrences can lack a page identity.
`identity_name` reports the canonical name when present, including before app linking.

Occurrences deduplicate by their line references and offsets: a page never receives
two mentions that share characters of the same original line. Distinct positions
remain distinct, including on lines with the same XML ID. When candidates overlap,
typically a name cut by a chunk boundary (`Polaschik`) and its complete reading in
the next chunk (`Polaschik\nGyörgy`), the candidate covering more characters wins
and keeps the position of the first overlapping one; for equal coverage, including
identical positions, the first candidate in document/chunk/response order wins
conflicting metadata deterministically. Existing annotations, including manual
annotations at the same or an overlapping location, take precedence. Reruns preserve existing mention objects and metadata.
The engine creates no document clusters or database IDs.

Empty source and whitespace-only chunks trigger no request. Valid empty arrays
produce no mentions. Malformed entities, unsupported types and invalid/unmatched
mentions are skipped individually with safe rejection counts. If the shared
prompter returns `None`, the engine logs the page ID and chunk position and
raises `TextEntityDetectionError` (a `RuntimeError`). New annotations are staged until all chunks succeed,
so failure preserves existing annotations and publishes no new mentions.
Sequential detection stops before requesting the next chunk. In document-parallel
mode, the dispatcher observes terminal failures in completion order and stops
submitting new requests. Already-dispatched requests finish, and their
histories are appended to their original chunks. The detector holds rendered
prompts, raw output and each attempt's acceptance in memory even when
checkpoint saving is disabled. The parser can save the unfinished state before
propagating the failure. See [unfinished detection recovery](../CHECKPOINTS.md#resume-unfinished-text-detection).
On resume, the detector validates saved accepted responses with the current
response model and requests any missing or unusable results. After every
required response succeeds, it interprets them in source order and clears the
chunks after publishing mentions. Logs omit OCR, names, response payloads and
credentials.

PeopleGator writes and reloads linked and unlinked
[PAGE XML text mentions](../OUTPUT_FORMATS.md#page-text-mentions), including their
source spans and any page identity. Detected occurrences can also be sent
through [app export](../PROCESSING.md#text-mention-export) with or without a resolved app
identity. [ALTO output](../OUTPUT_FORMATS.md#alto-xml) connects linked occurrences to person tags on the covered OCR words.

## Standalone text-detection inspection CLI

With `.[tool]` or `.[full]` installed, inspect OCR detections independently of the
other stages configured in an existing INI file:

```bash
# Read ALTO pages and print mentions with their source locations.
python -m people_gator.user_scripts.detect_text_entities \
  --config ./config.ini --input-alto-path ./input/alto

# Read PAGE pages and write a structured diagnostic snapshot.
python -m people_gator.user_scripts.detect_text_entities \
  --config ./config.ini --input-xml-path ./input/page \
  --input-metadata-path ./metadata.json --output-path ./output/entities.json
```

`--config` and exactly one input option are required. The utility finds exactly
one `[ENGINE_*]` section whose `METHOD` is `TEXT_ENTITY_DETECTION`; zero or multiple
matches are errors. It calls the normal factory for that section only, with CPU
as the device and resource paths relative to the configuration file's directory.
Other engine sections, `[DB_API]` and `[PARSE_FOLDER]` are not executed. No images,
GPU inference, database credentials or DocAPI installation are needed.

The directory must contain readable, valid XML pages in the selected format.
Pages load as one `PeopleGatorDocument`. The optional `--input-metadata-path`
uses the same [metadata contract](../PROCESSING.md#document-metadata-and-page-order) as the
processing CLI. JSON and stdout group mentions by original source page, ordered by
the document's `page_layouts` list. Every input page has a separate group,
including pages that share an ID and pages with zero detections. Mentions and
their source spans retain their original order. Repeated runs with the same page
order and model results produce the same JSON.

Without `--output-path`, stdout prints the total mention count, then the ID and
count for each page, followed by its mentions with line IDs and half-open offsets.
If no page has any mentions, stdout also prints `No text entity mentions detected.`
and retains the zero-count page headers. For a document with no pages, stdout
prints only that message.

With `--output-path`, missing parent directories are created and the complete
UTF-8 JSON file is written via a temporary sibling and atomic replacement.
Nothing is printed to stdout in this mode. Errors/diagnostic logs go to stderr.
Configuration, XML loading, detection and output-writing errors return a nonzero
exit status. Failed detection creates no output; a failed write preserves an
existing result and removes its temporary file. Provider/parser exception payloads
are omitted from error messages. An existing output file from a previous successful
run remains intact on failure; the exit status identifies whether this run succeeded.

The diagnostic JSON contract is **page-grouped**.

The top-level `document_id` comes from metadata when supplied and is otherwise
null. Each object in the `pages` array has the original `page_id` and
`mentions`. A document with no pages has `"pages": []`. A page with no detections
has `"mentions": []`.

Within each page, `name` and `context` are exact source evidence.
`proposed_name` and `description` report the canonical name and description
from the occurrence's person identity when present. Each
`source_spans` entry contains the original OCR `line_id` and half-open
`start`/`end` transcription offsets. A line ID can be null or repeated.
Synthetic newlines have no span. This output is for inspection.

The diagnostic CLI accepts `--logging-level DEBUG|INFO|WARNING|ERROR` (default
`INFO`), matching the main processing CLI. For example, append
`--logging-level DEBUG` to inspect initialization and engine diagnostics, or use
`--logging-level ERROR` to show only failures. Logging is initialized before
loading configuration; diagnostics use the module logger and stderr, and repeated
initialization reuses existing handlers. Mention listings remain stdout data and
JSON files retain the same schema at every logging level. Logs report counts and
failure types without printing OCR, names, credentials or provider payloads.

The diagnostic utility also supports direct script execution, including from a
different working directory:

```bash
python -u /path/to/PeopleGator/user_scripts/detect_text_entities.py \
  --config=/path/to/config.ini --input-alto-path=/path/to/alto --logging-level=DEBUG
```

This form explicitly uses the PeopleGator sources alongside the script, preventing
an older installed package from masking the checkout's detector implementation.
Runtime dependencies must still be available in the selected Python environment.
An unavailable detector is reported during configuration, before XML loading.
