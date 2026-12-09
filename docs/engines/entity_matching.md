# `ENTITY_MATCHING`

Resolves document-wide text clusters and already named face identities against
PeopleGatorApp. Retrieval alone never assigns an identity, even with one hit.
The external LLM prompt returns an explicit selection, evidence-supported new
person, or unresolved outcome.

## Configuration

| name | required | default value | description |
| --- | --- | --- | --- |
| `METHOD` | True | — | Selects `ENTITY_MATCHING`. |
| `api_url` | True | — | OpenAI-compatible Responses API endpoint for disambiguation. |
| `api_key` | True | — | API authentication key. |
| `model_name` | True | — | LLM model used to disambiguate people. |
| `prompt_template_path` | True | — | JSON file defining the system/user Jinja2 prompt templates. |
| `json_schema_path` | False | `None` | Optional JSON response schema. |
| `reasoning_effort` | False | `low` | Reasoning effort requested from the model. |
| `max_output_tokens` | False | `1000` | Initial output-token allowance per request. |
| `max_attempts` | False | `5` | Positive integer counting all prompter attempts per request. |
| `output_tokens_multiplier` | False | `1.5` | Finite number greater than 1.0, applied after explicit output-token exhaustion. |

`ENTITY_MATCHING` uses the connection described in [Database API](../PROCESSING.md#database-api).

See [shared LLM configuration](../PROCESSING.md#shared-llm-prompt-configuration-and-data-diagnostics)
for prompt loading, schema generation and request handling.

## Processing order and eligibility

The engine processes prebuilt `text_entity_clusters` once per document,
including singletons, and already named faces. Configure section order as:

```text
TEXT_ENTITY_DETECTION → TEXT_ENTITY_CLUSTERING → face detection/LLM naming (optional) → ENTITY_MATCHING
```

Text-only, face-only, mixed and empty documents are supported. The optional future
DB-based assignment of still-unnamed faces (step 5 of #33) is independent and is
not required. Unnamed/unusable face proposals cause no search or mutation. Without
`[DB_API]`, linking logs a warning and returns the document unchanged. Cluster
membership must be nonempty, disjoint and refer to original document mentions;
invalid membership fails before any app request.

## Evidence, retrieval and conservative decisions

Stable cluster order precedes independent faces in page/region order. Explicitly
shared `PeopleGatorIdentity` objects resolve together. A named face can also join
one unique relevant caption cluster when
[shared caption association](../PROCESSING.md#caption-association) confirms
original caption character spans and the face's exact normalized name
matches a supplied cluster name/alias. This uses source membership, never a search
score, fuzzy name similarity or same-page occurrence. Missing/ambiguous caption
associations leave units separate. Conflicting non-null app IDs prevent contextual
reconciliation; explicit groups containing conflicts remain unchanged.

Queries contain distinct canonical names, observed/proposed aliases and supplied
descriptions. `DatabaseApiService.search_people(query)` accepts one string or a
sequence, sent as repeated `query.text` values. Every unique retrieval ID is
hydrated with `get_person_info`; malformed hits/details,
HTTP/JSON failures and `None` are errors, not empty results. Candidate scores and
untrusted indices are excluded from decision data. Earlier resolved/created
same-name records are also offered as candidates during this run, covering index
lag; they are not automatically selected. Separate homonymous clusters stay
separate, even when both ultimately resolve to the same app ID.

All decisions use the shared prompter and a strict Pydantic response model
based on `EntityMatchingResult`. Names, aliases, descriptions and source
contexts are supplied to the **LLM for semantic assessment**. Mention evidence
contains its OCR name and context, proposed name, description and structured
person fields, plus the corresponding evidence from its provisional cluster.
For face-only matching, captions support identity assessment and description
consolidation. Structured fields come from the existing face identity and, when
selecting, the selected person's structured app record. Names and dates found
only in captions leave the corresponding structured fields null.
The external prompt
instructs it to select a supported existing person, create only when the evidence
justifies a distinct person (or a reliable named source has no candidates), and
return `unresolved` on insufficient evidence. A retrieval score or vague hit alone
is not identity proof; a single hit still goes through the LLM.

The engine validates the decision structure and references, including a supported action, a
nonblank reason, a named person source for selection/creation, a real zero-based
candidate index, the selected candidate's exact name and `entity_type=person`,
and the original proposed name for creation. It does not compare free-form
descriptions or quoted fragments to determine sameness or difference. The `reason`
is retained on the typed decision without interpreting or logging its contents.
On `None` from the prompter, the engine warns with the affected unit position,
leaves its identities unchanged, and continues without creating or updating an
app person for that unit. Malformed decision references also leave their unit
unchanged and allow later units to run. Explicit `unresolved` outcomes also leave annotations
unchanged and never fall through to creation.

Equivalent duplicate app records do not require a unique choice: the LLM can
select a matching existing record. PeopleGatorApp owns duplicate cleanup.

The same LLM decision consolidates the parsed names, life dates, short and
long descriptions. Creation uses source evidence and sends these values with the
source name and distinct aliases. Selection uses source evidence and the selected
app record. It fills missing values, increases date precision when compatible and
preserves existing non-null values against conflicting, missing or less precise
evidence. The engine compares values to send only changed fields. When there are
no changes, the hydrated GET record stays authoritative. On success, the full
PATCH response supplies the confirmed person directly, including to later units
through the existing candidate cache. On failed or unusable PATCH, the selected
ID remains linked and the previous confirmed record is retained. Creation uses
the complete POST response. Unresolved decisions make no writes. Fictional and
mythological person-like beings use the app category `person`. Organizations and
other non-person sources cannot link or create through this engine.

## LLM request and response

[Prompt template](../../resources/prompts/entity_matching.json)

Decide whether to link, create or leave an eligible unresolved document identity
unresolved. One request follows app candidate lookup and hydration per eligible
identity.

| Placeholder | Description |
| --- | --- |
| `{{ name \| tojson }}` | Exact source name to use for a create response. |
| `{{ context \| tojson }}` | Source evidence mapping. |
| `{{ entities \| tojson }}` | Hydrated candidate evidence with request-local identifiers. An empty array indicates zero candidates. |

| Field | Type | Description |
| --- | --- | --- |
| `context.aliases`, `context.captions` | arrays of strings | Other source names and captions from original source regions. |
| `context.short_description`, `context.description` | strings | Main short and long source descriptions. Empty when unavailable. |
| `context.descriptions` | array of strings | Distinct description strings from consolidated cluster identities and individual mention identities. |
| `context.sources` | array of objects | Ordered text-occurrence records with OCR `name` and `context`, nullable `proposed_name` and `description`, and five nullable structured attributes from the original mention’s identity. |
| `context.sources[].cluster` | object | Provisional summary with the consolidated identity’s name, short and long descriptions, five nullable structured attributes, and `provisional: true`. |
| `context.first_name`, `context.middle_names`, `context.surname`, `context.birth_date`, `context.death_date` | strings or null | In face-only matching, structured evidence from the named face’s existing identity. |
| `entities[].item_id` | integer | Zero-based request-local candidate identifier. |
| `entities[].entity_type`, `entities[].name` | strings | App candidate type and exact name. Selection requires type `person`. |
| `entities[].aliases` | array of strings or null | Other candidate names. |
| `entities[].short_description`, `entities[].description` | strings or null | Candidate facts used for comparison and description consolidation. |
| `entities[].first_name`, `entities[].middle_names`, `entities[].surname`, `entities[].birth_date`, `entities[].death_date` | strings or null | Structured evidence from the hydrated app person. |

| Response field | Type | Description |
| --- | --- | --- |
| `action` | string | `select`, `create` or `unresolved`. |
| `source_is_person` | boolean | Whether the evidence identifies a person-like source. |
| `item_id` | integer or null | Exact candidate identifier for selection. Null for creation or unresolved. |
| `name` | string or null | Exact candidate name for selection, exact source name for creation, null for unresolved. |
| `reason` | string | Nonblank explanation grounded in supplied evidence. |
| `short_description`, `description` | strings | Short and long Czech descriptions from supported facts for select or create. Both must be nonempty when descriptive evidence exists. Use empty strings for unresolved or absent facts. |
| `first_name`, `middle_names`, `surname`, `birth_date`, `death_date` | strings or null | Required consolidated values. All five are null for unresolved decisions. |

The five structured attributes have the same names at each evidence level.
An absent identity supplies null structured evidence. Selection combines the
source and selected app record only. It fills missing attributes and increases
date precision only when compatible. Existing non-null values survive missing,
conflicting or less precise evidence. Creation uses source evidence only. For a face-only request with no text source
records, only the face identity's existing structured values and the selected
candidate's structured values can supply these fields. Captions still support
identity assessment and description consolidation. Names and dates appearing
only in a caption leave the corresponding structured attributes null.
Dates use `YYYY-MM-DD`, `YYYY-MM` or `YYYY`, at the supported precision. Unknown
name parts and unknown or unparseable dates use null. Incomplete years and date
ranges use null when the evidence supplies no supported date.

The engine uses `item_id` to resolve the selected candidate to its internal app
ID and checks the exact candidate name and type. The source name renders once.
Requests contain no images, persistent app candidate IDs or layout addresses.
Configure the supplied template explicitly or have your custom template request
all twelve required response fields.

The short description is one concise identifying sentence. The long description
gives a fuller factual account without repetition. Both use Czech for selection
and creation, translating supplied facts when needed. The language of source
extraction and clustering stays the same. When the source or selected candidate
has a description, both output strings must be nonblank or the response follows
the shared schema retry path. The prompt calls for empty strings when no facts
are available and for unresolved decisions.

The template permits selecting equivalent duplicate person records without
merging them, and requires positive evidence of a different being before
creation when candidates exist. `source_is_person=true` with unresolved means
person identity remains ambiguous; false means a non-person or unreliable
person-like source. Fictional/mythological beings share app type `person`.

No separate schema file is needed; generated Pydantic schemas take precedence
over inherited `JSON_SCHEMA_PATH`. Strict validation rejects extra keys, booleans
as integer indices, unsupported actions, invented indices/names, missing fields
and contradictory action fields. `MAX_OUTPUT_TOKENS` and other shared settings
retain their existing meaning.

## Propagation, protected links and retry limits

Every non-null existing app ID is protected, irrespective of origin. Different
linked app IDs block distribution. On resolution, the cluster's person identity
receives the app ID, and its member page wrappers refer to that exact object.
OCR text and original source spans stay intact. The model allocates unique `person_text_*` and `MODS_PERSON_TEXT_*` IDs for members that
need wrappers.

See [pre-engine refresh of linked text identities](../PROCESSING.md#linked-text-identities)
for how existing PAGE identities are loaded and refreshed.

For a new match, the engine reconciles the confirmed person fields before
distributing the consolidated identity. Independently resolved faces also
receive the confirmed person fields through their existing page wrappers.
A face that already shares a text member's identity follows that member to the
consolidated person object. When multiple clusters resolve to the same
confirmed app ID, they share a single person object while retaining separate
memberships. Later confirmed changes are visible through all of that person's
wrappers.

At the end of matching, each page groups linked faces and text mentions by
app ID. When their person snapshots agree, the occurrences share the first
existing wrapper in face order followed by mention order. Its provenance and
unique local XML IDs are retained. The model repairs IDs that collide with
distinct records. Unresolved occurrences and conflicting person snapshots
retain their existing identity information.

The app response is authoritative for `wikidata_id` and `nlcr_authority_id`.
A confirmed null clears that field. Missing response fields do not clear local
values. Other authority IDs retain their original keys and are carried forward
when their values agree wherever supplied. Conflicting values for an authority
the app cannot confirm defer refresh or local distribution and preserve the
snapshots. Matching counts deferred applications as skipped. A completed
creation receipt uses one person GET when replayed, including for a face-only
unit, and applies confirmed fields through the existing identity references.
Recovery keeps the receipt when the lookup fails and preserves available local
fields. Creation responses with incomplete person information leave an uncertain
receipt and do not supply local or later candidate fields. Recovery never repeats
the POST.

Successful units apply immediately. A recoverable candidate search/details,
invalid decision reference or entity-create failure logs an error, leaves that
unit's identities unchanged and continues to subsequent units. Failed searches/requests
never become empty candidate sets or fallback creations. The engine returns the
document so the existing final XML, render and optional face-prompt JSON outputs
can run; earlier successes and protected resolutions remain intact.

Logs identify the numeric unit, operation and exception type. Local validation
reasons distinguish unavailable candidate indices (with candidate count/index),
name mismatches, non-person candidates, invalid create proposals and unusable
responses. External exception/Pydantic payloads are never printed; only safe
categories and integer HTTP status codes, when available, are included. No names,
OCR, captions, prompts, raw responses or credentials appear in these diagnostics.
Face-involving LLM attempts still append to the participating faces in `finally`,
including failures. A final summary reports processed, linked, failed and skipped
unit counts; skipped includes unresolved decisions, unusable proposals, protected
conflicts and uncertain prior creates. Partial linking is reported at WARNING.

This recovery boundary covers per-unit requests and decision validation only.
Configuration errors, invalid global cluster/document invariants, interrupts,
unrelated engines, broken face-interaction storage and broken in-memory
propagation can still fail fast. Interaction attachment runs outside the
recoverable handler, including after a failed LLM attempt. Successful
create receipts remain replayable after a propagation failure. There is no generic
exception handling in `DocumentParser`. Reruns skip protected resolutions.

`PeopleGatorDocument.entity_linking_journal` is an **in-memory** list of creation
receipts. Each new receipt records `state`, original object `targets`, original
`source` evidence, `entity_id`, and the consolidated `short_description` and
`description` strings supplied in the POST. Before the request, the engine saves
both strings and marks the receipt `uncertain`. On an exception or an unusable
response, the receipt stays `uncertain` with no app ID. The failed unit logs that
manual app reconciliation is required. Later independent units continue. Retries of
the same document skip uncertain targets and matching names/aliases and log a warning
until a caller reconciles the app state. A successful response records `created` and its ID before
propagation, so interrupted propagation can replay the receipt.

The linker itself has no server idempotency key. Without optional
[processing checkpoints](../CHECKPOINTS.md), receipts do not survive restart/XML
reconstruction, and concurrent independent processes can race. Checkpoints
preserve the receipts available at the saved stage. Resuming an earlier stage
can repeat subsequent entity creation or final app exports.
After an uncertain write, reconcile the remote app before rebuilding/retrying
the document or intentionally clearing its receipt. Never
assume search-index absence proves that a timed-out create did not succeed.
