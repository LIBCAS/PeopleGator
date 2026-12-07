# LLM requests

Each LLM engine loads a JSON prompt from its configured `PROMPT_TEMPLATE_PATH`.
Relative paths resolve from the INI directory. The shared prompter renders the
system and user roles with Jinja, appends any JPEG images in order to the user
message, and sends the messages and the engine's structured response schema to
the Responses API. The shipped templates use a static system role and render
task data in the user role. See
[shared prompt configuration](PROCESSING.md#shared-llm-prompt-configuration-and-data-diagnostics)
for deployment and template-key diagnostics.

## TEXT_ENTITY_DETECTION

[Prompt template](../resources/prompts/text_entity_detection.json)

Extract person-like beings and their exact OCR occurrences in one request per
nonblank chunk.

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

The engine locates returned strings in the original chunk and maps them to
OCR lines with internal offsets. Each accepted occurrence's person identity
receives the canonical name, description and five structured values directly
from the response. The app ID remains null. The request has no images.

## TEXT_ENTITY_CLUSTERING

[Prompt template](../resources/prompts/text_entity_clustering.json)

Partition mentions that may refer to the same being, with one request per
eligible multi-mention candidate group. Singletons and protected groups are
handled locally.

| Placeholder | Description |
| --- | --- |
| `{{ entities }}` | Already serialized JSON array of records in request order. |

| Field | Type | Description |
| --- | --- | --- |
| `index` | integer | One-based request-local mention identifier. |
| `name` | string | Canonical name from the mention identity, or the OCR name when no proposal is available. |
| `aliases` | array of strings | Verbatim OCR name when it differs exactly from `name`. Otherwise empty. |
| `description` | string or null | Description from the mention identity. Source for the two output descriptions. |
| `context` | string | OCR context for disambiguation and structured name and date evidence. |
| `first_name`, `middle_names`, `surname` | string or null (each) | Parsed names from the original mention identity. |
| `birth_date`, `death_date` | string or null (each) | Life dates from the original mention identity. |

Every input record includes all five structured fields, using null when the
mention has no identity or the field is unknown. The request has no images.
`index` is the only correlation field.

| Field in each response `clusters` entry | Type | Description |
| --- | --- | --- |
| `name` | string | Canonical name chosen from the cluster members' input forms. |
| `short_description`, `long_description` | string or null (each) | Descriptions based only on the cluster members' descriptions. An LLM singleton copies its source description into both fields, or uses null when absent or blank. |
| `first_name`, `middle_names`, `surname` | string or null (each) | Consolidated name parts. |
| `birth_date`, `death_date` | string or null (each) | Consolidated dates, normalized to `YYYY-MM-DD`, `YYYY-MM` or `YYYY` at the supported precision. |
| `entity_indices` | array of integers | One-based indices of the members. Every request index occurs exactly once across nonempty clusters. |

All cluster fields are required. The LLM uses structured fields alongside
canonical names, aliases, descriptions and OCR context to disambiguate
identities and can extract missing values from any of those sources when
reliably attributable to the cluster's members. It keeps compatible evidence
and prefers the most precise compatible date. Conflicts inform disambiguation
and can be resolved using member evidence if the records still refer to the
same being. Unsupported values, incomplete years, date ranges and unresolved
attribute conflicts yield null. The engine stores the returned fields directly,
including for LLM-produced singletons. Local singletons and invalid-response
fallbacks copy the original structured values. Protected clusters and
app-linked identities retain their existing objects and values.

## LLM_FACE_ASSIGNMENT

[Prompt template](../resources/prompts/face_assignment.json)

Propose a name supported by the document in one request per face.

| Placeholder | Description |
| --- | --- |
| `{{ face_coordinates \| tojson }}` | Target face center as two integer percentages of the context image. |
| `{{ caption_text \| tojson }}` | Assigned source-region caption, or null. |
| `{{ context_text \| tojson }}` | OCR text from the context crop, or null. |
| `{{ caption_entities \| tojson }}` | Directly caption-associated mentions. A nonempty array selects the caption branch. |
| `{{ surrounding_entities \| tojson }}` | Fallback mentions with OCR lines that intersect the crop. |
| `{{ page_entities \| tojson }}` | Remaining same-page mentions in the fallback branch. |

The caption branch renders only `CAPTION_ENTITIES` as entity evidence. The
fallback renders `SURROUNDING_ENTITIES` followed by `PAGE_ENTITIES`, including
empty arrays. See [face mention records](#face-mention-records) for their fields.

| Image order | Content |
| --- | --- |
| 1 | Target face crop. |
| 2 | Surrounding crop with a green box marking the target. |

The response contains `name_in_text` and `name_normalized`, both nullable.
The caller holds the original face for response correlation.

## LLM_BATCH_FACE_ASSIGNMENT

[Prompt template](../resources/prompts/batch_face_assignment.json)

Propose names for faces in one eligible source region per request. Sequential,
page-parallel and document-parallel modes use the same request contract.

| Placeholder | Description |
| --- | --- |
| `{{ faces \| tojson }}` | Target descriptors ordered by horizontal center, using source order for ties. |
| `{{ caption_text \| tojson }}` | Assigned source-region caption, or null. |
| `{{ context_text \| tojson }}` | OCR text from the context crop, or null. |
| `{{ caption_entities \| tojson }}` | Directly caption-associated mentions. A nonempty array selects the caption branch. |
| `{{ surrounding_entities \| tojson }}` | Fallback mentions with OCR lines that intersect the crop. |
| `{{ page_entities \| tojson }}` | Remaining same-page mentions in the fallback branch. |

| Field | Type | Description |
| --- | --- | --- |
| `faces[].id` | integer | Zero-based request-local face identifier. |
| `faces[].coordinates` | pair of integers | Face center as percentages of the marked image. |
| `faces[].color_name` | string | Readable box color. The palette cycles in larger batches. |

One context image follows the user text and contains all marked target faces.
The caption and fallback branches use the single-face policy. The response
contains a `faces` array in input order, with each entry echoing `id` and
`coordinates` and supplying nullable `name_in_text` and `name_normalized`.
The engine matches results to faces using both the ID and coordinates.

### Face mention records

| Field | Type | Description |
| --- | --- | --- |
| `name`, `context` | strings | Exact OCR name and surrounding occurrence text. |
| `proposed_name`, `description` | strings or null | Canonical name and identifying facts from the mention identity, if present. |
| `cluster` | optional object | Owning provisional cluster identity with `name`, `short_description` and `description` (strings or null) and `provisional` (literal `true`). |

Each occurrence belongs to one rendered entity collection. The surrounding
collection uses positive-area intersection of any original mention line with
the crop. The page collection carries the other occurrences on that page.
Distinct occurrences can share the same spelling and context. Cluster
summaries come from original mention membership and can include facts learned
when clustering across pages.

## ENTITY_MATCHING

[Prompt template](../resources/prompts/entity_matching.json)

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
ID and checks the exact candidate name and type. Requests contain no images,
persistent app candidate IDs or layout addresses.
