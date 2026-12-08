# `TEXT_ENTITY_CLUSTERING`

`LLMTextEntityClusteringEngine` receives and returns the same document, populating
`text_entity_clusters` in memory. Place its `[ENGINE_*]` section **after
`TEXT_ENTITY_DETECTION` and before face detection, face assignment and identity
linking**. Section insertion order controls execution, not the section suffix.
It reads existing mentions across all pages without chunking, images, GPU, app
access or intermediate files. Detection and clustering remain separate stages.

## Configuration

| Option | Required | Default | Meaning |
| --- | --- | --- | --- |
| `METHOD` | Yes | — | `TEXT_ENTITY_CLUSTERING` |
| `API_URL`, `API_KEY`, `MODEL_NAME` | Yes | — | Existing shared LLM connection settings, supplied externally. |
| `PROMPT_TEMPLATE_PATH` | Yes | — | External JSON containing system/user Jinja2 templates; shared validation applies. |
| `REASONING_EFFORT`, `MAX_OUTPUT_TOKENS` | No | `low`, `1000` | Reasoning effort and initial output-token allowance per candidate group request. |
| `MAX_ATTEMPTS` | No | `5` | Positive integer counting all prompter attempts per request. |
| `OUTPUT_TOKENS_MULTIPLIER` | No | `1.5` | Finite number greater than 1.0, applied after explicit output-token exhaustion. |
| `PROCESSING_MODE` | No | `sequential` | `sequential` or `document_parallel`. |
| `NUM_PROCESSES` | No | `4` | Positive worker count for document-parallel requests. |
| `CLUSTER_THRESHOLD` | No | `92` | Finite candidate score in `0–100`, inclusive. |
| `NAME_WEIGHT` | No | `0.7` | Finite nonnegative canonical-name weight. |
| `MENTION_WEIGHT` | No | `0.3` | Finite nonnegative OCR-alias weight; weights must have a finite positive sum. |
| `SIMILARITY_AGGREGATION` | No | `max` | `max`, `mean` or `min` across weighted name/alias comparisons. |

See [shared LLM configuration](../PROCESSING.md#shared-llm-prompt-configuration-and-data-diagnostics)
for prompt loading, schema generation and request handling.

Document-parallel mode dispatches multi-mention groups after candidate grouping
and resolves their responses in source order. Singletons and protected groups
are handled locally in either mode.

Select the supplied template or another valid prompt and configure the provider
and model through the INI. The
nested Pydantic v2 response model supplies the request schema. No separate
`JSON_SCHEMA_PATH` is needed.

## Candidate grouping

Each **mention is one record**, because extraction does not retain a separate
NER entity grouping. The canonical name comes from the mention's person identity when nonblank,
otherwise OCR `name`; its alias is the original OCR `name`. The reference fuzzy
algorithm compares every canonical/alias pair using RapidFuzz
`partial_token_sort_ratio` on NFKC/casefold/word-normalized comparison copies.
The original evidence stays untouched. A pair score is multiplied by the sum of
its two weights divided by twice the largest weight. `max`/`mean`/`min`
aggregates the four scores. Threshold graph connected components are equivalent
to reference DBSCAN with `min_samples=1`, including threshold `100` (exact
candidate similarity); no distance matrix or extra scikit-learn dependency is
needed. Comparisons take quadratic time and the grouping uses linear storage.
Initials, reordered/omitted parts and OCR variants can become candidates.
Alternative names can meet through existing canonical proposals. Unrelated
aliases without that evidence remain separate. Context does not establish a
fuzzy edge: it is supplied for LLM disambiguation, including conflicting
homonyms. Similarity alone never merges records.

An isolated unlinked mention gets a new consolidated identity with its
canonical or OCR name and the original identity's available descriptions,
authority IDs, parsed names and life dates. This path makes no LLM request.

## LLM request and response

[Prompt template](../../resources/prompts/text_entity_clustering.json)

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

The single template input, `entities`, is already serialized. The template inserts
it directly to avoid double-encoding. The request carries no app IDs or layout
addresses. External templates may
format the input differently and should request the same evidence-grounded
partition and required response fields.

| Field in each response `clusters` entry | Type | Description |
| --- | --- | --- |
| `name` | string | Canonical name chosen from the cluster members' input forms. |
| `short_description`, `long_description` | string or null (each) | Descriptions based only on the cluster members' descriptions. An LLM singleton copies its source description into both fields, or uses null when absent or blank. |
| `first_name`, `middle_names`, `surname` | string or null (each) | Consolidated name parts. |
| `birth_date`, `death_date` | string or null (each) | Consolidated dates, normalized to `YYYY-MM-DD`, `YYYY-MM` or `YYYY` at the supported precision. |
| `entity_indices` | array of integers | One-based indices of the members. Every request index occurs exactly once across nonempty clusters. |

The prompt keeps ambiguous homonyms separate and chooses the fullest
appropriate observed canonical name or alias, preferring a supplied normalized
canonical proposal when suitable. Language
preferences only break ties among observed, reliably recognizable variants.
The model generates descriptions using only member descriptions. A singleton
in an LLM partition copies its source description to both description fields,
or uses null when it is absent or blank.

For structured fields the model uses all supplied evidence to disambiguate
mentions and fills missing values from reliably attributable evidence within
each cluster. It combines compatible, complementary name parts and dates,
preserves supported values alongside unknowns, and chooses the most precise
compatible date (`YYYY-MM-DD`, `YYYY-MM` or `YYYY`). Conflicts inform
disambiguation alongside the other evidence. When records still refer to the
same being, the model uses member evidence to resolve conflicting fields and
returns null for unresolved conflicts. Unsupported values, incomplete years and date ranges also yield
null. The model uses only supplied evidence and never invents missing
components. Python stores the LLM's structured values directly, including
those returned for LLM singletons.

`TextEntityClusteringResult` has `clusters: list[TextEntityClusterResult]`. Each
nested result requires `name: str`, the two nullable string descriptions
`short_description` and `long_description`, the same five nullable string
fields for parsed names and dates, and `entity_indices: list[int]`.

## Validation, protection and output

Extra fields and coercion (including string, float or bool indices) are
rejected. The chosen name must match a canonical name or OCR alias **of its own
members** under the comparison normalization. Non-null names and descriptions must be nonblank and
contain no control or surrogate characters except normal newline, carriage
return or tab.

When the prompter returns `None`, the engine logs the affected candidate group
and keeps each of its mentions as a singleton using original metadata, including
the five structured values. An invalid local partition, such as unsupported
names or invalid membership, uses the same fallback. The engine continues
processing groups and publishes a complete ordered partition with successful
groups and protected clusters intact. Diagnostics include group positions and
counts and omit names, OCR, prompts and credentials.

Existing clusters are protected as complete units, retaining their objects,
membership and identities. An unclustered mention with a non-null app ID
becomes a protected singleton using its existing identity. Other unclustered
mentions enter candidate grouping, including those with an unlinked page
identity. Conflicting non-null app IDs within an
existing cluster, empty/overlapping/foreign membership or a mention object reused
in input raise `ValueError` before processing, leaving annotations intact rather
than guessing how to repair them. Distinct objects with equal OCR or reused
page/line IDs remain distinct records. Reruns preserve prior clusters and process
only new mentions; they do not reopen earlier singleton or LLM decisions. To
intentionally recluster, callers must explicitly remove the relevant unlinked
clusters first. Existing app-ID-based helper behavior is unchanged.

Every source mention appears exactly once. New members retain input order and
clusters sort by their earliest document/page/mention position; existing member
order is preserved. Newly resolved clusters hold a consolidated
`PeopleGatorIdentity` with the chosen name, long description (or short when long
is null), optional short description, and the five structured fields. Its app
ID is null until resolved.
The members retain their original OCR spellings, ordered spans, wrappers and
individual identities through clustering. Aliases remain available through the
original members.

The in-memory clusters supply evidence for [face assignment](../PROCESSING.md#text-evidence-in-face-assignment)
and [identity linking](entity_matching.md). Clustering updates only the in-memory
document.
