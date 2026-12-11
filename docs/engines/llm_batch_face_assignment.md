# `LLM_BATCH_FACE_ASSIGNMENT`

Assigns names to groups of faces in the same source region and supports sequential or parallel LLM requests.

Within each source region, faces are ordered left to right by their bounding-box
horizontal midpoint, `(x_min + x_max) / 2`. Equal midpoints retain their original
page-region order. This order determines the prompt's face IDs, colors and
coordinates, the marked context image and result-to-region mapping in every
batch execution mode.

## Configuration

| name | required | default value | description |
| --- | --- | --- | --- |
| `METHOD` | True | — | Selects `LLM_BATCH_FACE_ASSIGNMENT`. |
| `api_url` | True | — | OpenAI-compatible Responses API endpoint. |
| `api_key` | True | — | API authentication key. |
| `model_name` | True | — | LLM model used for batch assignment. |
| `prompt_template_path` | True | — | JSON file defining the system/user Jinja2 prompt templates. |
| `json_schema_path` | False | `None` | Optional JSON response schema. |
| `reasoning_effort` | False | `low` | Reasoning effort requested from the model. |
| `max_output_tokens` | False | `1000` | Initial output-token allowance per request. |
| `max_attempts` | False | `5` | Positive integer counting all prompter attempts per request. |
| `output_tokens_multiplier` | False | `1.5` | Finite number greater than 1.0, applied after explicit output-token exhaustion. |
| `max_people` | False | `3` | Maximum number of faces per source region to assign. |
| `processing_mode` | False | `sequential` | `sequential`, `page_parallel`, or `document_parallel` request execution. |
| `num_processes` | False | `4` | Positive worker count for parallel requests. |
| `vertical_offset` | False | `0` | Vertical context margin in multiples of median OCR line height. |
| `horizontal_offset` | False | `0` | Horizontal context margin in multiples of median OCR line height. |

See [shared LLM configuration](../PROCESSING.md#shared-llm-prompt-configuration-and-data-diagnostics)
for prompt loading, schema generation and request handling.

## LLM request and response

[Prompt template](../../resources/prompts/batch_face_assignment.json)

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
The caption branch renders only `CAPTION_ENTITIES` as entity evidence. The
fallback renders `SURROUNDING_ENTITIES` followed by `PAGE_ENTITIES`, including
empty arrays. See [face mention records](../PROCESSING.md#face-mention-records) for their fields.

The prompt requires one result per input in the same order, with exact copies
of the supplied ID and coordinate pair. `BatchFaceAssignmentResult` contains
a `faces` array. Each entry supplies `id`, `coordinates` and nullable
`name_in_text` and `name_normalized`. Before updating a face region, the
engine checks both its ID and its complete coordinate pair, rejecting partial
pairs. Python does not enforce array coverage or order.

When the prompter returns `None`, the engine logs the affected face IDs,
preserves those faces' existing assignment attributes, and applies successful
batch results. All three processing modes retain each batch's attempt history
on its participating faces, including failed batches.

See [shared face evidence](../PROCESSING.md#text-evidence-in-face-assignment)
for caption association, fallback selection and name interpretation.
