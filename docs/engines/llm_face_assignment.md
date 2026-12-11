# `LLM_FACE_ASSIGNMENT`

Proposes a normalized person name for each detected face using its crop, marked context image, nearby OCR text, and available captions.

## Configuration

| name | required | default value | description |
| --- | --- | --- | --- |
| `METHOD` | True | — | Selects `LLM_FACE_ASSIGNMENT`. |
| `api_url` | True | — | OpenAI-compatible Responses API endpoint. |
| `api_key` | True | — | API authentication key. |
| `model_name` | True | — | LLM model used for assignment. |
| `prompt_template_path` | True | — | JSON file defining the system/user Jinja2 prompt templates. |
| `json_schema_path` | False | `None` | Optional JSON response schema. |
| `reasoning_effort` | False | `low` | Reasoning effort requested from the model. |
| `max_output_tokens` | False | `1000` | Initial output-token allowance per request. |
| `max_attempts` | False | `5` | Positive integer counting all prompter attempts per request. |
| `output_tokens_multiplier` | False | `1.5` | Finite number greater than 1.0, applied after explicit output-token exhaustion. |
| `processing_mode` | False | `sequential` | `sequential`, `page_parallel`, or `document_parallel`. |
| `num_processes` | False | `4` | Positive worker count for parallel requests. |
| `vertical_offset` | False | `0` | Vertical context margin in multiples of median OCR line height. |
| `horizontal_offset` | False | `0` | Horizontal context margin in multiples of median OCR line height. |

See [shared LLM configuration](../PROCESSING.md#shared-llm-prompt-configuration-and-data-diagnostics)
for prompt loading, schema generation and request handling.

## LLM request and response

[Prompt template](../../resources/prompts/face_assignment.json)

Propose a name supported by the document in one request per face. Page-parallel
mode finishes each page's requests and applies their results before moving to
the next page. Document-parallel mode dispatches requests across the document.
Responses and attempt histories are associated with the original faces, and
responses are applied in source order in every mode.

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
empty arrays. See [face mention records](../PROCESSING.md#face-mention-records) for their fields.

| Image order | Content |
| --- | --- |
| 1 | Target face crop. |
| 2 | Surrounding crop with a green box marking the target. |

The shared prompter returns a structured `FaceAssignmentResult` or `None`.
The response fields `name_in_text` and `name_normalized` are both nullable.
The caller holds the original face for response correlation. On `None`, the
engine warns with the page and face IDs, preserves the face's existing assignment
attributes, and continues. Successful results still apply, and attempt histories
remain attached to the original faces.

See [shared face evidence](../PROCESSING.md#text-evidence-in-face-assignment)
for caption association, fallback selection and name interpretation.
