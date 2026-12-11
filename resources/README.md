# Processing prompt resources

Select these files explicitly through each engine's `PROMPT_TEMPLATE_PATH` in
the INI passed to `python -m people_gator.user_scripts.parse_folder --config ...`.
[config.example.ini](config.example.ini) shows all engine sections in processing
order, with paths relative to the INI directory. Operators can use other populated
files, including absolute paths outside the repository, without changing code.

| Engine | JSON file |
| --- | --- |
| [`TEXT_ENTITY_DETECTION`](../docs/engines/text_entity_detection.md#llm-request-and-response) | [text_entity_detection.json](prompts/text_entity_detection.json) |
| [`TEXT_ENTITY_CLUSTERING`](../docs/engines/text_entity_clustering.md#llm-request-and-response) | [text_entity_clustering.json](prompts/text_entity_clustering.json) |
| [`LLM_FACE_ASSIGNMENT`](../docs/engines/llm_face_assignment.md#llm-request-and-response) | [face_assignment.json](prompts/face_assignment.json) |
| [`LLM_BATCH_FACE_ASSIGNMENT`](../docs/engines/llm_batch_face_assignment.md#llm-request-and-response) | [batch_face_assignment.json](prompts/batch_face_assignment.json) |
| [`ENTITY_MATCHING`](../docs/engines/entity_matching.md#llm-request-and-response) | [entity_matching.json](prompts/entity_matching.json) |

Each engine specification documents the template's exact placeholders,
evidence, images and response fields. The JSON files are the source for
the prompt text.

All supplied keys are referenced by the compiled templates, including conditional
face branches, so representative engine contexts render without missing/unused
key warnings. Prompts do not enforce model behavior: Python retains its existing
structural, source-mapping and reference checks. Assess identification, extraction
and summary quality against your corpus. No bundled default or resource discovery
exists.

See [Processing](../docs/PROCESSING.md#shared-llm-prompt-configuration-and-data-diagnostics)
for shared validation and request handling. Deploy the INI and
referenced files together, preserving relative paths or using accessible absolute
paths. For workers, provision them relative to the worker engine's `config.ini`.
These repository resources are not automatically installed as wheel package data.
Credentials, service endpoints and face models must be supplied separately.
