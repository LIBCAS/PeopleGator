# LLM request input audit

This audit covers [issue #128](https://github.com/LIBCAS/PeopleGator/issues/128) at
`develop` commit `bbfb0a84eab57f1bb57772561bc654a21456091c`. Request excerpts
come from synthetic documents. The proposals at the end require requester
approval before changes to model inputs or prompts.

## Request inventory

The [engine factory](../people_gator/core/document_parser.py) registers seven
engines. YOLO face detection and face embeddings perform local inference.
The five engines below produce LLM requests. The parser calls
`process_document(document)` for every engine. The standalone detection CLI
also passes a document to that interface. Single-page documents use the same
entry point, and face assignment processes pages internally. The separate
`merge_document_entities` utility uses the shared prompter outside the
registered processing pipeline. This confirms the interface from
[#127](https://github.com/LIBCAS/PeopleGator/issues/127).

[The example INI](../resources/config.example.ini) explicitly selects each
shipped template. [The shared prompter](../people_gator/engines/llm.py)
resolves the configured path against the INI directory or uses an absolute
path, loads its JSON roles and renders Jinja with the engine's data. In the
five shipped resources the system text is static. The user role renders task
data and carries the ordered JPEG data URLs when the engine supplies images.
The Responses API call adds the model, reasoning effort, output token limit
and the generated Pydantic response schema as a strict JSON format. Parallel
batch requests render the same arguments before pool dispatch and return
results in request order. Retries reuse the rendered arguments.

Every top-level context key appears in the shipped templates. For a face
request, Jinja evaluates `caption_entities` to choose a branch. Three empty
fallback lists stay out of the caption branch. An empty caption list selects
the fallback branch and stays out of the user text. The generic diagnostics
check the union of template variables and therefore report neither case as an
unused key. The source evidence can still contain redundant *values* within
rendered sections.

## Text entity detection

[Engine](../people_gator/engines/text_entity_detection.py) · [Prompt](../resources/prompts/text_entity_detection.json)

One request per nonblank OCR chunk. The user role renders the exact chunk as
`OCR_CHUNK: "Čapek 😀\n Karel \nMarie"` (shown on one line here). The sole
variable is `text`. The request has no images. The system asks for
person-like beings, with a canonical proposal, the literal type `being`, a
nullable source-grounded description in `info` and verbatim occurrence
`name` and contiguous `context`. OCR spacing and line breaks allow returned
strings to be located in the original chunk, including multiline and repeated
names. Python uses the originating chunk's original page, line objects and
half-open character offsets to resolve and deduplicate occurrences. The
request needs no occurrence identifier. Keep the existing input.

## Text entity clustering

[Engine](../people_gator/engines/text_entity_clustering.py) · [Prompt](../resources/prompts/text_entity_clustering.json)

One request per eligible multi-mention candidate group. Existing protected
groups and local singletons bypass the model. The user role interpolates
`entities` as a pre-serialized JSON array. For example:

```json
{"index":1,"name":"Karel Čapek","aliases":["Čapek"],"description":"spisovatel","context":"Čapek\nOCR 😀"}
```

The system asks for a full partition by one-based request-local `index`.
Each output cluster includes `entity_indices`, a name drawn from a supplied
name or alias, and nullable short and long descriptions. Python checks complete
membership and resolves indices against the original mentions. Canonical and
verbatim forms can differ in inflection, initials and OCR spelling. Descriptions
supply facts for the output and help distinguish homonyms. OCR context helps with
disambiguation, while the prompt restricts description generation to the supplied
description fields. No images or layout addresses reach the model. An alias
identical to the record's canonical name adds no selectable name form.

## Single-face assignment

[Engine](../people_gator/engines/face_assignment.py) · [Prompt](../resources/prompts/face_assignment.json)

One sequential request per detected face. The user role renders
`face_coordinates`, `caption_text`, `context_text` and the selected entity
sections described below. A captured request included `FACE_COORDINATES:
[10,36]` and `CAPTION_TEXT: "Caption A"`. The first appended image is the target
face crop. The second is the clipped source-region context crop, with a green
box around the target. The `[x,y]` center percentages refer to that crop and
help locate the target. The system asks for a specific document-supported
association and two nullable names, `name_in_text` and `name_normalized`.
The original face reference in the caller correlates the response. The two
images and center provide complementary visual anchors. Keep all three.

## Batch face assignment

[Engine](../people_gator/engines/face_assignment.py) · [Prompt](../resources/prompts/batch_face_assignment.json)

One request per eligible source-region group in sequential, page-parallel or
document-parallel mode. Each sends `faces`, `caption_text`, `context_text`,
the same entity sections as single-face assignment, and one context image with
colored boxes. A captured `FACES` entry was
`{"color":[255,0,0],"color_name":"red","coordinates":[10,36],"id":0}`.

The system asks for a result in input order for each face, with the same two
name fields as the single-face response. It also asks the model to echo
`id` and `coordinates` exactly. Python uses both fields to find the original
face. Relative coordinates, box markers and stable left-to-right input order
help interpret spatial labels. The RGB array and its name denote the same
marker, and only the renderer needs a numeric drawing color. The model
response echoes neither color field. The palette cycles when larger configured
groups exceed its length, so coordinates remain important even with color labels.

### Shared caption and OCR evidence

- `caption_text` comes from original source-region caption metadata.
  `context_text` is newline-joined OCR for lines meeting the context crop's
  overlap threshold. The same text can occur in both, as with `"Caption A"`.
  Caption association and visible OCR supply different evidence about how text
  relates to the image. Keep both inputs.
- `CAPTION_ENTITIES` contains mentions associated with the caption using original
  caption and OCR references. Otherwise `SURROUNDING_ENTITIES` contains mentions
  with original lines that intersect the crop, `PAGE_ENTITIES` contains all
  mentions on the page, and `DOCUMENT_ENTITIES` contains off-page mentions or
  provisional clusters without on-page members. The system treats these groups
  as different strengths of evidence and requires a specific connection to a
  face. The same surrounding occurrence also appears under `PAGE_ENTITIES`,
  which the prompt already says is a repetition.
- A mention record includes the OCR `name` and `context`, optional
  `proposed_name` and `description`, and the collection label in `provenance`.
  An optional `cluster` includes `name`, `short_description`, `description` and
  `provisional: true`. The distinction between OCR and proposed forms helps
  interpret names. Context and descriptions can distinguish people with the same
  name. The enclosing section already supplies the record's locality.
- A captured off-page cluster had `name: "Background cluster"`,
  `aliases: ["Background"]`, null `description` and `short_description`,
  `provisional: true`, `provenance: "document"`, and `sources` containing a
  mention with `name` and `context` both set to `"Background"`. Nested sources
  retain occurrence evidence. The cluster alias list repeats names found in
  those sources, while making the distinct forms easy to scan. The provisional
  flag communicates that this is a text proposal. Keep that status and the
  nested context.

## Entity matching

[Engine](../people_gator/engines/entity_matching.py) · [Prompt](../resources/prompts/entity_matching.json)

One sequential request per eligible unresolved document identity unit after
candidate lookup and hydration. The user role renders `name` as SOURCE NAME,
`context` as SOURCE EVIDENCE, and `entities` as CANDIDATES. No images.

- SOURCE NAME is the exact proposed name allowed in a create response. SOURCE
  EVIDENCE includes that same `name`, other `aliases`, `short_description`,
  `description`, a distinct `descriptions` list, `captions` from source
  regions, and ordered mention `sources`. A mention carries the same evidence
  fields as in face assignment, with `provenance: "text"` and the owning
  cluster summary. Named face-only units can supply captions without textual
  mentions. Names, OCR context, captions and distinct facts help determine
  whether the source is a person and distinguish similar candidates.
- In the capture, SOURCE NAME and SOURCE EVIDENCE's `name` both read
  `"Karel Čapek"`. The long fact `"Czech writer"` appeared as the main
  description, in `descriptions`, and in both occurrence records and both
  nested cluster summaries. Short and long facts can differ, and attaching
  a fact to an occurrence preserves attribution. The source mapping also
  serves app retrieval and the creation journal, so a change to model evidence
  should preserve those consumers and the description-evidence validation.
- A hydrated candidate included `entity_id: "existing"`, `entity_type: "person"`,
  `item_id: 0`, `name: "Karel Čapek"`, `aliases: ["K. Čapek"]`,
  `description: "Czech writer"` and an empty `short_description`.
  The type gates selection. Names, aliases and descriptions support comparison
  and consolidation. The app ID is useful to Python for lookup and linking,
  while the model returns only the request-local `item_id` and exact name to
  select a candidate. Search scores and arbitrary hit fields stay outside
  the request.
- The system calls for `select`, `create` or `unresolved`, with
  `source_is_person`, a nullable `item_id` and `name`, a reason and both
  description strings. For select/create, supported facts become a short and
  long Czech description. Python validates the response against the request;
  it resolves the chosen `item_id` to the hydrated app record. The system role
  still says that ordered sources may contain page provenance and source spans.
  The payload supplies only the generic `"text"` label, with no such addresses.

## Reconciliation with PR #131

[PR #131](https://github.com/LIBCAS/PeopleGator/pull/131) correctly identified
the earlier source-address payloads and preserved legitimate response keys in
its audit. [Issue #132](https://github.com/LIBCAS/PeopleGator/issues/132) and
[merged PR #133](https://github.com/LIBCAS/PeopleGator/pull/133) superseded
its proposed filtering. Detection maps text through original page and line
objects. Face assignment compares original lines, polygons and offsets before
constructing its evidence. Matching and face assignment use the existing
mention evidence method, which constructs semantic records directly. Its
nested records omit layout IDs, positional source indices and span fields
entirely. Response keys `index`, face `id` plus relative center and
`item_id` remain task-local. Candidate `entity_id` is a persistent **app**
identifier and has a separate finding above. The five template files match
their versions before #133. This audit uses the current name and description
structures ahead of the identity and structured name/date work in #121–#125.
[#52](https://github.com/LIBCAS/PeopleGator/issues/52) is the broader prompt
contract review.

## Proposals for requester review

| Proposal | Effect on the request and expected response |
| --- | --- |
| Correct matching's description of ordered sources. | Remove references to page provenance and source spans in the system role and describe the actual OCR/context records. Keep the payload and seven response fields intact. |
| Omit candidate `entity_id` from the matching model input. | Describe and use only `item_id` for selection in the prompt. Python retains the app ID on the hydrated record. Preserve exact-name and person-type checks and the response schema. |
| Render the matching source name once. | Keep SOURCE NAME and omit the identical `name` inside the model evidence mapping. Preserve the name used by retrieval, creation and stored receipts, and keep the exact create response name requirement. |
| Omit a clustering alias only when it exactly matches its canonical input name. | The name remains available for the response and all different OCR aliases remain visible. Allow an empty alias list in the prompt and keep the complete partition contract. |
| Trial omitting the batch RGB array. | Keep its readable color name, the marked image, relative coordinates and IDs. Update the descriptor explanation and preserve the batch response. Compare cases with clustered faces and repeated marker colors. |
| Trial making face locality sections disjoint and omitting repeated face `provenance` labels. | Display each occurrence under its strongest applicable collection. Describe the page list as the remainder of the page and preserve the caption branch and whole-page evidence across the lists. Keep distinctions between separate occurrences with identical text and keep the face response shape. |
| Trial reducing repeated face cluster aliases and matching description copies. | Compare omitting face cluster aliases when nested source names supply the same forms. In matching, trial omitting repeated summaries only if all distinct short/long facts and occurrence attribution remain available. Preserve existing response shapes and description requirements. |

For an approved change, extend the rendered-request assertions for the
affected resource, including the corresponding response correlation and empty
cases. The face and description trials need representative document evidence
to establish whether reducing repetition affects identification or linking.

## Verification

- Reviewed production input builders, both roles of each shipped template,
  the shared renderer and structured response models.
- Captured 48 final requests in 24 checks with a mocked Responses API and an
  inline worker pool. The capture covered 2 detection, 2 clustering, 16 single
  face, 8 sequential batch, 8 page-parallel batch, 8 document-parallel batch and
  4 matching requests. Inspected decoded nested JSON, both roles, image count
  and order, schema and task-local response keys. No source-address fields
  appeared, including in the fallback and matching nested source records.
- The focused suite passed 787 tests in tool runtime mode on Linux with
  Python 3.12.16 and CPU PyTorch. The suite also checks original OCR references
  and response correspondence. These runs used synthetic inputs and mocked
  model and app responses. They establish request wiring and evidence shape.
  Model quality on real documents, live service behavior and custom user
  templates were outside the verification.
