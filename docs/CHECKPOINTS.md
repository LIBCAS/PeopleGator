# Processing checkpoints and recovery

**Only resume or inspect a checkpoint you trust. Loading a Python Pickle can execute code.** Keep the pair and any diagnostic exports in private storage. They can contain page images, OCR, names and raw LLM interactions.

## Save and resume

Set `PROCESSING_CHECKPOINTS = ./processing-checkpoints` in `[PARSE_FOLDER]` or pass `--processing-checkpoints DIR`. The CLI overrides the INI. An absent or empty setting disables saving, and relative checkpoint paths resolve from the working directory.

```bash
peoplegator --config config.ini --input-alto-path input/alto \
  --input-image-path input/images --processing-checkpoints processing-checkpoints
```

The parser writes a stage after each successful engine and after a controlled text detection failure. Each stage goes under `DIR/<run>/<stage-number>-<engine-class>/`. Numbering starts at 0001. Each invocation that saves, including a resumed run, gets its own run directory named `YYYY-MM-DD-HH-MM-SS_<uuid>`. The timestamp uses UTC and a 24-hour clock. Sorting by name orders these runs to second precision. The random UUID suffix distinguishes runs started within the same second.

Each stage contains two files, written in this order.

- `document.pkl` contains the complete document at the stage boundary, including layouts, shared identities, prompts, linking receipts and any cached images. For both confirmed and uncertain entity creates, new receipts retain the descriptions submitted in the POST.
- `checkpoint.json` contains the document ID, stage engine class, zero-based `last_completed` index and zero-based `next_step` index into the loaded engine list. Only `next_step` controls resume.

Pass the stage directory or its `checkpoint.json`. A copied pair works on its own, and existing UUID-only run directories can still be used. For example, if the first engine was face detection, substitute its actual run directory below.

```bash
peoplegator --config config.ini \
  --resume-from-checkpoint 'processing-checkpoints/2026-12-03-13-38-07_6c0dc6f0478f4e3a9c61491fa82b1234/0001-FaceDetectionYoloEngine' \
  --processing-checkpoints '' --output-alto-path recovered/alto
```

The Pickle preserves the resolved source stems in `page_order`, the ordered
`page_layouts`, and the references from text mentions to their original OCR
lines. Older Pickles can lack `page_order` and still resume in their stored
layout order.

Resume skips fresh XML/metadata loading and the initial app import. It runs the remaining engines with the current settings, device and credentials. Choose a checkpoint whose index fits the intended engine order. To save subsequent stages elsewhere, supply a new checkpoint output directory. A final-stage checkpoint goes straight to the requested app and file exports, including relocated face-prompt output.

Use a successfully written pair for recovery. An interrupted save can leave an incomplete stage. Filesystem, JSON and Pickle errors surface directly, and a load failure stops processing. Cached images can make the Pickle large. Keep original files at their recorded paths when a later operation needs them, such as lazy JPEG loading or ALTO export using the source XML.

## Resume unfinished text detection

On a terminal failure from the text detector, the parser stops before later
engines and final exports. With saving enabled, it writes the usual Pickle/JSON
pair after already-started parallel requests finish. It saves once at this
boundary. Unexpected termination, operating-system crashes and programming
errors have no unfinished-stage recovery guarantee.

The unfinished stage identifies the failed detection engine in `engine` and
sets `unfinished` to `true`. Its `next_step` is the failed engine's zero-based
index. Its `last_completed` is the preceding index, or `-1` when detection is
first. The Pickle holds the original source-mapped chunks, each chunk's rendered
prompts and raw attempt responses, and the pre-existing mentions. It contains no
new detection mentions or service credentials. If saving fails, the error
includes the original detection failure as exception context.

Pass this stage to `--resume-from-checkpoint` to retry detection. The detector
reuses the saved chunks and the latest accepted response per chunk that passes
current response validation, including a valid empty result. It sends fresh
requests for the remaining nonblank chunks using the current request settings,
then applies current matching settings to all results in original order.
**You are responsible for choosing the correct checkpoint and configuration.**
There are no configuration comparisons or automatic chunk regeneration. If
`next_step` no longer points at a text detection engine, processing logs a
warning and continues from that index under the usual resume rules.

A repeated failure saves the combined attempt histories to a new run directory
when saving is enabled. Earlier checkpoints are left intact. With saving
disabled, the detector still reuses loaded histories in memory. Successful
detection clears the chunks before the completed-stage save. Keep unfinished
pairs in private storage if you need to inspect their raw interactions.

## Inspect a stage

```bash
python -m user_scripts.inspect_checkpoint ./stage
python -m user_scripts.inspect_checkpoint ./stage/checkpoint.json \
  --details ocr entities --output-path diagnostics/stage.json
```

Inspection loads the same pair and prints JSON to stdout. With `--output-path`, it creates any missing parent directories and writes directly to the selected file. The two input files are protected from overwrite. It reports counts and document identity. Choose from `ocr`, `regions` (including faces) and `entities` (mentions, sources and cluster membership).
In each page group, mention source spans contain the original OCR line ID and
half-open transcription offsets. Cluster membership uses report-local references
to mention entries. Inspection requires the model classes and their dependencies only.

## App writes and legacy recovery

A checkpoint records state **at its engine boundary and before final exports**. Resuming an older stage can repeat entity creation, append duplicate annotations or repeat a destructive app export. Check the app after an uncertain write, reconcile its state, and enable export only when intended. Receipts in the saved document reflect what the engine knew at that stage.

Native Pickle requires compatible Python classes and pickleable fields.
Use the producing PeopleGator version to recover checkpoints from before text
detection began storing chunk histories.
Checkpoints whose mentions were stored with `line`, `span`, `source_spans`
and `text` require a PeopleGator version that supports those fields.
Older payloads can contain custom external-image references or need legacy
metadata handling. Keep the previous PeopleGator version and original history
and assets for recovery of old checkpoints.

Entity matching uses the journal stored on the document, including when a
checkpoint contains a single-page document.
