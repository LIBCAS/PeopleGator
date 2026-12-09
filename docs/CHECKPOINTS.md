# Processing checkpoints and recovery

**Only resume or inspect a checkpoint you trust. Loading a Python Pickle can execute code.** Keep the pair and any diagnostic exports in private storage. They can contain page images, OCR, names and raw LLM interactions.

See the [user manual](USER_MANUAL.md#inspect-processing-and-resume) for other diagnostics and the [technical manual](TECHNICAL_MANUAL.md) for the chapter order.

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

Use a complete pair and keep original files at their recorded paths when later stages use lazy JPEG loading or enrich the source ALTO XML.

## Resume unfinished text detection

On a terminal failure from the text detector, the parser stops before later
engines and final exports. With saving enabled, it writes the usual Pickle/JSON
pair once after already-started parallel requests finish.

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
Use the engine order corresponding to the stage index and the request settings intended
for the retry. Resume uses the stored chunks and the index in `next_step`.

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

## App writes and retained state

A checkpoint records the document before final app and file exports.
Resuming reruns the engines from `next_step` and performs the selected
exports. An app-connected resume refreshes linked text identities and uses
the linking journal as saved at the stage boundary, including in single-page
documents. Each app export submits the eligible annotations from the loaded
document. See the [app export contracts](OUTPUT_FORMATS.md#peoplegatorapp-face-export).

Native Pickle requires compatible Python classes and pickleable fields. Use
the producing PeopleGator version to load a saved document.
