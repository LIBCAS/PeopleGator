# `FACE_EMBEDDING`

Enable this stage by adding an `[ENGINE_FACE_EMBEDDING]` section. In a pipeline
with face detection, place it after detection. The stage also accepts existing
or imported faces, including unnamed faces. It uses the original page image
and the five landmarks to align each face to the ArcFace reference. Both methods
resize the face's bounding-box crop with bicubic interpolation if alignment fails
or the landmarks are missing or unusable. Examples include duplicate or collinear
points, a detector origin inconsistent with the face box, and points lying wholly
outside the page. The stage skips an empty fallback crop and propagates model
execution errors.

## Configuration

| name | required | default value | description |
| --- | --- | --- | --- |
| `METHOD` | True | — | Selects `FACE_EMBEDDING`. |
| `MODEL` | True | — | Hugging Face timm model identifier. The example uses `gaunernst/vit_small_patch8_gap_112.cosface_ms1mv3`. |
| `PRECISION` | False | `float32` | PeopleGator uses the AnnoPage dtype conventions. It accepts `float32`, `float16`, `bfloat16` and the aliases `fp32`, `fp16`, `bf16` case-insensitively. Missing and unrecognized values use `float32`. |
| `ALIGNMENT_METHOD` | False | `DCGM` | `DCGM` uses mean centered landmark-distance ratios for scale and SVD for rotation, then applies the inverse affine transform to a native-size bilinear crop and resizes with antialiased bilinear interpolation. Set `OPENCV` to estimate a partial affine transform and warp directly with bicubic interpolation. |
| `ALIGNMENT_SIZE` | False | `[112, 112]` | JSON list of output width and height in pixels. The documented model requires `[112, 112]`. |
| `ALIGNMENT_REFERENCE_LANDMARKS` | False | ArcFace values below | JSON list of five `[x, y]` pairs in output pixels, in left eye, right eye, nose, left mouth corner, right mouth corner order. DCGM divides each coordinate by the corresponding output dimension. |
| `DECIMAL_PLACES` | False | `None` | Optional integer used to round the L2-normalized vector. Omit it to keep the full computed values. |

The default ArcFace reference is
`[[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]]`.
Missing list settings use their defaults. Invalid JSON and non-list values log
a warning and use the same defaults.

When `DECIMAL_PLACES = 0`, the engine warns at initialization because integer
rounding can produce an all-zero normalized vector. It still applies the
configured rounding. PeopleGatorApp face export skips all-zero vectors.

## Inference and output

The engine loads pretrained weights once per instance and runs locally with
`timm` from the `tool` and `full` extras. For the example model, RGB inputs
are 112×112 and the model produces 512 values per face. Each run appends one
structured result per processed face. See [face embedding outputs](../OUTPUT_FORMATS.md#face-embeddings).
