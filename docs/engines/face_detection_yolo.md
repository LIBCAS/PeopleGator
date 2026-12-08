# `FACE_DETECTION_YOLO`

Detects faces in selected source-region images and records bounding boxes, confidence, and five landmarks (eyes, nose, and mouth corners).

## Configuration

| name | required | default value | description |
| --- | --- | --- | --- |
| `METHOD` | True | — | Selects `FACE_DETECTION_YOLO`. |
| `MODEL_PATH` | True | — | Path to a compatible YOLO face/keypoint model. |
| `DETECTION_THRESHOLD` | False | `0.2` | Minimum face detection confidence. |
| `IMAGE_SIZE` | False | `640` | Image size used during YOLO inference. |
| `AGNOSTIC_NMS` | False | `False` | Enables class-agnostic non-maximum suppression. |
| `categories` | False | `None` | Source-region categories to process; `None` uses all eligible regions. |
