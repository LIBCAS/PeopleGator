# `FACE_DETECTION_YOLO`

Detects faces in selected source-region images and records bounding boxes, confidence, and five landmarks (eyes, nose, and mouth corners).

The engine selects page regions, crops their bounding boxes from the page
image and runs YOLO on the nonempty crops for each page. It translates boxes
and landmarks from crop coordinates to page-image pixels, then adds face
regions with confidence, landmarks, provenance and a reference to the original
source region. Each detection starts with an unnamed, unlinked person identity.

## Configuration

| name | required | default value | description |
| --- | --- | --- | --- |
| `METHOD` | True | — | Selects `FACE_DETECTION_YOLO`. |
| `MODEL_PATH` | True | — | Path to a compatible YOLO face/keypoint model, relative to the INI directory or absolute. |
| `DETECTION_THRESHOLD` | False | `0.2` | Minimum face detection confidence. |
| `IMAGE_SIZE` | False | `640` | Image size used during YOLO inference. |
| `AGNOSTIC_NMS` | False | `False` | Enables class-agnostic non-maximum suppression. |
| `categories` | False | `None` | JSON list of source-region categories, matched case-insensitively. Omit it to use all eligible regions. |
