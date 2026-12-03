"""Local face embedding inference using the timm ArcFace input convention."""

from math import ceil

import cv2
import numpy as np
import torch
from anno_page.core.embedding import ObjectEmbedding, ProcessingInfo
from PIL import Image
from torchvision.transforms.v2 import functional as tv_functional

from people_gator.core.services import DateTimeService
from people_gator.core.utils import config_get_dtype, config_get_list
from people_gator.engines.base import DocumentProcessingEngine
from people_gator.globals import software_name, software_version


def _usable_landmarks(points, image_shape, bounds, source_region):
    """Check that the points can define an alignment on the page.

    Args:
        points: Five landmark pairs in page coordinates.
        image_shape: Shape of the original page image.
        bounds: Face bounding box in page pixels.
        source_region: Optional original detector crop region.
    """
    if not np.isfinite(points).all() or len(np.unique(points, axis=0)) < len(points):
        return False

    x, y = points.T
    height, width = image_shape[:2]
    if not np.any((0 <= x) & (x < width) & (0 <= y) & (y < height)):
        return False

    # YOLO's crop-relative (0, 0) can appear at the source region's origin.
    # A corner inside the face bounds can be a real landmark.
    x_min, y_min, x_max, y_max = bounds
    origins = [(0, 0)]
    if source_region is not None:
        origins.append(source_region.get_polygon_bounding_box()[:2])
    for origin_x, origin_y in origins:
        if np.any((x == origin_x) & (y == origin_y)):
            if not (x_min <= origin_x <= x_max and y_min <= origin_y <= y_max):
                return False

    return np.linalg.matrix_rank(points - points[0]) == 2


class FaceEmbeddingEngine(DocumentProcessingEngine):
    """Append structured embeddings to existing face regions."""

    def __init__(self, config, device, config_path):
        """Load the configured pretrained model once in evaluation mode.

        Args:
            config: INI section for the face embedding stage.
            device: Device on which the model runs.
            config_path: Base directory for engine resources.
        """
        super().__init__(config, device, config_path)

        import timm

        self.alignment_method = self.config.get("ALIGNMENT_METHOD", "DCGM")
        if self.alignment_method not in ("OPENCV", "DCGM"):
            raise ValueError(f"Unknown face embedding ALIGNMENT_METHOD: {self.alignment_method}")
        self.alignment_size = tuple(config_get_list(
            self.config, "ALIGNMENT_SIZE", fallback=[112, 112],
        ))
        # ArcFace reference from the model author's timm-face IJB evaluation.
        self.reference_landmarks = np.array(config_get_list(
            self.config, "ALIGNMENT_REFERENCE_LANDMARKS", fallback=[
                [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                [41.5493, 92.3655], [70.7299, 92.2041],
            ],
        ), dtype=np.float32)
        if self.alignment_method == "DCGM":
            reference = (self.reference_landmarks / np.array(self.alignment_size, dtype=np.float32)).astype(float)
            self.reference_center = reference.mean(axis=0)
            self.centered_reference = reference - self.reference_center
            self.reference_distances = np.linalg.norm(self.centered_reference, axis=1)

        self.model_name = self.config["MODEL"]
        self.precision = config_get_dtype(self.config, "PRECISION", fallback=torch.float32)
        self.decimal_places = self.config.getint("DECIMAL_PLACES", None)
        if self.decimal_places == 0:
            self.logger.warning("DECIMAL_PLACES = 0 can round normalized face embeddings to all-zero vectors")
        self.model = timm.create_model(f"hf-hub:{self.model_name}", pretrained=True)
        self.model.to(device=self.device, dtype=self.precision).eval()

    def _align_opencv(self, page_image, points):
        """Warp page pixels directly to the configured ArcFace input.

        Args:
            page_image: Original BGR page pixels.
            points: Usable landmarks in page coordinates.
        """
        transform, _ = cv2.estimateAffinePartial2D(
            points, self.reference_landmarks, ransacReprojThreshold=float("inf"),
        )
        if transform is None or not np.isfinite(transform).all() or not np.any(transform[0, :2]):
            return None
        return cv2.warpAffine(page_image, transform, self.alignment_size, flags=cv2.INTER_CUBIC)

    def _align_dcgm(self, page_image, points):
        """Crop at the scale of the source pixels, then resize as in DCGM.

        Args:
            page_image: Original BGR page pixels.
            points: Usable landmarks in page coordinates.
        """
        center = points.mean(axis=0)
        centered = points - center
        distances = np.linalg.norm(centered, axis=1)
        if np.any(distances == 0):
            return None

        scale = np.mean(self.reference_distances / distances)
        if not np.isfinite(scale) or scale <= 0 or not np.isfinite(1 / scale):
            return None
        left, _, right = np.linalg.svd(self.centered_reference.T @ (centered * scale))
        # The inverse maps native crop coordinates back to page pixels.
        inverse_rotation = left @ right
        offset = center - (self.reference_center / scale) @ inverse_rotation
        inverse_affine = np.column_stack((inverse_rotation.T, offset))
        native_side = ceil(1 / scale)
        crop = Image.fromarray(page_image).transform(
            (native_side, native_side), Image.Transform.AFFINE,
            data=inverse_affine.ravel(), resample=Image.Resampling.BILINEAR,
        )
        width, height = self.alignment_size
        resized = tv_functional.resize(tv_functional.to_image(crop), [height, width], antialias=True)
        return resized.permute(1, 2, 0).numpy()

    def _face_image(self, page_image, face):
        """Return aligned BGR pixels, a resized bounding box, or None for an empty crop.

        Args:
            page_image: Original BGR page pixels.
            face: Face region with page-coordinate landmarks and polygon.
        """
        bounds = face.get_polygon_bounding_box()
        metadata = face.face_metadata
        landmarks = (
            metadata.left_eye_position, metadata.right_eye_position,
            metadata.nose_position, metadata.left_mouth_corner_position,
            metadata.right_mouth_corner_position,
        )
        if all(point is not None for point in landmarks):
            points = np.array([(point.x, point.y) for point in landmarks], dtype=float)
            if _usable_landmarks(points, page_image.shape, bounds, face.source_region):
                try:
                    if self.alignment_method == "DCGM":
                        aligned = self._align_dcgm(page_image, points)
                    else:
                        aligned = self._align_opencv(page_image, points)
                    if aligned is not None:
                        return aligned
                except (cv2.error, np.linalg.LinAlgError, OverflowError) as exc:
                    self.logger.debug("Face %s: %s alignment failed (%s); using bounding box crop",
                                      face.id, self.alignment_method, type(exc).__name__)

        x_min, y_min, x_max, y_max = bounds
        crop = page_image[max(0, y_min):max(0, y_max), max(0, x_min):max(0, x_max)]
        if crop.size == 0:
            return None
        return cv2.resize(crop, self.alignment_size, interpolation=cv2.INTER_CUBIC)

    def process_document(self, document):
        """Attach embeddings and return the original document.

        Args:
            document: Document with original face regions and page images.
        """
        for page in document.page_layouts:
            faces = page.faces
            if not faces:
                continue
            page_image = document.get_page_image(page)
            self.logger.debug("Document %s page %s: computing embeddings for %d faces",
                              document.id, page.id, len(faces))
            for face in faces:
                image = self._face_image(page_image, face)
                if image is None:
                    self.logger.debug("Document %s page %s face %s: skipped embedding; empty crop",
                                      document.id, page.id, face.id)
                    continue

                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                # Scale pixels to [0, 1], then apply mean and std of 0.5.
                pixels = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
                pixels = (pixels.float() / 255 - 0.5) / 0.5
                pixels = pixels.to(device=self.device, dtype=self.precision)
                with torch.no_grad():
                    features = self.model(pixels)
                    values = torch.nn.functional.normalize(features.float(), dim=1)[0].cpu().tolist()
                if self.decimal_places is not None:
                    values = [round(value, self.decimal_places) for value in values]

                face.embeddings.append(ObjectEmbedding(
                    id=f"uuid:{face.face_metadata.mods_uuid}",
                    tag_id=face.id,
                    page_uuid=page.id,
                    category="face",
                    embedding=values,
                    processing_info=ProcessingInfo(
                        system=software_name,
                        version=software_version,
                        datetime=DateTimeService.get_datetime_now().isoformat(),
                        model=self.model_name,
                        decimal_places=self.decimal_places,
                        precision=str(features.dtype),
                    ),
                ))
        return document
