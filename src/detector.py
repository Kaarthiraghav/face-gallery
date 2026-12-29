from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import uuid

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from PIL import Image, ImageOps

from src.config import (
    DETECTION_SIZE,
    DETECTION_THRESHOLD,
    INSIGHTFACE_MODEL,
    MAX_IMAGE_SIDE_PX,
    MIN_FACE_SIZE_PX,
    THUMBNAILS_DIR,
)


@dataclass
class DetectedFace:
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2) in original image coords
    det_score: float
    embedding: np.ndarray                    # L2-normalized float32 (512,)
    crop_path: str                           # Relative or absolute path to saved avatar


_face_app: Optional[FaceAnalysis] = None


def get_face_app() -> FaceAnalysis:
    """Lazy-load InsightFace once as a singleton."""
    global _face_app
    if _face_app is None:
        app = FaceAnalysis(
            name=INSIGHTFACE_MODEL,
            providers=["CPUExecutionProvider"],
        )
        app.prepare(ctx_id=0, det_size=DETECTION_SIZE)
        _face_app = app
    return _face_app


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        return vec.astype(np.float32)
    return (vec / norm).astype(np.float32)


def _save_face_crop(
    rgb_image: np.ndarray,
    bbox: tuple[float, float, float, float],
    padding_ratio: float = 0.25,
    output_size: int = 256,
) -> str:
    """Crop a padded square around the face and save as JPEG thumbnail."""
    h, w = rgb_image.shape[:2]
    x1, y1, x2, y2 = bbox
    box_w = x2 - x1
    box_h = y2 - y1
    side = max(box_w, box_h) * (1.0 + padding_ratio * 2.0)

    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    crop_x1 = max(0, int(round(cx - side / 2.0)))
    crop_y1 = max(0, int(round(cy - side / 2.0)))
    crop_x2 = min(w, int(round(cx + side / 2.0)))
    crop_y2 = min(h, int(round(cy + side / 2.0)))

    crop = rgb_image[crop_y1:crop_y2, crop_x1:crop_x2]
    if crop.size == 0:
        crop = rgb_image[max(0, int(y1)):min(h, int(y2)), max(0, int(x1)):min(w, int(x2))]

    pil_crop = Image.fromarray(crop).resize((output_size, output_size), Image.Resampling.LANCZOS)
    filename = f"{uuid.uuid4().hex}.jpg"
    out_path = THUMBNAILS_DIR / filename
    pil_crop.save(out_path, format="JPEG", quality=90)
    return str(out_path)


def extract_faces(image_path: str | Path) -> tuple[int, int, list[DetectedFace]]:
    """
    Read an image, fix EXIF orientation, detect faces, and return:
    (original_width, original_height, list_of_DetectedFace)
    """
    path = Path(image_path)
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        orig_w, orig_h = img.size
        rgb_full = np.array(img)

    # Downscale in memory for fast detection on large photos
    max_side = max(orig_w, orig_h)
    if max_side > MAX_IMAGE_SIDE_PX:
        scale = MAX_IMAGE_SIDE_PX / float(max_side)
        det_w = int(round(orig_w * scale))
        det_h = int(round(orig_h * scale))
        rgb_det = cv2.resize(rgb_full, (det_w, det_h), interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
        rgb_det = rgb_full

    # InsightFace expects BGR numpy arrays (OpenCV convention)
    bgr_det = cv2.cvtColor(rgb_det, cv2.COLOR_RGB2BGR)

    app = get_face_app()
    raw_faces = app.get(bgr_det)

    results: list[DetectedFace] = []
    for face in raw_faces:
        det_score = float(face.det_score)
        if det_score < DETECTION_THRESHOLD:
            continue

        # Map bounding box back to original image coordinates
        x1, y1, x2, y2 = [float(v) / scale for v in face.bbox]
        x1 = max(0.0, min(x1, float(orig_w)))
        y1 = max(0.0, min(y1, float(orig_h)))
        x2 = max(0.0, min(x2, float(orig_w)))
        y2 = max(0.0, min(y2, float(orig_h)))

        # Skip tiny/distant background faces
        if (x2 - x1) < MIN_FACE_SIZE_PX or (y2 - y1) < MIN_FACE_SIZE_PX:
            continue

        embedding = _l2_normalize(np.asarray(face.embedding, dtype=np.float32))
        crop_path = _save_face_crop(rgb_full, (x1, y1, x2, y2))

        results.append(
            DetectedFace(
                bbox=(x1, y1, x2, y2),
                det_score=det_score,
                embedding=embedding,
                crop_path=crop_path,
            )
        )

    return orig_w, orig_h, results