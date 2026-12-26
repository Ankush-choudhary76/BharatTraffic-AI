"""Model-assisted automatic annotation pipeline with provenance tracking."""

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

from bharattraffic.models.detector import TrafficDetector
from bharattraffic.utils.file_utils import atomic_write_json, list_images


@dataclass
class AnnotationRecord:
    annotation_id: str
    image_id: str
    image_path: str
    model_version: str
    predicted_class: str
    class_id: int
    confidence: float
    confidence_tier: str  # high | medium | low
    bbox_xyxy: Tuple[float, float, float, float]
    annotation_source: str = "model_auto"
    review_status: str = "pending_review"  # automatically_generated | pending_review | human_approved | human_corrected | rejected
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def assign_confidence_tier(
    confidence: float,
    high_thresh: float = 0.80,
    medium_thresh: float = 0.50,
) -> str:
    """Categorize prediction confidence into high, medium, or low."""
    if confidence >= high_thresh:
        return "high"
    if confidence >= medium_thresh:
        return "medium"
    return "low"


def generate_auto_annotations(
    detector: TrafficDetector,
    images_dir: Path,
    output_json: Path,
    high_thresh: float = 0.80,
    medium_thresh: float = 0.50,
) -> List[AnnotationRecord]:
    """Run detector on unlabeled images and save structured annotations with provenance."""
    records: List[AnnotationRecord] = []
    for img_path in list_images(images_dir):
        pred = detector.predict_image(img_path)
        for det in pred.detections:
            tier = assign_confidence_tier(det.confidence, high_thresh, medium_thresh)
            records.append(
                AnnotationRecord(
                    annotation_id=str(uuid.uuid4())[:8],
                    image_id=img_path.stem,
                    image_path=str(img_path),
                    model_version=pred.model_name,
                    predicted_class=det.class_name,
                    class_id=det.class_id,
                    confidence=round(det.confidence, 4),
                    confidence_tier=tier,
                    bbox_xyxy=tuple(round(v, 2) for v in det.bbox_xyxy),  # type: ignore[arg-type]
                    annotation_source="model_auto",
                    review_status="pending_review",
                )
            )

    atomic_write_json(output_json, [asdict(r) for r in records])
    return records
