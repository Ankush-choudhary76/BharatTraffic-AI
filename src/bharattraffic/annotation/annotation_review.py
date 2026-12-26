"""Human-in-the-loop annotation review and persistence."""

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from bharattraffic.utils.file_utils import atomic_write_json, load_json


class AnnotationReviewStore:
    """Manages loading, updating, and persisting human review decisions."""

    def __init__(self, store_path: Path):
        self.store_path = store_path
        self.records: List[Dict[str, Any]] = load_json(store_path) if store_path.exists() else []

    def save(self) -> None:
        atomic_write_json(self.store_path, self.records)

    def approve(self, annotation_id: str) -> bool:
        for rec in self.records:
            if rec.get("annotation_id") == annotation_id:
                rec["review_status"] = "human_approved"
                rec["reviewed_at"] = datetime.now(timezone.utc).isoformat()
                self.save()
                return True
        return False

    def reject(self, annotation_id: str) -> bool:
        for rec in self.records:
            if rec.get("annotation_id") == annotation_id:
                rec["review_status"] = "rejected"
                rec["reviewed_at"] = datetime.now(timezone.utc).isoformat()
                self.save()
                return True
        return False

    def correct(
        self,
        annotation_id: str,
        new_class_id: Optional[int] = None,
        new_class_name: Optional[str] = None,
        new_bbox_xyxy: Optional[Tuple[float, float, float, float]] = None,
    ) -> bool:
        for rec in self.records:
            if rec.get("annotation_id") == annotation_id:
                if new_class_id is not None:
                    rec["class_id"] = new_class_id
                if new_class_name is not None:
                    rec["predicted_class"] = new_class_name
                if new_bbox_xyxy is not None:
                    rec["bbox_xyxy"] = list(new_bbox_xyxy)
                rec["review_status"] = "human_corrected"
                rec["reviewed_at"] = datetime.now(timezone.utc).isoformat()
                self.save()
                return True
        return False

    def add_manual(
        self,
        image_id: str,
        image_path: str,
        class_id: int,
        class_name: str,
        bbox_xyxy: Tuple[float, float, float, float],
    ) -> Dict[str, Any]:
        rec = {
            "annotation_id": str(uuid.uuid4())[:8],
            "image_id": image_id,
            "image_path": image_path,
            "model_version": "manual",
            "predicted_class": class_name,
            "class_id": class_id,
            "confidence": 1.0,
            "confidence_tier": "high",
            "bbox_xyxy": list(bbox_xyxy),
            "annotation_source": "human_manual",
            "review_status": "human_approved",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self.records.append(rec)
        self.save()
        return rec
