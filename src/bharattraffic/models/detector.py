"""Ultralytics YOLO11n detector wrapper for Indian traffic scenes."""

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from bharattraffic.models.device import select_device
from bharattraffic.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]
    track_id: Optional[int] = None


@dataclass
class ImagePrediction:
    image_path: str
    image_width: int
    image_height: int
    detections: List[Detection] = field(default_factory=list)
    latency_ms: float = 0.0
    model_name: str = "yolo11n.pt"


class TrafficDetector:
    """Wrapper around Ultralytics YOLO for inference and tracking."""

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        device: str = "auto",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
    ):
        from ultralytics import YOLO

        self.model_path = model_path
        self.device = select_device(device)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.model = YOLO(model_path)
        logger.info("Loaded model %s on device=%s", model_path, self.device)

    def predict_image(
        self,
        image_input: Path | str | np.ndarray,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
    ) -> ImagePrediction:
        """Run object detection on a single image."""
        conf = conf_threshold if conf_threshold is not None else self.conf_threshold
        iou = iou_threshold if iou_threshold is not None else self.iou_threshold

        t0 = time.perf_counter()
        results = self.model.predict(
            source=image_input,
            conf=conf,
            iou=iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        res = results[0]
        h, w = res.orig_shape
        detections: List[Detection] = []
        if res.boxes is not None:
            for box in res.boxes:
                cls_id = int(box.cls.item())
                cls_name = str(res.names.get(cls_id, f"class_{cls_id}"))
                score = float(box.conf.item())
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                detections.append(
                    Detection(
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=score,
                        bbox_xyxy=(x1, y1, x2, y2),
                    )
                )

        return ImagePrediction(
            image_path=str(image_input) if not isinstance(image_input, np.ndarray) else "ndarray",
            image_width=w,
            image_height=h,
            detections=detections,
            latency_ms=round(latency_ms, 2),
            model_name=Path(self.model_path).name,
        )

    def predict_batch(self, image_paths: List[Path]) -> List[ImagePrediction]:
        """Run object detection on a list of image paths."""
        return [self.predict_image(p) for p in image_paths]
