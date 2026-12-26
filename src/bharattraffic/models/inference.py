"""Batch inference runner with JSON, YOLO export, and optional privacy blurring."""

from dataclasses import asdict
from pathlib import Path
from typing import List

import cv2

from bharattraffic.datasets.yolo_converter import write_yolo_labels, xyxy_to_yolo
from bharattraffic.models.detector import ImagePrediction, TrafficDetector
from bharattraffic.utils.file_utils import atomic_write_json, list_images
from bharattraffic.visualization.bounding_boxes import draw_detections


def run_inference_directory(
    detector: TrafficDetector,
    input_dir: Path,
    output_dir: Path,
    save_annotated: bool = True,
    export_json: bool = True,
    export_yolo: bool = True,
    privacy_blur: bool = False,
) -> List[ImagePrediction]:
    """Run inference on all images in input_dir and save predictions."""
    output_dir.mkdir(parents=True, exist_ok=True)
    images = list_images(input_dir)
    predictions: List[ImagePrediction] = []

    for img_path in images:
        pred = detector.predict_image(img_path)
        predictions.append(pred)

        if save_annotated:
            img = cv2.imread(str(img_path))
            if img is not None:
                annotated = draw_detections(img, pred.detections, privacy_blur=privacy_blur)
                ann_dir = output_dir / "annotated"
                ann_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(ann_dir / img_path.name), annotated)

        if export_yolo:
            yolo_records = []
            for det in pred.detections:
                xc, yc, w, h = xyxy_to_yolo(det.bbox_xyxy, pred.image_width, pred.image_height)
                yolo_records.append((det.class_id, xc, yc, w, h))
            write_yolo_labels(output_dir / "yolo_labels" / f"{img_path.stem}.txt", yolo_records)

    if export_json:
        atomic_write_json(
            output_dir / "predictions.json",
            [asdict(p) for p in predictions],
        )

    return predictions
