"""Confidence-ranked object detection evaluation metrics (AP@50, Precision, Recall, F1)."""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from bharattraffic.annotation.quality_assessment import compute_iou


@dataclass
class DetectionPrediction:
    image_id: str
    class_id: int
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]


@dataclass
class GroundTruthBox:
    image_id: str
    class_id: int
    bbox_xyxy: Tuple[float, float, float, float]


@dataclass
class EvaluationSummary:
    map50: float
    precision: float
    recall: float
    f1: float
    per_class_ap50: Dict[int, float] = field(default_factory=dict)
    size_ap50: Dict[str, float] = field(default_factory=dict)


def compute_ap_from_pr(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute Average Precision (AP) using all-point interpolation."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_detections(
    predictions: List[DetectionPrediction],
    ground_truths: List[GroundTruthBox],
    iou_threshold: float = 0.50,
) -> EvaluationSummary:
    """Evaluate confidence-ranked predictions against ground truth boxes."""
    classes = sorted({gt.class_id for gt in ground_truths} | {p.class_id for p in predictions})
    per_class_ap: Dict[int, float] = {}
    total_tp = 0
    total_fp = 0
    total_gt = len(ground_truths)

    for cls_id in classes:
        cls_preds = sorted(
            [p for p in predictions if p.class_id == cls_id],
            key=lambda x: x.confidence,
            reverse=True,
        )
        cls_gts = [gt for gt in ground_truths if gt.class_id == cls_id]
        n_gt = len(cls_gts)
        if n_gt == 0:
            per_class_ap[cls_id] = 0.0
            total_fp += len(cls_preds)
            continue
        if not cls_preds:
            per_class_ap[cls_id] = 0.0
            continue

        matched_gt: Dict[str, set[int]] = {}
        gt_by_img: Dict[str, List[GroundTruthBox]] = {}
        for gt in cls_gts:
            gt_by_img.setdefault(gt.image_id, []).append(gt)

        tp = np.zeros(len(cls_preds), dtype=np.float64)
        fp = np.zeros(len(cls_preds), dtype=np.float64)

        for i, pred in enumerate(cls_preds):
            img_gts = gt_by_img.get(pred.image_id, [])
            best_iou = 0.0
            best_idx = -1
            for j, gt in enumerate(img_gts):
                iou = compute_iou(pred.bbox_xyxy, gt.bbox_xyxy)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = j

            used = matched_gt.setdefault(pred.image_id, set())
            if best_iou >= iou_threshold and best_idx not in used:
                tp[i] = 1.0
                used.add(best_idx)
            else:
                fp[i] = 1.0

        total_tp += int(tp.sum())
        total_fp += int(fp.sum())

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recalls = tp_cum / n_gt
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
        per_class_ap[cls_id] = round(compute_ap_from_pr(recalls, precisions), 4)

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / total_gt if total_gt > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    map50 = float(np.mean(list(per_class_ap.values()))) if per_class_ap else 0.0

    return EvaluationSummary(
        map50=round(map50, 4),
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        per_class_ap50=per_class_ap,
    )
