"""Error analysis: false positives, false negatives, and traffic density breakdown."""

from dataclasses import dataclass
from typing import Dict, List

from bharattraffic.annotation.quality_assessment import compute_iou
from bharattraffic.evaluation.metrics import DetectionPrediction, GroundTruthBox


@dataclass
class ErrorAnalysisReport:
    false_positives: int
    false_negatives: int
    true_positives: int
    density_counts: Dict[str, int]


def analyze_errors(
    predictions: List[DetectionPrediction],
    ground_truths: List[GroundTruthBox],
    iou_threshold: float = 0.50,
) -> ErrorAnalysisReport:
    """Count true positives, false positives, false negatives, and density groups."""
    gt_by_img: Dict[str, List[GroundTruthBox]] = {}
    pred_by_img: Dict[str, List[DetectionPrediction]] = {}
    for gt in ground_truths:
        gt_by_img.setdefault(gt.image_id, []).append(gt)
    for pred in predictions:
        pred_by_img.setdefault(pred.image_id, []).append(pred)

    tp = 0
    fp = 0
    fn = 0
    density = {"low": 0, "medium": 0, "high": 0}

    all_imgs = set(gt_by_img.keys()) | set(pred_by_img.keys())
    for img_id in all_imgs:
        gts = gt_by_img.get(img_id, [])
        preds = sorted(pred_by_img.get(img_id, []), key=lambda x: x.confidence, reverse=True)
        n_gt = len(gts)
        if n_gt <= 3:
            density["low"] += 1
        elif n_gt <= 10:
            density["medium"] += 1
        else:
            density["high"] += 1

        matched = set()
        for p in preds:
            best_iou = 0.0
            best_idx = -1
            for j, gt in enumerate(gts):
                if p.class_id == gt.class_id and j not in matched:
                    iou = compute_iou(p.bbox_xyxy, gt.bbox_xyxy)
                    if iou > best_iou:
                        best_iou = iou
                        best_idx = j
            if best_iou >= iou_threshold and best_idx >= 0:
                tp += 1
                matched.add(best_idx)
            else:
                fp += 1
        fn += n_gt - len(matched)

    return ErrorAnalysisReport(
        false_positives=fp,
        false_negatives=fn,
        true_positives=tp,
        density_counts=density,
    )
