"""Annotation quality assessment: IoU, one-to-one matching, and agreement metrics."""

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection over Union (IoU) between two [x1, y1, x2, y2] boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


@dataclass
class AnnotationAgreementReport:
    total_predicted: int
    total_reference: int
    matched_count: int
    class_agreement_count: int
    missing_object_rate: float
    extra_object_rate: float
    class_agreement_rate: float
    mean_matched_iou: float


def evaluate_annotation_agreement(
    predicted_boxes: List[Tuple[int, Tuple[float, float, float, float]]],
    reference_boxes: List[Tuple[int, Tuple[float, float, float, float]]],
    iou_threshold: float = 0.50,
    class_aware: bool = True,
) -> AnnotationAgreementReport:
    """Perform one-to-one Hungarian matching between predicted and reference annotations."""
    n_pred = len(predicted_boxes)
    n_ref = len(reference_boxes)

    if n_pred == 0 or n_ref == 0:
        return AnnotationAgreementReport(
            total_predicted=n_pred,
            total_reference=n_ref,
            matched_count=0,
            class_agreement_count=0,
            missing_object_rate=1.0 if n_ref > 0 else 0.0,
            extra_object_rate=1.0 if n_pred > 0 else 0.0,
            class_agreement_rate=0.0,
            mean_matched_iou=0.0,
        )

    iou_matrix = np.zeros((n_pred, n_ref), dtype=np.float64)
    for i, (p_cls, p_box) in enumerate(predicted_boxes):
        for j, (r_cls, r_box) in enumerate(reference_boxes):
            if class_aware and p_cls != r_cls:
                iou_matrix[i, j] = 0.0
            else:
                iou_matrix[i, j] = compute_iou(p_box, r_box)

    row_ind, col_ind = linear_sum_assignment(-iou_matrix)
    matched_ious: List[float] = []
    class_agree = 0
    for i, j in zip(row_ind, col_ind):
        iou = float(iou_matrix[i, j])
        if iou >= iou_threshold:
            matched_ious.append(iou)
            if predicted_boxes[i][0] == reference_boxes[j][0]:
                class_agree += 1

    matched_count = len(matched_ious)
    return AnnotationAgreementReport(
        total_predicted=n_pred,
        total_reference=n_ref,
        matched_count=matched_count,
        class_agreement_count=class_agree,
        missing_object_rate=round((n_ref - matched_count) / n_ref, 4),
        extra_object_rate=round((n_pred - matched_count) / n_pred, 4),
        class_agreement_rate=round(class_agree / matched_count, 4) if matched_count > 0 else 0.0,
        mean_matched_iou=round(float(np.mean(matched_ious)), 4) if matched_ious else 0.0,
    )
