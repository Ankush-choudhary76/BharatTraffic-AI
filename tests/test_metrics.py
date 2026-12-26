"""Unit tests for object detection evaluation metrics and error analysis."""

from bharattraffic.evaluation.error_analysis import analyze_errors
from bharattraffic.evaluation.metrics import (
    DetectionPrediction,
    GroundTruthBox,
    evaluate_detections,
)


def test_evaluate_detections_perfect() -> None:
    preds = [
        DetectionPrediction("img1", 0, 0.95, (10, 10, 50, 50)),
        DetectionPrediction("img1", 1, 0.90, (60, 60, 100, 100)),
    ]
    gts = [
        GroundTruthBox("img1", 0, (10, 10, 50, 50)),
        GroundTruthBox("img1", 1, (60, 60, 100, 100)),
    ]
    summary = evaluate_detections(preds, gts, iou_threshold=0.5)
    assert summary.map50 == 1.0
    assert summary.precision == 1.0
    assert summary.recall == 1.0
    assert summary.f1 == 1.0


def test_error_analysis_counts() -> None:
    preds = [
        DetectionPrediction("img1", 0, 0.9, (10, 10, 50, 50)),
        DetectionPrediction("img1", 0, 0.8, (200, 200, 220, 220)),  # FP
    ]
    gts = [
        GroundTruthBox("img1", 0, (10, 10, 50, 50)),
        GroundTruthBox("img1", 1, (60, 60, 100, 100)),  # FN
    ]
    err = analyze_errors(preds, gts, iou_threshold=0.5)
    assert err.true_positives == 1
    assert err.false_positives == 1
    assert err.false_negatives == 1
