"""Unit tests for annotation review persistence, CVAT export, and quality assessment."""

from pathlib import Path

from bharattraffic.annotation.annotation_review import AnnotationReviewStore
from bharattraffic.annotation.quality_assessment import compute_iou, evaluate_annotation_agreement


def test_compute_iou() -> None:
    assert abs(compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) - 1.0) < 1e-6
    assert compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_annotation_agreement() -> None:
    preds = [(0, (0.0, 0.0, 10.0, 10.0)), (1, (50.0, 50.0, 60.0, 60.0))]
    refs = [(0, (1.0, 1.0, 10.0, 10.0))]
    report = evaluate_annotation_agreement(preds, refs, iou_threshold=0.5)
    assert report.matched_count == 1
    assert report.class_agreement_rate == 1.0
    assert report.extra_object_rate == 0.5
    assert report.missing_object_rate == 0.0


def test_annotation_review_persistence(tmp_path: Path) -> None:
    store_path = tmp_path / "reviews.json"
    store = AnnotationReviewStore(store_path)
    rec = store.add_manual("img1", "img1.jpg", 0, "car", (10.0, 10.0, 50.0, 50.0))
    assert store.correct(rec["annotation_id"], new_class_id=1, new_class_name="bus")

    reloaded = AnnotationReviewStore(store_path)
    assert len(reloaded.records) == 1
    assert reloaded.records[0]["predicted_class"] == "bus"
    assert reloaded.records[0]["review_status"] == "human_corrected"
