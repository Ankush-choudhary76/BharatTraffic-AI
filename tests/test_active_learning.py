"""Unit tests for active learning uncertainty, diversity, and sample selection."""

from pathlib import Path

from PIL import Image

from bharattraffic.active_learning.sample_selection import select_samples
from bharattraffic.active_learning.uncertainty import (
    aggregate_image_uncertainty,
    detection_uncertainty,
    margin_uncertainty,
)


def test_uncertainty_metrics() -> None:
    assert abs(detection_uncertainty(0.8) - 0.2) < 1e-6
    assert abs(aggregate_image_uncertainty([0.9, 0.5], method="mean") - 0.3) < 1e-6
    assert abs(aggregate_image_uncertainty([0.9, 0.5], method="max") - 0.5) < 1e-6
    assert aggregate_image_uncertainty([], method="mean") == 0.0
    assert abs(margin_uncertainty([0.7, 0.2, 0.1]) - 0.5) < 1e-6


def test_sample_selection_strategies(tmp_path: Path) -> None:
    paths = []
    for i, color in enumerate([(10, 10, 10), (200, 10, 10), (10, 200, 10), (10, 10, 200)]):
        p = tmp_path / f"img_{i}.jpg"
        Image.new("RGB", (32, 32), color=color).save(p)
        paths.append(p)

    confs = [[0.95], [0.40], [], [0.75, 0.80]]
    selected = select_samples(paths, confs, budget=2, strategy="hybrid", empty_review_ratio=0.5, seed=42)
    assert len(selected) == 2
    assert any(s.is_empty_prediction for s in selected)
