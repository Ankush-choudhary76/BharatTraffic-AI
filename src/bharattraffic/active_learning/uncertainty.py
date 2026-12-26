"""Confidence-based uncertainty estimation for object detection."""

from typing import Sequence

import numpy as np


def detection_uncertainty(confidence: float) -> float:
    """Compute least-confidence uncertainty: 1 - c."""
    return float(max(0.0, min(1.0, 1.0 - confidence)))


def aggregate_image_uncertainty(
    confidences: Sequence[float],
    method: str = "mean",
    top_k: int = 5,
) -> float:
    """Aggregate object-level confidence scores into an image-level uncertainty score.

    Note: Images with zero detections return 0.0 here and are handled separately
    via empty_prediction_review_ratio so they are not assumed confidently empty.
    """
    if not confidences:
        return 0.0

    uncertainties = [detection_uncertainty(c) for c in confidences]
    method = method.lower()
    if method == "mean":
        return float(np.mean(uncertainties))
    if method == "max":
        return float(np.max(uncertainties))
    if method == "top_k":
        sorted_u = sorted(uncertainties, reverse=True)
        return float(np.mean(sorted_u[: max(1, top_k)]))
    raise ValueError(f"Unsupported aggregation method: {method}")


def margin_uncertainty(class_probs: Sequence[float]) -> float:
    """Compute margin uncertainty 1 - (p1 - p2) when full class probabilities exist."""
    if len(class_probs) < 2:
        raise ValueError("Margin sampling requires at least 2 class probabilities.")
    sorted_p = sorted(class_probs, reverse=True)
    return float(max(0.0, min(1.0, 1.0 - (sorted_p[0] - sorted_p[1]))))
