"""Active learning loop orchestration and round history tracking."""

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from bharattraffic.active_learning.sample_selection import SampleScore, select_samples
from bharattraffic.models.detector import TrafficDetector
from bharattraffic.utils.file_utils import atomic_write_json, list_images


def run_active_learning_selection_round(
    detector: TrafficDetector,
    unlabeled_dir: Path,
    output_json: Path,
    budget: int = 10,
    strategy: str = "hybrid",
    alpha: float = 0.7,
    seed: int = 42,
) -> List[SampleScore]:
    """Run inference on unlabeled pool and select top-budget samples."""
    image_paths = list_images(unlabeled_dir)
    if not image_paths:
        atomic_write_json(output_json, {"strategy": strategy, "selected": []})
        return []

    preds = detector.predict_batch(image_paths)
    confs = [[d.confidence for d in p.detections] for p in preds]

    selected = select_samples(
        image_paths=image_paths,
        confidences_per_image=confs,
        budget=budget,
        strategy=strategy,
        alpha=alpha,
        seed=seed,
    )
    payload: Dict[str, Any] = {
        "strategy": strategy,
        "pool_size": len(image_paths),
        "budget": budget,
        "selected": [asdict(s) for s in selected],
    }
    atomic_write_json(output_json, payload)
    return selected
