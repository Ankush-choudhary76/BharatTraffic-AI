"""Active learning sample selection strategies."""

import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import numpy as np

from bharattraffic.active_learning.diversity import (
    compute_diversity_scores,
    compute_simple_image_embedding,
    farthest_first_selection,
)
from bharattraffic.active_learning.uncertainty import aggregate_image_uncertainty


@dataclass
class SampleScore:
    image_path: str
    uncertainty_score: float
    diversity_score: float
    combined_score: float
    num_detections: int
    is_empty_prediction: bool


def select_samples(
    image_paths: Sequence[Path],
    confidences_per_image: Sequence[Sequence[float]],
    budget: int = 10,
    strategy: str = "hybrid",
    aggregation: str = "mean",
    top_k: int = 5,
    alpha: float = 0.7,
    empty_review_ratio: float = 0.2,
    seed: int = 42,
) -> List[SampleScore]:
    """Rank and select informative unlabeled images for human annotation."""
    n = len(image_paths)
    if n == 0 or budget <= 0:
        return []
    budget = min(budget, n)
    strategy = strategy.lower()

    uncertainties = np.array(
        [aggregate_image_uncertainty(confs, method=aggregation, top_k=top_k) for confs in confidences_per_image],
        dtype=np.float32,
    )
    embeddings = np.vstack([compute_simple_image_embedding(p) for p in image_paths])
    diversities = compute_diversity_scores(embeddings)

    if uncertainties.max() > 0:
        norm_unc = uncertainties / uncertainties.max()
    else:
        norm_unc = uncertainties

    if strategy == "random":
        rng = random.Random(seed)
        indices = rng.sample(range(n), budget)
        scores = np.zeros(n, dtype=np.float32)
    elif strategy == "least_confidence":
        scores = norm_unc
        indices = list(np.argsort(-scores)[:budget])
    elif strategy == "diversity":
        scores = diversities
        indices = farthest_first_selection(embeddings, budget=budget, seed=seed)
    elif strategy == "hybrid":
        scores = alpha * norm_unc + (1.0 - alpha) * diversities
        indices = list(np.argsort(-scores)[:budget])
    else:
        raise ValueError(f"Unsupported active learning strategy: {strategy}")

    # Ensure a configurable proportion of empty-prediction images are flagged for review
    empty_indices = [i for i, confs in enumerate(confidences_per_image) if len(confs) == 0]
    n_empty_target = int(round(budget * empty_review_ratio))
    if empty_indices and n_empty_target > 0:
        rng = random.Random(seed)
        chosen_empty = rng.sample(empty_indices, min(n_empty_target, len(empty_indices)))
        merged = list(dict.fromkeys(chosen_empty + indices))[:budget]
        indices = merged

    return [
        SampleScore(
            image_path=str(image_paths[i]),
            uncertainty_score=round(float(uncertainties[i]), 4),
            diversity_score=round(float(diversities[i]), 4),
            combined_score=round(float(scores[i]), 4),
            num_detections=len(confidences_per_image[i]),
            is_empty_prediction=len(confidences_per_image[i]) == 0,
        )
        for i in indices
    ]
