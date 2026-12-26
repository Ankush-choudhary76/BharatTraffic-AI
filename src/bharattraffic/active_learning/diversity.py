"""Diversity sampling using image embeddings and farthest-first / K-means selection."""

from pathlib import Path
from typing import List

import numpy as np
from PIL import Image
from sklearn.metrics.pairwise import cosine_distances


def compute_simple_image_embedding(image_path: Path, size: int = 32) -> np.ndarray:
    """Compute a fast, deterministic normalized RGB histogram/spatial embedding.

    Used as a lightweight fallback when deep feature extractors are unavailable.
    """
    with Image.open(image_path) as im:
        resized = im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32).flatten()
    norm = np.linalg.norm(arr)
    return arr / norm if norm > 0 else arr


def compute_diversity_scores(embeddings: np.ndarray) -> np.ndarray:
    """Compute per-sample diversity score as mean cosine distance to all other samples."""
    n = len(embeddings)
    if n == 0:
        return np.array([], dtype=np.float32)
    if n == 1:
        return np.array([1.0], dtype=np.float32)
    dist_matrix = cosine_distances(embeddings)
    scores = dist_matrix.sum(axis=1) / (n - 1)
    max_s = scores.max()
    return scores / max_s if max_s > 0 else scores


def farthest_first_selection(embeddings: np.ndarray, budget: int, seed: int = 42) -> List[int]:
    """Select diverse sample indices using greedy farthest-first traversal."""
    n = len(embeddings)
    if n == 0 or budget <= 0:
        return []
    budget = min(budget, n)
    rng = np.random.default_rng(seed)
    selected = [int(rng.integers(0, n))]
    dist_matrix = cosine_distances(embeddings)

    min_dists = dist_matrix[selected[0]].copy()
    while len(selected) < budget:
        for idx in selected:
            min_dists[idx] = -1.0
        next_idx = int(np.argmax(min_dists))
        selected.append(next_idx)
        min_dists = np.minimum(min_dists, dist_matrix[next_idx])
    return selected
