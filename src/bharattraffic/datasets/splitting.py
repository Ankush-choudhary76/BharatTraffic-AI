"""Scene-aware train/val/test dataset splitting to prevent data leakage."""

import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from bharattraffic.utils.file_utils import list_images


def extract_scene_id(image_path: Path) -> str:
    """Extract a scene/sequence identifier from filename or parent directory.

    For example, 'seq01_frame001.jpg' -> 'seq01', or parent folder name if no underscore.
    """
    stem = image_path.stem
    if "_" in stem:
        return stem.rsplit("_", 1)[0]
    return image_path.parent.name


def split_dataset(
    images_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    group_by_scene: bool = True,
) -> Dict[str, List[Path]]:
    """Split images into train, val, and test sets with optional scene grouping."""
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")

    images = list_images(images_dir)
    rng = random.Random(seed)

    if not group_by_scene:
        shuffled = list(images)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        return {
            "train": shuffled[:n_train],
            "val": shuffled[n_train : n_train + n_val],
            "test": shuffled[n_train + n_val :],
        }

    groups: Dict[str, List[Path]] = defaultdict(list)
    for img in images:
        groups[extract_scene_id(img)].append(img)

    scene_keys = sorted(groups.keys())
    rng.shuffle(scene_keys)

    n_scenes = len(scene_keys)
    n_train_scenes = max(1, int(n_scenes * train_ratio)) if n_scenes >= 3 else n_scenes
    n_val_scenes = max(1, int(n_scenes * val_ratio)) if n_scenes >= 3 else 0

    splits: Dict[str, List[Path]] = {"train": [], "val": [], "test": []}
    for idx, key in enumerate(scene_keys):
        if idx < n_train_scenes:
            splits["train"].extend(groups[key])
        elif idx < n_train_scenes + n_val_scenes:
            splits["val"].extend(groups[key])
        else:
            splits["test"].extend(groups[key])

    return splits
