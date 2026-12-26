"""Dataset preparation and Ultralytics YOLO data.yaml generation."""

import shutil
from pathlib import Path
from typing import Dict, List

import yaml

from bharattraffic.datasets.class_mapping import BHARATTRAFFIC_CLASSES
from bharattraffic.datasets.splitting import split_dataset
from bharattraffic.utils.file_utils import atomic_write_json


def prepare_yolo_dataset(
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    class_names: List[str] = BHARATTRAFFIC_CLASSES,
) -> Path:
    """Prepare a YOLO-formatted train/val/test directory structure and data.yaml.

    Original dataset files are preserved (copied, never moved/overwritten).
    """
    splits = split_dataset(
        images_dir=images_dir,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        group_by_scene=True,
    )

    manifest: Dict[str, List[str]] = {}
    for split_name, img_paths in splits.items():
        split_img_dir = output_dir / split_name / "images"
        split_lbl_dir = output_dir / split_name / "labels"
        split_img_dir.mkdir(parents=True, exist_ok=True)
        split_lbl_dir.mkdir(parents=True, exist_ok=True)

        manifest[split_name] = []
        for img_path in img_paths:
            shutil.copy2(img_path, split_img_dir / img_path.name)
            lbl_path = labels_dir / f"{img_path.stem}.txt"
            if lbl_path.exists():
                shutil.copy2(lbl_path, split_lbl_dir / lbl_path.name)
            manifest[split_name].append(img_path.name)

    data_yaml_path = output_dir / "data.yaml"
    data_yaml = {
        "path": str(output_dir.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(class_names),
        "names": class_names,
    }
    with open(data_yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    atomic_write_json(output_dir / "manifest.json", {"seed": seed, "splits": manifest})
    return data_yaml_path
