"""Unified dataset loader for images and YOLO annotations."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

from bharattraffic.datasets.yolo_converter import read_yolo_labels
from bharattraffic.utils.file_utils import list_images


@dataclass
class DatasetSample:
    image_path: Path
    label_path: Path
    annotations: List[Tuple[int, float, float, float, float]]


def load_yolo_dataset(images_dir: Path, labels_dir: Path) -> List[DatasetSample]:
    """Load all images and their corresponding YOLO annotations."""
    samples: List[DatasetSample] = []
    for img_path in list_images(images_dir):
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        anns = read_yolo_labels(lbl_path)
        samples.append(DatasetSample(image_path=img_path, label_path=lbl_path, annotations=anns))
    return samples
