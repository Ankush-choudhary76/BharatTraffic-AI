"""Dataset exploratory statistics for Indian traffic scenes."""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

from PIL import Image

from bharattraffic.datasets.class_mapping import ID_TO_CLASS
from bharattraffic.datasets.yolo_converter import read_yolo_labels
from bharattraffic.utils.file_utils import list_images


@dataclass
class DatasetStatistics:
    total_images: int = 0
    total_annotations: int = 0
    class_counts: Dict[str, int] = field(default_factory=dict)
    objects_per_image: List[int] = field(default_factory=list)
    box_widths: List[float] = field(default_factory=list)
    box_heights: List[float] = field(default_factory=list)
    box_areas: List[float] = field(default_factory=list)
    resolutions: List[str] = field(default_factory=list)
    density_groups: Dict[str, int] = field(default_factory=lambda: {"low": 0, "medium": 0, "high": 0})


def compute_dataset_statistics(images_dir: Path, labels_dir: Path) -> DatasetStatistics:
    """Compute class distribution, object sizes, resolutions, and traffic density stats."""
    stats = DatasetStatistics()
    images = list_images(images_dir)
    stats.total_images = len(images)
    class_counter: Counter[str] = Counter()

    for img_path in images:
        with Image.open(img_path) as im:
            w_img, h_img = im.size
        stats.resolutions.append(f"{w_img}x{h_img}")

        label_path = labels_dir / f"{img_path.stem}.txt"
        records = read_yolo_labels(label_path)
        n_obj = len(records)
        stats.objects_per_image.append(n_obj)
        stats.total_annotations += n_obj

        if n_obj <= 3:
            stats.density_groups["low"] += 1
        elif n_obj <= 10:
            stats.density_groups["medium"] += 1
        else:
            stats.density_groups["high"] += 1

        for cls_id, _, _, bw, bh in records:
            cls_name = ID_TO_CLASS.get(cls_id, f"class_{cls_id}")
            class_counter[cls_name] += 1
            stats.box_widths.append(bw)
            stats.box_heights.append(bh)
            stats.box_areas.append(bw * bh)

    stats.class_counts = dict(class_counter.most_common())
    return stats
