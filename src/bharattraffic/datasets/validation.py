"""Dataset validation: corrupted images, annotation integrity, and duplicate detection."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

from bharattraffic.datasets.class_mapping import BHARATTRAFFIC_CLASSES
from bharattraffic.datasets.yolo_converter import read_yolo_labels
from bharattraffic.utils.file_utils import compute_file_hash, list_images


@dataclass
class ValidationIssue:
    file_path: str
    issue_type: str
    details: str


@dataclass
class DatasetValidationReport:
    total_images: int = 0
    valid_images: int = 0
    corrupted_images: List[str] = field(default_factory=list)
    missing_annotations: List[str] = field(default_factory=list)
    empty_annotations: List[str] = field(default_factory=list)
    exact_duplicates: List[Tuple[str, str]] = field(default_factory=list)
    near_duplicates: List[Tuple[str, str]] = field(default_factory=list)
    issues: List[ValidationIssue] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return len(self.corrupted_images) == 0 and len(self.issues) == 0


def compute_dhash(image_path: Path, hash_size: int = 8) -> Optional[int]:
    """Compute a 64-bit difference hash (dHash) for near-duplicate detection."""
    try:
        with Image.open(image_path) as im:
            gray = im.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
            pixels = np.asarray(gray, dtype=np.int16)
            diff = pixels[:, 1:] > pixels[:, :-1]
            bits = diff.flatten()
            value = 0
            for b in bits:
                value = (value << 1) | int(b)
            return value
    except Exception:
        return None


def hamming_distance(h1: int, h2: int) -> int:
    """Compute Hamming distance between two integer hashes."""
    return (h1 ^ h2).bit_count()


def validate_yolo_dataset(
    images_dir: Path,
    labels_dir: Path,
    num_classes: int = len(BHARATTRAFFIC_CLASSES),
    check_duplicates: bool = True,
    perceptual_hash_threshold: int = 5,
) -> DatasetValidationReport:
    """Validate images and YOLO-format labels in a dataset directory."""
    report = DatasetValidationReport()
    images = list_images(images_dir)
    report.total_images = len(images)

    seen_hashes: Dict[str, str] = {}
    dhashes: List[Tuple[str, int]] = []

    for img_path in images:
        img_str = str(img_path)
        try:
            with Image.open(img_path) as im:
                im.verify()
        except (UnidentifiedImageError, OSError, SyntaxError) as exc:
            report.corrupted_images.append(img_str)
            report.issues.append(ValidationIssue(img_str, "corrupted_image", str(exc)))
            continue

        report.valid_images += 1

        if check_duplicates:
            fhash = compute_file_hash(img_path)
            if fhash in seen_hashes:
                report.exact_duplicates.append((seen_hashes[fhash], img_str))
            else:
                seen_hashes[fhash] = img_str

            dh = compute_dhash(img_path)
            if dh is not None:
                for prev_path, prev_dh in dhashes:
                    if hamming_distance(dh, prev_dh) <= perceptual_hash_threshold:
                        if prev_path != img_str:
                            report.near_duplicates.append((prev_path, img_str))
                dhashes.append((img_str, dh))

        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            report.missing_annotations.append(img_str)
            continue

        try:
            records = read_yolo_labels(label_path)
        except ValueError as exc:
            report.issues.append(ValidationIssue(str(label_path), "invalid_format", str(exc)))
            continue

        if not records:
            report.empty_annotations.append(str(label_path))
            continue

        seen_boxes = set()
        for idx, (cls_id, xc, yc, w, h) in enumerate(records):
            if cls_id < 0 or cls_id >= num_classes:
                report.issues.append(
                    ValidationIssue(str(label_path), "invalid_class_id", f"line {idx}: class {cls_id}")
                )
            if w <= 0 or h <= 0:
                report.issues.append(
                    ValidationIssue(str(label_path), "zero_area_box", f"line {idx}: w={w}, h={h}")
                )
            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 <= w <= 1.0 and 0.0 <= h <= 1.0):
                report.issues.append(
                    ValidationIssue(
                        str(label_path),
                        "out_of_bounds_box",
                        f"line {idx}: ({xc}, {yc}, {w}, {h})",
                    )
                )
            box_key = (cls_id, round(xc, 5), round(yc, 5), round(w, 5), round(h, 5))
            if box_key in seen_boxes:
                report.issues.append(
                    ValidationIssue(str(label_path), "duplicate_annotation", f"line {idx}: {box_key}")
                )
            seen_boxes.add(box_key)

    return report
