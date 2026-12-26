"""YOLO format bounding box conversion and file I/O utilities."""

from pathlib import Path
from typing import List, Tuple


def xyxy_to_yolo(
    bbox_xyxy: Tuple[float, float, float, float],
    img_width: int,
    img_height: int,
    clip: bool = True,
) -> Tuple[float, float, float, float]:
    """Convert pixel [x1, y1, x2, y2] to normalized YOLO [x_center, y_center, w, h]."""
    if img_width <= 0 or img_height <= 0:
        raise ValueError(f"Invalid image dimensions: {img_width}x{img_height}")

    x1, y1, x2, y2 = bbox_xyxy
    if clip:
        x1 = max(0.0, min(float(img_width), x1))
        x2 = max(0.0, min(float(img_width), x2))
        y1 = max(0.0, min(float(img_height), y1))
        y2 = max(0.0, min(float(img_height), y2))

    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    xc = x1 + w / 2.0
    yc = y1 + h / 2.0

    return (
        xc / img_width,
        yc / img_height,
        w / img_width,
        h / img_height,
    )


def yolo_to_xyxy(
    bbox_yolo: Tuple[float, float, float, float],
    img_width: int,
    img_height: int,
) -> Tuple[float, float, float, float]:
    """Convert normalized YOLO [x_center, y_center, w, h] to pixel [x1, y1, x2, y2]."""
    xc, yc, w, h = bbox_yolo
    x1 = (xc - w / 2.0) * img_width
    y1 = (yc - h / 2.0) * img_height
    x2 = (xc + w / 2.0) * img_width
    y2 = (yc + h / 2.0) * img_height
    return (x1, y1, x2, y2)


def read_yolo_labels(label_path: Path) -> List[Tuple[int, float, float, float, float]]:
    """Read a YOLO .txt label file into a list of (class_id, xc, yc, w, h)."""
    if not label_path.exists():
        return []
    records: List[Tuple[int, float, float, float, float]] = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != 5:
                raise ValueError(f"Invalid YOLO label line in {label_path}: {line!r}")
            cls_id = int(parts[0])
            xc, yc, w, h = map(float, parts[1:])
            records.append((cls_id, xc, yc, w, h))
    return records


def write_yolo_labels(
    label_path: Path,
    records: List[Tuple[int, float, float, float, float]],
) -> None:
    """Write a list of (class_id, xc, yc, w, h) to a YOLO .txt label file."""
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for cls_id, xc, yc, w, h in records]
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
