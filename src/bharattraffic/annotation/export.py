"""Export reviewed annotations to YOLO or COCO formats."""

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

from bharattraffic.datasets.yolo_converter import write_yolo_labels, xyxy_to_yolo


def export_reviewed_to_yolo(records: List[Dict[str, Any]], output_labels_dir: Path) -> int:
    """Export approved/corrected annotations to YOLO .txt files."""
    by_image: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if rec.get("review_status") == "rejected":
            continue
        by_image[rec["image_path"]].append(rec)

    output_labels_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for img_path_str, anns in by_image.items():
        img_path = Path(img_path_str)
        if img_path.exists():
            with Image.open(img_path) as im:
                w, h = im.size
        else:
            w, h = 640, 480
        yolo_recs = []
        for ann in anns:
            xc, yc, bw, bh = xyxy_to_yolo(tuple(ann["bbox_xyxy"]), w, h, clip=True)
            yolo_recs.append((int(ann["class_id"]), xc, yc, bw, bh))
        write_yolo_labels(output_labels_dir / f"{img_path.stem}.txt", yolo_recs)
        written += 1
    return written
