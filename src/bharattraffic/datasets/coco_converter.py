"""COCO JSON <-> YOLO format conversion utilities."""

from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

from bharattraffic.datasets.class_mapping import BHARATTRAFFIC_CLASSES
from bharattraffic.datasets.yolo_converter import (
    read_yolo_labels,
    write_yolo_labels,
    xyxy_to_yolo,
    yolo_to_xyxy,
)
from bharattraffic.utils.file_utils import atomic_write_json, list_images, load_json


def yolo_to_coco(
    images_dir: Path,
    labels_dir: Path,
    output_json: Path,
    class_names: List[str] = BHARATTRAFFIC_CLASSES,
) -> Dict[str, Any]:
    """Convert a YOLO-format dataset directory into a COCO JSON file."""
    categories = [{"id": idx, "name": name, "supercategory": "traffic"} for idx, name in enumerate(class_names)]
    images_list: List[Dict[str, Any]] = []
    annotations_list: List[Dict[str, Any]] = []

    ann_id = 1
    for img_id, img_path in enumerate(list_images(images_dir), start=1):
        with Image.open(img_path) as im:
            width, height = im.size
        rel_name = str(img_path.relative_to(images_dir))
        images_list.append(
            {
                "id": img_id,
                "file_name": rel_name,
                "width": width,
                "height": height,
            }
        )

        label_path = labels_dir / f"{img_path.stem}.txt"
        for cls_id, xc, yc, w, h in read_yolo_labels(label_path):
            x1, y1, x2, y2 = yolo_to_xyxy((xc, yc, w, h), width, height)
            box_w = max(0.0, x2 - x1)
            box_h = max(0.0, y2 - y1)
            annotations_list.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cls_id,
                    "bbox": [round(x1, 2), round(y1, 2), round(box_w, 2), round(box_h, 2)],
                    "area": round(box_w * box_h, 2),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    coco_data = {
        "info": {"description": "BharatTraffic AI Dataset", "version": "1.0.0"},
        "licenses": [],
        "categories": categories,
        "images": images_list,
        "annotations": annotations_list,
    }
    atomic_write_json(output_json, coco_data)
    return coco_data


def coco_to_yolo(coco_json: Path, output_labels_dir: Path) -> int:
    """Convert a COCO JSON annotation file into YOLO .txt label files.

    Returns:
        Number of label files written.
    """
    data = load_json(coco_json)
    images_by_id = {img["id"]: img for img in data.get("images", [])}
    anns_by_img: Dict[int, List[Dict[str, Any]]] = {img_id: [] for img_id in images_by_id}

    for ann in data.get("annotations", []):
        img_id = ann["image_id"]
        if img_id in anns_by_img:
            anns_by_img[img_id].append(ann)

    output_labels_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for img_id, img_info in images_by_id.items():
        width = img_info["width"]
        height = img_info["height"]
        stem = Path(img_info["file_name"]).stem
        records = []
        for ann in anns_by_img[img_id]:
            x, y, w, h = ann["bbox"]
            xc, yc, nw, nh = xyxy_to_yolo((x, y, x + w, y + h), width, height, clip=True)
            records.append((int(ann["category_id"]), xc, yc, nw, nh))
        write_yolo_labels(output_labels_dir / f"{stem}.txt", records)
        written += 1
    return written
