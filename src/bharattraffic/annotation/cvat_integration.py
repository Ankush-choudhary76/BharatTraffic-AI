"""File-based CVAT-compatible COCO JSON import and export."""

from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

from bharattraffic.datasets.class_mapping import BHARATTRAFFIC_CLASSES
from bharattraffic.utils.file_utils import atomic_write_json, load_json


def export_to_cvat_coco(
    annotations: List[Dict[str, Any]],
    output_json: Path,
    class_names: List[str] = BHARATTRAFFIC_CLASSES,
) -> Dict[str, Any]:
    """Export auto-annotations to a CVAT-compatible COCO JSON file."""
    categories = [{"id": idx, "name": name, "supercategory": "traffic"} for idx, name in enumerate(class_names)]
    images_map: Dict[str, Dict[str, Any]] = {}
    coco_anns: List[Dict[str, Any]] = []

    next_img_id = 1
    for ann_idx, rec in enumerate(annotations, start=1):
        img_path = Path(rec["image_path"])
        img_key = str(img_path)
        if img_key not in images_map:
            if img_path.exists():
                with Image.open(img_path) as im:
                    w, h = im.size
            else:
                w, h = 640, 480
            images_map[img_key] = {
                "id": next_img_id,
                "file_name": img_path.name,
                "width": w,
                "height": h,
            }
            next_img_id += 1

        img_id = images_map[img_key]["id"]
        x1, y1, x2, y2 = rec["bbox_xyxy"]
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        coco_anns.append(
            {
                "id": ann_idx,
                "image_id": img_id,
                "category_id": int(rec["class_id"]),
                "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2),
                "iscrowd": 0,
                "attributes": {
                    "confidence": rec.get("confidence", 0.0),
                    "review_status": rec.get("review_status", "pending_review"),
                },
            }
        )

    coco = {
        "info": {"description": "BharatTraffic AI CVAT Export"},
        "licenses": [],
        "categories": categories,
        "images": list(images_map.values()),
        "annotations": coco_anns,
    }
    atomic_write_json(output_json, coco)
    return coco


def import_from_cvat_coco(cvat_json: Path) -> List[Dict[str, Any]]:
    """Import human-reviewed annotations from a CVAT COCO JSON export."""
    data = load_json(cvat_json)
    images_by_id = {img["id"]: img for img in data.get("images", [])}
    cats_by_id = {cat["id"]: cat["name"] for cat in data.get("categories", [])}

    imported: List[Dict[str, Any]] = []
    for ann in data.get("annotations", []):
        img_info = images_by_id.get(ann["image_id"], {})
        x, y, w, h = ann["bbox"]
        cls_id = int(ann["category_id"])
        imported.append(
            {
                "annotation_id": str(ann["id"]),
                "image_id": Path(img_info.get("file_name", "unknown")).stem,
                "image_path": img_info.get("file_name", "unknown"),
                "predicted_class": cats_by_id.get(cls_id, f"class_{cls_id}"),
                "class_id": cls_id,
                "bbox_xyxy": [x, y, x + w, y + h],
                "annotation_source": "cvat_reviewed",
                "review_status": "human_approved",
            }
        )
    return imported
