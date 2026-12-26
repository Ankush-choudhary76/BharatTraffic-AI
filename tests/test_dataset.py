"""Unit tests for dataset conversion, class mapping, validation, and splitting."""

from pathlib import Path

from PIL import Image

from bharattraffic.datasets.class_mapping import ClassMapper
from bharattraffic.datasets.coco_converter import coco_to_yolo, yolo_to_coco
from bharattraffic.datasets.splitting import split_dataset
from bharattraffic.datasets.validation import validate_yolo_dataset
from bharattraffic.datasets.yolo_converter import write_yolo_labels, xyxy_to_yolo, yolo_to_xyxy


def test_xyxy_yolo_roundtrip() -> None:
    xc, yc, w, h = xyxy_to_yolo((100.0, 50.0, 300.0, 250.0), 640, 480)
    x1, y1, x2, y2 = yolo_to_xyxy((xc, yc, w, h), 640, 480)
    assert abs(x1 - 100.0) < 1e-4
    assert abs(y1 - 50.0) < 1e-4
    assert abs(x2 - 300.0) < 1e-4
    assert abs(y2 - 250.0) < 1e-4


def test_class_mapping() -> None:
    idd_mapper = ClassMapper("idd")
    assert idd_mapper.map_label("autorickshaw") == "auto_rickshaw"
    assert idd_mapper.map_label("person") == "pedestrian"

    coco_mapper = ClassMapper("coco")
    assert coco_mapper.map_label("autorickshaw") is None
    assert coco_mapper.map_label("car") == "car"


def test_yolo_coco_roundtrip(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    img_dir.mkdir()
    lbl_dir.mkdir()

    Image.new("RGB", (200, 100), color=(128, 128, 128)).save(img_dir / "seq1_001.jpg")
    write_yolo_labels(lbl_dir / "seq1_001.txt", [(0, 0.5, 0.5, 0.4, 0.4)])

    coco_json = tmp_path / "coco.json"
    coco_data = yolo_to_coco(img_dir, lbl_dir, coco_json)
    assert len(coco_data["images"]) == 1
    assert len(coco_data["annotations"]) == 1

    out_lbl_dir = tmp_path / "labels_back"
    written = coco_to_yolo(coco_json, out_lbl_dir)
    assert written == 1
    assert (out_lbl_dir / "seq1_001.txt").exists()


def test_dataset_validation_detects_invalid_boxes(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    img_dir.mkdir()
    lbl_dir.mkdir()

    Image.new("RGB", (100, 100)).save(img_dir / "img1.jpg")
    write_yolo_labels(lbl_dir / "img1.txt", [(99, 0.5, 0.5, 0.0, 0.2)])

    report = validate_yolo_dataset(img_dir, lbl_dir, num_classes=10)
    assert not report.is_valid
    issue_types = {i.issue_type for i in report.issues}
    assert "invalid_class_id" in issue_types
    assert "zero_area_box" in issue_types


def test_scene_aware_splitting(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for seq in ["s1", "s2", "s3", "s4"]:
        for frame in ["01", "02"]:
            Image.new("RGB", (64, 64)).save(img_dir / f"{seq}_{frame}.jpg")

    splits = split_dataset(img_dir, train_ratio=0.5, val_ratio=0.25, test_ratio=0.25, seed=42)
    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == 8
