"""Indian Driving Dataset (IDD) Pascal VOC XML -> YOLO converter."""

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Tuple

from bharattraffic.datasets.class_mapping import ClassMapper
from bharattraffic.datasets.yolo_converter import write_yolo_labels, xyxy_to_yolo


def parse_idd_xml(
    xml_path: Path,
    mapper: ClassMapper | None = None,
) -> Tuple[int, int, List[Tuple[int, float, float, float, float]]]:
    """Parse an IDD Detection Pascal-VOC-style XML file into YOLO records.

    Returns:
        (width, height, list of (class_id, xc, yc, w, h))
    """
    mapper = mapper or ClassMapper("idd")
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size_node = root.find("size")
    if size_node is None:
        raise ValueError(f"Missing <size> in {xml_path}")
    width = int(size_node.findtext("width", "0"))
    height = int(size_node.findtext("height", "0"))

    records: List[Tuple[int, float, float, float, float]] = []
    for obj in root.findall("object"):
        raw_name = obj.findtext("name", "").strip()
        cls_id = mapper.map_to_id(raw_name)
        if cls_id is None:
            continue
        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue
        xmin = float(bndbox.findtext("xmin", "0"))
        ymin = float(bndbox.findtext("ymin", "0"))
        xmax = float(bndbox.findtext("xmax", "0"))
        ymax = float(bndbox.findtext("ymax", "0"))
        xc, yc, w, h = xyxy_to_yolo((xmin, ymin, xmax, ymax), width, height, clip=True)
        if w > 0 and h > 0:
            records.append((cls_id, xc, yc, w, h))
    return width, height, records


def convert_idd_xml_dir(
    xml_dir: Path,
    output_labels_dir: Path,
) -> int:
    """Convert all IDD XML files in a directory to YOLO .txt files."""
    mapper = ClassMapper("idd")
    output_labels_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for xml_path in sorted(xml_dir.rglob("*.xml")):
        _, _, records = parse_idd_xml(xml_path, mapper=mapper)
        write_yolo_labels(output_labels_dir / f"{xml_path.stem}.txt", records)
        count += 1
    return count
