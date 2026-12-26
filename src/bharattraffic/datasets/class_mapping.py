"""Configurable class mapping across IDD, COCO, BDD100K, and BharatTraffic taxonomy."""

from typing import Dict, List, Optional

BHARATTRAFFIC_CLASSES: List[str] = [
    "car",
    "bus",
    "truck",
    "motorcycle",
    "bicycle",
    "auto_rickshaw",
    "pedestrian",
    "rider",
    "traffic_sign",
    "traffic_light",
]

CLASS_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(BHARATTRAFFIC_CLASSES)}
ID_TO_CLASS: Dict[int, str] = {idx: name for idx, name in enumerate(BHARATTRAFFIC_CLASSES)}

# Mapping from IDD (Indian Driving Dataset) labels to BharatTraffic canonical classes
IDD_TO_BHARATTRAFFIC: Dict[str, str] = {
    "car": "car",
    "bus": "bus",
    "truck": "truck",
    "motorcycle": "motorcycle",
    "bicycle": "bicycle",
    "autorickshaw": "auto_rickshaw",
    "auto-rickshaw": "auto_rickshaw",
    "auto_rickshaw": "auto_rickshaw",
    "person": "pedestrian",
    "pedestrian": "pedestrian",
    "rider": "rider",
    "traffic sign": "traffic_sign",
    "traffic_sign": "traffic_sign",
    "traffic light": "traffic_light",
    "traffic_light": "traffic_light",
}

# Mapping from standard COCO 80-class names to BharatTraffic canonical classes.
# Note: COCO does NOT have 'auto_rickshaw' or 'rider' as dedicated categories.
COCO_TO_BHARATTRAFFIC: Dict[str, str] = {
    "car": "car",
    "bus": "bus",
    "truck": "truck",
    "motorcycle": "motorcycle",
    "bicycle": "bicycle",
    "person": "pedestrian",
    "stop sign": "traffic_sign",
    "traffic light": "traffic_light",
}

# Mapping from BDD100K labels to BharatTraffic canonical classes.
# Note: BDD100K does NOT have 'auto_rickshaw'.
BDD100K_TO_BHARATTRAFFIC: Dict[str, str] = {
    "car": "car",
    "bus": "bus",
    "truck": "truck",
    "motor": "motorcycle",
    "motorcycle": "motorcycle",
    "bike": "bicycle",
    "bicycle": "bicycle",
    "person": "pedestrian",
    "pedestrian": "pedestrian",
    "rider": "rider",
    "traffic sign": "traffic_sign",
    "traffic light": "traffic_light",
}


class ClassMapper:
    """Harmonizes dataset-specific class names into BharatTraffic canonical IDs."""

    def __init__(self, source_format: str = "idd", custom_mapping: Optional[Dict[str, str]] = None):
        self.source_format = source_format.lower()
        if custom_mapping is not None:
            self.mapping = {k.lower(): v for k, v in custom_mapping.items()}
        elif self.source_format == "idd":
            self.mapping = IDD_TO_BHARATTRAFFIC
        elif self.source_format == "coco":
            self.mapping = COCO_TO_BHARATTRAFFIC
        elif self.source_format == "bdd100k":
            self.mapping = BDD100K_TO_BHARATTRAFFIC
        elif self.source_format == "bharattraffic":
            self.mapping = {c: c for c in BHARATTRAFFIC_CLASSES}
        else:
            raise ValueError(f"Unsupported source format: {source_format}")

    def map_label(self, raw_label: str) -> Optional[str]:
        """Map a raw dataset label to a BharatTraffic canonical class name, or None if unmapped."""
        return self.mapping.get(raw_label.strip().lower())

    def map_to_id(self, raw_label: str) -> Optional[int]:
        """Map a raw dataset label to a BharatTraffic canonical class ID, or None if unmapped."""
        canonical = self.map_label(raw_label)
        if canonical is None:
            return None
        return CLASS_TO_ID.get(canonical)

    def supported_classes(self) -> List[str]:
        """Return the list of canonical classes supported by this source format."""
        return sorted(set(self.mapping.values()))
