"""Centralized Pydantic configuration management for BharatTraffic AI."""

from pathlib import Path
from typing import Dict, List

import yaml
from pydantic import BaseModel, Field


class DatasetConfig(BaseModel):
    dataset_name: str = "idd_indian_traffic"
    version: str = "1.0.0"
    format: str = "yolo"
    paths: Dict[str, str] = Field(
        default_factory=lambda: {
            "raw_dir": "data/raw",
            "processed_dir": "data/processed",
            "unlabeled_dir": "data/unlabeled",
            "annotations_dir": "data/annotations",
            "samples_dir": "data/samples",
        }
    )
    splits: Dict[str, object] = Field(
        default_factory=lambda: {
            "train_ratio": 0.70,
            "val_ratio": 0.15,
            "test_ratio": 0.15,
            "seed": 42,
            "group_by_scene": True,
        }
    )
    validation: Dict[str, object] = Field(
        default_factory=lambda: {
            "clip_boxes": True,
            "reject_zero_area": True,
            "min_box_area": 4.0,
            "check_corrupted_images": True,
            "check_duplicates": True,
            "perceptual_hash_threshold": 5,
        }
    )
    classes: List[str] = Field(
        default_factory=lambda: [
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
    )


class TrainingConfig(BaseModel):
    model: str = "yolo11n.pt"
    epochs: int = 30
    imgsz: int = 640
    batch: int = 8
    patience: int = 10
    seed: int = 42
    optimizer: str = "auto"
    workers: int = 2
    lr0: float = 0.01
    lrf: float = 0.01
    device: str = "auto"
    project: str = "results/experiments"
    name: str = "yolo11n_idd_finetune"
    save_period: int = 5
    resume: bool = False


class InferenceConfig(BaseModel):
    model_path: str = "yolo11n.pt"
    device: str = "auto"
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    imgsz: int = 640
    batch_size: int = 4
    save_annotated: bool = True
    export_json: bool = True
    export_yolo: bool = True
    privacy_blur: bool = False
    track_video: bool = False
    tracker: str = "bytetrack.yaml"


class ActiveLearningConfig(BaseModel):
    strategy: str = "hybrid"
    aggregation: str = "mean"
    top_k: int = 5
    alpha: float = 0.7
    budget: int = 10
    seed: int = 42
    empty_prediction_review_ratio: float = 0.2
    diversity_method: str = "kmeans"
    embedding_model: str = "resnet18"


class AnnotationConfig(BaseModel):
    model_path: str = "yolo11n.pt"
    inference_conf_threshold: float = 0.15
    iou_threshold: float = 0.45
    confidence_tiers: Dict[str, float] = Field(
        default_factory=lambda: {"high": 0.80, "medium": 0.50, "low": 0.0}
    )
    quality_assessment: Dict[str, object] = Field(
        default_factory=lambda: {
            "iou_match_threshold": 0.50,
            "duplicate_iou_threshold": 0.90,
            "class_aware_matching": True,
        }
    )


def load_yaml_config(path: Path, model_cls: type[BaseModel]) -> BaseModel:
    """Load a YAML file into a Pydantic configuration model."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return model_cls(**raw)
