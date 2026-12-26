"""YOLO11n fine-tuning pipeline with reproducible experiment metadata."""

import time
from pathlib import Path
from typing import Any, Dict

from bharattraffic.config import TrainingConfig
from bharattraffic.models.device import get_hardware_info, select_device
from bharattraffic.utils.file_utils import atomic_write_json
from bharattraffic.utils.logger import get_logger
from bharattraffic.utils.seed import set_seed

logger = get_logger(__name__)


def train_yolo_model(data_yaml: Path, config: TrainingConfig) -> Dict[str, Any]:
    """Fine-tune a YOLO model on the prepared dataset."""
    from ultralytics import YOLO

    set_seed(config.seed)
    device = select_device(config.device)
    model = YOLO(config.model)

    logger.info(
        "Starting training: model=%s epochs=%d imgsz=%d batch=%d device=%s",
        config.model,
        config.epochs,
        config.imgsz,
        config.batch,
        device,
    )

    t0 = time.perf_counter()
    results = model.train(
        data=str(data_yaml),
        epochs=config.epochs,
        imgsz=config.imgsz,
        batch=config.batch,
        patience=config.patience,
        seed=config.seed,
        optimizer=config.optimizer,
        workers=config.workers,
        lr0=config.lr0,
        lrf=config.lrf,
        device=device,
        project=config.project,
        name=config.name,
        save_period=config.save_period,
        resume=config.resume,
        verbose=True,
    )
    duration_sec = round(time.perf_counter() - t0, 2)

    save_dir = Path(results.save_dir) if hasattr(results, "save_dir") else Path(config.project) / config.name
    metadata = {
        "model": config.model,
        "data_yaml": str(data_yaml),
        "epochs": config.epochs,
        "imgsz": config.imgsz,
        "batch": config.batch,
        "seed": config.seed,
        "device": device,
        "duration_seconds": duration_sec,
        "hardware": get_hardware_info(),
        "best_weights": str(save_dir / "weights" / "best.pt"),
    }
    atomic_write_json(save_dir / "training_metadata.json", metadata)
    return metadata
