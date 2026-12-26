"""Reproducible experiment tracking in JSON and CSV."""

import csv
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from bharattraffic.models.device import get_hardware_info
from bharattraffic.utils.file_utils import atomic_write_json


def get_git_commit_hash() -> str:
    """Return current short git commit hash if available, else 'unknown'."""
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def save_experiment_record(
    experiment_id: str,
    model_name: str,
    dataset_version: str,
    split: str,
    seed: int,
    metrics: Dict[str, Any],
    output_dir: Path,
) -> Path:
    """Save a reproducible experiment record to JSON and append to experiments.csv."""
    output_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "experiment_id": experiment_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "dataset_version": dataset_version,
        "split": split,
        "seed": seed,
        "git_commit": get_git_commit_hash(),
        "hardware": get_hardware_info(),
        "metrics": metrics,
    }
    json_path = output_dir / f"{experiment_id}.json"
    atomic_write_json(json_path, record)

    csv_path = output_dir / "experiments.csv"
    file_exists = csv_path.exists()
    flat_row = {
        "experiment_id": experiment_id,
        "timestamp_utc": record["timestamp_utc"],
        "model": model_name,
        "dataset_version": dataset_version,
        "split": split,
        "seed": seed,
        "git_commit": record["git_commit"],
        **{k: v for k, v in metrics.items() if isinstance(v, (int, float, str))},
    }
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat_row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(flat_row)

    return json_path
