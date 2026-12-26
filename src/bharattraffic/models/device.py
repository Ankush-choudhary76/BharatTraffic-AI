"""Hardware device detection with CUDA -> MPS -> CPU priority."""

import os
from typing import Dict

import torch

from bharattraffic.utils.logger import get_logger

logger = get_logger(__name__)


def select_device(preferred: str = "auto") -> str:
    """Select the best available compute device.

    Priority when preferred == 'auto':
        1. CUDA
        2. Apple Silicon MPS
        3. CPU
    """
    pref = preferred.lower().strip()
    if pref != "auto":
        if pref == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested but unavailable; falling back to CPU.")
            return "cpu"
        if pref == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            logger.warning("MPS requested but unavailable; falling back to CPU.")
            return "cpu"
        return pref

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        return "mps"
    return "cpu"


def get_hardware_info() -> Dict[str, str]:
    """Return a summary of available compute hardware."""
    info = {
        "selected_device": select_device("auto"),
        "torch_version": torch.__version__,
        "cuda_available": str(torch.cuda.is_available()),
        "mps_available": str(hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
    }
    if torch.cuda.is_available():
        info["cuda_device_name"] = torch.cuda.get_device_name(0)
    return info
