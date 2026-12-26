"""Reproducibility utilities for random seed management."""

import os
import random

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch (if available).

    Args:
        seed: Integer random seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
