"""Matplotlib plotting utilities for EDA and active learning."""

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_class_distribution(class_counts: Dict[str, int], output_path: Path) -> Path:
    """Save a bar chart of class frequencies."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    classes = list(class_counts.keys())
    counts = list(class_counts.values())
    ax.barh(classes, counts, color="#1f77b4")
    ax.set_xlabel("Annotation Count")
    ax.set_title("Class Distribution")
    ax.invert_yaxis()
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_traffic_density(density_groups: Dict[str, int], output_path: Path) -> Path:
    """Save a bar chart of traffic density groups."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(list(density_groups.keys()), list(density_groups.values()), color=["#2ca02c", "#ff7f0e", "#d62728"])
    ax.set_ylabel("Number of Images")
    ax.set_title("Traffic Density Distribution")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_box_area_distribution(areas: List[float], output_path: Path) -> Path:
    """Save a histogram of normalized bounding box areas."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(areas, bins=30, color="#9467bd", edgecolor="white")
    ax.set_xlabel("Normalized Bounding Box Area")
    ax.set_ylabel("Frequency")
    ax.set_title("Object Area Distribution")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
