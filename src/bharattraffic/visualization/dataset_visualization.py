"""Generate exploratory data analysis plots and summary JSON."""

from dataclasses import asdict
from pathlib import Path

from bharattraffic.datasets.statistics import DatasetStatistics, compute_dataset_statistics
from bharattraffic.utils.file_utils import atomic_write_json
from bharattraffic.visualization.plots import (
    plot_box_area_distribution,
    plot_class_distribution,
    plot_traffic_density,
)


def generate_eda_report(images_dir: Path, labels_dir: Path, output_dir: Path) -> DatasetStatistics:
    """Compute dataset statistics and save EDA plots + JSON summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stats = compute_dataset_statistics(images_dir, labels_dir)

    if stats.class_counts:
        plot_class_distribution(stats.class_counts, output_dir / "class_distribution.png")
    if any(stats.density_groups.values()):
        plot_traffic_density(stats.density_groups, output_dir / "traffic_density.png")
    if stats.box_areas:
        plot_box_area_distribution(stats.box_areas, output_dir / "box_area_distribution.png")

    atomic_write_json(output_dir / "dataset_statistics.json", asdict(stats))
    return stats
