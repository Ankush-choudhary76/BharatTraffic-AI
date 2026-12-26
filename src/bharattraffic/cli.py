"""Command-line interface for BharatTraffic AI."""

from pathlib import Path

import typer

from bharattraffic.active_learning.learning_loop import run_active_learning_selection_round
from bharattraffic.annotation.auto_annotation import generate_auto_annotations
from bharattraffic.config import TrainingConfig
from bharattraffic.datasets.preprocessing import prepare_yolo_dataset
from bharattraffic.datasets.validation import validate_yolo_dataset
from bharattraffic.evaluation.report_generator import generate_markdown_report
from bharattraffic.models.detector import TrafficDetector
from bharattraffic.models.inference import run_inference_directory
from bharattraffic.models.train import train_yolo_model
from bharattraffic.visualization.dataset_visualization import generate_eda_report

app = typer.Typer(
    name="bharattraffic",
    help="BharatTraffic AI: Indian Traffic Scene Understanding & Intelligent Data Annotation CLI",
    no_args_is_help=True,
)


@app.command("validate-dataset")
def validate_dataset_cmd(
    images_dir: Path = typer.Option(Path("data/samples/images"), help="Directory of images"),
    labels_dir: Path = typer.Option(Path("data/samples/labels"), help="Directory of YOLO labels"),
) -> None:
    """Validate dataset images, annotations, and duplicate hashes."""
    report = validate_yolo_dataset(images_dir, labels_dir)
    typer.echo(
        f"Total: {report.total_images} | Valid: {report.valid_images} | "
        f"Corrupted: {len(report.corrupted_images)} | Missing labels: {len(report.missing_annotations)} | "
        f"Issues: {len(report.issues)} | Exact dups: {len(report.exact_duplicates)}"
    )
    if not report.is_valid:
        raise typer.Exit(code=1)


@app.command("prepare-dataset")
def prepare_dataset_cmd(
    images_dir: Path = typer.Option(Path("data/samples/images"), help="Source images directory"),
    labels_dir: Path = typer.Option(Path("data/samples/labels"), help="Source YOLO labels directory"),
    output_dir: Path = typer.Option(Path("data/processed"), help="Output directory"),
    seed: int = typer.Option(42, help="Random seed"),
) -> None:
    """Split dataset into train/val/test and generate data.yaml."""
    data_yaml = prepare_yolo_dataset(images_dir, labels_dir, output_dir, seed=seed)
    typer.echo(f"Prepared dataset at {data_yaml}")


@app.command("dataset-stats")
def dataset_stats_cmd(
    images_dir: Path = typer.Option(Path("data/samples/images"), help="Images directory"),
    labels_dir: Path = typer.Option(Path("data/samples/labels"), help="Labels directory"),
    output_dir: Path = typer.Option(Path("results/plots"), help="Output directory for EDA plots"),
) -> None:
    """Generate dataset statistics and exploratory plots."""
    stats = generate_eda_report(images_dir, labels_dir, output_dir)
    typer.echo(f"Images: {stats.total_images} | Annotations: {stats.total_annotations} | Classes: {stats.class_counts}")


@app.command("baseline")
def baseline_cmd(
    input_dir: Path = typer.Option(Path("data/samples/images"), help="Input images directory"),
    output_dir: Path = typer.Option(Path("results/predictions/baseline"), help="Output directory"),
    model_path: str = typer.Option("yolo11n.pt", help="YOLO weights path"),
    device: str = typer.Option("auto", help="Device: auto | cuda | mps | cpu"),
    conf: float = typer.Option(0.25, help="Confidence threshold"),
) -> None:
    """Run pretrained YOLO11n baseline inference."""
    detector = TrafficDetector(model_path=model_path, device=device, conf_threshold=conf)
    preds = run_inference_directory(detector, input_dir, output_dir)
    typer.echo(f"Processed {len(preds)} images -> {output_dir}")


@app.command("predict")
def predict_cmd(
    input_dir: Path = typer.Option(..., help="Input images directory"),
    output_dir: Path = typer.Option(Path("results/predictions"), help="Output directory"),
    model_path: str = typer.Option("yolo11n.pt", help="Model weights"),
    device: str = typer.Option("auto", help="Device: auto | cuda | mps | cpu"),
    conf: float = typer.Option(0.25, help="Confidence threshold"),
    privacy_blur: bool = typer.Option(False, help="Blur pedestrian/rider upper regions"),
) -> None:
    """Run object detection inference on a directory of images."""
    detector = TrafficDetector(model_path=model_path, device=device, conf_threshold=conf)
    preds = run_inference_directory(detector, input_dir, output_dir, privacy_blur=privacy_blur)
    typer.echo(f"Saved {len(preds)} predictions to {output_dir}")


@app.command("train")
def train_cmd(
    data_yaml: Path = typer.Option(Path("data/processed/data.yaml"), help="Path to data.yaml"),
    model: str = typer.Option("yolo11n.pt", help="Base model weights"),
    epochs: int = typer.Option(30, help="Number of epochs"),
    imgsz: int = typer.Option(640, help="Image size"),
    batch: int = typer.Option(8, help="Batch size"),
    device: str = typer.Option("auto", help="Device: auto | cuda | mps | cpu"),
    seed: int = typer.Option(42, help="Random seed"),
) -> None:
    """Fine-tune YOLO11n on prepared Indian traffic dataset."""
    cfg = TrainingConfig(model=model, epochs=epochs, imgsz=imgsz, batch=batch, device=device, seed=seed)
    meta = train_yolo_model(data_yaml, cfg)
    typer.echo(f"Training complete. Best weights: {meta['best_weights']}")


@app.command("auto-annotate")
def auto_annotate_cmd(
    images_dir: Path = typer.Option(Path("data/unlabeled"), help="Unlabeled images directory"),
    output_json: Path = typer.Option(Path("data/annotations/auto_annotations.json"), help="Output JSON"),
    model_path: str = typer.Option("yolo11n.pt", help="Model weights"),
    device: str = typer.Option("auto", help="Device"),
    conf: float = typer.Option(0.15, help="Low confidence threshold to retain uncertain boxes"),
) -> None:
    """Generate model-assisted annotations with confidence tiers and provenance."""
    detector = TrafficDetector(model_path=model_path, device=device, conf_threshold=conf)
    records = generate_auto_annotations(detector, images_dir, output_json)
    typer.echo(f"Generated {len(records)} auto-annotations -> {output_json}")


@app.command("validate-annotations")
def validate_annotations_cmd(
    images_dir: Path = typer.Option(Path("data/samples/images"), help="Images directory"),
    labels_dir: Path = typer.Option(Path("data/samples/labels"), help="Labels directory"),
) -> None:
    """Validate annotation structure and bounding box integrity."""
    report = validate_yolo_dataset(images_dir, labels_dir)
    typer.echo(f"Validation issues found: {len(report.issues)}")
    for issue in report.issues[:20]:
        typer.echo(f"  - [{issue.issue_type}] {issue.file_path}: {issue.details}")


@app.command("select-samples")
def select_samples_cmd(
    unlabeled_dir: Path = typer.Option(Path("data/unlabeled"), help="Unlabeled images directory"),
    output_json: Path = typer.Option(Path("results/experiments/al_selection.json"), help="Output JSON"),
    strategy: str = typer.Option("hybrid", help="random | least_confidence | diversity | hybrid"),
    budget: int = typer.Option(10, help="Number of images to select"),
    model_path: str = typer.Option("yolo11n.pt", help="Model weights"),
    device: str = typer.Option("auto", help="Device"),
) -> None:
    """Select informative unlabeled images using active learning."""
    detector = TrafficDetector(model_path=model_path, device=device, conf_threshold=0.15)
    selected = run_active_learning_selection_round(
        detector=detector,
        unlabeled_dir=unlabeled_dir,
        output_json=output_json,
        budget=budget,
        strategy=strategy,
    )
    typer.echo(f"Selected {len(selected)} samples using '{strategy}' -> {output_json}")


@app.command("generate-report")
def generate_report_cmd(
    experiments_dir: Path = typer.Option(Path("results/experiments"), help="Experiments JSON directory"),
    output_md: Path = typer.Option(Path("results/metrics/experiment_comparison.md"), help="Output Markdown"),
) -> None:
    """Generate experiment comparison report from stored JSON results."""
    generate_markdown_report(experiments_dir, output_md)
    typer.echo(f"Generated report -> {output_md}")


if __name__ == "__main__":
    app()
