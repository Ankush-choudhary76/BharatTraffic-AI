"""Generate markdown experiment comparison reports from actual result files."""

from pathlib import Path
from typing import List

from bharattraffic.utils.file_utils import atomic_write_text, load_json


def generate_markdown_report(experiments_dir: Path, output_md: Path) -> str:
    """Read all experiment JSONs in experiments_dir and build a comparison table."""
    json_files = sorted(p for p in experiments_dir.glob("*.json") if p.name != "manifest.json")
    lines: List[str] = [
        "# BharatTraffic AI — Experiment Results Report",
        "",
        "| Experiment ID | Model | Split | Seed | mAP@50 | Precision | Recall | F1 |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]

    if not json_files:
        lines.append("| *No experiments executed yet* | - | - | - | - | - | - | - |")
    else:
        for jf in json_files:
            data = load_json(jf)
            m = data.get("metrics", {})
            lines.append(
                f"| {data.get('experiment_id', jf.stem)} | {data.get('model', '-')} | "
                f"{data.get('split', '-')} | {data.get('seed', '-')} | "
                f"{m.get('map50', 'N/A')} | {m.get('precision', 'N/A')} | "
                f"{m.get('recall', 'N/A')} | {m.get('f1', 'N/A')} |"
            )

    content = "\n".join(lines) + "\n"
    atomic_write_text(output_md, content)
    return content
