# BharatTraffic AI — Indian Traffic Scene Understanding and Intelligent Data Annotation Pipeline

## 1. Problem Statement & Motivation

Conventional object detection models pretrained on Western-centric datasets (e.g., COCO) experience significant domain shift on Indian roads due to heterogeneous vehicle mixes (such as auto-rickshaws), high traffic density, unstructured lane usage, heavy occlusion, and class imbalance. **BharatTraffic AI** addresses this by combining object detection, confidence-tiered automatic annotation, CVAT-compatible human-in-the-loop review, annotation quality assessment, and active learning into a single reproducible pipeline.

## 2. Core Research Questions

1. How well do pretrained object detection models generalize to heterogeneous Indian traffic conditions?
2. Does fine-tuning on Indian traffic datasets improve detection performance?
3. Can confidence-based active learning reduce the annotation effort required to improve model performance?
4. How effective is model-assisted annotation compared with fully manual annotation?
5. Which traffic object categories are most affected by occlusion, object size, and class imbalance?

## 3. System Architecture

```mermaid
flowchart LR
    A[Raw Traffic Images / IDD] --> B[Dataset Validation & Splitting]
    B --> C[YOLO11n Baseline / Fine-Tuning]
    C --> D[Auto-Annotation + Confidence Tiers]
    D --> E[CVAT / Streamlit Human Review]
    E --> F[Quality Assessment & Agreement]
    C --> G[Active Learning: Uncertainty + Diversity]
    G --> E
    E --> B
```

## 4. Installation

```bash
cd BharatTraffic-AI
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## 5. Dataset Preparation

- **Primary Dataset**: Indian Driving Dataset (IDD) — https://idd.insaan.iiit.ac.in/ (requires registration/approval on the official portal; never redistribute restricted datasets).
- **Note on Pretrained COCO**: Standard COCO-pretrained YOLO11n does **not** include `auto_rickshaw` or `rider` classes. These are handled explicitly in `src/bharattraffic/datasets/class_mapping.py`.

## 6. CLI Usage

```bash
bharattraffic validate-dataset --images-dir data/samples/images --labels-dir data/samples/labels
bharattraffic prepare-dataset --images-dir data/samples/images --labels-dir data/samples/labels --output-dir data/processed
bharattraffic dataset-stats --images-dir data/samples/images --labels-dir data/samples/labels
bharattraffic baseline --input-dir data/samples/images --output-dir results/predictions/baseline
bharattraffic auto-annotate --images-dir data/samples/images --output-json data/annotations/auto_annotations.json
bharattraffic select-samples --unlabeled-dir data/samples/images --strategy hybrid --budget 5
bharattraffic generate-report
```

## 7. Streamlit Dashboard

```bash
.venv/bin/streamlit run dashboard/app.py
```

## 8. Testing & Linting

```bash
.venv/bin/pytest -v
.venv/bin/ruff check src tests dashboard
```

## 9. Licensing

- Repository code is licensed under the **MIT License** (`LICENSE`).
- Dataset and pretrained model weights are governed by their respective upstream licenses (IDD, Ultralytics AGPL-3.0 / Enterprise).
