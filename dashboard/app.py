"""BharatTraffic AI — Research & Annotation Streamlit Dashboard."""

import tempfile
from pathlib import Path

import cv2
import pandas as pd
import plotly.express as px
import streamlit as st

from bharattraffic.active_learning.learning_loop import run_active_learning_selection_round
from bharattraffic.annotation.annotation_review import AnnotationReviewStore
from bharattraffic.annotation.auto_annotation import generate_auto_annotations
from bharattraffic.annotation.cvat_integration import export_to_cvat_coco
from bharattraffic.datasets.class_mapping import BHARATTRAFFIC_CLASSES
from bharattraffic.datasets.statistics import compute_dataset_statistics
from bharattraffic.datasets.validation import validate_yolo_dataset
from bharattraffic.models.detector import TrafficDetector
from bharattraffic.models.device import get_hardware_info
from bharattraffic.utils.file_utils import list_images, load_json
from bharattraffic.visualization.bounding_boxes import draw_detections

st.set_page_config(page_title="BharatTraffic AI", layout="wide")


@st.cache_resource
def load_detector(model_path: str, device: str) -> TrafficDetector:
    return TrafficDetector(model_path=model_path, device=device)


PAGES = [
    "1. Overview",
    "2. Dataset Explorer",
    "3. Object Detection",
    "4. Automatic Annotation",
    "5. Human Annotation Review",
    "6. Active Learning",
    "7. Annotation Quality",
    "8. Research Experiments",
]

st.sidebar.title("BharatTraffic AI")
st.sidebar.caption("Indian Traffic Scene Understanding & Intelligent Annotation")
page = st.sidebar.radio("Navigation", PAGES)

samples_img_dir = Path("data/samples/images")
samples_lbl_dir = Path("data/samples/labels")
review_store_path = Path("data/annotations/auto_annotations.json")

if page == "1. Overview":
    st.title("BharatTraffic AI — System Overview")
    st.markdown(
        "End-to-end computer vision pipeline for heterogeneous Indian traffic detection, "
        "confidence-tiered automatic annotation, human-in-the-loop review, and active learning."
    )
    hw = get_hardware_info()
    col1, col2, col3 = st.columns(3)
    col1.metric("Selected Device", hw.get("selected_device", "cpu").upper())
    col2.metric("Supported Classes", len(BHARATTRAFFIC_CLASSES))
    if samples_img_dir.exists():
        stats = compute_dataset_statistics(samples_img_dir, samples_lbl_dir)
        col3.metric("Sample Images", stats.total_images)
        st.subheader("Supported Canonical Classes")
        st.write(", ".join(BHARATTRAFFIC_CLASSES))
    else:
        col3.metric("Sample Images", 0)
        st.info("No sample dataset found at `data/samples/images`.")

elif page == "2. Dataset Explorer":
    st.title("Dataset Explorer")
    if not samples_img_dir.exists() or not list_images(samples_img_dir):
        st.warning("No images found in `data/samples/images`.")
    else:
        stats = compute_dataset_statistics(samples_img_dir, samples_lbl_dir)
        c1, c2 = st.columns(2)
        c1.metric("Total Images", stats.total_images)
        c2.metric("Total Annotations", stats.total_annotations)
        if stats.class_counts:
            df_cls = pd.DataFrame(
                {"Class": list(stats.class_counts.keys()), "Count": list(stats.class_counts.values())}
            )
            st.plotly_chart(px.bar(df_cls, x="Class", y="Count", title="Class Distribution"), use_container_width=True)
        imgs = list_images(samples_img_dir)
        selected_img = st.selectbox("Inspect Image", [p.name for p in imgs])
        img_path = samples_img_dir / selected_img
        st.image(str(img_path), caption=selected_img, use_container_width=True)

elif page == "3. Object Detection":
    st.title("Object Detection Inference")
    model_path = st.text_input("Model Weights", value="yolo11n.pt")
    conf = st.slider("Confidence Threshold", 0.05, 0.95, 0.25, 0.05)
    iou = st.slider("IoU Threshold", 0.10, 0.90, 0.45, 0.05)
    uploaded = st.file_uploader("Upload Traffic Image", type=["jpg", "jpeg", "png"])
    if uploaded is not None and st.button("Run Detection"):
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(uploaded.read())
            tmp_path = Path(tmp.name)
        detector = load_detector(model_path, "auto")
        pred = detector.predict_image(tmp_path, conf_threshold=conf, iou_threshold=iou)
        img_bgr = cv2.imread(str(tmp_path))
        annotated = draw_detections(img_bgr, pred.detections)
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption=f"Latency: {pred.latency_ms} ms")
        st.dataframe([vars(d) for d in pred.detections])

elif page == "4. Automatic Annotation":
    st.title("Automatic Annotation Pipeline")
    img_dir = Path(st.text_input("Unlabeled Images Directory", value="data/samples/images"))
    out_json = Path(st.text_input("Output Annotations JSON", value="data/annotations/auto_annotations.json"))
    conf_thresh = st.slider("Low-Confidence Retention Threshold", 0.05, 0.50, 0.15, 0.05)
    if st.button("Generate Auto-Annotations"):
        if not img_dir.exists():
            st.error(f"Directory not found: {img_dir}")
        else:
            detector = load_detector("yolo11n.pt", "auto")
            detector.conf_threshold = conf_thresh
            recs = generate_auto_annotations(detector, img_dir, out_json)
            st.success(f"Generated {len(recs)} annotations saved to {out_json}")
            if recs:
                st.dataframe([vars(r) for r in recs[:50]])
                cvat_path = out_json.parent / "cvat_export.json"
                export_to_cvat_coco([vars(r) for r in recs], cvat_path)
                st.info(f"Exported CVAT-compatible COCO JSON to {cvat_path}")

elif page == "5. Human Annotation Review":
    st.title("Human-in-the-Loop Annotation Review")
    if not review_store_path.exists():
        st.info("Run Automatic Annotation first to populate `data/annotations/auto_annotations.json`.")
    else:
        store = AnnotationReviewStore(review_store_path)
        st.write(f"Loaded {len(store.records)} annotation records.")
        if store.records:
            idx = st.number_input("Record Index", min_value=0, max_value=len(store.records) - 1, value=0)
            rec = store.records[int(idx)]
            st.json(rec)
            c1, c2 = st.columns(2)
            if c1.button("Approve"):
                store.approve(rec["annotation_id"])
                st.success("Approved and persisted.")
            if c2.button("Reject"):
                store.reject(rec["annotation_id"])
                st.warning("Rejected and persisted.")

elif page == "6. Active Learning":
    st.title("Active Learning Sample Selection")
    pool_dir = Path(st.text_input("Unlabeled Pool Directory", value="data/samples/images"))
    strategy = st.selectbox("Sampling Strategy", ["hybrid", "least_confidence", "diversity", "random"])
    budget = st.number_input("Selection Budget", min_value=1, max_value=100, value=3)
    if st.button("Select Informative Samples"):
        if not pool_dir.exists():
            st.error(f"Directory not found: {pool_dir}")
        else:
            detector = load_detector("yolo11n.pt", "auto")
            selected = run_active_learning_selection_round(
                detector=detector,
                unlabeled_dir=pool_dir,
                output_json=Path("results/experiments/al_selection.json"),
                budget=int(budget),
                strategy=strategy,
            )
            st.dataframe([vars(s) for s in selected])

elif page == "7. Annotation Quality":
    st.title("Annotation Quality & Structural Validation")
    if st.button("Run Structural Validation"):
        report = validate_yolo_dataset(samples_img_dir, samples_lbl_dir)
        c1, c2, c3 = st.columns(3)
        c1.metric("Valid Images", report.valid_images)
        c2.metric("Missing Labels", len(report.missing_annotations))
        c3.metric("Validation Issues", len(report.issues))
        if report.issues:
            st.dataframe([vars(i) for i in report.issues])
        else:
            st.success("No structural validation issues detected.")

elif page == "8. Research Experiments":
    st.title("Research Experiments")
    exp_dir = Path("results/experiments")
    json_files = sorted(p for p in exp_dir.glob("*.json") if p.name != "al_selection.json") if exp_dir.exists() else []
    if not json_files:
        st.info("Not evaluated — no experiment result JSONs found in `results/experiments/`.")
    else:
        rows = []
        for jf in json_files:
            data = load_json(jf)
            m = data.get("metrics", {})
            rows.append(
                {
                    "Experiment ID": data.get("experiment_id", jf.stem),
                    "Model": data.get("model", "-"),
                    "Split": data.get("split", "-"),
                    "mAP@50": m.get("map50", "Not evaluated"),
                    "Precision": m.get("precision", "Not evaluated"),
                    "Recall": m.get("recall", "Not evaluated"),
                    "F1": m.get("f1", "Not evaluated"),
                }
            )
        st.dataframe(pd.DataFrame(rows))
