# BharatTraffic AI — Research Report

## Abstract
This report documents the architecture, methodology, and experimental protocol of **BharatTraffic AI**, an end-to-end computer vision and data-centric AI pipeline for heterogeneous Indian traffic scene understanding.

## 1. Introduction & Problem Formulation
Indian road scenes exhibit high object density, unstructured lane behavior, and region-specific vehicle classes such as auto-rickshaws. Standard COCO-pretrained detectors suffer from taxonomy mismatch and domain shift.

## 2. Dataset Description
- **Indian Driving Dataset (IDD)**: Captures unstructured Indian traffic scenes with classes including `car`, `bus`, `truck`, `motorcycle`, `bicycle`, `autorickshaw`, `person`, `rider`, `traffic sign`, and `traffic light`.
- **BDD100K (Optional Cross-Domain)**: Used only for compatible overlapping classes.

## 3. Methodology
- **Detector**: Ultralytics YOLO11n with automatic hardware selection (`CUDA -> MPS -> CPU`).
- **Automatic Annotation**: Low-threshold inference (`conf=0.15`) retaining uncertain predictions, categorized into High (`>=0.80`), Medium (`0.50-0.80`), and Low (`<0.50`) confidence tiers with full provenance.
- **Annotation Quality Assessment**: One-to-one Hungarian matching (`scipy.optimize.linear_sum_assignment`) computing mean matched IoU, class agreement rate, missing object rate, and extra object rate.
- **Active Learning**: Hybrid sampling (`alpha * uncertainty + (1 - alpha) * diversity`) combining least-confidence uncertainty (`1 - c`) with cosine-distance diversity, plus explicit flagging of zero-detection images.

## 4. Experimental Setup & Results
*Experiments on the full IDD dataset are pending local/Colab GPU execution and manual IDD dataset download.*

## 5. Limitations & Future Work
- Full IDD training requires GPU resources (e.g., Google Colab or Kaggle GPU).
- Real human timing studies for annotation efficiency are pending annotator sessions.

## References
1. Varma, G., Subramanian, A., Namboodiri, A., Chandraker, M., & Jawahar, C. V. (2019). *IDD: A Dataset for Exploring Problems of Autonomous Navigation in Unconstrained Environments*. WACV.
2. Lin, T.-Y., et al. (2014). *Microsoft COCO: Common Objects in Context*. ECCV.
3. Ultralytics YOLO11 Documentation: https://docs.ultralytics.com/
4. CVAT Documentation: https://docs.cvat.ai/
