"""Bounding box drawing and optional privacy blurring utilities."""

from typing import Iterable, Tuple

import cv2
import numpy as np

from bharattraffic.models.detector import Detection

PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (31, 119, 180),
    (255, 127, 14),
    (44, 160, 44),
    (214, 39, 40),
    (148, 103, 189),
    (140, 86, 75),
    (227, 119, 194),
    (127, 127, 127),
    (188, 189, 34),
    (23, 190, 207),
)


def draw_detections(
    image_bgr: np.ndarray,
    detections: Iterable[Detection],
    privacy_blur: bool = False,
) -> np.ndarray:
    """Draw bounding boxes and labels on a BGR image."""
    canvas = image_bgr.copy()
    h_img, w_img = canvas.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img - 1, x2), min(h_img - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        if privacy_blur and det.class_name in {"person", "pedestrian", "rider"}:
            head_y2 = y1 + max(1, (y2 - y1) // 3)
            roi = canvas[y1:head_y2, x1:x2]
            if roi.size > 0:
                canvas[y1:head_y2, x1:x2] = cv2.GaussianBlur(roi, (23, 23), 15)

        color = PALETTE[det.class_id % len(PALETTE)]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        label = f"{det.class_name} {det.confidence:.2f}"
        if det.track_id is not None:
            label = f"#{det.track_id} {label}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(canvas, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 2, max(th + 2, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas
