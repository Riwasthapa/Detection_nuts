import cv2
import numpy as np
from ultralytics import YOLO
from typing import List, Dict


def detect_nuts(model: YOLO, image: np.ndarray, conf_threshold: float = 0.25) -> List[Dict]:
    """
    Run YOLO detection and return full metadata per detection.
    YOLO is the SINGLE source of truth for bounding boxes.
    """

    results = model(image)[0]
    detections = []

    if results.boxes is None:
        return detections

    for box in results.boxes:
        conf = float(box.conf[0])
        if conf < conf_threshold:
            continue

        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        detections.append({
            "bbox_xyxy": [x1, y1, x2, y2],
            "yolo_confidence": round(conf, 4),
            "class_id": cls_id,
            "class_name": cls_name
        })

    return detections


def clean_and_crop_nuts(image: np.ndarray, detections: List[Dict], padding: int = 10):
    """
    Removes background for each detected nut and returns:
    - composite RGBA image (nuts only, original positions)
    - list of crops WITH bbox linkage (critical for classification)
    """

    h_img, w_img, _ = image.shape
    final_rgba = np.zeros((h_img, w_img, 4), dtype=np.uint8)
    crops = []

    for det in detections:
        x1, y1, x2, y2 = det["bbox_xyxy"]

        # Apply padding safely
        x1p = max(0, x1 - padding)
        y1p = max(0, y1 - padding)
        x2p = min(w_img, x2 + padding)
        y2p = min(h_img, y2 + padding)

        crop = image[y1p:y2p, x1p:x2p]
        if crop.size == 0:
            continue

        # GrabCut mask
        mask = np.zeros(crop.shape[:2], np.uint8)
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)

        h, w = crop.shape[:2]
        rect = (2, 2, w - 4, h - 4)

        try:
            cv2.grabCut(crop, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
            mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype("uint8")

            b, g, r = cv2.split(crop)
            alpha = mask2 * 255
            crop_rgba = cv2.merge([b, g, r, alpha])

            # Save crop WITH identity preserved
            crops.append({
                "bbox_xyxy": det["bbox_xyxy"],
                "crop": crop_rgba
            })

            # Composite into final image
            roi = final_rgba[y1p:y2p, x1p:x2p]

            mask_fg = alpha
            mask_bg = cv2.bitwise_not(mask_fg)

            bg = cv2.bitwise_and(roi, roi, mask=mask_bg)
            fg = cv2.bitwise_and(crop_rgba, crop_rgba, mask=mask_fg)

            final_rgba[y1p:y2p, x1p:x2p] = cv2.add(bg, fg)

        except Exception as e:
            print(f"[WARN] GrabCut failed for bbox {det['bbox_xyxy']}: {e}")

    return final_rgba, crops
