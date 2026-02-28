import os
import uuid
import cv2
import numpy as np
from flask import Flask, request, jsonify, send_from_directory

from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # <-- THIS LINE FIXES "Failed to fetch"

from ultralytics import YOLO

# Discrete classification: raw, semi-ripe, ripe (classify.py)
from classify import classify as classify_nut


# ---------------- CONFIG ---------------- #
UPLOAD_DIR = "uploads"
OUTPUT_DIR = "outputs"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YOLO_MODEL_PATH = os.path.join(BASE_DIR, "models", "yolo", "best.pt")

# ---------------------------------------- #


os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load YOLO on first use (keeps server startup fast)
yolo_model = None

def get_yolo():
    global yolo_model
    if yolo_model is None:
        yolo_model = YOLO(YOLO_MODEL_PATH)
    return yolo_model


# ---------------- YOLO DETECTION ---------------- #
def detect_nuts(model, image, conf_threshold=0.25):
    results = model(image)[0]
    detections = []

    if results.boxes is None:
        return detections

    for box in results.boxes:
        conf = float(box.conf[0])
        if conf < conf_threshold:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        detections.append({
            "bbox_xyxy": [x1, y1, x2, y2],
            "yolo_confidence": round(conf, 4)
        })

    return detections


# ---------------- PREPROCESS ---------------- #
def preprocess(image):
    """Normalize and optionally resize for consistent handling. Returns (image for YOLO, scale)."""
    h, w = image.shape[:2]
    max_side = 640
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        small = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        return small, scale
    return image, 1.0


# ---------------- NUTS WITHOUT BACKGROUND (GrabCut) ---------------- #
def clean_and_crop_nuts(image, detections, padding=10):
    """
    For each detection: GrabCut to remove background, then crop.
    Returns (composite RGBA image = nuts without background, list of crop dicts for classification).
    """
    h_img, w_img, _ = image.shape
    final_rgba = np.zeros((h_img, w_img, 4), dtype=np.uint8)
    crops = []

    for det in detections:
        x1, y1, x2, y2 = det["bbox_xyxy"]
        x1p = max(0, x1 - padding)
        y1p = max(0, y1 - padding)
        x2p = min(w_img, x2 + padding)
        y2p = min(h_img, y2 + padding)

        crop = image[y1p:y2p, x1p:x2p]
        if crop.size == 0:
            continue

        mask = np.zeros(crop.shape[:2], np.uint8)
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)
        h, w = crop.shape[:2]
        rect = (2, 2, w - 4, h - 4)

        try:
            cv2.grabCut(crop, mask, rect, bgdModel, fgdModel, 2, cv2.GC_INIT_WITH_RECT)
            mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype("uint8")

            b, g, r = cv2.split(crop)
            alpha = mask2 * 255
            crop_rgba = cv2.merge([b, g, r, alpha])

            crops.append({"bbox_xyxy": [x1, y1, x2, y2], "crop": crop_rgba})

            roi = final_rgba[y1p:y2p, x1p:x2p]
            bg = cv2.bitwise_and(roi, roi, mask=cv2.bitwise_not(alpha))
            fg = cv2.bitwise_and(crop_rgba, crop_rgba, mask=alpha)
            final_rgba[y1p:y2p, x1p:x2p] = cv2.add(bg, fg)
        except Exception as e:
            # Fallback: use rectangular crop (no alpha)
            crop_bgr = crop
            crops.append({"bbox_xyxy": [x1, y1, x2, y2], "crop": crop_bgr})
            b, g, r = cv2.split(crop_bgr)
            alpha = np.ones((crop_bgr.shape[0], crop_bgr.shape[1]), dtype=np.uint8) * 255
            crop_rgba = cv2.merge([b, g, r, alpha])
            roi = final_rgba[y1p:y2p, x1p:x2p]
            fg = cv2.bitwise_and(crop_rgba, crop_rgba, mask=alpha)
            final_rgba[y1p:y2p, x1p:x2p] = fg

    return final_rgba, crops


# ---------------- HEALTH CHECK (for frontend connection) ---------------- #
@app.route("/")
def index():
    return jsonify({"status": "ok", "message": "Nutripe AI backend"}), 200


# ---------------- PREDICT API ---------------- #
@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files["image"]
    uid = str(uuid.uuid4())

    input_path = os.path.join(UPLOAD_DIR, f"{uid}.jpg")
    output_path = os.path.join(OUTPUT_DIR, f"{uid}.png")

    file.save(input_path)

    image = cv2.imread(input_path)
    if image is None:
        return jsonify({"error": "Failed to read image"}), 400

    # 1️⃣ Preprocess: resize for YOLO if large
    image_small, scale = preprocess(image)

    # 2️⃣ YOLO: detect nuts
    detections = detect_nuts(get_yolo(), image_small)

    if not detections:
        return jsonify({
            "imageUrl": None,
            "summary": {
                "raw": 0, "semiRipe": 0, "ripe": 0, "total": 0,
                "rawRatio": 0, "semiRipeRatio": 0, "ripeRatio": 0,
                "overall": "No nuts detected",
                "verdict": "No nuts detected",
            },
        })

    # Scale detections back to original image size
    if scale != 1.0:
        inv = 1.0 / scale
        for d in detections:
            d["bbox_xyxy"] = [int(x * inv) for x in d["bbox_xyxy"]]

    # 3️⃣ Nuts without background: GrabCut per nut, composite RGBA
    composite_rgba, crops = clean_and_crop_nuts(image, detections)
    # Save as PNG (supports alpha). Frontend gets this image.
    cv2.imwrite(output_path, composite_rgba)

    # 4️⃣ Classify each cropped nut with MobileNet (raw / semi-ripe / ripe)
    counts = {"raw": 0, "semi-ripe": 0, "ripe": 0}
    for item in crops:
        crop = item["crop"]
        if crop.shape[-1] == 4:
            crop = cv2.cvtColor(crop[:, :, :3], cv2.COLOR_BGR2RGB)
        else:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        label, _ = classify_nut(crop)
        key = label.lower().replace(" ", "-")
        if key in counts:
            counts[key] += 1

    total = sum(counts.values())
    raw_ratio = round(counts["raw"] / total, 4) if total else 0
    semi_ratio = round(counts["semi-ripe"] / total, 4) if total else 0
    ripe_ratio = round(counts["ripe"] / total, 4) if total else 0

    dominant = max(counts, key=counts.get)
    if counts[dominant] == total and total > 0:
        overall = f"All {dominant.replace('-', ' ')}"
    elif counts[dominant] > total / 2:
        overall = f"Mostly {dominant.replace('-', ' ')}"
    else:
        overall = "Mixed ripeness"

    if dominant == "ripe" and (counts["ripe"] == total or counts["ripe"] > total / 2):
        verdict = "Ready for harvest"
    else:
        verdict = "Not ready for harvest"

    summary = {
        "raw": counts["raw"],
        "semiRipe": counts["semi-ripe"],
        "ripe": counts["ripe"],
        "total": total,
        "rawRatio": raw_ratio,
        "semiRipeRatio": semi_ratio,
        "ripeRatio": ripe_ratio,
        "overall": overall,
        "verdict": verdict,
    }

    return jsonify({
        "imageUrl": f"/outputs/{uid}.png",
        "summary": summary,
    })


# ---------------- STATIC OUTPUT SERVING ---------------- #
@app.route("/outputs/<path:filename>")
def serve_output(filename):
    return send_from_directory(OUTPUT_DIR, filename)


# ---------------- RUN ---------------- #
if __name__ == "__main__":
    print("Starting Flask on http://127.0.0.1:5000 ...")
    app.run(debug=True, host="127.0.0.1", port=5000)
