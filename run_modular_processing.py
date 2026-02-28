import os
import cv2
from ultralytics import YOLO

from nut_processing import detect_nuts, clean_background_from_detections
from preprocessing import enhance_image


MODEL_PATH = "runs/detect/nut_detection_data23_v5/weights/best.pt"
SOURCE_DIR = "test1"
OUTPUT_CLEAN_DIR = "output/modular_cleaned_images"
OUTPUT_CROP_DIR = "output/modular_crops"


def load_model(model_path: str) -> YOLO:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    return YOLO(model_path)


def get_image_files(directory: str):
    return [
        f for f in os.listdir(directory)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]


def clamp_box(box, w, h):
    x1, y1, x2, y2 = map(int, box)
    return max(0, x1), max(0, y1), min(w, x2), min(h, y2)


def run_processing():
    os.makedirs(OUTPUT_CLEAN_DIR, exist_ok=True)
    os.makedirs(OUTPUT_CROP_DIR, exist_ok=True)

    print(f"Loading YOLO model → {MODEL_PATH}")
    model = load_model(MODEL_PATH)

    image_files = get_image_files(SOURCE_DIR)
    if not image_files:
        print("No images found. Stop wasting compute.")
        return

    for img_name in image_files:
        img_path = os.path.join(SOURCE_DIR, img_name)
        print(f"\nProcessing: {img_name}")

        original = cv2.imread(img_path)
        if original is None:
            print("  ❌ Failed to read image")
            continue

        # 1️⃣ Preprocess
        enhanced = enhance_image(original)

        # 2️⃣ Detect nuts
        boxes = detect_nuts(model, enhanced)
        print(f"  Detected nuts: {len(boxes)}")

        if not boxes:
            print("  ⚠️ No nuts detected, skipping.")
            continue

        h, w = enhanced.shape[:2]
        base_name = os.path.splitext(img_name)[0]

        # 3️⃣ Save CROPPED nuts
        for idx, box in enumerate(boxes):
            x1, y1, x2, y2 = clamp_box(box, w, h)

            if (x2 - x1) * (y2 - y1) < 500:
                continue  # garbage detection

            crop = enhanced[y1:y2, x1:x2]

            crop_name = f"{base_name}_nut_{idx+1}.png"
            crop_path = os.path.join(OUTPUT_CROP_DIR, crop_name)
            cv2.imwrite(crop_path, crop)

        # 4️⃣ Create BACKGROUND-REMOVED image (ONLY nuts)
        clean_image, _ = clean_background_from_detections(enhanced, boxes)

        clean_name = f"{base_name}_nuts_only.png"
        clean_path = os.path.join(OUTPUT_CLEAN_DIR, clean_name)
        cv2.imwrite(clean_path, clean_image)

        print(f"  ✅ Saved nuts-only image")
        print(f"  ✅ Saved {len(boxes)} cropped nuts")

    print("\nProcessing finished. No excuses, check the outputs.")


if __name__ == "__main__":
    run_processing()
