import os
import cv2
from ultralytics import YOLO
from nut_processing import detect_nuts, clean_background_from_detections
from preprocessing import enhance_image

def run_modular_processing():
    model_path = 'runs/detect/nut_detection_data23_v5/weights/best.pt'
    source_dir = 'test1'
    output_dir = 'output/modular_cleaned_images'

    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return

    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading model: {model_path}")
    model = YOLO(model_path)

    image_files = [
        f for f in os.listdir(source_dir)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ]

    for img_file in image_files:
        image_path = os.path.join(source_dir, img_file)
        print(f"\nProcessing: {image_path}")

        original = cv2.imread(image_path)
        if original is None:
            print(f"  Error reading image.")
            continue

        # STEP 1: Preprocess (DO NOT overwrite original)
        processed = enhance_image(original)

        # STEP 2: Detect nuts ON PREPROCESSED IMAGE
        boxes = detect_nuts(model, processed)
        print(f"  Detected {len(boxes)} nuts.")

        if len(boxes) == 0:
            continue

        h, w, _ = processed.shape
        base_name = os.path.splitext(img_file)[0]

        # STEP 3: Crop + clean EACH detection directly on the preprocessed image
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box)

            # Clamp
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            if (x2 - x1) * (y2 - y1) < 500:
                continue

            crop = processed[y1:y2, x1:x2]

            # STEP 4: Background cleaning for all detections in the preprocessed image
        final_image, _ = clean_background_from_detections(processed, boxes)

        # Save the final image with cleaned nuts
        out_name = f"{base_name}_cleaned.png"
        out_path = os.path.join(output_dir, out_name)
        cv2.imwrite(out_path, final_image)

        print(f"    Saved cleaned image: {out_name}")

    print(f"\nProcessing complete. Results in {output_dir}")

if __name__ == "__main__":
    run_modular_processing()
