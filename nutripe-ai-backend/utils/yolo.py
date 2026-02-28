from ultralytics import YOLO
import cv2
import os

class YOLODetector:
    def __init__(self, model_path):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"YOLO model not found: {model_path}")
        self.model = YOLO(model_path)

    def detect_and_crop(self, image_path, output_dir):
        os.makedirs(output_dir, exist_ok=True)

        img = cv2.imread(image_path)
        if img is None:
            raise ValueError("Failed to read image")

        results = self.model(img)
        crops = []

        if results[0].boxes is None:
            return crops

        for i, box in enumerate(results[0].boxes.xyxy):
            x1, y1, x2, y2 = map(int, box)
            crop = img[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            crop_path = os.path.join(output_dir, f"nut_{i}.jpg")
            cv2.imwrite(crop_path, crop)
            crops.append(crop_path)

        return crops
