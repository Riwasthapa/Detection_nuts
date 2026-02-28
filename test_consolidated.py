from ultralytics import YOLO
import os

def test_consolidated_model():
    model_path = 'runs/detect/nut_detection_consolidated/weights/best.pt'
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return
    model = YOLO(model_path)
    results = model.predict(
        source='TEST2',
        save=True,
        project='custom_test_results',
        name='TEST2_consolidated',
        exist_ok=True
    )
    print(f"Testing complete. Results saved in: custom_test_results/TEST2_consolidated")

if __name__ == "__main__":
    test_consolidated_model()
