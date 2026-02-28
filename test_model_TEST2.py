from ultralytics import YOLO
import os

def test_model():
    model_path = 'runs/detect/nut_detection_data3/weights/best.pt'
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return
    model = YOLO(model_path)
    
    # Run on TEST2
    model.predict(source='TEST2', save=True, project='custom_test_results', name='TEST2_data3', exist_ok=True)
    
    # Also run on CUSTOM_TEST if exists
    if os.path.exists('CUSTOM_TEST'):
        model.predict(source='CUSTOM_TEST', save=True, project='custom_test_results', name='CUSTOM_TEST_data3', exist_ok=True)

if __name__ == "__main__":
    test_model()
