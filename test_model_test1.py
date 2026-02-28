from ultralytics import YOLO
import os

def test_test1():
    # Path to the Data 2 & 3 model weights (v5)
    model_path = 'runs/detect/nut_detection_data23_v5/weights/best.pt'
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}. Please wait for training to finish.")
        return

    print(f"Using model weights: {model_path}")
    model = YOLO(model_path)

    # Run inference on test1 directory, save to 'output' folder
    results = model.predict(
        source='test1',
        save=True,
        project='output',
        name='test1_results',
        exist_ok=True,
        imgsz=640,
        conf=0.25
    )
    
    print("Testing complete.")
    print(f"Results saved in: output/test1_results")

if __name__ == "__main__":
    test_test1()
