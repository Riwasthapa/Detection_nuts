from ultralytics import YOLO

def train_model():
    model = YOLO('yolov8n.pt')
    results = model.train(
        data='consolidated_data.yaml',
        epochs=100,
        lr0=0.001,
        imgsz=640,
        batch=16,
        name='nut_detection_consolidated'
    )
    print(f"Training complete. Model saved at: {results.save_dir}")

if __name__ == "__main__":
    train_model()
