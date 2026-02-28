from ultralytics import YOLO

def train_model():
    # Fine-tuning starting from best consolidated weights
    model_path = 'runs/detect/nut_detection_consolidated/weights/best.pt'
    model = YOLO(model_path)
    results = model.train(
        data='data3.yaml',
        epochs=45,
        imgsz=640,
        batch=16,
        name='nut_detection_data3'
    )
    print(f"Training complete. Model saved at: {results.save_dir}")

if __name__ == "__main__":
    train_model()
