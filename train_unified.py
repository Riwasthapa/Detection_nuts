from ultralytics import YOLO

def train_unified_model():
    # Start from base YOLOv8n since previous weights are gone
    model = YOLO('yolov8n.pt')

    # Train for 100 epochs for maximum accuracy on the unified 185-image dataset
    results = model.train(
        data='training_data.yaml',
        epochs=100,
        imgsz=640,
        batch=16,
        name='nut_detection_unified_final'
    )
    
    print("Training complete.")
    print(f"Model saved at: {results.save_dir}")

if __name__ == "__main__":
    train_unified_model()
