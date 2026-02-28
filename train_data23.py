from ultralytics import YOLO

def train_data23():
    # Start from base YOLOv8n
    model = YOLO('yolov8n.pt')

    # Train for 100 epochs with low learning rate (lr0=0.001)
    results = model.train(
        data='data23.yaml',
        epochs=100,
        lr0=0.001,
        imgsz=640,
        batch=16,
        name='nut_detection_data23_v5'
    )
    
    print("Training complete.")
    print(f"Model saved at: {results.save_dir}")

if __name__ == "__main__":
    train_data23()
