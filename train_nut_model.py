from ultralytics import YOLO

def train_model():
    model = YOLO('yolov8n.pt')
    results = model.train(
        data='data.yaml',
        epochs=30,
        imgsz=640,
        name='nut_detection'
    )
    print("Training complete.")

if __name__ == "__main__":
    train_model()
