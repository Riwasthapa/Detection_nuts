from ultralytics import YOLO

def train_model():
    model = YOLO('yolov8n.pt')
    results = model.train(
        data='data2.yaml',
        epochs=100,
        lr0=0.001,
        imgsz=640,
        batch=16,
        name='nut_detection_data2_v2'
    )
    print("Training complete.")

if __name__ == "__main__":
    train_model()
