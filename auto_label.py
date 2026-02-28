from ultralytics import YOLO
import os
from pathlib import Path

def auto_label(source_dir, output_label_dir):
    # Path to the best model weights (v2)
    model_path = 'runs/detect/nut_detection_data2_v2/weights/best.pt'
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return

    # Load the model
    model = YOLO(model_path)
    
    # Ensure output label dir exists
    os.makedirs(output_label_dir, exist_ok=True)

    # Run inference and save labels
    results = model.predict(
        source=source_dir,
        save_txt=True,
        save_conf=False,
        save=False,
        imgsz=640,
        conf=0.25,
        project='runs/auto_label',
        name=Path(source_dir).name,
        exist_ok=True
    )
    
    print(f"Auto-labeling for {source_dir} complete.")

if __name__ == "__main__":
    auto_label('CUSTOM_TEST', 'runs/auto_label/CUSTOM_TEST/labels')
    auto_label('TEST2', 'runs/auto_label/TEST2/labels')
