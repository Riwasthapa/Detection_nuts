import torch
from torchvision import models, transforms
from PIL import Image
import os

print("mobilenet.py loaded")

DEVICE = "cpu"

class MobileNetClassifier:
    def __init__(self, model_path, num_classes):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"MobileNet model not found: {model_path}")

        self.model = models.mobilenet_v2(weights=None)
        self.model.classifier[1] = torch.nn.Linear(
            self.model.last_channel, num_classes
        )

        self.model.load_state_dict(
            torch.load(model_path, map_location=DEVICE)
        )
        self.model.eval()
        self.model.to(DEVICE)

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def predict(self, image_path):
        image = Image.open(image_path).convert("RGB")
        x = self.transform(image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = self.model(x)
            probs = torch.softmax(outputs, dim=1)
            class_id = torch.argmax(probs, dim=1).item()
            confidence = probs[0][class_id].item()

        return class_id, round(confidence, 4)
