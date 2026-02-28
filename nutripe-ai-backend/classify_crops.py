import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np

# ---------------- CONFIG ---------------- #
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(_BASE_DIR, "models", "mobilenet", "mobilenet_best.pth")
IMAGE_SIZE = 224
CLASSES = ["raw", "ripe", "semi-ripe"]
# ---------------------------------------- #

device = "cuda" if torch.cuda.is_available() else "cpu"

_model = None
_transform = None


def _load_model():
    global _model, _transform

    if _model is not None:
        return

    print(">>> Loading MobileNet model...")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"MobileNet model not found at {MODEL_PATH}")

    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, len(CLASSES))

    state = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    _model = model

    _transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    print(">>> MobileNet loaded successfully")


def classify_nut(crop_rgba):
    """
    Input: RGBA or RGB numpy array
    Output: (label, confidence)
    """
    _load_model()

    if crop_rgba.shape[-1] == 4:
        crop_rgb = crop_rgba[:, :, :3]
    else:
        crop_rgb = crop_rgba

    image = Image.fromarray(crop_rgb.astype(np.uint8)).convert("RGB")
    tensor = _transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = _model(tensor)
        probs = torch.softmax(logits, dim=1)
        conf, idx = torch.max(probs, dim=1)

    return CLASSES[idx.item()], float(conf.item())
