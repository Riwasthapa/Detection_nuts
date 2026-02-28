"""
Discrete ripeness classification: raw, semi-ripe, or ripe.
Each nut is assigned exactly one of these three classes (argmax), not a mix of confidence levels.
"""
import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np

# Model was trained with this class order (index 0, 1, 2)
CLASS_ORDER = ["raw", "ripe", "semi-ripe"]
# Normalized labels for consistent API (always this order in outputs)
LABELS = ("raw", "semi-ripe", "ripe")
LABEL_BY_INDEX = {"raw": 0, "ripe": 1, "semi-ripe": 2}
INDEX_TO_LABEL = {0: "raw", 1: "ripe", 2: "semi-ripe"}

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(_BASE_DIR, "models", "mobilenet", "mobilenet_best.pth")
IMAGE_SIZE = 224

device = "cuda" if torch.cuda.is_available() else "cpu"
_model = None
_transform = None


def _load_model():
    global _model, _transform
    if _model is not None:
        return
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, len(CLASS_ORDER))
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
            std=[0.229, 0.224, 0.225],
        ),
    ])


def classify(crop):
    """
    Classify a single nut crop into exactly one of: raw, semi-ripe, ripe.

    Args:
        crop: numpy array, RGB or RGBA (H, W, 3) or (H, W, 4).

    Returns:
        tuple: (label, confidence)
        - label: one of "raw", "semi-ripe", "ripe"
        - confidence: float in [0, 1] for the chosen class only.
    """
    _load_model()

    if crop.shape[-1] == 4:
        crop = crop[:, :, :3]
    crop = np.asarray(crop, dtype=np.uint8)
    image = Image.fromarray(crop).convert("RGB")
    tensor = _transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = _model(tensor)
        probs = torch.softmax(logits, dim=1)
        conf, idx = torch.max(probs, dim=1)

    pred_index = idx.item()
    confidence = float(conf.item())
    label = INDEX_TO_LABEL[pred_index]

    return label, confidence
