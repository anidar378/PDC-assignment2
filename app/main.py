"""FastAPI inference and accuracy reporting service for Food-101."""

import io
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "/app/model.pt"))
METRICS_PATH = Path(os.environ.get("METRICS_PATH", "/app/metrics.json"))

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

app = FastAPI(title="Food-101 Classifier (FA23-BCS-051)", version="1.0.0")

_state = {
    "model": None,
    "classes": None,
    "metrics": None,
}


def load_artifacts():
    """Load trained PyTorch checkpoint and metrics.json into memory."""
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Model file not found at {MODEL_PATH}")
    if not METRICS_PATH.is_file():
        raise RuntimeError(f"Metrics file not found at {METRICS_PATH}")

    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    classes = ckpt["classes"]
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    _state["model"] = model
    _state["classes"] = classes
    _state["metrics"] = json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@app.on_event("startup")
def startup_event():
    load_artifacts()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/accuracy")
def get_accuracy():
    if _state["metrics"] is None:
        load_artifacts()
    return _state["metrics"]


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    if _state["model"] is None:
        load_artifacts()

    raw = await image.read()
    try:
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    tensor = EVAL_TRANSFORM(pil_img).unsqueeze(0)
    with torch.no_grad():
        logits = _state["model"](tensor)
        probs = torch.softmax(logits, dim=1)[0]
        conf, idx = torch.max(probs, dim=0)

    return {
        "label": _state["classes"][int(idx.item())],
        "confidence": round(float(conf.item()), 4),
    }
