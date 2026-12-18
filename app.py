"""Run:  uvicorn app:app --reload   then open http://127.0.0.1:8000"""
import base64
import io
import os

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from model import CNN, LABELS
from preprocess import canvas_to_28x28

MODEL_PATH = os.environ.get("MODEL_PATH", "model.pt")

app = FastAPI(title="Handwriting Recognizer")
app.mount("/static", StaticFiles(directory="static"), name="static")

ckpt = None
model = None


@app.on_event("startup")
def load_model():
    global ckpt, model
    if not os.path.exists(MODEL_PATH):
        print(f"!! {MODEL_PATH} not found. Run train.py first (or copy model.pt from Colab).")
        return
    ckpt = torch.load(MODEL_PATH, map_location="cpu")
    model = CNN(ckpt["num_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"Loaded {MODEL_PATH} ({ckpt['dataset']}, {ckpt['num_classes']} classes)")


class Drawing(BaseModel):
    image: str  # data URL (PNG) from the canvas


@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.get("/info")
def info():
    return {"model_loaded": model is not None, "dataset": ckpt["dataset"] if ckpt else None}


@app.post("/predict")
def predict(d: Drawing):
    if model is None:
        raise HTTPException(503, "Model not loaded. Train first (python train.py).")
    try:
        raw = base64.b64decode(d.image.split(",", 1)[-1])
        img = Image.open(io.BytesIO(raw))
    except Exception:
        raise HTTPException(400, "Could not decode image")

    arr = canvas_to_28x28(img)
    if arr is None:
        return {"blank": True}

    x = (torch.from_numpy(arr)[None, None] - ckpt["mean"]) / ckpt["std"]
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    labels = LABELS[ckpt["dataset"]]
    top = torch.topk(probs, k=min(5, len(labels)))
    return {
        "blank": False,
        "predictions": [
            {"label": labels[i], "prob": round(p, 4)} for p, i in zip(top.values.tolist(), top.indices.tolist())
        ],
        "preview": [round(v, 3) for v in arr.flatten().tolist()],  # what the model actually saw
    }
