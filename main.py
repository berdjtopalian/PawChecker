"""
PawCheck — FastAPI backend
Run: python -m uvicorn main:app --reload --port 5000
"""

import io, os, json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms, models

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List


# ── Config ──────────────────────────────────────────────────────────────────
IMG_SIZE    = 380                                      # EfficientNet-B4 default
MODEL_PATH  = os.getenv("MODEL_PATH", "best_effnetb4.pth")
NUM_CLASSES = 7
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Exact alphabetical order ImageFolder uses (must match training)
CLASS_NAMES: list[str] = [
    "Alopecia",
    "Bacterial_dermatosis",
    "Eosinophilic Plague",
    "Fungal_infections",
    "Healthy",
    "Hypersensitivity_allergic_dermatosis",
    "Miliary Dermatitis",
]

DISPLAY_NAMES: dict[str, str] = {
    "Alopecia":                            "Alopecia (Hair Loss)",
    "Bacterial_dermatosis":                "Bacterial Dermatosis",
    "Eosinophilic Plague":                 "Eosinophilic Plaque",
    "Fungal_infections":                   "Fungal Infection",
    "Healthy":                             "Healthy",
    "Hypersensitivity_allergic_dermatosis":"Hypersensitivity / Allergy",
    "Miliary Dermatitis":                  "Miliary Dermatitis",
}

URGENCY_MAP: dict[str, str] = {
    "Alopecia":                            "medium",
    "Bacterial_dermatosis":                "medium",
    "Eosinophilic Plague":                 "high",
    "Fungal_infections":                   "medium",
    "Healthy":                             "low",
    "Hypersensitivity_allergic_dermatosis":"low",
    "Miliary Dermatitis":                  "medium",
}

ADVICE_MAP: dict[str, str] = {
    "Alopecia":
        "Hair loss can have many causes (hormonal, parasitic, stress). "
        "A vet visit within the week will help identify the root cause and the right treatment.",
    "Bacterial_dermatosis":
        "Bacterial skin infections usually respond well to antibiotics. "
        "Keep the area clean and dry, and see a vet within a few days.",
    "Eosinophilic Plague":
        "Eosinophilic plaques can be painful and tend to worsen quickly. "
        "Book an urgent vet appointment — steroid or immunosuppressive therapy is often needed.",
    "Fungal_infections":
        "Fungal infections are treatable but can spread to other pets and humans. "
        "See a vet this week and keep your pet away from others until treated.",
    "Healthy":
        "Your pet looks healthy! Keep up with regular check-ups, parasite prevention, and vaccinations.",
    "Hypersensitivity_allergic_dermatosis":
        "Allergic reactions are common and very manageable. "
        "Try to identify and remove potential triggers, and ask your vet about antihistamines or a hypoallergenic diet.",
    "Miliary Dermatitis":
        "Miliary dermatitis is often caused by fleas, allergies, or mites. "
        "A vet can identify the trigger and prescribe the right treatment — usually very manageable.",
}

EMOJI_MAP: dict[str, str] = {
    "Alopecia":                            "🪮",
    "Bacterial_dermatosis":                "🦠",
    "Eosinophilic Plague":                 "🚨",
    "Fungal_infections":                   "🍄",
    "Healthy":                             "✅",
    "Hypersensitivity_allergic_dermatosis":"🌿",
    "Miliary Dermatitis":                  "🔴",
}


# ── Image transform (matches val_tfms in training) ───────────────────────────
val_transform = transforms.Compose([
    transforms.Resize(int(IMG_SIZE * 1.1)),        # 418
    transforms.CenterCrop(IMG_SIZE),               # 380
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


# ── Model loader ─────────────────────────────────────────────────────────────
def load_model() -> nn.Module:
    model = models.efficientnet_b4(weights=None)
    in_features = model.classifier[1].in_features
    # Must match training: Dropout + Linear
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4, inplace=True),
        nn.Linear(in_features, NUM_CLASSES),
    )

    if Path(MODEL_PATH).exists():
        state = torch.load(MODEL_PATH, map_location=DEVICE)
        if "state_dict" in state:
            state = {k.replace("model.", ""): v for k, v in state["state_dict"].items()}
        model.load_state_dict(state, strict=True)
        print(f"[PawCheck] ✅ Loaded weights from {MODEL_PATH}")
    else:
        print(f"[PawCheck] ⚠️  {MODEL_PATH} not found — running with random weights!")

    model.to(DEVICE).eval()
    return model


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="PawCheck API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

model: nn.Module = load_model()


# ── Schemas ───────────────────────────────────────────────────────────────────
class Prediction(BaseModel):
    label: str
    confidence: float

class PredictResponse(BaseModel):
    predictions: List[Prediction]
    urgency: str
    advice: str
    emoji: str


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "device": str(DEVICE), "num_classes": NUM_CLASSES}


@app.post("/predict", response_model=PredictResponse)
async def predict(
    file:     UploadFile = File(...),
    pet_type: str        = Form("dog"),
    symptoms: str        = Form("[]"),
):
    if file.content_type not in ("image/jpeg", "image/png", "image/webp"):
        raise HTTPException(400, "Only JPEG, PNG, or WEBP images are accepted.")

    raw = await file.read()
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(413, "Image must be under 10 MB.")

    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Could not decode image.")

    tensor = val_transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = F.softmax(model(tensor), dim=1).squeeze().cpu().numpy()

    top_idx = probs.argsort()[::-1][:3]
    preds = [
        Prediction(
            label=DISPLAY_NAMES[CLASS_NAMES[i]],
            confidence=float(probs[i])
        )
        for i in top_idx
    ]

    raw_label = CLASS_NAMES[top_idx[0]]
    return PredictResponse(
        predictions=preds,
        urgency=URGENCY_MAP.get(raw_label, "medium"),
        advice=ADVICE_MAP.get(raw_label, "Please consult your vet for a professional assessment."),
        emoji=EMOJI_MAP.get(raw_label, "🐾"),
    )