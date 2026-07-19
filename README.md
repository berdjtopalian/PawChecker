# 🐾 PawCheck — AI Pet Skin Disease Screener

A production-ready FastAPI + Docker application that uses a fine-tuned **EfficientNet-B4** model to classify 7 feline skin conditions from a single photo.

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/Docker-ready-blue)](https://docker.com)
[![Model](https://img.shields.io/badge/Model-EfficientNet--B4-orange)](https://pytorch.org)

---

## 🔬 Detectable Conditions

| Condition | Urgency |
|---|---|
| Alopecia (Hair Loss) | 🟡 Medium |
| Bacterial Dermatosis | 🟡 Medium |
| Eosinophilic Plaque | 🔴 High |
| Fungal Infection | 🟡 Medium |
| Healthy | 🟢 Low |
| Hypersensitivity / Allergy | 🟢 Low |
| Miliary Dermatitis | 🟡 Medium |

> **Disclaimer:** PawCheck is a screening tool, not a diagnostic device. Always consult a licensed veterinarian.

---

## 🚀 Run with Docker (recommended)

### Prerequisites
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed
- Your trained model file: `best_effnetb4.pth` in the project root

```bash
# 1. Clone the repo
git clone https://github.com/Zyad29-Sag/PawChecker.git
cd PawChecker

# 2. Place your model file in the project root
#    best_effnetb4.pth  ← here

# 3. Build and run
docker compose up --build

# API is now live at http://localhost:8000
```

### Verify it's running

```bash
curl http://localhost:8000/health
# {"status":"ok","device":"cpu","num_classes":7}
```

---

## 🧪 Run locally (without Docker)

```bash
pip install -r requirements.txt
MODEL_PATH=best_effnetb4.pth uvicorn main:app --reload --port 8000
```

---

## 📡 API Reference

### `GET /health`
Returns service status.

```json
{"status": "ok", "device": "cpu", "num_classes": 7}
```

### `POST /predict`
Classify a pet skin image.

**Form fields:**
| Field | Type | Required | Description |
|---|---|---|---|
| `file` | image | ✅ | JPEG, PNG, or WEBP (max 10 MB) |
| `pet_type` | string | ❌ | `"cat"` or `"dog"` (default: `"dog"`) |
| `symptoms` | string | ❌ | JSON array of symptom strings |

**Example with `curl`:**
```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@my_cat.jpg" \
  -F "pet_type=cat"
```

**Response:**
```json
{
  "predictions": [
    {"label": "Fungal Infection", "confidence": 0.87},
    {"label": "Bacterial Dermatosis", "confidence": 0.08},
    {"label": "Healthy", "confidence": 0.03}
  ],
  "urgency": "medium",
  "advice": "Fungal infections are treatable but can spread...",
  "emoji": "🍄"
}
```

---

## 🏗️ Project Structure

```
PawChecker/
├── main.py               # FastAPI app + inference logic
├── requirements.txt      # Python dependencies
├── Dockerfile            # Container definition
├── docker-compose.yml    # One-command deployment
├── .dockerignore
├── .gitignore
└── README.md
```

---

## 🧠 Model Details

| Property | Value |
|---|---|
| Architecture | EfficientNet-B4 |
| Framework | PyTorch 2.3 |
| Input size | 380 × 380 px |
| Classes | 7 |
| Accuracy | ~90% on test set |
| Normalization | ImageNet mean/std |

---

## 👤 Author

**Zyad Tarek** — Computer & Communication Engineering, Alexandria University  
[GitHub](https://github.com/Zyad29-Sag) · [LinkedIn](https://www.linkedin.com/in/ziad-tarek-298969307/)
