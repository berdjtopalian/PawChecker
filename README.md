# PawCheck — Deployment Guide

## Files
```
index.html   ← frontend (deploy to any static host)
main.py      ← FastAPI backend
requirements.txt
```

---

## 1. Backend Setup

```bash
pip install -r requirements.txt

# Set your model path (defaults to ./model.pth)
export MODEL_PATH=/path/to/your/model.pth
export NUM_CLASSES=10   # match your training setup

uvicorn main:app --host 0.0.0.0 --port 8000
```

The backend expects a **TorchVision EfficientNet-B2** checkpoint.
Edit `CLASS_NAMES`, `URGENCY_MAP`, `ADVICE_MAP` at the top of `main.py` to match your dataset labels.

To use a different backbone (ResNet, ViT, etc.), swap out the `load_model()` function.

---

## 2. Connect Frontend → Backend

Open `index.html` and update this line near the bottom:

```js
const API_BASE = 'https://your-deployed-api.com';
```

---

## 3. Deploy Options

### Frontend
- **Vercel / Netlify**: drag-and-drop `index.html` → instant HTTPS
- **GitHub Pages**: push to `gh-pages` branch, enable in Settings

### Backend
| Platform | How |
|----------|-----|
| **Railway** | `railway up` in the project folder |
| **Render** | New Web Service → Build: `pip install -r requirements.txt` → Start: `uvicorn main:app --host 0.0.0.0 --port $PORT` |
| **Fly.io** | `fly launch` then `fly deploy` |
| **AWS EC2** | Run behind nginx with `systemd` service |

For GPU inference, use Render's paid GPU tier or AWS g4dn instances.

---

## 4. API Reference

### `POST /predict`
Multipart form:
| Field | Type | Description |
|-------|------|-------------|
| `file` | image | JPEG/PNG/WEBP, max 10 MB |
| `pet_type` | string | `dog`, `cat`, `rabbit`, `bird` |
| `symptoms` | JSON string | e.g. `["Lethargy","Vomiting"]` |

Response:
```json
{
  "predictions": [
    { "label": "Mange",     "confidence": 0.82 },
    { "label": "Ringworm",  "confidence": 0.11 },
    { "label": "Healthy",   "confidence": 0.07 }
  ],
  "urgency": "medium",
  "advice":  "Mange requires prescription treatment. Book a vet appointment soon.",
  "emoji":   "🔴"
}
```

### `GET /health`
Returns `{ "status": "ok", "device": "cuda" }`

---

## 5. CORS

`main.py` allows all origins (`*`) for development.
For production, change to your frontend URL:

```python
allow_origins=["https://your-frontend.vercel.app"],
```
