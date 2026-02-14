import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os, json, tempfile, traceback
import numpy as np
import pandas as pd
import joblib

# --- 1. Import V2 feature extraction ---
try:
    from new_features_extraction import DSPParams, extract_features_from_file
except Exception as e:
    raise ImportError(f"Place new_features_extraction.py next to this file: {e}")

# --- 2. Define the Model Class (Matches your original optimization/architecture) ---
class SimpleMLP(nn.Module):
    def __init__(self, input_dim: int, num_classes: int):
        super(SimpleMLP, self).__init__()
        # Using the original optimization layers but adjusted dimensions for weight compatibility
        self.network = nn.Sequential(
            nn.BatchNorm1d(input_dim),
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)

# --- Config (set MODEL_DIR via env) ---
MODEL_DIR = os.environ.get("MODEL_DIR", "./pytorch_model_v2.1")

MODEL_PATH = os.path.join(MODEL_DIR, "model.pth")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
CLASSES_PATH = os.path.join(MODEL_DIR, "classes.json")
FEATURE_COLS_PATH = os.path.join(MODEL_DIR, "feature_columns.json")

# Check for all required files
required_files = [MODEL_PATH, SCALER_PATH, CLASSES_PATH, FEATURE_COLS_PATH]
if not all(os.path.exists(f) for f in required_files):
    raise FileNotFoundError(f"Missing one or more artifacts in {MODEL_DIR}.")

# --- Load artifacts once on startup ---
print("Loading scaler and metadata...")
scaler = joblib.load(SCALER_PATH)
with open(CLASSES_PATH, "r", encoding="utf-8") as f:
    CLASSES = json.load(f)
with open(FEATURE_COLS_PATH, "r", encoding="utf-8") as f:
    FEATURE_COLS = json.load(f)

# --- Load PyTorch Model ---
device = torch.device("cpu")
print(f"Loading PyTorch model onto {device}...")
input_dim = len(FEATURE_COLS)
num_classes = len(CLASSES)
model = SimpleMLP(input_dim, num_classes).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
print("Model loaded successfully.")

params = DSPParams()

app = FastAPI(title="Music Genre Classifier (PyTorch V2)", version="3.0")

app.mount("/static", StaticFiles(directory="static"), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

# --- Helpers ---
def predict_from_audio_path(path: str):
    # Use V2 feature extraction
    feats = extract_features_from_file(path, params)

    # Fill a row with all feature columns in the correct order
    row = {col: 0.0 for col in FEATURE_COLS}
    for k, v in feats.items():
        if k in row:
            row[k] = v

    X = pd.DataFrame([row], columns=FEATURE_COLS).values.astype(np.float32)
    Xs = scaler.transform(X)

    # Run PyTorch prediction
    X_t = torch.tensor(Xs, dtype=torch.float32).to(device)

    with torch.no_grad():
        logits = model(X_t)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]

    pred_idx = int(np.argmax(probs))
    pred = CLASSES[pred_idx]

    return pred, probs.tolist()

# --- Routes ---

@app.get("/")
def root(request: Request):
    return FileResponse("static/index.html", headers={"Cache-Control": "no-store"})

@app.get("/classes")
def classes():
    return {"classes": CLASSES}

@app.post("/predict-file")
async def predict_file(file: UploadFile = File(...)):
    try:
        suffix = os.path.splitext(file.filename or "")[1] or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name
        pred, probs = predict_from_audio_path(tmp_path)
        os.unlink(tmp_path)
        return {"predicted": pred, "probabilities": {c: float(probs[i]) for i, c in enumerate(CLASSES)}}
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)