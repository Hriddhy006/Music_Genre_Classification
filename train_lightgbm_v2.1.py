from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os, json, tempfile, traceback
import numpy as np
import pandas as pd
import joblib

try:
    # This script must be in the same folder as new_features_extraction.py
    from new_features_extraction import DSPParams, extract_features_from_file
except Exception as e:
    raise ImportError(f"Place new_features_extraction.py next to this file: {e}")

# --- Config ---
MODEL_DIR = os.environ.get("MODEL_DIR", "./lgbm_model_v2.1.1")

# --- Paths ---
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
CLASSES_PATH = os.path.join(MODEL_DIR, "classes.json")
FEATURE_COLS_PATH = os.path.join(MODEL_DIR, "feature_columns.json")

# Check for all required files
required_files = [MODEL_PATH, SCALER_PATH, CLASSES_PATH, FEATURE_COLS_PATH]
if not all(os.path.exists(f) for f in required_files):
    raise FileNotFoundError(f"Missing one or more artifacts in {MODEL_DIR}.")

print(f"Loading LightGBM model from {MODEL_PATH}...")
model = joblib.load(MODEL_PATH)
print("Loading scaler and metadata...")
scaler = joblib.load(SCALER_PATH)
with open(CLASSES_PATH, "r", encoding="utf-8") as f:
    CLASSES = json.load(f)
with open(FEATURE_COLS_PATH, "r", encoding="utf-8") as f:
    FEATURE_COLS = json.load(f)

params = DSPParams()
print("Artifacts loaded successfully.")

app = FastAPI(title="Music Genre Classifier (LightGBM V2)", version="3.0")

app.mount("/static", StaticFiles(directory="static"), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)


def predict_from_audio_path(path: str):
    # Feature extraction
    feats = extract_features_from_file(path, params)

    # Align features with training columns
    row = {col: 0.0 for col in FEATURE_COLS}
    for k, v in feats.items():
        if k in row:
            row[k] = v

    X = pd.DataFrame([row], columns=FEATURE_COLS).values.astype(np.float32)
    Xs = scaler.transform(X)

    # Inference
    probs = model.predict_proba(Xs)[0]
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

        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

        return {
            "predicted": pred,
            "probabilities": {c: float(probs[i]) for i, c in enumerate(CLASSES)}
        }
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)