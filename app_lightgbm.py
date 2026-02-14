from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.concurrency import run_in_threadpool
import os, json, tempfile, traceback, asyncio
import numpy as np
import pandas as pd
import joblib

# 1. Initialize the FastAPI app BEFORE defining routes
app = FastAPI(title="Music Genre Classifier (LightGBM V2)", version="3.0")

# --- Config ---
MODEL_DIR = os.environ.get("MODEL_DIR", "./lgbm_model_v2.1.1")

# --- Paths ---
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
CLASSES_PATH = os.path.join(MODEL_DIR, "classes.json")
FEATURE_COLS_PATH = os.path.join(MODEL_DIR, "feature_columns.json")

# --- Load Feature Extraction ---
try:
    from new_features_extraction import DSPParams, extract_features_from_file

    params = DSPParams()
except Exception as e:
    raise ImportError(f"Ensure new_features_extraction.py is in the same folder: {e}")

# --- Load Artifacts ---
print(f"Loading artifacts from {MODEL_DIR}...")
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
with open(CLASSES_PATH, "r", encoding="utf-8") as f:
    CLASSES = json.load(f)
with open(FEATURE_COLS_PATH, "r", encoding="utf-8") as f:
    FEATURE_COLS = json.load(f)

# --- Middleware & Statics ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")


# --- Helper Functions ---

def predict_from_audio_path(path: str):
    """Heavy CPU-bound function: DSP + Inference"""
    feats = extract_features_from_file(path, params)

    # Align features
    row = {col: 0.0 for col in FEATURE_COLS}
    for k, v in feats.items():
        if k in row:
            row[k] = v

    X = pd.DataFrame([row], columns=FEATURE_COLS).values.astype(np.float32)
    Xs = scaler.transform(X)

    probs = model.predict_proba(Xs)[0]
    pred_idx = int(np.argmax(probs))
    return CLASSES[pred_idx], probs.tolist()


def sync_predict_wrapper(tmp_path: str):
    """Wrapper to ensure file cleanup after processing"""
    try:
        return predict_from_audio_path(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# --- Routes ---

@app.get("/")
def root():
    return FileResponse("static/index.html")


@app.post("/predict-file")
async def predict_file(file: UploadFile = File(...)):
    try:
        # Save uploaded file to temp
        suffix = os.path.splitext(file.filename or "")[1] or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        # Offload CPU work to a threadpool to keep the server responsive
        pred, probs = await run_in_threadpool(sync_predict_wrapper, tmp_path)

        return {
            "predicted": pred,
            "probabilities": {c: float(probs[i]) for i, c in enumerate(CLASSES)}
        }
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)


