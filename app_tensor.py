import os
import json
import tempfile
import traceback
import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# --- 1. Environment & Framework Setup ---
# Disable oneDNN optimizations to avoid terminal clutter/warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import tensorflow as tf

# --- 2. Feature Extraction Import ---
try:
    from new_features_extraction import DSPParams, extract_features_from_file
except Exception as e:
    raise ImportError(f"Ensure new_features_extraction.py is present in the current directory: {e}")

# --- 3. Configuration & Paths ---
MODEL_DIR = os.environ.get("MODEL_DIR", "./tf_model_v2.1")
MODEL_PATH = os.path.join(MODEL_DIR, "model.h5")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
CLASSES_PATH = os.path.join(MODEL_DIR, "classes.json")
FEATURE_COLS_PATH = os.path.join(MODEL_DIR, "feature_columns.json")

# Validate that all necessary model artifacts exist
required_files = [MODEL_PATH, SCALER_PATH, CLASSES_PATH, FEATURE_COLS_PATH]
if not all(os.path.exists(f) for f in required_files):
    missing = [f for f in required_files if not os.path.exists(f)]
    raise FileNotFoundError(f"Missing model artifacts in {MODEL_DIR}: {missing}")

# --- 4. Load Artifacts Once on Startup ---
print(f"Loading TensorFlow model from {MODEL_PATH}...")
model = tf.keras.models.load_model(MODEL_PATH)

print("Loading scaler and metadata...")
scaler = joblib.load(SCALER_PATH)
with open(CLASSES_PATH, "r", encoding="utf-8") as f:
    CLASSES = json.load(f)
with open(FEATURE_COLS_PATH, "r", encoding="utf-8") as f:
    FEATURE_COLS = json.load(f)

# Initialize DSP Parameters
params = DSPParams()
print("All TensorFlow artifacts loaded successfully.")

# --- 5. FastAPI Application Setup ---
app = FastAPI(title="Music Genre Classifier (TensorFlow V2)", version="3.0")

# Serve static files (HTML/CSS/JS)
app.mount("/static", StaticFiles(directory="static"), name="static")

# CORS middleware for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- 6. Helper Logic ---
def predict_from_audio_path(path: str):
    """
    Extracts features from the provided audio file path and runs model inference.
    """
    # Run Digital Signal Processing (DSP) to get 506 features
    extracted_feats = extract_features_from_file(path, params)

    # Reconstruct feature row to match training column order exactly
    row = {col: 0.0 for col in FEATURE_COLS}
    for k, v in extracted_feats.items():
        if k in row:
            row[k] = v

    # Convert to DataFrame -> values -> float32
    X_raw = pd.DataFrame([row], columns=FEATURE_COLS).values.astype(np.float32)

    # Scale features using the training-time scaler
    X_scaled = scaler.transform(X_raw)

    # Execute TensorFlow prediction
    # verbose=0 suppresses progress bar output in the terminal
    prediction_probs = model.predict(X_scaled, verbose=0)[0]

    # Map index to class label
    predicted_index = int(np.argmax(prediction_probs))
    predicted_genre = CLASSES[predicted_index]

    return predicted_genre, prediction_probs.tolist()


# --- 7. API Routes ---

@app.get("/")
def root():
    """Serves the main frontend page."""
    return FileResponse("static/index.html", headers={"Cache-Control": "no-store"})


@app.get("/classes")
def get_classes():
    """Returns the list of genres the model was trained on."""
    return {"classes": CLASSES}


@app.post("/predict-file")
async def predict_file(file: UploadFile = File(...)):
    """
    Endpoint for local audio file prediction.
    """
    try:
        # Save uploaded bytes to a temporary file
        file_extension = os.path.splitext(file.filename or "")[1] or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        # Run inference
        predicted_genre, probabilities = predict_from_audio_path(tmp_path)

        # Cleanup temporary storage
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

        return {
            "predicted": predicted_genre,
            "probabilities": {genre: float(probabilities[i]) for i, genre in enumerate(CLASSES)}
        }
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)