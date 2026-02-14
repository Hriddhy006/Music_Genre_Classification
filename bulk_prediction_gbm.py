import os
import requests
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

DATASET_PATH = r"C:\Users\medus\Videos\Datasets\fma_small"
API_URL = "http://127.0.0.2:8001/predict-file"
OUTPUT_CSV = "fma_predictions_gbm.csv"
EXTENSIONS = ('.mp3', '.wav', '.flac', '.ogg', '.m4a')
# Increase this number to send more simultaneous requests (e.g., 4, 8, or 16)
MAX_WORKERS = 8


def predict_single_file(file_path):
    """Helper function to handle one API call."""
    file_name = os.path.basename(file_path)
    try:
        with open(file_path, "rb") as f:
            files = {"file": (file_name, f, "audio/mpeg")}
            response = requests.post(API_URL, files=files, timeout=60)

            if response.status_code == 200:
                data = response.json()
                return {
                    "file_path": file_path,
                    "file_name": file_name,
                    "predicted_genre": data.get("predicted"),
                    "confidence_scores": str(data.get("probabilities"))
                }
            else:
                return {
                    "file_path": file_path,
                    "file_name": file_name,
                    "predicted_genre": "ERROR",
                    "confidence_scores": f"Server returned {response.status_code}"
                }
    except Exception as e:
        return {
            "file_path": file_path,
            "file_name": file_name,
            "predicted_genre": "EXCEPTION",
            "confidence_scores": str(e)
        }


def run_bulk_prediction():
    if not os.path.exists(DATASET_PATH):
        print(f"Error: Path '{DATASET_PATH}' does not exist.")
        return

    audio_files = []
    for root, dirs, files in os.walk(DATASET_PATH):
        for file in files:
            if file.lower().endswith(EXTENSIONS):
                audio_files.append(os.path.join(root, file))

    print(f"Found {len(audio_files)} files. Starting parallel prediction (Workers: {MAX_WORKERS})...")

    results = []

    # Using ThreadPoolExecutor for parallel network requests
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # Create a dictionary of future tasks
        future_to_file = {executor.submit(predict_single_file, f): f for f in audio_files}

        # Use tqdm to track progress as tasks complete
        for future in tqdm(as_completed(future_to_file), total=len(audio_files), desc="Processing Audio"):
            results.append(future.result())

    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nProcessing complete! Results saved to {OUTPUT_CSV}")


if __name__ == "__main__":
    run_bulk_prediction()