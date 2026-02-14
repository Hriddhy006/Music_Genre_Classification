import os
import requests
import pandas as pd
from tqdm import tqdm


DATASET_PATH = r"F:\Datasets\fma_small"
API_URL = "http://127.0.0.1:8000/predict-file"
OUTPUT_CSV = "fma_predictions.csv"
EXTENSIONS = ('.mp3', '.wav', '.flac', '.ogg', '.m4a')


def run_bulk_prediction():
    if not os.path.exists(DATASET_PATH):
        print(f"Error: Dataset path '{DATASET_PATH}' does not exist.")
        return

    audio_files = []
    for root, dirs, files in os.walk(DATASET_PATH):
        for file in files:
            if file.lower().endswith(EXTENSIONS):
                audio_files.append(os.path.join(root, file))

    print(f"Found {len(audio_files)} audio files. Starting prediction...")

    results = []


    for file_path in tqdm(audio_files, desc="Processing Audio"):
        file_name = os.path.basename(file_path)

        try:

            with open(file_path, "rb") as f:

                files = {"file": (file_name, f, "audio/mpeg")}

                response = requests.post(API_URL, files=files, timeout=60)

                if response.status_code == 200:
                    data = response.json()
                    results.append({
                        "file_path": file_path,
                        "file_name": file_name,
                        "predicted_genre": data.get("predicted"),
                        # We store the raw probabilities as a string for reference
                        "confidence_scores": str(data.get("probabilities"))
                    })
                else:
                    results.append({
                        "file_path": file_path,
                        "file_name": file_name,
                        "predicted_genre": "ERROR",
                        "confidence_scores": f"Server returned {response.status_code}"
                    })
        except Exception as e:
            results.append({
                "file_path": file_path,
                "file_name": file_name,
                "predicted_genre": "EXCEPTION",
                "confidence_scores": str(e)
            })


    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nProcessing complete! Results saved to {OUTPUT_CSV}")


if __name__ == "__main__":
    run_bulk_prediction()