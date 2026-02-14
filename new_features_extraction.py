import os
import sys
import argparse
import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

try:
    import librosa
    from scipy.signal import get_window
except Exception as e:
    warnings.warn("Missing packages. Please install with: pip install numpy scipy librosa pandas")


@dataclass
class DSPParams:
    """Dataclass for audio processing parameters."""
    sr: int = 16000
    frame_ms: float = 25.0
    hop_ms: float = 12.5
    n_fft: Optional[int] = None
    roll_percent: float = 0.90
    n_mfcc: int = 13
    n_chroma: int = 12
    n_contrast: int = 7  # 6 bands + 1 for all
    window: str = "hamming"

    # --- Derived properties ---
    @property
    def frame_len(self) -> int:
        """Frame length in samples."""
        return int(self.sr * self.frame_ms / 1000.0)

    @property
    def hop_len(self) -> int:
        """Hop length in samples."""
        return int(self.sr * self.hop_ms / 1000.0)

    @property
    def n_fft_val(self) -> int:
        """N_FFT value to use."""
        return self.n_fft or int(2 ** int(np.ceil(np.log2(max(1, self.frame_len)))))


def load_audio(path: str, sr: int = 16000, mono: bool = True) -> np.ndarray:
    """Loads an audio file, resamples, and converts to mono float32."""
    try:
        y, _ = librosa.load(path, sr=sr, mono=mono)
        return y.astype(np.float32)
    except Exception as e:
        warnings.warn(f"Failed to load {path}: {e}")
        return np.array([], dtype=np.float32)


def normalize(y: np.ndarray) -> np.ndarray:
    """Peak-normalizes an audio signal."""
    peak = np.max(np.abs(y)) + 1e-9
    return (y / peak).astype(np.float32)


def aggregate_stats(arr: np.ndarray, prefix: str) -> Dict[str, float]:
    """Calculates summary statistics for a 1D time-series array."""
    if arr.ndim != 1 or arr.size == 0:
        return {f"{prefix}_mean": 0.0, f"{prefix}_std": 0.0, f"{prefix}_median": 0.0,
                f"{prefix}_p25": 0.0, f"{prefix}_p75": 0.0, f"{prefix}_iqr": 0.0,
                f"{prefix}_min": 0.0, f"{prefix}_max": 0.0}

    p25 = float(np.percentile(arr, 25))
    p75 = float(np.percentile(arr, 75))

    return {
        f"{prefix}_mean": float(np.mean(arr)),
        f"{prefix}_std": float(np.std(arr)),
        f"{prefix}_median": float(np.median(arr)),
        f"{prefix}_p25": p25,
        f"{prefix}_p75": p75,
        f"{prefix}_iqr": p75 - p25,
        f"{prefix}_min": float(np.min(arr)),
        f"{prefix}_max": float(np.max(arr)),
    }


def aggregate_timeseries(timeseries: np.ndarray, prefix_base: str) -> Dict[str, float]:
    """Aggregates stats for each feature in a (n_features, n_frames) array."""
    feats = {}
    n_features = timeseries.shape[0]

    if timeseries.size == 0:
        for i in range(n_features):
            feats.update(aggregate_stats(np.array([]), prefix=f"{prefix_base}{i + 1}"))
        return feats

    for i in range(n_features):
        feats.update(aggregate_stats(timeseries[i, :], prefix=f"{prefix_base}{i + 1}"))
    return feats


def extract_features_from_signal(y: np.ndarray, params: DSPParams) -> Dict[str, float]:
    """Extracts all features from a raw audio signal."""
    if y.size == 0:
        return {}

    y_norm = normalize(y)

    # --- Use librosa's feature functions for everything ---
    # This is more efficient and ensures all time-series features are aligned

    # Calculate main spectrogram
    S = np.abs(librosa.stft(
        y=y_norm,
        n_fft=params.n_fft_val,
        hop_length=params.hop_len,
        win_length=params.frame_len,
        window=params.window,
        center=False
    ))
    # Calculate mel spectrogram (for MFCCs)
    mel_S = librosa.feature.melspectrogram(
        y=y_norm,
        sr=params.sr,
        n_fft=params.n_fft_val,
        hop_length=params.hop_len,
        win_length=params.frame_len,
        window=params.window,
        n_mels=128,  # Standard number of mels for MFCCs
        center=False
    )

    # --- 1. Basic Time-Domain Features ---
    zcr = librosa.feature.zero_crossing_rate(
        y=y_norm,
        frame_length=params.frame_len,
        hop_length=params.hop_len
    )[0]  # (1, n_frames) -> (n_frames,)

    rms = librosa.feature.rms(
        y=y_norm,
        frame_length=params.frame_len,
        hop_length=params.hop_len
    )[0]  # (1, n_frames) -> (n_frames,)

    # --- 2. Spectral Features (from linear spectrogram S) ---
    cent = librosa.feature.spectral_centroid(S=S, sr=params.sr)[0]
    bw = librosa.feature.spectral_bandwidth(S=S, sr=params.sr)[0]
    roff = librosa.feature.spectral_rolloff(S=S, sr=params.sr, roll_percent=params.roll_percent)[0]
    flux = librosa.onset.onset_detect(
        y=y_norm,
        sr=params.sr,
        hop_length=params.hop_len,
        units='frames'
    ).shape[0]  # Using onset count as a simple measure of flux

    # --- 3. MFCC Features (from mel spectrogram) ---
    mfcc = librosa.feature.mfcc(
        S=librosa.power_to_db(mel_S),
        sr=params.sr,
        n_mfcc=params.n_mfcc
    )
    mfcc_delta1 = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    # --- 4. NEW: Chroma Features (from linear spectrogram S) ---
    chroma = librosa.feature.chroma_stft(
        S=S,
        sr=params.sr,
        n_chroma=params.n_chroma
    )

    # --- 5. NEW: Spectral Contrast (from linear spectrogram S) ---
    contrast = librosa.feature.spectral_contrast(
        S=S,
        sr=params.sr,
        n_bands=params.n_contrast - 1  # n_bands is 6, total features is 7
    )

    # --- 6. NEW: Tempo (from raw audio y) ---
    # We use y (not y_norm) for tempo as per librosa recommendation
    tempo_tuple = librosa.beat.tempo(y=y, sr=params.sr)
    tempo = tempo_tuple[0] if isinstance(tempo_tuple, (list, np.ndarray)) and len(tempo_tuple) > 0 else 0.0

    # --- Aggregate all features ---
    feats = {}

    # Basic
    feats.update(aggregate_stats(zcr, "zcr"))
    feats.update(aggregate_stats(rms, "rms"))

    # Spectral
    feats.update(aggregate_stats(cent, "centroid"))
    feats.update(aggregate_stats(bw, "bandwidth"))
    feats.update(aggregate_stats(roff, "rolloff"))
    feats["flux_count"] = float(flux)  # This is now a single count

    # MFCCs
    feats.update(aggregate_timeseries(mfcc, "mfcc_"))  # e.g., mfcc_1_mean
    feats.update(aggregate_timeseries(mfcc_delta1, "mfcc_delta1_"))
    feats.update(aggregate_timeseries(mfcc_delta2, "mfcc_delta2_"))

    # NEW Features
    feats.update(aggregate_timeseries(chroma, "chroma_"))  # e.g., chroma_1_mean
    feats.update(aggregate_timeseries(contrast, "contrast_"))  # e.g., contrast_1_mean
    feats["tempo"] = float(tempo)

    return feats


def extract_features_from_file(path: str, params: DSPParams) -> Dict[str, float]:
    y = load_audio(path, sr=params.sr, mono=True)
    if y.size == 0:
        return {}
    feats = extract_features_from_signal(y, params)
    feats["file"] = os.path.basename(path)
    return feats


AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def iter_audio_files(data_dir: str) -> List[Tuple[str, str]]:
    """Finds all audio files and pairs them with their subfolder (label)."""
    pairs = []
    for root, dirs, files in os.walk(data_dir):
        label = os.path.basename(root)
        if label == os.path.basename(data_dir):
            continue  # Skip files in the root

        for f in files:
            if os.path.splitext(f)[1].lower() in AUDIO_EXT:
                pairs.append((os.path.join(root, f), label))
    return pairs


def build_feature_table(data_dir: str, params: DSPParams) -> pd.DataFrame:
    """Runs feature extraction on all files in data_dir and builds a DataFrame."""
    rows = []

    file_label_pairs = iter_audio_files(data_dir)
    if not file_label_pairs:
        warnings.warn(f"No audio files found in subdirectories of {data_dir}")
        return pd.DataFrame()

    print(f"Found {len(file_label_pairs)} audio files to process...")

    # Simple progress bar
    total_files = len(file_label_pairs)
    for i, (path, label) in enumerate(file_label_pairs):
        feats = extract_features_from_file(path, params)
        if feats:
            feats["label"] = label
            rows.append(feats)

        # Print progress
        progress = (i + 1) / total_files
        bar = "#" * int(progress * 20)
        sys.stdout.write(f"\rProgress: [{bar:<20}] {i + 1}/{total_files} ({progress * 100:.1f}%)")
        sys.stdout.flush()

    print("\nFeature extraction complete.")

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Reorder columns to put label/file first
    cols = ["label", "file"] + [c for c in df.columns if c not in ("label", "file")]
    return df[cols]


def main():
    parser = argparse.ArgumentParser(description="V2 DSP-based Music Genre Feature Extraction")
    parser.add_argument("--data_dir", type=str, required=True, help="Root directory of dataset with genre subfolders")
    parser.add_argument("--out_csv", type=str, default="features_v2.csv", help="Where to save extracted feature table")
    args = parser.parse_args()

    params = DSPParams()

    print("Extracting features with new V2 script...")
    df = build_feature_table(args.data_dir, params)

    if df.empty:
        print("No features extracted.")
        sys.exit(1)

    df.to_csv(args.out_csv, index=False)
    print(f"Saved V2 features to {args.out_csv} with {len(df)} files processed.")
    print(f"Your new dataset has {len(df.columns)} columns (features).")


if __name__ == "__main__":
    main()
