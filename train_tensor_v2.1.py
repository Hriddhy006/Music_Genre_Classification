import json
import os
import warnings
import argparse

# --- Turn off oneDNN warnings (CPU performance optimization messages) ---
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
import joblib

# Using TF 2.10 imports
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks, optimizers
print(f"--- Using TensorFlow {tf.__version__} ---")

# --- GPU Check Function ---
def check_gpu():
    """Checks for TensorFlow GPU devices."""
    gpus = tf.config.list_physical_devices('GPU')
    print("--- Checking for TensorFlow GPU ---")
    if gpus:
        try:
            # Restrict TensorFlow to only allocate memory as needed
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logical_gpus = tf.config.list_logical_devices('GPU')
            print(f"Found {len(gpus)} physical GPUs, {len(logical_gpus)} logical GPUs:")
            for i, gpu in enumerate(gpus):
                print(f"- Physical GPU {i}: {gpu.name}")
            return True
        except RuntimeError as e:
            # Memory growth must be set before GPUs have been initialized
            print(f"Error setting memory growth: {e}")
            print("GPU check failed.")
            return False
    else:
        print("No GPU found by TensorFlow. Running on CPU.")
        print("Please check:")
        print("  1. You have manually installed the correct CUDA Toolkit (e.g., 11.2 for TF 2.10).")
        print("  2. You have manually copied the correct cuDNN files (e.g., 8.1) into the CUDA folder.")
        print("  3. You have restarted your computer after installation.")
        print("  4. Your TensorFlow version matches your CUDA/cuDNN versions (TF 2.10 -> CUDA 11.2 / cuDNN 8.1).")
        print("  5. Microsoft Visual C++ Redistributable is installed.")
        return False
# --- End GPU Check ---


def build_mlp(input_dim: int, num_classes: int) -> models.Sequential:
    """Builds a simple MLP model."""
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.BatchNormalization(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(64, activation='relu'),
        layers.Dense(num_classes, activation='softmax'),
    ])
    model.compile(optimizer=optimizers.Adam(1e-3),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def main():
    parser = argparse.ArgumentParser(description='Train TensorFlow GPU (TF2.10) model on V2 DSP features')
    parser.add_argument('--csv', type=str, required=True, help='Path to features_v2.csv')
    parser.add_argument('--out_dir', type=str, default='tf_model_v2.1', help='Output directory for model artifacts')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Training batch size')
    parser.add_argument('--val_split', type=float, default=0.2, help='Fraction of data for validation')
    parser.add_argument('--class_weights', action='store_true', help='Use balanced class weights during training')
    args = parser.parse_args()

    # --- Check for GPU ---
    gpu_available = check_gpu()
    # Script will proceed using CPU if GPU check fails

    # --- Create output directory ---
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Output directory: {args.out_dir}")

    # --- Load data ---
    try:
        df = pd.read_csv(args.csv)
        print(f"Loaded data: {df.shape}")
    except Exception as e:
        warnings.warn(f'Failed to read CSV: {e}')
        return

    if 'label' not in df.columns:
        raise ValueError('CSV must contain a "label" column.')

    # --- Extract X, y ---
    feature_cols = [c for c in df.columns if c not in ('label', 'file')]
    if not feature_cols:
        raise ValueError('No feature columns found in CSV.')
    print(f"Using {len(feature_cols)} features.")

    X = df[feature_cols].values.astype(np.float32)
    y_labels = df['label'].astype(str).values
    classes = sorted(np.unique(y_labels).tolist())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y = np.array([class_to_idx[c] for c in y_labels], dtype=np.int64)
    num_classes = len(classes)
    print(f"Found {num_classes} classes: {classes}")

    # --- Split Data ---
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=args.val_split, random_state=42, stratify=y
    )
    print(f"Train shapes: X={X_train.shape}, y={y_train.shape}")
    print(f"Validation shapes: X={X_val.shape}, y={y_val.shape}")

    # --- Scale Features ---
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    print("Features scaled.")

    # --- Build Model ---
    model = build_mlp(X_train.shape[1], num_classes)
    model.summary() # Print model architecture

    # --- Callbacks ---
    # Use the older .h5 format compatible with TF 2.10 save/load
    ckpt_path = os.path.join(args.out_dir, 'best_model.h5')
    model_callbacks = [
        callbacks.EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True, verbose=1),
        callbacks.ModelCheckpoint(ckpt_path, monitor='val_accuracy', save_best_only=True, verbose=1)
    ]
    print(f"Using EarlyStopping with patience=10 on val_accuracy.")
    print(f"Best model checkpoint will be saved to: {ckpt_path}")

    # --- Class weights (optional) ---
    class_weight_dict = None
    if args.class_weights:
        unique_classes, counts = np.unique(y_train, return_counts=True)
        total_samples = y_train.shape[0]
        weights = total_samples / (len(unique_classes) * counts)
        class_weight_dict = {cls_idx: weight for cls_idx, weight in zip(unique_classes, weights)}
        print(f"Using balanced class weights: {class_weight_dict}")

    # --- Train Model ---
    print(f"\n--- Starting Model Training (Epochs={args.epochs}, Batch Size={args.batch_size}) ---")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=model_callbacks,
        verbose=1,
        class_weight=class_weight_dict
    )
    print("--- Training Finished ---")

    # --- Evaluate Model (using best weights restored by EarlyStopping) ---
    print("\n--- Evaluating Model on Validation Set ---")
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    y_pred_probs = model.predict(X_val, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    final_acc = accuracy_score(y_val, y_pred)
    report = classification_report(y_val, y_pred, target_names=classes, zero_division=0)
    cm = confusion_matrix(y_val, y_pred)

    print(f"Validation Accuracy: {final_acc:.4f}")
    print("Classification Report:\n", report)
    print("Confusion Matrix:\n", cm)

    # --- Save Artifacts ---
    print("\n--- Saving Artifacts ---")
    # Save final model (which should have best weights restored) in .h5 format
    final_model_path = os.path.join(args.out_dir, 'model.h5')
    model.save(final_model_path)
    print(f"- Final model saved to: {final_model_path}")

    # Save scaler
    scaler_path = os.path.join(args.out_dir, 'scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"- Scaler saved to: {scaler_path}")

    # Save classes
    classes_path = os.path.join(args.out_dir, 'classes.json')
    with open(classes_path, 'w', encoding='utf-8') as f:
        json.dump(classes, f, ensure_ascii=False, indent=2)
    print(f"- Classes saved to: {classes_path}")

    # Save feature columns
    feature_cols_path = os.path.join(args.out_dir, 'feature_columns.json')
    with open(feature_cols_path, 'w', encoding='utf-8') as f:
        json.dump(feature_cols, f, ensure_ascii=False, indent=2)
    print(f"- Feature columns saved to: {feature_cols_path}")

    # Save metrics
    metrics_path = os.path.join(args.out_dir, 'metrics.txt')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        f.write(f'Val Accuracy: {final_acc:.4f}\n\n')
        f.write('Classification Report:\n')
        f.write(report + '\n')
        f.write('Confusion Matrix:\n')
        f.write(np.array2string(cm))
    print(f"- Metrics saved to: {metrics_path}")

    # --- Save training history ---
    history_path = os.path.join(args.out_dir, 'history.json')
    history_dict = {key: [float(val) for val in values]
                    for key, values in history.history.items()}
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(history_dict, f, ensure_ascii=False, indent=2)
    print(f"- Training history saved to: {history_path}")

    print(f'\nTraining complete. Final Validation Accuracy: {final_acc:.4f}')

if __name__ == '__main__':
    main()
