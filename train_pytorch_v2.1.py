import json
import os
import warnings
import argparse
from typing import List, Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
import joblib

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# --- Define Model Architecture (must match loading in FastAPI app) ---
class SimpleMLP(nn.Module):
    def __init__(self, input_dim: int, num_classes: int):
        super(SimpleMLP, self).__init__()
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
            nn.Linear(64, num_classes) # No Softmax here, CrossEntropyLoss applies it
        )

    def forward(self, x):
        return self.network(x)

def main():
    parser = argparse.ArgumentParser(description='Train PyTorch GPU model on V2 DSP features')
    parser.add_argument('--csv', type=str, required=True, help='Path to features_v2.csv')
    parser.add_argument('--out_dir', type=str, default='pytorch_model_v2.1', help='Output directory for model artifacts')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Training batch size')
    parser.add_argument('--val_split', type=float, default=0.2, help='Fraction of data for validation')
    parser.add_argument('--class_weights', action='store_true', help='Use balanced class weights via sampling or loss')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience')
    args = parser.parse_args()

    # --- MODIFIED: Automatically select GPU if available ---
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"--- Using GPU: {torch.cuda.get_device_name(0)} ---")
    else:
        device = torch.device("cpu")
        print("--- CUDA not available, using CPU ---")
    # --- END MODIFIED SECTION ---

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

    # --- Convert to PyTorch Tensors ---
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val, dtype=torch.long)

    # --- Create Datasets and DataLoaders ---
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)

    # Consider pinning memory if using GPU for faster data transfer
    pin_memory = device.type == 'cuda'
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, pin_memory=pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size * 2, shuffle=False, pin_memory=pin_memory)
    print(f"DataLoaders created with batch size: {args.batch_size}, pin_memory={pin_memory}")

    # --- Class weights (optional - applied in loss) ---
    loss_weights = None
    if args.class_weights:
        unique_classes, counts = np.unique(y_train, return_counts=True)
        counts = np.maximum(counts, 1e-9) # Prevent division by zero
        total_samples = y_train.shape[0]
        weights = total_samples / (len(unique_classes) * counts)
        loss_weights = torch.tensor(weights, dtype=torch.float32).to(device) # Move weights to GPU/CPU
        print(f"Using weighted loss: {loss_weights.cpu().numpy()}")

    # --- Initialize Model, Loss, Optimizer ---
    model = SimpleMLP(X_train.shape[1], num_classes).to(device) # Move model to GPU/CPU
    print("Model Architecture:\n", model)
    criterion = nn.CrossEntropyLoss(weight=loss_weights) # Weights already on device
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # --- Early Stopping Setup ---
    best_val_acc = 0.0
    epochs_no_improve = 0
    best_model_state = None
    best_epoch = 0

    # --- History tracking ---
    history = {
        'epoch': [], 'train_loss': [], 'train_accuracy': [],
        'val_loss': [], 'val_accuracy': []
    }

    print(f"\n--- Starting Model Training (Epochs={args.epochs}, LR={args.lr}) ---")
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for i, data in enumerate(train_loader, 0):
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device) # Move batch data to GPU/CPU

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted_train = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted_train == labels).sum().item()

        avg_train_loss = running_loss / len(train_loader) if len(train_loader) > 0 else 0.0
        train_acc = correct_train / total_train if total_train > 0 else 0.0

        # --- Validation Loop ---
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0
        with torch.no_grad():
            for data in val_loader:
                inputs, labels = data
                inputs, labels = inputs.to(device), labels.to(device) # Move batch data to GPU/CPU
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted_val = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted_val == labels).sum().item()

        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0.0
        val_acc = correct_val / total_val if total_val > 0 else 0.0

        print(f'Epoch [{epoch + 1}/{args.epochs}], '
              f'Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f}, '
              f'Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.4f}')

        # --- Record history ---
        history['epoch'].append(epoch + 1)
        history['train_loss'].append(avg_train_loss)
        history['train_accuracy'].append(train_acc)
        history['val_loss'].append(avg_val_loss)
        history['val_accuracy'].append(val_acc)

        # --- Early Stopping Check ---
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_no_improve = 0
            best_model_state = model.state_dict()
            best_epoch = epoch + 1
            print(f"*** New best validation accuracy: {best_val_acc:.4f} at epoch {best_epoch} ***")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"\nEarly stopping triggered after {args.patience} epochs with no improvement.")
                print(f"Best validation accuracy was {best_val_acc:.4f} at epoch {best_epoch}.")
                break

    print("--- Training Finished ---")

    # --- Load Best Model State ---
    if best_model_state:
        print(f"\nLoading best model state from epoch {best_epoch} with accuracy {best_val_acc:.4f}")
        model.load_state_dict(best_model_state)
    else:
        print("\nWarning: Early stopping did not find a best model, using model from last epoch.")
        best_val_acc = val_acc if 'val_acc' in locals() else 0.0

    # --- Final Evaluation on Validation Set (with best model) ---
    model.eval()
    final_preds = []
    final_labels = []
    with torch.no_grad():
        for data in val_loader:
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            final_preds.extend(predicted.cpu().numpy()) # Move predictions to CPU for sklearn
            final_labels.extend(labels.cpu().numpy()) # Move labels to CPU for sklearn

    final_labels_np = np.array(final_labels)
    final_preds_np = np.array(final_preds)
    final_acc = accuracy_score(final_labels_np, final_preds_np)
    report = classification_report(final_labels_np, final_preds_np, target_names=classes, zero_division=0)
    cm = confusion_matrix(final_labels_np, final_preds_np)

    print("\n--- Final Evaluation (Best Model) ---")
    print(f"Validation Accuracy: {final_acc:.4f}")
    print("Classification Report:\n", report)
    print("Confusion Matrix:\n", cm)

    # --- Save Artifacts ---
    print("\n--- Saving Artifacts ---")
    final_model_path = os.path.join(args.out_dir, 'model.pth')
    torch.save(model.state_dict(), final_model_path) # Save only the state dict
    print(f"- Final model state saved to: {final_model_path}")

    scaler_path = os.path.join(args.out_dir, 'scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"- Scaler saved to: {scaler_path}")

    classes_path = os.path.join(args.out_dir, 'classes.json')
    with open(classes_path, 'w', encoding='utf-8') as f:
        json.dump(classes, f, ensure_ascii=False, indent=2)
    print(f"- Classes saved to: {classes_path}")

    feature_cols_path = os.path.join(args.out_dir, 'feature_columns.json')
    with open(feature_cols_path, 'w', encoding='utf-8') as f:
        json.dump(feature_cols, f, ensure_ascii=False, indent=2)
    print(f"- Feature columns saved to: {feature_cols_path}")

    metrics_path = os.path.join(args.out_dir, 'metrics.txt')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        f.write(f'Val Accuracy: {final_acc:.4f}\n\n')
        f.write('Classification Report:\n')
        f.write(report + '\n')
        f.write('Confusion Matrix:\n')
        f.write(np.array2string(cm))
    print(f"- Metrics saved to: {metrics_path}")

    history_path = os.path.join(args.out_dir, 'history.json')
    with open(history_path, 'w', encoding='utf-8') as f:
        serializable_history = {k: [float(v) for v in vals] if isinstance(vals, list) else vals for k, vals in history.items()}
        json.dump(serializable_history, f, ensure_ascii=False, indent=2)
    print(f"- Training history saved to: {history_path}")

    print(f'\nTraining complete. Best Validation Accuracy: {best_val_acc:.4f}')

if __name__ == '__main__':
    main()
