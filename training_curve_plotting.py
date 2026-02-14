import json
import os
import argparse
import warnings

# Try to import plotting libraries
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_theme(style="whitegrid")
except ImportError:
    raise ImportError("Please install matplotlib and seaborn: pip install matplotlib seaborn")

def plot_tensorflow_history(history_path, output_path):
    """Loads TensorFlow history.json and plots accuracy curves."""
    if not os.path.exists(history_path):
        print(f"Error: History file not found at {history_path}")
        return

    try:
        with open(history_path, 'r') as f:
            history = json.load(f)
    except Exception as e:
        print(f"Error loading history file {history_path}: {e}")
        return

    required_keys = ['accuracy', 'val_accuracy']
    if not all(key in history for key in required_keys):
        print(f"Error: History file {history_path} is missing required keys: {required_keys}")
        print("Available keys:", list(history.keys()))
        return

    epochs = range(1, len(history['accuracy']) + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['accuracy'], 'bo-', label='Training Accuracy')
    plt.plot(epochs, history['val_accuracy'], 'ro-', label='Validation Accuracy')
    plt.title('TensorFlow Model Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.ylim(0, 1) # Ensure y-axis is from 0 to 1 for accuracy
    plt.grid(True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved TensorFlow plot to: {output_path}")

def plot_pytorch_history(history_path, output_path):
    """Loads PyTorch history.json and plots accuracy curves."""
    if not os.path.exists(history_path):
        print(f"Error: History file not found at {history_path}")
        return

    try:
        with open(history_path, 'r') as f:
            history = json.load(f)
    except Exception as e:
        print(f"Error loading history file {history_path}: {e}")
        return

    required_keys = ['train_acc', 'val_acc']
    if not all(key in history for key in required_keys):
        print(f"Error: History file {history_path} is missing required keys: {required_keys}")
        print("Available keys:", list(history.keys()))
        return

    epochs = range(1, len(history['train_acc']) + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['train_acc'], 'bo-', label='Training Accuracy')
    plt.plot(epochs, history['val_acc'], 'ro-', label='Validation Accuracy')
    plt.title('PyTorch Model Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.ylim(0, 1) # Ensure y-axis is from 0 to 1 for accuracy
    plt.grid(True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved PyTorch plot to: {output_path}")

def plot_lightgbm_history(eval_results_path, output_path):
    """Loads LightGBM eval results and plots validation loss curve."""
    # NOTE: LightGBM's record_evaluation typically records LOSS, not accuracy.
    # We plot the validation loss. A decreasing loss indicates learning.
    if not os.path.exists(eval_results_path):
        print(f"Error: Eval results file not found at {eval_results_path}")
        return

    try:
        with open(eval_results_path, 'r') as f:
            eval_results = json.load(f)
    except Exception as e:
        print(f"Error loading eval results file {eval_results_path}: {e}")
        return

    # Check if 'val_loss' key exists (or adapt if a different metric was recorded)
    if 'val_loss' not in eval_results or not eval_results['val_loss']:
        print(f"Error: 'val_loss' not found or empty in {eval_results_path}")
        print("Available keys:", list(eval_results.keys()))
        return

    val_loss = eval_results['val_loss']
    iterations = range(1, len(val_loss) + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(iterations, val_loss, 'ro-', label='Validation Loss (Multi-LogLoss)')
    plt.title('LightGBM Model Validation Loss')
    plt.xlabel('Boosting Iteration')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    # Mark the best iteration if available (by finding the minimum loss)
    if iterations:
        best_iteration_idx = np.argmin(val_loss)
        best_loss = val_loss[best_iteration_idx]
        best_iter_num = iterations[best_iteration_idx]
        plt.axvline(x=best_iter_num, color='g', linestyle='--', label=f'Best Iteration ({best_iter_num}) Loss={best_loss:.4f}')
        plt.legend() # Update legend to show the best iteration marker


    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved LightGBM validation loss plot to: {output_path}")
    print("Note: LightGBM plot shows LOSS (lower is better), not accuracy.")


def main():
    parser = argparse.ArgumentParser(description='Plot Training/Validation Curves for Saved Models')
    parser.add_argument('model_dir', type=str, help='Path to the model output directory (e.g., tf_model_v2)')
    args = parser.parse_args()

    model_dir = args.model_dir
    output_plot_path = os.path.join(model_dir, 'training_validation_accuracy.png') # Default name

    # --- Detect Model Type and Plot ---
    tf_history_path = os.path.join(model_dir, 'history.json')
    pytorch_history_path = os.path.join(model_dir, 'history.json') # Same filename used
    lgbm_eval_path = os.path.join(model_dir, 'lgbm_eval_results.json')
    tf_model_path = os.path.join(model_dir, 'model.keras') # Check for TF model file
    pytorch_model_path = os.path.join(model_dir, 'model.pth') # Check for PyTorch model file
    lgbm_model_path = os.path.join(model_dir, 'model.pkl') # Check for LightGBM model file

    plotted = False
    if os.path.exists(tf_history_path) and os.path.exists(tf_model_path):
        print(f"Detected TensorFlow model in {model_dir}")
        plot_tensorflow_history(tf_history_path, output_plot_path)
        plotted = True
    elif os.path.exists(pytorch_history_path) and os.path.exists(pytorch_model_path):
        print(f"Detected PyTorch model in {model_dir}")
        plot_pytorch_history(pytorch_history_path, output_plot_path)
        plotted = True
    elif os.path.exists(lgbm_eval_path) and os.path.exists(lgbm_model_path):
        print(f"Detected LightGBM model in {model_dir}")
        # Adjust output path name for clarity as it shows loss
        loss_plot_path = os.path.join(model_dir, 'validation_loss_curve.png')
        plot_lightgbm_history(lgbm_eval_path, loss_plot_path)
        plotted = True

    if not plotted:
        print(f"Error: Could not determine model type or find history/eval file in {model_dir}")
        print("Please ensure the directory contains 'history.json' (for TF/PyTorch) or 'lgbm_eval_results.json' (for LightGBM),")
        print("and the corresponding model file (.keras, .pth, or .pkl).")

if __name__ == '__main__':
    main()
