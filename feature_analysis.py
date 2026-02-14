import os
import argparse
import warnings

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def visualize_features(csv_path: str, out_dir: str, plot_type: str = 'violin'):
    """
    Loads the feature CSV and generates a plot for each feature
    comparing it across all genres.
    """

    print(f"Loading data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        warnings.warn(f'Failed to read CSV: {e}')
        return

    if 'label' not in df.columns:
        raise ValueError('CSV must contain a "label" column.')

    # Find all the main feature columns (we'll use the means)
    features_to_plot = [col for col in df.columns if col.endswith('_mean')]
    if not features_to_plot:
        raise ValueError('Could not find any feature columns ending in "_mean".')

    print(f"Found {len(features_to_plot)} features to plot.")

    # Get the list of genres in a consistent order
    genres = sorted(df['label'].unique())

    os.makedirs(out_dir, exist_ok=True)

    # --- Set up the plotting style ---
    sns.set_theme(style="whitegrid", palette="muted")

    for feature in features_to_plot:
        print(f"Generating plot for: {feature}...")

        # --- Create the plot ---
        plt.figure(figsize=(16, 9))  # Use a wide aspect ratio

        if plot_type == 'violin':
            sns.violinplot(data=df, x='label', y=feature, order=genres, inner='quartile')
        elif plot_type == 'box':
            sns.boxplot(data=df, x='label', y=feature, order=genres)
        else:
            raise ValueError(f"Unknown plot_type: {plot_type}. Choose 'violin' or 'box'.")

        # --- Style and save the plot ---

        # Clean up the feature name for the title
        title_feature = feature.replace("_mean", "").replace("_", " ").title()
        plt.title(f'Comparison of {title_feature} Across Music Genres', fontsize=18, fontweight='bold')

        plt.xlabel('Genre', fontsize=12)
        plt.ylabel(title_feature, fontsize=12)

        # Rotate x-axis labels for readability
        plt.xticks(rotation=45, ha='right')

        # Ensure everything fits
        plt.tight_layout()

        save_path = os.path.join(out_dir, f"{feature}_{plot_type}.png")
        plt.savefig(save_path, dpi=100)
        plt.close()  # Close the figure to free memory

    print(f"\nAll plots saved successfully to: {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Generate plots for feature analysis.")
    parser.add_argument("--csv", type=str, default="features_v2.csv",
                        help="Path to the features_v2.csv file.")
    parser.add_argument("--out_dir", type=str, default="feature_visuals",
                        help="Directory to save the output .png plots.")
    parser.add_argument("--plot_type", type=str, default="violin",
                        help="Type of plot to generate: 'violin' or 'box'.")
    args = parser.parse_args()

    visualize_features(args.csv, args.out_dir, args.plot_type)


if __name__ == "__main__":
    main()
