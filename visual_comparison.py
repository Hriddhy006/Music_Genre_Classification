import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the merged comparison file
try:
    df = pd.read_csv('model_comparison_full_8000.csv')
except FileNotFoundError:
    print("Error: 'model_comparison_full_8000.csv' not found. Please run comparison_file.py first.")
    exit()

# 2. Reshape the data for plotting
# We use 'melt' to turn the three columns (GBM, TF, Torch) into a long format
# This results in a table with columns: [file_name, Model_Type, Predicted_Genre]
df_melted = df.melt(
    id_vars=['file_name'],
    value_vars=['GBM_Prediction', 'TF_Prediction', 'Torch_Prediction'],
    var_name='Model',
    value_name='Genre'
)

# Clean up the Model names for the legend (remove the '_Prediction' suffix)
df_melted['Model'] = df_melted['Model'].str.replace('_Prediction', '')

# 3. Set the visual style
plt.figure(figsize=(14, 8))
sns.set_theme(style="whitegrid")

# 4. Create the grouped bar chart
# x: Genre, hue: Model (this creates the 3 bars side-by-side)
ax = sns.countplot(
    data=df_melted,
    x='Genre',
    hue='Model',
    palette=['#5b8cff', '#ff6b6b', '#51cf66'], # Blue for GBM, Red for TF, Green for Torch
    order=sorted(df_melted['Genre'].dropna().unique()) # Ensure genres are in alphabetical order
)

# 5. Add labels and title
plt.title('Genre Prediction Frequency: GBM vs. TensorFlow vs. PyTorch', fontsize=18, pad=20)
plt.xlabel('Genre', fontsize=14, labelpad=10)
plt.ylabel('Frequency (Count)', fontsize=14, labelpad=10)
plt.xticks(rotation=45) # Rotate genre names for better readability
plt.legend(title='Model Type', fontsize=12)

# 6. Add value labels on top of bars (optional but helpful)
for p in ax.patches:
    if p.get_height() > 0:
        ax.annotate(f'{int(p.get_height())}',
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center',
                    xytext=(0, 9),
                    textcoords='offset points',
                    fontsize=9,
                    color='#444')

# 7. Save and show
plt.tight_layout()
plt.savefig('genre_frequency_comparison.png', dpi=300)
print("✅ Diagram created and saved as 'genre_frequency_comparison.png'")
plt.show()