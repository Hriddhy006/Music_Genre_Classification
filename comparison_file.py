import pandas as pd

# 1. Load the prediction files
gbm_df = pd.read_csv('fma_predictions_gbm.csv')
tf_df = pd.read_csv('fma_predictions_tf.csv')
torch_df = pd.read_csv('fma_predictions_torch.csv')

# 2. Extract and rename prediction columns
gbm_subset = gbm_df[['file_name', 'predicted_genre']].rename(columns={'predicted_genre': 'GBM_Prediction'})
tf_subset = tf_df[['file_name', 'predicted_genre']].rename(columns={'predicted_genre': 'TF_Prediction'})
torch_subset = torch_df[['file_name', 'predicted_genre']].rename(columns={'predicted_genre': 'Torch_Prediction'})

# 3. Merge all three into one table (Outer join ensures no files are lost)
comparison_table = pd.merge(gbm_subset, tf_subset, on='file_name', how='outer')
comparison_table = pd.merge(comparison_table, torch_subset, on='file_name', how='outer')

# 4. Save the full 8,000-row table
comparison_table.to_csv('model_comparison_full_8000.csv', index=False)

print(f"✅ Comparison complete! Total files processed: {len(comparison_table)}")