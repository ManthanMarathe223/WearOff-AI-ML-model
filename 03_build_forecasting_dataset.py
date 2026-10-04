import os
import zipfile
import pandas as pd
import numpy as np

DATASET_PATH = r"C:\COPS Dataset\Data"
OUTPUT_DIR = r"./processed_data"

def build_final_ml_dataset():
    print("=== Building 60-Minute Forecasting Dataset ===")
    
    # Load master labels
    labels_df = pd.read_parquet(os.path.join(OUTPUT_DIR, "master_labels.parquet"))
    
    # Identify available unzipped patient folders (COPS-1 to COPS-10)
    unzipped_patients = [d for d in os.listdir(DATASET_PATH) 
                         if d.startswith("COPS-") and 
                         os.path.isdir(os.path.join(DATASET_PATH, d))]
    
    all_patient_features = []
    
    for patient_id in unzipped_patients:
        print(f"Processing {patient_id}...")
        patient_df = labels_df[(labels_df['ID'] == patient_id) & (labels_df['WearableDataLeftZIP'].notna())].copy()
        
        # Ensure chronological order for time-shifting
        patient_df = patient_df.sort_values(by=['Day', 'Time']).reset_index(drop=True)
        
        feature_rows = []
        for index, row in patient_df.iterrows():
            zip_filename = row['WearableDataLeftZIP']
            zip_path = os.path.join(DATASET_PATH, patient_id, patient_id, "Accelerometry", zip_filename)
            
            if not os.path.exists(zip_path):
                continue
                
            try:
                with zipfile.ZipFile(zip_path, 'r') as z:
                    csv_filename = z.namelist()[0]
                    with z.open(csv_filename) as f:
                        sensor_df = pd.read_csv(f, sep=';', usecols=['X', 'Y', 'Z'])
                        
                        features = {
                            'ID': patient_id,
                            'Day': row['Day'],
                            'Time': row['Time'],
                            'X_std': sensor_df['X'].std(),
                            'Y_std': sensor_df['Y'].std(),
                            'Z_std': sensor_df['Z'].std(),
                            'Magnitude_mean': np.sqrt(sensor_df['X']**2 + sensor_df['Y']**2 + sensor_df['Z']**2).mean(),
                            'Current_Kinesia': row['KinesiaScore']
                        }
                        feature_rows.append(features)
            except Exception:
                pass # Skip broken or missing zips
                
        if not feature_rows:
            continue
            
        features_df = pd.DataFrame(feature_rows)
        
        # --- CREATING THE FORECASTING TARGET ---
        # Shift the target column up by 1 row to represent the NEXT hour's condition
        features_df['Target_Next_Hour_Kinesia'] = features_df['Current_Kinesia'].shift(-1)
        
        all_patient_features.append(features_df)
        
    # Combine all 10 patients
    final_ml_df = pd.concat(all_patient_features, ignore_index=True)
    
    # Drop rows where we don't know the future state (NaNs from shifting or missing diary entries)
    final_ml_df = final_ml_df.dropna(subset=['Target_Next_Hour_Kinesia'])
    
    # Save the final dataset
    out_file = os.path.join(OUTPUT_DIR, "final_ML_forecasting_dataset.parquet")
    final_ml_df.to_parquet(out_file, index=False)
    
    print("\n✅ Forecasting Dataset Completed!")
    print(f"Total Training Samples (Hourly Windows): {len(final_ml_df)}")
    print(f"Patients Included: {final_ml_df['ID'].nunique()}")
    print("\nFeature Matrix Ready for Member 2:")
    print(final_ml_df.head(3))

if __name__ == "__main__":
    build_final_ml_dataset()