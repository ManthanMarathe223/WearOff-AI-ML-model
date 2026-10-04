import os
import zipfile
import pandas as pd
import numpy as np

DATASET_PATH = r"C:\COPS Dataset\Data"
OUTPUT_DIR = r"./processed_data"

def extract_features_for_patient(patient_id):
    print(f"=== Extracting Sensor Features for {patient_id} ===")
    
    # 1. Load the master label table we created in step 1
    labels_df = pd.read_parquet(os.path.join(OUTPUT_DIR, "master_labels.parquet"))
    
    # 2. Filter for just this patient and drop rows where wearable data is missing
    patient_df = labels_df[(labels_df['ID'] == patient_id) & (labels_df['WearableDataLeftZIP'].notna())].copy()
    print(f"Found {len(patient_df)} hourly files to process for {patient_id}.")
    
    feature_rows = []
    
    # 3. Iterate through every hour for this patient
    for index, row in patient_df.iterrows():
        zip_filename = row['WearableDataLeftZIP']
        day = row['Day']
        
        # Construct the exact path to the zip file
        zip_path = os.path.join(DATASET_PATH, patient_id, patient_id, "Accelerometry", zip_filename)
        
        if not os.path.exists(zip_path):
            continue
            
        try:
            with zipfile.ZipFile(zip_path, 'r') as z:
                # Get the CSV name inside the zip (usually same name but .csv)
                csv_filename = z.namelist()[0]
                
                with z.open(csv_filename) as f:
                    # Read the 100 Hz sensor data! (Remember the semicolon separator)
                    sensor_df = pd.read_csv(f, sep=';', usecols=['X', 'Y', 'Z'])
                    
                    # --- FEATURE ENGINEERING ---
                    # Instead of millions of raw 100Hz rows, we extract statistics for this hour
                    features = {
                        'ID': patient_id,
                        'Day': day,
                        'Time': row['Time'],
                        
                        # Statistical Features (X axis)
                        'X_mean': sensor_df['X'].mean(),
                        'X_std': sensor_df['X'].std(),
                        'X_max': sensor_df['X'].max(),
                        'X_min': sensor_df['X'].min(),
                        
                        # Statistical Features (Y axis)
                        'Y_mean': sensor_df['Y'].mean(),
                        'Y_std': sensor_df['Y'].std(),
                        
                        # Statistical Features (Z axis)
                        'Z_mean': sensor_df['Z'].mean(),
                        'Z_std': sensor_df['Z'].std(),
                        
                        # Movement Intensity (Magnitude)
                        'Magnitude_mean': np.sqrt(sensor_df['X']**2 + sensor_df['Y']**2 + sensor_df['Z']**2).mean(),
                        'Magnitude_std': np.sqrt(sensor_df['X']**2 + sensor_df['Y']**2 + sensor_df['Z']**2).std()
                    }
                    feature_rows.append(features)
                    
        except Exception as e:
            print(f"Error reading {zip_filename}: {e}")

    # 4. Create a DataFrame from our new features
    features_df = pd.DataFrame(feature_rows)
    
    # 5. MERGE: Join our new sensor features with the target labels (Symptoms)
    final_dataset = pd.merge(patient_df, features_df, on=['ID', 'Day', 'Time'], how='inner')
    
    # 6. Save the final ML-ready dataset for this patient
    out_file = os.path.join(OUTPUT_DIR, f"{patient_id}_ML_dataset.parquet")
    final_dataset.to_parquet(out_file, index=False)
    
    print("\n--- Pipeline Success! ---")
    print(f"Processed {len(final_dataset)} hourly windows.")
    print(f"Features Extracted: {list(features_df.columns)}")
    print(f"Saved to: {out_file}")
    
    return final_dataset

if __name__ == "__main__":
    # Test on just one patient to ensure it works before running on all 10
    df = extract_features_for_patient("COPS-1")
    print("\nSample Data (First 2 Rows):")
    print(df[['Time', 'KinesiaScore', 'X_std', 'Y_std', 'Z_std', 'Magnitude_mean']].head(2))