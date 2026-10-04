import os
import zipfile
import pandas as pd
import numpy as np

DATASET_PATH = r"C:\COPS Dataset\Data"
OUTPUT_DIR = r"./processed_data"

def build_final_ml_dataset_v2():
    print("=== Building Forecasting Dataset with Medication Dynamics ===")
    
    labels_df = pd.read_parquet(os.path.join(OUTPUT_DIR, "master_labels.parquet"))
    
    unzipped_patients = [d for d in os.listdir(DATASET_PATH) 
                         if d.startswith("COPS-") and 
                         os.path.isdir(os.path.join(DATASET_PATH, d))]
    
    all_patient_features = []
    
    for patient_id in unzipped_patients:
        print(f"Processing {patient_id}...")
        patient_df = labels_df[(labels_df['ID'] == patient_id) & (labels_df['WearableDataLeftZIP'].notna())].copy()
        
        # We must sort chronologically to track the rolling medication window
        patient_df = patient_df.sort_values(by=['Day', 'Time']).reset_index(drop=True)
        
        feature_rows = []
        last_dose_hour = None  # Reset the medication tracker for each new patient
        
        for index, row in patient_df.iterrows():
            # 1. Convert string timestamps into a continuous hour counter
            try:
                day_num = int(str(row['Day']).split()[0])
                time_num = int(str(row['Time']).split()[0])
                absolute_hour = (day_num * 24) + time_num
            except Exception as e:
                print(f"Time parsing error on {patient_id}: {e}")
                continue
            
            # 2. Check if a dose was taken during this hour
            # We check both Dosage_1 and Dosage because the schema varied slightly between patients
            if pd.notna(row['Dosage_1']) or pd.notna(row['Dosage']):
                last_dose_hour = absolute_hour
                
            # 3. Calculate hours since the last dose (-1 means no dose recorded yet on this timeline)
            if last_dose_hour is not None:
                hours_since_dose = absolute_hour - last_dose_hour
            else:
                hours_since_dose = -1
                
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
                            'Absolute_Hour': absolute_hour,
                            'Hours_Since_Dose': hours_since_dose,
                            'X_std': sensor_df['X'].std(),
                            'Y_std': sensor_df['Y'].std(),
                            'Z_std': sensor_df['Z'].std(),
                            'Magnitude_mean': np.sqrt(sensor_df['X']**2 + sensor_df['Y']**2 + sensor_df['Z']**2).mean(),
                            'Current_Kinesia': row['KinesiaScore']
                        }
                        feature_rows.append(features)
            except Exception:
                pass 
                
        if not feature_rows:
            continue
            
        features_df = pd.DataFrame(feature_rows)
        
        # 4. Shift the target column up by 1 row to represent the NEXT hour's condition
        features_df['Target_Next_Hour_Kinesia'] = features_df['Current_Kinesia'].shift(-1)
        
        all_patient_features.append(features_df)
        
    final_ml_df = pd.concat(all_patient_features, ignore_index=True)
    final_ml_df = final_ml_df.dropna(subset=['Target_Next_Hour_Kinesia'])
    
    out_file = os.path.join(OUTPUT_DIR, "final_ML_forecasting_dataset.parquet")
    final_ml_df.to_parquet(out_file, index=False)
    
    print("\n✅ Forecasting Dataset Updated with Medication Timeline!")
    print(final_ml_df[['ID', 'Time', 'Hours_Since_Dose', 'Current_Kinesia', 'Target_Next_Hour_Kinesia']].head(5))

if __name__ == "__main__":
    build_final_ml_dataset_v2()