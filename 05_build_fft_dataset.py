import os
import zipfile
import pandas as pd
import numpy as np
from scipy.fft import rfft, rfftfreq

DATASET_PATH = r"C:\COPS Dataset\Data"
OUTPUT_DIR = r"./processed_data"

def build_fft_dataset():
    print("=== Building Forecasting Dataset with FFT Tremor Energy ===")
    labels_df = pd.read_parquet(os.path.join(OUTPUT_DIR, "master_labels.parquet"))
    unzipped_patients = [d for d in os.listdir(DATASET_PATH) if d.startswith("COPS-") and os.path.isdir(os.path.join(DATASET_PATH, d))]
    
    all_patient_features = []
    
    for patient_id in unzipped_patients:
        print(f"Processing FFT for {patient_id}...")
        patient_df = labels_df[(labels_df['ID'] == patient_id) & (labels_df['WearableDataLeftZIP'].notna())].copy()
        patient_df = patient_df.sort_values(by=['Day', 'Time']).reset_index(drop=True)
        
        feature_rows = []
        last_dose_hour = None
        
        for index, row in patient_df.iterrows():
            try:
                absolute_hour = (int(str(row['Day']).split()[0]) * 24) + int(str(row['Time']).split()[0])
            except:
                continue
                
            if pd.notna(row['Dosage_1']) or pd.notna(row['Dosage']):
                last_dose_hour = absolute_hour
            hours_since_dose = absolute_hour - last_dose_hour if last_dose_hour is not None else -1
            
            zip_filename = row['WearableDataLeftZIP']
            zip_path = os.path.join(DATASET_PATH, patient_id, patient_id, "Accelerometry", zip_filename)
            
            if not os.path.exists(zip_path):
                continue
                
            try:
                with zipfile.ZipFile(zip_path, 'r') as z:
                    csv_filename = z.namelist()[0]
                    with z.open(csv_filename) as f:
                        sensor_df = pd.read_csv(f, sep=';', usecols=['X', 'Y', 'Z'])
                        
                        # --- FFT TREMOR EXTRACTION ---
                        # Extract the 3.5 to 7.5 Hz energy band for the X axis
                        n = len(sensor_df['X'])
                        yf_X = np.abs(rfft(sensor_df['X'].values))
                        xf_X = rfftfreq(n, 1/100) # 100 Hz sampling
                        tremor_mask = (xf_X >= 3.5) & (xf_X <= 7.5)
                        tremor_energy_X = np.mean(yf_X[tremor_mask]) if np.any(tremor_mask) else 0.0
                        
                        features = {
                            'ID': patient_id,
                            'Day': row['Day'],
                            'Time': row['Time'],
                            'Hours_Since_Dose': hours_since_dose,
                            'X_std': sensor_df['X'].std(),
                            'Tremor_Energy_X': tremor_energy_X,
                            'Current_Kinesia': row['KinesiaScore']
                        }
                        feature_rows.append(features)
            except Exception:
                pass 
                
        if not feature_rows:
            continue
            
        features_df = pd.DataFrame(feature_rows)
        features_df['Target_Next_Hour_Kinesia'] = features_df['Current_Kinesia'].shift(-1)
        all_patient_features.append(features_df)
        
    final_ml_df = pd.concat(all_patient_features, ignore_index=True)
    final_ml_df = final_ml_df.dropna(subset=['Target_Next_Hour_Kinesia'])
    
    out_file = os.path.join(OUTPUT_DIR, "final_ML_FFT_dataset.parquet")
    final_ml_df.to_parquet(out_file, index=False)
    print("\n✅ FFT Dataset Completed! Saved to 'final_ML_FFT_dataset.parquet'")

if __name__ == "__main__":
    build_fft_dataset()