import os
import zipfile
import shutil
import pandas as pd
import numpy as np
from scipy.fft import rfft, rfftfreq

DATASET_PATH = r"C:\COPS Dataset\Data"
OUTPUT_DIR = r"./processed_data"
TEMP_DIR = r"./temp_patient_unzip"

def extract_fft_energy(signal, sample_rate=100, low_freq=3.5, high_freq=7.5):
    """Helper function to extract tremor frequency band energy."""
    n = len(signal)
    if n == 0:
        return 0.0
    yf = np.abs(rfft(signal.values))
    xf = rfftfreq(n, 1 / sample_rate)
    mask = (xf >= low_freq) & (xf <= high_freq)
    return np.mean(yf[mask]) if np.any(mask) else 0.0

def process_patient(patient_id, base_path, labels_df):
    """Extracts features for a single patient folder."""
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
        
        # Smart path resolution: Check both single and double nested structures
        path_a = os.path.join(base_path, patient_id, "Accelerometry", zip_filename)
        path_b = os.path.join(base_path, patient_id, patient_id, "Accelerometry", zip_filename)
        
        if os.path.exists(path_b):
            zip_path = path_b
        elif os.path.exists(path_a):
            zip_path = path_a
        else:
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
                        'Hours_Since_Dose': hours_since_dose,
                        # 3D Variance
                        'X_std': sensor_df['X'].std(),
                        'Y_std': sensor_df['Y'].std(),
                        'Z_std': sensor_df['Z'].std(),
                        # Magnitude
                        'Magnitude_mean': np.sqrt(sensor_df['X']**2 + sensor_df['Y']**2 + sensor_df['Z']**2).mean(),
                        # 3D FFT Tremor Energy (3.5 - 7.5 Hz)
                        'Tremor_Energy_X': extract_fft_energy(sensor_df['X']),
                        'Tremor_Energy_Y': extract_fft_energy(sensor_df['Y']),
                        'Tremor_Energy_Z': extract_fft_energy(sensor_df['Z']),
                        'Current_Kinesia': row['KinesiaScore']
                    }
                    feature_rows.append(features)
        except Exception:
            pass 
            
    if not feature_rows:
        return pd.DataFrame()
        
    features_df = pd.DataFrame(feature_rows)
    features_df['Target_Next_Hour_Kinesia'] = features_df['Current_Kinesia'].shift(-1)
    return features_df.dropna(subset=['Target_Next_Hour_Kinesia'])

def build_full_dataset():
    print("=== Running Full 66-Patient Batch Pipeline ===")
    labels_df = pd.read_parquet(os.path.join(OUTPUT_DIR, "master_labels.parquet"))
    
    # Get all patients (both unzipped folders and zipped archives)
    all_items = os.listdir(DATASET_PATH)
    patient_ids = sorted(list(set([f.split('.')[0] for f in all_items if f.startswith("COPS-")])))
    
    all_features = []
    
    os.makedirs(TEMP_DIR, exist_ok=True)
    
    for patient_id in patient_ids:
        folder_path = os.path.join(DATASET_PATH, patient_id)
        zip_path = os.path.join(DATASET_PATH, f"{patient_id}.zip")
        
        # Check if already unzipped
        if os.path.isdir(folder_path):
            print(f"[{patient_id}] Processing directly from folder...")
            df = process_patient(patient_id, DATASET_PATH, labels_df)
        
        # Otherwise, we must "breathe": unzip, process, delete
        elif os.path.isfile(zip_path):
            print(f"[{patient_id}] Unzipping to temp, processing, and cleaning up...")
            try:
                with zipfile.ZipFile(zip_path, 'r') as outer_zip:
                    outer_zip.extractall(TEMP_DIR)
                
                df = process_patient(patient_id, TEMP_DIR, labels_df)
                
            finally:
                # The "Exhale": Delete the temp folder to save space
                if os.path.exists(TEMP_DIR):
                    for item in os.listdir(TEMP_DIR):
                        shutil.rmtree(os.path.join(TEMP_DIR, item), ignore_errors=True)
        else:
            continue
            
        if not df.empty:
            all_features.append(df)
            
    if all_features:
        final_ml_df = pd.concat(all_features, ignore_index=True)
        out_file = os.path.join(OUTPUT_DIR, "FINAL_66_Patient_Dataset.parquet")
        final_ml_df.to_parquet(out_file, index=False)
        
        print("\n✅ Full Dataset Extraction Complete!")
        print(f"Total Predictive Windows: {len(final_ml_df)}")
        print(f"Total Patients: {final_ml_df['ID'].nunique()}")
        print(f"Saved to: {out_file}")
    else:
        print("No features extracted.")

if __name__ == "__main__":
    build_full_dataset()