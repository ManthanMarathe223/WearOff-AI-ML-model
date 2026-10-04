import os
import zipfile
import pandas as pd

DATASET_PATH = r"C:\COPS Dataset\Data"
OUTPUT_DIR = r"./processed_data"

def rebuild_all_labels():
    print("=== Rebuilding Master Labels for ALL 66 Patients ===")
    all_diaries = []
    
    all_items = os.listdir(DATASET_PATH)
    patient_ids = sorted(list(set([f.split('.')[0] for f in all_items if f.startswith("COPS-")])))
    
    for patient_id in patient_ids:
        folder_path = os.path.join(DATASET_PATH, patient_id, patient_id, f"{patient_id}_symptomdiary.csv")
        zip_path = os.path.join(DATASET_PATH, f"{patient_id}.zip")
        
        try:
            # 1. Check if the folder is already unzipped (COPS-1 to 10)
            if os.path.exists(folder_path):
                df = pd.read_csv(folder_path, sep=';')
                if 'Dosage_3' not in df.columns:
                    df['Dosage_3'] = pd.NA
                all_diaries.append(df)
            
            # 2. If it's zipped (COPS-11 to 66), extract the CSV directly from the zip without unpacking everything
            elif os.path.exists(zip_path):
                with zipfile.ZipFile(zip_path, 'r') as z:
                    diary_filename = [f for f in z.namelist() if f.endswith(f"{patient_id}_symptomdiary.csv")]
                    if diary_filename:
                        with z.open(diary_filename[0]) as f:
                            df = pd.read_csv(f, sep=';')
                            if 'Dosage_3' not in df.columns:
                                df['Dosage_3'] = pd.NA
                            all_diaries.append(df)
        except Exception as e:
            print(f"Error reading labels for {patient_id}: {e}")
            
    if all_diaries:
        master_df = pd.concat(all_diaries, ignore_index=True)
        out_file = os.path.join(OUTPUT_DIR, "master_labels.parquet")
        master_df.to_parquet(out_file, index=False)
        print(f"\n✅ Master Labels Rebuilt! Total Rows: {len(master_df)}")
        print(f"Total Patients in Blueprint: {master_df['ID'].nunique()}")
    else:
        print("Failed to find any diaries.")

if __name__ == "__main__":
    rebuild_all_labels()