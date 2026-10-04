import os
import pandas as pd

# The root directory of the dataset
DATASET_PATH = r"C:\COPS Dataset\Data"
OUTPUT_DIR = r"./processed_data"

def build_master_label_table(base_path):
    print("=== Extracting Symptom Diaries & Medication Logs ===")
    
    all_diaries = []
    
    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Find all patient folders (e.g., COPS-1, COPS-2)
    patients = [d for d in os.listdir(base_path) if d.startswith("COPS-") and os.path.isdir(os.path.join(base_path, d))]
    print(f"Found {len(patients)} patient folders.")
    
    for patient_id in patients:
        # The path to the specific patient's diary
        # Note: The folder structure has a duplicated folder name, e.g., COPS-1/COPS-1/
        diary_path = os.path.join(base_path, patient_id, patient_id, f"{patient_id}_symptomdiary.csv")
        
        if not os.path.exists(diary_path):
            print(f"⚠️ Warning: Diary not found for {patient_id}")
            continue
            
        try:
            # Note the sep=';' which we discovered from your context run!
            df = pd.read_csv(diary_path, sep=';')
            
            # Standardize columns: Some patients don't have Dosage_3. Let's ensure they all do.
            if 'Dosage_3' not in df.columns:
                df['Dosage_3'] = pd.NA
                
            all_diaries.append(df)
            
        except Exception as e:
            print(f"Error processing {patient_id}: {e}")
            
    if not all_diaries:
        print("No diaries successfully loaded. Exiting.")
        return
        
    # Combine all patients into one massive dataframe
    master_df = pd.concat(all_diaries, ignore_index=True)
    
    # Display information about our master label table
    print("\n--- Master Table Overview ---")
    print(master_df.info())
    print("\nTarget Value Counts (KinesiaScore):")
    print(master_df['KinesiaScore'].value_counts(dropna=False))
    
    # Save as Parquet for fast loading later
    output_file = os.path.join(OUTPUT_DIR, "master_labels.parquet")
    master_df.to_parquet(output_file, index=False)
    print(f"\n✅ Successfully saved master target labels to: {output_file}")

if __name__ == "__main__":
    build_master_label_table(DATASET_PATH)