import os
import zipfile
import pandas as pd

# Let's point to the root Data folder to find the clinical/medication files
DATASET_PATH = r"C:\COPS Dataset\Data" 

print("=== COPS-X DEEP DIVE ===")

# 1. Look for labels (Medication/Symptoms/Clinical)
print("\n--- Searching for Metadata and Labels ---")
for root, dirs, files in os.walk(DATASET_PATH):
    # Skip the Accelerometry folders so we don't print thousands of zips again
    if "Accelerometry" in root:
        continue 
        
    for f in files:
        file_path = os.path.join(root, f)
        print(f"📄 Found: {file_path}")
        
        # Read the first few rows if it's a tabular file
        try:
            if f.endswith('.csv'):
                df = pd.read_csv(file_path, nrows=2)
                print(f"   Columns: {list(df.columns)}")
            elif f.endswith('.xlsx'):
                df = pd.read_excel(file_path, nrows=2)
                print(f"   Columns: {list(df.columns)}")
            elif f.endswith('.txt') or f.endswith('.tsv'):
                df = pd.read_csv(file_path, sep='\t', nrows=2)
                print(f"   Columns: {list(df.columns)}")
        except Exception as e:
            print(f"   [Error reading {f}: {e}]")

# 2. Peek inside ONE zip file to see the accelerometer schema
print("\n--- Peeking inside an Accelerometry ZIP ---")
sample_zip = r"C:\COPS Dataset\Data\COPS-1\COPS-1\Accelerometry\COPS-1_Day0_14h-15h_leftWrist.zip"

try:
    with zipfile.ZipFile(sample_zip, 'r') as z:
        # Get the first file inside the zip
        csv_filename = z.namelist()[0]
        print(f"File inside zip: {csv_filename}")
        
        with z.open(csv_filename) as f:
            df = pd.read_csv(f, nrows=3)
            print(f"Columns: {list(df.columns)}")
            print(f"Sample Row 1: {df.iloc[0].to_dict()}")
except Exception as e:
    print(f"Could not open the zip file: {e}")