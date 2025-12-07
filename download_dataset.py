"""
Quick script to download COVID-19 Radiography Database
Requires Kaggle API credentials to be set up
"""

import os
import sys
from pathlib import Path

print("="*80)
print("COVID-19 RADIOGRAPHY DATABASE DOWNLOADER")
print("="*80)

# Check Kaggle credentials
kaggle_json = Path.home() / '.kaggle' / 'kaggle.json'
if not kaggle_json.exists():
    print("\n[ERROR] Kaggle API credentials not found!")
    print("\nTo set up Kaggle API:")
    print("1. Go to: https://www.kaggle.com/settings/account")
    print("2. Click 'Create New API Token'")
    print("3. Save kaggle.json to:", kaggle_json.parent)
    print("\nAlternatively, download manually from:")
    print("https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database")
    sys.exit(1)

print("[OK] Kaggle credentials found")

# Create data directory
data_dir = Path('./data')
data_dir.mkdir(exist_ok=True)

# Download dataset
print("\n[Step 1/2] Downloading dataset (this may take several minutes)...")
print("Dataset size: ~1.2 GB")

try:
    os.system('kaggle datasets download -d tawsifurrahman/covid19-radiography-database -p ./data')
    print("[OK] Download complete!")
except Exception as e:
    print(f"[ERROR] Download failed: {e}")
    sys.exit(1)

# Extract dataset
print("\n[Step 2/2] Extracting dataset...")
zip_file = data_dir / 'covid19-radiography-database.zip'

if zip_file.exists():
    try:
        import zipfile
        with zipfile.ZipFile(zip_file, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        print("[OK] Extraction complete!")

        # Clean up zip file
        zip_file.unlink()
        print("[OK] Cleaned up zip file")

        # Verify extraction
        dataset_dir = data_dir / 'COVID-19_Radiography_Dataset'
        if dataset_dir.exists():
            print(f"\n[SUCCESS] Dataset ready at: {dataset_dir.absolute()}")
            print("\nYou can now run:")
            print("  python lung_disease_train_full.py")
        else:
            print(f"\n[WARNING] Expected directory not found: {dataset_dir}")
            print("Check the extracted files in:", data_dir.absolute())

    except Exception as e:
        print(f"[ERROR] Extraction failed: {e}")
        sys.exit(1)
else:
    print(f"[ERROR] Downloaded file not found: {zip_file}")
    sys.exit(1)

print("\n" + "="*80)
