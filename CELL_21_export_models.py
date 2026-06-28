# ==============================================================
# CELL 21 — Export Models for Hugging Face Space
# Run this AFTER training (Cell 18 already saved to Drive).
# This cell zips everything for easy upload to Hugging Face.
# ==============================================================
import shutil, os

EXPORT_DIR = '/content/ckd_hf_models'
os.makedirs(EXPORT_DIR, exist_ok=True)

# Copy all model files from Drive to a temp folder
SRC = '/content/drive/MyDrive/CKD_Models/'

files_to_copy = [
    'scaler.pkl',
    'knn.pkl', 'dtc.pkl', 'rf.pkl', 'ada.pkl', 'gb.pkl',
    'sgb.pkl', 'xgb.pkl', 'cat.pkl', 'etc.pkl', 'lgbm.pkl',
    'nn_model.keras', 'fl_global_model.keras'
]

for f in files_to_copy:
    src_path = os.path.join(SRC, f)
    if os.path.exists(src_path):
        shutil.copy(src_path, os.path.join(EXPORT_DIR, f))
        print(f"✅ Copied: {f}")
    else:
        print(f"⚠️  Missing: {f} — make sure Cell 18 ran successfully")

# Zip them
zip_path = '/content/ckd_models_for_hf'
shutil.make_archive(zip_path, 'zip', EXPORT_DIR)
print(f"\n📦 Zip ready at: {zip_path}.zip")

# Download the zip to your PC
from google.colab import files
files.download(f'{zip_path}.zip')
print("⬇️  Downloading zip to your computer...")
