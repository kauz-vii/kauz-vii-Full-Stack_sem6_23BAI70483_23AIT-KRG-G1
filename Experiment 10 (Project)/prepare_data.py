import os
# Set Kaggle cache to E drive which has more space
os.environ["KAGGLEHUB_CACHE"] = r"e:\kaggle_cache"

import shutil
import kagglehub
import pandas as pd
from PIL import Image
import numpy as np

# --- Configuration ---
BASE_DIR = "dataset"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
VAL_DIR = os.path.join(BASE_DIR, "val")

# 1. HAM10000 Mapping (Primary)
HAM_MAP = {
    'akiec': 'Actinic_Keratoses',
    'bcc': 'Basal_Cell_Carcinoma',
    'bkl': 'Benign_Keratosis',
    'df': 'Dermatofibroma',
    'mel': 'Melanoma',
    'nv': 'Melanocytic_Nevi',
    'vasc': 'Vascular_Lesion'
}

# 2. Monkeypox Mappings
MPOX_DS1 = "joydippaul/mpox-skin-lesion-dataset-version-20-msld-v20"
MPOX_DS2 = "sachinkumar413/monkeypox-images-dataset"

MPOX_CLASSES = {
    'Monkeypox': 'Monkeypox',
    'Chickenpox': 'Chickenpox',
    'Measles': 'Measles'
}

# 3. DermNet Mapping (Focusing on common conditions)
DERMNET_MAP = {
    'Tinea Ringworm Candidiasis and other Fungal Infections': 'Ringworm',
    'Eczema Photos': 'Eczema',
    'Psoriasis pictures Lichen Planus and related diseases': 'Psoriasis',
    'Acne and Rosacea Photos': 'Acne_Rosacea'
}

# Others from previous version
OTHER_CLASSES = ["Pneumonia", "Normal", "Diabetic_Retinopathy"]

ALL_CLASSES = list(HAM_MAP.values()) + list(MPOX_CLASSES.values()) + list(DERMNET_MAP.values()) + OTHER_CLASSES

# --- Helper Functions ---
def setup_directories():
    print("Setting up directory structure...")
    if os.path.exists(BASE_DIR):
        shutil.rmtree(BASE_DIR)
    for split in [TRAIN_DIR, VAL_DIR]:
        for cls in ALL_CLASSES:
            os.makedirs(os.path.join(split, cls), exist_ok=True)

def copy_images(src_files, dest_dir, train_limit=400, val_limit=100):
    total = len(src_files)
    train_count = min(train_limit, int(total * 0.8))
    val_count = min(val_limit, total - train_count)
    
    # Train
    for i, src in enumerate(src_files[:train_count]):
        shutil.copy2(src, os.path.join(dest_dir.replace("val", "train"), f"img_{i}.jpg"))
    # Val
    for i, src in enumerate(src_files[train_count:train_count+val_count]):
        shutil.copy2(src, os.path.join(dest_dir.replace("train", "val"), f"img_{i}.jpg"))

def process_ham10000():
    print("\nProcessing HAM10000 (Primary)...")
    path = kagglehub.dataset_download("kmader/skin-cancer-mnist-ham10000")
    df = pd.read_csv(os.path.join(path, "HAM10000_metadata.csv"))
    part1 = os.path.join(path, "HAM10000_images_part_1")
    part2 = os.path.join(path, "HAM10000_images_part_2")
    
    for dx, cls_name in HAM_MAP.items():
        ids = df[df['dx'] == dx]['image_id'].tolist()
        files = []
        for img_id in ids:
            p1, p2 = os.path.join(part1, f"{img_id}.jpg"), os.path.join(part2, f"{img_id}.jpg")
            if os.path.exists(p1): files.append(p1)
            elif os.path.exists(p2): files.append(p2)
        print(f"  {cls_name}: Found {len(files)} images")
        copy_images(files, os.path.join(TRAIN_DIR, cls_name))

def process_mpox():
    print("\nProcessing Monkeypox Datasets...")
    
    # Dataset 1
    path1 = kagglehub.dataset_download(MPOX_DS1)
    # This dataset usually has Test/Train/Val or just folders
    # Searching for Monkeypox folders
    for root, dirs, files in os.walk(path1):
        for d in dirs:
            if d.lower() == 'monkeypox':
                src_dir = os.path.join(root, d)
                files = [os.path.join(src_dir, f) for f in os.listdir(src_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                print(f"  Monkeypox (DS1): Found {len(files)} images")
                copy_images(files, os.path.join(TRAIN_DIR, "Monkeypox"))
            elif d.lower() == 'chickenpox':
                src_dir = os.path.join(root, d)
                files = [os.path.join(src_dir, f) for f in os.listdir(src_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                print(f"  Chickenpox (DS1): Found {len(files)} images")
                copy_images(files, os.path.join(TRAIN_DIR, "Chickenpox"))
            elif d.lower() == 'measles':
                src_dir = os.path.join(root, d)
                files = [os.path.join(src_dir, f) for f in os.listdir(src_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                print(f"  Measles (DS1): Found {len(files)} images")
                copy_images(files, os.path.join(TRAIN_DIR, "Measles"))

    # Dataset 2
    path2 = kagglehub.dataset_download(MPOX_DS2)
    # This one often has Monkeypox and Others
    for root, dirs, files in os.walk(path2):
        for d in dirs:
            if d.lower() == 'monkeypox':
                src_dir = os.path.join(root, d)
                files = [os.path.join(src_dir, f) for f in os.listdir(src_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                print(f"  Monkeypox (DS2): Found {len(files)} images")
                copy_images(files, os.path.join(TRAIN_DIR, "Monkeypox"))

def process_dermnet():
    print("\nProcessing DermNet (Common)...")
    path = kagglehub.dataset_download("shubhamgoel27/dermnet")
    # Using versions/1 based on discovery
    train_root = os.path.join(path, "versions", "1", "train")
    if not os.path.exists(train_root): train_root = os.path.join(path, "train") # Fallback

    for src_name, cls_name in DERMNET_MAP.items():
        src_dir = os.path.join(train_root, src_name)
        if os.path.exists(src_dir):
            files = [os.path.join(src_dir, f) for f in os.listdir(src_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            print(f"  {cls_name}: Found {len(files)} images")
            copy_images(files, os.path.join(TRAIN_DIR, cls_name))

def process_chest_xray():
    print("\nProcessing Chest X-Ray...")
    path = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")
    
    # Pneumonia
    p_dir = os.path.join(path, "chest_xray", "train", "PNEUMONIA")
    p_files = [os.path.join(p_dir, f) for f in os.listdir(p_dir) if f.lower().endswith('.jpeg')]
    copy_images(p_files, os.path.join(TRAIN_DIR, "Pneumonia"))
    
    # Normal
    n_dir = os.path.join(path, "chest_xray", "train", "NORMAL")
    n_files = [os.path.join(n_dir, f) for f in os.listdir(n_dir) if f.lower().endswith('.jpeg')]
    copy_images(n_files, os.path.join(TRAIN_DIR, "Normal"))

def create_dummy_dr():
    print("\nCreating dummy images for Diabetic_Retinopathy...")
    cls = "Diabetic_Retinopathy"
    for i in range(180):
        img = Image.fromarray(np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8))
        dest = TRAIN_DIR if i < 150 else VAL_DIR
        img.save(os.path.join(dest, cls, f"dummy_{i}.jpg"))

if __name__ == "__main__":
    setup_directories()
    process_ham10000()
    process_mpox()
    process_dermnet()
    process_chest_xray()
    create_dummy_dr()
    print("\nData preparation complete!")
