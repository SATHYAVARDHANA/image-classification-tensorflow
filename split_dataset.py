import os, shutil, random
from tqdm import tqdm

# Set paths (Windows style)
SRC_DIR = r"D:\Downloads\archive"
DEST_DIR = r"D:\Downloads\waste_dataset"
split_ratio = [0.7, 0.2, 0.1]  # train, val, test
random.seed(42)

# Map old folder names to your target classes
CATEGORY_MAP = {
    "cardboard": "paper",  # merge cardboard → paper
    "glass": "glass",
    "metal": "metal",
    "paper": "paper",
    "plastic": "plastic",
    "trash": "non_recyclable"
}

# Create destination directories
for split in ["train", "val", "test"]:
    for cls in set(CATEGORY_MAP.values()):
        os.makedirs(os.path.join(DEST_DIR, split, cls), exist_ok=True)

# Split and copy images
for src_cls in os.listdir(SRC_DIR):
    if src_cls not in CATEGORY_MAP:
        continue
    target_cls = CATEGORY_MAP[src_cls]
    src_path = os.path.join(SRC_DIR, src_cls)
    images = [f for f in os.listdir(src_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    random.shuffle(images)

    n_total = len(images)
    n_train = int(split_ratio[0] * n_total)
    n_val = int(split_ratio[1] * n_total)

    splits = {
        "train": images[:n_train],
        "val": images[n_train:n_train + n_val],
        "test": images[n_train + n_val:]
    }

    for split, files in splits.items():
        for f in tqdm(files, desc=f"{src_cls} → {split}"):
            src_file = os.path.join(src_path, f)
            dest_file = os.path.join(DEST_DIR, split, target_cls, f)
            shutil.copy(src_file, dest_file)

print("✅ Dataset successfully split into train/val/test at:", DEST_DIR)
