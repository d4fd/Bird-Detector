import os, random, shutil
from pathlib import Path

SRC = Path("Annotated_Data_v2")      # your export root
DST = Path("birds/data")             # destination

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
pairs = []
label_index = {}

# Index label files
for p in SRC.rglob("*.txt"):
    label_index[p.stem] = p

# Match images with labels
for img in SRC.rglob("*"):
    if img.suffix.lower() in IMG_EXTS:
        lbl = label_index.get(img.stem)
        if lbl and lbl.is_file():
            pairs.append((img, lbl))

if not pairs:
    raise SystemExit("❌ No (image,label) pairs found.")

random.shuffle(pairs)
split = int(0.8 * len(pairs))
train_pairs, val_pairs = pairs[:split], pairs[split:]

def copy_pair(pair, split_name):
    img, lbl = pair
    shutil.copy2(img, DST / "images" / split_name / img.name)
    shutil.copy2(lbl, DST / "labels" / split_name / f"{img.stem}.txt")

for pair in train_pairs:
    copy_pair(pair, "train")
for pair in val_pairs:
    copy_pair(pair, "val")

print(f"✓ Found {len(pairs)} pairs → {len(train_pairs)} train / {len(val_pairs)} val")
print(f"Data structured under: {DST.resolve()}")