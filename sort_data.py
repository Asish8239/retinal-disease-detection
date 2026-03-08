import os
import shutil
import pandas as pd

IMG_DIR = "colored_images"
CSV_FILE = "train.csv"
DEST = "data/train"

df = pd.read_csv(CSV_FILE)

count = 0
for _, row in df.iterrows():
    img_name = row["id_code"] + ".png"
    label = str(row["diagnosis"])

    src = os.path.join(IMG_DIR, img_name)
    dst = os.path.join(DEST, label, img_name)

    if os.path.exists(src):
        shutil.copy(src, dst)
        count += 1

print(f"Sorted {count} images successfully")
