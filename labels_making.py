import os
import pandas as pd

labels = pd.read_csv("C:\\Rishika\\ISL_Project\\labels.csv")

base_path = "C:\\Rishika\\ISL_Project\\data\\keypoints_dataset"
new_base = "C:\\Rishika\\ISL_Project\\data\\keypoints_renamed"
os.makedirs(new_base, exist_ok=True)

for idx, row in labels.iterrows():
    class_id = f"{idx+1:03d}"
    gloss = row["Sentence"] #.strip().replace(",", "")

    src_folder = os.path.join(base_path, gloss)
    files = sorted(os.listdir(src_folder))

    for i, fname in enumerate(files, start=1):
        new_name = f"{class_id}_{i:02d}.npy"
        src = os.path.join(src_folder, fname)
        dst = os.path.join(new_base, new_name)
        os.rename(src, dst)

print("Renaming completed safely ✅")
