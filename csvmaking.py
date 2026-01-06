import os
import pandas as pd

# paths
KEYPOINTS_DIR = "C:\\Rishika\\ISL_Project\\data\\keypoints_renamed"
SENTENCE_CSV  = "C:\\Rishika\\ISL_Project\\labels.csv"
OUT_CSV       = "C:\\Rishika\\ISL_Project\\labels_expanded.csv"

# load sentence-level labels
df = pd.read_csv(SENTENCE_CSV)

rows = []

for idx, row in df.iterrows():
    class_id = f"{idx+1:03d}"
    gloss = row["Sentence"]

    # find all samples for this class
    for fname in sorted(os.listdir(KEYPOINTS_DIR)):
        if fname.startswith(class_id + "_"):
            rows.append({
                "file_name": fname,
                "class_id": int(class_id),
                "gloss": gloss
            })

# save expanded labels
expanded_df = pd.DataFrame(rows)
expanded_df.to_csv(OUT_CSV, index=False)

print("labels_expanded.csv created ✅")
print("Total samples:", len(expanded_df))
