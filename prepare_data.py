import numpy as np
import pandas as pd
import os

KEYPOINTS_DIR = "C:\\Rishika\\ISL_Project\\data\\keypoints_renamed"
LABELS_CSV = "C:\\Rishika\\ISL_Project\\labels_expanded.csv"

MAX_LEN = 150   # we will adjust after seeing your stats

df = pd.read_csv(LABELS_CSV)

X = []
y = []

for _, row in df.iterrows():
    file_path = os.path.join(KEYPOINTS_DIR, row["file_name"])
    data = np.load(file_path)

    # truncate
    if data.shape[0] > MAX_LEN:
        data = data[:MAX_LEN]

    # pad
    if data.shape[0] < MAX_LEN:
        pad_width = MAX_LEN - data.shape[0]
        data = np.pad(data, ((0, pad_width), (0, 0)), mode="constant")

    X.append(data)
    y.append(row["class_id"] - 1)  # zero-based labels

X = np.array(X)
y = np.array(y)

print("X shape:", X.shape)
print("y shape:", y.shape)

np.save("X.npy", X)
np.save("y.npy", y)
