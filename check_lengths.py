import numpy as np
import os

KEYPOINTS_DIR = "C:\\Rishika\\ISL_Project\\data\\keypoints_renamed"

lengths = []

for f in os.listdir(KEYPOINTS_DIR):
    data = np.load(os.path.join(KEYPOINTS_DIR, f))
    lengths.append(data.shape[0])

print("Min frames :", min(lengths))
print("Max frames :", max(lengths))
print("Avg frames :", sum(lengths)//len(lengths))
