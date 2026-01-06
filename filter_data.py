import numpy as np
from collections import Counter

X = np.load("X.npy")
y = np.load("y.npy")

counts = Counter(y)

# keep classes with at least 2 samples
valid_classes = {k for k, v in counts.items() if v >= 2}

mask = [label in valid_classes for label in y]

X_filtered = X[mask]
y_filtered = y[mask]

print("Original samples:", len(y))
print("Filtered samples:", len(y_filtered))
print("Remaining classes:", len(set(y_filtered)))

np.save("X.npy", X_filtered)
np.save("y.npy", y_filtered)

print("Rare classes removed ✅")
