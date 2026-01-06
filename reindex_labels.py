import numpy as np
from sklearn.preprocessing import LabelEncoder

# load original labels
y = np.load("y.npy")

# re-encode labels to 0...(N-1)
le = LabelEncoder()
y_new = le.fit_transform(y)

print("Old label max:", y.max())
print("New label max:", y_new.max())
print("Number of classes:", len(le.classes_))

# save back
np.save("y.npy", y_new)

print("Labels reindexed successfully ✅")
