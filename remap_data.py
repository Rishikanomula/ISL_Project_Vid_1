import numpy as np

# load split data
X_train = np.load("X_train.npy")
y_train = np.load("y_train.npy")

X_val = np.load("X_val.npy")
y_val = np.load("y_val.npy")

X_test = np.load("X_test.npy")
y_test = np.load("y_test.npy")

# get classes present in training
train_classes = sorted(set(y_train))

# build mapping: old_label -> new_label
label_map = {old: new for new, old in enumerate(train_classes)}

def remap(X, y):
    X_new, y_new = [], []
    for xi, yi in zip(X, y):
        if yi in label_map:
            X_new.append(xi)
            y_new.append(label_map[yi])
    return np.array(X_new), np.array(y_new)

X_train, y_train = remap(X_train, y_train)
X_val, y_val     = remap(X_val, y_val)
X_test, y_test   = remap(X_test, y_test)

print("Final number of classes:", len(set(y_train)))
print("Max label:", max(y_train))

# save back
np.save("X_train.npy", X_train)
np.save("y_train.npy", y_train)
np.save("X_val.npy", X_val)
np.save("y_val.npy", y_val)
np.save("X_test.npy", X_test)
np.save("y_test.npy", y_test)

print("Labels remapped safely ✅")
