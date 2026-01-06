import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix

X_test = np.load("C:\Rishika\ISL_Project\X_test.npy")
y_test = np.load("C:\Rishika\ISL_Project\y_test.npy")

model = load_model("C:\Rishika\ISL_Project\isl_sentence_lstm.h5")
y_pred = model.predict(X_test).argmax(axis=1)

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix (Sentence-Level ISL)")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.colorbar()
plt.show()
