import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, accuracy_score

# Load test data
X_test = np.load("X_test.npy")
y_test = np.load("y_test.npy")

# Load trained model
model = load_model("C:\Rishika\ISL_Project\isl_tcn_model")   # change name if needed

# Predict
y_probs = model.predict(X_test)
y_pred = y_probs.argmax(axis=1)

# Accuracy
acc = accuracy_score(y_test, y_pred)
print("Top-1 Accuracy:", acc)

# Classification report
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, zero_division=0))
