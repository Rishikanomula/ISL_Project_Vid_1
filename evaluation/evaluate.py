import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, accuracy_score

# Load test data
X_test = np.load(r"C:\Rishika\ISL_Project\X_test.npy")
y_test = np.load(r"C:\Rishika\ISL_Project\y_test.npy")

# Load trained model
model = load_model(r"C:\Rishika\ISL_Project\isl_sentence_lstm.h5")
print("✅ Model loaded successfully!")

# Predict probabilities
y_pred_probs = model.predict(X_test)

# Top-1 prediction (argmax)
y_pred = y_pred_probs.argmax(axis=1)

# Accuracy
acc = accuracy_score(y_test, y_pred)
print("Top-1 Accuracy:", acc)

# Classification report
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Top-5 accuracy
top5 = np.argsort(y_pred_probs, axis=1)[:, -5:]
top5_acc = np.mean([y_test[i] in top5[i] for i in range(len(y_test))])
print("Accuracy:", top5_acc)