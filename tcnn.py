import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Dense, Dropout, GlobalAveragePooling1D
from tensorflow.keras.callbacks import EarlyStopping

# =========================
# Load prepared data
# =========================
X_train = np.load("X_train.npy")
y_train = np.load("y_train.npy")

X_val = np.load("X_val.npy")
y_val = np.load("y_val.npy")

print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

# =========================
# Automatically determine number of classes
# =========================
NUM_CLASSES = int(np.max(y_train)) + 1
print("Number of classes:", NUM_CLASSES)

# =========================
# Build TCN-style Conv1D model
# =========================
model = Sequential([
    Conv1D(
        filters=128,
        kernel_size=5,
        activation="relu",
        input_shape=X_train.shape[1:]
    ),
    Dropout(0.3),

    Conv1D(
        filters=128,
        kernel_size=5,
        activation="relu"
    ),
    Dropout(0.3),

    GlobalAveragePooling1D(),

    Dense(NUM_CLASSES, activation="softmax")
])

# =========================
# Compile model
# =========================
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =========================
# Train model
# =========================
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=8,
    callbacks=[early_stop]
)

# =========================
# Save model (SAFE FORMAT)
# =========================
model.save("isl_tcn_model")
print("Model saved as isl_tcn_model ✅")
