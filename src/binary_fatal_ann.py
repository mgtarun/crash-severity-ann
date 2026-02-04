import pandas as pd
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# ----------------------------
# 1) Load + binary target
# ----------------------------
df = pd.read_csv("data/crash_modeling_dataset.csv")

# Drop ID column
if "accident_no" in df.columns:
    df = df.drop(columns=["accident_no"])

# Create binary target: Fatal=1, Non-Fatal=0
# (handles any weird casing/spaces)
sev = df["severity"].astype(str).str.strip().str.lower()
df["fatal_binary"] = (sev == "fatal").astype(int)

# Features/target
X = df.drop(columns=["severity", "fatal_binary"])
y = df["fatal_binary"].values

print("Class counts (0=Non-Fatal, 1=Fatal):", np.bincount(y))

# ----------------------------
# 2) Split + scale
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ----------------------------
# 3) Class weights (important for imbalance)
# ----------------------------
classes = np.array([0, 1])
cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
class_weight = {0: cw[0], 1: cw[1]}
print("Class weights:", class_weight)

# ----------------------------
# 4) Build ANN (binary)
# ----------------------------
model = Sequential([
    Dense(64, activation="relu", input_shape=(X_train_scaled.shape[1],)),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dropout(0.2),
    Dense(1, activation="sigmoid")  # binary output
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    min_delta=1e-4,
    restore_best_weights=True
)

# ----------------------------
# 5) Train
# ----------------------------
history = model.fit(
    X_train_scaled, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=256,
    callbacks=[early_stopping],
    class_weight=class_weight,
    verbose=1
)

# ----------------------------
# 6) Predict + report
# ----------------------------
# Probabilities
y_prob = model.predict(X_test_scaled).ravel()

# Default threshold = 0.5 (you can tune this later)
y_pred = (y_prob >= 0.5).astype(int)

print("\nConfusion Matrix (rows=true, cols=pred):")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report (Fatal=1, Non-Fatal=0):")
print(classification_report(
    y_test, y_pred,
    target_names=["Non-Fatal", "Fatal"],
    digits=4
))
