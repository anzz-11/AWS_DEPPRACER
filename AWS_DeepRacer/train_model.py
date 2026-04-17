#!/usr/bin/env python3
"""
CNN Model Training — Autonomous Obstacle Avoiding Car
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Platform     : AWS DeepRacer (Intel Atom x86_64) / Raspberry Pi 4
Framework    : TensorFlow 2.x / Keras
Architecture : Custom Lightweight CNN — 4-class classifier
               (forward / left / right / stop)

Usage
─────
    python src/train_model.py

Outputs
───────
    models/car_model.h5          ← Best checkpoint (highest val_accuracy)
    models/training_history.png  ← Accuracy & loss curves
"""

import os

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

# Non-interactive backend — required for headless environments (RPi, DeepRacer)
matplotlib.use("Agg")

# ════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════════

DATASET_DIR   = "dataset"
CLASSES       = ["forward", "left", "right", "stop"]
IMG_SIZE      = (224, 224)
BATCH_SIZE    = 32
EPOCHS        = 30
MODEL_DIR     = "models"
MODEL_PATH    = os.path.join(MODEL_DIR, "car_model.h5")
PLOT_PATH     = os.path.join(MODEL_DIR, "training_history.png")
RANDOM_SEED   = 42
VAL_SPLIT     = 0.20    # 20% of data reserved for validation

os.makedirs(MODEL_DIR, exist_ok=True)

# ════════════════════════════════════════════════════════════════════
# BANNER
# ════════════════════════════════════════════════════════════════════

print("=" * 60)
print("  AWS DeepRacer — CNN Model Training")
print(f"  TensorFlow {tf.__version__}")
print("=" * 60)

# ════════════════════════════════════════════════════════════════════
# STEP 1 — LOAD DATASET
# ════════════════════════════════════════════════════════════════════

def load_dataset() -> tuple[np.ndarray, np.ndarray]:
    """
    Load all JPEG images from the dataset directory.

    Returns:
        X: float32 array of shape (N, 224, 224, 3), pixel values un-normalized.
        y: int32 array of shape (N,), class indices.
    """
    images, labels = [], []

    for idx, cls in enumerate(CLASSES):
        cls_dir = os.path.join(DATASET_DIR, cls)

        if not os.path.isdir(cls_dir):
            print(f"  [WARN] Missing class directory: {cls_dir}")
            continue

        files = sorted([f for f in os.listdir(cls_dir) if f.endswith(".jpg")])
        print(f"  Loading '{cls}': {len(files)} images")

        if len(files) == 0:
            print(f"  [WARN] No images found for class '{cls}' — skipping.")
            continue

        for fname in files:
            fpath = os.path.join(cls_dir, fname)
            img   = cv2.imread(fpath)
            if img is None:
                print(f"  [WARN] Could not read {fpath} — skipping.")
                continue
            img = cv2.resize(img, IMG_SIZE)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            images.append(img)
            labels.append(idx)

    if len(images) == 0:
        raise RuntimeError(
            "No images loaded. Run 'python src/collect_dataset.py' first."
        )

    return np.array(images, dtype="float32"), np.array(labels, dtype="int32")


print("\n[1/5] Loading dataset ...")
X, y = load_dataset()
print(f"  Total images loaded: {len(X)}")

# ════════════════════════════════════════════════════════════════════
# STEP 2 — PREPROCESSING
# ════════════════════════════════════════════════════════════════════

print("\n[2/5] Preprocessing ...")

X = X / 255.0    # Normalize pixel values to [0, 1]

y_cat = keras.utils.to_categorical(y, num_classes=len(CLASSES))

X_train, X_val, y_train, y_val = train_test_split(
    X, y_cat,
    test_size=VAL_SPLIT,
    random_state=RANDOM_SEED,
    stratify=y,
)
print(f"  Train set : {len(X_train)} images")
print(f"  Val set   : {len(X_val)}   images")

# ════════════════════════════════════════════════════════════════════
# STEP 3 — MODEL ARCHITECTURE
# ════════════════════════════════════════════════════════════════════

print("\n[3/5] Building CNN model ...")

# ── Data Augmentation Pipeline (applied only during training) ─────
augment = keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomBrightness(0.15),
        layers.RandomContrast(0.15),
    ],
    name="augmentation",
)


def build_model(
    input_shape: tuple = (*IMG_SIZE, 3),
    num_classes: int   = len(CLASSES),
) -> keras.Model:
    """
    Lightweight 4-block CNN for real-time inference on edge devices.

    Architecture summary:
        Conv(32)  → BN → MaxPool → Dropout(0.2)
        Conv(64)  → BN → MaxPool → Dropout(0.2)
        Conv(128) → BN → MaxPool → Dropout(0.3)
        Conv(256) → BN → GlobalAvgPool → Dropout(0.4)
        Dense(128) → Dropout(0.5) → Softmax(4)
    """
    inputs = keras.Input(shape=input_shape, name="input_image")
    x = augment(inputs)

    # Block 1
    x = layers.Conv2D(32,  (3, 3), padding="same", activation="relu", name="conv1")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.2)(x)

    # Block 2
    x = layers.Conv2D(64,  (3, 3), padding="same", activation="relu", name="conv2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.2)(x)

    # Block 3
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="conv3")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.3)(x)

    # Block 4 — Global context
    x = layers.Conv2D(256, (3, 3), padding="same", activation="relu", name="conv4")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)

    # Classifier head
    x       = layers.Dense(128, activation="relu", name="fc1")(x)
    x       = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return keras.Model(inputs, outputs, name="DeepRacer_CNN")


model = build_model()
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# ════════════════════════════════════════════════════════════════════
# STEP 4 — CALLBACKS
# ════════════════════════════════════════════════════════════════════

callbacks = [
    keras.callbacks.ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    ),
    keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=8,
        restore_best_weights=True,
        verbose=1,
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=1e-6,
        verbose=1,
    ),
]

# ════════════════════════════════════════════════════════════════════
# STEP 5 — TRAINING
# ════════════════════════════════════════════════════════════════════

print(f"\n[4/5] Training for up to {EPOCHS} epochs (batch size {BATCH_SIZE}) ...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1,
)

# ════════════════════════════════════════════════════════════════════
# STEP 5 — SAVE & REPORT
# ════════════════════════════════════════════════════════════════════

print("\n[5/5] Saving results ...")

best_acc = max(history.history["val_accuracy"])
best_ep  = history.history["val_accuracy"].index(best_acc) + 1
final_lr = float(history.history.get("lr", [1e-3])[-1])

print(f"  Best val accuracy : {best_acc:.4f}  (epoch {best_ep}/{EPOCHS})")
print(f"  Final LR          : {final_lr:.2e}")
print(f"  Model saved to    : {MODEL_PATH}")

# ── Training History Plot ─────────────────────────────────────────

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("AWS DeepRacer CNN — Training History", fontsize=14, fontweight="bold")

epochs_range = range(1, len(history.history["accuracy"]) + 1)

ax1.plot(epochs_range, history.history["accuracy"],     label="Train Accuracy", linewidth=2)
ax1.plot(epochs_range, history.history["val_accuracy"], label="Val Accuracy",   linewidth=2, linestyle="--")
ax1.axvline(best_ep, color="red", linestyle=":", alpha=0.6, label=f"Best (ep {best_ep})")
ax1.set_title("Accuracy")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Accuracy")
ax1.legend()
ax1.grid(True, alpha=0.4)

ax2.plot(epochs_range, history.history["loss"],     label="Train Loss", linewidth=2)
ax2.plot(epochs_range, history.history["val_loss"], label="Val Loss",   linewidth=2, linestyle="--")
ax2.set_title("Loss (Categorical Cross-Entropy)")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Loss")
ax2.legend()
ax2.grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=120)
print(f"  Training plot saved : {PLOT_PATH}")

print("\n" + "=" * 60)
print("  Training Complete!")
print(f"  Val Accuracy : {best_acc:.2%}")
if best_acc >= 0.90:
    print("  [✓] Excellent accuracy — model is ready to deploy.")
elif best_acc >= 0.75:
    print("  [!] Acceptable accuracy — collect more data to improve.")
else:
    print("  [✗] Low accuracy — collect significantly more data and retrain.")
print("=" * 60)
print("\n  Next step: python src/main.py")
