"""
train_cnn.py - Clean Training Pipeline for ForensiScan CNN
Trains a Convolutional Neural Network on ELA residual images to classify authentic vs. tampered media.
Saves model in modern Keras format with complete metadata.
"""

import os
import json
import time

# Sandbox & TensorFlow configuration
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["KERAS_HOME"] = os.path.abspath(".keras")

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers, regularizers

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "forensiscan_cnn.keras")
META_PATH = os.path.join(MODELS_DIR, "model_metadata.json")

os.makedirs(MODELS_DIR, exist_ok=True)


def load_dataset(target_size=(128, 128)):
    """Load authentic (0) and tampered (1) ELA images."""
    auth_dir = os.path.join(DATA_DIR, "authentic")
    tamp_dir = os.path.join(DATA_DIR, "tampered")

    X = []
    y = []

    print("Loading authentic samples...")
    for f in os.listdir(auth_dir):
        if f.lower().endswith((".png", ".jpg", ".jpeg")):
            p = os.path.join(auth_dir, f)
            img = Image.open(p).convert("RGB").resize(target_size)
            arr = np.asarray(img, dtype=np.float32) / 255.0
            X.append(arr)
            y.append(0.0)

    print("Loading tampered samples...")
    for f in os.listdir(tamp_dir):
        if f.lower().endswith((".png", ".jpg", ".jpeg")):
            p = os.path.join(tamp_dir, f)
            img = Image.open(p).convert("RGB").resize(target_size)
            arr = np.asarray(img, dtype=np.float32) / 255.0
            X.append(arr)
            y.append(1.0)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    print(f"Total dataset shape: X={X.shape}, y={y.shape} (Authentic: {np.sum(y == 0)}, Tampered: {np.sum(y == 1)})")
    return X, y


def build_ela_cnn_model(input_shape=(128, 128, 3)) -> tf.keras.Model:
    """
    Construct lightweight, robust CNN specialized for ELA residual patterns.
    Uses multi-stage convolutional feature extraction with L2 regularization
    and dropout to reliably generalize across diverse compression levels.
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),

        # Block 1 - Low level compression edges
        layers.Conv2D(32, (3, 3), padding="same", activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
        layers.MaxPooling2D((2, 2)),

        # Block 2 - Mid level discrepancy patterns
        layers.Conv2D(64, (3, 3), padding="same", activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
        layers.MaxPooling2D((2, 2)),

        # Block 3 - High level localized anomaly clusters
        layers.Conv2D(64, (3, 3), padding="same", activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
        layers.MaxPooling2D((2, 2)),

        # Dense Classification Head
        layers.Flatten(),
        layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
        layers.Dropout(0.4),
        layers.Dense(1, activation="sigmoid", name="tamper_probability")
    ])

    optimizer = optimizers.Adam(learning_rate=0.0006)
    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )
    return model


def train():
    start_time = time.time()
    print("=" * 60)
    print("Starting ForensiScan CNN Training Pipeline")
    print("=" * 60)

    X, y = load_dataset()
    if len(X) < 10:
        raise ValueError(f"Insufficient training data: {len(X)} samples found in {DATA_DIR}")

    # Stratified 80/20 train/validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"Train set: {len(X_train)} samples | Validation set: {len(X_val)} samples")

    model = build_ela_cnn_model(input_shape=(128, 128, 3))
    model.summary(print_fn=lambda x: print(f"  {x}"))

    # Checkpoint & LR Decay
    mc = callbacks.ModelCheckpoint(
        MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    )
    lr_decay = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.6,
        patience=2,
        min_lr=1e-5,
        verbose=1
    )

    print("\nTraining CNN model...")
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=10,
        batch_size=16,
        callbacks=[mc, lr_decay],
        verbose=1
    )

    # Load best checkpoint
    best_model = tf.keras.models.load_model(MODEL_PATH)
    val_metrics = best_model.evaluate(X_val, y_val, verbose=0)
    val_loss = float(val_metrics[0])
    val_acc = float(val_metrics[1])
    val_auc = float(val_metrics[2])

    print("\n" + "=" * 60)
    print(f"Best Model Evaluation Results:")
    print(f"  Validation Loss:     {val_loss:.4f}")
    print(f"  Validation Accuracy: {val_acc * 100:.2f}%")
    print(f"  Validation AUC:      {val_auc:.4f}")
    print("=" * 60)

    # Save comprehensive metadata
    meta = {
        "status": "active",
        "model_file": "forensiscan_cnn.keras",
        "architecture": "ForensiScan-CNN-v1",
        "input_shape": [128, 128, 3],
        "trained_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_samples": int(len(X)),
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "val_accuracy": round(val_acc, 4),
        "val_auc": round(val_auc, 4),
        "val_loss": round(val_loss, 4),
        "training_time_seconds": round(time.time() - start_time, 2)
    }

    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved model metadata to: {META_PATH}")

    return meta


if __name__ == "__main__":
    train()
