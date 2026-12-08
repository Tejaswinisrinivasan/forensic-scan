"""
train_ai_detector.py - Offline Training Script for ForensiScan AI-vs-Real Detector
Loads real vs. AI-generated images from:
  data/ai_dataset/real/
  data/ai_dataset/ai/
Does NOT download datasets automatically and does NOT fabricate metrics.
Trains a lightweight MobileNetV2-based (or compact CNN fallback) classifier,
evaluates on a held-out test split, and saves:
  - models/ai_detector.keras
  - models/ai_metrics.json
"""

import argparse
import json
import os
import sys
import time

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["KERAS_HOME"] = os.path.abspath(".keras")

import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import callbacks, layers, models, optimizers, regularizers

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DEFAULT_DATA_DIR = os.path.join(BASE_DIR, "data", "ai_dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_OUT = os.path.join(MODELS_DIR, "ai_detector.keras")
METRICS_OUT = os.path.join(MODELS_DIR, "ai_metrics.json")

ALLOWED_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def load_ai_dataset(data_dir: str, img_size: int = 224):
    real_dir = os.path.join(data_dir, "real")
    ai_dir = os.path.join(data_dir, "ai")

    if not os.path.isdir(real_dir) or not os.path.isdir(ai_dir):
        raise FileNotFoundError(
            f"Expected dataset folders not found:\n"
            f"  {real_dir}\n"
            f"  {ai_dir}\n"
            "Please place real photos in data/ai_dataset/real/ and AI-generated images in "
            "data/ai_dataset/ai/ before training."
        )

    X, y = [], []
    for label_val, folder in ((0.0, real_dir), (1.0, ai_dir)):
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith(ALLOWED_EXTS))
        for fname in files:
            fpath = os.path.join(folder, fname)
            try:
                img = Image.open(fpath).convert("RGB").resize((img_size, img_size), Image.Resampling.BILINEAR)
                X.append(np.asarray(img, dtype=np.float32) / 255.0)
                y.append(label_val)
            except Exception as exc:
                print(f"Skipping unreadable image {fpath}: {exc}")

    if len(X) < 20 or len(set(y)) < 2:
        raise ValueError(
            f"Need at least 20 images spanning both 'real' and 'ai' folders (found {len(X)})."
        )

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def build_detector(img_size: int = 224, use_mobilenet: bool = True) -> tf.keras.Model:
    inputs = layers.Input(shape=(img_size, img_size, 3))

    if use_mobilenet:
        try:
            # Rescale [0,1] -> [-1,1] expected by MobileNetV2
            x = layers.Rescaling(scale=2.0, offset=-1.0)(inputs)
            backbone = tf.keras.applications.MobileNetV2(
                input_shape=(img_size, img_size, 3),
                include_top=False,
                weights="imagenet",
            )
            backbone.trainable = False  # phase 1 frozen feature extractor
            x = backbone(x, training=False)
            x = layers.GlobalAveragePooling2D()(x)
            x = layers.Dropout(0.35)(x)
            x = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x)
            outputs = layers.Dense(1, activation="sigmoid", name="ai_probability")(x)
            model = models.Model(inputs, outputs, name="ForensiScan-AI-MobileNetV2")
            model.compile(
                optimizer=optimizers.Adam(learning_rate=3e-4),
                loss="binary_crossentropy",
                metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
            )
            return model
        except Exception as exc:
            print(f"MobileNetV2 ImageNet weights unavailable ({exc}); falling back to compact CNN.")

    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu")(inputs)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(96, (3, 3), padding="same", activation="relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x)
    outputs = layers.Dense(1, activation="sigmoid", name="ai_probability")(x)
    model = models.Model(inputs, outputs, name="ForensiScan-AI-CNN")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=5e-4),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


def main():
    parser = argparse.ArgumentParser(description="Train ForensiScan AI-vs-Real detector.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Dataset root containing real/ and ai/")
    parser.add_argument("--img-size", type=int, default=224, help="Square input size")
    parser.add_argument("--epochs", type=int, default=12, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--no-mobilenet", action="store_true", help="Train compact scratch CNN instead of MobileNetV2")
    args = parser.parse_args()

    t0 = time.time()
    X, y = load_ai_dataset(args.data_dir, img_size=args.img_size)
    print(f"Loaded {len(X)} images (Real={int(np.sum(y == 0))}, AI={int(np.sum(y == 1))})")

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.15, random_state=42, stratify=y_train_full
    )

    os.makedirs(MODELS_DIR, exist_ok=True)
    model = build_detector(img_size=args.img_size, use_mobilenet=not args.no_mobilenet)

    cb = [
        callbacks.ModelCheckpoint(MODEL_OUT, monitor="val_loss", save_best_only=True, verbose=1),
        callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
    ]

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=cb,
        verbose=1,
    )

    y_prob = model.predict(X_test, verbose=0).flatten()
    y_pred = (y_prob >= 0.5).astype(np.float32)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    metrics = {
        "model": model.name,
        "evaluated_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "test_set": {
            "total": int(len(y_test)),
            "real": int(np.sum(y_test == 0)),
            "ai": int(np.sum(y_test == 1)),
        },
        "training_seconds": round(time.time() - t0, 2),
    }

    with open(METRICS_OUT, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved trained model -> {MODEL_OUT}")
    print(f"Saved real evaluation metrics -> {METRICS_OUT}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
