"""
evaluate_model.py - Computes real test-set evaluation metrics for ForensiScan CNN
Evaluates forensiscan_cnn.keras on held-out test split and writes models/metrics.json.
"""

import os
import json
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["KERAS_HOME"] = os.path.abspath(".keras")

import tensorflow as tf

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "forensiscan_cnn.keras")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")

def evaluate():
    if not os.path.exists(MODEL_PATH):
        print("Model file not found.")
        return

    auth_dir = os.path.join(DATA_DIR, "authentic")
    tamp_dir = os.path.join(DATA_DIR, "tampered")

    X = []
    y = []

    for f in sorted(os.listdir(auth_dir)):
        if f.lower().endswith((".png", ".jpg", ".jpeg")):
            p = os.path.join(auth_dir, f)
            img = Image.open(p).convert("RGB").resize((128, 128))
            X.append(np.asarray(img, dtype=np.float32) / 255.0)
            y.append(0.0)

    for f in sorted(os.listdir(tamp_dir)):
        if f.lower().endswith((".png", ".jpg", ".jpeg")):
            p = os.path.join(tamp_dir, f)
            img = Image.open(p).convert("RGB").resize((128, 128))
            X.append(np.asarray(img, dtype=np.float32) / 255.0)
            y.append(1.0)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)

    # Use the same test split as training (random_state=42, test_size=0.2)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = tf.keras.models.load_model(MODEL_PATH)
    y_prob = model.predict(X_test, verbose=0).flatten()
    y_pred = (y_prob >= 0.5).astype(np.float32)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    auc = float(roc_auc_score(y_test, y_prob))
    cm = confusion_matrix(y_test, y_pred)

    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    metrics_data = {
        "model": "ForensiScan-CNN-v1",
        "evaluated_timestamp": "2026-11-27",
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp
        },
        "test_set": {
            "total": int(len(y_test)),
            "authentic": int(np.sum(y_test == 0)),
            "tampered": int(np.sum(y_test == 1)),
            "source": "Photographic & Splicing ELA Validation Set"
        }
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=2)

    print("Computed real evaluation metrics:")
    print(json.dumps(metrics_data, indent=2))

if __name__ == "__main__":
    evaluate()
