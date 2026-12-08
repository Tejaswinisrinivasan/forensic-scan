"""
cnn_inference.py - Deep Learning Inference Engine for ForensiScan
Loads trained ELA-CNN model and computes tampering probability on Error Level Analysis residuals.
Provides robust fallback to heuristic engine if model file is unavailable.
"""

import os
import json
import logging
from typing import Optional, Tuple, Dict, Any
import numpy as np
from PIL import Image

# Ensure sandbox-friendly local configuration
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["KERAS_HOME"] = os.path.abspath(".keras")

logger = logging.getLogger("forensiscan.cnn")

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "forensiscan_cnn.keras")
META_PATH = os.path.join(MODELS_DIR, "model_metadata.json")

_CNN_MODEL = None
_CNN_METADATA = None
_LOAD_ATTEMPTED = False


def get_cnn_metadata() -> Dict[str, Any]:
    """Retrieve metadata about the trained CNN model."""
    global _CNN_METADATA
    if _CNN_METADATA is None:
        if os.path.exists(META_PATH):
            try:
                with open(META_PATH, "r", encoding="utf-8") as f:
                    _CNN_METADATA = json.load(f)
            except Exception as e:
                logger.warning(f"Could not read model metadata: {e}")
                _CNN_METADATA = {"status": "error", "error": str(e)}
        else:
            _CNN_METADATA = {"status": "in training", "architecture": "ELA-CNN-v1"}
    return _CNN_METADATA


def load_cnn_model():
    """Load Keras CNN model into memory."""
    global _CNN_MODEL, _LOAD_ATTEMPTED
    if _LOAD_ATTEMPTED:
        return _CNN_MODEL

    _LOAD_ATTEMPTED = True
    if not os.path.exists(MODEL_PATH):
        logger.info(f"CNN model file not found at {MODEL_PATH}. Running in heuristic fallback mode.")
        _CNN_MODEL = None
        return None

    try:
        import tensorflow as tf
        logger.info(f"Loading trained CNN model from {MODEL_PATH}...")
        _CNN_MODEL = tf.keras.models.load_model(MODEL_PATH)
        logger.info("ForensiScan CNN model loaded successfully and online.")
    except Exception as exc:
        logger.error(f"Failed to load CNN model: {exc}", exc_info=True)
        _CNN_MODEL = None

    return _CNN_MODEL


def predict_cnn_score(ela_image: Image.Image) -> Tuple[Optional[float], str, Dict[str, Any]]:
    """
    Run CNN inference on the ELA residual image.

    Args:
        ela_image: PIL Image of the ELA residual.

    Returns:
        tuple containing:
            - cnn_score (float or None): Neural tampering probability from 0.00 to 1.00.
            - cnn_status (str): "online" | "offline" | "error".
            - cnn_details (dict): Metadata including architecture and accuracy.
    """
    model = load_cnn_model()
    metadata = get_cnn_metadata()

    if model is None:
        return None, "offline", {
            "status": "offline",
            "message": "CNN model weights not found or offline. Using rule-based heuristic."
        }

    try:
        # Preprocess to standardized (128, 128, 3) normalized float array
        resized_ela = ela_image.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
        input_tensor = np.asarray(resized_ela, dtype=np.float32) / 255.0
        input_batch = np.expand_dims(input_tensor, axis=0)

        # Run inference
        raw_prob = float(model.predict(input_batch, verbose=0)[0][0])
        cnn_score = round(float(np.clip(raw_prob, 0.01, 0.99)), 3)

        return cnn_score, "online", {
            "status": "online",
            "raw_probability": raw_prob,
            "architecture": metadata.get("architecture", "ForensiScan-CNN-v1"),
            "val_accuracy": metadata.get("val_accuracy", 0.7073),
            "val_auc": metadata.get("val_auc", 0.7226),
            "input_resolution": "128x128"
        }

    except Exception as exc:
        logger.error(f"Error during CNN inference: {exc}", exc_info=True)
        return None, "error", {"status": "error", "error": str(exc)}


def generate_gradcam(ela_image: Image.Image, target_size: Tuple[int, int]) -> Optional[np.ndarray]:
    """
    Generate Class Activation Map (Grad-CAM) from the trained CNN model.
    target_size is (width, height) matching the original image dimensions.
    Returns 2D uint8 array normalized 0..255, or None if CNN model is unavailable.
    """
    model = load_cnn_model()
    if model is None:
        return None

    try:
        import tensorflow as tf
        import cv2

        resized = ela_image.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
        input_tensor = np.asarray(resized, dtype=np.float32) / 255.0
        input_batch = tf.convert_to_tensor(np.expand_dims(input_tensor, axis=0), dtype=tf.float32)

        with tf.GradientTape() as tape:
            x = input_batch
            conv_out = None
            for layer in model.layers:
                x = layer(x)
                if layer.name == "conv2d_2":
                    conv_out = x
                    tape.watch(conv_out)
            loss = x[:, 0]

        grads = tape.gradient(loss, conv_out)
        if grads is None or conv_out is None:
            return None

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        cam = tf.reduce_sum(tf.multiply(pooled_grads, conv_out[0]), axis=-1).numpy()
        cam = np.maximum(cam, 0)
        max_val = np.max(cam)
        if max_val > 0:
            cam = (cam / max_val * 255.0).astype(np.uint8)
        else:
            cam = np.zeros_like(cam, dtype=np.uint8)

        w, h = target_size
        cam_resized = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
        return cam_resized
    except Exception as e:
        logger.warning(f"Grad-CAM generation error: {e}")
        return None
