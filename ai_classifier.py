"""
ai_classifier.py - Dedicated AI-vs-Real Image Scoring Module for ForensiScan
Supports two explicit, honest operating modes:
  1. "trained": Loads a trained model at models/ai_detector.keras (or .onnx / .pt)
     and computes P(AI-generated).
  2. "heuristic": When no trained detector is installed, computes an AI-likelihood
     score solely from metadata, frequency, noise residual, and patch consistency
     signals, labeled clearly as "Heuristic estimate, no trained AI detector loaded".
"""

import json
import logging
import os
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("KERAS_HOME", os.path.abspath(".keras"))

logger = logging.getLogger("forensiscan.ai_classifier")

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

AI_KERAS_PATH = os.path.join(MODELS_DIR, "ai_detector.keras")
AI_ONNX_PATH = os.path.join(MODELS_DIR, "ai_detector.onnx")
AI_PT_PATH = os.path.join(MODELS_DIR, "ai_detector.pt")
AI_METRICS_PATH = os.path.join(MODELS_DIR, "ai_metrics.json")

HEURISTIC_MODE_LABEL = "Heuristic estimate, no trained AI detector loaded"
TRAINED_MODE_LABEL = "Trained AI detector"

# Heuristic weighting formula (documented in README & UI tooltip):
# AI_heuristic = 0.30 * metadata_score
#              + 0.30 * frequency_score
#              + 0.25 * residual_score
#              + 0.15 * patch_inconsistency_score
HEURISTIC_WEIGHTS = {
    "metadata": 0.30,
    "frequency": 0.30,
    "residual": 0.25,
    "patch": 0.15,
}
HEURISTIC_FORMULA_STR = (
    "0.30 × metadata + 0.30 × frequency + 0.25 × noise_residual + 0.15 × patch_inconsistency"
)

_AI_MODEL = None
_AI_MODEL_TYPE: Optional[str] = None
_LOAD_ATTEMPTED = False


def load_ai_detector() -> Optional[Any]:
    """
    Attempt once at startup to load models/ai_detector.{keras,onnx,pt}.
    Returns loaded model handle or None (falling back honestly to heuristic mode).
    """
    global _AI_MODEL, _AI_MODEL_TYPE, _LOAD_ATTEMPTED
    if _LOAD_ATTEMPTED:
        return _AI_MODEL

    _LOAD_ATTEMPTED = True

    if os.path.exists(AI_KERAS_PATH):
        try:
            import tensorflow as tf
            logger.info(f"Loading trained AI detector from {AI_KERAS_PATH}...")
            _AI_MODEL = tf.keras.models.load_model(AI_KERAS_PATH)
            _AI_MODEL_TYPE = "keras"
            logger.info("Trained AI detector (.keras) loaded successfully.")
            return _AI_MODEL
        except Exception as exc:
            logger.error(f"Failed to load {AI_KERAS_PATH}: {exc}")

    if os.path.exists(AI_ONNX_PATH):
        try:
            import onnxruntime as ort  # type: ignore
            logger.info(f"Loading trained AI detector from {AI_ONNX_PATH}...")
            _AI_MODEL = ort.InferenceSession(AI_ONNX_PATH)
            _AI_MODEL_TYPE = "onnx"
            logger.info("Trained AI detector (.onnx) loaded successfully.")
            return _AI_MODEL
        except Exception as exc:
            logger.error(f"Failed to load {AI_ONNX_PATH}: {exc}")

    if os.path.exists(AI_PT_PATH):
        try:
            import torch  # type: ignore
            logger.info(f"Loading trained AI detector from {AI_PT_PATH}...")
            _AI_MODEL = torch.jit.load(AI_PT_PATH, map_location="cpu")
            _AI_MODEL.eval()
            _AI_MODEL_TYPE = "pt"
            logger.info("Trained AI detector (.pt) loaded successfully.")
            return _AI_MODEL
        except Exception as exc:
            logger.error(f"Failed to load {AI_PT_PATH}: {exc}")

    logger.info("No trained AI detector found in models/. AI layer running in honest heuristic mode.")
    _AI_MODEL = None
    _AI_MODEL_TYPE = None
    return None


def get_ai_detector_status() -> Dict[str, Any]:
    """Report current AI detector availability without loading heavy weights unnecessarily."""
    has_file = any(os.path.exists(p) for p in (AI_KERAS_PATH, AI_ONNX_PATH, AI_PT_PATH))
    if _LOAD_ATTEMPTED:
        trained_loaded = _AI_MODEL is not None
    else:
        trained_loaded = has_file

    return {
        "mode": "trained" if trained_loaded else "heuristic",
        "mode_label": TRAINED_MODE_LABEL if trained_loaded else HEURISTIC_MODE_LABEL,
        "trained_loaded": trained_loaded,
        "model_type": _AI_MODEL_TYPE,
        "metrics_available": os.path.exists(AI_METRICS_PATH),
    }


def get_ai_metrics() -> Dict[str, Any]:
    """Return models/ai_metrics.json verbatim if present, else {'available': False}."""
    if os.path.exists(AI_METRICS_PATH):
        try:
            with open(AI_METRICS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {"available": True, "metrics": data}
        except Exception as exc:
            return {"available": False, "error": str(exc)}
    return {
        "available": False,
        "message": "AI detector not trained or evaluated yet.",
    }


def _predict_with_trained_model(pil_image: Image.Image) -> Optional[float]:
    model = load_ai_detector()
    if model is None:
        return None

    rgb = pil_image.convert("RGB")
    try:
        if _AI_MODEL_TYPE == "keras":
            in_shape = model.input_shape
            h = int(in_shape[1]) if in_shape and len(in_shape) >= 3 and in_shape[1] else 224
            w = int(in_shape[2]) if in_shape and len(in_shape) >= 3 and in_shape[2] else 224
            resized = rgb.resize((w, h), Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32) / 255.0
            batch = np.expand_dims(arr, axis=0)
            prob = float(model.predict(batch, verbose=0)[0][0])
            return float(np.clip(prob, 0.01, 0.99))

        if _AI_MODEL_TYPE == "onnx":
            input_meta = model.get_inputs()[0]
            shape = input_meta.shape
            h = int(shape[2]) if len(shape) == 4 and isinstance(shape[2], int) else 224
            w = int(shape[3]) if len(shape) == 4 and isinstance(shape[3], int) else 224
            resized = rgb.resize((w, h), Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32) / 255.0
            nchw = np.transpose(arr, (2, 0, 1))[None, ...]
            out = model.run(None, {input_meta.name: nchw})[0]
            prob = float(np.ravel(out)[0])
            return float(np.clip(prob, 0.01, 0.99))

        if _AI_MODEL_TYPE == "pt":
            import torch  # type: ignore
            resized = rgb.resize((224, 224), Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1))).unsqueeze(0)
            with torch.no_grad():
                out = model(tensor)
                prob = float(torch.sigmoid(out).flatten()[0].item()) if out.min() < 0 or out.max() > 1 else float(out.flatten()[0].item())
            return float(np.clip(prob, 0.01, 0.99))
    except Exception as exc:
        logger.error(f"Trained AI detector inference error ({_AI_MODEL_TYPE}): {exc}", exc_info=True)
    return None


def score_ai_vs_real(
    pil_image: Image.Image,
    metadata_score: float,
    frequency_score: float,
    residual_score: float,
    patch_inconsistency_score: float,
) -> Dict[str, Any]:
    """
    Compute AI-vs-Real score using trained model if present, or honest heuristic combination.

    Heuristic Formula:
      score = 0.30 * metadata_score
            + 0.30 * frequency_score
            + 0.25 * residual_score
            + 0.15 * patch_inconsistency_score
    """
    heuristic_score = float(np.clip(
        HEURISTIC_WEIGHTS["metadata"] * metadata_score
        + HEURISTIC_WEIGHTS["frequency"] * frequency_score
        + HEURISTIC_WEIGHTS["residual"] * residual_score
        + HEURISTIC_WEIGHTS["patch"] * patch_inconsistency_score,
        0.02, 0.95
    ))

    trained_prob = _predict_with_trained_model(pil_image)
    if trained_prob is not None:
        return {
            "mode": "trained",
            "mode_label": TRAINED_MODE_LABEL,
            "ai_classifier_score": round(trained_prob, 3),
            "heuristic_score": round(heuristic_score, 3),
            "formula": f"Trained {_AI_MODEL_TYPE} AI detector P(AI-generated)",
        }

    return {
        "mode": "heuristic",
        "mode_label": HEURISTIC_MODE_LABEL,
        "ai_classifier_score": round(heuristic_score, 3),
        "heuristic_score": round(heuristic_score, 3),
        "formula": HEURISTIC_FORMULA_STR,
    }
