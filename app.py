"""
app.py - ForensiScan Prototype v1 Flask Application
Image Tampering Analysis using Error Level Analysis (ELA) for Hackathon Demo.
Multi-stage screen flow: Upload → Processing → Results
"""

import base64
import io
import json
import logging
import os
import time
from typing import Dict, Any, List, Optional, Tuple

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory, Response
from PIL import Image, UnidentifiedImageError, ExifTags
from werkzeug.exceptions import RequestEntityTooLarge

from ela import generate_ela
from heatmap import generate_heatmap_and_boxes
from score import calculate_ela_score
from cnn_inference import predict_cnn_score, get_cnn_metadata, load_cnn_model, generate_gradcam
from metadata_check import inspect_metadata
from frequency_analysis import analyze_frequency_and_residual
from ai_classifier import load_ai_detector, get_ai_detector_status, get_ai_metrics, score_ai_vs_real
from classification import detect_copy_move, classify_origin_and_edit

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
logger = logging.getLogger("forensiscan")

# ── Model Preloads ─────────────────────────────────────────────────────────────
try:
    load_cnn_model()
except Exception as e:
    logger.warning(f"CNN preload deferred: {e}")

try:
    load_ai_detector()
except Exception as e:
    logger.warning(f"AI detector preload deferred: {e}")

# ── Flask App ──────────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder="static", static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
app.config["JSON_SORT_KEYS"] = False

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
REJECTED_EXTENSIONS = {"gif", "mp4", "avi", "mov", "mkv", "webm", "webp", "bmp", "tiff", "svg"}

BASE_DIR = os.path.abspath(os.path.dirname(__file__))


# ── Helpers ────────────────────────────────────────────────────────────────────

def allowed_file(filename: str) -> bool:
    if "." not in filename:
        return False
    return filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def get_file_extension(filename: str) -> str:
    return filename.rsplit(".", 1)[1].lower() if "." in filename else ""


def pil_to_base64(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    buf.seek(0)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def extract_exif(pil_image: Image.Image, filename: str) -> Dict[str, Any]:
    """
    Extract human-readable EXIF metadata from a PIL image.
    Returns a dict with keys: has_exif, fields (list of {tag, value}),
    gps_present, software_editor_flag, note.
    """
    result: Dict[str, Any] = {
        "has_exif": False,
        "fields": [],
        "gps_present": False,
        "software_editor_flag": False,
        "note": "EXIF can be faked or removed – treat it as a hint only."
    }
    try:
        raw_exif = pil_image._getexif()  # type: ignore[attr-defined]
        if not raw_exif:
            return result
        result["has_exif"] = True
        EDITOR_KEYWORDS = ["photoshop", "lightroom", "gimp", "paint", "affinity",
                           "canva", "pixelmator", "snapseed", "vsco", "facetune"]
        for tag_id, value in raw_exif.items():
            tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
            if tag_name == "GPSInfo":
                result["gps_present"] = True
                result["fields"].append({"tag": "GPS", "value": "GPS coordinates present"})
                continue
            if isinstance(value, bytes):
                try:
                    value = value.decode("utf-8", errors="replace").strip("\x00")
                except Exception:
                    value = repr(value)
            str_val = str(value)
            if tag_name == "Software":
                lower_val = str_val.lower()
                if any(kw in lower_val for kw in EDITOR_KEYWORDS):
                    result["software_editor_flag"] = True
                result["fields"].append({"tag": tag_name, "value": str_val})
            elif tag_name in ("Make", "Model", "DateTime", "DateTimeOriginal",
                              "DateTimeDigitized", "ExposureTime", "FNumber",
                              "ISOSpeedRatings", "FocalLength", "Flash",
                              "ColorSpace", "PixelXDimension", "PixelYDimension",
                              "Orientation", "Copyright", "Artist"):
                result["fields"].append({"tag": tag_name, "value": str_val})
    except Exception as exc:
        logger.debug(f"EXIF extraction skipped: {exc}")
    return result


def compute_roi_stats(
    roi_list: List[Dict[str, int]],
    ela_gray: np.ndarray,
    orig_shape: Tuple[int, int]
) -> List[Dict[str, Any]]:
    """
    For each bounding box in roi_list, compute mean/max ELA error and strength label.
    ela_gray: H×W uint8 grayscale of the ELA image.
    """
    h, w = orig_shape
    total_px = max(1, h * w)
    enriched = []
    for roi in roi_list:
        x, y, bw, bh = roi["x"], roi["y"], roi["width"], roi["height"]
        x2 = min(w, x + bw)
        y2 = min(h, y + bh)
        patch = ela_gray[y:y2, x:x2]
        if patch.size == 0:
            mean_err = max_err = 0.0
        else:
            mean_err = float(np.mean(patch))
            max_err = float(np.max(patch))
        area_px = int(bw * bh)
        area_pct = round(100.0 * area_px / total_px, 2)
        strength = "Low" if mean_err < 60 else ("Medium" if mean_err < 120 else "High")
        enriched.append({
            "region_id": roi["region_id"],
            "x": x, "y": y,
            "width": bw, "height": bh,
            "area_px": area_px,
            "area_pct": area_pct,
            "mean_ela_error": round(mean_err, 1),
            "max_ela_error": round(max_err, 1),
            "strength": strength
        })
    return enriched


def compute_edge_warning(ela_gray: np.ndarray, binary_mask: np.ndarray) -> Optional[str]:
    """
    Use Canny edge density in/around flagged regions to detect potential
    false-positive from high-contrast edges or texture.
    Returns a warning string if edge density in flagged areas is high.
    """
    try:
        edges = cv2.Canny(ela_gray, threshold1=50, threshold2=150)
        # Dilate mask slightly so we check around regions too
        k = np.ones((15, 15), np.uint8)
        dilated = cv2.dilate(binary_mask, k, iterations=1)

        roi_pixels = int(np.sum(dilated > 0))
        if roi_pixels == 0:
            return None
        edge_in_roi = int(np.sum((edges > 0) & (dilated > 0)))
        edge_density = edge_in_roi / roi_pixels
        if edge_density > 0.18:
            return (
                "High-contrast edges or texture may be causing a false signal "
                f"(edge density in flagged regions: {edge_density:.0%})."
            )
    except Exception as exc:
        logger.debug(f"Edge warning computation failed: {exc}")
    return None


def compute_agreement_label(
    heuristic_score: float,
    cnn_score: Optional[float],
    cnn_status: str
) -> str:
    """
    Returns 'ELA and CNN agree' | 'ELA and CNN disagree' | 'ELA only'.
    Agreement: both above 0.5 or both at/below 0.5.
    """
    if cnn_score is None or cnn_status != "online":
        return "ELA only"
    h_high = heuristic_score >= 0.5
    c_high = cnn_score >= 0.5
    return "ELA and CNN agree" if h_high == c_high else "ELA and CNN disagree"


# ── Error Handlers ─────────────────────────────────────────────────────────────

@app.errorhandler(RequestEntityTooLarge)
def handle_too_large(e):
    return jsonify({"error": "File size exceeds the 10 MB limit."}), 413


@app.errorhandler(404)
def handle_404(e):
    return jsonify({"error": "Not found"}), 404


@app.errorhandler(500)
def handle_500(e):
    logger.error(f"Internal error: {e}", exc_info=True)
    return jsonify({"error": "Internal server error during forensic processing."}), 500


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/health", methods=["GET"])
def health_check():
    cnn_meta = get_cnn_metadata()
    cnn_active = (cnn_meta.get("status") == "active")
    ai_status = get_ai_detector_status()
    return jsonify({
        "status": "ok",
        "cnn_model": "online" if cnn_active else "in training",
        "cnn_active": cnn_active,
        "cnn_metadata": cnn_meta,
        "ai_detector": ai_status,
        "prototype_version": "v1.0.0",
        "supported_formats": ["JPEG", "JPG", "PNG"],
        "max_upload_size_mb": 10
    }), 200


@app.route("/api/ai-metrics", methods=["GET"])
def ai_metrics():
    """Return models/ai_metrics.json if present, else {'available': False}."""
    return jsonify(get_ai_metrics()), 200


@app.route("/api/metrics", methods=["GET"])
def get_metrics():
    """
    Return real CNN evaluation metrics from models/metrics.json if present.
    Never return fake numbers.
    """
    metrics_path = os.path.join(BASE_DIR, "models", "metrics.json")
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return jsonify({"status": "available", "metrics": data}), 200
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500
    # Provide metadata-level info from model_metadata.json
    meta_path = os.path.join(BASE_DIR, "models", "model_metadata.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            return jsonify({
                "status": "partial",
                "message": "Full evaluation metrics not yet available. Showing training metadata.",
                "metadata": meta
            }), 200
        except Exception:
            pass
    return jsonify({
        "status": "unavailable",
        "message": "CNN not trained or evaluated yet."
    }), 200


@app.route("/api/analyze", methods=["POST"])
def analyze_image():
    """
    POST /api/analyze
    Accepts: multipart/form-data
      - image: file (JPEG/PNG, max 10 MB)
      - quality: int 50-100 (default 90)
      - overlay_type: 'ela' | 'gradcam' (gradcam is noop without CNN Grad-CAM)
      - overlay_opacity: float 0-1 (default 0.52)

    Returns extended JSON with score breakdown, agreement status, EXIF,
    ROI stats, per-stage timings, edge warnings, and model_loaded flag.
    """
    t0 = time.perf_counter()
    stage_times: Dict[str, float] = {}
    logger.info("Received image analysis request")

    # ── 1. Validate input ──────────────────────────────────────────────────────
    if "image" not in request.files:
        return jsonify({"error": "No 'image' field in request."}), 400

    file = request.files["image"]
    if not file or not file.filename.strip():
        return jsonify({"error": "No file selected."}), 400

    filename = file.filename
    ext = get_file_extension(filename)

    if ext in REJECTED_EXTENSIONS:
        return jsonify({
            "error": f"Unsupported format '.{ext}'. Only static JPEG and PNG are accepted."
        }), 400
    if not allowed_file(filename):
        return jsonify({
            "error": f"Invalid file type '.{ext}'. Only .jpg, .jpeg, .png are supported."
        }), 400

    # ── Parameters ────────────────────────────────────────────────────────────
    try:
        quality = int(request.form.get("quality", 90))
        quality = max(50, min(100, quality))
    except (ValueError, TypeError):
        quality = 90

    try:
        overlay_opacity = float(request.form.get("overlay_opacity", 0.52))
        overlay_opacity = max(0.0, min(1.0, overlay_opacity))
    except (ValueError, TypeError):
        overlay_opacity = 0.52

    overlay_type = request.form.get("overlay_type", "ela").lower()

    warnings: List[str] = []

    try:
        # ── 2. Load image ──────────────────────────────────────────────────────
        t_read = time.perf_counter()
        file_bytes = file.read()
        file_size_bytes = len(file_bytes)
        file_size_kb = round(file_size_bytes / 1024.0, 1)

        image_stream = io.BytesIO(file_bytes)
        pil_image = Image.open(image_stream)
        pil_image.load()  # fully load so EXIF is accessible
        detected_format = (pil_image.format or ext).upper()
        width, height = pil_image.size
        channels = len(pil_image.getbands())
        original_mode = pil_image.mode
        megapixels = round(width * height / 1_000_000, 2)

        if width < 300 or height < 300:
            warnings.append(
                f"Image resolution is very small ({width}×{height} px). "
                "Low-resolution images reduce ELA and frequency analysis reliability."
            )

        if channels == 1 or original_mode in ("L", "LA"):
            warnings.append(
                "Grayscale image detected: cross-channel RGB noise correlation is unavailable."
            )

        is_png = (detected_format == "PNG" or ext == "png")
        stage_times["load_ms"] = round((time.perf_counter() - t_read) * 1000, 1)

        # ── 3. Deep Metadata & EXIF inspection ─────────────────────────────────
        t_exif = time.perf_counter()
        meta_res = inspect_metadata(pil_image, file_bytes, filename)
        exif_data = {
            "has_exif": meta_res["has_exif"],
            "fields": meta_res["exif_fields"],
            "gps_present": meta_res["gps_present"],
            "software_editor_flag": meta_res["software_editor_flag"],
            "note": meta_res["caveat"],
        }
        if meta_res.get("software_editor_flag"):
            warnings.append(
                "Metadata Software field names an image editor. "
                "This does not confirm tampering, but is worth noting."
            )
        if meta_res.get("stripped") == "true":
            warnings.append(
                "Camera EXIF metadata is missing or stripped (common on web downloads and screenshots)."
            )
        stage_times["exif_ms"] = round((time.perf_counter() - t_exif) * 1000, 1)
        stage_times["metadata_ms"] = stage_times["exif_ms"]

        # ── 4. ELA ────────────────────────────────────────────────────────────
        t_ela = time.perf_counter()
        ela_img, raw_diff, ela_warnings, scale_factor, max_diff = generate_ela(
            pil_image, quality=quality, is_png=is_png
        )
        warnings.extend(ela_warnings)
        stage_times["ela_ms"] = round((time.perf_counter() - t_ela) * 1000, 1)

        # ── 5. Heatmap + boxes ────────────────────────────────────────────────
        t_heat = time.perf_counter()
        heatmap_overlay, boxes_overlay, binary_mask, bounding_boxes = \
            generate_heatmap_and_boxes(
                original_image=pil_image,
                ela_image=ela_img,
                colormap_type="INFERNO",
                alpha=overlay_opacity
            )
        stage_times["heatmap_ms"] = round((time.perf_counter() - t_heat) * 1000, 1)

        # ── 6. ROI stats + edge warning ───────────────────────────────────────
        ela_gray = cv2.cvtColor(np.asarray(ela_img), cv2.COLOR_RGB2GRAY)
        roi_stats = compute_roi_stats(bounding_boxes, ela_gray, (height, width))
        edge_warn = compute_edge_warning(ela_gray, binary_mask)
        if edge_warn:
            warnings.append(edge_warn)

        # ── 7. CNN inference ──────────────────────────────────────────────────
        t_cnn = time.perf_counter()
        cnn_score, cnn_status, cnn_details = predict_cnn_score(ela_img)
        stage_times["cnn_ms"] = round((time.perf_counter() - t_cnn) * 1000, 1)
        model_loaded = (cnn_status == "online")

        # Optional Grad-CAM overlay if requested and CNN is loaded
        if overlay_type == "gradcam" and model_loaded:
            try:
                gradcam_map = generate_gradcam(ela_img, (width, height))
                if gradcam_map is not None:
                    grad_bgr = cv2.applyColorMap(gradcam_map, cv2.COLORMAP_INFERNO)
                    grad_rgb = cv2.cvtColor(grad_bgr, cv2.COLOR_BGR2RGB)
                    orig_np = np.asarray(pil_image.convert("RGB") if pil_image.mode != "RGB" else pil_image)
                    clamped_a = max(0.1, min(0.9, overlay_opacity))
                    blended = cv2.addWeighted(orig_np, 1.0 - clamped_a, grad_rgb, clamped_a, 0)
                    heatmap_overlay = Image.fromarray(blended, mode="RGB")
            except Exception as e:
                logger.warning(f"Grad-CAM overlay blending skipped: {e}")

        # ── 8. Score + agreement ──────────────────────────────────────────────
        suspicion_score, heuristic_label, score_details = calculate_ela_score(
            raw_diff=raw_diff,
            amplified_ela=np.asarray(ela_img),
            bounding_boxes=bounding_boxes,
            cnn_score=cnn_score,
            cnn_details=cnn_details
        )

        agreement = compute_agreement_label(
            score_details["heuristic_score"], cnn_score, cnn_status
        )

        # Verdict wording: use Authentic/Tampered only when CNN is present
        if model_loaded:
            verdict = "Tampered" if suspicion_score >= 0.65 else \
                      ("Inconclusive" if suspicion_score >= 0.35 else "Likely Authentic")
        else:
            verdict = heuristic_label  # "Low / Medium / High suspicion"

        # ── 8b. Frequency, Residual, Patch, Copy-Move & AI Classification ─────
        t_freq = time.perf_counter()
        freq_res = analyze_frequency_and_residual(pil_image)
        stage_times["frequency_ms"] = round((time.perf_counter() - t_freq) * 1000, 1)

        t_cm = time.perf_counter()
        copy_move_res = detect_copy_move(pil_image)
        stage_times["copy_move_ms"] = round((time.perf_counter() - t_cm) * 1000, 1)

        t_aic = time.perf_counter()
        ai_score_res = score_ai_vs_real(
            pil_image=pil_image,
            metadata_score=meta_res["metadata_score"],
            frequency_score=freq_res["frequency_score"],
            residual_score=freq_res["residual_score"],
            patch_inconsistency_score=freq_res["patch_inconsistency_score"],
        )

        prelim_info = {
            "width": width,
            "height": height,
            "channels": channels,
            "color_mode": original_mode,
            "detected_format": detected_format,
        }
        ai_cls = classify_origin_and_edit(
            metadata_res=meta_res,
            freq_res=freq_res,
            ai_res=ai_score_res,
            copy_move_res=copy_move_res,
            ela_score=score_details["heuristic_score"],
            tamper_score=suspicion_score,
            cnn_score=cnn_score,
            cnn_loaded=model_loaded,
            ela_rois=roi_stats,
            image_info=prelim_info,
            warnings=warnings,
        )
        stage_times["ai_classify_ms"] = round((time.perf_counter() - t_aic) * 1000, 1)

        ai_analysis: Dict[str, Any] = {
            "origin": ai_cls["origin"],
            "edit_type": ai_cls["edit_type"],
            "combined_summary": ai_cls["combined_summary"],
            "signals": {
                "metadata_score": meta_res["metadata_score"],
                "frequency_score": freq_res["frequency_score"],
                "residual_score": freq_res["residual_score"],
                "patch_inconsistency_score": freq_res["patch_inconsistency_score"],
                "patch_uniformity_score": freq_res["patch_uniformity_score"],
                "ai_classifier_score": ai_score_res["ai_classifier_score"],
                "formula": ai_score_res["formula"],
            },
            "frequency_stats": freq_res["stats"],
            "metadata_findings": {
                "ai_indicators": meta_res["ai_indicators"],
                "editor_indicators": meta_res["editor_indicators"],
                "ai_indicator": meta_res["ai_indicator"],
                "editor_indicator": meta_res["editor_indicator"],
                "camera_info": meta_res["camera_info"],
                "stripped": meta_res["stripped"],
                "evidence": meta_res["evidence"],
                "caveat": meta_res["caveat"],
            },
            "images": freq_res["images"],
            "flagged_patches": freq_res["flagged_patches"],
            "copy_move": copy_move_res,
            "stage_times": {
                "metadata_ms": stage_times["metadata_ms"],
                "frequency_ms": stage_times["frequency_ms"],
                "copy_move_ms": stage_times["copy_move_ms"],
                "ai_classify_ms": stage_times["ai_classify_ms"],
            },
        }

        # ── 9. Encode images ──────────────────────────────────────────────────
        orig_rgb = pil_image.convert("RGB") if pil_image.mode != "RGB" else pil_image
        orig_b64     = pil_to_base64(orig_rgb, "JPEG")
        ela_b64      = pil_to_base64(ela_img, "PNG")
        heatmap_b64  = pil_to_base64(heatmap_overlay, "PNG")
        boxes_b64    = pil_to_base64(boxes_overlay, "PNG")

        processing_time_ms = round((time.perf_counter() - t0) * 1000, 2)
        stage_times["total_ms"] = processing_time_ms

        # ── 10. Build response ────────────────────────────────────────────────
        image_info = {
            "filename": filename,
            "detected_format": detected_format,
            "width": width,
            "height": height,
            "resolution": f"{width} × {height}",
            "megapixels": megapixels,
            "file_size_kb": file_size_kb,
            "color_mode": original_mode,
            "channels": channels,
            "ela_quality_used": quality,
            "ela_amplification_scale": round(scale_factor, 2),
            "max_pixel_difference": max_diff,
            "detected_regions_count": len(bounding_boxes)
        }

        score_breakdown = {
            "final_score": suspicion_score,
            "ela_heuristic_score": score_details["heuristic_score"],
            "cnn_score": cnn_score,
            "formula": (
                "final = 0.5 × CNN + 0.5 × ELA_heuristic (when CNN online); "
                "final = ELA_heuristic (when CNN offline)"
            ),
            "engine": score_details["metric_type"]
        }

        response_data: Dict[str, Any] = {
            "status": "success",
            # Images
            "original_image": orig_b64,
            "ela_image": ela_b64,
            "heatmap_overlay": heatmap_b64,
            "boxes_overlay": boxes_b64,
            # Scores
            "suspicion_score": suspicion_score,
            "heuristic_label": heuristic_label,
            "verdict": verdict,
            "score_breakdown": score_breakdown,
            "score_details": score_details,
            "agreement": agreement,
            # CNN
            "cnn_score": cnn_score,
            "cnn_status": cnn_status,
            "cnn_details": cnn_details,
            "model_loaded": model_loaded,
            # AI vs Non-AI layer
            "ai_analysis": ai_analysis,
            # Metadata
            "image_info": image_info,
            "exif": exif_data,
            "roi_list": roi_stats,
            "bounding_boxes": bounding_boxes,
            # Timing
            "processing_time_ms": processing_time_ms,
            "stage_times": stage_times,
            "target_time_met": processing_time_ms < 2000.0,
            # Settings used
            "settings": {
                "ela_quality": quality,
                "overlay_type": overlay_type,
                "overlay_opacity": overlay_opacity
            },
            "warnings": warnings,
            "disclaimer": (
                "ELA is a clue, not proof of tampering. "
                "Sharp edges and texture can also glow."
            )
        }

        logger.info(
            f"Analysis complete: {filename} | score={suspicion_score} ({verdict}) | "
            f"{processing_time_ms:.0f} ms | CNN={cnn_status}"
        )
        return jsonify(response_data), 200

    except UnidentifiedImageError:
        logger.warning(f"Unrecognized image format: {filename}")
        return jsonify({
            "error": "File could not be recognized as a valid image. Ensure it is a valid JPEG or PNG."
        }), 400
    except Exception as exc:
        logger.error(f"Processing error: {exc}", exc_info=True)
        return jsonify({"error": f"An error occurred: {str(exc)}"}), 500


@app.route("/api/report", methods=["POST"])
def generate_pdf_report():
    """
    POST /api/report
    Accepts JSON body with the cached analysis result from /api/analyze.
    Returns a PDF binary (application/pdf) built with ReportLab.
    """
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.units import cm
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.enums import TA_CENTER, TA_LEFT
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
            HRFlowable, Image as RLImage
        )
    except ImportError:
        return jsonify({"error": "reportlab not installed. Run: pip install reportlab"}), 500

    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "No JSON body provided."}), 400

    buf = io.BytesIO()

    # ── Document setup ─────────────────────────────────────────────────────────
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        topMargin=1.5*cm, bottomMargin=2*cm,
        leftMargin=2*cm, rightMargin=2*cm
    )

    import html as _html
    def _esc(val: Any) -> str:
        return _html.escape(str(val or "—"))

    styles = getSampleStyleSheet()
    CYAN_DARK = colors.HexColor("#0284C7")
    CYAN = colors.HexColor("#00CFFF")
    RED = colors.HexColor("#E11D48")
    ORANGE = colors.HexColor("#C2410C")
    WHITE = colors.white
    DARK_TEXT = colors.HexColor("#1E293B")
    MUTED_TEXT = colors.HexColor("#475569")

    H1 = ParagraphStyle("H1", fontSize=18, textColor=CYAN_DARK,
                         fontName="Helvetica-Bold", spaceAfter=6, alignment=TA_CENTER)
    H2 = ParagraphStyle("H2", fontSize=12.5, textColor=CYAN_DARK,
                         fontName="Helvetica-Bold", spaceBefore=12, spaceAfter=5)
    H3 = ParagraphStyle("H3", fontSize=10.5, textColor=DARK_TEXT,
                         fontName="Helvetica-Bold", spaceBefore=8, spaceAfter=3)
    BODY = ParagraphStyle("Body", fontSize=10, textColor=DARK_TEXT,
                           fontName="Helvetica", spaceAfter=4, leading=14)
    SMALL = ParagraphStyle("Small", fontSize=8.5, textColor=MUTED_TEXT,
                            fontName="Helvetica", spaceAfter=3, leading=11)
    WARN_S = ParagraphStyle("Warn", fontSize=9.5, textColor=ORANGE,
                              fontName="Helvetica-Oblique", spaceAfter=4, leading=13)
    FOOTER_S = ParagraphStyle("Footer", fontSize=8.5, textColor=MUTED_TEXT,
                               fontName="Helvetica", alignment=TA_CENTER, spaceAfter=2)

    story = []

    # ── Title ──────────────────────────────────────────────────────────────────
    story.append(Paragraph("FORENSISCAN — Forensic Image Analysis Report", H1))
    story.append(Paragraph(
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} UTC+5:30 | Prototype v1.0",
        ParagraphStyle("Sub", fontSize=9, textColor=MUTED_TEXT, alignment=TA_CENTER)
    ))
    story.append(HRFlowable(width="100%", thickness=1, color=CYAN_DARK))
    story.append(Spacer(1, 0.3*cm))

    # ── 1. Verdict & Score (Tampering) ─────────────────────────────────────────
    story.append(Paragraph("1. Tampering Verdict &amp; Score", H2))
    verdict = data.get("verdict", data.get("heuristic_label", "—"))
    score = data.get("suspicion_score", 0)
    agreement = data.get("agreement", "—")
    sb = data.get("score_breakdown", {})

    tdata = [
        ["Verdict", verdict],
        ["Final Score", f"{score:.2f} / 1.00"],
        ["ELA Heuristic Score", f"{sb.get('ela_heuristic_score', '—')}"],
        ["CNN Score", f"{sb.get('cnn_score', 'Not available')}"],
        ["Score Formula", sb.get("formula", "—")],
        ["Engine", sb.get("engine", "—")],
        ["Agreement", agreement],
    ]
    t = Table(tdata, colWidths=[5.5*cm, 11*cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#0D1829")),
        ("BACKGROUND", (1, 0), (1, -1), colors.HexColor("#111827")),
        ("TEXTCOLOR", (0, 0), (-1, -1), WHITE),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.HexColor("#0D1829"), colors.HexColor("#111827")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#1E3A5F")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.3*cm))

    # ── 2. AI vs Non-AI Forensic Analysis ──────────────────────────────────────
    ai_an = data.get("ai_analysis")
    if ai_an:
        story.append(Paragraph("2. AI vs Non-AI Forensic Analysis", H2))
        origin = ai_an.get("origin", {})
        edit_t = ai_an.get("edit_type", {})
        sigs = ai_an.get("signals", {})
        mfind = ai_an.get("metadata_findings", {})

        ai_summary_rows = [
            ["Origin Verdict", f"{origin.get('verdict', '—')} ({origin.get('confidence', 0):.2f} · {origin.get('confidence_label', '—')})"],
            ["Edit-Type Verdict", f"{edit_t.get('verdict', '—')} ({edit_t.get('confidence', 0):.2f} · {edit_t.get('confidence_label', '—')})"],
            ["Classifier Mode", origin.get("mode_label", "Heuristic estimate, no trained AI detector loaded")],
            ["Combined Summary", ai_an.get("combined_summary", "—")],
            ["Scoring Formula", sigs.get("formula", "—")],
        ]
        t_ai = Table(ai_summary_rows, colWidths=[5.5*cm, 11*cm])
        t_ai.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#0D1829")),
            ("BACKGROUND", (1, 0), (1, -1), colors.HexColor("#111827")),
            ("TEXTCOLOR", (0, 0), (-1, -1), WHITE),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9.5),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#1E3A5F")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(t_ai)
        story.append(Spacer(1, 0.25*cm))

        # Signal Breakdown Table
        story.append(Paragraph("AI Forensic Signal Breakdown", H3))
        sig_rows = [
            ["Signal", "Score (0.00–1.00)", "Role"],
            ["Metadata Provenance", f"{sigs.get('metadata_score', 0):.3f}", "C2PA / EXIF / AI & Editor markers"],
            ["2D FFT Spectrum", f"{sigs.get('frequency_score', 0):.3f}", "Radial falloff & periodic peaks"],
            ["Noise Residual", f"{sigs.get('residual_score', 0):.3f}", "Variance, kurtosis & channel correlation"],
            ["Patch Consistency", f"{sigs.get('patch_inconsistency_score', 0):.3f}", "Localized inpainting / divergence"],
            ["AI Classifier Output", f"{sigs.get('ai_classifier_score', 0):.3f}", origin.get("mode", "heuristic").upper()],
        ]
        t_sig = Table(sig_rows, colWidths=[5*cm, 3.5*cm, 8*cm])
        t_sig.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A5F")),
            ("TEXTCOLOR", (0, 0), (-1, -1), WHITE),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#1E3A5F")),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.HexColor("#0D1829"), colors.HexColor("#111827")]),
        ]))
        story.append(t_sig)
        story.append(Spacer(1, 0.2*cm))

        # Metadata findings
        ai_inds = ", ".join(mfind.get("ai_indicators", [])) or "None detected"
        ed_inds = ", ".join(mfind.get("editor_indicators", [])) or "None detected"
        story.append(Paragraph(
            f"<b>Metadata Findings:</b> Stripped={_esc(mfind.get('stripped', 'unknown'))} | "
            f"AI Indicators: {_esc(ai_inds)} | Editor Tags: {_esc(ed_inds)}",
            BODY
        ))

        # Evidence Lists
        if origin.get("evidence"):
            story.append(Paragraph("Origin Evidence:", H3))
            for ev in origin["evidence"][:6]:
                story.append(Paragraph(f"• {_esc(ev)}", BODY))
        if edit_t.get("evidence"):
            story.append(Paragraph("Edit-Type Evidence:", H3))
            for ev in edit_t["evidence"][:6]:
                story.append(Paragraph(f"• {_esc(ev)}", BODY))

        # 3 AI Analysis Plots (Power Spectrum, Residual Map, Patch Heatmap)
        ai_imgs = ai_an.get("images", {})
        ai_img_keys = [
            ("power_spectrum", "2D FFT & Radial Power Spectrum"),
            ("residual_map", "Noise Residual Map"),
            ("patch_heatmap", "Local Patch Inconsistency Heatmap"),
        ]
        ai_rl_imgs = []
        ai_rl_lbls = []
        for k, lbl in ai_img_keys:
            b64 = ai_imgs.get(k, "")
            if b64 and "base64," in b64:
                raw = base64.b64decode(b64.split("base64,")[1])
                ai_rl_imgs.append(RLImage(io.BytesIO(raw), width=5.3*cm, height=4.0*cm, kind="proportional"))
                ai_rl_lbls.append(Paragraph(lbl, SMALL))
        if ai_rl_imgs:
            story.append(Spacer(1, 0.15*cm))
            t_ai_imgs = Table([ai_rl_imgs, ai_rl_lbls], colWidths=[5.5*cm]*len(ai_rl_imgs))
            t_ai_imgs.setStyle(TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ]))
            story.append(t_ai_imgs)

        # Caveats
        story.append(Spacer(1, 0.15*cm))
        story.append(Paragraph(
            "<b>Caveats:</b> Metadata can be stripped or faked. AI detection is probabilistic, "
            "not proof — especially on heavily compressed, resized, or screenshotted images.",
            WARN_S
        ))
        story.append(Spacer(1, 0.3*cm))

    # ── 3. Image metadata ──────────────────────────────────────────────────────
    story.append(Paragraph("3. Image Metadata", H2))
    info = data.get("image_info", {})
    meta_rows = [
        ["Filename", info.get("filename", "—")],
        ["Format", info.get("detected_format", "—")],
        ["Resolution", info.get("resolution", "—")],
        ["Megapixels", f"{info.get('megapixels', '—')} MP"],
        ["File Size", f"{info.get('file_size_kb', '—')} KB"],
        ["Color Mode", info.get("color_mode", "—")],
        ["ELA Quality Used", str(info.get("ela_quality_used", "—"))],
        ["ELA Amplification", f"{info.get('ela_amplification_scale', '—')}×"],
        ["Detected ROIs", str(info.get("detected_regions_count", 0))],
    ]
    t2 = Table(meta_rows, colWidths=[5.5*cm, 11*cm])
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#0D1829")),
        ("BACKGROUND", (1, 0), (1, -1), colors.HexColor("#111827")),
        ("TEXTCOLOR", (0, 0), (-1, -1), WHITE),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#1E3A5F")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t2)
    story.append(Spacer(1, 0.3*cm))

    # ── 4. EXIF ────────────────────────────────────────────────────────────────
    story.append(Paragraph("4. EXIF Information", H2))
    exif = data.get("exif", {})
    story.append(Paragraph(
        "⚠ EXIF can be faked or removed – treat it as a hint only.",
        WARN_S
    ))
    if exif.get("has_exif"):
        exif_rows = [["Tag", "Value"]] + \
                    [[f["tag"], str(f["value"])[:80]] for f in exif.get("fields", [])]
        if exif.get("gps_present"):
            exif_rows.append(["GPS", "GPS coordinates present"])
        if exif.get("software_editor_flag"):
            exif_rows.append(["⚠ Editor Detected", "Software field mentions an image editor"])
        t3 = Table(exif_rows, colWidths=[5*cm, 11.5*cm])
        t3.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A5F")),
            ("TEXTCOLOR", (0, 0), (-1, -1), WHITE),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#1E3A5F")),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.HexColor("#0D1829"), colors.HexColor("#111827")]),
        ]))
        story.append(t3)
    else:
        story.append(Paragraph("No EXIF metadata found in this image.", BODY))
    story.append(Spacer(1, 0.3*cm))

    # ── 5. ROI Table ───────────────────────────────────────────────────────────
    story.append(Paragraph("5. Detected Regions of Interest (ROIs)", H2))
    roi_list = data.get("roi_list", [])
    if roi_list:
        roi_rows = [["ID", "Position (x,y)", "Size (w×h)", "Area px", "Area %",
                      "Mean ELA", "Max ELA", "Strength"]]
        for r in roi_list:
            roi_rows.append([
                f"#{r['region_id']}",
                f"({r['x']}, {r['y']})",
                f"{r['width']} × {r['height']}",
                str(r['area_px']),
                f"{r['area_pct']}%",
                f"{r['mean_ela_error']}",
                f"{r['max_ela_error']}",
                r['strength']
            ])
        t4 = Table(roi_rows, colWidths=[1.2*cm, 2.8*cm, 2.5*cm, 2*cm,
                                        1.8*cm, 2.2*cm, 2.2*cm, 1.8*cm])
        t4.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A5F")),
            ("TEXTCOLOR", (0, 0), (-1, -1), WHITE),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#1E3A5F")),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.HexColor("#0D1829"), colors.HexColor("#111827")]),
        ]))
        story.append(t4)
    else:
        story.append(Paragraph("No significant ROIs detected.", BODY))
    story.append(Spacer(1, 0.3*cm))

    # ── 6. Forensic images ─────────────────────────────────────────────────────
    story.append(Paragraph("6. Tampering Forensic Images", H2))
    image_keys = [
        ("original_image", "Original Image"),
        ("ela_image", "ELA Map"),
        ("heatmap_overlay", "Heatmap Overlay"),
        ("boxes_overlay", "Highlighted Regions"),
    ]
    img_table_data = []
    img_table_labels = []
    for key, label in image_keys:
        b64 = data.get(key, "")
        if b64 and "base64," in b64:
            raw = base64.b64decode(b64.split("base64,")[1])
            pil_buf = io.BytesIO(raw)
            rl_img = RLImage(pil_buf, width=7.5*cm, height=5.5*cm, kind="proportional")
            img_table_data.append(rl_img)
            img_table_labels.append(label)
    if img_table_data:
        rows = [img_table_data[i:i+2] for i in range(0, len(img_table_data), 2)]
        label_rows = [img_table_labels[i:i+2] for i in range(0, len(img_table_labels), 2)]
        combined = []
        for imgs, lbls in zip(rows, label_rows):
            combined.append(imgs)
            combined.append([Paragraph(l, SMALL) for l in lbls])
        t5 = Table(combined, colWidths=[8.5*cm, 8.5*cm])
        t5.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ]))
        story.append(t5)
    story.append(Spacer(1, 0.3*cm))

    # ── 7. Timing ─────────────────────────────────────────────────────────────
    story.append(Paragraph("7. Processing Performance", H2))
    st = data.get("stage_times", {})
    ptotal = data.get("processing_time_ms", 0)
    target_met = "✓ Met" if data.get("target_time_met") else "✗ Missed"
    timing_rows = [
        ["Total processing time", f"{ptotal:.0f} ms"],
        ["< 2 s target", target_met],
        ["ELA stage", f"{st.get('ela_ms', '—')} ms"],
        ["Heatmap stage", f"{st.get('heatmap_ms', '—')} ms"],
        ["CNN inference", f"{st.get('cnn_ms', '—')} ms"],
        ["Metadata / EXIF", f"{st.get('metadata_ms', st.get('exif_ms', '—'))} ms"],
        ["Frequency & Residual", f"{st.get('frequency_ms', '—')} ms"],
        ["Copy-Move ORB", f"{st.get('copy_move_ms', '—')} ms"],
        ["AI Classification", f"{st.get('ai_classify_ms', '—')} ms"],
    ]
    t6 = Table(timing_rows, colWidths=[6*cm, 10.5*cm])
    t6.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#0D1829")),
        ("BACKGROUND", (1, 0), (1, -1), colors.HexColor("#111827")),
        ("TEXTCOLOR", (0, 0), (-1, -1), WHITE),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#1E3A5F")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t6)
    story.append(Spacer(1, 0.3*cm))

    # ── 8. Warnings ───────────────────────────────────────────────────────────
    wslist = data.get("warnings", [])
    if wslist:
        story.append(Paragraph("8. Diagnostic Warnings", H2))
        for w in wslist:
            story.append(Paragraph(f"⚠ {_esc(w)}", WARN_S))
        story.append(Spacer(1, 0.3*cm))

    # ── Disclaimer ────────────────────────────────────────────────────────────
    story.append(HRFlowable(width="100%", thickness=0.5, color=CYAN))
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph(
        "ELA is a clue, not proof of tampering. Sharp edges, texture, "
        "and repeated JPEG compression can also create ELA artifacts.",
        WARN_S
    ))

    # ── Settings used ─────────────────────────────────────────────────────────
    settings = data.get("settings", {})
    story.append(Paragraph(
        f"Settings: ELA Quality={settings.get('ela_quality', 90)}, "
        f"Overlay Type={settings.get('overlay_type', 'ela')}, "
        f"Overlay Opacity={settings.get('overlay_opacity', 0.52):.0%}",
        SMALL
    ))
    story.append(Spacer(1, 0.4*cm))

    # ── Footer ────────────────────────────────────────────────────────────────
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#1E3A5F")))
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph(
        "ForensiScan Prototype v1.0 — Digital Media Forensics &amp; Image Integrity Lab",
        FOOTER_S
    ))
    story.append(Paragraph(
        "Team H8 | CSE-H | Guide: G. Rubiya",
        FOOTER_S
    ))
    story.append(Paragraph(
        "S. Tejaswini (2117250020472) · S. Soundarya (2117250020428) · S. Sunil (2117250020454)",
        FOOTER_S
    ))

    # ── Build PDF ──────────────────────────────────────────────────────────────
    doc.build(story)
    buf.seek(0)
    return Response(
        buf.getvalue(),
        mimetype="application/pdf",
        headers={
            "Content-Disposition": "attachment; filename=forensiscan_report.pdf",
            "Content-Type": "application/pdf"
        }
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    logger.info("Starting ForensiScan prototype v1 server on port %s", port)
    app.run(host="0.0.0.0", port=port, debug=False)
