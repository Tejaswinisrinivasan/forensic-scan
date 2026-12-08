"""
classification.py - Origin & Edit-Type Forensic Classification + Copy-Move Detection
Combines:
  - Existing ELA + CNN tampering signals & ROI boxes
  - Metadata provenance inspection (metadata_check.py)
  - 2D FFT / noise residual / local patch consistency (frequency_analysis.py)
  - AI-vs-Real detector score (ai_classifier.py)
  - Self-matching ORB keypoint copy-move detection

Produces two explicit, honest verdicts with capped probabilities, confidence labels,
expandable evidence items, and mandatory forensic caveats.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger("forensiscan.classification")

STANDARD_AI_CAVEAT = (
    "Metadata can be stripped or faked. AI-image detection is probabilistic and can be "
    "wrong, especially for heavily compressed, resized or screenshotted images. "
    "Treat these results as indicators, not proof."
)


def _confidence_label(conf: float) -> str:
    if conf >= 0.72:
        return "High"
    if conf >= 0.45:
        return "Medium"
    return "Low"


def _iou_or_overlap(box_a: Dict[str, Any], box_b: Dict[str, Any]) -> bool:
    ax1, ay1 = box_a["x"], box_a["y"]
    ax2, ay2 = ax1 + box_a["width"], ay1 + box_a["height"]
    bx1, by1 = box_b["x"], box_b["y"]
    bx2, by2 = bx1 + box_b["width"], by1 + box_b["height"]

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return False
    inter = (ix2 - ix1) * (iy2 - iy1)
    min_area = max(1, min(box_a["width"] * box_a["height"], box_b["width"] * box_b["height"]))
    return (inter / float(min_area)) >= 0.15


def detect_copy_move(pil_image: Image.Image, max_side: int = 768) -> Dict[str, Any]:
    """
    Lightweight intra-image copy-move forgery detection using ORB keypoints.
    Ignores trivial self-matches and close neighbors; returns matched source/target boxes.
    """
    rgb = pil_image.convert("RGB") if pil_image.mode != "RGB" else pil_image
    orig_w, orig_h = rgb.size
    scale = min(1.0, float(max_side) / float(max(orig_w, orig_h)))
    work_w = max(64, int(round(orig_w * scale)))
    work_h = max(64, int(round(orig_h * scale)))

    if scale < 1.0:
        work_pil = rgb.resize((work_w, work_h), Image.Resampling.BILINEAR)
    else:
        work_pil = rgb

    gray = cv2.cvtColor(np.asarray(work_pil, dtype=np.uint8), cv2.COLOR_RGB2GRAY)

    # Suppress flat/uniform textures from trivial matches
    orb = cv2.ORB_create(nfeatures=500, scaleFactor=1.2, nlevels=6, fastThreshold=20)
    kps, des = orb.detectAndCompute(gray, None)

    if des is None or len(kps) < 12:
        return {
            "copy_move_detected": False,
            "match_count": 0,
            "matched_regions": [],
            "evidence": "Insufficient distinct keypoints for copy-move matching.",
        }

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(des, des, k=4)

    min_spatial_dist = max(28.0, min(work_w, work_h) * 0.08)
    valid_pairs: List[Tuple[Tuple[float, float], Tuple[float, float], float]] = []

    for m_list in matches:
        for m in m_list:
            if m.queryIdx >= m.trainIdx:
                continue  # skip self-match & duplicate symmetric pair
            if m.distance > 30:
                continue
            p1 = kps[m.queryIdx].pt
            p2 = kps[m.trainIdx].pt
            dist = float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))
            if dist >= min_spatial_dist:
                valid_pairs.append((p1, p2, float(m.distance)))

    # Cluster consistent displacement vectors (cloned regions move by a uniform offset dx, dy)
    # Require >= 8 geometrically consistent pairs with genuine 2D spread (avoids 1D stripes/bars)
    consistent_pairs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    if len(valid_pairs) >= 8:
        shifts = np.array([[p2[0] - p1[0], p2[1] - p1[1]] for p1, p2, _ in valid_pairs], dtype=np.float32)
        for i, s in enumerate(shifts):
            diffs = np.linalg.norm(shifts - s, axis=1)
            inliers = np.where(diffs <= 14.0)[0]
            if len(inliers) >= 8:
                cand = [(valid_pairs[idx][0], valid_pairs[idx][1]) for idx in inliers]
                pts_a = np.array([p[0] for p in cand], dtype=np.float32)
                # Ensure 2D cluster spread rather than repeating 1D lines/grids
                if float(np.std(pts_a[:, 0])) > 12.0 and float(np.std(pts_a[:, 1])) > 12.0:
                    consistent_pairs = cand
                    break

    inv_x = orig_w / float(work_w)
    inv_y = orig_h / float(work_h)
    matched_regions: List[Dict[str, Any]] = []

    if len(consistent_pairs) >= 8:
        pts_src = np.array([p[0] for p in consistent_pairs], dtype=np.float32)
        pts_dst = np.array([p[1] for p in consistent_pairs], dtype=np.float32)

        for label, pts in (("Source clone cluster", pts_src), ("Target clone cluster", pts_dst)):
            x1 = max(0, int(round((float(np.min(pts[:, 0])) - 16) * inv_x)))
            y1 = max(0, int(round((float(np.min(pts[:, 1])) - 16) * inv_y)))
            x2 = min(orig_w, int(round((float(np.max(pts[:, 0])) + 16) * inv_x)))
            y2 = min(orig_h, int(round((float(np.max(pts[:, 1])) + 16) * inv_y)))
            matched_regions.append({
                "label": label,
                "x": x1,
                "y": y1,
                "width": max(16, x2 - x1),
                "height": max(16, y2 - y1),
                "keypoint_matches": len(consistent_pairs),
            })

        return {
            "copy_move_detected": True,
            "match_count": len(consistent_pairs),
            "matched_regions": matched_regions,
            "evidence": (
                f"Detected {len(consistent_pairs)} geometrically consistent duplicated ORB "
                "keypoint pairs (copy-move clone indicator)."
            ),
        }

    return {
        "copy_move_detected": False,
        "match_count": 0,
        "matched_regions": [],
        "evidence": "No consistent duplicated keypoint clusters (copy-move) detected.",
    }


def classify_origin_and_edit(
    metadata_res: Dict[str, Any],
    freq_res: Dict[str, Any],
    ai_res: Dict[str, Any],
    copy_move_res: Dict[str, Any],
    ela_score: float,
    tamper_score: float,
    cnn_score: Optional[float],
    cnn_loaded: bool,
    ela_rois: List[Dict[str, Any]],
    image_info: Dict[str, Any],
    warnings: List[str],
) -> Dict[str, Any]:
    """
    Fuse all forensic layers into Origin and Edit-Type verdicts with honest
    confidence calibration, evidence lists, and caveats.
    """
    meta_score = float(metadata_res["metadata_score"])
    freq_score = float(freq_res["frequency_score"])
    res_score = float(freq_res["residual_score"])
    patch_inc_score = float(freq_res["patch_inconsistency_score"])
    patch_uni_score = float(freq_res["patch_uniformity_score"])
    ai_raw_score = float(ai_res["ai_classifier_score"])
    ai_mode = ai_res["mode"]
    mode_label = ai_res["mode_label"]

    flagged_patches = freq_res.get("flagged_patches", [])
    ai_indicators = metadata_res.get("ai_indicators", [])
    editor_indicators = metadata_res.get("editor_indicators", [])
    stripped_meta = metadata_res.get("stripped", "unknown")

    width = int(image_info.get("width", 0))
    height = int(image_info.get("height", 0))
    channels = int(image_info.get("channels", 3))
    fmt = str(image_info.get("detected_format", "")).upper()

    is_tiny = (width < 300 or height < 300)
    is_png = (fmt == "PNG")
    is_grayscale = (channels == 1 or image_info.get("color_mode") in ("L", "LA"))

    # Confidence attenuation factor for difficult/degraded inputs
    reliability_penalty = 0.0
    extra_caveats: List[str] = []
    if is_tiny:
        reliability_penalty += 0.18
        extra_caveats.append(f"Small image resolution ({width}×{height} px) limits frequency and noise reliability.")
    if is_png:
        reliability_penalty += 0.06
        extra_caveats.append("PNG format lacks JPEG DCT history; screenshots also appear as PNGs with low residual noise.")
    if is_grayscale:
        reliability_penalty += 0.10
        extra_caveats.append("Grayscale image lacks RGB cross-channel sensor noise correlation.")
    if stripped_meta == "true":
        reliability_penalty += 0.05
        extra_caveats.append("Camera metadata is absent/stripped, increasing uncertainty.")

    # Check spatial overlap between ELA tampering ROIs and AI patch anomalies
    ela_patch_overlap = any(
        _iou_or_overlap(eroi, fpatch)
        for eroi in ela_rois
        for fpatch in flagged_patches
    )

    partial_ai_meta = any(
        kw in tag.lower()
        for tag in ai_indicators
        for kw in ("generative fill", "neural filters", "composite")
    )

    # Combine classifier AI probability with strong metadata provenance signals
    effective_ai_score = ai_raw_score
    if ai_indicators and not partial_ai_meta:
        effective_ai_score = max(ai_raw_score, 0.86)
    elif partial_ai_meta:
        effective_ai_score = max(ai_raw_score, 0.58)

    # ── 1. ORIGIN VERDICT ───────────────────────────────────────────────────
    origin_evidence: List[str] = []
    origin_evidence.extend(metadata_res.get("evidence", [])[:3])
    origin_evidence.extend(freq_res.get("evidence", [])[:3])

    if ai_indicators and partial_ai_meta:
        origin_verdict = "Partially AI-Generated"
        raw_conf = 0.78 - reliability_penalty
        origin_evidence.append(f"Partial/composite AI marker found ({', '.join(ai_indicators)}).")

    elif ai_indicators:
        origin_verdict = "Fully AI-Generated"
        raw_conf = 0.86 - (0.5 * reliability_penalty)
        origin_evidence.append(f"Explicit AI generator marker in metadata ({', '.join(ai_indicators)}).")

    elif (
        (patch_inc_score >= 0.68 and len(flagged_patches) >= 1 and effective_ai_score >= 0.34)
        or (ela_patch_overlap and patch_inc_score >= 0.68 and effective_ai_score >= 0.32)
    ):
        origin_verdict = "Partially AI-Generated"
        raw_conf = 0.45 + 0.32 * patch_inc_score - reliability_penalty
        origin_evidence.append(
            f"Localized patch inconsistency ({patch_inc_score:.2f}) in {len(flagged_patches)} region(s) "
            "combined with elevated AI likelihood contrasts with background camera characteristics."
        )

    elif effective_ai_score >= 0.62 and (patch_uni_score >= 0.50 or freq_score >= 0.50 or res_score >= 0.55):
        origin_verdict = "Fully AI-Generated"
        raw_conf = 0.45 + 0.45 * effective_ai_score - reliability_penalty
        origin_evidence.append(
            f"Elevated global AI score ({effective_ai_score:.2f}) with synthetic spectral/noise traits."
        )

    elif effective_ai_score <= 0.36 and patch_inc_score < 0.68 and not ai_indicators:
        origin_verdict = "Not AI-Generated"
        # Stronger confidence when real camera EXIF + exposure + camera noise align
        camera_bonus = 0.12 if metadata_res.get("ai_indicator") == "false" else 0.0
        raw_conf = 0.55 + camera_bonus + 0.25 * (1.0 - effective_ai_score) - reliability_penalty
        origin_evidence.append(
            f"Low AI signal score ({effective_ai_score:.2f}) and natural spectral/noise profile."
        )

    else:
        origin_verdict = "Inconclusive"
        raw_conf = 0.38 - 0.5 * reliability_penalty
        origin_evidence.append(
            f"Mixed or weak signals (AI score={effective_ai_score:.2f}, freq={freq_score:.2f}, "
            f"residual={res_score:.2f}, patch={patch_inc_score:.2f}); cannot rule out either origin."
        )

    origin_conf = round(float(np.clip(raw_conf, 0.15, 0.90)), 2)
    origin_conf_label = _confidence_label(origin_conf)
    if origin_verdict == "Inconclusive" and origin_conf >= 0.45:
        origin_conf = 0.42
        origin_conf_label = "Low"

    # ── 2. EDIT-TYPE VERDICT ────────────────────────────────────────────────
    edit_evidence: List[str] = []
    # Require substantive ELA/tamper elevation (not merely natural edge ROIs with low ELA)
    tampering_strong = (ela_score >= 0.52) or (tamper_score >= 0.62 and ela_score >= 0.35)
    tampering_moderate = (ela_score >= 0.38) or (tamper_score >= 0.52 and len(ela_rois) >= 1 and ela_score >= 0.28)
    has_copy_move = bool(copy_move_res.get("copy_move_detected"))
    has_editor_tag = bool(editor_indicators)

    if origin_verdict == "Fully AI-Generated":
        edit_verdict = "Not applicable (fully synthetic image)"
        edit_conf = origin_conf
        edit_evidence.append("Origin classified as fully AI-generated; post-capture edit classification is N/A.")

    elif origin_verdict == "Partially AI-Generated" or (
        tampering_moderate and (partial_ai_meta or (ela_patch_overlap and effective_ai_score >= 0.34))
    ):
        edit_verdict = "AI-Edited"
        e_conf = 0.50 + 0.30 * max(tamper_score, patch_inc_score) - reliability_penalty
        edit_conf = round(float(np.clip(e_conf, 0.20, 0.88)), 2)
        if ela_patch_overlap:
            edit_evidence.append("ELA tampering ROIs spatially overlap localized frequency/noise anomaly patches.")
        if partial_ai_meta:
            edit_evidence.append(f"Metadata references generative editing ({', '.join(ai_indicators)}).")
        if tampering_moderate:
            edit_evidence.append(f"ELA/CNN tampering score is elevated ({tamper_score:.2f}).")

    elif tampering_strong or has_copy_move:
        edit_verdict = "Non-AI Edited"
        cm_bonus = 0.14 if has_copy_move else 0.0
        ed_bonus = 0.08 if has_editor_tag else 0.0
        e_conf = 0.50 + 0.25 * tamper_score + cm_bonus + ed_bonus - reliability_penalty
        edit_conf = round(float(np.clip(e_conf, 0.25, 0.88)), 2)
        if tampering_strong:
            edit_evidence.append(
                f"ELA/CNN detected structural discrepancy (score={tamper_score:.2f}, {len(ela_rois)} ROI(s)) "
                "without localized generative AI markers."
            )
        if has_copy_move:
            edit_evidence.append(copy_move_res["evidence"])
        if has_editor_tag:
            edit_evidence.append(f"Traditional image editor tag present: {', '.join(editor_indicators)}.")

    elif has_editor_tag or tampering_moderate:
        edit_verdict = "Non-AI Edited"
        # Explicit spec: only editor-software tag or mild recompression/resize -> Non-AI Edited with Low confidence
        edit_conf = round(float(np.clip(0.36 - 0.5 * reliability_penalty, 0.20, 0.42)), 2)
        if has_editor_tag:
            edit_evidence.append(
                f"Metadata mentions traditional editor ({', '.join(editor_indicators)}) without strong splicing artifacts."
            )
        if tampering_moderate:
            edit_evidence.append(
                f"Mild ELA/compression signal (score={tamper_score:.2f}); consistent with resize, crop, or recompression."
            )

    elif is_tiny or (is_png and stripped_meta == "true"):
        edit_verdict = "Inconclusive"
        edit_conf = 0.30
        edit_evidence.append(
            "No splicing anomalies found, but small/lossless-stripped input prevents verifying edit history reliably."
        )

    else:
        edit_verdict = "Unedited / No edits detected"
        e_conf = 0.62 + (0.12 if metadata_res.get("ai_indicator") == "false" else 0.0) - reliability_penalty
        edit_conf = round(float(np.clip(e_conf, 0.30, 0.86)), 2)
        edit_evidence.append(
            f"Low ELA/CNN tampering score ({tamper_score:.2f}), no copy-move matches, and no editor software tags."
        )

    edit_conf_label = _confidence_label(edit_conf)

    # ── 3. COMBINED TAMPERING + AI INTERPRETATION ───────────────────────────
    if origin_verdict == "Fully AI-Generated":
        combined_summary = (
            "Strong synthetic/AI generation indicators detected globally → Fully AI-generated image likely."
        )
    elif edit_verdict == "AI-Edited":
        combined_summary = (
            "ELA/CNN tampering suspected + AI signals localised → AI-edited region likely."
        )
    elif edit_verdict == "Non-AI Edited":
        combined_summary = (
            "Tampering or editing traces found without AI signals → Traditional (Non-AI) edit likely."
        )
    elif origin_verdict == "Not AI-Generated" and edit_verdict == "Unedited / No edits detected":
        combined_summary = (
            "Low tampering score and camera-consistent signals → Appears consistent with an unedited real photo."
        )
    else:
        combined_summary = (
            "Signals are mixed, degraded, or borderline → Inconclusive (review visual maps directly)."
        )

    origin_caveats = [metadata_res["caveat"], STANDARD_AI_CAVEAT] + extra_caveats
    edit_caveats = [STANDARD_AI_CAVEAT] + extra_caveats

    return {
        "origin": {
            "verdict": origin_verdict,
            "confidence": origin_conf,
            "confidence_label": origin_conf_label,
            "mode": ai_mode,
            "mode_label": mode_label,
            "evidence": origin_evidence,
            "caveats": list(dict.fromkeys(origin_caveats)),
        },
        "edit_type": {
            "verdict": edit_verdict,
            "confidence": edit_conf,
            "confidence_label": edit_conf_label,
            "evidence": edit_evidence,
            "caveats": list(dict.fromkeys(edit_caveats)),
        },
        "combined_summary": combined_summary,
        "copy_move": copy_move_res,
    }
