"""
frequency_analysis.py - Frequency Domain, Noise Residual & Local Patch Analysis
Computes:
  1. 2D FFT / DCT radially averaged power spectrum & periodic peak / roll-off detection
  2. Noise residual extraction (median-filter denoising) + variance, kurtosis,
     spatial uniformity & cross-channel noise correlation (scipy + numpy)
  3. Local patch consistency analysis (detects localized AI inpainting vs uniform synthetic
     vs natural camera sensor noise)
  4. Cyber-forensics base64 PNG plots: power_spectrum, residual_map, patch_heatmap
"""

import base64
import io
import logging
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy import stats as scipy_stats

logger = logging.getLogger("forensiscan.frequency")


def _np_to_base64_png(rgb_arr: np.ndarray) -> str:
    pil_img = Image.fromarray(np.clip(rgb_arr, 0, 255).astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def _render_power_spectrum_plot(
    log_mag: np.ndarray,
    radial_profile: np.ndarray,
    radial_baseline: np.ndarray,
    peak_indices: List[int],
    spectral_slope: float,
    freq_score: float,
) -> str:
    """
    Render a crisp dual-panel cyber-forensics visualization using OpenCV (fast, <15ms):
    Left: 2D centered log-FFT magnitude spectrum with INFERNO colormap.
    Right: Radially averaged power spectrum curve + smoothed baseline + detected spikes.
    """
    H, W = 320, 680
    canvas = np.full((H, W, 3), (10, 16, 30), dtype=np.uint8)

    # Left panel: 2D FFT spectrum (280x280)
    spec_norm = log_mag - np.min(log_mag)
    mx = float(np.max(spec_norm))
    if mx > 1e-8:
        spec_u8 = (spec_norm / mx * 255.0).astype(np.uint8)
    else:
        spec_u8 = np.zeros_like(log_mag, dtype=np.uint8)
    spec_resized = cv2.resize(spec_u8, (270, 256), interpolation=cv2.INTER_AREA)
    spec_bgr = cv2.applyColorMap(spec_resized, cv2.COLORMAP_INFERNO)
    spec_rgb = cv2.cvtColor(spec_bgr, cv2.COLOR_BGR2RGB)
    canvas[42:298, 20:290] = spec_rgb
    cv2.rectangle(canvas, (20, 42), (290, 298), (30, 58, 95), 1)
    cv2.putText(canvas, "2D FFT LOG SPECTRUM", (20, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 207, 255), 1, cv2.LINE_AA)

    # Right panel: 1D Radial Power Profile (350x256)
    px0, py0, pw, ph = 315, 42, 345, 256
    cv2.rectangle(canvas, (px0, py0), (px0 + pw, py0 + ph), (15, 24, 42), -1)
    cv2.rectangle(canvas, (px0, py0), (px0 + pw, py0 + ph), (30, 58, 95), 1)
    cv2.putText(canvas, f"RADIAL POWER (slope={spectral_slope:.2f}, score={freq_score:.2f})",
                (px0, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 207, 255), 1, cv2.LINE_AA)

    # Grid lines
    for frac in (0.25, 0.5, 0.75):
        gy = int(py0 + frac * ph)
        gx = int(px0 + frac * pw)
        cv2.line(canvas, (px0, gy), (px0 + pw, gy), (24, 38, 60), 1)
        cv2.line(canvas, (gx, py0), (gx, py0 + ph), (24, 38, 60), 1)

    n = len(radial_profile)
    if n >= 4:
        vmin = float(min(np.min(radial_profile), np.min(radial_baseline)))
        vmax = float(max(np.max(radial_profile), np.max(radial_baseline)))
        span = max(1e-5, vmax - vmin)

        def to_pt(idx: int, val: float) -> Tuple[int, int]:
            x = int(px0 + 10 + (idx / max(1, n - 1)) * (pw - 20))
            y = int(py0 + ph - 14 - ((val - vmin) / span) * (ph - 28))
            return (x, max(py0 + 4, min(py0 + ph - 4, y)))

        base_pts = np.array([to_pt(i, float(radial_baseline[i])) for i in range(n)], dtype=np.int32)
        prof_pts = np.array([to_pt(i, float(radial_profile[i])) for i in range(n)], dtype=np.int32)
        cv2.polylines(canvas, [base_pts], False, (100, 140, 175), 1, cv2.LINE_AA)
        cv2.polylines(canvas, [prof_pts], False, (0, 207, 255), 2, cv2.LINE_AA)

        for pk in peak_indices[:10]:
            if 0 <= pk < n:
                pt = to_pt(pk, float(radial_profile[pk]))
                cv2.circle(canvas, pt, 4, (255, 59, 107), -1, cv2.LINE_AA)

    cv2.putText(canvas, "Low Freq -> High Freq (Nyquist)", (px0 + 70, py0 + ph + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (159, 179, 204), 1, cv2.LINE_AA)

    return _np_to_base64_png(canvas)


def _render_residual_map(residual_abs: np.ndarray) -> str:
    """Amplify and colorize noise residual for visual inspection."""
    gray_res = np.mean(residual_abs, axis=2) if residual_abs.ndim == 3 else residual_abs
    p98 = float(np.percentile(gray_res, 98.5))
    scale = 255.0 / max(2.0, p98)
    scaled = np.clip(gray_res * scale, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(scaled, cv2.COLORMAP_OCEAN)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return _np_to_base64_png(rgb)


def _render_patch_heatmap(
    work_rgb: np.ndarray,
    patch_scores_grid: np.ndarray,
    flagged_work_boxes: List[Dict[str, Any]],
) -> str:
    """Blend local patch inconsistency grid over the working image and draw flagged patch frames."""
    h, w = work_rgb.shape[:2]
    grid_norm = np.clip(patch_scores_grid * 255.0, 0, 255).astype(np.uint8)
    heat_up = cv2.resize(grid_norm, (w, h), interpolation=cv2.INTER_CUBIC)
    heat_bgr = cv2.applyColorMap(heat_up, cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(work_rgb, 0.58, heat_rgb, 0.42, 0)

    for b in flagged_work_boxes:
        x, y, bw, bh = b["wx"], b["wy"], b["ww"], b["wh"]
        cv2.rectangle(blended, (x, y), (x + bw, y + bh), (0, 229, 160), 2)
        tag = f"P#{b['region_id']}"
        cv2.rectangle(blended, (x, max(0, y - 18)), (x + 42, y), (10, 16, 28), -1)
        cv2.putText(blended, tag, (x + 4, max(12, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 229, 160), 1, cv2.LINE_AA)

    return _np_to_base64_png(blended)


def analyze_frequency_and_residual(
    pil_image: Image.Image,
    max_side: int = 768,
) -> Dict[str, Any]:
    """
    Run frequency spectrum, noise residual, and local patch consistency analysis.
    Downscales large images to `max_side` for fast (<200 ms) analysis while preserving
    coordinate mapping back to original image dimensions.
    """
    rgb_full = pil_image.convert("RGB") if pil_image.mode != "RGB" else pil_image
    orig_w, orig_h = rgb_full.size

    scale = min(1.0, float(max_side) / float(max(orig_w, orig_h)))
    work_w = max(64, int(round(orig_w * scale)))
    work_h = max(64, int(round(orig_h * scale)))

    if scale < 1.0:
        work_pil = rgb_full.resize((work_w, work_h), Image.Resampling.BILINEAR)
    else:
        work_pil = rgb_full

    work_rgb = np.asarray(work_pil, dtype=np.uint8)
    work_f32 = work_rgb.astype(np.float32)
    gray_f32 = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # ── 1. 2D FFT Spectrum & Radially Averaged Power ────────────────────────
    # Apply 2D Hann window to suppress border discontinuity cross artifacts
    wy = np.hanning(work_h)[:, None]
    wx = np.hanning(work_w)[None, :]
    windowed = (gray_f32 - np.mean(gray_f32)) * (wy * wx)

    f2 = np.fft.fftshift(np.fft.fft2(windowed))
    mag = np.abs(f2)
    log_mag = np.log1p(mag)
    power = log_mag ** 2

    cy, cx = work_h // 2, work_w // 2
    yy, xx = np.indices((work_h, work_w))
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    max_r = int(min(cx, cy))
    r_int = rr.astype(np.int32)

    valid_mask = r_int < max_r
    radial_sum = np.bincount(r_int[valid_mask], weights=log_mag[valid_mask], minlength=max_r)
    radial_cnt = np.maximum(1, np.bincount(r_int[valid_mask], minlength=max_r))
    radial_profile = radial_sum / radial_cnt

    # Smooth baseline of radial profile to spot narrow periodic upsampling spikes
    kernel_size = max(5, max_r // 18)
    if kernel_size % 2 == 0:
        kernel_size += 1
    radial_baseline = cv2.GaussianBlur(
        radial_profile.astype(np.float32).reshape(1, -1), (kernel_size, 1), 0
    ).flatten()

    # Skip DC (first 5 bins) and inspect mid-to-high band for periodic spikes
    start_bin = max(6, int(max_r * 0.08))
    end_bin = max(start_bin + 10, int(max_r * 0.92))
    diff_curve = radial_profile - radial_baseline
    band_std = float(np.std(diff_curve[start_bin:end_bin])) if end_bin > start_bin else 0.1
    spike_thresh = max(0.28, 3.2 * band_std)

    peak_indices: List[int] = []
    for i in range(start_bin + 1, end_bin - 1):
        if diff_curve[i] > spike_thresh and diff_curve[i] >= diff_curve[i - 1] and diff_curve[i] >= diff_curve[i + 1]:
            peak_indices.append(i)

    # Spectral slope (linear fit on log(r) vs log_mag in mid-high band)
    r_bins = np.arange(start_bin, end_bin, dtype=np.float32)
    if len(r_bins) >= 10:
        slope, _ = np.polyfit(np.log1p(r_bins), radial_profile[start_bin:end_bin], 1)
        spectral_slope = float(-slope)  # positive value = decay steepness
    else:
        spectral_slope = 2.0

    # Check high-frequency energy retention vs mid-frequency
    mid_band = radial_profile[int(max_r * 0.15):int(max_r * 0.45)]
    high_band = radial_profile[int(max_r * 0.65):int(max_r * 0.92)]
    mid_mean = float(np.mean(mid_band)) if mid_band.size else 1.0
    high_mean = float(np.mean(high_band)) if high_band.size else 1.0
    hf_ratio = high_mean / max(0.1, mid_mean)

    # Off-axis periodic peaks in 2D spectrum (ignoring central vertical/horizontal axes +/- 3 px)
    axis_mask = np.ones_like(log_mag, dtype=bool)
    axis_mask[max(0, cy - 3):min(work_h, cy + 4), :] = False
    axis_mask[:, max(0, cx - 3):min(work_w, cx + 4)] = False
    axis_mask &= (rr >= max_r * 0.25) & (rr <= max_r * 0.90)

    local_bg = cv2.GaussianBlur(log_mag.astype(np.float32), (11, 11), 0)
    hp_2d = (log_mag - local_bg)
    if np.any(axis_mask):
        off_axis_vals = hp_2d[axis_mask]
        off_axis_peaks = int(np.sum(off_axis_vals > max(2.2, 4.8 * float(np.std(off_axis_vals)))))
    else:
        off_axis_peaks = 0

    # Frequency AI score:
    # Calibrated carefully: real natural JPEGs typically have spectral_slope ~1.2..2.8,
    # 0..2 tiny radial bumps, and low off_axis_peaks (<12).
    # Diffusion / GAN images often exhibit sharp high-frequency falloff (slope > 3.1 or hf_ratio < 0.42)
    # OR strong grid/upsampling peaks (radial peaks >= 4 or off_axis_peaks >= 20).
    peak_factor = min(1.0, max(0.0, (len(peak_indices) - 2) / 5.0))
    grid_factor = min(1.0, max(0.0, (off_axis_peaks - 16) / 30.0))
    falloff_factor = min(1.0, max(0.0, (spectral_slope - 3.0) / 1.4)) if hf_ratio < 0.55 else 0.0
    flat_tail_factor = min(1.0, max(0.0, (hf_ratio - 0.88) / 0.12)) if len(peak_indices) >= 2 else 0.0

    frequency_score = float(np.clip(
        0.40 * peak_factor + 0.30 * grid_factor + 0.20 * falloff_factor + 0.10 * flat_tail_factor,
        0.05, 0.95
    ))

    # ── 2. Noise Residual Analysis (Median Denoising) ───────────────────────
    denoised = cv2.medianBlur(work_rgb, 3).astype(np.float32)
    residual = work_f32 - denoised
    residual_abs = np.abs(residual)
    residual_gray = np.mean(residual, axis=2)

    residual_variance = float(np.var(residual_gray))
    try:
        residual_kurtosis = float(scipy_stats.kurtosis(residual_gray.flatten(), fisher=True, bias=False))
        if not np.isfinite(residual_kurtosis):
            residual_kurtosis = 0.0
    except Exception:
        residual_kurtosis = 0.0

    # Cross-channel residual correlation (R-G, G-B, R-B)
    r_ch = residual[:, :, 0].flatten()
    g_ch = residual[:, :, 1].flatten()
    b_ch = residual[:, :, 2].flatten()

    def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
        sa, sb = float(np.std(a)), float(np.std(b))
        if sa < 1e-6 or sb < 1e-6:
            return 0.0
        c = float(np.corrcoef(a, b)[0, 1])
        return c if np.isfinite(c) else 0.0

    corr_rg = _safe_corr(r_ch, g_ch)
    corr_gb = _safe_corr(g_ch, b_ch)
    corr_rb = _safe_corr(r_ch, b_ch)
    channel_correlation = float((corr_rg + corr_gb + corr_rb) / 3.0)

    # Spatial uniformity across 8x8 blocks (using low-texture blocks where residual dominates)
    grid_n = 8 if min(work_w, work_h) >= 256 else 4
    bh = max(8, work_h // grid_n)
    bw = max(8, work_w // grid_n)

    # Local texture magnitude (Sobel) to isolate sensor noise vs edges
    gx = cv2.Sobel(gray_f32, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f32, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)

    patch_res_stds = np.zeros((grid_n, grid_n), dtype=np.float32)
    patch_hf_ratios = np.zeros((grid_n, grid_n), dtype=np.float32)
    patch_norm_noise = np.zeros((grid_n, grid_n), dtype=np.float32)

    # Residual score calibration:
    # Overly smooth images (variance < 1.2) or unnaturally uniform synthetic noise (low kurtosis < 1.5 and low variance)
    # get elevated residual_score, while natural photographic camera noise keeps it low.
    smoothness_factor = min(1.0, max(0.0, (1.8 - residual_variance) / 1.6))
    # Unusually uncorrelated or excessively correlated channels
    if channel_correlation < 0.15:
        corr_factor = min(1.0, (0.15 - channel_correlation) / 0.25)
    elif channel_correlation > 0.94:
        corr_factor = min(1.0, (channel_correlation - 0.94) / 0.06)
    else:
        corr_factor = 0.0

    # ── 3. Local Patch Consistency Analysis ─────────────────────────────────
    for r in range(grid_n):
        for c in range(grid_n):
            y1, y2 = r * bh, (work_h if r == grid_n - 1 else (r + 1) * bh)
            x1, x2 = c * bw, (work_w if c == grid_n - 1 else (c + 1) * bw)

            p_res = residual_gray[y1:y2, x1:x2]
            p_grad = grad_mag[y1:y2, x1:x2]
            p_gray = gray_f32[y1:y2, x1:x2]

            r_std = float(np.std(p_res))
            g_mean = float(np.mean(p_grad))

            # Texture-normalized noise level avoids falsely flagging smooth sky as an anomaly
            norm_noise = r_std / (1.0 + 0.06 * g_mean)
            patch_res_stds[r, c] = r_std
            patch_norm_noise[r, c] = norm_noise

            # Local high-frequency FFT energy ratio inside patch
            pf = np.abs(np.fft.fftshift(np.fft.fft2(p_gray - np.mean(p_gray))))
            ph_i, pw_i = pf.shape
            cy_p, cx_p = ph_i // 2, pw_i // 2
            rad_p = min(cy_p, cx_p)
            if rad_p >= 6:
                pyy, pxx = np.indices((ph_i, pw_i))
                prr = np.sqrt((pxx - cx_p) ** 2 + (pyy - cy_p) ** 2)
                tot_e = float(np.sum(pf)) + 1e-6
                hi_e = float(np.sum(pf[prr >= rad_p * 0.55]))
                patch_hf_ratios[r, c] = hi_e / tot_e
            else:
                patch_hf_ratios[r, c] = 0.25

    med_noise = float(np.median(patch_norm_noise))
    mad_noise = float(np.median(np.abs(patch_norm_noise - med_noise))) + 1e-4
    med_hf = float(np.median(patch_hf_ratios))
    mad_hf = float(np.median(np.abs(patch_hf_ratios - med_hf))) + 1e-4

    # Per-patch robust anomaly z-score
    z_noise = np.abs(patch_norm_noise - med_noise) / (1.4826 * mad_noise + 0.12)
    z_hf = np.abs(patch_hf_ratios - med_hf) / (1.4826 * mad_hf + 0.035)
    patch_z = 0.55 * z_noise + 0.45 * z_hf
    patch_grid_norm = np.clip(patch_z / 4.0, 0.0, 1.0)

    # Spatial uniformity across patches (0 = wildly varying, 1 = suspiciously uniform)
    cv_noise = float(np.std(patch_norm_noise)) / max(0.05, float(np.mean(patch_norm_noise)))
    spatial_uniformity = float(np.clip(1.0 - (cv_noise / 0.85), 0.0, 1.0))

    # Kurtosis near Gaussian (~0) with very high uniformity often points toward synthetic generation
    kurt_uniform_factor = 0.0
    if spatial_uniformity > 0.72 and abs(residual_kurtosis) < 3.5 and residual_variance < 4.5:
        kurt_uniform_factor = min(1.0, (spatial_uniformity - 0.72) / 0.25)

    residual_score = float(np.clip(
        0.45 * smoothness_factor + 0.30 * corr_factor + 0.25 * kurt_uniform_factor,
        0.05, 0.95
    ))

    # Flag localized anomalous patches (e.g., AI inpainting or pasted region)
    # Require clear deviation above typical background variation
    outlier_thresh = 0.58
    outlier_mask = patch_grid_norm >= outlier_thresh
    outlier_count = int(np.sum(outlier_mask))
    total_patches = grid_n * grid_n

    # Patch inconsistency score peaks when a localized subset (e.g. 2% to 45% of patches) diverges strongly
    outlier_frac = outlier_count / float(total_patches)
    max_z = float(np.max(patch_grid_norm))
    p90_z = float(np.percentile(patch_grid_norm, 90))
    if 0.01 < outlier_frac <= 0.45:
        patch_inconsistency_score = float(np.clip(0.55 * max_z + 0.45 * p90_z, 0.05, 0.95))
    else:
        patch_inconsistency_score = float(np.clip(0.35 * p90_z, 0.05, 0.65))

    # Group contiguous flagged grid cells into bounding boxes mapped to ORIGINAL image coordinates
    flagged_work_boxes: List[Dict[str, Any]] = []
    flagged_patches: List[Dict[str, Any]] = []
    mask_u8 = (outlier_mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    inv_scale_x = orig_w / float(work_w)
    inv_scale_y = orig_h / float(work_h)
    total_orig_px = max(1, orig_w * orig_h)

    candidates = []
    for cnt in contours:
        gx_c, gy_c, gw_c, gh_c = cv2.boundingRect(cnt)
        sub = patch_grid_norm[gy_c:gy_c + gh_c, gx_c:gx_c + gw_c]
        anom = float(np.max(sub)) if sub.size else 0.0
        if anom >= outlier_thresh:
            candidates.append((anom, gx_c, gy_c, gw_c, gh_c))

    candidates.sort(key=lambda t: t[0], reverse=True)
    for idx, (anom, gx_c, gy_c, gw_c, gh_c) in enumerate(candidates[:6]):
        wx1 = gx_c * bw
        wy1 = gy_c * bh
        wx2 = work_w if (gx_c + gw_c) >= grid_n else (gx_c + gw_c) * bw
        wy2 = work_h if (gy_c + gh_c) >= grid_n else (gy_c + gh_c) * bh
        ww = max(8, wx2 - wx1)
        wh = max(8, wy2 - wy1)

        ox = int(round(wx1 * inv_scale_x))
        oy = int(round(wy1 * inv_scale_y))
        ow = max(12, int(round(ww * inv_scale_x)))
        oh = max(12, int(round(wh * inv_scale_y)))
        area_px = ow * oh
        area_pct = round(100.0 * area_px / total_orig_px, 2)
        strength = "High" if anom >= 0.80 else ("Medium" if anom >= 0.65 else "Low")

        flagged_work_boxes.append({
            "region_id": idx + 1,
            "wx": int(wx1), "wy": int(wy1), "ww": int(ww), "wh": int(wh),
        })
        flagged_patches.append({
            "region_id": idx + 1,
            "x": ox, "y": oy, "width": ow, "height": oh,
            "area_px": area_px, "area_pct": area_pct,
            "anomaly_score": round(anom, 3),
            "strength": strength,
            "reason": "Local noise/frequency divergence from surrounding camera background",
        })

    # ── 4. Render plots / visual maps ───────────────────────────────────────
    power_spectrum_b64 = _render_power_spectrum_plot(
        log_mag=log_mag,
        radial_profile=radial_profile,
        radial_baseline=radial_baseline,
        peak_indices=peak_indices,
        spectral_slope=spectral_slope,
        freq_score=frequency_score,
    )
    residual_map_b64 = _render_residual_map(residual_abs)
    patch_heatmap_b64 = _render_patch_heatmap(work_rgb, patch_grid_norm, flagged_work_boxes)

    # ── 5. Evidence strings ─────────────────────────────────────────────────
    evidence: List[str] = []
    if len(peak_indices) >= 3 or off_axis_peaks >= 20:
        evidence.append(
            f"FFT spectrum shows {len(peak_indices)} radial spike(s) and {off_axis_peaks} off-axis periodic peak(s) "
            "(can occur with upsampling/checkerboard synthesis or strong grid textures)."
        )
    else:
        evidence.append(
            f"2D FFT radial power decay looks largely continuous (slope={spectral_slope:.2f}, spikes={len(peak_indices)})."
        )

    if residual_variance < 1.5:
        evidence.append(
            f"Very low high-frequency noise residual variance ({residual_variance:.2f}); image appears overly smooth "
            "(seen in diffusion outputs, heavy denoising, or clean vector/PNG graphics)."
        )
    else:
        evidence.append(
            f"Noise residual variance={residual_variance:.2f}, kurtosis={residual_kurtosis:.2f}, "
            f"cross-channel correlation={channel_correlation:.2f}."
        )

    if flagged_patches:
        evidence.append(
            f"Local patch analysis flagged {len(flagged_patches)} region(s) whose texture/noise floor "
            "diverges from the rest of the image."
        )
    else:
        evidence.append("Local patches show fairly consistent noise and high-frequency characteristics.")

    return {
        "frequency_score": round(frequency_score, 3),
        "residual_score": round(residual_score, 3),
        "patch_inconsistency_score": round(patch_inconsistency_score, 3),
        "patch_uniformity_score": round(spatial_uniformity, 3),
        "flagged_patches": flagged_patches,
        "images": {
            "power_spectrum": power_spectrum_b64,
            "residual_map": residual_map_b64,
            "patch_heatmap": patch_heatmap_b64,
        },
        "stats": {
            "spectral_slope": round(spectral_slope, 3),
            "radial_peaks_count": len(peak_indices),
            "off_axis_peaks": off_axis_peaks,
            "hf_mid_ratio": round(hf_ratio, 3),
            "residual_variance": round(residual_variance, 3),
            "residual_kurtosis": round(residual_kurtosis, 3),
            "spatial_uniformity": round(spatial_uniformity, 3),
            "channel_correlation": round(channel_correlation, 3),
            "outlier_patches": outlier_count,
            "total_patches": total_patches,
        },
        "evidence": evidence,
    }
