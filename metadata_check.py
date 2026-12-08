"""
metadata_check.py - Deep Metadata & Provenance Inspector for ForensiScan
Inspects EXIF, XMP, C2PA/Content Credentials, IPTC DigitalSourceType, PNG text chunks,
ICC profiles, and JPEG quantization tables for AI-generation and traditional editor indicators.
"""

import logging
import re
from typing import Any, Dict, List, Tuple
from PIL import Image, ExifTags

logger = logging.getLogger("forensiscan.metadata")

METADATA_CAVEAT = (
    "Metadata can be stripped, edited or faked. Missing metadata is not proof of AI "
    "generation, and present metadata is not proof of authenticity."
)

# Known generative AI software / tag indicators (lowercase matching)
AI_GENERATOR_KEYWORDS = [
    ("stable diffusion", "Stable Diffusion"),
    ("automatic1111", "Automatic1111 WebUI"),
    ("comfyui", "ComfyUI"),
    ("invokeai", "InvokeAI"),
    ("midjourney", "Midjourney"),
    ("dall-e", "DALL-E"),
    ("dall·e", "DALL-E"),
    ("dalle", "DALL-E"),
    ("adobe firefly", "Adobe Firefly"),
    ("firefly", "Adobe Firefly"),
    ("generative fill", "Generative Fill"),
    ("neural filters", "Photoshop Neural Filters"),
    ("trainedalgorithmicmedia", "IPTC trainedAlgorithmicMedia"),
    ("compositewithtrainedalgorithmicmedia", "IPTC compositeWithTrainedAlgorithmicMedia"),
    ("algorithmicmedia", "IPTC algorithmicMedia"),
    ("imagen", "Google Imagen"),
    ("flux.1", "Flux"),
    ("black forest labs", "Flux / Black Forest Labs"),
    ("ideogram", "Ideogram"),
    ("leonardo.ai", "Leonardo AI"),
    ("novelai", "NovelAI"),
    ("bing image creator", "Bing Image Creator"),
    ("openai", "OpenAI"),
    ("chatgpt", "ChatGPT Image"),
    ("gemini", "Google Gemini"),
    ("ai generated", "Explicit 'AI generated' tag"),
    ("ai-generated", "Explicit 'AI-generated' tag"),
]

# Known traditional image editor indicators (lowercase matching)
EDITOR_KEYWORDS = [
    ("photoshop", "Adobe Photoshop"),
    ("lightroom", "Adobe Lightroom"),
    ("gimp", "GIMP"),
    ("paint.net", "Paint.NET"),
    ("affinity", "Affinity Photo"),
    ("canva", "Canva"),
    ("pixelmator", "Pixelmator"),
    ("snapseed", "Snapseed"),
    ("vsco", "VSCO"),
    ("facetune", "Facetune"),
    ("capture one", "Capture One"),
    ("darktable", "darktable"),
    ("rawtherapee", "RawTherapee"),
    ("picsart", "PicsArt"),
    ("pixlr", "Pixlr"),
    ("fotor", "Fotor"),
    ("corel", "Corel PaintShop"),
    ("acdsee", "ACDSee"),
]

# PNG text chunk keys typical of Diffusion WebUIs
AI_PNG_KEYS = {
    "parameters",
    "prompt",
    "workflow",
    "sd-metadata",
    "dream",
    "generation_time",
    "postprocessing",
    "extras",
}


def _decode_val(value: Any) -> str:
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8", errors="replace").strip("\x00").strip()
        except Exception:
            return repr(value)
    return str(value).strip()


def _format_rational(val: Any) -> str:
    try:
        if hasattr(val, "numerator") and hasattr(val, "denominator") and val.denominator:
            return f"{val.numerator}/{val.denominator}" if val.numerator < val.denominator else f"{val.numerator / val.denominator:.2f}"
        if isinstance(val, tuple) and len(val) == 2 and val[1]:
            return f"{val[0] / val[1]:.2f}"
    except Exception:
        pass
    return str(val)


def inspect_metadata(
    pil_image: Image.Image,
    file_bytes: bytes,
    filename: str = ""
) -> Dict[str, Any]:
    """
    Inspect EXIF, XMP, C2PA, IPTC, ICC profiles, JPEG quantization tables, and PNG text chunks.

    Returns:
        dict with keys:
          - evidence (List[str])
          - ai_indicators (List[str])
          - editor_indicators (List[str])
          - ai_indicator ("true" | "false" | "unknown")
          - editor_indicator ("true" | "false" | "unknown")
          - metadata_score (float in 0..1: likelihood of AI generation from metadata alone)
          - camera_info (dict)
          - exif_fields (List[dict] for UI compatibility)
          - has_exif (bool)
          - gps_present (bool)
          - software_editor_flag (bool)
          - stripped ("true" | "false" | "unknown")
          - caveat (str)
    """
    evidence: List[str] = []
    ai_indicators: List[str] = []
    editor_indicators: List[str] = []
    exif_fields: List[Dict[str, str]] = []

    detected_format = (pil_image.format or "").upper()
    camera_info: Dict[str, Any] = {
        "make": None,
        "model": None,
        "lens": None,
        "exposure": None,
        "iso": None,
        "focal_length": None,
        "software": None,
        "datetime": None,
        "has_gps": False,
        "has_icc": False,
        "icc_size_bytes": 0,
        "jpeg_quant_tables": 0,
        "jpeg_estimated_quality": None,
    }

    has_exif = False
    gps_present = False
    raw_searchable_texts: List[str] = []

    # ── 1. EXIF inspection ──────────────────────────────────────────────────
    try:
        exif_dict = {}
        raw_legacy = getattr(pil_image, "_getexif", lambda: None)()
        if raw_legacy:
            exif_dict.update(raw_legacy)
        modern_exif = pil_image.getexif()
        if modern_exif:
            for k, v in modern_exif.items():
                exif_dict.setdefault(k, v)

        if exif_dict:
            has_exif = True
            exposure_parts = []
            for tag_id, value in exif_dict.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                if tag_name == "GPSInfo":
                    gps_present = True
                    camera_info["has_gps"] = True
                    exif_fields.append({"tag": "GPS", "value": "GPS coordinates present"})
                    continue

                str_val = _decode_val(value)
                if not str_val:
                    continue
                raw_searchable_texts.append(f"{tag_name}: {str_val}")

                if tag_name == "Make":
                    camera_info["make"] = str_val
                elif tag_name == "Model":
                    camera_info["model"] = str_val
                elif tag_name in ("LensModel", "LensMake"):
                    camera_info["lens"] = str_val if not camera_info["lens"] else f"{camera_info['lens']} {str_val}"
                elif tag_name == "Software":
                    camera_info["software"] = str_val
                elif tag_name in ("DateTimeOriginal", "DateTime", "DateTimeDigitized"):
                    if not camera_info["datetime"]:
                        camera_info["datetime"] = str_val
                elif tag_name == "ExposureTime":
                    exposure_parts.append(f"{_format_rational(value)}s")
                elif tag_name == "FNumber":
                    exposure_parts.append(f"f/{_format_rational(value)}")
                elif tag_name == "ISOSpeedRatings":
                    camera_info["iso"] = str_val
                    exposure_parts.append(f"ISO {str_val}")
                elif tag_name == "FocalLength":
                    camera_info["focal_length"] = f"{_format_rational(value)}mm"

                if tag_name in (
                    "Make", "Model", "LensModel", "DateTime", "DateTimeOriginal",
                    "DateTimeDigitized", "Software", "ExposureTime", "FNumber",
                    "ISOSpeedRatings", "FocalLength", "Flash", "ColorSpace",
                    "Orientation", "Artist", "Copyright", "ImageDescription"
                ):
                    display_val = _format_rational(value) if tag_name in ("ExposureTime", "FNumber", "FocalLength") else str_val
                    exif_fields.append({"tag": tag_name, "value": display_val[:120]})

            if exposure_parts:
                camera_info["exposure"] = " · ".join(exposure_parts)
    except Exception as exc:
        logger.debug(f"EXIF parsing warning: {exc}")

    # ── 2. PIL info / PNG text chunks / XMP / ICC ───────────────────────────
    png_chunk_hits: List[str] = []
    info = getattr(pil_image, "info", {}) or {}

    if "icc_profile" in info and info["icc_profile"]:
        camera_info["has_icc"] = True
        camera_info["icc_size_bytes"] = len(info["icc_profile"])

    for k, v in info.items():
        if k in ("icc_profile", "exif"):
            continue
        k_lower = str(k).lower()
        val_str = _decode_val(v)
        raw_searchable_texts.append(f"{k}: {val_str}")
        if k_lower in AI_PNG_KEYS and val_str:
            png_chunk_hits.append(f"PNG chunk '{k}' ({len(val_str)} chars)")
            if k_lower in ("parameters", "prompt", "workflow", "sd-metadata", "dream"):
                # Stable Diffusion / ComfyUI generation prompt chunks
                if not any("Generation" in x for x in ai_indicators):
                    ai_indicators.append(f"PNG '{k}' text chunk (generative prompt/parameters)")

    # ── 3. Raw XMP / C2PA / JUMBF / IPTC marker scan ────────────────────────
    # Restrict raw byte search to pre-entropy metadata headers (before JPEG SOS 0xFFDA or PNG IDAT)
    # plus tail bytes (some encoders append XMP/C2PA boxes at end) so pixel entropy never false-matches.
    if detected_format == "JPEG":
        sos_idx = file_bytes.find(b"\xff\xda")
        header_bytes = file_bytes[:sos_idx] if sos_idx != -1 else file_bytes[:262144]
    elif detected_format == "PNG":
        idat_idx = file_bytes.find(b"IDAT")
        header_bytes = file_bytes[:idat_idx] if idat_idx != -1 else file_bytes[:262144]
    else:
        header_bytes = file_bytes[:262144]

    tail_slice = file_bytes[-65536:] if len(file_bytes) > 262144 else b""
    # Only keep ASCII-like substrings from tail if XML/C2PA is appended
    scan_blob = header_bytes.decode("latin-1", errors="ignore") + "\n" + tail_slice.decode("latin-1", errors="ignore")
    scan_lower = scan_blob.lower()

    has_c2pa = False
    if "c2pa" in scan_lower or "jumb" in scan_lower or "contentcredentials" in scan_lower:
        has_c2pa = True
        if "trainedalgorithmicmedia" in scan_lower or "c2pa.ai" in scan_lower:
            ai_indicators.append("C2PA Content Credentials indicating AI generation")
        elif "digitalcapture" in scan_lower:
            evidence.append("C2PA/XMP DigitalSourceType indicates digitalCapture (camera).")
        else:
            evidence.append("C2PA / JUMBF provenance container detected in file bytes.")

    # Search all collected textual metadata + XMP XML blocks
    xmp_matches = re.findall(r"<x:xmpmeta.*?</x:xmpmeta>", scan_blob, flags=re.DOTALL | re.IGNORECASE)
    for xm in xmp_matches:
        raw_searchable_texts.append(xm[:8000])

    # Search only structured metadata strings (EXIF tags, PNG text info, XMP blocks, pre-SOS header text)
    header_only_lower = header_bytes.decode("latin-1", errors="ignore").lower()
    combined_text = ("\n".join(raw_searchable_texts).lower()) + "\n" + header_only_lower

    for kw, label in AI_GENERATOR_KEYWORDS:
        if kw in combined_text:
            if label not in ai_indicators:
                ai_indicators.append(label)

    for kw, label in EDITOR_KEYWORDS:
        if kw in combined_text:
            if label not in editor_indicators:
                editor_indicators.append(label)

    # ── 4. JPEG Quantization Tables ─────────────────────────────────────────
    quant_tables = getattr(pil_image, "quantization", None)
    if quant_tables:
        camera_info["jpeg_quant_tables"] = len(quant_tables)
        try:
            # Rough quantization scale indicator (table 0 DC/mid mean)
            t0 = quant_tables.get(0) or next(iter(quant_tables.values()))
            mean_q = sum(t0[:16]) / 16.0
            if mean_q <= 4.0:
                camera_info["jpeg_estimated_quality"] = "High (~90–98)"
            elif mean_q <= 12.0:
                camera_info["jpeg_estimated_quality"] = "Medium-High (~75–89)"
            else:
                camera_info["jpeg_estimated_quality"] = "Compressed (<75)"
        except Exception:
            pass

    # ── 5. Determine Stripped Status, Indicators & Score ────────────────────
    has_camera_hw = bool(camera_info["make"] or camera_info["model"])
    has_exposure = bool(camera_info["exposure"] or camera_info["lens"])

    if not has_exif and not png_chunk_hits and not xmp_matches and not has_c2pa:
        stripped = "true"
    elif has_camera_hw or has_exif or xmp_matches:
        stripped = "false"
    else:
        stripped = "unknown"

    # Build human-readable evidence list
    if ai_indicators:
        evidence.append(f"AI metadata markers found: {', '.join(ai_indicators)}.")
    if editor_indicators:
        evidence.append(f"Editor software tag found: {', '.join(editor_indicators)}.")
    if has_camera_hw:
        cam_str = " ".join(x for x in [camera_info["make"], camera_info["model"]] if x)
        evidence.append(f"Camera device EXIF present: {cam_str}.")
    if has_exposure:
        evidence.append(f"Camera exposure settings present ({camera_info['exposure'] or camera_info['lens']}).")
    if gps_present:
        evidence.append("GPS location coordinates embedded in EXIF.")
    if camera_info["has_icc"]:
        evidence.append(f"ICC color profile embedded ({camera_info['icc_size_bytes']} bytes).")
    if quant_tables:
        q_desc = camera_info["jpeg_estimated_quality"] or "present"
        evidence.append(f"JPEG quantization tables: {len(quant_tables)} table(s) ({q_desc}).")
    if stripped == "true":
        evidence.append(
            "EXIF/XMP camera metadata is absent (commonly stripped by social platforms, "
            "messaging apps, screenshots, or AI generators)."
        )

    # AI indicator flag
    if ai_indicators:
        ai_indicator_flag = "true"
    elif has_camera_hw and has_exposure:
        ai_indicator_flag = "false"
    else:
        ai_indicator_flag = "unknown"

    editor_indicator_flag = "true" if editor_indicators else ("false" if has_camera_hw else "unknown")

    # Compute metadata_score in [0, 1] representing AI likelihood from metadata ONLY.
    # Rule: Missing metadata alone adds only a very small weight (not strong evidence of AI).
    if ai_indicators:
        metadata_score = 0.90
    elif has_camera_hw and has_exposure and not editor_indicators:
        metadata_score = 0.08
    elif has_camera_hw:
        metadata_score = 0.14
    elif editor_indicators:
        # Presence of traditional editing software without AI tags
        metadata_score = 0.22
    elif stripped == "true":
        # Missing metadata adds only slight baseline shift above neutral-low (0.28)
        metadata_score = 0.28
    else:
        metadata_score = 0.25

    return {
        "evidence": evidence,
        "ai_indicators": ai_indicators,
        "editor_indicators": editor_indicators,
        "ai_indicator": ai_indicator_flag,
        "editor_indicator": editor_indicator_flag,
        "metadata_score": round(float(metadata_score), 3),
        "camera_info": camera_info,
        "exif_fields": exif_fields,
        "has_exif": has_exif,
        "gps_present": gps_present,
        "software_editor_flag": len(editor_indicators) > 0,
        "stripped": stripped,
        "caveat": METADATA_CAVEAT,
        # Preserve legacy 'note' and 'fields' keys for backwards compatibility
        "fields": exif_fields,
        "note": METADATA_CAVEAT,
    }
