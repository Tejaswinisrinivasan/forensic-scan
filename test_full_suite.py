"""
test_full_suite.py - Comprehensive End-to-End Test for ForensiScan + AI vs Non-AI Layer
Verifies health, metrics, ai-metrics, camera photo, spliced/copy-move edits, PNG, tiny image,
grayscale image, AI prompt metadata image, PDF report generation, and SPA HTML integrity.
"""

import io
import json
import os
import urllib.request


def post_multipart(url, fields, files):
    boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW"
    body = io.BytesIO()
    for k, v in fields.items():
        body.write(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        )
    for k, (filename, content, content_type) in files.items():
        body.write(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"; filename="{filename}"\r\n'
            f'Content-Type: {content_type}\r\n\r\n'.encode()
        )
        body.write(content)
        body.write(b"\r\n")
    body.write(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(
        url,
        data=body.getvalue(),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req) as resp:
        return resp.status, resp.read()


def analyze_sample(path, fields=None):
    fields = fields or {}
    fname = os.path.basename(path)
    ctype = "image/png" if fname.lower().endswith(".png") else "image/jpeg"
    with open(path, "rb") as f:
        raw = f.read()
    status, data = post_multipart(
        "http://localhost:5000/api/analyze", fields, {"image": (fname, raw, ctype)}
    )
    assert status == 200
    res = json.loads(data)
    assert res["status"] == "success"
    ai = res["ai_analysis"]
    sigs = ai["signals"]
    print(
        f"  [{fname:24s}] Tamper={res['suspicion_score']:.2f} ({res['verdict']:16s}) | "
        f"Origin={ai['origin']['verdict']:22s} ({ai['origin']['confidence']:.2f}, {ai['origin']['confidence_label']}) | "
        f"Edit={ai['edit_type']['verdict']:28s} ({ai['edit_type']['confidence']:.2f}) | "
        f"Signals(M={sigs['metadata_score']:.2f}, F={sigs['frequency_score']:.2f}, "
        f"R={sigs['residual_score']:.2f}, P={sigs['patch_inconsistency_score']:.2f}, AI={sigs['ai_classifier_score']:.2f}) | "
        f"{res['processing_time_ms']:.0f}ms"
    )
    return res


def main():
    print("=== 1. Testing GET /api/health ===")
    with urllib.request.urlopen("http://localhost:5000/api/health") as r:
        health = json.loads(r.read())
        print(f"Health: {health['status']} | CNN: {health['cnn_model']} | AI mode: {health['ai_detector']['mode']}")
        assert health["status"] == "ok"
        assert health["cnn_active"] is True
        assert "ai_detector" in health

    print("\n=== 2. Testing GET /api/metrics & GET /api/ai-metrics ===")
    with urllib.request.urlopen("http://localhost:5000/api/metrics") as r:
        metrics = json.loads(r.read())
        assert metrics["status"] == "available"
        print(f"Tampering CNN Accuracy: {metrics['metrics']['accuracy']}")

    with urllib.request.urlopen("http://localhost:5000/api/ai-metrics") as r:
        aim = json.loads(r.read())
        print(f"AI Metrics available: {aim.get('available')}")
        assert "available" in aim

    print("\n=== 3. Testing POST /api/analyze across all calibration samples ===")
    res_cam = analyze_sample("samples/camera_photo.jpg")
    assert res_cam["ai_analysis"]["origin"]["verdict"] in ("Not AI-Generated", "Inconclusive")
    assert res_cam["ai_analysis"]["edit_type"]["verdict"] == "Unedited / No edits detected"
    assert res_cam["ai_analysis"]["origin"]["mode"] == "heuristic"
    assert "power_spectrum" in res_cam["ai_analysis"]["images"]
    assert "residual_map" in res_cam["ai_analysis"]["images"]
    assert "patch_heatmap" in res_cam["ai_analysis"]["images"]

    res_tamp = analyze_sample("samples/tampered_splice.jpg", {"quality": "85", "overlay_type": "gradcam", "overlay_opacity": "0.65"})
    assert res_tamp["ai_analysis"]["edit_type"]["verdict"] == "Non-AI Edited"
    assert len(res_tamp["roi_list"]) > 0

    res_cm = analyze_sample("samples/copy_move_edited.jpg")
    assert res_cm["ai_analysis"]["copy_move"]["copy_move_detected"] is True
    assert res_cm["ai_analysis"]["edit_type"]["verdict"] == "Non-AI Edited"

    res_png = analyze_sample("samples/lossless_sample.png")
    assert any("PNG" in w for w in res_png["warnings"])

    res_tiny = analyze_sample("samples/tiny_lowres.jpg")
    assert any("small" in w for w in res_tiny["warnings"])

    res_gray = analyze_sample("samples/grayscale_photo.jpg")
    assert any("Grayscale" in w for w in res_gray["warnings"])

    res_ai = analyze_sample("samples/ai_prompt_metadata.png")
    assert res_ai["ai_analysis"]["origin"]["verdict"] == "Fully AI-Generated"
    assert res_ai["ai_analysis"]["edit_type"]["verdict"] == "Not applicable (fully synthetic image)"
    assert len(res_ai["ai_analysis"]["metadata_findings"]["ai_indicators"]) > 0

    print("\n=== 4. Testing POST /api/report (PDF with AI vs Non-AI section) ===")
    req_pdf = urllib.request.Request(
        "http://localhost:5000/api/report",
        data=json.dumps(res_cm).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req_pdf) as resp:
        pdf_bytes = resp.read()
        print(f"PDF status: {resp.status} | Length: {len(pdf_bytes)} bytes")
        assert pdf_bytes.startswith(b"%PDF")
        assert len(pdf_bytes) > 5000

    print("\n=== 5. Testing GET / HTML & SPA structure ===")
    with urllib.request.urlopen("http://localhost:5000/") as r:
        html = r.read().decode("utf-8")
        for required in (
            "screenUpload", "screenProcessing", "screenResults",
            "aiForensicsCard", "aiVisualsCard", "stageMetadata",
            "stageFrequency", "stageAiClassify", "tabAiDetector"
        ):
            assert required in html, f"Missing {required} in index.html"
        for forbidden in (
            "How ELA works", "How ForensiScan works",
            "Scope and limitations", "Roadmap", "permanent-disclaimer-banner",
            "warningsBox", "warningList", "inline-disclaimer", "ai-caveat-block",
            "exif-note", "⚠"
        ):
            assert forbidden not in html, f"Removed section or warning UI {forbidden} present in HTML!"
        print("HTML structure and removed-section / no-warning-UI checks passed!")

    print("\n=== 6. Verifying JS DOM ID references match HTML & no warning signs in JS ===")
    import re
    with open("static/js/main.js", encoding="utf-8") as f:
        js_src = f.read()
    assert "⚠" not in js_src, "Warning icon '⚠' still present in main.js!"
    assert "renderWarnings" not in js_src, "Dead renderWarnings function still present in main.js!"
    assert "warningsBox" not in js_src, "Dead warningsBox ref still present in main.js!"
    html_ids = set(re.findall(r'id="([^"]+)"', html))
    dynamic_js_ids = set(re.findall(r'id="([^"]+)"', js_src))
    js_refs = {a or b for a, b in re.findall(r'\$\("([^"]+)"\)|getElementById\("([^"]+)"\)', js_src)}
    missing_ids = sorted(js_refs - html_ids - dynamic_js_ids)
    assert not missing_ids, f"Missing DOM IDs referenced in main.js: {missing_ids}"
    print(f"All {len(js_refs)} JS DOM IDs verified present in index.html (or created dynamically in JS)!")

    print("\n=======================================================")
    print(">>> ALL AUTOMATED TESTS PASSED WITH 100% SUCCESS! <<<")
    print("=======================================================")


if __name__ == "__main__":
    main()
