# ForensiScan (Prototype v1)

**ForensiScan** is a lightweight, responsive digital image forensics web application engineered for hackathon demonstrations. It analyzes image tampering, splicing, copy-move cloning, and **AI vs Non-AI provenance/editing** using a multi-stage Single-Page Application (Upload Dashboard → Live Processing View → Results Dashboard).

> ⚠️ **Investigative Disclaimer:** ELA and AI-forensic detectors provide investigative clues, not conclusive proof of tampering or AI generation. Sharp edges, high-contrast textures, heavy JPEG recompression, resizing, and screenshots can trigger elevated signals. Metadata can also be stripped or forged.

---

## ⚡ Features & Capabilities

### 1. Tampering Detection Layer (ELA + CNN)
- **Error Level Analysis (`ela.py`)**: Re-saves images at configurable JPEG quality (default $Q=90$), computes absolute per-pixel differences, and auto-scales residuals ($255/\max$). Automatically detects PNG/RGBA inputs and emits lossless reliability warnings.
- **Thermal Heatmap & ROI Clustering (`heatmap.py`)**: Gaussian-smoothes residuals, applies INFERNO colormap overlays, isolates Regions of Interest (ROIs), and computes Canny edge-density warnings for high-contrast textures.
- **CNN Tampering Classifier (`cnn_inference.py`)**: Loads `models/forensiscan_cnn.keras` at startup and fuses neural tampering probability ($50\%$) with deterministic ELA spatial heuristics ($50\%$), plus optional Grad-CAM heatmaps.

### 2. AI vs Non-AI Forensic Classification Layer
ForensiScan runs a dedicated provenance & synthetic-detection layer alongside tampering analysis and outputs two structured verdicts (with `0.00–1.00` confidence, `Low / Medium / High` labels, expandable evidence lists, and explicit caveats):

- **Origin Verdict**:
  - `Not AI-Generated`
  - `Partially AI-Generated` *(e.g., AI inpainting or generative fill inside a real photo)*
  - `Fully AI-Generated`
  - `Inconclusive` *(honest fallback when signals conflict or resolution/compression degrades reliability)*
- **Edit-Type Verdict**:
  - `Unedited / No edits detected`
  - `AI-Edited`
  - `Non-AI Edited` *(splicing, copy-move cloning, retouching, resize/crop/recompression, editor software traces)*
  - `Not applicable (fully synthetic image)`
  - `Inconclusive`

#### How the AI-vs-Real Signals Work
1. **Metadata & Provenance Inspection (`metadata_check.py`)**: Parses EXIF (camera make/model, lens, exposure, GPS, software, timestamps), XMP/IPTC `DigitalSourceType` (e.g. `trainedAlgorithmicMedia`), C2PA / JUMBF Content Credentials markers, PNG text chunks (`parameters`, `prompt`, `workflow`, `Dream`), ICC profiles, and JPEG quantization tables. Missing metadata alone adds only a tiny weight (`0.28`) because social apps routinely strip EXIF.
2. **Frequency & Noise Residual Analysis (`frequency_analysis.py`)**:
   - **2D FFT Spectrum**: Computes Hann-windowed 2D FFT, radially averaged power spectrum, spectral fall-off slope, and off-axis periodic upsampling/checkerboard peaks.
   - **Noise Residual**: Extracts median-denoised noise residuals and computes variance, Fisher kurtosis (`scipy.stats.kurtosis`), spatial uniformity, and RGB cross-channel correlation.
   - **Local Patch Consistency**: Evaluates per-patch texture-normalized noise and high-frequency energy across grid blocks to flag localized AI inpainting vs uniform synthetic textures vs natural camera sensor noise.
3. **Copy-Move Clone Detection (`classification.py`)**: Self-matches ORB keypoints with geometric shift clustering to identify duplicated source/target regions typical of traditional cloning/retouching.
4. **AI Classifier (`ai_classifier.py`)**:
   - **Trained mode**: If `models/ai_detector.keras` (or `.onnx` / `.pt`) exists, loads it once at startup and returns $P(\text{AI-generated})$.
   - **Heuristic mode** (default when no trained AI detector weights are present — clearly labeled *"Heuristic estimate, no trained AI detector loaded"*):
     $$\text{AI}_{\text{heuristic}} = 0.30 \cdot S_{\text{metadata}} + 0.30 \cdot S_{\text{frequency}} + 0.25 \cdot S_{\text{residual}} + 0.15 \cdot S_{\text{patch}}$$

---

## 📁 Project Architecture

```text
forensiscan-antigravity/
├── app.py                  # Flask server, REST endpoints & ReportLab PDF builder
├── ela.py                  # Error Level Analysis core engine
├── heatmap.py              # Thermal colormap overlay & ROI bounding-box detector
├── score.py                # Dual-engine ELA + CNN fusion scorer
├── cnn_inference.py        # Trained CNN loader, inference & Grad-CAM generator
├── metadata_check.py       # EXIF / XMP / C2PA / IPTC / PNG chunk provenance inspector
├── frequency_analysis.py   # 2D FFT spectrum, noise residual & local patch consistency
├── ai_classifier.py        # Trained or heuristic AI-vs-Real scorer
├── classification.py       # Origin/Edit-Type verdict logic & ORB copy-move detector
├── train_cnn.py            # Tampering ELA-CNN training pipeline
├── train_ai_detector.py    # Offline AI-vs-Real classifier trainer
├── evaluate_model.py       # Evaluates tampering CNN & writes models/metrics.json
├── requirements.txt        # Python dependencies
├── samples/                # Calibration & automated test sample images
└── static/
    ├── index.html          # 3-screen SPA (Upload -> Processing -> Results)
    ├── css/style.css       # Contrast-compliant (>=4.5:1) dark cyber theme
    ├── js/main.js          # Client SPA controller, sliders, recent scans, benchmark tabs
    └── samples/            # Built-in 1-click hackathon demo samples
```

---

## 🚀 Quickstart

```bash
pip install -r requirements.txt
python app.py
```

Open **http://localhost:5000** in your browser.

## ☁️ Deploy to Render

The repository includes a Render Blueprint (`render.yaml`). Push it to GitHub, then:

1. Open **Render → Blueprints → New Blueprint Instance**.
2. Select the `Tejaswinisrinivasan/forensic-scan` repository.
3. Render will use Python 3.11.11 and deploy the `forensic-scan` web service.
4. Wait for the deploy to finish, then open `/api/health` on the generated Render URL.

---

## 🧠 Training the AI-vs-Real Detector (`train_ai_detector.py`)

ForensiScan **never** ships fabricated AI metrics or silently downloads unverified datasets. When no trained AI detector exists, it runs honestly in **Heuristic estimate** mode and displays *"AI detector not trained or evaluated yet"* in the Benchmark modal.

To train a real AI-vs-Real model (`models/ai_detector.keras`):

1. Organize your labeled dataset locally into two directories:
   ```text
   data/ai_dataset/
   ├── real/    # Genuine camera photographs (.jpg, .png, .webp)
   └── ai/      # AI-generated images (e.g. Stable Diffusion, Midjourney, DALL-E, Flux)
   ```
2. Run the training script:
   ```bash
   python train_ai_detector.py --epochs 12 --batch-size 16
   ```
   *(Pass `--no-mobilenet` to train the lightweight scratch CNN offline without ImageNet backbone weights.)*
3. The script creates:
   - `models/ai_detector.keras` (automatically detected on next server start via `"trained"` mode)
   - `models/ai_metrics.json` (real test-set accuracy, precision, recall, F1, ROC-AUC, and confusion matrix surfaced in `GET /api/ai-metrics` and the UI Benchmark modal)

---

## ⚠️ Limitations

- **Lossless PNGs & Screenshots**: PNG images lack prior JPEG DCT quantization blocks, reducing ELA sensitivity, and OS screenshots introduce uniform sub-pixel/compositor smoothing that can mimic synthetic textures.
- **Heavy Social-Media Compression / Tiny Images**: Images $< 300\text{ px}$ or re-encoded at low quality lose high-frequency sensor noise and FFT upsampling traces, lowering confidence or yielding `Inconclusive`.
- **Metadata Fragility**: Social platforms and messaging apps strip EXIF/C2PA data, while adversarial tools can inject spoofed camera or editor tags. Metadata is always treated strictly as a supporting clue.
- **Probabilistic Classification**: Both tampering CNNs and AI detectors are probabilistic indicators, not courtroom proof.

---

## 📡 API Reference

- `GET /api/health` — Returns service health, tampering CNN status, and AI detector mode (`trained` vs `heuristic`).
- `GET /api/metrics` — Returns tampering CNN test metrics (`models/metrics.json`).
- `GET /api/ai-metrics` — Returns AI detector evaluation metrics (`models/ai_metrics.json`), or `{"available": false}` if not trained yet.
- `POST /api/analyze` — Accepts `image`, `quality` (50–100), `overlay_type` (`ela` | `gradcam`), `overlay_opacity` (0–1); returns ELA/CNN results + full `ai_analysis` payload + base64 images + stage timings.
- `POST /api/report` — Generates and returns an A4 ReportLab PDF forensic dossier covering both tampering and AI vs Non-AI findings.

---

## 🧪 Running Verification Tests

```bash
python test_full_suite.py
```
