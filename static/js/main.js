/**
 * main.js — ForensiScan v2 SPA Controller
 * Three-screen flow: Upload → Processing → Results
 * Features: drag-drop, live stages, ELA slider, opacity slider,
 *           heatmap type toggle, ROI click, recent scans, PDF report,
 *           metrics modal, comparison slider.
 */

"use strict";

/* ══════════════════════════════════════════════════════════════════
   STATE
══════════════════════════════════════════════════════════════════ */
const STATE = {
  currentScreen: "upload",    // "upload" | "processing" | "results"
  currentResult: null,        // last API response object
  currentFile: null,          // File or null
  currentQuality: 90,
  currentOpacity: 0.52,
  currentOverlayType: "ela",
  cnnActive: false,
  aiTrainedLoaded: false,
  patchOverlayOn: false,
  sessionTimes: [],           // processing times (ms) in current session
  activeMetricsTab: "tamper", // "tamper" | "ai"
  recentScans: [],            // [{thumb, result, label, score, origin, editType}]
  elaDebounceTimer: null,
};

/* ══════════════════════════════════════════════════════════════════
   DOM REFS
══════════════════════════════════════════════════════════════════ */
const $ = id => document.getElementById(id);

// Nav
const navBrand            = $("navBrand");
const modelStatusIndicator= $("modelStatusIndicator");
const modelStatusText     = $("modelStatusText");
const btnMetrics          = $("btnMetrics");

// Recent scans
const recentBar           = $("recentBar");
const recentThumbs        = $("recentThumbs");
const btnClearRecent      = $("btnClearRecent");

// Screens
const screenUpload        = $("screenUpload");
const screenProcessing    = $("screenProcessing");
const screenResults       = $("screenResults");

// Upload screen
const uploadError         = $("uploadError");
const uploadErrorMsg      = $("uploadErrorMsg");
const btnCloseUploadError = $("btnCloseUploadError");
const dropZone            = $("dropZone");
const fileInput           = $("fileInput");
const btnBrowse           = $("btnBrowse");
const dzEmpty             = $("dzEmpty");
const dzPreview           = $("dzPreview");
const imagePreview        = $("imagePreview");
const previewFilename     = $("previewFilename");
const previewMeta         = $("previewMeta");
const btnAnalyze          = $("btnAnalyze");
const btnReset            = $("btnReset");

// Processing screen
const processingCurrentStage = $("processingCurrentStage");
const stageValidate       = $("stageValidate");
const stageMetadata       = $("stageMetadata");
const stageEla            = $("stageEla");
const stageFrequency      = $("stageFrequency");
const stageCnn            = $("stageCnn");
const stageCnnLabel       = $("stageCnnLabel");
const stageAiClassify     = $("stageAiClassify");
const stageAiLabel        = $("stageAiLabel");
const stageHeatmap        = $("stageHeatmap");
const stageReport         = $("stageReport");

// Results screen
const resultsError        = $("resultsError");
const resultsErrorMsg     = $("resultsErrorMsg");
const btnCloseResultsError= $("btnCloseResultsError");

const gaugeCircle         = $("gaugeCircle");
const gaugeScoreText      = $("gaugeScoreText");
const gaugeCaptionSub     = $("gaugeCaptionSub");
const verdictPill         = $("verdictPill");
const timeBadge           = $("timeBadge");
const timeMs              = $("timeMs");
const targetChip          = $("targetChip");
const verdictHeading      = $("verdictHeading");

const sbFinal             = $("sbFinal");
const sbEla               = $("sbEla");
const sbCnn               = $("sbCnn");
const sbAgreement         = $("sbAgreement");

const btnPdfReport        = $("btnPdfReport");
const btnPdfReportBottom  = $("btnPdfReportBottom");
const btnNewScan          = $("btnNewScan");
const btnNewScanBottom    = $("btnNewScanBottom");

// Controls
const elaQualitySlider    = $("elaQualitySlider");
const elaQualityVal       = $("elaQualityVal");
const opacitySlider       = $("opacitySlider");
const opacityVal          = $("opacityVal");
const btnElaHeatmap       = $("btnElaHeatmap");
const btnGradcam          = $("btnGradcam");
const btnGridView         = $("btnGridView");
const btnSliderView       = $("btnSliderView");

// Visualizer
const quadGrid            = $("quadGrid");
const sliderContainer     = $("sliderContainer");
const imgOriginal         = $("imgOriginal");
const imgEla              = $("imgEla");
const imgHeatmap          = $("imgHeatmap");
const imgHeatmapBlend     = $("imgHeatmapBlend");
const imgBoxes            = $("imgBoxes");
const footerElaScale      = $("footerElaScale");
const footerBoxesCount    = $("footerBoxesCount");
const heatmapFooter       = $("heatmapFooter");
const elaBadgeQ           = $("elaBadgeQ");

const sliderBgImg         = $("sliderBgImg");
const sliderFgImg         = $("sliderFgImg");
const sliderFgWrap        = $("sliderFgWrap");
const sliderDivider       = $("sliderDivider");
const sliderRightLabel    = $("sliderRightLabel");

// Meta & EXIF
const infoFilename        = $("infoFilename");
const infoFormat          = $("infoFormat");
const infoRes             = $("infoRes");
const infoMP              = $("infoMP");
const infoSize            = $("infoSize");
const infoMode            = $("infoMode");
const infoQuality         = $("infoQuality");
const infoScale           = $("infoScale");
const exifContent         = $("exifContent");

// ELA stats
const statMean            = $("statMean");
const statMax             = $("statMax");
const statHighRatio       = $("statHighRatio");
const statConcentration   = $("statConcentration");
const statPeakMean        = $("statPeakMean");
const statStd             = $("statStd");

// Timing
const timingTotal         = $("timingTotal");
const timingMeta          = $("timingMeta");
const timingEla           = $("timingEla");
const timingHeatmap       = $("timingHeatmap");
const timingCnn           = $("timingCnn");
const timingFreq          = $("timingFreq");
const timingAi            = $("timingAi");
const timingTarget        = $("timingTarget");

// AI vs Non-AI card & visuals
const aiModeTag             = $("aiModeTag");
const aiOriginBadge         = $("aiOriginBadge");
const aiOriginMeter         = $("aiOriginMeter");
const aiOriginConf          = $("aiOriginConf");
const aiEditBadge           = $("aiEditBadge");
const aiEditMeter           = $("aiEditMeter");
const aiEditConf            = $("aiEditConf");
const aiCombinedSummary     = $("aiCombinedSummary");
const aiFormulaTip          = $("aiFormulaTip");
const sigBarMeta            = $("sigBarMeta");
const sigValMeta            = $("sigValMeta");
const sigBarFreq            = $("sigBarFreq");
const sigValFreq            = $("sigValFreq");
const sigBarRes             = $("sigBarRes");
const sigValRes             = $("sigValRes");
const sigBarPatch           = $("sigBarPatch");
const sigValPatch           = $("sigValPatch");
const sigBarCls             = $("sigBarCls");
const sigValCls             = $("sigValCls");
const aiOriginEvidenceList  = $("aiOriginEvidenceList");
const aiEditEvidenceList    = $("aiEditEvidenceList");
const aiMetaFindingsText    = $("aiMetaFindingsText");

const btnTogglePatchOverlay = $("btnTogglePatchOverlay");
const imgPowerSpectrum      = $("imgPowerSpectrum");
const footerSpectrumStats   = $("footerSpectrumStats");
const imgResidualMap        = $("imgResidualMap");
const footerResidualStats   = $("footerResidualStats");
const imgPatchHeatmap       = $("imgPatchHeatmap");
const patchOverlayCanvas    = $("patchOverlayCanvas");
const patchBadgeCount       = $("patchBadgeCount");
const footerPatchInfo       = $("footerPatchInfo");
const flaggedPatchesWrap    = $("flaggedPatchesWrap");
const patchChips            = $("patchChips");
const copyMoveBanner        = $("copyMoveBanner");

// ROI
const roiBadgeCount       = $("roiBadgeCount");
const noRoiMsg            = $("noRoiMsg");
const roiTable            = $("roiTable");
const roiTbody            = $("roiTbody");

// Metrics modal
const metricsModal        = $("metricsModal");
const metricsBody         = $("metricsBody");
const btnCloseMetrics     = $("btnCloseMetrics");
const tabTamperModel      = $("tabTamperModel");
const tabAiDetector       = $("tabAiDetector");

/* ══════════════════════════════════════════════════════════════════
   SCREEN TRANSITIONS
══════════════════════════════════════════════════════════════════ */
function showScreen(name) {
  screenUpload.hidden     = (name !== "upload");
  screenProcessing.hidden = (name !== "processing");
  screenResults.hidden    = (name !== "results");
  STATE.currentScreen = name;
  window.scrollTo({ top: 0, behavior: "smooth" });
}

/* ══════════════════════════════════════════════════════════════════
   HEALTH CHECK
══════════════════════════════════════════════════════════════════ */
async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) return;
    const data = await res.json();
    STATE.cnnActive = data.cnn_active === true;

    if (STATE.cnnActive) {
      modelStatusIndicator.classList.add("cnn-online");
      modelStatusIndicator.classList.remove("cnn-offline");
      modelStatusText.textContent = "ONLINE (ACTIVE)";
      modelStatusText.className = "emerald-text glow-emerald";
    } else {
      modelStatusIndicator.classList.add("cnn-offline");
      modelStatusIndicator.classList.remove("cnn-online");
      modelStatusText.textContent = "OFFLINE";
      modelStatusText.className = "";
    }

    // Update CNN & AI stage labels on processing screen
    STATE.aiTrainedLoaded = data.ai_detector?.trained_loaded === true;

    if (STATE.cnnActive) {
      stageCnnLabel.textContent = "CNN model under process...";
    } else {
      stageCnnLabel.textContent = "CNN model not available, using ELA only";
    }

    if (STATE.aiTrainedLoaded) {
      stageAiLabel.textContent = "AI-vs-real classification...";
    } else {
      stageAiLabel.textContent = "AI detector not trained, using heuristic estimate";
    }

    // Grad-CAM toggle — disable when CNN offline
    btnGradcam.setAttribute("aria-disabled", STATE.cnnActive ? "false" : "true");
  } catch (_) { /* silent */ }
}

/* ══════════════════════════════════════════════════════════════════
   FILE HANDLING
══════════════════════════════════════════════════════════════════ */
const MAX_SIZE = 10 * 1024 * 1024;
const ALLOWED_TYPES = ["image/jpeg", "image/png"];
const ALLOWED_EXTS  = /\.(jpe?g|png)$/i;

function showUploadError(msg) {
  uploadErrorMsg.textContent = msg;
  uploadError.hidden = false;
  uploadError.scrollIntoView({ behavior: "smooth", block: "nearest" });
}
function clearUploadError() { uploadError.hidden = true; }

function validateFile(file) {
  if (!file) return "No file selected.";
  if (!ALLOWED_TYPES.includes(file.type) && !ALLOWED_EXTS.test(file.name)) {
    return `Unsupported format: "${file.name}". Only JPEG and PNG are accepted.`;
  }
  if (file.size > MAX_SIZE) {
    return `File is too large (${(file.size / 1024 / 1024).toFixed(1)} MB). Max 10 MB.`;
  }
  return null;
}

function loadFile(file) {
  clearUploadError();
  const err = validateFile(file);
  if (err) { showUploadError(err); return; }

  STATE.currentFile = file;
  const url = URL.createObjectURL(file);

  imagePreview.onload = () => {
    const kbStr = (file.size / 1024).toFixed(0) + " KB";
    const dim = `${imagePreview.naturalWidth} × ${imagePreview.naturalHeight} px`;
    previewFilename.textContent = file.name;
    previewMeta.textContent = `${kbStr} · ${dim}`;
    dzEmpty.hidden = true;
    dzPreview.hidden = false;
  };
  imagePreview.src = url;
}

function resetUpload() {
  STATE.currentFile = null;
  fileInput.value = "";
  imagePreview.src = "";
  dzEmpty.hidden = false;
  dzPreview.hidden = true;
  clearUploadError();
}

/* ── Drag & Drop ───────────────────────────────────────────────── */
dropZone.addEventListener("dragover", e => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});
["dragleave", "dragend"].forEach(evt =>
  dropZone.addEventListener(evt, () => dropZone.classList.remove("drag-over"))
);
dropZone.addEventListener("drop", e => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  const file = e.dataTransfer?.files?.[0];
  if (file) loadFile(file);
});
dropZone.addEventListener("click", e => {
  if (e.target !== btnBrowse && e.target !== btnAnalyze && e.target !== btnReset) {
    fileInput.click();
  }
});
dropZone.addEventListener("keydown", e => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
});
fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) loadFile(fileInput.files[0]);
});
btnBrowse.addEventListener("click", e => { e.stopPropagation(); fileInput.click(); });
btnReset.addEventListener("click", e => { e.stopPropagation(); resetUpload(); });
btnAnalyze.addEventListener("click", e => { e.stopPropagation(); startAnalysis(); });

/* ── Sample images ─────────────────────────────────────────────── */
document.querySelectorAll(".btn-sample").forEach(btn => {
  btn.addEventListener("click", async () => {
    const sample = btn.dataset.sample;
    try {
      const res = await fetch(`/samples/${sample}`);
      if (!res.ok) throw new Error(`${res.status}`);
      const blob = await res.blob();
      const file = new File([blob], sample, { type: blob.type });
      loadFile(file);
    } catch (err) {
      showUploadError(`Could not load sample image: ${err.message}`);
    }
  });
});

/* Nav brand → back to upload */
navBrand.addEventListener("click", () => { resetUpload(); showScreen("upload"); });
navBrand.addEventListener("keydown", e => {
  if (e.key === "Enter") { resetUpload(); showScreen("upload"); }
});

/* ══════════════════════════════════════════════════════════════════
   PROCESSING — STAGE ANIMATION
══════════════════════════════════════════════════════════════════ */
const ALL_STAGES = [
  stageValidate,
  stageMetadata,
  stageEla,
  stageFrequency,
  stageCnn,
  stageAiClassify,
  stageHeatmap,
  stageReport,
];

function resetStages() {
  ALL_STAGES.forEach(s => {
    s.dataset.status = "pending";
    s.querySelector(".stage-time").textContent = "";
  });
}

function setStageStatus(el, status, timeMs) {
  el.dataset.status = status;
  if (timeMs !== undefined) {
    el.querySelector(".stage-time").textContent = `${timeMs} ms`;
  }
  processingCurrentStage.textContent = el.querySelector(".stage-name").textContent;
}

async function animateProcessing(cnnAvailable, aiTrainedLoaded, fetchPromise) {
  /*
   * Stages step through in order with minimum ~500ms display time per stage.
   * Last stage waits for backend fetchPromise if still pending.
   */
  const MIN_DISPLAY = 500;

  setStageStatus(stageValidate, "running");
  await delay(MIN_DISPLAY);
  setStageStatus(stageValidate, "done");

  setStageStatus(stageMetadata, "running");
  await delay(MIN_DISPLAY);
  setStageStatus(stageMetadata, "done");

  setStageStatus(stageEla, "running");
  await delay(MIN_DISPLAY);
  setStageStatus(stageEla, "done");

  setStageStatus(stageFrequency, "running");
  await delay(MIN_DISPLAY);
  setStageStatus(stageFrequency, "done");

  if (cnnAvailable) {
    stageCnnLabel.textContent = "CNN model under process...";
    setStageStatus(stageCnn, "running");
    await delay(MIN_DISPLAY);
    setStageStatus(stageCnn, "done");
  } else {
    stageCnnLabel.textContent = "CNN model not available, using ELA only";
    setStageStatus(stageCnn, "skipped");
    await delay(MIN_DISPLAY);
  }

  if (aiTrainedLoaded) {
    stageAiLabel.textContent = "AI-vs-real classification...";
    setStageStatus(stageAiClassify, "running");
    await delay(MIN_DISPLAY);
    setStageStatus(stageAiClassify, "done");
  } else {
    stageAiLabel.textContent = "AI detector not trained, using heuristic estimate";
    setStageStatus(stageAiClassify, "skipped");
    await delay(MIN_DISPLAY);
  }

  setStageStatus(stageHeatmap, "running");
  await delay(MIN_DISPLAY);
  setStageStatus(stageHeatmap, "done");

  setStageStatus(stageReport, "running");
  await Promise.all([fetchPromise, delay(MIN_DISPLAY)]);
  setStageStatus(stageReport, "done");
}

function delay(ms) { return new Promise(r => setTimeout(r, ms)); }

/* ══════════════════════════════════════════════════════════════════
   ANALYSIS — MAIN ENTRY
══════════════════════════════════════════════════════════════════ */
async function startAnalysis(overrideQuality) {
  if (!STATE.currentFile) {
    showUploadError("Please select an image first.");
    return;
  }

  const quality = overrideQuality ?? STATE.currentQuality;

  // Transition to processing screen
  resetStages();
  showScreen("processing");

  const formData = new FormData();
  formData.append("image", STATE.currentFile);
  formData.append("quality", quality);
  formData.append("overlay_type", STATE.currentOverlayType);
  formData.append("overlay_opacity", STATE.currentOpacity);

  let apiResult = null;
  let apiError  = null;

  // Launch fetch concurrently with stage animations
  const fetchPromise = fetch("/api/analyze", { method: "POST", body: formData })
    .then(async r => {
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
      return data;
    })
    .then(d => { apiResult = d; return d; })
    .catch(e => { apiError = e.message; return null; });

  // Run visible progress through stages (min 500 ms each)
  await animateProcessing(STATE.cnnActive, STATE.aiTrainedLoaded, fetchPromise);

  // Update real millisecond stage timings on done ticks
  if (apiResult?.stage_times) {
    const st = apiResult.stage_times;
    if (st.metadata_ms != null) stageMetadata.querySelector(".stage-time").textContent = `${st.metadata_ms} ms`;
    if (st.ela_ms != null) stageEla.querySelector(".stage-time").textContent = `${st.ela_ms} ms`;
    if (st.frequency_ms != null) stageFrequency.querySelector(".stage-time").textContent = `${st.frequency_ms} ms`;
    if (st.cnn_ms != null && STATE.cnnActive) stageCnn.querySelector(".stage-time").textContent = `${st.cnn_ms} ms`;
    if (st.ai_classify_ms != null) stageAiClassify.querySelector(".stage-time").textContent = `${st.ai_classify_ms} ms`;
    if (st.heatmap_ms != null) stageHeatmap.querySelector(".stage-time").textContent = `${st.heatmap_ms} ms`;
  }

  await delay(150);

  if (apiError || (apiResult && apiResult.status !== "success")) {
    const msg = apiResult?.error || apiError || "Unknown error during analysis.";
    showScreen("upload");
    showUploadError(msg);
    return;
  }

  if (apiResult.processing_time_ms != null) {
    STATE.sessionTimes.push(apiResult.processing_time_ms);
  }
  STATE.currentResult = apiResult;
  displayResults(apiResult);
  addToRecentScans(apiResult);
  showScreen("results");
}

/* ══════════════════════════════════════════════════════════════════
   DISPLAY RESULTS
══════════════════════════════════════════════════════════════════ */
function displayResults(d) {
  /* ── Gauge ── */
  const score = d.suspicion_score || 0;
  const circumference = 2 * Math.PI * 64; // r=64 → 402.12
  const offset = circumference * (1 - score);
  gaugeCircle.style.strokeDasharray = circumference;
  gaugeCircle.style.strokeDashoffset = offset;
  gaugeScoreText.textContent = score.toFixed(2);

  // Gauge color by score
  if (score < 0.35) {
    gaugeCircle.style.stroke = "var(--green)";
  } else if (score < 0.65) {
    gaugeCircle.style.stroke = "var(--orange)";
  } else {
    gaugeCircle.style.stroke = "var(--red)";
  }

  /* ── Caption ── */
  const sb = d.score_breakdown || {};
  gaugeCaptionSub.textContent = sb.engine || "ELA Heuristic";

  /* ── Verdict pill ── */
  const verdict = d.verdict || d.heuristic_label || "—";
  verdictPill.textContent = verdict;
  verdictPill.className = "verdict-pill";
  if (/low|authentic/i.test(verdict))   verdictPill.classList.add("low");
  else if (/medium|inconclusive/i.test(verdict)) verdictPill.classList.add("medium");
  else if (/high|tamper/i.test(verdict)) verdictPill.classList.add("high");

  verdictHeading.textContent = verdict;

  /* ── Time badge ── */
  const ms = d.processing_time_ms || 0;
  timeMs.textContent = Math.round(ms);
  if (d.target_time_met) {
    targetChip.textContent = "< 2 s ✓";
    targetChip.classList.remove("missed");
  } else {
    targetChip.textContent = `${(ms/1000).toFixed(1)} s — over 2 s`;
    targetChip.classList.add("missed");
  }

  /* ── Score breakdown ── */
  sbFinal.textContent = score.toFixed(3);
  sbEla.textContent = (sb.ela_heuristic_score ?? d.score_details?.heuristic_score ?? "—");
  if (typeof sbEla.textContent === "number") sbEla.textContent = sbEla.textContent.toFixed(3);

  const cnnS = d.cnn_score;
  sbCnn.textContent = (cnnS != null) ? cnnS.toFixed(3) : "Not available";

  const agree = d.agreement || "ELA only";
  sbAgreement.textContent = agree;
  sbAgreement.className = "sb-val sb-agreement";
  if (/disagree/i.test(agree))  sbAgreement.classList.add("disagree");
  else if (/ela only/i.test(agree)) sbAgreement.classList.add("ela-only");

  /* ── Images ── */
  imgOriginal.src  = d.original_image  || "";
  imgEla.src       = d.ela_image       || "";
  imgHeatmap.src   = d.heatmap_overlay || "";
  imgHeatmapBlend.src = d.original_image || "";
  imgBoxes.src     = d.boxes_overlay   || "";

  // Slider images default
  sliderBgImg.src   = d.heatmap_overlay || "";
  sliderFgImg.src   = d.original_image  || "";

  /* ── Footer info ── */
  const info = d.image_info || {};
  footerElaScale.textContent = `${info.ela_amplification_scale ?? 1}×`;
  footerBoxesCount.textContent = info.detected_regions_count ?? 0;
  elaBadgeQ.textContent = `Q=${info.ela_quality_used ?? STATE.currentQuality}`;
  heatmapFooter.textContent = `Smoothed ELA intensity ${Math.round(STATE.currentOpacity * 100)}% α-blend`;

  /* ── Heatmap opacity ── */
  applyOpacity(STATE.currentOpacity);

  /* ── File info panel ── */
  infoFilename.textContent = info.filename  || "—";
  infoFormat.textContent   = info.detected_format || "—";
  infoRes.textContent      = info.resolution      || "—";
  infoMP.textContent       = info.megapixels != null ? `${info.megapixels} MP` : "—";
  infoSize.textContent     = info.file_size_kb     ? `${info.file_size_kb} KB` : "—";
  infoMode.textContent     = info.color_mode       || "—";
  infoQuality.textContent  = info.ela_quality_used ?? "—";
  infoScale.textContent    = info.ela_amplification_scale != null
                              ? `${info.ela_amplification_scale}×` : "—";

  /* ── EXIF ── */
  renderExif(d.exif);

  /* ── ELA Stats ── */
  const sd = d.score_details || {};
  statMean.textContent         = sd.mean_intensity != null ? sd.mean_intensity.toFixed(2) : "—";
  statMax.textContent          = sd.max_intensity != null ? sd.max_intensity : "—";
  statHighRatio.textContent    = sd.high_pixel_ratio_pct != null ? `${sd.high_pixel_ratio_pct}%` : "—";
  statConcentration.textContent= sd.spatial_concentration_ratio != null ? sd.spatial_concentration_ratio.toFixed(2) : "—";
  statPeakMean.textContent     = sd.peak_to_mean_ratio != null ? sd.peak_to_mean_ratio.toFixed(2) : "—";
  statStd.textContent          = sd.std_intensity != null ? sd.std_intensity.toFixed(2) : "—";

  /* ── Timing ── */
  const st = d.stage_times || {};
  timingTotal.textContent   = `${Math.round(d.processing_time_ms || 0)} ms`;
  timingMeta.textContent    = st.metadata_ms != null ? `${st.metadata_ms} ms` : "—";
  timingEla.textContent     = st.ela_ms      != null ? `${st.ela_ms} ms` : "—";
  timingHeatmap.textContent = st.heatmap_ms  != null ? `${st.heatmap_ms} ms` : "—";
  timingCnn.textContent     = st.cnn_ms      != null ? `${st.cnn_ms} ms` : "N/A (offline)";
  timingFreq.textContent    = st.frequency_ms != null ? `${st.frequency_ms} ms` : "—";
  const aiTotalMs = (st.copy_move_ms || 0) + (st.ai_classify_ms || 0);
  timingAi.textContent      = st.ai_classify_ms != null ? `${aiTotalMs.toFixed(1)} ms` : "—";
  timingTarget.textContent  = d.target_time_met ? "✓ Met" : "✗ Missed";

  /* ── AI vs Non-AI Forensics ── */
  renderAiAnalysis(d.ai_analysis, d.original_image);

  /* ── ROI table ── */
  renderRoiTable(d.roi_list || []);

  /* ── ELA slider sync ── */
  elaQualitySlider.value = info.ela_quality_used ?? STATE.currentQuality;
  elaQualityVal.textContent = elaQualitySlider.value;
  STATE.currentQuality = parseInt(elaQualitySlider.value);
}

/* ── EXIF renderer ── */
function renderExif(exif) {
  if (!exif) {
    exifContent.innerHTML = `<p class="no-data-msg">No EXIF data returned.</p>`;
    return;
  }
  if (!exif.has_exif) {
    exifContent.innerHTML = `<p class="no-data-msg">No EXIF metadata found in this image.</p>`;
    return;
  }
  const fields = exif.fields || [];
  if (!fields.length && !exif.gps_present) {
    exifContent.innerHTML = `<p class="no-data-msg">EXIF present but no readable fields.</p>`;
    return;
  }
  let html = `<table class="exif-table"><thead><tr><th>Tag</th><th>Value</th></tr></thead><tbody>`;
  for (const f of fields) {
    html += `<tr>
      <td>${esc(f.tag)}</td>
      <td>${esc(String(f.value))}</td>
    </tr>`;
  }
  if (exif.gps_present) {
    html += `<tr class="exif-gps-row"><td>GPS</td><td>GPS coordinates present</td></tr>`;
  }
  html += `</tbody></table>`;
  exifContent.innerHTML = html;
}

/* ── ROI table renderer ── */
function renderRoiTable(rois) {
  roiBadgeCount.textContent = `${rois.length} BOUNDED`;
  if (!rois.length) {
    noRoiMsg.hidden = false;
    roiTable.hidden = true;
    return;
  }
  noRoiMsg.hidden = true;
  roiTable.hidden = false;
  roiTbody.innerHTML = "";
  rois.forEach(r => {
    const tr = document.createElement("tr");
    tr.dataset.roiId = r.region_id;
    const sc = r.strength === "High" ? "strength-high"
             : r.strength === "Medium" ? "strength-medium" : "strength-low";
    tr.innerHTML = `
      <td>#${r.region_id}</td>
      <td>(${r.x}, ${r.y})</td>
      <td>${r.width} × ${r.height}</td>
      <td>${r.area_px.toLocaleString()}</td>
      <td>${r.area_pct}%</td>
      <td>${r.mean_ela_error}</td>
      <td>${r.max_ela_error}</td>
      <td class="${sc}">${r.strength}</td>
    `;
    tr.addEventListener("click", () => highlightRoi(r, tr));
    tr.addEventListener("keydown", e => { if (e.key === "Enter") highlightRoi(r, tr); });
    tr.setAttribute("tabindex", "0");
    roiTbody.appendChild(tr);
  });
}

function highlightRoi(roi, trEl) {
  document.querySelectorAll(".roi-table tbody tr").forEach(r => r.classList.remove("active-roi"));
  if (trEl) {
    trEl.classList.add("active-roi");
    trEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  // Focus zoom on Highlighted Regions image
  const nw = imgBoxes.naturalWidth || 1;
  const nh = imgBoxes.naturalHeight || 1;
  const cx = roi.x + (roi.width / 2);
  const cy = roi.y + (roi.height / 2);
  const ox = Math.round((cx / nw) * 100);
  const oy = Math.round((cy / nh) * 100);

  imgBoxes.style.transformOrigin = `${ox}% ${oy}%`;
  imgBoxes.style.transform = "scale(2.2)";
  imgBoxes.style.transition = "transform 350ms ease, transform-origin 350ms ease";
  imgBoxes.dataset.zoomed = "true";

  const boxFooter = document.getElementById("footerBoxesCount")?.parentElement;
  if (boxFooter) {
    boxFooter.innerHTML = `<span style="color:var(--cyan);font-weight:700">ROI #${roi.region_id} Focused:</span> (${roi.x}, ${roi.y}) · ${roi.width}×${roi.height}px · Area ${roi.area_pct}% · Mean Δ: ${roi.mean_ela_error} · Max Δ: ${roi.max_ela_error} · Strength: ${roi.strength} <button type="button" id="btnResetRoiZoom" style="background:none;border:none;color:var(--orange);cursor:pointer;margin-left:6px;text-decoration:underline;">[Reset Zoom]</button>`;
    document.getElementById("btnResetRoiZoom")?.addEventListener("click", resetRoiFocus);
  }

  const boxPanel = document.querySelector('[data-panel="boxes"]');
  if (boxPanel) {
    boxPanel.style.borderColor = "var(--cyan)";
    boxPanel.scrollIntoView({ behavior: "smooth", block: "nearest" });
    setTimeout(() => { boxPanel.style.borderColor = ""; }, 2000);
  }
}

function resetRoiFocus() {
  imgBoxes.style.transform = "none";
  imgBoxes.dataset.zoomed = "false";
  document.querySelectorAll(".roi-table tbody tr").forEach(r => r.classList.remove("active-roi"));
  const count = STATE.currentResult?.image_info?.detected_regions_count ?? 0;
  const boxFooter = document.getElementById("footerBoxesCount")?.parentElement;
  if (boxFooter) {
    boxFooter.innerHTML = `<span id="footerBoxesCount">${count}</span> anomaly cluster(s)`;
  }
}

// Click on Highlighted Regions image to focus on tapped ROI or reset zoom
imgBoxes.addEventListener("click", e => {
  if (imgBoxes.dataset.zoomed === "true") {
    resetRoiFocus();
    return;
  }
  const rect = imgBoxes.getBoundingClientRect();
  const clickX = e.clientX - rect.left;
  const clickY = e.clientY - rect.top;
  const nw = imgBoxes.naturalWidth || 1;
  const nh = imgBoxes.naturalHeight || 1;
  const cw = rect.width;
  const ch = rect.height;

  // Compute rendered image boundaries for object-fit: contain
  const imgRatio = nw / nh;
  const containerRatio = cw / ch;
  let renderW, renderH, offsetX, offsetY;

  if (containerRatio > imgRatio) {
    renderH = ch;
    renderW = ch * imgRatio;
    offsetX = (cw - renderW) / 2;
    offsetY = 0;
  } else {
    renderW = cw;
    renderH = cw / imgRatio;
    offsetX = 0;
    offsetY = (ch - renderH) / 2;
  }

  if (clickX < offsetX || clickX > offsetX + renderW || clickY < offsetY || clickY > offsetY + renderH) {
    return;
  }

  const pxX = ((clickX - offsetX) / renderW) * nw;
  const pxY = ((clickY - offsetY) / renderH) * nh;

  const hit = (STATE.currentResult?.roi_list || []).find(r =>
    pxX >= r.x && pxX <= (r.x + r.width) &&
    pxY >= r.y && pxY <= (r.y + r.height)
  );

  if (hit) {
    const tr = document.querySelector(`.roi-table tbody tr[data-roi-id="${hit.region_id}"]`);
    highlightRoi(hit, tr);
  }
});

/* ── Utility ── */
function esc(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/* ══════════════════════════════════════════════════════════════════
   CONTROLS
══════════════════════════════════════════════════════════════════ */

/* ELA Quality slider — debounced re-analysis */
elaQualitySlider.addEventListener("input", () => {
  const q = parseInt(elaQualitySlider.value);
  elaQualityVal.textContent = q;
  STATE.currentQuality = q;
  clearTimeout(STATE.elaDebounceTimer);
  STATE.elaDebounceTimer = setTimeout(() => {
    if (STATE.currentResult) {
      startAnalysis(q);
    }
  }, 800);
});

/* Opacity slider — instant client-side */
opacitySlider.addEventListener("input", () => {
  const pct = parseInt(opacitySlider.value);
  opacityVal.textContent = pct;
  const frac = pct / 100;
  STATE.currentOpacity = frac;
  applyOpacity(frac);
  heatmapFooter.textContent = `Smoothed ELA intensity ${pct}% α-blend`;
});

function applyOpacity(frac) {
  // We stack original behind heatmap; opacity of original = 1 - frac (more overlay = less original through)
  imgHeatmapBlend.style.opacity = (1 - frac).toFixed(2);
  // Also update the heatmap image opacity
  imgHeatmap.style.opacity = "1";
}

/* Heatmap type toggle */
btnElaHeatmap.addEventListener("click", () => setHeatmapType("ela"));
btnGradcam.addEventListener("click", () => {
  if (btnGradcam.getAttribute("aria-disabled") === "true") return;
  setHeatmapType("gradcam");
});

function setHeatmapType(type) {
  if (STATE.currentOverlayType === type) return;
  STATE.currentOverlayType = type;
  btnElaHeatmap.classList.toggle("active", type === "ela");
  btnElaHeatmap.setAttribute("aria-pressed", type === "ela");
  btnGradcam.classList.toggle("active", type === "gradcam");
  btnGradcam.setAttribute("aria-pressed", type === "gradcam");

  if (STATE.currentResult) {
    startAnalysis(STATE.currentQuality);
  }
}

/* View mode toggle */
btnGridView.addEventListener("click", () => setViewMode("grid"));
btnSliderView.addEventListener("click", () => setViewMode("slider"));

function setViewMode(mode) {
  const isGrid = (mode === "grid");
  quadGrid.hidden      = !isGrid;
  sliderContainer.hidden = isGrid;
  btnGridView.classList.toggle("active", isGrid);
  btnGridView.setAttribute("aria-pressed", isGrid);
  btnSliderView.classList.toggle("active", !isGrid);
  btnSliderView.setAttribute("aria-pressed", !isGrid);
  if (!isGrid) initSlider();
}

/* ══════════════════════════════════════════════════════════════════
   COMPARISON SLIDER
══════════════════════════════════════════════════════════════════ */
let sliderDragging = false;

function initSlider() {
  setSliderPosition(50);
}

function setSliderPosition(pct) {
  pct = Math.max(0, Math.min(100, pct));
  sliderFgWrap.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
  sliderDivider.style.left = `${pct}%`;
  sliderDivider.setAttribute("aria-valuenow", Math.round(pct));
}

function sliderFromEvent(e, wrapper) {
  const rect = wrapper.getBoundingClientRect();
  const clientX = e.touches ? e.touches[0].clientX : e.clientX;
  return ((clientX - rect.left) / rect.width) * 100;
}

sliderDivider.addEventListener("mousedown", e => {
  e.preventDefault(); sliderDragging = true;
});
sliderDivider.addEventListener("touchstart", e => {
  sliderDragging = true;
}, { passive: true });

document.addEventListener("mousemove", e => {
  if (!sliderDragging) return;
  const wrapper = document.getElementById("splitSliderWrapper");
  setSliderPosition(sliderFromEvent(e, wrapper));
});
document.addEventListener("touchmove", e => {
  if (!sliderDragging) return;
  const wrapper = document.getElementById("splitSliderWrapper");
  setSliderPosition(sliderFromEvent(e, wrapper));
}, { passive: true });
["mouseup", "touchend"].forEach(ev =>
  document.addEventListener(ev, () => { sliderDragging = false; })
);

// Keyboard for slider divider
sliderDivider.addEventListener("keydown", e => {
  const cur = parseFloat(sliderDivider.getAttribute("aria-valuenow") || "50");
  if (e.key === "ArrowLeft")  { e.preventDefault(); setSliderPosition(cur - 2); }
  if (e.key === "ArrowRight") { e.preventDefault(); setSliderPosition(cur + 2); }
});

// Slider choice buttons
document.querySelectorAll(".slider-choice").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".slider-choice").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    const target = btn.dataset.target;
    const d = STATE.currentResult;
    if (!d) return;
    if (target === "heatmap") {
      sliderBgImg.src = d.heatmap_overlay;
      sliderRightLabel.textContent = "HEATMAP";
    } else if (target === "ela") {
      sliderBgImg.src = d.ela_image;
      sliderRightLabel.textContent = "ELA MAP";
    } else {
      sliderBgImg.src = d.boxes_overlay;
      sliderRightLabel.textContent = "REGIONS";
    }
    setSliderPosition(50);
  });
});

/* ══════════════════════════════════════════════════════════════════
   AI VS NON-AI RENDERER & PATCH INTERACTIONS
══════════════════════════════════════════════════════════════════ */
function _badgeClassForVerdict(verdict) {
  if (/not ai-generated|unedited/i.test(verdict)) return "safe";
  if (/partially|ai-edited|non-ai edited/i.test(verdict)) return "warn";
  if (/fully ai-generated/i.test(verdict)) return "danger";
  return "muted";
}

function _setSignalBar(barEl, valEl, val) {
  const num = Number(val ?? 0);
  barEl.style.width = `${Math.round(Math.min(1, Math.max(0, num)) * 100)}%`;
  barEl.style.background = num >= 0.62 ? "var(--red)" : (num >= 0.42 ? "var(--orange)" : "var(--cyan)");
  valEl.textContent = num.toFixed(2);
}

function renderAiAnalysis(ai, origB64) {
  if (!ai) return;

  const origin = ai.origin || {};
  const editT  = ai.edit_type || {};
  const sigs   = ai.signals || {};
  const mfind  = ai.metadata_findings || {};
  const imgs   = ai.images || {};
  const fstats = ai.frequency_stats || {};
  const cm     = ai.copy_move || {};

  // Mode tag
  const isTrained = origin.mode === "trained";
  aiModeTag.textContent = origin.mode_label || "Heuristic estimate, no trained AI detector loaded";
  aiModeTag.classList.toggle("trained", isTrained);

  // Origin verdict & confidence
  const oV = origin.verdict || "Inconclusive";
  const oC = Number(origin.confidence ?? 0);
  aiOriginBadge.textContent = oV;
  aiOriginBadge.className = `ai-verdict-badge ${_badgeClassForVerdict(oV)}`;
  aiOriginMeter.style.width = `${Math.round(oC * 100)}%`;
  aiOriginMeter.style.background = oC >= 0.72 ? "var(--cyan)" : (oC >= 0.45 ? "var(--orange)" : "var(--text-muted)");
  aiOriginConf.textContent = `${oC.toFixed(2)} · ${origin.confidence_label || "Low"}`;

  // Edit-Type verdict & confidence
  const eV = editT.verdict || "Inconclusive";
  const eC = Number(editT.confidence ?? 0);
  aiEditBadge.textContent = eV;
  aiEditBadge.className = `ai-verdict-badge ${_badgeClassForVerdict(eV)}`;
  aiEditMeter.style.width = `${Math.round(eC * 100)}%`;
  aiEditMeter.style.background = eC >= 0.72 ? "var(--cyan)" : (eC >= 0.45 ? "var(--orange)" : "var(--text-muted)");
  aiEditConf.textContent = `${eC.toFixed(2)} · ${editT.confidence_label || "Low"}`;

  // Combined cross-layer summary
  aiCombinedSummary.textContent = ai.combined_summary || "—";

  // Signals & formula tooltip
  if (sigs.formula) aiFormulaTip.title = `Formula: ${sigs.formula}`;
  _setSignalBar(sigBarMeta,  sigValMeta,  sigs.metadata_score);
  _setSignalBar(sigBarFreq,  sigValFreq,  sigs.frequency_score);
  _setSignalBar(sigBarRes,   sigValRes,   sigs.residual_score);
  _setSignalBar(sigBarPatch, sigValPatch, sigs.patch_inconsistency_score);
  _setSignalBar(sigBarCls,   sigValCls,   sigs.ai_classifier_score);

  // Expandable evidence lists
  aiOriginEvidenceList.innerHTML = (origin.evidence || [])
    .map(item => `<li>${esc(item)}</li>`).join("") || "<li>No evidence recorded.</li>";
  aiEditEvidenceList.innerHTML = (editT.evidence || [])
    .map(item => `<li>${esc(item)}</li>`).join("") || "<li>No edit evidence recorded.</li>";

  const aiInds = (mfind.ai_indicators || []).length ? mfind.ai_indicators.join(", ") : "None";
  const edInds = (mfind.editor_indicators || []).length ? mfind.editor_indicators.join(", ") : "None";
  const cam = mfind.camera_info || {};
  const camName = [cam.make, cam.model].filter(Boolean).join(" ") || "Not present";
  aiMetaFindingsText.textContent =
    `Stripped: ${mfind.stripped || "unknown"} | Camera: ${camName} | AI Tags: ${aiInds} | Editor Tags: ${edInds}`;

  // 3 AI Analysis Visuals
  imgPowerSpectrum.src = imgs.power_spectrum || "";
  imgResidualMap.src   = imgs.residual_map   || "";
  STATE.patchOverlayOn = false;
  btnTogglePatchOverlay.classList.remove("active");
  btnTogglePatchOverlay.setAttribute("aria-pressed", "false");
  patchOverlayCanvas.hidden = true;
  imgPatchHeatmap.src = imgs.patch_heatmap || "";
  imgPatchHeatmap.style.transform = "none";

  footerSpectrumStats.textContent =
    `Slope=${fstats.spectral_slope ?? "—"} · Radial spikes=${fstats.radial_peaks_count ?? 0} · Off-axis peaks=${fstats.off_axis_peaks ?? 0}`;
  footerResidualStats.textContent =
    `Var=${fstats.residual_variance ?? "—"} · Kurtosis=${fstats.residual_kurtosis ?? "—"} · RGB Corr=${fstats.channel_correlation ?? "—"}`;

  // Flagged local patches
  const patches = ai.flagged_patches || [];
  patchBadgeCount.textContent = `${patches.length} FLAGGED`;
  if (patches.length) {
    flaggedPatchesWrap.hidden = false;
    patchChips.innerHTML = "";
    patches.forEach(p => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "patch-chip";
      btn.dataset.patchId = p.region_id;
      btn.textContent = `Patch #${p.region_id} · (${p.x}, ${p.y}) · ${p.width}×${p.height} · Score ${p.anomaly_score} [${p.strength}]`;
      btn.addEventListener("click", () => focusPatchRegion(p, btn));
      patchChips.appendChild(btn);
    });
  } else {
    flaggedPatchesWrap.hidden = true;
    patchChips.innerHTML = "";
    footerPatchInfo.textContent = "No isolated AI patch divergences flagged.";
  }

  // Copy-Move status line (neutral display, no warning icons)
  if (cm.copy_move_detected) {
    copyMoveBanner.hidden = false;
    copyMoveBanner.className = "copy-move-banner";
    copyMoveBanner.textContent = `Copy-Move Check: ${cm.evidence}`;
  } else if (cm.evidence) {
    copyMoveBanner.hidden = false;
    copyMoveBanner.className = "copy-move-banner clean";
    copyMoveBanner.textContent = `Copy-Move Check: ${cm.evidence}`;
  } else {
    copyMoveBanner.hidden = true;
  }
}

function focusPatchRegion(patch, chipBtn) {
  document.querySelectorAll(".patch-chip").forEach(c => c.classList.remove("active"));
  if (chipBtn) chipBtn.classList.add("active");

  const info = STATE.currentResult?.image_info || {};
  const nw = info.width || imgPatchHeatmap.naturalWidth || 1;
  const nh = info.height || imgPatchHeatmap.naturalHeight || 1;
  const cx = patch.x + patch.width / 2;
  const cy = patch.y + patch.height / 2;
  const ox = Math.round((cx / nw) * 100);
  const oy = Math.round((cy / nh) * 100);

  imgPatchHeatmap.style.transformOrigin = `${ox}% ${oy}%`;
  imgPatchHeatmap.style.transform = "scale(2.1)";
  imgPatchHeatmap.style.transition = "transform 320ms ease, transform-origin 320ms ease";
  imgPatchHeatmap.dataset.zoomed = "true";

  footerPatchInfo.innerHTML =
    `<strong style="color:var(--cyan)">Focused Patch #${patch.region_id}:</strong> (${patch.x}, ${patch.y}) · ${patch.width}×${patch.height} px · Area ${patch.area_pct}% · Score ${patch.anomaly_score} <button type="button" id="btnResetPatchZoom" style="background:none;border:none;color:var(--orange);cursor:pointer;margin-left:6px;text-decoration:underline;">[Reset Zoom]</button>`;
  document.getElementById("btnResetPatchZoom")?.addEventListener("click", resetPatchFocus);

  const patchPanel = document.querySelector('[data-panel="patch"]');
  patchPanel?.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function resetPatchFocus() {
  imgPatchHeatmap.style.transform = "none";
  imgPatchHeatmap.dataset.zoomed = "false";
  document.querySelectorAll(".patch-chip").forEach(c => c.classList.remove("active"));
  footerPatchInfo.textContent = "Click a flagged patch below or on map to focus";
}

imgPatchHeatmap.addEventListener("click", e => {
  if (imgPatchHeatmap.dataset.zoomed === "true") {
    resetPatchFocus();
    return;
  }
  const patches = STATE.currentResult?.ai_analysis?.flagged_patches || [];
  if (!patches.length) return;
  const info = STATE.currentResult?.image_info || {};
  const nw = info.width || imgPatchHeatmap.naturalWidth || 1;
  const nh = info.height || imgPatchHeatmap.naturalHeight || 1;
  const rect = imgPatchHeatmap.getBoundingClientRect();
  const pxX = ((e.clientX - rect.left) / Math.max(1, rect.width)) * nw;
  const pxY = ((e.clientY - rect.top) / Math.max(1, rect.height)) * nh;
  const hit = patches.find(p => pxX >= p.x && pxX <= p.x + p.width && pxY >= p.y && pxY <= p.y + p.height);
  if (hit) {
    const chip = document.querySelector(`.patch-chip[data-patch-id="${hit.region_id}"]`);
    focusPatchRegion(hit, chip);
  }
});

// Toggle overlay of flagged patches directly on Original image
btnTogglePatchOverlay.addEventListener("click", () => {
  const d = STATE.currentResult;
  if (!d || !d.ai_analysis) return;
  STATE.patchOverlayOn = !STATE.patchOverlayOn;
  btnTogglePatchOverlay.classList.toggle("active", STATE.patchOverlayOn);
  btnTogglePatchOverlay.setAttribute("aria-pressed", String(STATE.patchOverlayOn));

  if (STATE.patchOverlayOn) {
    imgPatchHeatmap.src = d.original_image || "";
    imgPatchHeatmap.onload = () => _drawPatchOverlayBoxes(d);
    if (imgPatchHeatmap.complete) _drawPatchOverlayBoxes(d);
  } else {
    patchOverlayCanvas.hidden = true;
    imgPatchHeatmap.onload = null;
    imgPatchHeatmap.src = d.ai_analysis.images?.patch_heatmap || "";
  }
});

function _drawPatchOverlayBoxes(d) {
  if (!STATE.patchOverlayOn) return;
  const patches = d.ai_analysis?.flagged_patches || [];
  const w = d.image_info?.width || imgPatchHeatmap.naturalWidth || 600;
  const h = d.image_info?.height || imgPatchHeatmap.naturalHeight || 400;
  patchOverlayCanvas.width = w;
  patchOverlayCanvas.height = h;
  const ctx = patchOverlayCanvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);

  patches.forEach(p => {
    ctx.fillStyle = "rgba(0, 229, 160, 0.18)";
    ctx.fillRect(p.x, p.y, p.width, p.height);
    ctx.strokeStyle = "#00e5a0";
    ctx.lineWidth = Math.max(2, Math.round(Math.min(w, h) / 220));
    ctx.strokeRect(p.x, p.y, p.width, p.height);

    ctx.fillStyle = "rgba(8, 13, 26, 0.85)";
    ctx.fillRect(p.x, Math.max(0, p.y - 22), 78, 22);
    ctx.fillStyle = "#00e5a0";
    ctx.font = "bold 14px 'JetBrains Mono', monospace";
    ctx.fillText(`P#${p.region_id}`, p.x + 6, Math.max(15, p.y - 6));
  });
  patchOverlayCanvas.hidden = false;
}

/* ══════════════════════════════════════════════════════════════════
   RECENT SCANS
══════════════════════════════════════════════════════════════════ */
function _shortOrigin(o) {
  if (/fully ai/i.test(o)) return "AI";
  if (/partially/i.test(o)) return "Part-AI";
  if (/not ai/i.test(o)) return "Real";
  return "Inconc";
}
function _shortEdit(e) {
  if (/not applicable/i.test(e)) return "Synth";
  if (/ai-edited/i.test(e)) return "AI-Edit";
  if (/non-ai/i.test(e)) return "Edit";
  if (/unedited/i.test(e)) return "Clean";
  return "Inconc";
}

function addToRecentScans(result) {
  const thumb = result.original_image || "";
  const score = result.suspicion_score || 0;
  const label = result.verdict || result.heuristic_label || "";
  const origin = result.ai_analysis?.origin?.verdict || "Inconclusive";
  const editType = result.ai_analysis?.edit_type?.verdict || "Inconclusive";
  STATE.recentScans.unshift({ thumb, result, label, score, origin, editType });
  if (STATE.recentScans.length > 10) STATE.recentScans.pop();
  renderRecentScans();
}

function renderRecentScans() {
  if (!STATE.recentScans.length) {
    recentBar.hidden = true;
    return;
  }
  recentBar.hidden = false;
  recentThumbs.innerHTML = "";
  STATE.recentScans.forEach((scan, i) => {
    const wrap = document.createElement("div");
    wrap.className = "recent-thumb";
    wrap.setAttribute("role", "listitem");
    wrap.setAttribute("tabindex", "0");
    wrap.setAttribute("aria-label", `Scan ${i + 1}: ${scan.label} ${scan.score.toFixed(2)}, ${scan.origin}, ${scan.editType}`);

    const img = document.createElement("img");
    img.src = scan.thumb;
    img.alt = `Scan ${i + 1}`;

    const badge = document.createElement("div");
    badge.className = "recent-thumb-badge";
    badge.textContent = `${scan.score.toFixed(2)} · ${_shortOrigin(scan.origin)} · ${_shortEdit(scan.editType)}`;

    wrap.appendChild(img);
    wrap.appendChild(badge);
    wrap.addEventListener("click", () => reopenScan(scan));
    wrap.addEventListener("keydown", e => {
      if (e.key === "Enter") reopenScan(scan);
    });
    recentThumbs.appendChild(wrap);
  });
}

function reopenScan(scan) {
  STATE.currentResult = scan.result;
  displayResults(scan.result);
  showScreen("results");
}

btnClearRecent.addEventListener("click", () => {
  STATE.recentScans = [];
  recentBar.hidden = true;
});

/* ══════════════════════════════════════════════════════════════════
   "NEW SCAN" BUTTONS
══════════════════════════════════════════════════════════════════ */
[btnNewScan, btnNewScanBottom].forEach(btn => {
  btn.addEventListener("click", () => {
    resetUpload();
    showScreen("upload");
  });
});

/* Error banner close */
btnCloseUploadError.addEventListener("click", clearUploadError);
btnCloseResultsError.addEventListener("click", () => { resultsError.hidden = true; });

/* ══════════════════════════════════════════════════════════════════
   PDF REPORT
══════════════════════════════════════════════════════════════════ */
async function downloadPdf() {
  const d = STATE.currentResult;
  if (!d) { alert("No analysis result to report."); return; }

  const btn = document.activeElement;
  if (btn) btn.textContent = "Generating…";

  try {
    const res = await fetch("/api/report", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(d)
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.error || `HTTP ${res.status}`);
    }
    const blob = await res.blob();
    const url  = URL.createObjectURL(blob);
    const a    = document.createElement("a");
    a.href = url;
    a.download = "forensiscan_report.pdf";
    document.body.appendChild(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(url); a.remove(); }, 1000);
  } catch (err) {
    resultsErrorMsg.textContent = `PDF generation failed: ${err.message}`;
    resultsError.hidden = false;
  } finally {
    if (btn) {
      btn.textContent = btn.id.includes("Bottom")
        ? "📄 Download Detailed PDF Forensic Report"
        : "📄 Download PDF Report";
    }
  }
}

btnPdfReport.addEventListener("click", downloadPdf);
btnPdfReportBottom.addEventListener("click", downloadPdf);

/* ══════════════════════════════════════════════════════════════════
   METRICS MODAL (Tampering CNN + AI vs Non-AI Detector + Speed)
══════════════════════════════════════════════════════════════════ */
btnMetrics.addEventListener("click", () => openMetrics(STATE.activeMetricsTab));
btnCloseMetrics.addEventListener("click", () => { metricsModal.hidden = true; });
metricsModal.addEventListener("click", e => {
  if (e.target === metricsModal) metricsModal.hidden = true;
});
document.addEventListener("keydown", e => {
  if (e.key === "Escape" && !metricsModal.hidden) metricsModal.hidden = true;
});

tabTamperModel.addEventListener("click", () => openMetrics("tamper"));
tabAiDetector.addEventListener("click", () => openMetrics("ai"));

function _renderSpeedBannerHtml() {
  const cur = STATE.currentResult?.processing_time_ms;
  const count = STATE.sessionTimes.length;
  const avg = count ? STATE.sessionTimes.reduce((a, b) => a + b, 0) / count : null;
  const curStr = cur != null ? `${Math.round(cur)} ms` : "No scan yet";
  const avgStr = avg != null ? `${Math.round(avg)} ms (${count} scan${count > 1 ? "s" : ""})` : "—";
  const pass = cur != null ? (cur < 2000 ? `<span style="color:var(--green)">✓ &lt; 2 s target met</span>` : `<span style="color:var(--red)">✗ Over 2 s target</span>`) : "";
  return `
    <div style="background:var(--bg-card2);border:1px solid var(--border);border-radius:8px;padding:.7rem .9rem;margin-bottom:1rem;font-size:.85rem;">
      <strong>Session Speed vs 2 s Target:</strong>
      Current Scan: <span style="font-family:'JetBrains Mono',monospace;color:var(--cyan)">${curStr}</span> ${pass}
      &nbsp;|&nbsp; Session Avg: <span style="font-family:'JetBrains Mono',monospace;color:var(--cyan)">${avgStr}</span>
    </div>
  `;
}

async function openMetrics(tabName = "tamper") {
  STATE.activeMetricsTab = tabName;
  tabTamperModel.classList.toggle("active", tabName === "tamper");
  tabTamperModel.setAttribute("aria-selected", String(tabName === "tamper"));
  tabAiDetector.classList.toggle("active", tabName === "ai");
  tabAiDetector.setAttribute("aria-selected", String(tabName === "ai"));

  metricsModal.hidden = false;
  metricsBody.innerHTML = `<p class="no-data-msg">Loading…</p>`;

  const speedBanner = _renderSpeedBannerHtml();

  if (tabName === "ai") {
    try {
      const res = await fetch("/api/ai-metrics");
      const data = await res.json();
      if (!data.available) {
        metricsBody.innerHTML = speedBanner + `
          <p class="no-data-msg" style="color:var(--orange);font-style:normal">
            AI detector not trained or evaluated yet. Currently running honest heuristic signal analysis (metadata, 2D FFT spectrum, noise residual, and patch consistency).
          </p>
          <p style="font-size:.84rem;color:var(--text-secondary);margin-top:.75rem">
            To enable trained inference, place your dataset in <code>data/ai_dataset/real/</code> &amp; <code>data/ai_dataset/ai/</code> and run <code>python train_ai_detector.py</code>.
          </p>`;
        return;
      }
      const m = data.metrics || {};
      const cm = m.confusion_matrix || null;
      metricsBody.innerHTML = speedBanner + `
        <div class="metrics-grid">
          <div class="metric-box"><span class="metric-val">${pct(m.accuracy)}</span><span class="metric-label">Accuracy</span></div>
          <div class="metric-box"><span class="metric-val">${pct(m.precision)}</span><span class="metric-label">Precision</span></div>
          <div class="metric-box"><span class="metric-val">${pct(m.recall)}</span><span class="metric-label">Recall</span></div>
          <div class="metric-box"><span class="metric-val">${fmt(m.f1)}</span><span class="metric-label">F1 Score</span></div>
          <div class="metric-box"><span class="metric-val">${fmt(m.roc_auc)}</span><span class="metric-label">ROC-AUC</span></div>
        </div>
        ${cm ? `
          <h4 style="margin:1rem 0 .4rem;color:var(--text-secondary);font-size:.85rem">Confusion Matrix</h4>
          <table class="confusion-table">
            <thead><tr><th></th><th>Pred: Real</th><th>Pred: AI</th></tr></thead>
            <tbody>
              <tr><td><strong>Act: Real</strong></td><td>${cm.tn ?? "—"}</td><td>${cm.fp ?? "—"}</td></tr>
              <tr><td><strong>Act: AI</strong></td><td>${cm.fn ?? "—"}</td><td>${cm.tp ?? "—"}</td></tr>
            </tbody>
          </table>
        ` : ""}
        ${m.test_set ? `<p style="font-size:.84rem;color:var(--text-muted);margin-top:.75rem">
          Test set: ${m.test_set.total || "—"} images (${m.test_set.real ?? "—"} real, ${m.test_set.ai ?? "—"} AI)
        </p>` : ""}
      `;
    } catch (err) {
      metricsBody.innerHTML = speedBanner + `<p class="no-data-msg" style="color:var(--red)">Error loading AI metrics: ${esc(err.message)}</p>`;
    }
    return;
  }

  try {
    const res = await fetch("/api/metrics");
    const data = await res.json();

    if (data.status === "unavailable") {
      metricsBody.innerHTML = speedBanner + `
        <p class="no-data-msg" style="color:var(--orange)">
          CNN not trained or evaluated yet. No benchmark metrics available.
        </p>`;
      return;
    }

    if (data.status === "partial") {
      const m = data.metadata || {};
      metricsBody.innerHTML = speedBanner + `
        <p class="no-data-msg" style="margin-bottom:1rem;color:var(--orange)">
          Full evaluation metrics not yet available. Showing training metadata only.
        </p>
        <div class="metrics-grid">
          <div class="metric-box"><span class="metric-val">${(m.val_accuracy * 100).toFixed(1)}%</span><span class="metric-label">Val Accuracy</span></div>
          <div class="metric-box"><span class="metric-val">${(m.val_auc || 0).toFixed(3)}</span><span class="metric-label">Val AUC</span></div>
          <div class="metric-box"><span class="metric-val">${m.total_samples || "—"}</span><span class="metric-label">Train Samples</span></div>
          <div class="metric-box"><span class="metric-val">${m.architecture || "—"}</span><span class="metric-label">Architecture</span></div>
        </div>
        <p style="font-size:.84rem;color:var(--text-muted);margin-top:.5rem">
          Trained: ${m.trained_timestamp || "—"} ·
          Train/Val: ${m.train_samples || "—"} / ${m.val_samples || "—"}
        </p>`;
      return;
    }

    // Full metrics
    const m = data.metrics || {};
    const cm = m.confusion_matrix || null;
    metricsBody.innerHTML = speedBanner + `
      <div class="metrics-grid">
        <div class="metric-box"><span class="metric-val">${pct(m.accuracy)}</span><span class="metric-label">Accuracy</span></div>
        <div class="metric-box"><span class="metric-val">${pct(m.precision)}</span><span class="metric-label">Precision</span></div>
        <div class="metric-box"><span class="metric-val">${pct(m.recall)}</span><span class="metric-label">Recall</span></div>
        <div class="metric-box"><span class="metric-val">${fmt(m.f1)}</span><span class="metric-label">F1 Score</span></div>
        <div class="metric-box"><span class="metric-val">${fmt(m.roc_auc)}</span><span class="metric-label">ROC-AUC</span></div>
      </div>
      ${cm ? `
        <h4 style="margin:1rem 0 .4rem;color:var(--text-secondary);font-size:.85rem">Confusion Matrix</h4>
        <table class="confusion-table">
          <thead><tr><th></th><th>Pred: Authentic</th><th>Pred: Tampered</th></tr></thead>
          <tbody>
            <tr><td><strong>Act: Authentic</strong></td><td>${cm.tn ?? "—"}</td><td>${cm.fp ?? "—"}</td></tr>
            <tr><td><strong>Act: Tampered</strong></td><td>${cm.fn ?? "—"}</td><td>${cm.tp ?? "—"}</td></tr>
          </tbody>
        </table>
      ` : ""}
      ${m.test_set ? `<p style="font-size:.84rem;color:var(--text-muted);margin-top:.75rem">
        Test set: ${m.test_set.total || "—"} images
        (${m.test_set.authentic || "—"} authentic, ${m.test_set.tampered || "—"} tampered)
      </p>` : ""}
    `;
  } catch (err) {
    metricsBody.innerHTML = speedBanner + `<p class="no-data-msg" style="color:var(--red)">Error loading metrics: ${esc(err.message)}</p>`;
  }
}

function pct(v) { return v != null ? `${(v * 100).toFixed(1)}%` : "—"; }
function fmt(v) { return v != null ? parseFloat(v).toFixed(3) : "—"; }

/* ══════════════════════════════════════════════════════════════════
   INIT
══════════════════════════════════════════════════════════════════ */
(async function init() {
  showScreen("upload");
  await checkHealth();
})();
