import "./style.css";
import * as ort from "onnxruntime-web/webgpu";
import { BrowserEyeDetector } from "./eyeDetector.js";
import { EyePreprocessor, IMAGE_SIZE, PLANE_SIZE } from "./preprocess.js";
import { DiseaseScreeningController } from "./diseaseScreening.js";
import { GazeCursorController } from "./gazeControl.js";

const TASKS = ["gender", "glasses", "eye_state", "reflection", "lighting", "sensor"];
const LABEL_NAMES = {
  gender: { "0": "male", "1": "female" },
  glasses: { "0": "no", "1": "yes" },
  eye_state: { "0": "closed", "1": "open" },
  reflection: { "0": "none", "1": "low", "2": "high" },
  lighting: { "0": "bad", "1": "good" },
  sensor: { "1": "RealSense", "2": "IDS", "3": "Aptina" },
};

const APP_TITLE = import.meta.env.VITE_APP_TITLE || "MRL Eye Multi-Task";
const PREFERRED_EP = (import.meta.env.VITE_EXECUTION_PROVIDER || "auto").toLowerCase();
const DEFAULT_MODEL_URL = import.meta.env.VITE_MODEL_URL || "./models/eye_model.onnx";
const MODELS_MANIFEST_URL = import.meta.env.VITE_MODELS_MANIFEST_URL || "./models/models.json";
const BENCHMARK_URL = "./models/benchmark.json";
const LABEL_MAPS_URL = import.meta.env.VITE_LABEL_MAPS_URL || "./models/label_maps.json";

const els = {
  appTitle: document.getElementById("app-title"),
  statusText: document.getElementById("status-text"),
  dot: document.getElementById("status-dot"),
  epBadge: document.getElementById("ep-badge"),
  specBadge: document.getElementById("spec-badge"),
  banner: document.getElementById("model-banner"),
  bannerText: document.getElementById("banner-text"),
  bannerClose: document.getElementById("banner-close"),
  fpsVal: document.getElementById("fps-val"),
  inferVal: document.getElementById("infer-val"),
  detectVal: document.getElementById("detect-val"),
  resVal: document.getElementById("res-val"),
  stage: document.getElementById("stage"),
  stagePill: document.getElementById("stage-pill"),
  emptyOverlay: document.getElementById("empty-overlay"),
  overlaySpinner: document.getElementById("overlay-spinner"),
  overlayTitle: document.getElementById("overlay-title"),
  overlaySub: document.getElementById("overlay-sub"),
  progressTrack: document.getElementById("progress-track"),
  progressFill: document.getElementById("progress-fill"),
  btnCam: document.getElementById("btn-cam"),
  btnFacing: document.getElementById("btn-facing"),
  btnMirror: document.getElementById("btn-mirror"),
  btnReset: document.getElementById("btn-reset"),
  uploadLabel: document.getElementById("upload-label"),
  fileInput: document.getElementById("file-input"),
  onnxLabel: document.getElementById("onnx-label"),
  onnxInput: document.getElementById("onnx-input"),
  modelSelect: document.getElementById("model-select"),
  modelDesc: document.getElementById("model-desc"),
  runtimeEp: document.getElementById("runtime-ep"),
  specInput: document.getElementById("spec-input"),
  specOutputs: document.getElementById("spec-outputs"),
  trackingChip: document.getElementById("tracking-chip"),
  modeChip: document.getElementById("mode-chip"),
  video: document.getElementById("webcam"),
  cropLeft: document.getElementById("crop-left"),
  cropRight: document.getElementById("crop-right"),
  cropLeftTag: document.getElementById("crop-left-tag"),
  cropRightTag: document.getElementById("crop-right-tag"),
  boxLeftDim: document.getElementById("box-left-dim"),
  boxRightDim: document.getElementById("box-right-dim"),
  stateLeft: document.getElementById("state-left"),
  stateRight: document.getElementById("state-right"),
  barLeft: document.getElementById("bar-left"),
  barRight: document.getElementById("bar-right"),
  attrs: {
    glasses: document.getElementById("attr-glasses"),
    reflection: document.getElementById("attr-reflection"),
    lighting: document.getElementById("attr-lighting"),
    gender: document.getElementById("attr-gender"),
    sensor: document.getElementById("attr-sensor"),
  },
  navTabs: Array.from(document.querySelectorAll(".nav-tab")),
  viewPanels: {
    live: document.getElementById("tab-live"),
    gaze: document.getElementById("tab-gaze"),
    disease: document.getElementById("tab-disease"),
    benchmarks: document.getElementById("tab-benchmarks"),
    specs: document.getElementById("tab-specs"),
  },
  benchMeta: document.getElementById("bench-meta"),
  benchTbody: document.getElementById("bench-tbody"),
  benchSubjTitle: document.getElementById("bench-subj-title"),
  benchSubjTbody: document.getElementById("bench-subj-tbody"),
  benchLatTbody: document.getElementById("bench-lat-tbody"),
};

if (els.appTitle) {
  els.appTitle.textContent = APP_TITLE;
  document.title = `${APP_TITLE} — WebGPU`;
}

const stageCtx = els.stage.getContext("2d");
const workCanvas = document.createElement("canvas");
const workCtx = workCanvas.getContext("2d", { willReadFrequently: true });

const detector = new BrowserEyeDetector();
const preprocessor = new EyePreprocessor(2);
const diseaseCtrl = new DiseaseScreeningController({
  onBeforeStartCamera: () => {
    if (streaming) stopWebcam(true);
    if (gazeCtrl.streaming) gazeCtrl.stopCamera(true);
  },
});
const gazeCtrl = new GazeCursorController({
  detector,
  preprocessor,
  ort,
  getEyeSession: () => ({
    session,
    labelMaps,
    activeModelId,
    activeEP,
    sessionBusy,
  }),
  onBeforeStartCamera: () => {
    if (streaming) stopWebcam(true);
    if (diseaseCtrl.streaming) diseaseCtrl.stopCamera(true);
  },
});

let session = null;
let appReady = false;
let sessionBusy = false;
let activeEP = "none";
let activeModelId = null;
let labelMaps = null;
let invMaps = null;
let modelRegistry = [];
let benchmarkData = null;
let streaming = false;
let facingMode = "user";
let mirror = true;
let rafId = null;
let liveVfcId = null;
let liveLastVideoTime = -1;
let lastFrameT = 0;
let fpsEma = 0;
let inferEma = 0;
let detectEma = 0;
let smoothedProbs = {};

function switchTab(tabName) {
  for (const btn of els.navTabs) {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  }
  for (const [key, panel] of Object.entries(els.viewPanels)) {
    panel?.classList.toggle("active", key === tabName);
  }
  if (tabName !== "disease" && diseaseCtrl.streaming) {
    diseaseCtrl.stopCamera(true);
  }
  if (tabName !== "gaze" && gazeCtrl.streaming) {
    gazeCtrl.stopCamera(true);
  }
  if (tabName === "live") {
    requestAnimationFrame(() => fitCanvasToWrap(els.stage));
  }
  if (tabName === "gaze") {
    gazeCtrl.ensureInitialized();
    requestAnimationFrame(() => gazeCtrl.fitPreview());
  }
  if (tabName === "disease") {
    diseaseCtrl.ensureInitialized();
    requestAnimationFrame(() => diseaseCtrl.fitPreview());
  }
}

for (const btn of els.navTabs) {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
}

function resolveAssetUrl(relPath) {
  if (/^https?:\/\//i.test(relPath)) return relPath;
  const base = new URL(import.meta.env.BASE_URL || "./", window.location.href);
  return new URL(relPath.replace(/^\//, ""), base).href;
}

function showBanner(html, isHtml = false) {
  if (isHtml) els.bannerText.innerHTML = html;
  else els.bannerText.textContent = html;
  els.banner.classList.remove("hidden");
}

function hideBanner() {
  els.banner.classList.add("hidden");
}

function setControlsEnabled(enabled) {
  els.btnCam.disabled = !enabled;
  els.btnFacing.disabled = !enabled;
  els.fileInput.disabled = !enabled;
  els.uploadLabel.classList.toggle("is-disabled", !enabled);
  els.modelSelect.disabled = !enabled || els.modelSelect.options.length === 0;
  els.onnxInput.disabled = !enabled;
  els.onnxLabel.classList.toggle("is-disabled", !enabled);
}

function setUIState(state, detail = {}) {
  els.dot.classList.remove("loading", "ready", "error");
  els.epBadge.classList.remove("ready", "warn");
  els.trackingChip.classList.remove("active", "searching");
  els.stagePill.classList.add("hidden");
  els.stagePill.classList.remove("warn");

  if (state === "initializing") {
    els.dot.classList.add("loading");
    els.statusText.textContent = detail.status || "Initializing runtime…";
    els.epBadge.textContent = detail.badge || "Loading…";
    els.overlaySpinner.classList.remove("hidden");
    els.progressTrack.classList.remove("hidden");
    els.progressFill.style.width = `${detail.progress ?? 20}%`;
    els.overlayTitle.textContent = detail.title || "Loading WebGPU & Eye Detector…";
    els.overlaySub.textContent = detail.sub || "Preparing ONNX Runtime Web and MediaPipe FaceLandmarker";
    els.emptyOverlay.classList.remove("hidden");
    els.trackingChip.textContent = "Loading";
    setControlsEnabled(false);
    els.btnCam.textContent = "Loading…";
    return;
  }

  if (state === "switching_model") {
    els.dot.classList.add("loading");
    els.statusText.textContent = "Switching ONNX model…";
    els.epBadge.textContent = "Loading model…";
    els.trackingChip.textContent = "Switching";
    setControlsEnabled(false);
    if (!streaming) {
      els.overlaySpinner.classList.remove("hidden");
      els.progressTrack.classList.remove("hidden");
      els.progressFill.style.width = "65%";
      els.overlayTitle.textContent = "Loading selected ONNX model…";
      els.overlaySub.textContent = detail.sub || "Compiling inference graph";
      els.emptyOverlay.classList.remove("hidden");
    } else {
      els.stagePill.textContent = "Switching ONNX model…";
      els.stagePill.classList.remove("hidden");
    }
    return;
  }

  if (state === "starting_camera") {
    els.dot.classList.add("loading");
    els.statusText.textContent = "Requesting camera permission…";
    els.trackingChip.textContent = "Starting";
    els.btnCam.disabled = true;
    els.btnCam.textContent = "Starting Camera…";
    els.overlaySpinner.classList.remove("hidden");
    els.progressTrack.classList.add("hidden");
    els.overlayTitle.textContent = "Opening camera…";
    els.overlaySub.textContent = "Allow webcam permission in your browser prompt if asked";
    els.emptyOverlay.classList.remove("hidden");
    return;
  }

  if (state === "ready_idle") {
    els.dot.classList.add("ready");
    els.epBadge.classList.add(activeEP === "WebGPU" ? "ready" : "warn");
    els.epBadge.textContent = activeEP;
    els.runtimeEp.textContent = activeEP === "WebGPU" ? "WebGPU (GPU)" : "WASM (CPU)";
    els.statusText.textContent = "Ready · Client-side inference";
    els.overlaySpinner.classList.add("hidden");
    els.progressTrack.classList.add("hidden");
    els.overlayTitle.textContent = "Ready for Inference";
    els.overlaySub.textContent = "Start the webcam for live two-eye tracking, or upload an image.";
    els.emptyOverlay.classList.remove("hidden");
    els.trackingChip.textContent = "Idle";
    els.modeChip.textContent = "Grayscale [0,1]";
    setControlsEnabled(true);
    els.btnCam.classList.remove("danger");
    els.btnCam.classList.add("primary");
    els.btnCam.textContent = "Start Webcam";
    return;
  }

  if (state === "running_detected" || state === "running_no_face") {
    els.dot.classList.add("ready");
    els.epBadge.classList.add(activeEP === "WebGPU" ? "ready" : "warn");
    els.epBadge.textContent = activeEP;
    els.emptyOverlay.classList.add("hidden");
    setControlsEnabled(true);
    els.btnCam.classList.remove("primary");
    els.btnCam.classList.add("danger");
    els.btnCam.textContent = "Stop Webcam";
    els.modeChip.textContent = "Batched [2,3,96,96]";

    if (state === "running_detected") {
      els.statusText.textContent = "Live two-eye inference active";
      els.trackingChip.classList.add("active");
      els.trackingChip.textContent = "2 Eyes Locked";
    } else {
      els.statusText.textContent = "Camera active · Scanning for eyes";
      els.trackingChip.classList.add("searching");
      els.trackingChip.textContent = "Scanning…";
      els.stagePill.textContent = "No face/eyes detected — face camera evenly";
      els.stagePill.classList.add("warn");
      els.stagePill.classList.remove("hidden");
    }
    return;
  }

  if (state === "image_mode") {
    els.dot.classList.add("ready");
    els.epBadge.classList.add(activeEP === "WebGPU" ? "ready" : "warn");
    els.epBadge.textContent = activeEP;
    els.emptyOverlay.classList.add("hidden");
    setControlsEnabled(true);
    els.btnCam.classList.remove("danger");
    els.btnCam.classList.add("primary");
    els.btnCam.textContent = "Start Webcam";
    els.trackingChip.classList.add("active");
    els.trackingChip.textContent = detail.direct ? "1 Crop" : "2 Eyes";
    els.modeChip.textContent = detail.direct ? "Direct [1,3,96,96]" : "Cropped [2,3,96,96]";
    els.statusText.textContent = detail.direct ? "Static image · Direct eye crop" : "Static image · Two eyes detected";
    els.stagePill.textContent = detail.direct
      ? "No face landmarks — inferred directly as 96×96 eye crop"
      : "Image analyzed — 2 eyes detected";
    els.stagePill.classList.remove("hidden");
    return;
  }

  if (state === "error") {
    els.dot.classList.add("error");
    els.epBadge.classList.add("warn");
    els.epBadge.textContent = detail.badge || "Setup needed";
    els.statusText.textContent = detail.status || "Initialization error";
    els.overlaySpinner.classList.add("hidden");
    els.progressTrack.classList.add("hidden");
    els.overlayTitle.textContent = detail.title || "Runtime Setup Needed";
    els.overlaySub.textContent = detail.sub || "Check the notice banner above for details.";
    els.emptyOverlay.classList.remove("hidden");
    els.trackingChip.textContent = "Error";
    setControlsEnabled(Boolean(session));
    els.btnCam.textContent = "Start Webcam";
  }
}

function buildInverseMaps(maps) {
  const out = {};
  for (const task of TASKS) {
    out[task] = {};
    for (const [raw, idx] of Object.entries(maps[task] || {})) {
      out[task][idx] = raw;
    }
  }
  return out;
}

function softmax(arr, offset, len) {
  let max = -Infinity;
  for (let i = 0; i < len; i++) {
    if (arr[offset + i] > max) max = arr[offset + i];
  }
  const probs = new Float32Array(len);
  let sum = 0;
  for (let i = 0; i < len; i++) {
    const e = Math.exp(arr[offset + i] - max);
    probs[i] = e;
    sum += e;
  }
  for (let i = 0; i < len; i++) probs[i] /= sum || 1;
  return probs;
}

function argmaxInfo(task, probs) {
  let bestIdx = 0;
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > probs[bestIdx]) bestIdx = i;
  }
  const raw = invMaps?.[task]?.[bestIdx] ?? String(bestIdx);
  const name = LABEL_NAMES[task]?.[raw] ?? raw;
  return { idx: bestIdx, raw, name, conf: probs[bestIdx] * 100 };
}

function smoothTaskProbs(side, task, rawProbs) {
  if (!smoothedProbs[side]) smoothedProbs[side] = {};
  const prev = smoothedProbs[side][task];
  if (!prev) {
    smoothedProbs[side][task] = new Float32Array(rawProbs);
    return smoothedProbs[side][task];
  }
  const alpha = task === "eye_state" ? 0.55 : 0.35;
  for (let i = 0; i < rawProbs.length; i++) {
    prev[i] = alpha * rawProbs[i] + (1 - alpha) * prev[i];
  }
  return prev;
}

function drawEyeBox(ctx, rect, label, isOpen) {
  const cw = ctx.canvas.width;
  const ch = ctx.canvas.height;
  const scale = Math.max(0.85, Math.min(4.0, Math.max(cw, ch) / 720));

  const x1 = Math.max(1, Math.min(cw - 2, rect.x1));
  const y1 = Math.max(1, Math.min(ch - 2, rect.y1));
  const x2 = Math.max(x1 + 2, Math.min(cw - 1, rect.x2));
  const y2 = Math.max(y1 + 2, Math.min(ch - 1, rect.y2));

  const color = isOpen ? "#22e58b" : "#ff9436";
  const boxW = x2 - x1;
  const boxH = y2 - y1;

  ctx.save();
  ctx.fillStyle = isOpen ? "rgba(34, 229, 139, 0.06)" : "rgba(255, 148, 54, 0.08)";
  ctx.fillRect(x1, y1, boxW, boxH);

  ctx.strokeStyle = isOpen ? "rgba(34, 229, 139, 0.55)" : "rgba(255, 148, 54, 0.65)";
  ctx.lineWidth = Math.max(1.25, 1.5 * scale);
  ctx.strokeRect(x1, y1, boxW, boxH);

  const tick = Math.max(8 * scale, Math.min(20 * scale, Math.min(boxW, boxH) * 0.28));
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(2, 2.75 * scale);
  const corners = [
    [x1, y1, 1, 1],
    [x2, y1, -1, 1],
    [x1, y2, 1, -1],
    [x2, y2, -1, -1],
  ];
  for (const [px, py, dx, dy] of corners) {
    ctx.beginPath();
    ctx.moveTo(px + dx * tick, py);
    ctx.lineTo(px, py);
    ctx.lineTo(px, py + dy * tick);
    ctx.stroke();
  }

  const fontPx = Math.round(13 * scale);
  const padX = Math.round(7 * scale);
  const pillH = Math.round(22 * scale);
  ctx.font = `600 ${fontPx}px Inter, system-ui, sans-serif`;
  const textW = ctx.measureText(label).width;
  const pillW = Math.min(cw - 4, textW + padX * 2);

  const lx = Math.max(2, Math.min(cw - pillW - 2, x1));
  const ly = y1 - pillH - 4 >= 2 ? y1 - pillH - 4 : Math.min(ch - pillH - 2, y1 + 4);

  ctx.fillStyle = "rgba(0, 0, 0, 0.88)";
  ctx.fillRect(lx, ly, pillW, pillH);
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(1, 1.2 * scale);
  ctx.strokeRect(lx, ly, pillW, pillH);

  ctx.fillStyle = color;
  ctx.textBaseline = "middle";
  ctx.fillText(label, lx + padX, ly + pillH * 0.5 + 0.5);
  ctx.restore();
}

function updateEyeUI(side, info, rect = null, placeholder = "--") {
  const isLeft = side === "left";
  const stateEl = isLeft ? els.stateLeft : els.stateRight;
  const barEl = isLeft ? els.barLeft : els.barRight;
  const cropEl = isLeft ? els.cropLeft : els.cropRight;
  const tagEl = isLeft ? els.cropLeftTag : els.cropRightTag;
  const dimEl = isLeft ? els.boxLeftDim : els.boxRightDim;

  if (!info) {
    stateEl.textContent = placeholder;
    stateEl.style.color = "";
    barEl.style.width = "0%";
    cropEl.style.borderColor = "#171b24";
    tagEl.textContent = isLeft ? "L" : "R";
    dimEl.textContent = "";
    return;
  }

  const isOpen = info.raw === "1";
  const color = isOpen ? "#22e58b" : "#ff9436";
  stateEl.textContent = `${info.name.toUpperCase()} ${info.conf.toFixed(0)}%`;
  stateEl.style.color = color;
  barEl.style.width = `${info.conf.toFixed(0)}%`;
  barEl.style.backgroundColor = color;
  cropEl.style.borderColor = color;
  tagEl.textContent = isLeft ? "L" : "R";
  dimEl.textContent = rect ? `${rect.x2 - rect.x1}×${rect.y2 - rect.y1}` : "";
}

function clearUnusedCrop(canvas) {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

async function runBatchedInference(source, boxes, previews, smooth = true, mirrorX = false) {
  if (!session || sessionBusy) return null;
  const { data, shape } = preprocessor.pack(source, boxes, previews, mirrorX);
  const inputName = session.inputNames[0];
  const inputTensor = new ort.Tensor("float32", data, shape);

  const t0 = performance.now();
  let outputs = {};
  try {
    outputs = await session.run({ [inputName]: inputTensor });
    const inferMs = performance.now() - t0;
    inferEma = inferEma === 0 ? inferMs : 0.2 * inferMs + 0.8 * inferEma;
    els.inferVal.textContent = inferEma.toFixed(1);

    const decoded = [];
    const batch = boxes.length;
    const outputNames = session.outputNames;

    const rawBuffers = await Promise.all(outputNames.map((name) => outputs[name].getData()));
    const buffers = {};
    for (let i = 0; i < outputNames.length; i++) {
      buffers[outputNames[i]] = rawBuffers[i];
    }

    for (let b = 0; b < batch; b++) {
      const sideKey = batch === 2 ? (b === 0 ? "left" : "right") : "single";
      const sideResult = {};
      for (const task of outputNames) {
        const buf = buffers[task];
        const numClasses = buf.length / batch;
        const rawP = softmax(buf, b * numClasses, numClasses);
        sideResult[task] = smooth ? smoothTaskProbs(sideKey, task, rawP) : rawP;
      }
      decoded.push(sideResult);
    }
    return decoded;
  } finally {
    inputTensor.dispose();
    for (const out of Object.values(outputs)) {
      out?.dispose?.();
    }
  }
}

function renderAttributes(decodedList, placeholder = "--") {
  const outputNames = session?.outputNames || [];
  for (const task of ["glasses", "reflection", "lighting", "gender", "sensor"]) {
    const el = els.attrs[task];
    if (!el) continue;
    if (!outputNames.includes(task) || !decodedList || decodedList.length === 0) {
      el.textContent = placeholder;
      continue;
    }
    const len = decodedList[0][task].length;
    const avg = new Float32Array(len);
    for (const d of decodedList) {
      for (let i = 0; i < len; i++) avg[i] += d[task][i] / decodedList.length;
    }
    const info = argmaxInfo(task, avg);
    el.textContent = `${info.name} (${info.conf.toFixed(0)}%)`;
  }
}

function renderBenchmarkTables() {
  if (!benchmarkData || !els.benchTbody) return;
  const models = benchmarkData.models || [];
  const split = benchmarkData.test_split || {};
  els.benchMeta.textContent = `${split.images?.toLocaleString?.() || "--"} images · ${(split.subjects || []).join(", ")}`;

  els.benchTbody.innerHTML = "";
  for (const m of models) {
    const tr = document.createElement("tr");
    if (m.id === activeModelId) tr.classList.add("active-row");
    const t = m.tasks;
    const b2 = m.latency_cpu_ort["2"];
    const suffix = m.id === "experiment_v1_best" ? "*" : "";
    const regEntry = modelRegistry.find((r) => r.id === m.id);
    const canUse = Boolean(regEntry?.available);
    const isActive = m.id === activeModelId;

    tr.innerHTML = `
      <td><strong>${m.id}</strong>${suffix}</td>
      <td>${m.size_mb.toFixed(2)} MB</td>
      <td>${(t.eye_state.accuracy * 100).toFixed(2)}%</td>
      <td>${t.eye_state.macro_f1.toFixed(4)}</td>
      <td>${(t.eye_state.roc_auc ?? 0).toFixed(4)}</td>
      <td>${t.glasses.macro_f1.toFixed(4)}</td>
      <td>${t.reflection.macro_f1.toFixed(4)}</td>
      <td>${t.lighting.macro_f1.toFixed(4)}</td>
      <td>${b2.mean_ms.toFixed(2)} ms (${b2.throughput_ips.toFixed(0)}/s)</td>
      <td></td>
    `;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `bench-use-btn ${isActive ? "primary" : "secondary"}`;
    btn.textContent = isActive ? "Active" : canUse ? "Use Model" : "Missing";
    btn.disabled = isActive || !canUse;
    btn.addEventListener("click", async () => {
      if (!regEntry?.available) return;
      els.modelSelect.value = m.id;
      await selectRegistryModel(m.id);
      switchTab("live");
    });
    tr.lastElementChild.appendChild(btn);
    els.benchTbody.appendChild(tr);
  }

  const focusModel = models.find((m) => m.id === activeModelId) || models[0];
  if (!focusModel) return;
  els.benchSubjTitle.textContent = focusModel.id;
  els.benchSubjTbody.innerHTML = "";
  for (const [subj, info] of Object.entries(focusModel.per_subject_eye_state || {})) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${subj}</strong></td>
      <td>${info.n.toLocaleString()}</td>
      <td>${(info.accuracy * 100).toFixed(2)}%</td>
      <td>${info.macro_f1.toFixed(4)}</td>
    `;
    els.benchSubjTbody.appendChild(tr);
  }

  els.benchLatTbody.innerHTML = "";
  for (const bs of ["1", "2", "32"]) {
    const l = focusModel.latency_cpu_ort?.[bs];
    if (!l) continue;
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>B = ${bs}</strong></td>
      <td>${l.mean_ms.toFixed(3)} ms</td>
      <td>${l.p95_ms.toFixed(3)} ms</td>
      <td>${l.throughput_ips.toLocaleString()} img/s</td>
    `;
    els.benchLatTbody.appendChild(tr);
  }
}

async function loadBenchmarks() {
  try {
    const res = await fetch(resolveAssetUrl(BENCHMARK_URL));
    if (!res.ok) return;
    benchmarkData = await res.json();
    renderBenchmarkTables();
  } catch {
    if (els.benchMeta) els.benchMeta.textContent = "Benchmark file unavailable";
  }
}

async function createSessionFromSource(source, descriptionText, modelId = null) {
  sessionBusy = true;
  hideBanner();

  try {
    if (session) {
      await session.release();
      session = null;
    }

    const opts = { graphOptimizationLevel: "all" };
    const wantWebGPU = PREFERRED_EP === "auto" || PREFERRED_EP === "webgpu";

    if (wantWebGPU && navigator.gpu) {
      try {
        const adapter = await navigator.gpu.requestAdapter();
        if (adapter) {
          session = await ort.InferenceSession.create(source, {
            ...opts,
            executionProviders: ["webgpu"],
          });
          activeEP = "WebGPU";
        }
      } catch (e) {
        console.warn("WebGPU EP unavailable, falling back to WASM:", e);
      }
    }

    if (!session) {
      session = await ort.InferenceSession.create(source, {
        ...opts,
        executionProviders: ["wasm"],
      });
      activeEP = "WASM";
    }

    const warmup = new ort.Tensor("float32", new Float32Array(2 * 3 * PLANE_SIZE), [2, 3, IMAGE_SIZE, IMAGE_SIZE]);
    let wOut = {};
    try {
      wOut = await session.run({ [session.inputNames[0]]: warmup });
    } finally {
      warmup.dispose();
      for (const t of Object.values(wOut)) t?.dispose?.();
    }

    activeModelId = modelId;
    inferEma = 0;
    smoothedProbs = {};
    if (els.specBadge) {
      els.specBadge.textContent = `MobileNetV3-Small · ${IMAGE_SIZE}×${IMAGE_SIZE} · ${session.outputNames.length} heads (${activeEP})`;
    }
    els.specInput.textContent = `[N, 3, ${IMAGE_SIZE}, ${IMAGE_SIZE}] float32 in [0, 1]`;
    els.specOutputs.textContent = session.outputNames.join(", ");
    els.modelDesc.textContent = descriptionText || "Ready for inference.";
    els.runtimeEp.textContent = activeEP === "WebGPU" ? "WebGPU (GPU)" : "WASM (CPU)";
    renderBenchmarkTables();
  } finally {
    sessionBusy = false;
  }
}

async function discoverModels() {
  try {
    const res = await fetch(resolveAssetUrl(MODELS_MANIFEST_URL));
    if (res.ok) {
      const json = await res.json();
      const candidates = Array.isArray(json.models) ? json.models : [];
      return await Promise.all(
        candidates.map(async (entry) => {
          const url = resolveAssetUrl(`models/${entry.file}`);
          try {
            const head = await fetch(url, { method: "HEAD" });
            return { ...entry, url, available: head.ok };
          } catch {
            return { ...entry, url, available: false };
          }
        }),
      );
    }
  } catch {
    // Fallback to default single model URL
  }
  const url = resolveAssetUrl(DEFAULT_MODEL_URL);
  let available = false;
  try {
    available = (await fetch(url, { method: "HEAD" })).ok;
  } catch {
    available = false;
  }
  return [
    {
      id: "default",
      name: "Default ONNX Model",
      file: "eye_model.onnx",
      url,
      description: "Default exported multi-task checkpoint",
      available,
    },
  ];
}

function populateModelSelect(models) {
  els.modelSelect.innerHTML = "";
  for (const m of models) {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = m.available ? m.name : `${m.name} (not exported)`;
    opt.disabled = !m.available;
    els.modelSelect.appendChild(opt);
  }
  const firstAvailable = models.find((m) => m.available);
  if (firstAvailable) {
    els.modelSelect.value = firstAvailable.id;
  }
  return firstAvailable;
}

async function selectRegistryModel(modelId) {
  const chosen = modelRegistry.find((m) => m.id === modelId);
  if (!chosen || !chosen.available) return;
  setUIState("switching_model", { sub: `Loading ${chosen.name}…` });
  try {
    await createSessionFromSource(chosen.url, chosen.description, chosen.id);
    if (!detector.landmarker) await detector.init();
    appReady = true;
    setUIState(streaming ? "running_no_face" : "ready_idle");
  } catch (err) {
    showBanner(`Failed to load model ${chosen.name}: ${err.message}`);
    setUIState("error", { status: "Model load error", title: "Model Load Failed", sub: err.message });
  }
}

async function initApp() {
  loadBenchmarks();

  try {
    setUIState("initializing", {
      progress: 18,
      badge: "Step 1/3",
      status: "Loading label maps & models…",
      title: "Checking ONNX Models…",
      sub: "Fetching class mappings and model registry",
    });

    const mapRes = await fetch(resolveAssetUrl(LABEL_MAPS_URL));
    if (!mapRes.ok) throw new Error("Missing models/label_maps.json");
    labelMaps = await mapRes.json();
    invMaps = buildInverseMaps(labelMaps);

    ort.env.wasm.wasmPaths = resolveAssetUrl("ort/");
    if (!self.crossOriginIsolated) {
      ort.env.wasm.numThreads = 1;
    }

    modelRegistry = await discoverModels();
    const initial = populateModelSelect(modelRegistry);
    if (!initial) {
      throw new Error("MODEL_MISSING");
    }

    setUIState("initializing", {
      progress: 48,
      badge: "Step 2/3",
      status: "Creating ONNX session…",
      title: `Loading ${initial.name}…`,
      sub: "Initializing WebGPU / WASM execution provider and warming up shaders",
    });

    await createSessionFromSource(initial.url, initial.description, initial.id);

    setUIState("initializing", {
      progress: 82,
      badge: `${activeEP} · Step 3/3`,
      status: "Loading eye landmark detector…",
      title: "Loading MediaPipe Eye Detector…",
      sub: "Preparing 478-point face & eye contour landmarks",
    });

    await detector.init();
    appReady = true;
    setUIState("ready_idle");
  } catch (err) {
    console.error(err);
    if (err.message === "MODEL_MISSING") {
      els.modelDesc.textContent = "No exported .onnx model found in public/models/.";
      showBanner(
        `<strong>No ONNX models found in <code>web/public/models/</code>.</strong> Export checkpoints or click <strong>Load .onnx</strong>:<br><code>python src/export_web_models.py</code>`,
        true,
      );
      setUIState("error", {
        badge: "No model",
        status: "Model missing",
        title: "No ONNX Model Loaded",
        sub: "Export models or load a local .onnx file from the Model card.",
      });
    } else {
      showBanner(`Initialization error: ${err.message}`);
      setUIState("error", {
        badge: "Init failed",
        status: "Initialization error",
        title: "Initialization Failed",
        sub: err.message,
      });
    }
  }
}

function fitCanvasToWrap(canvas) {
  const wrap = canvas?.parentElement;
  if (!wrap || !canvas.width || !canvas.height) return;
  wrap.style.setProperty("--cam-ar", `${canvas.width} / ${canvas.height}`);
  const cw = wrap.clientWidth;
  const ch = wrap.clientHeight;
  if (cw <= 0 || ch <= 0) return;
  const scale = Math.min(cw / canvas.width, ch / canvas.height);
  canvas.style.width = `${Math.max(1, Math.floor(canvas.width * scale))}px`;
  canvas.style.height = `${Math.max(1, Math.floor(canvas.height * scale))}px`;
}

if (typeof ResizeObserver !== "undefined") {
  const stageRO = new ResizeObserver(() => fitCanvasToWrap(els.stage));
  if (els.stage?.parentElement) stageRO.observe(els.stage.parentElement);
}
window.addEventListener("resize", () => fitCanvasToWrap(els.stage));

function prepareWorkFrame(src, width, height, flipX) {
  const sizeChanged = workCanvas.width !== width || workCanvas.height !== height;
  if (sizeChanged) {
    workCanvas.width = width;
    workCanvas.height = height;
    els.stage.width = width;
    els.stage.height = height;
    els.resVal.textContent = `${width}×${height}`;
    fitCanvasToWrap(els.stage);
  }
  workCtx.save();
  workCtx.clearRect(0, 0, width, height);
  if (flipX) {
    workCtx.translate(width, 0);
    workCtx.scale(-1, 1);
  }
  workCtx.drawImage(src, 0, 0, width, height);
  workCtx.restore();
}

function presentStage(boxesWithLabels = [], source = workCanvas, flipX = false) {
  const cw = els.stage.width;
  const ch = els.stage.height;
  if (flipX) {
    stageCtx.save();
    stageCtx.translate(cw, 0);
    stageCtx.scale(-1, 1);
    stageCtx.drawImage(source, 0, 0, cw, ch);
    stageCtx.restore();
  } else {
    stageCtx.drawImage(source, 0, 0, cw, ch);
  }
  for (const { rect, label, isOpen } of boxesWithLabels) {
    drawEyeBox(stageCtx, rect, label, isOpen);
  }
}

function scheduleLiveTick() {
  if (!streaming) return;
  if (els.video && typeof els.video.requestVideoFrameCallback === "function") {
    liveVfcId = els.video.requestVideoFrameCallback((now) => processWebcamFrame(now));
  } else {
    rafId = requestAnimationFrame((now) => processWebcamFrame(now));
  }
}

async function processWebcamFrame(nowArg) {
  if (!streaming) return;
  const now = typeof nowArg === "number" ? nowArg : performance.now();
  const vw = els.video.videoWidth;
  const vh = els.video.videoHeight;

  if (vw > 0 && vh > 0 && els.video.readyState >= 2 && els.video.currentTime !== liveLastVideoTime) {
    liveLastVideoTime = els.video.currentTime;
    if (lastFrameT > 0) {
      const inst = 1000 / Math.max(now - lastFrameT, 1);
      fpsEma = fpsEma === 0 ? inst : 0.15 * inst + 0.85 * fpsEma;
      els.fpsVal.textContent = fpsEma.toFixed(1);
    }
    lastFrameT = now;

    if (els.stage.width !== vw || els.stage.height !== vh) {
      els.stage.width = vw;
      els.stage.height = vh;
      els.resVal.textContent = `${vw}×${vh}`;
      fitCanvasToWrap(els.stage);
    }

    const td0 = performance.now();
    const eyes = await detector.detectVideo(els.video, now);
    const detMs = performance.now() - td0;
    detectEma = detectEma === 0 ? detMs : 0.2 * detMs + 0.8 * detectEma;
    els.detectVal.textContent = detectEma.toFixed(1);

    if (eyes && session && !sessionBusy) {
      // Flip screen assignment & crop coordinates when preview is mirrored
      const boxes = mirror ? [eyes.right, eyes.left] : [eyes.left, eyes.right];
      const dispBoxes = mirror
        ? boxes.map((r) => ({ x1: vw - r.x2, y1: r.y1, x2: vw - r.x1, y2: r.y2 }))
        : boxes;

      const decoded = await runBatchedInference(els.video, boxes, [els.cropLeft, els.cropRight], true, mirror);
      if (decoded) {
        const lInfo = argmaxInfo("eye_state", decoded[0].eye_state);
        const rInfo = argmaxInfo("eye_state", decoded[1].eye_state);

        presentStage(
          [
            { rect: dispBoxes[0], label: `L: ${lInfo.name.toUpperCase()} ${lInfo.conf.toFixed(0)}%`, isOpen: lInfo.raw === "1" },
            { rect: dispBoxes[1], label: `R: ${rInfo.name.toUpperCase()} ${rInfo.conf.toFixed(0)}%`, isOpen: rInfo.raw === "1" },
          ],
          els.video,
          mirror,
        );
        updateEyeUI("left", lInfo, dispBoxes[0]);
        updateEyeUI("right", rInfo, dispBoxes[1]);
        renderAttributes(decoded);
        setUIState("running_detected");
      } else {
        presentStage([], els.video, mirror);
      }
    } else if (!eyes && !sessionBusy) {
      presentStage([], els.video, mirror);
      smoothedProbs = {};
      updateEyeUI("left", null, null, "Scanning…");
      updateEyeUI("right", null, null, "Scanning…");
      clearUnusedCrop(els.cropLeft);
      clearUnusedCrop(els.cropRight);
      renderAttributes([], "Scanning…");
      setUIState("running_no_face");
    } else {
      presentStage([], els.video, mirror);
    }
  }

  scheduleLiveTick();
}

async function startWebcam() {
  if (!session || !appReady) return;
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("Webcam API requires HTTPS (or localhost).");
  }
  if (diseaseCtrl.streaming) diseaseCtrl.stopCamera(true);
  if (gazeCtrl.streaming) gazeCtrl.stopCamera(true);

  setUIState("starting_camera");
  let stream;
  try {
    // Cap ideal width/height around 960px to prevent 1080p/4K readback lag while keeping native ratio
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode, width: { ideal: 960 }, height: { ideal: 720 }, frameRate: { ideal: 30, max: 60 } },
      audio: false,
    });
  } catch (err) {
    if (facingMode !== "user") {
      facingMode = "user";
      mirror = true;
      els.btnFacing.textContent = "Front Cam";
      els.btnMirror.textContent = "Mirror: On";
      els.btnMirror.setAttribute("aria-pressed", "true");
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 960 }, height: { ideal: 720 } },
        audio: false,
      });
    } else {
      throw err;
    }
  }

  els.video.srcObject = stream;
  await els.video.play();
  streaming = true;
  liveLastVideoTime = -1;
  lastFrameT = 0;
  fpsEma = 0;
  detectEma = 0;
  detector.reset();
  smoothedProbs = {};
  hideBanner();
  setUIState("running_no_face");
  scheduleLiveTick();
}

function stopWebcam(restoreIdle = true) {
  streaming = false;
  if (rafId) cancelAnimationFrame(rafId);
  rafId = null;
  if (liveVfcId && els.video && typeof els.video.cancelVideoFrameCallback === "function") {
    els.video.cancelVideoFrameCallback(liveVfcId);
  }
  liveVfcId = null;
  const stream = els.video.srcObject;
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    els.video.srcObject = null;
  }
  els.fpsVal.textContent = "--";
  els.inferVal.textContent = "--";
  els.detectVal.textContent = "--";
  if (restoreIdle && appReady) {
    updateEyeUI("left", null);
    updateEyeUI("right", null);
    clearUnusedCrop(els.cropLeft);
    clearUnusedCrop(els.cropRight);
    renderAttributes([]);
    setUIState("ready_idle");
  }
}

async function handleImageUpload(file) {
  if (!file || !session) return;
  stopWebcam(false);
  const img = new Image();
  img.src = URL.createObjectURL(file);
  await img.decode();
  URL.revokeObjectURL(img.src);

  prepareWorkFrame(img, img.naturalWidth, img.naturalHeight, false);

  const td0 = performance.now();
  const eyes = await detector.detectImage(workCanvas);
  els.detectVal.textContent = (performance.now() - td0).toFixed(1);

  if (eyes) {
    const decoded = await runBatchedInference(workCanvas, [eyes.left, eyes.right], [els.cropLeft, els.cropRight], false);
    if (decoded) {
      const lInfo = argmaxInfo("eye_state", decoded[0].eye_state);
      const rInfo = argmaxInfo("eye_state", decoded[1].eye_state);
      presentStage([
        { rect: eyes.left, label: `L: ${lInfo.name.toUpperCase()} ${lInfo.conf.toFixed(0)}%`, isOpen: lInfo.raw === "1" },
        { rect: eyes.right, label: `R: ${rInfo.name.toUpperCase()} ${rInfo.conf.toFixed(0)}%`, isOpen: rInfo.raw === "1" },
      ]);
      updateEyeUI("left", lInfo, eyes.left);
      updateEyeUI("right", rInfo, eyes.right);
      renderAttributes(decoded);
      setUIState("image_mode", { direct: false });
    } else {
      presentStage();
    }
  } else {
    const fullBox = { x1: 0, y1: 0, x2: workCanvas.width, y2: workCanvas.height };
    const decoded = await runBatchedInference(workCanvas, [fullBox], [els.cropLeft], false);
    if (decoded) {
      const info = argmaxInfo("eye_state", decoded[0].eye_state);
      presentStage([
        { rect: fullBox, label: `EYE: ${info.name.toUpperCase()} ${info.conf.toFixed(0)}%`, isOpen: info.raw === "1" },
      ]);
      updateEyeUI("left", info, fullBox);
      updateEyeUI("right", null);
      clearUnusedCrop(els.cropRight);
      renderAttributes(decoded);
      setUIState("image_mode", { direct: true });
    } else {
      presentStage();
    }
  }
}

els.bannerClose.addEventListener("click", hideBanner);

els.btnCam.addEventListener("click", () => {
  if (streaming) stopWebcam(true);
  else startWebcam().catch((err) => {
    showBanner(`Camera error: ${err.message}`);
    if (appReady) setUIState("ready_idle");
  });
});

els.btnFacing.addEventListener("click", async () => {
  facingMode = facingMode === "user" ? "environment" : "user";
  mirror = facingMode === "user";
  els.btnFacing.textContent = facingMode === "user" ? "Front Cam" : "Rear Cam";
  els.btnMirror.textContent = `Mirror: ${mirror ? "On" : "Off"}`;
  els.btnMirror.setAttribute("aria-pressed", String(mirror));
  if (streaming) {
    stopWebcam(false);
    await startWebcam().catch((err) => {
      showBanner(`Camera switch error: ${err.message}`);
      setUIState("ready_idle");
    });
  }
});

els.btnMirror.addEventListener("click", () => {
  mirror = !mirror;
  els.btnMirror.textContent = `Mirror: ${mirror ? "On" : "Off"}`;
  els.btnMirror.setAttribute("aria-pressed", String(mirror));
  detector.reset();
  smoothedProbs = {};
});

els.btnReset.addEventListener("click", () => {
  detector.reset();
  smoothedProbs = {};
});

els.modelSelect.addEventListener("change", (e) => {
  selectRegistryModel(e.target.value);
});

els.onnxInput.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  e.target.value = "";
  if (!file) return;
  setUIState("switching_model", { sub: `Loading ${file.name}…` });
  try {
    const bytes = new Uint8Array(await file.arrayBuffer());
    await createSessionFromSource(bytes, `Local file: ${file.name} (${(bytes.byteLength / 1e6).toFixed(2)} MB)`, "__custom__");
    if (!detector.landmarker) await detector.init();
    const customOpt = document.createElement("option");
    customOpt.value = "__custom__";
    customOpt.textContent = `Local: ${file.name}`;
    const existing = els.modelSelect.querySelector('option[value="__custom__"]');
    if (existing) existing.remove();
    els.modelSelect.appendChild(customOpt);
    els.modelSelect.value = "__custom__";
    appReady = true;
    setUIState(streaming ? "running_no_face" : "ready_idle");
  } catch (err) {
    showBanner(`Failed to load local ONNX file: ${err.message}`);
    setUIState("error", { status: "Invalid ONNX file", title: "Local Model Load Failed", sub: err.message });
  }
});

els.fileInput.addEventListener("change", (e) => {
  handleImageUpload(e.target.files?.[0]).catch((err) => {
    showBanner(`Image error: ${err.message}`);
  });
  e.target.value = "";
});

window.addEventListener("resize", () => gazeCtrl.fitPreview());
fitCanvasToWrap(els.stage);
initApp();
