import * as ort from "onnxruntime-web/webgpu";

const METADATA_URL = "./web_model/model_metadata.json";
const MODEL_FILES = {
  fp32: { label: "FP32 · 17 MB (Primary)", file: "eye_disease_mobilenetv3.onnx" },
  int8: { label: "INT8 · 4.3 MB (Fast)", file: "eye_disease_mobilenetv3_int8.onnx" },
};

const GAMMA_LOWLIGHT_LUT = (() => {
  const lut = new Uint8ClampedArray(256);
  for (let i = 0; i < 256; i++) {
    const norm = i / 255.0;
    // Smooth gamma lift + gentle highlight compression for dim webcams
    const lifted = Math.pow(norm, 0.70) * 1.06;
    lut[i] = Math.max(0, Math.min(255, Math.round(lifted * 255)));
  }
  return lut;
})();

function resolveAssetUrl(relPath) {
  const base = new URL(import.meta.env.BASE_URL || "./", window.location.href);
  return new URL(relPath.replace(/^\//, ""), base).href;
}

function clampByte(v) {
  return v < 0 ? 0 : v > 255 ? 255 : v;
}

let claritySrcBuf = null;

function applyEnhancementFilter(ctx, width, height, mode) {
  if (mode === "natural" || width <= 2 || height <= 2) return;
  const imgData = ctx.getImageData(0, 0, width, height);
  const d = imgData.data;
  const n = width * height;

  if (mode === "lowlight") {
    for (let i = 0; i < n; i++) {
      const p = i * 4;
      d[p] = GAMMA_LOWLIGHT_LUT[d[p]];
      d[p + 1] = GAMMA_LOWLIGHT_LUT[d[p + 1]];
      d[p + 2] = GAMMA_LOWLIGHT_LUT[d[p + 2]];
    }
    ctx.putImageData(imgData, 0, 0);
    return;
  }

  if (mode === "vessel") {
    // Boost conjunctival redness & scleral vascular contrast without clipping skin/iris
    for (let i = 0; i < n; i++) {
      const p = i * 4;
      const r = d[p];
      const g = d[p + 1];
      const b = d[p + 2];
      const rg = r - g;
      const nr = (r - 128) * 1.14 + 128 + 0.28 * rg;
      const ng = (g - 128) * 1.14 + 128 - 0.14 * rg;
      const nb = (b - 128) * 1.12 + 128 - 0.06 * rg;
      d[p] = clampByte(nr);
      d[p + 1] = clampByte(ng);
      d[p + 2] = clampByte(nb);
    }
    ctx.putImageData(imgData, 0, 0);
    return;
  }

  if (mode === "clarity") {
    // Fast 4-neighbor unsharp mask + subtle local contrast with reusable scratch buffer
    if (!claritySrcBuf || claritySrcBuf.length !== d.length) {
      claritySrcBuf = new Uint8ClampedArray(d.length);
    }
    claritySrcBuf.set(d);
    const src = claritySrcBuf;
    const amount = 0.65;
    const stride = width * 4;
    for (let y = 1; y < height - 1; y++) {
      const row = y * stride;
      for (let x = 1; x < width - 1; x++) {
        const p = row + x * 4;
        for (let c = 0; c < 3; c++) {
          const center = src[p + c];
          const avg = 0.25 * (src[p - 4 + c] + src[p + 4 + c] + src[p - stride + c] + src[p + stride + c]);
          const sharp = center + amount * (center - avg);
          d[p + c] = clampByte((sharp - 128) * 1.10 + 128);
        }
      }
    }
    ctx.putImageData(imgData, 0, 0);
  }
}

export class DiseaseScreeningController {
  constructor({ onBeforeStartCamera } = {}) {
    this.onBeforeStartCamera = onBeforeStartCamera;
    this.metadata = null;
    this.session = null;
    this.activeVariant = "fp32";
    this.activeEP = "none";
    this.busy = false;
    this.initialized = false;
    this.selectedSymptoms = new Set();

    // Camera & optics state
    this.streaming = false;
    this.frozen = false;
    this.facingMode = "user";
    this.zoom = 1.8;
    this.filterMode = "natural";
    this.rafId = null;
    this.vfcId = null;
    this.lastVideoTime = -1;
    this.lastInferAt = 0;
    this.smoothedProbs = null;
    this.sourceMode = "none"; // "none" | "camera" | "image"

    // Offscreen work canvases
    this.viewCanvas = document.createElement("canvas");
    this.viewCtx = this.viewCanvas.getContext("2d", { willReadFrequently: true });
    this.staticImage = null;
    this.prepCanvas = document.createElement("canvas");
    this.prepCtx = null;
    this.inputBuffer = null;

    this.els = {
      epBadge: document.getElementById("disease-ep-badge"),
      stagePill: document.getElementById("disease-stage-pill"),
      variantSelect: document.getElementById("disease-variant"),
      camBtn: document.getElementById("disease-cam-btn"),
      freezeBtn: document.getElementById("disease-freeze-btn"),
      facingBtn: document.getElementById("disease-facing-btn"),
      uploadInput: document.getElementById("disease-file-input"),
      uploadLabel: document.getElementById("disease-upload-label"),
      zoomSlider: document.getElementById("disease-zoom"),
      zoomVal: document.getElementById("disease-zoom-val"),
      filterBtns: Array.from(document.querySelectorAll("#disease-filters .filter-chip")),
      video: document.getElementById("disease-webcam"),
      previewCanvas: document.getElementById("disease-preview"),
      emptyOverlay: document.getElementById("disease-empty"),
      emptyTitle: document.getElementById("disease-empty-title"),
      emptySub: document.getElementById("disease-empty-sub"),
      spinner: document.getElementById("disease-spinner"),
      warnBanner: document.getElementById("disease-warn"),
      topClass: document.getElementById("disease-top-class"),
      topConf: document.getElementById("disease-top-conf"),
      inferTime: document.getElementById("disease-infer-ms"),
      metaBench: document.getElementById("disease-meta-bench"),
      probsList: document.getElementById("disease-probs-list"),
      symptomsWrap: document.getElementById("disease-symptoms"),
      symptomMatch: document.getElementById("disease-symptom-match"),
      clearSymptomsBtn: document.getElementById("disease-clear-symptoms"),
    };

    this.bindEvents();
    if (typeof ResizeObserver !== "undefined" && this.els.previewCanvas?.parentElement) {
      new ResizeObserver(() => this.fitPreview()).observe(this.els.previewCanvas.parentElement);
    }
  }

  fitPreview() {
    const canvas = this.els.previewCanvas;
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

  bindEvents() {
    this.els.variantSelect?.addEventListener("change", (e) => {
      this.loadModelVariant(e.target.value);
    });

    this.els.camBtn?.addEventListener("click", () => {
      if (this.streaming) this.stopCamera(true);
      else this.startCamera().catch((err) => this.showWarning(`Camera error: ${err.message}`));
    });

    this.els.freezeBtn?.addEventListener("click", () => {
      if (!this.streaming) return;
      this.frozen = !this.frozen;
      this.els.freezeBtn.textContent = this.frozen ? "Resume" : "Freeze";
      if (this.frozen) {
        this.renderCurrentView(true);
      } else {
        this.smoothedProbs = null;
      }
      this.updateStagePill();
    });

    this.els.facingBtn?.addEventListener("click", async () => {
      this.facingMode = this.facingMode === "user" ? "environment" : "user";
      this.els.facingBtn.textContent = this.facingMode === "user" ? "Front Cam" : "Rear Cam";
      if (this.streaming) {
        this.stopCamera(false);
        await this.startCamera().catch((err) => this.showWarning(`Camera switch error: ${err.message}`));
      }
    });

    this.els.zoomSlider?.addEventListener("input", (e) => {
      this.zoom = parseFloat(e.target.value) || 1.0;
      if (this.els.zoomVal) this.els.zoomVal.textContent = `${this.zoom.toFixed(1)}×`;
      this.updateStagePill();
      if (this.sourceMode === "image" || (this.streaming && this.frozen)) {
        this.renderCurrentView(true);
      }
    });

    for (const btn of this.els.filterBtns) {
      btn.addEventListener("click", () => {
        this.filterMode = btn.dataset.filter || "natural";
        for (const b of this.els.filterBtns) {
          b.classList.toggle("active", b === btn);
        }
        this.updateStagePill();
        if (this.sourceMode === "image" || (this.streaming && this.frozen)) {
          this.renderCurrentView(true);
        }
      });
    }

    this.els.uploadInput?.addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      e.target.value = "";
      if (!file) return;
      try {
        this.stopCamera(false);
        const img = new Image();
        img.src = URL.createObjectURL(file);
        await img.decode();
        URL.revokeObjectURL(img.src);
        this.staticImage = img;
        this.sourceMode = "image";
        this.frozen = false;
        this.smoothedProbs = null;
        this.zoom = 1.0;
        if (this.els.zoomSlider) this.els.zoomSlider.value = "1.0";
        if (this.els.zoomVal) this.els.zoomVal.textContent = "1.0×";
        this.els.emptyOverlay?.classList.add("hidden");
        this.updateStagePill();
        await this.renderCurrentView(true);
      } catch (err) {
        this.showWarning(`Could not load image: ${err.message}`);
      }
    });

    this.els.clearSymptomsBtn?.addEventListener("click", () => {
      this.selectedSymptoms.clear();
      for (const cb of this.els.symptomsWrap.querySelectorAll('input[type="checkbox"]')) {
        cb.checked = false;
      }
      this.updateSymptomSummary();
    });
  }

  updateStagePill() {
    const pill = this.els.stagePill;
    if (!pill) return;
    if (this.sourceMode === "none") {
      pill.classList.add("hidden");
      return;
    }
    const filterName = this.filterMode === "lowlight" ? "Low-Light" : this.filterMode[0].toUpperCase() + this.filterMode.slice(1);
    const prefix = this.sourceMode === "camera" ? (this.frozen ? "FROZEN" : "LIVE") : "IMAGE";
    pill.textContent = `${prefix} · ${this.zoom.toFixed(1)}× · ${filterName}`;
    pill.classList.remove("hidden");
  }

  setLoadingUI(loading, title = "Loading Disease Model…", sub = "") {
    if (loading) {
      this.els.spinner?.classList.remove("hidden");
      this.els.emptyOverlay?.classList.remove("hidden");
      if (this.els.emptyTitle) this.els.emptyTitle.textContent = title;
      if (this.els.emptySub) this.els.emptySub.textContent = sub;
      if (this.els.epBadge) this.els.epBadge.textContent = "Loading…";
    } else {
      this.els.spinner?.classList.add("hidden");
    }
    const disabled = loading || !this.session;
    if (this.els.variantSelect) this.els.variantSelect.disabled = loading;
    if (this.els.camBtn) this.els.camBtn.disabled = disabled;
    if (this.els.facingBtn) this.els.facingBtn.disabled = disabled;
    if (this.els.freezeBtn) this.els.freezeBtn.disabled = disabled || !this.streaming;
    if (this.els.uploadInput) this.els.uploadInput.disabled = disabled;
    this.els.uploadLabel?.classList.toggle("is-disabled", disabled);
  }

  showWarning(msg) {
    if (!this.els.warnBanner) return;
    if (!msg) {
      this.els.warnBanner.classList.add("hidden");
      this.els.warnBanner.textContent = "";
      return;
    }
    this.els.warnBanner.textContent = msg;
    this.els.warnBanner.classList.remove("hidden");
  }

  async ensureInitialized() {
    if (this.initialized) return;
    this.initialized = true;
    try {
      this.setLoadingUI(true, "Loading metadata…", "Reading model_metadata.json");
      const res = await fetch(resolveAssetUrl(METADATA_URL));
      if (!res.ok) throw new Error("Missing web_model/model_metadata.json");
      this.metadata = await res.json();

      const [, , h, w] = this.metadata.input_shape || [1, 3, 224, 224];
      this.prepCanvas.width = w;
      this.prepCanvas.height = h;
      this.prepCtx = this.prepCanvas.getContext("2d", { willReadFrequently: true });
      this.inputBuffer = new Float32Array(1 * 3 * h * w);

      if (this.metadata.test_metrics && this.els.metaBench) {
        const acc = (this.metadata.test_metrics.accuracy * 100).toFixed(2);
        const f1 = this.metadata.test_metrics.macro_f1.toFixed(4);
        this.els.metaBench.textContent = `Test: ${acc}% acc · ${f1} F1 · Educational screening only`;
      }

      this.renderProbabilitySkeleton();
      this.renderSymptomsChecklist();
      await this.loadModelVariant(this.activeVariant);
    } catch (err) {
      this.initialized = false;
      this.setLoadingUI(false);
      this.showWarning(`Disease model setup error: ${err.message}`);
      if (this.els.epBadge) this.els.epBadge.textContent = "Error";
    }
  }

  async loadModelVariant(variantKey) {
    const entry = MODEL_FILES[variantKey] || MODEL_FILES.fp32;
    this.activeVariant = variantKey;
    this.busy = true;
    this.showWarning("");
    this.setLoadingUI(true, `Loading ${entry.label}…`, "Initializing WebGPU / WASM runtime");

    try {
      if (this.session) {
        await this.session.release();
        this.session = null;
      }

      const modelUrl = resolveAssetUrl(`web_model/${entry.file}`);
      const opts = { graphOptimizationLevel: "all" };
      const preferWebGPU = variantKey === "fp32";

      if (preferWebGPU && navigator.gpu) {
        try {
          const adapter = await navigator.gpu.requestAdapter();
          if (adapter) {
            this.session = await ort.InferenceSession.create(modelUrl, {
              ...opts,
              executionProviders: ["webgpu"],
            });
            this.activeEP = "WebGPU";
          }
        } catch (e) {
          console.warn("Disease WebGPU unavailable, falling back to WASM:", e);
        }
      }

      if (!this.session) {
        this.session = await ort.InferenceSession.create(modelUrl, {
          ...opts,
          executionProviders: ["wasm"],
        });
        this.activeEP = "WASM";
      }

      const shape = this.metadata.input_shape || [1, 3, 224, 224];
      const warm = new ort.Tensor("float32", new Float32Array(shape[1] * shape[2] * shape[3]), shape);
      const inName = this.metadata.input_name || this.session.inputNames[0];
      let warmOut = {};
      try {
        warmOut = await this.session.run({ [inName]: warm });
      } finally {
        warm.dispose();
        for (const t of Object.values(warmOut)) t?.dispose?.();
      }

      if (this.els.epBadge) {
        this.els.epBadge.textContent = `${this.activeEP} · ${variantKey.toUpperCase()}`;
        this.els.epBadge.classList.remove("ready", "warn");
        this.els.epBadge.classList.add(this.activeEP === "WebGPU" ? "ready" : "warn");
      }

      this.setLoadingUI(false);
      if (this.sourceMode !== "none") {
        this.els.emptyOverlay?.classList.add("hidden");
        await this.renderCurrentView(true);
      } else {
        if (this.els.emptyTitle) this.els.emptyTitle.textContent = "Ready — Start Camera or Upload Photo";
        if (this.els.emptySub) {
          this.els.emptySub.textContent = "Center one eye in the target frame using Zoom and Enhancement filters.";
        }
      }
    } catch (err) {
      this.setLoadingUI(false);
      this.showWarning(`Failed to load ${entry.file}: ${err.message}`);
    } finally {
      this.busy = false;
    }
  }

  async startCamera() {
    if (!this.session) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Webcam API requires HTTPS (or localhost).");
    }
    this.onBeforeStartCamera?.();

    this.els.camBtn.disabled = true;
    this.els.camBtn.textContent = "Starting…";
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: this.facingMode, width: { ideal: 960 }, height: { ideal: 720 } },
        audio: false,
      });
    } catch (err) {
      if (this.facingMode !== "user") {
        this.facingMode = "user";
        this.els.facingBtn.textContent = "Front Cam";
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "user", width: { ideal: 960 }, height: { ideal: 720 } },
          audio: false,
        });
      } else {
        this.els.camBtn.disabled = false;
        this.els.camBtn.textContent = "Start Camera";
        throw err;
      }
    }

    this.els.video.srcObject = stream;
    await this.els.video.play();

    this.streaming = true;
    this.frozen = false;
    this.sourceMode = "camera";
    this.smoothedProbs = null;
    this.lastInferAt = 0;
    this.lastVideoTime = -1;

    if (this.zoom < 1.2) {
      this.zoom = 1.8;
      if (this.els.zoomSlider) this.els.zoomSlider.value = "1.8";
      if (this.els.zoomVal) this.els.zoomVal.textContent = "1.8×";
    }

    this.els.emptyOverlay?.classList.add("hidden");
    this.els.camBtn.disabled = false;
    this.els.camBtn.classList.remove("primary");
    this.els.camBtn.classList.add("danger");
    this.els.camBtn.textContent = "Stop Camera";
    this.els.freezeBtn.disabled = false;
    this.els.freezeBtn.textContent = "Freeze";
    this.updateStagePill();

    const scheduleNext = () => {
      if (!this.streaming) return;
      if (typeof this.els.video.requestVideoFrameCallback === "function") {
        this.vfcId = this.els.video.requestVideoFrameCallback(loop);
      } else {
        this.rafId = requestAnimationFrame(loop);
      }
    };

    const loop = async () => {
      if (!this.streaming) return;
      if (!this.frozen && this.els.video.readyState >= 2 && this.els.video.currentTime !== this.lastVideoTime) {
        this.lastVideoTime = this.els.video.currentTime;
        const now = performance.now();
        const shouldInfer = now - this.lastInferAt >= 280 && !this.busy;
        await this.renderCurrentView(shouldInfer);
      }
      scheduleNext();
    };
    scheduleNext();
  }

  stopCamera(restoreIdle = true) {
    this.streaming = false;
    this.frozen = false;
    if (this.rafId) cancelAnimationFrame(this.rafId);
    this.rafId = null;
    if (this.vfcId && this.els.video && typeof this.els.video.cancelVideoFrameCallback === "function") {
      this.els.video.cancelVideoFrameCallback(this.vfcId);
    }
    this.vfcId = null;
    const stream = this.els.video?.srcObject;
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      this.els.video.srcObject = null;
    }
    if (this.els.camBtn) {
      this.els.camBtn.classList.remove("danger");
      this.els.camBtn.classList.add("primary");
      this.els.camBtn.textContent = "Start Camera";
      this.els.camBtn.disabled = !this.session;
    }
    if (this.els.freezeBtn) {
      this.els.freezeBtn.textContent = "Freeze";
      this.els.freezeBtn.disabled = true;
    }
    if (restoreIdle) {
      this.sourceMode = "none";
      this.smoothedProbs = null;
      this.showWarning("");
      this.updateStagePill();
      if (this.els.emptyTitle) this.els.emptyTitle.textContent = "Ready — Start Camera or Upload Photo";
      if (this.els.emptySub) {
        this.els.emptySub.textContent = "Center one eye in the target frame using Zoom and Enhancement filters.";
      }
      this.els.emptyOverlay?.classList.remove("hidden");
    }
  }

  getActiveSourceDims() {
    if (this.sourceMode === "camera" && this.els.video.videoWidth > 0) {
      return { src: this.els.video, w: this.els.video.videoWidth, h: this.els.video.videoHeight, mirror: this.facingMode === "user" };
    }
    if (this.sourceMode === "image" && this.staticImage) {
      return { src: this.staticImage, w: this.staticImage.naturalWidth, h: this.staticImage.naturalHeight, mirror: false };
    }
    return null;
  }

  drawTargetReticle(ctx, w, h) {
    const side = Math.round(Math.min(w, h) * 0.68);
    const x1 = Math.round((w - side) * 0.5);
    const y1 = Math.round((h - side) * 0.5);
    const x2 = x1 + side;
    const y2 = y1 + side;
    const tick = Math.max(12, Math.round(side * 0.14));

    ctx.save();
    // Subtle dark vignette outside the 1:1 eye capture square
    ctx.fillStyle = "rgba(0, 0, 0, 0.34)";
    ctx.fillRect(0, 0, w, y1);
    ctx.fillRect(0, y2, w, h - y2);
    ctx.fillRect(0, y1, x1, side);
    ctx.fillRect(x2, y1, w - x2, side);

    ctx.strokeStyle = "rgba(77, 163, 255, 0.45)";
    ctx.lineWidth = 1;
    ctx.setLineDash([5, 5]);
    ctx.strokeRect(x1, y1, side, side);
    ctx.setLineDash([]);

    ctx.strokeStyle = "#4da3ff";
    ctx.lineWidth = 2.5;
    for (const [px, py, dx, dy] of [
      [x1, y1, 1, 1],
      [x2, y1, -1, 1],
      [x1, y2, 1, -1],
      [x2, y2, -1, -1],
    ]) {
      ctx.beginPath();
      ctx.moveTo(px + dx * tick, py);
      ctx.lineTo(px, py);
      ctx.lineTo(px, py + dy * tick);
      ctx.stroke();
    }
    ctx.restore();
    return { x1, y1, side };
  }

  async renderCurrentView(runInfer = false) {
    const info = this.getActiveSourceDims();
    if (!info) return;

    const { src, w, h, mirror } = info;
    // Cap working canvas <= 720px on longest side for crisp real-time filter speed
    const dispScale = Math.min(1.0, 720 / Math.max(w, h));
    const dw = Math.max(224, Math.round(w * dispScale));
    const dh = Math.max(224, Math.round(h * dispScale));

    if (this.viewCanvas.width !== dw || this.viewCanvas.height !== dh) {
      this.viewCanvas.width = dw;
      this.viewCanvas.height = dh;
      this.els.previewCanvas.width = dw;
      this.els.previewCanvas.height = dh;
      this.fitPreview();
    }

    const sw = w / this.zoom;
    const sh = h / this.zoom;
    const sx = (w - sw) * 0.5;
    const sy = (h - sh) * 0.5;

    this.viewCtx.save();
    this.viewCtx.clearRect(0, 0, dw, dh);
    if (mirror) {
      this.viewCtx.translate(dw, 0);
      this.viewCtx.scale(-1, 1);
    }
    this.viewCtx.drawImage(src, sx, sy, sw, sh, 0, 0, dw, dh);
    this.viewCtx.restore();

    applyEnhancementFilter(this.viewCtx, dw, dh, this.filterMode);

    const previewCtx = this.els.previewCanvas.getContext("2d");
    previewCtx.drawImage(this.viewCanvas, 0, 0);

    // Draw target 1:1 eye square reticle in camera mode; upload mode analyzes full zoomed view
    let cropRect = { x1: 0, y1: 0, side: dw, full: true };
    if (this.sourceMode === "camera") {
      cropRect = { ...this.drawTargetReticle(previewCtx, dw, dh), full: false };
    }

    if (runInfer && this.session && !this.busy) {
      this.lastInferAt = performance.now();
      await this.runInference(cropRect);
    }
  }

  preprocessRGB_NCHW(cropRect) {
    const [, , th, tw] = this.metadata.input_shape || [1, 3, 224, 224];
    const plane = th * tw;
    this.prepCtx.clearRect(0, 0, tw, th);
    if (cropRect.full) {
      this.prepCtx.drawImage(this.viewCanvas, 0, 0, this.viewCanvas.width, this.viewCanvas.height, 0, 0, tw, th);
    } else {
      this.prepCtx.drawImage(this.viewCanvas, cropRect.x1, cropRect.y1, cropRect.side, cropRect.side, 0, 0, tw, th);
    }
    const rgba = this.prepCtx.getImageData(0, 0, tw, th).data;

    // RGB_NCHW scaled strictly to [0.0, 1.0] (ImageNet norm is baked inside the ONNX graph)
    for (let i = 0; i < plane; i++) {
      const p = i * 4;
      this.inputBuffer[i] = rgba[p] / 255.0;
      this.inputBuffer[plane + i] = rgba[p + 1] / 255.0;
      this.inputBuffer[2 * plane + i] = rgba[p + 2] / 255.0;
    }
    return this.inputBuffer;
  }

  async runInference(cropRect) {
    if (!this.session || !this.metadata || this.busy) return;
    this.busy = true;
    const shape = this.metadata.input_shape || [1, 3, 224, 224];
    const inputData = this.preprocessRGB_NCHW(cropRect);
    const inputName = this.metadata.input_name || this.session.inputNames[0];
    const outputName = this.metadata.output_name || this.session.outputNames[0];
    const inputTensor = new ort.Tensor("float32", inputData, shape);

    let outputs = {};
    const t0 = performance.now();
    try {
      outputs = await this.session.run({ [inputName]: inputTensor });
      const inferMs = performance.now() - t0;
      const rawProbs = Array.from(await outputs[outputName].getData());

      let probs = rawProbs;
      if (this.sourceMode === "camera" && !this.frozen) {
        if (!this.smoothedProbs) {
          this.smoothedProbs = rawProbs.slice();
        } else {
          const a = 0.45;
          let sum = 0;
          for (let i = 0; i < rawProbs.length; i++) {
            this.smoothedProbs[i] = a * rawProbs[i] + (1 - a) * this.smoothedProbs[i];
            sum += this.smoothedProbs[i];
          }
          if (sum > 0) {
            for (let i = 0; i < this.smoothedProbs.length; i++) this.smoothedProbs[i] /= sum;
          }
        }
        probs = this.smoothedProbs;
      }
      this.renderPrediction(probs, inferMs);
    } finally {
      inputTensor.dispose();
      for (const t of Object.values(outputs)) t?.dispose?.();
      this.busy = false;
    }
  }

  renderProbabilitySkeleton() {
    if (!this.els.probsList || !this.metadata) return;
    this.els.probsList.innerHTML = "";
    for (const cls of this.metadata.classes) {
      const row = document.createElement("div");
      row.className = "disease-prob-row";
      row.dataset.cls = cls;
      row.innerHTML = `
        <div class="eye-row">
          <span>${cls}</span>
          <strong class="prob-val">--</strong>
        </div>
        <div class="bar"><div class="bar-fill prob-bar"></div></div>
      `;
      this.els.probsList.appendChild(row);
    }
  }

  renderPrediction(probs, inferMs) {
    const classes = this.metadata.classes;
    const threshold = this.metadata.recommended_confidence_threshold ?? 0.6;

    let topIdx = 0;
    for (let i = 1; i < probs.length; i++) {
      if (probs[i] > probs[topIdx]) topIdx = i;
    }
    const topClass = classes[topIdx] || "Unknown";
    const maxProb = probs[topIdx] ?? 0;

    if (this.els.topClass) {
      this.els.topClass.textContent = topClass;
      this.els.topClass.style.color =
        maxProb < threshold ? "var(--amber)" : topClass === "Normal" ? "var(--green)" : "var(--blue)";
    }
    if (this.els.topConf) {
      this.els.topConf.textContent = `${(maxProb * 100).toFixed(1)}%`;
    }
    if (this.els.inferTime) {
      this.els.inferTime.textContent = `${inferMs.toFixed(1)} ms`;
    }

    if (maxProb < threshold) {
      this.showWarning(
        `Uncertain prediction (${(maxProb * 100).toFixed(1)}% < ${(threshold * 100).toFixed(0)}%) — please zoom closer or use a clearer, well-lit eye photo.`,
      );
    } else {
      this.showWarning("");
    }

    for (let i = 0; i < classes.length; i++) {
      const row = this.els.probsList.querySelector(`[data-cls="${classes[i]}"]`);
      if (!row) continue;
      const pct = Math.max(0, Math.min(100, probs[i] * 100));
      row.querySelector(".prob-val").textContent = `${pct.toFixed(1)}%`;
      const bar = row.querySelector(".prob-bar");
      bar.style.width = `${pct.toFixed(1)}%`;
      bar.style.backgroundColor =
        i === topIdx ? (maxProb < threshold ? "var(--amber)" : classes[i] === "Normal" ? "var(--green)" : "var(--blue)") : "#324058";
    }

    this.updateSymptomSummary();
  }

  renderSymptomsChecklist() {
    if (!this.els.symptomsWrap || !this.metadata?.symptom_keywords) return;
    this.els.symptomsWrap.innerHTML = "";
    for (const [cls, symptoms] of Object.entries(this.metadata.symptom_keywords)) {
      for (const sym of symptoms) {
        const label = document.createElement("label");
        label.className = "symptom-chip";
        const cb = document.createElement("input");
        cb.type = "checkbox";
        cb.value = sym;
        cb.dataset.cls = cls;
        cb.addEventListener("change", () => {
          const key = `${cls}::${sym}`;
          if (cb.checked) this.selectedSymptoms.add(key);
          else this.selectedSymptoms.delete(key);
          this.updateSymptomSummary();
        });
        const span = document.createElement("span");
        span.textContent = sym;
        label.appendChild(cb);
        label.appendChild(span);
        this.els.symptomsWrap.appendChild(label);
      }
    }
    this.updateSymptomSummary();
  }

  updateSymptomSummary() {
    if (!this.els.symptomMatch || !this.metadata?.symptom_keywords) return;
    if (this.selectedSymptoms.size === 0) {
      this.els.symptomMatch.textContent = "Select any symptoms above to cross-check with the image prediction.";
      return;
    }
    const counts = {};
    for (const item of this.selectedSymptoms) {
      const cls = item.split("::")[0];
      counts[cls] = (counts[cls] || 0) + 1;
    }
    const ranked = Object.entries(counts)
      .sort((a, b) => b[1] - a[1])
      .map(([cls, cnt]) => `${cls} (${cnt})`)
      .join(", ");
    this.els.symptomMatch.textContent = `Reported symptoms align with: ${ranked}`;
  }
}
