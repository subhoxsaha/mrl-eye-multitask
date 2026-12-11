import * as ort from "onnxruntime-web/webgpu";

const METADATA_URL = "./web_model/model_metadata.json";
const MODEL_FILES = {
  fp32: { label: "FP32 (17 MB · Primary)", file: "eye_disease_mobilenetv3.onnx" },
  int8: { label: "INT8 (4.3 MB · Fast)", file: "eye_disease_mobilenetv3_int8.onnx" },
};

function resolveAssetUrl(relPath) {
  const base = new URL(import.meta.env.BASE_URL || "./", window.location.href);
  return new URL(relPath.replace(/^\//, ""), base).href;
}

export class DiseaseScreeningController {
  constructor({ getLiveEyeCrop }) {
    this.getLiveEyeCrop = getLiveEyeCrop;
    this.metadata = null;
    this.session = null;
    this.activeVariant = "fp32";
    this.activeEP = "none";
    this.busy = false;
    this.initialized = false;
    this.selectedSymptoms = new Set();
    this.lastProbs = null;
    this.lastSourceCanvas = document.createElement("canvas");

    this.prepCanvas = document.createElement("canvas");
    this.prepCtx = null;
    this.inputBuffer = null;

    this.els = {
      epBadge: document.getElementById("disease-ep-badge"),
      variantSelect: document.getElementById("disease-variant"),
      uploadInput: document.getElementById("disease-file-input"),
      uploadLabel: document.getElementById("disease-upload-label"),
      snapBtn: document.getElementById("disease-snap-btn"),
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

    this.els.uploadInput?.addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      e.target.value = "";
      if (!file) return;
      try {
        const img = new Image();
        img.src = URL.createObjectURL(file);
        await img.decode();
        URL.revokeObjectURL(img.src);
        await this.analyzeSource(img, img.naturalWidth, img.naturalHeight);
      } catch (err) {
        this.showWarning(`Could not load image: ${err.message}`);
      }
    });

    this.els.snapBtn?.addEventListener("click", async () => {
      const snap = this.getLiveEyeCrop?.();
      if (!snap) {
        this.showWarning("Start the webcam in the Live tab first (or upload an eye photo directly).");
        return;
      }
      await this.analyzeSource(snap, snap.width, snap.height);
    });

    this.els.clearSymptomsBtn?.addEventListener("click", () => {
      this.selectedSymptoms.clear();
      for (const cb of this.els.symptomsWrap.querySelectorAll('input[type="checkbox"]')) {
        cb.checked = false;
      }
      this.updateSymptomSummary();
    });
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
    if (this.els.uploadInput) this.els.uploadInput.disabled = disabled;
    this.els.uploadLabel?.classList.toggle("is-disabled", disabled);
    if (this.els.snapBtn) this.els.snapBtn.disabled = disabled;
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
        this.els.metaBench.textContent = `Val/Test: ${acc}% acc · ${f1} F1`;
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

      // Warmup dummy pass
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
      if (this.lastSourceCanvas.width > 0 && this.lastSourceCanvas.height > 0) {
        this.els.emptyOverlay?.classList.add("hidden");
        await this.analyzeSource(this.lastSourceCanvas, this.lastSourceCanvas.width, this.lastSourceCanvas.height);
      } else {
        if (this.els.emptyTitle) this.els.emptyTitle.textContent = "Ready — Upload an Eye Photo";
        if (this.els.emptySub) {
          this.els.emptySub.textContent = "Upload a clear, well-lit close-up eye image or snap from Live Camera.";
        }
      }
    } catch (err) {
      this.setLoadingUI(false);
      this.showWarning(`Failed to load ${entry.file}: ${err.message}`);
    } finally {
      this.busy = false;
    }
  }

  preprocessRGB_NCHW(source) {
    const [, , h, w] = this.metadata.input_shape || [1, 3, 224, 224];
    const plane = h * w;
    this.prepCtx.clearRect(0, 0, w, h);
    this.prepCtx.drawImage(source, 0, 0, w, h);
    const rgba = this.prepCtx.getImageData(0, 0, w, h).data;

    // RGB_NCHW scaled strictly to [0.0, 1.0] (ImageNet norm is baked inside the ONNX graph)
    for (let i = 0; i < plane; i++) {
      const p = i * 4;
      this.inputBuffer[i] = rgba[p] / 255.0;
      this.inputBuffer[plane + i] = rgba[p + 1] / 255.0;
      this.inputBuffer[2 * plane + i] = rgba[p + 2] / 255.0;
    }
    return this.inputBuffer;
  }

  async analyzeSource(source, width, height) {
    if (!this.session || !this.metadata || this.busy) return;
    this.busy = true;
    try {
      this.lastSourceCanvas.width = width;
      this.lastSourceCanvas.height = height;
      this.lastSourceCanvas.getContext("2d").drawImage(source, 0, 0, width, height);

      const preview = this.els.previewCanvas;
      preview.width = width;
      preview.height = height;
      preview.getContext("2d").drawImage(source, 0, 0, width, height);
      this.fitPreview();
      this.els.emptyOverlay?.classList.add("hidden");

      const shape = this.metadata.input_shape || [1, 3, 224, 224];
      const inputData = this.preprocessRGB_NCHW(source);
      const inputName = this.metadata.input_name || this.session.inputNames[0];
      const outputName = this.metadata.output_name || this.session.outputNames[0];
      const inputTensor = new ort.Tensor("float32", inputData, shape);

      let outputs = {};
      const t0 = performance.now();
      try {
        outputs = await this.session.run({ [inputName]: inputTensor });
        const inferMs = performance.now() - t0;
        const probs = await outputs[outputName].getData();
        this.lastProbs = Array.from(probs);
        this.renderPrediction(this.lastProbs, inferMs);
      } finally {
        inputTensor.dispose();
        for (const t of Object.values(outputs)) t?.dispose?.();
      }
    } finally {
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
        `Uncertain prediction (${(maxProb * 100).toFixed(1)}% < ${(threshold * 100).toFixed(0)}%) — please upload a clearer, well-lit eye photo.`,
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
