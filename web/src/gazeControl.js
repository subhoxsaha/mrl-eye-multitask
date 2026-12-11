import { OneEuroFilter } from "./eyeDetector.js";

const PUPIL_W = 64;
const PUPIL_H = 32;
const PUPIL_MODEL_URL = "models/pupil_model.onnx";

const CALIBRATION_GRID = [
  [0.12, 0.14],
  [0.50, 0.14],
  [0.88, 0.14],
  [0.12, 0.50],
  [0.50, 0.50],
  [0.88, 0.50],
  [0.12, 0.86],
  [0.50, 0.86],
  [0.88, 0.86],
];

const SETTLE_MS = 280;
const COLLECT_MS = 650;
const DWELL_MS = 800;
const DWELL_RADIUS_PX = 56;
const BLINK_EAR_THRESHOLD = 0.19;
const BLINK_CONSEC_FRAMES = 2;
const BLINK_COOLDOWN_MS = 750;

function featureVector(u, v, pose) {
  const du = u - 0.5;
  const dv = v - 0.5;
  const yaw = pose?.yaw ?? 0;
  const pitch = pose?.pitch ?? 0;
  const roll = pose?.roll ?? 0;
  return [1, du, dv, du * du, dv * dv, du * dv, yaw, pitch, roll];
}

function solveRidge(samples, targetKey, lambda = 0.015) {
  const D = 9;
  const A = Array.from({ length: D }, () => new Float64Array(D));
  const b = new Float64Array(D);

  for (const s of samples) {
    const phi = featureVector(s.u, s.v, s.pose);
    const y = s[targetKey];
    for (let i = 0; i < D; i += 1) {
      b[i] += phi[i] * y;
      for (let j = 0; j < D; j += 1) {
        A[i][j] += phi[i] * phi[j];
      }
    }
  }
  A[0][0] += 1e-6;
  for (let i = 1; i < D; i += 1) {
    A[i][i] += lambda;
  }

  // Gaussian elimination with partial pivoting
  const aug = A.map((row, idx) => {
    const r = new Float64Array(D + 1);
    r.set(row, 0);
    r[D] = b[idx];
    return r;
  });

  for (let col = 0; col < D; col += 1) {
    let pivot = col;
    let maxAbs = Math.abs(aug[col][col]);
    for (let r = col + 1; r < D; r += 1) {
      const val = Math.abs(aug[r][col]);
      if (val > maxAbs) {
        maxAbs = val;
        pivot = r;
      }
    }
    if (pivot !== col) {
      const tmp = aug[col];
      aug[col] = aug[pivot];
      aug[pivot] = tmp;
    }
    const diag = aug[col][col];
    if (Math.abs(diag) < 1e-9) continue;
    for (let j = col; j <= D; j += 1) aug[col][j] /= diag;
    for (let r = 0; r < D; r += 1) {
      if (r === col) continue;
      const factor = aug[r][col];
      if (factor === 0) continue;
      for (let j = col; j <= D; j += 1) {
        aug[r][j] -= factor * aug[col][j];
      }
    }
  }

  const w = new Float64Array(D);
  for (let i = 0; i < D; i += 1) w[i] = aug[i][D];
  return w;
}

function evalRidge(weights, u, v, pose) {
  const phi = featureVector(u, v, pose);
  let sum = 0;
  for (let i = 0; i < weights.length; i += 1) {
    sum += weights[i] * phi[i];
  }
  return sum;
}

export class GazeCursorController {
  constructor({ detector, ort, resolveAssetUrl, onBeforeStartCamera }) {
    this.detector = detector;
    this.ort = ort;
    this.resolveAssetUrl = resolveAssetUrl;
    this.onBeforeStartCamera = onBeforeStartCamera;

    this.initialized = false;
    this.initializing = null;
    this.session = null;
    this.activeEP = "WASM";

    this.streaming = false;
    this.rafId = null;
    this.isBusy = false;
    this.fps = 0;
    this.lastFrameTs = performance.now();

    this.workCanvas = document.createElement("canvas");
    this.workCtx = this.workCanvas.getContext("2d", { willReadFrequently: true });
    this.cropCanvas = document.createElement("canvas");
    this.cropCanvas.width = PUPIL_W;
    this.cropCanvas.height = PUPIL_H;
    this.cropCtx = this.cropCanvas.getContext("2d", { willReadFrequently: true });

    this.filterX = new OneEuroFilter(1.1, 0.045);
    this.filterY = new OneEuroFilter(1.1, 0.045);
    this.pupilUFilter = new OneEuroFilter(2.2, 0.08);
    this.pupilVFilter = new OneEuroFilter(2.2, 0.08);

    this.calState = "uncalibrated"; // uncalibrated | calibrating | calibrated
    this.calIdx = 0;
    this.calPointStart = 0;
    this.calSamples = [];
    this.weightsX = null;
    this.weightsY = null;
    this.calFitError = null;

    this.clickMode = "dwell"; // dwell | blink | both
    this.cursorX = window.innerWidth * 0.5;
    this.cursorY = window.innerHeight * 0.5;
    this.hasCursor = false;

    this.dwellTarget = null;
    this.dwellStart = 0;
    this.blinkFrames = 0;
    this.lastClickTs = 0;
    this.clickCount = 0;

    this.els = {};
  }

  bindDOM() {
    if (this.els.stage) return;
    this.els = {
      video: document.getElementById("gaze-webcam"),
      stage: document.getElementById("gaze-stage"),
      stageWrap: document.querySelector(".gaze-stage-wrap"),
      startBtn: document.getElementById("gaze-start-btn"),
      stopBtn: document.getElementById("gaze-stop-btn"),
      calBtn: document.getElementById("gaze-cal-btn"),
      resetCalBtn: document.getElementById("gaze-reset-btn"),
      modeBtn: document.getElementById("gaze-mode-btn"),
      statusPill: document.getElementById("gaze-status-pill"),
      epBadge: document.getElementById("gaze-ep-badge"),
      fpsVal: document.getElementById("gaze-fps-val"),
      inferVal: document.getElementById("gaze-infer-val"),
      uvVal: document.getElementById("gaze-uv-val"),
      poseVal: document.getElementById("gaze-pose-val"),
      earVal: document.getElementById("gaze-ear-val"),
      calVal: document.getElementById("gaze-cal-val"),
      cropLeft: document.getElementById("gaze-crop-left"),
      cropRight: document.getElementById("gaze-crop-right"),
      cropLeftCtx: document.getElementById("gaze-crop-left")?.getContext("2d"),
      cropRightCtx: document.getElementById("gaze-crop-right")?.getContext("2d"),
      calOverlay: document.getElementById("gaze-cal-overlay"),
      calDot: document.getElementById("gaze-cal-dot"),
      calRing: document.getElementById("gaze-cal-ring"),
      calProgress: document.getElementById("gaze-cal-progress"),
      calAbortBtn: document.getElementById("gaze-cal-abort"),
      cursor: document.getElementById("gaze-cursor"),
      cursorRing: document.getElementById("gaze-cursor-ring"),
      targetLog: document.getElementById("gaze-target-log"),
      targetBtns: Array.from(document.querySelectorAll("[data-gaze-target]")),
    };

    this.els.startBtn?.addEventListener("click", () => this.startCamera());
    this.els.stopBtn?.addEventListener("click", () => this.stopCamera(true));
    this.els.calBtn?.addEventListener("click", () => this.startCalibration());
    this.els.resetCalBtn?.addEventListener("click", () => this.resetCalibration());
    this.els.calAbortBtn?.addEventListener("click", () => this.abortCalibration());
    this.els.modeBtn?.addEventListener("click", () => this.cycleClickMode());

    for (const btn of this.els.targetBtns) {
      btn.addEventListener("click", () => this.handleTargetActivation(btn));
    }

    this.updateModeButton();
    this.fitPreview();
  }

  async ensureInitialized() {
    this.bindDOM();
    if (this.initialized) return;
    if (this.initializing) return this.initializing;

    this.initializing = (async () => {
      try {
        this.setStatus("Loading Pupil ONNX…", "loading");
        const modelUrl = this.resolveAssetUrl(PUPIL_MODEL_URL);
        try {
          if (!navigator.gpu) throw new Error("No WebGPU");
          this.session = await this.ort.InferenceSession.create(modelUrl, {
            executionProviders: ["webgpu"],
            graphOptimizationLevel: "all",
          });
          this.activeEP = "WebGPU";
        } catch {
          this.session = await this.ort.InferenceSession.create(modelUrl, {
            executionProviders: ["wasm"],
            graphOptimizationLevel: "all",
          });
          this.activeEP = "WASM";
        }

        if (!this.detector.landmarker) {
          this.setStatus("Loading FaceLandmarker…", "loading");
          await this.detector.init();
        }

        const dummy = new this.ort.Tensor("float32", new Float32Array(2 * PUPIL_W * PUPIL_H), [2, 1, PUPIL_H, PUPIL_W]);
        await this.session.run({ [this.session.inputNames[0]]: dummy });
        dummy.dispose?.();

        if (this.els.epBadge) this.els.epBadge.textContent = `${this.activeEP} · 25k`;
        this.initialized = true;
        this.setStatus("Ready · Start Camera", "ready");
        if (this.els.startBtn) this.els.startBtn.disabled = false;
      } catch (err) {
        console.error("Gaze init failed:", err);
        this.setStatus(`Load error: ${err.message}`, "error");
      } finally {
        this.initializing = null;
      }
    })();

    return this.initializing;
  }

  setStatus(text, tone = "idle") {
    if (!this.els.statusPill) return;
    this.els.statusPill.textContent = text;
    this.els.statusPill.dataset.tone = tone;
  }

  cycleClickMode() {
    const order = ["dwell", "blink", "both"];
    const nextIdx = (order.indexOf(this.clickMode) + 1) % order.length;
    this.clickMode = order[nextIdx];
    this.updateModeButton();
  }

  updateModeButton() {
    if (!this.els.modeBtn) return;
    const labels = {
      dwell: "Click: Dwell 0.8s",
      blink: "Click: Blink",
      both: "Click: Dwell + Blink",
    };
    this.els.modeBtn.textContent = labels[this.clickMode];
  }

  fitPreview() {
    const wrap = this.els.stageWrap;
    const canvas = this.els.stage;
    if (!wrap || !canvas) return;
    const rect = wrap.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(320, Math.round(rect.width * dpr));
    const h = Math.max(200, Math.round(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    if (!this.streaming) {
      this.drawIdleStage();
    }
  }

  drawIdleStage() {
    const canvas = this.els.stage;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#52525b";
    ctx.font = `500 ${Math.max(13, Math.round(canvas.height * 0.04))}px ui-sans-serif, system-ui, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Start Camera -> Run 9-Pt Calibration", canvas.width * 0.5, canvas.height * 0.5);
  }

  async startCamera() {
    await this.ensureInitialized();
    if (!this.initialized || !navigator.mediaDevices?.getUserMedia) return;
    this.onBeforeStartCamera?.();

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: "user",
          width: { ideal: 640 },
          height: { ideal: 480 },
        },
        audio: false,
      });
      this.els.video.srcObject = stream;
      await this.els.video.play();

      this.streaming = true;
      this.detector.reset();
      this.filterX = new OneEuroFilter(1.1, 0.045);
      this.filterY = new OneEuroFilter(1.1, 0.045);
      this.pupilUFilter = new OneEuroFilter(2.2, 0.08);
      this.pupilVFilter = new OneEuroFilter(2.2, 0.08);

      if (this.els.startBtn) this.els.startBtn.disabled = true;
      if (this.els.stopBtn) this.els.stopBtn.disabled = false;
      if (this.els.calBtn) this.els.calBtn.disabled = false;
      this.setStatus(this.calState === "calibrated" ? "Gaze Active" : "Camera On · Uncalibrated", "active");
      this.fitPreview();
      this.lastFrameTs = performance.now();
      this.rafId = requestAnimationFrame((ts) => this.processFrame(ts));
    } catch (err) {
      this.setStatus(`Camera denied: ${err.message}`, "error");
    }
  }

  stopCamera(restoreUI = true) {
    this.streaming = false;
    if (this.rafId) cancelAnimationFrame(this.rafId);
    this.rafId = null;
    if (this.calState === "calibrating") {
      this.abortCalibration();
    }
    const stream = this.els.video?.srcObject;
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      this.els.video.srcObject = null;
    }
    this.hideCursor();
    if (restoreUI) {
      if (this.els.startBtn) this.els.startBtn.disabled = !this.initialized;
      if (this.els.stopBtn) this.els.stopBtn.disabled = true;
      if (this.els.calBtn) this.els.calBtn.disabled = true;
      if (this.els.fpsVal) this.els.fpsVal.textContent = "--";
      if (this.els.inferVal) this.els.inferVal.textContent = "--";
      if (this.els.uvVal) this.els.uvVal.textContent = "--";
      if (this.els.poseVal) this.els.poseVal.textContent = "--";
      if (this.els.earVal) this.els.earVal.textContent = "--";
      this.setStatus(this.initialized ? "Ready · Start Camera" : "Idle", "ready");
      this.drawIdleStage();
    }
  }

  startCalibration() {
    if (!this.streaming) return;
    this.calState = "calibrating";
    this.calIdx = 0;
    this.calSamples = [];
    this.calPointStart = performance.now();
    this.weightsX = null;
    this.weightsY = null;
    this.hideCursor();
    this.els.calOverlay?.classList.remove("hidden");
    this.updateCalibrationDot(0);
    this.setStatus("Calibrating (1/9)…", "cal");
  }

  abortCalibration() {
    if (this.calState === "calibrating") {
      this.calState = this.weightsX ? "calibrated" : "uncalibrated";
    }
    this.els.calOverlay?.classList.add("hidden");
    if (this.streaming) {
      this.setStatus(this.calState === "calibrated" ? "Gaze Active" : "Camera On · Uncalibrated", "active");
    }
  }

  resetCalibration() {
    this.weightsX = null;
    this.weightsY = null;
    this.calSamples = [];
    this.calFitError = null;
    this.calState = "uncalibrated";
    this.els.calOverlay?.classList.add("hidden");
    this.hideCursor();
    if (this.els.calVal) this.els.calVal.textContent = "None";
    if (this.els.resetCalBtn) this.els.resetCalBtn.disabled = true;
    if (this.streaming) {
      this.setStatus("Camera On · Uncalibrated", "active");
    }
  }

  updateCalibrationDot(progress) {
    if (!this.els.calDot || !this.els.calOverlay) return;
    const [nx, ny] = CALIBRATION_GRID[this.calIdx];
    this.els.calDot.style.left = `${(nx * 100).toFixed(1)}%`;
    this.els.calDot.style.top = `${(ny * 100).toFixed(1)}%`;
    if (this.els.calProgress) {
      this.els.calProgress.textContent = `Look steadily at dot ${this.calIdx + 1} / ${CALIBRATION_GRID.length}`;
    }
    if (this.els.calRing) {
      const circ = 2 * Math.PI * 18;
      this.els.calRing.style.strokeDasharray = `${circ.toFixed(1)}`;
      this.els.calRing.style.strokeDashoffset = `${(circ * (1 - Math.min(1, Math.max(0, progress)))).toFixed(1)}`;
    }
  }

  finishCalibration() {
    this.els.calOverlay?.classList.add("hidden");
    if (this.calSamples.length < 18) {
      this.calState = "uncalibrated";
      this.setStatus("Calibration failed — retry", "error");
      return;
    }

    this.weightsX = solveRidge(this.calSamples, "tx", 0.015);
    this.weightsY = solveRidge(this.calSamples, "ty", 0.015);

    let errSum = 0;
    for (const s of this.calSamples) {
      const px = evalRidge(this.weightsX, s.u, s.v, s.pose);
      const py = evalRidge(this.weightsY, s.u, s.v, s.pose);
      errSum += Math.hypot(px - s.tx, py - s.ty);
    }
    this.calFitError = (errSum / this.calSamples.length) * 100;
    this.calState = "calibrated";

    if (this.els.calVal) {
      this.els.calVal.textContent = `±${this.calFitError.toFixed(1)}%`;
    }
    if (this.els.resetCalBtn) {
      this.els.resetCalBtn.disabled = false;
    }
    this.setStatus(`Gaze Active (±${this.calFitError.toFixed(1)}%)`, "active");
  }

  extractCornerCrop(cornerPair, outTensor, offset) {
    let dx = cornerPair.c1.x - cornerPair.c0.x;
    let dy = cornerPair.c1.y - cornerPair.c0.y;
    const span = Math.hypot(dx, dy);
    if (span < 8) return null;
    if (dx < 0) {
      dx = -dx;
      dy = -dy;
    }
    const ux = dx / span;
    const uy = dy / span;
    const vx = -uy;
    const vy = ux;

    // Must match src/pupil/make_manifest.py & dataset.py canonical scale (1.25 * span)
    const cropW = 1.25 * span;
    const cropH = 0.5 * cropW;
    const mx = 0.5 * (cornerPair.c0.x + cornerPair.c1.x);
    const my = 0.5 * (cornerPair.c0.y + cornerPair.c1.y);
    const cx = mx + 0.04 * cropH * vx;
    const cy = my + 0.04 * cropH * vy;

    const ctx = this.cropCtx;
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, PUPIL_W, PUPIL_H);
    ctx.translate(PUPIL_W * 0.5, PUPIL_H * 0.5);
    ctx.scale(PUPIL_W / cropW, PUPIL_H / cropH);
    ctx.rotate(-Math.atan2(uy, ux));
    ctx.translate(-cx, -cy);
    ctx.drawImage(this.workCanvas, 0, 0);
    ctx.restore();

    const imgData = ctx.getImageData(0, 0, PUPIL_W, PUPIL_H);
    const rgba = imgData.data;
    for (let i = 0; i < PUPIL_W * PUPIL_H; i += 1) {
      const r = rgba[i * 4];
      const g = rgba[i * 4 + 1];
      const b = rgba[i * 4 + 2];
      const gray = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;
      outTensor[offset + i] = gray;
    }

    return { cx, cy, cropW, cropH, ux, uy, vx, vy, imgData };
  }

  drawCropThumb(canvas, ctx, imgData, u, v) {
    if (!canvas || !ctx || !imgData) return;
    ctx.putImageData(imgData, 0, 0);
    const px = u * PUPIL_W;
    const py = v * PUPIL_H;
    ctx.save();
    ctx.strokeStyle = "#4ade80";
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(px - 4, py);
    ctx.lineTo(px + 4, py);
    ctx.moveTo(px, py - 4);
    ctx.lineTo(px, py + 4);
    ctx.stroke();
    ctx.restore();
  }

  mapCropToWork(geom, u, v) {
    return {
      x: geom.cx + (u - 0.5) * geom.cropW * geom.ux + (v - 0.5) * geom.cropH * geom.vx,
      y: geom.cy + (u - 0.5) * geom.cropW * geom.uy + (v - 0.5) * geom.cropH * geom.vy,
    };
  }

  drawStageFrame(eyes, geoms, uvs) {
    const canvas = this.els.stage;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const cw = canvas.width;
    const ch = canvas.height;
    const ww = this.workCanvas.width;
    const wh = this.workCanvas.height;

    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, cw, ch);

    const scale = Math.min(cw / ww, ch / wh);
    const dw = ww * scale;
    const dh = wh * scale;
    const ox = (cw - dw) * 0.5;
    const oy = (ch - dh) * 0.5;

    ctx.drawImage(this.workCanvas, ox, oy, dw, dh);

    if (!eyes || !geoms || !uvs) return;

    const toStage = (pt) => ({
      x: ox + pt.x * scale,
      y: oy + pt.y * scale,
    });

    for (let i = 0; i < 2; i += 1) {
      const geom = geoms[i];
      const [u, v] = uvs[i];
      if (!geom) continue;

      // Draw rotated 2:1 corner-aligned eye crop box
      const hw = 0.5 * geom.cropW;
      const hh = 0.5 * geom.cropH;
      const corners = [
        { x: geom.cx - hw * geom.ux - hh * geom.vx, y: geom.cy - hw * geom.uy - hh * geom.vy },
        { x: geom.cx + hw * geom.ux - hh * geom.vx, y: geom.cy + hw * geom.uy - hh * geom.vy },
        { x: geom.cx + hw * geom.ux + hh * geom.vx, y: geom.cy + hw * geom.uy + hh * geom.vy },
        { x: geom.cx - hw * geom.ux + hh * geom.vx, y: geom.cy - hw * geom.uy + hh * geom.vy },
      ].map(toStage);

      ctx.save();
      ctx.strokeStyle = "rgba(255, 255, 255, 0.55)";
      ctx.lineWidth = Math.max(1.2, cw * 0.0022);
      ctx.beginPath();
      ctx.moveTo(corners[0].x, corners[0].y);
      for (let k = 1; k < 4; k += 1) ctx.lineTo(corners[k].x, corners[k].y);
      ctx.closePath();
      ctx.stroke();

      const pStage = toStage(this.mapCropToWork(geom, u, v));
      const r = Math.max(4, cw * 0.008);
      ctx.strokeStyle = "#4ade80";
      ctx.fillStyle = "#4ade80";
      ctx.lineWidth = Math.max(1.5, cw * 0.003);
      ctx.beginPath();
      ctx.arc(pStage.x, pStage.y, r, 0, Math.PI * 2);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(pStage.x, pStage.y, r * 0.32, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }

  updateCursorUI(nx, ny, now, ear) {
    if (!this.els.cursor) return;
    const px = Math.max(16, Math.min(window.innerWidth - 16, nx * window.innerWidth));
    const py = Math.max(16, Math.min(window.innerHeight - 16, ny * window.innerHeight));
    const tSec = now / 1000.0;

    // Freeze cursor briefly while eyelid is closed so blink clicks stay on target
    if (ear >= BLINK_EAR_THRESHOLD || !this.hasCursor) {
      this.cursorX = this.filterX.filter(px, tSec);
      this.cursorY = this.filterY.filter(py, tSec);
      this.hasCursor = true;
    }

    this.els.cursor.classList.remove("hidden");
    this.els.cursor.style.transform = `translate3d(${this.cursorX.toFixed(1)}px, ${this.cursorY.toFixed(1)}px, 0)`;

    const target = this.findInteractiveTarget(this.cursorX, this.cursorY);
    for (const btn of this.els.targetBtns) {
      btn.classList.toggle("gaze-hover", btn === target);
    }

    // Blink detection
    let blinkFired = false;
    if (ear < BLINK_EAR_THRESHOLD) {
      this.blinkFrames += 1;
      if (this.blinkFrames === BLINK_CONSEC_FRAMES && (this.clickMode === "blink" || this.clickMode === "both")) {
        if (now - this.lastClickTs > BLINK_COOLDOWN_MS) {
          blinkFired = true;
          this.lastClickTs = now;
        }
      }
    } else {
      this.blinkFrames = 0;
    }

    if (blinkFired && target) {
      this.triggerGazeClick(target, "Blink");
      this.dwellTarget = null;
      this.setCursorRingProgress(0);
      return;
    }

    // Dwell detection
    if (this.clickMode === "dwell" || this.clickMode === "both") {
      if (target) {
        if (this.dwellTarget !== target) {
          this.dwellTarget = target;
          this.dwellStart = now;
        }
        const progress = Math.min(1, (now - this.dwellStart) / DWELL_MS);
        this.setCursorRingProgress(progress);
        if (progress >= 1 && now - this.lastClickTs > BLINK_COOLDOWN_MS) {
          this.lastClickTs = now;
          this.dwellStart = now + 250;
          this.triggerGazeClick(target, "Dwell");
        }
      } else {
        this.dwellTarget = null;
        this.setCursorRingProgress(0);
      }
    } else {
      this.setCursorRingProgress(0);
    }
  }

  findInteractiveTarget(x, y) {
    let best = null;
    let bestDist = Infinity;
    for (const btn of this.els.targetBtns) {
      const r = btn.getBoundingClientRect();
      if (r.width === 0 || r.height === 0) continue;
      if (
        x >= r.left - DWELL_RADIUS_PX * 0.35 &&
        x <= r.right + DWELL_RADIUS_PX * 0.35 &&
        y >= r.top - DWELL_RADIUS_PX * 0.35 &&
        y <= r.bottom + DWELL_RADIUS_PX * 0.35
      ) {
        const cx = 0.5 * (r.left + r.right);
        const cy = 0.5 * (r.top + r.bottom);
        const d = Math.hypot(x - cx, y - cy);
        if (d < bestDist) {
          bestDist = d;
          best = btn;
        }
      }
    }
    return best;
  }

  setCursorRingProgress(progress) {
    if (!this.els.cursorRing) return;
    const circ = 2 * Math.PI * 16;
    this.els.cursorRing.style.strokeDasharray = `${circ.toFixed(1)}`;
    this.els.cursorRing.style.strokeDashoffset = `${(circ * (1 - progress)).toFixed(1)}`;
  }

  hideCursor() {
    this.hasCursor = false;
    this.dwellTarget = null;
    this.els.cursor?.classList.add("hidden");
    for (const btn of this.els.targetBtns || []) {
      btn.classList.remove("gaze-hover");
    }
  }

  triggerGazeClick(el, source) {
    el.dataset.lastTrigger = source;
    el.click();
  }

  handleTargetActivation(btn) {
    this.clickCount += 1;
    const source = btn.dataset.lastTrigger || "Manual";
    btn.dataset.lastTrigger = "";
    btn.classList.add("gaze-activated");
    setTimeout(() => btn.classList.remove("gaze-activated"), 350);

    const action = btn.dataset.gazeTarget;
    if (action === "scroll-up") {
      window.scrollBy({ top: -180, behavior: "smooth" });
    } else if (action === "scroll-down") {
      window.scrollBy({ top: 180, behavior: "smooth" });
    }
    if (this.els.targetLog) {
      this.els.targetLog.textContent = `#${this.clickCount} · ${btn.textContent.trim()} (${source})`;
    }
  }

  async processFrame(now) {
    if (!this.streaming) return;
    if (!this.isBusy && this.els.video.readyState >= 2) {
      this.isBusy = true;
      try {
        const vw = this.els.video.videoWidth;
        const vh = this.els.video.videoHeight;
        if (vw > 0 && vh > 0) {
          if (this.workCanvas.width !== vw || this.workCanvas.height !== vh) {
            this.workCanvas.width = vw;
            this.workCanvas.height = vh;
          }
          this.workCtx.save();
          this.workCtx.translate(vw, 0);
          this.workCtx.scale(-1, 1);
          this.workCtx.drawImage(this.els.video, 0, 0, vw, vh);
          this.workCtx.restore();

          const eyes = await this.detector.detectVideo(this.workCanvas, now);
          if (eyes && eyes.corners) {
            const batch = new Float32Array(2 * PUPIL_W * PUPIL_H);
            const geomL = this.extractCornerCrop(eyes.corners.left, batch, 0);
            const geomR = this.extractCornerCrop(eyes.corners.right, batch, PUPIL_W * PUPIL_H);

            if (geomL && geomR) {
              const t0 = performance.now();
              const inputTensor = new this.ort.Tensor("float32", batch, [2, 1, PUPIL_H, PUPIL_W]);
              const outputs = await this.session.run({ [this.session.inputNames[0]]: inputTensor });
              inputTensor.dispose?.();
              const inferMs = performance.now() - t0;

              const outTensor = outputs[this.session.outputNames[0]];
              const data = outTensor.data;
              const uL = data[0];
              const vL = data[1];
              const uR = data[2];
              const vR = data[3];
              outTensor.dispose?.();

              const tSec = now / 1000.0;
              const rawU = 0.5 * (uL + uR);
              const rawV = 0.5 * (vL + vR);
              const smoothU = this.pupilUFilter.filter(rawU, tSec);
              const smoothV = this.pupilVFilter.filter(rawV, tSec);

              this.drawCropThumb(this.els.cropLeft, this.els.cropLeftCtx, geomL.imgData, uL, vL);
              this.drawCropThumb(this.els.cropRight, this.els.cropRightCtx, geomR.imgData, uR, vR);
              this.drawStageFrame(eyes, [geomL, geomR], [[uL, vL], [uR, vR]]);

              if (this.els.inferVal) this.els.inferVal.textContent = inferMs.toFixed(1);
              if (this.els.uvVal) this.els.uvVal.textContent = `${smoothU.toFixed(2)}, ${smoothV.toFixed(2)}`;
              if (this.els.poseVal) {
                const deg = 180 / Math.PI;
                this.els.poseVal.textContent = `${(eyes.headPose.yaw * deg).toFixed(0)}°/${(eyes.headPose.pitch * deg).toFixed(0)}°`;
              }
              if (this.els.earVal) this.els.earVal.textContent = eyes.ear.toFixed(2);

              if (this.calState === "calibrating") {
                const elapsed = now - this.calPointStart;
                const progress = Math.min(1, elapsed / (SETTLE_MS + COLLECT_MS));
                this.updateCalibrationDot(progress);

                if (elapsed >= SETTLE_MS && eyes.ear >= BLINK_EAR_THRESHOLD) {
                  const [tx, ty] = CALIBRATION_GRID[this.calIdx];
                  this.calSamples.push({
                    u: smoothU,
                    v: smoothV,
                    pose: { ...eyes.headPose },
                    tx,
                    ty,
                  });
                }

                if (elapsed >= SETTLE_MS + COLLECT_MS) {
                  this.calIdx += 1;
                  if (this.calIdx >= CALIBRATION_GRID.length) {
                    this.finishCalibration();
                  } else {
                    this.calPointStart = now;
                    this.updateCalibrationDot(0);
                    this.setStatus(`Calibrating (${this.calIdx + 1}/9)…`, "cal");
                  }
                }
              } else if (this.calState === "calibrated" && this.weightsX && this.weightsY) {
                const nx = evalRidge(this.weightsX, smoothU, smoothV, eyes.headPose);
                const ny = evalRidge(this.weightsY, smoothU, smoothV, eyes.headPose);
                this.updateCursorUI(nx, ny, now, eyes.ear);
              }
            } else {
              this.drawStageFrame(null, null, null);
            }
          } else {
            this.drawStageFrame(null, null, null);
            this.hideCursor();
          }

          const dt = Math.max(now - this.lastFrameTs, 1);
          this.lastFrameTs = now;
          this.fps = 0.85 * this.fps + 0.15 * (1000 / dt);
          if (this.els.fpsVal) this.els.fpsVal.textContent = this.fps.toFixed(1);
        }
      } catch (err) {
        console.error("Gaze loop error:", err);
      } finally {
        this.isBusy = false;
      }
    }

    if (this.streaming) {
      this.rafId = requestAnimationFrame((ts) => this.processFrame(ts));
    }
  }
}
