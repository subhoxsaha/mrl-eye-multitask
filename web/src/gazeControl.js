import { OneEuroFilter } from "./eyeDetector.js";

const BLINK_ENTER_PROB = 0.62;
const BLINK_EXIT_PROB = 0.34;
const BLINK_FREEZE_PROB = 0.28;
const BLINK_CONSEC_FRAMES = 2;
const BLINK_COOLDOWN_MS = 750;
const POST_BLINK_FREEZE_MS = 240;
const DWELL_MS = 800;
const DWELL_RADIUS_PX = 56;
const CURSOR_DEADZONE_PX = 3.2;
const STATIC_RECENTER_MS = 2800;
const STATIC_MOVE_THRESH = 0.011;

function closedProbFromLogits(logits, offset, closedIdx) {
  const z0 = logits[offset];
  const z1 = logits[offset + 1];
  const max = z0 > z1 ? z0 : z1;
  const e0 = Math.exp(z0 - max);
  const e1 = Math.exp(z1 - max);
  const p0 = e0 / (e0 + e1 || 1);
  return closedIdx === 0 ? p0 : 1 - p0;
}

export class GazeCursorController {
  constructor({ detector, preprocessor, ort, getEyeSession, onBeforeStartCamera }) {
    this.detector = detector;
    this.preprocessor = preprocessor;
    this.ort = ort;
    this.getEyeSession = getEyeSession;
    this.onBeforeStartCamera = onBeforeStartCamera;

    this.initialized = false;
    this.initializing = null;

    this.streaming = false;
    this.rafId = null;
    this.vfcId = null;
    this.isBusy = false;
    this.lastVideoTime = -1;
    this.fps = 0;
    this.inferEma = 0;
    this.lastFrameTs = 0;

    this.sensitivity = 2.5;
    this.neutral = null; // { noseX, noseY, yaw, pitch }
    this.staticAnchor = null;
    this.staticStartTs = 0;
    this.autoCentering = false;

    this.filterX = new OneEuroFilter(0.65, 0.035);
    this.filterY = new OneEuroFilter(0.65, 0.035);

    this.clickMode = "blink"; // blink | dwell | both
    this.cursorX = window.innerWidth * 0.5;
    this.cursorY = window.innerHeight * 0.5;
    this.hasCursor = false;
    this.cleanCursorRing = [];
    this.blinkActive = false;
    this.wasFrozenByBlink = false;
    this.postBlinkFreezeUntil = 0;

    this.dwellTarget = null;
    this.dwellStart = 0;
    this.blinkFrames = 0;
    this.lastClickTs = 0;
    this.clickCount = 0;
    this.targetRects = [];
    this.lastRectSyncTs = 0;

    this.els = {};
  }

  bindDOM() {
    if (this.els.stage) return;
    this.els = {
      video: document.getElementById("gaze-webcam"),
      stage: document.getElementById("gaze-stage"),
      stageCtx: document.getElementById("gaze-stage")?.getContext("2d"),
      stageWrap: document.querySelector(".gaze-stage-wrap"),
      startBtn: document.getElementById("gaze-start-btn"),
      stopBtn: document.getElementById("gaze-stop-btn"),
      recenterBtn: document.getElementById("gaze-cal-btn"),
      modeBtn: document.getElementById("gaze-mode-btn"),
      sensSlider: document.getElementById("gaze-sens-slider"),
      sensVal: document.getElementById("gaze-sens-val"),
      statusPill: document.getElementById("gaze-status-pill"),
      epBadge: document.getElementById("gaze-ep-badge"),
      fpsVal: document.getElementById("gaze-fps-val"),
      inferVal: document.getElementById("gaze-infer-val"),
      uvVal: document.getElementById("gaze-uv-val"),
      poseVal: document.getElementById("gaze-pose-val"),
      earVal: document.getElementById("gaze-ear-val"),
      cropLeft: document.getElementById("gaze-crop-left"),
      cropRight: document.getElementById("gaze-crop-right"),
      cursor: document.getElementById("gaze-cursor"),
      cursorRing: document.getElementById("gaze-cursor-ring"),
      targetLog: document.getElementById("gaze-target-log"),
      targetBtns: Array.from(document.querySelectorAll("[data-gaze-target]")),
    };

    this.els.startBtn?.addEventListener("click", () => this.startCamera());
    this.els.stopBtn?.addEventListener("click", () => this.stopCamera(true));
    this.els.recenterBtn?.addEventListener("click", () => this.recenterNeutral());
    this.els.modeBtn?.addEventListener("click", () => this.cycleClickMode());
    this.els.sensSlider?.addEventListener("input", (e) => {
      this.sensitivity = parseFloat(e.target.value) || 2.5;
      if (this.els.sensVal) this.els.sensVal.textContent = `${this.sensitivity.toFixed(1)}×`;
    });

    for (const btn of this.els.targetBtns) {
      btn.addEventListener("click", () => this.handleTargetActivation(btn));
    }

    if (typeof ResizeObserver !== "undefined" && this.els.stageWrap) {
      const ro = new ResizeObserver(() => this.fitPreview());
      ro.observe(this.els.stageWrap);
    }

    this.updateModeButton();
    this.fitPreview();
  }

  async ensureInitialized() {
    this.bindDOM();
    if (this.initialized) {
      this.syncModelBadge();
      return;
    }
    if (this.initializing) return this.initializing;

    this.initializing = (async () => {
      try {
        if (!this.detector.landmarker) {
          this.setStatus("Loading FaceLandmarker…", "loading");
          await this.detector.init();
        }
        this.syncModelBadge();
        this.initialized = true;
        this.setStatus("Ready · Start Mouse", "ready");
        if (this.els.startBtn) this.els.startBtn.disabled = false;
      } catch (err) {
        console.error("Head Mouse init failed:", err);
        this.setStatus(`Load error: ${err.message}`, "error");
      } finally {
        this.initializing = null;
      }
    })();

    return this.initializing;
  }

  syncModelBadge() {
    const eyeCtx = this.getEyeSession?.();
    if (!this.els.epBadge) return;
    if (eyeCtx?.session) {
      this.els.epBadge.textContent = `${eyeCtx.activeEP} · ${eyeCtx.activeModelId || "eye_state"}`;
    } else {
      this.els.epBadge.textContent = "Loading Blink Model…";
    }
  }

  setStatus(text, tone = "idle") {
    if (!this.els.statusPill) return;
    this.els.statusPill.textContent = text;
    this.els.statusPill.dataset.tone = tone;
  }

  recenterNeutral() {
    this.neutral = null;
    this.staticAnchor = null;
    this.autoCentering = false;
    this.cleanCursorRing = [];
    this.filterX = new OneEuroFilter(0.65, 0.035);
    this.filterY = new OneEuroFilter(0.65, 0.035);
    if (this.streaming) {
      this.setStatus("Centered · Move Head", "active");
    }
  }

  cycleClickMode() {
    const order = ["blink", "dwell", "both"];
    const nextIdx = (order.indexOf(this.clickMode) + 1) % order.length;
    this.clickMode = order[nextIdx];
    this.updateModeButton();
  }

  updateModeButton() {
    if (!this.els.modeBtn) return;
    const labels = {
      blink: "Click: Blink (Tiny Net)",
      dwell: "Click: Dwell 0.8s",
      both: "Click: Blink + Dwell",
    };
    this.els.modeBtn.textContent = labels[this.clickMode];
  }

  fitPreview() {
    const wrap = this.els.stageWrap;
    const canvas = this.els.stage;
    if (!wrap || !canvas || !canvas.width || !canvas.height) return;
    wrap.style.setProperty("--cam-ar", `${canvas.width} / ${canvas.height}`);
    const cw = wrap.clientWidth;
    const ch = wrap.clientHeight;
    if (cw <= 0 || ch <= 0) return;
    const scale = Math.min(cw / canvas.width, ch / canvas.height);
    canvas.style.width = `${Math.max(1, Math.floor(canvas.width * scale))}px`;
    canvas.style.height = `${Math.max(1, Math.floor(canvas.height * scale))}px`;
    this.lastRectSyncTs = 0;
    if (!this.streaming) {
      this.drawIdleStage();
    }
  }

  drawIdleStage() {
    const canvas = this.els.stage;
    const ctx = this.els.stageCtx;
    if (!canvas || !ctx) return;
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#52525b";
    ctx.font = `500 ${Math.max(13, Math.round(canvas.height * 0.04))}px ui-sans-serif, system-ui, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Start Mouse -> Move Face / Head · Blink to Click", canvas.width * 0.5, canvas.height * 0.5);
  }

  scheduleNextTick() {
    if (!this.streaming) return;
    const video = this.els.video;
    if (video && typeof video.requestVideoFrameCallback === "function") {
      this.vfcId = video.requestVideoFrameCallback((now) => this.onVideoFrame(now));
    } else {
      this.rafId = requestAnimationFrame((now) => this.onVideoFrame(now));
    }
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
          frameRate: { ideal: 30, max: 60 },
        },
        audio: false,
      });
      this.els.video.srcObject = stream;
      await this.els.video.play();

      this.streaming = true;
      this.lastVideoTime = -1;
      this.lastFrameTs = 0;
      this.fps = 0;
      this.inferEma = 0;
      this.neutral = null;
      this.staticAnchor = null;
      this.autoCentering = false;
      this.cleanCursorRing = [];
      this.blinkActive = false;
      this.wasFrozenByBlink = false;
      this.postBlinkFreezeUntil = 0;
      this.blinkFrames = 0;
      this.detector.reset();
      this.filterX = new OneEuroFilter(0.65, 0.035);
      this.filterY = new OneEuroFilter(0.65, 0.035);
      this.syncModelBadge();

      if (this.els.startBtn) this.els.startBtn.disabled = true;
      if (this.els.stopBtn) this.els.stopBtn.disabled = false;
      if (this.els.recenterBtn) this.els.recenterBtn.disabled = false;
      this.setStatus("Head Mouse Active", "active");
      this.scheduleNextTick();
    } catch (err) {
      this.setStatus(`Camera denied: ${err.message}`, "error");
    }
  }

  stopCamera(restoreUI = true) {
    this.streaming = false;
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
    this.hideCursor();
    if (restoreUI) {
      if (this.els.startBtn) this.els.startBtn.disabled = !this.initialized;
      if (this.els.stopBtn) this.els.stopBtn.disabled = true;
      if (this.els.recenterBtn) this.els.recenterBtn.disabled = true;
      if (this.els.fpsVal) this.els.fpsVal.textContent = "--";
      if (this.els.inferVal) this.els.inferVal.textContent = "--";
      if (this.els.uvVal) this.els.uvVal.textContent = "--";
      if (this.els.poseVal) this.els.poseVal.textContent = "--";
      if (this.els.earVal) this.els.earVal.textContent = "--";
      this.setStatus(this.initialized ? "Ready · Start Mouse" : "Idle", "ready");
      this.drawIdleStage();
    }
  }

  drawStageFrame(video, vw, vh, dispBoxes, facePt, neutralPt, isClosed) {
    const ctx = this.els.stageCtx;
    if (!ctx) return;

    ctx.save();
    ctx.translate(vw, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(video, 0, 0, vw, vh);
    ctx.restore();

    if (neutralPt && facePt) {
      const nx = neutralPt.noseX * vw;
      const ny = neutralPt.noseY * vh;
      const fx = facePt.noseX * vw;
      const fy = facePt.noseY * vh;
      ctx.save();
      ctx.strokeStyle = "rgba(255, 255, 255, 0.35)";
      ctx.lineWidth = Math.max(1.2, vw * 0.0022);
      ctx.beginPath();
      ctx.arc(nx, ny, Math.max(8, vw * 0.018), 0, Math.PI * 2);
      ctx.stroke();

      ctx.strokeStyle = "rgba(74, 222, 128, 0.7)";
      ctx.beginPath();
      ctx.moveTo(nx, ny);
      ctx.lineTo(fx, fy);
      ctx.stroke();

      ctx.fillStyle = "#4ade80";
      ctx.beginPath();
      ctx.arc(fx, fy, Math.max(4, vw * 0.009), 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    if (dispBoxes) {
      const color = isClosed ? "#ff9436" : "#4ade80";
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(1.5, vw * 0.0028);
      for (const r of dispBoxes) {
        ctx.strokeRect(r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1);
      }
      ctx.restore();
    }
  }

  refreshTargetRects(now) {
    if (now - this.lastRectSyncTs < 500 && this.targetRects.length > 0) return;
    this.lastRectSyncTs = now;
    this.targetRects = this.els.targetBtns.map((btn) => ({
      btn,
      rect: btn.getBoundingClientRect(),
    }));
  }

  updateCursorUI(nx, ny, now, blinkState) {
    if (!this.els.cursor) return;
    const px = Math.max(16, Math.min(window.innerWidth - 16, nx * window.innerWidth));
    const py = Math.max(16, Math.min(window.innerHeight - 16, ny * window.innerHeight));
    const tSec = now / 1000.0;

    const closedConf = blinkState?.closedConf ?? 0;
    const isClosed = Boolean(blinkState?.isClosed);

    // Freeze cursor before full eyelid closure (~100ms rollback) through post-blink settle
    const blinkSuspicious = isClosed || closedConf >= BLINK_FREEZE_PROB;
    if (blinkSuspicious) {
      if (!this.wasFrozenByBlink && this.cleanCursorRing.length > 0) {
        const snap = this.cleanCursorRing[0];
        this.cursorX = snap.x;
        this.cursorY = snap.y;
      }
      this.wasFrozenByBlink = true;
      if (isClosed) {
        this.postBlinkFreezeUntil = Math.max(this.postBlinkFreezeUntil, now + POST_BLINK_FREEZE_MS);
      }
    }

    const isFrozen = blinkSuspicious || now < this.postBlinkFreezeUntil;
    if (!isFrozen || !this.hasCursor) {
      if (this.wasFrozenByBlink) {
        // Re-seed filter smoothly at locked position so eyes-open rebound never snaps cursor
        this.filterX = new OneEuroFilter(0.65, 0.035);
        this.filterY = new OneEuroFilter(0.65, 0.035);
        this.filterX.filter(this.cursorX, tSec);
        this.filterY.filter(this.cursorY, tSec);
        this.wasFrozenByBlink = false;
      } else {
        const fx = this.filterX.filter(px, tSec);
        const fy = this.filterY.filter(py, tSec);
        if (!this.hasCursor || Math.hypot(fx - this.cursorX, fy - this.cursorY) > CURSOR_DEADZONE_PX) {
          this.cursorX = fx;
          this.cursorY = fy;
        }
      }
      this.hasCursor = true;

      if (closedConf < BLINK_FREEZE_PROB) {
        this.cleanCursorRing.push({ x: this.cursorX, y: this.cursorY });
        if (this.cleanCursorRing.length > 4) this.cleanCursorRing.shift();
      }
    }

    this.els.cursor.classList.remove("hidden");
    this.els.cursor.classList.toggle("is-blinking", isClosed);
    this.els.cursor.style.transform = `translate3d(${this.cursorX.toFixed(1)}px, ${this.cursorY.toFixed(1)}px, 0)`;

    this.refreshTargetRects(now);
    const target = this.findInteractiveTarget(this.cursorX, this.cursorY);
    for (const btn of this.els.targetBtns) {
      btn.classList.toggle("gaze-hover", btn === target);
    }

    let blinkFired = false;
    if (isClosed) {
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
      this.postBlinkFreezeUntil = Math.max(this.postBlinkFreezeUntil, now + 280);
      this.triggerGazeClick(target, "Blink");
      this.dwellTarget = null;
      this.setCursorRingProgress(0);
      return;
    }

    if (this.clickMode === "dwell" || this.clickMode === "both") {
      if (target && !isFrozen) {
        if (this.dwellTarget !== target) {
          this.dwellTarget = target;
          this.dwellStart = now;
        }
        const progress = Math.min(1, (now - this.dwellStart) / DWELL_MS);
        this.setCursorRingProgress(progress);
        if (progress >= 1 && now - this.lastClickTs > BLINK_COOLDOWN_MS) {
          this.lastClickTs = now;
          this.dwellStart = now + 300;
          this.postBlinkFreezeUntil = Math.max(this.postBlinkFreezeUntil, now + 260);
          this.triggerGazeClick(target, "Dwell");
        }
      } else if (!isFrozen) {
        this.dwellTarget = null;
        this.setCursorRingProgress(0);
      }
    } else {
      this.setCursorRingProgress(isClosed ? 1 : 0);
    }
  }

  findInteractiveTarget(x, y) {
    let best = null;
    let bestDist = Infinity;
    const pad = DWELL_RADIUS_PX * 0.35;
    for (const { btn, rect } of this.targetRects) {
      if (rect.width === 0 || rect.height === 0) continue;
      if (x >= rect.left - pad && x <= rect.right + pad && y >= rect.top - pad && y <= rect.bottom + pad) {
        const cx = 0.5 * (rect.left + rect.right);
        const cy = 0.5 * (rect.top + rect.bottom);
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
      this.lastRectSyncTs = 0;
    } else if (action === "scroll-down") {
      window.scrollBy({ top: 180, behavior: "smooth" });
      this.lastRectSyncTs = 0;
    }
    if (this.els.targetLog) {
      this.els.targetLog.textContent = `#${this.clickCount} · ${btn.textContent.trim()} (${source})`;
    }
  }

  async detectBlinkWithTinyModel(video, rawBoxes) {
    const eyeCtx = this.getEyeSession?.();
    const session = eyeCtx?.session;
    if (!session || eyeCtx.sessionBusy) return null;

    const { data, shape } = this.preprocessor.pack(
      video,
      rawBoxes,
      [this.els.cropLeft, this.els.cropRight],
      true,
    );
    const inputName = session.inputNames[0];
    const hasEyeHead = session.outputNames.includes("eye_state");
    if (!hasEyeHead) return null;

    const inputTensor = new this.ort.Tensor("float32", data, shape);
    const t0 = performance.now();
    let outputs = {};
    try {
      outputs = await session.run({ [inputName]: inputTensor });
      const buf = await outputs.eye_state.getData();
      const inferMs = performance.now() - t0;
      this.inferEma = this.inferEma === 0 ? inferMs : 0.2 * inferMs + 0.8 * this.inferEma;

      const rawClosedIdx = Number(eyeCtx.labelMaps?.eye_state?.["0"] ?? 0);
      const lClosed = closedProbFromLogits(buf, 0, rawClosedIdx);
      const rClosed = closedProbFromLogits(buf, 2, rawClosedIdx);
      const closedConf = Math.min(lClosed, rClosed);
      if (this.blinkActive) {
        this.blinkActive = closedConf >= BLINK_EXIT_PROB;
      } else {
        this.blinkActive = closedConf >= BLINK_ENTER_PROB;
      }
      return {
        isClosed: this.blinkActive,
        closedConf,
        lClosed,
        rClosed,
      };
    } finally {
      inputTensor.dispose();
      for (const out of Object.values(outputs)) out?.dispose?.();
    }
  }

  async onVideoFrame(now) {
    if (!this.streaming) return;
    const video = this.els.video;

    if (!this.isBusy && video.readyState >= 2 && video.currentTime !== this.lastVideoTime) {
      this.isBusy = true;
      this.lastVideoTime = video.currentTime;

      try {
        const vw = video.videoWidth;
        const vh = video.videoHeight;
        if (vw > 0 && vh > 0) {
          if (this.els.stage.width !== vw || this.els.stage.height !== vh) {
            this.els.stage.width = vw;
            this.els.stage.height = vh;
            this.fitPreview();
          }

          const eyes = await this.detector.detectVideo(video, now);
          if (eyes && eyes.faceControl) {
            const screenNoseX = 1.0 - eyes.faceControl.noseX;
            const screenNoseY = eyes.faceControl.noseY;
            const yaw = eyes.faceControl.yawRatio;
            const pitch = eyes.faceControl.pitchRatio;

            if (!this.neutral) {
              this.neutral = { noseX: screenNoseX, noseY: screenNoseY, yaw, pitch };
              this.staticAnchor = { ...this.neutral };
              this.staticStartTs = now;
            }

            const rawBoxes = [eyes.right, eyes.left];
            const dispBoxes = rawBoxes.map((r) => ({
              x1: vw - r.x2,
              y1: r.y1,
              x2: vw - r.x1,
              y2: r.y2,
            }));

            let blinkState = await this.detectBlinkWithTinyModel(video, rawBoxes);
            if (!blinkState) {
              const earClosed = (eyes.ear ?? 1) < 0.19;
              this.blinkActive = earClosed;
              blinkState = {
                isClosed: earClosed,
                closedConf: earClosed ? 1.0 : 0.0,
              };
            }

            // Track head stillness and smoothly auto-recenter after ~2.8s static head
            const isBlinkingOrCooling = blinkState.isClosed || blinkState.closedConf >= BLINK_FREEZE_PROB || now < this.postBlinkFreezeUntil;
            if (!isBlinkingOrCooling && this.staticAnchor) {
              const headMove =
                Math.hypot(screenNoseX - this.staticAnchor.noseX, screenNoseY - this.staticAnchor.noseY) +
                0.6 * Math.hypot(yaw - this.staticAnchor.yaw, pitch - this.staticAnchor.pitch);
              if (headMove > STATIC_MOVE_THRESH) {
                this.staticAnchor = { noseX: screenNoseX, noseY: screenNoseY, yaw, pitch };
                this.staticStartTs = now;
                if (this.autoCentering) {
                  this.autoCentering = false;
                  this.setStatus("Head Mouse Active", "active");
                }
              } else if (now - this.staticStartTs >= STATIC_RECENTER_MS) {
                const offCenter =
                  Math.hypot(screenNoseX - this.neutral.noseX, screenNoseY - this.neutral.noseY) +
                  0.6 * Math.hypot(yaw - this.neutral.yaw, pitch - this.neutral.pitch);
                if (offCenter > 0.015) {
                  this.autoCentering = true;
                  const a = 0.085;
                  this.neutral.noseX += a * (screenNoseX - this.neutral.noseX);
                  this.neutral.noseY += a * (screenNoseY - this.neutral.noseY);
                  this.neutral.yaw += a * (yaw - this.neutral.yaw);
                  this.neutral.pitch += a * (pitch - this.neutral.pitch);
                  this.setStatus("Auto-Recentering…", "ready");
                } else {
                  this.neutral = { noseX: screenNoseX, noseY: screenNoseY, yaw, pitch };
                  this.staticStartTs = now;
                  if (this.autoCentering) {
                    this.autoCentering = false;
                    this.setStatus("Auto-Recentered · Ready", "active");
                  }
                }
              }
            } else if (isBlinkingOrCooling) {
              this.staticStartTs += Math.min(60, Math.max(0, now - (this.lastFrameTs || now)));
            }

            const dx = ((screenNoseX - this.neutral.noseX) * 1.35 + (yaw - this.neutral.yaw) * 1.15) * this.sensitivity;
            const dy = ((screenNoseY - this.neutral.noseY) * 1.35 + (pitch - this.neutral.pitch) * 1.30) * this.sensitivity;
            const nx = Math.max(0.01, Math.min(0.99, 0.5 + dx));
            const ny = Math.max(0.01, Math.min(0.99, 0.5 + dy));

            this.drawStageFrame(
              video,
              vw,
              vh,
              dispBoxes,
              { noseX: screenNoseX, noseY: screenNoseY },
              this.neutral,
              blinkState.isClosed,
            );
            this.updateCursorUI(nx, ny, now, blinkState);

            if (this.els.inferVal) this.els.inferVal.textContent = this.inferEma.toFixed(1);
            if (this.els.uvVal) this.els.uvVal.textContent = `${screenNoseX.toFixed(2)}, ${screenNoseY.toFixed(2)}`;
            if (this.els.poseVal) {
              this.els.poseVal.textContent = `${((yaw - this.neutral.yaw) * 100).toFixed(0)} / ${((pitch - this.neutral.pitch) * 100).toFixed(0)}`;
            }
            if (this.els.earVal) {
              this.els.earVal.textContent = blinkState.isClosed
                ? `BLINK (${(blinkState.closedConf * 100).toFixed(0)}%)`
                : `OPEN (${((1 - blinkState.closedConf) * 100).toFixed(0)}%)`;
            }
          } else {
            this.drawStageFrame(video, vw, vh, null, null, null, false);
            this.hideCursor();
          }

          if (this.lastFrameTs > 0) {
            const dt = Math.max(now - this.lastFrameTs, 1);
            const inst = 1000 / dt;
            this.fps = this.fps === 0 ? inst : 0.15 * inst + 0.85 * this.fps;
            if (this.els.fpsVal) this.els.fpsVal.textContent = this.fps.toFixed(1);
          }
          this.lastFrameTs = now;
        }
      } catch (err) {
        console.error("Head mouse loop error:", err);
      } finally {
        this.isBusy = false;
      }
    }

    this.scheduleNextTick();
  }
}
