import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";

const MEDIAPIPE_WASM_CDN =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm";
const DEFAULT_LANDMARKER_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

function resolveAssetUrl(relPath) {
  if (/^https?:\/\//i.test(relPath)) return relPath;
  const base = new URL(import.meta.env.BASE_URL || "./", window.location.href);
  return new URL(relPath.replace(/^\//, ""), base).href;
}

function getLandmarkerModelUrl() {
  const override = import.meta.env.VITE_FACE_LANDMARKER_URL;
  return override ? resolveAssetUrl(override) : DEFAULT_LANDMARKER_URL;
}

// MediaPipe Face Mesh landmark indices for eye contours & corners
const EYE_LANDMARKS = {
  A: {
    corners: [33, 133],
    lidPairs: [
      [160, 144],
      [159, 145],
      [158, 153],
    ],
    contour: [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
  },
  B: {
    corners: [362, 263],
    lidPairs: [
      [387, 373],
      [386, 374],
      [385, 380],
    ],
    contour: [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398],
  },
};

class LowPass {
  constructor() {
    this.y = null;
  }
  apply(x, alpha) {
    if (this.y === null) {
      this.y = x;
    } else {
      this.y = alpha * x + (1 - alpha) * this.y;
    }
    return this.y;
  }
}

export class OneEuroFilter {
  constructor(minCutoff = 1.1, beta = 0.035, dCutoff = 1.0) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this.xFilt = new LowPass();
    this.dxFilt = new LowPass();
    this.lastT = null;
  }

  static alpha(cutoff, dt) {
    const tau = 1 / (2 * Math.PI * Math.max(cutoff, 1e-4));
    return 1 / (1 + tau / Math.max(dt, 1e-4));
  }

  filter(x, tSec) {
    if (this.lastT === null) {
      this.lastT = tSec;
      this.dxFilt.apply(0, 1);
      return this.xFilt.apply(x, 1);
    }
    const dt = Math.max(tSec - this.lastT, 1e-3);
    this.lastT = tSec;
    const dx = (x - this.xFilt.y) / dt;
    const edx = this.dxFilt.apply(dx, OneEuroFilter.alpha(this.dCutoff, dt));
    const cutoff = this.minCutoff + this.beta * Math.abs(edx);
    return this.xFilt.apply(x, OneEuroFilter.alpha(cutoff, dt));
  }
}

class EyeBoxSmoother {
  constructor() {
    this.reset();
  }
  reset() {
    this.cx = new OneEuroFilter(1.2, 0.04);
    this.cy = new OneEuroFilter(1.2, 0.04);
    this.size = new OneEuroFilter(0.35, 0.01);
  }
  update(cx, cy, size, tSec) {
    return {
      cx: this.cx.filter(cx, tSec),
      cy: this.cy.filter(cy, tSec),
      size: this.size.filter(size, tSec),
    };
  }
}

function squareFromLandmarks(landmarks, spec, width, height) {
  const c0 = landmarks[spec.corners[0]];
  const c1 = landmarks[spec.corners[1]];
  const c0x = c0.x * width;
  const c0y = c0.y * height;
  const c1x = c1.x * width;
  const c1y = c1.y * height;
  const span = Math.hypot(c1x - c0x, c1y - c0y);

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const idx of spec.contour) {
    const px = landmarks[idx].x * width;
    const py = landmarks[idx].y * height;
    if (px < minX) minX = px;
    if (px > maxX) maxX = px;
    if (py < minY) minY = py;
    if (py > maxY) maxY = py;
  }

  // Anchor center to eye corners horizontally and blend with lid midpoint vertically
  // so boxes stay centered on the eye even during full blinks
  const cornerMidX = 0.5 * (c0x + c1x);
  const cornerMidY = 0.5 * (c0y + c1y);
  const contourMidX = 0.5 * (minX + maxX);
  const contourMidY = 0.5 * (minY + maxY);
  const cx = 0.65 * cornerMidX + 0.35 * contourMidX;
  const cy = 0.60 * cornerMidY + 0.40 * contourMidY;

  // Keep balanced margin around brow/cheek so eye crops are not over-cropped
  const size = Math.max(32, span * 1.80, (maxX - minX) * 1.65, (maxY - minY) * 2.35);

  let lidSum = 0;
  for (const [upIdx, loIdx] of spec.lidPairs) {
    const up = landmarks[upIdx];
    const lo = landmarks[loIdx];
    lidSum += Math.hypot((up.x - lo.x) * width, (up.y - lo.y) * height);
  }
  const ear = span > 1 ? lidSum / spec.lidPairs.length / span : 0;

  return {
    cx,
    cy,
    size,
    c0: { x: c0x, y: c0y },
    c1: { x: c1x, y: c1y },
    span,
    ear,
  };
}

function extractFaceControl(lm) {
  const noseTip = lm[1];
  const noseBridge = lm[168];
  const outerA = lm[33];
  const outerB = lm[263];
  const eyeMidX = 0.5 * (outerA.x + outerB.x);
  const eyeMidY = 0.5 * (outerA.y + outerB.y);
  const interOcular = Math.max(Math.hypot(outerB.x - outerA.x, outerB.y - outerA.y), 1e-4);
  // Blend nose tip with rigid nasal bridge (lm[168]) to stay immune to eyelid/blink tremor
  const faceX = 0.55 * noseTip.x + 0.45 * noseBridge.x;
  const faceY = 0.55 * noseTip.y + 0.45 * noseBridge.y;
  return {
    noseX: faceX,
    noseY: faceY,
    yawRatio: (eyeMidX - noseTip.x) / interOcular,
    pitchRatio: (faceY - eyeMidY) / interOcular,
  };
}

function toClampedRect(cx, cy, size, width, height) {
  const half = size * 0.5;
  const x1 = Math.max(0, Math.round(cx - half));
  const y1 = Math.max(0, Math.round(cy - half));
  const x2 = Math.min(width, Math.round(cx + half));
  const y2 = Math.min(height, Math.round(cy + half));
  return { x1, y1, x2, y2 };
}

export class BrowserEyeDetector {
  constructor() {
    this.landmarker = null;
    this.mode = "VIDEO";
    this.missedFrames = 0;
    this.lastTimestampMs = -1;
    this.smoothers = {
      left: new EyeBoxSmoother(),
      right: new EyeBoxSmoother(),
    };
  }

  async init() {
    let vision;
    try {
      vision = await FilesetResolver.forVisionTasks(resolveAssetUrl("mediapipe/wasm"));
    } catch {
      vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_CDN);
    }
    const modelAssetPath = getLandmarkerModelUrl();
    try {
      this.landmarker = await FaceLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath,
          delegate: "GPU",
        },
        runningMode: "VIDEO",
        numFaces: 1,
        outputFaceBlendshapes: false,
        outputFacialTransformationMatrixes: false,
      });
    } catch {
      this.landmarker = await FaceLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath,
          delegate: "CPU",
        },
        runningMode: "VIDEO",
        numFaces: 1,
        outputFaceBlendshapes: false,
        outputFacialTransformationMatrixes: false,
      });
    }
    this.mode = "VIDEO";
  }

  reset() {
    this.missedFrames = 0;
    this.smoothers.left.reset();
    this.smoothers.right.reset();
  }

  async detectVideo(source, timestampMs) {
    if (!this.landmarker) return null;
    if (this.mode !== "VIDEO") {
      await this.landmarker.setOptions({ runningMode: "VIDEO" });
      this.mode = "VIDEO";
    }
    const ts = Math.max(Math.round(timestampMs), this.lastTimestampMs + 1);
    this.lastTimestampMs = ts;
    const res = this.landmarker.detectForVideo(source, ts);
    if (!res.faceLandmarks || res.faceLandmarks.length === 0) {
      this.missedFrames += 1;
      if (this.missedFrames > 10) {
        this.reset();
      }
      return null;
    }

    this.missedFrames = 0;
    const lm = res.faceLandmarks[0];
    const w = source.videoWidth || source.width;
    const h = source.videoHeight || source.height;
    const rawA = squareFromLandmarks(lm, EYE_LANDMARKS.A, w, h);
    const rawB = squareFromLandmarks(lm, EYE_LANDMARKS.B, w, h);
    const [rawLeft, rawRight] = rawA.cx <= rawB.cx ? [rawA, rawB] : [rawB, rawA];

    const tSec = timestampMs / 1000.0;
    const smLeft = this.smoothers.left.update(rawLeft.cx, rawLeft.cy, rawLeft.size, tSec);
    const smRight = this.smoothers.right.update(rawRight.cx, rawRight.cy, rawRight.size, tSec);
    const faceControl = extractFaceControl(lm);

    return {
      left: toClampedRect(smLeft.cx, smLeft.cy, smLeft.size, w, h),
      right: toClampedRect(smRight.cx, smRight.cy, smRight.size, w, h),
      ear: 0.5 * (rawLeft.ear + rawRight.ear),
      faceControl,
    };
  }

  async detectImage(canvas) {
    if (!this.landmarker) return null;
    if (this.mode !== "IMAGE") {
      await this.landmarker.setOptions({ runningMode: "IMAGE" });
      this.mode = "IMAGE";
    }
    const res = this.landmarker.detect(canvas);
    if (!res.faceLandmarks || res.faceLandmarks.length === 0) {
      return null;
    }
    const lm = res.faceLandmarks[0];
    const w = canvas.width;
    const h = canvas.height;
    const rawA = squareFromLandmarks(lm, EYE_LANDMARKS.A, w, h);
    const rawB = squareFromLandmarks(lm, EYE_LANDMARKS.B, w, h);
    const [rawLeft, rawRight] = rawA.cx <= rawB.cx ? [rawA, rawB] : [rawB, rawA];
    return {
      left: toClampedRect(rawLeft.cx, rawLeft.cy, rawLeft.size, w, h),
      right: toClampedRect(rawRight.cx, rawRight.cy, rawRight.size, w, h),
    };
  }
}
