import argparse
import math
import time
from pathlib import Path
import cv2
import torch
from PIL import Image
from torchvision import transforms

try:
    from common import LABEL_NAMES, TASKS
    from model import MultiTaskMobileNet
except ImportError:
    from .common import LABEL_NAMES, TASKS
    from .model import MultiTaskMobileNet


def _load_cascades(candidates):
    cascade_dir = Path(cv2.data.haarcascades)
    loaded = []
    for name in candidates:
        path = cascade_dir / name
        if path.is_file():
            clf = cv2.CascadeClassifier(str(path))
            if not clf.empty():
                loaded.append(clf)
    return loaded


class _LowPass:
    def __init__(self):
        self.y = None

    def apply(self, x, alpha):
        x = float(x)
        if self.y is None:
            self.y = x
        else:
            self.y = alpha * x + (1.0 - alpha) * self.y
        return self.y


class OneEuroFilter:
    """Adaptive low-pass filter: steady when still, low-lag during fast motion."""

    def __init__(self, min_cutoff=0.9, beta=0.03, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_filt = _LowPass()
        self.dx_filt = _LowPass()
        self.last_t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def filter(self, x, t):
        if self.last_t is None:
            self.last_t = t
            self.dx_filt.apply(0.0, 1.0)
            return self.x_filt.apply(x, 1.0)
        dt = max(t - self.last_t, 1e-3)
        self.last_t = t
        dx = (float(x) - self.x_filt.y) / dt
        edx = self.dx_filt.apply(dx, self._alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(edx)
        return self.x_filt.apply(x, self._alpha(cutoff, dt))


class BoxSmoother:
    """One-Euro filter bank for a bounding tuple (tighter damping on scale/size)."""

    def __init__(self, n_dims, pos_cutoff=0.9, pos_beta=0.03, size_cutoff=0.35, size_beta=0.01, size_dims=1):
        self.n_dims = n_dims
        self.size_start = n_dims - size_dims
        self.pos_cutoff = pos_cutoff
        self.pos_beta = pos_beta
        self.size_cutoff = size_cutoff
        self.size_beta = size_beta
        self.reset()

    def reset(self):
        self.filters = [
            OneEuroFilter(
                min_cutoff=self.pos_cutoff if i < self.size_start else self.size_cutoff,
                beta=self.pos_beta if i < self.size_start else self.size_beta,
            )
            for i in range(self.n_dims)
        ]
        self.value = None

    def update(self, values, t):
        self.value = tuple(f.filter(v, t) for f, v in zip(self.filters, values))
        return self.value


class TwoEyeTracker:
    """Uses face localization internally to detect and smooth only the two eye regions."""

    DEFAULT_REL = {
        "left": (0.30, 0.36, 0.23),
        "right": (0.70, 0.36, 0.23),
    }

    def __init__(self, max_missed_face=14, rel_alpha=0.12):
        face_list = _load_cascades([
            "haarcascade_frontalface_alt2.xml",
            "haarcascade_frontalface_default.xml",
        ])
        if not face_list:
            raise RuntimeError(f"No face Haar cascade found in {cv2.data.haarcascades}")
        self.face_cascade = face_list[0]

        generic_eyes = _load_cascades([
            "haarcascade_eye_tree_eyeglasses.xml",
            "haarcascade_eye.xml",
        ])
        if not generic_eyes:
            raise RuntimeError(f"No eye Haar cascade found in {cv2.data.haarcascades}")

        left_split = _load_cascades(["haarcascade_lefteye_2splits.xml"])
        right_split = _load_cascades(["haarcascade_righteye_2splits.xml"])
        self.eye_cascades = {
            "left": generic_eyes + left_split,
            "right": generic_eyes + right_split,
        }

        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.max_missed_face = max_missed_face
        self.rel_alpha = rel_alpha
        self.face_smoother = BoxSmoother(4, pos_cutoff=0.75, pos_beta=0.025, size_cutoff=0.30, size_beta=0.008, size_dims=2)
        self.eye_smoothers = {
            "left": BoxSmoother(3, pos_cutoff=1.1, pos_beta=0.035, size_cutoff=0.35, size_beta=0.008, size_dims=1),
            "right": BoxSmoother(3, pos_cutoff=1.1, pos_beta=0.035, size_cutoff=0.35, size_beta=0.008, size_dims=1),
        }
        self.reset()

    def reset(self):
        self.face_smoother.reset()
        for sm in self.eye_smoothers.values():
            sm.reset()
        self.missed_face = 0
        self.rel_eyes = dict(self.DEFAULT_REL)
        self.pending_jump = {"left": None, "right": None}

    def _face_rect_from_state(self):
        if self.face_smoother.value is None:
            return None
        scx, scy, sw, sh = self.face_smoother.value
        return (scx - sw * 0.5, scy - sh * 0.5, sw, sh)

    def _detect_face(self, eq_gray, t):
        fh, fw = eq_gray.shape[:2]
        scale = min(1.0, 640.0 / max(fw, 1))
        small = cv2.resize(eq_gray, (int(fw * scale), int(fh * scale))) if scale < 1.0 else eq_gray
        min_side = max(60, int(min(small.shape[:2]) * 0.16))
        faces = self.face_cascade.detectMultiScale(
            small,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(min_side, min_side),
        )
        if len(faces) == 0:
            self.missed_face += 1
            if self.missed_face > self.max_missed_face:
                self.reset()
            return self._face_rect_from_state()

        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        if scale < 1.0:
            inv = 1.0 / scale
            x, y, w, h = x * inv, y * inv, w * inv, h * inv
        self.missed_face = 0
        cx, cy = x + w * 0.5, y + h * 0.5
        self.face_smoother.update((cx, cy, w, h), t)
        return self._face_rect_from_state()

    def _detect_eye_in_band(self, eq_gray, side, band, expected_center, min_eye, max_eye):
        x1, y1, x2, y2 = band
        if x2 <= x1 or y2 <= y1:
            return None
        roi = eq_gray[y1:y2, x1:x2]
        eyes = []
        for clf in self.eye_cascades[side]:
            eyes = clf.detectMultiScale(
                roi,
                scaleFactor=1.05,
                minNeighbors=3,
                minSize=(min_eye, min_eye),
                maxSize=(max_eye, max_eye),
            )
            if len(eyes) > 0:
                break
        if len(eyes) == 0:
            return None

        exp_x, exp_y = expected_center

        def score(b):
            ex, ey, ew, eh = b
            cx = x1 + ex + ew * 0.5
            cy = y1 + ey + eh * 0.5
            dist = ((cx - exp_x) ** 2 + (cy - exp_y) ** 2) ** 0.5
            return dist - 0.15 * min(ew, eh)

        ex, ey, ew, eh = min(eyes, key=score)
        cx = x1 + ex + ew * 0.5
        cy = y1 + ey + eh * 0.5
        size = max(ew, eh) * 1.15
        return cx, cy, size

    def _accept_or_gate_jump(self, side, det):
        """Reject single-frame outlier Haar jumps unless confirmed on 2 consecutive frames."""
        prev = self.eye_smoothers[side].value
        if prev is None:
            self.pending_jump[side] = None
            return det
        px, py, ps = prev
        dist = math.hypot(det[0] - px, det[1] - py)
        if dist <= max(14.0, 0.55 * ps):
            self.pending_jump[side] = None
            return det
        pend = self.pending_jump[side]
        if pend is not None and math.hypot(det[0] - pend[0], det[1] - pend[1]) <= max(12.0, 0.45 * ps):
            self.pending_jump[side] = None
            return det
        self.pending_jump[side] = det
        return None

    @staticmethod
    def _to_square_rect(cx_cy_s, fw, fh):
        cx, cy, s = cx_cy_s
        half = max(8.0, s * 0.5)
        x1 = max(0, int(round(cx - half)))
        y1 = max(0, int(round(cy - half)))
        x2 = min(fw, int(round(cx + half)))
        y2 = min(fh, int(round(cy + half)))
        return x1, y1, x2, y2

    def update(self, gray, timestamp=None):
        t = time.monotonic() if timestamp is None else float(timestamp)
        fh, fw = gray.shape[:2]
        eq_gray = self.clahe.apply(gray)

        face = self._detect_face(eq_gray, t)
        if face is None:
            return {}

        fx, fy, f_w, f_h = face
        y_top = max(0, int(fy + 0.16 * f_h))
        y_bot = min(fh, int(fy + 0.56 * f_h))
        x_left = max(0, int(fx + 0.04 * f_w))
        x_mid = max(0, min(fw, int(fx + 0.50 * f_w)))
        x_right = min(fw, int(fx + 0.96 * f_w))

        min_eye = max(16, int(0.12 * min(f_w, f_h)))
        max_eye = max(min_eye + 4, int(0.42 * min(f_w, f_h)))

        bands = {
            "left": (
                (x_left, y_top, x_mid, y_bot),
                (fx + self.rel_eyes["left"][0] * f_w, fy + self.rel_eyes["left"][1] * f_h),
            ),
            "right": (
                (x_mid, y_top, x_right, y_bot),
                (fx + self.rel_eyes["right"][0] * f_w, fy + self.rel_eyes["right"][1] * f_h),
            ),
        }

        eyes_out = {}
        for side, (band, exp_center) in bands.items():
            raw_det = self._detect_eye_in_band(eq_gray, side, band, exp_center, min_eye, max_eye)
            det = self._accept_or_gate_jump(side, raw_det) if raw_det is not None else None

            if det is not None:
                sm_box = self.eye_smoothers[side].update(det, t)
                cx, cy, s = sm_box
                rx = (cx - fx) / max(f_w, 1.0)
                ry = (cy - fy) / max(f_h, 1.0)
                rs = s / max(f_w, 1.0)
                a = self.rel_alpha
                prx, pry, prs = self.rel_eyes[side]
                self.rel_eyes[side] = (
                    a * rx + (1.0 - a) * prx,
                    a * ry + (1.0 - a) * pry,
                    a * rs + (1.0 - a) * prs,
                )
                detected = True
            else:
                rx, ry, rs = self.rel_eyes[side]
                proj = (fx + rx * f_w, fy + ry * f_h, rs * f_w)
                sm_box = self.eye_smoothers[side].update(proj, t)
                detected = False

            eyes_out[side] = (self._to_square_rect(sm_box, fw, fh), detected)

        return eyes_out


def _open_source(source):
    src = int(source) if str(source).isdigit() else str(source)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")
    return cap


def _model_spec_text(model, ck, device, tasks, image_size):
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    if device.type == "cuda":
        dev_name = torch.cuda.get_device_name(0)
        dev_name = dev_name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")
    else:
        dev_name = "CPU"
    ep = ck.get("epoch")
    ep_str = f"ep {ep}" if ep is not None else "ckpt"
    return f"MobileNetV3-Small | {image_size}x{image_size} | {params_m:.2f}M params | {len(tasks)} heads | {dev_name} | {ep_str}"


def _draw_panel(canvas, x, y, lines, font_scale=0.50, line_h=22):
    if not lines:
        return
    pad_x, pad_y = 12, 10
    max_w = max(cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0][0] for txt, _ in lines)
    pw = min(canvas.shape[1] - x - 10, max_w + pad_x * 2)
    ph = min(canvas.shape[0] - y - 10, len(lines) * line_h + pad_y)
    if pw <= 0 or ph <= 0:
        return
    overlay = canvas.copy()
    cv2.rectangle(overlay, (x, y), (x + pw, y + ph), (16, 18, 22), -1)
    cv2.addWeighted(overlay, 0.70, canvas, 0.30, 0, canvas)
    cv2.rectangle(canvas, (x, y), (x + pw, y + ph), (55, 62, 74), 1)
    for idx, (txt, color) in enumerate(lines):
        cv2.putText(
            canvas,
            txt,
            (x + pad_x, y + 20 + idx * line_h),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            1,
            cv2.LINE_AA,
        )


def _draw_eye_box(canvas, rect, label, color):
    x1, y1, x2, y2 = rect
    # Subtle full box + crisp corner ticks
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
    c = max(8, min(16, (x2 - x1) // 4))
    for px, py, dx, dy in (
        (x1, y1, 1, 1),
        (x2, y1, -1, 1),
        (x1, y2, 1, -1),
        (x2, y2, -1, -1),
    ):
        cv2.line(canvas, (px, py), (px + dx * c, py), color, 2, cv2.LINE_AA)
        cv2.line(canvas, (px, py), (px, py + dy * c), color, 2, cv2.LINE_AA)

    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    ch, cw = canvas.shape[:2]
    lx = max(2, min(cw - tw - 12, x1))
    ly = max(th + 8, y1 - 6)
    cv2.rectangle(canvas, (lx, ly - th - 6), (lx + tw + 10, ly + 2), (16, 18, 22), -1)
    cv2.putText(canvas, label, (lx + 5, ly - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)


def _draw_eye_insets(canvas, insets):
    ch, cw = canvas.shape[:2]
    thumb = 84
    gap = 10
    x_cursor = cw - 12 - thumb
    for tag, crop, color in reversed(insets):
        if x_cursor < 12 or ch < thumb + 30:
            break
        tile = cv2.cvtColor(cv2.resize(crop, (thumb, thumb), interpolation=cv2.INTER_LINEAR), cv2.COLOR_GRAY2BGR)
        y1, x1 = 12, x_cursor
        canvas[y1:y1 + thumb, x1:x1 + thumb] = tile
        cv2.rectangle(canvas, (x1, y1), (x1 + thumb, y1 + thumb), color, 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (x1, y1), (x1 + 24, y1 + 18), (16, 18, 22), -1)
        cv2.putText(canvas, tag, (x1 + 5, y1 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA)
        x_cursor -= thumb + gap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--camera", default="0", help="Camera index (e.g. 0) or video file path")
    ap.add_argument("--width", type=int, default=960, help="Display window width (height preserves aspect ratio)")
    ap.add_argument("--mirror", action="store_true", help="Flip webcam horizontally (selfie view)")
    ap.add_argument("--prob-ema", type=float, default=0.4, help="EMA smoothing for prediction probabilities (0..1, 1=none)")
    ap.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"), help="Optional single fixed ROI override")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    tasks = ck.get("tasks", TASKS)
    maps = ck["label_maps"]
    num_classes = ck.get("num_classes", {k: len(maps[k]) for k in tasks})
    dropout = ck.get("dropout", 0.2)
    size = ck["image_size"]

    model = MultiTaskMobileNet(False, dropout=dropout, num_classes=num_classes, tasks=tasks).to(device)
    model.load_state_dict(ck["model_state"])
    model.eval()

    spec_text = _model_spec_text(model, ck, device, tasks, size)
    inv_maps = {
        task: {idx: raw for raw, idx in maps[task].items()}
        for task in tasks
    }
    prep = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((size, size)),
        transforms.ToTensor(),
    ])

    cap = _open_source(args.camera)
    ok, first_frame = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("Could not read initial frame from video source.")

    src_h, src_w = first_frame.shape[:2]
    disp_w = max(640, args.width)
    disp_h = max(1, int(round(disp_w * (src_h / max(src_w, 1)))))
    disp_scale = disp_w / max(src_w, 1)

    tracker = TwoEyeTracker()
    mirror = args.mirror
    prob_ema = max(0.05, min(1.0, args.prob_ema))
    smoothed_probs = {}
    fps_ema = 0.0
    inf_ms_ema = 0.0
    prev_t = time.perf_counter()

    main_win = "MRL Eye Multi-Task"
    # WINDOW_GUI_NORMAL removes the Qt top toolbar buttons and bottom status bar
    win_flags = cv2.WINDOW_NORMAL | getattr(cv2, "WINDOW_GUI_NORMAL", 0)
    cv2.namedWindow(main_win, win_flags)
    cv2.resizeWindow(main_win, disp_w, disp_h)

    try:
        frame = first_frame
        while True:
            now_t = time.perf_counter()
            dt = max(now_t - prev_t, 1e-4)
            prev_t = now_t
            inst_fps = 1.0 / dt
            fps_ema = inst_fps if fps_ema == 0.0 else (0.15 * inst_fps + 0.85 * fps_ema)

            if mirror:
                frame = cv2.flip(frame, 1)

            fh, fw = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if args.roi is not None:
                rx, ry, rw, rh = args.roi
                eye_entries = [("roi", (max(0, rx), max(0, ry), min(fw, rx + rw), min(fh, ry + rh)), True)]
            else:
                tracked_eyes = tracker.update(gray)
                eye_entries = [
                    (side, rect, detected)
                    for side, (rect, detected) in tracked_eyes.items()
                ]

            valid = []
            tensors = []
            for side, (x1, y1, x2, y2), detected in eye_entries:
                crop = gray[y1:y2, x1:x2]
                if crop.size > 0 and x2 > x1 and y2 > y1:
                    valid.append((side, (x1, y1, x2, y2), detected, crop))
                    tensors.append(prep(Image.fromarray(crop)))

            canvas = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)

            top_lines = [
                (f"FPS: {fps_ema:4.1f}  |  Infer: {inf_ms_ema:4.1f} ms", (120, 235, 160)),
                (spec_text, (205, 212, 224)),
            ]

            if tensors:
                t0 = time.perf_counter()
                batch = torch.stack(tensors, dim=0).to(device)
                with torch.no_grad():
                    pred = model(batch)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                inf_ms = (time.perf_counter() - t0) * 1000.0
                inf_ms_ema = inf_ms if inf_ms_ema == 0.0 else (0.2 * inf_ms + 0.8 * inf_ms_ema)
                top_lines[0] = (f"FPS: {fps_ema:4.1f}  |  Infer: {inf_ms_ema:4.1f} ms", (120, 235, 160))

                raw_probs = {t: torch.softmax(pred[t], dim=1).cpu() for t in tasks}
                eye_lines = []
                insets = []
                side_probs = {}

                for i, (side, (x1, y1, x2, y2), detected, crop) in enumerate(valid):
                    prev_side = smoothed_probs.get(side, {})
                    cur_side = {}
                    for t in tasks:
                        p_now = raw_probs[t][i]
                        a = max(prob_ema, 0.55) if t == "eye_state" else prob_ema
                        cur_side[t] = p_now if t not in prev_side else (a * p_now + (1.0 - a) * prev_side[t])
                    smoothed_probs[side] = cur_side
                    side_probs[side] = cur_side

                    def fmt(task_name):
                        p = cur_side[task_name]
                        idx = int(p.argmax().item())
                        conf = float(p[idx].item()) * 100.0
                        raw = inv_maps[task_name].get(idx, str(idx))
                        name = LABEL_NAMES.get(task_name, {}).get(raw, raw)
                        return raw, name, conf

                    eye_raw, eye_name, eye_conf = fmt("eye_state") if "eye_state" in cur_side else ("?", "?", 0.0)
                    is_open = eye_raw == "1"
                    box_color = (60, 225, 110) if is_open else (0, 125, 255)
                    tag = "L" if side == "left" else ("R" if side == "right" else "ROI")
                    mode = "" if detected else " [trk]"

                    disp_rect = (
                        int(round(x1 * disp_scale)),
                        int(round(y1 * disp_scale)),
                        int(round(x2 * disp_scale)),
                        int(round(y2 * disp_scale)),
                    )
                    _draw_eye_box(canvas, disp_rect, f"{tag} {eye_name.upper()} {eye_conf:.0f}%{mode}", box_color)
                    insets.append((tag, crop, box_color))

                    parts = [f"{tag}: {eye_name} {eye_conf:.0f}%{mode}"]
                    for aux in ("glasses", "reflection", "lighting"):
                        if aux in cur_side:
                            _, aname, aconf = fmt(aux)
                            parts.append(f"{aux}:{aname}({aconf:.0f}%)")
                    eye_lines.append(("  |  ".join(parts), box_color))

                global_parts = []
                for aux in ("gender", "sensor"):
                    if aux in raw_probs:
                        mean_p = torch.stack([side_probs[s][aux] for s in side_probs], dim=0).mean(dim=0)
                        idx = int(mean_p.argmax().item())
                        conf = float(mean_p[idx].item()) * 100.0
                        raw = inv_maps[aux].get(idx, str(idx))
                        name = LABEL_NAMES.get(aux, {}).get(raw, raw)
                        global_parts.append(f"{aux}: {name} ({conf:.0f}%)")
                if global_parts:
                    eye_lines.append(("  |  ".join(global_parts), (210, 220, 230)))

                _draw_eye_insets(canvas, insets)
                bottom_h = len(eye_lines) * 22 + 18
                _draw_panel(canvas, 12, max(80, disp_h - bottom_h - 32), eye_lines, font_scale=0.47, line_h=21)
            else:
                smoothed_probs.clear()
                _draw_panel(
                    canvas,
                    12,
                    disp_h - 76,
                    [("Waiting for eyes inside face region...", (0, 185, 255))],
                    font_scale=0.48,
                )

            _draw_panel(canvas, 12, 12, top_lines, font_scale=0.47, line_h=21)
            cv2.putText(
                canvas,
                "q: quit   r: reset   m: mirror",
                (14, disp_h - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (170, 178, 190),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(main_win, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                tracker.reset()
                smoothed_probs.clear()
            elif key == ord("m"):
                mirror = not mirror
                tracker.reset()
                smoothed_probs.clear()

            ok, frame = cap.read()
            if not ok:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
