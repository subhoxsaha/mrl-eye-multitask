import csv
import math
import random
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset

OUT_W = 64
OUT_H = 32
CANONICAL_PADDED_SCALE = 1.25 / 1.65  # matches runtime 1.25*span inside 1.65*span cache


class PupilDataset(Dataset):
    def __init__(self, csv_path, train=False, seed=42):
        with open(csv_path, "r", newline="") as f:
            self.rows = list(csv.DictReader(f))
        self.train = train
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.rows)

    def _apply_photometric(self, arr):
        # arr: float32 [H, W] in [0, 1]
        if self.rng.random() < 0.85:
            gamma = self.rng.uniform(0.75, 1.35)
            arr = np.power(np.clip(arr, 1e-5, 1.0), gamma)
        if self.rng.random() < 0.85:
            alpha = self.rng.uniform(0.75, 1.30)  # contrast
            beta = self.rng.uniform(-0.14, 0.14)  # brightness
            arr = np.clip((arr - 0.5) * alpha + 0.5 + beta, 0.0, 1.0)
        if self.rng.random() < 0.25:
            # Simulate small specular glasses glare without obliterating full crop
            gh, gw = arr.shape
            rx = self.rng.randint(2, 6)
            ry = self.rng.randint(1, 3)
            gx = self.rng.randint(4, gw - 5)
            gy = self.rng.randint(3, gh - 4)
            yy, xx = np.ogrid[:gh, :gw]
            mask = ((xx - gx) / max(rx, 1)) ** 2 + ((yy - gy) / max(ry, 1)) ** 2 <= 1.0
            arr[mask] = np.clip(arr[mask] + self.rng.uniform(0.25, 0.55), 0.0, 1.0)
        if self.rng.random() < 0.35:
            sigma = self.rng.uniform(0.01, 0.035)
            noise = np.random.normal(0.0, sigma, size=arr.shape).astype(np.float32)
            arr = np.clip(arr + noise, 0.0, 1.0)
        return arr

    def __getitem__(self, idx):
        row = self.rows[idx]
        p = Path(row["path"])
        u = float(row["u"])
        v = float(row["v"])
        padded = int(row["padded"]) == 1

        with Image.open(p) as im:
            gray = im.convert("L")
            iw, ih = gray.size

            if self.train and self.rng.random() < 0.30:
                gray = gray.filter(ImageFilter.GaussianBlur(radius=self.rng.uniform(0.3, 1.1)))

            if padded:
                base_scale = CANONICAL_PADDED_SCALE
                scale = base_scale * (self.rng.uniform(0.86, 1.16) if self.train else 1.0)
                shift_u = self.rng.uniform(-0.08, 0.08) if self.train else 0.0
                shift_v = self.rng.uniform(-0.08, 0.08) if self.train else 0.0
                angle_deg = self.rng.uniform(-8.0, 8.0) if self.train else 0.0
            else:
                scale = self.rng.uniform(0.88, 1.04) if self.train else 1.0
                shift_u = self.rng.uniform(-0.05, 0.05) if self.train else 0.0
                shift_v = self.rng.uniform(-0.05, 0.05) if self.train else 0.0
                angle_deg = self.rng.uniform(-7.0, 7.0) if self.train else 0.0

            # Source center in input pixels
            cx = (0.5 + shift_u) * iw
            cy = (0.5 + shift_v) * ih
            crop_w = iw * scale
            crop_h = ih * scale

            theta = math.radians(angle_deg)
            ux, uy = math.cos(theta), math.sin(theta)
            vx, vy = -uy, ux

            # Transform pupil (px, py) into output normalized [0, 1] coords
            px, py = u * iw, v * ih
            rx, ry = px - cx, py - cy
            u_out = (rx * ux + ry * uy) / crop_w + 0.5
            v_out = (rx * vx + ry * vy) / crop_h + 0.5

            # Clamp safety: if jitter pushed target too close to border, revert to clean crop
            if not (0.04 <= u_out <= 0.96 and 0.04 <= v_out <= 0.96):
                scale = CANONICAL_PADDED_SCALE if padded else 1.0
                cx, cy = 0.5 * iw, 0.5 * ih
                crop_w, crop_h = iw * scale, ih * scale
                ux, uy, vx, vy = 1.0, 0.0, 0.0, 1.0
                u_out = (u - 0.5) / scale + 0.5
                v_out = (v - 0.5) / scale + 0.5

            sx = crop_w / OUT_W
            sy = crop_h / OUT_H
            a = sx * ux
            b = sy * vx
            c = cx - a * (OUT_W * 0.5) - b * (OUT_H * 0.5)
            d = sx * uy
            e = sy * vy
            f = cy - d * (OUT_W * 0.5) - e * (OUT_H * 0.5)

            patch = gray.transform(
                (OUT_W, OUT_H),
                Image.Transform.AFFINE,
                (a, b, c, d, e, f),
                resample=Image.Resampling.BILINEAR,
            )

            if self.train and self.rng.random() < 0.5:
                patch = patch.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                u_out = 1.0 - u_out

            arr = np.asarray(patch, dtype=np.float32) / 255.0
            if self.train:
                arr = self._apply_photometric(arr)

        tensor = torch.from_numpy(arr).unsqueeze(0)  # [1, 32, 64]
        target = torch.tensor([u_out, v_out], dtype=torch.float32)
        return tensor, target, row["source"]
