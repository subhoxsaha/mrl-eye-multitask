import argparse
import csv
import math
from pathlib import Path
import numpy as np
from PIL import Image

CACHE_W = 128
CACHE_H = 64


def extract_corner_aligned_crop(img_pil, ox, oy, ix, iy, px, py, out_w=CACHE_W, out_h=CACHE_H):
    """Extract a 2:1 corner-aligned grayscale crop with generous padding for training jitter."""
    dx = ix - ox
    dy = iy - oy
    span = math.hypot(dx, dy)
    if span < 8.0:
        return None

    # Ensure left-to-right axis (dx >= 0) so crop is never upside down
    if dx < 0:
        dx, dy = -dx, -dy
    angle_rad = math.atan2(dy, dx)
    ux, uy = math.cos(angle_rad), math.sin(angle_rad)
    vx, vy = -uy, ux  # perpendicular down vector

    # Crop width = 1.65 * span (wider than 1.25*span runtime crop to allow random zoom/shift jitter)
    crop_w = 1.65 * span
    crop_h = 0.5 * crop_w
    mx = 0.5 * (ox + ix)
    my = 0.5 * (oy + iy)
    # Shift vertical center slightly toward eyelid midpoint matching neuroeye (v ~ 0.42..0.46)
    cx = mx + 0.04 * crop_h * vx
    cy = my + 0.04 * crop_h * vy

    # Project pupil into normalized crop coordinates [0, 1] x [0, 1]
    rx, ry = px - cx, py - cy
    u = (rx * ux + ry * uy) / crop_w + 0.5
    v = (rx * vx + ry * vy) / crop_h + 0.5
    if not (0.05 <= u <= 0.95 and 0.05 <= v <= 0.95):
        return None

    # Affine transform mapping output (x_out, y_out) -> input (x_in, y_in)
    sx = crop_w / out_w
    sy = crop_h / out_h
    a = sx * ux
    b = sy * vx
    c = cx - a * (out_w * 0.5) - b * (out_h * 0.5)
    d = sx * uy
    e = sy * vy
    f = cy - d * (out_w * 0.5) - e * (out_h * 0.5)

    gray = img_pil.convert("L")
    patch = gray.transform((out_w, out_h), Image.Transform.AFFINE, (a, b, c, d, e, f), resample=Image.Resampling.BILINEAR)
    return patch, float(u), float(v)


def collect_neuroeye(root: Path):
    rows = []
    for c_path in sorted(root.rglob("*_center.txt")):
        img_path = Path(str(c_path).replace("_center.txt", ".tiff.png"))
        if not img_path.is_file():
            continue
        parts = c_path.read_text().strip().split(",")
        if len(parts) != 2:
            continue
        x_norm, y_w_norm = float(parts[0]), float(parts[1])
        # neuroeye center.txt is normalized by image width (40): x in [0,1], y in [0, 0.5]
        u = x_norm
        v = y_w_norm * 2.0
        if not (0.02 <= u <= 0.98 and 0.02 <= v <= 0.98):
            continue
        rel = c_path.relative_to(root)
        subj = f"ne_{rel.parts[0]}"
        eye_side = "left" if "LE" in rel.parts else "right"
        rows.append({
            "source": "neuroeye",
            "subject": subj,
            "eye": eye_side,
            "path": str(img_path.resolve()),
            "u": round(u, 6),
            "v": round(v, 6),
            "width": 40,
            "height": 20,
            "padded": 0,
        })
    return rows


def collect_gi4e(root: Path, cache_dir: Path):
    lbl_file = root / "labels" / "image_labels.txt"
    if not lbl_file.is_file():
        return []
    out_dir = cache_dir / "gi4e"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for line in lbl_file.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) != 13:
            continue
        img_name = parts[0]
        img_path = root / "images" / img_name
        if not img_path.is_file():
            continue
        nums = [float(x) for x in parts[1:]]
        subj_id = img_name.split("_")[0]
        subj = f"gi_{subj_id}"
        with Image.open(img_path) as im:
            specs = [
                ("left", nums[0], nums[1], nums[4], nums[5], nums[2], nums[3]),
                ("right", nums[10], nums[11], nums[6], nums[7], nums[8], nums[9]),
            ]
            for side, ox, oy, ix, iy, px, py in specs:
                res = extract_corner_aligned_crop(im, ox, oy, ix, iy, px, py)
                if res is None:
                    continue
                patch, u, v = res
                out_p = out_dir / f"{img_path.stem}_{side}.png"
                patch.save(out_p)
                rows.append({
                    "source": "gi4e",
                    "subject": subj,
                    "eye": side,
                    "path": str(out_p.resolve()),
                    "u": round(u, 6),
                    "v": round(v, 6),
                    "width": CACHE_W,
                    "height": CACHE_H,
                    "padded": 1,
                })
    return rows


def collect_mpiigaze(root: Path, cache_dir: Path):
    ann_dir = root / "Annotation Subset"
    orig_dir = root / "Data" / "Original"
    if not ann_dir.is_dir():
        return []
    out_dir = cache_dir / "mpiigaze"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for af in sorted(ann_dir.glob("p*.txt")):
        subj_raw = af.stem
        subj = f"mp_{subj_raw}"
        for idx, line in enumerate(af.read_text().splitlines()):
            parts = line.strip().split()
            if len(parts) != 17:
                continue
            img_rel = parts[0]
            img_path = orig_dir / subj_raw / img_rel
            if not img_path.is_file():
                continue
            n = [float(x) for x in parts[1:]]
            # right eye: outer=(0,1), inner=(2,3), pupil=(12,13)
            # left eye:  outer=(6,7), inner=(4,5), pupil=(14,15)
            with Image.open(img_path) as im:
                specs = [
                    ("right", n[0], n[1], n[2], n[3], n[12], n[13]),
                    ("left", n[6], n[7], n[4], n[5], n[14], n[15]),
                ]
                for side, ox, oy, ix, iy, px, py in specs:
                    res = extract_corner_aligned_crop(im, ox, oy, ix, iy, px, py)
                    if res is None:
                        continue
                    patch, u, v = res
                    safe_name = img_rel.replace("/", "_").replace(".jpg", "")
                    out_p = out_dir / f"{subj_raw}_{safe_name}_{side}_{idx}.png"
                    patch.save(out_p)
                    rows.append({
                        "source": "mpiigaze",
                        "subject": subj,
                        "eye": side,
                        "path": str(out_p.resolve()),
                        "u": round(u, 6),
                        "v": round(v, 6),
                        "width": CACHE_W,
                        "height": CACHE_H,
                        "padded": 1,
                    })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neuroeye-dir", default="/home/subh/Desktop/eye/dataset/neuroeye")
    ap.add_argument("--mpiigaze-dir", default="/home/subh/Desktop/eye/dataset/MPIIGaze")
    ap.add_argument("--gi4e-dir", default="/home/subh/Desktop/eye/dataset/gi4e_database")
    ap.add_argument("--cache-dir", default="dataset/pupil_cache")
    ap.add_argument("--out", default="splits_pupil/manifest.csv")
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    all_rows = []

    ne_dir = Path(args.neuroeye_dir)
    if ne_dir.is_dir():
        ne_rows = collect_neuroeye(ne_dir)
        print(f"neuroeye: {len(ne_rows):,} samples across {len({r['subject'] for r in ne_rows})} subjects")
        all_rows.extend(ne_rows)

    gi_dir = Path(args.gi4e_dir)
    if gi_dir.is_dir():
        gi_rows = collect_gi4e(gi_dir, cache_dir)
        print(f"gi4e    : {len(gi_rows):,} samples across {len({r['subject'] for r in gi_rows})} subjects")
        all_rows.extend(gi_rows)

    mp_dir = Path(args.mpiigaze_dir)
    if mp_dir.is_dir():
        mp_rows = collect_mpiigaze(mp_dir, cache_dir)
        print(f"mpiigaze: {len(mp_rows):,} samples across {len({r['subject'] for r in mp_rows})} subjects")
        all_rows.extend(mp_rows)

    if not all_rows:
        raise SystemExit("No pupil samples collected.")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["source", "subject", "eye", "path", "u", "v", "width", "height", "padded"]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Total: {len(all_rows):,} eye samples across {len({r['subject'] for r in all_rows})} subjects -> {out_path}")


if __name__ == "__main__":
    main()
