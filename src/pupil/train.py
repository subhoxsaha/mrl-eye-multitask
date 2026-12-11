import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

try:
    from dataset import PupilDataset
    from model import TinyPupilNet
except ImportError:
    from .dataset import PupilDataset
    from .model import TinyPupilNet


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_gaussian_targets(coords, h=16, w=32, sigma=1.4):
    """Build normalized 2D Gaussian probability maps centered at coords [N, 2] in [0, 1]."""
    xs = (torch.arange(w, device=coords.device, dtype=coords.dtype) + 0.5) / w
    ys = (torch.arange(h, device=coords.device, dtype=coords.dtype) + 0.5) / h
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")  # [H, W]
    ux = coords[:, 0].view(-1, 1, 1)
    vy = coords[:, 1].view(-1, 1, 1)
    dx2 = (grid_x.unsqueeze(0) - ux) * w
    dy2 = (grid_y.unsqueeze(0) - vy) * h
    heat = torch.exp(-(dx2 ** 2 + dy2 ** 2) / (2.0 * sigma ** 2))
    heat = heat / torch.clamp(heat.sum(dim=(1, 2), keepdim=True), min=1e-8)
    return heat.unsqueeze(1)  # [N, 1, H, W]


def make_source_balanced_sampler(dataset):
    counts = defaultdict(int)
    for r in dataset.rows:
        counts[r["source"]] += 1
    # Smoothed sqrt balancing so mpiigaze doesn't drown neuroeye/gi4e while retaining diversity
    weights = [1.0 / np.sqrt(counts[r["source"]]) for r in dataset.rows]
    return WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True)


def evaluate_val(model, loader, device):
    model.eval()
    errs_all = []
    errs_by_src = defaultdict(list)
    with torch.no_grad():
        for x, y, srcs in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            pred, _ = model(x)
            diff = pred - y
            # Euclidean distance normalized by crop width (aspect 2:1 -> dy * 0.5)
            norm_err = torch.sqrt(diff[:, 0] ** 2 + (diff[:, 1] * 0.5) ** 2).cpu().numpy()
            errs_all.extend(norm_err.tolist())
            for s, e in zip(srcs, norm_err):
                errs_by_src[s].append(float(e))

    mean_err = float(np.mean(errs_all))
    per_src = {s: float(np.mean(v)) for s, v in sorted(errs_by_src.items())}
    return mean_err, per_src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", default="splits_pupil")
    ap.add_argument("--out-dir", default="runs/pupil")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--base", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--amp", action="store_true")
    args = ap.parse_args()

    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    train_ds = PupilDataset(Path(args.split_dir) / "train.csv", train=True, seed=args.seed)
    val_ds = PupilDataset(Path(args.split_dir) / "val.csv", train=False, seed=args.seed)

    sampler = make_source_balanced_sampler(train_ds)
    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=pin,
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=pin,
    )

    model = TinyPupilNet(base=args.base).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Device: {device} | Params: {n_params:,} | Train: {len(train_ds):,} | Val: {len(val_ds):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    best_err = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        seen = 0
        bar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for x, y, _ in bar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
                pred_coords, pred_heat = model(x)
                coord_loss = F.smooth_l1_loss(pred_coords, y, beta=0.02)
                target_heat = make_gaussian_targets(y, h=16, w=32, sigma=1.4)
                kl_loss = F.kl_div(torch.log(pred_heat.clamp(min=1e-7)), target_heat, reduction="batchmean")
                loss = 10.0 * coord_loss + 1.0 * kl_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * x.size(0)
            seen += x.size(0)
            bar.set_postfix(loss=f"{running / max(seen, 1):.4f}")

        scheduler.step()
        val_err, val_by_src = evaluate_val(model, val_loader, device)
        rec = {
            "epoch": epoch,
            "train_loss": round(running / max(seen, 1), 5),
            "val_norm_err": round(val_err, 5),
            "val_by_source": {k: round(v, 5) for k, v in val_by_src.items()},
            "lr": round(optimizer.param_groups[0]["lr"], 6),
        }
        history.append(rec)
        print(json.dumps(rec))

        ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "base": args.base,
            "input_shape": [1, 1, 32, 64],
            "val_norm_err": val_err,
            "val_by_source": val_by_src,
        }
        torch.save(ckpt, outdir / "last.pt")
        if val_err < best_err:
            best_err = val_err
            torch.save(ckpt, outdir / "best.pt")

    (outdir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"Best val normalized eye-width error: {best_err:.5f} ({best_err * 64:.2f} px @ 64x32)")


if __name__ == "__main__":
    main()
