import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    from common import TASKS, EyeDataset, load_maps
    from model import MultiTaskMobileNet
except ImportError:
    from .common import TASKS, EyeDataset, load_maps
    from .model import MultiTaskMobileNet


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(df, maps, device):
    """Compute smoothed inverse-sqrt class weights clamped to [0.5, 4.0] per task."""
    weights = {}
    for task in TASKS:
        n_cls = len(maps[task])
        counts = np.zeros(n_cls, dtype=np.float64)
        for raw, idx in maps[task].items():
            counts[idx] = float((df[task].astype(int) == int(raw)).sum())
        counts = np.maximum(counts, 1.0)
        inv = 1.0 / np.sqrt(counts)
        inv = inv / inv.mean()
        inv = np.clip(inv, 0.5, 4.0)
        weights[task] = torch.tensor(inv, dtype=torch.float32, device=device)
    return weights


def macro_f1_from_counts(preds, targets, n_cls):
    f1s = []
    for c in range(n_cls):
        tp = ((preds == c) & (targets == c)).sum()
        fp = ((preds == c) & (targets != c)).sum()
        fn = ((preds != c) & (targets == c)).sum()
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def evaluate_val(model, loader, device, loss_weights, maps):
    model.eval()
    sums = {k: 0.0 for k in TASKS}
    preds = {k: [] for k in TASKS}
    trues = {k: [] for k in TASKS}
    n = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = {k: v.to(device, non_blocking=True) for k, v in y.items()}
            out = model(x)
            bs = x.size(0)
            n += bs
            for k in TASKS:
                sums[k] += nn.functional.cross_entropy(out[k], y[k], reduction="sum").item()
                preds[k].append(out[k].argmax(1).cpu().numpy())
                trues[k].append(y[k].cpu().numpy())
    per = {k: sums[k] / max(n, 1) for k in TASKS}
    total = sum(loss_weights[k] * per[k] for k in TASKS)

    metrics = {}
    for k in TASKS:
        p = np.concatenate(preds[k]) if preds[k] else np.array([], dtype=np.int64)
        t = np.concatenate(trues[k]) if trues[k] else np.array([], dtype=np.int64)
        acc = float((p == t).mean()) if len(t) else 0.0
        f1 = macro_f1_from_counts(p, t, len(maps[k])) if len(t) else 0.0
        metrics[k] = {"acc": acc, "macro_f1": f1}
    return total, per, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split-dir", default="splits")
    ap.add_argument("--out-dir", default="runs/experiment")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--image-size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--amp", action="store_true", help="mixed precision on CUDA")
    ap.add_argument("--no-class-weights", action="store_true", help="disable inverse-sqrt class weights")
    ap.add_argument(
        "--monitor",
        choices=["eye_state", "total"],
        default="eye_state",
        help="Validation metric driving checkpointing and LR scheduling (default: eye_state)",
    )
    ap.add_argument("--early-stop-patience", type=int, default=0, help="Stop after N epochs without improvement (0=off)")
    args = ap.parse_args()

    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    maps = load_maps(args.split_dir)
    num_classes = {k: len(maps[k]) for k in TASKS}

    train_ds = EyeDataset(Path(args.split_dir) / "train.csv", args.data_dir, maps, args.image_size, True)
    val_ds = EyeDataset(Path(args.split_dir) / "val.csv", args.data_dir, maps, args.image_size, False)
    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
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

    model = MultiTaskMobileNet(
        pretrained=args.pretrained,
        dropout=args.dropout,
        num_classes=num_classes,
        tasks=TASKS,
    ).to(device)

    # Eye state is the primary objective; subject-constant/confounder heads get smaller weights
    # so they do not dominate shared representation learning or checkpoint selection.
    loss_weights = {
        "gender": 0.25,
        "glasses": 0.75,
        "eye_state": 2.0,
        "reflection": 0.5,
        "lighting": 0.5,
        "sensor": 0.25,
    }
    class_weights = (
        {k: None for k in TASKS}
        if args.no_class_weights
        else compute_class_weights(train_ds.df, maps, device)
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    best = float("inf")
    stale_epochs = 0
    history = []
    print(f"Device: {device}; train images: {len(train_ds)}; val images: {len(val_ds)}; monitor: {args.monitor}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        seen = 0
        bar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for x, y in bar:
            x = x.to(device, non_blocking=True)
            y = {k: v.to(device, non_blocking=True) for k, v in y.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
                outputs = model(x)
                losses = {
                    k: nn.functional.cross_entropy(
                        outputs[k],
                        y[k],
                        weight=class_weights[k],
                        label_smoothing=args.label_smoothing,
                    )
                    for k in TASKS
                }
                loss = sum(loss_weights[k] * losses[k] for k in TASKS)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * x.size(0)
            seen += x.size(0)
            bar.set_postfix(loss=f"{running / max(seen, 1):.4f}")

        val_loss, val_parts, val_metrics = evaluate_val(model, val_loader, device, loss_weights, maps)
        monitored = val_parts["eye_state"] if args.monitor == "eye_state" else val_loss
        scheduler.step(monitored)

        record = {
            "epoch": epoch,
            "train_loss": running / max(seen, 1),
            "val_loss": val_loss,
            "val_task_losses": val_parts,
            "val_task_metrics": val_metrics,
            "monitored_metric": args.monitor,
            "monitored_value": monitored,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(record)
        print(json.dumps(record))

        ckpt_base = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "val_loss": val_loss,
            "val_eye_state_loss": val_parts["eye_state"],
            "val_eye_state_f1": val_metrics["eye_state"]["macro_f1"],
            "image_size": args.image_size,
            "tasks": TASKS,
            "num_classes": num_classes,
            "label_maps": maps,
            "loss_weights": loss_weights,
            "dropout": args.dropout,
        }
        torch.save({**ckpt_base, "optimizer_state": optimizer.state_dict()}, outdir / "last.pt")

        if monitored < best:
            best = monitored
            stale_epochs = 0
            torch.save(ckpt_base, outdir / "best.pt")
        else:
            stale_epochs += 1

        if args.early_stop_patience > 0 and stale_epochs >= args.early_stop_patience:
            print(f"Early stopping triggered at epoch {epoch} (no {args.monitor} improvement for {stale_epochs} epochs).")
            break

    with open(outdir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"Best {args.monitor} val loss: {best:.5f}; checkpoint: {outdir / 'best.pt'}")


if __name__ == "__main__":
    main()
