import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    from dataset import PupilDataset
    from model import TinyPupilNet
except ImportError:
    from .dataset import PupilDataset
    from .model import TinyPupilNet


def summarize_errors(errs):
    arr = np.asarray(errs, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean_norm_err": round(float(np.mean(arr)), 5),
        "median_norm_err": round(float(np.median(arr)), 5),
        "p95_norm_err": round(float(np.percentile(arr, 95)), 5),
        "mean_px_64w": round(float(np.mean(arr) * 64.0), 3),
        "within_2pct": round(float(np.mean(arr <= 0.02)), 4),
        "within_5pct": round(float(np.mean(arr <= 0.05)), 4),
        "within_10pct": round(float(np.mean(arr <= 0.10)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", default="splits_pupil")
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--checkpoint", default="runs/pupil/best.pt")
    ap.add_argument("--out", default="runs/pupil/eval_test.json")
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = TinyPupilNet(base=ckpt.get("base", 24)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    ds = PupilDataset(Path(args.split_dir) / f"{args.split}.csv", train=False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    all_errs = []
    by_src = defaultdict(list)
    with torch.no_grad():
        for x, y, srcs in loader:
            pred, _ = model(x.to(device))
            diff = pred.cpu() - y
            errs = torch.sqrt(diff[:, 0] ** 2 + (diff[:, 1] * 0.5) ** 2).numpy()
            all_errs.extend(errs.tolist())
            for s, e in zip(srcs, errs):
                by_src[s].append(float(e))

    report = {
        "checkpoint": args.checkpoint,
        "epoch": ckpt.get("epoch"),
        "split": args.split,
        "overall": summarize_errors(all_errs),
        "by_source": {s: summarize_errors(v) for s, v in sorted(by_src.items())},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
