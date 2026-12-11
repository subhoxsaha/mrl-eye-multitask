import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt

try:
    from common import TASKS, EyeDataset
    from model import MultiTaskMobileNet
except ImportError:
    from .common import TASKS, EyeDataset
    from .model import MultiTaskMobileNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split-dir", default="splits")
    ap.add_argument("--split", choices=["test", "val", "train"], default="test")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-dir", default="evaluation")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    maps = ckpt["label_maps"]
    tasks = ckpt.get("tasks", TASKS)
    num_classes = ckpt.get("num_classes", {k: len(maps[k]) for k in tasks})
    dropout = ckpt.get("dropout", 0.2)

    ds = EyeDataset(Path(args.split_dir) / f"{args.split}.csv", args.data_dir, maps, ckpt["image_size"], False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")

    model = MultiTaskMobileNet(False, dropout=dropout, num_classes=num_classes, tasks=tasks).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    ys = {k: [] for k in tasks}
    ps = {k: [] for k in tasks}
    probs = {k: [] for k in tasks}
    with torch.no_grad():
        for x, y in loader:
            out = model(x.to(device, non_blocking=True))
            for k in tasks:
                ys[k].extend(y[k].numpy().tolist())
                probs[k].extend(torch.softmax(out[k], dim=1).cpu().numpy().tolist())
                ps[k].extend(out[k].argmax(1).cpu().numpy().tolist())

    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    report = {}

    for k in tasks:
        ordered_items = sorted(maps[k].items(), key=lambda kv: kv[1])
        target_names = [raw for raw, _ in ordered_items]
        labels = [idx for _, idx in ordered_items]

        report[k] = {
            "accuracy": float(accuracy_score(ys[k], ps[k])),
            "macro_f1": float(f1_score(ys[k], ps[k], average="macro", zero_division=0)),
            "classification_report": classification_report(
                ys[k],
                ps[k],
                labels=labels,
                target_names=target_names,
                output_dict=True,
                zero_division=0,
            ),
        }
        if len(labels) == 2 and len(set(ys[k])) == 2:
            report[k]["roc_auc"] = float(roc_auc_score(ys[k], np.array(probs[k])[:, 1]))

        cm = confusion_matrix(ys[k], ps[k], labels=labels)
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{k} confusion matrix ({args.split})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_xticks(range(len(labels)), target_names)
        ax.set_yticks(range(len(labels)), target_names)
        thresh = cm.max() / 2.0 if cm.size else 0.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "white" if cm[i, j] > thresh else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color)
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(outdir / f"{k}_confusion.png", dpi=150)
        plt.close(fig)

    with open(outdir / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    print(
        json.dumps(
            {
                k: {m: v for m, v in report[k].items() if m in ("accuracy", "macro_f1", "roc_auc")}
                for k in tasks
            },
            indent=2,
        )
    )
    print(f"Full reports and confusion matrices: {outdir.resolve()}")


if __name__ == "__main__":
    main()
