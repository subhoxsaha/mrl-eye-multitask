import argparse
import json
import subprocess
import sys
from pathlib import Path

DEFAULT_CANDIDATES = [
    {
        "id": "experiment_v2_best",
        "name": "Experiment v2 (Best · Ep 5 · 97.3% Val)",
        "checkpoint": "runs/experiment_v2/best.pt",
        "file": "eye_model.onnx",
        "description": "Balanced subject split, eye_state-monitored checkpoint",
    },
    {
        "id": "experiment_60_best",
        "name": "Experiment 60-Epoch (Best · Ep 5)",
        "checkpoint": "runs/experiment_60_epoch/best.pt",
        "file": "eye_model_60ep_best.onnx",
        "description": "60-epoch run best eye_state checkpoint",
    },
    {
        "id": "experiment_60_last",
        "name": "Experiment 60-Epoch (Final · Ep 50)",
        "checkpoint": "runs/experiment_60_epoch/last.pt",
        "file": "eye_model_60ep_last.onnx",
        "description": "Final epoch checkpoint from 60-epoch schedule",
    },
    {
        "id": "experiment_v1_best",
        "name": "Baseline v1 (Ep 1)",
        "checkpoint": "runs/experiment/best.pt",
        "file": "eye_model_v1.onnx",
        "description": "Initial baseline run checkpoint",
    },
]


def main():
    ap = argparse.ArgumentParser(description="Export all available checkpoints to web/public/models and write models.json")
    ap.add_argument("--out-dir", default="web/public/models")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    export_script = Path(__file__).resolve().parent / "export_onnx.py"

    registry = []
    for entry in DEFAULT_CANDIDATES:
        ckpt = Path(entry["checkpoint"])
        if not ckpt.is_file():
            print(f"Skipping missing checkpoint: {ckpt}")
            continue

        out_onnx = out_dir / entry["file"]
        cmd = [
            sys.executable,
            str(export_script),
            "--checkpoint",
            str(ckpt),
            "--out",
            str(out_onnx),
            "--opset",
            str(args.opset),
        ]
        if args.no_verify:
            cmd.append("--no-verify")

        print(f"\n==> Exporting {ckpt} -> {out_onnx}")
        subprocess.run(cmd, check=True)
        registry.append({
            "id": entry["id"],
            "name": entry["name"],
            "file": entry["file"],
            "description": entry["description"],
        })

    if not registry:
        raise SystemExit("No checkpoints found to export.")

    manifest_path = out_dir / "models.json"
    manifest_path.write_text(json.dumps({"models": registry}, indent=2) + "\n")
    print(f"\nWrote {manifest_path} ({len(registry)} models).")


if __name__ == "__main__":
    main()
