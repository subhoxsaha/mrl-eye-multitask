import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image

TASKS = ["gender", "glasses", "eye_state", "reflection", "lighting", "sensor"]


def softmax(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def macro_f1(y_true, y_pred, n_classes):
    f1s = []
    for c in range(n_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def binary_roc_auc(y_true, y_score):
    """Exact ROC-AUC via rank averaging (handles ties, no sklearn dependency)."""
    pos = y_true == 1
    n_pos = int(np.sum(pos))
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.empty(len(y_score), dtype=np.float64)
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    rank_sum_pos = float(np.sum(ranks[pos]))
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def confusion(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm.tolist()


def resolve_path(raw_path, data_dir):
    p = Path(raw_path)
    if not p.is_absolute():
        return data_dir / p
    if p.exists():
        return p
    cand = data_dir / p.parent.name / p.name
    return cand if cand.exists() else p


def load_test_cache(csv_path, data_dir, label_maps, image_size=96):
    with open(csv_path, "r", newline="") as f:
        rows = list(csv.DictReader(f))

    n = len(rows)
    gray_images = np.empty((n, image_size, image_size), dtype=np.uint8)
    targets = {t: np.empty(n, dtype=np.int64) for t in TASKS}
    subjects = []

    for idx, row in enumerate(rows):
        p = resolve_path(row["path"], data_dir)
        with Image.open(p) as im:
            g = im.convert("L").resize((image_size, image_size), Image.BILINEAR)
            gray_images[idx] = np.asarray(g, dtype=np.uint8)
        subjects.append(row["subject"])
        for t in TASKS:
            targets[t][idx] = label_maps[t][str(int(row[t]))]

    return gray_images, targets, subjects


def benchmark_latency(sess, image_size, batches=(1, 2, 32), warmup=20, runs=150):
    input_name = sess.get_inputs()[0].name
    rng = np.random.default_rng(42)
    stats = {}
    for bs in batches:
        sample = rng.random((bs, 3, image_size, image_size), dtype=np.float32)
        for _ in range(warmup):
            sess.run(None, {input_name: sample})
        times_ms = []
        for _ in range(runs):
            t0 = time.perf_counter()
            sess.run(None, {input_name: sample})
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(times_ms, dtype=np.float64)
        mean_ms = float(np.mean(arr))
        stats[str(bs)] = {
            "mean_ms": round(mean_ms, 3),
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "throughput_ips": round(float(bs / (mean_ms / 1000.0)), 1),
        }
    return stats


def evaluate_model(onnx_path, gray_images, targets, subjects, label_maps, batch_size=64):
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    output_names = [o.name for o in sess.get_outputs()]

    n = len(gray_images)
    probs_all = {t: [] for t in output_names}
    t0 = time.perf_counter()
    for start in range(0, n, batch_size):
        chunk = gray_images[start:start + batch_size].astype(np.float32) / 255.0
        nchw = np.repeat(chunk[:, None, :, :], 3, axis=1)
        outs = sess.run(output_names, {input_name: nchw})
        for name, logits in zip(output_names, outs):
            probs_all[name].append(softmax(logits))
    eval_sec = time.perf_counter() - t0

    task_metrics = {}
    eye_preds = None
    for t in output_names:
        p = np.concatenate(probs_all[t], axis=0)
        pred = np.argmax(p, axis=1)
        y = targets[t]
        n_cls = len(label_maps[t])
        m = {
            "accuracy": round(float(np.mean(pred == y)), 5),
            "macro_f1": round(macro_f1(y, pred, n_cls), 5),
            "confusion_matrix": confusion(y, pred, n_cls),
        }
        if n_cls == 2:
            auc = binary_roc_auc(y, p[:, 1])
            if auc is not None:
                m["roc_auc"] = round(auc, 5)
        task_metrics[t] = m
        if t == "eye_state":
            eye_preds = pred

    # Per-subject eye_state breakdown
    subj_indices = defaultdict(list)
    for idx, s in enumerate(subjects):
        subj_indices[s].append(idx)
    per_subject_eye = {}
    for s in sorted(subj_indices):
        idxs = np.array(subj_indices[s], dtype=np.int64)
        yt = targets["eye_state"][idxs]
        yp = eye_preds[idxs]
        per_subject_eye[s] = {
            "n": int(len(idxs)),
            "accuracy": round(float(np.mean(yt == yp)), 5),
            "macro_f1": round(macro_f1(yt, yp, 2), 5),
        }

    image_size = int(sess.get_inputs()[0].shape[2])
    latency = benchmark_latency(sess, image_size)

    return {
        "file": str(onnx_path),
        "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
        "eval_seconds": round(eval_sec, 2),
        "tasks": task_metrics,
        "per_subject_eye_state": per_subject_eye,
        "latency_cpu_ort": latency,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="dataset/mrlEyes_2018_01")
    ap.add_argument("--split-dir", default="splits")
    ap.add_argument("--models-dir", default="web/public/models")
    ap.add_argument("--out", default="runs/benchmark_results.json")
    ap.add_argument("--image-size", type=int, default=96)
    args = ap.parse_args()

    split_dir = Path(args.split_dir)
    models_dir = Path(args.models_dir)
    with open(split_dir / "label_maps.json", "r") as f:
        label_maps = json.load(f)
    with open(models_dir / "models.json", "r") as f:
        registry = json.load(f)["models"]

    t_load = time.perf_counter()
    gray_images, targets, subjects = load_test_cache(
        split_dir / "test.csv", Path(args.data_dir), label_maps, args.image_size
    )
    print(f"Loaded {len(gray_images):,} test images ({len(set(subjects))} subjects) in {time.perf_counter() - t_load:.2f}s")

    results = {
        "test_split": {
            "images": len(gray_images),
            "subjects": sorted(set(subjects)),
        },
        "models": [],
    }

    for entry in registry:
        onnx_path = models_dir / entry["file"]
        if not onnx_path.is_file():
            print(f"Skipping missing {onnx_path}")
            continue
        print(f"Benchmarking {entry['id']} ({onnx_path.name})...")
        res = evaluate_model(onnx_path, gray_images, targets, subjects, label_maps)
        results["models"].append({
            "id": entry["id"],
            "name": entry["name"],
            "description": entry["description"],
            **res,
        })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved full benchmark to {out_path}")

    print("\n=== SUMMARY (Held-out Test Split) ===")
    header = f"{'Model':34s} | {'Eye Acc':7s} | {'Eye F1':7s} | {'Eye AUC':7s} | {'Glass F1':8s} | {'Refl F1':7s} | {'Light F1':8s} | {'B=2 ms':7s} | {'B=2 FPS':7s}"
    print(header)
    print("-" * len(header))
    for m in results["models"]:
        t = m["tasks"]
        b2 = m["latency_cpu_ort"]["2"]
        print(
            f"{m['id']:34s} | "
            f"{t['eye_state']['accuracy']:7.4f} | "
            f"{t['eye_state']['macro_f1']:7.4f} | "
            f"{t['eye_state'].get('roc_auc', 0.0):7.4f} | "
            f"{t['glasses']['macro_f1']:8.4f} | "
            f"{t['reflection']['macro_f1']:7.4f} | "
            f"{t['lighting']['macro_f1']:8.4f} | "
            f"{b2['mean_ms']:7.2f} | "
            f"{b2['throughput_ips']:7.1f}"
        )


if __name__ == "__main__":
    main()
