---
noteId: "3a194840f54511f19c66c9ca4fe99869"
tags: []

---

# Model Benchmark Report

Benchmarked using [`src/benchmark_models.py`](../src/benchmark_models.py) on `splits/test.csv` (**12,750 images** across **5 unseen subjects**: `s0008`, `s0010`, `s0014`, `s0017`, `s0021`) with ONNX Runtime (`CPUExecutionProvider`). Full raw metrics are stored in [`runs/benchmark_results.json`](../runs/benchmark_results.json).

## 1. Accuracy & F1 Across All 6 Tasks

| Model | Size | Eye Acc | Eye F1 | Eye AUC | Glasses F1 | Sensor F1 | Gender F1 | Refl F1 | Light F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `experiment_v2_best` (Ep 5) | 3.58 MB | 0.9839 | 0.9839 | **0.9988** | **0.9978** | 0.9926 | **0.8192** | **0.7640** | **0.6741** |
| `experiment_60_best` (Ep 5) | 3.58 MB | 0.9839 | 0.9839 | **0.9988** | **0.9978** | 0.9926 | **0.8192** | **0.7640** | **0.6741** |
| `experiment_60_last` (Ep 50) | 3.58 MB | **0.9851** | **0.9851** | 0.9986 | 0.9950 | **0.9959** | 0.7713 | 0.7139 | 0.6392 |
| `experiment_v1_best`* (Ep 1) | 3.58 MB | 0.9905* | 0.9905* | 0.9996* | 0.9977* | 0.9731* | 0.4582 | 0.7742* | 0.7884* |

*\*Important split caveat for `experiment_v1_best`*: `v1` was trained on the original unbalanced split before `splits/` was regenerated, so `s0008`, `s0010`, and `s0021` were in `v1`'s training set (leaked), whereas unseen female subject `s0017` scored `0.4877` `gender` ROC-AUC (`5 / 1,648` female images detected).

## 2. Per-Subject `eye_state` Accuracy (`experiment_v2_best`)

| Subject | Samples | Accuracy | Macro-F1 | Notes |
|---|---:|---:|---:|---|
| `s0008` | 832 | 0.9964 | 0.4991 | Single-class subject (`eye_state=0` only in dataset) |
| `s0010` | 399 | 0.9875 | 0.9782 | — |
| `s0014` | 8,884 | 0.9942 | 0.9940 | Includes sensors 1, 2, and 3 |
| `s0017` | 1,648 | 1.0000 | 1.0000 | Unseen female subject |
| `s0021` | 987 | 0.8531 | 0.7723 | Hardest unseen subject (`experiment_60_last` reaches 0.8906) |

## 3. ONNX Runtime CPU Latency (150 runs, 20 warmup)

| Model | Batch=1 Mean (p95) | Batch=2 Mean (p95) | Batch=2 Throughput | Batch=32 Mean (p95) | Batch=32 Throughput |
|---|---:|---:|---:|---:|---:|
| `experiment_v2_best` | 0.413 ms (0.431) | 0.477 ms (0.576) | 4,188.6 img/s | 2.923 ms (3.560) | 10,947.6 img/s |
| `experiment_60_best` | 0.369 ms (0.440) | 0.481 ms (0.549) | 4,154.5 img/s | 3.345 ms (3.619) | 9,567.1 img/s |
| `experiment_60_last` | **0.367 ms** (0.474) | **0.462 ms** (0.518) | **4,326.8 img/s** | **2.854 ms** (3.276) | **11,211.5 img/s** |
| `experiment_v1_best` | 0.356 ms (0.405) | 0.478 ms (0.586) | 4,182.1 img/s | 3.373 ms (4.041) | 9,486.7 img/s |

**Recommendation**: Use **`experiment_v2_best` (`eye_model.onnx`)** as the default production model—it achieves the best overall multi-task balance (`0.9839` eye-state F1, `0.9988` ROC-AUC, `0.9978` glasses F1, `0.8192` gender F1, `0.7640` reflection F1) at `< 0.5 ms` per batched eye-pair on CPU.

To reproduce:
```bash
python3 src/benchmark_models.py
```
