# MRL Eye Intelligence — Multi-task PyTorch

A subject-independent multi-task classifier for the MRL Eye dataset.

## Tasks
- gender (dataset annotation)
- glasses
- eye_state (primary task)
- reflection
- lighting
- sensor

The model uses a MobileNetV3-Small shared backbone and six classification heads.
It is a dataset-attribute classifier, **not** a medical diagnosis or future disease predictor.

## 0. Environment (Fedora)
Use your existing Python virtual environment if desired.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PyTorch is already installed with CUDA support, avoid reinstalling it unnecessarily.
Check:
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## 1. Dataset layout
Point `--data-dir` at the folder containing the PNG images. The automatic manifest builder supports the common MRL filename structure:

`s0001_00001_0_0_1_0_0_1.png`

That is interpreted as:
`subject_imageid_gender_glasses_eye_state_reflection_lighting_sensor.png`

If your annotation guide uses a different filename convention, use the CSV route below rather than guessing labels.

```bash
python src/make_manifest.py --data-dir /path/to/mrlEyes_2018_01 --out manifest.csv
```

Or create `manifest.csv` with these exact columns:
`subject,path,gender,glasses,eye_state,reflection,lighting,sensor`

`path` may be absolute or relative to `--data-dir`. The manifest builder writes paths relative to `--data-dir` by default (pass `--absolute` for absolute paths).

## 2. Subject-independent split
```bash
python src/make_splits.py --manifest manifest.csv --out-dir splits --seed 42
```
Default split is 70% train, 15% validation, 15% test by subject. Images belonging to a subject are kept together. Inspect `splits/split_summary.json` before training.

## 3. Train
Start with a small batch on an 8 GB RAM machine:
```bash
python src/train.py \
  --data-dir /path/to/mrlEyes_2018_01 \
  --split-dir splits \
  --out-dir runs/mobilenetv3 \
  --epochs 35 --batch-size 32 --workers 2 --image-size 96
```

Optional ImageNet initialization (downloads weights if not cached):
```bash
... --pretrained
```

If CUDA runs out of memory, use `--batch-size 16`. If RAM pressure is high, use `--workers 0`.

## 4. Evaluate held-out subjects
```bash
python src/evaluate.py \
  --data-dir /path/to/mrlEyes_2018_01 \
  --split-dir splits \
  --checkpoint runs/mobilenetv3/best.pt \
  --out-dir runs/mobilenetv3/test
```
Reports accuracy, macro-F1, per-class precision/recall/F1, confusion matrices, and eye-state ROC-AUC where possible.

## 5. Export ONNX
```bash
python src/export_onnx.py \
  --checkpoint runs/mobilenetv3/best.pt \
  --out runs/mobilenetv3/mrl_eye_multitask.onnx
```
The ONNX input is float32 `[N,3,96,96]`, normalized to `[0,1]`.
Outputs are logits in this order:
`gender, glasses, eye_state, reflection, lighting, sensor`.

## 6. Desktop webcam (automatic two-eye detection)
```bash
python src/webcam.py \
  --checkpoint runs/experiment_v2/best.pt \
  --camera 0
```
Automatically detects the primary face and both left/right eye regions with OpenCV Haar cascades (`TwoEyeTracker`), maintaining face-anchored square eye crops during blinks (`[trk]`) and classifying both eyes in one batched pass.
- Press `q` to quit, `r` to reset tracker calibration, `m` to toggle horizontal mirror view.
- Pass `--mirror` for selfie mode, a video file path to `--camera`, or `--roi X Y W H` to force a fixed crop.
- On Wayland GNOME if Qt HighGUI warns about Wayland, prefix with `QT_QPA_PLATFORM=wayland` (or `QT_QPA_PLATFORM=xcb`).

## 7. Browser WebGPU app & GitHub/Vercel deployment
Export all available checkpoints for the browser model selector:
```bash
python src/export_web_models.py
```
Then run or deploy the Vite app in [`web/`](web/README.md) (`Live`, `Mouse`, `Disease`, `Benchmarks`, and `Specs` views):
- **Mouse tab**: Hands-free cursor controlled by face center & head movement (`OneEuroFilter`, blink-transition lock, `2.8 s` static auto-recenter) with click triggers powered by the active tiny `eye_model*.onnx` (`eye_state` head) and/or dwell timer.
- **Full deployment docs**: CI, Vercel configuration, environment variables, and CSP/headers are documented in [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

## 8. Companion Android App
The standalone system-wide Android Head Mouse application (small floating screen bubble, foreground notification controls, minimal settings UI, Accessibility gesture clicker, and OTA APK/ONNX updates) lives in [`subhoxsaha/head-mouse-android`](https://github.com/subhoxsaha/head-mouse-android). See [`android/README.md`](android/README.md) for basic Android ONNX integration notes.

## License
This repository is dedicated to the public domain under the [CC0 1.0 Universal](LICENSE) license.

## Important dataset and evaluation notes
- The filename parser is intentionally strict. It refuses unexpected names instead of silently assigning wrong labels.
- Verify `manifest.csv` and `split_summary.json` before training.
- Subject-independent splitting reduces identity leakage, but 37 subjects is still a small number of independent people. Report subject-level limitations and consider repeated grouped cross-validation for research.
- Use eye-state F1, recall, confusion matrix, and ROC-AUC—not accuracy alone.
- Gender is a dataset-provided binary annotation, not a reliable inference of a person's gender identity.
- This dataset does not contain eye disease labels. Do not describe its outputs as disease detection or future disease prediction.
