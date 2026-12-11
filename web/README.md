# MRL Eye Multi-Task — Browser WebGPU App

Pure-black, mobile-friendly browser application running client-side two-eye detection and 6-head inference via **ONNX Runtime Web** (`WebGPU` with automatic `WASM` fallback) and **MediaPipe FaceLandmarker**.

## Features
- **Pure Black Responsive UI**: High-contrast `#000000` UI adapted for desktop, tablets, and mobile phones (front/rear camera switcher, touch-friendly controls, `100dvh` safe-area layout).
- **Multi-Model Selector**: Switch live between exported ONNX checkpoints listed in `public/models/models.json`, or load any local `.onnx` file directly in the browser via **Load .onnx**.
- **Automatic Two-Eye Tracking**: Uses `FaceLandmarker` eye-corner span sizing + One-Euro smoothing and batched `[2, 3, 96, 96]` inference in `[0.0, 1.0]` grayscale-replicated format matching [`../src/common.py`](../src/common.py).
- **Protected & Self-Hosted**: Includes strict CSP, `Permissions-Policy`, `.wasm`/`.onnx` MIME headers in [`vercel.json`](vercel.json), self-hosted ORT & MediaPipe WASM runtimes, and Docker/Nginx packaging.

## 1. Export Models

From the repo root (`mrl_eye_multitask/`):

```bash
# Export all trained checkpoints in runs/ and generate web/public/models/models.json
python src/export_web_models.py
```

## 2. Environment Variables

Copy [`web/.env.example`](.env.example) to `.env.local` if you need custom overrides:

```bash
cd web
cp .env.example .env.local
```

## 3. Local Development & Production Build

```bash
cd web
npm install        # syncs ORT & MediaPipe WASM files into public/
npm run dev        # Vite dev server on http://localhost:5173
npm run build      # Production bundle in web/dist/
npm run preview    # Preview production bundle on http://localhost:8080
```

## 4. Deploy (GitHub + Vercel or Docker)

See [`../docs/DEPLOYMENT.md`](../docs/DEPLOYMENT.md) for full instructions on:
- GitHub repository setup, `.gitignore`, and CI checks ([`../.github/workflows/ci-web.yml`](../.github/workflows/ci-web.yml))
- Vercel deployment (Git integration with Root Directory `web` or [`../.github/workflows/deploy-vercel.yml`](../.github/workflows/deploy-vercel.yml))
- Security headers, CSP, environment scoping, and Vercel Deployment Protection
- Docker + Nginx serving (`docker build -t mrl-eye-web . && docker run -p 8080:8080 mrl-eye-web`)
