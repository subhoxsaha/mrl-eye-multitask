# GitHub & Vercel Deployment Guide

This guide covers deploying the `web/` browser WebGPU/WASM application on **GitHub + Vercel**, including environment variables, multi-model ONNX exports, and security/deployment protection.

---

## 1. Export Models Before Committing

Large training datasets (`dataset/`) and raw PyTorch checkpoints (`runs/**/*.pt`) are excluded in [`.gitignore`](../.gitignore). Export your trained checkpoints to ONNX inside `web/public/models/` so Vercel bundles them cleanly:

```bash
# Export all available trained checkpoints and generate web/public/models/models.json
python src/export_web_models.py
```

Or export a single checkpoint:

```bash
python src/export_onnx.py \
  --checkpoint runs/experiment_v2/best.pt \
  --out web/public/models/eye_model.onnx
```

Verify `web/public/models/` contains `models.json`, `label_maps.json`, and your `.onnx` file(s) (`~3.6 MB` each).

---

## 2. Initialize & Push to GitHub

```bash
git init -b main
git status   # Confirm dataset/ and *.pt are ignored
git add .
git commit -m "Add MRL Eye multi-task pipeline and WebGPU web app"

# Create GitHub repo and push (using GitHub CLI)
gh repo create mrl-eye-multitask --private --source=. --remote=origin --push
```

### Recommended GitHub Branch Protection
In GitHub **Settings → Branches → Add branch protection rule** for `main`:
- Enable **Require a pull request before merging**.
- Enable **Require status checks to pass before merging** and select `web-build` and `python-check` from [`.github/workflows/ci-web.yml`](../.github/workflows/ci-web.yml).

---

## 3. Environment Variables (`web/.env*`)

See [`web/.env.example`](../web/.env.example):

| Variable | Default | Purpose |
|---|---|---|
| `VITE_APP_TITLE` | `MRL Eye Multi-Task` | Page and header title |
| `VITE_EXECUTION_PROVIDER` | `auto` | `auto` (WebGPU then WASM), `webgpu`, or `wasm` |
| `VITE_MODEL_URL` | `./models/eye_model.onnx` | Fallback ONNX URL if `models.json` is absent |
| `VITE_MODELS_MANIFEST_URL` | `./models/models.json` | Model selector registry JSON |
| `VITE_LABEL_MAPS_URL` | `./models/label_maps.json` | Class index mapping JSON |
| `VITE_FACE_LANDMARKER_URL` | *(Google Storage CDN)* | Optional local path (e.g. `./models/face_landmarker.task`) for air-gapped hosting |

**Security rules for env vars:**
- Never put API keys, tokens, or secrets into `VITE_*` variables—Vite embeds them into public browser JavaScript.
- Put local overrides in `web/.env.local` (gitignored).
- On Vercel, configure environment variables under **Project Settings → Environment Variables**, scoped separately for **Production**, **Preview**, and **Development** (`vercel env pull .env.local` syncs development values locally).

---

## 4. Deploy to Vercel

### Option A: Vercel Git Integration (Recommended)
1. Import the GitHub repository in the Vercel Dashboard.
2. Set **Root Directory** to `web` (Vercel automatically detects Vite + [`web/vercel.json`](../web/vercel.json)).
3. Leave Build Command as `npm run build` and Output Directory as `dist`.
4. Every PR automatically receives a Preview URL, and pushes to `main` deploy to Production.

### Option B: GitHub Actions Prebuilt Deploy ([`.github/workflows/deploy-vercel.yml`](../.github/workflows/deploy-vercel.yml))
1. Link locally inside `web/` (`vercel link` -> creates `.vercel/project.json`, gitignored).
2. Add three **GitHub Actions Repository Secrets**:
   - `VERCEL_TOKEN`: Vercel account/team token
   - `VERCEL_ORG_ID`: from `web/.vercel/project.json`
   - `VERCEL_PROJECT_ID`: from `web/.vercel/project.json`
3. Push to `main` (or run the workflow manually via `workflow_dispatch`).

---

## 5. Protection & Security Configuration

### HTTP Security Headers ([`web/vercel.json`](../web/vercel.json))
All routes serve:
- `Content-Security-Policy`: Restricts scripts to `'self' 'wasm-unsafe-eval' blob:`, workers to `'self' blob:`, connections to `'self'` + MediaPipe model/WASM origins, and blocks framing (`frame-ancestors 'none'`) and `<object>` embeds.
- `Permissions-Policy`: `camera=(self), microphone=(), geolocation=()` (permits webcam access only on your origin).
- `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: strict-origin-when-cross-origin`.
- Explicit `application/wasm`, `application/javascript`, and `application/octet-stream` MIME headers with immutable caching for `.wasm`, `.mjs`, and `.onnx` files.

### Vercel Deployment Protection
In **Vercel Dashboard → Project Settings → Deployment Protection**:
- Enable **Standard Protection** (or **All Deployments**) with **Vercel Authentication** so preview URLs require team login before public exposure.
- For automated CI checks against protected previews, generate a **Protection Bypass for Automation** secret (`VERCEL_AUTOMATION_BYPASS_SECRET` in GitHub Secrets) and pass it via header `x-vercel-protection-bypass` without disabling protection.
- If you enable **Vercel Toolbar** on protected previews and keep strict CSP, add `https://vercel.live` to `script-src`/`connect-src`/`frame-src` as documented in Vercel's CSP guide.

### Client-Side Privacy Guarantee
- All video frames and uploaded images stay inside the visitor's browser memory (WebGPU/WASM). Nothing is uploaded to any server.
- Browser `getUserMedia` webcam capture requires **HTTPS** in production (automatically provided by Vercel) or `localhost` in local dev.
