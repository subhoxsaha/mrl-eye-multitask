import { cpSync, existsSync, mkdirSync, readdirSync, rmSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");

const ORT_RUNTIME_FILES = new Set([
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.wasm",
  "ort-wasm-simd-threaded.jsep.mjs",
  "ort-wasm-simd-threaded.jsep.wasm",
  "ort-wasm-simd-threaded.asyncify.mjs",
  "ort-wasm-simd-threaded.asyncify.wasm",
]);

function syncDir(srcDir, dstDir, filterFn) {
  if (!existsSync(srcDir)) return 0;
  rmSync(dstDir, { recursive: true, force: true });
  mkdirSync(dstDir, { recursive: true });
  let count = 0;
  for (const entry of readdirSync(srcDir, { withFileTypes: true })) {
    if (!entry.isFile() || !filterFn(entry.name)) continue;
    cpSync(join(srcDir, entry.name), join(dstDir, entry.name));
    count += 1;
  }
  return count;
}

const ortCopied = syncDir(
  join(root, "node_modules", "onnxruntime-web", "dist"),
  join(root, "public", "ort"),
  (name) => ORT_RUNTIME_FILES.has(name),
);

const mpCopied = syncDir(
  join(root, "node_modules", "@mediapipe", "tasks-vision", "wasm"),
  join(root, "public", "mediapipe", "wasm"),
  () => true,
);

console.log(`Synced runtime assets: ort=${ortCopied} files, mediapipe=${mpCopied} files`);
