export const IMAGE_SIZE = 96;
export const PLANE_SIZE = IMAGE_SIZE * IMAGE_SIZE;

/**
 * Reusable 96x96 NCHW float32 [0, 1] grayscale-replicated preprocessor.
 * Matches src/common.py: PIL Image.convert("L") -> Grayscale(3) -> Resize(96, 96) -> ToTensor().
 */
export class EyePreprocessor {
  constructor(maxBatch = 2) {
    this.maxBatch = maxBatch;
    this.canvas = document.createElement("canvas");
    this.canvas.width = IMAGE_SIZE;
    this.canvas.height = IMAGE_SIZE;
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: true });
    this.buffer = new Float32Array(maxBatch * 3 * PLANE_SIZE);
    this.plane = new Float32Array(PLANE_SIZE);
  }

  /**
   * @param {CanvasImageSource} source
   * @param {Array<{x1:number, y1:number, x2:number, y2:number}>} boxes
   * @param {Array<HTMLCanvasElement|null>} [previewCanvases]
   * @param {boolean} [mirrorX]
   */
  pack(source, boxes, previewCanvases = [], mirrorX = false) {
    const batch = Math.min(boxes.length, this.maxBatch);
    const needed = batch * 3 * PLANE_SIZE;
    const plane = this.plane;

    for (let b = 0; b < batch; b++) {
      const { x1, y1, x2, y2 } = boxes[b];
      const sw = Math.max(1, x2 - x1);
      const sh = Math.max(1, y2 - y1);

      this.ctx.save();
      this.ctx.clearRect(0, 0, IMAGE_SIZE, IMAGE_SIZE);
      if (mirrorX) {
        this.ctx.translate(IMAGE_SIZE, 0);
        this.ctx.scale(-1, 1);
      }
      this.ctx.drawImage(source, x1, y1, sw, sh, 0, 0, IMAGE_SIZE, IMAGE_SIZE);
      this.ctx.restore();

      const imgData = this.ctx.getImageData(0, 0, IMAGE_SIZE, IMAGE_SIZE);
      const rgba = imgData.data;

      for (let i = 0; i < PLANE_SIZE; i++) {
        const p = i * 4;
        const grayByte = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
        plane[i] = grayByte / 255.0;
        if (previewCanvases[b]) {
          const g = Math.round(grayByte);
          rgba[p] = g;
          rgba[p + 1] = g;
          rgba[p + 2] = g;
          rgba[p + 3] = 255;
        }
      }

      const base = b * 3 * PLANE_SIZE;
      this.buffer.set(plane, base);
      this.buffer.set(plane, base + PLANE_SIZE);
      this.buffer.set(plane, base + 2 * PLANE_SIZE);

      const preview = previewCanvases[b];
      if (preview) {
        const pctx = preview.getContext("2d");
        pctx.putImageData(imgData, 0, 0);
      }
    }

    return {
      data: this.buffer.subarray(0, needed),
      shape: [batch, 3, IMAGE_SIZE, IMAGE_SIZE],
    };
  }
}
