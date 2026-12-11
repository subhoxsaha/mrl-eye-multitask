import argparse
import inspect
from pathlib import Path
import numpy as np
import torch

try:
    from common import TASKS
    from model import MultiTaskMobileNet
except ImportError:
    from .common import TASKS
    from .model import MultiTaskMobileNet


class OrderedOutputs(torch.nn.Module):
    def __init__(self, model, tasks):
        super().__init__()
        self.model = model
        self.tasks = list(tasks)

    def forward(self, x):
        y = self.model(x)
        return tuple(y[k] for k in self.tasks)


def verify_onnx(onnx_path, wrapper, tasks, image_size):
    try:
        import onnx
        onnx_model = onnx.load(str(onnx_path))
        onnx.checker.check_model(onnx_model)
    except ImportError:
        print("Skipping onnx.checker (onnx package not installed).")

    try:
        import onnxruntime as ort
    except ImportError:
        print("Skipping onnxruntime parity check (onnxruntime not installed).")
        return

    wrapper.eval()
    rng = np.random.default_rng(0)
    sample = rng.random((2, 3, image_size, image_size), dtype=np.float32)
    with torch.no_grad():
        pt_outs = [t.cpu().numpy() for t in wrapper(torch.from_numpy(sample))]

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_outs = sess.run(tasks, {"eye_image": sample})

    max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_outs, ort_outs))
    if max_diff > 1e-3:
        raise RuntimeError(f"ONNX output diverges from PyTorch (max_abs_diff={max_diff}).")
    print(f"ONNX Runtime parity check passed (max abs diff: {max_diff:.2e}).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-verify", action="store_true", help="skip ONNX checker and ORT parity check")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    tasks = ckpt.get("tasks", TASKS)
    maps = ckpt["label_maps"]
    num_classes = ckpt.get("num_classes", {k: len(maps[k]) for k in tasks})
    dropout = ckpt.get("dropout", 0.2)
    image_size = ckpt["image_size"]

    model = MultiTaskMobileNet(False, dropout=dropout, num_classes=num_classes, tasks=tasks)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    wrapper = OrderedOutputs(model, tasks)
    wrapper.eval()
    dummy = torch.zeros(1, 3, image_size, image_size)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    export_kwargs = dict(
        input_names=["eye_image"],
        output_names=tasks,
        dynamic_axes={"eye_image": {0: "batch"}, **{k: {0: "batch"} for k in tasks}},
        opset_version=args.opset,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(wrapper, dummy, str(out_path), **export_kwargs)
    print(f"Exported {out_path}; input float32 [N,3,{image_size},{image_size}] in [0,1].")

    if not args.no_verify:
        verify_onnx(out_path, wrapper, tasks, image_size)


if __name__ == "__main__":
    main()
