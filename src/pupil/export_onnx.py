import argparse
import inspect
from pathlib import Path
import numpy as np
import torch

try:
    from model import TinyPupilNet
except ImportError:
    from .model import TinyPupilNet


class PupilCoordsOnly(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        coords, _ = self.model(x)
        return coords


def verify_onnx(onnx_path, wrapper):
    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(onnx.load(str(onnx_path)))
    rng = np.random.default_rng(0)
    sample = rng.random((2, 1, 32, 64), dtype=np.float32)
    with torch.no_grad():
        pt_out = wrapper(torch.from_numpy(sample)).cpu().numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["pupil_uv"], {"eye_crop": sample})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    if max_diff > 1e-4:
        raise RuntimeError(f"ONNX parity divergence: max_abs_diff={max_diff}")
    print(f"ONNX parity check passed (max abs diff: {max_diff:.2e}).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="runs/pupil/best.pt")
    ap.add_argument("--out", default="web/public/models/pupil_model.onnx")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = TinyPupilNet(base=ckpt.get("base", 24))
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    wrapper = PupilCoordsOnly(model)
    wrapper.eval()
    dummy = torch.zeros(1, 1, 32, 64)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    kwargs = dict(
        input_names=["eye_crop"],
        output_names=["pupil_uv"],
        dynamic_axes={"eye_crop": {0: "batch"}, "pupil_uv": {0: "batch"}},
        opset_version=args.opset,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False

    torch.onnx.export(wrapper, dummy, str(out_path), **kwargs)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Exported {out_path} ({size_kb:.1f} KB); input [N,1,32,64] -> pupil_uv [N,2] in [0,1].")
    verify_onnx(out_path, wrapper)


if __name__ == "__main__":
    main()
