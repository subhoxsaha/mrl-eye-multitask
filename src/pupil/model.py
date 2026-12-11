import torch
from torch import nn


class DepthwiseBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, dilation=1, residual=True):
        super().__init__()
        self.use_res = residual and stride == 1 and in_ch == out_ch
        pad = dilation
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=pad, dilation=dilation, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU6(inplace=True),
        )

    def forward(self, x):
        out = self.net(x)
        return x + out if self.use_res else out


class SpatialSoftArgmax2D(nn.Module):
    """Differentiable 2D soft-argmax returning normalized (u, v) in [0, 1]."""

    def __init__(self, height=16, width=32):
        super().__init__()
        self.height = height
        self.width = width
        # Sub-pixel bin centers: (i + 0.5) / N
        xs = (torch.arange(width, dtype=torch.float32) + 0.5) / width
        ys = (torch.arange(height, dtype=torch.float32) + 0.5) / height
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("grid_x", grid_x.reshape(1, height * width))
        self.register_buffer("grid_y", grid_y.reshape(1, height * width))

    def forward(self, logits):
        # logits: [N, 1, H, W]
        n = logits.shape[0]
        flat = logits.reshape(n, self.height * self.width)
        probs = torch.softmax(flat, dim=1)
        u = torch.sum(probs * self.grid_x, dim=1, keepdim=True)
        v = torch.sum(probs * self.grid_y, dim=1, keepdim=True)
        return torch.cat([u, v], dim=1), probs.reshape(n, 1, self.height, self.width)


class TinyPupilNet(nn.Module):
    """
    Lightweight 2:1 grayscale pupil-center detector (~52k params, ~220 KB ONNX).
    Input : [N, 1, 32, 64] float32 in [0, 1]
    Output: coords [N, 2] (u, v) in [0, 1], probs [N, 1, 16, 32]
    """

    def __init__(self, base=24):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, base, 3, stride=2, padding=1, bias=False),  # 32x64 -> 16x32
            nn.BatchNorm2d(base),
            nn.ReLU6(inplace=True),
        )
        self.blocks = nn.Sequential(
            DepthwiseBlock(base, base * 2, stride=1),
            DepthwiseBlock(base * 2, base * 2, stride=1),
            DepthwiseBlock(base * 2, base * 3, stride=1, dilation=2),
            DepthwiseBlock(base * 3, base * 3, stride=1),
            DepthwiseBlock(base * 3, base * 3, stride=1, dilation=2),
            DepthwiseBlock(base * 3, base * 2, stride=1),
        )
        self.head = nn.Conv2d(base * 2, 1, kernel_size=1)
        self.soft_argmax = SpatialSoftArgmax2D(height=16, width=32)

    def forward(self, x):
        feat = self.blocks(self.stem(x))
        logits = self.head(feat)
        coords, heat_probs = self.soft_argmax(logits)
        return coords, heat_probs
