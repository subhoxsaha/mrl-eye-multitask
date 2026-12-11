from pathlib import Path
import json
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

TASKS = ["gender", "glasses", "eye_state", "reflection", "lighting", "sensor"]
NUM_CLASSES = {
    "gender": 2,
    "glasses": 2,
    "eye_state": 2,
    "reflection": 3,
    "lighting": 2,
    "sensor": 3,
}

# Human-readable labels matching dataset/mrlEyes_2018_01/annotation.txt
LABEL_NAMES = {
    "gender": {"0": "male", "1": "female"},
    "glasses": {"0": "no", "1": "yes"},
    "eye_state": {"0": "closed", "1": "open"},
    "reflection": {"0": "none", "1": "low", "2": "high"},
    "lighting": {"0": "bad", "1": "good"},
    "sensor": {"1": "RealSense", "2": "IDS", "3": "Aptina"},
}


def load_maps(split_dir):
    with open(Path(split_dir) / "label_maps.json", "r") as f:
        return json.load(f)


def make_transform(size=96, train=False):
    ops = [
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((size, size)),
    ]
    if train:
        ops += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.RandomAffine(degrees=0, translate=(0.06, 0.06), scale=(0.92, 1.08)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    ops += [transforms.ToTensor()]
    return transforms.Compose(ops)


class EyeDataset(Dataset):
    def __init__(self, csv_path, data_dir, label_maps, size=96, train=False):
        self.df = pd.read_csv(csv_path)
        self.data_dir = Path(data_dir)
        self.maps = label_maps
        self.transform = make_transform(size, train)
        required = ["path", "subject"] + TASKS
        missing = [c for c in required if c not in self.df.columns]
        if missing:
            raise ValueError(f"Missing columns in {csv_path}: {missing}")

    def __len__(self):
        return len(self.df)

    def _resolve_path(self, raw_path):
        p = Path(str(raw_path))
        if not p.is_absolute():
            return self.data_dir / p
        if p.exists():
            return p
        # Fallback if an absolute-path manifest was moved to another machine
        rel_candidate = self.data_dir / p.parent.name / p.name
        if rel_candidate.exists():
            return rel_candidate
        return p

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        p = self._resolve_path(row["path"])
        with Image.open(p) as im:
            # MRL Eye PNGs are 8-bit grayscale; convert("L") avoids an RGB roundtrip
            image = self.transform(im.convert("L"))
        labels = {}
        for task in TASKS:
            raw = str(int(row[task]))
            labels[task] = self.maps[task][raw]
        return image, {k: torch.tensor(v, dtype=torch.long) for k, v in labels.items()}


def device_name():
    return "cuda" if torch.cuda.is_available() else "cpu"
