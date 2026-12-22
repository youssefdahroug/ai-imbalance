"""Download Caltech-101 and cache the frozen features this project trains on.

Caltech-101 ships without a split, so I make a stratified 70/15/15 split at seed 0. The same split
and the same features are used for every method compared in imbalance.py.

Features: ResNet-18 (ImageNet weights), images resized to 160x160, the 512-d penultimate vector,
one vector per photo. Nothing is fine-tuned - the question is what to do on top of fixed features.
"""
import json
import os
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import Caltech101
from torchvision.models import resnet18, ResNet18_Weights

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "data")
SEED = 0
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SIZE = 160


class RGB(Dataset):
    """Caltech-101 with every image forced to RGB (the dataset has a few greyscale photos)."""

    def __init__(self, root, indices, size=SIZE):
        self.base = Caltech101(root=root, download=True)
        self.idx = indices
        self.tf = transforms.Compose([transforms.Resize((size, size)),
                                      transforms.ToTensor(),
                                      transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        img, y = self.base[self.idx[i]]
        img = img.convert("RGB") if hasattr(img, "convert") else img
        return self.tf(img), y


def make_splits():
    path = os.path.join(ROOT, "splits.json")
    if os.path.exists(path):
        return json.load(open(path))
    base = Caltech101(root=ROOT, download=True)
    by_class = defaultdict(list)
    for i in range(len(base)):
        by_class[base[i][1]].append(i)
    rng = np.random.RandomState(SEED)
    tr, va, te = [], [], []
    for c, idxs in sorted(by_class.items()):
        idxs = np.array(idxs)
        rng.shuffle(idxs)
        n = len(idxs)
        n_va = max(1, int(round(0.15 * n)))
        n_te = max(1, int(round(0.15 * n)))
        va += idxs[:n_va].tolist()
        te += idxs[n_va:n_va + n_te].tolist()
        tr += idxs[n_va + n_te:].tolist()
    splits = {"train": sorted(tr), "val": sorted(va), "test": sorted(te), "seed": SEED}
    json.dump(splits, open(path, "w"))
    return splits


def extract(indices, tag):
    out = os.path.join(ROOT, f"feat_{tag}.pt")
    if os.path.exists(out):
        return torch.load(out, weights_only=False)
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()
    model.eval()
    loader = DataLoader(RGB(ROOT, indices), batch_size=64, num_workers=2)
    F, Y = [], []
    with torch.no_grad():
        for x, y in loader:
            F.append(model(x))
            Y.append(y)
    obj = {"F": torch.cat(F), "y": torch.cat(Y)}
    torch.save(obj, out)
    print(tag, tuple(obj["F"].shape), flush=True)
    return obj


if __name__ == "__main__":
    os.makedirs(ROOT, exist_ok=True)
    s = make_splits()
    print({k: len(v) for k, v in s.items() if k != "seed"}, flush=True)
    for tag in ("train", "val", "test"):
        extract(s[tag], tag)
