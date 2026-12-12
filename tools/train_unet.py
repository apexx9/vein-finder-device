#!/usr/bin/env python3
"""
Train a small U-Net for NIR vein segmentation and export it to ONNX for the Pi.

Run this on a PC / laptop / Colab with PyTorch (not on the Pi):
    pip install torch opencv-python numpy onnx

Data layout (any number of --data folders, mixed sources are fine):
    some_dataset/images/xxx.png      NIR image (any size, grey or colour)
    some_dataset/masks/xxx.png       binary vein mask, same file stem (>0 = vein)

Suggested sources (check each licence / request access from the authors):
  * Forearm NIR vein segmentation dataset, 2,016 labelled images
    (arXiv 2310.18234) - closest match to an arm vein finder
  * U-DAVIS arm venous segmentation dataset (Sensors 2022, PMC9553422)
  * Dorsal hand vein databases (Wilches-Bernal et al., arXiv 2012.05383;
    Benha University dorsal hand dataset on IEEE DataPort) - biometrics sets;
    mostly no pixel masks, use tools/make_pseudo_labels.py on them
  * YOUR OWN captures, pseudo-labelled + hand-corrected (most important!)

Examples:
    python3 tools/train_unet.py --synthetic 1500 --epochs 15        # smoke test, no data needed
    python3 tools/train_unet.py --data datasets/forearm --data data/mine --epochs 80
    -> writes pi/models/vein_unet.onnx ; then on the Pi set processing.method = "model"

Every image goes through the SAME preprocessing as on the Pi
(enhance.VeinEnhancer.preprocess: ROI, flat-field, CLAHE, denoise), so the
network sees exactly what it will see at run time.
"""
from __future__ import annotations

import argparse
import glob
import os
import random
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pi"))

from config import load_config  # noqa: E402
from enhance import VeinEnhancer  # noqa: E402
from synthetic import make_sample  # noqa: E402

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
except ImportError:
    sys.exit("PyTorch is required:  pip install torch")


# ------------------------------------------------------------------ model --
def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """~0.5 M parameters at base=16: fast enough for a Raspberry Pi 4/5 CPU."""

    def __init__(self, base=16):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.e1, self.e2, self.e3, self.e4 = block(1, c[0]), block(c[0], c[1]), block(c[1], c[2]), block(c[2], c[3])
        self.u3 = nn.ConvTranspose2d(c[3], c[2], 2, 2)
        self.d3 = block(c[3], c[2])
        self.u2 = nn.ConvTranspose2d(c[2], c[1], 2, 2)
        self.d2 = block(c[2], c[1])
        self.u1 = nn.ConvTranspose2d(c[1], c[0], 2, 2)
        self.d1 = block(c[1], c[0])
        self.out = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        e4 = self.e4(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(e4), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)  # logits


# ------------------------------------------------------------------- data --
def load_pairs(folders):
    pairs = []
    for d in folders:
        for f in sorted(glob.glob(os.path.join(d, "images", "*"))):
            stem = os.path.splitext(os.path.basename(f))[0]
            m = glob.glob(os.path.join(d, "masks", stem + ".*"))
            if m:
                pairs.append((f, m[0]))
    return pairs


def prepare(enh: VeinEnhancer, gray, mask, size):
    _, roi, e = enh.preprocess(gray)
    m = cv2.resize(mask, enh.size, interpolation=cv2.INTER_NEAREST)
    e = cv2.resize(e, (size, size), interpolation=cv2.INTER_AREA)
    m = cv2.resize((m > 0).astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    return e, m


class VeinSet(Dataset):
    def __init__(self, items, size, augment):
        self.items, self.size, self.aug = items, size, augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, m = self.items[i]
        img, m = img.copy(), m.copy()
        if self.aug:
            if random.random() < 0.5:
                img, m = img[:, ::-1], m[:, ::-1]
            if random.random() < 0.5:
                img, m = img[::-1], m[::-1]
            s = self.size
            M = cv2.getRotationMatrix2D((s / 2, s / 2), random.uniform(-25, 25), random.uniform(0.85, 1.2))
            img = cv2.warpAffine(np.ascontiguousarray(img), M, (s, s), borderValue=128)
            m = cv2.warpAffine(np.ascontiguousarray(m), M, (s, s), flags=cv2.INTER_NEAREST)
            f = img.astype(np.float32)
            f = (f - 128) * random.uniform(0.7, 1.3) + 128 + random.uniform(-20, 20)  # contrast/brightness
            f = 255 * (np.clip(f, 0, 255) / 255) ** random.uniform(0.7, 1.4)          # gamma
            if random.random() < 0.3:
                f = cv2.GaussianBlur(f, (0, 0), random.uniform(0.5, 1.5))
            f += np.random.normal(0, random.uniform(0, 6), f.shape)
            img = np.clip(f, 0, 255).astype(np.uint8)
        x = torch.from_numpy(np.ascontiguousarray(img)).float()[None] / 255.0
        y = torch.from_numpy(np.ascontiguousarray(m)).float()[None]
        return x, y


def dice_loss(logits, y, eps=1.0):
    p = torch.sigmoid(logits)
    num = 2 * (p * y).sum((1, 2, 3)) + eps
    den = p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + eps
    return 1 - (num / den).mean()


# ------------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", action="append", default=[])
    ap.add_argument("--synthetic", type=int, default=0, help="add N synthetic samples")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--no-roi", action="store_true", help="for datasets without a dark background")
    ap.add_argument("--out", default=os.path.join(ROOT, "pi", "models", "vein_unet.onnx"))
    a = ap.parse_args()

    overrides = ["processing.roi_threshold=none"] if a.no_roi else []
    cfg = load_config(None, overrides)
    enh = VeinEnhancer(dict(cfg["processing"], method="hessian"))

    items = []
    for img_f, m_f in load_pairs(a.data):
        g = cv2.imread(img_f, cv2.IMREAD_GRAYSCALE)
        m = cv2.imread(m_f, cv2.IMREAD_GRAYSCALE)
        if g is None or m is None:
            continue
        items.append(prepare(enh, g, m, a.size))
    for i in range(a.synthetic):
        g, m = make_sample(enh.size[0], enh.size[1], seed=10_000 + i)
        items.append(prepare(enh, g, m, a.size))
    if len(items) < 10:
        sys.exit("need at least 10 image/mask pairs (or use --synthetic N)")
    print(f"{len(items)} training samples")

    random.seed(0)
    random.shuffle(items)
    nval = max(2, len(items) // 7)
    tr = DataLoader(VeinSet(items[nval:], a.size, True), a.batch, shuffle=True, num_workers=2, drop_last=True)
    va = DataLoader(VeinSet(items[:nval], a.size, False), a.batch)

    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    net = UNet(a.base).to(dev)
    print(f"device {dev}, params {sum(p.numel() for p in net.parameters())/1e6:.2f} M")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, epochs=a.epochs, steps_per_epoch=len(tr))
    pos = np.mean([m.mean() for _, m in items])
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([min(10.0, (1 - pos) / max(pos, 1e-3))], device=dev))

    best, best_state = -1.0, None
    for ep in range(a.epochs):
        net.train()
        tl = 0.0
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            logits = net(x)
            loss = bce(logits, y) + dice_loss(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item()
        net.eval()
        inter = union = 0.0
        with torch.no_grad():
            for x, y in va:
                p = (torch.sigmoid(net(x.to(dev))) > 0.5).float().cpu()
                inter += (p * y).sum().item()
                union += p.sum().item() + y.sum().item()
        dice = 2 * inter / max(union, 1)
        print(f"epoch {ep+1:3d}/{a.epochs}  loss {tl/len(tr):.4f}  val Dice {dice:.4f}")
        if dice > best:
            best, best_state = dice, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    net.eval().cpu()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save(best_state, os.path.splitext(a.out)[0] + ".pt")
    dummy = torch.zeros(1, 1, a.size, a.size)
    torch.onnx.export(net, dummy, a.out, input_names=["image"], output_names=["logits"], opset_version=12)
    print(f"best val Dice {best:.4f}. Exported {a.out}")
    print(f'On the Pi: copy it to pi/models/ and set "method": "model", "model_input": {a.size}')


if __name__ == "__main__":
    main()
