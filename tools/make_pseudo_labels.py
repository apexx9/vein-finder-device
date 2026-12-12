#!/usr/bin/env python3
"""
Bootstrap a training set from YOUR OWN device's images.

Public vein datasets were captured with other cameras, LEDs and distances, so
a model trained only on them will under-perform on your hardware ("domain
shift"). A well-known trick (used e.g. by VeniBot and in the NCUT dorsal-hand
work) is:
   1. label your own captures automatically with the classical Hessian
      pipeline (strict thresholds -> few false positives),
   2. hand-fix the worst masks (any paint program / CVAT / Label Studio),
   3. train the U-Net on public data + these masks (tools/train_unet.py).

  python3 tools/make_pseudo_labels.py --images pi/captures --out data/mine
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pi"))

from config import load_config  # noqa: E402
from enhance import VeinEnhancer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    cfg = load_config(None, ["processing.method=hessian", "processing.temporal_alpha=1.0",
                             "processing.threshold_high_pct=94", "processing.threshold_low_pct=88",
                             "processing.render=fill", "processing.output_dilate_px=0"] + a.set)
    enh = VeinEnhancer(cfg["processing"])
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "masks"), exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.images, "*.png")) + glob.glob(os.path.join(a.images, "*.jpg")))
    for f in files:
        img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        res = enh.process(img)
        enh.reset()
        stem = os.path.splitext(os.path.basename(f))[0]
        shutil.copy(f, os.path.join(a.out, "images", os.path.basename(f)))
        mask = cv2.resize(res["mask"], (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(os.path.join(a.out, "masks", stem + ".png"), mask)
    print(f"{len(files)} pseudo-labelled images -> {a.out}  (review & fix the masks before training!)")


if __name__ == "__main__":
    main()
