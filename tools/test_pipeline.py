#!/usr/bin/env python3
"""
Run the vein pipeline offline - on a PC or on the Pi - to tune parameters.

  python3 tools/test_pipeline.py --synthetic 8                 # no hardware at all
  python3 tools/test_pipeline.py --images pi/captures          # your own NIR captures
  python3 tools/test_pipeline.py --images data/images --masks data/masks   # score vs ground truth
  python3 tools/test_pipeline.py --images pi/captures --set processing.hessian_sigmas=[2,4,6]

Writes 4-panel mosaics (raw | enhanced / vessel response | overlay) to --out.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pi"))
sys.path.insert(0, ROOT)

from config import load_config  # noqa: E402
from enhance import VeinEnhancer, debug_mosaic  # noqa: E402
from synthetic import make_sample  # noqa: E402


def score(pred, gt, roi, tol=2):
    """Tolerant precision/recall/F1 (a vein found 2 px off still counts)."""
    p = pred > 0
    g = (gt > 0) & (roi > 0)
    k = np.ones((2 * tol + 1,) * 2, np.uint8)
    gd = cv2.dilate(g.astype(np.uint8), k) > 0
    pd = cv2.dilate(p.astype(np.uint8), k) > 0
    prec = (p & gd).sum() / max(p.sum(), 1)
    rec = (g & pd).sum() / max(g.sum(), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return prec, rec, f1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images")
    ap.add_argument("--masks")
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "test_output"))
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    pr = cfg["processing"]
    pr["temporal_alpha"] = 1.0  # independent still images: no temporal smoothing
    enh = VeinEnhancer(pr)
    os.makedirs(args.out, exist_ok=True)

    samples = []
    if args.synthetic:
        for i in range(args.synthetic):
            img, gt = make_sample(pr["work_width"], pr["work_height"], seed=i)
            samples.append((f"synthetic_{i}", img, gt))
    if args.images:
        files = sorted(sum([glob.glob(os.path.join(args.images, e))
                            for e in ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif")], []))
        for f in files:
            img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            gt = None
            if args.masks:
                stem = os.path.splitext(os.path.basename(f))[0]
                cands = glob.glob(os.path.join(args.masks, stem + ".*"))
                if cands:
                    gt = cv2.imread(cands[0], cv2.IMREAD_GRAYSCALE)
            samples.append((os.path.basename(f), img, gt))
    if not samples:
        ap.error("give --synthetic N or --images DIR")

    scores, times = [], []
    for name, img, gt in samples:
        res = enh.process(img)
        enh.reset()
        times.append(res["timings"]["total"])
        line = f"{name:30s} {1000*res['timings']['total']:6.1f} ms"
        if gt is not None:
            gt_w = cv2.resize(gt, (pr["work_width"], pr["work_height"]), interpolation=cv2.INTER_NEAREST)
            s = score(res["mask"], gt_w, res["roi"])
            scores.append(s)
            line += f"  P={s[0]:.2f} R={s[1]:.2f} F1={s[2]:.2f}"
        print(line)
        cv2.imwrite(os.path.join(args.out, os.path.splitext(name)[0] + "_mosaic.png"), debug_mosaic(res))
    print(f"\nmethod={pr['method']}  mean time {1000*np.mean(times):.1f} ms on this machine")
    if scores:
        s = np.mean(scores, 0)
        print(f"mean precision {s[0]:.3f}  recall {s[1]:.3f}  F1 {s[2]:.3f}")
    print(f"mosaics in {args.out}")


if __name__ == "__main__":
    main()
