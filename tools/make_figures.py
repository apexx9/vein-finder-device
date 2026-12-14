#!/usr/bin/env python3
"""Regenerate the README figures in docs/images/ from the real pipeline,
using synthetic NIR arm images (no hardware needed).

  python3 tools/make_figures.py
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pi"))
sys.path.insert(0, ROOT)

from config import load_config  # noqa: E402
from enhance import VeinEnhancer  # noqa: E402
from synthetic import make_sample  # noqa: E402

OUT = os.path.join(ROOT, "docs", "images")
os.makedirs(OUT, exist_ok=True)

GREEN = np.array([60, 220, 60], np.float32)  # BGR


def label(img, text, sub=None):
    bar = np.full((44 if sub else 30, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 1, cv2.LINE_AA)
    if sub:
        cv2.putText(bar, sub, (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 110, 110), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def bgr(g):
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def overlay(raw, mask):
    o = bgr(raw).astype(np.float32)
    m = mask > 0
    o[m] = 0.35 * o[m] + 0.65 * GREEN
    return o.astype(np.uint8)


def main():
    cfg = load_config(None, [])
    enh = VeinEnhancer(dict(cfg["processing"], temporal_alpha=1.0))
    img, gt = make_sample(640, 480, seed=3)
    res = enh.process(img)

    resp = cv2.applyColorMap(np.clip(res["response"] * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    panels = [
        label(bgr(res["work"]), "1. What the NIR camera sees", "veins only ~10-20% darker, uneven LEDs"),
        label(bgr(res["enhanced"]), "2. Lighting corrected", "flat-field + CLAHE + denoise"),
        label(resp, "3. Vessel detector", "multi-scale Hessian (Frangi-style)"),
        label(overlay(res["work"], res["output"]), "4. Vein map to project", "green = projected onto skin"),
    ]
    gap = np.full((panels[0].shape[0], 8, 3), 255, np.uint8)
    strip = panels[0]
    for p in panels[1:]:
        strip = np.hstack([strip, gap, p])
    small = cv2.resize(strip, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(OUT, "pipeline.png"), small)

    # hero: before / after, larger
    a = label(bgr(res["work"]), "Synthetic NIR test image (input)")
    b = label(overlay(res["work"], res["output"]), "Veins detected by the pipeline (output)")
    hero = np.hstack([a, np.full((a.shape[0], 10, 3), 255, np.uint8), b])
    cv2.imwrite(os.path.join(OUT, "hero.png"), cv2.resize(hero, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA))
    print("wrote", os.listdir(OUT))


if __name__ == "__main__":
    main()
