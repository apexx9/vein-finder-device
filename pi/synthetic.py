"""Synthetic NIR forearm images with known vein masks, for testing without
hardware. Veins are dark, blurred, smoothly curving tubes on a bright,
unevenly lit arm-shaped region, plus sensor noise."""
from __future__ import annotations

import cv2
import numpy as np


def _random_curve(rng, w, h):
    # A vein running roughly along the arm (left -> right) with gentle wiggle
    x = np.linspace(-0.05 * w, 1.05 * w, 60)
    y0 = rng.uniform(0.3, 0.7) * h
    slope = rng.uniform(-0.25, 0.25) * h / w
    amp = rng.uniform(0.02, 0.08) * h
    freq = rng.uniform(0.5, 2.0) * 2 * np.pi / w
    phase = rng.uniform(0, 2 * np.pi)
    y = y0 + slope * (x - w / 2) + amp * np.sin(freq * x + phase)
    return np.stack([x, y], 1).astype(np.int32)


def make_sample(w=640, h=480, n_veins=5, seed=None, shift=(0, 0)):
    """Return (gray_uint8, vein_mask_uint8)."""
    rng = np.random.default_rng(seed)
    mask = np.zeros((h, w), np.uint8)
    depth = np.zeros((h, w), np.float32)
    for i in range(n_veins):
        pts = _random_curve(rng, w, h)
        pts[:, 0] += shift[0]
        pts[:, 1] += shift[1]
        thick = int(rng.integers(5, 14))
        layer = np.zeros((h, w), np.uint8)
        cv2.polylines(layer, [pts], False, 255, thick, cv2.LINE_AA)
        mask = np.maximum(mask, layer)
        depth = np.maximum(depth, layer.astype(np.float32) / 255 * rng.uniform(0.5, 1.0))
        # occasional branch
        if rng.random() < 0.6:
            k = int(rng.integers(15, 45))
            p0 = pts[k]
            p1 = p0 + np.array([rng.uniform(80, 200), rng.choice([-1, 1]) * rng.uniform(40, 120)])
            br = np.linspace(p0, p1, 20).astype(np.int32)
            t2 = max(3, thick - 3)
            layer = np.zeros((h, w), np.uint8)
            cv2.polylines(layer, [br], False, 255, t2, cv2.LINE_AA)
            mask = np.maximum(mask, layer)
            depth = np.maximum(depth, layer.astype(np.float32) / 255 * 0.6)

    # arm region: a wide band with soft edges
    arm = np.zeros((h, w), np.uint8)
    cy = h // 2 + shift[1]
    cv2.ellipse(arm, (w // 2 + shift[0], cy), (int(w * 0.75), int(h * 0.42)), 0, 0, 360, 255, -1)
    arm_f = cv2.GaussianBlur(arm, (0, 0), 12).astype(np.float32) / 255

    # uneven LED illumination (hot spot + vignetting)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    hot = np.exp(-(((xx - w * 0.45) / (w * 0.5)) ** 2 + ((yy - h * 0.4) / (h * 0.6)) ** 2))
    illum = 0.55 + 0.45 * hot

    skin = 190 * illum
    vein_blur = cv2.GaussianBlur(depth, (0, 0), 2.5)
    img = skin * (1 - 0.22 * vein_blur)  # veins ~10-22% darker: realistic low contrast
    img = img * arm_f + 25 * (1 - arm_f)
    img += rng.normal(0, 4.0, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    mask = (mask > 127).astype(np.uint8) * 255
    mask &= (arm > 0).astype(np.uint8) * 255
    return img, mask
