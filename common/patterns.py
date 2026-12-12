"""Calibration patterns. Shared so the Pi (which detects them) and the
BeagleBone (which projects them) agree on the exact dot coordinates.
Pure numpy - no OpenCV needed on the BeagleBone."""
from __future__ import annotations

import numpy as np


def dot_grid_points(w: int, h: int, cols: int = 7, rows: int = 5, margin: int = 50):
    """Projector-pixel centres of a cols x rows grid, row-major order."""
    xs = np.linspace(margin, w - 1 - margin, cols)
    ys = np.linspace(margin, h - 1 - margin, rows)
    return np.array([(x, y) for y in ys for x in xs], np.float32)


def render_pattern(spec: dict, w: int, h: int) -> np.ndarray:
    """spec examples:
         {"kind": "black"} / {"kind": "white"}
         {"kind": "dots", "cols":7, "rows":5, "margin":50, "radius":9, "only":[0]}
         {"kind": "crosshair"}   # for aiming / focusing the projector
    Returns HxW uint8 (255 = lit)."""
    img = np.zeros((h, w), np.uint8)
    kind = spec.get("kind", "black")
    if kind == "white":
        img[:] = 255
    elif kind == "dots":
        pts = dot_grid_points(w, h, spec.get("cols", 7), spec.get("rows", 5), spec.get("margin", 50))
        only = spec.get("only")
        r = float(spec.get("radius", 9))
        yy, xx = np.mgrid[0:h, 0:w]
        for i, (x, y) in enumerate(pts):
            if only is None or i in only:
                img[(xx - x) ** 2 + (yy - y) ** 2 <= r * r] = 255
    elif kind == "crosshair":
        img[:2, :] = img[-2:, :] = 255
        img[:, :2] = img[:, -2:] = 255
        img[h // 2, :] = 255
        img[:, w // 2] = 255
        yy, xx = np.mgrid[0:h, 0:w]
        d = np.sqrt((xx - w / 2) ** 2 + (yy - h / 2) ** 2)
        step = min(w, h) / 16
        img[np.abs((d / step) - np.round(d / step)) * step < 0.7] = 255
    return img
