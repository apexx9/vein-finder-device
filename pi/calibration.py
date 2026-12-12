"""Camera -> projector mapping (homography) and its use at runtime.

Why it is needed: the camera and the projector sit side by side, so they see
the arm from different positions, at different scales/rotations. Without this
mapping the projected veins land centimetres away from the real ones.

Limitation (be aware): a homography is exact for ONE plane. The skin is curved
and the arm-to-device distance varies, so keep the arm at the working distance
you calibrated at (use a fixed stand / arm rest). Mount camera and projector
as close together as possible (small baseline) to minimise parallax error.
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np


class ProjectorMap:
    def __init__(self, proj_w: int, proj_h: int, path: str | None = None):
        self.pw, self.ph = proj_w, proj_h
        self.H = None
        self.work_size = None
        self.offset = (0.0, 0.0)
        self.info = {}
        if path and os.path.exists(path):
            self.load(path)

    def load(self, path):
        with open(path) as f:
            d = json.load(f)
        self.H = np.array(d["H"], np.float64)
        self.work_size = tuple(d["work_size"])
        self.offset = tuple(d.get("offset", (0, 0)))
        self.info = d
        print(f"[calib] loaded {path} (reprojection rms {d.get('rms_px', '?')} px)")

    def save(self, path, H, work_size, rms, n_points):
        d = {"H": np.asarray(H).tolist(), "work_size": list(work_size),
             "proj_size": [self.pw, self.ph], "rms_px": round(float(rms), 3),
             "points": int(n_points), "offset": list(self.offset),
             "_note": "offset = manual [dx, dy] nudge in projector pixels"}
        with open(path, "w") as f:
            json.dump(d, f, indent=2)
        self.load(path)

    def matrix_for(self, src_size):
        """Homography for images of size src_size=(w,h) (rescales if needed)."""
        if self.H is None:
            return None
        sx = self.work_size[0] / src_size[0]
        sy = self.work_size[1] / src_size[1]
        S = np.diag([sx, sy, 1.0])
        T = np.array([[1, 0, self.offset[0]], [0, 1, self.offset[1]], [0, 0, 1.0]])
        return T @ self.H @ S

    def warp(self, img: np.ndarray) -> np.ndarray:
        M = self.matrix_for((img.shape[1], img.shape[0]))
        if M is None:  # uncalibrated: just fit to the projector so you see something
            return cv2.resize(img, (self.pw, self.ph), interpolation=cv2.INTER_NEAREST)
        return cv2.warpPerspective(img, M, (self.pw, self.ph), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def find_dots(diff: np.ndarray, min_area=6, max_area=5000):
    """Centroids of bright blobs in a (pattern - black) difference image."""
    blur = cv2.GaussianBlur(diff, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if th.mean() > 128:  # nothing bright -> Otsu split noise
        return np.zeros((0, 2), np.float32)
    n, _, st, cen = cv2.connectedComponentsWithStats(th)
    keep = [(cen[i], st[i, cv2.CC_STAT_AREA]) for i in range(1, n)
            if min_area <= st[i, cv2.CC_STAT_AREA] <= max_area]
    if not keep:
        return np.zeros((0, 2), np.float32)
    return np.array([c for c, _ in keep], np.float32)


def brightest_dot(diff: np.ndarray):
    pts = find_dots(diff)
    if len(pts) == 0:
        return None
    if len(pts) == 1:
        return pts[0]
    vals = [diff[int(p[1]), int(p[0])] for p in pts]
    return pts[int(np.argmax(vals))]


def solve_homography(cam_pts_corners, proj_corners, cam_all, proj_all, max_match_px=25.0):
    """Coarse H from 4 individually-identified corners, then refine with the
    full grid (nearest-neighbour matching, RANSAC). Robust to mirroring and
    rotation between camera and projector."""
    Hc, _ = cv2.findHomography(np.float32(cam_pts_corners), np.float32(proj_corners), 0)
    if Hc is None:
        raise RuntimeError("corner homography failed")
    if len(cam_all) < 6:
        return Hc, _rms(Hc, cam_pts_corners, proj_corners), 4
    pred = cv2.perspectiveTransform(cam_all.reshape(-1, 1, 2), Hc).reshape(-1, 2)
    src, dst = [], []
    for c, p in zip(cam_all, pred):
        d = np.linalg.norm(proj_all - p, axis=1)
        j = int(np.argmin(d))
        if d[j] < max_match_px:
            src.append(c)
            dst.append(proj_all[j])
    if len(src) < 6:
        return Hc, _rms(Hc, cam_pts_corners, proj_corners), 4
    src, dst = np.float32(src), np.float32(dst)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None:
        return Hc, _rms(Hc, cam_pts_corners, proj_corners), 4
    m = inl.ravel() > 0
    return H, _rms(H, src[m], dst[m]), int(m.sum())


def _rms(H, src, dst):
    p = cv2.perspectiveTransform(np.float32(src).reshape(-1, 1, 2), H).reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum((p - np.float32(dst)) ** 2, axis=1))))
