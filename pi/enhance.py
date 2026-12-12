"""
NIR vein enhancement & segmentation pipeline.

Physics: deoxygenated haemoglobin in veins absorbs 760-900 nm light more than
the surrounding tissue, so veins appear as slightly DARKER, blurry, tubular
structures (typically only 5-20 % darker). The job of this pipeline is to turn
that faint, unevenly lit signal into a clean binary map that can be projected.

Stages (each is a classic step used in published NIR vein finders):

 1. resize to a fixed working size     (speed + fixed calibration geometry)
 2. arm / ROI mask                     (ignore the table, sleeves, edges)
 3. flat-field correction              (remove LED hot-spots / vignetting)
 4. CLAHE                              (local contrast)
 5. denoise                            (Gaussian)
 6. vessel response:
      hessian  - multi-scale Frangi-style "dark ridge" filter (default)
      adaptive - adaptive mean threshold (fastest, lower quality)
      model    - U-Net ONNX model trained on a vein dataset (optional)
 7. temporal smoothing (EMA)           (kills flicker on the skin)
 8. hysteresis threshold               (keeps faint vein segments that connect
                                        to strong ones, drops isolated noise)
 9. component filtering                (remove small / blob-like specks)
10. render for projection              (fill / outline / skeleton / gray)
"""
from __future__ import annotations

import time

import cv2
import numpy as np


class VeinEnhancer:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.size = (int(cfg["work_width"]), int(cfg["work_height"]))
        self.clahe = cv2.createCLAHE(clipLimit=float(cfg["clahe_clip"]),
                                     tileGridSize=(int(cfg["clahe_tiles"]),) * 2)
        self.ema = None
        self.model = None
        if cfg["method"] == "model":
            from model import VeinModel
            from config import resolve
            self.model = VeinModel(resolve(cfg["model_path"]), int(cfg["model_input"]))
        self._thin = getattr(getattr(cv2, "ximgproc", None), "thinning", None)

    # ------------------------------------------------------------- stages --
    def roi_mask(self, img: np.ndarray) -> np.ndarray:
        mode = self.cfg.get("roi_threshold", "otsu")
        h, w = img.shape
        if mode == "none":
            return np.full((h, w), 255, np.uint8)
        small = cv2.GaussianBlur(img, (0, 0), 5)
        if mode == "otsu":
            _, m = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            _, m = cv2.threshold(small, int(mode), 255, cv2.THRESH_BINARY)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n <= 1:
            return np.zeros_like(m)
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[biggest, cv2.CC_STAT_AREA] < 0.05 * h * w:
            return np.zeros_like(m)  # no arm in view -> project nothing
        m = (labels == biggest).astype(np.uint8) * 255
        # fill holes (dark veins inside the arm can punch holes in Otsu mask)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        m = np.zeros_like(m)
        cv2.drawContours(m, cnts, -1, 255, -1)
        e = int(self.cfg["roi_erode_px"])
        if e > 0:  # the arm silhouette edge looks like a giant "vein": stay away from it
            m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1)))
        return m

    def flatfield(self, img: np.ndarray, roi: np.ndarray) -> np.ndarray:
        """Normalized convolution: background = blur(img*roi) / blur(roi).
        Estimates local skin brightness using only arm pixels, so the dark
        table/edge never leaks in, and the arm's own edge fall-off is removed."""
        f = img.astype(np.float32)
        w = (roi > 0).astype(np.float32)
        s = float(self.cfg["flatfield_sigma"]) / 4
        # wide blur at quarter size (much faster, identical result for a smooth field)
        qf = cv2.resize(f * w, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        qw = cv2.resize(w, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        qf = cv2.GaussianBlur(qf, (0, 0), s)
        qw = cv2.GaussianBlur(qw, (0, 0), s)
        q = qf / np.maximum(qw, 1e-3)
        bg = cv2.resize(q, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
        out = f / np.maximum(bg, 1.0) * 128.0
        out[w == 0] = 128.0  # neutral grey outside the arm: no edges for the filter
        return np.clip(out, 0, 255).astype(np.uint8)

    def hessian_vesselness(self, img: np.ndarray) -> np.ndarray:
        """Frangi-style response for DARK tubular structures, max over scales."""
        f = img.astype(np.float32) / 255.0
        beta = float(self.cfg["hessian_beta"])
        out = np.zeros_like(f)
        for s in self.cfg["hessian_sigmas"]:
            s = float(s)
            g = cv2.GaussianBlur(f, (0, 0), s)
            dxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3) * (s * s)
            dyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3) * (s * s)
            dxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3) * (s * s)
            tmp = np.sqrt((dxx - dyy) ** 2 + 4.0 * dxy * dxy)
            la = 0.5 * (dxx + dyy + tmp)
            lb = 0.5 * (dxx + dyy - tmp)
            swap = np.abs(la) < np.abs(lb)
            l2 = np.where(swap, lb, la)   # largest |lambda|: across the vessel
            l1 = np.where(swap, la, lb)   # smallest |lambda|: along the vessel
            rb2 = (l1 / (l2 + 1e-9)) ** 2
            s2 = l1 * l1 + l2 * l2
            c = float(self.cfg["hessian_c_frac"]) * float(np.sqrt(s2.max()) + 1e-9)
            v = np.exp(-rb2 / (2 * beta * beta)) * (1.0 - np.exp(-s2 / (2 * c * c)))
            v[l2 <= 0] = 0.0              # dark-on-bright only (veins absorb NIR)
            np.maximum(out, v, out=out)
        return out

    def hysteresis(self, resp: np.ndarray, roi: np.ndarray, lo: float, hi: float) -> np.ndarray:
        weak = ((resp >= lo) & (roi > 0)).astype(np.uint8)
        strong = (resp >= hi) & (roi > 0)
        n, labels = cv2.connectedComponents(weak, connectivity=8)
        if n <= 1:
            return np.zeros_like(weak)
        keep = np.zeros(n, bool)
        keep[np.unique(labels[strong])] = True
        keep[0] = False
        return keep[labels].astype(np.uint8) * 255

    def clean(self, mask: np.ndarray) -> np.ndarray:
        n, labels, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n <= 1:
            return mask
        area = st[:, cv2.CC_STAT_AREA].astype(np.float32)
        bw = st[:, cv2.CC_STAT_WIDTH].astype(np.float32)
        bh = st[:, cv2.CC_STAT_HEIGHT].astype(np.float32)
        # bbox-diagonal^2 / area ~= length/width for a line, ~2 for a blob
        elong = (bw * bw + bh * bh) / np.maximum(area, 1)
        keep = (area >= float(self.cfg["min_component_px"])) & (elong >= float(self.cfg["min_elongation"]))
        keep[0] = False
        return keep[labels].astype(np.uint8) * 255

    def render(self, mask: np.ndarray, resp: np.ndarray) -> np.ndarray:
        mode = self.cfg.get("render", "fill")
        d = int(self.cfg.get("output_dilate_px", 0))
        if mode == "gray":
            out = np.clip(resp * 255, 0, 255).astype(np.uint8)
            out[mask == 0] //= 3
            return out
        if mode == "outline":
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            return cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, k)
        if mode == "skeleton":
            sk = self._thin(mask) if self._thin else _skeletonize(mask)
            d = max(d, 1)
            return cv2.dilate(sk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1,) * 2))
        if d > 0:
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1,) * 2))
        return mask

    # --------------------------------------------------------------- main --
    def preprocess(self, gray: np.ndarray):
        """Stages 1-5. Returns (work_img, roi, enhanced). The U-Net is trained
        on exactly this 'enhanced' image (tools/train_unet.py imports it)."""
        img = cv2.resize(gray, self.size, interpolation=cv2.INTER_AREA) \
            if gray.shape[::-1] != self.size else gray
        roi = self.roi_mask(img)
        ff = self.flatfield(img, roi)
        enh = self.clahe.apply(ff)
        ds = float(self.cfg["denoise_sigma"])
        if ds > 0:
            enh = cv2.GaussianBlur(enh, (0, 0), ds)
        return img, roi, enh

    def process(self, gray: np.ndarray) -> dict:
        t = {}
        t0 = time.perf_counter()
        img, roi, enh = self.preprocess(gray)
        t["enhance"] = time.perf_counter() - t0

        t2 = time.perf_counter()
        method = self.cfg["method"]
        if method == "hessian":
            resp = self.hessian_vesselness(enh)
            inside = resp[roi > 0]
            scale = float(np.percentile(inside, 99.5)) if inside.size else 1.0
            resp = np.clip(resp / max(scale, 1e-6), 0, 1)
        elif method == "adaptive":
            b = int(self.cfg["adaptive_block"]) | 1
            th = cv2.adaptiveThreshold(enh, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                       cv2.THRESH_BINARY_INV, b, int(self.cfg["adaptive_c"]))
            resp = th.astype(np.float32) / 255.0
        elif method == "model":
            resp = self.model.predict(enh)
        else:
            raise ValueError(f"unknown method {method}")
        resp[roi == 0] = 0
        t["response"] = time.perf_counter() - t2

        t3 = time.perf_counter()
        a = float(self.cfg["temporal_alpha"])
        if self.ema is None or self.ema.shape != resp.shape or a >= 1.0:
            self.ema = resp.copy()
        else:
            cv2.addWeighted(resp, a, self.ema, 1.0 - a, 0, dst=self.ema)
        r = self.ema

        if method == "hessian":
            inside = r[roi > 0]
            if inside.size:
                hi = float(np.percentile(inside, self.cfg["threshold_high_pct"]))
                lo = float(np.percentile(inside, self.cfg["threshold_low_pct"]))
            else:
                hi = lo = 1.0
        elif method == "model":
            hi = float(self.cfg["model_threshold"])
            lo = hi * 0.7
        else:
            hi, lo = 0.6, 0.4
        mask = self.hysteresis(r, roi, max(lo, 1e-3), max(hi, 1e-3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        mask = self.clean(mask)
        out = self.render(mask, r)
        t["post"] = time.perf_counter() - t3
        t["total"] = time.perf_counter() - t0
        return {"work": img, "roi": roi, "enhanced": enh, "response": r,
                "mask": mask, "output": out, "timings": t}

    def reset(self):
        self.ema = None


def _skeletonize(mask: np.ndarray) -> np.ndarray:
    """Morphological skeleton fallback when opencv-contrib isn't installed."""
    skel = np.zeros_like(mask)
    img = mask.copy()
    k = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while cv2.countNonZero(img):
        er = cv2.erode(img, k)
        op = cv2.dilate(er, k)
        skel |= cv2.subtract(img, op)
        img = er
    return skel


def debug_mosaic(res: dict) -> np.ndarray:
    """2x2 grid: raw | enhanced / response | overlay. For preview & logging."""
    raw = cv2.cvtColor(res["work"], cv2.COLOR_GRAY2BGR)
    enh = cv2.cvtColor(res["enhanced"], cv2.COLOR_GRAY2BGR)
    resp = cv2.applyColorMap(np.clip(res["response"] * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    ov = raw.copy()
    ov[res["output"] > 0] = (0.4 * ov[res["output"] > 0] + [0, 150, 0]).astype(np.uint8)
    cnts, _ = cv2.findContours(res["roi"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(ov, cnts, -1, (255, 128, 0), 1)
    top = np.hstack([raw, enh])
    bot = np.hstack([resp, ov])
    m = np.vstack([top, bot])
    ms = res["timings"]["total"] * 1000
    cv2.putText(m, f"{ms:.0f} ms", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return m
