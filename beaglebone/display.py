"""Output to the DLP projector.

FramebufferDisplay writes straight into /dev/fb0 (no X11 / desktop needed,
which also frees the BeagleBone's single 1 GHz core). Supports 16-bit RGB565
(typical for the DLP2000 cape) and 24/32-bit framebuffers.

Colourisation is a 256-entry lookup table, so per frame the work is: one
LUT index + one memcpy. On a BeagleBone Black that is a few ms at 640x360.
"""
from __future__ import annotations

import os

import numpy as np


def _read_sys(fb: str, name: str) -> str:
    with open(f"/sys/class/graphics/{fb}/{name}") as f:
        return f.read().strip()


class _Base:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.rgb = np.array(cfg.get("color_rgb", [0, 255, 0]), np.float32)
        self.brightness = float(cfg.get("brightness", 1.0))
        self.invert = bool(cfg.get("invert", False))
        self.flip_h = bool(cfg.get("flip_h", False))
        self.flip_v = bool(cfg.get("flip_v", False))

    def update(self, settings: dict):
        for k in ("color_rgb", "brightness", "invert", "flip_h", "flip_v"):
            if k in settings:
                self.cfg[k] = settings[k]
        self.__init__(self.cfg)

    def _ramp(self):
        r = np.arange(256, dtype=np.float32) / 255.0
        if self.invert:
            r = 1.0 - r
        return r * self.brightness

    def _orient(self, img):
        if self.flip_h:
            img = img[:, ::-1]
        if self.flip_v:
            img = img[::-1, :]
        return img

    def show(self, gray: np.ndarray, colorize: bool = True):
        raise NotImplementedError

    def blank(self):
        raise NotImplementedError

    def close(self):
        pass


class FramebufferDisplay(_Base):
    def __init__(self, cfg: dict):
        super().__init__(cfg)
        dev = cfg.get("fb_device", "/dev/fb0")
        fb = os.path.basename(dev)
        self.w, self.h = (int(v) for v in _read_sys(fb, "virtual_size").split(","))
        self.bpp = int(_read_sys(fb, "bits_per_pixel"))
        try:
            self.stride = int(_read_sys(fb, "stride"))
        except OSError:
            self.stride = self.w * self.bpp // 8
        bypp = self.bpp // 8
        if not hasattr(self, "fbfile"):
            self.fbfile = open(dev, "r+b")
            self.mm = np.memmap(self.fbfile, dtype=np.uint8, mode="r+", shape=(self.h, self.stride))
            if cfg.get("hide_console_cursor", True):
                try:
                    with open("/sys/class/graphics/fbcon/cursor_blink", "w") as f:
                        f.write("0")
                except OSError:
                    pass
        self.view = self.mm[:, : self.w * bypp]
        ramp = self._ramp()
        if self.bpp == 16:
            r = np.round(ramp * self.rgb[0] / 255 * 31).astype(np.uint16)
            g = np.round(ramp * self.rgb[1] / 255 * 63).astype(np.uint16)
            b = np.round(ramp * self.rgb[2] / 255 * 31).astype(np.uint16)
            self.lut = ((r << 11) | (g << 5) | b).astype("<u2")
            self.white = np.uint16(0xFFFF)
        elif self.bpp in (24, 32):
            cols = [np.round(ramp * self.rgb[i]).astype(np.uint8) for i in (2, 1, 0)]  # B,G,R
            if self.bpp == 32:
                cols.append(np.full(256, 255, np.uint8))
            self.lut = np.stack(cols, 1)
        else:
            raise RuntimeError(f"unsupported framebuffer depth {self.bpp}")
        self._idx_cache = {}
        print(f"[display] {dev}: {self.w}x{self.h} @ {self.bpp} bpp")

    def _fit(self, img):
        """Nearest-neighbour resize to framebuffer size (normally a no-op)."""
        h, w = img.shape
        if (w, h) == (self.w, self.h):
            return img
        key = (w, h)
        if key not in self._idx_cache:
            ys = (np.arange(self.h) * h / self.h).astype(np.intp)
            xs = (np.arange(self.w) * w / self.w).astype(np.intp)
            self._idx_cache[key] = (ys[:, None], xs[None, :])
        ys, xs = self._idx_cache[key]
        return img[ys, xs]

    def show(self, gray, colorize=True):
        img = self._fit(self._orient(gray))
        if colorize:
            px = self.lut[img]
        else:  # calibration patterns: pure white so the camera sees them well
            if self.bpp == 16:
                px = np.where(img > 0, np.uint16(0xFFFF), np.uint16(0)).astype("<u2")
            else:
                px = np.repeat(img[:, :, None], self.bpp // 8, axis=2)
        self.view[:] = px.view(np.uint8).reshape(self.h, -1)

    def blank(self):
        self.mm[:] = 0

    def close(self):
        self.blank()
        self.mm.flush()
        self.fbfile.close()


class WindowDisplay(_Base):
    """OpenCV window - for testing the BeagleBone code on a PC."""

    def __init__(self, cfg):
        super().__init__(cfg)
        import cv2
        self.cv2 = cv2
        self.w, self.h = 640, 360

    def show(self, gray, colorize=True):
        g = self._orient(gray)
        if colorize:
            ramp = self._ramp()
            f = ramp[g][:, :, None] * self.rgb[None, None, ::-1]
            img = f.astype(np.uint8)
        else:
            img = np.repeat(g[:, :, None], 3, 2)
        self.cv2.imshow("projector", img)
        self.cv2.waitKey(1)

    def blank(self):
        self.show(np.zeros((self.h, self.w), np.uint8))


class NullDisplay(_Base):
    """Keeps the last frame in memory (automated tests)."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.w, self.h = 640, 360
        self.last = None
        self.count = 0
        self.blanks = 0

    def show(self, gray, colorize=True):
        self.last = gray.copy()
        self.count += 1

    def blank(self):
        self.blanks += 1


def open_display(cfg: dict):
    b = cfg.get("backend", "fbdev")
    if b == "fbdev":
        return FramebufferDisplay(cfg)
    if b == "window":
        return WindowDisplay(cfg)
    return NullDisplay(cfg)
