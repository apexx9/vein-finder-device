"""Camera sources. All return a single-channel uint8 frame (the NIR intensity).

* picamera2 : Raspberry Pi NoIR camera (v2 / v3 / HQ-NoIR) via libcamera.
              Uses the Y plane of YUV420 -> no colour conversion cost.
              Exposure and gain are LOCKED: auto-exposure "breathing" makes the
              projected vein map flicker and fights the IR LED brightness.
* opencv    : any USB/IR webcam (cv2.VideoCapture)
* file      : a video file or a folder of images (offline testing)
* synthetic : generated forearm images (no hardware at all)
"""
from __future__ import annotations

import glob
import os
import time

import cv2
import numpy as np


class BaseCamera:
    def read(self) -> np.ndarray:
        raise NotImplementedError

    def close(self):
        pass

    def set_exposure(self, exposure_us: int, gain: float):
        pass


class PiCamera(BaseCamera):
    def __init__(self, cfg: dict):
        from picamera2 import Picamera2  # installed with: sudo apt install python3-picamera2
        try:
            from libcamera import Transform
            transform = Transform(hflip=cfg.get("hflip", False), vflip=cfg.get("vflip", False))
        except Exception:
            transform = None
        self.w, self.h = int(cfg["width"]), int(cfg["height"])
        self.cam = Picamera2()
        kwargs = dict(main={"size": (self.w, self.h), "format": "YUV420"}, buffer_count=4)
        if transform is not None:
            kwargs["transform"] = transform
        config = self.cam.create_video_configuration(**kwargs)
        self.cam.configure(config)
        frame_us = int(1e6 / float(cfg.get("framerate", 30)))
        controls = {"FrameDurationLimits": (frame_us, frame_us)}
        if not cfg.get("auto_exposure", False):
            controls.update({
                "AeEnable": False,
                "ExposureTime": int(cfg["exposure_us"]),
                "AnalogueGain": float(cfg["analogue_gain"]),
            })
        try:
            controls["AwbEnable"] = False  # colour balance is meaningless under NIR
        except Exception:
            pass
        self.cam.set_controls(controls)
        self.cam.start()
        time.sleep(0.5)  # let the sensor settle

    def read(self):
        yuv = self.cam.capture_array("main")
        return yuv[: self.h, : self.w]  # Y plane

    def set_exposure(self, exposure_us, gain):
        self.cam.set_controls({"AeEnable": False, "ExposureTime": int(exposure_us),
                               "AnalogueGain": float(gain)})

    def close(self):
        try:
            self.cam.stop()
            self.cam.close()
        except Exception:
            pass


class OpenCVCamera(BaseCamera):
    def __init__(self, cfg):
        self.cap = cv2.VideoCapture(cfg.get("opencv_index", 0))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["width"])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["height"])
        if not cfg.get("auto_exposure", False):
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)  # V4L2 manual mode
        self.hflip, self.vflip = cfg.get("hflip", False), cfg.get("vflip", False)
        if not self.cap.isOpened():
            raise RuntimeError("cannot open OpenCV camera")

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("camera read failed")
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if self.hflip or self.vflip:
            g = cv2.flip(g, -1 if (self.hflip and self.vflip) else (1 if self.hflip else 0))
        return g

    def close(self):
        self.cap.release()


class FileCamera(BaseCamera):
    """Loops a video file or a folder of images."""

    def __init__(self, cfg):
        p = cfg["file_path"]
        self.images, self.cap, self.i = [], None, 0
        if os.path.isdir(p):
            exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
            for e in exts:
                self.images += glob.glob(os.path.join(p, e))
            self.images.sort()
            if not self.images:
                raise RuntimeError(f"no images in {p}")
        else:
            self.cap = cv2.VideoCapture(p)
            if not self.cap.isOpened():
                raise RuntimeError(f"cannot open {p}")
        self.fps = float(cfg.get("framerate", 30))

    def read(self):
        time.sleep(1.0 / self.fps)
        if self.images:
            img = cv2.imread(self.images[self.i % len(self.images)], cv2.IMREAD_GRAYSCALE)
            self.i += 1
            return img
        ok, frame = self.cap.read()
        if not ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


class SyntheticCamera(BaseCamera):
    def __init__(self, cfg):
        from synthetic import make_sample
        self.make = make_sample
        self.w, self.h = int(cfg["width"]), int(cfg["height"])
        self.t0 = time.time()
        self.fps = float(cfg.get("framerate", 30))

    def read(self):
        time.sleep(1.0 / self.fps)
        t = time.time() - self.t0
        shift = (int(10 * np.sin(t * 0.7)), int(6 * np.sin(t * 0.5)))  # slow arm drift
        img, _ = self.make(self.w, self.h, seed=7, shift=shift)
        return img


def open_camera(cfg: dict) -> BaseCamera:
    backend = cfg.get("backend", "picamera2")
    if backend == "picamera2":
        return PiCamera(cfg)
    if backend == "opencv":
        return OpenCVCamera(cfg)
    if backend == "file":
        return FileCamera(cfg)
    if backend == "synthetic":
        return SyntheticCamera(cfg)
    raise ValueError(f"unknown camera backend {backend}")
