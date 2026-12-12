"""Optional deep-learning vein segmentation (U-Net exported to ONNX).

Train with tools/train_unet.py (on a PC/GPU), copy the .onnx file to
pi/models/, then set "processing.method": "model" in config.json.

Contract (must match train_unet.py):
  input : 1 x 1 x N x N float32, pixel/255 (the CLAHE-enhanced image)
  output: 1 x 1 x N x N logits  -> sigmoid -> vein probability
Runs with onnxruntime if installed (faster on Pi 4/5), else OpenCV DNN.
"""
from __future__ import annotations

import cv2
import numpy as np


class VeinModel:
    def __init__(self, path: str, size: int = 256):
        self.size = size
        self.sess = None
        try:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            self.sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
            self.inp = self.sess.get_inputs()[0].name
            print(f"[model] onnxruntime: {path}")
        except ImportError:
            self.net = cv2.dnn.readNetFromONNX(path)
            print(f"[model] OpenCV DNN: {path}")

    def predict(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape
        x = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        x = x.astype(np.float32)[None, None] / 255.0
        if self.sess is not None:
            y = self.sess.run(None, {self.inp: x})[0]
        else:
            self.net.setInput(x)
            y = self.net.forward()
        y = 1.0 / (1.0 + np.exp(-y[0, 0]))
        return cv2.resize(y.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
