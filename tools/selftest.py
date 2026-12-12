#!/usr/bin/env python3
"""
End-to-end self-test on ONE machine, no hardware needed.

  * starts the BeagleBone server in-process (null display) on a local port
  * a simulated camera "looks at" whatever the server projects through a known,
    deliberately skewed + mirrored geometry
  * runs the real calibration routine and checks the recovered mapping
  * streams synthetic vein frames through the real Pi pipeline + TCP link
  * checks the watchdog blanks the projector when frames stop

  python3 tools/selftest.py
"""
from __future__ import annotations

import copy
import os
import sys
import tempfile
import threading
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pi"))
sys.path.insert(0, os.path.join(ROOT, "beaglebone"))
sys.path.insert(0, ROOT)

from common import protocol as P  # noqa: E402
from common.patterns import dot_grid_points  # noqa: E402
import server as bbb  # noqa: E402
from display import NullDisplay  # noqa: E402
from calibrate import run_calibration  # noqa: E402
from calibration import ProjectorMap  # noqa: E402
from config import load_config  # noqa: E402
from enhance import VeinEnhancer  # noqa: E402
from link import BBBLink  # noqa: E402
from synthetic import make_sample  # noqa: E402

PORT = 5099
WORK = (640, 480)
PW, PH = 640, 360

# Ground-truth geometry: projector pixel -> camera pixel (rotated, scaled,
# perspective, and MIRRORED, like a projector reflected via a mirror)
src = np.float32([[0, 0], [PW, 0], [PW, PH], [0, PH]])
dst = np.float32([[560, 70], [90, 95], [120, 420], [540, 390]])
H_PROJ_TO_CAM = cv2.getPerspectiveTransform(src, dst)


class SimCamera:
    def __init__(self, disp: NullDisplay):
        self.disp = disp
        self.rng = np.random.default_rng(0)

    def read(self):
        time.sleep(0.01)
        proj = self.disp.last if self.disp.last is not None else np.zeros((PH, PW), np.uint8)
        cam = cv2.warpPerspective(proj, H_PROJ_TO_CAM, WORK)
        cam = cv2.GaussianBlur(cam, (0, 0), 1.2).astype(np.float32) * 0.8 + 30  # card + ambient
        cam += self.rng.normal(0, 3, cam.shape)
        return np.clip(cam, 0, 255).astype(np.uint8)

    def close(self):
        pass


def main():
    ok = True
    cfg_b = bbb.load_config(None, [f"port={PORT}", "display.backend=null", "watchdog_s=0.4"])
    disp = NullDisplay(copy.deepcopy(cfg_b["display"]))
    srv = bbb.VeinServer(cfg_b, disp)
    th = threading.Thread(target=srv.serve, daemon=True)
    th.start()
    time.sleep(0.3)

    # ---------------------------------------------------- calibration -----
    print("\n=== calibration ===")
    cfg = load_config(None, [])
    cc = dict(cfg["calibration"], settle_s=0.05, average_frames=2)
    link = BBBLink("127.0.0.1", PORT)
    ack = link.request(P.MSG_PING)
    assert (ack["w"], ack["h"]) == (PW, PH), ack
    cam = SimCamera(disp)
    with tempfile.TemporaryDirectory() as td:
        H, rms, used = run_calibration(cam, link, cc, WORK, PW, PH, td)
        pm = ProjectorMap(PW, PH)
        pm.save(os.path.join(td, "calib.json"), H, WORK, rms, used)
    # check: projector points -> camera (truth) -> projector (estimated)
    pts = dot_grid_points(PW, PH, 11, 7, 20)
    cam_pts = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H_PROJ_TO_CAM)
    back = cv2.perspectiveTransform(cam_pts, H).reshape(-1, 2)
    err = np.linalg.norm(back - pts, axis=1)
    print(f"points used {used}, fit rms {rms:.2f} px, true error mean {err.mean():.2f} / max {err.max():.2f} projector px")
    if err.max() > 2.0:
        print("FAIL: calibration error too large")
        ok = False

    # ------------------------------------------------------ streaming -----
    print("\n=== streaming ===")
    pr = dict(cfg["processing"])
    enh = VeinEnhancer(pr)
    n0 = disp.count
    overlaps = []
    for i in range(30):
        img, gt = make_sample(*WORK, seed=3, shift=(i % 5, 0))
        res = enh.process(img)
        proj = pm.warp(res["output"])
        link.send_frame(proj)
        time.sleep(0.03)
        # the projected map, seen back through the camera, must sit on the veins
        if disp.last is not None and i > 5:
            seen = cv2.warpPerspective(disp.last, H_PROJ_TO_CAM, WORK) > 127
            g = cv2.dilate(gt, np.ones((7, 7), np.uint8)) > 0
            overlaps.append((seen & g).sum() / max(seen.sum(), 1))
    time.sleep(0.2)
    got = disp.count - n0
    print(f"frames displayed {got}/30 (drops are expected & intended when sender is faster)")
    print(f"projected pixels landing on true veins: {100*np.mean(overlaps):.1f} %")
    if got < 10 or np.mean(overlaps) < 0.9:
        print("FAIL: streaming / alignment")
        ok = False

    # -------------------------------------------------------- watchdog ----
    b0 = disp.blanks
    time.sleep(0.8)
    print(f"\n=== watchdog === blanked after frames stopped: {disp.blanks > b0}")
    ok &= disp.blanks > b0

    link.close()
    srv.stop.set()
    th.join(2)
    print("\nSELFTEST", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
