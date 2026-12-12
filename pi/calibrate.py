#!/usr/bin/env python3
"""
Camera <-> projector calibration.

PROCEDURE
  1. Mount everything in its final position. Put a matte WHITE card (paper)
     on the arm rest, at the height where the arm's skin will be.
  2. REMOVE the IR long-pass filter from the camera (it blocks the projector's
     visible light). The NoIR sensor sees visible light fine without it.
     (Alternative: use a card with a printed grey wash and keep the filter
     if your filter passes some red - usually it does not.)
  3. Start the BeagleBone server, then run:   python3 calibrate.py
  4. Put the IR filter back. Done - calibration.json is written.

Re-run whenever the camera, projector or working distance changes.

Other modes:
  python3 calibrate.py --aim      # projects a crosshair for focusing/aiming
  python3 calibrate.py --verify   # projects the grid, shows where the camera
                                  # thinks the dots are -> visual error check
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

from calibration import ProjectorMap, brightest_dot, find_dots, solve_homography  # noqa: E402
from camera import open_camera  # noqa: E402
from common import protocol as P  # noqa: E402
from common.patterns import dot_grid_points  # noqa: E402
from config import load_config, resolve  # noqa: E402
from leds import open_leds  # noqa: E402
from link import BBBLink  # noqa: E402


def grab(cam, link, spec, cc, work_size):
    link.request(P.MSG_PATTERN, spec)
    time.sleep(float(cc["settle_s"]))   # projector + camera pipeline latency
    for _ in range(3):                   # flush frames captured before the change
        cam.read()
    acc = None
    for _ in range(int(cc["average_frames"])):
        f = cv2.resize(cam.read(), work_size, interpolation=cv2.INTER_AREA).astype(np.float32)
        acc = f if acc is None else acc + f
    return (acc / int(cc["average_frames"])).astype(np.uint8)


def run_calibration(cam, link, cc, work_size, pw, ph, debug_dir, black=None):
    """Project 4 single corner dots (unambiguous orientation), then the full
    grid; returns (H camera->projector, rms px, points used)."""
    grid = dict(kind="dots", cols=int(cc["grid_cols"]), rows=int(cc["grid_rows"]),
                margin=int(cc["grid_margin"]), radius=int(cc["dot_radius"]))
    nc, nr = grid["cols"], grid["rows"]
    proj_all = dot_grid_points(pw, ph, nc, nr, grid["margin"])
    corner_idx = [0, nc - 1, nc * nr - 1, nc * (nr - 1)]
    if black is None:
        black = grab(cam, link, {"kind": "black"}, cc, work_size)
    corners_cam = []
    for k, idx in enumerate(corner_idx):
        img = grab(cam, link, dict(grid, only=[idx]), cc, work_size)
        diff = cv2.subtract(img, black)
        cv2.imwrite(os.path.join(debug_dir, f"corner{k}.png"), diff)
        p = brightest_dot(diff)
        if p is None:
            raise RuntimeError(f"corner dot {k} not seen - is the IR filter removed, "
                               f"the card in view, exposure ok? see {debug_dir}/corner{k}.png")
        corners_cam.append(p)
        print(f"[calib] corner {k}: camera ({p[0]:.1f}, {p[1]:.1f})")

    img = grab(cam, link, grid, cc, work_size)
    diff = cv2.subtract(img, black)
    cv2.imwrite(os.path.join(debug_dir, "grid.png"), diff)
    cam_all = find_dots(diff)
    print(f"[calib] grid: detected {len(cam_all)} / {nc*nr} dots")
    return solve_homography(np.float32(corners_cam), proj_all[corner_idx], cam_all, proj_all)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--aim", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    cc, pc, n = cfg["calibration"], cfg["projector"], cfg["network"]
    work_size = (int(cfg["processing"]["work_width"]), int(cfg["processing"]["work_height"]))
    link = BBBLink(n["bbb_host"], int(n["port"]), float(n["connect_timeout_s"]))
    ack = link.request(P.MSG_PING)
    pw, ph = int(ack.get("w", pc["width"])), int(ack.get("h", pc["height"]))
    print(f"[calib] projector reports {pw}x{ph}")

    if args.aim:
        link.request(P.MSG_PATTERN, {"kind": "crosshair"})
        input("Crosshair projected. Focus the projector, then press Enter to clear...")
        link.request(P.MSG_PATTERN, {"kind": "black"})
        link.close()
        return

    leds = open_leds(cfg["leds"])
    leds.off()  # IR LEDs would wash out the projected dots
    cam_cfg = dict(cfg["camera"], exposure_us=cc["exposure_us"], analogue_gain=cc["analogue_gain"],
                   auto_exposure=False)
    cam = open_camera(cam_cfg)
    debug_dir = resolve("calib_debug")
    os.makedirs(debug_dir, exist_ok=True)

    grid = dict(kind="dots", cols=int(cc["grid_cols"]), rows=int(cc["grid_rows"]),
                margin=int(cc["grid_margin"]), radius=int(cc["dot_radius"]))
    proj_all = dot_grid_points(pw, ph, grid["cols"], grid["rows"], grid["margin"])
    nc, nr = grid["cols"], grid["rows"]
    corner_idx = [0, nc - 1, nc * nr - 1, nc * (nr - 1)]

    try:
        black = grab(cam, link, {"kind": "black"}, cc, work_size)
        cv2.imwrite(os.path.join(debug_dir, "black.png"), black)

        if args.verify:
            pmap = ProjectorMap(pw, ph, resolve(pc["calibration_file"]))
            if pmap.H is None:
                print("no calibration to verify")
                return
            img = grab(cam, link, grid, cc, work_size)
            cam_pts = find_dots(cv2.subtract(img, black))
            Hinv = np.linalg.inv(pmap.matrix_for(work_size))
            expect = cv2.perspectiveTransform(proj_all.reshape(-1, 1, 2), Hinv).reshape(-1, 2)
            vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            for p in expect:
                cv2.drawMarker(vis, tuple(int(v) for v in p), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
            for p in cam_pts:
                cv2.circle(vis, tuple(int(v) for v in p), 6, (0, 255, 0), 1)
            out = os.path.join(debug_dir, "verify.png")
            cv2.imwrite(out, vis)
            print(f"[calib] wrote {out}  (red cross = predicted, green circle = detected)")
            return

        H, rms, used = run_calibration(cam, link, cc, work_size, pw, ph, debug_dir, black)
        pmap = ProjectorMap(pw, ph)
        pmap.save(resolve(pc["calibration_file"]), H, work_size, rms, used)
        print(f"[calib] DONE: {used} points, reprojection RMS = {rms:.2f} projector px")
        if rms > 2.0:
            print("[calib] WARNING: RMS > 2 px. Check focus, card flatness, and lighting.")
        print("[calib] Now put the IR long-pass filter back on the camera.")
    finally:
        try:
            link.request(P.MSG_PATTERN, {"kind": "black"})
        except Exception:
            pass
        cam.close()
        leds.close()
        link.close()


if __name__ == "__main__":
    main()
