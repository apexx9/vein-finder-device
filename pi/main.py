#!/usr/bin/env python3
"""
Vein finder - Raspberry Pi side.

  capture NIR frame -> enhance/segment veins -> warp into projector space
  -> send to BeagleBone (which projects it onto the skin)

Usage:
  python3 main.py                                # normal run (headless)
  python3 main.py --preview                      # local window with 4-panel debug view
  python3 main.py --http 8080                    # debug view in a browser: http://<pi>:8080/
  python3 main.py --set processing.method=adaptive --set network.bbb_host=10.0.0.2
  python3 main.py --record 15                    # also save raw frames every 15th frame
  python3 main.py --no-send                      # processing only (no BeagleBone)
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

from calibration import ProjectorMap  # noqa: E402
from camera import open_camera  # noqa: E402
from config import load_config, resolve  # noqa: E402
from enhance import VeinEnhancer, debug_mosaic  # noqa: E402
from leds import open_leds  # noqa: E402


class MJPEGServer:
    """Tiny browser preview: open http://<pi-ip>:<port>/ on your laptop."""

    def __init__(self, port: int):
        self.jpeg = None
        self.cv = threading.Condition()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path != "/":
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        with server.cv:
                            server.cv.wait(2.0)
                            data = server.jpeg
                        if data is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        print(f"[debug] preview at http://<this-pi>:{port}/")

    def publish(self, img):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            with self.cv:
                self.jpeg = buf.tobytes()
                self.cv.notify_all()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--http", type=int, default=None, help="MJPEG debug port (0=off)")
    ap.add_argument("--record", type=int, default=0, help="save every Nth raw frame")
    ap.add_argument("--no-send", action="store_true")
    ap.add_argument("--frames", type=int, default=0, help="stop after N frames (testing)")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    pc, pr = cfg["projector"], cfg["processing"]

    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *a: stop.set())
    signal.signal(signal.SIGINT, lambda *a: stop.set())

    leds = open_leds(cfg["leds"])
    cam = open_camera(cfg["camera"])
    enh = VeinEnhancer(pr)
    pmap = ProjectorMap(pc["width"], pc["height"], resolve(pc["calibration_file"]))
    if pmap.H is None:
        print("[calib] NO calibration found - projection will NOT line up with the veins. "
              "Run calibrate.py first.")

    link = None
    if not args.no_send:
        from link import BBBLink
        n = cfg["network"]
        link = BBBLink(n["bbb_host"], int(n["port"]), float(n["connect_timeout_s"]), int(n["zlib_level"]))

    http_port = args.http if args.http is not None else int(cfg["debug"].get("http_port", 0))
    mjpeg = MJPEGServer(http_port) if http_port else None
    save_dir = resolve(cfg["debug"]["save_dir"])
    if args.record:
        os.makedirs(save_dir, exist_ok=True)

    leds.on(cfg["leds"].get("brightness"))
    print("[main] running - Ctrl+C to stop")
    frame_i, t_stat, n_stat, proc_acc = 0, time.time(), 0, 0.0
    try:
        while not stop.is_set():
            gray = cam.read()
            res = enh.process(gray)
            proj = pmap.warp(res["output"])
            if link:
                link.send_frame(proj)

            frame_i += 1
            n_stat += 1
            proc_acc += res["timings"]["total"]
            if args.record and frame_i % args.record == 0:
                cv2.imwrite(os.path.join(save_dir, f"raw_{int(time.time()*1000)}.png"), gray)

            if args.preview or mjpeg:
                mosaic = debug_mosaic(res)
                if mjpeg:
                    mjpeg.publish(mosaic)
                if args.preview:
                    cv2.imshow("veinfinder (q=quit, s=save, m=method)", mosaic)
                    k = cv2.waitKey(1) & 0xFF
                    if k == ord("q"):
                        break
                    if k == ord("s"):
                        os.makedirs(save_dir, exist_ok=True)
                        ts = int(time.time() * 1000)
                        cv2.imwrite(os.path.join(save_dir, f"raw_{ts}.png"), gray)
                        cv2.imwrite(os.path.join(save_dir, f"mosaic_{ts}.png"), mosaic)
                        print(f"[main] saved {ts}")
                    if k == ord("m"):
                        order = ["hessian", "adaptive"] + (["model"] if enh.model else [])
                        pr["method"] = order[(order.index(pr["method"]) + 1) % len(order)]
                        enh.reset()
                        print(f"[main] method -> {pr['method']}")

            now = time.time()
            if now - t_stat >= 2.0:
                fps = n_stat / (now - t_stat)
                msg = f"[main] {fps:5.1f} fps | processing {1000*proc_acc/n_stat:5.1f} ms"
                if link:
                    msg += f" | sent {link.sent} | {'connected' if link.connected else 'DISCONNECTED'}"
                print(msg, flush=True)
                t_stat, n_stat, proc_acc = now, 0, 0.0
            if args.frames and frame_i >= args.frames:
                break
    finally:
        print("[main] shutting down")
        leds.off()
        leds.close()
        if link:
            link.close()
        cam.close()
        if args.preview:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
