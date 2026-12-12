#!/usr/bin/env python3
"""
Vein finder - BeagleBone Black side.

Receives vein maps (already warped into projector pixels by the Pi) over
TCP and paints them onto the DLP LightCrafter Display 2000 via /dev/fb0.

Safety behaviour: if no fresh frame arrives within `watchdog_s` (Pi crashed,
cable pulled, Wi-Fi hiccup) the projector is BLANKED. A frozen vein map that
no longer matches the arm is worse than no map.

Usage:
  sudo python3 server.py                          # normal (needs fb + i2c access)
  python3 server.py --set display.backend=window  # test on a PC with an OpenCV window
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import select
import signal
import socket
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

import numpy as np  # noqa: E402

from common import protocol as P  # noqa: E402
from common.patterns import render_pattern  # noqa: E402
from display import open_display  # noqa: E402


def load_config(path, overrides):
    with open(os.path.join(HERE, "config.json")) as f:
        cfg = json.load(f)
    if path:
        with open(path) as f:
            user = json.load(f)
        for k, v in user.items():
            if isinstance(v, dict):
                cfg.setdefault(k, {}).update(v)
            else:
                cfg[k] = v
    for item in overrides:
        key, _, raw = item.partition("=")
        try:
            val = json.loads(raw)
        except json.JSONDecodeError:
            val = raw
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = val
    return cfg


class VeinServer:
    def __init__(self, cfg: dict, display):
        self.cfg = cfg
        self.disp = display
        self.watchdog = float(cfg.get("watchdog_s", 0.5))
        self.stop = threading.Event()
        self.frames = 0
        self.last_frame_t = 0.0
        self.blanked = True
        self.pattern_mode = False
        self.lat_acc, self.lat_n = 0.0, 0

    def serve(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.cfg.get("listen_host", "0.0.0.0"), int(self.cfg["port"])))
        srv.listen(1)
        srv.settimeout(0.5)
        print(f"[server] listening on port {self.cfg['port']}")
        self.disp.blank()
        while not self.stop.is_set():
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            print(f"[server] Pi connected from {addr[0]}")
            P.tune_socket(conn)
            try:
                self.handle(conn)
            except (ConnectionError, OSError, P.ProtocolError) as e:
                print(f"[server] connection ended: {e}")
            finally:
                conn.close()
                self.disp.blank()
                self.blanked = True
                self.pattern_mode = False
        srv.close()

    def _ack(self, conn, seq, extra=None):
        d = {"w": self.disp.w, "h": self.disp.h}
        if extra:
            d.update(extra)
        conn.sendall(P.pack(P.MSG_ACK, P.encode_json(d), seq))

    def handle(self, conn):
        # Wait for data with select() (so the watchdog can run), then read a
        # WHOLE message with a generous timeout. A timeout in the middle of a
        # message would desynchronise the stream.
        conn.settimeout(5.0)
        poll = min(0.1, self.watchdog / 2)
        t_stat = time.time()
        while not self.stop.is_set():
            ready, _, _ = select.select([conn], [], [], poll)
            if not ready:
                self._check_watchdog()
                continue
            mtype, seq, t_sent, payload = P.recv_message(conn)

            if mtype == P.MSG_FRAME:
                img = P.decode_frame(payload)
                self.pattern_mode = False
                self.disp.show(img, colorize=True)
                self.frames += 1
                self.last_frame_t = time.time()
                self.blanked = False
                lat = self.last_frame_t - t_sent
                if 0 <= lat < 5:  # only meaningful if clocks are NTP-synced
                    self.lat_acc += lat
                    self.lat_n += 1
            elif mtype == P.MSG_PATTERN:
                spec = P.decode_json(payload)
                img = render_pattern(spec, self.disp.w, self.disp.h)
                self.pattern_mode = spec.get("kind") != "black"
                self.disp.show(img, colorize=False)
                self._ack(conn, seq)
            elif mtype == P.MSG_CLEAR:
                self.disp.blank()
                self.blanked = True
                self.pattern_mode = False
            elif mtype == P.MSG_PING:
                self._ack(conn, seq, {"frames": self.frames})
            elif mtype == P.MSG_CONFIG:
                self.disp.update(P.decode_json(payload))
                self._ack(conn, seq)
            self._check_watchdog()

            now = time.time()
            if now - t_stat >= 5:
                lat = f", net+decode latency {1000*self.lat_acc/self.lat_n:.0f} ms" if self.lat_n else ""
                print(f"[server] {self.frames} frames total{lat}", flush=True)
                t_stat, self.lat_acc, self.lat_n = now, 0.0, 0

    def _check_watchdog(self):
        if self.pattern_mode or self.blanked:
            return
        if time.time() - self.last_frame_t > self.watchdog:
            self.disp.blank()
            self.blanked = True
            print("[server] watchdog: no fresh frames -> projector blanked")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--test-pattern", default=None,
                    help="just show a pattern (crosshair|white|dots) and exit on Ctrl+C")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)

    if cfg["display"].get("backend") == "fbdev":
        from dlp import init_dlp
        init_dlp(cfg.get("dlp", {}))
    disp = open_display(copy.deepcopy(cfg["display"]))

    if args.test_pattern:
        disp.show(render_pattern({"kind": args.test_pattern}, disp.w, disp.h), colorize=False)
        print("showing test pattern; Ctrl+C to exit")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            disp.close()
        return

    server = VeinServer(cfg, disp)
    signal.signal(signal.SIGTERM, lambda *a: server.stop.set())
    signal.signal(signal.SIGINT, lambda *a: server.stop.set())
    try:
        server.serve()
    finally:
        disp.close()
        print("[server] stopped")


if __name__ == "__main__":
    main()
