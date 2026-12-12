"""Pi -> BeagleBone link.

* Frames go through a 1-slot "latest frame" mailbox: if the network or the
  BeagleBone is slow, old frames are DROPPED rather than queued. Queuing would
  make the projection lag further and further behind the arm.
* Auto-reconnects forever, so you can power the boards in any order.
* request() is a synchronous call (used by calibration) that waits for ACK.
"""
from __future__ import annotations

import os
import socket
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import protocol as P  # noqa: E402


class BBBLink:
    def __init__(self, host: str, port: int = P.DEFAULT_PORT, timeout: float = 3.0, zlib_level: int = 1):
        self.host, self.port, self.timeout, self.level = host, port, timeout, zlib_level
        self.sock: socket.socket | None = None
        self.lock = threading.Lock()
        self.cv = threading.Condition()
        self.pending = None
        self.seq = 0
        self.running = True
        self.sent = 0
        self.bytes = 0
        self.connected = False
        self._last_err = 0.0
        self.thread = threading.Thread(target=self._sender, daemon=True)
        self.thread.start()

    # -------------------------------------------------------- connection --
    def _connect(self) -> bool:
        if self.sock is not None:
            return True
        try:
            s = socket.create_connection((self.host, self.port), timeout=self.timeout)
            P.tune_socket(s)
            s.settimeout(self.timeout)
            self.sock = s
            self.connected = True
            print(f"[link] connected to BeagleBone {self.host}:{self.port}")
            return True
        except OSError as e:
            if time.time() - self._last_err > 5:
                print(f"[link] cannot reach {self.host}:{self.port} ({e}); retrying")
                self._last_err = time.time()
            return False

    def _drop(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
        self.sock = None
        if self.connected:
            print("[link] connection lost")
        self.connected = False

    def _send_raw(self, data: bytes) -> bool:
        with self.lock:
            if not self._connect():
                return False
            try:
                self.sock.sendall(data)
                return True
            except OSError:
                self._drop()
                return False

    # -------------------------------------------------------------- API ---
    def send_frame(self, img):
        """Non-blocking. Replaces any frame not yet sent."""
        with self.cv:
            self.pending = img
            self.cv.notify()

    def _sender(self):
        while self.running:
            with self.cv:
                while self.pending is None and self.running:
                    self.cv.wait(0.5)
                img, self.pending = self.pending, None
            if img is None:
                continue
            self.seq += 1
            payload = P.encode_frame(img, self.level)
            if self._send_raw(P.pack(P.MSG_FRAME, payload, self.seq)):
                self.sent += 1
                self.bytes += len(payload)
            else:
                time.sleep(0.5)

    def request(self, mtype: int, obj=None, timeout: float = 5.0):
        """Send a message and wait for the BeagleBone's ACK. Returns ACK dict."""
        with self.lock:
            if not self._connect():
                raise ConnectionError("BeagleBone not reachable")
            self.seq += 1
            seq = self.seq
            try:
                self.sock.sendall(P.pack(mtype, P.encode_json(obj) if obj is not None else b"", seq))
                self.sock.settimeout(timeout)
                while True:
                    t, rseq, _, payload = P.recv_message(self.sock)
                    if t == P.MSG_ACK and rseq == seq:
                        return P.decode_json(payload)
            except (OSError, P.ProtocolError):
                self._drop()
                raise
            finally:
                if self.sock is not None:
                    self.sock.settimeout(self.timeout)

    def clear(self):
        self._send_raw(P.pack(P.MSG_CLEAR))

    def close(self):
        self.running = False
        with self.cv:
            self.cv.notify()
        try:
            self.clear()
        except Exception:
            pass
        self._drop()
