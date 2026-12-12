"""
Wire protocol shared by the Raspberry Pi (client) and the BeagleBone (server).

Every message on the TCP stream is:

    +--------+-----+------+-----+---------+--------+-------------+
    | magic  | ver | type | seq | t_sent  | length | payload ... |
    | 4s     | B   | B    | I   | d       | I      | length bytes|
    +--------+-----+------+-----+---------+--------+-------------+
      b"VEIN"                    unix time  bytes

Network byte order. Header is 22 bytes.

Message types
-------------
FRAME    Pi -> BBB   payload = struct "!HHB" (width, height, codec) + data
                     codec 0 = zlib-compressed uint8 grayscale image
                     The image is ALREADY in projector pixel space (warped on
                     the Pi), so the BeagleBone only has to colourise + blit.
PATTERN  Pi -> BBB   payload = UTF-8 JSON describing a calibration pattern.
                     BBB displays it and answers with ACK (same seq).
CLEAR    Pi -> BBB   blank the projector.
PING     Pi -> BBB   keep-alive, answered with ACK.
CONFIG   Pi -> BBB   UTF-8 JSON with runtime display settings (colour, gain).
ACK      BBB -> Pi   payload = UTF-8 JSON (e.g. {"w":640,"h":360}).

Only numpy + stdlib are needed to decode, which keeps the BeagleBone light.
"""
from __future__ import annotations

import json
import socket
import struct
import time
import zlib

import numpy as np

MAGIC = b"VEIN"
VERSION = 1
HEADER = struct.Struct("!4sBBIdI")
FRAME_SUBHEADER = struct.Struct("!HHB")
MAX_PAYLOAD = 8 * 1024 * 1024

MSG_FRAME = 1
MSG_PATTERN = 2
MSG_CLEAR = 3
MSG_PING = 4
MSG_CONFIG = 5
MSG_ACK = 10

CODEC_ZLIB_GRAY = 0

DEFAULT_PORT = 5005


class ProtocolError(Exception):
    pass


def pack(msg_type: int, payload: bytes = b"", seq: int = 0) -> bytes:
    return HEADER.pack(MAGIC, VERSION, msg_type, seq & 0xFFFFFFFF, time.time(), len(payload)) + payload


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("socket closed")
        buf.extend(chunk)
    return bytes(buf)


def recv_message(sock: socket.socket):
    """Blocking read of one message. Returns (type, seq, t_sent, payload)."""
    hdr = recv_exact(sock, HEADER.size)
    magic, ver, mtype, seq, t_sent, length = HEADER.unpack(hdr)
    if magic != MAGIC:
        raise ProtocolError(f"bad magic {magic!r}")
    if ver != VERSION:
        raise ProtocolError(f"unsupported protocol version {ver}")
    if length > MAX_PAYLOAD:
        raise ProtocolError(f"payload too large: {length}")
    payload = recv_exact(sock, length) if length else b""
    return mtype, seq, t_sent, payload


# ---------------------------------------------------------------- frames ---
def encode_frame(img: np.ndarray, level: int = 1) -> bytes:
    """img: HxW uint8 (projector space). zlib level 1 is fast and a binary
    vein mask still compresses ~20-50x."""
    if img.dtype != np.uint8 or img.ndim != 2:
        raise ValueError("frame must be a 2-D uint8 array")
    h, w = img.shape
    return FRAME_SUBHEADER.pack(w, h, CODEC_ZLIB_GRAY) + zlib.compress(
        np.ascontiguousarray(img).tobytes(), level)


def decode_frame(payload: bytes) -> np.ndarray:
    w, h, codec = FRAME_SUBHEADER.unpack_from(payload)
    if codec != CODEC_ZLIB_GRAY:
        raise ProtocolError(f"unknown codec {codec}")
    raw = zlib.decompress(payload[FRAME_SUBHEADER.size:])
    if len(raw) != w * h:
        raise ProtocolError("frame size mismatch")
    return np.frombuffer(raw, dtype=np.uint8).reshape(h, w)


def encode_json(obj) -> bytes:
    return json.dumps(obj).encode("utf-8")


def decode_json(payload: bytes):
    return json.loads(payload.decode("utf-8")) if payload else {}


def tune_socket(sock: socket.socket) -> None:
    """Low-latency settings: no Nagle, keep-alive."""
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
