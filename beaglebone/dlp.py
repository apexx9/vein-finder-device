"""DLPC2607 (DLP LightCrafter Display 2000 EVM) control over I2C.

The EVM's video comes from the BeagleBone's LCD controller (framebuffer
/dev/fb0, 640x360 nHD). The DLPC2607 controller must additionally be told
over I2C to take its input from the parallel RGB port, otherwise it shows its
splash screen / test pattern.

Uses the `i2cset` CLI (package i2c-tools) so no Python I2C library is needed.
Commands are 4-byte block writes:  i2cset -y <bus> 0x1b <reg> b3 b2 b1 b0 i

If the image stays dark, run TI's own scripts that ship on the BeagleBone
image in /opt/scripts/device/bone/capes/DLPDLCR2000/ and compare with
config.json "init_commands" (see TI DLPU049 and the DLPC2607 Programmer's
Guide DLPU013 for register meanings).
"""
from __future__ import annotations

import shutil
import subprocess


def _i2c_ok(bus: int, addr: str) -> bool:
    try:
        r = subprocess.run(["i2cget", "-y", str(bus), addr, "0x0b"],
                           capture_output=True, text=True, timeout=3)
        return r.returncode == 0
    except Exception:
        return False


def find_bus(preferred: int, addr: str) -> int | None:
    """The EVM is on bus 2 on older kernels and often bus 3 on newer ones."""
    for bus in [preferred, 2, 3, 1, 0]:
        if _i2c_ok(bus, addr):
            return bus
    return None


def init_dlp(cfg: dict) -> bool:
    if not cfg.get("init_on_start", True):
        return True
    if shutil.which("i2cset") is None:
        print("[dlp] i2c-tools not installed (sudo apt install i2c-tools); skipping DLP init")
        return False
    addr = cfg.get("i2c_addr", "0x1b")
    bus = find_bus(int(cfg.get("i2c_bus", 2)), addr)
    if bus is None:
        print(f"[dlp] DLPC2607 not found at {addr} on any I2C bus. Is the EVM powered "
              f"(5 V on J2 recommended) and the cape overlay loaded?")
        return False
    ok = True
    for cmd in cfg.get("init_commands", []):
        args = ["i2cset", "-y", str(bus), addr] + [str(c) for c in cmd] + ["i"]
        r = subprocess.run(args, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"[dlp] FAILED: {' '.join(args)} -> {r.stderr.strip()}")
            ok = False
    print(f"[dlp] DLPC2607 on bus {bus} initialised" if ok else "[dlp] init had errors")
    return ok
