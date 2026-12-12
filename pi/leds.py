"""Control of the 48-LED NIR array.

NEVER drive the array from a GPIO pin directly. The GPIO only switches a
logic-level N-MOSFET (e.g. IRLZ44N / AO3400) or the enable pin of a
constant-current LED driver. See README "LED driver" section.

Modes
-----
gpio    : simple on/off (recommended with a constant-current driver; brightness
          is set by the driver's sense resistor -> zero flicker)
hw_pwm  : hardware PWM through /sys/class/pwm (needs `dtoverlay=pwm` in
          /boot/firmware/config.txt). Use >= 20 kHz so the rolling shutter
          never sees PWM banding. Software PWM (gpiozero default) WILL band.
none    : no LED control (LEDs hard-wired on, or testing on a PC)
"""
from __future__ import annotations

import os
import time


class _NoLeds:
    def on(self, brightness=None): pass
    def off(self): pass
    def close(self): pass


class _GpioLeds:
    def __init__(self, cfg):
        from gpiozero import OutputDevice
        self.dev = OutputDevice(int(cfg["gpio_pin"]), active_high=True, initial_value=False)

    def on(self, brightness=None):
        self.dev.on()

    def off(self):
        self.dev.off()

    def close(self):
        self.dev.off()
        self.dev.close()


class _HwPwmLeds:
    def __init__(self, cfg):
        self.base = f"/sys/class/pwm/pwmchip{int(cfg['pwm_chip'])}"
        self.ch = int(cfg["pwm_channel"])
        self.path = f"{self.base}/pwm{self.ch}"
        if not os.path.exists(self.path):
            with open(f"{self.base}/export", "w") as f:
                f.write(str(self.ch))
            time.sleep(0.2)
        self.period = int(1e9 / float(cfg.get("pwm_frequency_hz", 25000)))
        self._w("enable", 0)
        self._w("duty_cycle", 0)
        self._w("period", self.period)
        self.brightness = float(cfg.get("brightness", 0.8))

    def _w(self, name, val):
        with open(f"{self.path}/{name}", "w") as f:
            f.write(str(val))

    def on(self, brightness=None):
        if brightness is not None:
            self.brightness = max(0.0, min(1.0, float(brightness)))
        self._w("duty_cycle", int(self.period * self.brightness))
        self._w("enable", 1)

    def off(self):
        self._w("duty_cycle", 0)
        self._w("enable", 0)

    def close(self):
        try:
            self.off()
        except OSError:
            pass


def open_leds(cfg: dict):
    mode = cfg.get("mode", "gpio")
    try:
        if mode == "gpio":
            return _GpioLeds(cfg)
        if mode == "hw_pwm":
            return _HwPwmLeds(cfg)
    except Exception as e:  # running on a PC, missing permissions, etc.
        print(f"[leds] {mode} unavailable ({e}); continuing without LED control")
    return _NoLeds()
