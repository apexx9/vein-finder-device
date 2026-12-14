# Build and setup guide: NIR Vein Finder (Raspberry Pi + BeagleBone Black + DLP2000)

← Back to the [project overview](../README.md). All commands below are run from the repository root.

A NoIR camera and a 48-LED near-infrared array image the veins. The Raspberry Pi
enhances and segments the veins, then warps the map into projector coordinates.
The BeagleBone Black receives the map over Ethernet or Wi-Fi and projects it back
onto the skin through the TI DLP2000 pico projector.

```
 48x 850nm LEDs ──► skin ──► [IR long-pass filter] ──► Pi NoIR camera
                     ▲                                       │ CSI
                     │ green light                    Raspberry Pi 4/5
                     │                     capture → ROI → flat-field → CLAHE →
            DLP2000 projector              Hessian vesselness → temporal filter →
                     ▲                     hysteresis → cleanup → warp (homography)
                     │ /dev/fb0 + I2C                        │ TCP :5005 (zlib mask)
              BeagleBone Black  ◄────────── Ethernet ────────┘
              decode → colour LUT → framebuffer, watchdog blank
```

> ⚠️ **This is not a medical device.** It is an educational/research prototype. It
> has not been validated, it can show veins in the wrong place, and it must not
> be the only guide for any needle procedure on a person.

---

## 1. Project layout

```
veinfinder/
├── common/            shared by both boards
│   ├── protocol.py    TCP message format (numpy-only decoding)
│   └── patterns.py    calibration patterns (numpy-only)
├── pi/                → copy to the Raspberry Pi
│   ├── main.py        the application
│   ├── calibrate.py   camera ↔ projector calibration (+ --aim, --verify)
│   ├── enhance.py     the vein-enhancement pipeline
│   ├── camera.py      Picamera2 / USB / file / synthetic sources
│   ├── leds.py        IR LED array control (GPIO or hardware PWM)
│   ├── calibration.py homography maths
│   ├── link.py        network client (latest-frame, auto-reconnect)
│   ├── model.py       optional U-Net (ONNX) inference
│   ├── synthetic.py   fake NIR arm images for testing
│   └── config.json    ALL tunable settings
├── beaglebone/        → copy to the BeagleBone
│   ├── server.py      receiver + projector driver + watchdog
│   ├── display.py     /dev/fb0 writer (RGB565/24/32-bit)
│   ├── dlp.py         DLPC2607 I2C init (auto-detects bus 2/3)
│   └── config.json
├── tools/
│   ├── selftest.py          whole system on one PC, no hardware
│   ├── test_pipeline.py     tune the pipeline on saved images
│   ├── make_pseudo_labels.py label your own captures automatically
│   └── train_unet.py        train a U-Net and export ONNX for the Pi
└── systemd/           autostart units for both boards
```

Copy the **whole folder** to both boards, because each one needs `common/`.

---

## 2. Things to get right (in order of importance)

### 2.1 Optics matter more than code
| Topic | Recommendation | Why |
|---|---|---|
| Wavelength | **850 nm** LEDs | Deoxygenated haemoglobin absorbs strongly here, and silicon sensors are far more sensitive at 850 nm than at 940 nm. 940 nm also works, but the image is darker and noisier. |
| Camera filter | **IR long-pass filter, 760–800 nm**, in front of the NoIR lens | This is critical. It blocks room light and also blocks the projector's own green light. Without it the camera sees the projection, which creates a feedback loop. Exposed photographic film, which some hobby builds use, works as a cheap substitute. |
| Glare | Linear polariser on the LEDs and a second one **crossed at 90°** on the lens | Skin's specular shine hides veins. Crossed polarisers remove the shine and give a large gain in contrast. |
| Uniform light | Put the 48 LEDs in a **ring around the lens** with a diffuser such as frosted acrylic | Flat-field correction can fix gradual unevenness, but it can't recover clipped hot-spots. |
| Exposure | Locked; the code disables auto-exposure | Auto-exposure "breathing" makes the projected map flicker. |
| Stray light | Hood or shroud around the camera, and dim the room | The DLP2000 gives only about 20 lumens, so it is only visible in a dim room. |

### 2.2 LED driver (48 LEDs)
Typical 850 nm 5 mm LEDs run at about 1.5 V forward voltage and 50–100 mA, so 48 of
them draw **2.4–4.8 A** if all are in parallel. The Pi cannot supply this.

* Recommended: a **12 V supply, 8 strings of 6 LEDs in series** (6 × 1.5 = 9 V),
  each string with its own resistor: R = (12 − 9) / 0.05 A ≈ **62 Ω, ½ W**. The total is about 0.4 A.
  Alternatively use a constant-current LED driver with a PWM/EN pin, which is better.
* Switch with a logic-level N-MOSFET (AO3400, IRLZ44N): Pi GPIO18 → 100 Ω → gate,
  plus a 10 kΩ gate-to-GND pull-down. Connect the LED strings between +12 V and the drain.
  Source to GND, and **join the 12 V GND to the Pi GND**.
* Dimming: use `leds.mode = "hw_pwm"` (≥ 20 kHz, needs `dtoverlay=pwm` in
  `/boot/firmware/config.txt`). **Do not use software PWM**, because the rolling shutter turns it into stripes.
* Eye safety: 850 nm is almost invisible, so your blink reflex won't protect you. Don't look into the array,
  and keep the irradiance moderate (IEC 62471).

### 2.3 Mechanical geometry (alignment accuracy)
* The calibration is a **homography**, which is exact for one plane at one distance.
  Build a **fixed stand and arm rest** so the arm is always at the calibrated distance
  (about 25–35 cm, set by the projector's focus).
* Mount the camera and projector **as close together as possible**. Parallax error grows with
  the baseline and with height changes such as a thick arm or a thin arm.
* Advanced option: mount them **coaxially** with a *hot mirror* (it reflects IR to the camera
  and passes visible light from the projector). Both then share one optical axis, and the
  alignment holds at any distance. This is a standard trick in camera-projector systems.

### 2.4 Latency
Rough budget: exposure (12 ms) + pipeline (30–50 ms on Pi 4) + Ethernet (<2 ms) +
BBB decode/blit (5–10 ms) + projector frame (16 ms) ≈ **80–100 ms**. The arm must
stay still, which is true of all such devices. The code keeps latency bounded:
* The Pi sends only the **latest** frame and drops stale ones, so latency never builds up in a queue.
* `TCP_NODELAY` is on, and the mask is zlib-compressed (about 5–20 KB/frame).
* The BBB **watchdog blanks the projector** if frames stop for 0.5 s.

### 2.5 Why process on the Pi and only display on the BeagleBone
The BBB has a single 1 GHz Cortex-A8 core. All the heavy work, including the warp, runs on
the Pi. The BBB only decompresses the mask, applies a colour lookup table and writes the framebuffer. It needs
only `numpy`, not OpenCV.

---

## 3. Raspberry Pi setup (Pi 4 or 5, Raspberry Pi OS Bookworm)

```bash
sudo apt update
sudo apt install -y python3-picamera2 python3-opencv python3-numpy python3-gpiozero
# copy the veinfinder folder to /home/pi/veinfinder
rpicam-hello -t 2000          # check that the camera works (libcamera-hello on older images)
```
For NoIR v2 or v3 nothing else is needed. Check that `camera.width/height` is a mode
your sensor supports (1280×960 works on v2 and v3).

**Direct Ethernet link with static IPs** (recommended over Wi-Fi for low jitter):
```bash
# Pi
sudo nmcli con add type ethernet ifname eth0 con-name vein ipv4.method manual ipv4.addresses 10.0.0.1/24
sudo nmcli con up vein
```
For Wi-Fi, put both boards on the same network and set `network.bbb_host` to the BBB's IP.

## 4. BeagleBone Black + DLP2000 setup

1. Flash a recent **official BeagleBoard Debian image**. The DLPDLCR2000EVM's EEPROM
   makes the BBB load the right cape overlay at boot.
2. Power the EVM from an external **5 V / 3 A supply on J2**. Powering it only from the
   BBB is a common cause of the "DLPC2607 not found on I2C" problem.
3. The DLP uses the LCD pins, which **conflict with HDMI**. If the image stays blank, set
   `disable_uboot_overlay_video=1` in `/boot/uEnv.txt` and reboot.
4. Packages and console mode (no desktop drawing over the projection):
   ```bash
   sudo apt install -y python3-numpy i2c-tools
   sudo systemctl set-default multi-user.target     # if a desktop image was installed
   sudo i2cdetect -y -r 2 ; sudo i2cdetect -y -r 3  # look for 0x1b
   ```
5. Static IP `10.0.0.2/24` on eth0 (with `nmcli` as above, or `connmanctl` on older images).
6. Test the projector by itself:
   ```bash
   sudo python3 beaglebone/server.py --test-pattern crosshair
   ```
   If nothing is shown, compare `dlp.init_commands` in `beaglebone/config.json` with TI's
   scripts in `/opt/scripts/device/bone/capes/DLPDLCR2000/` and with the DLPDLCR2000EVM
   User's Guide (DLPU049) and the DLPC2607 Programmer's Guide (DLPU013).

## 5. First run

```bash
# 0) on any PC: prove that the software works (no hardware needed)
python3 tools/selftest.py                    # -> SELFTEST PASSED

# 1) BeagleBone
sudo python3 beaglebone/server.py

# 2) Pi: focus and aim the projector at the arm-rest height
python3 pi/calibrate.py --aim

# 3) Pi: calibrate. White card on the arm rest, IR filter REMOVED.
python3 pi/calibrate.py                      # writes pi/calibration.json
python3 pi/calibrate.py --verify             # writes pi/calib_debug/verify.png
#    put the IR filter back

# 4) Run. Watch the debug view in a browser at http://10.0.0.1:8080/
python3 pi/main.py --http 8080
```
Fine-tune the alignment by editing `"offset": [dx, dy]` (in projector pixels) in `pi/calibration.json`.

Autostart: copy `systemd/*.service` to `/etc/systemd/system/` on each board, then run
`sudo systemctl enable --now veinfinder-pi` or `veinfinder-bbb`.

## 6. Tuning the image pipeline (`pi/config.json → processing`)

Record real frames first: `python3 pi/main.py --record 10` saves every 10th raw frame to
`pi/captures/`. Then iterate offline:
```bash
python3 tools/test_pipeline.py --images pi/captures --set processing.hessian_sigmas=[2,4,7]
```
| Symptom | Change |
|---|---|
| Veins too thin or missed | Raise `hessian_sigmas` to match the vein width in pixels (σ ≈ width/3) |
| Speckle noise | Raise `min_component_px`, `denoise_sigma`; lower `threshold_high_pct` |
| Fragmented veins | Lower `threshold_low_pct` (hysteresis joins faint parts to strong ones) |
| False "veins" at the arm edge | Raise `roi_erode_px` |
| Projection flickers | Lower `temporal_alpha` (more smoothing, but slower to follow motion) |
| Too slow | `work_width/height` 480×360, fewer sigmas, or `method: "adaptive"` |
| Want VeinViewer look | BBB `display.invert: true` (lit arm, dark veins) |
| Lines instead of blobs | `render: "skeleton"` or `"outline"` |

Measured on synthetic data (on a 2-core cloud CPU; expect a Pi 4 to be about 1.5× slower): Hessian ≈ 30 ms per
640×480 frame, precision 1.00, recall 0.97. Adaptive ≈ 10 ms, but with more false positives.

## 7. Using a vein dataset (optional U-Net)

The classical Hessian pipeline is the default. It needs no training and is the method most
published NIR vein finders use. To add deep learning:

1. Collect data. Good candidate public datasets (check the licences; some require a request to the authors):
   * **Forearm NIR vein segmentation dataset**: 2,016 labelled images from 1,008 subjects
     (arXiv 2310.18234). This is the closest match to an arm vein finder.
   * **U-DAVIS** arm venous dataset with masks (Sensors 2022, PMC9553422)
   * Dorsal-hand vein databases (Wilches-Bernal et al., arXiv 2012.05383; Benha University
     dataset on IEEE DataPort). These are mostly images without masks, so label them with step 2.
2. **Your own captures matter most**, because other datasets come from other cameras (domain shift).
   Label them automatically and then hand-correct the masks:
   `python3 tools/make_pseudo_labels.py --images pi/captures --out data/mine`
3. Train on a PC or GPU (needs PyTorch):
   `python3 tools/train_unet.py --data datasets/forearm --data data/mine --epochs 80`
4. Copy `pi/models/vein_unet.onnx` to the Pi and set `"method": "model"`. Optionally install
   `onnxruntime` for speed. In `--preview`, press **m** to switch methods live and compare them.

## 8. Troubleshooting

| Problem | Check |
|---|---|
| `[link] cannot reach 10.0.0.2` | Is the server running? `ping 10.0.0.2`; is the firewall open on port 5005? |
| Projector shows the splash or a test pattern | DLP init: `dlp.i2c_bus`, `init_commands`, EVM power on J2 |
| Projected image is mirrored | BBB `display.flip_h` / `flip_v` (calibration handles it automatically too) |
| Calibration: "corner dot not seen" | IR filter still on? Lower the room light, raise `calibration.exposure_us`, check `pi/calib_debug/*.png` |
| Map is offset from the veins | Re-calibrate at the arm height. Is the arm at the same distance? Use `offset` |
| Stripes in the image | LED PWM frequency too low. Use DC, a constant-current driver or hw_pwm at ≥ 20 kHz |
| Whole arm comes out as "vein" | Exposure too high (clipping). Lower `exposure_us` / `analogue_gain` |
