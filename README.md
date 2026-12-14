<h1 align="center">Low-Cost Near-Infrared Vein Finder</h1>

<p align="center">
  <b>Finding veins is harder in patients with darker skin or more body fat, and that means more failed needle attempts.</b><br>
  A low-cost device that sees veins with near-infrared light and projects a map of them back onto the skin.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Raspberry%20Pi-4%2F5-C51A4A?logo=raspberrypi&logoColor=white" alt="Raspberry Pi">
  <img src="https://img.shields.io/badge/BeagleBone-Black-orange" alt="BeagleBone Black">
  <img src="https://img.shields.io/badge/OpenCV-vision-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/status-research%20prototype-yellow" alt="Research prototype">
  <a href="https://www.linkedin.com/in/aaron-nartey-narwortey/"><img src="https://img.shields.io/badge/LinkedIn-Aaron%20Nartey-0A66C2?logo=linkedin&logoColor=white" alt="LinkedIn"></a>
</p>

<p align="center">
  <img src="docs/images/hero.png" alt="Synthetic near-infrared arm image and the vein map detected by the pipeline" width="100%">
  <br><sub><i>The real pipeline running on a <b>synthetic</b> test image (left), with the vein map it would project shown in green (right).</i></sub>
</p>

> ⚠️ **Research prototype, not a medical device.** It has not been clinically validated and must not be used to guide needle procedures on people.

---

## The short version

**The problem.** Nurses usually find a vein by looking and feeling. For patients with **darker skin** or **more fat under the skin**, veins are much harder to see, which leads to repeated needle attempts, pain and delays. Commercial vein-viewing devices exist, but they are expensive and rarely available in the clinics that need them most.

**The idea.** Skin is fairly transparent to **near-infrared (NIR) light** at about 850 nm, which is just beyond what our eyes can see. The blood in veins absorbs that light more strongly than the surrounding tissue, and skin pigment (melanin) absorbs much less of it than visible light. So an NIR camera can see veins that the eye cannot. The device:

1. lights the arm with **48 near-infrared LEDs**,
2. photographs it with an **infrared-sensitive camera**, in which veins appear as faint dark lines,
3. finds the veins with **image processing** on a Raspberry Pi,
4. sends the vein map over a network to a **BeagleBone**, which drives a **pico projector** that shines the map back onto the skin in green, exactly over the veins.

**Where it stands.**

| Stage | Result |
|---|---|
| Final-year project, KNUST (2025) | ✅ Captured and displayed processed NIR vein images<br>✅ Fixed power-regulation and camera-compatibility problems<br>❌ Projection onto the skin not achieved<br>⚠️ Vein visibility **varied a lot between people**, showing the limits of fixed illumination |
| Current phase, supported by the **Mastercard Foundation Africa Health Collaborative** | 🔧 Adjustable illumination, camera-to-projector calibration, image streaming and projection, all implemented in this repository<br>✅ The full software system passes an end-to-end test on simulated hardware ([results](#results-so-far))<br>⏳ Not yet tested on real arms |

---

## Contents

1. [How it works](#how-it-works)
2. [The vein-detection pipeline](#the-vein-detection-pipeline)
3. [Lining the projection up with the veins](#lining-the-projection-up-with-the-veins)
4. [Results so far](#results-so-far)
5. [Try it without any hardware](#try-it-without-any-hardware)
6. [What's next](#whats-next)
7. [Team and credits](#team-and-credits)

---

## How it works

```mermaid
flowchart LR
    L["48 × 850 nm<br/>NIR LEDs"] -->|light| A(("Arm"))
    A -->|"reflected NIR<br/>(veins darker)"| C["NoIR camera<br/>+ IR filter"]
    C --> P["Raspberry Pi<br/>finds veins,<br/>warps map to projector view"]
    P -->|"Ethernet<br/>compressed vein map"| B["BeagleBone Black<br/>colours + displays"]
    B --> D["TI DLP2000<br/>pico projector"]
    D -->|"green vein map"| A
    P -.->|"brightness control"| L
```

The work is split between two small computers. The **Raspberry Pi** does all the heavy image processing. The **BeagleBone Black** only receives the finished map and drives the projector. If frames stop arriving, it **blanks the projector within 0.5 s**, so an out-of-date map is never left on the skin.

| Part | Role | Key design choice |
|---|---|---|
| 48 × 850 nm LEDs | Illuminate the arm | 850 nm: strong absorption in blood, and cameras are far more sensitive there than at 940 nm. Driven through a MOSFET from a separate supply, never from the Pi's pins |
| Raspberry Pi NoIR camera | See in near-infrared | An IR long-pass filter blocks room light *and* the projector's own green light, which would otherwise create a feedback loop |
| Raspberry Pi 4/5 | Image processing, calibration | Fixed exposure, because auto-exposure would make the projected map flicker |
| BeagleBone Black | Projector driver | Needs only `numpy`, no OpenCV |
| TI DLPDLCR2000EVM | Projects the vein map | About 20 lumens, so it needs a dim room and a fixed arm rest |

The full wiring, optics and setup guide is in **[docs/SETUP.md](docs/SETUP.md)**.

---

## The vein-detection pipeline

<p align="center"><img src="docs/images/pipeline.png" alt="Four stages of the pipeline: raw NIR image, lighting-corrected image, vessel detector response, final vein map" width="100%"></p>

In a near-infrared image, veins are only **about 10–20 % darker** than the skin around them, and the LEDs never light the arm evenly. The pipeline (`pi/enhance.py`) turns that faint signal into a clean map:

1. **Find the arm** and ignore the background and edges.
2. **Correct the lighting.** It divides out the uneven LED brightness (flat-field correction), then boosts local contrast (CLAHE).
3. **Detect tube-shaped dark structures** at several widths using a Hessian "vesselness" filter, the same mathematical idea used to find blood vessels in medical scans ([Frangi et al., 1998](#references)).
4. **Keep what is clearly a vein.** Hysteresis thresholding keeps faint vein segments only if they connect to strong ones. Small or blob-shaped specks are removed, and smoothing over time stops the map flickering.

An optional **U-Net neural network** (`tools/train_unet.py`) can replace step 3 once enough real NIR images have been collected.

---

## Lining the projection up with the veins

The camera and projector look at the arm from slightly different positions, so the map has to be warped before it is projected. During **calibration** (`pi/calibrate.py`), the projector shows a grid of dots on a white card. The camera finds them, and the Pi computes the **homography**, the mathematical mapping between camera pixels and projector pixels. Every frame is then warped with it, so a vein seen at one point by the camera is lit at exactly that point by the projector.

---

## Results so far

All the numbers below come from **simulation, not real patients**. They show that the software works as designed. Real-arm testing is the next step.

**End-to-end test** (`tools/selftest.py`). It runs the real Pi code and the real BeagleBone code on one computer. A simulated camera views the projection through a deliberately skewed and mirrored geometry.

| Check | Result |
|---|---|
| Calibration: dots detected | 35 / 35 |
| Calibration accuracy | mean error 0.06 px, max 0.16 px (projector pixels) |
| Projected pixels landing on the true veins | **99.9 %** |
| Frames streamed and displayed | 30 / 30 |
| Projector blanks when frames stop | ✅ |

**Vein detection on synthetic NIR images** (`tools/test_pipeline.py --synthetic 8`, 640 × 480):

| Metric | Result |
|---|---|
| Precision (detected pixels that are really vein) | 1.00 |
| Recall (vein pixels that were found) | 0.96 |
| F1 score | 0.98 |
| Processing time | about 31 ms per frame on a 2-core cloud computer (a Pi 4 will be slower) |

Synthetic images are much cleaner than real skin, so **expect lower numbers on real arms**. The final-year prototype already showed that real vein visibility varies widely between people. That is why adjustable illumination is a focus of the current phase.

---

## Try it without any hardware

Requires Python 3.9+ with `numpy` and `opencv-python`.

```bash
git clone https://github.com/apexx9/vein-finder-device.git
cd vein-finder-device
pip install numpy opencv-python

python3 tools/selftest.py                    # whole system on one PC  -> SELFTEST PASSED
python3 tools/test_pipeline.py --synthetic 8 # vein detection, with accuracy scores
python3 tools/make_figures.py                # re-create the images in this README
```

To build the real device, follow **[docs/SETUP.md](docs/SETUP.md)**: LED driver wiring, optics, Raspberry Pi and BeagleBone setup, calibration and tuning.

<details>
<summary><b>Repository layout</b></summary>

```
vein-finder-device/
├── pi/              Raspberry Pi: camera, LEDs, vein pipeline, calibration, network client
├── beaglebone/      BeagleBone: network server, projector driver, watchdog
├── common/          shared message protocol and calibration patterns
├── tools/           self-test, pipeline tuning, auto-labelling, U-Net training, figures
├── systemd/         auto-start services for both boards
└── docs/
    ├── SETUP.md     full build and setup guide
    └── images/      figures used in this README
```
</details>

---

## What's next

- **Real-arm testing.** Collect NIR images from volunteers across a range of skin tones and body types, with ethical approval, and measure detection accuracy against expert-marked veins.
- **Adaptive illumination.** Close the loop between the camera and the LEDs, so the brightness adjusts automatically to each person's skin and tissue instead of staying fixed. This is the problem the final-year prototype exposed.
- **Projection on skin.** Complete and evaluate the projected overlay on real arms, including how alignment changes with arm height.
- **Learning from our own data.** Train the U-Net on images captured by this device, and compare it with the classical pipeline.

---

## Team and credits

This device began as a **final-year project** in the Department of Mechanical Engineering at **Kwame Nkrumah University of Science and Technology (KNUST)**, Ghana: *Designing, Fabricating and Testing of a Vein-Finding Device Addressing Dark-Skinned Individuals and Endomorphs*. Development continues with support from the **Mastercard Foundation Africa Health Collaborative**.

In the final-year project, **I led the hardware**: component selection, power design, the onboard computer and the near-infrared illumination control code. A teammate led the image-processing work. Thanks to the whole project team and our supervisors.

**Author:** Aaron Narwortey Nartey, mechatronics engineer, BSc Mechanical Engineering (KNUST)<br>
[LinkedIn](https://www.linkedin.com/in/aaron-nartey-narwortey/) · [GitHub](https://github.com/apexx9)

### References
- Frangi, A. F., Niessen, W. J., Vincken, K. L., Viergever, M. A. "Multiscale vessel enhancement filtering." *MICCAI 1998*, LNCS 1496, pp. 130–137.
- Texas Instruments, *DLPDLCR2000EVM User's Guide* (DLPU049) and *DLPC2607 Programmer's Guide* (DLPU013).
