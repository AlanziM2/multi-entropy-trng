"""
visual_capture.py - Visual entropy source (Chapter 4.3.1)

Captures grayscale frames from the Raspberry Pi Camera Module 3 NoIR,
subtracts consecutive frames, skips clipped pixels (exactly 0 or 255),
and saves the least-significant bit (LSB) of each pixel difference as
raw 1-bit samples for the NIST SP 800-90B tool.

Usage:    python3 visual_capture.py <test_name> [--countdown 5] [--samples N]
                                    [--low 0] [--high 255]
Example:  python3 visual_capture.py test5_dark_v2_strict --countdown 3

Outputs (in data/):
  <test_name>.bin           raw samples, one byte per sample (0 or 1)
  <test_name>_frame.png     example grayscale frame (figure for Chapter 4)
  <test_name>_diff.png      example frame-difference image (figure)
  <test_name>_settings.txt  locked camera settings and run summary
"""
import argparse
import os
import time
import numpy as np
import cv2
from picamera2 import Picamera2
from libcamera import controls

# --- Settings you can change from the command line ---------------------
parser = argparse.ArgumentParser()
parser.add_argument("name", help="test name, used for all output file names")
parser.add_argument("--countdown", type=int, default=5,
                    help="seconds to get into position before capture")
parser.add_argument("--samples", type=int, default=1_000_000)
parser.add_argument("--low", type=int, default=0,
                    help="pixels at or below this count as black/dead")
parser.add_argument("--high", type=int, default=255,
                    help="pixels at or above this count as saturated")
args = parser.parse_args()

LOW, HIGH = args.low, args.high   # clipped pixel thresholds (inclusive)
STEP = 2             # subsample every 2nd row/column to reduce spatial correlation
MAX_FRAMES = 600     # safety stop (~20 s) if almost no pixels are usable
OUT = f"data/{args.name}"
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)

# --- 1. Start the camera, noise reduction off ---------------------------
cam = Picamera2()
cam.configure(cam.create_video_configuration(
    main={"size": (640, 480), "format": "RGB888"}))
cam.start()
cam.set_controls({
    "NoiseReductionMode": controls.draft.NoiseReductionModeEnum.Off,
    "ExposureValue": -1.0,          # one step darker, protects bright areas
})

# --- 2. Countdown so you can get into position --------------------------
for s in range(args.countdown, 0, -1):
    print(f"Get into position... {s}")
    time.sleep(1)
print(">>> HOLD STILL <<<")

# --- 3. Focus and set exposure WITH the source in view, then lock -------
try:
    cam.set_controls({"AfMode": controls.AfModeEnum.Auto})
    cam.autofocus_cycle()           # focus on what the camera sees now
except Exception as e:
    print("Autofocus skipped:", e)
time.sleep(1.5)                     # let exposure settle on the source

meta = cam.capture_metadata()
lock = {
    "AeEnable": False,              # auto-exposure off
    "AwbEnable": False,             # auto white balance off
    "ExposureTime": meta["ExposureTime"],
    "AnalogueGain": meta["AnalogueGain"],
    "ColourGains": meta["ColourGains"],
}
if "LensPosition" in meta:          # Camera Module 3 has autofocus
    lock["AfMode"] = controls.AfModeEnum.Manual
    lock["LensPosition"] = meta["LensPosition"]
cam.set_controls(lock)
time.sleep(0.5)

def grab_gray():
    """Capture one frame, convert to grayscale, and subsample every 2nd pixel.

    Note: Picamera2's 'RGB888' format stores bytes in B, G, R memory order,
    matching OpenCV's COLOR_BGR2GRAY convention.
    """
    frame = cam.capture_array("main")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return gray[::STEP, ::STEP].astype(np.int16)

# --- 4-5. Difference consecutive frames, keep last bit of LIVE pixels ---
prev = grab_gray()
cv2.imwrite(f"{OUT}_frame.png", prev.astype(np.uint8))

chunks, collected, frames = [], 0, 0
usable, total = 0, 0
t0 = time.time()
while collected < args.samples and frames < MAX_FRAMES:
    cur = grab_gray()
    diff = cur - prev                              # change of every pixel
    alive = (prev > LOW) & (prev < HIGH) & (cur > LOW) & (cur < HIGH)
    if frames == 0:
        cv2.imwrite(f"{OUT}_diff.png",
                    np.clip(np.abs(diff) * 10, 0, 255).astype(np.uint8))
    bits = (diff[alive] & 1).astype(np.uint8)      # skip dead pixels
    chunks.append(bits)
    collected += bits.size
    usable += alive.sum()
    total += alive.size
    frames += 1
    prev = cur
elapsed = time.time() - t0
cam.stop()
print("DONE - you can move now")

# --- 6. Save samples, settings and a summary -----------------------------
data = np.concatenate(chunks)[:args.samples]
data.tofile(f"{OUT}.bin")
with open(f"{OUT}_settings.txt", "w") as f:
    f.write(f"test: {args.name}\nlocked settings: {lock}\n"
            f"LOW={LOW} HIGH={HIGH} STEP={STEP}\nframes: {frames}\n"
            f"capture seconds: {elapsed:.2f}\nusable pixels: {usable/total:.2%}\n")

print(f"Saved {data.size:,} samples to {OUT}.bin")
print(f"Frames used: {frames}  in {elapsed:.1f} s")
print(f"Usable (not black/saturated) pixels: {usable/total:.2%}")
print(f"Fraction of 1s: {data.mean():.4f}  (ideal 0.5000)")
if data.size < args.samples:
    print("WARNING: fewer samples than requested - NIST needs 1,000,000")
