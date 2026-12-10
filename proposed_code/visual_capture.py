"""
visual_capture.py - Visual entropy source (Chapter 4.3.1)

Captures grayscale frames from the Raspberry Pi Camera Module 3 NoIR,
subtracts the two frames of each frame pair, skips clipped pixels
(exactly 0 or 255), and saves the least-significant bit (LSB) of each
pixel difference as raw 1-bit samples for the NIST SP 800-90B tool.

Every frame is used in ONE difference only (frames 1-2, then 3-4, ...),
so no two differences share a frame.

Usage:    python3 visual_capture.py <test_name> [--countdown 5] [--samples N]
                                    [--low 0] [--high 255] [--extra-bits N]
                                    [--overwrite]
Example:  python3 visual_capture.py test5_dark_v2_strict --countdown 3

Outputs (in data/):
  <test_name>.bin           raw samples, one byte per sample (0 or 1)
  <test_name>_low<N>.bin    only with --extra-bits N: the low N bits of each
                            pixel difference, one byte per sample
  <test_name>_frame.png     example grayscale frame (figure for Chapter 4)
  <test_name>_diff.png      example frame-difference image (figure)
  <test_name>_settings.txt  locked camera settings and run summary

If fewer samples than requested are collected, NO .bin file is saved and the
script exits with an error.
"""
import argparse
import hashlib
import os
import sys
import time
from datetime import datetime, timezone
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
parser.add_argument("--extra-bits", type=int, default=0,
                    help="also save the low N bits (1-8) of each pixel difference")
parser.add_argument("--overwrite", action="store_true",
                    help="allow replacing an earlier run with the same name")
args = parser.parse_args()

# --- Check the settings before touching the camera ----------------------
if args.samples < 1:
    parser.error("--samples must be at least 1")
if args.countdown < 0:
    parser.error("--countdown cannot be negative")
if not 0 <= args.low < args.high <= 255:
    parser.error("need 0 <= --low < --high <= 255")
if not 0 <= args.extra_bits <= 8:
    parser.error("--extra-bits must be between 0 and 8")

LOW, HIGH = args.low, args.high   # clipped pixel thresholds (inclusive)
STEP = 2             # subsample every 2nd row/column to reduce spatial correlation
MAX_PAIRS = 600      # safety stop (~40 s) if almost no pixels are usable
MASK = (1 << args.extra_bits) - 1
OUT = f"data/{args.name}"
EXTRA = f"{OUT}_low{args.extra_bits}.bin"

os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)

# --- Never mix a new run with an old one --------------------------------
for path in [f"{OUT}.bin"] + ([EXTRA] if MASK else []):
    if os.path.exists(path):
        if not args.overwrite:
            raise SystemExit(f"ERROR: {path} already exists. "
                             "Choose a new test name (or add --overwrite).")
        os.remove(path)               # a failed run must not leave an older file behind


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# --- 1. Start the camera, noise reduction off ---------------------------
cam = Picamera2()
cam.configure(cam.create_video_configuration(
    main={"size": (640, 480), "format": "RGB888"}))
cam.start()
try:
    cam.set_controls({
        "NoiseReductionMode": controls.draft.NoiseReductionModeEnum.Off,
        "ExposureValue": -1.0,          # one step darker, protects bright areas
    })

    # --- 2. Countdown so you can get into position ----------------------
    for s in range(args.countdown, 0, -1):
        print(f"Get into position... {s}")
        time.sleep(1)
    print(">>> HOLD STILL <<<")

    # --- 3. Focus and set exposure WITH the source in view, then lock ---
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

    # --- 4-5. Difference each frame pair, keep last bit of LIVE pixels --
    cv2.imwrite(f"{OUT}_frame.png", grab_gray().astype(np.uint8))

    chunks, extra_chunks, collected, pairs = [], [], 0, 0
    usable, total = 0, 0
    t0 = time.time()
    while collected < args.samples and pairs < MAX_PAIRS:
        prev = grab_gray()                             # a fresh pair every time:
        cur = grab_gray()                              # no frame is used twice
        diff = cur - prev                              # change of every pixel
        alive = (prev > LOW) & (prev < HIGH) & (cur > LOW) & (cur < HIGH)
        if pairs == 0:
            cv2.imwrite(f"{OUT}_diff.png",
                        np.clip(np.abs(diff) * 10, 0, 255).astype(np.uint8))
        vals = diff[alive]                             # skip dead pixels
        need = args.samples - collected
        if vals.size > need:
            # Fewer samples needed than this pair offers: take them evenly
            # spaced over the whole frame instead of only its top rows.
            vals = vals[np.linspace(0, vals.size - 1, need).astype(np.int64)]
        chunks.append((vals & 1).astype(np.uint8))
        if MASK:
            extra_chunks.append((vals & MASK).astype(np.uint8))
        collected += vals.size
        usable += int(alive.sum())
        total += alive.size
        pairs += 1
    elapsed = time.time() - t0
finally:
    cam.stop()
print("DONE - you can move now")

# --- 6. Save samples (complete runs only), settings and a summary --------
complete = collected >= args.samples
bin_hash = "not saved"
if complete:
    data = np.concatenate(chunks)
    data.tofile(f"{OUT}.bin")
    bin_hash = sha256_file(f"{OUT}.bin")
    if MASK:
        np.concatenate(extra_chunks).tofile(EXTRA)

with open(f"{OUT}_settings.txt", "w") as f:
    f.write(f"test: {args.name}\n"
            f"status: {'COMPLETE' if complete else 'FAILED (too few samples)'}\n"
            f"time (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n"
            f"command: {' '.join(sys.argv)}\n"
            f"script sha256: {sha256_file(__file__)[:16]}\n"
            f"samples requested: {args.samples}\nsamples collected: {collected}\n"
            f".bin sha256: {bin_hash}\n"
            f"locked settings: {lock}\n"
            f"LOW={LOW} HIGH={HIGH} STEP={STEP}\nframe pairs: {pairs}\n"
            f"capture seconds: {elapsed:.2f}\nusable pixels: {usable/total:.2%}\n")

print(f"Frame pairs used: {pairs}  in {elapsed:.1f} s")
print(f"Usable (not black/saturated) pixels: {usable/total:.2%}")
if not complete:
    raise SystemExit(f"ERROR: only {collected:,} of {args.samples:,} samples collected. "
                     "No .bin file was saved.")
print(f"Saved {data.size:,} samples to {OUT}.bin")
if MASK:
    print(f"Saved the low {args.extra_bits} bits of each difference to {EXTRA}")
print(f"Fraction of 1s: {data.mean():.4f}  (ideal 0.5000)")
