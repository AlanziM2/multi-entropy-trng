"""
visual_capture.py - Visual entropy source (Chapter 4.3.1)

Captures grayscale frames from the Raspberry Pi Camera Module 3 NoIR,
subtracts consecutive frames, skips clipped pixels (exactly 0 or 255),
and saves the least-significant bit (LSB) of each pixel difference as
raw 1-bit samples for the NIST SP 800-90B tool.

Usage:    python3 visual_capture.py <test_name> [--countdown 5] [--samples N]
                                    [--low 0] [--high 255]
                                    [--roi x,y,w,h] [--method lsb|compare]
                                    [--exposure US] [--gain G]
Example:  python3 visual_capture.py lamp_roi_run1 --countdown 0 --roi 304,10,136,460 \
              --exposure 10000 --gain 1.0

--roi       keep only this rectangle of the 640x480 frame (e.g. the lamp's glass)
--method    lsb = last bit of each pixel difference (final design)
            compare = 1 if the pixel got brighter, 0 if darker, unchanged skipped
--exposure  fixed exposure in us; 10000 spans one full 100 Hz mains flicker
            cycle, so the lamp's flicker does not show up as frame differences
--gain      fixed analogue gain

Outputs (in data/):
  <test_name>.bin           raw samples, one byte per sample (0 or 1)
  <test_name>_frame.png     example grayscale frame (figure for Chapter 4)
  <test_name>_diff.png      example frame-difference image (figure)
  <test_name>_roi.png       full frame with the ROI drawn (only with --roi)
  <test_name>_settings.txt  locked camera settings and run summary
"""
import argparse
import hashlib
import os
import sys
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
parser.add_argument("--roi", default=None,
                    help="x,y,w,h rectangle of the 640x480 frame to keep")
parser.add_argument("--method", choices=["lsb", "compare"], default="lsb",
                    help="lsb = last bit of each difference; compare = brighter/darker")
parser.add_argument("--exposure", type=int, default=None,
                    help="fixed exposure in microseconds (10000 = one 100 Hz mains "
                         "flicker period); default: lock whatever auto-exposure chose")
parser.add_argument("--gain", type=float, default=None,
                    help="fixed analogue gain; default: lock whatever auto-exposure chose")
parser.add_argument("--color", action="store_true",
                    help="use the B, G and R channels separately instead of grayscale; "
                         "a channel is skipped only where that channel itself clips")
parser.add_argument("--no-wb", action="store_true",
                    help="lock the red and blue colour gains at 1.0 (no white balance) "
                         "instead of the values auto white balance chose")
args = parser.parse_args()

LOW, HIGH = args.low, args.high   # clipped pixel thresholds (inclusive)
STEP = 2             # subsample every 2nd row/column to reduce spatial correlation
MAX_FRAMES = 600     # safety stop (~20 s) if almost no pixels are usable
FRAME_W, FRAME_H = 640, 480
OUT = f"data/{args.name}"
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)

if args.roi:
    try:
        RX, RY, RW, RH = (int(v) for v in args.roi.split(","))
    except ValueError:
        parser.error("--roi must be four whole numbers: x,y,w,h")
    if RX < 0 or RY < 0 or RW < 2 * STEP or RH < 2 * STEP or RX + RW > FRAME_W or RY + RH > FRAME_H:
        parser.error(f"--roi must lie inside the {FRAME_W}x{FRAME_H} frame")
else:
    RX, RY, RW, RH = 0, 0, FRAME_W, FRAME_H

# --- 1. Start the camera, noise reduction off ---------------------------
cam = Picamera2()
cam.configure(cam.create_video_configuration(
    main={"size": (FRAME_W, FRAME_H), "format": "RGB888"}))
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
if args.exposure is not None:       # fixed exposure: cancels mains flicker at 10000 us
    lock["ExposureTime"] = args.exposure
if args.gain is not None:
    lock["AnalogueGain"] = args.gain
if args.no_wb:                      # no white balance: raw sensor colour balance
    lock["ColourGains"] = (1.0, 1.0)
if "LensPosition" in meta:          # Camera Module 3 has autofocus
    lock["AfMode"] = controls.AfModeEnum.Manual
    lock["LensPosition"] = meta["LensPosition"]
cam.set_controls(lock)
time.sleep(1.0)                     # give fixed exposure/gain time to apply
applied = cam.capture_metadata()    # what the sensor actually used

def grab_full_gray():
    """Capture one full frame: grayscale, or B, G, R channels with --color.

    Note: Picamera2's 'RGB888' format stores bytes in B, G, R memory order,
    matching OpenCV's COLOR_BGR2GRAY convention.
    """
    frame = cam.capture_array("main")
    if args.color:
        return np.ascontiguousarray(frame).copy()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

def grab_gray():
    """Capture one frame, keep the ROI, and subsample every 2nd pixel."""
    gray = grab_full_gray()[RY:RY + RH, RX:RX + RW]
    return gray[::STEP, ::STEP].astype(np.int16)

# --- 4-5. Difference consecutive frames, keep one bit of LIVE pixels ----
# With --color every array has a channel axis, so each pixel gives up to three
# samples (B, G, R, in that order) and clipping is checked per channel.
if args.roi:                                       # record where the ROI sits
    full = grab_full_gray()
    if not args.color:
        full = cv2.cvtColor(full, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(full, (RX, RY), (RX + RW - 1, RY + RH - 1), (0, 0, 255), 2)
    cv2.imwrite(f"{OUT}_roi.png", full)

prev = grab_gray()
cv2.imwrite(f"{OUT}_frame.png", prev.astype(np.uint8))

chunks, collected, frames = [], 0, 0
usable, total, equal = 0, 0, 0
abs_sum, big_changes = 0, 0                        # scene-activity statistics
t0 = time.time()
while collected < args.samples and frames < MAX_FRAMES:
    cur = grab_gray()
    diff = cur - prev                              # change of every pixel
    alive = (prev > LOW) & (prev < HIGH) & (cur > LOW) & (cur < HIGH)
    if frames == 0:
        cv2.imwrite(f"{OUT}_diff.png",
                    np.clip(np.abs(diff) * 10, 0, 255).astype(np.uint8))
    live = diff[alive]                             # skip dead pixels
    if args.method == "lsb":
        bits = (live & 1).astype(np.uint8)
    else:
        equal += int((live == 0).sum())
        bits = (live[live != 0] > 0).astype(np.uint8)   # brighter = 1
    chunks.append(bits)
    collected += bits.size
    usable += alive.sum()
    total += alive.size
    abs_sum += int(np.abs(live).sum())
    big_changes += int((np.abs(live) > 2).sum())
    frames += 1
    prev = cur
elapsed = time.time() - t0
cam.stop()
print("DONE - you can move now")

# --- 6. Save samples, settings and a summary -----------------------------
data = np.concatenate(chunks)[:args.samples]
data.tofile(f"{OUT}.bin")
with open(__file__, "rb") as sf:
    script_hash = hashlib.sha256(sf.read()).hexdigest()[:16]
with open(f"{OUT}.bin", "rb") as bf:
    bin_hash = hashlib.sha256(bf.read()).hexdigest()
with open(f"{OUT}_settings.txt", "w") as f:
    f.write(f"test: {args.name}\ncommand: {' '.join(sys.argv)}\n"
            f"time: {time.strftime('%Y-%m-%d %H:%M:%S')}\nscript sha256: {script_hash}\n"
            f"locked settings: {lock}\n"
            f"applied by sensor: ExposureTime={applied.get('ExposureTime')} "
            f"AnalogueGain={applied.get('AnalogueGain'):.3f} "
            f"ColourGains={applied.get('ColourGains')}\n"
            f"method: {args.method}\ncolor channels: {args.color}\nroi: {RX},{RY},{RW},{RH}\n"
            f"LOW={LOW} HIGH={HIGH} STEP={STEP}\nframes: {frames}\n"
            f"capture seconds: {elapsed:.2f}\nusable pixels: {usable/total:.2%}\n"
            f"mean |diff| (usable pixels): {abs_sum/max(usable, 1):.3f}\n"
            f"share |diff| > 2 (usable pixels): {big_changes/max(usable, 1):.2%}\n"
            f"equal pixels skipped (compare only): {equal/max(usable, 1):.2%}\n"
            f"samples saved: {data.size}\n.bin sha256: {bin_hash}\n")

print(f"Saved {data.size:,} samples to {OUT}.bin")
print(f"Frames used: {frames}  in {elapsed:.1f} s  (method={args.method}, roi={RX},{RY},{RW},{RH})")
print(f"Usable (not black/saturated) pixels: {usable/total:.2%}")
print(f"Share of usable pixels changing by more than 2: {big_changes/max(usable, 1):.2%}")
print(f"Fraction of 1s: {data.mean():.4f}  (ideal 0.5000)")
if data.size < args.samples:
    print("WARNING: fewer samples than requested - NIST needs 1,000,000")
