"""
acoustic_capture.py - Acoustic entropy source (Chapter 4.3.2)

Records ambient sound from the USB microphone (mono, 16-bit, 48 kHz),
skips clipped samples, and extracts one bit per sample:
  lsb      last bit of each sample (final design)
  compare  1 if the sample is higher than the previous one, 0 if lower,
           equal neighbours skipped (the original Chapter 3 method)

Usage:    python3 acoustic_capture.py <test_name> [--method lsb|compare]
                                       [--samples N] [--rate 48000] [--device "USB PnP"]
Example:  python3 acoustic_capture.py test6_mic_room_lsb

Outputs (in data/):
  <test_name>.bin           raw samples, one byte per sample (0 or 1)
  <test_name>_sample.wav    first 2 s of raw audio (waveform figure)
  <test_name>_settings.txt  recording checks and run summary
"""
import argparse
import os
import time
import wave
import numpy as np
import sounddevice as sd

# --- Settings you can change from the command line ---------------------
parser = argparse.ArgumentParser()
parser.add_argument("name", help="test name, used for all output file names")
parser.add_argument("--method", choices=["lsb", "compare"], default="lsb",
                    help="lsb = last bit of each sample; "
                         "compare = higher/lower than previous sample (Chapter 3)")
parser.add_argument("--samples", type=int, default=1_000_000)
parser.add_argument("--rate", type=int, default=48000, help="samples per second")
parser.add_argument("--device", default="USB PnP", help="part of the mic's name")
args = parser.parse_args()

OUT = f"data/{args.name}"
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
CLIP_LO, CLIP_HI = -32768, 32767   # 16-bit limits: values here are clipped
BLOCK = args.rate                  # read one second of audio at a time
MAX_EMPTY_BLOCKS = 10              # give up after 10 s in a row with no usable samples

chunks, collected = [], 0
empty_blocks = 0
raw_audio = []                     # first 2 seconds kept as a WAV for the report
stats = {"total": 0, "clipped": 0, "equal": 0, "overflows": 0}
prev = None                        # last sample of the previous block (compare method)

print(f"Recording from '{args.device}' at {args.rate} Hz, method = {args.method}")
t0 = time.time()

# --- 1. Read audio continuously from the microphone ---------------------
with sd.InputStream(device=args.device, samplerate=args.rate,
                    channels=1, dtype="int16") as stream:
    while collected < args.samples:
        block, overflowed = stream.read(BLOCK)
        if overflowed:
            stats["overflows"] += 1          # audio was lost; noted in the summary
        x = block[:, 0].astype(np.int32)     # one channel, as whole numbers
        if len(raw_audio) < 2:
            raw_audio.append(block[:, 0].copy())

        # --- 2. Skip clipped samples (too loud, cut off at the limits) ---
        ok = (x > CLIP_LO) & (x < CLIP_HI)
        stats["total"] += x.size
        stats["clipped"] += int((~ok).sum())

        # --- 3. Extract bits ------------------------------------------------
        if args.method == "lsb":
            bits = (x[ok] & 1).astype(np.uint8)          # odd = 1, even = 0
        else:
            if prev is not None:                         # join to previous block
                x = np.concatenate(([prev[0]], x))
                ok = np.concatenate(([prev[1]], ok))
            d = x[1:] - x[:-1]                           # change from previous sample
            both_ok = ok[1:] & ok[:-1]
            stats["equal"] += int((both_ok & (d == 0)).sum())
            bits = (d[both_ok & (d != 0)] > 0).astype(np.uint8)   # higher = 1
            prev = (x[-1], ok[-1])

        chunks.append(bits)
        collected += bits.size
        print(f"  {min(collected, args.samples):,} / {args.samples:,} samples", end="\r")

        # --- Stop if the microphone keeps producing nothing usable -------
        empty_blocks = empty_blocks + 1 if bits.size == 0 else 0
        if empty_blocks >= MAX_EMPTY_BLOCKS:
            print(f"\nERROR: no usable samples in the last {MAX_EMPTY_BLOCKS} s of audio "
                  "(every sample clipped, or in compare mode every sample equal). "
                  "Check the microphone. Nothing was saved.")
            raise SystemExit(1)

elapsed = time.time() - t0
print()

# --- 4. Save samples, a short WAV clip, settings and a summary ----------
data = np.concatenate(chunks)[:args.samples]
data.tofile(f"{OUT}.bin")

clip = np.concatenate(raw_audio)
with wave.open(f"{OUT}_sample.wav", "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)                 # 2 bytes = 16-bit
    w.setframerate(args.rate)
    w.writeframes(clip.astype("<i2").tobytes())

summary = (
    f"test: {args.name}\nmethod: {args.method}\nrate: {args.rate} Hz\n"
    f"recording seconds: {elapsed:.1f}\n"
    f"amplitude range (first 2 s): {clip.min()} to {clip.max()}\n"
    f"distinct values (first 2 s): {len(np.unique(clip))}\n"
    f"clipped samples: {stats['clipped'] / stats['total']:.3%}\n"
    f"equal neighbours skipped: {stats['equal'] / stats['total']:.2%}\n"
    f"overflows: {stats['overflows']}\n"
)
with open(f"{OUT}_settings.txt", "w") as f:
    f.write(summary)

print(summary, end="")
print(f"Saved {data.size:,} samples to {OUT}.bin")
print(f"Fraction of 1s: {data.mean():.4f}  (ideal 0.5000)")
