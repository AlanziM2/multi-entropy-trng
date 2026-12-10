"""
jitter_capture.py - CPU timing-jitter entropy source (Chapter 4.3.3)

Times the same small task (an empty loop of --work steps) many times,
converts each duration from nanoseconds to whole ticks of the Pi's
54 MHz hardware timer, and extracts one bit per timing:
  lsb      last bit of the tick count (final design)
  compare  1 if longer than the previous timing, 0 if shorter (Chapter 3)

IMPORTANT: for data collection, fix the CPU speed first, then restore it:
  echo performance | sudo tee /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
  ... run this script ...
  echo ondemand | sudo tee /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
The script records the governor it finds and warns if it is not "performance".

Usage:    python3 jitter_capture.py <test_name> [--method lsb|compare]
                                    [--work 1000] [--samples N] [--nogc]
                                    [--warmup N] [--clock perf|raw]
                                    [--extra-bits N] [--overwrite]
Example:  python3 jitter_capture.py test12_jitter_w1000

Outputs (in data/):
  <test_name>.bin           raw samples, one byte per sample (0 or 1)
  <test_name>_low<N>.bin    only with --extra-bits N: the low N bits of each
                            tick count, one byte per sample
  <test_name>_ticks.csv     first 100,000 durations in ticks (histogram figure)
  <test_name>_settings.txt  settings, per-batch statistics and run summary
"""
import argparse
import gc
import hashlib
import os
import sys
import time
from datetime import datetime, timezone
import numpy as np

# --- Settings you can change from the command line ---------------------
parser = argparse.ArgumentParser()
parser.add_argument("name", help="test name, used for all output file names")
parser.add_argument("--method", choices=["lsb", "compare"], default="lsb",
                    help="lsb = last bit of each timing (in ticks); "
                         "compare = longer/shorter than previous timing (Chapter 3)")
parser.add_argument("--samples", type=int, default=1_000_000)
parser.add_argument("--work", type=int, default=1000,
                    help="size of the task timed each round (loop steps)")
parser.add_argument("--tick-mhz", type=float, default=54.0,
                    help="hardware timer frequency in MHz (from dmesg)")
parser.add_argument("--nogc", action="store_true",
                    help="turn off Python's garbage collector while measuring")
parser.add_argument("--warmup", type=int, default=0,
                    help="timings to measure and throw away before the run starts")
parser.add_argument("--clock", choices=["perf", "raw"], default="perf",
                    help="perf = time.perf_counter_ns; raw = CLOCK_MONOTONIC_RAW, "
                         "which the system never speeds up or slows down")
parser.add_argument("--extra-bits", type=int, default=0,
                    help="also save the low N bits (1-8) of each tick count")
parser.add_argument("--overwrite", action="store_true",
                    help="allow replacing an earlier run with the same name")
args = parser.parse_args()

# --- Check the settings before measuring --------------------------------
if args.samples < 1:
    parser.error("--samples must be at least 1")
if args.work < 1:
    parser.error("--work must be at least 1")
if not 0 < args.tick_mhz < float("inf"):
    parser.error("--tick-mhz must be a positive number")
if args.warmup < 0:
    parser.error("--warmup cannot be negative")
if not 0 <= args.extra_bits <= 8:
    parser.error("--extra-bits must be between 0 and 8")
if args.extra_bits and args.method != "lsb":
    parser.error("--extra-bits is only supported with --method lsb")
if args.clock == "raw" and not hasattr(time, "CLOCK_MONOTONIC_RAW"):
    parser.error("--clock raw is not available on this system")

OUT = f"data/{args.name}"
EXTRA = f"{OUT}_low{args.extra_bits}.bin"
MASK = (1 << args.extra_bits) - 1
BATCH = 200_000
MAX_EMPTY_BATCHES = 3                     # give up after 3 batches in a row with no usable samples
TICK_NS = 1000.0 / args.tick_mhz          # 54 MHz -> 18.52 ns per tick
GOVERNOR_FILE = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"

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


def read_governor():
    try:
        with open(GOVERNOR_FILE) as f:
            return f.read().strip()
    except OSError:
        return "unknown"


def measure(n, work):
    """Time the same task n times; return durations in nanoseconds."""
    t = np.empty(n + 1, dtype=np.int64)
    if args.clock == "perf":
        clock = time.perf_counter_ns
        for i in range(n + 1):
            for _ in range(work):             # the task: an empty loop
                pass
            t[i] = clock()
    else:
        clock, raw = time.clock_gettime_ns, time.CLOCK_MONOTONIC_RAW
        for i in range(n + 1):
            for _ in range(work):
                pass
            t[i] = clock(raw)
    return np.diff(t)


governor = read_governor()
if governor != "performance":
    print(f"WARNING: CPU governor is '{governor}', not 'performance'. "
          "Do not use this run as a result.")

if args.nogc:
    gc.disable()
    print("Garbage collector OFF")

try:
    if args.warmup:
        measure(args.warmup, args.work)       # thrown away

    chunks, extra_chunks, collected = [], [], 0
    first_ticks = None
    equal = total = 0
    prev = None
    batch_log = []

    print(f"Measuring CPU timing jitter, work = {args.work}, method = {args.method}")
    t0 = time.time()
    batch_no = 0
    empty_batches = 0
    while collected < args.samples:
        d_ns = measure(BATCH, args.work)
        ticks = np.rint(d_ns / TICK_NS).astype(np.int64)   # ns -> whole timer ticks
        if first_ticks is None:
            first_ticks = ticks.copy()
        total += ticks.size
        if MASK:
            extra_chunks.append((ticks & MASK).astype(np.uint8))

        # per-batch statistics: does the source drift during the run?
        batch_no += 1
        line = (f"batch {batch_no}: median {int(np.median(ticks))} ticks, "
                f"odd {np.mean(ticks & 1):.1%}")
        batch_log.append(line)
        print("  " + line)

        if args.method == "lsb":
            bits = (ticks & 1).astype(np.uint8)              # odd tick count = 1
        else:
            if prev is not None:
                ticks = np.concatenate(([prev], ticks))
            change = ticks[1:] - ticks[:-1]
            equal += int((change == 0).sum())
            bits = (change[change != 0] > 0).astype(np.uint8)  # longer = 1
            prev = ticks[-1]

        chunks.append(bits)
        collected += bits.size

        # --- Stop if the timings keep producing nothing usable -----------
        empty_batches = empty_batches + 1 if bits.size == 0 else 0
        if empty_batches >= MAX_EMPTY_BATCHES:
            print(f"ERROR: no usable samples in {MAX_EMPTY_BATCHES} batches in a row "
                  "(every timing equal to the one before). Nothing was saved.")
            raise SystemExit(1)

    elapsed = time.time() - t0
finally:
    if args.nogc:
        gc.enable()

# --- Save samples, tick data for a histogram, settings and summary -------
data = np.concatenate(chunks)[:args.samples]
data.tofile(f"{OUT}.bin")
if MASK:
    np.concatenate(extra_chunks)[:args.samples].tofile(EXTRA)
np.savetxt(f"{OUT}_ticks.csv", first_ticks[:100_000], fmt="%d")

values, counts = np.unique(first_ticks, return_counts=True)
top = counts.argsort()[::-1][:5]
top_text = ", ".join(f"{values[j]} ticks {counts[j] / counts.sum():.1%}" for j in top)

summary = (
    f"test: {args.name}\nstatus: COMPLETE\n"
    f"time (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n"
    f"command: {' '.join(sys.argv)}\n"
    f"script sha256: {sha256_file(__file__)[:16]}\n"
    f"samples requested: {args.samples}\nsamples saved: {data.size}\n"
    f".bin sha256: {sha256_file(f'{OUT}.bin')}\n"
    f"method: {args.method}\nwork: {args.work}\n"
    f"tick: {TICK_NS:.2f} ns ({args.tick_mhz} MHz)\ngc off: {args.nogc}\n"
    f"clock: {args.clock}\nwarm-up timings discarded: {args.warmup}\n"
    f"cpu governor at start: {governor}\ncpu governor at end: {read_governor()}\n"
    f"seconds: {elapsed:.1f}\n"
    f"most common durations (first batch): {top_text}\n"
    f"distinct tick values (first batch): {len(values)}\n"
    f"equal neighbours skipped: {equal / total:.2%}\n"
    + "\n".join(batch_log) + "\n"
)
with open(f"{OUT}_settings.txt", "w") as f:
    f.write(summary)

print(summary, end="")
print(f"Saved {data.size:,} samples to {OUT}.bin")
if MASK:
    print(f"Saved the low {args.extra_bits} bits of each tick count to {EXTRA}")
print(f"Fraction of 1s: {data.mean():.4f}  (ideal 0.5000)")
