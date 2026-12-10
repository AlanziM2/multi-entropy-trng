"""make_reference.py - os.urandom reference file in the same format as the capture
scripts: one byte per sample, each 0 or 1. Used as a known-good input for NIST.

Usage: python3 make_reference.py <test_name> [--samples N]
"""
import argparse
import hashlib
import os
import time
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("name")
parser.add_argument("--samples", type=int, default=1_000_000)
args = parser.parse_args()

OUT = f"data/{args.name}"
os.makedirs("data", exist_ok=True)
raw = np.frombuffer(os.urandom((args.samples + 7) // 8), dtype=np.uint8)
bits = np.unpackbits(raw)[:args.samples]
bits.tofile(f"{OUT}.bin")
with open(f"{OUT}.bin", "rb") as f:
    h = hashlib.sha256(f.read()).hexdigest()
with open(f"{OUT}_settings.txt", "w") as f:
    f.write(f"test: {args.name}\nsource: os.urandom\ntime: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"samples saved: {bits.size}\n.bin sha256: {h}\n")
print(f"Saved {bits.size:,} samples to {OUT}.bin")
print(f"Fraction of 1s: {bits.mean():.4f}  (ideal 0.5000)")
