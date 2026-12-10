"""
hashed_output.py - Chapter 5 experiment: what output-only testing sees

Feeds a sample file through a SHA-256 hash chain and saves the hash OUTPUT
in the same format as the capture scripts, so the NIST tool can test it.
Run it on a known-bad input (all zeros, or a low-entropy development run)
and compare the NIST result of the output with the result of the input.

Each step hashes the previous hash together with the next --block input
samples and outputs 256 bits. With the default settings, 4,000 blocks of 250
samples (1,000,000 input samples) give 1,024,000 output bits.
This is a demonstration of hashing in general; it is not the pool in
keygen.py, which hashes its inputs once.

Usage:    python3 hashed_output.py <input.bin | zeros> <test_name>
                                   [--block 250] [--blocks 4000]
Example:  python3 hashed_output.py zeros hashed_zeros
          python3 hashed_output.py data/test2_lighter.bin hashed_test2

Output (in data/):
  <test_name>.bin   hash output, one byte per bit (0 or 1)
"""
import argparse
import hashlib
import os
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("input", help="a capture .bin file, or the word 'zeros'")
parser.add_argument("name", help="test name for the output file")
parser.add_argument("--block", type=int, default=250, help="input samples per hash")
parser.add_argument("--blocks", type=int, default=4000, help="number of hashes")
args = parser.parse_args()
if args.block < 1 or args.blocks < 1:
    parser.error("--block and --blocks must be at least 1")

OUT = f"data/{args.name}.bin"
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
if os.path.exists(OUT):
    raise SystemExit(f"ERROR: {OUT} already exists. Choose a new test name.")

need = args.block * args.blocks
if args.input == "zeros":
    bits = np.zeros(need, dtype=np.uint8)           # a completely dead source
else:
    bits = np.fromfile(args.input, dtype=np.uint8)
    if bits.size < need:
        raise SystemExit(f"ERROR: {args.input} has {bits.size:,} samples, "
                         f"but {need:,} are needed.")
    if not np.all(bits <= 1):
        raise SystemExit("ERROR: input must contain only 0 and 1.")

state = hashlib.sha256(b"hashed-output-test").digest()
outputs = []
for i in range(args.blocks):
    block = np.packbits(bits[i * args.block:(i + 1) * args.block]).tobytes()
    state = hashlib.sha256(state + block).digest()  # chain: previous hash + new samples
    outputs.append(state)

out_bits = np.unpackbits(np.frombuffer(b"".join(outputs), dtype=np.uint8))
out_bits.tofile(OUT)
print(f"Input:  {need:,} samples from {args.input}, fraction of 1s {bits[:need].mean():.4f}")
print(f"Output: {out_bits.size:,} bits saved to {OUT}, fraction of 1s {out_bits.mean():.4f}")
