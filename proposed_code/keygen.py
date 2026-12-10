"""
keygen.py - Health tests, entropy pool, key derivation and encryption demo
(Chapter 4.4 - 4.6)

Takes fresh sample files from the three sources, runs the SP 800-90B
health tests (Repetition Count Test and Adaptive Proportion Test) on each,
mixes all three into a SHA-256 entropy pool, derives separate keys and
nonces with HKDF-SHA256, and demonstrates AES-256-GCM and
ChaCha20-Poly1305: encrypt, decrypt, tamper detection and (optionally) speed.
If any source fails its health tests, NO key is generated.
Keys are never printed or saved; only a short SHA-256 fingerprint.

Usage:    python3 keygen.py <visual.bin> <acoustic.bin> <jitter.bin> [--bench]
Example:  python3 keygen.py data/live_visual.bin data/live_acoustic.bin data/live_jitter.bin --bench
"""
import argparse
import hashlib
import math
import os
import time
import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
from cryptography.exceptions import InvalidTag

# Min-entropy per sample measured with NIST SP 800-90B (Tests 5, 6 and 12),
# exactly as the tool reported them (never rounded up).
# TODO: these are DEVELOPMENT values. Replace them with the final Chapter 5
# values (final rig, final scripts) before any result run of this script.
H = {"visual": 0.845012, "acoustic": 0.845894, "jitter": 0.814649}
ALPHA = 2 ** -20          # health-test false-alarm rate (SP 800-90B Section 4.4)
APT_WINDOW = 1024         # window size for binary sources
TARGET_BITS = 512         # entropy EACH source must supply on its own (2 x 256)

parser = argparse.ArgumentParser()
parser.add_argument("visual")
parser.add_argument("acoustic")
parser.add_argument("jitter")
parser.add_argument("--bench", action="store_true", help="also measure cipher speed")
args = parser.parse_args()
files = {"visual": args.visual, "acoustic": args.acoustic, "jitter": args.jitter}

# --- Health-test cut-offs (SP 800-90B Section 4.4) ----------------------
def rct_cutoff(h):
    """Repetition Count Test: smallest run length C that triggers failure."""
    if not 0 < h <= 1.0:
        raise ValueError(f"Expected 0 < H <= 1.0 for binary source, got {h}")
    return 1 + math.ceil(-math.log2(ALPHA) / h)


def apt_cutoff(h, n=APT_WINDOW):
    """Adaptive Proportion Test: smallest count c with P(Binomial(n, 2^-h) >= c) <= ALPHA.

    Matches the NIST SP 800-90B Section 4.4.2 binary table formula.
    """
    if not 0 < h <= 1.0:
        raise ValueError(f"Expected 0 < H <= 1.0 for binary source, got {h}")
    p = 2 ** -h
    log_pmf = lambda k: (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                         + k * math.log(p) + (n - k) * math.log(1 - p))
    tail = 0.0
    for c in range(n, -1, -1):
        tail += math.exp(log_pmf(c))
        if tail > ALPHA:
            return c + 1
    return n + 1


def run_rct(bits, cutoff):
    """Return (passed, longest_run) for a 1-D array of binary samples."""
    if bits.size == 0:
        return False, 0
    edges = np.concatenate(([0], np.flatnonzero(np.diff(bits)) + 1, [bits.size]))
    longest = int(np.diff(edges).max())
    return longest < cutoff, longest


def run_apt(bits, cutoff, n=APT_WINDOW):
    """Check every non-overlapping window of n samples (including any trailing window)."""
    if bits.size == 0:
        return False, 0
    worst = 0
    for s in range(0, bits.size, n):
        w = bits[s:s + n]
        worst = max(worst, int((w == w[0]).sum()))
    return worst < cutoff, worst


# --- 1-3. Load each source, check size, run health tests ----------------
print("=== Health tests and entropy accounting ===")
pool_inputs = {}
file_hashes = {}
all_ok = True
for name, path in files.items():
    if not os.path.isfile(path):
        raise SystemExit(f"ERROR: {name} input file not found: {path}")
    bits = np.fromfile(path, dtype=np.uint8)
    file_hashes[name] = hashlib.sha256(bits.tobytes()).hexdigest()
    valid = bool(np.all(bits <= 1))                 # capture files hold only 0 and 1
    needed = math.ceil(TARGET_BITS / H[name])
    rc, ac = rct_cutoff(H[name]), apt_cutoff(H[name])
    rct_ok, longest = run_rct(bits, rc)
    apt_ok, worst = run_apt(bits, ac)
    enough = bits.size >= max(needed, APT_WINDOW)
    ok = valid and rct_ok and apt_ok and enough
    all_ok &= ok
    credited = bits.size * H[name] if ok else 0     # failed source gets no credit
    print(f"{name:9s}: {bits.size:,} samples, entropy credited {credited:,.0f} bits "
          f"(needs {needed}) | RCT longest run {longest} (cut-off {rc}) "
          f"| APT worst {worst}/{APT_WINDOW} (cut-off {ac}) | {'PASS' if ok else 'FAIL'}"
          + ("" if valid else " (invalid sample values: expected only 0 and 1)")
          + f" | file sha256 {file_hashes[name][:16]}")
    pool_inputs[name] = bits

if not all_ok:
    raise SystemExit("A source failed its health tests - NO KEY GENERATED.")

# The three inputs must be three different captures. This catches the same
# file being given for two sources; it cannot prove where a file came from.
if len(set(file_hashes.values())) < len(file_hashes):
    raise SystemExit("The same data was given for more than one source - NO KEY GENERATED.")

# --- 4. Entropy pool: SHA-256 over all three sources --------------------
pool = hashlib.sha256()
pool.update(b"TRNG-pool-v2")
for name, bits in pool_inputs.items():
    packed = np.packbits(bits).tobytes()          # 8 bits -> 1 byte
    pool.update(name.encode())
    pool.update(bits.size.to_bytes(8, "big"))     # exact bit count keeps inputs separate
    pool.update(packed)
seed = pool.digest()                               # 256-bit seed

# --- 5. HKDF: separate keys and nonces from the one seed ----------------
def derive(label, length):
    return HKDF(algorithm=hashes.SHA256(), length=length,
                salt=None, info=label).derive(seed)

aes_key = derive(b"AES-256-GCM key", 32)
aes_nonce = derive(b"AES-256-GCM nonce", 12)
cha_key = derive(b"ChaCha20-Poly1305 key", 32)
cha_nonce = derive(b"ChaCha20-Poly1305 nonce", 12)

fp = lambda k: hashlib.sha256(k).hexdigest()[:16]   # fingerprint, never the key
print("\n=== Keys (fingerprints only) ===")
print(f"AES-256-GCM key fingerprint:       {fp(aes_key)}")
print(f"ChaCha20-Poly1305 key fingerprint: {fp(cha_key)}")

# --- 6. Encrypt, decrypt and tamper tests -------------------------------
msg = b"AUK capstone TRNG test message"
header = b"capstone-demo"                           # authenticated, not encrypted

def rejected(cipher, nonce, ct, aad):
    """True if decryption refuses the (modified) message."""
    try:
        cipher.decrypt(nonce, ct, aad)
        return False
    except InvalidTag:
        return True

def flip(data, index):
    out = bytearray(data)
    out[index] ^= 1                                 # flip one bit
    return bytes(out)

print("\n=== Encryption test ===")
demo_ok = True
for name, cipher, nonce in [("AES-256-GCM", AESGCM(aes_key), aes_nonce),
                            ("ChaCha20-Poly1305", ChaCha20Poly1305(cha_key), cha_nonce)]:
    ct = cipher.encrypt(nonce, msg, header)         # ciphertext followed by 16-byte tag
    round_trip = cipher.decrypt(nonce, ct, header) == msg
    checks = {
        "ciphertext": rejected(cipher, nonce, flip(ct, 0), header),
        "tag": rejected(cipher, nonce, flip(ct, -1), header),
        "header": rejected(cipher, nonce, ct, flip(header, 0)),
    }
    demo_ok &= round_trip and all(checks.values())
    print(f"{name:18s}: ciphertext {ct[:8].hex()}... | decrypt OK: {round_trip} "
          "| one flipped bit detected in: "
          + ", ".join(f"{part} {result}" for part, result in checks.items()))

if not demo_ok:
    raise SystemExit("Encryption test FAILED.")

# --- Optional: speed test (Saraiva et al., s19194312 comparison) --------
if args.bench:
    # Throwaway random keys, used only here: the pool's keys are never reused
    # for the benchmark, so repeated runs cannot repeat a key and nonce pair.
    ROUNDS, REPEATS = 100, 5                        # 5 timings of 100 x 1 MB each
    print(f"\n=== Speed test ({REPEATS} x {ROUNDS} x 1 MB, separate throwaway keys) ===")
    bench_aes, bench_cha = os.urandom(32), os.urandom(32)
    print(f"Benchmark AES-256-GCM key fingerprint:       {fp(bench_aes)}")
    print(f"Benchmark ChaCha20-Poly1305 key fingerprint: {fp(bench_cha)}")
    data = os.urandom(1_000_000)
    for name, cipher in [("AES-256-GCM", AESGCM(bench_aes)),
                         ("ChaCha20-Poly1305", ChaCha20Poly1305(bench_cha))]:
        count = 0                                   # new nonce for every encryption
        cipher.encrypt(count.to_bytes(12, "big"), data, None)   # warm-up, not timed
        rates = []
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            for _ in range(ROUNDS):
                count += 1
                cipher.encrypt(count.to_bytes(12, "big"), data, None)
            rates.append(ROUNDS / (time.perf_counter() - t0))
        rates.sort()
        print(f"{name:18s}: median {rates[REPEATS // 2]:,.0f} MB/s "
              f"(range {rates[0]:,.0f} to {rates[-1]:,.0f})")
