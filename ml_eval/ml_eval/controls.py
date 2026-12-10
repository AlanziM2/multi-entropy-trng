"""Synthetic positive controls and saved cryptographic OS-random negative reference."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
import numpy as np

from .data import sha256_file


@dataclass(frozen=True)
class ControlSpec:
    name: str
    path: str
    n_samples: int
    expected_bayes_acc: float
    description: str
    seed: int | None
    sha256: str


def _gen_bias(n: int, p_one: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.random(n) < p_one).astype(np.uint8)


def _gen_markov(n: int, p_stay: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    flips = rng.random(n) >= p_stay
    bits = np.empty(n, dtype=np.uint8)
    bits[0] = int(rng.integers(0, 2))
    # Cumulative XOR of flips gives exact Markov chain in vectorized form
    flips[0] = bool(bits[0])
    bits = (np.bitwise_xor.accumulate(flips.astype(np.uint8)) & 1).astype(np.uint8)
    return bits


def _gen_lag_xor_noise(n: int, lag: int, flip_prob: float, seed: int) -> np.ndarray:
    """b[t] = b[t - lag] XOR Bernoulli(flip_prob); optimal predictor accuracy = 1 - flip_prob."""
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=n, dtype=np.uint8)
    noise = (rng.random(n) < flip_prob).astype(np.uint8)
    for t in range(lag, n):
        bits[t] = bits[t - lag] ^ noise[t]
    return bits


def _gen_lfsr16(n: int, seed_state: int = 0xACE1) -> np.ndarray:
    """Maximal-length 16-bit Fibonacci LFSR: polynomial x^16 + x^14 + x^13 + x^11 + 1 (period 65,535)."""
    state = seed_state & 0xFFFF
    if state == 0:
        state = 1
    # Generate one full period (65,535 bits) and tile to n for instant exact generation
    period = 65535
    cycle = np.empty(period, dtype=np.uint8)
    for i in range(period):
        out_bit = state & 1
        cycle[i] = out_bit
        # Taps at 16, 14, 13, 11 -> bit positions 0, 2, 3, 5 in right-shift register
        fb = ((state >> 0) ^ (state >> 2) ^ (state >> 3) ^ (state >> 5)) & 1
        state = (state >> 1) | (fb << 15)
    reps = (n + period - 1) // period
    return np.tile(cycle, reps)[:n].copy()


def _gen_lfsr31(n: int, seed_state: int = 0x5A3C9E21) -> np.ndarray:
    """Maximal-length 31-bit trinomial LFSR: x^31 + x^28 + 1 (period 2^31 - 1 = 2,147,483,647).

    Unlike lfsr_16 (period 65,535), a 1,000,000-bit slice covers < 0.05% of one period,
    so NO 31-bit state ever repeats across train, validation, and test splits.
    Order-16 Counting Table (16 < 31) and linear models score ~50%, so >50% accuracy
    proves genuine algebraic recurrence learning (b[t] = b[t-31] XOR b[t-28]), not memorization.
    """
    bits = np.empty(n, dtype=np.uint8)
    state = seed_state & 0x7FFFFFFF
    if state == 0:
        state = 1
    for i in range(31):
        bits[i] = (state >> i) & 1
    # Vectorized chunk stepping using exact recurrence b[t] = b[t-31] ^ b[t-28]
    for t in range(31, n):
        bits[t] = bits[t - 31] ^ bits[t - 28]
    return bits


def _gen_sparse_xor_2tap(n: int, lag1: int, lag2: int, flip_prob: float, seed: int) -> np.ndarray:
    """Long-range 2-tap sparse XOR beyond order-16 counting table:
    b[t] = b[t - lag1] XOR b[t - lag2] XOR Bernoulli(flip_prob).
    - Marginal P(1) = 0.50 -> Majority = 50%
    - Pairwise correlation at every single lag = 0 -> Lag & Logistic Regression = 50%
    - Since max(lag1, lag2) = 89 > 16 -> Order-16 Counting Table = 50%
    - Nonlinear model with context >= 89 (1D-CNN / GRU / Causal Transformer) -> up to (1 - flip_prob) = 85%!
    """
    rng = np.random.default_rng(seed)
    max_lag = max(lag1, lag2)
    bits = rng.integers(0, 2, size=n, dtype=np.uint8)
    noise = (rng.random(n) < flip_prob).astype(np.uint8)
    for t in range(max_lag, n):
        bits[t] = bits[t - lag1] ^ bits[t - lag2] ^ noise[t]
    return bits


def ensure_controls(raw_dir: str, n_samples: int = 1_000_000, base_seed: int = 20261130) -> list[ControlSpec]:
    """Generate (or reuse existing saved) synthetic controls and saved os.urandom reference."""
    os.makedirs(raw_dir, exist_ok=True)
    definitions = [
        (
            "bias_55",
            0.55,
            "Independent Bernoulli bits with P(1)=0.55 (static bias check)",
            base_seed + 1,
            lambda: _gen_bias(n_samples, 0.55, base_seed + 1),
        ),
        (
            "markov_55",
            0.55,
            "First-order Markov stream repeating previous bit with P=0.55",
            base_seed + 2,
            lambda: _gen_markov(n_samples, 0.55, base_seed + 2),
        ),
        (
            "lag_13",
            0.60,
            "Single-lag noisy recurrence: b[t] = b[t-13] XOR Bernoulli(0.40)",
            base_seed + 3,
            lambda: _gen_lag_xor_noise(n_samples, 13, 0.40, base_seed + 3),
        ),
        (
            "lfsr_16",
            1.00,
            "Periodic maximal-length 16-bit LFSR (period 65,535; tests periodic lookup/memorization)",
            0xACE1,
            lambda: _gen_lfsr16(n_samples, 0xACE1),
        ),
        (
            "lfsr_31",
            1.00,
            "Non-repeating 31-bit LFSR x^31+x^28+1 (period 2.14B > 1M; tests true rule learning)",
            0x5A3C9E21,
            lambda: _gen_lfsr31(n_samples, 0x5A3C9E21),
        ),
        (
            "xor_13_89",
            0.85,
            "Long-range 2-tap sparse XOR: b[t] = b[t-13] XOR b[t-89] XOR Bernoulli(0.15)",
            base_seed + 5,
            lambda: _gen_sparse_xor_2tap(n_samples, 13, 89, 0.15, base_seed + 5),
        ),
        (
            "urandom_ref",
            0.50,
            "Saved OS cryptographic random LSB stream (negative reference)",
            None,
            lambda: (np.frombuffer(os.urandom(n_samples), dtype=np.uint8) & 1).astype(np.uint8),
        ),
    ]

    specs: list[ControlSpec] = []
    for name, expected_acc, desc, seed, builder in definitions:
        path = os.path.join(raw_dir, f"{name}.bin")
        # For urandom_ref (and deterministic controls of matching size), reuse exact saved bytes
        if not (os.path.isfile(path) and os.path.getsize(path) == n_samples):
            arr = builder()
            arr.tofile(path)
        digest = sha256_file(path)
        specs.append(
            ControlSpec(
                name=name,
                path=path,
                n_samples=n_samples,
                expected_bayes_acc=expected_acc,
                description=desc,
                seed=seed,
                sha256=digest,
            )
        )

    manifest_path = os.path.join(os.path.dirname(raw_dir), "controls_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump([asdict(s) for s in specs], f, indent=2)
    return specs
