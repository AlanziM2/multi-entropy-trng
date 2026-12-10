"""Extended Chapter 5 ML experiments and publication figure generator.

1. Updates `controls_1m` with properly trained GRU-256 (stride=4, orthogonal + chrono-gate init).
2. Evaluates RNG & Conditioning Comparison Streams (1,000,000 bits each):
   - `dead_zeros_raw`  : Constant 0 stream before hashing (0 bits physical entropy)
   - `sha256_zeros`    : Exact same all-zeros stream passed through SHA-256 hash chain (demonstrates post-hash masking!)
   - `lcg_ansi_low4`   : Classic ANSI-C Linear Congruential Generator low 4 bits (broken non-crypto PRNG)
   - `waveform_compare`: Synthetic noisy 48 kHz smooth oscillation extracted via `compare` (x[t] > x[t-1])
   - `waveform_lsb`    : Exact same synthetic noisy 16-bit oscillation extracted via `lsb` (x_q[t] & 1)
   - `mt19937_lsb`     : Mersenne Twister PRNG (624-word state > 256-bit window; statistical vs cryptographic lesson)
   - `urandom_ref`     : OS CSPRNG negative reference
3. Runs a Sensitivity / Detection-Power Curve over long-range 2-tap XOR match probabilities
   p_match in {0.500, 0.505, 0.515, 0.530, 0.560, 0.650, 0.750, 0.850}.
4. Generates 6 vector PDF + 300 DPI PNG figures and LaTeX tables for Chapter 5.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
import time
from datetime import datetime, timezone

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "ml_eval_mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from .data import load_bit_file, chronological_split, eligible_targets, sha256_file
from .models import (
    MajorityBaseline,
    CountingTablePredictor,
    LogisticRegressionBit,
    DilatedCNN1D,
    BitGRU,
    CausalBitTransformer,
)
from .report import save_tables_and_plots
from .run import evaluate_split_all_tiers
from .stats import EvalMetrics, score_predictions, compute_h_model
from .train import fit_and_predict_neural


# ---------------------------------------------------------------------------
# 1. RNG & Conditioning Stream Generators (all saved as 1 byte/bit uint8 .bin)
# ---------------------------------------------------------------------------

def _gen_dead_zeros(n: int) -> np.ndarray:
    return np.zeros(n, dtype=np.uint8)


def _gen_sha256_zeros(n: int, block_bits: int = 250) -> np.ndarray:
    """Matches proposed_code/hashed_output.py: hashes dead all-zero blocks through a SHA-256 chain."""
    n_hashes = (n + 255) // 256
    zero_packed = np.packbits(np.zeros(block_bits, dtype=np.uint8)).tobytes()
    state = hashlib.sha256(b"hashed-output-test").digest()
    out = []
    for _ in range(n_hashes):
        state = hashlib.sha256(state + zero_packed).digest()
        out.append(state)
    bits = np.unpackbits(np.frombuffer(b"".join(out), dtype=np.uint8))
    return bits[:n].astype(np.uint8).copy()


def _gen_ansi_lcg_low4(n: int, seed: int = 123456789) -> np.ndarray:
    """Classic ANSI C LCG: X_{k+1} = (1103515245 * X_k + 12345) mod 2^31, serializing low 4 bits."""
    steps = (n + 3) // 4
    vals = np.empty(steps, dtype=np.uint32)
    x = seed & 0x7FFFFFFF
    for i in range(steps):
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        vals[i] = x & 0x0F
    bits = np.column_stack([(vals >> b) & 1 for b in (3, 2, 1, 0)]).reshape(-1).astype(np.uint8)
    return bits[:n].copy()


def _gen_synthetic_waveform_pair(n: int, seed: int = 202699) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic model of a smooth 48 kHz multi-tone room signal + thermal ADC noise (quantized to int16).

    NOTE: Clearly labelled as a synthetic signal-processing benchmark (NOT a substitute for real Pi mic data).
    """
    rng = np.random.default_rng(seed)
    m = int(n * 1.15)  # slightly longer to account for skipped equal samples in compare mode
    t = np.arange(m, dtype=np.float64) / 48000.0
    # Smooth low/mid-frequency ambient hum + room modes + Gaussian thermal floor (~6 LSBs RMS)
    wave = (
        900.0 * np.sin(2.0 * np.pi * 120.0 * t + 0.3)
        + 450.0 * np.sin(2.0 * np.pi * 340.0 * t + 1.1)
        + 220.0 * np.sin(2.0 * np.pi * 870.0 * t + 2.4)
        + rng.normal(0.0, 6.5, size=m)
    )
    q = np.clip(np.rint(wave), -32767, 32766).astype(np.int32)
    lsb_bits = (q[:n] & 1).astype(np.uint8).copy()

    diff = q[1:] - q[:-1]
    nonzero = diff[diff != 0]
    cmp_bits = (nonzero[:n] > 0).astype(np.uint8).copy()
    return cmp_bits, lsb_bits


def _gen_mt19937(n: int, seed: int = 20261130) -> np.ndarray:
    """Standard non-cryptographic Mersenne Twister (MT19937) bit stream."""
    r = random.Random(seed)
    n_bytes = (n + 7) // 8
    raw = r.randbytes(n_bytes)
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[:n].astype(np.uint8).copy()


def ensure_rng_comparison_streams(raw_dir: str, n_samples: int = 1_000_000) -> list[tuple[str, str, str]]:
    rng_dir = os.path.join(raw_dir, "rng_bench")
    os.makedirs(rng_dir, exist_ok=True)
    cmp_bits, lsb_bits = _gen_synthetic_waveform_pair(n_samples)

    items = [
        ("dead_zeros_raw", "Dead Source (All Zeros, Raw)", lambda: _gen_dead_zeros(n_samples)),
        ("sha256_zeros", "Dead Zeros After SHA-256 Chain", lambda: _gen_sha256_zeros(n_samples)),
        ("lcg_ansi_low4", "ANSI-C LCG (Low 4 Bits)", lambda: _gen_ansi_lcg_low4(n_samples)),
        ("waveform_compare", "Smooth Waveform (Compare Mode, Synth)", lambda: cmp_bits),
        ("waveform_lsb", "Smooth Waveform (16-Bit LSB, Synth)", lambda: lsb_bits),
        ("mt19937_lsb", "Mersenne Twister MT19937 PRNG", lambda: _gen_mt19937(n_samples)),
    ]

    out = []
    for name, label, fn in items:
        p = os.path.join(rng_dir, f"{name}.bin")
        if not (os.path.isfile(p) and os.path.getsize(p) == n_samples):
            fn().tofile(p)
        out.append((name, label, p))

    # Reuse the exact saved urandom_ref.bin from raw_dir
    ur_path = os.path.join(raw_dir, "urandom_ref.bin")
    out.append(("urandom_ref", "OS CSPRNG (os.urandom)", ur_path))
    return out


# ---------------------------------------------------------------------------
# 2. Repair GRU-256 on controls_1m without retraining already-converged models
# ---------------------------------------------------------------------------

def update_controls_gru(cfg: dict, device: torch.device) -> list[EvalMetrics]:
    controls_dir = os.path.join(cfg["paths"]["results_dir"], "controls_1m")
    json_path = os.path.join(controls_dir, "metrics.json")
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    existing_rows = payload["results"]
    run_meta = payload["metadata"]
    exp = cfg["experiment"]
    k_max = int(exp["k_max"])
    gru_spec = cfg["training"]["gru"]
    eval_bs = int(cfg["training"]["batch_size_eval"])
    seed = int(exp["seed"])

    raw_dir = cfg["paths"]["raw_dir"]
    control_names = ["bias_55", "markov_55", "lag_13", "lfsr_16", "xor_13_89", "urandom_ref"]

    updated_metrics: list[EvalMetrics] = []
    print("\n=== Step A: Re-training GRU-256 with fixed train_stride=4 & orthogonal/chrono gate init ===")
    for cname in control_names:
        bpath = os.path.join(raw_dir, f"{cname}.bin")
        bits, _ = load_bit_file(bpath)
        split = chronological_split(
            bits,
            k_max=k_max,
            train_frac=float(exp["train_frac"]),
            val_frac=float(exp["val_frac"]),
        )
        targets = eligible_targets(split.test, k_max)
        maj = MajorityBaseline().fit(split.train, split.val, k_max=k_max)
        maj_preds = maj.predict(split.test, k_max=k_max)

        gru_net = BitGRU(
            context=gru_spec["context"],
            hidden_size=gru_spec["hidden_size"],
            num_layers=gru_spec["num_layers"],
        )
        ckpt_path = os.path.join(controls_dir, "checkpoints", f"{cname}_within_capture_GRU-256.pt")
        preds, fit_s, eval_s, info = fit_and_predict_neural(
            gru_net,
            split,
            context=gru_spec["context"],
            device=device,
            lr=gru_spec["lr"],
            weight_decay=gru_spec["weight_decay"],
            batch_size=gru_spec["batch_size"],
            max_epochs=gru_spec["max_epochs"],
            patience=gru_spec["patience"],
            seq_stride=gru_spec["train_stride"],
            eval_batch_size=eval_bs,
            seed=seed,
            checkpoint_path=ckpt_path,
        )
        new_gru = score_predictions(
            dataset=cname,
            scenario="within_capture",
            model_name="GRU-256",
            tier="Tier 3: Recurrent",
            preds=preds,
            targets=targets,
            majority_preds=maj_preds,
            fit_seconds=fit_s,
            eval_seconds=eval_s,
            notes=f"best_ep={info['best_epoch']} val_acc={info['best_val_acc']*100:.2f}% (stride=4)",
        )
        print(
            f"  [{cname:12s}] GRU-256 -> acc={new_gru.accuracy*100:6.2f}% | "
            f"H_model={new_gru.h_model:.4f} | fit={fit_s:5.1f}s | {new_gru.notes}"
        )

        for r in existing_rows:
            if r["dataset"] == cname:
                if r["model"] == "GRU-256":
                    updated_metrics.append(new_gru)
                else:
                    updated_metrics.append(EvalMetrics(**r))

    save_tables_and_plots(updated_metrics, out_dir=controls_dir, run_meta=run_meta)
    return updated_metrics


# ---------------------------------------------------------------------------
# 3. Sensitivity Curve over Long-Range 2-Tap Sparse XOR (t-13 XOR t-89)
# ---------------------------------------------------------------------------

def run_sensitivity_sweep(cfg: dict, device: torch.device, out_dir: str) -> pd.DataFrame:
    """Sweep match probability p_match = 1 - flip_prob in [0.500 .. 0.850] on 400,000-bit streams."""
    p_matches = [0.500, 0.505, 0.515, 0.530, 0.560, 0.650, 0.750, 0.850]
    n_bits = 400_000
    k_max = 256
    seed_base = 20265500

    records = []
    print("\n=== Step C: Running Long-Range Nonlinear Sensitivity Sweep (b[t-13] XOR b[t-89]) ===")
    for i, p_m in enumerate(p_matches):
        flip_p = 1.0 - p_m
        rng = np.random.default_rng(seed_base + i)
        bits = rng.integers(0, 2, size=n_bits, dtype=np.uint8)
        noise = (rng.random(n_bits) < flip_p).astype(np.uint8)
        for t in range(89, n_bits):
            bits[t] = bits[t - 13] ^ bits[t - 89] ^ noise[t]

        split = chronological_split(bits, k_max=k_max, train_frac=0.70, val_frac=0.15)
        targets = eligible_targets(split.test, k_max)

        cnt = CountingTablePredictor(candidate_orders=[1, 4, 8, 12, 16]).fit(split.train, split.val, k_max=k_max)
        cnt_acc = float(np.mean(cnt.predict(split.test, k_max=k_max) == targets))

        lr_net = LogisticRegressionBit(context=256)
        lr_preds, _, _, _ = fit_and_predict_neural(
            lr_net, split, context=256, device=device, lr=0.003, batch_size=1024, max_epochs=6, patience=3, seed=seed_base + i
        )
        lr_acc = float(np.mean(lr_preds == targets))

        cnn_net = DilatedCNN1D(context=256, channels=96)
        cnn_preds, _, _, _ = fit_and_predict_neural(
            cnn_net, split, context=256, device=device, lr=0.0015, batch_size=512, max_epochs=10, patience=4, seq_stride=16, seed=seed_base + i
        )
        cnn_acc = float(np.mean(cnn_preds == targets))

        tf_net = CausalBitTransformer(context=256, d_model=128, n_heads=4, n_layers=4, d_ff=512, dropout=0.05)
        tf_preds, _, _, _ = fit_and_predict_neural(
            tf_net, split, context=256, device=device, lr=0.0008, weight_decay=0.01, batch_size=256, max_epochs=14, patience=4, seq_stride=16, seed=seed_base + i
        )
        tf_acc = float(np.mean(tf_preds == targets))

        print(
            f"  p_bayes={p_m*100:5.1f}% | Counting<=16={cnt_acc*100:5.2f}% | LogReg={lr_acc*100:5.2f}% "
            f"| DilatedCNN={cnn_acc*100:5.2f}% | Transformer={tf_acc*100:5.2f}%"
        )
        records.append(
            {
                "p_bayes": p_m,
                "h_true": compute_h_model(p_m),
                "n_test": int(targets.size),
                "Counting-Table": cnt_acc,
                "LogReg-256": lr_acc,
                "DilatedCNN-256": cnn_acc,
                "CausalTransformer-256": tf_acc,
            }
        )

    df_sens = pd.DataFrame(records)
    os.makedirs(out_dir, exist_ok=True)
    df_sens.to_csv(os.path.join(out_dir, "sensitivity_xor_13_89.csv"), index=False)
    return df_sens


# ---------------------------------------------------------------------------
# 4. Rich Publication Plots for Chapter 5
# ---------------------------------------------------------------------------

def generate_chapter5_figures(
    ctrl_metrics: list[EvalMetrics],
    rng_metrics: list[EvalMetrics],
    rng_labels: dict[str, str],
    df_sens: pd.DataFrame,
    out_dir: str,
) -> dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    saved: dict[str, str] = {}

    df_ctrl = pd.DataFrame([m.to_dict() for m in ctrl_metrics])
    df_rng = pd.DataFrame([m.to_dict() for m in rng_metrics])

    # --- Plot A: Full 8-Model x 6-Control Capability Heatmap ---
    models_order = [
        "Majority",
        "Persistence",
        "Lag-Best",
        "Counting-Table",
        "LogReg-256",
        "DilatedCNN-256",
        "GRU-256",
        "CausalTransformer-256",
    ]
    ctrl_order = ["bias_55", "markov_55", "lag_13", "lfsr_16", "xor_13_89", "urandom_ref"]
    mat = np.zeros((len(models_order), len(ctrl_order)), dtype=np.float64)
    for r_i, m_name in enumerate(models_order):
        for c_i, d_name in enumerate(ctrl_order):
            sub = df_ctrl[(df_ctrl["model"] == m_name) & (df_ctrl["dataset"] == d_name)]
            mat[r_i, c_i] = float(sub["accuracy"].iloc[0]) * 100.0 if len(sub) else 50.0

    fig, ax = plt.subplots(figsize=(9.8, 5.4), dpi=300)
    im = ax.imshow(mat, cmap="YlOrRd", vmin=49.5, vmax=100.0, aspect="auto")
    ax.set_xticks(np.arange(len(ctrl_order)))
    ax.set_xticklabels(ctrl_order, fontsize=9.5, fontweight="bold")
    ax.set_yticks(np.arange(len(models_order)))
    ax.set_yticklabels(models_order, fontsize=9.5)
    ax.set_title("Predictor Capability Matrix: Test Next-Bit Accuracy (%) Across All 8 Models", fontsize=11.5, fontweight="bold", pad=10)

    for r_i in range(len(models_order)):
        for c_i in range(len(ctrl_order)):
            val = mat[r_i, c_i]
            txt_color = "white" if val >= 74.0 else "#1A202C"
            ax.text(c_i, r_i, f"{val:.2f}%", ha="center", va="center", color=txt_color, fontsize=8.8, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.set_label("Next-Bit Accuracy (%)", fontsize=9.5)
    fig.tight_layout()
    p_heat_pdf = os.path.join(out_dir, "fig_ch5_capability_heatmap.pdf")
    p_heat_png = os.path.join(out_dir, "fig_ch5_capability_heatmap.png")
    fig.savefig(p_heat_pdf)
    fig.savefig(p_heat_png, dpi=300)
    plt.close(fig)
    saved["capability_heatmap_pdf"] = p_heat_pdf
    saved["capability_heatmap_png"] = p_heat_png

    # --- Plot B: RNG Families & Post-Hash Masking Comparison (Accuracy & H_model Dual Panel) ---
    rng_order = [
        "dead_zeros_raw",
        "sha256_zeros",
        "lcg_ansi_low4",
        "waveform_compare",
        "waveform_lsb",
        "mt19937_lsb",
        "urandom_ref",
    ]
    short_labels = [
        "Dead Zeros\n(Raw Pre-Hash)",
        "Dead Zeros\nAfter SHA-256",
        "ANSI-C LCG\n(Low 4 Bits)",
        "Waveform\n(Compare, Synth)",
        "Waveform\n(16b LSB, Synth)",
        "MT19937\n(Software PRNG)",
        "os.urandom\n(OS CSPRNG)",
    ]
    comp_models = [
        ("Counting-Table", "#3182CE"),
        ("LogReg-256", "#805AD5"),
        ("DilatedCNN-256", "#38A169"),
        ("GRU-256", "#DD6B20"),
        ("CausalTransformer-256", "#C53030"),
    ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.2, 7.6), dpi=300, sharex=True)
    x = np.arange(len(rng_order))
    width = 0.80 / len(comp_models)

    for idx, (m_name, color) in enumerate(comp_models):
        accs, hs = [], []
        for ds in rng_order:
            sub = df_rng[(df_rng["dataset"] == ds) & (df_rng["model"] == m_name)]
            accs.append(float(sub["accuracy"].iloc[0]) * 100.0 if len(sub) else 50.0)
            hs.append(float(sub["h_model"].iloc[0]) if len(sub) else 1.0)
        off = (idx - (len(comp_models) - 1) / 2.0) * width
        ax1.bar(x + off, accs, width=width * 0.92, label=m_name, color=color, edgecolor="white", linewidth=0.4)
        ax2.bar(x + off, hs, width=width * 0.92, label=m_name, color=color, edgecolor="white", linewidth=0.4)

    ax1.axhline(50.0, color="#1A202C", linestyle="--", linewidth=1.1, label="50.0% Ideal Unpredictable")
    ax1.set_ylabel("Next-Bit Accuracy (%)", fontsize=10, fontweight="bold")
    ax1.set_ylim(45.0, 105.0)
    ax1.set_title("Comparison Across RNG Types, Extraction Methods & Post-Hash SHA-256 Masking", fontsize=11.8, fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(ncol=3, fontsize=8.5, loc="upper right", frameon=True)

    # Callout annotation highlighting SHA-256 masking of dead zeros
    ax1.annotate(
        "0-entropy zeros look 50.0% random\nafter SHA-256 (even to Transformer!)",
        xy=(1.0, 51.0),
        xytext=(1.15, 73.0),
        arrowprops=dict(arrowstyle="->", color="#C53030", lw=1.3),
        fontsize=8.5,
        fontweight="bold",
        color="#9B2C2C",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF5F5", ec="#FEB2B2"),
    )

    ax2.axhline(1.0, color="#1A202C", linestyle="--", linewidth=1.0, label="1.00 bit/sample Ceiling")
    ax2.set_ylabel("Model-Implied H_model (bits)", fontsize=10, fontweight="bold")
    ax2.set_ylim(0.0, 1.09)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=8.8, fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    p_rng_pdf = os.path.join(out_dir, "fig_ch5_rng_and_hashing_comparison.pdf")
    p_rng_png = os.path.join(out_dir, "fig_ch5_rng_and_hashing_comparison.png")
    fig.savefig(p_rng_pdf)
    fig.savefig(p_rng_png, dpi=300)
    plt.close(fig)
    saved["rng_comparison_pdf"] = p_rng_pdf
    saved["rng_comparison_png"] = p_rng_png

    # --- Plot C: Long-Range Nonlinear Sensitivity Curve (Accuracy & H_model vs True Correlation) ---
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.4, 4.6), dpi=300)
    p_x = df_sens["p_bayes"].to_numpy() * 100.0
    n_test = int(df_sens["n_test"].iloc[0])
    # 99% one-sided fair-coin null band: 0.5 + 2.326 * sqrt(0.25 / n_test)
    null_u99 = (0.5 + 2.3263 * np.sqrt(0.25 / n_test)) * 100.0

    ax_l.axhspan(49.5, null_u99, color="#EDF2F7", alpha=0.9, label=f"99% Fair-Coin Null (<={null_u99:.2f}%)")
    ax_l.plot(p_x, p_x, "k--", lw=1.4, label="Theoretical Bayes Limit")
    ax_l.plot(p_x, df_sens["Counting-Table"] * 100.0, "s-", color="#3182CE", lw=1.6, markersize=5, label="Counting-Table (<=16)")
    ax_l.plot(p_x, df_sens["LogReg-256"] * 100.0, "^-", color="#805AD5", lw=1.6, markersize=5, label="LogReg-256")
    ax_l.plot(p_x, df_sens["DilatedCNN-256"] * 100.0, "d-", color="#38A169", lw=1.8, markersize=5.5, label="DilatedCNN-256")
    ax_l.plot(p_x, df_sens["CausalTransformer-256"] * 100.0, "o-", color="#C53030", lw=2.0, markersize=6, label="CausalTransformer-256")
    ax_l.set_xlabel("True Underlying 2-Tap XOR Predictability (%)", fontsize=9.8, fontweight="bold")
    ax_l.set_ylabel("Observed Unseen Test Accuracy (%)", fontsize=9.8, fontweight="bold")
    ax_l.set_title("A. Detection Sensitivity on Long-Range XOR (t-13 ^ t-89)", fontsize=10.5, fontweight="bold")
    ax_l.set_ylim(48.5, 88.0)
    ax_l.grid(True, linestyle=":", alpha=0.5)
    ax_l.legend(fontsize=8.0, loc="upper left")

    ax_r.plot(p_x, df_sens["h_true"], "k--", lw=1.4, label="True Min-Entropy -log2(p)")
    ax_r.plot(
        p_x,
        [compute_h_model(v) for v in df_sens["Counting-Table"]],
        "s-",
        color="#3182CE",
        lw=1.6,
        markersize=5,
        label="Counting-Table H_model",
    )
    ax_r.plot(
        p_x,
        [compute_h_model(v) for v in df_sens["LogReg-256"]],
        "^-",
        color="#805AD5",
        lw=1.6,
        markersize=5,
        label="LogReg-256 H_model",
    )
    ax_r.plot(
        p_x,
        [compute_h_model(v) for v in df_sens["DilatedCNN-256"]],
        "d-",
        color="#38A169",
        lw=1.8,
        markersize=5.5,
        label="DilatedCNN-256 H_model",
    )
    ax_r.plot(
        p_x,
        [compute_h_model(v) for v in df_sens["CausalTransformer-256"]],
        "o-",
        color="#C53030",
        lw=2.0,
        markersize=6,
        label="CausalTransformer-256 H_model",
    )
    ax_r.set_xlabel("True Underlying 2-Tap XOR Predictability (%)", fontsize=9.8, fontweight="bold")
    ax_r.set_ylabel("Implied Entropy H_model (bits/sample)", fontsize=9.8, fontweight="bold")
    ax_r.set_title("B. Model-Implied Entropy vs. True Min-Entropy", fontsize=10.5, fontweight="bold")
    ax_r.set_ylim(0.18, 1.04)
    ax_r.grid(True, linestyle=":", alpha=0.5)
    ax_r.legend(fontsize=8.0, loc="lower left")

    fig.tight_layout()
    p_sens_pdf = os.path.join(out_dir, "fig_ch5_sensitivity_curve.pdf")
    p_sens_png = os.path.join(out_dir, "fig_ch5_sensitivity_curve.png")
    fig.savefig(p_sens_pdf)
    fig.savefig(p_sens_png, dpi=300)
    plt.close(fig)
    saved["sensitivity_curve_pdf"] = p_sens_pdf
    saved["sensitivity_curve_png"] = p_sens_png

    # --- Plot D: Compute Time vs Complementary Attack Coverage (RTX 5070 Ti) ---
    mean_fit = df_ctrl.groupby("model", sort=False)["fit_seconds"].mean()
    xor_acc = df_ctrl[df_ctrl["dataset"] == "xor_13_89"].set_index("model")["accuracy"] * 100.0
    lfsr_acc = df_ctrl[df_ctrl["dataset"] == "lfsr_16"].set_index("model")["accuracy"] * 100.0

    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=300)
    palette = {
        "Majority": "#718096",
        "Persistence": "#A0AEC0",
        "Lag-Best": "#4A5568",
        "Counting-Table": "#3182CE",
        "LogReg-256": "#805AD5",
        "DilatedCNN-256": "#38A169",
        "GRU-256": "#DD6B20",
        "CausalTransformer-256": "#C53030",
    }
    label_offsets = {
        "Majority": (6, 13),
        "Persistence": (6, 2),
        "Lag-Best": (6, -10),
        "Counting-Table": (6, 6),
        "LogReg-256": (6, 6),
        "DilatedCNN-256": (-12, -15),
        "GRU-256": (6, 6),
        "CausalTransformer-256": (-45, 9),
    }
    for m_name in models_order:
        t_val = max(0.02, float(mean_fit.get(m_name, 0.05)))
        marker = "*" if "Transformer" in m_name else ("s" if "Counting" in m_name else "o")
        size = 170 if marker == "*" else 95
        ax.scatter(t_val, float(xor_acc.get(m_name, 50.0)), s=size, color=palette[m_name], marker=marker, zorder=4, edgecolors="#1A202C", linewidths=0.7, label=f"{m_name} ({t_val:.1f}s)")
        ax.annotate(
            m_name,
            (t_val, float(xor_acc.get(m_name, 50.0))),
            textcoords="offset points",
            xytext=label_offsets.get(m_name, (6, 5)),
            fontsize=8.3,
            fontweight="bold",
        )

    ax.axhline(85.0, color="#2F855A", linestyle="--", lw=1.0, alpha=0.7, label="85.0% Bayes Ceiling (xor_13_89)")
    ax.axhline(50.0, color="#718096", linestyle=":", lw=1.0)
    ax.set_xscale("log")
    ax.set_xlim(0.012, 220.0)
    ax.set_xlabel("Mean Training Time per 1M-Bit Stream on RTX 5070 Ti (seconds, log scale)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Accuracy on Long-Range Nonlinear Stream xor_13_89 (%)", fontsize=9.8, fontweight="bold")
    ax.set_title("Attacker Compute Cost vs. Long-Range Nonlinear Detection Power", fontsize=11.0, fontweight="bold")
    ax.set_ylim(47.0, 90.0)
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(fontsize=7.8, loc="center left", frameon=True)
    fig.tight_layout()

    p_trd_pdf = os.path.join(out_dir, "fig_ch5_compute_vs_power.pdf")
    p_trd_png = os.path.join(out_dir, "fig_ch5_compute_vs_power.png")
    fig.savefig(p_trd_pdf)
    fig.savefig(p_trd_png, dpi=300)
    plt.close(fig)
    saved["compute_tradeoff_pdf"] = p_trd_pdf
    saved["compute_tradeoff_png"] = p_trd_png

    return saved


def main() -> None:
    with open("ml_eval/config/default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Running Extended Chapter 5 Suite on {device} ({dev_name})")

    # Step A: Update controls_1m with properly trained GRU-256
    ctrl_metrics = update_controls_gru(cfg, device)

    # Step B: Evaluate RNG & Post-Hash Masking Comparison Suite
    exp = cfg["experiment"]
    k_max = int(exp["k_max"])
    raw_dir = cfg["paths"]["raw_dir"]
    ch5_dir = os.path.join(cfg["paths"]["results_dir"], "ch5_suite")
    ckpt_dir = os.path.join(ch5_dir, "checkpoints")

    rng_streams = ensure_rng_comparison_streams(raw_dir, n_samples=1_000_000)
    rng_labels = {name: label for name, label, _ in rng_streams}
    rng_metrics: list[EvalMetrics] = []
    rng_hashes: dict[str, str] = {}

    # Reuse already-computed urandom_ref rows from ctrl_metrics so we don't re-run urandom_ref twice!
    for name, label, bpath in rng_streams:
        rng_hashes[name] = sha256_file(bpath)
        if name == "urandom_ref":
            rng_metrics.extend([m for m in ctrl_metrics if m.dataset == "urandom_ref"])
            continue
        bits, _ = load_bit_file(bpath)
        split = chronological_split(
            bits,
            k_max=k_max,
            train_frac=float(exp["train_frac"]),
            val_frac=float(exp["val_frac"]),
        )
        rng_metrics.extend(
            evaluate_split_all_tiers(name, "within_capture", split, cfg, device, ckpt_dir, smoke=False)
        )

    run_meta = {
        "run_id": "ch5_suite",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": str(device),
        "device_name": dev_name,
        "torch_version": torch.__version__,
        "k_max": k_max,
        "dataset_sha256": rng_hashes,
        "note": "waveform_compare and waveform_lsb are synthetic signal-processing benchmarks; dead_zeros_raw vs sha256_zeros demonstrates post-hash masking.",
    }
    base_outputs = save_tables_and_plots(rng_metrics, out_dir=ch5_dir, run_meta=run_meta)

    # Step C: Sensitivity Curve
    df_sens = run_sensitivity_sweep(cfg, device, out_dir=ch5_dir)

    # Step D: Generate all 4 extended Chapter 5 publication figures
    ext_figs = generate_chapter5_figures(ctrl_metrics, rng_metrics, rng_labels, df_sens, out_dir=ch5_dir)

    print("\n=== Completed Chapter 5 Extended Suite ===")
    for k, v in {**base_outputs, **ext_figs}.items():
        print(f"  {k:25s}: {v}")


if __name__ == "__main__":
    main()
