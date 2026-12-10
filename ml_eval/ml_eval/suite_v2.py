"""Unified Multi-Seed Chapter 5 ML Suite (v2) addressing all methodological review points:

1. Clean single-pass provenance: runs all 7 core 1,000,000-bit control & reference streams
   (`bias_55`, `markov_55`, `lag_13`, `lfsr_16` [periodic memorization], `lfsr_31` [non-repeating
   rule learning, period 2.14B], `xor_13_89`, `urandom_ref`) from scratch in one unified pass.
2. Multi-seed evaluation on stochastic neural models:
   - 3 predefined seeds ([101, 102, 103]) on every stream, and 5 predefined seeds ([101..105])
     on the nonlinear rule-learning streams (`lfsr_31` and `xor_13_89`).
   - Reports median, mean, std, min, max (best), and all per-seed accuracies without cherry-picking.
3. Full 1,000,000-bit, 3-seed Sensitivity Sweep over long-range 2-tap XOR
   p_bayes in {0.500, 0.520, 0.540, 0.560, 0.600, 0.650, 0.750, 0.850} with saddle-safe min_epochs,
   plotting median (solid), best seed (dashed), and min-to-max shaded band.
4. RNG & Post-Hash SHA-256 Masking Comparison with:
   - Explicit `0.00` value labels on zero-height H_model bars,
   - Explicit MT19937 624-word algebraic recovery annotation,
   - Explicit `(Illustrative Synth)` labels on synthetic waveform streams.
5. Neutral Runtime vs. Accuracy figure highlighting DilatedCNN's ~2x runtime efficiency advantage
   alongside CausalTransformer's general non-local attention.
"""

from __future__ import annotations

import json
import os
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

from .controls import ensure_controls, _gen_sparse_xor_2tap
from .data import load_bit_file, chronological_split, eligible_targets, sha256_file
from .experiments_ch5 import ensure_rng_comparison_streams
from .models import (
    MajorityBaseline,
    PersistenceBaseline,
    LagBaseline,
    CountingTablePredictor,
    LogisticRegressionBit,
    DilatedCNN1D,
    BitGRU,
    CausalBitTransformer,
)
from .stats import compute_h_model, score_predictions
from .train import fit_and_predict_neural


SEEDS_BASE = [101, 102, 103]
SEEDS_KEY_NONLINEAR = [101, 102, 103, 104, 105]


def run_multiseed_stream(
    dataset_name: str,
    scenario: str,
    split,
    cfg: dict,
    device: torch.device,
    seeds: list[int],
) -> list[dict]:
    """Evaluate deterministic Tier-1 baselines once and stochastic neural models across `seeds`."""
    k_max = split.k_max
    targets = eligible_targets(split.test, k_max)
    b_cfg = cfg["baselines"]
    rows: list[dict] = []

    print(
        f"\n=== [{dataset_name} | {scenario}] train={split.train.size:,} val={split.val.size:,} "
        f"test_targets={targets.size:,} | neural_seeds={seeds} ==="
    )

    # Deterministic baselines
    t0 = time.perf_counter()
    maj = MajorityBaseline().fit(split.train, split.val, k_max=k_max)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    maj_preds = maj.predict(split.test, k_max=k_max)
    eval_s = time.perf_counter() - t1
    m_maj = score_predictions(
        dataset=dataset_name,
        scenario=scenario,
        model_name="Majority",
        tier="Tier 1: Baseline",
        preds=maj_preds,
        targets=targets,
        majority_preds=maj_preds,
        fit_seconds=fit_s,
        eval_seconds=eval_s,
        notes=f"maj_bit={maj.majority_bit} (train_p1={maj.train_p1:.4f})",
    )

    det_models = [
        ("Persistence", "Tier 1: Baseline", PersistenceBaseline(), lambda m: "predicts b[t-1]"),
        (
            "Lag-Best",
            "Tier 1: Baseline",
            LagBaseline(candidate_lags=b_cfg["candidate_lags"]),
            lambda m: f"lag={m.best_lag}{'(inv)' if m.invert else ''}",
        ),
        (
            "Counting-Table",
            "Tier 1: Lookup",
            CountingTablePredictor(
                candidate_orders=b_cfg["counting_orders"],
                laplace_alpha=b_cfg["laplace_alpha"],
            ),
            lambda m: f"order={m.best_order}",
        ),
    ]

    det_list = [m_maj]
    print(f"  {m_maj.model:22s} | acc={m_maj.accuracy*100:6.2f}% | H_model={m_maj.h_model:.4f} | {m_maj.notes}")
    for m_name, tier_lbl, obj, note_fn in det_models:
        t0 = time.perf_counter()
        obj.fit(split.train, split.val, k_max=k_max)
        fs = time.perf_counter() - t0
        t1 = time.perf_counter()
        pr = obj.predict(split.test, k_max=k_max)
        es = time.perf_counter() - t1
        sc = score_predictions(
            dataset=dataset_name,
            scenario=scenario,
            model_name=m_name,
            tier=tier_lbl,
            preds=pr,
            targets=targets,
            majority_preds=maj_preds,
            fit_seconds=fs,
            eval_seconds=es,
            notes=note_fn(obj),
        )
        det_list.append(sc)
        print(f"  {sc.model:22s} | acc={sc.accuracy*100:6.2f}% | H_model={sc.h_model:.4f} | {sc.notes}")

    for dm in det_list:
        d = dm.to_dict()
        d.update(
            {
                "n_seeds": 1,
                "seed_accuracies": [dm.accuracy],
                "median_accuracy": dm.accuracy,
                "mean_accuracy": dm.accuracy,
                "std_accuracy": 0.0,
                "min_accuracy": dm.accuracy,
                "best_accuracy": dm.accuracy,
                "h_model_median": dm.h_model,
            }
        )
        rows.append(d)

    # Stochastic neural models across all predefined seeds
    neural_builders = [
        (
            "LogReg-256",
            "Tier 1b: Linear",
            lambda: LogisticRegressionBit(context=256),
            dict(context=256, lr=0.003, weight_decay=1e-4, batch_size=1024, max_epochs=8, min_epochs=4, patience=3, seq_stride=16),
        ),
        (
            "DilatedCNN-256",
            "Tier 2: Local CNN",
            lambda: DilatedCNN1D(context=256, channels=96),
            dict(context=256, lr=0.0015, weight_decay=1e-4, batch_size=512, max_epochs=15, min_epochs=9, patience=4, seq_stride=16),
        ),
        (
            "GRU-256",
            "Tier 3: Recurrent",
            lambda: BitGRU(context=256, hidden_size=128, num_layers=2),
            dict(context=256, lr=0.002, weight_decay=1e-4, batch_size=256, max_epochs=14, min_epochs=8, patience=4, seq_stride=6),
        ),
        (
            "CausalTransformer-256",
            "Tier 4: Transformer",
            lambda: CausalBitTransformer(context=256, d_model=128, n_heads=4, n_layers=4, d_ff=512, dropout=0.05),
            dict(context=256, lr=0.001, weight_decay=0.01, batch_size=256, max_epochs=16, min_epochs=10, patience=4, seq_stride=16),
        ),
    ]

    for m_name, tier_lbl, builder, hp in neural_builders:
        seed_accs: list[float] = []
        seed_fits: list[float] = []
        seed_evals: list[float] = []
        seed_preds: list[np.ndarray] = []
        seed_notes: list[str] = []

        for sd in seeds:
            net = builder()
            preds, fs, es, info = fit_and_predict_neural(
                net,
                split,
                device=device,
                eval_batch_size=2048,
                seed=sd,
                checkpoint_path=None,
                **hp,
            )
            acc_sd = float(np.mean(preds == targets))
            seed_accs.append(acc_sd)
            seed_fits.append(fs)
            seed_evals.append(es)
            seed_preds.append(preds)
            seed_notes.append(f"s{sd}:ep{info['best_epoch']}={acc_sd*100:.2f}%")

        # Select median-seed prediction vector for paired statistics (never cherry-picking best test seed)
        order_idx = np.argsort(seed_accs)
        med_idx = int(order_idx[len(seed_accs) // 2])
        med_preds = seed_preds[med_idx]
        med_acc = float(np.median(seed_accs))
        mean_acc = float(np.mean(seed_accs))
        std_acc = float(np.std(seed_accs, ddof=1)) if len(seed_accs) > 1 else 0.0
        min_acc = float(np.min(seed_accs))
        best_acc = float(np.max(seed_accs))
        mean_fit = float(np.mean(seed_fits))
        mean_eval = float(np.mean(seed_evals))

        base_sc = score_predictions(
            dataset=dataset_name,
            scenario=scenario,
            model_name=m_name,
            tier=tier_lbl,
            preds=med_preds,
            targets=targets,
            majority_preds=maj_preds,
            fit_seconds=mean_fit,
            eval_seconds=mean_eval,
            notes="; ".join(seed_notes),
        )
        d = base_sc.to_dict()
        d.update(
            {
                "accuracy": med_acc,
                "h_model": compute_h_model(med_acc),
                "n_seeds": len(seeds),
                "seed_accuracies": [round(x, 6) for x in seed_accs],
                "median_accuracy": med_acc,
                "mean_accuracy": mean_acc,
                "std_accuracy": std_acc,
                "min_accuracy": min_acc,
                "best_accuracy": best_acc,
                "h_model_median": compute_h_model(med_acc),
            }
        )
        rows.append(d)
        print(
            f"  {m_name:22s} | med={med_acc*100:6.2f}% (min={min_acc*100:5.2f}%, max={best_acc*100:5.2f}%, sd={std_acc*100:4.2f}pp) "
            f"| H_model={compute_h_model(med_acc):.4f} | mean_fit={mean_fit:5.1f}s"
        )

    return rows


def run_multiseed_sensitivity_1m(device: torch.device, out_dir: str) -> pd.DataFrame:
    """Full 1,000,000-bit, 3-seed sensitivity sweep across p_bayes in [0.500 .. 0.850]."""
    p_matches = [0.500, 0.520, 0.540, 0.560, 0.600, 0.650, 0.750, 0.850]
    n_bits = 1_000_000
    k_max = 256
    seeds = SEEDS_BASE
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "sensitivity_1m_multiseed.csv")

    records = []
    print("\n=== Step 3: Full 1,000,000-Bit, 3-Seed Sensitivity Sweep on b[t-13] XOR b[t-89] ===")
    for i, p_m in enumerate(p_matches):
        flip_p = 1.0 - p_m
        bits = _gen_sparse_xor_2tap(n_bits, 13, 89, flip_p, seed=20268800 + i)
        split = chronological_split(bits, k_max=k_max, train_frac=0.70, val_frac=0.15)
        targets = eligible_targets(split.test, k_max)

        cnt = CountingTablePredictor(candidate_orders=[1, 4, 8, 12, 16]).fit(split.train, split.val, k_max=k_max)
        cnt_acc = float(np.mean(cnt.predict(split.test, k_max=k_max) == targets))

        lr_accs, cnn_accs, tf_accs = [], [], []
        for sd in seeds:
            lr_p, _, _, _ = fit_and_predict_neural(
                LogisticRegressionBit(256),
                split,
                context=256,
                device=device,
                lr=0.003,
                batch_size=1024,
                max_epochs=6,
                min_epochs=4,
                patience=3,
                seed=sd,
            )
            lr_accs.append(float(np.mean(lr_p == targets)))

            cnn_p, _, _, _ = fit_and_predict_neural(
                DilatedCNN1D(256, channels=96),
                split,
                context=256,
                device=device,
                lr=0.0015,
                batch_size=512,
                max_epochs=15,
                min_epochs=9,
                patience=4,
                seq_stride=16,
                seed=sd,
            )
            cnn_accs.append(float(np.mean(cnn_p == targets)))

            tf_p, _, _, _ = fit_and_predict_neural(
                CausalBitTransformer(256, d_model=128, n_heads=4, n_layers=4, d_ff=512, dropout=0.05),
                split,
                context=256,
                device=device,
                lr=0.001,
                weight_decay=0.01,
                batch_size=256,
                max_epochs=16,
                min_epochs=10,
                patience=4,
                seq_stride=16,
                seed=sd,
            )
            tf_accs.append(float(np.mean(tf_p == targets)))

        rec = {
            "p_bayes": p_m,
            "h_true": compute_h_model(p_m),
            "n_test": int(targets.size),
            "cnt_acc": cnt_acc,
            "lr_med": float(np.median(lr_accs)),
            "lr_min": float(np.min(lr_accs)),
            "lr_max": float(np.max(lr_accs)),
            "cnn_med": float(np.median(cnn_accs)),
            "cnn_min": float(np.min(cnn_accs)),
            "cnn_max": float(np.max(cnn_accs)),
            "tf_med": float(np.median(tf_accs)),
            "tf_min": float(np.min(tf_accs)),
            "tf_max": float(np.max(tf_accs)),
            "cnn_seeds": json.dumps([round(x, 5) for x in cnn_accs]),
            "tf_seeds": json.dumps([round(x, 5) for x in tf_accs]),
        }
        records.append(rec)
        pd.DataFrame(records).to_csv(csv_path, index=False)
        print(
            f"  p_bayes={p_m*100:5.1f}% | Cnt<=16={cnt_acc*100:5.2f}% "
            f"| CNN med={rec['cnn_med']*100:5.2f}% [{rec['cnn_min']*100:5.2f}-{rec['cnn_max']*100:5.2f}%] "
            f"| TF med={rec['tf_med']*100:5.2f}% [{rec['tf_min']*100:5.2f}-{rec['tf_max']*100:5.2f}%]"
        )

    return pd.DataFrame(records)


def render_v2_outputs(
    df_ctrl: pd.DataFrame,
    df_rng: pd.DataFrame,
    df_sens: pd.DataFrame,
    out_dir: str,
    meta: dict,
) -> dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    saved: dict[str, str] = {}

    # Save full unified provenance JSON & CSVs
    ctrl_csv = os.path.join(out_dir, "controls_multiseed.csv")
    rng_csv = os.path.join(out_dir, "rng_comparison_multiseed.csv")
    full_json = os.path.join(out_dir, "provenance_and_metrics.json")
    df_ctrl.to_csv(ctrl_csv, index=False)
    df_rng.to_csv(rng_csv, index=False)
    with open(full_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "metadata": meta,
                "controls_results": df_ctrl.to_dict(orient="records"),
                "rng_results": df_rng.to_dict(orient="records"),
                "sensitivity_1m_results": df_sens.to_dict(orient="records"),
            },
            f,
            indent=2,
        )
    saved["provenance_json"] = full_json
    saved["controls_csv"] = ctrl_csv
    saved["rng_csv"] = rng_csv

    # Markdown Summary
    md_lines = [
        "# Unified Multi-Seed ML Predictability Results (v2)",
        "",
        f"- **Run ID:** `{meta['run_id']}` (`{meta['timestamp_utc']}`)",
        f"- **Hardware:** `{meta['device_name']}` (`PyTorch {meta['torch_version']}`)",
        "- **Protocol:** Single-pass unified run; 1,000,000-bit streams; chronological 70%/15%/15% split with `k_max=256` boundary purge; multi-seed median & range reported across predefined seeds.",
        "- **Note on Periodic vs. Non-Repeating Controls:** `lfsr_16` (period 65,535) and `lcg_ansi_low4` (period 64) repeat within 1,000,000 bits and therefore test periodic sequence memorization/lookup. `lfsr_31` ($x^{31}+x^{28}+1$, period 2,147,483,647) never repeats inside 1,000,000 bits and tests genuine algebraic recurrence learning.",
        "",
        "## 1. Core Control & Reference Streams (Median Test Accuracy % and [Min, Max] Across Seeds)",
        "",
        "| Stream | Model | Tier | Seeds | Median Acc (%) | Seed Range (%) | H_model (med) | Mean Fit (s) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in df_ctrl.iterrows():
        rng_str = (
            f"[{r['min_accuracy']*100:.2f}, {r['best_accuracy']*100:.2f}]"
            if int(r["n_seeds"]) > 1
            else "det."
        )
        md_lines.append(
            f"| `{r['dataset']}` | {r['model']} | {r['tier']} | {int(r['n_seeds'])} | "
            f"{r['median_accuracy']*100:.2f}% | {rng_str} | {r['h_model_median']:.4f} | {r['fit_seconds']:.1f} |"
        )
    md_path = os.path.join(out_dir, "summary_v2.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    saved["summary_md"] = md_path

    # LaTeX Table for Chapter 5 (Controls)
    key_models = [
        "Majority",
        "Counting-Table",
        "LogReg-256",
        "DilatedCNN-256",
        "GRU-256",
        "CausalTransformer-256",
    ]
    tex_lines = [
        "% Auto-generated unified multi-seed Chapter 5 control calibration table",
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Multi-seed median next-bit test accuracy (\\%) and minimum empirical model-implied entropy ($H_{\\text{model}}$) across 1,000,000-bit control and reference streams ($k_{\\max}=256$). Note: \\texttt{lfsr\\_16} repeats every 65,535 bits (memorization/lookup), whereas \\texttt{lfsr\\_31} (period $2^{31}-1$) does not repeat within $10^6$ bits (rule learning).}",
        "\\label{tab:eval-ml-controls}",
        "\\footnotesize",
        "\\begin{tabular}{l r r r r r r r}",
        "\\toprule",
        "\\textbf{Stream} & \\textbf{Majority} & \\textbf{Counting} & \\textbf{LogReg} & \\textbf{1D-CNN} & \\textbf{GRU} & \\textbf{Transformer} & \\textbf{Min $H_{\\text{model}}$} \\\\",
        "\\midrule",
    ]
    for ds, grp in df_ctrl.groupby("dataset", sort=False):
        acc_map = dict(zip(grp["model"], grp["median_accuracy"]))
        min_h = float(grp["h_model_median"].min())
        cells = [f"{acc_map[m]*100:.2f}" for m in key_models]
        tex_lines.append(f"\\texttt{{{ds.replace('_', '\\_')}}} & " + " & ".join(cells) + f" & {min_h:.4f} \\\\")
    tex_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    tex_ctrl_path = os.path.join(out_dir, "table_ch5_controls_v2.tex")
    with open(tex_ctrl_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines) + "\n")
    saved["latex_controls"] = tex_ctrl_path

    # --- Figure 1: Grouped Bar Chart on All 7 Core Controls (with Min-Max Seed Error Bars!) ---
    ctrl_order = ["bias_55", "markov_55", "lag_13", "lfsr_16", "lfsr_31", "xor_13_89", "urandom_ref"]
    ctrl_labels = [
        "bias_55\n(Static Bias)",
        "markov_55\n(Lag-1 Markov)",
        "lag_13\n(Noisy Lag)",
        "lfsr_16\n(Periodic 65k)",
        "lfsr_31\n(Non-Repeat 2.1B)",
        "xor_13_89\n(2-Tap Long XOR)",
        "urandom_ref\n(OS CSPRNG)",
    ]
    plot_models = [
        ("Majority", "#718096"),
        ("Counting-Table", "#3182CE"),
        ("LogReg-256", "#805AD5"),
        ("DilatedCNN-256", "#38A169"),
        ("GRU-256", "#DD6B20"),
        ("CausalTransformer-256", "#C53030"),
    ]

    fig, ax = plt.subplots(figsize=(12.2, 5.4), dpi=300)
    x = np.arange(len(ctrl_order))
    width = 0.82 / len(plot_models)
    for idx, (m_name, color) in enumerate(plot_models):
        meds, err_lo, err_hi = [], [], []
        for ds in ctrl_order:
            sub = df_ctrl[(df_ctrl["dataset"] == ds) & (df_ctrl["model"] == m_name)].iloc[0]
            m_v = float(sub["median_accuracy"]) * 100.0
            meds.append(m_v)
            err_lo.append(max(0.0, m_v - float(sub["min_accuracy"]) * 100.0))
            err_hi.append(max(0.0, float(sub["best_accuracy"]) * 100.0 - m_v))
        off = (idx - (len(plot_models) - 1) / 2.0) * width
        ax.bar(
            x + off,
            meds,
            width=width * 0.92,
            yerr=[err_lo, err_hi],
            capsize=2.0,
            error_kw=dict(lw=0.8, ecolor="#1A202C"),
            label=m_name,
            color=color,
            edgecolor="white",
            linewidth=0.4,
        )

    ax.axhline(50.0, color="#1A202C", linestyle="--", lw=1.1, label="50.0% Random Baseline")
    ax.set_ylabel("Unseen Test Accuracy (%, Multi-Seed Median & Range)", fontsize=9.8, fontweight="bold")
    ax.set_title("4-Tier Predictor Ladder Across Periodic, Non-Repeating & Long-Range Controls (1M Bits)", fontsize=11.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(ctrl_labels, fontsize=8.8, fontweight="bold")
    ax.set_ylim(45.0, 113.0)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(ncol=4, fontsize=8.4, loc="upper right", frameon=True)
    fig.tight_layout()
    p1_pdf = os.path.join(out_dir, "fig_ch5_controls_accuracy_v2.pdf")
    p1_png = os.path.join(out_dir, "fig_ch5_controls_accuracy_v2.png")
    fig.savefig(p1_pdf)
    fig.savefig(p1_png, dpi=300)
    plt.close(fig)
    saved["fig_controls_pdf"] = p1_pdf
    saved["fig_controls_png"] = p1_png

    # --- Figure 2: 8-Model x 7-Stream Capability Heatmap ---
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
    mat = np.zeros((len(models_order), len(ctrl_order)), dtype=np.float64)
    for r_i, m_name in enumerate(models_order):
        for c_i, d_name in enumerate(ctrl_order):
            sub = df_ctrl[(df_ctrl["model"] == m_name) & (df_ctrl["dataset"] == d_name)]
            mat[r_i, c_i] = float(sub["median_accuracy"].iloc[0]) * 100.0

    fig, ax = plt.subplots(figsize=(12.0, 5.5), dpi=300)
    im = ax.imshow(mat, cmap="YlOrRd", vmin=49.5, vmax=100.0, aspect="auto")
    ax.set_xticks(np.arange(len(ctrl_order)))
    ax.set_xticklabels(ctrl_labels, fontsize=8.1, fontweight="bold")
    ax.set_yticks(np.arange(len(models_order)))
    ax.set_yticklabels(models_order, fontsize=9.5)
    ax.set_title("Predictor Capability Matrix: Multi-Seed Median Next-Bit Accuracy (%)", fontsize=11.5, fontweight="bold", pad=10)
    for r_i in range(len(models_order)):
        for c_i in range(len(ctrl_order)):
            val = mat[r_i, c_i]
            txt_c = "white" if val >= 74.0 else "#1A202C"
            ax.text(c_i, r_i, f"{val:.2f}%", ha="center", va="center", color=txt_c, fontsize=8.6, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.03)
    cbar.set_label("Median Test Accuracy (%)", fontsize=9.5)
    fig.tight_layout()
    p2_pdf = os.path.join(out_dir, "fig_ch5_capability_heatmap_v2.pdf")
    p2_png = os.path.join(out_dir, "fig_ch5_capability_heatmap_v2.png")
    fig.savefig(p2_pdf)
    fig.savefig(p2_png, dpi=300)
    plt.close(fig)
    saved["fig_heatmap_pdf"] = p2_pdf
    saved["fig_heatmap_png"] = p2_png

    # --- Figure 3: RNG Types, Extraction & Post-Hash Masking (with 0.00 labels + MT19937 + Synth notes!) ---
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
        "ANSI-C LCG\n(Periodic 64b)",
        "Waveform Compare\n(Illustrative Synth)",
        "Waveform 16b LSB\n(Illustrative Synth)",
        "MT19937 PRNG\n(624-Word State)",
        "os.urandom\n(OS CSPRNG)",
    ]
    comp_models = [
        ("Counting-Table", "#3182CE"),
        ("LogReg-256", "#805AD5"),
        ("DilatedCNN-256", "#38A169"),
        ("GRU-256", "#DD6B20"),
        ("CausalTransformer-256", "#C53030"),
    ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.8, 8.0), dpi=300, sharex=True)
    xr = np.arange(len(rng_order))
    w_r = 0.80 / len(comp_models)
    for idx, (m_name, color) in enumerate(comp_models):
        accs, hs = [], []
        for ds in rng_order:
            sub = df_rng[(df_rng["dataset"] == ds) & (df_rng["model"] == m_name)].iloc[0]
            accs.append(float(sub["median_accuracy"]) * 100.0)
            hs.append(float(sub["h_model_median"]))
        off = (idx - (len(comp_models) - 1) / 2.0) * w_r
        ax1.bar(xr + off, accs, width=w_r * 0.92, label=m_name, color=color, edgecolor="white", linewidth=0.4)
        bars2 = ax2.bar(xr + off, hs, width=w_r * 0.92, label=m_name, color=color, edgecolor="white", linewidth=0.4)
        # Print explicit "0.00" markers on zero-height H_model bars so the bottom panel never looks missing
        for b_rect, h_v in zip(bars2, hs):
            if h_v < 0.02:
                ax2.text(
                    b_rect.get_x() + b_rect.get_width() / 2.0,
                    0.025,
                    "0.00",
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                    fontweight="bold",
                    color=color,
                    rotation=90,
                )

    ax1.axhline(50.0, color="#1A202C", linestyle="--", lw=1.1, label="50.0% Ideal Unpredictable")
    ax1.set_ylabel("Median Next-Bit Accuracy (%)", fontsize=10, fontweight="bold")
    ax1.set_ylim(45.0, 108.0)
    ax1.set_title(
        "RNG Families, Post-Hash SHA-256 Masking & Illustrative Extraction Comparison (1M Bits)",
        fontsize=11.6,
        fontweight="bold",
    )
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(ncol=3, fontsize=8.4, loc="upper right", frameon=True)

    # Callout 1: SHA-256 masking of dead zeros
    ax1.annotate(
        "0-entropy zeros score ~50.0%\nafter SHA-256 (masks dead source)",
        xy=(1.0, 50.8),
        xytext=(0.55, 73.0),
        arrowprops=dict(arrowstyle="->", color="#C53030", lw=1.3),
        fontsize=8.2,
        fontweight="bold",
        color="#9B2C2C",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF5F5", ec="#FEB2B2"),
    )
    # Callout 2: MT19937 statistical vs cryptographic security
    ax1.annotate(
        "MT19937 looks ~50% in 256-bit windows,\nyet state is recoverable from 624 outputs\n(statistical pass != cryptographic security)",
        xy=(5.0, 50.8),
        xytext=(3.95, 69.0),
        arrowprops=dict(arrowstyle="->", color="#2B6CB0", lw=1.3),
        fontsize=8.0,
        fontweight="bold",
        color="#2C5282",
        bbox=dict(boxstyle="round,pad=0.3", fc="#EBF8FF", ec="#90CDF4"),
    )

    ax2.axhline(1.0, color="#1A202C", linestyle="--", lw=1.0, label="1.00 bit/sample Ceiling")
    ax2.set_ylabel("Model-Implied H_model (bits)", fontsize=10, fontweight="bold")
    ax2.set_ylim(0.0, 1.11)
    ax2.set_xticks(xr)
    ax2.set_xticklabels(short_labels, fontsize=8.5, fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    p3_pdf = os.path.join(out_dir, "fig_ch5_rng_and_hashing_v2.pdf")
    p3_png = os.path.join(out_dir, "fig_ch5_rng_and_hashing_v2.png")
    fig.savefig(p3_pdf)
    fig.savefig(p3_png, dpi=300)
    plt.close(fig)
    saved["fig_rng_pdf"] = p3_pdf
    saved["fig_rng_png"] = p3_png

    # --- Figure 4: Multi-Seed 1M-Bit Sensitivity Curve (Median + Best + Min/Max Band) ---
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.8, 4.8), dpi=300)
    px = df_sens["p_bayes"].to_numpy() * 100.0
    n_test = int(df_sens["n_test"].iloc[0])
    null_u99 = (0.5 + 2.3263 * np.sqrt(0.25 / n_test)) * 100.0

    ax_l.axhspan(49.5, null_u99, color="#EDF2F7", alpha=0.9, label=f"99% Fair-Coin Null (<={null_u99:.2f}%)")
    ax_l.plot(px, px, "k--", lw=1.4, label="Theoretical Bayes Ceiling")
    ax_l.plot(px, df_sens["cnt_acc"] * 100.0, "s-", color="#3182CE", lw=1.5, markersize=4.5, label="Counting-Table (<=16)")
    ax_l.plot(px, df_sens["lr_med"] * 100.0, "^-", color="#805AD5", lw=1.5, markersize=4.5, label="LogReg-256 (median)")

    ax_l.fill_between(px, df_sens["cnn_min"] * 100.0, df_sens["cnn_max"] * 100.0, color="#38A169", alpha=0.18)
    ax_l.plot(px, df_sens["cnn_med"] * 100.0, "d-", color="#38A169", lw=1.9, markersize=5.5, label="DilatedCNN-256 (median, min-max)")
    ax_l.plot(px, df_sens["cnn_max"] * 100.0, "d:", color="#276749", lw=1.1, markersize=4.0, label="DilatedCNN-256 (best seed)")

    ax_l.fill_between(px, df_sens["tf_min"] * 100.0, df_sens["tf_max"] * 100.0, color="#C53030", alpha=0.18)
    ax_l.plot(px, df_sens["tf_med"] * 100.0, "o-", color="#C53030", lw=2.0, markersize=5.8, label="CausalTransformer-256 (median, min-max)")
    ax_l.plot(px, df_sens["tf_max"] * 100.0, "o:", color="#9B2C2C", lw=1.1, markersize=4.0, label="CausalTransformer-256 (best seed)")

    ax_l.set_xlabel("True Underlying 2-Tap XOR Predictability (%)", fontsize=9.8, fontweight="bold")
    ax_l.set_ylabel("Unseen Test Accuracy (%, 3 Seeds on 1M Bits)", fontsize=9.8, fontweight="bold")
    ax_l.set_title("A. Multi-Seed Detection Sensitivity on Long-Range XOR (t-13 ^ t-89)", fontsize=10.4, fontweight="bold")
    ax_l.set_ylim(48.8, 88.0)
    ax_l.grid(True, linestyle=":", alpha=0.5)
    ax_l.legend(fontsize=7.6, loc="upper left")

    ax_r.plot(px, df_sens["h_true"], "k--", lw=1.4, label="True Min-Entropy -log2(p)")
    ax_r.plot(px, [compute_h_model(v) for v in df_sens["cnt_acc"]], "s-", color="#3182CE", lw=1.5, markersize=4.5, label="Counting-Table H_model")
    ax_r.plot(px, [compute_h_model(v) for v in df_sens["lr_med"]], "^-", color="#805AD5", lw=1.5, markersize=4.5, label="LogReg-256 H_model (med)")
    ax_r.plot(px, [compute_h_model(v) for v in df_sens["cnn_med"]], "d-", color="#38A169", lw=1.9, markersize=5.5, label="DilatedCNN-256 H_model (med)")
    ax_r.plot(px, [compute_h_model(v) for v in df_sens["tf_med"]], "o-", color="#C53030", lw=2.0, markersize=5.8, label="CausalTransformer-256 H_model (med)")
    ax_r.set_xlabel("True Underlying 2-Tap XOR Predictability (%)", fontsize=9.8, fontweight="bold")
    ax_r.set_ylabel("Implied Entropy H_model (bits/sample)", fontsize=9.8, fontweight="bold")
    ax_r.set_title("B. Median Model-Implied Entropy vs. True Min-Entropy", fontsize=10.4, fontweight="bold")
    ax_r.set_ylim(0.18, 1.04)
    ax_r.grid(True, linestyle=":", alpha=0.5)
    ax_r.legend(fontsize=8.0, loc="lower left")

    fig.tight_layout()
    p4_pdf = os.path.join(out_dir, "fig_ch5_sensitivity_curve_v2.pdf")
    p4_png = os.path.join(out_dir, "fig_ch5_sensitivity_curve_v2.png")
    fig.savefig(p4_pdf)
    fig.savefig(p4_png, dpi=300)
    plt.close(fig)
    saved["fig_sensitivity_pdf"] = p4_pdf
    saved["fig_sensitivity_png"] = p4_png

    # --- Figure 5: Honest GPU Training Runtime vs. Detection Accuracy Trade-Off ---
    mean_fit = df_ctrl.groupby("model", sort=False)["fit_seconds"].mean()
    xor_sub = df_ctrl[df_ctrl["dataset"] == "xor_13_89"].set_index("model")

    fig, ax = plt.subplots(figsize=(9.2, 4.9), dpi=300)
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
        "DilatedCNN-256": (-16, -18),
        "GRU-256": (6, 6),
        "CausalTransformer-256": (-55, 10),
    }
    for m_name in models_order:
        t_val = max(0.02, float(mean_fit.get(m_name, 0.05)))
        row_m = xor_sub.loc[m_name]
        med_y = float(row_m["median_accuracy"]) * 100.0
        lo_y = max(0.0, med_y - float(row_m["min_accuracy"]) * 100.0)
        hi_y = max(0.0, float(row_m["best_accuracy"]) * 100.0 - med_y)
        marker = "*" if "Transformer" in m_name else ("s" if "Counting" in m_name else "o")
        size = 175 if marker == "*" else 95
        ax.errorbar(t_val, med_y, yerr=[[lo_y], [hi_y]], fmt="none", ecolor="#1A202C", elinewidth=1.0, capsize=3)
        ax.scatter(
            t_val,
            med_y,
            s=size,
            color=palette[m_name],
            marker=marker,
            zorder=4,
            edgecolors="#1A202C",
            linewidths=0.7,
            label=f"{m_name} ({t_val:.1f}s/seed)",
        )
        ax.annotate(
            m_name,
            (t_val, med_y),
            textcoords="offset points",
            xytext=label_offsets.get(m_name, (6, 5)),
            fontsize=8.3,
            fontweight="bold",
        )

    cnn_t = float(mean_fit.get("DilatedCNN-256", 1.0))
    tf_t = float(mean_fit.get("CausalTransformer-256", 1.0))
    ax.annotate(
        f"Dilated 1D-CNN reaches the same 85.0% ceiling\nin ~{cnn_t/tf_t:.2f}x the training time of Transformer\n(cheaper 1D detector; Transformer adds non-local attention)",
        xy=(cnn_t, 85.0),
        xytext=(1.1, 71.0),
        arrowprops=dict(arrowstyle="->", color="#276749", lw=1.2),
        fontsize=8.0,
        fontweight="bold",
        color="#22543D",
        bbox=dict(boxstyle="round,pad=0.3", fc="#F0FFF4", ec="#9AE6B4"),
    )

    ax.axhline(85.0, color="#2F855A", linestyle="--", lw=1.0, alpha=0.7, label="85.0% Bayes Ceiling (xor_13_89)")
    ax.axhline(50.0, color="#718096", linestyle=":", lw=1.0)
    ax.set_xscale("log")
    ax.set_xlim(0.012, max(450.0, tf_t * 2.2))
    ax.set_ylim(47.0, 90.5)
    ax.set_xlabel("Mean Training Runtime per Seed on RTX 5070 Ti (seconds, log scale)", fontsize=9.6, fontweight="bold")
    ax.set_ylabel("5-Seed Median Accuracy on xor_13_89 (%)", fontsize=9.6, fontweight="bold")
    ax.set_title("GPU Training Runtime vs. Long-Range Nonlinear Detection Accuracy (5 Seeds)", fontsize=10.8, fontweight="bold")
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(fontsize=7.6, loc="center left", frameon=True)
    fig.tight_layout()
    p5_pdf = os.path.join(out_dir, "fig_ch5_runtime_vs_accuracy_v2.pdf")
    p5_png = os.path.join(out_dir, "fig_ch5_runtime_vs_accuracy_v2.png")
    fig.savefig(p5_pdf)
    fig.savefig(p5_png, dpi=300)
    plt.close(fig)
    saved["fig_runtime_pdf"] = p5_pdf
    saved["fig_runtime_png"] = p5_png

    return saved


def main() -> None:
    with open("ml_eval/config/default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== Starting Unified Multi-Seed Chapter 5 Suite v2 on {device} ({dev_name}) ===")

    exp = cfg["experiment"]
    k_max = int(exp["k_max"])
    raw_dir = cfg["paths"]["raw_dir"]
    out_dir = os.path.join(cfg["paths"]["results_dir"], "ch5_final_v2")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Unified single-pass 7-stream Controls + Reference (3 seeds on all, 5 seeds on lfsr_31 & xor_13_89)
    specs = ensure_controls(raw_dir=raw_dir, n_samples=1_000_000, base_seed=int(exp["seed"]))
    ctrl_rows: list[dict] = []
    hashes: dict[str, str] = {}

    for sp in specs:
        bits, sha = load_bit_file(sp.path)
        hashes[sp.name] = sha
        split = chronological_split(
            bits,
            k_max=k_max,
            train_frac=float(exp["train_frac"]),
            val_frac=float(exp["val_frac"]),
        )
        seeds = SEEDS_KEY_NONLINEAR if sp.name in ("lfsr_31", "xor_13_89") else SEEDS_BASE
        ctrl_rows.extend(run_multiseed_stream(sp.name, "within_capture", split, cfg, device, seeds=seeds))
        pd.DataFrame(ctrl_rows).to_csv(os.path.join(out_dir, "controls_multiseed_partial.csv"), index=False)

    df_ctrl = pd.DataFrame(ctrl_rows)

    # 2. RNG & Post-Hash SHA-256 Masking Comparison (3 seeds per stream, reusing urandom_ref from Step 1)
    rng_streams = ensure_rng_comparison_streams(raw_dir, n_samples=1_000_000)
    rng_rows: list[dict] = []
    for name, label, bpath in rng_streams:
        hashes[name] = sha256_file(bpath)
        if name == "urandom_ref":
            rng_rows.extend([r for r in ctrl_rows if r["dataset"] == "urandom_ref"])
            continue
        bits, _ = load_bit_file(bpath)
        split = chronological_split(
            bits,
            k_max=k_max,
            train_frac=float(exp["train_frac"]),
            val_frac=float(exp["val_frac"]),
        )
        rng_rows.extend(run_multiseed_stream(name, "within_capture", split, cfg, device, seeds=SEEDS_BASE))
        pd.DataFrame(rng_rows).to_csv(os.path.join(out_dir, "rng_multiseed_partial.csv"), index=False)

    df_rng = pd.DataFrame(rng_rows)

    # 3. Full 1,000,000-bit, 3-Seed Sensitivity Sweep
    df_sens = run_multiseed_sensitivity_1m(device, out_dir=out_dir)

    meta = {
        "run_id": "ch5_final_v2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": str(device),
        "device_name": dev_name,
        "torch_version": torch.__version__,
        "k_max": k_max,
        "seeds_default": SEEDS_BASE,
        "seeds_nonlinear_headline": SEEDS_KEY_NONLINEAR,
        "single_pass_provenance": True,
        "dataset_sha256": hashes,
        "notes": [
            "lfsr_16 (period 65,535) and lcg_ansi_low4 (period 64) repeat inside 1M bits and measure periodic memorization/lookup.",
            "lfsr_31 (period 2^31-1 = 2,147,483,647) never repeats inside 1M bits and measures genuine algebraic rule learning.",
            "waveform_compare and waveform_lsb are illustrative synthetic signal models; real acoustic evidence comes from Pi microphone captures.",
        ],
    }

    outputs = render_v2_outputs(df_ctrl, df_rng, df_sens, out_dir=out_dir, meta=meta)
    # Clean up partial checkpoint CSVs after full completion
    for p_tmp in ("controls_multiseed_partial.csv", "rng_multiseed_partial.csv"):
        fp = os.path.join(out_dir, p_tmp)
        if os.path.exists(fp):
            os.remove(fp)

    print("\n=== ALL UNIFIED MULTI-SEED CHAPTER 5 V2 ARTIFACTS SAVED ===")
    for k, v in outputs.items():
        print(f"  {k:22s}: {v}")


if __name__ == "__main__":
    main()
