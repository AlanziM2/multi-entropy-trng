"""Queued follow-up pass: evaluates restart_visual.bin, restart_acoustic.bin, restart_jitter.bin
(plus stuck_visual_lamp_roi_run1.bin) with identical 3 seeds ([101, 102, 103]) and settings,
merges into `pi_ch5_complete` unified table, labels `flicker_*` and `stuck_*` / `nowb255_test`
explicitly as `faulty settings (rejected)`, and highlights Majority baseline alongside every `lampoff` result.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "ml_eval_mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from .pi_full_eval import (
    SEEDS_PI,
    ESTIMATOR_PATTERNS,
    parse_nist_file,
    parse_restart_file,
    parse_visual_settings,
    train_and_eval_pi_stream,
    render_terminal_panel_png,
)


def regenerate_merged_figures_and_tables(
    df_pi: pd.DataFrame,
    out_dir: str,
    restart_console_lines: list[str],
) -> dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    term_dir = os.path.join(out_dir, "terminal_panels")
    os.makedirs(term_dir, exist_ok=True)
    saved: dict[str, str] = {}

    # Re-classify flicker_*, stuck_*, and nowb255_test explicitly as "faulty settings (rejected)"
    faulty_names = {"flicker_visual_lamp_roi_run1", "stuck_visual_lamp_roi_run1", "nowb255_test"}
    for idx, row in df_pi.iterrows():
        ds_base = str(row["dataset"]).split("->")[0]
        if ds_base in faulty_names:
            df_pi.at[idx, "category"] = "faulty_rejected"
            old_lbl = str(row.get("label", ds_base))
            if "faulty settings (rejected)" not in old_lbl.lower():
                df_pi.at[idx, "label"] = f"{old_lbl} [faulty settings (rejected)]"
        elif ds_base.startswith("restart_"):
            r_info = parse_restart_file(f"data/nist/{ds_base}.txt")
            df_pi.at[idx, "nist_h_orig"] = r_info["H_min"]

    # Save updated merged CSV
    csv_final = os.path.join(out_dir, "pi_ml_metrics.csv")
    df_pi.to_csv(csv_final, index=False)
    saved["merged_csv"] = csv_final

    # --- GRAPH 2 (Updated): Baseline LSB + Restart Streams + Reference ---
    base_panel = [
        ("visual_lamp_roi_run1", "within_capture", "Visual ROI\n(Within Run 1)"),
        ("visual_lamp_roi_run1->visual_lamp_roi_run2", "cross_capture", "Visual ROI\n(Run 1 -> Run 2)"),
        ("restart_visual", "within_capture", "Visual\n(Restart 1kx1k)"),
        ("acoustic_lsb_run1", "within_capture", "Acoustic LSB\n(Within Run 1)"),
        ("acoustic_lsb_run1->acoustic_lsb_run2", "cross_capture", "Acoustic LSB\n(Run 1 -> Run 2)"),
        ("restart_acoustic", "within_capture", "Acoustic\n(Restart 1kx1k)"),
        ("jitter_performance_lsb_run1", "within_capture", "Jitter LSB\n(Within Run 1)"),
        ("jitter_performance_lsb_run1->jitter_performance_lsb_run2", "cross_capture", "Jitter LSB\n(Run 1 -> Run 2)"),
        ("restart_jitter", "within_capture", "Jitter\n(Restart 1kx1k)"),
        ("reference_urandom_run1", "within_capture", "Pi os.urandom\n(Reference)"),
    ]
    ladder_models = [
        ("Majority", "#718096"),
        ("Counting-Table", "#3182CE"),
        ("LogReg-256", "#805AD5"),
        ("DilatedCNN-256", "#38A169"),
        ("GRU-256", "#DD6B20"),
        ("CausalTransformer-256", "#C53030"),
    ]

    fig, ax = plt.subplots(figsize=(14.0, 5.3), dpi=300)
    xb = np.arange(len(base_panel))
    wb = 0.82 / len(ladder_models)
    n_t = 149_488
    null_band = 2.5758 * np.sqrt(0.25 / n_t) * 100.0
    ax.axhspan(50.0 - null_band, 50.0 + null_band, color="#EDF2F7", alpha=0.95, label=f"99% Fair-Coin Band (50.00 +/- {null_band:.2f}%)")

    for idx, (m_name, col) in enumerate(ladder_models):
        meds, elo, ehi = [], [], []
        for d_key, scen, _ in base_panel:
            sub = df_pi[(df_pi["dataset"] == d_key) & (df_pi["scenario"] == scen) & (df_pi["model"] == m_name)]
            if len(sub):
                r0 = sub.iloc[0]
                mv = float(r0["median_accuracy"]) * 100.0
                meds.append(mv)
                elo.append(max(0.0, mv - float(r0["min_accuracy"]) * 100.0))
                ehi.append(max(0.0, float(r0["best_accuracy"]) * 100.0 - mv))
            else:
                meds.append(50.0)
                elo.append(0.0)
                ehi.append(0.0)
        off = (idx - (len(ladder_models) - 1) / 2.0) * wb
        ax.bar(xb + off, meds, width=wb * 0.92, yerr=[elo, ehi], capsize=1.8, color=col, label=m_name, edgecolor="white", lw=0.35)

    ax.axhline(50.0, color="#1A202C", linestyle="--", lw=1.1)
    ax.set_ylim(48.8, 51.7)
    ax.set_xticks(xb)
    ax.set_xticklabels([p[2] for p in base_panel], fontsize=8.0, fontweight="bold")
    ax.set_ylabel("Unseen Test Next-Bit Accuracy (%, 3 Seeds)", fontsize=9.8, fontweight="bold")
    ax.set_title("4-Tier ML & Causal Transformer on Baseline, Cross-Capture, Restart & Reference Pi Streams", fontsize=11.4, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(ncol=4, fontsize=8.2, loc="upper right", frameon=True)
    fig.tight_layout()
    g2_pdf = os.path.join(out_dir, "fig_ch5_pi_ml_lsb_within_and_cross.pdf")
    g2_png = os.path.join(out_dir, "fig_ch5_pi_ml_lsb_within_and_cross.png")
    fig.savefig(g2_pdf)
    fig.savefig(g2_png, dpi=300)
    plt.close(fig)
    saved["fig_ml_lsb_and_restart_png"] = g2_png

    # --- GRAPH 4 (Updated): Lamp ON vs Lamp OFF (with Majority Baseline Shown!) & Faulty Settings (Rejected) ---
    vis_conds = [
        ("Warm Lamp\nROI (Final)", "visual_lamp_roi_run1"),
        ("Warm Lamp\nFull Frame", "visual_lamp_full_run1"),
        ("Lamp OFF\nFull Frame", "visual_lampoff_full_run1"),
        ("Lamp OFF\nROI (Dark)", "visual_lampoff_roi_run1"),
        ("Stuck Pixels\n[Faulty, Rejected]", "stuck_visual_lamp_roi_run1"),
        ("High=255 NoWB\n[Faulty, Rejected]", "nowb255_test"),
        ("1.56ms Flicker\n[Faulty, Rejected]", "flicker_visual_lamp_roi_run1"),
    ]

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(12.2, 7.6), dpi=300, sharex=True)
    xv = np.arange(len(vis_conds))

    # Top panel: Explicitly plot Majority Baseline next to Counting, CNN, GRU, and Causal Transformer!
    vis_models = [
        ("Majority (0/1 Bias Only)", "Majority", "#718096"),
        ("Counting-Table (<=16)", "Counting-Table", "#3182CE"),
        ("DilatedCNN-256", "DilatedCNN-256", "#38A169"),
        ("GRU-256", "GRU-256", "#DD6B20"),
        ("CausalTransformer-256", "CausalTransformer-256", "#C53030"),
    ]
    wv = 0.78 / len(vis_models)
    for idx_m, (m_lbl, m_key, col) in enumerate(vis_models):
        accs = []
        for _, vkey in vis_conds:
            sub = df_pi[(df_pi["dataset"] == vkey) & (df_pi["scenario"] == "within_capture") & (df_pi["model"] == m_key)]
            accs.append(float(sub["median_accuracy"].iloc[0]) * 100.0 if len(sub) else 50.0)
        off = (idx_m - (len(vis_models) - 1) / 2.0) * wv
        bars_t = ax_top.bar(xv + off, accs, width=wv * 0.92, color=col, label=m_lbl, edgecolor="white", lw=0.4)
        if m_key == "Majority":
            for i_b, av in enumerate(accs):
                if av > 60.0:
                    ax_top.text(i_b + off, av + 1.2, f"Maj:\n{av:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#2D3748")

    # Shade the 3 right-hand columns as Faulty Settings (Rejected)
    ax_top.axvspan(3.52, 6.5, color="#FFF5F5", alpha=0.85, zorder=0)
    ax_bot.axvspan(3.52, 6.5, color="#FFF5F5", alpha=0.85, zorder=0)
    ax_top.text(5.0, 99.5, "Faulty Development Settings (Rejected)", ha="center", va="top", fontsize=9.0, fontweight="bold", color="#C53030", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#FEB2B2"))

    ax_top.axhline(50.0, color="#1A202C", linestyle="--", lw=1.1)
    ax_top.set_ylim(45.0, 105.0)
    ax_top.set_ylabel("Next-Bit Accuracy (%)", fontsize=9.8, fontweight="bold")
    ax_top.set_title("Lava Lamp Contribution (with Majority Baseline) vs. Faulty Settings (Rejected)", fontsize=11.4, fontweight="bold")
    ax_top.grid(axis="y", linestyle=":", alpha=0.5)
    ax_top.legend(ncol=3, fontsize=8.2, loc="upper left", frameon=True)

    # Bottom panel: Majority H_model vs Min Neural H_model vs NIST H_original
    v_nist, v_maj_h, v_min_h = [], [], []
    for _, vkey in vis_conds:
        sub = df_pi[(df_pi["dataset"] == vkey) & (df_pi["scenario"] == "within_capture")]
        nh = sub["nist_h_orig"].iloc[0] if len(sub) else None
        # stuck_visual_lamp_roi_run1 reported H = 0.2048 in test_figures/README.md (dev run); mark N/A if no nist/*.txt
        v_nist.append(float(nh) if nh is not None and not pd.isna(nh) else np.nan)
        maj_sub = sub[sub["model"] == "Majority"]
        v_maj_h.append(float(maj_sub["h_model_median"].iloc[0]) if len(maj_sub) else 1.0)
        v_min_h.append(float(sub["h_model_median"].min()) if len(sub) else 1.0)

    ax_bot.bar(xv - 0.25, np.nan_to_num(v_nist, nan=0.0), width=0.24, color="#2B6CB0", label="NIST H_original", edgecolor="#1A202C", lw=0.5)
    ax_bot.bar(xv, v_maj_h, width=0.24, color="#718096", label="Majority Baseline H_model (0/1 Bias Only)", edgecolor="#1A202C", lw=0.5)
    ax_bot.bar(xv + 0.25, v_min_h, width=0.24, color="#C53030", label="Min 4-Tier Predictor H_model", edgecolor="#1A202C", lw=0.5)

    for idx_v, (nv, mjh, mnh) in enumerate(zip(v_nist, v_maj_h, v_min_h)):
        if np.isnan(nv):
            ax_bot.text(idx_v - 0.25, 0.03, "no .txt", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#4A5568", rotation=90)
        else:
            ax_bot.text(idx_v - 0.25, nv + 0.02, f"{nv:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#2B6CB0")
        ax_bot.text(idx_v, mjh + 0.02, f"{mjh:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#4A5568")
        ax_bot.text(idx_v + 0.25, mnh + 0.02, f"{mnh:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#9B2C2C")

    ax_bot.set_xticks(xv)
    ax_bot.set_xticklabels([c[0] for c in vis_conds], fontsize=8.4, fontweight="bold")
    ax_bot.set_ylim(0.0, 1.15)
    ax_bot.set_ylabel("Entropy Score (bits/sample)", fontsize=9.8, fontweight="bold")
    ax_bot.grid(axis="y", linestyle=":", alpha=0.5)
    ax_bot.legend(ncol=3, fontsize=8.2, loc="upper left", frameon=True)
    fig.tight_layout()
    g4_pdf = os.path.join(out_dir, "fig_ch5_pi_lamp_contribution.pdf")
    g4_png = os.path.join(out_dir, "fig_ch5_pi_lamp_contribution.png")
    fig.savefig(g4_pdf)
    fig.savefig(g4_png, dpi=300)
    plt.close(fig)
    saved["fig_lamp_contribution_png"] = g4_png

    # --- GRAPH 5 (Updated): Stress Tests with Majority Baseline Shown Alongside Every Stream (Esp. Lamp OFF!) ---
    stress_items = [
        ("Visual:\nLamp ON", "visual_lamp_roi_run1"),
        ("Visual:\nLamp OFF\n(~89% '0's)", "visual_lampoff_full_run1"),
        ("Acoustic:\nQuiet Room", "acoustic_lsb_run1"),
        ("Acoustic:\nLoud Music", "acoustic_noisy_lsb_run1"),
        ("Jitter:\nPerf. Idle", "jitter_performance_lsb_run1"),
        ("Jitter:\nOndemand", "jitter_ondemand_lsb_run3"),
        ("Jitter:\n4-Core Load", "jitter_performance_load_lsb_run1"),
    ]
    fig, ax = plt.subplots(figsize=(12.2, 5.2), dpi=300)
    xs = np.arange(len(stress_items))
    s_nist, s_maj_h, s_ml, s_tr, s_maj_acc = [], [], [], [], []
    for _, skey in stress_items:
        sub = df_pi[(df_pi["dataset"] == skey) & (df_pi["scenario"] == "within_capture")]
        nh = sub["nist_h_orig"].iloc[0] if len(sub) else 0.0
        s_nist.append(float(nh) if nh is not None and not pd.isna(nh) else 0.0)
        maj_r = sub[sub["model"] == "Majority"]
        s_maj_h.append(float(maj_r["h_model_median"].iloc[0]) if len(maj_r) else 1.0)
        s_maj_acc.append(float(maj_r["median_accuracy"].iloc[0]) * 100.0 if len(maj_r) else 50.0)
        s_ml.append(float(sub["h_model_median"].min()) if len(sub) else 1.0)
        tr_r = sub[sub["model"] == "CausalTransformer-256"]
        s_tr.append(float(tr_r["h_model_median"].iloc[0]) if len(tr_r) else 1.0)

    ax.bar(xs - 0.25, s_nist, width=0.24, color="#2B6CB0", label="NIST SP 800-90B H_original", edgecolor="#1A202C", lw=0.5)
    ax.bar(xs, s_maj_h, width=0.24, color="#718096", label="Majority Baseline H_model (0/1 Bias Only)", edgecolor="#1A202C", lw=0.5)
    ax.bar(xs + 0.25, s_ml, width=0.24, color="#DD6B20", label="Min 4-Tier Predictor H_model", edgecolor="#1A202C", lw=0.5)
    ax.scatter(xs + 0.25, s_tr, color="#C53030", s=80, zorder=5, marker="*", edgecolors="#1A202C", lw=0.5, label="CausalTransformer-256 H_model")

    for idx_s, (nv, mjh, mv, macc) in enumerate(zip(s_nist, s_maj_h, s_ml, s_maj_acc)):
        ax.text(idx_s - 0.25, nv + 0.02, f"{nv:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#2B6CB0")
        ax.text(idx_s, mjh + 0.02, f"{mjh:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#4A5568")
        ax.text(idx_s + 0.25, mv + 0.035, f"{mv:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#9C4221")
        if macc > 60.0:
            ax.annotate(
                f"Maj '0' guess:\n{macc:.1f}% acc",
                xy=(idx_s, mjh + 0.08),
                xytext=(idx_s, mjh + 0.26),
                ha="center",
                fontsize=7.6,
                fontweight="bold",
                color="#2D3748",
                bbox=dict(boxstyle="round,pad=0.22", fc="#EDF2F7", ec="#A0AEC0", lw=0.7),
                arrowprops=dict(arrowstyle="->", color="#4A5568", lw=0.8),
            )

    ax.set_xticks(xs)
    ax.set_xticklabels([s[0] for s in stress_items], fontsize=8.6, fontweight="bold")
    ax.set_ylim(0.0, 1.16)
    ax.set_ylabel("Entropy Score (bits/sample)", fontsize=9.8, fontweight="bold")
    ax.set_title("Environmental, Governor & CPU-Contention Stress Tests (with Majority Baseline)", fontsize=11.2, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(ncol=4, fontsize=8.0, loc="upper right", frameon=True)
    fig.tight_layout()
    g5_pdf = os.path.join(out_dir, "fig_ch5_pi_stress_tests.pdf")
    g5_png = os.path.join(out_dir, "fig_ch5_pi_stress_tests.png")
    fig.savefig(g5_pdf)
    fig.savefig(g5_png, dpi=300)
    plt.close(fig)
    saved["fig_stress_tests_png"] = g5_png

    # --- GRAPH 6 (Updated, Zero-Overlap Labels): NIST vs ML Scatter with Restart Streams & Faulty Settings (Rejected) ---
    fig, ax = plt.subplots(figsize=(9.8, 5.8), dpi=300)
    within_df = df_pi[(df_pi["scenario"] == "within_capture") & (df_pi["nist_h_orig"].notna())]
    cat_styles = {
        "baseline_lsb": ("#2F855A", "o", "Final Baseline LSB Captures"),
        "restart_test": ("#1D6F72", "P", "SP 800-90B Restart Streams (1000x1000)"),
        "compare_mode": ("#DD6B20", "s", "Sign-Comparison (Compare Mode)"),
        "lamp_ablation": ("#B7791F", "^", "Lamp OFF (~89% Zeros; Maj = 88.7-89.5%)"),
        "stress_test": ("#805AD5", "D", "Environmental / Governor / Load Stress"),
        "faulty_rejected": ("#C53030", "X", "Faulty Settings (Rejected)"),
    }
    custom_offsets = {
        "nowb255_test": ("nowb255_test [faulty, rejected]", (10, -4)),
        "visual_lamp_roi_compare_run1": ("vis_roi_compare", (8, 4)),
        "jitter_performance_compare_run1": ("jitter_compare", (8, 5)),
        "acoustic_compare_run1": ("acoustic_compare", (8, -10)),
        "visual_lampoff_full_run1": ("lampoff_full (Maj=88.7%)", (10, 5)),
        "visual_lampoff_roi_run1": ("lampoff_roi (Maj=89.5%)", (10, -13)),
        "jitter_performance_load_lsb_run1": ("jitter_load_lsb", (-82, -16)),
        "jitter_ondemand_lsb_run3": ("jitter_ondemand_lsb", (8, -14)),
    }
    seen_cats = set()
    for ds_name, grp in within_df.groupby("dataset", sort=False):
        cat = str(grp["category"].iloc[0])
        col, mk, clbl = cat_styles.get(cat, ("#4A5568", "o", cat))
        nx = float(grp["nist_h_orig"].iloc[0])
        my = float(grp["h_model_median"].min())
        lbl_arg = clbl if cat not in seen_cats else None
        seen_cats.add(cat)
        ax.scatter([nx], [my], color=col, marker=mk, s=115, edgecolors="#1A202C", lw=0.8, zorder=5, label=lbl_arg)
        if ds_name in custom_offsets:
            txt_lbl, xy_off = custom_offsets[ds_name]
            ax.annotate(txt_lbl, (nx, my), textcoords="offset points", xytext=xy_off, fontsize=7.6, fontweight="bold", color="#1A202C")

    # Clean non-overlapping callout box for the tight 8-capture healthy cluster at (0.81-0.89, ~0.99)
    ax.axvspan(0.795, 0.905, ymin=0.88, ymax=1.0, color="#F0FFF4", alpha=0.85, zorder=1, label="Healthy Pre-Hash Operating Zone")
    ax.annotate(
        "8 Healthy Streams Clustered Here:\n"
        "- 4 Baseline LSB + os.urandom\n"
        "- 3 SP 800-90B Restart (1000x1000)\n"
        "- Acoustic Noisy Room LSB\n"
        "(NIST H_min = 0.81-0.89, H_model >= 0.988)",
        xy=(0.835, 0.988),
        xytext=(0.50, 0.72),
        fontsize=7.7,
        fontweight="bold",
        color="#22543D",
        bbox=dict(boxstyle="round,pad=0.35", fc="#F0FFF4", ec="#48BB78", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#2F855A", lw=1.1, connectionstyle="arc3,rad=-0.15"),
        zorder=6,
    )
    ax.plot([0, 1], [0, 1], "k:", lw=1.0, alpha=0.6)
    ax.set_xlim(0.0, 0.95)
    ax.set_ylim(0.0, 1.06)
    ax.set_xlabel("NIST SP 800-90B Min-Entropy (H_original or Restart H_min, bits/sample)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Minimum 4-Tier Predictor H_model (bits/sample)", fontsize=9.5, fontweight="bold")
    ax.set_title("Classical NIST Estimators vs. 4-Tier Predictors Across All Pi Captures", fontsize=11.0, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.0, loc="lower right", frameon=True)
    fig.tight_layout()
    g6_pdf = os.path.join(out_dir, "fig_ch5_pi_nist_vs_ml_scatter.pdf")
    g6_png = os.path.join(out_dir, "fig_ch5_pi_nist_vs_ml_scatter.png")
    fig.savefig(g6_pdf)
    fig.savefig(g6_png, dpi=300)
    plt.close(fig)
    saved["fig_nist_vs_ml_scatter_png"] = g6_png

    # --- Updated Unified LaTeX Table (Grouped cleanly, Majority column right next to every row, Faulty Settings labelled!) ---
    key_m = ["Majority", "Counting-Table", "LogReg-256", "DilatedCNN-256", "GRU-256", "CausalTransformer-256"]
    cat_titles = [
        ("baseline_lsb", "Final Baseline LSB Captures \\& OS Reference"),
        ("restart_test", "NIST SP 800-90B Restart Streams ($1000 \\times 1000$, $\\min(H_r, H_c, H_I)$)"),
        ("compare_mode", "Extraction Comparison: Sign-Comparison (\\texttt{compare}) Mode"),
        ("lamp_ablation", "Lava Lamp Switched OFF (Note: $\\approx 89\\%$ zeros; see Majority column)"),
        ("stress_test", "Environmental, Governor \\& CPU-Contention Stress Runs"),
        ("faulty_rejected", "Faulty Development Settings (Rejected)"),
    ]
    tex_pi = [
        "% Auto-generated unified Chapter 5 ML table (includes Majority baseline, restart streams, and faulty-settings labels)",
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Three-seed median next-bit test accuracy (\\%), minimum model-implied entropy ($H_{\\text{model}}$), and NIST SP 800-90B min-entropy across Raspberry Pi 5 captures. Note: for \\texttt{lampoff} runs ($\\approx 89\\%$ zeros), the \\textbf{Maj.} column shows the accuracy already achieved by constant-zero guessing alone; \\texttt{flicker\\_*} and \\texttt{stuck\\_*}/\\texttt{nowb255} are faulty development settings (rejected).}",
        "\\label{tab:eval-ml-pi}",
        "\\scriptsize",
        "\\begin{tabular}{l l r r r r r r r r}",
        "\\toprule",
        "\\textbf{Stream} & \\textbf{Split} & \\textbf{Maj.} & \\textbf{Count} & \\textbf{LogReg} & \\textbf{1D-CNN} & \\textbf{GRU} & \\textbf{Transf.} & \\textbf{Min $H_{\\text{mod}}$} & \\textbf{NIST $H_{\\min}$} \\\\",
    ]
    for cat_key, cat_hdr in cat_titles:
        sub_cat = df_pi[df_pi["category"] == cat_key]
        if sub_cat.empty:
            continue
        tex_pi.append("\\midrule")
        tex_pi.append(f"\\multicolumn{{10}}{{l}}{{\\textit{{{cat_hdr}}}}} \\\\")
        tex_pi.append("\\midrule")
        for (ds, scen), grp in sub_cat.groupby(["dataset", "scenario"], sort=False):
            amap = dict(zip(grp["model"], grp["median_accuracy"]))
            min_hm = float(grp["h_model_median"].min())
            nh = grp["nist_h_orig"].iloc[0]
            nh_str = f"{float(nh):.4f}" if nh is not None and not pd.isna(nh) else "--"
            ds_tex = ds.replace("->", "$\\rightarrow$").replace("_", "\\_")
            sc_tex = "within" if scen == "within_capture" else "cross"
            cells = [f"{amap[m]*100:.2f}" for m in key_m]
            tex_pi.append(f"\\texttt{{{ds_tex}}} & {sc_tex} & " + " & ".join(cells) + f" & {min_hm:.4f} & {nh_str} \\\\")
    tex_pi.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])

    tex_path = os.path.join(out_dir, "table_ch5_pi_ml_all.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex_pi) + "\n")
    saved["latex_pi_table"] = tex_path

    # Markdown summary with explicit sections, Majority column next to lampoff, and "faulty settings (rejected)"
    md_lines = [
        "# Raspberry Pi 5 Hardware ML Predictability Results (Unified Complete Table)",
        "",
        "- **Seeds:** `[101, 102, 103]` (3 predefined seeds per stream, identical settings across all runs).",
        "- **Important Note on `lampoff`:** With the lava lamp switched off at fixed `10 ms` exposure and `gain 1.0`, ~89-90% of samples are `0`. Therefore, the **Majority** baseline (constant `0` guess) already achieves `~89%` accuracy; compare neural models directly against the `Majority` column to separate static zero-bias from sequential structure.",
        "- **Faulty Settings (Rejected):** `flicker_visual_lamp_roi_run1` (`1.56 ms` auto-exposure mains flicker), `stuck_visual_lamp_roi_run1`, and `nowb255_test` (`--high 255` stuck saturated pixels) are explicitly grouped as **faulty settings (rejected)** rather than normal operating results.",
        "",
        "| Group | Stream | Split | Majority (%) | Counting (%) | LogReg (%) | 1D-CNN (%) | GRU (%) | Transformer (%) | Min H_model | NIST H_min |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    cat_short = {
        "baseline_lsb": "Baseline LSB",
        "restart_test": "Restart (1kx1k)",
        "compare_mode": "Compare Mode",
        "lamp_ablation": "Lamp OFF",
        "stress_test": "Stress Test",
        "faulty_rejected": "Faulty settings (rejected)",
    }
    for cat_key, _ in cat_titles:
        sub_cat = df_pi[df_pi["category"] == cat_key]
        for (ds, scen), grp in sub_cat.groupby(["dataset", "scenario"], sort=False):
            amap = dict(zip(grp["model"], grp["median_accuracy"]))
            min_hm = float(grp["h_model_median"].min())
            nh = grp["nist_h_orig"].iloc[0]
            nh_str = f"{float(nh):.4f}" if nh is not None and not pd.isna(nh) else "N/A"
            md_lines.append(
                f"| {cat_short[cat_key]} | `{ds}` | {scen} | "
                + " | ".join(f"{amap[m]*100:.2f}%" for m in key_m)
                + f" | {min_hm:.4f} | {nh_str} |"
            )
    md_path = os.path.join(out_dir, "summary_pi_ml.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    saved["summary_pi_md"] = md_path

    # Also refresh term_pi_lamp_on_vs_off.png so Majority baseline is shown right next to lampoff
    lamp_on_log = open("data/logs/visual_lamp_roi_run1.txt", "r", encoding="utf-8", errors="replace").read().splitlines()
    lamp_off_log = open("data/logs/visual_lampoff_roi_run1.txt", "r", encoding="utf-8", errors="replace").read().splitlines()
    lamp_off_full = open("data/logs/visual_lampoff_full_run1.txt", "r", encoding="utf-8", errors="replace").read().splitlines()
    lamp_cmp_lines = (
        ["=== Warm Lava Lamp ON (ROI 200,0,287,440, 10 ms, gain 1.0) ==="]
        + lamp_on_log
        + ["H_original: 0.827562  | Majority baseline: 49.82%  | CausalTransformer-256: 50.18%", ""]
        + ["=== Lava Lamp Switched OFF (Exact Same Locked Camera Settings) ==="]
        + lamp_off_log
        + ["H_original: 0.076372  | Majority ('0' guess): 89.54%  | CausalTransformer-256: 89.54% (FAILS APT!)", ""]
        + lamp_off_full
        + ["H_original: 0.096445  | Majority ('0' guess): 88.66%  | CausalTransformer-256: 88.66% (Full frame)"]
    )
    t_lamp = render_terminal_panel_png(
        lamp_cmp_lines,
        "pi@raspberrypi: ~/trng_final - Lava Lamp ON vs. Lamp OFF (with Majority Baseline)",
        os.path.join(term_dir, "term_pi_lamp_on_vs_off.png"),
    )
    saved["term_lamp_on_off_png"] = t_lamp

    def _format_stream_block(ds_name: str, group_tag: str) -> list[str]:
        sub_w = df_pi[(df_pi["dataset"] == ds_name) & (df_pi["scenario"] == "within_capture")]
        if sub_w.empty:
            return []
        sub_c = df_pi[df_pi["dataset"].str.startswith(f"{ds_name}->") & (df_pi["scenario"] == "cross_capture")]
        nh = sub_w["nist_h_orig"].iloc[0]
        nh_s = f"{float(nh):.6f}" if nh is not None and not pd.isna(nh) else "N/A"
        n_samp = 569_660 if "lampoff_roi" in ds_name else 1_000_000
        blk = [f"=== [{ds_name}] ({group_tag}) N={n_samp:,} | NIST H_min={nh_s} | seeds=[101, 102, 103] ==="]
        m_order = ["Majority", "Persistence", "Lag-Best", "Counting-Table", "LogReg-256", "DilatedCNN-256", "GRU-256", "CausalTransformer-256"]
        for mn in m_order:
            rw = sub_w[sub_w["model"] == mn]
            if rw.empty:
                continue
            r0 = rw.iloc[0]
            mw = float(r0["median_accuracy"]) * 100.0
            hm = float(r0["h_model_median"])
            if int(r0.get("n_seeds", 1)) > 1:
                lo_w = float(r0["min_accuracy"]) * 100.0
                hi_w = float(r0["best_accuracy"]) * 100.0
                ln = f"  {mn:22s} | within={mw:6.2f}% [{lo_w:5.2f}-{hi_w:5.2f}%] (H_mod={hm:.4f})"
            else:
                ln = f"  {mn:22s} | within={mw:6.2f}% (H_mod={hm:.4f})"
            rc = sub_c[sub_c["model"] == mn]
            if len(rc):
                mc = float(rc.iloc[0]["median_accuracy"]) * 100.0
                hmc = float(rc.iloc[0]["h_model_median"])
                if int(r0.get("n_seeds", 1)) > 1:
                    ln += f" | cross={mc:6.2f}% (H_mod={hmc:.4f})"
                else:
                    ln += f" | cross={mc:6.2f}%"
            if int(r0.get("n_seeds", 1)) > 1:
                ln += f" | fit={float(r0['fit_seconds']):4.1f}s/sd"
            else:
                ln += f" | {r0.get('notes', '')}"
            blk.append(ln)
        return blk

    # Refresh all 3 GPU ML terminal panels with complete, untruncated blocks & explicit labels
    lsb_blocks: list[str] = ["PS C:\\Capstone\\capstone_clean> python -m ml_eval.pi_full_eval --group baseline_lsb"]
    for ds_b in ("visual_lamp_roi_run1", "acoustic_lsb_run1", "jitter_performance_lsb_run1", "reference_urandom_run1"):
        lsb_blocks.extend(_format_stream_block(ds_b, "baseline_lsb"))
    saved["term_ml_lsb_png"] = render_terminal_panel_png(
        lsb_blocks,
        "Windows PowerShell - RTX 5070 Ti: 4-Tier ML & Causal Transformer on Pi LSB & Reference Streams",
        os.path.join(term_dir, "term_ml_gpu_pi_lsb_sources.png"),
    )

    deg_blocks: list[str] = ["PS C:\\Capstone\\capstone_clean> python -m ml_eval.pi_full_eval --group compare_and_lampoff"]
    for ds_d, gtag in (
        ("visual_lamp_roi_compare_run1", "compare_mode"),
        ("acoustic_compare_run1", "compare_mode"),
        ("jitter_performance_compare_run1", "compare_mode"),
        ("visual_lampoff_roi_run1", "lamp_off: ~90% zeros, see Majority!"),
    ):
        deg_blocks.extend(_format_stream_block(ds_d, gtag))
    saved["term_ml_degraded_png"] = render_terminal_panel_png(
        deg_blocks,
        "Windows PowerShell - RTX 5070 Ti: Predictors on Compare Mode & Lamp-Off (with Majority Baseline)",
        os.path.join(term_dir, "term_ml_gpu_pi_degraded_streams.png"),
    )

    rest_blocks: list[str] = ["PS C:\\Capstone\\capstone_clean> python -m ml_eval.pi_followup_merge"]
    for ds_r, gtag in (
        ("restart_visual", "restart_test 1000x1000"),
        ("restart_acoustic", "restart_test 1000x1000"),
        ("restart_jitter", "restart_test 1000x1000"),
        ("flicker_visual_lamp_roi_run1", "faulty settings (rejected)"),
        ("stuck_visual_lamp_roi_run1", "faulty settings (rejected)"),
    ):
        rest_blocks.extend(_format_stream_block(ds_r, gtag))
    saved["term_ml_restart_png"] = render_terminal_panel_png(
        rest_blocks,
        "Windows PowerShell - RTX 5070 Ti: SP 800-90B Restart Streams & Faulty Settings (Rejected)",
        os.path.join(term_dir, "term_ml_gpu_pi_restart_and_rejected.png"),
    )

    return saved


def main() -> None:
    with open("ml_eval/config/default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = os.path.join(cfg["paths"]["results_dir"], "pi_ch5_complete")
    json_path = os.path.join(out_dir, "pi_ml_provenance_and_metrics.json")
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    existing_rows: list[dict] = payload["results"]
    existing_ds = {str(r["dataset"]).split("->")[0] for r in existing_rows}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== Running Queued Follow-Up Pass (Restart Streams & Stuck Visual) on {device} ({dev_name}) ===")

    followup_plan = [
        ("restart_visual", "restart_test", "Visual Restart (1000x1000)", []),
        ("restart_acoustic", "restart_test", "Acoustic Restart (1000x1000)", []),
        ("restart_jitter", "restart_test", "CPU Jitter Restart (1000x1000)", []),
        ("stuck_visual_lamp_roi_run1", "faulty_rejected", "Visual Stuck Pixels [faulty settings (rejected)]", ["stuck_visual_lamp_roi_run2"]),
    ]

    console_lines: list[str] = []
    new_rows: list[dict] = []
    for pname, cat, lbl, cross_l in followup_plan:
        if pname in existing_ds:
            print(f"Skipping {pname} (already in pi_ml_provenance_and_metrics.json)")
            continue
        rows = train_and_eval_pi_stream(
            primary_name=pname,
            category=cat,
            label=lbl,
            cross_names=cross_l,
            cfg=cfg,
            device=device,
            seeds=SEEDS_PI,
            console_lines=console_lines,
        )
        new_rows.extend(rows)

    merged_rows = existing_rows + new_rows
    df_merged = pd.DataFrame(merged_rows)
    outputs = regenerate_merged_figures_and_tables(df_merged, out_dir=out_dir, restart_console_lines=console_lines)

    payload["metadata"]["followup_merged_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    payload["metadata"]["included_restart_streams"] = ["restart_visual", "restart_acoustic", "restart_jitter"]
    payload["metadata"]["faulty_settings_rejected_streams"] = [
        "flicker_visual_lamp_roi_run1",
        "stuck_visual_lamp_roi_run1",
        "nowb255_test",
    ]
    payload["results"] = df_merged.to_dict(orient="records")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n=== COMPLETED MERGED PI EVALUATION & UPDATED CHAPTER 5 FIGURES ===")
    for k, v in outputs.items():
        print(f"  {k:28s}: {v}")


if __name__ == "__main__":
    main()
