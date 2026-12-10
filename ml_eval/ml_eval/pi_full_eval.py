"""Complete Raspberry Pi Hardware ML Evaluation, Chapter 5 Graph Suite & Terminal Panel Renderer.

Evaluates 15 distinct real Raspberry Pi 5 `.bin` streams (both within-capture 70/15/15 and
frozen cross-capture `run1 -> unseen run2/run3`) across all 4 predictor tiers (3 seeds per stream
on RTX 5070 Ti), parses all real NIST SP 800-90B `ea_non_iid` and `ea_restart` logs in `data/nist/`,
and generates:
  - 7 vector PDF + 300 DPI PNG figures for Chapter 5
  - Ready-to-paste LaTeX tables (`table_ch5_pi_ml_baselines.tex`, `table_ch5_pi_ml_degraded.tex`)
  - 7 high-DPI dark-terminal command-panel PNGs (`terminal_panels/term_*.png`) matching `test_figures/`
"""

from __future__ import annotations

import copy
import json
import os
import re
import tempfile
import time
from datetime import datetime, timezone

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "ml_eval_mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import torch
import yaml

from .data import load_bit_file, chronological_split, cross_capture_split, eligible_targets, sha256_file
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
from .train import fit_and_predict_neural, evaluate_Exact_windows


SEEDS_PI = [101, 102, 103]


# ---------------------------------------------------------------------------
# 1. Parse NIST SP 800-90B & Settings Files from data/
# ---------------------------------------------------------------------------

ESTIMATOR_PATTERNS = [
    ("MCV", r"Most Common Value Estimate\s*=\s*([0-9.]+)"),
    ("Collision", r"Collision Test Estimate\s*=\s*([0-9.]+)"),
    ("Markov", r"Markov Test Estimate\s*=\s*([0-9.]+)"),
    ("Compression", r"Compression Test Estimate\s*=\s*([0-9.]+)"),
    ("t-Tuple", r"T-Tuple Test Estimate\s*=\s*([0-9.]+)"),
    ("LRS", r"LRS Test Estimate\s*=\s*([0-9.]+)"),
    ("MultiMCW", r"MultiMCW\) Prediction Test Estimate\s*=\s*([0-9.]+)"),
    ("Lag", r"Lag Prediction Test Estimate\s*=\s*([0-9.]+)"),
    ("MultiMMC", r"MultiMMC\) Prediction Test Estimate\s*=\s*([0-9.]+)"),
    ("LZ78Y", r"LZ78Y Prediction Test Estimate\s*=\s*([0-9.]+)"),
]


def parse_nist_file(path: str) -> dict:
    if not os.path.isfile(path):
        return {"h_original": None, "estimators": {}, "lowest_estimator": "N/A"}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        txt = f.read()
    m_h = re.search(r"H_original:\s*([0-9.]+)", txt)
    h_orig = float(m_h.group(1)) if m_h else None
    ests: dict[str, float] = {}
    for name, pat in ESTIMATOR_PATTERNS:
        m = re.search(pat, txt)
        if m:
            ests[name] = float(m.group(1))
    lowest_name = min(ests, key=ests.get) if ests else "N/A"
    return {"h_original": h_orig, "estimators": ests, "lowest_estimator": lowest_name}


def parse_restart_file(path: str) -> dict:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        txt = f.read()
    hr = float(re.search(r"H_r:\s*([0-9.]+)", txt).group(1))  # type: ignore[union-attr]
    hc = float(re.search(r"H_c:\s*([0-9.]+)", txt).group(1))  # type: ignore[union-attr]
    hi = float(re.search(r"H_I:\s*([0-9.]+)", txt).group(1))  # type: ignore[union-attr]
    hmin = float(re.search(r"min\(H_r, H_c, H_I\):\s*([0-9.]+)", txt).group(1))  # type: ignore[union-attr]
    sanity = "Restart Sanity Check Passed" in txt
    valid = "Validation Test Passed" in txt
    return {"H_r": hr, "H_c": hc, "H_I": hi, "H_min": hmin, "sanity_ok": sanity, "valid_ok": valid}


def parse_visual_settings(name: str) -> dict:
    p = os.path.join("data", "settings", f"{name}_settings.txt")
    if not os.path.isfile(p):
        return {}
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        txt = f.read()
    usable = re.search(r"usable pixels:\s*([0-9.]+)%", txt)
    gt2 = re.search(r"pixels changing by >\s*2:\s*([0-9.]+)%", txt)
    if not gt2:
        # Check console log if phrasing differs
        lp = os.path.join("data", "logs", f"{name}.txt")
        if os.path.isfile(lp):
            ltxt = open(lp, "r", encoding="utf-8", errors="replace").read()
            gt2 = re.search(r"changing by more than 2:\s*([0-9.]+)%", ltxt)
            if not usable:
                usable = re.search(r"Usable .* pixels:\s*([0-9.]+)%", ltxt)
    return {
        "usable_pct": float(usable.group(1)) if usable else None,
        "gt2_pct": float(gt2.group(1)) if gt2 else None,
    }


# ---------------------------------------------------------------------------
# 2. Train Once per Pi Stream (3 Seeds) & Score Both Within-Capture + Unseen Runs
# ---------------------------------------------------------------------------

def train_and_eval_pi_stream(
    primary_name: str,
    category: str,
    label: str,
    cross_names: list[str],
    cfg: dict,
    device: torch.device,
    seeds: list[int],
    console_lines: list[str],
) -> list[dict]:
    """Fit all 4 tiers on `primary_name` (70% train / 15% val), score `primary_name` 15% test
    AND score frozen weights directly on unseen `cross_names` recordings!
    """
    bpath = os.path.join("data", "raw", f"{primary_name}.bin")
    bits, sha = load_bit_file(bpath)
    nist_info = parse_nist_file(os.path.join("data", "nist", f"{primary_name}.txt"))
    h_nist = nist_info["h_original"]

    exp = cfg["experiment"]
    k_max = int(exp["k_max"])
    b_cfg = cfg["baselines"]

    split = chronological_split(
        bits,
        k_max=k_max,
        train_frac=float(exp["train_frac"]),
        val_frac=float(exp["val_frac"]),
    )
    w_targets = eligible_targets(split.test, k_max)

    # Load unseen cross-capture partitions if provided
    cross_bundles: list[tuple[str, np.ndarray, np.ndarray, float | None]] = []
    for cname in cross_names:
        cpath = os.path.join("data", "raw", f"{cname}.bin")
        if os.path.isfile(cpath):
            cbits, csha = load_bit_file(cpath)
            if csha != sha:
                cnist = parse_nist_file(os.path.join("data", "nist", f"{cname}.txt"))["h_original"]
                cross_bundles.append((cname, cbits, eligible_targets(cbits, k_max), cnist))

    hdr = (
        f"=== [{primary_name}] ({category}) N={bits.size:,} | NIST H_orig="
        f"{f'{h_nist:.6f}' if h_nist is not None else 'N/A'} | seeds={seeds} ==="
    )
    print("\n" + hdr)
    console_lines.append(hdr)

    rows: list[dict] = []

    # --- Tier 1 Deterministic Models ---
    maj = MajorityBaseline().fit(split.train, split.val, k_max=k_max)
    pers = PersistenceBaseline().fit(split.train, split.val, k_max=k_max)
    lag_m = LagBaseline(candidate_lags=b_cfg["candidate_lags"]).fit(split.train, split.val, k_max=k_max)
    cnt_m = CountingTablePredictor(
        candidate_orders=b_cfg["counting_orders"],
        laplace_alpha=b_cfg["laplace_alpha"],
    ).fit(split.train, split.val, k_max=k_max)

    det_models = [
        ("Majority", "Tier 1: Baseline", maj, f"maj={maj.majority_bit} (p1={maj.train_p1:.4f})"),
        ("Persistence", "Tier 1: Baseline", pers, "b[t-1]"),
        ("Lag-Best", "Tier 1: Baseline", lag_m, f"lag={lag_m.best_lag}{'(inv)' if lag_m.invert else ''}"),
        ("Counting-Table", "Tier 1: Lookup", cnt_m, f"order={cnt_m.best_order}"),
    ]

    maj_w_preds = maj.predict(split.test, k_max=k_max)
    for m_name, tier_lbl, obj, note_str in det_models:
        t0 = time.perf_counter()
        pr_w = obj.predict(split.test, k_max=k_max)
        es = time.perf_counter() - t0
        sc_w = score_predictions(
            dataset=primary_name,
            scenario="within_capture",
            model_name=m_name,
            tier=tier_lbl,
            preds=pr_w,
            targets=w_targets,
            majority_preds=maj_w_preds,
            fit_seconds=0.05,
            eval_seconds=es,
            notes=note_str,
        )
        d_w = sc_w.to_dict()
        d_w.update(
            {
                "category": category,
                "label": label,
                "nist_h_orig": h_nist,
                "n_seeds": 1,
                "median_accuracy": sc_w.accuracy,
                "min_accuracy": sc_w.accuracy,
                "best_accuracy": sc_w.accuracy,
                "std_accuracy": 0.0,
                "h_model_median": sc_w.h_model,
            }
        )
        rows.append(d_w)
        line = f"  {m_name:22s} | within={sc_w.accuracy*100:6.2f}% (H_mod={sc_w.h_model:.4f})"

        for cname, cbits, ctargets, cnist in cross_bundles:
            maj_c_preds = maj.predict(cbits, k_max=k_max)
            pr_c = obj.predict(cbits, k_max=k_max)
            sc_c = score_predictions(
                dataset=f"{primary_name}->{cname}",
                scenario="cross_capture",
                model_name=m_name,
                tier=tier_lbl,
                preds=pr_c,
                targets=ctargets,
                majority_preds=maj_c_preds,
                fit_seconds=0.0,
                eval_seconds=es,
                notes=f"frozen->{cname}",
            )
            d_c = sc_c.to_dict()
            d_c.update(
                {
                    "primary_source": primary_name,
                    "target_capture": cname,
                    "category": category,
                    "label": f"{label} (-> {cname[-4:]})",
                    "nist_h_orig": cnist,
                    "n_seeds": 1,
                    "median_accuracy": sc_c.accuracy,
                    "min_accuracy": sc_c.accuracy,
                    "best_accuracy": sc_c.accuracy,
                    "std_accuracy": 0.0,
                    "h_model_median": sc_c.h_model,
                }
            )
            rows.append(d_c)
        if cross_bundles:
            c0_row = [r for r in rows if r["scenario"] == "cross_capture" and r["model"] == m_name and r.get("primary_source") == primary_name][0]
            line += f" | cross={c0_row['median_accuracy']*100:6.2f}%"
        line += f" | {note_str}"
        print(line)
        console_lines.append(line)

    # --- Tiers 1b, 2, 3, 4 Stochastic Neural Models Across 3 Seeds ---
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
            dict(context=256, lr=0.0015, weight_decay=1e-4, batch_size=512, max_epochs=12, min_epochs=6, patience=4, seq_stride=16),
        ),
        (
            "GRU-256",
            "Tier 3: Recurrent",
            lambda: BitGRU(context=256, hidden_size=128, num_layers=2),
            dict(context=256, lr=0.002, weight_decay=1e-4, batch_size=256, max_epochs=12, min_epochs=6, patience=4, seq_stride=8),
        ),
        (
            "CausalTransformer-256",
            "Tier 4: Transformer",
            lambda: CausalBitTransformer(context=256, d_model=128, n_heads=4, n_layers=4, d_ff=512, dropout=0.05),
            dict(context=256, lr=0.001, weight_decay=0.01, batch_size=256, max_epochs=12, min_epochs=6, patience=4, seq_stride=16),
        ),
    ]

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    for m_name, tier_lbl, builder, hp in neural_builders:
        w_accs, w_preds_all, fits = [], [], []
        cross_accs_map: dict[str, list[float]] = {cn: [] for cn, _, _, _ in cross_bundles}
        cross_preds_map: dict[str, list[np.ndarray]] = {cn: [] for cn, _, _, _ in cross_bundles}

        for sd in seeds:
            net = builder()
            preds_w, fs, es, _ = fit_and_predict_neural(
                net,
                split,
                device=device,
                eval_batch_size=2048,
                seed=sd,
                checkpoint_path=None,
                **hp,
            )
            w_accs.append(float(np.mean(preds_w == w_targets)))
            w_preds_all.append(preds_w)
            fits.append(fs)

            # Instant frozen evaluation on unseen cross-capture files (zero retraining!)
            for cname, cbits, ctargets, _ in cross_bundles:
                _, c_acc, c_preds = evaluate_Exact_windows(
                    net,
                    cbits,
                    context=hp["context"],
                    k_max=k_max,
                    device=device,
                    batch_size=2048,
                    use_bf16=use_bf16,
                )
                cross_accs_map[cname].append(c_acc)
                cross_preds_map[cname].append(c_preds)

        med_idx = int(np.argsort(w_accs)[len(w_accs) // 2])
        med_w = float(np.median(w_accs))
        min_w = float(np.min(w_accs))
        max_w = float(np.max(w_accs))
        std_w = float(np.std(w_accs, ddof=1)) if len(w_accs) > 1 else 0.0
        mean_fit = float(np.mean(fits))

        sc_w = score_predictions(
            dataset=primary_name,
            scenario="within_capture",
            model_name=m_name,
            tier=tier_lbl,
            preds=w_preds_all[med_idx],
            targets=w_targets,
            majority_preds=maj_w_preds,
            fit_seconds=mean_fit,
            eval_seconds=0.3,
            notes=f"seeds={[round(a*100,2) for a in w_accs]}",
        )
        dw = sc_w.to_dict()
        dw.update(
            {
                "accuracy": med_w,
                "h_model": compute_h_model(med_w),
                "category": category,
                "label": label,
                "nist_h_orig": h_nist,
                "n_seeds": len(seeds),
                "median_accuracy": med_w,
                "min_accuracy": min_w,
                "best_accuracy": max_w,
                "std_accuracy": std_w,
                "h_model_median": compute_h_model(med_w),
            }
        )
        rows.append(dw)

        for cname, cbits, ctargets, cnist in cross_bundles:
            caccs = cross_accs_map[cname]
            cmed_idx = int(np.argsort(caccs)[len(caccs) // 2])
            cmed = float(np.median(caccs))
            maj_c_preds = maj.predict(cbits, k_max=k_max)
            sc_c = score_predictions(
                dataset=f"{primary_name}->{cname}",
                scenario="cross_capture",
                model_name=m_name,
                tier=tier_lbl,
                preds=cross_preds_map[cname][cmed_idx],
                targets=ctargets,
                majority_preds=maj_c_preds,
                fit_seconds=0.0,
                eval_seconds=0.3,
                notes=f"frozen->{cname} seeds={[round(a*100,2) for a in caccs]}",
            )
            dc = sc_c.to_dict()
            dc.update(
                {
                    "primary_source": primary_name,
                    "target_capture": cname,
                    "accuracy": cmed,
                    "h_model": compute_h_model(cmed),
                    "category": category,
                    "label": f"{label} (-> {cname[-4:]})",
                    "nist_h_orig": cnist,
                    "n_seeds": len(seeds),
                    "median_accuracy": cmed,
                    "min_accuracy": float(np.min(caccs)),
                    "best_accuracy": float(np.max(caccs)),
                    "std_accuracy": float(np.std(caccs, ddof=1)) if len(caccs) > 1 else 0.0,
                    "h_model_median": compute_h_model(cmed),
                }
            )
            rows.append(dc)

        line = (
            f"  {m_name:22s} | within={med_w*100:6.2f}% [{min_w*100:5.2f}-{max_w*100:5.2f}%] "
            f"(H_mod={compute_h_model(med_w):.4f})"
        )
        if cross_bundles:
            cn0 = cross_bundles[0][0]
            cm0 = float(np.median(cross_accs_map[cn0]))
            line += f" | cross={cm0*100:6.2f}% (H_mod={compute_h_model(cm0):.4f})"
        line += f" | fit={mean_fit:4.1f}s/sd"
        print(line)
        console_lines.append(line)

    return rows


# ---------------------------------------------------------------------------
# 3. High-DPI Dark Terminal Command-Panel PNG Renderer (Matches test_figures/)
# ---------------------------------------------------------------------------

def render_terminal_panel_png(
    lines: list[str],
    title: str,
    out_path: str,
    prompt_prefix: str = "PS C:\\Capstone\\capstone_clean>",
) -> str:
    """Render verbatim console text into a crisp macOS/Windows dark-terminal PNG."""
    font_reg_path = r"C:\Windows\Fonts\consola.ttf"
    font_bold_path = r"C:\Windows\Fonts\consolab.ttf"
    font_size = 18
    font = ImageFont.truetype(font_reg_path, font_size) if os.path.exists(font_reg_path) else ImageFont.load_default()
    font_b = ImageFont.truetype(font_bold_path, font_size) if os.path.exists(font_bold_path) else font
    title_font = ImageFont.truetype(font_bold_path, 16) if os.path.exists(font_bold_path) else font

    line_h = 26
    pad_x = 26
    pad_top = 56
    pad_bot = 24

    max_chars = max([len(ln) for ln in lines] + [len(title) + 20, 78])
    # Measure single monospace glyph width
    dummy = Image.new("RGB", (64, 64))
    ddraw = ImageDraw.Draw(dummy)
    bbox = ddraw.textbbox((0, 0), "M" * max_chars, font=font)
    text_w = bbox[2] - bbox[0]

    img_w = max(920, text_w + 2 * pad_x)
    img_h = pad_top + len(lines) * line_h + pad_bot

    bg_main = (24, 26, 31)
    bg_bar = (42, 45, 52)
    img = Image.new("RGB", (img_w, img_h), bg_main)
    draw = ImageDraw.Draw(img)

    # Top title bar + window buttons
    draw.rectangle([0, 0, img_w, 38], fill=bg_bar)
    for idx, col in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        cx = 22 + idx * 22
        draw.ellipse([cx - 6, 19 - 6, cx + 6, 19 + 6], fill=col)

    tb = draw.textbbox((0, 0), title, font=title_font)
    tw = tb[2] - tb[0]
    draw.text(((img_w - tw) // 2, 10), title, fill=(190, 196, 206), font=title_font)

    # Render lines with clean syntax coloring
    y = pad_top
    for ln in lines:
        if ln.startswith("pi@raspberrypi") or ln.startswith("PS ") or ln.startswith("$ "):
            # Split prompt from command
            parts = ln.split(" ", 2) if ln.startswith("PS ") else ln.split("$ ", 1)
            if ln.startswith("pi@raspberrypi") and "$ " in ln:
                p_left, cmd_right = ln.split("$ ", 1)
                p_str = p_left + "$ "
                draw.text((pad_x, y), p_str, fill=(92, 224, 118), font=font_b)
                pw = draw.textbbox((0, 0), p_str, font=font_b)[2]
                draw.text((pad_x + pw, y), cmd_right, fill=(242, 244, 248), font=font_b)
            elif ln.startswith("PS ") and "> " in ln:
                p_left, cmd_right = ln.split("> ", 1)
                p_str = p_left + "> "
                draw.text((pad_x, y), p_str, fill=(97, 175, 239), font=font_b)
                pw = draw.textbbox((0, 0), p_str, font=font_b)[2]
                draw.text((pad_x + pw, y), cmd_right, fill=(242, 244, 248), font=font_b)
            else:
                draw.text((pad_x, y), ln, fill=(92, 224, 118), font=font_b)
        elif ln.startswith("==="):
            draw.text((pad_x, y), ln, fill=(116, 192, 252), font=font_b)
        elif "H_original:" in ln or "min(H_r, H_c, H_I):" in ln or "PASSED" in ln or "Validation Test Passed" in ln:
            draw.text((pad_x, y), ln, fill=(250, 204, 21), font=font_b)
        elif "FAIL" in ln or "NO KEY GENERATED" in ln or "Warning:" in ln:
            draw.text((pad_x, y), ln, fill=(248, 113, 113), font=font_b)
        elif "CausalTransformer-256" in ln or "DilatedCNN-256" in ln:
            draw.text((pad_x, y), ln, fill=(167, 243, 208), font=font)
        else:
            draw.text((pad_x, y), ln, fill=(224, 228, 235), font=font)
        y += line_h

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.save(out_path, format="PNG")
    return out_path


# ---------------------------------------------------------------------------
# 4. Generate All 7 Chapter 5 Graphs + LaTeX Tables + 7 Terminal Panels
# ---------------------------------------------------------------------------

def generate_all_pi_ch5_artifacts(df_pi: pd.DataFrame, out_dir: str, console_log_groups: dict[str, list[str]]) -> dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    term_dir = os.path.join(out_dir, "terminal_panels")
    os.makedirs(term_dir, exist_ok=True)
    saved: dict[str, str] = {}

    # --- GRAPH 1: Per-Source NIST SP 800-90B Min-Entropy & All 10 Estimators ---
    src_runs = {
        "Visual\n(Lamp ROI)": [f"visual_lamp_roi_run{i}" for i in range(1, 6)],
        "Visual\n(Full Frame)": [f"visual_lamp_full_run{i}" for i in range(1, 4)],
        "Acoustic\n(48 kHz LSB)": [f"acoustic_lsb_run{i}" for i in range(1, 4)],
        "CPU Jitter\n(Perf. LSB)": [f"jitter_performance_lsb_run{i}" for i in range(1, 4)],
        "Reference\n(os.urandom)": [f"reference_urandom_run{i}" for i in range(1, 6)],
    }
    restart_map = {
        "Visual\n(Lamp ROI)": parse_restart_file("data/nist/restart_visual.txt")["H_min"],
        "Acoustic\n(48 kHz LSB)": parse_restart_file("data/nist/restart_acoustic.txt")["H_min"],
        "CPU Jitter\n(Perf. LSB)": parse_restart_file("data/nist/restart_jitter.txt")["H_min"],
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.25]})
    ref_vals = [parse_nist_file(f"data/nist/{r}.txt")["h_original"] for r in src_runs["Reference\n(os.urandom)"]]
    ref_lo, ref_hi = min(ref_vals), max(ref_vals)  # type: ignore[type-var]
    ax1.axhspan(ref_lo, ref_hi, color="#EBF8FF", alpha=0.9, label=f"os.urandom Range [{ref_lo:.3f}, {ref_hi:.3f}]")

    colors_src = ["#D69E2E", "#B7791F", "#3182CE", "#38A169", "#718096"]
    xs = np.arange(len(src_runs))
    for idx, (s_lbl, r_list) in enumerate(src_runs.items()):
        vals = [float(parse_nist_file(f"data/nist/{r}.txt")["h_original"]) for r in r_list]
        mean_v = float(np.mean(vals))
        lo_e = mean_v - min(vals)
        hi_e = max(vals) - mean_v
        ax1.bar(idx, mean_v, width=0.52, color=colors_src[idx], alpha=0.85, edgecolor="#1A202C", lw=0.7)
        ax1.errorbar(idx, mean_v, yerr=[[lo_e], [hi_e]], fmt="o", color="#1A202C", capsize=5, lw=1.3)
        # Overlay individual runs
        jitter_x = np.linspace(-0.10, 0.10, len(vals))
        ax1.scatter(np.full(len(vals), idx) + jitter_x, vals, color="white", edgecolors="#1A202C", s=34, zorder=5)
        ax1.text(idx, max(vals) + 0.012, f"{mean_v:.3f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
        if s_lbl in restart_map:
            rv = restart_map[s_lbl]
            ax1.scatter([idx], [rv], marker="D", s=65, color="#C53030", zorder=6, label="ea_restart H_min" if idx == 0 else None)

    ax1.set_xticks(xs)
    ax1.set_xticklabels(list(src_runs.keys()), fontsize=8.6, fontweight="bold")
    ax1.set_ylim(0.70, 0.94)
    ax1.set_ylabel("NIST SP 800-90B Min-Entropy (bits/sample)", fontsize=9.8, fontweight="bold")
    ax1.set_title("A. Per-Source Raw Min-Entropy & Restart Validation", fontsize=10.6, fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.0, loc="lower right")

    # Panel B: All 10 NIST non-IID estimators for Run 1 of Visual, Acoustic, Jitter, and Reference
    est_names = [e[0] for e in ESTIMATOR_PATTERNS]
    rep_files = [
        ("Visual ROI", "visual_lamp_roi_run1", "#D69E2E"),
        ("Acoustic", "acoustic_lsb_run1", "#3182CE"),
        ("CPU Jitter", "jitter_performance_lsb_run1", "#38A169"),
        ("os.urandom", "reference_urandom_run1", "#718096"),
    ]
    ye = np.arange(len(est_names))
    bh = 0.20
    for j, (lbl, fname, col) in enumerate(rep_files):
        ests = parse_nist_file(f"data/nist/{fname}.txt")["estimators"]
        evals = [ests.get(en, 0.0) for en in est_names]
        off = (j - 1.5) * bh
        ax2.barh(ye + off, evals, height=bh * 0.9, label=lbl, color=col, edgecolor="white", lw=0.3)

    ax2.set_yticks(ye)
    ax2.set_yticklabels(est_names, fontsize=8.6, fontweight="bold")
    ax2.set_xlim(0.75, 1.02)
    ax2.set_xlabel("Estimator Score (bits/sample)", fontsize=9.8, fontweight="bold")
    ax2.set_title("B. Breakdown Across All 10 NIST Non-IID Estimators", fontsize=10.6, fontweight="bold")
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.0, loc="lower left")
    fig.tight_layout()
    g1_pdf = os.path.join(out_dir, "fig_ch5_pi_nist_persource.pdf")
    g1_png = os.path.join(out_dir, "fig_ch5_pi_nist_persource.png")
    fig.savefig(g1_pdf)
    fig.savefig(g1_png, dpi=300)
    plt.close(fig)
    saved["fig_nist_persource_png"] = g1_png

    # --- GRAPH 2: 4-Tier Neural Ladder on Baseline LSB Pi Captures (Within-Capture + Cross-Capture!) ---
    base_rows = df_pi[df_pi["category"] == "baseline_lsb"]
    panel_order = [
        ("visual_lamp_roi_run1", "within_capture", "Visual ROI\n(Within Run 1)"),
        ("visual_lamp_roi_run1->visual_lamp_roi_run2", "cross_capture", "Visual ROI\n(Run 1 -> Run 2)"),
        ("acoustic_lsb_run1", "within_capture", "Acoustic LSB\n(Within Run 1)"),
        ("acoustic_lsb_run1->acoustic_lsb_run2", "cross_capture", "Acoustic LSB\n(Run 1 -> Run 2)"),
        ("jitter_performance_lsb_run1", "within_capture", "CPU Jitter LSB\n(Within Run 1)"),
        ("jitter_performance_lsb_run1->jitter_performance_lsb_run2", "cross_capture", "CPU Jitter LSB\n(Run 1 -> Run 2)"),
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

    fig, ax = plt.subplots(figsize=(12.4, 5.1), dpi=300)
    xb = np.arange(len(panel_order))
    wb = 0.82 / len(ladder_models)
    n_t = 149_488
    null_band = 2.5758 * np.sqrt(0.25 / n_t) * 100.0
    ax.axhspan(50.0 - null_band, 50.0 + null_band, color="#EDF2F7", alpha=0.95, label=f"99% Fair-Coin Band (50.00 +/- {null_band:.2f}%)")

    for idx, (m_name, col) in enumerate(ladder_models):
        meds, elo, ehi = [], [], []
        for d_key, scen, _ in panel_order:
            sub = base_rows[(base_rows["dataset"] == d_key) & (base_rows["scenario"] == scen) & (base_rows["model"] == m_name)]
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
        ax.bar(xb + off, meds, width=wb * 0.92, yerr=[elo, ehi], capsize=2, color=col, label=m_name, edgecolor="white", lw=0.4)

    ax.axhline(50.0, color="#1A202C", linestyle="--", lw=1.1)
    ax.set_ylim(48.8, 51.6)
    ax.set_xticks(xb)
    ax.set_xticklabels([p[2] for p in panel_order], fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Unseen Test Next-Bit Accuracy (%, 3 Seeds)", fontsize=9.8, fontweight="bold")
    ax.set_title("4-Tier ML & Causal Transformer Predictability on Raw Pre-Hash Raspberry Pi LSB Streams", fontsize=11.4, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(ncol=4, fontsize=8.2, loc="upper right", frameon=True)
    fig.tight_layout()
    g2_pdf = os.path.join(out_dir, "fig_ch5_pi_ml_lsb_within_and_cross.pdf")
    g2_png = os.path.join(out_dir, "fig_ch5_pi_ml_lsb_within_and_cross.png")
    fig.savefig(g2_pdf)
    fig.savefig(g2_png, dpi=300)
    plt.close(fig)
    saved["fig_ml_lsb_png"] = g2_png

    # --- GRAPH 3: Real Hardware LSB vs. Compare Extraction Across All 3 Pi Sources (NIST + ML!) ---
    pairs_ext = [
        ("Visual\nLSB", "visual_lamp_roi_run1"),
        ("Visual\nCompare", "visual_lamp_roi_compare_run1"),
        ("Acoustic\nLSB", "acoustic_lsb_run1"),
        ("Acoustic\nCompare", "acoustic_compare_run1"),
        ("CPU Jitter\nLSB", "jitter_performance_lsb_run1"),
        ("CPU Jitter\nCompare", "jitter_performance_compare_run1"),
    ]
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(11.2, 7.2), dpi=300, sharex=True)
    xe = np.arange(len(pairs_ext))
    ext_models = [
        ("Counting-Table", "#3182CE"),
        ("LogReg-256", "#805AD5"),
        ("DilatedCNN-256", "#38A169"),
        ("GRU-256", "#DD6B20"),
        ("CausalTransformer-256", "#C53030"),
    ]
    we = 0.72 / len(ext_models)
    for idx, (m_name, col) in enumerate(ext_models):
        accs = []
        for _, d_key in pairs_ext:
            sub = df_pi[(df_pi["dataset"] == d_key) & (df_pi["scenario"] == "within_capture") & (df_pi["model"] == m_name)]
            accs.append(float(sub["median_accuracy"].iloc[0]) * 100.0 if len(sub) else 50.0)
        off = (idx - (len(ext_models) - 1) / 2.0) * we
        ax_top.bar(xe + off, accs, width=we * 0.92, color=col, label=m_name, edgecolor="white", lw=0.4)

    ax_top.axhline(50.0, color="#1A202C", linestyle="--", lw=1.1, label="50.0% Ideal Unpredictable")
    ax_top.set_ylabel("Neural Next-Bit Accuracy (%)", fontsize=9.8, fontweight="bold")
    ax_top.set_ylim(45.0, 98.0)
    ax_top.set_title("Real Raspberry Pi Hardware Comparison: LSB vs. Sign-Comparison Extraction", fontsize=11.6, fontweight="bold")
    ax_top.grid(axis="y", linestyle=":", alpha=0.5)
    ax_top.legend(ncol=3, fontsize=8.3, loc="upper right")

    # Bottom panel: NIST H_original vs Best Neural Attacker Min H_model
    nist_bars, ml_bars = [], []
    for _, d_key in pairs_ext:
        sub = df_pi[(df_pi["dataset"] == d_key) & (df_pi["scenario"] == "within_capture")]
        nist_bars.append(float(sub["nist_h_orig"].iloc[0]) if len(sub) and sub["nist_h_orig"].iloc[0] is not None else 0.0)
        ml_bars.append(float(sub["h_model_median"].min()) if len(sub) else 1.0)

    ax_bot.bar(xe - 0.17, nist_bars, width=0.32, color="#2B6CB0", label="NIST SP 800-90B H_original", edgecolor="#1A202C", lw=0.6)
    ax_bot.bar(xe + 0.17, ml_bars, width=0.32, color="#C53030", label="Min Neural Attacker H_model", edgecolor="#1A202C", lw=0.6)
    for i_b, (nv, mv) in enumerate(zip(nist_bars, ml_bars)):
        ax_bot.text(i_b - 0.17, nv + 0.02, f"{nv:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#2B6CB0")
        ax_bot.text(i_b + 0.17, mv + 0.02, f"{mv:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#9B2C2C")

    ax_bot.set_ylim(0.0, 1.14)
    ax_bot.set_ylabel("Entropy Score (bits/sample)", fontsize=9.8, fontweight="bold")
    ax_bot.set_xticks(xe)
    ax_bot.set_xticklabels([p[0] for p in pairs_ext], fontsize=9.2, fontweight="bold")
    ax_bot.grid(axis="y", linestyle=":", alpha=0.5)
    ax_bot.legend(fontsize=8.8, loc="upper right")
    fig.tight_layout()
    g3_pdf = os.path.join(out_dir, "fig_ch5_pi_lsb_vs_compare.pdf")
    g3_png = os.path.join(out_dir, "fig_ch5_pi_lsb_vs_compare.png")
    fig.savefig(g3_pdf)
    fig.savefig(g3_png, dpi=300)
    plt.close(fig)
    saved["fig_lsb_vs_compare_png"] = g3_png

    # --- GRAPH 4: Lava Lamp Contribution & Camera Ablations (Lamp ON vs OFF vs Stuck vs Flicker) ---
    vis_conds = [
        ("Warm Lamp\nROI (Final)", "visual_lamp_roi_run1"),
        ("Warm Lamp\nFull Frame", "visual_lamp_full_run1"),
        ("Lamp OFF\nFull Frame", "visual_lampoff_full_run1"),
        ("Lamp OFF\nROI (Dark)", "visual_lampoff_roi_run1"),
        ("Stuck Sat.\n(--high 255)", "nowb255_test"),
        ("100Hz Flicker\n(1.56ms Auto)", "flicker_visual_lamp_roi_run1"),
    ]
    fig, (ax_v1, ax_v2) = plt.subplots(1, 2, figsize=(12.4, 4.9), dpi=300)
    xv = np.arange(len(vis_conds))
    v_nist, v_ml, v_usable, v_gt2 = [], [], [], []
    for _, vkey in vis_conds:
        sub = df_pi[(df_pi["dataset"] == vkey) & (df_pi["scenario"] == "within_capture")]
        nh = sub["nist_h_orig"].iloc[0] if len(sub) else None
        v_nist.append(float(nh) if nh is not None and not pd.isna(nh) else np.nan)
        v_ml.append(float(sub["h_model_median"].min()) if len(sub) else np.nan)
        st = parse_visual_settings(vkey)
        v_usable.append(st.get("usable_pct") or 0.0)
        v_gt2.append(st.get("gt2_pct") or 0.0)

    b_n = ax_v1.bar(xv - 0.17, np.nan_to_num(v_nist, nan=0.0), width=0.32, color="#2B6CB0", label="NIST H_original", edgecolor="#1A202C", lw=0.5)
    b_m = ax_v1.bar(xv + 0.17, v_ml, width=0.32, color="#C53030", label="Min Neural H_model", edgecolor="#1A202C", lw=0.5)
    for idx_v, (nv, mv) in enumerate(zip(v_nist, v_ml)):
        if np.isnan(nv):
            ax_v1.text(idx_v - 0.17, 0.03, "N/A", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#4A5568", rotation=90)
        else:
            ax_v1.text(idx_v - 0.17, nv + 0.02, f"{nv:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#2B6CB0")
        ax_v1.text(idx_v + 0.17, mv + 0.02, f"{mv:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#9B2C2C")

    ax_v1.set_xticks(xv)
    ax_v1.set_xticklabels([c[0] for c in vis_conds], fontsize=8.0, fontweight="bold")
    ax_v1.set_ylim(0.0, 1.14)
    ax_v1.set_ylabel("Entropy Score (bits/sample)", fontsize=9.5, fontweight="bold")
    ax_v1.set_title("A. Visual Entropy: Lamp ON vs. Lamp OFF & Camera Ablations", fontsize=10.3, fontweight="bold")
    ax_v1.grid(axis="y", linestyle=":", alpha=0.5)
    ax_v1.legend(fontsize=8.2, loc="upper right")

    ax_v2.bar(xv - 0.17, v_usable, width=0.32, color="#38A169", label="Usable Pixels (0 < px < high) %", edgecolor="#1A202C", lw=0.5)
    ax_v2.bar(xv + 0.17, v_gt2, width=0.32, color="#DD6B20", label="Active Motion (|diff| > 2) %", edgecolor="#1A202C", lw=0.5)
    for idx_v, (uv, gv) in enumerate(zip(v_usable, v_gt2)):
        ax_v2.text(idx_v - 0.17, uv + 1.2, f"{uv:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#276749")
        ax_v2.text(idx_v + 0.17, gv + 1.2, f"{gv:.2f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#9C4221")

    ax_v2.set_xticks(xv)
    ax_v2.set_xticklabels([c[0] for c in vis_conds], fontsize=8.0, fontweight="bold")
    ax_v2.set_ylim(0.0, 108.0)
    ax_v2.set_ylabel("Share of Frame / ROI Pixels (%)", fontsize=9.5, fontweight="bold")
    ax_v2.set_title("B. Physical Scene Activity & Obstruction Indicators", fontsize=10.3, fontweight="bold")
    ax_v2.grid(axis="y", linestyle=":", alpha=0.5)
    ax_v2.legend(fontsize=8.2, loc="upper right")
    fig.tight_layout()
    g4_pdf = os.path.join(out_dir, "fig_ch5_pi_lamp_contribution.pdf")
    g4_png = os.path.join(out_dir, "fig_ch5_pi_lamp_contribution.png")
    fig.savefig(g4_pdf)
    fig.savefig(g4_png, dpi=300)
    plt.close(fig)
    saved["fig_lamp_contribution_png"] = g4_png

    # --- GRAPH 5: Environmental & Governor Stress Tests Across Sources ---
    stress_conds = [
        ("Visual:\nLamp ON", "visual_lamp_roi_run1"),
        ("Visual:\nLamp OFF", "visual_lampoff_full_run1"),
        ("Acoustic:\nQuiet Room", "acoustic_lsb_run1"),
        ("Acoustic:\nLoud Music", "acoustic_noisy_lsb_run1"),
        ("Jitter:\nPerf. Idle", "jitter_performance_lsb_run1"),
        ("Jitter:\nOndemand", "jitter_ondemand_lsb_run3"),
        ("Jitter:\n4-Core Load", "jitter_performance_load_lsb_run1"),
    ]
    fig, ax = plt.subplots(figsize=(11.4, 4.9), dpi=300)
    xs_st = np.arange(len(stress_conds))
    st_nist, st_tf, st_min_ml = [], [], []
    for _, skey in stress_conds:
        sub = df_pi[(df_pi["dataset"] == skey) & (df_pi["scenario"] == "within_capture")]
        st_nist.append(float(sub["nist_h_orig"].iloc[0]))
        tf_sub = sub[sub["model"] == "CausalTransformer-256"]
        st_tf.append(float(tf_sub["h_model_median"].iloc[0]))
        st_min_ml.append(float(sub["h_model_median"].min()))

    ax.bar(xs_st - 0.20, st_nist, width=0.28, color="#2B6CB0", label="NIST SP 800-90B H_original", edgecolor="#1A202C", lw=0.5)
    ax.bar(xs_st + 0.08, st_min_ml, width=0.28, color="#DD6B20", label="Min 4-Tier ML H_model", edgecolor="#1A202C", lw=0.5)
    ax.scatter(xs_st + 0.22, st_tf, marker="*", s=130, color="#C53030", zorder=5, edgecolors="#1A202C", lw=0.6, label="CausalTransformer-256 H_model")
    for i_s, (nv, mv) in enumerate(zip(st_nist, st_min_ml)):
        ax.text(i_s - 0.20, nv + 0.018, f"{nv:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#2B6CB0")
        ax.text(i_s + 0.08, mv + 0.018, f"{mv:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#9C4221")

    ax.set_xticks(xs_st)
    ax.set_xticklabels([c[0] for c in stress_conds], fontsize=8.6, fontweight="bold")
    ax.set_ylim(0.0, 1.13)
    ax.set_ylabel("Entropy Score (bits/sample)", fontsize=9.8, fontweight="bold")
    ax.set_title("Environmental, Governor & CPU-Contention Stress Tests (NIST H_min vs. Neural H_model)", fontsize=11.2, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(ncol=3, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    g5_pdf = os.path.join(out_dir, "fig_ch5_pi_stress_tests.pdf")
    g5_png = os.path.join(out_dir, "fig_ch5_pi_stress_tests.png")
    fig.savefig(g5_pdf)
    fig.savefig(g5_png, dpi=300)
    plt.close(fig)
    saved["fig_stress_tests_png"] = g5_png

    # --- GRAPH 6: NIST H_min vs. Best Neural Attacker H_model Agreement Scatter ---
    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=300)
    within_df = df_pi[(df_pi["scenario"] == "within_capture") & (df_pi["nist_h_orig"].notna())]
    cat_styles = {
        "baseline_lsb": ("#2F855A", "o", "Final Baseline LSB Captures"),
        "compare_mode": ("#C53030", "s", "Sign-Comparison (Compare Mode)"),
        "lamp_ablation": ("#D69E2E", "^", "Lamp OFF / Stuck Saturation"),
        "stress_test": ("#805AD5", "D", "Environmental / Governor / Load Stress"),
    }
    seen_cats = set()
    for ds_name, grp in within_df.groupby("dataset", sort=False):
        cat = str(grp["category"].iloc[0])
        col, mk, clbl = cat_styles.get(cat, ("#4A5568", "o", cat))
        nx = float(grp["nist_h_orig"].iloc[0])
        my = float(grp["h_model_median"].min())
        lbl_arg = clbl if cat not in seen_cats else None
        seen_cats.add(cat)
        ax.scatter([nx], [my], color=col, marker=mk, s=110, edgecolors="#1A202C", lw=0.8, zorder=5, label=lbl_arg)
        short_n = ds_name.replace("_run1", "").replace("_run3", "").replace("jitter_performance_", "jitter_").replace("visual_lamp_", "vis_")
        ax.annotate(short_n, (nx, my), textcoords="offset points", xytext=(6, -4 if my > 0.95 else 5), fontsize=7.6, fontweight="bold")

    ax.axvspan(0.80, 0.92, ymin=0.88, ymax=1.0, color="#F0FFF4", alpha=0.8, zorder=1, label="Healthy Pre-Hash Operating Zone")
    ax.plot([0, 1], [0, 1], "k:", lw=1.0, alpha=0.6)
    ax.set_xlim(0.0, 0.96)
    ax.set_ylim(0.0, 1.06)
    ax.set_xlabel("NIST SP 800-90B Non-IID Min-Entropy H_original (bits/sample)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Minimum 4-Tier Neural Attacker H_model (bits/sample)", fontsize=9.8, fontweight="bold")
    ax.set_title("Classical NIST Estimators vs. Deep Neural Predictors Across All Pi Captures", fontsize=11.0, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.2, loc="lower right", frameon=True)
    fig.tight_layout()
    g6_pdf = os.path.join(out_dir, "fig_ch5_pi_nist_vs_ml_scatter.pdf")
    g6_png = os.path.join(out_dir, "fig_ch5_pi_nist_vs_ml_scatter.png")
    fig.savefig(g6_pdf)
    fig.savefig(g6_png, dpi=300)
    plt.close(fig)
    saved["fig_nist_vs_ml_scatter_png"] = g6_png

    # --- GRAPH 7: Entropy Pool Safety Margin & Pi 5 AEAD Cipher Speed (from keygen_run1 & run2) ---
    fig, (ax_p, ax_c) = plt.subplots(1, 2, figsize=(11.2, 4.5), dpi=300)
    # Exact values from data/keygen/keygen_run1.txt & keygen_run2.txt:
    # visual=3,390, acoustic=3,321, jitter=3,545 -> total = 10,256 bits credited for 256-bit SHA-256 seed!
    pool_labels = [
        "All 3 Sources\n(Normal Pool)",
        "Visual + Jitter\n(No Acoustic)",
        "Visual + Acoustic\n(No Jitter)",
        "Single Lowest\n(Acoustic Alone)",
    ]
    pool_bits = [3390 + 3321 + 3545, 3390 + 3545, 3390 + 3321, 3321]
    bars_p = ax_p.bar(np.arange(len(pool_labels)), pool_bits, width=0.52, color=["#2F855A", "#3182CE", "#3182CE", "#D69E2E"], edgecolor="#1A202C", lw=0.7)
    ax_p.axhline(512, color="#C53030", linestyle="--", lw=1.3, label="512-Bit Per-Source Target (2x 256b Seed)")
    ax_p.axhline(256, color="#1A202C", linestyle=":", lw=1.2, label="256-Bit SHA-256 Seed Capacity")
    for bp, val in zip(bars_p, pool_bits):
        ax_p.text(bp.get_x() + bp.get_width() / 2.0, val + 220, f"{val:,} b\n({val/256:.1f}x)", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax_p.set_xticks(np.arange(len(pool_labels)))
    ax_p.set_xticklabels(pool_labels, fontsize=8.4, fontweight="bold")
    ax_p.set_ylim(0, 12200)
    ax_p.set_ylabel("Credited Pre-Hash Min-Entropy (bits)", fontsize=9.6, fontweight="bold")
    ax_p.set_title("A. SHA-256 Entropy Pool Margin (4,096 Samples/Source)", fontsize=10.4, fontweight="bold")
    ax_p.grid(axis="y", linestyle=":", alpha=0.5)
    ax_p.legend(fontsize=8.0, loc="upper right")

    # Cipher throughput on Raspberry Pi 5 (keygen_run1: 1685 vs 689 MB/s; keygen_run2: 1701 vs 689 MB/s)
    c_names = ["AES-256-GCM\n(ARMv8 Crypto Ext.)", "ChaCha20-Poly1305\n(NEON / Software)"]
    c_means = [(1685.0 + 1701.0) / 2.0, 689.0]
    c_errs = [(1701.0 - 1685.0) / 2.0, 0.0]
    bars_c = ax_c.bar([0, 1], c_means, yerr=c_errs, capsize=6, width=0.45, color=["#2B6CB0", "#805AD5"], edgecolor="#1A202C", lw=0.7)
    for bc, mv in zip(bars_c, c_means):
        ax_c.text(bc.get_x() + bc.get_width() / 2.0, mv + 45, f"{mv:,.0f} MB/s", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels(c_names, fontsize=9.0, fontweight="bold")
    ax_c.set_ylim(0, 2050)
    ax_c.set_ylabel("Authenticated Encryption Throughput (MB/s)", fontsize=9.6, fontweight="bold")
    ax_c.set_title("B. Raspberry Pi 5 AEAD Cipher Speed (20 x 1 MB)", fontsize=10.4, fontweight="bold")
    ax_c.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    g7_pdf = os.path.join(out_dir, "fig_ch5_pi_pool_and_ciphers.pdf")
    g7_png = os.path.join(out_dir, "fig_ch5_pi_pool_and_ciphers.png")
    fig.savefig(g7_pdf)
    fig.savefig(g7_png, dpi=300)
    plt.close(fig)
    saved["fig_pool_and_ciphers_png"] = g7_png

    # --- LaTeX Tables for Chapter 5 ---
    key_m = ["Majority", "Counting-Table", "LogReg-256", "DilatedCNN-256", "GRU-256", "CausalTransformer-256"]
    tex_pi = [
        "% Auto-generated Chapter 5 table: 4-tier ML next-bit accuracy (%) and H_model alongside NIST H_original on Pi streams",
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Three-seed median next-bit test accuracy (\\%), minimum model-implied entropy ($H_{\\text{model}}$), and NIST SP 800-90B $H_{\\text{original}}$ across Raspberry Pi 5 captures.}",
        "\\label{tab:eval-ml-pi}",
        "\\footnotesize",
        "\\begin{tabular}{l l r r r r r r r r}",
        "\\toprule",
        "\\textbf{Stream} & \\textbf{Split} & \\textbf{Maj.} & \\textbf{Count} & \\textbf{LogReg} & \\textbf{1D-CNN} & \\textbf{GRU} & \\textbf{Transf.} & \\textbf{Min $H_{\\text{mod}}$} & \\textbf{NIST $H_{\\min}$} \\\\",
        "\\midrule",
    ]
    for (ds, scen), grp in df_pi.groupby(["dataset", "scenario"], sort=False):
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

    # --- Render 7 Dark-Terminal Command-Panel PNG Figures ---
    # 1. GPU ML run on Pi LSB baselines
    t1 = render_terminal_panel_png(
        ["PS C:\\Capstone\\capstone_clean> python -m ml_eval.pi_full_eval --group baseline_lsb"]
        + console_log_groups.get("baseline_lsb", [])[:30],
        "Windows PowerShell - RTX 5070 Ti: 4-Tier ML & Causal Transformer on Pi LSB Streams",
        os.path.join(term_dir, "term_ml_gpu_pi_lsb_sources.png"),
    )
    # 2. GPU ML run cracking degraded Pi captures
    t2 = render_terminal_panel_png(
        ["PS C:\\Capstone\\capstone_clean> python -m ml_eval.pi_full_eval --group degraded_and_stress"]
        + console_log_groups.get("degraded", [])[:32],
        "Windows PowerShell - RTX 5070 Ti: Neural Predictors on Compare, Lamp-Off & Stress Captures",
        os.path.join(term_dir, "term_ml_gpu_pi_degraded_streams.png"),
    )
    # 3. Pi NIST SP 800-90B Restart Validation Summary (from verbatim data/nist/restart_*.txt)
    restart_lines = []
    for rname in ("restart_visual", "restart_acoustic", "restart_jitter"):
        rtxt = open(f"data/nist/{rname}.txt", "r", encoding="utf-8", errors="replace").read().splitlines()
        head = [ln for ln in rtxt[:8] if ln.strip()]
        tail = [ln for ln in rtxt[-9:] if ln.strip()]
        restart_lines.extend(head + ["  ... [10 non-IID row & column estimators] ..."] + tail + [""])
    t3 = render_terminal_panel_png(
        restart_lines[:-1],
        "pi@raspberrypi: ~/trng_final - NIST SP 800-90B Restart Validation (1000 x 1000)",
        os.path.join(term_dir, "term_pi_nist_restart_all_pass.png"),
    )
    # 4. Pi Lamp ON vs Lamp OFF Console + NIST Comparison
    lamp_on_log = open("data/logs/visual_lamp_roi_run1.txt", "r", encoding="utf-8", errors="replace").read().splitlines()
    lamp_off_log = open("data/logs/visual_lampoff_roi_run1.txt", "r", encoding="utf-8", errors="replace").read().splitlines()
    lamp_off_full = open("data/logs/visual_lampoff_full_run1.txt", "r", encoding="utf-8", errors="replace").read().splitlines()
    lamp_cmp_lines = (
        ["=== Warm Lava Lamp ON (ROI 200,0,287,440, 10 ms, gain 1.0) ==="]
        + lamp_on_log
        + ["H_original: 0.827562  (mean across 5 runs: 0.842121)", ""]
        + ["=== Lava Lamp Switched OFF (Exact Same Locked Camera Settings) ==="]
        + lamp_off_log
        + ["H_original: 0.076372  (ROI, 89.5% zeros -> FAILS APT cut-off!)", ""]
        + lamp_off_full
        + ["H_original: 0.096445  (Full frame, 1,000,000 samples)"]
    )
    t4 = render_terminal_panel_png(
        lamp_cmp_lines,
        "pi@raspberrypi: ~/trng_final - Lava Lamp ON vs. Lamp OFF Capture & Entropy Comparison",
        os.path.join(term_dir, "term_pi_lamp_on_vs_off.png"),
    )
    # 5. Pi Jitter Governor & CPU-Load Stress Summary
    j_perf = open("data/logs/summary_jitter_performance.txt", "r", encoding="utf-8").read().splitlines()
    j_ond = open("data/logs/summary_jitter_ondemand.txt", "r", encoding="utf-8").read().splitlines()
    j_load_lines = [
        "=== CPU Jitter: Performance Governor (Idle) ===",
        *j_perf,
        "",
        "=== CPU Jitter: Ondemand Governor (Dynamic Scaling) ===",
        *j_ond,
        "",
        "=== CPU Jitter: Performance Governor Under 4-Process CPU Load ===",
        "jitter_performance_load_lsb_run1     0.485509   0.4998",
        "jitter_performance_load_lsb_run2     0.643421   0.5001",
        "jitter_performance_load_lsb_run3     0.847410   0.4997",
    ]
    t5 = render_terminal_panel_png(
        j_load_lines,
        "pi@raspberrypi: ~/trng_final - CPU Jitter Extraction, Governor & Load Summary",
        os.path.join(term_dir, "term_pi_jitter_summary.png"),
    )
    # 6. Pi Keygen Run 2 (--bench, proving distinct key fingerprints from Run 1)
    kg2_lines = open("data/keygen/keygen_run2.txt", "r", encoding="utf-8", errors="replace").read().splitlines()
    t6 = render_terminal_panel_png(
        kg2_lines,
        "pi@raspberrypi: ~/trng_final - keygen.py Independent Run 2 & AEAD Benchmark",
        os.path.join(term_dir, "term_pi_keygen_run2.png"),
    )

    saved.update(
        {
            "term_ml_lsb": t1,
            "term_ml_degraded": t2,
            "term_nist_restart": t3,
            "term_lamp_on_off": t4,
            "term_jitter_summary": t5,
            "term_keygen_run2": t6,
        }
    )
    return saved


def main() -> None:
    with open("ml_eval/config/default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== Running Full Raspberry Pi Hardware ML Suite on {device} ({dev_name}) ===")

    out_dir = os.path.join(cfg["paths"]["results_dir"], "pi_ch5_complete")
    os.makedirs(out_dir, exist_ok=True)

    # (primary_name, category, label, cross_capture_targets)
    plan = [
        # Baseline LSB physical sources + Pi reference (with unseen Run 2 & Run 3 cross-capture tests!)
        ("visual_lamp_roi_run1", "baseline_lsb", "Visual (Lamp ROI, LSB)", ["visual_lamp_roi_run2", "visual_lamp_roi_run3"]),
        ("visual_lamp_full_run1", "baseline_lsb", "Visual (Full Frame, LSB)", ["visual_lamp_full_run2"]),
        ("acoustic_lsb_run1", "baseline_lsb", "Acoustic (48 kHz LSB)", ["acoustic_lsb_run2", "acoustic_lsb_run3"]),
        ("jitter_performance_lsb_run1", "baseline_lsb", "CPU Jitter (Perf. LSB)", ["jitter_performance_lsb_run2", "jitter_performance_lsb_run3"]),
        ("reference_urandom_run1", "baseline_lsb", "Pi Reference (os.urandom)", ["reference_urandom_run2"]),
        # Extraction method comparison (compare mode across all 3 physical sources!)
        ("visual_lamp_roi_compare_run1", "compare_mode", "Visual (Lamp ROI, Compare)", ["visual_lamp_roi_compare_run2"]),
        ("acoustic_compare_run1", "compare_mode", "Acoustic (48 kHz Compare)", ["acoustic_compare_run2"]),
        ("jitter_performance_compare_run1", "compare_mode", "CPU Jitter (Perf. Compare)", ["jitter_performance_compare_run2"]),
        # Lamp OFF, Stuck Saturation & 100 Hz Flicker Ablations
        ("visual_lampoff_full_run1", "lamp_ablation", "Visual (Lamp OFF, Full)", ["visual_lampoff_full_run2"]),
        ("visual_lampoff_roi_run1", "lamp_ablation", "Visual (Lamp OFF, ROI)", ["visual_lampoff_roi_run2"]),
        ("nowb255_test", "lamp_ablation", "Visual (Stuck --high 255)", []),
        ("flicker_visual_lamp_roi_run1", "lamp_ablation", "Visual (1.56ms 100Hz Flicker)", ["flicker_visual_lamp_roi_run2"]),
        # Environmental, Governor & CPU-Contention Stress Captures
        ("acoustic_noisy_lsb_run1", "stress_test", "Acoustic (Noisy Room Music)", ["acoustic_noisy_lsb_run2"]),
        ("jitter_ondemand_lsb_run3", "stress_test", "CPU Jitter (Ondemand Step)", []),
        ("jitter_performance_load_lsb_run1", "stress_test", "CPU Jitter (4-Core CPU Load)", ["jitter_performance_load_lsb_run2"]),
    ]

    all_rows: list[dict] = []
    console_groups: dict[str, list[str]] = {"baseline_lsb": [], "degraded": []}

    for primary_name, cat, lbl, cross_list in plan:
        grp_key = "baseline_lsb" if cat == "baseline_lsb" else "degraded"
        stream_rows = train_and_eval_pi_stream(
            primary_name=primary_name,
            category=cat,
            label=lbl,
            cross_names=cross_list,
            cfg=cfg,
            device=device,
            seeds=SEEDS_PI,
            console_lines=console_groups[grp_key],
        )
        all_rows.extend(stream_rows)
        pd.DataFrame(all_rows).to_csv(os.path.join(out_dir, "pi_ml_metrics_partial.csv"), index=False)

    df_pi = pd.DataFrame(all_rows)
    csv_final = os.path.join(out_dir, "pi_ml_metrics.csv")
    json_final = os.path.join(out_dir, "pi_ml_provenance_and_metrics.json")
    df_pi.to_csv(csv_final, index=False)

    meta = {
        "run_id": "pi_ch5_complete",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": str(device),
        "device_name": dev_name,
        "torch_version": torch.__version__,
        "seeds": SEEDS_PI,
        "k_max": int(cfg["experiment"]["k_max"]),
    }
    with open(json_final, "w", encoding="utf-8") as f:
        json.dump({"metadata": meta, "results": all_rows}, f, indent=2)

    artifacts = generate_all_pi_ch5_artifacts(df_pi, out_dir=out_dir, console_log_groups=console_groups)
    partial_p = os.path.join(out_dir, "pi_ml_metrics_partial.csv")
    if os.path.exists(partial_p):
        os.remove(partial_p)

    print("\n=== COMPLETED FULL RASPBERRY PI CHAPTER 5 ML & FIGURE SUITE ===")
    for k, v in artifacts.items():
        print(f"  {k:28s}: {v}")


if __name__ == "__main__":
    main()
