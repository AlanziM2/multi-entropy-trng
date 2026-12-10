"""CLI runner for the 4-tier ML Next-Bit Predictability Suite (controls, Pi sources, and smoke tests)."""

from __future__ import annotations

import argparse
import glob
import os
import time
from datetime import datetime, timezone
import yaml
import torch

from .controls import ensure_controls
from .data import load_bit_file, chronological_split, cross_capture_split, eligible_targets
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
from .stats import EvalMetrics, score_predictions
from .train import fit_and_predict_neural
from .report import save_tables_and_plots


def evaluate_split_all_tiers(
    dataset_name: str,
    scenario: str,
    split,
    cfg: dict,
    device: torch.device,
    ckpt_dir: str,
    smoke: bool = False,
) -> list[EvalMetrics]:
    """Run all 4 tiers on the exact same eligible test targets split.test[k_max:]."""
    os.makedirs(ckpt_dir, exist_ok=True)
    k_max = split.k_max
    targets = eligible_targets(split.test, k_max)
    results: list[EvalMetrics] = []

    print(f"\n=== [{dataset_name} | {scenario}] train={split.train.size:,} val={split.val.size:,} test_targets={targets.size:,} ===")

    # --- Tier 1: Classical Baselines ---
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
    results.append(m_maj)
    print(f"  {m_maj.model:22s} | acc={m_maj.accuracy*100:6.2f}% | H_model={m_maj.h_model:.4f} | {m_maj.notes}")

    t0 = time.perf_counter()
    pers = PersistenceBaseline().fit(split.train, split.val, k_max=k_max)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    pers_preds = pers.predict(split.test, k_max=k_max)
    eval_s = time.perf_counter() - t1
    m_pers = score_predictions(
        dataset=dataset_name,
        scenario=scenario,
        model_name="Persistence",
        tier="Tier 1: Baseline",
        preds=pers_preds,
        targets=targets,
        majority_preds=maj_preds,
        fit_seconds=fit_s,
        eval_seconds=eval_s,
        notes="predicts b[t-1]",
    )
    results.append(m_pers)
    print(f"  {m_pers.model:22s} | acc={m_pers.accuracy*100:6.2f}% | H_model={m_pers.h_model:.4f}")

    b_cfg = cfg["baselines"]
    t0 = time.perf_counter()
    lag_m = LagBaseline(candidate_lags=b_cfg["candidate_lags"]).fit(split.train, split.val, k_max=k_max)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    lag_preds = lag_m.predict(split.test, k_max=k_max)
    eval_s = time.perf_counter() - t1
    m_lag = score_predictions(
        dataset=dataset_name,
        scenario=scenario,
        model_name="Lag-Best",
        tier="Tier 1: Baseline",
        preds=lag_preds,
        targets=targets,
        majority_preds=maj_preds,
        fit_seconds=fit_s,
        eval_seconds=eval_s,
        notes=f"lag={lag_m.best_lag}{'(inv)' if lag_m.invert else ''}",
    )
    results.append(m_lag)
    print(f"  {m_lag.model:22s} | acc={m_lag.accuracy*100:6.2f}% | H_model={m_lag.h_model:.4f} | {m_lag.notes}")

    t0 = time.perf_counter()
    cnt_m = CountingTablePredictor(
        candidate_orders=b_cfg["counting_orders"],
        laplace_alpha=b_cfg["laplace_alpha"],
    ).fit(split.train, split.val, k_max=k_max)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    cnt_preds = cnt_m.predict(split.test, k_max=k_max)
    eval_s = time.perf_counter() - t1
    m_cnt = score_predictions(
        dataset=dataset_name,
        scenario=scenario,
        model_name="Counting-Table",
        tier="Tier 1: Lookup",
        preds=cnt_preds,
        targets=targets,
        majority_preds=maj_preds,
        fit_seconds=fit_s,
        eval_seconds=eval_s,
        notes=f"order={cnt_m.best_order}",
    )
    results.append(m_cnt)
    print(f"  {m_cnt.model:22s} | acc={m_cnt.accuracy*100:6.2f}% | H_model={m_cnt.h_model:.4f} | {m_cnt.notes}")

    # --- Neural Models (Tiers 1b, 2, 3, 4) ---
    t_cfg = cfg["training"]
    seed = int(cfg["experiment"]["seed"])
    eval_bs = int(t_cfg["batch_size_eval"])

    lr_spec = t_cfg["logreg"]
    cnn_spec = t_cfg["cnn1d"]
    gru_spec = t_cfg["gru"]
    tf_spec = t_cfg["transformer"]

    neural_specs = [
        (
            f"LogReg-{lr_spec['context']}",
            "Tier 1b: Linear",
            LogisticRegressionBit(context=lr_spec["context"]),
            lr_spec["context"],
            lr_spec["lr"],
            lr_spec["weight_decay"],
            lr_spec["batch_size"],
            2 if smoke else lr_spec["max_epochs"],
            lr_spec["patience"],
            32,
        ),
        (
            f"DilatedCNN-{cnn_spec['context']}",
            "Tier 2: Local CNN",
            DilatedCNN1D(context=cnn_spec["context"], channels=cnn_spec["channels"]),
            cnn_spec["context"],
            cnn_spec["lr"],
            cnn_spec["weight_decay"],
            cnn_spec["batch_size"],
            2 if smoke else cnn_spec["max_epochs"],
            cnn_spec["patience"],
            cnn_spec.get("train_stride", 16),
        ),
        (
            f"GRU-{gru_spec['context']}",
            "Tier 3: Recurrent",
            BitGRU(
                context=gru_spec["context"],
                hidden_size=gru_spec["hidden_size"],
                num_layers=gru_spec["num_layers"],
            ),
            gru_spec["context"],
            gru_spec["lr"],
            gru_spec["weight_decay"],
            gru_spec["batch_size"],
            2 if smoke else gru_spec["max_epochs"],
            gru_spec["patience"],
            gru_spec["train_stride"],
        ),
        (
            f"CausalTransformer-{tf_spec['context']}",
            "Tier 4: Transformer",
            CausalBitTransformer(
                context=tf_spec["context"],
                d_model=tf_spec["d_model"],
                n_heads=tf_spec["n_heads"],
                n_layers=tf_spec["n_layers"],
                d_ff=tf_spec["d_ff"],
                dropout=tf_spec["dropout"],
            ),
            tf_spec["context"],
            tf_spec["lr"],
            tf_spec["weight_decay"],
            tf_spec["batch_size"],
            2 if smoke else tf_spec["max_epochs"],
            tf_spec["patience"],
            tf_spec["seq_stride"],
        ),
    ]

    for m_name, tier_label, net, ctx, lr, wd, bs, epochs, pat, stride in neural_specs:
        ckpt_path = os.path.join(ckpt_dir, f"{dataset_name}_{scenario}_{m_name}.pt")
        preds, fit_s, eval_s, info = fit_and_predict_neural(
            net,
            split,
            context=ctx,
            device=device,
            lr=lr,
            weight_decay=wd,
            batch_size=bs,
            max_epochs=epochs,
            patience=pat,
            seq_stride=stride,
            eval_batch_size=eval_bs,
            seed=seed,
            checkpoint_path=ckpt_path,
        )
        m_res = score_predictions(
            dataset=dataset_name,
            scenario=scenario,
            model_name=m_name,
            tier=tier_label,
            preds=preds,
            targets=targets,
            majority_preds=maj_preds,
            fit_seconds=fit_s,
            eval_seconds=eval_s,
            notes=f"best_ep={info['best_epoch']} val_acc={info['best_val_acc']*100:.2f}%",
        )
        results.append(m_res)
        print(
            f"  {m_res.model:22s} | acc={m_res.accuracy*100:6.2f}% | H_model={m_res.h_model:.4f} "
            f"| fit={fit_s:5.1f}s | {m_res.notes}"
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-tier ML predictability suite on TRNG bit streams.")
    parser.add_argument("--config", default="ml_eval/config/default.yaml")
    parser.add_argument("--controls", action="store_true", help="Generate and evaluate all 6 control/reference streams")
    parser.add_argument("--files", nargs="*", default=[], help="Specific .bin files (e.g. Raspberry Pi captures) to evaluate")
    parser.add_argument("--cross-pair", nargs=2, action="append", default=[], metavar=("RUN1_BIN", "RUN2_BIN"),
                        help="Train/validate on RUN1_BIN and evaluate frozen weights on unseen RUN2_BIN")
    parser.add_argument("--smoke", action="store_true", help="Fast 50k-bit smoke run to verify pipeline")
    parser.add_argument("--run-id", default=None, help="Output folder name inside results_dir")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Using device: {device} ({dev_name}) | PyTorch {torch.__version__}")
    if device.type == "cuda":
        # Verify GPU forward/backward sanity before running experiments
        probe = torch.randn(16, 16, device=device, requires_grad=True)
        (probe @ probe.T).sum().backward()
        torch.cuda.synchronize()

    exp = cfg["experiment"]
    k_max = int(exp["k_max"])
    n_ctrl = 50_000 if args.smoke else int(exp["n_samples_control"])

    run_id = args.run_id or datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    out_dir = os.path.join(cfg["paths"]["results_dir"], run_id)
    ckpt_dir = os.path.join(out_dir, "checkpoints")

    all_metrics: list[EvalMetrics] = []
    dataset_hashes: dict[str, str] = {}

    if args.controls or (not args.files and not args.cross_pair):
        raw_dir = cfg["paths"]["raw_dir"] if not args.smoke else os.path.join(cfg["paths"]["raw_dir"], "smoke")
        specs = ensure_controls(raw_dir=raw_dir, n_samples=n_ctrl, base_seed=int(exp["seed"]))
        for sp in specs:
            bits, sha = load_bit_file(sp.path)
            dataset_hashes[sp.name] = sha
            split = chronological_split(
                bits,
                k_max=k_max,
                train_frac=float(exp["train_frac"]),
                val_frac=float(exp["val_frac"]),
            )
            all_metrics.extend(
                evaluate_split_all_tiers(
                    sp.name,
                    "within_capture",
                    split,
                    cfg,
                    device,
                    ckpt_dir,
                    smoke=args.smoke,
                )
            )

    for pattern in args.files:
        for fpath in sorted(glob.glob(pattern) or [pattern]):
            name = os.path.splitext(os.path.basename(fpath))[0]
            bits, sha = load_bit_file(fpath)
            dataset_hashes[name] = sha
            split = chronological_split(
                bits,
                k_max=k_max,
                train_frac=float(exp["train_frac"]),
                val_frac=float(exp["val_frac"]),
            )
            all_metrics.extend(
                evaluate_split_all_tiers(
                    name,
                    "within_capture",
                    split,
                    cfg,
                    device,
                    ckpt_dir,
                    smoke=args.smoke,
                )
            )

    for run1_path, run2_path in args.cross_pair:
        n1 = os.path.splitext(os.path.basename(run1_path))[0]
        n2 = os.path.splitext(os.path.basename(run2_path))[0]
        b1, sha1 = load_bit_file(run1_path)
        b2, sha2 = load_bit_file(run2_path)
        if sha1 == sha2:
            raise ValueError(f"Duplicate capture files passed to --cross-pair: {run1_path} and {run2_path}")
        dataset_hashes[n1] = sha1
        dataset_hashes[n2] = sha2
        split = cross_capture_split(b1, b2, k_max=k_max)
        all_metrics.extend(
            evaluate_split_all_tiers(
                f"{n1}_to_{n2}",
                "cross_capture",
                split,
                cfg,
                device,
                ckpt_dir,
                smoke=args.smoke,
            )
        )

    run_meta = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": str(device),
        "device_name": dev_name,
        "torch_version": torch.__version__,
        "k_max": k_max,
        "smoke": args.smoke,
        "dataset_sha256": dataset_hashes,
    }
    outputs = save_tables_and_plots(all_metrics, out_dir=out_dir, run_meta=run_meta)
    print("\n=== Saved Evaluation Artifacts ===")
    for k, v in outputs.items():
        print(f"  {k:18s}: {v}")


if __name__ == "__main__":
    main()
