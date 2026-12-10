"""Metrics, paired baseline uncertainty, binomial tests, and empirical model-implied entropy H_model."""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
import numpy as np
from scipy.stats import binomtest


@dataclass(frozen=True)
class EvalMetrics:
    dataset: str
    scenario: str
    model: str
    tier: str
    n_targets: int
    test_ones_rate: float
    accuracy: float
    adv_over_50: float
    adv_over_majority: float
    paired_ci99_low: float
    paired_ci99_high: float
    binom_p_one_sided: float
    h_model: float
    h_model_u99: float
    fit_seconds: float
    eval_seconds: float
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def compute_h_model(p_hat: float) -> float:
    """Empirical model-implied entropy H_model = -log2(max(p_hat, 1 - p_hat)), capped to [0.0, 1.0].

    Labelled explicitly as an empirical model-relative upper bound against the evaluated attacker family,
    NOT a certified replacement for NIST SP 800-90B min-entropy in keygen.py.
    """
    p_eff = min(max(p_hat, 1.0 - p_hat), 1.0 - 1e-12)
    return float(max(0.0, -math.log2(p_eff)))


def paired_block_ci99(
    model_correct: np.ndarray,
    baseline_correct: np.ndarray,
    block_size: int = 256,
) -> tuple[float, float]:
    """99% two-sided confidence interval for E[model_correct - baseline_correct] using non-overlapping block means."""
    diff = model_correct.astype(np.float64) - baseline_correct.astype(np.float64)
    n = diff.size
    n_blocks = n // block_size
    if n_blocks < 10:
        se = float(np.std(diff, ddof=1) / math.sqrt(max(1, n)))
        mean_d = float(np.mean(diff))
        return mean_d - 2.5758 * se, mean_d + 2.5758 * se

    trimmed = diff[: n_blocks * block_size].reshape(n_blocks, block_size)
    block_means = trimmed.mean(axis=1)
    mean_d = float(np.mean(diff))
    se = float(np.std(block_means, ddof=1) / math.sqrt(n_blocks))
    return mean_d - 2.5758 * se, mean_d + 2.5758 * se


def score_predictions(
    *,
    dataset: str,
    scenario: str,
    model_name: str,
    tier: str,
    preds: np.ndarray,
    targets: np.ndarray,
    majority_preds: np.ndarray,
    fit_seconds: float,
    eval_seconds: float,
    notes: str = "",
) -> EvalMetrics:
    if preds.shape != targets.shape or majority_preds.shape != targets.shape:
        raise ValueError("Predictions, majority baseline, and targets must have identical shapes.")

    n = int(targets.size)
    correct = (preds == targets)
    maj_correct = (majority_preds == targets)

    k_correct = int(correct.sum())
    acc = k_correct / n
    maj_acc = float(maj_correct.mean())

    ci_lo, ci_hi = paired_block_ci99(correct, maj_correct, block_size=256)
    btest = binomtest(k_correct, n, p=0.5, alternative="greater")

    # Normal upper 99% bound on accuracy for conservative H_model_u99 diagnostic
    se_acc = math.sqrt(max(acc * (1.0 - acc), 1e-9) / n)
    p_u99 = min(1.0 - 1e-12, max(0.5, acc + 2.5758 * se_acc))

    return EvalMetrics(
        dataset=dataset,
        scenario=scenario,
        model=model_name,
        tier=tier,
        n_targets=n,
        test_ones_rate=float(targets.mean()),
        accuracy=acc,
        adv_over_50=acc - 0.5,
        adv_over_majority=acc - maj_acc,
        paired_ci99_low=ci_lo,
        paired_ci99_high=ci_hi,
        binom_p_one_sided=float(btest.pvalue),
        h_model=compute_h_model(acc),
        h_model_u99=float(max(0.0, -math.log2(p_u99))),
        fit_seconds=fit_seconds,
        eval_seconds=eval_seconds,
        notes=notes,
    )
