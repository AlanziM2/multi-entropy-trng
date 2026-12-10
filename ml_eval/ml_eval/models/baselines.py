"""Tier 1 classical baselines: Majority, Persistence, Validation-Selected Lag, and Order-k Counting Table."""

from __future__ import annotations

import numpy as np


def _rolling_pack_states(bits: np.ndarray, order: int) -> np.ndarray:
    """Compute integer context IDs in [0, 2^order) for every target position t >= order.

    Context for target t is bits[t - order : t], packed MSB-first into uint32.
    """
    n = int(bits.size)
    if n <= order:
        return np.empty(0, dtype=np.int64)
    state = np.zeros(n - order, dtype=np.int64)
    for j in range(order):
        state = (state << 1) | bits[j : n - order + j].astype(np.int64)
    return state


class MajorityBaseline:
    """Predicts the most frequent bit in the training split (ties broken to 0), frozen at test time."""

    name = "Majority"

    def __init__(self) -> None:
        self.majority_bit: int = 0
        self.train_p1: float = 0.5

    def fit(self, train_bits: np.ndarray, val_bits: np.ndarray | None = None, k_max: int = 256) -> "MajorityBaseline":
        p1 = float(np.mean(train_bits))
        self.train_p1 = p1
        self.majority_bit = 1 if p1 > 0.5 else 0
        return self

    def predict(self, partition: np.ndarray, k_max: int) -> np.ndarray:
        n_targets = int(partition.size) - k_max
        return np.full(n_targets, self.majority_bit, dtype=np.uint8)

    def predict_proba(self, partition: np.ndarray, k_max: int) -> np.ndarray:
        n_targets = int(partition.size) - k_max
        return np.full(n_targets, self.train_p1, dtype=np.float32)


class PersistenceBaseline:
    """Predicts the immediately preceding bit b[t - 1] without fitting."""

    name = "Persistence"

    def fit(self, train_bits: np.ndarray, val_bits: np.ndarray | None = None, k_max: int = 256) -> "PersistenceBaseline":
        return self

    def predict(self, partition: np.ndarray, k_max: int) -> np.ndarray:
        return partition[k_max - 1 : partition.size - 1].astype(np.uint8).copy()


class LagBaseline:
    """Selects best lag (and direct vs inverted polarity) exclusively on validation data, frozen for test."""

    name = "Lag-Best"

    def __init__(self, candidate_lags: list[int] | None = None) -> None:
        self.candidate_lags = candidate_lags or [1, 2, 3, 4, 8, 13, 16, 32, 64, 89, 128, 256]
        self.best_lag: int = 1
        self.invert: bool = False
        self.val_acc: float = 0.5

    def fit(self, train_bits: np.ndarray, val_bits: np.ndarray, k_max: int = 256) -> "LagBaseline":
        targets = val_bits[k_max:]
        best_score = -1.0
        for lag in self.candidate_lags:
            if lag > k_max:
                continue
            preds_direct = val_bits[k_max - lag : val_bits.size - lag]
            acc_direct = float(np.mean(preds_direct == targets))
            if acc_direct > best_score:
                best_score = acc_direct
                self.best_lag = lag
                self.invert = False
            acc_inv = 1.0 - acc_direct
            if acc_inv > best_score:
                best_score = acc_inv
                self.best_lag = lag
                self.invert = True
        self.val_acc = best_score
        return self

    def predict(self, partition: np.ndarray, k_max: int) -> np.ndarray:
        raw = partition[k_max - self.best_lag : partition.size - self.best_lag].astype(np.uint8)
        return (1 - raw) if self.invert else raw.copy()


class CountingTablePredictor:
    """Order-k Markov / N-gram lookup predictor with Laplace smoothing and validation order selection."""

    name = "Counting-Table"

    def __init__(
        self,
        candidate_orders: list[int] | None = None,
        laplace_alpha: float = 0.5,
    ) -> None:
        self.candidate_orders = candidate_orders or [1, 2, 4, 8, 12, 16]
        self.alpha = laplace_alpha
        self.best_order: int = 1
        self.fallback_bit: int = 0
        self.prob_one_table: np.ndarray | None = None
        self.pred_table: np.ndarray | None = None

    def _fit_order(self, train_bits: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray, int]:
        fallback = 1 if float(np.mean(train_bits)) > 0.5 else 0
        states = _rolling_pack_states(train_bits, order)
        y = train_bits[order:].astype(np.int64)
        n_states = 1 << order
        c0 = np.bincount(states[y == 0], minlength=n_states).astype(np.float64)
        c1 = np.bincount(states[y == 1], minlength=n_states).astype(np.float64)
        total = c0 + c1
        prob1 = (c1 + self.alpha) / (total + 2.0 * self.alpha)
        preds = np.where(c1 > c0, 1, np.where(c0 > c1, 0, fallback)).astype(np.uint8)
        return prob1.astype(np.float32), preds, fallback

    def fit(self, train_bits: np.ndarray, val_bits: np.ndarray, k_max: int = 256) -> "CountingTablePredictor":
        val_targets = val_bits[k_max:]
        best_val_acc = -1.0
        best_bundle = None
        for order in self.candidate_orders:
            if order > k_max:
                continue
            prob1, preds_tbl, fallback = self._fit_order(train_bits, order)
            # Evaluate on exact eligible validation targets [k_max .. len(val))
            val_slice = val_bits[k_max - order :]
            val_states = _rolling_pack_states(val_slice, order)
            val_preds = preds_tbl[val_states]
            acc = float(np.mean(val_preds == val_targets))
            if acc > best_val_acc:
                best_val_acc = acc
                best_bundle = (order, prob1, preds_tbl, fallback)

        assert best_bundle is not None
        self.best_order, self.prob_one_table, self.pred_table, self.fallback_bit = best_bundle
        return self

    def predict(self, partition: np.ndarray, k_max: int) -> np.ndarray:
        assert self.pred_table is not None
        order = self.best_order
        sub = partition[k_max - order :]
        states = _rolling_pack_states(sub, order)
        return self.pred_table[states].copy()

    def predict_proba(self, partition: np.ndarray, k_max: int) -> np.ndarray:
        assert self.prob_one_table is not None
        order = self.best_order
        sub = partition[k_max - order :]
        states = _rolling_pack_states(sub, order)
        return self.prob_one_table[states].copy()
