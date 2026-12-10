"""Unit tests verifying split boundary purging, identical targets, strict causality, and metric math."""

from __future__ import annotations

import os
import tempfile
import numpy as np
import pytest
import torch

from ml_eval.data import load_bit_file, chronological_split, eligible_targets, iter_eval_windows
from ml_eval.models import (
    MajorityBaseline,
    PersistenceBaseline,
    LagBaseline,
    CountingTablePredictor,
    DilatedCNN1D,
    BitGRU,
    CausalBitTransformer,
)
from ml_eval.stats import compute_h_model


def test_reject_invalid_bit_values():
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tmp:
        path = tmp.name
    try:
        bad = np.zeros(4096, dtype=np.uint8)
        bad[100] = 2
        bad.tofile(path)
        with pytest.raises(ValueError, match="Invalid byte values"):
            load_bit_file(path)
    finally:
        os.remove(path)


def test_boundary_purging_and_identical_targets():
    n = 20_000
    k_max = 256
    # Encode unique marker pattern at split borders to confirm purge excludes boundary windows
    rng = np.random.default_rng(42)
    bits = rng.integers(0, 2, size=n, dtype=np.uint8)
    split = chronological_split(bits, k_max=k_max, train_frac=0.70, val_frac=0.15)

    assert split.train_range == (0, 14_000)
    assert split.val_range == (14_000 + k_max, 17_000)
    assert split.test_range == (17_000 + k_max, 20_000)

    # First window of validation starts at split.val[0], which is 14_256 >= 14_000 (zero overlap with train)
    assert split.val_range[0] - split.train_range[1] == k_max
    assert split.test_range[0] - split.val_range[1] == k_max

    targets = eligible_targets(split.test, k_max=k_max)
    maj = MajorityBaseline().fit(split.train, split.val, k_max=k_max)
    pers = PersistenceBaseline().fit(split.train, split.val, k_max=k_max)
    lag = LagBaseline().fit(split.train, split.val, k_max=k_max)
    cnt = CountingTablePredictor(candidate_orders=[1, 4, 8]).fit(split.train, split.val, k_max=k_max)

    for m in (maj, pers, lag, cnt):
        p = m.predict(split.test, k_max=k_max)
        assert p.shape == targets.shape

    # Confirm iter_eval_windows yields exact same targets for shorter context models (e.g. context=64 vs 256)
    t_64 = torch.cat([y for _, y in iter_eval_windows(split.test, context=64, k_max=k_max)]).numpy()
    t_256 = torch.cat([y for _, y in iter_eval_windows(split.test, context=256, k_max=k_max)]).numpy()
    assert np.array_equal(t_64, targets)
    assert np.array_equal(t_256, targets)


@pytest.mark.parametrize("model_cls", [DilatedCNN1D, BitGRU, CausalBitTransformer])
def test_strict_sequence_causality_no_future_leakage(model_cls):
    """Mutating future bits j > t in forward_sequence(x) MUST NOT change logits at position <= t."""
    torch.manual_seed(123)
    model = model_cls(context=64)
    model.eval()

    x1 = torch.randint(0, 2, (4, 64), dtype=torch.uint8)
    x2 = x1.clone()
    # Completely flip all bits from index 32..63
    x2[:, 32:] = 1 - x2[:, 32:]

    with torch.no_grad():
        out1 = model.forward_sequence(x1)
        out2 = model.forward_sequence(x2)

    # Positions 0..31 depend ONLY on x[:, :32], so logits[:, :32] must match to floating-point precision
    assert torch.allclose(out1[:, :32], out2[:, :32], atol=1e-5), (
        f"Future leakage detected in {model_cls.__name__}!"
    )


def test_h_model_formula():
    assert abs(compute_h_model(0.5) - 1.0) < 1e-9
    assert abs(compute_h_model(0.75) - (-np.log2(0.75))) < 1e-9
    # Symmetric around 0.5 per -log2(max(p, 1-p))
    assert abs(compute_h_model(0.492) - compute_h_model(0.508)) < 1e-9
