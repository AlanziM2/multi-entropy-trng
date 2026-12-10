"""Data validation, chronological boundary-purged splits, and on-demand causal windowing."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class SplitData:
    """Chronological bit partitions with boundary purging so no window crosses a split."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    k_max: int
    n_total: int
    train_range: tuple[int, int]
    val_range: tuple[int, int]
    test_range: tuple[int, int]

    @property
    def n_val_targets(self) -> int:
        return max(0, int(self.val.size) - self.k_max)

    @property
    def n_test_targets(self) -> int:
        return max(0, int(self.test.size) - self.k_max)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_bit_file(path: str, min_length: int = 2048) -> tuple[np.ndarray, str]:
    """Load a raw .bin file (1 byte per bit, values strictly 0 or 1) and return (bits, sha256)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Bit file not found: {path}")
    size = os.path.getsize(path)
    if size < min_length:
        raise ValueError(f"Bit file {path} has {size} bytes; need at least {min_length}.")
    bits = np.fromfile(path, dtype=np.uint8)
    if not np.all(bits <= 1):
        bad = np.unique(bits[bits > 1])[:5]
        raise ValueError(f"Invalid byte values {bad} in {path}; expected only 0 and 1.")
    return bits, sha256_file(path)


def chronological_split(
    bits: np.ndarray,
    k_max: int = 256,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> SplitData:
    """Split a single recording chronologically (70/15/15) and purge k_max samples after each cut.

    Let cut1 = int(N * train_frac) and cut2 = int(N * (train_frac + val_frac)).
    - train uses [0, cut1)
    - val   uses [cut1 + k_max, cut2)         (purges k_max boundary bits after train)
    - test  uses [cut2 + k_max, N)            (purges k_max boundary bits after val)

    Inside any partition P of length L, eligible targets are indices t in [k_max, L).
    Thus every model (regardless of context k <= k_max) scores the EXACT same targets.
    """
    if bits.ndim != 1 or bits.dtype != np.uint8:
        raise ValueError("bits must be a 1-D uint8 array")
    if not np.all(bits <= 1):
        raise ValueError("bits must contain only 0 and 1")

    n = int(bits.size)
    cut1 = int(n * train_frac)
    cut2 = int(n * (train_frac + val_frac))

    val_start = cut1 + k_max
    test_start = cut2 + k_max

    if cut1 <= 2 * k_max or (cut2 - val_start) <= k_max or (n - test_start) <= k_max:
        raise ValueError(
            f"Stream length {n} is too short for k_max={k_max} with boundary purging."
        )

    return SplitData(
        train=bits[:cut1].copy(),
        val=bits[val_start:cut2].copy(),
        test=bits[test_start:].copy(),
        k_max=k_max,
        n_total=n,
        train_range=(0, cut1),
        val_range=(val_start, cut2),
        test_range=(test_start, n),
    )


def cross_capture_split(
    train_val_bits: np.ndarray,
    heldout_test_bits: np.ndarray,
    k_max: int = 256,
    train_frac_of_first: float = 0.82,
) -> SplitData:
    """Split Capture 1 into chronological train/val (with k_max purge) and use Capture 2 as untouched test."""
    n1 = int(train_val_bits.size)
    n2 = int(heldout_test_bits.size)
    cut1 = int(n1 * train_frac_of_first)
    val_start = cut1 + k_max
    if cut1 <= 2 * k_max or (n1 - val_start) <= k_max or n2 <= 2 * k_max:
        raise ValueError("Captures are too short for cross-capture split with k_max.")

    return SplitData(
        train=train_val_bits[:cut1].copy(),
        val=train_val_bits[val_start:].copy(),
        test=heldout_test_bits.copy(),
        k_max=k_max,
        n_total=n1 + n2,
        train_range=(0, cut1),
        val_range=(val_start, n1),
        test_range=(0, n2),
    )


def eligible_targets(partition: np.ndarray, k_max: int) -> np.ndarray:
    """Return the exact ground-truth target array partition[k_max:] shared by all models."""
    return partition[k_max:]


class CausalWindowDataset(Dataset):
    """On-demand sliding-window dataset without materializing all float32 windows in RAM.

    For target index i in 0 .. len-1, the actual bit position in `partition` is t = offset + i,
    context is partition[t - context : t], and label is partition[t].
    """

    def __init__(
        self,
        partition: np.ndarray,
        context: int,
        k_max: int,
        stride: int = 1,
    ) -> None:
        if context < 1 or context > k_max:
            raise ValueError(f"context={context} must satisfy 1 <= context <= k_max ({k_max})")
        self.bits = np.ascontiguousarray(partition, dtype=np.uint8)
        self.context = context
        self.k_max = k_max
        self.indices = np.arange(k_max, self.bits.size, stride, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        t = int(self.indices[idx])
        window = self.bits[t - self.context : t]
        target = self.bits[t]
        return torch.from_numpy(window.copy()), torch.tensor(int(target), dtype=torch.long)


class CausalChunkDataset(Dataset):
    """Sequence-chunk dataset for fast causal Transformer/GRU teacher-forced training.

    Each item returns:
      x: bits[s : s + context]         (length = context)
      y: bits[s + 1 : s + context + 1] (next bit at every step, length = context)
    Used ONLY inside the training partition so zero validation/test data is ever touched.
    """

    def __init__(self, train_partition: np.ndarray, context: int, stride: int = 32) -> None:
        self.bits = np.ascontiguousarray(train_partition, dtype=np.uint8)
        self.context = context
        max_start = self.bits.size - (context + 1)
        if max_start < 0:
            raise ValueError("Training partition shorter than context + 1.")
        self.starts = np.arange(0, max_start + 1, stride, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.starts.size)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        s = int(self.starts[idx])
        x = self.bits[s : s + self.context]
        y = self.bits[s + 1 : s + self.context + 1]
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy()).long()


def iter_eval_windows(
    partition: np.ndarray,
    context: int,
    k_max: int,
    batch_size: int = 2048,
    device: torch.device | str = "cpu",
):
    """Fast vectorized minibatch generator over all eligible targets t in [k_max, len(partition))."""
    bits_t = torch.from_numpy(np.ascontiguousarray(partition, dtype=np.uint8)).to(device)
    n_targets = int(partition.size) - k_max
    offsets = torch.arange(-context, 0, device=device, dtype=torch.long)
    for start in range(0, n_targets, batch_size):
        end = min(start + batch_size, n_targets)
        t_idx = torch.arange(k_max + start, k_max + end, device=device, dtype=torch.long)
        win_idx = t_idx.unsqueeze(1) + offsets.unsqueeze(0)  # (B, context)
        windows = bits_t[win_idx]
        targets = bits_t[t_idx]
        yield windows, targets
