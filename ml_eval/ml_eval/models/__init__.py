"""Predictor ladder: classical baselines, dilated 1D-CNN, GRU, and Causal RoPE Transformer."""

from .baselines import (
    MajorityBaseline,
    PersistenceBaseline,
    LagBaseline,
    CountingTablePredictor,
)
from .neural import (
    LogisticRegressionBit,
    DilatedCNN1D,
    BitGRU,
    CausalBitTransformer,
)

__all__ = [
    "MajorityBaseline",
    "PersistenceBaseline",
    "LagBaseline",
    "CountingTablePredictor",
    "LogisticRegressionBit",
    "DilatedCNN1D",
    "BitGRU",
    "CausalBitTransformer",
]
