# Model definitions for the pre-trained demo predictors, copied unchanged from ml_eval/ml_eval/models/neural.py.
"""Neural next-bit predictors: Logistic Regression, Causal Dilated 1D-CNN, GRU, and Causal RoPE Transformer."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LogisticRegressionBit(nn.Module):
    """Linear next-bit predictor over centered {-1, +1} bit windows (window -> single logit)."""

    is_sequence_model = False

    def __init__(self, context: int = 256) -> None:
        super().__init__()
        self.context = context
        self.linear = nn.Linear(context, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, context) uint8/long in {0, 1} -> float in {-1, +1}
        xf = x.to(torch.float32) * 2.0 - 1.0
        return self.linear(xf).squeeze(-1)


class _CausalDilatedBlock(nn.Module):
    """Strictly causal left-padded residual 1D convolution block."""

    def __init__(self, channels: int, dilation: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.pad = 2 * dilation  # kernel_size = 3 -> left pad = (3 - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation)
        self.norm1 = nn.LayerNorm(channels)  # Per-timestep channel norm (strictly causal, zero time-axis leakage)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x, (self.pad, 0))
        h = self.conv1(h)
        h = self.norm1(h.transpose(1, 2)).transpose(1, 2)
        h = F.gelu(h)
        h = self.dropout(self.conv2(h))
        return x + h


class DilatedCNN1D(nn.Module):
    """Tier 2 Local/Multi-Scale Neural Predictor: Strictly causal dilated 1D-CNN (receptive field = 255)."""

    is_sequence_model = True

    def __init__(self, context: int = 256, channels: int = 96, dropout: float = 0.05) -> None:
        super().__init__()
        self.context = context
        self.in_proj = nn.Conv1d(1, channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            [_CausalDilatedBlock(channels, d, dropout=dropout) for d in (1, 2, 4, 8, 16, 32, 64)]
        )
        self.head = nn.Conv1d(channels, 1, kernel_size=1)

    def forward_sequence(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T) -> returns causal next-bit logits (B, T)
        xf = (x.to(torch.float32) * 2.0 - 1.0).unsqueeze(1)  # (B, 1, T)
        h = F.gelu(self.in_proj(xf))
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).squeeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Evaluate exact final next-bit logit for window x of shape (B, context)
        return self.forward_sequence(x)[:, -1]


class BitGRU(nn.Module):
    """Tier 3 Stateful Recurrent Predictor: 2-layer causal GRU."""

    is_sequence_model = True

    def __init__(
        self,
        context: int = 256,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.context = context
        self.emb = nn.Embedding(2, 32)
        self.gru = nn.GRU(
            input_size=32,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, 1)
        self._init_gru()

    def _init_gru(self) -> None:
        """Orthogonal recurrent weights + positive update-gate bias for long-horizon gradient flow."""
        for name, param in self.gru.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
                # PyTorch GRU bias layout: [reset, update, new] each of length hidden_size.
                # Positive update-gate bias (~2.0 -> z ~ 0.88) prevents (0.5)^89 vanishing memory.
                h = self.gru.hidden_size
                param.data[h : 2 * h].fill_(2.0)

    def forward_sequence(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x.long())
        out, _ = self.gru(h)
        return self.head(self.norm(out)).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_sequence(x)[:, -1]


class _RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) so attention heads index exact relative bit lags (e.g. t-13, t-89)."""

    def __init__(self, head_dim: int, max_seq_len: int = 1024, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)  # (max_seq_len, head_dim)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        d2 = x.shape[-1] // 2
        x1, x2 = x[..., :d2], x[..., d2:]
        return torch.cat((-x2, x1), dim=-1)

    def apply(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.shape[2]
        cos = self.cos_cached[:, :, :seq_len, :].to(dtype=q.dtype)
        sin = self.sin_cached[:, :, :seq_len, :].to(dtype=q.dtype)
        q_rot = (q * cos) + (self._rotate_half(q) * sin)
        k_rot = (k * cos) + (self._rotate_half(k) * sin)
        return q_rot, k_rot


class _CausalTransformerBlock(nn.Module):
    """Pre-LN Decoder-Only Transformer Block with RoPE + Learnable Causal Relative-Lag Bias."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, max_seq_len: int = 512, dropout: float = 0.05) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = dropout

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # General learnable causal relative-distance bias (initialized to zero across all lags 0..max_seq_len-1).
        self.rel_lag_bias = nn.Parameter(torch.zeros(n_heads, max_seq_len))
        idx = torch.arange(max_seq_len)
        lag = idx.unsqueeze(1) - idx.unsqueeze(0)
        self.register_buffer("_causal_ok", lag >= 0, persistent=False)
        self.register_buffer("_lag_clamped", lag.clamp(min=0, max=max_seq_len - 1), persistent=False)

        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def _build_causal_rel_mask(self, t: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        lag_c = self._lag_clamped[:t, :t]
        c_ok = self._causal_ok[:t, :t]
        bias = self.rel_lag_bias[:, lag_c].to(dtype=dtype)
        neg_inf = torch.finfo(dtype).min
        bias = bias.masked_fill(~c_ok.unsqueeze(0), neg_inf)
        return bias.unsqueeze(0)  # (1, n_heads, T, T)

    def forward(self, x: torch.Tensor, rope: _RotaryEmbedding) -> torch.Tensor:
        b, t, c = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(b, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, nh, T, hd)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = rope.apply(q, k)

        attn_mask = self._build_causal_rel_mask(t, dtype=q.dtype, device=q.device)
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, c)
        x = x + self.out_proj(attn_out)
        x = x + self.mlp(self.ln2(x))
        return x


class CausalBitTransformer(nn.Module):
    """Tier 4 Flagship Deep Attacker: 4-Layer Causal RoPE Decoder-Only Transformer."""

    is_sequence_model = True

    def __init__(
        self,
        context: int = 256,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 512,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.context = context
        self.tok_emb = nn.Embedding(2, d_model)
        # Local 3-bit causal conv stem gives immediate local parity/edge awareness to token embeddings
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=3)
        self.rope = _RotaryEmbedding(d_model // n_heads, max_seq_len=max(1024, context * 2))
        self.blocks = nn.ModuleList(
            [
                _CausalTransformerBlock(
                    d_model, n_heads, d_ff, max_seq_len=max(512, context + 16), dropout=dropout
                )
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward_sequence(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T) uint8/long in {0, 1}
        tok = self.tok_emb(x.long())  # (B, T, C)
        # Strictly left-padded causal 3-tap stem
        conv_in = F.pad(tok.transpose(1, 2), (2, 0))
        h = tok + 0.25 * F.gelu(self.local_conv(conv_in)).transpose(1, 2)
        for blk in self.blocks:
            h = blk(h, self.rope)
        h = self.ln_f(h)
        return self.head(h).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Predict next bit strictly after the final position of window x: (B, context) -> (B,)
        return self.forward_sequence(x)[:, -1]
