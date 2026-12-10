# Unified Multi-Seed ML Predictability Results (v2)

- **Run ID:** `ch5_final_v2` (`2026-11-30T20:09:44+00:00`)
- **Hardware:** `NVIDIA GeForce RTX 5070 Ti` (`PyTorch 2.11.0+cu128`)
- **Protocol:** Single-pass unified run; 1,000,000-bit streams; chronological 70%/15%/15% split with `k_max=256` boundary purge; multi-seed median & range reported across predefined seeds.
- **Note on Periodic vs. Non-Repeating Controls:** `lfsr_16` (period 65,535) and `lcg_ansi_low4` (period 64) repeat within 1,000,000 bits and therefore test periodic sequence memorization/lookup. `lfsr_31` ($x^{31}+x^{28}+1$, period 2,147,483,647) never repeats inside 1,000,000 bits and tests genuine algebraic recurrence learning.

## 1. Core Control & Reference Streams (Median Test Accuracy % and [Min, Max] Across Seeds)

| Stream | Model | Tier | Seeds | Median Acc (%) | Seed Range (%) | H_model (med) | Mean Fit (s) |
|---|---|---|---:|---:|---:|---:|---:|
| `bias_55` | Majority | Tier 1: Baseline | 1 | 54.91% | det. | 0.8648 | 0.0 |
| `bias_55` | Persistence | Tier 1: Baseline | 1 | 50.41% | det. | 0.9883 | 0.0 |
| `bias_55` | Lag-Best | Tier 1: Baseline | 1 | 50.68% | det. | 0.9805 | 0.0 |
| `bias_55` | Counting-Table | Tier 1: Lookup | 1 | 54.91% | det. | 0.8648 | 0.2 |
| `bias_55` | LogReg-256 | Tier 1b: Linear | 3 | 54.91% | [54.91, 54.91] | 0.8648 | 2.5 |
| `bias_55` | DilatedCNN-256 | Tier 2: Local CNN | 3 | 54.91% | [54.91, 54.91] | 0.8648 | 81.5 |
| `bias_55` | GRU-256 | Tier 3: Recurrent | 3 | 54.91% | [54.91, 54.91] | 0.8648 | 46.1 |
| `bias_55` | CausalTransformer-256 | Tier 4: Transformer | 3 | 54.91% | [54.91, 54.91] | 0.8648 | 174.3 |
| `markov_55` | Majority | Tier 1: Baseline | 1 | 50.21% | det. | 0.9939 | 0.0 |
| `markov_55` | Persistence | Tier 1: Baseline | 1 | 54.99% | det. | 0.8629 | 0.0 |
| `markov_55` | Lag-Best | Tier 1: Baseline | 1 | 54.99% | det. | 0.8629 | 0.0 |
| `markov_55` | Counting-Table | Tier 1: Lookup | 1 | 54.99% | det. | 0.8629 | 0.2 |
| `markov_55` | LogReg-256 | Tier 1b: Linear | 3 | 54.99% | [54.99, 54.99] | 0.8628 | 2.5 |
| `markov_55` | DilatedCNN-256 | Tier 2: Local CNN | 3 | 54.99% | [54.99, 54.99] | 0.8629 | 82.6 |
| `markov_55` | GRU-256 | Tier 3: Recurrent | 3 | 54.99% | [54.99, 54.99] | 0.8629 | 42.2 |
| `markov_55` | CausalTransformer-256 | Tier 4: Transformer | 3 | 54.99% | [54.99, 54.99] | 0.8629 | 190.2 |
| `lag_13` | Majority | Tier 1: Baseline | 1 | 49.77% | det. | 0.9933 | 0.0 |
| `lag_13` | Persistence | Tier 1: Baseline | 1 | 49.88% | det. | 0.9967 | 0.0 |
| `lag_13` | Lag-Best | Tier 1: Baseline | 1 | 59.93% | det. | 0.7387 | 0.0 |
| `lag_13` | Counting-Table | Tier 1: Lookup | 1 | 54.82% | det. | 0.8672 | 0.2 |
| `lag_13` | LogReg-256 | Tier 1b: Linear | 3 | 59.93% | [59.93, 59.93] | 0.7387 | 3.0 |
| `lag_13` | DilatedCNN-256 | Tier 2: Local CNN | 3 | 59.93% | [59.93, 59.93] | 0.7387 | 85.6 |
| `lag_13` | GRU-256 | Tier 3: Recurrent | 3 | 59.93% | [59.93, 59.93] | 0.7387 | 44.6 |
| `lag_13` | CausalTransformer-256 | Tier 4: Transformer | 3 | 59.93% | [59.93, 59.93] | 0.7387 | 187.0 |
| `lfsr_16` | Majority | Tier 1: Baseline | 1 | 49.97% | det. | 0.9992 | 0.0 |
| `lfsr_16` | Persistence | Tier 1: Baseline | 1 | 49.97% | det. | 0.9990 | 0.0 |
| `lfsr_16` | Lag-Best | Tier 1: Baseline | 1 | 50.00% | det. | 0.9999 | 0.0 |
| `lfsr_16` | Counting-Table | Tier 1: Lookup | 1 | 100.00% | det. | 0.0000 | 0.2 |
| `lfsr_16` | LogReg-256 | Tier 1b: Linear | 3 | 49.96% | [49.71, 50.01] | 0.9987 | 2.3 |
| `lfsr_16` | DilatedCNN-256 | Tier 2: Local CNN | 3 | 50.11% | [50.11, 100.00] | 0.9969 | 93.8 |
| `lfsr_16` | GRU-256 | Tier 3: Recurrent | 3 | 49.94% | [49.76, 50.03] | 0.9981 | 37.2 |
| `lfsr_16` | CausalTransformer-256 | Tier 4: Transformer | 3 | 50.03% | [49.83, 50.03] | 0.9992 | 189.5 |
| `lfsr_31` | Majority | Tier 1: Baseline | 1 | 50.13% | det. | 0.9964 | 0.0 |
| `lfsr_31` | Persistence | Tier 1: Baseline | 1 | 49.85% | det. | 0.9955 | 0.0 |
| `lfsr_31` | Lag-Best | Tier 1: Baseline | 1 | 49.86% | det. | 0.9959 | 0.0 |
| `lfsr_31` | Counting-Table | Tier 1: Lookup | 1 | 50.03% | det. | 0.9992 | 0.2 |
| `lfsr_31` | LogReg-256 | Tier 1b: Linear | 5 | 49.90% | [49.74, 49.94] | 0.9972 | 2.7 |
| `lfsr_31` | DilatedCNN-256 | Tier 2: Local CNN | 5 | 100.00% | [100.00, 100.00] | 0.0000 | 85.9 |
| `lfsr_31` | GRU-256 | Tier 3: Recurrent | 5 | 99.99% | [99.99, 100.00] | 0.0001 | 47.3 |
| `lfsr_31` | CausalTransformer-256 | Tier 4: Transformer | 5 | 100.00% | [100.00, 100.00] | 0.0000 | 206.9 |
| `xor_13_89` | Majority | Tier 1: Baseline | 1 | 49.98% | det. | 0.9993 | 0.0 |
| `xor_13_89` | Persistence | Tier 1: Baseline | 1 | 49.90% | det. | 0.9971 | 0.0 |
| `xor_13_89` | Lag-Best | Tier 1: Baseline | 1 | 50.02% | det. | 0.9996 | 0.0 |
| `xor_13_89` | Counting-Table | Tier 1: Lookup | 1 | 49.90% | det. | 0.9971 | 0.2 |
| `xor_13_89` | LogReg-256 | Tier 1b: Linear | 5 | 49.83% | [49.73, 49.91] | 0.9951 | 2.5 |
| `xor_13_89` | DilatedCNN-256 | Tier 2: Local CNN | 5 | 85.00% | [85.00, 85.00] | 0.2345 | 81.5 |
| `xor_13_89` | GRU-256 | Tier 3: Recurrent | 5 | 49.98% | [49.93, 50.04] | 0.9994 | 34.8 |
| `xor_13_89` | CausalTransformer-256 | Tier 4: Transformer | 5 | 85.00% | [50.00, 85.00] | 0.2345 | 201.4 |
| `urandom_ref` | Majority | Tier 1: Baseline | 1 | 49.95% | det. | 0.9985 | 0.0 |
| `urandom_ref` | Persistence | Tier 1: Baseline | 1 | 50.06% | det. | 0.9982 | 0.0 |
| `urandom_ref` | Lag-Best | Tier 1: Baseline | 1 | 50.05% | det. | 0.9985 | 0.0 |
| `urandom_ref` | Counting-Table | Tier 1: Lookup | 1 | 49.99% | det. | 0.9996 | 0.2 |
| `urandom_ref` | LogReg-256 | Tier 1b: Linear | 3 | 49.95% | [49.94, 49.97] | 0.9986 | 2.5 |
| `urandom_ref` | DilatedCNN-256 | Tier 2: Local CNN | 3 | 50.09% | [50.01, 50.12] | 0.9974 | 82.1 |
| `urandom_ref` | GRU-256 | Tier 3: Recurrent | 3 | 50.05% | [50.03, 50.05] | 0.9986 | 36.0 |
| `urandom_ref` | CausalTransformer-256 | Tier 4: Transformer | 3 | 50.02% | [49.79, 50.05] | 0.9994 | 185.3 |
