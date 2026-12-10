# ML Next-Bit Predictability Benchmark Results

- **Device:** `NVIDIA GeForce RTX 5070 Ti` (`2.11.0+cu128`)
- **Context ceiling (`k_max`):** `256` bits (chronological 70%/15%/15% split with `k_max` boundary purge)
- **Note on `H_model`:** `H_model = -log2(max(p_hat, 1 - p_hat))` is an empirical model-relative upper bound against the evaluated attacker family, reported alongside NIST SP 800-90B `H_min`.

| Dataset | Scenario | Model | Tier | Test Acc (%) | Adv vs 50% (pp) | Adv vs Maj (pp) | H_model (bits) | Fit (s) | Notes |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `bias_55` | `within_capture` | Majority | Tier 1: Baseline | 54.91% | +4.91 | +0.00 | 0.8648 | 0.00 | maj_bit=1 (train_p1=0.5485) |
| `bias_55` | `within_capture` | Persistence | Tier 1: Baseline | 50.41% | +0.41 | -4.51 | 0.9883 | 0.00 | predicts b[t-1] |
| `bias_55` | `within_capture` | Lag-Best | Tier 1: Baseline | 50.68% | +0.68 | -4.23 | 0.9805 | 0.00 | lag=4 |
| `bias_55` | `within_capture` | Counting-Table | Tier 1: Lookup | 54.91% | +4.91 | +0.00 | 0.8648 | 0.17 | order=1 |
| `bias_55` | `within_capture` | LogReg-256 | Tier 1b: Linear | 54.91% | +4.91 | -0.00 | 0.8648 | 2.55 | best_ep=8 val_acc=55.01% |
| `bias_55` | `within_capture` | DilatedCNN-256 | Tier 2: Local CNN | 54.91% | +4.91 | +0.00 | 0.8648 | 38.38 | best_ep=3 val_acc=55.01% |
| `bias_55` | `within_capture` | GRU-256 | Tier 3: Recurrent | 54.91% | +4.91 | +0.00 | 0.8648 | 34.89 | best_ep=3 val_acc=55.01% (stride=4) |
| `bias_55` | `within_capture` | CausalTransformer-256 | Tier 4: Transformer | 54.91% | +4.91 | +0.00 | 0.8648 | 75.95 | best_ep=4 val_acc=55.01% |
| `markov_55` | `within_capture` | Majority | Tier 1: Baseline | 50.21% | +0.21 | +0.00 | 0.9939 | 0.00 | maj_bit=0 (train_p1=0.4991) |
| `markov_55` | `within_capture` | Persistence | Tier 1: Baseline | 54.99% | +4.99 | +4.77 | 0.8629 | 0.00 | predicts b[t-1] |
| `markov_55` | `within_capture` | Lag-Best | Tier 1: Baseline | 54.99% | +4.99 | +4.77 | 0.8629 | 0.00 | lag=1 |
| `markov_55` | `within_capture` | Counting-Table | Tier 1: Lookup | 54.99% | +4.99 | +4.77 | 0.8629 | 0.17 | order=1 |
| `markov_55` | `within_capture` | LogReg-256 | Tier 1b: Linear | 54.99% | +4.99 | +4.77 | 0.8628 | 2.53 | best_ep=8 val_acc=54.85% |
| `markov_55` | `within_capture` | DilatedCNN-256 | Tier 2: Local CNN | 54.99% | +4.99 | +4.77 | 0.8629 | 49.75 | best_ep=5 val_acc=54.85% |
| `markov_55` | `within_capture` | GRU-256 | Tier 3: Recurrent | 54.99% | +4.99 | +4.77 | 0.8629 | 38.27 | best_ep=4 val_acc=54.85% (stride=4) |
| `markov_55` | `within_capture` | CausalTransformer-256 | Tier 4: Transformer | 54.99% | +4.99 | +4.77 | 0.8629 | 51.39 | best_ep=1 val_acc=54.85% |
| `lag_13` | `within_capture` | Majority | Tier 1: Baseline | 49.77% | -0.23 | +0.00 | 0.9933 | 0.00 | maj_bit=1 (train_p1=0.5001) |
| `lag_13` | `within_capture` | Persistence | Tier 1: Baseline | 49.88% | -0.12 | +0.12 | 0.9967 | 0.00 | predicts b[t-1] |
| `lag_13` | `within_capture` | Lag-Best | Tier 1: Baseline | 59.93% | +9.93 | +10.16 | 0.7387 | 0.00 | lag=13 |
| `lag_13` | `within_capture` | Counting-Table | Tier 1: Lookup | 54.82% | +4.82 | +5.05 | 0.8672 | 0.19 | order=16 |
| `lag_13` | `within_capture` | LogReg-256 | Tier 1b: Linear | 59.93% | +9.93 | +10.16 | 0.7387 | 2.68 | best_ep=8 val_acc=59.72% |
| `lag_13` | `within_capture` | DilatedCNN-256 | Tier 2: Local CNN | 59.93% | +9.93 | +10.16 | 0.7387 | 32.82 | best_ep=2 val_acc=59.72% |
| `lag_13` | `within_capture` | GRU-256 | Tier 3: Recurrent | 59.91% | +9.91 | +10.14 | 0.7391 | 50.51 | best_ep=7 val_acc=59.71% (stride=4) |
| `lag_13` | `within_capture` | CausalTransformer-256 | Tier 4: Transformer | 59.93% | +9.93 | +10.16 | 0.7387 | 74.40 | best_ep=4 val_acc=59.72% |
| `lfsr_16` | `within_capture` | Majority | Tier 1: Baseline | 49.97% | -0.03 | +0.00 | 0.9992 | 0.00 | maj_bit=0 (train_p1=0.5000) |
| `lfsr_16` | `within_capture` | Persistence | Tier 1: Baseline | 49.97% | -0.03 | -0.01 | 0.9990 | 0.00 | predicts b[t-1] |
| `lfsr_16` | `within_capture` | Lag-Best | Tier 1: Baseline | 50.00% | +0.00 | +0.03 | 0.9999 | 0.00 | lag=8 |
| `lfsr_16` | `within_capture` | Counting-Table | Tier 1: Lookup | 100.00% | +50.00 | +50.03 | 0.0000 | 0.17 | order=16 |
| `lfsr_16` | `within_capture` | LogReg-256 | Tier 1b: Linear | 50.06% | +0.06 | +0.09 | 0.9983 | 2.50 | best_ep=8 val_acc=49.83% |
| `lfsr_16` | `within_capture` | DilatedCNN-256 | Tier 2: Local CNN | 49.96% | -0.04 | -0.01 | 0.9988 | 27.57 | best_ep=1 val_acc=50.00% |
| `lfsr_16` | `within_capture` | GRU-256 | Tier 3: Recurrent | 100.00% | +50.00 | +50.03 | 0.0000 | 56.12 | best_ep=8 val_acc=100.00% (stride=4) |
| `lfsr_16` | `within_capture` | CausalTransformer-256 | Tier 4: Transformer | 50.03% | +0.03 | +0.06 | 0.9992 | 51.58 | best_ep=1 val_acc=50.02% |
| `xor_13_89` | `within_capture` | Majority | Tier 1: Baseline | 49.98% | -0.02 | +0.00 | 0.9993 | 0.00 | maj_bit=1 (train_p1=0.5004) |
| `xor_13_89` | `within_capture` | Persistence | Tier 1: Baseline | 49.90% | -0.10 | -0.07 | 0.9971 | 0.00 | predicts b[t-1] |
| `xor_13_89` | `within_capture` | Lag-Best | Tier 1: Baseline | 50.02% | +0.02 | +0.04 | 0.9996 | 0.00 | lag=256 |
| `xor_13_89` | `within_capture` | Counting-Table | Tier 1: Lookup | 49.90% | -0.10 | -0.07 | 0.9971 | 0.17 | order=1 |
| `xor_13_89` | `within_capture` | LogReg-256 | Tier 1b: Linear | 49.77% | -0.23 | -0.21 | 0.9933 | 2.35 | best_ep=8 val_acc=49.91% |
| `xor_13_89` | `within_capture` | DilatedCNN-256 | Tier 2: Local CNN | 85.00% | +35.00 | +35.02 | 0.2345 | 63.65 | best_ep=9 val_acc=85.03% |
| `xor_13_89` | `within_capture` | GRU-256 | Tier 3: Recurrent | 49.93% | -0.07 | -0.05 | 0.9980 | 30.70 | best_ep=2 val_acc=50.10% (stride=4) |
| `xor_13_89` | `within_capture` | CausalTransformer-256 | Tier 4: Transformer | 85.00% | +35.00 | +35.02 | 0.2345 | 107.21 | best_ep=8 val_acc=85.03% |
| `urandom_ref` | `within_capture` | Majority | Tier 1: Baseline | 49.95% | -0.05 | +0.00 | 0.9985 | 0.00 | maj_bit=1 (train_p1=0.5000) |
| `urandom_ref` | `within_capture` | Persistence | Tier 1: Baseline | 50.06% | +0.06 | +0.11 | 0.9982 | 0.00 | predicts b[t-1] |
| `urandom_ref` | `within_capture` | Lag-Best | Tier 1: Baseline | 50.05% | +0.05 | +0.10 | 0.9985 | 0.00 | lag=2(inv) |
| `urandom_ref` | `within_capture` | Counting-Table | Tier 1: Lookup | 49.99% | -0.01 | +0.04 | 0.9996 | 0.15 | order=12 |
| `urandom_ref` | `within_capture` | LogReg-256 | Tier 1b: Linear | 49.93% | -0.07 | -0.02 | 0.9981 | 2.46 | best_ep=8 val_acc=49.98% |
| `urandom_ref` | `within_capture` | DilatedCNN-256 | Tier 2: Local CNN | 50.14% | +0.14 | +0.19 | 0.9960 | 32.75 | best_ep=2 val_acc=50.24% |
| `urandom_ref` | `within_capture` | GRU-256 | Tier 3: Recurrent | 49.97% | -0.03 | +0.02 | 0.9990 | 26.26 | best_ep=1 val_acc=50.08% (stride=4) |
| `urandom_ref` | `within_capture` | CausalTransformer-256 | Tier 4: Transformer | 49.98% | -0.02 | +0.04 | 0.9995 | 81.88 | best_ep=5 val_acc=50.34% |
