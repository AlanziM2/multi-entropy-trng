# ML Next-Bit Predictability Benchmark Results

- **Device:** `NVIDIA GeForce RTX 5070 Ti` (`2.11.0+cu128`)
- **Context ceiling (`k_max`):** `256` bits (chronological 70%/15%/15% split with `k_max` boundary purge)
- **Note on `H_model`:** `H_model = -log2(max(p_hat, 1 - p_hat))` is an empirical model-relative upper bound against the evaluated attacker family, reported alongside NIST SP 800-90B `H_min`.

| Dataset | Scenario | Model | Tier | Test Acc (%) | Adv vs 50% (pp) | Adv vs Maj (pp) | H_model (bits) | Fit (s) | Notes |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `dead_zeros_raw` | `within_capture` | Majority | Tier 1: Baseline | 100.00% | +50.00 | +0.00 | 0.0000 | 0.00 | maj_bit=0 (train_p1=0.0000) |
| `dead_zeros_raw` | `within_capture` | Persistence | Tier 1: Baseline | 100.00% | +50.00 | +0.00 | 0.0000 | 0.00 | predicts b[t-1] |
| `dead_zeros_raw` | `within_capture` | Lag-Best | Tier 1: Baseline | 100.00% | +50.00 | +0.00 | 0.0000 | 0.00 | lag=1 |
| `dead_zeros_raw` | `within_capture` | Counting-Table | Tier 1: Lookup | 100.00% | +50.00 | +0.00 | 0.0000 | 0.13 | order=1 |
| `dead_zeros_raw` | `within_capture` | LogReg-256 | Tier 1b: Linear | 100.00% | +50.00 | +0.00 | 0.0000 | 2.37 | best_ep=7 val_acc=100.00% |
| `dead_zeros_raw` | `within_capture` | DilatedCNN-256 | Tier 2: Local CNN | 100.00% | +50.00 | +0.00 | 0.0000 | 33.98 | best_ep=1 val_acc=100.00% |
| `dead_zeros_raw` | `within_capture` | GRU-256 | Tier 3: Recurrent | 100.00% | +50.00 | +0.00 | 0.0000 | 39.54 | best_ep=4 val_acc=100.00% |
| `dead_zeros_raw` | `within_capture` | CausalTransformer-256 | Tier 4: Transformer | 100.00% | +50.00 | +0.00 | 0.0000 | 170.40 | best_ep=15 val_acc=100.00% |
| `sha256_zeros` | `within_capture` | Majority | Tier 1: Baseline | 49.98% | -0.02 | +0.00 | 0.9994 | 0.00 | maj_bit=0 (train_p1=0.4994) |
| `sha256_zeros` | `within_capture` | Persistence | Tier 1: Baseline | 49.96% | -0.04 | -0.02 | 0.9988 | 0.00 | predicts b[t-1] |
| `sha256_zeros` | `within_capture` | Lag-Best | Tier 1: Baseline | 49.71% | -0.29 | -0.26 | 0.9917 | 0.00 | lag=8(inv) |
| `sha256_zeros` | `within_capture` | Counting-Table | Tier 1: Lookup | 50.23% | +0.23 | +0.26 | 0.9932 | 0.17 | order=4 |
| `sha256_zeros` | `within_capture` | LogReg-256 | Tier 1b: Linear | 50.08% | +0.08 | +0.10 | 0.9977 | 2.79 | best_ep=8 val_acc=49.95% |
| `sha256_zeros` | `within_capture` | DilatedCNN-256 | Tier 2: Local CNN | 49.98% | -0.02 | +0.01 | 0.9995 | 34.62 | best_ep=1 val_acc=49.92% |
| `sha256_zeros` | `within_capture` | GRU-256 | Tier 3: Recurrent | 50.02% | +0.02 | +0.04 | 0.9994 | 26.78 | best_ep=1 val_acc=50.05% |
| `sha256_zeros` | `within_capture` | CausalTransformer-256 | Tier 4: Transformer | 50.02% | +0.02 | +0.04 | 0.9994 | 60.41 | best_ep=2 val_acc=50.05% |
| `lcg_ansi_low4` | `within_capture` | Majority | Tier 1: Baseline | 50.00% | -0.00 | +0.00 | 1.0000 | 0.00 | maj_bit=0 (train_p1=0.5000) |
| `lcg_ansi_low4` | `within_capture` | Persistence | Tier 1: Baseline | 50.00% | +0.00 | +0.00 | 1.0000 | 0.00 | predicts b[t-1] |
| `lcg_ansi_low4` | `within_capture` | Lag-Best | Tier 1: Baseline | 100.00% | +50.00 | +50.00 | 0.0000 | 0.00 | lag=64 |
| `lcg_ansi_low4` | `within_capture` | Counting-Table | Tier 1: Lookup | 100.00% | +50.00 | +50.00 | 0.0000 | 0.14 | order=12 |
| `lcg_ansi_low4` | `within_capture` | LogReg-256 | Tier 1b: Linear | 50.00% | +0.00 | +0.00 | 1.0000 | 1.21 | best_ep=1 val_acc=50.00% |
| `lcg_ansi_low4` | `within_capture` | DilatedCNN-256 | Tier 2: Local CNN | 100.00% | +50.00 | +50.00 | 0.0000 | 34.79 | best_ep=1 val_acc=100.00% |
| `lcg_ansi_low4` | `within_capture` | GRU-256 | Tier 3: Recurrent | 100.00% | +50.00 | +50.00 | 0.0000 | 63.22 | best_ep=15 val_acc=100.00% |
| `lcg_ansi_low4` | `within_capture` | CausalTransformer-256 | Tier 4: Transformer | 100.00% | +50.00 | +50.00 | 0.0000 | 160.79 | best_ep=18 val_acc=100.00% |
| `waveform_compare` | `within_capture` | Majority | Tier 1: Baseline | 49.87% | -0.13 | +0.00 | 0.9964 | 0.00 | maj_bit=1 (train_p1=0.5001) |
| `waveform_compare` | `within_capture` | Persistence | Tier 1: Baseline | 82.21% | +32.21 | +32.33 | 0.2827 | 0.00 | predicts b[t-1] |
| `waveform_compare` | `within_capture` | Lag-Best | Tier 1: Baseline | 84.80% | +34.80 | +34.93 | 0.2379 | 0.00 | lag=2 |
| `waveform_compare` | `within_capture` | Counting-Table | Tier 1: Lookup | 86.87% | +36.87 | +36.99 | 0.2032 | 0.14 | order=12 |
| `waveform_compare` | `within_capture` | LogReg-256 | Tier 1b: Linear | 89.27% | +39.27 | +39.40 | 0.1637 | 2.18 | best_ep=7 val_acc=89.37% |
| `waveform_compare` | `within_capture` | DilatedCNN-256 | Tier 2: Local CNN | 89.79% | +39.79 | +39.91 | 0.1554 | 71.54 | best_ep=7 val_acc=89.81% |
| `waveform_compare` | `within_capture` | GRU-256 | Tier 3: Recurrent | 90.02% | +40.02 | +40.15 | 0.1517 | 52.91 | best_ep=7 val_acc=90.12% |
| `waveform_compare` | `within_capture` | CausalTransformer-256 | Tier 4: Transformer | 89.80% | +39.80 | +39.92 | 0.1553 | 166.63 | best_ep=19 val_acc=89.93% |
| `waveform_lsb` | `within_capture` | Majority | Tier 1: Baseline | 49.92% | -0.08 | +0.00 | 0.9977 | 0.00 | maj_bit=0 (train_p1=0.4995) |
| `waveform_lsb` | `within_capture` | Persistence | Tier 1: Baseline | 49.93% | -0.07 | +0.01 | 0.9981 | 0.00 | predicts b[t-1] |
| `waveform_lsb` | `within_capture` | Lag-Best | Tier 1: Baseline | 50.11% | +0.11 | +0.19 | 0.9969 | 0.00 | lag=128(inv) |
| `waveform_lsb` | `within_capture` | Counting-Table | Tier 1: Lookup | 49.93% | -0.07 | +0.01 | 0.9981 | 0.15 | order=1 |
| `waveform_lsb` | `within_capture` | LogReg-256 | Tier 1b: Linear | 49.97% | -0.03 | +0.05 | 0.9992 | 2.22 | best_ep=8 val_acc=49.85% |
| `waveform_lsb` | `within_capture` | DilatedCNN-256 | Tier 2: Local CNN | 49.91% | -0.09 | -0.01 | 0.9975 | 34.39 | best_ep=1 val_acc=50.00% |
| `waveform_lsb` | `within_capture` | GRU-256 | Tier 3: Recurrent | 49.88% | -0.12 | -0.04 | 0.9967 | 45.51 | best_ep=3 val_acc=49.93% |
| `waveform_lsb` | `within_capture` | CausalTransformer-256 | Tier 4: Transformer | 50.08% | +0.08 | +0.16 | 0.9977 | 50.63 | best_ep=1 val_acc=49.99% |
| `mt19937_lsb` | `within_capture` | Majority | Tier 1: Baseline | 50.06% | +0.06 | +0.00 | 0.9982 | 0.00 | maj_bit=1 (train_p1=0.5008) |
| `mt19937_lsb` | `within_capture` | Persistence | Tier 1: Baseline | 50.18% | +0.18 | +0.12 | 0.9949 | 0.00 | predicts b[t-1] |
| `mt19937_lsb` | `within_capture` | Lag-Best | Tier 1: Baseline | 49.74% | -0.26 | -0.32 | 0.9925 | 0.00 | lag=64 |
| `mt19937_lsb` | `within_capture` | Counting-Table | Tier 1: Lookup | 50.19% | +0.19 | +0.13 | 0.9945 | 0.16 | order=12 |
| `mt19937_lsb` | `within_capture` | LogReg-256 | Tier 1b: Linear | 50.20% | +0.20 | +0.14 | 0.9943 | 2.28 | best_ep=8 val_acc=50.05% |
| `mt19937_lsb` | `within_capture` | DilatedCNN-256 | Tier 2: Local CNN | 50.07% | +0.07 | +0.01 | 0.9980 | 34.33 | best_ep=1 val_acc=50.14% |
| `mt19937_lsb` | `within_capture` | GRU-256 | Tier 3: Recurrent | 50.07% | +0.07 | +0.01 | 0.9981 | 33.58 | best_ep=1 val_acc=49.95% |
| `mt19937_lsb` | `within_capture` | CausalTransformer-256 | Tier 4: Transformer | 50.06% | +0.06 | +0.00 | 0.9982 | 59.17 | best_ep=2 val_acc=49.95% |
| `urandom_ref` | `within_capture` | Majority | Tier 1: Baseline | 49.95% | -0.05 | +0.00 | 0.9985 | 0.00 | maj_bit=1 (train_p1=0.5000) |
| `urandom_ref` | `within_capture` | Persistence | Tier 1: Baseline | 50.06% | +0.06 | +0.11 | 0.9982 | 0.00 | predicts b[t-1] |
| `urandom_ref` | `within_capture` | Lag-Best | Tier 1: Baseline | 50.05% | +0.05 | +0.10 | 0.9985 | 0.00 | lag=2(inv) |
| `urandom_ref` | `within_capture` | Counting-Table | Tier 1: Lookup | 49.99% | -0.01 | +0.04 | 0.9996 | 0.15 | order=12 |
| `urandom_ref` | `within_capture` | LogReg-256 | Tier 1b: Linear | 49.93% | -0.07 | -0.02 | 0.9981 | 2.46 | best_ep=8 val_acc=49.98% |
| `urandom_ref` | `within_capture` | DilatedCNN-256 | Tier 2: Local CNN | 50.14% | +0.14 | +0.19 | 0.9960 | 32.75 | best_ep=2 val_acc=50.24% |
| `urandom_ref` | `within_capture` | GRU-256 | Tier 3: Recurrent | 49.97% | -0.03 | +0.02 | 0.9990 | 26.26 | best_ep=1 val_acc=50.08% (stride=4) |
| `urandom_ref` | `within_capture` | CausalTransformer-256 | Tier 4: Transformer | 49.98% | -0.02 | +0.04 | 0.9995 | 81.88 | best_ep=5 val_acc=50.34% |
