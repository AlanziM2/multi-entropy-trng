# Updated Proposed Ideas: Chapter 5 ML Evaluation & Capture Improvements

**Date:** 2026-11-29
**Status:** Proposed roadmap (complements and revises `proposed_code/README.md` and `docs/ml_eval_plan.md`; existing files are kept intact for reference).

---

## 1. Purpose of This Update

Earlier review passes introduced useful safeguards (such as boundary purging between splits and HKDF-SHA256 wording fixes), but also pushed several overly conservative cuts that weakened Chapter 5:

1. **ML predictability testing was dropped from Chapter 5** into a brief Chapter 6 Future Work note, even though `reviews/2026-10-24_ml-evaluation-plan.md` approved it as a Chapter 5 subsection.
2. **Deep sequence models (`GRU/LSTM` and `Causal Transformer`) were sidelined** in `docs/ml_eval_plan.md`, despite having a Ryzen 7 9700X + 32 GB RAM + RTX 5070 Ti (16 GB VRAM) workstation capable of training them on 1M-bit streams in minutes.
3. **Model-implied entropy (`H_model`) was removed completely** rather than properly defined alongside NIST SP 800-90B min-entropy (`H_min`).
4. **Several changes in `proposed_code/` create practical traps** for the lava lamp and environmental stress-test runs if executed unchanged on the Raspberry Pi 5.

This document records the updated technical plan so the novel evaluation paths strengthen Chapter 5 without making unsupported cryptographic claims.

---

## 2. Restoring ML Evaluation to Chapter 5

Add a dedicated subsection in Chapter 5 immediately after **Section 5.3 (Per-Source Min-Entropy)**:

* **Proposed heading:** `Neural and Machine Learning Predictability Analysis of Pre-Hash Streams`
* **Core argument:** NIST SP 800-90B (`ea_non_iid`) evaluates raw pre-hash streams against four fixed classical predictors (`MultiMCW`, `Lag`, `MultiMMC`, and `LZ78Y`). Because this TRNG is open-source, an attacker knows the exact extraction pipeline and can train modern nonlinear sequence models on captured streams. Evaluating deep sequence predictors directly on raw `.bin` files extends the project's main contribution (testing each physical source on its own *before* SHA-256 pooling).

---

## 3. Recommended ML Architecture: Causal Next-Bit Predictor Ladder

### 3.1 Why a Causal Next-Bit Predictor ("ML Pen-Tester") Beats a Raw Block Distinguisher

* **Primary task (Causal Next-Bit Prediction):** Given the preceding `k` extracted bits `(b_{t-k}, ..., b_{t-1})`, predict the probability that the unseen next bit `b_t` equals `1`.
* **Why not use a `Real vs. os.urandom` Block Distinguisher as the main raw-stream test:**
  Raw physical sensors before hashing naturally exhibit slight static bias (for example, `50.8%` zeros and `49.2%` ones, which still retains `H_min = 0.977` bits of real entropy per sample and is cleanly conditioned by the 4,096-bit-per-source SHA-256 pool). On 4,096-bit blocks, a binary Distinguisher simply counts the total number of `1`s per block and reaches `>90%` classification accuracy separating the raw sensor from `os.urandom`. That creates a misleading "90%+ distinguishable" alarm even when an attacker trying to guess the next bit only achieves `50.8%` (`+0.8%` advantage).
* **Where a Distinguisher is useful (optional secondary checks only):**
  1. **Post-hash / HKDF output verification:** Confirming that 256-bit SHA-256 pool seeds or HKDF-derived outputs yield `~50.0%` distinguisher accuracy against `os.urandom`.
  2. **Lava Lamp ON vs. Lamp OFF / Covered-Lens check:** Showing on multi-bit cropped frame differences that active lava lamp convection has a distinct physical distribution compared to dark CMOS read noise.

### 3.2 Four-Tier Model Ladder (Trained on RTX 5070 Ti)

Running a full ladder instead of a single model prevents an examiner from claiming that a `~50%` Transformer score was just training failure:

| Tier | Model Family | Context (`k`) | What It Tests |
|---|---|---|---|
| 1. Classical Baselines | Majority class, Persistence, Lag, N-gram Counting Table (orders up to 16) | `1` to `64` | Static 0/1 bias, immediate bit repeats, fixed-lag correlation, short lookup patterns |
| 2. Local Neural | Dilated 1D-CNN (residual conv blocks) | `256` | Multi-scale local bit motifs and periodic sensor/row artifacts |
| 3. Recurrent Neural | GRU (2 layers, hidden size `128`) | `256` | Stateful sequential drift, hidden Markov structure, LFSR-like recurrences |
| 4. Flagship Deep Attacker | **Causal Decoder-Only Transformer** (4 layers, 4 heads, `d_model = 128`, causal mask, `bf16`) | `256` or `512` | Direct self-attention across any combination of distant bit positions in the window without sequential memory decay |

### 3.3 Metrics and Proper Definition of `H_model`

Report all four quantities side-by-side for each source and control dataset:

1. **Test Next-Bit Accuracy (`p_hat`):** Fraction of unseen test bits predicted correctly.
2. **Advantage over Baselines:** `p_hat - 0.50` and `p_hat - p_majority` (with paired uncertainty across splits/captures).
3. **Empirical Model-Implied Entropy (`H_model`):**
   `H_model = -log2(max(p_hat, 1 - p_hat))` (or using the upper 99% confidence bound `p_u` on `p_hat` for a conservative empirical figure).
   * **How to label it safely in Chapter 5:** State explicitly that `H_model` is an *empirical model-relative entropy upper bound against the evaluated neural attacker class*, reported alongside NIST SP 800-90B `H_min` for direct scale comparison (`0.0` to `1.0` bits/sample), and does **not** replace NIST SP 800-90B `H_min` in `keygen.py` entropy accounting.
4. **NIST SP 800-90B `H_min`:** Minimum across all 10 non-IID estimators on the exact same `.bin` capture.

---

## 4. Three-Group Dataset Protocol Using Real Generator Outputs

To make the ML evaluation convincing, evaluate the frozen model pipeline on three groups of `.bin` streams:

### Group A: Positive Controls & Degraded Hardware Captures (Proving the Models Catch Flaws)
* **Synthetic flawed streams (1,000,000 bits each):**
  * `bias_55` (`P(1) = 0.55`, expected `55.0%` accuracy)
  * `markov_55` (`P(b_t = b_{t-1}) = 0.55`, expected `55.0%` accuracy)
  * `lag_13` (`b_t = b_{t-13} XOR noise(0.40)`, expected `60.0%` accuracy)
  * `lfsr_16` (maximal-length 16-bit LFSR, testing recurrence learning)
* **Real degraded Raspberry Pi 5 captures from the project scripts:**
  * `acoustic_capture.py --method compare` (smooth 48 kHz waveform sign correlations)
  * `jitter_capture.py --method compare` and/or `ondemand` CPU governor run
  * Demonstrating that the 1D-CNN, GRU, and Causal Transformer achieve clear predictive advantage on real degraded hardware captures proves the neural attacker works on physical data from this exact rig.

### Group B: Final Pre-Hash LSB Source Captures (`visual`, `acoustic`, `jitter`)
* Capture at least **two independent 1,000,000-bit runs per source** on the final rig (`run1`, `run2`, plus `run3` for NIST):
  1. **Within-capture protocol (`run1`):** Chronological `70%` train / `15%` validation / `15%` test split, purging `k_max` (`512`) samples at each split boundary so no context window crosses a split.
  2. **Cross-capture protocol (`run1` -> `run2`):** Freeze model weights and thresholds trained on `run1`, then score unseen `run2` from the same Raspberry Pi 5 to test whether any learned pattern persists across separate runs.

### Group C: Cryptographic Negative Reference (`urandom.bin`)
* Save and SHA-256-hash a 1,000,000-bit `os.urandom` file (`1` byte per bit, `0` or `1`) to establish the empirical `~50.0%` (`H_model ~ 1.00`) baseline of the training and evaluation code.

---

## 5. Capture Script Fixes Needed Before Final Raspberry Pi Runs

Keep the working scripts in `code/` as the baseline (do **not** blindly copy `proposed_code/*.py` over `code/*.py`), and apply only targeted, verified upgrades before final data collection:

### 5.1 Visual Source: Add Lava Lamp ROI Crop & Scene-Activity Check (`visual_capture.py`)
* **Problem 1 (Uncropped background wall):** `code/visual_capture.py` currently captures the full `640x480` frame (`320x240` after `STEP = 2`). Because the narrow lava lamp bottle occupies only the middle of the frame, roughly `60%` to `75%` of every row is static room background.
  * In `--extra-bits 4` tests (`proposed_code/visual_capture.py` / `run_source.sh`), static wall pixels produce `diff` values near `0`, piling onto symbol `0` and artificially depressing the 4-bit NIST min-entropy even when the lava lamp is actively convecting.
  * In ML sequence tests, flattening full rows creates a repeating `~320`-sample spatial wave (`static wall -> bright lamp -> static wall`) that neural models can detect as an artifact of the room background rather than the lamp.
* **Problem 2 (Short capture window):** At `76,800` pixels per subsampled frame, `1,000,000` bits finishes in only `~14` frames (`~0.5 s`), during which lava lamp wax blobs barely move. Cropping tightly to the lava lamp column reduces pixels per frame (for example, a `160x360` crop subsampled by `2` gives `80x180 = 14,400` pixels/frame, spanning `~70+` frames and several seconds of real wax convection).
* **Problem 3 (Slow double-grab in `proposed_code/visual_capture.py`):** `proposed_code/visual_capture.py` grabs two fresh frames per loop (`prev = grab_gray(); cur = grab_gray()`), halving frame rate and contradicting Chapter 4's text and flowchart. Keep consecutive differencing (`diff = cur - prev`, `prev = cur`) as in `code/visual_capture.py`.
* **Problem 4 (Covered-lens detection):** Log `mean_abs_diff = float(np.abs(diff[alive]).mean())` and `pct_diff_gt_2 = float((np.abs(diff[alive]) > 2).mean())` in `_settings.txt` (and optionally enforce a minimum scene-motion threshold when `--require-motion` is passed). A covered lens or dark room has `pct_diff_gt_2 ~ 0`, whereas an active lava lamp inside the cropped ROI produces large multi-level intensity transitions. This directly addresses the covered-lens limitation noted in Chapters 4 and 5.

### 5.2 Acoustic Source: Do Not Hard-Crash on Single Overflows During Stress Tests (`acoustic_capture.py`)
* **Problem in `proposed_code/acoustic_capture.py`:** Lines 98-101 raise `SystemExit(1)` and discard the entire capture if PortAudio reports even a single `overflowed` block. During Section 5.4's **CPU-load environmental stress test** on the Raspberry Pi 5, transient USB audio buffer overflows are expected and part of what is being evaluated.
* **Recommended behavior:** Keep `code/acoustic_capture.py`'s behavior of counting overflows and recording `overflows: N` in `_settings.txt` by default, and make abort-on-overflow an opt-in flag (`--strict-overflow`) for clean baseline runs if desired.

### 5.3 Optional Visual Extraction Comparison (`--method compare`)
* If the team wants Visual included alongside Acoustic and CPU Jitter in Section 5.3.1 (`Extraction Method Comparison`), add `--method {lsb,compare}` to `visual_capture.py` where `compare` outputs `(diff[alive & (diff != 0)] > 0).astype(np.uint8)`.

---

## 6. Practical Execution Sequence

1. **Mount & Crop Check on Pi 5:** Mount the Camera Module 3 NoIR on the 3D-printed stand pointing at the warmed-up lava lamp, verify `_frame.png` and `_diff.png` with an `--roi` crop covering only the active lava column, and freeze capture scripts.
2. **Capture Core & Stress Datasets (`data/`):**
   * 3 baseline 1M-bit LSB runs per source (`visual`, `acoustic`, `jitter`) + 3-5 `os.urandom` reference runs.
   * Lamp-ON vs. Lamp-OFF vs. Covered-Lens cropped runs (1-bit LSB + 4-bit low bits inside the ROI).
   * `--method compare` runs (`acoustic`, `jitter`, and optionally `visual`) + Section 5.4 environmental stress runs.
   * `keygen.py` normal, dead-source, and `--bench` runs.
3. **Run NIST SP 800-90B (`ea_non_iid`)** on all `.bin` captures and save verbatim outputs in `data/nist/`.
4. **Run GPU ML Predictability Suite (`ml_eval/` on RTX 5070 Ti)** on Group A (synthetic + `--method compare` controls), Group B (final pre-hash `.bin` captures), and Group C (`urandom.bin`), exporting LaTeX tables and vector PDF plots directly for Chapter 5.
