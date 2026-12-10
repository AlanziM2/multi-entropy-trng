# ML Predictability Analysis: Implementation Plan

Updated: 24 October 2026. This plan defines a supplementary Chapter 5 evaluation, not a replacement for NIST SP 800-90B assessment. Implementing this plan is a separate task from reviewing or editing it.

## 1. Purpose and project context

Project: *Harnessing Physical Chaos: An Open-Source Multi-Entropy True Random Number Generator for Symmetric Encryption*, American University of Kuwait.

Proposed subsection: **Predictability Testing Under a Known-Implementation Attacker** (or **Machine Learning-Based Predictability Testing**).

The implementation will be open source. An attacker can know its capture, extraction, pooling, and key-derivation algorithms, and may collect observations using the target or a similar system. This evaluation asks whether local predictors can exploit repeatable structure in unseen pre-hash source outputs.

Open-source code does not automatically expose the target's captured samples. Sample access must be stated explicitly for each experiment. This is an evaluation layer, not an additional protective mechanism in the generator.

| Source | Actual extraction in the current scripts |
| --- | --- |
| Visual | LSB of the signed difference between consecutive grayscale frames, after subsampling and intensity filtering |
| Acoustic | LSB of each accepted microphone amplitude; default capture is 48 kHz, signed 16-bit mono |
| Computational (CPU jitter) | LSB of a duration converted to ticks using a configured timer frequency; the Pi script defaults to 54 MHz |
| OS-random reference | LSB of each byte returned by `os.urandom`, saved as bytes containing 0 or 1 |

Configuration provenance: `code/visual_capture.py`, `code/acoustic_capture.py`, and `code/jitter_capture.py`. Defaults are not measured results.

The `.bin` files contain extracted binary samples before cryptographic hashing, not untouched sensor measurements. NIST min-entropy estimates remain associated with the exact dataset, settings, and estimator output that produced them; do not reuse old estimates for new recordings. The SHA-256 pool, HKDF-SHA256 derivation, and encryption demonstration are outside this task's implementation scope.

### What the results mean

- Repeated bits and short sequences are normal. The question is whether a predictor gains a reproducible advantage on unseen targets over appropriate baselines.
- Successful next-bit prediction identifies exploitable structure in a source output. It does not by itself demonstrate seed or key recovery, or determine the combined pool's entropy.
- If no advantage is detected, write: "No statistically supported predictive advantage was detected under the evaluated models, contexts, datasets, and protocol." Do not claim universal unpredictability.
- Do not derive a certified entropy bound from model accuracy. Remove the former `H_ml` score and entropy-difference table from the core evaluation.
- Any future key-recovery claim needs an explicit attack showing the remaining uncertainty, contributions of other sources, computational effort, and verified recovery.

## 2. Attacker access and experimental scenarios

All main experiments are causal one-step prediction: use the actual preceding `k` observed bits to predict the next bit before revealing it. After scoring, that bit may enter the next context. Model weights, thresholds, and preprocessing remain frozen during testing. This assumes continuing access to earlier target outputs; it is not autonomous prediction of a whole hidden future seed.

| Scenario | Training and validation | Untouched test | Claim supported |
| --- | --- | --- | --- |
| Within-capture pilot | Earlier portions of one recording | Final portion of that recording | Predictability within this capture |
| Cross-capture, same device | Earlier capture(s) from device A | A separate later capture from A | Whether learned patterns persist across runs |
| Cross-device transfer | Capture(s) from attacker-owned device A | Capture(s) from target device B | Whether learned patterns transfer to another acquisition device |

For cross-device transfer, do not train, tune, select seeds, or set thresholds using device B's test outcomes. Any target-device adaptation is a different, separately labelled experiment requiring separate adaptation and test captures. If testing both A-to-B and B-to-A, preregister both directions and select settings using only each direction's training device.

An attacker who obtains all three exact files used in a particular key-generation invocation can reproduce its deterministic seed, keys, and nonces without ML. That is distinct from the prediction experiments.

### Analysis computer versus acquisition device

The personal Windows PC is the training and analysis host. Copying Pi files to it does not create a cross-device experiment.

A second Pi with comparable peripherals provides a relatively controlled transfer experiment. A PC can also provide new CPU-jitter samples, but this changes hardware, OS, and timing behavior. Do not assume the Pi's timer frequency is valid on a PC. Verify the timing interface and conversion before capturing; any portable capture adapter requires a separately scoped task.

The existing visual script depends on Picamera2 and cannot be assumed to work unchanged with a PC webcam. Moving the same microphone between computers changes the host; using a second microphone changes the acquisition device as well. Record host, sensor, and OS identities separately. Differences between platforms are part of the experiment, not proof that the hardware alone caused a result.

## 3. Scope and implementation rules

1. Do not modify existing capture, key-generation, or attack scripts. New evaluation code belongs in `ml_eval/`. Do not alter original datasets, the report, or project instructions.
2. Log all measured outcomes, including failed and inconclusive runs. Do not rerun until an expected result appears.
3. Preserve dataset hashes, acquisition settings, split indices, model configurations, checkpoints, predictions, software versions, and execution times.
4. Use separate recorded seeds for synthetic data, model initialization, and resampling. Deterministic settings should be used where practical; document remaining platform-dependent nondeterminism.
5. Keep implementation readable for undergraduate students. Tests should verify leakage prevention, model/data behavior, and statistical calculations.
6. Complete core final-capture and NIST work first. Start with the reduced model set; larger models and cross-source work are optional extensions.

## 4. Environment and data provenance

Analysis host specified by the student: Windows PC, Ryzen 7 9700X, 32 GB RAM, RTX 5070 Ti with 16 GB VRAM. Use Python 3.12 in an isolated environment and a pinned PyTorch build compatible with the GPU and installed driver. CUDA 12.8 builds are one supported Blackwell route, not a permanent requirement for exactly that version.

Dependencies: numpy, scipy, pandas, matplotlib, pyyaml, pytest, tqdm, and PyTorch. Logistic regression can be implemented in PyTorch; add another package only if needed and record its version. Verify GPU availability, device name, and a small forward/backward computation. Provide a separate tiny CPU smoke configuration.

Input format: one byte per sample, values only 0 or 1. Reject empty, invalid, or insufficiently long inputs. Read actual lengths; approximately one-million-sample captures are expected, and longer captures may follow. Store original copies under `ml_eval/data/raw/`, with paths configured rather than hard-coded.

Each manifest entry records:

- Dataset ID, source, path, SHA-256, sample count, and run/capture ID.
- Acquisition host ID, sensor ID/model where relevant, OS, capture code version/hash, and extraction settings.
- Capture time, experimental condition, and available settings/diagnostic files.
- Role in the experiment: training, validation, held-out capture/device, or control.
- Matching NIST output and tool version when available; unknown metadata must be marked unknown.

Check for duplicate files and overlapping slices across roles. Never construct a window across recording boundaries. Similar bit patterns alone are not evidence of duplicated data.

Keep arrays as bytes or memory maps and construct minibatches on demand. Do not materialize every float32 context window: ten million windows of length 1024 would require about 40.96 GB for inputs alone (calculated as 10,000,000 × 1024 × 4 bytes).

### Visual stream interpretation

Accepted camera differences are serialized in pixel order, then across frame pairs. A short context usually spans spatial locations, not successive observations of one pixel. Filtering can change which locations are adjacent. Describe this as prediction of the serialized extracted stream. Spatial or same-pixel temporal analysis requires additional frame, pixel-coordinate, and mask metadata that the existing `.bin` files do not preserve.

## 5. Splits, fitting, and baselines

For the within-capture pilot, establish nominal chronological 70%/15%/15% train/validation/test boundaries. Purge the first `k_max` samples after each boundary, where `k_max` is the largest context in the preregistered model grid, and build windows wholly within the retained partitions. Record exact retained intervals and target counts.

For cross-capture and cross-device experiments, allocate whole recordings to roles. If only one training recording exists, split it chronologically for training/validation. The held-out recording or device remains untouched until the protocol is frozen.

Use identical eligible test targets for all models, discarding the first `k_max` positions of each test recording for context. Models may use shorter contexts but must score the same targets. Fit normalization and any preprocessing on training data only. Shuffling training minibatches is allowed; moving windows across partitions is not.

Baselines:

- Majority class selected from training data, frozen for testing.
- Persistence: predict the immediately previous observed bit.
- A lag predictor with lag chosen exclusively on validation data from a predefined grid.

Use a small, fixed hyperparameter grid, with early stopping on validation loss for trained neural models. Counting predictors use validation selection rather than gradient-based early stopping. Freeze prediction thresholds and all settings before testing.

Use five predefined training seeds for stochastic models. Report every seed and mean/standard deviation; never select the best test seed. The primary comparison uses the mean per-target correctness across these predefined fits, so seeds are not counted as independent physical observations. Deterministic baselines need not be rerun five times.

## 6. Metrics and statistical interpretation

Primary outputs:

- Test accuracy, number of target bits, and test class balance.
- Accuracy difference in percentage points against the frozen majority baseline and against the validation-selected strongest simple baseline.
- Per-capture results, training-seed variability, and uncertainty in the paired accuracy difference.

Bias detection and additional sequential predictability are separate findings. A biased stream may be predictable by a constant guess even if no learned model improves on it.

Prefer independently captured runs as the units for assessing repeatability. A confidence interval across training seeds alone does not measure uncertainty across physical conditions. With only one capture, label conclusions limited to that recording.

For within-recording uncertainty, a moving-block bootstrap of paired correctness differences may be used if dependence and approximate stationarity assumptions are justified. Predefine block-length choices using training/validation diagnostics, check sensitivity, and report limitations. If these assumptions are not defensible, report descriptive effects and seek independent captures rather than forcing a significance claim.

A one-sided binomial test against 0.5 may be reported as an explicitly labelled diagnostic under the fair independent-bit null with frozen causal predictions. Overlapping contexts alone do not invalidate that strict null, but it is not a general confidence model for dependent physical-source errors or baseline differences.

Before test evaluation, define the family of confirmatory hypotheses, including source, scenario/direction, model family, and baseline comparison. Use a family-wise error target of 0.01 with Bonferroni-adjusted tests or corresponding simultaneous intervals. Do not treat model seeds or individual bits as independent capture replicates. Separate control calibration and sensitivity analyses from confirmatory real-source tests.

Do not reuse the former normal-approximation `p_u` as a universal confidence bound, or transform it into `H_ml`. NIST's predictor estimation procedures include additional components; this study does not claim to reproduce them.

## 7. Controls and sensitivity

Controls demonstrate which known patterns the evaluation can detect; they do not prove that models detect every weakness.

| Dataset | Definition | Intended check |
| --- | --- | --- |
| `bias_51`, `bias_55` | Independent bits with P(1)=0.51 or 0.55 | Majority baseline detects bias with sufficient data |
| `alternating` | 0101... | A suitable lag/counting predictor learns the deterministic relation |
| `markov_55` | Next bit repeats the previous bit with probability 0.55 | Persistence provides a known predictive advantage |
| `lag_13` | Bit at t equals bit at t-13 XOR independent noise with flip probability 0.4 | A predictor using lag 13 has expected accuracy 0.60 |
| `lfsr_16` (optional) | Specified maximal 16-bit LFSR, with documented taps, state, and bit order | Known recurrence predicts it; report which learned models succeed |
| `urandom` reference | LSBs of OS-random bytes | Negative reference for detection/calibration |

Expected accuracies are properties of the control definitions, not measured results or guaranteed outcomes for every trained model. An LFSR may repeat within a long file; describe high-order table success accordingly. Do not require generic neural models to learn XOR structure as a software acceptance test.

Synthetic controls use reproducible generation seeds. `os.urandom` cannot be seeded by NumPy or PyTorch: generate each reference file once, save it, hash it, and reuse the exact bytes. Preserve unexpected rejections; do not require zero reference rejections as a hard pass condition.

Sensitivity: use Markov repeat probabilities {0.500, 0.501, 0.502, 0.505, 0.51, 0.52, 0.55}. Vary data-generation seeds as well as training seeds. Start with 20 independent synthetic realizations per setting for cheap baselines, report detection-rate uncertainty, and expand only if useful. Five realizations may be used as a preliminary expensive-model check, but not as a precise detection threshold. Failure to detect a tiny effect at this sample size is informative, not automatically a broken model.

## 8. Model scope

Shared interface: `fit(train, val)` and `predict_proba(windows)`, with frozen fitting state at test time.

| Priority | Model | Candidate context | Notes |
| --- | --- | --- | --- |
| Core | Majority, persistence, lag | Baseline-specific | Required comparisons |
| Core | Counting table | Orders 1, 2, 4, 8, 12, 16 | Select order on validation; document smoothing, unseen-context fallback, and ties |
| Core | Logistic regression | 64 | Simple learned predictor |
| Core | Small MLP OR dilated 1D-CNN | 64 or 256 | Pick the initial architecture before real test evaluation |
| Extension | Second nonlinear architecture, GRU or LSTM | Up to 256 initially | Add only to answer a stated unresolved question |
| Deferred | Transformer | 256-1024 | Not required for the capstone subsection |

The counting model is related to prediction-based entropy analysis but is not an implementation of NIST's full predictor suite. Context lengths are starting design choices; pilot computational costs on controls and training/validation data.

## 9. Cross-source prediction: deferred, distinct experiment

Cross-source means using visual history to predict acoustic output, for example. It is not the same as transferring an acoustic predictor between devices.

Do not implement this in the core study. Existing separately captured files cannot support a claim about contemporaneous cross-source prediction. Equal lengths, matching sample indices, or a `simultaneous: true` flag do not establish time alignment.

A future protocol needs source-specific acquisition timestamps or intervals, a shared time basis, filtering provenance, explicit resampling/window rules, and causal alignment that excludes future information. Acquisition and software arrival times must be distinguished. Concurrent collection changes CPU load and must be evaluated separately from the original sequential setup.

Compare a target-history-only model with a target-plus-other-source-history model. No detected gain does not establish source independence. Capture instrumentation and synchronization are separate future work.

## 10. Code and output layout

```
ml_eval/
  README.md
  config/default.yaml          scenarios, manifests, seeds, grids, inference choices
  data/raw/                    immutable copied captures and saved controls
  data/manifest.yaml           acquisition identities and dataset provenance
  ml_eval/
    data.py                    validation, splits, causal minibatch windowing
    controls.py                synthetic generation and saved OS references
    stats.py                   paired effects, justified intervals, multiplicity
    models/                    baselines, counting, logreg, chosen nonlinear model
    train.py                   fitting, validation selection, checkpoints
    run.py                     scenario-aware CLI
    report.py                  saved results to tables and figures
  tests/
  results/<run_id>/            config, hashes, logs, predictions, checkpoints, outputs
```

Report outputs:

1. Controls table with observed accuracy and known expected behavior.
2. Source/model table with scenario, device/capture IDs, target count, accuracy, baseline advantage, and justified uncertainty.
3. Cross-capture and cross-device results clearly separated; unavailable scenarios marked not evaluated.
4. One accuracy/advantage figure; add a sensitivity curve if enough independent realizations exist. Label any fair-i.i.d. reference band with its assumptions.
5. NIST results may appear alongside these as complementary evidence for matching datasets, without calculating an entropy difference from ML accuracy.

Export Markdown and LaTeX tables, vector PDF figures, and 300 dpi PNG copies. Save per-target outcomes so results can be audited without retraining.

## 11. Tasks and acceptance criteria

1. Inventory available captures and metadata; confirm scenario and device identities. Do not guess missing acquisition details.
2. Scaffold the environment, manifests, configuration, and tiny CPU smoke profile.
3. Implement validation/windowing and tests for invalid inputs, exact split offsets, duplicate data, recording boundaries, identical test targets, and exclusion of future targets.
4. Implement controls and baselines, then counting and logistic regression. Validate deterministic properties exactly and stochastic behavior with documented tolerances rather than demanding a particular random draw.
5. Add one small nonlinear model; pilot runtime and memory. Freeze the experimental and statistical protocol using controls and training/validation data.
6. Evaluate untouched within-capture and cross-capture targets. Run cross-device transfer only when genuinely separate acquisition-device recordings exist.
7. Generate the report outputs and record limitations. Add larger models only under a documented extension protocol; do not silently retune on the old test set.

Acceptance requires meaningful tests passing, a bounded CPU smoke run, no leakage, reproducible reporting from saved inputs/results, and complete provenance. Record smoke runtime rather than promising the full suite finishes within two minutes. Statistical success means a valid, transparently reported experiment, not a required result on the real sources or references.

Provide `python -m ml_eval.run --config config/default.yaml --all` for the configured experiments, plus a reporting-only command that regenerates tables from saved predictions. Record git commit and dirty state when available; use source hashes if the workspace has no Git repository. Do not automatically commit unrelated project changes.

## 12. Information needed before implementation

- Exact raw-file paths and matching settings/NIST outputs.
- Which recordings are independent captures, which are slices of the same capture, and which use the final physical setup.
- Availability of a second Pi, microphone/camera, or independently captured PC jitter data.
- Whether target-history access is a realistic attacker assumption for the intended deployment; otherwise the threat model must be narrowed or a separate hidden-future prediction task designed.
- Time budget and preferred initial nonlinear model; use the reduced scope if no preference is given.

## 13. Technical references

These support implementation decisions, not new unverified bibliography entries. Before using additional methodological claims in the report, add verified sources through the team's normal citation workflow.

- NIST SP 800-90B, prediction estimators in Sections 6.3.7-6.3.10: https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-90B.pdf
- PyTorch Blackwell/CUDA 12.8 support: https://pytorch.org/blog/pytorch-2-7/
- Python OS randomness: https://docs.python.org/3/library/os.html#os.urandom
- SciPy binomial test: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html
- [NEEDS SOURCE] A suitable primary methodological reference for the chosen dependence-aware inference procedure before making confirmatory claims.
