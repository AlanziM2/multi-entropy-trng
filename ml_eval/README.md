# `ml_eval/`: 4-Tier Neural & ML Next-Bit Predictability Suite

Evaluates whether classical and deep sequence models (up to a 4-layer Causal RoPE Transformer) gain any next-bit predictive advantage on raw pre-hash physical TRNG streams.

## Quick Commands (Windows PowerShell from repo root)

1. **Run leakage & causality unit tests:**
   ```powershell
   $env:PYTHONPATH="ml_eval"; ml_eval\.venv\Scripts\pytest.exe ml_eval/tests
   ```

2. **Run full 4-tier GPU benchmark on the 6 synthetic controls + `os.urandom` reference (1,000,000 bits each):**
   ```powershell
   $env:PYTHONPATH="ml_eval"; ml_eval\.venv\Scripts\python.exe -m ml_eval.run --controls --run-id controls_1m
   ```

3. **Evaluate Raspberry Pi `.bin` captures (once copied from the Pi):**
   ```powershell
   # Within-capture chronological 70/15/15 split:
   $env:PYTHONPATH="ml_eval"; ml_eval\.venv\Scripts\python.exe -m ml_eval.run --files data/visual_run1.bin data/acoustic_run1.bin data/jitter_run1.bin --run-id pi_sources

   # Frozen cross-capture generalization (train on run1 -> score unseen run2):
   $env:PYTHONPATH="ml_eval"; ml_eval\.venv\Scripts\python.exe -m ml_eval.run --cross-pair data/visual_run1.bin data/visual_run2.bin --cross-pair data/acoustic_run1.bin data/acoustic_run2.bin --cross-pair data/jitter_run1.bin data/jitter_run2.bin --run-id pi_cross_capture
   ```

## Outputs (`ml_eval/results/<run_id>/`)
- `summary.md`: Markdown summary table with Accuracy, Advantage over 50% & Majority, and `H_model`.
- `table_ml_results.tex`: Ready-to-include LaTeX table for Chapter 5.
- `fig_ml_accuracy.pdf` / `.png`: Grouped accuracy bar chart across all models and streams.
- `fig_ml_h_model.pdf` / `.png`: Empirical model-implied entropy `H_model` comparison chart.
- `metrics.csv` & `metrics.json`: Full provenance, dataset SHA-256 hashes, runtimes, and confidence intervals.
- `checkpoints/`: Saved `.pt` weights selected strictly on validation loss.
