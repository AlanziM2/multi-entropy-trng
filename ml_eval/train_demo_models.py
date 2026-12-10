"""Train the GPU predictors once per demo capture mode and SAVE them for the Pi demo.

The Chapter 5 evaluation (pi_full_eval.py) trained these models but did not keep the weights.
This script retrains them with the same architectures and hyper-parameters on the same run-1
captures (one seed, 101), saves each model's weights, and records its within-capture test
accuracy and its frozen accuracy on run 2, so the saved models can be checked against Chapter 5.

On the Pi, the demo uses these frozen models to predict live bits (a cross-capture test).

    python train_demo_models.py <raw .bin folder> <output folder>
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ml_eval.data import chronological_split
from ml_eval.models.neural import BitGRU, CausalBitTransformer, DilatedCNN1D, LogisticRegressionBit
from ml_eval.train import evaluate_Exact_windows, fit_and_predict_neural

RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
SEED, K_MAX = 101, 256

# Demo preset -> (training capture, cross-capture check). Same captures as the Chapter 5 tables.
STREAMS = {
    "visual_final": ("visual_lamp_roi_run1", "visual_lamp_roi_run2"),
    "visual_full": ("visual_lamp_full_run1", "visual_lamp_full_run2"),
    "visual_compare": ("visual_lamp_roi_compare_run1", "visual_lamp_roi_compare_run2"),
    "visual_high255": ("nowb255_test", None),
    "visual_gray": ("stuck_visual_lamp_full_run1", "stuck_visual_lamp_full_run2"),
    "acoustic_final": ("acoustic_lsb_run1", "acoustic_lsb_run2"),
    "acoustic_compare": ("acoustic_compare_run1", "acoustic_compare_run2"),
    "jitter_final": ("jitter_performance_lsb_run1", "jitter_performance_lsb_run2"),
    "jitter_compare": ("jitter_performance_compare_run1", "jitter_performance_compare_run2"),
}

# Identical to pi_full_eval.py (Chapter 5).
MODELS = [
    ("LogReg-256", LogisticRegressionBit, dict(context=256),
     dict(context=256, lr=0.003, weight_decay=1e-4, batch_size=1024, max_epochs=8, min_epochs=4, patience=3, seq_stride=16)),
    ("DilatedCNN-256", DilatedCNN1D, dict(context=256, channels=96),
     dict(context=256, lr=0.0015, weight_decay=1e-4, batch_size=512, max_epochs=12, min_epochs=6, patience=4, seq_stride=16)),
    ("GRU-256", BitGRU, dict(context=256, hidden_size=128, num_layers=2),
     dict(context=256, lr=0.002, weight_decay=1e-4, batch_size=256, max_epochs=12, min_epochs=6, patience=4, seq_stride=8)),
    ("CausalTransformer-256", CausalBitTransformer, dict(context=256, d_model=128, n_heads=4, n_layers=4, d_ff=512, dropout=0.05),
     dict(context=256, lr=0.001, weight_decay=0.01, batch_size=256, max_epochs=12, min_epochs=6, patience=4, seq_stride=16)),
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
manifest_path = OUT / "manifest.json"
manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
t_all = time.perf_counter()
print(f"device {device}, seed {SEED}, {len(STREAMS)} streams x {len(MODELS)} models", flush=True)

for key, (train_name, cross_name) in STREAMS.items():
    bits = np.fromfile(RAW / f"{train_name}.bin", dtype=np.uint8)
    split = chronological_split(bits, k_max=K_MAX)
    cross = np.fromfile(RAW / f"{cross_name}.bin", dtype=np.uint8) if cross_name else None
    for name, cls, kwargs, hp in MODELS:
        out_file = OUT / f"{key}__{name}.pt"
        tag = f"{key}/{name}"
        if out_file.exists() and tag in manifest:
            print(f"skip {tag} (already trained)", flush=True)
            continue
        t0 = time.perf_counter()
        net = cls(**kwargs)
        preds, fit_s, eval_s, _ = fit_and_predict_neural(net, split, device=device, eval_batch_size=2048,
                                                         seed=SEED, checkpoint_path=None, **hp)
        within = float(np.mean(preds == split.test[K_MAX:]))
        cross_acc = None
        if cross is not None:
            _, cross_acc, _ = evaluate_Exact_windows(net, cross, context=hp["context"], k_max=K_MAX,
                                                     device=device, batch_size=2048, use_bf16=use_bf16)
        net = net.to("cpu").float().eval()
        torch.save({"state_dict": net.state_dict(), "class": cls.__name__, "kwargs": kwargs,
                    "context": hp["context"], "trained_on": train_name, "seed": SEED}, out_file)
        manifest[tag] = {"file": out_file.name, "class": cls.__name__, "kwargs": kwargs, "trained_on": train_name,
                         "within_test_acc": round(within, 6), "cross_capture": cross_name,
                         "cross_acc": round(float(cross_acc), 6) if cross_acc is not None else None,
                         "fit_seconds": round(fit_s, 1)}
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(f"{tag:<44} within {within * 100:6.2f}%  cross {('%6.2f%%' % (cross_acc * 100)) if cross_acc is not None else '   n/a'}"
              f"  ({time.perf_counter() - t0:5.1f} s)", flush=True)

print(f"all done in {(time.perf_counter() - t_all) / 60:.1f} min", flush=True)
