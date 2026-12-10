"""Run the GPU-trained predictors (LogReg, CNN, GRU, Transformer) on a live capture, on the Pi CPU.

The models were trained once on the final-session captures (ml_eval/train_demo_models.py) and
are frozen here: they test whether patterns learned from earlier captures appear in new live bits,
which is the cross-capture test of Chapter 5. Nothing is trained on the Pi.

If PyTorch or the model files are missing, available() is False and the demo simply skips them.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).parent / "models"
NAMES = ("LogReg-256", "DilatedCNN-256", "GRU-256", "CausalTransformer-256")
CONTEXT = 256
BURN = 128          # each predicted bit sees between BURN + 1 and CONTEXT previous bits
STRIDE = CONTEXT - BURN

_lock = threading.Lock()
_cache: dict[str, object] = {}
_state = {"checked": False, "torch": None, "manifest": {}, "error": None}


def _init():
    if _state["checked"]:
        return
    _state["checked"] = True
    try:
        import torch  # noqa: F401
        _state["torch"] = torch
        torch.set_num_threads(4)
    except Exception as e:  # PyTorch not installed
        _state["error"] = f"PyTorch not available ({e.__class__.__name__})"
        return
    mf = MODEL_DIR / "manifest.json"
    if mf.exists():
        _state["manifest"] = json.loads(mf.read_text())
    else:
        _state["error"] = "no pre-trained models found"


def available():
    _init()
    return _state["torch"] is not None and bool(_state["manifest"])


def status():
    _init()
    return {"available": available(), "error": _state["error"], "models": len(_state["manifest"])}


def keys_for(source, preset):
    _init()
    key = f"{source}_{preset}"
    return [(n, _state["manifest"][f"{key}/{n}"]) for n in NAMES if f"{key}/{n}" in _state["manifest"]]


def _load(entry):
    torch = _state["torch"]
    path = MODEL_DIR / entry["file"]
    with _lock:
        if entry["file"] not in _cache:
            import ml_models
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            net = getattr(ml_models, ckpt["class"])(**ckpt["kwargs"])
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            _cache[entry["file"]] = net
        return _cache[entry["file"]]


def _predict(net, bits):
    """Return (predictions, targets) for every bit that has at least BURN + 1 bits of history."""
    torch = _state["torch"]
    x = torch.from_numpy(np.ascontiguousarray(bits, dtype=np.uint8))
    with torch.inference_mode():
        if not getattr(net, "is_sequence_model", False):
            windows = x.unfold(0, CONTEXT, 1)[:-1]                  # window i predicts bit i + CONTEXT
            logits = torch.cat([net(windows[i:i + 8192]) for i in range(0, windows.shape[0], 8192)])
            return (logits > 0).numpy().astype(np.uint8), bits[CONTEXT:]
        starts = np.arange(0, bits.size - CONTEXT, STRIDE)
        chunks = x.unfold(0, CONTEXT, STRIDE)[: starts.size]        # (n_chunks, CONTEXT)
        logits = torch.cat([net.forward_sequence(chunks[i:i + 256]) for i in range(0, chunks.shape[0], 256)])
        keep = logits[:, BURN:]                                      # position j predicts bit start + j + 1
        preds = (keep > 0).numpy().astype(np.uint8).ravel()
        idx = (starts[:, None] + np.arange(BURN, CONTEXT)[None, :] + 1).ravel()
        ok = idx < bits.size
        return preds[ok], bits[idx[ok]]


def run(bits, source, preset, max_bits=65536, progress_cb=None, model_cb=None):
    """Score the frozen models for this capture mode on the live bits. Returns a list of results."""
    if not available():
        return []
    entries = keys_for(source, preset)
    bits = np.asarray(bits, dtype=np.uint8)[:max_bits]
    out = []
    for i, (name, entry) in enumerate(entries):
        if progress_cb:
            progress_cb(i / max(1, len(entries)), f"Pre-trained {name} predicting live bits...")
        t0 = time.perf_counter()
        preds, targets = _predict(_load(entry), bits)
        out.append({
            "name": f"{name} (GPU-trained)",
            "acc": round(float(np.mean(preds == targets)) * 100, 2),
            "n": int(targets.size),
            "acc_raw": float(np.mean(preds == targets)),
            "trained_on": entry["trained_on"],
            "seconds": round(time.perf_counter() - t0, 2),
        })
        if model_cb:
            model_cb("gpu:" + name, out[-1]["name"], out[-1]["acc"])
    return out
