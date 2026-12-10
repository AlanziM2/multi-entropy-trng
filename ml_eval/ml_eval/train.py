"""Fast GPU/CPU training loop with strict train/val isolation, early stopping, and frozen test scoring."""

from __future__ import annotations

import copy
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import SplitData, iter_eval_windows


def set_deterministic_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_Exact_windows(
    model: nn.Module,
    partition: np.ndarray,
    context: int,
    k_max: int,
    device: torch.device,
    batch_size: int = 2048,
    use_bf16: bool = False,
) -> tuple[float, float, np.ndarray]:
    """Score exact eligible targets partition[k_max:] with frozen model weights.

    Returns (bce_loss, accuracy, uint8_predictions).
    """
    model.eval()
    total_loss = 0.0
    total_count = 0
    preds_list: list[np.ndarray] = []

    amp_enabled = use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    for windows, targets in iter_eval_windows(
        partition, context=context, k_max=k_max, batch_size=batch_size, device=device
    ):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            logits = model(windows)
            loss = F.binary_cross_entropy_with_logits(logits.float(), targets.float(), reduction="sum")
        total_loss += float(loss.item())
        total_count += int(targets.numel())
        batch_preds = (logits > 0.0).to(torch.uint8).cpu().numpy()
        preds_list.append(batch_preds)

    all_preds = np.concatenate(preds_list, axis=0)
    true_targets = partition[k_max:]
    acc = float(np.mean(all_preds == true_targets))
    return total_loss / max(1, total_count), acc, all_preds


def fit_and_predict_neural(
    model: nn.Module,
    split: SplitData,
    *,
    context: int,
    device: torch.device,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 512,
    max_epochs: int = 16,
    patience: int = 6,
    min_epochs: int = 8,
    seq_stride: int = 16,
    burn_in: int = 96,
    eval_batch_size: int = 2048,
    seed: int = 20261130,
    checkpoint_path: str | None = None,
) -> tuple[np.ndarray, float, float, dict]:
    """Train on split.train ONLY, select checkpoint on split.val ONLY, and score frozen on split.test.

    Includes linear warmup + cosine decay and `min_epochs` before early-stop counter triggers,
    preventing premature termination during initial XOR saddle-point search while still choosing
    the strictly lowest validation-loss checkpoint.
    """
    set_deterministic_seed(seed)
    model = model.to(device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_gpu = torch.from_numpy(np.ascontiguousarray(split.train, dtype=np.uint8)).to(device)
    is_seq = getattr(model, "is_sequence_model", False)

    if is_seq:
        eff_burn = min(burn_in, context // 2)
        max_start = int(train_gpu.numel()) - (context + 1)
        starts_all = torch.arange(0, max_start + 1, seq_stride, device=device, dtype=torch.long)
        seq_offsets = torch.arange(0, context, device=device, dtype=torch.long)
        steps_per_epoch = max(1, (int(starts_all.numel()) + batch_size - 1) // batch_size)
    else:
        win_stride = 2 if int(train_gpu.numel()) > 200_000 else 1
        targets_idx_all = torch.arange(split.k_max, int(train_gpu.numel()), win_stride, device=device, dtype=torch.long)
        win_offsets = torch.arange(-context, 0, device=device, dtype=torch.long)
        steps_per_epoch = max(1, (int(targets_idx_all.numel()) + batch_size - 1) // batch_size)

    total_steps = max(1, max_epochs * steps_per_epoch)
    warmup_steps = max(1, int(0.10 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_val_loss = float("inf")
    best_val_acc = 0.5
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    g = torch.Generator(device=device)
    g.manual_seed(seed)

    t_fit0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        if is_seq:
            perm = torch.randperm(starts_all.numel(), generator=g, device=device)
            shuffled_starts = starts_all[perm]
            for b0 in range(0, int(shuffled_starts.numel()), batch_size):
                b_starts = shuffled_starts[b0 : b0 + batch_size]
                idx = b_starts.unsqueeze(1) + seq_offsets.unsqueeze(0)
                x_batch = train_gpu[idx]
                y_batch = train_gpu[idx + 1].float()

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits_seq = model.forward_sequence(x_batch)  # type: ignore[operator]
                    loss = F.binary_cross_entropy_with_logits(
                        logits_seq[:, eff_burn:].float(),
                        y_batch[:, eff_burn:],
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
        else:
            perm = torch.randperm(targets_idx_all.numel(), generator=g, device=device)
            shuffled_t = targets_idx_all[perm]
            for b0 in range(0, int(shuffled_t.numel()), batch_size):
                b_t = shuffled_t[b0 : b0 + batch_size]
                w_idx = b_t.unsqueeze(1) + win_offsets.unsqueeze(0)
                x_batch = train_gpu[w_idx]
                y_batch = train_gpu[b_t].float()

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(x_batch)
                    loss = F.binary_cross_entropy_with_logits(logits.float(), y_batch)
                loss.backward()
                optimizer.step()
                scheduler.step()

        val_loss, val_acc, _ = evaluate_Exact_windows(
            model,
            split.val,
            context=context,
            k_max=split.k_max,
            device=device,
            batch_size=eval_batch_size,
            use_bf16=use_bf16,
        )

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        elif epoch >= min_epochs:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    fit_seconds = time.perf_counter() - t_fit0

    # Freeze best validation checkpoint before touching split.test
    model.load_state_dict(best_state)
    model.eval()
    if checkpoint_path:
        torch.save(
            {
                "model_state_dict": best_state,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "best_val_acc": best_val_acc,
                "context": context,
            },
            checkpoint_path,
        )

    t_eval0 = time.perf_counter()
    _, _, test_preds = evaluate_Exact_windows(
        model,
        split.test,
        context=context,
        k_max=split.k_max,
        device=device,
        batch_size=eval_batch_size,
        use_bf16=use_bf16,
    )
    eval_seconds = time.perf_counter() - t_eval0

    info = {
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "best_val_acc": round(best_val_acc, 5),
    }
    return test_preds, fit_seconds, eval_seconds, info
