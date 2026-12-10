# Raspberry Pi 5 Hardware ML Predictability Results (Unified Complete Table)

- **Seeds:** `[101, 102, 103]` (3 predefined seeds per stream, identical settings across all runs).
- **Important Note on `lampoff`:** With the lava lamp switched off at fixed `10 ms` exposure and `gain 1.0`, ~89-90% of samples are `0`. Therefore, the **Majority** baseline (constant `0` guess) already achieves `~89%` accuracy; compare neural models directly against the `Majority` column to separate static zero-bias from sequential structure.
- **Faulty Settings (Rejected):** `flicker_visual_lamp_roi_run1` (`1.56 ms` auto-exposure mains flicker), `stuck_visual_lamp_roi_run1`, and `nowb255_test` (`--high 255` stuck saturated pixels) are explicitly grouped as **faulty settings (rejected)** rather than normal operating results.

| Group | Stream | Split | Majority (%) | Counting (%) | LogReg (%) | 1D-CNN (%) | GRU (%) | Transformer (%) | Min H_model | NIST H_min |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline LSB | `visual_lamp_roi_run1` | within_capture | 49.82% | 49.68% | 50.16% | 50.23% | 50.17% | 50.18% | 0.9908 | 0.8276 |
| Baseline LSB | `visual_lamp_roi_run1->visual_lamp_roi_run2` | cross_capture | 49.98% | 49.92% | 50.01% | 49.96% | 50.02% | 50.02% | 0.9967 | 0.8757 |
| Baseline LSB | `visual_lamp_roi_run1->visual_lamp_roi_run3` | cross_capture | 50.10% | 50.02% | 50.03% | 50.02% | 49.90% | 50.01% | 0.9971 | 0.8293 |
| Baseline LSB | `visual_lamp_full_run1` | within_capture | 50.08% | 50.08% | 49.81% | 50.12% | 50.08% | 50.03% | 0.9945 | 0.8329 |
| Baseline LSB | `visual_lamp_full_run1->visual_lamp_full_run2` | cross_capture | 50.10% | 50.10% | 49.99% | 49.95% | 50.10% | 50.06% | 0.9972 | 0.8423 |
| Baseline LSB | `acoustic_lsb_run1` | within_capture | 50.42% | 50.00% | 50.05% | 50.13% | 50.41% | 50.34% | 0.9881 | 0.8107 |
| Baseline LSB | `acoustic_lsb_run1->acoustic_lsb_run2` | cross_capture | 50.05% | 50.01% | 49.99% | 49.99% | 50.05% | 50.01% | 0.9987 | 0.8537 |
| Baseline LSB | `acoustic_lsb_run1->acoustic_lsb_run3` | cross_capture | 49.89% | 49.92% | 49.92% | 50.03% | 49.89% | 49.90% | 0.9967 | 0.8465 |
| Baseline LSB | `jitter_performance_lsb_run1` | within_capture | 50.01% | 50.26% | 50.03% | 50.04% | 50.05% | 49.98% | 0.9898 | 0.8654 |
| Baseline LSB | `jitter_performance_lsb_run1->jitter_performance_lsb_run2` | cross_capture | 50.00% | 50.03% | 50.04% | 50.07% | 49.95% | 49.97% | 0.9974 | 0.8694 |
| Baseline LSB | `jitter_performance_lsb_run1->jitter_performance_lsb_run3` | cross_capture | 50.10% | 50.00% | 49.98% | 50.04% | 49.98% | 50.05% | 0.9970 | 0.8700 |
| Baseline LSB | `reference_urandom_run1` | within_capture | 49.94% | 49.87% | 50.03% | 49.90% | 49.99% | 50.06% | 0.9962 | 0.8861 |
| Baseline LSB | `reference_urandom_run1->reference_urandom_run2` | cross_capture | 49.96% | 50.04% | 50.04% | 49.97% | 50.05% | 50.04% | 0.9987 | 0.8378 |
| Restart (1kx1k) | `restart_visual` | within_capture | 50.12% | 50.09% | 49.93% | 50.02% | 50.15% | 50.06% | 0.9947 | 0.8257 |
| Restart (1kx1k) | `restart_acoustic` | within_capture | 50.00% | 50.16% | 49.95% | 49.99% | 49.98% | 50.00% | 0.9953 | 0.8095 |
| Restart (1kx1k) | `restart_jitter` | within_capture | 49.84% | 49.91% | 50.05% | 49.94% | 50.16% | 49.85% | 0.9939 | 0.8237 |
| Compare Mode | `visual_lamp_roi_compare_run1` | within_capture | 50.30% | 66.17% | 66.42% | 66.47% | 66.55% | 66.52% | 0.5875 | 0.1282 |
| Compare Mode | `visual_lamp_roi_compare_run1->visual_lamp_roi_compare_run2` | cross_capture | 49.41% | 62.89% | 62.77% | 62.89% | 62.86% | 62.83% | 0.6684 | 0.2992 |
| Compare Mode | `acoustic_compare_run1` | within_capture | 50.89% | 76.72% | 78.98% | 81.92% | 81.98% | 82.21% | 0.2826 | 0.2337 |
| Compare Mode | `acoustic_compare_run1->acoustic_compare_run2` | cross_capture | 50.92% | 76.29% | 78.55% | 81.59% | 81.68% | 81.90% | 0.2881 | 0.2338 |
| Compare Mode | `jitter_performance_compare_run1` | within_capture | 50.27% | 79.84% | 79.84% | 79.84% | 79.84% | 79.84% | 0.3249 | 0.2608 |
| Compare Mode | `jitter_performance_compare_run1->jitter_performance_compare_run2` | cross_capture | 50.33% | 73.75% | 73.75% | 73.75% | 73.75% | 73.75% | 0.4392 | 0.2769 |
| Lamp OFF | `visual_lampoff_full_run1` | within_capture | 88.66% | 88.66% | 88.66% | 88.66% | 88.66% | 88.66% | 0.1736 | 0.0964 |
| Lamp OFF | `visual_lampoff_full_run1->visual_lampoff_full_run2` | cross_capture | 88.54% | 88.54% | 88.54% | 88.54% | 88.54% | 88.54% | 0.1756 | 0.0972 |
| Lamp OFF | `visual_lampoff_roi_run1` | within_capture | 89.54% | 89.54% | 89.42% | 89.52% | 89.54% | 89.54% | 0.1594 | 0.0764 |
| Lamp OFF | `visual_lampoff_roi_run1->visual_lampoff_roi_run2` | cross_capture | 89.62% | 89.62% | 89.53% | 89.59% | 89.62% | 89.62% | 0.1582 | 0.0797 |
| Stress Test | `acoustic_noisy_lsb_run1` | within_capture | 49.91% | 50.20% | 50.24% | 49.95% | 50.01% | 49.92% | 0.9932 | 0.8355 |
| Stress Test | `acoustic_noisy_lsb_run1->acoustic_noisy_lsb_run2` | cross_capture | 49.94% | 50.02% | 49.95% | 50.05% | 49.99% | 49.95% | 0.9982 | 0.8164 |
| Stress Test | `jitter_ondemand_lsb_run3` | within_capture | 50.15% | 49.82% | 50.18% | 50.13% | 50.18% | 49.97% | 0.9947 | 0.5301 |
| Stress Test | `jitter_performance_load_lsb_run1` | within_capture | 50.05% | 50.20% | 49.99% | 50.08% | 50.11% | 50.01% | 0.9941 | 0.4855 |
| Stress Test | `jitter_performance_load_lsb_run1->jitter_performance_load_lsb_run2` | cross_capture | 49.91% | 49.96% | 50.04% | 50.05% | 50.06% | 50.01% | 0.9960 | 0.6434 |
| Faulty settings (rejected) | `nowb255_test` | within_capture | 52.83% | 52.83% | 52.53% | 52.56% | 52.76% | 52.75% | 0.9206 | 0.0485 |
| Faulty settings (rejected) | `flicker_visual_lamp_roi_run1` | within_capture | 57.83% | 58.02% | 58.21% | 58.02% | 58.14% | 58.17% | 0.7807 | N/A |
| Faulty settings (rejected) | `flicker_visual_lamp_roi_run1->flicker_visual_lamp_roi_run2` | cross_capture | 51.47% | 52.13% | 51.68% | 51.69% | 51.81% | 51.83% | 0.9397 | N/A |
| Faulty settings (rejected) | `stuck_visual_lamp_roi_run1` | within_capture | 55.03% | 54.94% | 54.88% | 54.74% | 54.82% | 54.67% | 0.8618 | N/A |
| Faulty settings (rejected) | `stuck_visual_lamp_roi_run1->stuck_visual_lamp_roi_run2` | cross_capture | 60.55% | 60.50% | 60.58% | 60.34% | 60.17% | 60.13% | 0.7232 | N/A |
