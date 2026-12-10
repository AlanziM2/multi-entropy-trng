# Harnessing Physical Chaos — Multi-Entropy TRNG Capstone

**Course:** ELEG480 / CPEG480 / STEG480 — Capstone Design Project II, American University of Kuwait (AUK)  
**Team:** Mohammed Alanzi, Ali Ahmad, Abduallah Al-Hamer, Zeyad Shamsaldeen  
**Supervisors:** Dr. Muhammad Ikram (Supervisor), Dr. Khalid Sultan (Co-Supervisor)

## Overview

An open-source, multi-source True Random Number Generator (TRNG) on commodity hardware (Raspberry Pi 5) that combines three independent physical entropy sources—visual chaos (lava lamp + Camera Module 3 NoIR), ambient acoustic noise (USB microphone), and computational CPU timing jitter—health-tested individually under NIST SP 800-90B (RCT and APT), mixed into a SHA-256 entropy pool, and used to derive keys and nonces via HKDF-SHA256 for AES-256-GCM and ChaCha20-Poly1305.

The core contribution is measuring each source's min-entropy individually on raw pre-hash samples under NIST SP 800-90B rather than evaluating only the final hashed output bitstream.

## Folder Structure

| Folder / File | Purpose |
|---|---|
| `code/` | Final Raspberry Pi 5 Python scripts (`visual_capture.py`, `acoustic_capture.py`, `jitter_capture.py`, `keygen.py`, `make_reference.py`), `session/` helpers, and `old/` archive |
| `proposed_code/` | Candidate script upgrades + helper prototypes (archived; not used for final runs) |
| `data/` | Final measured outputs for Chapter 5 (`nist/`, `keygen/`, `logs/`, `settings/`, `images/`, `ml/`, `session_scripts/`) |
| `ml_eval/` | Four-tier PyTorch next-bit predictability evaluation suite and results |
| `stand/` | 3D-printable Camera Rig v2 (`source/` OpenSCAD, `stl/`, `viewer/`, assembly instructions) |
| `test_figures/` | Capture diagnostic frames, frame differences, bitmaps, and terminal outputs |
| `demo_gui/` | Live demonstration app for the Raspberry Pi 5 (see [Running the demo](#running-the-demo)) |
| `sources/` | Notes / PDFs for cited papers |
| `docs/` | Supplementary evaluation plan (`ml_eval_plan.md`) |
| `decisions.md` | Project and final-session decision log |

## Running the Demo

On the Raspberry Pi 5, from `demo_gui/`, run `./install_launcher.sh` once to add a desktop icon, then start the demo
from the icon or with `./launch_demo.sh`. It opens a live log terminal and the app window side by side.
Setup, dependencies and troubleshooting are in [`demo_gui/README.md`](demo_gui/README.md).

## License

Released under the MIT License. See [`LICENSE`](LICENSE).

## Use of AI tools
AI tools were used to help draft and check parts of the code and report; all final writing,
experiments and results are the team's own.
