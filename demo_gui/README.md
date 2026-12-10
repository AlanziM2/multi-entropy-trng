# TRNG Demo Day GUI (Raspberry Pi 5)

Interactive demonstration front end for the full multi-entropy TRNG pipeline, aligned with the final evaluated settings in `code/`.

> **Demo-only note:** Full 256-bit keys and 96-bit nonces are displayed and editable in this GUI so evaluators can inspect HKDF derivation and test how flipping a single hex character breaks AEAD decryption. Do not use demo-displayed keys for real secrets.

## Alignment with Final Evaluated Implementation (`code/`)

| Parameter | Final Evaluated Setting (now matched in `demo_gui/app.py`) |
|---|---|
| Min-entropy constants (`H`) | Visual `0.827562`, Acoustic `0.810747`, CPU Jitter `0.865415` (RCT cutoffs `26 / 26 / 25`, APT `653 / 660 / 638`) |
| Camera exposure | Fixed at `10,000 µs` (one full 100 Hz mains flicker cycle), gain `1.0`, white balance off (`ColourGains = (1.0, 1.0)`) |
| Colour processing | Three separate colour channels (`B, G, R`), full-colour live preview |
| Upper clipping threshold | `HIGH = 240` (skips near-saturated pixels; switchable to `255` live to demonstrate stuck pixels) |
| Region of interest | Lamp ROI `(200, 0, 287, 440)` with live overlay (switchable to Full Frame) |
| CPU configuration | `54 MHz` ticks / `1,000` loop steps on Raspberry Pi 5, with live CPU governor, clock, and temperature readout |

## Running on Raspberry Pi 5 (Demo Day)

1. Lock the CPU governor to `performance` before starting (matches the final evaluation):
   ```bash
   echo performance | sudo tee /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
   ```
2. Install Python dependencies (if not already installed):
   ```bash
   pip install flask numpy opencv-python sounddevice cryptography
   ```
3. Launch the GUI directly on the Pi 5:
   ```bash
   # Open locally in the Pi's browser:
   python3 demo_gui/app.py --browser --port 5000

   # Or expose on the Pi's LAN IP so a laptop/projector can display it:
   python3 demo_gui/app.py --host 0.0.0.0 --port 5000

   # Optional: point explicitly to the compiled NIST SP 800-90B binary
   python3 demo_gui/app.py --browser --ea-bin ~/SP800-90B_EntropyAssessment/cpp/ea_non_iid
   ```

## Running as an App Window (Recommended for Demo Day)

`launch_demo.sh` opens a terminal on the left that shows a live log of what the scripts are doing (captures, health tests, pool, HKDF, NIST, ML, encryption), and the demo in its own Chromium app window on the right, with no tabs, address bar or menus. It also switches the CPU governor to `performance`, asking for your password once if needed. Closing the app window stops the server and frees the camera and microphone.

If the Pi camera reports "Camera not available" while you are logged into the desktop, PipeWire is holding it. This stops it (delete the file to undo):

```bash
mkdir -p ~/.config/wireplumber/wireplumber.conf.d
printf 'wireplumber.profiles = {\n  main = {\n    monitor.libcamera = disabled\n  }\n}\n' > ~/.config/wireplumber/wireplumber.conf.d/50-trng-no-libcamera.conf
systemctl --user restart wireplumber pipewire
```

```bash
cd demo_gui
./install_launcher.sh      # once: adds a "TRNG Demo" icon to the desktop and the menu
./launch_demo.sh           # or double-click the icon
./launch_demo.sh --kiosk   # full screen (Alt+F4 to close)
```

All bits are captured and tested in Python on the Pi (raw `picamera2` frames, `sounddevice` samples, the timing loop). The window only displays results; its JPEG camera preview is never used as entropy.

## GPU-Trained Predictors on the Pi

The lab tab runs six predictors that learn from each live capture (Majority, Persistence, Lag-Best, Counting-Table, Linear-32, MLP-32). It also runs the four GPU-trained models from Chapter 5 (LogReg-256, DilatedCNN-256, GRU-256, CausalTransformer-256) when PyTorch and `demo_gui/models/` are present. These were trained once on the final-session run-1 captures with the same settings as the evaluation (`ml_eval/train_demo_models.py`, seed 101), and on the Pi they only predict: they check whether patterns learned from earlier captures show up in new live bits (the cross-capture test). Predicting 65,536 bits takes about 15 s for all four on the Pi 5 CPU.

```bash
pip install --user --break-system-packages torch --index-url https://download.pytorch.org/whl/cpu
```

Use the CPU index: the default PyPI build for aarch64 pulls several GB of CUDA packages.

## Tabs Included

1. **Live Pipeline & Encrypt:** Live camera (colour + ROI overlay), microphone waveform, and CPU jitter tick spread; device pickers; per-source target presets (`Final Rig`, `Sign-Compare`, `High<255`, `Full Frame`, `Dead Zeros`); individual source capture that autofills the **SHA-256 Entropy Pool**; full 256-bit Seed, AES-256-GCM Key/Nonce, and ChaCha20-Poly1305 Key/Nonce display; side-by-side live encryption.
2. **Decrypt & Tamper Lab:** Autofilled editable Key, Nonce, Ciphertext+Tag, and AAD Header fields with one-click 1-bit flip buttons and live byte-diff highlighting to demonstrate immediate AEAD `InvalidTag` rejection.
3. **Live NIST SP 800-90B & ML Lab:** Background runner with waiting animations that captures `32,768` bits (quick demo) or `1,000,000` bits (official NIST), executes the real compiled C++ `ea_non_iid` binary on the Pi 5 (with fast Python SP 800-90B estimators as fallback) plus a live 4-predictor CPU ML audit (`Majority`, `Order-8 Counting Table`, `Linear-32`, `Neural MLP-32`), and records a side-by-side comparison table across target modes.
4. **Final Pi 5 & 4-Tier ML Results:** Filterable table and zoomable figure gallery loaded directly from `data/ml/pi_ch5_complete/` and `data/ml/ch5_final_v2/`.
