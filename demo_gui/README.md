# TRNG demo GUI

A one-page demo of the whole pipeline: camera, microphone and CPU timing jitter
are captured, health-tested, mixed into the SHA-256 entropy pool, and
HKDF-SHA256 derives keys that encrypt and decrypt a message.

**This is a demonstration front end. It is not used for any measurement in the
report.** The numbers in Chapter 5 come from the scripts in `code/` run on the Pi.

## Run it

On Windows, double-click `demo_gui_exe/TRNG_Demo.exe`. It opens in its own
window and needs no Python. Closing the window stops it.

From source (Windows or the Pi):

```
pip install flask numpy opencv-python sounddevice cryptography pywebview
python demo_gui/app.py
```

This also opens its own window. Add `--browser` to show it in the web browser
instead, which is the fallback if `pywebview` is not installed.

The window is drawn with the system's web view (WebView2 on Windows), and the
program talks to it over a local address that only this computer can reach.

## What is on the page

- **Three source cards.** Live camera picture, live microphone waveform, and
  live loop timings. Under each one is its setting:
  - Camera: pick the camera.
  - Microphone: pick the input device.
  - CPU jitter: timer frequency in MHz and the number of loop steps.
- **Generate key.** Takes 4,096 samples from each source, runs the Repetition
  Count Test and the Adaptive Proportion Test, and shows PASS or FAIL for each.
  If all three pass, the pool and HKDF steps run and two key fingerprints appear.
- **Simulate a failed source.** Replaces one source with zeros. The health
  tests fail and no key is generated.
- **Encrypt a message.** Encrypt with AES-256-GCM or ChaCha20-Poly1305, then
  decrypt. "Change one bit" alters the ciphertext, and decryption is rejected.

## How it relates to `code/`

The extraction, health tests, pool and key derivation are the same as in the
four scripts, with the same constants:

| Step | From |
|---|---|
| LSB of the frame difference, pixels at 0 or 255 skipped, every 2nd row and column | `visual_capture.py` |
| LSB of each 16-bit sample, clipped samples skipped, 48 kHz | `acoustic_capture.py` |
| LSB of each loop timing counted in timer ticks | `jitter_capture.py` |
| RCT and APT cut-offs, pool layout, HKDF labels, fingerprints | `keygen.py` |

Differences, all on purpose:

- **Nonces.** `keygen.py` encrypts one message per run. The page lets you
  encrypt several under one key, and a nonce must never repeat, so the first
  message uses the label from `keygen.py` and each later one gets its own label.
- **Windows.** A webcam keeps its automatic exposure and noise reduction, which
  the Pi script switches off. The Windows clock ticks every 100 ns (10 MHz), so
  the loop defaults to 20,000 steps there; with 1,000 steps the timing varies by
  less than one tick and the jitter source fails its health tests. On the Pi the
  defaults are 54 MHz and 1,000 steps, as in `jitter_capture.py`.
- **Min-entropy values.** The health-test cut-offs use the development values
  from `keygen.py`, which were measured on the Pi. On another computer they are
  only placeholders.

## What has been tested

On Windows 11 with Python 3.13, with a USB microphone and **no camera attached**:

- The page loads, lists devices and shows the live microphone and jitter views.
- With no camera, Generate key reports the visual source as FAIL and makes no key.
- With the camera replaced by a test stand-in: keys are generated, two runs give
  different fingerprints, both ciphers decrypt correctly, a changed bit is
  rejected, and a simulated failed source blocks key generation.

Not tested: a real camera on Windows, and anything on the Raspberry Pi
(including the `picamera2` path). Try those before relying on it for a demo.
