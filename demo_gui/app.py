"""
TRNG Demo Day GUI — Live Raspberry Pi 5 & Desktop Demonstration Front End.

Matches the final evaluated pipeline in code/:
  - Final per-source min-entropy constants from code/keygen.py:
      visual = 0.827562, acoustic = 0.810747, jitter = 0.865415
  - Visual source (code/visual_capture.py):
      fixed 10,000 us exposure (one 100 Hz mains cycle), analogue gain 1.0,
      white balance off (ColourGains = (1.0, 1.0)), 3 colour channels (--color),
      upper clipping threshold HIGH = 240, lamp ROI (200, 0, 287, 440), STEP = 2
  - Acoustic source (code/acoustic_capture.py):
      48 kHz, 16-bit mono, LSB extraction (plus optional sign-comparison mode)
  - CPU jitter source (code/jitter_capture.py):
      54 MHz timer ticks, 1,000 loop steps on Pi 5 (with live governor/temp readout)
  - Health tests (SP 800-90B RCT & APT, alpha = 2^-20), SHA-256 entropy pool,
      HKDF-SHA256 key/nonce derivation, AES-256-GCM & ChaCha20-Poly1305 AEAD.

DEMO-ONLY DISCLOSURE:
  Full raw keys and nonces are displayed and editable in this GUI so audiences
  can inspect key derivation and test how flipping a single hex character breaks
  authenticated decryption. Do NOT use demo-displayed keys for real secrets.

Run on Raspberry Pi 5 or Windows:
  python3 demo_gui/app.py --browser --host 0.0.0.0 --port 5000
  python3 demo_gui/app.py              (opens in pywebview window if installed)
"""
import argparse
import csv
import logging
import sys
import hashlib
import math
import os
import platform
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import webbrowser
from pathlib import Path

os.environ.setdefault("LIBCAMERA_LOG_LEVELS", "*:ERROR")   # keep libcamera chatter out of the live log
import cv2
import numpy as np
import sounddevice as sd
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from flask import Flask, Response, jsonify, request, send_from_directory
from statistics import NormalDist

import pretrained

HERE = Path(__file__).parent
REPO_ROOT = HERE.parent
DATA_ML_DIR = REPO_ROOT / "data" / "ml"
WINDOWS = platform.system() == "Windows"
IS_ARM_LINUX = (platform.machine().lower() in ("aarch64", "arm64")) and not WINDOWS

# ---- Live activity log, shown in the terminal window next to the demo ----
_TTY = sys.stdout.isatty()
_TAG_COLOUR = {"VISUAL": "35", "ACOUSTIC": "36", "JITTER": "33", "HEALTH": "32", "POOL": "34",
               "HKDF": "34", "AEAD": "37", "NIST": "95", "ML": "96", "LAB": "97", "CAMERA": "35",
               "SYSTEM": "90"}
_LEVEL_COLOUR = {"ok": "32", "bad": "31", "warn": "33", "dim": "90"}


def log(tag, msg, level=None):
    """Print one readable line describing what the pipeline is doing right now."""
    ts = time.strftime("%H:%M:%S")
    if _TTY:
        reset = "\033[0m"
        tag_txt = f"\033[1;{_TAG_COLOUR.get(tag, '37')}m{tag:<8}{reset}"
        msg_txt = f"\033[{_LEVEL_COLOUR[level]}m{msg}{reset}" if level in _LEVEL_COLOUR else msg
        print(f"\033[90m{ts}{reset}  {tag_txt}  {msg_txt}", flush=True)
    else:
        print(f"{ts}  {tag:<8}  {msg}", flush=True)

# ---- Final evaluated constants from code/keygen.py (2026-11-30 Pi 5 session) ----
H = {
    "visual": 0.827562,     # visual_lamp_roi_run1 (lowest of 5 runs)
    "acoustic": 0.810747,   # acoustic_lsb_run1 (lowest of 3 runs)
    "jitter": 0.865415,     # jitter_performance_lsb_run1 (lowest of 3 runs)
}
H_RESTART = {
    "visual": 0.825720,
    "acoustic": 0.809454,
    "jitter": 0.823685,
}
ALPHA = 2 ** -20
APT_WINDOW = 1024
TARGET_BITS = 512
N_SAMPLES = 4096
DEFAULT_HEADER = "capstone-demo"

# ---- Final evaluated capture defaults from code/*.py ----
FRAME_W, FRAME_H = 640, 480
DEFAULT_ROI = (200, 0, 287, 440)     # lamp-specific ROI (x, y, w, h)
DEFAULT_EXPOSURE_US = 10000          # 10 ms = one full 100 Hz mains flicker cycle
DEFAULT_GAIN = 1.0
DEFAULT_LOW = 0
DEFAULT_HIGH = 240                   # skips near-saturated pixels (>= 240)
STEP = 2
MAX_FRAMES = 600
RATE, CLIP_LO, CLIP_HI = 48000, -32768, 32767
WORK_PI = 1000


# ===========================================================================
# System / Pi 5 Telemetry Helpers
# ===========================================================================
def read_cpu_status():
    """Read Linux CPU governor, frequency (MHz), and temperature (C) on Pi 5."""
    out = {
        "platform": platform.system(),
        "machine": platform.machine(),
        "is_pi5": IS_ARM_LINUX,
        "governor": None,
        "available_governors": [],
        "freq_mhz": None,
        "temp_c": None,
    }
    if WINDOWS:
        return out
    try:
        p = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        if p.exists():
            out["governor"] = p.read_text().strip()
        p_av = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_available_governors")
        if p_av.exists():
            out["available_governors"] = p_av.read_text().strip().split()
        p_fr = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
        if p_fr.exists():
            out["freq_mhz"] = round(int(p_fr.read_text().strip()) / 1000.0, 1)
        p_t = Path("/sys/class/thermal/thermal_zone0/temp")
        if p_t.exists():
            out["temp_c"] = round(int(p_t.read_text().strip()) / 1000.0, 1)
    except Exception:
        pass
    return out


def find_ea_non_iid(explicit_path=None):
    """Locate the compiled NIST SP 800-90B ea_non_iid binary if installed."""
    candidates = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    which = shutil.which("ea_non_iid")
    if which:
        candidates.append(Path(which))
    home = Path.home()
    candidates.extend([
        home / "SP800-90B_EntropyAssessment" / "cpp" / "ea_non_iid",
        home / "trng" / "SP800-90B_EntropyAssessment" / "cpp" / "ea_non_iid",
        home / "trng_final" / "ea_non_iid",
        home / "trng" / "ea_non_iid",
        Path("/usr/local/bin/ea_non_iid"),
        REPO_ROOT / "ea_non_iid",
    ])
    for c in candidates:
        try:
            if c.is_file() and os.access(c, os.X_OK):
                return str(c)
        except Exception:
            pass
    return None


# ===========================================================================
# Visual Source (matches code/visual_capture.py final settings)
# ===========================================================================
class PiCamera:
    """Raspberry Pi Camera Module 3 NoIR via picamera2 with final locked controls."""

    def __init__(self, exposure_us=DEFAULT_EXPOSURE_US, gain=DEFAULT_GAIN, no_wb=True):
        from picamera2 import Picamera2
        from libcamera import controls
        self._controls = controls
        self.cam = Picamera2()
        self.cam.configure(self.cam.create_video_configuration(
            main={"size": (FRAME_W, FRAME_H), "format": "RGB888"}))
        self.cam.start()
        self.cam.set_controls({
            "NoiseReductionMode": controls.draft.NoiseReductionModeEnum.Off,
            "ExposureValue": -1.0,
        })
        try:
            self.cam.set_controls({"AfMode": controls.AfModeEnum.Auto})
            self.cam.autofocus_cycle()
        except Exception:
            pass
        time.sleep(1.0)
        self.applied = {}
        self.apply_lock(exposure_us=exposure_us, gain=gain, no_wb=no_wb)

    def apply_lock(self, exposure_us=DEFAULT_EXPOSURE_US, gain=DEFAULT_GAIN, no_wb=True):
        meta = self.cam.capture_metadata()
        lock = {
            "AeEnable": False,
            "AwbEnable": False,
            "ExposureTime": int(exposure_us) if exposure_us is not None else meta.get("ExposureTime", DEFAULT_EXPOSURE_US),
            "AnalogueGain": float(gain) if gain is not None else meta.get("AnalogueGain", DEFAULT_GAIN),
            "ColourGains": (1.0, 1.0) if no_wb else meta.get("ColourGains", (1.0, 1.0)),
        }
        if "LensPosition" in meta:
            lock["AfMode"] = self._controls.AfModeEnum.Manual
            lock["LensPosition"] = meta["LensPosition"]
        self.cam.set_controls(lock)
        time.sleep(0.5)
        applied = self.cam.capture_metadata()
        self.applied = {
            "exposure_us": applied.get("ExposureTime"),
            "gain": round(float(applied.get("AnalogueGain", 0.0)), 3),
            "colour_gains": [round(float(x), 3) for x in applied.get("ColourGains", (1.0, 1.0))],
        }
        return self.applied

    def read(self):
        return True, self.cam.capture_array("main")

    def release(self):
        self.cam.stop()
        self.cam.close()


def pi_camera_available():
    try:
        import picamera2  # noqa: F401
        return True
    except Exception:
        return False


def open_camera(cam_id, exposure_us=DEFAULT_EXPOSURE_US, gain=DEFAULT_GAIN, no_wb=True):
    if cam_id == "pi":
        return PiCamera(exposure_us=exposure_us, gain=gain, no_wb=no_wb)
    cap = cv2.VideoCapture(int(cam_id), cv2.CAP_DSHOW) if WINDOWS else cv2.VideoCapture(int(cam_id))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("camera could not be opened")
    return cap


class Camera:
    """Keeps the selected camera open and serves colour frames + final capture pipeline."""

    def __init__(self):
        self.cond = threading.Condition()
        self.frame = None               # newest BGR frame (640x480x3)
        self.seq = 0
        self.want = None
        self.generation = 0
        self.current = None
        self.error = "No camera selected"
        self.applied = {}

        # Final evaluated defaults (code/visual_capture.py)
        self.exposure_us = DEFAULT_EXPOSURE_US
        self.gain = DEFAULT_GAIN
        self.no_wb = True
        self.color = True
        self.low = DEFAULT_LOW
        self.high = DEFAULT_HIGH
        self.use_roi = True
        self.roi = list(DEFAULT_ROI)    # [x, y, w, h]
        self.method = "lsb"             # "lsb" | "compare"
        self.show_roi_overlay = True
        self._cap_ref = None
        self._relock_needed = False

        threading.Thread(target=self._run, daemon=True).start()

    def select(self, cam_id):
        with self.cond:
            self.want = cam_id
            self.generation += 1

    def request_relock(self):
        with self.cond:
            self._relock_needed = True

    def get_config(self):
        return {
            "exposure_us": self.exposure_us,
            "gain": self.gain,
            "no_wb": self.no_wb,
            "color": self.color,
            "low": self.low,
            "high": self.high,
            "use_roi": self.use_roi,
            "roi": list(self.roi),
            "method": self.method,
            "applied": dict(self.applied),
            "is_pi_camera": self.current == "pi",
        }

    def _run(self):
        cap, seen = None, -1
        while True:
            if seen != self.generation:
                seen = self.generation
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = None
                self._cap_ref = None
                with self.cond:
                    self.frame = None
                self.current = None
                self.applied = {}
                if self.want is None:
                    self.error = "No camera selected"
                else:
                    try:
                        cap = open_camera(self.want, self.exposure_us, self.gain, self.no_wb)
                        self._cap_ref = cap
                        self.current, self.error = self.want, None
                        if isinstance(cap, PiCamera):
                            self.applied = dict(cap.applied)
                            a = self.applied
                            log("CAMERA", f"Pi Camera Module 3 NoIR opened and locked: exposure {a.get('exposure_us')} us, "
                                          f"gain {a.get('gain')}, colour gains {a.get('colour_gains')}, noise reduction off")
                        else:
                            log("CAMERA", f"USB camera {self.want} opened (not the evaluated Pi camera)", "warn")
                    except Exception as e:
                        self.error = f"Camera not available ({e})"
                        log("CAMERA", f"camera could not be opened: {e}", "bad")
            if cap is None:
                time.sleep(0.2)
                continue
            if self._relock_needed:
                self._relock_needed = False
                if isinstance(cap, PiCamera):
                    try:
                        self.applied = cap.apply_lock(self.exposure_us, self.gain, self.no_wb)
                    except Exception:
                        pass
            ok, frame = cap.read()
            if not ok or frame is None:
                self.error = "Camera gives no frames"
                time.sleep(0.2)
                continue
            self.error = None
            with self.cond:
                self.frame = frame
                self.seq += 1
                self.cond.notify_all()

    def _next_frame(self, seq):
        with self.cond:
            if not self.cond.wait_for(lambda: self.frame is not None and self.seq != seq, timeout=3):
                raise RuntimeError(self.error or "camera gives no frames")
            return self.frame.copy(), self.seq

    def _extract_array(self, frame, color, use_roi, roi):
        fh, fw = frame.shape[:2]
        if use_roi:
            rx, ry, rw, rh = roi
            rx = max(0, min(rx, fw - 2 * STEP))
            ry = max(0, min(ry, fh - 2 * STEP))
            rw = max(2 * STEP, min(rw, fw - rx))
            rh = max(2 * STEP, min(rh, fh - ry))
            crop = frame[ry:ry + rh, rx:rx + rw]
        else:
            crop = frame
        if not color:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return crop[::STEP, ::STEP].astype(np.int16)

    def capture(self, n, overrides=None, progress_cb=None):
        """Capture n raw 1-bit visual samples matching code/visual_capture.py."""
        ov = overrides or {}
        color = bool(ov.get("color", self.color))
        use_roi = bool(ov.get("use_roi", self.use_roi))
        roi = list(ov.get("roi", self.roi))
        low = int(ov.get("low", self.low))
        high = int(ov.get("high", self.high))
        method = ov.get("method", self.method)
        if method not in ("lsb", "compare"):
            method = "lsb"

        prev_f, seq = self._next_frame(-1)
        prev = self._extract_array(prev_f, color, use_roi, roi)
        chunks, got, frames = [], 0, 0
        usable, total, abs_sum, big_changes = 0, 0, 0, 0

        while got < n and frames < MAX_FRAMES:
            cur_f, seq = self._next_frame(seq)
            cur = self._extract_array(cur_f, color, use_roi, roi)
            diff = cur - prev
            alive = (prev > low) & (prev < high) & (cur > low) & (cur < high)
            live = diff[alive]
            if method == "lsb":
                bits = (live & 1).astype(np.uint8)
            else:
                nz = live[live != 0]
                bits = (nz > 0).astype(np.uint8)
            chunks.append(bits)
            got += bits.size
            usable += int(alive.sum())
            total += int(alive.size)
            abs_sum += int(np.abs(live).sum())
            big_changes += int((np.abs(live) > 2).sum())
            frames += 1
            prev = cur
            if progress_cb:
                progress_cb(min(1.0, got / max(1, n)), f"Visual frame {frames} ({min(got, n):,}/{n:,} bits)")

        if got == 0:
            raise RuntimeError("0 usable pixels (scene fully black or above clip threshold)")
        out = np.concatenate(chunks)[:n]
        usable_pct = usable / max(1, total)
        mean_diff = abs_sum / max(1, usable)
        big_pct = big_changes / max(1, usable)
        mode_tag = f"{'color' if color else 'gray'}, {'ROI' if use_roi else 'full'}, high<{high}, {method}"
        info = {
            "detail": f"{frames} frames | {usable_pct:.1%} usable | mean |Δ|={mean_diff:.2f} | >2: {big_pct:.1%} ({mode_tag})",
            "usable_pct": round(usable_pct * 100, 2),
            "mean_abs_diff": round(mean_diff, 3),
            "big_change_pct": round(big_pct * 100, 2),
            "frames": frames,
            "mode_tag": mode_tag,
        }
        return out, info


def list_cameras(camera):
    """Probe available cameras (Pi camera + OpenCV indices 0-3)."""
    keep = camera.want
    camera.select(None)
    time.sleep(0.45)
    found = []
    if pi_camera_available():
        found.append({"id": "pi", "name": "Raspberry Pi Camera Module 3 NoIR (picamera2)"})
    for i in range(4):
        try:
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW) if WINDOWS else cv2.VideoCapture(i)
            ok = cap.isOpened() and cap.read()[0]
            cap.release()
            if ok:
                found.append({"id": str(i), "name": f"USB / OpenCV Camera {i}"})
        except Exception:
            pass
    ids = [c["id"] for c in found]
    if keep not in ids:
        keep = ids[0] if ids else None
    camera.select(keep)
    return found, keep


# ===========================================================================
# Acoustic Source (matches code/acoustic_capture.py)
# ===========================================================================
class Mic:
    """Keeps one input stream open: 16-bit mono, 48 kHz when supported."""

    def __init__(self):
        self.stream = None
        self.device = None
        self.rate = RATE
        self.error = "No microphone selected"
        self.level = 0.0
        self.wave = np.zeros(128, dtype=np.int16)
        self.collect = None
        self.overflows = 0
        self.method = "lsb"

    def _callback(self, indata, frames, when, status):
        x = indata[:, 0]
        if status.input_overflow:
            self.overflows += 1
        self.level = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) / 32768.0)
        self.wave = x[:: max(1, len(x) // 128)][:128].copy()
        buf = self.collect
        if buf is not None:
            buf.append(x.astype(np.int32))

    def select(self, device):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        self.device, self.level = device, 0.0
        self.wave = np.zeros(128, dtype=np.int16)
        if device is None:
            self.error = "No microphone selected"
            return
        last = None
        rates = [RATE]
        try:
            dr = int(sd.query_devices(device)["default_samplerate"])
            if dr not in rates:
                rates.append(dr)
        except Exception:
            pass
        for rate in rates:
            try:
                self.stream = sd.InputStream(device=device, samplerate=rate, channels=1,
                                             dtype="int16", blocksize=1024,
                                             callback=self._callback)
                self.stream.start()
                self.rate, self.error = rate, None
                return
            except Exception as e:
                last = e
                self.stream = None
        self.error = f"Microphone not available ({last})"

    def capture(self, n, overrides=None, progress_cb=None):
        """Extract n bits via LSB or sign-comparison (compare), skipping clipped samples."""
        if self.stream is None:
            raise RuntimeError(self.error or "no microphone")
        ov = overrides or {}
        method = ov.get("method", self.method)
        if method not in ("lsb", "compare"):
            method = "lsb"
        buf = []
        self.collect = buf
        # Allow enough time for large captures (e.g., 1M samples at 48 kHz ~= 21 s)
        est_sec = max(10.0, (n / max(8000, self.rate)) * 1.8 + 5.0)
        deadline = time.time() + est_sec
        try:
            last_report = 0.0
            while True:
                time.sleep(0.03)
                if buf:
                    x = np.concatenate(buf)
                    ok = (x > CLIP_LO) & (x < CLIP_HI)
                    live = x[ok]
                    if method == "lsb":
                        got = int(live.size)
                    else:
                        d = np.diff(live)
                        got = int((d != 0).sum())
                    now = time.time()
                    if progress_cb and (now - last_report > 0.15 or got >= n):
                        last_report = now
                        progress_cb(min(1.0, got / max(1, n)),
                                    f"Acoustic {min(got, n):,}/{n:,} bits ({self.rate:,} Hz, {method})")
                    if got >= n:
                        break
                if time.time() > deadline:
                    raise RuntimeError("timed out waiting for usable audio samples")
        finally:
            self.collect = None

        clipped_pct = float((~ok).mean() * 100.0) if x.size else 0.0
        if method == "lsb":
            bits = (live & 1).astype(np.uint8)[:n]
        else:
            d = np.diff(live)
            bits = (d[d != 0] > 0).astype(np.uint8)[:n]
        info = {
            "detail": f"{self.rate:,} Hz | {len(np.unique(x[:min(x.size, 96000)])):,} distinct values | {clipped_pct:.2f}% clipped ({method})",
            "clipped_pct": round(clipped_pct, 3),
            "mode_tag": f"{self.rate} Hz, {method}",
        }
        return bits, info


def list_mics():
    try:
        api = sd.default.hostapi
        if api is None or api < 0:
            api = 0
        devices = sd.query_devices()
        found = [{"id": i, "name": d["name"]} for i, d in enumerate(devices)
                 if d["max_input_channels"] > 0 and d["hostapi"] == api]
        # Prefer USB microphone if present on Raspberry Pi
        usb = [m["id"] for m in found if "usb" in m["name"].lower()]
        default = sd.default.device[0]
        ids = [m["id"] for m in found]
        chosen = usb[0] if usb else (default if default in ids else (ids[0] if ids else None))
        return found, chosen
    except Exception:
        return [], None


# ===========================================================================
# Computational Source (CPU Timing Jitter — matches code/jitter_capture.py)
# ===========================================================================
def default_tick_mhz():
    if IS_ARM_LINUX:
        return 54.0
    return round(1e-6 / time.get_clock_info("perf_counter").resolution, 3)


def default_work():
    return WORK_PI if default_tick_mhz() >= 54.0 else 20000


def measure_ns(n, work):
    t = np.empty(n + 1, dtype=np.int64)
    clock = time.perf_counter_ns
    for i in range(n + 1):
        for _ in range(work):
            pass
        t[i] = clock()
    return np.diff(t)


class Jitter:
    def __init__(self):
        self.tick_mhz = default_tick_mhz()
        self.work = default_work()
        self.method = "lsb"
        self.busy = threading.Lock()
        self.recent = np.zeros(96, dtype=np.int64)
        threading.Thread(target=self._live, daemon=True).start()

    def ticks(self, d_ns):
        return np.rint(d_ns / (1000.0 / self.tick_mhz)).astype(np.int64)

    def _live(self):
        while True:
            if not self.busy.locked():
                with self.busy:
                    self.recent = self.ticks(measure_ns(96, min(self.work, 5000)))
            time.sleep(0.25)

    def capture(self, n, overrides=None, progress_cb=None):
        ov = overrides or {}
        method = ov.get("method", self.method)
        if method not in ("lsb", "compare"):
            method = "lsb"
        work = int(ov.get("work", self.work))
        tick_mhz = float(ov.get("tick_mhz", self.tick_mhz))
        batch_size = min(20000, max(2048, n // 10 if n >= 20000 else n))

        chunks, got, all_meds = [], 0, []
        with self.busy:
            while got < n:
                need = min(batch_size, (n - got) + (256 if method == "compare" else 0))
                d_ns = measure_ns(need, work)
                t = np.rint(d_ns / (1000.0 / tick_mhz)).astype(np.int64)
                all_meds.append(int(np.median(t)))
                if method == "lsb":
                    bits = (t & 1).astype(np.uint8)
                else:
                    d = np.diff(t)
                    bits = (d[d != 0] > 0).astype(np.uint8)
                chunks.append(bits)
                got += bits.size
                if progress_cb:
                    progress_cb(min(1.0, got / max(1, n)),
                                f"CPU jitter {min(got, n):,}/{n:,} bits (med {all_meds[-1]:,} ticks, {method})")
        out = np.concatenate(chunks)[:n]
        cpu = read_cpu_status()
        gov_str = f"gov={cpu['governor']}" if cpu["governor"] else f"{tick_mhz:g} MHz"
        info = {
            "detail": f"{work:,} steps | median {int(np.median(all_meds)):,} ticks | {gov_str} ({method})",
            "governor": cpu["governor"],
            "mode_tag": f"{work} steps, {method}",
        }
        return out, info


# ===========================================================================
# Health Tests, Fast SP 800-90B Estimators, Real ea_non_iid, & Live Pi 5 ML
# ===========================================================================
def rct_cutoff(h):
    return 1 + math.ceil(-math.log2(ALPHA) / h)


def apt_cutoff(h, n=APT_WINDOW):
    p = 2 ** -h
    log_pmf = lambda k: (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                         + k * math.log(p) + (n - k) * math.log(1 - p))
    tail = 0.0
    for c in range(n, -1, -1):
        tail += math.exp(log_pmf(c))
        if tail > ALPHA:
            return c + 1
    return n + 1


def run_rct(bits, cutoff):
    if bits.size == 0:
        return False, 0
    edges = np.concatenate(([0], np.flatnonzero(np.diff(bits)) + 1, [bits.size]))
    longest = int(np.diff(edges).max())
    return longest < cutoff, longest


def run_apt(bits, cutoff, n=APT_WINDOW):
    if bits.size == 0:
        return False, 0
    worst = 0
    for s in range(0, bits.size, n):
        w = bits[s:s + n]
        worst = max(worst, int((w == w[0]).sum()))
    return worst < cutoff, worst


def fast_sp80090b_estimators(bits):
    """Fast pure-NumPy SP 800-90B style binary estimators (for live 4k-1M feedback).

    Computes:
      - MCV (SP 800-90B Section 6.3.1 Most Common Value with 99% upper bound)
      - Markov (SP 800-90B Section 6.3.3 binary transition estimate)
      - Lag-1..16 Predictability (fast empirical max lag accuracy)
      - Shannon H1 (for intuitive comparison against min-entropy)
    """
    n = int(bits.size)
    if n < 32:
        return {"h_mcv": 0.0, "h_markov": 0.0, "h_lag": 0.0, "h_shannon": 0.0, "h_fast_min": 0.0}

    # 1. Most Common Value (SP 800-90B §6.3.1, z = 2.576)
    c1 = int(bits.sum())
    c_max = max(c1, n - c1)
    p_hat = c_max / n
    p_u = min(1.0, p_hat + 2.576 * math.sqrt(p_hat * (1.0 - p_hat) / max(1, n - 1)))
    h_mcv = -math.log2(max(p_u, 1e-12))

    # Shannon H1
    p1 = c1 / n
    p0 = 1.0 - p1
    h_shannon = 0.0
    if p1 > 0:
        h_shannon -= p1 * math.log2(p1)
    if p0 > 0:
        h_shannon -= p0 * math.log2(p0)

    # 2. Markov estimate (SP 800-90B §6.3.3 simplified binary 128-step chain bound)
    b0 = bits[:-1]
    b1 = bits[1:]
    n0 = int((b0 == 0).sum())
    n1 = int((b0 == 1).sum())
    p00 = int(((b0 == 0) & (b1 == 0)).sum()) / max(1, n0)
    p01 = 1.0 - p00
    p10 = int(((b0 == 1) & (b1 == 0)).sum()) / max(1, n1)
    p11 = 1.0 - p10
    p_max_trans = max(p00, p01, p10, p11, 0.5)
    # 99% upper confidence on max transition probability
    n_min_state = max(1, min(n0, n1) if min(n0, n1) > 0 else max(n0, n1))
    p_trans_u = min(1.0, p_max_trans + 2.576 * math.sqrt(p_max_trans * (1.0 - p_max_trans) / n_min_state))
    h_markov = -math.log2(max(p_trans_u, 1e-12))

    # 3. Best Lag (1..16) match/anti-match check
    best_lag_acc = 0.5
    for lag in range(1, min(17, n // 4)):
        eq = float((bits[lag:] == bits[:-lag]).mean())
        best_lag_acc = max(best_lag_acc, eq, 1.0 - eq)
    h_lag = -math.log2(max(best_lag_acc, 0.5))

    h_fast_min = min(h_mcv, h_markov, h_lag)
    return {
        "h_mcv": round(h_mcv, 4),
        "h_markov": round(h_markov, 4),
        "h_lag": round(h_lag, 4),
        "h_shannon": round(h_shannon, 4),
        "h_fast_min": round(h_fast_min, 4),
    }


LIVE_PREDICTORS = [("maj", "Majority"), ("pers", "Persistence"), ("lag", "Lag-Best"),
                   ("count", "Counting-Table"), ("lin", "Linear-32"), ("mlp", "Neural MLP-32")]


def run_live_ml_pi5(bits, progress_cb=None, model_cb=None):
    """Fast 6-predictor live ML audit designed for Raspberry Pi 5 CPU (pure NumPy).

    Chronological 70% train / 30% unseen test split:
      1. Majority baseline (0/1 bias)
      2. Persistence (repeat the previous bit), as in the GPU suite
      3. Lag-Best (best lag and polarity chosen on validation data), as in the GPU suite
      4. Order-8 Counting Table (exact conditional n-grams, orders 1..8)
      5. Linear-32 Predictor (regularized linear classifier over 32 previous bits)
      6. Nonlinear MLP-32 (1-hidden-layer ReLU network over 32 previous bits)
    The GPU-trained LogReg-256, DilatedCNN-256, GRU-256 and Transformer-256 are too slow to train on
    the Pi; add_pretrained() runs their frozen GPU-trained versions instead.
    model_cb(key, name, accuracy_percent) is called as each predictor finishes, for live display.
    """
    done = (lambda key, name, acc: model_cb(key, name, round(acc * 100, 2))) if model_cb else (lambda *a: None)
    t0 = time.perf_counter()
    n = int(bits.size)
    if n < 512:
        return {"error": "Need at least 512 bits for ML evaluation"}

    split = int(n * 0.70)
    tr, te = bits[:split], bits[split:]
    n_te = int(te.size)

    # 1. Majority
    if progress_cb:
        progress_cb(0.10, "ML 1/6: Majority baseline...")
    maj_bit = 1 if tr.mean() >= 0.5 else 0
    acc_maj = float((te == maj_bit).mean())
    done("maj", "Majority", acc_maj)
    val_cut = int(tr.size * 0.85)
    tr_sub, val_sub = tr[:val_cut], tr[val_cut:]

    # 2. Persistence: predict that the next bit repeats the previous one
    if progress_cb:
        progress_cb(0.18, "ML 2/6: Persistence baseline...")
    acc_pers = float((te[1:] == te[:-1]).mean())
    n_pers = int(te.size - 1)
    done("pers", "Persistence", acc_pers)

    # 3. Lag-Best: best single lag (and direct or inverted) chosen on validation data only
    if progress_cb:
        progress_cb(0.26, "ML 3/6: Lag-Best baseline...")
    best_lag, invert, best_val_lag = 1, False, -1.0
    for lag in (1, 2, 3, 4, 8, 13, 16, 32, 64, 89, 128, 256):
        if lag >= val_sub.size or lag >= te.size:
            continue
        agree = float((val_sub[lag:] == val_sub[:-lag]).mean())
        for inv, acc in ((False, agree), (True, 1.0 - agree)):
            if acc > best_val_lag:
                best_val_lag, best_lag, invert = acc, lag, inv
    pred_lag = te[:-best_lag] if not invert else 1 - te[:-best_lag]
    acc_lag = float((pred_lag == te[best_lag:]).mean())
    done("lag", f"Lag-Best (lag {best_lag}{', inverted' if invert else ''})", acc_lag)
    n_lag = int(te.size - best_lag)

    # 4. Order-8 Counting Table (fast vectorized bit-packing)
    if progress_cb:
        progress_cb(0.35, "ML 4/6: Order-8 Counting Table (Markov n-grams)...")
    order = 8
    # Build integer context states for orders 1..8 and pick best on validation tail of train

    def make_states(arr, k):
        s = np.zeros(arr.size - k, dtype=np.int32)
        for j in range(k):
            s = (s << 1) | arr[j:arr.size - k + j].astype(np.int32)
        return s, arr[k:]

    best_k, best_val = 1, -1.0
    for k in (1, 2, 4, 6, 8):
        st_tr, y_tr = make_states(tr_sub, k)
        cnt_tot = np.bincount(st_tr, minlength=1 << k)
        cnt_1 = np.bincount(st_tr, weights=y_tr, minlength=1 << k)
        pred_tbl = np.where(cnt_tot > 0, (cnt_1 * 2 >= cnt_tot).astype(np.uint8), maj_bit)
        st_v, y_v = make_states(val_sub, k)
        v_acc = float((pred_tbl[st_v] == y_v).mean())
        if v_acc > best_val:
            best_val, best_k = v_acc, k

    st_all, y_all = make_states(tr, best_k)
    cnt_tot = np.bincount(st_all, minlength=1 << best_k)
    cnt_1 = np.bincount(st_all, weights=y_all, minlength=1 << best_k)
    pred_tbl = np.where(cnt_tot > 0, (cnt_1 * 2 >= cnt_tot).astype(np.uint8), maj_bit)
    st_te, y_te = make_states(te, best_k)
    acc_count = float((pred_tbl[st_te] == y_te).mean())
    done("count", f"Counting-Table (k={best_k})", acc_count)

    # Build sliding 32-bit feature matrix (up to 100k train / 50k test — ~0.6-1.5s on Pi 5)
    K = 32
    max_tr = min(tr.size - K, 100000)
    max_te = min(te.size - K, 50000)
    tr_slice = tr[tr.size - (max_tr + K):]
    te_slice = te[:max_te + K]

    X_tr = np.lib.stride_tricks.sliding_window_view(tr_slice, K)[:-1].astype(np.float32) * 2.0 - 1.0
    y_tr_f = tr_slice[K:].astype(np.float32)
    X_te = np.lib.stride_tricks.sliding_window_view(te_slice, K)[:-1].astype(np.float32) * 2.0 - 1.0
    y_te_f = te_slice[K:].astype(np.float32)

    # 3. Linear-32 (Ridge / Closed-form L2 linear classifier — ultra fast & exact!)
    if progress_cb:
        progress_cb(0.60, "ML 5/6: Linear-32 Predictor (32-bit context)...")
    Xb_tr = np.hstack([X_tr, np.ones((X_tr.shape[0], 1), dtype=np.float32)])
    Xb_te = np.hstack([X_te, np.ones((X_te.shape[0], 1), dtype=np.float32)])
    y_pm = y_tr_f * 2.0 - 1.0
    gram = Xb_tr.T @ Xb_tr + 10.0 * np.eye(K + 1, dtype=np.float32)
    w_lin = np.linalg.solve(gram, Xb_tr.T @ y_pm)
    acc_lin = float(((Xb_te @ w_lin >= 0.0) == (y_te_f >= 0.5)).mean())
    done("lin", "Linear-32", acc_lin)

    # 4. Compact Nonlinear MLP-32 (32 -> 24 ReLU -> 1, mini-batch SGD in pure NumPy)
    if progress_cb:
        progress_cb(0.80, "ML 6/6: Nonlinear MLP-32 Neural Predictor (Pi 5 CPU)...")
    rng = np.random.default_rng(42)
    H_dim = 24
    W1 = rng.normal(0, math.sqrt(2.0 / K), (K, H_dim)).astype(np.float32)
    b1 = np.zeros(H_dim, dtype=np.float32)
    W2 = rng.normal(0, math.sqrt(1.0 / H_dim), (H_dim, 1)).astype(np.float32)
    b2 = np.zeros(1, dtype=np.float32)

    n_mlp_tr = min(X_tr.shape[0], 36000)
    Xm = X_tr[-n_mlp_tr:]
    ym = y_tr_f[-n_mlp_tr:, None]
    lr = 0.03
    bs = 512
    epochs = 8
    for _ in range(epochs):
        perm = rng.permutation(n_mlp_tr)
        for s in range(0, n_mlp_tr, bs):
            idx = perm[s:s + bs]
            xb, yb = Xm[idx], ym[idx]
            z1 = xb @ W1 + b1
            a1 = np.maximum(0.0, z1)
            logits = np.clip(a1 @ W2 + b2, -15.0, 15.0)
            probs = 1.0 / (1.0 + np.exp(-logits))
            dz2 = (probs - yb) / xb.shape[0]
            dW2 = a1.T @ dz2
            db2 = dz2.sum(axis=0)
            da1 = dz2 @ W2.T
            dz1 = da1 * (z1 > 0.0)
            dW1 = xb.T @ dz1
            db1 = dz1.sum(axis=0)
            W2 -= lr * dW2
            b2 -= lr * db2
            W1 -= lr * dW1
            b1 -= lr * db1

    z1_te = np.maximum(0.0, X_te @ W1 + b1)
    logits_te = (z1_te @ W2 + b2).ravel()
    acc_mlp = float(((logits_te >= 0.0) == (y_te_f >= 0.5)).mean())
    done("mlp", "Neural MLP-32", acc_mlp)

    if progress_cb:
        progress_cb(1.0, "Live ML complete")

    # Number of test predictions each model was scored on (they differ slightly by context length)
    n_maj = max(1, n_te)
    n_cnt = max(1, int(y_te.size))
    n_ctx = max(1, int(y_te_f.size))
    models = [
        {"name": "Majority", "acc": round(acc_maj * 100, 2), "n": n_maj,
         "h_model": round(-math.log2(max(acc_maj, 0.5)), 4)},
        {"name": "Persistence", "acc": round(acc_pers * 100, 2), "n": n_pers,
         "h_model": round(-math.log2(max(acc_pers, 0.5)), 4)},
        {"name": f"Lag-Best (lag {best_lag}{', inverted' if invert else ''})", "acc": round(acc_lag * 100, 2), "n": n_lag,
         "h_model": round(-math.log2(max(acc_lag, 0.5)), 4)},
        {"name": f"Counting-Table (k={best_k})", "acc": round(acc_count * 100, 2), "n": n_cnt,
         "h_model": round(-math.log2(max(acc_count, 0.5)), 4)},
        {"name": "Linear-32", "acc": round(acc_lin * 100, 2), "n": n_ctx,
         "h_model": round(-math.log2(max(acc_lin, 0.5)), 4)},
        {"name": "Neural MLP-32", "acc": round(acc_mlp * 100, 2), "n": n_ctx,
         "h_model": round(-math.log2(max(acc_mlp, 0.5)), 4)},
    ]
    best_acc = max(m["acc"] for m in models)
    min_h_model = min(m["h_model"] for m in models)
    maj_pct = round(acc_maj * 100, 2)

    for m, acc in zip(models, (acc_maj, acc_pers, acc_lag, acc_count, acc_lin, acc_mlp)):
        m["acc_raw"] = acc
    ml = {
        "models": models,
        "majority_acc": maj_pct,
        "train_bits": split,
        "test_bits": n_te,
        "noise_n": n_ctx,
        "seconds": round(time.perf_counter() - t0, 2),
    }
    return finalize_ml(ml)


def finalize_ml(ml):
    """Statistical verdict over every predictor in ml["models"] (Majority must be first).

    One-sided z-tests at a family-wise false-alarm rate of 0.1%, split (Bonferroni) over all tests:
    (a) bias: the majority guess vs 50%; (b) every other predictor vs its baseline, which is the
    better of 50% and the majority guess (or, for frozen GPU-trained models scored on different
    bits, the majority share of the bits they were scored on). A truly random stream is flagged at
    most ~0.1% of the time at ANY sample size, while real patterns (bias, compare mode, stuck
    pixels, dead source) give z-scores far above the cut-off. No fixed accuracy threshold is used,
    because a fixed threshold false-alarms on short captures.
    """
    models = ml["models"]
    n_tests = len(models)
    z_crit = round(NormalDist().inv_cdf(1.0 - 0.001 / n_tests), 2)
    se = lambda n: math.sqrt(0.25 / max(1, n))   # standard error of an accuracy near 50%
    maj = models[0]
    acc_maj = maj.get("acc_raw", maj["acc"] / 100.0)
    baseline = max(0.5, acc_maj)
    maj["z"] = round((acc_maj - 0.5) / se(maj["n"]), 2)
    for m in models[1:]:
        acc = m.get("acc_raw", m["acc"] / 100.0)
        m["z"] = round((acc - m.get("baseline", baseline)) / se(m["n"]), 2)
    biased = maj["z"] > z_crit
    beat_maj = any(m["z"] > z_crit for m in models[1:])
    predictable = bool(biased or beat_maj)
    noise_band = z_crit * se(ml.get("noise_n", maj["n"])) * 100.0   # margin a model must beat the baseline by

    if biased and not beat_maj:
        verdict = "biased"          # predictable only through an uneven share of 0s and 1s
    elif predictable:
        verdict = "pattern"         # a predictor learned structure beyond the bias
    else:
        verdict = "random"

    for m in models:
        m.pop("acc_raw", None)
    ml.update({
        "best_acc": max(m["acc"] for m in models),
        "min_h_model": min(m["h_model"] for m in models),
        "baseline_acc": round(baseline * 100, 2),
        "ci_99_half": round(noise_band, 2),
        "noise_band": round(noise_band, 2),
        "z_crit": z_crit,
        "beat_majority": beat_maj,
        "biased": biased,
        "predictable": predictable,
        "verdict": verdict,
    })
    return ml


def add_pretrained(ml, bits, source, preset, progress_cb=None, model_cb=None):
    """Append the frozen GPU-trained predictors (if PyTorch and the models are on this machine)."""
    if not ml or ml.get("error") or not pretrained.available():
        return ml
    extra = pretrained.run(bits, source, preset, progress_cb=progress_cb, model_cb=model_cb)
    if not extra:
        return ml
    for r in extra:
        share = float(np.mean(np.asarray(bits[:65536], dtype=np.uint8)[256:]))
        r["baseline"] = max(0.5, share, 1.0 - share)
        r["h_model"] = round(-math.log2(max(r["acc"] / 100.0, 0.5)), 4)
        log("ML", f"{source}: {r['name']} predicted {r['n']:,} live bits in {r['seconds']} s -> {r['acc']:.2f}%", "dim")
    ml["models"].extend(extra)
    ml["pretrained"] = [r["name"] for r in extra]
    return finalize_ml(ml)


def log_ml(ml, name):
    """One-line summary of the live ML predictors for the terminal."""
    if not ml or ml.get("error"):
        return
    accs = ", ".join(f"{m['name'].split(' (')[0]} {m['acc']:.1f}%" for m in ml["models"])
    words = {"random": "no pattern found", "biased": "bias found", "pattern": "pattern found"}
    log("ML", f"{name}: {accs} | noise band +/-{ml['noise_band']:.2f}% -> {words.get(ml.get('verdict'), ml.get('verdict'))}",
        "ok" if ml.get("verdict") == "random" else "warn")


def run_real_ea_non_iid(bits, ea_bin):
    """Execute the real compiled NIST SP 800-90B ea_non_iid binary on a temp .bin."""
    t0 = time.perf_counter()
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        tmp_path = tf.name
        bits.astype(np.uint8).tofile(tf)
    log("NIST", f"running: ea_non_iid -v <{bits.size:,} samples>.bin 1  (10 estimators, lowest one wins)", "dim")
    try:
        proc = subprocess.run(
            [ea_bin, "-v", tmp_path, "1"],
            capture_output=True, text=True, timeout=180
        )
        out_txt = proc.stdout + "\n" + proc.stderr
        m_orig = re.search(r"H_original:\s*([0-9.]+)", out_txt)
        h_original = float(m_orig.group(1)) if m_orig else None
        estimators = []
        for line in out_txt.splitlines():
            m = re.match(r"^\s*([A-Za-z0-9 ()-]+?)\s+Test\s+Estimate\s*=\s*([0-9.]+)", line)
            if m:
                estimators.append({"name": m.group(1).strip(), "value": round(float(m.group(2)), 6)})
        lowest = min(estimators, key=lambda x: x["value"])["name"] if estimators else None
        if h_original is not None:
            log("NIST", f"min-entropy H = {h_original:.6f} bits/sample (lowest: {lowest}) in "
                        f"{time.perf_counter() - t0:.1f} s", "ok" if h_original >= 0.75 else "warn")
        else:
            log("NIST", "ea_non_iid did not report a result", "bad")
        return {
            "available": True,
            "ok": proc.returncode == 0 and h_original is not None,
            "h_original": round(h_original, 6) if h_original is not None else None,
            "lowest_estimator": lowest,
            "estimators": estimators,
            "seconds": round(time.perf_counter() - t0, 2),
            "raw_tail": "\n".join(out_txt.splitlines()[-22:]),
        }
    except Exception as e:
        return {"available": True, "ok": False, "error": str(e)}
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass


def health_summary(name, bits):
    rc, ac = rct_cutoff(H[name]), apt_cutoff(H[name])
    needed = math.ceil(TARGET_BITS / H[name])
    out = {
        "source": name,
        "samples": int(bits.size),
        "needed": needed,
        "h_const": H[name],
        "rct_cutoff": rc,
        "apt_cutoff": ac,
        "rct": None,
        "apt": None,
        "ones": None,
        "credited_bits": 0,
        "ok": False,
        "fast_est": fast_sp80090b_estimators(bits),
        "preview_bits": bits[:128].tolist() if bits.size else [],
    }
    if bits.size == 0:
        return out
    rct_ok, longest = run_rct(bits, rc)
    apt_ok, worst = run_apt(bits, ac)
    enough = bits.size >= max(needed, APT_WINDOW)
    ok = bool(rct_ok and apt_ok and enough)
    out.update(
        rct=longest,
        apt=worst,
        rct_ok=rct_ok,
        apt_ok=apt_ok,
        ones=round(float(bits.mean()), 4),
        credited_bits=int(round(bits.size * H[name])) if ok else 0,
        ok=ok,
    )
    return out


def fingerprint(key_bytes):
    return hashlib.sha256(key_bytes).hexdigest()[:16]


def sp80090b_vetted_sha256_output(h_in):
    """Exact SP 800-90B Section 3.1.5.1.2 output entropy bound for SHA-256 (nw=n_out=256)."""
    if h_in <= 0:
        return 0.0
    if h_in >= 512:
        return 256.0
    return round(min(256.0, float(h_in)), 2)


# ===========================================================================
# Entropy Pool & Demo Session (Autofills as sources are run!)
# ===========================================================================
class PoolSession:
    """Holds per-source live captures and auto-mixes SHA-256 pool + HKDF keys."""

    def __init__(self):
        self.lock = threading.Lock()
        self.slots = {"visual": None, "acoustic": None, "jitter": None}
        self.slot_bits = {"visual": None, "acoustic": None, "jitter": None}
        self.seed = None
        self.keys = None
        self.msg_counter = {"aes": 0, "chacha": 0}
        self.last_encrypted = None
        self.log_pool = True

    def set_slot(self, name, bits, meta_summary):
        with self.lock:
            self.slot_bits[name] = bits.copy()
            self.slots[name] = dict(meta_summary)
            return self._recompute_pool_locked()

    def clear_all(self):
        with self.lock:
            for k in self.slots:
                self.slots[k] = None
                self.slot_bits[k] = None
            self.seed = None
            self.keys = None
            self.msg_counter = {"aes": 0, "chacha": 0}
            self.last_encrypted = None

    def _derive(self, seed, label, length):
        return HKDF(algorithm=hashes.SHA256(), length=length, salt=None, info=label).derive(seed)

    def _recompute_pool_locked(self):
        ready = all(self.slots[k] is not None for k in ("visual", "acoustic", "jitter"))
        all_pass = ready and all(self.slots[k]["ok"] for k in ("visual", "acoustic", "jitter"))
        total_credited = sum((self.slots[k]["credited_bits"] if self.slots[k] else 0)
                             for k in ("visual", "acoustic", "jitter"))
        total_samples = sum((self.slots[k]["samples"] if self.slots[k] else 0)
                            for k in ("visual", "acoustic", "jitter"))

        if not all_pass:
            self.seed = None
            self.keys = None
            if ready and self.log_pool:
                failed = [k for k in ("visual", "acoustic", "jitter") if not self.slots[k]["ok"]]
                log("POOL", f"{', '.join(failed)} failed the health tests -> pool blocked, NO KEY GENERATED", "bad")
            return self.state_dict_locked(ready, all_pass, total_credited, total_samples)

        pool = hashlib.sha256()
        pool.update(b"TRNG-pool-v2")
        for name in ("visual", "acoustic", "jitter"):
            bits = self.slot_bits[name]
            pool.update(name.encode())
            pool.update(bits.size.to_bytes(8, "big"))
            pool.update(np.packbits(bits).tobytes())
        self.seed = pool.digest()
        self.msg_counter = {"aes": 0, "chacha": 0}

        aes_key = self._derive(self.seed, b"AES-256-GCM key", 32)
        aes_nonce = self._derive(self.seed, b"AES-256-GCM nonce", 12)
        cha_key = self._derive(self.seed, b"ChaCha20-Poly1305 key", 32)
        cha_nonce = self._derive(self.seed, b"ChaCha20-Poly1305 nonce", 12)

        self.keys = {
            "seed_hex": self.seed.hex(),
            "aes_key_hex": aes_key.hex(),
            "aes_nonce_hex": aes_nonce.hex(),
            "aes_fp": fingerprint(aes_key),
            "chacha_key_hex": cha_key.hex(),
            "chacha_nonce_hex": cha_nonce.hex(),
            "chacha_fp": fingerprint(cha_key),
        }
        if self.log_pool:
            log("POOL", f"SHA-256 over {total_samples:,} samples from 3 sources ({total_credited:,} credited bits) "
                        f"-> seed {self.seed.hex()[:16]}...", "ok")
            log("HKDF", f"derived AES-256-GCM key (fingerprint {self.keys['aes_fp']}) and ChaCha20-Poly1305 key "
                        f"(fingerprint {self.keys['chacha_fp']}), each with its own 96-bit nonce")
        return self.state_dict_locked(ready, all_pass, total_credited, total_samples)

    def state_dict_locked(self, ready=None, all_pass=None, total_credited=None, total_samples=None):
        if ready is None:
            ready = all(self.slots[k] is not None for k in ("visual", "acoustic", "jitter"))
        if all_pass is None:
            all_pass = ready and all(self.slots[k]["ok"] for k in ("visual", "acoustic", "jitter"))
        if total_credited is None:
            total_credited = sum((self.slots[k]["credited_bits"] if self.slots[k] else 0)
                                 for k in ("visual", "acoustic", "jitter"))
        if total_samples is None:
            total_samples = sum((self.slots[k]["samples"] if self.slots[k] else 0)
                                for k in ("visual", "acoustic", "jitter"))
        return {
            "ready": ready,
            "ok": all_pass,
            "sources": dict(self.slots),
            "pool": {
                "total_samples": total_samples,
                "total_credited_bits": total_credited,
                "h_out_bits": sp80090b_vetted_sha256_output(total_credited) if all_pass else 0.0,
                "ratio_to_256": round(total_credited / 256.0, 1) if total_credited else 0.0,
            },
            "keys": dict(self.keys) if self.keys else None,
        }

    def get_state(self):
        with self.lock:
            return self.state_dict_locked()


# ===========================================================================
# Background Jobs (Live NIST SP 800-90B + Live Pi 5 ML with animated status)
# ===========================================================================
class JobManager:
    def __init__(self):
        self.lock = threading.Lock()
        self.jobs = {}

    def create(self, kind):
        jid = uuid.uuid4().hex[:10]
        with self.lock:
            self.jobs[jid] = {
                "id": jid,
                "kind": kind,
                "status": "running",
                "progress": 0.02,
                "stage": "Starting...",
                "started_at": time.time(),
                "result": None,
                "error": None,
                "partial": {"plan": [], "models": []},
            }
        return jid

    def set_plan(self, jid, plan):
        with self.lock:
            if jid in self.jobs:
                self.jobs[jid]["partial"]["plan"] = plan

    def add_model(self, jid, key, name, acc):
        with self.lock:
            if jid in self.jobs:
                self.jobs[jid]["partial"]["models"].append({"key": key, "name": name, "acc": acc})

    def update(self, jid, progress=None, stage=None):
        with self.lock:
            j = self.jobs.get(jid)
            if not j:
                return
            if progress is not None:
                j["progress"] = round(float(progress), 3)
            if stage is not None:
                j["stage"] = stage

    def finish(self, jid, result=None, error=None):
        with self.lock:
            j = self.jobs.get(jid)
            if not j:
                return
            j["status"] = "error" if error else "done"
            j["progress"] = 1.0
            j["result"] = result
            j["error"] = error
            j["elapsed"] = round(time.time() - j["started_at"], 2)

    def get(self, jid):
        with self.lock:
            j = self.jobs.get(jid)
            if not j:
                return None
            out = dict(j)
            out["partial"] = {"plan": list(j["partial"]["plan"]), "models": list(j["partial"]["models"])}
            out["elapsed"] = round(time.time() - j["started_at"], 2) if j["status"] == "running" else j.get("elapsed", 0.0)
            return out


# ===========================================================================
# Flask App & Routes
# ===========================================================================
app = Flask(__name__, static_folder=None)
camera, mic, jitter = Camera(), Mic(), Jitter()
pool_session = PoolSession()
jobs = JobManager()
capture_lock = threading.Lock()
EA_NON_IID_BIN = find_ea_non_iid()

SOURCE_PRESETS = {
    "visual": [
        {"id": "final", "expect": "random", "label": "Final Rig (ROI + Color + High<240 + LSB)",
         "overrides": {"color": True, "use_roi": True, "high": 240, "method": "lsb"}},
        {"id": "compare", "expect": "pattern", "label": "Weak: Sign-Compare (compare)",
         "overrides": {"color": True, "use_roi": True, "high": 240, "method": "compare"}},
        {"id": "high255", "expect": "pattern", "label": "Fault: Near-Saturation (High<255)",
         "overrides": {"color": True, "use_roi": True, "high": 255, "method": "lsb"}},
        {"id": "full", "expect": "random", "label": "Full Frame (Color + High<240 + LSB)",
         "overrides": {"color": True, "use_roi": False, "high": 240, "method": "lsb"}},
        {"id": "gray", "expect": "pattern", "label": "Legacy Grayscale (High<255 + Full)",
         "overrides": {"color": False, "use_roi": False, "high": 255, "method": "lsb"}},
        {"id": "dead", "expect": "pattern", "label": "Fault: Dead Source (All Zeros)",
         "overrides": {"dead": True}},
    ],
    "acoustic": [
        {"id": "final", "expect": "random", "label": "Final (48 kHz 16-bit LSB)",
         "overrides": {"method": "lsb"}},
        {"id": "compare", "expect": "pattern", "label": "Weak: Sign-Compare (compare)",
         "overrides": {"method": "compare"}},
        {"id": "dead", "expect": "pattern", "label": "Fault: Dead Source (All Zeros)",
         "overrides": {"dead": True}},
    ],
    "jitter": [
        {"id": "final", "expect": "random", "label": "Final (54 MHz Ticks LSB)",
         "overrides": {"method": "lsb"}},
        {"id": "compare", "expect": "pattern", "label": "Weak: Sign-Compare (compare)",
         "overrides": {"method": "compare"}},
        {"id": "dead", "expect": "pattern", "label": "Fault: Dead Source (All Zeros)",
         "overrides": {"dead": True}},
    ],
}


def capture_one(name, n_samples, overrides=None, progress_cb=None):
    ov = dict(overrides or {})
    t0 = time.perf_counter()
    tag = name.upper()
    mode = "dead source (all zeros)" if ov.get("dead") else ", ".join(f"{k}={v}" for k, v in ov.items()) or "final settings"
    log(tag, f"capturing {n_samples:,} samples ({mode})", "dim")
    if ov.get("dead"):
        bits = np.zeros(n_samples, dtype=np.uint8)
        info = {"detail": "Simulated dead source (all zeros)", "mode_tag": "dead_zeros"}
    else:
        try:
            if name == "visual":
                bits, info = camera.capture(n_samples, overrides=ov, progress_cb=progress_cb)
            elif name == "acoustic":
                bits, info = mic.capture(n_samples, overrides=ov, progress_cb=progress_cb)
            elif name == "jitter":
                bits, info = jitter.capture(n_samples, overrides=ov, progress_cb=progress_cb)
            else:
                raise ValueError(f"Unknown source: {name}")
        except Exception as e:
            bits = np.zeros(0, dtype=np.uint8)
            info = {"error": str(e)}
    summary = {**health_summary(name, bits), **info, "seconds": round(time.perf_counter() - t0, 3)}
    if name == "visual":
        summary["is_pi_camera"] = camera.current == "pi"
    if summary.get("error"):
        log(tag, f"capture failed: {summary['error']}", "bad")
    else:
        ones = summary.get("ones")
        log(tag, f"got {bits.size:,} bits in {summary['seconds']} s, {100 * ones:.1f}% ones | {info.get('detail', '')}")
        verdict = "PASS" if summary["ok"] else "FAIL"
        log("HEALTH", f"{name}: repetition count {summary['rct']}/{summary['rct_cutoff']}, "
                      f"adaptive proportion {summary['apt']}/{summary['apt_cutoff']} -> {verdict}"
                      + (f", credited {summary['credited_bits']:,} bits" if summary["ok"] else ""),
            "ok" if summary["ok"] else "bad")
    return bits, summary


@app.get("/")
def index():
    resp = send_from_directory(HERE, "index.html")
    resp.headers["Cache-Control"] = "no-store"   # always serve the latest page after edits
    return resp


@app.get("/video")
def video():
    def frames():
        last = -1
        while True:
            with camera.cond:
                camera.cond.wait_for(lambda: camera.seq != last, timeout=1)
                frame, last = camera.frame, camera.seq
            if frame is None:
                time.sleep(0.2)
                continue
            vis = frame.copy()
            if not camera.color:
                vis = cv2.cvtColor(cv2.cvtColor(vis, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            if camera.show_roi_overlay and camera.use_roi:
                rx, ry, rw, rh = camera.roi
                accent = (240, 143, 91)   # BGR of the UI accent colour (#5b8ff0)
                cv2.rectangle(vis, (rx, ry), (rx + rw - 1, ry + rh - 1), accent, 2)
                cv2.putText(vis, f"ROI {rw}x{rh}", (rx + 6, max(18, ry + 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, accent, 1, cv2.LINE_AA)
            ok, jpg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 78])
            if ok:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
            time.sleep(0.05)
    return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/devices")
def api_devices():
    cams, cam = list_cameras(camera)
    mics, default_mic = list_mics()
    if mic.device is None and default_mic is not None:
        mic.select(default_mic)
    return jsonify(
        cameras=cams,
        camera=cam,
        mics=mics,
        mic=mic.device,
        tick_mhz=jitter.tick_mhz,
        work=jitter.work,
        visual_cfg=camera.get_config(),
        cpu=read_cpu_status(),
        presets=SOURCE_PRESETS,
        h_constants=H,
        h_restart=H_RESTART,
        ea_non_iid_available=EA_NON_IID_BIN is not None,
        ea_non_iid_path=EA_NON_IID_BIN,
    )


@app.post("/api/settings")
def api_settings():
    body = request.get_json(force=True) or {}
    relock = False
    if "camera" in body:
        camera.select(body["camera"] or None)
    if "mic" in body:
        mic.select(None if body["mic"] in (None, "") else int(body["mic"]))
    if "tick_mhz" in body:
        v = float(body["tick_mhz"])
        if 0.001 <= v <= 100000:
            jitter.tick_mhz = v
    if "work" in body:
        v = int(float(body["work"]))
        if 10 <= v <= 1000000:
            jitter.work = v
    if "exposure_us" in body:
        v = int(float(body["exposure_us"]))
        if 100 <= v <= 100000:
            camera.exposure_us = v
            relock = True
    if "gain" in body:
        v = float(body["gain"])
        if 1.0 <= v <= 16.0:
            camera.gain = v
            relock = True
    if "no_wb" in body:
        camera.no_wb = bool(body["no_wb"])
        relock = True
    if "color" in body:
        camera.color = bool(body["color"])
    if "high" in body:
        v = int(body["high"])
        if 10 <= v <= 255:
            camera.high = v
    if "use_roi" in body:
        camera.use_roi = bool(body["use_roi"])
    if "roi" in body and isinstance(body["roi"], list) and len(body["roi"]) == 4:
        camera.roi = [int(x) for x in body["roi"]]
    if "visual_method" in body and body["visual_method"] in ("lsb", "compare"):
        camera.method = body["visual_method"]
    if "acoustic_method" in body and body["acoustic_method"] in ("lsb", "compare"):
        mic.method = body["acoustic_method"]
    if "jitter_method" in body and body["jitter_method"] in ("lsb", "compare"):
        jitter.method = body["jitter_method"]
    if relock:
        camera.request_relock()
    return jsonify(ok=True, visual_cfg=camera.get_config(), cpu=read_cpu_status())


@app.get("/api/live")
def api_live():
    return jsonify(
        camera={"error": camera.error, "applied": camera.applied},
        mic={"error": mic.error, "level": mic.level, "wave": mic.wave.tolist(), "rate": mic.rate},
        jitter={"ticks": jitter.recent.tolist(), "tick_mhz": jitter.tick_mhz},
        cpu=read_cpu_status(),
    )


@app.get("/api/pool_state")
def api_pool_state():
    return jsonify(pool_session.get_state())


@app.post("/api/reset_pool")
def api_reset_pool():
    pool_session.clear_all()
    return jsonify(pool_session.get_state())


@app.post("/api/capture_source")
def api_capture_source():
    """Run ONE source with optional preset/overrides and autofill its Entropy Pool slot."""
    body = request.get_json(force=True) or {}
    name = body.get("source")
    if name not in ("visual", "acoustic", "jitter"):
        return jsonify(ok=False, error="Invalid source"), 400
    preset_id = body.get("preset", "final")
    overrides = dict(body.get("overrides") or {})
    for p in SOURCE_PRESETS.get(name, []):
        if p["id"] == preset_id:
            merged = dict(p["overrides"])
            merged.update(overrides)
            overrides = merged
            break
    n_samples = int(body.get("samples", N_SAMPLES))
    n_samples = max(1024, min(n_samples, 65536))
    run_fast_ml = bool(body.get("run_ml", True))

    with capture_lock:
        bits, summary = capture_one(name, n_samples, overrides=overrides)
        summary["preset"] = preset_id
        if run_fast_ml and bits.size >= 512:
            summary["live_ml"] = run_live_ml_pi5(bits)
            log_ml(summary["live_ml"], name)
        state = pool_session.set_slot(name, bits[:N_SAMPLES] if bits.size >= N_SAMPLES else bits, summary)
    return jsonify(ok=True, source_result=summary, state=state)


@app.post("/api/generate")
def api_generate():
    """Run all three sources (using each source's chosen preset) and mix the SHA-256 pool."""
    body = request.get_json(force=True) or {}
    presets = body.get("presets") or {}
    kill = body.get("kill") or None
    run_fast_ml = bool(body.get("run_ml", False))

    t0 = time.perf_counter()
    with capture_lock:
        state = None
        for name in ("visual", "acoustic", "jitter"):
            pid = "dead" if kill == name else presets.get(name, "final")
            ov = {}
            for p in SOURCE_PRESETS[name]:
                if p["id"] == pid:
                    ov = dict(p["overrides"])
                    break
            bits, summary = capture_one(name, N_SAMPLES, overrides=ov)
            summary["preset"] = pid
            if run_fast_ml and bits.size >= 512:
                summary["live_ml"] = run_live_ml_pi5(bits)
                log_ml(summary["live_ml"], name)
            pool_session.log_pool = (name == "jitter")   # log the pool once, after all three sources
            state = pool_session.set_slot(name, bits, summary)
            pool_session.log_pool = True
    state["seconds"] = round(time.perf_counter() - t0, 3)
    return jsonify(state)


@app.post("/api/analyze_async")
def api_analyze_async():
    """Background job: capture a source with chosen target and run live NIST SP 800-90B + live Pi 5 ML."""
    body = request.get_json(force=True) or {}
    name = body.get("source", "visual")
    if name not in ("visual", "acoustic", "jitter"):
        return jsonify(ok=False, error="Invalid source"), 400
    preset_id = body.get("preset", "final")
    mode = body.get("mode", "quick")       # "fast" (65,536) | "quick" (200,000) | "full_nist" (1,000,000)
    mode_sizes = {"fast": 65_536, "quick": 200_000, "full_nist": 1_000_000}
    n_samples = mode_sizes.get(mode, 200_000)
    run_nist_bin = bool(body.get("run_nist_bin", True)) and (EA_NON_IID_BIN is not None)

    ov = {}
    for p in SOURCE_PRESETS[name]:
        if p["id"] == preset_id:
            ov = dict(p["overrides"])
            break

    jid = jobs.create(f"analyze:{name}:{preset_id}")

    def worker():
        try:
            log("LAB", f"analysis of {name} ({preset_id}), {n_samples:,} bits", "dim")
            with capture_lock:
                jobs.update(jid, 0.05, f"Capturing {n_samples:,} bits from {name} ({preset_id})...")
                bits, summary = capture_one(
                    name, n_samples, overrides=ov,
                    progress_cb=lambda frac, msg: jobs.update(jid, 0.05 + 0.40 * frac, msg)
                )
            if bits.size < 512:
                jobs.finish(jid, error=summary.get("error") or "Too few bits captured")
                return

            # Autofill the 4,096-sample pool slot too so live experiments feed the pool
            pool_state = pool_session.set_slot(name, bits[:N_SAMPLES], {**summary, "preset": preset_id})

            # Live Pi 5 ML suite
            jobs.update(jid, 0.50, "Running live 4-predictor ML suite on Pi 5 CPU...")
            plan = [{"key": k, "name": n} for k, n in LIVE_PREDICTORS]
            if pretrained.available():
                plan += [{"key": "gpu:" + n, "name": f"{n} (GPU-trained)"} for n, _ in pretrained.keys_for(name, preset_id)]
            jobs.set_plan(jid, plan)
            on_model = lambda key, mname, acc: jobs.add_model(jid, key, mname, acc)
            ml_res = run_live_ml_pi5(
                bits,
                progress_cb=lambda frac, msg: jobs.update(jid, 0.50 + 0.15 * frac, msg),
                model_cb=on_model,
            )
            ml_res = add_pretrained(
                ml_res, bits, name, preset_id,
                progress_cb=lambda frac, msg: jobs.update(jid, 0.65 + 0.12 * frac, msg),
                model_cb=on_model,
            )
            log_ml(ml_res, name)

            # Live NIST SP 800-90B
            nist_res = {"available": EA_NON_IID_BIN is not None, "ran": False}
            if run_nist_bin and bits.size >= 1000:
                jobs.update(jid, 0.78, f"Running real NIST SP 800-90B ea_non_iid on {bits.size:,} bits...")
                nist_res = run_real_ea_non_iid(bits, EA_NON_IID_BIN)
                nist_res["ran"] = True
            else:
                jobs.update(jid, 0.85, "Computing fast Python SP 800-90B estimators (MCV, Markov, Lag, RCT, APT)...")
                fe = summary.get("fast_est") or {}
                if fe:
                    log("NIST", f"C++ tool not used; Python estimators give H ~ {fe.get('h_fast_min', 0):.4f}", "dim")

            jobs.finish(jid, result={
                "source": name,
                "preset": preset_id,
                "mode": mode,
                "samples": int(bits.size),
                "is_pi_camera": camera.current == "pi",
                "summary": summary,
                "ml": ml_res,
                "nist": nist_res,
                "pool_state": pool_state,
            })
        except Exception as e:
            jobs.finish(jid, error=str(e))

    threading.Thread(target=worker, daemon=True).start()
    return jsonify(ok=True, job_id=jid)


@app.get("/api/job/<jid>")
def api_job(jid):
    j = jobs.get(jid)
    if not j:
        return jsonify(ok=False, error="Job not found"), 404
    return jsonify(ok=True, job=j)


# ===========================================================================
# Encrypt & Interactive Decrypt / Tamper Lab (Full Editable Key & Nonce)
# ===========================================================================
@app.post("/api/encrypt")
def api_encrypt():
    body = request.get_json(force=True) or {}
    which = "chacha" if body.get("cipher") == "chacha" else "aes"
    plaintext = body.get("text", "")
    header_str = body.get("header", DEFAULT_HEADER)

    # Allow encrypting with either the active pool key or an explicit hex key/nonce
    key_hex = (body.get("key_hex") or "").strip()
    nonce_hex = (body.get("nonce_hex") or "").strip()
    if not key_hex or not nonce_hex:
        state = pool_session.get_state()
        if not state["keys"]:
            return jsonify(ok=False, error="Run all 3 healthy sources to fill the entropy pool first."), 400
        key_hex = state["keys"]["chacha_key_hex"] if which == "chacha" else state["keys"]["aes_key_hex"]
        # Use fresh HKDF-derived nonce for subsequent messages, or the displayed nonce for msg 0
        with pool_session.lock:
            n_idx = pool_session.msg_counter[which]
            pool_session.msg_counter[which] += 1
            if n_idx == 0:
                nonce_hex = state["keys"]["chacha_nonce_hex"] if which == "chacha" else state["keys"]["aes_nonce_hex"]
            else:
                lbl = (b"ChaCha20-Poly1305 nonce #%d" if which == "chacha" else b"AES-256-GCM nonce #%d") % n_idx
                nonce_hex = pool_session._derive(pool_session.seed, lbl, 12).hex()

    try:
        key_bytes = bytes.fromhex(key_hex)
        nonce_bytes = bytes.fromhex(nonce_hex)
        if len(key_bytes) != 32:
            return jsonify(ok=False, error=f"Key must be 32 bytes (64 hex chars), got {len(key_bytes)} bytes."), 400
        if len(nonce_bytes) != 12:
            return jsonify(ok=False, error=f"Nonce must be 12 bytes (24 hex chars), got {len(nonce_bytes)} bytes."), 400
        cipher = ChaCha20Poly1305(key_bytes) if which == "chacha" else AESGCM(key_bytes)
        ct = cipher.encrypt(nonce_bytes, plaintext.encode("utf-8"), header_str.encode("utf-8"))
    except Exception as e:
        return jsonify(ok=False, error=str(e)), 400

    # Split ciphertext body and 16-byte AEAD authentication tag for visual display
    ct_body = ct[:-16].hex()
    tag_hex = ct[-16:].hex()
    record = {
        "ok": True,
        "cipher": which,
        "key_hex": key_hex,
        "nonce_hex": nonce_hex,
        "header": header_str,
        "ct_hex": ct.hex(),
        "ct_body_hex": ct_body,
        "tag_hex": tag_hex,
        "plaintext_len": len(plaintext.encode("utf-8")),
    }
    pool_session.last_encrypted = record
    log("AEAD", f"encrypted {record['plaintext_len']} bytes with {'ChaCha20-Poly1305' if which == 'chacha' else 'AES-256-GCM'}"
                f" | nonce {nonce_hex[:8]}... | tag {tag_hex[:12]}...")
    return jsonify(record)


@app.post("/api/decrypt")
def api_decrypt():
    """Decrypt using user-editable key, nonce, ciphertext, and AAD header (demo tamper lab)."""
    body = request.get_json(force=True) or {}
    which = "chacha" if body.get("cipher") == "chacha" else "aes"
    key_hex = (body.get("key_hex") or "").strip().replace(" ", "")
    nonce_hex = (body.get("nonce_hex") or "").strip().replace(" ", "")
    ct_hex = (body.get("ct_hex") or "").strip().replace(" ", "")
    header_str = body.get("header", DEFAULT_HEADER)

    try:
        key_bytes = bytes.fromhex(key_hex)
    except ValueError:
        return jsonify(ok=False, rejected=True, reason="Key is not valid hexadecimal.")
    try:
        nonce_bytes = bytes.fromhex(nonce_hex)
    except ValueError:
        return jsonify(ok=False, rejected=True, reason="Nonce is not valid hexadecimal.")
    try:
        ct_bytes = bytes.fromhex(ct_hex)
    except ValueError:
        return jsonify(ok=False, rejected=True, reason="Ciphertext is not valid hexadecimal.")

    if len(key_bytes) != 32:
        return jsonify(ok=False, rejected=True,
                       reason=f"Invalid key length: expected 32 bytes (64 hex chars), got {len(key_bytes)} bytes.")
    if len(nonce_bytes) != 12:
        return jsonify(ok=False, rejected=True,
                       reason=f"Invalid nonce length: expected 12 bytes (24 hex chars), got {len(nonce_bytes)} bytes.")
    if len(ct_bytes) < 16:
        return jsonify(ok=False, rejected=True,
                       reason="Ciphertext too short (must include 16-byte AEAD authentication tag).")

    cipher = ChaCha20Poly1305(key_bytes) if which == "chacha" else AESGCM(key_bytes)
    try:
        pt = cipher.decrypt(nonce_bytes, ct_bytes, header_str.encode("utf-8"))
        log("AEAD", "decrypt: authentication tag verified, plaintext released", "ok")
        return jsonify(ok=True, text=pt.decode("utf-8", errors="replace"), cipher=which)
    except InvalidTag:
        log("AEAD", "decrypt REJECTED: InvalidTag (key, nonce, ciphertext or associated data was changed)", "bad")
        return jsonify(ok=False, rejected=True,
                       reason="InvalidTag: the key, nonce, ciphertext or associated data no longer matches what was encrypted.")
    except Exception as e:
        return jsonify(ok=False, rejected=True, reason=str(e))


# ===========================================================================
# Archived Final Pi 5 + RTX 5070 Ti ML & NIST Benchmark Viewer (from data/ml/)
# ===========================================================================
BENCH_FIGURES = [
    ("pi_ch5_complete", "fig_ch5_pi_nist_persource.png", "Per-Source Raw Min-Entropy & Restart Validation"),
    ("pi_ch5_complete", "fig_ch5_pi_nist_vs_ml_scatter.png", "NIST SP 800-90B vs. 4-Tier ML Predictors"),
    ("pi_ch5_complete", "fig_ch5_pi_lsb_vs_compare.png", "LSB vs. Sign-Comparison Extraction"),
    ("pi_ch5_complete", "fig_ch5_pi_lamp_contribution.png", "Lava Lamp ON vs. OFF & Rejected Settings"),
    ("pi_ch5_complete", "fig_ch5_pi_stress_tests.png", "Environmental, Governor & CPU-Load Stress Tests"),
    ("pi_ch5_complete", "fig_ch5_pi_ml_lsb_within_and_cross.png", "Within-Capture & Cross-Capture ML Accuracy"),
    ("pi_ch5_complete", "fig_ch5_pi_pool_and_ciphers.png", "Entropy Pool Margin & Pi 5 Cipher Throughput"),
    ("ch5_final_v2", "fig_ch5_controls_accuracy_v2.png", "4-Tier ML Control Calibration (Synthetic)"),
    ("ch5_final_v2", "fig_ch5_rng_and_hashing_v2.png", "Post-Hash SHA-256 Masking & RNG Families"),
]


@app.get("/api/benchmarks")
def api_benchmarks():
    pi_rows = []
    pi_csv = DATA_ML_DIR / "pi_ch5_complete" / "pi_ml_metrics.csv"
    if pi_csv.exists():
        grouped = {}
        with open(pi_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ds = row.get("dataset", "")
                sc = row.get("scenario", "")
                cat = row.get("category", "")
                key = (ds, sc, cat)
                entry = grouped.setdefault(key, {
                    "stream": ds,
                    "split": "within" if "within" in sc else ("cross" if "cross" in sc else sc),
                    "category": cat,
                    "models": {},
                    "nist_h": row.get("nist_h_orig", ""),
                })
                m = row.get("model", "")
                acc_str = row.get("median_accuracy") or row.get("accuracy") or ""
                try:
                    entry["models"].setdefault(m, []).append(float(acc_str) * 100.0)
                except Exception:
                    pass
        for entry in grouped.values():
            med = {m: round(float(np.median(vals)), 2) for m, vals in entry["models"].items() if vals}
            pi_rows.append({
                "stream": entry["stream"],
                "split": entry["split"],
                "category": entry["category"],
                "nist_h": entry["nist_h"],
                "models": med,
            })

    figs = []
    for sub, fname, title in BENCH_FIGURES:
        if (DATA_ML_DIR / sub / fname).is_file():
            figs.append({"url": f"/api/bench_fig/{sub}/{fname}", "title": title, "file": fname})

    return jsonify(ok=True, pi_rows=pi_rows, figures=figs, has_data=bool(pi_rows or figs))


@app.get("/api/bench_fig/<subpath>/<filename>")
def api_bench_fig(subpath, filename):
    if subpath not in ("pi_ch5_complete", "ch5_final_v2"):
        return ("Not found", 404)
    folder = DATA_ML_DIR / subpath
    if not (folder / filename).is_file():
        return ("Not found", 404)
    return send_from_directory(folder, filename)


def free_port():
    import socket
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TRNG Demo Day GUI")
    parser.add_argument("--browser", action="store_true",
                        help="open in the default web browser instead of a desktop window")
    parser.add_argument("--no-browser", action="store_true",
                        help="start the local web server only (no browser/window)")
    parser.add_argument("--host", default="127.0.0.1",
                        help="bind host (use 0.0.0.0 on Raspberry Pi to view from a laptop)")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--ea-bin", default=None,
                        help="explicit path to compiled NIST SP 800-90B ea_non_iid binary")
    args = parser.parse_args()

    if args.ea_bin:
        EA_NON_IID_BIN = find_ea_non_iid(args.ea_bin)

    port = args.port or (5000 if (args.browser or args.no_browser or args.host != "127.0.0.1") else free_port())
    url = f"http://127.0.0.1:{port}"

    # Hide per-request web logs so the terminal only shows what the pipeline is doing.
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    try:
        import flask.cli
        flask.cli.show_server_banner = lambda *a, **k: None
    except Exception:
        pass
    cpu = read_cpu_status()
    log("SYSTEM", "Harnessing Physical Chaos: multi-entropy TRNG demo")
    log("SYSTEM", f"min-entropy per sample from the final session: visual {H['visual']}, acoustic {H['acoustic']}, "
                  f"jitter {H['jitter']}")
    if cpu["governor"]:
        log("SYSTEM", f"CPU governor: {cpu['governor']}" + (f", {cpu['freq_mhz']:.0f} MHz" if cpu["freq_mhz"] else "")
                      + (f", {cpu['temp_c']} C" if cpu["temp_c"] else ""),
            "ok" if cpu["governor"] == "performance" else "warn")
    log("SYSTEM", f"NIST tool: {EA_NON_IID_BIN or 'not found, using Python estimators'}")
    pt = pretrained.status()
    log("SYSTEM", f"GPU-trained predictors: {pt['models']} loaded" if pt["available"]
        else f"GPU-trained predictors: off ({pt['error']})")
    log("SYSTEM", f"demo running at {url}  (this window shows what the scripts are doing)")
    serve = lambda: app.run(host=args.host, port=port, threaded=True)

    window_mode = not (args.browser or args.no_browser or args.host != "127.0.0.1")
    if window_mode:
        try:
            import webview
        except ImportError:
            window_mode, args.browser = False, True

    if window_mode:
        threading.Thread(target=serve, daemon=True).start()
        webview.create_window("Multi-Entropy TRNG — Demo Day", url, width=1360, height=940, min_size=(900, 650))
        webview.start()
    else:
        if args.browser:
            threading.Timer(1.0, lambda: webbrowser.open(url)).start()
        serve()
