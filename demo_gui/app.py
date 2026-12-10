"""
TRNG demo GUI: a small local web page that runs the whole pipeline live.

  camera + microphone + CPU timing jitter  ->  health tests (RCT, APT)
  ->  SHA-256 entropy pool  ->  HKDF-SHA256  ->  AES-256-GCM / ChaCha20-Poly1305

The bit extraction, health tests, pool and key derivation follow the four
scripts in code/ (visual_capture.py, acoustic_capture.py, jitter_capture.py,
keygen.py). This file is a DEMONSTRATION front end. It is not used for any
measurement in the report.

Run:   python demo_gui/app.py          (opens in its own window)
       python demo_gui/app.py --browser   (opens in the web browser instead)
Needs: flask numpy opencv-python sounddevice cryptography pywebview
"""
import argparse
import hashlib
import math
import platform
import threading
import time
import webbrowser
from pathlib import Path

import cv2
import numpy as np
import sounddevice as sd
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from flask import Flask, Response, jsonify, request, send_from_directory

HERE = Path(__file__).parent
WINDOWS = platform.system() == "Windows"

# ---- values taken from code/keygen.py -------------------------------------
H = {"visual": 0.845012, "acoustic": 0.845894, "jitter": 0.814649}  # development values
ALPHA = 2 ** -20
APT_WINDOW = 1024
TARGET_BITS = 512
N_SAMPLES = 4096                 # samples taken from each source for one key
HEADER = b"capstone-demo"        # authenticated, not encrypted

# ---- values taken from the capture scripts --------------------------------
LOW, HIGH, STEP, MAX_FRAMES = 0, 255, 2, 600      # visual_capture.py
RATE, CLIP_LO, CLIP_HI = 48000, -32768, 32767     # acoustic_capture.py
WORK = 1000                                       # jitter_capture.py (Raspberry Pi 5)


# ===========================================================================
# Visual source
# ===========================================================================
class PiCamera:
    """Raspberry Pi camera through picamera2, set up as in visual_capture.py."""

    def __init__(self):
        from picamera2 import Picamera2
        from libcamera import controls
        self.cam = Picamera2()
        self.cam.configure(self.cam.create_video_configuration(
            main={"size": (640, 480), "format": "RGB888"}))
        self.cam.start()
        self.cam.set_controls({
            "NoiseReductionMode": controls.draft.NoiseReductionModeEnum.Off,
            "ExposureValue": -1.0})
        time.sleep(1.5)                         # let exposure settle, then lock it
        meta = self.cam.capture_metadata()
        lock = {"AeEnable": False, "AwbEnable": False,
                "ExposureTime": meta["ExposureTime"],
                "AnalogueGain": meta["AnalogueGain"],
                "ColourGains": meta["ColourGains"]}
        if "LensPosition" in meta:
            lock["AfMode"] = controls.AfModeEnum.Manual
            lock["LensPosition"] = meta["LensPosition"]
        self.cam.set_controls(lock)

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


def open_camera(cam_id):
    if cam_id == "pi":
        return PiCamera()
    cap = cv2.VideoCapture(int(cam_id), cv2.CAP_DSHOW) if WINDOWS else cv2.VideoCapture(int(cam_id))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("camera could not be opened")
    return cap


class Camera:
    """Keeps the selected camera open and always holds the newest frame."""

    def __init__(self):
        self.cond = threading.Condition()
        self.frame = None            # newest colour frame (for the preview)
        self.gray = None             # newest frame as visual_capture.py uses it
        self.seq = 0
        self.want = None
        self.generation = 0
        self.current = None
        self.error = "No camera selected"
        threading.Thread(target=self._run, daemon=True).start()

    def select(self, cam_id):
        with self.cond:
            self.want = cam_id
            self.generation += 1

    def _run(self):
        cap, seen = None, -1
        while True:
            if seen != self.generation:
                seen = self.generation
                if cap is not None:
                    cap.release()
                    cap = None
                with self.cond:
                    self.frame = self.gray = None
                self.current = None
                if self.want is None:
                    self.error = "No camera selected"
                else:
                    try:
                        cap = open_camera(self.want)
                        self.current, self.error = self.want, None
                    except Exception as e:
                        self.error = f"Camera not available ({e})"
            if cap is None:
                time.sleep(0.2)
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                self.error = "Camera gives no frames"
                time.sleep(0.2)
                continue
            self.error = None
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[::STEP, ::STEP].astype(np.int16)
            with self.cond:
                self.frame, self.gray = frame, gray
                self.seq += 1
                self.cond.notify_all()

    def _next(self, seq):
        with self.cond:
            if not self.cond.wait_for(lambda: self.gray is not None and self.seq != seq, timeout=3):
                raise RuntimeError(self.error or "camera gives no frames")
            return self.gray, self.seq

    def capture(self, n):
        """LSB of the difference between consecutive frames, live pixels only."""
        prev, seq = self._next(-1)
        chunks, got, frames, usable, total = [], 0, 0, 0, 0
        while got < n and frames < MAX_FRAMES:
            cur, seq = self._next(seq)
            diff = cur - prev
            alive = (prev > LOW) & (prev < HIGH) & (cur > LOW) & (cur < HIGH)
            bits = (diff[alive] & 1).astype(np.uint8)
            chunks.append(bits)
            got += bits.size
            usable += int(alive.sum())
            total += alive.size
            frames += 1
            prev = cur
        if got < n:
            raise RuntimeError("too few usable pixels (scene fully black or white)")
        return np.concatenate(chunks)[:n], {"detail": f"{frames} frame pair(s), {usable / total:.0%} of pixels usable"}


def list_cameras(camera):
    """Probe camera numbers 0-3. The live camera is paused while probing."""
    keep = camera.want
    camera.select(None)
    time.sleep(0.5)
    found = []
    for i in range(4):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW) if WINDOWS else cv2.VideoCapture(i)
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if ok:
            found.append({"id": str(i), "name": f"Camera {i}"})
    if pi_camera_available():
        found.insert(0, {"id": "pi", "name": "Raspberry Pi camera"})
    ids = [c["id"] for c in found]
    if keep not in ids:
        keep = ids[0] if ids else None
    camera.select(keep)
    return found, keep


# ===========================================================================
# Acoustic source
# ===========================================================================
class Mic:
    """Keeps one input stream open: 16-bit mono, 48 kHz when the device allows it."""

    def __init__(self):
        self.stream = None
        self.device = None
        self.rate = RATE
        self.error = "No microphone selected"
        self.level = 0.0
        self.wave = np.zeros(128, dtype=np.int16)
        self.collect = None
        self.overflows = 0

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
        for rate in (RATE, int(sd.query_devices(device)["default_samplerate"])):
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

    def capture(self, n):
        """LSB of each sample; clipped samples are skipped."""
        if self.stream is None:
            raise RuntimeError(self.error or "no microphone")
        buf = []
        self.collect = buf
        try:
            deadline = time.time() + 10          # acoustic_capture.py gives up after 10 s
            while True:
                time.sleep(0.02)
                if buf:
                    x = np.concatenate(buf)
                    ok = (x > CLIP_LO) & (x < CLIP_HI)
                    if int(ok.sum()) >= n:
                        break
                if time.time() > deadline:
                    raise RuntimeError("no usable samples in 10 s (microphone silent or clipped)")
        finally:
            self.collect = None
        bits = (x[ok] & 1).astype(np.uint8)[:n]
        return bits, {"detail": f"{self.rate:,} Hz, {len(np.unique(x))} distinct values"}


def list_mics():
    try:
        api = sd.default.hostapi
        if api is None or api < 0:
            api = 0
        devices = sd.query_devices()
        found = [{"id": i, "name": d["name"]} for i, d in enumerate(devices)
                 if d["max_input_channels"] > 0 and d["hostapi"] == api]
        default = sd.default.device[0]
        ids = [m["id"] for m in found]
        return found, (default if default in ids else (ids[0] if ids else None))
    except Exception:
        return [], None


# ===========================================================================
# Computational source (CPU timing jitter)
# ===========================================================================
def default_tick_mhz():
    """54 MHz on the Raspberry Pi 5 (as in jitter_capture.py); elsewhere the
    resolution the operating system reports for the clock (10 MHz on Windows)."""
    if platform.machine().lower() in ("aarch64", "arm64") and not WINDOWS:
        return 54.0
    return round(1e-6 / time.get_clock_info("perf_counter").resolution, 3)


def default_work():
    """1,000 loop steps on the Pi, as in jitter_capture.py. A clock with coarse
    ticks (100 ns on Windows) needs a longer loop, so that the timing varies by
    several ticks and not by less than one."""
    return WORK if default_tick_mhz() >= 54.0 else 20000


def measure(n, work):
    """Time the same task n times; return durations in nanoseconds."""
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
        self.busy = threading.Lock()
        self.recent = np.zeros(96, dtype=np.int64)
        threading.Thread(target=self._live, daemon=True).start()

    def ticks(self, d_ns):
        return np.rint(d_ns / (1000.0 / self.tick_mhz)).astype(np.int64)

    def _live(self):
        while True:
            with self.busy:
                self.recent = self.ticks(measure(96, min(self.work, 5000)))
            time.sleep(0.25)

    def capture(self, n):
        """LSB of each timing, counted in timer ticks."""
        with self.busy:
            t = self.ticks(measure(n, self.work))
        return (t & 1).astype(np.uint8), {
            "detail": f"{self.work:,} loop steps, median {int(np.median(t)):,} ticks at {self.tick_mhz:g} MHz"}


# ===========================================================================
# Health tests, pool and keys (code/keygen.py)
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
    edges = np.concatenate(([0], np.flatnonzero(np.diff(bits)) + 1, [bits.size]))
    longest = int(np.diff(edges).max())
    return longest < cutoff, longest


def run_apt(bits, cutoff, n=APT_WINDOW):
    worst = 0
    for s in range(0, bits.size, n):
        w = bits[s:s + n]
        worst = max(worst, int((w == w[0]).sum()))
    return worst < cutoff, worst


def health(name, bits):
    rc, ac = rct_cutoff(H[name]), apt_cutoff(H[name])
    needed = math.ceil(TARGET_BITS / H[name])
    out = {"samples": int(bits.size), "needed": needed, "rct_cutoff": rc, "apt_cutoff": ac,
           "rct": None, "apt": None, "ones": None, "ok": False}
    if bits.size == 0:
        return out
    rct_ok, longest = run_rct(bits, rc)
    apt_ok, worst = run_apt(bits, ac)
    enough = bits.size >= max(needed, APT_WINDOW)
    out.update(rct=longest, apt=worst, ones=float(bits.mean()),
               ok=bool(rct_ok and apt_ok and enough))
    return out


def fingerprint(key):
    return hashlib.sha256(key).hexdigest()[:16]     # never the key itself


class Session:
    """Holds the current seed in memory only. Keys never leave this process."""

    def __init__(self):
        self.seed = None
        self.count = {"aes": 0, "chacha": 0}

    def derive(self, label, length):
        return HKDF(algorithm=hashes.SHA256(), length=length, salt=None, info=label).derive(self.seed)

    def cipher(self, which):
        if which == "aes":
            return AESGCM(self.derive(b"AES-256-GCM key", 32)), b"AES-256-GCM nonce"
        return ChaCha20Poly1305(self.derive(b"ChaCha20-Poly1305 key", 32)), b"ChaCha20-Poly1305 nonce"

    def nonce(self, label, n):
        # Message 0 uses the label from keygen.py. A nonce must never repeat under
        # one key, so every further message gets its own label.
        return self.derive(label if n == 0 else label + b" #%d" % n, 12)


# ===========================================================================
# Web server
# ===========================================================================
app = Flask(__name__, static_folder=None)
camera, mic, jitter, session = Camera(), Mic(), Jitter(), Session()
run_lock = threading.Lock()
SOURCES = (("visual", camera.capture), ("acoustic", mic.capture), ("jitter", jitter.capture))


@app.get("/")
def index():
    return send_from_directory(HERE, "index.html")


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
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
            time.sleep(0.05)
    return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/devices")
def devices():
    cams, cam = list_cameras(camera)
    mics, default_mic = list_mics()
    if mic.device is None and default_mic is not None:
        mic.select(default_mic)
    return jsonify(cameras=cams, camera=cam, mics=mics, mic=mic.device,
                   tick_mhz=jitter.tick_mhz, work=jitter.work)


@app.post("/api/settings")
def settings():
    body = request.get_json(force=True)
    if "camera" in body:
        camera.select(body["camera"] or None)
    if "mic" in body:
        mic.select(None if body["mic"] in (None, "") else int(body["mic"]))
    if "tick_mhz" in body:
        value = float(body["tick_mhz"])
        if 0.001 <= value <= 100000:
            jitter.tick_mhz = value
    if "work" in body:
        value = int(float(body["work"]))
        if 10 <= value <= 1000000:
            jitter.work = value
    return jsonify(ok=True)


@app.get("/api/live")
def live():
    return jsonify(
        camera={"error": camera.error},
        mic={"error": mic.error, "level": mic.level, "wave": mic.wave.tolist()},
        jitter={"ticks": jitter.recent.tolist(), "tick_mhz": jitter.tick_mhz})


@app.post("/api/generate")
def generate():
    kill = (request.get_json(force=True) or {}).get("kill") or None
    with run_lock:
        t0 = time.perf_counter()
        results, inputs = {}, {}
        for name, capture in SOURCES:
            start = time.perf_counter()
            info = {}
            try:
                bits, info = capture(N_SAMPLES)
            except Exception as e:
                bits, info = np.zeros(0, dtype=np.uint8), {"error": str(e)}
            if kill == name:                      # dead-source demo: all zeros
                bits, info = np.zeros(N_SAMPLES, dtype=np.uint8), {"detail": "replaced with zeros"}
            results[name] = {**health(name, bits), **info,
                             "seconds": round(time.perf_counter() - start, 3)}
            inputs[name] = bits
        if not all(r["ok"] for r in results.values()):
            session.seed = None
            return jsonify(ok=False, sources=results)

        pool = hashlib.sha256()
        pool.update(b"TRNG-pool-v2")
        for name, bits in inputs.items():
            pool.update(name.encode())
            pool.update(bits.size.to_bytes(8, "big"))
            pool.update(np.packbits(bits).tobytes())
        session.seed = pool.digest()
        session.count = {"aes": 0, "chacha": 0}
        return jsonify(ok=True, sources=results,
                       seconds=round(time.perf_counter() - t0, 3),
                       aes=fingerprint(session.derive(b"AES-256-GCM key", 32)),
                       chacha=fingerprint(session.derive(b"ChaCha20-Poly1305 key", 32)))


@app.post("/api/encrypt")
def encrypt():
    body = request.get_json(force=True)
    which = "chacha" if body.get("cipher") == "chacha" else "aes"
    if session.seed is None:
        return jsonify(ok=False, error="Generate a key first."), 400
    cipher, label = session.cipher(which)
    n = session.count[which]
    session.count[which] += 1
    ct = cipher.encrypt(session.nonce(label, n), body.get("text", "").encode("utf-8"), HEADER)
    return jsonify(ok=True, ct=ct.hex(), n=n, cipher=which)


@app.post("/api/decrypt")
def decrypt():
    body = request.get_json(force=True)
    which = "chacha" if body.get("cipher") == "chacha" else "aes"
    if session.seed is None:
        return jsonify(ok=False, error="Generate a key first."), 400
    cipher, label = session.cipher(which)
    try:
        text = cipher.decrypt(session.nonce(label, int(body["n"])), bytes.fromhex(body["ct"]), HEADER)
        return jsonify(ok=True, text=text.decode("utf-8", errors="replace"))
    except (InvalidTag, ValueError):
        return jsonify(ok=False, rejected=True)


def free_port():
    import socket
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--browser", action="store_true",
                        help="show the demo in the web browser instead of its own window")
    parser.add_argument("--no-browser", action="store_true",
                        help="only start the local server (for testing)")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    port = args.port or (5000 if (args.browser or args.no_browser) else free_port())
    url = f"http://127.0.0.1:{port}"
    serve = lambda: app.run(host="127.0.0.1", port=port, threaded=True)

    window_mode = not (args.browser or args.no_browser)
    if window_mode:
        try:
            import webview                      # pip install pywebview
        except ImportError:
            print("pywebview is not installed, so the demo opens in the browser instead.")
            window_mode, args.browser = False, True

    if window_mode:
        # The page is drawn inside the application's own window. The local
        # server only talks to that window and stops when it is closed.
        threading.Thread(target=serve, daemon=True).start()
        webview.create_window("TRNG Demo", url, width=1140, height=920, min_size=(760, 600))
        webview.start()
    else:
        print(f"TRNG demo running at {url}  (Ctrl+C to stop)")
        if args.browser:
            threading.Timer(1.0, lambda: webbrowser.open(url)).start()
        serve()
