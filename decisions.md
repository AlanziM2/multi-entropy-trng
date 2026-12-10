# Decision log

Technical and editorial decisions about the code, the evaluation and the report, so each choice can be traced
back to when it was made and why. Covers Capstone 1 and Capstone 2, oldest first.

---

## 1. Capstone 1: design choices (February to June 2026)

**Three low-cost physical sources**
Visual (lava lamp on a Pi Camera Module 3 NoIR), acoustic (USB microphone) and computational (CPU timing jitter).
*Why:* chosen for low cost and easy access, not maximum entropy; if one source is biased or interfered with, the
others keep the system running.

**Measure each source on its own with NIST SP 800-90B**
*Why:* the reviewed multi-source designs test only the final output, so nobody can tell whether every source is
doing its job. This became the project's main contribution.

**Open source on a Raspberry Pi 5**
*Why:* commercial TRNGs are expensive, proprietary black boxes; the Pi keeps the system affordable and reproducible.

**Sequential single-process pipeline, not parallel threads**
Collect the three sources one after another (Design Alternative 1) rather than in parallel threads (Alternative 2).
*Why:* accurate, reproducible per-source measurement matters more than speed; threads add synchronisation problems
and could leave sources with unequal amounts of data. The longer start-up time was accepted as a known weakness.

**Two ciphers: AES-GCM and ChaCha20-Poly1305**
*Why:* both are standard authenticated ciphers, and they perform differently depending on the hardware (AES-GCM
with hardware acceleration, ChaCha20 in software), so both are included.

**Planned extraction: grayscale frames and comparison bits**
Frames converted to grayscale and differenced; audio and jitter bits set by comparing each value with the previous
one (1 if higher, 0 if lower). *Changed in Capstone 2* (see section 2).

**Ciphers not re-tested**
The encryption step only confirms that the keys encrypt and decrypt correctly.
*Why:* AES-GCM and ChaCha20-Poly1305 are established schemes; the project tests the key material, not the ciphers.

**Privacy of captured data**
Camera and microphone data is used for entropy only, never for monitoring.
*Why:* both can capture people and private conversations.

---

## 2. Capstone 2: changes from the Capstone 1 plan (October to November 2026)

**Last-bit (LSB) extraction instead of comparison bits**
*Why:* sound is smooth at 48 kHz, so a rising wave keeps rising and comparison bits follow it; the comparison
method did not give a healthy seed. It stays in all three scripts as an option, for comparison in Chapter 5.

**Colour channels instead of grayscale, camera locked**
The visual source uses the three colour channels as separate samples, with exposure, gain and colour balance locked
for the final runs. Only every second row and column is used, to reduce correlation between neighbouring pixels.

**Health tests before pooling**
A Repetition Count Test and an Adaptive Proportion Test run on every source, and a failed source stops key
generation. *Why:* SP 800-90B requires them.

**Hashed pool no longer re-tested**
The Capstone 1 plan re-tested the hashed pool with SP 800-90B; this was dropped.
*Why:* SHA-256 output looks random whatever goes into it, so the test cannot show how much entropy the sources gave.

**HKDF-SHA256 derives the keys**
Keys and nonces are derived from the pool with HKDF-SHA256; AES-256-GCM and ChaCha20-Poly1305 only use them.
*Why:* the ciphers encrypt; they do not generate keys.

**512 bits of entropy per source**
Each source must supply 512 bits on its own (double the 256-bit seed).
*Why:* the seed stays covered even if two sources carry far less entropy than measured.

**Jitter source fixes**
Timings converted back to 54 MHz timer ticks before taking the bit (Python's nanosecond rounding biased it); a
1,000-step loop instead of 10 steps (the short loop varied by less than one tick); CPU fixed with the `performance`
governor during runs (the default governor changed the loop time). The garbage collector was tested and ruled out.

**Visual source fixes during development**
Pixels at exactly 0 or 255 skipped (stuck pixels gave long runs of identical bits); a stricter dark-pixel filter was
tried and reverted because it removed almost every pixel. The scripts were built with a dark scene, a lighter and a
candle before the lava lamp was bought.

**Microphone bit-depth check**
The script counts distinct sample values at the start of every run. *Why:* some cheap converters are not true 16-bit
and pad the low bits with zeros.

**Health-test settings**
Repetition Count Test and Adaptive Proportion Test with a false-alarm rate of 2^-20 and an APT window of 1,024
samples, run on 4,096 samples per source for each key.
*Why:* within the range SP 800-90B recommends; 4,096 samples give each source enough entropy for its 512-bit share.

**NIST runs on 1,000,000 samples, plus a restart test**
Each min-entropy estimate uses a 1,000,000-sample file, three runs per condition, and the SP 800-90B restart test
(1,000 restarts of 1,000 samples) checks that every start-up behaves the same.
*Why:* SP 800-90B asks for at least 1,000,000 samples; repeated runs show how much the estimate varies.

**Reference runs on `os.urandom`**
The same NIST tool is run on `os.urandom` output.
*Why:* gives a trusted reference beside every source result.

---

## 3. Project setup and report template (October 2026)

**20 Oct 2026: Workspace organised**
Split the project into folders for the report, code, data, sources and reviews.
*Why:* one shared workspace for the whole team. *By:* Mohammed

**20 Oct 2026: 2026 AUK template adopted**
Switched to the official 2026 AUK class files.
*Why:* the 2026 template updates the department name on the copyright page.

**20 Oct 2026: Report build fixed**
Corrected the figure paths, removed a blank line at the end of the abstract that caused a LaTeX error, and bundled
the IEEE bibliography style and files with the report.
*Why:* the report now compiles with no errors on any machine, not only Overleaf.

---

## 4. Responses to the October reviews (20 to 25 October 2026)

**Prototype code review (20 Oct)**
- *Same capture files give the same keys.* Kept: HKDF is deterministic by design. Fresh captures are made before
  every key-generation run, and the report says a new set of captures gives a new key and nonce. The script itself
  does not enforce this.
- *Runs could not be traced back to their settings.* Adopted: every capture writes a settings file with its checks
  and summary, the visual script also records the time and the SHA-256 of the script and the output file, and the
  session scripts log every run.
- *`keygen.py` credits its stored min-entropy values to any file.* Kept as a stated limitation: the values come from
  the final session's NIST results and apply to captures made with the same settings.
- *Lost audio should invalidate a run.* Not adopted (see section 7, "Lost audio").

**ML evaluation plan review (24 Oct)**
- *"No model beat 50%" does not prove a source is unpredictable.* Adopted: results say no statistically detectable
  advantage was found for these predictors, and the model-based entropy is labelled as an upper bound for them only.
- *Choosing the best seed on the test set is biased.* Adopted: chronological 70/15/15 split with a 256-bit gap at
  each boundary, settings chosen on the validation part only, and the median and range over fixed seeds reported.
- *Controls should vary the data, not only the training seed.* Adopted: the synthetic flaw streams were generated
  with several seeds; the `os.urandom` reference was saved once and reused.
- *Defer recurrent models and Transformers.* Not adopted: GRU and causal Transformer were kept, to test patterns the
  simpler models cannot represent.

**Chapter 4 key generation review (25 Oct)**
Wording corrected: a new set of captures (not every run) gives a new key and nonce; the tamper check flips one
ciphertext bit; the cipher speed test uses separate `os.urandom` keys, not keys from the pool.

---

## 5. Direction, stand and demo (11 to 17 November 2026)

**Same direction, code frozen**
No change of direction and no rewrite of the scripts: a few small fixes, then freeze the code and collect data.
Chapter 5 is built around showing that per-source testing finds problems that output-only testing cannot see:
reference runs on `os.urandom` first, then per-source results, the extraction-method comparison, and hashing a
weak source to show what it hides.

**Test harness section kept, standards section removed**
Section 4.7 (how min-entropy is measured) stays, kept short. The separate standards section in Chapter 4 was
dropped; the standards stay in the appendix table.
*Why:* 4.7 is the only place that explains how the main results are produced.

**Camera rig v2**
Redesigned the 3D-printed stand to hold the Pi 5 and camera on one sliding carriage, with a ring that locates the
lamp (the team's iTotal XL2940, 11 cm base) at a fixed distance. 15 pieces, with a fit test printed first.
*Why:* the first stand looked unfinished and the camera needed a fixed, adjustable mount.

**Final runs on a makeshift stand**
The print shops were slow, so the final runs used a rigid makeshift stand, with the ribbon cable taped down and the
runs started over SSH. The printed stand is for the presentation.
*Why:* what matters for the measurements is that the camera does not move, not what holds it.

**ML predictability test as an extra**
At first left out of the core plan, since SP 800-90B already includes next-bit predictors. Taken on as an extra
section once the final data existed (see section 7).

**Live encryption demo instead of a messaging app**
A one-screen demo on the Pi: live sources, health tests, key fingerprint, encrypt and decrypt, a flipped bit
rejected, and a dead source blocking key generation.
*Why:* a messaging app needs key exchange, which is outside the project's scope. The GUI is a demonstration front
end only; the report's results come from the scripts.

---

## 6. Clean-up before the final session (29 November 2026)

**Clean workspace created**
Made a clean copy of the project without personal files, old zips, video drafts, compiled files and unused template
images. *Why:* tidier repository, without touching the original workspace. *By:* team

**Report baseline merged**
Merged the latest Overleaf edits (Section 4.8) with the Chapter 5 outline, fixed cross-references and table
consistency, and replaced leftover template text with visible markers.
*Why:* one clean, accurate report with no build warnings. *Source:* Chapter 4 review (25 Oct 2026)

**Team wording restored**
Restored the team's own wording in Chapters 1 to 4, keeping only mechanical fixes, and reverted the scripts to the
versions on the Pi. *Why:* the team writes the report by hand. *By:* Mohammed

---

## 7. Evaluation plan, from the technical audit (30 November 2026)

**ML predictability test** · *Outcome: done*
Add a next-bit prediction test with a ladder of predictors (baselines including an order-16 counting table,
dilated CNN, GRU and causal Transformer), plus a long-range control beyond 16 bits. Report the model-based entropy
estimate next to NIST min-entropy, labelled as an upper bound for the predictors tried.
*Result:* became the ML section of Chapter 5; the long-range control is the `t-13 XOR t-89` stream.
*Why:* recommended by the 24 Oct review; the control tests patterns longer than 16 bits.

**Next-bit prediction instead of a block test** · *Outcome: done*
Use causal next-bit prediction on the raw streams, not a block distinguisher.
*Why:* a block distinguisher flags small biases that still leave high min-entropy (at 50.8% bias, one 4,096-bit
block reaches about 69.6% accuracy; 90% needs about 52.0% bias, or about 7 blocks at 50.8%), so it overstates
weakness.

**Visual capture options** · *Outcome: done*
Keep consecutive-frame differencing; add a region of interest (`--roi`) and the compare method (`--method`).
*Why:* the ROI limits samples to the lamp; compare mode completes the extraction-method comparison for all three
sources.

**CPU governor handling** · *Outcome: done differently*
Make governor switching explicit so the `ondemand` stress runs keep the `ondemand` governor.
*Result:* the final session scripts check and log the governor on every run, and stop if it is not the expected one.

**Lost audio** · *Outcome: not adopted*
Abort acoustic captures on audio overflow by default, with an override for the CPU-load stress runs.
*Result:* the final script counts lost audio and records it in each capture's summary instead.

**Visual obstruction check** · *Outcome: not built*
A separate check for a covered or blocked camera, calibrated on covered-lens and lamp-on captures (not an
SP 800-90B health test).
*Result:* not implemented; the handwritten Section 4.8 note on dark scenes was kept instead.

---

## 8. Final session and results (30 November to 10 December 2026)

**Final visual settings**
Colour channels, white balance off (gains 1.0, 1.0), fixed exposure 10,000 µs (sensor applied 9,982 µs), gain 1.0
(sensor applied 1.123), pixels at 240 or above skipped, and a hand-picked lamp ROI of `200,0,287,440`.
*Why:* the 10 ms exposure removes 100 Hz mains flicker; the 240 cut-off removes stuck near-saturated pixels; fixed
exposure and gain isolate the lamp's light; the ROI keeps samples on the lamp glass.

**Min-entropy values in `keygen.py`**
Kept the lowest single-run values (visual 0.827562, acoustic 0.810747, jitter 0.865415) rather than the slightly
lower restart-test values (0.825720, 0.809454, 0.823685).
*Why:* `keygen.py` ran during the session, before the overnight restart tests finished; the difference is stated in
Chapter 5.

**Entropy pool output calculated, not measured**
The 256-bit output entropy of the SHA-256 pool is calculated with the SP 800-90B formula for vetted conditioning
functions, not measured with `ea_non_iid`.
*Why:* statistical tests on hashed output cannot see dead or weak inputs; SP 800-90B derives the output entropy from
the per-source values measured before hashing.

**Planned tests dropped**
Not run: room lights on/off with the lamp on, covered lens, `--extra-bits 4`, and `ea_non_iid` on hashed output.
*Why:* the lamp-off runs cover a dark scene at locked exposure, and the ML suite already shows hashing masking a dead
source; the rest are listed as limitations and future work.

**Results not saved to `data/`**
NIST results for the flicker and stuck-pixel captures, the health tests on the CPU-load and `ondemand` jitter
captures (checked by hand only), and `keygen.py` with a lamp-off capture.
*Why:* the report quotes only results archived under `data/`, never unsaved console checks.

---

## 9. Demo and public repository (December 2026)

**Sound ML verdict in the demo**
The demo flags a pattern only when a predictor beats its baseline in a one-sided z-test, with a 0.1% false-alarm
rate across all predictors (Bonferroni correction).
*Why:* the earlier fixed accuracy threshold raised false "predictable" flags on short samples (about 1.2% of runs at
4,096 bits); the test gave 0 false alarms in 460 runs.

**Demo runs as an app on the Pi**
A desktop icon opens the app window next to a terminal showing the live script log, and the launcher sets the
`performance` governor.
*Why:* it looks like a working system on presentation day, and the supervisors can see the scripts running.

**GPU-trained predictors run frozen on the Pi**
The four neural predictors are trained once on the PC GPU and only run (not trained) on the Pi, so all 8 predictors
appear in the demo. *Why:* training on the Pi CPU is far too slow; running a trained model takes seconds.

**Public repository cleaned**
The report and the course material were removed from the repository and its history, an MIT license was added, and
the README states how AI tools were used.
*Why:* the supervisors receive the report separately, the course material is AUK's, and "open source" needs a license.
