# proposed_code/

Proposed replacements for the four scripts in `code/`, plus two new helper
scripts. Drafted on 2026-11-11 as candidate upgrades. **Nothing here is in use.**
`code/` holds the final session scripts.

These files have **not been run on the Raspberry Pi**. They were checked on a
Windows PC only: with fake camera and microphone modules for the capture
scripts, and with synthetic data for `keygen.py` and `hashed_output.py`.
`run_source.sh` and the NIST tool commands in it were not run at all.

To adopt a script, a team member should:

1. Compare it with the current one, for example
   `git diff --no-index code/keygen.py proposed_code/keygen.py`.
2. Test it on the Pi with a short development run.
3. Copy it into `code/`, move the old version to `code/old/`, and log the
   decision in `decisions.md`.

Freeze the scripts before the final Chapter 5 runs. A change made after a
capture means that capture no longer matches the code in the report.

| File | Status |
|---|---|
| `visual_capture.py`, `acoustic_capture.py`, `jitter_capture.py`, `keygen.py` | Proposed replacement |
| `run_source.sh` | New: capture + NIST tool + saved outputs for one run |
| `hashed_output.py` | New: Chapter 5 experiment on what output-only testing sees |
