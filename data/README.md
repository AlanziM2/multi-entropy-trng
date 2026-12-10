# data/

Real results for Chapter 5. Every number in the Evaluation chapter must trace
to a file here.

Suggested layout:
- `nist/`: full `ea_non_iid` output for each source, saved as text
  (e.g. `ea_non_iid -v visual.bin 1 > nist/visual.txt`)
- `keygen/`: `keygen.py` reports (normal run, `--bench`, dead-source demo)
- `settings/`: the `_settings.txt` file from every capture run
- `images/`: sample frames and difference images used as figures

Large raw captures (`*.bin`, `*.wav`) are kept out of git by `.gitignore`.
Keep them on the Pi or in a backup, and record their file names here.
