# Test figures from the Pi capture session (2026-11-30)

Pictures copied from `~/trng_final/data/` on the Pi (a copy also sits in
`~/trng_final/test_figures/`). The original file name is listed so each picture
can be traced to its run and its `_settings.txt`.

| File | From | What it shows |
|---|---|---|
| `visual_framing_check.png` | `/tmp/testframe.png` (framing check) | Full 640x480 frame used to place the camera |
| `visual_cold_lamp_roi.png` | `pilot_visual_roi_roi.png` | Cold lamp, ROI 304,10,136,460 drawn in red |
| `visual_warm_lamp_roi.png` | `visual_lamp_roi_run1_roi.png` | Warm lamp, same ROI, wax blob in view |
| `visual_roi_frame_10ms.png` | `visual_lamp_roi_run1_frame.png` | ROI after 2x subsampling, exposure fixed at 9,982 us |
| `visual_roi_diff_10ms.png` | `visual_lamp_roi_run1_diff.png` | Frame difference (x10) at 9,982 us: fine noise only |
| `visual_full_frame_10ms.png` | `visual_lamp_full_run1_frame.png` | Full frame after subsampling, 9,982 us |
| `visual_full_diff_10ms.png` | `visual_lamp_full_run1_diff.png` | Full-frame difference (x10), 9,982 us |
| `visual_roi_frame_1565us_flicker.png` | `flicker_visual_lamp_roi_run4_frame.png` | ROI with auto-exposure locked at 1,565 us |
| `visual_roi_diff_1565us_flicker.png` | `flicker_visual_lamp_roi_run4_diff.png` | Frame difference (x10) at 1,565 us: the broad band is 100 Hz mains flicker |

| `visual_color_roi_full.png` | `color240_test_roi.png` | Lowered camera, colour, ROI 200,0,287,440 drawn in red |
| `visual_color_roi_processed.png` | `color240_test_frame.png` | What the script processes from that frame: the ROI with every 2nd pixel kept (144x220), shown at 2x with no smoothing |
| `visual_color_roi_side_by_side.png` | the two above | The two pictures next to each other, same moment |

## Final session (22:03-22:15)

Settings: colour, no white balance, `--high 240`, exposure 10 ms, ROI 200,0,287,440.
Terminal pictures (`term_*`) are rendered from the real console output saved on the Pi
in `~/trng_final/logs/` and `~/trng_final/nist/`. The Pi had no monitor attached, so
they are not screen grabs.

| File | What it shows |
|---|---|
| `final_visual_roi_full.png` | `visual_lamp_roi_run1`: full frame with the ROI in red |
| `final_visual_roi_processed.png` | Same run: the subsampled ROI the script processes, shown at 2x |
| `final_visual_roi_side_by_side.png` | The two above next to each other |
| `final_visual_diff.png` | Same run: first frame difference (x10, colour), shown at 2x |
| `term_session_hashes.png` | `start_session.sh`: date, kernel, CPU governor, SHA-256 of every script |
| `term_visual_capture.png` | Console output of `visual_lamp_roi_run1` |
| `term_acoustic_capture.png` | Console output of `acoustic_lsb_run1` |
| `term_nist_visual_short.png` | NIST `ea_non_iid` on `visual_lamp_roi_run1`: each estimator and H_original |
| `term_nist_visual_full.png` | The same NIST run, full output |
| `term_session_summary.png` | H_original and fraction of 1s for all 22 runs |
| `term_jitter_capture.png` | Console output of `jitter_performance_lsb_run1` (governor `performance`) |
| `term_keygen_pass.png` | `keygen.py` on fresh 4,096-sample captures (`keygen_run1`): all health tests pass, key fingerprints, encrypt/decrypt/tamper test, speed |
| `term_keygen_dead_source.png` | `keygen.py` with the visual input replaced by 4,096 zeros: RCT and APT fail, no key generated |
| `bits_visual_lamp.png` | First 1,000,000 bits of `visual_lamp_roi_run1` as 1000x1000 (white = 1) |
| `bits_visual_stuck_pixels.png` | Same for `stuck_visual_lamp_roi_run1` (grayscale, `--high 255`, H = 0.2048) |
| `bits_reference_urandom.png` | Same for `reference_urandom_run1` (os.urandom) |
| `bits_acoustic.png` | Same for `acoustic_lsb_run1` |
| `bits_*_zoom.png` | Last 200x200 bits of each file at 4x; the stuck-pixel file shows black streaks (long runs of 0) |

The flicker pairs (1,565 us vs 10 ms) make a before/after figure for the flicker problem: below a
10 ms exposure, the lamp's mains flicker appears as frame-to-frame change.
