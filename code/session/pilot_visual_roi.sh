#!/usr/bin/env bash
# Short ROI pilot: checks the ROI position and the script, saves to data/ as a pilot run.
set -e
cd ~/trng_final
~/trng/venv/bin/python visual_capture.py pilot_visual_roi --countdown 0 --samples 100000 --roi 304,10,136,460 2>&1 | grep -v -E 'INFO|WARN'
echo "----- settings file"
cat data/pilot_visual_roi_settings.txt
