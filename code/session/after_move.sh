#!/usr/bin/env bash
# Camera was moved: set aside the run taken before the move, then take a fresh framing picture.
cd ~/trng_final/data
for f in visual_lamp_roi_run1*; do [ -e "$f" ] && mv -n "$f" "premove_$f"; done
echo "$(date '+%H:%M:%S') camera lowered; renamed visual_lamp_roi_run1* to premove_*" >> ../session_log.txt
rm -f /tmp/testframe.png
~/trng/venv/bin/python /tmp/testframe.py 2>&1 | grep RESULT
ls -l --time-style=+%H:%M:%S /tmp/testframe.png
