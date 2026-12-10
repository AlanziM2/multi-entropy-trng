#!/usr/bin/env bash
# Colour with no white balance (gains 1.0), at --high 255 and --high 240, then NIST on both.
set -e
cd ~/trng_final
sed -i 's/\r$//' *.py *.sh
echo "$(date '+%H:%M:%S') visual_capture.py updated (--no-wb): $(sha256sum visual_capture.py)" >> session_log.txt
ROI=200,0,287,440
PY=~/trng/venv/bin/python
rm -f data/nowb255_test* data/nowb240_test*
for h in 255 240; do
  echo "===== nowb${h}_test"
  $PY visual_capture.py nowb${h}_test --countdown 0 --roi $ROI --exposure 10000 --gain 1.0 \
      --color --no-wb --high $h 2>&1 | grep -v -e INFO -e WARN
  grep 'applied by sensor' data/nowb${h}_test_settings.txt
done
bash nist_run.sh nowb255_test nowb240_test
