#!/usr/bin/env bash
# One colour test and one grayscale test, same ROI and camera position, then NIST on both.
set -e
cd ~/trng_final
sed -i 's/\r$//' *.py *.sh
echo "$(date '+%H:%M:%S') visual_capture.py updated (--color): $(sha256sum visual_capture.py)" >> session_log.txt
ROI=200,0,287,440
PY=~/trng/venv/bin/python
for name in color_test gray_test; do
  rm -f data/$name.bin data/${name}_*
done
echo "===== color_test"
$PY visual_capture.py color_test --countdown 0 --roi $ROI --exposure 10000 --gain 1.0 --color 2>&1 | grep -v -e INFO -e WARN
echo "===== gray_test"
$PY visual_capture.py gray_test --countdown 0 --roi $ROI --exposure 10000 --gain 1.0 --high 240 2>&1 | grep -v -e INFO -e WARN
bash nist_run.sh color_test gray_test
