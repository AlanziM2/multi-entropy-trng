#!/usr/bin/env bash
# Keep the auto-exposure runs as flicker evidence, log the new script, test 10 ms exposure.
set -e
cd ~/trng_final
sed -i 's/\r$//' *.py *.sh
for f in data/visual_lamp_*; do
  mv -n "$f" "data/flicker_$(basename "$f")"
done
{
  echo "$(date '+%H:%M:%S') renamed auto-exposure lamp runs to data/flicker_visual_lamp_* (100 Hz mains flicker at <10 ms exposure)"
  echo "$(date '+%H:%M:%S') visual_capture.py updated (--exposure/--gain): $(sha256sum visual_capture.py)"
} >> session_log.txt
ls data | grep -c '^flicker_visual_lamp_.*\.bin$'
~/trng/venv/bin/python visual_capture.py fixed_check --countdown 0 --samples 100000 \
  --roi 304,10,136,460 --exposure 10000 --gain 1.0 2>&1 | grep -v -e INFO -e WARN
grep -e 'applied by sensor' -e 'mean |diff|' data/fixed_check_settings.txt
