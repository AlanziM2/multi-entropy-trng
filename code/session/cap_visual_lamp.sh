#!/usr/bin/env bash
# Lamp-on visual set: whole-lamp ROI, fixed 10 ms exposure (cancels 100 Hz mains flicker),
# --high 240 (skips pixels stuck near saturation). ROI lsb x5, full frame lsb x3,
# ROI compare x3, 30 s between runs, then NIST ea_non_iid on every file.
set -e
cd ~/trng_final
ROI=227,0,334,480
FIX="--exposure 10000 --gain 1.0 --high 240"
PY=~/trng/venv/bin/python

# keep the 10 ms / --high 255 runs as evidence of the stuck-pixel problem
for f in data/visual_lamp_*; do mv -n "$f" "data/stuck_$(basename "$f")"; done
echo "$(date '+%H:%M:%S') renamed 10 ms --high 255 lamp runs to data/stuck_visual_lamp_*" >> session_log.txt

NAMES=()
run() {   # run <name> <extra args...>
  name=$1; shift
  if [ -e "data/$name.bin" ]; then echo "SKIP $name (exists)"; return; fi
  echo "===== $name  $(date '+%H:%M:%S')"
  $PY visual_capture.py "$name" --countdown 0 $FIX "$@" 2>&1 | grep -v -e INFO -e WARN
  echo "$(date '+%H:%M:%S') $name $FIX $*" >> session_log.txt
  NAMES+=("$name")
  sleep 30
}

for i in 1 2 3 4 5; do run visual_lamp_roi_run$i --roi $ROI; done
for i in 1 2 3;     do run visual_lamp_full_run$i; done
for i in 1 2 3;     do run visual_lamp_roi_compare_run$i --roi $ROI --method compare; done
echo "===== captures finished $(date '+%H:%M:%S'); running NIST"
bash nist_run.sh "${NAMES[@]}"
