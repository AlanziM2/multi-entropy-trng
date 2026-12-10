#!/usr/bin/env bash
# Visual set under a condition. Usage: bash visual_condition.sh <label> "<note for the log>"
# Same settings as the lamp-on runs: ROI x3 and full frame x3, 10 s apart, then NIST.
cd ~/trng_final
mkdir -p logs nist
LABEL=$1; NOTE=$2
PY=~/trng/venv/bin/python
P="pi@raspberrypi:~/trng_final \$"
ROI=200,0,287,440
VFIX="--exposure 10000 --gain 1.0 --color --no-wb --high 240"
echo "$(date '+%H:%M:%S') visual condition '$LABEL': $NOTE" >> session_log.txt
NAMES=()
run() {
  name=$1; shift
  [ -e "data/$name.bin" ] && { echo "SKIP $name"; return; }
  { echo "$P python3 visual_capture.py $name $*"
    $PY visual_capture.py "$name" "$@" 2>&1 | grep -v -e INFO -e WARN -e '^\['; } | tee "logs/$name.txt"
  echo "$(date '+%H:%M:%S') $name: visual_capture.py $* ($NOTE)" >> session_log.txt
  NAMES+=("$name")
  sleep 10
}
for i in 1 2 3; do run visual_${LABEL}_roi_run$i --countdown 0 $VFIX --roi $ROI; done
for i in 1 2 3; do run visual_${LABEL}_full_run$i --countdown 0 $VFIX; done
printf '%s\n' "${NAMES[@]}" | xargs -P 4 -n 1 bash nist_one.sh
for n in "${NAMES[@]}"; do printf "%-30s %s  ones %s\n" "$n" "$(grep H_original nist/$n.txt)" \
  "$(grep -o 'Fraction of 1s: [0-9.]*' logs/$n.txt | awk '{print $4}')"; done
