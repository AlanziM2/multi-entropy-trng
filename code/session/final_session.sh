#!/usr/bin/env bash
# Final capture session (2026-11-30): visual (colour, no white balance, --high 240, 10 ms),
# os.urandom reference, acoustic, then NIST on every file. Console output of each run is
# kept in logs/<name>.txt for the report's test-harness figures.
cd ~/trng_final
mkdir -p logs nist
rm -f logs/final_session.done
PY=~/trng/venv/bin/python
ROI=200,0,287,440
VFIX="--exposure 10000 --gain 1.0 --color --no-wb --high 240"
NAMES=()

bash start_session.sh > logs/session_start.txt 2>&1
echo "$(date '+%H:%M:%S') final session: visual $VFIX, ROI $ROI" >> session_log.txt

run() {   # run <gap seconds> <script> <name> <args...>
  gap=$1; script=$2; name=$3; shift 3
  if [ -e "data/$name.bin" ]; then echo "SKIP $name (exists)"; return; fi
  {
    echo "pi@raspberrypi:~/trng_final \$ python3 $script $name $*"
    $PY "$script" "$name" "$@" 2>&1 | grep -v -e INFO -e WARN -e '^\['
  } | tee "logs/$name.txt"
  echo "$(date '+%H:%M:%S') $name: $script $*" >> session_log.txt
  NAMES+=("$name")
  sleep "$gap"
}

# --- visual, lamp on -------------------------------------------------------
for i in 1 2 3 4 5; do run 30 visual_capture.py visual_lamp_roi_run$i --countdown 0 $VFIX --roi $ROI; done
for i in 1 2 3;     do run 30 visual_capture.py visual_lamp_full_run$i --countdown 0 $VFIX; done
for i in 1 2 3;     do run 30 visual_capture.py visual_lamp_roi_compare_run$i --countdown 0 $VFIX --roi $ROI --method compare; done

# --- os.urandom reference --------------------------------------------------
for i in 1 2 3 4 5; do run 0 make_reference.py reference_urandom_run$i; done

# --- acoustic (quiet room) -------------------------------------------------
for i in 1 2 3; do run 10 acoustic_capture.py acoustic_lsb_run$i; done
for i in 1 2 3; do run 10 acoustic_capture.py acoustic_compare_run$i --method compare; done

# --- NIST on everything, 4 at a time ---------------------------------------
printf '%s\n' "${NAMES[@]}" | xargs -P 4 -n 1 bash nist_one.sh

# --- summary ---------------------------------------------------------------
{
  printf "%-32s %10s %8s\n" "run" "H_original" "ones"
  for n in "${NAMES[@]}"; do
    h=$(grep H_original "nist/$n.txt" | awk '{print $2}')
    o=$(grep -o 'Fraction of 1s: [0-9.]*' "logs/$n.txt" | awk '{print $4}')
    printf "%-32s %10s %8s\n" "$n" "$h" "$o"
  done
} > logs/summary.txt
cat logs/summary.txt
date '+%H:%M:%S' > logs/final_session.done
