#!/usr/bin/env bash
# CPU jitter set. Usage: bash jitter_session.sh <label>   (label = performance or ondemand)
# Captures LSB x3 and compare x3, then runs NIST after all captures so the CPU is idle
# during every capture. The governor is checked and logged with each run.
cd ~/trng_final
mkdir -p logs nist
LABEL=$1
GOV=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)
if [ "$GOV" != "$LABEL" ]; then echo "governor is $GOV, expected $LABEL - stopping"; exit 1; fi
rm -f logs/jitter_$LABEL.done
PY=~/trng/venv/bin/python
NAMES=()

run() {   # run <name> <args...>
  name=$1; shift
  if [ -e "data/$name.bin" ]; then echo "SKIP $name (exists)"; return; fi
  g=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)
  {
    echo "pi@raspberrypi:~/trng_final \$ python3 jitter_capture.py $name $*"
    $PY jitter_capture.py "$name" "$@" 2>&1
  } | tee "logs/$name.txt"
  echo "$(date '+%H:%M:%S') $name: jitter_capture.py $* (governor $g)" >> session_log.txt
  NAMES+=("$name")
  sleep 10
}

for i in 1 2 3; do run jitter_${LABEL}_lsb_run$i; done
for i in 1 2 3; do run jitter_${LABEL}_compare_run$i --method compare; done

printf '%s\n' "${NAMES[@]}" | xargs -P 4 -n 1 bash nist_one.sh
{
  printf "%-36s %10s %8s\n" "run" "H_original" "ones"
  for n in "${NAMES[@]}"; do
    h=$(grep H_original "nist/$n.txt" | awk '{print $2}')
    o=$(grep -o 'Fraction of 1s: [0-9.]*' "logs/$n.txt" | awk '{print $4}')
    printf "%-36s %10s %8s\n" "$n" "$h" "$o"
  done
} > logs/summary_jitter_$LABEL.txt
cat logs/summary_jitter_$LABEL.txt
date '+%H:%M:%S' > logs/jitter_$LABEL.done
