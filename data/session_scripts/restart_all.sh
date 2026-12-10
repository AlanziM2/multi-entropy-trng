#!/usr/bin/env bash
# SP 800-90B restart test (Section 3.1.4) for all three sources, unattended.
# Usage: bash restart_all.sh <restarts> <tag>
#   full run:  bash restart_all.sh 1000 restart       trial: bash restart_all.sh 5 restarttrial
# Each restart starts the capture script afresh (new process, camera/microphone reopened)
# and keeps its first 1,000 samples. Rows are appended to data/<tag>_<source>.bin, so an
# interrupted run continues where it stopped. Order: jitter (idle CPU), visual (lamp on),
# acoustic (lamp not needed). With 1,000 restarts, NIST ea_restart runs on each source.
cd ~/trng_final
mkdir -p logs nist
N=$1; TAG=$2
PY=~/trng/venv/bin/python
ROI=200,0,287,440
VFIX="--exposure 10000 --gain 1.0 --color --no-wb --high 240"
declare -A HI=([jitter]=0.865415 [visual]=0.827562 [acoustic]=0.810747)   # tonight's lowest H
log() { echo "$(date '+%H:%M:%S') $*" >> session_log.txt; }

capture() {   # capture <source> : one fresh 1,000-sample capture into data/<TAG>_tmp_<source>.bin
  local s=$1 tmp=${TAG}_tmp_$1
  rm -f "data/$tmp.bin"
  case $s in
    jitter)   $PY jitter_capture.py "$tmp" --samples 1000 ;;
    visual)   $PY visual_capture.py "$tmp" --countdown 0 --samples 1000 $VFIX --roi $ROI ;;
    acoustic) $PY acoustic_capture.py "$tmp" --samples 1000 ;;
  esac > "logs/${TAG}_${s}_last.txt" 2>&1
  [ "$(stat -c %s "data/$tmp.bin" 2>/dev/null)" = "1000" ]
}

for s in jitter visual acoustic; do
  out=data/${TAG}_$s.bin
  touch "$out"
  done_rows=$(( $(stat -c %s "$out") / 1000 ))
  truncate -s $(( done_rows * 1000 )) "$out"          # drop any partial row
  log "restart test $s ($TAG): start at row $done_rows of $N, governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
  t0=$(date +%s)
  while [ "$done_rows" -lt "$N" ]; do
    ok=0
    for attempt in 1 2 3; do
      if capture "$s"; then ok=1; break; fi
      cat "logs/${TAG}_${s}_last.txt" >> "logs/${TAG}_${s}_errors.txt"
      sleep 3
    done
    if [ "$ok" != 1 ]; then log "restart test $s ($TAG): FAILED at row $done_rows after 3 attempts - see logs/${TAG}_${s}_errors.txt"; break; fi
    cat "data/${TAG}_tmp_$s.bin" >> "$out"
    done_rows=$((done_rows + 1))
    echo "$done_rows / $N  ($(( $(date +%s) - t0 )) s)" > "logs/${TAG}_$s.progress"
  done
  log "restart test $s ($TAG): $done_rows rows in $(( $(date +%s) - t0 )) s"
  [ "$s" = visual ] && log "VISUAL RESTART TEST FINISHED ($TAG) - the lamp can be switched off"
done

if [ "$N" -ge 1000 ]; then
  for s in jitter visual acoustic; do
    f=data/${TAG}_$s.bin
    if [ "$(stat -c %s "$f")" -ge 1000000 ]; then
      { echo "pi@raspberrypi:~/trng_final \$ ea_restart -v $f 1 ${HI[$s]}"
        ~/trng/SP800-90B_EntropyAssessment/cpp/ea_restart -v "$f" 1 "${HI[$s]}" 2>&1; } > "nist/${TAG}_$s.txt"
      log "ea_restart $s done: $(tail -3 nist/${TAG}_$s.txt | tr '\n' ' ')"
    fi
  done
fi
log "RESTART TESTS COMPLETE ($TAG)"
date '+%H:%M:%S' > "logs/${TAG}.done"
