#!/usr/bin/env bash
# CPU jitter under load: 4 busy-loop processes (one per core) run during 3 LSB captures.
cd ~/trng_final
mkdir -p logs nist
PY=~/trng/venv/bin/python
P="pi@raspberrypi:~/trng_final \$"
GOV=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)
state() { echo "$(vcgencmd measure_temp) $(vcgencmd get_throttled) freq=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq)"; }

echo "$(date '+%H:%M:%S') CPU load test start, governor $GOV, $(state)" >> session_log.txt
LOAD=()
trap 'kill "${LOAD[@]}" 2>/dev/null' EXIT HUP INT TERM   # never leave the load running
for c in 1 2 3 4; do yes > /dev/null & LOAD+=($!); done
sleep 5
echo "$(date '+%H:%M:%S') load running: $(cat /proc/loadavg) $(state)" >> session_log.txt

NAMES=()
for i in 1 2 3; do
  name=jitter_${GOV}_load_lsb_run$i
  [ -e "data/$name.bin" ] && { echo "SKIP $name"; continue; }
  { echo "$P python3 jitter_capture.py $name   # 4 busy processes running"
    $PY jitter_capture.py "$name" 2>&1; } | tee "logs/$name.txt"
  echo "$(date '+%H:%M:%S') $name: jitter_capture.py (governor $GOV, 4 busy processes) $(state)" >> session_log.txt
  NAMES+=("$name")
done

kill "${LOAD[@]}"
echo "$(date '+%H:%M:%S') CPU load stopped, $(state)" >> session_log.txt
printf '%s\n' "${NAMES[@]}" | xargs -P 3 -n 1 bash nist_one.sh
for n in "${NAMES[@]}"; do printf "%-36s %s  ones %s\n" "$n" "$(grep H_original nist/$n.txt)" \
  "$(grep -o 'Fraction of 1s: [0-9.]*' logs/$n.txt | awk '{print $4}')"; done
grep -e 'CPU load' -e 'load running' -e '_load_lsb' session_log.txt | tail -6
