#!/usr/bin/env bash
# Acoustic under a noisy room (music playing): LSB x3, then NIST.
cd ~/trng_final
mkdir -p logs nist
PY=~/trng/venv/bin/python
P="pi@raspberrypi:~/trng_final \$"
NAMES=()
for i in 1 2 3; do
  name=acoustic_noisy_lsb_run$i
  [ -e "data/$name.bin" ] && { echo "SKIP $name"; continue; }
  { echo "$P python3 acoustic_capture.py $name   # music playing"
    $PY acoustic_capture.py "$name" 2>&1; } | tee "logs/$name.txt"
  echo "$(date '+%H:%M:%S') $name: acoustic_capture.py (noisy room: music)" >> session_log.txt
  NAMES+=("$name")
  sleep 3
done
echo "===== recording finished $(date '+%H:%M:%S') - the music can stop"
printf '%s\n' "${NAMES[@]}" | xargs -P 3 -n 1 bash nist_one.sh
for n in "${NAMES[@]}"; do printf "%-28s %s  ones %s\n" "$n" "$(grep H_original nist/$n.txt)" \
  "$(grep -o 'Fraction of 1s: [0-9.]*' logs/$n.txt | awk '{print $4}')"; done
