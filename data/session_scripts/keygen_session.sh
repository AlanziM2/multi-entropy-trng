#!/usr/bin/env bash
# Key generation: 2 runs from fresh 4,096-sample captures of all three sources (with the
# cipher speed test), then a dead-source run (visual replaced by 4,096 zeros).
cd ~/trng_final
mkdir -p logs
sed -i 's/\r$//' *.py *.sh
echo "$(date '+%H:%M:%S') keygen.py H set to tonight's lowest runs: $(sha256sum keygen.py) (governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor))" >> session_log.txt
PY=~/trng/venv/bin/python
ROI=200,0,287,440
VFIX="--exposure 10000 --gain 1.0 --color --no-wb --high 240"
P="pi@raspberrypi:~/trng_final \$"

cap() {   # cap <name> <script> <args...>
  name=$1; script=$2; shift 2
  { echo "$P python3 $script $name $*"
    $PY "$script" "$name" "$@" 2>&1 | grep -v -e INFO -e WARN -e '^\['; } | tee "logs/$name.txt"
  echo "$(date '+%H:%M:%S') $name: $script $*" >> session_log.txt
}

for i in 1 2; do
  cap keygen_visual_run$i visual_capture.py --countdown 0 --samples 4096 $VFIX --roi $ROI
  cap keygen_acoustic_run$i acoustic_capture.py --samples 4096
  cap keygen_jitter_run$i jitter_capture.py --samples 4096
  args="data/keygen_visual_run$i.bin data/keygen_acoustic_run$i.bin data/keygen_jitter_run$i.bin --bench"
  { echo "$P python3 keygen.py $args"; $PY keygen.py $args 2>&1; } | tee "logs/keygen_run$i.txt"
  echo "$(date '+%H:%M:%S') keygen_run$i: keygen.py $args" >> session_log.txt
done

head -c 4096 /dev/zero > data/keygen_dead_visual.bin
args="data/keygen_dead_visual.bin data/keygen_acoustic_run1.bin data/keygen_jitter_run1.bin"
{ echo "$P head -c 4096 /dev/zero > data/keygen_dead_visual.bin"
  echo "$P python3 keygen.py $args"
  $PY keygen.py $args 2>&1; } | tee logs/keygen_dead.txt
echo "$(date '+%H:%M:%S') keygen_dead: keygen.py $args" >> session_log.txt
