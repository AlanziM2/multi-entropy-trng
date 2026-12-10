#!/usr/bin/env bash
# NIST SP 800-90B ea_non_iid (1 bit per sample) on one data file. Usage: bash nist_one.sh <name>
cd ~/trng_final
mkdir -p nist
name=$1
EA=~/trng/SP800-90B_EntropyAssessment/cpp/ea_non_iid
start=$(date +%s)
{
  echo "pi@raspberrypi:~/trng_final \$ ea_non_iid -v data/$name.bin 1"
  "$EA" -v "data/$name.bin" 1 2>&1
} > "nist/$name.txt"
status=$?
echo "$(date '+%H:%M:%S') NIST $name done, $(( $(date +%s) - start )) s, $(grep H_original nist/$name.txt)" >> session_log.txt
