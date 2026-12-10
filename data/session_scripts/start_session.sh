#!/usr/bin/env bash
# Normalise line endings and record the exact scripts used in this session.
set -e
cd ~/trng_final
sed -i 's/\r$//' *.py *.sh
{
  echo "session start: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "host: $(hostname)  kernel: $(uname -r)"
  echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
  echo "scripts (sha256):"
  sha256sum *.py
} > session_log.txt
cat session_log.txt
