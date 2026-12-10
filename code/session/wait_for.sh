#!/usr/bin/env bash
# Wait (up to 30 min) for a marker file, then print a summary file.
# Usage: bash wait_for.sh <marker> <summary>
cd ~/trng_final
for i in $(seq 1 180); do
  [ -e "$1" ] && break
  sleep 10
done
cat "$2" 2>/dev/null || echo "no summary yet: $2"
