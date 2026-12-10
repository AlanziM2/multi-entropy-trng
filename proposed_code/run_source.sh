#!/usr/bin/env bash
# run_source.sh - one complete evaluation run for one source:
# capture, then the NIST SP 800-90B tool, with every output saved in data/.
#
# Run from the project folder on the Pi (~/trng), with the venv active.
#
# Usage:    ./run_source.sh <visual|acoustic|jitter> <run_name> [capture options]
# Example:  ./run_source.sh visual lamp_warm_run1 --countdown 0
#           IID=1 ./run_source.sh acoustic room_quiet_run1
#
# Settings (environment variables):
#   NIST        folder holding ea_non_iid and ea_iid
#               (default ./SP800-90B_EntropyAssessment/cpp)
#   EXTRA_BITS  also capture and test the low N bits of each raw value
#               (default 4, 0 turns it off)
#   IID         set to 1 to also run ea_iid, which takes much longer
#
# Outputs:
#   data/<run_name>.bin, data/<run_name>_settings.txt   from the capture script
#   data/nist/<run_name>_non_iid.txt                    1-bit samples
#   data/nist/<run_name>_low<N>_non_iid.txt             N-bit samples
#   data/nist/<run_name>_iid.txt                        only with IID=1
set -euo pipefail

if [ $# -lt 2 ]; then
    echo "Usage: $0 <visual|acoustic|jitter> <run_name> [capture options]" >&2
    exit 2
fi
SRC=$1
NAME=$2
shift 2
case "$SRC" in
    visual|acoustic|jitter) ;;
    *) echo "Unknown source '$SRC' (use visual, acoustic or jitter)" >&2; exit 2 ;;
esac

NIST=${NIST:-./SP800-90B_EntropyAssessment/cpp}
EXTRA_BITS=${EXTRA_BITS:-4}
IID=${IID:-0}
mkdir -p data/nist

# CPU jitter runs need a fixed CPU speed; put the old setting back afterwards.
# On Raspberry Pi 5 all four Cortex-A76 cores share one cpufreq policy (cpu0).
if [ "$SRC" = jitter ]; then
    GOV=/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
    OLD=$(cat "$GOV")
    trap 'echo "$OLD" | sudo tee "$GOV" > /dev/null' EXIT
    echo performance | sudo tee "$GOV" > /dev/null
fi

# 1. Capture. A failed capture stops the script here (nothing is tested).
python3 "${SRC}_capture.py" "$NAME" --extra-bits "$EXTRA_BITS" "$@"

# 2. Min-entropy of the 1-bit samples.
"$NIST/ea_non_iid" -v "data/$NAME.bin" 1 | tee "data/nist/${NAME}_non_iid.txt"

# 3. Min-entropy of the N-bit samples.
if [ "$EXTRA_BITS" -gt 0 ]; then
    "$NIST/ea_non_iid" -v "data/${NAME}_low${EXTRA_BITS}.bin" "$EXTRA_BITS" \
        | tee "data/nist/${NAME}_low${EXTRA_BITS}_non_iid.txt"
fi

# 4. Optional IID test of the 1-bit samples.
if [ "$IID" = 1 ]; then
    "$NIST/ea_iid" -v "data/$NAME.bin" 1 | tee "data/nist/${NAME}_iid.txt"
fi

echo "Run $NAME finished. Results are in data/nist/."
