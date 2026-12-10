#!/usr/bin/env bash
# Start the TRNG demo and open it in its own app window (no tabs, address bar or menus).
#
#   ./launch_demo.sh            app window
#   ./launch_demo.sh --kiosk    full screen (Alt+F4 to close)
#
# Closing the window stops the demo server and frees the camera and microphone.
# Optional: EA_BIN=/path/to/ea_non_iid ./launch_demo.sh   PORT=5050 ./launch_demo.sh

set -u
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-5000}"
URL="http://127.0.0.1:${PORT}"
MODE="${1:-}"

# The final evaluation ran the jitter source with the performance governor. Changing it needs
# sudo, so the launcher only reminds you instead of doing it itself.
GOV_FILE=/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
if [ -r "$GOV_FILE" ] && [ "$(cat "$GOV_FILE")" != "performance" ]; then
  echo "Note: CPU governor is '$(cat "$GOV_FILE")'. To match the final evaluation, run:"
  echo "  echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor"
fi

# Start the server in the background and stop it again when this script ends.
EXTRA=()
if [ -n "${EA_BIN:-}" ]; then EXTRA+=(--ea-bin "$EA_BIN"); fi
python3 "$DIR/app.py" --no-browser --port "$PORT" "${EXTRA[@]}" &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null' EXIT

# Wait (up to 30 s) until the server answers.
for _ in $(seq 1 60); do
  if (exec 3<>"/dev/tcp/127.0.0.1/${PORT}") 2>/dev/null; then break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "The demo server stopped while starting. See the messages above."
    exit 1
  fi
  sleep 0.5
done

# Open Chromium as a standalone app window. Its own profile folder makes it a separate
# process, so this script waits for the window to close and then stops the server.
BROWSER=""
for b in chromium-browser chromium; do
  if command -v "$b" >/dev/null 2>&1; then BROWSER="$b"; break; fi
done

if [ -n "$BROWSER" ]; then
  FLAGS=(--user-data-dir="$HOME/.cache/trng-demo-window" --no-first-run --noerrdialogs
         --disable-session-crashed-bubble --password-store=basic --disable-features=Translate)
  if [ "$MODE" = "--kiosk" ]; then
    "$BROWSER" "${FLAGS[@]}" --kiosk "$URL"
  else
    "$BROWSER" "${FLAGS[@]}" --app="$URL" --start-maximized
  fi
else
  echo "Chromium was not found. Open $URL in any browser; press Ctrl+C here to stop the demo."
  wait "$SERVER_PID"
fi
