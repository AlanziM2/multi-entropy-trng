#!/usr/bin/env bash
# Start the TRNG demo: a terminal on the left shows what the scripts are doing, and the demo
# opens in its own app window on the right (no tabs, address bar or menus).
#
#   ./launch_demo.sh            terminal + app window
#   ./launch_demo.sh --kiosk    app full screen (Alt+F4 to close)
#
# Closing the app window stops the demo server and frees the camera and microphone.
# Optional: EA_BIN=/path/to/ea_non_iid ./launch_demo.sh   PORT=5050 ./launch_demo.sh

set -u
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SELF="$DIR/$(basename "${BASH_SOURCE[0]}")"
PORT="${PORT:-5000}"
URL="http://127.0.0.1:${PORT}"
MODE="${1:-}"

# Windows are placed through XWayland when it is available (Wayland ignores window positions).
HAVE_X=0
if [ -n "${DISPLAY:-}" ] && command -v Xwayland >/dev/null 2>&1; then HAVE_X=1; fi

# 1. When started from the desktop icon, reopen this script inside a terminal on the left half.
if [ ! -t 1 ] && [ -z "${TRNG_IN_TERMINAL:-}" ] && command -v lxterminal >/dev/null 2>&1; then
  export TRNG_IN_TERMINAL=1
  if [ "$HAVE_X" = 1 ]; then export GDK_BACKEND=x11; fi
  exec lxterminal --title="TRNG demo - live log" -e "$SELF" "$@"
fi

# Screen size, used to put the log on the left third and the app on the right.
SCREEN="$(xrandr --current 2>/dev/null | awk '/\*/ {print $1; exit}')"
SW="${SCREEN%x*}"; SH="${SCREEN#*x}"
LEFT=0
if [ -n "$SW" ] && [ "$SW" -gt 1600 ] 2>/dev/null; then LEFT=$(( SW * 34 / 100 )); fi
if [ -n "${TRNG_IN_TERMINAL:-}" ] && [ "$HAVE_X" = 1 ] && [ "$LEFT" -gt 0 ]; then
  python3 "$DIR/place_window.py" "TRNG demo - live log" 0 0 "$(( LEFT - 8 ))" "$(( SH - 40 ))" &
fi

echo "=================================================================="
echo "  TRNG demo - live log of the capture, test and key scripts"
echo "  Close the demo window to stop everything."
echo "=================================================================="

# 2. Performance governor, as in the final evaluation. Changing it needs admin rights: this tries
#    sudo without a password first, then asks for your password once (pkexec).
GOV_FILES=(/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor)
if [ -r "${GOV_FILES[0]}" ]; then
  CUR="$(cat "${GOV_FILES[0]}")"
  if [ "$CUR" = "performance" ]; then
    echo "CPU governor already 'performance'."
  else
    echo "CPU governor is '$CUR'; switching to 'performance' for the jitter source..."
    if echo performance | sudo -n tee "${GOV_FILES[@]}" >/dev/null 2>&1 \
       || pkexec sh -c 'for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > "$f"; done'; then
      echo "CPU governor now '$(cat "${GOV_FILES[0]}")'."
    else
      echo "Could not change the governor (password cancelled?). The demo still runs."
    fi
  fi
fi
echo

# 3. Start the demo server here, so its live log appears in this terminal.
EXTRA=()
if [ -n "${EA_BIN:-}" ]; then EXTRA+=(--ea-bin "$EA_BIN"); fi
python3 "$DIR/app.py" --no-browser --port "$PORT" "${EXTRA[@]}" &
SERVER_PID=$!
cleanup() {
  kill "$SERVER_PID" 2>/dev/null
  wait "$SERVER_PID" 2>/dev/null
  echo
  echo "Demo stopped. Camera and microphone released."
  if [ -n "${TRNG_IN_TERMINAL:-}" ]; then sleep 3; fi
}
trap cleanup EXIT

for _ in $(seq 1 60); do
  if (exec 3<>"/dev/tcp/127.0.0.1/${PORT}") 2>/dev/null; then break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "The demo server stopped while starting. See the messages above."
    read -r -p "Press Enter to close." _
    exit 1
  fi
  sleep 0.5
done

# 4. Open Chromium as a standalone app window on the right. Its own profile folder makes it a
#    separate process, so this script waits for the window to close and then stops the server.
BROWSER=""
for b in chromium-browser chromium; do
  if command -v "$b" >/dev/null 2>&1; then BROWSER="$b"; break; fi
done

if [ -n "$BROWSER" ]; then
  FLAGS=(--user-data-dir="$HOME/.cache/trng-demo-window" --no-first-run --noerrdialogs
         --disable-session-crashed-bubble --password-store=basic --disable-features=Translate)
  if [ "$HAVE_X" = 1 ]; then FLAGS+=(--ozone-platform=x11); fi
  if [ "$MODE" = "--kiosk" ]; then
    "$BROWSER" "${FLAGS[@]}" --kiosk "$URL" >/dev/null 2>&1
  else
    # Right-hand part of the screen, leaving the terminal visible on the left.
    if [ "$LEFT" -gt 0 ]; then
      FLAGS+=(--window-position="$LEFT,0" --window-size="$(( SW - LEFT )),$(( SH - 40 ))")
    else
      FLAGS+=(--start-maximized)
    fi
    "$BROWSER" "${FLAGS[@]}" --app="$URL" >/dev/null 2>&1
  fi
else
  echo "Chromium was not found. Open $URL in any browser; press Ctrl+C here to stop the demo."
  wait "$SERVER_PID"
fi
