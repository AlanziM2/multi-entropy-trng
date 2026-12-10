#!/usr/bin/env bash
# Add a "TRNG Demo" icon to the Raspberry Pi menu and desktop. Run once:  ./install_launcher.sh
set -eu
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
chmod +x "$DIR/launch_demo.sh"

ENTRY="[Desktop Entry]
Type=Application
Name=TRNG Demo
Comment=Multi-entropy true random number generator demo
Exec=\"$DIR/launch_demo.sh\"
Path=$DIR
Icon=$DIR/icon.svg
Terminal=false
Categories=Education;Science;"

mkdir -p "$HOME/.local/share/applications"
printf '%s\n' "$ENTRY" > "$HOME/.local/share/applications/trng-demo.desktop"
chmod +x "$HOME/.local/share/applications/trng-demo.desktop"

if [ -d "$HOME/Desktop" ]; then
  printf '%s\n' "$ENTRY" > "$HOME/Desktop/trng-demo.desktop"
  chmod +x "$HOME/Desktop/trng-demo.desktop"
  # Mark it trusted so the desktop runs it without asking first (ignored if unsupported).
  gio set "$HOME/Desktop/trng-demo.desktop" metadata::trusted true 2>/dev/null || true
fi

echo "Installed. Open 'TRNG Demo' from the desktop or the applications menu."
