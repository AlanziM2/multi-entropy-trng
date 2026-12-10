#!/usr/bin/env bash
# Export every printable part in source/ to stl/<part>.stl.
# Needs OpenSCAD. If it is not on the PATH, point OPENSCAD at it, for example:
#   OPENSCAD="/c/Program Files/OpenSCAD/openscad.com" bash source/export.sh
set -euo pipefail
cd "$(dirname "$0")/.."
OPENSCAD=${OPENSCAD:-openscad}
mkdir -p stl
for f in source/*.scad; do
  name=$(basename "$f" .scad)
  case "$name" in params|common|assembly|overlap_check) continue ;; esac
  echo "exporting $name"
  "$OPENSCAD" -q -o "stl/$name.stl" "$f"
done
echo "Done. Parts are in stl/."
