#!/bin/bash
# render.sh OUT.mp4 [bloodshot options]     Joins Baku's shots and draws the words and charts.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?usage: render.sh OUT.mp4 [bloodshot options]}; shift
[ ! -e "$out" ] || { echo "render.sh: $out already exists; choose another name or remove it" >&2; exit 1; }
out=$(cd "$(dirname "$out")" && pwd)/$(basename "$out")
[ -d "$here/engine" ] || { echo "render.sh: put a Bloodshot checkout at $here/engine" >&2; exit 1; }
cd "$here/engine"
bin=target/hubble
if [ ! -x "$bin" ] || [ ../film/hubble.blood -nt "$bin" ]; then
  cp ../film/hubble.blood src/examples/flagship/
  ./scripts/bloodshot build hubble >&2
fi
# This Bloodshot crashes on footage under motion blur, and Baku's frames have none to match.
exec "$bin" --set home="$here" --shutter-samples 1 --no-verify --no-audio "$@" -o "$out"
