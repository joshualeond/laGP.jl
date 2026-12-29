#!/bin/bash
# shots.sh [orbit] [wind] [land]     Builds the scenes and renders them to lossless footage/ (default: all three).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); cd "$here"
[ $# -gt 0 ] || set -- orbit wind land
mkdir -p footage
for s in "$@"; do
  [ -f "scenes/$s.js" ] || { echo "shots.sh: unknown shot: $s" >&2; exit 2; }
  dir=$(mktemp -d)
  ./build.sh "$s" >/dev/null
  "${BA:-ba}" render.sequence --session "hubble-$s" --out_dir "$dir" --bloom true --chunk_size 40 >/dev/null
  # Lossless RGB, so Bloodshot sees exactly Blender's pixels.
  ffmpeg -v error -y -framerate 30 -i "$dir/frame_%04d.png" -c:v libx264rgb -preset veryfast -crf 0 -pix_fmt rgb24 "footage/$s.mov"
  rm -r "$dir"
  "${BA:-ba}" session.shutdown --session "hubble-$s" >/dev/null
done
