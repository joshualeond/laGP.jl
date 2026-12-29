#!/bin/bash
# look.sh SCENE SHEET.png FRAME...     Renders single frames of a built scene onto one sheet, two across.
set -euo pipefail
s=$1; sheet=$2; shift 2; dir=$(mktemp -d); in=(); n=0
for f in "$@"; do ${BA:-ba} render.frame --session "hubble-$s" --frame "$f" --bloom true --path "$dir/$n.png" >/dev/null; n=$((n + 1)); done
ffmpeg -v error -y -i "$dir/%d.png" -vf "scale=960:-1,tile=2x$(((n + 1) / 2))" -frames:v 1 "$sheet"
rm -r "$dir"
