#!/bin/bash
# build.sh SCENE     Builds scenes/SCENE.js in Baku and saves scenes/SCENE.blend, replacing the last one.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); cd "$here"
s=$1; ba=${BA:-ba}
"$ba" session.shutdown --session "hubble-$s" >/dev/null 2>&1 || true
"$ba" session.reset --session "hubble-$s" >/dev/null
"$ba" script.run --session "hubble-$s" --root "$here" --module_paths "[\"$here/scenes\"]" --path "$here/scenes/$s.js" --params "{\"here\":\"$here\"}"
rm -f "scenes/$s.blend"
"$ba" session.save --session "hubble-$s" --path "$here/scenes/$s.blend" >/dev/null
