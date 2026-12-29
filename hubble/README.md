# How a Gaussian process learns Hubble's drag

A one-minute film ([`hubble-drag.mp4`](hubble-drag.mp4)) explaining the satellite drag example in [`../blood`](../blood/README.md). [Baku](https://anoma.ly) renders everything solid; [Bloodshot](https://github.com/anomalyco/bloodshot) joins the shots and draws the words and charts.

| Shot | Shows |
|---|---|
| `orbit` | Hubble in thin gas, and why drag matters |
| `wind` | Turning it changes its drag; then a GP learns that curve from nine simulator runs, each placed where it is least sure |
| `land` | 3,000 of the million real runs; six local predictions with the 50 runs each one used; the surface laGP draws |
| `orbit`, later part | How well it did on 10,000 runs it had never seen |

## Making it

```sh
(cd ../blood && blood build lagp.tools.hubble.main --opt 3 -o bin/hubble && ./bin/hubble data/satdrag ../hubble/data/story.json)
./shots.sh              # Baku: about 8 minutes for all three; or name the ones that changed
./render.sh new.mp4     # Bloodshot: words, chart, timing; about 30 seconds, 120 MB
ffmpeg -i new.mp4 -c:v libx264 -crf 21 -pix_fmt yuv420p hubble-drag.mp4   # 29 MB
```

The first line needs the drag data, as described in `../blood/README.md`. `engine/` is a Bloodshot checkout (commit `fa47898`) and is not kept in git, nor are `footage/` and the `.blend` files. `./look.sh wind sheet.png 40 300` renders single frames of a scene opened with `./build.sh wind`.

| Path | Holds |
|---|---|
| `../blood/tools/hubble.blood` | Works out every number in the film: `data/story.json` |
| `scenes/kit.js` | The telescope, the gas and how it bounces, materials, keys |
| `scenes/*.js` | The three scenes. `wind` and `land` also write `data/*.json`, which keep the chart and labels in step |
| `film/hubble.blood` | Cuts, captions, chart |

A bounce that Baku drops shows up as an orange molecule hanging still: Blender merges keys closer together than about 0.01 of a frame, so `keys` in `kit.js` needs them further apart.

## What is real and what is not

- **Real:** the drag curve, the runs in `land`, which 50 runs each prediction used, the surface, and the scores. All come from Gramacy's data and the Blood port of laGP.
- **Stand-ins:** the simulator was not run for this. The nine "runs" in `wind` are read off the model fitted to 990,000 runs, over tilts of ±75°; beyond that drag climbs too steeply for nine runs to learn.
- **Illustration:** the gas. Molecules hit the model telescope one by one, half bouncing like a mirror and half at random, but they are not the simulator's.
- The small GP keeps fixed settings, found beforehand from 16 points on the same curve. With 6 to 8 runs its band is too narrow in places: the thin line leaves it.
- **Which way is up:** neither the paper nor the book says how yaw, pitch and panel angle are defined. The telescope stands the way that best explains the data out of every arrangement of its axes: tube upright and side-on to the wind at yaw 0, pitch 0, with 12 m panels face-on at panel angle 0.
- **An oddity in the data:** drag coefficients are force divided by frontal area, and the data fits best if that area was measured with yaw and pitch applied in the other order (78% of the variation explained in runs held back, against 57% if both match). This is an inference, not something the authors state. The two agree at yaw 0, which is why the film's curve is drawn there; elsewhere, part of the surface's shape may come from it.
