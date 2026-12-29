// Shot 2: the telescope turns in the wind, then visits the nine settings the small GP asks about.
// Writes its pitch on every frame to data/wind.json, which the film reads.
import { setup, camera, fly, sun, hubble, gas, keys, ease, DEG } from './kit.js';
const story = JSON.parse(fs.read('data/story.json'));
const FRAMES = 840, LANDS = [420, 480, 530, 575, 615, 650, 683, 714, 745];
setup(FRAMES);
const stops = [[1, 0], [75, 0], [135, -75], [150, -75], [345, 75], [375, 75]];
story.steps.forEach((s, i) => { stops.push([Math.max(LANDS[i] - 34, stops.at(-1)[0]), stops.at(-1)[1]], [LANDS[i] - 6, s.pitch - 75]); });
stops.push([FRAMES, stops.at(-1)[1]]);
const pitch = (f) => {
  let i = 0;
  while (i + 2 < stops.length && f >= stops[i + 1][0]) i++;
  const [a, p] = stops[i], [b, q] = stops[i + 1], t = b > a ? (f - a) / (b - a) : 1;
  // The long sweep runs at an even rate so the curve is drawn evenly.
  return p + (q - p) * (a === 150 ? Math.min(1, Math.max(0, t)) : ease(t));
};
const all = Array.from({ length: FRAMES }, (_, i) => pitch(i + 1));
const tube = hubble();
keys(tube, 'rotation_euler', all.map((p, i) => [i + 1, [0, p * DEG, 0]]));
const count = gas(520, FRAMES, (f) => [0, pitch(f) * DEG, 0]);
const cam = camera(42);
fly(cam, FRAMES, (f) => {
  // Seen from upwind and a little above, with the telescope left of centre to leave room for the chart.
  const a = (-128 + 14 * ease(f / FRAMES)) * DEG, r = 45, aside = 7.6;
  const right = [-Math.sin(a) * aside, Math.cos(a) * aside, 0];
  return [[r * Math.cos(a) + right[0], r * Math.sin(a) + right[1], 10], [right[0], right[1], 0]];
});
sun('Key', [0.25, 0.8, -0.55], 4.5, '#fff1dc', 0.03);
sun('Fill', [0.9, 0.2, 0.1], 1.6, '#86aaff', 0.5);
sun('Rim', [-0.6, -0.8, -0.4], 3.0, '#9fc4ff', 0.1);
fs.write('data/wind.json', JSON.stringify({ frames: FRAMES, lands: LANDS, pitch: all }));
return count;
