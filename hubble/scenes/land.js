// Shot 4: drag over every yaw and pitch. The curve from shot 2, then 3,000 real runs, then six local predictions with
// the 50 runs each one used (the first slowly, a step at a time), then the surface laGP draws. Yaw runs along X, pitch along Y, drag up.
import { setup, camera, fly, sun, keys, mesh, map, join, ball, wire, box, lathe, light, solid, lin, ease, clamp, DEG } from './kit.js';
const story = JSON.parse(fs.read('data/story.json'));
const FRAMES = 960, LINE = 60, RAIN = 120, VISITS = [285, 600, 632, 660, 686, 710], SWEEP = [750, 850];
// The first visit: when its 50 runs light up, and when its GP is fitted.
const PICK = 385, FIT = 497;
setup(FRAMES, { sky: '#04060c', glow: '#0a1322' });
const X = (yaw) => yaw / 180 * 8, Y = (pitch) => pitch / 90 * 4, Z = (cd) => (cd - 1.5) * 1.35;
const hide = (ob, from, to = 1e6) => {
  keys(ob, 'hide_render', to < FRAMES ? [[1, 1], [from, 0], [to, 1]] : [[1, 1], [from, 0]], 'CONSTANT');
};

// Floor and frame.
const grid = light('Grid', '#4a6a99', 0.55);
const bars = [];
for (let y = -180; y <= 180; y += 45) bars.push(box([X(y), 0, 0], [0.008, 4, 0.004]));
for (let p = -90; p <= 90; p += 45) bars.push(box([0, Y(p), 0], [8, 0.008, 0.004]));
mesh('Grid', join(...bars), grid, { shadow: false });

// The curve the small GP learned: yaw zero.
const gold = light('Slice', '#ffd166', 2.6);
for (let k = 0; k < 30; k++) {
  const part = story.curve.slice(k * 5, k * 5 + 6).map((cd, i) => [0, Y(k * 5 + i - 75), Z(cd) + 0.02]);
  hide(mesh('Slice', wire(part, 0.035), gold, { shadow: false }), 8 + k * 1.4);
}

// Real runs, falling into place in 40 waves.
const blue = light('Run', '#7cc4ff', 1.5), one = ball(0.034, 8);
const waves = Array.from({ length: 40 }, () => []);
story.dots.forEach((d, i) => waves[i % 40].push(map(one, ([x, y, z]) => [x + X(d.yaw), y + Y(d.pitch), z + Z(d.cd)])));
waves.forEach((g, i) => {
  const ob = mesh('Runs', join(...g), blue, { shadow: false }), f = RAIN + i * 2.4;
  keys(ob, 'location', Array.from({ length: 23 }, (_, j) => [f + j, [0, 0, 9 * (1 - (j / 22)) ** 3]]));
  hide(ob, f);
});

// While the local fits run, everything they ignore goes dark.
for (const [mat, bright, dim] of [[blue, 1.5, 0.16], [gold, 2.6, 0.2]]) {
  const s = mat.node_tree.nodes.find((n) => n.type === 'EMISSION').inputs.get('Strength');
  for (const [f, v] of [[PICK, bright], [PICK + 14, dim], [SWEEP[0] - 14, dim], [SWEEP[0] + 10, bright]]) { s.default_value = v; s.keyframe_insert('default_value', { frame: f }); }
}

// Each visit: a query, and the 50 runs its own small GP is built from.
const near = light('Near', '#ffb03a', 4), ask = light('Ask', '#ffffff', 4), big = ball(0.055, 8);
const at = (yaw, pitch) => {
  const u = clamp((yaw + 180) / 360 * (story.wide - 1), 0, story.wide - 1.001), v = clamp((pitch + 90) / 180 * (story.tall - 1), 0, story.tall - 1.001);
  const i = Math.floor(u), j = Math.floor(v), a = u - i, b = v - j, s = (p, q) => story.surface[q * story.wide + p];
  return (s(i, j) * (1 - a) + s(i + 1, j) * a) * (1 - b) + (s(i, j + 1) * (1 - a) + s(i + 1, j + 1) * a) * b;
};
const ramp = [['#2a3f9e', 0], ['#1f7fb8', 0.22], ['#2bb8a6', 0.42], ['#8fd66a', 0.62], ['#ffe08a', 1]];
const patchMat = light('Patch', '#ffb03a', 1.1, 0.4);
story.visits.forEach((v, i) => {
  const from = VISITS[i], to = i + 1 < VISITS.length ? VISITS[i + 1] : SWEEP[0] + 8, pick = i ? from + 5 : PICK, fit = i ? from + 13 : FIT;
  hide(mesh('Used', join(...v.used.map((d) => map(big, ([x, y, z]) => [x + X(d.yaw), y + Y(d.pitch), z + Z(d.cd)]))), near, { shadow: false }), pick, to);
  const q = [X(v.at.yaw), Y(v.at.pitch), Z(v.at.cd)];
  hide(mesh('Pin', join(box([q[0], q[1], q[2] / 2 + 1.6], [0.012, 0.012, q[2] / 2 + 1.6])), ask, { shadow: false }), from, fit);
  // The local GP's patch of surface, and the prediction on it. Both stay.
  const wx = Math.max(...v.used.map((d) => Math.abs(d.yaw - v.at.yaw))), wy = Math.max(...v.used.map((d) => Math.abs(d.pitch - v.at.pitch)));
  const disc = lathe(Array.from({ length: 9 }, (_, k) => [k / 8, 0]), 48);
  hide(mesh('Patch', map(disc, ([a, b]) => [X(v.at.yaw + a * wx), Y(v.at.pitch + b * wy), Z(at(v.at.yaw + a * wx, v.at.pitch + b * wy)) + 0.01]), patchMat, { shadow: false }), fit, SWEEP[1]);
  hide(mesh('Prediction', map(ball(0.1, 16), ([x, y, z]) => [x + q[0], y + q[1], z + q[2]]), ask, { shadow: false }), fit);
});

// The surface, uncovered along yaw by a keyed threshold.
const verts = [], faces = [];
for (let j = 0; j < story.tall; j++) for (let i = 0; i < story.wide; i++) verts.push([-8 + 16 * i / (story.wide - 1), -4 + 8 * j / (story.tall - 1), Z(story.surface[j * story.wide + i])]);
for (let j = 0; j + 1 < story.tall; j++) for (let i = 0; i + 1 < story.wide; i++) { const a = j * story.wide + i; faces.push([a, a + 1, a + story.wide + 1, a + story.wide]); }
const skin = D.materials.new('Surface'); skin.use_nodes = true;
{
  const nt = skin.node_tree; nt.nodes.clear();
  const N = (t) => nt.nodes.new('ShaderNode' + t), L = (a, b) => nt.links.new(a, b);
  const out = N('OutputMaterial'), b = N('BsdfPrincipled'), tr = N('BsdfTransparent'), mix = N('MixShader');
  const tc = N('TexCoord'), sep = N('SeparateXYZ'), range = N('MapRange'), col = N('ValToRGB'), less = N('Math'), edge = N('Value');
  L(tc.outputs.get('Object'), sep.inputs[0]); L(sep.outputs.get('Z'), range.inputs.get('Value'));
  range.inputs.get('From Min').default_value = Z(1.8); range.inputs.get('From Max').default_value = Z(4.4);
  const e = col.color_ramp.elements;
  e[0].color = lin(ramp[0][0]); e[1].color = lin(ramp.at(-1)[0]);
  for (const [hex, p] of ramp.slice(1, -1)) e.new(p).color = lin(hex);
  L(range.outputs[0], col.inputs[0]); L(col.outputs[0], b.inputs.get('Base Color'));
  b.inputs.get('Roughness').default_value = 0.45;
  L(col.outputs[0], b.inputs.get('Emission Color')); b.inputs.get('Emission Strength').default_value = 0.18;
  less.operation = 'LESS_THAN'; L(sep.outputs.get('X'), less.inputs[0]); L(edge.outputs[0], less.inputs[1]);
  L(less.outputs[0], mix.inputs[0]); L(tr.outputs[0], mix.inputs[1]); L(b.outputs[0], mix.inputs[2]); L(mix.outputs[0], out.inputs[0]);
  edge.outputs[0].default_value = -8.5;
  edge.outputs[0].keyframe_insert('default_value', { frame: SWEEP[0] });
  edge.outputs[0].default_value = 8.5;
  edge.outputs[0].keyframe_insert('default_value', { frame: SWEEP[1] });
}
hide(mesh('Surface', { verts, faces }, skin, { smooth: true }), SWEEP[0]);

const cam = camera(40);
const path = (f) => {
  // Starts looking straight along yaw at the curve, as on the chart, then swings round and up.
  const t = ease((f - LINE) / 90), u = f / FRAMES;
  // Leans in on each local fit in turn, then back out for the surface.
  const a = (-62 * t - 26 * t * u) * DEG, lean = ease((f - 262) / 40) * (1 - ease((f - 736) / 60));
  const r = (17 + 5.5 * t) * (1 - 0.5 * lean), h = (1.6 + 8.6 * t) * (1 - 0.42 * lean);
  let spot = story.visits[0].at;
  VISITS.forEach((v, i) => {
    if (!i) return;
    const w = ease((f - v + 12) / 24), to = story.visits[i].at;
    spot = { yaw: spot.yaw + (to.yaw - spot.yaw) * w, pitch: spot.pitch + (to.pitch - spot.pitch) * w };
  });
  const c = [X(spot.yaw) * lean, Y(spot.pitch) * lean, (1.5 - 0.6 * t) * (1 - lean) + 1.3 * lean];
  return [[c[0] + r * Math.cos(a), c[1] + r * Math.sin(a), h], c];
};
fly(cam, FRAMES, path);
// Where the axis labels belong on every frame, as shares of the picture's width and height.
const pins = [[0, -4.7, 0], [8.7, 0, 0], [0, 0, Z(3.31) + 0.5], [X(story.visits[0].at.yaw), Y(story.visits[0].at.pitch), Z(story.visits[0].at.cd)]];
fs.write('data/land.json', JSON.stringify({ frames: FRAMES, pins: Array.from({ length: FRAMES }, (_, i) => {
  const [e, t] = path(i + 1), sub = (p, q) => p.map((v, k) => v - q[k]), dot = (p, q) => p.reduce((n, v, k) => n + v * q[k], 0);
  const w = sub(t, e), l = Math.hypot(...w), d = w.map((v) => v / l), m = Math.hypot(d[0], d[1]), right = [d[1] / m, -d[0] / m, 0];
  const up = [right[1] * d[2], -right[0] * d[2], right[0] * d[1] - right[1] * d[0]];
  return pins.map((p) => { const v = sub(p, e), k = 40 / 36 / dot(v, d); return [0.5 + k * dot(v, right), 0.5 - k * dot(v, up) * 16 / 9]; }).flat();
}) }));
sun('Key', [0.6, 0.35, -0.7], 3.2, '#fff1dc', 0.05);
sun('Fill', [-0.7, 0.5, -0.4], 1.2, '#86aaff', 0.5);
