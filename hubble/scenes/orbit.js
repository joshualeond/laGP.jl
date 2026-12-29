// Shots 1 and 5: the telescope over the Earth, in the thin gas it flies through. The film uses the first part to open
// and the last to close. Sizes are for the eye: the Earth is far smaller here than it should be for a 13 m telescope.
import { setup, camera, fly, sun, hubble, gas, keys, mesh, map, ball, lathe, light, lin, empty, ease, DEG } from './kit.js';
const FRAMES = 540;
setup(FRAMES, { sky: '#010205', glow: '#02040a' });
const tube = hubble();
const pose = (f) => [0.12, (24 - 12 * f / FRAMES) * DEG, 0.25 + 0.1 * f / FRAMES];
keys(tube, 'rotation_euler', Array.from({ length: FRAMES }, (_, i) => [i + 1, pose(i + 1)]));
gas(170, FRAMES, pose, { half: [12, 9], reach: 26, size: 0.032, speed: 0.6 });

// The Earth, seen from 540 km up: at radius R the eye is 0.085 R above the ground.
const R = 700, H = 0.085 * R;
const earth = D.materials.new('Earth'); earth.use_nodes = true;
{
  const nt = earth.node_tree; nt.nodes.clear();
  const N = (t) => nt.nodes.new('ShaderNode' + t), L = (a, b) => nt.links.new(a, b);
  const out = N('OutputMaterial'), b = N('Emission'), tc = N('TexCoord'), img = N('TexImage'), eq = N('MapRange');
  const no = N('TexNoise'), ramp = N('ValToRGB'), mix = N('Mix');
  img.projection = 'SPHERE'; img.image = D.images.load(params.here + '/scenes/earth_map.png');
  L(tc.outputs.get('Object'), img.inputs[0]); L(tc.outputs.get('Object'), no.inputs.get('Vector'));
  no.inputs.get('Scale').default_value = 0.02; no.inputs.get('Detail').default_value = 12; no.inputs.get('Roughness').default_value = 0.62; no.inputs.get('Distortion').default_value = 0.7;
  L(no.outputs[0], ramp.inputs[0]);
  ramp.color_ramp.elements[0].position = 0.5; ramp.color_ramp.elements[1].position = 0.68;
  mix.data_type = 'RGBA';
  L(ramp.outputs[0], mix.inputs.get('Factor')); L(img.outputs[0], mix.inputs.get('A')); mix.inputs.get('B').default_value = lin('#f4f7fb');
  // Lit from within, since the telescope would cast a shadow the size of a country on this small Earth.
  L(mix.outputs.get('Result'), b.inputs[0]); b.inputs[1].default_value = 0.55;
  L(b.outputs[0], out.inputs.get('Surface')); nt.nodes.remove(eq);
}
const at = [0, 0, -R - H];
const globe = mesh('Earth', ball(R, 256), earth, { at, smooth: true });
keys(globe, 'rotation_euler', [[1, [70 * DEG, 0.3, 1.2]], [FRAMES, [70 * DEG, 0.3 + 0.035, 1.2]]]);
// The air: a thin bright rim, stronger where the line of sight grazes it.
const air = D.materials.new('Air'); air.use_nodes = true;
{
  const nt = air.node_tree; nt.nodes.clear();
  const N = (t) => nt.nodes.new('ShaderNode' + t), L = (a, b) => nt.links.new(a, b);
  const out = N('OutputMaterial'), em = N('Emission'), tr = N('BsdfTransparent'), mix = N('MixShader'), lw = N('LayerWeight'), ramp = N('ValToRGB');
  em.inputs[0].default_value = lin('#4f9dff'); em.inputs[1].default_value = 1.5;
  lw.inputs[0].default_value = 0.5; L(lw.outputs.get('Facing'), ramp.inputs[0]);
  const e = ramp.color_ramp.elements;
  e[0].position = 0.55; e[0].color = [0, 0, 0, 1]; e[1].position = 0.86; e[1].color = [0.6, 0.6, 0.6, 1]; e.new(1).color = [0, 0, 0, 1];
  L(ramp.outputs[0], mix.inputs[0]); L(tr.outputs[0], mix.inputs[1]); L(em.outputs[0], mix.inputs[2]); L(mix.outputs[0], out.inputs[0]);
  air.surface_render_method = 'BLENDED'; air.use_backface_culling = true;
}
mesh('Air', ball(R * 1.012, 256), air, { at, smooth: true, shadow: false });
{
  let k = 11; const rnd = () => (k = (k * 48271) % 2147483647) / 2147483647, verts = [], faces = [];
  for (let i = 0; i < 900; i++) {
    const z = 2 * rnd() - 1, a = 2 * Math.PI * rnd(), r = Math.sqrt(1 - z * z), s = 0.9 + 2.2 * rnd() ** 4;
    const c = [r * Math.cos(a) * 2400, r * Math.sin(a) * 2400, z * 2400], g = ball(s, 6), o = verts.length;
    for (const v of g.verts) verts.push([v[0] + c[0], v[1] + c[1], v[2] + c[2]]);
    for (const f of g.faces) faces.push(f.map((j) => j + o));
  }
  mesh('Stars', { verts, faces }, light('Star', '#dfe8ff', 1.6), { shadow: false });
}
const cam = camera(35);
fly(cam, FRAMES, (f) => {
  const t = f / FRAMES, a = (-118 + 34 * t) * DEG, r = 45 - 6 * t;
  return [[r * Math.cos(a), r * Math.sin(a), 8 - 3 * t], [Math.cos(a + Math.PI / 2) * 7, Math.sin(a + Math.PI / 2) * 7, -2.4]];
});
sun('Sun', [0.55, 0.75, -0.5], 5, '#fff3e0', 0.01);
sun('Earthshine', [0, 0.2, 1], 0.8, '#6fa4ff', 1);
