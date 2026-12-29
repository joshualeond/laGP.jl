// Shared by the three scenes: materials, meshes, keys, the telescope, and the gas that hits it.
// The telescope stands as the simulator's data implies: tube along Z, panel booms along Y, wind along +X.
export const DEG = Math.PI / 180;
export const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
export const ease = (t) => { t = clamp(t, 0, 1); return t * t * t * (t * (6 * t - 15) + 10); };

export function lin(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [16, 8, 0].map((s) => {
    const v = ((n >> s) & 255) / 255;
    return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
  }).concat(1);
}

// ---------------------------------------------------------------- scene
export function setup(frames, { sky = '#05070d', glow = '#0b1424', samples = 16 } = {}) {
  const sc = C.scene;
  for (const ob of [...D.objects]) D.objects.remove(ob);
  sc.render.engine = 'BLENDER_EEVEE';
  sc.render.resolution_x = 1920; sc.render.resolution_y = 1080; sc.render.resolution_percentage = 100;
  sc.render.fps = 30; sc.frame_start = 1; sc.frame_end = frames;
  sc.eevee.taa_render_samples = samples;
  sc.view_settings.view_transform = 'AgX';
  const world = D.worlds.new('Sky'); world.use_nodes = true; sc.world = world;
  const nt = world.node_tree; nt.nodes.clear();
  const bg = nt.nodes.new('ShaderNodeBackground'), out = nt.nodes.new('ShaderNodeOutputWorld');
  const tc = nt.nodes.new('ShaderNodeTexCoord'), sep = nt.nodes.new('ShaderNodeSeparateXYZ'), ramp = nt.nodes.new('ShaderNodeValToRGB');
  nt.links.new(tc.outputs.get('Window'), sep.inputs[0]);
  nt.links.new(sep.outputs.get('Y'), ramp.inputs[0]);
  ramp.color_ramp.elements[0].color = lin(glow); ramp.color_ramp.elements[1].color = lin(sky);
  nt.links.new(ramp.outputs[0], bg.inputs[0]); nt.links.new(bg.outputs[0], out.inputs[0]);
  return sc;
}

export function add(ob, opts = {}) {
  C.scene.collection.objects.link(ob);
  if (opts.parent) ob.parent = opts.parent;
  if (opts.at) ob.location = opts.at;
  if (opts.turn) ob.rotation_euler = opts.turn;
  if (opts.shadow === false) ob.visible_shadow = false;
  return ob;
}
export function mesh(name, g, mat, opts = {}) {
  const me = D.meshes.new(name);
  me.from_pydata(g.verts, [], g.faces); me.update();
  if (opts.smooth) me.shade_smooth();
  if (mat) me.materials.append(mat);
  return add(D.objects.new(name, me), opts);
}
export const empty = (name, opts) => add(D.objects.new(name, null), opts);

export function camera(lens = 40) {
  const cam = add(D.objects.new('Camera', D.cameras.new('Camera')));
  cam.data.lens = lens; cam.data.clip_end = 5000; C.scene.camera = cam;
  return cam;
}
/** Keys the camera on every frame of 1..frames: `f` gives [eye, target]. */
export function fly(cam, frames, f) {
  const loc = [], rot = [];
  let last = 0;
  for (let i = 1; i <= frames; i++) {
    const [e, t] = f(i), d = [t[0] - e[0], t[1] - e[1], t[2] - e[2]];
    let yaw = Math.atan2(-d[0], d[1]);
    while (yaw - last > Math.PI) yaw -= 2 * Math.PI;
    while (yaw - last < -Math.PI) yaw += 2 * Math.PI;
    last = yaw;
    loc.push([i, e]); rot.push([i, [Math.PI / 2 + Math.atan2(d[2], Math.hypot(d[0], d[1])), 0, yaw]]);
  }
  keys(cam, 'location', loc); keys(cam, 'rotation_euler', rot);
}
/** Sunlight travelling along `dir`. */
export function sun(name, dir, strength, color, angle = 0.02) {
  const l = D.lights.new(name, 'SUN'); l.energy = strength; l.color = lin(color).slice(0, 3); l.angle = angle;
  const ob = add(D.objects.new(name, l));
  ob.rotation_euler = [Math.acos(clamp(-dir[2] / Math.hypot(...dir), -1, 1)), 0, Math.atan2(-dir[0], dir[1])];
  return ob;
}

// ---------------------------------------------------------------- keys
/**
 * Keys a vector or number property from [[frame, value, hold]...]; a key marked `hold` jumps to the next instead of gliding.
 * Keep keys 0.05 of a frame apart or more: Blender silently merges closer ones.
 */
export function keys(id, path, list, mode = 'LINEAR') {
  if (!id.animation_data) id.animation_data_create();
  const ad = id.animation_data;
  if (!ad.action) ad.action = D.actions.new(id.name + ' keys');
  const wide = Array.isArray(list[0][1]) ? list[0][1].length : 0;
  for (let c = 0; c < Math.max(1, wide); c++) {
    const fc = ad.action.fcurve_ensure_for_datablock(id, path, { index: c });
    fc.keyframe_points.add(list.length);
    const co = [];
    for (const [f, v] of list) co.push(f, wide ? v[c] : v);
    fc.keyframe_points.foreach_set('co', co);
    [...fc.keyframe_points].forEach((k, i) => { k.interpolation = list[i][2] ? 'CONSTANT' : mode; });
    fc.update();
  }
}

// ---------------------------------------------------------------- meshes
export function join(...gs) {
  const verts = [], faces = [];
  for (const g of gs) { const o = verts.length; for (const v of g.verts) verts.push(v); for (const f of g.faces) faces.push(f.map((i) => i + o)); }
  return { verts, faces };
}
export const map = (g, f) => ({ verts: g.verts.map(f), faces: g.faces });
/** A surface of revolution about Z through [radius, z] points. */
export function lathe(profile, n = 64) {
  const verts = [], faces = [];
  for (const [r, z] of profile) for (let i = 0; i < n; i++) { const a = 2 * Math.PI * i / n; verts.push([r * Math.cos(a), r * Math.sin(a), z]); }
  for (let p = 0; p + 1 < profile.length; p++) for (let i = 0; i < n; i++) { const j = (i + 1) % n; faces.push([p * n + i, p * n + j, (p + 1) * n + j, (p + 1) * n + i]); }
  return { verts, faces };
}
export function box([x, y, z], [a, b, c]) {
  const verts = [];
  for (const k of [-1, 1]) for (const j of [-1, 1]) for (const i of [-1, 1]) verts.push([x + i * a, y + j * b, z + k * c]);
  return { verts, faces: [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]] };
}
export function rod(p, q, r, n = 10) {
  const d = [0, 1, 2].map((i) => q[i] - p[i]), l = Math.hypot(...d), w = d.map((v) => v / l);
  const u0 = Math.abs(w[2]) < 0.9 ? [w[1], -w[0], 0] : [0, w[2], -w[1]], m = Math.hypot(...u0), u = u0.map((v) => v / m);
  const v = [w[1] * u[2] - w[2] * u[1], w[2] * u[0] - w[0] * u[2], w[0] * u[1] - w[1] * u[0]];
  return map(lathe([[0, 0], [r, 0], [r, l], [0, l]], n), ([a, b, c]) => [0, 1, 2].map((i) => p[i] + a * u[i] + b * v[i] + c * w[i]));
}
export function ball(r, n = 12) {
  const p = [];
  for (let i = 0; i <= n / 2; i++) { const a = Math.PI * i / (n / 2); p.push([r * Math.sin(a), -r * Math.cos(a)]); }
  return lathe(p, n);
}
/** A tube of radius r along points. */
export function wire(points, r) {
  return join(...points.slice(1).map((q, i) => rod(points[i], q, r, 8)));
}

// ---------------------------------------------------------------- materials
export function solid(name, color, { metal = 0, rough = 0.5, bump = 0, scale = 6, glow = 0 } = {}) {
  const mat = D.materials.new(name); mat.use_nodes = true;
  const nt = mat.node_tree; nt.nodes.clear();
  const out = nt.nodes.new('ShaderNodeOutputMaterial'), b = nt.nodes.new('ShaderNodeBsdfPrincipled');
  b.inputs.get('Base Color').default_value = lin(color);
  b.inputs.get('Metallic').default_value = metal; b.inputs.get('Roughness').default_value = rough;
  if (glow) { b.inputs.get('Emission Color').default_value = lin(color); b.inputs.get('Emission Strength').default_value = glow; }
  if (bump) {
    const tc = nt.nodes.new('ShaderNodeTexCoord'), no = nt.nodes.new('ShaderNodeTexNoise'), bu = nt.nodes.new('ShaderNodeBump');
    no.inputs.get('Scale').default_value = scale; no.inputs.get('Detail').default_value = 3;
    bu.inputs.get('Strength').default_value = bump; bu.inputs.get('Distance').default_value = 0.1;
    nt.links.new(tc.outputs.get('Object'), no.inputs.get('Vector'));
    nt.links.new(no.outputs[0], bu.inputs.get('Height')); nt.links.new(bu.outputs[0], b.inputs.get('Normal'));
  }
  nt.links.new(b.outputs[0], out.inputs.get('Surface'));
  return mat;
}
export function light(name, color, strength = 1, alpha = 1) {
  const mat = D.materials.new(name); mat.use_nodes = true;
  const nt = mat.node_tree; nt.nodes.clear();
  const out = nt.nodes.new('ShaderNodeOutputMaterial'), em = nt.nodes.new('ShaderNodeEmission');
  em.inputs.get('Color').default_value = lin(color); em.inputs.get('Strength').default_value = strength;
  let last = em.outputs[0];
  if (alpha < 1) {
    const tr = nt.nodes.new('ShaderNodeBsdfTransparent'), mix = nt.nodes.new('ShaderNodeMixShader');
    mix.inputs[0].default_value = alpha;
    nt.links.new(tr.outputs[0], mix.inputs[1]); nt.links.new(last, mix.inputs[2]); last = mix.outputs[0];
    mat.surface_render_method = 'BLENDED';
  }
  nt.links.new(last, out.inputs.get('Surface'));
  return mat;
}

// ---------------------------------------------------------------- the telescope, in metres
const AFT = 2.13, FORE = 1.53, LOW = -6.6, STEP = -3, HIGH = 6.6;
const WING = { y0: 2.6, y1: 5.2, z: 6.05 };

export function hubble() {
  const root = empty('Hubble');
  const p = { parent: root };
  const foil = solid('Foil', '#d5d9df', { metal: 0.9, rough: 0.34, bump: 0.35, scale: 2.2 });
  const band = solid('Band', '#8d949e', { metal: 0.9, rough: 0.4 });
  const dark = solid('Inside', '#08090b', { rough: 0.9 });
  const gold = solid('Array back', '#b98a3a', { metal: 0.5, rough: 0.45 });
  const cell = solid('Cells', '#16244f', { metal: 0.3, rough: 0.28 });
  const line = solid('Cell lines', '#c4a467', { metal: 0.8, rough: 0.4 });
  const rail = solid('Rails', '#e2b23c', { rough: 0.5 });
  mesh('Aft shroud', lathe([[0, LOW], [AFT - 0.15, LOW], [AFT, LOW + 0.15], [AFT, STEP - 0.25], [AFT - 0.2, STEP], [FORE, STEP]]), foil, { ...p, smooth: true });
  mesh('Fore shell', lathe([[FORE, STEP], [FORE, HIGH], [FORE - 0.08, HIGH]]), foil, { ...p, smooth: true });
  mesh('Barrel', lathe([[FORE - 0.08, HIGH], [FORE - 0.08, 2.5], [0, 2.5]]), dark, p);
  mesh('Bands', join(...[-6.2, -4.7, -3.3].map((z) => lathe([[AFT, z - 0.07], [AFT + 0.05, z - 0.07], [AFT + 0.05, z + 0.07], [AFT, z + 0.07]])),
    ...[-2.6, -1.1, 0.5, 2.1, 3.7, 5.2, 6.5].map((z) => lathe([[FORE, z - 0.06], [FORE + 0.05, z - 0.06], [FORE + 0.05, z + 0.06], [FORE, z + 0.06]]))), band, p);
  // The door over the open end, held back, facing the wind side's far edge.
  const door = empty('Door', { parent: root, at: [FORE, 0, HIGH], turn: [0, -115 * DEG, 0] });
  mesh('Door plate', map(lathe([[0, 0], [FORE, 0], [FORE, 0.08], [0, 0.08]]), ([x, y, z]) => [x - FORE, y, z]), foil, { parent: door });
  const rails = [];
  for (let k = 0; k < 6; k++) {
    const a = (k + 0.5) * Math.PI / 3, c = Math.cos(a), s = Math.sin(a);
    rails.push(rod([c * (FORE + 0.13), s * (FORE + 0.13), -2.4], [c * (FORE + 0.13), s * (FORE + 0.13), 1.9], 0.03));
    rails.push(rod([c * (AFT + 0.13), s * (AFT + 0.13), -6.1], [c * (AFT + 0.13), s * (AFT + 0.13), -3.4], 0.03));
  }
  mesh('Handrails', join(...rails), rail, p);
  for (const s of [-1, 1]) {
    mesh('Boom', rod([0, s * FORE, 0], [0, s * WING.y1, 0], 0.09), band, p);
    const mid = s * (WING.y0 + WING.y1) / 2, half = (WING.y1 - WING.y0) / 2;
    mesh('Array back', box([0.03, mid, 0], [0.02, half, WING.z]), gold, p);
    mesh('Array cells', box([-0.02, mid, 0], [0.02, half - 0.05, WING.z - 0.05]), cell, p);
    const lines = [];
    for (let k = -10; k <= 10; k++) lines.push(box([-0.045, mid, k * WING.z / 10.5], [0.006, half, 0.018]));
    for (let k = -1; k <= 1; k++) lines.push(box([-0.045, mid + k * half / 2, 0], [0.006, 0.018, WING.z]));
    mesh('Array lines', join(...lines), line, p);
    mesh('Array edges', join(rod([0, mid - half, -WING.z], [0, mid + half, -WING.z], 0.08), rod([0, mid - half, WING.z], [0, mid + half, WING.z], 0.08)), band, p);
    // High-gain antenna on the tube's lee or wind side.
    mesh('Antenna arm', rod([s * FORE, 0, 1.6], [s * 2.5, 0, 1.6], 0.05), band, p);
    mesh('Dish', map(lathe([[0, 0], [0.35, 0.05], [0.65, 0.2], [0.65, 0.24], [0.35, 0.1], [0, 0.05]], 32), ([x, y, z]) => [s * (2.5 + z), y, 1.6 + x]), foil, { ...p, smooth: true });
  }
  return root;
}

// ---------------------------------------------------------------- the gas
/** What a straight step into the body meets, in body axes: the outward normal, or null. */
function meet(p, from) {
  const r = Math.hypot(p[0], p[1]), tube = p[2] < STEP ? AFT : FORE;
  if (p[2] > LOW && p[2] < HIGH && r < tube) {
    if (from[2] <= LOW) return [0, 0, -1];
    if (from[2] >= HIGH) return [0, 0, 1];
    return [p[0] / r, p[1] / r, 0];
  }
  const y = Math.abs(p[1]);
  if (y > WING.y0 && y < WING.y1 && Math.abs(p[2]) < WING.z && (Math.abs(p[0]) < 0.08 || p[0] * from[0] < 0)) return [Math.sign(from[0]) || -1, 0, 0];
  return null;
}

/** Rotates by Blender XYZ Euler angles, or back again. */
function spin([x, y, z], [a, b, c], back) {
  const turn = (u, v, t) => [u * Math.cos(t) - v * Math.sin(t), u * Math.sin(t) + v * Math.cos(t)];
  if (back) { [x, y] = turn(x, y, -c); [z, x] = turn(z, x, -b); [y, z] = turn(y, z, -a); }
  else { [y, z] = turn(y, z, a); [z, x] = turn(z, x, b); [x, y] = turn(x, y, c); }
  return [x, y, z];
}

/**
 * The paths of `count` molecules streaming along +X past the telescope, whose Euler angles are `pose(frame)`. Half of the
 * hits bounce like a mirror and half leave in a random direction, as with both of the simulator's surface settings at 0.5.
 * Each path is a list of legs, straight runs from one [frame, place] to the next; the first is before any hit.
 */
export function trace(count, frames, pose, { speed = 0.5, half = [9, 10], reach = 17, seed = 7 } = {}) {
  let state = seed;
  const rnd = () => { state = (state * 1664525 + 1013904223) >>> 0; return state / 4294967296; };
  const slots = [];
  for (let k = 0; k < count; k++) {
    const paths = [];
    let f = 1 - rnd() * 2 * reach / speed;
    while (f < frames) {
      let p = [-reach, (2 * rnd() - 1) * half[0], (2 * rnd() - 1) * half[1]], v = [speed, 0, 0], from = [f, p];
      const legs = [];
      for (let s = 0; s < 1200; s++) {
        const dt = 0.2, q = p.map((c, i) => c + v[i] * dt), at = pose(clamp(f, 1, frames));
        const n0 = meet(spin(q, at, true), spin(p, at, true));
        f += dt;
        if (n0) {
          const n = spin(n0, at), d = v[0] * n[0] + v[1] * n[1] + v[2] * n[2];
          if (d < 0) {
            legs.push([from, [f, p]]);
            if (rnd() < 0.5) v = v.map((c, i) => c - 2 * d * n[i]);
            else {
              // Cosine-weighted: a unit normal plus a random unit vector.
              const z = 2 * rnd() - 1, t = 2 * Math.PI * rnd(), r = Math.sqrt(1 - z * z);
              const w = [n[0] + r * Math.cos(t), n[1] + r * Math.sin(t), n[2] + z], l = Math.hypot(...w) || 1;
              v = w.map((c) => c / l * speed * 0.8);
            }
            p = p.map((c, i) => c + n[i] * 0.02); from = [f, p];
            continue;
          }
        }
        p = q;
        if (Math.hypot(...p) > reach * 1.25 || p[0] > reach) break;
      }
      legs.push([from, [f, p]]); paths.push(legs);
      f += 0.5 + rnd() * 6;
    }
    slots.push(paths);
  }
  return slots;
}

/** Draws the molecules `trace` follows: blue until they hit, orange after. */
export function gas(count, frames, pose, opts = {}) {
  const size = opts.size ?? 0.04, away = [0, 0, -900];
  const drop = (r, long) => map(ball(r, 8), ([x, y, z]) => [x * long, y, z]);
  const shapes = [light('Gas in', '#8fd0ff', 2.2), light('Gas out', '#ff9a4d', 3.2)].map((mat, i) => {
    const o = mesh('Drop', drop(size, i ? 3 : 6), mat), me = o.data; D.objects.remove(o); return me;
  });
  let hits = 0;
  trace(count, frames, pose, opts).forEach((paths, k) => {
    for (let i = 0; i < 2; i++) {
      const go = [], face = [];
      for (const legs of paths) legs.forEach(([[f, p], [g, q]], j) => {
        if ((j > 0) !== (i > 0)) return;
        const v = q.map((c, a) => c - p[a]);
        if (i && j === 1) hits++;
        // A later bounce carries straight on from the last key.
        if (j < 2) go.push([f - 0.1, away, true], [f, p]);
        go.push([g, q, i === 0 || j === legs.length - 1]);
        if (i === 0 || j === legs.length - 1) go.push([g + 0.1, away, true]);
        face.push([f, [0, -Math.atan2(v[2], Math.hypot(v[0], v[1])), Math.atan2(v[1], v[0])]]);
      });
      if (!go.length) continue;
      const ob = add(D.objects.new(`Gas ${i} ${k}`, shapes[i]), { shadow: false });
      keys(ob, 'location', go); keys(ob, 'rotation_euler', face, 'CONSTANT');
    }
  });
  return { hits };
}
