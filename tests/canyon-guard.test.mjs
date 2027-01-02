// node --experimental-strip-types --test tests/canyon-guard.test.mjs (Node 22.15+)
import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import test from "node:test";
import { mapGestures } from "../apps/canyon-guard/canyon-guard-viewport-widget/MapGestures.ts";

// Resolve NSH bundle names in Node. Only the transport is stubbed.
const hooks = registerHooks({
  resolve(name, context, next) {
    if (name === "nsh") return next("data:text/javascript,export const host = {}; export function signal(v){const s=()=>v;s.set=x=>v=x;return s}", context);
    if (name.endsWith("/three_sokol")) return next(name + ".ts", context);
    if (name.endsWith("/three.core") || name.endsWith("/CanyonBattle")) return next(name + ".js", context);
    return next(name, context);
  },
});
const { host } = await import("nsh");
const { SokolThreeRenderer, THREE } = await import("../apps/shared/three_sokol.ts");
const { CanyonGuardWorld } = await import("../apps/canyon-guard/canyon-guard-service/CanyonGuardScene.ts");
const { createCanyonMusic } = await import("../apps/canyon-guard/canyon-guard-service/CanyonMusic.ts");
hooks.deregister();

test("music changes only at transitions, softens on pause and stops on disposal", async (t) => {
  const calls = [];
  const previous = host.call;
  t.after(() => { host.call = previous; });
  host.call = async (method, args) => {
    calls.push([method, args]);
    return { ok: true, id: "audio" };
  };
  const music = createCanyonMusic();
  const h = new CanyonGuardWorld().getHudState();
  await music.start(() => h);
  music.sync(h);
  assert.equal(calls.length, 2);
  const last = () => calls.at(-1)[1].cmd;
  assert.match(last(), /^score 0 92 32 15 50 54 /);
  music.sync({ ...h, countdown: 0, wave: 10, bossMaxHp: 1000 });
  assert.match(last(), /^score 0 92 32 100 50 53 /);
  music.sync({ ...h, paused: true });
  assert.match(last(), /^score 0 92 10 /);
  music.toggle(h);
  assert.match(last(), /^score 0 92 0 /);
  music.reset();
  music.toggle(h);
  assert.match(last(), /^score 1 92 32 15 /);
  music.sync({ ...h, phase: "victory" });
  assert.match(last(), /^score 1 92 0 /);
  music.dispose();
  music.sync(h);
  assert.deepEqual(calls.at(-1), ["ewok.subsurface.detach", { id: "audio" }]);
});

test("new and restarted matches begin unselected with 30 seconds to build", () => {
  const world = new CanyonGuardWorld();
  for (let i = 0; i < 2; i++) {
    const h = world.getHudState();
    assert.deepEqual([h.gold, h.hp, h.wave, h.countdown, h.selectedPad], [260, 20, 0, 30, -1]);
    assert.ok(h.pads.every(p => !p.towerType));
    assert.equal(world.buildTower("prism"), false);
    assert.equal(world.upgradeTower(), false);
    assert.equal(world.sellTower(), false);
    world.selectPad(3);
    assert.ok(world.buildTower("prism"));
    assert.ok(world.startNextWave());
    assert.equal(world.getHudState().gold, 160);
    assert.equal(world.startNextWave(), false);
    world.reset();
  }
  for (let i = 0; i < 605; i++) world.update(0.05);
  assert.equal(world.getHudState().wave, 1);
});

test("drag, pinch, twist and cancel never trigger a pending spell; the next tap still works", () => {
  const world = new CanyonGuardWorld();
  const gesture = mapGestures(() => ({ w: 1000, h: 600 }), world);
  const point = (locationX, locationY, identifier = 1) => ({ locationX, locationY, identifier });
  const a = point(500, 300),
    b = point(550, 300, 2);
  world.arm("frost");
  world.setCamPreset(3);
  const yaw = world.yaw;
  gesture.onTouchStart({ touches: [a] });
  gesture.onTouchMove({ touches: [point(680, 380)] });
  gesture.onTouchEnd({ ...a, touches: [] });
  assert.equal(world.autoSpin, false);
  assert.equal(world.getHudState().armedSkill, "frost");
  gesture.onTouchStart({ touches: [a] });
  gesture.onTouchStart({ touches: [a, b] });
  gesture.onTouchMove({ touches: [a, point(500, 400, 2)] });
  assert.ok(Math.abs(world.yaw - yaw - Math.PI / 2) < 0.001);
  assert.equal(world.dist, 1.45);
  gesture.onTouchEnd({ ...b, touches: [a] });
  gesture.onTouchEnd({ ...a, touches: [] });
  gesture.onWheel({ delta: { y: 54 } });
  assert.ok(world.dist > 1.45);
  gesture.onTouchStart({ touches: [a] });
  gesture.onTouchCancel();
  gesture.onTouchEnd({ ...a, touches: [] });
  assert.equal(world.getHudState().armedSkill, "frost");
  gesture.onTouchStart({ touches: [a] });
  gesture.onTouchEnd({ ...point(503, 301), touches: [] });
  assert.equal(world.getHudState().frost, 16);
});

test("full island fits the bridge without truncation; projected pads and spells are pickable", async () => {
  const world = new CanyonGuardWorld();
  world.battle.game.gold = 560;
  for (const [index, type] of [[0, "ember"], [1, "ballista"], [4, "prism"]]) {
    world.selectPad(index);
    assert.ok(world.buildTower(type));
  }
  assert.ok(world.startNextWave());
  const renderer = new SokolThreeRenderer("test");
  const meshes = new Map();
  let frame;
  host.call = async (method, data) => {
    if (method === "ewok.subsurface.uploadMesh") meshes.set(data.meshId, data);
    if (method === "ewok.subsurface.renderFrame") frame = data;
    return { ok: true };
  };
  for (let i = 0; i < 100; i++) world.update(1 / 30);
  await renderer.render(world.scene, world.camera);
  const decodedMeshes = new Map();
  for (const [id, mesh] of meshes.entries()) {
    const posBuf = Buffer.from(mesh.posB64, "base64");
    const idxBuf = Buffer.from(mesh.idxB64, "base64");
    const posCount = posBuf.byteLength / 4;
    const idxCount = idxBuf.byteLength / 2;
    assert.equal(posBuf.byteLength % 12, 0);
    assert.equal(idxBuf.byteLength % 2, 0);
    assert.ok(posCount <= 16384 * 3 && idxCount <= 49152);
    const indices = new Uint16Array(idxBuf.buffer, idxBuf.byteOffset, idxCount);
    const vc = posCount / 3;
    for (let k = 0; k < idxCount; k++) {
      assert.ok(indices[k] < vc);
    }
    decodedMeshes.set(id, { vc, idxCount });
  }
  const nodesBuf = Buffer.from(frame.nodesB64, "base64");
  assert.equal(nodesBuf.byteLength % 104, 0);
  const nodeCount = nodesBuf.byteLength / 104;
  assert.ok(nodeCount > 0 && nodeCount < 2048);
  assert.equal(renderer.stats.nodesDropped, 0);
  let triangles = 0;
  const modes = new Set();
  for (let i = 0; i < nodeCount; i++) {
    const off = i * 104;
    const meshId = nodesBuf.readUInt16LE(off);
    const shade = nodesBuf.readUInt8(off + 2);
    modes.add(shade);
    triangles += decodedMeshes.get(meshId).idxCount / 3;
  }
  assert.ok(triangles > 85000, `missing scenery: ${triangles} triangles`);
  for (const mode of [5, 6, 7, 8, 10, 11, 13, 14]) {
    assert.ok(modes.has(mode), `missing shader ${mode}`);
  }
  const pad = world.getHudState().pads[3];
  const p = new THREE.Vector3(pad.x, 0.74, pad.z).project(world.camera);
  world.tap((1 + p.x) / 2, (1 - p.y) / 2);
  assert.equal(world.getHudState().selectedPad, 3);
  const balance = world.getHudState().gold;
  assert.ok(world.buildTower("prism"));
  assert.equal(world.getHudState().gold, balance - 130);
  assert.ok(world.sellTower());
  assert.equal(world.getHudState().gold, balance - 130 + 85);
  world.arm("frost");
  world.tap(0.5, 0.5);
  assert.equal(world.getHudState().frost, 16);
});

test("native frame matches fallback, handles >512 actors, and reports overflow", async (t) => {
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(57, 1, 0.1, 90);
  camera.position.set(1, 2, 3);
  const mesh = new THREE.InstancedMesh(new THREE.BoxGeometry(), new THREE.MeshBasicMaterial(), 2050);
  mesh.setMatrixAt(699, new THREE.Matrix4().makeTranslation(4, 5, 6));
  mesh.count = 700;
  scene.add(mesh);
  const renderer = new SokolThreeRenderer("binary");
  let packet, fallback;
  const previous = host.call;
  t.after(() => {
    delete host.sendBytes;
    host.call = previous;
  });
  host.call = async (name, data) => {
    if (name === "ewok.subsurface.renderFrame") fallback = data;
    return { ok: true };
  };
  host.sendBytes = (name, id, bytes) => {
    assert.equal(name, "ewok.subsurface.renderFrame");
    assert.equal(id, "binary");
    packet = Buffer.from(bytes);
    return true;
  };
  const opts = { bgTop: 0xffaabbcc, timeSec: 3.5, target: new THREE.Vector3(7, 8, 9) };
  await renderer.render(scene, camera, opts);
  assert.equal(fallback, undefined);
  assert.equal(renderer.stats.nativeFrame, true);
  assert.equal(renderer.stats.nodesDropped, 0);
  assert.equal(packet.length, 220 + 700 * 104);
  assert.equal(packet.readUInt32LE(216), 700);
  assert.equal(packet.readFloatLE(12), 7);
  assert.equal(packet.readFloatLE(36), 57);
  assert.equal(packet.readUInt32LE(48), opts.bgTop);
  assert.equal(packet.readFloatLE(60), 3.5);
  assert.equal(packet.readUInt32LE(88), 1);
  assert.equal(packet.readFloatLE(220 + 699 * 104 + 52), 4);
  host.sendBytes = () => false;
  await renderer.render(scene, camera, opts);
  assert.equal(renderer.stats.nativeFrame, false);
  assert.deepEqual(Buffer.from(fallback.nodesB64, "base64"), packet.subarray(220));
  mesh.count = 2050;
  await renderer.render(scene, camera);
  assert.equal(renderer.stats.nodesSubmitted, 2048);
  assert.equal(renderer.stats.nodesDropped, 2);
});

test("native points keep the mesh prefix, and a rejected batch expands to ordinary HTD5", async (t) => {
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera();
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(), new THREE.MeshBasicMaterial());
  mesh._sokolStatic = true;
  mesh.matrixAutoUpdate = false;
  scene.add(mesh);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute([1, 2, 3, 4, 5, 6], 3));
  geo.setAttribute("aColor", new THREE.Float32BufferAttribute([0, 0, 0, 1, 0.5, 0], 3));
  geo.setAttribute("aSize", new THREE.Float32BufferAttribute([1, 2], 1));
  geo.setAttribute("aAlpha", new THREE.Float32BufferAttribute([0.001, 0.8], 1));
  const pts = new THREE.Points(geo, new THREE.PointsMaterial());
  scene.add(pts);
  const previous = host.call;
  t.after(() => { delete host.sendBytes; host.call = previous; });
  const renderer = new SokolThreeRenderer("points");
  const packets = [];
  host.call = async () => ({ ok: true });
  host.sendBytes = (_method, _id, bytes) => {
    packets.push(Buffer.from(bytes));
    return packets.length !== 3;
  };
  for (let i = 0; i < 3; i++) await renderer.render(scene, camera);
  const [, compact, rejected, full] = packets;
  assert.deepEqual(compact, rejected);
  assert.equal(compact.readUInt32LE(216), 0x80000001);
  assert.equal(compact.length, 220 + 104 + 36 + 8 + 64);
  assert.equal(compact.readUInt32LE(364), 2);
  assert.equal(full.readUInt32LE(216), 2);
  assert.deepEqual(full.subarray(220, 324), compact.subarray(220, 324));
  assert.equal(full.readFloatLE(324 + 52), 4);
  assert.equal(full.readFloatLE(324 + 4), 2);
  assert.equal(renderer.stats.nodesSubmitted, 2);
  pts.position.x = 5;
  await renderer.render(scene, camera);
  assert.equal(packets.at(-1).readFloatLE(324 + 52), 9);
});

// Independently expand local poses with Three.js and compare the full draw
// records, including material, shadow flags and the additive sprite leaves.
function drawRecords(bytes) {
  const count = bytes.readUInt32LE(216) & 0x3fffffff;
  const matrices = [], entries = [];
  for (let i = 0; i < count; i++) {
    const offset = 220 + i * 104;
    const header = bytes.readUInt32LE(offset);
    const m = Array.from({ length: 16 }, (_, j) => bytes.readFloatLE(offset + 4 + j * 4));
    const matrix = new THREE.Matrix4();
    if (header & 0x800000) {
      matrix.compose(new THREE.Vector3(...m.slice(8, 11)), new THREE.Quaternion(...m.slice(0, 4)), new THREE.Vector3(...m.slice(4, 7)));
      if (m[7]) matrix.premultiply(matrices[i - m[7]]);
    } else matrix.fromArray(m);
    matrices.push(matrix);
    if ((header & 0xffff) === 0xffff) continue;
    const material = Array.from({ length: 9 }, (_, j) => bytes.readFloatLE(offset + 68 + j * 4));
    entries.push([header & ~0x800000, ...matrix.elements, ...material]);
  }
  return entries;
}

function compareDraws(compact, ordinary, label) {
  assert.equal(compact.length, ordinary.length, label);
  // Opaque draw order may differ and several meshes share an origin.
  for (const entry of compact) {
    const index = ordinary.findIndex(row => row.every((x, j) => Math.abs(entry[j] - x) < 1e-5));
    assert.notEqual(index, -1, `${label}: unmatched mesh ${entry[0] & 0xffff}: ${entry}`);
    ordinary.splice(index, 1);
  }
}

test("native actor templates match ordinary poses across firing, upgrades and fallback", async (t) => {
  const previous = host.call;
  t.after(() => { delete host.sendBytes; host.call = previous; });
  const world = new CanyonGuardWorld();
  const b = world.battle;
  b.game.gold = 10000;
  for (const [index, type] of ["ember", "ballista", "prism"].entries()) b.build(b.pads[index], type);
  b.callWave();
  const renderer = new SokolThreeRenderer("actors");
  let packet, reject = false;
  host.call = async () => ({ ok: true });
  host.sendBytes = (_method, _id, bytes) => {
    packet = Buffer.from(bytes);
    return !reject || !(packet.readUInt32LE(216) & 0x40000000);
  };
  const render = () => renderer.render(world.scene, world.camera);
  for (let level = 1; level <= 3; level++) {
    if (level > 1) for (const pad of b.pads.slice(0, 3)) b.upgrade(pad.tower);
    for (let i = 0; i < 60; i++) world.update(0.05);
    for (const visible of [true, false]) {
      b.pads[1].tower.parts.bolt.visible = visible;
      await render();
      await render();
      assert.ok(packet.readUInt32LE(216) & 0x40000000);
      const compact = drawRecords(packet);
      renderer.useActors = false;
      await render();
      renderer.useActors = true;
      compareDraws(compact, drawRecords(packet), `level ${level}, bolt ${visible}`);
    }
  }
  reject = true;
  await render();
  assert.equal(packet.readUInt32LE(216) & 0x40000000, 0);
  assert.ok(renderer.stats.nativeFrame);
});

test("fully upgraded defenses complete ten waves without dropping scene nodes", async (t) => {
  const world = new CanyonGuardWorld();
  world.reset();
  const b = world.battle;
  const renderer = new SokolThreeRenderer("stress");
  const previous = host.call;
  t.after(() => {
    delete host.sendBytes;
    host.call = previous;
  });
  host.call = async () => ({ ok: true });
  let packet;
  host.sendBytes = (_method, _id, bytes) => {
    packet = Buffer.from(bytes);
    return true;
  };
  let peak = 0;
  const checked = new Set();
  b.game.gold = 10000;
  for (const pad of b.pads) {
    assert.ok(b.build(pad, ["ember", "ballista", "prism"][pad.index % 3]));
    b.upgrade(pad.tower);
    b.upgrade(pad.tower);
  }
  for (let i = 0; i < 11000 && b.game.state !== "won"; i++) {
    if (b.game.state === "build") b.callWave();
    if (i % 500 === 50) b.castSkill("frost", -0.6, -0.3);
    if (i % 500 === 150) b.castSkill("meteor", -0.6, -0.3);
    world.update(0.05);
    if (i % 5 === 0) {
      await renderer.render(world.scene, world.camera);
      assert.equal(renderer.stats.nodesDropped, 0, `lost nodes in wave ${b.game.wave}`);
      peak = Math.max(peak, renderer.stats.nodesSubmitted);
      if (!checked.has(b.game.wave) && b.game.clock > 3 && (packet.readUInt32LE(216) & 0x40000000)) {
        const compact = drawRecords(packet);
        renderer.useActors = false;
        await renderer.render(world.scene, world.camera);
        renderer.useActors = true;
        compareDraws(compact, drawRecords(packet), `wave ${b.game.wave}`);
        checked.add(b.game.wave);
      }
    }
  }
  assert.ok(peak > 512, `stress test only exercised ${peak} nodes`);
  assert.equal(checked.size, 10);
  assert.equal(b.game.wave, 10);
  assert.equal(b.game.state, "won");
});

test("combat triggers tower attack, hit, kill, and skill SFX and CanyonMusic batches them", async (t) => {
  const { createCanyonMusic } = await import(
    "../apps/canyon-guard/canyon-guard-service/CanyonMusic.ts"
  );
  const seen = new Set();
  const world = new CanyonGuardWorld((name) => seen.add(name));
  world.reset();
  const b = world.battle;
  b.game.gold = 2000;
  b.build(b.pads[0], "ember");
  b.build(b.pads[1], "ballista");
  b.build(b.pads[2], "prism");
  b.upgrade(b.pads[2].tower);
  for (let i = 0; i < 600; i++) {
    if (b.game.state === "build" && b.game.wave < 2) b.callWave();
    if (i === 120) b.castSkill("frost", -0.5, -0.2);
    if (i === 160) b.castSkill("meteor", -0.5, -0.2);
    world.update(0.05);
  }
  for (const name of ["start", "build", "upgrade", "horn", "ballista", "prism", "launch", "boom", "hit", "kill", "coin", "frost", "meteorFall", "meteor"]) {
    assert.ok(seen.has(name), `expected SFX "${name}" during combat, got: ${[...seen].join(",")}`);
  }

  const cmds = [];
  const previous = host.call;
  t.after(() => {
    host.call = previous;
  });
  host.call = async (name, data) => {
    if (name === "ewok.subsurface.attach") return { ok: true, id: "audio-1" };
    if (name === "ewok.subsurface.cmd") {
      cmds.push(data.cmd);
      return { ok: true };
    }
    if (name === "ewok.subsurface.status") return { ok: true, playing: true, sfxCount: 4 };
    return { ok: true };
  };
  const music = createCanyonMusic();
  const hud = world.getHudState();
  await music.start(() => hud);
  music.play("ballista");
  music.play("ballista"); // rate-limited within 40ms
  music.play("kill", 3);
  music.flush();
  assert.ok(cmds.at(-1).includes(";fx 90 1:ballista 2:kill:3"), `unexpected cmd: ${cmds.at(-1)}`);
  await music.poll();
  assert.equal(music.playing(), true);
  assert.equal(music.sfxCount(), 4);
  music.toggle(hud);
  assert.ok(cmds.at(-1).endsWith(";fx 0"), `mute should silence fx: ${cmds.at(-1)}`);
  music.dispose();
});
