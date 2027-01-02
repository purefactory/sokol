// os.service.CanyonGuard — Hosts real `three.core.js` CanyonGuardWorld + SokolThreeRenderer 2 MiB SHM stream.

import { host, signal } from "nsh";
import { defineService } from "../../shared/entity";
import { SokolThreeRenderer } from "../../shared/three_sokol";
import type { Sokol3dStatus, SokolBackendId, SokolHwCaps } from "../../shared/sokol3d";
import { CanyonGuardHudState, CanyonGuardWorld, TOWERS, TowerType, WAVES } from "./CanyonGuardScene";
import { createCanyonMusic } from "./CanyonMusic";

export { TOWERS, WAVES };
export type { CanyonGuardHudState, TowerType };

export interface StageRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface EngineTelemetry {
  fps: number;
  lowFps: number;
  waitUs: number;
  updateUs: number;
  packUs: number;
  targetFps: number;
  sourceFps: number;
  drawUs: number;
  renderWidth: number;
  renderHeight: number;
  drawMs: number;
  triangles: number;
  trianglesReused: number;
  nodes: number;
  nodesDropped: number;
  nativeFrame: boolean;
  uploadedMeshes: number;
  backend: string;
  backendId: SokolBackendId;
  gpuAccel: boolean;
  deskGpu: boolean;
  gpuDriver: string;
  drawCalls: number;
  hwCaps: SokolHwCaps;
}

export const CAM_PRESETS = [
  { id: 0, label: "全景俯瞰" },
  { id: 1, label: "中路近景" },
  { id: 2, label: "水晶守卫" },
  { id: 3, label: "自动环绕" },
] as const;

export const SHADE_MODES = [
  { id: 0, label: "原版光照" },
  { id: 1, label: "线框网格" },
  { id: 2, label: "法线方向" },
  { id: 3, label: "全息透视" },
] as const;

export function createCanyonGuardService() {
  const music = createCanyonMusic();
  const world = new CanyonGuardWorld((name, arg) => music.play(name, arg));
  const hud = signal<CanyonGuardHudState>(world.getHudState());
  // Clock, blips and combat counters have their own reactive leaves. Recreate
  // the control tree only on actions, layout changes or affordance changes.
  const hudLayout = signal(hud());
  const telemetry = signal<EngineTelemetry>({
    fps: 0,
    lowFps: 0,
    waitUs: 0,
    updateUs: 0,
    packUs: 0,
    targetFps: 120,
    sourceFps: 0,
    drawUs: 0,
    renderWidth: 0,
    renderHeight: 0,
    drawMs: 0,
    triangles: 0,
    trianglesReused: 0,
    nodes: 0,
    nodesDropped: 0,
    nativeFrame: false,
    uploadedMeshes: 0,
    backend: "Three.js Core + Sokol",
    backendId: "auto",
    gpuAccel: false,
    deskGpu: false,
    gpuDriver: "",
    drawCalls: 0,
    hwCaps: {},
  });
  const subId = signal<string | null>(null);
  const highQuality = signal(false);
  const lastRectKey = signal("");

  let renderer: SokolThreeRenderer | null = null;
  let attaching = false;
  let disposed = false;
  let initialStatusSynced = false;
  let simTimer: ReturnType<typeof setTimeout> | null = null;
  let pollTimer: ReturnType<typeof setInterval> | null = null;
  let rectProvider: (() => StageRect) | null = null;
  let lastTickMs = Date.now();
  let nextHudMs = 0;
  let lastGpuAccel = false;
  let deskGpu = false;
  let ticks = 0, updateMs = 0, packMs = 0;
  let lastRenderFps = 24;

  let lastHudKey = "";
  const publishHud = (force = true) => {
    const next = world.getHudState();
    if (!force) {
      const r = rectProvider?.();
      const showMinimap = !r || (r.w >= 730 && r.h >= 450);
      const prog = Math.round(next.progress * 64);
      const comboBar = next.combo >= 2 ? Math.round(next.comboTime * 72) : 0;
      const key = `${next.gold}|${next.hp}|${next.wave}|${next.kills}|${next.seconds}|${prog}|${next.combo}|${comboBar}|${next.countdown}|${next.bossHp}|${next.bossMaxHp}|${next.phase}|${next.banner}|${next.paused}|${next.speed}|${next.selectedPad}|${next.focused}|${next.armedSkill}|${next.meteor}|${next.frost}|${next.camPreset}|${next.shadeMode}|${next.autoWave}|${showMinimap ? next.blips.length : 0}`;
      if ((!showMinimap || !next.blips.length) && key === lastHudKey) return;
      lastHudKey = key;
    } else {
      lastHudKey = "";
    }
    hud.set(next);
    const prev = hudLayout();
    const selected = next.pads[next.selectedPad];
    const cost = selected?.towerType && selected.level < 3 ? TOWERS[selected.towerType].up[selected.level - 1] : 0;
    const changedBudget = next.focused && next.gold !== prev.gold && (selected?.towerType
      ? (next.gold >= cost) !== (prev.gold >= cost)
      : Object.values(TOWERS).some(t => (next.gold >= t.cost) !== (prev.gold >= t.cost)));
    if (force || changedBudget || prev.phase !== next.phase || prev.wave !== next.wave ||
        prev.banner !== next.banner || prev.bossMaxHp !== next.bossMaxHp || prev.camPreset !== next.camPreset ||
        (prev.countdown > 0) !== (next.countdown > 0) || (prev.combo >= 2) !== (next.combo >= 2) ||
        prev.meteor !== next.meteor || prev.frost !== next.frost) hudLayout.set(next);
    music.sync(next);
  };

  const sendCmd = async (cmd: string) => {
    const id = subId();
    if (!id) return;
    try {
      await host.call("ewok.subsurface.cmd", { id, cmd });
    } catch {}
  };

  const syncRect = (rect?: StageRect, force = false) => {
    const id = subId();
    if (!id) return;
    const r = rect ?? rectProvider?.();
    if (!r) return;
    const key = `${r.x},${r.y},${r.w},${r.h}`;
    if (!force && key === lastRectKey()) return;
    lastRectKey.set(key);
    if (r.h > 0) {
      world.camera.aspect = r.w / r.h;
      world.camera.updateProjectionMatrix();
    }
    void sendCmd(`rect ${r.x} ${r.y} ${r.w} ${r.h} 1`);
  };

  const renderOnce = () => {
    if (!renderer) return;
    const shadeOverride = world.shadeMode === 0 ? null : world.shadeMode;
    void renderer.render(world.scene, world.camera, {
      bgTop: 0xff152943,
      bgBottom: 0xff152943,
      showGrid: false,
      timeSec: world.getTimeSec(),
      target: world.renderTarget,
      shadeOverride,
    });
  };

  const startLoop = () => {
    if (simTimer) return;
    lastTickMs = Date.now();
    nextHudMs = lastTickMs + 160;
    // Pace the external plane at the source only. Keep the fractional deadline
    // across timer jitter, but don't replay a backlog after a stall.
    let nextTickMs = lastTickMs;
    const step = () => {
      simTimer = null;
      const now = Date.now();
      const dt = (now - lastTickMs) * 0.001;
      lastTickMs = now;
      world.update(dt);
      music.flush();
      const updated = Date.now();
      renderOnce();
      updateMs += updated - now;
      packMs += Date.now() - updated;
      ticks++;
      if (now >= nextHudMs) {
        nextHudMs = now + 500;
        publishHud(false);
      }
      const after = Date.now();
      let delayMs: number;
      if (!lastGpuAccel) {
        const minMs = Math.max(14, Math.min(26, Math.floor(1000 / Math.max(38, lastRenderFps * 1.5))));
        delayMs = Math.max(1, minMs - (after - now));
      } else {
        const period = deskGpu ? 1000 / 160 : 8;
        nextTickMs += period;
        if (nextTickMs + period < after) nextTickMs = after;
        delayMs = Math.max(0, Math.round(nextTickMs - after));
      }
      simTimer = setTimeout(step, delayMs);
    };
    simTimer = setTimeout(step, 0);
  };

  const attach = async (getRect: () => StageRect) => {
    rectProvider = getRect;
    if (attaching || subId()) return;
    attaching = true;
    try {
      for (let attempt = 0; attempt < 25; attempt++) {
        if (disposed || subId()) return;
        try {
          const r = getRect();
          const att = (await host.call("ewok.subsurface.attach", {
            kind: "three3d",
            underlay: true,
            gpuHud: true,
            x: r.x,
            y: r.y,
            width: r.w,
            height: r.h,
          })) as { ok?: boolean; id?: string };
          if (att?.ok && att.id) {
            if (disposed) {
              void host.call("ewok.subsurface.detach", { id: att.id }).catch(() => {});
              return;
            }
            subId.set(att.id);
            lastRectKey.set(`${r.x},${r.y},${r.w},${r.h}`);
            if (r.h > 0) {
              world.camera.aspect = r.w / r.h;
              world.camera.updateProjectionMatrix();
            }
            renderer = new SokolThreeRenderer(att.id);
            await new Promise((res) => setTimeout(res, 120));
            if (disposed) return;
            await sendCmd("scene 6");
            if (highQuality()) await sendCmd("aa 2");
            // Finish static geometry uploads before starting the simulation:
            // otherwise the opening wave advances behind a blank viewport.
            world.update(0);
            await renderer.render(world.scene, world.camera, {
              bgTop: 0xff152943,
              bgBottom: 0xff152943,
              target: world.camTarget,
            });
            if (subId() !== att.id) return;
            void music.start(hud);
            publishHud();
            startLoop();
            return;
          }
        } catch {}
        await new Promise((res) => setTimeout(res, 100));
      }
    } finally {
      attaching = false;
    }
  };

  const startPolling = () => {
    if (pollTimer) return;
    let lastTelKey = "";
    pollTimer = setInterval(() => {
      const id = subId();
      if (!id) return;
      void music.poll();
      void (async () => {
        try {
          const st = (await host.call("ewok.subsurface.status", { id })) as Sokol3dStatus;
          if (st?.ok) {
            if (!initialStatusSynced) {
              initialStatusSynced = true;
              syncRect(undefined, true);
            } else if (st.deskGpu && st.targetFps !== 0) {
              // The control slot also carries rect/backend changes. Retry only
              // until acknowledged, never in the same poll as initial layout.
              void sendCmd("fps 0");
            } else if (!st.deskGpu && st.targetFps === 0) {
              void sendCmd("fps 120");
            }
            lastGpuAccel = st.gpuAccel ?? false;
            deskGpu = !!st.deskGpu;
            if (typeof st.fps === "number" && st.fps > 0) lastRenderFps = st.fps;
            world.setGpuAccel(lastGpuAccel);
            const nextTel = {
              fps: st.fps ?? 0,
              lowFps: st.lowFps ?? 0,
              waitUs: st.waitUs ?? 0,
              updateUs: Math.round(updateMs * 1000 / Math.max(ticks, 1)),
              packUs: Math.round(packMs * 1000 / Math.max(ticks, 1)),
              targetFps: st.targetFps ?? 120,
              sourceFps: st.sourceFps ?? 0,
              drawUs: st.drawUs ?? 0,
              renderWidth: st.renderWidth ?? 0,
              renderHeight: st.renderHeight ?? 0,
              drawMs: st.drawMs ?? 0,
              // WebGLRenderer.info.render.triangles reports submitted primitives.
              triangles: st.trianglesSubmitted ?? st.triangles ?? 0,
              trianglesReused: st.trianglesReused ?? 0,
              nodes: renderer?.stats.nodesSubmitted ?? 0,
              nodesDropped: renderer?.stats.nodesDropped ?? 0,
              nativeFrame: renderer?.stats.nativeFrame ?? false,
              uploadedMeshes: renderer?.stats.uploadedMeshes ?? 0,
              backend: st.backend ?? "Three.js Core + Sokol",
              backendId: st.backendId ?? "auto",
              gpuAccel: st.gpuAccel ?? false,
              deskGpu: st.deskGpu ?? false,
              gpuDriver: st.gpuDriver ?? "",
              drawCalls: st.drawCalls ?? 0,
              hwCaps: st.hwCaps ?? {},
            };
            ticks = updateMs = packMs = 0;
            const telKey = `${nextTel.fps}|${nextTel.lowFps}|${nextTel.sourceFps}|${nextTel.drawUs}|${nextTel.backendId}|${nextTel.deskGpu}|${nextTel.renderWidth}|${nextTel.renderHeight}`;
            if (telKey !== lastTelKey) {
              lastTelKey = telKey;
              telemetry.set(nextTel);
            }
          }
        } catch {}
      })();
    }, 1000);
  };

  const dispose = () => {
    disposed = true;
    music.dispose();
    if (simTimer) {
      clearTimeout(simTimer);
      simTimer = null;
    }
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
    renderer = null;
    const id = subId();
    if (id) {
      subId.set(null);
      void host.call("ewok.subsurface.detach", { id }).catch(() => {});
    }
  };

  return defineService("os.service.CanyonGuard", {
    hud,
    hudLayout,
    musicMuted: music.muted,
    musicPlaying: music.playing,
    sfxCount: music.sfxCount,
    telemetry,
    highQuality,
    cameraState: () => ({ yaw: world.yaw, pitch: world.pitch, distance: world.dist }),
    subId,
    attach,
    startPolling,
    syncRect,
    dispose,
    actions: {
      setBackend: (backend: SokolBackendId) => sendCmd(`backend ${backend}`),
      setHighQuality: (enabled: boolean) => {
        highQuality.set(enabled);
        void sendCmd(enabled ? "aa 2" : "aa 1");
      },
      deselect: () => {
        world.deselect();
        publishHud();
      },
      tap: (u: number, v: number) => {
        world.tap(u, v);
        publishHud();
      },
      arm: (key: "meteor" | "frost") => {
        world.arm(key);
        publishHud();
      },
      selectPad: (index: number) => {
        world.selectPad(index);
        publishHud();
        renderOnce();
      },
      buildTower: (type: TowerType) => {
        const ok = world.buildTower(type);
        publishHud();
        renderOnce();
        return ok;
      },
      upgradeTower: () => {
        const ok = world.upgradeTower();
        publishHud();
        renderOnce();
        return ok;
      },
      sellTower: () => {
        const ok = world.sellTower();
        publishHud();
        renderOnce();
        return ok;
      },
      nextWave: () => {
        const ok = world.startNextWave();
        publishHud();
        return ok;
      },
      toggleSpeed: () => {
        world.toggleSpeed();
        publishHud();
      },
      togglePause: () => {
        world.togglePause();
        publishHud();
      },
      toggleAutoWave: () => {
        world.toggleAutoWave();
        publishHud();
      },
      // Pointer streams can exceed 120 Hz. Let the simulation submit the latest
      // camera once per tick instead of uploading a full scene per input event.
      orbit: (dyaw: number, dpitch: number) => world.orbit(dyaw, dpitch),
      zoom: (delta: number) => world.zoom(delta),
      setCamPreset: (preset: number) => {
        world.setCamPreset(preset);
        publishHud();
        renderOnce();
      },
      cycleShadeMode: () => {
        world.cycleShadeMode();
        publishHud();
        renderOnce();
      },
      toggleMusic: () => music.toggle(hud()),
      reset: () => {
        world.reset();
        music.reset();
        publishHud();
        renderOnce();
      },
    },
  });
}
