// shared/sokol3d.ts — Reusable NSH TSX helper for embedding hardware-adaptive
// Sokol 3D Subsurface viewports (`/bin/desk-sokol3d`) in any ewokos-desktop app.

import { host, signal } from "nsh";

export type SokolBackendId = "auto" | "webgpu" | "vulkan" | "gles3" | "metal" | "sw" | "dummy";

export interface SokolHwCaps {
  webgpu?: boolean;
  vulkan?: boolean;
  gles3?: boolean;
  metal?: boolean;
  g2d?: boolean;
  neon?: boolean;
  kwvk?: boolean;
  drm?: boolean;
}

export interface Sokol3dStatus {
  ok?: boolean;
  kind?: string;
  scene?: number;
  shade?: number;
  light?: number;
  autoRotate?: boolean;
  zoom?: number;
  /** Desk FRAME_DONE events per second, excluding unchanged frames. */
  fps?: number;
  /** Slowest 1% of up to 512 compositor intervals; zero during warmup. */
  lowFps?: number;
  /** Mean post-render wait for the previous external surface, in us. */
  waitUs?: number;
  deskGpu?: boolean;
  targetFps?: number;
  /** Ticks per second that kept the previous image without a commit. */
  reusedFps?: number;
  sourceFps?: number;
  renderWidth?: number;
  renderHeight?: number;
  drawMs?: number;
  drawUs?: number;
  triangles?: number;
  trianglesSubmitted?: number;
  trianglesReused?: number;
  vertices?: number;
  drawCalls?: number;
  swapchain?: boolean;
  subsurfId?: number;
  backendId?: SokolBackendId;
  backend?: string;
  gpuAccel?: boolean;
  gpuDriver?: string;
  sokolGfx?: boolean;
  capsMask?: number;
  hwCaps?: SokolHwCaps;
}

export interface SokolStageRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export const SOKOL_SCENES = [
  { id: 0, label: "Torus Knot" },
  { id: 1, label: "Solar Orrery" },
  { id: 2, label: "Crystal Core" },
  { id: 3, label: "Wave Field" },
  { id: 4, label: "Sokol Shapes" },
] as const;

export const SOKOL_SHADES = [
  { id: 0, label: "PBR Solid" },
  { id: 1, label: "Wireframe" },
  { id: 2, label: "Normals" },
  { id: 3, label: "Hologram" },
  { id: 4, label: "Unlit" },
] as const;

export const SOKOL_LIGHTS = [
  { id: 0, label: "Cyan" },
  { id: 1, label: "Neon" },
  { id: 2, label: "Emerald" },
] as const;

export function createSokol3dService() {
  const status = signal<Sokol3dStatus>({});
  const subId = signal<string | null>(null);
  const lastRectKey = signal("");

  let attaching = false;
  let initialStatusSynced = false;
  let pollTimer: ReturnType<typeof setInterval> | null = null;
  let rectProvider: (() => SokolStageRect) | null = null;

  const sendCmd = async (cmd: string) => {
    const id = subId();
    if (!id) return;
    try {
      await host.call("ewok.subsurface.cmd", { id, cmd });
    } catch {}
  };

  const syncRect = (rect?: SokolStageRect, force = false) => {
    const id = subId();
    if (!id) return;
    const r = rect ?? rectProvider?.();
    if (!r) return;
    const key = `${r.x},${r.y},${r.w},${r.h}`;
    if (!force && key === lastRectKey()) return;
    lastRectKey.set(key);
    void sendCmd(`rect ${r.x} ${r.y} ${r.w} ${r.h} 1`);
  };

  const attach = async (getRect: () => SokolStageRect, backend: SokolBackendId = "auto") => {
    rectProvider = getRect;
    if (attaching || subId()) return;
    attaching = true;
    try {
      for (let attempt = 0; attempt < 25; attempt++) {
        if (subId()) return;
        try {
          const r = getRect();
          const att = (await host.call("ewok.subsurface.attach", {
            kind: "sokol3d",
            x: r.x,
            y: r.y,
            width: r.w,
            height: r.h,
            media: backend !== "auto" ? backend : undefined,
          })) as { ok?: boolean; id?: string };
          if (att?.ok && att.id) {
            subId.set(att.id);
            lastRectKey.set(`${r.x},${r.y},${r.w},${r.h}`);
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
    pollTimer = setInterval(() => {
      const id = subId();
      if (!id) return;
      void (async () => {
        try {
          const st = (await host.call("ewok.subsurface.status", { id })) as Sokol3dStatus;
          if (st?.ok) {
            if (!initialStatusSynced) {
              initialStatusSynced = true;
              syncRect(undefined, true);
            }
            status.set(st);
          }
        } catch {}
      })();
    }, 350);
  };

  const detach = () => {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
    const id = subId();
    if (id) {
      subId.set(null);
      void host.call("ewok.subsurface.detach", { id }).catch(() => {});
    }
  };

  return {
    status,
    subId,
    attach,
    detach,
    startPolling,
    syncRect,
    sendCmd,
    setScene: (sceneId: number) => sendCmd(`scene ${sceneId}`),
    setShade: (shadeId: number) => sendCmd(`shade ${shadeId}`),
    setLight: (lightId: number) => sendCmd(`light ${lightId}`),
    setBackend: (backend: SokolBackendId) => sendCmd(`backend ${backend}`),
    setAutoRotate: (enabled: boolean) => sendCmd(`rot ${enabled ? 1 : 0}`),
    setTargetFps: (fps: 0 | 60 | 120) => sendCmd(`fps ${fps}`),
    drag: (dx: number, dy: number) => sendCmd(`drag ${Math.round(dx)} ${Math.round(dy)}`),
    zoom: (delta: number) => sendCmd(`zoom ${Math.round(delta)}`),
    resetCamera: () => sendCmd("reset"),
  };
}
