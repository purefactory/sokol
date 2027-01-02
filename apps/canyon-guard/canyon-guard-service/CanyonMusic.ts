import { host, signal } from "nsh";
import type { CanyonGuardHudState } from "./CanyonGuardScene";

// Same four-bar score, intensity curve and SFX rate limits as WebOS. The audio
// process owns the sample clock, so scene uploads and game speed never shift tempo.
const normal = "50 54 57 62 66 47 50 54 59 62 43 47 50 55 59 45 49 52 57 61";
const boss = "50 53 57 60 65 46 50 53 58 62 43 46 50 55 58 45 49 52 57 61";
const GAP_MS: Record<string, number> = {
  hit: 35,
  clank: 50,
  ballista: 40,
  prism: 50,
  launch: 60,
  boom: 60,
  coin: 50,
  kill: 30,
  stomp: 200,
};
const MAX_RECENT_FX = 12;

interface FxEvent {
  seq: number;
  name: string;
  arg: number;
}

export function createCanyonMusic() {
  const muted = signal(false);
  const playing = signal(false);
  const sfxCount = signal(0);
  let id = "";
  let disposed = false;
  let lastScore = "";
  let lastSent = "";
  let match = 0;
  let fxSeq = 0;
  let dirtyFx = false;
  const recentFx: FxEvent[] = [];
  const lastAt: Record<string, number> = {};

  const detach = (target: string) => host.call("ewok.subsurface.detach", { id: target }).catch(() => {});

  function buildScore(h: CanyonGuardHudState) {
    const gain = muted() || h.phase !== "playing" ? 0 : h.paused ? 10 : 32;
    const intensity = h.countdown
      ? (h.wave ? 22 : 15)
      : h.wave === h.totalWaves
        ? 100
        : Math.min(95, 55 + h.wave * 5);
    return `score ${match} 92 ${gain} ${intensity} ${h.bossMaxHp ? boss : normal}`;
  }

  function sendSnapshot(score: string) {
    if (!id || disposed) return;
    const sfxGain = muted() ? 0 : 90;
    let cmd = `${score};fx ${sfxGain}`;
    if (sfxGain > 0 && recentFx.length > 0) {
      for (let i = 0; i < recentFx.length; i++) {
        const ev = recentFx[i];
        cmd += ev.arg ? ` ${ev.seq}:${ev.name}:${ev.arg}` : ` ${ev.seq}:${ev.name}`;
      }
    }
    if (cmd === lastSent) return;
    lastSent = cmd;
    dirtyFx = false;
    void host.call("ewok.subsurface.cmd", { id, cmd }).catch(() => {
      if (lastSent === cmd) lastSent = "";
    });
  }

  function sync(h: CanyonGuardHudState) {
    const score = buildScore(h);
    lastScore = score;
    sendSnapshot(score);
  }

  function play(name: string, arg = 0) {
    if (disposed || muted()) return;
    const gap = GAP_MS[name];
    const now = Date.now();
    if (gap && lastAt[name] && now - lastAt[name] < gap) return;
    lastAt[name] = now;
    fxSeq += 1;
    recentFx.push({ seq: fxSeq, name, arg: Math.round(arg) || 0 });
    if (recentFx.length > MAX_RECENT_FX) recentFx.shift();
    dirtyFx = true;
  }

  function flush(h?: CanyonGuardHudState) {
    if (!dirtyFx || !id || disposed) return;
    const score = h ? buildScore(h) : lastScore;
    if (!score) return;
    lastScore = score;
    sendSnapshot(score);
  }

  return {
    muted,
    playing,
    sfxCount,
    sync,
    play,
    flush,
    async poll() {
      if (!id || disposed) return;
      const st = (await host.call("ewok.subsurface.status", { id }).catch(() => null)) as
        | { playing?: boolean; sfxCount?: number }
        | null;
      if (!disposed && st) {
        if (typeof st.playing === "boolean") playing.set(st.playing);
        if (typeof st.sfxCount === "number") sfxCount.set(st.sfxCount);
      }
    },
    async start(hud: () => CanyonGuardHudState) {
      if (disposed || id) return;
      const res = (await host.call("ewok.subsurface.attach", { kind: "audio", media: "score:" }).catch(() => null)) as
        | { ok?: boolean; id?: string }
        | null;
      if (!res?.ok || !res.id) return;
      if (disposed) return void detach(res.id);
      id = res.id;
      sync(hud());
    },
    reset() {
      match++;
    },
    toggle(h: CanyonGuardHudState) {
      muted.set(!muted());
      if (!muted()) play("ui");
      sync(h);
    },
    dispose() {
      disposed = true;
      if (id) void detach(id);
      id = "";
    },
  };
}
