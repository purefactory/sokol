/**
 * SokolThreeRenderer — Bridges real `three.core.js` (Three.js r184 Core)
 * scenes directly to EwokOS / Unkernel `/bin/desk-sokol3d` over the
 * zero-copy 2 MiB binary SHM channel (`ewok.subsurface.uploadMesh` +
 * `ewok.subsurface.renderFrame`).
 *
 * Works with standard `THREE.Scene`, `THREE.PerspectiveCamera`,
 * `THREE.Group`, `THREE.Mesh`, `THREE.InstancedMesh`, `THREE.BufferGeometry`,
 * `THREE.DirectionalLight`, `THREE.HemisphereLight`, and `THREE.Raycaster`.
 */
import { host } from "nsh";
import * as THREE from "./three.core";

// Keep Three's linear working space. The native renderer encodes sRGB after lighting.

export interface SokolThreeRenderOptions {
  bgTop?: number;
  bgBottom?: number;
  showGrid?: boolean;
  timeSec?: number;
  target?: THREE.Vector3;
  shadeOverride?: number | null;
}

export interface SokolThreeStats {
  uploadedMeshes: number;
  nodesSubmitted: number;
  nodesDropped: number;
  nativeFrame: boolean;
  drawCalls: number;
}

const FLAG_DOUBLE_SIDED = 1;
const FLAG_VERTEX_COLOR = 2;
const FLAG_CAST = 4,
  FLAG_RECEIVE = 8,
  FLAG_LINEAR = 16;
const FLAG_ADDITIVE = 32,
  FLAG_BLEND = 64,
  FLAG_FLAT = 128;
const MAX_MESHES = 128;
const MAX_NODES = 2048;
const FRAME_HEADER = 220; // HTD5: camera, background, ambient, four lights, count
const MAX_VERTS = 16384;
const MAX_INDICES = 49152;
const NODE_BYTES = 104;
const NODE_F32_STRIDE = 26;
const NODE_U16_STRIDE = 52;

// Opt-in for rigid opaque trees with optional additive sprite leaves. Geometry
// and materials stay fixed between revisions except for the toggle and tint.
interface ActorPacket {
  generation: number;
  revision: number;
  shadows: boolean;
  bytes: Uint8Array;
  moving: { obj: any; offset: number }[];
  tint: any;
  tinted: number[];
  toggle: any;
  toggleOffset: number;
  groups: number;
  sprites: any[];
}

function writePose(dst: Float32Array, i: number, obj: any) {
  const q = obj.quaternion, s = obj.scale, p = obj.position;
  dst[i] = q._x; dst[i+1] = q._y; dst[i+2] = q._z; dst[i+3] = q._w;
  dst[i+4] = s.x; dst[i+5] = s.y; dst[i+6] = s.z;
  // i+7 is the immutable backward distance to the parent record.
  dst[i+8] = p.x; dst[i+9] = p.y; dst[i+10] = p.z;
}

function compileActor(root: any, generation: number, shadows: boolean): ActorPacket | null {
  const objects: any[] = [], parents: number[] = [];
  const sprites: any[] = [];
  const toggle = root._sokolToggle;
  function collect(obj: any, parent: number): boolean {
    if (!obj.visible && obj !== toggle) return true;
    if (obj.isSprite && obj.material.visible && obj.material.blending === THREE.AdditiveBlending && !obj.renderOrder && !obj.children.length) {
      sprites.push(obj);
      return true;
    }
    if (obj.isMesh) {
      const meta = obj._sokolMeta;
      if (!meta || meta.cacheGen !== generation || meta.mat !== obj.material || meta.geo !== obj.geometry ||
          meta.isInstanced || meta.hasUniforms || !meta.mat.visible || meta.mat.transparent || obj.renderOrder) return false;
    } else if (!obj.isGroup) return !obj.material && !obj.children.length;
    const index = objects.push(obj) - 1;
    parents.push(parent < 0 ? 0 : index - parent);
    for (const child of obj.children) if (!collect(child, index)) return false;
    return true;
  }
  if (!collect(root, -1)) return null; // first ordinary walk uploads and resolves the materials
  const bytes = new Uint8Array(objects.length * NODE_BYTES);
  const u = new Uint32Array(bytes.buffer), f = new Float32Array(bytes.buffer);
  const actor: ActorPacket = {
    generation, revision: root._sokolActor, shadows, bytes, moving: [], groups: 0,
    tint: root._sokolTint, tinted: [], toggle, toggleOffset: -1, sprites,
  };
  for (let i = 0; i < objects.length; i++) {
    const obj = objects[i], offset = i * NODE_F32_STRIDE;
    writePose(f, offset + 1, obj);
    f[offset + 8] = parents[i];
    if (obj.matrixAutoUpdate || i === 0) actor.moving.push({ obj, offset: offset + 1 });
    if (!obj.isMesh) {
      u[offset] = 0x80ffff; // transform only
      actor.groups++;
      continue;
    }
    const meta = obj._sokolMeta, mat = meta.mat;
    u[offset] = (shadows ? meta.header1 : meta.header0) | 0x800000;
    if (obj === toggle) actor.toggleOffset = offset;
    f[offset+17] = mat.color.r; f[offset+18] = mat.color.g; f[offset+19] = mat.color.b;
    if (mat === actor.tint) actor.tinted.push(offset + 20);
    else if (mat.emissive) {
      const k = mat.emissiveIntensity ?? 1;
      f[offset+20] = mat.emissive.r*k; f[offset+21] = mat.emissive.g*k; f[offset+22] = mat.emissive.b*k;
    }
    f[offset+23] = meta.metal; f[offset+24] = meta.rough; f[offset+25] = mat.opacity;
  }
  return actor;
}

const _tmpMat = new THREE.Matrix4();
const _tmpWorld = new THREE.Matrix4();
const _tmpDir = new THREE.Vector3();
const _tmpTarget = new THREE.Vector3();
const _tmpColor = new THREE.Color();
const _tmpEye = new THREE.Vector3();
const _tmpSize = new THREE.Vector3();
const billboard = new THREE.PlaneGeometry(1, 1);

const B64_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

function bytesToBase64(u8: Uint8Array, byteLength = u8.byteLength): string {
  if (byteLength <= 0) return "";
  const B = (globalThis as any).Buffer;
  if (typeof B?.from === "function") {
    return B.from(u8.buffer, u8.byteOffset, byteLength).toString("base64");
  }
  const parts: string[] = [];
  let chunk = "";
  const full = byteLength - (byteLength % 3);
  for (let i = 0; i < full; i += 3) {
    const n = (u8[i] << 16) | (u8[i + 1] << 8) | u8[i + 2];
    chunk +=
      B64_CHARS[(n >>> 18) & 63] +
      B64_CHARS[(n >>> 12) & 63] +
      B64_CHARS[(n >>> 6) & 63] +
      B64_CHARS[n & 63];
    if (chunk.length >= 4096) {
      parts.push(chunk);
      chunk = "";
    }
  }
  const rem = byteLength - full;
  if (rem === 1) {
    const n = u8[full] << 16;
    chunk += B64_CHARS[(n >>> 18) & 63] + B64_CHARS[(n >>> 12) & 63] + "==";
  } else if (rem === 2) {
    const n = (u8[full] << 16) | (u8[full + 1] << 8);
    chunk += B64_CHARS[(n >>> 18) & 63] + B64_CHARS[(n >>> 12) & 63] + B64_CHARS[(n >>> 6) & 63] + "=";
  }
  if (chunk.length) parts.push(chunk);
  return parts.length === 1 ? parts[0] : parts.join("");
}

function packVec3Attribute(attr: THREE.BufferAttribute, count: number): Uint8Array {
  const arr = (attr as any).array;
  if (
    arr instanceof Float32Array &&
    attr.itemSize === 3 &&
    !(attr as any).isInterleavedBufferAttribute &&
    arr.length >= count * 3
  ) {
    return new Uint8Array(arr.buffer, arr.byteOffset, count * 12);
  }
  const f32 = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    const k = i * 3;
    f32[k] = attr.getX(i);
    f32[k + 1] = attr.getY(i);
    f32[k + 2] = attr.getZ(i);
  }
  return new Uint8Array(f32.buffer);
}

/** Bake static instances in their parent's coordinates, splitting on triangle
 * boundaries. Dynamic instances (e.g. health bars) keep their per-frame matrices. */
export function batchStaticMeshes(parent: THREE.Object3D): void {
  for (const obj of [...parent.children] as any[]) {
    if (!obj.isMesh) continue;
    const geo = obj.geometry,
      pos = geo.attributes.position,
      idx = geo.index;
    const count = idx?.count ?? pos.count;
    if (!obj.isInstancedMesh && pos.count <= MAX_VERTS && count <= MAX_INDICES) continue;
    const group = new THREE.Group();
    group.position.copy(obj.position);
    group.quaternion.copy(obj.quaternion);
    group.scale.copy(obj.scale);
    const material = obj.material.clone();
    material.vertexColors = true;
    const matrix = new THREE.Matrix4(),
      normal = new THREE.Matrix3();
    const tint = new THREE.Color();
    const instances = obj.isInstancedMesh ? obj.count : 1;
    const normalAttr = !material.flatShading && geo.attributes.normal;
    const col = obj.material.vertexColors && geo.attributes.color;
    const posArr = pos.array as ArrayLike<number>;
    const nrmArr = normalAttr ? (normalAttr.array as ArrayLike<number>) : null;
    const colArr = col ? (col.array as ArrayLike<number>) : null;
    const idxArr = idx ? (idx.array as ArrayLike<number>) : null;
    // Flat-shaded polyhedra repeat the same corner for every face.
    const corners: number[] = [];
    if (!idx && material.flatShading && !geo.attributes.color) {
      const byPos = new Map<string, number>();
      for (let i = 0; i < pos.count; i++) {
        const k = i * 3;
        const key = `${posArr[k]},${posArr[k + 1]},${posArr[k + 2]}`;
        if (!byPos.has(key)) byPos.set(key, i);
        corners[i] = byPos.get(key)!;
      }
    }
    // Remap each source triangle once, not once per tree/stone. Keep batches
    // small enough to distribute across workers without splitting an instance.
    const remap = new Map<number, number>();
    const source: number[] = [], topology: number[] = [];
    const imArr = obj.isInstancedMesh ? (obj.instanceMatrix.array as ArrayLike<number>) : null;
    const icArr = obj.instanceColor ? (obj.instanceColor.array as ArrayLike<number>) : null;
    const flush = () => {
      if (!topology.length) return;
      const vc = source.length, ic = topology.length;
      const perBatch = Math.min(Math.floor(6000 / vc), Math.floor(MAX_INDICES / ic));
      for (let start = 0; start < instances; start += perBatch) {
        const n = Math.min(perBatch, instances - start);
        const positions = new Float32Array(n * vc * 3);
        const colors = new Float32Array(positions.length);
        const normals = new Float32Array(positions.length);
        const indices = new Uint16Array(n * ic);
        for (let k = 0; k < n; k++) {
          const instIdx = start + k;
          let m0 = 1, m1 = 0, m2 = 0, m4 = 0, m5 = 1, m6 = 0, m8 = 0, m9 = 0, m10 = 1, m12 = 0, m13 = 0, m14 = 0;
          if (imArr) {
            const mo = instIdx * 16;
            m0 = imArr[mo]; m1 = imArr[mo + 1]; m2 = imArr[mo + 2];
            m4 = imArr[mo + 4]; m5 = imArr[mo + 5]; m6 = imArr[mo + 6];
            m8 = imArr[mo + 8]; m9 = imArr[mo + 9]; m10 = imArr[mo + 10];
            m12 = imArr[mo + 12]; m13 = imArr[mo + 13]; m14 = imArr[mo + 14];
            if (normalAttr) {
              const me = matrix.elements;
              me[0] = m0; me[1] = m1; me[2] = m2; me[3] = 0;
              me[4] = m4; me[5] = m5; me[6] = m6; me[7] = 0;
              me[8] = m8; me[9] = m9; me[10] = m10; me[11] = 0;
              me[12] = m12; me[13] = m13; me[14] = m14; me[15] = 1;
              normal.getNormalMatrix(matrix);
            }
          } else if (normalAttr) {
            normal.getNormalMatrix(matrix);
          }
          const ne = normal.elements;
          const n0 = ne[0], n1 = ne[1], n2 = ne[2];
          const n3 = ne[3], n4 = ne[4], n5 = ne[5];
          const n6 = ne[6], n7 = ne[7], n8 = ne[8];
          let tr = tint.r, tg = tint.g, tb = tint.b;
          if (icArr) {
            const co = instIdx * 3;
            tr = icArr[co]; tg = icArr[co + 1]; tb = icArr[co + 2];
          }
          const base = k * vc;
          for (let j = 0; j < vc; j++) {
            const si = source[j] * 3, off = (base + j) * 3;
            const px = posArr[si], py = posArr[si + 1], pz = posArr[si + 2];
            positions[off] = m0 * px + m4 * py + m8 * pz + m12;
            positions[off + 1] = m1 * px + m5 * py + m9 * pz + m13;
            positions[off + 2] = m2 * px + m6 * py + m10 * pz + m14;
            if (nrmArr) {
              const nx = nrmArr[si], ny = nrmArr[si + 1], nz = nrmArr[si + 2];
              const tx = n0 * nx + n3 * ny + n6 * nz;
              const ty = n1 * nx + n4 * ny + n7 * nz;
              const tz = n2 * nx + n5 * ny + n8 * nz;
              const inv = 1 / (Math.hypot(tx, ty, tz) || 1);
              normals[off] = tx * inv;
              normals[off + 1] = ty * inv;
              normals[off + 2] = tz * inv;
            } else {
              normals[off + 1] = 1;
            }
            if (colArr) {
              colors[off] = tr * colArr[si];
              colors[off + 1] = tg * colArr[si + 1];
              colors[off + 2] = tb * colArr[si + 2];
            } else {
              colors[off] = tr;
              colors[off + 1] = tg;
              colors[off + 2] = tb;
            }
          }
          const ib = k * ic;
          for (let j = 0; j < ic; j++) indices[ib + j] = base + topology[j];
        }
        const out = new THREE.BufferGeometry();
        out.setAttribute("position", new THREE.BufferAttribute(positions, 3));
        out.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
        out.setAttribute("color", new THREE.BufferAttribute(colors, 3));
        out.setIndex(new THREE.BufferAttribute(indices, 1));
        const m = new THREE.Mesh(out, material);
        m.castShadow = obj.castShadow;
        m.receiveShadow = obj.receiveShadow;
        m.matrixAutoUpdate = false;
        m.updateMatrix();
        if (!material.transparent && !material.userData?.wind && obj.renderOrder === 0) {
          m.userData._sokolStatic = true;
          (m as any)._sokolStatic = true;
        }
        group.add(m);
      }
      source.length = topology.length = 0;
      remap.clear();
    };
    for (let j = 0; j < count; j++) {
      if (j % 3 === 0 && (source.length + 3 > 6000 || topology.length + 3 > MAX_INDICES)) flush();
      const i = idxArr ? idxArr[j] : (corners[j] ?? j);
      let id = remap.get(i);
      if (id === undefined) {
        id = source.length;
        remap.set(i, id);
        source.push(i);
      }
      topology.push(id);
    }
    flush();
    group.matrixAutoUpdate = false;
    group.updateMatrix();
    if (!material.transparent && !material.userData?.wind && obj.renderOrder === 0) {
      group.userData._sokolStatic = true;
      (group as any)._sokolStatic = true;
    }
    parent.remove(obj);
    parent.add(group);
  }
}

export class SokolThreeRenderer {
  private subId: string;
  private meshSlots = new Map<string, number>();
  private pendingUploads = new Set<string>();
  private nextSlot = 0;
  private rendering = false;
  private packet = new Uint8Array(FRAME_HEADER + MAX_NODES * NODE_BYTES);
  private header = new Float32Array(this.packet.buffer, 0, FRAME_HEADER / 4);
  private words = new Uint32Array(this.packet.buffer, 0, FRAME_HEADER / 4);
  private nodeU8 = this.packet.subarray(FRAME_HEADER);
  private nodeU16 = new Uint16Array(this.packet.buffer, FRAME_HEADER);
  private nodeU32 = new Uint32Array(this.packet.buffer, FRAME_HEADER);
  private nodeF32 = new Float32Array(this.packet.buffer, FRAME_HEADER);
  private cacheGen = 1;
  private staticMeshes: THREE.Mesh[] = [];
  private staticCount = 0;
  private staticCacheKey = "";
  private staticValid = false;
  private opaqueMeshes: THREE.Mesh[] = [];
  private opaqueKeys: number[] = [];
  private transparentMeshes: THREE.Mesh[] = [];
  private transparentKeys: number[] = [];
  private additiveMeshes: THREE.Mesh[] = [];
  private additiveSprites: THREE.Mesh[] = [];
  private particles: any[] = [];
  private actors: ActorPacket[] = [];
  private actorCache = new WeakMap<object, ActorPacket>();
  private actorShadows = false;
  private useActors = true;
  private currentScene!: THREE.Scene;
  private lights: Array<{ dir: number[]; color: number[]; intensity: number }> = [];
  private walkObj: any[] = [];
  private walkPW: Array<number[] | null> = [];
  private walkPI: boolean[] = [];
  private walkForce: boolean[] = [];
  private static readonly RESOLVED: Promise<void> = Promise.resolve();
  public stats: SokolThreeStats = {
    uploadedMeshes: 0,
    nodesSubmitted: 0,
    nodesDropped: 0,
    nativeFrame: false,
    drawCalls: 0,
  };

  constructor(subId: string) {
    this.subId = subId;
  }

  public setSubsurfaceId(subId: string): void {
    if (this.subId !== subId) {
      this.subId = subId;
      this.cacheGen++;
      this.meshSlots.clear();
      this.pendingUploads.clear();
      this.nextSlot = 0;
      this.staticValid = false;
      this.staticCount = 0;
    }
  }

  public invalidateGeometry(geo: THREE.BufferGeometry): void {
    if (geo) {
      (geo as any)._sokolDirty = true;
      if (geo.userData) geo.userData._sokolDirty = true;
    }
    this.staticValid = false;
  }

  public resetMeshCache(): void {
    this.cacheGen++;
    this.meshSlots.clear();
    this.pendingUploads.clear();
    this.nextSlot = 0;
    this.staticValid = false;
    this.staticCount = 0;
    this.stats.uploadedMeshes = 0;
  }

  private async ensureGeometryUploaded(geo: THREE.BufferGeometry): Promise<number> {
    const existing = this.meshSlots.get(geo.uuid);
    if (existing !== undefined && !geo.userData?._sokolDirty) {
      return existing;
    }
    if (this.pendingUploads.has(geo.uuid)) {
      return existing ?? -1;
    }

    const posAttr = geo.getAttribute("position") as THREE.BufferAttribute | undefined;
    if (!posAttr || posAttr.count <= 0) return -1;

    let slot = existing;
    const allocatingNew = slot === undefined;
    if (slot === undefined) {
      if (this.nextSlot >= MAX_MESHES) return -1;
      slot = this.nextSlot;
    }

    if (!geo.getAttribute("normal")) {
      geo.computeVertexNormals();
    }
    const nrmAttr = geo.getAttribute("normal") as THREE.BufferAttribute | undefined;
    const colAttr = geo.getAttribute("color") as THREE.BufferAttribute | undefined;

    const vc = posAttr.count;
    if (vc > MAX_VERTS || (geo.index?.count ?? vc) > MAX_INDICES) {
      throw new Error("Three mesh exceeds SHM limits; split with batchStaticMeshes first");
    }

    const posU8 = packVec3Attribute(posAttr, vc);
    let nrmU8: Uint8Array | undefined;
    if (nrmAttr && nrmAttr.count >= vc) {
      nrmU8 = packVec3Attribute(nrmAttr, vc);
    }
    let colU8: Uint8Array | undefined;
    if (colAttr && colAttr.count >= vc) {
      colU8 = packVec3Attribute(colAttr, vc);
    }

    let idxU8: Uint8Array;
    let ic: number;
    const idxAttr = geo.getIndex();
    if (idxAttr && idxAttr.count >= 3) {
      ic = Math.min(idxAttr.count - (idxAttr.count % 3), MAX_INDICES);
      const raw = (idxAttr as any).array;
      if (raw instanceof Uint16Array && raw.length >= ic) {
        idxU8 = new Uint8Array(raw.buffer, raw.byteOffset, ic * 2);
      } else {
        const u16 = new Uint16Array(ic);
        for (let i = 0; i < ic; i++) {
          const v = idxAttr.getX(i);
          u16[i] = v < vc ? v : 0;
        }
        idxU8 = new Uint8Array(u16.buffer);
      }
    } else {
      ic = Math.min(vc - (vc % 3), MAX_INDICES);
      const u16 = new Uint16Array(ic);
      for (let i = 0; i < ic; i++) {
        u16[i] = i;
      }
      idxU8 = new Uint8Array(u16.buffer);
    }

    if (ic < 3) return -1;

    this.pendingUploads.add(geo.uuid);
    try {
      const payload: Record<string, unknown> = {
        id: this.subId,
        meshId: slot,
        posB64: bytesToBase64(posU8),
        idxB64: bytesToBase64(idxU8),
      };
      if (nrmU8) payload.nrmB64 = bytesToBase64(nrmU8);
      if (colU8) payload.colB64 = bytesToBase64(colU8);
      const res = (await host.call("ewok.subsurface.uploadMesh", payload)) as { ok?: boolean; error?: string };
      if (!res || res.ok !== true) {
        return -1;
      }
      if (allocatingNew) {
        this.nextSlot = Math.max(this.nextSlot, slot + 1);
        this.meshSlots.set(geo.uuid, slot);
      }
      (geo as any)._sokolGen = this.cacheGen;
      (geo as any)._sokolSlot = slot;
      (geo as any)._sokolDirty = false;
      if (geo.userData) {
        geo.userData._sokolDirty = false;
      }
      this.stats.uploadedMeshes = this.meshSlots.size;
      return slot;
    } catch {
      return -1;
    } finally {
      this.pendingUploads.delete(geo.uuid);
    }
  }

  public render(
    scene: THREE.Scene,
    camera: THREE.PerspectiveCamera,
    opts: SokolThreeRenderOptions = {},
  ): Promise<void> {
    if (this.rendering || !this.subId) return SokolThreeRenderer.RESOLVED;
    this.currentScene = scene;
    this.rendering = true;
    let pendingUpload: Promise<void> | null = null;
    try {
      camera.updateMatrixWorld(false);

      let skyR = 0, skyG = 0, skyB = 0;
      let gndR = 0, gndG = 0, gndB = 0;
      const lights = this.lights;
      const staticMeshes = this.staticMeshes;
      const opaqueMeshes = this.opaqueMeshes;
      const transparentMeshes = this.transparentMeshes;
      const additiveMeshes = this.additiveMeshes;
      const additiveSprites = this.additiveSprites;
      const particles = this.particles;
      let shadows = false;
      let needsUpload = false;
      const cacheGen = this.cacheGen;
      const billboardReady = (billboard as any)._sokolGen === cacheGen;
      const shadeOverride = opts.shadeOverride ?? null;
      let useStaticCache = this.staticValid && this.staticCount > 0;
      let staticSkipped = false;
      const walkObj = this.walkObj;
      const walkPW = this.walkPW;
      const walkPI = this.walkPI;
      const walkForce = this.walkForce;

      let cacheKey = "";
      const canBatch = this.useActors && shadeOverride === null && typeof (host as any).sendBytes === "function";
      // Flat iterative scene walk (zero closures / recursion / JSVarRef boxing in QuickJS).
      // Pass 1 only runs if staticCache key mismatches or gets invalidated mid-walk.
      for (let walkPass = 0; walkPass < 2; walkPass++) {
        skyR = skyG = skyB = gndR = gndG = gndB = 0;
        lights.length = 0;
        staticMeshes.length = 0;
        opaqueMeshes.length = 0;
        transparentMeshes.length = 0;
        additiveMeshes.length = 0;
        additiveSprites.length = 0;
        particles.length = 0;
        this.actors.length = 0;
        shadows = false;
        needsUpload = false;
        staticSkipped = false;

        if (scene.visible) {
          let sp = 1;
          walkObj[0] = scene;
          walkPW[0] = null;
          walkPI[0] = true;
          walkForce[0] = false;
          while (sp > 0) {
            sp--;
            const anyObj = walkObj[sp];
            const parentWorld = walkPW[sp];
            const parentIdent = walkPI[sp];
            const force = walkForce[sp];
            if (anyObj._sokolActor && canBatch && parentIdent && !force && !walkPass && billboardReady) {
              let actor = this.actorCache.get(anyObj);
              if (!actor || actor.generation !== cacheGen || actor.revision !== anyObj._sokolActor || actor.shadows !== this.actorShadows) {
                actor = compileActor(anyObj, cacheGen, this.actorShadows) ?? undefined;
                if (actor) this.actorCache.set(anyObj, actor);
              }
              if (actor) {
                for (let j = 0; j < actor.sprites.length; j++) {
                  const sprite = actor.sprites[j];
                  sprite.updateWorldMatrix(true, false);
                  additiveSprites.push(sprite);
                }
                // Only sprite ancestors have current JS matrices. On a normal
                // walk (upload, camera mode or fallback) refresh all siblings.
                anyObj.matrixWorldNeedsUpdate = true;
                this.actors.push(actor);
                continue;
              }
            }
            const isStatic = anyObj._sokolStatic === true;
            if (isStatic && (force || anyObj.matrixWorldNeedsUpdate)) {
              this.staticValid = false;
              useStaticCache = false;
            }
            if (anyObj.matrixAutoUpdate) {
              const p = anyObj.position;
              const q = anyObj.quaternion;
              const s = anyObj.scale;
              const px = p.x, py = p.y, pz = p.z;
              const qx = q._x, qy = q._y, qz = q._z, qw = q._w;
              const sx = s.x, sy = s.y, sz = s.z;
              let trs = anyObj._sokolTrs as Float64Array | undefined;
              let dirty = false;
              if (!trs) {
                trs = new Float64Array(10);
                anyObj._sokolTrs = trs;
                dirty = true;
              } else if (
                // getWorldPosition (e.g. a firing muzzle) may have recomposed
                // the local matrix since the last ordinary traversal.
                force ||
                trs[0] !== px || trs[1] !== py || trs[2] !== pz ||
                trs[3] !== qx || trs[4] !== qy || trs[5] !== qz || trs[6] !== qw ||
                trs[7] !== sx || trs[8] !== sy || trs[9] !== sz
              ) {
                dirty = true;
              }
              if (dirty) {
                trs[0] = px; trs[1] = py; trs[2] = pz;
                trs[3] = qx; trs[4] = qy; trs[5] = qz; trs[6] = qw;
                trs[7] = sx; trs[8] = sy; trs[9] = sz;
                const te = anyObj.matrix.elements;
                const x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
                const xx = qx * x2, xy = qx * y2, xz = qx * z2;
                const yy = qy * y2, yz = qy * z2, zz = qz * z2;
                const wx = qw * x2, wy = qw * y2, wz = qw * z2;
                te[0] = (1 - (yy + zz)) * sx;
                te[1] = (xy + wz) * sx;
                te[2] = (xz - wy) * sx;
                te[3] = 0;
                te[4] = (xy - wz) * sy;
                te[5] = (1 - (xx + zz)) * sy;
                te[6] = (yz + wx) * sy;
                te[7] = 0;
                te[8] = (xz + wy) * sz;
                te[9] = (yz - wx) * sz;
                te[10] = (1 - (xx + yy)) * sz;
                te[11] = 0;
                te[12] = px;
                te[13] = py;
                te[14] = pz;
                te[15] = 1;
                anyObj.matrixWorldNeedsUpdate = true;
              }
            }
            let nextForce = force;
            const mw = anyObj.matrixWorld.elements;
            if (anyObj.matrixWorldNeedsUpdate || force) {
              const lm = anyObj.matrix.elements;
              if (parentWorld === null || parentIdent) {
                mw[0] = lm[0];  mw[1] = lm[1];  mw[2] = lm[2];  mw[3] = lm[3];
                mw[4] = lm[4];  mw[5] = lm[5];  mw[6] = lm[6];  mw[7] = lm[7];
                mw[8] = lm[8];  mw[9] = lm[9];  mw[10] = lm[10]; mw[11] = lm[11];
                mw[12] = lm[12]; mw[13] = lm[13]; mw[14] = lm[14]; mw[15] = lm[15];
              } else {
                const a0 = parentWorld[0], a1 = parentWorld[1], a2 = parentWorld[2];
                const a4 = parentWorld[4], a5 = parentWorld[5], a6 = parentWorld[6];
                const a8 = parentWorld[8], a9 = parentWorld[9], a10 = parentWorld[10];
                const a12 = parentWorld[12], a13 = parentWorld[13], a14 = parentWorld[14];
                const b0 = lm[0], b1 = lm[1], b2 = lm[2];
                const b4 = lm[4], b5 = lm[5], b6 = lm[6];
                const b8 = lm[8], b9 = lm[9], b10 = lm[10];
                const b12 = lm[12], b13 = lm[13], b14 = lm[14];
                mw[0] = a0 * b0 + a4 * b1 + a8 * b2;
                mw[1] = a1 * b0 + a5 * b1 + a9 * b2;
                mw[2] = a2 * b0 + a6 * b1 + a10 * b2;
                mw[3] = 0;
                mw[4] = a0 * b4 + a4 * b5 + a8 * b6;
                mw[5] = a1 * b4 + a5 * b5 + a9 * b6;
                mw[6] = a2 * b4 + a6 * b5 + a10 * b6;
                mw[7] = 0;
                mw[8] = a0 * b8 + a4 * b9 + a8 * b10;
                mw[9] = a1 * b8 + a5 * b9 + a9 * b10;
                mw[10] = a2 * b8 + a6 * b9 + a10 * b10;
                mw[11] = 0;
                mw[12] = a0 * b12 + a4 * b13 + a8 * b14 + a12;
                mw[13] = a1 * b12 + a5 * b13 + a9 * b14 + a13;
                mw[14] = a2 * b12 + a6 * b13 + a10 * b14 + a14;
                mw[15] = 1;
              }
              anyObj.matrixWorldNeedsUpdate = false;
              nextForce = true;
            }
            const mat = anyObj.material;
            if (mat !== undefined) {
              if (mat && mat.visible !== false) {
                if (anyObj.isMesh) {
                  const m0 = Array.isArray(mat) ? mat[0] : mat;
                  if (m0.transparent || anyObj.renderOrder !== 0) {
                    if (m0.blending === THREE.AdditiveBlending && m0.depthWrite === false && anyObj.renderOrder === 0 && !anyObj.isInstancedMesh) {
                      additiveMeshes.push(anyObj);
                    } else {
                      transparentMeshes.push(anyObj);
                    }
                  } else if (isStatic && !anyObj.isInstancedMesh) {
                    staticMeshes.push(anyObj);
                  } else {
                    opaqueMeshes.push(anyObj);
                  }
                  const g = anyObj.geometry;
                  if (g && (g._sokolGen !== cacheGen || g._sokolDirty === true)) needsUpload = true;
                } else if (anyObj.isSprite) {
                  if (mat.blending === THREE.AdditiveBlending && anyObj.renderOrder === 0) {
                    additiveSprites.push(anyObj);
                  } else {
                    transparentMeshes.push(anyObj);
                  }
                  if (!billboardReady) needsUpload = true;
                } else if (anyObj.isPoints) {
                  particles.push(anyObj);
                  if (!billboardReady) needsUpload = true;
                }
              }
            } else if (anyObj.isHemisphereLight) {
              const s = anyObj.intensity / Math.PI;
              skyR += anyObj.color.r * s;
              skyG += anyObj.color.g * s;
              skyB += anyObj.color.b * s;
              gndR += anyObj.groundColor.r * s;
              gndG += anyObj.groundColor.g * s;
              gndB += anyObj.groundColor.b * s;
            } else if (anyObj.isDirectionalLight && lights.length < 4) {
              _tmpDir.copy(anyObj.position).sub(anyObj.target ? anyObj.target.position : _tmpTarget.set(0, 0, 0));
              if (_tmpDir.lengthSq() < 1e-6) _tmpDir.set(0.5, 1.0, 0.4);
              _tmpDir.normalize();
              if (lights.length === 0) shadows = anyObj.castShadow;
              lights.push({
                dir: [_tmpDir.x, _tmpDir.y, _tmpDir.z],
                color: [anyObj.color.r, anyObj.color.g, anyObj.color.b],
                intensity: anyObj.intensity / Math.PI,
              });
            }
            const children = anyObj.children;
            const len = children.length;
            if (len > 0) {
              const isIdent =
                mw[0] === 1 && mw[5] === 1 && mw[10] === 1 &&
                mw[12] === 0 && mw[13] === 0 && mw[14] === 0 &&
                mw[1] === 0 && mw[2] === 0 && mw[4] === 0 && mw[6] === 0 &&
                mw[8] === 0 && mw[9] === 0;
              for (let i = len - 1; i >= 0; i--) {
                const ch = children[i];
                if (!ch.visible) continue;
                if (useStaticCache && !nextForce && !ch.matrixWorldNeedsUpdate && ch._sokolStatic === true) {
                  staticSkipped = true;
                  continue;
                }
                walkObj[sp] = ch;
                walkPW[sp] = mw;
                walkPI[sp] = isIdent;
                walkForce[sp] = nextForce;
                sp++;
              }
            }
          }
          walkObj.length = 0;
          walkPW.length = 0;
        }

        if (walkPass === 0) {
          // Lights may occur after the actor in traversal order.
          const lightChanged = this.actorShadows !== shadows;
          this.actorShadows = shadows;
          cacheKey = `${this.subId}:${shadows ? 1 : 0}:${shadeOverride ?? -1}`;
          if (useStaticCache && cacheKey !== this.staticCacheKey) {
            this.staticValid = false;
            useStaticCache = false;
            continue;
          }
          if (needsUpload) useStaticCache = false;
          if ((!useStaticCache && staticSkipped) || ((needsUpload || lightChanged) && this.actors.length)) {
            continue;
          }
        }
        break;
      }

      if (needsUpload) {
        this.staticValid = false;
        pendingUpload = this.uploadAndFinishRender(
          camera, opts, skyR, skyG, skyB, gndR, gndG, gndB, shadows, false, false, cacheKey,
        );
        return pendingUpload;
      }

      return this.finishRender(
        camera, opts, skyR, skyG, skyB, gndR, gndG, gndB, shadows, useStaticCache, true, cacheKey,
      );
    } finally {
      if (!pendingUpload) this.rendering = false;
    }
  }

  private async uploadAndFinishRender(
    camera: THREE.PerspectiveCamera,
    opts: SokolThreeRenderOptions,
    skyR: number, skyG: number, skyB: number,
    gndR: number, gndG: number, gndB: number,
    shadows: boolean,
    useStaticCache: boolean,
    canBuildStaticCache: boolean,
    cacheKey: string,
  ): Promise<void> {
    try {
      const slots = this.meshSlots;
      for (let listIdx = 0; listIdx < 4; listIdx++) {
        const list =
          listIdx === 0 ? this.staticMeshes :
          listIdx === 1 ? this.opaqueMeshes :
          listIdx === 2 ? this.transparentMeshes :
          this.additiveMeshes;
        for (let i = 0; i < list.length; i++) {
          const geo = (list[i] as any).isSprite ? billboard : list[i].geometry;
          if (geo && (!slots.has(geo.uuid) || geo.userData?._sokolDirty)) {
            await this.ensureGeometryUploaded(geo);
          }
        }
      }
      if ((this.particles.length || this.additiveSprites.length) && !slots.has(billboard.uuid)) {
        await this.ensureGeometryUploaded(billboard);
      }
      await this.finishRender(
        camera, opts, skyR, skyG, skyB, gndR, gndG, gndB, shadows, useStaticCache, canBuildStaticCache, cacheKey,
      );
    } finally {
      this.rendering = false;
    }
  }

  // Optional suffix understood by ThreeFrameC.import_bytes. Copy the point
  // arrays in bulk instead of expanding each billboard to 26 words in JS.
  // A rejected packet falls back to the ordinary HTD5 path below.
  private sendPoints(count: number, slot: number, basis: number[], actorFlag: number): number {
    const dst = this.nodeF32;
    let off = count * NODE_F32_STRIDE;
    if (off + 9 > dst.length) return -1;
    dst.set(basis, off);
    off += 9;
    let visible = 0;
    for (const pts of this.particles) {
      const e = pts.matrixWorld.elements;
      if (e[0] !== 1 || e[5] !== 1 || e[10] !== 1 || e[12] || e[13] || e[14] ||
          e[1] || e[2] || e[4] || e[6] || e[8] || e[9]) return -1;
      const a = pts.geometry.attributes;
      if (!a.aSize || !a.aAlpha || !a.aColor) continue;
      const n = Math.min(pts.geometry.drawRange.count, a.position.count);
      if (n <= 0) continue;
      if (a.position.itemSize !== 3 || a.aColor.itemSize !== 3 || a.aSize.itemSize !== 1 || a.aAlpha.itemSize !== 1 ||
          !Number.isInteger(n) || count + visible + n > MAX_NODES || off + 2 + n * 8 > dst.length ||
          a.aSize.count < n || a.aAlpha.count < n || a.aColor.count < n) return -1;
      const flags = FLAG_LINEAR | FLAG_BLEND | (pts.material.blending === THREE.AdditiveBlending ? FLAG_ADDITIVE : 0);
      this.nodeU32[off++] = slot | (6 << 16) | (flags << 24);
      this.nodeU32[off++] = n;
      const alpha = a.aAlpha.array;
      dst.set(a.position.array.subarray(0, 3 * n), off);
      dst.set(a.aColor.array.subarray(0, 3 * n), off + 3 * n);
      dst.set(a.aSize.array.subarray(0, n), off + 6 * n);
      dst.set(alpha.subarray(0, n), off + 7 * n);
      off += 8 * n;
      for (let i = 0; i < n; i++) if (alpha[i] >= 0.004) visible++;
    }
    if (!visible) return -1;
    this.words[54] = 0x80000000 | actorFlag | count;
    return (host as any).sendBytes("ewok.subsurface.renderFrame", this.subId,
      this.packet.subarray(0, FRAME_HEADER + off * 4)) === true ? count + visible : -1;
  }

  private finishRender(
    camera: THREE.PerspectiveCamera,
    opts: SokolThreeRenderOptions,
    skyR: number, skyG: number, skyB: number,
    gndR: number, gndG: number, gndB: number,
    shadows: boolean,
    useStaticCache: boolean,
    canBuildStaticCache: boolean,
    cacheKey: string,
  ): Promise<void> {
    const staticMeshes = this.staticMeshes;
    const opaqueMeshes = this.opaqueMeshes;
    const transparentMeshes = this.transparentMeshes;
    const additiveMeshes = this.additiveMeshes;
    const additiveSprites = this.additiveSprites;
    const particles = this.particles;
    const lights = this.lights;

    // Sort only non-additive transparent / custom renderOrder meshes (~6-10 items) using a
    // single precomputed numeric key. Commutative additive sprites & meshes need no depth sort.
    const tLen = transparentMeshes.length;
    if (tLen > 1) {
      const view = camera.matrixWorldInverse.elements;
      const v2 = view[2], v6 = view[6], v10 = view[10];
      const keys = this.transparentKeys;
      keys.length = tLen;
      for (let i = 0; i < tLen; i++) {
        const m = transparentMeshes[i] as any;
        const trans = m.material.transparent ? 1 : 0;
        const e = m.matrixWorld.elements;
        const depth = trans ? v2 * e[12] + v6 * e[13] + v10 * e[14] : 0;
        keys[i] = trans * 1e9 + m.renderOrder * 1e5 + depth;
      }
      for (let i = 1; i < tLen; i++) {
        const mi = transparentMeshes[i];
        const ki = keys[i];
        let j = i - 1;
        while (j >= 0 && keys[j] > ki) {
          transparentMeshes[j + 1] = transparentMeshes[j];
          keys[j + 1] = keys[j];
          j--;
        }
        transparentMeshes[j + 1] = mi;
        keys[j + 1] = ki;
      }
    }

    const nodeU8 = this.nodeU8;
    const nodeU32 = this.nodeU32;
    const nodeF32 = this.nodeF32;
    const slots = this.meshSlots;
    const cacheGen = this.cacheGen;
    const shadeOverride = opts.shadeOverride ?? null;

    // Helper to resolve & cache per-mesh descriptor + batch key for GPU instancing.
    const getMeta = (mesh: THREE.Mesh) => {
      const anyMesh = mesh as any;
      const geo = mesh.geometry as any;
      if (!geo) return null;
      const mat = (Array.isArray(mesh.material) ? mesh.material[0] : mesh.material) as any;
      let meta = anyMesh._sokolMeta;
      if (!meta || meta.geo !== geo || meta.mat !== mat || meta.cacheGen !== cacheGen) {
        const meshId = geo._sokolGen === cacheGen ? geo._sokolSlot : slots.get(geo.uuid);
        const useVertexColor = !!(mat.vertexColors && geo.attributes.color);
        const staticFlags =
          FLAG_LINEAR |
          (mat.flatShading ? FLAG_FLAT : 0) |
          (mat.transparent ? FLAG_BLEND : 0) |
          (mat.blending === THREE.AdditiveBlending ? FLAG_ADDITIVE : 0) |
          (mat.side === THREE.DoubleSide ? FLAG_DOUBLE_SIDED : 0) |
          (useVertexColor ? FLAG_VERTEX_COLOR : 0);
        let baseShade = 0;
        if (mat.isShadowMaterial) baseShade = 13;
        else if (mat.wireframe) baseShade = 1;
        else if (mat.userData?.sokolShade !== undefined) baseShade = mat.userData.sokolShade | 0;
        else if (mat.isMeshLambertMaterial) baseShade = 5;
        else if (mat.isMeshBasicMaterial) baseShade = 4;
        const resolvedId = meshId === undefined ? -1 : meshId;
        const castRecv = (mesh.castShadow ? FLAG_CAST : 0) | (mesh.receiveShadow ? FLAG_RECEIVE : 0);
        meta = {
          geo,
          mat,
          cacheGen,
          meshId: resolvedId,
          staticFlags,
          castRecv,
          baseShade,
          header0: resolvedId >= 0 ? ((resolvedId & 0xffff) | ((baseShade & 0xff) << 16) | ((staticFlags & 0xff) << 24)) >>> 0 : 0,
          header1: resolvedId >= 0 ? ((resolvedId & 0xffff) | ((baseShade & 0xff) << 16) | (((staticFlags | castRecv) & 0xff) << 24)) >>> 0 : 0,
          isShadowMat: !!mat.isShadowMaterial,
          isInstanced: !!anyMesh.isInstancedMesh,
          hasUniforms: !!mat.uniforms,
          hasEmissive: !!mat.emissive,
          metal: mat.metalness ?? 0,
          rough: typeof mat.roughness === "number" ? mat.roughness : 0.72,
        };
        if (resolvedId >= 0) anyMesh._sokolMeta = meta;
      }
      return meta;
    };

    // Sort static cache ONCE when building it; backend_gpu.c already sorts dynamic opaque draws in C.
    if (!useStaticCache && staticMeshes.length > 1) {
      const len = staticMeshes.length;
      const keys = this.opaqueKeys;
      keys.length = len;
      for (let i = 0; i < len; i++) {
        const mesh = staticMeshes[i];
        const meta = getMeta(mesh);
        if (!meta || meta.meshId < 0) {
          keys[i] = 0x7fffffff;
        } else {
          const flags = meta.staticFlags | (shadows ? meta.castRecv : 0);
          const shade = meta.isShadowMat ? 13 : shadeOverride !== null ? shadeOverride : meta.baseShade;
          keys[i] = (meta.meshId << 12) | (flags << 4) | shade;
        }
      }
      for (let i = 1; i < len; i++) {
        const mi = staticMeshes[i];
        const ki = keys[i];
        let j = i - 1;
        while (j >= 0 && keys[j] > ki) {
          staticMeshes[j + 1] = staticMeshes[j];
          keys[j + 1] = keys[j];
          j--;
        }
        staticMeshes[j + 1] = mi;
        keys[j + 1] = ki;
      }
    }

    let nodeCount = 0;
    let dropped = 0;
    let transforms = 0;

    // Precompute camera billboard 3x3 basis once per frame from camera.quaternion.
    const cq = camera.quaternion as any;
    const qx = cq._x, qy = cq._y, qz = cq._z, qw = cq._w;
    const x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
    const xx = qx * x2, xy = qx * y2, xz = qx * z2;
    const yy = qy * y2, yz = qy * z2, zz = qz * z2;
    const wx = qw * x2, wy = qw * y2, wz = qw * z2;
    const b00 = 1 - (yy + zz), b01 = xy + wz, b02 = xz - wy;
    const b10 = xy - wz,       b11 = 1 - (xx + zz), b12 = yz + wx;
    const b20 = xz + wy,       b21 = yz - wx,       b22 = 1 - (xx + yy);
    const billboardSlot = (billboard as any)._sokolGen === cacheGen ? (billboard as any)._sokolSlot as number : slots.get(billboard.uuid);

    // Zero-closure flat emitter loop: keeps nodeU32/nodeF32/nodeCount/b00..b22 in QuickJS local registers.
    let listStart = 1;
    if (useStaticCache && this.staticCount > 0) {
      // All writes start after this prefix until the static cache is invalidated.
      nodeCount = this.staticCount;
    } else if (staticMeshes.length > 0) {
      listStart = 0;
    }
    for (let li = listStart; li < 5; li++) {
      if (li === 2 && this.actors.length) {
        // Append opaque actors before the sorted transparent pass. Backward
        // offsets are relative, so templates survive changes to earlier lists.
        for (const actor of this.actors) {
          const base = nodeCount * NODE_F32_STRIDE;
          if (nodeCount * NODE_BYTES + actor.bytes.length > nodeU8.length) {
            return this.retryOrdinary(camera, opts);
          }
          nodeU8.set(actor.bytes, nodeCount * NODE_BYTES);
          nodeCount += actor.bytes.length / NODE_BYTES;
          transforms += actor.groups;
          for (let i = 0; i < actor.moving.length; i++) {
            const part = actor.moving[i];
            writePose(nodeF32, base + part.offset, part.obj);
          }
          if (actor.toggleOffset >= 0 && !actor.toggle.visible) {
            nodeU32[base + actor.toggleOffset] = 0x80ffff;
            transforms++;
          }
          if (actor.tint) {
            const color = actor.tint.emissive, k = actor.tint.emissiveIntensity;
            const r = color.r*k, g = color.g*k, b = color.b*k;
            for (let i = 0; i < actor.tinted.length; i++) {
              const j = base + actor.tinted[i];
              nodeF32[j] = r; nodeF32[j+1] = g; nodeF32[j+2] = b;
            }
          }
        }
      }
      const list =
        li === 0 ? staticMeshes :
        li === 1 ? opaqueMeshes :
        li === 2 ? transparentMeshes :
        li === 3 ? additiveMeshes :
        additiveSprites;
      for (let i = 0, len = list.length; i < len; i++) {
        const anyMesh = list[i] as any;
        if (anyMesh.isSprite) {
          const m = anyMesh.material;
          const opacity = m.opacity;
          if (opacity < 0.004) continue;
          if (billboardSlot === undefined || nodeCount >= MAX_NODES) {
            dropped++;
            continue;
          }
          const e = anyMesh.matrixWorld.elements;
          const sx = (e[1] === 0 && e[2] === 0) ? Math.abs(e[0]) : Math.hypot(e[0], e[1], e[2]);
          const sy = (e[4] === 0 && e[6] === 0) ? Math.abs(e[5]) : Math.hypot(e[4], e[5], e[6]);
          const sz = (e[8] === 0 && e[9] === 0) ? Math.abs(e[10]) : Math.hypot(e[8], e[9], e[10]);
          const f = nodeCount++ * NODE_F32_STRIDE;
          const sFlags = FLAG_LINEAR | FLAG_BLEND | (m.blending === THREE.AdditiveBlending ? FLAG_ADDITIVE : 0);
          nodeU32[f] = ((billboardSlot & 0xffff) | (6 << 16) | (sFlags << 24)) >>> 0;
          nodeF32[f + 1] = b00 * sx; nodeF32[f + 2] = b01 * sx; nodeF32[f + 3] = b02 * sx; nodeF32[f + 4] = 0;
          nodeF32[f + 5] = b10 * sy; nodeF32[f + 6] = b11 * sy; nodeF32[f + 7] = b12 * sy; nodeF32[f + 8] = 0;
          nodeF32[f + 9] = b20 * sz; nodeF32[f + 10] = b21 * sz; nodeF32[f + 11] = b22 * sz; nodeF32[f + 12] = 0;
          nodeF32[f + 13] = e[12];   nodeF32[f + 14] = e[13];   nodeF32[f + 15] = e[14];   nodeF32[f + 16] = 1;
          const mc = m.color;
          nodeF32[f + 17] = mc.r; nodeF32[f + 18] = mc.g; nodeF32[f + 19] = mc.b;
          nodeF32[f + 20] = 0;    nodeF32[f + 21] = 0;    nodeF32[f + 22] = 0;
          nodeF32[f + 23] = 0;    nodeF32[f + 24] = 1;    nodeF32[f + 25] = opacity;
          continue;
        }
        let meta = anyMesh._sokolMeta;
        if (!meta || meta.cacheGen !== cacheGen || meta.mat !== anyMesh.material || meta.geo !== anyMesh.geometry) {
          meta = getMeta(anyMesh);
          if (!meta) continue;
        }
        const mat = meta.mat;
        const u = meta.hasUniforms ? mat.uniforms : null;
        const opacity = u ? mat.opacity * (u.uOpacity?.value ?? u.uGlow?.value ?? u.uPower?.value ?? 1) : mat.opacity;
        if (opacity <= 0) continue;

        const meshId = meta.meshId;
        if (meshId < 0 || nodeCount >= MAX_NODES) {
          dropped += meta.isInstanced ? anyMesh.count : 1;
          continue;
        }
        const header =
          shadeOverride === null || meta.isShadowMat
            ? (shadows ? meta.header1 : meta.header0)
            : (((meshId & 0xffff) | ((shadeOverride & 0xff) << 16) | (((meta.staticFlags | (shadows ? meta.castRecv : 0)) & 0xff) << 24)) >>> 0);

        const color = u ? (u.uColor?.value ?? mat.color) : mat.color;
        const ar = color ? color.r : 1, ag = color ? color.g : 1, ab = color ? color.b : 1;
        let er = 0.0, eg = 0.0, eb = 0.0;
        if (meta.hasEmissive) {
          const em = mat.emissive;
          const ei = mat.emissiveIntensity;
          const eScale = typeof ei === "number" ? ei : 1.0;
          er = em.r * eScale; eg = em.g * eScale; eb = em.b * eScale;
        }
        const metal = meta.metal;
        const rough = meta.rough;

        if (meta.isInstanced) {
          const im = anyMesh as THREE.InstancedMesh;
          const cnt = Math.min(im.count, MAX_NODES - nodeCount);
          dropped += im.count - cnt;
          if (cnt <= 0) continue;
          const we = im.matrixWorld.elements;
          const w0 = we[0], w1 = we[1], w2 = we[2], w3 = we[3];
          const w4 = we[4], w5 = we[5], w6 = we[6], w7 = we[7];
          const w8 = we[8], w9 = we[9], w10 = we[10], w11 = we[11];
          const w12 = we[12], w13 = we[13], w14 = we[14], w15 = we[15];
          const weIsIdent =
            w0 === 1 && w5 === 1 && w10 === 1 &&
            w12 === 0 && w13 === 0 && w14 === 0 &&
            w1 === 0 && w2 === 0 && w4 === 0 && w6 === 0 && w8 === 0 && w9 === 0;
          const imArr = im.instanceMatrix.array as Float32Array;
          const icArr = im.instanceColor ? (im.instanceColor.array as Float32Array) : null;
          let f = nodeCount * NODE_F32_STRIDE;
          nodeCount += cnt;
          if (weIsIdent) {
            for (let k = 0; k < cnt; k++, f += NODE_F32_STRIDE) {
              const o = k * 16;
              nodeU32[f] = header;
              nodeF32[f + 1]  = imArr[o];      nodeF32[f + 2]  = imArr[o + 1];  nodeF32[f + 3]  = imArr[o + 2];  nodeF32[f + 4]  = imArr[o + 3];
              nodeF32[f + 5]  = imArr[o + 4];  nodeF32[f + 6]  = imArr[o + 5];  nodeF32[f + 7]  = imArr[o + 6];  nodeF32[f + 8]  = imArr[o + 7];
              nodeF32[f + 9]  = imArr[o + 8];  nodeF32[f + 10] = imArr[o + 9];  nodeF32[f + 11] = imArr[o + 10]; nodeF32[f + 12] = imArr[o + 11];
              nodeF32[f + 13] = imArr[o + 12]; nodeF32[f + 14] = imArr[o + 13]; nodeF32[f + 15] = imArr[o + 14]; nodeF32[f + 16] = imArr[o + 15];
              if (icArr) {
                const co = k * 3;
                nodeF32[f + 17] = ar * icArr[co];
                nodeF32[f + 18] = ag * icArr[co + 1];
                nodeF32[f + 19] = ab * icArr[co + 2];
              } else {
                nodeF32[f + 17] = ar; nodeF32[f + 18] = ag; nodeF32[f + 19] = ab;
              }
              nodeF32[f + 20] = er; nodeF32[f + 21] = eg; nodeF32[f + 22] = eb;
              nodeF32[f + 23] = metal; nodeF32[f + 24] = rough; nodeF32[f + 25] = opacity;
            }
          } else {
            for (let k = 0; k < cnt; k++, f += NODE_F32_STRIDE) {
              const o = k * 16;
              const m0 = imArr[o], m1 = imArr[o + 1], m2 = imArr[o + 2], m3 = imArr[o + 3];
              const m4 = imArr[o + 4], m5 = imArr[o + 5], m6 = imArr[o + 6], m7 = imArr[o + 7];
              const m8 = imArr[o + 8], m9 = imArr[o + 9], m10 = imArr[o + 10], m11 = imArr[o + 11];
              const m12 = imArr[o + 12], m13 = imArr[o + 13], m14 = imArr[o + 14], m15 = imArr[o + 15];
              nodeU32[f] = header;
              nodeF32[f + 1]  = w0 * m0 + w4 * m1 + w8 * m2 + w12 * m3;
              nodeF32[f + 2]  = w1 * m0 + w5 * m1 + w9 * m2 + w13 * m3;
              nodeF32[f + 3]  = w2 * m0 + w6 * m1 + w10 * m2 + w14 * m3;
              nodeF32[f + 4]  = w3 * m0 + w7 * m1 + w11 * m2 + w15 * m3;
              nodeF32[f + 5]  = w0 * m4 + w4 * m5 + w8 * m6 + w12 * m7;
              nodeF32[f + 6]  = w1 * m4 + w5 * m5 + w9 * m6 + w13 * m7;
              nodeF32[f + 7]  = w2 * m4 + w6 * m5 + w10 * m6 + w14 * m7;
              nodeF32[f + 8]  = w3 * m4 + w7 * m5 + w11 * m6 + w15 * m7;
              nodeF32[f + 9]  = w0 * m8 + w4 * m9 + w8 * m10 + w12 * m11;
              nodeF32[f + 10] = w1 * m8 + w5 * m9 + w9 * m10 + w13 * m11;
              nodeF32[f + 11] = w2 * m8 + w6 * m9 + w10 * m10 + w14 * m11;
              nodeF32[f + 12] = w3 * m8 + w7 * m9 + w11 * m10 + w15 * m11;
              nodeF32[f + 13] = w0 * m12 + w4 * m13 + w8 * m14 + w12 * m15;
              nodeF32[f + 14] = w1 * m12 + w5 * m13 + w9 * m14 + w13 * m15;
              nodeF32[f + 15] = w2 * m12 + w6 * m13 + w10 * m14 + w14 * m15;
              nodeF32[f + 16] = w3 * m12 + w7 * m13 + w11 * m14 + w15 * m15;
              if (icArr) {
                const co = k * 3;
                nodeF32[f + 17] = ar * icArr[co];
                nodeF32[f + 18] = ag * icArr[co + 1];
                nodeF32[f + 19] = ab * icArr[co + 2];
              } else {
                nodeF32[f + 17] = ar; nodeF32[f + 18] = ag; nodeF32[f + 19] = ab;
              }
              nodeF32[f + 20] = er; nodeF32[f + 21] = eg; nodeF32[f + 22] = eb;
              nodeF32[f + 23] = metal; nodeF32[f + 24] = rough; nodeF32[f + 25] = opacity;
            }
          }
        } else {
          const f = nodeCount++ * NODE_F32_STRIDE;
          nodeU32[f] = header;
          const e = anyMesh.matrixWorld.elements;
          nodeF32[f + 1]  = e[0];  nodeF32[f + 2]  = e[1];  nodeF32[f + 3]  = e[2];  nodeF32[f + 4]  = e[3];
          nodeF32[f + 5]  = e[4];  nodeF32[f + 6]  = e[5];  nodeF32[f + 7]  = e[6];  nodeF32[f + 8]  = e[7];
          nodeF32[f + 9]  = e[8];  nodeF32[f + 10] = e[9];  nodeF32[f + 11] = e[10]; nodeF32[f + 12] = e[11];
          nodeF32[f + 13] = e[12]; nodeF32[f + 14] = e[13]; nodeF32[f + 15] = e[14]; nodeF32[f + 16] = e[15];
          nodeF32[f + 17] = ar; nodeF32[f + 18] = ag; nodeF32[f + 19] = ab;
          nodeF32[f + 20] = er; nodeF32[f + 21] = eg; nodeF32[f + 22] = eb;
          nodeF32[f + 23] = metal; nodeF32[f + 24] = rough; nodeF32[f + 25] = opacity;
        }
      }
      if (li === 0 && canBuildStaticCache && nodeCount > 0) {
        this.staticCount = nodeCount;
        this.staticCacheKey = cacheKey;
        this.staticValid = true;
      }
    }

    if (lights.length === 0) {
      lights.push(
        { dir: [0.46, 0.78, 0.42], color: [1.0, 0.94, 0.82], intensity: 1.25 },
        { dir: [-0.62, 0.35, -0.54], color: [0.45, 0.68, 1.0], intensity: 0.48 },
      );
    }
    const target = opts.target
      ? opts.target
      : _tmpTarget.set(0, 0, -1).applyQuaternion(camera.quaternion).add(camera.position);
    const f = this.header, u = this.words;
    const cp = camera.position, cu = camera.up;
    f[0] = cp.x; f[1] = cp.y; f[2] = cp.z;
    f[3] = target.x; f[4] = target.y; f[5] = target.z;
    f[6] = cu.x; f[7] = cu.y; f[8] = cu.z;
    f[9] = camera.fov || 45;
    f[10] = camera.near || 0.05;
    f[11] = camera.far || 80;
    u[12] = opts.bgTop ?? 0xff112542;
    u[13] = opts.bgBottom ?? 0xff06101e;
    u[14] = opts.showGrid ? 1 : 0;
    f[15] = opts.timeSec ?? 0;
    f[16] = skyR; f[17] = skyG; f[18] = skyB;
    f[19] = gndR; f[20] = gndG; f[21] = gndB;
    for (let i = 0; i < 4; i++) {
      const light = lights[i], offset = 22 + i * 8;
      u[offset] = light ? 1 : 0;
      if (!light) continue;
      f[offset + 1] = light.dir[0]; f[offset + 2] = light.dir[1]; f[offset + 3] = light.dir[2];
      f[offset + 4] = light.color[0]; f[offset + 5] = light.color[1]; f[offset + 6] = light.color[2];
      f[offset + 7] = light.intensity;
    }
    const actorFlag = this.actors.length ? 0x40000000 : 0;
    if (particles.length && billboardSlot !== undefined && typeof (host as any).sendBytes === "function") {
      if (actorFlag && dropped) return this.retryOrdinary(camera, opts);
      const submitted = this.sendPoints(nodeCount, billboardSlot, [b00,b01,b02,b10,b11,b12,b20,b21,b22], actorFlag);
      if (submitted >= 0) {
        this.stats.nativeFrame = true;
        this.stats.nodesDropped = dropped;
        this.stats.nodesSubmitted = this.stats.drawCalls = submitted - transforms;
        return SokolThreeRenderer.RESOLVED;
      }
    }
    // Decorative particles yield capacity to actors, HP bars and controls.
    if (billboardSlot !== undefined) {
      for (let pi = 0; pi < particles.length; pi++) {
        const pts = particles[pi];
        const a = pts.geometry.attributes;
        if (!a.aSize || !a.aAlpha || !a.aColor) continue;
        const n = Math.min(pts.geometry.drawRange.count, a.position.count);
        if (n <= 0) continue;
        const pe = pts.matrixWorld.elements;
        const m0 = pe[0], m1 = pe[1], m2 = pe[2];
        const m4 = pe[4], m5 = pe[5], m6 = pe[6];
        const m8 = pe[8], m9 = pe[9], m10 = pe[10];
        const m12 = pe[12], m13 = pe[13], m14 = pe[14];
        const isIdent =
          m0 === 1 && m5 === 1 && m10 === 1 &&
          m12 === 0 && m13 === 0 && m14 === 0 &&
          m1 === 0 && m2 === 0 && m4 === 0 && m6 === 0 && m8 === 0 && m9 === 0;
        const posArr = a.position.array as Float32Array;
        const colArr = a.aColor.array as Float32Array;
        const sizeArr = a.aSize.array as Float32Array;
        const alphaArr = a.aAlpha.array as Float32Array;
        const pFlags = FLAG_LINEAR | FLAG_BLEND | (pts.material.blending === THREE.AdditiveBlending ? FLAG_ADDITIVE : 0);
        const pHeader = ((billboardSlot & 0xffff) | (6 << 16) | (pFlags << 24)) >>> 0;
        let f = nodeCount * NODE_F32_STRIDE;
        if (isIdent) {
          for (let i = 0; i < n; i++) {
            const op = alphaArr[i];
            if (op < 0.004) continue;
            if (nodeCount >= MAX_NODES) {
              dropped++;
              continue;
            }
            const s = sizeArr[i];
            const k3 = i * 3;
            nodeCount++;
            nodeU32[f] = pHeader;
            nodeF32[f + 1] = b00 * s; nodeF32[f + 2] = b01 * s; nodeF32[f + 3] = b02 * s; nodeF32[f + 4] = 0;
            nodeF32[f + 5] = b10 * s; nodeF32[f + 6] = b11 * s; nodeF32[f + 7] = b12 * s; nodeF32[f + 8] = 0;
            nodeF32[f + 9] = b20;     nodeF32[f + 10] = b21;    nodeF32[f + 11] = b22;    nodeF32[f + 12] = 0;
            nodeF32[f + 13] = posArr[k3]; nodeF32[f + 14] = posArr[k3 + 1]; nodeF32[f + 15] = posArr[k3 + 2]; nodeF32[f + 16] = 1;
            nodeF32[f + 17] = colArr[k3]; nodeF32[f + 18] = colArr[k3 + 1]; nodeF32[f + 19] = colArr[k3 + 2];
            nodeF32[f + 20] = 0; nodeF32[f + 21] = 0; nodeF32[f + 22] = 0;
            nodeF32[f + 23] = 0; nodeF32[f + 24] = 1; nodeF32[f + 25] = op;
            f += NODE_F32_STRIDE;
          }
        } else {
          const scale = Math.hypot(m0, m1, m2);
          for (let i = 0; i < n; i++) {
            const op = alphaArr[i];
            if (op < 0.004) continue;
            if (nodeCount >= MAX_NODES) {
              dropped++;
              continue;
            }
            const s = sizeArr[i] * scale;
            const k3 = i * 3;
            const px = posArr[k3], py = posArr[k3 + 1], pz = posArr[k3 + 2];
            nodeCount++;
            nodeU32[f] = pHeader;
            nodeF32[f + 1] = b00 * s; nodeF32[f + 2] = b01 * s; nodeF32[f + 3] = b02 * s; nodeF32[f + 4] = 0;
            nodeF32[f + 5] = b10 * s; nodeF32[f + 6] = b11 * s; nodeF32[f + 7] = b12 * s; nodeF32[f + 8] = 0;
            nodeF32[f + 9] = b20;     nodeF32[f + 10] = b21;    nodeF32[f + 11] = b22;    nodeF32[f + 12] = 0;
            nodeF32[f + 13] = m0 * px + m4 * py + m8 * pz + m12;
            nodeF32[f + 14] = m1 * px + m5 * py + m9 * pz + m13;
            nodeF32[f + 15] = m2 * px + m6 * py + m10 * pz + m14;
            nodeF32[f + 16] = 1;
            nodeF32[f + 17] = colArr[k3]; nodeF32[f + 18] = colArr[k3 + 1]; nodeF32[f + 19] = colArr[k3 + 2];
            nodeF32[f + 20] = 0; nodeF32[f + 21] = 0; nodeF32[f + 22] = 0;
            nodeF32[f + 23] = 0; nodeF32[f + 24] = 1; nodeF32[f + 25] = op;
            f += NODE_F32_STRIDE;
          }
        }
      }
    }

    if (actorFlag && dropped) return this.retryOrdinary(camera, opts);
    u[54] = nodeCount | actorFlag;
    const method = "ewok.subsurface.renderFrame";
    const native = (host as any).sendBytes?.(
      method, this.subId, this.packet.subarray(0, FRAME_HEADER + nodeCount * NODE_BYTES),
    ) === true;

    if (actorFlag && !native) return this.retryOrdinary(camera, opts);
    nodeCount -= transforms;
    this.stats.nativeFrame = native;
    this.stats.nodesDropped = dropped;
    this.stats.nodesSubmitted = nodeCount;
    this.stats.drawCalls = nodeCount;

    if (!native) {
      return host.call(method, {
        id: this.subId,
        camera: {
          pos: [cp.x, cp.y, cp.z],
          target: [target.x, target.y, target.z],
          up: [cu.x, cu.y, cu.z],
          fov: f[9], near: f[10], far: f[11],
        },
        bgTop: u[12],
        bgBottom: u[13],
        showGrid: !!opts.showGrid,
        time: opts.timeSec ?? 0,
        ambientSky: [skyR, skyG, skyB],
        ambientGround: [gndR, gndG, gndB],
        lights,
        nodesB64: bytesToBase64(nodeU8, nodeCount * NODE_BYTES),
      }).then(() => undefined);
    }
    return SokolThreeRenderer.RESOLVED;
  }

  private retryOrdinary(camera: THREE.PerspectiveCamera, opts: SokolThreeRenderOptions) {
    // Old hosts reject the extension. Never send local poses to the JSON path.
    this.useActors = false;
    this.rendering = false;
    return this.render(this.currentScene, camera, opts);
  }
}

export { THREE };
