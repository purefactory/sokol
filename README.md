# Sokol for EwokOS

This directory is the project root. The `ssc_*` C scene API and `sdesk_*`
offscreen context API do not depend on a desktop, NSH or a window system.
The desktop owns the HTD5 shared-memory bridge, pacing and presentation.
The library owns scene resources, transforms, culling and rendering.

## EwokOS project

With a built board SDK and the matching cross compiler on PATH, place this
directory at `ewokos/projects/sokol` and register `sokol` before `nshdesk`
in the parent project's build order. Build the library before desktop:

```sh
make -C projects/sokol ARCH=aarch64 HW=virt
```

`libs/sokol`, `bin/sokolbench`, and `apps/sokol3d-demo` use `projects/make.inc`
and the selected architecture's `make.rule`. Outputs are
`$(SDK_DIR)/include/sokol/`, `$(SDK_DIR)/lib/libsokol.a`,
`$(SDK_DIR)/rootfs/bin/sokolbench`, and the native EwokOS `libx` interactive
3D showcase app `$(SDK_DIR)/rootfs/apps/sokol3d-demo/sokol3d-demo` (runs
natively on EwokOS `/dev/x` with zero `ewokos-desktop` dependency, and also
under `ewokos-desktop` via `xdeskd`).

### Automatic hardware GPU backend on real EwokOS boards

On GPU-capable EwokOS targets (`PGL_G3D=yes` — Raspberry Pi 4 V3D 4.2,
Raspberry Pi 5 V3D 7.1, Qualcomm 8gen3 Adreno, NVIDIA Orin Nano/NX GA10B,
Moore Threads MTT E300, AMD Strix Halo), when `projects/opengl` has staged
`libEGL.a` and `libGLESv2.a` into `$(SDK_DIR)/lib/`, `ewok_gpu.mk`
automatically compiles `src/backends/backend_ewok_gles.c` (`-DSDESK_EWOK_GLES=1`)
into `libsokol.a`. At runtime, `SDESK_BACKEND_AUTO`:

1. Probes `g2d_get_version()` — targets with no 3D GPU offload (`ver=0` such as
   QEMU `virt`, or `ver=21` VideoCore IV on Pi 3 / Pi Zero 2 W) decline with
   zero EGL overhead and run on **`Sokol SW (AArch64 NEON)`**.
2. On 3D-GPU targets, creates an offscreen EGL pbuffer surface, compiles
   hardware-GPU-eligible GLSL ES 1.00 shaders (`gouraud_color` + `texcol`),
   and verifies `glGpuActiveEWOK() != 0`. If the board GPU accepts the shaders,
   rendering automatically runs on the hardware GPU with coalesced draw
   batches; if the GPU is disabled or declines at runtime (e.g. Orin without
   `GA10B_ENABLE=1`), it falls back automatically to **`Sokol SW (AArch64 NEON)`**.

Pass `SOKOL_EWOK_GLES=0` to force a pure SW build or `SOKOL_EWOK_GLES=1` to
force-include the GLES2 backend. On macOS / Linux / Unkernel hosts, build with
`make host-gpu` / `SOKOL_GPU=1` for automatic Vulkan / Metal / WebGPU / GLES3
hardware GPU selection.
To test from another checkout without installing anything into that SDK,
run from this directory:

```sh
make PROJS_ROOT_DIR=/path/to/ewokos/projects ARCH=aarch64 HW=virt \
     SOKOL_STAGE=build/stage all
```

`gfx-vulkan` is an optional, **separate** archive (`libsokol_gfx_vk.a`) for
low-level `sg_*` applications. It uses the sibling Vulkan project's headers.
Link it with `-lvulkan`, provide a Vulkan device and attachments, and use
`<sokol/sokol_gfx.h>` for custom buffers, shaders, pipelines and passes.
Do not link both archives: the default scene library contains a dummy `sg_*`
implementation. Building the optional archive does not accelerate `ssc_render`
on an EwokOS target. Hardware execution also depends on the target's driver.

The desktop locates this tree under `libs/libsokol` or as a sibling
`../sokol`; `LIBSOKOL_DIR` overrides the path. In sibling projects mode
the desktop consumes the staged SDK archive without reinstalling it.
`sources.mk` and `host.mk` keep the two builds on the same source list.

## Native C usage

```c
#include <sokol/sokol_scene.h>

/* Supply a writable 1280 x 720 ARGB8888 array. */
bool draw_box(uint32_t *pixels) {
    static ssc_scene_t scene;  /* avoid large inline storage on a small stack */
    ssc_mesh_t mesh;
    sdesk_config_t cfg = {.width = 1280, .height = 720, .headless = true};
    sdesk_ctx_t *ctx = sdesk_create(&cfg);
    if (!ctx) return false;
    ssc_scene_init(&scene);
    ssc_mesh_init(&mesh);
    bool ok = ssc_mesh_build_box(&mesh, 1, 1, 1, 1, sm_v3(1,1,1)) &&
              ssc_scene_add_node(&scene, &mesh, ssc_material_default()) >= 0 &&
              ssc_render(ctx, &scene, pixels, NULL);
    ssc_scene_free(&scene);
    ssc_mesh_free(&mesh);
    sdesk_destroy(ctx);
    return ok;
}
```

For an animation, keep the context, scene and mesh alive across frames.
Recompile C clients when upgrading: the scene, mesh, material and stats
layouts changed. HTD5 retains 2,048 nodes and four lights.

* Do not shallow-copy initialized scenes. `ssc_scene_reserve` grows the
  inline 2,048 slots to at most 65,535 and invalidates node pointers.
  Up to 16 directional lights are available; slot zero owns the shadow map.
* `ssc_mesh_bind` borrows validated vertex and 16- or 32-bit index buffers.
  Call `ssc_mesh_touch` after editing vertices; rebind to validate new indices.
  `ssc_texture_bind` borrows packed ARGB8888; rebind after editing the pixels.
  Sampling uses nearest/clamp and modulates RGB; material opacity controls alpha.
  Keep resources alive while referenced by nodes. GPU uploads are cached.
* `sokol_pass.h` records instance batches with `ssc_record_pass`. Its optional
  callbacks run on the CPU, per instance or when baking a procedural texture.
  `sokol_world.h` offers BVH collection in submission order, distance LOD,
  TRS animation, joint transforms and four-weight CPU skinning. Refit after
  changing bounds or transforms; rebuild when node membership/order changes.
* Mesh front faces are counterclockwise when viewed from outside. The C
  shape builders convert `sokol_shape` indices at import, not at draw time.
  Do not reverse indices on upload or make materials double-sided to compensate.
* `ssc_render` waits for the current ARGB8888 frame. Alternatively call
  `ssc_submit`, do independent CPU work, then `ssc_acquire` and `ssc_release`.
  One frame may be pending per context. Use `view.stride_pixels`, not width,
  when reading mapped rows. The view expires on release. CPU renders inline.
  An asynchronous map failure returns false; resubmit for a new frame.
* A submission identical to the previous ones returns the retained image
  instead of rendering, on every backend, and sets `stats.frame_reused`.
  The other counters then describe the retained frame. Inputs are compared
  exactly, except that vertex and texel contents are represented by their
  generation: an edit without `ssc_mesh_touch` or `ssc_texture_bind` is not
  seen. `time_sec` counts only while an animated material is visible.
  If the previous image is still displayed, `ssc_render_if_changed` can
  leave the back buffer untouched on a hit. In that case **do not swap**.
* For an order-independent opaque batch of at least 256 instances sharing
  mesh, texture and pipeline, `scene.gpu_culling = true` requests compute
  culling and indexed indirect drawing. Mixed batches, shadow passes and
  unsupported devices use CPU culling. Check `stats.indirect_draws`.
  Leave this off for mostly visible geometry unless measurements justify it.

## Host builds and benchmarks

Run from this directory (C11, pthreads and libm; GPU targets also need Cargo):

```sh
make host test
make bench ARGS="--backend sw --frames 31"
SDESK_BACKEND=webgpu make test-sokol-gpu
make bench-gpu ARGS="--backend webgpu --frames 31"
make bench-gpu ARGS="--backend webgpu --gpu-cull --triangles 1000000"
```

`sokolbench` animates 500, 2,500 or 5,000 instances of one 200-triangle
mesh, without AA or shadows. It checks the selected backend and frame
contents. Timings cover synchronous offscreen rendering including GPU
readback, excluding animation updates and presentation. `--static` adds
frozen-pose runs, which measure whole-frame reuse rather than rendering. `--gpu-cull` rejects fallback to direct draws.

## Desktop integration (commands from the desktop checkout)

* `make test` exercises the portable C / AArch64 NEON and Sokol dummy paths.
  The default EwokOS and static Unkernel builds have no GPU dependencies.
* `make build/host/desk-sokol3d-gpu` builds the native POSIX renderer.
  `make test-sokol-gpu` requires a real hardware adapter and fails on CPU
  fallback. Set `SDESK_BACKEND=vulkan`, `gles3`, `webgpu` or `metal` to
  test a particular path. The test checks the selected backend, actual
  pixels (including non-aligned row pitches), instancing, mesh invalidation,
  material modes, AA, resize, switching and failure recovery.
* `make BOARD=linux-unkernel build/linux/aarch64/desk-sokol3d-gpu` builds the
  native ARM64 renderer. `make BOARD=linux-unkernel SOKOL_GPU=1 linux-rootfs`
  stages it as `/bin/desk-sokol3d`. Requires Rust's `aarch64-unknown-linux-musl`
  target, Zig, and **a destination system with `/lib/ld-musl-aarch64.so.1`**.
  Supply that loader and musl-compatible Vulkan loader/ICD or EGL/GLES drivers
  in the destination rootfs. They are not bundled. Without the dynamic loader
  the binary cannot start; use the default static build for such systems.
  With a loader but no usable adapter it falls back to CPU.

`auto` uses native WebGPU (`wgpu`) on a hardware adapter. This is not a
JavaScript `navigator.gpu` binding. `vulkan`, `gles3` and `metal` restrict
the physical API. On macOS Vulkan and GLES3 require separate compatible
runtimes (e.g. MoltenVK with a Vulkan loader, or ANGLE). A desktop GL
context is not reported as GLES3. `neon` is an alias of `sw`; on targets
without NEON the portable C path is used. QEMU `ramfb` alone provides no
3D device: a GPU on the host does not imply GPU access in the guest.

The initial application request takes precedence over `SDESK_BACKEND`.
If startup fails the context uses `sw`. Runtime `backend <id>` switches
are transactional: an unavailable explicit API leaves the old context active.
For Canyon Guard use `backend value=vulkan`, `backend value=webgpu`,
`backend value=gles3`, `backend value=neon` or `backend value=auto`. Read
`backendId`, `gpuAccel` and `gpuDriver` from the next status update to
confirm the actual path. `hwCaps` describes enumerated adapters, not the
currently executing path. `sokolGfx` only describes upstream `sg_*` state.

## Frame timing

Canyon Guard publishes the latest scene every 8 ms. The native renderer
paces to `targetFps` (120 by default) with fractional microseconds carried
across frames. With two buffers it can render while the compositor reads
the preceding frame, but waits for completion before committing again.
`fps` counts matching Desk `FRAME_DONE` events over an elapsed interval,
not scene updates (`sourceFps`), attempted commits or monitor scanouts.
`reusedFps` counts unchanged ticks separately. A static scene may report
`fps: 0, reusedFps: 120`: no new frame was rendered or committed.
A GPU frame is submitted without waiting and collected on the next pass of
the loop. If another scene is already due, it is prepared in between. The
CPU backend draws directly into the surface, which saves a copy.
`drawUs` is the latest render time, not an average or an end-to-end latency.
Compare it with the 8,333 µs budget at the reported `renderWidth` and
`renderHeight`. QEMU `ramfb` results measure the guest CPU and compositor.

For a visible-window comparison in the embedding desktop project, build
`make BOARD=linux-unkernel build/linux/aarch64/{sokol-window-bench,desk-sokol3d}`
from its root (bash/zsh). Copy both binaries to the guest and run
`DESK_SOCKET=/run/desk/desk.sock ./sokol-window-bench ./desk-sokol3d`.
Use the **same client binary** for each renderer. Check that the window,
green ground and cast shadows are visible. After 40 warm-up poses the
client measures 180 identical animation steps, holds the pose for five
seconds, then resumes. ACK intervals measure producer backpressure, not
scanout. Ignore status intervals straddling phase changes.

## Implementation notes

* `src/frame_cache.c` decides on reuse before any backend runs. A moving
  scene costs it a comparison of the globals and of the node that changed
  last; all nodes are recorded only after that node has stopped.
* The software renderer transforms a mesh, culls its triangles in blocks of
  256 and lights only the vertices of the survivors, four at a time. Shadow
  casters take the same parallel bin and raster stages with depth only.
  Strips merge the workers' bins by node, so surfaces at equal depth resolve
  in submission order and do not flicker with thread timing.
* `src/backends/simd4.h` holds the vector code for all CPUs. It avoids
  instructions that are slow under translation (Unkernel, QEMU TCG).
* The pool uses every core up to four and half of the rest, at most eight
  threads. `SDESK_THREADS` overrides this.
* The software renderer clears and draws each strip on the same worker.
  It caches a contiguous group of large opaque shadow receivers after
  two matching submissions. Depth, unshadowed lighting and a reverse
  index from 8×8 shadow tiles let moving casters update affected pixels
  without rerasterizing the terrain. The optional layer is bounded to
  42 MiB. Changes to camera, geometry, lighting or projection invalidate
  it; oversized targets and allocation failures use normal rasterization.
* `src/backends/backend_iface.h` shares camera transforms and bounds tests.
  `backend_gpu.c` packs a private POD frame for `gpu/src/lib.rs`; change the
  C/Rust layout assertions and `pipeline.rs` attribute declarations together.
  C owns all source arrays until render or submit returns.
* All GPU drivers use `scene.wgsl`. Per-instance vertex attributes avoid
  storage-buffer and base-instance requirements on GLES3. Opaque instances
  are batched by pipeline and mesh; blended draws retain submission order.
  Wireframe uses line indices. The depth-only shadow pass includes casters
  outside the camera frustum. Edge filtering and 2×2 SSAA resolve on GPU.
* The device, pipelines, buffers and targets persist across frames. Inactive
  meshes stay cached for up to 30 frames within a 16 MiB buffer budget.
  The shadow pass is skipped when the light projection and the ordered
  caster mesh revisions and transforms are unchanged.
  The framebuffer is still CPU-addressable:
  Desk requires staging-buffer readback, not zero-copy presentation.
  `drawUs` includes the synchronous wait. GPU triangle counts are before
  hardware clipping and any compute culling; `trianglesReused` tracks cached
  mesh buffers (prepared triangle bins on CPU). `drawCalls` counts geometry
  batches including shadows, not fullscreen passes.
* In `ssc_render`, a failed submission, map, lost device or unsupported target causes a
  same-frame CPU redraw. The context stays on CPU until explicitly retried
  (`backend auto`). The dummy test backend never advertises acceleration.
