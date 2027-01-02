use crate::cull::{Culler, Frustum};
use crate::external::{ExternalBridge, ExternalFrame};
use crate::{
    CAST, Draw, Globals, INDEX32, Instance, SHADOW_ONLY, WIRE, block_on,
    pipeline::*,
    resources::{Materials, indices},
};
use std::{
    collections::HashMap,
    slice,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use wgpu::{util::DeviceExt, *};

fn texture(
    device: &Device,
    w: u32,
    h: u32,
    format: TextureFormat,
    usage: TextureUsages,
) -> Texture {
    device.create_texture(&TextureDescriptor {
        label: None,
        size: Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: usage | TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    })
}

const READBACK_SLOTS: usize = 2;

struct ReadbackSlot {
    /* view must be declared before staging so it is dropped before the buffer. */
    view: Option<BufferView>,
    pending: Option<SubmissionIndex>,
    staging: Buffer,
    mapped: Arc<AtomicBool>,
}

impl ReadbackSlot {
    fn new(device: &Device, bytes: u64) -> Self {
        let staging = device.create_buffer(&BufferDescriptor {
            label: Some("ARGB readback"),
            size: bytes,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            view: None,
            pending: None,
            staging,
            mapped: Arc::new(AtomicBool::new(false)),
        }
    }
}

struct Targets {
    slots: [ReadbackSlot; READBACK_SLOTS],
    head: usize,
    tail: usize,
    in_flight: usize,
    size: (u32, u32, u32),
    output: Texture,
    color: TextureView,
    depth: TextureView,
    resolve: Option<(TextureView, BindGroup)>,
    pitch: u32,
}

impl Targets {
    fn new(device: &Device, layouts: &Layouts, size: (u32, u32, u32)) -> Option<Self> {
        let (w, h, aa) = size;
        let scale = if aa == 2 { 2 } else { 1 };
        let limits = device.limits();
        if w.max(h) > limits.max_texture_dimension_2d / scale {
            return None;
        }
        let pitch = (w * 4).next_multiple_of(COPY_BYTES_PER_ROW_ALIGNMENT);
        let bytes = u64::from(pitch) * u64::from(h);
        if bytes > limits.max_buffer_size {
            return None;
        }
        let output = texture(device, w, h, COLOR, TextureUsages::COPY_SRC);
        let view = output.create_view(&Default::default());
        let depth = texture(device, w * scale, h * scale, DEPTH, TextureUsages::empty())
            .create_view(&Default::default());
        let (color, resolve) = if aa == 0 {
            (view, None)
        } else {
            let color = texture(
                device,
                w * scale,
                h * scale,
                COLOR,
                TextureUsages::TEXTURE_BINDING,
            )
            .create_view(&Default::default());
            let group = device.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout: &layouts.resolve,
                entries: &[BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::TextureView(&color),
                }],
            });
            (color, Some((view, group)))
        };
        let slots = [
            ReadbackSlot::new(device, bytes),
            ReadbackSlot::new(device, bytes),
        ];
        Some(Self {
            slots,
            head: 0,
            tail: 0,
            in_flight: 0,
            size,
            output,
            color,
            depth,
            resolve,
            pitch,
        })
    }

    fn can_submit(&self) -> bool {
        self.in_flight < READBACK_SLOTS
            && self.slots[self.tail].view.is_none()
            && self.slots[self.tail].pending.is_none()
    }

    fn submit(&mut self, queue: &Queue, mut encoder: CommandEncoder) {
        let slot = &mut self.slots[self.tail];
        encoder.copy_texture_to_buffer(
            self.output.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &slot.staging,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.pitch),
                    rows_per_image: None,
                },
            },
            self.output.size(),
        );
        slot.pending = Some(queue.submit([encoder.finish()]));
        let slice = slot.staging.slice(..);
        let mapped = slot.mapped.clone();
        slice.map_async(MapMode::Read, move |status| {
            mapped.store(status.is_ok(), Ordering::Release);
        });
        self.tail = (self.tail + 1) % READBACK_SLOTS;
        self.in_flight += 1;
    }

    fn acquire(&mut self, device: &Device) -> Option<(*const u8, u32)> {
        if self.in_flight == 0 {
            return None;
        }
        let slot = &mut self.slots[self.head];
        let submission = slot.pending.take()?;
        let poll_ok = device
            .poll(PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(Duration::from_secs(3)),
            })
            .is_ok();
        let mapped_ok = slot.mapped.swap(false, Ordering::Acquire);
        if !poll_ok || !mapped_ok {
            self.head = (self.head + 1) % READBACK_SLOTS;
            self.in_flight -= 1;
            return None;
        }
        let view = match slot.staging.slice(..).get_mapped_range() {
            Ok(v) => v,
            Err(_) => {
                slot.staging.unmap();
                self.head = (self.head + 1) % READBACK_SLOTS;
                self.in_flight -= 1;
                return None;
            }
        };
        slot.view = Some(view);
        Some((slot.view.as_ref()?.as_ptr(), self.pitch))
    }

    fn release(&mut self) {
        if self.in_flight == 0 {
            return;
        }
        let slot = &mut self.slots[self.head];
        if slot.view.take().is_some() {
            slot.staging.unmap();
            self.head = (self.head + 1) % READBACK_SLOTS;
            self.in_flight -= 1;
        }
    }
}

struct Mesh {
    vertices: Buffer,
    indices: Buffer,
    lines: Option<Buffer>,
    signature: (u32, u32, u32, bool),
    idle_frames: u8,
}

// Keep recently culled geometry through camera jitter, with a hard limit
// on the extra memory. Active geometry never competes for this budget.
const IDLE_BYTES: u64 = 16 * 1024 * 1024;
const IDLE_FRAMES: u8 = 30;

#[derive(Clone, Copy, PartialEq)]
struct Caster {
    key: usize,
    signature: (u32, u32, u32, bool),
    model: [f32; 16],
}

impl From<&Draw> for Caster {
    fn from(draw: &Draw) -> Self {
        Self {
            key: draw.key,
            signature: (
                draw.generation,
                draw.vertex_count,
                draw.index_count,
                draw.flags & INDEX32 != 0,
            ),
            model: draw.instance.model,
        }
    }
}

fn upload(device: &Device, usage: BufferUsages, contents: &[u8]) -> Buffer {
    device.create_buffer_init(&util::BufferInitDescriptor {
        label: None,
        usage,
        contents,
    })
}

struct Batch {
    mesh: usize,
    material: usize,
    flags: u32,
    start: u32,
    end: u32,
}

struct ExternalTarget {
    overlay: Option<(Texture, BindGroup)>,
    /* surface must drop before bridge so wl_display outlives vkDestroySwapchainKHR. */
    surface: Surface<'static>,
    _bridge: Arc<ExternalBridge>,
    present_mode: PresentMode,
    alpha_mode: CompositeAlphaMode,
    configured: (u32, u32),
    size: (u32, u32, u32),
    color: Option<TextureView>,
    depth: Option<TextureView>,
    resolve_group: Option<BindGroup>,
}

impl ExternalTarget {
    fn ensure_targets(
        &mut self,
        device: &Device,
        layouts: &Layouts,
        size: (u32, u32, u32),
    ) -> Option<()> {
        let (w, h, aa) = size;
        let scale = if aa == 2 { 2 } else { 1 };
        let limits = device.limits();
        if w == 0 || h == 0 || w.max(h) > limits.max_texture_dimension_2d / scale {
            return None;
        }
        if self.configured != (w, h) {
            self.surface.configure(
                device,
                &SurfaceConfiguration {
                    usage: TextureUsages::RENDER_ATTACHMENT,
                    format: EXTERNAL_COLOR,
                    width: w,
                    height: h,
                    present_mode: self.present_mode,
                    desired_maximum_frame_latency: 2,
                    alpha_mode: self.alpha_mode,
                    view_formats: vec![],
                    color_space: SurfaceColorSpace::Auto,
                },
            );
            self.configured = (w, h);
        }
        if self.size != size || self.color.is_none() {
            let color = texture(
                device,
                w * scale,
                h * scale,
                COLOR,
                TextureUsages::TEXTURE_BINDING,
            )
            .create_view(&Default::default());
            let depth = texture(device, w * scale, h * scale, DEPTH, TextureUsages::empty())
                .create_view(&Default::default());
            let group = device.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout: &layouts.resolve,
                entries: &[BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::TextureView(&color),
                }],
            });
            self.color = Some(color);
            self.depth = Some(depth);
            self.resolve_group = Some(group);
            self.size = size;
        }
        Some(())
    }
}

pub struct Renderer {
    pub compute: bool,
    culler: Option<Culler>,
    external: Option<ExternalTarget>,
    instance: wgpu::Instance,
    external_bridge: Option<Arc<ExternalBridge>>,
    adapter: Adapter,
    device: Device,
    queue: Queue,
    failed: Arc<AtomicBool>,
    layouts: Layouts,
    pipelines: HashMap<u32, RenderPipeline>,
    globals: Buffer,
    uniform_group: BindGroup,
    shadow: TextureView,
    shadow_group: BindGroup,
    targets: Option<Targets>,
    meshes: HashMap<usize, Mesh>,
    materials: Materials,
    instances: Vec<Instance>,
    instance_buffer: Buffer,
    batches: Vec<Batch>,
    shadow_matrix: [f32; 16],
    casters: Vec<Caster>,
}

impl Renderer {
    pub fn new(
        instance: wgpu::Instance,
        external_bridge: Option<Arc<ExternalBridge>>,
        adapter: Adapter,
        width: u32,
        height: u32,
    ) -> Option<Self> {
        let compute = Culler::supported(&adapter);
        let limits = if compute {
            Limits::downlevel_defaults()
        } else {
            Limits::downlevel_webgl2_defaults()
        }
        .using_resolution(adapter.limits());
        if width.max(height) > limits.max_texture_dimension_2d {
            return None;
        }
        let (device, queue) = block_on(adapter.request_device(&DeviceDescriptor {
            required_limits: limits,
            ..Default::default()
        }))
        .ok()?;
        let failed = Arc::new(AtomicBool::new(false));
        let error = failed.clone();
        device.on_uncaptured_error(Arc::new(move |e| {
            if !error.swap(true, Ordering::Relaxed) {
                eprintln!("sdesk GPU: {e}");
            }
        }));
        let lost = failed.clone();
        device.set_device_lost_callback(move |_, _| lost.store(true, Ordering::Relaxed));
        let layouts = Layouts::new(&device);
        let globals = device.create_buffer(&BufferDescriptor {
            label: None,
            size: size_of::<Globals>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_group = device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &layouts.globals,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: globals.as_entire_binding(),
            }],
        });
        let shadow = texture(&device, 1024, 1024, DEPTH, TextureUsages::TEXTURE_BINDING)
            .create_view(&Default::default());
        let sampler = device.create_sampler(&SamplerDescriptor {
            compare: Some(CompareFunction::LessEqual),
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });
        let shadow_group = device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &layouts.shadows,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(&shadow),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(&sampler),
                },
            ],
        });
        let materials = Materials::new(&device, &queue, &layouts.material);
        let mut usage = BufferUsages::VERTEX | BufferUsages::COPY_DST;
        if compute {
            usage |= BufferUsages::STORAGE;
        }
        let instance_buffer = device.create_buffer(&BufferDescriptor {
            label: None,
            size: (2048 * size_of::<Instance>()) as u64,
            usage,
            mapped_at_creation: false,
        });
        let mut pipelines = HashMap::new();
        for key in [BACKGROUND, 0] {
            pipelines.insert(key, layouts.pipeline(&device, key));
        }
        if failed.load(Ordering::Relaxed) {
            return None;
        }
        Some(Self {
            compute,
            culler: None,
            external: None,
            instance,
            external_bridge,
            adapter,
            device,
            queue,
            failed,
            layouts,
            pipelines,
            globals,
            uniform_group,
            shadow,
            shadow_group,
            targets: None,
            meshes: HashMap::new(),
            materials,
            instances: Vec::new(),
            instance_buffer,
            batches: Vec::new(),
            shadow_matrix: [0.0; 16],
            casters: Vec::new(),
        })
    }

    fn prepare(&mut self, draws: &[Draw]) -> Option<u32> {
        self.materials
            .prepare(&self.device, &self.queue, &self.layouts.material, draws)?;
        let bytes = (draws.len() * size_of::<Instance>()) as u64;
        if bytes > self.instance_buffer.size() {
            self.culler = None;
            self.instance_buffer = self.device.create_buffer(&BufferDescriptor {
                label: Some("scene instances"),
                size: bytes.next_power_of_two(),
                usage: self.instance_buffer.usage(),
                mapped_at_creation: false,
            });
            self.instances.clear();
        }
        let mut first = draws.len();
        let mut end = 0;
        self.batches.clear();
        let mut reused = 0;
        for (i, d) in draws.iter().enumerate() {
            let signature = (
                d.generation,
                d.vertex_count,
                d.index_count,
                d.flags & INDEX32 != 0,
            );
            let hit = self
                .meshes
                .get(&d.key)
                .is_some_and(|m| m.signature == signature);
            if !hit {
                // The C producer owns both arrays until this synchronous submission returns.
                let vertices =
                    unsafe { slice::from_raw_parts(d.vertices, d.vertex_count as usize * 11) };
                let index_buffer = indices(&self.device, d, false)?;
                self.meshes.insert(
                    d.key,
                    Mesh {
                        vertices: upload(
                            &self.device,
                            BufferUsages::VERTEX,
                            bytemuck::cast_slice(vertices),
                        ),
                        indices: index_buffer,
                        signature,
                        lines: None,
                        idle_frames: 0,
                    },
                );
            } else {
                reused += d.index_count / 3;
            }
            let mesh = self.meshes.get_mut(&d.key)?;
            mesh.idle_frames = 0;
            if d.flags & WIRE != 0 && mesh.lines.is_none() {
                mesh.lines = Some(indices(&self.device, d, true)?);
            }
            self.batch(i, d);
            if i == self.instances.len() {
                self.instances.push(d.instance);
            } else if bytemuck::bytes_of(&self.instances[i]) != bytemuck::bytes_of(&d.instance) {
                self.instances[i] = d.instance;
            } else {
                // The corresponding GPU range is already current.
                continue;
            }
            first = first.min(i);
            end = i + 1;
        }
        let mut budget = IDLE_BYTES;
        self.meshes.retain(|_, m| {
            m.idle_frames += 1;
            if m.idle_frames == 1 {
                return true;
            }
            let size =
                m.vertices.size() + m.indices.size() + m.lines.as_ref().map_or(0, Buffer::size);
            if m.idle_frames > IDLE_FRAMES + 1 || size > budget {
                return false;
            }
            budget -= size;
            true
        });
        if first < end {
            self.queue.write_buffer(
                &self.instance_buffer,
                (first * size_of::<Instance>()) as u64,
                bytemuck::cast_slice(&self.instances[first..end]),
            );
        }
        Some(reused)
    }

    fn batch(&mut self, i: usize, d: &Draw) {
        let material = d.texture as usize;
        if let Some(b) = self
            .batches
            .last_mut()
            .filter(|b| b.mesh == d.key && b.material == material && b.flags == d.flags)
        {
            b.end += 1;
            return;
        }
        let key = d.flags & !(CAST | SHADOW_ONLY | INDEX32);
        self.pipelines
            .entry(key)
            .or_insert_with(|| self.layouts.pipeline(&self.device, key));
        self.batches.push(Batch {
            mesh: d.key,
            material,
            flags: d.flags,
            start: i as u32,
            end: i as u32 + 1,
        });
    }

    // The depth texture is independent of camera, color, time and AA.
    // Compare exact inputs instead of trusting a hash or stale mesh pointers.
    fn shadow_changed(&mut self, g: &Globals, draws: &[Draw]) -> bool {
        if g.sky[3] == 0.0 {
            self.casters.clear();
            return false;
        }
        let current = draws
            .iter()
            .filter(|d| d.flags & CAST != 0)
            .map(Caster::from);
        if self.shadow_matrix == g.shadow && self.casters.iter().copied().eq(current.clone()) {
            return false;
        }
        self.shadow_matrix = g.shadow;
        self.casters.clear();
        self.casters.extend(current);
        true
    }

    fn draw(&self, pass: &mut RenderPass, shadow: bool, indirect: Option<&Culler>) -> u32 {
        let mut calls = 0;
        let mut last_key = None;
        let mut last_material = None;
        for b in &self.batches {
            if (shadow && b.flags & CAST == 0) || (!shadow && b.flags & SHADOW_ONLY != 0) {
                continue;
            }
            let key = if shadow {
                SHADOW
            } else {
                b.flags & !(CAST | SHADOW_ONLY | INDEX32)
            };
            if last_key != Some(key) {
                pass.set_pipeline(&self.pipelines[&key]);
                last_key = Some(key);
            }
            if !shadow && last_material != Some(b.material) {
                pass.set_bind_group(2, self.materials.group(b.material), &[]);
                last_material = Some(b.material);
            }
            let mesh = &self.meshes[&b.mesh];
            let (ib, count) = if key & WIRE != 0 {
                (mesh.lines.as_ref().unwrap(), mesh.signature.2 * 2)
            } else {
                (&mesh.indices, mesh.signature.2)
            };
            pass.set_vertex_buffer(0, mesh.vertices.slice(..));
            // GLES3 has no baseInstance. Offset the buffer instead.
            let instances = indirect.map_or(&self.instance_buffer, |c| &c.visible);
            pass.set_vertex_buffer(
                1,
                instances.slice(b.start as u64 * size_of::<Instance>() as u64..),
            );
            pass.set_index_buffer(
                ib.slice(..),
                if mesh.signature.3 {
                    IndexFormat::Uint32
                } else {
                    IndexFormat::Uint16
                },
            );
            if let Some(c) = indirect {
                pass.draw_indexed_indirect(&c.args, 0);
            } else {
                pass.draw_indexed(0..count, 0, 0..b.end - b.start);
            }
            calls += 1;
        }
        calls
    }

    pub fn render(
        &mut self,
        g: &Globals,
        draws: &[Draw],
        bounds: Option<&[f32; 8]>,
    ) -> Option<(u32, u32)> {
        if self.failed.load(Ordering::Relaxed) || draws.len() > u16::MAX as usize {
            return None;
        }
        let size = (
            g.viewport[0] as u32,
            g.viewport[1] as u32,
            g.viewport[2] as u32,
        );
        if let Some(t) = &self.targets
            && t.size != size
            && t.in_flight > 0
        {
            return None;
        }
        if self.targets.as_ref().is_none_or(|t| t.size != size) {
            self.targets = Some(Targets::new(&self.device, &self.layouts, size)?);
        }
        if !self.targets.as_ref()?.can_submit() {
            return None;
        }
        let reused = self.prepare(draws)?;
        let update_shadow = self.shadow_changed(g, draws);
        self.queue
            .write_buffer(&self.globals, 0, bytemuck::bytes_of(g));
        let t = self.targets.as_ref()?;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        if let Some(bounds) = bounds {
            if !self.compute || self.batches.len() != 1 || update_shadow {
                return None;
            }
            let c = self
                .culler
                .get_or_insert_with(|| Culler::new(&self.device, &self.instance_buffer));
            c.encode(
                &self.queue,
                &mut encoder,
                Frustum {
                    vp: g.vp,
                    bounds: *bounds,
                    counts: [draws.len() as u32, draws[0].index_count, 0, 0],
                },
            );
        }
        let mut calls = 0;
        if update_shadow {
            self.pipelines
                .entry(SHADOW)
                .or_insert_with(|| self.layouts.pipeline(&self.device, SHADOW));
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                depth_stencil_attachment: Some(depth(&self.shadow, StoreOp::Store)),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.uniform_group, &[]);
            calls += self.draw(&mut pass, true, None);
        }
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                color_attachments: &[Some(color(&t.color))],
                depth_stencil_attachment: Some(depth(&t.depth, StoreOp::Discard)),
                ..Default::default()
            });
            pass.set_pipeline(&self.pipelines[&BACKGROUND]);
            pass.set_bind_group(0, &self.uniform_group, &[]);
            pass.draw(0..3, 0..1);
            pass.set_bind_group(1, &self.shadow_group, &[]);
            calls += self.draw(&mut pass, false, bounds.and(self.culler.as_ref()));
        }
        if let Some((view, group)) = &t.resolve {
            let pipeline = self
                .pipelines
                .entry(RESOLVE)
                .or_insert_with(|| self.layouts.pipeline(&self.device, RESOLVE));
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                color_attachments: &[Some(color(view))],
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.uniform_group, &[]);
            pass.set_bind_group(1, group, &[]);
            pass.draw(0..3, 0..1);
        }
        if self.failed.load(Ordering::Relaxed) {
            return None;
        }
        self.targets.as_mut()?.submit(&self.queue, encoder);
        (!self.failed.load(Ordering::Relaxed)).then_some((calls, reused))
    }

    pub fn acquire(&mut self) -> Option<(*const u8, u32)> {
        let result = self.targets.as_mut()?.acquire(&self.device)?;
        (!self.failed.load(Ordering::Relaxed)).then_some(result)
    }

    pub fn release(&mut self) {
        if let Some(t) = &mut self.targets {
            t.release();
        }
    }

    pub fn enable_external(&mut self) -> bool {
        if self.external.is_some() {
            return true;
        }
        if self.failed.load(Ordering::Relaxed) {
            return false;
        }
        let dbg = std::env::var("DESK_GPU_DEBUG").as_deref() == Ok("1");
        let Some(bridge) = self.external_bridge.clone() else {
            if dbg { eprintln!("sdesk-gpu: enable_external: no ExternalBridge attached to instance"); }
            return false;
        };
        let Some(surface) = bridge.create_surface(&self.instance) else {
            if dbg { eprintln!("sdesk-gpu: enable_external: create_surface() failed"); }
            return false;
        };
        let caps = surface.get_capabilities(&self.adapter);
        if !caps.formats.contains(&EXTERNAL_COLOR) {
            if dbg { eprintln!("sdesk-gpu: enable_external: formats={:?} missing Bgra8Unorm", caps.formats); }
            return false;
        }
        let present_mode = if caps.present_modes.contains(&PresentMode::Immediate) {
            PresentMode::Immediate
        } else if caps.present_modes.contains(&PresentMode::Mailbox) {
            PresentMode::Mailbox
        } else {
            PresentMode::Fifo
        };
        let alpha_mode = if caps.alpha_modes.contains(&CompositeAlphaMode::Opaque) {
            CompositeAlphaMode::Opaque
        } else {
            caps.alpha_modes
                .first()
                .copied()
                .unwrap_or(CompositeAlphaMode::Auto)
        };
        self.external = Some(ExternalTarget {
            overlay: None,
            surface,
            _bridge: bridge,
            present_mode,
            alpha_mode,
            configured: (0, 0),
            size: (0, 0, 0),
            color: None,
            depth: None,
            resolve_group: None,
        });
        true
    }

    pub fn set_external_overlay(&mut self, overlay: Option<&crate::TextureData>) -> bool {
        let Some(ext) = self.external.as_mut() else {
            return false;
        };
        let Some(src) = overlay else {
            ext.overlay = None;
            return true;
        };
        let (w, h) = (src.width, src.height);
        if w.max(h) > self.device.limits().max_texture_dimension_2d {
            return false;
        }
        if let Some((tex, _)) = &ext.overlay
            && (tex.width() != w || tex.height() != h)
        {
            ext.overlay = None;
        }
        let (tex, _) = ext.overlay.get_or_insert_with(|| {
            let tex = texture(
                &self.device,
                w,
                h,
                TextureFormat::Rgba8Unorm,
                TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            );
            let view = tex.create_view(&Default::default());
            let group = self.device.create_bind_group(&BindGroupDescriptor {
                label: Some("external overlay"),
                layout: &self.layouts.material,
                entries: &[BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(&view),
                }],
            });
            (tex, group)
        });
        // The submitter owns src until write_texture has staged its bytes.
        let pixels = unsafe { slice::from_raw_parts(src.pixels, w as usize * h as usize) };
        self.queue.write_texture(
            tex.as_image_copy(),
            bytemuck::cast_slice(pixels),
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: None,
            },
            tex.size(),
        );
        !self.failed.load(Ordering::Relaxed)
    }

    pub fn render_external(
        &mut self,
        g: &Globals,
        draws: &[Draw],
        bounds: Option<&[f32; 8]>,
    ) -> Option<(ExternalFrame, u32, u32)> {
        if self.failed.load(Ordering::Relaxed) || draws.len() > u16::MAX as usize {
            return None;
        }
        if self.external.is_none() {
            return None;
        }
        let size = (
            g.viewport[0] as u32,
            g.viewport[1] as u32,
            g.viewport[2] as u32,
        );
        self.external
            .as_mut()?
            .ensure_targets(&self.device, &self.layouts, size)?;
        let reused = self.prepare(draws)?;
        let update_shadow = self.shadow_changed(g, draws);
        self.queue
            .write_buffer(&self.globals, 0, bytemuck::bytes_of(g));

        let frame = match self.external.as_ref()?.surface.get_current_texture() {
            CurrentSurfaceTexture::Success(f) | CurrentSurfaceTexture::Suboptimal(f) => f,
            CurrentSurfaceTexture::Outdated | CurrentSurfaceTexture::Lost => {
                if let Some(ext) = self.external.as_mut() {
                    ext.configured = (0, 0);
                    ext.ensure_targets(&self.device, &self.layouts, size)?;
                }
                match self.external.as_ref()?.surface.get_current_texture() {
                    CurrentSurfaceTexture::Success(f) | CurrentSurfaceTexture::Suboptimal(f) => f,
                    _ => return None,
                }
            }
            _ => return None,
        };
        let swap_view = frame.texture.create_view(&Default::default());

        let mut encoder = self.device.create_command_encoder(&Default::default());
        if let Some(bounds) = bounds {
            if !self.compute || self.batches.len() != 1 || update_shadow {
                return None;
            }
            let c = self
                .culler
                .get_or_insert_with(|| Culler::new(&self.device, &self.instance_buffer));
            c.encode(
                &self.queue,
                &mut encoder,
                Frustum {
                    vp: g.vp,
                    bounds: *bounds,
                    counts: [draws.len() as u32, draws[0].index_count, 0, 0],
                },
            );
        }
        let mut calls = 0;
        if update_shadow {
            self.pipelines
                .entry(SHADOW)
                .or_insert_with(|| self.layouts.pipeline(&self.device, SHADOW));
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                depth_stencil_attachment: Some(depth(&self.shadow, StoreOp::Store)),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.uniform_group, &[]);
            calls += self.draw(&mut pass, true, None);
        }
        {
            let ext = self.external.as_ref()?;
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                color_attachments: &[Some(color(ext.color.as_ref()?))],
                depth_stencil_attachment: Some(depth(ext.depth.as_ref()?, StoreOp::Discard)),
                ..Default::default()
            });
            pass.set_pipeline(&self.pipelines[&BACKGROUND]);
            pass.set_bind_group(0, &self.uniform_group, &[]);
            pass.draw(0..3, 0..1);
            pass.set_bind_group(1, &self.shadow_group, &[]);
            calls += self.draw(&mut pass, false, bounds.and(self.culler.as_ref()));
        }
        {
            let ext = self.external.as_ref()?;
            let key = if ext.overlay.is_some() {
                RESOLVE_OVERLAY
            } else {
                RESOLVE_BGRA
            };
            let pipeline = self
                .pipelines
                .entry(key)
                .or_insert_with(|| self.layouts.pipeline(&self.device, key));
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                color_attachments: &[Some(color(&swap_view))],
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.uniform_group, &[]);
            pass.set_bind_group(1, ext.resolve_group.as_ref()?, &[]);
            if let Some((_, group)) = &ext.overlay {
                pass.set_bind_group(2, group, &[]);
            }
            pass.draw(0..3, 0..1);
        }
        if self.failed.load(Ordering::Relaxed) {
            return None;
        }
        self.queue.submit([encoder.finish()]);
        self.queue.present(frame);
        let ext_frame = self.external.as_ref()?._bridge.take_frame()?;
        (!self.failed.load(Ordering::Relaxed)).then_some((ext_frame, calls, reused))
    }
}

fn depth(view: &TextureView, store: StoreOp) -> RenderPassDepthStencilAttachment<'_> {
    RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(Operations {
            load: LoadOp::Clear(1.0),
            store,
        }),
        stencil_ops: None,
    }
}
fn color(view: &TextureView) -> RenderPassColorAttachment<'_> {
    RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: Operations {
            load: LoadOp::Clear(Color::BLACK),
            store: StoreOp::Store,
        },
    }
}
