use crate::{ADD, BLEND, Instance, TWO_SIDED, WIRE};
use wgpu::*;

pub const COLOR: TextureFormat = TextureFormat::Rgba8Unorm;
pub const EXTERNAL_COLOR: TextureFormat = TextureFormat::Bgra8Unorm;
pub const DEPTH: TextureFormat = TextureFormat::Depth24Plus;
pub const BACKGROUND: u32 = 32;
pub const SHADOW: u32 = 64;
pub const RESOLVE: u32 = 128;
pub const RESOLVE_BGRA: u32 = 256;
pub const RESOLVE_OVERLAY: u32 = 512;

pub struct Layouts {
    pub globals: BindGroupLayout,
    pub shadows: BindGroupLayout,
    pub resolve: BindGroupLayout,
    pub material: BindGroupLayout,
    shader: ShaderModule,
}

impl Layouts {
    pub fn new(device: &Device) -> Self {
        let layout = |entries: &[BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: None,
                entries,
            })
        };
        let texture = |binding, sample_type| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::FRAGMENT,
            count: None,
            ty: BindingType::Texture {
                sample_type,
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            },
        };
        Self {
            globals: layout(&[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX_FRAGMENT,
                count: None,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            }]),
            shadows: layout(&[
                texture(0, TextureSampleType::Depth),
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    count: None,
                    ty: BindingType::Sampler(SamplerBindingType::Comparison),
                },
            ]),
            resolve: layout(&[texture(2, TextureSampleType::Float { filterable: false })]),
            material: layout(&[texture(0, TextureSampleType::Float { filterable: false })]),
            shader: device.create_shader_module(ShaderModuleDescriptor {
                label: Some("sdesk scene"),
                source: ShaderSource::Wgsl(include_str!("scene.wgsl").into()),
            }),
        }
    }

    pub fn pipeline(&self, device: &Device, key: u32) -> RenderPipeline {
        let (vs, fs, extra) = match key {
            SHADOW => ("vs_shadow", None, None),
            BACKGROUND => ("vs_full", Some("bg"), None),
            RESOLVE => ("vs_full", Some("resolve"), Some(&self.resolve)),
            RESOLVE_BGRA => ("vs_full", Some("resolve_bgra"), Some(&self.resolve)),
            RESOLVE_OVERLAY => ("vs_full", Some("resolve_overlay"), Some(&self.resolve)),
            _ => ("vs_mesh", Some("shade"), Some(&self.shadows)),
        };
        let is_ext_resolve = matches!(key, RESOLVE_BGRA | RESOLVE_OVERLAY);
        let fullscreen = key == BACKGROUND || key == RESOLVE || is_ext_resolve;
        let material = ((!fullscreen && key != SHADOW) || key == RESOLVE_OVERLAY)
            .then_some(&self.material);
        let groups = [Some(&self.globals), extra, material];
        let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &groups
                [..1 + usize::from(extra.is_some()) + usize::from(material.is_some())],
            immediate_size: 0,
        });
        let buffers = [
            Some(VertexBufferLayout {
                array_stride: 44,
                step_mode: VertexStepMode::Vertex,
                attributes: &vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Float32x3],
            }),
            Some(VertexBufferLayout {
                array_stride: size_of::<Instance>() as u64,
                step_mode: VertexStepMode::Instance,
                attributes: &vertex_attr_array![4 => Float32x4, 5 => Float32x4, 6 => Float32x4,
                    7 => Float32x4, 8 => Float32x4, 9 => Float32x4, 10 => Float32x4],
            }),
        ];
        let blend = (key & BLEND != 0).then(|| {
            let mut state = BlendState::ALPHA_BLENDING;
            if key & ADD != 0 {
                state.color.dst_factor = BlendFactor::One;
            }
            state
        });
        let targets = [Some(ColorTargetState {
            format: if is_ext_resolve { EXTERNAL_COLOR } else { COLOR },
            blend,
            write_mask: if is_ext_resolve {
                ColorWrites::ALL
            } else {
                ColorWrites::RED | ColorWrites::GREEN | ColorWrites::BLUE
            },
        })];
        let wire = key & WIRE != 0;
        device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some(vs),
            layout: Some(&layout),
            vertex: VertexState {
                module: &self.shader,
                entry_point: Some(vs),
                compilation_options: Default::default(),
                buffers: if fullscreen { &[] } else { &buffers },
            },
            primitive: PrimitiveState {
                topology: if wire {
                    PrimitiveTopology::LineList
                } else {
                    PrimitiveTopology::TriangleList
                },
                cull_mode: (!fullscreen && !wire && key != SHADOW && key & TWO_SIDED == 0)
                    .then_some(Face::Back),
                ..Default::default()
            },
            depth_stencil: (key != RESOLVE && !is_ext_resolve).then_some(DepthStencilState {
                format: DEPTH,
                depth_write_enabled: Some(!fullscreen && !wire && blend.is_none()),
                depth_compare: Some(if fullscreen || wire {
                    CompareFunction::Always
                } else {
                    CompareFunction::LessEqual
                }),
                stencil: Default::default(),
                bias: if key == SHADOW {
                    DepthBiasState {
                        constant: 2,
                        slope_scale: 1.5,
                        clamp: 0.0,
                    }
                } else {
                    Default::default()
                },
            }),
            fragment: fs.map(|entry| FragmentState {
                module: &self.shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        })
    }
}
