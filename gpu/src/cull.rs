use bytemuck::{Pod, Zeroable};
use wgpu::*;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Frustum {
    pub vp: [f32; 16],
    pub bounds: [f32; 8],
    pub counts: [u32; 4],
}

pub struct Culler {
    pipeline: ComputePipeline,
    group: BindGroup,
    uniform: Buffer,
    pub visible: Buffer,
    pub args: Buffer,
}

impl Culler {
    pub fn supported(adapter: &Adapter) -> bool {
        adapter
            .get_downlevel_capabilities()
            .flags
            .contains(DownlevelFlags::COMPUTE_SHADERS | DownlevelFlags::INDIRECT_EXECUTION)
            && Limits::downlevel_defaults()
                .using_resolution(adapter.limits())
                .check_limits(&adapter.limits())
    }

    pub fn new(device: &Device, source: &Buffer) -> Self {
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("instance visibility"),
            source: ShaderSource::Wgsl(include_str!("cull.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("compact"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffer = |size, usage| {
            device.create_buffer(&BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let uniform = buffer(
            size_of::<Frustum>() as u64,
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        );
        let visible = buffer(source.size(), BufferUsages::STORAGE | BufferUsages::VERTEX);
        let args = buffer(
            20,
            BufferUsages::STORAGE | BufferUsages::INDIRECT | BufferUsages::COPY_DST,
        );
        let buffers = [&uniform, source, &visible, &args];
        let entries: [_; 4] = std::array::from_fn(|i| BindGroupEntry {
            binding: i as u32,
            resource: buffers[i].as_entire_binding(),
        });
        let group = device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Self {
            pipeline,
            group,
            uniform,
            visible,
            args,
        }
    }

    pub fn encode(&self, queue: &Queue, encoder: &mut CommandEncoder, f: Frustum) {
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&f));
        queue.write_buffer(
            &self.args,
            0,
            bytemuck::cast_slice(&[f.counts[1], 0, 0, 0, 0]),
        );
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(f.counts[0].div_ceil(64), 1, 1);
    }
}
