use crate::{Draw, INDEX32, TextureData};
use std::{collections::HashMap, slice};
use wgpu::{util::DeviceExt, *};

pub struct Materials {
    white: BindGroup,
    cache: HashMap<usize, Material>,
}

struct Material {
    signature: (u32, u32, u32),
    group: BindGroup,
    used: bool,
}

impl Materials {
    pub fn new(device: &Device, queue: &Queue, layout: &BindGroupLayout) -> Self {
        Self {
            white: Self::bind(device, queue, layout, 1, 1, &[255; 4]),
            cache: HashMap::new(),
        }
    }

    fn bind(
        device: &Device,
        queue: &Queue,
        layout: &BindGroupLayout,
        width: u32,
        height: u32,
        bytes: &[u8],
    ) -> BindGroup {
        let tex = device.create_texture_with_data(
            queue,
            &TextureDescriptor {
                label: Some("material RGB"),
                size: Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            util::TextureDataOrder::LayerMajor,
            bytes,
        );
        let view = tex.create_view(&Default::default());
        device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::TextureView(&view),
            }],
        })
    }

    pub fn prepare(
        &mut self,
        device: &Device,
        queue: &Queue,
        layout: &BindGroupLayout,
        draws: &[Draw],
    ) -> Option<()> {
        for d in draws {
            // Valid only while the C submitter owns the scene.
            let Some(TextureData {
                pixels,
                width,
                height,
                generation,
            }) = (unsafe { d.texture.as_ref() })
            else {
                continue;
            };
            let signature = (*width, *height, *generation);
            let key = d.texture as usize;
            if let Some(entry) = self.cache.get_mut(&key)
                && entry.signature == signature
            {
                entry.used = true;
                continue;
            }
            if *width.max(height) > device.limits().max_texture_dimension_2d {
                return None;
            }
            let src = unsafe { slice::from_raw_parts(*pixels, (*width * *height) as usize) };
            let group = Self::bind(
                device,
                queue,
                layout,
                *width,
                *height,
                bytemuck::cast_slice(src),
            );
            self.cache.insert(
                key,
                Material {
                    signature,
                    group,
                    used: true,
                },
            );
        }
        self.cache.retain(|_, m| std::mem::take(&mut m.used));
        Some(())
    }

    pub fn group(&self, key: usize) -> &BindGroup {
        if key == 0 {
            &self.white
        } else {
            &self.cache[&key].group
        }
    }
}

// Check a newly uploaded index stream once. Wire indices use the same width.
pub fn indices(device: &Device, d: &Draw, wire: bool) -> Option<Buffer> {
    fn make<I: bytemuck::Pod + Into<u32>>(device: &Device, d: &Draw, wire: bool) -> Option<Buffer> {
        let data = unsafe { slice::from_raw_parts(d.indices.cast::<I>(), d.index_count as usize) };
        if data.iter().any(|&index| index.into() >= d.vertex_count) {
            return None;
        }
        let mut lines = Vec::new();
        let contents = if wire {
            lines.try_reserve_exact(data.len().checked_mul(2)?).ok()?;
            for &[a, b, c] in data.as_chunks::<3>().0 {
                lines.extend([a, b, b, c, c, a]);
            }
            lines.as_slice()
        } else {
            data
        };
        Some(device.create_buffer_init(&util::BufferInitDescriptor {
            label: None,
            usage: BufferUsages::INDEX,
            contents: bytemuck::cast_slice(contents),
        }))
    }
    if d.flags & INDEX32 != 0 {
        make::<u32>(device, d, wire)
    } else {
        make::<u16>(device, d, wire)
    }
}
