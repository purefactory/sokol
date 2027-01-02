//! Native WebGPU renderer behind the libsokol backend interface.
use bytemuck::{Pod, Zeroable};
use pollster::block_on;
use renderer::Renderer;
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    ptr, slice,
};

mod cull;
mod external;
mod pipeline;
mod renderer;
mod resources;

// Scene arrays are borrowed only until submission returns. A mapped frame
// is owned by the renderer until the caller releases it.
const WEBGPU: u32 = 1;
const VULKAN: u32 = 2;
const GLES3: u32 = 3;
const METAL: u32 = 4;
const TWO_SIDED: u32 = 1;
const BLEND: u32 = 2;
const ADD: u32 = 4;
const WIRE: u32 = 8;
const CAST: u32 = 16;
const SHADOW_ONLY: u32 = 256;
const INDEX32: u32 = 512;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    vp: [f32; 16],
    shadow: [f32; 16],
    eye_time: [f32; 4],
    sky: [f32; 4],
    ground: [f32; 4],
    top: [f32; 4],
    bottom: [f32; 4],
    directions: [[f32; 4]; 16],
    colors: [[f32; 4]; 16],
    viewport: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Instance {
    model: [f32; 16],
    color: [f32; 4],
    emission: [f32; 4],
    params: [f32; 4],
}

#[repr(C)]
struct TextureData {
    pixels: *const u32,
    width: u32,
    height: u32,
    generation: u32,
}

#[repr(C)]
struct Draw {
    instance: Instance,
    vertices: *const f32,
    indices: *const u8,
    texture: *const TextureData,
    key: usize,
    generation: u32,
    vertex_count: u32,
    index_count: u32,
    flags: u32,
}

const _: () = assert!(
    size_of::<Globals>() == 736
        && size_of::<Instance>() == 112
        && size_of::<Draw>() == 128 + 4 * size_of::<usize>()
);

// Driver presence alone is not evidence of acceleration. In particular,
// software Vulkan ICDs and llvmpipe must not preempt the NEON renderer.
fn adapters(
    kind: u32,
) -> Vec<(
    wgpu::Instance,
    Option<std::sync::Arc<external::ExternalBridge>>,
    wgpu::Adapter,
    u32,
    String,
)> {
    use wgpu::{Backend, Backends, DeviceType};
    let drivers = match kind {
        VULKAN => Backends::VULKAN,
        GLES3 => Backends::GL,
        METAL => Backends::METAL,
        WEBGPU => Backends::VULKAN | Backends::METAL | Backends::GL,
        _ => return vec![],
    } & wgpu::Instance::enabled_backend_features();
    if drivers.is_empty() {
        return vec![];
    }
    #[cfg(target_os = "linux")]
    let (instance, external_bridge) = {
        if let Some(bridge) = external::ExternalBridge::try_new().map(std::sync::Arc::new) {
            let dh = Box::new(external::InstanceDisplayProxy(
                bridge.display_handle_for_instance(),
            ));
            let mut desc = wgpu::InstanceDescriptor::new_with_display_handle(dh);
            desc.backends = drivers;
            (wgpu::Instance::new(desc), Some(bridge))
        } else {
            (
                wgpu::Instance::new(wgpu::InstanceDescriptor {
                    backends: drivers,
                    ..wgpu::InstanceDescriptor::new_without_display_handle()
                }),
                None,
            )
        }
    };
    #[cfg(not(target_os = "linux"))]
    let (instance, external_bridge): (
        wgpu::Instance,
        Option<std::sync::Arc<external::ExternalBridge>>,
    ) = (
        wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: drivers,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        }),
        None,
    );
    let mut result = Vec::new();
    for adapter in block_on(instance.enumerate_adapters(drivers)) {
        let info = adapter.get_info();
        let name = info.name.to_ascii_lowercase();
        if info.device_type == DeviceType::Cpu
            || [
                "llvmpipe",
                "softpipe",
                "swiftshader",
                "software rasterizer",
                "lavapipe",
            ]
            .iter()
            .any(|s| name.contains(s))
        {
            continue;
        }
        let (api, label) = match info.backend {
            Backend::Vulkan => (VULKAN, "Vulkan"),
            Backend::Metal => (METAL, "Metal"),
            Backend::Gl if info.driver_info.contains("OpenGL ES 3") => (GLES3, "GLES3"),
            // Desktop EGL may negotiate GL instead of ES. Only use it for
            // automatic WebGPU selection, never for an explicit ES request.
            Backend::Gl if kind == WEBGPU => (WEBGPU, "OpenGL"),
            _ => continue,
        };
        result.push((
            instance.clone(),
            external_bridge.clone(),
            adapter,
            api,
            format!("{label}: {}", info.name),
        ));
    }
    result.sort_by_key(|(_, _, a, _, _)| {
        let i = a.get_info();
        (
            i.backend == Backend::Gl,
            i.device_type != DeviceType::DiscreteGpu,
        )
    });
    result
}

#[unsafe(no_mangle)]
extern "C" fn sdesk_gpu_probe() -> u32 {
    catch_unwind(|| {
        adapters(WEBGPU)
            .iter()
            .fold(0, |mask, (_, _, _, api, _)| mask | 1 << WEBGPU | 1 << api)
    })
    .unwrap_or(0)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sdesk_gpu_create(
    kind: u32,
    width: u32,
    height: u32,
    name: *mut u8,
    cap: usize,
) -> *mut Renderer {
    catch_unwind(|| {
        for (instance, external_bridge, adapter, _, label) in adapters(kind) {
            if let Some(gpu) = Renderer::new(instance, external_bridge, adapter, width, height) {
                // Printable ASCII without JSON escape characters, NUL terminated.
                let out = unsafe { slice::from_raw_parts_mut(name, cap) };
                for (dst, c) in out.iter_mut().take(cap - 1).zip(label.bytes()) {
                    *dst = if (32..127).contains(&c) && c != b'"' && c != b'\\' {
                        c
                    } else {
                        b'?'
                    };
                }
                out[label.len().min(cap - 1)] = 0;
                return Box::into_raw(Box::new(gpu));
            }
        }
        ptr::null_mut()
    })
    .unwrap_or(ptr::null_mut())
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sdesk_gpu_compute(gpu: *const Renderer) -> bool {
    unsafe { (*gpu).compute }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sdesk_gpu_render(
    gpu: *mut Renderer,
    globals: *const Globals,
    draws: *const Draw,
    count: u32,
    bounds: *const [f32; 8],
    stats: *mut u32,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| unsafe {
        let g = &*globals;
        let draws = slice::from_raw_parts(draws, count as usize);
        let Some((calls, reused)) = (*gpu).render(g, draws, bounds.as_ref()) else {
            return false;
        };
        *stats = calls;
        *stats.add(1) = reused;
        true
    }))
    .unwrap_or(false)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sdesk_gpu_acquire(gpu: *mut Renderer, stride: *mut u32) -> *const u32 {
    catch_unwind(AssertUnwindSafe(|| unsafe {
        let Some((data, pitch)) = (*gpu).acquire() else {
            return ptr::null();
        };
        *stride = pitch / 4;
        data.cast()
    }))
    .unwrap_or(ptr::null())
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sdesk_gpu_release(gpu: *mut Renderer) {
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe { (*gpu).release() }));
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sdesk_gpu_enable_external(gpu: *mut Renderer) -> bool {
    catch_unwind(AssertUnwindSafe(|| unsafe { (*gpu).enable_external() })).unwrap_or(false)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sdesk_gpu_set_external_overlay(
    gpu: *mut Renderer,
    overlay: *const TextureData,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| unsafe {
        (*gpu).set_external_overlay(overlay.as_ref())
    }))
    .unwrap_or(false)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sdesk_gpu_render_external(
    gpu: *mut Renderer,
    globals: *const Globals,
    draws: *const Draw,
    count: u32,
    bounds: *const [f32; 8],
    out_frame: *mut external::ExternalFrame,
    stats: *mut u32,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| unsafe {
        let g = &*globals;
        let draws = slice::from_raw_parts(draws, count as usize);
        let Some((frame, calls, reused)) = (*gpu).render_external(g, draws, bounds.as_ref()) else {
            return false;
        };
        if !out_frame.is_null() {
            *out_frame = frame;
        }
        *stats = calls;
        *stats.add(1) = reused;
        true
    }))
    .unwrap_or(false)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn sdesk_gpu_destroy(gpu: *mut Renderer) {
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        drop(Box::from_raw(gpu));
    }));
}
