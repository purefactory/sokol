//! Optional zero-readback external swapchain bridge (Unkernel Desk-GPU v1.4).
//!
//! On Linux/Unkernel, dynamically loads `libwayland-client.so.0` (provided by
//! `boards/linux-unkernel/vk/desk_wl_bridge.c`) so `wgpu::Surface` drives
//! `libvulkan_kw.so`'s standard Wayland External Buffer swapchain with zero CPU
//! pixel readback. On platforms without the bridge (macOS, QEMU, non-Unkernel
//! Linux, or `SDESK_EXTERNAL_GPU=0`), returns `None` cleanly so callers keep
//! using the standard readback path.

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ExternalFrame {
    pub ext_id: u64,
    pub width: u32,
    pub height: u32,
    pub fourcc: u32,
    pub flags: u32,
}

#[cfg(target_os = "linux")]
mod imp {
    use super::ExternalFrame;
    use raw_window_handle::{
        DisplayHandle, HandleError, HasDisplayHandle, RawDisplayHandle, RawWindowHandle,
        WaylandDisplayHandle, WaylandWindowHandle,
    };
    use std::ffi::{c_char, c_int, c_void};
    use std::ptr::NonNull;
    use wgpu::{Instance, Surface, SurfaceTargetUnsafe};

    const RTLD_NOW: c_int = 2;
    const RTLD_GLOBAL: c_int = 0x100;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    type FnCreate = unsafe extern "C" fn() -> *mut c_void;
    type FnDestroy = unsafe extern "C" fn(*mut c_void);
    type FnPtr = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
    type FnTake = unsafe extern "C" fn(*mut c_void, *mut ExternalFrame) -> bool;

    struct BridgeApi {
        create: FnCreate,
        destroy: FnDestroy,
        display: FnPtr,
        surface: FnPtr,
        take_frame: FnTake,
    }

    fn load_api() -> Option<BridgeApi> {
        if std::env::var("SDESK_EXTERNAL_GPU").as_deref() == Ok("0") {
            return None;
        }
        unsafe {
            let h = dlopen(c"libwayland-client.so.0".as_ptr(), RTLD_NOW | RTLD_GLOBAL);
            if h.is_null() {
                return None;
            }
            let s_create = dlsym(h, c"desk_wl_bridge_create".as_ptr());
            let s_destroy = dlsym(h, c"desk_wl_bridge_destroy".as_ptr());
            let s_display = dlsym(h, c"desk_wl_bridge_display".as_ptr());
            let s_surface = dlsym(h, c"desk_wl_bridge_surface".as_ptr());
            let s_take = dlsym(h, c"desk_wl_bridge_take_frame".as_ptr());
            if s_create.is_null()
                || s_destroy.is_null()
                || s_display.is_null()
                || s_surface.is_null()
                || s_take.is_null()
            {
                return None;
            }
            Some(BridgeApi {
                create: std::mem::transmute(s_create),
                destroy: std::mem::transmute(s_destroy),
                display: std::mem::transmute(s_display),
                surface: std::mem::transmute(s_surface),
                take_frame: std::mem::transmute(s_take),
            })
        }
    }

    pub struct ExternalBridge {
        api: BridgeApi,
        handle: *mut c_void,
        display: NonNull<c_void>,
        surface: NonNull<c_void>,
    }

    // SAFETY: Desk-GPU bridge pointers are used exclusively on the thread owning
    // the Renderer / wgpu::Surface (never shared concurrently across threads).
    unsafe impl Send for ExternalBridge {}
    unsafe impl Sync for ExternalBridge {}

    impl ExternalBridge {
        pub fn try_new() -> Option<Self> {
            let api = load_api()?;
            unsafe {
                let handle = (api.create)();
                if handle.is_null() {
                    return None;
                }
                let Some(display) = NonNull::new((api.display)(handle)) else {
                    (api.destroy)(handle);
                    return None;
                };
                let Some(surface) = NonNull::new((api.surface)(handle)) else {
                    (api.destroy)(handle);
                    return None;
                };
                Some(Self {
                    api,
                    handle,
                    display,
                    surface,
                })
            }
        }

        pub fn display_handle_for_instance(&self) -> RawDisplayHandle {
            RawDisplayHandle::Wayland(WaylandDisplayHandle::new(self.display))
        }

        pub fn create_surface(&self, instance: &Instance) -> Option<Surface<'static>> {
            let target = SurfaceTargetUnsafe::RawHandle {
                raw_display_handle: Some(RawDisplayHandle::Wayland(WaylandDisplayHandle::new(
                    self.display,
                ))),
                raw_window_handle: RawWindowHandle::Wayland(WaylandWindowHandle::new(self.surface)),
            };
            match unsafe { instance.create_surface_unsafe(target) } {
                Ok(s) => Some(s),
                Err(e) => {
                    if std::env::var("DESK_GPU_DEBUG").as_deref() == Ok("1") {
                        eprintln!("sdesk-gpu: create_surface_unsafe failed: {e}");
                    }
                    None
                }
            }
        }

        pub fn take_frame(&self) -> Option<ExternalFrame> {
            let mut out = ExternalFrame::default();
            let ok = unsafe { (self.api.take_frame)(self.handle, &mut out) };
            (ok && out.ext_id != 0 && out.width > 0 && out.height > 0).then_some(out)
        }
    }

    impl Drop for ExternalBridge {
        fn drop(&mut self) {
            unsafe { (self.api.destroy)(self.handle) };
        }
    }

    #[derive(Debug)]
    pub struct InstanceDisplayProxy(pub RawDisplayHandle);
    unsafe impl Send for InstanceDisplayProxy {}
    unsafe impl Sync for InstanceDisplayProxy {}
    impl HasDisplayHandle for InstanceDisplayProxy {
        fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
            Ok(unsafe { DisplayHandle::borrow_raw(self.0) })
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    use super::ExternalFrame;
    use wgpu::{Instance, Surface};

    pub struct ExternalBridge;

    impl ExternalBridge {
        #[allow(dead_code)]
        pub fn try_new() -> Option<Self> {
            None
        }

        pub fn create_surface(&self, _instance: &Instance) -> Option<Surface<'static>> {
            None
        }

        pub fn take_frame(&self) -> Option<ExternalFrame> {
            None
        }
    }
}

pub use imp::ExternalBridge;
#[cfg(target_os = "linux")]
pub use imp::InstanceDisplayProxy;
