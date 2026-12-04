//! Opt-in zero-crate GPU compute backend (`--features gpu`).
//!
//! - On macOS (`aarch64`/`x86_64` with `--features gpu`), talks directly to Apple `Metal.framework`
//!   via `libobjc.A.dylib` using `MTLResourceStorageModeShared` (zero-copy Apple Silicon Unified
//!   Memory) and compiled Metal Shading Language (MSL) compute shaders for:
//!   1. `kernel_fast_sdf_ao` — 13-tap trilinear SDF cone descriptor + exact `int8` `16->24->12->1` MLP
//!   2. `kernel_raytrace_ao` — 4-wide `Bvh4Node` + division-free `TriPacket4` hemisphere raytracing
//! - On non-macOS targets or when `--features gpu` is disabled, exposes a clean zero-overhead stub
//!   so callers automatically use the multi-core NEON/AVX2 CPU SIMD path with zero breakage.

use crate::bake::SdfGrid;
use crate::bvh::TriBvh;
use crate::math::{Aabb, Vec3};

/// Per-texel GPU input descriptor (`48 B`, 16-byte aligned for Metal `float4` loads).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuTexel {
    pub pos: [f32; 4],   // xyz = p_hi, w = ao_radius
    pub n_hi: [f32; 4],  // xyz = n_hi, w = ray_eps
    pub n_low: [f32; 4], // xyz = n_low, w = pixel_spin_radians
}

/// Returns `true` when compiled with `--features gpu` and a hardware GPU compute device is ready.
pub fn gpu_available() -> bool {
    #[cfg(all(feature = "gpu", target_os = "macos"))]
    {
        metal_backend::ctx().is_ok()
    }
    #[cfg(not(all(feature = "gpu", target_os = "macos")))]
    {
        false
    }
}

/// Human-readable GPU device name (e.g. `"Apple M3 Max"`), if available.
pub fn gpu_device_name() -> Option<String> {
    #[cfg(all(feature = "gpu", target_os = "macos"))]
    {
        metal_backend::ctx().ok().map(|c| c.device_name.clone())
    }
    #[cfg(not(all(feature = "gpu", target_os = "macos")))]
    {
        None
    }
}

/// Dispatch `FastSdf` neural cone-AO evaluation across all baked texels on GPU.
pub fn bake_fast_sdf_ao_gpu(
    sdf: &SdfGrid,
    bb: &Aabb,
    ao_radius: f32,
    texels: &[GpuTexel],
) -> Result<Vec<f32>, String> {
    #[cfg(all(feature = "gpu", target_os = "macos"))]
    {
        metal_backend::dispatch_fast_sdf_ao(sdf, bb, ao_radius, texels)
    }
    #[cfg(not(all(feature = "gpu", target_os = "macos")))]
    {
        let _ = (sdf, bb, ao_radius, texels);
        Err("GPU compute backend not enabled (build with `--features gpu` on macOS)".into())
    }
}

/// Dispatch 4-wide BVH4 Monte Carlo hemisphere raytraced AO across all baked texels on GPU.
pub fn bake_raytrace_ao_gpu(
    bvh: &TriBvh,
    hemi_dirs: &[Vec3],
    ray_eps: f32,
    ao_radius: f32,
    texels: &[GpuTexel],
) -> Result<Vec<f32>, String> {
    #[cfg(all(feature = "gpu", target_os = "macos"))]
    {
        metal_backend::dispatch_raytrace_ao(bvh, hemi_dirs, ray_eps, ao_radius, texels)
    }
    #[cfg(not(all(feature = "gpu", target_os = "macos")))]
    {
        let _ = (bvh, hemi_dirs, ray_eps, ao_radius, texels);
        Err("GPU compute backend not enabled (build with `--features gpu` on macOS)".into())
    }
}

#[cfg(all(feature = "gpu", target_os = "macos"))]
mod metal_backend {
    use super::GpuTexel;
    use crate::ao_policy::{gpu_ao_weights, GpuAoWeights};
    use crate::bake::SdfGrid;
    use crate::bvh::TriBvh;
    use crate::math::{Aabb, Vec3};
    use std::ffi::{c_char, c_void, CStr};
    use std::mem::transmute;
    use std::ptr;
    use std::sync::OnceLock;

    type Id = *mut c_void;
    type Sel = *const c_void;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MtlSize {
        width: usize,
        height: usize,
        depth: usize,
    }

    #[link(name = "Metal", kind = "framework")]
    extern "C" {
        fn MTLCreateSystemDefaultDevice() -> Id;
    }

    #[link(name = "Foundation", kind = "framework")]
    extern "C" {}

    #[link(name = "objc")]
    extern "C" {
        fn objc_getClass(name: *const c_char) -> Id;
        fn sel_registerName(name: *const c_char) -> Sel;
        fn objc_msgSend();
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(pool: *mut c_void);
    }

    #[inline]
    unsafe fn sel(name: &[u8]) -> Sel {
        debug_assert_eq!(*name.last().unwrap(), 0);
        sel_registerName(name.as_ptr() as *const c_char)
    }

    #[inline]
    unsafe fn msg0_id(obj: Id, s: Sel) -> Id {
        let f: extern "C" fn(Id, Sel) -> Id = transmute(objc_msgSend as *const c_void);
        f(obj, s)
    }

    #[inline]
    unsafe fn msg0_void(obj: Id, s: Sel) {
        let f: extern "C" fn(Id, Sel) = transmute(objc_msgSend as *const c_void);
        f(obj, s);
    }

    #[inline]
    unsafe fn msg0_cstr(obj: Id, s: Sel) -> *const c_char {
        let f: extern "C" fn(Id, Sel) -> *const c_char = transmute(objc_msgSend as *const c_void);
        f(obj, s)
    }

    #[inline]
    unsafe fn msg1_id(obj: Id, s: Sel, a: Id) -> Id {
        let f: extern "C" fn(Id, Sel, Id) -> Id = transmute(objc_msgSend as *const c_void);
        f(obj, s, a)
    }

    #[inline]
    unsafe fn msg1_void_id(obj: Id, s: Sel, a: Id) {
        let f: extern "C" fn(Id, Sel, Id) = transmute(objc_msgSend as *const c_void);
        f(obj, s, a);
    }

    unsafe fn nsstring_from_str(s: &str) -> Id {
        let cls = objc_getClass(b"NSString\0".as_ptr() as *const c_char);
        let alloc = msg0_id(cls, sel(b"alloc\0"));
        let f: extern "C" fn(Id, Sel, *const c_void, usize, usize) -> Id =
            transmute(objc_msgSend as *const c_void);
        // NSUTF8StringEncoding == 4
        f(alloc, sel(b"initWithBytes:length:encoding:\0"), s.as_ptr() as *const c_void, s.len(), 4)
    }

    unsafe fn nsstring_to_string(ns: Id) -> String {
        if ns.is_null() {
            return String::new();
        }
        let p = msg0_cstr(ns, sel(b"UTF8String\0"));
        if p.is_null() {
            String::new()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }

    unsafe fn new_buffer_bytes(device: Id, ptr: *const c_void, len: usize) -> Id {
        let f: extern "C" fn(Id, Sel, *const c_void, usize, usize) -> Id =
            transmute(objc_msgSend as *const c_void);
        // MTLResourceStorageModeShared = 0
        f(device, sel(b"newBufferWithBytes:length:options:\0"), ptr, len.max(16), 0)
    }

    unsafe fn new_buffer_len(device: Id, len: usize) -> Id {
        let f: extern "C" fn(Id, Sel, usize, usize) -> Id =
            transmute(objc_msgSend as *const c_void);
        f(device, sel(b"newBufferWithLength:options:\0"), len.max(16), 0)
    }

    unsafe fn set_buffer(enc: Id, buf: Id, offset: usize, index: usize) {
        let f: extern "C" fn(Id, Sel, Id, usize, usize) = transmute(objc_msgSend as *const c_void);
        f(enc, sel(b"setBuffer:offset:atIndex:\0"), buf, offset, index);
    }

    unsafe fn dispatch_grid(enc: Id, groups: MtlSize, tg: MtlSize) {
        let f: extern "C" fn(Id, Sel, MtlSize, MtlSize) = transmute(objc_msgSend as *const c_void);
        f(enc, sel(b"dispatchThreadgroups:threadsPerThreadgroup:\0"), groups, tg);
    }

    pub(super) struct MetalCtx {
        device: Id,
        queue: Id,
        pso_sdf_ao: Id,
        pso_rt_ao: Id,
        weights_buf: Id,
        pub(super) device_name: String,
    }

    unsafe impl Send for MetalCtx {}
    unsafe impl Sync for MetalCtx {}

    static CTX: OnceLock<Result<MetalCtx, String>> = OnceLock::new();

    pub(super) fn ctx() -> Result<&'static MetalCtx, String> {
        CTX.get_or_init(|| unsafe { init_metal() }).as_ref().map_err(|e| e.clone())
    }

    unsafe fn init_metal() -> Result<MetalCtx, String> {
        let pool = objc_autoreleasePoolPush();
        let res = (|| -> Result<MetalCtx, String> {
            let device = MTLCreateSystemDefaultDevice();
            if device.is_null() {
                return Err("no Metal GPU device available".into());
            }
            let name_ns = msg0_id(device, sel(b"name\0"));
            let device_name = nsstring_to_string(name_ns);

            let queue = msg0_id(device, sel(b"newCommandQueue\0"));
            if queue.is_null() {
                return Err("failed to create MTLCommandQueue".into());
            }

            let src_ns = nsstring_from_str(METAL_SHADERS);
            let mut err_ns: Id = ptr::null_mut();
            let f_lib: extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id =
                transmute(objc_msgSend as *const c_void);
            let lib = f_lib(
                device,
                sel(b"newLibraryWithSource:options:error:\0"),
                src_ns,
                ptr::null_mut(),
                &mut err_ns,
            );
            msg0_void(src_ns, sel(b"release\0"));
            if lib.is_null() {
                let desc = if !err_ns.is_null() {
                    nsstring_to_string(msg0_id(err_ns, sel(b"localizedDescription\0")))
                } else {
                    "unknown Metal compile error".into()
                };
                return Err(format!("Metal shader compile failed: {desc}"));
            }

            let make_pso = |fn_name: &str| -> Result<Id, String> {
                let fn_ns = nsstring_from_str(fn_name);
                let func = msg1_id(lib, sel(b"newFunctionWithName:\0"), fn_ns);
                msg0_void(fn_ns, sel(b"release\0"));
                if func.is_null() {
                    return Err(format!("Metal kernel '{fn_name}' not found"));
                }
                let mut perr: Id = ptr::null_mut();
                let f_pso: extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
                    transmute(objc_msgSend as *const c_void);
                let pso = f_pso(
                    device,
                    sel(b"newComputePipelineStateWithFunction:error:\0"),
                    func,
                    &mut perr,
                );
                msg0_void(func, sel(b"release\0"));
                if pso.is_null() {
                    let desc = if !perr.is_null() {
                        nsstring_to_string(msg0_id(perr, sel(b"localizedDescription\0")))
                    } else {
                        "pipeline state error".into()
                    };
                    return Err(format!("Metal PSO '{fn_name}' failed: {desc}"));
                }
                Ok(pso)
            };

            let pso_sdf_ao = make_pso("kernel_fast_sdf_ao")?;
            let pso_rt_ao = make_pso("kernel_raytrace_ao")?;
            msg0_void(lib, sel(b"release\0"));

            let weights = gpu_ao_weights();
            let weights_buf = new_buffer_bytes(
                device,
                &weights as *const GpuAoWeights as *const c_void,
                std::mem::size_of::<GpuAoWeights>(),
            );

            Ok(MetalCtx {
                device,
                queue,
                pso_sdf_ao,
                pso_rt_ao,
                weights_buf,
                device_name,
            })
        })();
        objc_autoreleasePoolPop(pool);
        res
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GpuSdfParams {
        sdf_min: [f32; 4],
        bb_min: [f32; 4],
        bb_inv_size: [f32; 4],
        dims: [u32; 4],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GpuRtParams {
        origin_shift: [f32; 4],
        root_min: [f32; 4],
        root_max: [f32; 4],
        counts: [u32; 4],
    }

    pub(super) fn dispatch_fast_sdf_ao(
        sdf: &SdfGrid,
        bb: &Aabb,
        ao_radius: f32,
        texels: &[GpuTexel],
    ) -> Result<Vec<f32>, String> {
        if texels.is_empty() {
            return Ok(Vec::new());
        }
        let c = ctx()?;
        let (nx, ny, nz, min_f, voxel_f, inv_voxel_f, sdf_data) = sdf.gpu_parts();
        let sz = bb.size();
        let params = GpuSdfParams {
            sdf_min: [min_f[0], min_f[1], min_f[2], voxel_f],
            bb_min: [bb.min.x as f32, bb.min.y as f32, bb.min.z as f32, inv_voxel_f],
            bb_inv_size: [
                (1.0 / sz.x.max(1e-5)) as f32,
                (1.0 / sz.y.max(1e-5)) as f32,
                (1.0 / sz.z.max(1e-5)) as f32,
                ao_radius,
            ],
            dims: [nx as u32, ny as u32, nz as u32, texels.len() as u32],
        };

        unsafe {
            let pool = objc_autoreleasePoolPush();
            let buf_params = new_buffer_bytes(
                c.device,
                &params as *const GpuSdfParams as *const c_void,
                std::mem::size_of::<GpuSdfParams>(),
            );
            let buf_sdf = new_buffer_bytes(
                c.device,
                sdf_data.as_ptr() as *const c_void,
                sdf_data.len() * std::mem::size_of::<f32>(),
            );
            let buf_tex = new_buffer_bytes(
                c.device,
                texels.as_ptr() as *const c_void,
                texels.len() * std::mem::size_of::<GpuTexel>(),
            );
            let buf_out = new_buffer_len(c.device, texels.len() * std::mem::size_of::<f32>());

            let cmd = msg0_id(c.queue, sel(b"commandBuffer\0"));
            let enc = msg0_id(cmd, sel(b"computeCommandEncoder\0"));
            msg1_void_id(enc, sel(b"setComputePipelineState:\0"), c.pso_sdf_ao);
            set_buffer(enc, buf_params, 0, 0);
            set_buffer(enc, c.weights_buf, 0, 1);
            set_buffer(enc, buf_sdf, 0, 2);
            set_buffer(enc, buf_tex, 0, 3);
            set_buffer(enc, buf_out, 0, 4);

            let tg_w = 256usize;
            let groups = (texels.len() + tg_w - 1) / tg_w;
            dispatch_grid(
                enc,
                MtlSize { width: groups, height: 1, depth: 1 },
                MtlSize { width: tg_w, height: 1, depth: 1 },
            );
            msg0_void(enc, sel(b"endEncoding\0"));
            msg0_void(cmd, sel(b"commit\0"));
            msg0_void(cmd, sel(b"waitUntilCompleted\0"));

            let out_ptr = msg0_id(buf_out, sel(b"contents\0")) as *const f32;
            let out_vec = std::slice::from_raw_parts(out_ptr, texels.len()).to_vec();

            msg0_void(buf_params, sel(b"release\0"));
            msg0_void(buf_sdf, sel(b"release\0"));
            msg0_void(buf_tex, sel(b"release\0"));
            msg0_void(buf_out, sel(b"release\0"));
            objc_autoreleasePoolPop(pool);
            Ok(out_vec)
        }
    }

    pub(super) fn dispatch_raytrace_ao(
        bvh: &TriBvh,
        hemi_dirs: &[Vec3],
        ray_eps: f32,
        ao_radius: f32,
        texels: &[GpuTexel],
    ) -> Result<Vec<f32>, String> {
        if texels.is_empty() || hemi_dirs.is_empty() {
            return Ok(vec![1.0; texels.len()]);
        }
        let (nodes_bytes, n_nodes, pkts_bytes, n_pkts, shift, rmin, rmax, no_overflow) = bvh.gpu_buffers();
        if !no_overflow || n_nodes == 0 || n_pkts == 0 {
            return Err("BVH has overflow leaves; falling back to CPU".into());
        }
        let c = ctx()?;
        let hemi_f4: Vec<[f32; 4]> = hemi_dirs
            .iter()
            .map(|d| [d.x as f32, d.y as f32, d.z as f32, 0.0])
            .collect();
        let params = GpuRtParams {
            origin_shift: [shift.x as f32, shift.y as f32, shift.z as f32, ao_radius],
            root_min: [rmin[0], rmin[1], rmin[2], ray_eps],
            root_max: [rmax[0], rmax[1], rmax[2], 0.0],
            counts: [texels.len() as u32, hemi_f4.len() as u32, n_nodes as u32, n_pkts as u32],
        };

        unsafe {
            let pool = objc_autoreleasePoolPush();
            let buf_params = new_buffer_bytes(
                c.device,
                &params as *const GpuRtParams as *const c_void,
                std::mem::size_of::<GpuRtParams>(),
            );
            let buf_nodes = new_buffer_bytes(c.device, nodes_bytes.as_ptr() as *const c_void, nodes_bytes.len());
            let buf_pkts = new_buffer_bytes(c.device, pkts_bytes.as_ptr() as *const c_void, pkts_bytes.len());
            let buf_hemi = new_buffer_bytes(
                c.device,
                hemi_f4.as_ptr() as *const c_void,
                hemi_f4.len() * std::mem::size_of::<[f32; 4]>(),
            );
            let buf_tex = new_buffer_bytes(
                c.device,
                texels.as_ptr() as *const c_void,
                texels.len() * std::mem::size_of::<GpuTexel>(),
            );
            let buf_out = new_buffer_len(c.device, texels.len() * std::mem::size_of::<f32>());

            let cmd = msg0_id(c.queue, sel(b"commandBuffer\0"));
            let enc = msg0_id(cmd, sel(b"computeCommandEncoder\0"));
            msg1_void_id(enc, sel(b"setComputePipelineState:\0"), c.pso_rt_ao);
            set_buffer(enc, buf_params, 0, 0);
            set_buffer(enc, buf_nodes, 0, 1);
            set_buffer(enc, buf_pkts, 0, 2);
            set_buffer(enc, buf_hemi, 0, 3);
            set_buffer(enc, buf_tex, 0, 4);
            set_buffer(enc, buf_out, 0, 5);

            let tg_w = 128usize;
            let groups = (texels.len() + tg_w - 1) / tg_w;
            dispatch_grid(
                enc,
                MtlSize { width: groups, height: 1, depth: 1 },
                MtlSize { width: tg_w, height: 1, depth: 1 },
            );
            msg0_void(enc, sel(b"endEncoding\0"));
            msg0_void(cmd, sel(b"commit\0"));
            msg0_void(cmd, sel(b"waitUntilCompleted\0"));

            let out_ptr = msg0_id(buf_out, sel(b"contents\0")) as *const f32;
            let out_vec = std::slice::from_raw_parts(out_ptr, texels.len()).to_vec();

            msg0_void(buf_params, sel(b"release\0"));
            msg0_void(buf_nodes, sel(b"release\0"));
            msg0_void(buf_pkts, sel(b"release\0"));
            msg0_void(buf_hemi, sel(b"release\0"));
            msg0_void(buf_tex, sel(b"release\0"));
            msg0_void(buf_out, sel(b"release\0"));
            objc_autoreleasePoolPop(pool);
            Ok(out_vec)
        }
    }

    const METAL_SHADERS: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct GpuTexel {
    float4 pos;   // xyz = p_hi, w = ao_radius
    float4 n_hi;  // xyz = n_hi, w = ray_eps
    float4 n_low; // xyz = n_low, w = spin
};

struct GpuSdfParams {
    float4 sdf_min;     // xyz = min_f, w = voxel_f
    float4 bb_min;      // xyz = bb_min, w = inv_voxel_f
    float4 bb_inv_size; // xyz = 1/bb_size, w = ao_radius
    uint4 dims;         // nx, ny, nz, n_texels
};

struct GpuAoWeights {
    char aw1[384];
    char aw2[288];
    char aw3[16];
    float ab1[24];
    float ab2[12];
    float scales[8]; // AS1, AA1, AS2, AA2, AS3, AB3
};

inline float sample_sdf(device const float* d, constant GpuSdfParams& P, float3 p) {
    float inv_v = P.bb_min.w;
    float vox = P.sdf_min.w;
    float3 g = (p - P.sdf_min.xyz) * inv_v;
    float3 hi = float3(float(P.dims.x - 1), float(P.dims.y - 1), float(P.dims.z - 1));
    float3 c = clamp(g, float3(0.0f), hi);
    float3 diff = (g - c) * vox;
    float extra = length(diff);
    uint nx = P.dims.x;
    uint ny = P.dims.y;
    uint nz = P.dims.z;
    uint x0 = min(uint(c.x), nx - 2);
    uint y0 = min(uint(c.y), ny - 2);
    uint z0 = min(uint(c.z), nz - 2);
    float tx = c.x - float(x0);
    float ty = c.y - float(y0);
    float tz = c.z - float(z0);
    uint slice = nx * ny;
    uint o000 = z0 * slice + y0 * nx + x0;
    uint o010 = o000 + nx;
    uint o001 = o000 + slice;
    uint o011 = o010 + slice;
    float c00 = mix(d[o000], d[o000 + 1], tx);
    float c10 = mix(d[o010], d[o010 + 1], tx);
    float c01 = mix(d[o001], d[o001 + 1], tx);
    float c11 = mix(d[o011], d[o011 + 1], tx);
    return mix(mix(c00, c10, ty), mix(c01, c11, ty), tz) + extra;
}

inline void sort4(thread float v[4]) {
    float t;
    if (v[0] > v[1]) { t = v[0]; v[0] = v[1]; v[1] = t; }
    if (v[2] > v[3]) { t = v[2]; v[2] = v[3]; v[3] = t; }
    if (v[0] > v[2]) { t = v[0]; v[0] = v[2]; v[2] = t; }
    if (v[1] > v[3]) { t = v[1]; v[1] = v[3]; v[3] = t; }
    if (v[1] > v[2]) { t = v[1]; v[1] = v[2]; v[2] = t; }
}

kernel void kernel_fast_sdf_ao(
    constant GpuSdfParams& P [[buffer(0)]],
    constant GpuAoWeights& W [[buffer(1)]],
    device const float* sdf_data [[buffer(2)]],
    device const GpuTexel* texels [[buffer(3)]],
    device float* ao_out [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= P.dims.w) return;
    GpuTexel tex = texels[tid];
    float3 p = tex.pos.xyz;
    float3 n = tex.n_hi.xyz;
    float3 n_low = tex.n_low.xyz;
    float ao_radius = P.bb_inv_size.w;
    const float INV15 = 1.0f / 1.5f;

    float feat[16];
    const float ax_r[4] = {0.06f, 0.16f, 0.36f, 0.75f};
    for (int k = 0; k < 4; ++k) {
        float r = ax_r[k] * ao_radius;
        feat[k] = clamp(sample_sdf(sdf_data, P, p + n * r) / r, 0.0f, 1.5f) * INV15;
    }

    float3 up = (abs(n.z) < 0.9f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 t = normalize(cross(up, n));
    float3 b = normalize(cross(n, t));

    float r_mid = 0.22f * ao_radius;
    float c45 = 0.70710678f * r_mid;
    float3 mn = p + n * c45;
    float mv[4];
    mv[0] = clamp(sample_sdf(sdf_data, P, mn + t * c45) / r_mid, 0.0f, 1.5f) * INV15;
    mv[1] = clamp(sample_sdf(sdf_data, P, mn - t * c45) / r_mid, 0.0f, 1.5f) * INV15;
    mv[2] = clamp(sample_sdf(sdf_data, P, mn + b * c45) / r_mid, 0.0f, 1.5f) * INV15;
    mv[3] = clamp(sample_sdf(sdf_data, P, mn - b * c45) / r_mid, 0.0f, 1.5f) * INV15;
    sort4(mv);
    for (int k = 0; k < 4; ++k) feat[4 + k] = mv[k];

    float r_far = 0.55f * ao_radius;
    float c55 = 0.57357644f * r_far;
    float s55 = 0.57922797f * r_far;
    float3 fn = p + n * c55;
    float3 tpb = (t + b) * s55;
    float3 tmb = (t - b) * s55;
    float fv[4];
    fv[0] = clamp(sample_sdf(sdf_data, P, fn + tpb) / r_far, 0.0f, 1.5f) * INV15;
    fv[1] = clamp(sample_sdf(sdf_data, P, fn + tmb) / r_far, 0.0f, 1.5f) * INV15;
    fv[2] = clamp(sample_sdf(sdf_data, P, fn - tmb) / r_far, 0.0f, 1.5f) * INV15;
    fv[3] = clamp(sample_sdf(sdf_data, P, fn - tpb) / r_far, 0.0f, 1.5f) * INV15;
    sort4(fv);
    for (int k = 0; k < 4; ++k) feat[8 + k] = fv[k];

    float vox = P.sdf_min.w;
    float r_near = max(vox * 1.5f, 1e-5f);
    feat[12] = clamp(sample_sdf(sdf_data, P, p + n * r_near) / r_near, 0.0f, 1.5f) * INV15;
    feat[13] = clamp(vox / max(ao_radius, 1e-5f) * 4.0f, 0.0f, 1.0f);
    feat[14] = clamp(dot(n, n_low), 0.0f, 1.0f);
    float3 rel = clamp((p - P.bb_min.xyz) * P.bb_inv_size.xyz, float3(0.0f), float3(1.0f));
    float3 edge = min(rel, 1.0f - rel);
    feat[15] = clamp(min(edge.x, min(edge.y, edge.z)) * 2.0f, 0.0f, 1.0f);

    int xq[16];
    for (int i = 0; i < 16; ++i) {
        xq[i] = int(clamp(round(feat[i] * 127.0f), -127.0f, 127.0f));
    }

    int h1q[24];
    float as1 = W.scales[0];
    float aa1 = W.scales[1];
    for (int o = 0; o < 24; ++o) {
        int acc = 0;
        int row = o * 16;
        for (int i = 0; i < 16; ++i) acc += xq[i] * int(W.aw1[row + i]);
        float v = float(acc) * as1 + W.ab1[o];
        h1q[o] = (v > 0.0f) ? int(clamp(round(v * aa1), 0.0f, 127.0f)) : 0;
    }

    int acc3 = 0;
    float as2 = W.scales[2];
    float aa2 = W.scales[3];
    for (int o = 0; o < 12; ++o) {
        int acc = 0;
        int row = o * 24;
        for (int i = 0; i < 24; ++i) acc += h1q[i] * int(W.aw2[row + i]);
        float v = float(acc) * as2 + W.ab2[o];
        if (v > 0.0f) {
            int h2 = int(clamp(round(v * aa2), 0.0f, 127.0f));
            acc3 += h2 * int(W.aw3[o]);
        }
    }
    float logit = clamp(float(acc3) * W.scales[4] + W.scales[5], -12.0f, 12.0f);
    ao_out[tid] = 1.0f / (1.0f + exp(-logit));
}

struct GpuRtParams {
    float4 origin_shift; // xyz = origin_shift, w = ao_radius
    float4 root_min;     // xyz = root_min, w = ray_eps
    float4 root_max;     // xyz = root_max
    uint4 counts;        // n_texels, n_samples, n_nodes4, n_packets
};

struct GpuBvh4Node {
    float4 min_x;
    float4 max_x;
    float4 min_y;
    float4 max_y;
    float4 min_z;
    float4 max_z;
    uint4 children;
    uint4 meta; // x = valid_mask
};

struct GpuTriPacket4 {
    float4 v0x, v0y, v0z;
    float4 e1x, e1y, e1z;
    float4 e2x, e2y, e2z;
    uint4 meta0, meta1, meta2;
};

inline bool bvh4_any_hit(
    device const GpuBvh4Node* nodes4,
    device const GpuTriPacket4* packets,
    float3 root_min,
    float3 root_max,
    float3 orig,
    float3 dir,
    float t_min,
    float t_max
) {
    float3 inv = float3(
        abs(dir.x) > 1e-12f ? (1.0f / dir.x) : 1e12f,
        abs(dir.y) > 1e-12f ? (1.0f / dir.y) : 1e12f,
        abs(dir.z) > 1e-12f ? (1.0f / dir.z) : 1e12f
    );
    float3 rt1 = (root_min - orig) * inv;
    float3 rt2 = (root_max - orig) * inv;
    float3 rlo = min(rt1, rt2);
    float3 rhi = max(rt1, rt2);
    float r_tmin = max(t_min, max(rlo.x, max(rlo.y, rlo.z)));
    float r_tmax = min(t_max, min(rhi.x, min(rhi.y, rhi.z)));
    if (r_tmax < r_tmin) return false;

    uint stack[64];
    int sp = 0;
    stack[sp++] = 0u;
    const uint LEAF_BIT = 0x80000000u;

    while (sp > 0) {
        uint child = stack[--sp];
        if ((child & LEAF_BIT) != 0u) {
            uint pkt_c = (child >> 26) & 31u;
            uint pkt_s = child & 0x03FFFFFFu;
            for (uint pi = pkt_s; pi < pkt_s + pkt_c; ++pi) {
                GpuTriPacket4 pk = packets[pi];
                float4 hx = dir.y * pk.e2z - dir.z * pk.e2y;
                float4 hy = dir.z * pk.e2x - dir.x * pk.e2z;
                float4 hz = dir.x * pk.e2y - dir.y * pk.e2x;
                float4 det = pk.e1x * hx + pk.e1y * hy + pk.e1z * hz;
                uint4 sign = as_type<uint4>(det) & uint4(0x80000000u);
                float4 abs_det = as_type<float4>(as_type<uint4>(det) ^ sign);
                bool4 valid = abs_det > float4(1e-20f);

                float4 sx = float4(orig.x) - pk.v0x;
                float4 sy = float4(orig.y) - pk.v0y;
                float4 sz = float4(orig.z) - pk.v0z;
                float4 u_num = as_type<float4>(as_type<uint4>(sx * hx + sy * hy + sz * hz) ^ sign);
                float4 eps_d = abs_det * 1e-6f;
                bool4 ok_u = valid && (u_num >= -eps_d) && (u_num <= abs_det + eps_d);
                if (!any(ok_u)) continue;

                float4 qx = sy * pk.e1z - sz * pk.e1y;
                float4 qy = sz * pk.e1x - sx * pk.e1z;
                float4 qz = sx * pk.e1y - sy * pk.e1x;
                float4 v_num = as_type<float4>(as_type<uint4>(dir.x * qx + dir.y * qy + dir.z * qz) ^ sign);
                bool4 ok_uv = ok_u && (v_num >= -eps_d) && (u_num + v_num <= abs_det + eps_d);
                if (!any(ok_uv)) continue;

                float4 t_num = as_type<float4>(as_type<uint4>(pk.e2x * qx + pk.e2y * qy + pk.e2z * qz) ^ sign);
                bool4 hit = ok_uv && (t_num >= abs_det * t_min) && (t_num <= abs_det * t_max);
                if (any(hit)) return true;
            }
        } else {
            GpuBvh4Node node = nodes4[child];
            float4 t1x = (node.min_x - orig.x) * inv.x;
            float4 t2x = (node.max_x - orig.x) * inv.x;
            float4 tlo = max(float4(t_min), min(t1x, t2x));
            float4 thi = min(float4(t_max), max(t1x, t2x));

            float4 t1y = (node.min_y - orig.y) * inv.y;
            float4 t2y = (node.max_y - orig.y) * inv.y;
            tlo = max(tlo, min(t1y, t2y));
            thi = min(thi, max(t1y, t2y));

            float4 t1z = (node.min_z - orig.z) * inv.z;
            float4 t2z = (node.max_z - orig.z) * inv.z;
            tlo = max(tlo, min(t1z, t2z));
            thi = min(thi, max(t1z, t2z));

            bool4 ok = thi >= tlo;
            uint vm = node.meta.x;
            for (int lane = 0; lane < 4; ++lane) {
                if (ok[lane] && ((vm & (1u << lane)) != 0u) && sp < 64) {
                    stack[sp++] = node.children[lane];
                }
            }
        }
    }
    return false;
}

kernel void kernel_raytrace_ao(
    constant GpuRtParams& P [[buffer(0)]],
    device const GpuBvh4Node* nodes4 [[buffer(1)]],
    device const GpuTriPacket4* packets [[buffer(2)]],
    device const float4* hemi_dirs [[buffer(3)]],
    device const GpuTexel* texels [[buffer(4)]],
    device float* ao_out [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= P.counts.x) return;
    GpuTexel tex = texels[tid];
    float3 p = tex.pos.xyz;
    float3 n = tex.n_hi.xyz;
    float ray_eps = P.root_min.w;
    float ao_radius = P.origin_shift.w;
    float3 orig = (p + n * ray_eps) - P.origin_shift.xyz;

    float3 up = (abs(n.z) < 0.9f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 ao_t = normalize(cross(up, n));
    float3 ao_b = normalize(cross(n, ao_t));
    float spin = tex.n_low.w;
    float ss = sin(spin);
    float cs = cos(spin);

    uint hits = 0;
    uint ns = P.counts.y;
    for (uint s = 0; s < ns; ++s) {
        float3 d = hemi_dirs[s].xyz;
        float rx = d.x * cs - d.y * ss;
        float ry = d.x * ss + d.y * cs;
        float3 wdir = normalize(ao_t * rx + ao_b * ry + n * d.z);
        if (bvh4_any_hit(nodes4, packets, P.root_min.xyz, P.root_max.xyz, orig, wdir, ray_eps * 0.5f, ao_radius)) {
            hits++;
        }
    }
    ao_out[tid] = 1.0f - float(hits) / float(ns);
}
"#;
}
