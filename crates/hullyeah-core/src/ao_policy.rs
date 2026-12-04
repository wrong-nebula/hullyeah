//! Pure-Rust zero-dependency `int8`-quantized Multi-Cone SDF-AO Calibrator (`16 -> 24 -> 12 -> 1`,
//! ~844 B `int8`).
//!
//! Replaces hand-tuned 4-tap axial SDF AO + noisy 6-ray contact BVH blending with a 100%
//! noise-free, rotation-invariant 13-tap 3D hemisphere SDF cone descriptor calibrated directly
//! against 64-spp cosine-weighted hemisphere BVH Monte Carlo ground truth.
//!
//! Hardware-accelerated with 4-row batched SIMD on both `aarch64` (NEON) and `x86_64`
//! (runtime-dispatched AVX2 / SSE4.1), with bit-exact scalar fallback on `wasm32` / other targets.

use crate::bake::SdfGrid;
use crate::math::{Aabb, Vec3};

pub const AO_FEATURES: usize = 16;

/// Optimal 5-compare sorting network for 4 `f64` values (ascending).
#[inline]
fn sort4(mut v: [f64; 4]) -> [f64; 4] {
    if v[0] > v[1] { v.swap(0, 1); }
    if v[2] > v[3] { v.swap(2, 3); }
    if v[0] > v[2] { v.swap(0, 2); }
    if v[1] > v[3] { v.swap(1, 3); }
    if v[1] > v[2] { v.swap(1, 2); }
    v
}

/// Optimal 5-compare sorting network for 4 `f32` values (ascending).
#[inline]
fn sort4_f32(mut v: [f32; 4]) -> [f32; 4] {
    if v[0] > v[1] { v.swap(0, 1); }
    if v[2] > v[3] { v.swap(2, 3); }
    if v[0] > v[2] { v.swap(0, 2); }
    if v[1] > v[3] { v.swap(1, 3); }
    if v[1] > v[2] { v.swap(1, 2); }
    v
}

/// Extract 16 zero-allocation, rotation-invariant hemisphere SDF cone & cavity context features
/// for surface point `p_hi` with high-poly normal `n_hi` and low-poly normal `n_low`.
#[inline]
pub fn extract_ao_features(
    sdf: &SdfGrid,
    bb: &Aabb,
    p_hi: Vec3,
    n_hi: Vec3,
    n_low: Vec3,
    ao_radius: f64,
) -> [f64; AO_FEATURES] {
    let inv_15 = 1.0 / 1.5;

    // 1) 4 axial SDF taps along surface normal `n_hi`
    const AXIAL_R: [f64; 4] = [0.06, 0.16, 0.36, 0.75];
    let mut ax = [0.0_f64; 4];
    for k in 0..4 {
        let r = AXIAL_R[k] * ao_radius;
        ax[k] = (sdf.sample(p_hi + n_hi * r) / r).clamp(0.0, 1.5) * inv_15;
    }

    // Orthonormal tangent basis around `n_hi`
    let up = if n_hi.z.abs() < 0.9 {
        Vec3::new(0.0, 0.0, 1.0)
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let t = up.cross(n_hi).norm();
    let b = n_hi.cross(t).norm();

    // 2) 4 tilted mid-ring taps (45° off normal, azimuths 0/90/180/270°), sorted for azimuth invariance
    let r_mid = 0.22 * ao_radius;
    const C45: f64 = 0.7071067811865476;
    let mid_dirs = [
        n_hi * C45 + t * C45,
        n_hi * C45 - t * C45,
        n_hi * C45 + b * C45,
        n_hi * C45 - b * C45,
    ];
    let mut mid_v = [0.0_f64; 4];
    for k in 0..4 {
        mid_v[k] = (sdf.sample(p_hi + mid_dirs[k] * r_mid) / r_mid).clamp(0.0, 1.5) * inv_15;
    }
    let ms = sort4(mid_v);

    // 3) 4 tilted far-ring taps (55° off normal, azimuths 45/135/225/315°), sorted for azimuth invariance
    let r_far = 0.55 * ao_radius;
    const C55: f64 = 0.573576436351046;
    const S55_DIAG: f64 = 0.5792279653395693; // sin(55°) * cos(45°)
    let far_dirs = [
        n_hi * C55 + (t + b) * S55_DIAG,
        n_hi * C55 + (t - b) * S55_DIAG,
        n_hi * C55 + (b - t) * S55_DIAG,
        n_hi * C55 - (t + b) * S55_DIAG,
    ];
    let mut far_v = [0.0_f64; 4];
    for k in 0..4 {
        far_v[k] = (sdf.sample(p_hi + far_dirs[k] * r_far) / r_far).clamp(0.0, 1.5) * inv_15;
    }
    let fs = sort4(far_v);

    // 4) Sub-voxel near probe + voxel resolution ratio + normal alignment + cavity bbox depth
    let r_near = (sdf.voxel * 1.5).max(1e-5);
    let d_near = (sdf.sample(p_hi + n_hi * r_near) / r_near).clamp(0.0, 1.5) * inv_15;
    let voxel_ratio = (sdf.voxel / ao_radius.max(1e-5) * 4.0).clamp(0.0, 1.0);
    let n_align = n_hi.dot(n_low).clamp(0.0, 1.0);

    let sz = bb.size();
    let rx = ((p_hi.x - bb.min.x) / sz.x.max(1e-5)).clamp(0.0, 1.0);
    let ry = ((p_hi.y - bb.min.y) / sz.y.max(1e-5)).clamp(0.0, 1.0);
    let rz = ((p_hi.z - bb.min.z) / sz.z.max(1e-5)).clamp(0.0, 1.0);
    let bbox_interior = (rx.min(1.0 - rx).min(ry.min(1.0 - ry)).min(rz.min(1.0 - rz)) * 2.0).clamp(0.0, 1.0);

    [
        ax[0], ax[1], ax[2], ax[3],
        ms[0], ms[1], ms[2], ms[3],
        fs[0], fs[1], fs[2], fs[3],
        d_near,
        voxel_ratio,
        n_align,
        bbox_interior,
    ]
}

/// Fast `f32`-native fused feature extraction + SIMD `int8` MLP evaluation for `bake_maps`.
/// Avoids `f64` round-trips across 13 trilinear SDF taps per texel.
#[inline]
pub fn eval_sdf_ao_fast(
    sdf: &SdfGrid,
    bb_min: [f32; 3],
    bb_inv_size: [f32; 3],
    p_hi: Vec3,
    n_hi: Vec3,
    n_low: Vec3,
    ao_radius: f32,
) -> f64 {
    let px = p_hi.x as f32;
    let py = p_hi.y as f32;
    let pz = p_hi.z as f32;
    let nx = n_hi.x as f32;
    let ny = n_hi.y as f32;
    let nz = n_hi.z as f32;

    const INV_15: f32 = 1.0 / 1.5;

    // 1) 4 axial SDF taps along surface normal
    const AXIAL_R: [f32; 4] = [0.06, 0.16, 0.36, 0.75];
    let mut ax = [0.0_f32; 4];
    for k in 0..4 {
        let r = AXIAL_R[k] * ao_radius;
        let inv_r = 1.0 / r;
        ax[k] = (sdf.sample_f32(px + nx * r, py + ny * r, pz + nz * r) * inv_r).clamp(0.0, 1.5) * INV_15;
    }

    // Orthonormal tangent basis in f32
    let (tx, ty, tz) = if nz.abs() < 0.9 {
        let il = (nx * nx + ny * ny).sqrt().max(1e-12).recip();
        (-ny * il, nx * il, 0.0f32)
    } else {
        let il = (ny * ny + nz * nz).sqrt().max(1e-12).recip();
        (0.0f32, -nz * il, ny * il)
    };
    let bx = ny * tz - nz * ty;
    let by = nz * tx - nx * tz;
    let bz = nx * ty - ny * tx;

    // 2) 4 tilted mid-ring taps (45° off normal)
    let r_mid = 0.22 * ao_radius;
    let inv_mid = 1.0 / r_mid;
    let c45 = 0.70710678f32 * r_mid;
    let mnx = px + nx * c45;
    let mny = py + ny * c45;
    let mnz = pz + nz * c45;
    let mid_v = [
        (sdf.sample_f32(mnx + tx * c45, mny + ty * c45, mnz + tz * c45) * inv_mid).clamp(0.0, 1.5) * INV_15,
        (sdf.sample_f32(mnx - tx * c45, mny - ty * c45, mnz - tz * c45) * inv_mid).clamp(0.0, 1.5) * INV_15,
        (sdf.sample_f32(mnx + bx * c45, mny + by * c45, mnz + bz * c45) * inv_mid).clamp(0.0, 1.5) * INV_15,
        (sdf.sample_f32(mnx - bx * c45, mny - by * c45, mnz - bz * c45) * inv_mid).clamp(0.0, 1.5) * INV_15,
    ];
    let ms = sort4_f32(mid_v);

    // 3) 4 tilted far-ring taps (55° off normal)
    let r_far = 0.55 * ao_radius;
    let inv_far = 1.0 / r_far;
    let c55 = 0.57357644f32 * r_far;
    let s55 = 0.57922797f32 * r_far;
    let fnx = px + nx * c55;
    let fny = py + ny * c55;
    let fnz = pz + nz * c55;
    let tpb_x = (tx + bx) * s55;
    let tpb_y = (ty + by) * s55;
    let tpb_z = (tz + bz) * s55;
    let tmb_x = (tx - bx) * s55;
    let tmb_y = (ty - by) * s55;
    let tmb_z = (tz - bz) * s55;
    let far_v = [
        (sdf.sample_f32(fnx + tpb_x, fny + tpb_y, fnz + tpb_z) * inv_far).clamp(0.0, 1.5) * INV_15,
        (sdf.sample_f32(fnx + tmb_x, fny + tmb_y, fnz + tmb_z) * inv_far).clamp(0.0, 1.5) * INV_15,
        (sdf.sample_f32(fnx - tmb_x, fny - tmb_y, fnz - tmb_z) * inv_far).clamp(0.0, 1.5) * INV_15,
        (sdf.sample_f32(fnx - tpb_x, fny - tpb_y, fnz - tpb_z) * inv_far).clamp(0.0, 1.5) * INV_15,
    ];
    let fs = sort4_f32(far_v);

    // 4) Sub-voxel near probe + context features
    let vox_f = sdf.voxel as f32;
    let r_near = (vox_f * 1.5).max(1e-5);
    let d_near = (sdf.sample_f32(px + nx * r_near, py + ny * r_near, pz + nz * r_near) / r_near)
        .clamp(0.0, 1.5)
        * INV_15;
    let voxel_ratio = (vox_f / ao_radius.max(1e-5) * 4.0).clamp(0.0, 1.0);
    let n_align = (nx * (n_low.x as f32) + ny * (n_low.y as f32) + nz * (n_low.z as f32)).clamp(0.0, 1.0);

    let rx = ((px - bb_min[0]) * bb_inv_size[0]).clamp(0.0, 1.0);
    let ry = ((py - bb_min[1]) * bb_inv_size[1]).clamp(0.0, 1.0);
    let rz = ((pz - bb_min[2]) * bb_inv_size[2]).clamp(0.0, 1.0);
    let bbox_interior = (rx.min(1.0 - rx).min(ry.min(1.0 - ry)).min(rz.min(1.0 - rz)) * 2.0).clamp(0.0, 1.0);

    let feat = [
        ax[0], ax[1], ax[2], ax[3],
        ms[0], ms[1], ms[2], ms[3],
        fs[0], fs[1], fs[2], fs[3],
        d_near,
        voxel_ratio,
        n_align,
        bbox_interior,
    ];
    let mut xq = [0i8; AO_FEATURES];
    for i in 0..AO_FEATURES {
        xq[i] = (feat[i] * 127.0).round().clamp(-127.0, 127.0) as i8;
    }
    predict_sdf_ao_quantized(&xq)
}

// === AO_POLICY_WEIGHTS_START ===
// Compiled-in `int8` Multi-Cone SDF-AO Calibrator (844 B): trained on 606 disjoint Forma meshes (416091 64-spp surface samples).
// Val MAE = 0.0431 (fp32 = 0.0430, vs Fast-SDF-AO baseline 0.0584) · Pearson r = 0.9140 (vs baseline 0.8599).

const AW1: [i8; 384] = [
    47, 17, -7, 11, -10, 11, 17, 38, 33, -22, 22, 7, 21, -1, 13, 19,
    18, 26, -5, 11, 6, 3, -1, -36, -18, -2, -7, -31, 19, 30, 17, -30,
    6, -4, -12, 3, -5, 6, -5, -12, -3, -12, 0, 8, 2, -14, 2, -4,
    6, -13, -19, -9, -15, 11, 2, 4, 4, -3, 10, -14, -2, -14, 3, -7,
    -40, -30, -36, 10, -1, -42, -14, 8, 41, 18, 21, 18, -20, 33, -12, 6,
    -9, -11, 9, -7, 10, -4, 9, -13, -8, 5, 4, -4, 10, 11, -12, -9,
    -6, -30, -3, -27, -29, -15, -10, 64, -46, -41, -8, 30, -11, -2, 35, 17,
    5, -15, -11, -6, 3, -15, -7, -10, 0, -6, -1, -11, -11, -10, -6, -13,
    29, 9, 24, 17, -4, 18, 18, 3, -3, -28, 9, -2, 6, -2, 13, 22,
    -4, 33, 36, 42, 35, -4, 16, -53, -2, -24, 20, -18, 20, 51, 0, 1,
    28, 39, 5, -54, 5, 34, 17, 48, 23, -56, -21, -55, 26, -45, 3, 22,
    -14, 4, 11, -17, 2, 7, 1, -8, 7, 7, 4, -5, -6, 1, -5, -6,
    35, 23, 10, 3, 21, 15, 31, 28, 13, -4, 17, 12, -1, -9, -4, 11,
    -8, 3, 8, 5, -17, -13, -5, 13, 0, -7, 4, -9, -14, 9, -10, -6,
    10, 24, 19, 11, -2, -1, 10, 29, 18, 9, 9, 2, 7, -13, -13, 8,
    7, -8, -3, -10, -3, -12, -11, 5, -5, 10, -5, -12, -3, -8, -5, -16,
    6, 30, 43, 31, 56, 7, 29, -64, -4, 10, 3, -8, 4, 65, 8, -7,
    54, 58, 10, 6, -42, 2, 41, -57, -20, -80, 11, -52, 47, 70, -14, 55,
    7, -39, -20, -50, -64, -36, -17, 89, -50, -28, 4, 22, 19, -18, 13, -11,
    25, 19, -16, -9, -20, 13, 38, 38, 4, 7, 20, 2, 23, 5, 3, 24,
    -13, -4, 11, 7, -11, -14, -12, -18, -13, -5, 10, 1, -14, -14, 6, -13,
    -2, 8, -8, -2, -1, -4, -8, -15, -13, -9, 16, -8, -11, 4, 5, 9,
    76, 77, -53, -16, 2, 8, 17, -66, 35, -37, -8, -89, 62, 127, 32, 38,
    4, 3, 34, 43, -67, -4, 24, -22, 40, 44, -1, -50, 4, -5, 29, 12,
];
const AS1: f32 = 1.186627701e-04;
const AB1: [f32; 24] = [
    -0.163126, 0.208412, -0.319526, -0.134209, 0.806114, -0.054379, 1.079509, -0.104035,
    0.128291, 0.027396, -0.257967, -0.169738, -0.377689, -0.020150, -0.087977, -0.115245,
    -0.038497, 0.314177, 1.270194, -0.255379, -0.090684, -0.226036, -0.283534, -0.541128,
];
const AA1: f32 = 45.386117;

const AW2: [i8; 288] = [
    -13, 9, -3, -4, 33, 2, 5, -3, -3, 18, 21, -4, -18, -3, -7, 4,
    17, 8, -6, -16, -1, 2, 3, -13, 1, 10, -2, 5, -80, 0, -63, 1,
    0, 18, -10, 5, 14, -2, 0, 5, 33, -5, -124, -6, -6, 1, 17, 25,
    -5, 11, 0, -4, -127, 1, -6, -4, 0, 6, -6, -3, 8, 3, 2, 4,
    17, 10, -23, 2, -3, -4, 14, -4, 10, 0, -1, 2, -2, -4, 1, -1,
    12, 12, 5, 3, 10, 1, 2, 0, 5, 32, 0, 5, -2, -3, 22, 25,
    4, 11, -2, -2, -30, -1, -13, -6, 4, -1, 0, -5, 2, -5, -2, 0,
    3, 29, -15, 5, 4, -5, 29, 21, -2, 7, 1, -3, 9, 6, -3, 0,
    -7, 2, 40, 5, -14, -1, -5, 1, 1, 17, 10, -1, 5, -2, 21, 1,
    -3, 1, -3, -4, 1, 1, 1, 6, 3, 4, -1, -5, -4, -5, -5, -3,
    -7, -7, -4, -8, -4, 2, 3, -3, -2, 3, -3, -3, 4, -5, 1, 5,
    1, 2, -4, 0, 0, 2, 2, 5, -5, 0, -3, -5, 0, -5, 4, 1,
    1, 5, -3, -1, -68, -5, -40, -1, 7, 13, -8, -3, 3, 6, 5, 0,
    13, 2, -71, 10, -2, 0, 6, 33, 0, -4, -1, 3, -6, 2, -4, -3,
    2, 5, -2, -3, -6, -3, -5, -1, 1, -6, 5, 4, -6, -3, 2, -1,
    -2, -4, 3, -5, 4, 0, 0, 5, -3, -5, -3, 5, -25, 0, -8, 3,
    1, -3, 4, -2, 4, -5, -6, 2, 3, 0, -7, 3, -3, -1, -2, -1,
    1, -3, -7, 2, -5, 5, -9, -2, -9, -6, 2, 3, 2, 6, -2, 2,
];
const AS2: f32 = 7.266434851e-04;
const AB2: [f32; 12] = [
    0.404497, 0.036798, -0.094094, 0.324751, 0.183611, -0.134990, -0.147156, -0.170937,
    -0.005930, -0.165182, 0.035713, -0.038154,
];
const AA2: f32 = 15.765051;

const AW3: [i8; 12] = [
    -127, 114, 54, 42, 44, -126, 20, 22, 63, -24, -7, 2,
];
const AS3: f32 = 6.936418409e-04;
const AB3: f32 = 0.053129;

/// 4-row batched ARM64 NEON MLP (`16 -> 24 -> 12 -> 1`, bit-exact with scalar `i32` reference).
#[cfg(target_arch = "aarch64")]
#[inline]
fn predict_sdf_ao_neon(xq: &[i8; 16]) -> f64 {
    use std::arch::aarch64::*;
    unsafe {
        let vx = vld1q_s8(xq.as_ptr());
        let vx_lo = vget_low_s8(vx);
        let zero = vdupq_n_f32(0.0);
        let c127 = vdupq_n_f32(127.0);
        let vs1 = vdupq_n_f32(AS1);
        let va1 = vdupq_n_f32(AA1);

        let mut h1q = [0i8; 24];
        let mut o = 0usize;
        while o < 24 {
            let p = AW1.as_ptr().add(o * 16);
            let w0 = vld1q_s8(p);
            let w1 = vld1q_s8(p.add(16));
            let w2 = vld1q_s8(p.add(32));
            let w3 = vld1q_s8(p.add(48));

            let s0 = vaddq_s32(vpaddlq_s16(vmull_s8(vx_lo, vget_low_s8(w0))), vpaddlq_s16(vmull_high_s8(vx, w0)));
            let s1 = vaddq_s32(vpaddlq_s16(vmull_s8(vx_lo, vget_low_s8(w1))), vpaddlq_s16(vmull_high_s8(vx, w1)));
            let s2 = vaddq_s32(vpaddlq_s16(vmull_s8(vx_lo, vget_low_s8(w2))), vpaddlq_s16(vmull_high_s8(vx, w2)));
            let s3 = vaddq_s32(vpaddlq_s16(vmull_s8(vx_lo, vget_low_s8(w3))), vpaddlq_s16(vmull_high_s8(vx, w3)));

            let dots4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            let v = vfmaq_f32(vld1q_f32(AB1.as_ptr().add(o)), vcvtq_f32_s32(dots4), vs1);
            let q = vminq_f32(vmaxq_f32(vmulq_f32(v, va1), zero), c127);
            let qi = vcvtaq_s32_f32(q);
            let mut tmp = [0i32; 4];
            vst1q_s32(tmp.as_mut_ptr(), qi);
            h1q[o] = tmp[0] as i8;
            h1q[o + 1] = tmp[1] as i8;
            h1q[o + 2] = tmp[2] as i8;
            h1q[o + 3] = tmp[3] as i8;
            o += 4;
        }

        let vh0 = vld1q_s8(h1q.as_ptr());
        let vh0_lo = vget_low_s8(vh0);
        let vh1 = vld1_s8(h1q.as_ptr().add(16));
        let vs2 = vdupq_n_f32(AS2);
        let va2 = vdupq_n_f32(AA2);

        let mut acc_vec = vdupq_n_s32(0);
        let mut o2 = 0usize;
        while o2 < 12 {
            let p = AW2.as_ptr().add(o2 * 24);
            let w0a = vld1q_s8(p);
            let w0b = vld1_s8(p.add(16));
            let w1a = vld1q_s8(p.add(24));
            let w1b = vld1_s8(p.add(40));
            let w2a = vld1q_s8(p.add(48));
            let w2b = vld1_s8(p.add(64));
            let w3a = vld1q_s8(p.add(72));
            let w3b = vld1_s8(p.add(88));

            let s0 = vaddq_s32(
                vaddq_s32(vpaddlq_s16(vmull_s8(vh0_lo, vget_low_s8(w0a))), vpaddlq_s16(vmull_high_s8(vh0, w0a))),
                vpaddlq_s16(vmull_s8(vh1, w0b)),
            );
            let s1 = vaddq_s32(
                vaddq_s32(vpaddlq_s16(vmull_s8(vh0_lo, vget_low_s8(w1a))), vpaddlq_s16(vmull_high_s8(vh0, w1a))),
                vpaddlq_s16(vmull_s8(vh1, w1b)),
            );
            let s2 = vaddq_s32(
                vaddq_s32(vpaddlq_s16(vmull_s8(vh0_lo, vget_low_s8(w2a))), vpaddlq_s16(vmull_high_s8(vh0, w2a))),
                vpaddlq_s16(vmull_s8(vh1, w2b)),
            );
            let s3 = vaddq_s32(
                vaddq_s32(vpaddlq_s16(vmull_s8(vh0_lo, vget_low_s8(w3a))), vpaddlq_s16(vmull_high_s8(vh0, w3a))),
                vpaddlq_s16(vmull_s8(vh1, w3b)),
            );

            let dots4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            let v = vfmaq_f32(vld1q_f32(AB2.as_ptr().add(o2)), vcvtq_f32_s32(dots4), vs2);
            let q = vminq_f32(vmaxq_f32(vmulq_f32(v, va2), zero), c127);
            let qi = vcvtaq_s32_f32(q);
            let w3_4 = [
                AW3[o2] as i32,
                AW3[o2 + 1] as i32,
                AW3[o2 + 2] as i32,
                AW3[o2 + 3] as i32,
            ];
            acc_vec = vmlaq_s32(acc_vec, qi, vld1q_s32(w3_4.as_ptr()));
            o2 += 4;
        }

        let acc = vaddvq_s32(acc_vec);
        let logit = (((acc as f32) * AS3 + AB3) as f64).clamp(-12.0, 12.0);
        1.0 / (1.0 + (-logit).exp())
    }
}

/// Hardware x86_64 AVX2 exact signed `i8 x i8 -> i32` MLP (`16 -> 24 -> 12 -> 1`, bit-exact!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn predict_sdf_ao_avx2(xq: &[i8; 16]) -> f64 {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum256_i32(v: __m256i) -> i32 {
        let hi = _mm256_extracti128_si256(v, 1);
        let lo = _mm256_castsi256_si128(v);
        let s = _mm_add_epi32(lo, hi);
        let shuf = _mm_shuffle_epi32(s, 0b_01_00_11_10);
        let s2 = _mm_add_epi32(s, shuf);
        let shuf2 = _mm_shuffle_epi32(s2, 0b_00_01_00_01);
        _mm_cvtsi128_si32(_mm_add_epi32(s2, shuf2))
    }

    #[inline(always)]
    unsafe fn hsum128_i32(v: __m128i) -> i32 {
        let shuf = _mm_shuffle_epi32(v, 0b_01_00_11_10);
        let s2 = _mm_add_epi32(v, shuf);
        let shuf2 = _mm_shuffle_epi32(s2, 0b_00_01_00_01);
        _mm_cvtsi128_si32(_mm_add_epi32(s2, shuf2))
    }

    let vx16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xq.as_ptr() as *const __m128i));
    let mut h1q = [0i8; 24];
    for o in 0..24 {
        let w16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(AW1.as_ptr().add(o * 16) as *const __m128i));
        let acc = hsum256_i32(_mm256_madd_epi16(vx16, w16));
        let v = (acc as f32) * AS1 + AB1[o];
        if v > 0.0 {
            h1q[o] = (v * AA1).round().clamp(0.0, 127.0) as i8;
        }
    }

    let vh0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(h1q.as_ptr() as *const __m128i));
    let vh1 = _mm_cvtepi8_epi16(_mm_loadl_epi64(h1q.as_ptr().add(16) as *const __m128i));
    let mut acc3 = 0i32;
    for o in 0..12 {
        let p = AW2.as_ptr().add(o * 24);
        let w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p as *const __m128i));
        let w1 = _mm_cvtepi8_epi16(_mm_loadl_epi64(p.add(16) as *const __m128i));
        let acc = hsum256_i32(_mm256_madd_epi16(vh0, w0)) + hsum128_i32(_mm_madd_epi16(vh1, w1));
        let v = (acc as f32) * AS2 + AB2[o];
        if v > 0.0 {
            let h2 = (v * AA2).round().clamp(0.0, 127.0) as i32;
            acc3 += h2 * (AW3[o] as i32);
        }
    }
    let logit = (((acc3 as f32) * AS3 + AB3) as f64).clamp(-12.0, 12.0);
    1.0 / (1.0 + (-logit).exp())
}

/// Hardware x86_64 SSE4.1 exact signed `i8 x i8 -> i32` MLP (`16 -> 24 -> 12 -> 1`, bit-exact!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn predict_sdf_ao_sse41(xq: &[i8; 16]) -> f64 {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum128_i32(v: __m128i) -> i32 {
        let shuf = _mm_shuffle_epi32(v, 0b_01_00_11_10);
        let s2 = _mm_add_epi32(v, shuf);
        let shuf2 = _mm_shuffle_epi32(s2, 0b_00_01_00_01);
        _mm_cvtsi128_si32(_mm_add_epi32(s2, shuf2))
    }

    let vx_lo = _mm_cvtepi8_epi16(_mm_loadl_epi64(xq.as_ptr() as *const __m128i));
    let vx_hi = _mm_cvtepi8_epi16(_mm_loadl_epi64(xq.as_ptr().add(8) as *const __m128i));
    let mut h1q = [0i8; 24];
    for o in 0..24 {
        let p = AW1.as_ptr().add(o * 16);
        let w_lo = _mm_cvtepi8_epi16(_mm_loadl_epi64(p as *const __m128i));
        let w_hi = _mm_cvtepi8_epi16(_mm_loadl_epi64(p.add(8) as *const __m128i));
        let acc = hsum128_i32(_mm_add_epi32(_mm_madd_epi16(vx_lo, w_lo), _mm_madd_epi16(vx_hi, w_hi)));
        let v = (acc as f32) * AS1 + AB1[o];
        if v > 0.0 {
            h1q[o] = (v * AA1).round().clamp(0.0, 127.0) as i8;
        }
    }

    let vh0 = _mm_cvtepi8_epi16(_mm_loadl_epi64(h1q.as_ptr() as *const __m128i));
    let vh1 = _mm_cvtepi8_epi16(_mm_loadl_epi64(h1q.as_ptr().add(8) as *const __m128i));
    let vh2 = _mm_cvtepi8_epi16(_mm_loadl_epi64(h1q.as_ptr().add(16) as *const __m128i));
    let mut acc3 = 0i32;
    for o in 0..12 {
        let p = AW2.as_ptr().add(o * 24);
        let w0 = _mm_cvtepi8_epi16(_mm_loadl_epi64(p as *const __m128i));
        let w1 = _mm_cvtepi8_epi16(_mm_loadl_epi64(p.add(8) as *const __m128i));
        let w2 = _mm_cvtepi8_epi16(_mm_loadl_epi64(p.add(16) as *const __m128i));
        let sum = _mm_add_epi32(
            _mm_add_epi32(_mm_madd_epi16(vh0, w0), _mm_madd_epi16(vh1, w1)),
            _mm_madd_epi16(vh2, w2),
        );
        let acc = hsum128_i32(sum);
        let v = (acc as f32) * AS2 + AB2[o];
        if v > 0.0 {
            let h2 = (v * AA2).round().clamp(0.0, 127.0) as i32;
            acc3 += h2 * (AW3[o] as i32);
        }
    }
    let logit = (((acc3 as f32) * AS3 + AB3) as f64).clamp(-12.0, 12.0);
    1.0 / (1.0 + (-logit).exp())
}

/// Scalar bit-exact reference implementation (also used on `wasm32` / baseline targets & parity tests).
#[allow(dead_code)]
#[inline]
pub(crate) fn predict_sdf_ao_scalar(xq: &[i8; 16]) -> f64 {
    let mut h1q = [0i8; 24];
    for o in 0..24 {
        let row = o * 16;
        let mut acc = 0i32;
        for i in 0..16 {
            acc += (xq[i] as i32) * (AW1[row + i] as i32);
        }
        let v = (acc as f32) * AS1 + AB1[o];
        if v > 0.0 {
            h1q[o] = (v * AA1).round().clamp(0.0, 127.0) as i8;
        }
    }
    let mut acc3 = 0i32;
    for o in 0..12 {
        let row = o * 24;
        let mut acc = 0i32;
        for i in 0..24 {
            acc += (h1q[i] as i32) * (AW2[row + i] as i32);
        }
        let v = (acc as f32) * AS2 + AB2[o];
        if v > 0.0 {
            let h2 = (v * AA2).round().clamp(0.0, 127.0) as i32;
            acc3 += h2 * (AW3[o] as i32);
        }
    }
    let logit = (((acc3 as f32) * AS3 + AB3) as f64).clamp(-12.0, 12.0);
    1.0 / (1.0 + (-logit).exp())
}

#[inline]
pub(crate) fn predict_sdf_ao_quantized(xq: &[i8; 16]) -> f64 {
    #[cfg(target_arch = "aarch64")]
    {
        return predict_sdf_ao_neon(xq);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { predict_sdf_ao_avx2(xq) };
        }
        if std::is_x86_feature_detected!("sse4.1") {
            return unsafe { predict_sdf_ao_sse41(xq) };
        }
        return predict_sdf_ao_scalar(xq);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        predict_sdf_ao_scalar(xq)
    }
}

/// Predict calibrated, noise-free cosine-weighted hemisphere AO in `[0.0, 1.0]`.
#[inline]
pub fn predict_sdf_ao(feat: &[f64; AO_FEATURES]) -> f64 {
    let mut xq = [0i8; AO_FEATURES];
    for i in 0..AO_FEATURES {
        xq[i] = (feat[i] * 127.0).round().clamp(-127.0, 127.0) as i8;
    }
    predict_sdf_ao_quantized(&xq)
}

#[cfg(feature = "gpu")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GpuAoWeights {
    pub aw1: [i8; 384],
    pub aw2: [i8; 288],
    pub aw3: [i8; 16], // 12 weights + 4 pad
    pub ab1: [f32; 24],
    pub ab2: [f32; 12],
    pub scales: [f32; 8], // AS1, AA1, AS2, AA2, AS3, AB3, 0, 0
}

#[cfg(feature = "gpu")]
pub(crate) fn gpu_ao_weights() -> GpuAoWeights {
    let mut aw3 = [0i8; 16];
    aw3[..12].copy_from_slice(&AW3);
    GpuAoWeights {
        aw1: AW1,
        aw2: AW2,
        aw3,
        ab1: AB1,
        ab2: AB2,
        scales: [AS1, AA1, AS2, AA2, AS3, AB3, 0.0, 0.0],
    }
}
// === AO_POLICY_WEIGHTS_END ===
