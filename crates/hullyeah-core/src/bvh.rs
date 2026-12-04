//! Pure-Rust binned-SAH 4-wide SIMD BVH4 (`QBVH`) + SoA 4-triangle leaf packets
//! for closest-point projection, occlusion/surface raycasting, and self-intersection audits.
//!
//! Uses hardware `aarch64` NEON (`float32x4_t`) on Apple Silicon / ARM64, hardware `x86_64` SSE2
//! (`__m128`) on x86_64, and auto-vectorizable 4-lane scalar loops on `wasm32` / other targets —
//! with zero external dependencies, zero per-query stack memset (`MaybeUninit`), single-`u32`
//! packed child descriptors, and division-free sign-XOR 4-wide Möller–Trumbore.

use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, Ordering};
use crate::math::{Aabb, Vec3};
use crate::mesh::Mesh;
use crate::parallel::par_ranges;

const LEAF_BIT: u32 = 0x8000_0000;
const EMPTY_CHILD: u32 = u32::MAX;
const PKT_START_MASK: u32 = 0x03FF_FFFF; // 26 bits -> up to 67M packets (268M tris)
const PKT_CNT_SHIFT: u32 = 26;
const PKT_CNT_MAX_INLINE: u32 = 30; // 1..=30 packets inline; 31 = overflow lookup

#[inline(always)]
fn encode_leaf(pkt_start: usize, pkt_count: usize, overflow: &mut Vec<(u32, u32)>) -> u32 {
    if pkt_count <= PKT_CNT_MAX_INLINE as usize {
        LEAF_BIT | ((pkt_count as u32) << PKT_CNT_SHIFT) | (pkt_start as u32)
    } else {
        let ov_idx = overflow.len() as u32;
        overflow.push((pkt_start as u32, pkt_count as u32));
        LEAF_BIT | (31u32 << PKT_CNT_SHIFT) | ov_idx
    }
}

#[inline(always)]
fn decode_leaf(child: u32, overflow: &[(u32, u32)]) -> (usize, usize) {
    let cnt_bits = (child >> PKT_CNT_SHIFT) & 31;
    let payload = (child & PKT_START_MASK) as usize;
    if cnt_bits < 31 {
        (payload, cnt_bits as usize)
    } else {
        let (s, c) = overflow[payload];
        (s as usize, c as usize)
    }
}

/// Zero-memset fixed stack for `(child, entry_dist)` BVH4 traversal.
#[derive(Clone, Copy)]
struct StackItem {
    child: u32,
    dist: f32,
}

struct FastStackDist {
    buf: [MaybeUninit<StackItem>; 64],
    len: usize,
    overflow: Vec<StackItem>,
}

impl FastStackDist {
    #[inline(always)]
    fn new(root: StackItem) -> Self {
        let mut buf: [MaybeUninit<StackItem>; 64] = unsafe { MaybeUninit::uninit().assume_init() };
        buf[0].write(root);
        Self { buf, len: 1, overflow: Vec::new() }
    }

    #[inline(always)]
    fn push(&mut self, v: StackItem) {
        if self.len < 64 {
            self.buf[self.len].write(v);
            self.len += 1;
        } else {
            self.overflow.push(v);
        }
    }

    #[inline(always)]
    fn pop(&mut self) -> Option<StackItem> {
        if !self.overflow.is_empty() {
            return self.overflow.pop();
        }
        if self.len > 0 {
            self.len -= 1;
            Some(unsafe { self.buf[self.len].assume_init() })
        } else {
            None
        }
    }
}

/// Zero-memset fixed stack for `u32` node/leaf traversal (`any_hit`, `self_intersections`).
struct FastStackU32 {
    buf: [MaybeUninit<u32>; 64],
    len: usize,
    overflow: Vec<u32>,
}

impl FastStackU32 {
    #[inline(always)]
    fn new(root: u32) -> Self {
        let mut buf: [MaybeUninit<u32>; 64] = unsafe { MaybeUninit::uninit().assume_init() };
        buf[0].write(root);
        Self { buf, len: 1, overflow: Vec::new() }
    }

    #[inline(always)]
    fn reset(&mut self, root: u32) {
        self.overflow.clear();
        self.buf[0].write(root);
        self.len = 1;
    }

    #[inline(always)]
    fn push(&mut self, v: u32) {
        if self.len < 64 {
            self.buf[self.len].write(v);
            self.len += 1;
        } else {
            self.overflow.push(v);
        }
    }

    #[inline(always)]
    fn pop(&mut self) -> Option<u32> {
        if !self.overflow.is_empty() {
            return self.overflow.pop();
        }
        if self.len > 0 {
            self.len -= 1;
            Some(unsafe { self.buf[self.len].assume_init() })
        } else {
            None
        }
    }
}

/// Temporary triangle descriptor used during parallel SAH binary BVH construction.
#[derive(Clone, Copy)]
struct BuildTri {
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    centroid: Vec3,
    aabb: Aabb,
    tri_idx: u32,
}

/// Compact hot triangle geometry for exact `f64` closest-point & self-intersection leaf tests.
/// Kept separate from vertex normals (`TriAux`) to minimize L1 cache footprint during traversal.
#[derive(Clone, Copy)]
struct TriHot {
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    bb_min: [f32; 3],
    bb_max: [f32; 3],
    tri_idx: u32,
}

/// Cold per-triangle payload (vertex normals), loaded only when a hit improves `best`.
#[derive(Clone, Copy)]
struct TriAux {
    n0: Vec3,
    n1: Vec3,
    n2: Vec3,
    tri_idx: usize,
}

/// 64-byte aligned Structure-of-Arrays 4-triangle leaf packet for 4-wide SIMD Möller–Trumbore.
/// Vertices are shifted by `TriBvh::origin_shift` for full 24-bit `f32` precision anywhere in space.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct TriPacket4 {
    v0x: [f32; 4],
    v0y: [f32; 4],
    v0z: [f32; 4],
    e1x: [f32; 4],
    e1y: [f32; 4],
    e1z: [f32; 4],
    e2x: [f32; 4],
    e2y: [f32; 4],
    e2z: [f32; 4],
    tri_start: u32,
    lane_count: u8,
}

/// Temporary binary SAH node used during parallel construction before collapse into `Bvh4Node`.
#[derive(Clone, Copy)]
struct BinNode {
    min: [f32; 3],
    max: [f32; 3],
    a: u32, // leaf: start; internal: left child
    b: u32, // leaf: count | LEAF_BIT; internal: right child
}

impl BinNode {
    #[inline(always)]
    fn leaf(bb: &Aabb, shift: Vec3, start: usize, count: usize) -> Self {
        Self {
            min: [
                widen_min(bb.min.x - shift.x),
                widen_min(bb.min.y - shift.y),
                widen_min(bb.min.z - shift.z),
            ],
            max: [
                widen_max(bb.max.x - shift.x),
                widen_max(bb.max.y - shift.y),
                widen_max(bb.max.z - shift.z),
            ],
            a: start as u32,
            b: (count as u32) | LEAF_BIT,
        }
    }
    #[inline(always)]
    fn internal(bb: &Aabb, shift: Vec3, left: usize, right: usize) -> Self {
        Self {
            min: [
                widen_min(bb.min.x - shift.x),
                widen_min(bb.min.y - shift.y),
                widen_min(bb.min.z - shift.z),
            ],
            max: [
                widen_max(bb.max.x - shift.x),
                widen_max(bb.max.y - shift.y),
                widen_max(bb.max.z - shift.z),
            ],
            a: left as u32,
            b: right as u32,
        }
    }
    #[inline(always)]
    fn is_leaf(&self) -> bool {
        (self.b & LEAF_BIT) != 0
    }
    #[inline(always)]
    fn start(&self) -> usize {
        self.a as usize
    }
    #[inline(always)]
    fn count(&self) -> usize {
        (self.b & !LEAF_BIT) as usize
    }
    #[inline(always)]
    fn left(&self) -> usize {
        self.a as usize
    }
    #[inline(always)]
    fn right(&self) -> usize {
        self.b as usize
    }
    #[inline(always)]
    fn half_area(&self) -> f32 {
        let dx = (self.max[0] - self.min[0]).max(0.0);
        let dy = (self.max[1] - self.min[1]).max(0.0);
        let dz = (self.max[2] - self.min[2]).max(0.0);
        dx * dy + dy * dz + dz * dx
    }
}

/// 128-byte (2 cache lines) 4-wide SIMD BVH4 (`QBVH`) internal node in SoA layout.
/// Every traversal step tests all 4 child AABBs simultaneously via NEON / SSE2.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Bvh4Node {
    min_x: [f32; 4],
    max_x: [f32; 4],
    min_y: [f32; 4],
    max_y: [f32; 4],
    min_z: [f32; 4],
    max_z: [f32; 4],
    /// Single-`u32` child slots:
    /// - Internal: child `Bvh4Node` index.
    /// - Leaf: `LEAF_BIT | (pkt_count << 26) | pkt_start`.
    /// - Empty: `EMPTY_CHILD`.
    children: [u32; 4],
    /// 4-bit active lane bitmask (`bit i == 1` iff `children[i] != EMPTY_CHILD`).
    valid_mask: u32,
}

impl Bvh4Node {
    #[inline(always)]
    fn empty() -> Self {
        Self {
            min_x: [1e30; 4],
            max_x: [-1e30; 4],
            min_y: [1e30; 4],
            max_y: [-1e30; 4],
            min_z: [1e30; 4],
            max_z: [-1e30; 4],
            children: [EMPTY_CHILD; 4],
            valid_mask: 0,
        }
    }
}

#[inline(always)]
fn widen_min(v: f64) -> f32 {
    let f = v as f32;
    f - f.abs() * 1e-5 - 1e-6
}

#[inline(always)]
fn widen_max(v: f64) -> f32 {
    let f = v as f32;
    f + f.abs() * 1e-5 + 1e-6
}

// ============================================================================
// 4-Wide SIMD Kernels: ARM64 NEON, x86_64 SSE2, and Scalar / WASM Fallback
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn aabb4_ray_hit(
    node: &Bvh4Node,
    orig: [f32; 3],
    inv: [f32; 3],
    tmin: f32,
    tmax: f32,
) -> (u32, [f32; 4]) {
    use std::arch::aarch64::*;
    unsafe {
        let ox = vdupq_n_f32(orig[0]);
        let oy = vdupq_n_f32(orig[1]);
        let oz = vdupq_n_f32(orig[2]);
        let ix = vdupq_n_f32(inv[0]);
        let iy = vdupq_n_f32(inv[1]);
        let iz = vdupq_n_f32(inv[2]);

        let t1x = vmulq_f32(vsubq_f32(vld1q_f32(node.min_x.as_ptr()), ox), ix);
        let t2x = vmulq_f32(vsubq_f32(vld1q_f32(node.max_x.as_ptr()), ox), ix);
        let mut tlo = vmaxq_f32(vdupq_n_f32(tmin), vminq_f32(t1x, t2x));
        let mut thi = vminq_f32(vdupq_n_f32(tmax), vmaxq_f32(t1x, t2x));

        let t1y = vmulq_f32(vsubq_f32(vld1q_f32(node.min_y.as_ptr()), oy), iy);
        let t2y = vmulq_f32(vsubq_f32(vld1q_f32(node.max_y.as_ptr()), oy), iy);
        tlo = vmaxq_f32(tlo, vminq_f32(t1y, t2y));
        thi = vminq_f32(thi, vmaxq_f32(t1y, t2y));

        let t1z = vmulq_f32(vsubq_f32(vld1q_f32(node.min_z.as_ptr()), oz), iz);
        let t2z = vmulq_f32(vsubq_f32(vld1q_f32(node.max_z.as_ptr()), oz), iz);
        tlo = vmaxq_f32(tlo, vminq_f32(t1z, t2z));
        thi = vminq_f32(thi, vmaxq_f32(t1z, t2z));

        let hit = vcgeq_f32(thi, tlo);
        const BITS: [u32; 4] = [1, 2, 4, 8];
        let mask = vaddvq_u32(vandq_u32(hit, vld1q_u32(BITS.as_ptr()))) & node.valid_mask;
        let mut out_t = [0.0f32; 4];
        if mask != 0 {
            vst1q_f32(out_t.as_mut_ptr(), tlo);
        }
        (mask, out_t)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn aabb4_ray_hit(
    node: &Bvh4Node,
    orig: [f32; 3],
    inv: [f32; 3],
    tmin: f32,
    tmax: f32,
) -> (u32, [f32; 4]) {
    use std::arch::x86_64::*;
    unsafe {
        let ox = _mm_set1_ps(orig[0]);
        let oy = _mm_set1_ps(orig[1]);
        let oz = _mm_set1_ps(orig[2]);
        let ix = _mm_set1_ps(inv[0]);
        let iy = _mm_set1_ps(inv[1]);
        let iz = _mm_set1_ps(inv[2]);

        let t1x = _mm_mul_ps(_mm_sub_ps(_mm_load_ps(node.min_x.as_ptr()), ox), ix);
        let t2x = _mm_mul_ps(_mm_sub_ps(_mm_load_ps(node.max_x.as_ptr()), ox), ix);
        let mut tlo = _mm_max_ps(_mm_set1_ps(tmin), _mm_min_ps(t1x, t2x));
        let mut thi = _mm_min_ps(_mm_set1_ps(tmax), _mm_max_ps(t1x, t2x));

        let t1y = _mm_mul_ps(_mm_sub_ps(_mm_load_ps(node.min_y.as_ptr()), oy), iy);
        let t2y = _mm_mul_ps(_mm_sub_ps(_mm_load_ps(node.max_y.as_ptr()), oy), iy);
        tlo = _mm_max_ps(tlo, _mm_min_ps(t1y, t2y));
        thi = _mm_min_ps(thi, _mm_max_ps(t1y, t2y));

        let t1z = _mm_mul_ps(_mm_sub_ps(_mm_load_ps(node.min_z.as_ptr()), oz), iz);
        let t2z = _mm_mul_ps(_mm_sub_ps(_mm_load_ps(node.max_z.as_ptr()), oz), iz);
        tlo = _mm_max_ps(tlo, _mm_min_ps(t1z, t2z));
        thi = _mm_min_ps(thi, _mm_max_ps(t1z, t2z));

        let mask = (_mm_movemask_ps(_mm_cmpge_ps(thi, tlo)) as u32) & node.valid_mask;
        let mut out_t = [0.0f32; 4];
        if mask != 0 {
            _mm_storeu_ps(out_t.as_mut_ptr(), tlo);
        }
        (mask, out_t)
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
fn aabb4_ray_hit(
    node: &Bvh4Node,
    orig: [f32; 3],
    inv: [f32; 3],
    tmin: f32,
    tmax: f32,
) -> (u32, [f32; 4]) {
    let mut mask = 0u32;
    let mut out_t = [0.0f32; 4];
    for i in 0..4 {
        let tx1 = (node.min_x[i] - orig[0]) * inv[0];
        let tx2 = (node.max_x[i] - orig[0]) * inv[0];
        let mut tlo = tmin.max(tx1.min(tx2));
        let mut thi = tmax.min(tx1.max(tx2));
        let ty1 = (node.min_y[i] - orig[1]) * inv[1];
        let ty2 = (node.max_y[i] - orig[1]) * inv[1];
        tlo = tlo.max(ty1.min(ty2));
        thi = thi.min(ty1.max(ty2));
        let tz1 = (node.min_z[i] - orig[2]) * inv[2];
        let tz2 = (node.max_z[i] - orig[2]) * inv[2];
        tlo = tlo.max(tz1.min(tz2));
        thi = thi.min(tz1.max(tz2));
        out_t[i] = tlo;
        if thi >= tlo {
            mask |= 1 << i;
        }
    }
    (mask & node.valid_mask, out_t)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn aabb4_dist_sq(node: &Bvh4Node, p: [f32; 3]) -> [f32; 4] {
    use std::arch::aarch64::*;
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let px = vdupq_n_f32(p[0]);
        let py = vdupq_n_f32(p[1]);
        let pz = vdupq_n_f32(p[2]);

        let dx = vmaxq_f32(
            vmaxq_f32(vsubq_f32(vld1q_f32(node.min_x.as_ptr()), px), zero),
            vsubq_f32(px, vld1q_f32(node.max_x.as_ptr())),
        );
        let dy = vmaxq_f32(
            vmaxq_f32(vsubq_f32(vld1q_f32(node.min_y.as_ptr()), py), zero),
            vsubq_f32(py, vld1q_f32(node.max_y.as_ptr())),
        );
        let dz = vmaxq_f32(
            vmaxq_f32(vsubq_f32(vld1q_f32(node.min_z.as_ptr()), pz), zero),
            vsubq_f32(pz, vld1q_f32(node.max_z.as_ptr())),
        );

        let d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
        let mut out = [0.0f32; 4];
        vst1q_f32(out.as_mut_ptr(), d2);
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn aabb4_dist_sq(node: &Bvh4Node, p: [f32; 3]) -> [f32; 4] {
    use std::arch::x86_64::*;
    unsafe {
        let zero = _mm_setzero_ps();
        let px = _mm_set1_ps(p[0]);
        let py = _mm_set1_ps(p[1]);
        let pz = _mm_set1_ps(p[2]);

        let dx = _mm_max_ps(
            _mm_max_ps(_mm_sub_ps(_mm_load_ps(node.min_x.as_ptr()), px), zero),
            _mm_sub_ps(px, _mm_load_ps(node.max_x.as_ptr())),
        );
        let dy = _mm_max_ps(
            _mm_max_ps(_mm_sub_ps(_mm_load_ps(node.min_y.as_ptr()), py), zero),
            _mm_sub_ps(py, _mm_load_ps(node.max_y.as_ptr())),
        );
        let dz = _mm_max_ps(
            _mm_max_ps(_mm_sub_ps(_mm_load_ps(node.min_z.as_ptr()), pz), zero),
            _mm_sub_ps(pz, _mm_load_ps(node.max_z.as_ptr())),
        );

        let d2 = _mm_add_ps(
            _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy)),
            _mm_mul_ps(dz, dz),
        );
        let mut out = [0.0f32; 4];
        _mm_storeu_ps(out.as_mut_ptr(), d2);
        out
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
fn aabb4_dist_sq(node: &Bvh4Node, p: [f32; 3]) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    for i in 0..4 {
        let dx = (node.min_x[i] - p[0]).max(0.0).max(p[0] - node.max_x[i]);
        let dy = (node.min_y[i] - p[1]).max(0.0).max(p[1] - node.max_y[i]);
        let dz = (node.min_z[i] - p[2]).max(0.0).max(p[2] - node.max_z[i]);
        out[i] = dx * dx + dy * dy + dz * dz;
    }
    out
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn aabb4_overlaps(node: &Bvh4Node, bmin: [f32; 3], bmax: [f32; 3]) -> u32 {
    use std::arch::aarch64::*;
    unsafe {
        let ok_x = vandq_u32(
            vcleq_f32(vld1q_f32(node.min_x.as_ptr()), vdupq_n_f32(bmax[0])),
            vcgeq_f32(vld1q_f32(node.max_x.as_ptr()), vdupq_n_f32(bmin[0])),
        );
        let ok_y = vandq_u32(
            vcleq_f32(vld1q_f32(node.min_y.as_ptr()), vdupq_n_f32(bmax[1])),
            vcgeq_f32(vld1q_f32(node.max_y.as_ptr()), vdupq_n_f32(bmin[1])),
        );
        let ok_z = vandq_u32(
            vcleq_f32(vld1q_f32(node.min_z.as_ptr()), vdupq_n_f32(bmax[2])),
            vcgeq_f32(vld1q_f32(node.max_z.as_ptr()), vdupq_n_f32(bmin[2])),
        );
        let ok = vandq_u32(vandq_u32(ok_x, ok_y), ok_z);
        const BITS: [u32; 4] = [1, 2, 4, 8];
        vaddvq_u32(vandq_u32(ok, vld1q_u32(BITS.as_ptr()))) & node.valid_mask
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn aabb4_overlaps(node: &Bvh4Node, bmin: [f32; 3], bmax: [f32; 3]) -> u32 {
    use std::arch::x86_64::*;
    unsafe {
        let ok_x = _mm_and_ps(
            _mm_cmple_ps(_mm_load_ps(node.min_x.as_ptr()), _mm_set1_ps(bmax[0])),
            _mm_cmpge_ps(_mm_load_ps(node.max_x.as_ptr()), _mm_set1_ps(bmin[0])),
        );
        let ok_y = _mm_and_ps(
            _mm_cmple_ps(_mm_load_ps(node.min_y.as_ptr()), _mm_set1_ps(bmax[1])),
            _mm_cmpge_ps(_mm_load_ps(node.max_y.as_ptr()), _mm_set1_ps(bmin[1])),
        );
        let ok_z = _mm_and_ps(
            _mm_cmple_ps(_mm_load_ps(node.min_z.as_ptr()), _mm_set1_ps(bmax[2])),
            _mm_cmpge_ps(_mm_load_ps(node.max_z.as_ptr()), _mm_set1_ps(bmin[2])),
        );
        (_mm_movemask_ps(_mm_and_ps(_mm_and_ps(ok_x, ok_y), ok_z)) as u32) & node.valid_mask
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
fn aabb4_overlaps(node: &Bvh4Node, bmin: [f32; 3], bmax: [f32; 3]) -> u32 {
    let mut mask = 0u32;
    for i in 0..4 {
        if node.min_x[i] <= bmax[0]
            && node.max_x[i] >= bmin[0]
            && node.min_y[i] <= bmax[1]
            && node.max_y[i] >= bmin[1]
            && node.min_z[i] <= bmax[2]
            && node.max_z[i] >= bmin[2]
        {
            mask |= 1 << i;
        }
    }
    mask & node.valid_mask
}

/// Division-free 4-wide SIMD Möller–Trumbore occlusion test (`any_hit`).
/// Uses sign-bit XOR to handle two-sided triangles with ZERO floating-point divisions and
/// early-exits immediately if all 4 lanes fail the `u` barycentric test.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn tri4_any_hit(
    pkt: &TriPacket4,
    orig: [f32; 3],
    dir: [f32; 3],
    t_min: f32,
    t_max: f32,
) -> bool {
    use std::arch::aarch64::*;
    unsafe {
        let dx = vdupq_n_f32(dir[0]);
        let dy = vdupq_n_f32(dir[1]);
        let dz = vdupq_n_f32(dir[2]);

        let e1x = vld1q_f32(pkt.e1x.as_ptr());
        let e1y = vld1q_f32(pkt.e1y.as_ptr());
        let e1z = vld1q_f32(pkt.e1z.as_ptr());
        let e2x = vld1q_f32(pkt.e2x.as_ptr());
        let e2y = vld1q_f32(pkt.e2y.as_ptr());
        let e2z = vld1q_f32(pkt.e2z.as_ptr());

        let hx = vfmsq_f32(vmulq_f32(dy, e2z), dz, e2y);
        let hy = vfmsq_f32(vmulq_f32(dz, e2x), dx, e2z);
        let hz = vfmsq_f32(vmulq_f32(dx, e2y), dy, e2x);

        let det = vfmaq_f32(vfmaq_f32(vmulq_f32(e1x, hx), e1y, hy), e1z, hz);
        let sign = vandq_u32(vreinterpretq_u32_f32(det), vdupq_n_u32(0x8000_0000));
        let abs_det = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(det), sign));
        let valid_det = vcgtq_f32(abs_det, vdupq_n_f32(1e-20));

        let sx = vsubq_f32(vdupq_n_f32(orig[0]), vld1q_f32(pkt.v0x.as_ptr()));
        let sy = vsubq_f32(vdupq_n_f32(orig[1]), vld1q_f32(pkt.v0y.as_ptr()));
        let sz = vsubq_f32(vdupq_n_f32(orig[2]), vld1q_f32(pkt.v0z.as_ptr()));

        let u_raw = vfmaq_f32(vfmaq_f32(vmulq_f32(sx, hx), sy, hy), sz, hz);
        let u_num = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(u_raw), sign));
        let eps_d = vmulq_f32(abs_det, vdupq_n_f32(1e-6));
        let u_lo = vnegq_f32(eps_d);
        let u_hi = vaddq_f32(abs_det, eps_d);
        let ok_u = vandq_u32(valid_det, vandq_u32(vcgeq_f32(u_num, u_lo), vcleq_f32(u_num, u_hi)));
        if vmaxvq_u32(ok_u) == 0 {
            return false;
        }

        let qx = vfmsq_f32(vmulq_f32(sy, e1z), sz, e1y);
        let qy = vfmsq_f32(vmulq_f32(sz, e1x), sx, e1z);
        let qz = vfmsq_f32(vmulq_f32(sx, e1y), sy, e1x);

        let v_raw = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, qx), dy, qy), dz, qz);
        let v_num = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(v_raw), sign));
        let ok_uv = vandq_u32(
            ok_u,
            vandq_u32(vcgeq_f32(v_num, u_lo), vcleq_f32(vaddq_f32(u_num, v_num), u_hi)),
        );
        if vmaxvq_u32(ok_uv) == 0 {
            return false;
        }

        let t_raw = vfmaq_f32(vfmaq_f32(vmulq_f32(e2x, qx), e2y, qy), e2z, qz);
        let t_num = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(t_raw), sign));
        let ok_t = vandq_u32(
            vcgeq_f32(t_num, vmulq_f32(abs_det, vdupq_n_f32(t_min))),
            vcleq_f32(t_num, vmulq_f32(abs_det, vdupq_n_f32(t_max))),
        );
        vmaxvq_u32(vandq_u32(ok_uv, ok_t)) != 0
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn tri4_any_hit(
    pkt: &TriPacket4,
    orig: [f32; 3],
    dir: [f32; 3],
    t_min: f32,
    t_max: f32,
) -> bool {
    use std::arch::x86_64::*;
    unsafe {
        let dx = _mm_set1_ps(dir[0]);
        let dy = _mm_set1_ps(dir[1]);
        let dz = _mm_set1_ps(dir[2]);

        let e1x = _mm_load_ps(pkt.e1x.as_ptr());
        let e1y = _mm_load_ps(pkt.e1y.as_ptr());
        let e1z = _mm_load_ps(pkt.e1z.as_ptr());
        let e2x = _mm_load_ps(pkt.e2x.as_ptr());
        let e2y = _mm_load_ps(pkt.e2y.as_ptr());
        let e2z = _mm_load_ps(pkt.e2z.as_ptr());

        let hx = _mm_sub_ps(_mm_mul_ps(dy, e2z), _mm_mul_ps(dz, e2y));
        let hy = _mm_sub_ps(_mm_mul_ps(dz, e2x), _mm_mul_ps(dx, e2z));
        let hz = _mm_sub_ps(_mm_mul_ps(dx, e2y), _mm_mul_ps(dy, e2x));

        let det = _mm_add_ps(_mm_add_ps(_mm_mul_ps(e1x, hx), _mm_mul_ps(e1y, hy)), _mm_mul_ps(e1z, hz));
        let sign_bit = _mm_castsi128_ps(_mm_set1_epi32(i32::MIN));
        let sign = _mm_and_ps(det, sign_bit);
        let abs_det = _mm_xor_ps(det, sign);
        let valid_det = _mm_cmpgt_ps(abs_det, _mm_set1_ps(1e-20));

        let sx = _mm_sub_ps(_mm_set1_ps(orig[0]), _mm_load_ps(pkt.v0x.as_ptr()));
        let sy = _mm_sub_ps(_mm_set1_ps(orig[1]), _mm_load_ps(pkt.v0y.as_ptr()));
        let sz = _mm_sub_ps(_mm_set1_ps(orig[2]), _mm_load_ps(pkt.v0z.as_ptr()));

        let u_num = _mm_xor_ps(
            _mm_add_ps(_mm_add_ps(_mm_mul_ps(sx, hx), _mm_mul_ps(sy, hy)), _mm_mul_ps(sz, hz)),
            sign,
        );
        let eps_d = _mm_mul_ps(abs_det, _mm_set1_ps(1e-6));
        let u_lo = _mm_sub_ps(_mm_setzero_ps(), eps_d);
        let u_hi = _mm_add_ps(abs_det, eps_d);
        let ok_u = _mm_and_ps(valid_det, _mm_and_ps(_mm_cmpge_ps(u_num, u_lo), _mm_cmple_ps(u_num, u_hi)));
        if _mm_movemask_ps(ok_u) == 0 {
            return false;
        }

        let qx = _mm_sub_ps(_mm_mul_ps(sy, e1z), _mm_mul_ps(sz, e1y));
        let qy = _mm_sub_ps(_mm_mul_ps(sz, e1x), _mm_mul_ps(sx, e1z));
        let qz = _mm_sub_ps(_mm_mul_ps(sx, e1y), _mm_mul_ps(sy, e1x));

        let v_num = _mm_xor_ps(
            _mm_add_ps(_mm_add_ps(_mm_mul_ps(dx, qx), _mm_mul_ps(dy, qy)), _mm_mul_ps(dz, qz)),
            sign,
        );
        let ok_uv = _mm_and_ps(
            ok_u,
            _mm_and_ps(_mm_cmpge_ps(v_num, u_lo), _mm_cmple_ps(_mm_add_ps(u_num, v_num), u_hi)),
        );
        if _mm_movemask_ps(ok_uv) == 0 {
            return false;
        }

        let t_num = _mm_xor_ps(
            _mm_add_ps(_mm_add_ps(_mm_mul_ps(e2x, qx), _mm_mul_ps(e2y, qy)), _mm_mul_ps(e2z, qz)),
            sign,
        );
        let ok_t = _mm_and_ps(
            _mm_cmpge_ps(t_num, _mm_mul_ps(abs_det, _mm_set1_ps(t_min))),
            _mm_cmple_ps(t_num, _mm_mul_ps(abs_det, _mm_set1_ps(t_max))),
        );
        _mm_movemask_ps(_mm_and_ps(ok_uv, ok_t)) != 0
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
fn tri4_any_hit(
    pkt: &TriPacket4,
    orig: [f32; 3],
    dir: [f32; 3],
    t_min: f32,
    t_max: f32,
) -> bool {
    for i in 0..pkt.lane_count as usize {
        let hx = dir[1] * pkt.e2z[i] - dir[2] * pkt.e2y[i];
        let hy = dir[2] * pkt.e2x[i] - dir[0] * pkt.e2z[i];
        let hz = dir[0] * pkt.e2y[i] - dir[1] * pkt.e2x[i];
        let det = pkt.e1x[i] * hx + pkt.e1y[i] * hy + pkt.e1z[i] * hz;
        if det.abs() <= 1e-20 {
            continue;
        }
        let inv = 1.0 / det;
        let sx = orig[0] - pkt.v0x[i];
        let sy = orig[1] - pkt.v0y[i];
        let sz = orig[2] - pkt.v0z[i];
        let u = (sx * hx + sy * hy + sz * hz) * inv;
        if u < -1e-6 || u > 1.0 + 1e-6 {
            continue;
        }
        let qx = sy * pkt.e1z[i] - sz * pkt.e1y[i];
        let qy = sz * pkt.e1x[i] - sx * pkt.e1z[i];
        let qz = sx * pkt.e1y[i] - sy * pkt.e1x[i];
        let v = (dir[0] * qx + dir[1] * qy + dir[2] * qz) * inv;
        if v < -1e-6 || u + v > 1.0 + 1e-6 {
            continue;
        }
        let t = (pkt.e2x[i] * qx + pkt.e2y[i] * qy + pkt.e2z[i] * qz) * inv;
        if t >= t_min && t <= t_max {
            return true;
        }
    }
    false
}

/// Division-free 4-wide SIMD Möller–Trumbore closest-hit test (`ray_hit_bary`).
/// Divides ONLY when at least one lane hits within `[t_min, best_t]`, directly updating
/// `(best_t, best_slot, best_u, best_v, hit_found)` with zero tuple return overhead.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn tri4_closest_hit(
    pkt: &TriPacket4,
    orig: [f32; 3],
    dir: [f32; 3],
    t_min: f32,
    best_t: &mut f32,
    best_slot: &mut usize,
    best_u: &mut f32,
    best_v: &mut f32,
    hit_found: &mut bool,
) {
    use std::arch::aarch64::*;
    unsafe {
        let dx = vdupq_n_f32(dir[0]);
        let dy = vdupq_n_f32(dir[1]);
        let dz = vdupq_n_f32(dir[2]);

        let e1x = vld1q_f32(pkt.e1x.as_ptr());
        let e1y = vld1q_f32(pkt.e1y.as_ptr());
        let e1z = vld1q_f32(pkt.e1z.as_ptr());
        let e2x = vld1q_f32(pkt.e2x.as_ptr());
        let e2y = vld1q_f32(pkt.e2y.as_ptr());
        let e2z = vld1q_f32(pkt.e2z.as_ptr());

        let hx = vfmsq_f32(vmulq_f32(dy, e2z), dz, e2y);
        let hy = vfmsq_f32(vmulq_f32(dz, e2x), dx, e2z);
        let hz = vfmsq_f32(vmulq_f32(dx, e2y), dy, e2x);

        let det = vfmaq_f32(vfmaq_f32(vmulq_f32(e1x, hx), e1y, hy), e1z, hz);
        let sign = vandq_u32(vreinterpretq_u32_f32(det), vdupq_n_u32(0x8000_0000));
        let abs_det = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(det), sign));
        let valid_det = vcgtq_f32(abs_det, vdupq_n_f32(1e-20));

        let sx = vsubq_f32(vdupq_n_f32(orig[0]), vld1q_f32(pkt.v0x.as_ptr()));
        let sy = vsubq_f32(vdupq_n_f32(orig[1]), vld1q_f32(pkt.v0y.as_ptr()));
        let sz = vsubq_f32(vdupq_n_f32(orig[2]), vld1q_f32(pkt.v0z.as_ptr()));

        let u_num = vreinterpretq_f32_u32(veorq_u32(
            vreinterpretq_u32_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(sx, hx), sy, hy), sz, hz)),
            sign,
        ));
        let eps_d = vmulq_f32(abs_det, vdupq_n_f32(1e-6));
        let u_lo = vnegq_f32(eps_d);
        let u_hi = vaddq_f32(abs_det, eps_d);
        let ok_u = vandq_u32(valid_det, vandq_u32(vcgeq_f32(u_num, u_lo), vcleq_f32(u_num, u_hi)));
        if vmaxvq_u32(ok_u) == 0 {
            return;
        }

        let qx = vfmsq_f32(vmulq_f32(sy, e1z), sz, e1y);
        let qy = vfmsq_f32(vmulq_f32(sz, e1x), sx, e1z);
        let qz = vfmsq_f32(vmulq_f32(sx, e1y), sy, e1x);

        let v_num = vreinterpretq_f32_u32(veorq_u32(
            vreinterpretq_u32_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(dx, qx), dy, qy), dz, qz)),
            sign,
        ));
        let ok_uv = vandq_u32(
            ok_u,
            vandq_u32(vcgeq_f32(v_num, u_lo), vcleq_f32(vaddq_f32(u_num, v_num), u_hi)),
        );
        if vmaxvq_u32(ok_uv) == 0 {
            return;
        }

        let t_num = vreinterpretq_f32_u32(veorq_u32(
            vreinterpretq_u32_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(e2x, qx), e2y, qy), e2z, qz)),
            sign,
        ));
        let ok_t = vandq_u32(
            vcgeq_f32(t_num, vmulq_f32(abs_det, vdupq_n_f32(t_min))),
            vcleq_f32(t_num, vmulq_f32(abs_det, vdupq_n_f32(*best_t))),
        );
        let hit = vandq_u32(ok_uv, ok_t);
        const BITS: [u32; 4] = [1, 2, 4, 8];
        let mut mask = vaddvq_u32(vandq_u32(hit, vld1q_u32(BITS.as_ptr())));
        if mask == 0 {
            return;
        }

        let mut d_arr = [0.0f32; 4];
        let mut t_arr = [0.0f32; 4];
        let mut u_arr = [0.0f32; 4];
        let mut v_arr = [0.0f32; 4];
        vst1q_f32(d_arr.as_mut_ptr(), abs_det);
        vst1q_f32(t_arr.as_mut_ptr(), t_num);
        vst1q_f32(u_arr.as_mut_ptr(), u_num);
        vst1q_f32(v_arr.as_mut_ptr(), v_num);
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let inv = 1.0 / d_arr[lane];
            let ht = t_arr[lane] * inv;
            if ht <= *best_t {
                *best_t = ht;
                *best_slot = pkt.tri_start as usize + lane;
                *best_u = u_arr[lane] * inv;
                *best_v = v_arr[lane] * inv;
                *hit_found = true;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn tri4_closest_hit(
    pkt: &TriPacket4,
    orig: [f32; 3],
    dir: [f32; 3],
    t_min: f32,
    best_t: &mut f32,
    best_slot: &mut usize,
    best_u: &mut f32,
    best_v: &mut f32,
    hit_found: &mut bool,
) {
    use std::arch::x86_64::*;
    unsafe {
        let dx = _mm_set1_ps(dir[0]);
        let dy = _mm_set1_ps(dir[1]);
        let dz = _mm_set1_ps(dir[2]);

        let e1x = _mm_load_ps(pkt.e1x.as_ptr());
        let e1y = _mm_load_ps(pkt.e1y.as_ptr());
        let e1z = _mm_load_ps(pkt.e1z.as_ptr());
        let e2x = _mm_load_ps(pkt.e2x.as_ptr());
        let e2y = _mm_load_ps(pkt.e2y.as_ptr());
        let e2z = _mm_load_ps(pkt.e2z.as_ptr());

        let hx = _mm_sub_ps(_mm_mul_ps(dy, e2z), _mm_mul_ps(dz, e2y));
        let hy = _mm_sub_ps(_mm_mul_ps(dz, e2x), _mm_mul_ps(dx, e2z));
        let hz = _mm_sub_ps(_mm_mul_ps(dx, e2y), _mm_mul_ps(dy, e2x));

        let det = _mm_add_ps(_mm_add_ps(_mm_mul_ps(e1x, hx), _mm_mul_ps(e1y, hy)), _mm_mul_ps(e1z, hz));
        let sign_bit = _mm_castsi128_ps(_mm_set1_epi32(i32::MIN));
        let sign = _mm_and_ps(det, sign_bit);
        let abs_det = _mm_xor_ps(det, sign);
        let valid_det = _mm_cmpgt_ps(abs_det, _mm_set1_ps(1e-20));

        let sx = _mm_sub_ps(_mm_set1_ps(orig[0]), _mm_load_ps(pkt.v0x.as_ptr()));
        let sy = _mm_sub_ps(_mm_set1_ps(orig[1]), _mm_load_ps(pkt.v0y.as_ptr()));
        let sz = _mm_sub_ps(_mm_set1_ps(orig[2]), _mm_load_ps(pkt.v0z.as_ptr()));

        let u_num = _mm_xor_ps(
            _mm_add_ps(_mm_add_ps(_mm_mul_ps(sx, hx), _mm_mul_ps(sy, hy)), _mm_mul_ps(sz, hz)),
            sign,
        );
        let eps_d = _mm_mul_ps(abs_det, _mm_set1_ps(1e-6));
        let u_lo = _mm_sub_ps(_mm_setzero_ps(), eps_d);
        let u_hi = _mm_add_ps(abs_det, eps_d);
        let ok_u = _mm_and_ps(valid_det, _mm_and_ps(_mm_cmpge_ps(u_num, u_lo), _mm_cmple_ps(u_num, u_hi)));
        if _mm_movemask_ps(ok_u) == 0 {
            return;
        }

        let qx = _mm_sub_ps(_mm_mul_ps(sy, e1z), _mm_mul_ps(sz, e1y));
        let qy = _mm_sub_ps(_mm_mul_ps(sz, e1x), _mm_mul_ps(sx, e1z));
        let qz = _mm_sub_ps(_mm_mul_ps(sx, e1y), _mm_mul_ps(sy, e1x));

        let v_num = _mm_xor_ps(
            _mm_add_ps(_mm_add_ps(_mm_mul_ps(dx, qx), _mm_mul_ps(dy, qy)), _mm_mul_ps(dz, qz)),
            sign,
        );
        let ok_uv = _mm_and_ps(
            ok_u,
            _mm_and_ps(_mm_cmpge_ps(v_num, u_lo), _mm_cmple_ps(_mm_add_ps(u_num, v_num), u_hi)),
        );
        if _mm_movemask_ps(ok_uv) == 0 {
            return;
        }

        let t_num = _mm_xor_ps(
            _mm_add_ps(_mm_add_ps(_mm_mul_ps(e2x, qx), _mm_mul_ps(e2y, qy)), _mm_mul_ps(e2z, qz)),
            sign,
        );
        let ok_t = _mm_and_ps(
            _mm_cmpge_ps(t_num, _mm_mul_ps(abs_det, _mm_set1_ps(t_min))),
            _mm_cmple_ps(t_num, _mm_mul_ps(abs_det, _mm_set1_ps(*best_t))),
        );
        let mut mask = _mm_movemask_ps(_mm_and_ps(ok_uv, ok_t)) as u32;
        if mask == 0 {
            return;
        }

        let mut d_arr = [0.0f32; 4];
        let mut t_arr = [0.0f32; 4];
        let mut u_arr = [0.0f32; 4];
        let mut v_arr = [0.0f32; 4];
        _mm_storeu_ps(d_arr.as_mut_ptr(), abs_det);
        _mm_storeu_ps(t_arr.as_mut_ptr(), t_num);
        _mm_storeu_ps(u_arr.as_mut_ptr(), u_num);
        _mm_storeu_ps(v_arr.as_mut_ptr(), v_num);
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let inv = 1.0 / d_arr[lane];
            let ht = t_arr[lane] * inv;
            if ht <= *best_t {
                *best_t = ht;
                *best_slot = pkt.tri_start as usize + lane;
                *best_u = u_arr[lane] * inv;
                *best_v = v_arr[lane] * inv;
                *hit_found = true;
            }
        }
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
fn tri4_closest_hit(
    pkt: &TriPacket4,
    orig: [f32; 3],
    dir: [f32; 3],
    t_min: f32,
    best_t: &mut f32,
    best_slot: &mut usize,
    best_u: &mut f32,
    best_v: &mut f32,
    hit_found: &mut bool,
) {
    for i in 0..pkt.lane_count as usize {
        let hx = dir[1] * pkt.e2z[i] - dir[2] * pkt.e2y[i];
        let hy = dir[2] * pkt.e2x[i] - dir[0] * pkt.e2z[i];
        let hz = dir[0] * pkt.e2y[i] - dir[1] * pkt.e2x[i];
        let det = pkt.e1x[i] * hx + pkt.e1y[i] * hy + pkt.e1z[i] * hz;
        if det.abs() <= 1e-20 {
            continue;
        }
        let inv = 1.0 / det;
        let sx = orig[0] - pkt.v0x[i];
        let sy = orig[1] - pkt.v0y[i];
        let sz = orig[2] - pkt.v0z[i];
        let u = (sx * hx + sy * hy + sz * hz) * inv;
        if u < -1e-6 || u > 1.0 + 1e-6 {
            continue;
        }
        let qx = sy * pkt.e1z[i] - sz * pkt.e1y[i];
        let qy = sz * pkt.e1x[i] - sx * pkt.e1z[i];
        let qz = sx * pkt.e1y[i] - sy * pkt.e1x[i];
        let v = (dir[0] * qx + dir[1] * qy + dir[2] * qz) * inv;
        if v < -1e-6 || u + v > 1.0 + 1e-6 {
            continue;
        }
        let t = (pkt.e2x[i] * qx + pkt.e2y[i] * qy + pkt.e2z[i] * qz) * inv;
        if t >= t_min && t <= *best_t {
            *best_t = t;
            *best_slot = pkt.tri_start as usize + i;
            *best_u = u;
            *best_v = v;
            *hit_found = true;
        }
    }
}

/// Push up to 4 hit children onto `stack` sorted FARTHEST first so NEAREST pops first.
#[inline(always)]
fn push_sorted_desc_dist(stack: &mut FastStackDist, mut items: [StackItem; 4], n: usize) {
    match n {
        0 => {}
        1 => stack.push(items[0]),
        2 => {
            if items[0].dist < items[1].dist {
                items.swap(0, 1);
            }
            stack.push(items[0]);
            stack.push(items[1]);
        }
        3 => {
            if items[0].dist < items[1].dist { items.swap(0, 1); }
            if items[1].dist < items[2].dist { items.swap(1, 2); }
            if items[0].dist < items[1].dist { items.swap(0, 1); }
            stack.push(items[0]);
            stack.push(items[1]);
            stack.push(items[2]);
        }
        _ => {
            if items[0].dist < items[1].dist { items.swap(0, 1); }
            if items[2].dist < items[3].dist { items.swap(2, 3); }
            if items[0].dist < items[2].dist { items.swap(0, 2); }
            if items[1].dist < items[3].dist { items.swap(1, 3); }
            if items[1].dist < items[2].dist { items.swap(1, 2); }
            stack.push(items[0]);
            stack.push(items[1]);
            stack.push(items[2]);
            stack.push(items[3]);
        }
    }
}

/// Push up to 4 hit children onto a `u32` stack sorted FARTHEST first so NEAREST pops first (`any_hit`).
#[inline(always)]
fn push_sorted_desc_u32(stack: &mut FastStackU32, mut c: [u32; 4], mut d: [f32; 4], n: usize) {
    match n {
        0 => {}
        1 => stack.push(c[0]),
        2 => {
            if d[0] < d[1] {
                c.swap(0, 1);
            }
            stack.push(c[0]);
            stack.push(c[1]);
        }
        3 => {
            if d[0] < d[1] { c.swap(0, 1); d.swap(0, 1); }
            if d[1] < d[2] { c.swap(1, 2); d.swap(1, 2); }
            if d[0] < d[1] { c.swap(0, 1); }
            stack.push(c[0]);
            stack.push(c[1]);
            stack.push(c[2]);
        }
        _ => {
            if d[0] < d[1] { c.swap(0, 1); d.swap(0, 1); }
            if d[2] < d[3] { c.swap(2, 3); d.swap(2, 3); }
            if d[0] < d[2] { c.swap(0, 2); d.swap(0, 2); }
            if d[1] < d[3] { c.swap(1, 3); d.swap(1, 3); }
            if d[1] < d[2] { c.swap(1, 2); }
            stack.push(c[0]);
            stack.push(c[1]);
            stack.push(c[2]);
            stack.push(c[3]);
        }
    }
}

/// Split self-intersection counts separating within-shell defects from cross-component overlaps.
#[derive(Debug, Clone, Default)]
pub struct SelfIntersectionSplit {
    pub total_pairs: usize,
    pub within_pairs: usize,
    pub cross_pairs: usize,
    pub intersecting_faces: usize,
    /// Unique unordered `(comp_a, comp_b)` component pairs that interpenetrate (links contact graph).
    pub cross_edges: Vec<(usize, usize)>,
}

pub struct TriBvh {
    origin_shift: Vec3,
    root_min: [f32; 3],
    root_max: [f32; 3],
    nodes4: Vec<Bvh4Node>,
    packets: Vec<TriPacket4>,
    leaf_overflow: Vec<(u32, u32)>,
    tri_hot: Vec<TriHot>,
    tri_aux: Vec<TriAux>,
}

impl TriBvh {
    pub fn build(mesh: &Mesh) -> Self {
        if mesh.tris.is_empty() {
            return Self {
                origin_shift: Vec3::ZERO,
                root_min: [0.0; 3],
                root_max: [0.0; 3],
                nodes4: Vec::new(),
                packets: Vec::new(),
                leaf_overflow: Vec::new(),
                tri_hot: Vec::new(),
                tri_aux: Vec::new(),
            };
        }

        let mut v_norms = vec![Vec3::ZERO; mesh.verts.len()];
        for &t in &mesh.tris {
            let n = (mesh.verts[t[1]] - mesh.verts[t[0]]).cross(mesh.verts[t[2]] - mesh.verts[t[0]]);
            v_norms[t[0]] = v_norms[t[0]] + n;
            v_norms[t[1]] = v_norms[t[1]] + n;
            v_norms[t[2]] = v_norms[t[2]] + n;
        }
        for n in &mut v_norms {
            *n = if n.len_sq() > 1e-18 { n.norm() } else { Vec3::new(0.0, 0.0, 1.0) };
        }

        let mut full_bb = Aabb::empty();
        let mut tris = Vec::with_capacity(mesh.tris.len());
        for (ti, &t) in mesh.tris.iter().enumerate() {
            let v0 = mesh.verts[t[0]];
            let v1 = mesh.verts[t[1]];
            let v2 = mesh.verts[t[2]];
            let mut bb = Aabb::empty();
            bb.expand(v0);
            bb.expand(v1);
            bb.expand(v2);
            full_bb.expand(bb.min);
            full_bb.expand(bb.max);
            tris.push(BuildTri {
                v0,
                v1,
                v2,
                centroid: (v0 + v1 + v2) * (1.0 / 3.0),
                aabb: bb,
                tri_idx: ti as u32,
            });
        }

        let origin_shift = (full_bb.min + full_bb.max) * 0.5;
        let root_min = [
            widen_min(full_bb.min.x - origin_shift.x),
            widen_min(full_bb.min.y - origin_shift.y),
            widen_min(full_bb.min.z - origin_shift.z),
        ];
        let root_max = [
            widen_max(full_bb.max.x - origin_shift.x),
            widen_max(full_bb.max.y - origin_shift.y),
            widen_max(full_bb.max.z - origin_shift.z),
        ];

        // 1) Parallel 8-bin SAH binary BVH build
        let mut bin_nodes = Vec::with_capacity(tris.len().max(1) * 2);
        let n = tris.len();
        build_node_par(&mut tris, &mut bin_nodes, origin_shift, 0, n, 0);

        // 2) Split into cache-hot geometry (`tri_hot`) and cold normals (`tri_aux`)
        let mut tri_hot = Vec::with_capacity(n);
        let mut tri_aux = Vec::with_capacity(n);
        for t in &tris {
            let ti = t.tri_idx as usize;
            let idx3 = mesh.tris[ti];
            tri_hot.push(TriHot {
                v0: t.v0,
                v1: t.v1,
                v2: t.v2,
                bb_min: [
                    widen_min(t.aabb.min.x - origin_shift.x),
                    widen_min(t.aabb.min.y - origin_shift.y),
                    widen_min(t.aabb.min.z - origin_shift.z),
                ],
                bb_max: [
                    widen_max(t.aabb.max.x - origin_shift.x),
                    widen_max(t.aabb.max.y - origin_shift.y),
                    widen_max(t.aabb.max.z - origin_shift.z),
                ],
                tri_idx: t.tri_idx,
            });
            tri_aux.push(TriAux {
                n0: v_norms[idx3[0]],
                n1: v_norms[idx3[1]],
                n2: v_norms[idx3[2]],
                tri_idx: ti,
            });
        }

        // 3) Collapse binary BVH -> 4-wide SIMD BVH4 + SoA 4-triangle leaf packets
        let mut nodes4 = Vec::with_capacity((bin_nodes.len() / 2).max(1));
        let mut packets = Vec::with_capacity((n + 3) / 4 + 8);
        let mut leaf_overflow = Vec::new();
        if bin_nodes[0].is_leaf() {
            let mut root = Bvh4Node::empty();
            let bn = &bin_nodes[0];
            let (pkt_start, pkt_count) = pack_leaf_packets(&tri_hot, origin_shift, bn.start(), bn.count(), &mut packets);
            root.min_x[0] = bn.min[0];
            root.max_x[0] = bn.max[0];
            root.min_y[0] = bn.min[1];
            root.max_y[0] = bn.max[1];
            root.min_z[0] = bn.min[2];
            root.max_z[0] = bn.max[2];
            root.children[0] = encode_leaf(pkt_start, pkt_count, &mut leaf_overflow);
            root.valid_mask = 1;
            nodes4.push(root);
        } else {
            collapse_to_bvh4(
                &bin_nodes,
                0,
                &tri_hot,
                origin_shift,
                &mut nodes4,
                &mut packets,
                &mut leaf_overflow,
            );
        }

        Self {
            origin_shift,
            root_min,
            root_max,
            nodes4,
            packets,
            leaf_overflow,
            tri_hot,
            tri_aux,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.nodes4.is_empty()
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_buffers(&self) -> (&[u8], usize, &[u8], usize, Vec3, [f32; 3], [f32; 3], bool) {
        const _: () = assert!(std::mem::size_of::<Bvh4Node>() == 128);
        const _: () = assert!(std::mem::size_of::<TriPacket4>() == 192);
        let nb = unsafe {
            std::slice::from_raw_parts(
                self.nodes4.as_ptr() as *const u8,
                self.nodes4.len() * std::mem::size_of::<Bvh4Node>(),
            )
        };
        let pb = unsafe {
            std::slice::from_raw_parts(
                self.packets.as_ptr() as *const u8,
                self.packets.len() * std::mem::size_of::<TriPacket4>(),
            )
        };
        (
            nb,
            self.nodes4.len(),
            pb,
            self.packets.len(),
            self.origin_shift,
            self.root_min,
            self.root_max,
            self.leaf_overflow.is_empty(),
        )
    }

    #[inline(always)]
    fn leaf_tri_range(&self, child: u32) -> (usize, usize) {
        let (pkt_start, pkt_count) = decode_leaf(child, &self.leaf_overflow);
        let s = self.packets[pkt_start].tri_start as usize;
        let last = &self.packets[pkt_start + pkt_count - 1];
        let e = last.tri_start as usize + last.lane_count as usize;
        (s, e)
    }

    #[inline(always)]
    fn root_ray_ok(&self, orig: [f32; 3], inv: [f32; 3], tmin: f32, tmax: f32) -> bool {
        let tx1 = (self.root_min[0] - orig[0]) * inv[0];
        let tx2 = (self.root_max[0] - orig[0]) * inv[0];
        let mut tlo = tmin.max(tx1.min(tx2));
        let mut thi = tmax.min(tx1.max(tx2));
        let ty1 = (self.root_min[1] - orig[1]) * inv[1];
        let ty2 = (self.root_max[1] - orig[1]) * inv[1];
        tlo = tlo.max(ty1.min(ty2));
        thi = thi.min(ty1.max(ty2));
        let tz1 = (self.root_min[2] - orig[2]) * inv[2];
        let tz2 = (self.root_max[2] - orig[2]) * inv[2];
        tlo = tlo.max(tz1.min(tz2));
        thi = thi.min(tz1.max(tz2));
        thi >= tlo
    }

    /// Count pairs of non-adjacent self-intersecting triangles via BVH4 AABB pruning +
    /// exact edge-vs-triangle Möller–Trumbore piercing test.
    pub fn count_self_intersections(&self, mesh: &Mesh, max_limit: usize) -> usize {
        self.collect_self_intersections(mesh, max_limit, None)
    }

    /// Return all triangle indices participating in at least one non-adjacent self-intersection.
    pub fn self_intersecting_tris(&self, mesh: &Mesh) -> Vec<usize> {
        let mut hit = vec![false; mesh.tris.len()];
        self.collect_self_intersections(mesh, 0, Some(&mut hit));
        hit.into_iter()
            .enumerate()
            .filter_map(|(i, b)| if b { Some(i) } else { None })
            .collect()
    }

    /// Split non-adjacent self-intersections into within-component vs. cross-component pairs,
    /// also returning unique `(comp_a, comp_b)` piercing edges for the spatial contact graph.
    pub fn count_self_intersections_split(
        &self,
        mesh: &Mesh,
        tri_comp: &[usize],
        max_limit: usize,
    ) -> SelfIntersectionSplit {
        let mut out = SelfIntersectionSplit::default();
        if self.nodes4.is_empty() || mesh.tris.len() < 2 || tri_comp.len() != mesh.tris.len() {
            return out;
        }
        let mut hit = vec![false; mesh.tris.len()];
        let mut stack = FastStackU32::new(0);
        let mut cross_edges: Vec<(usize, usize)> = Vec::new();
        let shift = self.origin_shift;

        'outer: for (ti, &t1) in mesh.tris.iter().enumerate() {
            let a0 = mesh.verts[t1[0]];
            let a1 = mesh.verts[t1[1]];
            let a2 = mesh.verts[t1[2]];
            let mut bb = Aabb::empty();
            bb.expand(a0);
            bb.expand(a1);
            bb.expand(a2);
            let ca = tri_comp[ti];
            let bmin = [
                widen_min(bb.min.x - shift.x),
                widen_min(bb.min.y - shift.y),
                widen_min(bb.min.z - shift.z),
            ];
            let bmax = [
                widen_max(bb.max.x - shift.x),
                widen_max(bb.max.y - shift.y),
                widen_max(bb.max.z - shift.z),
            ];

            stack.reset(0);
            while let Some(child) = stack.pop() {
                if (child & LEAF_BIT) != 0 {
                    let (ts, te) = self.leaf_tri_range(child);
                    for bt in &self.tri_hot[ts..te] {
                        let tj = bt.tri_idx as usize;
                        if tj <= ti || !aabb_f32_overlaps(bt.bb_min, bt.bb_max, bmin, bmax) {
                            continue;
                        }
                        let t2 = mesh.tris[tj];
                        if shares_vertex(t1, t2) {
                            continue;
                        }
                        if tri_tri_intersect_strict(a0, a1, a2, bt.v0, bt.v1, bt.v2) {
                            out.total_pairs += 1;
                            hit[ti] = true;
                            hit[tj] = true;
                            let cb = tri_comp[tj];
                            if ca == cb {
                                out.within_pairs += 1;
                            } else {
                                out.cross_pairs += 1;
                                let edge = if ca < cb { (ca, cb) } else { (cb, ca) };
                                cross_edges.push(edge);
                            }
                            if max_limit > 0 && out.total_pairs >= max_limit {
                                break 'outer;
                            }
                        }
                    }
                } else {
                    let node = &self.nodes4[child as usize];
                    let mut mask = aabb4_overlaps(node, bmin, bmax);
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        stack.push(node.children[lane]);
                    }
                }
            }
        }
        cross_edges.sort_unstable();
        cross_edges.dedup();
        out.intersecting_faces = hit.into_iter().filter(|&b| b).count();
        out.cross_edges = cross_edges;
        out
    }

    /// Bounded closest-point search returning `(other_comp, dist_sq)` for any triangle belonging to
    /// a different component (`tri_comp[ti] != my_comp`) within `max_dist_sq`.
    pub fn closest_point_other_comp(
        &self,
        p: Vec3,
        my_comp: usize,
        tri_comp: &[usize],
        max_dist_sq: f64,
    ) -> Option<(usize, f64)> {
        if self.nodes4.is_empty() || tri_comp.is_empty() {
            return None;
        }
        let mut best_d2 = max_dist_sq;
        let mut best_comp: Option<usize> = None;
        let pf = [
            (p.x - self.origin_shift.x) as f32,
            (p.y - self.origin_shift.y) as f32,
            (p.z - self.origin_shift.z) as f32,
        ];

        let mut stack = FastStackDist::new(StackItem { child: 0, dist: 0.0 });
        while let Some(item) = stack.pop() {
            if (item.dist as f64) > best_d2 {
                continue;
            }
            if (item.child & LEAF_BIT) != 0 {
                let (ts, te) = self.leaf_tri_range(item.child);
                for t in &self.tri_hot[ts..te] {
                    let comp = tri_comp[t.tri_idx as usize];
                    if comp == my_comp {
                        continue;
                    }
                    let (q, _, _, _) = closest_pt_on_tri(p, t.v0, t.v1, t.v2);
                    let d2 = (q - p).len_sq();
                    if d2 <= best_d2 {
                        best_d2 = d2;
                        best_comp = Some(comp);
                    }
                }
            } else {
                let node = &self.nodes4[item.child as usize];
                let d4 = aabb4_dist_sq(node, pf);
                let mut hits = [StackItem { child: 0, dist: 0.0 }; 4];
                let mut n = 0usize;
                let mut vm = node.valid_mask;
                while vm != 0 {
                    let i = vm.trailing_zeros() as usize;
                    vm &= vm - 1;
                    if (d4[i] as f64) <= best_d2 {
                        hits[n] = StackItem { child: node.children[i], dist: d4[i] };
                        n += 1;
                    }
                }
                push_sorted_desc_dist(&mut stack, hits, n);
            }
        }
        best_comp.map(|c| (c, best_d2))
    }

    /// Exact squared distance from `p` to the closest triangle where `tri_mask[tri_idx]` is true.
    pub fn closest_dist_sq_in_mask(&self, p: Vec3, tri_mask: &[bool]) -> Option<f64> {
        if self.nodes4.is_empty() {
            return None;
        }
        let mut best_d2 = f64::INFINITY;
        let pf = [
            (p.x - self.origin_shift.x) as f32,
            (p.y - self.origin_shift.y) as f32,
            (p.z - self.origin_shift.z) as f32,
        ];
        let mut stack = FastStackDist::new(StackItem { child: 0, dist: 0.0 });
        while let Some(item) = stack.pop() {
            if (item.dist as f64) >= best_d2 {
                continue;
            }
            if (item.child & LEAF_BIT) != 0 {
                let (ts, te) = self.leaf_tri_range(item.child);
                for t in &self.tri_hot[ts..te] {
                    if !tri_mask[t.tri_idx as usize] {
                        continue;
                    }
                    let (q, _, _, _) = closest_pt_on_tri(p, t.v0, t.v1, t.v2);
                    let d2 = (q - p).len_sq();
                    if d2 < best_d2 {
                        best_d2 = d2;
                    }
                }
            } else {
                let node = &self.nodes4[item.child as usize];
                let d4 = aabb4_dist_sq(node, pf);
                let mut hits = [StackItem { child: 0, dist: 0.0 }; 4];
                let mut n = 0usize;
                let mut vm = node.valid_mask;
                while vm != 0 {
                    let i = vm.trailing_zeros() as usize;
                    vm &= vm - 1;
                    if (d4[i] as f64) < best_d2 {
                        hits[n] = StackItem { child: node.children[i], dist: d4[i] };
                        n += 1;
                    }
                }
                push_sorted_desc_dist(&mut stack, hits, n);
            }
        }
        if best_d2.is_finite() { Some(best_d2) } else { None }
    }

    fn collect_self_intersections(
        &self,
        mesh: &Mesh,
        max_limit: usize,
        mut mark: Option<&mut [bool]>,
    ) -> usize {
        if self.nodes4.is_empty() || mesh.tris.len() < 2 {
            return 0;
        }
        let n_tris = mesh.tris.len();
        let need_mark = mark.is_some();
        let stop = AtomicBool::new(false);
        let shift = self.origin_shift;

        let chunks = par_ranges(n_tris, 256, |start, end| {
            let mut local_count = 0usize;
            let mut local_marked: Vec<usize> = Vec::new();
            let mut stack = FastStackU32::new(0);

            for ti in start..end {
                if max_limit > 0 && stop.load(Ordering::Relaxed) {
                    break;
                }
                let t1 = mesh.tris[ti];
                let a0 = mesh.verts[t1[0]];
                let a1 = mesh.verts[t1[1]];
                let a2 = mesh.verts[t1[2]];
                let mut bb = Aabb::empty();
                bb.expand(a0);
                bb.expand(a1);
                bb.expand(a2);

                let bmin = [
                    widen_min(bb.min.x - shift.x),
                    widen_min(bb.min.y - shift.y),
                    widen_min(bb.min.z - shift.z),
                ];
                let bmax = [
                    widen_max(bb.max.x - shift.x),
                    widen_max(bb.max.y - shift.y),
                    widen_max(bb.max.z - shift.z),
                ];
                stack.reset(0);
                while let Some(child) = stack.pop() {
                    if (child & LEAF_BIT) != 0 {
                        let (ts, te) = self.leaf_tri_range(child);
                        for bt in &self.tri_hot[ts..te] {
                            let tj = bt.tri_idx as usize;
                            if tj <= ti || !aabb_f32_overlaps(bt.bb_min, bt.bb_max, bmin, bmax) {
                                continue;
                            }
                            let t2 = mesh.tris[tj];
                            if shares_vertex(t1, t2) {
                                continue;
                            }
                            if tri_tri_intersect_strict(a0, a1, a2, bt.v0, bt.v1, bt.v2) {
                                local_count += 1;
                                if need_mark {
                                    local_marked.push(ti);
                                    local_marked.push(tj);
                                }
                                if max_limit > 0 && local_count >= max_limit {
                                    stop.store(true, Ordering::Relaxed);
                                    return (local_count, local_marked);
                                }
                            }
                        }
                    } else {
                        let node = &self.nodes4[child as usize];
                        let mut mask = aabb4_overlaps(node, bmin, bmax);
                        while mask != 0 {
                            let lane = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            stack.push(node.children[lane]);
                        }
                    }
                }
            }
            (local_count, local_marked)
        });

        let mut total = 0usize;
        for (c, marked) in chunks {
            total += c;
            if let Some(ref mut m) = mark {
                for ti in marked {
                    m[ti] = true;
                }
            }
        }
        if max_limit > 0 { total.min(max_limit) } else { total }
    }

    /// Exact closest point on the mesh: returns `(point, smooth_normal, tri_idx, dist_sq)`.
    pub fn closest_point(&self, p: Vec3) -> Option<(Vec3, Vec3, usize, f64)> {
        self.closest_point_bary(p).map(|(pt, n, ti, _, d2)| (pt, n, ti, d2))
    }

    /// Exact closest point with barycentric weights `[w0, w1, w2]` on `tri_idx`.
    /// Uses 4-wide SIMD AABB distance traversal, zero-memset stack, and hot/cold triangle splitting.
    pub fn closest_point_bary(&self, p: Vec3) -> Option<(Vec3, Vec3, usize, [f64; 3], f64)> {
        if self.nodes4.is_empty() {
            return None;
        }
        let mut best_d2 = f64::INFINITY;
        let mut best_pt = p;
        let mut best_slot = 0usize;
        let mut best_bary = [1.0, 0.0, 0.0];

        let pf = [
            (p.x - self.origin_shift.x) as f32,
            (p.y - self.origin_shift.y) as f32,
            (p.z - self.origin_shift.z) as f32,
        ];
        let mut stack = FastStackDist::new(StackItem { child: 0, dist: 0.0 });
        while let Some(item) = stack.pop() {
            if (item.dist as f64) >= best_d2 {
                continue;
            }
            if (item.child & LEAF_BIT) != 0 {
                let (ts, te) = self.leaf_tri_range(item.child);
                for slot in ts..te {
                    let t = &self.tri_hot[slot];
                    let (q, u, v, w) = closest_pt_on_tri(p, t.v0, t.v1, t.v2);
                    let d2 = (q - p).len_sq();
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_pt = q;
                        best_slot = slot;
                        best_bary = [u, v, w];
                    }
                }
            } else {
                let node = &self.nodes4[item.child as usize];
                let d4 = aabb4_dist_sq(node, pf);
                let mut hits = [StackItem { child: 0, dist: 0.0 }; 4];
                let mut n = 0usize;
                let mut vm = node.valid_mask;
                while vm != 0 {
                    let i = vm.trailing_zeros() as usize;
                    vm &= vm - 1;
                    if (d4[i] as f64) < best_d2 {
                        hits[n] = StackItem { child: node.children[i], dist: d4[i] };
                        n += 1;
                    }
                }
                push_sorted_desc_dist(&mut stack, hits, n);
            }
        }

        if best_d2.is_finite() {
            let aux = &self.tri_aux[best_slot];
            let n = aux.n0 * best_bary[0] + aux.n1 * best_bary[1] + aux.n2 * best_bary[2];
            let best_n = if n.len_sq() > 1e-18 { n.norm() } else { Vec3::new(0.0, 0.0, 1.0) };
            Some((best_pt, best_n, aux.tri_idx, best_bary, best_d2))
        } else {
            None
        }
    }

    /// Closest ray-triangle intersection in `[t_min, t_max]`. Returns `(t, smooth_normal, tri_idx)`.
    pub fn ray_hit(&self, orig: Vec3, dir: Vec3, t_min: f64, t_max: f64) -> Option<(f64, Vec3, usize)> {
        self.ray_hit_bary(orig, dir, t_min, t_max).map(|(t, n, ti, _)| (t, n, ti))
    }

    /// Closest ray-triangle intersection with barycentric weights `[w0, w1, w2]` on `tri_idx`.
    /// Uses 4-wide SIMD BVH4 traversal + division-free 4-wide SIMD Möller–Trumbore leaf packets.
    pub fn ray_hit_bary(&self, orig: Vec3, dir: Vec3, t_min: f64, t_max: f64) -> Option<(f64, Vec3, usize, [f64; 3])> {
        if self.nodes4.is_empty() {
            return None;
        }
        let orig_f = [
            (orig.x - self.origin_shift.x) as f32,
            (orig.y - self.origin_shift.y) as f32,
            (orig.z - self.origin_shift.z) as f32,
        ];
        let dir_f = [dir.x as f32, dir.y as f32, dir.z as f32];
        let inv_f = [
            if dir.x.abs() > 1e-12 { (1.0 / dir.x) as f32 } else { 1e12f32 },
            if dir.y.abs() > 1e-12 { (1.0 / dir.y) as f32 } else { 1e12f32 },
            if dir.z.abs() > 1e-12 { (1.0 / dir.z) as f32 } else { 1e12f32 },
        ];
        let tmin_f = t_min as f32;
        let mut best_t = t_max as f32;
        if !self.root_ray_ok(orig_f, inv_f, tmin_f, best_t) {
            return None;
        }

        let mut hit_found = false;
        let mut best_slot = 0usize;
        let mut best_u = 0.0f32;
        let mut best_v = 0.0f32;

        let mut stack = FastStackDist::new(StackItem { child: 0, dist: tmin_f });
        while let Some(item) = stack.pop() {
            if item.dist > best_t {
                continue;
            }
            if (item.child & LEAF_BIT) != 0 {
                let (pkt_s, pkt_c) = decode_leaf(item.child, &self.leaf_overflow);
                for pkt in &self.packets[pkt_s..pkt_s + pkt_c] {
                    tri4_closest_hit(
                        pkt,
                        orig_f,
                        dir_f,
                        tmin_f,
                        &mut best_t,
                        &mut best_slot,
                        &mut best_u,
                        &mut best_v,
                        &mut hit_found,
                    );
                }
            } else {
                let node = &self.nodes4[item.child as usize];
                let (mut mask, t4) = aabb4_ray_hit(node, orig_f, inv_f, tmin_f, best_t);
                if mask == 0 {
                    continue;
                }
                let mut hits = [StackItem { child: 0, dist: 0.0 }; 4];
                let mut n = 0usize;
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    hits[n] = StackItem { child: node.children[lane], dist: t4[lane] };
                    n += 1;
                }
                push_sorted_desc_dist(&mut stack, hits, n);
            }
        }

        if hit_found {
            let u = (best_u as f64).clamp(0.0, 1.0);
            let v = (best_v as f64).clamp(0.0, 1.0 - u);
            let w = (1.0 - u - v).max(0.0);
            let aux = &self.tri_aux[best_slot];
            let n = aux.n0 * w + aux.n1 * u + aux.n2 * v;
            let nh = if n.len_sq() > 1e-18 { n.norm() } else { Vec3::new(0.0, 0.0, 1.0) };
            Some((best_t as f64, nh, aux.tri_idx, [w, u, v]))
        } else {
            None
        }
    }

    /// Fast boolean occlusion ray test in `[t_min, t_max]` (exits on first hit).
    /// Runs 100% in `f32` 4-wide SIMD with ZERO floating-point divisions and ZERO stack memset.
    pub fn any_hit(&self, orig: Vec3, dir: Vec3, t_min: f64, t_max: f64) -> bool {
        if self.nodes4.is_empty() {
            return false;
        }
        let orig_f = [
            (orig.x - self.origin_shift.x) as f32,
            (orig.y - self.origin_shift.y) as f32,
            (orig.z - self.origin_shift.z) as f32,
        ];
        let dir_f = [dir.x as f32, dir.y as f32, dir.z as f32];
        let inv_f = [
            if dir.x.abs() > 1e-12 { (1.0 / dir.x) as f32 } else { 1e12f32 },
            if dir.y.abs() > 1e-12 { (1.0 / dir.y) as f32 } else { 1e12f32 },
            if dir.z.abs() > 1e-12 { (1.0 / dir.z) as f32 } else { 1e12f32 },
        ];
        let tmin_f = t_min as f32;
        let tmax_f = t_max as f32;
        if !self.root_ray_ok(orig_f, inv_f, tmin_f, tmax_f) {
            return false;
        }

        let mut stack = FastStackU32::new(0);
        while let Some(child) = stack.pop() {
            if (child & LEAF_BIT) != 0 {
                let (pkt_s, pkt_c) = decode_leaf(child, &self.leaf_overflow);
                for pkt in &self.packets[pkt_s..pkt_s + pkt_c] {
                    if tri4_any_hit(pkt, orig_f, dir_f, tmin_f, tmax_f) {
                        return true;
                    }
                }
            } else {
                let node = &self.nodes4[child as usize];
                let (mut mask, t4) = aabb4_ray_hit(node, orig_f, inv_f, tmin_f, tmax_f);
                if mask == 0 {
                    continue;
                }
                let mut hc = [0u32; 4];
                let mut hd = [0.0f32; 4];
                let mut n = 0usize;
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    hc[n] = node.children[lane];
                    hd[n] = t4[lane];
                    n += 1;
                }
                push_sorted_desc_u32(&mut stack, hc, hd, n);
            }
        }
        false
    }
}

#[inline(always)]
fn shares_vertex(t1: [usize; 3], t2: [usize; 3]) -> bool {
    t1[0] == t2[0]
        || t1[0] == t2[1]
        || t1[0] == t2[2]
        || t1[1] == t2[0]
        || t1[1] == t2[1]
        || t1[1] == t2[2]
        || t1[2] == t2[0]
        || t1[2] == t2[1]
        || t1[2] == t2[2]
}

#[inline(always)]
fn aabb_f32_overlaps(amin: [f32; 3], amax: [f32; 3], bmin: [f32; 3], bmax: [f32; 3]) -> bool {
    amin[0] <= bmax[0]
        && amax[0] >= bmin[0]
        && amin[1] <= bmax[1]
        && amax[1] >= bmin[1]
        && amin[2] <= bmax[2]
        && amax[2] >= bmin[2]
}

fn pack_leaf_packets(
    tri_hot: &[TriHot],
    shift: Vec3,
    start: usize,
    count: usize,
    packets: &mut Vec<TriPacket4>,
) -> (usize, usize) {
    let pkt_start = packets.len();
    let mut off = 0usize;
    while off < count {
        let len = (count - off).min(4);
        let mut pkt = TriPacket4 {
            v0x: [0.0; 4],
            v0y: [0.0; 4],
            v0z: [0.0; 4],
            e1x: [0.0; 4],
            e1y: [0.0; 4],
            e1z: [0.0; 4],
            e2x: [0.0; 4],
            e2y: [0.0; 4],
            e2z: [0.0; 4],
            tri_start: (start + off) as u32,
            lane_count: len as u8,
        };
        for lane in 0..len {
            let t = &tri_hot[start + off + lane];
            let v0 = t.v0 - shift;
            let e1 = t.v1 - t.v0;
            let e2 = t.v2 - t.v0;
            pkt.v0x[lane] = v0.x as f32;
            pkt.v0y[lane] = v0.y as f32;
            pkt.v0z[lane] = v0.z as f32;
            pkt.e1x[lane] = e1.x as f32;
            pkt.e1y[lane] = e1.y as f32;
            pkt.e1z[lane] = e1.z as f32;
            pkt.e2x[lane] = e2.x as f32;
            pkt.e2y[lane] = e2.y as f32;
            pkt.e2z[lane] = e2.z as f32;
        }
        packets.push(pkt);
        off += len;
    }
    (pkt_start, packets.len() - pkt_start)
}

/// Top-down collapse of a binary SAH BVH into a 4-wide `Bvh4Node` tree (Embree largest-area split).
fn collapse_to_bvh4(
    bin_nodes: &[BinNode],
    bin_idx: usize,
    tri_hot: &[TriHot],
    shift: Vec3,
    nodes4: &mut Vec<Bvh4Node>,
    packets: &mut Vec<TriPacket4>,
    leaf_overflow: &mut Vec<(u32, u32)>,
) -> usize {
    let my_idx = nodes4.len();
    nodes4.push(Bvh4Node::empty());

    let root_bn = &bin_nodes[bin_idx];
    let mut slots = [0usize; 4];
    slots[0] = root_bn.left();
    slots[1] = root_bn.right();
    let mut n_slots = 2usize;

    while n_slots < 4 {
        let mut best_slot = None;
        let mut best_area = -1.0f32;
        for s in 0..n_slots {
            let bn = &bin_nodes[slots[s]];
            if !bn.is_leaf() {
                let area = bn.half_area();
                if area > best_area {
                    best_area = area;
                    best_slot = Some(s);
                }
            }
        }
        let Some(s) = best_slot else { break };
        let bn = &bin_nodes[slots[s]];
        slots[s] = bn.left();
        slots[n_slots] = bn.right();
        n_slots += 1;
    }

    let mut node4 = Bvh4Node::empty();
    node4.valid_mask = (1u32 << n_slots) - 1;
    for i in 0..n_slots {
        let c_idx = slots[i];
        let bn = &bin_nodes[c_idx];
        node4.min_x[i] = bn.min[0];
        node4.max_x[i] = bn.max[0];
        node4.min_y[i] = bn.min[1];
        node4.max_y[i] = bn.max[1];
        node4.min_z[i] = bn.min[2];
        node4.max_z[i] = bn.max[2];
        if bn.is_leaf() {
            let (pkt_s, pkt_c) = pack_leaf_packets(tri_hot, shift, bn.start(), bn.count(), packets);
            node4.children[i] = encode_leaf(pkt_s, pkt_c, leaf_overflow);
        } else {
            let child4 = collapse_to_bvh4(bin_nodes, c_idx, tri_hot, shift, nodes4, packets, leaf_overflow);
            node4.children[i] = child4 as u32;
        }
    }
    nodes4[my_idx] = node4;
    my_idx
}

#[inline]
fn aabb_half_area(bb: &Aabb) -> f64 {
    if !bb.is_valid() {
        return 0.0;
    }
    let s = bb.size();
    s.x * s.y + s.y * s.z + s.z * s.x
}

fn build_node_par(
    tris: &mut [BuildTri],
    nodes: &mut Vec<BinNode>,
    shift: Vec3,
    start: usize,
    end: usize,
    depth: usize,
) -> usize {
    let mut bb = Aabb::empty();
    let mut cbb = Aabb::empty();
    for t in &tris[start..end] {
        bb.expand(t.aabb.min);
        bb.expand(t.aabb.max);
        cbb.expand(t.centroid);
    }
    let idx = nodes.len();
    let count = end - start;
    if count <= 4 {
        nodes.push(BinNode::leaf(&bb, shift, start, count));
        return idx;
    }

    let mid = partition_sah(tris, start, end, &cbb);

    #[cfg(not(target_arch = "wasm32"))]
    if depth < 3 && count >= 2048 && mid > start && mid < end {
        let (left_slice, right_slice) = tris[start..end].split_at_mut(mid - start);
        let (mut l_nodes, mut r_nodes) = std::thread::scope(|s| {
            let hl = s.spawn(|| {
                let mut ln = Vec::with_capacity(left_slice.len() * 2);
                build_node_local(left_slice, &mut ln, shift, 0, left_slice.len(), start, depth + 1);
                ln
            });
            let hr = s.spawn(|| {
                let mut rn = Vec::with_capacity(right_slice.len() * 2);
                build_node_local(right_slice, &mut rn, shift, 0, right_slice.len(), mid, depth + 1);
                rn
            });
            (hl.join().unwrap(), hr.join().unwrap())
        });
        let left_base = idx + 1;
        let right_base = left_base + l_nodes.len();
        for n in &mut l_nodes {
            if !n.is_leaf() {
                n.a += left_base as u32;
                n.b += left_base as u32;
            }
        }
        for n in &mut r_nodes {
            if !n.is_leaf() {
                n.a += right_base as u32;
                n.b += right_base as u32;
            }
        }
        nodes.push(BinNode::internal(&bb, shift, left_base, right_base));
        nodes.extend_from_slice(&l_nodes);
        nodes.extend_from_slice(&r_nodes);
        return idx;
    }

    nodes.push(BinNode::internal(&bb, shift, 0, 0));
    let left = build_node_par(tris, nodes, shift, start, mid, depth + 1);
    let right = build_node_par(tris, nodes, shift, mid, end, depth + 1);
    nodes[idx].a = left as u32;
    nodes[idx].b = right as u32;
    idx
}

#[cfg(not(target_arch = "wasm32"))]
fn build_node_local(
    tris: &mut [BuildTri],
    nodes: &mut Vec<BinNode>,
    shift: Vec3,
    start: usize,
    end: usize,
    global_offset: usize,
    depth: usize,
) -> usize {
    let mut bb = Aabb::empty();
    let mut cbb = Aabb::empty();
    for t in &tris[start..end] {
        bb.expand(t.aabb.min);
        bb.expand(t.aabb.max);
        cbb.expand(t.centroid);
    }
    let idx = nodes.len();
    let count = end - start;
    if count <= 4 {
        nodes.push(BinNode::leaf(&bb, shift, global_offset + start, count));
        return idx;
    }
    let mid = partition_sah(tris, start, end, &cbb);
    if depth < 3 && count >= 2048 && mid > start && mid < end {
        let (left_slice, right_slice) = tris[start..end].split_at_mut(mid - start);
        let (mut l_nodes, mut r_nodes) = std::thread::scope(|s| {
            let hl = s.spawn(|| {
                let mut ln = Vec::with_capacity(left_slice.len() * 2);
                build_node_local(left_slice, &mut ln, shift, 0, left_slice.len(), global_offset + start, depth + 1);
                ln
            });
            let hr = s.spawn(|| {
                let mut rn = Vec::with_capacity(right_slice.len() * 2);
                build_node_local(right_slice, &mut rn, shift, 0, right_slice.len(), global_offset + mid, depth + 1);
                rn
            });
            (hl.join().unwrap(), hr.join().unwrap())
        });
        let left_base = idx + 1;
        let right_base = left_base + l_nodes.len();
        for n in &mut l_nodes {
            if !n.is_leaf() {
                n.a += left_base as u32;
                n.b += left_base as u32;
            }
        }
        for n in &mut r_nodes {
            if !n.is_leaf() {
                n.a += right_base as u32;
                n.b += right_base as u32;
            }
        }
        nodes.push(BinNode::internal(&bb, shift, left_base, right_base));
        nodes.extend_from_slice(&l_nodes);
        nodes.extend_from_slice(&r_nodes);
        return idx;
    }
    nodes.push(BinNode::internal(&bb, shift, 0, 0));
    let left = build_node_local(tris, nodes, shift, start, mid, global_offset, depth + 1);
    let right = build_node_local(tris, nodes, shift, mid, end, global_offset, depth + 1);
    nodes[idx].a = left as u32;
    nodes[idx].b = right as u32;
    idx
}

fn partition_sah(tris: &mut [BuildTri], start: usize, end: usize, cbb: &Aabb) -> usize {
    let count = end - start;
    const BINS: usize = 8;
    let csize = cbb.size();
    let mut best_cost = f64::INFINITY;
    let mut best_axis = 0usize;
    let mut best_split_pos = 0.0_f64;

    for axis in 0..3 {
        let span = csize.get(axis);
        if span < 1e-9 {
            continue;
        }
        let lo = cbb.min.get(axis);
        let scale = BINS as f64 / span;
        let mut bin_bb = [Aabb::empty(); BINS];
        let mut bin_cnt = [0usize; BINS];

        for t in &tris[start..end] {
            let b = (((t.centroid.get(axis) - lo) * scale) as usize).min(BINS - 1);
            bin_cnt[b] += 1;
            bin_bb[b].expand(t.aabb.min);
            bin_bb[b].expand(t.aabb.max);
        }

        let mut left_area = [0.0_f64; BINS - 1];
        let mut left_cnt = [0usize; BINS - 1];
        let mut cur_bb = Aabb::empty();
        let mut cur_c = 0usize;
        for i in 0..(BINS - 1) {
            if bin_cnt[i] > 0 {
                cur_bb.expand(bin_bb[i].min);
                cur_bb.expand(bin_bb[i].max);
                cur_c += bin_cnt[i];
            }
            left_area[i] = aabb_half_area(&cur_bb);
            left_cnt[i] = cur_c;
        }

        let mut cur_r_bb = Aabb::empty();
        let mut cur_rc = 0usize;
        for i in (1..BINS).rev() {
            if bin_cnt[i] > 0 {
                cur_r_bb.expand(bin_bb[i].min);
                cur_r_bb.expand(bin_bb[i].max);
                cur_rc += bin_cnt[i];
            }
            let lc = left_cnt[i - 1];
            if lc > 0 && cur_rc > 0 {
                let cost = lc as f64 * left_area[i - 1] + cur_rc as f64 * aabb_half_area(&cur_r_bb);
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_split_pos = lo + (i as f64) * (span / BINS as f64);
                }
            }
        }
    }

    let mut mid = start;
    if best_cost.is_finite() {
        let mut i = start;
        let mut j = end;
        while i < j {
            if tris[i].centroid.get(best_axis) < best_split_pos {
                i += 1;
            } else {
                j -= 1;
                tris.swap(i, j);
            }
        }
        mid = i;
    }
    if mid == start || mid == end {
        let axis = if csize.x >= csize.y && csize.x >= csize.z {
            0
        } else if csize.y >= csize.z {
            1
        } else {
            2
        };
        mid = start + count / 2;
        tris[start..end].select_nth_unstable_by(count / 2, |a, b| {
            a.centroid
                .get(axis)
                .partial_cmp(&b.centroid.get(axis))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }
    mid
}

#[inline]
fn ray_tri(orig: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3, t_min: f64, t_max: f64) -> Option<(f64, f64, f64)> {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-12 {
        return None;
    }
    let f = 1.0 / a;
    let s = orig - v0;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * e2.dot(q);
    if t >= t_min && t <= t_max {
        Some((t, u, v))
    } else {
        None
    }
}

/// Exact closest point on triangle `(a, b, c)` returning `(point, bary_a, bary_b, bary_c)`.
pub fn closest_pt_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, f64, f64, f64) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, 1.0, 0.0, 0.0);
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, 0.0, 1.0, 0.0);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (a + ab * v, 1.0 - v, v, 0.0);
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, 0.0, 0.0, 1.0);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (a + ac * w, 1.0 - w, 0.0, w);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (b + (c - b) * w, 0.0, 1.0 - w, w);
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    (a + ab * v + ac * w, u, v, w)
}

/// Strict non-adjacent triangle-triangle intersection test (segment-vs-triangle piercing).
/// Uses a small interior margin `1e-7` so flush touching boundaries never false-positive.
fn tri_tri_intersect_strict(
    a0: Vec3,
    a1: Vec3,
    a2: Vec3,
    b0: Vec3,
    b1: Vec3,
    b2: Vec3,
) -> bool {
    let na = (a1 - a0).cross(a2 - a0);
    let na_len = na.len();
    if na_len < 1e-14 {
        return false;
    }
    let eps_a = 1e-8 * na_len;
    let db0 = (b0 - a0).dot(na);
    let db1 = (b1 - a0).dot(na);
    let db2 = (b2 - a0).dot(na);
    if (db0 > eps_a && db1 > eps_a && db2 > eps_a) || (db0 < -eps_a && db1 < -eps_a && db2 < -eps_a) {
        return false;
    }

    let nb = (b1 - b0).cross(b2 - b0);
    let nb_len = nb.len();
    if nb_len < 1e-14 {
        return false;
    }
    let eps_b = 1e-8 * nb_len;
    let da0 = (a0 - b0).dot(nb);
    let da1 = (a1 - b0).dot(nb);
    let da2 = (a2 - b0).dot(nb);
    if (da0 > eps_b && da1 > eps_b && da2 > eps_b) || (da0 < -eps_b && da1 < -eps_b && da2 < -eps_b) {
        return false;
    }

    let seg_pierces = |p0: Vec3, p1: Vec3, t0: Vec3, t1: Vec3, t2: Vec3| -> bool {
        let dir = p1 - p0;
        if let Some((t, u, v)) = ray_tri(p0, dir, t0, t1, t2, 1e-6, 1.0 - 1e-6) {
            let _ = t;
            u > 1e-6 && v > 1e-6 && (u + v) < 1.0 - 1e-6
        } else {
            false
        }
    };

    if seg_pierces(a0, a1, b0, b1, b2)
        || seg_pierces(a1, a2, b0, b1, b2)
        || seg_pierces(a2, a0, b0, b1, b2)
        || seg_pierces(b0, b1, a0, a1, a2)
        || seg_pierces(b1, b2, a0, a1, a2)
        || seg_pierces(b2, b0, a0, a1, a2)
    {
        return true;
    }

    false
}
