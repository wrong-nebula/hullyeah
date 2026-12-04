//! Pure-Rust zero-dependency `int8`-quantized micro-MLP policy for non-myopic convex
//! hull split-plane pre-ranking (MCTS / 2-ply lookahead distilled from Forma CAD/scan meshes).
//!
//! Zero external crates, ~1.3 KB weights, ~15 us inference, bit-exact across native & WASM.

use crate::math::{Aabb, Vec3};

pub const NUM_FEATURES: usize = 16;

/// Candidate cut fractions covering both thin cavity walls (`0.12`/`0.88`) and interior bisections.
pub const SPLIT_FRACS: [f64; 7] = [0.12, 0.22, 0.35, 0.50, 0.65, 0.78, 0.88];

/// Extract 16 cheap O(T) geometric & topological features for candidate plane `p.dot(axis) = cut`
/// on `tris` in a single linear pass (no triangle clipping or Quickhull required).
#[allow(clippy::too_many_arguments)]
pub fn extract_plane_features(
    tris: &[[Vec3; 3]],
    axis: Vec3,
    is_pca: bool,
    frac: f64,
    lo: f64,
    span: f64,
    max_span: f64,
    part_hull_vol: f64,
    part_vol_share: f64,
    cur_concavity: f64,
    remaining_budget_frac: f64,
) -> [f64; NUM_FEATURES] {
    let cut = lo + span * frac;
    let slab_half = (span * 0.06).max(1e-5);
    let wall_half = (span * 0.04).max(1e-5);

    // Orthonormal 2D basis on the cut plane for cross-section void/fill estimation
    let up = if axis.z.abs() < 0.9 {
        Vec3::new(0.0, 0.0, 1.0)
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let u_ax = up.cross(axis).norm();
    let v_ax = axis.cross(u_ax).norm();

    let mut total_area = 0.0_f64;
    let mut left_area = 0.0_f64;
    let mut cross_area = 0.0_f64;
    let mut slab_area = 0.0_f64;
    let mut wall_align_area = 0.0_f64;
    let mut left_cnt = 0usize;
    let mut right_cnt = 0usize;

    let mut part_bb = Aabb::empty();
    let mut left_bb = Aabb::empty();
    let mut right_bb = Aabb::empty();

    // 2D cross-section bounds (overall part projection vs straddling intersection points)
    let mut part_u_min = f64::INFINITY;
    let mut part_u_max = f64::NEG_INFINITY;
    let mut part_v_min = f64::INFINITY;
    let mut part_v_max = f64::NEG_INFINITY;
    let mut cross_u_min = f64::INFINITY;
    let mut cross_u_max = f64::NEG_INFINITY;
    let mut cross_v_min = f64::INFINITY;
    let mut cross_v_max = f64::NEG_INFINITY;

    for &t in tris {
        let e1 = t[1] - t[0];
        let e2 = t[2] - t[0];
        let cr = e1.cross(e2);
        let area = 0.5 * cr.len();
        if area < 1e-12 {
            continue;
        }
        let n = cr / (2.0 * area);
        total_area += area;

        let d0 = t[0].dot(axis) - cut;
        let d1 = t[1].dot(axis) - cut;
        let d2 = t[2].dot(axis) - cut;
        let dc = (d0 + d1 + d2) / 3.0;

        for &p in &t {
            part_bb.expand(p);
            let pu = p.dot(u_ax);
            let pv = p.dot(v_ax);
            part_u_min = part_u_min.min(pu);
            part_u_max = part_u_max.max(pu);
            part_v_min = part_v_min.min(pv);
            part_v_max = part_v_max.max(pv);
        }

        if dc <= 0.0 {
            left_area += area;
            left_cnt += 1;
        } else {
            right_cnt += 1;
        }
        if dc.abs() <= slab_half {
            slab_area += area;
        }
        if dc.abs() <= wall_half && n.dot(axis).abs() > 0.82 {
            wall_align_area += area;
        }

        let has_neg = d0 < 0.0 || d1 < 0.0 || d2 < 0.0;
        let has_pos = d0 > 0.0 || d1 > 0.0 || d2 > 0.0;
        if has_neg && has_pos {
            cross_area += area;
        }

        // Track clipped AABBs on left and right + cross-section intersection bounds
        let ds = [d0, d1, d2];
        for k in 0..3 {
            let a = t[k];
            let b = t[(k + 1) % 3];
            let da = ds[k];
            let db = ds[(k + 1) % 3];
            if da <= 0.0 {
                left_bb.expand(a);
            }
            if da >= 0.0 {
                right_bb.expand(a);
            }
            if (da < 0.0 && db > 0.0) || (da > 0.0 && db < 0.0) {
                let alpha = da / (da - db);
                let mid = a + (b - a) * alpha;
                left_bb.expand(mid);
                right_bb.expand(mid);
                let mu = mid.dot(u_ax);
                let mv = mid.dot(v_ax);
                cross_u_min = cross_u_min.min(mu);
                cross_u_max = cross_u_max.max(mu);
                cross_v_min = cross_v_min.min(mv);
                cross_v_max = cross_v_max.max(mv);
            }
        }
    }

    let tot_a = total_area.max(1e-9);
    let tot_c = (left_cnt + right_cnt).max(1) as f64;
    let part_aabb_v = part_bb.volume().max(1e-9);
    let left_aabb_v = left_bb.volume();
    let right_aabb_v = right_bb.volume();
    let hull_v = part_hull_vol.max(1e-9);

    let aabb_gain = ((part_aabb_v - (left_aabb_v + right_aabb_v)) / part_aabb_v).clamp(-0.5, 1.0);
    let part_cs_area = ((part_u_max - part_u_min).max(1e-5)) * ((part_v_max - part_v_min).max(1e-5));
    let cross_cs_area = if cross_u_min <= cross_u_max && cross_v_min <= cross_v_max {
        ((cross_u_max - cross_u_min).max(0.0)) * ((cross_v_max - cross_v_min).max(0.0))
    } else {
        0.0
    };
    let cross_fill = (cross_cs_area / part_cs_area).clamp(0.0, 1.0);

    // Compact thin-slab indicator: high when one side is a narrow dense wall slab
    let min_vol_ratio = (left_aabb_v.min(right_aabb_v) / hull_v).clamp(0.0, 2.0);
    let wall_align_frac = (wall_align_area / tot_a).clamp(0.0, 1.0);
    let slab_density = (slab_area / tot_a).clamp(0.0, 1.0);

    [
        frac.clamp(0.0, 1.0),
        ((frac - 0.5).abs() * 2.0).clamp(0.0, 1.0),
        (span / max_span.max(1e-6)).clamp(0.0, 1.0),
        if is_pca { 1.0 } else { 0.0 },
        (left_area / tot_a).clamp(0.0, 1.0),
        (cross_area / tot_a).clamp(0.0, 1.0),
        (left_cnt.min(right_cnt) as f64 / tot_c).clamp(0.0, 0.5) * 2.0,
        slab_density,
        wall_align_frac,
        (left_aabb_v / hull_v).clamp(0.0, 2.0) * 0.5,
        (right_aabb_v / hull_v).clamp(0.0, 2.0) * 0.5,
        aabb_gain,
        cross_fill,
        (min_vol_ratio * 0.5).clamp(0.0, 1.0),
        cur_concavity.clamp(0.0, 1.0),
        (part_vol_share * 0.5 + remaining_budget_frac * 0.5).clamp(0.0, 1.0),
    ]
}

/// Score a candidate split plane using the compiled-in `int8` MLP (`16 -> 32 -> 16 -> 1`).
/// Trained on 1922 disjoint 2-ply Forma oracle groups (69020 labeled planes).
/// Val Top-4 recall: 70.6% (mean regret 0.0227) · Weight footprint: 1248 bytes.
const W1: [i8; 512] = [
    93, 101, -3, 97, -1, 46, -29, 77, 98, -48, 97, 25, 98, 29, 54, 7,
    106, 56, -17, 36, -11, 11, -39, 75, -66, -14, -27, -65, 21, -97, 89, -55,
    86, 13, -13, 69, 31, 74, 37, -22, 36, -16, 59, 127, 49, -20, 98, 30,
    80, -42, -53, -47, -45, 122, 59, 81, 0, 27, 94, -62, 49, -38, 28, 13,
    19, -29, 68, -67, -65, -74, 72, 16, 81, -89, -107, -68, -90, 24, 34, 66,
    -55, -65, 36, -31, 51, -45, 51, -91, -65, 24, 18, -42, 48, 61, -84, -73,
    91, -36, -30, -98, -52, 29, -5, -61, 15, -65, -74, -40, -82, -54, 102, 23,
    29, -88, -62, -32, 15, -83, -41, -57, 0, -35, -7, -64, -65, -55, -32, -75,
    96, -20, 101, 38, -61, 68, 0, -24, -65, -81, 47, 18, 36, -55, 107, -53,
    -34, 11, 31, 63, 69, -88, 3, -56, -23, -87, 70, -96, 38, 15, 10, -68,
    101, 23, 32, -86, 54, -8, -20, 95, 27, -40, -31, 21, 61, -4, -39, -16,
    -56, 37, 91, -77, 39, 54, 41, -21, 63, 64, 54, 20, -23, 31, 15, -12,
    72, 78, 5, -13, 16, -10, 48, 32, -73, -26, 96, 79, -12, -37, -19, -73,
    -30, 60, 78, 45, -87, -40, -14, 106, 38, -27, 53, -44, -38, 66, -52, -3,
    -79, 62, 87, 45, -51, -95, -58, 79, 34, 94, 53, 47, -1, -62, -73, -80,
    31, -54, -27, -55, -25, -74, -69, 24, -33, 51, -36, -77, -24, -52, -37, -98,
    34, -83, 27, 26, 48, -91, 47, -64, 18, 70, -33, -25, -40, -99, 25, -114,
    68, 64, 106, -13, -64, 14, 83, -91, -11, -51, 11, -2, -49, -7, -42, 88,
    90, 5, -18, -21, -81, -74, 43, -58, -76, 2, -20, -45, 20, -7, -19, -49,
    -57, 95, -18, 36, -13, 28, 109, 63, -68, 58, 106, 43, 84, 112, 0, 40,
    -86, 3, 76, 52, -97, -58, -89, -95, -42, -39, 75, -27, -47, -91, 36, -66,
    -27, 38, -58, -23, -25, -33, -64, -97, -81, -66, 79, -67, -72, 6, 8, 37,
    85, 54, -76, 18, 72, -7, -30, 101, -23, -42, -66, 39, 43, 43, 49, -58,
    -74, -1, 106, 67, -38, -11, -44, -35, 29, 64, 99, -49, 63, -44, 73, 96,
    -14, 75, -92, -40, 41, -34, -21, -44, 64, 31, 30, -54, -74, 9, 24, -58,
    -8, 89, 35, 5, -11, -50, -81, -20, -35, 44, -21, -64, 121, 29, 49, -16,
    -39, 35, -63, -62, -5, -35, -71, 56, 76, 15, -17, -88, -35, 24, 45, -12,
    -21, 60, -57, 72, -20, 13, 2, 27, -16, 85, 14, 99, 103, -27, -51, 93,
    62, -83, -19, -104, -90, 6, 13, 8, -38, 75, 1, -70, -17, 10, 21, -79,
    22, -61, -92, -63, 78, 69, 72, 43, 60, -27, -65, 36, -61, -77, -43, 6,
    53, -41, -39, 24, -46, -67, 81, -15, 102, 95, 53, 72, 11, 24, 42, 6,
    20, 73, -39, -51, -38, -60, 2, 56, 58, 28, -83, -67, -34, -30, -7, -101,
];
const S1: f32 = 2.075483140e-05;
const B1: [f32; 32] = [
    0.123789, -0.137880, -0.102798, -0.138862, 0.192047, -0.246344, 0.202657, -0.008404,
    0.028191, 0.109404, 0.020566, 0.208075, 0.227846, -0.181033, 0.123152, 0.026677,
    0.000574, 0.092158, 0.092645, -0.070878, -0.009666, 0.200079, 0.216306, 0.046077,
    -0.275054, 0.051582, -0.170241, 0.248629, -0.184211, -0.052487, 0.008746, 0.005529,
];

const W2: [i8; 512] = [
    88, -6, 70, 25, 116, -2, 36, 40, 2, 66, -33, -31, 55, -3, -2, 82,
    89, 88, 71, -61, -80, -58, -65, -37, -47, -97, -49, -82, -33, 71, 105, -15,
    -24, 44, -41, -39, 51, -72, 10, 73, 14, 22, -48, -1, 5, 20, 32, 72,
    -63, 2, -41, -65, -7, -73, 58, 10, -45, 43, -78, -32, -16, -70, -53, -13,
    75, 92, 58, -13, -108, 77, -26, 2, 28, -75, 19, 85, -17, -7, -18, -46,
    -53, -28, -58, 41, -75, 47, -27, -12, 40, 102, -23, -11, -85, -103, -91, 19,
    -2, -99, 58, 21, -92, -25, 7, -17, -38, -48, 41, -65, 47, -21, -11, 64,
    9, -76, -13, 55, -79, -1, -100, 22, 45, -20, 35, -19, 64, -78, -10, 33,
    87, 60, -60, 101, -58, -24, -127, -13, 58, -1, -3, 30, -20, 86, -32, -26,
    -98, -16, -28, 84, 28, 85, 27, 56, 42, 92, -46, 91, 36, -49, -50, -58,
    16, -84, 42, -8, -34, 35, 34, 38, 59, -67, 50, 81, 39, -92, -75, -26,
    1, 41, 77, 63, -60, 1, 22, -79, -68, -79, 57, -93, -76, 74, 69, 53,
    -79, -61, 24, 70, 32, 1, 11, 78, -71, -53, 38, -74, -63, 54, 12, 27,
    -51, -19, 67, -66, -10, 24, -76, 63, -51, -31, -22, -71, -91, 31, 3, -89,
    -68, 95, 16, 49, -65, -49, -27, -15, -73, -8, -7, -26, -4, -28, 24, 24,
    -58, -97, 34, 4, -47, 66, -54, 41, 28, -78, 53, -91, -59, -28, -72, 68,
    -26, 33, -82, 48, -35, -63, 9, 40, 62, -60, -41, 6, 13, 31, 35, -19,
    39, 51, -22, 49, 31, 63, -47, -51, -24, -4, 50, -59, 41, -30, 50, -4,
    -88, -45, -77, 51, -70, -16, 6, -45, 14, -94, -77, -92, -42, -38, -3, -19,
    23, 59, 21, -49, -86, 19, -58, 26, 46, 24, 78, 62, 9, -75, 55, -50,
    -51, 57, 50, 28, -6, -80, -21, 79, 11, -4, -33, -41, 37, 7, 52, -21,
    23, 23, -2, 39, 46, 67, 46, -31, -85, 5, -1, -34, -26, -8, 42, 13,
    -52, -17, -44, -19, 53, 26, 57, 0, -8, 9, -103, -16, -29, -48, -84, 64,
    47, 14, 67, -56, -24, 14, -37, -39, -83, 11, -50, -19, 67, -44, -51, 34,
    -19, -29, 101, -70, -9, -26, 31, -39, -12, 63, -2, 0, -40, -35, -56, -27,
    -41, 31, 6, -54, -82, 39, -44, -27, 94, 22, 47, -79, -37, 12, 103, -5,
    -48, -19, -43, -57, 9, 94, 52, -14, 39, -2, 23, 56, 43, -44, 37, -3,
    -8, 68, 116, 98, 9, -21, 48, 81, -61, -29, -56, 22, 48, 7, 26, 51,
    0, -89, 88, -80, 23, 31, 21, -78, 63, -16, -53, 44, -22, -50, -62, -22,
    -10, -6, 70, -51, -65, 8, 18, 56, -39, 8, 47, 53, -62, -8, -38, -39,
    60, -32, 57, -87, 45, -28, 68, -36, 5, -50, -10, 102, 61, -56, -33, -1,
    -42, 81, 50, 34, -49, -32, 20, 40, 39, -59, 80, -6, -37, -14, 115, 14,
];
const S2: f32 = 6.681894077e-05;
const B2: [f32; 16] = [
    0.039469, -0.073567, -0.047105, -0.184859, -0.146327, 0.137916, 0.114929, 0.135962,
    -0.148354, 0.062196, -0.134546, 0.058506, 0.193654, 0.188272, 0.178648, 0.162326,
];

const W3: [i8; 16] = [
    37, 53, -59, 23, -52, 22, -86, -17, -52, -24, -63, -86, 59, 92, 127, 89,
];
const S3: f32 = 6.759988775e-05;
const B3: f32 = -0.079259;

#[inline]
pub fn score_plane(feat: &[f64; NUM_FEATURES]) -> f64 {
    let mut xq = [0i32; NUM_FEATURES];
    for i in 0..NUM_FEATURES {
        xq[i] = (feat[i] * 127.0).round().clamp(-127.0, 127.0) as i32;
    }

    let mut h1q = [0i32; 32];
    for o in 0..32 {
        let row = o * 16;
        let mut acc = 0i32;
        for i in 0..16 {
            acc += xq[i] * (W1[row + i] as i32);
        }
        let v = (acc as f32) * S1 + B1[o];
        if v > 0.0 {
            h1q[o] = (v * 32.0).round().clamp(0.0, 127.0) as i32;
        }
    }

    let mut h2q = [0i32; 16];
    for o in 0..16 {
        let row = o * 32;
        let mut acc = 0i32;
        for i in 0..32 {
            acc += h1q[i] * (W2[row + i] as i32);
        }
        let v = (acc as f32) * S2 + B2[o];
        if v > 0.0 {
            h2q[o] = (v * 32.0).round().clamp(0.0, 127.0) as i32;
        }
    }

    let mut out_acc = 0i32;
    for i in 0..16 {
        out_acc += h2q[i] * (W3[i] as i32);
    }
    ((out_acc as f32) * S3 + B3) as f64
}
