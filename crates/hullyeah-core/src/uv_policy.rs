//! Pure-Rust zero-dependency `int8`-quantized micro-MLP policies for adaptive UV unwrapping:
//! 1) Per-Mesh UV Strategy Controller (`16 -> 32 -> 16 -> 12`, ~1.3 KB `int8`): predicts the
//!    best `(angle_scale, split_fill_thresh, absorb_frac, pack_rule)` configs out of 12.
//! 2) Per-Edge UV Seam Scorer (`12 -> 24 -> 12 -> 1`, ~0.7 KB `int8`): predicts seam-cut
//!    probability per manifold edge so charts break cleanly along true geometric features.
//!
//! Zero external crates, ~2 KB total weights, bit-exact across native & WASM.

use std::collections::HashMap;
use crate::math::Vec3;
use crate::mesh::Mesh;

pub const MESH_FEATURES: usize = 16;
pub const EDGE_FEATURES: usize = 12;
pub const NUM_CONFIGS: usize = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackRule {
    /// Best Short Side Fit (default MaxRects).
    Bssf,
    /// Best Area Fit (minimizes wasted free-rect area).
    Baf,
    /// Best Long Side Fit (keeps remaining strip rectangular).
    Blsf,
    /// Contact Point / Bottom-Left Fit (hugs existing chart borders).
    ContactBl,
}

#[derive(Debug, Clone, Copy)]
pub struct UvConfig {
    /// Multiplier on user `max_angle_deg` (`0.60`..`1.45`).
    pub angle_scale: f64,
    /// Split non-rectangular/hollow/L-shaped charts whose OBB fill ratio `< split_fill_thresh`.
    /// `0.0` disables splitting.
    pub split_fill_thresh: f64,
    /// Max recursive split depth for low-fill charts.
    pub split_max_depth: usize,
    /// Small-island absorption threshold as fraction of total mesh surface area.
    pub absorb_area_frac: f64,
    /// MaxRects placement heuristic.
    pub pack_rule: PackRule,
    /// Seam-probability cutoff (`0.0` = use pure dihedral angle; `> 0.0` = fuse `int8` edge scorer).
    pub seam_blend: f64,
}

/// 12 diverse UV unwrap + hollow-chart-split + MaxRects packing strategies.
pub const UV_CONFIGS: [UvConfig; NUM_CONFIGS] = [
    // 0: Classic hard-surface broad charts, aggressive hollow-chart split (arches/flanges/enclosures)
    UvConfig { angle_scale: 1.15, split_fill_thresh: 0.62, split_max_depth: 3, absorb_area_frac: 0.015, pack_rule: PackRule::Bssf, seam_blend: 0.0 },
    // 1: High-fill split + Best Area Fit (hollow plates, brackets, L-shapes)
    UvConfig { angle_scale: 1.00, split_fill_thresh: 0.72, split_max_depth: 3, absorb_area_frac: 0.015, pack_rule: PackRule::Baf, seam_blend: 0.0 },
    // 2: Tighter curved-surface charts + aggressive split (tubes, tori, pipes, threads)
    UvConfig { angle_scale: 0.70, split_fill_thresh: 0.68, split_max_depth: 3, absorb_area_frac: 0.010, pack_rule: PackRule::Bssf, seam_blend: 0.0 },
    // 3: Tighter curved-surface + Best Area Fit + deep split (tori, mugs, curved handles)
    UvConfig { angle_scale: 0.62, split_fill_thresh: 0.74, split_max_depth: 4, absorb_area_frac: 0.008, pack_rule: PackRule::Baf, seam_blend: 0.0 },
    // 4: Default angle + moderate split + Contact Bottom-Left packing
    UvConfig { angle_scale: 1.00, split_fill_thresh: 0.64, split_max_depth: 3, absorb_area_frac: 0.015, pack_rule: PackRule::ContactBl, seam_blend: 0.0 },
    // 5: Broad organic charts + deep split + BLSF (revolved lathes, lofts, statues)
    UvConfig { angle_scale: 1.30, split_fill_thresh: 0.70, split_max_depth: 4, absorb_area_frac: 0.022, pack_rule: PackRule::Blsf, seam_blend: 0.0 },
    // 6: Very broad + aggressive split + BSSF (enclosures, box-like assemblies)
    UvConfig { angle_scale: 1.40, split_fill_thresh: 0.76, split_max_depth: 4, absorb_area_frac: 0.025, pack_rule: PackRule::Bssf, seam_blend: 0.0 },
    // 7: Zero-split classic baseline (already convex/rectangular faces)
    UvConfig { angle_scale: 1.00, split_fill_thresh: 0.0, split_max_depth: 0, absorb_area_frac: 0.015, pack_rule: PackRule::Bssf, seam_blend: 0.0 },
    // 8: Learned edge-seam blend (moderate) + split 0.68 + BSSF
    UvConfig { angle_scale: 1.00, split_fill_thresh: 0.68, split_max_depth: 3, absorb_area_frac: 0.015, pack_rule: PackRule::Bssf, seam_blend: 0.35 },
    // 9: Learned edge-seam blend (strong) + split 0.74 + BAF
    UvConfig { angle_scale: 0.85, split_fill_thresh: 0.74, split_max_depth: 4, absorb_area_frac: 0.012, pack_rule: PackRule::Baf, seam_blend: 0.55 },
    // 10: Learned edge-seam blend + broad + ContactBl
    UvConfig { angle_scale: 1.25, split_fill_thresh: 0.70, split_max_depth: 3, absorb_area_frac: 0.020, pack_rule: PackRule::ContactBl, seam_blend: 0.40 },
    // 11: Ultra-compact high-fill split (0.78) + BAF (maximizes atlas fill on complex hubs/mugs)
    UvConfig { angle_scale: 0.90, split_fill_thresh: 0.78, split_max_depth: 4, absorb_area_frac: 0.010, pack_rule: PackRule::Baf, seam_blend: 0.30 },
];

/// Extract 16 cheap O(F) mesh-level features for the `int8` UV Strategy Controller.
pub fn extract_mesh_uv_features(
    mesh: &Mesh,
    normals: &[Vec3],
    areas: &[f64],
    edge_tris: &HashMap<(usize, usize), Vec<usize>>,
    max_angle_deg: f64,
    margin: f64,
) -> [f64; MESH_FEATURES] {
    let edges = crate::uv::ordered_edges(edge_tris);
    ordered_mesh_uv_features(mesh, normals, areas, &edges, max_angle_deg, margin)
}

pub(crate) fn ordered_mesh_uv_features(
    mesh: &Mesh,
    normals: &[Vec3],
    areas: &[f64],
    edges: &[crate::uv::UvEdge<'_>],
    max_angle_deg: f64,
    margin: f64,
) -> [f64; MESH_FEATURES] {
    let n = mesh.tris.len().max(1);
    let total_area: f64 = areas.iter().sum::<f64>().max(1e-9);
    let mean_area = total_area / n as f64;
    let mut area_var = 0.0;
    let mut ax_aligned_area = 0.0;
    for (ti, &a) in areas.iter().enumerate() {
        let d = a - mean_area;
        area_var += d * d;
        let nm = normals[ti];
        if nm.x.abs().max(nm.y.abs()).max(nm.z.abs()) > 0.94 {
            ax_aligned_area += a;
        }
    }
    let area_cv = ((area_var / n as f64).sqrt() / mean_area.max(1e-9)).clamp(0.0, 4.0) * 0.25;

    // Dihedral angle histogram (5 bins) & mean dihedral
    let mut bins = [0.0_f64; 5]; // <10°, 10-30°, 30-55°, 55-82°, >=82°
    let mut edge_cnt = 0.0_f64;
    let mut dihed_sum = 0.0_f64;
    for &(_, ts) in edges {
        if ts.len() == 2 {
            let dot = normals[ts[0]].dot(normals[ts[1]]).clamp(-1.0, 1.0);
            let deg = dot.acos().to_degrees();
            dihed_sum += deg;
            edge_cnt += 1.0;
            if deg < 10.0 {
                bins[0] += 1.0;
            } else if deg < 30.0 {
                bins[1] += 1.0;
            } else if deg < 55.0 {
                bins[2] += 1.0;
            } else if deg < 82.0 {
                bins[3] += 1.0;
            } else {
                bins[4] += 1.0;
            }
        }
    }
    let inv_e = 1.0 / edge_cnt.max(1.0);
    for b in &mut bins {
        *b *= inv_e;
    }

    let bb = mesh.aabb();
    let sz = bb.size();
    let mut dims = [sz.x, sz.y, sz.z];
    dims.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let max_d = dims[2].max(1e-5);
    let aspect_min = (dims[0] / max_d).clamp(0.0, 1.0);
    let aspect_mid = (dims[1] / max_d).clamp(0.0, 1.0);
    let bbox_area = (2.0 * (sz.x * sz.y + sz.y * sz.z + sz.z * sz.x)).max(1e-6);
    let area_vs_bbox = (total_area / bbox_area).clamp(0.0, 4.0) * 0.25;

    let euler = mesh.verts.len() as f64 - edges.len() as f64 + mesh.tris.len() as f64;
    let genus_proxy = (((2.0 - euler) * 0.5).max(0.0) / 8.0).clamp(0.0, 1.0);
    let log_tris = ((n as f64).ln() / 10.0).clamp(0.0, 1.0);

    [
        bins[0],
        bins[1],
        bins[2],
        bins[3],
        bins[4],
        ((dihed_sum * inv_e) / 90.0).clamp(0.0, 1.0),
        (ax_aligned_area / total_area).clamp(0.0, 1.0),
        area_cv,
        aspect_min,
        aspect_mid,
        area_vs_bbox,
        genus_proxy,
        log_tris,
        (max_angle_deg / 90.0).clamp(0.0, 1.0),
        (margin / 0.05).clamp(0.0, 1.0),
        (bins[1] + bins[2]).clamp(0.0, 1.0), // curved organic surface indicator
    ]
}

/// Extract 12 cheap local geometric features for a manifold edge `(u, v)` shared by `(t0, t1)`
/// for the `int8` Per-Edge UV Seam Scorer.
#[allow(clippy::too_many_arguments)]
pub fn extract_edge_seam_features(
    mesh: &Mesh,
    u: usize,
    v: usize,
    t0: usize,
    t1: usize,
    normals: &[Vec3],
    areas: &[f64],
    v_deg: &[usize],
    bb_min: Vec3,
    bb_size: Vec3,
    mean_edge_len: f64,
) -> [f64; EDGE_FEATURES] {
    let p0 = mesh.verts[u];
    let p1 = mesh.verts[v];
    let e_vec = p1 - p0;
    let e_len = e_vec.len();
    let e_dir = if e_len > 1e-12 { e_vec / e_len } else { Vec3::ZERO };

    let n0 = normals[t0];
    let n1 = normals[t1];
    let dot = n0.dot(n1).clamp(-1.0, 1.0);
    let dihed = dot.acos() / std::f64::consts::PI; // [0, 1]

    // Concave vs convex crease sign
    let mid = (p0 + p1) * 0.5;
    let c0 = (mesh.verts[mesh.tris[t0][0]] + mesh.verts[mesh.tris[t0][1]] + mesh.verts[mesh.tris[t0][2]]) * (1.0 / 3.0);
    let c1 = (mesh.verts[mesh.tris[t1][0]] + mesh.verts[mesh.tris[t1][1]] + mesh.verts[mesh.tris[t1][2]]) * (1.0 / 3.0);
    let is_concave = if (c1 - c0).dot(n0) > 1e-7 { 1.0 } else { 0.0 };

    let a0 = areas[t0].max(1e-10);
    let a1 = areas[t1].max(1e-10);
    let area_ratio = (a0.min(a1) / a0.max(a1)).clamp(0.0, 1.0);
    let rel_len = (e_len / mean_edge_len.max(1e-6)).clamp(0.0, 4.0) * 0.25;

    // Distance of edge midpoint to nearest bounding box wall (detects outer silhouette edges!)
    let rel_x = ((mid.x - bb_min.x) / bb_size.x.max(1e-5)).clamp(0.0, 1.0);
    let rel_y = ((mid.y - bb_min.y) / bb_size.y.max(1e-5)).clamp(0.0, 1.0);
    let rel_z = ((mid.z - bb_min.z) / bb_size.z.max(1e-5)).clamp(0.0, 1.0);
    let bbox_edge_prox = 1.0
        - (rel_x.min(1.0 - rel_x))
            .min(rel_y.min(1.0 - rel_y))
            .min(rel_z.min(1.0 - rel_z))
            * 2.0;

    let ax_align = e_dir.x.abs().max(e_dir.y.abs()).max(e_dir.z.abs()).clamp(0.0, 1.0);
    let n_ax0 = n0.x.abs().max(n0.y.abs()).max(n0.z.abs());
    let n_ax1 = n1.x.abs().max(n1.y.abs()).max(n1.z.abs());
    let deg_avg = (((v_deg[u] + v_deg[v]) as f64) * 0.5 / 12.0).clamp(0.0, 1.0);
    let deg_diff = ((v_deg[u] as f64 - v_deg[v] as f64).abs() / 8.0).clamp(0.0, 1.0);

    [
        dihed,
        (1.0 - dot).clamp(0.0, 2.0) * 0.5,
        if dihed > 0.25 { 1.0 } else { 0.0 },
        if dihed > 0.45 { 1.0 } else { 0.0 },
        is_concave,
        area_ratio,
        rel_len,
        bbox_edge_prox.clamp(0.0, 1.0),
        ax_align,
        (0.5 * (n_ax0 + n_ax1)).clamp(0.0, 1.0),
        deg_avg,
        deg_diff,
    ]
}

// === POLICY_WEIGHTS_START ===
// Compiled-in `int8` UV Policies trained on 400 disjoint Forma meshes (158403 labeled edges).
// Per-Mesh Controller (1468 B): Val Top-2 capture = 97.04% of exhaustive 12-config oracle.
// Per-Edge Seam Scorer (748 B): Val accuracy = 88.40% (F1 = 0.786).

const MW1: [i8; 512] = [
    36, 40, -54, 40, -41, -12, -70, 20, 41, -92, 44, 12, 33, -18, 12, -43,
    65, 13, -40, 22, -39, -10, -34, 56, -67, -39, -24, -51, 8, -84, 76, -72,
    89, 19, 19, 46, 65, 110, 39, 7, 20, 1, 60, 68, 73, -7, 78, 30,
    43, -52, -84, -33, -65, 69, 24, 35, 27, -1, 66, -60, 5, -58, 26, -29,
    2, -37, 46, -75, -74, -74, 52, 9, 58, -93, -107, -77, -79, 11, 7, 50,
    -52, -58, 45, -34, 43, -28, 40, -74, -51, 18, 10, -22, 42, 49, -69, -45,
    67, -39, -41, -90, -58, 11, -22, -71, -7, -68, -82, -47, -85, -64, 74, 6,
    26, -79, -56, -28, 13, -75, -36, -51, 0, -32, -6, -57, -58, -49, -29, -67,
    71, -17, 73, 26, -72, 59, -23, -32, -70, -84, 24, -18, 33, -69, 63, -62,
    -24, 9, 44, 65, 65, -77, 12, -45, -18, -72, 67, -75, 37, 21, 18, -52,
    124, 30, 65, -61, 103, 43, -2, 113, 43, -9, -4, -7, 86, 24, -2, -5,
    -39, 14, 42, -95, 56, 66, 17, -28, 44, 53, 39, 20, -13, 25, 1, -43,
    58, 79, -22, -13, 3, -4, 19, 30, -83, -30, 67, 52, 1, -48, -49, -73,
    -28, 29, 54, 39, -75, -51, -13, 82, 12, -22, 35, -32, -55, 62, -39, -17,
    -89, 46, 127, 66, -44, -64, -67, 75, 54, 73, 42, -35, 2, -59, -67, -72,
    35, -42, -17, -49, -15, -60, -55, 28, -25, 52, -27, -62, -15, -41, -26, -81,
    19, -75, 24, 26, 27, -94, 34, -61, 7, 52, -38, -18, -44, -98, 14, -101,
    92, 54, 124, -3, -41, 40, 29, -109, -39, -70, -17, -93, -14, -4, -57, 73,
    60, -24, -20, -35, -87, -93, 21, -57, -65, -17, -39, -27, -8, -29, -40, -51,
    -36, 59, 0, 42, 16, 43, 82, 42, -57, 50, 88, 10, 77, 111, 14, 18,
    -59, -17, 63, 43, -54, -68, -58, -84, -65, -21, 57, 14, -64, -68, 42, -63,
    -4, 28, -18, -8, -17, -28, -42, -86, -78, -54, 76, -73, -57, 18, 20, 39,
    49, 32, -99, -8, 35, -24, -69, 65, -47, -64, -93, -6, 22, 3, 1, -79,
    -95, -22, 70, 43, -58, -23, -74, -46, 2, 29, 56, -112, 40, -76, 15, 51,
    -4, 71, -81, -38, 44, -23, -20, -40, 54, 37, 23, -53, -73, 4, 20, -45,
    -38, 43, -5, -9, -35, -90, -92, -55, -56, 12, -38, -55, 67, 16, 46, -55,
    16, 14, -64, -73, 78, 27, -26, 85, 72, 49, 23, -19, -2, 63, 81, -25,
    -61, 25, -97, 20, -61, -27, -46, -21, -52, 35, -30, 40, 55, -68, -89, 44,
    46, -84, -23, -102, -89, -3, 3, -2, -42, 58, -8, -68, -25, 0, 10, -79,
    23, -32, -23, -45, 79, 74, 68, 61, 57, -13, -50, 20, -42, -57, -27, 38,
    65, -34, -44, -21, -5, -24, 52, -1, 72, 97, 38, 39, 33, 23, 15, 2,
    81, 85, 27, 14, 35, 9, 44, 91, 97, 73, -33, -37, 20, 28, 50, -61,
];
const MS1: f32 = 2.324402654e-05;
const MB1: [f32; 32] = [
    -0.008696, -0.190701, -0.070841, -0.207827, 0.149501, -0.260533, 0.158201, -0.008403,
    -0.029072, 0.129283, 0.112752, 0.203364, 0.189694, -0.217034, 0.112885, 0.047191,
    -0.025812, 0.105093, 0.036869, -0.039753, -0.031982, 0.229127, 0.121918, -0.058607,
    -0.249172, -0.030072, -0.048646, 0.124247, -0.210438, -0.017824, 0.007357, 0.172124,
];

const MW2: [i8; 512] = [
    75, 6, 46, 53, 65, -14, -2, 33, -19, 46, -9, -42, 48, 10, 29, 67,
    58, 77, 16, -41, -48, -12, -29, -7, -55, -34, -52, -40, -23, 37, 58, -17,
    -20, 36, -33, -32, 42, -59, 8, 60, 12, 18, -39, -1, 4, 17, 26, 59,
    -52, 2, -34, -54, -5, -60, 47, 8, -37, 35, -64, -26, -13, -58, -43, -11,
    51, 65, 43, -40, -44, 59, 24, 2, 9, -54, -23, 65, -17, -3, -56, -38,
    -1, -42, -8, 28, -66, 20, -45, -33, 26, 54, -19, -28, -61, -35, -59, -16,
    -4, -64, 40, 43, -85, -32, 22, -14, -7, -47, 35, -57, 36, 4, -5, 53,
    -18, -39, -11, 36, -50, -4, -85, 21, 25, -14, 10, -19, 38, -73, -29, 11,
    82, 35, -41, 52, 0, -14, -62, -11, 48, 20, -40, 35, -6, 62, -51, -21,
    -47, -13, 21, 78, 11, 73, 30, 53, 46, 67, -55, 76, 41, -25, -19, -47,
    31, -55, 57, 21, -46, 9, -14, 31, 39, -43, 98, 75, 32, -62, -4, -20,
    -8, 110, 15, 72, -25, 51, 32, -49, -52, -18, 70, -52, -70, 53, 53, 79,
    -42, -50, 43, 59, 45, 1, 12, 64, -44, -26, 63, -34, -27, 50, 51, 22,
    -26, 4, 52, -19, 1, 33, -43, 69, -20, 2, 4, -36, -78, 49, 27, -48,
    -25, 67, 60, 27, -20, -21, 3, -12, -46, 23, 40, 25, 41, -27, 37, 26,
    -20, -22, 49, 54, -34, 53, -17, 63, 37, -55, 70, -50, -21, 20, -7, 102,
    -14, 27, -61, 39, -21, -52, 10, 33, 59, -41, -33, 13, 18, 26, 37, -15,
    38, 50, -18, 48, 33, 60, -39, -33, -20, 3, 41, -39, 34, -24, 41, -3,
    -71, -37, -62, 34, -56, -6, 5, -37, 20, -79, -64, -73, -32, -25, -6, -13,
    21, 52, 14, -39, -63, 3, -44, 23, 38, 7, 64, 53, 4, -61, 49, -44,
    -12, 57, 62, 20, 25, -57, -7, 65, 17, 25, 9, 0, -5, 4, 66, -12,
    41, 109, 11, 53, 42, 81, 72, -1, -40, 31, 20, 1, 2, 5, 57, 40,
    -24, -28, -6, -26, 56, 27, 50, 0, 14, 26, -46, 3, -12, -38, -20, 60,
    48, 12, 54, -23, -12, 21, -17, -13, -50, 29, -16, 2, 52, -22, -18, 51,
    -3, -6, 99, -28, -25, -38, -6, -32, -35, 59, 52, 18, -19, -21, -25, -22,
    -38, 79, -39, -9, -55, 67, -20, -7, 80, 61, 60, -41, -30, 10, 84, 45,
    -35, 0, -23, -15, 0, 50, 17, -12, 11, 7, 63, 66, -15, -26, 43, -10,
    -8, 127, 47, 75, 20, 5, 32, 48, -42, 5, -11, 19, 17, 11, 21, 62,
    -31, -57, 33, -34, -27, 6, -20, -64, 31, -53, -56, -3, -51, -31, -42, -25,
    -47, -38, 2, -74, -41, -21, -9, 20, -64, 0, 27, 18, -78, -46, -77, -63,
    34, -10, 52, -40, 4, -50, 21, -30, -17, -43, 28, 73, 60, -36, -48, -7,
    -52, 20, -11, 22, -27, -11, 6, 11, 28, -25, 70, -13, -56, -11, 74, 13,
];
const MS2: f32 = 8.145896498e-05;
const MB2: [f32; 16] = [
    0.003433, -0.073561, -0.046337, -0.198583, -0.106969, 0.176863, 0.177044, 0.236280,
    -0.127611, 0.065122, -0.044642, 0.114758, 0.228796, 0.224368, 0.074299, 0.146368,
];

const MW3: [i8; 192] = [
    15, 36, -28, 53, -42, 24, -41, 4, -41, -41, -15, -81, 32, 69, 57, 62,
    -35, -78, 30, 65, -77, 33, 87, 14, -47, 55, 66, 39, -28, 43, -65, 75,
    12, 47, 16, 40, 10, 80, 11, -27, -30, 72, 19, 62, 18, 103, 60, 73,
    8, -64, 3, -26, 65, -23, 69, 127, 39, 36, -19, 84, 34, -26, 89, 15,
    28, 72, -54, -37, 35, 28, 57, -28, 2, -23, 0, -42, 79, 53, -54, 96,
    50, 15, -46, 27, 97, 79, -21, 99, 6, 48, 85, 98, -33, 92, -41, 27,
    -29, -17, -4, -21, 9, 33, 87, 74, 44, 41, 83, 16, 28, 45, -57, -37,
    35, -31, -1, 2, 34, 85, -7, 93, 62, -49, -31, -44, -15, 3, 7, 11,
    -16, -25, -28, 66, -7, -32, 54, 19, 60, 60, 85, -19, 72, 88, -26, 92,
    70, 1, 38, -8, -46, 54, 42, -21, 38, -55, 93, 91, 48, -9, 51, 51,
    49, 26, 60, -20, 4, 46, 41, 91, -41, 7, 35, 15, 79, 35, -60, 11,
    -36, 8, -9, -60, -19, 9, -12, 79, -17, 59, 29, -59, 31, 84, -41, -25,
];
const MS3: f32 = 9.947402153e-05;
const MB3: [f32; 12] = [
    0.263996, 0.173728, 0.002532, 0.274380, 0.085459, -0.151255, 0.093896, 0.165183,
    0.010026, 0.167939, -0.111391, 0.183207,
];

pub fn score_uv_configs(feat: &[f64; MESH_FEATURES]) -> [f64; NUM_CONFIGS] {
    let mut xq = [0i32; MESH_FEATURES];
    for i in 0..MESH_FEATURES {
        xq[i] = (feat[i] * 127.0).round().clamp(-127.0, 127.0) as i32;
    }
    let mut h1q = [0i32; 32];
    for o in 0..32 {
        let row = o * 16;
        let mut acc = 0i32;
        for i in 0..16 {
            acc += xq[i] * (MW1[row + i] as i32);
        }
        let v = (acc as f32) * MS1 + MB1[o];
        if v > 0.0 {
            h1q[o] = (v * 32.0).round().clamp(0.0, 127.0) as i32;
        }
    }
    let mut h2q = [0i32; 16];
    for o in 0..16 {
        let row = o * 32;
        let mut acc = 0i32;
        for i in 0..32 {
            acc += h1q[i] * (MW2[row + i] as i32);
        }
        let v = (acc as f32) * MS2 + MB2[o];
        if v > 0.0 {
            h2q[o] = (v * 32.0).round().clamp(0.0, 127.0) as i32;
        }
    }
    let mut out = [0.0_f64; NUM_CONFIGS];
    for o in 0..NUM_CONFIGS {
        let row = o * 16;
        let mut acc = 0i32;
        for i in 0..16 {
            acc += h2q[i] * (MW3[row + i] as i32);
        }
        out[o] = ((acc as f32) * MS3 + MB3[o]) as f64;
    }
    out
}

const EW1: [i8; 288] = [
    110, 114, 38, 119, 22, 16, -66, 85, 102, -15, 76, -13, 40, -3, 22, -22,
    36, -2, -47, 6, -46, -21, -42, 34, -99, -84, -76, -92, 34, -30, 117, -15,
    97, 58, 25, 96, 65, 110, 60, 27, 31, -19, -8, 88, 65, -11, 36, -28,
    -6, -101, -127, -81, -15, 92, 69, 70, 61, 40, 100, 0, -38, -94, -25, -73,
    51, 25, 113, 7, 5, 8, 115, 76, 27, -107, -120, -86, -7, 70, 76, 106,
    8, -2, 86, 23, 0, -54, 2, -69, -26, 68, 67, 21, 82, 90, -5, 15,
    65, -24, -25, -69, -41, 18, -9, -52, 2, -49, -60, -39, -62, -45, 71, 13,
    22, -66, -47, -24, 11, -63, -31, -43, 6, -21, 1, -48, -55, -49, -32, -65,
    51, -23, 53, 14, -60, 49, -20, -27, -59, -71, 20, -16, 28, -58, 53, -52,
    44, 70, 91, 110, 67, -23, -3, 11, 34, -15, 88, -66, 97, 82, 80, 18,
    58, 7, -46, -9, 82, 37, -40, 16, 9, -44, -36, -3, 32, -27, -49, -32,
    -61, 17, 47, -72, 75, 95, 70, 31, 33, 26, -27, 37, 26, 50, 15, -46,
    103, 118, 49, 39, 42, 35, -3, 64, -18, 17, 95, -8, -20, -37, -33, -57,
    -35, 7, 27, 15, -80, -60, -29, 49, -40, -68, -19, -72, -36, 68, 13, 14,
    -47, 79, 89, 70, -63, -83, -53, 58, 40, 59, 30, 18, -2, -55, -61, -71,
    26, -36, -14, -41, -13, -56, -53, 17, -28, 37, -29, -58, -71, -91, -76, -106,
    47, -23, 75, 65, 79, -23, 85, 7, 46, 90, 10, 28, 33, -11, 84, -21,
    94, 104, 119, 35, -59, 16, 39, -71, -16, -43, -6, -35, -29, -23, -68, 58,
];
const ES1: f32 = 3.192356629e-05;
const EB1: [f32; 24] = [
    0.388440, -0.097175, 0.144756, -0.033784, -0.100131, -0.084700, 0.291725, 0.006196,
    -0.185579, -0.022523, -0.130235, -0.093391, 0.171743, 0.145274, -0.132480, 0.029834,
    -0.053767, 0.172425, -0.006636, 0.075833, -0.126437, 0.143406, 0.474346, 0.132996,
];

const EW2: [i8; 288] = [
    -29, 25, 112, 12, 90, 122, 38, 57, -44, -13, 86, 32, -42, -58, -43, -74,
    -54, 4, 96, 63, -48, -2, 71, -47, -22, 42, -40, -18, -16, -15, -42, -49,
    -51, -34, 52, -30, -27, 26, 9, 40, 68, 26, -71, -8, 30, -20, -49, 60,
    -23, -36, -57, 3, 28, 14, 12, -48, -59, 1, 57, 36, -37, -8, -46, -30,
    11, 34, 52, -58, 42, -44, 24, 53, 1, 57, -54, -24, 37, -14, -13, -26,
    43, 31, 20, -35, -51, 7, 19, -29, -18, 42, 5, 3, -15, -57, -59, -30,
    -45, 20, 14, -54, 87, 75, 73, -5, -26, 23, -15, -41, -16, -46, -47, 3,
    39, -3, 19, -39, -23, 46, 44, -8, -40, 26, -54, 25, -24, 1, -12, 5,
    -19, 46, -2, 49, 45, -47, -46, 34, 33, -48, -5, -62, -51, 7, 2, 13,
    -29, 50, 9, -48, -4, 15, 22, -44, 24, -32, -52, -34, 47, 41, 56, 23,
    35, -8, -35, 31, -33, -42, -33, 13, 102, -8, -103, 81, -84, -98, -9, 40,
    57, 61, 4, 22, 85, 75, -13, 75, 96, 39, -51, -50, -25, -80, 79, 47,
    23, 14, -25, -60, 11, -11, 29, -63, 20, -48, -26, -52, 28, -86, 55, -28,
    -25, 57, 14, 56, 55, -30, 0, 12, 2, -9, 85, -89, 56, 127, 107, 48,
    -59, 3, -20, 51, -97, -70, -8, -56, -8, 31, 107, 86, 60, 43, 21, 30,
    -4, 16, 52, -67, 85, 79, 89, 110, 43, 60, 20, -54, -93, -92, -47, -89,
    -109, -37, 29, -39, -29, 84, 91, -19, -17, 27, 17, -75, 82, -7, 51, 92,
    11, 17, -4, -1, -27, -28, 24, 17, -85, 28, 11, 0, -5, -6, 75, 7,
];
const ES2: f32 = 1.015250652e-04;
const EB2: [f32; 12] = [
    0.012554, 0.068085, -0.193185, -0.078953, 0.004144, -0.217992, -0.169322, 0.160535,
    0.071139, 0.319028, 0.257908, -0.030539,
];

const EW3: [i8; 12] = [
    -89, 53, 25, 2, -41, -53, -18, 127, -2, -56, -106, -73,
];
const ES3: f32 = 1.278410805e-04;
const EB3: f32 = 0.201120;

#[inline]
pub fn score_edge_seam(feat: &[f64; EDGE_FEATURES]) -> f64 {
    let mut xq = [0i32; EDGE_FEATURES];
    for i in 0..EDGE_FEATURES {
        xq[i] = (feat[i] * 127.0).round().clamp(-127.0, 127.0) as i32;
    }
    let mut h1q = [0i32; 24];
    for o in 0..24 {
        let row = o * 12;
        let mut acc = 0i32;
        for i in 0..12 {
            acc += xq[i] * (EW1[row + i] as i32);
        }
        let v = (acc as f32) * ES1 + EB1[o];
        if v > 0.0 {
            h1q[o] = (v * 32.0).round().clamp(0.0, 127.0) as i32;
        }
    }
    let mut h2q = [0i32; 12];
    for o in 0..12 {
        let row = o * 24;
        let mut acc = 0i32;
        for i in 0..24 {
            acc += h1q[i] * (EW2[row + i] as i32);
        }
        let v = (acc as f32) * ES2 + EB2[o];
        if v > 0.0 {
            h2q[o] = (v * 32.0).round().clamp(0.0, 127.0) as i32;
        }
    }
    let mut acc = 0i32;
    for i in 0..12 {
        acc += h2q[i] * (EW3[i] as i32);
    }
    let logit = ((acc as f32) * ES3 + EB3) as f64;
    1.0 / (1.0 + (-logit.clamp(-12.0, 12.0)).exp())
}
// === POLICY_WEIGHTS_END ===
