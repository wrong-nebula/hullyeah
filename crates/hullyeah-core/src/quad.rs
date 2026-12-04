//! Pure-Rust triangle-to-quad-dominant pairing (`quadrify()`), inspired by Kiln Appendix B.1 /
//! QuadLink geometric dual-edge matching with zero-allocation subcubic augmenting-path optimization.
//!
//! Pairs adjacent manifold triangles sharing an interior edge into strictly convex, consistently
//! wound quadrilaterals respecting dihedral angle, interior corner angle (`[25°, 155°]`),
//! material boundaries, part boundaries, and UV chart seams.

use crate::bvh::TriBvh;
use crate::math::{Vec2, Vec3};
use crate::mesh::Mesh;
use crate::parallel::fx_map;

const NONE: usize = usize::MAX;

#[inline]
fn uv_dist_sq(a: Vec2, b: Vec2) -> f64 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    dx * dx + dy * dy
}

/// Configurable quality thresholds for triangle-to-quad pairing & field-aligned retopology.
#[derive(Debug, Clone, Copy)]
pub struct QuadOptions {
    /// Maximum dihedral normal deviation across the merged diagonal edge (degrees, default `30.0`).
    pub max_angle_deg: f64,
    /// Minimum allowed interior quad corner angle (degrees, default `25.0`).
    pub min_corner_deg: f64,
    /// Maximum allowed interior quad corner angle (degrees, default `155.0`).
    pub max_corner_deg: f64,
    /// When `true` and the mesh has UVs, never merge across a UV chart seam (default `true`).
    pub preserve_uvs: bool,
    /// When `true`, compute a crease-locked 4-RoSy principal-curvature cross-field and run
    /// field-aligned edge flips + BVH-projected tangential relaxation before quad matching.
    pub retopo: bool,
    /// When `true`, perform one surface-projected midpoint quad split so every residual triangle
    /// becomes 3 quads and every quad becomes 4 quads (`100%` all-quad manifold output).
    pub all_quads: bool,
}

impl Default for QuadOptions {
    fn default() -> Self {
        Self {
            max_angle_deg: 30.0,
            min_corner_deg: 25.0,
            max_corner_deg: 155.0,
            preserve_uvs: true,
            retopo: false,
            all_quads: false,
        }
    }
}

/// A merged quadrilateral face derived from two adjacent manifold triangles.
#[derive(Debug, Clone)]
pub struct QuadFace {
    /// 4 vertex indices in consistent CCW winding order `[v0, v1, v2, v3]`.
    pub verts: [usize; 4],
    /// Source triangle indices `[t0, t1]` in `mesh.tris` that formed this quad.
    pub src_tris: [usize; 2],
    /// Source `(tri_idx, corner_in_tri)` for each of the 4 quad corners, enabling exact UV export.
    pub uv_corners: [(usize, u8); 4],
    /// Optional preserved material index (shared by both source triangles).
    pub mat: Option<u16>,
    /// Optional preserved part index (shared by both source triangles).
    pub part: Option<u16>,
}

/// Result and topology quality telemetry of `quadrify_mesh`.
#[derive(Debug, Clone)]
pub struct QuadReport {
    /// Merged convex quadrilateral faces.
    pub quads: Vec<QuadFace>,
    /// Residual unpaired triangle indices into `mesh.tris`.
    pub residual_tris: Vec<usize>,
    /// Total source triangle count (`2 * quads.len() + residual_tris.len()`).
    pub source_tris: usize,
    /// Fraction of source triangles merged into quads (`2 * quads / source_tris`, in `[0, 1]`).
    pub quad_tri_ratio: f64,
    /// Fraction of output polygonal faces that are quads (`quads / (quads + residual_tris)`).
    pub quad_face_ratio: f64,
    /// Mean corner angle deviation from `90°` across all quad corners (degrees).
    pub mean_angle_dev_deg: f64,
    /// Percentage (`0..100`) of quad corners outside `[30°, 150°]` (Kiln `AngOut%` metric).
    pub angle_outliers_pct: f64,
    /// Mean dihedral bend angle across merged internal diagonals (degrees).
    pub mean_dihedral_deg: f64,
    /// Non-manifold edge count on the resulting mixed quad/triangle mesh.
    pub non_manifold_edges: usize,
}

impl QuadReport {
    /// Total polygonal faces (`quads.len() + residual_tris.len()`).
    #[inline]
    pub fn total_faces(&self) -> usize {
        self.quads.len() + self.residual_tris.len()
    }
}

#[derive(Debug, Clone)]
struct CandidateEdge {
    t0: usize,
    t1: usize,
    weight: f64,
    quad: QuadFace,
    corner_angles_deg: [f64; 4],
    dihedral_deg: f64,
}

/// Pair adjacent manifold triangles into a clean quad-dominant polygonal representation while
/// leaving `mesh.tris` untouched for downstream triangle-only engines (glTF, physics, BVH, baking).
pub fn quadrify_mesh(mesh: &Mesh, opts: QuadOptions) -> QuadReport {
    quadrify_mesh_with_field(mesh, opts, None)
}

/// Field-aligned quad retopology (`retopo=true` and/or `all_quads=true`): computes a crease-locked
/// 4-RoSy principal-curvature cross-field, aligns interior edges via fold-guarded flips +
/// BVH-projected tangential relaxation, scores quad pairing against the cross-field, and optionally
/// splits residual triangles into a `100%` all-quad manifold mesh.
pub fn quadrify_retopo(mesh: &mut Mesh, opts: QuadOptions) -> QuadReport {
    if !opts.retopo && !opts.all_quads {
        return quadrify_mesh(mesh, opts);
    }
    if mesh.tris.len() < 2 {
        return quadrify_mesh(mesh, opts);
    }
    let ref_bvh = TriBvh::build(mesh);
    let field = if opts.retopo {
        let cf = compute_cross_field(mesh, opts.max_angle_deg, opts.preserve_uvs);
        retopo_align_triangles(mesh, &ref_bvh, &cf, opts.max_angle_deg, opts.preserve_uvs);
        Some(compute_cross_field(mesh, opts.max_angle_deg, opts.preserve_uvs))
    } else {
        None
    };

    let qr = quadrify_mesh_with_field(mesh, opts, field.as_deref());
    if opts.all_quads && (!qr.quads.is_empty() || !qr.residual_tris.is_empty()) {
        subdivide_to_all_quads(mesh, &ref_bvh, &qr)
    } else {
        qr
    }
}

fn quadrify_mesh_with_field(
    mesh: &Mesh,
    opts: QuadOptions,
    cross_field: Option<&[(Vec3, Vec3)]>,
) -> QuadReport {
    let f_cnt = mesh.tris.len();
    if f_cnt < 2 {
        return QuadReport {
            quads: Vec::new(),
            residual_tris: (0..f_cnt).collect(),
            source_tris: f_cnt,
            quad_tri_ratio: 0.0,
            quad_face_ratio: 0.0,
            mean_angle_dev_deg: 0.0,
            angle_outliers_pct: 0.0,
            mean_dihedral_deg: 0.0,
            non_manifold_edges: 0,
        };
    }

    let max_angle_deg = opts.max_angle_deg.clamp(0.1, 89.0);
    let min_corner_deg = opts.min_corner_deg.clamp(1.0, 89.0);
    let max_corner_deg = opts.max_corner_deg.clamp(91.0, 179.0);
    let has_uvs = opts.preserve_uvs && mesh.has_uvs();
    let has_mats = mesh.has_materials();
    let has_parts = mesh.has_parts();

    // Step 1: Flat-sort half-edges to find all manifold interior edges with zero HashMap overhead.
    let mut half_edges: Vec<(u64, u32)> = Vec::with_capacity(f_cnt * 3);
    for (ti, &t) in mesh.tris.iter().enumerate() {
        let ti32 = ti as u32;
        for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            if u == v {
                continue;
            }
            let (lo, hi, fwd) = if u < v {
                (u as u64, v as u64, 0u32)
            } else {
                (v as u64, u as u64, 1u32 << 31)
            };
            half_edges.push(((lo << 32) | hi, ti32 | fwd));
        }
    }
    half_edges.sort_unstable_by_key(|&(k, _)| k);

    // Step 2: Score every geometrically valid candidate triangle pair.
    let mut candidates: Vec<CandidateEdge> = Vec::new();
    let mut i = 0usize;
    while i < half_edges.len() {
        let key = half_edges[i].0;
        let mut j = i + 1;
        while j < half_edges.len() && half_edges[j].0 == key {
            j += 1;
        }
        if j - i == 2 {
            let d0 = half_edges[i].1;
            let d1 = half_edges[i + 1].1;
            let fwd0 = d0 >> 31;
            let fwd1 = d1 >> 31;
            // Require consistent opposite winding across the shared interior edge.
            if fwd0 != fwd1 {
                let t0 = (d0 & 0x7FFF_FFFF) as usize;
                let t1 = (d1 & 0x7FFF_FFFF) as usize;
                if t0 != t1
                    && (!has_mats || mesh.tri_mat[t0] == mesh.tri_mat[t1])
                    && (!has_parts || mesh.tri_part[t0] == mesh.tri_part[t1])
                {
                    let u = (key >> 32) as usize;
                    let v = (key & 0xFFFF_FFFF) as usize;
                    if let Some(cand) = evaluate_candidate(
                        mesh,
                        t0,
                        t1,
                        u,
                        v,
                        max_angle_deg,
                        min_corner_deg,
                        max_corner_deg,
                        has_uvs,
                        has_mats,
                        has_parts,
                        cross_field,
                    ) {
                        candidates.push(cand);
                    }
                }
            }
        }
        i = j;
    }

    if candidates.is_empty() {
        let nm = count_polygon_non_manifold(&[], &(0..f_cnt).collect::<Vec<_>>(), &mesh.tris);
        return QuadReport {
            quads: Vec::new(),
            residual_tris: (0..f_cnt).collect(),
            source_tris: f_cnt,
            quad_tri_ratio: 0.0,
            quad_face_ratio: 0.0,
            mean_angle_dev_deg: 0.0,
            angle_outliers_pct: 0.0,
            mean_dihedral_deg: 0.0,
            non_manifold_edges: nm,
        };
    }

    // Step 3: Build compact fixed-capacity dual graph (every triangle has degree <= 3!).
    let mut adj: Vec<[(usize, usize); 3]> = vec![[(NONE, NONE); 3]; f_cnt];
    let mut deg: Vec<u8> = vec![0; f_cnt];
    for (ei, c) in candidates.iter().enumerate() {
        let d0 = deg[c.t0] as usize;
        let d1 = deg[c.t1] as usize;
        if d0 < 3 && d1 < 3 {
            adj[c.t0][d0] = (c.t1, ei);
            deg[c.t0] += 1;
            adj[c.t1][d1] = (c.t0, ei);
            deg[c.t1] += 1;
        }
    }

    // Step 4: Leaf-priority + descending-weight greedy initialization.
    let mut partner: Vec<usize> = vec![NONE; f_cnt];
    let mut partner_edge: Vec<usize> = vec![NONE; f_cnt];

    // 4a. Iteratively match degree-1 leaf triangles (preserves maximum cardinality on trees/strips).
    let mut active_deg: Vec<u8> = deg.clone();
    let mut leaf_queue: Vec<usize> = (0..f_cnt).filter(|&t| active_deg[t] == 1).collect();
    // Sort initial leaves by their unique incident edge weight descending for tie quality.
    leaf_queue.sort_by(|&a, &b| {
        let wa = first_edge_weight(a, &adj, &deg, &candidates);
        let wb = first_edge_weight(b, &adj, &deg, &candidates);
        wb.partial_cmp(&wa).unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut q_head = 0usize;
    while q_head < leaf_queue.len() {
        let u = leaf_queue[q_head];
        q_head += 1;
        if partner[u] != NONE || active_deg[u] != 1 {
            continue;
        }
        // Find the single unmatched neighbor of u.
        let mut best_v = NONE;
        let mut best_ei = NONE;
        for k in 0..deg[u] as usize {
            let (v, ei) = adj[u][k];
            if partner[v] == NONE {
                best_v = v;
                best_ei = ei;
                break;
            }
        }
        if best_v == NONE {
            continue;
        }
        // If `best_v` also connects to another unmatched leaf with strictly better weight, prefer that leaf.
        let mut chosen_u = u;
        let mut chosen_ei = best_ei;
        let mut chosen_w = candidates[best_ei].weight;
        for k in 0..deg[best_v] as usize {
            let (w, ei) = adj[best_v][k];
            if w != u && partner[w] == NONE && active_deg[w] == 1 && candidates[ei].weight > chosen_w {
                chosen_u = w;
                chosen_ei = ei;
                chosen_w = candidates[ei].weight;
            }
        }
        match_pair(chosen_u, best_v, chosen_ei, &mut partner, &mut partner_edge);
        // Decrement active degrees of neighbors of both newly matched vertices.
        for &matched in &[chosen_u, best_v] {
            for k in 0..deg[matched] as usize {
                let nb = adj[matched][k].0;
                if partner[nb] == NONE && active_deg[nb] > 0 {
                    active_deg[nb] -= 1;
                    if active_deg[nb] == 1 {
                        leaf_queue.push(nb);
                    }
                }
            }
        }
    }

    // 4b. Greedy descending-weight pass on all remaining unmatched edges.
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by(|&a, &b| {
        candidates[b]
            .weight
            .partial_cmp(&candidates[a].weight)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    for &ei in &order {
        let c = &candidates[ei];
        if partner[c.t0] == NONE && partner[c.t1] == NONE {
            match_pair(c.t0, c.t1, ei, &mut partner, &mut partner_edge);
        }
    }

    // Step 5: Global alternating-path & alternating-cycle maximum-weight optimization.
    // Every triangle has degree <= 3, so alternating paths branch by at most 2 per step and
    // bounded-depth search runs in microseconds/milliseconds while improving both cardinality & quality.
    optimize_matching(&adj, &deg, &candidates, &mut partner, &mut partner_edge);

    // Step 6: Assemble deterministic `QuadReport` and exact quality metrics.
    let mut quads: Vec<QuadFace> = Vec::with_capacity(f_cnt / 2);
    let mut residual_tris: Vec<usize> = Vec::new();
    let mut angle_dev_sum = 0.0_f64;
    let mut angle_outliers = 0usize;
    let mut dihedral_sum = 0.0_f64;

    for t in 0..f_cnt {
        let p = partner[t];
        if p == NONE {
            residual_tris.push(t);
        } else if t < p {
            let ei = partner_edge[t];
            let cand = &candidates[ei];
            quads.push(cand.quad.clone());
            dihedral_sum += cand.dihedral_deg;
            for &ang in &cand.corner_angles_deg {
                angle_dev_sum += (ang - 90.0).abs();
                if ang < 30.0 || ang > 150.0 {
                    angle_outliers += 1;
                }
            }
        }
    }

    let q_cnt = quads.len();
    let total_faces = q_cnt + residual_tris.len();
    let quad_tri_ratio = if f_cnt > 0 {
        (2 * q_cnt) as f64 / f_cnt as f64
    } else {
        0.0
    };
    let quad_face_ratio = if total_faces > 0 {
        q_cnt as f64 / total_faces as f64
    } else {
        0.0
    };
    let mean_angle_dev_deg = if q_cnt > 0 {
        angle_dev_sum / (4 * q_cnt) as f64
    } else {
        0.0
    };
    let angle_outliers_pct = if q_cnt > 0 {
        100.0 * angle_outliers as f64 / (4 * q_cnt) as f64
    } else {
        0.0
    };
    let mean_dihedral_deg = if q_cnt > 0 {
        dihedral_sum / q_cnt as f64
    } else {
        0.0
    };
    let non_manifold_edges = count_polygon_non_manifold(&quads, &residual_tris, &mesh.tris);

    QuadReport {
        quads,
        residual_tris,
        source_tris: f_cnt,
        quad_tri_ratio,
        quad_face_ratio,
        mean_angle_dev_deg,
        angle_outliers_pct,
        mean_dihedral_deg,
        non_manifold_edges,
    }
}

#[inline]
fn first_edge_weight(u: usize, adj: &[[(usize, usize); 3]], deg: &[u8], cands: &[CandidateEdge]) -> f64 {
    if deg[u] > 0 {
        cands[adj[u][0].1].weight
    } else {
        0.0
    }
}

#[inline]
fn match_pair(u: usize, v: usize, ei: usize, partner: &mut [usize], partner_edge: &mut [usize]) {
    partner[u] = v;
    partner[v] = u;
    partner_edge[u] = ei;
    partner_edge[v] = ei;
}

/// Evaluate whether two opposite-winding triangles sharing edge `{u, v}` form a valid convex quad.
#[allow(clippy::too_many_arguments)]
fn evaluate_candidate(
    mesh: &Mesh,
    t0: usize,
    t1: usize,
    u: usize,
    v: usize,
    max_angle_deg: f64,
    min_corner_deg: f64,
    max_corner_deg: f64,
    has_uvs: bool,
    has_mats: bool,
    has_parts: bool,
    cross_field: Option<&[(Vec3, Vec3)]>,
) -> Option<CandidateEdge> {
    let tri0 = mesh.tris[t0];
    let tri1 = mesh.tris[t1];

    // Locate directed edge `a -> b` in tri0 and opposite edge `b -> a` in tri1.
    let (ka, kb, kc) = find_directed_edge(tri0, u, v)?;
    let a = tri0[ka];
    let b = tri0[kb];
    let c = tri0[kc];

    let (kb1, ka1, kd) = find_exact_directed_edge(tri1, b, a)?;
    let d = tri1[kd];

    // Reject degenerate 2-gon (two triangles sharing 2 edges -> c == d) or duplicate vertices.
    if c == d || a == b || a == c || b == c || a == d || b == d {
        return None;
    }

    // Preserve UV chart seams when UVs are present.
    if has_uvs {
        if uv_dist_sq(mesh.uvs[t0][ka], mesh.uvs[t1][ka1]) > 1e-8
            || uv_dist_sq(mesh.uvs[t0][kb], mesh.uvs[t1][kb1]) > 1e-8
        {
            return None;
        }
    }

    let pa = mesh.verts[a];
    let pb = mesh.verts[b];
    let pc = mesh.verts[c];
    let pd = mesh.verts[d];

    // Triangle normals & areas
    let cr0 = (pb - pa).cross(pc - pa);
    let len0 = cr0.len();
    if len0 < 2e-12 {
        return None;
    }
    let cr1 = (pa - pb).cross(pd - pb);
    let len1 = cr1.len();
    if len1 < 2e-12 {
        return None;
    }
    let n0 = cr0 / len0;
    let n1 = cr1 / len1;

    // Dihedral gate (Kiln Appendix B.1: < 30° default)
    let cos_dih = n0.dot(n1).clamp(-1.0, 1.0);
    let dihedral_deg = cos_dih.acos().to_degrees();
    if dihedral_deg > max_angle_deg {
        return None;
    }

    let nq_raw = cr0 + cr1;
    let nq_len = nq_raw.len();
    if nq_len < 2e-12 {
        return None;
    }
    let nq = nq_raw / nq_len;

    // CCW quad perimeter: [a, d, b, c]
    let pts = [pa, pd, pb, pc];
    let mut corner_angles_deg = [0.0_f64; 4];
    let mut edge_lens = [0.0_f64; 4];

    for k in 0..4 {
        let prev = pts[(k + 3) & 3];
        let curr = pts[k];
        let next = pts[(k + 1) & 3];
        let u_vec = next - curr;
        let v_vec = prev - curr;
        let lu = u_vec.len();
        let lv = v_vec.len();
        if lu < 1e-9 || lv < 1e-9 {
            return None;
        }
        edge_lens[k] = lu;
        // Strict 3D convexity wrt average quad normal
        if u_vec.cross(v_vec).dot(nq) <= 1e-12 {
            return None;
        }
        let cos_a = (u_vec.dot(v_vec) / (lu * lv)).clamp(-1.0, 1.0);
        let ang_deg = cos_a.acos().to_degrees();
        if ang_deg < min_corner_deg || ang_deg > max_corner_deg {
            return None;
        }
        corner_angles_deg[k] = ang_deg;
    }

    // Alternate diagonal (d, c) split must also remain consistently oriented (no foldover under any triangulation)
    let cr_alt0 = (pd - pa).cross(pc - pa);
    let cr_alt1 = (pc - pb).cross(pd - pb);
    if cr_alt0.dot(nq) <= 1e-12 || cr_alt1.dot(nq) <= 1e-12 {
        return None;
    }

    // Distortion score in [0, ~4.0]: strongly prioritizes rectangularity & planarity while
    // keeping weight = 10.0 - distortion strictly > 5.0 so cardinality dominates tie-breaks.
    let angle_dev = corner_angles_deg.iter().map(|&a| (a - 90.0).abs()).sum::<f64>() * 0.25;
    let angle_pen = (angle_dev / 90.0).clamp(0.0, 1.0);
    let dih_pen = (dihedral_deg / max_angle_deg.max(1.0)).clamp(0.0, 1.0);

    let sym0 = edge_lens[0].min(edge_lens[2]) / edge_lens[0].max(edge_lens[2]).max(1e-12);
    let sym1 = edge_lens[1].min(edge_lens[3]) / edge_lens[1].max(edge_lens[3]).max(1e-12);
    let sym_pen = 1.0 - 0.5 * (sym0 + sym1);

    let w0 = 0.5 * (edge_lens[0] + edge_lens[2]);
    let w1 = 0.5 * (edge_lens[1] + edge_lens[3]);
    let aspect = w0.min(w1) / w0.max(w1).max(1e-12);
    let aspect_pen = 1.0 - aspect;

    let diag_shared = (pb - pa).len();
    let diag_alt = (pc - pd).len();
    let diag_pen = 1.0 - (diag_shared / diag_alt.max(1e-12)).min(1.0);

    let field_pen = if let Some(cf) = cross_field {
        let qv = [a, d, b, c];
        let mut dev_sum = 0.0_f64;
        for k in 0..4 {
            let e_dir = (pts[(k + 1) & 3] - pts[k]) / edge_lens[k];
            let (fu, fv) = cf[qv[k]];
            let align = e_dir.dot(fu).abs().max(e_dir.dot(fv).abs()).clamp(0.0, 1.0);
            // 1.0 when perfectly aligned to cross-field (0°/90°), ~0.707 at 45° diagonal
            dev_sum += (1.0 - align) / (1.0 - std::f64::consts::FRAC_1_SQRT_2);
        }
        (dev_sum * 0.25).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let distortion = 1.6 * angle_pen + 1.2 * dih_pen + 0.6 * sym_pen + 0.4 * diag_pen + 0.2 * aspect_pen + 0.8 * field_pen;
    let weight = (10.0 - distortion).max(1.0);

    let quad = QuadFace {
        verts: [a, d, b, c],
        src_tris: [t0, t1],
        uv_corners: [
            (t0, ka as u8),
            (t1, kd as u8),
            (t0, kb as u8),
            (t0, kc as u8),
        ],
        mat: if has_mats { Some(mesh.tri_mat[t0]) } else { None },
        part: if has_parts { Some(mesh.tri_part[t0]) } else { None },
    };

    Some(CandidateEdge {
        t0,
        t1,
        weight,
        quad,
        corner_angles_deg,
        dihedral_deg,
    })
}

/// Find the corner indices `(ka, kb, kc)` where `(tri[ka], tri[kb])` is either `(u, v)` or `(v, u)`.
#[inline]
fn find_directed_edge(tri: [usize; 3], u: usize, v: usize) -> Option<(usize, usize, usize)> {
    for k in 0..3 {
        let a = tri[k];
        let b = tri[(k + 1) % 3];
        if (a == u && b == v) || (a == v && b == u) {
            return Some((k, (k + 1) % 3, (k + 2) % 3));
        }
    }
    None
}

/// Find exact directed edge `a -> b` in `tri`, returning `(ka, kb, kc)`.
#[inline]
fn find_exact_directed_edge(tri: [usize; 3], a: usize, b: usize) -> Option<(usize, usize, usize)> {
    for k in 0..3 {
        if tri[k] == a && tri[(k + 1) % 3] == b {
            return Some((k, (k + 1) % 3, (k + 2) % 3));
        }
    }
    None
}

/// Bounded-depth alternating-path and alternating-cycle weight optimizer on the degree-<=3 dual graph.
fn optimize_matching(
    adj: &[[(usize, usize); 3]],
    deg: &[u8],
    cands: &[CandidateEdge],
    partner: &mut [usize],
    partner_edge: &mut [usize],
) {
    let n = partner.len();
    // Bounded alternating search depth (up to 9 edges -> 10 vertices).
    const MAX_STEPS: usize = 5; // up to 5 added edges (path length 9)
    const MAX_PASSES: usize = 6;
    const EPS: f64 = 1e-7;

    for _pass in 0..MAX_PASSES {
        let mut improved = false;

        // 1. Alternating paths starting from every unmatched triangle:
        //    - Odd-length path ending at another unmatched triangle: +1 cardinality!
        //    - Even-length path shifting an unmatched slot: strictly higher total weight!
        for start in 0..n {
            if partner[start] != NONE || deg[start] == 0 {
                continue;
            }
            let mut best_delta = EPS;
            let mut best_len = 0usize;
            let mut best_verts = [NONE; MAX_STEPS * 2 + 1];
            let mut best_edges = [NONE; MAX_STEPS];

            let mut cur_verts = [NONE; MAX_STEPS * 2 + 1];
            let mut cur_edges = [NONE; MAX_STEPS];
            cur_verts[0] = start;

            #[allow(clippy::too_many_arguments)]
            fn dfs_alt(
                u: usize,
                step: usize,
                delta: f64,
                adj: &[[(usize, usize); 3]],
                deg: &[u8],
                cands: &[CandidateEdge],
                partner: &[usize],
                partner_edge: &[usize],
                cur_verts: &mut [usize; MAX_STEPS * 2 + 1],
                cur_edges: &mut [usize; MAX_STEPS],
                best_delta: &mut f64,
                best_len: &mut usize,
                best_verts: &mut [usize; MAX_STEPS * 2 + 1],
                best_edges: &mut [usize; MAX_STEPS],
            ) {
                let v_len = step * 2 + 1;
                for k in 0..deg[u] as usize {
                    let (v, ei) = adj[u][k];
                    if partner[u] == v {
                        continue;
                    }
                    // Ensure simple path (all vertices distinct)
                    if cur_verts[..v_len].contains(&v) {
                        continue;
                    }
                    let add_w = cands[ei].weight;
                    cur_edges[step] = ei;
                    cur_verts[v_len] = v;

                    let pv = partner[v];
                    if pv == NONE {
                        // Augmenting path! Cardinality +1.
                        let cand_delta = delta + add_w;
                        if cand_delta > *best_delta {
                            *best_delta = cand_delta;
                            *best_len = step + 1;
                            best_verts[..=v_len].copy_from_slice(&cur_verts[..=v_len]);
                            best_edges[..=step].copy_from_slice(&cur_edges[..=step]);
                        }
                    } else if !cur_verts[..=v_len].contains(&pv) {
                        let sub_w = cands[partner_edge[v]].weight;
                        let next_delta = delta + add_w - sub_w;
                        cur_verts[v_len + 1] = pv;

                        // Even-length weight-improving shift (leaves `pv` unmatched instead of `start`).
                        if next_delta > *best_delta {
                            *best_delta = next_delta;
                            *best_len = step + 1;
                            best_verts[..=(v_len + 1)].copy_from_slice(&cur_verts[..=(v_len + 1)]);
                            best_edges[..=step].copy_from_slice(&cur_edges[..=step]);
                        }
                        if step + 1 < MAX_STEPS {
                            dfs_alt(
                                pv,
                                step + 1,
                                next_delta,
                                adj,
                                deg,
                                cands,
                                partner,
                                partner_edge,
                                cur_verts,
                                cur_edges,
                                best_delta,
                                best_len,
                                best_verts,
                                best_edges,
                            );
                        }
                    }
                }
            }

            dfs_alt(
                start,
                0,
                0.0,
                adj,
                deg,
                cands,
                partner,
                partner_edge,
                &mut cur_verts,
                &mut cur_edges,
                &mut best_delta,
                &mut best_len,
                &mut best_verts,
                &mut best_edges,
            );

            if best_len > 0 {
                // Check whether the winning path ended at an unmatched vertex or a matched vertex `pv`.
                let last_added_v = best_verts[best_len * 2 - 1];
                let tail_pv = partner[last_added_v];
                if tail_pv != NONE {
                    partner[tail_pv] = NONE;
                    partner_edge[tail_pv] = NONE;
                }
                for s in 0..best_len {
                    let a = best_verts[s * 2];
                    let b = best_verts[s * 2 + 1];
                    match_pair(a, b, best_edges[s], partner, partner_edge);
                }
                improved = true;
            }
        }

        // 2. Alternating 4-cycle flips (`a == b`, `c == d` -> `a == c`, `b == d`) for grid/strip quality.
        for a in 0..n {
            let b = partner[a];
            if b == NONE || a > b {
                continue;
            }
            let w_ab = cands[partner_edge[a]].weight;
            let mut flipped = false;
            for ka in 0..deg[a] as usize {
                let (c, e_ac) = adj[a][ka];
                if c == b {
                    continue;
                }
                let d = partner[c];
                if d == NONE || d == a || d == b {
                    continue;
                }
                // Check if edge (b, d) exists
                for kb in 0..deg[b] as usize {
                    let (nb, e_bd) = adj[b][kb];
                    if nb == d {
                        let w_cd = cands[partner_edge[c]].weight;
                        let gain = (cands[e_ac].weight + cands[e_bd].weight) - (w_ab + w_cd);
                        if gain > EPS {
                            match_pair(a, c, e_ac, partner, partner_edge);
                            match_pair(b, d, e_bd, partner, partner_edge);
                            improved = true;
                            flipped = true;
                        }
                        break;
                    }
                }
                if flipped {
                    break;
                }
            }
        }

        if !improved {
            break;
        }
    }
}

/// Count non-manifold edges (undirected edges shared by > 2 faces) on the resulting mixed quad/tri mesh.
fn count_polygon_non_manifold(quads: &[QuadFace], residual_tris: &[usize], tris: &[[usize; 3]]) -> usize {
    let mut edges: Vec<u64> = Vec::with_capacity(quads.len() * 4 + residual_tris.len() * 3);
    let mut push_edge = |u: usize, v: usize| {
        let (lo, hi) = if u < v { (u as u64, v as u64) } else { (v as u64, u as u64) };
        edges.push((lo << 32) | hi);
    };
    for q in quads {
        for k in 0..4 {
            push_edge(q.verts[k], q.verts[(k + 1) & 3]);
        }
    }
    for &ti in residual_tris {
        let t = tris[ti];
        for k in 0..3 {
            push_edge(t[k], t[(k + 1) % 3]);
        }
    }
    edges.sort_unstable();
    let mut nm = 0usize;
    let mut i = 0usize;
    while i < edges.len() {
        let k = edges[i];
        let mut j = i + 1;
        while j < edges.len() && edges[j] == k {
            j += 1;
        }
        if j - i > 2 {
            nm += 1;
        }
        i = j;
    }
    nm
}

/// Check if a quad's stored source UV corners remain continuous across the merged diagonal on `mesh`.
/// (Guards against torn UVs if `uv_pack()` was executed *after* `quadrify()`.)
pub fn quad_uvs_continuous(mesh: &Mesh, q: &QuadFace) -> bool {
    if !mesh.has_uvs() {
        return true;
    }
    let [t0, t1] = q.src_tris;
    if t0 >= mesh.tris.len() || t1 >= mesh.tris.len() {
        return false;
    }
    let [a, _d, b, _c] = q.verts;
    let tri0 = mesh.tris[t0];
    let tri1 = mesh.tris[t1];
    let Some((ka0, kb0, _)) = find_exact_directed_edge(tri0, a, b) else {
        return false;
    };
    let Some((kb1, ka1, _)) = find_exact_directed_edge(tri1, b, a) else {
        return false;
    };
    uv_dist_sq(mesh.uvs[t0][ka0], mesh.uvs[t1][ka1]) <= 1e-8
        && uv_dist_sq(mesh.uvs[t0][kb0], mesh.uvs[t1][kb1]) <= 1e-8
}

// ============================================================================
// Field-Aligned Quad Retopology (`retopo=true`, `all_quads=true`)
// ============================================================================

#[inline]
fn edge_key_u64(u: usize, v: usize) -> u64 {
    let (lo, hi) = if u < v { (u as u64, v as u64) } else { (v as u64, u as u64) };
    (lo << 32) | hi
}

/// Compute per-vertex orthonormal 4-RoSy cross-field `(u, v)` in each vertex's tangent plane.
/// Sharp creases (`dihedral > crease_deg`), boundary edges, material/part seams, and UV seams
/// act as hard tangent constraints; unconstrained vertices are seeded via Taubin's discrete
/// curvature tensor and smoothed with 8 iterations of parallel-transport 4-RoSy diffusion.
fn compute_cross_field(mesh: &Mesh, crease_deg: f64, preserve_uvs: bool) -> Vec<(Vec3, Vec3)> {
    let nv = mesh.verts.len();
    if nv == 0 {
        return Vec::new();
    }

    // 1) Smooth area-weighted vertex normals & face normals
    let mut v_norms = vec![Vec3::ZERO; nv];
    let mut f_norms = Vec::with_capacity(mesh.tris.len());
    for &t in &mesh.tris {
        let cr = (mesh.verts[t[1]] - mesh.verts[t[0]]).cross(mesh.verts[t[2]] - mesh.verts[t[0]]);
        v_norms[t[0]] = v_norms[t[0]] + cr;
        v_norms[t[1]] = v_norms[t[1]] + cr;
        v_norms[t[2]] = v_norms[t[2]] + cr;
        f_norms.push(if cr.len_sq() > 1e-18 { cr.norm() } else { Vec3::new(0.0, 0.0, 1.0) });
    }
    for n in &mut v_norms {
        *n = if n.len_sq() > 1e-18 { n.norm() } else { Vec3::new(0.0, 0.0, 1.0) };
    }

    // 2) Build undirected edge adjacency & detect hard feature/seam/boundary constraints
    let has_uvs = preserve_uvs && mesh.has_uvs();
    let has_mats = mesh.has_materials();
    let has_parts = mesh.has_parts();
    let cos_crease = crease_deg.clamp(5.0, 89.0).to_radians().cos();

    let mut edge_tris: Vec<(u64, usize)> = Vec::with_capacity(mesh.tris.len() * 3);
    for (ti, &t) in mesh.tris.iter().enumerate() {
        edge_tris.push((edge_key_u64(t[0], t[1]), ti));
        edge_tris.push((edge_key_u64(t[1], t[2]), ti));
        edge_tris.push((edge_key_u64(t[2], t[0]), ti));
    }
    edge_tris.sort_unstable_by_key(|&(k, _)| k);

    let mut locked_dir: Vec<Vec3> = vec![Vec3::ZERO; nv];
    let mut locked_cnt: Vec<u32> = vec![0; nv];
    let mut v_nbrs: Vec<Vec<usize>> = vec![Vec::new(); nv];

    // Curvature tensor accumulation in local tangent basis (t1, t2): [m00, m01, m11]
    let mut basis_t1 = Vec::with_capacity(nv);
    let mut basis_t2 = Vec::with_capacity(nv);
    for &n in &v_norms {
        let up = if n.z.abs() < 0.9 { Vec3::new(0.0, 0.0, 1.0) } else { Vec3::new(1.0, 0.0, 0.0) };
        let t1 = up.cross(n).norm();
        let t2 = n.cross(t1).norm();
        basis_t1.push(t1);
        basis_t2.push(t2);
    }
    let mut curv_m = vec![[0.0_f64; 3]; nv];

    let mut idx = 0usize;
    while idx < edge_tris.len() {
        let k = edge_tris[idx].0;
        let mut j = idx + 1;
        while j < edge_tris.len() && edge_tris[j].0 == k {
            j += 1;
        }
        let u = (k >> 32) as usize;
        let v = (k & 0xFFFF_FFFF) as usize;
        v_nbrs[u].push(v);
        v_nbrs[v].push(u);

        let e_vec = mesh.verts[v] - mesh.verts[u];
        let e_len2 = e_vec.len_sq();
        if e_len2 > 1e-16 {
            let e_len = e_len2.sqrt();
            let e_dir = e_vec / e_len;

            // Check if boundary, crease, material/part seam, or UV seam
            let is_feature = if j - idx != 2 {
                true
            } else {
                let t0 = edge_tris[idx].1;
                let t1 = edge_tris[idx + 1].1;
                let sharp = f_norms[t0].dot(f_norms[t1]) < cos_crease;
                let mat_seam = has_mats && mesh.tri_mat[t0] != mesh.tri_mat[t1];
                let part_seam = has_parts && mesh.tri_part[t0] != mesh.tri_part[t1];
                let uv_seam = if has_uvs {
                    is_uv_seam_edge(mesh, t0, t1, u, v)
                } else {
                    false
                };
                sharp || mat_seam || part_seam || uv_seam
            };

            if is_feature {
                for &vi in &[u, v] {
                    let n = v_norms[vi];
                    let proj = e_dir - n * n.dot(e_dir);
                    if proj.len_sq() > 1e-12 {
                        let d = proj.norm();
                        // Align sign with existing accumulated feature tangent (4-RoSy mod 90°)
                        let acc = if locked_cnt[vi] == 0 {
                            d
                        } else {
                            let ref_d = locked_dir[vi].norm();
                            let ref_p = n.cross(ref_d);
                            best_rosy4_rep(d, ref_d, ref_p)
                        };
                        locked_dir[vi] = locked_dir[vi] + acc;
                        locked_cnt[vi] += 1;
                    }
                }
            }

            // Taubin directional curvature estimate at endpoints
            for &(vi, vj) in &[(u, v), (v, u)] {
                let n = v_norms[vi];
                let ev = mesh.verts[vj] - mesh.verts[vi];
                let kappa = 2.0 * n.dot(ev) / e_len2;
                let t_proj = ev - n * n.dot(ev);
                if t_proj.len_sq() > 1e-14 {
                    let td = t_proj.norm();
                    let cx = td.dot(basis_t1[vi]);
                    let cy = td.dot(basis_t2[vi]);
                    let w = kappa.abs();
                    curv_m[vi][0] += w * cx * cx;
                    curv_m[vi][1] += w * cx * cy;
                    curv_m[vi][2] += w * cy * cy;
                }
            }
        }
        idx = j;
    }

    // 3) Initialize cross-field direction `u_dir[v]` in tangent plane
    let mut u_dir = Vec::with_capacity(nv);
    let mut is_locked = vec![false; nv];
    for vi in 0..nv {
        let n = v_norms[vi];
        if locked_cnt[vi] > 0 {
            let p = locked_dir[vi] - n * n.dot(locked_dir[vi]);
            if p.len_sq() > 1e-12 {
                u_dir.push(p.norm());
                is_locked[vi] = true;
                continue;
            }
        }
        // Principal eigenvector of 2x2 symmetric curvature tensor [a, b; b, c]
        let [a, b, c] = curv_m[vi];
        let diff = a - c;
        let disc = (diff * diff + 4.0 * b * b).sqrt();
        let dir = if disc > 1e-10 {
            let theta = 0.5 * (2.0 * b).atan2(diff);
            (basis_t1[vi] * theta.cos() + basis_t2[vi] * theta.sin()).norm()
        } else {
            basis_t1[vi]
        };
        u_dir.push(dir);
    }

    // 4) 8 iterations of parallel-transport 4-RoSy field smoothing (Instant Meshes style)
    let mut next_u = u_dir.clone();
    for _ in 0..8 {
        for vi in 0..nv {
            if is_locked[vi] || v_nbrs[vi].is_empty() {
                continue;
            }
            let n = v_norms[vi];
            let cur_u = u_dir[vi];
            let cur_v = n.cross(cur_u);
            let mut sum = cur_u * 0.5;
            for &nb in &v_nbrs[vi] {
                let nb_proj = u_dir[nb] - n * n.dot(u_dir[nb]);
                if nb_proj.len_sq() > 1e-12 {
                    let d = nb_proj.norm();
                    let w = if is_locked[nb] { 2.0 } else { 1.0 };
                    sum = sum + best_rosy4_rep(d, cur_u, cur_v) * w;
                }
            }
            let proj = sum - n * n.dot(sum);
            if proj.len_sq() > 1e-12 {
                next_u[vi] = proj.norm();
            }
        }
        std::mem::swap(&mut u_dir, &mut next_u);
    }

    u_dir
        .into_iter()
        .enumerate()
        .map(|(vi, u)| {
            let v = v_norms[vi].cross(u).norm();
            (u, v)
        })
        .collect()
}

#[inline]
fn best_rosy4_rep(d: Vec3, ref_u: Vec3, ref_v: Vec3) -> Vec3 {
    let du = d.dot(ref_u);
    let dv = d.dot(ref_v);
    if du.abs() >= dv.abs() {
        if du >= 0.0 { d } else { d * -1.0 }
    } else {
        // Rotate d by ±90° in tangent plane around `ref_u x ref_v` so it aligns with `ref_u`
        let n = ref_u.cross(ref_v);
        let rot90 = n.cross(d);
        if rot90.dot(ref_u) >= 0.0 { rot90 } else { rot90 * -1.0 }
    }
}

fn is_uv_seam_edge(mesh: &Mesh, t0: usize, t1: usize, u: usize, v: usize) -> bool {
    let tri0 = mesh.tris[t0];
    let tri1 = mesh.tris[t1];
    let p0u = tri0.iter().position(|&x| x == u);
    let p0v = tri0.iter().position(|&x| x == v);
    let p1u = tri1.iter().position(|&x| x == u);
    let p1v = tri1.iter().position(|&x| x == v);
    match (p0u, p0v, p1u, p1v) {
        (Some(iu0), Some(iv0), Some(iu1), Some(iv1)) => {
            uv_dist_sq(mesh.uvs[t0][iu0], mesh.uvs[t1][iu1]) > 1e-8
                || uv_dist_sq(mesh.uvs[t0][iv0], mesh.uvs[t1][iv1]) > 1e-8
        }
        _ => true,
    }
}

/// Align interior triangle edges with the 4-RoSy cross-field via fold-guarded edge flips and
/// BVH-projected tangential vertex relaxation (preserves creases, boundaries, UVs, materials, parts).
fn retopo_align_triangles(
    mesh: &mut Mesh,
    ref_bvh: &TriBvh,
    cross_field: &[(Vec3, Vec3)],
    crease_deg: f64,
    preserve_uvs: bool,
) {
    let nv = mesh.verts.len();
    let nf = mesh.tris.len();
    if nv < 4 || nf < 2 {
        return;
    }
    let has_uvs = preserve_uvs && mesh.has_uvs();
    let has_mats = mesh.has_materials();
    let has_parts = mesh.has_parts();
    let cos_crease = crease_deg.clamp(5.0, 89.0).to_radians().cos();

    // Measure how diagonal an edge is relative to the 4-RoSy cross-field:
    // 0.0 = perfectly aligned to 0°/90° cross axes, 1.0 = 45° diagonal (ideal quad diagonal!).
    let edge_diag_score = |verts: &[Vec3], u: usize, v: usize| -> f64 {
        let e = verts[v] - verts[u];
        let l = e.len();
        if l < 1e-12 {
            return 0.0;
        }
        let d = e / l;
        let (fu0, fv0) = cross_field[u];
        let (fu1, fv1) = cross_field[v];
        let a0 = d.dot(fu0).abs().max(d.dot(fv0).abs());
        let a1 = d.dot(fu1).abs().max(d.dot(fv1).abs());
        let align = 0.5 * (a0 + a1);
        ((1.0 - align) / (1.0 - std::f64::consts::FRAC_1_SQRT_2)).clamp(0.0, 1.0)
    };

    for _pass in 0..3 {
        // 1) Collect interior manifold edges + vertex valences
        let mut val = vec![0i32; nv];
        let mut edge_map = fx_map::<u64, (usize, usize)>(nf * 3);
        let mut edge_cnt = fx_map::<u64, u32>(nf * 3);
        for (ti, &t) in mesh.tris.iter().enumerate() {
            for k in 0..3 {
                let u = t[k];
                let v = t[(k + 1) % 3];
                let key = edge_key_u64(u, v);
                let c = edge_cnt.entry(key).or_insert(0);
                *c += 1;
                if *c == 1 {
                    val[u] += 1;
                    val[v] += 1;
                    edge_map.insert(key, (ti, usize::MAX));
                } else if *c == 2 {
                    if let Some(e) = edge_map.get_mut(&key) {
                        e.1 = ti;
                    }
                }
            }
        }

        // Identify locked vertices (boundaries, creases, seams) for tangential relaxation
        let mut locked_v = vec![false; nv];
        let mut cand_flips: Vec<(usize, usize, usize, usize)> = Vec::new();
        for (&key, &(t0, t1)) in &edge_map {
            let u = (key >> 32) as usize;
            let v = (key & 0xFFFF_FFFF) as usize;
            if edge_cnt.get(&key).copied().unwrap_or(0) != 2 || t1 == usize::MAX || t0 == t1 {
                locked_v[u] = true;
                locked_v[v] = true;
                continue;
            }
            if (has_mats && mesh.tri_mat[t0] != mesh.tri_mat[t1])
                || (has_parts && mesh.tri_part[t0] != mesh.tri_part[t1])
                || (has_uvs && is_uv_seam_edge(mesh, t0, t1, u, v))
            {
                locked_v[u] = true;
                locked_v[v] = true;
                continue;
            }
            let n0 = tri_unit_normal(&mesh.verts, mesh.tris[t0]);
            let n1 = tri_unit_normal(&mesh.verts, mesh.tris[t1]);
            if n0.dot(n1) < cos_crease {
                locked_v[u] = true;
                locked_v[v] = true;
                continue;
            }
            cand_flips.push((t0, t1, u, v));
        }

        // 2) Fold-guarded field-aligned & valence-improving edge flips
        let mut tri_touched = vec![false; nf];
        for (t0, t1, u, v) in cand_flips {
            if tri_touched[t0] || tri_touched[t1] {
                continue;
            }
            let tri0 = mesh.tris[t0];
            let tri1 = mesh.tris[t1];
            let Some((ka, kb, kc)) = find_directed_edge(tri0, u, v) else { continue };
            let a = tri0[ka];
            let b = tri0[kb];
            let c = tri0[kc];
            let Some((kb1, ka1, kd)) = find_exact_directed_edge(tri1, b, a) else { continue };
            let d = tri1[kd];
            if c == d || edge_cnt.contains_key(&edge_key_u64(c, d)) {
                continue;
            }

            // Old vs new triangles: old = (a,b,c) + (b,a,d), new = (c,a,d) + (d,b,c)
            let n_old0 = (mesh.verts[b] - mesh.verts[a]).cross(mesh.verts[c] - mesh.verts[a]);
            let n_old1 = (mesh.verts[a] - mesh.verts[b]).cross(mesh.verts[d] - mesh.verts[b]);
            let n_avg = n_old0 + n_old1;
            let n_avg_l = n_avg.len();
            if n_avg_l < 1e-12 {
                continue;
            }
            let n_ref = n_avg / n_avg_l;

            let n_new0 = (mesh.verts[a] - mesh.verts[c]).cross(mesh.verts[d] - mesh.verts[c]);
            let n_new1 = (mesh.verts[b] - mesh.verts[d]).cross(mesh.verts[c] - mesh.verts[d]);
            let l_new0 = n_new0.len();
            let l_new1 = n_new1.len();
            if l_new0 < 1e-12 || l_new1 < 1e-12 {
                continue;
            }
            let un0 = n_new0 / l_new0;
            let un1 = n_new1 / l_new1;
            if un0.dot(n_ref) < 0.70 || un1.dot(n_ref) < 0.70 || un0.dot(un1) < cos_crease {
                continue;
            }

            // Combined score: prefer flipping when the new diagonal (c, d) is MORE diagonal to the
            // cross-field (so surrounding edges stay 0°/90°!) or improves valence regularity!
            let val_old = (val[a] - 6).pow(2) + (val[b] - 6).pow(2) + (val[c] - 6).pow(2) + (val[d] - 6).pow(2);
            let val_new = (val[a] - 7).pow(2) + (val[b] - 7).pow(2) + (val[c] - 5).pow(2) + (val[d] - 5).pow(2);
            let diag_old = edge_diag_score(&mesh.verts, a, b);
            let diag_new = edge_diag_score(&mesh.verts, c, d);

            let gain = (diag_new - diag_old) * 2.0 + (val_old - val_new) as f64 * 0.25;
            if gain > 0.12 {
                let uv_a = if has_uvs { mesh.uvs[t0][ka] } else { Vec2::ZERO };
                let uv_b = if has_uvs { mesh.uvs[t0][kb] } else { Vec2::ZERO };
                let uv_c = if has_uvs { mesh.uvs[t0][kc] } else { Vec2::ZERO };
                let uv_d = if has_uvs { mesh.uvs[t1][kd] } else { Vec2::ZERO };
                let _ = (ka1, kb1);

                mesh.tris[t0] = [c, a, d];
                mesh.tris[t1] = [d, b, c];
                if has_uvs {
                    mesh.uvs[t0] = [uv_c, uv_a, uv_d];
                    mesh.uvs[t1] = [uv_d, uv_b, uv_c];
                }
                val[a] -= 1;
                val[b] -= 1;
                val[c] += 1;
                val[d] += 1;
                edge_cnt.insert(edge_key_u64(c, d), 2);
                tri_touched[t0] = true;
                tri_touched[t1] = true;
            }
        }

        // 3) Tangential vertex relaxation + exact BVH re-projection on unconstrained interior vertices
        let mut nbr_sum = vec![Vec3::ZERO; nv];
        let mut nbr_cnt = vec![0u32; nv];
        let mut v_tris: Vec<Vec<usize>> = vec![Vec::new(); nv];
        for (ti, &t) in mesh.tris.iter().enumerate() {
            for k in 0..3 {
                let u = t[k];
                let v = t[(k + 1) % 3];
                nbr_sum[u] = nbr_sum[u] + mesh.verts[v];
                nbr_cnt[u] += 1;
                v_tris[u].push(ti);
            }
        }
        let old_verts = mesh.verts.clone();
        for vi in 0..nv {
            if locked_v[vi] || nbr_cnt[vi] < 3 {
                continue;
            }
            let avg = nbr_sum[vi] / (nbr_cnt[vi] as f64);
            let target = old_verts[vi] + (avg - old_verts[vi]) * 0.25;
            let cand = ref_bvh
                .closest_point(target)
                .map(|(q, _, _, _)| q)
                .unwrap_or(target);
            // Foldover guard against incident triangles
            let mut ok = true;
            for &ti in &v_tris[vi] {
                let t = mesh.tris[ti];
                let n_old = (mesh.verts[t[1]] - mesh.verts[t[0]]).cross(mesh.verts[t[2]] - mesh.verts[t[0]]);
                let lo = n_old.len();
                let p0 = if t[0] == vi { cand } else { mesh.verts[t[0]] };
                let p1 = if t[1] == vi { cand } else { mesh.verts[t[1]] };
                let p2 = if t[2] == vi { cand } else { mesh.verts[t[2]] };
                let n_new = (p1 - p0).cross(p2 - p0);
                let ln = n_new.len();
                if ln < 1e-12 || n_new.dot(n_old) <= 0.45 * lo * ln {
                    ok = false;
                    break;
                }
            }
            if ok {
                mesh.verts[vi] = cand;
            }
        }
    }
}

#[inline]
fn tri_unit_normal(verts: &[Vec3], t: [usize; 3]) -> Vec3 {
    let n = (verts[t[1]] - verts[t[0]]).cross(verts[t[2]] - verts[t[0]]);
    let l = n.len();
    if l > 1e-14 { n / l } else { Vec3::new(0.0, 0.0, 1.0) }
}

/// Surface-projected midpoint quad subdivision: splits every quad into 4 quads and every residual
/// triangle into 3 quads, producing a strictly manifold `100%` all-quad mesh while keeping
/// `mesh.tris` populated with the 2 diagonal triangles per quad for glTF/BVH/physics parity.
fn subdivide_to_all_quads(mesh: &mut Mesh, ref_bvh: &TriBvh, qr: &QuadReport) -> QuadReport {
    let has_uvs = mesh.has_uvs();
    let has_colors = mesh.has_colors();
    let has_mats = mesh.has_materials();
    let has_parts = mesh.has_parts();

    let mut new_verts = mesh.verts.clone();
    let mut new_colors = mesh.colors.clone();
    let mut edge_mid = fx_map::<u64, usize>(mesh.tris.len() * 2);

    let mut get_edge_mid = |u: usize, v: usize, verts: &mut Vec<Vec3>, colors: &mut Vec<[f32; 4]>| -> usize {
        let key = edge_key_u64(u, v);
        if let Some(&idx) = edge_mid.get(&key) {
            return idx;
        }
        let mid_raw = (verts[u] + verts[v]) * 0.5;
        let mid_p = ref_bvh
            .closest_point(mid_raw)
            .map(|(q, _, _, _)| mid_raw + (q - mid_raw) * 0.5)
            .unwrap_or(mid_raw);
        let idx = verts.len();
        verts.push(mid_p);
        if has_colors {
            let c0 = colors[u];
            let c1 = colors[v];
            colors.push([
                0.5 * (c0[0] + c1[0]),
                0.5 * (c0[1] + c1[1]),
                0.5 * (c0[2] + c1[2]),
                0.5 * (c0[3] + c1[3]),
            ]);
        }
        edge_mid.insert(key, idx);
        idx
    };

    let mut out_tris: Vec<[usize; 3]> = Vec::with_capacity(qr.quads.len() * 8 + qr.residual_tris.len() * 6);
    let mut out_uvs: Vec<[Vec2; 3]> = if has_uvs { Vec::with_capacity(out_tris.capacity()) } else { Vec::new() };
    let mut out_mats: Vec<u16> = if has_mats { Vec::with_capacity(out_tris.capacity()) } else { Vec::new() };
    let mut out_parts: Vec<u16> = if has_parts { Vec::with_capacity(out_tris.capacity()) } else { Vec::new() };
    let mut out_quads: Vec<QuadFace> = Vec::with_capacity(qr.quads.len() * 4 + qr.residual_tris.len() * 3);

    let mut emit_quad = |qv: [usize; 4], quv: [Vec2; 4], mat: Option<u16>, part: Option<u16>| {
        let t0_idx = out_tris.len();
        let t1_idx = t0_idx + 1;
        out_tris.push([qv[0], qv[1], qv[2]]);
        out_tris.push([qv[0], qv[2], qv[3]]);
        if has_uvs {
            out_uvs.push([quv[0], quv[1], quv[2]]);
            out_uvs.push([quv[0], quv[2], quv[3]]);
        }
        if has_mats {
            let m = mat.unwrap_or(0);
            out_mats.push(m);
            out_mats.push(m);
        }
        if has_parts {
            let p = part.unwrap_or(0);
            out_parts.push(p);
            out_parts.push(p);
        }
        out_quads.push(QuadFace {
            verts: qv,
            src_tris: [t0_idx, t1_idx],
            uv_corners: [(t0_idx, 0), (t0_idx, 1), (t0_idx, 2), (t1_idx, 2)],
            mat,
            part,
        });
    };

    // Split each quad into 4 sub-quads
    for q in &qr.quads {
        let [v0, v1, v2, v3] = q.verts;
        let m01 = get_edge_mid(v0, v1, &mut new_verts, &mut new_colors);
        let m12 = get_edge_mid(v1, v2, &mut new_verts, &mut new_colors);
        let m23 = get_edge_mid(v2, v3, &mut new_verts, &mut new_colors);
        let m30 = get_edge_mid(v3, v0, &mut new_verts, &mut new_colors);
        let c_raw = (new_verts[v0] + new_verts[v1] + new_verts[v2] + new_verts[v3]) * 0.25;
        let c_p = ref_bvh
            .closest_point(c_raw)
            .map(|(pt, _, _, _)| c_raw + (pt - c_raw) * 0.5)
            .unwrap_or(c_raw);
        let vc = new_verts.len();
        new_verts.push(c_p);
        if has_colors {
            let mut col = [0.0f32; 4];
            for &vi in &[v0, v1, v2, v3] {
                for k in 0..4 { col[k] += new_colors[vi][k] * 0.25; }
            }
            new_colors.push(col);
        }

        let uvs = if has_uvs {
            [
                mesh.uvs[q.uv_corners[0].0][q.uv_corners[0].1 as usize],
                mesh.uvs[q.uv_corners[1].0][q.uv_corners[1].1 as usize],
                mesh.uvs[q.uv_corners[2].0][q.uv_corners[2].1 as usize],
                mesh.uvs[q.uv_corners[3].0][q.uv_corners[3].1 as usize],
            ]
        } else {
            [Vec2::ZERO; 4]
        };
        let uv_mid = |a: Vec2, b: Vec2| Vec2::new(0.5 * (a.x + b.x), 0.5 * (a.y + b.y));
        let u01 = uv_mid(uvs[0], uvs[1]);
        let u12 = uv_mid(uvs[1], uvs[2]);
        let u23 = uv_mid(uvs[2], uvs[3]);
        let u30 = uv_mid(uvs[3], uvs[0]);
        let uc = Vec2::new(
            0.25 * (uvs[0].x + uvs[1].x + uvs[2].x + uvs[3].x),
            0.25 * (uvs[0].y + uvs[1].y + uvs[2].y + uvs[3].y),
        );

        emit_quad([v0, m01, vc, m30], [uvs[0], u01, uc, u30], q.mat, q.part);
        emit_quad([m01, v1, m12, vc], [u01, uvs[1], u12, uc], q.mat, q.part);
        emit_quad([vc, m12, v2, m23], [uc, u12, uvs[2], u23], q.mat, q.part);
        emit_quad([m30, vc, m23, v3], [u30, uc, u23, uvs[3]], q.mat, q.part);
    }

    // Split each residual triangle into 3 sub-quads
    for &ti in &qr.residual_tris {
        let [v0, v1, v2] = mesh.tris[ti];
        let m01 = get_edge_mid(v0, v1, &mut new_verts, &mut new_colors);
        let m12 = get_edge_mid(v1, v2, &mut new_verts, &mut new_colors);
        let m20 = get_edge_mid(v2, v0, &mut new_verts, &mut new_colors);
        let c_raw = (new_verts[v0] + new_verts[v1] + new_verts[v2]) * (1.0 / 3.0);
        let c_p = ref_bvh
            .closest_point(c_raw)
            .map(|(pt, _, _, _)| c_raw + (pt - c_raw) * 0.5)
            .unwrap_or(c_raw);
        let vc = new_verts.len();
        new_verts.push(c_p);
        if has_colors {
            let mut col = [0.0f32; 4];
            for &vi in &[v0, v1, v2] {
                for k in 0..4 { col[k] += new_colors[vi][k] / 3.0; }
            }
            new_colors.push(col);
        }
        let uvs = if has_uvs { mesh.uvs[ti] } else { [Vec2::ZERO; 3] };
        let uv_mid = |a: Vec2, b: Vec2| Vec2::new(0.5 * (a.x + b.x), 0.5 * (a.y + b.y));
        let u01 = uv_mid(uvs[0], uvs[1]);
        let u12 = uv_mid(uvs[1], uvs[2]);
        let u20 = uv_mid(uvs[2], uvs[0]);
        let uc = Vec2::new(
            (uvs[0].x + uvs[1].x + uvs[2].x) / 3.0,
            (uvs[0].y + uvs[1].y + uvs[2].y) / 3.0,
        );
        let mat = if has_mats { Some(mesh.tri_mat[ti]) } else { None };
        let part = if has_parts { Some(mesh.tri_part[ti]) } else { None };

        emit_quad([v0, m01, vc, m20], [uvs[0], u01, uc, u20], mat, part);
        emit_quad([m01, v1, m12, vc], [u01, uvs[1], u12, uc], mat, part);
        emit_quad([m20, vc, m12, v2], [u20, uc, u12, uvs[2]], mat, part);
    }

    mesh.verts = new_verts;
    mesh.tris = out_tris;
    if has_uvs { mesh.uvs = out_uvs; }
    if has_colors { mesh.colors = new_colors; }
    if has_mats { mesh.tri_mat = out_mats; }
    if has_parts { mesh.tri_part = out_parts; }

    // Compute exact quad quality metrics on the 100% all-quad result
    let mut angle_dev_sum = 0.0_f64;
    let mut angle_outliers = 0usize;
    let mut dih_sum = 0.0_f64;
    for q in &out_quads {
        let pts = [mesh.verts[q.verts[0]], mesh.verts[q.verts[1]], mesh.verts[q.verts[2]], mesh.verts[q.verts[3]]];
        for k in 0..4 {
            let u = pts[(k + 1) & 3] - pts[k];
            let v = pts[(k + 3) & 3] - pts[k];
            let lu = u.len();
            let lv = v.len();
            if lu > 1e-12 && lv > 1e-12 {
                let ang = (u.dot(v) / (lu * lv)).clamp(-1.0, 1.0).acos().to_degrees();
                angle_dev_sum += (ang - 90.0).abs();
                if ang < 30.0 || ang > 150.0 {
                    angle_outliers += 1;
                }
            }
        }
        let n0 = tri_unit_normal(&mesh.verts, mesh.tris[q.src_tris[0]]);
        let n1 = tri_unit_normal(&mesh.verts, mesh.tris[q.src_tris[1]]);
        dih_sum += n0.dot(n1).clamp(-1.0, 1.0).acos().to_degrees();
    }

    let q_cnt = out_quads.len();
    let nm = count_polygon_non_manifold(&out_quads, &[], &mesh.tris);
    QuadReport {
        quads: out_quads,
        residual_tris: Vec::new(),
        source_tris: mesh.tris.len(),
        quad_tri_ratio: if q_cnt > 0 { 1.0 } else { 0.0 },
        quad_face_ratio: if q_cnt > 0 { 1.0 } else { 0.0 },
        mean_angle_dev_deg: if q_cnt > 0 { angle_dev_sum / (4 * q_cnt) as f64 } else { 0.0 },
        angle_outliers_pct: if q_cnt > 0 { 100.0 * angle_outliers as f64 / (4 * q_cnt) as f64 } else { 0.0 },
        mean_dihedral_deg: if q_cnt > 0 { dih_sum / q_cnt as f64 } else { 0.0 },
        non_manifold_edges: nm,
    }
}
