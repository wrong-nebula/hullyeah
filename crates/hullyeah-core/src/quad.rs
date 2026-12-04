//! Pure-Rust triangle-to-quad-dominant pairing (`quadrify()`), inspired by Kiln Appendix B.1 /
//! QuadLink geometric dual-edge matching with zero-allocation subcubic augmenting-path optimization.
//!
//! Pairs adjacent manifold triangles sharing an interior edge into strictly convex, consistently
//! wound quadrilaterals respecting dihedral angle, interior corner angle (`[25°, 155°]`),
//! material boundaries, part boundaries, and UV chart seams.

use crate::math::Vec2;
use crate::mesh::Mesh;

const NONE: usize = usize::MAX;

#[inline]
fn uv_dist_sq(a: Vec2, b: Vec2) -> f64 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    dx * dx + dy * dy
}

/// Configurable quality thresholds for triangle-to-quad pairing.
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
}

impl Default for QuadOptions {
    fn default() -> Self {
        Self {
            max_angle_deg: 30.0,
            min_corner_deg: 25.0,
            max_corner_deg: 155.0,
            preserve_uvs: true,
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

    let distortion = 1.6 * angle_pen + 1.2 * dih_pen + 0.6 * sym_pen + 0.4 * diag_pen + 0.2 * aspect_pen;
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
