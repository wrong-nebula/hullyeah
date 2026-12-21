//! Direct 2D O-Grid & Structured Cartesian Quad Paving for Holed CAD Planar Faces:
//! - Detects planar B-Rep / auto-inferred patches (`AnalyticSurface::Plane`) containing `H >= 1`
//!   interior bore/cutout loops.
//! - Synchronizes outer sharp-crease subdivisions globally across adjacent planar walls (turning
//!   rectangular box walls directly into structured `k x 1` quad strips with zero T-junctions).
//! - Paves single-hole rectangular caps with a pure `M x R` Polar O-Grid (`0` interior irregular
//!   vertices, `S_l = 1.000`), and multi-hole / general caps with concentric valence-4 O-Grid bore
//!   collars + an axis-aligned Cartesian quad core + even-parity 2D CDT pocket pairing & 5-quad
//!   radial pillowing (`100%` pure convex quads, `0` residual triangles, `0` self-intersections).

use crate::math::Vec3;
use crate::mesh::{ortho_ref_dir, AnalyticSurface, Mesh, SurfaceRef};
use crate::parallel::fx_map;
use std::collections::VecDeque;

const NONE: usize = usize::MAX;

#[inline]
pub(crate) fn edge_key_u64(u: usize, v: usize) -> u64 {
    let (lo, hi) = if u < v {
        (u as u64, v as u64)
    } else {
        (v as u64, u as u64)
    };
    (lo << 32) | hi
}

#[inline]
pub(crate) fn dir_edge_u64(u: usize, v: usize) -> u64 {
    ((u as u64) << 32) | (v as u64)
}

#[inline]
fn sub2(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
fn add2(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline]
fn mul2(a: [f64; 2], s: f64) -> [f64; 2] {
    [a[0] * s, a[1] * s]
}

#[inline]
fn dot2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

#[inline]
fn cross2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

#[inline]
fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    cross2(sub2(b, a), sub2(c, a))
}

#[inline]
fn dist_sq2(a: [f64; 2], b: [f64; 2]) -> f64 {
    let d = sub2(b, a);
    dot2(d, d)
}

#[inline]
fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    dist_sq2(a, b).sqrt()
}

#[inline]
fn norm2(v: [f64; 2]) -> [f64; 2] {
    let l = dot2(v, v).sqrt();
    if l > 1e-14 {
        [v[0] / l, v[1] / l]
    } else {
        [0.0, 0.0]
    }
}

pub(crate) fn signed_poly_area_2d(pts: &[[f64; 2]]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let mut s = 0.0_f64;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        s += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * s
}

fn point_in_poly_2d(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut j = n - 1;
    for i in 0..n {
        let pi = poly[i];
        let pj = poly[j];
        if (pi[1] > p[1]) != (pj[1] > p[1]) {
            let x_int = (pj[0] - pi[0]) * (p[1] - pi[1]) / (pj[1] - pi[1]) + pi[0];
            if p[0] < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

fn pt_seg_dist_sq_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let ab = sub2(b, a);
    let l2 = dot2(ab, ab);
    if l2 <= 1e-20 {
        return dist_sq2(p, a);
    }
    let t = (dot2(sub2(p, a), ab) / l2).clamp(0.0, 1.0);
    dist_sq2(p, add2(a, mul2(ab, t)))
}

fn segs_properly_intersect_2d(a0: [f64; 2], a1: [f64; 2], b0: [f64; 2], b1: [f64; 2]) -> bool {
    let o1 = orient2d(a0, a1, b0);
    let o2 = orient2d(a0, a1, b1);
    let o3 = orient2d(b0, b1, a0);
    let o4 = orient2d(b0, b1, a1);
    let eps = 1e-11;
    ((o1 > eps && o2 < -eps) || (o1 < -eps && o2 > eps))
        && ((o3 > eps && o4 < -eps) || (o3 < -eps && o4 > eps))
}

fn seg_seg_dist_2d(a0: [f64; 2], a1: [f64; 2], b0: [f64; 2], b1: [f64; 2]) -> f64 {
    if segs_properly_intersect_2d(a0, a1, b0, b1) {
        return 0.0;
    }
    pt_seg_dist_sq_2d(a0, b0, b1)
        .min(pt_seg_dist_sq_2d(a1, b0, b1))
        .min(pt_seg_dist_sq_2d(b0, a0, a1))
        .min(pt_seg_dist_sq_2d(b1, a0, a1))
        .sqrt()
}

fn loop_min_dist_2d(loop_a: &[[f64; 2]], loop_b: &[[f64; 2]]) -> f64 {
    let mut best = f64::INFINITY;
    let na = loop_a.len();
    let nb = loop_b.len();
    for i in 0..na {
        let a0 = loop_a[i];
        let a1 = loop_a[(i + 1) % na];
        for j in 0..nb {
            let d = seg_seg_dist_2d(a0, a1, loop_b[j], loop_b[(j + 1) % nb]);
            if d < best {
                best = d;
            }
        }
    }
    best
}

#[inline]
fn quad_is_strictly_convex_2d(pts: &[[f64; 2]], q: [usize; 4], min_deg: f64, max_deg: f64) -> bool {
    let cos_max = min_deg.to_radians().cos();
    let cos_min = max_deg.to_radians().cos();
    let p = [pts[q[0]], pts[q[1]], pts[q[2]], pts[q[3]]];
    for k in 0..4 {
        let prev = p[(k + 3) & 3];
        let curr = p[k];
        let next = p[(k + 1) & 3];
        let e_next = sub2(next, curr);
        let e_prev = sub2(prev, curr);
        let ln = dot2(e_next, e_next).sqrt();
        let lp = dot2(e_prev, e_prev).sqrt();
        if ln <= 1e-11 || lp <= 1e-11 {
            return false;
        }
        // CCW interior corner: `cross2(e_next, e_prev) > 0`
        let cr = cross2(e_next, e_prev);
        if cr <= 1e-11 * ln * lp {
            return false;
        }
        let cos_a = (dot2(e_next, e_prev) / (ln * lp)).clamp(-1.0, 1.0);
        if cos_a > cos_max || cos_a < cos_min {
            return false;
        }
    }
    true
}

#[inline]
fn quad_scaled_jacobian_2d(pts: &[[f64; 2]], q: [usize; 4]) -> f64 {
    let p = [pts[q[0]], pts[q[1]], pts[q[2]], pts[q[3]]];
    let mut min_sj = 1.0_f64;
    for k in 0..4 {
        let prev = p[(k + 3) & 3];
        let curr = p[k];
        let next = p[(k + 1) & 3];
        let e_next = sub2(next, curr);
        let e_prev = sub2(prev, curr);
        let ln = dot2(e_next, e_next).sqrt();
        let lp = dot2(e_prev, e_prev).sqrt();
        if ln <= 1e-12 || lp <= 1e-12 {
            return -1.0;
        }
        let sj = (cross2(e_next, e_prev) / (ln * lp)).clamp(-1.0, 1.0);
        if sj < min_sj {
            min_sj = sj;
        }
    }
    min_sj
}

#[inline]
fn tri_unit_normal(verts: &[Vec3], t: [usize; 3]) -> Vec3 {
    let n = (verts[t[1]] - verts[t[0]]).cross(verts[t[2]] - verts[t[0]]);
    let l = n.len();
    if l > 1e-14 {
        n / l
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    }
}

fn surfaces_compatible_plane(
    surfs: &[AnalyticSurface],
    a: Option<SurfaceRef>,
    b: Option<SurfaceRef>,
    diag: f64,
) -> bool {
    match (a, b) {
        (Some(sa), Some(sb)) if sa.id == sb.id => sa.same_sense == sb.same_sense,
        (Some(sa), Some(sb)) => match (surfs.get(sa.id as usize), surfs.get(sb.id as usize)) {
            (
                Some(AnalyticSurface::Plane {
                    origin: oa,
                    normal: na,
                    ..
                }),
                Some(AnalyticSurface::Plane {
                    origin: ob,
                    normal: nb,
                    ..
                }),
            ) => {
                let da = if sa.same_sense { *na } else { -*na };
                let db = if sb.same_sense { *nb } else { -*nb };
                da.dot(db) > 0.9995 && (*ob - *oa).dot(da).abs() < 1e-4 * diag.max(1.0)
            }
            (
                Some(AnalyticSurface::Cylinder {
                    origin: oa,
                    axis: aa,
                    radius: ra,
                    ..
                }),
                Some(AnalyticSurface::Cylinder {
                    origin: ob,
                    axis: ab,
                    radius: rb,
                    ..
                }),
            ) => {
                let ua = aa.norm();
                let ub = ab.norm();
                let d = *ob - *oa;
                let perp = (d - ua * d.dot(ua)).len();
                sa.same_sense == sb.same_sense
                    && ua.dot(ub).abs() > 0.9995
                    && (ra - rb).abs() <= 1e-4 * diag
                    && perp <= 1e-4 * diag
            }
            (
                Some(AnalyticSurface::Sphere {
                    center: ca,
                    radius: ra,
                    ..
                }),
                Some(AnalyticSurface::Sphere {
                    center: cb,
                    radius: rb,
                    ..
                }),
            ) => {
                sa.same_sense == sb.same_sense
                    && (ra - rb).abs() <= 1e-4 * diag
                    && (*cb - *ca).len() <= 1e-4 * diag
            }
            (
                Some(AnalyticSurface::Cone {
                    origin: oa,
                    axis: aa,
                    base_radius: bra,
                    semi_angle: ang_a,
                    ..
                }),
                Some(AnalyticSurface::Cone {
                    origin: ob,
                    axis: ab,
                    base_radius: brb,
                    semi_angle: ang_b,
                    ..
                }),
            ) => {
                let ua = aa.norm();
                let ub = ab.norm();
                let apex_a = *oa - ua * (*bra / ang_a.tan());
                let apex_b = *ob - ub * (*brb / ang_b.tan());
                sa.same_sense == sb.same_sense
                    && ua.dot(ub) > 0.9995
                    && (ang_a - ang_b).abs() <= 1e-4
                    && (apex_b - apex_a).len() <= 1e-4 * diag
            }
            (
                Some(AnalyticSurface::Torus {
                    center: ca,
                    axis: aa,
                    major_radius: mja,
                    minor_radius: mna,
                    ..
                }),
                Some(AnalyticSurface::Torus {
                    center: cb,
                    axis: ab,
                    major_radius: mjb,
                    minor_radius: mnb,
                    ..
                }),
            ) => {
                sa.same_sense == sb.same_sense
                    && aa.norm().dot(ab.norm()).abs() > 0.9995
                    && (*cb - *ca).len() <= 1e-4 * diag
                    && (mja - mjb).abs() <= 1e-4 * diag
                    && (mna - mnb).abs() <= 1e-4 * diag
            }
            _ => false,
        },
        _ => false,
    }
}

#[derive(Clone)]
pub(crate) struct PlanarCapSpec {
    pub(crate) patch_id: usize,
    origin: Vec3,
    e_u: Vec3,
    e_v: Vec3,
    chiral_sign: f64,
    surf_ref: Option<SurfaceRef>,
    mat: Option<u16>,
    part: Option<u16>,
    outer_vids: Vec<usize>,
    pub(crate) hole_vids: Vec<Vec<usize>>,
    pub(crate) polar_single_hole_m: Option<usize>,
    h_ideal: f64,
}

/// Trace simple vertex-disjoint directed boundary loops of a triangle subset `tri_idxs`.
pub(crate) fn extract_patch_boundary_loops(
    tris: &[[usize; 3]],
    tri_idxs: &[usize],
) -> Option<Vec<Vec<usize>>> {
    let mut undirected_cnt = fx_map::<u64, u32>(tri_idxs.len() * 2);
    for &ti in tri_idxs {
        let t = tris[ti];
        for k in 0..3 {
            *undirected_cnt
                .entry(edge_key_u64(t[k], t[(k + 1) % 3]))
                .or_insert(0) += 1;
        }
    }
    let mut next_v = fx_map::<usize, usize>(tri_idxs.len());
    let mut in_deg = fx_map::<usize, u32>(tri_idxs.len());
    let mut bdy_edges = 0usize;
    for &ti in tri_idxs {
        let t = tris[ti];
        for k in 0..3 {
            let u = t[k];
            let v = t[(k + 1) % 3];
            let cnt = undirected_cnt.get(&edge_key_u64(u, v)).copied().unwrap_or(0);
            if cnt > 2 {
                return None;
            }
            if cnt == 1 {
                if next_v.insert(u, v).is_some() {
                    return None; // out-degree > 1 (pinch vertex)
                }
                *in_deg.entry(v).or_insert(0) += 1;
                bdy_edges += 1;
            }
        }
    }
    if bdy_edges == 0 {
        return Some(Vec::new());
    }
    for (&v, &d) in &in_deg {
        if d != 1 || !next_v.contains_key(&v) {
            return None;
        }
    }
    let mut visited = fx_map::<usize, bool>(next_v.len());
    let mut starts: Vec<usize> = next_v.keys().copied().collect();
    starts.sort_unstable();
    let mut loops = Vec::new();
    for s in starts {
        if visited.contains_key(&s) {
            continue;
        }
        let mut lp = Vec::new();
        let mut cur = s;
        while !visited.contains_key(&cur) {
            visited.insert(cur, true);
            lp.push(cur);
            cur = *next_v.get(&cur)?;
        }
        if cur != s || lp.len() < 3 {
            return None;
        }
        loops.push(lp);
    }
    Some(loops)
}

/// Detect whether `outer_uv` (CCW) is an axis-aligned 4-corner rectangle `[u_min, u_max] x [v_min, v_max]`
/// (up to a 2D rotation aligning with its longest edge, which we apply to `(e_u, e_v)`!).
fn fit_rectangle_frame_2d(outer_3d: &[Vec3], origin: Vec3, n_out: Vec3, default_eu: Vec3) -> (Vec3, Vec3) {
    // Accumulate total perimeter length along each canonical undirected axis direction so
    // collinear CSG split vertices on one cap never rotate `e_u` by 90° relative to the opposite cap!
    let canon_ref = Vec3::new(0.8241, 0.5173, 0.2317);
    let mut buckets: Vec<(Vec3, f64)> = Vec::new();
    let mut perim_sum = 0.0_f64;
    for i in 0..outer_3d.len() {
        let d = outer_3d[(i + 1) % outer_3d.len()] - outer_3d[i];
        let d_proj = d - n_out * d.dot(n_out);
        let len = d_proj.len();
        if len <= 1e-9 {
            continue;
        }
        perim_sum += len;
        let mut dir = d_proj / len;
        if dir.dot(canon_ref) < 0.0 {
            dir = -dir;
        }
        if let Some(b) = buckets.iter_mut().find(|(bd, _)| bd.dot(dir) > 0.9995) {
            b.0 = (b.0 + dir * len).norm();
            b.1 += len;
        } else {
            buckets.push((dir, len));
        }
    }
    let mut best_dir = default_eu;
    if best_dir.dot(canon_ref) < 0.0 {
        best_dir = -best_dir;
    }
    let mut best_score = -1.0_f64;
    let mut best_bucket_len = 0.0_f64;
    let mut cand_dir = best_dir;
    for (dir, tot_len) in buckets {
        // Tie-break equal-perimeter axes (e.g. square plates) deterministically in 3D world space!
        let score = tot_len + 1e-4 * dir.dot(canon_ref);
        if score > best_score {
            best_score = score;
            best_bucket_len = tot_len;
            cand_dir = dir;
        }
    }
    if best_bucket_len > 0.18 * perim_sum {
        best_dir = cand_dir;
    }
    let _ = origin;
    let eu = ortho_ref_dir(n_out, Some(best_dir));
    let ev = n_out.cross(eu).norm();
    (eu, ev)
}

fn is_four_corner_rectangle(outer_uv: &[[f64; 2]], tol: f64) -> Option<([f64; 2], [f64; 2])> {
    if outer_uv.len() != 4 {
        return None;
    }
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for &p in outer_uv {
        u_min = u_min.min(p[0]);
        u_max = u_max.max(p[0]);
        v_min = v_min.min(p[1]);
        v_max = v_max.max(p[1]);
    }
    let w = u_max - u_min;
    let h = v_max - v_min;
    if w <= tol * 4.0 || h <= tol * 4.0 {
        return None;
    }
    let expected = [
        [u_min, v_min],
        [u_max, v_min],
        [u_max, v_max],
        [u_min, v_max],
    ];
    for exp in &expected {
        if !outer_uv.iter().any(|&p| dist2(p, *exp) <= tol) {
            return None;
        }
    }
    Some(([u_min, v_min], [u_max, v_max]))
}

/// Entry point called from `quadrify_retopo`: directly paves holed planar CAD faces (`H >= 1` holes)
/// with valence-4 O-grid collars + structured Cartesian quad cores, synchronizing outer crease splits
/// across adjacent box/extrusion walls and recording 100% of paved quads in `mesh.source_quads`.
pub fn pave_holed_planar_caps(
    mesh: &mut Mesh,
    surfs: &[AnalyticSurface],
    tri_surfs: &mut Vec<Option<SurfaceRef>>,
    crease_deg: f64,
    target_h: Option<f64>,
) -> bool {
    let nf = mesh.tris.len();
    if !(6..=20_000).contains(&nf) || surfs.is_empty() || tri_surfs.len() != nf {
        return false;
    }
    let diag = mesh.aabb().diagonal();
    if diag <= 1e-9 {
        return false;
    }

    let has_mats = mesh.has_materials();
    let has_parts = mesh.has_parts();
    let has_colors = mesh.has_colors();
    let cos_crease = crease_deg.clamp(5.0, 89.0).to_radians().cos();

    // 1. Build smooth same-surface triangle patches
    let mut edge_inc = fx_map::<u64, (usize, usize)>(nf * 2);
    let mut edge_cnt = fx_map::<u64, u32>(nf * 2);
    for (ti, &t) in mesh.tris.iter().enumerate() {
        for k in 0..3 {
            let key = edge_key_u64(t[k], t[(k + 1) % 3]);
            let c = edge_cnt.entry(key).or_insert(0);
            *c += 1;
            if *c == 1 {
                edge_inc.insert(key, (ti, NONE));
            } else if *c == 2 {
                if let Some(e) = edge_inc.get_mut(&key) {
                    e.1 = ti;
                }
            }
        }
    }

    let mut tri_adj: Vec<[usize; 3]> = vec![[NONE; 3]; nf];
    let mut tri_deg: Vec<u8> = vec![0; nf];
    for (&key, &(t0, t1)) in &edge_inc {
        if edge_cnt.get(&key).copied().unwrap_or(0) != 2 || t1 == NONE || t0 == t1 {
            continue;
        }
        if (has_mats && mesh.tri_mat[t0] != mesh.tri_mat[t1])
            || (has_parts && mesh.tri_part[t0] != mesh.tri_part[t1])
            || !surfaces_compatible_plane(surfs, tri_surfs[t0], tri_surfs[t1], diag)
        {
            continue;
        }
        let same_curved_surf = tri_surfs[t0]
            .and_then(|sr| surfs.get(sr.id as usize))
            .is_some_and(|s| !matches!(s, AnalyticSurface::Plane { .. }));
        let min_cos = if same_curved_surf {
            cos_crease.min(0.20)
        } else {
            cos_crease
        };
        let n0 = tri_unit_normal(&mesh.verts, mesh.tris[t0]);
        let n1 = tri_unit_normal(&mesh.verts, mesh.tris[t1]);
        if n0.dot(n1) < min_cos {
            continue;
        }
        if (tri_deg[t0] as usize) < 3 && (tri_deg[t1] as usize) < 3 {
            tri_adj[t0][tri_deg[t0] as usize] = t1;
            tri_deg[t0] += 1;
            tri_adj[t1][tri_deg[t1] as usize] = t0;
            tri_deg[t1] += 1;
        }
    }

    let mut tri_patch = vec![NONE; nf];
    let mut patches: Vec<Vec<usize>> = Vec::new();
    let mut queue = VecDeque::new();
    for ti in 0..nf {
        if tri_patch[ti] != NONE {
            continue;
        }
        let pid = patches.len();
        let mut comp = Vec::new();
        tri_patch[ti] = pid;
        queue.push_back(ti);
        while let Some(cur) = queue.pop_front() {
            comp.push(cur);
            for &nb in tri_adj[cur].iter().take(tri_deg[cur] as usize) {
                if tri_patch[nb] == NONE {
                    tri_patch[nb] = pid;
                    queue.push_back(nb);
                }
            }
        }
        patches.push(comp);
    }

    // 2. Identify paveable holed planar caps (`H >= 1` interior holes on an `AnalyticSurface::Plane`)
    let plane_tol = 1e-3 * diag;
    let mut cap_specs: Vec<PlanarCapSpec> = Vec::new();

    for (pid, comp) in patches.iter().enumerate() {
        let Some(sr0) = tri_surfs[comp[0]] else {
            continue;
        };
        let Some(AnalyticSurface::Plane {
            origin,
            ref_dir,
            ..
        }) = surfs.get(sr0.id as usize).copied()
        else {
            continue;
        };

        let mut area_norm = Vec3::ZERO;
        let mut planar_ok = true;
        for &ti in comp {
            let t = mesh.tris[ti];
            area_norm = area_norm + (mesh.verts[t[1]] - mesh.verts[t[0]]).cross(mesh.verts[t[2]] - mesh.verts[t[0]]);
        }
        if area_norm.len_sq() <= 1e-22 {
            continue;
        }
        let n_out = area_norm.norm();
        for &ti in comp {
            for &vi in &mesh.tris[ti] {
                if (mesh.verts[vi] - origin).dot(n_out).abs() > plane_tol {
                    planar_ok = false;
                    break;
                }
            }
            if !planar_ok {
                break;
            }
        }
        if !planar_ok {
            continue;
        }

        let Some(loops) = extract_patch_boundary_loops(&mesh.tris, comp) else {
            continue;
        };
        if loops.len() < 2 {
            continue; // Need outer loop + >= 1 interior hole!
        }

        // First project with default frame to classify outer vs holes, then align `(e_u, e_v)` with longest outer edge
        let eu0 = ortho_ref_dir(n_out, Some(ref_dir));
        let ev0 = n_out.cross(eu0).norm();
        let proj0 = |vi: usize| -> [f64; 2] {
            let d = mesh.verts[vi] - origin;
            [d.dot(eu0), d.dot(ev0)]
        };

        let mut outer_idx = NONE;
        let mut hole_idxs = Vec::new();
        for (li, lp) in loops.iter().enumerate() {
            let uv: Vec<[f64; 2]> = lp.iter().map(|&vi| proj0(vi)).collect();
            let a = signed_poly_area_2d(&uv);
            if a > 1e-12 {
                if outer_idx != NONE {
                    outer_idx = usize::MAX - 1; // >1 outer loops in same connected patch (unexpected)
                    break;
                }
                outer_idx = li;
            } else if a < -1e-12 {
                if lp.len() < 6 {
                    // Small 3..5-gon sharp polygonal cutout: still valid, keep!
                }
                hole_idxs.push(li);
            } else {
                outer_idx = usize::MAX - 1;
                break;
            }
        }
        if outer_idx >= loops.len() || hole_idxs.is_empty() {
            continue;
        }

        let outer_3d: Vec<Vec3> = loops[outer_idx].iter().map(|&vi| mesh.verts[vi]).collect();
        let (e_u, e_v) = fit_rectangle_frame_2d(&outer_3d, origin, n_out, eu0);
        let proj = |vi: usize| -> [f64; 2] {
            let d = mesh.verts[vi] - origin;
            [d.dot(e_u), d.dot(e_v)]
        };

        let outer_vids = loops[outer_idx].clone();
        let outer_uv: Vec<[f64; 2]> = outer_vids.iter().map(|&vi| proj(vi)).collect();
        let mut hole_vids = Vec::with_capacity(hole_idxs.len());
        let mut holes_uv = Vec::with_capacity(hole_idxs.len());
        let mut containment_ok = true;
        let mut hole_chords = Vec::new();

        for &hi in &hole_idxs {
            let hv = loops[hi].clone();
            let huv: Vec<[f64; 2]> = hv.iter().map(|&vi| proj(vi)).collect();
            if !huv.iter().all(|&p| point_in_poly_2d(p, &outer_uv)) {
                containment_ok = false;
                break;
            }
            for k in 0..huv.len() {
                hole_chords.push(dist2(huv[k], huv[(k + 1) % huv.len()]));
            }
            hole_vids.push(hv);
            holes_uv.push(huv);
        }
        if !containment_ok || hole_chords.is_empty() {
            continue;
        }
        // Reject nested holes
        for a in 0..holes_uv.len() {
            for b in 0..holes_uv.len() {
                if a != b && point_in_poly_2d(holes_uv[a][0], &holes_uv[b]) {
                    containment_ok = false;
                    break;
                }
            }
        }
        if !containment_ok {
            continue;
        }

        hole_chords.sort_by(f64::total_cmp);
        let s_med = hole_chords[hole_chords.len() / 2];

        let mut u_min = f64::INFINITY;
        let mut u_max = f64::NEG_INFINITY;
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;
        for &p in &outer_uv {
            u_min = u_min.min(p[0]);
            u_max = u_max.max(p[0]);
            v_min = v_min.min(p[1]);
            v_max = v_max.max(p[1]);
        }
        let span_u = (u_max - u_min).max(1e-9);
        let span_v = (v_max - v_min).max(1e-9);
        let span_max = span_u.max(span_v);
        let span_min = span_u.min(span_v);

        // Check if eligible for pure Polar Single-Hole O-Grid (`H == 1`, 4-corner rectangle, `M % 4 == 0`)
        let mut polar_single_hole_m = None;
        if hole_vids.len() == 1
            && is_four_corner_rectangle(&outer_uv, 1e-4 * diag).is_some()
            && span_max / span_min <= 2.6
        {
            let m_raw = hole_vids[0].len();
            let m_eff = crate::pave_curved::planned_oblique_planar_hole_m(
                mesh,
                surfs,
                tri_surfs,
                &patches,
                &tri_patch,
                pid,
                &hole_vids[0],
                n_out,
                target_h,
            )
            .unwrap_or(m_raw);
            if m_eff.is_multiple_of(4) && (8..=64).contains(&m_eff) && m_raw >= 6 {
                let huv = &holes_uv[0];
                let mut hc = [0.0, 0.0];
                for &p in huv {
                    hc[0] += p[0];
                    hc[1] += p[1];
                }
                hc[0] /= m_raw as f64;
                hc[1] /= m_raw as f64;
                let rc = [0.5 * (u_min + u_max), 0.5 * (v_min + v_max)];
                let clear = loop_min_dist_2d(&outer_uv, huv);
                // Star-convex around hole centroid
                let mut star_ok = true;
                for k in 0..m_raw {
                    // `huv` is CW, so `(huv[k] - hc) x (huv[k+1] - hc) < 0`
                    if cross2(sub2(huv[k], hc), sub2(huv[(k + 1) % m_raw], hc)) >= -1e-12 {
                        star_ok = false;
                        break;
                    }
                }
                if star_ok
                    && dist2(hc, rc) <= 0.28 * span_min
                    && clear >= 0.10 * span_min
                {
                    polar_single_hole_m = Some(m_eff / 4);
                }
            }
        }

        let mut min_clear = f64::INFINITY;
        for a in 0..holes_uv.len() {
            min_clear = min_clear.min(loop_min_dist_2d(&outer_uv, &holes_uv[a]));
            for b in (a + 1)..holes_uv.len() {
                min_clear = min_clear.min(loop_min_dist_2d(&holes_uv[a], &holes_uv[b]));
            }
        }
        let base_h = (span_max / 16.0).max(span_min / 8.0);
        let clear_h = if min_clear.is_finite() && min_clear > 1e-6 {
            (0.82 * min_clear).max(span_max / 28.0)
        } else {
            base_h
        };
        let h_ideal = if let Some(h_u) = target_h {
            h_u.min(clear_h).max(diag / 160.0)
        } else {
            base_h.min(clear_h).max(s_med * 1.85)
        };
        let chiral_sign = if n_out.dot(Vec3::new(0.2317, 0.5173, 0.8241)) >= 0.0 {
            1.0
        } else {
            -1.0
        };
        cap_specs.push(PlanarCapSpec {
            patch_id: pid,
            origin,
            e_u,
            e_v,
            chiral_sign,
            surf_ref: Some(sr0),
            mat: has_mats.then(|| mesh.tri_mat[comp[0]]),
            part: has_parts.then(|| mesh.tri_part[comp[0]]),
            outer_vids,
            hole_vids,
            polar_single_hole_m,
            h_ideal,
        });
    }

    let has_curved_patch = patches.iter().any(|comp| {
        tri_surfs[comp[0]]
            .and_then(|sr| surfs.get(sr.id as usize))
            .is_some_and(|s| !matches!(s, AnalyticSurface::Plane { .. }))
    });
    let all_planar_cad = (target_h.is_some() || mesh.has_surfaces())
        && !patches.is_empty()
        && tri_surfs.iter().all(Option::is_some);
    if cap_specs.is_empty() && !has_curved_patch && !all_planar_cad {
        return false;
    }

    // 3. Synchronize outer boundary edge split counts globally across all paveable caps & curved rulings:
    //    - Lock every non-ruling boundary edge incident to a curved (`Cylinder/Cone/Sphere/Torus`) surface!
    //    - Allow exact straight axial/slant rulings on partial `Cylinder`/`Cone` panels (e.g. box fillets)
    //      to synchronize subdivision counts with adjacent planar walls!
    let mut curved_locked = fx_map::<u64, bool>(patches.len() * 16 + 16);
    let mut curved_incident = fx_map::<u64, bool>(patches.len() * 16 + 16);
    for (&key, &(t0, t1)) in &edge_inc {
        let bdy_or_crease = t1 == NONE || tri_patch[t0] != tri_patch[t1];
        if !bdy_or_crease {
            continue;
        }
        let u = (key >> 32) as usize;
        let v = (key & 0xFFFF_FFFF) as usize;
        let pu = mesh.verts[u];
        let pv = mesh.verts[v];
        for &ti in &[t0, t1] {
            if ti == NONE {
                continue;
            }
            if let Some(s) = tri_surfs[ti].and_then(|sr| surfs.get(sr.id as usize)) {
                if !matches!(s, AnalyticSurface::Plane { .. }) {
                    curved_incident.insert(key, true);
                    if !crate::pave_curved::is_straight_curved_ruling(s, pu, pv, diag) {
                        curved_locked.insert(key, true);
                    }
                }
            }
        }
    }

    let mut cap_edge_use_cnt = fx_map::<u64, u32>(cap_specs.len() * 32 + 16);
    for spec in &cap_specs {
        let n = spec.outer_vids.len();
        for i in 0..n {
            let key = edge_key_u64(spec.outer_vids[i], spec.outer_vids[(i + 1) % n]);
            *cap_edge_use_cnt.entry(key).or_insert(0) += 1;
        }
        for hlp in &spec.hole_vids {
            let hn = hlp.len();
            for i in 0..hn {
                let key = edge_key_u64(hlp[i], hlp[(i + 1) % hn]);
                *cap_edge_use_cnt.entry(key).or_insert(0) += 1;
            }
        }
    }

    let mut split_counts = fx_map::<u64, usize>(cap_specs.len() * 16 + 16);
    let mut split_custom_ts = fx_map::<u64, Vec<f64>>(cap_specs.len() * 8);
    let snap_tol = 1e-3 * diag;

    // Propose synchronized axial/slant split counts from partial curved fillet/arc panels (`loops.len() == 1`)
    // and mixed straight-plus-arc `H == 0` planar caps (e.g. rounded-rectangle top/bottom caps on a beveled box)
    for comp in &patches {
        let Some(sr0) = tri_surfs[comp[0]] else {
            continue;
        };
        let Some(surf) = surfs.get(sr0.id as usize) else {
            continue;
        };
        if !matches!(surf, AnalyticSurface::Plane { .. }) {
            for (key, k) in crate::pave_curved::suggest_curved_ruling_splits(
                &mesh.verts,
                &mesh.tris,
                comp,
                surf,
                diag,
                &curved_locked,
                target_h,
            ) {
                let entry = split_counts.entry(key).or_insert(1);
                if k > *entry {
                    *entry = k;
                }
            }
        } else if has_curved_patch || target_h.is_some() {
            if let Some(loops) = extract_patch_boundary_loops(&mesh.tris, comp) {
                if loops.len() == 1 && loops[0].len() >= 3 {
                    let lp = &loops[0];
                    let has_locked_arc = (0..lp.len()).any(|i| {
                        curved_locked
                            .contains_key(&edge_key_u64(lp[i], lp[(i + 1) % lp.len()]))
                    });
                    if (has_locked_arc && lp.len() >= 5) || target_h.is_some() {
                        let h_side = target_h.unwrap_or(diag / 16.0).max(1e-6);
                        for i in 0..lp.len() {
                            let u = lp[i];
                            let v = lp[(i + 1) % lp.len()];
                            let key = edge_key_u64(u, v);
                            if !curved_locked.contains_key(&key)
                                && !cap_edge_use_cnt.contains_key(&key)
                            {
                                let len = (mesh.verts[v] - mesh.verts[u]).len();
                                let k = (len / h_side).round().clamp(1.0, 64.0) as usize;
                                let entry = split_counts.entry(key).or_insert(1);
                                if k > *entry {
                                    *entry = k;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Pre-seed single-hole Polar O-Grid outer edge counts (`polar_single_hole_m`) first so adjacent
    // rectilinear caps with rectangular lug cutouts adopt the exact same elementary grid step count!
    let mut polar_locked = fx_map::<u64, usize>(cap_specs.len() * 4);
    for spec in &cap_specs {
        if let Some(m) = spec.polar_single_hole_m {
            let n = spec.outer_vids.len();
            for i in 0..n {
                let key = edge_key_u64(spec.outer_vids[i], spec.outer_vids[(i + 1) % n]);
                if !curved_locked.contains_key(&key) {
                    let entry = split_counts.entry(key).or_insert(1);
                    if m > *entry {
                        *entry = m;
                    }
                    let pe = polar_locked.entry(key).or_insert(1);
                    if m > *pe {
                        *pe = m;
                    }
                }
            }
        }
    }

    // Pool canonical `(u, chiral_sign * v)` coordinates across parallel rectilinear-dominant caps
    // (including beveled/filleted CAD plates & rectangular lug holes) WITHIN each rigid part so
    // `+N` vs `-N` caps subdivide at identical grid lines without cross-part bleeding!
    type RectCapClass = (bool, Vec<[f64; 2]>, Vec<bool>, Vec<(usize, Vec<[f64; 2]>)>);
    let classify_rect_cap = |spec: &PlanarCapSpec| -> RectCapClass {
        let n = spec.outer_vids.len();
        let canon_uv: Vec<[f64; 2]> = spec
            .outer_vids
            .iter()
            .map(|&vi| {
                let p = mesh.verts[vi];
                [p.dot(spec.e_u), p.dot(spec.e_v) * spec.chiral_sign]
            })
            .collect();
        if spec.polar_single_hole_m.is_some() || n < 4 {
            return (false, canon_uv, vec![false; n], Vec::new());
        }
        let mut edge_is_axis = vec![false; n];
        let mut axis_len = 0.0_f64;
        let mut total_len = 0.0_f64;
        let mut has_horiz = false;
        let mut has_vert = false;
        for i in 0..n {
            let u = spec.outer_vids[i];
            let v = spec.outer_vids[(i + 1) % n];
            let len = (mesh.verts[v] - mesh.verts[u]).len();
            total_len += len;
            let key = edge_key_u64(u, v);
            if curved_locked.contains_key(&key) {
                continue;
            }
            let a = canon_uv[i];
            let b = canon_uv[(i + 1) % n];
            let du = (b[0] - a[0]).abs();
            let dv = (b[1] - a[1]).abs();
            if dv <= snap_tol && du > snap_tol {
                edge_is_axis[i] = true;
                has_horiz = true;
                axis_len += len;
            } else if du <= snap_tol && dv > snap_tol {
                edge_is_axis[i] = true;
                has_vert = true;
                axis_len += len;
            }
        }
        let is_rect = total_len > 1e-9 && has_horiz && has_vert && axis_len >= 0.45 * total_len;
        let mut rect_holes = Vec::new();
        if is_rect {
            for (hi, hlp) in spec.hole_vids.iter().enumerate() {
                let hn = hlp.len();
                if hn < 4 {
                    continue;
                }
                let huv: Vec<[f64; 2]> = hlp
                    .iter()
                    .map(|&vi| {
                        let p = mesh.verts[vi];
                        [p.dot(spec.e_u), p.dot(spec.e_v) * spec.chiral_sign]
                    })
                    .collect();
                let all_hole_axis = (0..hn).all(|k| {
                    let key = edge_key_u64(hlp[k], hlp[(k + 1) % hn]);
                    if curved_locked.contains_key(&key) {
                        return false;
                    }
                    let a = huv[k];
                    let b = huv[(k + 1) % hn];
                    (b[0] - a[0]).abs() <= snap_tol || (b[1] - a[1]).abs() <= snap_tol
                });
                if all_hole_axis {
                    rect_holes.push((hi, huv));
                }
            }
        }
        (is_rect, canon_uv, edge_is_axis, rect_holes)
    };

    let mut parallel_uv_pool =
        fx_map::<(u16, (i32, i32, i32)), (Vec<f64>, Vec<f64>, f64)>(cap_specs.len());
    for spec in &cap_specs {
        let (is_rect, canon_uv, edge_is_axis, rect_holes) = classify_rect_cap(spec);
        if is_rect {
            let cn = spec.e_u.cross(spec.e_v) * spec.chiral_sign;
            let n_key = (
                spec.part.unwrap_or(0),
                (
                    (cn.x * 2048.0).round() as i32,
                    (cn.y * 2048.0).round() as i32,
                    (cn.z * 2048.0).round() as i32,
                ),
            );
            let entry = parallel_uv_pool
                .entry(n_key)
                .or_insert_with(|| (Vec::new(), Vec::new(), spec.h_ideal));
            entry.2 = entry.2.min(spec.h_ideal);
            let n = canon_uv.len();
            for i in 0..n {
                if edge_is_axis[i] {
                    for p in [canon_uv[i], canon_uv[(i + 1) % n]] {
                        entry.0.push(p[0]);
                        entry.1.push(p[1]);
                    }
                }
            }
            for (_, huv) in &rect_holes {
                for &p in huv {
                    entry.0.push(p[0]);
                    entry.1.push(p[1]);
                }
            }
        }
    }

    for spec in &cap_specs {
        let n = spec.outer_vids.len();
        let (is_rectilinear, canon_uv, edge_is_axis, rect_holes) = classify_rect_cap(spec);

        let mut u_breaks = Vec::new();
        let mut v_breaks = Vec::new();
        let mut ku_elem = Vec::new();
        let mut kv_elem = Vec::new();
        if is_rectilinear {
            let cn = spec.e_u.cross(spec.e_v) * spec.chiral_sign;
            let n_key = (
                spec.part.unwrap_or(0),
                (
                    (cn.x * 2048.0).round() as i32,
                    (cn.y * 2048.0).round() as i32,
                    (cn.z * 2048.0).round() as i32,
                ),
            );
            let (mut us, mut vs, h_pool) = parallel_uv_pool
                .get(&n_key)
                .cloned()
                .unwrap_or_else(|| {
                    (
                        canon_uv.iter().map(|p| p[0]).collect(),
                        canon_uv.iter().map(|p| p[1]).collect(),
                        spec.h_ideal,
                    )
                });
            us.sort_by(f64::total_cmp);
            vs.sort_by(f64::total_cmp);
            for x in us {
                if u_breaks.last().is_none_or(|&last: &f64| (x - last).abs() > snap_tol) {
                    u_breaks.push(x);
                }
            }
            for y in vs {
                if v_breaks.last().is_none_or(|&last: &f64| (y - last).abs() > snap_tol) {
                    v_breaks.push(y);
                }
            }
            for w in u_breaks.windows(2) {
                ku_elem.push(((w[1] - w[0]) / h_pool).round().clamp(1.0, 32.0) as usize);
            }
            for w in v_breaks.windows(2) {
                kv_elem.push(((w[1] - w[0]) / h_pool).round().clamp(1.0, 32.0) as usize);
            }

            // Adopt any pre-seeded `polar_locked` elementary-interval split counts (e.g. lug walls)
            let mut adopt_polar_edge = |u: usize, v: usize, a: [f64; 2], b: [f64; 2]| {
                let key = edge_key_u64(u, v);
                let Some(&m_req) = polar_locked.get(&key) else {
                    return;
                };
                if (b[1] - a[1]).abs() <= snap_tol && !ku_elem.is_empty() {
                    let lo = a[0].min(b[0]);
                    let hi = a[0].max(b[0]);
                    for (idx, w) in u_breaks.windows(2).enumerate() {
                        if (w[0] - lo).abs() <= 1.5 * snap_tol && (w[1] - hi).abs() <= 1.5 * snap_tol {
                            ku_elem[idx] = ku_elem[idx].max(m_req);
                        }
                    }
                } else if (b[0] - a[0]).abs() <= snap_tol && !kv_elem.is_empty() {
                    let lo = a[1].min(b[1]);
                    let hi = a[1].max(b[1]);
                    for (idx, w) in v_breaks.windows(2).enumerate() {
                        if (w[0] - lo).abs() <= 1.5 * snap_tol && (w[1] - hi).abs() <= 1.5 * snap_tol {
                            kv_elem[idx] = kv_elem[idx].max(m_req);
                        }
                    }
                }
            };
            for i in 0..n {
                if edge_is_axis[i] {
                    adopt_polar_edge(
                        spec.outer_vids[i],
                        spec.outer_vids[(i + 1) % n],
                        canon_uv[i],
                        canon_uv[(i + 1) % n],
                    );
                }
            }
            for (hi, huv) in &rect_holes {
                let hlp = &spec.hole_vids[*hi];
                let hn = hlp.len();
                for k_i in 0..hn {
                    adopt_polar_edge(hlp[k_i], hlp[(k_i + 1) % hn], huv[k_i], huv[(k_i + 1) % hn]);
                }
            }
        }

        let compute_rect_split = |u: usize, v: usize, a: [f64; 2], b: [f64; 2]| -> (usize, Option<Vec<f64>>) {
            let (breaks, elems, axis) = if (b[1] - a[1]).abs() <= snap_tol {
                (&u_breaks, &ku_elem, 0usize)
            } else {
                (&v_breaks, &kv_elem, 1usize)
            };
            let (c_lo_vid, c_hi_vid) = if u < v {
                (a[axis], b[axis])
            } else {
                (b[axis], a[axis])
            };
            let span = c_hi_vid - c_lo_vid;
            let lo = a[axis].min(b[axis]) - 0.5 * snap_tol;
            let hi = a[axis].max(b[axis]) + 0.5 * snap_tol;
            let mut k_sum = 0usize;
            let mut ts = Vec::new();
            for (idx, w) in breaks.windows(2).enumerate() {
                if w[0] >= lo && w[1] <= hi {
                    let ke = elems[idx];
                    k_sum += ke;
                    if span.abs() > snap_tol {
                        for s in 0..=ke {
                            let coord = w[0] + (w[1] - w[0]) * (s as f64 / ke as f64);
                            let t = (coord - c_lo_vid) / span;
                            if t > 1e-5 && t < 1.0 - 1e-5 {
                                ts.push(t);
                            }
                        }
                    }
                }
            }
            ts.sort_by(f64::total_cmp);
            let mut dedup_ts: Vec<f64> = Vec::new();
            for t in ts {
                if dedup_ts.last().is_none_or(|&prev| (t - prev).abs() > 1e-5) {
                    dedup_ts.push(t);
                }
            }
            let k_eff = k_sum.max(1);
            let custom_ts = (dedup_ts.len() + 1 == k_eff && k_eff >= 2).then_some(dedup_ts);
            (k_eff, custom_ts)
        };

        for i in 0..n {
            let u = spec.outer_vids[i];
            let v = spec.outer_vids[(i + 1) % n];
            let key = edge_key_u64(u, v);
            let mut custom_ts: Option<Vec<f64>> = None;
            let mut is_grid_split = false;
            let k = if curved_locked.contains_key(&key) {
                1usize
            } else if let Some(&m) = polar_locked.get(&key) {
                m
            } else if let Some(m) = spec.polar_single_hole_m {
                m
            } else if is_rectilinear && edge_is_axis[i] && !ku_elem.is_empty() && !kv_elem.is_empty() {
                let (k_eff, cts) = compute_rect_split(u, v, canon_uv[i], canon_uv[(i + 1) % n]);
                custom_ts = cts;
                is_grid_split = true;
                k_eff
            } else {
                let len = (mesh.verts[v] - mesh.verts[u]).len();
                (len / spec.h_ideal).round().clamp(1.0, 32.0) as usize
            };
            let entry = split_counts.entry(key).or_insert(1);
            let override_for_grid = is_grid_split
                && !polar_locked.contains_key(&key)
                && !split_custom_ts.contains_key(&key);
            if k > *entry || override_for_grid {
                *entry = k;
                if let Some(ts) = custom_ts {
                    split_custom_ts.insert(key, ts);
                } else {
                    split_custom_ts.remove(&key);
                }
            }
        }

        // Subdivide unlocked rectilinear interior hole edges (e.g. rectangular lug cutouts) on the same `(u, v)` grid!
        if is_rectilinear && !ku_elem.is_empty() && !kv_elem.is_empty() {
            for (hi, huv) in &rect_holes {
                let hlp = &spec.hole_vids[*hi];
                let hn = hlp.len();
                for k_i in 0..hn {
                    let u = hlp[k_i];
                    let v = hlp[(k_i + 1) % hn];
                    let key = edge_key_u64(u, v);
                    if curved_locked.contains_key(&key) || polar_locked.contains_key(&key) {
                        continue;
                    }
                    let (k_eff, custom_ts) = compute_rect_split(u, v, huv[k_i], huv[(k_i + 1) % hn]);
                    let entry = split_counts.entry(key).or_insert(1);
                    if k_eff > *entry || !split_custom_ts.contains_key(&key) {
                        *entry = k_eff;
                        if let Some(ts) = custom_ts {
                            split_custom_ts.insert(key, ts);
                        } else {
                            split_custom_ts.remove(&key);
                        }
                    }
                }
            }
        }
    }

    // Ensure EVEN total boundary edge count on every paveable cap (with canonical 3D perpendicular
    // midpoint tie-breaking so parallel `+N` and `-N` caps increment the exact same vertical wall!)
    for _parity_pass in 0..2 {
        for spec in &cap_specs {
            let n = spec.outer_vids.len();
            let outer_sum: usize = (0..n)
                .map(|i| {
                    let key = edge_key_u64(spec.outer_vids[i], spec.outer_vids[(i + 1) % n]);
                    split_counts.get(&key).copied().unwrap_or(1)
                })
                .sum();
            let holes_sum: usize = spec
                .hole_vids
                .iter()
                .map(|hlp| {
                    let hn = hlp.len();
                    (0..hn)
                        .map(|i| {
                            let key = edge_key_u64(hlp[i], hlp[(i + 1) % hn]);
                            split_counts.get(&key).copied().unwrap_or(1)
                        })
                        .sum::<usize>()
                })
                .sum();
            if !(outer_sum + holes_sum).is_multiple_of(2) {
                let raw_n = spec.e_u.cross(spec.e_v);
                let canon_n = raw_n * spec.chiral_sign;
                let mut best_key = None;
                let mut best_rank = (i64::MIN, i64::MIN, i64::MIN, i64::MIN);
                for i in 0..n {
                    let u = spec.outer_vids[i];
                    let v = spec.outer_vids[(i + 1) % n];
                    let key = edge_key_u64(u, v);
                    if curved_locked.contains_key(&key) || polar_locked.contains_key(&key) {
                        continue;
                    }
                    let tier = match (
                        curved_incident.contains_key(&key),
                        cap_edge_use_cnt.get(&key).copied().unwrap_or(1) > 1,
                    ) {
                        (false, false) => 2_i64,
                        (false, true) => 1_i64,
                        (true, _) => 0_i64,
                    };
                    let len = (mesh.verts[v] - mesh.verts[u]).len();
                    let mid = (mesh.verts[u] + mesh.verts[v]) * 0.5;
                    let mid_perp = mid - canon_n * mid.dot(canon_n);
                    let rank = (
                        tier,
                        (len * 1e6).round() as i64,
                        (mid_perp.dot(Vec3::new(0.8241, 0.5173, 0.2317)) * 1e6).round() as i64,
                        (mid_perp.dot(Vec3::new(-0.3912, 0.7819, -0.4851)) * 1e6).round() as i64,
                    );
                    if rank > best_rank {
                        best_rank = rank;
                        best_key = Some(key);
                    }
                }
                if let Some(bk) = best_key {
                    let cnt = split_counts.entry(bk).or_insert(1);
                    let old_k = *cnt;
                    *cnt += 1;
                    if let Some(ts) = split_custom_ts.get_mut(&bk) {
                        if ts.len() + 1 == old_k {
                            let mut best_gap = -1.0_f64;
                            let mut insert_pos = 0usize;
                            let mut mid_val = 0.5_f64;
                            for idx in 0..=ts.len() {
                                let t0 = if idx == 0 { 0.0 } else { ts[idx - 1] };
                                let t1 = if idx == ts.len() { 1.0 } else { ts[idx] };
                                if t1 - t0 > best_gap {
                                    best_gap = t1 - t0;
                                    insert_pos = idx;
                                    mid_val = 0.5 * (t0 + t1);
                                }
                            }
                            ts.insert(insert_pos, mid_val);
                        } else {
                            split_custom_ts.remove(&bk);
                        }
                    }
                }
            }
        }
    }

    // Propagate structured edge splits across `H == 0` 4-corner rectangular planar walls/bases
    // (e.g. boss-on-box side walls & opposite unperforated box face) and enforce EVEN boundary
    // count on `H == 0` planar patches without ever modifying `curved_locked` or `H >= 1` cap edges!
    if has_curved_patch || !cap_specs.is_empty() || target_h.is_some() {
        let mut holed_cap_edges = fx_map::<u64, bool>(cap_specs.len() * 32);
        for spec in &cap_specs {
            let n = spec.outer_vids.len();
            for i in 0..n {
                holed_cap_edges.insert(
                    edge_key_u64(spec.outer_vids[i], spec.outer_vids[(i + 1) % n]),
                    true,
                );
            }
            for hlp in &spec.hole_vids {
                let hn = hlp.len();
                for i in 0..hn {
                    holed_cap_edges.insert(edge_key_u64(hlp[i], hlp[(i + 1) % hn]), true);
                }
            }
        }

        // Collect true 90-deg 4-edge `H == 0` rectangular `Plane` patches: `[(e01, e23, l01), (e12, e30, l12)]`
        let mut rect_h0: Vec<(u64, u64, f64, u64, u64, f64)> = Vec::new();
        for comp in &patches {
            let is_plane = tri_surfs[comp[0]]
                .and_then(|sr| surfs.get(sr.id as usize))
                .is_some_and(|s| matches!(s, AnalyticSurface::Plane { .. }));
            if !is_plane {
                continue;
            }
            let Some(loops) = extract_patch_boundary_loops(&mesh.tris, comp) else {
                continue;
            };
            if loops.len() != 1 || loops[0].len() != 4 {
                continue;
            }
            let lp = &loops[0];
            let d01 = mesh.verts[lp[1]] - mesh.verts[lp[0]];
            let d12 = mesh.verts[lp[2]] - mesh.verts[lp[1]];
            let d23 = mesh.verts[lp[3]] - mesh.verts[lp[2]];
            let d30 = mesh.verts[lp[0]] - mesh.verts[lp[3]];
            let l01 = d01.len();
            let l12 = d12.len();
            let l23 = d23.len();
            let l30 = d30.len();
            if l01 > 1e-8
                && l12 > 1e-8
                && (l01 - l23).abs() <= 1e-3 * l01
                && (l12 - l30).abs() <= 1e-3 * l12
                && (d01 / l01).dot(d12 / l12).abs() <= 1e-2
            {
                rect_h0.push((
                    edge_key_u64(lp[0], lp[1]),
                    edge_key_u64(lp[2], lp[3]),
                    l01,
                    edge_key_u64(lp[1], lp[2]),
                    edge_key_u64(lp[3], lp[0]),
                    l12,
                ));
            }
        }

        // Also pair opposite straight rulings across 1-loop partial `Cylinder`/`Cone` fillet panels
        let mut fillet_ruling_pairs: Vec<(u64, u64)> = Vec::new();
        for comp in &patches {
            let is_cyl_or_cone = tri_surfs[comp[0]]
                .and_then(|sr| surfs.get(sr.id as usize))
                .is_some_and(|s| {
                    matches!(s, AnalyticSurface::Cylinder { .. } | AnalyticSurface::Cone { .. })
                });
            if !is_cyl_or_cone {
                continue;
            }
            let Some(loops) = extract_patch_boundary_loops(&mesh.tris, comp) else {
                continue;
            };
            if loops.len() != 1 || loops[0].len() < 4 {
                continue;
            }
            let lp = &loops[0];
            let mut unlocked = Vec::new();
            let mut locked_cnt = 0usize;
            for i in 0..lp.len() {
                let key = edge_key_u64(lp[i], lp[(i + 1) % lp.len()]);
                if curved_locked.contains_key(&key) {
                    locked_cnt += 1;
                } else {
                    unlocked.push(key);
                }
            }
            if unlocked.len() == 2 && locked_cnt >= 2 && locked_cnt.is_multiple_of(2) {
                fillet_ruling_pairs.push((unlocked[0], unlocked[1]));
            }
        }

        let can_edit_edge = |ek: u64| -> bool {
            !curved_locked.contains_key(&ek) && !holed_cap_edges.contains_key(&ek)
        };
        let propagate_rect_opposites =
            |sc: &mut std::collections::HashMap<u64, usize, _>,
             sct: &mut std::collections::HashMap<u64, Vec<f64>, _>| {
                for _ in 0..10 {
                    let mut changed = false;
                    for &(ea, eb, _, ec, ed, _) in &rect_h0 {
                        for (x, y) in [(ea, eb), (eb, ea), (ec, ed), (ed, ec)] {
                            let kx = sc.get(&x).copied().unwrap_or(1);
                            let ky = sc.get(&y).copied().unwrap_or(1);
                            if kx > ky && can_edit_edge(y) {
                                sc.insert(y, kx);
                                sct.remove(&y);
                                changed = true;
                            }
                        }
                    }
                    for &(ra, rb) in &fillet_ruling_pairs {
                        for (x, y) in [(ra, rb), (rb, ra)] {
                            let kx = sc.get(&x).copied().unwrap_or(1);
                            let ky = sc.get(&y).copied().unwrap_or(1);
                            if kx > ky && can_edit_edge(y) {
                                sc.insert(y, kx);
                                sct.remove(&y);
                                changed = true;
                            }
                        }
                    }
                    if !changed {
                        break;
                    }
                }
            };
        propagate_rect_opposites(&mut split_counts, &mut split_custom_ts);
        for &(ea, eb, la, ec, ed, lc) in &rect_h0 {
            let ka = split_counts.get(&ea).copied().unwrap_or(1);
            let kb = split_counts.get(&eb).copied().unwrap_or(1);
            let kc = split_counts.get(&ec).copied().unwrap_or(1);
            let kd = split_counts.get(&ed).copied().unwrap_or(1);
            if ka == kb && ka >= 2 && kc == 1 && kd == 1 && can_edit_edge(ec) && can_edit_edge(ed) {
                let kp = (lc / (la / ka as f64)).round().clamp(1.0, 32.0) as usize;
                if kp >= 2 {
                    split_counts.insert(ec, kp);
                    split_counts.insert(ed, kp);
                }
            } else if kc == kd
                && kc >= 2
                && ka == 1
                && kb == 1
                && can_edit_edge(ea)
                && can_edit_edge(eb)
            {
                let kp = (la / (lc / kc as f64)).round().clamp(1.0, 32.0) as usize;
                if kp >= 2 {
                    split_counts.insert(ea, kp);
                    split_counts.insert(eb, kp);
                }
            }
        }
        propagate_rect_opposites(&mut split_counts, &mut split_custom_ts);

        for _h0_pass in 0..2 {
            for comp in &patches {
                let is_plane = tri_surfs[comp[0]]
                    .and_then(|sr| surfs.get(sr.id as usize))
                    .is_some_and(|s| matches!(s, AnalyticSurface::Plane { .. }));
                if !is_plane {
                    continue;
                }
                let Some(loops) = extract_patch_boundary_loops(&mesh.tris, comp) else {
                    continue;
                };
                if loops.len() != 1 || loops[0].len() < 3 {
                    continue;
                }
                let lp = &loops[0];
                let sum: usize = (0..lp.len())
                    .map(|i| {
                        split_counts
                            .get(&edge_key_u64(lp[i], lp[(i + 1) % lp.len()]))
                            .copied()
                            .unwrap_or(1)
                    })
                    .sum();
                if !sum.is_multiple_of(2) {
                    let mut n_acc = Vec3::ZERO;
                    for &ti in comp {
                        let t = mesh.tris[ti];
                        n_acc = n_acc
                            + (mesh.verts[t[1]] - mesh.verts[t[0]])
                                .cross(mesh.verts[t[2]] - mesh.verts[t[0]]);
                    }
                    let raw_n = n_acc.norm();
                    let canon_n = if raw_n.dot(Vec3::new(0.2317, 0.5173, 0.8241)) >= 0.0 {
                        raw_n
                    } else {
                        -raw_n
                    }
                    ;
                    let mut best_key = None;
                    let mut best_rank = (i64::MIN, i64::MIN, i64::MIN);
                    for i in 0..lp.len() {
                        let u = lp[i];
                        let v = lp[(i + 1) % lp.len()];
                        let key = edge_key_u64(u, v);
                        if curved_locked.contains_key(&key) || holed_cap_edges.contains_key(&key) {
                            continue;
                        }
                        let len = (mesh.verts[v] - mesh.verts[u]).len();
                        let mid = (mesh.verts[u] + mesh.verts[v]) * 0.5;
                        let mid_perp = mid - canon_n * mid.dot(canon_n);
                        let rank = (
                            (len * 1e6).round() as i64,
                            (mid_perp.dot(Vec3::new(0.8241, 0.5173, 0.2317)) * 1e6).round() as i64,
                            (mid_perp.dot(Vec3::new(-0.3912, 0.7819, -0.4851)) * 1e6).round() as i64,
                        );
                        if rank > best_rank {
                            best_rank = rank;
                            best_key = Some(key);
                        }
                    }
                    if let Some(bk) = best_key {
                        *split_counts.entry(bk).or_insert(1) += 1;
                        split_custom_ts.remove(&bk);
                    }
                }
            }
            propagate_rect_opposites(&mut split_counts, &mut split_custom_ts);
        }
    }

    // Create interior split vertices along every split outer edge (oriented `min_vid -> max_vid`)
    let mut edge_chain = fx_map::<u64, Vec<usize>>(split_counts.len());
    let mut split_keys: Vec<(u64, usize)> = split_counts
        .iter()
        .filter(|(_, &k)| k >= 2)
        .map(|(&key, &k)| (key, k))
        .collect();
    split_keys.sort_unstable_by_key(|&(key, _)| key);

    for (key, k) in split_keys {
        let lo = (key >> 32) as usize;
        let hi = (key & 0xFFFF_FFFF) as usize;
        let p_lo = mesh.verts[lo];
        let p_hi = mesh.verts[hi];
        let mut mids = Vec::with_capacity(k - 1);
        let custom = split_custom_ts.get(&key).filter(|ts| ts.len() + 1 == k);
        for step in 1..k {
            let t = custom
                .map(|ts| ts[step - 1])
                .unwrap_or_else(|| (step as f64) / (k as f64));
            let idx = mesh.verts.len();
            mesh.verts.push(p_lo + (p_hi - p_lo) * t);
            if has_colors {
                let c0 = mesh.colors[lo];
                let c1 = mesh.colors[hi];
                let tf = t as f32;
                mesh.colors.push([
                    c0[0] + (c1[0] - c0[0]) * tf,
                    c0[1] + (c1[1] - c0[1]) * tf,
                    c0[2] + (c1[2] - c0[2]) * tf,
                    c0[3] + (c1[3] - c0[3]) * tf,
                ]);
            }
            mids.push(idx);
        }
        edge_chain.insert(key, mids);
    }

    let expand_directed_edge = |u: usize, v: usize, chains: &std::collections::HashMap<u64, Vec<usize>, _>| -> Vec<usize> {
        let key = edge_key_u64(u, v);
        let Some(mids) = chains.get(&key) else {
            return vec![u, v];
        };
        let mut out = Vec::with_capacity(mids.len() + 2);
        out.push(u);
        if u < v {
            out.extend_from_slice(mids);
        } else {
            for &m in mids.iter().rev() {
                out.push(m);
            }
        }
        out.push(v);
        out
    };

    // 4. Rebuild `mesh.tris`, `tri_mat`, `tri_part`, `tri_surfs`, and `source_quads` patch-by-patch!
    let mut new_tris: Vec<[usize; 3]> = Vec::with_capacity(nf * 2);
    let mut new_mats: Vec<u16> = if has_mats { Vec::with_capacity(nf * 2) } else { Vec::new() };
    let mut new_parts: Vec<u16> = if has_parts { Vec::with_capacity(nf * 2) } else { Vec::new() };
    let mut new_ts: Vec<Option<SurfaceRef>> = Vec::with_capacity(nf * 2);
    let mut new_source_quads: Vec<[usize; 2]> = Vec::new();
    let mut paved_any_cap = false;

    let push_tri = |tri: [usize; 3],
                    mat: Option<u16>,
                    part: Option<u16>,
                    sr: Option<SurfaceRef>,
                    tris_out: &mut Vec<[usize; 3]>,
                    mats_out: &mut Vec<u16>,
                    parts_out: &mut Vec<u16>,
                    ts_out: &mut Vec<Option<SurfaceRef>>|
     -> usize {
        let idx = tris_out.len();
        tris_out.push(tri);
        if let Some(m) = mat {
            mats_out.push(m);
        }
        if let Some(p) = part {
            parts_out.push(p);
        }
        ts_out.push(sr);
        idx
    };

    let push_quad = |qv: [usize; 4],
                     mat: Option<u16>,
                     part: Option<u16>,
                     sr: Option<SurfaceRef>,
                     tris_out: &mut Vec<[usize; 3]>,
                     mats_out: &mut Vec<u16>,
                     parts_out: &mut Vec<u16>,
                     ts_out: &mut Vec<Option<SurfaceRef>>,
                     sq_out: &mut Vec<[usize; 2]>| {
        let t0 = push_tri([qv[0], qv[1], qv[2]], mat, part, sr, tris_out, mats_out, parts_out, ts_out);
        let t1 = push_tri([qv[0], qv[2], qv[3]], mat, part, sr, tris_out, mats_out, parts_out, ts_out);
        sq_out.push([t0, t1]);
    };

    // Map patch_id -> PlanarCapSpec index
    let mut patch_to_spec = vec![NONE; patches.len()];
    for (si, spec) in cap_specs.iter().enumerate() {
        patch_to_spec[spec.patch_id] = si;
    }

    // Pre-pave curved analytic quadric patches (`Cylinder`, `Cone`, `Sphere`, `Torus`) with
    // canonical Steinmetz curved-on-curved & oblique planar intersection loop resampling + rollback.
    let (curved_paved, h0_plane_overrides) = if has_curved_patch {
        crate::pave_curved::pave_all_curved_patches(
            mesh,
            surfs,
            tri_surfs,
            &patches,
            &tri_patch,
            &mut cap_specs,
            &patch_to_spec,
            &edge_chain,
            diag,
            has_parts,
            has_colors,
            target_h,
        )
    } else {
        (vec![None; patches.len()], vec![None; patches.len()])
    };

    for (pid, comp) in patches.iter().enumerate() {
        if patch_to_spec[pid] != NONE {
            let spec = &cap_specs[patch_to_spec[pid]];
            // Expand outer boundary loop with the newly split outer vertices
            let mut expanded_outer = Vec::new();
            let n_out_v = spec.outer_vids.len();
            for i in 0..n_out_v {
                let u = spec.outer_vids[i];
                let v = spec.outer_vids[(i + 1) % n_out_v];
                let seg = expand_directed_edge(u, v, &edge_chain);
                expanded_outer.extend_from_slice(&seg[..seg.len() - 1]);
            }

            let mut expanded_holes: Vec<Vec<usize>> = Vec::with_capacity(spec.hole_vids.len());
            for hlp in &spec.hole_vids {
                let hn = hlp.len();
                let mut eh = Vec::with_capacity(hn);
                for i in 0..hn {
                    let seg = expand_directed_edge(hlp[i], hlp[(i + 1) % hn], &edge_chain);
                    eh.extend_from_slice(&seg[..seg.len() - 1]);
                }
                expanded_holes.push(eh);
            }

            if let Some(paved) = pave_single_cap_2d(
                &mesh.verts,
                spec,
                &expanded_outer,
                &expanded_holes,
            ) {
                let base_vid = mesh.verts.len();
                let sample_col = if has_colors {
                    mesh.colors[expanded_outer[0]]
                } else {
                    [1.0; 4]
                };
                for uv in &paved.new_interior_uvs {
                    mesh.verts
                        .push(spec.origin + spec.e_u * uv[0] + spec.e_v * uv[1]);
                    if has_colors {
                        mesh.colors.push(sample_col);
                    }
                }
                let map_vid = |local_id: usize| -> usize {
                    if local_id < paved.fixed_vids.len() {
                        paved.fixed_vids[local_id]
                    } else {
                        base_vid + (local_id - paved.fixed_vids.len())
                    }
                };
                for q in &paved.quads {
                    let qv = [map_vid(q[0]), map_vid(q[1]), map_vid(q[2]), map_vid(q[3])];
                    push_quad(
                        qv,
                        spec.mat,
                        spec.part,
                        spec.surf_ref,
                        &mut new_tris,
                        &mut new_mats,
                        &mut new_parts,
                        &mut new_ts,
                        &mut new_source_quads,
                    );
                }
                paved_any_cap = true;
                continue;
            }
        }

        // Non-cap patch (or fallback):
        // 1. Simply-connected planar wall or solid circular/elliptical disc end-cap (`H == 0`)
        if try_grid_rectangular_wall(
            mesh,
            surfs,
            tri_surfs,
            comp,
            h0_plane_overrides[pid].as_deref(),
            &edge_chain,
            has_mats,
            has_parts,
            has_colors,
            &mut new_tris,
            &mut new_mats,
            &mut new_parts,
            &mut new_ts,
            &mut new_source_quads,
        ) {
            paved_any_cap = true;
            continue;
        }

        // 2. Curved analytic quadric (`Cylinder`, `Cone`, `Sphere`, `Torus`)
        if let Some(ref quads) = curved_paved[pid] {
            let mat = has_mats.then(|| mesh.tri_mat[comp[0]]);
            let part = has_parts.then(|| mesh.tri_part[comp[0]]);
            let sr = tri_surfs[comp[0]];
            for &qv in quads {
                push_quad(
                    qv,
                    mat,
                    part,
                    sr,
                    &mut new_tris,
                    &mut new_mats,
                    &mut new_parts,
                    &mut new_ts,
                    &mut new_source_quads,
                );
            }
            paved_any_cap = true;
            continue;
        }

        // General conformal triangle subdivision for any triangle touching split edges
        for &ti in comp {
            let t = mesh.tris[ti];
            let mat = has_mats.then(|| mesh.tri_mat[ti]);
            let part = has_parts.then(|| mesh.tri_part[ti]);
            let sr = tri_surfs[ti];
            let c01 = expand_directed_edge(t[0], t[1], &edge_chain);
            let c12 = expand_directed_edge(t[1], t[2], &edge_chain);
            let c20 = expand_directed_edge(t[2], t[0], &edge_chain);
            if c01.len() == 2 && c12.len() == 2 && c20.len() == 2 {
                push_tri(t, mat, part, sr, &mut new_tris, &mut new_mats, &mut new_parts, &mut new_ts);
            } else {
                // Conformal subdivision on the split triangle perimeter (0 T-junctions)!
                paved_any_cap = true;
                subdivide_split_triangle_perim(
                    &mut mesh.verts,
                    &mut mesh.colors,
                    has_colors,
                    t,
                    &c01,
                    &c12,
                    &c20,
                    mat,
                    part,
                    sr,
                    &mut new_tris,
                    &mut new_mats,
                    &mut new_parts,
                    &mut new_ts,
                );
            }
        }
    }

    if paved_any_cap {
        // Strip any orphaned interior vertices left behind from replaced old cap triangulations
        let mut used = vec![false; mesh.verts.len()];
        for t in &new_tris {
            used[t[0]] = true;
            used[t[1]] = true;
            used[t[2]] = true;
        }
        if used.iter().any(|&u| !u) {
            let mut remap = vec![NONE; mesh.verts.len()];
            let mut compact_verts = Vec::with_capacity(mesh.verts.len());
            let mut compact_colors = if has_colors {
                Vec::with_capacity(mesh.colors.len())
            } else {
                Vec::new()
            };
            for (old_vi, &is_used) in used.iter().enumerate() {
                if is_used {
                    remap[old_vi] = compact_verts.len();
                    compact_verts.push(mesh.verts[old_vi]);
                    if has_colors {
                        compact_colors.push(mesh.colors[old_vi]);
                    }
                }
            }
            for t in &mut new_tris {
                t[0] = remap[t[0]];
                t[1] = remap[t[1]];
                t[2] = remap[t[2]];
            }
            mesh.verts = compact_verts;
            if has_colors {
                mesh.colors = compact_colors;
            }
        }
        mesh.tris = new_tris;
        mesh.uvs.clear();
        if has_mats {
            mesh.tri_mat = new_mats;
        }
        if has_parts {
            mesh.tri_part = new_parts;
        }
        *tri_surfs = new_ts;
        mesh.tri_surface.clone_from(tri_surfs);
        mesh.source_quads = new_source_quads;
    }
    paved_any_cap
}

/// Dry-run check used by transactional Steinmetz / oblique-planar seam rollback in `pave_curved.rs`
/// to confirm a holed `PlanarCapSpec` paves cleanly with resampled `hole_vids`.
pub(crate) fn can_pave_cap_spec_with_holes<H: std::hash::BuildHasher>(
    verts: &[Vec3],
    spec: &PlanarCapSpec,
    hole_vids: &[Vec<usize>],
    edge_chain: &std::collections::HashMap<u64, Vec<usize>, H>,
) -> bool {
    let mut expanded_outer = Vec::new();
    let n_out_v = spec.outer_vids.len();
    for i in 0..n_out_v {
        let u = spec.outer_vids[i];
        let v = spec.outer_vids[(i + 1) % n_out_v];
        let key = edge_key_u64(u, v);
        if let Some(mids) = edge_chain.get(&key) {
            expanded_outer.push(u);
            if u < v {
                expanded_outer.extend_from_slice(mids);
            } else {
                for &m in mids.iter().rev() {
                    expanded_outer.push(m);
                }
            }
        } else {
            expanded_outer.push(u);
        }
    }
    pave_single_cap_2d(verts, spec, &expanded_outer, hole_vids).is_some()
}

/// Dry-run check used by transactional Steinmetz / oblique-planar seam rollback in `pave_curved.rs`
/// to confirm an isolated `loops.len() == 1` elliptical miter-cut `Plane` cap paves cleanly.
pub(crate) fn can_pave_h0_planar_disc(
    verts: &[Vec3],
    tris: &[[usize; 3]],
    comp: &[usize],
    exp_lp: &[usize],
) -> bool {
    if comp.len() < 2 || exp_lp.len() < 6 || !exp_lp.len().is_multiple_of(2) {
        return false;
    }
    let mut area_norm = Vec3::ZERO;
    for &ti in comp {
        let t = tris[ti];
        area_norm = area_norm + (verts[t[1]] - verts[t[0]]).cross(verts[t[2]] - verts[t[0]]);
    }
    if area_norm.len_sq() <= 1e-20 {
        return false;
    }
    let n_wall = area_norm.norm();
    let origin = verts[exp_lp[0]];
    let eu_disc = ortho_ref_dir(n_wall, None);
    let ev_disc = n_wall.cross(eu_disc).norm();
    let mut disc_pts: Vec<[f64; 2]> = exp_lp
        .iter()
        .map(|&vi| {
            let d = verts[vi] - origin;
            [d.dot(eu_disc), d.dot(ev_disc)]
        })
        .collect();
    let disc_area = signed_poly_area_2d(&disc_pts);
    if disc_area <= 1e-12 {
        return false;
    }
    let fixed_cnt = exp_lp.len();
    let outer_local: Vec<usize> = (0..fixed_cnt).collect();
    let mut expected_bdy: Vec<u64> = (0..fixed_cnt)
        .map(|i| dir_edge_u64(i, (i + 1) % fixed_cnt))
        .collect();
    expected_bdy.sort_unstable();

    if let Some((disc_q, _)) = pave_disc_square_ogrid_2d(&mut disc_pts, &outer_local, false) {
        winslow_fair_2d(&mut disc_pts, fixed_cnt, &disc_q, 12);
        if verify_2d_cap_quads(&disc_pts, &disc_q, &expected_bdy, disc_area) {
            return true;
        }
    }
    let mut pts_2d: Vec<[f64; 2]> = exp_lp
        .iter()
        .map(|&vi| {
            let d = verts[vi] - origin;
            [d.dot(eu_disc), d.dot(ev_disc)]
        })
        .collect();
    let mut perim = 0.0_f64;
    for i in 0..fixed_cnt {
        let a = pts_2d[i];
        let b = pts_2d[(i + 1) % fixed_cnt];
        perim += (b[0] - a[0]).hypot(b[1] - a[1]);
    }
    let wall_h = (perim / (fixed_cnt as f64)).max(1e-4);
    let Some(q) = pave_2d_pocket_all_quads(&mut pts_2d, &outer_local, &[], wall_h) else {
        return false;
    };
    winslow_fair_2d(&mut pts_2d, fixed_cnt, &q, 6);
    verify_2d_cap_quads(&pts_2d, &q, &expected_bdy, disc_area)
}

/// If `comp` is a simply-connected planar wall (`H == 0`, even when CSG split a flat wall into
/// `>= 2` triangles with collinear vertices!), replace it directly with a structured `ku x kv`
/// transfinite Coons quad grid (or an even-perimeter 2D pure-quad layout) recorded in `source_quads`!
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_grid_rectangular_wall<H: std::hash::BuildHasher>(
    mesh: &mut Mesh,
    surfs: &[AnalyticSurface],
    tri_surfs: &[Option<SurfaceRef>],
    comp: &[usize],
    loop_override: Option<&[usize]>,
    edge_chain: &std::collections::HashMap<u64, Vec<usize>, H>,
    has_mats: bool,
    has_parts: bool,
    has_colors: bool,
    new_tris: &mut Vec<[usize; 3]>,
    new_mats: &mut Vec<u16>,
    new_parts: &mut Vec<u16>,
    new_ts: &mut Vec<Option<SurfaceRef>>,
    new_source_quads: &mut Vec<[usize; 2]>,
) -> bool {
    if comp.len() < 2 {
        return false;
    }
    let sr0 = tri_surfs[comp[0]];
    if let Some(sr) = sr0 {
        if !matches!(surfs.get(sr.id as usize), Some(AnalyticSurface::Plane { .. })) {
            return false;
        }
    }
    let mut area_norm = Vec3::ZERO;
    for &ti in comp {
        let t = mesh.tris[ti];
        area_norm = area_norm + (mesh.verts[t[1]] - mesh.verts[t[0]]).cross(mesh.verts[t[2]] - mesh.verts[t[0]]);
    }
    if area_norm.len_sq() <= 1e-20 {
        return false;
    }
    let n_wall = area_norm.norm();
    let base_origin = mesh.verts[mesh.tris[comp[0]][0]];
    let mut max_span = 0.0_f64;
    for &ti in comp {
        for &vi in &mesh.tris[ti] {
            max_span = max_span.max((mesh.verts[vi] - base_origin).len());
        }
    }
    let plane_tol = 1e-3 * max_span.max(1e-6);
    for &ti in comp {
        for &vi in &mesh.tris[ti] {
            if (mesh.verts[vi] - base_origin).dot(n_wall).abs() > plane_tol {
                return false;
            }
        }
    }

    let exp_lp: Vec<usize> = if let Some(ov) = loop_override {
        ov.to_vec()
    } else {
        let Some(loops) = extract_patch_boundary_loops(&mesh.tris, comp) else {
            return false;
        };
        if loops.len() != 1 || loops[0].len() < 3 {
            return false;
        }
        let expand = |u: usize, v: usize| -> Vec<usize> {
            let key = edge_key_u64(u, v);
            let Some(mids) = edge_chain.get(&key) else {
                return vec![u, v];
            };
            let mut out = Vec::with_capacity(mids.len() + 2);
            out.push(u);
            if u < v {
                out.extend_from_slice(mids);
            } else {
                for &m in mids.iter().rev() {
                    out.push(m);
                }
            }
            out.push(v);
            out
        };

        let raw_lp = &loops[0];
        let mut built = Vec::with_capacity(raw_lp.len() * 2);
        for i in 0..raw_lp.len() {
            let seg = expand(raw_lp[i], raw_lp[(i + 1) % raw_lp.len()]);
            built.extend_from_slice(&seg[..seg.len() - 1]);
        }
        built
    };
    if exp_lp.len() < 4 || !exp_lp.len().is_multiple_of(2) {
        return false;
    }
    let origin = mesh.verts[exp_lp[0]];

    let outer_3d: Vec<Vec3> = exp_lp.iter().map(|&vi| mesh.verts[vi]).collect();
    let (eu, ev) = fit_rectangle_frame_2d(&outer_3d, origin, n_wall, ortho_ref_dir(n_wall, None));
    let uv_pts: Vec<[f64; 2]> = exp_lp
        .iter()
        .map(|&vi| {
            let d = mesh.verts[vi] - origin;
            [d.dot(eu), d.dot(ev)]
        })
        .collect();

    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for &p in &uv_pts {
        u_min = u_min.min(p[0]);
        u_max = u_max.max(p[0]);
        v_min = v_min.min(p[1]);
        v_max = v_max.max(p[1]);
    }
    let w = u_max - u_min;
    let h = v_max - v_min;
    let tol = 1e-3 * (w + h).max(1e-6);
    let mat = has_mats.then(|| mesh.tri_mat[comp[0]]);
    let part = has_parts.then(|| mesh.tri_part[comp[0]]);
    let sample_col = if has_colors { mesh.colors[exp_lp[0]] } else { [1.0; 4] };

    // Fast path: 4-corner axis-aligned rectangular wall (even when `comp.len() > 2` with collinear CSG points!)
    if w > 4.0 * tol && h > 4.0 * tol {
        if let Some(c00) = uv_pts.iter().position(|&p| dist2(p, [u_min, v_min]) <= tol) {
            let mut rot_v = Vec::with_capacity(exp_lp.len());
            rot_v.extend_from_slice(&exp_lp[c00..]);
            rot_v.extend_from_slice(&exp_lp[..c00]);
            let mut rot_uv = Vec::with_capacity(uv_pts.len());
            rot_uv.extend_from_slice(&uv_pts[c00..]);
            rot_uv.extend_from_slice(&uv_pts[..c00]);

            let c10 = rot_uv.iter().position(|&p| dist2(p, [u_max, v_min]) <= tol);
            let c11 = rot_uv.iter().position(|&p| dist2(p, [u_max, v_max]) <= tol);
            let c01 = rot_uv.iter().position(|&p| dist2(p, [u_min, v_max]) <= tol);
            if let (Some(i10), Some(i11), Some(i01)) = (c10, c11, c01) {
                if 0 < i10 && i10 < i11 && i11 < i01 && i01 < rot_v.len() {
                    let ku = i10;
                    let kv = i11 - i10;
                    let ku_top = i01 - i11;
                    let kv_left = rot_v.len() - i01;
                    let sides_straight = (0..=i10).all(|k| (rot_uv[k][1] - v_min).abs() <= tol)
                        && (i10..=i11).all(|k| (rot_uv[k][0] - u_max).abs() <= tol)
                        && (i11..=i01).all(|k| (rot_uv[k][1] - v_max).abs() <= tol)
                        && (i01..rot_uv.len()).all(|k| (rot_uv[k][0] - u_min).abs() <= tol);
                    if ku == ku_top && kv == kv_left && sides_straight {
                        let bot: Vec<usize> = rot_v[0..=i10].to_vec();
                        let right: Vec<usize> = rot_v[i10..=i11].to_vec();
                        let top: Vec<usize> = (0..=ku).map(|i| rot_v[i01 - i]).collect();
                        let mut left = Vec::with_capacity(kv + 1);
                        left.push(rot_v[0]);
                        for j in 1..=kv {
                            left.push(rot_v[rot_v.len() - j]);
                        }

                        let p00 = mesh.verts[bot[0]];
                        let p10 = mesh.verts[bot[ku]];
                        let p11 = mesh.verts[top[ku]];
                        let p01 = mesh.verts[top[0]];
                        let mut grid = vec![vec![NONE; kv + 1]; ku + 1];
                        for i in 0..=ku {
                            grid[i][0] = bot[i];
                            grid[i][kv] = top[i];
                        }
                        grid[0][..=kv].copy_from_slice(&left[..=kv]);
                        grid[ku][..=kv].copy_from_slice(&right[..=kv]);
                        for i in 1..ku {
                            let u = (i as f64) / (ku as f64);
                            let pb = mesh.verts[bot[i]];
                            let pt = mesh.verts[top[i]];
                            for j in 1..kv {
                                let v = (j as f64) / (kv as f64);
                                let pl = mesh.verts[left[j]];
                                let pr = mesh.verts[right[j]];
                                // Transfinite Coons patch preserves non-uniform boundary node spacing!
                                let bil = p00 * ((1.0 - u) * (1.0 - v))
                                    + p10 * (u * (1.0 - v))
                                    + p11 * (u * v)
                                    + p01 * ((1.0 - u) * v);
                                let p = pb * (1.0 - v) + pt * v + pl * (1.0 - u) + pr * u - bil;
                                let vid = mesh.verts.len();
                                mesh.verts.push(p);
                                if has_colors {
                                    mesh.colors.push(sample_col);
                                }
                                grid[i][j] = vid;
                            }
                        }
                        for i in 0..ku {
                            for j in 0..kv {
                                let qv = [grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]];
                                let t0 = new_tris.len();
                                new_tris.push([qv[0], qv[1], qv[2]]);
                                new_tris.push([qv[0], qv[2], qv[3]]);
                                if let Some(m) = mat {
                                    new_mats.push(m);
                                    new_mats.push(m);
                                }
                                if let Some(p) = part {
                                    new_parts.push(p);
                                    new_parts.push(p);
                                }
                                new_ts.push(sr0);
                                new_ts.push(sr0);
                                new_source_quads.push([t0, t0 + 1]);
                            }
                        }
                        return true;
                    }
                }
            }
        }
    }

    // General fallback for any even-perimeter planar wall (e.g. non-rectangular or uneven-split wall):
    // pave directly into 100% pure convex 2D quads so ZERO residual wall triangles ever remain!
    let fixed_cnt = exp_lp.len();
    let outer_local: Vec<usize> = (0..fixed_cnt).collect();
    let mut expected_bdy: Vec<u64> = (0..fixed_cnt)
        .map(|i| dir_edge_u64(i, (i + 1) % fixed_cnt))
        .collect();
    expected_bdy.sort_unstable();
    let wall_h = ((w + h) / (fixed_cnt as f64 * 0.5)).max(1e-4);

    // For round circular discs (`r_min / r_max >= 0.68`), project in the canonical unrotated
    // `(eu_disc, ev_disc)` world frame so opposite cylinder/cone/elbow caps align with zero twist!
    let eu_disc = ortho_ref_dir(n_wall, None);
    let ev_disc = n_wall.cross(eu_disc).norm();
    let mut disc_pts: Vec<[f64; 2]> = exp_lp
        .iter()
        .map(|&vi| {
            let d = mesh.verts[vi] - origin;
            [d.dot(eu_disc), d.dot(ev_disc)]
        })
        .collect();
    let disc_area = signed_poly_area_2d(&disc_pts);

    let mut use_eu = eu;
    let mut use_ev = ev;
    let mut pts_2d = uv_pts;
    let quads = if disc_area > 1e-12 {
        if let Some((disc_q, _)) = pave_disc_square_ogrid_2d(&mut disc_pts, &outer_local, false) {
            winslow_fair_2d(&mut disc_pts, fixed_cnt, &disc_q, 12);
            if verify_2d_cap_quads(&disc_pts, &disc_q, &expected_bdy, disc_area) {
                use_eu = eu_disc;
                use_ev = ev_disc;
                pts_2d = disc_pts;
                Some(disc_q)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let Some(quads) = quads
        .or_else(|| {
            let expected_area = signed_poly_area_2d(&pts_2d);
            if expected_area <= 1e-12 {
                return None;
            }
            let mut rr_pts = pts_2d.clone();
            let q = pave_rounded_rect_ogrid_2d(&mut rr_pts, &outer_local)?;
            winslow_fair_2d(&mut rr_pts, fixed_cnt, &q, 12);
            if verify_2d_cap_quads(&rr_pts, &q, &expected_bdy, expected_area) {
                pts_2d = rr_pts;
                Some(q)
            } else {
                None
            }
        })
        .or_else(|| {
            let expected_area = signed_poly_area_2d(&pts_2d);
            if expected_area <= 1e-12 {
                return None;
            }
            let q = pave_2d_pocket_all_quads(&mut pts_2d, &outer_local, &[], wall_h)?;
            winslow_fair_2d(&mut pts_2d, fixed_cnt, &q, 6);
            verify_2d_cap_quads(&pts_2d, &q, &expected_bdy, expected_area).then_some(q)
        })
    else {
        return false;
    };
    let base_vid = mesh.verts.len();
    for uv in &pts_2d[fixed_cnt..] {
        mesh.verts.push(origin + use_eu * uv[0] + use_ev * uv[1]);
        if has_colors {
            mesh.colors.push(sample_col);
        }
    }
    let map_v = |lid: usize| -> usize {
        if lid < fixed_cnt {
            exp_lp[lid]
        } else {
            base_vid + (lid - fixed_cnt)
        }
    };
    for q in &quads {
        let qv = [map_v(q[0]), map_v(q[1]), map_v(q[2]), map_v(q[3])];
        let t0 = new_tris.len();
        new_tris.push([qv[0], qv[1], qv[2]]);
        new_tris.push([qv[0], qv[2], qv[3]]);
        if let Some(m) = mat {
            new_mats.push(m);
            new_mats.push(m);
        }
        if let Some(p) = part {
            new_parts.push(p);
            new_parts.push(p);
        }
        new_ts.push(sr0);
        new_ts.push(sr0);
        new_source_quads.push([t0, t0 + 1]);
    }
    true
}

/// Triangulate a single triangle `[a, b, c]` whose edges were subdivided into `(c01, c12, c20)` without T-junctions.
#[allow(clippy::too_many_arguments)]
fn subdivide_split_triangle_perim(
    verts: &mut Vec<Vec3>,
    colors: &mut Vec<[f32; 4]>,
    has_colors: bool,
    orig_tri: [usize; 3],
    c01: &[usize],
    c12: &[usize],
    c20: &[usize],
    mat: Option<u16>,
    part: Option<u16>,
    sr: Option<SurfaceRef>,
    new_tris: &mut Vec<[usize; 3]>,
    new_mats: &mut Vec<u16>,
    new_parts: &mut Vec<u16>,
    new_ts: &mut Vec<Option<SurfaceRef>>,
) {
    let mut emit = |tri: [usize; 3]| {
        new_tris.push(tri);
        if let Some(m) = mat {
            new_mats.push(m);
        }
        if let Some(p) = part {
            new_parts.push(p);
        }
        new_ts.push(sr);
    };

    // 1. Single split edge: fan directly from the opposite original corner (0 extra vertices,
    //    guaranteed strictly positive area for every sub-segment along the split edge).
    if c12.len() == 2 && c20.len() == 2 {
        for seg in c01.windows(2) {
            emit([orig_tri[2], seg[0], seg[1]]);
        }
        return;
    }
    if c01.len() == 2 && c20.len() == 2 {
        for seg in c12.windows(2) {
            emit([orig_tri[0], seg[0], seg[1]]);
        }
        return;
    }
    if c01.len() == 2 && c12.len() == 2 {
        for seg in c20.windows(2) {
            emit([orig_tri[1], seg[0], seg[1]]);
        }
        return;
    }

    // 2. Two or three split edges: insert 1 interior centroid vertex so collinear sub-segments
    //    along all 3 triangle sides are covered cleanly without 180-deg ear-clipping failures or cracks.
    let mut perim = Vec::with_capacity(c01.len() + c12.len() + c20.len() - 3);
    perim.extend_from_slice(&c01[..c01.len() - 1]);
    perim.extend_from_slice(&c12[..c12.len() - 1]);
    perim.extend_from_slice(&c20[..c20.len() - 1]);

    let p0 = verts[orig_tri[0]];
    let p1 = verts[orig_tri[1]];
    let p2 = verts[orig_tri[2]];
    let vc_idx = verts.len();
    verts.push((p0 + p1 + p2) * (1.0 / 3.0));
    if has_colors {
        let ca = colors[orig_tri[0]];
        let cb = colors[orig_tri[1]];
        let cc = colors[orig_tri[2]];
        colors.push([
            (ca[0] + cb[0] + cc[0]) / 3.0,
            (ca[1] + cb[1] + cc[1]) / 3.0,
            (ca[2] + cb[2] + cc[2]) / 3.0,
            (ca[3] + cb[3] + cc[3]) / 3.0,
        ]);
    }
    for i in 0..perim.len() {
        let j = (i + 1) % perim.len();
        emit([vc_idx, perim[i], perim[j]]);
    }
}

// ============================================================================
// 2D Holed-Cap Quad Paver (Polar Single-Hole O-Grid + Multi-Hole Collar/Grid)
// ============================================================================

struct PavedCap2D {
    fixed_vids: Vec<usize>,
    new_interior_uvs: Vec<[f64; 2]>,
    quads: Vec<[usize; 4]>,
}

fn pave_single_cap_2d(
    verts: &[Vec3],
    spec: &PlanarCapSpec,
    outer_vids: &[usize],
    hole_vids: &[Vec<usize>],
) -> Option<PavedCap2D> {
    let mut fixed_vids = Vec::new();
    let mut vid_to_local = fx_map::<usize, usize>(outer_vids.len() + hole_vids.len() * 32);
    let mut pts_2d: Vec<[f64; 2]> = Vec::new();

    let mut reg_fixed = |vi: usize| -> usize {
        if let Some(&lid) = vid_to_local.get(&vi) {
            return lid;
        }
        let lid = fixed_vids.len();
        fixed_vids.push(vi);
        let d = verts[vi] - spec.origin;
        pts_2d.push([d.dot(spec.e_u), d.dot(spec.e_v)]);
        vid_to_local.insert(vi, lid);
        lid
    };

    let outer_local: Vec<usize> = outer_vids.iter().map(|&vi| reg_fixed(vi)).collect();
    let mut holes_local: Vec<Vec<usize>> = Vec::with_capacity(hole_vids.len());
    for hv in hole_vids {
        holes_local.push(hv.iter().map(|&vi| reg_fixed(vi)).collect());
    }
    let fixed_cnt = fixed_vids.len();

    // Expected directed boundary half-edges for exact topological verification
    let mut expected_bdy: Vec<u64> =
        Vec::with_capacity(outer_local.len() + holes_local.iter().map(Vec::len).sum::<usize>());
    for i in 0..outer_local.len() {
        expected_bdy.push(dir_edge_u64(
            outer_local[i],
            outer_local[(i + 1) % outer_local.len()],
        ));
    }
    for hl in &holes_local {
        for i in 0..hl.len() {
            expected_bdy.push(dir_edge_u64(hl[i], hl[(i + 1) % hl.len()]));
        }
    }
    expected_bdy.sort_unstable();

    let outer_pts: Vec<[f64; 2]> = outer_local.iter().map(|&i| pts_2d[i]).collect();
    let mut expected_area = signed_poly_area_2d(&outer_pts);
    for hl in &holes_local {
        let hp: Vec<[f64; 2]> = hl.iter().map(|&i| pts_2d[i]).collect();
        expected_area += signed_poly_area_2d(&hp);
    }
    if expected_area <= 1e-12 {
        return None;
    }

    // Mode 1: Pure Polar O-Grid (`H == 1`, `|outer| == |hole|`, `0` interior irregular vertices!)
    // Applies to both subdivided rectangular plates AND concentric circular annular caps!
    if holes_local.len() == 1 && outer_local.len() == holes_local[0].len() {
        let mut pts_try = pts_2d.clone();
        if let Some(quads) = pave_polar_single_hole(
            verts,
            &fixed_vids,
            spec,
            &mut pts_try,
            &outer_local,
            &holes_local[0],
        ) {
            winslow_fair_2d(&mut pts_try, fixed_cnt, &quads, 10);
            if verify_2d_cap_quads(&pts_try, &quads, &expected_bdy, expected_area) {
                let new_interior_uvs = pts_try[fixed_cnt..].to_vec();
                return Some(PavedCap2D {
                    fixed_vids,
                    new_interior_uvs,
                    quads,
                });
            }
        }
    }

    // Mode 2: Multi-Hole / General O-Grid Collar + Axis-Aligned Cartesian Core + Structured Pocket Paver
    let mut pts_try = pts_2d;
    let quads = pave_multi_hole_cap(
        &mut pts_try,
        &outer_local,
        &holes_local,
        spec.h_ideal,
        spec.chiral_sign,
    )?;
    winslow_fair_2d(&mut pts_try, fixed_cnt, &quads, 10);
    if !verify_2d_cap_quads(&pts_try, &quads, &expected_bdy, expected_area) {
        return None;
    }
    let new_interior_uvs = pts_try[fixed_cnt..].to_vec();
    Some(PavedCap2D {
        fixed_vids,
        new_interior_uvs,
        quads,
    })
}

/// Pure Polar O-Grid between a single inner bore loop (`hole_cw`) and a matching-count outer loop (`outer_ccw`).
/// Produces `M * R` pure valence-4 quads (`S_l = 1.000`, `0` interior singularities!).
fn pave_polar_single_hole(
    verts: &[Vec3],
    fixed_vids: &[usize],
    spec: &PlanarCapSpec,
    pts: &mut Vec<[f64; 2]>,
    outer_ccw: &[usize],
    hole_cw: &[usize],
) -> Option<Vec<[usize; 4]>> {
    let m = outer_ccw.len();
    if m < 8 || hole_cw.len() != m {
        return None;
    }
    // Reverse CW hole loop into CCW order
    let hole_ccw: Vec<usize> = hole_cw.iter().copied().rev().collect();

    // Canonical world-space normal sign (`+n` vs `-n` parallel caps share the exact same `canon_n`!)
    // so symmetric ties pick identical 3D bore column alignment on top and bottom caps (zero helical twist!).
    let raw_n = spec.e_u.cross(spec.e_v);
    let canon_n = if raw_n.dot(Vec3::new(0.2317, 0.5173, 0.8241)) >= 0.0 {
        raw_n
    } else {
        -raw_n
    };
    let mut center_3d = Vec3::ZERO;
    for &lid in &hole_ccw {
        center_3d = center_3d + verts[fixed_vids[lid]];
    }
    center_3d = center_3d / (m as f64);

    // Find cyclic shift `shift` aligning `hole_ccw[(i + shift) % m]` with `outer_ccw[i]`
    let mut best_shift = 0usize;
    let mut best_cost = f64::INFINITY;
    for sh in 0..m {
        let mut cost = 0.0_f64;
        for i in 0..m {
            let lid_out = outer_ccw[i];
            let lid_in = hole_ccw[(i + sh) % m];
            let d_out = verts[fixed_vids[lid_out]] - center_3d;
            let d_in = verts[fixed_vids[lid_in]] - center_3d;
            let chiral_tie = d_out.cross(d_in).dot(canon_n) * 1e-6;
            cost += dist_sq2(pts[lid_out], pts[lid_in]) + chiral_tie;
        }
        if cost < best_cost {
            best_cost = cost;
            best_shift = sh;
        }
    }
    let ring_in: Vec<usize> = (0..m).map(|i| hole_ccw[(i + best_shift) % m]).collect();

    let mut span_sum = 0.0_f64;
    let mut chord_sum = 0.0_f64;
    for i in 0..m {
        span_sum += dist2(pts[ring_in[i]], pts[outer_ccw[i]]);
        chord_sum += 0.5
            * (dist2(pts[ring_in[i]], pts[ring_in[(i + 1) % m]])
                + dist2(pts[outer_ccw[i]], pts[outer_ccw[(i + 1) % m]]));
    }
    let rings_n = ((span_sum / m as f64) / (chord_sum / m as f64).max(1e-9))
        .round()
        .clamp(1.0, 8.0) as usize;

    let mut rings: Vec<Vec<usize>> = Vec::with_capacity(rings_n + 1);
    rings.push(ring_in.clone());
    for r in 1..rings_n {
        // Geometric radial grading (slightly denser near the smaller inner bore)
        let lin = (r as f64) / (rings_n as f64);
        let t = 0.75 * lin + 0.25 * lin * lin;
        let mut ring_r = Vec::with_capacity(m);
        for i in 0..m {
            let p_in = pts[ring_in[i]];
            let p_out = pts[outer_ccw[i]];
            let id = pts.len();
            pts.push(add2(mul2(p_in, 1.0 - t), mul2(p_out, t)));
            ring_r.push(id);
        }
        rings.push(ring_r);
    }
    rings.push(outer_ccw.to_vec());

    let mut quads = Vec::with_capacity(m * rings_n);
    for r in 0..rings_n {
        for i in 0..m {
            let inext = (i + 1) % m;
            let q = [rings[r][i], rings[r + 1][i], rings[r + 1][inext], rings[r][inext]];
            if !quad_is_strictly_convex_2d(pts, q, 1.0, 179.0) {
                return None;
            }
            quads.push(q);
        }
    }
    Some(quads)
}

/// Grow `1..2` concentric valence-4 O-grid collar rings around `holes_cw` inside `outer_ccw`.
fn grow_hole_collars_2d(
    pts: &mut Vec<[f64; 2]>,
    outer_ccw: &[usize],
    holes_cw: &[Vec<usize>],
    quads_out: &mut Vec<[usize; 4]>,
) -> Vec<Vec<usize>> {
    let outer_coords: Vec<[f64; 2]> = outer_ccw.iter().map(|&i| pts[i]).collect();
    let mut active_holes_cw = holes_cw.to_vec();
    for h_idx in 0..active_holes_cw.len() {
        let mut cur_ccw: Vec<usize> = active_holes_cw[h_idx].iter().copied().rev().collect();
        let m = cur_ccw.len();
        if m < 6 {
            continue;
        }
        let cur_pts: Vec<[f64; 2]> = cur_ccw.iter().map(|&i| pts[i]).collect();
        let mut d_clear = loop_min_dist_2d(&cur_pts, &outer_coords);
        for (other_idx, other_cw) in active_holes_cw.iter().enumerate() {
            if other_idx != h_idx {
                let op: Vec<[f64; 2]> = other_cw.iter().map(|&i| pts[i]).collect();
                d_clear = d_clear.min(loop_min_dist_2d(&cur_pts, &op));
            }
        }
        let mut s_sum = 0.0_f64;
        for i in 0..m {
            s_sum += dist2(cur_pts[i], cur_pts[(i + 1) % m]);
        }
        let s_avg = s_sum / (m as f64);
        let (n_rings, dr) = if d_clear >= 2.6 * s_avg {
            (2usize, (1.10 * s_avg).min(0.17 * d_clear))
        } else if d_clear >= 1.25 * s_avg {
            (1usize, (0.90 * s_avg).min(0.28 * d_clear))
        } else {
            (0usize, 0.0)
        };

        for _r in 0..n_rings {
            let prev_pts: Vec<[f64; 2]> = cur_ccw.iter().map(|&i| pts[i]).collect();
            let prev_area = signed_poly_area_2d(&prev_pts);
            let mut next_pts = Vec::with_capacity(m);
            for i in 0..m {
                let p_prev = prev_pts[(i + m - 1) % m];
                let p_cur = prev_pts[i];
                let p_next = prev_pts[(i + 1) % m];
                let t0 = norm2(sub2(p_cur, p_prev));
                let t1 = norm2(sub2(p_next, p_cur));
                let n0 = [t0[1], -t0[0]];
                let n1 = [t1[1], -t1[0]];
                let n_avg = norm2(add2(n0, n1));
                if dot2(n_avg, n_avg) <= 0.25 {
                    next_pts.clear();
                    break;
                }
                let miter = (1.0 / dot2(n_avg, n1).max(0.75)).clamp(1.0, 1.32);
                next_pts.push(add2(p_cur, mul2(n_avg, dr * miter)));
            }
            if next_pts.len() != m || signed_poly_area_2d(&next_pts) <= prev_area + 1e-12 {
                break;
            }
            if !next_pts.iter().all(|&p| point_in_poly_2d(p, &outer_coords))
                || loop_min_dist_2d(&next_pts, &outer_coords) <= 0.15 * dr
            {
                break;
            }
            let mut clash = false;
            for (other_idx, other_cw) in active_holes_cw.iter().enumerate() {
                if other_idx != h_idx {
                    let op: Vec<[f64; 2]> = other_cw.iter().map(|&i| pts[i]).collect();
                    if loop_min_dist_2d(&next_pts, &op) <= 0.15 * dr
                        || point_in_poly_2d(next_pts[0], &op)
                    {
                        clash = true;
                        break;
                    }
                }
            }
            if clash {
                break;
            }
            let base_new = pts.len();
            pts.extend_from_slice(&next_pts);
            let next_ids: Vec<usize> = (base_new..base_new + m).collect();
            let mut ring_quads = Vec::with_capacity(m);
            let mut convex_ok = true;
            for i in 0..m {
                let inext = (i + 1) % m;
                let q = [cur_ccw[i], next_ids[i], next_ids[inext], cur_ccw[inext]];
                if !quad_is_strictly_convex_2d(pts, q, 6.0, 174.0) {
                    convex_ok = false;
                    break;
                }
                ring_quads.push(q);
            }
            if !convex_ok {
                pts.truncate(base_new);
                break;
            }
            quads_out.extend_from_slice(&ring_quads);
            cur_ccw = next_ids;
        }
        active_holes_cw[h_idx] = cur_ccw.into_iter().rev().collect();
    }
    active_holes_cw
}

/// Ray `(origin + t * (through - origin))`, `t > 0`, first intersection with closed polygon `loop_pts`.
fn ray_loop_hit_2d(origin: [f64; 2], through: [f64; 2], loop_pts: &[[f64; 2]]) -> Option<[f64; 2]> {
    let dir = sub2(through, origin);
    if dot2(dir, dir) <= 1e-22 || loop_pts.len() < 3 {
        return None;
    }
    let n = loop_pts.len();
    let mut best_t = f64::INFINITY;
    for i in 0..n {
        let a = loop_pts[i];
        let b = loop_pts[(i + 1) % n];
        let e = sub2(b, a);
        let denom = cross2(dir, e);
        if denom.abs() <= 1e-16 {
            continue;
        }
        let d_oa = sub2(a, origin);
        let t = cross2(d_oa, e) / denom;
        let s = cross2(d_oa, dir) / denom;
        if t > 1e-9 && (-1e-9..=1.0 + 1e-9).contains(&s) && t < best_t {
            best_t = t;
        }
    }
    best_t.is_finite().then(|| add2(origin, mul2(dir, best_t)))
}

fn align_ccw_rings_2d(
    pts: &[[f64; 2]],
    outer_ring: &[usize],
    inner_ring: &[usize],
    hc: [f64; 2],
    chiral_sign: f64,
) -> Vec<usize> {
    let n = outer_ring.len();
    let mut best_sh = 0usize;
    let mut best_cost = f64::INFINITY;
    for sh in 0..n {
        let mut cost = 0.0_f64;
        for i in 0..n {
            let po = pts[outer_ring[i]];
            let pi = pts[inner_ring[(i + sh) % n]];
            let tie = chiral_sign * cross2(sub2(po, hc), sub2(pi, hc)) * 1e-6;
            cost += dist_sq2(po, pi) + tie;
        }
        if cost < best_cost {
            best_cost = cost;
            best_sh = sh;
        }
    }
    (0..n).map(|i| inner_ring[(i + best_sh) % n]).collect()
}

fn pick_canonical_anchors_2d(
    pts: &[[f64; 2]],
    ring: &[usize],
    d: usize,
    hc: [f64; 2],
    chiral_sign: f64,
    prefer_flat_close: bool,
) -> Option<Vec<bool>> {
    let n = ring.len();
    if d == 0 {
        return Some(vec![false; n]);
    }
    if d * 2 > n {
        return None;
    }
    let tau = std::f64::consts::TAU;
    let mut ang = vec![0.0_f64; n];
    let mut flat = vec![0.0_f64; n];
    let mut rad = vec![0.0_f64; n];
    let mut r_sum = 0.0_f64;
    for k in 0..n {
        let p = pts[ring[k]];
        let du = p[0] - hc[0];
        let dv = (p[1] - hc[1]) * chiral_sign;
        ang[k] = dv.atan2(du).rem_euclid(tau);
        let e_prev = norm2(sub2(p, pts[ring[(k + n - 1) % n]]));
        let e_next = norm2(sub2(pts[ring[(k + 1) % n]], p));
        flat[k] = dot2(e_prev, e_next);
        rad[k] = dist2(p, hc);
        r_sum += rad[k];
    }
    let r_mean = (r_sum / (n as f64)).max(1e-12);
    let ang_diff = |a: f64, b: f64| -> f64 {
        let df = (a - b).rem_euclid(tau);
        df.min(tau - df)
    };

    let mut best_sel: Option<Vec<bool>> = None;
    let mut best_tot = f64::NEG_INFINITY;
    for phase_step in 0..4 {
        let phase = (phase_step as f64) * 0.25 * tau / (d as f64);
        let mut sel = vec![false; n];
        let mut blocked = vec![false; n];
        let mut tot = 0.0_f64;
        let mut count = 0usize;
        for s in 0..d {
            let target = (phase + (s as f64) * tau / (d as f64)).rem_euclid(tau);
            let mut pick = NONE;
            let mut pick_sc = f64::NEG_INFINITY;
            for k in 0..n {
                if blocked[k] {
                    continue;
                }
                let geom = if prefer_flat_close {
                    2.2 * flat[k] - 0.8 * (rad[k] / r_mean)
                } else {
                    0.0
                };
                let sc = geom - 1.5 * ang_diff(ang[k], target) - 1e-6 * ang[k];
                if sc > pick_sc {
                    pick_sc = sc;
                    pick = k;
                }
            }
            if pick == NONE {
                break;
            }
            sel[pick] = true;
            blocked[pick] = true;
            blocked[(pick + 1) % n] = true;
            blocked[(pick + n - 1) % n] = true;
            tot += pick_sc;
            count += 1;
        }
        if count == d && tot > best_tot {
            best_tot = tot;
            best_sel = Some(sel);
        }
    }
    if best_sel.is_some() {
        return best_sel;
    }
    if d * 2 == n {
        // Exact alternating stride-2 selection (`0, 2, 4, ...` vs `1, 3, 5, ...`)
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        for k in 0..d {
            s0 += flat[2 * k] - 1e-6 * ang[2 * k];
            s1 += flat[2 * k + 1] - 1e-6 * ang[2 * k + 1];
        }
        let offset = usize::from(s1 > s0);
        let mut sel = vec![false; n];
        for k in 0..d {
            sel[2 * k + offset] = true;
        }
        return Some(sel);
    }
    None
}

/// Structured O-Grid + Non-Adjacent Diamond Transition Paver for any single-hole star-convex pocket!
/// Handles `P == M` (pure Polar O-Grid), `M > P` (inward `1 -> 3` diamond expansion rings + bore collar),
/// and `P > M` (outward `1 -> 3` diamond expansion rings + outer ring) with minimal irregular vertices
/// and identical 3D top/bottom bore alignment (`chiral_sign`).
pub(crate) fn pave_single_hole_pocket_ogrid(
    pts: &mut Vec<[f64; 2]>,
    p_outer_ccw: &[usize],
    hole_cw: &[usize],
    chiral_sign: f64,
) -> Option<Vec<[usize; 4]>> {
    let p_len = p_outer_ccw.len();
    let m_len = hole_cw.len();
    if p_len < 6 || m_len < 6 || !(p_len + m_len).is_multiple_of(2) {
        return None;
    }
    let hole_ccw: Vec<usize> = hole_cw.iter().copied().rev().collect();
    let mut hc = [0.0, 0.0];
    for &id in &hole_ccw {
        hc[0] += pts[id][0];
        hc[1] += pts[id][1];
    }
    hc[0] /= m_len as f64;
    hc[1] /= m_len as f64;

    // Both `hole_ccw` and `p_outer_ccw` must be strictly CCW star-convex around `hc`
    for i in 0..m_len {
        if cross2(sub2(pts[hole_ccw[i]], hc), sub2(pts[hole_ccw[(i + 1) % m_len]], hc)) <= 1e-12 {
            return None;
        }
    }
    for i in 0..p_len {
        if cross2(
            sub2(pts[p_outer_ccw[i]], hc),
            sub2(pts[p_outer_ccw[(i + 1) % p_len]], hc),
        ) <= 1e-12
        {
            return None;
        }
    }

    let pts_start = pts.len();
    let hole_pts: Vec<[f64; 2]> = hole_ccw.iter().map(|&id| pts[id]).collect();
    let outer_pts: Vec<[f64; 2]> = p_outer_ccw.iter().map(|&id| pts[id]).collect();
    let mut quads: Vec<[usize; 4]> = Vec::new();

    if p_len == m_len {
        let aligned_hole = align_ccw_rings_2d(pts, p_outer_ccw, &hole_ccw, hc, chiral_sign);
        let mut span_sum = 0.0_f64;
        let mut chord_sum = 0.0_f64;
        for i in 0..m_len {
            span_sum += dist2(pts[aligned_hole[i]], pts[p_outer_ccw[i]]);
            chord_sum += 0.5
                * (dist2(pts[aligned_hole[i]], pts[aligned_hole[(i + 1) % m_len]])
                    + dist2(pts[p_outer_ccw[i]], pts[p_outer_ccw[(i + 1) % m_len]]));
        }
        let rings_n = ((span_sum / m_len as f64) / (chord_sum / m_len as f64).max(1e-9))
            .round()
            .clamp(1.0, 4.0) as usize;
        let mut rings = Vec::with_capacity(rings_n + 1);
        rings.push(aligned_hole.clone());
        for r in 1..rings_n {
            let lin = (r as f64) / (rings_n as f64);
            let t = 0.80 * lin + 0.20 * lin * lin;
            let mut rr = Vec::with_capacity(m_len);
            for i in 0..m_len {
                let id = pts.len();
                pts.push(add2(
                    mul2(pts[aligned_hole[i]], 1.0 - t),
                    mul2(pts[p_outer_ccw[i]], t),
                ));
                rr.push(id);
            }
            rings.push(rr);
        }
        rings.push(p_outer_ccw.to_vec());
        for r in 0..rings_n {
            for i in 0..m_len {
                let inext = (i + 1) % m_len;
                quads.push([rings[r][i], rings[r + 1][i], rings[r + 1][inext], rings[r][inext]]);
            }
        }
    } else if m_len > p_len {
        // Step inward from `p_outer_ccw` (`p_len`) to `m_len` in `1..=3` non-adjacent diamond rings
        let mut steps = Vec::new();
        let mut sim_p = p_len;
        let mut rem = (m_len - p_len) / 2;
        while rem > 0 {
            if steps.len() >= 3 {
                pts.truncate(pts_start);
                return None;
            }
            let max_non_adj = (sim_p / 3).max(1).min(sim_p / 2);
            let d_step = if rem <= sim_p / 2 && steps.is_empty() && rem <= (sim_p * 2) / 5 {
                rem
            } else {
                rem.min(max_non_adj)
            };
            if d_step == 0 {
                pts.truncate(pts_start);
                return None;
            }
            steps.push(d_step);
            sim_p += 2 * d_step;
            rem -= d_step;
        }

        let total_layers = steps.len() + 1;
        let mut cur_outer = p_outer_ccw.to_vec();
        for (si, &d_step) in steps.iter().enumerate() {
            let cur_p = cur_outer.len();
            let Some(is_anchor) =
                pick_canonical_anchors_2d(pts, &cur_outer, d_step, hc, chiral_sign, si == 0)
            else {
                pts.truncate(pts_start);
                return None;
            };
            let next_p = cur_p + 2 * d_step;
            let rem_layers = (total_layers - si) as f64;
            let frac_step = 1.0 / rem_layers;
            let frac_wing = 0.76 * frac_step;
            let frac_tip = (1.36 * frac_step).min(0.84);

            // Build `(base_pt, radial_frac, anchor_k_if_tip)` for all `next_p` slots first,
            // then align directly with `hole_ccw` when `next_p == m_len` so inner collar spokes are orthogonal!
            let mut slot_bases: Vec<[f64; 2]> = Vec::with_capacity(next_p);
            let mut slot_fracs: Vec<f64> = Vec::with_capacity(next_p);
            for k in 0..cur_p {
                let pk = pts[cur_outer[k]];
                if !is_anchor[k] {
                    slot_bases.push(pk);
                    slot_fracs.push(frac_step);
                } else {
                    let p_prev = pts[cur_outer[(k + cur_p - 1) % cur_p]];
                    let p_next = pts[cur_outer[(k + 1) % cur_p]];
                    slot_bases.push(add2(mul2(pk, 0.72), mul2(p_prev, 0.28)));
                    slot_fracs.push(frac_wing);
                    slot_bases.push(pk);
                    slot_fracs.push(frac_tip);
                    slot_bases.push(add2(mul2(pk, 0.72), mul2(p_next, 0.28)));
                    slot_fracs.push(frac_wing);
                }
            }

            let mut slot_targets: Vec<[f64; 2]> = Vec::with_capacity(next_p);
            if next_p == m_len {
                let mut best_sh = 0usize;
                let mut best_cost = f64::INFINITY;
                for sh in 0..m_len {
                    let mut cost = 0.0_f64;
                    for (a, &po) in slot_bases.iter().enumerate() {
                        let pi = pts[hole_ccw[(a + sh) % m_len]];
                        let tie = chiral_sign * cross2(sub2(po, hc), sub2(pi, hc)) * 1e-6;
                        cost += dist_sq2(po, pi) + tie;
                    }
                    if cost < best_cost {
                        best_cost = cost;
                        best_sh = sh;
                    }
                }
                for a in 0..m_len {
                    slot_targets.push(pts[hole_ccw[(a + best_sh) % m_len]]);
                }
            } else {
                for &b_pt in &slot_bases {
                    let Some(ph) = ray_loop_hit_2d(hc, b_pt, &hole_pts) else {
                        pts.truncate(pts_start);
                        return None;
                    };
                    slot_targets.push(ph);
                }
            }

            let mut w_start = vec![NONE; cur_p];
            let mut w_end = vec![NONE; cur_p];
            let mut mid_ring = Vec::with_capacity(next_p);
            let mut cursor = 0usize;
            for k in 0..cur_p {
                if !is_anchor[k] {
                    let b = slot_bases[cursor];
                    let tg = slot_targets[cursor];
                    let f = slot_fracs[cursor];
                    cursor += 1;
                    let id = pts.len();
                    pts.push(add2(mul2(b, 1.0 - f), mul2(tg, f)));
                    w_start[k] = id;
                    w_end[k] = id;
                    mid_ring.push(id);
                } else {
                    let mut ids = [NONE; 3];
                    for item in &mut ids {
                        let b = slot_bases[cursor];
                        let tg = slot_targets[cursor];
                        let f = slot_fracs[cursor];
                        cursor += 1;
                        let id = pts.len();
                        pts.push(add2(mul2(b, 1.0 - f), mul2(tg, f)));
                        *item = id;
                        mid_ring.push(id);
                    }
                    w_start[k] = ids[0];
                    w_end[k] = ids[2];
                    quads.push([ids[0], cur_outer[k], ids[2], ids[1]]);
                }
            }
            for k in 0..cur_p {
                let kn = (k + 1) % cur_p;
                quads.push([w_end[k], cur_outer[k], cur_outer[kn], w_start[kn]]);
            }
            cur_outer = mid_ring;
        }

        // Final `M -> M` pure valence-4 O-grid collar onto `hole_ccw`
        let aligned_hole = align_ccw_rings_2d(pts, &cur_outer, &hole_ccw, hc, chiral_sign);
        for i in 0..m_len {
            let inext = (i + 1) % m_len;
            quads.push([
                aligned_hole[i],
                cur_outer[i],
                cur_outer[inext],
                aligned_hole[inext],
            ]);
        }
    } else {
        // `p_len > m_len`: step outward from `hole_ccw` (`m_len`) to `p_len` in `1..=3` diamond rings
        let mut steps = Vec::new();
        let mut sim_m = m_len;
        let mut rem = (p_len - m_len) / 2;
        while rem > 0 {
            if steps.len() >= 3 {
                pts.truncate(pts_start);
                return None;
            }
            let max_non_adj = (sim_m / 3).max(1).min(sim_m / 2);
            let d_step = if rem <= (sim_m * 2) / 5 && steps.is_empty() {
                rem
            } else {
                rem.min(max_non_adj)
            };
            if d_step == 0 {
                pts.truncate(pts_start);
                return None;
            }
            steps.push(d_step);
            sim_m += 2 * d_step;
            rem -= d_step;
        }

        let total_layers = steps.len() + 1;
        let mut cur_inner = hole_ccw;
        for (si, &d_step) in steps.iter().enumerate() {
            let cur_m = cur_inner.len();
            let Some(is_anchor) =
                pick_canonical_anchors_2d(pts, &cur_inner, d_step, hc, chiral_sign, false)
            else {
                pts.truncate(pts_start);
                return None;
            };
            let next_m = cur_m + 2 * d_step;
            let rem_layers = (total_layers - si) as f64;
            let frac_step = 1.0 / rem_layers;
            let frac_wing = 0.78 * frac_step;
            let frac_tip = (1.35 * frac_step).min(0.84);

            let mut slot_bases: Vec<[f64; 2]> = Vec::with_capacity(next_m);
            let mut slot_fracs: Vec<f64> = Vec::with_capacity(next_m);
            for k in 0..cur_m {
                let pk = pts[cur_inner[k]];
                if !is_anchor[k] {
                    slot_bases.push(pk);
                    slot_fracs.push(frac_step);
                } else {
                    let p_prev = pts[cur_inner[(k + cur_m - 1) % cur_m]];
                    let p_next = pts[cur_inner[(k + 1) % cur_m]];
                    slot_bases.push(add2(mul2(pk, 0.74), mul2(p_prev, 0.26)));
                    slot_fracs.push(frac_wing);
                    slot_bases.push(pk);
                    slot_fracs.push(frac_tip);
                    slot_bases.push(add2(mul2(pk, 0.74), mul2(p_next, 0.26)));
                    slot_fracs.push(frac_wing);
                }
            }

            let mut slot_targets: Vec<[f64; 2]> = Vec::with_capacity(next_m);
            if next_m == p_len {
                let mut best_sh = 0usize;
                let mut best_cost = f64::INFINITY;
                for sh in 0..p_len {
                    let mut cost = 0.0_f64;
                    for (a, &pi) in slot_bases.iter().enumerate() {
                        let po = pts[p_outer_ccw[(a + sh) % p_len]];
                        let tie = chiral_sign * cross2(sub2(po, hc), sub2(pi, hc)) * 1e-6;
                        cost += dist_sq2(po, pi) + tie;
                    }
                    if cost < best_cost {
                        best_cost = cost;
                        best_sh = sh;
                    }
                }
                for a in 0..p_len {
                    slot_targets.push(pts[p_outer_ccw[(a + best_sh) % p_len]]);
                }
            } else {
                for &b_pt in &slot_bases {
                    let Some(po) = ray_loop_hit_2d(hc, b_pt, &outer_pts) else {
                        pts.truncate(pts_start);
                        return None;
                    };
                    slot_targets.push(po);
                }
            }

            let mut w_start = vec![NONE; cur_m];
            let mut w_end = vec![NONE; cur_m];
            let mut mid_ring = Vec::with_capacity(next_m);
            let mut cursor = 0usize;
            for k in 0..cur_m {
                if !is_anchor[k] {
                    let b = slot_bases[cursor];
                    let tg = slot_targets[cursor];
                    let f = slot_fracs[cursor];
                    cursor += 1;
                    let id = pts.len();
                    pts.push(add2(mul2(b, 1.0 - f), mul2(tg, f)));
                    w_start[k] = id;
                    w_end[k] = id;
                    mid_ring.push(id);
                } else {
                    let mut ids = [NONE; 3];
                    for item in &mut ids {
                        let b = slot_bases[cursor];
                        let tg = slot_targets[cursor];
                        let f = slot_fracs[cursor];
                        cursor += 1;
                        let id = pts.len();
                        pts.push(add2(mul2(b, 1.0 - f), mul2(tg, f)));
                        *item = id;
                        mid_ring.push(id);
                    }
                    w_start[k] = ids[0];
                    w_end[k] = ids[2];
                    quads.push([cur_inner[k], ids[0], ids[1], ids[2]]);
                }
            }
            for k in 0..cur_m {
                let kn = (k + 1) % cur_m;
                quads.push([cur_inner[k], w_end[k], w_start[kn], cur_inner[kn]]);
            }
            cur_inner = mid_ring;
        }

        let aligned_inner = align_ccw_rings_2d(pts, p_outer_ccw, &cur_inner, hc, chiral_sign);
        for i in 0..p_len {
            let inext = (i + 1) % p_len;
            quads.push([
                aligned_inner[i],
                p_outer_ccw[i],
                p_outer_ccw[inext],
                aligned_inner[inext],
            ]);
        }
    }

    winslow_fair_2d(pts, pts_start, &quads, 16);
    if !quads
        .iter()
        .all(|&q| quad_is_strictly_convex_2d(pts, q, 1.5, 178.5))
    {
        pts.truncate(pts_start);
        return None;
    }
    Some(quads)
}

/// Multi-hole / general planar cap paver:
/// 1. Axis-aligned `N_u x N_v` Cartesian grid core + decoupled single-hole O-Grid / diamond pockets.
/// 2. Concentric valence-4 O-grid collars + 2D CDT & loop-aligned pure-quad pairing on general domains.
fn pave_multi_hole_cap(
    pts: &mut Vec<[f64; 2]>,
    outer_ccw: &[usize],
    holes_cw: &[Vec<usize>],
    h_ideal: f64,
    chiral_sign: f64,
) -> Option<Vec<[usize; 4]>> {
    let mut quads: Vec<[usize; 4]> = Vec::new();

    // Stage A: Structured `N_u x N_v` Cartesian grid core directly around raw holes (`margin = 0.20 * du`)
    // so each separated bore sits inside its own rectangular Cartesian cutout paved by `pave_single_hole_pocket_ogrid`!
    let pts_cp = pts.len();
    if let Some(pockets) = try_emit_cartesian_grid_core(pts, outer_ccw, holes_cw, 0.20, &mut quads) {
        let mut all_ok = true;
        for (p_outer, p_holes) in &pockets {
            if p_holes.len() == 1 {
                if let Some(pq) = pave_single_hole_pocket_ogrid(pts, p_outer, &p_holes[0], chiral_sign) {
                    quads.extend_from_slice(&pq);
                    continue;
                }
            }
            let collared = grow_hole_collars_2d(pts, p_outer, p_holes, &mut quads);
            if let Some(pq) = pave_2d_pocket_all_quads(pts, p_outer, &collared, h_ideal) {
                quads.extend_from_slice(&pq);
            } else {
                all_ok = false;
                break;
            }
        }
        if all_ok {
            return Some(quads);
        }
        pts.truncate(pts_cp);
        quads.clear();
    }

    // Stage A1b: Generalized Cartesian grid core for beveled/filleted rectilinear CAD plates
    // and plates combining rectangular lug cutouts with circular bolt bores (e.g. `hinge` plates)!
    let pts_cp_bev = pts.len();
    if let Some(pockets) =
        try_emit_beveled_cartesian_grid_core(pts, outer_ccw, holes_cw, 0.20, &mut quads)
    {
        let mut all_ok = true;
        for (p_outer, p_holes) in &pockets {
            if p_holes.len() == 1 {
                if let Some(pq) =
                    pave_single_hole_pocket_ogrid(pts, p_outer, &p_holes[0], chiral_sign)
                {
                    quads.extend_from_slice(&pq);
                    continue;
                }
            }
            let collared = grow_hole_collars_2d(pts, p_outer, p_holes, &mut quads);
            if let Some(pq) = pave_2d_pocket_all_quads(pts, p_outer, &collared, h_ideal) {
                quads.extend_from_slice(&pq);
            } else {
                all_ok = false;
                break;
            }
        }
        if all_ok {
            return Some(quads);
        }
        pts.truncate(pts_cp_bev);
        quads.clear();
    }

    // Stage A2: Multi-Hole Circular Annular Flange (`hub_6bolt` / bolt-circle flanges):
    // Periodic `M x K_r` log-radial polar grid + decoupled conformal log-polar O-Grid bolt pockets!
    let pts_cp2 = pts.len();
    if let Some(ann_quads) =
        try_pave_annular_polar_multi_hole(pts, outer_ccw, holes_cw, h_ideal, chiral_sign)
    {
        return Some(ann_quads);
    }
    pts.truncate(pts_cp2);
    quads.clear();

    // Stage B: Non-rectangular outer contour (or Stage A fallback) — grow concentric O-grid collars first
    let active_holes_cw = grow_hole_collars_2d(pts, outer_ccw, holes_cw, &mut quads);
    if active_holes_cw.len() == 1 {
        if let Some(pq) = pave_single_hole_pocket_ogrid(pts, outer_ccw, &active_holes_cw[0], chiral_sign) {
            quads.extend_from_slice(&pq);
            return Some(quads);
        }
    }
    let pq = pave_2d_pocket_all_quads(pts, outer_ccw, &active_holes_cw, h_ideal)?;
    quads.extend_from_slice(&pq);
    Some(quads)
}

/// Detect a subdivided axis-aligned rectilinear outer polygon `(xs[0..=nu] x ys[0..=nv])`
/// (rectangles, L-plates, U-channels, T-brackets, notched CAD plates), emit all safe interior `90°`
/// Cartesian grid cells directly as quads, and return simply-connected, even-parity pocket domains!
#[allow(clippy::type_complexity)]
fn try_emit_cartesian_grid_core(
    pts: &mut Vec<[f64; 2]>,
    outer_ccw: &[usize],
    holes_cw: &[Vec<usize>],
    margin_factor: f64,
    quads_out: &mut Vec<[usize; 4]>,
) -> Option<Vec<(Vec<usize>, Vec<Vec<usize>>)>> {
    if outer_ccw.len() < 12 {
        return None;
    }
    let outer_poly_pts: Vec<[f64; 2]> = outer_ccw.iter().map(|&id| pts[id]).collect();
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for &p in &outer_poly_pts {
        u_min = u_min.min(p[0]);
        u_max = u_max.max(p[0]);
        v_min = v_min.min(p[1]);
        v_max = v_max.max(p[1]);
    }
    let w = u_max - u_min;
    let h = v_max - v_min;
    let tol = 1e-3 * (w + h);
    if w <= 1e-6 || h <= 1e-6 {
        return None;
    }

    // Verify every outer boundary segment is axis-aligned and build deduplicated `(xs, ys)` grid lines
    for i in 0..outer_poly_pts.len() {
        let a = outer_poly_pts[i];
        let b = outer_poly_pts[(i + 1) % outer_poly_pts.len()];
        if (b[0] - a[0]).abs() > tol && (b[1] - a[1]).abs() > tol {
            return None;
        }
    }
    let mut raw_xs: Vec<f64> = outer_poly_pts.iter().map(|p| p[0]).collect();
    let mut raw_ys: Vec<f64> = outer_poly_pts.iter().map(|p| p[1]).collect();
    raw_xs.sort_by(f64::total_cmp);
    raw_ys.sort_by(f64::total_cmp);
    let mut xs: Vec<f64> = Vec::new();
    let mut ys: Vec<f64> = Vec::new();
    for x in raw_xs {
        if xs.last().is_none_or(|&last| (x - last).abs() > tol) {
            xs.push(x);
        }
    }
    for y in raw_ys {
        if ys.last().is_none_or(|&last| (y - last).abs() > tol) {
            ys.push(y);
        }
    }
    if xs.len() < 5 || ys.len() < 5 || xs.len() > 65 || ys.len() > 65 {
        return None;
    }
    let nu = xs.len() - 1;
    let nv = ys.len() - 1;

    let find_coord = |arr: &[f64], val: f64| -> Option<usize> {
        arr.iter().position(|&c| (c - val).abs() <= 1.5 * tol)
    };
    let mut g_vid = vec![vec![NONE; nv + 1]; nu + 1];
    let mut outer_gpos = Vec::with_capacity(outer_ccw.len());
    for &id in outer_ccw {
        let p = pts[id];
        let gi = find_coord(&xs, p[0])?;
        let gj = find_coord(&ys, p[1])?;
        if g_vid[gi][gj] != NONE {
            return None;
        }
        g_vid[gi][gj] = id;
        outer_gpos.push((gi, gj));
    }
    // Every consecutive outer boundary edge must step by 1 single grid interval (`|d_gi| + |d_gj| == 1`)!
    for i in 0..outer_gpos.len() {
        let (i0, j0) = outer_gpos[i];
        let (i1, j1) = outer_gpos[(i + 1) % outer_gpos.len()];
        let manhattan = i0.abs_diff(i1) + j0.abs_diff(j1);
        if manhattan != 1 {
            return None;
        }
    }

    let mut min_step = f64::INFINITY;
    for w_x in xs.windows(2) {
        min_step = min_step.min(w_x[1] - w_x[0]);
    }
    for w_y in ys.windows(2) {
        min_step = min_step.min(w_y[1] - w_y[0]);
    }
    let holes_ccw_pts: Vec<Vec<[f64; 2]>> = holes_cw
        .iter()
        .map(|hcw| hcw.iter().rev().map(|&id| pts[id]).collect())
        .collect();
    let margin = margin_factor * min_step;

    let mut in_domain = vec![vec![false; nv]; nu];
    let mut active = vec![vec![false; nv]; nu];
    for i in 0..nu {
        let x0 = xs[i];
        let x1 = xs[i + 1];
        for j in 0..nv {
            let y0 = ys[j];
            let y1 = ys[j + 1];
            let center = [0.5 * (x0 + x1), 0.5 * (y0 + y1)];
            if !point_in_poly_2d(center, &outer_poly_pts) {
                continue;
            }
            in_domain[i][j] = true;
            let corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
            let mut ok = true;
            for hpoly in &holes_ccw_pts {
                if point_in_poly_2d(center, hpoly)
                    || corners.iter().any(|&c| point_in_poly_2d(c, hpoly))
                    || point_in_poly_2d(hpoly[0], &corners)
                    || loop_min_dist_2d(&corners, hpoly) < margin
                {
                    ok = false;
                    break;
                }
            }
            active[i][j] = ok;
        }
    }

    // Planar Grid Duality stabilization on `in_domain` cells (`!in_domain` is solid exterior):
    // `is_pocket(i, j) == in_domain[i][j] && !act[i][j]`.
    let stabilize_active = |act: &mut Vec<Vec<bool>>| {
        loop {
            let mut changed = false;
            let mut ext_reach = vec![vec![false; nv]; nu];
            let mut bfs = VecDeque::new();
            for i in 0..nu {
                for j in 0..nv {
                    if !in_domain[i][j] || !act[i][j] {
                        continue;
                    }
                    let touches_ext = i == 0
                        || i + 1 == nu
                        || j == 0
                        || j + 1 == nv
                        || !in_domain[i - 1][j]
                        || !in_domain[i + 1][j]
                        || !in_domain[i][j - 1]
                        || !in_domain[i][j + 1];
                    if touches_ext {
                        ext_reach[i][j] = true;
                        bfs.push_back((i, j));
                    }
                }
            }
            while let Some((ci, cj)) = bfs.pop_front() {
                for (di, dj) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let ni = ci as isize + di;
                    let nj = cj as isize + dj;
                    if ni >= 0 && ni < nu as isize && nj >= 0 && nj < nv as isize {
                        let (ui, uj) = (ni as usize, nj as usize);
                        if in_domain[ui][uj] && act[ui][uj] && !ext_reach[ui][uj] {
                            ext_reach[ui][uj] = true;
                            bfs.push_back((ui, uj));
                        }
                    }
                }
            }
            for i in 0..nu {
                for j in 0..nv {
                    if in_domain[i][j] && act[i][j] && !ext_reach[i][j] {
                        act[i][j] = false;
                        changed = true;
                    }
                }
            }
            for i in 1..nu {
                for j in 1..nv {
                    let p00 = in_domain[i - 1][j - 1] && !act[i - 1][j - 1];
                    let p10 = in_domain[i][j - 1] && !act[i][j - 1];
                    let p11 = in_domain[i][j] && !act[i][j];
                    let p01 = in_domain[i - 1][j] && !act[i - 1][j];
                    if p10 && p01 && !p00 && !p11 {
                        if in_domain[i][j] && act[i][j] {
                            act[i][j] = false;
                            changed = true;
                        } else if in_domain[i - 1][j - 1] && act[i - 1][j - 1] {
                            act[i - 1][j - 1] = false;
                            changed = true;
                        }
                    } else if p00 && p11 && !p10 && !p01 {
                        if in_domain[i][j - 1] && act[i][j - 1] {
                            act[i][j - 1] = false;
                            changed = true;
                        } else if in_domain[i - 1][j] && act[i - 1][j] {
                            act[i - 1][j] = false;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
    };
    stabilize_active(&mut active);

    // Pair odd-vertex-count hole pockets inside `in_domain` via shortest BFS path of `in_domain` cells
    for _merge_pass in 0..holes_cw.len() {
        let mut comp_id = vec![vec![NONE; nv]; nu];
        let mut comp_cells: Vec<Vec<(usize, usize)>> = Vec::new();
        for si in 0..nu {
            for sj in 0..nv {
                if !in_domain[si][sj] || active[si][sj] || comp_id[si][sj] != NONE {
                    continue;
                }
                let cid = comp_cells.len();
                let mut cells = Vec::new();
                let mut q = VecDeque::new();
                comp_id[si][sj] = cid;
                q.push_back((si, sj));
                while let Some((ci, cj)) = q.pop_front() {
                    cells.push((ci, cj));
                    for (di, dj) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                        let ni = ci as isize + di;
                        let nj = cj as isize + dj;
                        if ni >= 0 && ni < nu as isize && nj >= 0 && nj < nv as isize {
                            let (ui, uj) = (ni as usize, nj as usize);
                            if in_domain[ui][uj] && !active[ui][uj] && comp_id[ui][uj] == NONE {
                                comp_id[ui][uj] = cid;
                                q.push_back((ui, uj));
                            }
                        }
                    }
                }
                comp_cells.push(cells);
            }
        }
        let mut comp_odd = vec![0usize; comp_cells.len()];
        for hcw in holes_cw {
            let hp = pts[hcw[0]];
            let hi = xs
                .windows(2)
                .position(|wx| hp[0] >= wx[0] - tol && hp[0] <= wx[1] + tol)
                .unwrap_or(0);
            let hj = ys
                .windows(2)
                .position(|wy| hp[1] >= wy[0] - tol && hp[1] <= wy[1] + tol)
                .unwrap_or(0);
            let cid = comp_id[hi][hj];
            if cid != NONE {
                comp_odd[cid] ^= hcw.len() & 1;
            }
        }
        let odd_cids: Vec<usize> = (0..comp_cells.len()).filter(|&c| comp_odd[c] == 1).collect();
        if odd_cids.len() < 2 {
            break;
        }
        // Shortest `in_domain` cell path from `odd_cids[0]` to `odd_cids[1]`
        let start_cell = comp_cells[odd_cids[0]][0];
        let target_cid = odd_cids[1];
        let mut parent = vec![vec![(NONE, NONE); nv]; nu];
        let mut q = VecDeque::new();
        parent[start_cell.0][start_cell.1] = start_cell;
        q.push_back(start_cell);
        let mut hit = None;
        while let Some((ci, cj)) = q.pop_front() {
            if comp_id[ci][cj] == target_cid {
                hit = Some((ci, cj));
                break;
            }
            for (di, dj) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let ni = ci as isize + di;
                let nj = cj as isize + dj;
                if ni >= 0 && ni < nu as isize && nj >= 0 && nj < nv as isize {
                    let (ui, uj) = (ni as usize, nj as usize);
                    if in_domain[ui][uj] && parent[ui][uj].0 == NONE {
                        parent[ui][uj] = (ci, cj);
                        q.push_back((ui, uj));
                    }
                }
            }
        }
        let Some(mut cur_c) = hit else {
            break;
        };
        while cur_c != start_cell {
            active[cur_c.0][cur_c.1] = false;
            cur_c = parent[cur_c.0][cur_c.1];
        }
        stabilize_active(&mut active);
    }

    let active_cnt: usize = (0..nu)
        .map(|i| (0..nv).filter(|&j| in_domain[i][j] && active[i][j]).count())
        .sum();
    if active_cnt < 4 {
        return None;
    }

    for i in 0..nu {
        for j in 0..nv {
            if !in_domain[i][j] || !active[i][j] {
                continue;
            }
            for &(ci, cj) in &[(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)] {
                if g_vid[ci][cj] == NONE {
                    let id = pts.len();
                    pts.push([xs[ci], ys[cj]]);
                    g_vid[ci][cj] = id;
                }
            }
        }
    }

    let is_pocket = |ci: isize, cj: isize| -> bool {
        ci >= 0
            && ci < nu as isize
            && cj >= 0
            && cj < nv as isize
            && in_domain[ci as usize][cj as usize]
            && !active[ci as usize][cj as usize]
    };

    let mut visited = vec![vec![false; nv]; nu];
    let mut pockets: Vec<(Vec<usize>, Vec<Vec<usize>>)> = Vec::new();
    let mut assigned_hole = vec![false; holes_cw.len()];

    for si in 0..nu {
        for sj in 0..nv {
            if !in_domain[si][sj] || active[si][sj] || visited[si][sj] {
                continue;
            }
            let mut cells = Vec::new();
            let mut q = VecDeque::new();
            visited[si][sj] = true;
            q.push_back((si, sj));
            while let Some((ci, cj)) = q.pop_front() {
                cells.push((ci, cj));
                for (di, dj) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let ni = ci as isize + di;
                    let nj = cj as isize + dj;
                    if is_pocket(ni, nj) {
                        let (ui, uj) = (ni as usize, nj as usize);
                        if !visited[ui][uj] {
                            visited[ui][uj] = true;
                            q.push_back((ui, uj));
                        }
                    }
                }
            }

            let mut next_node = fx_map::<usize, usize>(cells.len() * 2);
            let mut in_deg = fx_map::<usize, u32>(cells.len() * 2);
            for &(ci, cj) in &cells {
                let ici = ci as isize;
                let icj = cj as isize;
                let sides = [
                    (!is_pocket(ici, icj - 1), (ci, cj), (ci + 1, cj)),
                    (!is_pocket(ici + 1, icj), (ci + 1, cj), (ci + 1, cj + 1)),
                    (!is_pocket(ici, icj + 1), (ci + 1, cj + 1), (ci, cj + 1)),
                    (!is_pocket(ici - 1, icj), (ci, cj + 1), (ci, cj)),
                ];
                for (is_bdy, (u0, v0), (u1, v1)) in sides {
                    if is_bdy {
                        let id0 = g_vid[u0][v0];
                        let id1 = g_vid[u1][v1];
                        if id0 == NONE || id1 == NONE || next_node.insert(id0, id1).is_some() {
                            return None;
                        }
                        *in_deg.entry(id1).or_insert(0) += 1;
                    }
                }
            }
            for (&v, &d) in &in_deg {
                if d != 1 || !next_node.contains_key(&v) {
                    return None;
                }
            }
            let mut min_start = NONE;
            for &k in next_node.keys() {
                if k < min_start {
                    min_start = k;
                }
            }
            if min_start == NONE {
                return None;
            }
            let mut p_outer = Vec::with_capacity(next_node.len());
            let mut cur = min_start;
            let mut seen = fx_map::<usize, bool>(next_node.len());
            while !seen.contains_key(&cur) {
                seen.insert(cur, true);
                p_outer.push(cur);
                cur = *next_node.get(&cur)?;
            }
            if cur != min_start || p_outer.len() != next_node.len() {
                return None;
            }
            let p_outer_pts: Vec<[f64; 2]> = p_outer.iter().map(|&id| pts[id]).collect();
            if signed_poly_area_2d(&p_outer_pts) <= 1e-12 {
                return None;
            }

            let mut p_holes = Vec::new();
            for (hi, hcw) in holes_cw.iter().enumerate() {
                if !assigned_hole[hi] && point_in_poly_2d(pts[hcw[0]], &p_outer_pts) {
                    assigned_hole[hi] = true;
                    p_holes.push(hcw.clone());
                }
            }
            let bdy_sum = p_outer.len() + p_holes.iter().map(Vec::len).sum::<usize>();
            if !bdy_sum.is_multiple_of(2) {
                return None;
            }
            pockets.push((p_outer, p_holes));
        }
    }

    if assigned_hole.iter().any(|&a| !a) {
        return None;
    }

    for i in 0..nu {
        for j in 0..nv {
            if in_domain[i][j] && active[i][j] {
                quads_out.push([
                    g_vid[i][j],
                    g_vid[i + 1][j],
                    g_vid[i + 1][j + 1],
                    g_vid[i][j + 1],
                ]);
            }
        }
    }
    Some(pockets)
}

/// Generalized `N_u x N_v` Cartesian grid paver for beveled/filleted rectilinear CAD plates
/// (`bevel(vertical, r, segs=k)`) and plates mixing grid-aligned rectangular lug cutouts with
/// circular bores:
/// - Snaps axis-aligned outer straight edges (`>= 45%` of perimeter) and axis-aligned rectangular
///   interior cutouts directly onto `(xs, ys)`.
/// - Subdivides free bevel-margin intervals at their midpoints when an odd-segment (`segs=3, 5, ...`)
///   corner fillet is present so each corner fillet sector has local even boundary parity (`6` edges).
/// - Uses exact signed half-edge homology `d(Omega \ U Q_k) = d(Omega) - sum d(Q_k)` to extract
///   pinch-free, even-parity O-grid bore pockets and corner fillet sectors!
#[allow(clippy::type_complexity)]
fn try_emit_beveled_cartesian_grid_core(
    pts: &mut Vec<[f64; 2]>,
    outer_ccw: &[usize],
    holes_cw: &[Vec<usize>],
    margin_factor: f64,
    quads_out: &mut Vec<[usize; 4]>,
) -> Option<Vec<(Vec<usize>, Vec<Vec<usize>>)>> {
    let n_out = outer_ccw.len();
    if n_out < 10 {
        return None;
    }
    let outer_poly_pts: Vec<[f64; 2]> = outer_ccw.iter().map(|&id| pts[id]).collect();
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for &p in &outer_poly_pts {
        u_min = u_min.min(p[0]);
        u_max = u_max.max(p[0]);
        v_min = v_min.min(p[1]);
        v_max = v_max.max(p[1]);
    }
    let w = u_max - u_min;
    let h = v_max - v_min;
    let tol = 1e-3 * (w + h);
    if w <= 1e-6 || h <= 1e-6 {
        return None;
    }

    let mut raw_xs: Vec<f64> = Vec::with_capacity(n_out * 2);
    let mut raw_ys: Vec<f64> = Vec::with_capacity(n_out * 2);
    let mut horiz_bdy_segs: Vec<(f64, f64, f64)> = Vec::new();
    let mut vert_bdy_segs: Vec<(f64, f64, f64)> = Vec::new();
    let mut outer_is_axis = vec![false; n_out];
    let mut axis_perim = 0.0_f64;
    let mut total_perim = 0.0_f64;
    let mut has_horiz = false;
    let mut has_vert = false;

    for i in 0..n_out {
        let a = outer_poly_pts[i];
        let b = outer_poly_pts[(i + 1) % n_out];
        let du = (b[0] - a[0]).abs();
        let dv = (b[1] - a[1]).abs();
        let len = du.hypot(dv);
        total_perim += len;
        if dv <= tol && du > 0.25 * tol {
            outer_is_axis[i] = true;
            has_horiz = true;
            axis_perim += len;
            raw_xs.extend_from_slice(&[a[0], b[0]]);
            raw_ys.extend_from_slice(&[a[1], b[1]]);
            horiz_bdy_segs.push((0.5 * (a[1] + b[1]), a[0].min(b[0]), a[0].max(b[0])));
        } else if du <= tol && dv > 0.25 * tol {
            outer_is_axis[i] = true;
            has_vert = true;
            axis_perim += len;
            raw_xs.extend_from_slice(&[a[0], b[0]]);
            raw_ys.extend_from_slice(&[a[1], b[1]]);
            vert_bdy_segs.push((0.5 * (a[0] + b[0]), a[1].min(b[1]), a[1].max(b[1])));
        }
    }
    if total_perim <= 1e-9 || !has_horiz || !has_vert || axis_perim < 0.45 * total_perim {
        return None;
    }

    for hcw in holes_cw {
        if hcw.len() < 4 {
            continue;
        }
        let all_axis = (0..hcw.len()).all(|k| {
            let a = pts[hcw[k]];
            let b = pts[hcw[(k + 1) % hcw.len()]];
            (b[0] - a[0]).abs() <= tol || (b[1] - a[1]).abs() <= tol
        });
        if all_axis {
            for k in 0..hcw.len() {
                let a = pts[hcw[k]];
                let b = pts[hcw[(k + 1) % hcw.len()]];
                raw_xs.push(a[0]);
                raw_ys.push(a[1]);
                if (b[1] - a[1]).abs() <= tol {
                    horiz_bdy_segs.push((0.5 * (a[1] + b[1]), a[0].min(b[0]), a[0].max(b[0])));
                } else {
                    vert_bdy_segs.push((0.5 * (a[0] + b[0]), a[1].min(b[1]), a[1].max(b[1])));
                }
            }
        }
    }

    raw_xs.sort_by(f64::total_cmp);
    raw_ys.sort_by(f64::total_cmp);
    let mut xs: Vec<f64> = Vec::new();
    let mut ys: Vec<f64> = Vec::new();
    for x in raw_xs {
        if xs.last().is_none_or(|&last| (x - last).abs() > 1.5 * tol) {
            xs.push(x);
        }
    }
    for y in raw_ys {
        if ys.last().is_none_or(|&last| (y - last).abs() > 1.5 * tol) {
            ys.push(y);
        }
    }
    if xs.len() < 4 || ys.len() < 4 {
        return None;
    }

    // Detect odd-segment corner bevel chains (e.g. `segs=3`) and split the unspanned bevel-margin
    // interval `[xs[i], xs[i+1]]` (or `[ys[j], ys[j+1]]`) at its midpoint so each beveled corner
    // sector has local EVEN parity (`6` edges instead of `5`) without needing cross-plate corridors!
    if let Some(first_axis) = outer_is_axis.iter().position(|&f| f) {
        let mut split_x_mid = vec![false; xs.len() - 1];
        let mut split_y_mid = vec![false; ys.len() - 1];
        let mut step = 0usize;
        while step < n_out {
            let idx = (first_axis + step) % n_out;
            if outer_is_axis[idx] {
                step += 1;
                continue;
            }
            let chain_start_v = idx;
            let mut chain_edges = 0usize;
            while step < n_out && !outer_is_axis[(first_axis + step) % n_out] {
                chain_edges += 1;
                step += 1;
            }
            let chain_end_v = (chain_start_v + chain_edges) % n_out;
            if chain_edges % 2 == 1 {
                let pa = outer_poly_pts[chain_start_v];
                let pb = outer_poly_pts[chain_end_v];
                let x_lo = pa[0].min(pb[0]);
                let x_hi = pa[0].max(pb[0]);
                let y_lo = pa[1].min(pb[1]);
                let y_hi = pa[1].max(pb[1]);
                let x_free_iv = (0..xs.len() - 1).find(|&xi| {
                    (xs[xi] - x_lo).abs() <= 1.8 * tol
                        && (xs[xi + 1] - x_hi).abs() <= 1.8 * tol
                        && xs[xi + 1] - xs[xi] > 4.0 * tol
                        && !horiz_bdy_segs
                            .iter()
                            .any(|&(_, h0, h1)| h0 < xs[xi + 1] - 1.5 * tol && h1 > xs[xi] + 1.5 * tol)
                });
                if let Some(xi) = x_free_iv {
                    split_x_mid[xi] = true;
                } else if let Some(yj) = (0..ys.len() - 1).find(|&yj| {
                    (ys[yj] - y_lo).abs() <= 1.8 * tol
                        && (ys[yj + 1] - y_hi).abs() <= 1.8 * tol
                        && ys[yj + 1] - ys[yj] > 4.0 * tol
                        && !vert_bdy_segs
                            .iter()
                            .any(|&(_, v0, v1)| v0 < ys[yj + 1] - 1.5 * tol && v1 > ys[yj] + 1.5 * tol)
                }) {
                    split_y_mid[yj] = true;
                }
            }
        }
        if split_x_mid.iter().any(|&s| s) {
            let mut nxs = Vec::with_capacity(xs.len() + 4);
            for i in 0..xs.len() - 1 {
                nxs.push(xs[i]);
                if split_x_mid[i] {
                    nxs.push(0.5 * (xs[i] + xs[i + 1]));
                }
            }
            nxs.push(*xs.last()?);
            xs = nxs;
        }
        if split_y_mid.iter().any(|&s| s) {
            let mut nys = Vec::with_capacity(ys.len() + 4);
            for j in 0..ys.len() - 1 {
                nys.push(ys[j]);
                if split_y_mid[j] {
                    nys.push(0.5 * (ys[j] + ys[j + 1]));
                }
            }
            nys.push(*ys.last()?);
            ys = nys;
        }
    }

    if xs.len() > 85 || ys.len() > 85 {
        return None;
    }
    let nu = xs.len() - 1;
    let nv = ys.len() - 1;
    let g_node_key = |gi: usize, gj: usize| -> usize { gi * (nv + 1) + gj };
    let find_coord = |arr: &[f64], val: f64| -> Option<usize> {
        arr.iter().position(|&c| (c - val).abs() <= 1.8 * tol)
    };

    let mut g_vid = vec![vec![NONE; nv + 1]; nu + 1];
    let mut grid_outer_dir = fx_map::<u64, bool>(n_out * 2);
    let mut grid_bdy_dir = fx_map::<u64, bool>(n_out * 2 + 32);

    for i in 0..n_out {
        let u = outer_ccw[i];
        let v = outer_ccw[(i + 1) % n_out];
        if outer_is_axis[i] {
            if let (Some(i0), Some(j0), Some(i1), Some(j1)) = (
                find_coord(&xs, pts[u][0]),
                find_coord(&ys, pts[u][1]),
                find_coord(&xs, pts[v][0]),
                find_coord(&ys, pts[v][1]),
            ) {
                if i0.abs_diff(i1) + j0.abs_diff(j1) == 1
                    && (g_vid[i0][j0] == NONE || g_vid[i0][j0] == u)
                    && (g_vid[i1][j1] == NONE || g_vid[i1][j1] == v)
                {
                    g_vid[i0][j0] = u;
                    g_vid[i1][j1] = v;
                    let dk = dir_edge_u64(g_node_key(i0, j0), g_node_key(i1, j1));
                    grid_outer_dir.insert(dk, true);
                    grid_bdy_dir.insert(dk, true);
                }
            }
        }
    }
    if grid_outer_dir.len() < 4 {
        return None;
    }

    // Identify axis-aligned interior holes (e.g. rectangular lug footprints) that lie 1-to-1 on `(xs, ys)`
    let mut is_grid_hole = vec![false; holes_cw.len()];
    for (hi, hcw) in holes_cw.iter().enumerate() {
        let hn = hcw.len();
        if hn < 4 {
            continue;
        }
        let mut h_gpos = Vec::with_capacity(hn);
        let mut ok = true;
        for &vid in hcw {
            let (Some(gi), Some(gj)) = (find_coord(&xs, pts[vid][0]), find_coord(&ys, pts[vid][1]))
            else {
                ok = false;
                break;
            };
            if g_vid[gi][gj] != NONE && g_vid[gi][gj] != vid {
                ok = false;
                break;
            }
            if h_gpos.contains(&(gi, gj)) {
                ok = false;
                break;
            }
            h_gpos.push((gi, gj));
        }
        if ok {
            for k in 0..hn {
                let (i0, j0) = h_gpos[k];
                let (i1, j1) = h_gpos[(k + 1) % hn];
                if i0.abs_diff(i1) + j0.abs_diff(j1) != 1 {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            is_grid_hole[hi] = true;
            for k in 0..hn {
                let (i0, j0) = h_gpos[k];
                let (i1, j1) = h_gpos[(k + 1) % hn];
                g_vid[i0][j0] = hcw[k];
                grid_bdy_dir.insert(dir_edge_u64(g_node_key(i0, j0), g_node_key(i1, j1)), true);
            }
        }
    }

    let mut steps: Vec<f64> = Vec::with_capacity(nu + nv);
    for wx in xs.windows(2) {
        steps.push(wx[1] - wx[0]);
    }
    for wy in ys.windows(2) {
        steps.push(wy[1] - wy[0]);
    }
    steps.sort_by(f64::total_cmp);
    let step_ref = steps[steps.len() / 2].min(steps[steps.len() / 4] * 1.6);
    let margin = margin_factor * step_ref;

    let holes_ccw_pts: Vec<Vec<[f64; 2]>> = holes_cw
        .iter()
        .map(|hcw| hcw.iter().rev().map(|&id| pts[id]).collect())
        .collect();

    let pt_poly_dist = |p: [f64; 2], poly: &[[f64; 2]]| -> f64 {
        let m = poly.len();
        let mut best_sq = f64::INFINITY;
        for k in 0..m {
            let d2 = pt_seg_dist_sq_2d(p, poly[k], poly[(k + 1) % m]);
            if d2 < best_sq {
                best_sq = d2;
            }
        }
        best_sq.sqrt()
    };
    let seg_crosses_poly = |a0: [f64; 2], a1: [f64; 2], poly: &[[f64; 2]]| -> bool {
        let m = poly.len();
        for k in 0..m {
            if segs_properly_intersect_2d(a0, a1, poly[k], poly[(k + 1) % m]) {
                return true;
            }
        }
        false
    };

    let mut in_domain = vec![vec![false; nv]; nu];
    let mut active = vec![vec![false; nv]; nu];
    let bdy_clear = 2.2 * tol;

    for i in 0..nu {
        let x0 = xs[i];
        let x1 = xs[i + 1];
        for j in 0..nv {
            let y0 = ys[j];
            let y1 = ys[j + 1];
            let center = [0.5 * (x0 + x1), 0.5 * (y0 + y1)];
            if !point_in_poly_2d(center, &outer_poly_pts) {
                continue;
            }
            if holes_ccw_pts.iter().any(|hpoly| point_in_poly_2d(center, hpoly)) {
                continue;
            }
            in_domain[i][j] = true;
            if pt_poly_dist(center, &outer_poly_pts) <= bdy_clear {
                continue;
            }

            let c_nodes = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)];
            let corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];

            // 1. Every cell corner must either be a registered `g_vid` boundary vertex or strictly interior!
            let mut corners_ok = true;
            for idx_c in 0..4 {
                let (ci, cj) = c_nodes[idx_c];
                if g_vid[ci][cj] == NONE {
                    let pc = corners[idx_c];
                    if !point_in_poly_2d(pc, &outer_poly_pts)
                        || pt_poly_dist(pc, &outer_poly_pts) <= bdy_clear
                    {
                        corners_ok = false;
                        break;
                    }
                    for (hi, hpoly) in holes_ccw_pts.iter().enumerate() {
                        if is_grid_hole[hi]
                            && (point_in_poly_2d(pc, hpoly) || pt_poly_dist(pc, hpoly) <= bdy_clear)
                        {
                            corners_ok = false;
                            break;
                        }
                    }
                    if !corners_ok {
                        break;
                    }
                }
            }
            if !corners_ok {
                continue;
            }

            // 2. Every cell side must either match `grid_bdy_dir` 1-to-1 or stay strictly interior!
            let mut sides_ok = true;
            for s in 0..4 {
                let (i0, j0) = c_nodes[s];
                let (i1, j1) = c_nodes[(s + 1) & 3];
                let dk = dir_edge_u64(g_node_key(i0, j0), g_node_key(i1, j1));
                if !grid_bdy_dir.contains_key(&dk) {
                    let p0 = corners[s];
                    let p1 = corners[(s + 1) & 3];
                    let mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
                    if !point_in_poly_2d(mid, &outer_poly_pts)
                        || pt_poly_dist(mid, &outer_poly_pts) <= 1.5 * tol
                        || seg_crosses_poly(p0, p1, &outer_poly_pts)
                    {
                        sides_ok = false;
                        break;
                    }
                    for (hi, hpoly) in holes_ccw_pts.iter().enumerate() {
                        if is_grid_hole[hi]
                            && (point_in_poly_2d(mid, hpoly)
                                || pt_poly_dist(mid, hpoly) <= 1.5 * tol
                                || seg_crosses_poly(p0, p1, hpoly))
                        {
                            sides_ok = false;
                            break;
                        }
                    }
                    if !sides_ok {
                        break;
                    }
                }
            }
            if !sides_ok {
                continue;
            }

            // 3. Clearance from free interior holes (e.g. circular bolt bores)
            let mut holes_ok = true;
            for (hi, hpoly) in holes_ccw_pts.iter().enumerate() {
                if is_grid_hole[hi] {
                    continue;
                }
                if corners.iter().any(|&c| point_in_poly_2d(c, hpoly))
                    || point_in_poly_2d(hpoly[0], &corners)
                    || loop_min_dist_2d(&corners, hpoly) < margin
                {
                    holes_ok = false;
                    break;
                }
            }
            active[i][j] = holes_ok;
        }
    }

    let prune_active_islands_and_checkerboards = |act: &mut Vec<Vec<bool>>| {
        loop {
            let mut changed = false;
            let mut ext_reach = vec![vec![false; nv]; nu];
            let mut bfs = VecDeque::new();
            for i in 0..nu {
                for j in 0..nv {
                    if !act[i][j] {
                        continue;
                    }
                    let c_nodes = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)];
                    let touches_outer_grid = (0..4).any(|s| {
                        let (i0, j0) = c_nodes[s];
                        let (i1, j1) = c_nodes[(s + 1) & 3];
                        grid_outer_dir.contains_key(&dir_edge_u64(g_node_key(i0, j0), g_node_key(i1, j1)))
                    });
                    if touches_outer_grid {
                        ext_reach[i][j] = true;
                        bfs.push_back((i, j));
                    }
                }
            }
            while let Some((ci, cj)) = bfs.pop_front() {
                for (di, dj) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let ni = ci as isize + di;
                    let nj = cj as isize + dj;
                    if ni >= 0 && ni < nu as isize && nj >= 0 && nj < nv as isize {
                        let (ui, uj) = (ni as usize, nj as usize);
                        if act[ui][uj] && !ext_reach[ui][uj] {
                            ext_reach[ui][uj] = true;
                            bfs.push_back((ui, uj));
                        }
                    }
                }
            }
            for i in 0..nu {
                for j in 0..nv {
                    if act[i][j] && !ext_reach[i][j] {
                        act[i][j] = false;
                        changed = true;
                    }
                }
            }
            for i in 1..nu {
                for j in 1..nv {
                    let a00 = act[i - 1][j - 1];
                    let a10 = act[i][j - 1];
                    let a11 = act[i][j];
                    let a01 = act[i - 1][j];
                    if a00 && a11 && !a10 && !a01 {
                        act[i][j] = false;
                        changed = true;
                    } else if a10 && a01 && !a00 && !a11 {
                        act[i][j - 1] = false;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    };

    // Stabilize active cells via exact signed half-edge homology `d(Omega \ U Q_k) = d(Omega) - sum d(Q_k)`
    let mut final_virt_coords: Vec<[f64; 2]> = Vec::new();
    let mut final_tmp_g_vid = g_vid.clone();
    let mut final_pockets: Option<Vec<(Vec<usize>, Vec<Vec<usize>>)>> = None;

    for _iter in 0..64 {
        prune_active_islands_and_checkerboards(&mut active);
        let active_cnt: usize = (0..nu)
            .map(|i| (0..nv).filter(|&j| active[i][j]).count())
            .sum();
        if active_cnt < 4 {
            return None;
        }

        let mut tmp_g_vid = g_vid.clone();
        let mut virt_coords: Vec<[f64; 2]> = Vec::new();
        for (i, act_col) in active.iter().enumerate() {
            for (j, &is_act) in act_col.iter().enumerate() {
                if !is_act {
                    continue;
                }
                for &(ci, cj) in &[(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)] {
                    if tmp_g_vid[ci][cj] == NONE {
                        let vid = pts.len() + virt_coords.len();
                        virt_coords.push([xs[ci], ys[cj]]);
                        tmp_g_vid[ci][cj] = vid;
                    }
                }
            }
        }
        let coord_of = |vid: usize| -> [f64; 2] {
            if vid < pts.len() {
                pts[vid]
            } else {
                virt_coords[vid - pts.len()]
            }
        };

        let mut he_net = fx_map::<u64, i32>(n_out + active_cnt * 4 + 32);
        let mut add_he = |u: usize, v: usize| {
            let rev = dir_edge_u64(v, u);
            if let Some(rc) = he_net.get_mut(&rev) {
                if *rc > 0 {
                    *rc -= 1;
                    return;
                }
            }
            *he_net.entry(dir_edge_u64(u, v)).or_insert(0) += 1;
        };

        for k in 0..n_out {
            add_he(outer_ccw[k], outer_ccw[(k + 1) % n_out]);
        }
        for (hi, hcw) in holes_cw.iter().enumerate() {
            if is_grid_hole[hi] {
                for k in 0..hcw.len() {
                    add_he(hcw[k], hcw[(k + 1) % hcw.len()]);
                }
            }
        }
        for (i, act_col) in active.iter().enumerate() {
            for (j, &is_act) in act_col.iter().enumerate() {
                if !is_act {
                    continue;
                }
                let q = [
                    tmp_g_vid[i][j],
                    tmp_g_vid[i + 1][j],
                    tmp_g_vid[i + 1][j + 1],
                    tmp_g_vid[i][j + 1],
                ];
                for s in 0..4 {
                    add_he(q[(s + 1) & 3], q[s]);
                }
            }
        }

        let mut out_adj = fx_map::<usize, Vec<usize>>(n_out + virt_coords.len());
        let mut in_deg = fx_map::<usize, usize>(n_out + virt_coords.len());
        for (&he, &cnt) in &he_net {
            if cnt <= 0 {
                continue;
            }
            if cnt > 1 {
                return None;
            }
            let u = (he >> 32) as usize;
            let v = (he & 0xFFFF_FFFF) as usize;
            out_adj.entry(u).or_default().push(v);
            *in_deg.entry(v).or_insert(0) += 1;
        }

        // Resolve any pinch vertex (`out_deg > 1`) by deactivating an adjacent active cell!
        let mut pinch_v = None;
        for (&u, outs) in &out_adj {
            if outs.len() != in_deg.get(&u).copied().unwrap_or(0) {
                return None;
            }
            if outs.len() > 1 && pinch_v.is_none_or(|prev| u < prev) {
                pinch_v = Some(u);
            }
        }
        if let Some(pv) = pinch_v {
            let mut deactivated = false;
            'pinch_scan: for i in 0..nu {
                for j in 0..nv {
                    if active[i][j]
                        && [
                            tmp_g_vid[i][j],
                            tmp_g_vid[i + 1][j],
                            tmp_g_vid[i + 1][j + 1],
                            tmp_g_vid[i][j + 1],
                        ]
                        .contains(&pv)
                    {
                        active[i][j] = false;
                        deactivated = true;
                        break 'pinch_scan;
                    }
                }
            }
            if !deactivated {
                return None;
            }
            continue;
        }

        // Trace disjoint simple directed boundary loops
        let mut start_keys: Vec<usize> = out_adj.keys().copied().collect();
        start_keys.sort_unstable();
        let mut visited_v = fx_map::<usize, bool>(start_keys.len());
        let mut outer_loops: Vec<(Vec<usize>, Vec<[f64; 2]>, f64)> = Vec::new();
        let mut inner_holes: Vec<Vec<usize>> = Vec::new();

        for s_v in start_keys {
            if visited_v.contains_key(&s_v) {
                continue;
            }
            let mut cyc = Vec::new();
            let mut cur = s_v;
            while !visited_v.contains_key(&cur) {
                visited_v.insert(cur, true);
                cyc.push(cur);
                cur = out_adj.get(&cur)?.first().copied()?;
            }
            if cur != s_v || cyc.len() < 3 {
                return None;
            }
            let cyc_pts: Vec<[f64; 2]> = cyc.iter().map(|&id| coord_of(id)).collect();
            let area = signed_poly_area_2d(&cyc_pts);
            if area > 1e-12 {
                outer_loops.push((cyc, cyc_pts, area));
            } else if area < -1e-12 {
                inner_holes.push(cyc);
            } else {
                return None;
            }
        }
        for (hi, hcw) in holes_cw.iter().enumerate() {
            if !is_grid_hole[hi] {
                inner_holes.push(hcw.clone());
            }
        }

        // Assign each CW inner hole loop to the tightest containing CCW `p_outer`
        let mut pocket_holes: Vec<Vec<Vec<usize>>> = vec![Vec::new(); outer_loops.len()];
        for hlp in inner_holes {
            let sample = coord_of(hlp[0]);
            let mut best_pi = None;
            let mut best_area = f64::INFINITY;
            for (pi, (_, p_pts, p_area)) in outer_loops.iter().enumerate() {
                if *p_area < best_area && point_in_poly_2d(sample, p_pts) {
                    best_area = *p_area;
                    best_pi = Some(pi);
                }
            }
            let pi = best_pi?;
            pocket_holes[pi].push(hlp);
        }

        let odd_pis: Vec<usize> = (0..outer_loops.len())
            .filter(|&pi| {
                let bdy_sum = outer_loops[pi].0.len()
                    + pocket_holes[pi].iter().map(Vec::len).sum::<usize>();
                !bdy_sum.is_multiple_of(2)
            })
            .collect();

        if odd_pis.is_empty() {
            final_virt_coords = virt_coords;
            final_tmp_g_vid = tmp_g_vid;
            final_pockets = Some(
                outer_loops
                    .into_iter()
                    .zip(pocket_holes)
                    .map(|((po, _, _), ph)| (po, ph))
                    .collect(),
            );
            break;
        }
        if odd_pis.len() == 1 {
            return None;
        }

        // Fallback odd-pocket pairing: merge `odd_pis[0]` with the nearest `odd_pis[1..]` via BFS over `in_domain`
        let pocket_touch_cells = |pi: usize| -> Vec<(usize, usize)> {
            let mut vset = fx_map::<usize, bool>(outer_loops[pi].0.len());
            for &v in &outer_loops[pi].0 {
                vset.insert(v, true);
            }
            let mut seeds = Vec::new();
            for i in 0..nu {
                for j in 0..nv {
                    if in_domain[i][j]
                        && [
                            tmp_g_vid[i][j],
                            tmp_g_vid[i + 1][j],
                            tmp_g_vid[i + 1][j + 1],
                            tmp_g_vid[i][j + 1],
                        ]
                        .iter()
                        .any(|v| vset.contains_key(v))
                    {
                        seeds.push((i, j));
                    }
                }
            }
            seeds
        };
        let src_seeds = pocket_touch_cells(odd_pis[0]);
        let mut dst_cell = vec![vec![false; nv]; nu];
        for &opi in &odd_pis[1..] {
            for (ci, cj) in pocket_touch_cells(opi) {
                dst_cell[ci][cj] = true;
            }
        }
        if src_seeds.is_empty() {
            return None;
        }
        let mut parent = vec![vec![(NONE, NONE); nv]; nu];
        let mut q = VecDeque::new();
        for &(si, sj) in &src_seeds {
            parent[si][sj] = (si, sj);
            q.push_back((si, sj));
        }
        let mut hit = None;
        while let Some((ci, cj)) = q.pop_front() {
            if dst_cell[ci][cj] {
                hit = Some((ci, cj));
                break;
            }
            for (di, dj) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let ni = ci as isize + di;
                let nj = cj as isize + dj;
                if ni >= 0 && ni < nu as isize && nj >= 0 && nj < nv as isize {
                    let (ui, uj) = (ni as usize, nj as usize);
                    if in_domain[ui][uj] && parent[ui][uj].0 == NONE {
                        parent[ui][uj] = (ci, cj);
                        q.push_back((ui, uj));
                    }
                }
            }
        }
        let mut cur_c = hit?;
        let mut deactivated_any = false;
        loop {
            if active[cur_c.0][cur_c.1] {
                active[cur_c.0][cur_c.1] = false;
                deactivated_any = true;
            }
            let p = parent[cur_c.0][cur_c.1];
            if p == cur_c {
                break;
            }
            cur_c = p;
        }
        if !deactivated_any {
            return None;
        }
    }

    let pockets = final_pockets?;
    pts.extend_from_slice(&final_virt_coords);
    for i in 0..nu {
        for j in 0..nv {
            if active[i][j] {
                quads_out.push([
                    final_tmp_g_vid[i][j],
                    final_tmp_g_vid[i + 1][j],
                    final_tmp_g_vid[i + 1][j + 1],
                    final_tmp_g_vid[i][j + 1],
                ]);
            }
        }
    }
    Some(pockets)
}

// ============================================================================
// Exact 2D Polygon-with-Holes CDT + Guaranteed 100%-Pure-Quad Pocket Paver
// ============================================================================

pub(crate) fn pave_2d_pocket_all_quads(
    pts: &mut Vec<[f64; 2]>,
    outer_ccw: &[usize],
    holes_cw: &[Vec<usize>],
    h_ideal: f64,
) -> Option<Vec<[usize; 4]>> {
    let total_bdy = outer_ccw.len() + holes_cw.iter().map(Vec::len).sum::<usize>();
    if total_bdy < 4 || !total_bdy.is_multiple_of(2) {
        return None;
    }

    let expected_tris = total_bdy + 2 * holes_cw.len() - 2;
    let mut tris_opt = None;
    for rot_deg in [0.0_f64, 3.713, -7.291, 14.83] {
        let rot_pts: Vec<[f64; 2]>;
        let pts_ref: &[[f64; 2]] = if rot_deg == 0.0 {
            pts.as_slice()
        } else {
            let (s, c) = rot_deg.to_radians().sin_cos();
            rot_pts = pts
                .iter()
                .map(|p| [p[0] * c - p[1] * s, p[0] * s + p[1] * c])
                .collect();
            rot_pts.as_slice()
        };
        if let Some(bridged) = bridge_holes_into_simple_polygon(pts_ref, outer_ccw, holes_cw) {
            if let Some(cand_tris) = ear_clip_polygon_2d(pts_ref, &bridged) {
                if cand_tris.len() == expected_tris && cand_tris.len().is_multiple_of(2) {
                    tris_opt = Some(cand_tris);
                    break;
                }
            }
        }
    }
    let mut tris = tris_opt?;

    // Lock original boundary undirected edges so flips/splits NEVER alter any pocket boundary edge!
    let mut locked_bdy = fx_map::<u64, bool>(total_bdy * 2);
    for i in 0..outer_ccw.len() {
        locked_bdy.insert(
            edge_key_u64(outer_ccw[i], outer_ccw[(i + 1) % outer_ccw.len()]),
            true,
        );
    }
    for h in holes_cw {
        for i in 0..h.len() {
            locked_bdy.insert(edge_key_u64(h[i], h[(i + 1) % h.len()]), true);
        }
    }

    // 3. Lawson 2D Delaunay edge flips + interior long-edge midpoint bisection (`+2` tris per split -> keeps `T` even!)
    lawson_delaunay_2d(pts, &mut tris, &locked_bdy, 8);
    let split_len = (1.75 * h_ideal).max(1e-6);
    for _ in 0..3 {
        if !split_long_interior_edges_2d(pts, &mut tris, &locked_bdy, split_len) {
            break;
        }
        lawson_delaunay_2d(pts, &mut tris, &locked_bdy, 6);
    }

    // 4. Pair 100% of even-count triangles into pure convex quads (with claw-unzipping & 5-quad radial pillowing!)
    pair_even_tris_to_pure_quads_2d(pts, &mut tris, &locked_bdy)
}

/// Eberly's rightmost-vertex horizontal-ray visibility hole bridging: splices `holes_cw` one by one
/// into `outer_ccw`, returning a single CCW simple polygon vertex sequence.
fn bridge_holes_into_simple_polygon(
    pts: &[[f64; 2]],
    outer_ccw: &[usize],
    holes_cw: &[Vec<usize>],
) -> Option<Vec<usize>> {
    let mut poly = outer_ccw.to_vec();
    if holes_cw.is_empty() {
        return Some(poly);
    }

    // Sort holes in descending order of maximum `x` coordinate
    let mut hole_order: Vec<(usize, usize, f64)> = holes_cw
        .iter()
        .enumerate()
        .filter_map(|(hi, h)| {
            let (hm, &vid) = h
                .iter()
                .enumerate()
                .max_by(|(_, &a), (_, &b)| pts[a][0].total_cmp(&pts[b][0]))?;
            Some((hi, hm, pts[vid][0]))
        })
        .collect();
    hole_order.sort_by(|a, b| b.2.total_cmp(&a.2));

    for (hi, hm, _) in hole_order {
        let hole = &holes_cw[hi];
        let m_vid = hole[hm];
        let m_pt = pts[m_vid];
        let vis_slot = find_visible_outer_slot_2d(pts, &poly, m_pt)?;

        let mut next_poly = Vec::with_capacity(poly.len() + hole.len() + 2);
        next_poly.extend_from_slice(&poly[..=vis_slot]);
        next_poly.extend_from_slice(&hole[hm..]);
        next_poly.extend_from_slice(&hole[..=hm]);
        next_poly.extend_from_slice(&poly[vis_slot..]);
        poly = next_poly;
    }
    Some(poly)
}

fn find_visible_outer_slot_2d(pts: &[[f64; 2]], poly: &[usize], m_pt: [f64; 2]) -> Option<usize> {
    let n = poly.len();
    let mut best_t = f64::INFINITY;
    let mut hit_edge = NONE;

    for i in 0..n {
        let a = pts[poly[i]];
        let b = pts[poly[(i + 1) % n]];
        if dist_sq2(a, b) <= 1e-22 {
            continue;
        }
        // Horizontal ray `(m_pt[0] + t, m_pt[1])`, `t >= 0`, hitting downward/upward straddling edge
        let ymin = a[1].min(b[1]);
        let ymax = a[1].max(b[1]);
        if m_pt[1] < ymin - 1e-12 || m_pt[1] > ymax + 1e-12 {
            continue;
        }
        if (b[1] - a[1]).abs() <= 1e-14 {
            // Horizontal edge at `y == m_pt[1]`
            if (a[1] - m_pt[1]).abs() <= 1e-11 {
                for &(slot, p) in &[(i, a), ((i + 1) % n, b)] {
                    let t = p[0] - m_pt[0];
                    if t >= -1e-11 && t < best_t {
                        best_t = t.max(0.0);
                        hit_edge = slot | (1usize << (usize::BITS - 2)); // exact vertex hit marker
                    }
                }
            }
            continue;
        }
        // Standard half-open straddle (include lower endpoint or check exact vertex hits)
        let s = (m_pt[1] - a[1]) / (b[1] - a[1]);
        if !(-1e-11..=1.0 + 1e-11).contains(&s) {
            continue;
        }
        let x_int = a[0] + s.clamp(0.0, 1.0) * (b[0] - a[0]);
        let t = x_int - m_pt[0];
        if t < -1e-10 {
            continue;
        }
        // Only consider edges where the interior of `poly` lies to the LEFT of the hit (i.e. `a[1] < b[1]` going up on right wall!)
        if b[1] <= a[1] {
            continue;
        }
        if t < best_t {
            best_t = t.max(0.0);
            if s <= 1e-9 {
                hit_edge = i | (1usize << (usize::BITS - 2));
            } else if s >= 1.0 - 1e-9 {
                hit_edge = ((i + 1) % n) | (1usize << (usize::BITS - 2));
            } else {
                hit_edge = i;
            }
        }
    }

    if hit_edge == NONE {
        return None;
    }
    let i_pt = [m_pt[0] + best_t, m_pt[1]];
    let p_slot = if (hit_edge & (1usize << (usize::BITS - 2))) != 0 {
        hit_edge & !(1usize << (usize::BITS - 2))
    } else {
        let e0 = hit_edge;
        let e1 = (hit_edge + 1) % n;
        if pts[poly[e0]][0] >= pts[poly[e1]][0] {
            e0
        } else {
            e1
        }
    };
    let p_pt = pts[poly[p_slot]];
    if dist_sq2(i_pt, p_pt) <= 1e-20 {
        return Some(p_slot);
    }

    // Check if any reflex vertex of `poly` lies inside or on triangle `(m_pt, i_pt, p_pt)`
    let (t_a, t_b, t_c) = if orient2d(m_pt, i_pt, p_pt) >= 0.0 {
        (m_pt, i_pt, p_pt)
    } else {
        (m_pt, p_pt, i_pt)
    };

    let mut best_slot = p_slot;
    let mut best_cos = -1.0_f64;
    let mut best_dist = f64::INFINITY;

    for k in 0..n {
        let vid = poly[k];
        if vid == poly[p_slot] {
            continue;
        }
        let r_pt = pts[vid];
        if dist_sq2(r_pt, m_pt) <= 1e-20 {
            continue;
        }
        // Check if `k` is reflex in CCW `poly`
        let prev_pt = pts[poly[(k + n - 1) % n]];
        let next_pt = pts[poly[(k + 1) % n]];
        if orient2d(prev_pt, r_pt, next_pt) >= 1e-11 {
            continue; // strictly convex corner cannot block visibility
        }
        if orient2d(t_a, t_b, r_pt) >= -1e-11
            && orient2d(t_b, t_c, r_pt) >= -1e-11
            && orient2d(t_c, t_a, r_pt) >= -1e-11
        {
            let d = sub2(r_pt, m_pt);
            let dist = dot2(d, d).sqrt();
            if dist > 1e-12 {
                let cos_x = (d[0] / dist).clamp(-1.0, 1.0);
                if cos_x > best_cos + 1e-9 || ((cos_x - best_cos).abs() <= 1e-9 && dist < best_dist) {
                    best_cos = cos_x;
                    best_dist = dist;
                    best_slot = k;
                }
            }
        }
    }
    // If the chosen vertex appears multiple times in `poly` (due to an earlier hole bridge),
    // pick the slot `k` whose inward CCW angular sector `[prev -> cur -> next]` contains `m_pt`!
    let target_vid = poly[best_slot];
    let target_pt = pts[target_vid];
    for k in 0..n {
        if poly[k] != target_vid {
            continue;
        }
        let prev_pt = pts[poly[(k + n - 1) % n]];
        let next_pt = pts[poly[(k + 1) % n]];
        let turn = orient2d(prev_pt, target_pt, next_pt);
        let c_prev = orient2d(prev_pt, target_pt, m_pt) >= -1e-11;
        let c_next = orient2d(target_pt, next_pt, m_pt) >= -1e-11;
        let in_cone = if turn >= 0.0 {
            c_prev && c_next
        } else {
            c_prev || c_next
        };
        if in_cone {
            return Some(k);
        }
    }
    Some(best_slot)
}

/// Quality-ordered 2D polygon ear-clipping (handles duplicate bridge vertex indices cleanly).
fn ear_clip_polygon_2d(pts: &[[f64; 2]], poly_vids: &[usize]) -> Option<Vec<[usize; 3]>> {
    let mut ring: Vec<usize> = poly_vids.to_vec();
    // Collapse consecutive duplicate vertex IDs if any
    ring.dedup();
    while ring.len() >= 2 && ring.first() == ring.last() {
        ring.pop();
    }
    if ring.len() < 3 {
        return None;
    }

    let mut tris = Vec::with_capacity(ring.len() - 2);
    let mut guard = ring.len() * ring.len() + 16;

    while ring.len() > 3 {
        if guard == 0 {
            return None;
        }
        guard -= 1;

        let n = ring.len();
        let mut best_idx = NONE;
        let mut best_qual = -1.0_f64;

        for tol_pass in 0..2 {
            let contain_eps = if tol_pass == 0 { -1e-10 } else { 1e-10 };
            for i in 0..n {
                let va = ring[(i + n - 1) % n];
                let vb = ring[i];
                let vc = ring[(i + 1) % n];
                if va == vb || vb == vc || vc == va {
                    continue;
                }
                let pa = pts[va];
                let pb = pts[vb];
                let pc = pts[vc];
                let area2 = orient2d(pa, pb, pc);
                if area2 <= 1e-13 {
                    continue;
                }
                let mut empty = true;
                for &vo in &ring {
                    if vo == va || vo == vb || vo == vc {
                        continue;
                    }
                    let po = pts[vo];
                    if dist_sq2(po, pa) <= 1e-20
                        || dist_sq2(po, pb) <= 1e-20
                        || dist_sq2(po, pc) <= 1e-20
                    {
                        continue;
                    }
                    if orient2d(pa, pb, po) >= contain_eps
                        && orient2d(pb, pc, po) >= contain_eps
                        && orient2d(pc, pa, po) >= contain_eps
                    {
                        empty = false;
                        break;
                    }
                }
                if empty {
                    for j in 0..n {
                        let e0 = ring[j];
                        let e1 = ring[(j + 1) % n];
                        if e0 == va || e0 == vc || e1 == va || e1 == vc {
                            continue;
                        }
                        if segs_properly_intersect_2d(pa, pc, pts[e0], pts[e1]) {
                            empty = false;
                            break;
                        }
                    }
                }
                if empty {
                    let denom = dist_sq2(pa, pb) + dist_sq2(pb, pc) + dist_sq2(pc, pa);
                    let qual = area2 / denom.max(1e-20);
                    if qual > best_qual {
                        best_qual = qual;
                        best_idx = i;
                    }
                }
            }
            if best_idx != NONE {
                break;
            }
        }

        if best_idx == NONE {
            return None;
        }
        let n = ring.len();
        let va = ring[(best_idx + n - 1) % n];
        let vb = ring[best_idx];
        let vc = ring[(best_idx + 1) % n];
        tris.push([va, vb, vc]);
        ring.remove(best_idx);
    }

    if ring.len() == 3 {
        let [va, vb, vc] = [ring[0], ring[1], ring[2]];
        if va != vb && vb != vc && vc != va && orient2d(pts[va], pts[vb], pts[vc]) > 1e-13 {
            tris.push([va, vb, vc]);
            return Some(tris);
        }
    }
    None
}

fn find_tri_dir_edge(t: [usize; 3], u: usize, v: usize) -> Option<(usize, usize, usize)> {
    for k in 0..3 {
        let a = t[k];
        let b = t[(k + 1) % 3];
        if (a == u && b == v) || (a == v && b == u) {
            return Some((k, (k + 1) % 3, (k + 2) % 3));
        }
    }
    None
}

fn find_tri_exact_dir_edge(t: [usize; 3], u: usize, v: usize) -> Option<(usize, usize, usize)> {
    for k in 0..3 {
        if t[k] == u && t[(k + 1) % 3] == v {
            return Some((k, (k + 1) % 3, (k + 2) % 3));
        }
    }
    None
}

/// 2D Lawson Constrained Delaunay edge-flip sweeps on unlocked interior edges.
fn lawson_delaunay_2d<H: std::hash::BuildHasher>(
    pts: &[[f64; 2]],
    tris: &mut [[usize; 3]],
    locked_bdy: &std::collections::HashMap<u64, bool, H>,
    sweeps: usize,
) {
    let nf = tris.len();
    if nf < 2 {
        return;
    }
    let tri_qual = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| -> f64 {
        let ar = orient2d(a, b, c);
        if ar <= 1e-13 {
            return -1.0;
        }
        ar / (dist_sq2(a, b) + dist_sq2(b, c) + dist_sq2(c, a)).max(1e-20)
    };

    for _ in 0..sweeps {
        let mut edge_inc = fx_map::<u64, (usize, usize)>(nf * 2);
        let mut edge_cnt = fx_map::<u64, u32>(nf * 2);
        for (ti, &t) in tris.iter().enumerate() {
            for k in 0..3 {
                let key = edge_key_u64(t[k], t[(k + 1) % 3]);
                let c = edge_cnt.entry(key).or_insert(0);
                *c += 1;
                if *c == 1 {
                    edge_inc.insert(key, (ti, NONE));
                } else if *c == 2 {
                    if let Some(e) = edge_inc.get_mut(&key) {
                        e.1 = ti;
                    }
                }
            }
        }

        let mut touched = vec![false; nf];
        let mut any_flip = false;
        for (&key, &(t0, t1)) in &edge_inc {
            if locked_bdy.contains_key(&key)
                || edge_cnt.get(&key).copied().unwrap_or(0) != 2
                || t1 == NONE
                || t0 == t1
                || touched[t0]
                || touched[t1]
            {
                continue;
            }
            let u = (key >> 32) as usize;
            let v = (key & 0xFFFF_FFFF) as usize;
            let Some((ka, kb, kc)) = find_tri_dir_edge(tris[t0], u, v) else {
                continue;
            };
            let a = tris[t0][ka];
            let b = tris[t0][kb];
            let c = tris[t0][kc];
            let Some((_, _, kd)) = find_tri_exact_dir_edge(tris[t1], b, a) else {
                continue;
            };
            let d = tris[t1][kd];
            if c == d || edge_cnt.contains_key(&edge_key_u64(c, d)) {
                continue;
            }
            let q_old = tri_qual(pts[a], pts[b], pts[c]).min(tri_qual(pts[b], pts[a], pts[d]));
            let q_new = tri_qual(pts[c], pts[a], pts[d]).min(tri_qual(pts[d], pts[b], pts[c]));
            if q_new > q_old + 1e-4 && q_new > 1e-6 {
                tris[t0] = [c, a, d];
                tris[t1] = [d, b, c];
                edge_cnt.insert(edge_key_u64(c, d), 2);
                touched[t0] = true;
                touched[t1] = true;
                any_flip = true;
            }
        }
        if !any_flip {
            break;
        }
    }
}

/// Split interior edges longer than `max_len` one-by-one on disjoint triangle pairs (`2 -> 4` tris per split,
/// strictly preserving EVEN triangle parity and leaving all `locked_bdy` edges untouched!).
fn split_long_interior_edges_2d<H: std::hash::BuildHasher>(
    pts: &mut Vec<[f64; 2]>,
    tris: &mut Vec<[usize; 3]>,
    locked_bdy: &std::collections::HashMap<u64, bool, H>,
    max_len: f64,
) -> bool {
    let nf = tris.len();
    let max_len_sq = max_len * max_len;
    let mut edge_inc = fx_map::<u64, (usize, usize)>(nf * 2);
    let mut edge_cnt = fx_map::<u64, u32>(nf * 2);
    for (ti, &t) in tris.iter().enumerate() {
        for k in 0..3 {
            let key = edge_key_u64(t[k], t[(k + 1) % 3]);
            let c = edge_cnt.entry(key).or_insert(0);
            *c += 1;
            if *c == 1 {
                edge_inc.insert(key, (ti, NONE));
            } else if *c == 2 {
                if let Some(e) = edge_inc.get_mut(&key) {
                    e.1 = ti;
                }
            }
        }
    }

    let mut candidates: Vec<(f64, u64, usize, usize)> = edge_inc
        .iter()
        .filter_map(|(&key, &(t0, t1))| {
            if locked_bdy.contains_key(&key)
                || edge_cnt.get(&key).copied().unwrap_or(0) != 2
                || t1 == NONE
                || t0 == t1
            {
                return None;
            }
            let u = (key >> 32) as usize;
            let v = (key & 0xFFFF_FFFF) as usize;
            let l2 = dist_sq2(pts[u], pts[v]);
            (l2 > max_len_sq).then_some((l2, key, t0, t1))
        })
        .collect();
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut touched = vec![false; nf];
    let mut split_any = false;
    for (_, key, t0, t1) in candidates {
        if touched[t0] || touched[t1] || tris.len() >= 4000 {
            continue;
        }
        let u = (key >> 32) as usize;
        let v = (key & 0xFFFF_FFFF) as usize;
        let Some((ka, kb, kc)) = find_tri_dir_edge(tris[t0], u, v) else {
            continue;
        };
        let a = tris[t0][ka];
        let b = tris[t0][kb];
        let c = tris[t0][kc];
        let Some((_, _, kd)) = find_tri_exact_dir_edge(tris[t1], b, a) else {
            continue;
        };
        let d = tris[t1][kd];
        let m = pts.len();
        pts.push(mul2(add2(pts[a], pts[b]), 0.5));
        tris[t0] = [a, m, c];
        tris[t1] = [b, m, d];
        tris.push([m, b, c]);
        tris.push([m, a, d]);
        touched[t0] = true;
        touched[t1] = true;
        split_any = true;
    }
    split_any
}

/// Pair 100% of an EVEN-count 2D triangulation `tris` into strictly convex CCW quads without
/// modifying any `locked_bdy` edge (using full-dual-graph alternating BFS, interior claw-bottleneck
/// midpoint unzipping, and 5-quad radial pillowing on any non-convex triangle pair!).
fn pair_even_tris_to_pure_quads_2d<H: std::hash::BuildHasher>(
    pts: &mut Vec<[f64; 2]>,
    tris: &mut Vec<[usize; 3]>,
    locked_bdy: &std::collections::HashMap<u64, bool, H>,
) -> Option<Vec<[usize; 4]>> {
    if !tris.len().is_multiple_of(2) {
        return None;
    }

    for _attempt in 0..24 {
        let nf = tris.len();
        let mut edge_inc = fx_map::<u64, (usize, usize)>(nf * 2);
        let mut edge_cnt = fx_map::<u64, u32>(nf * 2);
        for (ti, &t) in tris.iter().enumerate() {
            for k in 0..3 {
                let key = edge_key_u64(t[k], t[(k + 1) % 3]);
                let c = edge_cnt.entry(key).or_insert(0);
                *c += 1;
                if *c == 1 {
                    edge_inc.insert(key, (ti, NONE));
                } else if *c == 2 {
                    if let Some(e) = edge_inc.get_mut(&key) {
                        e.1 = ti;
                    }
                }
            }
        }

        // Build full interior dual graph (`adj[t]` up to degree 3) with quad-quality weights
        let mut adj = vec![[(NONE, 0u64, -10.0_f64); 3]; nf];
        let mut deg = vec![0u8; nf];
        let mut scored_edges: Vec<(f64, usize, usize, u64)> = Vec::new();

        for (&key, &(t0, t1)) in &edge_inc {
            if locked_bdy.contains_key(&key)
                || edge_cnt.get(&key).copied().unwrap_or(0) != 2
                || t1 == NONE
                || t0 == t1
            {
                continue;
            }
            let u = (key >> 32) as usize;
            let v = (key & 0xFFFF_FFFF) as usize;
            let Some((ka, kb, kc)) = find_tri_dir_edge(tris[t0], u, v) else {
                continue;
            };
            let a = tris[t0][ka];
            let b = tris[t0][kb];
            let c = tris[t0][kc];
            let Some((_, _, kd)) = find_tri_exact_dir_edge(tris[t1], b, a) else {
                continue;
            };
            let d = tris[t1][kd];
            if c == d {
                continue;
            }
            let qv = [a, d, b, c];
            let score = if quad_is_strictly_convex_2d(pts, qv, 10.0, 170.0) {
                let sj = quad_scaled_jacobian_2d(pts, qv);
                // Bonus for axis-aligned `(u, v)` quad sides!
                let mut axis_align = 0.0_f64;
                for s in 0..4 {
                    let dir = norm2(sub2(pts[qv[(s + 1) & 3]], pts[qv[s]]));
                    axis_align += dir[0].abs().max(dir[1].abs());
                }
                2.0 + sj + 0.35 * (axis_align * 0.25)
            } else {
                // Non-convex pair allowed as last resort (converted via 5-quad radial pillow!)
                -5.0
            };

            if (deg[t0] as usize) < 3 && (deg[t1] as usize) < 3 {
                adj[t0][deg[t0] as usize] = (t1, key, score);
                deg[t0] += 1;
                adj[t1][deg[t1] as usize] = (t0, key, score);
                deg[t1] += 1;
                scored_edges.push((score, t0, t1, key));
            }
        }

        // Greedy high-quality convex pairing first
        scored_edges.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut partner = vec![NONE; nf];
        for &(sc, t0, t1, _) in &scored_edges {
            if sc > 0.0 && partner[t0] == NONE && partner[t1] == NONE {
                partner[t0] = t1;
                partner[t1] = t0;
            }
        }

        // Augment via shortest alternating paths (preferring positive-score convex edges first, then full dual graph!)
        for allow_reflex in [false, true] {
            let mut prev_u = vec![NONE; nf];
            let mut seen = vec![0u32; nf];
            let mut stamp = 0u32;
            let mut q = VecDeque::new();

            for _round in 0..4 {
                let mut aug = false;
                for start in 0..nf {
                    if partner[start] != NONE || deg[start] == 0 {
                        continue;
                    }
                    stamp = stamp.wrapping_add(1).max(1);
                    q.clear();
                    q.push_back(start);
                    seen[start] = stamp;
                    prev_u[start] = NONE;

                    let mut found_v = NONE;
                    let mut found_u = NONE;
                    'bfs: while let Some(u) = q.pop_front() {
                        for &(v, _, sc) in adj[u].iter().take(deg[u] as usize) {
                            if (!allow_reflex && sc <= 0.0) || partner[u] == v {
                                continue;
                            }
                            let pv = partner[v];
                            if pv == NONE && v != start {
                                // Guard against odd-cycle self-overlap
                                let mut valid = true;
                                let mut cur = u;
                                let mut steps = 0usize;
                                while cur != start {
                                    if cur == v || partner[cur] == v || steps > nf {
                                        valid = false;
                                        break;
                                    }
                                    cur = prev_u[cur];
                                    steps += 1;
                                }
                                if valid {
                                    found_v = v;
                                    found_u = u;
                                    break 'bfs;
                                }
                            } else if pv != NONE && seen[pv] != stamp {
                                seen[pv] = stamp;
                                prev_u[pv] = u;
                                q.push_back(pv);
                            }
                        }
                    }

                    if found_v != NONE {
                        let mut pairs = Vec::new();
                        let mut u = found_u;
                        let mut v = found_v;
                        loop {
                            pairs.push((u, v));
                            if u == start {
                                break;
                            }
                            let old_p = partner[u];
                            v = old_p;
                            u = prev_u[u];
                        }
                        for (a, b) in pairs {
                            partner[a] = b;
                            partner[b] = a;
                        }
                        aug = true;
                    }
                }
                if !aug {
                    break;
                }
            }
        }

        let unmatched: Vec<usize> = (0..nf).filter(|&t| partner[t] == NONE).collect();
        if unmatched.is_empty() {
            // 4-cycle alternating refinement to maximize convex quad scores and eliminate reflex pillows!
            let edge_score_of = |ta: usize, tb: usize| -> Option<f64> {
                adj[ta]
                    .iter()
                    .take(deg[ta] as usize)
                    .find(|&&(nb, _, _)| nb == tb)
                    .map(|&(_, _, sc)| sc)
            };
            for _pass in 0..4 {
                let mut improved = false;
                for a in 0..nf {
                    let b = partner[a];
                    if b == NONE || a > b {
                        continue;
                    }
                    let Some(s_ab) = edge_score_of(a, b) else {
                        continue;
                    };
                    let mut flipped = false;
                    for &(c, _, s_ac) in adj[a].iter().take(deg[a] as usize) {
                        if c == b || s_ac <= 0.0 {
                            continue;
                        }
                        let d = partner[c];
                        if d == NONE || d == a || d == b {
                            continue;
                        }
                        if let (Some(s_bd), Some(s_cd)) = (edge_score_of(b, d), edge_score_of(c, d)) {
                            if s_bd > 0.0 && (s_ac + s_bd) > (s_ab + s_cd) + 1e-6 {
                                partner[a] = c;
                                partner[c] = a;
                                partner[b] = d;
                                partner[d] = b;
                                improved = true;
                                flipped = true;
                                break;
                            }
                        }
                    }
                    if flipped {
                        continue;
                    }
                }
                if !improved {
                    break;
                }
            }

            // 100% matched! Convert every pair `(t, partner[t])` into 1 convex quad (or 5-quad radial pillow if reflex!)
            let mut out_quads = Vec::with_capacity(nf / 2 + 4);
            for t0 in 0..nf {
                let t1 = partner[t0];
                if t0 >= t1 {
                    continue;
                }
                emit_paired_tris_as_convex_quads_2d(pts, tris[t0], tris[t1], &mut out_quads)?;
            }
            return Some(out_quads);
        }

        // Unmatched triangles remain due to a degree-3 claw bottleneck in the dual graph!
        // Unzip the claw bottleneck by bisecting an interior edge incident to an unmatched triangle's neighbor (`+2` tris!).
        let mut unzipped = false;
        for &ut in &unmatched {
            if deg[ut] == 0 {
                break;
            }
            let (nb, key, _) = adj[ut][0];
            // Pick an interior edge of `nb` different from `key` if possible (unzipping `nb`), else `key`
            let mut split_key = key;
            let mut split_other = ut;
            for &(nb2, k2, _) in adj[nb].iter().take(deg[nb] as usize) {
                if k2 != key {
                    split_key = k2;
                    split_other = nb2;
                    break;
                }
            }
            let u = (split_key >> 32) as usize;
            let v = (split_key & 0xFFFF_FFFF) as usize;
            if let Some((ka, kb, kc)) = find_tri_dir_edge(tris[nb], u, v) {
                let a = tris[nb][ka];
                let b = tris[nb][kb];
                let c = tris[nb][kc];
                if let Some((_, _, kd)) = find_tri_exact_dir_edge(tris[split_other], b, a) {
                    let d = tris[split_other][kd];
                    let m = pts.len();
                    pts.push(mul2(add2(pts[a], pts[b]), 0.5));
                    tris[nb] = [a, m, c];
                    tris[split_other] = [b, m, d];
                    tris.push([m, b, c]);
                    tris.push([m, a, d]);
                    lawson_delaunay_2d(pts, tris, locked_bdy, 2);
                    unzipped = true;
                    break;
                }
            }
        }
        if !unzipped {
            return None;
        }
    }
    None
}

/// Convert two adjacent CCW triangles `tri0` and `tri1` into `1` convex quad `[a, d, b, c]`
/// (or `5` strictly convex radial pillow quads if `[a, d, b, c]` is reflex / near-degenerate,
/// leaving all 4 outer edges `(a,d), (d,b), (b,c), (c,a)` 100% unsplit!).
fn emit_paired_tris_as_convex_quads_2d(
    pts: &mut Vec<[f64; 2]>,
    tri0: [usize; 3],
    tri1: [usize; 3],
    out: &mut Vec<[usize; 4]>,
) -> Option<()> {
    for k0 in 0..3 {
        let a = tri0[k0];
        let b = tri0[(k0 + 1) % 3];
        let c = tri0[(k0 + 2) % 3];
        if let Some((_, _, kd)) = find_tri_exact_dir_edge(tri1, b, a) {
            let d = tri1[kd];
            if c == d {
                return None;
            }
            let q = [a, d, b, c];
            if quad_is_strictly_convex_2d(pts, q, 7.0, 173.0) {
                out.push(q);
                return Some(());
            }

            // 5-Quad Radial Pillow around midpoint `o = 0.5 * (pa + pb)` of shared interior chord `(a, b)`:
            // Since `tri0 = [a, b, c]` and `tri1 = [b, a, d]` are both strictly positive-area CCW triangles,
            // `o` sees `a -> d -> b -> c` in strict CCW radial order with every sector angle `< 180°`!
            let pa = pts[a];
            let pb = pts[b];
            let pc = pts[c];
            let pd = pts[d];
            let o = mul2(add2(pa, pb), 0.5);
            let ab_len = dist2(pa, pb);
            if ab_len <= 1e-11 {
                return None;
            }
            let alt_c = orient2d(pa, pb, pc) / ab_len;
            let alt_d = orient2d(pb, pa, pd) / ab_len;
            if alt_c <= 1e-11 || alt_d <= 1e-11 {
                return None;
            }
            let rho = 0.22 * (0.5 * ab_len).min(alt_c).min(alt_d);
            if rho <= 1e-11 {
                return None;
            }
            let ap = pts.len();
            pts.push(add2(o, mul2(norm2(sub2(pa, o)), rho)));
            let dp = pts.len();
            pts.push(add2(o, mul2(norm2(sub2(pd, o)), rho)));
            let bp = pts.len();
            pts.push(add2(o, mul2(norm2(sub2(pb, o)), rho)));
            let cp = pts.len();
            pts.push(add2(o, mul2(norm2(sub2(pc, o)), rho)));

            let pillow = [
                [ap, dp, bp, cp],
                [a, d, dp, ap],
                [d, b, bp, dp],
                [b, c, cp, bp],
                [c, a, ap, cp],
            ];
            for pq in &pillow {
                if !quad_is_strictly_convex_2d(pts, *pq, 0.5, 179.5) {
                    return None;
                }
            }
            out.extend_from_slice(&pillow);
            return Some(());
        }
    }
    None
}

/// Fold-guarded 2D Winslow elliptic quad fairing on unlocked interior vertices (`vid >= fixed_cnt`).
pub(crate) fn winslow_fair_2d(pts: &mut [[f64; 2]], fixed_cnt: usize, quads: &[[usize; 4]], sweeps: usize) {
    let nv = pts.len();
    if nv <= fixed_cnt || quads.is_empty() {
        return;
    }
    let mut v_quads: Vec<Vec<(usize, u8)>> = vec![Vec::new(); nv];
    for (qi, q) in quads.iter().enumerate() {
        for (c, &vi) in q.iter().enumerate() {
            v_quads[vi].push((qi, c as u8));
        }
    }

    for _ in 0..sweeps {
        for vi in fixed_cnt..nv {
            if v_quads[vi].len() < 3 {
                continue;
            }
            let cur = pts[vi];
            let mut acc = [0.0, 0.0];
            let mut w_sum = 0.0_f64;
            let mut min_sj_before = 1.0_f64;

            for &(qi, c) in &v_quads[vi] {
                let q = quads[qi];
                let sj = quad_scaled_jacobian_2d(pts, q);
                if sj < min_sj_before {
                    min_sj_before = sj;
                }
                let p_next = pts[q[((c + 1) & 3) as usize]];
                let p_diag = pts[q[((c + 2) & 3) as usize]];
                let p_prev = pts[q[((c + 3) & 3) as usize]];

                let g11 = dist_sq2(cur, p_next).max(1e-14);
                let g22 = dist_sq2(cur, p_prev).max(1e-14);
                let inv = 1.0 / (g11 + g22);
                let wu = g22 * inv;
                let wv = g11 * inv;
                let coons = sub2(add2(p_next, p_prev), p_diag);
                let bil = add2(add2(mul2(p_next, wu), mul2(p_prev, wv)), mul2(coons, 0.16));
                acc = add2(acc, bil);
                w_sum += wu + wv + 0.16;
            }
            if w_sum <= 1e-14 {
                continue;
            }
            let cand = add2(cur, mul2(sub2(mul2(acc, 1.0 / w_sum), cur), 0.50));
            pts[vi] = cand;

            let mut ok = true;
            let mut min_sj_after = 1.0_f64;
            for &(qi, _) in &v_quads[vi] {
                let q = quads[qi];
                if !quad_is_strictly_convex_2d(pts, q, 0.5, 179.5) {
                    ok = false;
                    break;
                }
                let sj = quad_scaled_jacobian_2d(pts, q);
                if sj < min_sj_after {
                    min_sj_after = sj;
                }
            }
            if !ok || min_sj_after + 0.02 < min_sj_before {
                pts[vi] = cur;
            }
        }
    }
}

/// Mathematical Topological Degree Verification:
/// If every 2D quad is strictly convex CCW (`area > 0`), every interior undirected edge is shared by
/// exactly 2 oppositely oriented half-edges, the remaining directed boundary half-edges match
/// `expected_sorted_bdy` 1-to-1, and total signed area equals `expected_area`, then the quad layout
/// is a valid manifold 2D partition of `Omega` with ZERO overlaps and ZERO self-intersections!
pub(crate) fn verify_2d_cap_quads(
    pts: &[[f64; 2]],
    quads: &[[usize; 4]],
    expected_sorted_bdy: &[u64],
    expected_area: f64,
) -> bool {
    if quads.is_empty() {
        return false;
    }
    let mut area_sum = 0.0_f64;
    let mut dir_hes: Vec<u64> = Vec::with_capacity(quads.len() * 4);
    let mut undir_cnt = fx_map::<u64, u32>(quads.len() * 2);

    for &q in quads {
        if q[0] == q[1] || q[1] == q[2] || q[2] == q[3] || q[3] == q[0] || q[0] == q[2] || q[1] == q[3] {
            return false;
        }
        if !quad_is_strictly_convex_2d(pts, q, 0.5, 179.5) {
            return false;
        }
        let q_pts = [pts[q[0]], pts[q[1]], pts[q[2]], pts[q[3]]];
        let a = signed_poly_area_2d(&q_pts);
        if a <= 1e-14 {
            return false;
        }
        area_sum += a;
        for s in 0..4 {
            let u = q[s];
            let v = q[(s + 1) & 3];
            dir_hes.push(dir_edge_u64(u, v));
            *undir_cnt.entry(edge_key_u64(u, v)).or_insert(0) += 1;
        }
    }

    if (area_sum - expected_area).abs() > 1e-4 * expected_area.max(1e-9) {
        return false;
    }

    dir_hes.sort_unstable();
    // No duplicate directed half-edge allowed (would indicate non-manifold or inverted neighbor)!
    for w in dir_hes.windows(2) {
        if w[0] == w[1] {
            return false;
        }
    }
    for &c in undir_cnt.values() {
        if c != 1 && c != 2 {
            return false;
        }
    }

    let mut actual_bdy: Vec<u64> = dir_hes
        .into_iter()
        .filter(|&he| {
            let u = (he >> 32) as usize;
            let v = (he & 0xFFFF_FFFF) as usize;
            undir_cnt.get(&edge_key_u64(u, v)).copied().unwrap_or(0) == 1
        })
        .collect();
    actual_bdy.sort_unstable();
    actual_bdy == expected_sorted_bdy
}

#[cfg(test)]
pub(crate) fn triangulate_holed_2d_for_test(
    pts: &[[f64; 2]],
    outer_ccw: &[usize],
    holes_cw: &[Vec<usize>],
) -> Option<Vec<[usize; 3]>> {
    let bridged = bridge_holes_into_simple_polygon(pts, outer_ccw, holes_cw)?;
    ear_clip_polygon_2d(pts, &bridged)
}

// ============================================================================
// Milestone 3: Square-in-Circle Disc O-Grid & Multi-Hole Annular Polar Paver
// ============================================================================

/// Pave a round / star-convex even-`M` 2D disc (`outer_ccw`, `M >= 8`, `M % 2 == 0`) with an
/// `nx x ny` squircle Cartesian quad core surrounded by concentric valence-4 O-grid collar rings
/// (`4` valence-3 corners = Gauss-Bonnet topological minimum, `S_l = 1.000`).
/// When `pin_even_center_at_origin` is `true` (pointed cones), uses an `even x even` core so
/// grid node `(nx/2, ny/2)` sits at exact `[0.0, 0.0]` and returns `Some(center_local_id)`.
pub(crate) fn pave_disc_square_ogrid_2d(
    pts: &mut Vec<[f64; 2]>,
    outer_ccw: &[usize],
    pin_even_center_at_origin: bool,
) -> Option<(Vec<[usize; 4]>, Option<usize>)> {
    let m = outer_ccw.len();
    if m < 8 || !m.is_multiple_of(2) {
        return None;
    }
    let center = if pin_even_center_at_origin {
        [0.0, 0.0]
    } else {
        let mut c = [0.0, 0.0];
        for &id in outer_ccw {
            c[0] += pts[id][0];
            c[1] += pts[id][1];
        }
        [c[0] / m as f64, c[1] / m as f64]
    };

    let mut r_min = f64::INFINITY;
    let mut r_max = 0.0_f64;
    let mut r_sum = 0.0_f64;
    let mut chord_sum = 0.0_f64;
    for i in 0..m {
        let p0 = pts[outer_ccw[i]];
        let p1 = pts[outer_ccw[(i + 1) % m]];
        if cross2(sub2(p0, center), sub2(p1, center)) <= 1e-12 {
            return None;
        }
        // Reject polygons with sharp <= 118° corners (rectangles / L-plates belong to rectilinear grid)
        let p_prev = pts[outer_ccw[(i + m - 1) % m]];
        let e_in = norm2(sub2(p0, p_prev));
        let e_out = norm2(sub2(p1, p0));
        if dot2(e_in, e_out) < 0.35 && m >= 10 {
            return None;
        }
        let r = dist2(p0, center);
        r_min = r_min.min(r);
        r_max = r_max.max(r);
        r_sum += r;
        chord_sum += dist2(p0, p1);
    }
    let r_mean = r_sum / (m as f64);
    if r_mean <= 1e-9 || r_min / r_max.max(1e-12) < 0.68 {
        return None;
    }

    let pts_cp = pts.len();
    let (nx, ny) = if pin_even_center_at_origin {
        let k = (m / 8).max(1);
        (2 * k, 2 * k)
    } else {
        let half = m / 2;
        let a = half.div_ceil(2);
        (a, half - a)
    };
    if nx < 2 || ny < 2 {
        return None;
    }
    let core_perim_len = 2 * (nx + ny);
    let scale_base = 0.50 * r_mean;
    let avg_n = 0.5 * (nx + ny) as f64;
    let sx = scale_base * (nx as f64 / avg_n);
    let sy = scale_base * (ny as f64 / avg_n);

    // On `(8k + 4)`-gon circular caps (`m = 12, 20, 28`), rotating the inner core square by `+45 deg`
    // places the 4 corners dead-on `{0, 90, 180, 270}` deg — which are exact polygon vertices and
    // 100% reflection-invariant across opposite cylinder / `arc_tube` elbow end-caps!
    let rot_45 = !pin_even_center_at_origin && core_perim_len == m && m % 8 == 4;
    let s45 = std::f64::consts::FRAC_1_SQRT_2;
    let mut grid = vec![vec![NONE; ny + 1]; nx + 1];
    for (i, col) in grid.iter_mut().enumerate() {
        let u = -1.0 + 2.0 * (i as f64) / (nx as f64);
        for (j, slot) in col.iter_mut().enumerate() {
            let v = -1.0 + 2.0 * (j as f64) / (ny as f64);
            let dx = sx * u * (1.0 - 0.18 * v * v);
            let dy = sy * v * (1.0 - 0.18 * u * u);
            let (x, y) = if rot_45 {
                (center[0] + (dx - dy) * s45, center[1] + (dx + dy) * s45)
            } else {
                (center[0] + dx, center[1] + dy)
            };
            let id = pts.len();
            pts.push([x, y]);
            *slot = id;
        }
    }
    let center_id = pin_even_center_at_origin.then(|| grid[nx / 2][ny / 2]);

    let mut quads = Vec::with_capacity(nx * ny + m * 3);
    for i in 0..nx {
        for j in 0..ny {
            quads.push([grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]]);
        }
    }

    let mut core_perim_ccw = Vec::with_capacity(core_perim_len);
    for col in grid.iter().take(nx) {
        core_perim_ccw.push(col[0]);
    }
    for &vid in grid[nx].iter().take(ny) {
        core_perim_ccw.push(vid);
    }
    for i in (1..=nx).rev() {
        core_perim_ccw.push(grid[i][ny]);
    }
    for j in (1..=ny).rev() {
        core_perim_ccw.push(grid[0][j]);
    }

    if core_perim_len == m {
        let aligned_core = align_ccw_rings_2d(pts, outer_ccw, &core_perim_ccw, center, 1.0);
        let rim_chord = (chord_sum / m as f64).max(1e-9);
        let k_rings = ((0.48 * r_mean) / rim_chord).round().clamp(1.0, 5.0) as usize;
        let mut rings = Vec::with_capacity(k_rings + 1);
        rings.push(aligned_core.clone());
        for r in 1..k_rings {
            let t = r as f64 / k_rings as f64;
            let mut rr = Vec::with_capacity(m);
            for i in 0..m {
                let id = pts.len();
                pts.push(add2(
                    mul2(pts[aligned_core[i]], 1.0 - t),
                    mul2(pts[outer_ccw[i]], t),
                ));
                rr.push(id);
            }
            rings.push(rr);
        }
        rings.push(outer_ccw.to_vec());
        for r in 0..k_rings {
            for i in 0..m {
                let inext = (i + 1) % m;
                quads.push([rings[r][i], rings[r + 1][i], rings[r + 1][inext], rings[r][inext]]);
            }
        }
    } else {
        let core_cw: Vec<usize> = core_perim_ccw.into_iter().rev().collect();
        let Some(collar_q) = pave_single_hole_pocket_ogrid(pts, outer_ccw, &core_cw, 1.0) else {
            pts.truncate(pts_cp);
            return None;
        };
        quads.extend_from_slice(&collar_q);
    }

    Some((quads, center_id))
}

/// Aspect-matched Rectangle-in-Rounded-Cap O-Grid for smooth filleted-box / stadium caps
/// (`H == 0`, even `m >= 12`, no sharp `<= 118°` corners, `r_min / r_max >= 0.30`):
/// places `4` valence-3 corners aligned with the 4 filleted corners (`S_l = 1.000`).
fn pave_rounded_rect_ogrid_2d(
    pts: &mut Vec<[f64; 2]>,
    outer_ccw: &[usize],
) -> Option<Vec<[usize; 4]>> {
    let m = outer_ccw.len();
    if m < 12 || !m.is_multiple_of(2) {
        return None;
    }
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for &id in outer_ccw {
        let p = pts[id];
        u_min = u_min.min(p[0]);
        u_max = u_max.max(p[0]);
        v_min = v_min.min(p[1]);
        v_max = v_max.max(p[1]);
    }
    let w = u_max - u_min;
    let h = v_max - v_min;
    if w <= 1e-8 || h <= 1e-8 {
        return None;
    }
    let center = [0.5 * (u_min + u_max), 0.5 * (v_min + v_max)];

    let mut r_min = f64::INFINITY;
    let mut r_max = 0.0_f64;
    let mut chord_sum = 0.0_f64;
    for i in 0..m {
        let p_prev = pts[outer_ccw[(i + m - 1) % m]];
        let p0 = pts[outer_ccw[i]];
        let p1 = pts[outer_ccw[(i + 1) % m]];
        if cross2(sub2(p0, center), sub2(p1, center)) <= 1e-12 {
            return None;
        }
        let e_in = norm2(sub2(p0, p_prev));
        let e_out = norm2(sub2(p1, p0));
        if dot2(e_in, e_out) < 0.35 {
            return None; // Sharp corner -> belongs to rectilinear / CDT paver
        }
        let r = dist2(p0, center);
        r_min = r_min.min(r);
        r_max = r_max.max(r);
        chord_sum += dist2(p0, p1);
    }
    if r_min / r_max.max(1e-12) < 0.30 {
        return None;
    }

    let half = m / 2;
    let nx = (((half as f64) * (w / (w + h))).round() as usize).clamp(2, half.saturating_sub(2));
    let ny = half - nx;
    if nx < 2 || ny < 2 {
        return None;
    }
    let sx = 0.28 * w;
    let sy = 0.28 * h;

    let mut grid = vec![vec![NONE; ny + 1]; nx + 1];
    for (i, col) in grid.iter_mut().enumerate() {
        let u = -1.0 + 2.0 * (i as f64) / (nx as f64);
        for (j, slot) in col.iter_mut().enumerate() {
            let v = -1.0 + 2.0 * (j as f64) / (ny as f64);
            let x = center[0] + sx * u * (1.0 - 0.14 * v * v);
            let y = center[1] + sy * v * (1.0 - 0.14 * u * u);
            let id = pts.len();
            pts.push([x, y]);
            *slot = id;
        }
    }

    let mut quads = Vec::with_capacity(nx * ny + m * 3);
    for i in 0..nx {
        for j in 0..ny {
            quads.push([grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]]);
        }
    }

    let mut core_perim_ccw = Vec::with_capacity(m);
    for col in grid.iter().take(nx) {
        core_perim_ccw.push(col[0]);
    }
    for &vid in grid[nx].iter().take(ny) {
        core_perim_ccw.push(vid);
    }
    for i in (1..=nx).rev() {
        core_perim_ccw.push(grid[i][ny]);
    }
    for j in (1..=ny).rev() {
        core_perim_ccw.push(grid[0][j]);
    }

    let aligned_core = align_ccw_rings_2d(pts, outer_ccw, &core_perim_ccw, center, 1.0);
    let rim_chord = (chord_sum / m as f64).max(1e-9);
    let k_rings = ((0.22 * w.min(h)) / rim_chord).round().clamp(1.0, 5.0) as usize;
    let mut rings = Vec::with_capacity(k_rings + 1);
    rings.push(aligned_core.clone());
    for r in 1..k_rings {
        let t = r as f64 / k_rings as f64;
        let mut rr = Vec::with_capacity(m);
        for i in 0..m {
            let id = pts.len();
            pts.push(add2(
                mul2(pts[aligned_core[i]], 1.0 - t),
                mul2(pts[outer_ccw[i]], t),
            ));
            rr.push(id);
        }
        rings.push(rr);
    }
    rings.push(outer_ccw.to_vec());
    for r in 0..k_rings {
        for i in 0..m {
            let inext = (i + 1) % m;
            quads.push([rings[r][i], rings[r + 1][i], rings[r + 1][inext], rings[r][inext]]);
        }
    }

    Some(quads)
}

#[inline]
fn wrap_pi_2d(a: f64) -> f64 {
    let tau = std::f64::consts::TAU;
    (a + std::f64::consts::PI).rem_euclid(tau) - std::f64::consts::PI
}

/// Structured Periodic Log-Polar Annular Grid + Decoupled O-Grid Bolt Pockets for multi-bore
/// circular flanges (e.g. `hub_6bolt`: circular outer rim + central circular bore + `B >= 1`
/// off-center bolt holes, OR circular outer rim + `B >= 2` off-center bolt holes around a solid disc!).
fn try_pave_annular_polar_multi_hole(
    pts: &mut Vec<[f64; 2]>,
    outer_ccw: &[usize],
    holes_cw: &[Vec<usize>],
    h_ideal: f64,
    chiral_sign: f64,
) -> Option<Vec<[usize; 4]>> {
    let m = outer_ccw.len();
    if m < 16 || !m.is_multiple_of(2) || holes_cw.is_empty() {
        return None;
    }
    let tau = std::f64::consts::TAU;

    let mut c0 = [0.0, 0.0];
    for &id in outer_ccw {
        c0[0] += pts[id][0];
        c0[1] += pts[id][1];
    }
    c0[0] /= m as f64;
    c0[1] /= m as f64;

    let mut r_out_min = f64::INFINITY;
    let mut r_out_max = 0.0_f64;
    let mut r_out_sum = 0.0_f64;
    for i in 0..m {
        let p0 = pts[outer_ccw[i]];
        let p1 = pts[outer_ccw[(i + 1) % m]];
        if cross2(sub2(p0, c0), sub2(p1, c0)) <= 1e-12 {
            return None;
        }
        let r = dist2(p0, c0);
        r_out_min = r_out_min.min(r);
        r_out_max = r_out_max.max(r);
        r_out_sum += r;
    }
    let r_out = r_out_sum / (m as f64);
    if r_out <= 1e-8 || (r_out_max - r_out_min) / r_out > 0.08 {
        return None;
    }

    // Look for a concentric central circular hole of matching vertex count `m`
    let mut central_idx = NONE;
    let mut r_in = 0.0_f64;
    for (hi, hcw) in holes_cw.iter().enumerate() {
        if hcw.len() != m {
            continue;
        }
        let mut hc = [0.0, 0.0];
        for &id in hcw {
            hc[0] += pts[id][0];
            hc[1] += pts[id][1];
        }
        hc[0] /= m as f64;
        hc[1] /= m as f64;
        if dist2(hc, c0) > 0.10 * r_out {
            continue;
        }
        let mut rmin = f64::INFINITY;
        let mut rmax = 0.0_f64;
        let mut rsum = 0.0_f64;
        for &id in hcw {
            let r = dist2(pts[id], c0);
            rmin = rmin.min(r);
            rmax = rmax.max(r);
            rsum += r;
        }
        let rm = rsum / (m as f64);
        if rm > 1e-6 && (rmax - rmin) / rm <= 0.08 {
            central_idx = hi;
            r_in = rm;
            break;
        }
    }

    let pts_start = pts.len();
    let mut out_quads = Vec::new();
    let inner_ccw: Vec<usize>;
    let bolt_hole_indices: Vec<usize>;

    if central_idx != NONE {
        if holes_cw.len() < 2 {
            return None; // Single-hole annulus already handled by `pave_polar_single_hole`
        }
        let raw_in_ccw: Vec<usize> = holes_cw[central_idx].iter().copied().rev().collect();
        inner_ccw = align_ccw_rings_2d(pts, outer_ccw, &raw_in_ccw, c0, chiral_sign);
        bolt_hole_indices = (0..holes_cw.len()).filter(|&i| i != central_idx).collect();
    } else {
        if holes_cw.len() < 2 {
            return None;
        }
        // Solid-center circular bolt plate: synthesize an `m`-gon inner core circle if center is clear!
        let mut min_hole_r = f64::INFINITY;
        for hcw in holes_cw {
            for &id in hcw {
                min_hole_r = min_hole_r.min(dist2(pts[id], c0));
            }
        }
        if min_hole_r < 0.34 * r_out {
            return None;
        }
        r_in = 0.58 * min_hole_r;
        let mut synth = Vec::with_capacity(m);
        for &oid in outer_ccw {
            let dir = norm2(sub2(pts[oid], c0));
            let id = pts.len();
            pts.push(add2(c0, mul2(dir, r_in)));
            synth.push(id);
        }
        let Some((core_q, _)) = pave_disc_square_ogrid_2d(pts, &synth, false) else {
            pts.truncate(pts_start);
            return None;
        };
        out_quads.extend_from_slice(&core_q);
        inner_ccw = synth;
        bolt_hole_indices = (0..holes_cw.len()).collect();
    }

    if r_out <= r_in * 1.08 {
        pts.truncate(pts_start);
        return None;
    }

    let dth_col = tau / (m as f64);
    let th_of = |p: [f64; 2]| -> f64 { (p[1] - c0[1]).atan2(p[0] - c0[0]) };
    let th_base = th_of(pts[outer_ccw[0]]);
    for i in 0..m {
        let target = th_base + (i as f64) * dth_col;
        if wrap_pi_2d(th_of(pts[outer_ccw[i]]) - target).abs() > 0.65 * dth_col
            || wrap_pi_2d(th_of(pts[inner_ccw[i]]) - target).abs() > 0.65 * dth_col
        {
            pts.truncate(pts_start);
            return None;
        }
    }

    let r_mid = (r_in * r_out).sqrt();
    let h_mid = tau * r_mid / (m as f64);
    let kr = (((r_out - r_in) / (0.72 * h_mid)).round() as usize).clamp(4, 18);
    let log_ratio = (r_out / r_in).ln();
    let d_log_r = log_ratio / (kr as f64);

    struct BoltWin {
        c0: usize,
        dc: usize,
        r0: usize,
        r1: usize,
        th_c: f64,
        rc: f64,
        hole_idx: usize,
    }
    let mut cell_taken = vec![vec![false; kr]; m];
    let mut windows = Vec::with_capacity(bolt_hole_indices.len());

    for &hi in &bolt_hole_indices {
        let hcw = &holes_cw[hi];
        if hcw.len() < 6 || !hcw.len().is_multiple_of(2) {
            pts.truncate(pts_start);
            return None;
        }
        let mut cs = 0.0_f64;
        let mut sn = 0.0_f64;
        let mut r_sum = 0.0_f64;
        for &id in hcw {
            let th = th_of(pts[id]);
            cs += th.cos();
            sn += th.sin();
            r_sum += dist2(pts[id], c0);
        }
        let th_c = sn.atan2(cs);
        let rc = (r_sum / hcw.len() as f64).max(1e-6);

        let mut dth_min = f64::INFINITY;
        let mut dth_max = f64::NEG_INFINITY;
        let mut lr_min = f64::INFINITY;
        let mut lr_max = f64::NEG_INFINITY;
        for &id in hcw {
            let p = pts[id];
            let r = dist2(p, c0);
            if r <= r_in * 1.01 || r >= r_out * 0.99 {
                pts.truncate(pts_start);
                return None;
            }
            let dth = wrap_pi_2d(th_of(p) - th_c);
            dth_min = dth_min.min(dth);
            dth_max = dth_max.max(dth);
            let lr = (r / r_in).ln();
            lr_min = lr_min.min(lr);
            lr_max = lr_max.max(lr);
        }

        let pad_th = 0.25 * dth_col;
        let pad_lr = 0.25 * d_log_r;
        let rel_lo = (th_c + dth_min - pad_th - th_base).rem_euclid(tau);
        let col0 = (rel_lo / dth_col).floor() as usize % m;
        let col0_th = th_base + (col0 as f64) * dth_col;
        let span_th = (dth_max - dth_min) + 2.0 * pad_th;
        let end_off = wrap_pi_2d((th_c + dth_max + pad_th) - col0_th).max(span_th);
        let dc = ((end_off / dth_col).ceil() as usize).clamp(2, m / 2);

        let r0 = (((lr_min - pad_lr) / d_log_r).floor().max(0.0) as usize).min(kr - 2);
        let r1 = (((lr_max + pad_lr) / d_log_r).ceil().max((r0 + 2) as f64) as usize).min(kr);
        if r1 <= r0 + 1 {
            pts.truncate(pts_start);
            return None;
        }
        for sc in 0..dc {
            let col = (col0 + sc) % m;
            for taken in &mut cell_taken[col][r0..r1] {
                if *taken {
                    pts.truncate(pts_start);
                    return None;
                }
                *taken = true;
            }
        }
        windows.push(BoltWin {
            c0: col0,
            dc,
            r0,
            r1,
            th_c,
            rc,
            hole_idx: hi,
        });
    }

    let mut g_vid = vec![vec![NONE; kr + 1]; m];
    for i in 0..m {
        g_vid[i][0] = inner_ccw[i];
        g_vid[i][kr] = outer_ccw[i];
    }
    let ensure_node = |col: usize, row: usize, gv: &mut [Vec<usize>], pts_arr: &mut Vec<[f64; 2]>| -> usize {
        let c = col % m;
        if gv[c][row] != NONE {
            return gv[c][row];
        }
        let t = row as f64 / kr as f64;
        let r0_i = dist2(pts_arr[inner_ccw[c]], c0);
        let r1_i = dist2(pts_arr[outer_ccw[c]], c0);
        let r = r0_i * (r1_i / r0_i.max(1e-9)).powf(t);
        let th0 = th_of(pts_arr[inner_ccw[c]]);
        let th1 = th_of(pts_arr[outer_ccw[c]]);
        let th = th0 + t * wrap_pi_2d(th1 - th0);
        let id = pts_arr.len();
        pts_arr.push([c0[0] + r * th.cos(), c0[1] + r * th.sin()]);
        gv[c][row] = id;
        id
    };

    // 1. Emit all undisturbed polar annular grid quads (CCW: `+e_r` x `+e_theta` = `+1`)
    for (col, col_taken) in cell_taken.iter().enumerate() {
        let c_next = (col + 1) % m;
        for (row, &taken) in col_taken.iter().enumerate() {
            if taken {
                continue;
            }
            let v_r0_c0 = ensure_node(col, row, &mut g_vid, pts);
            let v_r1_c0 = ensure_node(col, row + 1, &mut g_vid, pts);
            let v_r1_c1 = ensure_node(c_next, row + 1, &mut g_vid, pts);
            let v_r0_c1 = ensure_node(c_next, row, &mut g_vid, pts);
            out_quads.push([v_r0_c0, v_r1_c0, v_r1_c1, v_r0_c1]);
        }
    }

    // 2. Pave each bolt window in conformal log-polar `(U = rc * ln(r / rc), V = rc * wrap_pi(th - th_c))`
    for win in &windows {
        let mut p_outer_ids = Vec::with_capacity(2 * (win.dc + (win.r1 - win.r0)));
        for row in win.r0..win.r1 {
            p_outer_ids.push(ensure_node(win.c0, row, &mut g_vid, pts));
        }
        for sc in 0..win.dc {
            p_outer_ids.push(ensure_node(win.c0 + sc, win.r1, &mut g_vid, pts));
        }
        for row in ((win.r0 + 1)..=win.r1).rev() {
            p_outer_ids.push(ensure_node(win.c0 + win.dc, row, &mut g_vid, pts));
        }
        for sc in (1..=win.dc).rev() {
            p_outer_ids.push(ensure_node(win.c0 + sc, win.r0, &mut g_vid, pts));
        }

        let to_log_polar = |p: [f64; 2]| -> [f64; 2] {
            let r = dist2(p, c0).max(1e-12);
            let th = (p[1] - c0[1]).atan2(p[0] - c0[0]);
            [win.rc * (r / win.rc).ln(), win.rc * wrap_pi_2d(th - win.th_c)]
        };

        let hcw = &holes_cw[win.hole_idx];
        let mut loc_pts = Vec::with_capacity(p_outer_ids.len() + hcw.len() + 64);
        let mut loc_to_glob = Vec::with_capacity(p_outer_ids.len() + hcw.len());
        for &gid in &p_outer_ids {
            loc_to_glob.push(gid);
            loc_pts.push(to_log_polar(pts[gid]));
        }
        let loc_outer: Vec<usize> = (0..p_outer_ids.len()).collect();
        let mut loc_hole = Vec::with_capacity(hcw.len());
        for &gid in hcw {
            let lid = loc_to_glob.len();
            loc_to_glob.push(gid);
            loc_pts.push(to_log_polar(pts[gid]));
            loc_hole.push(lid);
        }
        let fixed_cnt = loc_to_glob.len();
        let hole_chk: Vec<[f64; 2]> = loc_hole.iter().map(|&l| loc_pts[l]).collect();
        if signed_poly_area_2d(&hole_chk) > 0.0 {
            loc_hole.reverse();
        }
        let out_chk: Vec<[f64; 2]> = loc_outer.iter().map(|&l| loc_pts[l]).collect();
        let hole_chk2: Vec<[f64; 2]> = loc_hole.iter().map(|&l| loc_pts[l]).collect();
        let exp_area = signed_poly_area_2d(&out_chk) + signed_poly_area_2d(&hole_chk2);
        if exp_area <= 1e-12 {
            pts.truncate(pts_start);
            return None;
        }
        let mut exp_bdy = Vec::with_capacity(fixed_cnt);
        for i in 0..loc_outer.len() {
            exp_bdy.push(dir_edge_u64(loc_outer[i], loc_outer[(i + 1) % loc_outer.len()]));
        }
        for i in 0..loc_hole.len() {
            exp_bdy.push(dir_edge_u64(loc_hole[i], loc_hole[(i + 1) % loc_hole.len()]));
        }
        exp_bdy.sort_unstable();

        let Some(p_quads) = pave_single_hole_pocket_ogrid(&mut loc_pts, &loc_outer, &loc_hole, chiral_sign)
            .or_else(|| pave_2d_pocket_all_quads(&mut loc_pts, &loc_outer, &[loc_hole], h_ideal))
        else {
            pts.truncate(pts_start);
            return None;
        };
        winslow_fair_2d(&mut loc_pts, fixed_cnt, &p_quads, 10);
        if !verify_2d_cap_quads(&loc_pts, &p_quads, &exp_bdy, exp_area) {
            pts.truncate(pts_start);
            return None;
        }

        let base_gid = pts.len();
        for &[u_lp, v_lp] in &loc_pts[fixed_cnt..] {
            let r = win.rc * (u_lp / win.rc).exp();
            let th = win.th_c + v_lp / win.rc;
            pts.push([c0[0] + r * th.cos(), c0[1] + r * th.sin()]);
        }
        let map_g = |lid: usize| -> usize {
            if lid < fixed_cnt {
                loc_to_glob[lid]
            } else {
                base_gid + (lid - fixed_cnt)
            }
        };
        for &q in &p_quads {
            out_quads.push([map_g(q[0]), map_g(q[1]), map_g(q[2]), map_g(q[3])]);
        }
    }

    Some(out_quads)
}
