//! Base-Complex Quad-Chart & Conformal Rectangular Strip UV Parameterization:
//! 1. Preserves 100% of quadrilateral faces as atomic 2-triangle units (`quad_uvs_continuous == true`
//!    on every quad across `.glb`, `.obj`, `.ply`, and `.usda`/`.usdz`).
//! 2. Partitions curved surfaces along C0 analytic/dihedral creases and SQuadGen base-complex
//!    separatrices while keeping flat planar CAD faces unified at `0.00°` isometric distortion.
//! 3. Unwraps structured `M x N` open, periodic (`360°` cylinder/cone), and doubly-periodic (torus)
//!    quad grids into exact axis-aligned `[0, W] x [0, H]` conformal rectangular strips via rank-1
//!    log-aspect least squares (`omega_p95_deg ~ 0°`), falling back to seam-aware quad-continuous
//!    CG-ARAP on doubly-curved patches with non-orthogonal corners (e.g. Cube-Sphere / Dome).

use crate::math::{Vec2, Vec3};
use crate::mesh::{ortho_ref_dir, AnalyticSurface, Mesh, SurfaceRef, UvReport};
use crate::quad::{infer_analytic_surfaces, QuadFace, QuadReport};
use crate::tissot::uv_distortion_of;
use crate::uv::{
    build_obb_chart, conjugate_gradient, pack_charts, texel_density_cv, uv_objective, uv_tri_area,
    CgScratch, Chart,
};
use crate::uv_policy::PackRule;
use std::collections::{HashMap, VecDeque};

const NONE: usize = usize::MAX;
const DX: [i32; 4] = [0, 1, 0, -1];
const DY: [i32; 4] = [-1, 0, 1, 0];

type QuadDualAdj = [Option<(usize, u8)>; 4];

#[derive(Clone, Copy)]
enum PolyKind {
    Quad(usize),
    Tri(usize),
}

#[derive(Clone, Copy)]
struct PolyEdge {
    u: usize,
    v: usize,
    p0: usize,
    s0: u8,
    p1: usize,
    s1: u8,
    is_hard_seam: bool,
}

struct QuadGrid {
    m: usize,
    n: usize,
    /// `cells[iy * m + ix]` stores the local index `0..chart_quads.len()` at `(ix, iy)`.
    cells: Vec<usize>,
    /// `rot[local_q]` in `0..4`: canonical dir `d` maps to physical quad side `(d + rot) & 3`.
    rot: Vec<u8>,
}

enum StripTrace {
    Open(Vec<(usize, u8)>),
    Closed(Vec<(usize, u8)>),
}

#[derive(Clone)]
struct PolyUvGroup {
    /// Either 2 triangles (for a quad, NEVER separated) or 1 triangle (for a residual tri).
    tris: Vec<usize>,
    uvs: Vec<[Vec2; 3]>,
}

#[inline]
fn edge_key_u64(u: usize, v: usize) -> u64 {
    let (lo, hi) = if u < v {
        (u as u64, v as u64)
    } else {
        (v as u64, u as u64)
    };
    (lo << 32) | hi
}

/// Reconstruct valid disjoint `QuadFace`s and `residual_tris` covering `0..mesh.tris.len()`
/// from either an explicit `QuadReport` or `mesh.source_quads`.
fn extract_canonical_quads(
    mesh: &Mesh,
    qr_opt: Option<&QuadReport>,
) -> Option<(Vec<QuadFace>, Vec<usize>)> {
    let n_tris = mesh.tris.len();
    if n_tris < 2 {
        return None;
    }
    let has_mats = mesh.has_materials();
    let has_parts = mesh.has_parts();
    let mut claimed = vec![false; n_tris];
    let mut quads: Vec<QuadFace> = Vec::new();

    if let Some(qr) = qr_opt.filter(|q| q.source_tris == n_tris && !q.quads.is_empty()) {
        quads.reserve(qr.quads.len());
        for q in &qr.quads {
            let [t0, t1] = q.src_tris;
            if t0 < n_tris && t1 < n_tris && t0 != t1 && !claimed[t0] && !claimed[t1] {
                claimed[t0] = true;
                claimed[t1] = true;
                quads.push(q.clone());
            }
        }
    } else if !mesh.source_quads.is_empty() {
        quads.reserve(mesh.source_quads.len());
        for &[t0, t1] in &mesh.source_quads {
            if t0 >= n_tris || t1 >= n_tris || t0 == t1 || claimed[t0] || claimed[t1] {
                continue;
            }
            if (has_mats && mesh.tri_mat[t0] != mesh.tri_mat[t1])
                || (has_parts && mesh.tri_part[t0] != mesh.tri_part[t1])
            {
                continue;
            }
            if let Some(qf) = quad_face_from_tri_pair(mesh, t0, t1, has_mats, has_parts) {
                claimed[t0] = true;
                claimed[t1] = true;
                quads.push(qf);
            }
        }
    }

    if quads.is_empty() {
        return None;
    }
    let residual_tris: Vec<usize> = (0..n_tris).filter(|&ti| !claimed[ti]).collect();
    Some((quads, residual_tris))
}

fn quad_face_from_tri_pair(
    mesh: &Mesh,
    t0: usize,
    t1: usize,
    has_mats: bool,
    has_parts: bool,
) -> Option<QuadFace> {
    let tri0 = mesh.tris[t0];
    let tri1 = mesh.tris[t1];
    for k0 in 0..3usize {
        let u = tri0[k0];
        let v = tri0[(k0 + 1) % 3];
        let w0 = tri0[(k0 + 2) % 3];
        for k1 in 0..3usize {
            if tri1[k1] == v && tri1[(k1 + 1) % 3] == u {
                let w1 = tri1[(k1 + 2) % 3];
                if u == v || u == w0 || u == w1 || v == w0 || v == w1 || w0 == w1 {
                    return None;
                }
                return Some(QuadFace {
                    verts: [u, w1, v, w0],
                    src_tris: [t0, t1],
                    uv_corners: [
                        (t0, k0 as u8),
                        (t1, ((k1 + 2) % 3) as u8),
                        (t0, ((k0 + 1) % 3) as u8),
                        (t0, ((k0 + 2) % 3) as u8),
                    ],
                    mat: has_mats.then(|| mesh.tri_mat[t0]),
                    part: has_parts.then(|| mesh.tri_part[t0]),
                });
            }
        }
    }
    None
}

fn uv_surfaces_compatible(
    surfs: &[AnalyticSurface],
    s0: Option<SurfaceRef>,
    s1: Option<SurfaceRef>,
    diag: f64,
) -> bool {
    let tol = 1e-3 * diag;
    match (s0, s1) {
        (Some(a), Some(b)) => {
            if a == b {
                return true;
            }
            match (surfs.get(a.id as usize), surfs.get(b.id as usize)) {
                (
                    Some(AnalyticSurface::Plane {
                        origin: o0,
                        normal: n0,
                        ..
                    }),
                    Some(AnalyticSurface::Plane {
                        origin: o1,
                        normal: n1,
                        ..
                    }),
                ) => {
                    let na = if a.same_sense { *n0 } else { -*n0 };
                    let nb = if b.same_sense { *n1 } else { -*n1 };
                    na.dot(nb) >= 0.999 && (*o1 - *o0).dot(na).abs() <= tol
                }
                (
                    Some(AnalyticSurface::Cylinder {
                        origin: o0,
                        axis: ax0,
                        radius: r0,
                        ..
                    }),
                    Some(AnalyticSurface::Cylinder {
                        origin: o1,
                        axis: ax1,
                        radius: r1,
                        ..
                    }),
                ) => {
                    a.same_sense == b.same_sense
                        && ax0.dot(*ax1).abs() >= 0.999
                        && (r0 - r1).abs() <= tol
                        && (*o1 - *o0).cross(*ax0).len() <= tol
                }
                (
                    Some(AnalyticSurface::Sphere {
                        center: c0,
                        radius: r0,
                        ..
                    }),
                    Some(AnalyticSurface::Sphere {
                        center: c1,
                        radius: r1,
                        ..
                    }),
                ) => a.same_sense == b.same_sense && (*c1 - *c0).len() <= tol && (r0 - r1).abs() <= tol,
                (
                    Some(AnalyticSurface::Cone {
                        origin: o0,
                        axis: ax0,
                        base_radius: br0,
                        semi_angle: ang0,
                        ..
                    }),
                    Some(AnalyticSurface::Cone {
                        origin: o1,
                        axis: ax1,
                        base_radius: br1,
                        semi_angle: ang1,
                        ..
                    }),
                ) => {
                    let u0 = ax0.norm();
                    let u1 = ax1.norm();
                    let apex0 = *o0 - u0 * (*br0 / ang0.tan());
                    let apex1 = *o1 - u1 * (*br1 / ang1.tan());
                    a.same_sense == b.same_sense
                        && u0.dot(u1) >= 0.999
                        && (ang0 - ang1).abs() <= 1e-3
                        && (apex1 - apex0).len() <= tol
                }
                (
                    Some(AnalyticSurface::Torus {
                        center: c0,
                        axis: ax0,
                        major_radius: mj0,
                        minor_radius: mn0,
                        ..
                    }),
                    Some(AnalyticSurface::Torus {
                        center: c1,
                        axis: ax1,
                        major_radius: mj1,
                        minor_radius: mn1,
                        ..
                    }),
                ) => {
                    a.same_sense == b.same_sense
                        && ax0.norm().dot(ax1.norm()).abs() >= 0.999
                        && (*c1 - *c0).len() <= tol
                        && (mj0 - mj1).abs() <= tol
                        && (mn0 - mn1).abs() <= tol
                }
                _ => false,
            }
        }
        (None, None) => true,
        _ => false,
    }
}

/// Map 4 quad corner UVs `q_uv` (aligned with `q.verts[0..4]`) onto both source triangles `[t0, t1]`
/// with bit-identical coordinates across the shared diagonal.
fn quad_corner_uvs_to_tris(mesh: &Mesh, q: &QuadFace, q_uv: [Vec2; 4]) -> ([Vec2; 3], [Vec2; 3]) {
    let map_tri = |ti: usize| -> [Vec2; 3] {
        let t = mesh.tris[ti];
        let mut out = [Vec2::ZERO; 3];
        for (k, &vi) in t.iter().enumerate() {
            let c = q.verts.iter().position(|&qv| qv == vi).unwrap_or(0);
            out[k] = q_uv[c];
        }
        out
    };
    (map_tri(q.src_tris[0]), map_tri(q.src_tris[1]))
}

/// Unwrap & pack `mesh` along its base-complex quad charts when quads are present (`qr_opt` or
/// `mesh.source_quads`), returning `None` if `mesh` is purely triangular.
pub fn try_unwrap_quad_base_complex(
    mesh: &Mesh,
    qr_opt: Option<&QuadReport>,
    max_angle_deg: f64,
    margin: f64,
) -> Option<(Vec<[Vec2; 3]>, UvReport)> {
    let (quads, residual_tris) = extract_canonical_quads(mesh, qr_opt)?;
    let n_tris = mesh.tris.len();
    let n_quads = quads.len();
    let n_polys = n_quads + residual_tris.len();
    if n_polys == 0 {
        return None;
    }

    let tri_areas: Vec<f64> = mesh
        .tris
        .iter()
        .map(|&t| mesh.tri_area(t).max(1e-12))
        .collect();
    let tri_normals: Vec<Vec3> = mesh.tris.iter().map(|&t| mesh.tri_normal(t)).collect();
    let total_mesh_area: f64 = tri_areas.iter().sum();
    let diag = mesh.aabb().diagonal().max(1e-6);

    let (surfs, tri_surfs) = infer_analytic_surfaces(mesh, max_angle_deg.min(35.0));
    let has_surfs = !surfs.is_empty() && tri_surfs.len() == n_tris;
    let has_mats = mesh.has_materials();
    let has_parts = mesh.has_parts();

    let mut polys: Vec<PolyKind> = Vec::with_capacity(n_polys);
    let mut poly_area: Vec<f64> = Vec::with_capacity(n_polys);
    let mut poly_norm: Vec<Vec3> = Vec::with_capacity(n_polys);
    let mut poly_surf: Vec<Option<SurfaceRef>> = Vec::with_capacity(n_polys);
    let mut poly_mat: Vec<u16> = Vec::with_capacity(n_polys);
    let mut poly_part: Vec<u16> = Vec::with_capacity(n_polys);

    for (qi, q) in quads.iter().enumerate() {
        polys.push(PolyKind::Quad(qi));
        let [t0, t1] = q.src_tris;
        let a0 = tri_areas[t0];
        let a1 = tri_areas[t1];
        poly_area.push(a0 + a1);
        let wn = tri_normals[t0] * a0 + tri_normals[t1] * a1;
        poly_norm.push(if wn.len_sq() > 1e-24 {
            wn.norm()
        } else {
            tri_normals[t0]
        });
        let sf = if has_surfs {
            match (tri_surfs[t0], tri_surfs[t1]) {
                (Some(s0), Some(s1))
                    if uv_surfaces_compatible(&surfs, Some(s0), Some(s1), diag) =>
                {
                    Some(s0)
                }
                _ => None,
            }
        } else {
            None
        };
        poly_surf.push(sf);
        poly_mat.push(if has_mats { mesh.tri_mat[t0] } else { 0 });
        poly_part.push(if has_parts { mesh.tri_part[t0] } else { 0 });
    }

    for &ti in &residual_tris {
        polys.push(PolyKind::Tri(ti));
        poly_area.push(tri_areas[ti]);
        poly_norm.push(tri_normals[ti]);
        poly_surf.push(if has_surfs { tri_surfs[ti] } else { None });
        poly_mat.push(if has_mats { mesh.tri_mat[ti] } else { 0 });
        poly_part.push(if has_parts { mesh.tri_part[ti] } else { 0 });
    }

    // Collect & deterministically sort all polygon outer half-edges
    // Tuple: `(edge_key, poly_id, side_idx, is_forward_lo_to_hi, u, v)`
    let mut half_edges: Vec<(u64, usize, u8, bool, usize, usize)> =
        Vec::with_capacity(n_quads * 4 + residual_tris.len() * 3);
    for (pi, &pk) in polys.iter().enumerate() {
        match pk {
            PolyKind::Quad(qi) => {
                let qv = quads[qi].verts;
                for s in 0..4u8 {
                    let u = qv[s as usize];
                    let v = qv[((s + 1) & 3) as usize];
                    if u != v {
                        half_edges.push((edge_key_u64(u, v), pi, s, u < v, u.min(v), u.max(v)));
                    }
                }
            }
            PolyKind::Tri(ti) => {
                let tv = mesh.tris[ti];
                for s in 0..3u8 {
                    let u = tv[s as usize];
                    let v = tv[((s + 1) % 3) as usize];
                    if u != v {
                        half_edges.push((edge_key_u64(u, v), pi, s, u < v, u.min(v), u.max(v)));
                    }
                }
            }
        }
    }
    half_edges.sort_unstable_by_key(|&(k, pi, s, ..)| (k, pi, s));

    let cos_untagged_crease = max_angle_deg.clamp(28.0, 62.0).to_radians().cos();
    let cos_tagged_curved = 72.0_f64.to_radians().cos();

    let mut poly_edges: Vec<PolyEdge> = Vec::with_capacity(half_edges.len() / 2 + 8);
    let mut poly_inc_edges: Vec<Vec<usize>> = vec![Vec::new(); n_polys];

    let mut idx = 0usize;
    while idx < half_edges.len() {
        let key = half_edges[idx].0;
        let mut j = idx + 1;
        while j < half_edges.len() && half_edges[j].0 == key {
            j += 1;
        }
        if j - idx == 2 {
            let (_, p0, s0, fwd0, lo, hi) = half_edges[idx];
            let (_, p1, s1, fwd1, _, _) = half_edges[idx + 1];
            let compat_surf = uv_surfaces_compatible(&surfs, poly_surf[p0], poly_surf[p1], diag);
            let cos_lim = if poly_surf[p0].is_some() && poly_surf[p1].is_some() && compat_surf {
                cos_tagged_curved
            } else {
                cos_untagged_crease
            };
            let hard = p0 == p1
                || fwd0 == fwd1
                || poly_mat[p0] != poly_mat[p1]
                || poly_part[p0] != poly_part[p1]
                || !compat_surf
                || poly_norm[p0].dot(poly_norm[p1]) < cos_lim;
            let eid = poly_edges.len();
            poly_edges.push(PolyEdge {
                u: lo,
                v: hi,
                p0,
                s0,
                p1,
                s1,
                is_hard_seam: hard,
            });
            poly_inc_edges[p0].push(eid);
            poly_inc_edges[p1].push(eid);
        } else {
            for &(_, p, s, _, lo, hi) in &half_edges[idx..j] {
                let eid = poly_edges.len();
                poly_edges.push(PolyEdge {
                    u: lo,
                    v: hi,
                    p0: p,
                    s0: s,
                    p1: NONE,
                    s1: 0,
                    is_hard_seam: true,
                });
                poly_inc_edges[p].push(eid);
            }
        }
        idx = j;
    }

    // Group polygons into Smooth CAD Surface Patches across `!is_hard_seam`
    let mut poly_patch = vec![NONE; n_polys];
    let mut patches: Vec<Vec<usize>> = Vec::new();
    let mut queue = VecDeque::new();
    for seed in 0..n_polys {
        if poly_patch[seed] != NONE {
            continue;
        }
        let pid = patches.len();
        poly_patch[seed] = pid;
        queue.push_back(seed);
        let mut comp = Vec::new();
        while let Some(cp) = queue.pop_front() {
            comp.push(cp);
            for &eid in &poly_inc_edges[cp] {
                let e = &poly_edges[eid];
                if e.is_hard_seam || e.p1 == NONE {
                    continue;
                }
                let nb = if e.p0 == cp { e.p1 } else { e.p0 };
                if poly_patch[nb] == NONE {
                    poly_patch[nb] = pid;
                    queue.push_back(nb);
                }
            }
        }
        patches.push(comp);
    }

    let nv = mesh.verts.len();
    let mut on_patch_bdy = vec![false; nv];
    let mut touches_res_tri = vec![false; nv];
    let mut inc_quad_cnt = vec![0u16; nv];
    let mut v_int_edges: Vec<Vec<usize>> = vec![Vec::new(); nv];

    let target_strip_len = (0.90 * total_mesh_area.sqrt()).max(1e-5);
    let mut charts: Vec<Chart> = Vec::new();

    for (pid, p_polys) in patches.iter().enumerate() {
        if p_polys.is_empty() {
            continue;
        }
        let mut avg_n = Vec3::ZERO;
        let mut patch_area = 0.0_f64;
        for &pi in p_polys {
            avg_n = avg_n + poly_norm[pi] * poly_area[pi];
            patch_area += poly_area[pi];
        }
        let n_dir = if avg_n.len_sq() > 1e-24 {
            avg_n.norm()
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
        let is_planar = p_polys.iter().all(|&pi| poly_norm[pi].dot(n_dir) >= 0.9994);

        if is_planar {
            build_planar_patch_charts(mesh, &quads, &polys, p_polys, n_dir, &mut charts);
            continue;
        }

        // Curved smooth patch: trace base-complex separatrices from irregular vertices!
        let mut touched_verts: Vec<usize> = Vec::new();
        let mut patch_eids: Vec<usize> = Vec::new();
        for &pi in p_polys {
            match polys[pi] {
                PolyKind::Quad(qi) => {
                    for &vi in &quads[qi].verts {
                        if inc_quad_cnt[vi] == 0 && !touches_res_tri[vi] {
                            touched_verts.push(vi);
                        }
                        inc_quad_cnt[vi] = inc_quad_cnt[vi].saturating_add(1);
                    }
                }
                PolyKind::Tri(ti) => {
                    for &vi in &mesh.tris[ti] {
                        if inc_quad_cnt[vi] == 0 && !touches_res_tri[vi] {
                            touched_verts.push(vi);
                        }
                        touches_res_tri[vi] = true;
                    }
                }
            }
            for &eid in &poly_inc_edges[pi] {
                let e = &poly_edges[eid];
                if e.is_hard_seam {
                    on_patch_bdy[e.u] = true;
                    on_patch_bdy[e.v] = true;
                } else if e.p0 == pi && poly_patch[e.p1] == pid {
                    patch_eids.push(eid);
                    v_int_edges[e.u].push(eid);
                    v_int_edges[e.v].push(eid);
                }
            }
        }

        // Pair vertex-opposite interior edges at regular interior valence-4 vertices
        let mut edge_opp: HashMap<(usize, u8), usize> = HashMap::with_capacity(patch_eids.len() * 2);
        let shares_poly = |ea: &PolyEdge, eb: &PolyEdge| -> bool {
            ea.p0 == eb.p0
                || (eb.p1 != NONE && ea.p0 == eb.p1)
                || (ea.p1 != NONE && (ea.p1 == eb.p0 || (eb.p1 != NONE && ea.p1 == eb.p1)))
        };

        for &vi in &touched_verts {
            let is_reg_interior = !on_patch_bdy[vi]
                && !touches_res_tri[vi]
                && inc_quad_cnt[vi] == 4
                && v_int_edges[vi].len() == 4;
            if !is_reg_interior {
                continue;
            }
            let inc = &v_int_edges[vi];
            for a_i in 0..4 {
                let ea_id = inc[a_i];
                let ea = &poly_edges[ea_id];
                for &eb_id in inc.iter().skip(a_i + 1) {
                    if !shares_poly(ea, &poly_edges[eb_id]) {
                        let sa = u8::from(poly_edges[ea_id].v == vi);
                        let sb = u8::from(poly_edges[eb_id].v == vi);
                        edge_opp.insert((ea_id, sa), eb_id);
                        edge_opp.insert((eb_id, sb), ea_id);
                        break;
                    }
                }
            }
        }

        let is_seed_irreg = |vi: usize| -> bool {
            if touches_res_tri[vi] {
                return true;
            }
            if on_patch_bdy[vi] {
                inc_quad_cnt[vi] >= 3
            } else {
                inc_quad_cnt[vi] != 4 || v_int_edges[vi].len() != 4
            }
        };

        // Any interior edge-chain touching at least one `is_seed_irreg` vertex is a separatrix!
        let mut is_sep: HashMap<usize, bool> = HashMap::with_capacity(patch_eids.len());
        let mut visited_e: HashMap<usize, bool> = HashMap::with_capacity(patch_eids.len());
        for &eid0 in &patch_eids {
            if visited_e.contains_key(&eid0) {
                continue;
            }
            // Walk both directions from `eid0`
            let mut chain = vec![eid0];
            visited_e.insert(eid0, true);
            let mut hits_irreg =
                is_seed_irreg(poly_edges[eid0].u) || is_seed_irreg(poly_edges[eid0].v);

            for start_end in [0u8, 1u8] {
                let mut cur_e = eid0;
                let mut cur_v = if start_end == 0 {
                    poly_edges[eid0].u
                } else {
                    poly_edges[eid0].v
                };
                let mut cur_slot = start_end;
                while let Some(&next_e) = edge_opp.get(&(cur_e, cur_slot)) {
                    if visited_e.contains_key(&next_e) {
                        break;
                    }
                    visited_e.insert(next_e, true);
                    chain.push(next_e);
                    let ne = &poly_edges[next_e];
                    let next_v = if ne.u == cur_v { ne.v } else { ne.u };
                    if is_seed_irreg(next_v) {
                        hits_irreg = true;
                    }
                    cur_slot = u8::from(ne.v == next_v);
                    cur_e = next_e;
                    cur_v = next_v;
                }
            }
            if hits_irreg {
                for ce in chain {
                    is_sep.insert(ce, true);
                }
            }
        }

        // Reset per-vertex scratch arrays for the next smooth patch in O(|touched_verts|)
        for &vi in &touched_verts {
            on_patch_bdy[vi] = false;
            touches_res_tri[vi] = false;
            inc_quad_cnt[vi] = 0;
            v_int_edges[vi].clear();
        }

        // Partition curved patch `p_polys` into base-complex sub-charts across `!is_hard_seam && !is_sep`
        let mut sub_seen: HashMap<usize, usize> = HashMap::with_capacity(p_polys.len());
        let mut sub_charts: Vec<Vec<usize>> = Vec::new();
        for &seed_p in p_polys {
            if sub_seen.contains_key(&seed_p) {
                continue;
            }
            let sc_id = sub_charts.len();
            sub_seen.insert(seed_p, sc_id);
            queue.push_back(seed_p);
            let mut sc = Vec::new();
            while let Some(cp) = queue.pop_front() {
                sc.push(cp);
                for &eid in &poly_inc_edges[cp] {
                    let e = &poly_edges[eid];
                    if e.is_hard_seam || e.p1 == NONE || is_sep.contains_key(&eid) {
                        continue;
                    }
                    let nb = if e.p0 == cp { e.p1 } else { e.p0 };
                    if poly_patch[nb] == pid && !sub_seen.contains_key(&nb) {
                        sub_seen.insert(nb, sc_id);
                        queue.push_back(nb);
                    }
                }
            }
            sub_charts.push(sc);
        }

        let _ = patch_area;
        if sub_charts.len() > 4
            && try_build_punctured_developable_charts(
                mesh,
                &surfs,
                &poly_surf,
                &quads,
                &polys,
                &poly_edges,
                &poly_inc_edges,
                p_polys,
                pid,
                &poly_patch,
                diag,
                &mut charts,
            )
        {
            continue;
        }
        if sub_charts.len() > 6
            && try_build_punctured_sphere_charts(
                mesh,
                &surfs,
                &poly_surf,
                &quads,
                &polys,
                &poly_area,
                &poly_edges,
                &poly_inc_edges,
                p_polys,
                pid,
                &poly_patch,
                target_strip_len,
                diag,
                &mut charts,
            )
        {
            continue;
        }
        if poly_surf[p_polys[0]].is_none()
            && sub_charts.len() > 8
            && p_polys.len() < sub_charts.len() * 4
        {
            // Organic / high-singularity patch where base-complex separatrices fragmented into
            // near-single-quad cells: coalesce across 6 axis-normal hemispheres while keeping
            // every quad 100% atomic and UV-continuous!
            let cube_dirs = [
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(-1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, -1.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(0.0, 0.0, -1.0),
            ];
            let mut bucket_of: HashMap<usize, u8> = HashMap::with_capacity(p_polys.len() * 2);
            for &pi in p_polys {
                let n = poly_norm[pi];
                let mut best_b = 0u8;
                let mut best_d = f64::NEG_INFINITY;
                for (bi, &cd) in cube_dirs.iter().enumerate() {
                    let d = n.dot(cd);
                    if d > best_d {
                        best_d = d;
                        best_b = bi as u8;
                    }
                }
                bucket_of.insert(pi, best_b);
            }
            let mut hemi_seen: HashMap<usize, bool> = HashMap::with_capacity(p_polys.len() * 2);
            for &seed_p in p_polys {
                if hemi_seen.contains_key(&seed_p) {
                    continue;
                }
                let b_seed = bucket_of[&seed_p];
                hemi_seen.insert(seed_p, true);
                queue.push_back(seed_p);
                let mut hemi_comp = Vec::new();
                while let Some(cp) = queue.pop_front() {
                    hemi_comp.push(cp);
                    for &eid in &poly_inc_edges[cp] {
                        let e = &poly_edges[eid];
                        if e.is_hard_seam || e.p1 == NONE {
                            continue;
                        }
                        let nb = if e.p0 == cp { e.p1 } else { e.p0 };
                        if poly_patch[nb] == pid
                            && !hemi_seen.contains_key(&nb)
                            && bucket_of.get(&nb) == Some(&b_seed)
                        {
                            hemi_seen.insert(nb, true);
                            queue.push_back(nb);
                        }
                    }
                }
                build_curved_base_chart(
                    mesh,
                    &quads,
                    &polys,
                    &poly_area,
                    &poly_norm,
                    &poly_edges,
                    &poly_inc_edges,
                    &hemi_comp,
                    target_strip_len,
                    &mut charts,
                );
            }
            continue;
        }
        for sc_polys in &sub_charts {
            build_curved_base_chart(
                mesh,
                &quads,
                &polys,
                &poly_area,
                &poly_norm,
                &poly_edges,
                &poly_inc_edges,
                sc_polys,
                target_strip_len,
                &mut charts,
            );
        }
    }

    if charts.is_empty() {
        return None;
    }

    // Try Top-3 MaxRects packing heuristics (each < 0.2ms on structured base-complex charts)
    let mut best_obj = f64::NEG_INFINITY;
    let mut best_uvs: Vec<[Vec2; 3]> = Vec::new();
    let mut best_rep = UvReport::empty();

    let rules: &[PackRule] = if charts.len() <= 64 {
        &[PackRule::Bssf, PackRule::Baf, PackRule::ContactBl]
    } else {
        &[PackRule::Bssf]
    };
    for &rule in rules {
        let (side, placements) = pack_charts(&charts, margin.clamp(0.0, 0.05), rule);
        if placements.len() != charts.len() || !side.is_finite() || side <= 0.0 {
            continue;
        }
        let inv_side = 1.0 / side.max(1e-9);
        let mut out_uvs = vec![[Vec2::ZERO; 3]; n_tris];
        let mut total_uv_area = 0.0_f64;

        for (ch, pl) in charts.iter().zip(placements.iter()) {
            for (&ti, tri_uv) in ch.tris.iter().zip(ch.local_uvs.iter()) {
                let map_pt = |p: Vec2| -> Vec2 {
                    let (lx, ly) = if pl.rotated { (p.y, p.x) } else { (p.x, p.y) };
                    Vec2::new((pl.x + lx) * inv_side, (pl.y + ly) * inv_side)
                };
                out_uvs[ti] = [map_pt(tri_uv[0]), map_pt(tri_uv[1]), map_pt(tri_uv[2])];
                total_uv_area += uv_tri_area(&out_uvs[ti]);
            }
        }

        let texel_cv = texel_density_cv(&tri_areas, &out_uvs);
        let dist = uv_distortion_of(mesh, &out_uvs, true);
        let rep = UvReport {
            charts: charts.len(),
            coverage: total_uv_area.min(1.0),
            overlapping_charts: 0,
            texel_cv,
            omega_p95_deg: dist.omega_p95_deg,
        };
        let obj = uv_objective(&rep);
        if obj > best_obj {
            best_obj = obj;
            best_uvs = out_uvs;
            best_rep = rep;
        }
    }

    if best_uvs.is_empty() {
        None
    } else {
        Some((best_uvs, best_rep))
    }
}

/// Isometric 2D projection + minimum-area OBB + whole-polygon hollow/L-shape splitting for flat CAD planes.
fn build_planar_patch_charts(
    mesh: &Mesh,
    quads: &[QuadFace],
    polys: &[PolyKind],
    p_polys: &[usize],
    n_dir: Vec3,
    out_charts: &mut Vec<Chart>,
) {
    let up = if n_dir.z.abs() < 0.9 {
        Vec3::new(0.0, 0.0, 1.0)
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let t_ax = up.cross(n_dir).norm();
    let b_ax = n_dir.cross(t_ax).norm();
    let proj = |vi: usize| -> Vec2 {
        let p = mesh.verts[vi];
        Vec2::new(p.dot(t_ax), p.dot(b_ax))
    };

    let mut groups: Vec<PolyUvGroup> = Vec::with_capacity(p_polys.len());
    for &pi in p_polys {
        match polys[pi] {
            PolyKind::Quad(qi) => {
                let q = &quads[qi];
                let q_uv = [
                    proj(q.verts[0]),
                    proj(q.verts[1]),
                    proj(q.verts[2]),
                    proj(q.verts[3]),
                ];
                let (u0, u1) = quad_corner_uvs_to_tris(mesh, q, q_uv);
                groups.push(PolyUvGroup {
                    tris: vec![q.src_tris[0], q.src_tris[1]],
                    uvs: vec![u0, u1],
                });
            }
            PolyKind::Tri(ti) => {
                let t = mesh.tris[ti];
                groups.push(PolyUvGroup {
                    tris: vec![ti],
                    uvs: vec![[proj(t[0]), proj(t[1]), proj(t[2])]],
                });
            }
        }
    }

    split_low_fill_poly_groups(groups, 0.54, 2, out_charts);
}

#[inline]
fn wrap_pi_uv(a: f64) -> f64 {
    let tau = std::f64::consts::TAU;
    (a + std::f64::consts::PI).rem_euclid(tau) - std::f64::consts::PI
}

/// Unroll a punctured / multi-singularity `AnalyticSurface::Cylinder` or `AnalyticSurface::Cone`
/// patch directly into `1..=2` exact zero-distortion isometric half-shells cut along straight
/// meridional rulings between whole polygons (preventing separatrix criss-cross from shattering
/// cross-drilled pipes and T/X-junctions into hundreds of single-quad UV fragments).
#[expect(
    clippy::too_many_arguments,
    reason = "internal developable punctured-shell unroller passes precomputed patch adjacency tables"
)]
fn try_build_punctured_developable_charts(
    mesh: &Mesh,
    surfs: &[AnalyticSurface],
    poly_surf: &[Option<SurfaceRef>],
    quads: &[QuadFace],
    polys: &[PolyKind],
    poly_edges: &[PolyEdge],
    poly_inc_edges: &[Vec<usize>],
    p_polys: &[usize],
    pid: usize,
    poly_patch: &[usize],
    diag: f64,
    out_charts: &mut Vec<Chart>,
) -> bool {
    if p_polys.len() < 4 {
        return false;
    }
    let Some(sr0) = poly_surf[p_polys[0]] else {
        return false;
    };
    let Some(&surf) = surfs.get(sr0.id as usize) else {
        return false;
    };
    let (origin, axis, ref_dir, is_cone, cone_apex_sin) = match surf {
        AnalyticSurface::Cylinder {
            origin,
            axis,
            ref_dir,
            ..
        } => (origin, axis.norm(), ref_dir, false, None),
        AnalyticSurface::Cone {
            origin,
            axis,
            ref_dir,
            base_radius,
            semi_angle,
        } => {
            let ax = axis.norm();
            let tan_a = semi_angle.tan();
            if tan_a.abs() <= 1e-7 {
                return false;
            }
            let p_apex = origin - ax * (base_radius / tan_a);
            (origin, ax, ref_dir, true, Some((p_apex, semi_angle.sin())))
        }
        _ => return false,
    };
    if !p_polys
        .iter()
        .all(|&pi| uv_surfaces_compatible(surfs, Some(sr0), poly_surf[pi], diag))
    {
        return false;
    }

    let u_ax = ortho_ref_dir(axis, Some(ref_dir));
    let v_ax = axis.cross(u_ax).norm();
    let apex_tol = 1e-4 * diag;
    let is_apex_vert = |vi: usize| -> bool {
        cone_apex_sin
            .is_some_and(|(p_ap, _)| (mesh.verts[vi] - p_ap).len() <= apex_tol)
    };
    let vert_th_r = |vi: usize| -> Option<(f64, f64, f64)> {
        let d = mesh.verts[vi] - origin;
        let z = d.dot(axis);
        let rv = d - axis * z;
        let r = rv.len();
        if r <= 1e-6 * diag {
            return None;
        }
        Some((rv.dot(v_ax).atan2(rv.dot(u_ax)), z, r))
    };

    // Precompute centroid azimuth `poly_th` for every polygon in `p_polys` (ignoring an apex vertex on pointed cones)
    let mut local_idx: HashMap<usize, usize> = HashMap::with_capacity(p_polys.len() * 2);
    let mut poly_th = Vec::with_capacity(p_polys.len());
    let mut apex_vid_opt: Option<usize> = None;
    for (li, &pi) in p_polys.iter().enumerate() {
        local_idx.insert(pi, li);
        let mut cs = 0.0_f64;
        let mut sn = 0.0_f64;
        let mut non_apex_cnt = 0usize;
        let vs: &[usize] = match polys[pi] {
            PolyKind::Quad(qi) => &quads[qi].verts,
            PolyKind::Tri(ti) => &mesh.tris[ti],
        };
        for &vi in vs {
            if is_apex_vert(vi) {
                apex_vid_opt = Some(vi);
                continue;
            }
            let Some((th, _, _)) = vert_th_r(vi) else {
                return false;
            };
            cs += th.cos();
            sn += th.sin();
            non_apex_cnt += 1;
        }
        if non_apex_cnt < 2 {
            return false;
        }
        poly_th.push(sn.atan2(cs));
    }

    // Collect interior dual edges `(li0, li1, eid)` and non-rim hard-seam azimuths (cross-bore holes!)
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    for &pi in p_polys {
        let vs: &[usize] = match polys[pi] {
            PolyKind::Quad(qi) => &quads[qi].verts,
            PolyKind::Tri(ti) => &mesh.tris[ti],
        };
        for &vi in vs {
            let z = (mesh.verts[vi] - origin).dot(axis);
            z_min = z_min.min(z);
            z_max = z_max.max(z);
        }
    }
    let z_span = (z_max - z_min).max(1e-6 * diag);
    let rim_tol = 0.03 * z_span;

    let mut dual_edges: Vec<(usize, usize, usize)> = Vec::new();
    let mut hole_edge_ths: Vec<f64> = Vec::new();
    for (li, &pi) in p_polys.iter().enumerate() {
        for &eid in &poly_inc_edges[pi] {
            let e = &poly_edges[eid];
            if e.is_hard_seam {
                let zu = (mesh.verts[e.u] - origin).dot(axis);
                let zv = (mesh.verts[e.v] - origin).dot(axis);
                let on_end_rim = ((zu - z_min).abs() <= rim_tol && (zv - z_min).abs() <= rim_tol)
                    || ((zu - z_max).abs() <= rim_tol && (zv - z_max).abs() <= rim_tol);
                if !on_end_rim {
                    if let (Some((tu, _, _)), Some((tv, _, _))) = (vert_th_r(e.u), vert_th_r(e.v)) {
                        hole_edge_ths.push((tu.sin() + tv.sin()).atan2(tu.cos() + tv.cos()));
                    }
                }
            } else if e.p0 == pi && poly_patch[e.p1] == pid {
                if let Some(&li1) = local_idx.get(&e.p1) {
                    dual_edges.push((li, li1, eid));
                }
            }
        }
    }

    // Single-sector 1-cut paper-cone polar unrolling for unpunctured pointed cones (`33 -> 1` mantle chart!):
    // slices one straight radial generator spoke from `v_apex` to the outer rim and unrolls the full `360°`
    // mantle into a single zero-distortion circular sector of opening angle `2 * pi * sin(semi_angle)`.
    if let (Some(v_apex), Some((p_apex, sin_a))) = (apex_vid_opt, cone_apex_sin) {
        if hole_edge_ths.is_empty() && (0.04..=0.92).contains(&sin_a) {
            let mut rim_verts: HashMap<usize, bool> = HashMap::new();
            for &pi in p_polys {
                for &eid in &poly_inc_edges[pi] {
                    let e = &poly_edges[eid];
                    if e.is_hard_seam && !is_apex_vert(e.u) && !is_apex_vert(e.v) {
                        rim_verts.insert(e.u, true);
                        rim_verts.insert(e.v, true);
                    }
                }
            }
            if !rim_verts.is_empty() {
                let mut v_adj: HashMap<usize, Vec<(usize, usize, f64)>> = HashMap::new();
                for &(_, _, eid) in &dual_edges {
                    let e = &poly_edges[eid];
                    let len = (mesh.verts[e.v] - mesh.verts[e.u]).len();
                    let dth = match (vert_th_r(e.u), vert_th_r(e.v)) {
                        (Some((tu, _, _)), Some((tv, _, _)))
                            if !is_apex_vert(e.u) && !is_apex_vert(e.v) =>
                        {
                            wrap_pi_uv(tv - tu).abs()
                        }
                        _ => 0.0,
                    };
                    let cost = len * (1.0 + 12.0 * dth) + 1e-9;
                    v_adj.entry(e.u).or_default().push((e.v, eid, cost));
                    v_adj.entry(e.v).or_default().push((e.u, eid, cost));
                }

                // Dijkstra from `v_apex` to nearest rim vertex along a straight generator spoke
                let mut dist_map: HashMap<usize, f64> = HashMap::new();
                let mut prev_map: HashMap<usize, (usize, usize)> = HashMap::new();
                let mut heap: std::collections::BinaryHeap<(std::cmp::Reverse<u64>, usize)> =
                    std::collections::BinaryHeap::new();
                dist_map.insert(v_apex, 0.0);
                heap.push((std::cmp::Reverse(0u64), v_apex));
                let mut hit_rim: Option<usize> = None;

                while let Some((std::cmp::Reverse(d_bits), cur_v)) = heap.pop() {
                    let d_cur = f64::from_bits(d_bits);
                    if d_cur > dist_map.get(&cur_v).copied().unwrap_or(f64::INFINITY) + 1e-15 {
                        continue;
                    }
                    if cur_v != v_apex && rim_verts.contains_key(&cur_v) {
                        hit_rim = Some(cur_v);
                        break;
                    }
                    if let Some(nbs) = v_adj.get(&cur_v) {
                        for &(nxt_v, eid, w) in nbs {
                            let nd = d_cur + w;
                            if nd + 1e-15 < dist_map.get(&nxt_v).copied().unwrap_or(f64::INFINITY) {
                                dist_map.insert(nxt_v, nd);
                                prev_map.insert(nxt_v, (cur_v, eid));
                                heap.push((std::cmp::Reverse(nd.to_bits()), nxt_v));
                            }
                        }
                    }
                }

                if let Some(mut cur_v) = hit_rim {
                    let mut cut_eids: HashMap<usize, bool> = HashMap::new();
                    while cur_v != v_apex {
                        let Some(&(pv, eid)) = prev_map.get(&cur_v) else {
                            cut_eids.clear();
                            break;
                        };
                        cut_eids.insert(eid, true);
                        cur_v = pv;
                    }
                    if !cut_eids.is_empty() {
                        let mut cone_adj: Vec<Vec<usize>> = vec![Vec::new(); p_polys.len()];
                        for &(a, b, eid) in &dual_edges {
                            if !cut_eids.contains_key(&eid) {
                                cone_adj[a].push(b);
                                cone_adj[b].push(a);
                            }
                        }
                        let mut visited = vec![false; p_polys.len()];
                        let mut unwrapped_th = vec![0.0_f64; p_polys.len()];
                        let mut q_bfs = VecDeque::new();
                        visited[0] = true;
                        unwrapped_th[0] = poly_th[0];
                        q_bfs.push_back(0usize);
                        let mut vis_cnt = 0usize;
                        let mut min_uth = f64::INFINITY;
                        let mut max_uth = f64::NEG_INFINITY;
                        while let Some(cur) = q_bfs.pop_front() {
                            vis_cnt += 1;
                            min_uth = min_uth.min(unwrapped_th[cur]);
                            max_uth = max_uth.max(unwrapped_th[cur]);
                            for &nb in &cone_adj[cur] {
                                if !visited[nb] {
                                    visited[nb] = true;
                                    unwrapped_th[nb] =
                                        unwrapped_th[cur] + wrap_pi_uv(poly_th[nb] - poly_th[cur]);
                                    q_bfs.push_back(nb);
                                }
                            }
                        }
                        let tau = std::f64::consts::TAU;
                        if vis_cnt == p_polys.len()
                            && (max_uth - min_uth) <= tau + 0.35
                            && (max_uth - min_uth) * sin_a <= tau * 0.94
                        {
                            let th_mid = 0.5 * (min_uth + max_uth);
                            let map_cone_vert = |li: usize, vi: usize, u_sign: f64| -> Option<Vec2> {
                                if is_apex_vert(vi) {
                                    return Some(Vec2::new(0.0, 0.0));
                                }
                                let (th_raw, _, _) = vert_th_r(vi)?;
                                let k_turn = ((unwrapped_th[li] - th_raw) / tau).round();
                                let th_cont = (th_raw + k_turn * tau) - th_mid;
                                if (th_cont * sin_a).abs() >= std::f64::consts::PI * 0.97 {
                                    return None;
                                }
                                let s = (mesh.verts[vi] - p_apex).len();
                                let phi = sin_a * th_cont;
                                Some(Vec2::new(s * phi.cos(), u_sign * s * phi.sin()))
                            };
                            let signed_area = |uv: &[Vec2; 3]| -> f64 {
                                0.5 * ((uv[1].x - uv[0].x) * (uv[2].y - uv[0].y)
                                    - (uv[1].y - uv[0].y) * (uv[2].x - uv[0].x))
                            };
                            type UnrolledCone = (Vec<usize>, Vec<[Vec2; 3]>, f64, f64);
                            let build_cone_sector = |u_sign: f64| -> Option<UnrolledCone> {
                                let mut t_out = Vec::with_capacity(p_polys.len() * 2);
                                let mut u_out = Vec::with_capacity(p_polys.len() * 2);
                                let mut sum_s = 0.0_f64;
                                let mut min_s = f64::INFINITY;
                                for (li, &pi) in p_polys.iter().enumerate() {
                                    match polys[pi] {
                                        PolyKind::Quad(qi) => {
                                            let q = &quads[qi];
                                            let q_uv = [
                                                map_cone_vert(li, q.verts[0], u_sign)?,
                                                map_cone_vert(li, q.verts[1], u_sign)?,
                                                map_cone_vert(li, q.verts[2], u_sign)?,
                                                map_cone_vert(li, q.verts[3], u_sign)?,
                                            ];
                                            let (u0, u1) = quad_corner_uvs_to_tris(mesh, q, q_uv);
                                            let a0 = signed_area(&u0);
                                            let a1 = signed_area(&u1);
                                            sum_s += a0 + a1;
                                            min_s = min_s.min(a0.min(a1));
                                            t_out.push(q.src_tris[0]);
                                            t_out.push(q.src_tris[1]);
                                            u_out.push(u0);
                                            u_out.push(u1);
                                        }
                                        PolyKind::Tri(ti) => {
                                            let t = mesh.tris[ti];
                                            let tu = [
                                                map_cone_vert(li, t[0], u_sign)?,
                                                map_cone_vert(li, t[1], u_sign)?,
                                                map_cone_vert(li, t[2], u_sign)?,
                                            ];
                                            let a0 = signed_area(&tu);
                                            sum_s += a0;
                                            min_s = min_s.min(a0);
                                            t_out.push(ti);
                                            u_out.push(tu);
                                        }
                                    }
                                }
                                Some((t_out, u_out, sum_s, min_s))
                            };

                            if let Some((mut ct, mut cu, ss, mut ms)) = build_cone_sector(1.0) {
                                let mut ok = true;
                                if ss < 0.0 {
                                    if let Some((tn, un, _, mn)) = build_cone_sector(-1.0) {
                                        ct = tn;
                                        cu = un;
                                        ms = mn;
                                    } else {
                                        ok = false;
                                    }
                                }
                                if ok && ms > 1e-13 * diag * diag {
                                    out_charts.push(build_obb_chart(ct, cu));
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Pick opposite cut meridians `th_cut` and `th_cut + pi` maximizing clearance from cross-bore holes
    // and minimizing non-ruling cut edges!
    let mut best_th_cut = 0.0_f64;
    let mut best_score = f64::NEG_INFINITY;
    let pi_c = std::f64::consts::PI;
    let half_pi = std::f64::consts::FRAC_PI_2;

    for k in 0..36usize {
        let cand = pi_c * (k as f64) / 36.0;
        let mid0 = cand + half_pi;
        let mut min_hole_clr = half_pi;
        for &hth in &hole_edge_ths {
            let d0 = wrap_pi_uv(hth - cand).abs();
            let d1 = wrap_pi_uv(hth - (cand + pi_c)).abs();
            min_hole_clr = min_hole_clr.min(d0.min(d1));
        }
        let mut non_ruling_penalty = 0.0_f64;
        let mut cut_len = 0.0_f64;
        for &(a, b, eid) in &dual_edges {
            let ha = wrap_pi_uv(poly_th[a] - mid0).abs() <= half_pi;
            let hb = wrap_pi_uv(poly_th[b] - mid0).abs() <= half_pi;
            if ha != hb {
                let e = &poly_edges[eid];
                let seg = mesh.verts[e.v] - mesh.verts[e.u];
                let len = seg.len();
                cut_len += len;
                if !is_cone && len > 1e-9 {
                    let axial_align = (seg / len).dot(axis).abs();
                    non_ruling_penalty += (1.0 - axial_align) * len * 12.0;
                }
            }
        }
        let score = min_hole_clr * 4.0 * z_span - non_ruling_penalty - 0.15 * cut_len;
        if score > best_score {
            best_score = score;
            best_th_cut = cand;
        }
    }

    let mid0 = best_th_cut + half_pi;
    let half_of: Vec<u8> = poly_th
        .iter()
        .map(|&th| u8::from(wrap_pi_uv(th - mid0).abs() > half_pi))
        .collect();

    // Extract connected components of `p_polys` within each half-shell (`half_of[a] == half_of[b]`)
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); p_polys.len()];
    for &(a, b, _) in &dual_edges {
        if half_of[a] == half_of[b] {
            adj[a].push(b);
            adj[b].push(a);
        }
    }

    let mut comp_seen = vec![false; p_polys.len()];
    let mut candidate_charts: Vec<Chart> = Vec::new();
    let mut bfs = VecDeque::new();

    for seed in 0..p_polys.len() {
        if comp_seen[seed] {
            continue;
        }
        comp_seen[seed] = true;
        bfs.push_back(seed);
        let mut comp_lis = Vec::new();
        let mut cs = 0.0_f64;
        let mut sn = 0.0_f64;
        while let Some(cur) = bfs.pop_front() {
            comp_lis.push(cur);
            cs += poly_th[cur].cos();
            sn += poly_th[cur].sin();
            for &nb in &adj[cur] {
                if !comp_seen[nb] {
                    comp_seen[nb] = true;
                    bfs.push_back(nb);
                }
            }
        }
        let th_center = sn.atan2(cs);

        // Project every vertex in this half-shell component via single-valued isometric development
        let map_vert = |vi: usize, u_sign: f64| -> Option<Vec2> {
            if is_cone && is_apex_vert(vi) {
                return Some(Vec2::new(0.0, 0.0));
            }
            let (th, z, _) = vert_th_r(vi)?;
            let dth = wrap_pi_uv(th - th_center);
            if dth.abs() > 0.90 * pi_c {
                return None; // Exceeds single-valued branch cut safety sector
            }
            match surf {
                AnalyticSurface::Cylinder { radius, .. } => {
                    Some(Vec2::new(u_sign * radius * dth, z))
                }
                AnalyticSurface::Cone {
                    base_radius,
                    semi_angle,
                    ..
                } => {
                    let z_apex = -base_radius / semi_angle.tan();
                    let p_apex = origin + axis * z_apex;
                    let s = (mesh.verts[vi] - p_apex).len();
                    let phi = semi_angle.sin() * dth;
                    Some(Vec2::new(s * phi.cos(), u_sign * s * phi.sin()))
                }
                _ => None,
            }
        };

        let signed_tri_uv_area = |uv: &[Vec2; 3]| -> f64 {
            0.5 * ((uv[1].x - uv[0].x) * (uv[2].y - uv[0].y)
                - (uv[1].y - uv[0].y) * (uv[2].x - uv[0].x))
        };

        type UnrolledHalfShell = (Vec<usize>, Vec<[Vec2; 3]>, f64, f64);
        let build_with_sign = |u_sign: f64| -> Option<UnrolledHalfShell> {
            let mut tris_out = Vec::with_capacity(comp_lis.len() * 2);
            let mut uvs_out = Vec::with_capacity(comp_lis.len() * 2);
            let mut sum_signed = 0.0_f64;
            let mut min_signed = f64::INFINITY;

            for &li in &comp_lis {
                let pi = p_polys[li];
                match polys[pi] {
                    PolyKind::Quad(qi) => {
                        let q = &quads[qi];
                        let q_uv = [
                            map_vert(q.verts[0], u_sign)?,
                            map_vert(q.verts[1], u_sign)?,
                            map_vert(q.verts[2], u_sign)?,
                            map_vert(q.verts[3], u_sign)?,
                        ];
                        let (u0, u1) = quad_corner_uvs_to_tris(mesh, q, q_uv);
                        let a0 = signed_tri_uv_area(&u0);
                        let a1 = signed_tri_uv_area(&u1);
                        sum_signed += a0 + a1;
                        min_signed = min_signed.min(a0.min(a1));
                        tris_out.push(q.src_tris[0]);
                        tris_out.push(q.src_tris[1]);
                        uvs_out.push(u0);
                        uvs_out.push(u1);
                    }
                    PolyKind::Tri(ti) => {
                        let t = mesh.tris[ti];
                        let tu = [
                            map_vert(t[0], u_sign)?,
                            map_vert(t[1], u_sign)?,
                            map_vert(t[2], u_sign)?,
                        ];
                        let a0 = signed_tri_uv_area(&tu);
                        sum_signed += a0;
                        min_signed = min_signed.min(a0);
                        tris_out.push(ti);
                        uvs_out.push(tu);
                    }
                }
            }
            Some((tris_out, uvs_out, sum_signed, min_signed))
        };

        let Some((mut c_tris, mut c_uvs, sum_s, mut min_s)) = build_with_sign(1.0) else {
            return false;
        };
        if sum_s < 0.0 {
            let Some((t_neg, u_neg, _, min_neg)) = build_with_sign(-1.0) else {
                return false;
            };
            c_tris = t_neg;
            c_uvs = u_neg;
            min_s = min_neg;
        }
        if min_s <= 1e-13 * diag * diag {
            return false; // Reject if any triangle is folded or degenerate in UV space
        }
        candidate_charts.push(build_obb_chart(c_tris, c_uvs));
    }

    if candidate_charts.is_empty() {
        return false;
    }
    out_charts.extend(candidate_charts);
    true
}

/// Weld punctured `AnalyticSurface::Sphere` patches (such as `sphere_nozzle`) across non-crease
/// interior O-grid separatrices into `<= 6` Cube-Sphere face UV charts, eliminating the `33+`
/// base-complex fragment explosion caused by valence-3 cube corners crossing valence-5 hole collars.
#[expect(
    clippy::too_many_arguments,
    reason = "internal Cube-Sphere UV chart welder passes precomputed patch polygon tables"
)]
fn try_build_punctured_sphere_charts(
    mesh: &Mesh,
    surfs: &[AnalyticSurface],
    poly_surf: &[Option<SurfaceRef>],
    quads: &[QuadFace],
    polys: &[PolyKind],
    poly_area: &[f64],
    poly_edges: &[PolyEdge],
    poly_inc_edges: &[Vec<usize>],
    p_polys: &[usize],
    pid: usize,
    poly_patch: &[usize],
    target_strip_len: f64,
    diag: f64,
    out_charts: &mut Vec<Chart>,
) -> bool {
    if p_polys.len() < 6 {
        return false;
    }
    let Some(sr0) = poly_surf[p_polys[0]] else {
        return false;
    };
    let Some(&AnalyticSurface::Sphere {
        center,
        axis,
        ref_dir,
        radius,
    }) = surfs.get(sr0.id as usize)
    else {
        return false;
    };
    if radius <= 1e-6 * diag
        || !p_polys
            .iter()
            .all(|&pi| uv_surfaces_compatible(surfs, Some(sr0), poly_surf[pi], diag))
    {
        return false;
    }

    let mut local_idx: HashMap<usize, usize> = HashMap::with_capacity(p_polys.len() * 2);
    let mut w_poly: Vec<Vec3> = Vec::with_capacity(p_polys.len());
    let mut expected_tris = 0usize;
    for (li, &pi) in p_polys.iter().enumerate() {
        local_idx.insert(pi, li);
        let c = match polys[pi] {
            PolyKind::Quad(qi) => {
                expected_tris += 2;
                let qv = quads[qi].verts;
                (mesh.verts[qv[0]] + mesh.verts[qv[1]] + mesh.verts[qv[2]] + mesh.verts[qv[3]])
                    * 0.25
            }
            PolyKind::Tri(ti) => {
                expected_tris += 1;
                let tv = mesh.tris[ti];
                (mesh.verts[tv[0]] + mesh.verts[tv[1]] + mesh.verts[tv[2]]) * (1.0 / 3.0)
            }
        };
        let d = c - center;
        if d.len_sq() <= 1e-18 {
            return false;
        }
        w_poly.push(d.norm());
    }

    // Collect interior dual edges and connected boundary vertex components (nozzle hole loops)
    let mut dual_edges: Vec<(usize, usize, f64)> = Vec::new();
    let mut bdy_adj: HashMap<usize, Vec<usize>> = HashMap::new();
    for (li, &pi) in p_polys.iter().enumerate() {
        for &eid in &poly_inc_edges[pi] {
            let e = &poly_edges[eid];
            let is_bdy = e.is_hard_seam || e.p1 == NONE || poly_patch[e.p1] != pid;
            if is_bdy {
                bdy_adj.entry(e.u).or_default().push(e.v);
                bdy_adj.entry(e.v).or_default().push(e.u);
            } else if e.p0 == pi {
                if let Some(&li1) = local_idx.get(&e.p1) {
                    let len = (mesh.verts[e.v] - mesh.verts[e.u]).len();
                    dual_edges.push((li, li1, len));
                }
            }
        }
    }

    let mut hole_dirs: Vec<Vec3> = Vec::new();
    let mut bdy_seen: HashMap<usize, bool> = HashMap::with_capacity(bdy_adj.len() * 2);
    let mut bdy_keys: Vec<usize> = bdy_adj.keys().copied().collect();
    bdy_keys.sort_unstable();
    let mut bq = VecDeque::new();
    for start_v in bdy_keys {
        if bdy_seen.contains_key(&start_v) {
            continue;
        }
        bdy_seen.insert(start_v, true);
        bq.push_back(start_v);
        let mut w_acc = Vec3::ZERO;
        while let Some(cv) = bq.pop_front() {
            let dv = mesh.verts[cv] - center;
            if dv.len_sq() > 1e-18 {
                w_acc = w_acc + dv.norm();
            }
            if let Some(nbs) = bdy_adj.get(&cv) {
                for &nv in nbs {
                    if let std::collections::hash_map::Entry::Vacant(e) = bdy_seen.entry(nv) {
                        e.insert(true);
                        bq.push_back(nv);
                    }
                }
            }
        }
        if w_acc.len_sq() > 1e-16 {
            hole_dirs.push(w_acc.norm());
        }
    }

    // Build candidate Cube-Sphere orthonormal `(ex, ey, ez)` frames (matching `pave_punctured_cube_sphere`)
    let mut cand_frames: Vec<[Vec3; 6]> = Vec::new();
    let push_frame = |ez: Vec3, ex: Vec3, out: &mut Vec<[Vec3; 6]>| {
        let ey = ez.cross(ex).norm();
        out.push([ex, -ex, ey, -ey, ez, -ez]);
    };
    let ax_n = if axis.len_sq() > 1e-16 {
        axis.norm()
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    };
    push_frame(ax_n, ortho_ref_dir(ax_n, Some(ref_dir)), &mut cand_frames);
    for (i, &ez) in hole_dirs.iter().take(6).enumerate() {
        push_frame(ez, ortho_ref_dir(ez, Some(ref_dir)), &mut cand_frames);
        for (j, &other) in hole_dirs.iter().enumerate().take(6) {
            if i != j && other.dot(ez).abs() < 0.90 {
                let ex = (other - ez * other.dot(ez)).norm();
                push_frame(ez, ex, &mut cand_frames);
            }
        }
    }

    // Select the Cube-Sphere frame minimizing inter-face seam cut length across `dual_edges`
    let mut best_face_of: Vec<u8> = Vec::new();
    let mut best_faces: [Vec3; 6] = [Vec3::ZERO; 6];
    let mut best_cut_len = f64::INFINITY;
    for faces in &cand_frames {
        let face_of: Vec<u8> = w_poly
            .iter()
            .map(|&w| {
                let mut best_f = 0u8;
                let mut best_d = f64::NEG_INFINITY;
                for (fi, &nf) in faces.iter().enumerate() {
                    let d = w.dot(nf);
                    if d > best_d {
                        best_d = d;
                        best_f = fi as u8;
                    }
                }
                best_f
            })
            .collect();
        let mut cut_len = 0.0_f64;
        for &(a, b, len) in &dual_edges {
            if face_of[a] != face_of[b] {
                cut_len += len;
            }
        }
        if cut_len + 1e-9 < best_cut_len {
            best_cut_len = cut_len;
            best_face_of = face_of;
            best_faces = *faces;
        }
    }
    if best_face_of.is_empty() {
        return false;
    }

    // Extract connected polygon components within each of the 6 Cube-Sphere faces
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); p_polys.len()];
    for &(a, b, _) in &dual_edges {
        if best_face_of[a] == best_face_of[b] {
            adj[a].push(b);
            adj[b].push(a);
        }
    }

    let mut comp_seen = vec![false; p_polys.len()];
    let mut cand_charts: Vec<Chart> = Vec::new();
    let mut bfs = VecDeque::new();
    for seed in 0..p_polys.len() {
        if comp_seen[seed] {
            continue;
        }
        comp_seen[seed] = true;
        bfs.push_back(seed);
        let face_nf = best_faces[best_face_of[seed] as usize];
        let mut comp_polys = Vec::new();
        while let Some(cur) = bfs.pop_front() {
            comp_polys.push(p_polys[cur]);
            for &nb in &adj[cur] {
                if !comp_seen[nb] {
                    comp_seen[nb] = true;
                    bfs.push_back(nb);
                }
            }
        }
        // Try structured `n x n` open Cube-Sphere grid first; for punctured Cube-Sphere faces,
        // project directly along the Cube-Sphere face center normal `face_nf` (never corner `seed_n`,
        // which would split opposite `±45°` corners of the same face!) and run seam-aware CG-ARAP.
        let before = cand_charts.len();
        let all_quads = comp_polys
            .iter()
            .all(|&pi| matches!(polys[pi], PolyKind::Quad(_)));
        if all_quads {
            let chart_quads: Vec<usize> = comp_polys
                .iter()
                .filter_map(|&pi| match polys[pi] {
                    PolyKind::Quad(qi) => Some(qi),
                    PolyKind::Tri(_) => None,
                })
                .collect();
            if let Some(grid) = extract_structured_quad_grid(
                mesh,
                quads,
                &comp_polys,
                &chart_quads,
                poly_edges,
                poly_inc_edges,
            ) {
                unwrap_structured_quad_grid(
                    mesh,
                    quads,
                    &chart_quads,
                    grid,
                    target_strip_len,
                    &mut cand_charts,
                );
            }
        }
        if cand_charts.len() == before {
            let up = if face_nf.z.abs() < 0.9 {
                Vec3::new(0.0, 0.0, 1.0)
            } else {
                Vec3::new(1.0, 0.0, 0.0)
            };
            let t_ax = up.cross(face_nf).norm();
            let b_ax = face_nf.cross(t_ax).norm();
            let proj = |vi: usize| -> Vec2 {
                let p = mesh.verts[vi];
                Vec2::new(p.dot(t_ax), p.dot(b_ax))
            };
            let mut c_tris = Vec::with_capacity(comp_polys.len() * 2);
            let mut raw_uvs = Vec::with_capacity(comp_polys.len() * 2);
            let mut comp_area = 0.0_f64;
            for &pi in &comp_polys {
                comp_area += poly_area[pi];
                match polys[pi] {
                    PolyKind::Quad(qi) => {
                        let q = &quads[qi];
                        let q_uv = [
                            proj(q.verts[0]),
                            proj(q.verts[1]),
                            proj(q.verts[2]),
                            proj(q.verts[3]),
                        ];
                        let (u0, u1) = quad_corner_uvs_to_tris(mesh, q, q_uv);
                        c_tris.push(q.src_tris[0]);
                        raw_uvs.push(u0);
                        c_tris.push(q.src_tris[1]);
                        raw_uvs.push(u1);
                    }
                    PolyKind::Tri(ti) => {
                        let t = mesh.tris[ti];
                        c_tris.push(ti);
                        raw_uvs.push([proj(t[0]), proj(t[1]), proj(t[2])]);
                    }
                }
            }
            if c_tris.len() >= 2 && c_tris.len() <= 8000 {
                relax_chart_arap_seam_aware(mesh, &c_tris, &mut raw_uvs, 20);
            }
            normalize_raw_uv_area(&mut raw_uvs, comp_area);
            cand_charts.push(build_obb_chart(c_tris, raw_uvs));
        }
    }

    let emitted_tris: usize = cand_charts.iter().map(|c| c.tris.len()).sum();
    if cand_charts.is_empty() || cand_charts.len() > 6 || emitted_tris != expected_tris {
        return false;
    }
    out_charts.extend(cand_charts);
    true
}

/// Convert atomic polygon UV groups into an OBB-aligned `Chart`, recursively splitting hollow/L-shaped
/// charts along OBB axes ONLY between whole polygons (never splitting a quad's 2 triangles!).
fn split_low_fill_poly_groups(
    groups: Vec<PolyUvGroup>,
    fill_thresh: f64,
    depth: usize,
    out_charts: &mut Vec<Chart>,
) {
    if groups.is_empty() {
        return;
    }
    let mut flat_tris = Vec::with_capacity(groups.len() * 2);
    let mut flat_uvs = Vec::with_capacity(groups.len() * 2);
    let mut group_ranges: Vec<(usize, usize)> = Vec::with_capacity(groups.len());
    for g in &groups {
        let start = flat_tris.len();
        flat_tris.extend_from_slice(&g.tris);
        flat_uvs.extend_from_slice(&g.uvs);
        group_ranges.push((start, flat_tris.len()));
    }

    let ch = build_obb_chart(flat_tris, flat_uvs);
    let obb_area = (ch.w * ch.h).max(1e-12);
    let fill = ch.uv_area / obb_area;
    if depth == 0 || groups.len() < 4 || fill >= fill_thresh {
        out_charts.push(ch);
        return;
    }

    // Reconstruct OBB-rotated `PolyUvGroup`s so split thresholds operate in OBB coordinates
    let obb_groups: Vec<PolyUvGroup> = group_ranges
        .iter()
        .map(|&(s, e)| PolyUvGroup {
            tris: ch.tris[s..e].to_vec(),
            uvs: ch.local_uvs[s..e].to_vec(),
        })
        .collect();

    let group_centroid = |g: &PolyUvGroup, axis_v: bool| -> f64 {
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        for tri_uv in &g.uvs {
            for uv in tri_uv {
                sum += if axis_v { uv.y } else { uv.x };
                cnt += 1;
            }
        }
        sum / (cnt.max(1) as f64)
    };

    let build_from_subset = |sub: &[PolyUvGroup]| -> Chart {
        let mut t = Vec::with_capacity(sub.len() * 2);
        let mut u = Vec::with_capacity(sub.len() * 2);
        for g in sub {
            t.extend_from_slice(&g.tris);
            u.extend_from_slice(&g.uvs);
        }
        build_obb_chart(t, u)
    };

    let mut best_area = obb_area * 0.86;
    let mut best_split: Option<(Vec<PolyUvGroup>, Vec<PolyUvGroup>)> = None;

    for &(axis_v, frac) in &[(false, 0.35), (false, 0.50), (false, 0.65), (true, 0.50)] {
        let cut = if axis_v { ch.h * frac } else { ch.w * frac };
        let mut lg = Vec::new();
        let mut rg = Vec::new();
        for g in &obb_groups {
            if group_centroid(g, axis_v) <= cut {
                lg.push(g.clone());
            } else {
                rg.push(g.clone());
            }
        }
        if lg.len() < 2 || rg.len() < 2 {
            continue;
        }
        let lc = build_from_subset(&lg);
        let rc = build_from_subset(&rg);
        let comb = lc.w * lc.h + rc.w * rc.h;
        if comb < best_area {
            best_area = comb;
            best_split = Some((lg, rg));
        }
    }

    if let Some((lg, rg)) = best_split {
        split_low_fill_poly_groups(lg, fill_thresh, depth - 1, out_charts);
        split_low_fill_poly_groups(rg, fill_thresh, depth - 1, out_charts);
    } else {
        out_charts.push(ch);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal curved base-complex chart unwrapper passes precomputed polygon tables directly"
)]
fn build_curved_base_chart(
    mesh: &Mesh,
    quads: &[QuadFace],
    polys: &[PolyKind],
    poly_area: &[f64],
    poly_norm: &[Vec3],
    poly_edges: &[PolyEdge],
    poly_inc_edges: &[Vec<usize>],
    sc_polys: &[usize],
    target_strip_len: f64,
    out_charts: &mut Vec<Chart>,
) {
    build_curved_base_chart_with_fill(
        mesh,
        quads,
        polys,
        poly_area,
        poly_norm,
        poly_edges,
        poly_inc_edges,
        sc_polys,
        target_strip_len,
        0.50,
        out_charts,
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal curved base-complex chart unwrapper passes precomputed polygon tables and fill threshold"
)]
fn build_curved_base_chart_with_fill(
    mesh: &Mesh,
    quads: &[QuadFace],
    polys: &[PolyKind],
    poly_area: &[f64],
    poly_norm: &[Vec3],
    poly_edges: &[PolyEdge],
    poly_inc_edges: &[Vec<usize>],
    sc_polys: &[usize],
    target_strip_len: f64,
    fill_thresh: f64,
    out_charts: &mut Vec<Chart>,
) {
    if sc_polys.is_empty() {
        return;
    }

    let all_quads = sc_polys.iter().all(|&pi| matches!(polys[pi], PolyKind::Quad(_)));
    if all_quads {
        let chart_quads: Vec<usize> = sc_polys
            .iter()
            .filter_map(|&pi| match polys[pi] {
                PolyKind::Quad(qi) => Some(qi),
                PolyKind::Tri(_) => None,
            })
            .collect();
        if let Some(grid) = extract_structured_quad_grid(
            mesh,
            quads,
            sc_polys,
            &chart_quads,
            poly_edges,
            poly_inc_edges,
        ) {
            unwrap_structured_quad_grid(
                mesh,
                quads,
                &chart_quads,
                grid,
                target_strip_len,
                out_charts,
            );
            return;
        }
    }

    // Fallback for unstructured curved charts (or charts containing residual triangles):
    // split along polygon edges if normal spread wraps > 105° so initial planar projection never folds,
    // then run seam-aware quad-continuous CG-ARAP + area normalization + OBB!
    unwrap_general_curved_polys(
        mesh,
        quads,
        polys,
        poly_area,
        poly_norm,
        poly_edges,
        poly_inc_edges,
        sc_polys,
        fill_thresh,
        out_charts,
    );
}

/// Extract an open `M x N` quad grid from `chart_quads`, automatically making 1 deterministic
/// meridian cut on periodic `360°` cylinders/cones/annuli or 2 orthogonal loop cuts on tori.
fn extract_structured_quad_grid(
    mesh: &Mesh,
    quads: &[QuadFace],
    sc_polys: &[usize],
    chart_quads: &[usize],
    poly_edges: &[PolyEdge],
    poly_inc_edges: &[Vec<usize>],
) -> Option<QuadGrid> {
    let q_cnt = chart_quads.len();
    if q_cnt == 0 {
        return None;
    }
    let mut poly_to_local: HashMap<usize, usize> = HashMap::with_capacity(q_cnt * 2);
    for (li, &pi) in sc_polys.iter().enumerate() {
        poly_to_local.insert(pi, li);
    }

    let mut adj: Vec<QuadDualAdj> = vec![[None; 4]; q_cnt];
    for (li, &pi) in sc_polys.iter().enumerate() {
        for &eid in &poly_inc_edges[pi] {
            let e = &poly_edges[eid];
            if e.is_hard_seam || e.p1 == NONE {
                continue;
            }
            if e.p0 == pi {
                if let Some(&nb_l) = poly_to_local.get(&e.p1) {
                    adj[li][e.s0 as usize] = Some((nb_l, e.s1));
                    adj[nb_l][e.s1 as usize] = Some((li, e.s0));
                }
            }
        }
    }

    // Fast path 1: Already an open `M x N` topological rectangle!
    if let Some(g) = try_layout_open_grid(&adj, q_cnt) {
        return Some(g);
    }

    // Chart centroid for deterministic `-X` back-meridian seam placement
    let mut center = Vec3::ZERO;
    for &qi in chart_quads {
        for &vi in &quads[qi].verts {
            center = center + mesh.verts[vi] * 0.25;
        }
    }
    center = center / (q_cnt as f64);

    let strip0 = trace_face_strip(&adj, 0, 0);
    let strip1 = trace_face_strip(&adj, 0, 1);

    match (strip0, strip1) {
        // Periodic cylinder / cone / annulus (`M x N` with 1 closed direction and 1 open direction)
        (StripTrace::Closed(ring), StripTrace::Open(open_s))
        | (StripTrace::Open(open_s), StripTrace::Closed(ring)) => {
            let m = ring.len();
            let n = open_s.len();
            if m < 2 || m.checked_mul(n) != Some(q_cnt) {
                return None;
            }
            cut_periodic_band_and_layout(mesh, quads, chart_quads, &adj, &ring, n, center)
        }
        // Doubly-periodic torus (`M x N` with both directions closed)
        (StripTrace::Closed(loop_a), StripTrace::Closed(loop_b)) => {
            let la = loop_a.len();
            let lb = loop_b.len();
            if la < 2 || lb < 2 || la.checked_mul(lb) != Some(q_cnt) {
                return None;
            }
            // Measure 3D loop lengths so we cut the shorter minor-tube circle first
            let loop_len_3d = |lp: &[(usize, u8)]| -> f64 {
                let mut sum = 0.0_f64;
                for &(lq, s) in lp {
                    let qv = quads[chart_quads[lq]].verts;
                    let a = mesh.verts[qv[s as usize]];
                    let b = mesh.verts[qv[((s + 1) & 3) as usize]];
                    let c = mesh.verts[qv[((s + 2) & 3) as usize]];
                    let d = mesh.verts[qv[((s + 3) & 3) as usize]];
                    sum += 0.5 * ((b - a).len() + (c - d).len());
                }
                sum
            };
            let (ring_major, minor_n) = if loop_len_3d(&loop_a) >= loop_len_3d(&loop_b) {
                (loop_a, lb)
            } else {
                (loop_b, la)
            };

            // Step 1: Cut 1 minor-circle seam at the `-X` back meridian, opening torus -> periodic cylinder
            let adj_cyl = cut_best_meridian_on_ring(
                mesh,
                quads,
                chart_quads,
                &adj,
                &ring_major,
                minor_n,
                center,
            )?;

            // Step 2: Now trace the remaining closed major-circle ring from `0` and cut 1 major-circle
            // seam along the inner equator (`z ~ center.z`, smallest major radius, where `dr/dphi = 0`
            // so boundary-row trapezoid shear vanishes and the seam is tucked inside the torus hole!).
            let s0 = trace_face_strip(&adj_cyl, 0, 0);
            let s1 = trace_face_strip(&adj_cyl, 0, 1);
            match (s0, s1) {
                (StripTrace::Open(rem_ring_open), StripTrace::Closed(rem_closed))
                | (StripTrace::Closed(rem_closed), StripTrace::Open(rem_ring_open)) => {
                    let adj_open = cut_best_torus_equator_on_ring(
                        mesh,
                        quads,
                        chart_quads,
                        &adj_cyl,
                        &rem_closed,
                        rem_ring_open.len(),
                        center,
                    )?;
                    try_layout_open_grid(&adj_open, q_cnt)
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn step_dual(adj: &[QuadDualAdj], cq: usize, exit_s: u8) -> Option<(usize, u8)> {
    let (nq, entry_s) = adj[cq][exit_s as usize]?;
    Some((nq, (entry_s + 2) & 3))
}

fn trace_face_strip(adj: &[QuadDualAdj], seed_q: usize, dir_s: u8) -> StripTrace {
    let q_cnt = adj.len();
    let mut visited = vec![false; q_cnt * 4];
    let mut fwd: Vec<(usize, u8)> = Vec::new();
    let mut cq = seed_q;
    let mut cs = dir_s;

    loop {
        let st = cq * 4 + cs as usize;
        if visited[st] {
            if cq == seed_q && cs == dir_s {
                return StripTrace::Closed(fwd);
            }
            break;
        }
        visited[st] = true;
        fwd.push((cq, cs));
        match step_dual(adj, cq, cs) {
            Some((nq, ns)) => {
                cq = nq;
                cs = ns;
            }
            None => break,
        }
    }

    // Walk backward from `(seed_q, (dir_s + 2) & 3)` to reach the opposite boundary
    let mut back: Vec<(usize, u8)> = Vec::new();
    let opp0 = (dir_s + 2) & 3;
    if let Some((mut bq, mut bs)) = step_dual(adj, seed_q, opp0) {
        loop {
            let fwd_dir_on_bq = (bs + 2) & 3;
            let st = bq * 4 + fwd_dir_on_bq as usize;
            if visited[st] {
                break;
            }
            visited[st] = true;
            back.push((bq, fwd_dir_on_bq));
            match step_dual(adj, bq, bs) {
                Some((nq, ns)) => {
                    bq = nq;
                    bs = ns;
                }
                None => break,
            }
        }
    }
    back.reverse();
    back.extend(fwd);
    StripTrace::Open(back)
}

fn cut_best_meridian_on_ring(
    mesh: &Mesh,
    quads: &[QuadFace],
    chart_quads: &[usize],
    adj: &[QuadDualAdj],
    ring: &[(usize, u8)],
    expected_n: usize,
    center: Vec3,
) -> Option<Vec<QuadDualAdj>> {
    let mut best_score = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut best_cuts: Option<Vec<(usize, u8)>> = None;

    for &(rq, r_dir) in ring {
        let ortho_dir = (r_dir + 1) & 3;
        let cand = match trace_face_strip(adj, rq, ortho_dir) {
            StripTrace::Open(v) if v.len() == expected_n => v,
            StripTrace::Closed(v) if v.len() == expected_n => v,
            _ => continue,
        };

        // Cut the right-hand side `(exit_s + 3) & 3` along `cand` (pointing along `r_dir`)
        let mut cuts: Vec<(usize, u8)> = Vec::with_capacity(expected_n);
        let mut seam_pts: Vec<Vec3> = Vec::with_capacity(expected_n + 1);
        let mut valid = true;
        for (idx, &(lq, exit_s)) in cand.iter().enumerate() {
            let cut_s = (exit_s + 3) & 3;
            if adj[lq][cut_s as usize].is_none() {
                valid = false;
                break;
            }
            cuts.push((lq, cut_s));
            let qv = quads[chart_quads[lq]].verts;
            let p_a = mesh.verts[qv[cut_s as usize]];
            let p_b = mesh.verts[qv[((cut_s + 1) & 3) as usize]];
            if idx == 0 {
                seam_pts.push(p_a);
            }
            seam_pts.push(p_b);
        }
        if !valid || seam_pts.len() < 2 {
            continue;
        }

        // 1) Ruling straightness deviation (`0.0` on exact cylinder/cone generators)
        let p_first = seam_pts[0];
        let p_last = *seam_pts.last().unwrap_or(&p_first);
        let chord = p_last - p_first;
        let chord_len = chord.len();
        let straight_err = if chord_len > 1e-9 {
            let dir = chord / chord_len;
            seam_pts
                .iter()
                .map(|&p| (p - p_first).cross(dir).len())
                .fold(0.0_f64, f64::max)
                / chord_len
        } else {
            0.0
        };

        // 2) Deterministic back-meridian preference (`-X` relative to `center`)
        let mut mid = Vec3::ZERO;
        for &p in &seam_pts {
            mid = mid + p;
        }
        mid = mid / (seam_pts.len() as f64);
        let rel = mid - center;
        let r_xy = rel.x.hypot(rel.y);
        let back_pref = if r_xy > 1e-6 {
            // `rel.x / r_xy` is `-1.0` at `-X` (`theta = +-pi`), `+1.0` at `+X`
            (rel.x / r_xy) + 0.05 * (rel.y.abs() / r_xy)
        } else {
            rel.z
        };
        let tie = mid.x * 1e-3 + mid.y * 1e-4 + mid.z * 1e-5;
        let score = ((straight_err * 1e3).round() * 1e-3, back_pref, tie);
        if score < best_score {
            best_score = score;
            best_cuts = Some(cuts);
        }
    }

    let cuts = best_cuts?;
    let mut adj_cut = adj.to_vec();
    for (lq, cut_s) in cuts {
        if let Some((nb, nb_s)) = adj_cut[lq][cut_s as usize].take() {
            adj_cut[nb][nb_s as usize] = None;
        }
    }
    Some(adj_cut)
}

/// Select the major-circle seam on a torus closest to the inner equator (`dr/dphi = 0`),
/// minimizing one-sided boundary-fan shear while hiding the UV seam inside the torus hole.
fn cut_best_torus_equator_on_ring(
    mesh: &Mesh,
    quads: &[QuadFace],
    chart_quads: &[usize],
    adj: &[QuadDualAdj],
    ring: &[(usize, u8)],
    expected_n: usize,
    center: Vec3,
) -> Option<Vec<QuadDualAdj>> {
    // Estimate torus axis from average normal of the plane spanned by the first major-circle candidate
    let mut best_score = (f64::INFINITY, f64::INFINITY);
    let mut best_cuts: Option<Vec<(usize, u8)>> = None;

    for &(rq, r_dir) in ring {
        let ortho_dir = (r_dir + 1) & 3;
        let cand = match trace_face_strip(adj, rq, ortho_dir) {
            StripTrace::Open(v) if v.len() == expected_n => v,
            StripTrace::Closed(v) if v.len() == expected_n => v,
            _ => continue,
        };

        let mut cuts: Vec<(usize, u8)> = Vec::with_capacity(expected_n);
        let mut seam_pts: Vec<Vec3> = Vec::with_capacity(expected_n);
        let mut valid = true;
        for &(lq, exit_s) in &cand {
            let cut_s = (exit_s + 3) & 3;
            if adj[lq][cut_s as usize].is_none() {
                valid = false;
                break;
            }
            cuts.push((lq, cut_s));
            let qv = quads[chart_quads[lq]].verts;
            seam_pts.push(mesh.verts[qv[cut_s as usize]]);
        }
        if !valid || seam_pts.len() < 3 {
            continue;
        }

        // Fit ring center & axis normal from 3 spread points around the major ring
        let p0 = seam_pts[0];
        let p1 = seam_pts[seam_pts.len() / 3];
        let p2 = seam_pts[(2 * seam_pts.len()) / 3];
        let n_ring = (p1 - p0).cross(p2 - p0);
        let axis = if n_ring.len_sq() > 1e-18 {
            n_ring.norm()
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
        let mut h_sum = 0.0_f64;
        let mut r_sum = 0.0_f64;
        for &p in &seam_pts {
            let d = p - center;
            let h = d.dot(axis);
            h_sum += h.abs();
            r_sum += (d - axis * h).len();
        }
        let n_inv = 1.0 / (seam_pts.len() as f64);
        let mean_abs_h = h_sum * n_inv;
        let mean_r = r_sum * n_inv;
        // Prefer `mean_abs_h ~ 0` (equator `dr/dphi = 0`) and smaller `mean_r` (inner hole equator)
        let score = ((mean_abs_h * 1e4).round() * 1e-4, mean_r);
        if score < best_score {
            best_score = score;
            best_cuts = Some(cuts);
        }
    }

    let cuts = best_cuts?;
    let mut adj_cut = adj.to_vec();
    for (lq, cut_s) in cuts {
        if let Some((nb, nb_s)) = adj_cut[lq][cut_s as usize].take() {
            adj_cut[nb][nb_s as usize] = None;
        }
    }
    Some(adj_cut)
}

fn cut_periodic_band_and_layout(
    mesh: &Mesh,
    quads: &[QuadFace],
    chart_quads: &[usize],
    adj: &[QuadDualAdj],
    ring: &[(usize, u8)],
    expected_n: usize,
    center: Vec3,
) -> Option<QuadGrid> {
    let adj_cut =
        cut_best_meridian_on_ring(mesh, quads, chart_quads, adj, ring, expected_n, center)?;
    try_layout_open_grid(&adj_cut, chart_quads.len())
}

fn try_layout_open_grid(adj: &[QuadDualAdj], q_cnt: usize) -> Option<QuadGrid> {
    if q_cnt == 0 {
        return None;
    }
    let mut visited = vec![false; q_cnt];
    let mut gx = vec![0i32; q_cnt];
    let mut gy = vec![0i32; q_cnt];
    let mut rot = vec![0u8; q_cnt];
    let mut queue = VecDeque::with_capacity(q_cnt);

    visited[0] = true;
    queue.push_back(0usize);
    let mut seen_cnt = 0usize;

    while let Some(a) = queue.pop_front() {
        seen_cnt += 1;
        for d in 0..4u8 {
            let phys_s = ((d + rot[a]) & 3) as usize;
            if let Some((b, sb)) = adj[a][phys_s] {
                let nx = gx[a] + DX[d as usize];
                let ny = gy[a] + DY[d as usize];
                let d_opp = (d + 2) & 3;
                let nrot = (sb + 4 - d_opp) & 3;
                if !visited[b] {
                    visited[b] = true;
                    gx[b] = nx;
                    gy[b] = ny;
                    rot[b] = nrot;
                    queue.push_back(b);
                } else if gx[b] != nx || gy[b] != ny || rot[b] != nrot {
                    return None;
                }
            }
        }
    }
    if seen_cnt != q_cnt {
        return None;
    }

    let min_x = *gx.iter().min()?;
    let max_x = *gx.iter().max()?;
    let min_y = *gy.iter().min()?;
    let max_y = *gy.iter().max()?;
    let m = usize::try_from(max_x - min_x + 1).ok()?;
    let n = usize::try_from(max_y - min_y + 1).ok()?;
    if m == 0 || n == 0 || m.checked_mul(n) != Some(q_cnt) {
        return None;
    }

    let mut cells = vec![NONE; q_cnt];
    for a in 0..q_cnt {
        let ix = usize::try_from(gx[a] - min_x).ok()?;
        let iy = usize::try_from(gy[a] - min_y).ok()?;
        let slot = iy * m + ix;
        if cells[slot] != NONE {
            return None;
        }
        cells[slot] = a;
    }

    // Verify 1-to-1 interior adjacency & clean outer border
    for iy in 0..n {
        for ix in 0..m {
            let a = cells[iy * m + ix];
            for d in 0..4u8 {
                let phys_s = ((d + rot[a]) & 3) as usize;
                let tx = ix as i32 + DX[d as usize];
                let ty = iy as i32 + DY[d as usize];
                if tx >= 0 && tx < m as i32 && ty >= 0 && ty < n as i32 {
                    let expected_b = cells[ty as usize * m + tx as usize];
                    if adj[a][phys_s].map(|(b, _)| b) != Some(expected_b) {
                        return None;
                    }
                } else if adj[a][phys_s].is_some() {
                    return None;
                }
            }
        }
    }

    Some(QuadGrid { m, n, cells, rot })
}

/// Solve optimal separable conformal spacings `(du[0..m], dv[0..n])` via rank-1 log-aspect least squares,
/// evaluate Tissot distortion, and either emit exact `[0, W] x [0, H]` rectangular strips or relax via
/// seam-aware quad-continuous CG-ARAP.
fn unwrap_structured_quad_grid(
    mesh: &Mesh,
    quads: &[QuadFace],
    chart_quads: &[usize],
    mut grid: QuadGrid,
    target_strip_len: f64,
    out_charts: &mut Vec<Chart>,
) {
    let (mut du, mut dv, total_3d_area) = solve_conformal_grid_spacings(mesh, quads, chart_quads, &grid);
    let sum_u: f64 = du.iter().sum();
    let sum_v: f64 = dv.iter().sum();

    // Rotate 90° CCW if taller than wide (`sum_v > sum_u`) so `U` (`0..m`) is always the long strip axis!
    if sum_v > sum_u {
        let old_m = grid.m;
        let old_n = grid.n;
        let new_m = old_n;
        let new_n = old_m;
        let mut new_cells = vec![0usize; new_m * new_n];
        for iy in 0..old_n {
            for ix in 0..old_m {
                let new_ix = old_n - 1 - iy;
                let new_iy = ix;
                new_cells[new_iy * new_m + new_ix] = grid.cells[iy * old_m + ix];
            }
        }
        for r in &mut grid.rot {
            *r = (*r + 3) & 3;
        }
        let mut new_du = vec![0.0; new_m];
        for ix in 0..new_m {
            new_du[ix] = dv[old_n - 1 - ix];
        }
        let new_dv = du;
        grid.m = new_m;
        grid.n = new_n;
        grid.cells = new_cells;
        du = new_du;
        dv = new_dv;
    }

    // Build prefix coordinates `(u_coords[0..=m], v_coords[0..=n])` area-normalized to `total_3d_area`
    let raw_w: f64 = du.iter().sum::<f64>().max(1e-12);
    let raw_h: f64 = dv.iter().sum::<f64>().max(1e-12);
    let scale = (total_3d_area.max(1e-12) / (raw_w * raw_h)).sqrt();
    for x in &mut du {
        *x *= scale;
    }
    for y in &mut dv {
        *y *= scale;
    }

    let (sub_mesh, sub_uvs, sub_areas) =
        build_grid_submesh_uvs(mesh, quads, chart_quads, &grid, 0, grid.m, &du, &dv);
    let dist = uv_distortion_of(&sub_mesh, &sub_uvs, true);
    let local_cv = texel_density_cv(&sub_areas, &sub_uvs);
    let full_w: f64 = du.iter().sum();

    // Accept exact axis-aligned Conformal Rectangular Strip when conformal (`omega_p95 <= 6.5°`) & low area spread!
    if dist.folded_area_frac == 0.0 && dist.omega_p95_deg <= 6.5 && local_cv <= 0.32 {
        let num_slices = if full_w > target_strip_len && grid.m >= 2 {
            ((full_w / target_strip_len).ceil() as usize).clamp(2, grid.m)
        } else {
            1
        };
        for s_idx in 0..num_slices {
            let col0 = (s_idx * grid.m) / num_slices;
            let col1 = ((s_idx + 1) * grid.m) / num_slices;
            if col0 >= col1 {
                continue;
            }
            out_charts.push(emit_rectangular_grid_slice(
                mesh,
                quads,
                chart_quads,
                &grid,
                col0,
                col1,
                &du,
                &dv,
            ));
        }
        return;
    }

    // Doubly-curved / non-orthogonal grid (e.g. Cube-Sphere `10x10` patch, Stereographic Dome, steep apex cone):
    // slice ultra-wide bands if needed, seed seam-aware CG-ARAP directly from the 0-flip `(u_i, v_j)` grid,
    // normalize UV area to 3D surface area, and OBB-align!
    let num_slices = if full_w > 1.35 * target_strip_len && grid.m >= 4 {
        ((full_w / (1.15 * target_strip_len)).ceil() as usize).clamp(2, grid.m / 2)
    } else {
        1
    };
    for s_idx in 0..num_slices {
        let col0 = (s_idx * grid.m) / num_slices;
        let col1 = ((s_idx + 1) * grid.m) / num_slices;
        if col0 >= col1 {
            continue;
        }
        let mut rect_ch =
            emit_rectangular_grid_slice(mesh, quads, chart_quads, &grid, col0, col1, &du, &dv);
        let target_area = rect_ch.uv_area;
        relax_chart_arap_seam_aware(mesh, &rect_ch.tris, &mut rect_ch.local_uvs, 20);
        normalize_raw_uv_area(&mut rect_ch.local_uvs, target_area);
        out_charts.push(build_obb_chart(rect_ch.tris, rect_ch.local_uvs));
    }
}

fn solve_conformal_grid_spacings(
    mesh: &Mesh,
    quads: &[QuadFace],
    chart_quads: &[usize],
    grid: &QuadGrid,
) -> (Vec<f64>, Vec<f64>, f64) {
    let m = grid.m;
    let n = grid.n;
    let mut lu = vec![1e-6_f64; m * n];
    let mut lv = vec![1e-6_f64; m * n];
    let mut w = vec![1e-12_f64; m * n];
    let mut total_3d_area = 0.0_f64;

    for iy in 0..n {
        for ix in 0..m {
            let slot = iy * m + ix;
            let lq = grid.cells[slot];
            let r = grid.rot[lq];
            let q = &quads[chart_quads[lq]];
            let p00 = mesh.verts[q.verts[(r & 3) as usize]];
            let p10 = mesh.verts[q.verts[((1 + r) & 3) as usize]];
            let p11 = mesh.verts[q.verts[((2 + r) & 3) as usize]];
            let p01 = mesh.verts[q.verts[((3 + r) & 3) as usize]];

            lu[slot] = (0.5 * ((p10 - p00).len() + (p11 - p01).len())).max(1e-8);
            lv[slot] = (0.5 * ((p01 - p00).len() + (p11 - p10).len())).max(1e-8);
            let qa = (mesh.tri_area(mesh.tris[q.src_tris[0]])
                + mesh.tri_area(mesh.tris[q.src_tris[1]]))
            .max(1e-12);
            w[slot] = qa;
            total_3d_area += qa;
        }
    }

    // Initialize `x_i = ln(mean_j lu(i, j))` and run 4 alternating weighted log-aspect sweeps:
    // minimizing `sum_{i,j} w_{i,j} (y_j - x_i - ln(lv_{i,j} / lu_{i,j}))^2`.
    let mut x = vec![0.0_f64; m];
    let mut y = vec![0.0_f64; n];
    for (ix, x_slot) in x.iter_mut().enumerate() {
        let mut num = 0.0;
        let mut den = 0.0;
        for iy in 0..n {
            let s = iy * m + ix;
            num += w[s] * lu[s];
            den += w[s];
        }
        *x_slot = (num / den.max(1e-12)).max(1e-8).ln();
    }

    for _ in 0..4 {
        for (iy, y_val) in y.iter_mut().enumerate() {
            let mut num = 0.0;
            let mut den = 0.0;
            for (ix, &x_val) in x.iter().enumerate() {
                let s = iy * m + ix;
                let ratio_ln = (lv[s] / lu[s]).clamp(1e-4, 1e4).ln();
                num += w[s] * (x_val + ratio_ln);
                den += w[s];
            }
            if den > 1e-14 {
                *y_val = num / den;
            }
        }
        for (ix, x_val) in x.iter_mut().enumerate() {
            let mut num = 0.0;
            let mut den = 0.0;
            for (iy, &y_val) in y.iter().enumerate() {
                let s = iy * m + ix;
                let ratio_ln = (lv[s] / lu[s]).clamp(1e-4, 1e4).ln();
                num += w[s] * (y_val - ratio_ln);
                den += w[s];
            }
            if den > 1e-14 {
                *x_val = num / den;
            }
        }
    }

    let mean_x = x.iter().sum::<f64>() / (m as f64);
    let du: Vec<f64> = x
        .iter()
        .map(|&xi| (xi - mean_x).clamp(-3.0, 3.0).exp())
        .collect();
    let dv: Vec<f64> = y
        .iter()
        .map(|&yj| (yj - mean_x).clamp(-3.0, 3.0).exp())
        .collect();
    (du, dv, total_3d_area)
}

#[expect(
    clippy::too_many_arguments,
    reason = "grid slice UV builder operates directly on column window [col0..col1]"
)]
fn emit_rectangular_grid_slice(
    mesh: &Mesh,
    quads: &[QuadFace],
    chart_quads: &[usize],
    grid: &QuadGrid,
    col0: usize,
    col1: usize,
    du: &[f64],
    dv: &[f64],
) -> Chart {
    let sub_m = col1 - col0;
    let n = grid.n;
    let mut u_c = Vec::with_capacity(sub_m + 1);
    u_c.push(0.0_f64);
    for &dx in &du[col0..col1] {
        let next = u_c.last().copied().unwrap_or(0.0) + dx;
        u_c.push(next);
    }
    let mut v_c = Vec::with_capacity(n + 1);
    v_c.push(0.0_f64);
    for &dy in dv {
        let next = v_c.last().copied().unwrap_or(0.0) + dy;
        v_c.push(next);
    }

    let mut slice_3d_area = 0.0_f64;
    let mut tris = Vec::with_capacity(sub_m * n * 2);
    let mut local_uvs = Vec::with_capacity(sub_m * n * 2);

    for iy in 0..n {
        for ix in col0..col1 {
            let lq = grid.cells[iy * grid.m + ix];
            let r = grid.rot[lq];
            let q = &quads[chart_quads[lq]];
            slice_3d_area += mesh.tri_area(mesh.tris[q.src_tris[0]])
                + mesh.tri_area(mesh.tris[q.src_tris[1]]);

            let u0 = u_c[ix - col0];
            let u1 = u_c[ix - col0 + 1];
            let v0 = v_c[iy];
            let v1 = v_c[iy + 1];
            let canon = [
                Vec2::new(u0, v0),
                Vec2::new(u1, v0),
                Vec2::new(u1, v1),
                Vec2::new(u0, v1),
            ];
            let mut q_uv = [Vec2::ZERO; 4];
            for (c, slot) in canon.into_iter().enumerate() {
                q_uv[((c as u8 + r) & 3) as usize] = slot;
            }
            let (tu0, tu1) = quad_corner_uvs_to_tris(mesh, q, q_uv);
            tris.push(q.src_tris[0]);
            local_uvs.push(tu0);
            tris.push(q.src_tris[1]);
            local_uvs.push(tu1);
        }
    }

    let mut w = u_c.last().copied().unwrap_or(1e-6).max(1e-8);
    let mut h = v_c.last().copied().unwrap_or(1e-6).max(1e-8);
    let s = (slice_3d_area.max(1e-12) / (w * h)).sqrt();
    w *= s;
    h *= s;
    for tri_uv in &mut local_uvs {
        for uv in tri_uv.iter_mut() {
            *uv = Vec2::new(uv.x * s, uv.y * s);
        }
    }
    let flip_wh = h > w;
    if flip_wh {
        std::mem::swap(&mut w, &mut h);
        for tri_uv in &mut local_uvs {
            for uv in tri_uv.iter_mut() {
                // Mirror-free 90° CCW rotation `(u, v) -> (h_old - v, u)` preserves `det > 0`!
                *uv = Vec2::new((w - uv.y).max(0.0), uv.x);
            }
        }
    }

    Chart {
        tris,
        local_uvs,
        w,
        h,
        uv_area: w * h,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "builds lightweight compacted sub-Mesh for local Tissot distortion check"
)]
fn build_grid_submesh_uvs(
    mesh: &Mesh,
    quads: &[QuadFace],
    chart_quads: &[usize],
    grid: &QuadGrid,
    col0: usize,
    col1: usize,
    du: &[f64],
    dv: &[f64],
) -> (Mesh, Vec<[Vec2; 3]>, Vec<f64>) {
    let ch = emit_rectangular_grid_slice(mesh, quads, chart_quads, grid, col0, col1, du, dv);
    let mut sub = Mesh::new("grid_sub");
    let mut v_map: HashMap<usize, usize> = HashMap::with_capacity(ch.tris.len() * 2);
    let mut areas = Vec::with_capacity(ch.tris.len());
    for &ti in &ch.tris {
        let t = mesh.tris[ti];
        let mut nt = [0usize; 3];
        for (k, &vi) in t.iter().enumerate() {
            let lid = *v_map.entry(vi).or_insert_with(|| {
                let id = sub.verts.len();
                sub.verts.push(mesh.verts[vi]);
                id
            });
            nt[k] = lid;
        }
        areas.push(mesh.tri_area(t).max(1e-12));
        sub.tris.push(nt);
    }
    (sub, ch.local_uvs, areas)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal fallback curved unwrapper reuses precomputed polygon tables"
)]
fn unwrap_general_curved_polys(
    mesh: &Mesh,
    quads: &[QuadFace],
    polys: &[PolyKind],
    poly_area: &[f64],
    poly_norm: &[Vec3],
    poly_edges: &[PolyEdge],
    poly_inc_edges: &[Vec<usize>],
    sc_polys: &[usize],
    fill_thresh: f64,
    out_charts: &mut Vec<Chart>,
) {
    // Ensure each sub-patch has positive projection normal alignment (`dot >= 0.28`) so initial planar seed is fold-free
    let mut allowed: HashMap<usize, bool> = HashMap::with_capacity(sc_polys.len() * 2);
    for &pi in sc_polys {
        allowed.insert(pi, false);
    }
    let mut ordered = sc_polys.to_vec();
    ordered.sort_by(|&a, &b| {
        poly_area[b]
            .partial_cmp(&poly_area[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut queue = VecDeque::new();
    for seed in ordered {
        if allowed.get(&seed).copied().unwrap_or(true) {
            continue;
        }
        allowed.insert(seed, true);
        let seed_n = poly_norm[seed];
        let mut avg_n = Vec3::ZERO;
        let mut comp: Vec<usize> = Vec::new();
        queue.push_back(seed);
        while let Some(cp) = queue.pop_front() {
            comp.push(cp);
            avg_n = avg_n + poly_norm[cp] * poly_area[cp];
            let cur_n = if avg_n.len_sq() > 1e-24 {
                avg_n.norm()
            } else {
                seed_n
            };
            for &eid in &poly_inc_edges[cp] {
                let e = &poly_edges[eid];
                if e.is_hard_seam || e.p1 == NONE {
                    continue;
                }
                let nb = if e.p0 == cp { e.p1 } else { e.p0 };
                if allowed.get(&nb) == Some(&false)
                    && poly_norm[nb].dot(cur_n) >= 0.35
                    && poly_norm[nb].dot(seed_n) >= 0.25
                {
                    allowed.insert(nb, true);
                    queue.push_back(nb);
                }
            }
        }

        let n_dir = if avg_n.len_sq() > 1e-24 {
            avg_n.norm()
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
        let up = if n_dir.z.abs() < 0.9 {
            Vec3::new(0.0, 0.0, 1.0)
        } else {
            Vec3::new(1.0, 0.0, 0.0)
        };
        let t_ax = up.cross(n_dir).norm();
        let b_ax = n_dir.cross(t_ax).norm();
        let proj = |vi: usize| -> Vec2 {
            let p = mesh.verts[vi];
            Vec2::new(p.dot(t_ax), p.dot(b_ax))
        };

        let mut c_tris: Vec<usize> = Vec::with_capacity(comp.len() * 2);
        let mut raw_uvs: Vec<[Vec2; 3]> = Vec::with_capacity(comp.len() * 2);
        let mut group_ranges: Vec<(usize, usize)> = Vec::with_capacity(comp.len());
        let mut comp_3d_area = 0.0_f64;

        for &pi in &comp {
            comp_3d_area += poly_area[pi];
            let start = c_tris.len();
            match polys[pi] {
                PolyKind::Quad(qi) => {
                    let q = &quads[qi];
                    let q_uv = [
                        proj(q.verts[0]),
                        proj(q.verts[1]),
                        proj(q.verts[2]),
                        proj(q.verts[3]),
                    ];
                    let (u0, u1) = quad_corner_uvs_to_tris(mesh, q, q_uv);
                    c_tris.push(q.src_tris[0]);
                    raw_uvs.push(u0);
                    c_tris.push(q.src_tris[1]);
                    raw_uvs.push(u1);
                }
                PolyKind::Tri(ti) => {
                    let t = mesh.tris[ti];
                    c_tris.push(ti);
                    raw_uvs.push([proj(t[0]), proj(t[1]), proj(t[2])]);
                }
            }
            group_ranges.push((start, c_tris.len()));
        }

        if c_tris.len() >= 2 && c_tris.len() <= 8000 {
            relax_chart_arap_seam_aware(mesh, &c_tris, &mut raw_uvs, 20);
        }
        normalize_raw_uv_area(&mut raw_uvs, comp_3d_area);

        let groups: Vec<PolyUvGroup> = group_ranges
            .into_iter()
            .map(|(s, e)| PolyUvGroup {
                tris: c_tris[s..e].to_vec(),
                uvs: raw_uvs[s..e].to_vec(),
            })
            .collect();
        split_low_fill_poly_groups(groups, fill_thresh, 2, out_charts);
    }
}

fn normalize_raw_uv_area(raw_uvs: &mut [[Vec2; 3]], target_area: f64) {
    let cur_area: f64 = raw_uvs.iter().map(uv_tri_area).sum();
    if cur_area <= 1e-16 || target_area <= 1e-16 {
        return;
    }
    let s = (target_area / cur_area).sqrt();
    for tri_uv in raw_uvs.iter_mut() {
        for uv in tri_uv.iter_mut() {
            *uv = Vec2::new(uv.x * s, uv.y * s);
        }
    }
}

/// Seam-aware local-global 2D CG-ARAP relaxation:
/// keys local UV vertices by `(3d_vert_idx, quantized_initial_uv)` so periodic cut seams stay open
/// while every interior quad edge and shared quad diagonal remains 100% bit-identical!
fn relax_chart_arap_seam_aware(
    mesh: &Mesh,
    c_tris: &[usize],
    raw_uvs: &mut [[Vec2; 3]],
    iters: usize,
) {
    let signed_area2 = |a: Vec2, b: Vec2, c: Vec2| -> f64 {
        (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
    };
    let mut init_sign = 0.0_f64;
    let mut max_coord = 1e-6_f64;
    for uvs in raw_uvs.iter() {
        init_sign += signed_area2(uvs[0], uvs[1], uvs[2]);
        for uv in uvs {
            max_coord = max_coord.max(uv.x.abs()).max(uv.y.abs());
        }
    }
    if init_sign.abs() < 1e-14 {
        return;
    }
    let flip_iso = init_sign < 0.0;
    let q_scale = 1e8 / max_coord;

    let mut v_to_local: HashMap<(usize, i64, i64), usize> = HashMap::with_capacity(c_tris.len() * 2);
    let mut u_pos: Vec<Vec2> = Vec::new();
    let mut local_tris: Vec<[usize; 3]> = Vec::with_capacity(c_tris.len());
    let mut iso_tris: Vec<[Vec2; 3]> = Vec::with_capacity(c_tris.len());
    let mut weights: Vec<f64> = Vec::with_capacity(c_tris.len());

    for (idx, &ti) in c_tris.iter().enumerate() {
        let t = mesh.tris[ti];
        let mut lt = [0usize; 3];
        for k in 0..3 {
            let init_uv = raw_uvs[idx][k];
            let key = (
                t[k],
                (init_uv.x * q_scale).round() as i64,
                (init_uv.y * q_scale).round() as i64,
            );
            let lv = *v_to_local.entry(key).or_insert_with(|| {
                let id = u_pos.len();
                u_pos.push(init_uv);
                id
            });
            lt[k] = lv;
        }
        local_tris.push(lt);

        let p0 = mesh.verts[t[0]];
        let e1 = mesh.verts[t[1]] - p0;
        let e2 = mesh.verts[t[2]] - p0;
        let l1 = e1.len();
        let area3 = 0.5 * e1.cross(e2).len();
        if l1 < 1e-10 || area3 < 1e-12 {
            iso_tris.push([Vec2::ZERO, Vec2::ZERO, Vec2::ZERO]);
            weights.push(0.0);
        } else {
            let x2 = e1.dot(e2) / l1;
            let y2_abs = (2.0 * area3 / l1).max(1e-10);
            let y2 = if flip_iso { -y2_abs } else { y2_abs };
            iso_tris.push([Vec2::ZERO, Vec2::new(l1, 0.0), Vec2::new(x2, y2)]);
            weights.push(area3);
        }
    }

    let nv = u_pos.len();
    if nv < 3 {
        return;
    }

    let perp = |v: Vec2| Vec2::new(-v.y, v.x);
    let grads: Vec<[Vec2; 3]> = iso_tris
        .iter()
        .zip(&weights)
        .map(|(q, &w)| {
            if w <= 0.0 {
                return [Vec2::ZERO; 3];
            }
            let a2 = signed_area2(q[0], q[1], q[2]);
            let s = 1.0 / a2;
            let e = |i: usize, j: usize| Vec2::new((q[j].x - q[i].x) * s, (q[j].y - q[i].y) * s);
            [perp(e(1, 2)), perp(e(2, 0)), perp(e(0, 1))]
        })
        .collect();

    let apply_l = |f: &[f64], out: &mut [f64]| {
        out.fill(0.0);
        for ((lt, g), &w) in local_tris.iter().zip(&grads).zip(&weights) {
            if w <= 0.0 {
                continue;
            }
            let gx = f[lt[0]] * g[0].x + f[lt[1]] * g[1].x + f[lt[2]] * g[2].x;
            let gy = f[lt[0]] * g[0].y + f[lt[1]] * g[1].y + f[lt[2]] * g[2].y;
            for k in 0..3 {
                out[lt[k]] += w * (g[k].x * gx + g[k].y * gy);
            }
        }
    };
    let flips = |pos: &[Vec2]| -> usize {
        local_tris
            .iter()
            .zip(&weights)
            .filter(|(lt, &w)| {
                let a2 = signed_area2(pos[lt[0]], pos[lt[1]], pos[lt[2]]);
                w > 0.0 && ((!flip_iso && a2 <= 1e-14) || (flip_iso && a2 >= -1e-14))
            })
            .count()
    };
    let energy = |pos: &[Vec2]| -> f64 {
        let mut e = 0.0;
        for ((lt, g), &w) in local_tris.iter().zip(&grads).zip(&weights) {
            if w <= 0.0 {
                continue;
            }
            let (mut j00, mut j01, mut j10, mut j11) = (0.0, 0.0, 0.0, 0.0);
            for k in 0..3 {
                let p = pos[lt[k]];
                j00 += p.x * g[k].x;
                j01 += p.x * g[k].y;
                j10 += p.y * g[k].x;
                j11 += p.y * g[k].y;
            }
            let (c, sn) = (j00 + j11, j10 - j01);
            let r = (c * c + sn * sn).sqrt().max(1e-300);
            let (c, sn) = (c / r, sn / r);
            e += w
                * ((j00 - c).powi(2) + (j01 + sn).powi(2) + (j10 - sn).powi(2) + (j11 - c).powi(2));
        }
        e
    };

    let mut cur_flips = flips(&u_pos);
    let mut cur_e = energy(&u_pos);
    let mut bx = vec![0.0_f64; nv];
    let mut by = vec![0.0_f64; nv];
    let mut xs: Vec<f64> = u_pos.iter().map(|p| p.x).collect();
    let mut ys: Vec<f64> = u_pos.iter().map(|p| p.y).collect();
    let mut scratch = CgScratch::new(nv);

    for _ in 0..iters {
        bx.fill(0.0);
        by.fill(0.0);
        for ((lt, g), &w) in local_tris.iter().zip(&grads).zip(&weights) {
            if w <= 0.0 {
                continue;
            }
            let (mut j00, mut j01, mut j10, mut j11) = (0.0, 0.0, 0.0, 0.0);
            for k in 0..3 {
                let p = u_pos[lt[k]];
                j00 += p.x * g[k].x;
                j01 += p.x * g[k].y;
                j10 += p.y * g[k].x;
                j11 += p.y * g[k].y;
            }
            let (c, sn) = (j00 + j11, j10 - j01);
            let r = (c * c + sn * sn).sqrt();
            let (c, sn) = if r > 1e-300 {
                (c / r, sn / r)
            } else {
                (1.0, 0.0)
            };
            for k in 0..3 {
                bx[lt[k]] += w * (g[k].x * c - g[k].y * sn);
                by[lt[k]] += w * (g[k].x * sn + g[k].y * c);
            }
        }

        let mut nx = xs.clone();
        let mut ny = ys.clone();
        conjugate_gradient(&apply_l, &bx, &mut nx, 40, 1e-7, &mut scratch);
        conjugate_gradient(&apply_l, &by, &mut ny, 40, 1e-7, &mut scratch);

        let mut accepted = false;
        let mut t = 1.0;
        for _ in 0..5 {
            let cand: Vec<Vec2> = (0..nv)
                .map(|v| Vec2::new(xs[v] + t * (nx[v] - xs[v]), ys[v] + t * (ny[v] - ys[v])))
                .collect();
            let f = flips(&cand);
            let e = energy(&cand);
            if f <= cur_flips && e <= cur_e * (1.0 + 1e-9) {
                let gain = cur_e - e;
                u_pos = cand;
                cur_flips = f;
                cur_e = e;
                accepted = gain > 1e-6 * e.max(1e-300);
                break;
            }
            t *= 0.5;
        }
        if !accepted {
            break;
        }
        for (v, p) in u_pos.iter().enumerate() {
            xs[v] = p.x;
            ys[v] = p.y;
        }
    }

    for (i, &lt) in local_tris.iter().enumerate() {
        raw_uvs[i] = [u_pos[lt[0]], u_pos[lt[1]], u_pos[lt[2]]];
    }
}
