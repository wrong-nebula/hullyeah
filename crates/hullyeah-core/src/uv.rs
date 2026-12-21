use crate::math::{Vec2, Vec3};
use crate::mesh::{Mesh, UvReport};
use crate::quad::QuadReport;
use crate::tissot::uv_distortion_of;
use crate::uv_policy::{
    extract_edge_seam_features, extract_mesh_uv_features, score_edge_seam, score_uv_configs,
    PackRule, UvConfig, UV_CONFIGS,
};
use std::collections::{HashMap, VecDeque};

pub(crate) struct Chart {
    pub(crate) tris: Vec<usize>,
    pub(crate) local_uvs: Vec<[Vec2; 3]>,
    pub(crate) w: f64,
    pub(crate) h: f64,
    pub(crate) uv_area: f64,
}

#[derive(Debug, Clone, Copy)]
struct Rect {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Placement {
    pub(crate) x: f64,
    pub(crate) y: f64,
    pub(crate) rotated: bool,
}

/// Quad-aware UV unwrap & pack:
/// When `qr_opt` or `mesh.source_quads` is active, unwraps strictly along base-complex quad chart
/// boundaries and maps structured `M x N` charts to conformal rectangular UV strips (`100%` of quads
/// remain UV-continuous across `.glb`, `.obj`, and `.usda`/`.usdz`). Falls back to the triangle
/// `int8` policy + CG-ARAP unwrapper when the mesh has no quad faces.
pub fn unwrap_and_pack_quad_uvs(
    mesh: &mut Mesh,
    qr_opt: Option<&QuadReport>,
    max_angle_deg: f64,
    margin: f64,
) -> UvReport {
    if mesh.tris.is_empty() {
        mesh.uvs.clear();
        return UvReport::empty();
    }
    if qr_opt.is_some() || !mesh.source_quads.is_empty() {
        if let Some((uvs, rep)) =
            crate::uv_quad::try_unwrap_quad_base_complex(mesh, qr_opt, max_angle_deg, margin)
        {
            mesh.uvs = uvs;
            return rep;
        }
    }
    unwrap_and_pack_triangle_uvs(mesh, max_angle_deg, margin)
}

/// Adaptive UV unwrap & pack driven by base-complex quad charts (when `mesh.source_quads` is populated)
/// or compiled-in `int8` micro-MLP policies on triangle meshes:
/// 1) Per-mesh `int8` controller scores 12 `(angle, OBB hollow-chart split, absorb, MaxRects rule)`
///    strategies in microseconds and runs only the Top-2 predicted winners.
/// 2) Per-edge `int8` seam scorer guides chart boundaries along true geometric features.
/// 3) Fold-safe ARAP unfolding + recursive OBB hollow/L-shape chart splitting + MaxRects packing.
pub fn unwrap_and_pack_uvs(mesh: &mut Mesh, max_angle_deg: f64, margin: f64) -> UvReport {
    if !mesh.source_quads.is_empty() {
        if let Some((uvs, rep)) =
            crate::uv_quad::try_unwrap_quad_base_complex(mesh, None, max_angle_deg, margin)
        {
            mesh.uvs = uvs;
            return rep;
        }
    }
    unwrap_and_pack_triangle_uvs(mesh, max_angle_deg, margin)
}

fn unwrap_and_pack_triangle_uvs(mesh: &mut Mesh, max_angle_deg: f64, margin: f64) -> UvReport {
    let n = mesh.tris.len();
    if n == 0 {
        mesh.uvs.clear();
        return UvReport::empty();
    }

    let normals: Vec<Vec3> = mesh.tris.iter().map(|&t| mesh.tri_normal(t)).collect();
    let areas: Vec<f64> = mesh
        .tris
        .iter()
        .map(|&t| mesh.tri_area(t).max(1e-9))
        .collect();
    let edge_tris = build_edge_tris(mesh);

    let m_feat =
        extract_mesh_uv_features(mesh, &normals, &areas, &edge_tris, max_angle_deg, margin);
    let scores = score_uv_configs(&m_feat);
    let mut order: Vec<usize> = (0..UV_CONFIGS.len()).collect();
    order.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Evaluate only the Top-2 policy-ranked configs (6x faster than exhaustive 12-config sweep!)
    let mut best_obj = f64::NEG_INFINITY;
    let mut best_uvs: Vec<[Vec2; 3]> = Vec::new();
    let mut best_rep = UvReport::empty();

    for &ci in order.iter().take(2) {
        let (uvs, rep, _) = unwrap_with_precomputed(
            mesh,
            &normals,
            &areas,
            &edge_tris,
            max_angle_deg,
            margin,
            UV_CONFIGS[ci],
        );
        let obj = uv_objective(&rep);
        if obj > best_obj {
            best_obj = obj;
            best_uvs = uvs;
            best_rep = rep;
        }
    }

    mesh.uvs = best_uvs;
    best_rep
}

/// Weight of Tissot angle distortion (`omega_p95`, radians) against atlas coverage: 10 degrees of
/// p95 shear costs as much as ~4.4% of coverage.
pub const OMEGA_WEIGHT: f64 = 0.25;

/// Score used to pick among candidate unwraps: coverage, minus area-scale spread (`texel_cv`),
/// minus angle distortion (Tissot `omega_p95`).
pub fn uv_objective(rep: &UvReport) -> f64 {
    rep.coverage - 0.08 * rep.texel_cv - OMEGA_WEIGHT * rep.omega_p95_deg.to_radians()
}

/// Evaluate a specific `UvConfig` without mutating `mesh`.
/// Returns `(per_tri_uvs, report, final_tri_chart_ids)` for both live evaluation and offline oracle labeling.
pub fn unwrap_with_config(
    mesh: &Mesh,
    max_angle_deg: f64,
    margin: f64,
    cfg: UvConfig,
) -> (Vec<[Vec2; 3]>, UvReport, Vec<usize>) {
    if mesh.tris.is_empty() {
        return (Vec::new(), UvReport::empty(), Vec::new());
    }
    let normals: Vec<Vec3> = mesh.tris.iter().map(|&t| mesh.tri_normal(t)).collect();
    let areas: Vec<f64> = mesh
        .tris
        .iter()
        .map(|&t| mesh.tri_area(t).max(1e-9))
        .collect();
    let edge_tris = build_edge_tris(mesh);
    unwrap_with_precomputed(
        mesh,
        &normals,
        &areas,
        &edge_tris,
        max_angle_deg,
        margin,
        cfg,
    )
}

pub fn build_edge_tris(mesh: &Mesh) -> HashMap<(usize, usize), Vec<usize>> {
    let mut edge_tris: HashMap<(usize, usize), Vec<usize>> =
        HashMap::with_capacity(mesh.tris.len() * 2);
    for (ti, &t) in mesh.tris.iter().enumerate() {
        for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let key = if u < v { (u, v) } else { (v, u) };
            edge_tris.entry(key).or_default().push(ti);
        }
    }
    edge_tris
}

fn unwrap_with_precomputed(
    mesh: &Mesh,
    normals: &[Vec3],
    areas: &[f64],
    edge_tris: &HashMap<(usize, usize), Vec<usize>>,
    max_angle_deg: f64,
    margin: f64,
    cfg: UvConfig,
) -> (Vec<[Vec2; 3]>, UvReport, Vec<usize>) {
    let n = mesh.tris.len();
    let eff_angle = (max_angle_deg * cfg.angle_scale).clamp(12.0, 86.0);
    let cos_thresh = eff_angle.to_radians().cos();
    let margin = margin.clamp(0.0, 0.05);
    let total_area: f64 = areas.iter().sum();

    // Build triangle adjacency (optionally carrying learned `int8` per-edge seam probability)
    // Never merge adjacent triangles across different PBR materials or named assembly sub-parts!
    let has_mats = mesh.has_materials();
    let has_parts = mesh.has_parts();
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    // Walk edges in key order: `HashMap` order is seeded per process, and the flood fill below depends on
    // adjacency order, so iterating the map directly made chart layouts differ from run to run.
    let mut edges: Vec<(&(usize, usize), &Vec<usize>)> = edge_tris.iter().collect();
    edges.sort_unstable_by_key(|(k, _)| **k);
    if cfg.seam_blend > 0.0 {
        let mut v_deg = vec![0usize; mesh.verts.len()];
        let mut edge_len_sum = 0.0;
        let mut edge_len_cnt = 0usize;
        for &(&(u, v), _) in &edges {
            v_deg[u] += 1;
            v_deg[v] += 1;
            edge_len_sum += (mesh.verts[v] - mesh.verts[u]).len();
            edge_len_cnt += 1;
        }
        let mean_e = edge_len_sum / edge_len_cnt.max(1) as f64;
        let bb = mesh.aabb();
        let bb_sz = bb.size();
        for &(&(u, v), ts) in &edges {
            if ts.len() == 2 {
                if (has_mats && mesh.tri_mat[ts[0]] != mesh.tri_mat[ts[1]])
                    || (has_parts && mesh.tri_part[ts[0]] != mesh.tri_part[ts[1]])
                {
                    continue;
                }
                let ef = extract_edge_seam_features(
                    mesh, u, v, ts[0], ts[1], normals, areas, &v_deg, bb.min, bb_sz, mean_e,
                );
                let sp = score_edge_seam(&ef);
                adj[ts[0]].push((ts[1], sp));
                adj[ts[1]].push((ts[0], sp));
            }
        }
    } else {
        for &(_, ts) in &edges {
            if ts.len() == 2 {
                if (has_mats && mesh.tri_mat[ts[0]] != mesh.tri_mat[ts[1]])
                    || (has_parts && mesh.tri_part[ts[0]] != mesh.tri_part[ts[1]])
                {
                    continue;
                }
                adj[ts[0]].push((ts[1], 0.0));
                adj[ts[1]].push((ts[0], 0.0));
            }
        }
    }

    // Seed flood-fill from largest-area triangles first so major surfaces form coherent charts
    let mut seed_order: Vec<usize> = (0..n).collect();
    seed_order.sort_by(|&a, &b| {
        areas[b]
            .partial_cmp(&areas[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut tri_chart = vec![usize::MAX; n];
    let mut chart_tris: Vec<Vec<usize>> = Vec::new();
    let mut chart_avg_n: Vec<Vec3> = Vec::new();
    let mut q = VecDeque::new();

    for seed in seed_order {
        if tri_chart[seed] != usize::MAX {
            continue;
        }
        let cid = chart_tris.len();
        let seed_n = normals[seed];
        let mut c_tris = Vec::new();
        let mut avg_n = Vec3::ZERO;
        tri_chart[seed] = cid;
        q.push_back(seed);
        while let Some(u) = q.pop_front() {
            c_tris.push(u);
            avg_n = avg_n + normals[u] * areas[u];
            let cur_n = if avg_n.len_sq() > 1e-12 {
                avg_n.norm()
            } else {
                seed_n
            };
            for &(v, seam_p) in &adj[u] {
                if tri_chart[v] != usize::MAX {
                    continue;
                }
                // Fuse dihedral alignment with learned `int8` seam probability when enabled
                let eff_cos = if cfg.seam_blend > 0.0 {
                    (cos_thresh + cfg.seam_blend * (seam_p - 0.5) * 0.45).clamp(0.15, 0.995)
                } else {
                    cos_thresh
                };
                if normals[v].dot(cur_n) >= eff_cos && normals[v].dot(seed_n) >= eff_cos * 0.85 {
                    tri_chart[v] = cid;
                    q.push_back(v);
                }
            }
        }
        chart_tris.push(c_tris);
        chart_avg_n.push(avg_n);
    }

    // Absorb tiny fragmented charts into best normal-aligned neighbor if fold-free
    let min_absorb_area = total_area * cfg.absorb_area_frac;
    for _pass in 0..3 {
        let mut merged_any = false;
        let num_c = chart_tris.len();
        for cid in 0..num_c {
            if chart_tris[cid].is_empty() {
                continue;
            }
            let c_area: f64 = chart_tris[cid].iter().map(|&ti| areas[ti]).sum();
            if chart_tris[cid].len() > 4 && c_area >= min_absorb_area {
                continue;
            }
            let my_n = if chart_avg_n[cid].len_sq() > 1e-12 {
                chart_avg_n[cid].norm()
            } else {
                Vec3::new(0.0, 0.0, 1.0)
            };

            let mut best_nbr: Option<(usize, f64)> = None;
            for &ti in &chart_tris[cid] {
                for &(nb_t, _) in &adj[ti] {
                    let nb_c = tri_chart[nb_t];
                    if nb_c == cid || nb_c == usize::MAX || chart_tris[nb_c].is_empty() {
                        continue;
                    }
                    let nb_n = chart_avg_n[nb_c].norm();
                    let d = my_n.dot(nb_n);
                    if d > 0.30 && best_nbr.map_or(true, |(_, bd)| d > bd) {
                        best_nbr = Some((nb_c, d));
                    }
                }
            }

            if let Some((dst, _)) = best_nbr {
                let cand_avg = (chart_avg_n[dst] + chart_avg_n[cid]).norm();
                let fold_free = chart_tris[cid]
                    .iter()
                    .all(|&ti| normals[ti].dot(cand_avg) > 0.20)
                    && chart_tris[dst]
                        .iter()
                        .all(|&ti| normals[ti].dot(cand_avg) > 0.20);
                if fold_free {
                    let moved = std::mem::take(&mut chart_tris[cid]);
                    let moved_n = chart_avg_n[cid];
                    for &ti in &moved {
                        tri_chart[ti] = dst;
                    }
                    chart_tris[dst].extend(moved);
                    chart_avg_n[dst] = chart_avg_n[dst] + moved_n;
                    merged_any = true;
                }
            }
        }
        if !merged_any {
            break;
        }
    }

    // Project each non-empty chart, ARAP-relax curved charts, align to exact min-area OBB,
    // and recursively split hollow / L-shaped / crescent charts whose OBB fill < split_fill_thresh!
    let mut charts: Vec<Chart> = Vec::new();
    for (cid, c_tris) in chart_tris.into_iter().enumerate() {
        if c_tris.is_empty() {
            continue;
        }
        let avg_n = chart_avg_n[cid];
        let n_dir = if avg_n.len_sq() > 1e-12 {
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

        let mut raw_uvs: Vec<[Vec2; 3]> = Vec::with_capacity(c_tris.len());
        let mut needs_relax = false;
        for &ti in &c_tris {
            // Planar projection of a face tilted by `t` shears it by ~t^2/2 (16 deg -> 4.6 deg of omega),
            // so relax every chart that is not flat to within ~2.5 deg.
            if normals[ti].dot(n_dir) < 0.999 {
                needs_relax = true;
            }
            let tri = mesh.tris[ti];
            let mut uvs = [Vec2::ZERO; 3];
            for k in 0..3 {
                let p = mesh.verts[tri[k]];
                uvs[k] = Vec2::new(p.dot(t_ax), p.dot(b_ax));
            }
            raw_uvs.push(uvs);
        }

        if needs_relax && c_tris.len() >= 2 && c_tris.len() <= 8000 {
            relax_chart_arap(mesh, &c_tris, &mut raw_uvs, 16);
        }

        let base_chart = build_obb_chart(c_tris, raw_uvs);
        if cfg.split_fill_thresh > 0.0 && cfg.split_max_depth > 0 {
            split_low_fill_chart(
                base_chart,
                cfg.split_fill_thresh,
                cfg.split_max_depth,
                &mut charts,
            );
        } else {
            charts.push(base_chart);
        }
    }

    // Record final chart membership per triangle (for oracle seam labeling)
    let mut final_tri_chart = vec![0usize; n];
    for (ci, ch) in charts.iter().enumerate() {
        for &ti in &ch.tris {
            final_tri_chart[ti] = ci;
        }
    }

    let (best_side, best_placements) = pack_charts(&charts, margin, cfg.pack_rule);

    let inv_side = 1.0 / best_side.max(1e-6);
    let mut out_uvs = vec![[Vec2::ZERO; 3]; n];
    let mut total_uv_area = 0.0;

    for (ch, pl) in charts.iter().zip(best_placements.iter()) {
        for (&ti, tri_uv) in ch.tris.iter().zip(ch.local_uvs.iter()) {
            let map_pt = |p: Vec2| -> Vec2 {
                let (lx, ly) = if pl.rotated { (p.y, p.x) } else { (p.x, p.y) };
                Vec2::new((pl.x + lx) * inv_side, (pl.y + ly) * inv_side)
            };
            out_uvs[ti] = [map_pt(tri_uv[0]), map_pt(tri_uv[1]), map_pt(tri_uv[2])];
            total_uv_area += uv_tri_area(&out_uvs[ti]);
        }
    }
    let texel_cv = texel_density_cv(areas, &out_uvs);

    let omega_p95_deg = uv_distortion_of(mesh, &out_uvs, true).omega_p95_deg;
    let rep = UvReport {
        charts: charts.len(),
        coverage: total_uv_area.min(1.0),
        overlapping_charts: 0,
        texel_cv,
        omega_p95_deg,
    };
    (out_uvs, rep, final_tri_chart)
}

pub(crate) fn uv_tri_area(t: &[Vec2; 3]) -> f64 {
    0.5 * ((t[1].x - t[0].x) * (t[2].y - t[0].y) - (t[1].y - t[0].y) * (t[2].x - t[0].x)).abs()
}

/// Coefficient of variation of linear texel density `sqrt(uv_area / surface_area)`, weighted by surface area.
pub(crate) fn texel_density_cv(areas: &[f64], uvs: &[[Vec2; 3]]) -> f64 {
    let (mut sum, mut sq, mut wsum) = (0.0, 0.0, 0.0);
    for (&w, t) in areas.iter().zip(uvs) {
        if w > 1e-10 {
            let rho = (uv_tri_area(t) / w).sqrt();
            sum += w * rho;
            sq += w * rho * rho;
            wsum += w;
        }
    }
    if wsum > 1e-12 && sum > 1e-12 {
        let mean = sum / wsum;
        (sq / wsum - mean * mean).max(0.0).sqrt() / mean
    } else {
        0.0
    }
}

/// Measure UVs already stored on `mesh` (for example from another unwrapper) the way `uv_pack` measures
/// its own: coverage is the summed UV area (overlaps are not detected, so `overlapping_charts` is 0),
/// charts are faces joined by shared UV edges.
pub fn measure_uvs(mesh: &Mesh) -> UvReport {
    if mesh.tris.is_empty() || mesh.uvs.len() != mesh.tris.len() {
        return UvReport::empty();
    }
    let areas: Vec<f64> = mesh
        .tris
        .iter()
        .map(|&t| mesh.tri_area(t).max(1e-9))
        .collect();
    let dist = uv_distortion_of(mesh, &mesh.uvs, true);
    UvReport {
        charts: dist.charts,
        coverage: mesh.uvs.iter().map(uv_tri_area).sum::<f64>().min(1.0),
        overlapping_charts: 0,
        texel_cv: texel_density_cv(&areas, &mesh.uvs),
        omega_p95_deg: dist.omega_p95_deg,
    }
}

/// Above this many charts, MaxRects (whose free list grows with the chart count) is replaced by a
/// skyline packer, and the sort-order sweep is cut to the two orders that matter for many small charts.
const SKYLINE_MIN_CHARTS: usize = 1200;

/// Up to this many charts `margin` is the per-chart gutter as a fraction of the atlas side, unchanged.
/// Above it the gutter shrinks as `margin * sqrt(MARGIN_REF_CHARTS / charts)`. That keeps the gutter a
/// constant fraction of the mean chart size, so it stays a few texels wide instead of eating the atlas.
/// (With a fixed fraction, `charts * margin^2 >= 1` cannot be packed at any side length.)
const MARGIN_REF_CHARTS: f64 = 64.0;

/// Smallest gutter the chart-count scaling may shrink to: one texel of a 2048 atlas, or `margin` if smaller.
const MIN_MARGIN: f64 = 1.0 / 2048.0;

fn effective_margin(margin: f64, num_charts: usize) -> f64 {
    let n = num_charts as f64;
    if n <= MARGIN_REF_CHARTS {
        return margin;
    }
    (margin * (MARGIN_REF_CHARTS / n).sqrt()).max(margin.min(MIN_MARGIN))
}

/// Pack `charts` into the smallest square found; returns `(side, placements)` in chart-local units.
pub(crate) fn pack_charts(charts: &[Chart], margin: f64, rule: PackRule) -> (f64, Vec<Placement>) {
    if charts.is_empty() {
        return (1.0, Vec::new());
    }
    let margin = effective_margin(margin, charts.len());
    let skyline = charts.len() > SKYLINE_MIN_CHARTS;

    // Deterministic sort orders, each with a binary search on the square side
    let mut order_area: Vec<usize> = (0..charts.len()).collect();
    order_area.sort_by(|&a, &b| {
        (charts[b].w * charts[b].h)
            .partial_cmp(&(charts[a].w * charts[a].h))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut order_max: Vec<usize> = (0..charts.len()).collect();
    order_max.sort_by(|&a, &b| {
        charts[b]
            .w
            .max(charts[b].h)
            .partial_cmp(&charts[a].w.max(charts[a].h))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut order_perim: Vec<usize> = (0..charts.len()).collect();
    order_perim.sort_by(|&a, &b| {
        (charts[b].w + charts[b].h)
            .partial_cmp(&(charts[a].w + charts[a].h))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut order_height: Vec<usize> = (0..charts.len()).collect();
    order_height.sort_by(|&a, &b| {
        charts[b]
            .h
            .partial_cmp(&charts[a].h)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let total_box_area: f64 = charts.iter().map(|c| c.w * c.h).sum();
    let max_dim = charts.iter().map(|c| c.w.max(c.h)).fold(1e-5_f64, f64::max);

    let pack = |order: &[usize], side: f64| -> Option<Vec<Placement>> {
        if skyline {
            pack_skyline(charts, order, side, margin)
        } else {
            pack_maxrects(charts, order, side, margin, rule)
        }
    };
    // MaxRects: all 4 orders, 14 bisection steps (unchanged). Skyline: the two orders that suit it
    // (height first, then area) and 10 steps, which still resolves the side to ~0.02%.
    let orders: Vec<&[usize]> = if skyline {
        vec![&order_height, &order_area]
    } else {
        vec![&order_area, &order_max, &order_perim, &order_height]
    };
    let steps = if skyline { 10 } else { 14 };

    let mut best_side = f64::INFINITY;
    let mut best_placements: Vec<Placement> = Vec::new();

    for order in orders {
        let mut side = (total_box_area.sqrt() * 1.02).max(max_dim / (1.0 - 2.0 * margin).max(0.5));
        while pack(order, side).is_none() {
            side *= 1.18;
        }
        let mut lo = (side / 1.18).max(max_dim);
        let mut hi = side;
        for _ in 0..steps {
            let mid = 0.5 * (lo + hi);
            if pack(order, mid).is_some() {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        if hi < best_side {
            if let Some(pl) = pack(order, hi) {
                best_side = hi;
                best_placements = pl;
            }
        }
    }
    (best_side, best_placements)
}

/// Skyline bottom-left packer with 90° rotation: same cell model as `pack_maxrects` (each chart takes
/// `(w + pad) x (h + pad)` inside `[pad, side]^2`), but its state is one height-map segment list whose
/// length stays about one atlas row of charts, so a pack is ~O(charts * row) instead of growing with
/// every free rectangle MaxRects keeps.
fn pack_skyline(
    charts: &[Chart],
    order: &[usize],
    side: f64,
    margin: f64,
) -> Option<Vec<Placement>> {
    #[derive(Clone, Copy)]
    struct Seg {
        x: f64,
        y: f64,
        w: f64,
    }
    const EPS: f64 = 1e-9;
    let pad = margin * side;
    if side <= 2.0 * pad + 1e-6 {
        return None;
    }
    let mut sky = vec![Seg {
        x: pad,
        y: pad,
        w: side - pad,
    }];
    let mut placements = vec![
        Placement {
            x: 0.0,
            y: 0.0,
            rotated: false
        };
        charts.len()
    ];
    // Waste map: gaps left under the skyline when a cell rests on uneven segments. Later (smaller)
    // charts are tried here first, guillotine-split. Gaps narrower than the smallest cell are dropped.
    let mut waste: Vec<Rect> = Vec::new();
    let min_cell = order
        .iter()
        .map(|&ci| charts[ci].w.min(charts[ci].h))
        .fold(f64::INFINITY, f64::min)
        + pad;
    let add_waste = |waste: &mut Vec<Rect>, r: Rect| {
        if r.w + EPS >= min_cell && r.h + EPS >= min_cell {
            let a = r.w * r.h;
            let at = waste.partition_point(|q| q.w * q.h <= a);
            waste.insert(at, r);
        }
    };

    // Lowest y at which a `rw`-wide cell starting at segment `i` rests, or None if it overruns the
    // side or cannot rest below `y_cap` (the walk stops as soon as it would not beat the best so far).
    let rest_y = |sky: &[Seg], i: usize, rw: f64, y_cap: f64| -> Option<f64> {
        let x0 = sky[i].x;
        let mut y = 0.0_f64;
        let mut j = i;
        while j < sky.len() && sky[j].x < x0 + rw - EPS {
            y = y.max(sky[j].y);
            if y > y_cap {
                return None;
            }
            j += 1;
        }
        Some(y)
    };

    for &ci in order {
        let ch = &charts[ci];
        let orients = [
            (false, ch.w + pad, ch.h + pad),
            (true, ch.h + pad, ch.w + pad),
        ];

        // 1) Best-area-fit into a waste rect. `waste` is sorted by area, so start at the first rect
        //    with enough area; the first one whose sides also fit has the least leftover area.
        let cell_area = orients[0].1 * orients[0].2;
        let start = waste.partition_point(|r| r.w * r.h < cell_area - EPS);
        let mut hit: Option<(usize, bool, f64, f64)> = None;
        'scan: for (wi, wr) in waste.iter().enumerate().skip(start) {
            for &(rot, rw, rh) in &orients {
                if rw <= wr.w + EPS && rh <= wr.h + EPS {
                    hit = Some((wi, rot, rw, rh));
                    break 'scan;
                }
            }
        }
        if let Some((wi, rotated, rw, rh)) = hit {
            let wr = waste.remove(wi);
            placements[ci] = Placement {
                x: wr.x,
                y: wr.y,
                rotated,
            };
            // Split along the shorter leftover axis.
            let (right, top) = if wr.w - rw < wr.h - rh {
                (
                    Rect {
                        x: wr.x + rw,
                        y: wr.y,
                        w: wr.w - rw,
                        h: rh,
                    },
                    Rect {
                        x: wr.x,
                        y: wr.y + rh,
                        w: wr.w,
                        h: wr.h - rh,
                    },
                )
            } else {
                (
                    Rect {
                        x: wr.x + rw,
                        y: wr.y,
                        w: wr.w - rw,
                        h: wr.h,
                    },
                    Rect {
                        x: wr.x,
                        y: wr.y + rh,
                        w: rw,
                        h: wr.h - rh,
                    },
                )
            };
            for r in [right, top] {
                add_waste(&mut waste, r);
            }
            continue;
        }

        // 2) Skyline bottom-left: lowest top edge, then leftmost.
        // (top, x, segment, rotated, cell w, cell h)
        let mut best: Option<(f64, f64, usize, bool, f64, f64)> = None;
        for &(rot, rw, rh) in &orients {
            for i in 0..sky.len() {
                if sky[i].x + rw > side + EPS {
                    break;
                }
                // A cell resting at y has its top at y + rh: it must stay inside the side and beat
                // (or tie, further left) the best top found so far.
                let cap = best.map_or(side, |(bt, ..)| bt.min(side) + EPS) - rh;
                if sky[i].y > cap {
                    continue;
                }
                let Some(y) = rest_y(&sky, i, rw, cap) else {
                    continue;
                };
                let top = y + rh;
                let better = match best {
                    None => top <= side + EPS,
                    Some((bt, bx, ..)) => top < bt - EPS || (top <= bt + EPS && sky[i].x < bx),
                };
                if better {
                    best = Some((top, sky[i].x, i, rot, rw, rh));
                }
            }
        }
        let (top, x, i, rotated, rw, rh) = best?;
        let y = top - rh;
        placements[ci] = Placement { x, y, rotated };

        // Raise the skyline over [x, x + rw): drop covered segments (their gaps below `y` go to the
        // waste map), trim the one it partly covers.
        let x1 = x + rw;
        let mut j = i;
        while j < sky.len() && sky[j].x < x1 - EPS {
            let s = sky[j];
            let gx0 = s.x.max(x);
            let gx1 = (s.x + s.w).min(x1);
            let g = Rect {
                x: gx0,
                y: s.y,
                w: gx1 - gx0,
                h: y - s.y,
            };
            add_waste(&mut waste, g);
            if s.x + s.w <= x1 + EPS {
                j += 1;
            } else {
                break;
            }
        }
        if j < sky.len() && sky[j].x < x1 {
            let s = sky[j];
            sky[j] = Seg {
                x: x1,
                y: s.y,
                w: s.x + s.w - x1,
            };
        }
        sky.splice(i..j, std::iter::once(Seg { x, y: top, w: rw }));
        // Merge equal-height neighbours so the list stays short.
        let lo = i.saturating_sub(1);
        let hi = (i + 2).min(sky.len());
        let mut k = lo;
        let mut end = hi;
        while k + 1 < end {
            if (sky[k].y - sky[k + 1].y).abs() <= EPS {
                sky[k].w = sky[k + 1].x + sky[k + 1].w - sky[k].x;
                sky.remove(k + 1);
                end -= 1;
            } else {
                k += 1;
            }
        }
    }
    Some(placements)
}

/// Align `raw_uvs` to its exact minimum-area 2D OBB (oriented so `w >= h`) and compute UV area.
pub(crate) fn build_obb_chart(tris: Vec<usize>, mut raw_uvs: Vec<[Vec2; 3]>) -> Chart {
    let mut all_pts: Vec<Vec2> = Vec::with_capacity(raw_uvs.len() * 3);
    let mut uv_area = 0.0_f64;
    for uvs in &raw_uvs {
        all_pts.push(uvs[0]);
        all_pts.push(uvs[1]);
        all_pts.push(uvs[2]);
        uv_area += 0.5
            * ((uvs[1].x - uvs[0].x) * (uvs[2].y - uvs[0].y)
                - (uvs[1].y - uvs[0].y) * (uvs[2].x - uvs[0].x))
                .abs();
    }

    let hull = convex_hull_2d(&all_pts);
    let mut best_angle = 0.0_f64;
    let mut best_area = f64::INFINITY;
    let mut best_bounds = (0.0_f64, 0.0_f64, 1e-5_f64, 1e-5_f64);

    let test_angles = if hull.len() >= 2 {
        let mut angs = Vec::with_capacity(hull.len() + 1);
        angs.push(0.0);
        for i in 0..hull.len() {
            let a = hull[i];
            let b = hull[(i + 1) % hull.len()];
            let dx = b.x - a.x;
            let dy = b.y - a.y;
            if dx * dx + dy * dy > 1e-12 {
                angs.push(-dy.atan2(dx));
            }
        }
        angs
    } else {
        vec![0.0]
    };

    let sample_pts = if hull.len() >= 3 { &hull } else { &all_pts };
    for ang in test_angles {
        let (s, c) = ang.sin_cos();
        let mut min_u = f64::INFINITY;
        let mut max_u = f64::NEG_INFINITY;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for &p in sample_pts {
            let ru = p.x * c - p.y * s;
            let rv = p.x * s + p.y * c;
            min_u = min_u.min(ru);
            max_u = max_u.max(ru);
            min_v = min_v.min(rv);
            max_v = max_v.max(rv);
        }
        let w = (max_u - min_u).max(1e-5);
        let h = (max_v - min_v).max(1e-5);
        let area = w * h;
        if area < best_area {
            best_area = area;
            best_angle = ang;
            best_bounds = (min_u, min_v, w, h);
        }
    }

    let (s, c) = best_angle.sin_cos();
    let (min_u, min_v, mut w, mut h) = best_bounds;
    let flip_wh = h > w;
    if flip_wh {
        std::mem::swap(&mut w, &mut h);
    }
    for tri_uv in &mut raw_uvs {
        for uv in tri_uv.iter_mut() {
            let ru = uv.x * c - uv.y * s - min_u;
            let rv = uv.x * s + uv.y * c - min_v;
            *uv = if flip_wh {
                Vec2::new(rv, ru)
            } else {
                Vec2::new(ru, rv)
            };
        }
    }

    Chart {
        tris,
        local_uvs: raw_uvs,
        w,
        h,
        uv_area,
    }
}

/// Recursively split low-fill hollow, L-shaped, U-shaped, or crescent UV charts along OBB axes
/// whenever splitting slashes combined OBB area by >= 14% (preserving exact scale & fold-freedom!).
fn split_low_fill_chart(ch: Chart, fill_thresh: f64, depth: usize, out: &mut Vec<Chart>) {
    let obb_area = (ch.w * ch.h).max(1e-10);
    let fill = ch.uv_area / obb_area;
    if depth == 0 || ch.tris.len() < 4 || fill >= fill_thresh {
        out.push(ch);
        return;
    }

    // Probe candidate splits along U (long axis) and V (short axis)
    let mut best_area = obb_area * 0.86;
    let mut best_pair: Option<(Chart, Chart)> = None;

    for &(axis_v, frac) in &[(false, 0.35), (false, 0.50), (false, 0.65), (true, 0.50)] {
        let cut = if axis_v { ch.h * frac } else { ch.w * frac };
        let mut lt = Vec::new();
        let mut lu = Vec::new();
        let mut rt = Vec::new();
        let mut ru = Vec::new();
        for (&ti, &uvs) in ch.tris.iter().zip(ch.local_uvs.iter()) {
            let c = if axis_v {
                (uvs[0].y + uvs[1].y + uvs[2].y) / 3.0
            } else {
                (uvs[0].x + uvs[1].x + uvs[2].x) / 3.0
            };
            if c <= cut {
                lt.push(ti);
                lu.push(uvs);
            } else {
                rt.push(ti);
                ru.push(uvs);
            }
        }
        if lt.len() < 2 || rt.len() < 2 {
            continue;
        }
        let lc = build_obb_chart(lt, lu);
        let rc = build_obb_chart(rt, ru);
        let comb = lc.w * lc.h + rc.w * rc.h;
        if comb < best_area {
            best_area = comb;
            best_pair = Some((lc, rc));
        }
    }

    if let Some((lc, rc)) = best_pair {
        split_low_fill_chart(lc, fill_thresh, depth - 1, out);
        split_low_fill_chart(rc, fill_thresh, depth - 1, out);
    } else {
        out.push(ch);
    }
}

/// MaxRects bin packer supporting BSSF, BAF, BLSF, and Contact/Bottom-Left placement with 90° rotation.
fn pack_maxrects(
    charts: &[Chart],
    order: &[usize],
    side: f64,
    margin: f64,
    rule: PackRule,
) -> Option<Vec<Placement>> {
    let pad = margin * side;
    if side <= 2.0 * pad + 1e-6 {
        return None;
    }
    let mut free = vec![Rect {
        x: pad,
        y: pad,
        w: side - pad,
        h: side - pad,
    }];
    let mut placements = vec![
        Placement {
            x: 0.0,
            y: 0.0,
            rotated: false
        };
        charts.len()
    ];

    let score_fit = |fr: Rect, rw: f64, rh: f64| -> (f64, f64) {
        let lh = (fr.w - rw).abs();
        let lv = (fr.h - rh).abs();
        match rule {
            PackRule::Bssf => (lh.min(lv), lh.max(lv)),
            PackRule::Baf => (fr.w * fr.h - rw * rh, lh.min(lv)),
            PackRule::Blsf => (lh.max(lv), lh.min(lv)),
            PackRule::ContactBl => (fr.y + rh, fr.x),
        }
    };

    for &ci in order {
        let ch = &charts[ci];
        let rw = ch.w + pad;
        let rh = ch.h + pad;

        let mut best_score = (f64::INFINITY, f64::INFINITY);
        let mut best_rect: Option<(Rect, bool)> = None;

        for &fr in &free {
            if rw <= fr.w + 1e-9 && rh <= fr.h + 1e-9 {
                let sc = score_fit(fr, rw, rh);
                if sc < best_score {
                    best_score = sc;
                    best_rect = Some((
                        Rect {
                            x: fr.x,
                            y: fr.y,
                            w: rw,
                            h: rh,
                        },
                        false,
                    ));
                }
            }
            if rh <= fr.w + 1e-9 && rw <= fr.h + 1e-9 {
                let sc = score_fit(fr, rh, rw);
                if sc < best_score {
                    best_score = sc;
                    best_rect = Some((
                        Rect {
                            x: fr.x,
                            y: fr.y,
                            w: rh,
                            h: rw,
                        },
                        true,
                    ));
                }
            }
        }

        let (placed, rotated) = best_rect?;
        let content_w = if rotated { ch.h } else { ch.w };
        let content_h = if rotated { ch.w } else { ch.h };
        if placed.x + content_w > side - pad * 0.5 + 1e-7
            || placed.y + content_h > side - pad * 0.5 + 1e-7
        {
            return None;
        }
        placements[ci] = Placement {
            x: placed.x,
            y: placed.y,
            rotated,
        };

        // `is_new` marks rects split off this step. Rects kept untouched from the previous step were
        // pruned against each other already (survivors are pairwise non-containing), so only pairs that
        // involve a new rect can drop anything: same result as the all-pairs prune, O(free * new).
        let mut next_free = Vec::with_capacity(free.len() + 4);
        let mut is_new: Vec<bool> = Vec::with_capacity(free.len() + 4);
        let mut new_idx: Vec<usize> = Vec::new();
        for fr in &free {
            if !rects_intersect(*fr, placed) {
                next_free.push(*fr);
                is_new.push(false);
                continue;
            }
            let start = next_free.len();
            if placed.x > fr.x + 1e-9 && placed.x < fr.x + fr.w {
                next_free.push(Rect {
                    x: fr.x,
                    y: fr.y,
                    w: placed.x - fr.x,
                    h: fr.h,
                });
            }
            if placed.x + placed.w < fr.x + fr.w - 1e-9 {
                let nx = placed.x + placed.w;
                next_free.push(Rect {
                    x: nx,
                    y: fr.y,
                    w: fr.x + fr.w - nx,
                    h: fr.h,
                });
            }
            if placed.y > fr.y + 1e-9 && placed.y < fr.y + fr.h {
                next_free.push(Rect {
                    x: fr.x,
                    y: fr.y,
                    w: fr.w,
                    h: placed.y - fr.y,
                });
            }
            if placed.y + placed.h < fr.y + fr.h - 1e-9 {
                let ny = placed.y + placed.h;
                next_free.push(Rect {
                    x: fr.x,
                    y: ny,
                    w: fr.w,
                    h: fr.y + fr.h - ny,
                });
            }
            for k in start..next_free.len() {
                is_new.push(true);
                new_idx.push(k);
            }
        }

        free.clear();
        for i in 0..next_free.len() {
            let a = next_free[i];
            if a.w <= 1e-7 || a.h <= 1e-7 {
                continue;
            }
            let candidates: &mut dyn Iterator<Item = usize> = if is_new[i] {
                &mut (0..next_free.len())
            } else {
                &mut new_idx.iter().copied()
            };
            let mut contained = false;
            for j in candidates {
                if i != j && rect_contains(next_free[j], a) {
                    if !rect_contains(a, next_free[j]) || j < i {
                        contained = true;
                        break;
                    }
                }
            }
            if !contained {
                free.push(a);
            }
        }
    }

    Some(placements)
}

fn rects_intersect(a: Rect, b: Rect) -> bool {
    a.x < b.x + b.w - 1e-9
        && a.x + a.w > b.x + 1e-9
        && a.y < b.y + b.h - 1e-9
        && a.y + a.h > b.y + 1e-9
}

fn rect_contains(outer: Rect, inner: Rect) -> bool {
    outer.x <= inner.x + 1e-9
        && outer.y <= inner.y + 1e-9
        && outer.x + outer.w >= inner.x + inner.w - 1e-9
        && outer.y + outer.h >= inner.y + inner.h - 1e-9
}

/// Andrew's monotone chain 2D convex hull for exact minimum-area OBB alignment.
fn convex_hull_2d(points: &[Vec2]) -> Vec<Vec2> {
    if points.len() <= 3 {
        return points.to_vec();
    }
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| {
        a.x.partial_cmp(&b.x)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.y.partial_cmp(&b.y).unwrap_or(std::cmp::Ordering::Equal))
    });
    let cross = |o: Vec2, a: Vec2, b: Vec2| (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);

    let mut lower = Vec::with_capacity(pts.len());
    for p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], *p) <= 1e-12
        {
            lower.pop();
        }
        lower.push(*p);
    }
    let mut upper = Vec::with_capacity(pts.len());
    for p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], *p) <= 1e-12
        {
            upper.pop();
        }
        upper.push(*p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

pub(crate) struct CgScratch {
    r: Vec<f64>,
    p: Vec<f64>,
    ap: Vec<f64>,
}

impl CgScratch {
    pub(crate) fn new(n: usize) -> Self {
        CgScratch {
            r: vec![0.0; n],
            p: vec![0.0; n],
            ap: vec![0.0; n],
        }
    }
}

/// Conjugate gradient for a symmetric positive semi-definite operator, warm-started from `x`.
/// The ARAP Laplacian is singular only along constant fields, and its right-hand sides sum to zero,
/// so the system is consistent and CG converges without pinning a vertex.
pub(crate) fn conjugate_gradient(
    apply: &impl Fn(&[f64], &mut [f64]),
    b: &[f64],
    x: &mut [f64],
    max_iter: usize,
    rel_tol: f64,
    s: &mut CgScratch,
) {
    let n = x.len();
    apply(x, &mut s.ap);
    for i in 0..n {
        s.r[i] = b[i] - s.ap[i];
    }
    s.p.copy_from_slice(&s.r);
    let b_norm = b.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
    let mut rr: f64 = s.r.iter().map(|v| v * v).sum();
    for _ in 0..max_iter {
        if rr.sqrt() <= rel_tol * b_norm {
            break;
        }
        apply(&s.p, &mut s.ap);
        let pap: f64 = s.p.iter().zip(&s.ap).map(|(a, b)| a * b).sum();
        if pap <= 1e-300 {
            break;
        }
        let alpha = rr / pap;
        for i in 0..n {
            x[i] += alpha * s.p[i];
            s.r[i] -= alpha * s.ap[i];
        }
        let rr_new: f64 = s.r.iter().map(|v| v * v).sum();
        let beta = rr_new / rr;
        rr = rr_new;
        for i in 0..n {
            s.p[i] = s.r[i] + beta * s.p[i];
        }
    }
}

/// Fold-safe local-global 2D ARAP (As-Rigid-As-Possible) isometric relaxation for curved UV charts:
/// per-triangle closest rotations, then a conjugate-gradient solve of the cotangent Laplacian system.
fn relax_chart_arap(mesh: &Mesh, c_tris: &[usize], raw_uvs: &mut [[Vec2; 3]], iters: usize) {
    let mut v_to_local: HashMap<usize, usize> = HashMap::with_capacity(c_tris.len() * 2);
    let mut u_pos: Vec<Vec2> = Vec::new();
    let mut local_tris: Vec<[usize; 3]> = Vec::with_capacity(c_tris.len());
    let mut iso_tris: Vec<[Vec2; 3]> = Vec::with_capacity(c_tris.len());
    let mut weights: Vec<f64> = Vec::with_capacity(c_tris.len());

    let signed_area2 = |a: Vec2, b: Vec2, c: Vec2| -> f64 {
        (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
    };

    let mut init_sign = 0.0_f64;
    for uvs in raw_uvs.iter() {
        init_sign += signed_area2(uvs[0], uvs[1], uvs[2]);
    }
    if init_sign.abs() < 1e-12 {
        return;
    }
    let flip_iso = init_sign < 0.0;

    for (idx, &ti) in c_tris.iter().enumerate() {
        let t = mesh.tris[ti];
        let mut lt = [0usize; 3];
        for k in 0..3 {
            let lv = *v_to_local.entry(t[k]).or_insert_with(|| {
                let id = u_pos.len();
                u_pos.push(raw_uvs[idx][k]);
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

    // Barycentric gradients of each triangle in its isometric frame: grad(f) = sum_k f_k * g[k].
    // The ARAP energy sum_t A_t |J_t - R_t|^2 then has the (PSD) cotangent Laplacian as its Hessian,
    // which is applied matrix-free in the conjugate-gradient global step below.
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
        // Local step: closest rotation to each triangle's Jacobian; accumulate the global right-hand side.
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
        // Global step: L x = b for both coordinates, warm-started from the current layout.
        let mut nx = xs.clone();
        let mut ny = ys.clone();
        conjugate_gradient(&apply_l, &bx, &mut nx, 40, 1e-7, &mut scratch);
        conjugate_gradient(&apply_l, &by, &mut ny, 40, 1e-7, &mut scratch);

        // Fold-safe acceptance: back off toward the current layout until no new triangle flips and
        // the energy does not rise.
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
        for v in 0..nv {
            xs[v] = u_pos[v].x;
            ys[v] = u_pos[v].y;
        }
    }

    for (i, &lt) in local_tris.iter().enumerate() {
        raw_uvs[i] = [u_pos[lt[0]], u_pos[lt[1]], u_pos[lt[2]]];
    }
}

#[cfg(test)]
mod pack_tests {
    use super::*;

    /// Deterministic charts with log-uniform sizes in `[1e-3, 1e-1]`, `w >= h` like `build_obb_chart`.
    fn random_charts(n: usize, seed: u64) -> Vec<Chart> {
        let mut s = seed;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        (0..n)
            .map(|_| {
                let a = 1e-3 * 100f64.powf(next());
                let b = 1e-3 * 100f64.powf(next());
                let (w, h) = (a.max(b), a.min(b));
                Chart {
                    tris: Vec::new(),
                    local_uvs: Vec::new(),
                    w,
                    h,
                    uv_area: 0.5 * w * h,
                }
            })
            .collect()
    }

    /// Every chart lies inside the atlas, and no two charts come closer than the effective gutter.
    fn assert_valid_packing(charts: &[Chart], margin: f64, side: f64, pl: &[Placement]) {
        assert_eq!(pl.len(), charts.len());
        let pad = effective_margin(margin, charts.len()) * side;
        let tol = 1e-7 * side;
        let mut boxes: Vec<(f64, f64, f64, f64)> = charts
            .iter()
            .zip(pl)
            .map(|(c, p)| {
                let (w, h) = if p.rotated { (c.h, c.w) } else { (c.w, c.h) };
                assert!(
                    p.x >= pad - tol && p.y >= pad - tol,
                    "chart starts inside the border gutter"
                );
                assert!(
                    p.x + w <= side + tol && p.y + h <= side + tol,
                    "chart leaves the atlas"
                );
                (p.x, p.y, p.x + w, p.y + h)
            })
            .collect();
        boxes.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        for i in 0..boxes.len() {
            let a = boxes[i];
            for b in &boxes[i + 1..] {
                if b.0 >= a.2 + pad - tol {
                    break;
                }
                let sep_x = b.0 >= a.2 + pad - tol || a.0 >= b.2 + pad - tol;
                let sep_y = b.1 >= a.3 + pad - tol || a.1 >= b.3 + pad - tol;
                assert!(
                    sep_x || sep_y,
                    "charts overlap or violate the gutter: {a:?} {b:?}"
                );
            }
        }
    }

    #[test]
    fn effective_margin_is_unchanged_for_few_charts() {
        assert_eq!(effective_margin(0.01, 1), 0.01);
        assert_eq!(effective_margin(0.01, MARGIN_REF_CHARTS as usize), 0.01);
        let m = effective_margin(0.01, 100_000);
        assert!(m < 0.01 && m >= MIN_MARGIN);
        // A margin already below the floor is never raised.
        assert_eq!(effective_margin(1e-5, 100_000), 1e-5);
    }

    #[test]
    fn maxrects_path_packs_without_overlap() {
        let charts = random_charts(300, 7);
        let (side, pl) = pack_charts(&charts, 0.01, PackRule::Bssf);
        assert_valid_packing(&charts, 0.01, side, &pl);
    }

    #[test]
    fn skyline_path_packs_dense_atlases_without_overlap() {
        // 12k charts: `charts * margin^2 > 1`, which a fixed 1% gutter could never pack.
        let charts = random_charts(12_000, 11);
        let (side, pl) = pack_charts(&charts, 0.01, PackRule::Bssf);
        assert_valid_packing(&charts, 0.01, side, &pl);
        let pad = effective_margin(0.01, charts.len()) * side;
        let cell_area: f64 = charts.iter().map(|c| (c.w + pad) * (c.h + pad)).sum();
        let eff = cell_area / (side * side);
        assert!(
            eff > 0.9,
            "skyline + waste map should pack padded cells densely, got {eff:.3}"
        );
    }
}
