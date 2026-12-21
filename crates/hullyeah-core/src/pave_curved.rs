//! Structured Pure-Quad Paving for Curved Analytic CAD Surfaces (`Cylinder`, `Cone`, `Sphere`, `Torus`):
//! - Closed `Sphere` -> 6-patch equiangular Cube-Sphere (`8` valence-3 corners, `S_l = 1.000`).
//! - Spherical Dome / Cap -> conformal stereographic Square-in-Circle O-Grid (`4` valence-3 corners, `S_l = 1.000`).
//! - Spherical Zone -> `M x K` slerp latitude-longitude band (`0` irregular vertices, `S_l = 1.000`).
//! - Closed `Torus` -> `M_major x M_minor` doubly-periodic quad grid (`0` irregular vertices, `S_l = 1.000`).
//! - Toroidal Fillet Ring & `arc_tube` Pipe Elbow -> `M x K` analytical sweep (`0` irregular vertices, `S_l = 1.000`).
//! - `Cylinder` & `Cone` -> `M x K` axial/slant bands, Mercator `1 -> 3` diamond saddle transitions,
//!   apex-exact valence-4 pointed cones, partial fillet Coons grids, and periodic `(R * theta, z)`
//!   grids with decoupled O-Grid cross-bore pockets for cross-drilled pipes.

use crate::math::Vec3;
use crate::mesh::{ortho_ref_dir, AnalyticSurface, Mesh, SurfaceRef};
use crate::parallel::fx_map;
use crate::pave::{
    dir_edge_u64, edge_key_u64, extract_patch_boundary_loops, pave_2d_pocket_all_quads,
    pave_disc_square_ogrid_2d, pave_single_hole_pocket_ogrid, signed_poly_area_2d,
    verify_2d_cap_quads, winslow_fair_2d,
};
use std::collections::HashMap;
use std::hash::BuildHasher;

const NONE: usize = usize::MAX;

#[inline]
fn wrap_pi(a: f64) -> f64 {
    let tau = std::f64::consts::TAU;
    (a + std::f64::consts::PI).rem_euclid(tau) - std::f64::consts::PI
}

/// Returns `true` iff segment `(p0, p1)` lies along an exact straight-line ruling (generator)
/// of `surf` (`Cylinder` axial line or `Cone` slant ray), so linear subdivision stays on `surf`.
pub(crate) fn is_straight_curved_ruling(
    surf: &AnalyticSurface,
    p0: Vec3,
    p1: Vec3,
    diag: f64,
) -> bool {
    let seg = p1 - p0;
    let len = seg.len();
    if len <= 1e-9 {
        return false;
    }
    let dir = seg / len;
    let base_tol = 1e-4 * diag.max(1e-6);
    match *surf {
        AnalyticSurface::Plane { .. } => true,
        AnalyticSurface::Cylinder { axis, radius, .. } => {
            // Allow chord-sagitta offset of discretized polygonal cylinders (`>= 12` facets: `R * (1 - cos(pi/12)) ~ 0.034 * R`)
            let cyl_tol = (0.045 * radius.abs()).max(base_tol);
            dir.dot(axis.norm()).abs() >= 0.9995
                && surf.signed_distance((p0 + p1) * 0.5).abs() <= cyl_tol
        }
        AnalyticSurface::Cone { base_radius, .. } => {
            let cone_tol = (0.045 * base_radius.abs()).max(base_tol);
            let d0 = surf.signed_distance(p0);
            let dm = surf.signed_distance((p0 + p1) * 0.5);
            let d1 = surf.signed_distance(p1);
            dm.abs() <= cone_tol && (dm - 0.5 * (d0 + d1)).abs() <= base_tol
        }
        AnalyticSurface::Sphere { .. } | AnalyticSurface::Torus { .. } => false,
    }
}

/// Propose synchronized axial/slant split counts on straight generator boundary edges of partial
/// `Cylinder` / `Cone` panels (e.g. `90°` vertical fillets on a beveled box).
pub(crate) fn suggest_curved_ruling_splits<H: BuildHasher>(
    verts: &[Vec3],
    tris: &[[usize; 3]],
    comp: &[usize],
    surf: &AnalyticSurface,
    diag: f64,
    curved_locked: &HashMap<u64, bool, H>,
    target_h: Option<f64>,
) -> Vec<(u64, usize)> {
    if !matches!(
        surf,
        AnalyticSurface::Cylinder { .. } | AnalyticSurface::Cone { .. }
    ) {
        return Vec::new();
    }
    let Some(loops) = extract_patch_boundary_loops(tris, comp) else {
        return Vec::new();
    };
    if !loops.iter().any(|lp| lp.len() >= 4) {
        return Vec::new();
    }
    let mut arc_chords = Vec::new();
    let mut rulings = Vec::new();
    for lp in &loops {
        if lp.len() < 3 {
            continue;
        }
        for i in 0..lp.len() {
            let u = lp[i];
            let v = lp[(i + 1) % lp.len()];
            let key = edge_key_u64(u, v);
            let len = (verts[v] - verts[u]).len();
            if curved_locked.contains_key(&key) {
                arc_chords.push(len);
            } else if is_straight_curved_ruling(surf, verts[u], verts[v], diag) {
                rulings.push((key, len));
            }
        }
    }
    if rulings.is_empty() {
        return Vec::new();
    }
    let h_arc = if arc_chords.is_empty() {
        diag / 18.0
    } else {
        arc_chords.sort_by(f64::total_cmp);
        arc_chords[arc_chords.len() / 2]
    };
    let h_target = target_h.unwrap_or_else(|| h_arc.max(diag / 18.0)).max(1e-6);
    rulings
        .into_iter()
        .map(|(key, len)| (key, (len / h_target).round().clamp(1.0, 64.0) as usize))
        .collect()
}

fn expand_edge<H: BuildHasher>(
    u: usize,
    v: usize,
    chains: &HashMap<u64, Vec<usize>, H>,
) -> Vec<usize> {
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
}

fn orient_quad_3d(verts: &[Vec3], q: [usize; 4], expected_n: Vec3) -> Option<[usize; 4]> {
    if q[0] == q[1]
        || q[1] == q[2]
        || q[2] == q[3]
        || q[3] == q[0]
        || q[0] == q[2]
        || q[1] == q[3]
    {
        return None;
    }
    let diag_cross = (verts[q[2]] - verts[q[0]]).cross(verts[q[3]] - verts[q[1]]);
    if diag_cross.len_sq() <= 1e-24 {
        return None;
    }
    let cand = if diag_cross.dot(expected_n) >= 0.0 {
        q
    } else {
        [q[0], q[3], q[2], q[1]]
    };
    // Both split triangles must align positively with `expected_n` (rejects folded/bow-tie quads)
    for tri in [[cand[0], cand[1], cand[2]], [cand[0], cand[2], cand[3]]] {
        let cr = (verts[tri[1]] - verts[tri[0]]).cross(verts[tri[2]] - verts[tri[0]]);
        let l = cr.len();
        if l <= 1e-13 || (cr / l).dot(expected_n) <= 0.02 {
            return None;
        }
    }
    Some(cand)
}

/// Verify that `quads` forms a manifold 2D-like quad sheet whose directed boundary half-edges
/// match `expected_sorted_bdy` 1-to-1 (or `empty` for closed spheres/tori).
fn verify_3d_quad_sheet_bdy(quads: &[[usize; 4]], expected_sorted_bdy: &[u64]) -> bool {
    if quads.is_empty() {
        return false;
    }
    let mut dir_hes = Vec::with_capacity(quads.len() * 4);
    let mut undir_cnt = fx_map::<u64, u32>(quads.len() * 2);
    for &q in quads {
        for s in 0..4 {
            let u = q[s];
            let v = q[(s + 1) & 3];
            if u == v {
                return false;
            }
            dir_hes.push(dir_edge_u64(u, v));
            *undir_cnt.entry(edge_key_u64(u, v)).or_insert(0) += 1;
        }
    }
    dir_hes.sort_unstable();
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

fn expected_expanded_bdy_hes_with_overrides<H: BuildHasher>(
    raw_loops: &[Vec<usize>],
    loop_overrides: &[Option<Vec<usize>>],
    edge_chain: &HashMap<u64, Vec<usize>, H>,
) -> (Vec<Vec<usize>>, Vec<u64>) {
    let mut exp_loops = Vec::with_capacity(raw_loops.len());
    let mut hes = Vec::new();
    for (li, lp) in raw_loops.iter().enumerate() {
        if let Some(Some(ov)) = loop_overrides.get(li) {
            for i in 0..ov.len() {
                hes.push(dir_edge_u64(ov[i], ov[(i + 1) % ov.len()]));
            }
            exp_loops.push(ov.clone());
            continue;
        }
        let mut exp = Vec::with_capacity(lp.len());
        for i in 0..lp.len() {
            let seg = expand_edge(lp[i], lp[(i + 1) % lp.len()], edge_chain);
            for w in seg.windows(2) {
                hes.push(dir_edge_u64(w[0], w[1]));
            }
            exp.extend_from_slice(&seg[..seg.len() - 1]);
        }
        exp_loops.push(exp);
    }
    hes.sort_unstable();
    (exp_loops, hes)
}

#[derive(Clone)]
struct SteinmetzSeam {
    patch_a: usize,
    loop_a: usize,
    patch_b: usize,
    loop_b: usize,
    branch_patch: usize,
    host_patch: usize,
    a_winds_pos: bool,
    active: bool,
    repl_a: Vec<usize>,
    repl_b: Vec<usize>,
}

/// Check if `lp` winds monotonically `±2*pi` around `(origin, axis)` while tolerating zero-delta
/// longitudinal CSG facet-crossing steps (`|d_theta| <= 1e-4`). Returns `Some(true)` for `+2*pi`
/// and `Some(false)` for `-2*pi`.
fn steinmetz_theta_winding(
    verts: &[Vec3],
    lp: &[usize],
    origin: Vec3,
    axis: Vec3,
    u_ax: Vec3,
    v_ax: Vec3,
) -> Option<bool> {
    if lp.len() < 6 {
        return None;
    }
    let mut ths = Vec::with_capacity(lp.len());
    for &vi in lp {
        let d = verts[vi] - origin;
        let rv = d - axis * d.dot(axis);
        if rv.len_sq() <= 1e-18 {
            return None;
        }
        ths.push(rv.dot(v_ax).atan2(rv.dot(u_ax)));
    }
    let mut pos_steps = 0usize;
    let mut neg_steps = 0usize;
    let mut sum = 0.0_f64;
    for i in 0..ths.len() {
        let d = wrap_pi(ths[(i + 1) % ths.len()] - ths[i]);
        if d > 1e-4 {
            pos_steps += 1;
        } else if d < -1e-4 {
            neg_steps += 1;
        }
        sum += d;
    }
    let tau = std::f64::consts::TAU;
    if (sum - tau).abs() < 0.28 && neg_steps == 0 && pos_steps >= 4 {
        Some(true)
    } else if (sum + tau).abs() < 0.28 && pos_steps == 0 && neg_steps >= 4 {
        Some(false)
    } else {
        None
    }
}

fn cyl_or_cone_frame(surf: AnalyticSurface) -> Option<(Vec3, Vec3, Vec3, Vec3)> {
    match surf {
        AnalyticSurface::Cylinder {
            origin,
            axis,
            ref_dir,
            ..
        }
        | AnalyticSurface::Cone {
            origin,
            axis,
            ref_dir,
            ..
        } => {
            let ax = axis.norm();
            let u = ortho_ref_dir(ax, Some(ref_dir));
            let v = ax.cross(u).norm();
            Some((origin, ax, u, v))
        }
        _ => None,
    }
}

fn mean_loop_branch_radius(verts: &[Vec3], lp: &[usize], origin: Vec3, axis: Vec3) -> f64 {
    if lp.is_empty() {
        return f64::INFINITY;
    }
    let sum: f64 = lp
        .iter()
        .map(|&vi| {
            let d = verts[vi] - origin;
            (d - axis * d.dot(axis)).len()
        })
        .sum();
    sum / (lp.len() as f64)
}

/// Estimate `(p_tight, p_max)` grid window perimeter for a hole loop `hlp` piercing a
/// `Cylinder`, `Cone`, `Sphere`/Dome, `Torus`/Elbow, or oblique `Plane` host patch.
fn estimate_host_window_perim_bounds<H: BuildHasher>(
    verts: &[Vec3],
    host_surf: AnalyticSurface,
    host_raw_loops: &[Vec<usize>],
    edge_chain: &HashMap<u64, Vec<usize>, H>,
    hlp: &[usize],
    diag: f64,
) -> Option<(usize, usize)> {
    match host_surf {
        AnalyticSurface::Plane { .. } => {
            let m_4k = ((hlp.len() + 2) / 4 * 4).clamp(16, 48);
            return Some((m_4k, 48));
        }
        AnalyticSurface::Sphere { center, radius, .. } => {
            if radius <= 1e-9 || hlp.len() < 6 {
                return None;
            }
            let loop_perim = |lp: &[usize]| -> (usize, f64) {
                let mut cnt = 0usize;
                let mut per = 0.0_f64;
                for i in 0..lp.len() {
                    let seg = expand_edge(lp[i], lp[(i + 1) % lp.len()], edge_chain);
                    for w in seg.windows(2) {
                        cnt += 1;
                        per += (verts[w[1]] - verts[w[0]]).len();
                    }
                }
                (cnt, per)
            };
            let (_, h_perim) = loop_perim(hlp);
            // If `host_raw_loops` is a 1-nozzle Dome (1 large outer dome equator + 1 smaller nozzle hole),
            // match the dome's outer ring count so the stereographic/zone O-grid has 0 irregular vertices!
            if host_raw_loops.len() == 2 {
                for rlp in host_raw_loops {
                    let (cnt, r_perim) = loop_perim(rlp);
                    if r_perim > 1.75 * h_perim && cnt >= 12 && cnt.is_multiple_of(2) {
                        return Some((cnt, cnt));
                    }
                }
            }
            // Punctured Cube-Sphere (`n = 10` default face grid): measure tangent-angle span of `hlp`
            let mut w_acc = Vec3::ZERO;
            for &vi in hlp {
                w_acc = w_acc + (verts[vi] - center).norm();
            }
            if w_acc.len_sq() <= 1e-18 {
                return None;
            }
            let nf = w_acc.norm();
            let uf = ortho_ref_dir(nf, None);
            let vf = nf.cross(uf).norm();
            let mut ua_min = f64::INFINITY;
            let mut ua_max = f64::NEG_INFINITY;
            let mut ub_min = f64::INFINITY;
            let mut ub_max = f64::NEG_INFINITY;
            for &vi in hlp {
                let w = (verts[vi] - center).norm();
                let wn = w.dot(nf);
                if wn <= 0.12 {
                    return None;
                }
                let aa = (w.dot(uf) / wn).atan();
                let ab = (w.dot(vf) / wn).atan();
                ua_min = ua_min.min(aa);
                ua_max = ua_max.max(aa);
                ub_min = ub_min.min(ab);
                ub_max = ub_max.max(ab);
            }
            let d_ang = std::f64::consts::FRAC_PI_2 / 10.0;
            let da = (((ua_max - ua_min) + 0.56 * d_ang) / d_ang).ceil() as usize;
            let db = (((ub_max - ub_min) + 0.56 * d_ang) / d_ang).ceil() as usize;
            let raw_sq = da.max(db).max(2);
            let even_sq = (raw_sq + (raw_sq & 1)).clamp(4, 8);
            return Some((4 * even_sq, 32));
        }
        AnalyticSurface::Torus {
            center,
            axis,
            ref_dir,
            major_radius,
            minor_radius,
        } => {
            if major_radius <= 1e-9 || minor_radius <= 1e-9 || hlp.len() < 6 {
                return None;
            }
            let ax = axis.norm();
            let u_t = ortho_ref_dir(ax, Some(ref_dir));
            let v_t = ax.cross(u_t).norm();
            let tor_ang = |p: Vec3| -> (f64, f64) {
                let d = p - center;
                let z = d.dot(ax);
                let rv = d - ax * z;
                (rv.dot(v_t).atan2(rv.dot(u_t)), z.atan2(rv.len() - major_radius))
            };
            let mut cst = 0.0_f64;
            let mut snt = 0.0_f64;
            let mut csp = 0.0_f64;
            let mut snp = 0.0_f64;
            for &vi in hlp {
                let (th, ph) = tor_ang(verts[vi]);
                cst += th.cos();
                snt += th.sin();
                csp += ph.cos();
                snp += ph.sin();
            }
            let th_c = snt.atan2(cst);
            let ph_c = snp.atan2(csp);
            let mut t_lo = f64::INFINITY;
            let mut t_hi = f64::NEG_INFINITY;
            let mut p_lo = f64::INFINITY;
            let mut p_hi = f64::NEG_INFINITY;
            for &vi in hlp {
                let (th, ph) = tor_ang(verts[vi]);
                let dt = wrap_pi(th - th_c);
                let dp = wrap_pi(ph - ph_c);
                t_lo = t_lo.min(dt);
                t_hi = t_hi.max(dt);
                p_lo = p_lo.min(dp);
                p_hi = p_hi.max(dp);
            }
            // Detect pipe-elbow minor end ring count if present, else closed torus `m_min = 24`
            let tau = std::f64::consts::TAU;
            let mut m_min = 24usize;
            for rlp in host_raw_loops {
                let mut wp = 0.0_f64;
                let mut exp_cnt = 0usize;
                for i in 0..rlp.len() {
                    let seg = expand_edge(rlp[i], rlp[(i + 1) % rlp.len()], edge_chain);
                    exp_cnt += seg.len() - 1;
                    let (_, p0) = tor_ang(verts[rlp[i]]);
                    let (_, p1) = tor_ang(verts[rlp[(i + 1) % rlp.len()]]);
                    wp += wrap_pi(p1 - p0);
                }
                if (wp.abs() - tau).abs() < 0.6 && exp_cnt >= 12 {
                    m_min = exp_cnt;
                    break;
                }
            }
            let dph_col = tau / (m_min as f64);
            let dth_row = (minor_radius * dph_col / major_radius).max(tau / 64.0);
            let dc = (((p_hi - p_lo) + 0.56 * dph_col) / dph_col).ceil() as usize;
            let dr = (((t_hi - t_lo) + 0.56 * dth_row) / dth_row).ceil() as usize;
            let raw_sq = dc.max(dr).max(2);
            let even_sq = (raw_sq + (raw_sq & 1)).clamp(4, 8);
            return Some((4 * even_sq, 32));
        }
        AnalyticSurface::Cylinder { .. } | AnalyticSurface::Cone { .. } => {}
    }

    let (origin, axis, u_ax, v_ax) = cyl_or_cone_frame(host_surf)?;
    let radius_at_z = |z: f64| -> f64 {
        match host_surf {
            AnalyticSurface::Cylinder { radius, .. } => radius,
            AnalyticSurface::Cone {
                base_radius,
                semi_angle,
                ..
            } => (base_radius + z * semi_angle.tan()).max(0.0),
            _ => 0.0,
        }
    };
    let mut end_rings: Vec<(f64, usize)> = Vec::new();
    let mut n_holes = 0usize;
    for rlp in host_raw_loops {
        let mut exp_len = 0usize;
        for i in 0..rlp.len() {
            exp_len += expand_edge(rlp[i], rlp[(i + 1) % rlp.len()], edge_chain).len() - 1;
        }
        if orient_loop_positive_theta(verts, rlp, origin, axis, u_ax, v_ax).is_some() {
            let zm = rlp
                .iter()
                .map(|&vi| (verts[vi] - origin).dot(axis))
                .sum::<f64>()
                / (rlp.len() as f64);
            end_rings.push((zm, exp_len));
        } else {
            n_holes += 1;
        }
    }
    if end_rings.len() != 2 || end_rings[0].1 != end_rings[1].1 || end_rings[0].1 < 12 {
        return None;
    }
    end_rings.sort_by(|a, b| a.0.total_cmp(&b.0));
    let z_bot = end_rings[0].0;
    let z_top = end_rings[1].0;
    let m_host = end_rings[0].1;
    let dz_span = z_top - z_bot;
    if dz_span <= 1e-5 * diag {
        return None;
    }
    let tau = std::f64::consts::TAU;
    let r_mid = 0.5 * (radius_at_z(z_bot) + radius_at_z(z_top));
    let h_circ = tau * r_mid / (m_host as f64);
    let kz_raw = (dz_span / h_circ.max(diag / 24.0)).round().clamp(4.0, 40.0) as usize;
    let kz = (kz_raw + (kz_raw & 1)).clamp(4, 40);
    let dth_col = tau / (m_host as f64);
    let dz_row = dz_span / (kz as f64);

    let mut cs = 0.0_f64;
    let mut sn = 0.0_f64;
    for &vi in hlp {
        let d = verts[vi] - origin;
        let rv = d - axis * d.dot(axis);
        let th = rv.dot(v_ax).atan2(rv.dot(u_ax));
        cs += th.cos();
        sn += th.sin();
    }
    let th_c = sn.atan2(cs);
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut hz_min = f64::INFINITY;
    let mut hz_max = f64::NEG_INFINITY;
    for &vi in hlp {
        let d = verts[vi] - origin;
        let z = d.dot(axis);
        let rv = d - axis * z;
        let dth = wrap_pi(rv.dot(v_ax).atan2(rv.dot(u_ax)) - th_c);
        u_min = u_min.min(dth);
        u_max = u_max.max(dth);
        hz_min = hz_min.min(z);
        hz_max = hz_max.max(z);
    }
    let dc_tight = (((u_max - u_min) + 0.56 * dth_col) / dth_col).ceil() as usize;
    let dr_tight = (((hz_max - hz_min) + 0.56 * dz_row) / dz_row).ceil() as usize;
    let max_dc_share = if n_holes >= 2 {
        (m_host / n_holes).saturating_sub(2).max(dc_tight)
    } else {
        (m_host - 4).max(dc_tight)
    };
    let max_dr_share = kz.saturating_sub(2).max(dr_tight);
    let raw_sq = dc_tight.max(dr_tight).max(2);
    // Prefer an EVEN square window side (`2k x 2k` -> `m_target = 8k`) when room permits so
    // the window centers with exact bilateral symmetry on even-column cylinders/cones!
    let even_sq = raw_sq + (raw_sq & 1);
    let max_sq = max_dc_share.min(max_dr_share);
    let p_tight = if even_sq <= max_sq {
        4 * even_sq
    } else if raw_sq <= max_sq {
        4 * raw_sq
    } else {
        2 * (dc_tight.max(2) + dr_tight.max(2))
    };
    let p_max = 2 * (max_dc_share + max_dr_share);
    Some((p_tight, p_max))
}

/// Sample `m_target` exact 3D points along the Steinmetz intersection curve `host_surf ∩ branch_surf`
/// in strictly increasing `+theta` order around `branch_surf` (`th_k = th_start + 2*pi*k / m_target`).
fn sample_exact_steinmetz_ring(
    verts: &[Vec3],
    raw_lp: &[usize],
    branch_surf: AnalyticSurface,
    host_surf: AnalyticSurface,
    m_target: usize,
    th_start: f64,
    diag: f64,
) -> Option<Vec<Vec3>> {
    let (origin_b, axis_b, u_b, v_b) = cyl_or_cone_frame(branch_surf)?;
    let tau = std::f64::consts::TAU;

    let mut samples_tz: Vec<(f64, f64, f64)> = Vec::with_capacity(raw_lp.len());
    for &vi in raw_lp {
        let d = verts[vi] - origin_b;
        let z = d.dot(axis_b);
        let rv = d - axis_b * z;
        let r = rv.len();
        if r <= 1e-12 {
            return None;
        }
        let th = rv.dot(v_b).atan2(rv.dot(u_b));
        samples_tz.push((th, z, r));
    }
    samples_tz.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Collapse near-identical CSG facet-crossing azimuths
    let mut clean_tz: Vec<(f64, f64)> = Vec::with_capacity(samples_tz.len());
    let mut r_mean = 0.0_f64;
    for &(th, z, r) in &samples_tz {
        r_mean += r;
        if let Some(last) = clean_tz.last_mut() {
            if (th - last.0).abs() < 1e-4 {
                last.1 = 0.5 * (last.1 + z);
                continue;
            }
        }
        clean_tz.push((th, z));
    }
    if clean_tz.len() < 4 {
        return None;
    }
    r_mean /= samples_tz.len() as f64;

    let eval_branch_and_deriv = |th: f64, z: f64| -> (Vec3, Vec3) {
        let er = u_b * th.cos() + v_b * th.sin();
        match branch_surf {
            AnalyticSurface::Cylinder { radius, .. } => (origin_b + axis_b * z + er * radius, axis_b),
            AnalyticSurface::Cone {
                base_radius,
                semi_angle,
                ..
            } => {
                let tan_a = semi_angle.tan();
                let r = (base_radius + z * tan_a).max(0.0);
                (origin_b + axis_b * z + er * r, axis_b + er * tan_a)
            }
            _ => (origin_b + axis_b * z, axis_b),
        }
    };

    let n_c = clean_tz.len();
    let max_drift = (0.45 * r_mean).max(0.05 * diag);
    let surf_tol = 1e-5 * diag.max(1e-6);
    let mut out_pts = Vec::with_capacity(m_target);

    for k in 0..m_target {
        let th = wrap_pi(th_start + tau * (k as f64) / (m_target as f64));
        // Find periodic bracket `[clean_tz[i], clean_tz[i+1]]` containing `th`
        let pos = clean_tz.partition_point(|&(t, _)| t <= th);
        let (th0, z0, th1, z1) = if pos == 0 {
            let (tl, zl) = clean_tz[n_c - 1];
            let (tr, zr) = clean_tz[0];
            (tl - tau, zl, tr, zr)
        } else if pos == n_c {
            let (tl, zl) = clean_tz[n_c - 1];
            let (tr, zr) = clean_tz[0];
            (tl, zl, tr + tau, zr)
        } else {
            let (tl, zl) = clean_tz[pos - 1];
            let (tr, zr) = clean_tz[pos];
            (tl, zl, tr, zr)
        };
        let span = (th1 - th0).max(1e-9);
        let alpha = ((th - th0) / span).clamp(0.0, 1.0);
        let z_init = z0 * (1.0 - alpha) + z1 * alpha;

        // 1D Generator Newton along `branch_surf` at exact fixed azimuth `th`
        let mut z = z_init;
        for _ in 0..8 {
            let (p, dp_dz) = eval_branch_and_deriv(th, z);
            let sd = host_surf.signed_distance(p);
            if sd.abs() <= 1e-13 * diag {
                break;
            }
            let denom = host_surf.unit_normal(p).dot(dp_dz);
            if denom.abs() <= 1e-5 {
                break;
            }
            let step = (sd / denom).clamp(-0.25 * max_drift, 0.25 * max_drift);
            z = (z - step).clamp(z_init - max_drift, z_init + max_drift);
        }

        let (mut p, _) = eval_branch_and_deriv(th, z);
        if host_surf.signed_distance(p).abs() > surf_tol {
            // Alternating orthogonal projection fallback for near-tangent intersections
            for _ in 0..8 {
                p = host_surf.project_point(p);
                p = branch_surf.project_point(p);
            }
        }
        if host_surf.signed_distance(p).abs() > surf_tol
            || branch_surf.signed_distance(p).abs() > surf_tol
        {
            return None;
        }
        out_pts.push(p);
    }

    // Confirm strictly monotonic `+theta` order around `axis_b`
    for k in 0..m_target {
        let d0 = out_pts[k] - origin_b;
        let d1 = out_pts[(k + 1) % m_target] - origin_b;
        let r0 = d0 - axis_b * d0.dot(axis_b);
        let r1 = d1 - axis_b * d1.dot(axis_b);
        let t0 = r0.dot(v_b).atan2(r0.dot(u_b));
        let t1 = r1.dot(v_b).atan2(r1.dot(u_b));
        if wrap_pi(t1 - t0) <= 1e-4 {
            return None;
        }
    }

    Some(out_pts)
}

#[expect(clippy::too_many_arguments, reason = "internal curved patch evaluator with Steinmetz loop overrides")]
fn pave_single_curved_patch<H: BuildHasher>(
    mesh: &mut Mesh,
    surfs: &[AnalyticSurface],
    tri_surfs: &[Option<SurfaceRef>],
    comp: &[usize],
    raw_loops: &[Vec<usize>],
    loop_overrides: &[Option<Vec<usize>>],
    edge_chain: &HashMap<u64, Vec<usize>, H>,
    diag: f64,
    has_colors: bool,
    target_h: Option<f64>,
) -> Option<Vec<[usize; 4]>> {
    if comp.len() < 4 {
        return None;
    }
    let sr = tri_surfs[comp[0]]?;
    let &surf = surfs.get(sr.id as usize)?;
    if matches!(surf, AnalyticSurface::Plane { .. }) {
        return None;
    }
    let (exp_loops, expected_bdy) =
        expected_expanded_bdy_hes_with_overrides(raw_loops, loop_overrides, edge_chain);
    let sample_col = if has_colors {
        mesh.colors[mesh.tris[comp[0]][0]]
    } else {
        [1.0; 4]
    };

    let v_cp = mesh.verts.len();
    let quads_opt = match surf {
        AnalyticSurface::Sphere {
            center,
            axis,
            ref_dir,
            radius,
        } => pave_sphere_patch(
            mesh,
            comp,
            &exp_loops,
            surf,
            sr.same_sense,
            center,
            axis,
            ref_dir,
            radius,
            diag,
            has_colors,
            sample_col,
            target_h,
        ),
        AnalyticSurface::Torus {
            center,
            axis,
            ref_dir,
            major_radius,
            minor_radius,
        } => pave_torus_patch(
            mesh,
            comp,
            &exp_loops,
            surf,
            sr.same_sense,
            center,
            axis,
            ref_dir,
            major_radius,
            minor_radius,
            diag,
            has_colors,
            sample_col,
            target_h,
        ),
        AnalyticSurface::Cylinder { .. } | AnalyticSurface::Cone { .. } => {
            pave_cylinder_or_cone_patch(
                mesh,
                comp,
                &exp_loops,
                surf,
                sr.same_sense,
                diag,
                has_colors,
                sample_col,
                target_h,
            )
        }
        AnalyticSurface::Plane { .. } => None,
    };

    if let Some(quads) = quads_opt {
        if verify_3d_quad_sheet_bdy(&quads, &expected_bdy) {
            return Some(quads);
        }
    }
    mesh.verts.truncate(v_cp);
    if has_colors {
        mesh.colors.truncate(v_cp);
    }
    None
}

/// Predict the canonical `4k` resampled vertex count for an oblique or odd-count `Plane ∩ (Cylinder | Cone)`
/// inner bore/boss hole loop before `PlanarCapSpec::polar_single_hole_m` is chosen in Step 2 of `pave.rs`.
#[expect(clippy::too_many_arguments, reason = "pre-spec oblique bore vertex count planner")]
pub(crate) fn planned_oblique_planar_hole_m(
    mesh: &Mesh,
    surfs: &[AnalyticSurface],
    tri_surfs: &[Option<SurfaceRef>],
    patches: &[Vec<usize>],
    tri_patch: &[usize],
    plane_pid: usize,
    hole_lp: &[usize],
    plane_n: Vec3,
    target_h: Option<f64>,
) -> Option<usize> {
    if hole_lp.len() < 6 {
        return None;
    }
    let mut b_pid_opt: Option<usize> = None;
    for &vi in hole_lp {
        let mut inc = [NONE; 2];
        let mut cnt = 0usize;
        for (ti, &t) in mesh.tris.iter().enumerate() {
            if t[0] == vi || t[1] == vi || t[2] == vi {
                let p = tri_patch[ti];
                if !inc[..cnt].contains(&p) {
                    if cnt >= 2 {
                        return None; // Vertex touches >= 3 patches -> not an isolated 2-patch seam!
                    }
                    inc[cnt] = p;
                    cnt += 1;
                }
            }
        }
        if cnt != 2 {
            return None;
        }
        let other = if inc[0] == plane_pid {
            inc[1]
        } else if inc[1] == plane_pid {
            inc[0]
        } else {
            return None;
        };
        if let Some(prev) = b_pid_opt {
            if prev != other {
                return None;
            }
        } else {
            b_pid_opt = Some(other);
        }
    }
    let b_pid = b_pid_opt?;
    if patches[b_pid].len() < 4 {
        return None;
    }
    let b_sr = tri_surfs[patches[b_pid][0]]?;
    let &b_surf = surfs.get(b_sr.id as usize)?;
    let (o_b, ax_b, u_b, v_b) = cyl_or_cone_frame(b_surf)?;
    steinmetz_theta_winding(&mesh.verts, hole_lp, o_b, ax_b, u_b, v_b)?;

    let b_loops = extract_patch_boundary_loops(&mesh.tris, &patches[b_pid])?;
    if let Some(h_u) = target_h {
        let r_est = mean_loop_branch_radius(&mesh.verts, hole_lp, o_b, ax_b).max(1e-6);
        let m_4k = (((std::f64::consts::TAU * r_est / h_u) / 4.0).round() as usize * 4).clamp(8, 64);
        return Some(m_4k);
    }
    let is_oblique = ax_b.dot(plane_n.norm()).abs() < 0.999;
    if !is_oblique && hole_lp.len().is_multiple_of(2) {
        return None;
    }

    // Check if the other end of `b_pid` is an already-clean orthogonal `4k` ring (e.g. oblique boss tip cap!)
    let mut sorted_h = hole_lp.to_vec();
    sorted_h.sort_unstable();
    let mut max_len = hole_lp.len();
    for rlp in &b_loops {
        max_len = max_len.max(rlp.len());
        let mut s_rlp = rlp.clone();
        s_rlp.sort_unstable();
        if s_rlp == sorted_h {
            continue;
        }
        if rlp.len() >= 8
            && rlp.len().is_multiple_of(4)
            && orient_loop_positive_theta(&mesh.verts, rlp, o_b, ax_b, u_b, v_b).is_some()
        {
            // Check if this other ring is orthogonal (`z` nearly constant along `ax_b`)
            let mut z_lo = f64::INFINITY;
            let mut z_hi = f64::NEG_INFINITY;
            for &vi in rlp {
                let z = (mesh.verts[vi] - o_b).dot(ax_b);
                z_lo = z_lo.min(z);
                z_hi = z_hi.max(z);
            }
            let r_est = mean_loop_branch_radius(&mesh.verts, rlp, o_b, ax_b).max(1e-6);
            if (z_hi - z_lo) <= 1e-3 * r_est {
                return Some(rlp.len());
            }
        }
    }

    Some(((max_len + 2) / 4 * 4).clamp(16, 48))
}

/// Pre-pave all curved analytic patches (`Cylinder`, `Cone`, `Sphere`, `Torus`), resampling
/// isolated closed curved-on-curved Steinmetz loops (`Surf_A ∩ Surf_B`) AND oblique/odd planar
/// bore/boss/miter-cap loops (`Plane ∩ (Cylinder | Cone)`) to canonical even vertex rings with
/// transactional pair rollback so partial failures never leave cracks.
pub(crate) type CurvedPavePlan = (Vec<Option<Vec<[usize; 4]>>>, Vec<Option<Vec<usize>>>);

#[expect(clippy::too_many_arguments, reason = "global curved & oblique-planar patch coordinator with transactional rollback")]
pub(crate) fn pave_all_curved_patches<H: BuildHasher>(
    mesh: &mut Mesh,
    surfs: &[AnalyticSurface],
    tri_surfs: &[Option<SurfaceRef>],
    patches: &[Vec<usize>],
    tri_patch: &[usize],
    cap_specs: &mut [crate::pave::PlanarCapSpec],
    patch_to_spec: &[usize],
    edge_chain: &HashMap<u64, Vec<usize>, H>,
    diag: f64,
    has_parts: bool,
    has_colors: bool,
    target_h: Option<f64>,
) -> CurvedPavePlan {
    let n_patches = patches.len();
    let mut patch_surf: Vec<Option<(SurfaceRef, AnalyticSurface)>> = vec![None; n_patches];
    let mut patch_raw_loops: Vec<Option<Vec<Vec<usize>>>> = vec![None; n_patches];

    for (pid, comp) in patches.iter().enumerate() {
        let Some(sr) = tri_surfs[comp[0]] else {
            continue;
        };
        let Some(&surf) = surfs.get(sr.id as usize) else {
            continue;
        };
        let min_tris = if matches!(surf, AnalyticSurface::Plane { .. }) {
            2
        } else {
            4
        };
        if comp.len() >= min_tris {
            patch_surf[pid] = Some((sr, surf));
            patch_raw_loops[pid] = extract_patch_boundary_loops(&mesh.tris, comp);
        }
    }

    // Build per-vertex incident patch list + mesh boundary / split-edge flags to guarantee loop isolation
    let nv_init = mesh.verts.len();
    let mut vert_patches: Vec<Vec<usize>> = vec![Vec::new(); nv_init];
    let mut vert_blocked = vec![false; nv_init];
    let mut edge_tri_cnt = fx_map::<u64, u32>(mesh.tris.len() * 2);

    for (ti, &t) in mesh.tris.iter().enumerate() {
        let pid = tri_patch[ti];
        for &vi in &t {
            if !vert_patches[vi].contains(&pid) {
                vert_patches[vi].push(pid);
            }
        }
        for k in 0..3 {
            let ek = edge_key_u64(t[k], t[(k + 1) % 3]);
            *edge_tri_cnt.entry(ek).or_insert(0) += 1;
            if edge_chain.contains_key(&ek) {
                vert_blocked[t[k]] = true;
                vert_blocked[t[(k + 1) % 3]] = true;
            }
        }
    }
    for (&ek, &cnt) in &edge_tri_cnt {
        if cnt != 2 {
            let u = (ek >> 32) as usize;
            let v = (ek & 0xFFFF_FFFF) as usize;
            if u < nv_init {
                vert_blocked[u] = true;
            }
            if v < nv_init {
                vert_blocked[v] = true;
            }
        }
    }
    for vp in &mut vert_patches {
        vp.sort_unstable();
    }

    let same_vert_set = |a: &[usize], sorted_ref: &[usize]| -> bool {
        if a.len() != sorted_ref.len() {
            return false;
        }
        let mut sa = a.to_vec();
        sa.sort_unstable();
        sa == sorted_ref
    };

    // Discover isolated closed curved-on-curved AND eligible oblique/odd curved-on-planar seam loops
    let mut seams: Vec<SteinmetzSeam> = Vec::new();
    for pa in 0..n_patches {
        let Some((_, surf_a)) = patch_surf[pa] else {
            continue;
        };
        let Some(ref loops_a) = patch_raw_loops[pa] else {
            continue;
        };
        for (la, lpa) in loops_a.iter().enumerate() {
            if lpa.len() < 6
                || lpa
                    .iter()
                    .any(|&vi| vi >= nv_init || vert_blocked[vi] || vert_patches[vi].len() != 2)
            {
                continue;
            }
            let vp0 = &vert_patches[lpa[0]];
            let pb = if vp0[0] == pa { vp0[1] } else { vp0[0] };
            if pb <= pa {
                continue;
            }
            let Some((_, surf_b)) = patch_surf[pb] else {
                continue;
            };
            if matches!(surf_a, AnalyticSurface::Plane { .. })
                && matches!(surf_b, AnalyticSurface::Plane { .. })
            {
                continue;
            }
            if has_parts && mesh.tri_part[patches[pa][0]] != mesh.tri_part[patches[pb][0]] {
                continue;
            }
            if !lpa
                .iter()
                .all(|&vi| vert_patches[vi][0] == pa && vert_patches[vi][1] == pb)
            {
                continue;
            }
            let Some(ref loops_b) = patch_raw_loops[pb] else {
                continue;
            };
            let mut sorted_a = lpa.clone();
            sorted_a.sort_unstable();
            let Some(lb) = loops_b.iter().position(|lpb| same_vert_set(lpb, &sorted_a)) else {
                continue;
            };

            let wind_a_on_a = cyl_or_cone_frame(surf_a).and_then(|(o, ax, u, v)| {
                steinmetz_theta_winding(&mesh.verts, lpa, o, ax, u, v)
                    .map(|w| (w, mean_loop_branch_radius(&mesh.verts, lpa, o, ax)))
            });
            let wind_a_on_b = cyl_or_cone_frame(surf_b).and_then(|(o, ax, u, v)| {
                steinmetz_theta_winding(&mesh.verts, lpa, o, ax, u, v)
                    .map(|w| (w, mean_loop_branch_radius(&mesh.verts, lpa, o, ax)))
            });

            let (branch_patch, host_patch, a_winds_pos) = match (wind_a_on_a, wind_a_on_b) {
                (None, Some((w_b, _))) => (pb, pa, w_b),
                (Some((w_a, _)), None) => (pa, pb, w_a),
                (Some((w_a, ra)), Some((w_b, rb))) => {
                    if rb <= ra {
                        (pb, pa, w_b)
                    } else {
                        (pa, pb, w_a)
                    }
                }
                (None, None) => continue,
            };

            // When `host_patch` is `Plane`, only activate for oblique intersections (`|ax_b . n_plane| < 0.999`)
            // or non-`4k` / mismatched CSG loops, and only on inner holed-cap bores or 1-loop miter caps!
            if let Some((_, AnalyticSurface::Plane { normal, .. })) = patch_surf[host_patch] {
                let Some((_, branch_s)) = patch_surf[branch_patch] else {
                    continue;
                };
                let Some((_, ax_b, _, _)) = cyl_or_cone_frame(branch_s) else {
                    continue;
                };
                let is_oblique = ax_b.dot(normal.norm()).abs() < 0.999;
                if target_h.is_none() && !is_oblique && lpa.len().is_multiple_of(2) {
                    continue;
                }
                let si = patch_to_spec[host_patch];
                if si != NONE {
                    let is_inner_hole = cap_specs[si]
                        .hole_vids
                        .iter()
                        .any(|hlp| same_vert_set(hlp, &sorted_a));
                    if !is_inner_hole {
                        continue;
                    }
                } else {
                    let is_single_miter_disc = patch_raw_loops[host_patch]
                        .as_ref()
                        .is_some_and(|hl| hl.len() == 1);
                    if !is_single_miter_disc {
                        continue;
                    }
                }
            }

            seams.push(SteinmetzSeam {
                patch_a: pa,
                loop_a: la,
                patch_b: pb,
                loop_b: lb,
                branch_patch,
                host_patch,
                a_winds_pos,
                active: false,
                repl_a: Vec::new(),
                repl_b: Vec::new(),
            });
        }
    }

    // Group Steinmetz seams by `branch_patch` so both ends of a through cross-bore share `(m_target, th_start)`
    let mut branch_pids: Vec<usize> = seams.iter().map(|s| s.branch_patch).collect();
    branch_pids.sort_unstable();
    branch_pids.dedup();

    for b_pid in branch_pids {
        let Some((_, branch_surf)) = patch_surf[b_pid] else {
            continue;
        };
        let Some((origin_b, axis_b, u_b, v_b)) = cyl_or_cone_frame(branch_surf) else {
            continue;
        };
        let Some(ref b_loops) = patch_raw_loops[b_pid] else {
            continue;
        };

        let seam_idxs: Vec<usize> = seams
            .iter()
            .enumerate()
            .filter_map(|(si, s)| (s.branch_patch == b_pid).then_some(si))
            .collect();

        // Check if `b_pid` has a locked non-Steinmetz `±2*pi` end ring (e.g. Pipe T-Junction or oblique boss flat cap!)
        let seam_b_loop_ids: Vec<usize> = seam_idxs
            .iter()
            .map(|&si| {
                let s = &seams[si];
                if s.patch_a == b_pid {
                    s.loop_a
                } else {
                    s.loop_b
                }
            })
            .collect();

        let mut locked_ring: Option<Vec<usize>> = None;
        for (li, rlp) in b_loops.iter().enumerate() {
            if seam_b_loop_ids.contains(&li) {
                continue;
            }
            let mut exp = Vec::with_capacity(rlp.len());
            for i in 0..rlp.len() {
                let seg = expand_edge(rlp[i], rlp[(i + 1) % rlp.len()], edge_chain);
                exp.extend_from_slice(&seg[..seg.len() - 1]);
            }
            if let Some(pos_r) =
                orient_loop_positive_theta(&mesh.verts, &exp, origin_b, axis_b, u_b, v_b)
            {
                if pos_r.len() >= 8 && pos_r.len().is_multiple_of(2) {
                    locked_ring = Some(pos_r);
                    break;
                }
            }
        }

        let (m_target, th_start) = if let Some(ref lr) = locked_ring {
            let m_l = lr.len();
            let tau = std::f64::consts::TAU;
            let mut cs = 0.0_f64;
            let mut sn = 0.0_f64;
            for (k, &vi) in lr.iter().enumerate() {
                let d = mesh.verts[vi] - origin_b;
                let rv = d - axis_b * d.dot(axis_b);
                let th = rv.dot(v_b).atan2(rv.dot(u_b));
                let off = wrap_pi(th - tau * (k as f64) / (m_l as f64));
                cs += off.cos();
                sn += off.sin();
            }
            (m_l, sn.atan2(cs))
        } else {
            let mut p_tight_max = 16usize;
            let mut p_cap_min = 48usize;
            let mut polar_locked_m: Option<usize> = None;
            let mut host_ax_opt: Option<Vec3> = None;

            for &si in &seam_idxs {
                let s = &seams[si];
                let h_pid = s.host_patch;
                let raw_lp = if s.patch_a == b_pid {
                    &b_loops[s.loop_a]
                } else {
                    &b_loops[s.loop_b]
                };
                if patch_to_spec[h_pid] != NONE {
                    if let Some(pm) = cap_specs[patch_to_spec[h_pid]].polar_single_hole_m {
                        polar_locked_m = Some(4 * pm);
                    }
                }
                if let (Some((_, h_surf)), Some(ref h_loops)) =
                    (patch_surf[h_pid], &patch_raw_loops[h_pid])
                {
                    if host_ax_opt.is_none() {
                        host_ax_opt = match h_surf {
                            AnalyticSurface::Cylinder { axis, .. }
                            | AnalyticSurface::Cone { axis, .. }
                            | AnalyticSurface::Sphere { axis, .. }
                            | AnalyticSurface::Torus { axis, .. } => Some(axis.norm()),
                            AnalyticSurface::Plane { normal, .. } => Some(normal.norm()),
                        };
                    }
                    if let Some((pt, pm)) = estimate_host_window_perim_bounds(
                        &mesh.verts,
                        h_surf,
                        h_loops,
                        edge_chain,
                        raw_lp,
                        diag,
                    ) {
                        p_tight_max = p_tight_max.max(pt);
                        p_cap_min = p_cap_min.min(pm);
                    }
                }
            }
            let m_fin = if let Some(m_pol) = polar_locked_m {
                m_pol
            } else if let Some(h_u) = target_h {
                let s0 = &seams[seam_idxs[0]];
                let rlp0 = if s0.patch_a == b_pid {
                    &b_loops[s0.loop_a]
                } else {
                    &b_loops[s0.loop_b]
                };
                let r_est = mean_loop_branch_radius(&mesh.verts, rlp0, origin_b, axis_b).max(1e-6);
                (((std::f64::consts::TAU * r_est / h_u) / 4.0).round() as usize * 4).clamp(8, 64)
            } else {
                let m_4k = p_tight_max.div_ceil(4) * 4;
                let cap_even = (p_cap_min / 2 * 2).max(12);
                m_4k.min(cap_even).max(12)
            };
            let th0 = if let Some(h_ax) = host_ax_opt {
                let proj = h_ax - axis_b * h_ax.dot(axis_b);
                if proj.len_sq() > 1e-12 {
                    proj.dot(v_b).atan2(proj.dot(u_b)) + std::f64::consts::PI / (m_fin as f64)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            (m_fin, th0)
        };

        let sample_col = if has_colors {
            mesh.colors[mesh.tris[patches[b_pid][0]][0]]
        } else {
            [1.0; 4]
        };

        // Sample all Steinmetz / oblique seams on `b_pid`; activate only if every seam on `b_pid` converges cleanly
        let v_group_cp = mesh.verts.len();
        let mut group_ok = true;
        let mut built: Vec<(usize, Vec<usize>, Vec<usize>)> = Vec::with_capacity(seam_idxs.len());

        for &si in &seam_idxs {
            let s = &seams[si];
            let Some((_, h_surf)) = patch_surf[s.host_patch] else {
                group_ok = false;
                break;
            };
            let raw_lp = if s.patch_a == b_pid {
                &b_loops[s.loop_a]
            } else {
                &b_loops[s.loop_b]
            };
            let Some(pts) = sample_exact_steinmetz_ring(
                &mesh.verts,
                raw_lp,
                branch_surf,
                h_surf,
                m_target,
                th_start,
                diag,
            ) else {
                group_ok = false;
                break;
            };
            let mut pos_vids = Vec::with_capacity(m_target);
            for p in pts {
                pos_vids.push(push_new_vert(mesh, p, has_colors, sample_col));
            }
            let rev_vids: Vec<usize> = pos_vids.iter().copied().rev().collect();
            let (ra, rb) = if s.a_winds_pos {
                (pos_vids, rev_vids)
            } else {
                (rev_vids, pos_vids)
            };
            built.push((si, ra, rb));
        }

        if group_ok {
            for (si, ra, rb) in built {
                seams[si].active = true;
                seams[si].repl_a = ra;
                seams[si].repl_b = rb;
            }
        } else {
            mesh.verts.truncate(v_group_cp);
            if has_colors {
                mesh.colors.truncate(v_group_cp);
            }
        }
    }

    // Build per-patch loop override table and run transactional curved + planar validation!
    let build_overrides =
        |pid: usize, n_loops: usize, active_seams: &[SteinmetzSeam]| -> Vec<Option<Vec<usize>>> {
            let mut ov = vec![None; n_loops];
            for s in active_seams {
                if !s.active {
                    continue;
                }
                if s.patch_a == pid && s.loop_a < n_loops {
                    ov[s.loop_a] = Some(s.repl_a.clone());
                } else if s.patch_b == pid && s.loop_b < n_loops {
                    ov[s.loop_b] = Some(s.repl_b.clone());
                }
            }
            ov
        };

    let mut results: Vec<Option<Vec<[usize; 4]>>> = vec![None; n_patches];
    for pid in 0..n_patches {
        let Some((_, surf)) = patch_surf[pid] else {
            continue;
        };
        if matches!(surf, AnalyticSurface::Plane { .. }) {
            continue;
        }
        let Some(ref raw_loops) = patch_raw_loops[pid] else {
            continue;
        };
        let ov = build_overrides(pid, raw_loops.len(), &seams);
        results[pid] = pave_single_curved_patch(
            mesh,
            surfs,
            tri_surfs,
            &patches[pid],
            raw_loops,
            &ov,
            edge_chain,
            diag,
            has_colors,
            target_h,
        );
    }

    let check_planar_partner_ok = |pid: usize, active_seams: &[SteinmetzSeam], m_ref: &Mesh| -> bool {
        let Some(ref raw_loops) = patch_raw_loops[pid] else {
            return false;
        };
        let ov = build_overrides(pid, raw_loops.len(), active_seams);
        let si = patch_to_spec[pid];
        if si != NONE {
            let spec = &cap_specs[si];
            let mut updated_holes = spec.hole_vids.clone();
            for (li, opt_repl) in ov.iter().enumerate() {
                if let Some(ref repl) = opt_repl {
                    let mut sorted_raw = raw_loops[li].clone();
                    sorted_raw.sort_unstable();
                    if let Some(hi) = spec
                        .hole_vids
                        .iter()
                        .position(|hlp| same_vert_set(hlp, &sorted_raw))
                    {
                        updated_holes[hi] = repl.clone();
                    } else {
                        return false;
                    }
                }
            }
            crate::pave::can_pave_cap_spec_with_holes(&m_ref.verts, spec, &updated_holes, edge_chain)
        } else if raw_loops.len() == 1 {
            let Some(ref repl) = ov[0] else {
                return true;
            };
            crate::pave::can_pave_h0_planar_disc(&m_ref.verts, &m_ref.tris, &patches[pid], repl)
        } else {
            false
        }
    };

    // Transactional rollback: if either partner (curved OR planar) of an active resampled seam failed,
    // deactivate that seam and re-pave the surviving curved partner with the original CSG loop!
    for _pass in 0..4 {
        let mut dirty_patches: Vec<usize> = Vec::new();
        for i in 0..seams.len() {
            if !seams[i].active {
                continue;
            }
            let pa = seams[i].patch_a;
            let pb = seams[i].patch_b;
            let ok_a = match patch_surf[pa] {
                Some((_, AnalyticSurface::Plane { .. })) => check_planar_partner_ok(pa, &seams, mesh),
                Some(_) => results[pa].is_some(),
                None => false,
            };
            let ok_b = match patch_surf[pb] {
                Some((_, AnalyticSurface::Plane { .. })) => check_planar_partner_ok(pb, &seams, mesh),
                Some(_) => results[pb].is_some(),
                None => false,
            };
            if !ok_a || !ok_b {
                let b_pid = seams[i].branch_patch;
                for s in &mut seams {
                    if s.active && (s.branch_patch == b_pid || (s.patch_a == pa && s.patch_b == pb))
                    {
                        s.active = false;
                        if !dirty_patches.contains(&s.patch_a) {
                            dirty_patches.push(s.patch_a);
                        }
                        if !dirty_patches.contains(&s.patch_b) {
                            dirty_patches.push(s.patch_b);
                        }
                    }
                }
            }
        }
        if dirty_patches.is_empty() {
            break;
        }
        dirty_patches.sort_unstable();
        for pid in dirty_patches {
            if matches!(patch_surf[pid], Some((_, AnalyticSurface::Plane { .. })) | None) {
                continue;
            }
            let Some(ref raw_loops) = patch_raw_loops[pid] else {
                results[pid] = None;
                continue;
            };
            let ov = build_overrides(pid, raw_loops.len(), &seams);
            results[pid] = pave_single_curved_patch(
                mesh,
                surfs,
                tri_surfs,
                &patches[pid],
                raw_loops,
                &ov,
                edge_chain,
                diag,
                has_colors,
                target_h,
            );
        }
    }

    // Commit verified active planar overrides to `cap_specs` and `h0_plane_overrides`
    let mut h0_plane_overrides: Vec<Option<Vec<usize>>> = vec![None; n_patches];
    for pid in 0..n_patches {
        if !matches!(patch_surf[pid], Some((_, AnalyticSurface::Plane { .. }))) {
            continue;
        }
        let Some(ref raw_loops) = patch_raw_loops[pid] else {
            continue;
        };
        let ov = build_overrides(pid, raw_loops.len(), &seams);
        if ov.iter().all(Option::is_none) {
            continue;
        }
        let si = patch_to_spec[pid];
        if si != NONE {
            for (li, opt_repl) in ov.into_iter().enumerate() {
                if let Some(repl) = opt_repl {
                    let mut sorted_raw = raw_loops[li].clone();
                    sorted_raw.sort_unstable();
                    if let Some(hi) = cap_specs[si]
                        .hole_vids
                        .iter()
                        .position(|hlp| same_vert_set(hlp, &sorted_raw))
                    {
                        cap_specs[si].hole_vids[hi] = repl;
                    }
                }
            }
        } else if raw_loops.len() == 1 {
            h0_plane_overrides[pid] = ov.into_iter().next().flatten();
        }
    }

    (results, h0_plane_overrides)
}

fn push_new_vert(mesh: &mut Mesh, pos: Vec3, has_colors: bool, col: [f32; 4]) -> usize {
    let vid = mesh.verts.len();
    mesh.verts.push(pos);
    if has_colors {
        mesh.colors.push(col);
    }
    vid
}

// ============================================================================
// 1. Sphere Paver (Closed Cube-Sphere, Stereographic Dome O-Grid, Slerp Zone)
// ============================================================================

#[expect(clippy::too_many_arguments, reason = "analytic sphere parameters unpacked from enum")]
fn pave_sphere_patch(
    mesh: &mut Mesh,
    comp: &[usize],
    loops: &[Vec<usize>],
    surf: AnalyticSurface,
    same_sense: bool,
    center: Vec3,
    axis: Vec3,
    ref_dir: Vec3,
    radius: f64,
    diag: f64,
    has_colors: bool,
    sample_col: [f32; 4],
    target_h: Option<f64>,
) -> Option<Vec<[usize; 4]>> {
    if loops.is_empty() {
        // Closed full sphere: check patch surface area ~ 4 * pi * R^2
        let area: f64 = comp.iter().map(|&ti| mesh.tri_area(mesh.tris[ti])).sum();
        if area < 3.2 * std::f64::consts::PI * radius * radius {
            return None;
        }
        let (n_raw, n_min) = if let Some(h_u) = target_h {
            (
                ((std::f64::consts::FRAC_PI_2 * radius / h_u).round() as usize).clamp(2, 48),
                2usize,
            )
        } else {
            (
                ((comp.len() as f64 / 12.0).sqrt().round() as usize).clamp(4, 24),
                4usize,
            )
        };
        let n = (n_raw + (n_raw & 1)).max(n_min);
        let ez = axis.norm();
        let ex = ortho_ref_dir(ez, Some(ref_dir));
        let ey = ez.cross(ex).norm();

        let mut cube_vmap = fx_map::<(u8, u8, u8), usize>((6 * n * n + 2) * 2);
        let mut get_vid = |ix: usize, iy: usize, iz: usize, m: &mut Mesh| -> usize {
            let key = (ix as u8, iy as u8, iz as u8);
            if let Some(&v) = cube_vmap.get(&key) {
                return v;
            }
            let ang_x = -std::f64::consts::FRAC_PI_4
                + (ix as f64 / n as f64) * std::f64::consts::FRAC_PI_2;
            let ang_y = -std::f64::consts::FRAC_PI_4
                + (iy as f64 / n as f64) * std::f64::consts::FRAC_PI_2;
            let ang_z = -std::f64::consts::FRAC_PI_4
                + (iz as f64 / n as f64) * std::f64::consts::FRAC_PI_2;
            let dir = (ex * ang_x.tan() + ey * ang_y.tan() + ez * ang_z.tan()).norm();
            let v = push_new_vert(m, center + dir * radius, has_colors, sample_col);
            cube_vmap.insert(key, v);
            v
        };

        let mut quads = Vec::with_capacity(6 * n * n);
        for face in 0..6 {
            for a in 0..n {
                for b in 0..n {
                    let coords = match face {
                        0 => [
                            (n, a, b),
                            (n, a + 1, b),
                            (n, a + 1, b + 1),
                            (n, a, b + 1),
                        ],
                        1 => [
                            (0, b, a),
                            (0, b, a + 1),
                            (0, b + 1, a + 1),
                            (0, b + 1, a),
                        ],
                        2 => [
                            (b, n, a),
                            (b, n, a + 1),
                            (b + 1, n, a + 1),
                            (b + 1, n, a),
                        ],
                        3 => [
                            (a, 0, b),
                            (a + 1, 0, b),
                            (a + 1, 0, b + 1),
                            (a, 0, b + 1),
                        ],
                        4 => [
                            (a, b, n),
                            (a + 1, b, n),
                            (a + 1, b + 1, n),
                            (a, b + 1, n),
                        ],
                        _ => [
                            (b, a, 0),
                            (b, a + 1, 0),
                            (b + 1, a + 1, 0),
                            (b + 1, a, 0),
                        ],
                    };
                    let raw_q = [
                        get_vid(coords[0].0, coords[0].1, coords[0].2, mesh),
                        get_vid(coords[1].0, coords[1].1, coords[1].2, mesh),
                        get_vid(coords[2].0, coords[2].1, coords[2].2, mesh),
                        get_vid(coords[3].0, coords[3].1, coords[3].2, mesh),
                    ];
                    let qc = (mesh.verts[raw_q[0]]
                        + mesh.verts[raw_q[1]]
                        + mesh.verts[raw_q[2]]
                        + mesh.verts[raw_q[3]])
                        * 0.25;
                    let exp_n = surf.oriented_normal(qc, same_sense);
                    quads.push(orient_quad_3d(&mesh.verts, raw_q, exp_n)?);
                }
            }
        }
        return Some(quads);
    }

    if loops.len() == 1 {
        // Spherical Dome / Cap: conformal stereographic projection + Square-in-Circle O-Grid!
        // (If the patch covers both hemispheres — e.g. a full sphere with 1 radial nozzle — fall through
        // to `pave_punctured_cube_sphere` below!)
        let rim = &loops[0];
        let m = rim.len();
        if m >= 8 && m.is_multiple_of(2) {
            let mut pole_acc = Vec3::ZERO;
            for &ti in comp {
                let t = mesh.tris[ti];
                let area = mesh.tri_area(t);
                let tc = (mesh.verts[t[0]] + mesh.verts[t[1]] + mesh.verts[t[2]]) * (1.0 / 3.0);
                pole_acc = pole_acc + (tc - center).norm() * area;
            }
            if pole_acc.len_sq() > 1e-18 {
                let n_pole = pole_acc.norm();
                let fits_hemisphere = comp.iter().all(|&ti| {
                    mesh.tris[ti]
                        .iter()
                        .all(|&vi| (mesh.verts[vi] - center).norm().dot(n_pole) > -0.72)
                });
                if fits_hemisphere {
                    let e1 = ortho_ref_dir(n_pole, None);
                    let mut e2 = n_pole.cross(e1).norm();
                    let proj = |p: Vec3, e2_vec: Vec3| -> [f64; 2] {
                        let w = (p - center).norm();
                        let denom = (1.0 + w.dot(n_pole)).max(1e-6);
                        [w.dot(e1) / denom, w.dot(e2_vec) / denom]
                    };

                    let mut pts_2d: Vec<[f64; 2]> =
                        rim.iter().map(|&vi| proj(mesh.verts[vi], e2)).collect();
                    if signed_poly_area_2d(&pts_2d) < 0.0 {
                        e2 = -e2;
                        for (i, &vi) in rim.iter().enumerate() {
                            pts_2d[i] = proj(mesh.verts[vi], e2);
                        }
                    }
                    let expected_area = signed_poly_area_2d(&pts_2d);
                    if expected_area > 1e-12 {
                        let outer_local: Vec<usize> = (0..m).collect();
                        let mut exp_bdy_2d: Vec<u64> =
                            (0..m).map(|i| dir_edge_u64(i, (i + 1) % m)).collect();
                        exp_bdy_2d.sort_unstable();

                        if let Some((quads_2d, _)) =
                            pave_disc_square_ogrid_2d(&mut pts_2d, &outer_local, false)
                        {
                            winslow_fair_2d(&mut pts_2d, m, &quads_2d, 12);
                            if verify_2d_cap_quads(&pts_2d, &quads_2d, &exp_bdy_2d, expected_area) {
                                let base_vid = mesh.verts.len();
                                for &[u, v] in &pts_2d[m..] {
                                    let r2 = u * u + v * v;
                                    let inv = 1.0 / (1.0 + r2);
                                    let w = (e1 * (2.0 * u * inv)
                                        + e2 * (2.0 * v * inv)
                                        + n_pole * ((1.0 - r2) * inv))
                                        .norm();
                                    push_new_vert(mesh, center + w * radius, has_colors, sample_col);
                                }
                                let map_v = |lid: usize| -> usize {
                                    if lid < m {
                                        rim[lid]
                                    } else {
                                        base_vid + (lid - m)
                                    }
                                };
                                let mut out_quads = Vec::with_capacity(quads_2d.len());
                                let mut all_ok = true;
                                for &q in &quads_2d {
                                    let raw_q = [map_v(q[0]), map_v(q[1]), map_v(q[2]), map_v(q[3])];
                                    let qc = (mesh.verts[raw_q[0]]
                                        + mesh.verts[raw_q[1]]
                                        + mesh.verts[raw_q[2]]
                                        + mesh.verts[raw_q[3]])
                                        * 0.25;
                                    let exp_n = surf.oriented_normal(qc, same_sense);
                                    if let Some(oq) = orient_quad_3d(&mesh.verts, raw_q, exp_n) {
                                        out_quads.push(oq);
                                    } else {
                                        all_ok = false;
                                        break;
                                    }
                                }
                                if all_ok {
                                    return Some(out_quads);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if loops.len() == 2 && loops[0].len() == loops[1].len() && loops[0].len() >= 6 {
        // Coaxial spherical zone (e.g. coaxial drilled sphere or central nozzle on dome)
        let m = loops[0].len();
        let c0: Vec3 = loops[0]
            .iter()
            .fold(Vec3::ZERO, |acc, &vi| acc + mesh.verts[vi])
            * (1.0 / m as f64);
        let c1: Vec3 = loops[1]
            .iter()
            .fold(Vec3::ZERO, |acc, &vi| acc + mesh.verts[vi])
            * (1.0 / m as f64);
        let ax_diff = c1 - c0;
        if ax_diff.len_sq() > 1e-14 {
            let z_ax = ax_diff.norm();
            let off0 = (c0 - center).cross(z_ax).len();
            let off1 = (c1 - center).cross(z_ax).len();
            let mut z_bdy_min = f64::INFINITY;
            let mut z_bdy_max = f64::NEG_INFINITY;
            for lp in loops {
                for &vi in lp {
                    let z = (mesh.verts[vi] - center).dot(z_ax);
                    z_bdy_min = z_bdy_min.min(z);
                    z_bdy_max = z_bdy_max.max(z);
                }
            }
            let z_tol = 0.06 * radius;
            let within_zone = off0 <= 0.14 * radius
                && off1 <= 0.14 * radius
                && comp.iter().all(|&ti| {
                    mesh.tris[ti].iter().all(|&vi| {
                        let z = (mesh.verts[vi] - center).dot(z_ax);
                        z >= z_bdy_min - z_tol && z <= z_bdy_max + z_tol
                    })
                });

            if within_zone {
                let u_ax = ortho_ref_dir(z_ax, Some(ref_dir));
                let v_ax = z_ax.cross(u_ax).norm();
                if let (Some(ring0), Some(raw1)) = (
                    orient_loop_positive_theta(&mesh.verts, &loops[0], center, z_ax, u_ax, v_ax),
                    orient_loop_positive_theta(&mesh.verts, &loops[1], center, z_ax, u_ax, v_ax),
                ) {
                    let ring1 = align_3d_rings(&mesh.verts, &ring0, &raw1);
                    let mut arc_sum = 0.0_f64;
                    let mut chord_sum = 0.0_f64;
                    for i in 0..m {
                        let w0 = (mesh.verts[ring0[i]] - center).norm();
                        let w1 = (mesh.verts[ring1[i]] - center).norm();
                        arc_sum += radius * w0.dot(w1).clamp(-1.0, 1.0).acos();
                        chord_sum += 0.5
                            * ((mesh.verts[ring0[(i + 1) % m]] - mesh.verts[ring0[i]]).len()
                                + (mesh.verts[ring1[(i + 1) % m]] - mesh.verts[ring1[i]]).len());
                    }
                    let h_target = target_h
                        .unwrap_or_else(|| (chord_sum / m as f64).max(diag / 20.0))
                        .max(1e-6);
                    let k_steps = ((arc_sum / m as f64) / h_target).round().clamp(1.0, 48.0) as usize;

                    let v_cp = mesh.verts.len();
                    let mut rings = Vec::with_capacity(k_steps + 1);
                    rings.push(ring0.clone());
                    for s in 1..k_steps {
                        let t = s as f64 / k_steps as f64;
                        let mut rr = Vec::with_capacity(m);
                        for i in 0..m {
                            let w0 = (mesh.verts[ring0[i]] - center).norm();
                            let w1 = (mesh.verts[ring1[i]] - center).norm();
                            let omega = w0.dot(w1).clamp(-0.999_999, 0.999_999).acos();
                            let dir = if omega > 1e-6 {
                                let inv_sin = 1.0 / omega.sin();
                                (w0 * (((1.0 - t) * omega).sin() * inv_sin)
                                    + w1 * ((t * omega).sin() * inv_sin))
                                    .norm()
                            } else {
                                (w0 * (1.0 - t) + w1 * t).norm()
                            };
                            rr.push(push_new_vert(
                                mesh,
                                center + dir * radius,
                                has_colors,
                                sample_col,
                            ));
                        }
                        rings.push(rr);
                    }
                    rings.push(ring1);

                    let mut quads = Vec::with_capacity(m * k_steps);
                    let mut all_ok = true;
                    for r in 0..k_steps {
                        for i in 0..m {
                            let inext = (i + 1) % m;
                            let raw_q = [
                                rings[r][i],
                                rings[r][inext],
                                rings[r + 1][inext],
                                rings[r + 1][i],
                            ];
                            let qc = (mesh.verts[raw_q[0]]
                                + mesh.verts[raw_q[1]]
                                + mesh.verts[raw_q[2]]
                                + mesh.verts[raw_q[3]])
                                * 0.25;
                            let exp_n = surf.oriented_normal(qc, same_sense);
                            if let Some(oq) = orient_quad_3d(&mesh.verts, raw_q, exp_n) {
                                quads.push(oq);
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                        if !all_ok {
                            break;
                        }
                    }
                    if all_ok {
                        return Some(quads);
                    }
                    mesh.verts.truncate(v_cp);
                    if has_colors {
                        mesh.colors.truncate(v_cp);
                    }
                }
            }
        }
    }

    // Holed Dome / Spherical Cap (`loops.len() >= 2` inside one open hemisphere: e.g. off-center or multi-nozzle dome)
    if loops.len() >= 2 {
        if let Some(quads) = pave_holed_dome_stereographic(
            mesh,
            comp,
            loops,
            surf,
            same_sense,
            center,
            radius,
            has_colors,
            sample_col,
        ) {
            return Some(quads);
        }
    }

    // Nozzle-Pierced Full Closed Sphere (`loops.len() >= 1` local nozzle/cross-bore holes on a full sphere):
    // auto-aligned 6-face Cube-Sphere + symmetric `(2k) x (2k)` O-grid nozzle pockets!
    if !loops.is_empty() {
        if let Some(quads) = pave_punctured_cube_sphere(
            mesh,
            comp,
            loops,
            surf,
            same_sense,
            center,
            ref_dir,
            radius,
            has_colors,
            sample_col,
            target_h,
        ) {
            return Some(quads);
        }
    }

    None
}

#[expect(clippy::too_many_arguments, reason = "internal holed dome stereographic O-grid paver")]
fn pave_holed_dome_stereographic(
    mesh: &mut Mesh,
    comp: &[usize],
    loops: &[Vec<usize>],
    surf: AnalyticSurface,
    same_sense: bool,
    center: Vec3,
    radius: f64,
    has_colors: bool,
    sample_col: [f32; 4],
) -> Option<Vec<[usize; 4]>> {
    if loops.iter().any(|lp| lp.len() < 6 || !lp.len().is_multiple_of(2)) {
        return None;
    }
    let mut pole_acc = Vec3::ZERO;
    for &ti in comp {
        let t = mesh.tris[ti];
        let area = mesh.tri_area(t);
        let tc = (mesh.verts[t[0]] + mesh.verts[t[1]] + mesh.verts[t[2]]) * (1.0 / 3.0);
        pole_acc = pole_acc + (tc - center).norm() * area;
    }
    if pole_acc.len_sq() <= 1e-18 {
        return None;
    }
    let n_pole = pole_acc.norm();
    for &ti in comp {
        for &vi in &mesh.tris[ti] {
            if (mesh.verts[vi] - center).norm().dot(n_pole) <= -0.70 {
                return None;
            }
        }
    }

    let e1 = ortho_ref_dir(n_pole, None);
    let mut e2 = n_pole.cross(e1).norm();
    let proj = |p: Vec3, e2_vec: Vec3| -> [f64; 2] {
        let w = (p - center).norm();
        let denom = (1.0 + w.dot(n_pole)).max(1e-6);
        [w.dot(e1) / denom, w.dot(e2_vec) / denom]
    };

    // Identify outer dome rim as the loop with largest absolute enclosed stereographic area
    let mut outer_idx = 0usize;
    let mut max_abs_area = 0.0_f64;
    for (li, lp) in loops.iter().enumerate() {
        let uv: Vec<[f64; 2]> = lp.iter().map(|&vi| proj(mesh.verts[vi], e2)).collect();
        let a = signed_poly_area_2d(&uv).abs();
        if a > max_abs_area {
            max_abs_area = a;
            outer_idx = li;
        }
    }
    if max_abs_area <= 1e-12 {
        return None;
    }
    let outer_test: Vec<[f64; 2]> = loops[outer_idx]
        .iter()
        .map(|&vi| proj(mesh.verts[vi], e2))
        .collect();
    if signed_poly_area_2d(&outer_test) < 0.0 {
        e2 = -e2;
    }

    let mut pts_2d: Vec<[f64; 2]> = Vec::new();
    let mut fixed_vids: Vec<usize> = Vec::new();
    let mut vid_to_lid = fx_map::<usize, usize>(loops.iter().map(Vec::len).sum::<usize>() * 2);
    let mut reg = |vi: usize, pts: &mut Vec<[f64; 2]>, fv: &mut Vec<usize>| -> usize {
        if let Some(&l) = vid_to_lid.get(&vi) {
            return l;
        }
        let l = fv.len();
        fv.push(vi);
        pts.push(proj(mesh.verts[vi], e2));
        vid_to_lid.insert(vi, l);
        l
    };

    let outer_local: Vec<usize> = loops[outer_idx]
        .iter()
        .map(|&vi| reg(vi, &mut pts_2d, &mut fixed_vids))
        .collect();
    let outer_pts: Vec<[f64; 2]> = outer_local.iter().map(|&l| pts_2d[l]).collect();
    let mut expected_area = signed_poly_area_2d(&outer_pts);
    if expected_area <= 1e-12 {
        return None;
    }

    let mut holes_cw: Vec<Vec<usize>> = Vec::with_capacity(loops.len() - 1);
    for (li, lp) in loops.iter().enumerate() {
        if li == outer_idx {
            continue;
        }
        let mut hl: Vec<usize> = lp
            .iter()
            .map(|&vi| reg(vi, &mut pts_2d, &mut fixed_vids))
            .collect();
        let h_pts: Vec<[f64; 2]> = hl.iter().map(|&l| pts_2d[l]).collect();
        let ha = signed_poly_area_2d(&h_pts);
        if ha.abs() <= 1e-12 || ha.abs() >= 0.88 * signed_poly_area_2d(&outer_pts) {
            return None;
        }
        if ha > 0.0 {
            hl.reverse();
        }
        let h_pts_cw: Vec<[f64; 2]> = hl.iter().map(|&l| pts_2d[l]).collect();
        expected_area += signed_poly_area_2d(&h_pts_cw);
        holes_cw.push(hl);
    }
    if expected_area <= 1e-12 {
        return None;
    }
    let fixed_cnt = fixed_vids.len();

    let mut exp_bdy_2d = Vec::with_capacity(fixed_cnt);
    for i in 0..outer_local.len() {
        exp_bdy_2d.push(dir_edge_u64(
            outer_local[i],
            outer_local[(i + 1) % outer_local.len()],
        ));
    }
    for hl in &holes_cw {
        for i in 0..hl.len() {
            exp_bdy_2d.push(dir_edge_u64(hl[i], hl[(i + 1) % hl.len()]));
        }
    }
    exp_bdy_2d.sort_unstable();

    let mut chord_sum = 0.0_f64;
    for i in 0..outer_pts.len() {
        let a = outer_pts[i];
        let b = outer_pts[(i + 1) % outer_pts.len()];
        chord_sum += (b[0] - a[0]).hypot(b[1] - a[1]);
    }
    let h_step = (chord_sum / (outer_pts.len() as f64)).max(1e-4);

    let quads_2d = if holes_cw.len() == 1 {
        let mut pts_try = pts_2d.clone();
        if let Some(q) = pave_single_hole_pocket_ogrid(&mut pts_try, &outer_local, &holes_cw[0], 1.0)
        {
            pts_2d = pts_try;
            q
        } else {
            pave_2d_pocket_all_quads(&mut pts_2d, &outer_local, &holes_cw, h_step)?
        }
    } else {
        pave_2d_pocket_all_quads(&mut pts_2d, &outer_local, &holes_cw, h_step)?
    };
    winslow_fair_2d(&mut pts_2d, fixed_cnt, &quads_2d, 12);
    if !verify_2d_cap_quads(&pts_2d, &quads_2d, &exp_bdy_2d, expected_area) {
        return None;
    }

    let base_vid = mesh.verts.len();
    for &[u, v] in &pts_2d[fixed_cnt..] {
        let r2 = u * u + v * v;
        let inv = 1.0 / (1.0 + r2);
        let w = (e1 * (2.0 * u * inv) + e2 * (2.0 * v * inv) + n_pole * ((1.0 - r2) * inv)).norm();
        push_new_vert(mesh, center + w * radius, has_colors, sample_col);
    }
    let map_v = |lid: usize| -> usize {
        if lid < fixed_cnt {
            fixed_vids[lid]
        } else {
            base_vid + (lid - fixed_cnt)
        }
    };
    let mut out_quads = Vec::with_capacity(quads_2d.len());
    for &q in &quads_2d {
        let raw_q = [map_v(q[0]), map_v(q[1]), map_v(q[2]), map_v(q[3])];
        let qc = (mesh.verts[raw_q[0]]
            + mesh.verts[raw_q[1]]
            + mesh.verts[raw_q[2]]
            + mesh.verts[raw_q[3]])
            * 0.25;
        let exp_n = surf.oriented_normal(qc, same_sense);
        out_quads.push(orient_quad_3d(&mesh.verts, raw_q, exp_n)?);
    }
    Some(out_quads)
}

#[expect(clippy::too_many_arguments, reason = "internal punctured Cube-Sphere nozzle paver")]
fn pave_punctured_cube_sphere(
    mesh: &mut Mesh,
    comp: &[usize],
    loops: &[Vec<usize>],
    surf: AnalyticSurface,
    same_sense: bool,
    center: Vec3,
    ref_dir: Vec3,
    radius: f64,
    has_colors: bool,
    sample_col: [f32; 4],
    target_h: Option<f64>,
) -> Option<Vec<[usize; 4]>> {
    if loops.iter().any(|lp| lp.len() < 6 || !lp.len().is_multiple_of(2)) {
        return None;
    }
    let area: f64 = comp.iter().map(|&ti| mesh.tri_area(mesh.tris[ti])).sum();
    if area < 1.8 * std::f64::consts::PI * radius * radius {
        return None;
    }

    // Compute mean outward unit normal of each nozzle hole loop to auto-align the Cube-Sphere faces
    let mut hole_dirs = Vec::with_capacity(loops.len());
    for lp in loops {
        let mut w_acc = Vec3::ZERO;
        for &vi in lp {
            w_acc = w_acc + (mesh.verts[vi] - center).norm();
        }
        if w_acc.len_sq() <= 1e-18 {
            return None;
        }
        hole_dirs.push(w_acc.norm());
    }
    let ez = hole_dirs[0];
    let ex = hole_dirs
        .iter()
        .skip(1)
        .find(|&&w| w.dot(ez).abs() < 0.90)
        .map(|&w| (w - ez * w.dot(ez)).norm())
        .unwrap_or_else(|| ortho_ref_dir(ez, Some(ref_dir)));
    let ey = ez.cross(ex).norm();

    // Right-handed outward `(nf, uf, vf)` frames matching the 6 Cube-Sphere face indexings `(uf x vf == nf)`
    let face_frames: [(Vec3, Vec3, Vec3); 6] = [
        (ex, ey, ez),
        (-ex, ez, ey),
        (ey, ez, ex),
        (-ey, ex, ez),
        (ez, ex, ey),
        (-ez, ey, ex),
    ];

    let n_base_raw = if let Some(h_u) = target_h {
        ((std::f64::consts::FRAC_PI_2 * radius / h_u).round() as usize).clamp(4, 32)
    } else {
        ((comp.len() as f64 / 12.0).sqrt().round() as usize).clamp(10, 20)
    };
    let n_base = n_base_raw + (n_base_raw & 1);

    struct CubeWin {
        face: usize,
        a0: usize,
        a1: usize,
        b0: usize,
        b1: usize,
        hole_vids: Vec<usize>,
    }

    // Order even Cube-Sphere subdivisions by proximity to `n_base`
    type CubeSphereChoice = (usize, Vec<Vec<Vec<bool>>>, Vec<CubeWin>);
    let mut n_cands = [4usize, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32];
    n_cands.sort_by_key(|&c| (c.abs_diff(n_base), c));
    let mut chosen: Option<CubeSphereChoice> = None;
    for n_cand in n_cands {
        let n = n_cand + (n_cand & 1);
        let d_ang = std::f64::consts::FRAC_PI_2 / (n as f64);
        let q_pi = std::f64::consts::FRAC_PI_4;
        let pad_ang = 0.24 * d_ang;

        let mut taken = vec![vec![vec![false; n]; n]; 6];
        let mut wins: Vec<CubeWin> = Vec::with_capacity(loops.len());
        let mut ok = true;

        for (hi, lp) in loops.iter().enumerate() {
            let wd = hole_dirs[hi];
            let (face, &(nf, uf, vf)) = face_frames
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| wd.dot(a.0).total_cmp(&wd.dot(b.0)))
                .unwrap();

            let mut aa_min = f64::INFINITY;
            let mut aa_max = f64::NEG_INFINITY;
            let mut ab_min = f64::INFINITY;
            let mut ab_max = f64::NEG_INFINITY;
            for &vi in lp {
                let w = (mesh.verts[vi] - center).norm();
                let wn = w.dot(nf);
                if wn <= 0.20 {
                    ok = false;
                    break;
                }
                let aa = (w.dot(uf) / wn).atan();
                let ab = (w.dot(vf) / wn).atan();
                aa_min = aa_min.min(aa);
                aa_max = aa_max.max(aa);
                ab_min = ab_min.min(ab);
                ab_max = ab_max.max(ab);
            }
            if !ok
                || aa_min - pad_ang <= -q_pi + d_ang
                || aa_max + pad_ang >= q_pi - d_ang
                || ab_min - pad_ang <= -q_pi + d_ang
                || ab_max + pad_ang >= q_pi - d_ang
            {
                ok = false;
                break;
            }
            let a0 = (((aa_min - pad_ang + q_pi) / d_ang).floor().max(1.0) as usize).min(n - 3);
            let a1 = (((aa_max + pad_ang + q_pi) / d_ang)
                .ceil()
                .max((a0 + 2) as f64) as usize)
                .min(n - 1);
            let b0 = (((ab_min - pad_ang + q_pi) / d_ang).floor().max(1.0) as usize).min(n - 3);
            let b1 = (((ab_max + pad_ang + q_pi) / d_ang)
                .ceil()
                .max((b0 + 2) as f64) as usize)
                .min(n - 1);

            for row in &mut taken[face][a0..a1] {
                for cell in &mut row[b0..b1] {
                    if *cell {
                        ok = false;
                        break;
                    }
                    *cell = true;
                }
                if !ok {
                    break;
                }
            }
            if !ok {
                break;
            }
            wins.push(CubeWin {
                face,
                a0,
                a1,
                b0,
                b1,
                hole_vids: lp.clone(),
            });
        }
        if !ok {
            continue;
        }

        // Symmetrically expand each Cube-Sphere nozzle window inside `[1..n-1]^2` toward `m_hole`
        for win in &mut wins {
            let m_hole = win.hole_vids.len();
            let (nf, uf, vf) = face_frames[win.face];
            let mut aa_min = f64::INFINITY;
            let mut aa_max = f64::NEG_INFINITY;
            let mut ab_min = f64::INFINITY;
            let mut ab_max = f64::NEG_INFINITY;
            for &vi in &win.hole_vids {
                let w = (mesh.verts[vi] - center).norm();
                let wn = w.dot(nf).max(1e-6);
                let aa = (w.dot(uf) / wn).atan();
                let ab = (w.dot(vf) / wn).atan();
                aa_min = aa_min.min(aa);
                aa_max = aa_max.max(aa);
                ab_min = ab_min.min(ab);
                ab_max = ab_max.max(ab);
            }
            let target_side = if m_hole.is_multiple_of(4) {
                m_hole / 4
            } else {
                usize::MAX
            };

            while 2 * ((win.a1 - win.a0) + (win.b1 - win.b0)) < m_hole {
                let over_a = if (win.a1 - win.a0) >= target_side {
                    100.0
                } else {
                    0.0
                };
                let over_b = if (win.b1 - win.b0) >= target_side {
                    100.0
                } else {
                    0.0
                };
                let clr_l = (aa_min - (-q_pi + (win.a0 as f64) * d_ang)) + over_a;
                let clr_r = ((-q_pi + (win.a1 as f64) * d_ang) - aa_max) + over_a;
                let clr_d = (ab_min - (-q_pi + (win.b0 as f64) * d_ang)) + over_b;
                let clr_u = ((-q_pi + (win.b1 as f64) * d_ang) - ab_max) + over_b;

                let can_l =
                    win.a0 > 1 && taken[win.face][win.a0 - 1][win.b0..win.b1].iter().all(|&t| !t);
                let can_r = win.a1 + 1 < n
                    && taken[win.face][win.a1][win.b0..win.b1].iter().all(|&t| !t);
                let can_d = win.b0 > 1
                    && (win.a0..win.a1).all(|a| !taken[win.face][a][win.b0 - 1]);
                let can_u = win.b1 + 1 < n
                    && (win.a0..win.a1).all(|a| !taken[win.face][a][win.b1]);

                let cands = [
                    (0u8, can_l, clr_l),
                    (1u8, can_r, clr_r),
                    (2u8, can_d, clr_d),
                    (3u8, can_u, clr_u),
                ];
                let Some(&(dir, _, _)) = cands
                    .iter()
                    .filter(|c| c.1)
                    .min_by(|a, b| a.2.total_cmp(&b.2))
                else {
                    break;
                };
                match dir {
                    0 => {
                        win.a0 -= 1;
                        for cell in &mut taken[win.face][win.a0][win.b0..win.b1] {
                            *cell = true;
                        }
                    }
                    1 => {
                        for cell in &mut taken[win.face][win.a1][win.b0..win.b1] {
                            *cell = true;
                        }
                        win.a1 += 1;
                    }
                    2 => {
                        win.b0 -= 1;
                        for row in &mut taken[win.face][win.a0..win.a1] {
                            row[win.b0] = true;
                        }
                    }
                    _ => {
                        for row in &mut taken[win.face][win.a0..win.a1] {
                            row[win.b1] = true;
                        }
                        win.b1 += 1;
                    }
                }
            }
        }

        // Prefer an `n` where every hole window matched `m_hole` 1-to-1 (`(2k) x (2k)` square window)!
        let exact_match = wins.iter().all(|w| {
            let da = w.a1 - w.a0;
            let db = w.b1 - w.b0;
            2 * (da + db) == w.hole_vids.len() && (!w.hole_vids.len().is_multiple_of(4) || da == db)
        });
        if chosen.is_none() || exact_match {
            chosen = Some((n, taken, wins));
        }
        if exact_match {
            break;
        }
    }

    let (n, taken, wins) = chosen?;
    let mut cube_vmap = fx_map::<(u8, u8, u8), usize>((6 * n * n + 2) * 2);
    let face_coords = |face: usize, a: usize, b: usize| -> (usize, usize, usize) {
        match face {
            0 => (n, a, b),
            1 => (0, b, a),
            2 => (b, n, a),
            3 => (a, 0, b),
            4 => (a, b, n),
            _ => (b, a, 0),
        }
    };
    let mut get_face_vid = |face: usize, a: usize, b: usize, m: &mut Mesh| -> usize {
        let (ix, iy, iz) = face_coords(face, a, b);
        let key = (ix as u8, iy as u8, iz as u8);
        if let Some(&v) = cube_vmap.get(&key) {
            return v;
        }
        let ang_x =
            -std::f64::consts::FRAC_PI_4 + (ix as f64 / n as f64) * std::f64::consts::FRAC_PI_2;
        let ang_y =
            -std::f64::consts::FRAC_PI_4 + (iy as f64 / n as f64) * std::f64::consts::FRAC_PI_2;
        let ang_z =
            -std::f64::consts::FRAC_PI_4 + (iz as f64 / n as f64) * std::f64::consts::FRAC_PI_2;
        let dir = (ex * ang_x.tan() + ey * ang_y.tan() + ez * ang_z.tan()).norm();
        let v = push_new_vert(m, center + dir * radius, has_colors, sample_col);
        cube_vmap.insert(key, v);
        v
    };

    let mut out_quads = Vec::with_capacity(6 * n * n);
    for (face, face_taken) in taken.iter().enumerate() {
        for (a, col_taken) in face_taken.iter().enumerate() {
            for (b, &is_taken) in col_taken.iter().enumerate() {
                if is_taken {
                    continue;
                }
                let raw_q = [
                    get_face_vid(face, a, b, mesh),
                    get_face_vid(face, a + 1, b, mesh),
                    get_face_vid(face, a + 1, b + 1, mesh),
                    get_face_vid(face, a, b + 1, mesh),
                ];
                let qc = (mesh.verts[raw_q[0]]
                    + mesh.verts[raw_q[1]]
                    + mesh.verts[raw_q[2]]
                    + mesh.verts[raw_q[3]])
                    * 0.25;
                let exp_n = surf.oriented_normal(qc, same_sense);
                out_quads.push(orient_quad_3d(&mesh.verts, raw_q, exp_n)?);
            }
        }
    }

    // Pave each Cube-Sphere nozzle pocket in equiangular `(radius * ang_a, radius * ang_b)` tangent space
    for win in &wins {
        let (nf, uf, vf) = face_frames[win.face];
        let mut p_outer_vids = Vec::with_capacity(2 * ((win.a1 - win.a0) + (win.b1 - win.b0)));
        for a in win.a0..win.a1 {
            p_outer_vids.push(get_face_vid(win.face, a, win.b0, mesh));
        }
        for b in win.b0..win.b1 {
            p_outer_vids.push(get_face_vid(win.face, win.a1, b, mesh));
        }
        for a in ((win.a0 + 1)..=win.a1).rev() {
            p_outer_vids.push(get_face_vid(win.face, a, win.b1, mesh));
        }
        for b in ((win.b0 + 1)..=win.b1).rev() {
            p_outer_vids.push(get_face_vid(win.face, win.a0, b, mesh));
        }

        let to_ang_2d = |p: Vec3| -> [f64; 2] {
            let w = (p - center).norm();
            let wn = w.dot(nf).max(1e-6);
            [radius * (w.dot(uf) / wn).atan(), radius * (w.dot(vf) / wn).atan()]
        };

        let mut pts_2d = Vec::with_capacity(p_outer_vids.len() + win.hole_vids.len() + 64);
        let mut fixed_vids = Vec::with_capacity(p_outer_vids.len() + win.hole_vids.len());
        let mut vid_to_lid = fx_map::<usize, usize>(p_outer_vids.len() + win.hole_vids.len());
        let mut reg = |vi: usize, pts: &mut Vec<[f64; 2]>, fv: &mut Vec<usize>| -> usize {
            if let Some(&l) = vid_to_lid.get(&vi) {
                return l;
            }
            let l = fv.len();
            fv.push(vi);
            pts.push(to_ang_2d(mesh.verts[vi]));
            vid_to_lid.insert(vi, l);
            l
        };

        let outer_local: Vec<usize> = p_outer_vids
            .iter()
            .map(|&vi| reg(vi, &mut pts_2d, &mut fixed_vids))
            .collect();
        let mut hole_local: Vec<usize> = win
            .hole_vids
            .iter()
            .map(|&vi| reg(vi, &mut pts_2d, &mut fixed_vids))
            .collect();
        let fixed_cnt = fixed_vids.len();

        let hole_pts_chk: Vec<[f64; 2]> = hole_local.iter().map(|&l| pts_2d[l]).collect();
        if signed_poly_area_2d(&hole_pts_chk) > 0.0 {
            hole_local.reverse();
        }
        let outer_pts: Vec<[f64; 2]> = outer_local.iter().map(|&l| pts_2d[l]).collect();
        let hole_pts: Vec<[f64; 2]> = hole_local.iter().map(|&l| pts_2d[l]).collect();
        let expected_area = signed_poly_area_2d(&outer_pts) + signed_poly_area_2d(&hole_pts);
        if expected_area <= 1e-12 {
            return None;
        }

        let mut exp_bdy_2d = Vec::with_capacity(outer_local.len() + hole_local.len());
        for i in 0..outer_local.len() {
            exp_bdy_2d.push(dir_edge_u64(
                outer_local[i],
                outer_local[(i + 1) % outer_local.len()],
            ));
        }
        for i in 0..hole_local.len() {
            exp_bdy_2d.push(dir_edge_u64(
                hole_local[i],
                hole_local[(i + 1) % hole_local.len()],
            ));
        }
        exp_bdy_2d.sort_unstable();

        let quads_2d = pave_single_hole_pocket_ogrid(&mut pts_2d, &outer_local, &hole_local, 1.0)?;
        winslow_fair_2d(&mut pts_2d, fixed_cnt, &quads_2d, 12);
        if !verify_2d_cap_quads(&pts_2d, &quads_2d, &exp_bdy_2d, expected_area) {
            return None;
        }

        let base_vid = mesh.verts.len();
        for &[u, v] in &pts_2d[fixed_cnt..] {
            let dir = (nf + uf * (u / radius).tan() + vf * (v / radius).tan()).norm();
            push_new_vert(mesh, center + dir * radius, has_colors, sample_col);
        }
        let map_v = |lid: usize| -> usize {
            if lid < fixed_cnt {
                fixed_vids[lid]
            } else {
                base_vid + (lid - fixed_cnt)
            }
        };
        for &q in &quads_2d {
            let raw_q = [map_v(q[0]), map_v(q[1]), map_v(q[2]), map_v(q[3])];
            let qc = (mesh.verts[raw_q[0]]
                + mesh.verts[raw_q[1]]
                + mesh.verts[raw_q[2]]
                + mesh.verts[raw_q[3]])
                * 0.25;
            let exp_n = surf.oriented_normal(qc, same_sense);
            out_quads.push(orient_quad_3d(&mesh.verts, raw_q, exp_n)?);
        }
    }

    Some(out_quads)
}

// ============================================================================
// 2. Torus Paver (Closed Torus, Fillet Ring, and Curved Pipe Elbow `arc_tube`)
// ============================================================================

#[expect(clippy::too_many_arguments, reason = "analytic torus parameters unpacked from enum")]
fn pave_torus_patch(
    mesh: &mut Mesh,
    comp: &[usize],
    loops: &[Vec<usize>],
    surf: AnalyticSurface,
    same_sense: bool,
    center: Vec3,
    axis: Vec3,
    ref_dir: Vec3,
    major_r: f64,
    minor_r: f64,
    diag: f64,
    has_colors: bool,
    sample_col: [f32; 4],
    target_h: Option<f64>,
) -> Option<Vec<[usize; 4]>> {
    let ax = axis.norm();
    let u_ax = ortho_ref_dir(ax, Some(ref_dir));
    let v_ax = ax.cross(u_ax).norm();

    let eval_torus = |th: f64, ph: f64| -> Vec3 {
        let er = u_ax * th.cos() + v_ax * th.sin();
        center + er * (major_r + minor_r * ph.cos()) + ax * (minor_r * ph.sin())
    };
    let torus_angles = |p: Vec3| -> (f64, f64) {
        let d = p - center;
        let z = d.dot(ax);
        let r_vec = d - ax * z;
        let r_xy = r_vec.len();
        let th = r_vec.dot(v_ax).atan2(r_vec.dot(u_ax));
        let ph = z.atan2(r_xy - major_r);
        (th, ph)
    };

    if loops.is_empty() {
        let area: f64 = comp.iter().map(|&ti| mesh.tri_area(mesh.tris[ti])).sum();
        let full_area = 4.0 * std::f64::consts::PI * std::f64::consts::PI * major_r * minor_r;
        if area < 0.80 * full_area {
            return None;
        }
        let (m_maj, m_min) = if let Some(h_u) = target_h {
            let maj_r = ((std::f64::consts::TAU * major_r / h_u).round() as usize).clamp(8, 96);
            let min_r = ((std::f64::consts::TAU * minor_r / h_u).round() as usize).clamp(6, 64);
            (maj_r + (maj_r & 1), min_r + (min_r & 1))
        } else {
            let target_quads = (comp.len() / 2).max(128);
            let ratio = (major_r / minor_r.max(1e-9)).clamp(1.2, 12.0);
            let m_maj_raw = ((target_quads as f64 * ratio).sqrt().round() as usize).clamp(16, 64);
            let m_maj = m_maj_raw + (m_maj_raw & 1);
            let m_min_raw = (target_quads / m_maj).clamp(12, 48);
            let m_min = m_min_raw + (m_min_raw & 1);
            (m_maj, m_min)
        };

        let mut grid = vec![vec![NONE; m_min]; m_maj];
        for (i, col) in grid.iter_mut().enumerate() {
            let th = std::f64::consts::TAU * (i as f64) / (m_maj as f64);
            for (j, slot) in col.iter_mut().enumerate() {
                let ph = std::f64::consts::TAU * (j as f64) / (m_min as f64);
                *slot = push_new_vert(mesh, eval_torus(th, ph), has_colors, sample_col);
            }
        }
        let mut quads = Vec::with_capacity(m_maj * m_min);
        for i in 0..m_maj {
            let inx = (i + 1) % m_maj;
            for j in 0..m_min {
                let jnx = (j + 1) % m_min;
                let raw_q = [grid[i][j], grid[inx][j], grid[inx][jnx], grid[i][jnx]];
                let qc = (mesh.verts[raw_q[0]]
                    + mesh.verts[raw_q[1]]
                    + mesh.verts[raw_q[2]]
                    + mesh.verts[raw_q[3]])
                    * 0.25;
                let exp_n = surf.oriented_normal(qc, same_sense);
                quads.push(orient_quad_3d(&mesh.verts, raw_q, exp_n)?);
            }
        }
        return Some(quads);
    }

    if loops.len() == 2 && loops[0].len() == loops[1].len() && loops[0].len() >= 6 {
        let m = loops[0].len();
        let winding = |lp: &[usize]| -> (f64, f64) {
            let mut wt = 0.0;
            let mut wp = 0.0;
            for i in 0..lp.len() {
                let (t0, p0) = torus_angles(mesh.verts[lp[i]]);
                let (t1, p1) = torus_angles(mesh.verts[lp[(i + 1) % lp.len()]]);
                wt += wrap_pi(t1 - t0);
                wp += wrap_pi(p1 - p0);
            }
            (wt, wp)
        };
        let (wt0, wp0) = winding(&loops[0]);
        let (wt1, wp1) = winding(&loops[1]);
        let tau = std::f64::consts::TAU;

        // Interior sample angle to disambiguate short vs long arc on the torus!
        let mut mid_dir_th = [0.0_f64, 0.0_f64];
        let mut mid_dir_ph = [0.0_f64, 0.0_f64];
        for &ti in comp {
            let t = mesh.tris[ti];
            let area = mesh.tri_area(t);
            let tc = (mesh.verts[t[0]] + mesh.verts[t[1]] + mesh.verts[t[2]]) * (1.0 / 3.0);
            let (th, ph) = torus_angles(tc);
            mid_dir_th[0] += area * th.cos();
            mid_dir_th[1] += area * th.sin();
            mid_dir_ph[0] += area * ph.cos();
            mid_dir_ph[1] += area * ph.sin();
        }
        let patch_th = mid_dir_th[1].atan2(mid_dir_th[0]);
        let patch_ph = mid_dir_ph[1].atan2(mid_dir_ph[0]);

        let pick_signed_sweep = |a0: f64, a1: f64, a_mid: f64| -> f64 {
            let d_ccw = (a1 - a0).rem_euclid(tau);
            let d_cw = d_ccw - tau;
            let mid_from_a0 = (a_mid - a0).rem_euclid(tau);
            if mid_from_a0 <= d_ccw + 0.08 {
                d_ccw
            } else {
                d_cw
            }
        };

        let is_fillet_ring =
            (wt0.abs() - tau).abs() < 0.6 && (wt1.abs() - tau).abs() < 0.6 && wp0.abs() < 1.0;
        let is_pipe_elbow =
            (wp0.abs() - tau).abs() < 0.6 && (wp1.abs() - tau).abs() < 0.6 && wt0.abs() < 1.0;
        if !is_fillet_ring && !is_pipe_elbow {
            return None;
        }

        let r0: Vec<usize> = if (is_fillet_ring && wt0 > 0.0) || (is_pipe_elbow && wp0 > 0.0) {
            loops[0].clone()
        } else {
            loops[0].iter().copied().rev().collect()
        };
        let r1_raw: Vec<usize> = if (is_fillet_ring && wt1 > 0.0) || (is_pipe_elbow && wp1 > 0.0) {
            loops[1].clone()
        } else {
            loops[1].iter().copied().rev().collect()
        };
        let r1 = align_3d_rings(&mesh.verts, &r0, &r1_raw);

        let (t0_0, p0_0) = torus_angles(mesh.verts[r0[0]]);
        let (t1_0, p1_0) = torus_angles(mesh.verts[r1[0]]);
        let sweep = if is_fillet_ring {
            pick_signed_sweep(p0_0, p1_0, patch_ph)
        } else {
            pick_signed_sweep(t0_0, t1_0, patch_th)
        };
        if sweep.abs() <= 1e-4 {
            return None;
        }

        let mut chord_sum = 0.0_f64;
        for i in 0..m {
            chord_sum += 0.5
                * ((mesh.verts[r0[(i + 1) % m]] - mesh.verts[r0[i]]).len()
                    + (mesh.verts[r1[(i + 1) % m]] - mesh.verts[r1[i]]).len());
        }
        let h_ring = target_h
            .unwrap_or_else(|| (chord_sum / m as f64).max(diag / 24.0))
            .max(1e-6);
        let arc_len = if is_fillet_ring {
            minor_r * sweep.abs()
        } else {
            major_r * sweep.abs()
        };
        let k_steps = (arc_len / h_ring).round().clamp(1.0, 64.0) as usize;

        let mut rings = Vec::with_capacity(k_steps + 1);
        rings.push(r0.clone());
        for s in 1..k_steps {
            let t = s as f64 / k_steps as f64;
            let mut rr = Vec::with_capacity(m);
            for i in 0..m {
                let (th0, ph0) = torus_angles(mesh.verts[r0[i]]);
                let (th1, ph1) = torus_angles(mesh.verts[r1[i]]);
                let (th, ph) = if is_fillet_ring {
                    let dph = pick_signed_sweep(ph0, ph1, patch_ph);
                    (th0 + t * wrap_pi(th1 - th0), ph0 + t * dph)
                } else {
                    let dth = pick_signed_sweep(th0, th1, patch_th);
                    (th0 + t * dth, ph0 + t * wrap_pi(ph1 - ph0))
                };
                rr.push(push_new_vert(mesh, eval_torus(th, ph), has_colors, sample_col));
            }
            rings.push(rr);
        }
        rings.push(r1);

        let mut quads = Vec::with_capacity(m * k_steps);
        for r in 0..k_steps {
            for i in 0..m {
                let inext = (i + 1) % m;
                let raw_q = [
                    rings[r][i],
                    rings[r][inext],
                    rings[r + 1][inext],
                    rings[r + 1][i],
                ];
                let qc = (mesh.verts[raw_q[0]]
                    + mesh.verts[raw_q[1]]
                    + mesh.verts[raw_q[2]]
                    + mesh.verts[raw_q[3]])
                    * 0.25;
                let exp_n = surf.oriented_normal(qc, same_sense);
                quads.push(orient_quad_3d(&mesh.verts, raw_q, exp_n)?);
            }
        }
        return Some(quads);
    }

    if !loops.is_empty() {
        if let Some(quads) = pave_punctured_torus_or_elbow(
            mesh,
            comp,
            loops,
            surf,
            same_sense,
            center,
            ax,
            u_ax,
            v_ax,
            major_r,
            minor_r,
            diag,
            has_colors,
            sample_col,
        ) {
            return Some(quads);
        }
    }

    None
}

#[expect(clippy::too_many_arguments, reason = "internal punctured torus and tapped pipe-elbow paver")]
fn pave_punctured_torus_or_elbow(
    mesh: &mut Mesh,
    comp: &[usize],
    loops: &[Vec<usize>],
    surf: AnalyticSurface,
    same_sense: bool,
    center: Vec3,
    ax: Vec3,
    u_ax: Vec3,
    v_ax: Vec3,
    major_r: f64,
    minor_r: f64,
    diag: f64,
    has_colors: bool,
    sample_col: [f32; 4],
) -> Option<Vec<[usize; 4]>> {
    if major_r <= 1e-9 || minor_r <= 1e-9 {
        return None;
    }
    let tau = std::f64::consts::TAU;
    let eval_torus = |th: f64, ph: f64| -> Vec3 {
        let er = u_ax * th.cos() + v_ax * th.sin();
        center + er * (major_r + minor_r * ph.cos()) + ax * (minor_r * ph.sin())
    };
    let torus_angles = |p: Vec3| -> (f64, f64) {
        let d = p - center;
        let z = d.dot(ax);
        let r_vec = d - ax * z;
        (r_vec.dot(v_ax).atan2(r_vec.dot(u_ax)), z.atan2(r_vec.len() - major_r))
    };

    let mut end_minor_loops: Vec<(f64, Vec<usize>)> = Vec::new();
    let mut hole_loops: Vec<Vec<usize>> = Vec::new();
    for lp in loops {
        if lp.len() < 6 || !lp.len().is_multiple_of(2) {
            return None;
        }
        let mut wt = 0.0_f64;
        let mut wp = 0.0_f64;
        for i in 0..lp.len() {
            let (t0, p0) = torus_angles(mesh.verts[lp[i]]);
            let (t1, p1) = torus_angles(mesh.verts[lp[(i + 1) % lp.len()]]);
            wt += wrap_pi(t1 - t0);
            wp += wrap_pi(p1 - p0);
        }
        if (wp.abs() - tau).abs() < 0.6 && wt.abs() < 1.0 {
            end_minor_loops.push((wp, lp.clone()));
        } else if wt.abs() < 1.2 && wp.abs() < 1.2 {
            hole_loops.push(lp.clone());
        } else {
            return None;
        }
    }
    if hole_loops.is_empty() || ( !end_minor_loops.is_empty() && end_minor_loops.len() != 2 ) {
        return None;
    }

    let is_closed_torus = end_minor_loops.is_empty();
    let loop_center_tp = |lp: &[usize]| -> (f64, f64) {
        let mut ct = 0.0_f64;
        let mut st = 0.0_f64;
        let mut cp = 0.0_f64;
        let mut sp = 0.0_f64;
        for &vi in lp {
            let (t, p) = torus_angles(mesh.verts[vi]);
            ct += t.cos();
            st += t.sin();
            cp += p.cos();
            sp += p.sin();
        }
        (st.atan2(ct), sp.atan2(cp))
    };

    if is_closed_torus {
        let area: f64 = comp.iter().map(|&ti| mesh.tri_area(mesh.tris[ti])).sum();
        let full_area = 4.0 * std::f64::consts::PI * std::f64::consts::PI * major_r * minor_r;
        if area < 0.55 * full_area {
            return None;
        }
        let (th0_h, ph0_h) = loop_center_tp(&hole_loops[0]);
        let th_base = wrap_pi(th0_h - std::f64::consts::PI);
        let ph_base = wrap_pi(ph0_h - std::f64::consts::PI);
        let m_min = 24usize;
        let ratio = (major_r / minor_r).clamp(1.2, 12.0);
        let m_maj_raw = ((m_min as f64 * ratio).round() as usize).clamp(24, 64);
        let m_maj = m_maj_raw + (m_maj_raw & 1);
        let dph_col = tau / (m_min as f64);
        let dth_row = tau / (m_maj as f64);

        struct TorWin {
            c0: usize,
            dc: usize,
            r0: usize,
            dr: usize,
            th_c: f64,
            ph_c: f64,
            hole_vids: Vec<usize>,
        }
        let mut taken = vec![vec![false; m_maj]; m_min];
        let mut wins = Vec::with_capacity(hole_loops.len());
        for hlp in &hole_loops {
            let (th_c, ph_c) = loop_center_tp(hlp);
            let mut p_lo = f64::INFINITY;
            let mut p_hi = f64::NEG_INFINITY;
            let mut t_lo = f64::INFINITY;
            let mut t_hi = f64::NEG_INFINITY;
            for &vi in hlp {
                let (th, ph) = torus_angles(mesh.verts[vi]);
                let dp = wrap_pi(ph - ph_c);
                let dt = wrap_pi(th - th_c);
                p_lo = p_lo.min(dp);
                p_hi = p_hi.max(dp);
                t_lo = t_lo.min(dt);
                t_hi = t_hi.max(dt);
            }
            if p_hi - p_lo >= std::f64::consts::PI * 0.85
                || t_hi - t_lo >= std::f64::consts::PI * 0.85
            {
                return None;
            }
            let pad_p = 0.28 * dph_col;
            let pad_t = 0.28 * dth_row;
            let c0 = (((ph_c + p_lo - pad_p - ph_base).rem_euclid(tau) / dph_col).floor() as usize)
                % m_min;
            let c0_ph = ph_base + (c0 as f64) * dph_col;
            let end_p = wrap_pi((ph_c + p_hi + pad_p) - c0_ph).max((p_hi - p_lo) + 2.0 * pad_p);
            let dc = ((end_p / dph_col).ceil() as usize).clamp(2, m_min - 4);

            let r0 = (((th_c + t_lo - pad_t - th_base).rem_euclid(tau) / dth_row).floor() as usize)
                % m_maj;
            let r0_th = th_base + (r0 as f64) * dth_row;
            let end_t = wrap_pi((th_c + t_hi + pad_t) - r0_th).max((t_hi - t_lo) + 2.0 * pad_t);
            let dr = ((end_t / dth_row).ceil() as usize).clamp(2, m_maj - 4);

            for sc in 0..dc {
                let col = (c0 + sc) % m_min;
                for sr in 0..dr {
                    let row = (r0 + sr) % m_maj;
                    if taken[col][row] {
                        return None;
                    }
                    taken[col][row] = true;
                }
            }
            wins.push(TorWin {
                c0,
                dc,
                r0,
                dr,
                th_c,
                ph_c,
                hole_vids: hlp.clone(),
            });
        }

        // Expand each torus nozzle window symmetrically toward `m_hole`
        for win in &mut wins {
            let m_hole = win.hole_vids.len();
            let target_side = if m_hole.is_multiple_of(4) {
                m_hole / 4
            } else {
                usize::MAX
            };
            let mut p_lo = f64::INFINITY;
            let mut p_hi = f64::NEG_INFINITY;
            let mut t_lo = f64::INFINITY;
            let mut t_hi = f64::NEG_INFINITY;
            for &vi in &win.hole_vids {
                let (th, ph) = torus_angles(mesh.verts[vi]);
                p_lo = p_lo.min(wrap_pi(ph - win.ph_c));
                p_hi = p_hi.max(wrap_pi(ph - win.ph_c));
                t_lo = t_lo.min(wrap_pi(th - win.th_c));
                t_hi = t_hi.max(wrap_pi(th - win.th_c));
            }
            while 2 * (win.dc + win.dr) < m_hole {
                let ph_l = ph_base + (win.c0 as f64) * dph_col;
                let ph_r = ph_base + ((win.c0 + win.dc) as f64) * dph_col;
                let th_d = th_base + (win.r0 as f64) * dth_row;
                let th_u = th_base + ((win.r0 + win.dr) as f64) * dth_row;
                let over_c = if win.dc >= target_side { 1e3 * diag } else { 0.0 };
                let over_r = if win.dr >= target_side { 1e3 * diag } else { 0.0 };
                let clr_l = minor_r * wrap_pi((win.ph_c + p_lo) - ph_l) + over_c;
                let clr_r = minor_r * wrap_pi(ph_r - (win.ph_c + p_hi)) + over_c;
                let clr_d = major_r * wrap_pi((win.th_c + t_lo) - th_d) + over_r;
                let clr_u = major_r * wrap_pi(th_u - (win.th_c + t_hi)) + over_r;

                let can_l = win.dc + 3 <= m_min && {
                    let cp = (win.c0 + m_min - 1) % m_min;
                    let cb = (win.c0 + m_min - 2) % m_min;
                    (0..win.dr).all(|sr| {
                        let rr = (win.r0 + sr) % m_maj;
                        !taken[cp][rr] && !taken[cb][rr]
                    })
                };
                let can_r = win.dc + 3 <= m_min && {
                    let cn = (win.c0 + win.dc) % m_min;
                    let cb = (win.c0 + win.dc + 1) % m_min;
                    (0..win.dr).all(|sr| {
                        let rr = (win.r0 + sr) % m_maj;
                        !taken[cn][rr] && !taken[cb][rr]
                    })
                };
                let can_d = win.dr + 3 <= m_maj && {
                    let rp = (win.r0 + m_maj - 1) % m_maj;
                    let rb = (win.r0 + m_maj - 2) % m_maj;
                    (0..win.dc).all(|sc| {
                        let cc = (win.c0 + sc) % m_min;
                        !taken[cc][rp] && !taken[cc][rb]
                    })
                };
                let can_u = win.dr + 3 <= m_maj && {
                    let rn = (win.r0 + win.dr) % m_maj;
                    let rb = (win.r0 + win.dr + 1) % m_maj;
                    (0..win.dc).all(|sc| {
                        let cc = (win.c0 + sc) % m_min;
                        !taken[cc][rn] && !taken[cc][rb]
                    })
                };
                let cands = [
                    (0u8, can_l, clr_l),
                    (1u8, can_r, clr_r),
                    (2u8, can_d, clr_d),
                    (3u8, can_u, clr_u),
                ];
                let Some(&(dir, _, _)) = cands
                    .iter()
                    .filter(|c| c.1)
                    .min_by(|a, b| a.2.total_cmp(&b.2))
                else {
                    break;
                };
                match dir {
                    0 => {
                        let cp = (win.c0 + m_min - 1) % m_min;
                        for sr in 0..win.dr {
                            taken[cp][(win.r0 + sr) % m_maj] = true;
                        }
                        win.c0 = cp;
                        win.dc += 1;
                    }
                    1 => {
                        let cn = (win.c0 + win.dc) % m_min;
                        for sr in 0..win.dr {
                            taken[cn][(win.r0 + sr) % m_maj] = true;
                        }
                        win.dc += 1;
                    }
                    2 => {
                        let rp = (win.r0 + m_maj - 1) % m_maj;
                        for sc in 0..win.dc {
                            taken[(win.c0 + sc) % m_min][rp] = true;
                        }
                        win.r0 = rp;
                        win.dr += 1;
                    }
                    _ => {
                        let rn = (win.r0 + win.dr) % m_maj;
                        for sc in 0..win.dc {
                            taken[(win.c0 + sc) % m_min][rn] = true;
                        }
                        win.dr += 1;
                    }
                }
            }
        }

        let mut g_vid = vec![vec![NONE; m_maj]; m_min];
        let ensure_node = |col: usize, row: usize, gv: &mut [Vec<usize>], m_ref: &mut Mesh| -> usize {
            let c = col % m_min;
            let r = row % m_maj;
            if gv[c][r] != NONE {
                return gv[c][r];
            }
            let ph = ph_base + (c as f64) * dph_col;
            let th = th_base + (r as f64) * dth_row;
            let vid = push_new_vert(m_ref, eval_torus(th, ph), has_colors, sample_col);
            gv[c][r] = vid;
            vid
        };

        let mut out_quads = Vec::with_capacity(m_min * m_maj);
        for (c, col_taken) in taken.iter().enumerate() {
            for (r, &is_taken) in col_taken.iter().enumerate() {
                if is_taken {
                    continue;
                }
                let raw_q = [
                    ensure_node(c, r, &mut g_vid, mesh),
                    ensure_node(c + 1, r, &mut g_vid, mesh),
                    ensure_node(c + 1, r + 1, &mut g_vid, mesh),
                    ensure_node(c, r + 1, &mut g_vid, mesh),
                ];
                let qc = (mesh.verts[raw_q[0]]
                    + mesh.verts[raw_q[1]]
                    + mesh.verts[raw_q[2]]
                    + mesh.verts[raw_q[3]])
                    * 0.25;
                let exp_n = surf.oriented_normal(qc, same_sense);
                out_quads.push(orient_quad_3d(&mesh.verts, raw_q, exp_n)?);
            }
        }

        for win in &wins {
            let mut p_outer_vids = Vec::with_capacity(2 * (win.dc + win.dr));
            for sc in 0..win.dc {
                p_outer_vids.push(ensure_node(win.c0 + sc, win.r0, &mut g_vid, mesh));
            }
            for sr in 0..win.dr {
                p_outer_vids.push(ensure_node(win.c0 + win.dc, win.r0 + sr, &mut g_vid, mesh));
            }
            for sc in (1..=win.dc).rev() {
                p_outer_vids.push(ensure_node(win.c0 + sc, win.r0 + win.dr, &mut g_vid, mesh));
            }
            for sr in (1..=win.dr).rev() {
                p_outer_vids.push(ensure_node(win.c0, win.r0 + sr, &mut g_vid, mesh));
            }

            let to_iso = |p: Vec3| -> [f64; 2] {
                let (th, ph) = torus_angles(p);
                [minor_r * wrap_pi(ph - win.ph_c), major_r * wrap_pi(th - win.th_c)]
            };
            let mut pts_2d = Vec::with_capacity(p_outer_vids.len() + win.hole_vids.len() + 64);
            let mut fixed_vids = Vec::with_capacity(p_outer_vids.len() + win.hole_vids.len());
            let mut vid_to_lid = fx_map::<usize, usize>(p_outer_vids.len() + win.hole_vids.len());
            let mut reg = |vi: usize, pts: &mut Vec<[f64; 2]>, fv: &mut Vec<usize>| -> usize {
                if let Some(&l) = vid_to_lid.get(&vi) {
                    return l;
                }
                let l = fv.len();
                fv.push(vi);
                pts.push(to_iso(mesh.verts[vi]));
                vid_to_lid.insert(vi, l);
                l
            };
            let outer_local: Vec<usize> = p_outer_vids
                .iter()
                .map(|&vi| reg(vi, &mut pts_2d, &mut fixed_vids))
                .collect();
            let mut hole_local: Vec<usize> = win
                .hole_vids
                .iter()
                .map(|&vi| reg(vi, &mut pts_2d, &mut fixed_vids))
                .collect();
            let fixed_cnt = fixed_vids.len();

            let h_chk: Vec<[f64; 2]> = hole_local.iter().map(|&l| pts_2d[l]).collect();
            if signed_poly_area_2d(&h_chk) > 0.0 {
                hole_local.reverse();
            }
            let o_pts: Vec<[f64; 2]> = outer_local.iter().map(|&l| pts_2d[l]).collect();
            let h_pts: Vec<[f64; 2]> = hole_local.iter().map(|&l| pts_2d[l]).collect();
            let expected_area = signed_poly_area_2d(&o_pts) + signed_poly_area_2d(&h_pts);
            if expected_area <= 1e-12 {
                return None;
            }
            let mut exp_bdy_2d = Vec::with_capacity(outer_local.len() + hole_local.len());
            for i in 0..outer_local.len() {
                exp_bdy_2d.push(dir_edge_u64(
                    outer_local[i],
                    outer_local[(i + 1) % outer_local.len()],
                ));
            }
            for i in 0..hole_local.len() {
                exp_bdy_2d.push(dir_edge_u64(
                    hole_local[i],
                    hole_local[(i + 1) % hole_local.len()],
                ));
            }
            exp_bdy_2d.sort_unstable();

            let quads_2d = pave_single_hole_pocket_ogrid(&mut pts_2d, &outer_local, &hole_local, 1.0)?;
            winslow_fair_2d(&mut pts_2d, fixed_cnt, &quads_2d, 12);
            if !verify_2d_cap_quads(&pts_2d, &quads_2d, &exp_bdy_2d, expected_area) {
                return None;
            }
            let base_vid = mesh.verts.len();
            for &[u, v] in &pts_2d[fixed_cnt..] {
                let ph = win.ph_c + u / minor_r;
                let th = win.th_c + v / major_r;
                push_new_vert(mesh, eval_torus(th, ph), has_colors, sample_col);
            }
            let map_v = |lid: usize| -> usize {
                if lid < fixed_cnt {
                    fixed_vids[lid]
                } else {
                    base_vid + (lid - fixed_cnt)
                }
            };
            for &q in &quads_2d {
                let raw_q = [map_v(q[0]), map_v(q[1]), map_v(q[2]), map_v(q[3])];
                let qc = (mesh.verts[raw_q[0]]
                    + mesh.verts[raw_q[1]]
                    + mesh.verts[raw_q[2]]
                    + mesh.verts[raw_q[3]])
                    * 0.25;
                let exp_n = surf.oriented_normal(qc, same_sense);
                out_quads.push(orient_quad_3d(&mesh.verts, raw_q, exp_n)?);
            }
        }
        return Some(out_quads);
    }

    // Tapped Pipe Elbow (`arc_tube`): 2 `±2*pi` minor-circle end rims + `B >= 1` local nozzle taps
    let m = end_minor_loops[0].1.len();
    if m < 12 || end_minor_loops[1].1.len() != m {
        return None;
    }
    let mut mid_dir_th = [0.0_f64, 0.0_f64];
    for &ti in comp {
        let t = mesh.tris[ti];
        let area = mesh.tri_area(t);
        let tc = (mesh.verts[t[0]] + mesh.verts[t[1]] + mesh.verts[t[2]]) * (1.0 / 3.0);
        let (th, _) = torus_angles(tc);
        mid_dir_th[0] += area * th.cos();
        mid_dir_th[1] += area * th.sin();
    }
    let patch_th = mid_dir_th[1].atan2(mid_dir_th[0]);
    let pick_signed_sweep = |a0: f64, a1: f64, a_mid: f64| -> f64 {
        let d_ccw = (a1 - a0).rem_euclid(tau);
        let d_cw = d_ccw - tau;
        if (a_mid - a0).rem_euclid(tau) <= d_ccw + 0.08 {
            d_ccw
        } else {
            d_cw
        }
    };
    let r0_ring: Vec<usize> = if end_minor_loops[0].0 > 0.0 {
        end_minor_loops[0].1.clone()
    } else {
        end_minor_loops[0].1.iter().copied().rev().collect()
    };
    let r1_raw: Vec<usize> = if end_minor_loops[1].0 > 0.0 {
        end_minor_loops[1].1.clone()
    } else {
        end_minor_loops[1].1.iter().copied().rev().collect()
    };
    let r1_ring = align_3d_rings(&mesh.verts, &r0_ring, &r1_raw);
    let (t0_0, ph_base) = torus_angles(mesh.verts[r0_ring[0]]);
    let (t1_0, _) = torus_angles(mesh.verts[r1_ring[0]]);
    let sweep = pick_signed_sweep(t0_0, t1_0, patch_th);
    if sweep.abs() <= 1e-4 {
        return None;
    }
    let h_ring = tau * minor_r / (m as f64);
    let k_raw = ((major_r * sweep.abs()) / h_ring.max(diag / 24.0))
        .round()
        .clamp(6.0, 48.0) as usize;
    let k_steps = (k_raw + (k_raw & 1)).clamp(6, 48);
    let dph_col = tau / (m as f64);
    let ds_row = sweep.abs() / (k_steps as f64);
    let sw_sign = sweep.signum();

    struct ElbowWin {
        c0: usize,
        dc: usize,
        s0: usize,
        s1: usize,
        th_c: f64,
        ph_c: f64,
        hole_vids: Vec<usize>,
    }
    let mut cell_taken = vec![vec![false; k_steps]; m];
    let mut wins = Vec::with_capacity(hole_loops.len());
    for hlp in &hole_loops {
        let (th_c, ph_c) = loop_center_tp(hlp);
        let mut p_lo = f64::INFINITY;
        let mut p_hi = f64::NEG_INFINITY;
        let mut s_lo = f64::INFINITY;
        let mut s_hi = f64::NEG_INFINITY;
        for &vi in hlp {
            let (th, ph) = torus_angles(mesh.verts[vi]);
            p_lo = p_lo.min(wrap_pi(ph - ph_c));
            p_hi = p_hi.max(wrap_pi(ph - ph_c));
            let s_off = wrap_pi(th - t0_0) * sw_sign;
            let s_pos = if s_off < -0.2 { s_off + tau } else { s_off };
            s_lo = s_lo.min(s_pos);
            s_hi = s_hi.max(s_pos);
        }
        let pad_p = 0.28 * dph_col;
        let pad_s = 0.28 * ds_row;
        let c0 = (((ph_c + p_lo - pad_p - ph_base).rem_euclid(tau) / dph_col).floor() as usize) % m;
        let c0_ph = ph_base + (c0 as f64) * dph_col;
        let end_p = wrap_pi((ph_c + p_hi + pad_p) - c0_ph).max((p_hi - p_lo) + 2.0 * pad_p);
        let dc = ((end_p / dph_col).ceil() as usize).clamp(2, m - 2);
        let s0 = (((s_lo - pad_s) / ds_row).floor().max(1.0) as usize).min(k_steps - 3);
        let s1 = (((s_hi + pad_s) / ds_row).ceil().max((s0 + 2) as f64) as usize).min(k_steps - 1);
        for sc in 0..dc {
            let col = (c0 + sc) % m;
            for taken_cell in &mut cell_taken[col][s0..s1] {
                if *taken_cell {
                    return None;
                }
                *taken_cell = true;
            }
        }
        wins.push(ElbowWin {
            c0,
            dc,
            s0,
            s1,
            th_c,
            ph_c,
            hole_vids: hlp.clone(),
        });
    }

    for win in &mut wins {
        let m_hole = win.hole_vids.len();
        let target_side = if m_hole.is_multiple_of(4) {
            m_hole / 4
        } else {
            usize::MAX
        };
        while 2 * (win.dc + (win.s1 - win.s0)) < m_hole {
            let can_l = win.dc + 2 <= m && {
                let cp = (win.c0 + m - 1) % m;
                cell_taken[cp][win.s0..win.s1].iter().all(|&t| !t)
            };
            let can_r = win.dc + 2 <= m && {
                let cn = (win.c0 + win.dc) % m;
                cell_taken[cn][win.s0..win.s1].iter().all(|&t| !t)
            };
            let can_d = win.s0 > 1
                && (0..win.dc).all(|sc| !cell_taken[(win.c0 + sc) % m][win.s0 - 1]);
            let can_u = win.s1 + 1 < k_steps
                && (0..win.dc).all(|sc| !cell_taken[(win.c0 + sc) % m][win.s1]);
            let over_c = if win.dc >= target_side { 1000usize } else { 0 };
            let over_s = if (win.s1 - win.s0) >= target_side {
                1000usize
            } else {
                0
            };
            let cands = [
                (0u8, can_l, win.dc + over_c),
                (1u8, can_r, win.dc + over_c),
                (2u8, can_d, (win.s1 - win.s0) + over_s),
                (3u8, can_u, (win.s1 - win.s0) + over_s),
            ];
            let Some(&(dir, _, _)) = cands.iter().filter(|c| c.1).min_by_key(|c| c.2) else {
                break;
            };
            match dir {
                0 => {
                    let cp = (win.c0 + m - 1) % m;
                    for t in &mut cell_taken[cp][win.s0..win.s1] {
                        *t = true;
                    }
                    win.c0 = cp;
                    win.dc += 1;
                }
                1 => {
                    let cn = (win.c0 + win.dc) % m;
                    for t in &mut cell_taken[cn][win.s0..win.s1] {
                        *t = true;
                    }
                    win.dc += 1;
                }
                2 => {
                    win.s0 -= 1;
                    for sc in 0..win.dc {
                        cell_taken[(win.c0 + sc) % m][win.s0] = true;
                    }
                }
                _ => {
                    for sc in 0..win.dc {
                        cell_taken[(win.c0 + sc) % m][win.s1] = true;
                    }
                    win.s1 += 1;
                }
            }
        }
    }

    let mut g_vid = vec![vec![NONE; k_steps + 1]; m];
    for i in 0..m {
        g_vid[i][0] = r0_ring[i];
        g_vid[i][k_steps] = r1_ring[i];
    }
    let ensure_elbow_node =
        |col: usize, row: usize, gv: &mut [Vec<usize>], m_ref: &mut Mesh| -> usize {
            let c = col % m;
            if gv[c][row] != NONE {
                return gv[c][row];
            }
            let t = row as f64 / k_steps as f64;
            let (th0, ph0) = torus_angles(m_ref.verts[r0_ring[c]]);
            let (th1, ph1) = torus_angles(m_ref.verts[r1_ring[c]]);
            let dth = pick_signed_sweep(th0, th1, patch_th);
            let vid = push_new_vert(
                m_ref,
                eval_torus(th0 + t * dth, ph0 + t * wrap_pi(ph1 - ph0)),
                has_colors,
                sample_col,
            );
            gv[c][row] = vid;
            vid
        };

    let mut out_quads = Vec::new();
    for (col, col_taken) in cell_taken.iter().enumerate() {
        for (row, &is_taken) in col_taken.iter().enumerate() {
            if is_taken {
                continue;
            }
            let raw_q = [
                ensure_elbow_node(col, row, &mut g_vid, mesh),
                ensure_elbow_node(col + 1, row, &mut g_vid, mesh),
                ensure_elbow_node(col + 1, row + 1, &mut g_vid, mesh),
                ensure_elbow_node(col, row + 1, &mut g_vid, mesh),
            ];
            let qc = (mesh.verts[raw_q[0]]
                + mesh.verts[raw_q[1]]
                + mesh.verts[raw_q[2]]
                + mesh.verts[raw_q[3]])
                * 0.25;
            let exp_n = surf.oriented_normal(qc, same_sense);
            out_quads.push(orient_quad_3d(&mesh.verts, raw_q, exp_n)?);
        }
    }

    for win in &wins {
        let mut p_outer_vids = Vec::with_capacity(2 * (win.dc + (win.s1 - win.s0)));
        for sc in 0..win.dc {
            p_outer_vids.push(ensure_elbow_node(win.c0 + sc, win.s0, &mut g_vid, mesh));
        }
        for sr in win.s0..win.s1 {
            p_outer_vids.push(ensure_elbow_node(win.c0 + win.dc, sr, &mut g_vid, mesh));
        }
        for sc in (1..=win.dc).rev() {
            p_outer_vids.push(ensure_elbow_node(win.c0 + sc, win.s1, &mut g_vid, mesh));
        }
        for sr in ((win.s0 + 1)..=win.s1).rev() {
            p_outer_vids.push(ensure_elbow_node(win.c0, sr, &mut g_vid, mesh));
        }

        let to_iso = |p: Vec3| -> [f64; 2] {
            let (th, ph) = torus_angles(p);
            [
                minor_r * wrap_pi(ph - win.ph_c),
                major_r * wrap_pi(th - win.th_c) * sw_sign,
            ]
        };
        let mut pts_2d = Vec::with_capacity(p_outer_vids.len() + win.hole_vids.len() + 64);
        let mut fixed_vids = Vec::with_capacity(p_outer_vids.len() + win.hole_vids.len());
        let mut vid_to_lid = fx_map::<usize, usize>(p_outer_vids.len() + win.hole_vids.len());
        let mut reg = |vi: usize, pts: &mut Vec<[f64; 2]>, fv: &mut Vec<usize>| -> usize {
            if let Some(&l) = vid_to_lid.get(&vi) {
                return l;
            }
            let l = fv.len();
            fv.push(vi);
            pts.push(to_iso(mesh.verts[vi]));
            vid_to_lid.insert(vi, l);
            l
        };
        let outer_local: Vec<usize> = p_outer_vids
            .iter()
            .map(|&vi| reg(vi, &mut pts_2d, &mut fixed_vids))
            .collect();
        let mut hole_local: Vec<usize> = win
            .hole_vids
            .iter()
            .map(|&vi| reg(vi, &mut pts_2d, &mut fixed_vids))
            .collect();
        let fixed_cnt = fixed_vids.len();
        let h_chk: Vec<[f64; 2]> = hole_local.iter().map(|&l| pts_2d[l]).collect();
        if signed_poly_area_2d(&h_chk) > 0.0 {
            hole_local.reverse();
        }
        let o_pts: Vec<[f64; 2]> = outer_local.iter().map(|&l| pts_2d[l]).collect();
        let h_pts: Vec<[f64; 2]> = hole_local.iter().map(|&l| pts_2d[l]).collect();
        let expected_area = signed_poly_area_2d(&o_pts) + signed_poly_area_2d(&h_pts);
        if expected_area <= 1e-12 {
            return None;
        }
        let mut exp_bdy_2d = Vec::with_capacity(outer_local.len() + hole_local.len());
        for i in 0..outer_local.len() {
            exp_bdy_2d.push(dir_edge_u64(
                outer_local[i],
                outer_local[(i + 1) % outer_local.len()],
            ));
        }
        for i in 0..hole_local.len() {
            exp_bdy_2d.push(dir_edge_u64(
                hole_local[i],
                hole_local[(i + 1) % hole_local.len()],
            ));
        }
        exp_bdy_2d.sort_unstable();

        let quads_2d = pave_single_hole_pocket_ogrid(&mut pts_2d, &outer_local, &hole_local, 1.0)?;
        winslow_fair_2d(&mut pts_2d, fixed_cnt, &quads_2d, 12);
        if !verify_2d_cap_quads(&pts_2d, &quads_2d, &exp_bdy_2d, expected_area) {
            return None;
        }
        let base_vid = mesh.verts.len();
        for &[u, v] in &pts_2d[fixed_cnt..] {
            let ph = win.ph_c + u / minor_r;
            let th = win.th_c + (v / major_r) * sw_sign;
            push_new_vert(mesh, eval_torus(th, ph), has_colors, sample_col);
        }
        let map_v = |lid: usize| -> usize {
            if lid < fixed_cnt {
                fixed_vids[lid]
            } else {
                base_vid + (lid - fixed_cnt)
            }
        };
        for &q in &quads_2d {
            let raw_q = [map_v(q[0]), map_v(q[1]), map_v(q[2]), map_v(q[3])];
            let qc = (mesh.verts[raw_q[0]]
                + mesh.verts[raw_q[1]]
                + mesh.verts[raw_q[2]]
                + mesh.verts[raw_q[3]])
                * 0.25;
            let exp_n = surf.oriented_normal(qc, same_sense);
            out_quads.push(orient_quad_3d(&mesh.verts, raw_q, exp_n)?);
        }
    }
    Some(out_quads)
}

// ============================================================================
// 3. Cylinder & Cone Paver (Bands, Pointed Cones, Cross-Drilled Pipes, Fillets)
// ============================================================================

#[expect(clippy::too_many_arguments, reason = "internal cylinder/cone patch paver")]
fn pave_cylinder_or_cone_patch(
    mesh: &mut Mesh,
    comp: &[usize],
    loops: &[Vec<usize>],
    surf: AnalyticSurface,
    same_sense: bool,
    diag: f64,
    has_colors: bool,
    sample_col: [f32; 4],
    target_h: Option<f64>,
) -> Option<Vec<[usize; 4]>> {
    let (origin, axis, ref_dir) = match surf {
        AnalyticSurface::Cylinder {
            origin,
            axis,
            ref_dir,
            ..
        }
        | AnalyticSurface::Cone {
            origin,
            axis,
            ref_dir,
            ..
        } => (origin, axis.norm(), ref_dir),
        _ => return None,
    };
    let u_ax = ortho_ref_dir(axis, Some(ref_dir));
    let v_ax = axis.cross(u_ax).norm();

    let radius_at_z = |z: f64| -> f64 {
        match surf {
            AnalyticSurface::Cylinder { radius, .. } => radius,
            AnalyticSurface::Cone {
                base_radius,
                semi_angle,
                ..
            } => (base_radius + z * semi_angle.tan()).max(0.0),
            _ => 0.0,
        }
    };
    let eval_surf = |th: f64, z: f64| -> Vec3 {
        let r = radius_at_z(z);
        origin + axis * z + (u_ax * th.cos() + v_ax * th.sin()) * r
    };
    let cyl_coords = |p: Vec3| -> (f64, f64, f64) {
        let d = p - origin;
        let z = d.dot(axis);
        let r_vec = d - axis * z;
        let r = r_vec.len();
        let th = r_vec.dot(v_ax).atan2(r_vec.dot(u_ax));
        (th, z, r)
    };

    // Subcase A: Pointed Cone (`loops.len() == 1` circular rim enclosing the `r = 0` cone apex!)
    if let AnalyticSurface::Cone {
        base_radius,
        semi_angle,
        ..
    } = surf
    {
        if loops.len() == 1 && loops[0].len() >= 8 && loops[0].len().is_multiple_of(2) {
            let rim = &loops[0];
            let z_apex = -base_radius / semi_angle.tan();
            let p_apex = origin + axis * z_apex;
            let has_apex = comp.iter().any(|&ti| {
                mesh.tris[ti]
                    .iter()
                    .any(|&vi| (mesh.verts[vi] - p_apex).len() <= 1e-3 * diag)
            });
            if has_apex {
                return pave_pointed_cone_apex_exact(
                    mesh,
                    rim,
                    surf,
                    same_sense,
                    p_apex,
                    axis,
                    semi_angle,
                    has_colors,
                    sample_col,
                );
            }
        }
    }

    // Subcase B: Full-360° Band / Frustum (`loops.len() == 2`, both wind ±2*pi around `axis`)
    if loops.len() == 2 {
        if let (Some(r0), Some(r1)) = (
            orient_loop_positive_theta(&mesh.verts, &loops[0], origin, axis, u_ax, v_ax),
            orient_loop_positive_theta(&mesh.verts, &loops[1], origin, axis, u_ax, v_ax),
        ) {
            let z0_mean: f64 = r0
                .iter()
                .map(|&vi| (mesh.verts[vi] - origin).dot(axis))
                .sum::<f64>()
                / (r0.len() as f64);
            let z1_mean: f64 = r1
                .iter()
                .map(|&vi| (mesh.verts[vi] - origin).dot(axis))
                .sum::<f64>()
                / (r1.len() as f64);
            let (ring_bot, ring_top) = if z0_mean <= z1_mean {
                (r0, r1)
            } else {
                (r1, r0)
            };

            if ring_bot.len() == ring_top.len() && ring_bot.len() >= 4 {
                let m = ring_bot.len();
                let ring_top = align_rings_by_theta(&mesh.verts, &ring_bot, &ring_top, origin, axis, u_ax, v_ax);
                let mut gen_sum = 0.0_f64;
                let mut chord_sum = 0.0_f64;
                for i in 0..m {
                    let (_, z0, _) = cyl_coords(mesh.verts[ring_bot[i]]);
                    let (_, z1, _) = cyl_coords(mesh.verts[ring_top[i]]);
                    if z1 <= z0 + 1e-6 * diag {
                        return None;
                    }
                    gen_sum += (mesh.verts[ring_top[i]] - mesh.verts[ring_bot[i]]).len();
                    chord_sum += 0.5
                        * ((mesh.verts[ring_bot[(i + 1) % m]] - mesh.verts[ring_bot[i]]).len()
                            + (mesh.verts[ring_top[(i + 1) % m]] - mesh.verts[ring_top[i]]).len());
                }
                let h_target = target_h
                    .unwrap_or_else(|| (chord_sum / m as f64).max(diag / 20.0))
                    .max(1e-6);
                let k_ax = ((gen_sum / m as f64) / h_target).round().clamp(1.0, 64.0) as usize;

                let mut rings = Vec::with_capacity(k_ax + 1);
                rings.push(ring_bot.clone());
                for s in 1..k_ax {
                    let t = s as f64 / k_ax as f64;
                    let mut rr = Vec::with_capacity(m);
                    for i in 0..m {
                        let (th0, z0, _) = cyl_coords(mesh.verts[ring_bot[i]]);
                        let (th1, z1, _) = cyl_coords(mesh.verts[ring_top[i]]);
                        let th = th0 + t * wrap_pi(th1 - th0);
                        let z = z0 * (1.0 - t) + z1 * t;
                        rr.push(push_new_vert(mesh, eval_surf(th, z), has_colors, sample_col));
                    }
                    rings.push(rr);
                }
                rings.push(ring_top);

                let mut quads = Vec::with_capacity(m * k_ax);
                for r in 0..k_ax {
                    for i in 0..m {
                        let inext = (i + 1) % m;
                        let raw_q = [
                            rings[r][i],
                            rings[r][inext],
                            rings[r + 1][inext],
                            rings[r + 1][i],
                        ];
                        let qc = (mesh.verts[raw_q[0]]
                            + mesh.verts[raw_q[1]]
                            + mesh.verts[raw_q[2]]
                            + mesh.verts[raw_q[3]])
                            * 0.25;
                        let exp_n = surf.oriented_normal(qc, same_sense);
                        quads.push(orient_quad_3d(&mesh.verts, raw_q, exp_n)?);
                    }
                }
                return Some(quads);
            } else if ring_bot.len() >= 6
                && ring_top.len() >= 6
                && (ring_bot.len() + ring_top.len()).is_multiple_of(2)
            {
                // Mismatched-count 360° saddle band (e.g. `36 -> 44` cross-bore tubes on `cross_pipe`!):
                // Seamless Conformal Mercator-to-Annulus map + `1 -> 3` non-adjacent diamond transition!
                return pave_mismatched_360_band_mercator(
                    mesh,
                    &ring_bot,
                    &ring_top,
                    surf,
                    same_sense,
                    origin,
                    axis,
                    u_ax,
                    v_ax,
                    has_colors,
                    sample_col,
                );
            }
        }
    }

    // Subcase C: Cross-Drilled Full-360° Cylinder / Cone (`loops.len() >= 3`: 2 end rims + B cross-bore holes!)
    if loops.len() >= 3 {
        if let Some(quads) = pave_cross_drilled_360_band(
            mesh,
            loops,
            surf,
            same_sense,
            origin,
            axis,
            u_ax,
            v_ax,
            diag,
            has_colors,
            sample_col,
            target_h,
        ) {
            return Some(quads);
        }
    }

    // Subcase D: Partial Cylindrical / Conical Arc Panel (`loops.len() == 1`, e.g. 90° box fillet)
    if loops.len() == 1 && loops[0].len() >= 4 && loops[0].len().is_multiple_of(2) {
        return pave_partial_arc_panel(
            mesh,
            comp,
            &loops[0],
            surf,
            same_sense,
            origin,
            axis,
            u_ax,
            v_ax,
            has_colors,
            sample_col,
        );
    }

    None
}

#[expect(clippy::too_many_arguments, reason = "analytic pointed-cone apex-exact paver")]
fn pave_pointed_cone_apex_exact(
    mesh: &mut Mesh,
    rim: &[usize],
    surf: AnalyticSurface,
    same_sense: bool,
    p_apex: Vec3,
    axis: Vec3,
    semi_angle: f64,
    has_colors: bool,
    sample_col: [f32; 4],
) -> Option<Vec<[usize; 4]>> {
    let m = rim.len();
    let mut z_rel_sum = 0.0_f64;
    for &vi in rim {
        z_rel_sum += (mesh.verts[vi] - p_apex).dot(axis);
    }
    let z_sign = if z_rel_sum >= 0.0 { 1.0 } else { -1.0 };
    let tan_sa = semi_angle.tan().max(1e-7);

    let u_cone = ortho_ref_dir(axis, None);
    let mut v2 = axis.cross(u_cone).norm();
    let mut pts_2d: Vec<[f64; 2]> = rim
        .iter()
        .map(|&vi| {
            let d = mesh.verts[vi] - p_apex;
            [d.dot(u_cone), d.dot(v2)]
        })
        .collect();
    if signed_poly_area_2d(&pts_2d) < 0.0 {
        v2 = -v2;
        for (i, &vi) in rim.iter().enumerate() {
            let d = mesh.verts[vi] - p_apex;
            pts_2d[i] = [d.dot(u_cone), d.dot(v2)];
        }
    }
    let expected_area = signed_poly_area_2d(&pts_2d);
    if expected_area <= 1e-12 {
        return None;
    }
    let outer_local: Vec<usize> = (0..m).collect();
    let mut exp_bdy_2d: Vec<u64> = (0..m).map(|i| dir_edge_u64(i, (i + 1) % m)).collect();
    exp_bdy_2d.sort_unstable();

    // `pin_even_center_at_origin = true` guarantees an even `2k x 2k` core with a valence-4 vertex pinned at `(0, 0)`!
    let (quads_2d, apex_local_opt) = pave_disc_square_ogrid_2d(&mut pts_2d, &outer_local, true)?;
    let apex_local = apex_local_opt?;
    pts_2d[apex_local] = [0.0, 0.0];
    for _ in 0..3 {
        winslow_fair_2d(&mut pts_2d, m, &quads_2d, 4);
        pts_2d[apex_local] = [0.0, 0.0];
    }
    if !verify_2d_cap_quads(&pts_2d, &quads_2d, &exp_bdy_2d, expected_area) {
        return None;
    }

    // Reuse existing apex vertex in `mesh.verts` if one already sits at `p_apex`
    let existing_apex = mesh
        .verts
        .iter()
        .position(|&p| (p - p_apex).len_sq() <= 1e-12);
    let mut local_to_vid = vec![NONE; pts_2d.len()];
    local_to_vid[..m].copy_from_slice(rim);
    for lid in m..pts_2d.len() {
        if lid == apex_local {
            local_to_vid[lid] = existing_apex
                .unwrap_or_else(|| push_new_vert(mesh, p_apex, has_colors, sample_col));
        } else {
            let [x, y] = pts_2d[lid];
            let r = x.hypot(y);
            let p_3d = p_apex + u_cone * x + v2 * y + axis * (z_sign * r / tan_sa);
            local_to_vid[lid] = push_new_vert(mesh, p_3d, has_colors, sample_col);
        }
    }

    let mut out_quads = Vec::with_capacity(quads_2d.len());
    for &q in &quads_2d {
        let raw_q = [
            local_to_vid[q[0]],
            local_to_vid[q[1]],
            local_to_vid[q[2]],
            local_to_vid[q[3]],
        ];
        let qc = (mesh.verts[raw_q[0]]
            + mesh.verts[raw_q[1]]
            + mesh.verts[raw_q[2]]
            + mesh.verts[raw_q[3]])
            * 0.25;
        let exp_n = surf.oriented_normal(qc, same_sense);
        out_quads.push(orient_quad_3d(&mesh.verts, raw_q, exp_n)?);
    }
    Some(out_quads)
}

#[expect(clippy::too_many_arguments, reason = "internal Mercator transition band paver")]
fn pave_mismatched_360_band_mercator(
    mesh: &mut Mesh,
    ring_bot: &[usize],
    ring_top: &[usize],
    surf: AnalyticSurface,
    same_sense: bool,
    origin: Vec3,
    axis: Vec3,
    u_ax: Vec3,
    v_ax: Vec3,
    has_colors: bool,
    sample_col: [f32; 4],
) -> Option<Vec<[usize; 4]>> {
    let cyl_tzr = |p: Vec3| -> (f64, f64, f64) {
        let d = p - origin;
        let z = d.dot(axis);
        let rv = d - axis * z;
        (rv.dot(v_ax).atan2(rv.dot(u_ax)), z, rv.len())
    };
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    let mut r_sum = 0.0_f64;
    let tot_n = ring_bot.len() + ring_top.len();
    for &vi in ring_bot.iter().chain(ring_top.iter()) {
        let (_, z, r) = cyl_tzr(mesh.verts[vi]);
        z_min = z_min.min(z);
        z_max = z_max.max(z);
        r_sum += r;
    }
    let r_mean = (r_sum / tot_n as f64).max(1e-6);
    let dz = (z_max - z_min).max(1e-6);
    // Keep exponential annulus radius ratio bounded `[1.0, ~3.2]` for well-conditioned 2D fairness
    let s_scale = r_mean.max(dz / 1.15);

    let to_uv = |vi: usize| -> [f64; 2] {
        let (th, z, _) = cyl_tzr(mesh.verts[vi]);
        let rho = ((z - z_min) / s_scale).exp();
        [rho * th.cos(), rho * th.sin()]
    };

    let mut pts_2d = Vec::with_capacity(tot_n + 64);
    let mut fixed_vids = Vec::with_capacity(tot_n);
    // `ring_top` (higher z -> larger rho) is outer CCW; `ring_bot` reversed is inner CW hole!
    for &vi in ring_top {
        fixed_vids.push(vi);
        pts_2d.push(to_uv(vi));
    }
    let outer_local: Vec<usize> = (0..ring_top.len()).collect();
    let mut hole_cw_local = Vec::with_capacity(ring_bot.len());
    for &vi in ring_bot.iter().rev() {
        let lid = fixed_vids.len();
        fixed_vids.push(vi);
        pts_2d.push(to_uv(vi));
        hole_cw_local.push(lid);
    }
    let fixed_cnt = fixed_vids.len();

    let outer_pts: Vec<[f64; 2]> = outer_local.iter().map(|&i| pts_2d[i]).collect();
    let hole_pts: Vec<[f64; 2]> = hole_cw_local.iter().map(|&i| pts_2d[i]).collect();
    let expected_area = signed_poly_area_2d(&outer_pts) + signed_poly_area_2d(&hole_pts);
    if expected_area <= 1e-12 {
        return None;
    }
    let mut exp_bdy_2d = Vec::with_capacity(fixed_cnt);
    for i in 0..outer_local.len() {
        exp_bdy_2d.push(dir_edge_u64(
            outer_local[i],
            outer_local[(i + 1) % outer_local.len()],
        ));
    }
    for i in 0..hole_cw_local.len() {
        exp_bdy_2d.push(dir_edge_u64(
            hole_cw_local[i],
            hole_cw_local[(i + 1) % hole_cw_local.len()],
        ));
    }
    exp_bdy_2d.sort_unstable();

    let quads_2d = pave_single_hole_pocket_ogrid(&mut pts_2d, &outer_local, &hole_cw_local, 1.0)?;
    winslow_fair_2d(&mut pts_2d, fixed_cnt, &quads_2d, 12);
    if !verify_2d_cap_quads(&pts_2d, &quads_2d, &exp_bdy_2d, expected_area) {
        return None;
    }

    let radius_at_z = |z: f64| -> f64 {
        match surf {
            AnalyticSurface::Cylinder { radius, .. } => radius,
            AnalyticSurface::Cone {
                base_radius,
                semi_angle,
                ..
            } => (base_radius + z * semi_angle.tan()).max(0.0),
            _ => r_mean,
        }
    };
    let base_vid = mesh.verts.len();
    for &[x, y] in &pts_2d[fixed_cnt..] {
        let rho = x.hypot(y).max(1e-12);
        let th = y.atan2(x);
        let z = z_min + s_scale * rho.ln();
        let r = radius_at_z(z);
        let p_3d = origin + axis * z + (u_ax * th.cos() + v_ax * th.sin()) * r;
        push_new_vert(mesh, p_3d, has_colors, sample_col);
    }
    let map_v = |lid: usize| -> usize {
        if lid < fixed_cnt {
            fixed_vids[lid]
        } else {
            base_vid + (lid - fixed_cnt)
        }
    };

    let mut out_quads = Vec::with_capacity(quads_2d.len());
    for &q in &quads_2d {
        let raw_q = [map_v(q[0]), map_v(q[1]), map_v(q[2]), map_v(q[3])];
        let qc = (mesh.verts[raw_q[0]]
            + mesh.verts[raw_q[1]]
            + mesh.verts[raw_q[2]]
            + mesh.verts[raw_q[3]])
            * 0.25;
        let exp_n = surf.oriented_normal(qc, same_sense);
        out_quads.push(orient_quad_3d(&mesh.verts, raw_q, exp_n)?);
    }
    Some(out_quads)
}

/// Pave a full-360° `Cylinder` / `Cone` band punctured by `B >= 1` cross-drilled holes
/// (e.g. `cross_pipe`) using an isometric periodic `M x K_z` `(R * theta, z)` grid + decoupled
/// `pave_single_hole_pocket_ogrid` pockets around every cross-bore!
#[expect(clippy::too_many_arguments, reason = "internal periodic cross-drilled cylinder paver")]
fn pave_cross_drilled_360_band(
    mesh: &mut Mesh,
    loops: &[Vec<usize>],
    surf: AnalyticSurface,
    same_sense: bool,
    origin: Vec3,
    axis: Vec3,
    u_ax: Vec3,
    v_ax: Vec3,
    diag: f64,
    has_colors: bool,
    sample_col: [f32; 4],
    target_h: Option<f64>,
) -> Option<Vec<[usize; 4]>> {
    let tau = std::f64::consts::TAU;
    let cyl_tzr = |p: Vec3| -> (f64, f64, f64) {
        let d = p - origin;
        let z = d.dot(axis);
        let rv = d - axis * z;
        (rv.dot(v_ax).atan2(rv.dot(u_ax)), z, rv.len())
    };
    let radius_at_z = |z: f64| -> f64 {
        match surf {
            AnalyticSurface::Cylinder { radius, .. } => radius,
            AnalyticSurface::Cone {
                base_radius,
                semi_angle,
                ..
            } => (base_radius + z * semi_angle.tan()).max(0.0),
            _ => 0.0,
        }
    };

    let mut end_rings: Vec<(f64, Vec<usize>)> = Vec::new();
    let mut hole_loops: Vec<Vec<usize>> = Vec::new();
    for lp in loops {
        if let Some(pos_ring) = orient_loop_positive_theta(&mesh.verts, lp, origin, axis, u_ax, v_ax)
        {
            let zm = pos_ring
                .iter()
                .map(|&vi| (mesh.verts[vi] - origin).dot(axis))
                .sum::<f64>()
                / (pos_ring.len() as f64);
            end_rings.push((zm, pos_ring));
        } else {
            if lp.len() < 6 || !lp.len().is_multiple_of(2) {
                return None;
            }
            hole_loops.push(lp.clone());
        }
    }
    if end_rings.len() != 2 || hole_loops.is_empty() {
        return None;
    }
    end_rings.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (z_bot, ring_bot) = (&end_rings[0].0, &end_rings[0].1);
    let (z_top, ring_top_raw) = (&end_rings[1].0, &end_rings[1].1);
    let m = ring_bot.len();
    if m < 12 || ring_top_raw.len() != m || *z_top - *z_bot <= 1e-5 * diag {
        return None;
    }
    let ring_top = align_rings_by_theta(&mesh.verts, ring_bot, ring_top_raw, origin, axis, u_ax, v_ax);

    let r_mid = 0.5 * (radius_at_z(*z_bot) + radius_at_z(*z_top));
    if r_mid <= 1e-6 {
        return None;
    }
    let h_circ = tau * r_mid / (m as f64);
    let dz_span = *z_top - *z_bot;
    let h_ax = target_h
        .unwrap_or_else(|| h_circ.max(diag / 24.0))
        .max(dz_span / 40.0);
    let kz_raw = (dz_span / h_ax).round().clamp(4.0, 40.0) as usize;
    let kz = (kz_raw + (kz_raw & 1)).clamp(4, 40);
    let dth_col = tau / (m as f64);
    let dz_row = dz_span / (kz as f64);

    // Base grid azimuth `th_base` from `ring_bot[0]`
    let (th_base, _, _) = cyl_tzr(mesh.verts[ring_bot[0]]);
    // Verify `ring_bot` and `ring_top` are close to uniform `th_base + i * dth_col`
    for i in 0..m {
        let th_target = th_base + (i as f64) * dth_col;
        let (tb, zb, _) = cyl_tzr(mesh.verts[ring_bot[i]]);
        let (tt, zt, _) = cyl_tzr(mesh.verts[ring_top[i]]);
        if wrap_pi(tb - th_target).abs() > 0.65 * dth_col
            || wrap_pi(tt - th_target).abs() > 0.65 * dth_col
            || (zb - *z_bot).abs() > 0.25 * dz_row
            || (zt - *z_top).abs() > 0.25 * dz_row
        {
            return None;
        }
    }

    // Locate non-overlapping `[c_start .. c_start + dc] x [r0 .. r1]` grid windows for each cross-bore!
    struct HoleWindow {
        c0: usize,
        dc: usize,
        r0: usize,
        r1: usize,
        th_c: f64,
        hole_vids: Vec<usize>,
    }
    let mut cell_taken = vec![vec![false; kz]; m];
    let mut windows = Vec::with_capacity(hole_loops.len());

    for hlp in &hole_loops {
        let mut ths: Vec<f64> = hlp.iter().map(|&vi| cyl_tzr(mesh.verts[vi]).0).collect();
        ths.sort_by(f64::total_cmp);
        let mut max_gap = -1.0_f64;
        let mut gap_mid = 0.0_f64;
        for i in 0..ths.len() {
            let a = ths[i];
            let b = if i + 1 < ths.len() {
                ths[i + 1]
            } else {
                ths[0] + tau
            };
            let gap = b - a;
            if gap > max_gap {
                max_gap = gap;
                gap_mid = a + 0.5 * gap;
            }
        }
        // Place `th_c` diametrically opposite the widest empty angular ridge so even wide
        // (`> 180 deg`) lug-saddle cutouts never cross the `±pi` branch cut!
        if max_gap <= 2.1 * dth_col {
            return None;
        }
        let th_c = wrap_pi(gap_mid + std::f64::consts::PI);
        let mut u_min = f64::INFINITY;
        let mut u_max = f64::NEG_INFINITY;
        let mut hz_min = f64::INFINITY;
        let mut hz_max = f64::NEG_INFINITY;
        for &vi in hlp {
            let (th, z, _) = cyl_tzr(mesh.verts[vi]);
            let dth = wrap_pi(th - th_c);
            u_min = u_min.min(dth);
            u_max = u_max.max(dth);
            hz_min = hz_min.min(z);
            hz_max = hz_max.max(z);
        }
        if u_max - u_min >= tau - 2.1 * dth_col {
            return None;
        }
        let pad_th = 0.28 * dth_col;
        let pad_z = 0.28 * dz_row;
        let rel_lo = (th_c + u_min - pad_th - th_base).rem_euclid(tau);
        let c0 = (rel_lo / dth_col).floor() as usize % m;
        let span_th = (u_max - u_min) + 2.0 * pad_th;
        // trace exact covered columns starting from `c0`
        let c0_th = th_base + (c0 as f64) * dth_col;
        let end_off = ((th_c + u_max + pad_th) - c0_th).rem_euclid(tau).max(span_th);
        let dc = ((end_off / dth_col).ceil() as usize).clamp(2, m - 2);

        let r0 = (((hz_min - pad_z - *z_bot) / dz_row).floor().max(0.0) as usize).min(kz - 2);
        let r1 = (((hz_max + pad_z - *z_bot) / dz_row).ceil().max((r0 + 2) as f64) as usize).min(kz);
        if r1 <= r0 + 1 {
            return None;
        }

        for step_c in 0..dc {
            let col = (c0 + step_c) % m;
            for taken in &mut cell_taken[col][r0..r1] {
                if *taken {
                    return None; // Overlapping cross-bore windows
                }
                *taken = true;
            }
        }
        windows.push(HoleWindow {
            c0,
            dc,
            r0,
            r1,
            th_c,
            hole_vids: hlp.clone(),
        });
    }

    // Symmetrically expand each cross-bore grid window into adjacent unclaimed cells until its
    // outer perimeter `2 * (dc + (r1 - r0))` matches `hole_vids.len()`, eliminating `1 -> 3`
    // diamond dipoles so every cross-bore collar becomes a pure valence-4 concentric O-grid!
    for win in &mut windows {
        let m_hole = win.hole_vids.len();
        let mut hz_min = f64::INFINITY;
        let mut hz_max = f64::NEG_INFINITY;
        let mut u_min = f64::INFINITY;
        let mut u_max = f64::NEG_INFINITY;
        for &vi in &win.hole_vids {
            let (th, z, _) = cyl_tzr(mesh.verts[vi]);
            let dth = wrap_pi(th - win.th_c);
            u_min = u_min.min(dth);
            u_max = u_max.max(dth);
            hz_min = hz_min.min(z);
            hz_max = hz_max.max(z);
        }

        let target_side = if m_hole.is_multiple_of(4) {
            m_hole / 4
        } else {
            usize::MAX
        };

        while 2 * (win.dc + (win.r1 - win.r0)) < m_hole {
            // Evaluate clearance on all 4 sides `(left, right, down, up)` and expand the tightest free side,
            // keeping `dc == dr == m_hole / 4` square windows when room permits so dual loops align 1-to-1!
            let th_left = th_base + (win.c0 as f64) * dth_col;
            let th_right = th_base + ((win.c0 + win.dc) as f64) * dth_col;
            let over_c = if win.dc >= target_side { 1e3 * diag } else { 0.0 };
            let over_r = if (win.r1 - win.r0) >= target_side {
                1e3 * diag
            } else {
                0.0
            };
            let clr_left = r_mid * wrap_pi((win.th_c + u_min) - th_left) + over_c;
            let clr_right = r_mid * wrap_pi(th_right - (win.th_c + u_max)) + over_c;
            let clr_down = (hz_min - (*z_bot + (win.r0 as f64) * dz_row)) + over_r;
            let clr_up = ((*z_bot + (win.r1 as f64) * dz_row) - hz_max) + over_r;

            let can_left = win.dc + 2 <= m && {
                let c_prev = (win.c0 + m - 1) % m;
                let c_buf = (win.c0 + m - 2) % m;
                let r_lo = win.r0.saturating_sub(1);
                let r_hi = (win.r1 + 1).min(kz);
                cell_taken[c_prev][r_lo..r_hi].iter().all(|&t| !t)
                    && cell_taken[c_buf][win.r0..win.r1].iter().all(|&t| !t)
            };
            let can_right = win.dc + 2 <= m && {
                let c_nxt = (win.c0 + win.dc) % m;
                let c_buf = (win.c0 + win.dc + 1) % m;
                let r_lo = win.r0.saturating_sub(1);
                let r_hi = (win.r1 + 1).min(kz);
                cell_taken[c_nxt][r_lo..r_hi].iter().all(|&t| !t)
                    && cell_taken[c_buf][win.r0..win.r1].iter().all(|&t| !t)
            };
            let can_down = win.r0 >= 1 && (0..win.dc).all(|sc| !cell_taken[(win.c0 + sc) % m][win.r0 - 1]);
            let can_up = win.r1 < kz && (0..win.dc).all(|sc| !cell_taken[(win.c0 + sc) % m][win.r1]);

            let candidates = [
                (0u8, can_left, clr_left),
                (1u8, can_right, clr_right),
                (2u8, can_down, clr_down),
                (3u8, can_up, clr_up),
            ];
            let Some(&(dir, _, _)) = candidates
                .iter()
                .filter(|c| c.1)
                .min_by(|a, b| a.2.total_cmp(&b.2))
            else {
                break;
            };

            match dir {
                0 => {
                    let c_prev = (win.c0 + m - 1) % m;
                    for taken in &mut cell_taken[c_prev][win.r0..win.r1] {
                        *taken = true;
                    }
                    win.c0 = c_prev;
                    win.dc += 1;
                }
                1 => {
                    let c_nxt = (win.c0 + win.dc) % m;
                    for taken in &mut cell_taken[c_nxt][win.r0..win.r1] {
                        *taken = true;
                    }
                    win.dc += 1;
                }
                2 => {
                    win.r0 -= 1;
                    for sc in 0..win.dc {
                        cell_taken[(win.c0 + sc) % m][win.r0] = true;
                    }
                }
                _ => {
                    for sc in 0..win.dc {
                        cell_taken[(win.c0 + sc) % m][win.r1] = true;
                    }
                    win.r1 += 1;
                }
            }
        }
    }

    // Allocate periodic `m x (kz + 1)` grid vertex IDs (lazily for nodes on/outside pocket boundaries)
    let mut g_vid = vec![vec![NONE; kz + 1]; m];
    for i in 0..m {
        g_vid[i][0] = ring_bot[i];
        g_vid[i][kz] = ring_top[i];
    }
    let ensure_grid_node =
        |col: usize, row: usize, gv: &mut [Vec<usize>], m_ref: &mut Mesh| -> usize {
            let c = col % m;
            if gv[c][row] != NONE {
                return gv[c][row];
            }
            let t = row as f64 / kz as f64;
            let (th0, z0, _) = cyl_tzr(m_ref.verts[ring_bot[c]]);
            let (th1, z1, _) = cyl_tzr(m_ref.verts[ring_top[c]]);
            let th = th0 + t * wrap_pi(th1 - th0);
            let z = z0 * (1.0 - t) + z1 * t;
            let r = radius_at_z(z);
            let pos = origin + axis * z + (u_ax * th.cos() + v_ax * th.sin()) * r;
            let vid = push_new_vert(m_ref, pos, has_colors, sample_col);
            gv[c][row] = vid;
            vid
        };

    let mut out_quads = Vec::new();
    // 1. Emit all undisturbed cylinder grid quads outside `cell_taken`
    for (col, col_taken) in cell_taken.iter().enumerate() {
        let c_next = (col + 1) % m;
        for (row, &taken) in col_taken.iter().enumerate() {
            if taken {
                continue;
            }
            let v00 = ensure_grid_node(col, row, &mut g_vid, mesh);
            let v10 = ensure_grid_node(c_next, row, &mut g_vid, mesh);
            let v11 = ensure_grid_node(c_next, row + 1, &mut g_vid, mesh);
            let v01 = ensure_grid_node(col, row + 1, &mut g_vid, mesh);
            let raw_q = [v00, v10, v11, v01];
            let qc = (mesh.verts[v00] + mesh.verts[v10] + mesh.verts[v11] + mesh.verts[v01]) * 0.25;
            let exp_n = surf.oriented_normal(qc, same_sense);
            out_quads.push(orient_quad_3d(&mesh.verts, raw_q, exp_n)?);
        }
    }

    // 2. Pave each rectangular `[c0..c0+dc] x [r0..r1]` cross-bore pocket in isometric `(R * d_theta, z)`!
    for win in &windows {
        let mut p_outer_vids = Vec::with_capacity(2 * (win.dc + (win.r1 - win.r0)));
        for sc in 0..win.dc {
            p_outer_vids.push(ensure_grid_node(win.c0 + sc, win.r0, &mut g_vid, mesh));
        }
        for row in win.r0..win.r1 {
            p_outer_vids.push(ensure_grid_node(win.c0 + win.dc, row, &mut g_vid, mesh));
        }
        for sc in (1..=win.dc).rev() {
            p_outer_vids.push(ensure_grid_node(win.c0 + sc, win.r1, &mut g_vid, mesh));
        }
        for row in ((win.r0 + 1)..=win.r1).rev() {
            p_outer_vids.push(ensure_grid_node(win.c0, row, &mut g_vid, mesh));
        }

        let to_iso_2d = |p: Vec3| -> [f64; 2] {
            let (th, z, _) = cyl_tzr(p);
            [r_mid * wrap_pi(th - win.th_c), z]
        };

        let mut pts_2d = Vec::with_capacity(p_outer_vids.len() + win.hole_vids.len() + 64);
        let mut fixed_vids = Vec::with_capacity(p_outer_vids.len() + win.hole_vids.len());
        let mut vid_to_lid = fx_map::<usize, usize>(p_outer_vids.len() + win.hole_vids.len());
        let mut reg = |vi: usize, pts: &mut Vec<[f64; 2]>, fv: &mut Vec<usize>| -> usize {
            if let Some(&l) = vid_to_lid.get(&vi) {
                return l;
            }
            let l = fv.len();
            fv.push(vi);
            pts.push(to_iso_2d(mesh.verts[vi]));
            vid_to_lid.insert(vi, l);
            l
        };

        let outer_local: Vec<usize> = p_outer_vids
            .iter()
            .map(|&vi| reg(vi, &mut pts_2d, &mut fixed_vids))
            .collect();
        let mut hole_local: Vec<usize> = win
            .hole_vids
            .iter()
            .map(|&vi| reg(vi, &mut pts_2d, &mut fixed_vids))
            .collect();
        let fixed_cnt = fixed_vids.len();

        let hole_pts_chk: Vec<[f64; 2]> = hole_local.iter().map(|&l| pts_2d[l]).collect();
        if signed_poly_area_2d(&hole_pts_chk) > 0.0 {
            hole_local.reverse();
        }
        let outer_pts: Vec<[f64; 2]> = outer_local.iter().map(|&l| pts_2d[l]).collect();
        let hole_pts: Vec<[f64; 2]> = hole_local.iter().map(|&l| pts_2d[l]).collect();
        let expected_area = signed_poly_area_2d(&outer_pts) + signed_poly_area_2d(&hole_pts);
        if expected_area <= 1e-12 {
            return None;
        }

        let mut exp_bdy_2d = Vec::with_capacity(outer_local.len() + hole_local.len());
        for i in 0..outer_local.len() {
            exp_bdy_2d.push(dir_edge_u64(
                outer_local[i],
                outer_local[(i + 1) % outer_local.len()],
            ));
        }
        for i in 0..hole_local.len() {
            exp_bdy_2d.push(dir_edge_u64(
                hole_local[i],
                hole_local[(i + 1) % hole_local.len()],
            ));
        }
        exp_bdy_2d.sort_unstable();

        let quads_2d =
            if let Some(q_og) = pave_single_hole_pocket_ogrid(&mut pts_2d, &outer_local, &hole_local, 1.0) {
                q_og
            } else {
                pave_2d_pocket_all_quads(&mut pts_2d, &outer_local, &[hole_local], h_circ)?
            };
        winslow_fair_2d(&mut pts_2d, fixed_cnt, &quads_2d, 12);
        if !verify_2d_cap_quads(&pts_2d, &quads_2d, &exp_bdy_2d, expected_area) {
            return None;
        }

        let base_vid = mesh.verts.len();
        for &[u_iso, z] in &pts_2d[fixed_cnt..] {
            let th = win.th_c + u_iso / r_mid;
            let r = radius_at_z(z);
            let p_3d = origin + axis * z + (u_ax * th.cos() + v_ax * th.sin()) * r;
            push_new_vert(mesh, p_3d, has_colors, sample_col);
        }
        let map_v = |lid: usize| -> usize {
            if lid < fixed_cnt {
                fixed_vids[lid]
            } else {
                base_vid + (lid - fixed_cnt)
            }
        };
        for &q in &quads_2d {
            let raw_q = [map_v(q[0]), map_v(q[1]), map_v(q[2]), map_v(q[3])];
            let qc = (mesh.verts[raw_q[0]]
                + mesh.verts[raw_q[1]]
                + mesh.verts[raw_q[2]]
                + mesh.verts[raw_q[3]])
                * 0.25;
            let exp_n = surf.oriented_normal(qc, same_sense);
            out_quads.push(orient_quad_3d(&mesh.verts, raw_q, exp_n)?);
        }
    }

    Some(out_quads)
}

#[expect(clippy::too_many_arguments, reason = "internal partial arc panel paver")]
fn pave_partial_arc_panel(
    mesh: &mut Mesh,
    comp: &[usize],
    exp_lp: &[usize],
    surf: AnalyticSurface,
    same_sense: bool,
    origin: Vec3,
    axis: Vec3,
    u_ax: Vec3,
    v_ax: Vec3,
    has_colors: bool,
    sample_col: [f32; 4],
) -> Option<Vec<[usize; 4]>> {
    let cyl_tzr = |p: Vec3| -> (f64, f64, f64) {
        let d = p - origin;
        let z = d.dot(axis);
        let rv = d - axis * z;
        (rv.dot(v_ax).atan2(rv.dot(u_ax)), z, rv.len())
    };
    let radius_at_z = |z: f64| -> f64 {
        match surf {
            AnalyticSurface::Cylinder { radius, .. } => radius,
            AnalyticSurface::Cone {
                base_radius,
                semi_angle,
                ..
            } => (base_radius + z * semi_angle.tan()).max(0.0),
            _ => 0.0,
        }
    };

    // Circular mean azimuth of patch centroids to unwrap `theta` without branch cuts
    let mut cs = 0.0_f64;
    let mut sn = 0.0_f64;
    let mut r_sum = 0.0_f64;
    let mut r_cnt = 0usize;
    for &ti in comp {
        let t = mesh.tris[ti];
        let tc = (mesh.verts[t[0]] + mesh.verts[t[1]] + mesh.verts[t[2]]) * (1.0 / 3.0);
        let (th, _, r) = cyl_tzr(tc);
        cs += th.cos();
        sn += th.sin();
        r_sum += r;
        r_cnt += 1;
    }
    let th_ref = sn.atan2(cs);
    let r_mean = (r_sum / r_cnt.max(1) as f64).max(1e-6);

    let mut u_sign = 1.0_f64;
    let mut uv_pts: Vec<[f64; 2]> = exp_lp
        .iter()
        .map(|&vi| {
            let (th, z, _) = cyl_tzr(mesh.verts[vi]);
            [u_sign * r_mean * wrap_pi(th - th_ref), z]
        })
        .collect();
    if signed_poly_area_2d(&uv_pts) < 0.0 {
        u_sign = -1.0;
        for p in &mut uv_pts {
            p[0] = -p[0];
        }
    }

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
    if w <= 1e-6 || h <= 1e-6 || (w / r_mean) > 1.90 * std::f64::consts::PI {
        return None;
    }
    let tol = 1.5e-3 * (w + h);
    let lift_uv = |u: f64, z: f64| -> Vec3 {
        let th = th_ref + (u_sign * u) / r_mean;
        let r = radius_at_z(z);
        origin + axis * z + (u_ax * th.cos() + v_ax * th.sin()) * r
    };

    // Fast path: 4-corner `(theta, z)` rectangular arc panel (e.g. 90° vertical fillet on `box_fillet`!)
    if let Some(c00) = uv_pts
        .iter()
        .position(|&p| (p[0] - u_min).hypot(p[1] - v_min) <= tol)
    {
        let mut rot_v = Vec::with_capacity(exp_lp.len());
        rot_v.extend_from_slice(&exp_lp[c00..]);
        rot_v.extend_from_slice(&exp_lp[..c00]);
        let mut rot_uv = Vec::with_capacity(uv_pts.len());
        rot_uv.extend_from_slice(&uv_pts[c00..]);
        rot_uv.extend_from_slice(&uv_pts[..c00]);

        let c10 = rot_uv
            .iter()
            .position(|&p| (p[0] - u_max).hypot(p[1] - v_min) <= tol);
        let c11 = rot_uv
            .iter()
            .position(|&p| (p[0] - u_max).hypot(p[1] - v_max) <= tol);
        let c01 = rot_uv
            .iter()
            .position(|&p| (p[0] - u_min).hypot(p[1] - v_max) <= tol);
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

                    let uv_of_vid = |verts_arr: &[Vec3], vi: usize| -> [f64; 2] {
                        let (th, z, _) = cyl_tzr(verts_arr[vi]);
                        [u_sign * r_mean * wrap_pi(th - th_ref), z]
                    };
                    let p00 = uv_of_vid(&mesh.verts, bot[0]);
                    let p10 = uv_of_vid(&mesh.verts, bot[ku]);
                    let p11 = uv_of_vid(&mesh.verts, top[ku]);
                    let p01 = uv_of_vid(&mesh.verts, top[0]);

                    let mut grid = vec![vec![NONE; kv + 1]; ku + 1];
                    for i in 0..=ku {
                        grid[i][0] = bot[i];
                        grid[i][kv] = top[i];
                    }
                    grid[0][..=kv].copy_from_slice(&left[..=kv]);
                    grid[ku][..=kv].copy_from_slice(&right[..=kv]);

                    for i in 1..ku {
                        let s = i as f64 / ku as f64;
                        let pb = uv_of_vid(&mesh.verts, bot[i]);
                        let pt = uv_of_vid(&mesh.verts, top[i]);
                        for j in 1..kv {
                            let t = j as f64 / kv as f64;
                            let pl = uv_of_vid(&mesh.verts, left[j]);
                            let pr = uv_of_vid(&mesh.verts, right[j]);
                            let mut uv_c = [0.0; 2];
                            for k in 0..2 {
                                let bil = p00[k] * ((1.0 - s) * (1.0 - t))
                                    + p10[k] * (s * (1.0 - t))
                                    + p11[k] * (s * t)
                                    + p01[k] * ((1.0 - s) * t);
                                uv_c[k] = pb[k] * (1.0 - t) + pt[k] * t + pl[k] * (1.0 - s)
                                    + pr[k] * s
                                    - bil;
                            }
                            grid[i][j] = push_new_vert(
                                mesh,
                                lift_uv(uv_c[0], uv_c[1]),
                                has_colors,
                                sample_col,
                            );
                        }
                    }

                    let mut quads = Vec::with_capacity(ku * kv);
                    for i in 0..ku {
                        for j in 0..kv {
                            let raw_q = [
                                grid[i][j],
                                grid[i + 1][j],
                                grid[i + 1][j + 1],
                                grid[i][j + 1],
                            ];
                            let qc = (mesh.verts[raw_q[0]]
                                + mesh.verts[raw_q[1]]
                                + mesh.verts[raw_q[2]]
                                + mesh.verts[raw_q[3]])
                                * 0.25;
                            let exp_n = surf.oriented_normal(qc, same_sense);
                            quads.push(orient_quad_3d(&mesh.verts, raw_q, exp_n)?);
                        }
                    }
                    return Some(quads);
                }
            }
        }
    }

    // General even-perimeter partial cylinder/cone arc domain
    let fixed_cnt = exp_lp.len();
    let outer_local: Vec<usize> = (0..fixed_cnt).collect();
    let expected_area = signed_poly_area_2d(&uv_pts);
    if expected_area <= 1e-12 {
        return None;
    }
    let mut exp_bdy_2d: Vec<u64> = (0..fixed_cnt)
        .map(|i| dir_edge_u64(i, (i + 1) % fixed_cnt))
        .collect();
    exp_bdy_2d.sort_unstable();
    let h_est = ((w + h) / (fixed_cnt as f64 * 0.5)).max(1e-4);
    let quads_2d = pave_2d_pocket_all_quads(&mut uv_pts, &outer_local, &[], h_est)?;
    winslow_fair_2d(&mut uv_pts, fixed_cnt, &quads_2d, 8);
    if !verify_2d_cap_quads(&uv_pts, &quads_2d, &exp_bdy_2d, expected_area) {
        return None;
    }
    let base_vid = mesh.verts.len();
    for &[u, z] in &uv_pts[fixed_cnt..] {
        push_new_vert(mesh, lift_uv(u, z), has_colors, sample_col);
    }
    let map_v = |lid: usize| -> usize {
        if lid < fixed_cnt {
            exp_lp[lid]
        } else {
            base_vid + (lid - fixed_cnt)
        }
    };
    let mut out_quads = Vec::with_capacity(quads_2d.len());
    for &q in &quads_2d {
        let raw_q = [map_v(q[0]), map_v(q[1]), map_v(q[2]), map_v(q[3])];
        let qc = (mesh.verts[raw_q[0]]
            + mesh.verts[raw_q[1]]
            + mesh.verts[raw_q[2]]
            + mesh.verts[raw_q[3]])
            * 0.25;
        let exp_n = surf.oriented_normal(qc, same_sense);
        out_quads.push(orient_quad_3d(&mesh.verts, raw_q, exp_n)?);
    }
    Some(out_quads)
}

// ============================================================================
// Ring Orientation & Alignment Helpers
// ============================================================================

/// Check if `lp` winds monotonically `±2*pi` around `axis`, and return it oriented in `+theta`.
fn orient_loop_positive_theta(
    verts: &[Vec3],
    lp: &[usize],
    origin: Vec3,
    axis: Vec3,
    u_ax: Vec3,
    v_ax: Vec3,
) -> Option<Vec<usize>> {
    if lp.len() < 4 {
        return None;
    }
    let theta_of = |vi: usize| -> Option<f64> {
        let d = verts[vi] - origin;
        let rv = d - axis * d.dot(axis);
        if rv.len_sq() <= 1e-18 {
            return None;
        }
        Some(rv.dot(v_ax).atan2(rv.dot(u_ax)))
    };
    let mut ths = Vec::with_capacity(lp.len());
    for &vi in lp {
        ths.push(theta_of(vi)?);
    }
    let mut pos_steps = 0usize;
    let mut neg_steps = 0usize;
    let mut sum = 0.0_f64;
    for i in 0..ths.len() {
        let d = wrap_pi(ths[(i + 1) % ths.len()] - ths[i]);
        if d > 1e-5 {
            pos_steps += 1;
        } else if d < -1e-5 {
            neg_steps += 1;
        }
        sum += d;
    }
    let tau = std::f64::consts::TAU;
    if (sum - tau).abs() < 0.25 && neg_steps == 0 && pos_steps == lp.len() {
        Some(lp.to_vec())
    } else if (sum + tau).abs() < 0.25 && pos_steps == 0 && neg_steps == lp.len() {
        Some(lp.iter().copied().rev().collect())
    } else {
        None
    }
}

fn align_3d_rings(verts: &[Vec3], r0: &[usize], r1: &[usize]) -> Vec<usize> {
    let m = r0.len();
    let mut best_sh = 0usize;
    let mut best_cost = f64::INFINITY;
    for sh in 0..m {
        let mut cost = 0.0_f64;
        for i in 0..m {
            cost += (verts[r0[i]] - verts[r1[(i + sh) % m]]).len_sq();
        }
        if cost < best_cost {
            best_cost = cost;
            best_sh = sh;
        }
    }
    (0..m).map(|i| r1[(i + best_sh) % m]).collect()
}

fn align_rings_by_theta(
    verts: &[Vec3],
    r0: &[usize],
    r1: &[usize],
    origin: Vec3,
    axis: Vec3,
    u_ax: Vec3,
    v_ax: Vec3,
) -> Vec<usize> {
    let m = r0.len();
    let th_of = |vi: usize| -> f64 {
        let d = verts[vi] - origin;
        let rv = d - axis * d.dot(axis);
        rv.dot(v_ax).atan2(rv.dot(u_ax))
    };
    let t0: Vec<f64> = r0.iter().map(|&vi| th_of(vi)).collect();
    let t1: Vec<f64> = r1.iter().map(|&vi| th_of(vi)).collect();
    let mut best_sh = 0usize;
    let mut best_cost = f64::INFINITY;
    for sh in 0..m {
        let mut cost = 0.0_f64;
        for i in 0..m {
            let df = wrap_pi(t1[(i + sh) % m] - t0[i]);
            cost += df * df;
        }
        if cost < best_cost {
            best_cost = cost;
            best_sh = sh;
        }
    }
    (0..m).map(|i| r1[(i + best_sh) % m]).collect()
}
