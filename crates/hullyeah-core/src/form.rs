//! Pure-Rust geometric form hygiene, volume-preserving curvature fairing (`fair`),
//! Make-It-Stand equilibrium stabilization (`stabilize`), and Tier-0 spatial contact-graph
//! & surface-quality auditing (`audit`).
//!
//! Zero external dependencies; Z-up meters convention matching the rest of `hullyeah-core`.

use crate::bvh::TriBvh;
use crate::math::Vec3;
use crate::mesh::Mesh;
use crate::physics::{compute_physics_report, support_hull_info, surface_area_centroid};

/// Options for crease-aware, volume-preserving implicit curvature fairing (`| fair()`).
#[derive(Debug, Clone, Copy)]
pub struct FairOptions {
    /// Number of implicit diffusion steps (`1..=16`, default `3`).
    pub iters: usize,
    /// Scale-invariant dimensionless diffusion step `tau` (scaled by `diag^2`, default `0.0025`).
    pub tau: f64,
    /// Low-pass anti-shrinkage macro restore weight in `[0.0, 0.95]` (default `0.35`).
    pub restore: f64,
    /// Optional C0 dihedral crease protection threshold in degrees (default `Some(60.0)`).
    /// Set to `None` or `>= 179.0` to smooth all edges uniformly.
    pub crease_deg: Option<f64>,
    /// Smoothly pin resting base vertices (`z <= min.z + 6% height`) to preserve grounding & support hull.
    pub pin_base: bool,
    /// Project watertight meshes back to exact original signed volume (`<= 0.1%` drift).
    pub preserve_volume: bool,
}

impl Default for FairOptions {
    fn default() -> Self {
        Self {
            iters: 3,
            tau: 0.0025,
            restore: 0.35,
            crease_deg: Some(60.0),
            pin_base: true,
            preserve_volume: true,
        }
    }
}

/// Telemetry returned by `fair_mesh`.
#[derive(Debug, Clone)]
pub struct FairReport {
    pub iters_applied: usize,
    pub panel_rms_before_deg: f64,
    pub panel_rms_after_deg: f64,
    pub volume_before: f64,
    pub volume_after: f64,
    pub volume_rel_delta: f64,
    pub max_displacement: f64,
}

/// Options for Make-It-Stand base-anchored equilibrium repair (`| stabilize()`).
#[derive(Debug, Clone, Copy)]
pub struct StabilizeOptions {
    /// Blend strength in `[0.05, 1.0]` toward the support-polygon centroid (default `1.0`).
    pub strength: f64,
    /// Minimum desired horizontal support margin in meters (default `0.0`, i.e., centered inside hull).
    pub min_margin: f64,
    /// Project watertight meshes back to exact original signed volume if shear introduces any drift.
    pub preserve_volume: bool,
}

impl Default for StabilizeOptions {
    fn default() -> Self {
        Self {
            strength: 1.0,
            min_margin: 0.0,
            preserve_volume: true,
        }
    }
}

/// Telemetry returned by `stabilize_mesh`.
#[derive(Debug, Clone)]
pub struct StabilizeReport {
    pub margin_before: f64,
    pub margin_after: f64,
    pub tip_angle_before_deg: f64,
    pub tip_angle_after_deg: f64,
    pub stable_after: bool,
    pub shift_xy: [f64; 2],
    pub volume_rel_delta: f64,
}

/// Options for Tier-0 spatial contact-graph & surface-hygiene audit (`| audit()`).
#[derive(Debug, Clone, Copy)]
pub struct AuditOptions {
    /// Contact gap tolerance as a fraction of bounding-box diagonal (default `0.004`).
    pub gap_tol_ratio: f64,
    /// Volume/area share cutoff distinguishing macro disconnected parts from micro debris (default `0.005`).
    pub macro_share_thresh: f64,
    /// Dihedral angle (degrees) separating intentional C0 CAD creases from smooth panels (default `45.0`).
    pub crease_deg: f64,
    /// Number of deterministic area-weighted surface samples for bilateral symmetry (default `512`).
    pub sym_samples: usize,
    /// Upper cap on tested self-intersection pairs (`0` = unlimited, default `250_000`).
    pub max_si_pairs: usize,
}

impl Default for AuditOptions {
    fn default() -> Self {
        Self {
            gap_tol_ratio: 0.004,
            macro_share_thresh: 0.005,
            crease_deg: 45.0,
            sym_samples: 512,
            max_si_pairs: 250_000,
        }
    }
}

/// Per-component diagnostic breakdown for detached parts and self-intersections.
#[derive(Debug, Clone)]
pub struct PartAudit {
    pub component_id: usize,
    pub faces: usize,
    pub mass_share: f64,
    pub is_disconnected: bool,
    pub is_macro: bool,
    pub gap_to_main: f64,
    pub centroid: Vec3,
}

/// Complete Tier-0 spatial contact-graph, split self-intersection, and surface-hygiene audit.
#[derive(Debug, Clone)]
pub struct AuditReport {
    pub num_components: usize,
    pub contact_islands: usize,
    pub macro_disconnected_count: usize,
    pub micro_floating_count: usize,
    pub floating_parts: usize,
    pub floating_vol_frac: f64,
    pub min_floating_gap: f64,
    pub within_intersections: usize,
    pub cross_intersections: usize,
    pub intersecting_faces: usize,
    pub sharp_edge_frac: f64,
    pub panel_rms_deg: f64,
    pub grad_h_rms: f64,
    pub sym_err_x: f64,
    pub sym_err_y: f64,
    pub sym_err: f64,
    pub parts: Vec<PartAudit>,
}

/// Compute signed volume and total surface area of a triangle mesh.
pub fn signed_volume_and_area(verts: &[Vec3], tris: &[[usize; 3]]) -> (f64, f64) {
    let mut vol6 = 0.0_f64;
    let mut area = 0.0_f64;
    for &t in tris {
        let a = verts[t[0]];
        let b = verts[t[1]];
        let c = verts[t[2]];
        vol6 += a.dot(b.cross(c));
        area += 0.5 * (b - a).cross(c - a).len();
    }
    (vol6 / 6.0, area)
}

/// Compute area-weighted unit vertex normals for `(verts, tris)`.
pub fn vertex_normals_area_weighted(verts: &[Vec3], tris: &[[usize; 3]]) -> Vec<Vec3> {
    let mut vn = vec![Vec3::ZERO; verts.len()];
    for &t in tris {
        let a = verts[t[0]];
        let b = verts[t[1]];
        let c = verts[t[2]];
        let cr = (b - a).cross(c - a);
        vn[t[0]] = vn[t[0]] + cr;
        vn[t[1]] = vn[t[1]] + cr;
        vn[t[2]] = vn[t[2]] + cr;
    }
    for n in &mut vn {
        let l = n.len();
        *n = if l > 1e-15 { *n / l } else { Vec3::new(0.0, 0.0, 1.0) };
    }
    vn
}

/// Sparse symmetric PSD cotangent Laplacian in adjacency-list form:
/// `off[i]` holds `(j, w_ij)` with `w_ij >= 0`, `diag[i] = sum_j w_ij`, and `mass[i] > 0`.
struct CotLaplacian {
    diag: Vec<f64>,
    off: Vec<Vec<(usize, f64)>>,
    mass: Vec<f64>,
}

fn build_cotangent_laplacian(verts: &[Vec3], tris: &[[usize; 3]]) -> CotLaplacian {
    let n = verts.len();
    let mut mass = vec![0.0_f64; n];
    // Collect undirected weighted half-edges, then sort+merge for cache-friendly SpMV with zero HashMaps.
    let mut entries: Vec<(usize, usize, f64)> = Vec::with_capacity(tris.len() * 6);
    let mut total_area = 0.0_f64;

    for &t in tris {
        let p = [verts[t[0]], verts[t[1]], verts[t[2]]];
        let cr = (p[1] - p[0]).cross(p[2] - p[0]);
        let twice_area = cr.len();
        if twice_area <= 1e-16 {
            continue;
        }
        let tri_area = 0.5 * twice_area;
        total_area += tri_area;
        let m_share = tri_area / 3.0;
        mass[t[0]] += m_share;
        mass[t[1]] += m_share;
        mass[t[2]] += m_share;

        for k in 0..3 {
            let i = t[(k + 1) % 3];
            let j = t[(k + 2) % 3];
            let e1 = p[(k + 1) % 3] - p[k];
            let e2 = p[(k + 2) % 3] - p[k];
            // Clamp negative cotangents to 0 (intrinsic-Delaunay non-negative M-matrix guarantee).
            let cot = (e1.dot(e2) / twice_area).clamp(0.0, 1e4);
            let w = 0.5 * cot;
            if w > 0.0 && i != j {
                entries.push((i, j, w));
                entries.push((j, i, w));
            }
        }
    }

    let min_mass = ((total_area / n.max(1) as f64) * 1e-8).max(1e-15);
    for m in &mut mass {
        if *m < min_mass {
            *m = min_mass;
        }
    }

    entries.sort_unstable_by_key(|&(r, c, _)| (r, c));
    let mut diag = vec![0.0_f64; n];
    let mut off: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];

    let mut idx = 0usize;
    while idx < entries.len() {
        let (r, c, mut w_sum) = entries[idx];
        idx += 1;
        while idx < entries.len() && entries[idx].0 == r && entries[idx].1 == c {
            w_sum += entries[idx].2;
            idx += 1;
        }
        if w_sum > 0.0 {
            off[r].push((c, w_sum));
            diag[r] += w_sum;
        }
    }

    CotLaplacian { diag, off, mass }
}

/// Solve SPD system `(M + alpha * L) x = rhs` via Jacobi-preconditioned Conjugate Gradient,
/// enforcing exact Dirichlet boundary conditions `x[i] = x0[i]` wherever `pinned[i]` is true.
fn solve_spd_cg(
    lap: &CotLaplacian,
    alpha: f64,
    rhs: &[f64],
    x0: &[f64],
    pinned: &[bool],
    max_iters: usize,
) -> Vec<f64> {
    let n = rhs.len();
    let mut x = x0.to_vec();
    let mut r = vec![0.0_f64; n];
    let mut z = vec![0.0_f64; n];
    let mut p = vec![0.0_f64; n];
    let mut ap = vec![0.0_f64; n];
    let mut inv_d = vec![0.0_f64; n];

    let mut rhs_norm2 = 0.0_f64;
    for i in 0..n {
        if pinned[i] {
            continue;
        }
        let d = (lap.mass[i] + alpha * lap.diag[i]).max(1e-24);
        inv_d[i] = 1.0 / d;
        rhs_norm2 += rhs[i] * rhs[i];
    }
    if rhs_norm2 <= 1e-30 {
        return x;
    }
    let tol2 = 1e-12 * rhs_norm2;

    // r = rhs - A * x on free DOFs, r = 0 on pinned Dirichlet DOFs
    let mut rz = 0.0_f64;
    for i in 0..n {
        if pinned[i] {
            continue;
        }
        let mut ax = (lap.mass[i] + alpha * lap.diag[i]) * x[i];
        for &(j, w) in &lap.off[i] {
            ax -= alpha * w * x[j];
        }
        r[i] = rhs[i] - ax;
        z[i] = inv_d[i] * r[i];
        p[i] = z[i];
        rz += r[i] * z[i];
    }

    for _ in 0..max_iters {
        let r2: f64 = r.iter().map(|v| v * v).sum();
        if r2 <= tol2 || rz <= 1e-30 {
            break;
        }
        let mut pap = 0.0_f64;
        for i in 0..n {
            if pinned[i] {
                continue;
            }
            let mut v = (lap.mass[i] + alpha * lap.diag[i]) * p[i];
            for &(j, w) in &lap.off[i] {
                v -= alpha * w * p[j];
            }
            ap[i] = v;
            pap += p[i] * v;
        }
        if pap <= 1e-30 || !pap.is_finite() {
            break;
        }
        let step = rz / pap;
        let mut rz_new = 0.0_f64;
        for i in 0..n {
            if pinned[i] {
                continue;
            }
            x[i] += step * p[i];
            r[i] -= step * ap[i];
            z[i] = inv_d[i] * r[i];
            rz_new += r[i] * z[i];
        }
        let beta = rz_new / rz;
        for i in 0..n {
            if pinned[i] {
                continue;
            }
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }
    x
}

/// Compute signed cotangent mean curvature `H_v` (`+1/R` on convex outward sphere, `< 0` in concave cavities),
/// smoothed by one area-weighted pass for stable shading and cavity darkening.
pub fn compute_vertex_mean_curvature(mesh: &Mesh) -> Vec<f64> {
    let n = mesh.verts.len();
    if n == 0 || mesh.tris.is_empty() {
        return Vec::new();
    }
    let lap = build_cotangent_laplacian(&mesh.verts, &mesh.tris);
    let vn = vertex_normals_area_weighted(&mesh.verts, &mesh.tris);
    let mut h_raw = vec![0.0_f64; n];
    for i in 0..n {
        let mut lx = mesh.verts[i] * lap.diag[i];
        for &(j, w) in &lap.off[i] {
            lx = lx - mesh.verts[j] * w;
        }
        let h = lx.dot(vn[i]) / (2.0 * lap.mass[i]);
        h_raw[i] = if h.is_finite() { h } else { 0.0 };
    }
    // One area-weighted neighbor smoothing pass (suppresses isolated sliver spikes).
    let mut w_sum = vec![0.0_f64; n];
    let mut h_acc = vec![0.0_f64; n];
    for &t in &mesh.tris {
        let area = 0.5 * (mesh.verts[t[1]] - mesh.verts[t[0]])
            .cross(mesh.verts[t[2]] - mesh.verts[t[0]])
            .len();
        if area <= 1e-16 {
            continue;
        }
        let f_h = (h_raw[t[0]] + h_raw[t[1]] + h_raw[t[2]]) / 3.0;
        for &vi in &t {
            w_sum[vi] += area;
            h_acc[vi] += area * f_h;
        }
    }
    let mut h_out = vec![0.0_f64; n];
    for i in 0..n {
        h_out[i] = if w_sum[i] > 1e-16 {
            0.5 * (h_raw[i] + h_acc[i] / w_sum[i])
        } else {
            h_raw[i]
        };
    }
    h_out
}

/// Compute manifold edge dihedral hygiene: `(sharp_edge_frac, panel_rms_deg, crease_vert_mask)`.
fn compute_dihedral_hygiene(verts: &[Vec3], tris: &[[usize; 3]], crease_deg: f64) -> (f64, f64, Vec<bool>) {
    let n = verts.len();
    let f_cnt = tris.len();
    if f_cnt == 0 || n == 0 {
        return (0.0, 0.0, vec![false; n]);
    }
    let mut f_norms = vec![Vec3::ZERO; f_cnt];
    let mut edges: Vec<(u64, usize)> = Vec::with_capacity(f_cnt * 3);
    for (fi, &t) in tris.iter().enumerate() {
        let cr = (verts[t[1]] - verts[t[0]]).cross(verts[t[2]] - verts[t[0]]);
        let l = cr.len();
        f_norms[fi] = if l > 1e-15 { cr / l } else { Vec3::new(0.0, 0.0, 1.0) };
        for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let (lo, hi) = if u < v { (u as u64, v as u64) } else { (v as u64, u as u64) };
            edges.push(((lo << 32) | hi, fi));
        }
    }
    edges.sort_unstable_by_key(|&(k, _)| k);

    let mut crease_mask = vec![false; n];
    let mut total_len = 0.0_f64;
    let mut sharp_len = 0.0_f64;
    let mut smooth_len = 0.0_f64;
    let mut smooth_deg2_len = 0.0_f64;

    let mut i = 0usize;
    while i < edges.len() {
        let key = edges[i].0;
        let mut j = i + 1;
        while j < edges.len() && edges[j].0 == key {
            j += 1;
        }
        if j - i == 2 {
            let u = (key >> 32) as usize;
            let v = (key & 0xFFFF_FFFF) as usize;
            let elen = (verts[v] - verts[u]).len();
            if elen > 1e-12 {
                let fa = edges[i].1;
                let fb = edges[i + 1].1;
                let cos_a = f_norms[fa].dot(f_norms[fb]).clamp(-1.0, 1.0);
                let deg = cos_a.acos().to_degrees();
                total_len += elen;
                if deg >= crease_deg {
                    sharp_len += elen;
                    crease_mask[u] = true;
                    crease_mask[v] = true;
                } else {
                    smooth_len += elen;
                    smooth_deg2_len += elen * deg * deg;
                }
            }
        }
        i = j;
    }
    let sharp_frac = if total_len > 1e-12 { sharp_len / total_len } else { 0.0 };
    let panel_rms = if smooth_len > 1e-12 {
        (smooth_deg2_len / smooth_len).sqrt()
    } else {
        0.0
    };
    (sharp_frac, panel_rms, crease_mask)
}

/// Iteratively adjust vertices along outward area-weighted normals (masked by `vert_mask`)
/// so the signed volume matches `target_vol` strictly without disturbing pinned base vertices.
fn project_to_target_volume(
    verts: &mut [Vec3],
    tris: &[[usize; 3]],
    target_vol: f64,
    vert_mask: &[f64],
    diag: f64,
    max_iters: usize,
) {
    if target_vol.abs() < 1e-12 || verts.is_empty() || tris.is_empty() {
        return;
    }
    let max_step = 0.025 * diag.max(1e-6);
    for _ in 0..max_iters {
        let (cur_vol, _) = signed_volume_and_area(verts, tris);
        let err = target_vol - cur_vol;
        if err.abs() <= 1e-4 * target_vol.abs() {
            break;
        }
        let mut eff_area = 0.0_f64;
        for &t in tris {
            let a = 0.5 * (verts[t[1]] - verts[t[0]]).cross(verts[t[2]] - verts[t[0]]).len();
            let mw = (vert_mask[t[0]] + vert_mask[t[1]] + vert_mask[t[2]]) / 3.0;
            eff_area += a * mw;
        }
        if eff_area <= 1e-12 {
            break;
        }
        let vn = vertex_normals_area_weighted(verts, tris);
        let step = (0.75 * err / eff_area).clamp(-max_step, max_step);
        for i in 0..verts.len() {
            let m = vert_mask[i];
            if m > 0.0 {
                verts[i] = verts[i] + vn[i] * (step * m);
            }
        }
    }
}

/// Apply crease-aware, topology-preserving, volume-preserving implicit curvature fairing
/// (adapted from FORM-TASTE's Conformal Willmore fairing + C0 crease masking).
pub fn fair_mesh(mesh: &mut Mesh, opts: FairOptions) -> FairReport {
    let (vol_before, _) = signed_volume_and_area(&mesh.verts, &mesh.tris);
    let bb = mesh.aabb();
    let diag = if bb.is_valid() { bb.diagonal().max(1e-6) } else { 1.0 };
    let crease_thresh = opts.crease_deg.unwrap_or(180.0);
    let (_, panel_before, crease_verts) = compute_dihedral_hygiene(&mesh.verts, &mesh.tris, crease_thresh.min(45.0));
    let (_, _, protect_verts) = if crease_thresh < 179.0 {
        compute_dihedral_hygiene(&mesh.verts, &mesh.tris, crease_thresh)
    } else {
        (0.0, 0.0, vec![false; mesh.verts.len()])
    };

    if mesh.verts.len() < 4 || mesh.tris.len() < 4 {
        return FairReport {
            iters_applied: 0,
            panel_rms_before_deg: panel_before,
            panel_rms_after_deg: panel_before,
            volume_before: vol_before,
            volume_after: vol_before,
            volume_rel_delta: 0.0,
            max_displacement: 0.0,
        };
    }

    let is_watertight = mesh.stats().watertight;
    let orig_verts = mesh.verts.clone();
    let n = mesh.verts.len();

    // Smooth Hermite base pin mask (zero at resting base plane, 1 above 6% height).
    let z_min = bb.min.z;
    let z_span = bb.size().z.max(1e-6);
    let mut base_mask = vec![1.0_f64; n];
    if opts.pin_base {
        for i in 0..n {
            let h = ((mesh.verts[i].z - z_min) / (0.06 * z_span)).clamp(0.0, 1.0);
            base_mask[i] = h * h * (3.0 - 2.0 * h);
        }
    }

    // Combined displacement mask (base pin * C0 crease protection) + Dirichlet pin flags.
    let mut move_mask = base_mask.clone();
    if crease_thresh < 179.0 {
        for i in 0..n {
            if protect_verts[i] {
                move_mask[i] = 0.0;
            }
        }
    }
    let pinned: Vec<bool> = move_mask.iter().map(|&m| m <= 1e-9).collect();
    let _ = crease_verts;

    // Median edge length for safe step clamping (prevents fold-overs on dense areas).
    let mut elens: Vec<f64> = Vec::with_capacity(mesh.tris.len() * 3);
    for &t in &mesh.tris {
        elens.push((mesh.verts[t[1]] - mesh.verts[t[0]]).len());
        elens.push((mesh.verts[t[2]] - mesh.verts[t[1]]).len());
        elens.push((mesh.verts[t[0]] - mesh.verts[t[2]]).len());
    }
    elens.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_edge = elens[elens.len() / 2].max(1e-9);
    let max_step = (0.025 * diag).min(0.35 * med_edge);

    // Scale-invariant diffusion step: unit-sphere diameter is 2.0 -> (diag / 2)^2 = 0.25 * diag^2.
    let tau_eff = opts.tau.clamp(1e-6, 0.2) * (0.25 * diag * diag);
    let restore = opts.restore.clamp(0.0, 0.95);
    let steps = opts.iters.clamp(1, 16);
    let mut applied = 0usize;

    let mut rhs_x = vec![0.0_f64; n];
    let mut rhs_y = vec![0.0_f64; n];
    let mut rhs_z = vec![0.0_f64; n];
    let mut x0 = vec![0.0_f64; n];
    let mut y0 = vec![0.0_f64; n];
    let mut z0 = vec![0.0_f64; n];

    for _ in 0..steps {
        let lap = build_cotangent_laplacian(&mesh.verts, &mesh.tris);
        for i in 0..n {
            let p = mesh.verts[i];
            x0[i] = p.x;
            y0[i] = p.y;
            z0[i] = p.z;
            rhs_x[i] = lap.mass[i] * p.x;
            rhs_y[i] = lap.mass[i] * p.y;
            rhs_z[i] = lap.mass[i] * p.z;
        }
        // Stage 1: SPD implicit cotangent diffusion (M + tau * L) V_smooth = M V (Dirichlet-pinned on creases/base)
        let sx = solve_spd_cg(&lap, tau_eff, &rhs_x, &x0, &pinned, 40);
        let sy = solve_spd_cg(&lap, tau_eff, &rhs_y, &y0, &pinned, 40);
        let sz = solve_spd_cg(&lap, tau_eff, &rhs_z, &z0, &pinned, 40);

        let mut dx = vec![0.0_f64; n];
        let mut dy = vec![0.0_f64; n];
        let mut dz = vec![0.0_f64; n];
        let mut ok_finite = true;
        for i in 0..n {
            dx[i] = sx[i] - x0[i];
            dy[i] = sy[i] - y0[i];
            dz[i] = sz[i] - z0[i];
            if !dx[i].is_finite() || !dy[i].is_finite() || !dz[i].is_finite() {
                ok_finite = false;
                break;
            }
        }
        if !ok_finite {
            break;
        }

        // Stage 2: Gentle low-pass anti-shrinkage to preserve macro form & silhouette
        if restore > 0.0 {
            for i in 0..n {
                rhs_x[i] = lap.mass[i] * dx[i];
                rhs_y[i] = lap.mass[i] * dy[i];
                rhs_z[i] = lap.mass[i] * dz[i];
            }
            let mx = solve_spd_cg(&lap, 12.0 * tau_eff, &rhs_x, &dx, &pinned, 35);
            let my = solve_spd_cg(&lap, 12.0 * tau_eff, &rhs_y, &dy, &pinned, 35);
            let mz = solve_spd_cg(&lap, 12.0 * tau_eff, &rhs_z, &dz, &pinned, 35);
            for i in 0..n {
                if mx[i].is_finite() && my[i].is_finite() && mz[i].is_finite() {
                    dx[i] -= restore * mx[i];
                    dy[i] -= restore * my[i];
                    dz[i] -= restore * mz[i];
                }
            }
        }

        // Apply mask + step clamp, with triangle collapse guard
        let mut cand = Vec::with_capacity(n);
        let mut step_d = Vec::with_capacity(n);
        for i in 0..n {
            let m = move_mask[i];
            let mut d = Vec3::new(dx[i] * m, dy[i] * m, dz[i] * m);
            let dl = d.len();
            if dl > max_step {
                d = d * (max_step / dl);
            }
            step_d.push(d);
            cand.push(mesh.verts[i] + d);
        }

        let has_collapse = |vs: &[Vec3]| -> bool {
            let min_a2 = 1e-16 * diag * diag;
            for &t in &mesh.tris {
                let cr = (vs[t[1]] - vs[t[0]]).cross(vs[t[2]] - vs[t[0]]);
                if cr.len_sq() <= min_a2 {
                    return true;
                }
            }
            false
        };

        if has_collapse(&cand) {
            for i in 0..n {
                cand[i] = mesh.verts[i] + step_d[i] * 0.25;
            }
            if has_collapse(&cand) {
                break;
            }
        }
        mesh.verts = cand;
        if opts.preserve_volume && is_watertight && vol_before.abs() > 1e-12 {
            project_to_target_volume(&mut mesh.verts, &mesh.tris, vol_before, &move_mask, diag, 6);
        }
        applied += 1;
    }

    if opts.preserve_volume && is_watertight && vol_before.abs() > 1e-12 {
        project_to_target_volume(&mut mesh.verts, &mesh.tris, vol_before, &move_mask, diag, 8);
    }

    let (vol_after, _) = signed_volume_and_area(&mesh.verts, &mesh.tris);
    let vol_rel_delta = if vol_before.abs() > 1e-12 {
        (vol_after - vol_before).abs() / vol_before.abs()
    } else {
        0.0
    };
    let (_, panel_after, _) = compute_dihedral_hygiene(&mesh.verts, &mesh.tris, crease_thresh.min(45.0));
    let mut max_disp = 0.0_f64;
    for i in 0..n {
        let d = (mesh.verts[i] - orig_verts[i]).len();
        if d > max_disp {
            max_disp = d;
        }
    }

    FairReport {
        iters_applied: applied,
        panel_rms_before_deg: panel_before,
        panel_rms_after_deg: panel_after,
        volume_before: vol_before,
        volume_after: vol_after,
        volume_rel_delta: vol_rel_delta,
        max_displacement: max_disp,
    }
}

/// Shift physical CoM smoothly inside the resting ground support polygon via base-anchored
/// horizontal counter-shear (adapted from FORM-TASTE Make-It-Stand repair, Z-up meters).
pub fn stabilize_mesh(mesh: &mut Mesh, opts: StabilizeOptions) -> StabilizeReport {
    let pr_before = compute_physics_report(mesh, None, None);
    let (vol_before, _) = signed_volume_and_area(&mesh.verts, &mesh.tris);
    let Some((target_xy, hull, z_min, z_tol)) = support_hull_info(mesh) else {
        return StabilizeReport {
            margin_before: pr_before.support_margin,
            margin_after: pr_before.support_margin,
            tip_angle_before_deg: pr_before.tip_angle_deg,
            tip_angle_after_deg: pr_before.tip_angle_deg,
            stable_after: pr_before.stable,
            shift_xy: [0.0, 0.0],
            volume_rel_delta: 0.0,
        };
    };

    let bb = mesh.aabb();
    let h = bb.size().z.max(1e-6);
    let diag = bb.diagonal().max(1e-6);
    let strength = opts.strength.clamp(0.05, 1.0);
    let is_watertight = mesh.stats().watertight;

    // Skip if already well centered and exceeding desired support margin
    let dx0 = target_xy.x - pr_before.total.com.x;
    let dy0 = target_xy.y - pr_before.total.com.y;
    let dist0 = (dx0 * dx0 + dy0 * dy0).sqrt();
    if hull.len() >= 3 && pr_before.stable && pr_before.support_margin >= opts.min_margin && dist0 < 1e-4 * diag {
        return StabilizeReport {
            margin_before: pr_before.support_margin,
            margin_after: pr_before.support_margin,
            tip_angle_before_deg: pr_before.tip_angle_deg,
            tip_angle_after_deg: pr_before.tip_angle_deg,
            stable_after: true,
            shift_xy: [0.0, 0.0],
            volume_rel_delta: 0.0,
        };
    }

    // Precompute C1 base-anchored shear weight w(z): strictly 0 on the base contact slice so the
    // support polygon & groundedness remain 100% invariant, rising smoothly toward the crown.
    let z_base_top = z_min + z_tol;
    let h_eff = (bb.max.z - z_base_top).max(1e-6);
    let weights: Vec<f64> = mesh
        .verts
        .iter()
        .map(|v| {
            let t = ((v.z - z_base_top) / h_eff).clamp(0.0, 1.0);
            t.powf(1.15)
        })
        .collect();
    let w_mean = (weights.iter().sum::<f64>() / weights.len().max(1) as f64).max(0.12);

    let mut total_shift_x = 0.0_f64;
    let mut total_shift_y = 0.0_f64;

    // Iterative damped horizontal counter-shear (horizontal shear has det(J) == 1 -> volume-preserving!)
    for iter in 0..5 {
        let cur = compute_physics_report(mesh, None, None);
        let dx = (target_xy.x - cur.total.com.x) * strength;
        let dy = (target_xy.y - cur.total.com.y) * strength;
        let rem = (dx * dx + dy * dy).sqrt();
        if rem < 1e-4 * diag || (iter > 0 && cur.stable && cur.support_margin >= opts.min_margin && rem < 1e-2 * diag) {
            break;
        }
        // Estimate effective CoM weight leverage from current height of CoM
        let t_com = ((cur.total.com.z - z_base_top) / h_eff).clamp(0.05, 1.0);
        let w_com = t_com.powf(1.15).max(w_mean).max(0.15);
        let gain = (1.0 / w_com).clamp(0.5, 4.0);
        let sx = dx * gain;
        let sy = dy * gain;
        for (i, v) in mesh.verts.iter_mut().enumerate() {
            let w = weights[i];
            if w > 0.0 {
                v.x += sx * w;
                v.y += sy * w;
            }
        }
        total_shift_x += sx;
        total_shift_y += sy;
    }

    if opts.preserve_volume && is_watertight && vol_before.abs() > 1e-12 {
        let (vol_now, _) = signed_volume_and_area(&mesh.verts, &mesh.tris);
        if (vol_now - vol_before).abs() / vol_before.abs() > 1e-4 {
            project_to_target_volume(&mut mesh.verts, &mesh.tris, vol_before, &weights, diag, 6);
        }
    }

    let _ = h;
    let pr_after = compute_physics_report(mesh, None, None);
    let (vol_after, _) = signed_volume_and_area(&mesh.verts, &mesh.tris);
    let vol_rel_delta = if vol_before.abs() > 1e-12 {
        (vol_after - vol_before).abs() / vol_before.abs()
    } else {
        0.0
    };

    StabilizeReport {
        margin_before: pr_before.support_margin,
        margin_after: pr_after.support_margin,
        tip_angle_before_deg: pr_before.tip_angle_deg,
        tip_angle_after_deg: pr_after.tip_angle_deg,
        stable_after: pr_after.stable,
        shift_xy: [total_shift_x, total_shift_y],
        volume_rel_delta: vol_rel_delta,
    }
}

/// Run the Tier-0 spatial contact-graph, split self-intersection, dihedral hygiene,
/// curvature-gradient, and bilateral reflection symmetry audit on `mesh`.
pub fn audit_mesh(mesh: &Mesh, opts: AuditOptions) -> AuditReport {
    let n_v = mesh.verts.len();
    let n_f = mesh.tris.len();
    if n_v == 0 || n_f == 0 {
        return AuditReport {
            num_components: 0,
            contact_islands: 0,
            macro_disconnected_count: 0,
            micro_floating_count: 0,
            floating_parts: 0,
            floating_vol_frac: 0.0,
            min_floating_gap: 0.0,
            within_intersections: 0,
            cross_intersections: 0,
            intersecting_faces: 0,
            sharp_edge_frac: 0.0,
            panel_rms_deg: 0.0,
            grad_h_rms: 0.0,
            sym_err_x: 0.0,
            sym_err_y: 0.0,
            sym_err: 0.0,
            parts: Vec::new(),
        };
    }

    let bb = mesh.aabb();
    let diag = bb.diagonal().max(1e-6);

    // 1. Vertex-adjacency connected components via path-compressed DSU
    let mut parent: Vec<usize> = (0..n_v).collect();
    let find = |mut x: usize, p: &mut [usize]| -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    };
    for &t in &mesh.tris {
        let r0 = find(t[0], &mut parent);
        let r1 = find(t[1], &mut parent);
        if r0 != r1 {
            parent[r1] = r0;
        }
        let r2 = find(t[2], &mut parent);
        if r0 != r2 {
            parent[r2] = r0;
        }
    }

    let mut root_to_raw = vec![usize::MAX; n_v];
    let mut n_comp = 0usize;
    let mut raw_tri_comp = vec![0usize; n_f];
    for (fi, &t) in mesh.tris.iter().enumerate() {
        let r = find(t[0], &mut parent);
        if root_to_raw[r] == usize::MAX {
            root_to_raw[r] = n_comp;
            n_comp += 1;
        }
        raw_tri_comp[fi] = root_to_raw[r];
    }

    // 2. Per-component volume/area shares (closed parts use signed volume; open shells use area)
    let mut comp_area = vec![0.0_f64; n_comp];
    let mut comp_vol6 = vec![0.0_f64; n_comp];
    let mut comp_faces = vec![0usize; n_comp];
    let mut comp_centroid_acc = vec![Vec3::ZERO; n_comp];
    let mut comp_open = vec![false; n_comp];

    // Check manifold closure per component using edge counts
    let mut edge_list: Vec<(u64, usize)> = Vec::with_capacity(n_f * 3);
    for (fi, &t) in mesh.tris.iter().enumerate() {
        let c = raw_tri_comp[fi];
        let a = mesh.verts[t[0]];
        let b = mesh.verts[t[1]];
        let d = mesh.verts[t[2]];
        let area = 0.5 * (b - a).cross(d - a).len();
        comp_area[c] += area;
        comp_vol6[c] += a.dot(b.cross(d));
        comp_faces[c] += 1;
        comp_centroid_acc[c] = comp_centroid_acc[c] + (a + b + d) * (area / 3.0);
        for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let (lo, hi) = if u < v { (u as u64, v as u64) } else { (v as u64, u as u64) };
            edge_list.push(((lo << 32) | hi, c));
        }
    }
    edge_list.sort_unstable_by_key(|&(k, _)| k);
    let mut ei = 0usize;
    while ei < edge_list.len() {
        let key = edge_list[ei].0;
        let mut ej = ei + 1;
        while ej < edge_list.len() && edge_list[ej].0 == key {
            ej += 1;
        }
        if ej - ei != 2 {
            for k in ei..ej {
                comp_open[edge_list[k].1] = true;
            }
        }
        ei = ej;
    }

    let tot_area: f64 = comp_area.iter().sum::<f64>().max(1e-30);
    let comp_vol: Vec<f64> = comp_vol6.iter().map(|v| (v / 6.0).abs()).collect();
    let closed_vol_sum: f64 = (0..n_comp)
        .filter(|&c| !comp_open[c] && comp_vol[c] > 1e-15)
        .map(|c| comp_vol[c])
        .sum();
    let mut raw_shares: Vec<f64> = (0..n_comp)
        .map(|c| {
            if !comp_open[c] && comp_vol[c] > 1e-15 && closed_vol_sum > 1e-15 {
                comp_vol[c] / closed_vol_sum
            } else {
                comp_area[c] / tot_area
            }
        })
        .collect();
    let share_sum: f64 = raw_shares.iter().sum::<f64>().max(1e-30);
    for s in &mut raw_shares {
        *s /= share_sum;
    }

    // Sort components descending by mass share so 0 = main body
    let mut order: Vec<usize> = (0..n_comp).collect();
    order.sort_by(|&a, &b| {
        raw_shares[b]
            .partial_cmp(&raw_shares[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    let mut remap = vec![0usize; n_comp];
    for (new_id, &old_id) in order.iter().enumerate() {
        remap[old_id] = new_id;
    }
    let tri_comp: Vec<usize> = raw_tri_comp.iter().map(|&c| remap[c]).collect();
    let mut vert_comp = vec![usize::MAX; n_v];
    for (fi, &t) in mesh.tris.iter().enumerate() {
        let c = tri_comp[fi];
        vert_comp[t[0]] = c;
        vert_comp[t[1]] = c;
        vert_comp[t[2]] = c;
    }
    let shares: Vec<f64> = order.iter().map(|&old| raw_shares[old]).collect();
    let faces_sorted: Vec<usize> = order.iter().map(|&old| comp_faces[old]).collect();
    let centroids_sorted: Vec<Vec3> = order
        .iter()
        .map(|&old| {
            if comp_area[old] > 1e-15 {
                comp_centroid_acc[old] / comp_area[old]
            } else {
                bb.center()
            }
        })
        .collect();

    // 3. Build BVH once -> split self-intersections + spatial contact graph + symmetry!
    let bvh = TriBvh::build(mesh);
    let si = bvh.count_self_intersections_split(mesh, &tri_comp, opts.max_si_pairs);

    // 4. Spatial contact graph across components
    let mut island_parent: Vec<usize> = (0..n_comp).collect();
    let find_isl = |mut x: usize, p: &mut [usize]| -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    };
    let mut n_islands = n_comp;
    if n_comp > 1 {
        // Interpenetrating components automatically link in 0 ms extra
        for &(ca, cb) in &si.cross_edges {
            let ra = find_isl(ca, &mut island_parent);
            let rb = find_isl(cb, &mut island_parent);
            if ra != rb {
                island_parent[rb] = ra;
                n_islands -= 1;
            }
        }
        // Vertex-to-triangle exact surface contact within gap_tol
        if n_islands > 1 {
            let gap_tol = (opts.gap_tol_ratio * diag).max(1e-6);
            let gap_tol_sq = gap_tol * gap_tol;
            for vi in 0..n_v {
                let c = vert_comp[vi];
                if c == usize::MAX {
                    continue;
                }
                if let Some((other_c, _)) = bvh.closest_point_other_comp(mesh.verts[vi], c, &tri_comp, gap_tol_sq) {
                    let ra = find_isl(c, &mut island_parent);
                    let rb = find_isl(other_c, &mut island_parent);
                    if ra != rb {
                        island_parent[rb] = ra;
                        n_islands -= 1;
                        if n_islands == 1 {
                            break;
                        }
                    }
                }
            }
        }
    }

    // Identify main island by largest cumulative mass share
    let mut island_shares = vec![0.0_f64; n_comp];
    for c in 0..n_comp {
        let r = find_isl(c, &mut island_parent);
        island_shares[r] += shares[c];
    }
    let main_root = (0..n_comp)
        .max_by(|&a, &b| island_shares[a].partial_cmp(&island_shares[b]).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap_or(0);

    let is_disconn: Vec<bool> = (0..n_comp).map(|c| find_isl(c, &mut island_parent) != main_root).collect();
    let mut gap_to_main = vec![0.0_f64; n_comp];
    if is_disconn.iter().any(|&d| d) {
        let main_tri_mask: Vec<bool> = tri_comp.iter().map(|&c| !is_disconn[c]).collect();
        for c in 0..n_comp {
            if is_disconn[c] {
                gap_to_main[c] = f64::INFINITY;
            }
        }
        for vi in 0..n_v {
            let c = vert_comp[vi];
            if c != usize::MAX && is_disconn[c] {
                if let Some(d2) = bvh.closest_dist_sq_in_mask(mesh.verts[vi], &main_tri_mask) {
                    let d = d2.sqrt();
                    if d < gap_to_main[c] {
                        gap_to_main[c] = d;
                    }
                }
            }
        }
        for g in &mut gap_to_main {
            if !g.is_finite() {
                *g = 0.0;
            }
        }
    }

    let mut macro_disconn = 0usize;
    let mut micro_float = 0usize;
    let mut floating_vol_frac = 0.0_f64;
    let mut min_floating_gap = f64::INFINITY;
    let mut parts = Vec::with_capacity(n_comp.min(48));

    for c in 0..n_comp {
        let is_macro = shares[c] > opts.macro_share_thresh;
        if is_disconn[c] {
            if is_macro {
                macro_disconn += 1;
            } else {
                micro_float += 1;
            }
            floating_vol_frac += shares[c];
            if gap_to_main[c] < min_floating_gap {
                min_floating_gap = gap_to_main[c];
            }
        }
        if c < 24 || is_disconn[c] {
            parts.push(PartAudit {
                component_id: c,
                faces: faces_sorted[c],
                mass_share: shares[c],
                is_disconnected: is_disconn[c],
                is_macro,
                gap_to_main: gap_to_main[c],
                centroid: centroids_sorted[c],
            });
        }
    }
    if !min_floating_gap.is_finite() {
        min_floating_gap = 0.0;
    }

    // 5. Dihedral surface hygiene & scale-invariant RMS mean-curvature gradient
    let (sharp_edge_frac, panel_rms_deg, _) = compute_dihedral_hygiene(&mesh.verts, &mesh.tris, opts.crease_deg);
    let h_vert = compute_vertex_mean_curvature(mesh);
    let r_scale = 0.5 * diag;
    let mut gh2_area = 0.0_f64;
    let mut area_acc = 0.0_f64;
    for &t in &mesh.tris {
        let a = mesh.verts[t[0]];
        let b = mesh.verts[t[1]];
        let c = mesh.verts[t[2]];
        let cr = (b - a).cross(c - a);
        let twice_a = cr.len();
        if twice_a <= 1e-16 {
            continue;
        }
        let fn_u = cr / twice_a;
        let area = 0.5 * twice_a;
        // Linear FEM gradient of dimensionless H * r_scale on triangle:
        // grad_f H = (1 / (2 A)) sum_k H_k (n_f x e_k) where e_k is opposite edge
        let h0 = h_vert[t[0]] * r_scale;
        let h1 = h_vert[t[1]] * r_scale;
        let h2 = h_vert[t[2]] * r_scale;
        let grad = (fn_u.cross(c - b) * h0 + fn_u.cross(a - c) * h1 + fn_u.cross(b - a) * h2)
            * (r_scale / twice_a);
        gh2_area += area * grad.len_sq();
        area_acc += area;
    }
    let grad_h_rms = if area_acc > 1e-16 {
        (gh2_area / area_acc).sqrt()
    } else {
        0.0
    };

    // 6. Bilateral reflection symmetry across YZ (x -> -x) and XZ (y -> -y) planes around centroid
    let (sym_err_x, sym_err_y) = compute_bilateral_symmetry(mesh, &bvh, diag, opts.sym_samples);
    let sym_err = sym_err_x.min(sym_err_y);

    AuditReport {
        num_components: n_comp,
        contact_islands: n_islands,
        macro_disconnected_count: macro_disconn,
        micro_floating_count: micro_float,
        floating_parts: macro_disconn + micro_float,
        floating_vol_frac: floating_vol_frac.min(1.0),
        min_floating_gap,
        within_intersections: si.within_pairs,
        cross_intersections: si.cross_pairs,
        intersecting_faces: si.intersecting_faces,
        sharp_edge_frac,
        panel_rms_deg,
        grad_h_rms,
        sym_err_x,
        sym_err_y,
        sym_err,
        parts,
    }
}

/// Deterministic area-weighted bilateral reflection symmetry error normalized by `diag`.
fn compute_bilateral_symmetry(mesh: &Mesh, bvh: &TriBvh, diag: f64, samples: usize) -> (f64, f64) {
    let n_s = samples.clamp(32, 2048);
    let mut cdf: Vec<f64> = Vec::with_capacity(mesh.tris.len());
    let mut acc = 0.0_f64;
    for &t in &mesh.tris {
        let a = 0.5 * (mesh.verts[t[1]] - mesh.verts[t[0]])
            .cross(mesh.verts[t[2]] - mesh.verts[t[0]])
            .len();
        acc += a;
        cdf.push(acc);
    }
    if acc <= 1e-16 {
        return (0.0, 0.0);
    }
    let center = surface_area_centroid(mesh);
    // Deterministic SplitMix64 stream (zero external RNG dependencies)
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_f64 = || -> f64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    };

    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    for _ in 0..n_s {
        let target = next_f64() * acc;
        let fi = cdf.partition_point(|&v| v < target).min(mesh.tris.len() - 1);
        let t = mesh.tris[fi];
        let mut u = next_f64();
        let mut v = next_f64();
        if u + v > 1.0 {
            u = 1.0 - u;
            v = 1.0 - v;
        }
        let w = 1.0 - u - v;
        let p = mesh.verts[t[0]] * w + mesh.verts[t[1]] * u + mesh.verts[t[2]] * v;

        let mx = Vec3::new(2.0 * center.x - p.x, p.y, p.z);
        let my = Vec3::new(p.x, 2.0 * center.y - p.y, p.z);
        if let Some((_, _, _, d2)) = bvh.closest_point(mx) {
            sum_x += d2.sqrt();
        }
        if let Some((_, _, _, d2)) = bvh.closest_point(my) {
            sum_y += d2.sqrt();
        }
    }
    let norm = (n_s as f64) * diag.max(1e-6);
    (sum_x / norm, sum_y / norm)
}
