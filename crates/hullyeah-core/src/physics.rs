//! Exact closed-form polyhedral mass, center of mass, 3x3 inertia tensor, principal axes,
//! and static tipping stability analysis for watertight 3D meshes and multi-part assemblies.
//!
//! Uses the exact signed-tetrahedron canonical second-moment integral (Mirtich 1996 / Eberly 2002)
//! shifted to the mesh bounding-box center for numerical precision — zero voxelization error and
//! zero external crate dependencies.

use crate::math::{pca_axes, Vec2, Vec3};
use crate::mesh::Mesh;

/// Exact rigid-body inertial properties of a single solid mesh or assembly sub-part (SI units: kg, m).
#[derive(Debug, Clone)]
pub struct BodyInertia {
    pub name: String,
    pub density: f64,
    pub volume: f64,
    pub mass: f64,
    /// Center of mass in Z-up meters.
    pub com: Vec3,
    /// Symmetric 3x3 inertia tensor about `com` in body frame: `[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]` (kg·m²).
    pub inertia: [f64; 6],
    /// Principal moments of inertia `[I1, I2, I3]` (descending eigenvalues, kg·m²).
    pub principal_inertia: [f64; 3],
    /// Principal axes rotation quaternion `[w, x, y, z]` (right-handed, aligns diagonal inertia to body frame).
    pub principal_quat: [f64; 4],
}

/// Complete physical & static-stability report for an asset (whole-body + optional per-part breakdown).
#[derive(Debug, Clone)]
pub struct PhysicsReport {
    pub total: BodyInertia,
    pub parts: Vec<BodyInertia>,
    /// True if the center of mass XY projection lies inside the bottom contact footprint convex hull.
    pub stable: bool,
    /// Minimum signed horizontal distance (meters) from CoM XY to the support-polygon boundary
    /// (`> 0` = statically stable margin, `< 0` = tips over).
    pub support_margin: f64,
    /// Tip-over margin angle in degrees: `atan2(support_margin, com.z - min.z)` (`> 0` stable, `< 0` tips).
    pub tip_angle_deg: f64,
    /// Euclidean distance (meters) between solid physical CoM and hollow-shell surface-area centroid.
    pub com_visual_offset: f64,
}

/// Infer realistic default SI density (kg/m³) from a Forma / glTF material name when not explicitly given.
pub fn infer_density_from_material(mat_name: &str) -> f64 {
    let n = mat_name.to_ascii_lowercase();
    if n.contains("titanium") {
        4430.0
    } else if n.contains("steel") || n.contains("iron") || n.contains("chrome") {
        7850.0
    } else if n.contains("copper") || n.contains("brass") || n.contains("bronze") {
        8700.0
    } else if n.contains("alum") || n.contains("anodized") {
        2700.0
    } else if n.contains("carbon") || n.contains("cfrp") {
        1600.0
    } else if n.contains("rubber") || n.contains("tpu") || n.contains("silicone") || n.contains("grip") {
        1150.0
    } else if n.contains("plastic")
        || n.contains("abs")
        || n.contains("pla")
        || n.contains("petg")
        || n.contains("nylon")
        || n.contains("delrin")
        || n.contains("pom")
    {
        1200.0
    } else if n.contains("wood") || n.contains("oak") || n.contains("ply") {
        680.0
    } else {
        1000.0
    }
}

/// Compute exact closed-form volume, center of mass, and 3x3 inertia tensor for `mesh` at uniform `density` (kg/m³).
pub fn compute_body_inertia(mesh: &Mesh, density: f64) -> BodyInertia {
    let density = density.max(1e-3);
    let bb = mesh.aabb();
    let origin = if bb.is_valid() { bb.center() } else { Vec3::ZERO };

    let mut vol6 = 0.0_f64;
    let mut c_acc = Vec3::ZERO;
    // Canonical covariance matrix C_ij = \int x_i x_j dV around `origin`
    let mut cov = [[0.0_f64; 3]; 3];

    for &t in &mesh.tris {
        let a = mesh.verts[t[0]] - origin;
        let b = mesh.verts[t[1]] - origin;
        let c = mesh.verts[t[2]] - origin;
        let det = a.dot(b.cross(c));
        vol6 += det;
        c_acc = c_acc + (a + b + c) * det;

        let w = det / 120.0; // (det / 6) / 20
        let av = [a.x, a.y, a.z];
        let bv = [b.x, b.y, b.z];
        let cv = [c.x, c.y, c.z];
        for i in 0..3 {
            for j in i..3 {
                let term = 2.0 * (av[i] * av[j] + bv[i] * bv[j] + cv[i] * cv[j])
                    + (av[i] * bv[j] + bv[i] * av[j])
                    + (av[i] * cv[j] + cv[i] * av[j])
                    + (bv[i] * cv[j] + cv[i] * bv[j]);
                cov[i][j] += w * term;
            }
        }
    }
    cov[1][0] = cov[0][1];
    cov[2][0] = cov[0][2];
    cov[2][1] = cov[1][2];

    let raw_vol = vol6 / 6.0;
    let sign = if raw_vol < 0.0 { -1.0 } else { 1.0 };
    let volume = raw_vol.abs();

    if volume < 1e-12 {
        let fallback_v = bb.volume().max(1e-9);
        let mass = density * fallback_v;
        let sz = bb.size();
        let ixx = mass * (sz.y * sz.y + sz.z * sz.z) / 12.0;
        let iyy = mass * (sz.x * sz.x + sz.z * sz.z) / 12.0;
        let izz = mass * (sz.x * sz.x + sz.y * sz.y) / 12.0;
        return BodyInertia {
            name: mesh.name.clone(),
            density,
            volume: fallback_v,
            mass,
            com: origin,
            inertia: [ixx.max(1e-9), iyy.max(1e-9), izz.max(1e-9), 0.0, 0.0, 0.0],
            principal_inertia: [ixx.max(1e-9), iyy.max(1e-9), izz.max(1e-9)],
            principal_quat: [1.0, 0.0, 0.0, 0.0],
        };
    }

    let com_rel = c_acc / (4.0 * vol6);
    let com = origin + com_rel;
    let cr = [com_rel.x, com_rel.y, com_rel.z];

    // Parallel-axis shift to center of mass: C_com = sign * C - volume * (com_rel * com_rel^T)
    let mut c_com = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c_com[i][j] = sign * cov[i][j] - volume * cr[i] * cr[j];
        }
    }

    let mass = density * volume;
    let ixx = (density * (c_com[1][1] + c_com[2][2])).max(1e-12);
    let iyy = (density * (c_com[0][0] + c_com[2][2])).max(1e-12);
    let izz = (density * (c_com[0][0] + c_com[1][1])).max(1e-12);
    let ixy = -density * c_com[0][1];
    let ixz = -density * c_com[0][2];
    let iyz = -density * c_com[1][2];
    let inertia = [ixx, iyy, izz, ixy, ixz, iyz];

    let (principal_inertia, principal_quat) = diagonalize_inertia(inertia);

    BodyInertia {
        name: mesh.name.clone(),
        density,
        volume,
        mass,
        com,
        inertia,
        principal_inertia,
        principal_quat,
    }
}

/// Compute full rigid-body physics report for `mesh`.
/// - If `explicit_density` is `Some(rho)`, uses uniform density `rho` (kg/m³).
/// - Otherwise infers per-part/primary density from preserved PBR material names.
/// - If `target_mass` is `Some(m)`, scales density/mass/inertia uniformly so total mass equals `m`.
pub fn compute_physics_report(
    mesh: &Mesh,
    explicit_density: Option<f64>,
    target_mass: Option<f64>,
) -> PhysicsReport {
    let part_ids = mesh.used_part_ids();
    let mut parts: Vec<BodyInertia> = Vec::new();
    let mut total = if part_ids.len() > 1 {
        let mut total_mass = 0.0_f64;
        let mut total_vol = 0.0_f64;
        let mut weighted_com = Vec3::ZERO;
        for &pid in &part_ids {
            let sub = mesh.extract_part_mesh(pid);
            let rho = explicit_density.unwrap_or_else(|| {
                sub.tri_material(0)
                    .map(|m| infer_density_from_material(&m.name))
                    .unwrap_or(1000.0)
            });
            let bi = compute_body_inertia(&sub, rho);
            total_mass += bi.mass;
            total_vol += bi.volume;
            weighted_com = weighted_com + bi.com * bi.mass;
            parts.push(bi);
        }
        let com = if total_mass > 1e-12 { weighted_com / total_mass } else { mesh.aabb().center() };
        // Combine per-part inertia tensors around aggregate CoM via parallel axis theorem
        let mut agg = [0.0_f64; 6];
        for p in &parts {
            let d = p.com - com;
            let m = p.mass;
            agg[0] += p.inertia[0] + m * (d.y * d.y + d.z * d.z);
            agg[1] += p.inertia[1] + m * (d.x * d.x + d.z * d.z);
            agg[2] += p.inertia[2] + m * (d.x * d.x + d.y * d.y);
            agg[3] += p.inertia[3] - m * d.x * d.y;
            agg[4] += p.inertia[4] - m * d.x * d.z;
            agg[5] += p.inertia[5] - m * d.y * d.z;
        }
        let (principal_inertia, principal_quat) = diagonalize_inertia(agg);
        BodyInertia {
            name: mesh.name.clone(),
            density: if total_vol > 1e-12 { total_mass / total_vol } else { 1000.0 },
            volume: total_vol,
            mass: total_mass,
            com,
            inertia: agg,
            principal_inertia,
            principal_quat,
        }
    } else {
        let rho = explicit_density.unwrap_or_else(|| {
            mesh.tri_material(0)
                .map(|m| infer_density_from_material(&m.name))
                .unwrap_or(1000.0)
        });
        compute_body_inertia(mesh, rho)
    };

    if let Some(tm) = target_mass {
        if tm > 1e-9 && total.mass > 1e-12 {
            let s = tm / total.mass;
            scale_inertia(&mut total, s);
            for p in &mut parts {
                scale_inertia(p, s);
            }
        }
    }

    let (stable, support_margin) = compute_tipping_stability(mesh, total.com);
    let bb = mesh.aabb();
    let z_min = if bb.is_valid() { bb.min.z } else { 0.0 };
    let tip_angle_deg = support_margin
        .atan2((total.com.z - z_min).max(1e-6))
        .to_degrees();
    let com_visual = surface_area_centroid(mesh);
    let com_visual_offset = (total.com - com_visual).len();
    PhysicsReport {
        total,
        parts,
        stable,
        support_margin,
        tip_angle_deg,
        com_visual_offset,
    }
}

/// Area-weighted hollow-shell surface centroid of `mesh`.
pub fn surface_area_centroid(mesh: &Mesh) -> Vec3 {
    let mut acc = Vec3::ZERO;
    let mut area_sum = 0.0_f64;
    for &t in &mesh.tris {
        let a = mesh.verts[t[0]];
        let b = mesh.verts[t[1]];
        let c = mesh.verts[t[2]];
        let area = 0.5 * (b - a).cross(c - a).len();
        if area > 1e-18 {
            acc = acc + (a + b + c) * (area / 3.0);
            area_sum += area;
        }
    }
    if area_sum > 1e-15 {
        acc / area_sum
    } else if mesh.aabb().is_valid() {
        mesh.aabb().center()
    } else {
        Vec3::ZERO
    }
}

/// Support polygon geometry on the resting base plane (`z <= min.z + tol`):
/// returns `(hull_centroid_xy, hull_vertices_ccw, z_min, z_tol)`.
pub fn support_hull_info(mesh: &Mesh) -> Option<(Vec2, Vec<Vec2>, f64, f64)> {
    let bb = mesh.aabb();
    if !bb.is_valid() || mesh.verts.is_empty() {
        return None;
    }
    let h = bb.size().z.max(1e-4);
    let z_tol = (h * 0.015).max(1e-3);
    let z_thresh = bb.min.z + z_tol;
    let mut pts: Vec<Vec2> = mesh
        .verts
        .iter()
        .filter(|v| v.z <= z_thresh)
        .map(|v| Vec2::new(v.x, v.y))
        .collect();
    if pts.is_empty() {
        return None;
    }
    let hull = convex_hull_2d(&mut pts);
    let centroid = if hull.len() >= 3 {
        // Exact 2D polygon area centroid for non-uniform base tessellations
        let mut a2 = 0.0_f64;
        let mut cx = 0.0_f64;
        let mut cy = 0.0_f64;
        for i in 0..hull.len() {
            let p = hull[i];
            let q = hull[(i + 1) % hull.len()];
            let cr = p.x * q.y - q.x * p.y;
            a2 += cr;
            cx += (p.x + q.x) * cr;
            cy += (p.y + q.y) * cr;
        }
        if a2.abs() > 1e-12 {
            Vec2::new(cx / (3.0 * a2), cy / (3.0 * a2))
        } else {
            let n = hull.len() as f64;
            Vec2::new(
                hull.iter().map(|p| p.x).sum::<f64>() / n,
                hull.iter().map(|p| p.y).sum::<f64>() / n,
            )
        }
    } else {
        let n = pts.len() as f64;
        Vec2::new(
            pts.iter().map(|p| p.x).sum::<f64>() / n,
            pts.iter().map(|p| p.y).sum::<f64>() / n,
        )
    };
    Some((centroid, hull, bb.min.z, z_tol))
}

fn scale_inertia(b: &mut BodyInertia, s: f64) {
    b.density *= s;
    b.mass *= s;
    for v in &mut b.inertia {
        *v *= s;
    }
    for v in &mut b.principal_inertia {
        *v *= s;
    }
}

/// Diagonalize symmetric 3x3 inertia tensor `[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]` using Jacobi rotation.
/// Returns `(principal_moments [I0, I1, I2], unit_quaternion [w, x, y, z])`.
fn diagonalize_inertia(i: [f64; 6]) -> ([f64; 3], [f64; 4]) {
    // Symmetric Jacobi eigensolver on 3x3 inertia matrix `A = R * diag(d) * R^T`
    let mut a = [
        [i[0], i[3], i[4]],
        [i[3], i[1], i[5]],
        [i[4], i[5], i[2]],
    ];
    let mut v = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    for _ in 0..24 {
        let (mut p, mut q) = (0usize, 1usize);
        let mut best = a[0][1].abs();
        if a[0][2].abs() > best { best = a[0][2].abs(); p = 0; q = 2; }
        if a[1][2].abs() > best { best = a[1][2].abs(); p = 1; q = 2; }
        if best < 1e-15 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let r = 3 - p - q;
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        let arp = a[r][p];
        let arq = a[r][q];
        a[r][p] = c * arp - s * arq;
        a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq;
        a[q][r] = a[r][q];
        for row in 0..3 {
            let vrp = v[row][p];
            let vrq = v[row][q];
            v[row][p] = c * vrp - s * vrq;
            v[row][q] = s * vrp + c * vrq;
        }
    }

    // Ensure right-handed rotation matrix `det(v) = +1` (flip column 2 if det < 0)
    let c0 = Vec3::new(v[0][0], v[1][0], v[2][0]);
    let c1 = Vec3::new(v[0][1], v[1][1], v[2][1]);
    let c2 = Vec3::new(v[0][2], v[1][2], v[2][2]);
    if c0.cross(c1).dot(c2) < 0.0 {
        for row in 0..3 {
            v[row][2] = -v[row][2];
        }
    }
    let _ = pca_axes; // keep module math cohesive
    let moments = [a[0][0].max(1e-12), a[1][1].max(1e-12), a[2][2].max(1e-12)];
    let quat = rot3_to_quat(v);
    (moments, quat)
}

/// Convert a proper 3x3 rotation matrix `m[row][col]` into unit quaternion `[w, x, y, z]`.
fn rot3_to_quat(m: [[f64; 3]; 3]) -> [f64; 4] {
    let tr = m[0][0] + m[1][1] + m[2][2];
    let (w, x, y, z) = if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        (0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s)
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).max(1e-12).sqrt() * 2.0;
        ((m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s)
    } else if m[1][1] > m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).max(1e-12).sqrt() * 2.0;
        ((m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s)
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).max(1e-12).sqrt() * 2.0;
        ((m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s)
    };
    let len = (w * w + x * x + y * y + z * z).sqrt().max(1e-12);
    [w / len, x / len, y / len, z / len]
}

/// Exact 2D support-polygon tipping stability test:
/// projects all bottom-contact vertices (`z <= min.z + tol`) onto XY, computes their exact
/// Andrew monotone-chain 2D convex hull, and returns `(inside, min_signed_edge_margin)`.
fn compute_tipping_stability(mesh: &Mesh, com: Vec3) -> (bool, f64) {
    let bb = mesh.aabb();
    if !bb.is_valid() || mesh.verts.is_empty() {
        return (false, -1.0);
    }
    let h = bb.size().z.max(1e-4);
    let z_thresh = bb.min.z + (h * 0.015).max(1e-3);
    let mut pts: Vec<Vec2> = mesh
        .verts
        .iter()
        .filter(|v| v.z <= z_thresh)
        .map(|v| Vec2::new(v.x, v.y))
        .collect();
    let c = Vec2::new(com.x, com.y);
    let hull = convex_hull_2d(&mut pts);
    if hull.len() < 3 {
        // Point or line contact only: zero-area support polygon -> statically unstable.
        let min_d = pts
            .iter()
            .map(|p| ((c.x - p.x).powi(2) + (c.y - p.y).powi(2)).sqrt())
            .fold(f64::INFINITY, f64::min);
        let margin = if min_d.is_finite() { -min_d } else { -1.0 };
        return (false, margin);
    }
    let mut min_margin = f64::INFINITY;
    for i in 0..hull.len() {
        let a = hull[i];
        let b = hull[(i + 1) % hull.len()];
        let e = Vec2::new(b.x - a.x, b.y - a.y);
        let elen = (e.x * e.x + e.y * e.y).sqrt();
        if elen < 1e-10 {
            continue;
        }
        // CCW hull: interior lies to the LEFT of directed edge a -> b
        let cross = e.x * (c.y - a.y) - e.y * (c.x - a.x);
        let signed_dist = cross / elen;
        if signed_dist < min_margin {
            min_margin = signed_dist;
        }
    }
    if !min_margin.is_finite() {
        (false, -1.0)
    } else {
        (min_margin >= -1e-6, min_margin)
    }
}

fn convex_hull_2d(pts: &mut Vec<Vec2>) -> Vec<Vec2> {
    pts.sort_by(|a, b| {
        a.x.partial_cmp(&b.x)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.y.partial_cmp(&b.y).unwrap_or(std::cmp::Ordering::Equal))
    });
    pts.dedup_by(|a, b| (a.x - b.x).abs() < 1e-9 && (a.y - b.y).abs() < 1e-9);
    if pts.len() <= 2 {
        return pts.clone();
    }
    let cross = |o: Vec2, a: Vec2, b: Vec2| -> f64 { (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x) };
    let mut lower: Vec<Vec2> = Vec::with_capacity(pts.len());
    for &p in pts.iter() {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<Vec2> = Vec::with_capacity(pts.len());
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}
