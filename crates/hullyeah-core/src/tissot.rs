//! Tissot's indicatrix for UV maps.
//!
//! Cartographers measure how a projection distorts the globe with Tissot's indicatrix: the image of an
//! infinitesimal circle is an ellipse with semi-axes `a >= b`. Its area `a * b` is the area scale and
//! `omega = 2 * asin((a - b) / (a + b))` is the largest angle the map bends (PROJ's `angular_distortion`).
//! A UV map is a projection of the surface into the texture square, so the same two numbers say how a
//! texture is stretched there: `texel_cv` already measures the spread of area scale, and `omega` measures
//! the shear that `texel_cv` cannot see.
//!
//! On a triangle mesh the UV map is linear per face, so the per-face Jacobian approximates the smooth map
//! only to first order: on a lat/long sphere a face's two edges sit at different latitudes and pick up
//! `~tan(lat) * dlat / 2` radians of spurious shear. [`uv_distortion`] removes that bias by averaging the
//! surface-from-UV derivative over each corner's fan inside one chart (a seam splits the fan), then reading
//! each face's ellipse from the mean of its three corners. On regular grids the first-order terms cancel and
//! the estimate converges at second order. Faces on a chart boundary see a one-sided fan and keep a
//! first-order bias (smaller than the raw one); a single isolated face reports its raw value.

use std::collections::HashMap;

use crate::math::{Vec2, Vec3};
use crate::mesh::Mesh;

/// Semi-axes of the indicatrix of the surface-to-UV map, in UV units per surface unit (`a >= b`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tissot {
    pub a: f64,
    pub b: f64,
}

impl Tissot {
    /// Ratio of UV area to surface area.
    pub fn area_scale(&self) -> f64 {
        self.a * self.b
    }

    /// Maximum angular deformation in radians, `2 asin((a - b) / (a + b))`, in `[0, pi]`.
    pub fn omega(&self) -> f64 {
        if self.a + self.b <= 0.0 || !self.a.is_finite() || !self.b.is_finite() {
            return std::f64::consts::PI;
        }
        2.0 * ((self.a - self.b) / (self.a + self.b))
            .clamp(0.0, 1.0)
            .asin()
    }

    /// Indicatrix of the map whose inverse has derivative columns `du = dP/du`, `dv = dP/dv`.
    /// The first fundamental form `G = D^T D` has eigenvalues `l1 >= l2`; the forward map scales by `1 / sqrt(l)`.
    pub fn from_inverse_derivative(du: Vec3, dv: Vec3) -> Option<Tissot> {
        let e = du.dot(du);
        let f = du.dot(dv);
        let g = dv.dot(dv);
        let half_tr = 0.5 * (e + g);
        let disc = (0.25 * (e - g) * (e - g) + f * f).sqrt();
        let l1 = half_tr + disc;
        let l2 = half_tr - disc;
        if !(l2 > 0.0) || !l1.is_finite() {
            return None;
        }
        Some(Tissot {
            a: 1.0 / l2.sqrt(),
            b: 1.0 / l1.sqrt(),
        })
    }
}

/// Derivative of surface position with respect to `(u, v)` on one linear face, plus twice its signed UV area.
/// `None` when the face is degenerate in 3D or collapses to a line in UV.
pub fn face_inverse_derivative(p: [Vec3; 3], uv: [Vec2; 3]) -> Option<(Vec3, Vec3, f64)> {
    let e1 = p[1] - p[0];
    let e2 = p[2] - p[0];
    if e1.cross(e2).len_sq() <= 1e-30 {
        return None;
    }
    let d1 = Vec2::new(uv[1].x - uv[0].x, uv[1].y - uv[0].y);
    let d2 = Vec2::new(uv[2].x - uv[0].x, uv[2].y - uv[0].y);
    let det = d1.x * d2.y - d2.x * d1.y;
    let scale = d1.x.abs().max(d1.y.abs()).max(d2.x.abs()).max(d2.y.abs());
    if !det.is_finite() || det.abs() <= 1e-14 * scale * scale || scale <= 0.0 {
        return None;
    }
    let inv = 1.0 / det;
    let du = (e1 * d2.y - e2 * d1.y) * inv;
    let dv = (e2 * d1.x - e1 * d2.x) * inv;
    Some((du, dv, det))
}

/// Raw indicatrix of a single linear face (first-order accurate on curved surfaces).
pub fn face_tissot(p: [Vec3; 3], uv: [Vec2; 3]) -> Option<Tissot> {
    let (du, dv, _) = face_inverse_derivative(p, uv)?;
    Tissot::from_inverse_derivative(du, dv)
}

/// Distortion summary of a mesh's current per-corner UVs, weighted by surface area.
#[derive(Debug, Clone, Default)]
pub struct UvDistortion {
    /// Per-face indicatrix after corner smoothing; `None` for folded, collapsed or degenerate faces.
    pub faces: Vec<Option<Tissot>>,
    /// Per-face omega in degrees (folded and collapsed faces count as 180).
    pub omega_deg: Vec<f64>,
    /// Area-weighted 95th percentile of `omega_deg`.
    pub omega_p95_deg: f64,
    /// Area-weighted mean of `omega_deg`.
    pub omega_mean_deg: f64,
    /// Fraction of surface area on faces that are folded against their chart or collapsed in UV.
    pub folded_area_frac: f64,
    /// Number of UV charts (faces joined by shared UV edges).
    pub charts: usize,
}

#[inline]
fn corner_key(v: usize, uv: Vec2) -> (usize, u64, u64) {
    // `+ 0.0` maps -0.0 to 0.0 so both signs of zero land in one bucket.
    (v, (uv.x + 0.0).to_bits(), (uv.y + 0.0).to_bits())
}

fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// Tissot distortion of `mesh.uvs` (per-corner UVs, one `[Vec2; 3]` per triangle).
///
/// With `smooth` the derivative is averaged over each chart-local corner fan first (see the module docs);
/// without it every face reports its own linear map. Faces whose UV orientation disagrees with the
/// area-weighted orientation of their chart (folds) and faces collapsed in UV count as `omega = 180`.
pub fn uv_distortion(mesh: &Mesh, smooth: bool) -> UvDistortion {
    uv_distortion_of(mesh, &mesh.uvs, smooth)
}

/// [`uv_distortion`] for candidate per-corner `uvs` that are not (yet) stored on `mesh`.
pub fn uv_distortion_of(mesh: &Mesh, uvs: &[[Vec2; 3]], smooth: bool) -> UvDistortion {
    let n = mesh.tris.len();
    if n == 0 || uvs.len() != n {
        return UvDistortion::default();
    }
    let areas: Vec<f64> = mesh.tris.iter().map(|&t| mesh.tri_area(t)).collect();
    let derivs: Vec<Option<(Vec3, Vec3, f64)>> = mesh
        .tris
        .iter()
        .zip(uvs)
        .map(|(&t, &uv)| {
            face_inverse_derivative([mesh.verts[t[0]], mesh.verts[t[1]], mesh.verts[t[2]]], uv)
        })
        .collect();

    // Corner groups: a mesh vertex with one UV position. Faces sharing two corner groups share a UV edge,
    // so they lie in the same chart; union-find over those edges gives the charts.
    let mut groups: HashMap<(usize, u64, u64), usize> = HashMap::with_capacity(n * 2);
    let mut face_groups = vec![[0usize; 3]; n];
    for (fi, (&t, uv)) in mesh.tris.iter().zip(uvs).enumerate() {
        for k in 0..3 {
            let next = groups.len();
            face_groups[fi][k] = *groups.entry(corner_key(t[k], uv[k])).or_insert(next);
        }
    }
    let mut parent: Vec<usize> = (0..n).collect();
    let mut edge_owner: HashMap<(usize, usize), usize> = HashMap::with_capacity(n * 2);
    for fi in 0..n {
        let g = face_groups[fi];
        for (a, b) in [(g[0], g[1]), (g[1], g[2]), (g[2], g[0])] {
            if a == b {
                continue;
            }
            let key = if a < b { (a, b) } else { (b, a) };
            match edge_owner.get(&key) {
                Some(&other) => {
                    let (ra, rb) = (find(&mut parent, fi), find(&mut parent, other));
                    if ra != rb {
                        parent[ra] = rb;
                    }
                }
                None => {
                    edge_owner.insert(key, fi);
                }
            }
        }
    }
    let charts = (0..n).filter(|&fi| find(&mut parent, fi) == fi).count();
    let mut chart_sign: HashMap<usize, f64> = HashMap::new();
    for fi in 0..n {
        if let Some((_, _, det)) = derivs[fi] {
            let r = find(&mut parent, fi);
            *chart_sign.entry(r).or_insert(0.0) += det.signum() * areas[fi];
        }
    }
    let usable: Vec<bool> = (0..n)
        .map(|fi| match derivs[fi] {
            Some((_, _, det)) => {
                let r = find(&mut parent, fi);
                let s = chart_sign.get(&r).copied().unwrap_or(0.0);
                s == 0.0 || det.signum() == s.signum()
            }
            None => false,
        })
        .collect();

    let mut faces: Vec<Option<Tissot>> = vec![None; n];
    if smooth {
        let ng = groups.len();
        let mut acc_u = vec![Vec3::ZERO; ng];
        let mut acc_v = vec![Vec3::ZERO; ng];
        let mut acc_w = vec![0.0f64; ng];
        for fi in 0..n {
            if !usable[fi] {
                continue;
            }
            let (du, dv, _) = derivs[fi].unwrap();
            let w = areas[fi];
            for &g in &face_groups[fi] {
                acc_u[g] = acc_u[g] + du * w;
                acc_v[g] = acc_v[g] + dv * w;
                acc_w[g] += w;
            }
        }
        for fi in 0..n {
            if !usable[fi] {
                continue;
            }
            let mut du = Vec3::ZERO;
            let mut dv = Vec3::ZERO;
            for &g in &face_groups[fi] {
                let inv = 1.0 / acc_w[g];
                du = du + acc_u[g] * inv;
                dv = dv + acc_v[g] * inv;
            }
            faces[fi] = Tissot::from_inverse_derivative(du * (1.0 / 3.0), dv * (1.0 / 3.0));
        }
    } else {
        for fi in 0..n {
            if usable[fi] {
                let (du, dv, _) = derivs[fi].unwrap();
                faces[fi] = Tissot::from_inverse_derivative(du, dv);
            }
        }
    }

    let omega_deg: Vec<f64> = faces
        .iter()
        .map(|f| f.map_or(180.0, |t| t.omega().to_degrees()))
        .collect();
    let total: f64 = areas.iter().sum();
    if total <= 0.0 {
        return UvDistortion {
            faces,
            omega_deg,
            charts,
            ..Default::default()
        };
    }
    let folded: f64 = (0..n)
        .filter(|&i| faces[i].is_none())
        .map(|i| areas[i])
        .sum();
    let mean = (0..n).map(|i| omega_deg[i] * areas[i]).sum::<f64>() / total;
    UvDistortion {
        omega_p95_deg: weighted_percentile(&omega_deg, &areas, 0.95),
        omega_mean_deg: mean,
        folded_area_frac: folded / total,
        charts,
        faces,
        omega_deg,
    }
}

/// Smallest value `x` such that values `<= x` carry at least `q` of the total weight.
pub fn weighted_percentile(values: &[f64], weights: &[f64], q: f64) -> f64 {
    let mut idx: Vec<usize> = (0..values.len()).filter(|&i| weights[i] > 0.0).collect();
    if idx.is_empty() {
        return 0.0;
    }
    idx.sort_by(|&a, &b| {
        values[a]
            .partial_cmp(&values[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let total: f64 = idx.iter().map(|&i| weights[i]).sum();
    let target = q.clamp(0.0, 1.0) * total;
    let mut acc = 0.0;
    for &i in &idx {
        acc += weights[i];
        if acc >= target {
            return values[i];
        }
    }
    values[*idx.last().unwrap()]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_sphere(
        rows: usize,
        cols: usize,
        lat_max_deg: f64,
        proj: impl Fn(f64, f64) -> Vec2,
    ) -> Mesh {
        let mut m = Mesh::new("sphere");
        let lat_max = lat_max_deg.to_radians();
        for i in 0..=rows {
            let lat = -lat_max + 2.0 * lat_max * i as f64 / rows as f64;
            for j in 0..=cols {
                let lon =
                    -std::f64::consts::PI + 2.0 * std::f64::consts::PI * j as f64 / cols as f64;
                m.verts.push(Vec3::new(
                    lat.cos() * lon.cos(),
                    lat.cos() * lon.sin(),
                    lat.sin(),
                ));
            }
        }
        let id = |i: usize, j: usize| i * (cols + 1) + j;
        let ll = |i: usize, j: usize| {
            let lat = -lat_max + 2.0 * lat_max * i as f64 / rows as f64;
            let lon = -std::f64::consts::PI + 2.0 * std::f64::consts::PI * j as f64 / cols as f64;
            proj(lat, lon)
        };
        for i in 0..rows {
            for j in 0..cols {
                m.tris.push([id(i, j), id(i, j + 1), id(i + 1, j + 1)]);
                m.uvs.push([ll(i, j), ll(i, j + 1), ll(i + 1, j + 1)]);
                m.tris.push([id(i, j), id(i + 1, j + 1), id(i + 1, j)]);
                m.uvs.push([ll(i, j), ll(i + 1, j + 1), ll(i + 1, j)]);
            }
        }
        m
    }

    fn mercator(lat: f64, lon: f64) -> Vec2 {
        Vec2::new(lon, (std::f64::consts::FRAC_PI_4 + 0.5 * lat).tan().ln())
    }

    #[test]
    fn isometry_and_similarity_have_no_angle_distortion() {
        let p = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(0.5, 1.5, 0.0),
        ];
        let uv = [
            Vec2::new(0.1, 0.1),
            Vec2::new(0.1, 1.1),
            Vec2::new(-0.65, 0.35),
        ];
        let t = face_tissot(p, uv).unwrap();
        assert!(t.omega().to_degrees() < 1e-9, "{t:?}");
        assert!((t.area_scale() - 0.25).abs() < 1e-12);
    }

    #[test]
    fn known_stretch_matches_closed_form() {
        // u = 2x, v = y: a = 2, b = 1, omega = 2 asin(1/3).
        let p = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let uv = [
            Vec2::new(0.0, 0.0),
            Vec2::new(2.0, 0.0),
            Vec2::new(0.0, 1.0),
        ];
        let t = face_tissot(p, uv).unwrap();
        assert!((t.a - 2.0).abs() < 1e-12 && (t.b - 1.0).abs() < 1e-12);
        assert!((t.omega() - 2.0 * (1.0f64 / 3.0).asin()).abs() < 1e-12);
    }

    #[test]
    fn folded_face_counts_as_full_distortion() {
        // Flat 6x6 grid with identity UVs; drag one interior vertex's UV across its neighbours so the
        // faces around it fold over against the rest of the chart.
        let mut m = grid_sphere(6, 6, 1e-3, |lat, lon| Vec2::new(lon, lat));
        let k = 6 * 7 + 3;
        m.verts = (0..49)
            .map(|i| Vec3::new((i % 7) as f64, (i / 7) as f64, 0.0))
            .collect();
        m.uvs = m
            .tris
            .iter()
            .map(|t| {
                let uv = |v: usize| {
                    let p = Vec2::new((v % 7) as f64, (v / 7) as f64);
                    if v == k {
                        Vec2::new(p.x + 2.5, p.y)
                    } else {
                        p
                    }
                };
                [uv(t[0]), uv(t[1]), uv(t[2])]
            })
            .collect();
        let d = uv_distortion(&m, true);
        let folded: Vec<usize> = (0..m.tris.len())
            .filter(|&i| d.faces[i].is_none())
            .collect();
        assert!(
            !folded.is_empty() && folded.len() < 6,
            "folded faces: {folded:?}"
        );
        assert!(folded
            .iter()
            .all(|&i| m.tris[i].contains(&k) && d.omega_deg[i] == 180.0));
        assert!(d.folded_area_frac > 0.0 && d.folded_area_frac < 0.1);
    }

    #[test]
    fn smoothed_mercator_is_conformal_to_a_tenth_of_a_degree() {
        let m = grid_sphere(120, 240, 70.0, mercator);
        let smooth = uv_distortion(&m, true);
        let raw = uv_distortion(&m, false);
        // The raw per-face reading carries first-order shear; corner smoothing must remove it.
        assert!(
            raw.omega_p95_deg > smooth.omega_p95_deg * 5.0,
            "raw {} smooth {}",
            raw.omega_p95_deg,
            smooth.omega_p95_deg
        );
        assert!(
            smooth.omega_p95_deg < 0.1,
            "smoothed mercator omega p95 = {}",
            smooth.omega_p95_deg
        );
    }

    #[test]
    fn plate_carree_matches_analytic_omega() {
        // Equirectangular: a = sec(lat), b = 1 (sphere R = 1), omega = 2 asin((sec - 1)/(sec + 1)).
        let m = grid_sphere(90, 180, 60.0, |lat, lon| Vec2::new(lon, lat));
        let d = uv_distortion(&m, true);
        let mut worst = 0.0f64;
        let interior = |fi: usize| {
            let row = fi / (2 * 180);
            row > 0 && row < 89 && (fi % (2 * 180)) / 2 != 0 && (fi % (2 * 180)) / 2 != 179
        };
        for (fi, &t) in m.tris.iter().enumerate() {
            if !interior(fi) {
                continue;
            }
            let c = (m.verts[t[0]] + m.verts[t[1]] + m.verts[t[2]]) * (1.0 / 3.0);
            let lat = c.z.atan2((c.x * c.x + c.y * c.y).sqrt());
            let sec = 1.0 / lat.cos();
            let truth = 2.0 * ((sec - 1.0) / (sec + 1.0)).asin();
            worst = worst.max((d.omega_deg[fi] - truth.to_degrees()).abs());
        }
        assert!(
            worst < 0.1,
            "worst interior plate carree omega error {worst} deg"
        );
        // Faces on a chart boundary see a one-sided fan, so they keep the raw first-order bias.
    }
}
