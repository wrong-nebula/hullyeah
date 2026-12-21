use crate::math::{Vec2, Vec3};
use crate::mesh::Mesh;
use crate::repair::{fill_holes, fix_normals, weld_ex};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

/// Diagnostic report returned by `align_principal`.
#[derive(Debug, Clone)]
pub struct CadAlignReport {
    pub method: &'static str,
    pub rotation_deg: f64,
    pub axis_aligned_area_ratio: f64,
}

/// Align a mesh's canonical principal axes to world `(X, Y, Z)` for CAD/Forma ingestion.
///
/// - `mode`: `"auto"` (default: snaps orthogonal dominant planar face clusters when they cover
///   >=25% of surface area, falling back to area-weighted PCA on organic/noisy scans),
///   `"faces"` (force dominant planar face frame), or `"pca"` (force area-weighted PCA).
/// - `prefer_up`: `"z"` / `"current"` (default: keep whichever principal axis is closest to `+Z`
///   pointing upward so tilted scans snap upright without flipping), `"tallest"` (longest extent
///   to `+Z`), or `"shortest"` (shortest extent to `+Z`).
pub fn align_principal(mesh: &mut Mesh, prefer_up: &str, mode: &str) -> CadAlignReport {
    if mesh.verts.is_empty() || mesh.tris.is_empty() {
        return CadAlignReport {
            method: "none",
            rotation_deg: 0.0,
            axis_aligned_area_ratio: 0.0,
        };
    }

    let (frame, method) = match mode.to_ascii_lowercase().as_str() {
        "pca" => (area_weighted_pca_frame(mesh), "pca"),
        "faces" | "planar" => {
            if let Some(f) = dominant_face_normal_frame(mesh, 0.05) {
                (f, "faces")
            } else {
                (area_weighted_pca_frame(mesh), "pca")
            }
        }
        _ => {
            if let Some(f) = dominant_face_normal_frame(mesh, 0.25) {
                (f, "faces")
            } else {
                (area_weighted_pca_frame(mesh), "pca")
            }
        }
    };

    // Measure span along each orthonormal frame axis
    let mut extents = [0.0_f64; 3];
    for k in 0..3 {
        let ax = frame[k];
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &v in &mesh.verts {
            let p = v.dot(ax);
            if p < lo {
                lo = p;
            }
            if p > hi {
                hi = p;
            }
        }
        extents[k] = (hi - lo).max(0.0);
    }

    // Choose which axis becomes +Z
    let z_idx = match prefer_up.to_ascii_lowercase().as_str() {
        "tallest" | "longest" | "max" => {
            let mut best = 0;
            for k in 1..3 {
                if extents[k] > extents[best] {
                    best = k;
                }
            }
            best
        }
        "shortest" | "min" | "flat" => {
            let mut best = 0;
            for k in 1..3 {
                if extents[k] < extents[best] {
                    best = k;
                }
            }
            best
        }
        _ => {
            // Default "z" / "current": axis closest to current world +Z
            let mut best = 0;
            let mut best_dot = frame[0].z.abs();
            for k in 1..3 {
                let d = frame[k].z.abs();
                if d > best_dot {
                    best_dot = d;
                    best = k;
                }
            }
            best
        }
    };

    let mut z_axis = frame[z_idx];
    if z_axis.z < 0.0 {
        z_axis = -z_axis;
    }

    let rem: Vec<usize> = (0..3).filter(|&k| k != z_idx).collect();
    let (i0, i1) = (rem[0], rem[1]);
    let max_h = extents[i0].max(extents[i1]).max(1e-9);
    let x_idx = if (extents[i0] - extents[i1]).abs() <= 1e-3 * max_h {
        // Nearly equal horizontal extents (square cross-section): pick axis closest to +X
        if frame[i0].x.abs() >= frame[i1].x.abs() {
            i0
        } else {
            i1
        }
    } else if extents[i0] >= extents[i1] {
        i0
    } else {
        i1
    };

    let mut x_axis = (frame[x_idx] - z_axis * frame[x_idx].dot(z_axis)).norm();
    if x_axis.x < -1e-6 || (x_axis.x.abs() <= 1e-6 && x_axis.y < 0.0) {
        x_axis = -x_axis;
    }
    let y_axis = z_axis.cross(x_axis).norm();
    // Re-orthonormalize x_axis = y × z to guarantee exact right-handed frame (det = +1)
    let x_axis = y_axis.cross(z_axis).norm();

    // Rotation angle from identity: R has rows (x_axis, y_axis, z_axis), trace = x.x + y.y + z.z
    let trace = (x_axis.x + y_axis.y + z_axis.z).clamp(-1.0, 3.0);
    let rotation_deg = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0).acos().to_degrees();

    let center = mesh.aabb().center();
    for v in &mut mesh.verts {
        let d = *v - center;
        *v = center + Vec3::new(d.dot(x_axis), d.dot(y_axis), d.dot(z_axis));
    }
    mesh.transform_surfaces_ortho(center, x_axis, y_axis, z_axis);

    let axis_aligned_area_ratio = compute_axis_alignment_ratio(mesh, 5.0);
    CadAlignReport {
        method,
        rotation_deg,
        axis_aligned_area_ratio,
    }
}

/// Fraction of total surface area whose face normals lie within `tol_deg` of `±X, ±Y, ±Z`.
fn compute_axis_alignment_ratio(mesh: &Mesh, tol_deg: f64) -> f64 {
    let cos_t = tol_deg.to_radians().cos();
    let mut total = 0.0;
    let mut aligned = 0.0;
    for &t in &mesh.tris {
        let cr = (mesh.verts[t[1]] - mesh.verts[t[0]]).cross(mesh.verts[t[2]] - mesh.verts[t[0]]);
        let len = cr.len();
        if len < 1e-14 {
            continue;
        }
        let area = 0.5 * len;
        let n = cr / len;
        total += area;
        if n.x.abs() >= cos_t || n.y.abs() >= cos_t || n.z.abs() >= cos_t {
            aligned += area;
        }
    }
    if total > 1e-12 {
        aligned / total
    } else {
        0.0
    }
}

/// Find dominant orthogonal planar face-normal frame using unsigned-axis Gauss-sphere clustering.
/// Opposite parallel faces (`+n` and `-n`, e.g. top+bottom of a box) reinforce the same axis.
fn dominant_face_normal_frame(mesh: &Mesh, min_coverage: f64) -> Option<[Vec3; 3]> {
    let mut faces: Vec<(Vec3, f64)> = Vec::with_capacity(mesh.tris.len());
    let mut total_area = 0.0;
    for &t in &mesh.tris {
        let cr = (mesh.verts[t[1]] - mesh.verts[t[0]]).cross(mesh.verts[t[2]] - mesh.verts[t[0]]);
        let len = cr.len();
        if len < 1e-14 {
            continue;
        }
        let area = 0.5 * len;
        faces.push((cr / len, area));
        total_area += area;
    }
    if faces.is_empty() || total_area < 1e-12 {
        return None;
    }

    // Sort largest faces first so dominant planes seed the clusters cleanly
    faces.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));

    let cos_cluster = 10.0_f64.to_radians().cos();
    struct Cluster {
        sum: Vec3,
        axis: Vec3,
        area: f64,
    }
    let mut clusters: Vec<Cluster> = Vec::new();
    for &(n, area) in &faces {
        let mut best_idx: Option<usize> = None;
        let mut best_dot = cos_cluster;
        for (ci, c) in clusters.iter().enumerate() {
            let d = n.dot(c.axis).abs();
            if d >= best_dot {
                best_dot = d;
                best_idx = Some(ci);
            }
        }
        if let Some(ci) = best_idx {
            let sign = if n.dot(clusters[ci].axis) >= 0.0 {
                1.0
            } else {
                -1.0
            };
            clusters[ci].sum = clusters[ci].sum + n * (area * sign);
            clusters[ci].area += area;
            let norm = clusters[ci].sum.norm();
            if norm.len_sq() > 1e-12 {
                clusters[ci].axis = norm;
            }
        } else if clusters.len() < 128 {
            clusters.push(Cluster {
                sum: n * area,
                axis: n,
                area,
            });
        }
    }

    clusters.sort_by(|a, b| b.area.partial_cmp(&a.area).unwrap_or(Ordering::Equal));
    if clusters.len() < 2 {
        return None;
    }

    // Search top pairs for highest-coverage nearly orthogonal pair (|a · b| < 0.20)
    let top_k = clusters.len().min(16);
    let mut best_pair: Option<(usize, usize, f64)> = None;
    for i in 0..top_k {
        for j in (i + 1)..top_k {
            if clusters[i].axis.dot(clusters[j].axis).abs() < 0.20 {
                let c0 = clusters[i].axis;
                let c1 = (clusters[j].axis - c0 * clusters[j].axis.dot(c0)).norm();
                let c2 = c0.cross(c1).norm();
                let mut cov = clusters[i].area + clusters[j].area;
                for (k, cl) in clusters.iter().enumerate().take(top_k) {
                    if k != i && k != j && cl.axis.dot(c2).abs() >= cos_cluster {
                        cov += cl.area;
                    }
                }
                if best_pair.map_or(true, |b| cov > b.2) {
                    best_pair = Some((i, j, cov));
                }
            }
        }
    }

    let (i, j, cov) = best_pair?;
    if cov / total_area < min_coverage {
        return None;
    }

    let mut e0 = clusters[i].axis.norm();
    let mut e1 = (clusters[j].axis - e0 * clusters[j].axis.dot(e0)).norm();
    let mut e2 = e0.cross(e1).norm();

    // Two orthogonalized weighted refinement iterations against all near-aligned faces
    let refine_cos = 12.0_f64.to_radians().cos();
    for _ in 0..2 {
        let axes = [e0, e1, e2];
        let mut sums = [Vec3::ZERO; 3];
        let mut weights = [0.0_f64; 3];
        for &(n, area) in &faces {
            let mut best_k = None;
            let mut best_d = refine_cos;
            for k in 0..3 {
                let d = n.dot(axes[k]).abs();
                if d > best_d {
                    best_d = d;
                    best_k = Some(k);
                }
            }
            if let Some(k) = best_k {
                let s = if n.dot(axes[k]) >= 0.0 { 1.0 } else { -1.0 };
                sums[k] = sums[k] + n * (area * s);
                weights[k] += area;
            }
        }
        // Order by refined weight descending before Gram-Schmidt so the strongest planes anchor the frame
        let mut ord = [0usize, 1, 2];
        ord.sort_by(|&a, &b| {
            weights[b]
                .partial_cmp(&weights[a])
                .unwrap_or(Ordering::Equal)
        });
        let a0 = if weights[ord[0]] > 1e-12 {
            sums[ord[0]].norm()
        } else {
            axes[ord[0]]
        };
        let a1_raw = if weights[ord[1]] > 1e-12 {
            sums[ord[1]].norm()
        } else {
            axes[ord[1]]
        };
        let a1 = (a1_raw - a0 * a1_raw.dot(a0)).norm();
        if a0.len_sq() > 0.5 && a1.len_sq() > 0.5 {
            e0 = a0;
            e1 = a1;
            e2 = e0.cross(e1).norm();
        }
    }

    Some([e0, e1, e2])
}

/// Area-weighted surface covariance PCA frame via exact 3x3 symmetric Jacobi eigensolver.
fn area_weighted_pca_frame(mesh: &Mesh) -> [Vec3; 3] {
    let default = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    ];
    let mut total_area = 0.0;
    let mut mean = Vec3::ZERO;
    for &t in &mesh.tris {
        let a = mesh.verts[t[0]];
        let b = mesh.verts[t[1]];
        let c = mesh.verts[t[2]];
        let area = 0.5 * (b - a).cross(c - a).len();
        if area < 1e-14 {
            continue;
        }
        mean = mean + ((a + b + c) / 3.0) * area;
        total_area += area;
    }
    if total_area < 1e-12 {
        return default;
    }
    mean = mean / total_area;

    // Exact area-weighted triangle covariance: A/12 * (9*m*m^T + a*a^T + b*b^T + c*c^T)
    let mut cov = [[0.0_f64; 3]; 3];
    for &t in &mesh.tris {
        let a = mesh.verts[t[0]] - mean;
        let b = mesh.verts[t[1]] - mean;
        let c = mesh.verts[t[2]] - mean;
        let area = 0.5 * (b - a).cross(c - a).len();
        if area < 1e-14 {
            continue;
        }
        let m = (a + b + c) / 3.0;
        let w = area / 12.0;
        let pts = [(m, 9.0), (a, 1.0), (b, 1.0), (c, 1.0)];
        for (p, mult) in pts {
            let wm = w * mult;
            let arr = [p.x, p.y, p.z];
            for r in 0..3 {
                for col in r..3 {
                    cov[r][col] += wm * arr[r] * arr[col];
                }
            }
        }
    }
    cov[1][0] = cov[0][1];
    cov[2][0] = cov[0][2];
    cov[2][1] = cov[1][2];

    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..24 {
        let (mut p, mut q, mut best) = (0usize, 1usize, cov[0][1].abs());
        if cov[0][2].abs() > best {
            best = cov[0][2].abs();
            p = 0;
            q = 2;
        }
        if cov[1][2].abs() > best {
            best = cov[1][2].abs();
            p = 1;
            q = 2;
        }
        if best < 1e-15 {
            break;
        }
        let tau = (cov[q][q] - cov[p][p]) / (2.0 * cov[p][q]);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let r = 3 - p - q;
        let app = cov[p][p];
        let aqq = cov[q][q];
        let apq = cov[p][q];
        cov[p][p] = app - t * apq;
        cov[q][q] = aqq + t * apq;
        cov[p][q] = 0.0;
        cov[q][p] = 0.0;
        let arp = cov[r][p];
        let arq = cov[r][q];
        cov[r][p] = c * arp - s * arq;
        cov[p][r] = cov[r][p];
        cov[r][q] = s * arp + c * arq;
        cov[q][r] = cov[r][q];
        for row in 0..3 {
            let vrp = v[row][p];
            let vrq = v[row][q];
            v[row][p] = c * vrp - s * vrq;
            v[row][q] = s * vrp + c * vrq;
        }
    }

    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| cov[j][j].partial_cmp(&cov[i][i]).unwrap_or(Ordering::Equal));
    let e0 = Vec3::new(v[0][order[0]], v[1][order[0]], v[2][order[0]]).norm();
    let e1_raw = Vec3::new(v[0][order[1]], v[1][order[1]], v[2][order[1]]).norm();
    let e1 = (e1_raw - e0 * e1_raw.dot(e0)).norm();
    let e2 = e0.cross(e1).norm();
    if e0.len_sq() > 0.5 && e1.len_sq() > 0.5 && e2.len_sq() > 0.5 {
        [e0, e1, e2]
    } else {
        default
    }
}

/// Trim lumpy/rounded/noisy mesh bottoms against an exact horizontal plane `z = min.z + cut_depth`,
/// cap all resulting cross-section loops with planar ear-clipped triangles, and translate to `z = 0.0`.
///
/// Guarantees a dead-flat, grounded (`min.z == 0.0`), watertight CAD datum base suitable for
/// Forma booleans/workplanes and stable rigid-body simulation.
/// Returns the number of flat base-cap triangles created.
pub fn flatten_base(mesh: &mut Mesh, tol_ratio: f64, depth: Option<f64>) -> usize {
    let bb = mesh.aabb();
    if !bb.is_valid() || mesh.tris.is_empty() {
        return 0;
    }
    let h = bb.size().z;
    if h < 1e-9 {
        return 0;
    }

    let cut_depth = depth
        .unwrap_or_else(|| h * tol_ratio.clamp(1e-4, 0.45))
        .clamp(1e-6, h * 0.49);
    let mut z_cut = bb.min.z + cut_depth;

    // Symbolic perturbation: avoid slicing directly through an existing vertex height
    for _ in 0..8 {
        if mesh.verts.iter().any(|v| (v.z - z_cut).abs() <= 1e-9 * h) {
            z_cut += 1.37e-7 * h;
        } else {
            break;
        }
    }

    let keep_uvs = mesh.has_uvs();
    let keep_colors = mesh.has_colors();
    let keep_mats = mesh.has_materials();
    let keep_parts = mesh.has_parts();

    let mut new_verts = mesh.verts.clone();
    let mut new_colors = if keep_colors {
        mesh.colors.clone()
    } else {
        Vec::new()
    };
    let mut new_tris: Vec<[usize; 3]> = Vec::with_capacity(mesh.tris.len());
    let mut new_uvs: Vec<[Vec2; 3]> = if keep_uvs {
        Vec::with_capacity(mesh.tris.len())
    } else {
        Vec::new()
    };
    let mut new_mats: Vec<u16> = if keep_mats {
        Vec::with_capacity(mesh.tris.len())
    } else {
        Vec::new()
    };
    let mut new_parts: Vec<u16> = if keep_parts {
        Vec::with_capacity(mesh.tris.len())
    } else {
        Vec::new()
    };

    // Shared edge intersection cache (scoped per part so multi-part touching seams stay separate!)
    let mut edge_cache: HashMap<(u16, usize, usize), usize> = HashMap::new();

    let get_cut_vert = |part_id: u16,
                        i_a: usize,
                        i_b: usize,
                        verts: &mut Vec<Vec3>,
                        colors: &mut Vec<[f32; 4]>,
                        cache: &mut HashMap<(u16, usize, usize), usize>|
     -> (usize, f64) {
        let va = verts[i_a];
        let vb = verts[i_b];
        let denom = vb.z - va.z;
        let t = if denom.abs() > 1e-15 {
            ((z_cut - va.z) / denom).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let key = if i_a < i_b {
            (part_id, i_a, i_b)
        } else {
            (part_id, i_b, i_a)
        };
        if let Some(&idx) = cache.get(&key) {
            return (idx, t);
        }
        let p = Vec3::new(va.x + (vb.x - va.x) * t, va.y + (vb.y - va.y) * t, z_cut);
        let idx = verts.len();
        verts.push(p);
        if keep_colors {
            let ca = colors[i_a];
            let cb = colors[i_b];
            let tf = t as f32;
            colors.push([
                ca[0] + (cb[0] - ca[0]) * tf,
                ca[1] + (cb[1] - ca[1]) * tf,
                ca[2] + (cb[2] - ca[2]) * tf,
                ca[3] + (cb[3] - ca[3]) * tf,
            ]);
        }
        cache.insert(key, idx);
        (idx, t)
    };

    let lerp_uv = |a: Vec2, b: Vec2, t: f64| -> Vec2 {
        Vec2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
    };

    for (ti, &tri) in mesh.tris.iter().enumerate() {
        let pid = if keep_parts { mesh.tri_part[ti] } else { 0 };
        let mid = if keep_mats { mesh.tri_mat[ti] } else { 0 };
        let uv = if keep_uvs {
            mesh.uvs[ti]
        } else {
            [Vec2::ZERO; 3]
        };

        let above = [
            mesh.verts[tri[0]].z >= z_cut,
            mesh.verts[tri[1]].z >= z_cut,
            mesh.verts[tri[2]].z >= z_cut,
        ];
        let cnt = above.iter().filter(|&&b| b).count();
        match cnt {
            0 => continue,
            3 => {
                new_tris.push(tri);
                if keep_uvs {
                    new_uvs.push(uv);
                }
                if keep_mats {
                    new_mats.push(mid);
                }
                if keep_parts {
                    new_parts.push(pid);
                }
            }
            1 => {
                // Rotate so index 0 is the single above vertex
                let rot = if above[0] {
                    0
                } else if above[1] {
                    1
                } else {
                    2
                };
                let a = tri[rot];
                let b = tri[(rot + 1) % 3];
                let c = tri[(rot + 2) % 3];
                let uva = uv[rot];
                let uvb = uv[(rot + 1) % 3];
                let uvc = uv[(rot + 2) % 3];
                let (v_ab, tab) =
                    get_cut_vert(pid, a, b, &mut new_verts, &mut new_colors, &mut edge_cache);
                let (v_ac, tac) =
                    get_cut_vert(pid, a, c, &mut new_verts, &mut new_colors, &mut edge_cache);
                new_tris.push([a, v_ab, v_ac]);
                if keep_uvs {
                    new_uvs.push([uva, lerp_uv(uva, uvb, tab), lerp_uv(uva, uvc, tac)]);
                }
                if keep_mats {
                    new_mats.push(mid);
                }
                if keep_parts {
                    new_parts.push(pid);
                }
            }
            2 => {
                // Rotate so index 2 is the single below vertex (0 & 1 are above)
                let rot = if !above[2] {
                    0
                } else if !above[0] {
                    1
                } else {
                    2
                };
                let a = tri[rot];
                let b = tri[(rot + 1) % 3];
                let c = tri[(rot + 2) % 3];
                let uva = uv[rot];
                let uvb = uv[(rot + 1) % 3];
                let uvc = uv[(rot + 2) % 3];
                let (v_bc, tbc) =
                    get_cut_vert(pid, b, c, &mut new_verts, &mut new_colors, &mut edge_cache);
                let (v_ca, tca) =
                    get_cut_vert(pid, c, a, &mut new_verts, &mut new_colors, &mut edge_cache);
                let uv_bc = lerp_uv(uvb, uvc, tbc);
                let uv_ca = lerp_uv(uvc, uva, tca);
                new_tris.push([a, b, v_bc]);
                new_tris.push([a, v_bc, v_ca]);
                if keep_uvs {
                    new_uvs.push([uva, uvb, uv_bc]);
                    new_uvs.push([uva, uv_bc, uv_ca]);
                }
                if keep_mats {
                    new_mats.push(mid);
                    new_mats.push(mid);
                }
                if keep_parts {
                    new_parts.push(pid);
                    new_parts.push(pid);
                }
            }
            _ => unreachable!(),
        }
    }

    if new_tris.is_empty() {
        return 0;
    }

    mesh.verts = new_verts;
    mesh.colors = new_colors;
    mesh.tris = new_tris;
    mesh.uvs = new_uvs;
    mesh.tri_mat = new_mats;
    mesh.tri_part = new_parts;

    // Weld degenerate micro-edges while preserving separate parts, then cap all flat cut loops!
    let isolate_parts = mesh.used_part_count() > 1;
    weld_ex(mesh, (h * 1e-7).max(1e-8), isolate_parts);
    let tris_before_cap = mesh.tris.len();
    let max_loop = mesh.verts.len().max(256);
    fill_holes(mesh, max_loop);
    fix_normals(mesh);

    // Shift flattened cut plane cleanly to exact z = 0.0
    for v in &mut mesh.verts {
        v.z -= z_cut;
        if v.z.abs() < 1e-10 {
            v.z = 0.0;
        }
    }

    mesh.tris.len().saturating_sub(tris_before_cap)
}

#[derive(Clone, Copy)]
struct PlanarCand {
    cost: f64,
    u: usize,
    v: usize,
    gen_u: u32,
    gen_v: u32,
}

impl PartialEq for PlanarCand {
    fn eq(&self, other: &Self) -> bool {
        self.cost == other.cost && self.u == other.u && self.v == other.v
    }
}
impl Eq for PlanarCand {}
impl PartialOrd for PlanarCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for PlanarCand {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by cost
        other
            .cost
            .partial_cmp(&self.cost)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.u.cmp(&self.u))
            .then_with(|| other.v.cmp(&self.v))
    }
}

/// Coplanar & collinear-crease CAD facet simplification via exact half-edge collapse (`u -> v`).
///
/// - Collapses redundant interior flat-face vertices (1 plane) and straight-ridge collinear
///   vertices (2 planes whose intersection line passes through `v`), while strictly locking
///   3-plane CAD corners, curved surfaces exceeding `max_angle_deg`, material seams, and part boundaries.
/// - Preserves watertightness (`WT=ok`), exact CAD corners/dimensions, and never introduces drift
///   against original triangle normals.
/// - Returns the number of triangles removed.
pub fn simplify_planar(mesh: &mut Mesh, max_angle_deg: f64, max_dev_ratio: f64) -> usize {
    let initial_tris = mesh.tris.len();
    if initial_tris <= 4 || mesh.verts.is_empty() {
        return 0;
    }

    let cos_thresh = max_angle_deg.clamp(0.05, 30.0).to_radians().cos();
    let diag = mesh.aabb().size().len().max(1e-6);
    let max_dev = (max_dev_ratio.clamp(1e-7, 0.05) * diag).max(1e-9);

    let nv = mesh.verts.len();
    let nt = mesh.tris.len();
    let keep_mats = mesh.has_materials();
    let keep_parts = mesh.has_parts();
    let keep_uvs = mesh.has_uvs();
    let keep_colors = mesh.has_colors();

    let mut tris = mesh.tris.clone();
    let mut alive = vec![true; nt];
    let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut orig_n: Vec<Vec3> = Vec::with_capacity(nt);
    let mut orig_d: Vec<f64> = Vec::with_capacity(nt);

    for (ti, &t) in tris.iter().enumerate() {
        let a = mesh.verts[t[0]];
        let b = mesh.verts[t[1]];
        let c = mesh.verts[t[2]];
        let n = (b - a).cross(c - a).norm();
        orig_n.push(n);
        orig_d.push(-n.dot(a));
        vert_tris[t[0]].push(ti);
        vert_tris[t[1]].push(ti);
        vert_tris[t[2]].push(ti);
    }

    let mut vert_gen = vec![0u32; nv];

    let evaluate_half_edge = |u: usize,
                              v: usize,
                              verts: &[Vec3],
                              tris: &[[usize; 3]],
                              alive: &[bool],
                              vert_tris: &[Vec<usize>],
                              orig_n: &[Vec3],
                              orig_d: &[f64]|
     -> Option<f64> {
        if u == v {
            return None;
        }
        let tu_list = &vert_tris[u];
        let tv_list = &vert_tris[v];
        if tu_list.is_empty() || tv_list.is_empty() {
            return None;
        }

        // Gather alive triangles around u and check shared edge (u, v)
        let mut shared_tris = 0usize;
        let mut u_neighbors: HashSet<usize> = HashSet::with_capacity(tu_list.len() + 2);
        let mut u_part: Option<u16> = None;
        let mut shared_mats: [Option<u16>; 2] = [None, None];
        let mut other_mats_at_u: HashSet<u16> = HashSet::new();

        // Cluster normals of triangles incident to u (max 2 clusters allowed!)
        let mut clusters: Vec<Vec3> = Vec::with_capacity(3);
        let mut max_plane_err = 0.0_f64;
        let pv = verts[v];

        for &ti in tu_list {
            if !alive[ti] {
                continue;
            }
            let t = tris[ti];
            let contains_v = t[0] == v || t[1] == v || t[2] == v;
            if contains_v {
                if shared_tris < 2 && keep_mats {
                    shared_mats[shared_tris] = Some(mesh.tri_mat[ti]);
                }
                shared_tris += 1;
            }
            for &w in &t {
                if w != u {
                    u_neighbors.insert(w);
                }
            }
            if keep_parts {
                let p = mesh.tri_part[ti];
                if let Some(prev_p) = u_part {
                    if prev_p != p {
                        return None; // Never collapse across part boundary
                    }
                } else {
                    u_part = Some(p);
                }
            }
            if keep_mats {
                other_mats_at_u.insert(mesh.tri_mat[ti]);
            }

            // Distance of target vertex `v` to the original plane of every triangle around `u`
            let n = orig_n[ti];
            if n.len_sq() < 0.5 {
                return None;
            }
            let dist = (n.dot(pv) + orig_d[ti]).abs();
            if dist > max_dev {
                return None;
            }
            if dist > max_plane_err {
                max_plane_err = dist;
            }

            // Cluster plane normals around u: >2 distinct planes means u is a 3-plane CAD corner -> LOCK!
            let mut matched = false;
            for &cn in &clusters {
                if n.dot(cn) >= cos_thresh {
                    matched = true;
                    break;
                }
            }
            if !matched {
                if clusters.len() >= 2 {
                    return None;
                }
                clusters.push(n);
            }
        }

        if shared_tris == 0 || shared_tris > 2 {
            return None;
        }

        // Preserve material seams strictly: if u touches >1 material, only allow collapse along a 2-material seam edge
        if keep_mats && other_mats_at_u.len() > 1 {
            if other_mats_at_u.len() > 2 || shared_tris != 2 {
                return None;
            }
            let (Some(m0), Some(m1)) = (shared_mats[0], shared_mats[1]) else {
                return None;
            };
            if m0 == m1 {
                return None; // Moving a seam vertex into the interior of one material would distort the seam!
            }
        }

        // Boundary check: count boundary edges at u and verify link condition |N(u) ∩ N(v)| == shared_tris
        let mut v_neighbors: HashSet<usize> = HashSet::with_capacity(tv_list.len() + 2);
        let mut v_tri_sets: HashSet<[usize; 3]> = HashSet::with_capacity(tv_list.len());
        for &ti in tv_list {
            if !alive[ti] {
                continue;
            }
            let t = tris[ti];
            for &w in &t {
                if w != v {
                    v_neighbors.insert(w);
                }
            }
            let mut key = t;
            key.sort_unstable();
            v_tri_sets.insert(key);
        }

        let common_neighbors = u_neighbors
            .iter()
            .filter(|w| **w != v && v_neighbors.contains(w))
            .count();
        if common_neighbors != shared_tris {
            return None; // Violates manifold link condition!
        }

        // Check if u is on an open boundary edge (any edge (u, w) with only 1 incident alive tri)
        let mut edge_cnt: HashMap<usize, usize> = HashMap::with_capacity(u_neighbors.len());
        for &ti in tu_list {
            if !alive[ti] {
                continue;
            }
            for &w in &tris[ti] {
                if w != u {
                    *edge_cnt.entry(w).or_insert(0) += 1;
                }
            }
        }
        let u_on_boundary = edge_cnt.values().any(|&c| c == 1);
        if u_on_boundary && shared_tris != 1 {
            return None; // Only allow boundary vertices to collapse along the boundary edge itself!
        }

        // Verify every surviving triangle incident to u remains non-degenerate, non-flipped,
        // consistent with its original plane normal, and doesn't duplicate an existing triangle at v.
        for &ti in tu_list {
            if !alive[ti] {
                continue;
            }
            let t = tris[ti];
            if t[0] == v || t[1] == v || t[2] == v {
                continue; // This triangle will be removed
            }
            let nt_v = [
                if t[0] == u { v } else { t[0] },
                if t[1] == u { v } else { t[1] },
                if t[2] == u { v } else { t[2] },
            ];
            let mut key = nt_v;
            key.sort_unstable();
            if v_tri_sets.contains(&key) {
                return None; // Would create duplicate/non-manifold face!
            }
            let p0 = verts[nt_v[0]];
            let p1 = verts[nt_v[1]];
            let p2 = verts[nt_v[2]];
            let cr = (p1 - p0).cross(p2 - p0);
            let area2 = cr.len();
            if area2 < 1e-13 {
                return None;
            }
            let new_n = cr / area2;
            // Check against BOTH current normal and original uncollapsed normal (zero cumulative drift!)
            let old_cr = (verts[t[1]] - verts[t[0]]).cross(verts[t[2]] - verts[t[0]]);
            let old_len = old_cr.len();
            if old_len < 1e-14 || new_n.dot(old_cr / old_len) < cos_thresh {
                return None;
            }
            if new_n.dot(orig_n[ti]) < cos_thresh {
                return None;
            }
        }

        let edge_len = (pv - verts[u]).len();
        // Prioritize zero-deviation collapses and shorter edges (clean triangulations!)
        Some(max_plane_err * 1000.0 + edge_len * 1e-3)
    };

    // Seed heap with all valid directed half-edges
    let mut heap: BinaryHeap<PlanarCand> = BinaryHeap::with_capacity(nt * 2);
    let mut seeded: HashSet<(usize, usize)> = HashSet::with_capacity(nt * 3);
    for &t in &tris {
        for &(a, b) in &[(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            for (u, v) in [(a, b), (b, a)] {
                if seeded.insert((u, v)) {
                    if let Some(cost) = evaluate_half_edge(
                        u,
                        v,
                        &mesh.verts,
                        &tris,
                        &alive,
                        &vert_tris,
                        &orig_n,
                        &orig_d,
                    ) {
                        heap.push(PlanarCand {
                            cost,
                            u,
                            v,
                            gen_u: 0,
                            gen_v: 0,
                        });
                    }
                }
            }
        }
    }

    let mut removed_tris = 0usize;
    let mut live_tris = nt;
    while let Some(cand) = heap.pop() {
        if live_tris <= 4 {
            break;
        }
        if vert_gen[cand.u] != cand.gen_u || vert_gen[cand.v] != cand.gen_v {
            continue;
        }
        // Re-validate under current live topology
        if evaluate_half_edge(
            cand.u,
            cand.v,
            &mesh.verts,
            &tris,
            &alive,
            &vert_tris,
            &orig_n,
            &orig_d,
        )
        .is_none()
        {
            continue;
        }

        let u = cand.u;
        let v = cand.v;

        // Collect affected neighbors before mutating
        let mut affected_verts: HashSet<usize> = HashSet::new();
        affected_verts.insert(v);
        let u_tris_snapshot: Vec<usize> = vert_tris[u]
            .iter()
            .copied()
            .filter(|&ti| alive[ti])
            .collect();

        for ti in u_tris_snapshot {
            let t = tris[ti];
            for &w in &t {
                if w != u {
                    affected_verts.insert(w);
                }
            }
            if t[0] == v || t[1] == v || t[2] == v {
                alive[ti] = false;
                removed_tris += 1;
                live_tris -= 1;
            } else {
                for slot in &mut tris[ti] {
                    if *slot == u {
                        *slot = v;
                    }
                }
                vert_tris[v].push(ti);
            }
        }
        vert_tris[u].clear();
        vert_gen[u] = vert_gen[u].wrapping_add(1);

        // Clean dead entries on affected vertices and bump their generations
        for &w in &affected_verts {
            vert_tris[w].retain(|&ti| alive[ti]);
            vert_gen[w] = vert_gen[w].wrapping_add(1);
        }

        // Re-evaluate all half-edges touching affected vertices
        let mut recheck: HashSet<(usize, usize)> = HashSet::new();
        for &w in &affected_verts {
            for &ti in &vert_tris[w] {
                let t = tris[ti];
                for &(a, b) in &[(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                    recheck.insert((a, b));
                    recheck.insert((b, a));
                }
            }
        }
        for (a, b) in recheck {
            if let Some(cost) = evaluate_half_edge(
                a,
                b,
                &mesh.verts,
                &tris,
                &alive,
                &vert_tris,
                &orig_n,
                &orig_d,
            ) {
                heap.push(PlanarCand {
                    cost,
                    u: a,
                    v: b,
                    gen_u: vert_gen[a],
                    gen_v: vert_gen[b],
                });
            }
        }
    }

    if removed_tris == 0 {
        return 0;
    }

    // Compact surviving triangles and vertices cleanly
    let mut new_tris = Vec::with_capacity(live_tris);
    let mut new_uvs = if keep_uvs {
        Vec::with_capacity(live_tris)
    } else {
        Vec::new()
    };
    let mut new_mats = if keep_mats {
        Vec::with_capacity(live_tris)
    } else {
        Vec::new()
    };
    let mut new_parts = if keep_parts {
        Vec::with_capacity(live_tris)
    } else {
        Vec::new()
    };
    let mut vmap = vec![usize::MAX; nv];
    let mut new_verts = Vec::with_capacity(nv);
    let mut new_colors = if keep_colors {
        Vec::with_capacity(nv)
    } else {
        Vec::new()
    };

    for ti in 0..nt {
        if !alive[ti] {
            continue;
        }
        let mut t = tris[ti];
        for slot in &mut t {
            let old_v = *slot;
            if vmap[old_v] == usize::MAX {
                vmap[old_v] = new_verts.len();
                new_verts.push(mesh.verts[old_v]);
                if keep_colors {
                    new_colors.push(mesh.colors[old_v]);
                }
            }
            *slot = vmap[old_v];
        }
        new_tris.push(t);
        if keep_uvs {
            new_uvs.push(mesh.uvs[ti]);
        }
        if keep_mats {
            new_mats.push(mesh.tri_mat[ti]);
        }
        if keep_parts {
            new_parts.push(mesh.tri_part[ti]);
        }
    }

    mesh.verts = new_verts;
    mesh.colors = new_colors;
    mesh.tris = new_tris;
    mesh.uvs = new_uvs;
    mesh.tri_mat = new_mats;
    mesh.tri_part = new_parts;
    removed_tris
}
