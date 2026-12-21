use crate::form::{AuditReport, FairReport, StabilizeReport};
use crate::local::LocalRemeshReport;
use crate::math::{Aabb, Vec2, Vec3};
use crate::physics::PhysicsReport;
use crate::quad::QuadReport;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct Texture2D {
    pub width: u32,
    pub height: u32,
    /// Tightly packed row-major RGBA8 pixels (`width * height * 4`).
    pub rgba: Vec<u8>,
}

impl Texture2D {
    /// Bilinearly sample texture at glTF UV `(u, v)` (`u` left->right, `v` top->bottom in `[0,1]`).
    pub fn sample_bilinear(&self, u: f64, v: f64) -> [f64; 4] {
        if self.width == 0
            || self.height == 0
            || self.rgba.len() < (self.width * self.height * 4) as usize
        {
            return [0.74, 0.78, 0.84, 1.0];
        }
        let u = u.rem_euclid(1.0);
        let v = v.rem_euclid(1.0);
        let fx = u * (self.width as f64 - 1.0).max(0.0);
        let fy = v * (self.height as f64 - 1.0).max(0.0);
        let x0 = (fx.floor() as u32).min(self.width - 1);
        let y0 = (fy.floor() as u32).min(self.height - 1);
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f64;
        let ty = fy - y0 as f64;

        let px = |x: u32, y: u32| -> [f64; 4] {
            let o = ((y * self.width + x) * 4) as usize;
            [
                self.rgba[o] as f64 / 255.0,
                self.rgba[o + 1] as f64 / 255.0,
                self.rgba[o + 2] as f64 / 255.0,
                self.rgba[o + 3] as f64 / 255.0,
            ]
        };
        let c00 = px(x0, y0);
        let c10 = px(x1, y0);
        let c01 = px(x0, y1);
        let c11 = px(x1, y1);
        let mut out = [0.0; 4];
        for k in 0..4 {
            let top = c00[k] + (c10[k] - c00[k]) * tx;
            let bot = c01[k] + (c11[k] - c01[k]) * tx;
            out[k] = top + (bot - top) * ty;
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct PbrMaterial {
    pub name: String,
    /// Linear RGBA baseColorFactor in `[0, 1]` (glTF 2.0 metallic-roughness standard).
    pub base_color: [f32; 4],
    /// Scalar metallicFactor in `[0, 1]`.
    pub metallic: f32,
    /// Scalar roughnessFactor in `[0, 1]`.
    pub roughness: f32,
    /// Linear emissiveFactor `[r, g, b]`.
    pub emissive: [f32; 3],
    /// Optional embedded baseColor/albedo texture belonging to this material.
    pub albedo_tex: Option<Arc<Texture2D>>,
}

impl Default for PbrMaterial {
    fn default() -> Self {
        Self {
            name: "asset_pbr".to_string(),
            base_color: [0.74, 0.78, 0.84, 1.0],
            metallic: 0.1,
            roughness: 0.6,
            emissive: [0.0, 0.0, 0.0],
            albedo_tex: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SurfaceRef {
    pub id: u16,
    pub same_sense: bool,
}

impl SurfaceRef {
    #[inline]
    pub const fn new(id: u16, same_sense: bool) -> Self {
        Self { id, same_sense }
    }

    #[inline]
    pub const fn flipped(self) -> Self {
        Self {
            id: self.id,
            same_sense: !self.same_sense,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AnalyticSurface {
    Plane {
        origin: Vec3,
        normal: Vec3,
        ref_dir: Vec3,
    },
    Cylinder {
        origin: Vec3,
        axis: Vec3,
        ref_dir: Vec3,
        radius: f64,
    },
    Cone {
        origin: Vec3,
        axis: Vec3,
        ref_dir: Vec3,
        base_radius: f64,
        semi_angle: f64,
    },
    Sphere {
        center: Vec3,
        axis: Vec3,
        ref_dir: Vec3,
        radius: f64,
    },
    Torus {
        center: Vec3,
        axis: Vec3,
        ref_dir: Vec3,
        major_radius: f64,
        minor_radius: f64,
    },
}

#[inline]
pub fn ortho_ref_dir(axis: Vec3, preferred: Option<Vec3>) -> Vec3 {
    if let Some(p) = preferred {
        let proj = p - axis * p.dot(axis);
        if proj.len_sq() > 1e-18 {
            return proj.norm();
        }
    }
    let fallback = if axis.x.abs() < 0.9 {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    fallback.cross(axis).norm()
}

impl AnalyticSurface {
    pub fn is_valid(&self) -> bool {
        let finite3 = |v: Vec3| v.x.is_finite() && v.y.is_finite() && v.z.is_finite();
        match *self {
            Self::Plane {
                origin,
                normal,
                ref_dir,
            } => finite3(origin) && finite3(normal) && finite3(ref_dir) && normal.len_sq() > 0.5,
            Self::Cylinder {
                origin,
                axis,
                ref_dir,
                radius,
            } => {
                finite3(origin)
                    && finite3(axis)
                    && finite3(ref_dir)
                    && axis.len_sq() > 0.5
                    && radius.is_finite()
                    && radius > 1e-9
            }
            Self::Cone {
                origin,
                axis,
                ref_dir,
                base_radius,
                semi_angle,
            } => {
                finite3(origin)
                    && finite3(axis)
                    && finite3(ref_dir)
                    && axis.len_sq() > 0.5
                    && base_radius.is_finite()
                    && base_radius >= 0.0
                    && semi_angle.is_finite()
                    && semi_angle > 1e-7
                    && semi_angle < std::f64::consts::FRAC_PI_2 - 1e-7
            }
            Self::Sphere {
                center,
                axis,
                ref_dir,
                radius,
            } => {
                finite3(center)
                    && finite3(axis)
                    && finite3(ref_dir)
                    && radius.is_finite()
                    && radius > 1e-9
            }
            Self::Torus {
                center,
                axis,
                ref_dir,
                major_radius,
                minor_radius,
            } => {
                finite3(center)
                    && finite3(axis)
                    && finite3(ref_dir)
                    && major_radius.is_finite()
                    && minor_radius.is_finite()
                    && minor_radius > 1e-9
                    && major_radius > minor_radius + 1e-9
            }
        }
    }

    pub fn signed_distance(&self, p: Vec3) -> f64 {
        match *self {
            Self::Plane { origin, normal, .. } => (p - origin).dot(normal),
            Self::Cylinder {
                origin,
                axis,
                radius,
                ..
            } => {
                let d = p - origin;
                let radial = d - axis * d.dot(axis);
                radial.len() - radius
            }
            Self::Cone {
                origin,
                axis,
                base_radius,
                semi_angle,
                ..
            } => {
                let d = p - origin;
                let z = d.dot(axis);
                let radial = (d - axis * z).len();
                let (sa, ca) = semi_angle.sin_cos();
                (radial - base_radius) * ca - z * sa
            }
            Self::Sphere { center, radius, .. } => (p - center).len() - radius,
            Self::Torus {
                center,
                axis,
                major_radius,
                minor_radius,
                ..
            } => {
                let d = p - center;
                let z = d.dot(axis);
                let r_xy = (d - axis * z).len();
                (r_xy - major_radius).hypot(z) - minor_radius
            }
        }
    }

    pub fn unit_normal(&self, p: Vec3) -> Vec3 {
        match *self {
            Self::Plane { normal, .. } => normal,
            Self::Cylinder {
                origin,
                axis,
                ref_dir,
                ..
            } => {
                let d = p - origin;
                let radial = d - axis * d.dot(axis);
                if radial.len_sq() > 1e-24 {
                    radial.norm()
                } else {
                    ref_dir
                }
            }
            Self::Cone {
                origin,
                axis,
                ref_dir,
                semi_angle,
                ..
            } => {
                let d = p - origin;
                let radial = d - axis * d.dot(axis);
                let er = if radial.len_sq() > 1e-24 {
                    radial.norm()
                } else {
                    ref_dir
                };
                let (sa, ca) = semi_angle.sin_cos();
                (er * ca - axis * sa).norm()
            }
            Self::Sphere { center, axis, .. } => {
                let d = p - center;
                if d.len_sq() > 1e-24 {
                    d.norm()
                } else {
                    axis
                }
            }
            Self::Torus {
                center,
                axis,
                ref_dir,
                major_radius,
                ..
            } => {
                let d = p - center;
                let z = d.dot(axis);
                let radial = d - axis * z;
                let er = if radial.len_sq() > 1e-24 {
                    radial.norm()
                } else {
                    ref_dir
                };
                let tube_center = center + er * major_radius;
                let to_p = p - tube_center;
                if to_p.len_sq() > 1e-24 {
                    to_p.norm()
                } else {
                    er
                }
            }
        }
    }

    #[inline]
    pub fn oriented_normal(&self, p: Vec3, same_sense: bool) -> Vec3 {
        let n = self.unit_normal(p);
        if same_sense {
            n
        } else {
            -n
        }
    }

    #[inline]
    pub fn project_point(&self, p: Vec3) -> Vec3 {
        let f = self.signed_distance(p);
        let n = self.unit_normal(p);
        p - n * f
    }

    /// Exact orthonormal principal-curvature tangent directions `(u, v)` at `p` for curved quadrics.
    pub fn principal_directions(&self, p: Vec3) -> Option<(Vec3, Vec3)> {
        match *self {
            Self::Plane { .. } => None,
            Self::Cylinder { origin, axis, .. } => {
                let d = p - origin;
                let radial = d - axis * d.dot(axis);
                if radial.len_sq() <= 1e-18 {
                    return None;
                }
                let er = radial.norm();
                let u = axis.norm();
                let v = er.cross(u).norm();
                Some((u, v))
            }
            Self::Cone { origin, axis, .. } => {
                let n = self.unit_normal(p);
                let d = p - origin;
                let radial = d - axis * d.dot(axis);
                if radial.len_sq() <= 1e-18 {
                    return None;
                }
                let v = axis.cross(radial).norm();
                let u = v.cross(n).norm();
                Some((u, v))
            }
            Self::Torus { center, axis, .. } => {
                let n = self.unit_normal(p);
                let d = p - center;
                let radial = d - axis * d.dot(axis);
                if radial.len_sq() <= 1e-18 {
                    return None;
                }
                let v = axis.cross(radial).norm();
                let u = v.cross(n).norm();
                Some((u, v))
            }
            Self::Sphere { center, axis, .. } => {
                let d = p - center;
                if d.len_sq() <= 1e-18 {
                    return None;
                }
                let n = d.norm();
                let lat = axis.cross(n);
                // Near spherical poles, let 4-RoSy smooth across the umbilical cap naturally
                if lat.len_sq() <= 0.04 {
                    return None;
                }
                let v = lat.norm();
                let u = v.cross(n).norm();
                Some((u, v))
            }
        }
    }

    pub fn translate(&mut self, delta: Vec3) {
        match self {
            Self::Plane { origin, .. }
            | Self::Cylinder { origin, .. }
            | Self::Cone { origin, .. } => *origin = *origin + delta,
            Self::Sphere { center, .. } | Self::Torus { center, .. } => {
                *center = *center + delta;
            }
        }
    }

    pub fn scale_uniform(&mut self, s: f64) {
        if !s.is_finite() || s <= 0.0 {
            return;
        }
        match self {
            Self::Plane { origin, .. } => *origin = *origin * s,
            Self::Cylinder { origin, radius, .. } => {
                *origin = *origin * s;
                *radius *= s;
            }
            Self::Cone {
                origin,
                base_radius,
                ..
            } => {
                *origin = *origin * s;
                *base_radius *= s;
            }
            Self::Sphere { center, radius, .. } => {
                *center = *center * s;
                *radius *= s;
            }
            Self::Torus {
                center,
                major_radius,
                minor_radius,
                ..
            } => {
                *center = *center * s;
                *major_radius *= s;
                *minor_radius *= s;
            }
        }
    }

    pub fn transform_ortho(&mut self, pivot: Vec3, rx: Vec3, ry: Vec3, rz: Vec3) {
        let map_pt = |p: Vec3| -> Vec3 {
            let d = p - pivot;
            pivot + Vec3::new(d.dot(rx), d.dot(ry), d.dot(rz))
        };
        let map_dir = |d: Vec3| -> Vec3 { Vec3::new(d.dot(rx), d.dot(ry), d.dot(rz)).norm() };
        match self {
            Self::Plane {
                origin,
                normal,
                ref_dir,
            } => {
                *origin = map_pt(*origin);
                *normal = map_dir(*normal);
                *ref_dir = ortho_ref_dir(*normal, Some(map_dir(*ref_dir)));
            }
            Self::Cylinder {
                origin,
                axis,
                ref_dir,
                ..
            }
            | Self::Cone {
                origin,
                axis,
                ref_dir,
                ..
            } => {
                *origin = map_pt(*origin);
                *axis = map_dir(*axis);
                *ref_dir = ortho_ref_dir(*axis, Some(map_dir(*ref_dir)));
            }
            Self::Sphere {
                center,
                axis,
                ref_dir,
                ..
            }
            | Self::Torus {
                center,
                axis,
                ref_dir,
                ..
            } => {
                *center = map_pt(*center);
                *axis = map_dir(*axis);
                *ref_dir = ortho_ref_dir(*axis, Some(map_dir(*ref_dir)));
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct Mesh {
    pub name: String,
    pub verts: Vec<Vec3>,
    pub tris: Vec<[usize; 3]>,
    /// Optional per-triangle corner UVs `[u0, u1, u2]` in `[0, 1]^2` (OBJ bottom-up V).
    pub uvs: Vec<[Vec2; 3]>,
    /// Optional per-vertex linear/sRGB RGBA colors (from glTF `COLOR_0`).
    pub colors: Vec<[f32; 4]>,
    /// Optional embedded baseColor/albedo texture loaded from `.glb` (legacy single-material slot).
    pub albedo_tex: Option<Arc<Texture2D>>,
    /// Preserved PBR material slots (from multi-material `.glb` / Forma assemblies).
    pub materials: Vec<PbrMaterial>,
    /// Optional per-triangle index into `materials` (`len == tris.len()` when present).
    pub tri_mat: Vec<u16>,
    /// Preserved named sub-parts (from multi-part `.glb` assemblies or multi-object `.obj`).
    pub part_names: Vec<String>,
    /// Optional per-triangle index into `part_names` (`len == tris.len()` when present).
    pub tri_part: Vec<u16>,
    /// Optional analytic B-Rep surfaces preserved from Sculta `.glb` (`extras.sculta_surfaces`).
    pub surfaces: Vec<AnalyticSurface>,
    /// Optional per-triangle analytic surface tag (`len == tris.len()` when present).
    pub tri_surface: Vec<Option<SurfaceRef>>,
    /// Optional authored quad triangle-index pairs `[t0, t1]` from `.glb`, `.obj`, or `.ply`.
    pub source_quads: Vec<[usize; 2]>,
}

impl Default for Mesh {
    fn default() -> Self {
        Self::new("mesh")
    }
}

impl Mesh {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            verts: Vec::new(),
            tris: Vec::new(),
            uvs: Vec::new(),
            colors: Vec::new(),
            albedo_tex: None,
            materials: Vec::new(),
            tri_mat: Vec::new(),
            part_names: Vec::new(),
            tri_part: Vec::new(),
            surfaces: Vec::new(),
            tri_surface: Vec::new(),
            source_quads: Vec::new(),
        }
    }

    pub fn has_surfaces(&self) -> bool {
        !self.surfaces.is_empty() && self.tri_surface.len() == self.tris.len()
    }

    pub fn clear_topology_hints(&mut self) {
        self.surfaces.clear();
        self.tri_surface.clear();
        self.source_quads.clear();
    }

    pub fn translate_surfaces(&mut self, delta: Vec3) {
        for s in &mut self.surfaces {
            s.translate(delta);
        }
    }

    pub fn scale_surfaces_uniform(&mut self, s: f64) {
        for surf in &mut self.surfaces {
            surf.scale_uniform(s);
        }
    }

    pub fn transform_surfaces_ortho(&mut self, pivot: Vec3, rx: Vec3, ry: Vec3, rz: Vec3) {
        for surf in &mut self.surfaces {
            surf.transform_ortho(pivot, rx, ry, rz);
        }
    }

    pub fn remap_tri_topology_hints(&mut self, old_to_new: &[usize]) {
        if self.tri_surface.len() == old_to_new.len() {
            let mut new_ts = vec![None; self.tris.len()];
            for (old_ti, &new_ti) in old_to_new.iter().enumerate() {
                if new_ti < new_ts.len() {
                    new_ts[new_ti] = self.tri_surface[old_ti];
                }
            }
            self.tri_surface = new_ts;
        } else {
            self.tri_surface.clear();
        }
        if !self.source_quads.is_empty() {
            let mut nq = Vec::with_capacity(self.source_quads.len());
            for &[t0, t1] in &self.source_quads {
                if let (Some(&n0), Some(&n1)) = (old_to_new.get(t0), old_to_new.get(t1)) {
                    if n0 < self.tris.len() && n1 < self.tris.len() && n0 != n1 {
                        nq.push([n0, n1]);
                    }
                }
            }
            self.source_quads = nq;
        }
    }

    pub fn has_colors(&self) -> bool {
        !self.verts.is_empty() && self.colors.len() == self.verts.len()
    }

    pub fn has_materials(&self) -> bool {
        !self.materials.is_empty() && self.tri_mat.len() == self.tris.len()
    }

    pub fn has_parts(&self) -> bool {
        !self.part_names.is_empty() && self.tri_part.len() == self.tris.len()
    }

    pub fn used_part_ids(&self) -> Vec<u16> {
        if !self.has_parts() {
            return Vec::new();
        }
        let mut seen = vec![false; self.part_names.len()];
        let mut out = Vec::new();
        for &pi in &self.tri_part {
            let idx = pi as usize;
            if idx < seen.len() && !seen[idx] {
                seen[idx] = true;
                out.push(pi);
            }
        }
        out
    }

    pub fn used_part_count(&self) -> usize {
        self.used_part_ids().len()
    }

    /// Extract a self-contained, vertex-compacted sub-`Mesh` containing only triangles of `part_id`.
    pub fn extract_part_mesh(&self, part_id: u16) -> Mesh {
        let pname = self
            .part_names
            .get(part_id as usize)
            .cloned()
            .unwrap_or_else(|| format!("{}_p{}", self.name, part_id));
        let mut sub = Mesh::new(pname);
        sub.albedo_tex = self.albedo_tex.clone();
        sub.materials = self.materials.clone();
        sub.surfaces = self.surfaces.clone();
        let keep_uvs = self.has_uvs();
        let keep_colors = self.has_colors();
        let keep_mats = self.has_materials();
        let keep_surfs = self.has_surfaces();
        let mut remap = vec![usize::MAX; self.verts.len()];
        let mut t_remap = if !self.source_quads.is_empty() {
            vec![usize::MAX; self.tris.len()]
        } else {
            Vec::new()
        };

        for (ti, &t) in self.tris.iter().enumerate() {
            if self.has_parts() && self.tri_part[ti] != part_id {
                continue;
            }
            let mut nt = [0usize; 3];
            for k in 0..3 {
                let vi = t[k];
                if remap[vi] == usize::MAX {
                    remap[vi] = sub.verts.len();
                    sub.verts.push(self.verts[vi]);
                    if keep_colors {
                        sub.colors.push(self.colors[vi]);
                    }
                }
                nt[k] = remap[vi];
            }
            if !t_remap.is_empty() {
                t_remap[ti] = sub.tris.len();
            }
            sub.tris.push(nt);
            if keep_uvs {
                sub.uvs.push(self.uvs[ti]);
            }
            if keep_mats {
                sub.tri_mat.push(self.tri_mat[ti]);
            }
            if keep_surfs {
                sub.tri_surface.push(self.tri_surface[ti]);
            }
        }
        if !t_remap.is_empty() {
            for &[t0, t1] in &self.source_quads {
                if let (Some(&n0), Some(&n1)) = (t_remap.get(t0), t_remap.get(t1)) {
                    if n0 != usize::MAX && n1 != usize::MAX && n0 != n1 {
                        sub.source_quads.push([n0, n1]);
                    }
                }
            }
        }
        sub
    }

    #[inline]
    pub fn tri_material(&self, ti: usize) -> Option<&PbrMaterial> {
        if self.has_materials() {
            let mi = *self.tri_mat.get(ti)? as usize;
            self.materials.get(mi)
        } else {
            self.materials.first()
        }
    }

    pub fn used_material_count(&self) -> usize {
        if !self.has_materials() {
            return self.materials.len();
        }
        let mut used = vec![false; self.materials.len()];
        for &mi in &self.tri_mat {
            if (mi as usize) < used.len() {
                used[mi as usize] = true;
            }
        }
        used.into_iter().filter(|&b| b).count()
    }

    pub fn aabb(&self) -> Aabb {
        let mut bb = Aabb::empty();
        for &v in &self.verts {
            bb.expand(v);
        }
        bb
    }

    pub fn has_uvs(&self) -> bool {
        !self.tris.is_empty() && self.uvs.len() == self.tris.len()
    }

    pub fn tri_normal(&self, t: [usize; 3]) -> Vec3 {
        let a = self.verts[t[0]];
        let b = self.verts[t[1]];
        let c = self.verts[t[2]];
        (b - a).cross(c - a).norm()
    }

    pub fn tri_area(&self, t: [usize; 3]) -> f64 {
        let a = self.verts[t[0]];
        let b = self.verts[t[1]];
        let c = self.verts[t[2]];
        0.5 * (b - a).cross(c - a).len()
    }

    pub fn signed_volume(&self) -> f64 {
        let mut v6 = 0.0;
        for &t in &self.tris {
            let a = self.verts[t[0]];
            let b = self.verts[t[1]];
            let c = self.verts[t[2]];
            v6 += a.dot(b.cross(c));
        }
        v6 / 6.0
    }

    pub fn surface_area(&self) -> f64 {
        self.tris.iter().map(|&t| self.tri_area(t)).sum()
    }

    pub fn stats(&self) -> MeshStats {
        let bb = self.aabb();
        let f_cnt = self.tris.len();
        let mut degenerate_tris = 0usize;
        let mut zero_area_tris = 0usize;
        let mut surface_area = 0.0_f64;
        let mut v6 = 0.0_f64;
        let mut used = vec![false; self.verts.len()];
        let mut vert_deg = vec![0u32; self.verts.len()];

        // Flat packed half-edge array: (undirected_key, tri_idx | (fwd_bit << 31))
        // Zero HashMaps, zero per-edge Vecs -> ~10x faster on 100k-300k tri high-poly scans!
        let mut half_edges: Vec<(u64, u32)> = Vec::with_capacity(f_cnt * 3);
        for (ti, &t) in self.tris.iter().enumerate() {
            let a = self.verts[t[0]];
            let b = self.verts[t[1]];
            let c = self.verts[t[2]];
            used[t[0]] = true;
            used[t[1]] = true;
            used[t[2]] = true;

            let area = 0.5 * (b - a).cross(c - a).len();
            surface_area += area;
            v6 += a.dot(b.cross(c));
            let dup_vert = t[0] == t[1] || t[1] == t[2] || t[2] == t[0];
            if dup_vert || area < 1e-14 {
                degenerate_tris += 1;
            }
            if dup_vert || area < 1e-12 {
                zero_area_tris += 1;
            }
            let ti32 = ti as u32;
            for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let (lo, hi, fwd) = if u < v {
                    (u as u64, v as u64, 0u32)
                } else {
                    (v as u64, u as u64, 1u32 << 31)
                };
                half_edges.push(((lo << 32) | hi, ti32 | fwd));
            }
        }
        half_edges.sort_unstable_by_key(|&(k, _)| k);

        // Disjoint-set union (Union-Find) for O(N alpha(N)) connected components with zero adjacency Vecs
        let mut parent: Vec<u32> = (0..f_cnt as u32).collect();
        let find_root = |mut x: u32, p: &mut [u32]| -> u32 {
            while p[x as usize] != x {
                p[x as usize] = p[p[x as usize] as usize];
                x = p[x as usize];
            }
            x
        };

        let mut e_cnt = 0usize;
        let mut boundary_edges = 0usize;
        let mut non_manifold_edges = 0usize;
        let mut winding_conflicts = 0usize;
        let mut boundary_pairs: Vec<(usize, usize)> = Vec::new();

        let mut i = 0usize;
        while i < half_edges.len() {
            let key = half_edges[i].0;
            let mut j = i + 1;
            while j < half_edges.len() && half_edges[j].0 == key {
                j += 1;
            }
            e_cnt += 1;
            let lo = (key >> 32) as usize;
            let hi = (key & 0xFFFF_FFFF) as usize;
            if lo != hi {
                vert_deg[lo] = vert_deg[lo].saturating_add(1);
                vert_deg[hi] = vert_deg[hi].saturating_add(1);
            }
            let cnt = j - i;
            if cnt == 1 {
                boundary_edges += 1;
                if lo != hi {
                    boundary_pairs.push((lo, hi));
                }
            } else if cnt > 2 {
                non_manifold_edges += 1;
            } else {
                let d0 = half_edges[i].1;
                let d1 = half_edges[i + 1].1;
                let fwd0 = d0 >> 31;
                let fwd1 = d1 >> 31;
                if fwd0 == fwd1 {
                    winding_conflicts += 1;
                }
                let t0 = d0 & 0x7FFF_FFFF;
                let t1 = d1 & 0x7FFF_FFFF;
                let r0 = find_root(t0, &mut parent);
                let r1 = find_root(t1, &mut parent);
                if r0 != r1 {
                    parent[r1 as usize] = r0;
                }
            }
            i = j;
        }

        let mut components = 0usize;
        for ti in 0..f_cnt {
            if parent[ti] as usize == ti {
                components += 1;
            }
        }

        let mut v_used = 0usize;
        let mut v_irreg = 0usize;
        for vi in 0..self.verts.len() {
            if used[vi] {
                v_used += 1;
                if (vert_deg[vi] as isize - 6).abs() >= 2 {
                    v_irreg += 1;
                }
            }
        }
        let valence_irregularity = if v_used > 0 {
            v_irreg as f64 / v_used as f64
        } else {
            0.0
        };

        // Kiln Appendix A.3 SL/1k: isolated boundary-graph components of 3..=8 verts where every vert has boundary degree 2.
        let small_loops = if boundary_pairs.is_empty() {
            0usize
        } else {
            count_small_boundary_loops(&boundary_pairs)
        };
        let small_loops_per_1k = if f_cnt > 0 {
            1000.0 * small_loops as f64 / f_cnt as f64
        } else {
            0.0
        };
        let zero_face_pct = if f_cnt > 0 {
            100.0 * zero_area_tris as f64 / f_cnt as f64
        } else {
            0.0
        };

        let euler = v_used as isize - e_cnt as isize + f_cnt as isize;
        let watertight = f_cnt >= 4
            && boundary_edges == 0
            && non_manifold_edges == 0
            && winding_conflicts == 0
            && degenerate_tris == 0;
        let genus = if watertight && components == 1 {
            Some(((2 - euler) / 2).max(0))
        } else {
            None
        };
        let signed_vol = v6 / 6.0;
        let grounded = bb.is_valid() && bb.min.z.abs() <= 0.02;

        MeshStats {
            verts: v_used,
            tris: f_cnt,
            edges: e_cnt,
            boundary_edges,
            non_manifold_edges,
            winding_conflicts,
            degenerate_tris,
            zero_area_tris,
            zero_face_pct,
            valence_irregularity,
            small_loops,
            small_loops_per_1k,
            components,
            watertight,
            euler,
            genus,
            signed_volume: signed_vol,
            surface_area,
            bbox: bb,
            grounded,
            has_uvs: self.has_uvs(),
        }
    }
}

/// Count isolated connected components in the boundary-edge graph with 3..=8 vertices
/// where every vertex has boundary degree 2 (Kiln Appendix A.3 `SL/1k`).
fn count_small_boundary_loops(edges: &[(usize, usize)]) -> usize {
    let mut adj: std::collections::HashMap<usize, Vec<usize>> =
        std::collections::HashMap::with_capacity(edges.len());
    for &(u, v) in edges {
        adj.entry(u).or_default().push(v);
        adj.entry(v).or_default().push(u);
    }
    let mut visited: std::collections::HashSet<usize> =
        std::collections::HashSet::with_capacity(adj.len());
    let mut small_loops = 0usize;
    let mut stack: Vec<usize> = Vec::new();
    for &start in adj.keys() {
        if !visited.insert(start) {
            continue;
        }
        stack.clear();
        stack.push(start);
        let mut comp_verts = 0usize;
        let mut all_deg2 = true;
        while let Some(u) = stack.pop() {
            comp_verts += 1;
            if let Some(nbs) = adj.get(&u) {
                if nbs.len() != 2 {
                    all_deg2 = false;
                }
                for &nb in nbs {
                    if visited.insert(nb) {
                        stack.push(nb);
                    }
                }
            }
        }
        if all_deg2 && (3..=8).contains(&comp_verts) {
            small_loops += 1;
        }
    }
    small_loops
}

#[derive(Debug, Clone)]
pub struct MeshStats {
    pub verts: usize,
    pub tris: usize,
    pub edges: usize,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub winding_conflicts: usize,
    pub degenerate_tris: usize,
    /// Triangles with area < 1e-12 or duplicate vertex indices (Kiln Appendix A.3 `ZF`).
    pub zero_area_tris: usize,
    /// Percentage (`0..100`) of zero-area faces (`ZF%`).
    pub zero_face_pct: f64,
    /// Fraction (`0..1`) of non-isolated vertices with `|valence - 6| >= 2` (Kiln `Val. irr.`).
    pub valence_irregularity: f64,
    /// Isolated open boundary loops of 3..=8 degree-2 vertices.
    pub small_loops: usize,
    /// Small open boundary loops per 1,000 faces (Kiln `SL/1k`).
    pub small_loops_per_1k: f64,
    pub components: usize,
    pub watertight: bool,
    pub euler: isize,
    pub genus: Option<isize>,
    pub signed_volume: f64,
    pub surface_area: f64,
    pub bbox: Aabb,
    pub grounded: bool,
    pub has_uvs: bool,
}

#[derive(Debug, Clone)]
pub struct ConvexHull {
    pub name: String,
    /// Optional owning sub-part name when generated with `decompose(per_part=true)`.
    pub part_name: Option<String>,
    pub verts: Vec<Vec3>,
    pub tris: Vec<[usize; 3]>,
    pub volume: f64,
    pub aabb: Aabb,
}

#[derive(Debug, Clone)]
pub struct HullReport {
    pub hulls: Vec<ConvexHull>,
    pub total_hull_volume: f64,
    pub mesh_volume: f64,
    pub concavity_ratio: f64,
    pub max_verts_per_hull: usize,
}

#[derive(Debug, Clone)]
pub struct UvReport {
    pub charts: usize,
    pub coverage: f64,
    pub overlapping_charts: usize,
    pub texel_cv: f64,
    /// Area-weighted 95th percentile of Tissot's maximum angular deformation, in degrees
    /// (see [`crate::tissot`]); folded or collapsed faces count as 180.
    pub omega_p95_deg: f64,
}

impl UvReport {
    pub fn empty() -> Self {
        UvReport {
            charts: 0,
            coverage: 0.0,
            overlapping_charts: 0,
            texel_cv: 0.0,
            omega_p95_deg: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct BakeReport {
    pub resolution: u32,
    pub samples: usize,
    pub baked_texels: usize,
    pub mean_ao: f64,
    pub mean_normal_delta_deg: f64,
    pub normal_png: Vec<u8>,
    pub ao_png: Vec<u8>,
    pub albedo_png: Option<Vec<u8>>,
    /// Packed glTF 2.0 ORM PNG (`R = AO`, `G = Roughness`, `B = Metallic`).
    pub orm_png: Option<Vec<u8>>,
}

#[derive(Debug, Clone)]
pub struct AssetState {
    pub mesh: Mesh,
    pub high_mesh: Option<Arc<Mesh>>,
    pub lods: Arc<Vec<(String, Mesh)>>,
    pub hull_report: Option<Arc<HullReport>>,
    pub uv_report: Option<UvReport>,
    pub bake_report: Option<Arc<BakeReport>>,
    pub physics_report: Option<Arc<PhysicsReport>>,
    pub quad_report: Option<Arc<QuadReport>>,
    pub local_report: Option<Arc<LocalRemeshReport>>,
    pub audit_report: Option<Arc<AuditReport>>,
    pub fair_report: Option<Arc<FairReport>>,
    pub stabilize_report: Option<Arc<StabilizeReport>>,
}

impl Default for AssetState {
    fn default() -> Self {
        Self::new()
    }
}

impl AssetState {
    pub fn new() -> Self {
        Self {
            mesh: Mesh::new("asset"),
            high_mesh: None,
            lods: Arc::new(Vec::new()),
            hull_report: None,
            uv_report: None,
            bake_report: None,
            physics_report: None,
            quad_report: None,
            local_report: None,
            audit_report: None,
            fair_report: None,
            stabilize_report: None,
        }
    }
}

/// Deterministic PRNG (xorshift64) for reproducible GenAI/scan stress fixtures (zero external crates).
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }
}

/// Append a subdivided axis-aligned closed box (`nx x ny x nz` grid per face) into `mesh`.
/// Using subdivided grids produces realistic multi-thousand-triangle concave meshes for testing
/// QEM decimation, UV packing, hole filling, and convex hull decomposition.
fn append_subdiv_box(
    mesh: &mut Mesh,
    min: Vec3,
    max: Vec3,
    sub_x: usize,
    sub_y: usize,
    sub_z: usize,
) {
    let mut add_grid = |o: Vec3, u_dir: Vec3, v_dir: Vec3, nu: usize, nv: usize| {
        let base = mesh.verts.len();
        for iv in 0..=nv {
            let fv = iv as f64 / nv as f64;
            for iu in 0..=nu {
                let fu = iu as f64 / nu as f64;
                mesh.verts.push(o + u_dir * fu + v_dir * fv);
            }
        }
        let stride = nu + 1;
        for iv in 0..nv {
            for iu in 0..nu {
                let i00 = base + iv * stride + iu;
                let i10 = i00 + 1;
                let i01 = i00 + stride;
                let i11 = i01 + 1;
                mesh.tris.push([i00, i10, i11]);
                mesh.tris.push([i00, i11, i01]);
            }
        }
    };

    let dx = Vec3::new(max.x - min.x, 0.0, 0.0);
    let dy = Vec3::new(0.0, max.y - min.y, 0.0);
    let dz = Vec3::new(0.0, 0.0, max.z - min.z);

    // +Z top (normal +Z: dx x dy)
    add_grid(Vec3::new(min.x, min.y, max.z), dx, dy, sub_x, sub_y);
    // -Z bottom (normal -Z: dy x dx)
    add_grid(Vec3::new(min.x, min.y, min.z), dy, dx, sub_y, sub_x);
    // +X east (normal +X: dy x dz)
    add_grid(Vec3::new(max.x, min.y, min.z), dy, dz, sub_y, sub_z);
    // -X west (normal -X: dz x dy)
    add_grid(Vec3::new(min.x, min.y, min.z), dz, dy, sub_z, sub_y);
    // +Y north (normal +Y: dz x dx)
    add_grid(Vec3::new(min.x, max.y, min.z), dz, dx, sub_z, sub_x);
    // -Y south (normal -Y: dx x dz)
    add_grid(Vec3::new(min.x, min.y, min.z), dx, dz, sub_x, sub_z);
}

/// Generate a realistic messy GenAI / photogrammetry stress-test fixture (`chair`, `arch`,
/// `statue`, `crate`, `rock`) with optional vertex noise, un-welded seams, open holes,
/// stray floating debris shards, flipped triangles, and off-scale raw coordinates!
pub fn generate_scan_fixture(
    kind: &str,
    subdiv: usize,
    noise: f64,
    holes: usize,
    floaters: usize,
    flip_pct: f64,
    scale_raw: f64,
) -> Result<Mesh, String> {
    let s = subdiv.clamp(2, 24);
    let mut mesh = Mesh::new(kind);
    let mut rng = Rng::new(0xC0FFEE_5EED ^ (s as u64));

    match kind.to_ascii_lowercase().as_str() {
        "chair" => {
            // Concave L-shaped throne/chair: seat + tall backrest + 4 legs (merged via weld)
            // Build as a single connected grid-compatible concave solid or multi-part shell
            // Seat (z: 0.45..0.55)
            append_subdiv_box(
                &mut mesh,
                Vec3::new(-0.35, -0.35, 0.45),
                Vec3::new(0.35, 0.35, 0.55),
                s,
                s,
                2,
            );
            // Backrest (y: 0.25..0.35, z: 0.55..1.15)
            append_subdiv_box(
                &mut mesh,
                Vec3::new(-0.35, 0.25, 0.55),
                Vec3::new(0.35, 0.35, 1.15),
                s,
                2,
                s,
            );
            // 4 legs
            for &(lx, ly) in &[(-0.32, -0.32), (0.24, -0.32), (-0.32, 0.24), (0.24, 0.24)] {
                append_subdiv_box(
                    &mut mesh,
                    Vec3::new(lx, ly, 0.0),
                    Vec3::new(lx + 0.08, ly + 0.08, 0.45),
                    2,
                    2,
                    s,
                );
            }
        }
        "arch" | "bridge" => {
            // Single connected watertight concave U-arch built on a clean 3D block grid
            // (left pillar + right pillar + top lintel with zero internal shared faces!)
            // Grid cells: X in 0..4 (0=left pillar, 1..3=doorway gap, 3=right pillar), Z in 0..4 (0..3=pillars, 3=lintel)
            let xs = [-1.2, -0.6, 0.0, 0.6, 1.2];
            let ys = [-0.4, 0.0, 0.4];
            let zs = [0.0, 0.6, 1.2, 1.8, 2.3];
            let filled = |ix: usize, iz: usize| -> bool { iz == 3 || ix == 0 || ix == 3 };
            let add_quad = |m: &mut Mesh, a: Vec3, b: Vec3, c: Vec3, d: Vec3| {
                // Subdivide quad into 2x2 for rich decimation testing
                let sub = 2usize;
                let base = m.verts.len();
                for iv in 0..=sub {
                    let fv = iv as f64 / sub as f64;
                    let p0 = a + (d - a) * fv;
                    let p1 = b + (c - b) * fv;
                    for iu in 0..=sub {
                        let fu = iu as f64 / sub as f64;
                        m.verts.push(p0 + (p1 - p0) * fu);
                    }
                }
                let st = sub + 1;
                for iv in 0..sub {
                    for iu in 0..sub {
                        let i00 = base + iv * st + iu;
                        m.tris.push([i00, i00 + 1, i00 + st + 1]);
                        m.tris.push([i00, i00 + st + 1, i00 + st]);
                    }
                }
            };
            for ix in 0..4 {
                for iy in 0..2 {
                    for iz in 0..4 {
                        if !filled(ix, iz) {
                            continue;
                        }
                        let (x0, x1) = (xs[ix], xs[ix + 1]);
                        let (y0, y1) = (ys[iy], ys[iy + 1]);
                        let (z0, z1) = (zs[iz], zs[iz + 1]);
                        // Emit only exterior faces where neighbor cell is empty
                        if ix == 0 || !filled(ix - 1, iz) {
                            add_quad(
                                &mut mesh,
                                Vec3::new(x0, y1, z0),
                                Vec3::new(x0, y0, z0),
                                Vec3::new(x0, y0, z1),
                                Vec3::new(x0, y1, z1),
                            );
                        }
                        if ix == 3 || !filled(ix + 1, iz) {
                            add_quad(
                                &mut mesh,
                                Vec3::new(x1, y0, z0),
                                Vec3::new(x1, y1, z0),
                                Vec3::new(x1, y1, z1),
                                Vec3::new(x1, y0, z1),
                            );
                        }
                        if iy == 0 {
                            add_quad(
                                &mut mesh,
                                Vec3::new(x0, y0, z0),
                                Vec3::new(x1, y0, z0),
                                Vec3::new(x1, y0, z1),
                                Vec3::new(x0, y0, z1),
                            );
                        }
                        if iy == 1 {
                            add_quad(
                                &mut mesh,
                                Vec3::new(x1, y1, z0),
                                Vec3::new(x0, y1, z0),
                                Vec3::new(x0, y1, z1),
                                Vec3::new(x1, y1, z1),
                            );
                        }
                        if iz == 0 || !filled(ix, iz - 1) {
                            add_quad(
                                &mut mesh,
                                Vec3::new(x0, y1, z0),
                                Vec3::new(x1, y1, z0),
                                Vec3::new(x1, y0, z0),
                                Vec3::new(x0, y0, z0),
                            );
                        }
                        if iz == 3 || !filled(ix, iz + 1) {
                            add_quad(
                                &mut mesh,
                                Vec3::new(x0, y0, z1),
                                Vec3::new(x1, y0, z1),
                                Vec3::new(x1, y1, z1),
                                Vec3::new(x0, y1, z1),
                            );
                        }
                    }
                }
            }
        }
        "rock" | "statue" => {
            // Subdivided icosahedron / displaced organic mesh (single closed watertight manifold before damage!)
            let rings = (s * 2).max(8);
            let segs = (s * 3).max(12);
            let mut pts: Vec<Vec3> = Vec::new();
            pts.push(Vec3::new(0.0, 0.0, 1.0)); // top pole (0)
            for r in 1..rings {
                let phi = std::f64::consts::PI * (r as f64) / (rings as f64);
                let sp = phi.sin();
                let cp = phi.cos();
                for k in 0..segs {
                    let th = 2.0 * std::f64::consts::PI * (k as f64) / (segs as f64);
                    // Organic displacement (statue waist/head silhouette or craggy rock)
                    let rad = if kind.eq_ignore_ascii_case("statue") {
                        0.45 + 0.22 * (3.0 * phi).sin() + 0.08 * (2.0 * th).cos() * sp
                    } else {
                        0.85 + 0.18 * (3.0 * th + 2.0 * phi).sin() * sp + 0.10 * (5.0 * phi).cos()
                    };
                    let z_scale = if kind.eq_ignore_ascii_case("statue") {
                        1.4
                    } else {
                        0.9
                    };
                    pts.push(Vec3::new(
                        rad * sp * th.cos(),
                        rad * sp * th.sin(),
                        rad * cp * z_scale,
                    ));
                }
            }
            let bot_idx = pts.len();
            pts.push(Vec3::new(0.0, 0.0, -1.0));
            mesh.verts = pts;

            // Top cap
            for k in 0..segs {
                let k1 = (k + 1) % segs;
                mesh.tris.push([0, 1 + k, 1 + k1]);
            }
            // Middle quads
            for r in 0..(rings - 2) {
                let row0 = 1 + r * segs;
                let row1 = 1 + (r + 1) * segs;
                for k in 0..segs {
                    let k1 = (k + 1) % segs;
                    mesh.tris.push([row0 + k, row1 + k, row1 + k1]);
                    mesh.tris.push([row0 + k, row1 + k1, row0 + k1]);
                }
            }
            // Bottom cap
            let last_row = 1 + (rings - 2) * segs;
            for k in 0..segs {
                let k1 = (k + 1) % segs;
                mesh.tris.push([last_row + k, bot_idx, last_row + k1]);
            }
        }
        "crate" | "box" => {
            append_subdiv_box(
                &mut mesh,
                Vec3::new(-0.5, -0.5, 0.0),
                Vec3::new(0.5, 0.5, 1.0),
                s,
                s,
                s,
            );
        }
        other => {
            return Err(format!(
                "unknown scan fixture '{other}' (use rock, statue, arch, chair, crate)"
            ))
        }
    }

    // Weld base procedural seam vertices before applying realistic scan noise/holes/debris
    crate::repair::weld(&mut mesh, 1e-6);

    // Apply scan vertex noise
    if noise > 0.0 {
        for v in &mut mesh.verts {
            v.x += (rng.next_f64() - 0.5) * 2.0 * noise;
            v.y += (rng.next_f64() - 0.5) * 2.0 * noise;
            v.z += (rng.next_f64() - 0.5) * 2.0 * noise;
        }
    }

    // Punch deliberate scan holes by dropping well-spaced triangles
    if holes > 0 && mesh.tris.len() > holes * 4 {
        let step = (mesh.tris.len() / holes.max(1)).max(3);
        let mut keep = vec![true; mesh.tris.len()];
        for h in 0..holes {
            let idx = (h * step + 1) % mesh.tris.len();
            keep[idx] = false;
        }
        let mut new_tris = Vec::with_capacity(mesh.tris.len());
        for (i, t) in mesh.tris.into_iter().enumerate() {
            if keep[i] {
                new_tris.push(t);
            }
        }
        mesh.tris = new_tris;
    }

    // Flip a percentage of triangle windings (simulates raw GenAI inconsistent normals)
    if flip_pct > 0.0 {
        for t in &mut mesh.tris {
            if rng.next_f64() < flip_pct {
                t.swap(1, 2);
            }
        }
    }

    // Add stray floating photogrammetry debris tetrahedra outside the main mesh
    for f in 0..floaters {
        let angle = (f as f64) * 1.618 * std::f64::consts::TAU;
        let c = Vec3::new(
            angle.cos() * 2.1,
            angle.sin() * 2.1,
            0.4 + 0.5 * rng.next_f64(),
        );
        let r = 0.03 + 0.02 * rng.next_f64();
        let b = mesh.verts.len();
        mesh.verts.push(c + Vec3::new(0.0, 0.0, r));
        mesh.verts.push(c + Vec3::new(r, 0.0, -r));
        mesh.verts.push(c + Vec3::new(-r, r, -r));
        mesh.verts.push(c + Vec3::new(-r, -r, -r));
        mesh.tris.push([b, b + 1, b + 2]);
        mesh.tris.push([b, b + 2, b + 3]);
        mesh.tris.push([b, b + 3, b + 1]);
        mesh.tris.push([b + 1, b + 3, b + 2]);
    }

    // Simulate unnormalized GenAI / raw scanner offset & scale (e.g., cm or floating off origin)
    if (scale_raw - 1.0).abs() > 1e-6 {
        let shift = Vec3::new(1.3, -0.7, 0.45);
        for v in &mut mesh.verts {
            *v = (*v + shift) * scale_raw;
        }
    }

    Ok(mesh)
}
