//! Pure-Rust zero-GPU CPU baker for glTF 2.0 tangent-space normal maps & Fast-SDF-AO / ray-traced AO maps.
//!
//! Default AO uses a pure-Rust CPU port of `Fast-SDF-AO` (3D exact Felzenszwalb-Huttenlocher EDT
//! distance field + 4-tap SDF cone occlusion + 1-Lipschitz empty-sphere skip + short-range Contact BVH),
//! eliminating Monte Carlo grain while running dramatically faster than brute-force hemisphere raytracing.

use crate::ao_policy::eval_sdf_ao_fast;
use crate::bvh::TriBvh;
use crate::io::{baked_corner_normals, encode_png};
use crate::math::{Aabb, Vec2, Vec3};
use crate::mesh::{BakeReport, Mesh};
use crate::parallel::{fx_map, par_chunks_mut};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AoMode {
    /// Fast-SDF-AO Hybrid: 3D exact EDT distance field + 4-tap SDF AO + 1-Lipschitz empty-sphere skip + short Contact BVH.
    FastSdf,
    /// Pure Monte Carlo cosine-weighted hemisphere BVH raytracing.
    Raytrace,
}

/// Compact 3D isotropic Euclidean Unsigned Distance Field built in O(N^3) via exact separable EDT.
pub struct SdfGrid {
    nx: usize,
    ny: usize,
    nz: usize,
    min: Vec3,
    pub voxel: f64,
    inv_voxel: f64,
    min_f: [f32; 3],
    voxel_f: f32,
    inv_voxel_f: f32,
    data: Vec<f32>,
}

impl SdfGrid {
    pub fn build(mesh: &Mesh, target_dim: usize) -> Self {
        let bb = mesh.aabb();
        let sz = bb.size();
        let max_axis = sz.x.max(sz.y).max(sz.z).max(1e-4);
        let pad = max_axis * 0.12;
        let min = bb.min - Vec3::new(pad, pad, pad);
        let span = sz + Vec3::new(2.0 * pad, 2.0 * pad, 2.0 * pad);
        let max_span = span.x.max(span.y).max(span.z).max(1e-4);

        let dim = target_dim.clamp(24, 64);
        let voxel = max_span / (dim - 1) as f64;
        let inv_voxel = 1.0 / voxel;
        let nx = ((span.x * inv_voxel).ceil() as usize + 1).clamp(8, dim + 2);
        let ny = ((span.y * inv_voxel).ceil() as usize + 1).clamp(8, dim + 2);
        let nz = ((span.z * inv_voxel).ceil() as usize + 1).clamp(8, dim + 2);

        const INF: f32 = 1e18;
        let total = nx * ny * nz;
        let mut d2 = vec![INF; total];

        // Rasterize every triangle surface into the 3D grid with sub-voxel sampling
        let step = voxel * 0.45;
        for &t in &mesh.tris {
            let a = mesh.verts[t[0]];
            let b = mesh.verts[t[1]];
            let c = mesh.verts[t[2]];
            let max_e = (b - a).len_sq().max((c - a).len_sq()).max((c - b).len_sq()).sqrt();
            let n_sub = ((max_e / step).ceil() as usize).clamp(1, 24);
            let inv_n = 1.0 / n_sub as f64;

            for i in 0..=n_sub {
                let u = i as f64 * inv_n;
                for j in 0..=(n_sub - i) {
                    let v = j as f64 * inv_n;
                    let w = 1.0 - u - v;
                    let p = a * w + b * u + c * v;
                    let fx = (p.x - min.x) * inv_voxel;
                    let fy = (p.y - min.y) * inv_voxel;
                    let fz = (p.z - min.z) * inv_voxel;
                    let ix = (fx.round() as isize).clamp(0, (nx - 1) as isize) as usize;
                    let iy = (fy.round() as isize).clamp(0, (ny - 1) as isize) as usize;
                    let iz = (fz.round() as isize).clamp(0, (nz - 1) as isize) as usize;
                    let dx = (ix as f64 - fx) as f32;
                    let dy = (iy as f64 - fy) as f32;
                    let dz = (iz as f64 - fz) as f32;
                    let local_d2 = dx * dx + dy * dy + dz * dz;
                    let idx = (iz * ny + iy) * nx + ix;
                    if local_d2 < d2[idx] {
                        d2[idx] = local_d2;
                    }
                }
            }
        }

        // Pass 1 (X) + Pass 2 (Y) fused per Z-slice in parallel (lock-free, cache-hot!)
        let slice_sz = nx * ny;
        par_chunks_mut(&mut d2, slice_sz, 4, |_z0, _z1, z_slices| {
            let max_xy = nx.max(ny);
            let mut f_buf = vec![0.0f32; max_xy];
            let mut out_buf = vec![0.0f32; max_xy];
            let mut v_idx = vec![0usize; max_xy];
            let mut z_dom = vec![0.0f32; max_xy + 1];

            for slice in z_slices.chunks_exact_mut(slice_sz) {
                for y in 0..ny {
                    let row = y * nx;
                    f_buf[..nx].copy_from_slice(&slice[row..row + nx]);
                    edt_1d(&f_buf[..nx], &mut out_buf[..nx], &mut v_idx, &mut z_dom);
                    slice[row..row + nx].copy_from_slice(&out_buf[..nx]);
                }
                for x in 0..nx {
                    for y in 0..ny {
                        f_buf[y] = slice[y * nx + x];
                    }
                    edt_1d(&f_buf[..ny], &mut out_buf[..ny], &mut v_idx, &mut z_dom);
                    for y in 0..ny {
                        slice[y * nx + x] = out_buf[y];
                    }
                }
            }
        });
        // Pass 3: Z (fast contiguous pass)
        let mut f_buf = vec![0.0f32; nz];
        let mut out_buf = vec![0.0f32; nz];
        let mut v_idx = vec![0usize; nz];
        let mut z_dom = vec![0.0f32; nz + 1];
        for y in 0..ny {
            for x in 0..nx {
                for z in 0..nz {
                    f_buf[z] = d2[(z * ny + y) * nx + x];
                }
                edt_1d(&f_buf[..nz], &mut out_buf[..nz], &mut v_idx, &mut z_dom);
                for z in 0..nz {
                    d2[(z * ny + y) * nx + x] = out_buf[z];
                }
            }
        }

        // Convert squared voxel distances to world-space meters
        let v_f32 = voxel as f32;
        for val in &mut d2 {
            *val = val.max(0.0).sqrt() * v_f32;
        }

        Self {
            nx,
            ny,
            nz,
            min,
            voxel,
            inv_voxel,
            min_f: [min.x as f32, min.y as f32, min.z as f32],
            voxel_f: voxel as f32,
            inv_voxel_f: inv_voxel as f32,
            data: d2,
        }
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_parts(&self) -> (usize, usize, usize, [f32; 3], f32, f32, &[f32]) {
        (self.nx, self.ny, self.nz, self.min_f, self.voxel_f, self.inv_voxel_f, &self.data)
    }

    /// Fast `f32`-native trilinear SDF lookup (single hoisted slice check for all 8 corners).
    #[inline]
    pub fn sample_f32(&self, px: f32, py: f32, pz: f32) -> f32 {
        let gx = (px - self.min_f[0]) * self.inv_voxel_f;
        let gy = (py - self.min_f[1]) * self.inv_voxel_f;
        let gz = (pz - self.min_f[2]) * self.inv_voxel_f;

        let mx = (self.nx - 1) as f32;
        let my = (self.ny - 1) as f32;
        let mz = (self.nz - 1) as f32;

        let cx = gx.clamp(0.0, mx);
        let cy = gy.clamp(0.0, my);
        let cz = gz.clamp(0.0, mz);

        let extra = if gx != cx || gy != cy || gz != cz {
            let dx = (gx - cx) * self.voxel_f;
            let dy = (gy - cy) * self.voxel_f;
            let dz = (gz - cz) * self.voxel_f;
            (dx * dx + dy * dy + dz * dz).sqrt()
        } else {
            0.0
        };

        let x0 = (cx as usize).min(self.nx - 2);
        let y0 = (cy as usize).min(self.ny - 2);
        let z0 = (cz as usize).min(self.nz - 2);
        let tx = cx - x0 as f32;
        let ty = cy - y0 as f32;
        let tz = cz - z0 as f32;

        let nx = self.nx;
        let slice = nx * self.ny;
        let o000 = z0 * slice + y0 * nx + x0;
        let o010 = o000 + nx;
        let o001 = o000 + slice;
        let o011 = o010 + slice;
        let d = &self.data[..=o011 + 1];

        let c00 = d[o000] + (d[o000 + 1] - d[o000]) * tx;
        let c10 = d[o010] + (d[o010 + 1] - d[o010]) * tx;
        let c01 = d[o001] + (d[o001 + 1] - d[o001]) * tx;
        let c11 = d[o011] + (d[o011 + 1] - d[o011]) * tx;
        let c0 = c00 + (c10 - c00) * ty;
        let c1 = c01 + (c11 - c01) * ty;
        (c0 + (c1 - c0) * tz) + extra
    }

    /// Trilinearly sample world-space unsigned distance; points outside grid add exact box distance (1-Lipschitz).
    #[inline]
    pub fn sample(&self, p: Vec3) -> f64 {
        let gx = (p.x - self.min.x) * self.inv_voxel;
        let gy = (p.y - self.min.y) * self.inv_voxel;
        let gz = (p.z - self.min.z) * self.inv_voxel;

        let mx = (self.nx - 1) as f64;
        let my = (self.ny - 1) as f64;
        let mz = (self.nz - 1) as f64;

        let cx = gx.clamp(0.0, mx);
        let cy = gy.clamp(0.0, my);
        let cz = gz.clamp(0.0, mz);

        let extra = if gx != cx || gy != cy || gz != cz {
            let dx = (gx - cx) * self.voxel;
            let dy = (gy - cy) * self.voxel;
            let dz = (gz - cz) * self.voxel;
            (dx * dx + dy * dy + dz * dz).sqrt()
        } else {
            0.0
        };

        let x0 = (cx as usize).min(self.nx - 2);
        let y0 = (cy as usize).min(self.ny - 2);
        let z0 = (cz as usize).min(self.nz - 2);
        let tx = (cx - x0 as f64) as f32;
        let ty = (cy - y0 as f64) as f32;
        let tz = (cz - z0 as f64) as f32;

        let nx = self.nx;
        let slice = nx * self.ny;
        let o000 = z0 * slice + y0 * nx + x0;
        let o010 = o000 + nx;
        let o001 = o000 + slice;
        let o011 = o010 + slice;
        let d = &self.data;

        let c00 = d[o000] + (d[o000 + 1] - d[o000]) * tx;
        let c10 = d[o010] + (d[o010 + 1] - d[o010]) * tx;
        let c01 = d[o001] + (d[o001 + 1] - d[o001]) * tx;
        let c11 = d[o011] + (d[o011 + 1] - d[o011]) * tx;
        let c0 = c00 + (c10 - c00) * ty;
        let c1 = c01 + (c11 - c01) * ty;
        (c0 + (c1 - c0) * tz) as f64 + extra
    }
}

/// Exact 1D squared Euclidean Distance Transform (Felzenszwalb & Huttenlocher 2012).
fn edt_1d(f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;

    for q in 1..n {
        let fq = f[q];
        if fq >= 1e17 {
            continue;
        }
        loop {
            let vk = v[k];
            let fvk = f[vk];
            let s = if fvk >= 1e17 {
                f32::NEG_INFINITY
            } else {
                ((fq + (q * q) as f32) - (fvk + (vk * vk) as f32)) / (2.0 * (q as f32 - vk as f32))
            };
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f32::NEG_INFINITY;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }

    let mut ki = 0usize;
    for q in 0..n {
        let qf = q as f32;
        while z[ki + 1] < qf {
            ki += 1;
        }
        let dq = qf - v[ki] as f32;
        out[q] = dq * dq + f[v[ki]];
    }
}

/// Bakes a glTF 2.0 tangent-space Normal Map and Ambient Occlusion Map from `high` onto UV-mapped `low`.
pub fn bake_pbr_maps(low: &Mesh, high: &Mesh, resolution: u32, samples: usize) -> Result<BakeReport, String> {
    bake_pbr_maps_with_options(low, high, resolution, samples, AoMode::FastSdf, false)
}

pub fn bake_pbr_maps_with_mode(
    low: &Mesh,
    high: &Mesh,
    resolution: u32,
    samples: usize,
    ao_mode: AoMode,
) -> Result<BakeReport, String> {
    bake_pbr_maps_with_options(low, high, resolution, samples, ao_mode, false)
}

/// Bake ray options. \`Default\` keeps the previous behaviour (one pass, cage = ray = 8% of the low bbox diagonal,
/// first hit from the cage).
#[derive(Debug, Clone, Copy)]
pub struct BakeOpts {
    /// pass A: outward cage offset and inward ray length, as fractions of the low mesh's bbox diagonal
    pub cage: f64,
    pub ray: f64,
    /// optional pass B, tried when pass A finds nothing (0 = off)
    pub cage2: f64,
    pub ray2: f64,
    /// true: take the hit nearest to the low surface (both directions); false: first hit from the cage
    pub nearest: bool,
    /// skip the AO bake (AO map = white)
    pub ao_none: bool,
    /// texel-centre-correct bilinear lookup of the source texture
    pub texel_center: bool,
}
impl Default for BakeOpts {
    fn default() -> Self {
        BakeOpts { cage: 0.08, ray: 0.08, cage2: 0.0, ray2: 0.0, nearest: false, ao_none: false, texel_center: false }
    }
}

pub fn bake_pbr_maps_with_options(
    low: &Mesh,
    high: &Mesh,
    resolution: u32,
    samples: usize,
    ao_mode: AoMode,
    use_gpu: bool,
) -> Result<BakeReport, String> {
    bake_pbr_maps_ext(low, high, resolution, samples, ao_mode, use_gpu, BakeOpts::default())
}

pub fn bake_pbr_maps_ext(
    low: &Mesh,
    high: &Mesh,
    resolution: u32,
    samples: usize,
    ao_mode: AoMode,
    use_gpu: bool,
    opts: BakeOpts,
) -> Result<BakeReport, String> {
    if !low.has_uvs() {
        return Err("bake_maps requires UVs on the mesh (run `| uv_pack()` first)".into());
    }
    let gpu_active = use_gpu && crate::gpu::gpu_available();
    // The CPU path handles 2048/4096 fine; the old 1024 CPU cap silently turned a 2048 request into a 1024 map.
    let max_res = 4096;
    let res = resolution.clamp(64, max_res);
    let samples = samples.clamp(4, 64);
    let w = res as usize;
    let h = res as usize;

    let bvh = TriBvh::build(high);
    if bvh.is_empty() {
        return Err("bake_maps source mesh has no triangles".into());
    }

    let sdf_opt = if ao_mode == AoMode::FastSdf && !opts.ao_none {
        Some(SdfGrid::build(high, 48))
    } else {
        None
    };

    let bb: Aabb = low.aabb();
    let diag = bb.size().len().max(1e-4);
    let (cg1, rd1, cg2, rd2) = (diag * opts.cage, diag * opts.ray, diag * opts.cage2, diag * opts.ray2);
    let tc = opts.texel_center;
    let ao_radius = diag * 0.40;
    let ray_eps = diag * 4.0e-3;

    let corner_normals = baked_corner_normals(&low.verts, &low.tris);
    let corner_tangents = compute_seam_tangents(&low.verts, &low.tris, &low.uvs, &corner_normals);

    // Enable albedo baking whenever `high` has per-material/mesh albedo textures + UVs, vertex colors,
    // or >1 distinct PBR material (collapsing multi-material Forma assemblies into 1 draw call!).
    let has_mat_tex = high.materials.iter().any(|m| m.albedo_tex.is_some());
    let has_multi_mat = high.used_material_count() > 1;
    let bake_albedo = ((high.albedo_tex.is_some() || has_mat_tex) && high.has_uvs())
        || high.has_colors()
        || has_multi_mat;
    let hemi_dirs = if ao_mode == AoMode::Raytrace {
        fibonacci_cosine_hemisphere(samples)
    } else {
        Vec::new()
    };
    // Precompute UV-space triangle descriptors with incremental barycentric edge steps
    struct BakeTri {
        ti: usize,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        n0: Vec3,
        n1: Vec3,
        n2: Vec3,
        t0: Vec3,
        t1: Vec3,
        t2: Vec3,
        h0: f64,
        h1: f64,
        h2: f64,
        x2: f64,
        y2: f64,
        dw0_dx: f64,
        dw0_dy: f64,
        dw1_dx: f64,
        dw1_dy: f64,
        min_x: usize,
        max_x: usize,
        min_y: usize,
        max_y: usize,
    }

    let mut btris = Vec::with_capacity(low.tris.len());
    for (ti, &t) in low.tris.iter().enumerate() {
        let uv_raw = low.uvs[ti];
        let x0 = uv_raw[0].x * w as f64;
        let y0 = (1.0 - uv_raw[0].y) * h as f64;
        let x1 = uv_raw[1].x * w as f64;
        let y1 = (1.0 - uv_raw[1].y) * h as f64;
        let x2 = uv_raw[2].x * w as f64;
        let y2 = (1.0 - uv_raw[2].y) * h as f64;
        let denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
        if denom.abs() < 1e-10 {
            continue;
        }
        let inv_denom = 1.0 / denom;
        let min_x = (x0.min(x1).min(x2).floor() as isize).clamp(0, (w - 1) as isize) as usize;
        let max_x = (x0.max(x1).max(x2).ceil() as isize).clamp(0, (w - 1) as isize) as usize;
        let min_y = (y0.min(y1).min(y2).floor() as isize).clamp(0, (h - 1) as isize) as usize;
        let max_y = (y0.max(y1).max(y2).ceil() as isize).clamp(0, (h - 1) as isize) as usize;
        let (t0, h0) = corner_tangents[ti][0];
        let (t1, h1) = corner_tangents[ti][1];
        let (t2, h2) = corner_tangents[ti][2];
        btris.push(BakeTri {
            ti,
            p0: low.verts[t[0]],
            p1: low.verts[t[1]],
            p2: low.verts[t[2]],
            n0: corner_normals[ti][0],
            n1: corner_normals[ti][1],
            n2: corner_normals[ti][2],
            t0,
            t1,
            t2,
            h0,
            h1,
            h2,
            x2,
            y2,
            dw0_dx: (y1 - y2) * inv_denom,
            dw0_dy: (x2 - x1) * inv_denom,
            dw1_dx: (y2 - y0) * inv_denom,
            dw1_dy: (x0 - x2) * inv_denom,
            min_x,
            max_x,
            min_y,
            max_y,
        });
    }

    let same_mesh = std::ptr::eq(low, high);
    let bb_sz = bb.size();
    let bb_min_f = [bb.min.x as f32, bb.min.y as f32, bb.min.z as f32];
    let bb_inv_sz_f = [
        (1.0 / bb_sz.x.max(1e-5)) as f32,
        (1.0 / bb_sz.y.max(1e-5)) as f32,
        (1.0 / bb_sz.z.max(1e-5)) as f32,
    ];
    let ao_radius_f = ao_radius as f32;

    // Bin triangles into horizontal scanline bands once (avoids O(bands * tris) rescanning)
    const BAND_H: usize = 16;
    let n_bands = (h + BAND_H - 1) / BAND_H;
    let mut band_bins: Vec<Vec<u32>> = vec![Vec::new(); n_bands];
    for (bi, bt) in btris.iter().enumerate() {
        let b0 = bt.min_y / BAND_H;
        let b1 = (bt.max_y / BAND_H).min(n_bands - 1);
        for b in b0..=b1 {
            band_bins[b].push(bi as u32);
        }
    }

    // Zero-copy pre-allocated output buffers written directly by disjoint parallel horizontal workers
    let total_px = w * h;
    let mut norm_rgb = vec![128u8; total_px * 3];
    let mut ao_rgb = vec![255u8; total_px * 3];
    let mut orm_rgb = vec![0u8; total_px * 3];
    let mut albedo_rgb = if bake_albedo { Some(vec![0u8; total_px * 3]) } else { None };
    let mut mask = vec![false; total_px];

    let bake_chunk = |ys: usize,
                      ye: usize,
                      l_norm: &mut [u8],
                      l_ao: &mut [u8],
                      l_orm: &mut [u8],
                      mut l_alb: Option<&mut [u8]>,
                      l_mask: &mut [bool]|
     -> (usize, f64, f64, Vec<(usize, crate::gpu::GpuTexel)>) {
        for p in l_norm.chunks_exact_mut(3) {
            p[0] = 128;
            p[1] = 128;
            p[2] = 255;
        }
        for p in l_orm.chunks_exact_mut(3) {
            p[0] = 255;
            p[1] = 153;
            p[2] = 26;
        }
        if let Some(ref mut buf) = l_alb {
            for p in buf.chunks_exact_mut(3) {
                p[0] = 189;
                p[1] = 199;
                p[2] = 214;
            }
        }

        let mut l_baked = 0usize;
        let mut l_ao_sum = 0.0_f64;
        let mut l_nrm_sum = 0.0_f64;
        let mut l_gpu_texels: Vec<(usize, crate::gpu::GpuTexel)> = if gpu_active {
            Vec::with_capacity((ye - ys) * w / 2)
        } else {
            Vec::new()
        };

        let b0 = ys / BAND_H;
        let b1 = (ye - 1) / BAND_H;
        for b in b0..=b1 {
            let b_ys = ys.max(b * BAND_H);
            let b_ye = ye.min((b + 1) * BAND_H);
            for &tri_slot in &band_bins[b] {
                let bt = &btris[tri_slot as usize];
                let py0 = bt.min_y.max(b_ys);
                let py1 = bt.max_y.min(b_ye - 1);
                if py0 > py1 {
                    continue;
                }
                let x_start = bt.min_x as f64 + 0.5 - bt.x2;
                for py in py0..=py1 {
                    let dy = py as f64 + 0.5 - bt.y2;
                    let mut w0 = bt.dw0_dx * x_start + bt.dw0_dy * dy;
                    let mut w1 = bt.dw1_dx * x_start + bt.dw1_dy * dy;
                    let row_off = (py - ys) * w;
                    for px in bt.min_x..=bt.max_x {
                        let w2 = 1.0 - w0 - w1;
                        if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                            let idx = row_off + px;
                            let pos = bt.p0 * w0 + bt.p1 * w1 + bt.p2 * w2;
                            let n_low_raw = bt.n0 * w0 + bt.n1 * w1 + bt.n2 * w2;
                            let n_low = if n_low_raw.len_sq() > 1e-18 {
                                n_low_raw.norm()
                            } else {
                                Vec3::new(0.0, 0.0, 1.0)
                            };

                            let t_interp = bt.t0 * w0 + bt.t1 * w1 + bt.t2 * w2;
                            let t_orth = t_interp - n_low * n_low.dot(t_interp);
                            let t_vec = if t_orth.len_sq() > 1e-14 {
                                t_orth.norm()
                            } else {
                                let up = if n_low.z.abs() < 0.9 {
                                    Vec3::new(0.0, 0.0, 1.0)
                                } else {
                                    Vec3::new(1.0, 0.0, 0.0)
                                };
                                up.cross(n_low).norm()
                            };
                            let handedness = if bt.h0 * w0 + bt.h1 * w1 + bt.h2 * w2 < 0.0 { -1.0 } else { 1.0 };
                            let b_vec = n_low.cross(t_vec) * handedness;

                            let (p_hi, n_hi, hi_hit) = if same_mesh {
                                (pos, n_low, Some((bt.ti, [w0, w1, w2])))
                            } else {
                                project_ext(&bvh, pos, n_low, cg1, rd1, cg2, rd2, opts.nearest)
                            };

                            let ts_x = n_hi.dot(t_vec).clamp(-1.0, 1.0);
                            let ts_y = n_hi.dot(b_vec).clamp(-1.0, 1.0);
                            let ts_z = n_hi.dot(n_low).clamp(-1.0, 1.0);
                            let ts_len = (ts_x * ts_x + ts_y * ts_y + ts_z * ts_z).sqrt().max(1e-8);
                            let nx = ts_x / ts_len;
                            let ny = ts_y / ts_len;
                            let nz = ts_z / ts_len;

                            l_norm[idx * 3] = ((nx * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                            l_norm[idx * 3 + 1] = ((ny * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                            l_norm[idx * 3 + 2] = ((nz * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;

                            if let (Some(ref mut alb), Some((hi_ti, hb))) = (&mut l_alb, hi_hit) {
                                let col = sample_high_albedo(high, hi_ti, hb, tc);
                                alb[idx * 3] = (col[0].clamp(0.0, 1.0) * 255.0).round() as u8;
                                alb[idx * 3 + 1] = (col[1].clamp(0.0, 1.0) * 255.0).round() as u8;
                                alb[idx * 3 + 2] = (col[2].clamp(0.0, 1.0) * 255.0).round() as u8;
                            }

                            let ao = if opts.ao_none {
                                1.0
                            } else if gpu_active {
                                let spin = ((px.wrapping_mul(73856093) ^ py.wrapping_mul(19349663)) & 0xFFFF) as f32
                                    * (std::f32::consts::TAU / 65536.0);
                                l_gpu_texels.push((
                                    py * w + px,
                                    crate::gpu::GpuTexel {
                                        pos: [p_hi.x as f32, p_hi.y as f32, p_hi.z as f32, ao_radius_f],
                                        n_hi: [n_hi.x as f32, n_hi.y as f32, n_hi.z as f32, ray_eps as f32],
                                        n_low: [n_low.x as f32, n_low.y as f32, n_low.z as f32, spin],
                                    },
                                ));
                                1.0
                            } else if let Some(ref sdf) = sdf_opt {
                                eval_sdf_ao_fast(sdf, bb_min_f, bb_inv_sz_f, p_hi, n_hi, n_low, ao_radius_f)
                            } else {
                                let ao_orig = p_hi + n_hi * ray_eps;
                                let up = if n_hi.z.abs() < 0.9 {
                                    Vec3::new(0.0, 0.0, 1.0)
                                } else {
                                    Vec3::new(1.0, 0.0, 0.0)
                                };
                                let ao_t = up.cross(n_hi).norm();
                                let ao_b = n_hi.cross(ao_t).norm();
                                let spin = ((px.wrapping_mul(73856093) ^ py.wrapping_mul(19349663)) & 0xFFFF) as f64
                                    * (std::f64::consts::TAU / 65536.0);
                                let (ss, cs) = spin.sin_cos();
                                let mut hits = 0usize;
                                for d in &hemi_dirs {
                                    let rx = d.x * cs - d.y * ss;
                                    let ry = d.x * ss + d.y * cs;
                                    let world_dir = (ao_t * rx + ao_b * ry + n_hi * d.z).norm();
                                    if bvh.any_hit(ao_orig, world_dir, ray_eps * 0.5, ao_radius) {
                                        hits += 1;
                                    }
                                }
                                1.0 - (hits as f64 / hemi_dirs.len() as f64)
                            };

                            let ao_u8 = (ao.clamp(0.0, 1.0) * 255.0).round() as u8;
                            l_ao[idx * 3] = ao_u8;
                            l_ao[idx * 3 + 1] = ao_u8;
                            l_ao[idx * 3 + 2] = ao_u8;

                            let (rough, metal) = if let Some((hi_ti, _)) = hi_hit {
                                high.tri_material(hi_ti)
                                    .map(|m| (m.roughness as f64, m.metallic as f64))
                                    .unwrap_or((0.6, 0.1))
                            } else {
                                low.tri_material(bt.ti)
                                    .map(|m| (m.roughness as f64, m.metallic as f64))
                                    .unwrap_or((0.6, 0.1))
                            };
                            l_orm[idx * 3] = ao_u8;
                            l_orm[idx * 3 + 1] = (rough.clamp(0.0, 1.0) * 255.0).round() as u8;
                            l_orm[idx * 3 + 2] = (metal.clamp(0.0, 1.0) * 255.0).round() as u8;

                            if !l_mask[idx] {
                                l_mask[idx] = true;
                                l_baked += 1;
                                if !gpu_active {
                                    l_ao_sum += ao;
                                }
                                l_nrm_sum += nz.clamp(-1.0, 1.0).acos().to_degrees();
                            }
                        }
                        w0 += bt.dw0_dx;
                        w1 += bt.dw1_dx;
                    }
                }
            }
        }
        (l_baked, l_ao_sum, l_nrm_sum, l_gpu_texels)
    };

    let (baked_texels, mut ao_sum, normal_delta_deg_sum, gpu_batches) = {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let workers = crate::parallel::worker_count().min((h + 15) / 16).max(1);
            if workers <= 1 {
                let (b, a, n, gt) = bake_chunk(0, h, &mut norm_rgb, &mut ao_rgb, &mut orm_rgb, albedo_rgb.as_deref_mut(), &mut mask);
                (b, a, n, vec![gt])
            } else {
                let rows_per = (h + workers - 1) / workers;
                std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(workers);
                    let mut rem_norm = norm_rgb.as_mut_slice();
                    let mut rem_ao = ao_rgb.as_mut_slice();
                    let mut rem_orm = orm_rgb.as_mut_slice();
                    let mut rem_alb = albedo_rgb.as_deref_mut();
                    let mut rem_mask = mask.as_mut_slice();
                    let mut ys = 0usize;
                    while ys < h {
                        let ye = (ys + rows_per).min(h);
                        let rows = ye - ys;
                        let px_cnt = rows * w;
                        let rgb_cnt = px_cnt * 3;
                        let (cn, rn) = rem_norm.split_at_mut(rgb_cnt);
                        rem_norm = rn;
                        let (ca, ra) = rem_ao.split_at_mut(rgb_cnt);
                        rem_ao = ra;
                        let (co, ro) = rem_orm.split_at_mut(rgb_cnt);
                        rem_orm = ro;
                        let (cm, rm) = rem_mask.split_at_mut(px_cnt);
                        rem_mask = rm;
                        let calb = if let Some(sl) = rem_alb.take() {
                            let (c, r) = sl.split_at_mut(rgb_cnt);
                            rem_alb = Some(r);
                            Some(c)
                        } else {
                            None
                        };
                        let f = &bake_chunk;
                        handles.push(s.spawn(move || f(ys, ye, cn, ca, co, calb, cm)));
                        ys = ye;
                    }
                    let mut tb = 0usize;
                    let mut ta = 0.0f64;
                    let mut tn = 0.0f64;
                    let mut gbs = Vec::with_capacity(handles.len());
                    for hnd in handles {
                        let (b, a, n, gt) = hnd.join().unwrap();
                        tb += b;
                        ta += a;
                        tn += n;
                        gbs.push(gt);
                    }
                    (tb, ta, tn, gbs)
                })
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let (b, a, n, gt) = bake_chunk(0, h, &mut norm_rgb, &mut ao_rgb, &mut orm_rgb, albedo_rgb.as_deref_mut(), &mut mask);
            (b, a, n, vec![gt])
        }
    };

    // Single-dispatch Apple Metal GPU AO evaluation across all baked texels (Unified Memory)
    if gpu_active {
        let total_gt: usize = gpu_batches.iter().map(|v| v.len()).sum();
        if total_gt > 0 {
            let mut pix_indices = Vec::with_capacity(total_gt);
            let mut texels = Vec::with_capacity(total_gt);
            for batch in gpu_batches {
                for (pidx, gt) in batch {
                    pix_indices.push(pidx);
                    texels.push(gt);
                }
            }
            let ao_vals = if let Some(ref sdf) = sdf_opt {
                crate::gpu::bake_fast_sdf_ao_gpu(sdf, &bb, ao_radius_f, &texels)
            } else {
                crate::gpu::bake_raytrace_ao_gpu(&bvh, &hemi_dirs, ray_eps as f32, ao_radius_f, &texels)
            };
            let ao_vec = match ao_vals {
                Ok(v) => v,
                Err(_) => {
                    // Graceful CPU SIMD fallback if GPU kernel declined (e.g. overflow BVH leaf)
                    texels
                        .iter()
                        .map(|gt| {
                            let p = Vec3::new(gt.pos[0] as f64, gt.pos[1] as f64, gt.pos[2] as f64);
                            let nh = Vec3::new(gt.n_hi[0] as f64, gt.n_hi[1] as f64, gt.n_hi[2] as f64);
                            let nl = Vec3::new(gt.n_low[0] as f64, gt.n_low[1] as f64, gt.n_low[2] as f64);
                            if let Some(ref sdf) = sdf_opt {
                                eval_sdf_ao_fast(sdf, bb_min_f, bb_inv_sz_f, p, nh, nl, ao_radius_f) as f32
                            } else {
                                1.0f32
                            }
                        })
                        .collect()
                }
            };
            let mut seen = vec![false; total_px];
            for (k, &pidx) in pix_indices.iter().enumerate() {
                let ao = ao_vec[k].clamp(0.0, 1.0);
                let ao_u8 = (ao * 255.0).round() as u8;
                let o3 = pidx * 3;
                ao_rgb[o3] = ao_u8;
                ao_rgb[o3 + 1] = ao_u8;
                ao_rgb[o3 + 2] = ao_u8;
                orm_rgb[o3] = ao_u8;
                if !seen[pidx] {
                    seen[pidx] = true;
                    ao_sum += ao as f64;
                }
            }
        }
    }

    // Flood-fill gutter dilation (8 passes) so mipmaps never bleed background seams
    dilate_gutter(
        &mut norm_rgb,
        &mut ao_rgb,
        &mut orm_rgb,
        albedo_rgb.as_deref_mut(),
        &mut mask,
        w,
        h,
        8,
    );

    // Parallel PNG compression across the 3-4 baked texture maps on native targets!
    #[cfg(not(target_arch = "wasm32"))]
    let (normal_png, ao_png, orm_png, albedo_png) = std::thread::scope(|s| {
        let h_nrm = s.spawn(|| encode_png(res, res, &norm_rgb));
        let h_ao = s.spawn(|| encode_png(res, res, &ao_rgb));
        let h_orm = s.spawn(|| encode_png(res, res, &orm_rgb));
        let h_alb = albedo_rgb.as_ref().map(|buf| s.spawn(move || encode_png(res, res, buf)));
        (
            h_nrm.join().unwrap(),
            h_ao.join().unwrap(),
            Some(h_orm.join().unwrap()),
            h_alb.map(|h| h.join().unwrap()),
        )
    });
    #[cfg(target_arch = "wasm32")]
    let (normal_png, ao_png, orm_png, albedo_png) = (
        encode_png(res, res, &norm_rgb),
        encode_png(res, res, &ao_rgb),
        Some(encode_png(res, res, &orm_rgb)),
        albedo_rgb.as_ref().map(|buf| encode_png(res, res, buf)),
    );
    let denom_t = baked_texels.max(1) as f64;

    Ok(BakeReport {
        resolution: res,
        samples,
        baked_texels,
        mean_ao: ao_sum / denom_t,
        mean_normal_delta_deg: normal_delta_deg_sum / denom_t,
        normal_png,
        ao_png,
        albedo_png,
        orm_png,
    })
}

#[allow(clippy::too_many_arguments)]
fn project_ext(bvh: &TriBvh, pos: Vec3, n: Vec3, c1: f64, r1: f64, c2: f64, r2: f64, nearest: bool) -> (Vec3, Vec3, Option<(usize, [f64; 3])>) {
    if let Some(h) = cast_pass(bvh, pos, n, c1, r1, nearest) {
        return h;
    }
    if c2 > 0.0 || r2 > 0.0 {
        if let Some(h) = cast_pass(bvh, pos, n, c2, r2, nearest) {
            return h;
        }
    }
    if let Some((pt, nh, ti, bary, _)) = bvh.closest_point_bary(pos) {
        let out_n = if nh.dot(n) >= 0.0 { nh } else { nh * -1.0 };
        return (pt, out_n, Some((ti, bary)));
    }
    (pos, n, None)
}

fn cast_pass(bvh: &TriBvh, pos: Vec3, n: Vec3, ext: f64, dist: f64, nearest: bool) -> Option<(Vec3, Vec3, Option<(usize, [f64; 3])>)> {
    if !nearest {
        let start = pos + n * ext;
        let dir = n * -1.0;
        if let Some((t, nh, ti, bary)) = bvh.ray_hit_bary(start, dir, 0.0, ext + dist) {
            if nh.dot(n) > 0.05 {
                return Some((start + dir * t, nh, Some((ti, bary))));
            }
        }
        return None;
    }
    let mut best: Option<(f64, Vec3, Vec3, usize, [f64; 3])> = None;
    if dist > 0.0 {
        if let Some((t, nh, ti, b)) = bvh.ray_hit_bary(pos, n * -1.0, 0.0, dist) {
            if nh.dot(n) > 0.05 {
                best = Some((t, pos - n * t, nh, ti, b));
            }
        }
    }
    if ext > 0.0 {
        if let Some((t, nh, ti, b)) = bvh.ray_hit_bary(pos, n, 0.0, ext) {
            if nh.dot(n) > 0.05 && best.map_or(true, |bb| t < bb.0) {
                best = Some((t, pos + n * t, nh, ti, b));
            }
        }
    }
    best.map(|(_, p, nh, ti, b)| (p, nh, Some((ti, b))))
}

/// IEC 61966-2-1 linear RGB -> sRGB conversion (for glTF `baseColorFactor` -> sRGB PNG texels).
#[inline]
pub(crate) fn linear_to_srgb(c: f64) -> f64 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// IEC 61966-2-1 sRGB -> linear RGB conversion.
#[inline]
pub(crate) fn srgb_to_linear(c: f64) -> f64 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Sample sRGB albedo at `(tri_idx, bary)` on `high`, combining per-material `baseColorFactor`
/// (linear), per-material or mesh-level `baseColorTexture` (sRGB), and optional `COLOR_0`.
fn sample_high_albedo(high: &Mesh, tri_idx: usize, bary: [f64; 3], tc: bool) -> [f64; 3] {
    let mat = high.tri_material(tri_idx);
    let mut lin = mat
        .map(|m| [m.base_color[0] as f64, m.base_color[1] as f64, m.base_color[2] as f64])
        .unwrap_or([1.0, 1.0, 1.0]);
    let mut has_any = mat.is_some();

    let tex_opt = mat.and_then(|m| m.albedo_tex.as_ref()).or(high.albedo_tex.as_ref());
    if let Some(tex) = tex_opt {
        if let Some(uv3) = high.uvs.get(tri_idx) {
            let u = uv3[0].x * bary[0] + uv3[1].x * bary[1] + uv3[2].x * bary[2];
            let v_obj = uv3[0].y * bary[0] + uv3[1].y * bary[1] + uv3[2].y * bary[2];
            let s = if tc { tex.sample_bilinear_tc(u, 1.0 - v_obj) } else { tex.sample_bilinear(u, 1.0 - v_obj) };
            let tl = [srgb_to_linear(s[0]), srgb_to_linear(s[1]), srgb_to_linear(s[2])];
            lin = [lin[0] * tl[0], lin[1] * tl[1], lin[2] * tl[2]];
            has_any = true;
        }
    }
    if high.has_colors() {
        if let Some(&t) = high.tris.get(tri_idx) {
            let c0 = high.colors[t[0]];
            let c1 = high.colors[t[1]];
            let c2 = high.colors[t[2]];
            let vc = [
                c0[0] as f64 * bary[0] + c1[0] as f64 * bary[1] + c2[0] as f64 * bary[2],
                c0[1] as f64 * bary[0] + c1[1] as f64 * bary[1] + c2[1] as f64 * bary[2],
                c0[2] as f64 * bary[0] + c1[2] as f64 * bary[1] + c2[2] as f64 * bary[2],
            ];
            lin = [lin[0] * vc[0], lin[1] * vc[1], lin[2] * vc[2]];
            has_any = true;
        }
    }
    if has_any {
        [linear_to_srgb(lin[0]), linear_to_srgb(lin[1]), linear_to_srgb(lin[2])]
    } else {
        [0.74, 0.78, 0.84]
    }
}

/// UV seams and hard normal seams both require separate glTF vertices and tangent sums.
pub(crate) fn seam_key(vertex: usize, uv: Vec2, normal: Vec3) -> (usize, [i32; 2], [i32; 3]) {
    let uv = [uv.x, uv.y].map(|c| (c * 1e4).round() as i32);
    let normal = [normal.x, normal.y, normal.z].map(|c| (c * 1e6).round() as i32);
    (vertex, uv, normal)
}

/// Compute area-weighted per-seam-vertex orthonormal tangent frames `(tangent, handedness)`
/// in glTF UV space. Shared verbatim between `bake_pbr_maps_with_mode` and `export_glb` so baked
/// normal maps align seamlessly with vertex-interpolated glTF `TANGENT` attributes.
pub(crate) fn compute_seam_tangents(
    verts: &[Vec3],
    tris: &[[usize; 3]],
    tri_uvs: &[[Vec2; 3]],
    normals: &[[Vec3; 3]],
) -> Vec<[(Vec3, f64); 3]> {
    let mut key_map = fx_map(verts.len() * 2);
    let mut acc_t: Vec<Vec3> = Vec::new();
    let mut acc_b: Vec<Vec3> = Vec::new();
    let mut acc_n: Vec<Vec3> = Vec::new();
    let mut tri_keys: Vec<[usize; 3]> = Vec::with_capacity(tris.len());

    for (ti, &t) in tris.iter().enumerate() {
        let u3 = tri_uvs.get(ti).copied().unwrap_or([Vec2::ZERO; 3]);
        let p0 = verts[t[0]];
        let p1 = verts[t[1]];
        let p2 = verts[t[2]];
        let uv0 = Vec2::new(u3[0].x, 1.0 - u3[0].y);
        let uv1 = Vec2::new(u3[1].x, 1.0 - u3[1].y);
        let uv2 = Vec2::new(u3[2].x, 1.0 - u3[2].y);
        let area = 0.5 * (p1 - p0).cross(p2 - p0).len().max(1e-10);
        let (tri_t, tri_b) = compute_tri_tangent(p0, p1, p2, uv0, uv1, uv2);
        let wt = tri_t * area;
        let wb = tri_b * area;

        let mut ks = [0usize; 3];
        for k in 0..3 {
            let vi = t[k];
            let uv = u3[k];
            let key = seam_key(vi, uv, normals[ti][k]);
            let id = *key_map.entry(key).or_insert_with(|| {
                let nid = acc_t.len();
                acc_t.push(Vec3::ZERO);
                acc_b.push(Vec3::ZERO);
                acc_n.push(normals[ti][k]);
                nid
            });
            acc_t[id] = acc_t[id] + wt;
            acc_b[id] = acc_b[id] + wb;
            ks[k] = id;
        }
        tri_keys.push(ks);
    }

    let mut solved: Vec<(Vec3, f64)> = Vec::with_capacity(acc_t.len());
    for i in 0..acc_t.len() {
        let n = acc_n[i];
        let t_orth = acc_t[i] - n * n.dot(acc_t[i]);
        let tv = if t_orth.len_sq() > 1e-14 {
            t_orth.norm()
        } else {
            let up = if n.z.abs() < 0.9 { Vec3::new(0.0, 0.0, 1.0) } else { Vec3::new(1.0, 0.0, 0.0) };
            up.cross(n).norm()
        };
        let w = if n.cross(tv).dot(acc_b[i]) < 0.0 { -1.0 } else { 1.0 };
        solved.push((tv, w));
    }

    tri_keys
        .into_iter()
        .map(|ks| [solved[ks[0]], solved[ks[1]], solved[ks[2]]])
        .collect()
}

fn compute_tri_tangent(p0: Vec3, p1: Vec3, p2: Vec3, uv0: Vec2, uv1: Vec2, uv2: Vec2) -> (Vec3, Vec3) {
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let du1 = uv1.x - uv0.x;
    let dv1 = uv1.y - uv0.y;
    let du2 = uv2.x - uv0.x;
    let dv2 = uv2.y - uv0.y;
    let det = du1 * dv2 - du2 * dv1;
    if det.abs() < 1e-12 {
        let n = e1.cross(e2).norm();
        let up = if n.z.abs() < 0.9 { Vec3::new(0.0, 0.0, 1.0) } else { Vec3::new(1.0, 0.0, 0.0) };
        let t = up.cross(n).norm();
        return (t, n.cross(t).norm());
    }
    let f = 1.0 / det;
    let t = (e1 * dv2 - e2 * dv1) * f;
    let b = (e2 * du1 - e1 * du2) * f;
    (t.norm(), b.norm())
}

fn fibonacci_cosine_hemisphere(n: usize) -> Vec<Vec3> {
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let mut dirs = Vec::with_capacity(n);
    for i in 0..n {
        let u = (i as f64 + 0.5) / n as f64;
        let r = u.sqrt();
        let theta = golden * i as f64;
        let z = (1.0 - u).max(1e-6).sqrt();
        dirs.push(Vec3::new(r * theta.cos(), r * theta.sin(), z).norm());
    }
    dirs
}

/// Frontier-only multi-source BFS gutter dilation (O(boundary pixels), zero full-image copies!).
fn dilate_gutter(
    norm: &mut [u8],
    ao: &mut [u8],
    orm: &mut [u8],
    mut albedo: Option<&mut [u8]>,
    mask: &mut [bool],
    w: usize,
    h: usize,
    passes: usize,
) {
    let total = w * h;
    if total == 0 || passes == 0 {
        return;
    }
    let mut queued = vec![false; total];
    let mut frontier: Vec<usize> = Vec::with_capacity(total / 8);

    // Collect initial 1-ring boundary of unmasked texels touching at least one baked texel
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let idx = y * w + x;
            if mask[idx] {
                continue;
            }
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut touches = false;
            'nbr: for ny in y0..=y1 {
                let row = ny * w;
                for nx in x0..=x1 {
                    if mask[row + nx] {
                        touches = true;
                        break 'nbr;
                    }
                }
            }
            if touches {
                queued[idx] = true;
                frontier.push(idx);
            }
        }
    }

    struct WritePix {
        idx: usize,
        n: [u8; 3],
        a: u8,
        o: [u8; 3],
        c: [u8; 3],
    }

    let mut writes: Vec<WritePix> = Vec::with_capacity(frontier.len());
    let mut next_frontier: Vec<usize> = Vec::with_capacity(frontier.len());

    for _ in 0..passes {
        if frontier.is_empty() {
            break;
        }
        writes.clear();
        next_frontier.clear();

        for &idx in &frontier {
            let y = idx / w;
            let x = idx - y * w;
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);

            let (mut nr, mut ng, mut nb, mut ar) = (0u32, 0u32, 0u32, 0u32);
            let (mut or_r, mut or_g, mut or_b) = (0u32, 0u32, 0u32);
            let (mut cr, mut cg, mut cb) = (0u32, 0u32, 0u32);
            let mut cnt = 0u32;

            for ny in y0..=y1 {
                let row = ny * w;
                for nx in x0..=x1 {
                    let nidx = row + nx;
                    if mask[nidx] {
                        let o3 = nidx * 3;
                        nr += norm[o3] as u32;
                        ng += norm[o3 + 1] as u32;
                        nb += norm[o3 + 2] as u32;
                        ar += ao[o3] as u32;
                        or_r += orm[o3] as u32;
                        or_g += orm[o3 + 1] as u32;
                        or_b += orm[o3 + 2] as u32;
                        if let Some(ref alb) = albedo {
                            cr += alb[o3] as u32;
                            cg += alb[o3 + 1] as u32;
                            cb += alb[o3 + 2] as u32;
                        }
                        cnt += 1;
                    } else if !queued[nidx] {
                        queued[nidx] = true;
                        next_frontier.push(nidx);
                    }
                }
            }
            if cnt > 0 {
                writes.push(WritePix {
                    idx,
                    n: [(nr / cnt) as u8, (ng / cnt) as u8, (nb / cnt) as u8],
                    a: (ar / cnt) as u8,
                    o: [(or_r / cnt) as u8, (or_g / cnt) as u8, (or_b / cnt) as u8],
                    c: if albedo.is_some() {
                        [(cr / cnt) as u8, (cg / cnt) as u8, (cb / cnt) as u8]
                    } else {
                        [0, 0, 0]
                    },
                });
            }
        }

        for wp in &writes {
            let o3 = wp.idx * 3;
            norm[o3] = wp.n[0];
            norm[o3 + 1] = wp.n[1];
            norm[o3 + 2] = wp.n[2];
            ao[o3] = wp.a;
            ao[o3 + 1] = wp.a;
            ao[o3 + 2] = wp.a;
            orm[o3] = wp.o[0];
            orm[o3 + 1] = wp.o[1];
            orm[o3 + 2] = wp.o[2];
            if let Some(ref mut alb) = albedo {
                alb[o3] = wp.c[0];
                alb[o3 + 1] = wp.c[1];
                alb[o3 + 2] = wp.c[2];
            }
            mask[wp.idx] = true;
        }
        std::mem::swap(&mut frontier, &mut next_frontier);
    }
}

#[cfg(test)]
mod seam_tests {
    use super::*;

    #[test]
    fn a_shared_uv_at_a_right_angle_has_two_tangent_frames() {
        let verts = [
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];
        let faces = [[0, 1, 2], [0, 3, 1]];
        let uvs = [[Vec2::ZERO, Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)]; 2];
        let normals = baked_corner_normals(&verts, &faces);
        let frames = compute_seam_tangents(&verts, &faces, &uvs, &normals);
        assert!(normals[0][0].z > 0.99999 && normals[1][0].y > 0.99999);
        assert_ne!(
            seam_key(0, Vec2::ZERO, normals[0][0]),
            seam_key(0, Vec2::ZERO, normals[1][0])
        );
        assert!(frames[0][0].0.x > 0.99999 && frames[1][0].0.z > 0.99999);
    }
}
