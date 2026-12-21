//! Pure-Rust SQuadGen-inspired Simple-Quad Layout Engine (`quadrify()`):
//! - Loop-Simplicity & Base-Complex Layout Telemetry (`S_fl`, `S_el`, `S_l`, `N_c`, `N_I`, Scaled Jacobian).
//! - Direction-aligned loop growing + global augmenting-path & loop-shifting quad recovery (`retopo=false`).
//! - Analytic B-Rep / auto-detected quadric + 24-sweep 4-RoSy chart retopology, anisotropic CSG fan
//!   conditioning, crease-preserving all-quads subdivision, and Winslow elliptic fairing (`retopo=true`).

use crate::bvh::TriBvh;
use crate::math::{pca_axes, Vec2, Vec3};
use crate::mesh::{ortho_ref_dir, AnalyticSurface, Mesh, SurfaceRef};
use crate::parallel::fx_map;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

const NONE: usize = usize::MAX;

#[inline]
fn uv_dist_sq(a: Vec2, b: Vec2) -> f64 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    dx * dx + dy * dy
}

/// Configurable quality thresholds for triangle-to-quad pairing & field-aligned retopology.
#[derive(Debug, Clone, Copy)]
pub struct QuadOptions {
    /// Maximum dihedral normal deviation across the merged diagonal edge (degrees, default `30.0`).
    pub max_angle_deg: f64,
    /// Minimum allowed interior quad corner angle (degrees, default `25.0`).
    pub min_corner_deg: f64,
    /// Maximum allowed interior quad corner angle (degrees, default `155.0`).
    pub max_corner_deg: f64,
    /// When `true` and the mesh has UVs, never merge across a UV chart seam (default `true`).
    pub preserve_uvs: bool,
    /// When `true`, condition anisotropic CAD boolean fans, compute an analytic/4-RoSy cross-field,
    /// align edges, extract loop-coherent quads, and apply surface-projected Winslow fairing.
    pub retopo: bool,
    /// When `true`, guarantee a `100%` all-quad manifold output (applying crease-preserving
    /// midpoint quad subdivision only when residual triangles remain).
    pub all_quads: bool,
    /// Optional target output quad count budget (e.g. `quads=200` for a coarse OpenSubdiv cage or `quads=2000` for fine detail).
    pub target_quads: Option<usize>,
    /// Optional explicit target quad edge length in model units (`size=0.15`); overrides `target_quads` when both are set.
    pub quad_size: Option<f64>,
}

impl Default for QuadOptions {
    fn default() -> Self {
        Self {
            max_angle_deg: 30.0,
            min_corner_deg: 25.0,
            max_corner_deg: 155.0,
            preserve_uvs: true,
            retopo: false,
            all_quads: false,
            target_quads: None,
            quad_size: None,
        }
    }
}

impl QuadOptions {
    /// Resolve optional `(target_quads, quad_size)` into a target quad edge length `h_target`.
    pub fn resolve_target_quad_size(&self, surface_area: f64, diag: f64) -> Option<f64> {
        let d = diag.max(1e-6);
        if let Some(s) = self.quad_size.filter(|&s| s.is_finite() && s > 1e-7) {
            return Some(s.clamp(d / 160.0, d * 0.6));
        }
        if let Some(tq) = self.target_quads.filter(|&q| q >= 6) {
            if surface_area > 1e-12 {
                return Some((surface_area / (tq as f64)).sqrt().clamp(d / 160.0, d * 0.6));
            }
        }
        None
    }
}

/// A merged quadrilateral face derived from two adjacent manifold triangles.
#[derive(Debug, Clone)]
pub struct QuadFace {
    /// 4 vertex indices in consistent CCW winding order `[v0, v1, v2, v3]`.
    pub verts: [usize; 4],
    /// Source triangle indices `[t0, t1]` in `mesh.tris` that formed this quad.
    pub src_tris: [usize; 2],
    /// Source `(tri_idx, corner_in_tri)` for each of the 4 quad corners, enabling exact UV export.
    pub uv_corners: [(usize, u8); 4],
    /// Optional preserved material index (shared by both source triangles).
    pub mat: Option<u16>,
    /// Optional preserved part index (shared by both source triangles).
    pub part: Option<u16>,
}

/// Global loop-simplicity and base-complex metrics (Kong et al., SIGGRAPH 2026 — SQuadGen Sec. 4).
#[derive(Debug, Clone, Copy, Default)]
pub struct QuadLayoutMetrics {
    /// Area-weighted fraction `[0, 1]` of faces controlled by simple face-loops (`SI = 0`, `Ind <= 1`).
    pub face_loop_simplicity: f64,
    /// Area-weighted fraction `[0, 1]` of edges controlled by simple edge-loops (`SI = 0`, `Ind <= 1`).
    pub edge_loop_simplicity: f64,
    /// Overall loop simplicity `min(face_loop_simplicity, edge_loop_simplicity)` in `[0, 1]`.
    pub loop_simplicity: f64,
    /// Number of base-complex quad charts (`N_c`) partitioned by separatrices and sharp creases.
    pub chart_count: usize,
    /// Number of irregular vertices (`N_I`: interior valence != 4, boundary valence != 3, or tri-incident).
    pub irregular_verts: usize,
    /// Minimum per-quad Scaled Jacobian in `[-1, 1]`.
    pub scaled_jacobian_min: f64,
    /// Mean per-quad Scaled Jacobian in `[-1, 1]`.
    pub scaled_jacobian_mean: f64,
}

/// Result and topology quality telemetry of `quadrify_mesh` / `quadrify_retopo`.
#[derive(Debug, Clone)]
pub struct QuadReport {
    /// Merged convex quadrilateral faces.
    pub quads: Vec<QuadFace>,
    /// Residual unpaired triangle indices into `mesh.tris`.
    pub residual_tris: Vec<usize>,
    /// Total source triangle count (`2 * quads.len() + residual_tris.len()`).
    pub source_tris: usize,
    /// Fraction of source triangles merged into quads (`2 * quads / source_tris`, in `[0, 1]`).
    pub quad_tri_ratio: f64,
    /// Fraction of output polygonal faces that are quads (`quads / (quads + residual_tris)`).
    pub quad_face_ratio: f64,
    /// Mean corner angle deviation from `90°` across all quad corners (degrees).
    pub mean_angle_dev_deg: f64,
    /// Percentage (`0..100`) of quad corners outside `[30°, 150°]` (Kiln `AngOut%` metric).
    pub angle_outliers_pct: f64,
    /// Mean dihedral bend angle across merged internal diagonals (degrees).
    pub mean_dihedral_deg: f64,
    /// Non-manifold edge count on the resulting mixed quad/triangle mesh.
    pub non_manifold_edges: usize,
    /// SQuadGen face-loop simplicity `S_fl` in `[0, 1]`.
    pub face_loop_simplicity: f64,
    /// SQuadGen edge-loop simplicity `S_el` in `[0, 1]`.
    pub edge_loop_simplicity: f64,
    /// SQuadGen overall loop simplicity `S_l = min(S_fl, S_el)` in `[0, 1]`.
    pub loop_simplicity: f64,
    /// Base-complex chart count `N_c`.
    pub chart_count: usize,
    /// Irregular vertex count `N_I`.
    pub irregular_verts: usize,
    /// Minimum per-quad Scaled Jacobian in `[-1, 1]`.
    pub scaled_jacobian_min: f64,
    /// Mean per-quad Scaled Jacobian in `[-1, 1]`.
    pub scaled_jacobian_mean: f64,
}

impl QuadReport {
    /// Total polygonal faces (`quads.len() + residual_tris.len()`).
    #[inline]
    pub fn total_faces(&self) -> usize {
        self.quads.len() + self.residual_tris.len()
    }
}

#[derive(Debug, Clone)]
struct CandidateEdge {
    t0: usize,
    t1: usize,
    weight: f64,
    quad: QuadFace,
}

#[derive(Clone, Copy)]
struct HeapItem {
    score: f64,
    ei: usize,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.ei == other.ei
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.ei.cmp(&self.ei))
    }
}

/// Pair adjacent manifold triangles into a clean loop-aligned quad-dominant polygonal representation
/// while leaving `mesh.tris` untouched for downstream triangle-only engines (glTF, physics, BVH, baking).
pub fn quadrify_mesh(mesh: &Mesh, opts: QuadOptions) -> QuadReport {
    quadrify_mesh_with_field(mesh, opts, None, None)
}

/// SQuadGen-inspired Simple-Quad Retopology (`retopo=true` and/or `all_quads=true`):
/// 1. Uses exact `Mesh::surfaces` (from Sculta `.glb`) or auto-detects analytic planes & cylinders.
/// 2. Subdivides & regularizes anisotropic CSG boolean fan slivers while locking sharp feature edges
///    and projecting onto exact analytic quadrics / `TriBvh`.
/// 3. Diffuses a 24-sweep crease- & quadric-guided 4-RoSy cross-field (inducing concentric O-grid
///    quad loops around circular bores/bosses).
/// 4. Extracts loop-coherent quads via direction-aligned loop growing + global augmenting loop shifts,
///    applies crease-aware `all_quads` subdivision only when residual triangles remain, and runs
///    fold-guarded tangent Winslow elliptic fairing.
pub fn quadrify_retopo(mesh: &mut Mesh, opts: QuadOptions) -> QuadReport {
    if !opts.retopo && !opts.all_quads {
        let qr = quadrify_mesh(mesh, opts);
        mesh.source_quads = qr.quads.iter().map(|q| q.src_tris).collect();
        return qr;
    }
    if mesh.tris.len() < 2 {
        return quadrify_mesh(mesh, opts);
    }
    let part_ids = mesh.used_part_ids();
    if part_ids.len() > 1
        && mesh
            .tri_part
            .iter()
            .all(|&pi| (pi as usize) < mesh.part_names.len())
    {
        return quadrify_retopo_multipart(mesh, opts, &part_ids);
    }

    if mesh.has_uvs() && !has_nontrivial_uvs(mesh) {
        mesh.uvs.clear();
    }
    let mut saved_authored = Vec::new();
    if opts.retopo {
        saved_authored = std::mem::take(&mut mesh.source_quads);
        if mesh.has_parts() {
            isolate_shared_part_vertices(mesh);
        }
        if (!opts.preserve_uvs || !mesh.has_uvs()) && mesh.stats().boundary_edges > 0 {
            let prev_tris = mesh.tris.len();
            let diag = mesh.aabb().diagonal().max(1e-6);
            crate::repair::weld_ex(mesh, 1e-6 * diag, mesh.has_parts());
            mesh.source_quads.clear();
            if mesh.tris.len() != prev_tris {
                saved_authored.clear();
            }
        }
    }

    let init_stats = mesh.stats();
    let diag = mesh.aabb().diagonal().max(1e-6);
    let target_h = opts.resolve_target_quad_size(init_stats.surface_area, diag);

    let ref_bvh = TriBvh::build(mesh);
    let (mut surfs, mut tri_surfs) = infer_analytic_surfaces(mesh, opts.max_angle_deg);
    if !mesh.has_surfaces()
        && !surfs.is_empty()
        && tri_surfs.len() == mesh.tris.len()
        && init_stats.surface_area > 1e-14
    {
        let tagged_area: f64 = mesh
            .tris
            .iter()
            .enumerate()
            .filter(|(ti, _)| tri_surfs[*ti].is_some())
            .map(|(_, t)| {
                0.5 * (mesh.verts[t[1]] - mesh.verts[t[0]])
                    .cross(mesh.verts[t[2]] - mesh.verts[t[0]])
                    .len()
            })
            .sum();
        if tagged_area < 0.55 * init_stats.surface_area {
            surfs.clear();
            tri_surfs.clear();
        }
    }

    if opts.retopo && (!opts.preserve_uvs || !mesh.has_uvs()) {
        let has_curved_analytic = surfs
            .iter()
            .any(|s| !matches!(s, AnalyticSurface::Plane { .. }));
        let all_analytic_covered =
            !surfs.is_empty() && tri_surfs.len() == mesh.tris.len() && tri_surfs.iter().all(Option::is_some);
        let preserved_sweep = target_h.is_none()
            && !(has_curved_analytic && all_analytic_covered)
            && !saved_authored.is_empty()
            && try_preserve_authored_sweep_and_pave_planar_caps(
                mesh,
                &saved_authored,
                &surfs,
                &mut tri_surfs,
                opts.max_angle_deg,
            );
        let mut organic_paved = false;
        let paved = preserved_sweep
            || crate::pave::pave_holed_planar_caps(
                mesh,
                &surfs,
                &mut tri_surfs,
                opts.max_angle_deg,
                target_h,
            )
            || (!mesh.has_surfaces() && {
                organic_paved = crate::pave_organic::pave_organic_motorcycle_charts(
                    mesh,
                    &ref_bvh,
                    opts.max_angle_deg,
                    target_h,
                );
                organic_paved
            });
        if organic_paved {
            surfs.clear();
            tri_surfs.clear();
        }
        if !paved {
            if let Some(tq) = opts.target_quads.filter(|&q| q >= 6) {
                let target_tris = if opts.all_quads {
                    (tq / 2).max(16)
                } else {
                    (tq * 2).max(12)
                };
                if target_tris + 16 < mesh.tris.len() {
                    crate::repair::decimate_qem(mesh, target_tris);
                    tri_surfs.clear();
                }
            }
            let fan_target_h = target_h.map(|h| if opts.all_quads { h * 2.0 } else { h });
            condition_anisotropic_cad_fans(
                mesh,
                &ref_bvh,
                &surfs,
                &mut tri_surfs,
                opts.max_angle_deg,
                opts.all_quads,
                fan_target_h,
            );
        }
    }
    if !surfs.is_empty() && tri_surfs.len() == mesh.tris.len() {
        mesh.surfaces.clone_from(&surfs);
        mesh.tri_surface.clone_from(&tri_surfs);
    }

    let fully_paved =
        !mesh.source_quads.is_empty() && mesh.source_quads.len() * 2 == mesh.tris.len();

    let field = if opts.retopo && !fully_paved {
        let cf = compute_cross_field_guided(
            mesh,
            &surfs,
            &tri_surfs,
            opts.max_angle_deg,
            opts.preserve_uvs,
        );
        retopo_align_triangles(
            mesh,
            &ref_bvh,
            &surfs,
            &tri_surfs,
            &cf,
            opts.max_angle_deg,
            opts.preserve_uvs,
        );
        // Refresh patch surface assignments if edge flips adjusted triangle ownership
        if !mesh.has_surfaces() {
            let (s2, ts2) = infer_analytic_surfaces(mesh, opts.max_angle_deg);
            surfs = s2;
            tri_surfs = ts2;
        }
        Some(compute_cross_field_guided(
            mesh,
            &surfs,
            &tri_surfs,
            opts.max_angle_deg,
            opts.preserve_uvs,
        ))
    } else {
        None
    };

    let surf_hint = (!surfs.is_empty() && tri_surfs.len() == mesh.tris.len())
        .then_some((surfs.as_slice(), tri_surfs.as_slice()));
    let has_curved_analytic = surfs
        .iter()
        .any(|s| !matches!(s, AnalyticSurface::Plane { .. }));
    let mut qr = if fully_paved && !has_curved_analytic {
        let aq = authored_quads(mesh, opts.max_angle_deg);
        if aq.residual_tris.is_empty() && aq.non_manifold_edges == 0 {
            aq
        } else {
            quadrify_mesh_with_field(mesh, opts, field.as_deref(), surf_hint)
        }
    } else {
        quadrify_mesh_with_field(mesh, opts, field.as_deref(), surf_hint)
    };

    // Before resorting to 4x global `subdivide_to_all_quads`, try relaxing corner angle bounds
    // (`[1.5°, 178.5°]`) so steep CSG boolean cylinder-band seam quads pair cleanly into 0 residual tris!
    if opts.all_quads && !qr.residual_tris.is_empty() && qr.residual_tris.len() <= mesh.tris.len() / 6 {
        let mut relaxed = opts;
        relaxed.min_corner_deg = opts.min_corner_deg.min(1.5);
        relaxed.max_corner_deg = opts.max_corner_deg.max(178.5);
        let qr_rel = quadrify_mesh_with_field(mesh, relaxed, field.as_deref(), surf_hint);
        if qr_rel.residual_tris.is_empty() {
            qr = qr_rel;
        }
    }

    if opts.all_quads && !qr.residual_tris.is_empty() && (!qr.quads.is_empty() || !qr.residual_tris.is_empty()) {
        qr = subdivide_to_all_quads(mesh, &ref_bvh, &surfs, &mut tri_surfs, &qr, opts.max_angle_deg);
        if !surfs.is_empty() && tri_surfs.len() == mesh.tris.len() {
            mesh.surfaces.clone_from(&surfs);
            mesh.tri_surface.clone_from(&tri_surfs);
        }
    }

    if (opts.retopo || opts.all_quads) && !qr.quads.is_empty() {
        winslow_fair_quads(
            mesh,
            &ref_bvh,
            &surfs,
            &tri_surfs,
            &qr.quads,
            &qr.residual_tris,
            opts.max_angle_deg,
            opts.preserve_uvs,
        );
        qr = rebuild_quad_report(mesh, qr.quads, qr.residual_tris, opts.max_angle_deg);
    }

    mesh.source_quads = qr.quads.iter().map(|q| q.src_tris).collect();
    qr
}

/// Run `quadrify_retopo` independently on each rigid part (`mesh.tri_part`) so separate parts
/// calibrate local feature scales independently and one part's fallback never triggers `4x` global
/// `subdivide_to_all_quads` across sibling parts in an assembly.
fn quadrify_retopo_multipart(mesh: &mut Mesh, opts: QuadOptions, part_ids: &[u16]) -> QuadReport {
    let had_colors = mesh.has_colors();
    let had_mats = mesh.has_materials();

    let mut sub_entries: Vec<(u16, Mesh, f64)> = Vec::with_capacity(part_ids.len());
    let mut total_area = 0.0_f64;
    for &pid in part_ids {
        let sub = mesh.extract_part_mesh(pid);
        let area = sub.stats().surface_area.max(0.0);
        total_area += area;
        sub_entries.push((pid, sub, area));
    }

    let mut all_verts = Vec::with_capacity(mesh.verts.len());
    let mut all_colors = if had_colors {
        Vec::with_capacity(mesh.verts.len())
    } else {
        Vec::new()
    };
    let mut all_tris = Vec::with_capacity(mesh.tris.len());
    let mut all_uvs = Vec::new();
    let mut keep_uvs = true;
    let mut all_tri_mat = if had_mats {
        Vec::with_capacity(mesh.tris.len())
    } else {
        Vec::new()
    };
    let mut all_tri_part = Vec::with_capacity(mesh.tris.len());
    let mut all_surfaces = Vec::new();
    let mut all_tri_surface = Vec::with_capacity(mesh.tris.len());
    let mut all_source_quads = Vec::new();
    let mut all_quads = Vec::new();
    let mut all_residual = Vec::new();

    for (pid, mut sub, area) in sub_entries {
        if sub.tris.is_empty() {
            continue;
        }
        let mut sub_opts = opts;
        if opts.quad_size.is_none() {
            if let Some(tq) = opts.target_quads.filter(|&q| q >= 6) {
                if total_area > 1e-12 {
                    let share = ((tq as f64) * (area / total_area)).round().max(6.0) as usize;
                    sub_opts.target_quads = Some(share);
                }
            }
        }

        let sub_qr = quadrify_retopo(&mut sub, sub_opts);
        let v_off = all_verts.len();
        let t_off = all_tris.len();

        all_verts.extend_from_slice(&sub.verts);
        if had_colors {
            if sub.has_colors() {
                all_colors.extend_from_slice(&sub.colors);
            } else {
                all_colors.resize(all_verts.len(), [1.0, 1.0, 1.0, 1.0]);
            }
        }
        for &[a, b, c] in &sub.tris {
            all_tris.push([a + v_off, b + v_off, c + v_off]);
        }
        if keep_uvs && sub.has_uvs() {
            all_uvs.extend_from_slice(&sub.uvs);
        } else {
            keep_uvs = false;
            all_uvs.clear();
        }
        if had_mats {
            if sub.has_materials() {
                all_tri_mat.extend_from_slice(&sub.tri_mat);
            } else {
                all_tri_mat.resize(all_tris.len(), 0);
            }
        }
        all_tri_part.resize(all_tris.len(), pid);

        if sub.has_surfaces() && all_surfaces.len() + sub.surfaces.len() <= u16::MAX as usize {
            let s_off = all_surfaces.len() as u16;
            all_surfaces.extend_from_slice(&sub.surfaces);
            for &sr_opt in &sub.tri_surface {
                all_tri_surface.push(sr_opt.map(|sr| SurfaceRef::new(sr.id + s_off, sr.same_sense)));
            }
        } else {
            all_tri_surface.resize(all_tris.len(), None);
        }

        for mut q in sub_qr.quads {
            for v in &mut q.verts {
                *v += v_off;
            }
            q.src_tris[0] += t_off;
            q.src_tris[1] += t_off;
            for (ti, _) in &mut q.uv_corners {
                *ti += t_off;
            }
            q.part = Some(pid);
            all_source_quads.push(q.src_tris);
            all_quads.push(q);
        }
        for rt in sub_qr.residual_tris {
            all_residual.push(rt + t_off);
        }
    }

    if all_surfaces.is_empty() {
        all_tri_surface.clear();
    }
    if !keep_uvs || all_uvs.len() != all_tris.len() {
        all_uvs.clear();
    }

    mesh.verts = all_verts;
    mesh.tris = all_tris;
    mesh.uvs = all_uvs;
    mesh.colors = all_colors;
    mesh.tri_mat = all_tri_mat;
    mesh.tri_part = all_tri_part;
    mesh.surfaces = all_surfaces;
    mesh.tri_surface = all_tri_surface;
    mesh.source_quads = all_source_quads;

    rebuild_quad_report(mesh, all_quads, all_residual, opts.max_angle_deg)
}

/// Preserve high-simplicity (`S_l >= 0.95`) structured `(u, v)` quad mantles on imported sweeps,
/// lofts, sheets, and freeform revolves while paving any residual `H == 0` planar end-caps with
/// O-grid / Coons quads (so 3D Bezier/NURBS tubes, sweeps, and lofts reach `100%` quads & `S_l ~ 1.0`).
fn try_preserve_authored_sweep_and_pave_planar_caps(
    mesh: &mut Mesh,
    saved_authored: &[[usize; 2]],
    surfs: &[AnalyticSurface],
    tri_surfs: &mut Vec<Option<SurfaceRef>>,
    crease_deg: f64,
) -> bool {
    if saved_authored.is_empty() || mesh.tris.len() < 8 {
        return false;
    }
    mesh.source_quads = saved_authored.to_vec();
    let aq = authored_quads(mesh, crease_deg);
    let mantle_lm = compute_quad_layout_metrics(mesh, &aq.quads, &[], crease_deg);
    if aq.non_manifold_edges > 0
        || aq.quads.len() < 4
        || aq.quad_tri_ratio < 0.55
        || mantle_lm.loop_simplicity < 0.95
    {
        mesh.source_quads.clear();
        return false;
    }
    if aq.residual_tris.is_empty() {
        return true;
    }
    if aq.residual_tris.len() > 256 {
        mesh.source_quads.clear();
        return false;
    }

    // Group residual triangles into edge-connected planar end-cap patches
    let mut is_res = vec![false; mesh.tris.len()];
    for &ti in &aq.residual_tris {
        is_res[ti] = true;
    }
    let mut edge_owner = fx_map::<u64, usize>(aq.residual_tris.len() * 2);
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); mesh.tris.len()];
    for &ti in &aq.residual_tris {
        let t = mesh.tris[ti];
        for k in 0..3 {
            let ek = edge_key_u64(t[k], t[(k + 1) % 3]);
            if let Some(&other) = edge_owner.get(&ek) {
                if other != ti
                    && (!mesh.has_parts() || mesh.tri_part[other] == mesh.tri_part[ti])
                    && (!mesh.has_materials() || mesh.tri_mat[other] == mesh.tri_mat[ti])
                {
                    adj[ti].push(other);
                    adj[other].push(ti);
                }
            } else {
                edge_owner.insert(ek, ti);
            }
        }
    }
    let mut seen = vec![false; mesh.tris.len()];
    let mut cap_comps: Vec<Vec<usize>> = Vec::new();
    let mut q = VecDeque::new();
    for &start in &aq.residual_tris {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        q.push_back(start);
        let mut comp = Vec::new();
        while let Some(cur) = q.pop_front() {
            comp.push(cur);
            for &nb in &adj[cur] {
                if is_res[nb] && !seen[nb] {
                    seen[nb] = true;
                    q.push_back(nb);
                }
            }
        }
        if comp.len() < 2 {
            mesh.source_quads.clear();
            return false;
        }
        cap_comps.push(comp);
    }

    let has_mats = mesh.has_materials();
    let has_parts = mesh.has_parts();
    let has_colors = mesh.has_colors();
    let has_ts = tri_surfs.len() == mesh.tris.len();
    let mut work_ts: Vec<Option<SurfaceRef>> = if has_ts {
        tri_surfs.clone()
    } else {
        vec![None; mesh.tris.len()]
    };
    let v_cp = mesh.verts.len();
    let mut new_tris: Vec<[usize; 3]> = Vec::with_capacity(mesh.tris.len() + 64);
    let mut new_mats: Vec<u16> = if has_mats {
        Vec::with_capacity(mesh.tris.len() + 64)
    } else {
        Vec::new()
    };
    let mut new_parts: Vec<u16> = if has_parts {
        Vec::with_capacity(mesh.tris.len() + 64)
    } else {
        Vec::new()
    };
    let mut new_ts: Vec<Option<SurfaceRef>> = Vec::with_capacity(mesh.tris.len() + 64);
    let mut new_sq: Vec<[usize; 2]> = Vec::with_capacity(aq.quads.len() + 32);

    // Copy all authored mantle quads first
    for qf in &aq.quads {
        let [i0, i1] = qf.src_tris;
        let b0 = new_tris.len();
        new_tris.push(mesh.tris[i0]);
        new_tris.push(mesh.tris[i1]);
        if has_mats {
            new_mats.push(mesh.tri_mat[i0]);
            new_mats.push(mesh.tri_mat[i1]);
        }
        if has_parts {
            new_parts.push(mesh.tri_part[i0]);
            new_parts.push(mesh.tri_part[i1]);
        }
        new_ts.push(work_ts[i0]);
        new_ts.push(work_ts[i1]);
        new_sq.push([b0, b0 + 1]);
    }

    let empty_chains = fx_map::<u64, Vec<usize>>(0);
    for comp in &cap_comps {
        if !crate::pave::try_grid_rectangular_wall(
            mesh,
            surfs,
            &work_ts,
            comp,
            None,
            &empty_chains,
            has_mats,
            has_parts,
            has_colors,
            &mut new_tris,
            &mut new_mats,
            &mut new_parts,
            &mut new_ts,
            &mut new_sq,
        ) {
            mesh.verts.truncate(v_cp);
            if has_colors {
                mesh.colors.truncate(v_cp);
            }
            mesh.source_quads.clear();
            return false;
        }
    }

    if new_sq.len() * 2 != new_tris.len() {
        mesh.verts.truncate(v_cp);
        if has_colors {
            mesh.colors.truncate(v_cp);
        }
        mesh.source_quads.clear();
        return false;
    }

    // Compact any unused interior cap vertices and commit transactionally
    let mut used = vec![false; mesh.verts.len()];
    for t in &new_tris {
        used[t[0]] = true;
        used[t[1]] = true;
        used[t[2]] = true;
    }
    let mut cand_verts = mesh.verts.clone();
    let mut cand_colors = mesh.colors.clone();
    if used.iter().any(|&u| !u) {
        let mut remap = vec![NONE; cand_verts.len()];
        let mut cv = Vec::with_capacity(cand_verts.len());
        let mut cc = if has_colors {
            Vec::with_capacity(cand_colors.len())
        } else {
            Vec::new()
        };
        for (vi, &u) in used.iter().enumerate() {
            if u {
                remap[vi] = cv.len();
                cv.push(cand_verts[vi]);
                if has_colors {
                    cc.push(cand_colors[vi]);
                }
            }
        }
        for t in &mut new_tris {
            t[0] = remap[t[0]];
            t[1] = remap[t[1]];
            t[2] = remap[t[2]];
        }
        cand_verts = cv;
        cand_colors = cc;
    }

    let orig_st = mesh.stats();
    let mut cand = Mesh::new(&mesh.name);
    cand.verts = cand_verts;
    cand.tris = new_tris;
    let cand_st = cand.stats();
    if cand_st.non_manifold_edges > 0
        || cand_st.winding_conflicts > 0
        || cand_st.boundary_edges != orig_st.boundary_edges
    {
        mesh.verts.truncate(v_cp);
        if has_colors {
            mesh.colors.truncate(v_cp);
        }
        mesh.source_quads.clear();
        return false;
    }

    mesh.verts = cand.verts;
    mesh.tris = cand.tris;
    mesh.uvs.clear();
    if has_colors {
        mesh.colors = cand_colors;
    }
    if has_mats {
        mesh.tri_mat = new_mats;
    }
    if has_parts {
        mesh.tri_part = new_parts;
    }
    if has_ts || !surfs.is_empty() {
        *tri_surfs = new_ts;
        mesh.tri_surface.clone_from(tri_surfs);
    } else {
        work_ts.clear();
    }
    mesh.source_quads = new_sq;
    true
}

/// Ensure distinct rigid sub-parts (`mesh.tri_part`) never share vertex indices before retopology,
/// keeping every part's manifold shell 100% independent during edge splitting, paving, and fairing.
fn isolate_shared_part_vertices(mesh: &mut Mesh) {
    if !mesh.has_parts() || mesh.tris.is_empty() {
        return;
    }
    let has_colors = mesh.has_colors();
    let mut owner: Vec<u16> = vec![u16::MAX; mesh.verts.len()];
    let mut remap: std::collections::HashMap<(usize, u16), usize> = std::collections::HashMap::new();
    for (ti, tri) in mesh.tris.iter_mut().enumerate() {
        let pid = mesh.tri_part[ti];
        for vi_slot in tri.iter_mut() {
            let vi = *vi_slot;
            if owner[vi] == u16::MAX {
                owner[vi] = pid;
            } else if owner[vi] != pid {
                let dup = *remap.entry((vi, pid)).or_insert_with(|| {
                    let id = mesh.verts.len();
                    let pos = mesh.verts[vi];
                    mesh.verts.push(pos);
                    if has_colors {
                        let col = mesh.colors[vi];
                        mesh.colors.push(col);
                    }
                    id
                });
                *vi_slot = dup;
            }
        }
    }
}

/// Recover authored quad pairs without re-pairing triangles at creases or
/// discarding concave corners. A missing side stays a residual triangle.
pub fn authored_quads(mesh: &Mesh, angle: f64) -> QuadReport {
    let mut taken = vec![false; mesh.tris.len()];
    let mut quads = Vec::with_capacity(mesh.source_quads.len());
    for &[i, j] in &mesh.source_quads {
        if i == j || i >= taken.len() || j >= taken.len() || taken[i] || taken[j] {
            continue;
        }
        let a = mesh.tris[i];
        let b = mesh.tris[j];
        let Some(c) = (0..3).find(|&k| !b.contains(&a[k])) else { continue };
        let Some(d) = (0..3).find(|&k| !a.contains(&b[k])) else { continue };
        let start = (c + 2) % 3;
        let end = (c + 1) % 3;
        if a[start] != b[(d+1)%3] || a[end] != b[(d+2)%3]
            || mesh.tri_mat.get(i) != mesh.tri_mat.get(j)
            || mesh.tri_part.get(i) != mesh.tri_part.get(j)
        {
            continue;
        }
        quads.push(QuadFace {
            verts: [a[start], a[c], a[end], b[d]],
            src_tris: [i, j],
            uv_corners: [(i, start as u8), (i, c as u8), (i, end as u8), (j, d as u8)],
            mat: mesh.tri_mat.get(i).copied(),
            part: mesh.tri_part.get(i).copied(),
        });
        taken[i] = true;
        taken[j] = true;
    }
    let residual = (0..taken.len()).filter(|&i| !taken[i]).collect();
    rebuild_quad_report(mesh, quads, residual, angle)
}

fn empty_quad_report(mesh: &Mesh) -> QuadReport {
    let f_cnt = mesh.tris.len();
    let residual: Vec<usize> = (0..f_cnt).collect();
    let nm = count_polygon_non_manifold(&[], &residual, &mesh.tris);
    let lm = compute_quad_layout_metrics(mesh, &[], &residual, 30.0);
    QuadReport {
        quads: Vec::new(),
        residual_tris: residual,
        source_tris: f_cnt,
        quad_tri_ratio: 0.0,
        quad_face_ratio: 0.0,
        mean_angle_dev_deg: 0.0,
        angle_outliers_pct: 0.0,
        mean_dihedral_deg: 0.0,
        non_manifold_edges: nm,
        face_loop_simplicity: lm.face_loop_simplicity,
        edge_loop_simplicity: lm.edge_loop_simplicity,
        loop_simplicity: lm.loop_simplicity,
        chart_count: lm.chart_count,
        irregular_verts: lm.irregular_verts,
        scaled_jacobian_min: lm.scaled_jacobian_min,
        scaled_jacobian_mean: lm.scaled_jacobian_mean,
    }
}

pub(crate) fn rebuild_quad_report(
    mesh: &Mesh,
    quads: Vec<QuadFace>,
    residual_tris: Vec<usize>,
    crease_deg: f64,
) -> QuadReport {
    let f_cnt = mesh.tris.len();
    let q_cnt = quads.len();
    let mut angle_dev_sum = 0.0_f64;
    let mut angle_outliers = 0usize;
    let mut dih_sum = 0.0_f64;

    for q in &quads {
        let pts = [
            mesh.verts[q.verts[0]],
            mesh.verts[q.verts[1]],
            mesh.verts[q.verts[2]],
            mesh.verts[q.verts[3]],
        ];
        for k in 0..4 {
            let u = pts[(k + 1) & 3] - pts[k];
            let v = pts[(k + 3) & 3] - pts[k];
            let lu = u.len();
            let lv = v.len();
            if lu > 1e-12 && lv > 1e-12 {
                let ang = (u.dot(v) / (lu * lv)).clamp(-1.0, 1.0).acos().to_degrees();
                angle_dev_sum += (ang - 90.0).abs();
                if ang < 30.0 || ang > 150.0 {
                    angle_outliers += 1;
                }
            }
        }
        if q.src_tris[0] < f_cnt && q.src_tris[1] < f_cnt {
            let n0 = tri_unit_normal(&mesh.verts, mesh.tris[q.src_tris[0]]);
            let n1 = tri_unit_normal(&mesh.verts, mesh.tris[q.src_tris[1]]);
            dih_sum += n0.dot(n1).clamp(-1.0, 1.0).acos().to_degrees();
        }
    }

    let total_faces = q_cnt + residual_tris.len();
    let nm = count_polygon_non_manifold(&quads, &residual_tris, &mesh.tris);
    let lm = compute_quad_layout_metrics(mesh, &quads, &residual_tris, crease_deg);

    QuadReport {
        quads,
        residual_tris,
        source_tris: f_cnt,
        quad_tri_ratio: if f_cnt > 0 {
            (2 * q_cnt) as f64 / f_cnt as f64
        } else {
            0.0
        },
        quad_face_ratio: if total_faces > 0 {
            q_cnt as f64 / total_faces as f64
        } else {
            0.0
        },
        mean_angle_dev_deg: if q_cnt > 0 {
            angle_dev_sum / (4 * q_cnt) as f64
        } else {
            0.0
        },
        angle_outliers_pct: if q_cnt > 0 {
            100.0 * angle_outliers as f64 / (4 * q_cnt) as f64
        } else {
            0.0
        },
        mean_dihedral_deg: if q_cnt > 0 {
            dih_sum / q_cnt as f64
        } else {
            0.0
        },
        non_manifold_edges: nm,
        face_loop_simplicity: lm.face_loop_simplicity,
        edge_loop_simplicity: lm.edge_loop_simplicity,
        loop_simplicity: lm.loop_simplicity,
        chart_count: lm.chart_count,
        irregular_verts: lm.irregular_verts,
        scaled_jacobian_min: lm.scaled_jacobian_min,
        scaled_jacobian_mean: lm.scaled_jacobian_mean,
    }
}

fn surfaces_compatible(
    surfs: &[AnalyticSurface],
    s0: Option<SurfaceRef>,
    s1: Option<SurfaceRef>,
) -> bool {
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
                    na.dot(nb) >= 0.999 && (*o1 - *o0).dot(na).abs() <= 1e-4
                }
                _ => false,
            }
        }
        (None, None) => true,
        _ => false,
    }
}

fn quadrify_mesh_with_field(
    mesh: &Mesh,
    opts: QuadOptions,
    cross_field: Option<&[(Vec3, Vec3)]>,
    surf_hint: Option<(&[AnalyticSurface], &[Option<SurfaceRef>])>,
) -> QuadReport {
    let f_cnt = mesh.tris.len();
    if f_cnt < 2 {
        return empty_quad_report(mesh);
    }

    let max_angle_deg = opts.max_angle_deg.clamp(0.1, 89.0);
    let min_corner_deg = opts.min_corner_deg.clamp(1.0, 89.0);
    let max_corner_deg = opts.max_corner_deg.clamp(91.0, 179.0);
    let has_uvs = opts.preserve_uvs && mesh.has_uvs();
    let has_mats = mesh.has_materials();
    let has_parts = mesh.has_parts();

    let active_surfs = surf_hint.or_else(|| {
        mesh.has_surfaces()
            .then_some((mesh.surfaces.as_slice(), mesh.tri_surface.as_slice()))
    });

    let mut authored_pairs: Vec<u64> = Vec::new();
    if !mesh.source_quads.is_empty() {
        authored_pairs.reserve(mesh.source_quads.len());
        for &[a, b] in &mesh.source_quads {
            if a < f_cnt && b < f_cnt && a != b {
                authored_pairs.push(edge_key_u64(a, b));
            }
        }
        authored_pairs.sort_unstable();
        authored_pairs.dedup();
    }

    // Step 1: Flat-sort half-edges to find all manifold interior edges with zero HashMap overhead.
    let mut half_edges: Vec<(u64, u32)> = Vec::with_capacity(f_cnt * 3);
    for (ti, &t) in mesh.tris.iter().enumerate() {
        let ti32 = ti as u32;
        for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            if u == v {
                continue;
            }
            let (lo, hi, fwd) = if u < v {
                (u as u64, v as u64, 0u32)
            } else {
                (v as u64, u as u64, 1u32 << 31)
            };
            half_edges.push(((lo << 32) | hi, ti32 | fwd));
        }
    }
    half_edges.sort_unstable_by_key(|&(k, _)| k);

    // Build per-undirected-mesh-edge -> incident triangle lookup for fast SQuadGen loop growing
    let mut edge_to_tris = fx_map::<u64, (usize, usize)>(f_cnt * 2);

    // Step 2: Score every geometrically valid candidate triangle pair.
    let mut candidates: Vec<CandidateEdge> = Vec::new();
    let mut i = 0usize;
    while i < half_edges.len() {
        let key = half_edges[i].0;
        let mut j = i + 1;
        while j < half_edges.len() && half_edges[j].0 == key {
            j += 1;
        }
        if j - i == 2 {
            let d0 = half_edges[i].1;
            let d1 = half_edges[i + 1].1;
            let fwd0 = d0 >> 31;
            let fwd1 = d1 >> 31;
            if fwd0 != fwd1 {
                let t0 = (d0 & 0x7FFF_FFFF) as usize;
                let t1 = (d1 & 0x7FFF_FFFF) as usize;
                edge_to_tris.insert(key, (t0, t1));
                let surf_ok = match active_surfs {
                    Some((surfs, ts)) => surfaces_compatible(surfs, ts[t0], ts[t1]),
                    None => true,
                };
                if t0 != t1
                    && surf_ok
                    && (!has_mats || mesh.tri_mat[t0] == mesh.tri_mat[t1])
                    && (!has_parts || mesh.tri_part[t0] == mesh.tri_part[t1])
                {
                    let u = (key >> 32) as usize;
                    let v = (key & 0xFFFF_FFFF) as usize;
                    let is_authored = !authored_pairs.is_empty()
                        && authored_pairs.binary_search(&edge_key_u64(t0, t1)).is_ok();
                    let (eff_max_ang, eff_min_cor, eff_max_cor) = if is_authored {
                        (
                            max_angle_deg.max(125.0),
                            min_corner_deg.min(0.5),
                            max_corner_deg.max(179.5),
                        )
                    } else {
                        (max_angle_deg, min_corner_deg, max_corner_deg)
                    };
                    if let Some(mut cand) = evaluate_candidate(
                        mesh,
                        t0,
                        t1,
                        u,
                        v,
                        eff_max_ang,
                        eff_min_cor,
                        eff_max_cor,
                        has_uvs,
                        has_mats,
                        has_parts,
                        cross_field,
                    ) {
                        if is_authored {
                            cand.weight += 12.0;
                        }
                        candidates.push(cand);
                    }
                }
            }
        }
        i = j;
    }

    if candidates.is_empty() {
        return empty_quad_report(mesh);
    }

    // Step 3: Build compact fixed-capacity dual graph (every triangle has degree <= 3!).
    let mut adj: Vec<[(usize, usize); 3]> = vec![[(NONE, NONE); 3]; f_cnt];
    let mut deg: Vec<u8> = vec![0; f_cnt];
    for (ei, c) in candidates.iter().enumerate() {
        let d0 = deg[c.t0] as usize;
        let d1 = deg[c.t1] as usize;
        if d0 < 3 && d1 < 3 {
            adj[c.t0][d0] = (c.t1, ei);
            deg[c.t0] += 1;
            adj[c.t1][d1] = (c.t0, ei);
            deg[c.t1] += 1;
        }
    }

    let mut partner: Vec<usize> = vec![NONE; f_cnt];
    let mut partner_edge: Vec<usize> = vec![NONE; f_cnt];
    let mut newly_matched_edges: Vec<usize> = Vec::new();

    // Step 4.0: Pre-match disjoint authored/paved `source_quads` (`weight >= 10.0`) so leaf neighbors never steal half of a quad!
    let mut active_deg: Vec<u8> = deg.clone();
    for (ei, c) in candidates.iter().enumerate() {
        if c.weight >= 10.0 && partner[c.t0] == NONE && partner[c.t1] == NONE {
            match_pair(c.t0, c.t1, ei, &mut partner, &mut partner_edge);
            newly_matched_edges.push(ei);
            for &m_tri in &[c.t0, c.t1] {
                active_deg[m_tri] = 0;
                for &(nb, _) in adj[m_tri].iter().take(deg[m_tri] as usize) {
                    if partner[nb] == NONE && active_deg[nb] > 0 {
                        active_deg[nb] -= 1;
                    }
                }
            }
        }
    }

    // Step 4a: Leaf-priority matching (degree-1 leaves in the dual graph).
    let mut leaf_queue: Vec<usize> = (0..f_cnt)
        .filter(|&t| partner[t] == NONE && active_deg[t] == 1)
        .collect();
    leaf_queue.sort_by(|&a, &b| {
        let wa = first_edge_weight(a, &adj, &deg, &candidates);
        let wb = first_edge_weight(b, &adj, &deg, &candidates);
        wb.total_cmp(&wa)
    });
    let mut q_head = 0usize;
    while q_head < leaf_queue.len() {
        let u = leaf_queue[q_head];
        q_head += 1;
        if partner[u] != NONE || active_deg[u] != 1 {
            continue;
        }
        let mut best_v = NONE;
        let mut best_ei = NONE;
        for k in 0..deg[u] as usize {
            let (v, ei) = adj[u][k];
            if partner[v] == NONE {
                best_v = v;
                best_ei = ei;
                break;
            }
        }
        if best_v == NONE {
            continue;
        }
        let mut chosen_u = u;
        let mut chosen_ei = best_ei;
        let mut chosen_w = candidates[best_ei].weight;
        for k in 0..deg[best_v] as usize {
            let (w, ei) = adj[best_v][k];
            if w != u
                && partner[w] == NONE
                && active_deg[w] == 1
                && candidates[ei].weight > chosen_w
            {
                chosen_u = w;
                chosen_ei = ei;
                chosen_w = candidates[ei].weight;
            }
        }
        match_pair(chosen_u, best_v, chosen_ei, &mut partner, &mut partner_edge);
        newly_matched_edges.push(chosen_ei);
        for &matched in &[chosen_u, best_v] {
            for k in 0..deg[matched] as usize {
                let nb = adj[matched][k].0;
                if partner[nb] == NONE && active_deg[nb] > 0 {
                    active_deg[nb] -= 1;
                    if active_deg[nb] == 1 {
                        leaf_queue.push(nb);
                    }
                }
            }
        }
    }

    // Step 4b: SQuadGen Sec. 7.1 Direction-Aligned Loop Growing!
    // Propagates quad pairings along face-loops from rectangular seeds by rewarding neighbor
    // candidate quads whose lateral edges align smoothly with the parent quad's edge flow.
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by(|&a, &b| {
        candidates[b]
            .weight
            .total_cmp(&candidates[a].weight)
            .then_with(|| a.cmp(&b))
    });

    let mut front: BinaryHeap<HeapItem> = BinaryHeap::new();
    let enqueue_loop_neighbors = |parent_ei: usize,
                                  front: &mut BinaryHeap<HeapItem>,
                                  partner: &[usize],
                                  adj: &[[(usize, usize); 3]],
                                  deg: &[u8],
                                  cands: &[CandidateEdge],
                                  edge_to_tris: &std::collections::HashMap<
                                      u64,
                                      (usize, usize),
                                      _,
                                  >| {
        let pq = &cands[parent_ei].quad;
        let pv = pq.verts;
        let [pt0, pt1] = pq.src_tris;
        for side in 0..4 {
            let u = pv[side];
            let v = pv[(side + 1) & 3];
            let prev_u = pv[(side + 3) & 3];
            let next_v = pv[(side + 2) & 3];
            let Some(&(ta, tb)) = edge_to_tris.get(&edge_key_u64(u, v)) else {
                continue;
            };
            let t_nb = if ta != pt0 && ta != pt1 {
                ta
            } else if tb != pt0 && tb != pt1 {
                tb
            } else {
                continue;
            };
            if partner[t_nb] != NONE {
                continue;
            }
            // Parent flow vectors arriving at shared edge (u, v): prev_u -> u and next_v -> v
            let d_in_u = (mesh.verts[u] - mesh.verts[prev_u]).norm();
            let d_in_v = (mesh.verts[v] - mesh.verts[next_v]).norm();

            for &(t_other, cand_ei) in adj[t_nb].iter().take(deg[t_nb] as usize) {
                if partner[t_other] != NONE {
                    continue;
                }
                let cq = &cands[cand_ei].quad.verts;
                if let Some(align) = quad_flow_alignment(&mesh.verts, cq, u, v, d_in_u, d_in_v) {
                    front.push(HeapItem {
                        score: cands[cand_ei].weight + 1.85 * align,
                        ei: cand_ei,
                    });
                }
            }
        }
    };

    for &ei in &newly_matched_edges {
        enqueue_loop_neighbors(
            ei,
            &mut front,
            &partner,
            &adj,
            &deg,
            &candidates,
            &edge_to_tris,
        );
    }

    let mut seed_cursor = 0usize;
    loop {
        while let Some(item) = front.pop() {
            let c = &candidates[item.ei];
            if partner[c.t0] == NONE && partner[c.t1] == NONE {
                match_pair(c.t0, c.t1, item.ei, &mut partner, &mut partner_edge);
                enqueue_loop_neighbors(
                    item.ei,
                    &mut front,
                    &partner,
                    &adj,
                    &deg,
                    &candidates,
                    &edge_to_tris,
                );
            }
        }
        while seed_cursor < order.len() {
            let ei = order[seed_cursor];
            seed_cursor += 1;
            let c = &candidates[ei];
            if partner[c.t0] == NONE && partner[c.t1] == NONE {
                match_pair(c.t0, c.t1, ei, &mut partner, &mut partner_edge);
                enqueue_loop_neighbors(
                    ei,
                    &mut front,
                    &partner,
                    &adj,
                    &deg,
                    &candidates,
                    &edge_to_tris,
                );
                break;
            }
        }
        if front.is_empty() && seed_cursor >= order.len() {
            break;
        }
    }

    // Step 5a: Global BFS alternating-path loop shifting (SQuadGen Sec. 7.1, Fig. 13b) —
    // cancels pairs of dangling triangles separated by arbitrary-length quad strips!
    augment_unmatched_global(&adj, &deg, &mut partner, &mut partner_edge);

    // Step 5b: Local alternating-path & loop-aligned 4-cycle weight refinement.
    optimize_matching(
        &mesh.verts,
        &adj,
        &deg,
        &candidates,
        &edge_to_tris,
        &mut partner,
        &mut partner_edge,
    );

    // Step 6: Assemble deterministic `QuadReport` + exact SQuadGen loop-simplicity metrics.
    let mut quads: Vec<QuadFace> = Vec::with_capacity(f_cnt / 2);
    let mut residual_tris: Vec<usize> = Vec::new();
    for t in 0..f_cnt {
        let p = partner[t];
        if p == NONE {
            residual_tris.push(t);
        } else if t < p {
            quads.push(candidates[partner_edge[t]].quad.clone());
        }
    }

    rebuild_quad_report(mesh, quads, residual_tris, max_angle_deg)
}

/// Measure flow alignment in `[-1, 1]` when candidate quad `cq` meets a parent quad across shared
/// edge `(u, v)` whose incoming lateral directions at `u` and `v` are `d_in_u` and `d_in_v`.
#[inline]
fn quad_flow_alignment(
    verts: &[Vec3],
    cq: &[usize; 4],
    u: usize,
    v: usize,
    d_in_u: Vec3,
    d_in_v: Vec3,
) -> Option<f64> {
    for k in 0..4 {
        let a = cq[k];
        let b = cq[(k + 1) & 3];
        if a == u && b == v {
            // In CCW order, candidate quad has edge u -> v? Wait: if parent had u -> v,
            // consistently wound neighbor quad has v -> u! Check both orientations cleanly:
            let other_u = cq[(k + 3) & 3];
            let other_v = cq[(k + 2) & 3];
            let d_out_u = (verts[other_u] - verts[u]).norm();
            let d_out_v = (verts[other_v] - verts[v]).norm();
            return Some(0.5 * (d_in_u.dot(d_out_u) + d_in_v.dot(d_out_v)));
        }
        if a == v && b == u {
            let other_v = cq[(k + 3) & 3];
            let other_u = cq[(k + 2) & 3];
            let d_out_u = (verts[other_u] - verts[u]).norm();
            let d_out_v = (verts[other_v] - verts[v]).norm();
            return Some(0.5 * (d_in_u.dot(d_out_u) + d_in_v.dot(d_out_v)));
        }
    }
    None
}

/// Global shortest alternating-path search across the degree-<=3 dual graph to eliminate residual
/// unmatched triangle pairs separated by long quad face-loops (SQuadGen loop shifting).
/// Note: general non-bipartite graphs can have odd blossoms, so we use bounded-state BFS/DFS over
/// unmatched->matched transitions without incorrect bipartite-only visited pruning on odd cycles,
/// plus fast component-wide tree BFS first (which finds 99% of strip shifts in O(F) time).
fn augment_unmatched_global(
    adj: &[[(usize, usize); 3]],
    deg: &[u8],
    partner: &mut [usize],
    partner_edge: &mut [usize],
) {
    let n = partner.len();
    let mut prev_u = vec![NONE; n];
    let mut via_edge = vec![NONE; n];
    let mut seen_stamp = vec![0u32; n];
    let mut stamp = 0u32;
    let mut queue: VecDeque<usize> = VecDeque::new();

    for _round in 0..4 {
        let mut augmented_any = false;
        for start in 0..n {
            if partner[start] != NONE || deg[start] == 0 {
                continue;
            }
            stamp = stamp.wrapping_add(1).max(1);
            queue.clear();
            queue.push_back(start);
            seen_stamp[start] = stamp;
            prev_u[start] = NONE;

            let mut found_end = NONE;
            let mut found_last_u = NONE;
            let mut found_last_ei = NONE;

            'bfs: while let Some(u) = queue.pop_front() {
                for k in 0..deg[u] as usize {
                    let (v, ei) = adj[u][k];
                    if partner[u] == v {
                        continue;
                    }
                    let pv = partner[v];
                    if pv == NONE && v != start {
                        // Verify the reconstructed alternating path has no repeated triangle
                        // (guards against odd-cycle blossom self-overlap in non-bipartite dual graphs).
                        let mut valid = true;
                        let mut cur = u;
                        let mut steps = 0usize;
                        while cur != start {
                            let matched_v = partner[cur];
                            if cur == v || matched_v == v || steps > n {
                                valid = false;
                                break;
                            }
                            cur = prev_u[cur];
                            steps += 1;
                        }
                        if valid {
                            found_end = v;
                            found_last_u = u;
                            found_last_ei = ei;
                            break 'bfs;
                        }
                    } else if pv != NONE && seen_stamp[pv] != stamp {
                        seen_stamp[pv] = stamp;
                        prev_u[pv] = u;
                        via_edge[pv] = ei;
                        queue.push_back(pv);
                    }
                }
            }

            if found_end != NONE {
                // Flip matching along the augmenting path: start -> ... -> found_last_u -> found_end
                let mut pairs_to_set: Vec<(usize, usize, usize)> = Vec::new();
                let mut u = found_last_u;
                let mut v = found_end;
                let mut ei = found_last_ei;
                loop {
                    pairs_to_set.push((u, v, ei));
                    if u == start {
                        break;
                    }
                    let prev = prev_u[u];
                    let prev_ei = via_edge[u];
                    // `u` was previously matched to `old_v`, where `prev` stepped into `old_v` via `prev_ei`
                    let old_v = {
                        let c = &adj[prev];
                        let mut target = NONE;
                        for &(cand_v, cand_ei) in c.iter().take(deg[prev] as usize) {
                            if cand_ei == prev_ei {
                                target = cand_v;
                                break;
                            }
                        }
                        target
                    };
                    if old_v == NONE {
                        pairs_to_set.clear();
                        break;
                    }
                    u = prev;
                    v = old_v;
                    ei = prev_ei;
                }
                if !pairs_to_set.is_empty() {
                    for (a, b, e) in pairs_to_set {
                        match_pair(a, b, e, partner, partner_edge);
                    }
                    augmented_any = true;
                }
            }
        }
        if !augmented_any {
            break;
        }
    }
}

#[inline]
fn first_edge_weight(
    u: usize,
    adj: &[[(usize, usize); 3]],
    deg: &[u8],
    cands: &[CandidateEdge],
) -> f64 {
    if deg[u] > 0 {
        cands[adj[u][0].1].weight
    } else {
        0.0
    }
}

#[inline]
fn match_pair(u: usize, v: usize, ei: usize, partner: &mut [usize], partner_edge: &mut [usize]) {
    partner[u] = v;
    partner[v] = u;
    partner_edge[u] = ei;
    partner_edge[v] = ei;
}

/// Evaluate whether two opposite-winding triangles sharing edge `{u, v}` form a valid convex quad.
#[allow(clippy::too_many_arguments)]
fn evaluate_candidate(
    mesh: &Mesh,
    t0: usize,
    t1: usize,
    u: usize,
    v: usize,
    max_angle_deg: f64,
    min_corner_deg: f64,
    max_corner_deg: f64,
    has_uvs: bool,
    has_mats: bool,
    has_parts: bool,
    cross_field: Option<&[(Vec3, Vec3)]>,
) -> Option<CandidateEdge> {
    let tri0 = mesh.tris[t0];
    let tri1 = mesh.tris[t1];

    let (ka, kb, kc) = find_directed_edge(tri0, u, v)?;
    let a = tri0[ka];
    let b = tri0[kb];
    let c = tri0[kc];

    let (kb1, ka1, kd) = find_exact_directed_edge(tri1, b, a)?;
    let d = tri1[kd];

    if c == d || a == b || a == c || b == c || a == d || b == d {
        return None;
    }

    if has_uvs
        && (uv_dist_sq(mesh.uvs[t0][ka], mesh.uvs[t1][ka1]) > 1e-8
            || uv_dist_sq(mesh.uvs[t0][kb], mesh.uvs[t1][kb1]) > 1e-8)
    {
        return None;
    }

    let pa = mesh.verts[a];
    let pb = mesh.verts[b];
    let pc = mesh.verts[c];
    let pd = mesh.verts[d];

    let cr0 = (pb - pa).cross(pc - pa);
    let len0 = cr0.len();
    if len0 < 2e-12 {
        return None;
    }
    let cr1 = (pa - pb).cross(pd - pb);
    let len1 = cr1.len();
    if len1 < 2e-12 {
        return None;
    }
    let n0 = cr0 / len0;
    let n1 = cr1 / len1;

    let cos_dih = n0.dot(n1).clamp(-1.0, 1.0);
    let dihedral_deg = cos_dih.acos().to_degrees();
    if dihedral_deg > max_angle_deg {
        return None;
    }

    let nq_raw = cr0 + cr1;
    let nq_len = nq_raw.len();
    if nq_len < 2e-12 {
        return None;
    }
    let nq = nq_raw / nq_len;

    // CCW quad perimeter: [a, d, b, c]
    let pts = [pa, pd, pb, pc];
    let mut corner_angles_deg = [0.0_f64; 4];
    let mut edge_lens = [0.0_f64; 4];

    for k in 0..4 {
        let prev = pts[(k + 3) & 3];
        let curr = pts[k];
        let next = pts[(k + 1) & 3];
        let u_vec = next - curr;
        let v_vec = prev - curr;
        let lu = u_vec.len();
        let lv = v_vec.len();
        if lu < 1e-9 || lv < 1e-9 {
            return None;
        }
        edge_lens[k] = lu;
        if u_vec.cross(v_vec).dot(nq) <= 1e-12 {
            return None;
        }
        let cos_a = (u_vec.dot(v_vec) / (lu * lv)).clamp(-1.0, 1.0);
        let ang_deg = cos_a.acos().to_degrees();
        if ang_deg < min_corner_deg || ang_deg > max_corner_deg {
            return None;
        }
        corner_angles_deg[k] = ang_deg;
    }

    let cr_alt0 = (pd - pa).cross(pc - pa);
    let cr_alt1 = (pc - pb).cross(pd - pb);
    if cr_alt0.dot(nq) <= 1e-12 || cr_alt1.dot(nq) <= 1e-12 {
        return None;
    }

    let angle_dev = corner_angles_deg
        .iter()
        .map(|&ang| (ang - 90.0).abs())
        .sum::<f64>()
        * 0.25;
    let angle_pen = (angle_dev / 90.0).clamp(0.0, 1.0);
    let dih_pen = (dihedral_deg / max_angle_deg.max(1.0)).clamp(0.0, 1.0);

    let sym0 = edge_lens[0].min(edge_lens[2]) / edge_lens[0].max(edge_lens[2]).max(1e-12);
    let sym1 = edge_lens[1].min(edge_lens[3]) / edge_lens[1].max(edge_lens[3]).max(1e-12);
    let sym_pen = 1.0 - 0.5 * (sym0 + sym1);

    let w0 = 0.5 * (edge_lens[0] + edge_lens[2]);
    let w1 = 0.5 * (edge_lens[1] + edge_lens[3]);
    let aspect = w0.min(w1) / w0.max(w1).max(1e-12);
    let aspect_pen = 1.0 - aspect;

    let diag_shared = (pb - pa).len();
    let diag_alt = (pc - pd).len();
    let diag_pen = 1.0 - (diag_shared / diag_alt.max(1e-12)).min(1.0);

    let field_pen = if let Some(cf) = cross_field {
        let qv = [a, d, b, c];
        let mut dev_sum = 0.0_f64;
        for k in 0..4 {
            let e_dir = (pts[(k + 1) & 3] - pts[k]) / edge_lens[k];
            let (fu, fv) = cf[qv[k]];
            let align = e_dir.dot(fu).abs().max(e_dir.dot(fv).abs()).clamp(0.0, 1.0);
            dev_sum += (1.0 - align) / (1.0 - std::f64::consts::FRAC_1_SQRT_2);
        }
        (dev_sum * 0.25).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let distortion = 1.8 * angle_pen
        + 1.2 * dih_pen
        + 0.6 * sym_pen
        + 0.4 * diag_pen
        + 0.2 * aspect_pen
        + 1.1 * field_pen;
    let weight = (10.0 - distortion).max(1.0);

    let quad = QuadFace {
        verts: [a, d, b, c],
        src_tris: [t0, t1],
        uv_corners: [
            (t0, ka as u8),
            (t1, kd as u8),
            (t0, kb as u8),
            (t0, kc as u8),
        ],
        mat: if has_mats {
            Some(mesh.tri_mat[t0])
        } else {
            None
        },
        part: if has_parts {
            Some(mesh.tri_part[t0])
        } else {
            None
        },
    };

    Some(CandidateEdge {
        t0,
        t1,
        weight,
        quad,
    })
}

#[inline]
fn find_directed_edge(tri: [usize; 3], u: usize, v: usize) -> Option<(usize, usize, usize)> {
    for k in 0..3 {
        let a = tri[k];
        let b = tri[(k + 1) % 3];
        if (a == u && b == v) || (a == v && b == u) {
            return Some((k, (k + 1) % 3, (k + 2) % 3));
        }
    }
    None
}

#[inline]
fn find_exact_directed_edge(tri: [usize; 3], a: usize, b: usize) -> Option<(usize, usize, usize)> {
    for k in 0..3 {
        if tri[k] == a && tri[(k + 1) % 3] == b {
            return Some((k, (k + 1) % 3, (k + 2) % 3));
        }
    }
    None
}

/// Bounded-depth alternating-path and loop-alignment 4-cycle optimizer on the degree-<=3 dual graph.
fn optimize_matching<H: std::hash::BuildHasher>(
    verts: &[Vec3],
    adj: &[[(usize, usize); 3]],
    deg: &[u8],
    cands: &[CandidateEdge],
    edge_to_tris: &std::collections::HashMap<u64, (usize, usize), H>,
    partner: &mut [usize],
    partner_edge: &mut [usize],
) {
    let n = partner.len();
    const MAX_STEPS: usize = 6;
    const MAX_PASSES: usize = 6;
    const EPS: f64 = 1e-7;

    let pair_loop_bonus = |ei_0: usize, ei_1: usize| -> f64 {
        let q0 = &cands[ei_0].quad.verts;
        let q1 = &cands[ei_1].quad.verts;
        for s0 in 0..4 {
            let u = q0[s0];
            let v = q0[(s0 + 1) & 3];
            let prev_u = q0[(s0 + 3) & 3];
            let next_v = q0[(s0 + 2) & 3];
            let d_in_u = (verts[u] - verts[prev_u]).norm();
            let d_in_v = (verts[v] - verts[next_v]).norm();
            if let Some(al) = quad_flow_alignment(verts, q1, u, v, d_in_u, d_in_v) {
                return 0.65 * al;
            }
        }
        0.0
    };
    let _ = edge_to_tris;

    for _pass in 0..MAX_PASSES {
        let mut improved = false;

        for start in 0..n {
            if partner[start] != NONE || deg[start] == 0 {
                continue;
            }
            let mut best_delta = EPS;
            let mut best_len = 0usize;
            let mut best_verts = [NONE; MAX_STEPS * 2 + 1];
            let mut best_edges = [NONE; MAX_STEPS];

            let mut cur_verts = [NONE; MAX_STEPS * 2 + 1];
            let mut cur_edges = [NONE; MAX_STEPS];
            cur_verts[0] = start;

            #[allow(clippy::too_many_arguments)]
            fn dfs_alt(
                u: usize,
                step: usize,
                delta: f64,
                adj: &[[(usize, usize); 3]],
                deg: &[u8],
                cands: &[CandidateEdge],
                partner: &[usize],
                partner_edge: &[usize],
                cur_verts: &mut [usize; MAX_STEPS * 2 + 1],
                cur_edges: &mut [usize; MAX_STEPS],
                best_delta: &mut f64,
                best_len: &mut usize,
                best_verts: &mut [usize; MAX_STEPS * 2 + 1],
                best_edges: &mut [usize; MAX_STEPS],
            ) {
                let v_len = step * 2 + 1;
                for k in 0..deg[u] as usize {
                    let (v, ei) = adj[u][k];
                    if partner[u] == v || cur_verts[..v_len].contains(&v) {
                        continue;
                    }
                    let add_w = cands[ei].weight;
                    cur_edges[step] = ei;
                    cur_verts[v_len] = v;

                    let pv = partner[v];
                    if pv == NONE {
                        let cand_delta = delta + add_w;
                        if cand_delta > *best_delta {
                            *best_delta = cand_delta;
                            *best_len = step + 1;
                            best_verts[..=v_len].copy_from_slice(&cur_verts[..=v_len]);
                            best_edges[..=step].copy_from_slice(&cur_edges[..=step]);
                        }
                    } else if !cur_verts[..=v_len].contains(&pv) {
                        let sub_w = cands[partner_edge[v]].weight;
                        let next_delta = delta + add_w - sub_w;
                        cur_verts[v_len + 1] = pv;

                        if next_delta > *best_delta {
                            *best_delta = next_delta;
                            *best_len = step + 1;
                            best_verts[..=(v_len + 1)].copy_from_slice(&cur_verts[..=(v_len + 1)]);
                            best_edges[..=step].copy_from_slice(&cur_edges[..=step]);
                        }
                        if step + 1 < MAX_STEPS {
                            dfs_alt(
                                pv,
                                step + 1,
                                next_delta,
                                adj,
                                deg,
                                cands,
                                partner,
                                partner_edge,
                                cur_verts,
                                cur_edges,
                                best_delta,
                                best_len,
                                best_verts,
                                best_edges,
                            );
                        }
                    }
                }
            }

            dfs_alt(
                start,
                0,
                0.0,
                adj,
                deg,
                cands,
                partner,
                partner_edge,
                &mut cur_verts,
                &mut cur_edges,
                &mut best_delta,
                &mut best_len,
                &mut best_verts,
                &mut best_edges,
            );

            if best_len > 0 {
                let last_added_v = best_verts[best_len * 2 - 1];
                let tail_pv = partner[last_added_v];
                if tail_pv != NONE {
                    partner[tail_pv] = NONE;
                    partner_edge[tail_pv] = NONE;
                }
                for s in 0..best_len {
                    let a = best_verts[s * 2];
                    let b = best_verts[s * 2 + 1];
                    match_pair(a, b, best_edges[s], partner, partner_edge);
                }
                improved = true;
            }
        }

        // Alternating 4-cycle flips (`a == b`, `c == d` -> `a == c`, `b == d`) with flow-alignment bonus!
        for a in 0..n {
            let b = partner[a];
            if b == NONE || a > b {
                continue;
            }
            let e_ab = partner_edge[a];
            let mut flipped = false;
            for ka in 0..deg[a] as usize {
                let (c, e_ac) = adj[a][ka];
                if c == b {
                    continue;
                }
                let d = partner[c];
                if d == NONE || d == a || d == b {
                    continue;
                }
                for kb in 0..deg[b] as usize {
                    let (nb, e_bd) = adj[b][kb];
                    if nb == d {
                        let e_cd = partner_edge[c];
                        let old_score =
                            cands[e_ab].weight + cands[e_cd].weight + pair_loop_bonus(e_ab, e_cd);
                        let new_score =
                            cands[e_ac].weight + cands[e_bd].weight + pair_loop_bonus(e_ac, e_bd);
                        if new_score - old_score > EPS {
                            match_pair(a, c, e_ac, partner, partner_edge);
                            match_pair(b, d, e_bd, partner, partner_edge);
                            improved = true;
                            flipped = true;
                        }
                        break;
                    }
                }
                if flipped {
                    break;
                }
            }
        }

        if !improved {
            break;
        }
    }
}

// ============================================================================
// SQuadGen Section 4: Loop Simplicity (`S_fl`, `S_el`, `S_l`) & Base Complex
// ============================================================================

fn quad_area_and_scaled_jacobian(verts: &[Vec3], qv: [usize; 4]) -> (f64, Vec3, Vec3, f64) {
    let p0 = verts[qv[0]];
    let p1 = verts[qv[1]];
    let p2 = verts[qv[2]];
    let p3 = verts[qv[3]];
    let cr0 = (p1 - p0).cross(p2 - p0);
    let cr1 = (p2 - p0).cross(p3 - p0);
    let area = 0.5 * (cr0.len() + cr1.len());
    let centroid = (p0 + p1 + p2 + p3) * 0.25;
    let n_raw = cr0 + cr1;
    let n_len = n_raw.len();
    if n_len <= 1e-16 {
        return (area, centroid, Vec3::new(0.0, 0.0, 1.0), -1.0);
    }
    let nq = n_raw / n_len;
    let pts = [p0, p1, p2, p3];
    let mut min_sj = 1.0_f64;
    for k in 0..4 {
        let e_next = pts[(k + 1) & 3] - pts[k];
        let e_prev = pts[(k + 3) & 3] - pts[k];
        let ln = e_next.len();
        let lp = e_prev.len();
        if ln <= 1e-14 || lp <= 1e-14 {
            min_sj = -1.0;
            break;
        }
        // CCW quad corner: (e_next x (-e_prev)) . nq = ((p_{k+1}-p_k) x (p_k-p_{k-1})) . nq
        // Wait: on CCW square [ (0,0), (1,0), (1,1), (0,1) ] at k=0:
        // e_next = (1,0,0), e_prev = (0,1,0), e_next x e_prev = (0,0,+1) = +nq!
        let sj = (e_next.cross(e_prev).dot(nq) / (ln * lp)).clamp(-1.0, 1.0);
        if sj < min_sj {
            min_sj = sj;
        }
    }
    (area, centroid, nq, min_sj)
}

/// Compute SQuadGen intrinsic geodesic rotation index `Ind = |sum(delta_theta_g)| / (2 * pi)`
/// along a surface curve `(pts, normals)` (Kong et al., SIGGRAPH 2026 — Sec. 4, Eq. 1), plus a
/// 3D axial-orbit helix check so multi-turn cylindrical/spherical helices (`k >= 2` turns around
/// a non-zero core radius) are always detected even when they follow zero-geodesic-curvature paths.
fn curve_rotation_index(pts: &[Vec3], normals: &[Vec3], closed: bool) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let tau = std::f64::consts::TAU;

    // 1. Intrinsic surface geodesic turning sum `\sum atan2((t_prev x t_next) . n, t_prev . t_next)`
    let limit = if closed { pts.len() } else { pts.len() - 1 };
    let mut segs: Vec<(Vec3, Vec3)> = Vec::with_capacity(limit);
    for i in 0..limit {
        let j = (i + 1) % pts.len();
        let d = pts[j] - pts[i];
        let l = d.len();
        if l > 1e-12 {
            let s = normals[i] + normals[j];
            let n = if s.len_sq() > 1e-12 {
                s.norm()
            } else {
                normals[i].norm()
            };
            segs.push((d / l, n));
        }
    }
    let mut sum_geodesic = 0.0_f64;
    if segs.len() >= 2 {
        let turns = if closed { segs.len() } else { segs.len() - 1 };
        for i in 0..turns {
            let (t0, n0) = segs[i];
            let (t1, n1) = segs[(i + 1) % segs.len()];
            if n0.len_sq() < 0.25 || n1.len_sq() < 0.25 {
                continue;
            }
            // Polthier-Schmies discrete parallel transport across dihedral hinge `n0 -> n1`:
            // Project each segment into its own surface tangent plane and rotate `u0` into
            // `n1`'s tangent plane by the minimal SO(3) dihedral rotation `R(n0 -> n1)` so
            // acute (> 90 deg) C0 wedge creases never cause spurious `+/-pi` tangent flips.
            let p0 = t0 - n0 * t0.dot(n0);
            let p1 = t1 - n1 * t1.dot(n1);
            let l0 = p0.len();
            let l1 = p1.len();
            if l0 > 1e-6 && l1 > 1e-6 {
                let u0 = p0 / l0;
                let u1 = p1 / l1;
                let c = n0.dot(n1);
                let u0_trans = if c > -0.999_999 {
                    (u0 - (n0 + n1) * (u0.dot(n1) / (1.0 + c))).norm()
                } else {
                    let rev = u0 * -1.0;
                    (rev - n1 * rev.dot(n1)).norm()
                };
                let sin_a = u0_trans.cross(u1).dot(n1);
                let cos_a = u0_trans.dot(u1).clamp(-1.0, 1.0);
                sum_geodesic += sin_a.atan2(cos_a);
            }
        }
    }
    let ind_geodesic = sum_geodesic.abs() / tau;

    // 2. Planar / axial-helix projection check:
    //    - On nearly planar curves (`var[2] <= 0.035 * var[1]`), check 2D rotation index in `(axes[0], axes[1])`.
    //    - On 3D curves with genuine tubular cross-section (`var[2] > 0.20 * var[1]`), check whether the
    //      curve orbits a hollow core (`r_min > 0.25 * r_rms`) for `> 1` helical turn around `axes[0]`.
    let axes = pca_axes(pts);
    let mut mean = Vec3::ZERO;
    for &p in pts {
        mean = mean + p;
    }
    mean = mean / (pts.len() as f64);

    let mut var = [0.0_f64; 3];
    for &p in pts {
        let d = p - mean;
        for k in 0..3 {
            let c = d.dot(axes[k]);
            var[k] += c * c;
        }
    }

    let proj_ind = |ax_u: Vec3, ax_v: Vec3| -> f64 {
        let mut chords: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
        for i in 0..limit {
            let d = pts[(i + 1) % pts.len()] - pts[i];
            let dx = d.dot(ax_u);
            let dy = d.dot(ax_v);
            let l2 = dx * dx + dy * dy;
            if l2 > 1e-16 {
                let inv = 1.0 / l2.sqrt();
                chords.push((dx * inv, dy * inv));
            }
        }
        if chords.len() < 2 {
            return 0.0;
        }
        let turns = if closed {
            chords.len()
        } else {
            chords.len() - 1
        };
        let mut sum_theta = 0.0_f64;
        for i in 0..turns {
            let (ux, uy) = chords[i];
            let (vx, vy) = chords[(i + 1) % chords.len()];
            let cross = ux * vy - uy * vx;
            let dot = (ux * vx + uy * vy).clamp(-1.0, 1.0);
            sum_theta += cross.atan2(dot);
        }
        sum_theta.abs() / tau
    };

    let mut ind = ind_geodesic;
    if var[2] <= 0.035 * var[1].max(1e-18) {
        ind = ind.max(proj_ind(axes[0], axes[1]));
    } else if var[1] > 1e-14 && var[2] > 0.20 * var[1] {
        // Test polar winding around `axes[0]` (`mean` in `(axes[1], axes[2])`) for true multi-turn helices
        let mut r_min = f64::INFINITY;
        let mut r2_sum = 0.0_f64;
        let mut phis = Vec::with_capacity(pts.len());
        for &p in pts {
            let d = p - mean;
            let y = d.dot(axes[1]);
            let z = d.dot(axes[2]);
            let r2 = y * y + z * z;
            r_min = r_min.min(r2.sqrt());
            r2_sum += r2;
            phis.push(z.atan2(y));
        }
        let r_rms = (r2_sum / pts.len() as f64).sqrt();
        if r_rms > 1e-9 && r_min > 0.25 * r_rms {
            let mut orbit_sum = 0.0_f64;
            for i in 0..limit {
                let dphi = (phis[(i + 1) % phis.len()] - phis[i] + std::f64::consts::PI)
                    .rem_euclid(tau)
                    - std::f64::consts::PI;
                orbit_sum += dphi;
            }
            let turns_axial = orbit_sum.abs() / tau;
            if turns_axial > 1.25 {
                ind = ind.max(turns_axial);
            }
        }
    }
    ind
}

/// Compute SQuadGen loop-simplicity (`S_fl`, `S_el`, `S_l`), base-complex chart count (`N_c`),
/// irregular vertex count (`N_I`), and Scaled Jacobian (`min`, `mean`) in O(F log F) time.
pub fn compute_quad_layout_metrics(
    mesh: &Mesh,
    quads: &[QuadFace],
    residual_tris: &[usize],
    crease_deg: f64,
) -> QuadLayoutMetrics {
    let q_cnt = quads.len();
    let nv = mesh.verts.len();
    if q_cnt == 0 {
        let mut used = vec![false; nv];
        for &ti in residual_tris {
            if let Some(&t) = mesh.tris.get(ti) {
                for &vi in &t {
                    if vi < nv {
                        used[vi] = true;
                    }
                }
            }
        }
        let irreg = used.into_iter().filter(|&b| b).count();
        return QuadLayoutMetrics {
            irregular_verts: irreg,
            ..Default::default()
        };
    }

    let cos_crease = crease_deg.clamp(5.0, 89.0).to_radians().cos();
    let mut q_area = Vec::with_capacity(q_cnt);
    let mut q_cent = Vec::with_capacity(q_cnt);
    let mut q_norm = Vec::with_capacity(q_cnt);
    let mut sj_min = 1.0_f64;
    let mut sj_sum = 0.0_f64;

    for q in quads {
        let (area, cent, nq, sj) = quad_area_and_scaled_jacobian(&mesh.verts, q.verts);
        q_area.push(area);
        q_cent.push(cent);
        q_norm.push(nq);
        if sj < sj_min {
            sj_min = sj;
        }
        sj_sum += sj;
    }

    let mut res_tri_area = 0.0_f64;
    let mut res_edge_area_sum = 0.0_f64;
    for &ti in residual_tris {
        if let Some(&t) = mesh.tris.get(ti) {
            let a = mesh.tri_area(t);
            res_tri_area += a;
            res_edge_area_sum += 3.0 * a;
        }
    }

    // Flat sort all polygonal half-edges: (edge_key_u64, is_quad, poly_idx, side)
    #[derive(Clone, Copy)]
    struct PolyHe {
        key: u64,
        is_quad: bool,
        idx: u32,
        side: u8,
    }
    let mut hes: Vec<PolyHe> = Vec::with_capacity(q_cnt * 4 + residual_tris.len() * 3);
    let mut on_tri = vec![false; nv];
    let mut used_v = vec![false; nv];

    for (qi, q) in quads.iter().enumerate() {
        for s in 0..4u8 {
            let u = q.verts[s as usize];
            let v = q.verts[((s + 1) & 3) as usize];
            used_v[u] = true;
            used_v[v] = true;
            if u != v {
                hes.push(PolyHe {
                    key: edge_key_u64(u, v),
                    is_quad: true,
                    idx: qi as u32,
                    side: s,
                });
            }
        }
    }
    for &ti in residual_tris {
        let t = mesh.tris[ti];
        for s in 0..3u8 {
            let u = t[s as usize];
            let v = t[((s + 1) % 3) as usize];
            used_v[u] = true;
            used_v[v] = true;
            on_tri[u] = true;
            on_tri[v] = true;
            if u != v {
                hes.push(PolyHe {
                    key: edge_key_u64(u, v),
                    is_quad: false,
                    idx: ti as u32,
                    side: s,
                });
            }
        }
    }
    hes.sort_unstable_by_key(|h| h.key);

    #[derive(Clone, Copy)]
    struct QuadEdgeInfo {
        u: usize,
        v: usize,
        area: f64,
        q0: usize,
        q1: usize,
        is_crease_or_bdy: bool,
    }

    let mut quad_nbr: Vec<[(usize, u8); 4]> = vec![[(NONE, 0); 4]; q_cnt];
    let mut poly_deg = vec![0u32; nv];
    let mut on_bdy = vec![false; nv];
    let mut on_nm = vec![false; nv];
    let mut crease_deg_v = vec![0u32; nv];
    let mut q_edges: Vec<QuadEdgeInfo> = Vec::with_capacity(q_cnt * 2 + 16);
    let mut quad_side_eid: Vec<[usize; 4]> = vec![[NONE; 4]; q_cnt];

    let mut i = 0usize;
    while i < hes.len() {
        let key = hes[i].key;
        let mut j = i + 1;
        while j < hes.len() && hes[j].key == key {
            j += 1;
        }
        let u = (key >> 32) as usize;
        let v = (key & 0xFFFF_FFFF) as usize;
        poly_deg[u] += 1;
        poly_deg[v] += 1;

        let cnt = j - i;
        if cnt == 1 {
            on_bdy[u] = true;
            on_bdy[v] = true;
            if hes[i].is_quad {
                let qi = hes[i].idx as usize;
                let eid = q_edges.len();
                q_edges.push(QuadEdgeInfo {
                    u,
                    v,
                    area: q_area[qi],
                    q0: qi,
                    q1: NONE,
                    is_crease_or_bdy: true,
                });
                quad_side_eid[qi][hes[i].side as usize] = eid;
                crease_deg_v[u] += 1;
                crease_deg_v[v] += 1;
            }
        } else if cnt == 2 {
            let h0 = hes[i];
            let h1 = hes[i + 1];
            if h0.is_quad && h1.is_quad {
                let q0 = h0.idx as usize;
                let q1 = h1.idx as usize;
                quad_nbr[q0][h0.side as usize] = (q1, h1.side);
                quad_nbr[q1][h1.side as usize] = (q0, h0.side);
                let is_crease = q_norm[q0].dot(q_norm[q1]) < cos_crease
                    || quads[q0].mat != quads[q1].mat
                    || quads[q0].part != quads[q1].part;
                if is_crease {
                    crease_deg_v[u] += 1;
                    crease_deg_v[v] += 1;
                }
                let eid = q_edges.len();
                q_edges.push(QuadEdgeInfo {
                    u,
                    v,
                    area: q_area[q0] + q_area[q1],
                    q0,
                    q1,
                    is_crease_or_bdy: is_crease,
                });
                quad_side_eid[q0][h0.side as usize] = eid;
                quad_side_eid[q1][h1.side as usize] = eid;
            } else if h0.is_quad || h1.is_quad {
                let hq = if h0.is_quad { h0 } else { h1 };
                let ht = if h0.is_quad { h1 } else { h0 };
                let qi = hq.idx as usize;
                let ti = ht.idx as usize;
                let eid = q_edges.len();
                q_edges.push(QuadEdgeInfo {
                    u,
                    v,
                    area: q_area[qi] + mesh.tri_area(mesh.tris[ti]),
                    q0: qi,
                    q1: NONE,
                    is_crease_or_bdy: true,
                });
                quad_side_eid[qi][hq.side as usize] = eid;
                crease_deg_v[u] += 1;
                crease_deg_v[v] += 1;
            }
        } else {
            on_nm[u] = true;
            on_nm[v] = true;
            for h in &hes[i..j] {
                if h.is_quad {
                    let qi = h.idx as usize;
                    let eid = q_edges.len();
                    q_edges.push(QuadEdgeInfo {
                        u,
                        v,
                        area: q_area[qi],
                        q0: qi,
                        q1: NONE,
                        is_crease_or_bdy: true,
                    });
                    quad_side_eid[qi][h.side as usize] = eid;
                }
            }
        }
        i = j;
    }

    let mut is_irreg = vec![false; nv];
    let mut irregular_verts = 0usize;
    for vi in 0..nv {
        if !used_v[vi] {
            continue;
        }
        let reg = !on_tri[vi]
            && !on_nm[vi]
            && ((!on_bdy[vi] && poly_deg[vi] == 4) || (on_bdy[vi] && poly_deg[vi] == 3));
        if !reg {
            is_irreg[vi] = true;
            irregular_verts += 1;
        }
    }

    // 1. Face-Loop Simplicity `S_fl(Q)` (Eq. 1):
    // State `st = qi * 2 + axis` (`axis = 0` traverses sides 0 <-> 2; `axis = 1` traverses sides 1 <-> 3).
    let mut visited_fl = vec![false; q_cnt * 2];
    let mut quad_seen_stamp = vec![0u32; q_cnt];
    let mut fl_stamp = 0u32;
    let mut simple_fl_area = 0.0_f64;
    let mut total_fl_area = 2.0 * res_tri_area;

    let step_face_loop = |qi: usize, exit_side: u8| -> Option<(usize, u8)> {
        let (nq, entry_side) = quad_nbr[qi][exit_side as usize];
        if nq == NONE {
            None
        } else {
            Some((nq, (entry_side + 2) & 3))
        }
    };

    for qi_start in 0..q_cnt {
        for axis_start in 0..2u8 {
            let st0 = qi_start * 2 + axis_start as usize;
            if visited_fl[st0] {
                continue;
            }
            // Walk backward from `(qi_start, axis_start)` to locate open-strip endpoint if not a cycle
            let mut start_q = qi_start;
            let mut start_exit = axis_start; // side 0 or 1
            let mut is_closed = false;
            let mut back_steps = 0usize;
            while let Some((prev_q, prev_back_exit)) =
                step_face_loop(start_q, (start_exit + 2) & 3)
            {
                let forward_exit = (prev_back_exit + 2) & 3;
                if prev_q == qi_start && (forward_exit & 1) == axis_start {
                    is_closed = true;
                    break;
                }
                start_q = prev_q;
                start_exit = forward_exit;
                back_steps += 1;
                if back_steps > q_cnt * 2 {
                    break;
                }
            }

            // Trace forward through the face-loop
            fl_stamp = fl_stamp.wrapping_add(1).max(1);
            let mut si_conflict = false;
            let mut loop_area = 0.0_f64;
            let mut centroids: Vec<Vec3> = Vec::new();
            let mut f_norms: Vec<Vec3> = Vec::new();

            let mut cur_q = start_q;
            let mut cur_exit = start_exit;
            loop {
                let st = cur_q * 2 + (cur_exit & 1) as usize;
                if visited_fl[st] {
                    break;
                }
                visited_fl[st] = true;
                if quad_seen_stamp[cur_q] == fl_stamp {
                    si_conflict = true;
                }
                quad_seen_stamp[cur_q] = fl_stamp;
                loop_area += q_area[cur_q];
                centroids.push(q_cent[cur_q]);
                f_norms.push(q_norm[cur_q]);

                let Some((nq, next_exit)) = step_face_loop(cur_q, cur_exit) else {
                    is_closed = false;
                    break;
                };
                let nst = nq * 2 + (next_exit & 1) as usize;
                if visited_fl[nst] {
                    break;
                }
                cur_q = nq;
                cur_exit = next_exit;
            }

            total_fl_area += loop_area;
            let ind = curve_rotation_index(&centroids, &f_norms, is_closed);
            if !si_conflict && ind <= 1.05 {
                simple_fl_area += loop_area;
            }
        }
    }

    let face_loop_simplicity = if total_fl_area > 1e-16 {
        (simple_fl_area / total_fl_area).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // 2. Edge-Loop Simplicity `S_el(Q)` & Base-Complex Charts `N_c`:
    // At each regular interior quad vertex (`!is_irreg[v] && !on_bdy[v]`), pair vertex-opposite
    // edges (two incident edges that do not share any common incident quad!).
    let ne = q_edges.len();
    let mut v_qedges: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for (eid, e) in q_edges.iter().enumerate() {
        v_qedges[e.u].push(eid);
        v_qedges[e.v].push(eid);
    }

    // For each edge `eid`, `[opp_at_u, opp_at_v]` stores the continuing edge across `u` and `v`.
    let mut edge_opp: Vec<[usize; 2]> = vec![[NONE; 2]; ne];
    let shares_quad = |ea: &QuadEdgeInfo, eb: &QuadEdgeInfo| -> bool {
        let qa0 = ea.q0;
        let qa1 = ea.q1;
        let qb0 = eb.q0;
        let qb1 = eb.q1;
        qa0 == qb0
            || (qb1 != NONE && qa0 == qb1)
            || (qa1 != NONE && (qa1 == qb0 || (qb1 != NONE && qa1 == qb1)))
    };

    for vi in 0..nv {
        if is_irreg[vi] || on_bdy[vi] || v_qedges[vi].len() != 4 {
            continue;
        }
        // If >2 sharp creases meet at a regular valence-4 CAD corner (e.g. T-crease), stop separatrices there
        if crease_deg_v[vi] > 2 {
            continue;
        }
        let inc = &v_qedges[vi];
        for a_idx in 0..4 {
            let ea_id = inc[a_idx];
            let ea = &q_edges[ea_id];
            let mut opp_id = NONE;
            for &eb_id in inc.iter().skip(a_idx + 1) {
                if !shares_quad(ea, &q_edges[eb_id]) {
                    opp_id = eb_id;
                    break;
                }
            }
            if opp_id != NONE {
                let slot_a = usize::from(q_edges[ea_id].v == vi);
                let slot_b = usize::from(q_edges[opp_id].v == vi);
                edge_opp[ea_id][slot_a] = opp_id;
                edge_opp[opp_id][slot_b] = ea_id;
            }
        }
    }

    let mut v_norm = vec![Vec3::ZERO; nv];
    for (qi, q) in quads.iter().enumerate() {
        let wn = q_norm[qi] * q_area[qi];
        for &vi in &q.verts {
            v_norm[vi] = v_norm[vi] + wn;
        }
    }
    for vn in &mut v_norm {
        *vn = if vn.len_sq() > 1e-20 {
            vn.norm()
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
    }

    let mut visited_el = vec![false; ne];
    let mut is_separatrix_edge = vec![false; ne];
    let mut vert_seen_stamp = vec![0u32; nv];
    let mut el_stamp = 0u32;
    let mut simple_el_area = 0.0_f64;
    let mut total_el_area = res_edge_area_sum;

    let other_end = |eid: usize, v_from: usize| -> (usize, usize) {
        let e = &q_edges[eid];
        if e.u == v_from {
            (e.v, 1)
        } else {
            (e.u, 0)
        }
    };

    for eid0 in 0..ne {
        if visited_el[eid0] {
            continue;
        }
        // Walk backward from `q_edges[eid0].u` (dir toward `.u`) to find open endpoint if not closed
        let mut start_eid = eid0;
        let mut start_from_v = q_edges[eid0].u;
        let mut is_closed = false;
        let mut cur_e = eid0;
        let mut back_v = q_edges[eid0].u;
        let mut steps = 0usize;
        loop {
            let back_slot = usize::from(q_edges[cur_e].v == back_v);
            let prev_e = edge_opp[cur_e][back_slot];
            if prev_e == NONE {
                start_eid = cur_e;
                start_from_v = back_v;
                break;
            }
            if prev_e == eid0 {
                is_closed = true;
                break;
            }
            let (prev_v, _) = other_end(prev_e, back_v);
            cur_e = prev_e;
            back_v = prev_v;
            steps += 1;
            if steps > ne {
                break;
            }
        }

        el_stamp = el_stamp.wrapping_add(1).max(1);
        let mut si_conflict = false;
        let mut touches_irreg_or_bdy = false;
        let mut loop_eids: Vec<usize> = Vec::new();
        let mut loop_pts: Vec<Vec3> = Vec::new();
        let mut loop_vnorms: Vec<Vec3> = Vec::new();
        let mut loop_area = 0.0_f64;

        let mut ce = start_eid;
        let mut fv = start_from_v;
        vert_seen_stamp[fv] = el_stamp;
        loop_pts.push(mesh.verts[fv]);
        loop_vnorms.push(v_norm[fv]);
        if is_irreg[fv] || on_bdy[fv] {
            touches_irreg_or_bdy = true;
        }

        loop {
            if visited_el[ce] {
                break;
            }
            visited_el[ce] = true;
            loop_eids.push(ce);
            loop_area += q_edges[ce].area;
            if q_edges[ce].is_crease_or_bdy {
                touches_irreg_or_bdy = true;
            }

            let (tv, slot_tv) = other_end(ce, fv);
            if is_irreg[tv] || on_bdy[tv] {
                touches_irreg_or_bdy = true;
            }
            let next_e = edge_opp[ce][slot_tv];
            let closes_at_pin = tv == start_from_v && next_e == NONE;
            let closes_here =
                closes_at_pin || (is_closed && next_e == start_eid && tv == start_from_v);
            if closes_at_pin {
                is_closed = true;
            }
            if !closes_here {
                if vert_seen_stamp[tv] == el_stamp {
                    si_conflict = true;
                }
                vert_seen_stamp[tv] = el_stamp;
                loop_pts.push(mesh.verts[tv]);
                loop_vnorms.push(v_norm[tv]);
            }
            if next_e == NONE || visited_el[next_e] {
                if next_e != start_eid {
                    is_closed = false;
                }
                break;
            }
            ce = next_e;
            fv = tv;
        }

        if touches_irreg_or_bdy {
            for &le in &loop_eids {
                is_separatrix_edge[le] = true;
            }
        }
        total_el_area += loop_area;
        let ind = curve_rotation_index(&loop_pts, &loop_vnorms, is_closed);
        if !si_conflict && ind <= 1.05 {
            simple_el_area += loop_area;
        }
    }

    let edge_loop_simplicity = if total_el_area > 1e-16 {
        (simple_el_area / total_el_area).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Base-complex chart count `N_c`: connected components of quads across non-separatrix, non-crease edges
    let mut parent: Vec<usize> = (0..q_cnt).collect();
    let find_root = |mut x: usize, p: &mut [usize]| -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    };
    for (eid, e) in q_edges.iter().enumerate() {
        if e.q1 != NONE && !e.is_crease_or_bdy && !is_separatrix_edge[eid] {
            let r0 = find_root(e.q0, &mut parent);
            let r1 = find_root(e.q1, &mut parent);
            if r0 != r1 {
                parent[r1] = r0;
            }
        }
    }
    let chart_count = (0..q_cnt).filter(|&qi| parent[qi] == qi).count();

    QuadLayoutMetrics {
        face_loop_simplicity,
        edge_loop_simplicity,
        loop_simplicity: face_loop_simplicity.min(edge_loop_simplicity),
        chart_count,
        irregular_verts,
        scaled_jacobian_min: sj_min,
        scaled_jacobian_mean: sj_sum / (q_cnt as f64),
    }
}

/// Count non-manifold edges (undirected edges shared by > 2 faces) on the resulting mixed quad/tri mesh.
fn count_polygon_non_manifold(
    quads: &[QuadFace],
    residual_tris: &[usize],
    tris: &[[usize; 3]],
) -> usize {
    let mut edges: Vec<u64> = Vec::with_capacity(quads.len() * 4 + residual_tris.len() * 3);
    let mut push_edge = |u: usize, v: usize| {
        edges.push(edge_key_u64(u, v));
    };
    for q in quads {
        for k in 0..4 {
            push_edge(q.verts[k], q.verts[(k + 1) & 3]);
        }
    }
    for &ti in residual_tris {
        let t = tris[ti];
        for k in 0..3 {
            push_edge(t[k], t[(k + 1) % 3]);
        }
    }
    edges.sort_unstable();
    let mut nm = 0usize;
    let mut i = 0usize;
    while i < edges.len() {
        let k = edges[i];
        let mut j = i + 1;
        while j < edges.len() && edges[j] == k {
            j += 1;
        }
        if j - i > 2 {
            nm += 1;
        }
        i = j;
    }
    nm
}

/// Check whether `mesh.uvs` holds an actual authored parameterization rather than constant `(0, 0)`
/// placeholder attributes written by untextured `.glb` exporters.
fn has_nontrivial_uvs(mesh: &Mesh) -> bool {
    if !mesh.has_uvs() {
        return false;
    }
    let Some(first) = mesh.uvs.first().map(|u| u[0]) else {
        return false;
    };
    mesh.uvs
        .iter()
        .any(|tri_uv| tri_uv.iter().any(|&uv| uv_dist_sq(uv, first) > 1e-10))
}

/// Check if a quad's stored source UV corners remain continuous across the merged diagonal on `mesh`.
pub fn quad_uvs_continuous(mesh: &Mesh, q: &QuadFace) -> bool {
    if !mesh.has_uvs() {
        return true;
    }
    let [t0, t1] = q.src_tris;
    if t0 >= mesh.tris.len() || t1 >= mesh.tris.len() {
        return false;
    }
    let tri0 = mesh.tris[t0];
    let tri1 = mesh.tris[t1];
    for &(u, v) in &[(q.verts[0], q.verts[2]), (q.verts[1], q.verts[3])] {
        if let Some((ku0, kv0, _)) = find_directed_edge(tri0, u, v) {
            let eu = tri0[ku0];
            let ev = tri0[kv0];
            if let Some((kv1, ku1, _)) = find_exact_directed_edge(tri1, ev, eu) {
                return uv_dist_sq(mesh.uvs[t0][ku0], mesh.uvs[t1][ku1]) <= 1e-8
                    && uv_dist_sq(mesh.uvs[t0][kv0], mesh.uvs[t1][kv1]) <= 1e-8;
            }
        }
    }
    false
}

// ============================================================================
// Analytic Surface Detection, Fan Conditioning, 4-RoSy & Winslow Fairing
// ============================================================================

#[inline]
fn edge_key_u64(u: usize, v: usize) -> u64 {
    let (lo, hi) = if u < v {
        (u as u64, v as u64)
    } else {
        (v as u64, u as u64)
    };
    (lo << 32) | hi
}

/// Return existing `Mesh::surfaces` (from Sculta `.glb`) or auto-detect analytical Planes &
/// circular Cylinders on smooth dihedral patches of raw `.stl`/`.obj`/`.ply` meshes in < 1 ms.
pub(crate) fn infer_analytic_surfaces(
    mesh: &Mesh,
    crease_deg: f64,
) -> (Vec<AnalyticSurface>, Vec<Option<SurfaceRef>>) {
    if mesh.has_surfaces() {
        return (mesh.surfaces.clone(), mesh.tri_surface.clone());
    }
    let nf = mesh.tris.len();
    if nf == 0 {
        return (Vec::new(), Vec::new());
    }

    let cos_smooth = crease_deg.max(36.5).clamp(10.0, 45.0).to_radians().cos();
    let has_mats = mesh.has_materials();
    let has_parts = mesh.has_parts();

    let mut f_norm = Vec::with_capacity(nf);
    let mut f_area = Vec::with_capacity(nf);
    for &t in &mesh.tris {
        let cr = (mesh.verts[t[1]] - mesh.verts[t[0]]).cross(mesh.verts[t[2]] - mesh.verts[t[0]]);
        let l = cr.len();
        f_area.push(0.5 * l);
        f_norm.push(if l > 1e-14 {
            cr / l
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        });
    }

    let mut he: Vec<(u64, usize)> = Vec::with_capacity(nf * 3);
    for (ti, &t) in mesh.tris.iter().enumerate() {
        he.push((edge_key_u64(t[0], t[1]), ti));
        he.push((edge_key_u64(t[1], t[2]), ti));
        he.push((edge_key_u64(t[2], t[0]), ti));
    }
    he.sort_unstable_by_key(|&(k, _)| k);

    let mut nbrs: Vec<Vec<usize>> = vec![Vec::new(); nf];
    let mut idx = 0usize;
    while idx < he.len() {
        let k = he[idx].0;
        let mut j = idx + 1;
        while j < he.len() && he[j].0 == k {
            j += 1;
        }
        if j - idx == 2 {
            let t0 = he[idx].1;
            let t1 = he[idx + 1].1;
            if (!has_mats || mesh.tri_mat[t0] == mesh.tri_mat[t1])
                && (!has_parts || mesh.tri_part[t0] == mesh.tri_part[t1])
                && f_norm[t0].dot(f_norm[t1]) >= cos_smooth
            {
                nbrs[t0].push(t1);
                nbrs[t1].push(t0);
            }
        }
        idx = j;
    }

    let mut surfs: Vec<AnalyticSurface> = Vec::new();
    let mut tri_surfs: Vec<Option<SurfaceRef>> = vec![None; nf];
    let mut seen = vec![false; nf];
    let mut queue = VecDeque::new();
    let mesh_diag = mesh.aabb().diagonal().max(1e-6);

    let mut commit_surface = |surf: AnalyticSurface, same_sense: bool, tris_sub: &[usize]| {
        if let Ok(sid) = u16::try_from(surfs.len()) {
            surfs.push(surf);
            let sr = Some(SurfaceRef::new(sid, same_sense));
            for &ti in tris_sub {
                tri_surfs[ti] = sr;
            }
        }
    };

    for seed in 0..nf {
        if seen[seed] || f_area[seed] <= 1e-14 {
            continue;
        }
        seen[seed] = true;
        queue.clear();
        queue.push_back(seed);
        let mut patch = Vec::new();
        while let Some(ti) = queue.pop_front() {
            patch.push(ti);
            for &nb in &nbrs[ti] {
                if !seen[nb] && f_area[nb] > 1e-14 {
                    seen[nb] = true;
                    queue.push_back(nb);
                }
            }
        }

        let a_sum: f64 = patch.iter().map(|&ti| f_area[ti]).sum();
        if a_sum <= 1e-14 {
            continue;
        }

        if let Some((surf, same_sense)) =
            try_fit_single_analytic_patch(&patch, mesh, &f_norm, &f_area, mesh_diag, 1.0)
        {
            commit_surface(surf, same_sense, &patch);
            continue;
        }

        // Smooth patch spans multiple C^1-tangent primitives (e.g. `box_fillet.stl` flat walls +
        // 90° cylindrical corner fillets, or a cylinder tangent to a dome/torus elbow):
        // Step C1: Peel maximal coplanar CAD flat walls first (`>= 6.5%` patch area or `>= 10` tris).
        if patch.len() < 8 {
            continue;
        }
        let mut in_patch_unclaimed = fx_map::<usize, bool>(patch.len() * 2);
        for &ti in &patch {
            in_patch_unclaimed.insert(ti, true);
        }

        let mut ordered = patch.clone();
        ordered.sort_by(|&a, &b| f_area[b].total_cmp(&f_area[a]));
        for &t_seed in &ordered {
            if !in_patch_unclaimed.get(&t_seed).copied().unwrap_or(false) {
                continue;
            }
            let n_seed = f_norm[t_seed];
            let has_coplanar_nb = nbrs[t_seed].iter().any(|&nb| {
                in_patch_unclaimed.get(&nb).copied().unwrap_or(false)
                    && f_norm[nb].dot(n_seed) >= 0.9995
            });
            if !has_coplanar_nb {
                continue;
            }
            let p_seed = mesh.verts[mesh.tris[t_seed][0]];
            let plane_tol = 1e-3 * mesh_diag;
            let mut grown = Vec::new();
            let mut visited = fx_map::<usize, bool>(32);
            visited.insert(t_seed, true);
            queue.clear();
            queue.push_back(t_seed);
            let mut n_acc = Vec3::ZERO;
            let mut c_acc = Vec3::ZERO;
            let mut g_area = 0.0_f64;

            while let Some(cur) = queue.pop_front() {
                grown.push(cur);
                let a = f_area[cur];
                let t = mesh.tris[cur];
                n_acc = n_acc + f_norm[cur] * a;
                c_acc =
                    c_acc + (mesh.verts[t[0]] + mesh.verts[t[1]] + mesh.verts[t[2]]) * (a / 3.0);
                g_area += a;
                for &nb in &nbrs[cur] {
                    if !in_patch_unclaimed.get(&nb).copied().unwrap_or(false)
                        || visited.contains_key(&nb)
                    {
                        continue;
                    }
                    if f_norm[nb].dot(n_seed) >= 0.9985
                        && mesh.tris[nb]
                            .iter()
                            .all(|&vi| (mesh.verts[vi] - p_seed).dot(n_seed).abs() <= plane_tol)
                    {
                        visited.insert(nb, true);
                        queue.push_back(nb);
                    }
                }
            }
            if grown.len() >= 2
                && (g_area >= 0.065 * a_sum || grown.len() >= 10)
                && n_acc.len_sq() > 1e-16
            {
                let n_avg = n_acc.norm();
                let origin = c_acc / g_area;
                let exact_ok = grown.iter().all(|&ti| {
                    f_norm[ti].dot(n_avg) >= 0.9980
                        && mesh.tris[ti]
                            .iter()
                            .all(|&vi| (mesh.verts[vi] - origin).dot(n_avg).abs() <= plane_tol)
                });
                if exact_ok {
                    for &ti in &grown {
                        in_patch_unclaimed.insert(ti, false);
                    }
                    commit_surface(
                        AnalyticSurface::Plane {
                            origin,
                            normal: n_avg,
                            ref_dir: ortho_ref_dir(n_avg, None),
                        },
                        true,
                        &grown,
                    );
                }
            }
        }

        // Step C2: Partition remaining unclaimed triangles into connected sub-patches and fit quadrics!
        let mut rem_comps: Vec<Vec<usize>> = Vec::new();
        for &ti in &patch {
            if !in_patch_unclaimed.get(&ti).copied().unwrap_or(false) {
                continue;
            }
            in_patch_unclaimed.insert(ti, false);
            queue.clear();
            queue.push_back(ti);
            let mut comp = Vec::new();
            while let Some(cur) = queue.pop_front() {
                comp.push(cur);
                for &nb in &nbrs[cur] {
                    if in_patch_unclaimed.get(&nb).copied().unwrap_or(false) {
                        in_patch_unclaimed.insert(nb, false);
                        queue.push_back(nb);
                    }
                }
            }
            rem_comps.push(comp);
        }

        for rem_comp in rem_comps {
            if rem_comp.len() < 6 {
                continue;
            }
            if let Some((surf, same_sense)) =
                try_fit_single_analytic_patch(&rem_comp, mesh, &f_norm, &f_area, mesh_diag, 1.0)
            {
                commit_surface(surf, same_sense, &rem_comp);
                continue;
            }

            // Step C3: Curved-to-curved C^1 transition (e.g. Cylinder tangent to Dome or Torus elbow):
            // seed 3-ring local neighborhoods with tight tolerance (`0.65x`) and flood-fill matching quadrics!
            if rem_comp.len() < 16 {
                continue;
            }
            let rem_area: f64 = rem_comp.iter().map(|&ti| f_area[ti]).sum();
            let mut rem_free = fx_map::<usize, bool>(rem_comp.len() * 2);
            for &ti in &rem_comp {
                rem_free.insert(ti, true);
            }
            let mut seeds = rem_comp.clone();
            seeds.sort_by(|&a, &b| f_area[b].total_cmp(&f_area[a]));
            let mut tried = 0usize;
            for &s_tri in &seeds {
                if tried >= 6 {
                    break;
                }
                if !rem_free.get(&s_tri).copied().unwrap_or(false) {
                    continue;
                }
                tried += 1;
                let mut ring_tris = Vec::with_capacity(48);
                let mut r_dist = fx_map::<usize, u8>(64);
                r_dist.insert(s_tri, 0);
                queue.clear();
                queue.push_back(s_tri);
                while let Some(cur) = queue.pop_front() {
                    ring_tris.push(cur);
                    let d = r_dist[&cur];
                    if d >= 3 || ring_tris.len() >= 56 {
                        continue;
                    }
                    for &nb in &nbrs[cur] {
                        if rem_free.get(&nb).copied().unwrap_or(false) && !r_dist.contains_key(&nb)
                        {
                            r_dist.insert(nb, d + 1);
                            queue.push_back(nb);
                        }
                    }
                }
                if ring_tris.len() < 10 {
                    continue;
                }
                let Some((q_surf, same_sense)) = try_fit_single_analytic_patch(
                    &ring_tris, mesh, &f_norm, &f_area, mesh_diag, 0.65,
                ) else {
                    continue;
                };
                if matches!(q_surf, AnalyticSurface::Plane { .. }) {
                    continue;
                }
                let tol_dist = match q_surf {
                    AnalyticSurface::Cylinder { radius, .. }
                    | AnalyticSurface::Sphere { radius, .. } => 0.020 * radius,
                    AnalyticSurface::Torus { minor_radius, .. } => 0.024 * minor_radius,
                    AnalyticSurface::Cone { .. } => 0.012 * mesh_diag,
                    AnalyticSurface::Plane { .. } => 1e-3 * mesh_diag,
                };
                let mut grown_q = Vec::new();
                let mut g_vis = fx_map::<usize, bool>(rem_comp.len());
                let mut g_area = 0.0_f64;
                queue.clear();
                for &rt in &ring_tris {
                    g_vis.insert(rt, true);
                    queue.push_back(rt);
                }
                while let Some(cur) = queue.pop_front() {
                    grown_q.push(cur);
                    g_area += f_area[cur];
                    for &nb in &nbrs[cur] {
                        if !rem_free.get(&nb).copied().unwrap_or(false) || g_vis.contains_key(&nb) {
                            continue;
                        }
                        let t = mesh.tris[nb];
                        let tc =
                            (mesh.verts[t[0]] + mesh.verts[t[1]] + mesh.verts[t[2]]) * (1.0 / 3.0);
                        let v_ok = t
                            .iter()
                            .all(|&vi| q_surf.signed_distance(mesh.verts[vi]).abs() <= tol_dist);
                        let n_ok = f_norm[nb].dot(q_surf.oriented_normal(tc, same_sense)) >= 0.92;
                        if v_ok && n_ok {
                            g_vis.insert(nb, true);
                            queue.push_back(nb);
                        }
                    }
                }
                if grown_q.len() >= 10 && g_area >= 0.16 * rem_area {
                    for &gt in &grown_q {
                        rem_free.insert(gt, false);
                    }
                    commit_surface(q_surf, same_sense, &grown_q);
                }
            }
            // Final pass: check if the leftover unclaimed subset of `rem_comp` now fits a single quadric!
            let leftover: Vec<usize> = rem_comp
                .into_iter()
                .filter(|ti| rem_free.get(ti).copied().unwrap_or(false))
                .collect();
            if leftover.len() >= 8 {
                if let Some((surf, same_sense)) =
                    try_fit_single_analytic_patch(&leftover, mesh, &f_norm, &f_area, mesh_diag, 1.0)
                {
                    commit_surface(surf, same_sense, &leftover);
                }
            }
        }
    }

    (surfs, tri_surfs)
}

fn try_fit_single_analytic_patch(
    patch: &[usize],
    mesh: &Mesh,
    f_norm: &[Vec3],
    f_area: &[f64],
    mesh_diag: f64,
    rel_tol_scale: f64,
) -> Option<(AnalyticSurface, bool)> {
    let mut n_sum = Vec3::ZERO;
    let mut c_sum = Vec3::ZERO;
    let mut a_sum = 0.0_f64;
    let mut p_verts: Vec<usize> = Vec::with_capacity(patch.len() * 3);
    for &ti in patch {
        let t = mesh.tris[ti];
        let a = f_area[ti];
        n_sum = n_sum + f_norm[ti] * a;
        c_sum = c_sum + (mesh.verts[t[0]] + mesh.verts[t[1]] + mesh.verts[t[2]]) * (a / 3.0);
        a_sum += a;
        p_verts.extend_from_slice(&t);
    }
    if a_sum <= 1e-14 {
        return None;
    }
    p_verts.sort_unstable();
    p_verts.dedup();

    // 1. Exact Plane test
    if n_sum.len_sq() > 1e-16 {
        let n_avg = n_sum.norm();
        let origin = c_sum / a_sum;
        let plane_tol = 1e-3 * mesh_diag * rel_tol_scale;
        let all_coplanar = patch.iter().all(|&ti| f_norm[ti].dot(n_avg) >= 0.9985)
            && p_verts
                .iter()
                .all(|&vi| (mesh.verts[vi] - origin).dot(n_avg).abs() <= plane_tol);
        if all_coplanar {
            return Some((
                AnalyticSurface::Plane {
                    origin,
                    normal: n_avg,
                    ref_dir: ortho_ref_dir(n_avg, None),
                },
                true,
            ));
        }
    }

    // 2. Circular Cylinder test (area-weighted normal covariance orthogonal to cylinder axis)
    if patch.len() >= 6 && p_verts.len() >= 8 {
        let mut cov_n = [[0.0_f64; 3]; 3];
        for &ti in patch {
            let n = f_norm[ti];
            let w = f_area[ti];
            let nr = [n.x, n.y, n.z];
            for r in 0..3 {
                for c in 0..3 {
                    cov_n[r][c] += w * nr[r] * nr[c];
                }
            }
        }
        let n_axes = sym_eigen_axes_3x3(cov_n);
        let cyl_axis = n_axes[2];
        let mut ortho_area = 0.0_f64;
        let mut hard_fail = false;
        for &ti in patch {
            let d = f_norm[ti].dot(cyl_axis).abs();
            if d > 0.24 {
                hard_fail = true;
                break;
            }
            if d <= 0.075 {
                ortho_area += f_area[ti];
            }
        }
        if !hard_fail && ortho_area >= 0.985 * a_sum {
            let u_ax = ortho_ref_dir(cyl_axis, None);
            let v_ax = cyl_axis.cross(u_ax).norm();
            let ref_p = mesh.verts[p_verts[0]];
            if let Some((cx, cy, radius)) = fit_circle_2d(&p_verts, &mesh.verts, ref_p, u_ax, v_ax)
            {
                if radius > 1e-4 * mesh_diag && radius < 50.0 * mesh_diag {
                    let origin = ref_p + u_ax * cx + v_ax * cy;
                    let max_rad_err = p_verts
                        .iter()
                        .map(|&vi| {
                            let d = mesh.verts[vi] - origin;
                            let r = (d - cyl_axis * d.dot(cyl_axis)).len();
                            (r - radius).abs()
                        })
                        .fold(0.0_f64, f64::max);
                    if max_rad_err <= 0.022 * radius * rel_tol_scale {
                        let mut pos_area = 0.0_f64;
                        let mut neg_area = 0.0_f64;
                        let mut sense_ok = true;
                        for &ti in patch {
                            let t = mesh.tris[ti];
                            let tc = (mesh.verts[t[0]] + mesh.verts[t[1]] + mesh.verts[t[2]])
                                * (1.0 / 3.0);
                            let d = tc - origin;
                            let rv = d - cyl_axis * d.dot(cyl_axis);
                            if rv.len_sq() <= 1e-20 {
                                sense_ok = false;
                                break;
                            }
                            let dot = f_norm[ti].dot(rv.norm());
                            if dot >= 0.93 {
                                pos_area += f_area[ti];
                            } else if dot <= -0.93 {
                                neg_area += f_area[ti];
                            } else if dot.abs() < 0.80 {
                                sense_ok = false;
                                break;
                            }
                        }
                        if sense_ok
                            && ((pos_area >= 0.985 * a_sum && neg_area == 0.0)
                                || (neg_area >= 0.985 * a_sum && pos_area == 0.0))
                        {
                            return Some((
                                AnalyticSurface::Cylinder {
                                    origin,
                                    axis: cyl_axis,
                                    ref_dir: u_ax,
                                    radius,
                                },
                                pos_area >= neg_area,
                            ));
                        }
                    }
                }
            }
        }
    }

    // 3. Exact Sphere test (`|p - center| = R` and `n || (p - center)`)
    if patch.len() >= 8 && p_verts.len() >= 8 {
        if let Some((center, radius)) = fit_sphere_3d(&p_verts, &mesh.verts) {
            if radius > 1e-4 * mesh_diag && radius < 50.0 * mesh_diag {
                let max_err = p_verts
                    .iter()
                    .map(|&vi| ((mesh.verts[vi] - center).len() - radius).abs())
                    .fold(0.0_f64, f64::max);
                if max_err <= 0.024 * radius * rel_tol_scale {
                    let mut pos_area = 0.0_f64;
                    let mut neg_area = 0.0_f64;
                    let mut normals_ok = true;
                    for &ti in patch {
                        let t = mesh.tris[ti];
                        let tc =
                            (mesh.verts[t[0]] + mesh.verts[t[1]] + mesh.verts[t[2]]) * (1.0 / 3.0);
                        let d = tc - center;
                        if d.len_sq() <= 1e-20 {
                            normals_ok = false;
                            break;
                        }
                        let dot = f_norm[ti].dot(d.norm());
                        if dot >= 0.935 {
                            pos_area += f_area[ti];
                        } else if dot <= -0.935 {
                            neg_area += f_area[ti];
                        } else if dot.abs() < 0.82 {
                            normals_ok = false;
                            break;
                        }
                    }
                    if normals_ok
                        && ((pos_area >= 0.985 * a_sum && neg_area == 0.0)
                            || (neg_area >= 0.985 * a_sum && pos_area == 0.0))
                    {
                        let axis = Vec3::new(0.0, 0.0, 1.0);
                        return Some((
                            AnalyticSurface::Sphere {
                                center,
                                axis,
                                ref_dir: ortho_ref_dir(axis, None),
                                radius,
                            },
                            pos_area >= neg_area,
                        ));
                    }
                }
            }
        }
    }

    // 4. Right Circular Cone test (Gauss normals satisfy `n . axis = const`, tangent planes meet at apex)
    if patch.len() >= 8 && p_verts.len() >= 8 {
        if let Some(res) = fit_cone_3d(
            patch,
            &p_verts,
            &mesh.tris,
            &mesh.verts,
            f_norm,
            f_area,
            mesh_diag,
            rel_tol_scale,
        ) {
            return Some(res);
        }
    }

    // 5. Circular Torus test (Plücker normal-line revolution axis + Kasa meridian circle)
    if patch.len() >= 10 && p_verts.len() >= 10 {
        if let Some(res) = fit_torus_3d(
            patch,
            &p_verts,
            &mesh.tris,
            &mesh.verts,
            f_norm,
            f_area,
            mesh_diag,
            rel_tol_scale,
        ) {
            return Some(res);
        }
    }

    None
}

/// Orthonormal eigenvectors `[e_max, e_mid, e_min]` of a symmetric `3x3` matrix sorted by descending eigenvalue.
fn sym_eigen_axes_3x3(mut a: [[f64; 3]; 3]) -> [Vec3; 3] {
    let default = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    ];
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..18 {
        let pairs = [(0, 1), (0, 2), (1, 2)];
        let (mut p, mut q, mut max_off) = (0, 1, 0.0);
        for &(i, j) in &pairs {
            let val = a[i][j].abs();
            if val > max_off {
                max_off = val;
                p = i;
                q = j;
            }
        }
        if max_off < 1e-13 {
            break;
        }
        let tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
        }
        for v_row in &mut v {
            let vrp = v_row[p];
            let vrq = v_row[q];
            v_row[p] = c * vrp - s * vrq;
            v_row[q] = s * vrp + c * vrq;
        }
    }
    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| a[j][j].total_cmp(&a[i][i]));
    let mut axes = [Vec3::ZERO; 3];
    for (k, &col) in order.iter().enumerate() {
        let ax = Vec3::new(v[0][col], v[1][col], v[2][col]).norm();
        axes[k] = if ax.len_sq() > 1e-12 { ax } else { default[k] };
    }
    axes
}

fn solve_linear_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for (row, a_row) in a.iter().enumerate().skip(col + 1) {
            if a_row[col].abs() > best {
                best = a_row[col].abs();
                piv = row;
            }
        }
        if best <= 1e-14 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let inv = 1.0 / a[col][col];
        for r in (col + 1)..3 {
            let f = a[r][col] * inv;
            for c in col..3 {
                a[r][c] -= f * a[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0; 3];
    for i in (0..3).rev() {
        let mut s = b[i];
        for j in (i + 1)..3 {
            s -= a[i][j] * x[j];
        }
        x[i] = s / a[i][i];
        if !x[i].is_finite() {
            return None;
        }
    }
    Some(x)
}

fn solve_linear_4x4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for col in 0..4 {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for (row, a_row) in a.iter().enumerate().skip(col + 1) {
            if a_row[col].abs() > best {
                best = a_row[col].abs();
                piv = row;
            }
        }
        if best <= 1e-15 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let inv = 1.0 / a[col][col];
        for r in (col + 1)..4 {
            let f = a[r][col] * inv;
            for c in col..4 {
                a[r][c] -= f * a[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0; 4];
    for i in (0..4).rev() {
        let mut s = b[i];
        for j in (i + 1)..4 {
            s -= a[i][j] * x[j];
        }
        x[i] = s / a[i][i];
        if !x[i].is_finite() {
            return None;
        }
    }
    Some(x)
}

fn fit_sphere_3d(v_idxs: &[usize], verts: &[Vec3]) -> Option<(Vec3, f64)> {
    if v_idxs.len() < 6 {
        return None;
    }
    let inv_n = 1.0 / (v_idxs.len() as f64);
    let mut mc = Vec3::ZERO;
    for &vi in v_idxs {
        mc = mc + verts[vi];
    }
    mc = mc * inv_n;

    let mut ata = [[0.0_f64; 4]; 4];
    let mut atb = [0.0_f64; 4];
    for &vi in v_idxs {
        let q = verts[vi] - mc;
        let row = [2.0 * q.x, 2.0 * q.y, 2.0 * q.z, 1.0];
        let rhs = q.len_sq();
        for r in 0..4 {
            atb[r] += row[r] * rhs;
            for c in 0..4 {
                ata[r][c] += row[r] * row[c];
            }
        }
    }
    let sol = solve_linear_4x4(ata, atb)?;
    let c_rel = Vec3::new(sol[0], sol[1], sol[2]);
    let r2 = sol[3] + c_rel.len_sq();
    if r2 <= 1e-18 || !r2.is_finite() {
        return None;
    }
    Some((mc + c_rel, r2.sqrt()))
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal right-circular cone fitter takes precomputed patch normals and areas"
)]
fn fit_cone_3d(
    patch: &[usize],
    v_idxs: &[usize],
    tris: &[[usize; 3]],
    verts: &[Vec3],
    f_norm: &[Vec3],
    f_area: &[f64],
    mesh_diag: f64,
    rel_tol_scale: f64,
) -> Option<(AnalyticSurface, bool)> {
    let mut mc = Vec3::ZERO;
    for &vi in v_idxs {
        mc = mc + verts[vi];
    }
    mc = mc * (1.0 / v_idxs.len() as f64);

    let mut m_mat = [[0.0_f64; 3]; 3];
    let mut rhs_n = [0.0_f64; 3];
    let mut rhs_p = [0.0_f64; 3];
    let mut a_sum = 0.0_f64;
    for &ti in patch {
        let n = f_norm[ti];
        let w = f_area[ti];
        a_sum += w;
        let t = tris[ti];
        let tc = (verts[t[0]] + verts[t[1]] + verts[t[2]]) * (1.0 / 3.0) - mc;
        let ndottc = n.dot(tc);
        let nr = [n.x, n.y, n.z];
        for r in 0..3 {
            rhs_n[r] += w * nr[r];
            rhs_p[r] += w * ndottc * nr[r];
            for c in 0..3 {
                m_mat[r][c] += w * nr[r] * nr[c];
            }
        }
    }
    if a_sum <= 1e-14 {
        return None;
    }
    let v_sol = solve_linear_3x3(m_mat, rhs_n)?;
    let p_sol = solve_linear_3x3(m_mat, rhs_p)?;
    let v_vec = Vec3::new(v_sol[0], v_sol[1], v_sol[2]);
    let v_len = v_vec.len();
    // `sin(semi_angle) = 1 / |v_vec|`; require genuine cone angle in `[2.5°, 86°]`
    if !v_len.is_finite() || !(1.0025..=23.0).contains(&v_len) {
        return None;
    }
    let semi_angle = (1.0 / v_len).asin();
    let apex = mc + Vec3::new(p_sol[0], p_sol[1], p_sol[2]);
    let a_raw = v_vec / v_len;
    let axis = if (mc - apex).dot(a_raw) >= 0.0 {
        a_raw
    } else {
        -a_raw
    };
    let cone = AnalyticSurface::Cone {
        origin: apex,
        axis,
        ref_dir: ortho_ref_dir(axis, None),
        base_radius: 0.0,
        semi_angle,
    };
    if !cone.is_valid() {
        return None;
    }
    let mut max_r = 0.0_f64;
    let mut max_err = 0.0_f64;
    for &vi in v_idxs {
        let p = verts[vi];
        let d = p - apex;
        let z = d.dot(axis);
        if z < -1e-3 * mesh_diag {
            return None;
        }
        let r = (d - axis * z).len();
        max_r = max_r.max(r);
        max_err = max_err.max(cone.signed_distance(p).abs());
    }
    if max_r <= 1e-4 * mesh_diag || max_err > 0.024 * max_r * rel_tol_scale {
        return None;
    }
    let mut pos_area = 0.0_f64;
    let mut neg_area = 0.0_f64;
    for &ti in patch {
        let t = tris[ti];
        let tc = (verts[t[0]] + verts[t[1]] + verts[t[2]]) * (1.0 / 3.0);
        let un = cone.unit_normal(tc);
        let dot = f_norm[ti].dot(un);
        if dot >= 0.94 {
            pos_area += f_area[ti];
        } else if dot <= -0.94 {
            neg_area += f_area[ti];
        } else if dot.abs() < 0.82 {
            return None;
        }
    }
    if (pos_area >= 0.985 * a_sum && neg_area == 0.0)
        || (neg_area >= 0.985 * a_sum && pos_area == 0.0)
    {
        Some((cone, pos_area >= neg_area))
    } else {
        None
    }
}

/// Estimate the revolution axis of any full or partial surface of revolution (such as a `90°`
/// `arc_tube` elbow with an asymmetric tap hole) via Plücker normal-line Schur complement:
/// minimizes `sum_i w_i (((p_i - mc) x n_i) . omega + n_i . c)^2` over `|omega| = 1, c in R^3`.
fn estimate_plucker_revolution_axes(
    patch: &[usize],
    tris: &[[usize; 3]],
    verts: &[Vec3],
    f_norm: &[Vec3],
    f_area: &[f64],
    mesh_diag: f64,
) -> [Vec3; 3] {
    let inv_s = 1.0 / mesh_diag.max(1e-6);
    let mut a_sum = 0.0_f64;
    let mut mc = Vec3::ZERO;
    for &ti in patch {
        let t = tris[ti];
        let w = f_area[ti];
        mc = mc + (verts[t[0]] + verts[t[1]] + verts[t[2]]) * (w / 3.0);
        a_sum += w;
    }
    if a_sum <= 1e-16 {
        return [Vec3::ZERO; 3];
    }
    mc = mc / a_sum;

    let mut m_ww = [[0.0_f64; 3]; 3];
    let mut m_wc = [[0.0_f64; 3]; 3];
    let mut m_cc = [[0.0_f64; 3]; 3];
    for &ti in patch {
        let t = tris[ti];
        let w = f_area[ti] / a_sum;
        let p = ((verts[t[0]] + verts[t[1]] + verts[t[2]]) * (1.0 / 3.0) - mc) * inv_s;
        let n = f_norm[ti];
        let m = p.cross(n);
        let mv = [m.x, m.y, m.z];
        let nv = [n.x, n.y, n.z];
        for r in 0..3 {
            for c in 0..3 {
                m_ww[r][c] += w * mv[r] * mv[c];
                m_wc[r][c] += w * mv[r] * nv[c];
                m_cc[r][c] += w * nv[r] * nv[c];
            }
        }
    }
    for (d, row) in m_cc.iter_mut().enumerate() {
        row[d] += 1e-10;
    }

    // Columns of `K = M_cc^{-1} * M_wc^T`
    let mut k_cols = [[0.0_f64; 3]; 3];
    for col in 0..3 {
        let rhs = [m_wc[col][0], m_wc[col][1], m_wc[col][2]];
        let Some(sol) = solve_linear_3x3(m_cc, rhs) else {
            return [Vec3::ZERO; 3];
        };
        k_cols[col] = sol;
    }

    // Schur complement `S[r][c] = M_ww[r][c] - sum_k M_wc[r][k] * K[c][k]`
    let mut schur = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let mut sub = 0.0_f64;
            for k in 0..3 {
                sub += m_wc[r][k] * k_cols[c][k];
            }
            schur[r][c] = m_ww[r][c] - sub;
        }
    }
    for r in 0..3 {
        for c in (r + 1)..3 {
            let sym = 0.5 * (schur[r][c] + schur[c][r]);
            schur[r][c] = sym;
            schur[c][r] = sym;
        }
    }
    let eigs = sym_eigen_axes_3x3(schur);
    // Return smallest-eigenvalue axis first!
    [eigs[2], eigs[1], eigs[0]]
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal circular torus fitter takes precomputed patch normals and areas"
)]
fn fit_torus_3d(
    patch: &[usize],
    v_idxs: &[usize],
    tris: &[[usize; 3]],
    verts: &[Vec3],
    f_norm: &[Vec3],
    f_area: &[f64],
    mesh_diag: f64,
    rel_tol_scale: f64,
) -> Option<(AnalyticSurface, bool)> {
    let a_sum: f64 = patch.iter().map(|&ti| f_area[ti]).sum();
    if a_sum <= 1e-14 {
        return None;
    }
    let pl_axes = estimate_plucker_revolution_axes(patch, tris, verts, f_norm, f_area, mesh_diag);
    let mut v_pts: Vec<Vec3> = v_idxs.iter().map(|&vi| verts[vi]).collect();
    let v_axes = pca_axes(&v_pts);
    v_pts.clear();
    for &ti in patch {
        v_pts.push(f_norm[ti]);
        v_pts.push(-f_norm[ti]);
    }
    let n_axes = pca_axes(&v_pts);
    let cand_axes = [
        pl_axes[0], pl_axes[1], pl_axes[2], v_axes[2], v_axes[0], v_axes[1], n_axes[2], n_axes[0],
        n_axes[1],
    ];

    let ref_p = verts[v_idxs[0]];
    for raw_ax in cand_axes {
        if raw_ax.len_sq() <= 0.25 {
            continue;
        }
        let axis = raw_ax.norm();
        let u_ax = ortho_ref_dir(axis, None);
        let v_ax = axis.cross(u_ax).norm();

        // Every surface normal line on a surface of revolution passes through the 2D axis `(cx, cy)`:
        // `(-ny) * (cx - px) + nx * (cy - py) = 0`.
        let mut a00 = 0.0_f64;
        let mut a01 = 0.0_f64;
        let mut a11 = 0.0_f64;
        let mut b0 = 0.0_f64;
        let mut b1 = 0.0_f64;
        for &ti in patch {
            let t = tris[ti];
            let tc = (verts[t[0]] + verts[t[1]] + verts[t[2]]) * (1.0 / 3.0) - ref_p;
            let px = tc.dot(u_ax);
            let py = tc.dot(v_ax);
            let nx = f_norm[ti].dot(u_ax);
            let ny = f_norm[ti].dot(v_ax);
            let n2 = nx * nx + ny * ny;
            if n2 <= 1e-4 {
                continue;
            }
            let w = f_area[ti];
            let lx = -ny;
            let ly = nx;
            let rhs = lx * px + ly * py;
            a00 += w * lx * lx;
            a01 += w * lx * ly;
            a11 += w * ly * ly;
            b0 += w * lx * rhs;
            b1 += w * ly * rhs;
        }
        let det = a00 * a11 - a01 * a01;
        if det.abs() <= 1e-14 {
            continue;
        }
        let cx = (b0 * a11 - b1 * a01) / det;
        let cy = (a00 * b1 - a01 * b0) / det;
        if !cx.is_finite() || !cy.is_finite() || cx.hypot(cy) > 50.0 * mesh_diag {
            continue;
        }
        let axis_base = ref_p + u_ax * cx + v_ax * cy;

        // Kasa circle fit in meridian coordinates `(r_xy, z)`
        let rz_pts: Vec<Vec3> = v_idxs
            .iter()
            .map(|&vi| {
                let d = verts[vi] - axis_base;
                let z = d.dot(axis);
                let r_xy = (d - axis * z).len();
                Vec3::new(r_xy, z, 0.0)
            })
            .collect();
        let rz_ids: Vec<usize> = (0..rz_pts.len()).collect();
        let Some((major_r, zc, minor_r)) = fit_circle_2d(
            &rz_ids,
            &rz_pts,
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ) else {
            continue;
        };
        if minor_r <= 1e-4 * mesh_diag
            || major_r <= minor_r + 1e-4 * mesh_diag
            || major_r > 50.0 * mesh_diag
        {
            continue;
        }
        let center = axis_base + axis * zc;
        let torus = AnalyticSurface::Torus {
            center,
            axis,
            ref_dir: u_ax,
            major_radius: major_r,
            minor_radius: minor_r,
        };
        if !torus.is_valid() {
            continue;
        }
        let max_err = v_idxs
            .iter()
            .map(|&vi| torus.signed_distance(verts[vi]).abs())
            .fold(0.0_f64, f64::max);
        if max_err > 0.028 * minor_r * rel_tol_scale {
            continue;
        }
        let mut pos_area = 0.0_f64;
        let mut neg_area = 0.0_f64;
        let mut ok = true;
        for &ti in patch {
            let t = tris[ti];
            let tc = (verts[t[0]] + verts[t[1]] + verts[t[2]]) * (1.0 / 3.0);
            let dot = f_norm[ti].dot(torus.unit_normal(tc));
            if dot >= 0.92 {
                pos_area += f_area[ti];
            } else if dot <= -0.92 {
                neg_area += f_area[ti];
            } else if dot.abs() < 0.80 {
                ok = false;
                break;
            }
        }
        if ok
            && ((pos_area >= 0.985 * a_sum && neg_area == 0.0)
                || (neg_area >= 0.985 * a_sum && pos_area == 0.0))
        {
            return Some((torus, pos_area >= neg_area));
        }
    }
    None
}

/// Algebraic Kasa 2D circle fit `(cx, cy, R)` on projected points `(x_i, y_i)`.
fn fit_circle_2d(
    v_idxs: &[usize],
    verts: &[Vec3],
    origin: Vec3,
    u_ax: Vec3,
    v_ax: Vec3,
) -> Option<(f64, f64, f64)> {
    let n = v_idxs.len() as f64;
    if v_idxs.len() < 4 {
        return None;
    }
    let mut sx = 0.0;
    let mut sy = 0.0;
    for &vi in v_idxs {
        let d = verts[vi] - origin;
        sx += d.dot(u_ax);
        sy += d.dot(v_ax);
    }
    let mx = sx / n;
    let my = sy / n;

    let mut suu = 0.0;
    let mut suv = 0.0;
    let mut svv = 0.0;
    let mut suuu = 0.0;
    let mut svvv = 0.0;
    let mut suvv = 0.0;
    let mut svuu = 0.0;
    for &vi in v_idxs {
        let d = verts[vi] - origin;
        let u = d.dot(u_ax) - mx;
        let v = d.dot(v_ax) - my;
        let u2 = u * u;
        let v2 = v * v;
        suu += u2;
        suv += u * v;
        svv += v2;
        suuu += u2 * u;
        svvv += v2 * v;
        suvv += u * v2;
        svuu += v * u2;
    }
    let det = suu * svv - suv * suv;
    if det.abs() <= 1e-18 {
        return None;
    }
    let rhs_u = 0.5 * (suuu + suvv);
    let rhs_v = 0.5 * (svvv + svuu);
    let uc = (rhs_u * svv - rhs_v * suv) / det;
    let vc = (suu * rhs_v - suv * rhs_u) / det;
    let r2 = uc * uc + vc * vc + (suu + svv) / n;
    if r2 <= 1e-18 || !r2.is_finite() {
        return None;
    }
    Some((mx + uc, my + vc, r2.sqrt()))
}

#[inline]
fn tri_opposite_vert(tri: [usize; 3], u: usize, v: usize) -> Option<usize> {
    for &w in &tri {
        if w != u && w != v {
            return Some(w);
        }
    }
    None
}

/// Clamp curved surface-projection displacement `mid_p - mid_raw` on edge `(u, v)` to at most
/// `max_alt_frac` of the minimum altitude of incident triangles across `(u, v)`, preventing
/// projected bore-rim midpoints from overtaking nearby cap centroids/vertices (`< 1/3` altitude).
fn clamp_edge_midpoint_projection(
    u_p: Vec3,
    v_p: Vec3,
    mid_p: Vec3,
    opp0: Option<Vec3>,
    opp1: Option<Vec3>,
    max_alt_frac: f64,
) -> Vec3 {
    let mid_raw = (u_p + v_p) * 0.5;
    let delta = mid_p - mid_raw;
    let disp = delta.len();
    if disp <= 1e-12 {
        return mid_raw;
    }
    let edge = v_p - u_p;
    let elen = edge.len();
    if elen <= 1e-12 {
        return mid_raw;
    }
    let mut min_alt = f64::INFINITY;
    for opp in [opp0, opp1].into_iter().flatten() {
        let alt = edge.cross(opp - u_p).len() / elen;
        if alt < min_alt {
            min_alt = alt;
        }
    }
    if !min_alt.is_finite() {
        return mid_p;
    }
    let limit = max_alt_frac * min_alt;
    if disp <= limit {
        mid_p
    } else if limit <= 1e-12 {
        mid_raw
    } else {
        mid_raw + delta * (limit / disp)
    }
}

/// Project `p` onto a single analytic surface if `s_opt` is set, two intersecting surfaces (crease curve!)
/// if `s0 != s1`, or `ref_bvh` fallback.
fn project_onto_surface_or_bvh(
    p: Vec3,
    s0: Option<SurfaceRef>,
    s1: Option<SurfaceRef>,
    surfs: &[AnalyticSurface],
    ref_bvh: &TriBvh,
) -> Vec3 {
    match (
        s0.and_then(|r| surfs.get(r.id as usize)),
        s1.and_then(|r| surfs.get(r.id as usize)),
    ) {
        (Some(a), Some(b)) if s0 != s1 => {
            // Alternating projection onto exact surface-surface intersection curve (e.g. cylinder-plane bore rim!)
            let mut cur = p;
            for _ in 0..3 {
                cur = a.project_point(cur);
                cur = b.project_point(cur);
            }
            cur
        }
        (Some(a), _) => a.project_point(p),
        (None, Some(b)) => b.project_point(p),
        (None, None) => ref_bvh
            .closest_point(p)
            .map(|(q, _, _, _)| q)
            .unwrap_or(p),
    }
}

/// Subdivide long anisotropic CSG boolean fan edges (e.g. perforated plates `box | cut(cyl)`)
/// down to characteristic curved-feature spacing while keeping sharp corners & analytic surfaces exact.
fn condition_anisotropic_cad_fans(
    mesh: &mut Mesh,
    ref_bvh: &TriBvh,
    surfs: &[AnalyticSurface],
    tri_surfs: &mut Vec<Option<SurfaceRef>>,
    crease_deg: f64,
    will_subdivide_all_quads: bool,
    target_h: Option<f64>,
) {
    let orig_nf = mesh.tris.len();
    if !(4..=12_000).contains(&orig_nf) {
        return;
    }
    let diag = mesh.aabb().diagonal();
    if diag <= 1e-9 {
        return;
    }

    // Estimate target quad spacing `h_target` from curved-patch edges (or bbox fallback)
    let mut curved_lens: Vec<f64> = Vec::new();
    let mut all_lens: Vec<f64> = Vec::with_capacity(orig_nf * 3);
    let mut sliver_tris = 0usize;
    let has_ts = !surfs.is_empty() && tri_surfs.len() == orig_nf;

    for (ti, &t) in mesh.tris.iter().enumerate() {
        let p0 = mesh.verts[t[0]];
        let p1 = mesh.verts[t[1]];
        let p2 = mesh.verts[t[2]];
        let l0 = (p1 - p0).len();
        let l1 = (p2 - p1).len();
        let l2 = (p0 - p2).len();
        let l_max = l0.max(l1).max(l2);
        let l_min = l0.min(l1).min(l2).max(1e-12);
        if l_max / l_min > 2.8 {
            sliver_tris += 1;
        }
        all_lens.push(l0);
        all_lens.push(l1);
        all_lens.push(l2);
        if has_ts {
            if let Some(sr) = tri_surfs[ti] {
                if !matches!(surfs.get(sr.id as usize), Some(AnalyticSurface::Plane { .. })) {
                    curved_lens.push(l_min);
                }
            }
        }
    }

    if sliver_tris == 0 && target_h.is_none() {
        return;
    }

    all_lens.sort_by(f64::total_cmp);
    let h_target = if let Some(h_u) = target_h {
        h_u.clamp(diag / 80.0, diag / 2.5)
    } else {
        let h_raw = if curved_lens.len() >= 6 {
            curved_lens.sort_by(f64::total_cmp);
            curved_lens[curved_lens.len() / 2] * 2.3
        } else {
            all_lens[all_lens.len() / 2]
        };
        h_raw.clamp(diag / 24.0, diag / 5.5)
    };
    let split_thresh = if target_h.is_some() {
        1.35 * h_target
    } else {
        1.65 * h_target
    };
    let max_edge_now = all_lens.last().copied().unwrap_or(0.0);
    if max_edge_now <= split_thresh {
        return;
    }

    let (max_sweeps, max_tris_budget) = if let Some(h_u) = target_h {
        let est_tris = ((mesh.stats().surface_area / (h_u * h_u)) * 2.4)
            .round()
            .clamp(24.0, 12_000.0) as usize;
        (4usize, est_tris)
    } else if will_subdivide_all_quads {
        (4usize, (orig_nf * 2 + 400).clamp(900, 1800))
    } else {
        (4usize, (orig_nf * 4 + 400).clamp(1200, 8000))
    };
    let has_colors = mesh.has_colors();
    let has_mats = mesh.has_materials();
    let has_parts = mesh.has_parts();
    let cos_crease = crease_deg.clamp(5.0, 89.0).to_radians().cos();

    for _sweep in 0..max_sweeps {
        if mesh.tris.len() >= max_tris_budget {
            break;
        }
        let nf = mesh.tris.len();
        let has_ts_now = !surfs.is_empty() && tri_surfs.len() == nf;

        // Gather edge incidence to know each edge's adjacent triangles & crease/surface status
        let mut edge_inc = fx_map::<u64, (usize, usize)>(nf * 2);
        for (ti, &t) in mesh.tris.iter().enumerate() {
            for k in 0..3 {
                let key = edge_key_u64(t[k], t[(k + 1) % 3]);
                edge_inc
                    .entry(key)
                    .and_modify(|e| {
                        if e.1 == NONE {
                            e.1 = ti;
                        }
                    })
                    .or_insert((ti, NONE));
            }
        }

        let mut edge_mid = fx_map::<u64, usize>(nf);
        for (&key, &(t0, t1)) in &edge_inc {
            let u = (key >> 32) as usize;
            let v = (key & 0xFFFF_FFFF) as usize;
            let len = (mesh.verts[v] - mesh.verts[u]).len();
            if len <= split_thresh {
                continue;
            }
            let mid_raw = (mesh.verts[u] + mesh.verts[v]) * 0.5;
            let is_sharp_line = if t1 == NONE {
                true
            } else {
                let n0 = tri_unit_normal(&mesh.verts, mesh.tris[t0]);
                let n1 = tri_unit_normal(&mesh.verts, mesh.tris[t1]);
                n0.dot(n1) < cos_crease
                    || (has_mats && mesh.tri_mat[t0] != mesh.tri_mat[t1])
                    || (has_parts && mesh.tri_part[t0] != mesh.tri_part[t1])
            };
            let s0 = if has_ts_now { tri_surfs[t0] } else { None };
            let s1 = if has_ts_now && t1 != NONE {
                tri_surfs[t1]
            } else {
                s0
            };
            let mid_p = if is_sharp_line && (s0.is_none() || s1.is_none()) {
                // Straight sharp crease without analytic quadric intersection: stay strictly on chord!
                mid_raw
            } else {
                let raw_proj = project_onto_surface_or_bvh(mid_raw, s0, s1, surfs, ref_bvh);
                let opp0 = tri_opposite_vert(mesh.tris[t0], u, v).map(|w| mesh.verts[w]);
                let opp1 = (t1 != NONE)
                    .then(|| tri_opposite_vert(mesh.tris[t1], u, v))
                    .flatten()
                    .map(|w| mesh.verts[w]);
                clamp_edge_midpoint_projection(mesh.verts[u], mesh.verts[v], raw_proj, opp0, opp1, 0.32)
            };
            let mid_idx = mesh.verts.len();
            mesh.verts.push(mid_p);
            if has_colors {
                let c0 = mesh.colors[u];
                let c1 = mesh.colors[v];
                mesh.colors.push([
                    0.5 * (c0[0] + c1[0]),
                    0.5 * (c0[1] + c1[1]),
                    0.5 * (c0[2] + c1[2]),
                    0.5 * (c0[3] + c1[3]),
                ]);
            }
            edge_mid.insert(key, mid_idx);
        }

        if edge_mid.is_empty() {
            break;
        }

        // Conformally subdivide every triangle having 1, 2, or 3 split edges (zero T-junctions!)
        let mut new_tris = Vec::with_capacity(nf + edge_mid.len() * 2);
        let mut new_mats = if has_mats {
            Vec::with_capacity(nf + edge_mid.len() * 2)
        } else {
            Vec::new()
        };
        let mut new_parts = if has_parts {
            Vec::with_capacity(nf + edge_mid.len() * 2)
        } else {
            Vec::new()
        };
        let mut new_ts = if has_ts_now {
            Vec::with_capacity(nf + edge_mid.len() * 2)
        } else {
            Vec::new()
        };

        let mut push_child = |tri: [usize; 3], src_ti: usize| {
            new_tris.push(tri);
            if has_mats {
                new_mats.push(mesh.tri_mat[src_ti]);
            }
            if has_parts {
                new_parts.push(mesh.tri_part[src_ti]);
            }
            if has_ts_now {
                new_ts.push(tri_surfs[src_ti]);
            }
        };

        for (ti, &t) in mesh.tris.iter().enumerate() {
            let m01 = edge_mid.get(&edge_key_u64(t[0], t[1])).copied();
            let m12 = edge_mid.get(&edge_key_u64(t[1], t[2])).copied();
            let m20 = edge_mid.get(&edge_key_u64(t[2], t[0])).copied();

            match (m01, m12, m20) {
                (None, None, None) => push_child(t, ti),
                (Some(m), None, None) => {
                    push_child([t[0], m, t[2]], ti);
                    push_child([m, t[1], t[2]], ti);
                }
                (None, Some(m), None) => {
                    push_child([t[1], m, t[0]], ti);
                    push_child([m, t[2], t[0]], ti);
                }
                (None, None, Some(m)) => {
                    push_child([t[2], m, t[1]], ti);
                    push_child([m, t[0], t[1]], ti);
                }
                (Some(a), Some(b), None) => {
                    push_child([a, t[1], b], ti);
                    if (mesh.verts[a] - mesh.verts[t[2]]).len_sq()
                        <= (mesh.verts[b] - mesh.verts[t[0]]).len_sq()
                    {
                        push_child([t[0], a, t[2]], ti);
                        push_child([a, b, t[2]], ti);
                    } else {
                        push_child([t[0], a, b], ti);
                        push_child([t[0], b, t[2]], ti);
                    }
                }
                (None, Some(a), Some(b)) => {
                    push_child([a, t[2], b], ti);
                    if (mesh.verts[a] - mesh.verts[t[0]]).len_sq()
                        <= (mesh.verts[b] - mesh.verts[t[1]]).len_sq()
                    {
                        push_child([t[1], a, t[0]], ti);
                        push_child([a, b, t[0]], ti);
                    } else {
                        push_child([t[1], a, b], ti);
                        push_child([t[1], b, t[0]], ti);
                    }
                }
                (Some(b), None, Some(a)) => {
                    push_child([a, t[0], b], ti);
                    if (mesh.verts[a] - mesh.verts[t[1]]).len_sq()
                        <= (mesh.verts[b] - mesh.verts[t[2]]).len_sq()
                    {
                        push_child([t[2], a, t[1]], ti);
                        push_child([a, b, t[1]], ti);
                    } else {
                        push_child([t[2], a, b], ti);
                        push_child([t[2], b, t[1]], ti);
                    }
                }
                (Some(a), Some(b), Some(c)) => {
                    push_child([t[0], a, c], ti);
                    push_child([a, t[1], b], ti);
                    push_child([c, b, t[2]], ti);
                    push_child([a, b, c], ti);
                }
            }
        }

        mesh.tris = new_tris;
        mesh.uvs.clear();
        mesh.source_quads.clear();
        if has_mats {
            mesh.tri_mat = new_mats;
        }
        if has_parts {
            mesh.tri_part = new_parts;
        }
        if has_ts_now {
            *tri_surfs = new_ts;
        }

        // Quick Delaunay angle-improving flip pass between bisection sweeps so splits stay isotropic!
        delaunay_flip_sweep(mesh, surfs, tri_surfs, cos_crease);
    }
}

#[inline]
fn curved_flip_increases_sagitta(
    surfs: &[AnalyticSurface],
    tri_surfs: &[Option<SurfaceRef>],
    t0: usize,
    pa: Vec3,
    pb: Vec3,
    pc: Vec3,
    pd: Vec3,
) -> bool {
    let Some(sr) = tri_surfs.get(t0).copied().flatten() else {
        return false;
    };
    let Some(surf) = surfs.get(sr.id as usize) else {
        return false;
    };
    if matches!(surf, AnalyticSurface::Plane { .. }) {
        return false;
    }
    let err_old = surf.signed_distance((pa + pb) * 0.5).abs();
    let err_new = surf.signed_distance((pc + pd) * 0.5).abs();
    err_new > err_old + 1e-5
}

/// Fast fold-guarded Delaunay edge-flip sweep on smooth same-surface interior edges.
fn delaunay_flip_sweep(
    mesh: &mut Mesh,
    surfs: &[AnalyticSurface],
    tri_surfs: &[Option<SurfaceRef>],
    cos_crease: f64,
) {
    let nf = mesh.tris.len();
    if nf < 2 {
        return;
    }
    let has_mats = mesh.has_materials();
    let has_parts = mesh.has_parts();
    let has_ts = !surfs.is_empty() && tri_surfs.len() == nf;

    let mut edge_map = fx_map::<u64, (usize, usize)>(nf * 2);
    let mut edge_cnt = fx_map::<u64, u32>(nf * 2);
    for (ti, &t) in mesh.tris.iter().enumerate() {
        for k in 0..3 {
            let key = edge_key_u64(t[k], t[(k + 1) % 3]);
            let c = edge_cnt.entry(key).or_insert(0);
            *c += 1;
            if *c == 1 {
                edge_map.insert(key, (ti, NONE));
            } else if *c == 2 {
                if let Some(e) = edge_map.get_mut(&key) {
                    e.1 = ti;
                }
            }
        }
    }

    let min_tri_cos = |p0: Vec3, p1: Vec3, p2: Vec3| -> f64 {
        // Larger minimum angle <=> smaller maximum |cos| / smaller max angle; use minimum sin/altitude metric:
        let l01 = (p1 - p0).len();
        let l12 = (p2 - p1).len();
        let l20 = (p0 - p2).len();
        let area2 = (p1 - p0).cross(p2 - p0).len();
        area2 / (l01 * l01 + l12 * l12 + l20 * l20).max(1e-18)
    };

    let mut touched = vec![false; nf];
    for (&key, &(t0, t1)) in &edge_map {
        if edge_cnt.get(&key).copied().unwrap_or(0) != 2 || t1 == NONE || t0 == t1 {
            continue;
        }
        if touched[t0] || touched[t1] {
            continue;
        }
        if (has_mats && mesh.tri_mat[t0] != mesh.tri_mat[t1])
            || (has_parts && mesh.tri_part[t0] != mesh.tri_part[t1])
            || (has_ts && !surfaces_compatible(surfs, tri_surfs[t0], tri_surfs[t1]))
        {
            continue;
        }
        let n0 = tri_unit_normal(&mesh.verts, mesh.tris[t0]);
        let n1 = tri_unit_normal(&mesh.verts, mesh.tris[t1]);
        if n0.dot(n1) < cos_crease {
            continue;
        }
        let u = (key >> 32) as usize;
        let v = (key & 0xFFFF_FFFF) as usize;
        let Some((ka, kb, kc)) = find_directed_edge(mesh.tris[t0], u, v) else {
            continue;
        };
        let a = mesh.tris[t0][ka];
        let b = mesh.tris[t0][kb];
        let c = mesh.tris[t0][kc];
        let Some((_, _, kd)) = find_exact_directed_edge(mesh.tris[t1], b, a) else {
            continue;
        };
        let d = mesh.tris[t1][kd];
        if c == d || edge_cnt.contains_key(&edge_key_u64(c, d)) {
            continue;
        }

        let pa = mesh.verts[a];
        let pb = mesh.verts[b];
        let pc = mesh.verts[c];
        let pd = mesh.verts[d];
        let n_ref = (n0 + n1).norm();
        let nn0 = (pa - pc).cross(pd - pc);
        let nn1 = (pb - pd).cross(pc - pd);
        if nn0.len() <= 1e-12 || nn1.len() <= 1e-12 {
            continue;
        }
        let un0 = nn0.norm();
        let un1 = nn1.norm();
        if un0.dot(n_ref) < 0.85 || un1.dot(n_ref) < 0.85 || un0.dot(un1) < cos_crease {
            continue;
        }
        if has_ts && curved_flip_increases_sagitta(surfs, tri_surfs, t0, pa, pb, pc, pd) {
            continue;
        }
        let q_old = min_tri_cos(pa, pb, pc).min(min_tri_cos(pb, pa, pd));
        let q_new = min_tri_cos(pc, pa, pd).min(min_tri_cos(pd, pb, pc));
        if q_new > q_old + 0.025 {
            mesh.tris[t0] = [c, a, d];
            mesh.tris[t1] = [d, b, c];
            edge_cnt.insert(edge_key_u64(c, d), 2);
            touched[t0] = true;
            touched[t1] = true;
        }
    }
}

/// Compute per-vertex orthonormal 4-RoSy cross-field `(u, v)` guided by exact `AnalyticSurface`
/// principal directions, sharp creases / circular hole rims (O-grid), and 24 Gauss-Seidel sweeps.
pub(crate) fn compute_cross_field_guided(
    mesh: &Mesh,
    surfs: &[AnalyticSurface],
    tri_surfs: &[Option<SurfaceRef>],
    crease_deg: f64,
    preserve_uvs: bool,
) -> Vec<(Vec3, Vec3)> {
    let nv = mesh.verts.len();
    if nv == 0 {
        return Vec::new();
    }

    let mut v_norms = vec![Vec3::ZERO; nv];
    let mut f_norms = Vec::with_capacity(mesh.tris.len());
    let has_ts = !surfs.is_empty() && tri_surfs.len() == mesh.tris.len();

    // Track if a vertex sits inside a single curved analytic quadric
    let mut v_analytic_dir = vec![Vec3::ZERO; nv];
    let mut v_analytic_cnt = vec![0u32; nv];

    for (ti, &t) in mesh.tris.iter().enumerate() {
        let cr = (mesh.verts[t[1]] - mesh.verts[t[0]]).cross(mesh.verts[t[2]] - mesh.verts[t[0]]);
        v_norms[t[0]] = v_norms[t[0]] + cr;
        v_norms[t[1]] = v_norms[t[1]] + cr;
        v_norms[t[2]] = v_norms[t[2]] + cr;
        f_norms.push(if cr.len_sq() > 1e-18 {
            cr.norm()
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        });

        if has_ts {
            if let Some(sr) = tri_surfs[ti] {
                if let Some(surf) = surfs.get(sr.id as usize) {
                    for &vi in &t {
                        if let Some((pu, pv)) = surf.principal_directions(mesh.verts[vi]) {
                            let acc = if v_analytic_cnt[vi] == 0 {
                                pu
                            } else {
                                let ref_u = v_analytic_dir[vi].norm();
                                best_rosy4_rep(pu, ref_u, pv)
                            };
                            v_analytic_dir[vi] = v_analytic_dir[vi] + acc;
                            v_analytic_cnt[vi] += 1;
                        }
                    }
                }
            }
        }
    }
    for n in &mut v_norms {
        *n = if n.len_sq() > 1e-18 {
            n.norm()
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
    }

    let has_uvs = preserve_uvs && mesh.has_uvs();
    let has_mats = mesh.has_materials();
    let has_parts = mesh.has_parts();
    let cos_crease = crease_deg.clamp(5.0, 89.0).to_radians().cos();

    let mut edge_tris: Vec<(u64, usize)> = Vec::with_capacity(mesh.tris.len() * 3);
    for (ti, &t) in mesh.tris.iter().enumerate() {
        edge_tris.push((edge_key_u64(t[0], t[1]), ti));
        edge_tris.push((edge_key_u64(t[1], t[2]), ti));
        edge_tris.push((edge_key_u64(t[2], t[0]), ti));
    }
    edge_tris.sort_unstable_by_key(|&(k, _)| k);

    let mut locked_dir: Vec<Vec3> = vec![Vec3::ZERO; nv];
    let mut locked_cnt: Vec<u32> = vec![0; nv];
    let mut v_nbrs: Vec<Vec<usize>> = vec![Vec::new(); nv];

    let mut basis_t1 = Vec::with_capacity(nv);
    let mut basis_t2 = Vec::with_capacity(nv);
    for &n in &v_norms {
        let up = if n.z.abs() < 0.9 {
            Vec3::new(0.0, 0.0, 1.0)
        } else {
            Vec3::new(1.0, 0.0, 0.0)
        };
        let t1 = up.cross(n).norm();
        let t2 = n.cross(t1).norm();
        basis_t1.push(t1);
        basis_t2.push(t2);
    }
    let mut curv_m = vec![[0.0_f64; 3]; nv];

    let mut idx = 0usize;
    while idx < edge_tris.len() {
        let k = edge_tris[idx].0;
        let mut j = idx + 1;
        while j < edge_tris.len() && edge_tris[j].0 == k {
            j += 1;
        }
        let u = (k >> 32) as usize;
        let v = (k & 0xFFFF_FFFF) as usize;
        v_nbrs[u].push(v);
        v_nbrs[v].push(u);

        let e_vec = mesh.verts[v] - mesh.verts[u];
        let e_len2 = e_vec.len_sq();
        if e_len2 > 1e-16 {
            let e_len = e_len2.sqrt();
            let e_dir = e_vec / e_len;

            let is_feature = if j - idx != 2 {
                true
            } else {
                let t0 = edge_tris[idx].1;
                let t1 = edge_tris[idx + 1].1;
                let sharp = f_norms[t0].dot(f_norms[t1]) < cos_crease;
                let mat_seam = has_mats && mesh.tri_mat[t0] != mesh.tri_mat[t1];
                let part_seam = has_parts && mesh.tri_part[t0] != mesh.tri_part[t1];
                let surf_seam =
                    has_ts && !surfaces_compatible(surfs, tri_surfs[t0], tri_surfs[t1]);
                let uv_seam = has_uvs && is_uv_seam_edge(mesh, t0, t1, u, v);
                sharp || mat_seam || part_seam || surf_seam || uv_seam
            };

            if is_feature {
                for &vi in &[u, v] {
                    let n = v_norms[vi];
                    let proj = e_dir - n * n.dot(e_dir);
                    if proj.len_sq() > 1e-12 {
                        let d = proj.norm();
                        let acc = if locked_cnt[vi] == 0 {
                            d
                        } else {
                            let ref_d = locked_dir[vi].norm();
                            let ref_p = n.cross(ref_d);
                            best_rosy4_rep(d, ref_d, ref_p)
                        };
                        locked_dir[vi] = locked_dir[vi] + acc;
                        locked_cnt[vi] += 1;
                    }
                }
            }

            for &(vi, vj) in &[(u, v), (v, u)] {
                let n = v_norms[vi];
                let ev = mesh.verts[vj] - mesh.verts[vi];
                let kappa = 2.0 * n.dot(ev) / e_len2;
                let t_proj = ev - n * n.dot(ev);
                if t_proj.len_sq() > 1e-14 {
                    let td = t_proj.norm();
                    let cx = td.dot(basis_t1[vi]);
                    let cy = td.dot(basis_t2[vi]);
                    let w = kappa.abs();
                    curv_m[vi][0] += w * cx * cx;
                    curv_m[vi][1] += w * cx * cy;
                    curv_m[vi][2] += w * cy * cy;
                }
            }
        }
        idx = j;
    }

    let mut u_dir = Vec::with_capacity(nv);
    let mut is_locked = vec![false; nv];
    for vi in 0..nv {
        let n = v_norms[vi];
        if locked_cnt[vi] > 0 {
            let p = locked_dir[vi] - n * n.dot(locked_dir[vi]);
            if p.len_sq() > 1e-12 {
                u_dir.push(p.norm());
                is_locked[vi] = true;
                continue;
            }
        }
        if v_analytic_cnt[vi] > 0 {
            let p = v_analytic_dir[vi] - n * n.dot(v_analytic_dir[vi]);
            if p.len_sq() > 1e-12 {
                u_dir.push(p.norm());
                is_locked[vi] = true;
                continue;
            }
        }
        let [a, b, c] = curv_m[vi];
        let diff = a - c;
        let disc = (diff * diff + 4.0 * b * b).sqrt();
        let dir = if disc > 1e-10 {
            let theta = 0.5 * (2.0 * b).atan2(diff);
            (basis_t1[vi] * theta.cos() + basis_t2[vi] * theta.sin()).norm()
        } else {
            basis_t1[vi]
        };
        u_dir.push(dir);
    }

    // 24 Gauss-Seidel sweeps of parallel-transport 4-RoSy smoothing so hole O-grids & creases
    // propagate smoothly across large planar CAD plates and sculptural surfaces!
    for _ in 0..24 {
        for vi in 0..nv {
            if is_locked[vi] || v_nbrs[vi].is_empty() {
                continue;
            }
            let n = v_norms[vi];
            let cur_u = u_dir[vi];
            let cur_v = n.cross(cur_u);
            let mut sum = cur_u * 0.25;
            for &nb in &v_nbrs[vi] {
                let nb_proj = u_dir[nb] - n * n.dot(u_dir[nb]);
                if nb_proj.len_sq() > 1e-12 {
                    let d = nb_proj.norm();
                    let w = if is_locked[nb] { 2.5 } else { 1.0 };
                    sum = sum + best_rosy4_rep(d, cur_u, cur_v) * w;
                }
            }
            let proj = sum - n * n.dot(sum);
            if proj.len_sq() > 1e-12 {
                u_dir[vi] = proj.norm();
            }
        }
    }

    u_dir
        .into_iter()
        .enumerate()
        .map(|(vi, u)| {
            let v = v_norms[vi].cross(u).norm();
            (u, v)
        })
        .collect()
}

#[inline]
pub(crate) fn best_rosy4_rep(d: Vec3, ref_u: Vec3, ref_v: Vec3) -> Vec3 {
    let du = d.dot(ref_u);
    let dv = d.dot(ref_v);
    if du.abs() >= dv.abs() {
        if du >= 0.0 {
            d
        } else {
            d * -1.0
        }
    } else {
        let n = ref_u.cross(ref_v);
        let rot90 = n.cross(d);
        if rot90.dot(ref_u) >= 0.0 {
            rot90
        } else {
            rot90 * -1.0
        }
    }
}

fn is_uv_seam_edge(mesh: &Mesh, t0: usize, t1: usize, u: usize, v: usize) -> bool {
    let tri0 = mesh.tris[t0];
    let tri1 = mesh.tris[t1];
    let p0u = tri0.iter().position(|&x| x == u);
    let p0v = tri0.iter().position(|&x| x == v);
    let p1u = tri1.iter().position(|&x| x == u);
    let p1v = tri1.iter().position(|&x| x == v);
    match (p0u, p0v, p1u, p1v) {
        (Some(iu0), Some(iv0), Some(iu1), Some(iv1)) => {
            uv_dist_sq(mesh.uvs[t0][iu0], mesh.uvs[t1][iu1]) > 1e-8
                || uv_dist_sq(mesh.uvs[t0][iv0], mesh.uvs[t1][iv1]) > 1e-8
        }
        _ => true,
    }
}

/// Align interior triangle edges with the 4-RoSy cross-field via fold-guarded edge flips and
/// analytic/BVH-projected tangential vertex relaxation.
fn retopo_align_triangles(
    mesh: &mut Mesh,
    ref_bvh: &TriBvh,
    surfs: &[AnalyticSurface],
    tri_surfs: &[Option<SurfaceRef>],
    cross_field: &[(Vec3, Vec3)],
    crease_deg: f64,
    preserve_uvs: bool,
) {
    let nv = mesh.verts.len();
    let nf = mesh.tris.len();
    if nv < 4 || nf < 2 {
        return;
    }
    let has_uvs = preserve_uvs && mesh.has_uvs();
    let has_mats = mesh.has_materials();
    let has_parts = mesh.has_parts();
    let has_ts = !surfs.is_empty() && tri_surfs.len() == nf;
    let cos_crease = crease_deg.clamp(5.0, 89.0).to_radians().cos();
    let mut in_authored_quad = vec![false; nf];
    for &[t0, t1] in &mesh.source_quads {
        if t0 < nf && t1 < nf {
            in_authored_quad[t0] = true;
            in_authored_quad[t1] = true;
        }
    }

    let edge_diag_score = |verts: &[Vec3], u: usize, v: usize| -> f64 {
        let e = verts[v] - verts[u];
        let l = e.len();
        if l < 1e-12 {
            return 0.0;
        }
        let d = e / l;
        let (fu0, fv0) = cross_field[u];
        let (fu1, fv1) = cross_field[v];
        let a0 = d.dot(fu0).abs().max(d.dot(fv0).abs());
        let a1 = d.dot(fu1).abs().max(d.dot(fv1).abs());
        let align = 0.5 * (a0 + a1);
        ((1.0 - align) / (1.0 - std::f64::consts::FRAC_1_SQRT_2)).clamp(0.0, 1.0)
    };

    for _pass in 0..4 {
        let mut val = vec![0i32; nv];
        let mut edge_map = fx_map::<u64, (usize, usize)>(nf * 3);
        let mut edge_cnt = fx_map::<u64, u32>(nf * 3);
        for (ti, &t) in mesh.tris.iter().enumerate() {
            for k in 0..3 {
                let u = t[k];
                let v = t[(k + 1) % 3];
                let key = edge_key_u64(u, v);
                let c = edge_cnt.entry(key).or_insert(0);
                *c += 1;
                if *c == 1 {
                    val[u] += 1;
                    val[v] += 1;
                    edge_map.insert(key, (ti, usize::MAX));
                } else if *c == 2 {
                    if let Some(e) = edge_map.get_mut(&key) {
                        e.1 = ti;
                    }
                }
            }
        }

        let mut locked_v = vec![false; nv];
        let mut cand_flips: Vec<(usize, usize, usize, usize)> = Vec::new();
        for (&key, &(t0, t1)) in &edge_map {
            let u = (key >> 32) as usize;
            let v = (key & 0xFFFF_FFFF) as usize;
            if edge_cnt.get(&key).copied().unwrap_or(0) != 2 || t1 == usize::MAX || t0 == t1 {
                locked_v[u] = true;
                locked_v[v] = true;
                continue;
            }
            if (has_mats && mesh.tri_mat[t0] != mesh.tri_mat[t1])
                || (has_parts && mesh.tri_part[t0] != mesh.tri_part[t1])
                || (has_ts && !surfaces_compatible(surfs, tri_surfs[t0], tri_surfs[t1]))
                || (has_uvs && is_uv_seam_edge(mesh, t0, t1, u, v))
            {
                locked_v[u] = true;
                locked_v[v] = true;
                continue;
            }
            let n0 = tri_unit_normal(&mesh.verts, mesh.tris[t0]);
            let n1 = tri_unit_normal(&mesh.verts, mesh.tris[t1]);
            if n0.dot(n1) < cos_crease {
                locked_v[u] = true;
                locked_v[v] = true;
                continue;
            }
            if in_authored_quad[t0] || in_authored_quad[t1] {
                locked_v[u] = true;
                locked_v[v] = true;
                continue;
            }
            cand_flips.push((t0, t1, u, v));
        }

        let mut tri_touched = vec![false; nf];
        for (t0, t1, u, v) in cand_flips {
            if tri_touched[t0] || tri_touched[t1] {
                continue;
            }
            let tri0 = mesh.tris[t0];
            let tri1 = mesh.tris[t1];
            let Some((ka, kb, kc)) = find_directed_edge(tri0, u, v) else {
                continue;
            };
            let a = tri0[ka];
            let b = tri0[kb];
            let c = tri0[kc];
            let Some((kb1, ka1, kd)) = find_exact_directed_edge(tri1, b, a) else {
                continue;
            };
            let d = tri1[kd];
            if c == d || edge_cnt.contains_key(&edge_key_u64(c, d)) {
                continue;
            }

            let n_old0 = (mesh.verts[b] - mesh.verts[a]).cross(mesh.verts[c] - mesh.verts[a]);
            let n_old1 = (mesh.verts[a] - mesh.verts[b]).cross(mesh.verts[d] - mesh.verts[b]);
            let n_avg = n_old0 + n_old1;
            let n_avg_l = n_avg.len();
            if n_avg_l < 1e-12 {
                continue;
            }
            let n_ref = n_avg / n_avg_l;

            let n_new0 = (mesh.verts[a] - mesh.verts[c]).cross(mesh.verts[d] - mesh.verts[c]);
            let n_new1 = (mesh.verts[b] - mesh.verts[d]).cross(mesh.verts[c] - mesh.verts[d]);
            let l_new0 = n_new0.len();
            let l_new1 = n_new1.len();
            if l_new0 < 1e-12 || l_new1 < 1e-12 {
                continue;
            }
            let un0 = n_new0 / l_new0;
            let un1 = n_new1 / l_new1;
            if un0.dot(n_ref) < 0.75 || un1.dot(n_ref) < 0.75 || un0.dot(un1) < cos_crease {
                continue;
            }

            // Delaunay / non-obtuse chord guard: never flip a short grid edge into a much longer knight's-move or 120° rhombus sliver!
            if (mesh.verts[d] - mesh.verts[c]).len_sq()
                > 1.35 * (mesh.verts[b] - mesh.verts[a]).len_sq()
            {
                continue;
            }
            if has_ts
                && curved_flip_increases_sagitta(
                    surfs,
                    tri_surfs,
                    t0,
                    mesh.verts[a],
                    mesh.verts[b],
                    mesh.verts[c],
                    mesh.verts[d],
                )
            {
                continue;
            }
            let val_old = (val[a] - 6).pow(2)
                + (val[b] - 6).pow(2)
                + (val[c] - 6).pow(2)
                + (val[d] - 6).pow(2);
            let val_new = (val[a] - 7).pow(2)
                + (val[b] - 7).pow(2)
                + (val[c] - 5).pow(2)
                + (val[d] - 5).pow(2);
            let diag_old = edge_diag_score(&mesh.verts, a, b);
            let diag_new = edge_diag_score(&mesh.verts, c, d);

            let gain = (diag_new - diag_old) * 2.0 + (val_old - val_new) as f64 * 0.25;
            if gain > 0.10 {
                let uv_a = if has_uvs { mesh.uvs[t0][ka] } else { Vec2::ZERO };
                let uv_b = if has_uvs { mesh.uvs[t0][kb] } else { Vec2::ZERO };
                let uv_c = if has_uvs { mesh.uvs[t0][kc] } else { Vec2::ZERO };
                let uv_d = if has_uvs { mesh.uvs[t1][kd] } else { Vec2::ZERO };
                let _ = (ka1, kb1);

                mesh.tris[t0] = [c, a, d];
                mesh.tris[t1] = [d, b, c];
                if has_uvs {
                    mesh.uvs[t0] = [uv_c, uv_a, uv_d];
                    mesh.uvs[t1] = [uv_d, uv_b, uv_c];
                }
                val[a] -= 1;
                val[b] -= 1;
                val[c] += 1;
                val[d] += 1;
                edge_cnt.insert(edge_key_u64(c, d), 2);
                tri_touched[t0] = true;
                tri_touched[t1] = true;
            }
        }

        let mut nbr_sum = vec![Vec3::ZERO; nv];
        let mut nbr_cnt = vec![0u32; nv];
        let mut v_tris: Vec<Vec<usize>> = vec![Vec::new(); nv];
        for (ti, &t) in mesh.tris.iter().enumerate() {
            for k in 0..3 {
                let u = t[k];
                let v = t[(k + 1) % 3];
                nbr_sum[u] = nbr_sum[u] + mesh.verts[v];
                nbr_cnt[u] += 1;
                v_tris[u].push(ti);
            }
        }
        let old_verts = mesh.verts.clone();
        for vi in 0..nv {
            if locked_v[vi] || nbr_cnt[vi] < 3 {
                continue;
            }
            let avg = nbr_sum[vi] / (nbr_cnt[vi] as f64);
            let target = old_verts[vi] + (avg - old_verts[vi]) * 0.30;
            let s_vi = if has_ts {
                v_tris[vi].first().and_then(|&ti| tri_surfs[ti])
            } else {
                None
            };
            let cand = project_onto_surface_or_bvh(target, s_vi, s_vi, surfs, ref_bvh);
            let mut ok = true;
            for &ti in &v_tris[vi] {
                let t = mesh.tris[ti];
                let n_old =
                    (mesh.verts[t[1]] - mesh.verts[t[0]]).cross(mesh.verts[t[2]] - mesh.verts[t[0]]);
                let lo = n_old.len();
                let p0 = if t[0] == vi { cand } else { mesh.verts[t[0]] };
                let p1 = if t[1] == vi { cand } else { mesh.verts[t[1]] };
                let p2 = if t[2] == vi { cand } else { mesh.verts[t[2]] };
                let n_new = (p1 - p0).cross(p2 - p0);
                let ln = n_new.len();
                if ln < 1e-12 || n_new.dot(n_old) <= 0.50 * lo * ln {
                    ok = false;
                    break;
                }
            }
            if ok {
                mesh.verts[vi] = cand;
            }
        }
    }
}

/// Tangent Winslow Elliptic Quad Fairing (Knupp 1999 / SQuadGen Sec. 6.4):
/// Relaxes interior unlocked quad vertices using anisotropic Winslow metric weights along opposite
/// quad parameter lines, followed by exact `AnalyticSurface` / `TriBvh` projection and Scaled Jacobian
/// non-inversion guard.
#[allow(clippy::too_many_arguments)]
fn winslow_fair_quads(
    mesh: &mut Mesh,
    ref_bvh: &TriBvh,
    surfs: &[AnalyticSurface],
    tri_surfs: &[Option<SurfaceRef>],
    quads: &[QuadFace],
    residual_tris: &[usize],
    crease_deg: f64,
    preserve_uvs: bool,
) {
    let nv = mesh.verts.len();
    if nv < 4 || quads.is_empty() {
        return;
    }
    let has_uvs = preserve_uvs && mesh.has_uvs();
    let has_ts = !surfs.is_empty() && tri_surfs.len() == mesh.tris.len();
    let cos_crease = crease_deg.clamp(5.0, 89.0).to_radians().cos();

    // Lock vertices on boundaries, sharp creases, residual triangles, material/part seams, or UV seams
    let mut locked = vec![false; nv];
    for &ti in residual_tris {
        for &vi in &mesh.tris[ti] {
            locked[vi] = true;
        }
    }
    if has_uvs {
        // When preserving existing UVs, keep UV seam vertices pinned so texture coordinates don't swim
        let mut e_tris = fx_map::<u64, (usize, usize)>(mesh.tris.len() * 2);
        for (ti, &t) in mesh.tris.iter().enumerate() {
            for k in 0..3 {
                let key = edge_key_u64(t[k], t[(k + 1) % 3]);
                e_tris
                    .entry(key)
                    .and_modify(|e| {
                        if e.1 == NONE {
                            e.1 = ti;
                        }
                    })
                    .or_insert((ti, NONE));
            }
        }
        for (&key, &(t0, t1)) in &e_tris {
            let u = (key >> 32) as usize;
            let v = (key & 0xFFFF_FFFF) as usize;
            if t1 == NONE || is_uv_seam_edge(mesh, t0, t1, u, v) {
                locked[u] = true;
                locked[v] = true;
            }
        }
    }

    let mut q_norm: Vec<Vec3> = quads
        .iter()
        .map(|q| quad_area_and_scaled_jacobian(&mesh.verts, q.verts).2)
        .collect();

    #[derive(Clone, Copy)]
    struct QEdgeRef {
        key: u64,
        qi: u32,
    }
    let mut q_hes = Vec::with_capacity(quads.len() * 4);
    for (qi, q) in quads.iter().enumerate() {
        for s in 0..4 {
            q_hes.push(QEdgeRef {
                key: edge_key_u64(q.verts[s], q.verts[(s + 1) & 3]),
                qi: qi as u32,
            });
        }
    }
    q_hes.sort_unstable_by_key(|h| h.key);

    let mut i = 0usize;
    while i < q_hes.len() {
        let key = q_hes[i].key;
        let mut j = i + 1;
        while j < q_hes.len() && q_hes[j].key == key {
            j += 1;
        }
        let u = (key >> 32) as usize;
        let v = (key & 0xFFFF_FFFF) as usize;
        if j - i != 2 {
            locked[u] = true;
            locked[v] = true;
        } else {
            let q0 = q_hes[i].qi as usize;
            let q1 = q_hes[i + 1].qi as usize;
            let s0 = if has_ts {
                tri_surfs[quads[q0].src_tris[0]]
            } else {
                None
            };
            let s1 = if has_ts {
                tri_surfs[quads[q1].src_tris[0]]
            } else {
                None
            };
            if q_norm[q0].dot(q_norm[q1]) < cos_crease
                || quads[q0].mat != quads[q1].mat
                || quads[q0].part != quads[q1].part
                || (has_ts && !surfaces_compatible(surfs, s0, s1))
            {
                locked[u] = true;
                locked[v] = true;
            }
        }
        i = j;
    }

    let mut v_quads: Vec<Vec<(usize, u8)>> = vec![Vec::new(); nv];
    let mut v_surf: Vec<Option<SurfaceRef>> = vec![None; nv];
    for (qi, q) in quads.iter().enumerate() {
        let sr = if has_ts {
            tri_surfs[q.src_tris[0]]
        } else {
            None
        };
        for (c, &vi) in q.verts.iter().enumerate() {
            v_quads[vi].push((qi, c as u8));
            if v_surf[vi].is_none() {
                v_surf[vi] = sr;
            }
        }
    }

    for _iter in 0..6 {
        for (qi, q) in quads.iter().enumerate() {
            q_norm[qi] = quad_area_and_scaled_jacobian(&mesh.verts, q.verts).2;
        }
        for vi in 0..nv {
            if locked[vi] || v_quads[vi].len() < 3 {
                continue;
            }
            let cur_p = mesh.verts[vi];
            // Winslow-weighted stencil across incident quads:
            // In each incident quad `[cur=p0, next=p1, diag=p2, prev=p3]`, edges `e_u = p1 - p0`
            // and `e_v = p3 - p0` get inverse metric weights `|e_v|^2` and `|e_u|^2` respectively,
            // pulling rectangular/skewed cells toward equal aspect & 90-degree orthogonality!
            let mut acc = Vec3::ZERO;
            let mut w_sum = 0.0_f64;
            let mut min_sj_before = 1.0_f64;

            for &(qi, c) in &v_quads[vi] {
                let qv = quads[qi].verts;
                let sj = quad_area_and_scaled_jacobian(&mesh.verts, qv).3;
                if sj < min_sj_before {
                    min_sj_before = sj;
                }
                let p_next = mesh.verts[qv[((c + 1) & 3) as usize]];
                let p_diag = mesh.verts[qv[((c + 2) & 3) as usize]];
                let p_prev = mesh.verts[qv[((c + 3) & 3) as usize]];

                let g11 = (p_next - cur_p).len_sq().max(1e-12);
                let g22 = (p_prev - cur_p).len_sq().max(1e-12);
                let inv_denom = 1.0 / (g11 + g22);
                let wu = g22 * inv_denom;
                let wv = g11 * inv_denom;
                // Bilinear Coons/Winslow target inside this quad corner: p_next + p_prev - p_diag
                let bil = p_next * wu + p_prev * wv + (p_next + p_prev - p_diag) * 0.15;
                let w_tot = wu + wv + 0.15;
                acc = acc + bil;
                w_sum += w_tot;
            }
            if w_sum <= 1e-12 {
                continue;
            }
            let target = cur_p + (acc / w_sum - cur_p) * 0.45;
            let cand = project_onto_surface_or_bvh(target, v_surf[vi], v_surf[vi], surfs, ref_bvh);
            let curved_surf = v_surf[vi]
                .and_then(|r| surfs.get(r.id as usize))
                .filter(|s| !matches!(s, AnalyticSurface::Plane { .. }));
            if let Some(cs) = curved_surf {
                let mut max_sag_before = 0.0_f64;
                let mut max_sag_after = 0.0_f64;
                for &(qi, c) in &v_quads[vi] {
                    let qv = quads[qi].verts;
                    for &other in &[
                        qv[((c + 1) & 3) as usize],
                        qv[((c + 2) & 3) as usize],
                        qv[((c + 3) & 3) as usize],
                    ] {
                        let p_o = mesh.verts[other];
                        max_sag_before =
                            max_sag_before.max(cs.signed_distance((cur_p + p_o) * 0.5).abs());
                        max_sag_after =
                            max_sag_after.max(cs.signed_distance((cand + p_o) * 0.5).abs());
                    }
                }
                if max_sag_after > max_sag_before + 2e-5 {
                    continue;
                }
            }

            // Accept move only if no incident quad folds over and worst Scaled Jacobian doesn't degrade
            mesh.verts[vi] = cand;
            let mut min_sj_after = 1.0_f64;
            let mut folded = false;
            for &(qi, _) in &v_quads[vi] {
                let (_, _, n_after, sj_after) =
                    quad_area_and_scaled_jacobian(&mesh.verts, quads[qi].verts);
                if n_after.dot(q_norm[qi]) < 0.70 || sj_after <= 0.02 {
                    folded = true;
                    break;
                }
                if sj_after < min_sj_after {
                    min_sj_after = sj_after;
                }
            }
            if folded || min_sj_after + 0.03 < min_sj_before {
                mesh.verts[vi] = cur_p;
            }
        }
    }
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

/// Crease- & `AnalyticSurface`-preserving midpoint quad subdivision: splits every quad into 4 quads
/// and every residual triangle into 3 quads when residual triangles remain, keeping `mesh.tris`
/// populated with the 2 diagonal triangles per quad for glTF/BVH/physics parity.
fn subdivide_to_all_quads(
    mesh: &mut Mesh,
    ref_bvh: &TriBvh,
    surfs: &[AnalyticSurface],
    tri_surfs: &mut Vec<Option<SurfaceRef>>,
    qr: &QuadReport,
    crease_deg: f64,
) -> QuadReport {
    let has_uvs = mesh.has_uvs();
    let has_colors = mesh.has_colors();
    let has_mats = mesh.has_materials();
    let has_parts = mesh.has_parts();
    let has_ts = !surfs.is_empty() && tri_surfs.len() == mesh.tris.len();
    let cos_crease = crease_deg.clamp(5.0, 89.0).to_radians().cos();

    // Map undirected edges to incident source triangles so sharp crease midpoints stay crisp!
    let mut edge_inc = fx_map::<u64, (usize, usize)>(mesh.tris.len() * 2);
    for (ti, &t) in mesh.tris.iter().enumerate() {
        for k in 0..3 {
            let key = edge_key_u64(t[k], t[(k + 1) % 3]);
            edge_inc
                .entry(key)
                .and_modify(|e| {
                    if e.1 == NONE {
                        e.1 = ti;
                    }
                })
                .or_insert((ti, NONE));
        }
    }

    let mut new_verts = mesh.verts.clone();
    let mut new_colors = mesh.colors.clone();
    let mut edge_mid = fx_map::<u64, usize>(mesh.tris.len() * 2);

    let mut get_edge_mid =
        |u: usize, v: usize, verts: &mut Vec<Vec3>, colors: &mut Vec<[f32; 4]>| -> usize {
            let key = edge_key_u64(u, v);
            if let Some(&idx) = edge_mid.get(&key) {
                return idx;
            }
            let mid_raw = (verts[u] + verts[v]) * 0.5;
            let mid_p = if let Some(&(t0, t1)) = edge_inc.get(&key) {
                let s0 = if has_ts { tri_surfs[t0] } else { None };
                let s1 = if has_ts && t1 != NONE {
                    tri_surfs[t1]
                } else {
                    s0
                };
                let is_sharp = t1 == NONE || {
                    let n0 = tri_unit_normal(&mesh.verts, mesh.tris[t0]);
                    let n1 = tri_unit_normal(&mesh.verts, mesh.tris[t1]);
                    n0.dot(n1) < cos_crease
                };
                if is_sharp && (s0.is_none() || s1.is_none()) {
                    mid_raw
                } else {
                    let raw_proj = project_onto_surface_or_bvh(mid_raw, s0, s1, surfs, ref_bvh);
                    let opp0 = tri_opposite_vert(mesh.tris[t0], u, v).map(|w| mesh.verts[w]);
                    let opp1 = (t1 != NONE)
                        .then(|| tri_opposite_vert(mesh.tris[t1], u, v))
                        .flatten()
                        .map(|w| mesh.verts[w]);
                    clamp_edge_midpoint_projection(verts[u], verts[v], raw_proj, opp0, opp1, 0.20)
                }
            } else {
                mid_raw
            };
            let idx = verts.len();
            verts.push(mid_p);
            if has_colors {
                let c0 = colors[u];
                let c1 = colors[v];
                colors.push([
                    0.5 * (c0[0] + c1[0]),
                    0.5 * (c0[1] + c1[1]),
                    0.5 * (c0[2] + c1[2]),
                    0.5 * (c0[3] + c1[3]),
                ]);
            }
            edge_mid.insert(key, idx);
            idx
        };

    let cap_tris = qr.quads.len() * 8 + qr.residual_tris.len() * 6;
    let mut out_tris: Vec<[usize; 3]> = Vec::with_capacity(cap_tris);
    let mut out_uvs: Vec<[Vec2; 3]> = if has_uvs {
        Vec::with_capacity(cap_tris)
    } else {
        Vec::new()
    };
    let mut out_mats: Vec<u16> = if has_mats {
        Vec::with_capacity(cap_tris)
    } else {
        Vec::new()
    };
    let mut out_parts: Vec<u16> = if has_parts {
        Vec::with_capacity(cap_tris)
    } else {
        Vec::new()
    };
    let mut out_ts: Vec<Option<SurfaceRef>> = if has_ts {
        Vec::with_capacity(cap_tris)
    } else {
        Vec::new()
    };
    let mut out_quads: Vec<QuadFace> =
        Vec::with_capacity(qr.quads.len() * 4 + qr.residual_tris.len() * 3);

    let mut emit_quad = |qv: [usize; 4],
                         quv: [Vec2; 4],
                         mat: Option<u16>,
                         part: Option<u16>,
                         sr: Option<SurfaceRef>| {
        let t0_idx = out_tris.len();
        let t1_idx = t0_idx + 1;
        out_tris.push([qv[0], qv[1], qv[2]]);
        out_tris.push([qv[0], qv[2], qv[3]]);
        if has_uvs {
            out_uvs.push([quv[0], quv[1], quv[2]]);
            out_uvs.push([quv[0], quv[2], quv[3]]);
        }
        if has_mats {
            let m = mat.unwrap_or(0);
            out_mats.push(m);
            out_mats.push(m);
        }
        if has_parts {
            let p = part.unwrap_or(0);
            out_parts.push(p);
            out_parts.push(p);
        }
        if has_ts {
            out_ts.push(sr);
            out_ts.push(sr);
        }
        out_quads.push(QuadFace {
            verts: qv,
            src_tris: [t0_idx, t1_idx],
            uv_corners: [(t0_idx, 0), (t0_idx, 1), (t0_idx, 2), (t1_idx, 2)],
            mat,
            part,
        });
    };

    for q in &qr.quads {
        let [v0, v1, v2, v3] = q.verts;
        let sr = if has_ts {
            tri_surfs[q.src_tris[0]]
        } else {
            None
        };
        let m01 = get_edge_mid(v0, v1, &mut new_verts, &mut new_colors);
        let m12 = get_edge_mid(v1, v2, &mut new_verts, &mut new_colors);
        let m23 = get_edge_mid(v2, v3, &mut new_verts, &mut new_colors);
        let m30 = get_edge_mid(v3, v0, &mut new_verts, &mut new_colors);
        let c_raw = (new_verts[m01] + new_verts[m12] + new_verts[m23] + new_verts[m30]) * 0.25;
        let c_p = project_onto_surface_or_bvh(c_raw, sr, sr, surfs, ref_bvh);
        let vc = new_verts.len();
        new_verts.push(c_p);
        if has_colors {
            let mut col = [0.0f32; 4];
            for &vi in &[v0, v1, v2, v3] {
                for k in 0..4 {
                    col[k] += new_colors[vi][k] * 0.25;
                }
            }
            new_colors.push(col);
        }

        let uvs = if has_uvs {
            [
                mesh.uvs[q.uv_corners[0].0][q.uv_corners[0].1 as usize],
                mesh.uvs[q.uv_corners[1].0][q.uv_corners[1].1 as usize],
                mesh.uvs[q.uv_corners[2].0][q.uv_corners[2].1 as usize],
                mesh.uvs[q.uv_corners[3].0][q.uv_corners[3].1 as usize],
            ]
        } else {
            [Vec2::ZERO; 4]
        };
        let uv_mid = |a: Vec2, b: Vec2| Vec2::new(0.5 * (a.x + b.x), 0.5 * (a.y + b.y));
        let u01 = uv_mid(uvs[0], uvs[1]);
        let u12 = uv_mid(uvs[1], uvs[2]);
        let u23 = uv_mid(uvs[2], uvs[3]);
        let u30 = uv_mid(uvs[3], uvs[0]);
        let uc = Vec2::new(
            0.25 * (uvs[0].x + uvs[1].x + uvs[2].x + uvs[3].x),
            0.25 * (uvs[0].y + uvs[1].y + uvs[2].y + uvs[3].y),
        );

        emit_quad([v0, m01, vc, m30], [uvs[0], u01, uc, u30], q.mat, q.part, sr);
        emit_quad([m01, v1, m12, vc], [u01, uvs[1], u12, uc], q.mat, q.part, sr);
        emit_quad([vc, m12, v2, m23], [uc, u12, uvs[2], u23], q.mat, q.part, sr);
        emit_quad([m30, vc, m23, v3], [u30, uc, u23, uvs[3]], q.mat, q.part, sr);
    }

    for &ti in &qr.residual_tris {
        let [v0, v1, v2] = mesh.tris[ti];
        let sr = if has_ts { tri_surfs[ti] } else { None };
        let m01 = get_edge_mid(v0, v1, &mut new_verts, &mut new_colors);
        let m12 = get_edge_mid(v1, v2, &mut new_verts, &mut new_colors);
        let m20 = get_edge_mid(v2, v0, &mut new_verts, &mut new_colors);
        let c_raw = (new_verts[m01] + new_verts[m12] + new_verts[m20]) * (1.0 / 3.0);
        let c_p = project_onto_surface_or_bvh(c_raw, sr, sr, surfs, ref_bvh);
        let vc = new_verts.len();
        new_verts.push(c_p);
        if has_colors {
            let mut col = [0.0f32; 4];
            for &vi in &[v0, v1, v2] {
                for k in 0..4 {
                    col[k] += new_colors[vi][k] / 3.0;
                }
            }
            new_colors.push(col);
        }
        let uvs = if has_uvs {
            mesh.uvs[ti]
        } else {
            [Vec2::ZERO; 3]
        };
        let uv_mid = |a: Vec2, b: Vec2| Vec2::new(0.5 * (a.x + b.x), 0.5 * (a.y + b.y));
        let u01 = uv_mid(uvs[0], uvs[1]);
        let u12 = uv_mid(uvs[1], uvs[2]);
        let u20 = uv_mid(uvs[2], uvs[0]);
        let uc = Vec2::new(
            (uvs[0].x + uvs[1].x + uvs[2].x) / 3.0,
            (uvs[0].y + uvs[1].y + uvs[2].y) / 3.0,
        );
        let mat = if has_mats {
            Some(mesh.tri_mat[ti])
        } else {
            None
        };
        let part = if has_parts {
            Some(mesh.tri_part[ti])
        } else {
            None
        };

        emit_quad([v0, m01, vc, m20], [uvs[0], u01, uc, u20], mat, part, sr);
        emit_quad([m01, v1, m12, vc], [u01, uvs[1], u12, uc], mat, part, sr);
        emit_quad([m20, vc, m12, v2], [u20, uc, u12, uvs[2]], mat, part, sr);
    }

    mesh.verts = new_verts;
    mesh.tris = out_tris;
    mesh.source_quads.clear();
    if has_uvs {
        mesh.uvs = out_uvs;
    }
    if has_colors {
        mesh.colors = new_colors;
    }
    if has_mats {
        mesh.tri_mat = out_mats;
    }
    if has_parts {
        mesh.tri_part = out_parts;
    }
    if has_ts {
        *tri_surfs = out_ts;
    }

    rebuild_quad_report(mesh, out_quads, Vec::new(), crease_deg)
}
