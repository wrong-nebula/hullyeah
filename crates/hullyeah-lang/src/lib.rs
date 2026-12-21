use std::collections::{BTreeMap, VecDeque};
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

use hullyeah_core::bake::{bake_pbr_maps_with_options, AoMode};
use hullyeah_core::bvh::TriBvh;
use hullyeah_core::cad::{align_principal, flatten_base, simplify_planar};
use hullyeah_core::form::{
    audit_mesh, fair_mesh, stabilize_mesh, AuditOptions, FairOptions, StabilizeOptions,
};
use hullyeah_core::hull::{decompose_convex_hulls, decompose_convex_hulls_per_part};
use hullyeah_core::io::{detect_mesh_format, parse_glb, parse_obj, parse_ply, parse_stl};
use hullyeah_core::local::{local_remesh, LocalRemeshOptions, LocalSelection};
use hullyeah_core::math::Vec3;
#[cfg(not(target_arch = "wasm32"))]
use hullyeah_core::mesh::Mesh;
use hullyeah_core::mesh::{generate_scan_fixture, AssetState, MeshStats};
use hullyeah_core::physics::compute_physics_report;
use hullyeah_core::quad::{quadrify_retopo, QuadOptions};
use hullyeah_core::remesh::remesh_isotropic;
use hullyeah_core::repair::{
    decimate_qem, fill_holes, fix_normals, normalize, prune_components_ex, reorient_up,
    repair_non_manifold, rotate_euler, weld_ex,
};
use hullyeah_core::subdiv::{subdivide_loop, SubdivOptions};
use hullyeah_core::uv::unwrap_and_pack_quad_uvs;
use hullyeah_core::voxel::voxel_remesh;

const MAX_HISTORY: usize = 64;

#[cfg(not(target_arch = "wasm32"))]
fn start_timer() -> Instant {
    Instant::now()
}
#[cfg(not(target_arch = "wasm32"))]
fn elapsed_ms(t0: Instant) -> f64 {
    t0.elapsed().as_secs_f64() * 1000.0
}
#[cfg(target_arch = "wasm32")]
fn start_timer() -> () {
    ()
}
#[cfg(target_arch = "wasm32")]
fn elapsed_ms(_: ()) -> f64 {
    0.0
}

#[derive(Debug, Clone)]
pub struct EvalOutcome {
    pub ok: bool,
    pub contract_failed: bool,
    pub elapsed_ms: f64,
    pub summary: String,
    pub json: String,
    pub errors: Vec<String>,
}

/// Convert a CAD length unit (`m|cm|mm|um|in|ft`, matching Forma's `--unit` flag) to meters.
pub fn unit_to_meters(unit: &str) -> Result<f64, String> {
    match unit.trim().to_ascii_lowercase().as_str() {
        "m" | "meter" | "meters" => Ok(1.0),
        "cm" | "centimeter" | "centimeters" => Ok(0.01),
        "mm" | "millimeter" | "millimeters" => Ok(0.001),
        "um" | "µm" | "micron" | "microns" => Ok(1e-6),
        "in" | "inch" | "inches" => Ok(0.0254),
        "ft" | "foot" | "feet" => Ok(0.3048),
        other => Err(format!(
            "unknown unit '{other}' (expected m, cm, mm, um, in, or ft)"
        )),
    }
}

/// Uniformly scale a mesh (and optional high_mesh/LODs) in place.
pub fn scale_asset_uniform(asset: &mut AssetState, s: f64) {
    if (s - 1.0).abs() < 1e-12 || !s.is_finite() || s <= 0.0 {
        return;
    }
    for v in &mut asset.mesh.verts {
        *v = *v * s;
    }
    asset.mesh.scale_surfaces_uniform(s);
    if let Some(ref mut hm) = asset.high_mesh {
        let hm_mut = Arc::make_mut(hm);
        for v in &mut hm_mut.verts {
            *v = *v * s;
        }
        hm_mut.scale_surfaces_uniform(s);
    }
    if !asset.lods.is_empty() {
        let lods = Arc::make_mut(&mut asset.lods);
        for (_, lm) in lods.iter_mut() {
            for v in &mut lm.verts {
                *v = *v * s;
            }
        }
    }
    if let Some(ref mut hr) = asset.hull_report {
        let rep = Arc::make_mut(hr);
        let s3 = s * s * s;
        rep.total_hull_volume *= s3;
        for h in &mut rep.hulls {
            for v in &mut h.verts {
                *v = *v * s;
            }
            h.volume *= s3;
        }
    }
    asset.physics_report = None;
}

#[derive(Debug, Clone)]
pub struct Session {
    pub asset: Arc<AssetState>,
    history: VecDeque<Arc<AssetState>>,
    checkpoints: BTreeMap<String, Arc<AssetState>>,
}

impl Default for Session {
    fn default() -> Self {
        Self::new()
    }
}

impl Session {
    pub fn new() -> Self {
        Self {
            asset: Arc::new(AssetState::new()),
            history: VecDeque::new(),
            checkpoints: BTreeMap::new(),
        }
    }

    fn push_history(&mut self, snap: Arc<AssetState>) {
        if self.history.len() >= MAX_HISTORY {
            self.history.pop_front();
        }
        self.history.push_back(snap);
    }

    pub fn load_bytes(&mut self, name: &str, ext: &str, bytes: &[u8]) -> Result<String, String> {
        let norm_ext = ext.trim_start_matches('.').to_ascii_lowercase();
        let resolved = if norm_ext.is_empty() || norm_ext == "auto" {
            detect_mesh_format(bytes)
                .ok_or_else(|| {
                    "could not auto-detect mesh format from bytes (pass --in-fmt glb|obj|stl)"
                        .to_string()
                })?
                .to_string()
        } else {
            norm_ext
        };
        let m = match resolved.as_str() {
            "glb" => parse_glb(bytes, name)?,
            "ply" => parse_ply(bytes, name)?,
            "stl" => parse_stl(bytes, name)?,
            "obj" => {
                let s = std::str::from_utf8(bytes).map_err(|_| "invalid UTF-8 in OBJ")?;
                parse_obj(s, name)?
            }
            other => {
                return Err(format!(
                    "unsupported input mesh format '{other}' (use .glb, .ply, .obj, or .stl)"
                ))
            }
        };
        let prev = Arc::clone(&self.asset);
        self.push_history(prev);
        self.asset = Arc::new(AssetState {
            mesh: m,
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
        });
        Ok(self.inspect())
    }

    /// O(1) copy-on-write checkpoint (Arc pointer clone).
    pub fn checkpoint(&mut self, tag: &str) {
        self.checkpoints
            .insert(tag.to_string(), Arc::clone(&self.asset));
    }

    /// O(1) copy-on-write rollback to a named checkpoint.
    pub fn rollback(&mut self, tag: &str) -> Result<(), String> {
        let snap = self
            .checkpoints
            .get(tag)
            .cloned()
            .ok_or_else(|| format!("unknown checkpoint '{tag}'"))?;
        let prev = Arc::clone(&self.asset);
        self.push_history(prev);
        self.asset = snap;
        Ok(())
    }

    /// O(1) copy-on-write undo of the previous mutation.
    pub fn undo(&mut self) -> Result<(), String> {
        let prev = self
            .history
            .pop_back()
            .ok_or_else(|| "nothing to undo".to_string())?;
        self.asset = prev;
        Ok(())
    }

    pub fn reset(&mut self) {
        let prev = Arc::clone(&self.asset);
        self.push_history(prev);
        self.asset = Arc::new(AssetState::new());
    }

    pub fn inspect(&self) -> String {
        let st = self.asset.mesh.stats();
        format_summary_with_stats(true, 0.0, &self.asset, &st, self.asset.mesh.tris.len(), &[])
    }

    pub fn inspect_json(&self) -> String {
        let st = self.asset.mesh.stats();
        format_summary_json_with_stats(true, 0.0, &self.asset, &st, &[])
    }

    pub fn eval(&mut self, script: &str, strict: bool) -> EvalOutcome {
        let t0 = start_timer();
        let prev_tris = self.asset.mesh.tris.len();
        let snapshot = Arc::clone(&self.asset);
        let mut work = (*self.asset).clone();
        let mut errors: Vec<String> = Vec::new();
        let mut asserts: Vec<String> = Vec::new();
        let mut contract_failed = false;

        for (line_no, raw) in join_pipe_statements(script) {
            let stmt = raw.trim();
            if stmt.is_empty() {
                continue;
            }
            if let Some(expr) = parse_assert_clause(stmt) {
                asserts.push(expr);
                continue;
            }
            if let Err(e) = exec_pipe(&mut work, stmt, &mut asserts) {
                errors.push(format!("line {line_no}: {e}"));
                break;
            }
        }

        // Compute MeshStats ONCE and reuse across asserts, text summary, and JSON summary!
        let st = work.mesh.stats();
        if errors.is_empty() {
            for expr in &asserts {
                if let Err(msg) = check_assert(&mut work, &st, expr) {
                    contract_failed = true;
                    errors.push(msg);
                }
            }
        }

        let ok = errors.is_empty();
        let ms = elapsed_ms(t0);
        // Report candidate `work` telemetry even on strict rollback so agents can diagnose contract failures!
        let summary = format_summary_with_stats(ok, ms, &work, &st, prev_tris, &errors);
        let json = format_summary_json_with_stats(ok, ms, &work, &st, &errors);
        if ok || !strict {
            self.push_history(snapshot);
            self.asset = Arc::new(work);
        }
        EvalOutcome {
            ok,
            contract_failed,
            elapsed_ms: ms,
            summary,
            json,
            errors,
        }
    }
}

fn check_assert(
    asset: &mut AssetState,
    st: &hullyeah_core::mesh::MeshStats,
    expr: &str,
) -> Result<(), String> {
    let compact = expr.replace(' ', "");
    match compact.as_str() {
        "watertight" | "watertight==true" | "wt==ok" => {
            if !st.watertight {
                return Err(format!(
                    "assert watertight failed: B={} NM={} WC={} degen={}",
                    st.boundary_edges,
                    st.non_manifold_edges,
                    st.winding_conflicts,
                    st.degenerate_tris
                ));
            }
            return Ok(());
        }
        "grounded" | "grounded==true" => {
            if !st.grounded {
                return Err(format!(
                    "assert grounded failed: min.z={:.4}m",
                    st.bbox.min.z
                ));
            }
            return Ok(());
        }
        "stable" | "stable==true" => {
            let pr = asset
                .physics_report
                .clone()
                .unwrap_or_else(|| Arc::new(compute_physics_report(&asset.mesh, None, None)));
            if !pr.stable {
                return Err(format!(
                    "assert stable failed: com=[{:.4},{:.4},{:.4}] support_margin={:.4}m",
                    pr.total.com.x, pr.total.com.y, pr.total.com.z, pr.support_margin
                ));
            }
            return Ok(());
        }
        _ => {}
    }

    let (lhs, op, rhs_s) = if let Some((l, r)) = expr.split_once("<=") {
        (l.trim(), "<=", r.trim())
    } else if let Some((l, r)) = expr.split_once(">=") {
        (l.trim(), ">=", r.trim())
    } else if let Some((l, r)) = expr.split_once("==") {
        (l.trim(), "==", r.trim())
    } else if let Some((l, r)) = expr.split_once('<') {
        (l.trim(), "<", r.trim())
    } else if let Some((l, r)) = expr.split_once('>') {
        (l.trim(), ">", r.trim())
    } else {
        return Err(format!("unsupported assert expression '{expr}'"));
    };
    let rhs: f64 = rhs_s
        .parse()
        .map_err(|_| format!("expected numeric rhs in assert '{expr}'"))?;

    let val = match lhs {
        "tris" | "faces" => st.tris as f64,
        "verts" => st.verts as f64,
        "components" => st.components as f64,
        "boundary" | "boundary_edges" => st.boundary_edges as f64,
        "non_manifold" => st.non_manifold_edges as f64,
        "val_irr" | "valence_irregularity" => st.valence_irregularity,
        "sl_1k" | "small_loops_per_1k" => st.small_loops_per_1k,
        "small_loops" => st.small_loops as f64,
        "zf_pct" | "zero_face_pct" => st.zero_face_pct,
        "zero_faces" => st.zero_area_tris as f64,
        "height" => st.bbox.size().z,
        "hulls" => asset
            .hull_report
            .as_ref()
            .map_or(0.0, |h| h.hulls.len() as f64),
        "max_hull_verts" => asset
            .hull_report
            .as_ref()
            .map_or(0.0, |h| h.max_verts_per_hull as f64),
        "concavity" => asset
            .hull_report
            .as_ref()
            .map_or(1.0, |h| h.concavity_ratio),
        "uv_coverage" => asset.uv_report.as_ref().map_or(0.0, |u| u.coverage),
        "uv_charts" => asset.uv_report.as_ref().map_or(0.0, |u| u.charts as f64),
        "texel_cv" => asset.uv_report.as_ref().map_or(1.0, |u| u.texel_cv),
        "omega_p95_deg" => asset.uv_report.as_ref().map_or(180.0, |u| u.omega_p95_deg),
        "mean_ao" => asset.bake_report.as_ref().map_or(0.0, |b| b.mean_ao),
        "lods" => asset.lods.len() as f64,
        "materials" | "mats" => asset.mesh.used_material_count() as f64,
        "parts" => asset
            .mesh
            .used_part_count()
            .max(usize::from(!asset.mesh.tris.is_empty())) as f64,
        "mass" => asset
            .physics_report
            .as_ref()
            .map(|p| p.total.mass)
            .unwrap_or_else(|| compute_physics_report(&asset.mesh, None, None).total.mass),
        "support_margin" => asset
            .physics_report
            .as_ref()
            .map(|p| p.support_margin)
            .unwrap_or_else(|| compute_physics_report(&asset.mesh, None, None).support_margin),
        "tip_angle_deg" | "tip_angle" => asset
            .physics_report
            .as_ref()
            .map(|p| p.tip_angle_deg)
            .unwrap_or_else(|| compute_physics_report(&asset.mesh, None, None).tip_angle_deg),
        "com_visual_offset" => asset
            .physics_report
            .as_ref()
            .map(|p| p.com_visual_offset)
            .unwrap_or_else(|| compute_physics_report(&asset.mesh, None, None).com_visual_offset),
        "self_intersections" | "intersections" => {
            if let Some(ref ar) = asset.audit_report {
                (ar.within_intersections + ar.cross_intersections) as f64
            } else {
                let bvh = TriBvh::build(&asset.mesh);
                let limit = (rhs.max(0.0) as usize).saturating_add(1);
                bvh.count_self_intersections(&asset.mesh, limit) as f64
            }
        }
        "contact_islands" | "islands" => {
            let ar = asset
                .audit_report
                .get_or_insert_with(|| Arc::new(audit_mesh(&asset.mesh, AuditOptions::default())));
            ar.contact_islands as f64
        }
        "floating_parts" | "floaters" => {
            let ar = asset
                .audit_report
                .get_or_insert_with(|| Arc::new(audit_mesh(&asset.mesh, AuditOptions::default())));
            ar.floating_parts as f64
        }
        "macro_disconnected" => {
            let ar = asset
                .audit_report
                .get_or_insert_with(|| Arc::new(audit_mesh(&asset.mesh, AuditOptions::default())));
            ar.macro_disconnected_count as f64
        }
        "micro_floaters" => {
            let ar = asset
                .audit_report
                .get_or_insert_with(|| Arc::new(audit_mesh(&asset.mesh, AuditOptions::default())));
            ar.micro_floating_count as f64
        }
        "within_intersections" | "within_si" => {
            let ar = asset
                .audit_report
                .get_or_insert_with(|| Arc::new(audit_mesh(&asset.mesh, AuditOptions::default())));
            ar.within_intersections as f64
        }
        "cross_intersections" | "cross_si" => {
            let ar = asset
                .audit_report
                .get_or_insert_with(|| Arc::new(audit_mesh(&asset.mesh, AuditOptions::default())));
            ar.cross_intersections as f64
        }
        "panel_rms_deg" | "panel_rms" => {
            let ar = asset
                .audit_report
                .get_or_insert_with(|| Arc::new(audit_mesh(&asset.mesh, AuditOptions::default())));
            ar.panel_rms_deg
        }
        "sharp_edge_frac" => {
            let ar = asset
                .audit_report
                .get_or_insert_with(|| Arc::new(audit_mesh(&asset.mesh, AuditOptions::default())));
            ar.sharp_edge_frac
        }
        "grad_h_rms" => {
            let ar = asset
                .audit_report
                .get_or_insert_with(|| Arc::new(audit_mesh(&asset.mesh, AuditOptions::default())));
            ar.grad_h_rms
        }
        "sym_err" | "symmetry_err" => {
            let ar = asset
                .audit_report
                .get_or_insert_with(|| Arc::new(audit_mesh(&asset.mesh, AuditOptions::default())));
            ar.sym_err
        }
        "quads" => asset
            .quad_report
            .as_ref()
            .map_or(0.0, |q| q.quads.len() as f64),
        "quad_ratio" => asset.quad_report.as_ref().map_or(0.0, |q| q.quad_tri_ratio),
        "quad_face_ratio" => asset
            .quad_report
            .as_ref()
            .map_or(0.0, |q| q.quad_face_ratio),
        "quad_ang_out" => asset
            .quad_report
            .as_ref()
            .map_or(100.0, |q| q.angle_outliers_pct),
        "sl" | "loop_simplicity" => asset
            .quad_report
            .as_ref()
            .map_or(0.0, |q| q.loop_simplicity),
        "sfl" | "face_loop_simplicity" => asset
            .quad_report
            .as_ref()
            .map_or(0.0, |q| q.face_loop_simplicity),
        "sel" | "edge_loop_simplicity" => asset
            .quad_report
            .as_ref()
            .map_or(0.0, |q| q.edge_loop_simplicity),
        "quad_charts" => asset
            .quad_report
            .as_ref()
            .map_or(0.0, |q| q.chart_count as f64),
        "quad_irreg" => asset
            .quad_report
            .as_ref()
            .map_or(0.0, |q| q.irregular_verts as f64),
        "scaled_jacobian" | "sj_mean" => asset
            .quad_report
            .as_ref()
            .map_or(0.0, |q| q.scaled_jacobian_mean),
        "sj_min" => asset
            .quad_report
            .as_ref()
            .map_or(-1.0, |q| q.scaled_jacobian_min),
        "interface_completeness" | "ic" => asset
            .local_report
            .as_ref()
            .map_or(100.0, |l| l.interface_completeness_pct),
        "protected_faces" => asset
            .local_report
            .as_ref()
            .map_or(0.0, |l| l.protected_faces as f64),
        "local_defects" => asset
            .local_report
            .as_ref()
            .map_or(0.0, |l| l.defects_after as f64),
        other => return Err(format!("unknown assert metric '{other}'")),
    };

    let pass = match op {
        "<=" => val <= rhs + 1e-6,
        ">=" => val + 1e-6 >= rhs,
        "==" => (val - rhs).abs() <= 1e-6,
        "<" => val < rhs - 1e-9,
        ">" => val > rhs + 1e-9,
        _ => false,
    };
    if !pass {
        return Err(format!("assert {lhs} {op} {rhs} failed: got {val:.4}"));
    }
    Ok(())
}

fn format_summary_with_stats(
    ok: bool,
    ms: f64,
    asset: &AssetState,
    st: &MeshStats,
    prev_tris: usize,
    errors: &[String],
) -> String {
    let status = if ok { "OK" } else { "ROLLBACK" };
    let dt = st.tris as isize - prev_tris as isize;
    let sz = st.bbox.size();
    let wt = if st.watertight { "ok" } else { "open" };
    let genus = st.genus.map(|g| format!(" g={g}")).unwrap_or_default();
    let mut out = format!(
        "{status} [{ms:.2}ms] asset={} V={} F={} ({:+}) WT={wt} B={} NM={} WC={} C={}{genus}\n",
        asset.mesh.name,
        st.verts,
        st.tris,
        dt,
        st.boundary_edges,
        st.non_manifold_edges,
        st.winding_conflicts,
        st.components
    );
    out.push_str(&format!(
        "topo: val_irr={:.3} sl_1k={:.2} small_loops={} zf={:.2}%\n",
        st.valence_irregularity, st.small_loops_per_1k, st.small_loops, st.zero_face_pct
    ));
    out.push_str(&format!(
        "bounds: vol={:.4}m3 area={:.3}m2 size=[{:.2},{:.2},{:.2}] grounded={}\n",
        st.signed_volume, st.surface_area, sz.x, sz.y, sz.z, st.grounded
    ));
    if let Some(ref uv) = asset.uv_report {
        out.push_str(&format!(
            "uv: charts={} coverage={:.1}% overlap={} texel_cv={:.2} omega_p95={:.1}deg\n",
            uv.charts,
            uv.coverage * 100.0,
            uv.overlapping_charts,
            uv.texel_cv,
            uv.omega_p95_deg
        ));
    }
    if asset.mesh.used_part_count() > 1 {
        let pnames: Vec<&str> = asset
            .mesh
            .used_part_ids()
            .into_iter()
            .filter_map(|pid| asset.mesh.part_names.get(pid as usize).map(|s| s.as_str()))
            .collect();
        out.push_str(&format!(
            "parts: count={} [{}]\n",
            pnames.len(),
            pnames.join(", ")
        ));
    }
    if asset.mesh.has_materials() {
        let mut names: Vec<&str> = Vec::new();
        for m in &asset.mesh.materials {
            names.push(&m.name);
        }
        out.push_str(&format!(
            "materials: count={} [{}]\n",
            asset.mesh.used_material_count(),
            names.join(", ")
        ));
    }
    if let Some(ref br) = asset.bake_report {
        let alb_s = if br.albedo_png.is_some() {
            " albedo=yes"
        } else {
            ""
        };
        let orm_s = if br.orm_png.is_some() { " orm=yes" } else { "" };
        out.push_str(&format!(
            "bake: res={}x{} texels={} mean_ao={:.2} avg_nrm_delta={:.1}deg{alb_s}{orm_s}\n",
            br.resolution, br.resolution, br.baked_texels, br.mean_ao, br.mean_normal_delta_deg
        ));
    }
    if !asset.lods.is_empty() {
        let ls = asset
            .lods
            .iter()
            .map(|(n, m)| format!("{n}:{}t", m.tris.len()))
            .collect::<Vec<_>>()
            .join(" ");
        out.push_str(&format!("lods: {ls}\n"));
    }
    if let Some(ref hr) = asset.hull_report {
        out.push_str(&format!(
            "hulls: count={} max_verts={} concavity={:.1}% hull_vol={:.4}m3\n",
            hr.hulls.len(),
            hr.max_verts_per_hull,
            hr.concavity_ratio * 100.0,
            hr.total_hull_volume
        ));
    }
    if let Some(ref pr) = asset.physics_report {
        let b = &pr.total;
        out.push_str(&format!(
            "physics: mass={:.3}kg rho={:.0}kg/m3 com=[{:.3},{:.3},{:.3}] I=[{:.3e},{:.3e},{:.3e}] stable={} margin={:.3}m tip={:.1}deg\n",
            b.mass, b.density, b.com.x, b.com.y, b.com.z,
            b.principal_inertia[0], b.principal_inertia[1], b.principal_inertia[2],
            pr.stable, pr.support_margin, pr.tip_angle_deg
        ));
    }
    if let Some(ref sr) = asset.stabilize_report {
        out.push_str(&format!(
            "stabilize: margin={:.3}->{:.3}m tip={:.1}->{:.1}deg stable={} dvol={:.3}%\n",
            sr.margin_before,
            sr.margin_after,
            sr.tip_angle_before_deg,
            sr.tip_angle_after_deg,
            sr.stable_after,
            sr.volume_rel_delta * 100.0
        ));
    }
    if let Some(ref fr) = asset.fair_report {
        out.push_str(&format!(
            "fair: iters={} panel_rms={:.2}->{:.2}deg dvol={:.3}% max_disp={:.4}m\n",
            fr.iters_applied,
            fr.panel_rms_before_deg,
            fr.panel_rms_after_deg,
            fr.volume_rel_delta * 100.0,
            fr.max_displacement
        ));
    }
    if let Some(ref ar) = asset.audit_report {
        out.push_str(&format!(
            "audit: islands={} float={} (macro={},micro={}) si_in={} si_cross={} panel_rms={:.2}deg sym={:.4}\n",
            ar.contact_islands, ar.floating_parts, ar.macro_disconnected_count, ar.micro_floating_count,
            ar.within_intersections, ar.cross_intersections, ar.panel_rms_deg, ar.sym_err
        ));
    }
    if let Some(ref qr) = asset.quad_report {
        out.push_str(&format!(
            "quads: count={} tris={} quad_ratio={:.1}% sl={:.3} charts={} irreg={} sj={:.3} ang_out={:.2}% avg_dev={:.1}deg\n",
            qr.quads.len(),
            qr.residual_tris.len(),
            qr.quad_tri_ratio * 100.0,
            qr.loop_simplicity,
            qr.chart_count,
            qr.irregular_verts,
            qr.scaled_jacobian_mean,
            qr.angle_outliers_pct,
            qr.mean_angle_dev_deg
        ));
    }
    if let Some(ref lr) = asset.local_report {
        out.push_str(&format!(
            "local: K={} R={} U_out={} seam={} IC={:.1}% defects={}->{} min_q={:.2}->{:.2}\n",
            lr.protected_faces,
            lr.band_faces,
            lr.edited_faces_after,
            lr.interface_edges,
            lr.interface_completeness_pct,
            lr.defects_before,
            lr.defects_after,
            lr.min_quality_before,
            lr.min_quality_after
        ));
    }
    for e in errors {
        out.push_str(&format!("error: {e}\n"));
    }
    out
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Zero-dependency structured JSON telemetry matching Forma's `--json` CLI ergonomics.
pub fn format_summary_json(
    ok: bool,
    elapsed_ms: f64,
    asset: &AssetState,
    errors: &[String],
) -> String {
    let st = asset.mesh.stats();
    format_summary_json_with_stats(ok, elapsed_ms, asset, &st, errors)
}

fn format_summary_json_with_stats(
    ok: bool,
    elapsed_ms: f64,
    asset: &AssetState,
    st: &MeshStats,
    errors: &[String],
) -> String {
    let bb = st.bbox;
    let sz = bb.size();
    let mut s = String::with_capacity(1024);
    s.push('{');
    let genus_json = st
        .genus
        .map(|g| g.to_string())
        .unwrap_or_else(|| "null".to_string());
    s.push_str(&format!(
        "\"ok\":{},\"elapsed_ms\":{:.3},\"asset\":{},\"verts\":{},\"tris\":{},\"watertight\":{},\"boundary_edges\":{},\"non_manifold_edges\":{},\"winding_conflicts\":{},\"valence_irregularity\":{:.5},\"small_loops\":{},\"small_loops_per_1k\":{:.4},\"zero_area_tris\":{},\"zero_face_pct\":{:.4},\"components\":{},\"genus\":{},\"volume\":{:.6},\"area\":{:.6},\"grounded\":{},\"bbox\":{{\"min\":[{:.6},{:.6},{:.6}],\"max\":[{:.6},{:.6},{:.6}],\"size\":[{:.6},{:.6},{:.6}]}}",
        ok,
        elapsed_ms,
        json_escape(&asset.mesh.name),
        st.verts,
        st.tris,
        st.watertight,
        st.boundary_edges,
        st.non_manifold_edges,
        st.winding_conflicts,
        st.valence_irregularity,
        st.small_loops,
        st.small_loops_per_1k,
        st.zero_area_tris,
        st.zero_face_pct,
        st.components,
        genus_json,
        st.signed_volume.abs(),
        st.surface_area,
        st.grounded,
        bb.min.x, bb.min.y, bb.min.z,
        bb.max.x, bb.max.y, bb.max.z,
        sz.x, sz.y, sz.z,
    ));

    let part_ids = asset.mesh.used_part_ids();
    let parts_json: Vec<String> = part_ids
        .iter()
        .map(|&pid| {
            let name = asset
                .mesh
                .part_names
                .get(pid as usize)
                .map(|n| n.as_str())
                .unwrap_or("part");
            json_escape(name)
        })
        .collect();
    s.push_str(&format!(",\"parts\":[{}]", parts_json.join(",")));

    let mats_json: Vec<String> = asset
        .mesh
        .materials
        .iter()
        .map(|m| {
            format!(
                "{{\"name\":{},\"base_color\":[{:.4},{:.4},{:.4},{:.4}],\"metallic\":{:.4},\"roughness\":{:.4}}}",
                json_escape(&m.name),
                m.base_color[0], m.base_color[1], m.base_color[2], m.base_color[3],
                m.metallic, m.roughness
            )
        })
        .collect();
    s.push_str(&format!(",\"materials\":[{}]", mats_json.join(",")));

    if let Some(ref uv) = asset.uv_report {
        s.push_str(&format!(
            ",\"uv\":{{\"charts\":{},\"coverage\":{:.5},\"overlap\":{},\"texel_cv\":{:.5},\"omega_p95_deg\":{:.4}}}",
            uv.charts, uv.coverage, uv.overlapping_charts, uv.texel_cv, uv.omega_p95_deg
        ));
    }
    if let Some(ref br) = asset.bake_report {
        s.push_str(&format!(
            ",\"bake\":{{\"resolution\":{},\"texels\":{},\"mean_ao\":{:.5},\"avg_nrm_delta_deg\":{:.3},\"albedo\":{},\"orm\":{}}}",
            br.resolution, br.baked_texels, br.mean_ao, br.mean_normal_delta_deg,
            br.albedo_png.is_some(), br.orm_png.is_some()
        ));
    }
    if !asset.lods.is_empty() {
        let lods_json: Vec<String> = asset
            .lods
            .iter()
            .map(|(n, m)| format!("{{\"name\":{},\"tris\":{}}}", json_escape(n), m.tris.len()))
            .collect();
        s.push_str(&format!(",\"lods\":[{}]", lods_json.join(",")));
    }
    if let Some(ref hr) = asset.hull_report {
        s.push_str(&format!(
            ",\"hulls\":{{\"count\":{},\"max_verts\":{},\"concavity\":{:.5},\"volume\":{:.6}}}",
            hr.hulls.len(),
            hr.max_verts_per_hull,
            hr.concavity_ratio,
            hr.total_hull_volume
        ));
    }
    if let Some(ref pr) = asset.physics_report {
        let b = &pr.total;
        s.push_str(&format!(
            ",\"physics\":{{\"mass\":{:.6},\"density\":{:.3},\"com\":[{:.6},{:.6},{:.6}],\"inertia\":[{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e}],\"principal_inertia\":[{:.8e},{:.8e},{:.8e}],\"stable\":{},\"support_margin\":{:.6},\"tip_angle_deg\":{:.3},\"com_visual_offset\":{:.6}}}",
            b.mass, b.density, b.com.x, b.com.y, b.com.z,
            b.inertia[0], b.inertia[1], b.inertia[2], b.inertia[3], b.inertia[4], b.inertia[5],
            b.principal_inertia[0], b.principal_inertia[1], b.principal_inertia[2],
            pr.stable, pr.support_margin, pr.tip_angle_deg, pr.com_visual_offset
        ));
    }
    if let Some(ref sr) = asset.stabilize_report {
        s.push_str(&format!(
            ",\"stabilize\":{{\"margin_before\":{:.6},\"margin_after\":{:.6},\"tip_angle_before_deg\":{:.3},\"tip_angle_after_deg\":{:.3},\"stable_after\":{},\"shift_xy\":[{:.6},{:.6}],\"volume_rel_delta\":{:.6}}}",
            sr.margin_before, sr.margin_after, sr.tip_angle_before_deg, sr.tip_angle_after_deg,
            sr.stable_after, sr.shift_xy[0], sr.shift_xy[1], sr.volume_rel_delta
        ));
    }
    if let Some(ref fr) = asset.fair_report {
        s.push_str(&format!(
            ",\"fair\":{{\"iters\":{},\"panel_rms_before_deg\":{:.4},\"panel_rms_after_deg\":{:.4},\"volume_rel_delta\":{:.6},\"max_displacement\":{:.6}}}",
            fr.iters_applied, fr.panel_rms_before_deg, fr.panel_rms_after_deg,
            fr.volume_rel_delta, fr.max_displacement
        ));
    }
    if let Some(ref ar) = asset.audit_report {
        s.push_str(&format!(
            ",\"audit\":{{\"components\":{},\"contact_islands\":{},\"floating_parts\":{},\"macro_disconnected\":{},\"micro_floaters\":{},\"floating_vol_frac\":{:.6},\"min_floating_gap\":{:.6},\"within_intersections\":{},\"cross_intersections\":{},\"intersecting_faces\":{},\"sharp_edge_frac\":{:.5},\"panel_rms_deg\":{:.4},\"grad_h_rms\":{:.4},\"sym_err\":{:.6},\"sym_err_x\":{:.6},\"sym_err_y\":{:.6}}}",
            ar.num_components, ar.contact_islands, ar.floating_parts, ar.macro_disconnected_count,
            ar.micro_floating_count, ar.floating_vol_frac, ar.min_floating_gap,
            ar.within_intersections, ar.cross_intersections, ar.intersecting_faces,
            ar.sharp_edge_frac, ar.panel_rms_deg, ar.grad_h_rms, ar.sym_err, ar.sym_err_x, ar.sym_err_y
        ));
    }
    if let Some(ref qr) = asset.quad_report {
        s.push_str(&format!(
            ",\"quads\":{{\"count\":{},\"residual_tris\":{},\"quad_ratio\":{:.5},\"quad_face_ratio\":{:.5},\"loop_simplicity\":{:.5},\"face_loop_simplicity\":{:.5},\"edge_loop_simplicity\":{:.5},\"chart_count\":{},\"irregular_verts\":{},\"scaled_jacobian_mean\":{:.5},\"scaled_jacobian_min\":{:.5},\"mean_angle_dev_deg\":{:.3},\"angle_outliers_pct\":{:.3},\"mean_dihedral_deg\":{:.3},\"non_manifold_edges\":{}}}",
            qr.quads.len(), qr.residual_tris.len(), qr.quad_tri_ratio, qr.quad_face_ratio,
            qr.loop_simplicity, qr.face_loop_simplicity, qr.edge_loop_simplicity,
            qr.chart_count, qr.irregular_verts, qr.scaled_jacobian_mean, qr.scaled_jacobian_min,
            qr.mean_angle_dev_deg, qr.angle_outliers_pct, qr.mean_dihedral_deg, qr.non_manifold_edges
        ));
    }
    if let Some(ref lr) = asset.local_report {
        s.push_str(&format!(
            ",\"local\":{{\"protected_faces\":{},\"protected_verts\":{},\"band_faces\":{},\"interior_faces_before\":{},\"edited_faces_after\":{},\"interface_edges\":{},\"interface_completeness_pct\":{:.3},\"defects_before\":{},\"defects_after\":{},\"min_quality_before\":{:.4},\"min_quality_after\":{:.4},\"holes_filled\":{}}}",
            lr.protected_faces, lr.protected_verts, lr.band_faces, lr.interior_faces_before,
            lr.edited_faces_after, lr.interface_edges, lr.interface_completeness_pct,
            lr.defects_before, lr.defects_after, lr.min_quality_before, lr.min_quality_after,
            lr.holes_filled
        ));
    }

    let errs_json: Vec<String> = errors.iter().map(|e| json_escape(e)).collect();
    s.push_str(&format!(",\"errors\":[{}]", errs_json.join(",")));
    s.push_str("}\n");
    s
}

fn join_pipe_statements(src: &str) -> Vec<(usize, String)> {
    let mut out: Vec<(usize, String)> = Vec::new();
    for (idx, raw) in src.lines().enumerate() {
        let ln = idx + 1;
        let stripped = strip_comment(raw).trim();
        if stripped.is_empty() {
            continue;
        }
        if stripped.starts_with('|') {
            if let Some(last) = out.last_mut() {
                last.1.push(' ');
                last.1.push_str(stripped);
            } else {
                out.push((ln, stripped.to_string()));
            }
        } else {
            out.push((ln, stripped.to_string()));
        }
    }
    out
}

fn strip_comment(line: &str) -> &str {
    let mut in_str = false;
    for (i, ch) in line.char_indices() {
        if ch == '"' {
            in_str = !in_str;
        } else if ch == '#' && !in_str {
            return &line[..i];
        }
    }
    line
}

#[derive(Debug, Clone)]
enum Val {
    Num(f64),
    Bool(bool),
    Str(String),
}

impl Val {
    fn as_f64(&self) -> Result<f64, String> {
        match self {
            Val::Num(n) => Ok(*n),
            _ => Err(format!("expected number, got {self:?}")),
        }
    }
    fn as_bool(&self) -> Result<bool, String> {
        match self {
            Val::Bool(b) => Ok(*b),
            Val::Str(s) if s == "true" => Ok(true),
            Val::Str(s) if s == "false" => Ok(false),
            _ => Err(format!("expected bool, got {self:?}")),
        }
    }
    fn as_str(&self) -> Result<String, String> {
        match self {
            Val::Str(s) => Ok(s.clone()),
            Val::Num(n) => Ok(format!("{n}")),
            Val::Bool(b) => Ok(format!("{b}")),
        }
    }
}

struct Call {
    name: String,
    pos: Vec<Val>,
    kw: BTreeMap<String, Val>,
}

fn parse_assert_clause(s: &str) -> Option<String> {
    let trimmed = s.trim();
    let rest = trimmed.strip_prefix("assert")?;
    let next = rest.chars().next()?;
    if next.is_ascii_alphanumeric() || next == '_' {
        return None;
    }
    let rest = rest.trim();
    let expr = if let Some(inner) = rest.strip_prefix('(').and_then(|x| x.strip_suffix(')')) {
        inner.trim()
    } else {
        rest
    };
    if expr.is_empty() {
        None
    } else {
        Some(expr.to_string())
    }
}

fn exec_pipe(asset: &mut AssetState, stmt: &str, asserts: &mut Vec<String>) -> Result<(), String> {
    let (lhs_name, rhs) = if let Some((l, r)) = split_assign(stmt) {
        (Some(l.trim().to_string()), r.trim())
    } else {
        (None, stmt)
    };
    let stages = split_top_level(rhs, '|');
    for (idx, st) in stages.iter().enumerate() {
        let trimmed = st.trim();
        if let Some(expr) = parse_assert_clause(trimmed) {
            asserts.push(expr);
            continue;
        }
        if idx == 0 && !trimmed.contains('(') {
            continue;
        }
        let call = parse_call(trimmed)?;
        match call.name.as_str() {
            "scan_fixture" | "fixture" => {
                let kind = get_str(&call, 0, "kind")?;
                let subdiv = opt_f64(&call, "subdiv")?.unwrap_or(6.0) as usize;
                let noise = opt_f64(&call, "noise")?.unwrap_or(0.0);
                let holes = opt_f64(&call, "holes")?.unwrap_or(0.0) as usize;
                let floaters = opt_f64(&call, "floaters")?.unwrap_or(0.0) as usize;
                let flip = opt_f64(&call, "flip")?.unwrap_or(0.0);
                let scale = opt_f64(&call, "scale")?.unwrap_or(1.0);
                let mut m =
                    generate_scan_fixture(&kind, subdiv, noise, holes, floaters, flip, scale)?;
                if let Some(ref n) = lhs_name {
                    m.name = n.clone();
                }
                *asset = AssetState {
                    mesh: m,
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
                };
            }
            "load" => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let path = get_str(&call, 0, "path")?;
                    let bytes =
                        fs::read(&path).map_err(|e| format!("failed to read '{path}': {e}"))?;
                    let ext = path.rsplit('.').next().unwrap_or("");
                    let name = lhs_name.clone().unwrap_or_else(|| {
                        path.rsplit('/')
                            .next()
                            .unwrap_or("asset")
                            .split('.')
                            .next()
                            .unwrap_or("asset")
                            .to_string()
                    });
                    let m: Mesh = match ext.to_ascii_lowercase().as_str() {
                        "glb" => parse_glb(&bytes, name)?,
                        "ply" => parse_ply(&bytes, name)?,
                        "stl" => parse_stl(&bytes, name)?,
                        "obj" => {
                            let s = std::str::from_utf8(&bytes).map_err(|_| "invalid UTF-8 OBJ")?;
                            parse_obj(s, name)?
                        }
                        other => return Err(format!("unsupported format '{other}'")),
                    };
                    *asset = AssetState {
                        mesh: m,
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
                    };
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = call;
                    return Err(
                        "load(path) requires native filesystem; in WASM pass bytes via loadMesh()"
                            .into(),
                    );
                }
            }
            "weld" => {
                let eps = opt_f64_pos(&call, 0, "eps")?.unwrap_or(1e-4);
                let preserve = opt_bool(&call, "preserve_parts")?
                    .or(opt_bool(&call, "per_part")?)
                    .unwrap_or(asset.mesh.used_part_count() > 1);
                weld_ex(&mut asset.mesh, eps, preserve);
                asset.quad_report = None;
            }
            "repair_non_manifold" | "fix_manifold" => {
                repair_non_manifold(&mut asset.mesh);
                asset.quad_report = None;
            }
            "keep_largest" => {
                let n = opt_f64_pos(&call, 0, "n")?.unwrap_or(1.0).max(1.0) as usize;
                let preserve = opt_bool(&call, "preserve_parts")?
                    .or(opt_bool(&call, "per_part")?)
                    .unwrap_or(false);
                prune_components_ex(&mut asset.mesh, Some(n), 0.0, preserve);
                asset.quad_report = None;
            }
            "prune_small" => {
                let min_ratio = opt_f64_pos(&call, 0, "min_ratio")?.unwrap_or(0.01);
                let preserve = opt_bool(&call, "preserve_parts")?
                    .or(opt_bool(&call, "per_part")?)
                    .unwrap_or(asset.mesh.used_part_count() > 1);
                prune_components_ex(&mut asset.mesh, None, min_ratio, preserve);
                asset.quad_report = None;
            }
            "fix_normals" => {
                fix_normals(&mut asset.mesh);
                asset.quad_report = None;
            }
            "fill_holes" => {
                let max_edges = opt_f64_pos(&call, 0, "max_edges")?
                    .unwrap_or(512.0)
                    .max(3.0) as usize;
                fill_holes(&mut asset.mesh, max_edges);
                // Caps only append triangles. Existing authored pairs stay valid.
                asset.mesh.surfaces.clear();
                asset.mesh.tri_surface.clear();
                asset.quad_report = None;
            }
            "rotate" | "rot" => {
                let rx = opt_f64(&call, "x")?
                    .or(opt_f64_pos(&call, 0, "x")?)
                    .unwrap_or(0.0);
                let ry = opt_f64(&call, "y")?
                    .or(opt_f64_pos(&call, 1, "y")?)
                    .unwrap_or(0.0);
                let rz = opt_f64(&call, "z")?
                    .or(opt_f64_pos(&call, 2, "z")?)
                    .unwrap_or(0.0);
                rotate_euler(&mut asset.mesh, rx, ry, rz);
                if let Some(ref mut hm) = asset.high_mesh {
                    rotate_euler(Arc::make_mut(hm), rx, ry, rz);
                }
                asset.hull_report = None;
                asset.physics_report = None;
            }
            "move" | "translate" => {
                let dx = opt_f64(&call, "x")?
                    .or(opt_f64_pos(&call, 0, "x")?)
                    .unwrap_or(0.0);
                let dy = opt_f64(&call, "y")?
                    .or(opt_f64_pos(&call, 1, "y")?)
                    .unwrap_or(0.0);
                let dz = opt_f64(&call, "z")?
                    .or(opt_f64_pos(&call, 2, "z")?)
                    .unwrap_or(0.0);
                let d = Vec3::new(dx, dy, dz);
                for v in &mut asset.mesh.verts {
                    *v = *v + d;
                }
                asset.mesh.translate_surfaces(d);
                if let Some(ref mut hm) = asset.high_mesh {
                    let hm_mut = Arc::make_mut(hm);
                    for v in &mut hm_mut.verts {
                        *v = *v + d;
                    }
                    hm_mut.translate_surfaces(d);
                }
                asset.hull_report = None;
                asset.physics_report = None;
            }
            "scale" => {
                let (sx, sy, sz) = if call.kw.contains_key("x")
                    || call.kw.contains_key("y")
                    || call.kw.contains_key("z")
                    || call.pos.len() >= 3
                {
                    let sx = opt_f64(&call, "x")?
                        .or(opt_f64_pos(&call, 0, "x")?)
                        .unwrap_or(1.0);
                    let sy = opt_f64(&call, "y")?
                        .or(opt_f64_pos(&call, 1, "y")?)
                        .unwrap_or(1.0);
                    let sz = opt_f64(&call, "z")?
                        .or(opt_f64_pos(&call, 2, "z")?)
                        .unwrap_or(1.0);
                    (sx, sy, sz)
                } else {
                    let s = opt_f64_pos(&call, 0, "s")?
                        .or(opt_f64(&call, "factor")?)
                        .ok_or("scale requires factor or x/y/z")?;
                    (s, s, s)
                };
                if sx.abs() < 1e-12 || sy.abs() < 1e-12 || sz.abs() < 1e-12 {
                    return Err("scale factor must be non-zero".into());
                }
                for v in &mut asset.mesh.verts {
                    *v = Vec3::new(v.x * sx, v.y * sy, v.z * sz);
                }
                if sx > 0.0 && (sx - sy).abs() <= 1e-9 * sx && (sx - sz).abs() <= 1e-9 * sx {
                    asset.mesh.scale_surfaces_uniform(sx);
                } else {
                    asset.mesh.surfaces.clear();
                    asset.mesh.tri_surface.clear();
                }
                if sx * sy * sz < 0.0 {
                    fix_normals(&mut asset.mesh);
                    asset.quad_report = None;
                }
                if let Some(ref mut hm) = asset.high_mesh {
                    let hm_mut = Arc::make_mut(hm);
                    for v in &mut hm_mut.verts {
                        *v = Vec3::new(v.x * sx, v.y * sy, v.z * sz);
                    }
                    if sx * sy * sz < 0.0 {
                        fix_normals(hm_mut);
                    }
                }
                asset.hull_report = None;
                asset.physics_report = None;
            }
            "unit" | "units" | "from_units" => {
                let u = get_str(&call, 0, "unit")?;
                let s = unit_to_meters(&u)?;
                scale_asset_uniform(asset, s);
            }
            "align_z0" => {
                normalize(&mut asset.mesh, None, false, true);
                if let Some(ref mut hm) = asset.high_mesh {
                    normalize(Arc::make_mut(hm), None, false, true);
                }
                asset.hull_report = None;
                asset.physics_report = None;
            }
            "reorient" | "up_axis" => {
                let up = get_str(&call, 0, "up")?;
                reorient_up(&mut asset.mesh, &up)?;
                if let Some(ref mut hm) = asset.high_mesh {
                    reorient_up(Arc::make_mut(hm), &up)?;
                }
            }
            "normalize" => {
                let h = opt_f64(&call, "height")?;
                let center = opt_bool(&call, "center")?.unwrap_or(true);
                let ground = opt_bool(&call, "ground")?.unwrap_or(true);
                normalize(&mut asset.mesh, h, center, ground);
                if let Some(ref mut hm) = asset.high_mesh {
                    normalize(Arc::make_mut(hm), h, center, ground);
                }
                asset.physics_report = None;
            }
            "align_principal" | "align_pca" => {
                let prefer_up = call
                    .kw
                    .get("up")
                    .or_else(|| call.kw.get("prefer_up"))
                    .and_then(|v| v.as_str().ok())
                    .unwrap_or_else(|| "z".to_string());
                let mode = call
                    .kw
                    .get("mode")
                    .and_then(|v| v.as_str().ok())
                    .unwrap_or_else(|| "auto".to_string());
                align_principal(&mut asset.mesh, &prefer_up, &mode);
                if let Some(ref mut hm) = asset.high_mesh {
                    align_principal(Arc::make_mut(hm), &prefer_up, &mode);
                }
                asset.hull_report = None;
                asset.physics_report = None;
            }
            "flatten_base" | "flat_base" => {
                let tol = opt_f64(&call, "tol")?
                    .or(opt_f64_pos(&call, 0, "tol")?)
                    .unwrap_or(0.02);
                let depth = opt_f64(&call, "depth")?;
                flatten_base(&mut asset.mesh, tol, depth);
                asset.mesh.clear_topology_hints();
                asset.uv_report = None;
                asset.bake_report = None;
                asset.hull_report = None;
                asset.physics_report = None;
                asset.quad_report = None;
            }
            "simplify_planar" | "planar_simplify" => {
                if asset.high_mesh.is_none() {
                    asset.high_mesh = Some(Arc::new(asset.mesh.clone()));
                }
                let angle = opt_f64(&call, "angle")?
                    .or(opt_f64_pos(&call, 0, "angle")?)
                    .unwrap_or(2.0);
                let tol = opt_f64(&call, "tol")?
                    .or(opt_f64_pos(&call, 1, "tol")?)
                    .unwrap_or(1e-4);
                simplify_planar(&mut asset.mesh, angle, tol);
                asset.mesh.clear_topology_hints();
                asset.uv_report = None;
                asset.bake_report = None;
                asset.hull_report = None;
                asset.physics_report = None;
                asset.quad_report = None;
            }
            "subdivide" | "subdiv" | "loop_subdivide" => {
                let levels = opt_f64_pos(&call, 0, "levels")?
                    .or(opt_f64(&call, "level")?)
                    .unwrap_or(1.0)
                    .clamp(0.0, 4.0) as usize;
                let compensate = opt_bool(&call, "compensate")?.unwrap_or(true);
                let crease_angle_deg =
                    opt_f64(&call, "crease")?.or(opt_f64(&call, "crease_angle")?);
                let wpi_iters = opt_f64(&call, "iters")?.unwrap_or(12.0).max(1.0) as usize;
                subdivide_loop(
                    &mut asset.mesh,
                    SubdivOptions {
                        levels,
                        compensate,
                        crease_angle_deg,
                        wpi_iters,
                    },
                );
                asset.mesh.clear_topology_hints();
                // UVs and vertex colors are smoothly subdivided & preserved!
                asset.bake_report = None;
                asset.hull_report = None;
                asset.physics_report = None;
                asset.quad_report = None;
                asset.local_report = None;
            }
            "remesh" | "retopo" => {
                if asset.high_mesh.is_none() {
                    asset.high_mesh = Some(Arc::new(asset.mesh.clone()));
                }
                let target = opt_f64_pos(&call, 0, "tris")?
                    .or(opt_f64(&call, "target")?)
                    .unwrap_or(asset.mesh.tris.len() as f64) as usize;
                let iters = opt_f64(&call, "iters")?.unwrap_or(3.0) as usize;
                remesh_isotropic(&mut asset.mesh, target, iters);
                asset.mesh.clear_topology_hints();
                asset.uv_report = None;
                asset.bake_report = None;
                asset.hull_report = None;
                asset.physics_report = None;
                asset.quad_report = None;
                asset.local_report = None;
            }
            "local_remesh" | "local_refine" | "refine_local" => {
                if asset.high_mesh.is_none() {
                    asset.high_mesh = Some(Arc::new(asset.mesh.clone()));
                }
                let selection = if let Some(part_v) = call.kw.get("part") {
                    LocalSelection::Part(part_v.as_str()?)
                } else if let Some(r) = opt_f64(&call, "radius")? {
                    let cx = opt_f64(&call, "cx")?.unwrap_or(0.0);
                    let cy = opt_f64(&call, "cy")?.unwrap_or(0.0);
                    let cz = opt_f64(&call, "cz")?.unwrap_or(0.0);
                    LocalSelection::Sphere {
                        center: Vec3::new(cx, cy, cz),
                        radius: r,
                    }
                } else if call.kw.contains_key("min_x")
                    || call.kw.contains_key("max_x")
                    || call.kw.contains_key("min_y")
                    || call.kw.contains_key("max_y")
                    || call.kw.contains_key("min_z")
                    || call.kw.contains_key("max_z")
                {
                    let min = Vec3::new(
                        opt_f64(&call, "min_x")?.unwrap_or(f64::NEG_INFINITY),
                        opt_f64(&call, "min_y")?.unwrap_or(f64::NEG_INFINITY),
                        opt_f64(&call, "min_z")?.unwrap_or(f64::NEG_INFINITY),
                    );
                    let max = Vec3::new(
                        opt_f64(&call, "max_x")?.unwrap_or(f64::INFINITY),
                        opt_f64(&call, "max_y")?.unwrap_or(f64::INFINITY),
                        opt_f64(&call, "max_z")?.unwrap_or(f64::INFINITY),
                    );
                    LocalSelection::Box { min, max }
                } else {
                    let mode = call
                        .kw
                        .get("select")
                        .or_else(|| call.kw.get("mode"))
                        .or_else(|| call.pos.first())
                        .and_then(|v| v.as_str().ok())
                        .unwrap_or_else(|| "auto".to_string());
                    match mode.to_ascii_lowercase().as_str() {
                        "auto" | "defects" | "all" => LocalSelection::AutoDefects,
                        "intersections" | "self_intersections" | "si" => LocalSelection::SelfIntersections,
                        "slivers" | "quality" => LocalSelection::Slivers,
                        "holes" | "boundary" => LocalSelection::Holes,
                        other => return Err(format!("unknown local_remesh select mode '{other}' (expected auto|intersections|slivers|holes, or part=/radius=/min_z=/max_z=)")),
                    }
                };
                let rings = opt_f64(&call, "rings")?.unwrap_or(1.0).max(0.0) as usize;
                let iters = opt_f64(&call, "iters")?.unwrap_or(3.0).max(1.0) as usize;
                let target_edge_len = opt_f64(&call, "edge_len")?;
                let density = opt_f64(&call, "density")?.unwrap_or(1.0);
                let sliver_thresh = opt_f64(&call, "sliver")?.unwrap_or(0.30);
                let smooth = opt_f64(&call, "smooth")?.unwrap_or(0.35);
                let project = opt_bool(&call, "project")?.unwrap_or(true);
                let fill_open_holes = opt_bool(&call, "fill_holes")?.unwrap_or(true);
                let max_hole_edges =
                    opt_f64(&call, "max_edges")?.unwrap_or(128.0).max(3.0) as usize;

                let lr = local_remesh(
                    &mut asset.mesh,
                    &LocalRemeshOptions {
                        selection,
                        rings,
                        iters,
                        target_edge_len,
                        density,
                        sliver_thresh,
                        smooth,
                        project,
                        fill_open_holes,
                        max_hole_edges,
                    },
                );
                asset.local_report = Some(Arc::new(lr));
                asset.mesh.clear_topology_hints();
                if !asset.mesh.has_uvs() {
                    asset.uv_report = None;
                }
                asset.bake_report = None;
                asset.hull_report = None;
                asset.physics_report = None;
                asset.quad_report = None;
            }
            "voxel_remesh" | "remesh_voxel" | "solidify_soup" => {
                if asset.high_mesh.is_none() {
                    asset.high_mesh = Some(Arc::new(asset.mesh.clone()));
                }
                let res = opt_f64_pos(&call, 0, "res")?
                    .or(opt_f64(&call, "resolution")?)
                    .unwrap_or(64.0) as usize;
                let smooth = opt_f64(&call, "smooth")?.unwrap_or(2.0) as usize;
                let project = opt_bool(&call, "project")?.unwrap_or(true);
                voxel_remesh(&mut asset.mesh, res, smooth, project);
                asset.mesh.clear_topology_hints();
                asset.uv_report = None;
                asset.bake_report = None;
                asset.hull_report = None;
                asset.physics_report = None;
                asset.quad_report = None;
            }
            "decimate" => {
                if asset.high_mesh.is_none() {
                    asset.high_mesh = Some(Arc::new(asset.mesh.clone()));
                }
                let target = opt_f64_pos(&call, 0, "tris")?
                    .or(opt_f64(&call, "target")?)
                    .ok_or("decimate requires tris=N")? as usize;
                decimate_qem(&mut asset.mesh, target);
                asset.mesh.clear_topology_hints();
                asset.uv_report = None;
                asset.bake_report = None;
                asset.quad_report = None;
            }
            "quadrify" | "to_quads" | "quads" => {
                let max_angle_deg = opt_f64(&call, "angle")?
                    .or(opt_f64(&call, "max_angle")?)
                    .or(opt_f64_pos(&call, 0, "angle")?)
                    .unwrap_or(30.0);
                let min_corner_deg = opt_f64(&call, "min_corner")?.unwrap_or(25.0);
                let max_corner_deg = opt_f64(&call, "max_corner")?.unwrap_or(155.0);
                let target_quads = match opt_f64(&call, "quads")?
                    .or(opt_f64(&call, "target_quads")?)
                {
                    Some(v) if v.is_finite() && v >= 6.0 => Some(v.round() as usize),
                    Some(v) => {
                        return Err(format!(
                            "quadrify quads= must be a finite number >= 6 (got {v})"
                        ))
                    }
                    None => None,
                };
                let quad_size = match opt_f64(&call, "size")?
                    .or(opt_f64(&call, "quad_size")?)
                    .or(opt_f64(&call, "edge_len")?)
                {
                    Some(v) if v.is_finite() && v > 1e-7 => Some(v),
                    Some(v) => {
                        return Err(format!(
                            "quadrify size= must be a finite positive length (got {v})"
                        ))
                    }
                    None => None,
                };
                let retopo = opt_bool(&call, "retopo")?
                    .unwrap_or(target_quads.is_some() || quad_size.is_some());
                let all_quads = opt_bool(&call, "all_quads")?.unwrap_or(false);
                let preserve_uvs = opt_bool(&call, "preserve_uvs")?.unwrap_or(!retopo);
                let prev_tris = asset.mesh.tris.len();
                let qr = if opt_bool(&call, "authored_only")?.unwrap_or(false) {
                    if retopo || all_quads {
                        return Err("authored_only conflicts with retopo and all_quads".into());
                    }
                    hullyeah_core::quad::authored_quads(&asset.mesh, max_angle_deg)
                } else {
                    let has_tex_uvs = (asset.mesh.albedo_tex.is_some()
                        || asset.mesh.materials.iter().any(|m| m.albedo_tex.is_some()))
                        && asset.mesh.has_uvs();
                    if (retopo || all_quads) && has_tex_uvs && asset.high_mesh.is_none() {
                        asset.high_mesh = Some(Arc::new(asset.mesh.clone()));
                    }
                    if retopo && !preserve_uvs {
                        asset.mesh.uvs.clear();
                    }
                    if !retopo && !all_quads {
                        if let Some(tq) = target_quads {
                            let t_tris = (tq * 2).max(12);
                            if t_tris < asset.mesh.tris.len() {
                                decimate_qem(&mut asset.mesh, t_tris);
                            }
                        }
                    }
                    quadrify_retopo(
                        &mut asset.mesh,
                        QuadOptions {
                            max_angle_deg,
                            min_corner_deg,
                            max_corner_deg,
                            preserve_uvs,
                            retopo,
                            all_quads,
                            target_quads,
                            quad_size,
                        },
                    )
                };
                if !asset.mesh.has_uvs() {
                    asset.uv_report = None;
                }
                if asset.mesh.tris.len() != prev_tris || (retopo && !preserve_uvs) {
                    asset.bake_report = None;
                    asset.hull_report = None;
                    asset.physics_report = None;
                }
                asset.quad_report = Some(Arc::new(qr));
            }
            "lod" => {
                let mut new_lods = Vec::new();
                let ratios: Vec<f64> = if !call.pos.is_empty() {
                    call.pos.iter().filter_map(|v| v.as_f64().ok()).collect()
                } else {
                    vec![0.5, 0.25]
                };
                let base_tris = asset.mesh.tris.len();
                for (i, r) in ratios.into_iter().enumerate() {
                    let mut m = asset.mesh.clone();
                    let target = ((base_tris as f64) * r.clamp(0.05, 0.95)).round() as usize;
                    decimate_qem(&mut m, target.max(8));
                    new_lods.push((format!("LOD{}", i + 1), m));
                }
                asset.lods = Arc::new(new_lods);
            }
            "uv_pack" | "unwrap" => {
                let angle = opt_f64(&call, "angle")?.unwrap_or(45.0);
                let margin = opt_f64(&call, "margin")?.unwrap_or(0.01);
                let rep = unwrap_and_pack_quad_uvs(
                    &mut asset.mesh,
                    asset.quad_report.as_deref(),
                    angle,
                    margin,
                );
                asset.uv_report = Some(rep);
            }
            "bake_maps" | "bake" => {
                let res = opt_f64_pos(&call, 0, "res")?
                    .or(opt_f64(&call, "size")?)
                    .unwrap_or(256.0) as u32;
                let samples = opt_f64(&call, "samples")?.unwrap_or(16.0) as usize;
                let ao_mode = match call.kw.get("ao").and_then(|v| v.as_str().ok()).as_deref() {
                    Some("ray") | Some("raytrace") => AoMode::Raytrace,
                    _ => AoMode::FastSdf,
                };
                let use_gpu = opt_bool(&call, "gpu")?.unwrap_or(false);
                let high = asset.high_mesh.as_deref().unwrap_or(&asset.mesh);
                let br =
                    bake_pbr_maps_with_options(&asset.mesh, high, res, samples, ao_mode, use_gpu)?;
                asset.bake_report = Some(Arc::new(br));
            }
            "decompose" | "hulls" => {
                let max_hulls = opt_f64(&call, "max_hulls")?
                    .or(opt_f64_pos(&call, 0, "max_hulls")?)
                    .unwrap_or(8.0) as usize;
                let max_conc = opt_f64(&call, "concavity")?
                    .or(opt_f64(&call, "max_concavity")?)
                    .unwrap_or(0.08);
                let max_v = opt_f64(&call, "max_verts")?.unwrap_or(32.0) as usize;
                let per_part = opt_bool(&call, "per_part")?
                    .or(opt_bool(&call, "preserve_parts")?)
                    .unwrap_or(asset.mesh.used_part_count() > 1);
                let hr = if per_part {
                    decompose_convex_hulls_per_part(&asset.mesh, max_hulls, max_conc, max_v)
                } else {
                    decompose_convex_hulls(&asset.mesh, max_hulls, max_conc, max_v)
                };
                asset.hull_report = Some(Arc::new(hr));
            }
            "physics" | "inertia" => {
                let density = opt_f64(&call, "density")?.or(opt_f64_pos(&call, 0, "density")?);
                let mass = opt_f64(&call, "mass")?;
                let pr = compute_physics_report(&asset.mesh, density, mass);
                asset.physics_report = Some(Arc::new(pr));
            }
            "stabilize" | "make_it_stand" => {
                let strength = opt_f64(&call, "strength")?
                    .or(opt_f64_pos(&call, 0, "strength")?)
                    .unwrap_or(1.0);
                let min_margin = opt_f64(&call, "margin")?
                    .or(opt_f64(&call, "min_margin")?)
                    .unwrap_or(0.0);
                let preserve_volume = opt_bool(&call, "preserve_volume")?.unwrap_or(true);
                let sr = stabilize_mesh(
                    &mut asset.mesh,
                    StabilizeOptions {
                        strength,
                        min_margin,
                        preserve_volume,
                    },
                );
                asset.stabilize_report = Some(Arc::new(sr));
                asset.physics_report =
                    Some(Arc::new(compute_physics_report(&asset.mesh, None, None)));
                asset.hull_report = None;
                asset.audit_report = None;
            }
            "fair" | "willmore" | "smooth" => {
                let iters = opt_f64_pos(&call, 0, "iters")?
                    .or(opt_f64(&call, "steps")?)
                    .unwrap_or(3.0)
                    .clamp(1.0, 16.0) as usize;
                let tau = opt_f64(&call, "tau")?.unwrap_or(0.0025);
                let restore = opt_f64(&call, "restore")?.unwrap_or(0.35);
                let crease_deg =
                    if let Some(b) = call.kw.get("crease").and_then(|v| v.as_bool().ok()) {
                        if b {
                            Some(60.0)
                        } else {
                            None
                        }
                    } else {
                        Some(
                            opt_f64(&call, "crease")?
                                .or(opt_f64(&call, "crease_deg")?)
                                .unwrap_or(60.0),
                        )
                    };
                let pin_base = opt_bool(&call, "pin_base")?.unwrap_or(true);
                let preserve_volume = opt_bool(&call, "preserve_volume")?.unwrap_or(true);
                let fr = fair_mesh(
                    &mut asset.mesh,
                    FairOptions {
                        iters,
                        tau,
                        restore,
                        crease_deg,
                        pin_base,
                        preserve_volume,
                    },
                );
                asset.fair_report = Some(Arc::new(fr));
                asset.physics_report = None;
                asset.hull_report = None;
                asset.audit_report = None;
            }
            "audit" | "tier0" => {
                let gap_tol_ratio = opt_f64(&call, "gap_tol")?.unwrap_or(0.004);
                let macro_share_thresh = opt_f64(&call, "macro_share")?.unwrap_or(0.005);
                let crease_deg = opt_f64(&call, "crease")?.unwrap_or(45.0);
                let sym_samples = opt_f64(&call, "samples")?.unwrap_or(512.0) as usize;
                let ar = audit_mesh(
                    &asset.mesh,
                    AuditOptions {
                        gap_tol_ratio,
                        macro_share_thresh,
                        crease_deg,
                        sym_samples,
                        max_si_pairs: 250_000,
                    },
                );
                asset.audit_report = Some(Arc::new(ar));
            }
            other => return Err(format!("unknown operation '{other}'")),
        }
    }
    Ok(())
}

fn split_assign(s: &str) -> Option<(&str, &str)> {
    let mut depth = 0i32;
    let mut in_str = false;
    let b = s.as_bytes();
    for i in 0..b.len() {
        match b[i] {
            b'"' => in_str = !in_str,
            b'(' if !in_str => depth += 1,
            b')' if !in_str => depth -= 1,
            b'=' if !in_str && depth == 0 => {
                let next_eq = b.get(i + 1) == Some(&b'=');
                let prev_op = i > 0 && matches!(b[i - 1], b'=' | b'!' | b'<' | b'>');
                if !next_eq && !prev_op {
                    return Some((&s[..i], &s[i + 1..]));
                }
            }
            _ => {}
        }
    }
    None
}

fn split_top_level(s: &str, delim: char) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    let mut in_str = false;
    for ch in s.chars() {
        if ch == '"' {
            in_str = !in_str;
            cur.push(ch);
        } else if !in_str && (ch == '(' || ch == '[') {
            depth += 1;
            cur.push(ch);
        } else if !in_str && (ch == ')' || ch == ']') {
            depth -= 1;
            cur.push(ch);
        } else if !in_str && depth == 0 && ch == delim {
            out.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

fn parse_call(s: &str) -> Result<Call, String> {
    let open = s
        .find('(')
        .ok_or_else(|| format!("expected function call, got '{s}'"))?;
    let close = s
        .rfind(')')
        .ok_or_else(|| format!("missing ')' in '{s}'"))?;
    let name = s[..open].trim().to_string();
    let inner = s[open + 1..close].trim();
    let mut pos = Vec::new();
    let mut kw = BTreeMap::new();
    if !inner.is_empty() {
        for part in split_top_level(inner, ',') {
            if let Some((k, v)) = split_assign(&part) {
                kw.insert(k.trim().to_string(), parse_val(v.trim())?);
            } else {
                pos.push(parse_val(&part)?);
            }
        }
    }
    Ok(Call { name, pos, kw })
}

fn parse_val(s: &str) -> Result<Val, String> {
    if s.starts_with('"') && s.ends_with('"') && s.len() >= 2 {
        return Ok(Val::Str(s[1..s.len() - 1].to_string()));
    }
    if s == "true" {
        return Ok(Val::Bool(true));
    }
    if s == "false" {
        return Ok(Val::Bool(false));
    }
    if let Ok(n) = s.parse::<f64>() {
        return Ok(Val::Num(n));
    }
    Ok(Val::Str(s.to_string()))
}

fn get_str(c: &Call, idx: usize, key: &str) -> Result<String, String> {
    if let Some(v) = c.kw.get(key) {
        return v.as_str();
    }
    c.pos
        .get(idx)
        .ok_or_else(|| format!("missing arg '{key}'"))?
        .as_str()
}
fn opt_f64(c: &Call, key: &str) -> Result<Option<f64>, String> {
    match c.kw.get(key) {
        Some(v) => Ok(Some(v.as_f64()?)),
        None => Ok(None),
    }
}
fn opt_f64_pos(c: &Call, idx: usize, key: &str) -> Result<Option<f64>, String> {
    if let Some(v) = c.kw.get(key) {
        return Ok(Some(v.as_f64()?));
    }
    match c.pos.get(idx) {
        Some(v) => Ok(Some(v.as_f64()?)),
        None => Ok(None),
    }
}
fn opt_bool(c: &Call, key: &str) -> Result<Option<bool>, String> {
    match c.kw.get(key) {
        Some(v) => Ok(Some(v.as_bool()?)),
        None => Ok(None),
    }
}

/// Compact ~360-token zero-shot language reference.
pub fn spec_text() -> &'static str {
    r#"# Hullyeah-Pipe v0.4 Spec (Z-up, meters; glTF/Godot Y-up auto-converted)
Syntax: `name = source | op | op` (multi-line `|` ok, `#` comments).

Sources:
  load("raw_mesh.glb" | ".obj" | ".stl")  # preserves glTF node transforms, UVs, colors & PNG albedo
  scan_fixture("statue"|"arch"|"chair"|"rock"|"crate", subdiv=6, noise=0, holes=0, floaters=0, flip=0, scale=1)

Conditioning Pipeline (pure-Rust, zero external deps):
  | weld(eps=1e-4, preserve_parts=false)  # 27-neighbor spatial weld + strip degenerate/duplicate tris
  | repair_non_manifold()                 # prune non-manifold fins & split pinch vertices
  | keep_largest(1, preserve_parts=false) # remove stray photogrammetry/GenAI floaters
  | prune_small(min_ratio=0.01)           # drop components < ratio of tris
  | fix_normals()                         # consistent dual-graph winding + positive outward volume
  | fill_holes(max_edges=64)              # Newell-plane ear-clipping hole cap -> watertight
  | rotate(x=0, y=0, z=0)                 # Euler rotation in degrees (alias: rot)
  | move(x=0, y=0, z=0)                   # translate mesh (alias: translate)
  | scale(factor)                         # uniform or per-axis scale(x=,y=,z=)
  | units("mm")                           # convert input CAD units (m|cm|mm|um|in|ft) to meters
  | align_z0()                            # ground min.z == 0 without rescaling or recentering XY
  | reorient(up="y")                      # convert source up-axis (y|-y|x|-x|z|-z) to Z-up
  | align_principal(up="z", mode="auto")  # snap tilted scan/CAD mesh to canonical XYZ axes
  | flatten_base(tol=0.02, depth=auto)    # plane-clip + ear-cap dead-flat z=0 CAD datum base
  | simplify_planar(angle=2.0, tol=1e-4)  # collapse coplanar/collinear facets preserving CAD corners
  | normalize(height=1.8, center=true, ground=true)
  | remesh(tris=800, iters=3)             # crease-preserving Botsch-Kobbelt remesh + BVH projection
  | subdivide(levels=1, compensate=true, crease=none) # shrinkage-compensated Loop subdivision (Deng & Ma / Kiln Sec. 3.1)
  | local_remesh(select="auto", rings=1, iters=3, density=1.0) # K/R/U region-locked local repair/refinement (or cx/cy/cz/radius, min_z/max_z, part=)
  | voxel_remesh(res=64, smooth=2, project=true) # flood-fill SDF outer shell (kills self-intersections & internal cavities)
  | decimate(tris=1000)                   # Garland-Heckbert QEM manifold edge collapse
  | quadrify(angle=30, min_corner=25, max_corner=155, preserve_uvs=true) # quad-dominant pairing for .obj/.usda
  | lod(0.5, 0.25)                        # generate & export QEM LOD chain (LOD1/LOD2)
  | uv_pack(angle=45, margin=0.01)        # ARAP-relaxed OBB + MaxRects BSSF UV atlas in [0,1]^2
  | bake_maps(res=256, samples=16, ao="sdf") # high->low Normal + Packed ORM + Albedo transfer in .glb
  | decompose(max_hulls=8, concavity=0.08, max_verts=32, per_part=false) # PCA+axis CoACD-style hulls
  | physics(density=auto, mass=auto)      # exact polyhedral mass, CoM, 3x3 inertia & tipping stability
  | stabilize(strength=1.0, margin=0.0)   # Make-It-Stand base-anchored shear -> statically stable
  | fair(iters=3, tau=0.0025, restore=0.35, crease=60, pin_base=true) # volume-preserving cotangent fairing
  | audit(gap_tol=0.004, crease=45)       # spatial contact graph, split self-intersections, panel RMS & symmetry

Strict Game-Ready Contracts (standalone or piped `| assert(...)`, auto-rollback on fail):
  assert watertight                       # WT=ok, B=0, NM=0, WC=0
  assert grounded                         # min.z == 0
  assert stable                           # CoM projects inside 2D ground support hull
  assert components == 1
  assert contact_islands == 1             # multi-part spatial contact graph (0 detached islands)
  assert floating_parts == 0              # catches macro detached parts & <=0.5% micro debris
  assert within_intersections == 0        # within-component self-intersections (split from cross_intersections)
  assert panel_rms_deg <= 12.0            # smooth-panel dihedral RMS (masking >=45 deg CAD creases)
  assert sym_err <= 0.03                  # bilateral reflection symmetry error / diag
  assert tip_angle_deg >= 5.0             # static tipping margin angle (degrees)
  assert tris <= 1500
  assert hulls <= 8
  assert concavity <= 0.15
  assert uv_coverage >= 0.45
  assert texel_cv <= 0.35
  assert mean_ao >= 0.30
  assert mass <= 10.0
  assert support_margin >= 0.01
  assert self_intersections == 0
  assert quad_ratio >= 0.70
  assert quad_ang_out <= 5.0
  assert ic >= 99.9
  assert val_irr <= 0.25
  assert sl_1k == 0
  assert zf_pct == 0
"#
}

pub fn gbnf_grammar() -> &'static str {
    r#"root        ::= (ws stmt nl)+
stmt        ::= assert-stmt | assign-stmt | pipe-expr
assert-expr ::= "watertight" | "grounded" | "stable" | ident ws ("<=" | ">=" | "==" | "<" | ">") ws number
assert-stmt ::= "assert" (ws assert-expr | "(" ws assert-expr ws ")")
assign-stmt ::= ident ws "=" ws pipe-expr
pipe-expr   ::= stage (ws "|" ws stage)*
stage       ::= assert-stmt | call
call        ::= ident "(" ws arg-list? ws ")"
arg-list    ::= arg (ws "," ws arg)*
arg         ::= (ident ws "=" ws)? val
val         ::= number | string | "true" | "false" | ident
number      ::= "-"? [0-9]+ ("." [0-9]+)? ("e" "-"? [0-9]+)?
string      ::= "\"" [^"\n]* "\""
ident       ::= [a-zA-Z_][a-zA-Z0-9_]*
ws          ::= [ \t]*
nl          ::= ("\r"? "\n" ws)+
"#
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dsl_full_genai_conditioning_pipeline_and_strict_rollback() {
        let mut s = Session::new();
        let script = r#"
statue = scan_fixture("statue", subdiv=6, noise=0.006, holes=4, floaters=5, flip=0.2, scale=100)
  | weld(eps=1e-4)
  | keep_largest(1)
  | fix_normals()
  | fill_holes(max_edges=64)
  | normalize(height=1.8, center=true, ground=true)
  | decimate(tris=300)
  | lod(0.5, 0.25)
  | uv_pack(angle=45, margin=0.01)
  | decompose(max_hulls=6, concavity=0.10, max_verts=32)

assert watertight
assert grounded
assert components == 1
assert tris <= 320
assert hulls <= 6
assert uv_coverage >= 0.20
"#;
        let out = s.eval(script, true);
        assert!(out.ok, "expected OK, got:\n{}", out.summary);
        let saved_tris = s.asset.mesh.tris.len();

        // Impossible contract must auto-rollback cleanly!
        let bad = "assert tris <= 10\n";
        let out_bad = s.eval(bad, true);
        assert!(!out_bad.ok, "must rollback on impossible tris budget");
        assert_eq!(s.asset.mesh.tris.len(), saved_tris);
    }

    #[test]
    fn dsl_piped_and_parenthesized_asserts() {
        let mut s = Session::new();
        let script = r#"
statue = scan_fixture("statue", subdiv=5, noise=0.004, holes=2, floaters=2, flip=0.1, scale=10)
  | weld(eps=1e-4)
  | keep_largest(1)
  | fix_normals()
  | fill_holes(max_edges=64)
  | normalize(height=1.8, center=true, ground=true)
  | decimate(tris=300)
  | uv_pack(angle=45, margin=0.01)
  | assert(watertight)
  | assert(grounded)
  | assert(components == 1)
  | assert(tris <= 300)
  | assert(uv_coverage >= 0.20)
"#;
        let out = s.eval(script, true);
        assert!(
            out.ok,
            "piped assert(...) should succeed, got:\n{}",
            out.summary
        );

        let out_bad = s.eval("assert(tris < 10)\n", true);
        assert!(
            !out_bad.ok,
            "parenthesized strict assert must enforce contract"
        );
    }

    #[test]
    fn dsl_rollback_diagnostics_and_new_ops() {
        // Strict rollback on turn 1 must still report candidate mesh stats (not empty F=0!)
        let mut s = Session::new();
        let bad = r#"
a = scan_fixture("rock", subdiv=4, holes=2, floaters=2)
  | weld()
  | repair_non_manifold()
  | keep_largest(1)
  | fix_normals()
  | fill_holes()
  | rotate(x=0, y=0, z=45)
  | reorient(up="z")
  | normalize(height=1.5)
assert tris <= 5
"#;
        let out = s.eval(bad, true);
        assert!(!out.ok);
        assert!(out.summary.contains("ROLLBACK"));
        assert!(
            out.summary.contains("WT=ok"),
            "rollback must display candidate telemetry:\n{}",
            out.summary
        );
        assert_eq!(
            s.asset.mesh.tris.len(),
            0,
            "session state must remain rolled back"
        );

        // Verify O(1) Arc CoW checkpoint & rollback
        let ok_res = s.eval("m = scan_fixture(\"crate\", subdiv=3) | weld() | fix_normals() | normalize(height=1.0)\nassert watertight\n", true);
        assert!(ok_res.ok, "{}", ok_res.summary);
        s.checkpoint("base");
        let base_ptr = Arc::as_ptr(&s.asset);
        let dec_res = s.eval("| decimate(tris=24)\n", true);
        assert!(dec_res.ok);
        assert!(s.asset.mesh.tris.len() <= 28);
        s.rollback("base").unwrap();
        assert_eq!(
            Arc::as_ptr(&s.asset),
            base_ptr,
            "rollback must reuse O(1) Arc snapshot"
        );

        // Verify physics() op + strict robotics assertions
        let phys_res = s.eval("| physics(density=2700) | assert(stable) | assert(mass > 10) | assert(support_margin > 0.1)\n", true);
        assert!(
            phys_res.ok,
            "physics pipeline should pass:\n{}",
            phys_res.summary
        );
        assert!(
            phys_res.summary.contains("physics: mass="),
            "summary should report physics:\n{}",
            phys_res.summary
        );

        // Verify Scan-to-CAD pipeline (align_principal + flatten_base + simplify_planar)
        let cad_res = s.eval(
            r#"p = scan_fixture("crate", subdiv=4) | weld() | fix_normals() | rotate(x=18, y=-12, z=33) | align_principal() | flatten_base(tol=0.05) | simplify_planar(angle=2.0) | physics() | assert(watertight) | assert(grounded) | assert(stable) | assert(tris <= 16)"#,
            true,
        );
        assert!(
            cad_res.ok,
            "Scan-to-CAD pipeline should pass:\n{}",
            cad_res.summary
        );

        // Verify shared Forma DSL verbs (units, move, scale, align_z0, rot), JSON output, & contract_failed flag
        let shared = s.eval(
            r#"p = scan_fixture("crate", subdiv=2, scale=1000) | weld() | fix_normals() | units("mm") | move(0, 0, 5) | align_z0() | scale(2.0) | rot(0, 0, 45) | physics() | assert(watertight) | assert(grounded)"#,
            true,
        );
        assert!(
            shared.ok,
            "shared Forma DSL verbs failed:\n{}",
            shared.summary
        );
        assert!(!shared.contract_failed);
        assert!(
            shared.json.contains("\"ok\":true")
                && shared.json.contains("\"watertight\":true")
                && shared.json.contains("\"physics\":")
        );

        let fail_contract = s.eval("assert tris <= 2\n", true);
        assert!(!fail_contract.ok && fail_contract.contract_failed);
        assert!(fail_contract.json.contains("\"ok\":false"));

        // Verify voxel_remesh + self_intersections == 0 contract
        let vx = s.eval(
            r#"v = scan_fixture("arch", subdiv=3, holes=2, floaters=2) | voxel_remesh(res=32, smooth=2, project=true) | keep_largest(1) | assert(watertight) | assert(components == 1) | assert(self_intersections == 0)"#,
            true,
        );
        assert!(vx.ok, "voxel_remesh DSL pipeline failed:\n{}", vx.summary);

        // Verify quadrify() DSL op, telemetry, JSON output, and strict contracts
        let qres = s.eval(
            r#"q = scan_fixture("statue", subdiv=5) | weld() | fix_normals() | normalize(height=1.8) | uv_pack(angle=45, margin=0.01) | quadrify(angle=30) | assert(watertight) | assert(quad_ratio >= 0.70) | assert(quad_ang_out <= 5.0)"#,
            true,
        );
        assert!(qres.ok, "quadrify DSL pipeline failed:\n{}", qres.summary);
        assert!(
            qres.summary.contains("quads: count="),
            "summary must report quads:\n{}",
            qres.summary
        );
        assert!(
            qres.json.contains("\"quads\":{\"count\":"),
            "JSON must include quads telemetry:\n{}",
            qres.json
        );

        // Verify K/R/U local_remesh() DSL op (holes + spatial sphere), telemetry, JSON, and IC==100 contract
        let lres = s.eval(
            r#"l = scan_fixture("statue", subdiv=6, holes=3, floaters=2) | weld() | keep_largest(1) | fix_normals() | normalize(height=1.8) | local_remesh(select="holes", rings=1, iters=3) | assert(watertight) | assert(ic == 100) | assert(protected_faces > 150)"#,
            true,
        );
        assert!(
            lres.ok,
            "local_remesh(holes) DSL pipeline failed:\n{}",
            lres.summary
        );
        assert!(
            lres.summary.contains("local: K=") && lres.summary.contains("IC=100.0%"),
            "summary must report local K/R/U:\n{}",
            lres.summary
        );
        assert!(
            lres.json.contains("\"local\":{\"protected_faces\":"),
            "JSON must include local telemetry:\n{}",
            lres.json
        );

        let sp = s.eval(
            r#"| uv_pack(angle=45, margin=0.01) | local_remesh(cx=0, cy=0, cz=1.5, radius=0.30, density=1.6, iters=2) | assert(watertight) | assert(ic == 100)"#,
            true,
        );
        assert!(
            sp.ok,
            "local_remesh(sphere) DSL pipeline failed:\n{}",
            sp.summary
        );
        assert!(
            s.asset.mesh.has_uvs(),
            "spatial local_remesh must preserve existing UVs"
        );

        // Verify shrinkage-compensated Loop subdivide() op + UV preservation
        let sub = s.eval(
            r#"s = scan_fixture("statue", subdiv=4) | weld() | fix_normals() | normalize(height=1.8) | uv_pack(angle=45) | subdivide(levels=2, compensate=true) | assert(watertight) | assert(val_irr <= 0.15) | assert(sl_1k == 0) | assert(zf_pct == 0)"#,
            true,
        );
        assert!(
            sub.ok,
            "subdivide() + Kiln A.3 asserts failed:\n{}",
            sub.summary
        );
        assert!(sub.summary.contains("topo: val_irr=") && sub.summary.contains("sl_1k="));
        assert!(
            sub.json.contains("\"valence_irregularity\":")
                && sub.json.contains("\"small_loops_per_1k\":")
                && sub.json.contains("\"zero_face_pct\":")
        );
        assert!(s.asset.mesh.has_uvs(), "subdivide() must preserve UVs");
        assert!(s.asset.mesh.tris.len() >= 1000);

        // Verify FormTaste-inspired fair(), stabilize(), and audit() DSL verbs, telemetry, JSON & asserts!
        let ft = s.eval(
            r#"f = scan_fixture("statue", subdiv=5, noise=0.012, holes=2, floaters=2)
  | weld(eps=1e-4)
  | keep_largest(1)
  | fix_normals()
  | fill_holes()
  | normalize(height=1.8, center=true, ground=true)
  | flatten_base(tol=0.06)
  | fair(iters=3, tau=0.0025, restore=0.35, crease=60)
  | stabilize(strength=1.0)
  | audit()
  | assert(watertight)
  | assert(grounded)
  | assert(stable)
  | assert(contact_islands == 1)
  | assert(floating_parts == 0)
  | assert(within_intersections == 0)
  | assert(tip_angle_deg > 1.0)
  | assert(panel_rms_deg <= 25.0)"#,
            true,
        );
        assert!(
            ft.ok,
            "fair/stabilize/audit DSL pipeline failed:\n{}",
            ft.summary
        );
        assert!(
            ft.summary.contains("fair: iters=")
                && ft.summary.contains("stabilize: margin=")
                && ft.summary.contains("audit: islands=1")
        );
        assert!(
            ft.json.contains("\"fair\":")
                && ft.json.contains("\"stabilize\":")
                && ft.json.contains("\"audit\":")
        );

        // Verify quadrify(quads=..., all_quads=true) and quadrify(size=..., all_quads=true) DSL density controls
        let qc = s.eval(
            r#"q1 = scan_fixture("statue", subdiv=5, noise=0.002) | weld(eps=1e-5) | fix_normals() | quadrify(quads=70, all_quads=true) | assert(watertight) | assert(quad_ratio == 1.0)"#,
            true,
        );
        assert!(qc.ok, "quadrify(quads=70) failed:\n{}", qc.summary);
        let q1_cnt = s.asset.quad_report.as_ref().unwrap().quads.len();

        let qf = s.eval(
            r#"q2 = scan_fixture("statue", subdiv=5, noise=0.002) | weld(eps=1e-5) | fix_normals() | quadrify(quads=480, all_quads=true) | assert(watertight) | assert(quad_ratio == 1.0)"#,
            true,
        );
        assert!(qf.ok, "quadrify(quads=480) failed:\n{}", qf.summary);
        let q2_cnt = s.asset.quad_report.as_ref().unwrap().quads.len();
        assert!(q2_cnt > q1_cnt * 2, "expected q2 ({q2_cnt}) > 2 * q1 ({q1_cnt})");
    }
}
