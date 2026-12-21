//! Pure-Rust 4-RoSy Motorcycle-Graph Chart Retopology for Organic & Freeform Meshes:
//! - Detects 4-RoSy cross-field singularities (`±1/4` index triangles) from the 24-sweep smooth
//!   curvature-aligned cross-field.
//! - Traces non-crossing motorcycle separatrices simultaneously along mesh edges (terminating cleanly
//!   at T-junctions on first hit against an earlier trace or crease, then pruning dead-end spurs).
//! - Refines all resulting face regions into simple topological-disk charts (`chi == 1`, 1 boundary loop),
//!   synchronizes integer seam-chain subdivisions with guaranteed even perimeter parity via dual spanning
//!   trees, and paves 4-sided charts with exact `ku x kv` valence-4 Transfinite Coons grids (and T-junction
//!   charts with Tutte-harmonic 2D O-Grid/CDT pure-quad paving lifted onto the exact `TriBvh` surface).

use crate::bvh::TriBvh;
use crate::math::{pca_axes, Vec3};
use crate::mesh::Mesh;
use crate::parallel::fx_map;
use crate::pave::{
    dir_edge_u64, edge_key_u64, extract_patch_boundary_loops, pave_2d_pocket_all_quads,
    signed_poly_area_2d, verify_2d_cap_quads, winslow_fair_2d,
};
use crate::quad::{best_rosy4_rep, compute_cross_field_guided};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};

const NONE: usize = usize::MAX;

#[inline]
fn wrap_pi(a: f64) -> f64 {
    let tau = std::f64::consts::TAU;
    (a + std::f64::consts::PI).rem_euclid(tau) - std::f64::consts::PI
}

struct SeamChain {
    verts: Vec<usize>,
    arc_len: f64,
    is_hard: bool,
    inc_charts: Vec<usize>,
}

/// Pave an organic / sculpted / `voxel_remesh` triangle mesh (`surfs.is_empty()`) into structured
/// pure-quad motorcycle-graph charts, populating `mesh.source_quads` (`2 * quads == mesh.tris.len()`).
/// Transactionally verifies watertightness/boundary preservation, zero non-manifold edges, zero
/// winding conflicts, component preservation, and bounded volume drift before mutating `mesh`.
pub(crate) fn pave_organic_motorcycle_charts(
    mesh: &mut Mesh,
    ref_bvh: &TriBvh,
    crease_deg: f64,
    target_h: Option<f64>,
) -> bool {
    let nf = mesh.tris.len();
    let nv = mesh.verts.len();
    if !(24..=24_000).contains(&nf) || nv < 12 || mesh.has_surfaces() {
        return false;
    }
    let orig_stats = mesh.stats();
    if orig_stats.non_manifold_edges > 0 || orig_stats.winding_conflicts > 0 {
        return false;
    }
    let diag = mesh.aabb().diagonal();
    if diag <= 1e-9 || orig_stats.surface_area <= 1e-12 {
        return false;
    }

    // When a coarse target quad budget is requested (`est_quads * 5 < nf`), QEM-simplify a macro
    // carrier mesh first (using a relaxed `>= 58°` carrier crease threshold so coarse facets on
    // curved limbs are not mistaken for CAD hard edges), while projecting all paved Coons/Tutte
    // vertices back onto the full-resolution `ref_bvh`.
    if let Some(th) = target_h.filter(|&h| h > 1e-9) {
        let est_quads = (orig_stats.surface_area / (th * th)).round().max(12.0) as usize;
        let relaxed_crease = crease_deg.max(65.0);
        for (mult, c_deg) in [(2usize, relaxed_crease), (4usize, relaxed_crease)] {
            let carrier_tris = (est_quads * mult).max(48);
            if carrier_tris + 16 < nf {
                let mut carrier = mesh.clone();
                crate::repair::decimate_qem(&mut carrier, carrier_tris);
                let cst = carrier.stats();
                if carrier.tris.len() >= 24
                    && cst.non_manifold_edges == 0
                    && cst.winding_conflicts == 0
                    && cst.watertight == orig_stats.watertight
                    && cst.components == orig_stats.components
                    && pave_organic_motorcycle_charts_inner(
                        &mut carrier,
                        ref_bvh,
                        c_deg,
                        target_h,
                        &orig_stats,
                    )
                {
                    *mesh = carrier;
                    return true;
                }
            }
        }
    }

    pave_organic_motorcycle_charts_inner(mesh, ref_bvh, crease_deg, target_h, &orig_stats)
}

fn pave_organic_motorcycle_charts_inner(
    mesh: &mut Mesh,
    ref_bvh: &TriBvh,
    crease_deg: f64,
    target_h: Option<f64>,
    orig_stats: &crate::mesh::MeshStats,
) -> bool {
    let nf = mesh.tris.len();
    let nv = mesh.verts.len();
    if !(24..=24_000).contains(&nf) || nv < 12 || mesh.has_surfaces() {
        return false;
    }
    let diag = mesh.aabb().diagonal();
    if diag <= 1e-9 || orig_stats.surface_area <= 1e-12 {
        return false;
    }

    let has_mats = mesh.has_materials();
    let has_parts = mesh.has_parts();
    let has_colors = mesh.has_colors();
    let cos_crease = crease_deg.clamp(15.0, 85.0).to_radians().cos();

    // 1. Precompute face normals, vertex normals, vertex adjacency, and edge->triangle incidence
    let mut f_norm = Vec::with_capacity(nf);
    let mut f_area = Vec::with_capacity(nf);
    let mut v_norm = vec![Vec3::ZERO; nv];
    for &t in &mesh.tris {
        let cr = (mesh.verts[t[1]] - mesh.verts[t[0]]).cross(mesh.verts[t[2]] - mesh.verts[t[0]]);
        let l = cr.len();
        f_area.push(0.5 * l);
        let un = if l > 1e-14 {
            cr / l
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
        f_norm.push(un);
        v_norm[t[0]] = v_norm[t[0]] + cr;
        v_norm[t[1]] = v_norm[t[1]] + cr;
        v_norm[t[2]] = v_norm[t[2]] + cr;
    }
    for vn in &mut v_norm {
        *vn = if vn.len_sq() > 1e-18 {
            vn.norm()
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
    }

    let mut edge_inc = fx_map::<u64, (usize, usize)>(nf * 2);
    let mut v_nbrs: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for (ti, &t) in mesh.tris.iter().enumerate() {
        for k in 0..3 {
            let u = t[k];
            let v = t[(k + 1) % 3];
            let key = edge_key_u64(u, v);
            if let Some(slot) = edge_inc.get_mut(&key) {
                if slot.1 == NONE {
                    slot.1 = ti;
                } else {
                    return false; // Non-manifold edge
                }
            } else {
                edge_inc.insert(key, (ti, NONE));
                v_nbrs[u].push(v);
                v_nbrs[v].push(u);
            }
        }
    }
    for nbs in &mut v_nbrs {
        nbs.sort_unstable();
        nbs.dedup();
    }

    // Lock hard feature edges (open boundaries, sharp dihedral creases, material/part seams)
    let mut hard_edge = fx_map::<u64, bool>(nf / 2 + 16);
    let mut hard_vert = vec![false; nv];
    for (&key, &(t0, t1)) in &edge_inc {
        let is_hard = t1 == NONE
            || f_norm[t0].dot(f_norm[t1]) < cos_crease
            || (has_mats && mesh.tri_mat[t0] != mesh.tri_mat[t1])
            || (has_parts && mesh.tri_part[t0] != mesh.tri_part[t1]);
        if is_hard {
            let u = (key >> 32) as usize;
            let v = (key & 0xFFFF_FFFF) as usize;
            hard_edge.insert(key, true);
            hard_vert[u] = true;
            hard_vert[v] = true;
        }
    }

    // 2. Smooth 24-sweep 4-RoSy cross-field & singularity seed detection
    let cf = compute_cross_field_guided(mesh, &[], &[], crease_deg, false);
    if cf.len() != nv {
        return false;
    }

    let mut sing_verts: Vec<usize> = Vec::new();
    let mut near_sing = vec![false; nv];
    for (ti, &t) in mesh.tris.iter().enumerate() {
        if f_area[ti] <= 1e-14 {
            continue;
        }
        let n_t = f_norm[ti];
        let e1 = (mesh.verts[t[1]] - mesh.verts[t[0]]).norm();
        if e1.len_sq() <= 0.25 {
            continue;
        }
        let e2 = n_t.cross(e1).norm();
        let mut phi = [0.0_f64; 3];
        for (k, &vi) in t.iter().enumerate() {
            let u = cf[vi].0;
            phi[k] = 4.0 * u.dot(e2).atan2(u.dot(e1));
        }
        let turn =
            wrap_pi(phi[1] - phi[0]) + wrap_pi(phi[2] - phi[1]) + wrap_pi(phi[0] - phi[2]);
        let idx4 = (turn / std::f64::consts::TAU).round() as i32;
        if idx4 != 0 {
            if let Some(&pick) = t
                .iter()
                .find(|&&vi| !near_sing[vi] && !hard_vert[vi])
                .or_else(|| t.iter().find(|&&vi| !near_sing[vi]))
            {
                sing_verts.push(pick);
                near_sing[pick] = true;
                for &nb in &v_nbrs[pick] {
                    near_sing[nb] = true;
                    for &nb2 in &v_nbrs[nb] {
                        near_sing[nb2] = true;
                    }
                }
            }
        }
    }

    // Ensure every closed mesh component has at least 2 motorcycle seed vertices (e.g. smooth genus-1 torus)
    if sing_verts.is_empty() {
        let axes = pca_axes(&mesh.verts);
        if let (Some((i_min, _)), Some((i_max, _))) = (
            mesh.verts
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.dot(axes[0]).total_cmp(&b.1.dot(axes[0]))),
            mesh.verts
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.dot(axes[0]).total_cmp(&b.1.dot(axes[0]))),
        ) {
            sing_verts.push(i_min);
            if i_max != i_min {
                sing_verts.push(i_max);
            }
        }
    }

    // 3. Simultaneous priority-queue motorcycle tracing along mesh edges
    let mut wall_edge = hard_edge.clone();
    let mut wall_vert = hard_vert.clone();
    for &sv in &sing_verts {
        wall_vert[sv] = true;
    }

    #[derive(Clone)]
    struct MotoState {
        dist_bits: u64,
        prev_v: usize,
        cur_v: usize,
        e_key: u64,
        dir: Vec3,
    }
    impl PartialEq for MotoState {
        fn eq(&self, other: &Self) -> bool {
            self.dist_bits == other.dist_bits && self.e_key == other.e_key
        }
    }
    impl Eq for MotoState {}
    impl PartialOrd for MotoState {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for MotoState {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            other
                .dist_bits
                .cmp(&self.dist_bits)
                .then_with(|| other.e_key.cmp(&self.e_key))
        }
    }

    let mut heap = BinaryHeap::<MotoState>::new();
    for &sv in &sing_verts {
        let (u0, v0) = cf[sv];
        for arm in [u0, v0, -u0, -v0] {
            let mut best_nb = None;
            let mut best_dot = 0.45_f64;
            for &nb in &v_nbrs[sv] {
                let key = edge_key_u64(sv, nb);
                if wall_edge.contains_key(&key) {
                    continue;
                }
                let ev = mesh.verts[nb] - mesh.verts[sv];
                let el = ev.len();
                if el <= 1e-12 {
                    continue;
                }
                let d = (ev / el).dot(arm);
                if d > best_dot {
                    best_dot = d;
                    best_nb = Some((nb, key, el, ev / el));
                }
            }
            if let Some((nb, key, el, edir)) = best_nb {
                heap.push(MotoState {
                    dist_bits: el.to_bits(),
                    prev_v: sv,
                    cur_v: nb,
                    e_key: key,
                    dir: edir,
                });
            }
        }
    }

    let max_trace_len = 3.5 * diag;
    while let Some(st) = heap.pop() {
        if wall_edge.contains_key(&st.e_key) {
            continue;
        }
        let d_cur = f64::from_bits(st.dist_bits);
        if d_cur > max_trace_len {
            continue;
        }
        wall_edge.insert(st.e_key, true);
        if wall_vert[st.cur_v] {
            // Clean T-junction collision with an earlier motorcycle trace, singularity, or hard seam!
            continue;
        }
        wall_vert[st.cur_v] = true;

        let n = v_norm[st.cur_v];
        let t_proj = st.dir - n * n.dot(st.dir);
        if t_proj.len_sq() <= 1e-12 {
            continue;
        }
        let t_dir = t_proj.norm();
        // Snap transported direction to the closest of the 4 cross-field arms at `cur_v`
        let (cu, cv) = cf[st.cur_v];
        let mut best_arm = t_dir;
        let mut best_arm_dot = -1.0_f64;
        for arm in [cu, cv, -cu, -cv] {
            let d = arm.dot(t_dir);
            if d > best_arm_dot {
                best_arm_dot = d;
                best_arm = arm;
            }
        }

        let mut best_next = None;
        let mut best_score = 0.38_f64;
        for &nb in &v_nbrs[st.cur_v] {
            if nb == st.prev_v {
                continue;
            }
            let key = edge_key_u64(st.cur_v, nb);
            if wall_edge.contains_key(&key) {
                continue;
            }
            let ev = mesh.verts[nb] - mesh.verts[st.cur_v];
            let el = ev.len();
            if el <= 1e-12 {
                continue;
            }
            let ed = ev / el;
            let score = 0.70 * ed.dot(best_arm) + 0.30 * ed.dot(t_dir);
            if score > best_score {
                best_score = score;
                best_next = Some((nb, key, el, best_arm));
            }
        }
        if let Some((nb, key, el, next_dir)) = best_next {
            heap.push(MotoState {
                dist_bits: (d_cur + el).to_bits(),
                prev_v: st.cur_v,
                cur_v: nb,
                e_key: key,
                dir: next_dir,
            });
        }
    }

    prune_dangling_wall_spurs(nv, &hard_edge, &mut wall_edge);

    // 4. Refine charts until EVERY chart is a simple topological disk (`chi == 1`, 1 boundary loop,
    //    bounded normal spread so Tutte disk flattening is well-conditioned).
    for _pass in 0..10 {
        let charts = extract_face_charts(nf, &edge_inc, &wall_edge);
        let mut added_wall = false;
        for comp in &charts {
            if is_valid_disk_chart(mesh, &f_norm, &f_area, comp) {
                continue;
            }
            if split_non_disk_chart(mesh, &cf, &f_norm, &edge_inc, comp, &mut wall_edge) {
                added_wall = true;
            }
        }
        prune_dangling_wall_spurs(nv, &hard_edge, &mut wall_edge);
        if !added_wall {
            break;
        }
    }

    // Absorb tiny 1..=3 triangle sliver charts into compatible neighbors when union stays a valid disk
    for _pass in 0..3 {
        let charts = extract_face_charts(nf, &edge_inc, &wall_edge);
        let mut tri_cid = vec![NONE; nf];
        for (cid, comp) in charts.iter().enumerate() {
            for &ti in comp {
                tri_cid[ti] = cid;
            }
        }
        let mut merged_any = false;
        let mut dead = vec![false; charts.len()];
        for cid in 0..charts.len() {
            if dead[cid] || charts[cid].len() > 3 {
                continue;
            }
            // Find neighbor chart sharing the longest non-hard boundary with `cid`
            let mut nb_shared: HashMap<usize, (f64, Vec<u64>)> = HashMap::new();
            for &ti in &charts[cid] {
                let t = mesh.tris[ti];
                for k in 0..3 {
                    let key = edge_key_u64(t[k], t[(k + 1) % 3]);
                    if hard_edge.contains_key(&key) {
                        continue;
                    }
                    if let Some(&(t0, t1)) = edge_inc.get(&key) {
                        let other_t = if t0 == ti { t1 } else { t0 };
                        if other_t != NONE {
                            let oc = tri_cid[other_t];
                            if oc != cid && !dead[oc] {
                                let el = (mesh.verts[t[(k + 1) % 3]] - mesh.verts[t[k]]).len();
                                let entry = nb_shared.entry(oc).or_insert((0.0, Vec::new()));
                                entry.0 += el;
                                entry.1.push(key);
                            }
                        }
                    }
                }
            }
            let mut cands: Vec<(usize, f64, Vec<u64>)> = nb_shared
                .into_iter()
                .map(|(oc, (l, ks))| (oc, l, ks))
                .collect();
            cands.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (oc, _, shared_keys) in cands {
                let mut union_tris = charts[oc].clone();
                union_tris.extend_from_slice(&charts[cid]);
                if is_valid_disk_chart(mesh, &f_norm, &f_area, &union_tris) {
                    for k in shared_keys {
                        wall_edge.remove(&k);
                    }
                    dead[cid] = true;
                    dead[oc] = true;
                    merged_any = true;
                    break;
                }
            }
        }
        prune_dangling_wall_spurs(nv, &hard_edge, &mut wall_edge);
        if !merged_any {
            break;
        }
    }

    let charts = extract_face_charts(nf, &edge_inc, &wall_edge);
    if charts.len() < 2 {
        return false;
    }
    let mut chart_loops: Vec<Vec<usize>> = Vec::with_capacity(charts.len());
    for comp in &charts {
        if !is_valid_disk_chart(mesh, &f_norm, &f_area, comp) {
            return false;
        }
        let Some(mut loops) = extract_patch_boundary_loops(&mesh.tris, comp) else {
            return false;
        };
        if loops.len() != 1 || loops[0].len() < 3 {
            return false;
        }
        chart_loops.push(loops.pop().unwrap());
    }

    // 5. Decompose chart boundaries into shared Seam Chains between junction/corner vertices
    let mut wall_deg = vec![0u32; nv];
    for &key in wall_edge.keys() {
        let u = (key >> 32) as usize;
        let v = (key & 0xFFFF_FFFF) as usize;
        wall_deg[u] += 1;
        wall_deg[v] += 1;
    }

    let mut is_junction = vec![false; nv];
    for vi in 0..nv {
        if wall_deg[vi] >= 3 || wall_deg[vi] == 1 {
            is_junction[vi] = true;
        }
    }
    // Mark sharp geometric corners (~55°+ turn) along chart boundary loops as seam corners too
    let cos_corner = 55.0_f64.to_radians().cos();
    for lp in &chart_loops {
        let m = lp.len();
        for i in 0..m {
            let vp = lp[(i + m - 1) % m];
            let vc = lp[i];
            let vn = lp[(i + 1) % m];
            if wall_deg[vc] == 2 {
                let d_in = (mesh.verts[vc] - mesh.verts[vp]).norm();
                let d_out = (mesh.verts[vn] - mesh.verts[vc]).norm();
                if d_in.len_sq() > 0.25 && d_out.len_sq() > 0.25 && d_in.dot(d_out) < cos_corner {
                    is_junction[vc] = true;
                }
            }
        }
    }
    // Any smooth closed wall cycle without a junction gets 4 evenly-spaced corner junctions
    for lp in &chart_loops {
        let j_cnt = lp.iter().filter(|&&v| is_junction[v]).count();
        if j_cnt == 0 && lp.len() >= 4 {
            let m = lp.len();
            for q in 0..4 {
                is_junction[lp[(q * m) / 4]] = true;
            }
        } else if j_cnt == 1 && lp.len() >= 4 {
            let j0 = lp.iter().position(|&v| is_junction[v]).unwrap_or(0);
            is_junction[lp[(j0 + lp.len() / 2) % lp.len()]] = true;
        }
    }

    let mut chain_lookup: HashMap<u64, (usize, bool)> = HashMap::new();
    let mut chains: Vec<SeamChain> = Vec::new();
    let mut chart_chains: Vec<Vec<(usize, bool)>> = Vec::with_capacity(charts.len());

    for (cid, lp) in chart_loops.iter().enumerate() {
        let m = lp.len();
        let Some(start_pos) = (0..m).find(|&i| is_junction[lp[i]]) else {
            return false;
        };
        let mut rot = Vec::with_capacity(m);
        rot.extend_from_slice(&lp[start_pos..]);
        rot.extend_from_slice(&lp[..start_pos]);

        let mut j_positions: Vec<usize> = (0..m).filter(|&i| is_junction[rot[i]]).collect();
        if j_positions.is_empty() {
            return false;
        }
        j_positions.push(m);

        let mut c_refs = Vec::with_capacity(j_positions.len() - 1);
        for w in j_positions.windows(2) {
            let s = w[0];
            let e = w[1];
            let mut seg: Vec<usize> = Vec::with_capacity(e - s + 1);
            for &vi in &rot[s..e] {
                seg.push(vi);
            }
            seg.push(rot[e % m]);
            if seg.len() < 2 {
                return false;
            }

            let dir_first = dir_edge_u64(seg[0], seg[1]);
            let rev_last = dir_edge_u64(seg[seg.len() - 1], seg[seg.len() - 2]);
            if let Some(&(chid, fwd)) = chain_lookup.get(&dir_first) {
                chains[chid].inc_charts.push(cid);
                c_refs.push((chid, fwd));
            } else {
                let chid = chains.len();
                let mut arc_len = 0.0_f64;
                let mut any_hard = false;
                for pair in seg.windows(2) {
                    arc_len += (mesh.verts[pair[1]] - mesh.verts[pair[0]]).len();
                    if hard_edge.contains_key(&edge_key_u64(pair[0], pair[1])) {
                        any_hard = true;
                    }
                }
                chain_lookup.insert(dir_first, (chid, true));
                chain_lookup.insert(rev_last, (chid, false));
                chains.push(SeamChain {
                    verts: seg,
                    arc_len,
                    is_hard: any_hard,
                    inc_charts: vec![cid],
                });
                c_refs.push((chid, true));
            }
        }
        chart_chains.push(c_refs);
    }

    // 6. Synchronize integer seam subdivisions `k_chain` + spanning-tree even-perimeter parity!
    let h_quad = if let Some(h_u) = target_h {
        h_u.clamp(diag / 96.0, diag / 2.2)
    } else {
        let target_quads = (nf as f64 * 0.45).clamp(48.0, 1600.0);
        (orig_stats.surface_area / target_quads)
            .sqrt()
            .clamp(diag / 48.0, diag / 5.5)
    };

    let mut k_chain: Vec<usize> = chains
        .iter()
        .map(|ch| ((ch.arc_len / h_quad).round() as usize).clamp(1, 64))
        .collect();

    // Ensure 2-chain digon charts have `k0 + k1 >= 4` (`k >= 2` on each side)
    for c_refs in &chart_chains {
        if c_refs.len() == 2 {
            for &(chid, _) in c_refs {
                if k_chain[chid] < 2 {
                    k_chain[chid] = 2;
                }
            }
        } else if c_refs.len() == 1 {
            let chid = c_refs[0].0;
            if k_chain[chid] < 4 {
                k_chain[chid] = 4;
            }
        }
    }

    // Equalize opposite sides on 4-chain motorcycle rectangles when lengths are close (`|k_a - k_b| <= 2`)
    let mut locked_chain = vec![false; chains.len()];
    for c_refs in &chart_chains {
        if c_refs.len() == 4 {
            for &(i0, i2) in &[(0usize, 2usize), (1usize, 3usize)] {
                let ca = c_refs[i0].0;
                let cb = c_refs[i2].0;
                if ca != cb
                    && !locked_chain[ca]
                    && !locked_chain[cb]
                    && k_chain[ca].abs_diff(k_chain[cb]) <= 2
                {
                    let avg = ((k_chain[ca] + k_chain[cb]).div_ceil(2)).max(1);
                    k_chain[ca] = avg;
                    k_chain[cb] = avg;
                    locked_chain[ca] = true;
                    locked_chain[cb] = true;
                }
            }
        }
    }

    // Ensure open mesh boundary loops (chains with `inc_charts.len() == 1`) have even total count per component
    // by building chart dual adjacency across 2-chart interior chains:
    let n_charts = charts.len();
    let mut dual_adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_charts];
    for (chid, ch) in chains.iter().enumerate() {
        if ch.inc_charts.len() == 2 && ch.inc_charts[0] != ch.inc_charts[1] {
            let a = ch.inc_charts[0];
            let b = ch.inc_charts[1];
            dual_adj[a].push((b, chid));
            dual_adj[b].push((a, chid));
        }
    }

    let mut vis_c = vec![false; n_charts];
    for root in 0..n_charts {
        if vis_c[root] {
            continue;
        }
        vis_c[root] = true;
        let mut bfs_order: Vec<usize> = vec![root];
        let mut parent_chain: Vec<Option<(usize, usize)>> = vec![None; n_charts];
        let mut q_idx = 0usize;
        while q_idx < bfs_order.len() {
            let cur = bfs_order[q_idx];
            q_idx += 1;
            for &(nb, chid) in &dual_adj[cur] {
                if !vis_c[nb] {
                    vis_c[nb] = true;
                    parent_chain[nb] = Some((cur, chid));
                    bfs_order.push(nb);
                }
            }
        }

        // If this connected component has open boundary chains (`inc_charts.len() == 1`) with odd total sum,
        // increment the longest open boundary chain by +1 so component total perimeter is even!
        let mut open_sum = 0usize;
        let mut best_open: Option<(usize, f64)> = None;
        for &c in &bfs_order {
            for &(chid, _) in &chart_chains[c] {
                if chains[chid].inc_charts.len() == 1 {
                    open_sum += k_chain[chid];
                    if best_open.is_none_or(|(_, bl)| chains[chid].arc_len > bl) {
                        best_open = Some((chid, chains[chid].arc_len));
                    }
                }
            }
        }
        if !open_sum.is_multiple_of(2) {
            if let Some((chid, _)) = best_open {
                k_chain[chid] += 1;
            }
        }

        // Bottom-up parity fix from leaves to root: flips parent tree chain by +1 whenever child is odd!
        for &c in bfs_order.iter().skip(1).rev() {
            let perim: usize = chart_chains[c].iter().map(|&(chid, _)| k_chain[chid]).sum();
            if !perim.is_multiple_of(2) {
                if let Some((_, p_chid)) = parent_chain[c] {
                    k_chain[p_chid] += 1;
                }
            }
        }
    }

    // Verify 100% of charts now have even perimeter >= 4
    for c_refs in &chart_chains {
        let perim: usize = c_refs.iter().map(|&(chid, _)| k_chain[chid]).sum();
        if perim < 4 || !perim.is_multiple_of(2) {
            return false;
        }
    }

    // 7. Materialize shared 3D vertices along every junction & seam chain
    let mut out_verts: Vec<Vec3> = Vec::with_capacity(nv + nf);
    let mut out_colors: Vec<[f32; 4]> = if has_colors {
        Vec::with_capacity(nv + nf)
    } else {
        Vec::new()
    };
    let mut orig_to_out = fx_map::<usize, usize>(nv);
    let mut ensure_orig_vert = |orig_vi: usize,
                                ov: &mut Vec<Vec3>,
                                oc: &mut Vec<[f32; 4]>|
     -> usize {
        if let Some(&id) = orig_to_out.get(&orig_vi) {
            return id;
        }
        let id = ov.len();
        ov.push(mesh.verts[orig_vi]);
        if has_colors {
            oc.push(mesh.colors[orig_vi]);
        }
        orig_to_out.insert(orig_vi, id);
        id
    };

    let mut chain_out_vids: Vec<Vec<usize>> = Vec::with_capacity(chains.len());
    for (chid, ch) in chains.iter().enumerate() {
        let k = k_chain[chid];
        let v_first = ensure_orig_vert(ch.verts[0], &mut out_verts, &mut out_colors);
        let v_last =
            ensure_orig_vert(*ch.verts.last().unwrap(), &mut out_verts, &mut out_colors);
        if k == 1 {
            chain_out_vids.push(vec![v_first, v_last]);
            continue;
        }
        // Build cumulative arc-length table along `ch.verts`
        let mut cum = Vec::with_capacity(ch.verts.len());
        cum.push(0.0_f64);
        for w in ch.verts.windows(2) {
            let next = cum.last().copied().unwrap_or(0.0) + (mesh.verts[w[1]] - mesh.verts[w[0]]).len();
            cum.push(next);
        }
        let tot = cum.last().copied().unwrap_or(0.0).max(1e-12);
        let mut sampled = Vec::with_capacity(k + 1);
        sampled.push(v_first);
        for s in 1..k {
            let target_s = tot * (s as f64 / k as f64);
            let seg_i = cum
                .partition_point(|&x| x < target_s)
                .saturating_sub(1)
                .min(ch.verts.len() - 2);
            let s0 = cum[seg_i];
            let s1 = cum[seg_i + 1];
            let t = if s1 > s0 + 1e-15 {
                ((target_s - s0) / (s1 - s0)).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let va = ch.verts[seg_i];
            let vb = ch.verts[seg_i + 1];
            let raw_p = mesh.verts[va] * (1.0 - t) + mesh.verts[vb] * t;
            let p = if ch.is_hard {
                raw_p
            } else {
                ref_bvh.closest_point(raw_p).map_or(raw_p, |(q, _, _, _)| q)
            };
            let id = out_verts.len();
            out_verts.push(p);
            if has_colors {
                let ca = mesh.colors[va];
                let cb = mesh.colors[vb];
                let ft = t as f32;
                out_colors.push([
                    ca[0] * (1.0 - ft) + cb[0] * ft,
                    ca[1] * (1.0 - ft) + cb[1] * ft,
                    ca[2] * (1.0 - ft) + cb[2] * ft,
                    ca[3] * (1.0 - ft) + cb[3] * ft,
                ]);
            }
            sampled.push(id);
        }
        sampled.push(v_last);
        chain_out_vids.push(sampled);
    }

    // 8. Pave every chart via Tutte Harmonic Disk Flattening + 4-Corner Coons Grid or 2D All-Quad Pocket!
    let mut out_tris: Vec<[usize; 3]> = Vec::with_capacity(nf * 2);
    let mut out_mats: Vec<u16> = if has_mats {
        Vec::with_capacity(nf * 2)
    } else {
        Vec::new()
    };
    let mut out_parts: Vec<u16> = if has_parts {
        Vec::with_capacity(nf * 2)
    } else {
        Vec::new()
    };
    let mut out_quads: Vec<[usize; 2]> = Vec::with_capacity(nf);

    for cid in 0..n_charts {
        let comp = &charts[cid];
        let orig_lp = &chart_loops[cid];
        let c_refs = &chart_chains[cid];
        let mat_val = has_mats.then(|| mesh.tri_mat[comp[0]]);
        let part_val = has_parts.then(|| mesh.tri_part[comp[0]]);
        let sample_col = if has_colors {
            mesh.colors[mesh.tris[comp[0]][0]]
        } else {
            [1.0; 4]
        };

        let chart_area: f64 = comp.iter().map(|&ti| f_area[ti]).sum();
        let r_disk = (chart_area.max(1e-12) / std::f64::consts::PI).sqrt();

        // Assemble expanded CCW output boundary vertices `exp_vids` and side lengths
        let mut exp_vids: Vec<usize> = Vec::new();
        let mut side_ks: Vec<usize> = Vec::with_capacity(c_refs.len());
        for &(chid, fwd) in c_refs {
            let cv = &chain_out_vids[chid];
            let k = cv.len() - 1;
            side_ks.push(k);
            if fwd {
                exp_vids.extend_from_slice(&cv[..k]);
            } else {
                for idx in (1..=k).rev() {
                    exp_vids.push(cv[idx]);
                }
            }
        }
        if exp_vids.len() < 4 || !exp_vids.len().is_multiple_of(2) {
            return false;
        }
        // Reject self-pinching expanded loops (duplicate vertex IDs)
        {
            let mut chk = exp_vids.clone();
            chk.sort_unstable();
            if chk.windows(2).any(|w| w[0] == w[1]) {
                return false;
            }
        }

        // Fast trivial 4-vertex chart -> 1 direct quad!
        if exp_vids.len() == 4 {
            let qv = [exp_vids[0], exp_vids[1], exp_vids[2], exp_vids[3]];
            let t0 = out_tris.len();
            out_tris.push([qv[0], qv[1], qv[2]]);
            out_tris.push([qv[0], qv[2], qv[3]]);
            if let Some(m) = mat_val {
                out_mats.push(m);
                out_mats.push(m);
            }
            if let Some(p) = part_val {
                out_parts.push(p);
                out_parts.push(p);
            }
            out_quads.push([t0, t0 + 1]);
            continue;
        }

        // Compute Tutte harmonic disk embedding for original chart vertices & expanded boundary points
        let Some(tutte) =
            build_chart_tutte_embedding(mesh, comp, orig_lp, c_refs, &chains, &k_chain, r_disk)
        else {
            return false;
        };

        let is_rect_grid = side_ks.len() == 4 && side_ks[0] == side_ks[2] && side_ks[1] == side_ks[3];
        if is_rect_grid {
            // Exact `ku x kv` valence-4 Transfinite Coons Patch (`0` interior irregular vertices!)
            let ku = side_ks[0];
            let kv = side_ks[1];
            let i10 = ku;
            let i11 = ku + kv;
            let i01 = 2 * ku + kv;
            let bot_uv = &tutte.exp_bdy_uv[0..=i10];
            let right_uv = &tutte.exp_bdy_uv[i10..=i11];
            let top_uv: Vec<[f64; 2]> = (0..=ku).map(|i| tutte.exp_bdy_uv[i01 - i]).collect();
            let mut left_uv: Vec<[f64; 2]> = Vec::with_capacity(kv + 1);
            left_uv.push(tutte.exp_bdy_uv[0]);
            for j in 1..kv {
                left_uv.push(tutte.exp_bdy_uv[tutte.exp_bdy_uv.len() - j]);
            }
            left_uv.push(tutte.exp_bdy_uv[i01]);

            let mut grid = vec![vec![NONE; kv + 1]; ku + 1];
            for i in 0..=ku {
                grid[i][0] = exp_vids[i];
                grid[i][kv] = exp_vids[i01 - i];
            }
            for j in 1..kv {
                grid[0][j] = exp_vids[exp_vids.len() - j];
                grid[ku][j] = exp_vids[i10 + j];
            }

            let p00 = bot_uv[0];
            let p10 = bot_uv[ku];
            let p11 = top_uv[ku];
            let p01 = top_uv[0];
            for i in 1..ku {
                let u = i as f64 / ku as f64;
                for j in 1..kv {
                    let v = j as f64 / kv as f64;
                    let mut uv_c = [0.0; 2];
                    for d in 0..2 {
                        let bil = p00[d] * ((1.0 - u) * (1.0 - v))
                            + p10[d] * (u * (1.0 - v))
                            + p11[d] * (u * v)
                            + p01[d] * ((1.0 - u) * v);
                        uv_c[d] = bot_uv[i][d] * (1.0 - v)
                            + top_uv[i][d] * v
                            + left_uv[j][d] * (1.0 - u)
                            + right_uv[j][d] * u
                            - bil;
                    }
                    let (pos3, col3) = lift_tutte_uv_to_3d(
                        mesh,
                        ref_bvh,
                        &tutte,
                        uv_c,
                        has_colors,
                        sample_col,
                    );
                    let id = out_verts.len();
                    out_verts.push(pos3);
                    if has_colors {
                        out_colors.push(col3);
                    }
                    grid[i][j] = id;
                }
            }

            for i in 0..ku {
                for j in 0..kv {
                    let qv = [grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]];
                    let t0 = out_tris.len();
                    out_tris.push([qv[0], qv[1], qv[2]]);
                    out_tris.push([qv[0], qv[2], qv[3]]);
                    if let Some(m) = mat_val {
                        out_mats.push(m);
                        out_mats.push(m);
                    }
                    if let Some(p) = part_val {
                        out_parts.push(p);
                        out_parts.push(p);
                    }
                    out_quads.push([t0, t0 + 1]);
                }
            }
        } else if matches!(exp_vids.len(), 6 | 8 | 10) {
            // Compact `2*m`-gon (`m = 3, 4, 5`) T-junction / non-rectangular motorcycle chart:
            // emit `m` structured radial quads around 1 Tutte-disk interior vertex (valence 4 for `2*m == 8`!),
            // avoiding 3-4x CDT + Catmull-Clark pocket over-subdivision on small charts!
            let two_m = exp_vids.len();
            let m_q = two_m / 2;
            let mut best_s = 0usize;
            let mut best_cost = f64::INFINITY;
            let mut best_pos3 = Vec3::ZERO;
            let mut best_col3 = sample_col;
            for s in 0..2usize {
                let mut uv_c = [0.0; 2];
                for k in 0..m_q {
                    let b_uv = tutte.exp_bdy_uv[(s + 2 * k) % two_m];
                    uv_c[0] += b_uv[0];
                    uv_c[1] += b_uv[1];
                }
                uv_c[0] /= m_q as f64;
                uv_c[1] /= m_q as f64;
                let (pos3, col3) =
                    lift_tutte_uv_to_3d(mesh, ref_bvh, &tutte, uv_c, has_colors, sample_col);
                let mut cost = 0.0_f64;
                for k in 0..m_q {
                    let va = out_verts[exp_vids[(s + 2 * k) % two_m]];
                    let vb = out_verts[exp_vids[(s + 2 * k + 1) % two_m]];
                    let vc = out_verts[exp_vids[(s + 2 * k + 2) % two_m]];
                    let q3 = [pos3, va, vb, vc];
                    for ci in 0..4 {
                        let e_prev = q3[(ci + 3) % 4] - q3[ci];
                        let e_next = q3[(ci + 1) % 4] - q3[ci];
                        let lp = e_prev.len();
                        let ln = e_next.len();
                        if lp > 1e-12 && ln > 1e-12 {
                            let c_ang = e_prev.dot(e_next) / (lp * ln);
                            cost += c_ang * c_ang;
                        } else {
                            cost += 4.0;
                        }
                    }
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_s = s;
                    best_pos3 = pos3;
                    best_col3 = col3;
                }
            }
            let c_id = out_verts.len();
            out_verts.push(best_pos3);
            if has_colors {
                out_colors.push(best_col3);
            }
            for k in 0..m_q {
                let qv = [
                    c_id,
                    exp_vids[(best_s + 2 * k) % two_m],
                    exp_vids[(best_s + 2 * k + 1) % two_m],
                    exp_vids[(best_s + 2 * k + 2) % two_m],
                ];
                let t0 = out_tris.len();
                out_tris.push([qv[0], qv[1], qv[2]]);
                out_tris.push([qv[0], qv[2], qv[3]]);
                if let Some(m) = mat_val {
                    out_mats.push(m);
                    out_mats.push(m);
                }
                if let Some(p) = part_val {
                    out_parts.push(p);
                    out_parts.push(p);
                }
                out_quads.push([t0, t0 + 1]);
            }
        } else {
            // General even-perimeter motorcycle disk chart (`T`-junctions / `N >= 12` vertices):
            // pave in convex Tutte disk coordinates via `pave_2d_pocket_all_quads` + `winslow_fair_2d`!
            let fixed_cnt = exp_vids.len();
            let mut uv_pts: Vec<[f64; 2]> = tutte.exp_bdy_uv.clone();
            let outer_local: Vec<usize> = (0..fixed_cnt).collect();
            let expected_area = signed_poly_area_2d(&uv_pts);
            if expected_area <= 1e-12 {
                return false;
            }
            let mut exp_bdy_2d: Vec<u64> = (0..fixed_cnt)
                .map(|i| dir_edge_u64(i, (i + 1) % fixed_cnt))
                .collect();
            exp_bdy_2d.sort_unstable();

            let Some(quads_2d) = pave_2d_pocket_all_quads(&mut uv_pts, &outer_local, &[], h_quad)
            else {
                return false;
            };
            winslow_fair_2d(&mut uv_pts, fixed_cnt, &quads_2d, 10);
            if !verify_2d_cap_quads(&uv_pts, &quads_2d, &exp_bdy_2d, expected_area) {
                return false;
            }

            let base_vid = out_verts.len();
            for &uv_c in &uv_pts[fixed_cnt..] {
                let (pos3, col3) =
                    lift_tutte_uv_to_3d(mesh, ref_bvh, &tutte, uv_c, has_colors, sample_col);
                out_verts.push(pos3);
                if has_colors {
                    out_colors.push(col3);
                }
            }
            let map_v = |lid: usize| -> usize {
                if lid < fixed_cnt {
                    exp_vids[lid]
                } else {
                    base_vid + (lid - fixed_cnt)
                }
            };
            for &q in &quads_2d {
                let qv = [map_v(q[0]), map_v(q[1]), map_v(q[2]), map_v(q[3])];
                let t0 = out_tris.len();
                out_tris.push([qv[0], qv[1], qv[2]]);
                out_tris.push([qv[0], qv[2], qv[3]]);
                if let Some(m) = mat_val {
                    out_mats.push(m);
                    out_mats.push(m);
                }
                if let Some(p) = part_val {
                    out_parts.push(p);
                    out_parts.push(p);
                }
                out_quads.push([t0, t0 + 1]);
            }
        }
    }

    // 9. Strict Transactional Invariant Check before committing!
    let mut cand = mesh.clone();
    cand.verts = out_verts;
    cand.tris = out_tris;
    cand.colors = out_colors;
    cand.tri_mat = out_mats;
    cand.tri_part = out_parts;
    cand.uvs.clear();
    cand.source_quads = out_quads;

    let st = cand.stats();
    if st.non_manifold_edges != 0
        || st.winding_conflicts != 0
        || st.zero_area_tris > cand.tris.len() / 50
        || st.components != orig_stats.components
        || (orig_stats.watertight && !st.watertight)
        || (!orig_stats.watertight && (st.boundary_edges == 0))
    {
        return false;
    }
    if orig_stats.watertight && orig_stats.signed_volume.abs() > 1e-9 {
        if st.signed_volume * orig_stats.signed_volume <= 0.0 {
            return false;
        }
        let vol_err = ((st.signed_volume.abs() - orig_stats.signed_volume.abs())
            / orig_stats.signed_volume.abs())
        .abs();
        let max_vol_err = if target_h
            .is_some_and(|th| th > 1e-9 && orig_stats.surface_area / (th * th) < 160.0)
        {
            0.22
        } else {
            0.08
        };
        if vol_err > max_vol_err {
            return false;
        }
    }

    if let Some(th) = target_h.filter(|&h| h > 1e-9) {
        let est_quads = (orig_stats.surface_area / (th * th)).round().max(12.0) as usize;
        let max_allowed = (est_quads * 11 / 5).max(est_quads + 40);
        if cand.source_quads.len() > max_allowed {
            return false;
        }
    }

    *mesh = cand;
    true
}

fn prune_dangling_wall_spurs(
    nv: usize,
    hard_edge: &HashMap<u64, bool, impl std::hash::BuildHasher>,
    wall_edge: &mut HashMap<u64, bool, impl std::hash::BuildHasher>,
) {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut deg = vec![0u32; nv];
    for &key in wall_edge.keys() {
        let u = (key >> 32) as usize;
        let v = (key & 0xFFFF_FFFF) as usize;
        adj[u].push(v);
        adj[v].push(u);
        deg[u] += 1;
        deg[v] += 1;
    }
    let mut q = VecDeque::new();
    for (vi, &d) in deg.iter().enumerate() {
        if d == 1 {
            q.push_back(vi);
        }
    }
    while let Some(u) = q.pop_front() {
        if deg[u] != 1 {
            continue;
        }
        for &v in &adj[u] {
            let key = edge_key_u64(u, v);
            if !hard_edge.contains_key(&key) && wall_edge.remove(&key).is_some() {
                deg[u] -= 1;
                deg[v] = deg[v].saturating_sub(1);
                if deg[v] == 1 {
                    q.push_back(v);
                }
                break;
            }
        }
    }
}

fn extract_face_charts(
    nf: usize,
    edge_inc: &HashMap<u64, (usize, usize), impl std::hash::BuildHasher>,
    wall_edge: &HashMap<u64, bool, impl std::hash::BuildHasher>,
) -> Vec<Vec<usize>> {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nf];
    for (&key, &(t0, t1)) in edge_inc {
        if t1 != NONE && !wall_edge.contains_key(&key) {
            adj[t0].push(t1);
            adj[t1].push(t0);
        }
    }
    let mut seen = vec![false; nf];
    let mut charts = Vec::new();
    let mut q = VecDeque::new();
    for seed in 0..nf {
        if seen[seed] {
            continue;
        }
        seen[seed] = true;
        q.push_back(seed);
        let mut comp = Vec::new();
        while let Some(cur) = q.pop_front() {
            comp.push(cur);
            for &nb in &adj[cur] {
                if !seen[nb] {
                    seen[nb] = true;
                    q.push_back(nb);
                }
            }
        }
        charts.push(comp);
    }
    charts
}

/// Verify `comp` is a true genus-0 open topological disk (`chi = V - E + F == 1`, `1` simple boundary loop)
/// with bounded normal spread so disk parameterization has low metric distortion.
fn is_valid_disk_chart(mesh: &Mesh, f_norm: &[Vec3], f_area: &[f64], comp: &[usize]) -> bool {
    if comp.is_empty() {
        return false;
    }
    let Some(loops) = extract_patch_boundary_loops(&mesh.tris, comp) else {
        return false;
    };
    if loops.len() != 1 || loops[0].len() < 3 {
        return false;
    }
    let mut v_set = fx_map::<usize, bool>(comp.len() * 2);
    let mut e_set = fx_map::<u64, bool>(comp.len() * 3);
    let mut n_sum = Vec3::ZERO;
    for &ti in comp {
        let t = mesh.tris[ti];
        n_sum = n_sum + f_norm[ti] * f_area[ti];
        for k in 0..3 {
            v_set.insert(t[k], true);
            e_set.insert(edge_key_u64(t[k], t[(k + 1) % 3]), true);
        }
    }
    let chi = (v_set.len() as isize) - (e_set.len() as isize) + (comp.len() as isize);
    if chi != 1 || n_sum.len_sq() <= 1e-20 {
        return false;
    }
    let avg_n = n_sum.norm();
    comp.iter()
        .all(|&ti| f_area[ti] <= 1e-14 || f_norm[ti].dot(avg_n) >= -0.05)
}

/// Cut a non-disk or overly wrapped chart along mesh edges:
/// - If `loops.len() >= 2` (annulus/cylinder): shortest path between `loops[0]` and `loops[1..]`.
/// - Otherwise (closed shell, genus > 0, or wide normal wrap): bisect triangles into two connected
///   halves along principal normal/spatial axis and mark the interface edges as `wall_edge`.
fn split_non_disk_chart(
    mesh: &Mesh,
    cf: &[(Vec3, Vec3)],
    f_norm: &[Vec3],
    edge_inc: &HashMap<u64, (usize, usize), impl std::hash::BuildHasher>,
    comp: &[usize],
    wall_edge: &mut HashMap<u64, bool, impl std::hash::BuildHasher>,
) -> bool {
    if comp.len() < 2 {
        return false;
    }
    if let Some(loops) = extract_patch_boundary_loops(&mesh.tris, comp) {
        if loops.len() >= 2 {
            // Shortest field-aligned mesh-edge path inside `comp` from `loops[0]` to `loops[1..]`
            let mut v_adj: HashMap<usize, Vec<(usize, f64)>> = HashMap::new();
            for &ti in comp {
                let t = mesh.tris[ti];
                for k in 0..3 {
                    let u = t[k];
                    let v = t[(k + 1) % 3];
                    let ev = mesh.verts[v] - mesh.verts[u];
                    let el = ev.len();
                    if el <= 1e-12 {
                        continue;
                    }
                    let ed = ev / el;
                    let align = best_rosy4_rep(ed, cf[u].0, cf[u].1).dot(cf[u].0).abs();
                    let w = el * (1.8 - align.clamp(0.0, 1.0));
                    v_adj.entry(u).or_default().push((v, w));
                    v_adj.entry(v).or_default().push((u, w));
                }
            }
            let mut targets = fx_map::<usize, bool>(64);
            for lp in loops.iter().skip(1) {
                for &vi in lp {
                    targets.insert(vi, true);
                }
            }
            let mut dist = fx_map::<usize, f64>(comp.len() * 2);
            let mut prev = fx_map::<usize, usize>(comp.len() * 2);
            let mut pq: BinaryHeap<(Reverse<u64>, usize)> = BinaryHeap::new();
            for &sv in &loops[0] {
                dist.insert(sv, 0.0);
                pq.push((Reverse(0u64), sv));
            }
            let mut hit = None;
            while let Some((Reverse(db), u)) = pq.pop() {
                let dc = f64::from_bits(db);
                if dc > dist.get(&u).copied().unwrap_or(f64::INFINITY) + 1e-15 {
                    continue;
                }
                if targets.contains_key(&u) {
                    hit = Some(u);
                    break;
                }
                if let Some(nbs) = v_adj.get(&u) {
                    for &(v, w) in nbs {
                        let nd = dc + w;
                        if nd + 1e-15 < dist.get(&v).copied().unwrap_or(f64::INFINITY) {
                            dist.insert(v, nd);
                            prev.insert(v, u);
                            pq.push((Reverse(nd.to_bits()), v));
                        }
                    }
                }
            }
            if let Some(mut cur) = hit {
                let mut marked = false;
                while let Some(&p) = prev.get(&cur) {
                    wall_edge.insert(edge_key_u64(cur, p), true);
                    marked = true;
                    cur = p;
                }
                if marked {
                    return true;
                }
            }
        }
    }

    // General bisection: split `comp` along its widest centroid PCA axis (or opposing normals)
    let mut cents = Vec::with_capacity(comp.len());
    for &ti in comp {
        let t = mesh.tris[ti];
        cents.push((mesh.verts[t[0]] + mesh.verts[t[1]] + mesh.verts[t[2]]) * (1.0 / 3.0));
    }
    let axes = pca_axes(&cents);
    let split_ax = axes[0];
    let mut projs: Vec<(f64, usize)> = comp
        .iter()
        .zip(&cents)
        .map(|(&ti, &c)| (c.dot(split_ax) + 0.25 * f_norm[ti].dot(split_ax), ti))
        .collect();
    projs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mid = projs.len() / 2;
    let mut in_a = fx_map::<usize, bool>(mid * 2);
    let mut in_comp = fx_map::<usize, bool>(comp.len() * 2);
    for (idx, &(_, ti)) in projs.iter().enumerate() {
        in_comp.insert(ti, true);
        if idx < mid {
            in_a.insert(ti, true);
        }
    }

    let mut cut_any = false;
    for &ti in comp {
        if !in_a.contains_key(&ti) {
            continue;
        }
        let t = mesh.tris[ti];
        for k in 0..3 {
            let key = edge_key_u64(t[k], t[(k + 1) % 3]);
            if let Some(&(t0, t1)) = edge_inc.get(&key) {
                let nb = if t0 == ti { t1 } else { t0 };
                if nb != NONE && in_comp.contains_key(&nb) && !in_a.contains_key(&nb) {
                    wall_edge.insert(key, true);
                    cut_any = true;
                }
            }
        }
    }
    cut_any
}

struct TutteChart {
    /// Chart triangle original indices & local 2D Tutte triangle coordinates
    tris_orig: Vec<[usize; 3]>,
    tris_uv: Vec<[[f64; 2]; 3]>,
    /// Expanded output boundary vertices mapped onto the convex Tutte disk boundary
    exp_bdy_uv: Vec<[f64; 2]>,
}

fn build_chart_tutte_embedding(
    mesh: &Mesh,
    comp: &[usize],
    orig_lp: &[usize],
    c_refs: &[(usize, bool)],
    chains: &[SeamChain],
    k_chain: &[usize],
    r_disk: f64,
) -> Option<TutteChart> {
    let mut v_to_loc = fx_map::<usize, usize>(comp.len() * 2);
    let mut loc_to_orig: Vec<usize> = Vec::new();
    for &vi in orig_lp {
        v_to_loc.entry(vi).or_insert_with(|| {
            let id = loc_to_orig.len();
            loc_to_orig.push(vi);
            id
        });
    }
    let n_bdy = loc_to_orig.len();
    if n_bdy != orig_lp.len() || n_bdy < 3 {
        return None;
    }
    for &ti in comp {
        for &vi in &mesh.tris[ti] {
            v_to_loc.entry(vi).or_insert_with(|| {
                let id = loc_to_orig.len();
                loc_to_orig.push(vi);
                id
            });
        }
    }
    let n_loc = loc_to_orig.len();

    // Map `orig_lp` chord-length-proportionally around the circle of radius `r_disk`
    let mut cum_len = Vec::with_capacity(n_bdy + 1);
    cum_len.push(0.0_f64);
    for i in 0..n_bdy {
        let a = mesh.verts[orig_lp[i]];
        let b = mesh.verts[orig_lp[(i + 1) % n_bdy]];
        let next = cum_len.last().copied().unwrap_or(0.0) + (b - a).len().max(1e-9);
        cum_len.push(next);
    }
    let total_perim = cum_len[n_bdy].max(1e-9);

    let mut uv = vec![[0.0_f64; 2]; n_loc];
    for i in 0..n_bdy {
        let ang = std::f64::consts::TAU * (cum_len[i] / total_perim);
        uv[i] = [r_disk * ang.cos(), r_disk * ang.sin()];
    }

    if n_loc > n_bdy {
        let mut nbrs: Vec<Vec<usize>> = vec![Vec::new(); n_loc];
        for &ti in comp {
            let t = mesh.tris[ti];
            let l0 = v_to_loc[&t[0]];
            let l1 = v_to_loc[&t[1]];
            let l2 = v_to_loc[&t[2]];
            for &(a, b) in &[(l0, l1), (l1, l2), (l2, l0)] {
                nbrs[a].push(b);
                nbrs[b].push(a);
            }
        }
        for nb in &mut nbrs[n_bdy..] {
            nb.sort_unstable();
            nb.dedup();
        }
        // 48 SOR sweeps of Tutte's convex-combination harmonic equation
        for _ in 0..48 {
            for li in n_bdy..n_loc {
                let nbs = &nbrs[li];
                if nbs.is_empty() {
                    continue;
                }
                let inv = 1.0 / (nbs.len() as f64);
                let mut sx = 0.0_f64;
                let mut sy = 0.0_f64;
                for &nb in nbs {
                    sx += uv[nb][0];
                    sy += uv[nb][1];
                }
                let tx = sx * inv;
                let ty = sy * inv;
                uv[li][0] += 1.55 * (tx - uv[li][0]);
                uv[li][1] += 1.55 * (ty - uv[li][1]);
            }
        }
    }

    // Place expanded boundary points `exp_bdy_uv` around the circle aligned with the exact junction angles!
    // Locate each chain's start & end angle on the circle so corners match `uv` 1-to-1.
    let mut bdy_angle_of = fx_map::<usize, f64>(n_bdy * 2);
    for i in 0..n_bdy {
        bdy_angle_of.insert(orig_lp[i], std::f64::consts::TAU * (cum_len[i] / total_perim));
    }

    let mut exp_bdy_uv: Vec<[f64; 2]> = Vec::new();
    let mut cur_ang = *bdy_angle_of.get(&{
        let (chid0, fwd0) = c_refs[0];
        let cv0 = &chains[chid0].verts;
        if fwd0 {
            cv0[0]
        } else {
            *cv0.last().unwrap()
        }
    })?;

    for &(chid, fwd) in c_refs {
        let cv = &chains[chid].verts;
        let end_v = if fwd { *cv.last().unwrap() } else { cv[0] };
        let raw_end = *bdy_angle_of.get(&end_v)?;
        let mut d_ang = (raw_end - cur_ang).rem_euclid(std::f64::consts::TAU);
        if d_ang <= 1e-7 {
            d_ang = std::f64::consts::TAU;
        }
        let k = k_chain[chid];
        for s in 0..k {
            let a = cur_ang + d_ang * (s as f64 / k as f64);
            exp_bdy_uv.push([r_disk * a.cos(), r_disk * a.sin()]);
        }
        cur_ang += d_ang;
    }

    let mut tris_orig = Vec::with_capacity(comp.len());
    let mut tris_uv = Vec::with_capacity(comp.len());
    for &ti in comp {
        let t = mesh.tris[ti];
        tris_orig.push(t);
        tris_uv.push([uv[v_to_loc[&t[0]]], uv[v_to_loc[&t[1]]], uv[v_to_loc[&t[2]]]]);
    }

    Some(TutteChart {
        tris_orig,
        tris_uv,
        exp_bdy_uv,
    })
}

fn lift_tutte_uv_to_3d(
    mesh: &Mesh,
    ref_bvh: &TriBvh,
    tutte: &TutteChart,
    p: [f64; 2],
    has_colors: bool,
    fallback_col: [f32; 4],
) -> (Vec3, [f32; 4]) {
    let mut best_ti = 0usize;
    let mut best_min_w = f64::NEG_INFINITY;
    let mut best_bary = [1.0 / 3.0; 3];

    for (idx, tuv) in tutte.tris_uv.iter().enumerate() {
        let [a, b, c] = *tuv;
        let denom = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
        if denom.abs() <= 1e-16 {
            continue;
        }
        let inv = 1.0 / denom;
        let w0 = ((b[1] - c[1]) * (p[0] - c[0]) + (c[0] - b[0]) * (p[1] - c[1])) * inv;
        let w1 = ((c[1] - a[1]) * (p[0] - c[0]) + (a[0] - c[0]) * (p[1] - c[1])) * inv;
        let w2 = 1.0 - w0 - w1;
        let min_w = w0.min(w1).min(w2);
        if min_w > best_min_w {
            best_min_w = min_w;
            best_ti = idx;
            best_bary = [w0, w1, w2];
            if min_w >= -1e-6 {
                break;
            }
        }
    }

    let mut cw = [
        best_bary[0].max(0.0),
        best_bary[1].max(0.0),
        best_bary[2].max(0.0),
    ];
    let s = (cw[0] + cw[1] + cw[2]).max(1e-12);
    cw[0] /= s;
    cw[1] /= s;
    cw[2] /= s;

    let t = tutte.tris_orig[best_ti];
    let raw_p = mesh.verts[t[0]] * cw[0] + mesh.verts[t[1]] * cw[1] + mesh.verts[t[2]] * cw[2];
    let proj_p = ref_bvh.closest_point(raw_p).map_or(raw_p, |(q, _, _, _)| q);
    let col = if has_colors {
        let c0 = mesh.colors[t[0]];
        let c1 = mesh.colors[t[1]];
        let c2 = mesh.colors[t[2]];
        let (f0, f1, f2) = (cw[0] as f32, cw[1] as f32, cw[2] as f32);
        [
            c0[0] * f0 + c1[0] * f1 + c2[0] * f2,
            c0[1] * f0 + c1[1] * f1 + c2[1] * f2,
            c0[2] * f0 + c1[2] * f1 + c2[2] * f2,
            c0[3] * f0 + c1[3] * f1 + c2[3] * f2,
        ]
    } else {
        fallback_col
    };
    (proj_p, col)
}
