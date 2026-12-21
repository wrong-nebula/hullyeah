use crate::math::{SymMat4, Vec3};
use crate::mesh::Mesh;
use crate::qem_policy::{extract_live_qem_features, score_qem_multiplier};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};

/// Spatial-hash vertex welding (27-neighbor exact-radius check) + duplicate & degenerate
/// triangle removal + compaction. Preserves per-triangle UVs, colors, materials, and named sub-parts.
/// Automatically isolates welding per sub-part when the mesh carries multiple named assembly parts.
pub fn weld(mesh: &mut Mesh, eps: f64) {
    let keep_parts = mesh.used_part_count() > 1;
    weld_ex(mesh, eps, keep_parts);
}

/// Spatial-hash vertex welding with explicit `preserve_parts` control:
/// when `preserve_parts` is `true` on a multi-part assembly, coincident vertices belonging to
/// different named parts are never fused together (preserving articulated sub-bodies).
pub fn weld_ex(mesh: &mut Mesh, eps: f64, preserve_parts: bool) {
    let eps = eps.max(1e-8);
    let eps2 = eps * eps;
    let inv = 1.0 / eps;
    let keep_colors = mesh.has_colors();
    let keep_uvs = mesh.has_uvs();
    let keep_mats = mesh.has_materials();
    let keep_parts = mesh.has_parts();
    let isolate_parts = preserve_parts && keep_parts;

    let mut cell_map: HashMap<(u16, i64, i64, i64), Vec<usize>> =
        HashMap::with_capacity(mesh.verts.len());
    let mut new_verts: Vec<Vec3> = Vec::with_capacity(mesh.verts.len());
    let mut new_colors: Vec<[f32; 4]> = if keep_colors {
        Vec::with_capacity(mesh.verts.len())
    } else {
        Vec::new()
    };

    let mut weld_vertex = |vi: usize, part_bucket: u16| -> usize {
        let v = mesh.verts[vi];
        let cx = (v.x * inv).floor() as i64;
        let cy = (v.y * inv).floor() as i64;
        let cz = (v.z * inv).floor() as i64;

        let mut found: Option<usize> = None;
        let mut best_d2 = eps2;
        'search: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = cell_map.get(&(part_bucket, cx + dx, cy + dy, cz + dz)) {
                        for &cand in bucket {
                            let d2 = (new_verts[cand] - v).len_sq();
                            if d2 <= best_d2 {
                                best_d2 = d2;
                                found = Some(cand);
                                if d2 == 0.0 {
                                    break 'search;
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(idx) = found {
            idx
        } else {
            let idx = new_verts.len();
            cell_map
                .entry((part_bucket, cx, cy, cz))
                .or_default()
                .push(idx);
            new_verts.push(v);
            if keep_colors {
                new_colors.push(mesh.colors[vi]);
            }
            idx
        }
    };

    let mut seen_tris: HashSet<[usize; 3]> = HashSet::with_capacity(mesh.tris.len());
    let mut new_tris: Vec<[usize; 3]> = Vec::with_capacity(mesh.tris.len());
    let mut new_uvs = Vec::new();
    let mut new_mats = Vec::new();
    let mut new_parts = Vec::new();
    let mut old_to_new = vec![usize::MAX; mesh.tris.len()];

    if isolate_parts {
        // First pass: weld vertices strictly within their own part bucket (so touching parts never fuse!)
        let mut part_v_remap: HashMap<(u16, usize), usize> =
            HashMap::with_capacity(mesh.verts.len());
        let mut remapped_tris: Vec<([usize; 3], usize, u16)> = Vec::with_capacity(mesh.tris.len());
        for (ti, &t) in mesh.tris.iter().enumerate() {
            let pid = mesh.tri_part[ti];
            let a = *part_v_remap
                .entry((pid, t[0]))
                .or_insert_with(|| weld_vertex(t[0], pid));
            let b = *part_v_remap
                .entry((pid, t[1]))
                .or_insert_with(|| weld_vertex(t[1], pid));
            let c = *part_v_remap
                .entry((pid, t[2]))
                .or_insert_with(|| weld_vertex(t[2], pid));
            remapped_tris.push(([a, b, c], ti, pid));
        }
        drop(weld_vertex);
        for ([a, b, c], ti, pid) in remapped_tris {
            if a == b || b == c || c == a {
                continue;
            }
            let area = 0.5
                * (new_verts[b] - new_verts[a])
                    .cross(new_verts[c] - new_verts[a])
                    .len();
            if area < 1e-14 {
                continue;
            }
            let mut canonical = [a, b, c];
            canonical.sort_unstable();
            if !seen_tris.insert(canonical) {
                continue;
            }
            old_to_new[ti] = new_tris.len();
            new_tris.push([a, b, c]);
            if keep_uvs {
                new_uvs.push(mesh.uvs[ti]);
            }
            if keep_mats {
                new_mats.push(mesh.tri_mat[ti]);
            }
            new_parts.push(pid);
        }
    } else {
        let mut remap = vec![0usize; mesh.verts.len()];
        for i in 0..mesh.verts.len() {
            remap[i] = weld_vertex(i, 0);
        }
        drop(weld_vertex);
        for (ti, &t) in mesh.tris.iter().enumerate() {
            let a = remap[t[0]];
            let b = remap[t[1]];
            let c = remap[t[2]];
            if a == b || b == c || c == a {
                continue;
            }
            let area = 0.5
                * (new_verts[b] - new_verts[a])
                    .cross(new_verts[c] - new_verts[a])
                    .len();
            if area < 1e-14 {
                continue;
            }
            let mut canonical = [a, b, c];
            canonical.sort_unstable();
            if !seen_tris.insert(canonical) {
                continue;
            }
            old_to_new[ti] = new_tris.len();
            new_tris.push([a, b, c]);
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
    }

    mesh.verts = new_verts;
    mesh.tris = new_tris;
    mesh.remap_tri_topology_hints(&old_to_new);
    mesh.uvs = new_uvs;
    mesh.tri_mat = new_mats;
    if !preserve_parts && keep_parts {
        // Explicit `preserve_parts=false` intentionally merges the assembly into a single mesh
        mesh.part_names.clear();
        mesh.tri_part.clear();
    } else {
        mesh.tri_part = new_parts;
    }
    mesh.colors = new_colors;
    compact_unused_verts(mesh);
}

pub fn compact_unused_verts(mesh: &mut Mesh) {
    let keep_colors = mesh.has_colors();
    let mut remap = vec![usize::MAX; mesh.verts.len()];
    let mut new_verts = Vec::with_capacity(mesh.verts.len());
    let mut new_colors = if keep_colors {
        Vec::with_capacity(mesh.verts.len())
    } else {
        Vec::new()
    };
    for t in &mut mesh.tris {
        for idx in t.iter_mut() {
            if remap[*idx] == usize::MAX {
                remap[*idx] = new_verts.len();
                new_verts.push(mesh.verts[*idx]);
                if keep_colors {
                    new_colors.push(mesh.colors[*idx]);
                }
            }
            *idx = remap[*idx];
        }
    }
    mesh.verts = new_verts;
    mesh.colors = new_colors;
}

/// Resolve non-manifold geometry common in raw photogrammetry & GenAI scans:
/// 1) Strip duplicate/overlapping faces (same 3 vertex indices).
/// 2) Prune non-manifold fin triangles on edges shared by >2 faces (preferring removal of
///    dangling boundary fins or lowest-area outlier faces until all edges have <=2 faces).
/// 3) Split non-manifold "pinch" vertices whose incident triangles form >1 edge-connected fan.
/// Returns total actions performed (faces removed + vertices split).
pub fn repair_non_manifold(mesh: &mut Mesh) -> usize {
    let mut actions = 0usize;
    let keep_uvs = mesh.has_uvs();
    let keep_colors = mesh.has_colors();
    let keep_mats = mesh.has_materials();
    let keep_parts = mesh.has_parts();

    // 1. Deduplicate identical vertex-set faces & degenerate triangles
    let mut seen: HashSet<[usize; 3]> = HashSet::with_capacity(mesh.tris.len());
    let mut alive = vec![true; mesh.tris.len()];
    for (ti, &t) in mesh.tris.iter().enumerate() {
        if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] || mesh.tri_area(t) < 1e-14 {
            alive[ti] = false;
            actions += 1;
            continue;
        }
        let mut canon = t;
        canon.sort_unstable();
        if !seen.insert(canon) {
            alive[ti] = false;
            actions += 1;
        }
    }

    // 2. Iteratively resolve non-manifold edges (edges with >2 incident alive triangles)
    for _pass in 0..8 {
        let mut edge_tris: HashMap<(usize, usize), Vec<usize>> =
            HashMap::with_capacity(mesh.tris.len() * 2);
        for (ti, &t) in mesh.tris.iter().enumerate() {
            if !alive[ti] {
                continue;
            }
            for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let k = if u < v { (u, v) } else { (v, u) };
                edge_tris.entry(k).or_default().push(ti);
            }
        }
        let mut nm_edges: Vec<((usize, usize), Vec<usize>)> = edge_tris
            .iter()
            .filter(|(_, ts)| ts.len() > 2)
            .map(|(&k, ts)| (k, ts.clone()))
            .collect();
        if nm_edges.is_empty() {
            break;
        }
        // Sort deterministically by edge key
        nm_edges.sort_by_key(|(k, _)| *k);

        let mut removed_any = false;
        for (_, ts) in nm_edges {
            let live_ts: Vec<usize> = ts.into_iter().filter(|&ti| alive[ti]).collect();
            if live_ts.len() <= 2 {
                continue;
            }
            // Score each face on this non-manifold edge: faces with boundary edges (fins) or tiny area
            // are dropped first; faces sharing 2 manifold edges with neighbors are kept.
            let mut scored: Vec<(usize, usize, f64)> = live_ts
                .iter()
                .map(|&ti| {
                    let t = mesh.tris[ti];
                    let mut manifold_edges = 0usize;
                    for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                        let k = if u < v { (u, v) } else { (v, u) };
                        if edge_tris.get(&k).map_or(0, |v| v.len()) == 2 {
                            manifold_edges += 1;
                        }
                    }
                    (ti, manifold_edges, mesh.tri_area(t))
                })
                .collect();
            // Keep the top 2 faces (highest manifold_edges, then largest area)
            scored.sort_by(|a, b| {
                b.1.cmp(&a.1)
                    .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(Ordering::Equal))
            });
            for &(drop_ti, _, _) in &scored[2..] {
                if alive[drop_ti] {
                    alive[drop_ti] = false;
                    actions += 1;
                    removed_any = true;
                }
            }
        }
        if !removed_any {
            break;
        }
    }

    // Apply face removals
    if actions > 0 {
        let mut new_tris = Vec::with_capacity(mesh.tris.len());
        let mut new_uvs = Vec::new();
        let mut new_mats = Vec::new();
        let mut new_parts = Vec::new();
        let mut old_to_new = vec![usize::MAX; mesh.tris.len()];
        for (ti, &t) in mesh.tris.iter().enumerate() {
            if alive[ti] {
                old_to_new[ti] = new_tris.len();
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
        }
        mesh.tris = new_tris;
        mesh.uvs = new_uvs;
        mesh.tri_mat = new_mats;
        mesh.tri_part = new_parts;
        mesh.remap_tri_topology_hints(&old_to_new);
    }

    // 3. Split true non-manifold "pinch" vertices (e.g., two closed shells touching at one vertex).
    // Do NOT split open boundary bowtie vertices caused by temporary holes prior to `fill_holes`,
    // otherwise hole-filling creates coincident duplicate vertices that re-merge on downstream weld!
    let nv = mesh.verts.len();
    let mut v_tris: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for (ti, &t) in mesh.tris.iter().enumerate() {
        v_tris[t[0]].push(ti);
        v_tris[t[1]].push(ti);
        v_tris[t[2]].push(ti);
    }

    for vi in 0..nv {
        let inc = &v_tris[vi];
        if inc.len() <= 2 {
            continue;
        }
        // Build local edge-adjacency between triangles incident to `vi` (sharing an edge touching `vi`)
        let mut local_edges: HashMap<usize, Vec<usize>> = HashMap::new();
        for (li, &ti) in inc.iter().enumerate() {
            let t = mesh.tris[ti];
            for &x in &t {
                if x != vi {
                    local_edges.entry(x).or_default().push(li);
                }
            }
        }
        let mut local_adj: Vec<Vec<usize>> = vec![Vec::new(); inc.len()];
        for list in local_edges.values() {
            if list.len() == 2 {
                local_adj[list[0]].push(list[1]);
                local_adj[list[1]].push(list[0]);
            }
        }
        let mut vis = vec![false; inc.len()];
        let mut fans: Vec<(Vec<usize>, bool)> = Vec::new();
        for start in 0..inc.len() {
            if vis[start] {
                continue;
            }
            let mut fan = Vec::new();
            let mut is_closed_umbrella = true;
            let mut q = VecDeque::new();
            vis[start] = true;
            q.push_back(start);
            while let Some(u) = q.pop_front() {
                if local_adj[u].len() != 2 {
                    is_closed_umbrella = false;
                }
                fan.push(inc[u]);
                for &w in &local_adj[u] {
                    if !vis[w] {
                        vis[w] = true;
                        q.push_back(w);
                    }
                }
            }
            fans.push((fan, is_closed_umbrella));
        }
        if fans.len() > 1 && fans.iter().any(|(_, closed)| *closed) {
            for (fan, _) in fans.into_iter().skip(1) {
                let new_vi = mesh.verts.len();
                mesh.verts.push(mesh.verts[vi]);
                if keep_colors {
                    mesh.colors.push(mesh.colors[vi]);
                }
                for ti in fan {
                    for x in &mut mesh.tris[ti] {
                        if *x == vi {
                            *x = new_vi;
                        }
                    }
                }
                actions += 1;
            }
        }
    }

    if actions > 0 {
        compact_unused_verts(mesh);
    }
    actions
}

/// Rotate mesh vertices by Euler angles `(rx_deg, ry_deg, rz_deg)` (applied X -> Y -> Z).
pub fn rotate_euler(mesh: &mut Mesh, rx_deg: f64, ry_deg: f64, rz_deg: f64) {
    let (sx, cx) = rx_deg.to_radians().sin_cos();
    let (sy, cy) = ry_deg.to_radians().sin_cos();
    let (sz, cz) = rz_deg.to_radians().sin_cos();
    for v in &mut mesh.verts {
        let mut p = *v;
        // X
        if rx_deg.abs() > 1e-9 {
            p = Vec3::new(p.x, p.y * cx - p.z * sx, p.y * sx + p.z * cx);
        }
        // Y
        if ry_deg.abs() > 1e-9 {
            p = Vec3::new(p.x * cy + p.z * sy, p.y, -p.x * sy + p.z * cy);
        }
        // Z
        if rz_deg.abs() > 1e-9 {
            p = Vec3::new(p.x * cz - p.y * sz, p.x * sz + p.y * cz, p.z);
        }
        *v = p;
    }
    let rot_v = |mut p: Vec3| -> Vec3 {
        if rx_deg.abs() > 1e-9 {
            p = Vec3::new(p.x, p.y * cx - p.z * sx, p.y * sx + p.z * cx);
        }
        if ry_deg.abs() > 1e-9 {
            p = Vec3::new(p.x * cy + p.z * sy, p.y, -p.x * sy + p.z * cy);
        }
        if rz_deg.abs() > 1e-9 {
            p = Vec3::new(p.x * cz - p.y * sz, p.x * sz + p.y * cz, p.z);
        }
        p
    };
    let ex = rot_v(Vec3::new(1.0, 0.0, 0.0));
    let ey = rot_v(Vec3::new(0.0, 1.0, 0.0));
    let ez = rot_v(Vec3::new(0.0, 0.0, 1.0));
    mesh.transform_surfaces_ortho(
        Vec3::ZERO,
        Vec3::new(ex.x, ey.x, ez.x),
        Vec3::new(ex.y, ey.y, ez.y),
        Vec3::new(ex.z, ey.z, ez.z),
    );
}

/// Convert a mesh whose source up-axis is `up` (`"y"`, `"-y"`, `"x"`, `"-x"`, `"-z"`, `"z"`) into Z-up.
pub fn reorient_up(mesh: &mut Mesh, up: &str) -> Result<(), String> {
    match up.trim().to_ascii_lowercase().as_str() {
        "z" | "+z" => Ok(()),
        "-z" => {
            for v in &mut mesh.verts {
                *v = Vec3::new(v.x, -v.y, -v.z);
            }
            mesh.transform_surfaces_ortho(
                Vec3::ZERO,
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, -1.0, 0.0),
                Vec3::new(0.0, 0.0, -1.0),
            );
            Ok(())
        }
        "y" | "+y" => {
            for v in &mut mesh.verts {
                *v = Vec3::new(v.x, -v.z, v.y);
            }
            mesh.transform_surfaces_ortho(
                Vec3::ZERO,
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, -1.0),
                Vec3::new(0.0, 1.0, 0.0),
            );
            Ok(())
        }
        "-y" => {
            for v in &mut mesh.verts {
                *v = Vec3::new(v.x, v.z, -v.y);
            }
            mesh.transform_surfaces_ortho(
                Vec3::ZERO,
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(0.0, -1.0, 0.0),
            );
            Ok(())
        }
        "x" | "+x" => {
            for v in &mut mesh.verts {
                *v = Vec3::new(-v.z, v.y, v.x);
            }
            mesh.transform_surfaces_ortho(
                Vec3::ZERO,
                Vec3::new(0.0, 0.0, -1.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
            );
            Ok(())
        }
        "-x" => {
            for v in &mut mesh.verts {
                *v = Vec3::new(v.z, v.y, -v.x);
            }
            mesh.transform_surfaces_ortho(
                Vec3::ZERO,
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(-1.0, 0.0, 0.0),
            );
            Ok(())
        }
        other => Err(format!(
            "unknown up axis '{other}' (use y, -y, x, -x, z, -z)"
        )),
    }
}

/// Partition triangles into edge-connected components and keep only the largest `max_keep`
/// components (or all components with at least `min_ratio * total_tris` triangles).
pub fn prune_components(mesh: &mut Mesh, max_keep: Option<usize>, min_ratio: f64) {
    prune_components_ex(mesh, max_keep, min_ratio, false);
}

/// Component pruning with optional `preserve_parts`: when `true`, applies `max_keep` / `min_ratio`
/// independently inside each named sub-part so stray floaters are stripped without deleting smaller
/// legitimate assembly parts.
pub fn prune_components_ex(
    mesh: &mut Mesh,
    max_keep: Option<usize>,
    min_ratio: f64,
    preserve_parts: bool,
) {
    let n = mesh.tris.len();
    if n == 0 {
        return;
    }
    let keep_parts = mesh.has_parts();
    let per_part = preserve_parts && keep_parts;
    let mut edge_tris: HashMap<(usize, usize), Vec<usize>> = HashMap::with_capacity(n * 2);
    for (ti, &t) in mesh.tris.iter().enumerate() {
        for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let k = if u < v { (u, v) } else { (v, u) };
            edge_tris.entry(k).or_default().push(ti);
        }
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for ts in edge_tris.values() {
        if ts.len() >= 2 {
            for &a in ts {
                for &b in ts {
                    if a != b && (!per_part || mesh.tri_part[a] == mesh.tri_part[b]) {
                        adj[a].push(b);
                    }
                }
            }
        }
    }

    let mut comp_id = vec![usize::MAX; n];
    let mut comp_sizes: Vec<(usize, usize, u16)> = Vec::new();
    let mut q = VecDeque::new();
    for i in 0..n {
        if comp_id[i] != usize::MAX {
            continue;
        }
        let cid = comp_sizes.len();
        let mut sz = 0usize;
        let pid = if keep_parts { mesh.tri_part[i] } else { 0 };
        comp_id[i] = cid;
        q.push_back(i);
        while let Some(u) = q.pop_front() {
            sz += 1;
            for &v in &adj[u] {
                if comp_id[v] == usize::MAX {
                    comp_id[v] = cid;
                    q.push_back(v);
                }
            }
        }
        comp_sizes.push((cid, sz, pid));
    }

    let mut keep_cids: HashSet<usize> = HashSet::new();
    if per_part {
        let mut by_part: HashMap<u16, Vec<(usize, usize)>> = HashMap::new();
        for (cid, sz, pid) in comp_sizes {
            by_part.entry(pid).or_default().push((cid, sz));
        }
        for (_, mut list) in by_part {
            list.sort_by(|a, b| b.1.cmp(&a.1));
            let part_total: usize = list.iter().map(|(_, s)| *s).sum();
            let min_tris = ((part_total as f64) * min_ratio).ceil() as usize;
            for (rank, &(cid, sz)) in list.iter().enumerate() {
                if let Some(mk) = max_keep {
                    if rank < mk {
                        keep_cids.insert(cid);
                    }
                } else if sz >= min_tris || rank == 0 {
                    keep_cids.insert(cid);
                }
            }
        }
    } else {
        comp_sizes.sort_by(|a, b| b.1.cmp(&a.1));
        let min_tris = ((n as f64) * min_ratio).ceil() as usize;
        for (rank, &(cid, sz, _)) in comp_sizes.iter().enumerate() {
            if let Some(mk) = max_keep {
                if rank < mk {
                    keep_cids.insert(cid);
                }
            } else if sz >= min_tris || rank == 0 {
                keep_cids.insert(cid);
            }
        }
    }

    let keep_uvs = mesh.has_uvs();
    let keep_mats = mesh.has_materials();
    let mut new_tris = Vec::with_capacity(n);
    let mut new_uvs = Vec::new();
    let mut new_mats = Vec::new();
    let mut new_parts = Vec::new();
    let mut old_to_new = vec![usize::MAX; n];
    for (ti, t) in mesh.tris.iter().copied().enumerate() {
        if keep_cids.contains(&comp_id[ti]) {
            old_to_new[ti] = new_tris.len();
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
    }
    mesh.tris = new_tris;
    mesh.uvs = new_uvs;
    mesh.tri_mat = new_mats;
    mesh.tri_part = new_parts;
    mesh.remap_tri_topology_hints(&old_to_new);
    compact_unused_verts(mesh);
}

/// Propagate consistent triangle winding via dual-graph BFS per connected component,
/// then orient every closed component outward so signed volume is positive.
pub fn fix_normals(mesh: &mut Mesh) {
    let n = mesh.tris.len();
    if n == 0 {
        return;
    }
    // GLB splits vertices at shading seams. Join those corners for adjacency without
    // changing render vertices, UVs, or the topology of neighboring named parts.
    let mut topology = HashMap::new();
    let mut edge_tris = Vec::with_capacity(n);
    for (ti, tri) in mesh.tris.iter().enumerate() {
        let part = mesh.tri_part.get(ti).copied().unwrap_or_default();
        edge_tris.push(tri.map(|vi| {
            let p = mesh.verts[vi];
            let bits = |v: f64| if v == 0.0 { 0 } else { v.to_bits() };
            let key = (part, bits(p.x), bits(p.y), bits(p.z));
            let next = topology.len();
            *topology.entry(key).or_insert(next)
        }));
    }

    // Map undirected edge -> list of (tri_idx, directed_u, directed_v)
    let mut edge_map: HashMap<(usize, usize), Vec<(usize, usize, usize)>> =
        HashMap::with_capacity(n * 2);
    for (ti, &t) in edge_tris.iter().enumerate() {
        for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let key = if u < v { (u, v) } else { (v, u) };
            edge_map.entry(key).or_default().push((ti, u, v));
        }
    }

    let mut open = vec![false; n];
    let mut adj: Vec<Vec<(usize, bool)>> = vec![Vec::new(); n];
    for list in edge_map.values() {
        if list.len() == 2 {
            let (t0, u0, v0) = list[0];
            let (t1, u1, v1) = list[1];
            // Consistent winding across a shared edge means opposite edge directions (u0==v1 && v0==u1).
            let same_dir = u0 == u1 && v0 == v1;
            adj[t0].push((t1, same_dir));
            adj[t1].push((t0, same_dir));
        } else {
            for &(ti, _, _) in list {
                open[ti] = true;
            }
        }
    }

    for neighbors in &mut adj {
        neighbors.sort_unstable();
    }

    let mut visited = vec![false; n];
    let mut flipped = vec![false; n];
    let mut q = VecDeque::new();

    for seed in 0..n {
        if visited[seed] {
            continue;
        }
        let mut comp = Vec::new();
        visited[seed] = true;
        q.push_back(seed);
        while let Some(u) = q.pop_front() {
            comp.push(u);
            for &(v, conflict) in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    flipped[v] = flipped[u] ^ conflict;
                    q.push_back(v);
                }
            }
        }

        // Apply relative flips inside this component
        for &ti in &comp {
            if flipped[ti] {
                mesh.tris[ti].swap(1, 2);
                if mesh.uvs.len() == n {
                    mesh.uvs[ti].swap(1, 2);
                }
                if mesh.tri_surface.len() == n {
                    if let Some(ref mut sr) = mesh.tri_surface[ti] {
                        *sr = sr.flipped();
                    }
                }
            }
        }

        // Signed volume only decides orientation for closed components.
        if comp.iter().any(|&ti| open[ti]) {
            continue;
        }
        // Compute translation-invariant component signed volume around component centroid
        let mut c_sum = Vec3::ZERO;
        for &ti in &comp {
            let t = mesh.tris[ti];
            c_sum = c_sum + mesh.verts[t[0]] + mesh.verts[t[1]] + mesh.verts[t[2]];
        }
        let origin = c_sum / ((comp.len() * 3).max(1) as f64);

        let mut vol6 = 0.0;
        for &ti in &comp {
            let t = mesh.tris[ti];
            let a = mesh.verts[t[0]] - origin;
            let b = mesh.verts[t[1]] - origin;
            let c = mesh.verts[t[2]] - origin;
            vol6 += a.dot(b.cross(c));
        }
        if vol6 < 0.0 {
            for &ti in &comp {
                mesh.tris[ti].swap(1, 2);
                if mesh.uvs.len() == n {
                    mesh.uvs[ti].swap(1, 2);
                }
                if mesh.tri_surface.len() == n {
                    if let Some(ref mut sr) = mesh.tri_surface[ti] {
                        *sr = sr.flipped();
                    }
                }
            }
        }
    }
}

/// Extract closed directed boundary loops and triangulate every hole up to `max_edges`
/// via 3D Newell-plane ear clipping (with manifold chord check and centroid-fan fallback)
/// so curved & concave holes close cleanly without self-intersecting spikes.
pub fn fill_holes(mesh: &mut Mesh, max_edges: usize) -> usize {
    let keep_mats = mesh.has_materials();
    let keep_parts = mesh.has_parts();
    let mut directed: HashMap<(usize, usize), usize> = HashMap::with_capacity(mesh.tris.len() * 3);
    let mut edge_mat: HashMap<(usize, usize), u16> = if keep_mats {
        HashMap::with_capacity(mesh.tris.len() * 3)
    } else {
        HashMap::new()
    };
    let mut edge_part: HashMap<(usize, usize), u16> = if keep_parts {
        HashMap::with_capacity(mesh.tris.len() * 3)
    } else {
        HashMap::new()
    };
    let mut existing_edges: HashSet<(usize, usize)> = HashSet::with_capacity(mesh.tris.len() * 2);
    for (ti, &t) in mesh.tris.iter().enumerate() {
        for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *directed.entry((u, v)).or_insert(0) += 1;
            if keep_mats {
                edge_mat.insert((u, v), mesh.tri_mat[ti]);
            }
            if keep_parts {
                edge_part.insert((u, v), mesh.tri_part[ti]);
            }
            existing_edges.insert(if u < v { (u, v) } else { (v, u) });
        }
    }

    // Every boundary half-edge (u -> v) without twin (v -> u) requires a fill edge (v -> u).
    let mut next_map: HashMap<usize, Vec<usize>> = HashMap::new();
    for (&(u, v), &cnt) in &directed {
        if cnt == 1 && !directed.contains_key(&(v, u)) {
            next_map.entry(v).or_default().push(u);
        }
    }
    for v in next_map.values_mut() {
        v.sort_unstable();
    }

    let mut used_edges: HashSet<(usize, usize)> = HashSet::new();
    let mut holes_filled = 0usize;
    let keep_colors = mesh.has_colors();

    let mut starts: Vec<usize> = next_map.keys().copied().collect();
    starts.sort_unstable();

    for _round in 0..4 {
        let round_start = holes_filled;
        for &start in &starts {
            let Some(cands) = next_map.get(&start) else {
                continue;
            };
            for &first_next in cands {
                if used_edges.contains(&(start, first_next)) {
                    continue;
                }
                let mut loop_verts = vec![start];
                let mut trail_edges = vec![(start, first_next)];
                let mut prev = start;
                let mut cur = first_next;
                used_edges.insert((start, first_next));

                let mut closed = false;
                for _ in 0..max_edges {
                    if let Some(pos) = loop_verts.iter().position(|&v| v == cur) {
                        // Found a guaranteed-simple vertex-disjoint cycle `loop_verts[pos..]`!
                        // Release any prefix edges `0..pos` so another pass closes the remaining branch
                        // of a figure-8 pinch boundary without ever creating a non-manifold centroid fan.
                        for &e in &trail_edges[..pos] {
                            used_edges.remove(&e);
                        }
                        loop_verts = loop_verts[pos..].to_vec();
                        closed = true;
                        break;
                    }
                    loop_verts.push(cur);
                    let Some(nexts) = next_map.get(&cur) else {
                        break;
                    };
                    // At pinch vertices with >1 outgoing boundary edge, choose the smoothest turn
                    let prev_dir = (mesh.verts[cur] - mesh.verts[prev]).norm();
                    let best_next = nexts
                        .iter()
                        .copied()
                        .filter(|&nv| !used_edges.contains(&(cur, nv)))
                        .max_by(|&a, &b| {
                            let da = (mesh.verts[a] - mesh.verts[cur]).norm().dot(prev_dir);
                            let db = (mesh.verts[b] - mesh.verts[cur]).norm().dot(prev_dir);
                            da.partial_cmp(&db).unwrap_or(Ordering::Equal)
                        });
                    let Some(nxt) = best_next else { break };
                    used_edges.insert((cur, nxt));
                    trail_edges.push((cur, nxt));
                    prev = cur;
                    cur = nxt;
                }
                if !closed {
                    for &e in &trail_edges {
                        used_edges.remove(&e);
                    }
                    continue;
                }

                if !closed || loop_verts.len() < 3 || loop_verts.len() > max_edges {
                    continue;
                }

                let loop_mat = if keep_mats {
                    edge_mat
                        .get(&(loop_verts[1], loop_verts[0]))
                        .copied()
                        .unwrap_or(0)
                } else {
                    0
                };
                let loop_part = if keep_parts {
                    edge_part
                        .get(&(loop_verts[1], loop_verts[0]))
                        .copied()
                        .unwrap_or(0)
                } else {
                    0
                };

                if loop_verts.len() == 3 {
                    mesh.tris
                        .push([loop_verts[0], loop_verts[1], loop_verts[2]]);
                    if !mesh.uvs.is_empty() {
                        mesh.uvs.push([crate::math::Vec2::ZERO; 3]);
                    }
                    if keep_mats {
                        mesh.tri_mat.push(loop_mat);
                    }
                    if keep_parts {
                        mesh.tri_part.push(loop_part);
                    }
                    holes_filled += 1;
                    continue;
                }

                // Try ear-clipping on best-fit Newell plane (no new vertices, handles concave holes!)
                if let Some(ear_tris) =
                    triangulate_loop_ear_clip(&mesh.verts, &loop_verts, &existing_edges)
                {
                    for tri in ear_tris {
                        for (u, v) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                            existing_edges.insert(if u < v { (u, v) } else { (v, u) });
                        }
                        mesh.tris.push(tri);
                        if !mesh.uvs.is_empty() {
                            mesh.uvs.push([crate::math::Vec2::ZERO; 3]);
                        }
                        if keep_mats {
                            mesh.tri_mat.push(loop_mat);
                        }
                        if keep_parts {
                            mesh.tri_part.push(loop_part);
                        }
                    }
                } else {
                    // Fallback: centroid fan triangulation (guaranteed strictly manifold cap with 0 chords)
                    let mut sum = Vec3::ZERO;
                    let mut col_sum = [0.0f32; 4];
                    for &vi in &loop_verts {
                        sum = sum + mesh.verts[vi];
                        if keep_colors {
                            for k in 0..4 {
                                col_sum[k] += mesh.colors[vi][k];
                            }
                        }
                    }
                    let center = sum / (loop_verts.len() as f64);
                    let c_idx = mesh.verts.len();
                    mesh.verts.push(center);
                    if keep_colors {
                        let inv_m = 1.0 / loop_verts.len() as f32;
                        mesh.colors.push([
                            col_sum[0] * inv_m,
                            col_sum[1] * inv_m,
                            col_sum[2] * inv_m,
                            col_sum[3] * inv_m,
                        ]);
                    }
                    let m = loop_verts.len();
                    for k in 0..m {
                        let v0 = loop_verts[k];
                        let v1 = loop_verts[(k + 1) % m];
                        mesh.tris.push([v0, v1, c_idx]);
                        if !mesh.uvs.is_empty() {
                            mesh.uvs.push([crate::math::Vec2::ZERO; 3]);
                        }
                        if keep_mats {
                            mesh.tri_mat.push(loop_mat);
                        }
                        if keep_parts {
                            mesh.tri_part.push(loop_part);
                        }
                    }
                }
                holes_filled += 1;
            }
        }
        if holes_filled == round_start {
            break;
        }
    }

    if holes_filled > 0 {
        fix_normals(mesh);
    }
    holes_filled
}

fn triangulate_loop_ear_clip(
    verts: &[Vec3],
    loop_verts: &[usize],
    existing_edges: &HashSet<(usize, usize)>,
) -> Option<Vec<[usize; 3]>> {
    let m = loop_verts.len();
    if m < 3 {
        return None;
    }
    // Reject loops with repeated vertices (figure-8 pinch loops need centroid or split)
    let mut uniq = HashSet::with_capacity(m);
    for &vi in loop_verts {
        if !uniq.insert(vi) {
            return None;
        }
    }

    // Best-fit plane normal via Newell's method
    let mut n = Vec3::ZERO;
    for i in 0..m {
        let a = verts[loop_verts[i]];
        let b = verts[loop_verts[(i + 1) % m]];
        n.x += (a.y - b.y) * (a.z + b.z);
        n.y += (a.z - b.z) * (a.x + b.x);
        n.z += (a.x - b.x) * (a.y + b.y);
    }
    if n.len_sq() < 1e-12 {
        return None;
    }
    n = n.norm();
    let up = if n.z.abs() < 0.9 {
        Vec3::new(0.0, 0.0, 1.0)
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let u_ax = up.cross(n).norm();
    let v_ax = n.cross(u_ax).norm();

    let mut pts2: Vec<(f64, f64)> = loop_verts
        .iter()
        .map(|&vi| (verts[vi].dot(u_ax), verts[vi].dot(v_ax)))
        .collect();

    // Ensure positive (CCW) 2D signed area for ear test
    let mut area2 = 0.0;
    for i in 0..m {
        let (x0, y0) = pts2[i];
        let (x1, y1) = pts2[(i + 1) % m];
        area2 += x0 * y1 - x1 * y0;
    }
    if area2.abs() < 1e-10 {
        return None;
    }
    if area2 < 0.0 {
        for p in &mut pts2 {
            p.1 = -p.1;
        }
    }

    let cross2 = |a: (f64, f64), b: (f64, f64), c: (f64, f64)| -> f64 {
        (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
    };
    let pt_in_tri = |p: (f64, f64), a: (f64, f64), b: (f64, f64), c: (f64, f64)| -> bool {
        let c1 = cross2(a, b, p);
        let c2 = cross2(b, c, p);
        let c3 = cross2(c, a, p);
        c1 >= -1e-9 && c2 >= -1e-9 && c3 >= -1e-9
    };

    let mut poly: Vec<usize> = (0..m).collect();
    let mut out_tris: Vec<[usize; 3]> = Vec::with_capacity(m - 2);
    let mut chord_set: HashSet<(usize, usize)> = existing_edges.clone();

    while poly.len() > 3 {
        let len = poly.len();
        let mut best_ear: Option<(usize, f64)> = None;

        for i in 0..len {
            let ip = poly[(i + len - 1) % len];
            let ic = poly[i];
            let inx = poly[(i + 1) % len];

            let vp = loop_verts[ip];
            let vc = loop_verts[ic];
            let vn = loop_verts[inx];

            // Disallow creating a chord edge that already exists in the mesh (would create NM edge!)
            let chord = if vp < vn { (vp, vn) } else { (vn, vp) };
            if chord_set.contains(&chord) {
                continue;
            }

            let a = pts2[ip];
            let b = pts2[ic];
            let c = pts2[inx];
            let cr = cross2(a, b, c);
            if cr <= 1e-9 {
                continue; // Reflex or collinear vertex
            }

            // Ensure no other polygon vertex lies inside ear (a, b, c)
            let mut empty = true;
            for &other in &poly {
                if other == ip || other == ic || other == inx {
                    continue;
                }
                if pt_in_tri(pts2[other], a, b, c) {
                    empty = false;
                    break;
                }
            }
            if !empty {
                continue;
            }

            // Prefer short chords with good triangle aspect ratio in 3D
            let e_ab = verts[vc] - verts[vp];
            let e_bc = verts[vn] - verts[vc];
            let e_ca = verts[vp] - verts[vn];
            let area3 = 0.5 * e_ab.cross(verts[vn] - verts[vp]).len();
            let perim2 = e_ab.len_sq() + e_bc.len_sq() + e_ca.len_sq();
            if area3 < 1e-10 {
                continue;
            }
            let score = area3 / perim2.max(1e-12);
            if best_ear.map_or(true, |(_, bs)| score > bs) {
                best_ear = Some((i, score));
            }
        }

        let Some((ear_i, _)) = best_ear else {
            return None; // Fall back to centroid fan
        };
        let ip = poly[(ear_i + len - 1) % len];
        let ic = poly[ear_i];
        let inx = poly[(ear_i + 1) % len];
        let vp = loop_verts[ip];
        let vc = loop_verts[ic];
        let vn = loop_verts[inx];
        out_tris.push([vp, vc, vn]);
        let chord = if vp < vn { (vp, vn) } else { (vn, vp) };
        chord_set.insert(chord);
        poly.remove(ear_i);
    }

    if poly.len() == 3 {
        let tri = [
            loop_verts[poly[0]],
            loop_verts[poly[1]],
            loop_verts[poly[2]],
        ];
        let area3 = 0.5
            * (verts[tri[1]] - verts[tri[0]])
                .cross(verts[tri[2]] - verts[tri[0]])
                .len();
        if area3 < 1e-10 {
            return None;
        }
        out_tris.push(tri);
    }
    Some(out_tris)
}

/// Normalize scale (optional `target_height` in meters), center XY at origin, and snap bottom to `z = 0`.
pub fn normalize(mesh: &mut Mesh, target_height: Option<f64>, center_xy: bool, ground_z: bool) {
    let bb = mesh.aabb();
    if !bb.is_valid() {
        return;
    }
    let sz = bb.size();
    let scale = match target_height {
        Some(h) if h > 1e-6 && sz.z > 1e-6 => h / sz.z,
        Some(h) if h > 1e-6 => {
            let m = sz.x.max(sz.y).max(1e-6);
            h / m
        }
        _ => 1.0,
    };

    let c = bb.center();
    let shift = Vec3::new(
        if center_xy { -c.x } else { 0.0 },
        if center_xy { -c.y } else { 0.0 },
        if ground_z { -bb.min.z } else { 0.0 },
    );
    for v in &mut mesh.verts {
        *v = (*v + shift) * scale;
    }
    mesh.translate_surfaces(shift);
    mesh.scale_surfaces_uniform(scale);
}

#[derive(Clone, Copy)]
struct CollapseCandidate {
    cost: f64,
    u: usize,
    v: usize,
    ver_u: u32,
    ver_v: u32,
    pos: Vec3,
}

impl PartialEq for CollapseCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cost == other.cost
    }
}
impl Eq for CollapseCandidate {}
impl Ord for CollapseCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .partial_cmp(&self.cost)
            .unwrap_or(Ordering::Equal)
    }
}
impl PartialOrd for CollapseCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Garland-Heckbert Quadric Error Metric (QEM) edge-collapse decimation.
/// Reduces `mesh` toward `target_tris` while preserving silhouette, boundary edges,
/// manifoldness, and preventing triangle fold-overs.
pub fn decimate_qem(mesh: &mut Mesh, target_tris: usize) {
    let target_tris = target_tris.max(4);
    if mesh.tris.len() <= target_tris {
        return;
    }

    let nv = mesh.verts.len();
    let nt = mesh.tris.len();

    let mut verts = mesh.verts.clone();
    let keep_colors = mesh.has_colors();
    let mut colors = if keep_colors {
        mesh.colors.clone()
    } else {
        Vec::new()
    };
    let keep_mats = mesh.has_materials();
    let tri_mat = if keep_mats {
        mesh.tri_mat.clone()
    } else {
        Vec::new()
    };
    let keep_parts = mesh.has_parts();
    let tri_part = if keep_parts {
        mesh.tri_part.clone()
    } else {
        Vec::new()
    };
    let mut tris = mesh.tris.clone();
    let mut tri_alive = vec![true; nt];
    let mut vert_alive = vec![true; nv];
    let mut vert_ver = vec![0u32; nv];
    let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut quadrics = vec![SymMat4::zero(); nv];

    // Count undirected edges to detect boundary edges
    let mut edge_cnt: HashMap<(usize, usize), usize> = HashMap::with_capacity(nt * 2);
    for (ti, &t) in tris.iter().enumerate() {
        let a = verts[t[0]];
        let b = verts[t[1]];
        let c = verts[t[2]];
        let n = (b - a).cross(c - a).norm();
        if n.len_sq() > 1e-12 {
            let d = -n.dot(a);
            let q = SymMat4::from_plane(n.x, n.y, n.z, d);
            for &vi in &t {
                quadrics[vi] = quadrics[vi].add(&q);
            }
        }
        for &vi in &t {
            vert_tris[vi].push(ti);
        }
        for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let k = if u < v { (u, v) } else { (v, u) };
            *edge_cnt.entry(k).or_insert(0) += 1;
        }
    }

    // Detect material-seam & part-seam vertices so multi-material / multi-part borders stay sharp
    let mut is_mat_seam = vec![false; nv];
    if keep_mats || keep_parts {
        for vi in 0..nv {
            if let Some(&first_ti) = vert_tris[vi].first() {
                let mat_seam = keep_mats
                    && vert_tris[vi]
                        .iter()
                        .any(|&ti| tri_mat[ti] != tri_mat[first_ti]);
                let part_seam = keep_parts
                    && vert_tris[vi]
                        .iter()
                        .any(|&ti| tri_part[ti] != tri_part[first_ti]);
                if mat_seam || part_seam {
                    is_mat_seam[vi] = true;
                }
            }
        }
    }

    // Add strong perpendicular preservation planes along boundary edges
    let mut is_boundary_vert = vec![false; nv];
    for (&(u, v), &cnt) in &edge_cnt {
        if cnt == 1 {
            is_boundary_vert[u] = true;
            is_boundary_vert[v] = true;
            let e = (verts[v] - verts[u]).norm();
            // Pick arbitrary perpendicular plane weighted 25x
            let up = if e.z.abs() < 0.9 {
                Vec3::new(0.0, 0.0, 1.0)
            } else {
                Vec3::new(1.0, 0.0, 0.0)
            };
            let n = e.cross(up).norm();
            let d = -n.dot(verts[u]);
            let q = SymMat4::from_plane(n.x, n.y, n.z, d).scale(25.0);
            quadrics[u] = quadrics[u].add(&q);
            quadrics[v] = quadrics[v].add(&q);
        }
    }

    let diag = mesh.aabb().size().len().max(1e-5);
    let diag2 = diag * diag;

    let make_candidate = |u: usize,
                          v: usize,
                          verts: &[Vec3],
                          tris: &[[usize; 3]],
                          tri_alive: &[bool],
                          vert_tris: &[Vec<usize>],
                          quadrics: &[SymMat4],
                          vert_ver: &[u32],
                          is_b: &[bool],
                          is_ms: &[bool]|
     -> CollapseCandidate {
        let q = quadrics[u].add(&quadrics[v]);
        let mid = (verts[u] + verts[v]) * 0.5;
        let (pos, raw_cost) = if let Some(opt) = q.solve_optimal() {
            // Clamp wild optimal points that jump far outside edge segment
            let edge_len = (verts[v] - verts[u]).len().max(1e-6);
            if (opt - mid).len() <= edge_len * 1.5 {
                (opt, q.eval(opt).max(0.0))
            } else {
                let c0 = q.eval(verts[u]).max(0.0);
                let c1 = q.eval(verts[v]).max(0.0);
                let cm = q.eval(mid).max(0.0);
                if cm <= c0 && cm <= c1 {
                    (mid, cm)
                } else if c0 <= c1 {
                    (verts[u], c0)
                } else {
                    (verts[v], c1)
                }
            }
        } else {
            let c0 = q.eval(verts[u]).max(0.0);
            let c1 = q.eval(verts[v]).max(0.0);
            let cm = q.eval(mid).max(0.0);
            if cm <= c0 && cm <= c1 {
                (mid, cm)
            } else if c0 <= c1 {
                (verts[u], c0)
            } else {
                (verts[v], c1)
            }
        };
        let mult = match extract_live_qem_features(
            verts,
            tris,
            tri_alive,
            vert_tris,
            u,
            v,
            pos,
            raw_cost,
            diag,
            is_b[u] || is_b[v],
        ) {
            Some(feat) => score_qem_multiplier(&feat),
            None => 1e4, // Currently folds/degenerates 1-ring; defer behind valid collapses
        };
        let mut cost = (raw_cost / diag2 + 1e-10) * mult;
        if is_b[u] != is_b[v] {
            cost += 1e3; // strongly discourage collapsing interior onto boundary
        }
        if is_ms[u] != is_ms[v] {
            cost += 0.25; // discourage drifting material seams across multi-material parts
        }
        CollapseCandidate {
            cost,
            u,
            v,
            ver_u: vert_ver[u],
            ver_v: vert_ver[v],
            pos,
        }
    };

    let mut heap = BinaryHeap::with_capacity(edge_cnt.len() * 2);
    for &(u, v) in edge_cnt.keys() {
        heap.push(make_candidate(
            u,
            v,
            &verts,
            &tris,
            &tri_alive,
            &vert_tris,
            &quadrics,
            &vert_ver,
            &is_boundary_vert,
            &is_mat_seam,
        ));
    }

    let mut alive_tris = nt;
    while alive_tris > target_tris {
        let Some(cand) = heap.pop() else { break };
        let u = cand.u;
        let v = cand.v;
        if !vert_alive[u] || !vert_alive[v] || u == v {
            continue;
        }
        if cand.ver_u != vert_ver[u] || cand.ver_v != vert_ver[v] {
            continue;
        }

        // Link condition check: for manifold preservation, vertices shared by u and v's 1-rings
        // must ONLY be the opposite vertices of triangles containing edge (u, v).
        let mut u_nbrs: HashSet<usize> = HashSet::new();
        let mut v_nbrs: HashSet<usize> = HashSet::new();
        let mut shared_tris: Vec<usize> = Vec::new();
        for &ti in &vert_tris[u] {
            if !tri_alive[ti] {
                continue;
            }
            let t = tris[ti];
            let has_v = t[0] == v || t[1] == v || t[2] == v;
            if has_v {
                shared_tris.push(ti);
            }
            for &x in &t {
                if x != u {
                    u_nbrs.insert(x);
                }
            }
        }
        if shared_tris.is_empty() || shared_tris.len() > 2 {
            continue;
        }
        for &ti in &vert_tris[v] {
            if !tri_alive[ti] {
                continue;
            }
            for &x in &tris[ti] {
                if x != v {
                    v_nbrs.insert(x);
                }
            }
        }
        let common_nbrs = u_nbrs.intersection(&v_nbrs).count();
        if common_nbrs != shared_tris.len() {
            continue;
        }

        // Check normal flip / fold-over on all surviving adjacent triangles
        let mut flip = false;
        for &ti in vert_tris[u].iter().chain(vert_tris[v].iter()) {
            if !tri_alive[ti] || shared_tris.contains(&ti) {
                continue;
            }
            let t = tris[ti];
            let old_n = (verts[t[1]] - verts[t[0]])
                .cross(verts[t[2]] - verts[t[0]])
                .norm();
            let p0 = if t[0] == u || t[0] == v {
                cand.pos
            } else {
                verts[t[0]]
            };
            let p1 = if t[1] == u || t[1] == v {
                cand.pos
            } else {
                verts[t[1]]
            };
            let p2 = if t[2] == u || t[2] == v {
                cand.pos
            } else {
                verts[t[2]]
            };
            let new_cross = (p1 - p0).cross(p2 - p0);
            let new_len = new_cross.len();
            if new_len < 2e-9 || (new_cross / new_len).dot(old_n) < 0.2 {
                flip = true;
                break;
            }
        }
        if flip {
            continue;
        }

        // Commit collapse: merge v into u at cand.pos
        if keep_colors {
            for k in 0..4 {
                colors[u][k] = 0.5 * (colors[u][k] + colors[v][k]);
            }
        }
        verts[u] = cand.pos;
        quadrics[u] = quadrics[u].add(&quadrics[v]);
        is_boundary_vert[u] = is_boundary_vert[u] || is_boundary_vert[v];
        is_mat_seam[u] = is_mat_seam[u] || is_mat_seam[v];
        vert_alive[v] = false;
        vert_ver[u] = vert_ver[u].wrapping_add(1);

        for &ti in &shared_tris {
            if tri_alive[ti] {
                tri_alive[ti] = false;
                alive_tris -= 1;
            }
        }

        let v_list = std::mem::take(&mut vert_tris[v]);
        for ti in v_list {
            if !tri_alive[ti] {
                continue;
            }
            for idx in tris[ti].iter_mut() {
                if *idx == v {
                    *idx = u;
                }
            }
            if tris[ti][0] == tris[ti][1]
                || tris[ti][1] == tris[ti][2]
                || tris[ti][2] == tris[ti][0]
            {
                tri_alive[ti] = false;
                alive_tris -= 1;
            } else {
                vert_tris[u].push(ti);
            }
        }
        vert_tris[u].retain(|&ti| tri_alive[ti]);

        // Re-push incident edges of u
        let mut pushed: HashSet<usize> = HashSet::new();
        for &ti in &vert_tris[u] {
            for &w in &tris[ti] {
                if w != u && vert_alive[w] && pushed.insert(w) {
                    let (a, b) = if u < w { (u, w) } else { (w, u) };
                    heap.push(make_candidate(
                        a,
                        b,
                        &verts,
                        &tris,
                        &tri_alive,
                        &vert_tris,
                        &quadrics,
                        &vert_ver,
                        &is_boundary_vert,
                        &is_mat_seam,
                    ));
                }
            }
        }
    }

    let mut out_tris = Vec::with_capacity(alive_tris);
    let mut out_mats = if keep_mats {
        Vec::with_capacity(alive_tris)
    } else {
        Vec::new()
    };
    let mut out_parts = if keep_parts {
        Vec::with_capacity(alive_tris)
    } else {
        Vec::new()
    };
    for (ti, t) in tris.into_iter().enumerate() {
        if tri_alive[ti] {
            out_tris.push(t);
            if keep_mats {
                out_mats.push(tri_mat[ti]);
            }
            if keep_parts {
                out_parts.push(tri_part[ti]);
            }
        }
    }
    mesh.verts = verts;
    mesh.tris = out_tris;
    mesh.uvs.clear(); // UVs should be re-packed after decimation
    mesh.tri_mat = out_mats;
    mesh.tri_part = out_parts;
    mesh.colors = colors;
    compact_unused_verts(mesh);
}

#[cfg(test)]
mod winding_tests {
    use super::*;

    #[test]
    fn normal_repair_connects_split_glb_corners() {
        let points = [
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];
        let mut mesh = Mesh::new("split tetrahedron");
        let outward = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
        for (i, face) in outward.iter().enumerate() {
            let start = mesh.verts.len();
            mesh.verts.extend(face.iter().map(|&v| points[v]));
            let mut emitted = [start, start + 1, start + 2];
            if i == 0 {
                emitted.swap(1, 2);
            }
            mesh.tris.push(emitted);
        }
        fix_normals(&mut mesh);
        let center = Vec3::new(0.25, 0.25, 0.25);
        assert_eq!(mesh.verts.len(), 12);
        for t in mesh.tris {
            let [a, b, c] = t.map(|v| mesh.verts[v]);
            assert!((b - a).cross(c - a).dot(a - center) > 0.0);
        }
    }
}
