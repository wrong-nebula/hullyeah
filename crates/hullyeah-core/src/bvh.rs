//! Pure-Rust binned-SAH binary AABB BVH over triangle meshes for closest-point projection & raycasting.

use crate::math::{Aabb, Vec3};
use crate::mesh::Mesh;

struct SmallStack {
    buf: [usize; 128],
    len: usize,
    overflow: Vec<usize>,
}

impl SmallStack {
    #[inline]
    fn new(root: usize) -> Self {
        let mut s = Self { buf: [0; 128], len: 1, overflow: Vec::new() };
        s.buf[0] = root;
        s
    }
    #[inline]
    fn push(&mut self, v: usize) {
        if self.len < 128 {
            self.buf[self.len] = v;
            self.len += 1;
        } else {
            self.overflow.push(v);
        }
    }
    #[inline]
    fn pop(&mut self) -> Option<usize> {
        if let Some(v) = self.overflow.pop() {
            return Some(v);
        }
        if self.len > 0 {
            self.len -= 1;
            Some(self.buf[self.len])
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
struct BvhTri {
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    n0: Vec3,
    n1: Vec3,
    n2: Vec3,
    centroid: Vec3,
    aabb: Aabb,
    tri_idx: usize,
}

struct BvhNode {
    aabb: Aabb,
    left: usize,
    right: usize,
    start: usize,
    count: usize,
}

/// Split self-intersection counts separating within-shell defects from cross-component overlaps.
#[derive(Debug, Clone, Default)]
pub struct SelfIntersectionSplit {
    pub total_pairs: usize,
    pub within_pairs: usize,
    pub cross_pairs: usize,
    pub intersecting_faces: usize,
    /// Unique unordered `(comp_a, comp_b)` component pairs that interpenetrate (links contact graph).
    pub cross_edges: Vec<(usize, usize)>,
}

pub struct TriBvh {
    tris: Vec<BvhTri>,
    nodes: Vec<BvhNode>,
}

impl TriBvh {
    pub fn build(mesh: &Mesh) -> Self {
        let mut v_norms = vec![Vec3::ZERO; mesh.verts.len()];
        for &t in &mesh.tris {
            let n = (mesh.verts[t[1]] - mesh.verts[t[0]]).cross(mesh.verts[t[2]] - mesh.verts[t[0]]);
            v_norms[t[0]] = v_norms[t[0]] + n;
            v_norms[t[1]] = v_norms[t[1]] + n;
            v_norms[t[2]] = v_norms[t[2]] + n;
        }
        for n in &mut v_norms {
            *n = if n.len_sq() > 1e-18 { n.norm() } else { Vec3::new(0.0, 0.0, 1.0) };
        }

        let mut tris = Vec::with_capacity(mesh.tris.len());
        for (ti, &t) in mesh.tris.iter().enumerate() {
            let v0 = mesh.verts[t[0]];
            let v1 = mesh.verts[t[1]];
            let v2 = mesh.verts[t[2]];
            let mut bb = Aabb::empty();
            bb.expand(v0);
            bb.expand(v1);
            bb.expand(v2);
            tris.push(BvhTri {
                v0,
                v1,
                v2,
                n0: v_norms[t[0]],
                n1: v_norms[t[1]],
                n2: v_norms[t[2]],
                centroid: (v0 + v1 + v2) * (1.0 / 3.0),
                aabb: bb,
                tri_idx: ti,
            });
        }

        let mut nodes = Vec::with_capacity(tris.len().max(1) * 2);
        if !tris.is_empty() {
            let n = tris.len();
            build_node(&mut tris, &mut nodes, 0, n);
        }
        Self { tris, nodes }
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Count pairs of non-adjacent self-intersecting triangles via BVH AABB pruning +
    /// exact edge-vs-triangle Möller–Trumbore piercing test.
    /// Stops early once `max_limit` (if > 0) intersecting pairs are found.
    pub fn count_self_intersections(&self, mesh: &Mesh, max_limit: usize) -> usize {
        self.collect_self_intersections(mesh, max_limit, None)
    }

    /// Return all triangle indices participating in at least one non-adjacent self-intersection.
    pub fn self_intersecting_tris(&self, mesh: &Mesh) -> Vec<usize> {
        let mut hit = vec![false; mesh.tris.len()];
        self.collect_self_intersections(mesh, 0, Some(&mut hit));
        hit.into_iter()
            .enumerate()
            .filter_map(|(i, b)| if b { Some(i) } else { None })
            .collect()
    }

    /// Split non-adjacent self-intersections into within-component vs. cross-component pairs,
    /// also returning unique `(comp_a, comp_b)` piercing edges for the spatial contact graph.
    pub fn count_self_intersections_split(
        &self,
        mesh: &Mesh,
        tri_comp: &[usize],
        max_limit: usize,
    ) -> SelfIntersectionSplit {
        let mut out = SelfIntersectionSplit::default();
        if self.nodes.is_empty() || mesh.tris.len() < 2 || tri_comp.len() != mesh.tris.len() {
            return out;
        }
        let mut hit = vec![false; mesh.tris.len()];
        let mut stack_buf: Vec<usize> = Vec::with_capacity(128);
        let mut cross_edges: Vec<(usize, usize)> = Vec::new();

        'outer: for (ti, &t1) in mesh.tris.iter().enumerate() {
            let a0 = mesh.verts[t1[0]];
            let a1 = mesh.verts[t1[1]];
            let a2 = mesh.verts[t1[2]];
            let mut bb = Aabb::empty();
            bb.expand(a0);
            bb.expand(a1);
            bb.expand(a2);
            let ca = tri_comp[ti];

            stack_buf.clear();
            stack_buf.push(0);
            while let Some(ni) = stack_buf.pop() {
                let node = &self.nodes[ni];
                if !aabb_overlaps(&node.aabb, &bb) {
                    continue;
                }
                if node.count > 0 {
                    for bt in &self.tris[node.start..node.start + node.count] {
                        let tj = bt.tri_idx;
                        if tj <= ti || !aabb_overlaps(&bt.aabb, &bb) {
                            continue;
                        }
                        let t2 = mesh.tris[tj];
                        if t1[0] == t2[0]
                            || t1[0] == t2[1]
                            || t1[0] == t2[2]
                            || t1[1] == t2[0]
                            || t1[1] == t2[1]
                            || t1[1] == t2[2]
                            || t1[2] == t2[0]
                            || t1[2] == t2[1]
                            || t1[2] == t2[2]
                        {
                            continue;
                        }
                        if tri_tri_intersect_strict(a0, a1, a2, bt.v0, bt.v1, bt.v2) {
                            out.total_pairs += 1;
                            hit[ti] = true;
                            hit[tj] = true;
                            let cb = tri_comp[tj];
                            if ca == cb {
                                out.within_pairs += 1;
                            } else {
                                out.cross_pairs += 1;
                                let edge = if ca < cb { (ca, cb) } else { (cb, ca) };
                                cross_edges.push(edge);
                            }
                            if max_limit > 0 && out.total_pairs >= max_limit {
                                break 'outer;
                            }
                        }
                    }
                } else {
                    stack_buf.push(node.left);
                    stack_buf.push(node.right);
                }
            }
        }
        cross_edges.sort_unstable();
        cross_edges.dedup();
        out.intersecting_faces = hit.into_iter().filter(|&b| b).count();
        out.cross_edges = cross_edges;
        out
    }

    /// Bounded closest-point search returning `(other_comp, dist_sq)` for any triangle belonging to
    /// a different component (`tri_comp[ti] != my_comp`) within `max_dist_sq`.
    pub fn closest_point_other_comp(
        &self,
        p: Vec3,
        my_comp: usize,
        tri_comp: &[usize],
        max_dist_sq: f64,
    ) -> Option<(usize, f64)> {
        if self.nodes.is_empty() || tri_comp.is_empty() {
            return None;
        }
        let mut best_d2 = max_dist_sq;
        let mut best_comp: Option<usize> = None;

        let mut stack = SmallStack::new(0);
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni];
            if aabb_dist_sq(&node.aabb, p) > best_d2 {
                continue;
            }
            if node.count > 0 {
                for t in &self.tris[node.start..node.start + node.count] {
                    let c = tri_comp[t.tri_idx];
                    if c == my_comp {
                        continue;
                    }
                    let (q, _, _, _) = closest_pt_on_tri(p, t.v0, t.v1, t.v2);
                    let d2 = (q - p).len_sq();
                    if d2 <= best_d2 {
                        best_d2 = d2;
                        best_comp = Some(c);
                    }
                }
            } else {
                let d_l = aabb_dist_sq(&self.nodes[node.left].aabb, p);
                let d_r = aabb_dist_sq(&self.nodes[node.right].aabb, p);
                if d_l < d_r {
                    if d_r <= best_d2 { stack.push(node.right); }
                    if d_l <= best_d2 { stack.push(node.left); }
                } else {
                    if d_l <= best_d2 { stack.push(node.left); }
                    if d_r <= best_d2 { stack.push(node.right); }
                }
            }
        }
        best_comp.map(|c| (c, best_d2))
    }

    /// Exact squared distance from `p` to the closest triangle where `tri_mask[tri_idx]` is true.
    pub fn closest_dist_sq_in_mask(&self, p: Vec3, tri_mask: &[bool]) -> Option<f64> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut best_d2 = f64::INFINITY;
        let mut stack = SmallStack::new(0);
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni];
            if aabb_dist_sq(&node.aabb, p) >= best_d2 {
                continue;
            }
            if node.count > 0 {
                for t in &self.tris[node.start..node.start + node.count] {
                    if !tri_mask[t.tri_idx] {
                        continue;
                    }
                    let (q, _, _, _) = closest_pt_on_tri(p, t.v0, t.v1, t.v2);
                    let d2 = (q - p).len_sq();
                    if d2 < best_d2 {
                        best_d2 = d2;
                    }
                }
            } else {
                let d_l = aabb_dist_sq(&self.nodes[node.left].aabb, p);
                let d_r = aabb_dist_sq(&self.nodes[node.right].aabb, p);
                if d_l < d_r {
                    if d_r < best_d2 { stack.push(node.right); }
                    if d_l < best_d2 { stack.push(node.left); }
                } else {
                    if d_l < best_d2 { stack.push(node.left); }
                    if d_r < best_d2 { stack.push(node.right); }
                }
            }
        }
        if best_d2.is_finite() { Some(best_d2) } else { None }
    }

    fn collect_self_intersections(
        &self,
        mesh: &Mesh,
        max_limit: usize,
        mut mark: Option<&mut [bool]>,
    ) -> usize {
        if self.nodes.is_empty() || mesh.tris.len() < 2 {
            return 0;
        }
        let mut count = 0usize;
        let mut stack_buf: Vec<usize> = Vec::with_capacity(128);

        for (ti, &t1) in mesh.tris.iter().enumerate() {
            let a0 = mesh.verts[t1[0]];
            let a1 = mesh.verts[t1[1]];
            let a2 = mesh.verts[t1[2]];
            let mut bb = Aabb::empty();
            bb.expand(a0);
            bb.expand(a1);
            bb.expand(a2);

            stack_buf.clear();
            stack_buf.push(0);
            while let Some(ni) = stack_buf.pop() {
                let node = &self.nodes[ni];
                if !aabb_overlaps(&node.aabb, &bb) {
                    continue;
                }
                if node.count > 0 {
                    for bt in &self.tris[node.start..node.start + node.count] {
                        let tj = bt.tri_idx;
                        if tj <= ti {
                            continue;
                        }
                        if !aabb_overlaps(&bt.aabb, &bb) {
                            continue;
                        }
                        let t2 = mesh.tris[tj];
                        if t1[0] == t2[0]
                            || t1[0] == t2[1]
                            || t1[0] == t2[2]
                            || t1[1] == t2[0]
                            || t1[1] == t2[1]
                            || t1[1] == t2[2]
                            || t1[2] == t2[0]
                            || t1[2] == t2[1]
                            || t1[2] == t2[2]
                        {
                            continue;
                        }
                        if tri_tri_intersect_strict(a0, a1, a2, bt.v0, bt.v1, bt.v2) {
                            count += 1;
                            if let Some(ref mut m) = mark {
                                m[ti] = true;
                                m[tj] = true;
                            }
                            if max_limit > 0 && count >= max_limit {
                                return count;
                            }
                        }
                    }
                } else {
                    stack_buf.push(node.left);
                    stack_buf.push(node.right);
                }
            }
        }
        count
    }

    /// Exact closest point on the mesh: returns `(point, smooth_normal, tri_idx, dist_sq)`.
    pub fn closest_point(&self, p: Vec3) -> Option<(Vec3, Vec3, usize, f64)> {
        self.closest_point_bary(p).map(|(pt, n, ti, _, d2)| (pt, n, ti, d2))
    }

    /// Exact closest point with barycentric weights `[w0, w1, w2]` on `tri_idx`.
    pub fn closest_point_bary(&self, p: Vec3) -> Option<(Vec3, Vec3, usize, [f64; 3], f64)> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut best_d2 = f64::INFINITY;
        let mut best_pt = p;
        let mut best_n = Vec3::new(0.0, 0.0, 1.0);
        let mut best_ti = 0usize;
        let mut best_bary = [1.0, 0.0, 0.0];

        let mut stack = SmallStack::new(0);
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni];
            if aabb_dist_sq(&node.aabb, p) >= best_d2 {
                continue;
            }
            if node.count > 0 {
                for t in &self.tris[node.start..node.start + node.count] {
                    let (q, u, v, w) = closest_pt_on_tri(p, t.v0, t.v1, t.v2);
                    let d2 = (q - p).len_sq();
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_pt = q;
                        let n = t.n0 * u + t.n1 * v + t.n2 * w;
                        best_n = if n.len_sq() > 1e-18 { n.norm() } else { Vec3::new(0.0, 0.0, 1.0) };
                        best_ti = t.tri_idx;
                        best_bary = [u, v, w];
                    }
                }
            } else {
                let d_l = aabb_dist_sq(&self.nodes[node.left].aabb, p);
                let d_r = aabb_dist_sq(&self.nodes[node.right].aabb, p);
                if d_l < d_r {
                    if d_r < best_d2 { stack.push(node.right); }
                    if d_l < best_d2 { stack.push(node.left); }
                } else {
                    if d_l < best_d2 { stack.push(node.left); }
                    if d_r < best_d2 { stack.push(node.right); }
                }
            }
        }

        if best_d2.is_finite() {
            Some((best_pt, best_n, best_ti, best_bary, best_d2))
        } else {
            None
        }
    }

    /// Closest ray-triangle intersection in `[t_min, t_max]`. Returns `(t, smooth_normal, tri_idx)`.
    pub fn ray_hit(&self, orig: Vec3, dir: Vec3, t_min: f64, t_max: f64) -> Option<(f64, Vec3, usize)> {
        self.ray_hit_bary(orig, dir, t_min, t_max).map(|(t, n, ti, _)| (t, n, ti))
    }

    /// Closest ray-triangle intersection with barycentric weights `[w0, w1, w2]` on `tri_idx`.
    /// Traverses near child before far child for faster early pruning.
    pub fn ray_hit_bary(&self, orig: Vec3, dir: Vec3, t_min: f64, t_max: f64) -> Option<(f64, Vec3, usize, [f64; 3])> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_dir = Vec3::new(
            if dir.x.abs() > 1e-12 { 1.0 / dir.x } else { 1e12 },
            if dir.y.abs() > 1e-12 { 1.0 / dir.y } else { 1e12 },
            if dir.z.abs() > 1e-12 { 1.0 / dir.z } else { 1e12 },
        );
        let mut best_t = t_max;
        let mut best_hit: Option<(f64, Vec3, usize, [f64; 3])> = None;

        if ray_aabb_t(&self.nodes[0].aabb, orig, inv_dir, t_min, best_t).is_none() {
            return None;
        }

        let mut stack = SmallStack::new(0);
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni];
            if ray_aabb_t(&node.aabb, orig, inv_dir, t_min, best_t).is_none() {
                continue;
            }
            if node.count > 0 {
                for t in &self.tris[node.start..node.start + node.count] {
                    if let Some((ht, u, v)) = ray_tri(orig, dir, t.v0, t.v1, t.v2, t_min, best_t) {
                        best_t = ht;
                        let w = 1.0 - u - v;
                        let n = t.n0 * w + t.n1 * u + t.n2 * v;
                        let nh = if n.len_sq() > 1e-18 { n.norm() } else { Vec3::new(0.0, 0.0, 1.0) };
                        best_hit = Some((ht, nh, t.tri_idx, [w, u, v]));
                    }
                }
            } else {
                let tl = ray_aabb_t(&self.nodes[node.left].aabb, orig, inv_dir, t_min, best_t);
                let tr = ray_aabb_t(&self.nodes[node.right].aabb, orig, inv_dir, t_min, best_t);
                match (tl, tr) {
                    (Some(dl), Some(dr)) => {
                        if dl <= dr {
                            stack.push(node.right);
                            stack.push(node.left);
                        } else {
                            stack.push(node.left);
                            stack.push(node.right);
                        }
                    }
                    (Some(_), None) => stack.push(node.left),
                    (None, Some(_)) => stack.push(node.right),
                    (None, None) => {}
                }
            }
        }
        best_hit
    }

    /// Fast boolean occlusion ray test in `[t_min, t_max]` (exits on first hit).
    pub fn any_hit(&self, orig: Vec3, dir: Vec3, t_min: f64, t_max: f64) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let inv_dir = Vec3::new(
            if dir.x.abs() > 1e-12 { 1.0 / dir.x } else { 1e12 },
            if dir.y.abs() > 1e-12 { 1.0 / dir.y } else { 1e12 },
            if dir.z.abs() > 1e-12 { 1.0 / dir.z } else { 1e12 },
        );
        if ray_aabb_t(&self.nodes[0].aabb, orig, inv_dir, t_min, t_max).is_none() {
            return false;
        }
        let mut stack = SmallStack::new(0);
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni];
            if node.count > 0 {
                for t in &self.tris[node.start..node.start + node.count] {
                    if ray_tri(orig, dir, t.v0, t.v1, t.v2, t_min, t_max).is_some() {
                        return true;
                    }
                }
            } else {
                let tl = ray_aabb_t(&self.nodes[node.left].aabb, orig, inv_dir, t_min, t_max);
                let tr = ray_aabb_t(&self.nodes[node.right].aabb, orig, inv_dir, t_min, t_max);
                match (tl, tr) {
                    (Some(dl), Some(dr)) => {
                        if dl <= dr {
                            stack.push(node.right);
                            stack.push(node.left);
                        } else {
                            stack.push(node.left);
                            stack.push(node.right);
                        }
                    }
                    (Some(_), None) => stack.push(node.left),
                    (None, Some(_)) => stack.push(node.right),
                    (None, None) => {}
                }
            }
        }
        false
    }
}

#[inline]
fn aabb_half_area(bb: &Aabb) -> f64 {
    if !bb.is_valid() {
        return 0.0;
    }
    let s = bb.size();
    s.x * s.y + s.y * s.z + s.z * s.x
}

fn build_node(tris: &mut [BvhTri], nodes: &mut Vec<BvhNode>, start: usize, end: usize) -> usize {
    let mut bb = Aabb::empty();
    let mut cbb = Aabb::empty();
    for t in &tris[start..end] {
        bb.expand(t.aabb.min);
        bb.expand(t.aabb.max);
        cbb.expand(t.centroid);
    }
    let idx = nodes.len();
    let count = end - start;
    if count <= 4 {
        nodes.push(BvhNode { aabb: bb, left: 0, right: 0, start, count });
        return idx;
    }

    // 8-bin Surface Area Heuristic (SAH) across all 3 axes
    const BINS: usize = 8;
    let csize = cbb.size();
    let mut best_cost = f64::INFINITY;
    let mut best_axis = 0usize;
    let mut best_split_pos = 0.0_f64;

    for axis in 0..3 {
        let span = csize.get(axis);
        if span < 1e-9 {
            continue;
        }
        let lo = cbb.min.get(axis);
        let scale = BINS as f64 / span;
        let mut bin_bb = [Aabb::empty(); BINS];
        let mut bin_cnt = [0usize; BINS];

        for t in &tris[start..end] {
            let b = (((t.centroid.get(axis) - lo) * scale) as usize).min(BINS - 1);
            bin_cnt[b] += 1;
            bin_bb[b].expand(t.aabb.min);
            bin_bb[b].expand(t.aabb.max);
        }

        let mut left_area = [0.0_f64; BINS - 1];
        let mut left_cnt = [0usize; BINS - 1];
        let mut cur_bb = Aabb::empty();
        let mut cur_c = 0usize;
        for i in 0..(BINS - 1) {
            if bin_cnt[i] > 0 {
                cur_bb.expand(bin_bb[i].min);
                cur_bb.expand(bin_bb[i].max);
                cur_c += bin_cnt[i];
            }
            left_area[i] = aabb_half_area(&cur_bb);
            left_cnt[i] = cur_c;
        }

        let mut cur_r_bb = Aabb::empty();
        let mut cur_rc = 0usize;
        for i in (1..BINS).rev() {
            if bin_cnt[i] > 0 {
                cur_r_bb.expand(bin_bb[i].min);
                cur_r_bb.expand(bin_bb[i].max);
                cur_rc += bin_cnt[i];
            }
            let lc = left_cnt[i - 1];
            if lc > 0 && cur_rc > 0 {
                let cost = lc as f64 * left_area[i - 1] + cur_rc as f64 * aabb_half_area(&cur_r_bb);
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_split_pos = lo + (i as f64) * (span / BINS as f64);
                }
            }
        }
    }

    // Partition in-place around best SAH split; fallback to median if degenerate
    let mut mid = start;
    if best_cost.is_finite() {
        let mut i = start;
        let mut j = end;
        while i < j {
            if tris[i].centroid.get(best_axis) < best_split_pos {
                i += 1;
            } else {
                j -= 1;
                tris.swap(i, j);
            }
        }
        mid = i;
    }
    if mid == start || mid == end {
        let axis = if csize.x >= csize.y && csize.x >= csize.z {
            0
        } else if csize.y >= csize.z {
            1
        } else {
            2
        };
        mid = start + count / 2;
        tris[start..end].select_nth_unstable_by(count / 2, |a, b| {
            a.centroid
                .get(axis)
                .partial_cmp(&b.centroid.get(axis))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    nodes.push(BvhNode { aabb: bb, left: 0, right: 0, start: 0, count: 0 });
    let left = build_node(tris, nodes, start, mid);
    let right = build_node(tris, nodes, mid, end);
    nodes[idx].left = left;
    nodes[idx].right = right;
    idx
}

#[inline]
fn aabb_dist_sq(bb: &Aabb, p: Vec3) -> f64 {
    let dx = (bb.min.x - p.x).max(0.0).max(p.x - bb.max.x);
    let dy = (bb.min.y - p.y).max(0.0).max(p.y - bb.max.y);
    let dz = (bb.min.z - p.z).max(0.0).max(p.z - bb.max.z);
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn ray_aabb_t(bb: &Aabb, orig: Vec3, inv: Vec3, mut tmin: f64, mut tmax: f64) -> Option<f64> {
    let tx1 = (bb.min.x - orig.x) * inv.x;
    let tx2 = (bb.max.x - orig.x) * inv.x;
    tmin = tmin.max(tx1.min(tx2));
    tmax = tmax.min(tx1.max(tx2));
    let ty1 = (bb.min.y - orig.y) * inv.y;
    let ty2 = (bb.max.y - orig.y) * inv.y;
    tmin = tmin.max(ty1.min(ty2));
    tmax = tmax.min(ty1.max(ty2));
    let tz1 = (bb.min.z - orig.z) * inv.z;
    let tz2 = (bb.max.z - orig.z) * inv.z;
    tmin = tmin.max(tz1.min(tz2));
    tmax = tmax.min(tz1.max(tz2));
    if tmax >= tmin { Some(tmin) } else { None }
}

#[inline]
fn ray_tri(orig: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3, t_min: f64, t_max: f64) -> Option<(f64, f64, f64)> {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-12 {
        return None;
    }
    let f = 1.0 / a;
    let s = orig - v0;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * e2.dot(q);
    if t >= t_min && t <= t_max {
        Some((t, u, v))
    } else {
        None
    }
}

/// Exact closest point on triangle `(a, b, c)` returning `(point, bary_a, bary_b, bary_c)`.
pub fn closest_pt_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, f64, f64, f64) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, 1.0, 0.0, 0.0);
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, 0.0, 1.0, 0.0);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (a + ab * v, 1.0 - v, v, 0.0);
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, 0.0, 0.0, 1.0);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (a + ac * w, 1.0 - w, 0.0, w);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (b + (c - b) * w, 0.0, 1.0 - w, w);
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    (a + ab * v + ac * w, u, v, w)
}

#[inline]
fn aabb_overlaps(a: &Aabb, b: &Aabb) -> bool {
    a.min.x <= b.max.x
        && a.max.x >= b.min.x
        && a.min.y <= b.max.y
        && a.max.y >= b.min.y
        && a.min.z <= b.max.z
        && a.max.z >= b.min.z
}

/// Strict non-adjacent triangle-triangle intersection test (segment-vs-triangle piercing).
/// Uses a small interior margin `1e-7` so flush touching boundaries never false-positive.
fn tri_tri_intersect_strict(
    a0: Vec3,
    a1: Vec3,
    a2: Vec3,
    b0: Vec3,
    b1: Vec3,
    b2: Vec3,
) -> bool {
    // Quick plane-side rejection for B against plane(A)
    let na = (a1 - a0).cross(a2 - a0);
    let na_len = na.len();
    if na_len < 1e-14 {
        return false;
    }
    let eps_a = 1e-8 * na_len;
    let db0 = (b0 - a0).dot(na);
    let db1 = (b1 - a0).dot(na);
    let db2 = (b2 - a0).dot(na);
    if (db0 > eps_a && db1 > eps_a && db2 > eps_a) || (db0 < -eps_a && db1 < -eps_a && db2 < -eps_a) {
        return false;
    }

    // Quick plane-side rejection for A against plane(B)
    let nb = (b1 - b0).cross(b2 - b0);
    let nb_len = nb.len();
    if nb_len < 1e-14 {
        return false;
    }
    let eps_b = 1e-8 * nb_len;
    let da0 = (a0 - b0).dot(nb);
    let da1 = (a1 - b0).dot(nb);
    let da2 = (a2 - b0).dot(nb);
    if (da0 > eps_b && da1 > eps_b && da2 > eps_b) || (da0 < -eps_b && da1 < -eps_b && da2 < -eps_b) {
        return false;
    }

    // Check if any edge of A strictly pierces the interior of B, or vice versa
    let seg_pierces = |p0: Vec3, p1: Vec3, t0: Vec3, t1: Vec3, t2: Vec3| -> bool {
        let dir = p1 - p0;
        if let Some((t, u, v)) = ray_tri(p0, dir, t0, t1, t2, 1e-6, 1.0 - 1e-6) {
            let _ = t;
            u > 1e-6 && v > 1e-6 && (u + v) < 1.0 - 1e-6
        } else {
            false
        }
    };

    if seg_pierces(a0, a1, b0, b1, b2)
        || seg_pierces(a1, a2, b0, b1, b2)
        || seg_pierces(a2, a0, b0, b1, b2)
        || seg_pierces(b0, b1, a0, a1, a2)
        || seg_pierces(b1, b2, a0, a1, a2)
        || seg_pierces(b2, b0, a0, a1, a2)
    {
        return true;
    }

    false
}
