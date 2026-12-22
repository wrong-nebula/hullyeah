use crate::bake::{compute_seam_tangents, linear_to_srgb, seam_key};
use crate::form::compute_vertex_mean_curvature;
use crate::math::{Mat4, Vec2, Vec3};
use crate::mesh::{
    ortho_ref_dir, AnalyticSurface, AssetState, Mesh, PbrMaterial, SurfaceRef, Texture2D,
};
use crate::physics::{compute_physics_report, BodyInertia};
use crate::png::{decode_png, encode_png_rgb};
use crate::quad::{compute_quad_layout_metrics, quad_uvs_continuous, QuadFace, QuadReport};
use std::collections::BTreeMap;
use std::fmt::Write as FmtWrite;
use std::sync::Arc;

/// Auto-detect input mesh format (`"glb"`, `"ply"`, `"stl"`, or `"obj"`) from raw bytes / magic headers.
/// Enables zero-flag Unix stdin streaming (`forma ... | hullyeah eval --in - ...`).
pub fn detect_mesh_format(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 12 && &bytes[0..4] == b"glTF" {
        return Some("glb");
    }
    if bytes.starts_with(b"ply\n") || bytes.starts_with(b"ply\r\n") {
        return Some("ply");
    }
    // Check ASCII STL or OBJ if prefix is UTF-8
    let prefix = &bytes[..bytes.len().min(2048)];
    if let Ok(s) = std::str::from_utf8(prefix) {
        let trimmed = s.trim_start();
        if trimmed.len() >= 5 && trimmed[..5].eq_ignore_ascii_case("solid") {
            let lower = trimmed.to_ascii_lowercase();
            if lower.contains("facet") || lower.contains("vertex") || lower.contains("endsolid") {
                return Some("stl");
            }
        }
        // Check for Wavefront OBJ lines (`v `, `vn `, `vt `, `f `, `o `, `g `, `mtllib `)
        for line in trimmed.lines().take(64) {
            let l = line.trim();
            if l.is_empty() || l.starts_with('#') {
                continue;
            }
            if l.starts_with("v ")
                || l.starts_with("vn ")
                || l.starts_with("vt ")
                || l.starts_with("f ")
                || l.starts_with("o ")
                || l.starts_with("g ")
                || l.starts_with("mtllib ")
                || l.starts_with("usemtl ")
            {
                return Some("obj");
            }
        }
    }
    // Check binary STL: 80-byte header + u32 triangle count + count*50 bytes
    if bytes.len() >= 84 {
        let n = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if let Some(expected) = n.checked_mul(50).and_then(|b| b.checked_add(84)) {
            if expected == bytes.len() {
                return Some("stl");
            }
        }
    }
    None
}

/// Parse Wavefront `.obj` (supports `v`, `vt`, `o`/`g` named sub-parts, `f v`, `f v/vt`, `f v/vt/vn`, `f v//vn`, n-gon fan triangulation, negative indices).
pub fn parse_obj(src: &str, name: impl Into<String>) -> Result<Mesh, String> {
    let mut mesh = Mesh::new(name);
    let mut vts: Vec<Vec2> = Vec::new();
    let mut tri_uvs: Vec<[Vec2; 3]> = Vec::new();
    let mut all_have_uv = true;
    let mut part_names: Vec<String> = Vec::new();
    let mut part_idx_map: BTreeMap<String, u16> = BTreeMap::new();
    let mut cur_part: Option<u16> = None;
    let mut tri_parts: Vec<u16> = Vec::new();

    for line in src.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let mut parts = t.split_whitespace();
        match parts.next() {
            Some("o") | Some("g") => {
                if let Some(pname) = parts.next() {
                    let pid = *part_idx_map.entry(pname.to_string()).or_insert_with(|| {
                        let id = part_names.len() as u16;
                        part_names.push(pname.to_string());
                        id
                    });
                    cur_part = Some(pid);
                }
            }
            Some("v") => {
                let x: f64 = parts
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or("invalid OBJ vertex x")?;
                let y: f64 = parts
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or("invalid OBJ vertex y")?;
                let z: f64 = parts
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or("invalid OBJ vertex z")?;
                if x.is_finite() && y.is_finite() && z.is_finite() {
                    mesh.verts.push(Vec3::new(x, y, z));
                } else {
                    mesh.verts.push(Vec3::ZERO);
                }
            }
            Some("vt") => {
                let u: f64 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let v: f64 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                vts.push(Vec2::new(
                    if u.is_finite() { u } else { 0.0 },
                    if v.is_finite() { v } else { 0.0 },
                ));
            }
            Some("f") => {
                let mut idxs: Vec<(usize, Option<Vec2>)> = Vec::new();
                for tok in parts {
                    let mut segs = tok.split('/');
                    let v_str = segs.next().unwrap_or("");
                    let vt_str = segs.next().unwrap_or("");
                    if let Ok(vi) = v_str.parse::<isize>() {
                        let resolved = if vi < 0 {
                            mesh.verts.len() as isize + vi
                        } else {
                            vi - 1
                        };
                        if resolved >= 0 && (resolved as usize) < mesh.verts.len() {
                            let uv_opt = if !vt_str.is_empty() {
                                vt_str.parse::<isize>().ok().and_then(|ti| {
                                    let r = if ti < 0 {
                                        vts.len() as isize + ti
                                    } else {
                                        ti - 1
                                    };
                                    if r >= 0 {
                                        vts.get(r as usize).copied()
                                    } else {
                                        None
                                    }
                                })
                            } else {
                                None
                            };
                            idxs.push((resolved as usize, uv_opt));
                        }
                    }
                }
                if idxs.len() >= 3 {
                    let pid = cur_part.unwrap_or_else(|| {
                        if part_names.is_empty() {
                            part_names.push(mesh.name.clone());
                            part_idx_map.insert(mesh.name.clone(), 0);
                        }
                        0
                    });
                    let first_tri = mesh.tris.len();
                    for k in 1..(idxs.len() - 1) {
                        let a = idxs[0];
                        let b = idxs[k];
                        let c = idxs[k + 1];
                        mesh.tris.push([a.0, b.0, c.0]);
                        tri_parts.push(pid);
                        match (a.1, b.1, c.1) {
                            (Some(u0), Some(u1), Some(u2)) => tri_uvs.push([u0, u1, u2]),
                            _ => {
                                all_have_uv = false;
                                tri_uvs.push([Vec2::ZERO; 3]);
                            }
                        }
                    }
                    if idxs.len() == 4 {
                        mesh.source_quads.push([first_tri, first_tri + 1]);
                    }
                }
            }
            _ => {}
        }
    }
    if mesh.tris.is_empty() {
        return Err("OBJ contained no triangles".into());
    }
    if all_have_uv && tri_uvs.len() == mesh.tris.len() {
        mesh.uvs = tri_uvs;
    }
    if part_names.len() > 1 && tri_parts.len() == mesh.tris.len() {
        mesh.part_names = part_names;
        mesh.tri_part = tri_parts;
    }
    Ok(mesh)
}

/// Parse binary OR ASCII `.stl` into a `Mesh`.
pub fn parse_stl(bytes: &[u8], name: impl Into<String>) -> Result<Mesh, String> {
    let name = name.into();
    // Detect binary STL: 80-byte header + u32 tri count + 50 bytes/tri matches length
    if bytes.len() >= 84 {
        let count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if 84 + count * 50 == bytes.len() && count > 0 {
            let mut mesh = Mesh::new(name);
            mesh.verts.reserve(count * 3);
            mesh.tris.reserve(count);
            for i in 0..count {
                let base = 84 + i * 50 + 12; // skip 12-byte facet normal
                let v_base = mesh.verts.len();
                for k in 0..3 {
                    let o = base + k * 12;
                    let x = f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
                        as f64;
                    let y = f32::from_le_bytes([
                        bytes[o + 4],
                        bytes[o + 5],
                        bytes[o + 6],
                        bytes[o + 7],
                    ]) as f64;
                    let z = f32::from_le_bytes([
                        bytes[o + 8],
                        bytes[o + 9],
                        bytes[o + 10],
                        bytes[o + 11],
                    ]) as f64;
                    mesh.verts.push(Vec3::new(x, y, z));
                }
                mesh.tris.push([v_base, v_base + 1, v_base + 2]);
            }
            return Ok(mesh);
        }
    }

    // Fallback: ASCII STL
    let txt = std::str::from_utf8(bytes).map_err(|_| "invalid STL binary/UTF-8")?;
    let mut mesh = Mesh::new(name);
    let mut tri_verts = Vec::with_capacity(3);
    for line in txt.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("vertex ") {
            let nums: Vec<f64> = rest
                .split_whitespace()
                .filter_map(|s| s.parse().ok())
                .collect();
            if nums.len() >= 3 {
                let idx = mesh.verts.len();
                mesh.verts.push(Vec3::new(nums[0], nums[1], nums[2]));
                tri_verts.push(idx);
                if tri_verts.len() == 3 {
                    mesh.tris.push([tri_verts[0], tri_verts[1], tri_verts[2]]);
                    tri_verts.clear();
                }
            }
        }
    }
    if mesh.tris.is_empty() {
        return Err("STL contained no triangles".into());
    }
    Ok(mesh)
}

#[derive(Clone, Copy)]
enum PlyScalar {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl PlyScalar {
    fn from_name(s: &str) -> Option<Self> {
        match s {
            "char" | "int8" => Some(Self::I8),
            "uchar" | "uint8" => Some(Self::U8),
            "short" | "int16" => Some(Self::I16),
            "ushort" | "uint16" => Some(Self::U16),
            "int" | "int32" => Some(Self::I32),
            "uint" | "uint32" => Some(Self::U32),
            "float" | "float32" => Some(Self::F32),
            "double" | "float64" => Some(Self::F64),
            _ => None,
        }
    }

    fn byte_len(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    fn read_f64(self, buf: &[u8], off: &mut usize, big_endian: bool) -> Result<f64, String> {
        let sz = self.byte_len();
        if *off + sz > buf.len() {
            return Err("unexpected EOF in binary PLY".into());
        }
        let s = &buf[*off..*off + sz];
        *off += sz;
        let v = match (self, big_endian) {
            (Self::I8, _) => (s[0] as i8) as f64,
            (Self::U8, _) => s[0] as f64,
            (Self::I16, false) => i16::from_le_bytes([s[0], s[1]]) as f64,
            (Self::I16, true) => i16::from_be_bytes([s[0], s[1]]) as f64,
            (Self::U16, false) => u16::from_le_bytes([s[0], s[1]]) as f64,
            (Self::U16, true) => u16::from_be_bytes([s[0], s[1]]) as f64,
            (Self::I32, false) => i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64,
            (Self::I32, true) => i32::from_be_bytes([s[0], s[1], s[2], s[3]]) as f64,
            (Self::U32, false) => u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64,
            (Self::U32, true) => u32::from_be_bytes([s[0], s[1], s[2], s[3]]) as f64,
            (Self::F32, false) => f32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64,
            (Self::F32, true) => f32::from_be_bytes([s[0], s[1], s[2], s[3]]) as f64,
            (Self::F64, false) => {
                f64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
            }
            (Self::F64, true) => {
                f64::from_be_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
            }
        };
        Ok(v)
    }
}

#[derive(Clone)]
enum PlyProp {
    Scalar(String, PlyScalar),
    List(String, PlyScalar, PlyScalar),
}

#[derive(Clone)]
struct PlyElement {
    name: String,
    count: usize,
    props: Vec<PlyProp>,
}

/// Parse ASCII or binary (`binary_little_endian` / `binary_big_endian`) Stanford `.ply` mesh,
/// preserving 4-gon quad face pairs in `Mesh::source_quads` (e.g. `squadgen-mac` `extracted_quad.ply`).
pub fn parse_ply(bytes: &[u8], name: impl Into<String>) -> Result<Mesh, String> {
    if !bytes.starts_with(b"ply\n") && !bytes.starts_with(b"ply\r\n") {
        return Err("PLY missing 'ply' magic header".into());
    }
    let mut header_end = None;
    let mut pos = 0usize;
    while pos < bytes.len() {
        let nl = bytes[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|k| pos + k + 1)
            .unwrap_or(bytes.len());
        let line_bytes = &bytes[pos..nl];
        let trimmed = std::str::from_utf8(line_bytes)
            .map_err(|_| "PLY header contains invalid UTF-8")?
            .trim();
        pos = nl;
        if trimmed == "end_header" {
            header_end = Some(pos);
            break;
        }
    }
    let body_start = header_end.ok_or("PLY missing 'end_header'")?;
    let header_str = std::str::from_utf8(&bytes[..body_start])
        .map_err(|_| "PLY header invalid UTF-8")?;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum PlyFmt {
        Ascii,
        BinLe,
        BinBe,
    }
    let mut fmt = None;
    let mut elements: Vec<PlyElement> = Vec::new();
    for raw in header_str.lines() {
        let line = raw.trim();
        if line.is_empty() || line == "ply" || line == "end_header" || line.starts_with("comment") || line.starts_with("obj_info") {
            continue;
        }
        let mut toks = line.split_whitespace();
        match toks.next() {
            Some("format") => match toks.next() {
                Some("ascii") => fmt = Some(PlyFmt::Ascii),
                Some("binary_little_endian") => fmt = Some(PlyFmt::BinLe),
                Some("binary_big_endian") => fmt = Some(PlyFmt::BinBe),
                other => return Err(format!("unsupported PLY format '{other:?}'")),
            },
            Some("element") => {
                let ename = toks.next().ok_or("PLY element missing name")?.to_string();
                let cnt: usize = toks
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or("PLY element invalid count")?;
                elements.push(PlyElement {
                    name: ename,
                    count: cnt,
                    props: Vec::new(),
                });
            }
            Some("property") => {
                let el = elements.last_mut().ok_or("PLY property before element")?;
                let first = toks.next().ok_or("PLY property missing type")?;
                if first == "list" {
                    let ct = PlyScalar::from_name(toks.next().ok_or("PLY list missing count type")?)
                        .ok_or("PLY unsupported list count type")?;
                    let it = PlyScalar::from_name(toks.next().ok_or("PLY list missing item type")?)
                        .ok_or("PLY unsupported list item type")?;
                    let pname = toks.next().ok_or("PLY list missing name")?.to_string();
                    el.props.push(PlyProp::List(pname, ct, it));
                } else {
                    let st = PlyScalar::from_name(first)
                        .ok_or_else(|| format!("PLY unsupported scalar type '{first}'"))?;
                    let pname = toks.next().ok_or("PLY property missing name")?.to_string();
                    el.props.push(PlyProp::Scalar(pname, st));
                }
            }
            _ => {}
        }
    }
    let fmt = fmt.ok_or("PLY missing format declaration")?;
    let mut mesh = Mesh::new(name);
    let mut vert_uvs: Vec<Vec2> = Vec::new();
    let mut has_vert_uv = false;

    if fmt == PlyFmt::Ascii {
        let body = std::str::from_utf8(&bytes[body_start..])
            .map_err(|_| "ASCII PLY body invalid UTF-8")?;
        let mut lines = body
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with("comment"));
        for el in &elements {
            if el.name == "vertex" {
                let ix = el.props.iter().position(|p| matches!(p, PlyProp::Scalar(n, _) if n == "x"));
                let iy = el.props.iter().position(|p| matches!(p, PlyProp::Scalar(n, _) if n == "y"));
                let iz = el.props.iter().position(|p| matches!(p, PlyProp::Scalar(n, _) if n == "z"));
                let iu = el.props.iter().position(|p| matches!(p, PlyProp::Scalar(n, _) if n == "u" || n == "s" || n == "texture_u"));
                let iv = el.props.iter().position(|p| matches!(p, PlyProp::Scalar(n, _) if n == "v" || n == "t" || n == "texture_v"));
                let (Some(ix), Some(iy), Some(iz)) = (ix, iy, iz) else {
                    return Err("PLY vertex element missing x/y/z".into());
                };
                has_vert_uv = iu.is_some() && iv.is_some();
                mesh.verts.reserve(el.count);
                if has_vert_uv {
                    vert_uvs.reserve(el.count);
                }
                for _ in 0..el.count {
                    let ln = lines.next().ok_or("unexpected EOF reading ASCII PLY vertices")?;
                    let mut vals: Vec<f64> = Vec::with_capacity(el.props.len());
                    let mut toks = ln.split_whitespace();
                    for prop in &el.props {
                        match prop {
                            PlyProp::Scalar(_, _) => {
                                let v: f64 = toks
                                    .next()
                                    .and_then(|s| s.parse().ok())
                                    .ok_or("invalid scalar in ASCII PLY vertex")?;
                                vals.push(if v.is_finite() { v } else { 0.0 });
                            }
                            PlyProp::List(_, _, _) => {
                                let n: usize = toks
                                    .next()
                                    .and_then(|s| s.parse().ok())
                                    .ok_or("invalid list count in ASCII PLY vertex")?;
                                for _ in 0..n {
                                    let _ = toks.next();
                                }
                                vals.push(0.0);
                            }
                        }
                    }
                    mesh.verts.push(Vec3::new(vals[ix], vals[iy], vals[iz]));
                    if let (Some(u_i), Some(v_i)) = (iu, iv) {
                        vert_uvs.push(Vec2::new(vals[u_i], vals[v_i]));
                    }
                }
            } else if el.name == "face" {
                for _ in 0..el.count {
                    let ln = lines.next().ok_or("unexpected EOF reading ASCII PLY faces")?;
                    let mut toks = ln.split_whitespace();
                    for prop in &el.props {
                        match prop {
                            PlyProp::Scalar(_, _) => {
                                let _ = toks.next();
                            }
                            PlyProp::List(pname, _, _) => {
                                let n: usize = toks
                                    .next()
                                    .and_then(|s| s.parse().ok())
                                    .ok_or("invalid face vertex count in ASCII PLY")?;
                                let mut poly: Vec<usize> = Vec::with_capacity(n);
                                for _ in 0..n {
                                    let raw_i: isize = toks
                                        .next()
                                        .and_then(|s| s.parse().ok())
                                        .ok_or("invalid face vertex index in ASCII PLY")?;
                                    if raw_i >= 0 && (raw_i as usize) < mesh.verts.len() {
                                        poly.push(raw_i as usize);
                                    }
                                }
                                if (pname == "vertex_indices" || pname == "vertex_index") && poly.len() >= 3 {
                                    let first_tri = mesh.tris.len();
                                    for k in 1..(poly.len() - 1) {
                                        let a = poly[0];
                                        let b = poly[k];
                                        let c = poly[k + 1];
                                        mesh.tris.push([a, b, c]);
                                        if has_vert_uv {
                                            mesh.uvs.push([vert_uvs[a], vert_uvs[b], vert_uvs[c]]);
                                        }
                                    }
                                    if poly.len() == 4 {
                                        mesh.source_quads.push([first_tri, first_tri + 1]);
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for _ in 0..el.count {
                    let _ = lines.next();
                }
            }
        }
    } else {
        let be = fmt == PlyFmt::BinBe;
        let mut off = body_start;
        for el in &elements {
            if el.name == "vertex" {
                let ix = el.props.iter().position(|p| matches!(p, PlyProp::Scalar(n, _) if n == "x"));
                let iy = el.props.iter().position(|p| matches!(p, PlyProp::Scalar(n, _) if n == "y"));
                let iz = el.props.iter().position(|p| matches!(p, PlyProp::Scalar(n, _) if n == "z"));
                let iu = el.props.iter().position(|p| matches!(p, PlyProp::Scalar(n, _) if n == "u" || n == "s" || n == "texture_u"));
                let iv = el.props.iter().position(|p| matches!(p, PlyProp::Scalar(n, _) if n == "v" || n == "t" || n == "texture_v"));
                let (Some(ix), Some(iy), Some(iz)) = (ix, iy, iz) else {
                    return Err("PLY vertex element missing x/y/z".into());
                };
                has_vert_uv = iu.is_some() && iv.is_some();
                mesh.verts.reserve(el.count);
                if has_vert_uv {
                    vert_uvs.reserve(el.count);
                }
                let mut vals = vec![0.0_f64; el.props.len()];
                for _ in 0..el.count {
                    for (pi, prop) in el.props.iter().enumerate() {
                        match prop {
                            PlyProp::Scalar(_, st) => {
                                let v = st.read_f64(bytes, &mut off, be)?;
                                vals[pi] = if v.is_finite() { v } else { 0.0 };
                            }
                            PlyProp::List(_, ct, it) => {
                                let n = ct.read_f64(bytes, &mut off, be)?.max(0.0) as usize;
                                let skip = n.checked_mul(it.byte_len()).ok_or("PLY list overflow")?;
                                if off + skip > bytes.len() {
                                    return Err("unexpected EOF in binary PLY vertex list".into());
                                }
                                off += skip;
                                vals[pi] = 0.0;
                            }
                        }
                    }
                    mesh.verts.push(Vec3::new(vals[ix], vals[iy], vals[iz]));
                    if let (Some(u_i), Some(v_i)) = (iu, iv) {
                        vert_uvs.push(Vec2::new(vals[u_i], vals[v_i]));
                    }
                }
            } else if el.name == "face" {
                for _ in 0..el.count {
                    for prop in &el.props {
                        match prop {
                            PlyProp::Scalar(_, st) => {
                                let _ = st.read_f64(bytes, &mut off, be)?;
                            }
                            PlyProp::List(pname, ct, it) => {
                                let n = ct.read_f64(bytes, &mut off, be)?.max(0.0) as usize;
                                if pname == "vertex_indices" || pname == "vertex_index" {
                                    let mut poly: Vec<usize> = Vec::with_capacity(n.min(64));
                                    for _ in 0..n {
                                        let v = it.read_f64(bytes, &mut off, be)?;
                                        if v >= 0.0 && (v as usize) < mesh.verts.len() {
                                            poly.push(v as usize);
                                        }
                                    }
                                    if poly.len() >= 3 {
                                        let first_tri = mesh.tris.len();
                                        for k in 1..(poly.len() - 1) {
                                            let a = poly[0];
                                            let b = poly[k];
                                            let c = poly[k + 1];
                                            mesh.tris.push([a, b, c]);
                                            if has_vert_uv {
                                                mesh.uvs.push([vert_uvs[a], vert_uvs[b], vert_uvs[c]]);
                                            }
                                        }
                                        if poly.len() == 4 {
                                            mesh.source_quads.push([first_tri, first_tri + 1]);
                                        }
                                    }
                                } else {
                                    let skip = n.checked_mul(it.byte_len()).ok_or("PLY list overflow")?;
                                    if off + skip > bytes.len() {
                                        return Err("unexpected EOF in binary PLY face list".into());
                                    }
                                    off += skip;
                                }
                            }
                        }
                    }
                }
            } else {
                for _ in 0..el.count {
                    for prop in &el.props {
                        match prop {
                            PlyProp::Scalar(_, st) => {
                                let _ = st.read_f64(bytes, &mut off, be)?;
                            }
                            PlyProp::List(_, ct, it) => {
                                let n = ct.read_f64(bytes, &mut off, be)?.max(0.0) as usize;
                                let skip = n.checked_mul(it.byte_len()).ok_or("PLY list overflow")?;
                                if off + skip > bytes.len() {
                                    return Err("unexpected EOF in binary PLY element".into());
                                }
                                off += skip;
                            }
                        }
                    }
                }
            }
        }
    }

    if mesh.tris.is_empty() {
        return Err("PLY contained no valid faces".into());
    }
    Ok(mesh)
}

/// Export Stanford `.ply` (ASCII polygonal format emitting native `4 v0 v1 v2 v3` quads when
/// `quadrify()` is active, directly compatible with MeshLab, Blender, and `QuadQuality`).
pub fn export_ply(asset: &AssetState) -> String {
    let m = &asset.mesh;
    let qr_opt = asset
        .quad_report
        .as_deref()
        .filter(|q| q.source_tris == m.tris.len());
    let face_count = qr_opt.map_or(m.tris.len(), QuadReport::total_faces);
    let mut s = String::with_capacity(m.verts.len() * 32 + face_count * 24 + 256);
    let _ = writeln!(
        s,
        "ply\nformat ascii 1.0\ncomment Exported by hullyeah\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nelement face {}\nproperty list uchar int vertex_indices\nend_header",
        m.verts.len(),
        face_count
    );
    for v in &m.verts {
        let _ = writeln!(s, "{:.6} {:.6} {:.6}", v.x, v.y, v.z);
    }
    if let Some(qr) = qr_opt {
        for q in &qr.quads {
            let _ = writeln!(
                s,
                "4 {} {} {} {}",
                q.verts[0], q.verts[1], q.verts[2], q.verts[3]
            );
        }
        for &ti in &qr.residual_tris {
            let t = m.tris[ti];
            let _ = writeln!(s, "3 {} {} {}", t[0], t[1], t[2]);
        }
    } else {
        for &t in &m.tris {
            let _ = writeln!(s, "3 {} {} {}", t[0], t[1], t[2]);
        }
    }
    s
}

fn parse_jval_vec3(v: Option<&JVal>) -> Option<Vec3> {
    let a = v?.as_arr()?;
    if a.len() < 3 {
        return None;
    }
    Some(Vec3::new(a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?))
}

fn parse_glb_mesh_surfaces(
    mesh_val: &JVal,
    world: &Mat4,
    convert_yup: bool,
) -> Vec<Option<AnalyticSurface>> {
    let Some(arr) = mesh_val
        .get("extras")
        .and_then(|e| e.get("sculta_surfaces"))
        .and_then(JVal::as_arr)
    else {
        return Vec::new();
    };

    let to_zup = |v: Vec3| -> Vec3 {
        if convert_yup {
            Vec3::new(v.x, -v.z, v.y)
        } else {
            v
        }
    };
    let wm = &world.m;
    let c0 = Vec3::new(wm[0], wm[1], wm[2]);
    let c1 = Vec3::new(wm[4], wm[5], wm[6]);
    let c2 = Vec3::new(wm[8], wm[9], wm[10]);
    let s0 = c0.len();
    let s1 = c1.len();
    let s2 = c2.len();
    let det3 = world.det3();
    let is_inv = det3.abs() > 1e-18;
    let is_unif = is_inv
        && s0 > 1e-9
        && (s1 - s0).abs() <= 1e-4 * s0
        && (s2 - s0).abs() <= 1e-4 * s0
        && c0.dot(c1).abs() <= 1e-4 * s0 * s1
        && c0.dot(c2).abs() <= 1e-4 * s0 * s2
        && c1.dot(c2).abs() <= 1e-4 * s1 * s2;
    let unif_scale = (s0 + s1 + s2) / 3.0;
    let det_sign = if det3 < 0.0 { -1.0 } else { 1.0 };

    // Cofactor columns of column-major 3x3 [c0, c1, c2]
    let cof0 = c1.cross(c2);
    let cof1 = c2.cross(c0);
    let cof2 = c0.cross(c1);

    let xform_pt = |p: Vec3| -> Vec3 { to_zup(world.transform_point(p)) };
    let xform_dir = |d: Vec3| -> Option<Vec3> {
        let w = to_zup(c0 * d.x + c1 * d.y + c2 * d.z);
        (w.len_sq() > 1e-18).then(|| w.norm())
    };

    arr.iter()
        .take(32_768)
        .map(|item| {
            if !is_inv {
                return None;
            }
            let kind = item.get("k")?.as_str()?;
            let surf = match kind {
                "plane" => {
                    let o = xform_pt(parse_jval_vec3(item.get("o"))?);
                    let nl = parse_jval_vec3(item.get("n"))?;
                    let nw = (cof0 * nl.x + cof1 * nl.y + cof2 * nl.z) * det_sign;
                    let nz = to_zup(nw);
                    if nz.len_sq() <= 1e-18 {
                        return None;
                    }
                    let n = nz.norm();
                    let rx = parse_jval_vec3(item.get("x")).and_then(xform_dir);
                    AnalyticSurface::Plane {
                        origin: o,
                        normal: n,
                        ref_dir: ortho_ref_dir(n, rx),
                    }
                }
                "cyl" if is_unif => {
                    let o = xform_pt(parse_jval_vec3(item.get("o"))?);
                    let a = xform_dir(parse_jval_vec3(item.get("a"))?)?;
                    let rx = parse_jval_vec3(item.get("x")).and_then(xform_dir);
                    let r = item.get("r")?.as_f64()? * unif_scale;
                    AnalyticSurface::Cylinder {
                        origin: o,
                        axis: a,
                        ref_dir: ortho_ref_dir(a, rx),
                        radius: r,
                    }
                }
                "cone" if is_unif => {
                    let o = xform_pt(parse_jval_vec3(item.get("o"))?);
                    let a = xform_dir(parse_jval_vec3(item.get("a"))?)?;
                    let rx = parse_jval_vec3(item.get("x")).and_then(xform_dir);
                    let r = item.get("r")?.as_f64()? * unif_scale;
                    let sa = item.get("sa")?.as_f64()?;
                    AnalyticSurface::Cone {
                        origin: o,
                        axis: a,
                        ref_dir: ortho_ref_dir(a, rx),
                        base_radius: r,
                        semi_angle: sa,
                    }
                }
                "sphere" if is_unif => {
                    let c = xform_pt(parse_jval_vec3(item.get("c"))?);
                    let a = parse_jval_vec3(item.get("a"))
                        .and_then(xform_dir)
                        .unwrap_or(Vec3::new(0.0, 0.0, 1.0));
                    let rx = parse_jval_vec3(item.get("x")).and_then(xform_dir);
                    let r = item.get("r")?.as_f64()? * unif_scale;
                    AnalyticSurface::Sphere {
                        center: c,
                        axis: a,
                        ref_dir: ortho_ref_dir(a, rx),
                        radius: r,
                    }
                }
                "torus" if is_unif => {
                    let c = xform_pt(parse_jval_vec3(item.get("c"))?);
                    let a = xform_dir(parse_jval_vec3(item.get("a"))?)?;
                    let rx = parse_jval_vec3(item.get("x")).and_then(xform_dir);
                    let r = item.get("r")?.as_f64()? * unif_scale;
                    let r2 = item.get("r2")?.as_f64()? * unif_scale;
                    AnalyticSurface::Torus {
                        center: c,
                        axis: a,
                        ref_dir: ortho_ref_dir(a, rx),
                        major_radius: r,
                        minor_radius: r2,
                    }
                }
                _ => return None,
            };
            surf.is_valid().then_some(surf)
        })
        .collect()
}

/// Pure-Rust zero-dependency binary glTF 2.0 (`.glb`) mesh reader!
/// Traverses scene-graph `nodes` (composing `matrix` / `translation`/`rotation`/`scale`, handling
/// mirrored negative-determinant winding flips), supports TRIANGLES/STRIP/FAN modes, preserves
/// `TEXCOORD_0`, `COLOR_0`, and decodes embedded PNG `baseColorTexture` for albedo re-baking!
/// Converts glTF Y-up `(x, y, z)` to HullYeah Z-up `(x, -z, y)`.
pub fn parse_glb(bytes: &[u8], name: impl Into<String>) -> Result<Mesh, String> {
    if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
        return Err("not a valid binary .glb (missing glTF header)".into());
    }
    let mut off = 12usize;
    let mut json_slice: Option<&str> = None;
    let mut bin_slice: Option<&[u8]> = None;

    while off + 8 <= bytes.len() {
        let chunk_len =
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
                as usize;
        let chunk_type = u32::from_le_bytes([
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ]);
        off += 8;
        if off
            .checked_add(chunk_len)
            .map_or(true, |end| end > bytes.len())
        {
            break;
        }
        if chunk_type == 0x4E4F534A {
            json_slice = std::str::from_utf8(&bytes[off..off + chunk_len]).ok();
        } else if chunk_type == 0x004E4942 {
            bin_slice = Some(&bytes[off..off + chunk_len]);
        }
        off += chunk_len;
    }

    let json_str = json_slice.ok_or("GLB missing JSON chunk")?;
    let bin = bin_slice.ok_or("GLB missing BIN chunk")?;
    let root = parse_json(json_str)?;

    let convert_yup = match root
        .get("asset")
        .and_then(|a| a.get("extras"))
        .and_then(|e| e.get("sculta_yup"))
    {
        Some(JVal::Bool(flag)) => *flag,
        _ => true,
    };

    let buffer_views = root
        .get("bufferViews")
        .and_then(|v| v.as_arr())
        .ok_or("GLB missing bufferViews")?;
    let accessors = root
        .get("accessors")
        .and_then(|v| v.as_arr())
        .ok_or("GLB missing accessors")?;
    let meshes = root
        .get("meshes")
        .and_then(|v| v.as_arr())
        .ok_or("GLB missing meshes")?;

    let read_accessor_vec3 = |acc_idx: usize| -> Result<Vec<Vec3>, String> {
        let acc = accessors.get(acc_idx).ok_or("accessor out of bounds")?;
        let bv_idx = acc
            .get("bufferView")
            .and_then(|v| v.as_usize())
            .ok_or("accessor missing bufferView")?;
        let count = acc.get("count").and_then(|v| v.as_usize()).unwrap_or(0);
        let comp = acc
            .get("componentType")
            .and_then(|v| v.as_usize())
            .unwrap_or(5126);
        let normalized = matches!(acc.get("normalized"), Some(JVal::Bool(true)));
        let bpc = match comp {
            5126 => 4usize,
            5122 | 5123 => 2,
            5120 | 5121 => 1,
            _ => return Err(format!("unsupported POSITION componentType {comp}")),
        };
        let elem_sz = 3 * bpc;
        let acc_off = acc
            .get("byteOffset")
            .and_then(|v| v.as_usize())
            .unwrap_or(0);
        let bv = buffer_views.get(bv_idx).ok_or("bufferView out of bounds")?;
        let bv_off = bv.get("byteOffset").and_then(|v| v.as_usize()).unwrap_or(0);
        let stride = bv
            .get("byteStride")
            .and_then(|v| v.as_usize())
            .unwrap_or(elem_sz)
            .max(elem_sz);
        let start = bv_off
            .checked_add(acc_off)
            .ok_or("accessor offset overflow")?;
        if start >= bin.len() {
            return Err("accessor start past end of BIN chunk".into());
        }
        let max_count = (bin.len() - start) / stride;
        let actual = count.min(max_count);
        let mut out = Vec::with_capacity(actual);
        let decode_c = |ko: usize| -> f64 {
            match comp {
                5126 => f32::from_le_bytes([bin[ko], bin[ko + 1], bin[ko + 2], bin[ko + 3]]) as f64,
                5122 => {
                    let v = i16::from_le_bytes([bin[ko], bin[ko + 1]]) as f64;
                    if normalized {
                        (v / 32767.0).max(-1.0)
                    } else {
                        v
                    }
                }
                5123 => {
                    let v = u16::from_le_bytes([bin[ko], bin[ko + 1]]) as f64;
                    if normalized {
                        v / 65535.0
                    } else {
                        v
                    }
                }
                5120 => {
                    let v = (bin[ko] as i8) as f64;
                    if normalized {
                        (v / 127.0).max(-1.0)
                    } else {
                        v
                    }
                }
                5121 => {
                    let v = bin[ko] as f64;
                    if normalized {
                        v / 255.0
                    } else {
                        v
                    }
                }
                _ => 0.0,
            }
        };
        for i in 0..actual {
            let o = start + i * stride;
            if o + elem_sz > bin.len() {
                break;
            }
            let x = decode_c(o);
            let y = decode_c(o + bpc);
            let z = decode_c(o + 2 * bpc);
            out.push(Vec3::new(
                if x.is_finite() { x } else { 0.0 },
                if y.is_finite() { y } else { 0.0 },
                if z.is_finite() { z } else { 0.0 },
            ));
        }
        Ok(out)
    };

    let read_accessor_vec2 = |acc_idx: usize| -> Result<Vec<Vec2>, String> {
        let acc = accessors.get(acc_idx).ok_or("uv accessor out of bounds")?;
        let bv_idx = acc
            .get("bufferView")
            .and_then(|v| v.as_usize())
            .ok_or("uv accessor missing bufferView")?;
        let count = acc.get("count").and_then(|v| v.as_usize()).unwrap_or(0);
        let comp = acc
            .get("componentType")
            .and_then(|v| v.as_usize())
            .unwrap_or(5126);
        let acc_off = acc
            .get("byteOffset")
            .and_then(|v| v.as_usize())
            .unwrap_or(0);
        let bv = buffer_views.get(bv_idx).ok_or("bufferView out of bounds")?;
        let bv_off = bv.get("byteOffset").and_then(|v| v.as_usize()).unwrap_or(0);
        let elem_sz = match comp {
            5126 => 8,
            5123 => 4,
            5121 => 2,
            _ => return Ok(Vec::new()),
        };
        let stride = bv
            .get("byteStride")
            .and_then(|v| v.as_usize())
            .unwrap_or(elem_sz)
            .max(elem_sz);
        let start = bv_off.checked_add(acc_off).ok_or("uv offset overflow")?;
        if start >= bin.len() {
            return Ok(Vec::new());
        }
        let actual = count.min((bin.len() - start) / stride);
        let mut out = Vec::with_capacity(actual);
        for i in 0..actual {
            let o = start + i * stride;
            if o + elem_sz > bin.len() {
                break;
            }
            let (u, v) = match comp {
                5126 => (
                    f32::from_le_bytes([bin[o], bin[o + 1], bin[o + 2], bin[o + 3]]) as f64,
                    f32::from_le_bytes([bin[o + 4], bin[o + 5], bin[o + 6], bin[o + 7]]) as f64,
                ),
                5123 => (
                    u16::from_le_bytes([bin[o], bin[o + 1]]) as f64 / 65535.0,
                    u16::from_le_bytes([bin[o + 2], bin[o + 3]]) as f64 / 65535.0,
                ),
                5121 => (bin[o] as f64 / 255.0, bin[o + 1] as f64 / 255.0),
                _ => (0.0, 0.0),
            };
            // Convert glTF top-down v to internal OBJ bottom-up v
            out.push(Vec2::new(
                if u.is_finite() { u } else { 0.0 },
                if v.is_finite() { 1.0 - v } else { 0.0 },
            ));
        }
        Ok(out)
    };

    let read_accessor_colors = |acc_idx: usize| -> Result<Vec<[f32; 4]>, String> {
        let acc = accessors
            .get(acc_idx)
            .ok_or("color accessor out of bounds")?;
        let bv_idx = acc
            .get("bufferView")
            .and_then(|v| v.as_usize())
            .ok_or("color accessor missing bufferView")?;
        let count = acc.get("count").and_then(|v| v.as_usize()).unwrap_or(0);
        let comp = acc
            .get("componentType")
            .and_then(|v| v.as_usize())
            .unwrap_or(5126);
        let ty = acc.get("type").and_then(|v| v.as_str()).unwrap_or("VEC3");
        let comps = if ty == "VEC4" { 4usize } else { 3usize };
        let bpc = match comp {
            5126 => 4usize,
            5123 => 2,
            5121 => 1,
            _ => return Ok(Vec::new()),
        };
        let elem_sz = comps * bpc;
        let acc_off = acc
            .get("byteOffset")
            .and_then(|v| v.as_usize())
            .unwrap_or(0);
        let bv = buffer_views.get(bv_idx).ok_or("bufferView out of bounds")?;
        let bv_off = bv.get("byteOffset").and_then(|v| v.as_usize()).unwrap_or(0);
        let stride = bv
            .get("byteStride")
            .and_then(|v| v.as_usize())
            .unwrap_or(elem_sz)
            .max(elem_sz);
        let start = bv_off.checked_add(acc_off).ok_or("color offset overflow")?;
        if start >= bin.len() {
            return Ok(Vec::new());
        }
        let actual = count.min((bin.len() - start) / stride);
        let mut out = Vec::with_capacity(actual);
        for i in 0..actual {
            let o = start + i * stride;
            if o + elem_sz > bin.len() {
                break;
            }
            let mut c = [1.0f32; 4];
            for k in 0..comps {
                let ko = o + k * bpc;
                c[k] = match comp {
                    5126 => f32::from_le_bytes([bin[ko], bin[ko + 1], bin[ko + 2], bin[ko + 3]]),
                    5123 => u16::from_le_bytes([bin[ko], bin[ko + 1]]) as f32 / 65535.0,
                    5121 => bin[ko] as f32 / 255.0,
                    _ => 1.0,
                };
            }
            out.push(c);
        }
        Ok(out)
    };

    let read_accessor_indices = |acc_idx: usize| -> Result<Vec<usize>, String> {
        let acc = accessors
            .get(acc_idx)
            .ok_or("index accessor out of bounds")?;
        let bv_idx = acc
            .get("bufferView")
            .and_then(|v| v.as_usize())
            .ok_or("index accessor missing bufferView")?;
        let count = acc.get("count").and_then(|v| v.as_usize()).unwrap_or(0);
        let comp = acc
            .get("componentType")
            .and_then(|v| v.as_usize())
            .unwrap_or(5123);
        let acc_off = acc
            .get("byteOffset")
            .and_then(|v| v.as_usize())
            .unwrap_or(0);
        let bv = buffer_views.get(bv_idx).ok_or("bufferView out of bounds")?;
        let bv_off = bv.get("byteOffset").and_then(|v| v.as_usize()).unwrap_or(0);
        let start = bv_off.checked_add(acc_off).ok_or("index offset overflow")?;
        if start >= bin.len() {
            return Err("index accessor past end of BIN chunk".into());
        }
        let elem = match comp {
            5121 => 1,
            5123 => 2,
            5125 => 4,
            other => return Err(format!("unsupported glTF index componentType {other}")),
        };
        let actual = count.min((bin.len() - start) / elem);
        let mut out = Vec::with_capacity(actual);
        match comp {
            5121 => {
                for i in 0..actual {
                    out.push(bin[start + i] as usize);
                }
            }
            5123 => {
                for i in 0..actual {
                    let o = start + i * 2;
                    out.push(u16::from_le_bytes([bin[o], bin[o + 1]]) as usize);
                }
            }
            5125 => {
                for i in 0..actual {
                    let o = start + i * 4;
                    out.push(
                        u32::from_le_bytes([bin[o], bin[o + 1], bin[o + 2], bin[o + 3]]) as usize,
                    );
                }
            }
            _ => unreachable!(),
        }
        Ok(out)
    };

    // Build list of `(mesh_idx, world_transform, part_name)` by traversing the scene graph (or fallback to all meshes)
    let mut mesh_instances: Vec<(usize, Mat4, String)> = Vec::new();
    let mut name_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut alloc_part_name = |raw: Option<&str>, fallback_idx: usize| -> String {
        let base = raw
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|| format!("part_{fallback_idx}"));
        let cnt = name_counts.entry(base.clone()).or_insert(0);
        *cnt += 1;
        if *cnt == 1 {
            base
        } else {
            format!("{base}_{}", *cnt)
        }
    };
    if let Some(nodes) = root.get("nodes").and_then(|v| v.as_arr()) {
        let node_local = |node: &JVal| -> Mat4 {
            if let Some(mat_arr) = node.get("matrix").and_then(|v| v.as_arr()) {
                if mat_arr.len() == 16 {
                    let mut m = [0.0; 16];
                    for k in 0..16 {
                        m[k] = mat_arr[k]
                            .as_f64()
                            .unwrap_or(if k % 5 == 0 { 1.0 } else { 0.0 });
                    }
                    return Mat4 { m };
                }
            }
            let t = node
                .get("translation")
                .and_then(|v| v.as_arr())
                .map(|a| {
                    [
                        a.first().and_then(|x| x.as_f64()).unwrap_or(0.0),
                        a.get(1).and_then(|x| x.as_f64()).unwrap_or(0.0),
                        a.get(2).and_then(|x| x.as_f64()).unwrap_or(0.0),
                    ]
                })
                .unwrap_or([0.0, 0.0, 0.0]);
            let r = node
                .get("rotation")
                .and_then(|v| v.as_arr())
                .map(|a| {
                    [
                        a.first().and_then(|x| x.as_f64()).unwrap_or(0.0),
                        a.get(1).and_then(|x| x.as_f64()).unwrap_or(0.0),
                        a.get(2).and_then(|x| x.as_f64()).unwrap_or(0.0),
                        a.get(3).and_then(|x| x.as_f64()).unwrap_or(1.0),
                    ]
                })
                .unwrap_or([0.0, 0.0, 0.0, 1.0]);
            let s = node
                .get("scale")
                .and_then(|v| v.as_arr())
                .map(|a| {
                    [
                        a.first().and_then(|x| x.as_f64()).unwrap_or(1.0),
                        a.get(1).and_then(|x| x.as_f64()).unwrap_or(1.0),
                        a.get(2).and_then(|x| x.as_f64()).unwrap_or(1.0),
                    ]
                })
                .unwrap_or([1.0, 1.0, 1.0]);
            Mat4::from_trs(t, r, s)
        };

        // Find root nodes from default scene (or nodes that are not children of any other node)
        let mut root_indices: Vec<usize> = Vec::new();
        let scene_idx = root.get("scene").and_then(|v| v.as_usize()).unwrap_or(0);
        if let Some(scenes) = root.get("scenes").and_then(|v| v.as_arr()) {
            if let Some(sc) = scenes.get(scene_idx).or_else(|| scenes.first()) {
                if let Some(snodes) = sc.get("nodes").and_then(|v| v.as_arr()) {
                    for sn in snodes {
                        if let Some(ni) = sn.as_usize() {
                            root_indices.push(ni);
                        }
                    }
                }
            }
        }
        if root_indices.is_empty() {
            let mut is_child = vec![false; nodes.len()];
            for n in nodes {
                if let Some(ch) = n.get("children").and_then(|v| v.as_arr()) {
                    for c in ch {
                        if let Some(ci) = c.as_usize() {
                            if ci < is_child.len() {
                                is_child[ci] = true;
                            }
                        }
                    }
                }
            }
            for (ni, &ch) in is_child.iter().enumerate() {
                if !ch {
                    root_indices.push(ni);
                }
            }
        }

        // Iterative DFS traversal with cycle guard
        let mut stack: Vec<(usize, Mat4, usize)> = root_indices
            .into_iter()
            .rev()
            .map(|ni| (ni, Mat4::IDENTITY, 0))
            .collect();
        while let Some((ni, parent_m, depth)) = stack.pop() {
            if depth > 64 {
                continue;
            }
            let Some(node) = nodes.get(ni) else { continue };
            let world = parent_m.mul(&node_local(node));
            if let Some(mi) = node.get("mesh").and_then(|v| v.as_usize()) {
                let raw_name = node.get("name").and_then(|v| v.as_str()).or_else(|| {
                    meshes
                        .get(mi)
                        .and_then(|m| m.get("name"))
                        .and_then(|v| v.as_str())
                });
                let pname = alloc_part_name(raw_name, mesh_instances.len());
                mesh_instances.push((mi, world, pname));
            }
            if let Some(children) = node.get("children").and_then(|v| v.as_arr()) {
                for c in children.iter().rev() {
                    if let Some(ci) = c.as_usize() {
                        stack.push((ci, world, depth + 1));
                    }
                }
            }
        }
    }
    if mesh_instances.is_empty() {
        for mi in 0..meshes.len() {
            let raw_name = meshes
                .get(mi)
                .and_then(|m| m.get("name"))
                .and_then(|v| v.as_str());
            let pname = alloc_part_name(raw_name, mi);
            mesh_instances.push((mi, Mat4::IDENTITY, pname));
        }
    }

    let mut mesh = Mesh::new(name);
    let mut all_have_uv = true;
    let mut all_have_color = true;

    // Decode all PBR materials from glTF `materials[]` (preserving baseColorFactor, metallic,
    // roughness, emissive, names, and per-material embedded PNG baseColorTextures).
    let mut decoded_imgs: BTreeMap<usize, Arc<Texture2D>> = BTreeMap::new();
    let textures_arr = root.get("textures").and_then(|v| v.as_arr());
    let images_arr = root.get("images").and_then(|v| v.as_arr());
    let mut parsed_mats: Vec<PbrMaterial> = Vec::new();
    if let Some(mats_arr) = root.get("materials").and_then(|v| v.as_arr()) {
        for (mi, jm) in mats_arr.iter().enumerate() {
            let mname = jm
                .get("name")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("mat_{mi}"));
            let pbr = jm.get("pbrMetallicRoughness");
            let mut albedo_tex: Option<Arc<Texture2D>> = None;
            if let Some(tex_idx) = pbr
                .and_then(|p| p.get("baseColorTexture"))
                .and_then(|t| t.get("index"))
                .and_then(|v| v.as_usize())
            {
                if let Some(img_idx) = textures_arr
                    .and_then(|ts| ts.get(tex_idx))
                    .and_then(|t| t.get("source"))
                    .and_then(|v| v.as_usize())
                {
                    if let Some(cached) = decoded_imgs.get(&img_idx) {
                        albedo_tex = Some(Arc::clone(cached));
                    } else if let Some(bv_idx) = images_arr
                        .and_then(|is| is.get(img_idx))
                        .and_then(|img| img.get("bufferView"))
                        .and_then(|v| v.as_usize())
                    {
                        if let Some(bv) = buffer_views.get(bv_idx) {
                            let b_off =
                                bv.get("byteOffset").and_then(|v| v.as_usize()).unwrap_or(0);
                            let b_len =
                                bv.get("byteLength").and_then(|v| v.as_usize()).unwrap_or(0);
                            if b_off
                                .checked_add(b_len)
                                .map_or(false, |end| end <= bin.len())
                            {
                                if let Ok(tex) = decode_png(&bin[b_off..b_off + b_len]) {
                                    let arc = Arc::new(tex);
                                    decoded_imgs.insert(img_idx, Arc::clone(&arc));
                                    albedo_tex = Some(arc);
                                }
                            }
                        }
                    }
                }
            }
            let base_color = pbr
                .and_then(|p| p.get("baseColorFactor"))
                .and_then(|v| v.as_arr())
                .map(|a| {
                    [
                        a.first()
                            .and_then(|x| x.as_f64())
                            .unwrap_or(1.0)
                            .clamp(0.0, 1.0) as f32,
                        a.get(1)
                            .and_then(|x| x.as_f64())
                            .unwrap_or(1.0)
                            .clamp(0.0, 1.0) as f32,
                        a.get(2)
                            .and_then(|x| x.as_f64())
                            .unwrap_or(1.0)
                            .clamp(0.0, 1.0) as f32,
                        a.get(3)
                            .and_then(|x| x.as_f64())
                            .unwrap_or(1.0)
                            .clamp(0.0, 1.0) as f32,
                    ]
                })
                .unwrap_or_else(|| {
                    if albedo_tex.is_some() {
                        [1.0, 1.0, 1.0, 1.0]
                    } else {
                        [0.74, 0.78, 0.84, 1.0]
                    }
                });
            let mut metallic = pbr
                .and_then(|p| p.get("metallicFactor"))
                .and_then(|v| v.as_f64())
                .map(|v| v.clamp(0.0, 1.0) as f32)
                .unwrap_or(if pbr.is_some() { 1.0 } else { 0.1 });
            let mut roughness = pbr
                .and_then(|p| p.get("roughnessFactor"))
                .and_then(|v| v.as_f64())
                .map(|v| v.clamp(0.0, 1.0) as f32)
                .unwrap_or(if pbr.is_some() { 1.0 } else { 0.6 });
            // The metallicRoughnessTexture is not kept, so fold its mean (G = roughness,
            // B = metallic) into the factors. Otherwise the usual `metallicFactor: 1` with a
            // mostly black B channel turns the whole asset into polished metal.
            if let Some(png) = pbr
                .and_then(|p| p.get("metallicRoughnessTexture"))
                .and_then(|t| t.get("index"))
                .and_then(|v| v.as_usize())
                .and_then(|ti| textures_arr.and_then(|ts| ts.get(ti)))
                .and_then(|t| t.get("source"))
                .and_then(|v| v.as_usize())
                .and_then(|ii| images_arr.and_then(|is| is.get(ii)))
                .and_then(|img| img.get("bufferView"))
                .and_then(|v| v.as_usize())
                .and_then(|bi| buffer_views.get(bi))
                .and_then(|bv| {
                    let off = bv.get("byteOffset").and_then(|v| v.as_usize()).unwrap_or(0);
                    let len = bv.get("byteLength").and_then(|v| v.as_usize()).unwrap_or(0);
                    bin.get(off..off.checked_add(len)?)
                })
            {
                if let Ok(t) = decode_png(png) {
                    let n = (t.rgba.len() / 4).max(1) as f64;
                    let mean = |c: usize| t.rgba.iter().skip(c).step_by(4).map(|&v| v as f64).sum::<f64>() / n / 255.0;
                    roughness *= mean(1) as f32;
                    metallic *= mean(2) as f32;
                }
            }
            let emissive = jm
                .get("emissiveFactor")
                .and_then(|v| v.as_arr())
                .map(|a| {
                    [
                        a.first()
                            .and_then(|x| x.as_f64())
                            .unwrap_or(0.0)
                            .clamp(0.0, 1.0) as f32,
                        a.get(1)
                            .and_then(|x| x.as_f64())
                            .unwrap_or(0.0)
                            .clamp(0.0, 1.0) as f32,
                        a.get(2)
                            .and_then(|x| x.as_f64())
                            .unwrap_or(0.0)
                            .clamp(0.0, 1.0) as f32,
                    ]
                })
                .unwrap_or([0.0, 0.0, 0.0]);
            parsed_mats.push(PbrMaterial {
                name: mname,
                base_color,
                metallic,
                roughness,
                emissive,
                albedo_tex,
            });
        }
    }
    let mut fallback_mat_slot: Option<u16> = None;
    let mut any_prim_mat = false;
    let mut any_tri_surf = false;
    let multi_part_scene = mesh_instances.len() > 1;
    let mut parsed_parts: Vec<String> = Vec::new();

    for (mi, world, pname) in mesh_instances {
        let Some(m) = meshes.get(mi) else { continue };
        let Some(prims) = m.get("primitives").and_then(|v| v.as_arr()) else {
            continue;
        };
        let mirrored = world.det3() < 0.0;
        let part_id = parsed_parts.len() as u16;
        let tri_start = mesh.tris.len();
        let mesh_surfs = parse_glb_mesh_surfaces(m, &world, convert_yup);
        let mut surf_slot_map: Vec<Option<u16>> = vec![None; mesh_surfs.len()];

        for prim in prims {
            let mode = prim.get("mode").and_then(|v| v.as_usize()).unwrap_or(4);
            if mode != 4 && mode != 5 && mode != 6 {
                continue; // skip POINTS / LINES
            }
            let Some(attrs) = prim.get("attributes") else {
                continue;
            };
            let Some(pos_idx) = attrs.get("POSITION").and_then(|v| v.as_usize()) else {
                continue;
            };
            let prim_mat_id: u16 = match prim.get("material").and_then(|v| v.as_usize()) {
                Some(idx) if idx < parsed_mats.len() => {
                    any_prim_mat = true;
                    idx as u16
                }
                _ => {
                    if let Some(slot) = fallback_mat_slot {
                        slot
                    } else {
                        let slot = parsed_mats.len() as u16;
                        parsed_mats.push(PbrMaterial::default());
                        fallback_mat_slot = Some(slot);
                        slot
                    }
                }
            };

            let raw_verts = read_accessor_vec3(pos_idx)?;
            let v_count = raw_verts.len();
            if v_count == 0 {
                continue;
            }

            let prim_uvs = attrs
                .get("TEXCOORD_0")
                .and_then(|v| v.as_usize())
                .and_then(|i| read_accessor_vec2(i).ok())
                .filter(|u| u.len() == v_count);
            if prim_uvs.is_none() {
                all_have_uv = false;
            }

            let prim_cols = attrs
                .get("COLOR_0")
                .and_then(|v| v.as_usize())
                .and_then(|i| read_accessor_colors(i).ok())
                .filter(|c| c.len() == v_count);
            if prim_cols.is_none() {
                all_have_color = false;
            }

            let base = mesh.verts.len();
            for p_local in &raw_verts {
                let p_w = world.transform_point(*p_local);
                if convert_yup {
                    // glTF Y-up -> HullYeah Z-up: (x, -z, y)
                    mesh.verts.push(Vec3::new(p_w.x, -p_w.z, p_w.y));
                } else {
                    mesh.verts.push(p_w);
                }
            }
            if let Some(ref cols) = prim_cols {
                mesh.colors.extend_from_slice(cols);
            } else if !mesh.colors.is_empty() {
                mesh.colors
                    .extend(std::iter::repeat([1.0f32; 4]).take(v_count));
            }

            let raw_idxs: Vec<usize> =
                if let Some(idx_acc) = prim.get("indices").and_then(|v| v.as_usize()) {
                    read_accessor_indices(idx_acc)?
                } else {
                    (0..v_count).collect()
                };

            let prim_tri_base = mesh.tris.len();
            let mut local_to_global_tri: Vec<usize> = Vec::new();
            let mut emit_tri = |a: usize, b: usize, c: usize, sr: Option<SurfaceRef>| {
                if a >= v_count || b >= v_count || c >= v_count {
                    local_to_global_tri.push(usize::MAX);
                    return;
                }
                let (i0, i1, i2) = if mirrored { (a, c, b) } else { (a, b, c) };
                local_to_global_tri.push(mesh.tris.len());
                mesh.tris.push([base + i0, base + i1, base + i2]);
                mesh.tri_mat.push(prim_mat_id);
                if sr.is_some() {
                    any_tri_surf = true;
                }
                mesh.tri_surface.push(sr);
                if multi_part_scene {
                    mesh.tri_part.push(part_id);
                }
                if let Some(ref uvs) = prim_uvs {
                    mesh.uvs.push([uvs[i0], uvs[i1], uvs[i2]]);
                } else {
                    mesh.uvs.push([Vec2::ZERO; 3]);
                }
            };

            match mode {
                4 => {
                    let num_raw_tris = raw_idxs.len() / 3;
                    let prim_extras = prim.get("extras");
                    let mut decoded_surfs: Vec<Option<SurfaceRef>> = Vec::new();
                    if !mesh_surfs.is_empty() {
                        if let Some(rle_arr) = prim_extras
                            .and_then(|e| e.get("sculta_tri_surfaces"))
                            .and_then(JVal::as_arr)
                        {
                            decoded_surfs.reserve(num_raw_tris);
                            for pair in rle_arr {
                                if decoded_surfs.len() >= num_raw_tris {
                                    break;
                                }
                                let Some(pa) = pair.as_arr().filter(|a| a.len() >= 2) else {
                                    continue;
                                };
                                let run = pa[0]
                                    .as_usize()
                                    .unwrap_or(0)
                                    .min(num_raw_tris - decoded_surfs.len());
                                let code = pa[1].as_f64().unwrap_or(0.0).round() as i64;
                                let sr_opt = if code != 0 {
                                    let same_sense = code > 0;
                                    let idx = (code.unsigned_abs() as usize).saturating_sub(1);
                                    if idx < mesh_surfs.len() {
                                        let slot_opt = match surf_slot_map[idx] {
                                            Some(s) => Some(s),
                                            None => mesh_surfs[idx].and_then(|surf| {
                                                u16::try_from(mesh.surfaces.len()).ok().map(|id| {
                                                    mesh.surfaces.push(surf);
                                                    surf_slot_map[idx] = Some(id);
                                                    id
                                                })
                                            }),
                                        };
                                        slot_opt.map(|id| SurfaceRef::new(id, same_sense))
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };
                                decoded_surfs.extend(std::iter::repeat_n(sr_opt, run));
                            }
                        }
                    }

                    for (ti, chunk) in raw_idxs.chunks_exact(3).enumerate() {
                        let sr = decoded_surfs.get(ti).copied().flatten();
                        emit_tri(chunk[0], chunk[1], chunk[2], sr);
                    }

                    if let Some(qruns) = prim_extras
                        .and_then(|e| e.get("quad_tris"))
                        .and_then(JVal::as_arr)
                    {
                        for run in qruns {
                            let Some(ra) = run.as_arr().filter(|a| a.len() >= 2) else {
                                continue;
                            };
                            let Some(start) = ra[0].as_usize() else {
                                continue;
                            };
                            let Some(cnt) = ra[1].as_usize() else {
                                continue;
                            };
                            for q in 0..cnt {
                                let Some(lt0) = start.checked_add(q.saturating_mul(2)) else {
                                    break;
                                };
                                let lt1 = lt0 + 1;
                                if lt1 >= local_to_global_tri.len() {
                                    break;
                                }
                                let g0 = local_to_global_tri[lt0];
                                let g1 = local_to_global_tri[lt1];
                                if g0 >= prim_tri_base
                                    && g1 >= prim_tri_base
                                    && g0 != usize::MAX
                                    && g1 != usize::MAX
                                    && g0 != g1
                                {
                                    mesh.source_quads.push([g0, g1]);
                                }
                            }
                        }
                    }
                    if let Some(qpairs) = prim_extras
                        .and_then(|e| e.get("quad_pairs"))
                        .and_then(JVal::as_arr)
                    {
                        for pair in qpairs {
                            let Some(pa) = pair.as_arr().filter(|a| a.len() >= 2) else {
                                continue;
                            };
                            let (Some(lt0), Some(lt1)) = (pa[0].as_usize(), pa[1].as_usize()) else {
                                continue;
                            };
                            if lt0 < local_to_global_tri.len()
                                && lt1 < local_to_global_tri.len()
                                && lt0 != lt1
                            {
                                let g0 = local_to_global_tri[lt0];
                                let g1 = local_to_global_tri[lt1];
                                if g0 != usize::MAX && g1 != usize::MAX && g0 != g1 {
                                    mesh.source_quads.push([g0, g1]);
                                }
                            }
                        }
                    }
                }
                5 => {
                    // TRIANGLE_STRIP
                    for k in 0..raw_idxs.len().saturating_sub(2) {
                        if k % 2 == 0 {
                            emit_tri(raw_idxs[k], raw_idxs[k + 1], raw_idxs[k + 2], None);
                        } else {
                            emit_tri(raw_idxs[k], raw_idxs[k + 2], raw_idxs[k + 1], None);
                        }
                    }
                }
                6 => {
                    // TRIANGLE_FAN
                    if raw_idxs.len() >= 3 {
                        let root_v = raw_idxs[0];
                        for k in 1..(raw_idxs.len() - 1) {
                            emit_tri(root_v, raw_idxs[k], raw_idxs[k + 1], None);
                        }
                    }
                }
                _ => {}
            }
        }
        if multi_part_scene && mesh.tris.len() > tri_start {
            parsed_parts.push(pname);
        }
    }

    if !all_have_uv {
        mesh.uvs.clear();
    }
    if !all_have_color || mesh.colors.len() != mesh.verts.len() {
        mesh.colors.clear();
    }

    if any_prim_mat {
        // Populate legacy `mesh.albedo_tex` from the first material that carries a decoded PNG
        mesh.albedo_tex = parsed_mats.iter().find_map(|m| m.albedo_tex.clone());
        mesh.materials = parsed_mats;
    } else {
        mesh.tri_mat.clear();
    }
    if !any_tri_surf || mesh.tri_surface.len() != mesh.tris.len() {
        mesh.surfaces.clear();
        mesh.tri_surface.clear();
    }
    if parsed_parts.len() > 1 && mesh.tri_part.len() == mesh.tris.len() {
        mesh.part_names = parsed_parts;
    } else {
        mesh.tri_part.clear();
    }

    if mesh.tris.is_empty() {
        return Err("GLB contained no mesh triangles".into());
    }
    Ok(mesh)
}

/// Export Wavefront `.obj` (with UVs, native quad+tri faces when `quadrify()` was run,
/// `o <part>` multi-part groups, and `usemtl` material groups when present).
pub fn export_obj(asset: &AssetState) -> String {
    let m = &asset.mesh;
    let mut s = String::with_capacity(m.verts.len() * 32 + m.tris.len() * 32);
    let _ = writeln!(
        s,
        "# Exported by hullyeah (pure-Rust headless mesh conditioner)"
    );
    let has_parts = m.used_part_count() > 1;
    if !has_parts {
        let _ = writeln!(s, "o {}", m.name);
    }
    for v in &m.verts {
        let _ = writeln!(s, "v {:.6} {:.6} {:.6}", v.x, v.y, v.z);
    }
    let has_mats = m.has_materials();
    let has_uvs = m.has_uvs();
    if has_uvs {
        for uv3 in &m.uvs {
            for uv in uv3 {
                let _ = writeln!(s, "vt {:.6} {:.6}", uv.x, uv.y);
            }
        }
    }

    let mut cur_mat: Option<u16> = None;
    let mut cur_part: Option<u16> = None;
    let emit_groups = |s: &mut String,
                       cur_part: &mut Option<u16>,
                       cur_mat: &mut Option<u16>,
                       part: Option<u16>,
                       mat: Option<u16>| {
        if has_parts {
            if let Some(pi) = part {
                if *cur_part != Some(pi) {
                    *cur_part = Some(pi);
                    let pname = m
                        .part_names
                        .get(pi as usize)
                        .map(|x| x.as_str())
                        .unwrap_or(&m.name);
                    let _ = writeln!(s, "o {pname}");
                }
            }
        }
        if has_mats {
            if let Some(mi) = mat {
                if *cur_mat != Some(mi) {
                    *cur_mat = Some(mi);
                    let mname = m
                        .materials
                        .get(mi as usize)
                        .map(|x| x.name.as_str())
                        .unwrap_or("asset_pbr");
                    let _ = writeln!(s, "usemtl {mname}");
                }
            }
        }
    };

    if let Some(qr) = asset
        .quad_report
        .as_deref()
        .filter(|q| q.source_tris == m.tris.len())
    {
        enum ObjPoly {
            Quad([usize; 4], [(usize, u8); 4], Option<u16>, Option<u16>),
            Tri(usize, Option<u16>, Option<u16>),
        }
        let mut polys: Vec<ObjPoly> = Vec::with_capacity(qr.total_faces());
        for q in &qr.quads {
            if has_uvs && !quad_uvs_continuous(m, q) {
                polys.push(ObjPoly::Tri(q.src_tris[0], q.mat, q.part));
                polys.push(ObjPoly::Tri(q.src_tris[1], q.mat, q.part));
            } else {
                polys.push(ObjPoly::Quad(q.verts, q.uv_corners, q.mat, q.part));
            }
        }
        for &ti in &qr.residual_tris {
            let mat = if has_mats { Some(m.tri_mat[ti]) } else { None };
            let part = if has_parts {
                Some(m.tri_part[ti])
            } else {
                None
            };
            polys.push(ObjPoly::Tri(ti, mat, part));
        }
        if has_parts || has_mats {
            polys.sort_by_key(|p| match p {
                ObjPoly::Quad(_, _, mat, part) | ObjPoly::Tri(_, mat, part) => (*part, *mat),
            });
        }
        for poly in polys {
            match poly {
                ObjPoly::Quad(v, uvc, mat, part) => {
                    emit_groups(&mut s, &mut cur_part, &mut cur_mat, part, mat);
                    if has_uvs {
                        let u0 = uvc[0].0 * 3 + uvc[0].1 as usize + 1;
                        let u1 = uvc[1].0 * 3 + uvc[1].1 as usize + 1;
                        let u2 = uvc[2].0 * 3 + uvc[2].1 as usize + 1;
                        let u3 = uvc[3].0 * 3 + uvc[3].1 as usize + 1;
                        let _ = writeln!(
                            s,
                            "f {}/{} {}/{} {}/{} {}/{}",
                            v[0] + 1,
                            u0,
                            v[1] + 1,
                            u1,
                            v[2] + 1,
                            u2,
                            v[3] + 1,
                            u3
                        );
                    } else {
                        let _ =
                            writeln!(s, "f {} {} {} {}", v[0] + 1, v[1] + 1, v[2] + 1, v[3] + 1);
                    }
                }
                ObjPoly::Tri(ti, mat, part) => {
                    emit_groups(&mut s, &mut cur_part, &mut cur_mat, part, mat);
                    let t = m.tris[ti];
                    if has_uvs {
                        let u0 = ti * 3 + 1;
                        let _ = writeln!(
                            s,
                            "f {}/{} {}/{} {}/{}",
                            t[0] + 1,
                            u0,
                            t[1] + 1,
                            u0 + 1,
                            t[2] + 1,
                            u0 + 2
                        );
                    } else {
                        let _ = writeln!(s, "f {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1);
                    }
                }
            }
        }
        return s;
    }

    if has_uvs {
        for (ti, &t) in m.tris.iter().enumerate() {
            let part = if has_parts {
                Some(m.tri_part[ti])
            } else {
                None
            };
            let mat = if has_mats { Some(m.tri_mat[ti]) } else { None };
            emit_groups(&mut s, &mut cur_part, &mut cur_mat, part, mat);
            let u0 = ti * 3 + 1;
            let _ = writeln!(
                s,
                "f {}/{} {}/{} {}/{}",
                t[0] + 1,
                u0,
                t[1] + 1,
                u0 + 1,
                t[2] + 1,
                u0 + 2
            );
        }
    } else {
        for (ti, &t) in m.tris.iter().enumerate() {
            let part = if has_parts {
                Some(m.tri_part[ti])
            } else {
                None
            };
            let mat = if has_mats { Some(m.tri_mat[ti]) } else { None };
            emit_groups(&mut s, &mut cur_part, &mut cur_mat, part, mat);
            let _ = writeln!(s, "f {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1);
        }
    }
    s
}

/// Export binary `.stl` for `mesh`.
pub fn export_stl_binary(mesh: &Mesh) -> Vec<u8> {
    let mut out = Vec::with_capacity(84 + mesh.tris.len() * 50);
    let mut header = [0u8; 80];
    let tag = b"hullyeah pure-Rust binary STL";
    header[..tag.len()].copy_from_slice(tag);
    out.extend_from_slice(&header);
    out.extend_from_slice(&(mesh.tris.len() as u32).to_le_bytes());
    for &t in &mesh.tris {
        let n = mesh.tri_normal(t);
        for c in [n.x, n.y, n.z] {
            out.extend_from_slice(&(c as f32).to_le_bytes());
        }
        for &vi in &t {
            let v = mesh.verts[vi];
            for c in [v.x, v.y, v.z] {
                out.extend_from_slice(&(c as f32).to_le_bytes());
            }
        }
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out
}

/// Export pure-Rust binary glTF 2.0 `.glb` (Y-up, normals, UVs, multi-material PBR or
/// single-draw-call baked Normal + Packed ORM + Albedo PBR, LODs, optional `UCX_*` collision hulls).
pub fn export_glb(asset: &AssetState, include_hulls: bool) -> Vec<u8> {
    export_glb_with_options(asset, include_hulls, false)
}

/// Export compact binary glTF 2.0 `.glb` using `KHR_mesh_quantization` (`i16` positions +
/// node TRS dequantization, `i8` normalized normals/tangents, `u16` normalized UVs & indices)
/// for ~2.3x-3.5x smaller geometry buffers with zero decoder dependencies.
pub fn export_glb_quantized(asset: &AssetState, include_hulls: bool) -> Vec<u8> {
    export_glb_with_options(asset, include_hulls, true)
}

pub fn export_glb_with_options(asset: &AssetState, include_hulls: bool, quantize: bool) -> Vec<u8> {
    let to_yup = |p: Vec3| -> [f32; 3] { [p.x as f32, p.z as f32, (-p.y) as f32] };

    struct PrimPack {
        mat_idx: usize,
        indices: Vec<u32>,
        extras_json: String,
    }

    struct MeshPack {
        name: String,
        positions: Vec<f32>,
        normals: Vec<f32>,
        tangents: Vec<f32>,
        uvs: Vec<f32>,
        primitives: Vec<PrimPack>,
        mesh_extras_json: String,
        min_p: [f32; 3],
        max_p: [f32; 3],
    }

    let is_baked = asset.bake_report.is_some() && asset.mesh.has_uvs();
    let multi_mat_source = asset
        .high_mesh
        .as_deref()
        .map_or(false, |h| h.used_material_count() > 1)
        || asset.mesh.used_material_count() > 1;

    // Build material remap for unbaked multi-material meshes (mapping mesh material slot -> glTF material index)
    let mut unbaked_mats: Vec<PbrMaterial> = Vec::new();
    let mut mat_remap: BTreeMap<u16, usize> = BTreeMap::new();
    if !is_baked && asset.mesh.has_materials() {
        let mut register_mat = |mi: u16, mats: &[PbrMaterial]| {
            if !mat_remap.contains_key(&mi) {
                let idx = unbaked_mats.len();
                let m = mats.get(mi as usize).cloned().unwrap_or_default();
                unbaked_mats.push(m);
                mat_remap.insert(mi, idx);
            }
        };
        for &mi in &asset.mesh.tri_mat {
            register_mat(mi, &asset.mesh.materials);
        }
        for (_, lod_m) in asset.lods.iter() {
            if lod_m.has_materials() {
                for &mi in &lod_m.tri_mat {
                    register_mat(mi, &lod_m.materials);
                }
            }
        }
    }
    let hull_mat_idx: usize = if is_baked || unbaked_mats.is_empty() {
        1
    } else {
        unbaked_mats.len()
    };

    let pack_indexed = |name: String,
                        mesh_src: &Mesh,
                        tri_uvs: Option<&[[Vec2; 3]]>,
                        tri_mats: Option<&[u16]>,
                        fixed_mat: usize,
                        quad_opt: Option<&QuadReport>|
     -> MeshPack {
        let verts = &mesh_src.verts;
        let tris = &mesh_src.tris;
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut tangents = Vec::new();
        let mut uvs = Vec::new();
        let mut buckets: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
        let mut bucket_src_tris: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut tri_to_bucket_slot: Vec<(usize, u32)> = vec![(usize::MAX, u32::MAX); tris.len()];
        let mut min_p = [f32::INFINITY; 3];
        let mut max_p = [f32::NEG_INFINITY; 3];

        if let Some(t_uvs) = tri_uvs {
            // Use the exact same area-weighted seam tangent basis as `bake_pbr_maps_with_mode`!
            let corner_normals = baked_corner_normals(verts, tris);
            let corner_t = compute_seam_tangents(verts, tris, t_uvs, &corner_normals);
            let mut key_map = std::collections::HashMap::with_capacity(verts.len() * 2);

            for (ti, &t) in tris.iter().enumerate() {
                let gltf_m = tri_mats
                    .and_then(|tm| tm.get(ti))
                    .and_then(|mi| mat_remap.get(mi).copied())
                    .unwrap_or(fixed_mat);
                let bucket = buckets.entry(gltf_m).or_default();
                let slot = (bucket.len() / 3) as u32;
                tri_to_bucket_slot[ti] = (gltf_m, slot);
                bucket_src_tris.entry(gltf_m).or_default().push(ti);
                let u3 = t_uvs.get(ti).copied().unwrap_or([Vec2::ZERO; 3]);
                for k in 0..3 {
                    let vi = t[k];
                    let uv = u3[k];
                    let (tv, w) = corner_t[ti][k];
                    let normal = corner_normals[ti][k];
                    let key = seam_key(vi, uv, normal);
                    let idx = *key_map.entry(key).or_insert_with(|| {
                        let id = (positions.len() / 3) as u32;
                        let p = to_yup(verts[vi]);
                        let n = to_yup(normal);
                        let ty = to_yup(tv);
                        for ax in 0..3 {
                            min_p[ax] = min_p[ax].min(p[ax]);
                            max_p[ax] = max_p[ax].max(p[ax]);
                        }
                        positions.extend_from_slice(&p);
                        normals.extend_from_slice(&n);
                        tangents.extend_from_slice(&[ty[0], ty[1], ty[2], w as f32]);
                        uvs.push(uv.x as f32);
                        uvs.push((1.0 - uv.y) as f32);
                        id
                    });
                    bucket.push(idx);
                }
            }
        } else {
            // Pure indexed shared vertices (watertight & strictly convex in trimesh / PhysX / Godot!)
            // Compute smooth area-weighted vertex normals
            let mut v_norms = vec![Vec3::ZERO; verts.len()];
            for &t in tris {
                let n = (verts[t[1]] - verts[t[0]]).cross(verts[t[2]] - verts[t[0]]);
                v_norms[t[0]] = v_norms[t[0]] + n;
                v_norms[t[1]] = v_norms[t[1]] + n;
                v_norms[t[2]] = v_norms[t[2]] + n;
            }
            for n in &mut v_norms {
                *n = n.norm();
            }

            for (vi, &v) in verts.iter().enumerate() {
                let p = to_yup(v);
                let n = to_yup(v_norms[vi]);
                for ax in 0..3 {
                    min_p[ax] = min_p[ax].min(p[ax]);
                    max_p[ax] = max_p[ax].max(p[ax]);
                }
                positions.extend_from_slice(&p);
                normals.extend_from_slice(&n);
                uvs.push(0.0);
                uvs.push(0.0);
            }
            for (ti, &t) in tris.iter().enumerate() {
                let gltf_m = tri_mats
                    .and_then(|tm| tm.get(ti))
                    .and_then(|mi| mat_remap.get(mi).copied())
                    .unwrap_or(fixed_mat);
                let bucket = buckets.entry(gltf_m).or_default();
                let slot = (bucket.len() / 3) as u32;
                tri_to_bucket_slot[ti] = (gltf_m, slot);
                bucket_src_tris.entry(gltf_m).or_default().push(ti);
                bucket.push(t[0] as u32);
                bucket.push(t[1] as u32);
                bucket.push(t[2] as u32);
            }
        }

        // Optional Sculta analytic surface table & per-primitive quad/surface extras (omitted on quantized buffers)
        let mut surf_remap: BTreeMap<u16, i32> = BTreeMap::new();
        let mut mesh_extras_json = String::new();
        if !quantize && mesh_src.has_surfaces() {
            let conv_pt64 = |p: Vec3| -> [f64; 3] { [p.x, p.z, -p.y] };
            let conv_dir64 = |d: Vec3| -> [f64; 3] {
                let u = d.norm();
                [u.x, u.z, -u.y]
            };
            let mut surf_entries: Vec<String> = Vec::new();
            for sr in mesh_src.tri_surface.iter().flatten() {
                if surf_remap.contains_key(&sr.id) {
                    continue;
                }
                let Some(surf) = mesh_src.surfaces.get(sr.id as usize) else {
                    continue;
                };
                if !surf.is_valid() {
                    continue;
                }
                let entry = match *surf {
                    AnalyticSurface::Plane {
                        origin,
                        normal,
                        ref_dir,
                    } => {
                        let o = conv_pt64(origin);
                        let n = conv_dir64(normal);
                        let x = conv_dir64(ref_dir);
                        format!(
                            r#"{{"k":"plane","o":[{},{},{}],"n":[{},{},{}],"x":[{},{},{}]}}"#,
                            o[0], o[1], o[2], n[0], n[1], n[2], x[0], x[1], x[2]
                        )
                    }
                    AnalyticSurface::Cylinder {
                        origin,
                        axis,
                        ref_dir,
                        radius,
                    } => {
                        let o = conv_pt64(origin);
                        let a = conv_dir64(axis);
                        let x = conv_dir64(ref_dir);
                        format!(
                            r#"{{"k":"cyl","o":[{},{},{}],"a":[{},{},{}],"x":[{},{},{}],"r":{}}}"#,
                            o[0], o[1], o[2], a[0], a[1], a[2], x[0], x[1], x[2], radius
                        )
                    }
                    AnalyticSurface::Cone {
                        origin,
                        axis,
                        ref_dir,
                        base_radius,
                        semi_angle,
                    } => {
                        let o = conv_pt64(origin);
                        let a = conv_dir64(axis);
                        let x = conv_dir64(ref_dir);
                        format!(
                            r#"{{"k":"cone","o":[{},{},{}],"a":[{},{},{}],"x":[{},{},{}],"r":{},"sa":{}}}"#,
                            o[0], o[1], o[2], a[0], a[1], a[2], x[0], x[1], x[2], base_radius, semi_angle
                        )
                    }
                    AnalyticSurface::Sphere {
                        center,
                        axis,
                        ref_dir,
                        radius,
                    } => {
                        let c = conv_pt64(center);
                        let a = conv_dir64(axis);
                        let x = conv_dir64(ref_dir);
                        format!(
                            r#"{{"k":"sphere","c":[{},{},{}],"a":[{},{},{}],"x":[{},{},{}],"r":{}}}"#,
                            c[0], c[1], c[2], a[0], a[1], a[2], x[0], x[1], x[2], radius
                        )
                    }
                    AnalyticSurface::Torus {
                        center,
                        axis,
                        ref_dir,
                        major_radius,
                        minor_radius,
                    } => {
                        let c = conv_pt64(center);
                        let a = conv_dir64(axis);
                        let x = conv_dir64(ref_dir);
                        format!(
                            r#"{{"k":"torus","c":[{},{},{}],"a":[{},{},{}],"x":[{},{},{}],"r":{},"r2":{}}}"#,
                            c[0], c[1], c[2], a[0], a[1], a[2], x[0], x[1], x[2], major_radius, minor_radius
                        )
                    }
                };
                let code = (surf_entries.len() as i32) + 1;
                surf_entries.push(entry);
                surf_remap.insert(sr.id, code);
            }
            if !surf_entries.is_empty() {
                mesh_extras_json = format!(
                    r#","extras":{{"sculta_surfaces":[{}]}}"#,
                    surf_entries.join(",")
                );
            }
        }

        let mut bucket_quad_runs: BTreeMap<usize, Vec<[u32; 2]>> = BTreeMap::new();
        let mut bucket_quad_pairs: BTreeMap<usize, Vec<[u32; 2]>> = BTreeMap::new();
        if let Some(qr) = quad_opt.filter(|q| q.source_tris == tris.len()) {
            for q in &qr.quads {
                if tri_uvs.is_some() && !quad_uvs_continuous(mesh_src, q) {
                    continue;
                }
                let (m0, s0) = tri_to_bucket_slot[q.src_tris[0]];
                let (m1, s1) = tri_to_bucket_slot[q.src_tris[1]];
                if m0 != usize::MAX && m0 == m1 && s0 != s1 {
                    let (lo, hi) = if s0 < s1 { (s0, s1) } else { (s1, s0) };
                    if hi == lo + 1 {
                        let runs = bucket_quad_runs.entry(m0).or_default();
                        if let Some(last) = runs.last_mut().filter(|r| r[0] + r[1] * 2 == lo) {
                            last[1] += 1;
                        } else {
                            runs.push([lo, 1]);
                        }
                    } else {
                        bucket_quad_pairs.entry(m0).or_default().push([lo, hi]);
                    }
                }
            }
        }

        if positions.is_empty() {
            min_p = [0.0; 3];
            max_p = [0.0; 3];
        }
        let primitives: Vec<PrimPack> = if buckets.is_empty() {
            vec![PrimPack {
                mat_idx: fixed_mat,
                indices: Vec::new(),
                extras_json: String::new(),
            }]
        } else {
            buckets
                .into_iter()
                .map(|(mat_idx, indices)| {
                    let mut fields: Vec<String> = Vec::new();
                    if !surf_remap.is_empty() {
                        if let Some(src_list) = bucket_src_tris.get(&mat_idx) {
                            let mut rle: Vec<[i32; 2]> = Vec::new();
                            let mut any_nz = false;
                            for &ti in src_list {
                                let code = mesh_src
                                    .tri_surface
                                    .get(ti)
                                    .copied()
                                    .flatten()
                                    .and_then(|sr| {
                                        surf_remap
                                            .get(&sr.id)
                                            .copied()
                                            .map(|c| if sr.same_sense { c } else { -c })
                                    })
                                    .unwrap_or(0);
                                if code != 0 {
                                    any_nz = true;
                                }
                                if let Some(last) = rle.last_mut().filter(|r| r[1] == code) {
                                    last[0] += 1;
                                } else {
                                    rle.push([1, code]);
                                }
                            }
                            if any_nz {
                                let rle_s: Vec<String> = rle
                                    .into_iter()
                                    .map(|[cnt, c]| format!("[{cnt},{c}]"))
                                    .collect();
                                fields.push(format!(
                                    r#""sculta_tri_surfaces":[{}]"#,
                                    rle_s.join(",")
                                ));
                            }
                        }
                    }
                    if let Some(runs) = bucket_quad_runs.get(&mat_idx).filter(|r| !r.is_empty()) {
                        let rs: Vec<String> = runs
                            .iter()
                            .map(|[a, b]| format!("[{a},{b}]"))
                            .collect();
                        fields.push(format!(r#""quad_tris":[{}]"#, rs.join(",")));
                    }
                    if let Some(pairs) = bucket_quad_pairs.get(&mat_idx).filter(|p| !p.is_empty()) {
                        let ps: Vec<String> = pairs
                            .iter()
                            .map(|[a, b]| format!("[{a},{b}]"))
                            .collect();
                        fields.push(format!(r#""quad_pairs":[{}]"#, ps.join(",")));
                    }
                    let extras_json = if fields.is_empty() {
                        String::new()
                    } else {
                        format!(r#","extras":{{{}}}"#, fields.join(","))
                    };
                    PrimPack {
                        mat_idx,
                        indices,
                        extras_json,
                    }
                })
                .collect()
        };
        MeshPack {
            name,
            positions,
            normals,
            tangents,
            uvs,
            primitives,
            mesh_extras_json,
            min_p,
            max_p,
        }
    };

    let mut packs = Vec::new();
    let part_ids = asset.mesh.used_part_ids();
    let active_qr = asset
        .quad_report
        .as_deref()
        .filter(|q| q.source_tris == asset.mesh.tris.len());
    if part_ids.len() > 1 {
        // Multi-part assembly: export one named glTF visual node per preserved sub-part!
        for &pid in &part_ids {
            let (sub, sub_qr) = if let Some(qr) = active_qr {
                extract_part_mesh_and_quads(&asset.mesh, qr, pid)
            } else {
                (asset.mesh.extract_part_mesh(pid), None)
            };
            let sub_uv = if sub.has_uvs() {
                Some(sub.uvs.as_slice())
            } else {
                None
            };
            let sub_mat = if !is_baked && !unbaked_mats.is_empty() && sub.has_materials() {
                Some(sub.tri_mat.as_slice())
            } else {
                None
            };
            packs.push(pack_indexed(
                sub.name.clone(),
                &sub,
                sub_uv,
                sub_mat,
                0,
                sub_qr.as_ref(),
            ));
        }
    } else {
        let uv_opt = if asset.mesh.has_uvs() {
            Some(asset.mesh.uvs.as_slice())
        } else {
            None
        };
        let mat_slice = if !is_baked && !unbaked_mats.is_empty() {
            Some(asset.mesh.tri_mat.as_slice())
        } else {
            None
        };
        packs.push(pack_indexed(
            asset.mesh.name.clone(),
            &asset.mesh,
            uv_opt,
            mat_slice,
            0,
            active_qr,
        ));
    }

    // Export generated QEM LOD chain (`<name>_LOD1`, `<part>_LOD1`, ...)
    for (lod_name, lod_m) in asset.lods.iter() {
        let lod_parts = lod_m.used_part_ids();
        if lod_parts.len() > 1 {
            for &pid in &lod_parts {
                let sub = lod_m.extract_part_mesh(pid);
                let sub_uv = if sub.has_uvs() {
                    Some(sub.uvs.as_slice())
                } else {
                    None
                };
                let sub_mat = if !is_baked && !unbaked_mats.is_empty() && sub.has_materials() {
                    Some(sub.tri_mat.as_slice())
                } else {
                    None
                };
                packs.push(pack_indexed(
                    format!("{}_{lod_name}", sub.name),
                    &sub,
                    sub_uv,
                    sub_mat,
                    0,
                    None,
                ));
            }
        } else {
            let lod_uv = if lod_m.has_uvs() {
                Some(lod_m.uvs.as_slice())
            } else {
                None
            };
            let lod_mat = if !is_baked && !unbaked_mats.is_empty() && lod_m.has_materials() {
                Some(lod_m.tri_mat.as_slice())
            } else {
                None
            };
            packs.push(pack_indexed(
                format!("{}_{lod_name}", asset.mesh.name),
                lod_m,
                lod_uv,
                lod_mat,
                0,
                None,
            ));
        }
    }

    if include_hulls {
        if let Some(ref hr) = asset.hull_report {
            for h in &hr.hulls {
                let mut hm = Mesh::new(h.name.clone());
                hm.verts.clone_from(&h.verts);
                hm.tris.clone_from(&h.tris);
                packs.push(pack_indexed(
                    h.name.clone(),
                    &hm,
                    None,
                    None,
                    hull_mat_idx,
                    None,
                ));
            }
        }
    }

    let mut bin: Vec<u8> = Vec::new();
    let mut bvs: Vec<String> = Vec::new();
    let mut accs: Vec<String> = Vec::new();
    let mut meshes_json: Vec<String> = Vec::new();
    let mut nodes_json: Vec<String> = Vec::new();
    let mut scene_nodes: Vec<String> = Vec::new();

    for (mi, pk) in packs.iter().enumerate() {
        let vcnt = pk.positions.len() / 3;
        let escaped_name = json_escape_str(&pk.name);

        let (acc_pos, acc_norm, acc_uv, acc_tan_opt, node_trs) = if quantize && vcnt > 0 {
            let mut center = [0.0f64; 3];
            let mut scale = [1.0f64; 3];
            let mut inv_scale = [1.0f64; 3];
            for ax in 0..3 {
                let lo = pk.min_p[ax] as f64;
                let hi = pk.max_p[ax] as f64;
                center[ax] = 0.5 * (lo + hi);
                let half = (0.5 * (hi - lo)).max(1e-6);
                scale[ax] = half / 32767.0;
                inv_scale[ax] = 32767.0 / half;
            }

            // POSITION: i16 VEC3 padded to 8-byte stride (glTF 2.0 4-byte alignment rule)
            while bin.len() % 4 != 0 {
                bin.push(0);
            }
            let bv_pos = bvs.len();
            let off = bin.len();
            let mut qmin = [i16::MAX; 3];
            let mut qmax = [i16::MIN; 3];
            for p in pk.positions.chunks_exact(3) {
                for ax in 0..3 {
                    let q = (((p[ax] as f64) - center[ax]) * inv_scale[ax])
                        .round()
                        .clamp(-32767.0, 32767.0) as i16;
                    qmin[ax] = qmin[ax].min(q);
                    qmax[ax] = qmax[ax].max(q);
                    bin.extend_from_slice(&q.to_le_bytes());
                }
                bin.extend_from_slice(&0i16.to_le_bytes());
            }
            bvs.push(format!(
                r#"{{"buffer":0,"byteOffset":{off},"byteLength":{},"byteStride":8,"target":34962}}"#,
                bin.len() - off
            ));
            let acc_pos = accs.len();
            accs.push(format!(
                r#"{{"bufferView":{bv_pos},"componentType":5122,"count":{vcnt},"type":"VEC3","min":[{},{},{}],"max":[{},{},{}]}}"#,
                qmin[0], qmin[1], qmin[2], qmax[0], qmax[1], qmax[2]
            ));

            // NORMAL: i8 VEC3 normalized, padded to 4-byte stride (3x smaller than f32!)
            while bin.len() % 4 != 0 {
                bin.push(0);
            }
            let bv_norm = bvs.len();
            let off = bin.len();
            for n in pk.normals.chunks_exact(3) {
                let qx = (n[0] * 127.0).round().clamp(-127.0, 127.0) as i8;
                let qy = (n[1] * 127.0).round().clamp(-127.0, 127.0) as i8;
                let qz = (n[2] * 127.0).round().clamp(-127.0, 127.0) as i8;
                bin.push(qx as u8);
                bin.push(qy as u8);
                bin.push(qz as u8);
                bin.push(0);
            }
            bvs.push(format!(
                r#"{{"buffer":0,"byteOffset":{off},"byteLength":{},"byteStride":4,"target":34962}}"#,
                bin.len() - off
            ));
            let acc_norm = accs.len();
            accs.push(format!(
                r#"{{"bufferView":{bv_norm},"componentType":5120,"normalized":true,"count":{vcnt},"type":"VEC3"}}"#
            ));

            // TEXCOORD_0: u16 VEC2 normalized when in [0, 1], else f32 fallback
            let uv_in_unit = pk.uvs.iter().all(|&u| u >= -1e-4 && u <= 1.0 + 1e-4);
            while bin.len() % 4 != 0 {
                bin.push(0);
            }
            let bv_uv = bvs.len();
            let off = bin.len();
            let acc_uv = accs.len();
            if uv_in_unit {
                for &u in &pk.uvs {
                    let q = (u.clamp(0.0, 1.0) * 65535.0).round() as u16;
                    bin.extend_from_slice(&q.to_le_bytes());
                }
                bvs.push(format!(
                    r#"{{"buffer":0,"byteOffset":{off},"byteLength":{},"target":34962}}"#,
                    bin.len() - off
                ));
                accs.push(format!(
                    r#"{{"bufferView":{bv_uv},"componentType":5123,"normalized":true,"count":{vcnt},"type":"VEC2"}}"#
                ));
            } else {
                for &u in &pk.uvs {
                    bin.extend_from_slice(&u.to_le_bytes());
                }
                bvs.push(format!(
                    r#"{{"buffer":0,"byteOffset":{off},"byteLength":{},"target":34962}}"#,
                    bin.len() - off
                ));
                accs.push(format!(
                    r#"{{"bufferView":{bv_uv},"componentType":5126,"count":{vcnt},"type":"VEC2"}}"#
                ));
            }

            // TANGENT: i8 VEC4 normalized (4x smaller than f32!)
            let acc_tan_opt = if !pk.tangents.is_empty() {
                while bin.len() % 4 != 0 {
                    bin.push(0);
                }
                let bv_tan = bvs.len();
                let off = bin.len();
                for t4 in pk.tangents.chunks_exact(4) {
                    bin.push((t4[0] * 127.0).round().clamp(-127.0, 127.0) as i8 as u8);
                    bin.push((t4[1] * 127.0).round().clamp(-127.0, 127.0) as i8 as u8);
                    bin.push((t4[2] * 127.0).round().clamp(-127.0, 127.0) as i8 as u8);
                    bin.push(if t4[3] < 0.0 { (-127i8) as u8 } else { 127u8 });
                }
                bvs.push(format!(
                    r#"{{"buffer":0,"byteOffset":{off},"byteLength":{},"target":34962}}"#,
                    bin.len() - off
                ));
                let acc_tan = accs.len();
                accs.push(format!(
                    r#"{{"bufferView":{bv_tan},"componentType":5120,"normalized":true,"count":{vcnt},"type":"VEC4"}}"#
                ));
                Some(acc_tan)
            } else {
                None
            };

            let trs = format!(
                r#","translation":[{:.7},{:.7},{:.7}],"scale":[{:.9},{:.9},{:.9}]"#,
                center[0], center[1], center[2], scale[0], scale[1], scale[2]
            );
            (acc_pos, acc_norm, acc_uv, acc_tan_opt, trs)
        } else {
            while bin.len() % 4 != 0 {
                bin.push(0);
            }
            let bv_pos = bvs.len();
            let off = bin.len();
            for v in &pk.positions {
                bin.extend_from_slice(&v.to_le_bytes());
            }
            bvs.push(format!(
                r#"{{"buffer":0,"byteOffset":{off},"byteLength":{},"target":34962}}"#,
                bin.len() - off
            ));

            let bv_norm = bvs.len();
            let off = bin.len();
            for v in &pk.normals {
                bin.extend_from_slice(&v.to_le_bytes());
            }
            bvs.push(format!(
                r#"{{"buffer":0,"byteOffset":{off},"byteLength":{},"target":34962}}"#,
                bin.len() - off
            ));

            let bv_uv = bvs.len();
            let off = bin.len();
            for v in &pk.uvs {
                bin.extend_from_slice(&v.to_le_bytes());
            }
            bvs.push(format!(
                r#"{{"buffer":0,"byteOffset":{off},"byteLength":{},"target":34962}}"#,
                bin.len() - off
            ));

            let acc_tan_opt = if !pk.tangents.is_empty() {
                let bv_tan = bvs.len();
                let off = bin.len();
                for v in &pk.tangents {
                    bin.extend_from_slice(&v.to_le_bytes());
                }
                bvs.push(format!(
                    r#"{{"buffer":0,"byteOffset":{off},"byteLength":{},"target":34962}}"#,
                    bin.len() - off
                ));
                let acc_tan = accs.len();
                accs.push(format!(
                    r#"{{"bufferView":{bv_tan},"componentType":5126,"count":{vcnt},"type":"VEC4"}}"#
                ));
                Some(acc_tan)
            } else {
                None
            };

            let acc_pos = accs.len();
            accs.push(format!(
                r#"{{"bufferView":{bv_pos},"componentType":5126,"count":{vcnt},"type":"VEC3","min":[{:.4},{:.4},{:.4}],"max":[{:.4},{:.4},{:.4}]}}"#,
                pk.min_p[0], pk.min_p[1], pk.min_p[2], pk.max_p[0], pk.max_p[1], pk.max_p[2]
            ));
            let acc_norm = accs.len();
            accs.push(format!(
                r#"{{"bufferView":{bv_norm},"componentType":5126,"count":{vcnt},"type":"VEC3"}}"#
            ));
            let acc_uv = accs.len();
            accs.push(format!(
                r#"{{"bufferView":{bv_uv},"componentType":5126,"count":{vcnt},"type":"VEC2"}}"#
            ));
            (acc_pos, acc_norm, acc_uv, acc_tan_opt, String::new())
        };

        let attrs = if let Some(acc_tan) = acc_tan_opt {
            format!(
                r#""POSITION":{acc_pos},"NORMAL":{acc_norm},"TANGENT":{acc_tan},"TEXCOORD_0":{acc_uv}"#
            )
        } else {
            format!(r#""POSITION":{acc_pos},"NORMAL":{acc_norm},"TEXCOORD_0":{acc_uv}"#)
        };

        let mut prims_json: Vec<String> = Vec::with_capacity(pk.primitives.len());
        let use_u16_idx = quantize && vcnt <= 65535;
        for pp in &pk.primitives {
            let mat_idx = pp.mat_idx;
            let indices = &pp.indices;
            let p_ext = &pp.extras_json;
            while bin.len() % 4 != 0 {
                bin.push(0);
            }
            let bv_idx = bvs.len();
            let off = bin.len();
            let comp_type = if use_u16_idx {
                for &idx in indices {
                    bin.extend_from_slice(&(idx as u16).to_le_bytes());
                }
                5123u32
            } else {
                for &idx in indices {
                    bin.extend_from_slice(&idx.to_le_bytes());
                }
                5125u32
            };
            bvs.push(format!(
                r#"{{"buffer":0,"byteOffset":{off},"byteLength":{},"target":34963}}"#,
                bin.len() - off
            ));
            let acc_idx = accs.len();
            accs.push(format!(
                r#"{{"bufferView":{bv_idx},"componentType":{comp_type},"count":{},"type":"SCALAR"}}"#,
                indices.len()
            ));
            prims_json.push(format!(
                r#"{{"attributes":{{{attrs}}},"indices":{acc_idx},"material":{mat_idx}{p_ext}}}"#
            ));
        }

        let m_ext = &pk.mesh_extras_json;
        meshes_json.push(format!(
            r#"{{"name":{escaped_name},"primitives":[{}]{m_ext}}}"#,
            prims_json.join(",")
        ));
        nodes_json.push(format!(
            r#"{{"mesh":{mi},"name":{escaped_name}{node_trs}}}"#
        ));
        scene_nodes.push(mi.to_string());
    }

    let fmt_emissive = |e: [f32; 3]| -> String {
        if e[0] > 1e-4 || e[1] > 1e-4 || e[2] > 1e-4 {
            format!(r#","emissiveFactor":[{:.4},{:.4},{:.4}]"#, e[0], e[1], e[2])
        } else {
            String::new()
        }
    };

    // Build glTF materials[] & optional embedded PBR Normal / ORM / AO / Albedo PNG textures
    let mut textures_chunk = String::new();
    let mut materials_json: Vec<String> = Vec::new();

    if let (Some(ref br), true) = (&asset.bake_report, asset.mesh.has_uvs()) {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let bv_nrm = bvs.len();
        let off_n = bin.len();
        bin.extend_from_slice(&br.normal_png);
        bvs.push(format!(
            r#"{{"buffer":0,"byteOffset":{off_n},"byteLength":{}}}"#,
            br.normal_png.len()
        ));

        // Multi-material Forma assemblies share a single glTF 2.0 Packed ORM PNG (`R=AO, G=Roughness, B=Metallic`)
        // across both `occlusionTexture` and `metallicRoughnessTexture` (1 draw call, zero duplicate image!).
        let use_packed_orm = multi_mat_source && br.orm_png.is_some();
        let occ_bytes: &[u8] = if use_packed_orm {
            br.orm_png.as_deref().unwrap_or(&br.ao_png)
        } else {
            &br.ao_png
        };
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let bv_occ = bvs.len();
        let off_a = bin.len();
        bin.extend_from_slice(occ_bytes);
        bvs.push(format!(
            r#"{{"buffer":0,"byteOffset":{off_a},"byteLength":{}}}"#,
            occ_bytes.len()
        ));

        let mut images = vec![
            format!(r#"{{"bufferView":{bv_nrm},"mimeType":"image/png"}}"#),
            format!(r#"{{"bufferView":{bv_occ},"mimeType":"image/png"}}"#),
        ];
        let mut textures = vec![
            r#"{"sampler":0,"source":0}"#.to_string(),
            r#"{"sampler":0,"source":1}"#.to_string(),
        ];

        let primary_mat = asset
            .mesh
            .materials
            .first()
            .or_else(|| asset.high_mesh.as_deref().and_then(|h| h.materials.first()))
            .cloned()
            .unwrap_or_default();

        let pbr_base = if let Some(ref alb_png) = br.albedo_png {
            while bin.len() % 4 != 0 {
                bin.push(0);
            }
            let bv_alb = bvs.len();
            let off_c = bin.len();
            bin.extend_from_slice(alb_png);
            bvs.push(format!(
                r#"{{"buffer":0,"byteOffset":{off_c},"byteLength":{}}}"#,
                alb_png.len()
            ));
            images.push(format!(
                r#"{{"bufferView":{bv_alb},"mimeType":"image/png"}}"#
            ));
            textures.push(r#"{"sampler":0,"source":2}"#.to_string());
            if use_packed_orm {
                r#""baseColorTexture":{"index":2},"metallicRoughnessTexture":{"index":1},"metallicFactor":1.0,"roughnessFactor":1.0"#.to_string()
            } else {
                format!(
                    r#""baseColorTexture":{{"index":2}},"metallicFactor":{:.4},"roughnessFactor":{:.4}"#,
                    primary_mat.metallic, primary_mat.roughness
                )
            }
        } else if use_packed_orm {
            format!(
                r#""baseColorFactor":[{:.4},{:.4},{:.4},{:.4}],"metallicRoughnessTexture":{{"index":1}},"metallicFactor":1.0,"roughnessFactor":1.0"#,
                primary_mat.base_color[0],
                primary_mat.base_color[1],
                primary_mat.base_color[2],
                primary_mat.base_color[3]
            )
        } else {
            format!(
                r#""baseColorFactor":[{:.4},{:.4},{:.4},{:.4}],"metallicFactor":{:.4},"roughnessFactor":{:.4}"#,
                primary_mat.base_color[0],
                primary_mat.base_color[1],
                primary_mat.base_color[2],
                primary_mat.base_color[3],
                primary_mat.metallic,
                primary_mat.roughness
            )
        };

        textures_chunk = format!(
            r#""samplers":[{{"magFilter":9729,"minFilter":9987,"wrapS":33071,"wrapT":33071}}],"images":[{}],"textures":[{}],"#,
            images.join(","),
            textures.join(",")
        );
        let mname = if multi_mat_source {
            json_escape_str("asset_baked_pbr")
        } else {
            json_escape_str(&primary_mat.name)
        };
        let em = if multi_mat_source {
            String::new()
        } else {
            fmt_emissive(primary_mat.emissive)
        };
        materials_json.push(format!(
            r#"{{"name":{mname},"pbrMetallicRoughness":{{{pbr_base}}},"normalTexture":{{"index":0}},"occlusionTexture":{{"index":1,"strength":1.0}}{em}}}"#
        ));
    } else if !unbaked_mats.is_empty() {
        // Re-embed each material's source baseColorTexture (deduplicated), so a textured asset
        // that is only transformed, cleaned or given hulls keeps its look without `bake_maps`.
        let mut images: Vec<String> = Vec::new();
        let mut seen: Vec<(*const Texture2D, usize)> = Vec::new();
        for m in &unbaked_mats {
            let tex = m
                .albedo_tex
                .as_ref()
                .or(if unbaked_mats.len() == 1 { asset.mesh.albedo_tex.as_ref() } else { None })
                .filter(|t| asset.mesh.has_uvs() && t.rgba.len() == (t.width * t.height * 4) as usize);
            let tex_idx = tex.map(|t| {
                let key = Arc::as_ptr(t);
                if let Some(&(_, i)) = seen.iter().find(|(k, _)| *k == key) {
                    return i;
                }
                let png = crate::png::encode_png_rgba(&t.rgba, t.width, t.height);
                while bin.len() % 4 != 0 {
                    bin.push(0);
                }
                let bv = bvs.len();
                let off = bin.len();
                bin.extend_from_slice(&png);
                bvs.push(format!(r#"{{"buffer":0,"byteOffset":{off},"byteLength":{}}}"#, png.len()));
                images.push(format!(r#"{{"bufferView":{bv},"mimeType":"image/png"}}"#));
                seen.push((key, images.len() - 1));
                images.len() - 1
            });
            let base_tex = tex_idx
                .map(|i| format!(r#""baseColorTexture":{{"index":{i}}},"#))
                .unwrap_or_default();
            let mname = json_escape_str(&m.name);
            let em = fmt_emissive(m.emissive);
            materials_json.push(format!(
                r#"{{"name":{mname},"pbrMetallicRoughness":{{{base_tex}"baseColorFactor":[{:.4},{:.4},{:.4},{:.4}],"metallicFactor":{:.4},"roughnessFactor":{:.4}}}{em}}}"#,
                m.base_color[0], m.base_color[1], m.base_color[2], m.base_color[3],
                m.metallic, m.roughness
            ));
        }
        if !images.is_empty() {
            let textures: Vec<String> =
                (0..images.len()).map(|i| format!(r#"{{"sampler":0,"source":{i}}}"#)).collect();
            textures_chunk = format!(
                r#""samplers":[{{"magFilter":9729,"minFilter":9987,"wrapS":10497,"wrapT":10497}}],"images":[{}],"textures":[{}],"#,
                images.join(","),
                textures.join(",")
            );
        }
    } else {
        materials_json.push(
            r#"{"name":"asset_pbr","pbrMetallicRoughness":{"baseColorFactor":[0.74,0.78,0.84,1],"metallicFactor":0.1,"roughnessFactor":0.6}}"#.to_string()
        );
    }

    materials_json.push(
        r#"{"name":"collision_hull","alphaMode":"BLEND","pbrMetallicRoughness":{"baseColorFactor":[0.20,0.82,0.55,0.30],"metallicFactor":0.0,"roughnessFactor":0.9}}"#.to_string()
    );

    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let ext_chunk = if quantize {
        r#""extensionsUsed":["KHR_mesh_quantization"],"extensionsRequired":["KHR_mesh_quantization"],"#
    } else {
        ""
    };

    let json = format!(
        concat!(
            r#"{{"asset":{{"version":"2.0","generator":"hullyeah"}},{}"scene":0,"scenes":[{{"nodes":[{}]}}],"#,
            r#""nodes":[{}],"#,
            r#"{}"#,
            r#""materials":[{}],"#,
            r#""meshes":[{}],"#,
            r#""buffers":[{{"byteLength":{}}}],"#,
            r#""bufferViews":[{}],"#,
            r#""accessors":[{}]}}"#
        ),
        ext_chunk,
        scene_nodes.join(","),
        nodes_json.join(","),
        textures_chunk,
        materials_json.join(","),
        meshes_json.join(","),
        bin.len(),
        bvs.join(","),
        accs.join(","),
    );

    let mut json_bytes = json.into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);
    glb
}

fn extract_part_mesh_and_quads(
    m: &Mesh,
    qr: &QuadReport,
    part_id: u16,
) -> (Mesh, Option<QuadReport>) {
    let pname = m
        .part_names
        .get(part_id as usize)
        .cloned()
        .unwrap_or_else(|| format!("{}_p{}", m.name, part_id));
    let mut sub = Mesh::new(pname);
    sub.albedo_tex = m.albedo_tex.clone();
    sub.materials = m.materials.clone();
    sub.surfaces = m.surfaces.clone();
    let keep_uvs = m.has_uvs();
    let keep_colors = m.has_colors();
    let keep_mats = m.has_materials();
    let keep_surfs = m.has_surfaces();
    let mut v_remap = vec![usize::MAX; m.verts.len()];
    let mut t_remap = vec![usize::MAX; m.tris.len()];

    for (ti, &t) in m.tris.iter().enumerate() {
        if m.has_parts() && m.tri_part[ti] != part_id {
            continue;
        }
        let mut nt = [0usize; 3];
        for k in 0..3 {
            let vi = t[k];
            if v_remap[vi] == usize::MAX {
                v_remap[vi] = sub.verts.len();
                sub.verts.push(m.verts[vi]);
                if keep_colors {
                    sub.colors.push(m.colors[vi]);
                }
            }
            nt[k] = v_remap[vi];
        }
        t_remap[ti] = sub.tris.len();
        sub.tris.push(nt);
        if keep_uvs {
            sub.uvs.push(m.uvs[ti]);
        }
        if keep_mats {
            sub.tri_mat.push(m.tri_mat[ti]);
        }
        if keep_surfs {
            sub.tri_surface.push(m.tri_surface[ti]);
        }
    }

    let mut quads = Vec::new();
    for q in &qr.quads {
        if q.part != Some(part_id) {
            continue;
        }
        let nt0 = t_remap[q.src_tris[0]];
        let nt1 = t_remap[q.src_tris[1]];
        if nt0 == usize::MAX || nt1 == usize::MAX {
            continue;
        }
        let nv = [
            v_remap[q.verts[0]],
            v_remap[q.verts[1]],
            v_remap[q.verts[2]],
            v_remap[q.verts[3]],
        ];
        if nv.contains(&usize::MAX) {
            continue;
        }
        let nuv = [
            (t_remap[q.uv_corners[0].0], q.uv_corners[0].1),
            (t_remap[q.uv_corners[1].0], q.uv_corners[1].1),
            (t_remap[q.uv_corners[2].0], q.uv_corners[2].1),
            (t_remap[q.uv_corners[3].0], q.uv_corners[3].1),
        ];
        quads.push(QuadFace {
            verts: nv,
            src_tris: [nt0, nt1],
            uv_corners: nuv,
            mat: q.mat,
            part: None,
        });
    }
    let mut residual_tris = Vec::new();
    for &ti in &qr.residual_tris {
        if ti < t_remap.len() && t_remap[ti] != usize::MAX {
            residual_tris.push(t_remap[ti]);
        }
    }
    let lm = compute_quad_layout_metrics(&sub, &quads, &residual_tris, 30.0);
    let sub_qr = QuadReport {
        source_tris: sub.tris.len(),
        quad_tri_ratio: if sub.tris.is_empty() {
            0.0
        } else {
            (2 * quads.len()) as f64 / sub.tris.len() as f64
        },
        quad_face_ratio: {
            let tf = quads.len() + residual_tris.len();
            if tf == 0 {
                0.0
            } else {
                quads.len() as f64 / tf as f64
            }
        },
        quads,
        residual_tris,
        mean_angle_dev_deg: qr.mean_angle_dev_deg,
        angle_outliers_pct: qr.angle_outliers_pct,
        mean_dihedral_deg: qr.mean_dihedral_deg,
        non_manifold_edges: qr.non_manifold_edges,
        face_loop_simplicity: lm.face_loop_simplicity,
        edge_loop_simplicity: lm.edge_loop_simplicity,
        loop_simplicity: lm.loop_simplicity,
        chart_count: lm.chart_count,
        irregular_verts: lm.irregular_verts,
        scaled_jacobian_min: lm.scaled_jacobian_min,
        scaled_jacobian_mean: lm.scaled_jacobian_mean,
    };
    (sub, Some(sub_qr))
}

/// Export pure-Rust OpenUSD `.usda` with visual `UsdGeomMesh` + `primvars:st` UVs
/// and `UsdPhysics.CollisionAPI` (`convexHull`) prims for Unreal Engine 5 & Godot 4.
pub fn export_usda(asset: &AssetState, meters_per_unit: f64) -> String {
    let scale = 1.0 / meters_per_unit.max(1e-4);
    let m = &asset.mesh;
    let mut s = String::with_capacity(m.verts.len() * 48 + m.tris.len() * 32 + 2048);
    let _ = writeln!(
        s,
        "#usda 1.0\n(\n    defaultPrim = \"Asset\"\n    metersPerUnit = {meters_per_unit}\n    upAxis = \"Z\"\n)\n"
    );
    if m.used_part_count() > 1 {
        s.push_str("def Xform \"Asset\"\n{\n");
    } else {
        s.push_str("def Xform \"Asset\" (\n    prepend apiSchemas = [\"PhysicsRigidBodyAPI\", \"PhysicsMassAPI\"]\n)\n{\n");
    }

    // Emit preserved UsdPreviewSurface materials when present (single-material binding or multi-material GeomSubsets)
    let mut usd_mat_map: BTreeMap<u16, String> = BTreeMap::new();
    if m.has_materials() {
        let mut used_ids: Vec<u16> = Vec::new();
        for &mi in &m.tri_mat {
            if !usd_mat_map.contains_key(&mi) {
                let raw_name = m
                    .materials
                    .get(mi as usize)
                    .map(|x| x.name.as_str())
                    .unwrap_or("mat");
                let safe: String = raw_name
                    .chars()
                    .map(|c| {
                        if c.is_ascii_alphanumeric() || c == '_' {
                            c
                        } else {
                            '_'
                        }
                    })
                    .collect();
                let safe = if safe.is_empty() || safe.as_bytes()[0].is_ascii_digit() {
                    format!("Mat_{mi}_{safe}")
                } else {
                    format!("{safe}_{mi}")
                };
                usd_mat_map.insert(mi, safe);
                used_ids.push(mi);
            }
        }
        if !used_ids.is_empty() {
            s.push_str("    def Scope \"Materials\"\n    {\n");
            for mi in used_ids {
                let pm = m.materials.get(mi as usize).cloned().unwrap_or_default();
                let mprim = &usd_mat_map[&mi];
                let _ = write!(
                    s,
                    "        def Material \"{mprim}\"\n        {{\n\
                             token outputs:surface.connect = </Asset/Materials/{mprim}/PBRShader.outputs:surface>\n\
                             def Shader \"PBRShader\"\n            {{\n\
                                 uniform token info:id = \"UsdPreviewSurface\"\n\
                                 color3f inputs:diffuseColor = ({:.4}, {:.4}, {:.4})\n\
                                 float inputs:metallic = {:.4}\n\
                                 float inputs:roughness = {:.4}\n\
                                 token outputs:surface\n            }}\n        }}\n",
                    pm.base_color[0], pm.base_color[1], pm.base_color[2], pm.metallic, pm.roughness
                );
            }
            s.push_str("    }\n\n");
        }
    }

    let sanitize_usd = |raw: &str, idx: usize| -> String {
        let safe: String = raw
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        if safe.is_empty() || safe.as_bytes()[0].is_ascii_digit() {
            format!("Part_{idx}_{safe}")
        } else {
            safe
        }
    };

    let write_usd_mesh = |out: &mut String,
                          indent: &str,
                          prim_name: &str,
                          mesh_ref: &Mesh,
                          quad_opt: Option<&QuadReport>| {
        let _ = writeln!(out, "{indent}def Mesh \"{prim_name}\"\n{indent}{{");
        let sub_used_mats: Vec<u16> = if mesh_ref.has_materials() {
            let mut u = Vec::new();
            for &mi in &mesh_ref.tri_mat {
                if !u.contains(&mi) && usd_mat_map.contains_key(&mi) {
                    u.push(mi);
                }
            }
            u
        } else {
            Vec::new()
        };
        if sub_used_mats.len() == 1 {
            let mprim = &usd_mat_map[&sub_used_mats[0]];
            let _ = writeln!(
                out,
                "{indent}    rel material:binding = </Asset/Materials/{mprim}>"
            );
        }

        let has_uvs = mesh_ref.has_uvs();
        let has_mats = mesh_ref.has_materials();
        let mut by_mat: BTreeMap<u16, Vec<String>> = BTreeMap::new();

        if let Some(qr) = quad_opt.filter(|q| q.source_tris == mesh_ref.tris.len()) {
            let mut counts: Vec<&str> = Vec::with_capacity(qr.total_faces());
            let mut idxs: Vec<String> =
                Vec::with_capacity(qr.quads.len() * 4 + qr.residual_tris.len() * 3);
            let mut uvs: Vec<String> = if has_uvs {
                Vec::with_capacity(qr.quads.len() * 4 + qr.residual_tris.len() * 3)
            } else {
                Vec::new()
            };
            let mut emitted_polys: Vec<UsdEmittedPoly> = Vec::with_capacity(qr.total_faces());
            let mut face_idx = 0usize;
            let mut extra_tris: Vec<usize> = Vec::new();

            for q in &qr.quads {
                if has_uvs && !quad_uvs_continuous(mesh_ref, q) {
                    extra_tris.push(q.src_tris[0]);
                    extra_tris.push(q.src_tris[1]);
                } else {
                    counts.push("4");
                    for &vi in &q.verts {
                        idxs.push(vi.to_string());
                    }
                    emitted_polys.push(UsdEmittedPoly::Quad {
                        verts: q.verts,
                        src_tris: q.src_tris,
                    });
                    if has_uvs {
                        for &(ti, ci) in &q.uv_corners {
                            let u = mesh_ref.uvs[ti][ci as usize];
                            uvs.push(format!("({:.4}, {:.4})", u.x, u.y));
                        }
                    }
                    if sub_used_mats.len() > 1 {
                        if let Some(mi) = q.mat {
                            if usd_mat_map.contains_key(&mi) {
                                by_mat.entry(mi).or_default().push(face_idx.to_string());
                            }
                        }
                    }
                    face_idx += 1;
                }
            }
            for ti in extra_tris
                .into_iter()
                .chain(qr.residual_tris.iter().copied())
            {
                let t = mesh_ref.tris[ti];
                counts.push("3");
                idxs.push(t[0].to_string());
                idxs.push(t[1].to_string());
                idxs.push(t[2].to_string());
                emitted_polys.push(UsdEmittedPoly::Tri {
                    verts: t,
                    src_tri: ti,
                });
                if has_uvs {
                    for u in &mesh_ref.uvs[ti] {
                        uvs.push(format!("({:.4}, {:.4})", u.x, u.y));
                    }
                }
                if sub_used_mats.len() > 1 && has_mats {
                    let mi = mesh_ref.tri_mat[ti];
                    if usd_mat_map.contains_key(&mi) {
                        by_mat.entry(mi).or_default().push(face_idx.to_string());
                    }
                }
                face_idx += 1;
            }

            let has_emitted_quads = emitted_polys
                .iter()
                .any(|p| matches!(p, UsdEmittedPoly::Quad { .. }));
            if has_emitted_quads {
                let _ = writeln!(
                    out,
                    "{indent}    uniform token subdivisionScheme = \"catmullClark\""
                );
                let _ = writeln!(
                    out,
                    "{indent}    uniform token interpolateBoundary = \"edgeAndCorner\""
                );
                if has_uvs {
                    let _ = writeln!(
                        out,
                        "{indent}    uniform token faceVaryingLinearInterpolation = \"cornersPlus1\""
                    );
                }
            } else {
                let _ = writeln!(
                    out,
                    "{indent}    uniform token subdivisionScheme = \"none\""
                );
            }

            let _ = writeln!(
                out,
                "{indent}    int[] faceVertexCounts = [{}]",
                counts.join(", ")
            );
            let _ = writeln!(
                out,
                "{indent}    int[] faceVertexIndices = [{}]",
                idxs.join(", ")
            );
            let pts: Vec<String> = mesh_ref
                .verts
                .iter()
                .map(|v| {
                    format!(
                        "({:.4}, {:.4}, {:.4})",
                        v.x * scale,
                        v.y * scale,
                        v.z * scale
                    )
                })
                .collect();
            let _ = writeln!(out, "{indent}    point3f[] points = [{}]", pts.join(", "));

            if has_emitted_quads {
                let osd = extract_opensubdiv_creases(mesh_ref, &emitted_polys);
                if !osd.crease_lengths.is_empty() {
                    let c_idx: Vec<String> =
                        osd.crease_indices.iter().map(usize::to_string).collect();
                    let c_len: Vec<String> =
                        osd.crease_lengths.iter().map(usize::to_string).collect();
                    let c_shp: Vec<String> = osd
                        .crease_sharpnesses_q2
                        .iter()
                        .map(|&q| format!("{:.1}", f64::from(q) * 0.5))
                        .collect();
                    let _ = writeln!(
                        out,
                        "{indent}    int[] creaseIndices = [{}]",
                        c_idx.join(", ")
                    );
                    let _ = writeln!(
                        out,
                        "{indent}    int[] creaseLengths = [{}]",
                        c_len.join(", ")
                    );
                    let _ = writeln!(
                        out,
                        "{indent}    float[] creaseSharpnesses = [{}]",
                        c_shp.join(", ")
                    );
                }
                if !osd.corner_indices.is_empty() {
                    let k_idx: Vec<String> =
                        osd.corner_indices.iter().map(usize::to_string).collect();
                    let k_shp: Vec<String> = osd
                        .corner_sharpnesses_q2
                        .iter()
                        .map(|&q| format!("{:.1}", f64::from(q) * 0.5))
                        .collect();
                    let _ = writeln!(
                        out,
                        "{indent}    int[] cornerIndices = [{}]",
                        k_idx.join(", ")
                    );
                    let _ = writeln!(
                        out,
                        "{indent}    float[] cornerSharpnesses = [{}]",
                        k_shp.join(", ")
                    );
                }
            }

            if has_uvs {
                let _ = writeln!(out, "{indent}    texCoord2f[] primvars:st = [{}] (\n{indent}        interpolation = \"faceVarying\"\n{indent}    )", uvs.join(", "));
            }
        } else {
            let _ = writeln!(
                out,
                "{indent}    uniform token subdivisionScheme = \"none\""
            );
            let counts = vec!["3"; mesh_ref.tris.len()].join(", ");
            let _ = writeln!(out, "{indent}    int[] faceVertexCounts = [{counts}]");
            let idxs: Vec<String> = mesh_ref
                .tris
                .iter()
                .flat_map(|t| [t[0].to_string(), t[1].to_string(), t[2].to_string()])
                .collect();
            let _ = writeln!(
                out,
                "{indent}    int[] faceVertexIndices = [{}]",
                idxs.join(", ")
            );
            let pts: Vec<String> = mesh_ref
                .verts
                .iter()
                .map(|v| {
                    format!(
                        "({:.4}, {:.4}, {:.4})",
                        v.x * scale,
                        v.y * scale,
                        v.z * scale
                    )
                })
                .collect();
            let _ = writeln!(out, "{indent}    point3f[] points = [{}]", pts.join(", "));
            if has_uvs {
                let uvs: Vec<String> = mesh_ref
                    .uvs
                    .iter()
                    .flat_map(|u3| u3.iter())
                    .map(|u| format!("({:.4}, {:.4})", u.x, u.y))
                    .collect();
                let _ = writeln!(out, "{indent}    texCoord2f[] primvars:st = [{}] (\n{indent}        interpolation = \"faceVarying\"\n{indent}    )", uvs.join(", "));
            }
            if sub_used_mats.len() > 1 {
                for (ti, &mi) in mesh_ref.tri_mat.iter().enumerate() {
                    if usd_mat_map.contains_key(&mi) {
                        by_mat.entry(mi).or_default().push(ti.to_string());
                    }
                }
            }
        }
        if sub_used_mats.len() > 1 {
            for (mi, faces) in by_mat {
                let mprim = &usd_mat_map[&mi];
                let _ = write!(
                    out,
                    "{indent}    def GeomSubset \"subset_{mprim}\"\n{indent}    {{\n\
                     {indent}        uniform token elementType = \"face\"\n\
                     {indent}        uniform token familyName = \"materialBind\"\n\
                     {indent}        int[] indices = [{}]\n\
                     {indent}        rel material:binding = </Asset/Materials/{mprim}>\n{indent}    }}\n",
                    faces.join(", ")
                );
            }
        }
        let _ = writeln!(out, "{indent}}}");
    };

    let part_ids = m.used_part_ids();
    let per_part_hulls = asset
        .hull_report
        .as_ref()
        .map_or(false, |hr| hr.hulls.iter().any(|h| h.part_name.is_some()));

    let phys_arc = asset
        .physics_report
        .clone()
        .unwrap_or_else(|| Arc::new(compute_physics_report(m, None, None)));
    let write_usd_mass = |out: &mut String, indent: &str, bi: &BodyInertia| {
        let _ = writeln!(out, "{indent}float physics:mass = {:.6}", bi.mass);
        let _ = writeln!(
            out,
            "{indent}point3f physics:centerOfMass = ({:.6}, {:.6}, {:.6})",
            bi.com.x * scale,
            bi.com.y * scale,
            bi.com.z * scale
        );
        let i_scale = scale * scale;
        let _ = writeln!(
            out,
            "{indent}float3 physics:diagonalInertia = ({:.6}, {:.6}, {:.6})",
            bi.principal_inertia[0] * i_scale,
            bi.principal_inertia[1] * i_scale,
            bi.principal_inertia[2] * i_scale
        );
        let _ = writeln!(
            out,
            "{indent}quatf physics:principalAxes = ({:.6}, {:.6}, {:.6}, {:.6})",
            bi.principal_quat[0], bi.principal_quat[1], bi.principal_quat[2], bi.principal_quat[3]
        );
    };

    if part_ids.len() > 1 {
        let valid_qr = asset
            .quad_report
            .as_deref()
            .filter(|q| q.source_tris == m.tris.len());
        for (idx, &pid) in part_ids.iter().enumerate() {
            let (sub, sub_qr) = if let Some(qr) = valid_qr {
                extract_part_mesh_and_quads(m, qr, pid)
            } else {
                (m.extract_part_mesh(pid), None)
            };
            let pprim = sanitize_usd(&sub.name, idx);
            if let Some(p_bi) = phys_arc.parts.iter().find(|p| p.name == sub.name) {
                let _ = writeln!(
                    s,
                    "    def Xform \"{pprim}\" (\n        prepend apiSchemas = [\"PhysicsRigidBodyAPI\", \"PhysicsMassAPI\"]\n    )\n    {{"
                );
                write_usd_mass(&mut s, "        ", p_bi);
            } else {
                let _ = writeln!(s, "    def Xform \"{pprim}\"\n    {{");
            }
            write_usd_mesh(&mut s, "        ", "Visual", &sub, sub_qr.as_ref());
            if per_part_hulls {
                if let Some(ref hr) = asset.hull_report {
                    let phulls: Vec<_> = hr
                        .hulls
                        .iter()
                        .filter(|h| h.part_name.as_deref() == Some(sub.name.as_str()))
                        .collect();
                    if !phulls.is_empty() {
                        s.push_str("\n        def Xform \"Collision\"\n        {\n");
                        for h in phulls {
                            let hprim = sanitize_usd(&h.name, idx);
                            let _ = writeln!(
                                s,
                                "            def Mesh \"{hprim}\" (\n                prepend apiSchemas = [\"PhysicsCollisionAPI\", \"PhysicsMeshCollisionAPI\"]\n            )\n            {{"
                            );
                            s.push_str("                uniform token physics:approximation = \"convexHull\"\n");
                            s.push_str("                uniform token subdivisionScheme = \"none\"\n");
                            s.push_str("                token purpose = \"guide\"\n");
                            let hcnt = vec!["3"; h.tris.len()].join(", ");
                            let hidx: Vec<String> = h
                                .tris
                                .iter()
                                .flat_map(|t| {
                                    [t[0].to_string(), t[1].to_string(), t[2].to_string()]
                                })
                                .collect();
                            let hpts: Vec<String> = h
                                .verts
                                .iter()
                                .map(|v| {
                                    format!(
                                        "({:.4}, {:.4}, {:.4})",
                                        v.x * scale,
                                        v.y * scale,
                                        v.z * scale
                                    )
                                })
                                .collect();
                            let _ =
                                writeln!(s, "                int[] faceVertexCounts = [{hcnt}]");
                            let _ = writeln!(
                                s,
                                "                int[] faceVertexIndices = [{}]",
                                hidx.join(", ")
                            );
                            let _ = writeln!(
                                s,
                                "                point3f[] points = [{}]",
                                hpts.join(", ")
                            );
                            s.push_str("            }\n");
                        }
                        s.push_str("        }\n");
                    }
                }
            }
            s.push_str("    }\n");
        }
    } else {
        write_usd_mesh(&mut s, "    ", "Visual", m, asset.quad_report.as_deref());
        write_usd_mass(&mut s, "    ", &phys_arc.total);
    }

    if !asset.lods.is_empty() {
        s.push_str("\n    def Xform \"LODs\"\n    {\n");
        for (lod_name, lm) in asset.lods.iter() {
            let _ = writeln!(s, "        def Mesh \"{lod_name}\"\n        {{");
            s.push_str("            uniform token subdivisionScheme = \"none\"\n");
            let lcnt = vec!["3"; lm.tris.len()].join(", ");
            let lidx: Vec<String> = lm
                .tris
                .iter()
                .flat_map(|t| [t[0].to_string(), t[1].to_string(), t[2].to_string()])
                .collect();
            let lpts: Vec<String> = lm
                .verts
                .iter()
                .map(|v| {
                    format!(
                        "({:.4}, {:.4}, {:.4})",
                        v.x * scale,
                        v.y * scale,
                        v.z * scale
                    )
                })
                .collect();
            let _ = writeln!(s, "            int[] faceVertexCounts = [{lcnt}]");
            let _ = writeln!(
                s,
                "            int[] faceVertexIndices = [{}]",
                lidx.join(", ")
            );
            let _ = writeln!(s, "            point3f[] points = [{}]", lpts.join(", "));
            s.push_str("        }\n");
        }
        s.push_str("    }\n");
    }

    if !(part_ids.len() > 1 && per_part_hulls) {
        if let Some(ref hr) = asset.hull_report {
            if !hr.hulls.is_empty() {
                s.push_str("\n    def Xform \"Collision\"\n    {\n");
                for h in &hr.hulls {
                    let _ = writeln!(
                        s,
                        "        def Mesh \"{}\" (\n            prepend apiSchemas = [\"PhysicsCollisionAPI\", \"PhysicsMeshCollisionAPI\"]\n        )\n        {{",
                        h.name
                    );
                    s.push_str(
                        "            uniform token physics:approximation = \"convexHull\"\n",
                    );
                    s.push_str("            uniform token subdivisionScheme = \"none\"\n");
                    s.push_str("            token purpose = \"guide\"\n");
                    let hcnt = vec!["3"; h.tris.len()].join(", ");
                    let hidx: Vec<String> = h
                        .tris
                        .iter()
                        .flat_map(|t| [t[0].to_string(), t[1].to_string(), t[2].to_string()])
                        .collect();
                    let hpts: Vec<String> = h
                        .verts
                        .iter()
                        .map(|v| {
                            format!(
                                "({:.4}, {:.4}, {:.4})",
                                v.x * scale,
                                v.y * scale,
                                v.z * scale
                            )
                        })
                        .collect();
                    let _ = writeln!(s, "            int[] faceVertexCounts = [{hcnt}]");
                    let _ = writeln!(
                        s,
                        "            int[] faceVertexIndices = [{}]",
                        hidx.join(", ")
                    );
                    let _ = writeln!(s, "            point3f[] points = [{}]", hpts.join(", "));
                    s.push_str("        }\n");
                }
                s.push_str("    }\n");
            }
        }
    }
    s.push_str("}\n");
    s
}

#[derive(Clone, Copy)]
enum UsdEmittedPoly {
    Quad {
        verts: [usize; 4],
        src_tris: [usize; 2],
    },
    Tri {
        verts: [usize; 3],
        src_tri: usize,
    },
}

#[derive(Default)]
struct OpenSubdivCreases {
    crease_indices: Vec<usize>,
    crease_lengths: Vec<usize>,
    /// Sharpness quantized in `0.5` units (`20` = `10.0` = `UsdGeomMesh::SHARPNESS_INFINITE`).
    crease_sharpnesses_q2: Vec<u8>,
    corner_indices: Vec<usize>,
    corner_sharpnesses_q2: Vec<u8>,
}

fn usd_surfaces_same_smooth_patch(
    surfs: &[AnalyticSurface],
    s0: SurfaceRef,
    s1: SurfaceRef,
    tol: f64,
) -> bool {
    if s0 == s1 {
        return true;
    }
    if s0.same_sense != s1.same_sense {
        return false;
    }
    match (surfs.get(s0.id as usize), surfs.get(s1.id as usize)) {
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
        ) => n0.dot(*n1) >= 0.999 && (*o1 - *o0).dot(*n0).abs() <= tol,
        (
            Some(AnalyticSurface::Cylinder {
                origin: o0,
                axis: ax0,
                radius: r0,
                ..
            }),
            Some(AnalyticSurface::Cylinder {
                origin: o1,
                axis: ax1,
                radius: r1,
                ..
            }),
        ) => {
            ax0.dot(*ax1).abs() >= 0.999
                && (r0 - r1).abs() <= tol
                && (*o1 - *o0).cross(*ax0).len() <= tol
        }
        (
            Some(AnalyticSurface::Sphere {
                center: c0,
                radius: r0,
                ..
            }),
            Some(AnalyticSurface::Sphere {
                center: c1,
                radius: r1,
                ..
            }),
        ) => (*c1 - *c0).len() <= tol && (r0 - r1).abs() <= tol,
        (
            Some(AnalyticSurface::Torus {
                center: c0,
                axis: ax0,
                major_radius: mr0,
                minor_radius: nr0,
                ..
            }),
            Some(AnalyticSurface::Torus {
                center: c1,
                axis: ax1,
                major_radius: mr1,
                minor_radius: nr1,
                ..
            }),
        ) => {
            (*c1 - *c0).len() <= tol
                && ax0.dot(*ax1).abs() >= 0.999
                && (mr0 - mr1).abs() <= tol
                && (nr0 - nr1).abs() <= tol
        }
        _ => false,
    }
}

/// Extract deterministic Pixar OpenUSD / OpenSubdiv 3.x edge crease chains (`creaseIndices`,
/// `creaseLengths`, `creaseSharpnesses`) and degree-2 kink corners (`cornerIndices`,
/// `cornerSharpnesses`) strictly from the emitted polygon edges of `mesh_ref`.
fn extract_opensubdiv_creases(mesh_ref: &Mesh, polys: &[UsdEmittedPoly]) -> OpenSubdivCreases {
    if polys.is_empty() || mesh_ref.verts.is_empty() {
        return OpenSubdivCreases::default();
    }
    let diag = mesh_ref.aabb().diagonal().max(1e-6);
    let tol = 1e-3 * diag;
    let (surfs, tri_surfs) = crate::quad::infer_analytic_surfaces(mesh_ref, 30.0);
    let has_surfs = !surfs.is_empty() && tri_surfs.len() == mesh_ref.tris.len();

    let mut poly_norms: Vec<Vec3> = Vec::with_capacity(polys.len());
    let mut poly_surfs: Vec<Option<SurfaceRef>> = Vec::with_capacity(polys.len());

    for &p in polys {
        match p {
            UsdEmittedPoly::Quad { verts, src_tris } => {
                let d0 = mesh_ref.verts[verts[2]] - mesh_ref.verts[verts[0]];
                let d1 = mesh_ref.verts[verts[3]] - mesh_ref.verts[verts[1]];
                let cr = d0.cross(d1);
                poly_norms.push(if cr.len_sq() > 1e-24 {
                    cr.norm()
                } else {
                    mesh_ref.tri_normal(mesh_ref.tris[src_tris[0]])
                });
                let sf = if has_surfs {
                    match (tri_surfs[src_tris[0]], tri_surfs[src_tris[1]]) {
                        (Some(s0), Some(s1))
                            if usd_surfaces_same_smooth_patch(&surfs, s0, s1, tol) =>
                        {
                            Some(s0)
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                poly_surfs.push(sf);
            }
            UsdEmittedPoly::Tri { verts, src_tri } => {
                poly_norms.push(mesh_ref.tri_normal(verts));
                poly_surfs.push(if has_surfs { tri_surfs[src_tri] } else { None });
            }
        }
    }

    // Collect & sort all emitted outer polygon half-edges: `(edge_key, poly_id, lo, hi)`
    let edge_key = |a: usize, b: usize| -> u64 {
        let (lo, hi) = if a < b {
            (a as u64, b as u64)
        } else {
            (b as u64, a as u64)
        };
        (lo << 32) | hi
    };
    let mut half_edges: Vec<(u64, usize, usize, usize)> = Vec::with_capacity(polys.len() * 4);
    for (pi, &p) in polys.iter().enumerate() {
        match p {
            UsdEmittedPoly::Quad { verts, .. } => {
                for s in 0..4 {
                    let u = verts[s];
                    let v = verts[(s + 1) & 3];
                    if u != v {
                        half_edges.push((edge_key(u, v), pi, u.min(v), u.max(v)));
                    }
                }
            }
            UsdEmittedPoly::Tri { verts, .. } => {
                for s in 0..3 {
                    let u = verts[s];
                    let v = verts[(s + 1) % 3];
                    if u != v {
                        half_edges.push((edge_key(u, v), pi, u.min(v), u.max(v)));
                    }
                }
            }
        }
    }
    half_edges.sort_unstable_by_key(|&(k, pi, ..)| (k, pi));

    // `(u, v, sharpness_q2)`
    let mut creased_edges: Vec<(usize, usize, u8)> = Vec::new();
    let mut idx = 0usize;
    while idx < half_edges.len() {
        let k = half_edges[idx].0;
        let mut j = idx + 1;
        while j < half_edges.len() && half_edges[j].0 == k {
            j += 1;
        }
        let (_, p0, u, v) = half_edges[idx];
        let sh_q2 = if j - idx == 2 {
            let p1 = half_edges[idx + 1].1;
            match (poly_surfs[p0], poly_surfs[p1]) {
                (Some(s0), Some(s1)) => {
                    if usd_surfaces_same_smooth_patch(&surfs, s0, s1, tol) {
                        0u8
                    } else if let (Some(sf0), Some(sf1)) =
                        (surfs.get(s0.id as usize), surfs.get(s1.id as usize))
                    {
                        let mid = (mesh_ref.verts[u] + mesh_ref.verts[v]) * 0.5;
                        let n0 = sf0.oriented_normal(mid, s0.same_sense);
                        let n1 = sf1.oriented_normal(mid, s1.same_sense);
                        let ang_deg = n0.dot(n1).clamp(-1.0, 1.0).acos().to_degrees();
                        // Tangent G1 fillet junctions (`ang_deg < 18°`) subdivide smoothly (0);
                        // C0 CAD feature intersections (`ang_deg >= 18°`) lock sharp (`10.0`).
                        if ang_deg >= 18.0 {
                            20u8
                        } else {
                            0u8
                        }
                    } else {
                        0u8
                    }
                }
                _ => {
                    let ang_deg = poly_norms[p0]
                        .dot(poly_norms[p1])
                        .clamp(-1.0, 1.0)
                        .acos()
                        .to_degrees();
                    if ang_deg >= 55.0 {
                        20u8
                    } else if ang_deg >= 28.0 {
                        let sh = 2.0 + 8.0 * (ang_deg - 28.0) / (55.0 - 28.0);
                        (sh * 2.0).round().clamp(4.0, 20.0) as u8
                    } else {
                        0u8
                    }
                }
            }
        } else {
            // Open mesh boundary or non-manifold seam: infinite sharpness (`10.0`)
            20u8
        };

        if sh_q2 > 0 {
            creased_edges.push((u, v, sh_q2));
        }
        idx = j;
    }

    if creased_edges.is_empty() {
        return OpenSubdivCreases::default();
    }

    let nv = mesh_ref.verts.len();
    let mut total_cdeg = vec![0u16; nv];
    let mut v_all_cedges: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for (ei, &(u, v, _)) in creased_edges.iter().enumerate() {
        total_cdeg[u] = total_cdeg[u].saturating_add(1);
        total_cdeg[v] = total_cdeg[v].saturating_add(1);
        v_all_cedges[u].push(ei);
        v_all_cedges[v].push(ei);
    }

    // Detect sharp 3D corner kinks (`> 60°` turn) on vertices incident to only 2 creased edges
    // (e.g. a D-bore flat-to-arc corner); vertices with `total_cdeg >= 3` are already pinned by OpenSubdiv.
    let mut is_kink_corner = vec![false; nv];
    let mut out = OpenSubdivCreases::default();
    for vi in 0..nv {
        if total_cdeg[vi] == 2 && v_all_cedges[vi].len() == 2 {
            let e0 = creased_edges[v_all_cedges[vi][0]];
            let e1 = creased_edges[v_all_cedges[vi][1]];
            let nb0 = if e0.0 == vi { e0.1 } else { e0.0 };
            let nb1 = if e1.0 == vi { e1.1 } else { e1.0 };
            let pv = mesh_ref.verts[vi];
            let d_in = pv - mesh_ref.verts[nb0];
            let d_out = mesh_ref.verts[nb1] - pv;
            if d_in.len_sq() > 1e-24 && d_out.len_sq() > 1e-24 && d_in.norm().dot(d_out.norm()) < 0.5
            {
                is_kink_corner[vi] = true;
                out.corner_indices.push(vi);
                out.corner_sharpnesses_q2.push(e0.2.max(e1.2));
            }
        }
    }

    // Group creased edges by `sharpness_q2` (descending) and chain into maximal smooth polylines
    let mut distinct_sh: Vec<u8> = creased_edges.iter().map(|e| e.2).collect();
    distinct_sh.sort_unstable_by(|a, b| b.cmp(a));
    distinct_sh.dedup();

    let mut used = vec![false; creased_edges.len()];
    let mut group_adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nv];

    for sh in distinct_sh {
        let mut touched_v: Vec<usize> = Vec::new();
        let mut group_eids: Vec<usize> = Vec::new();
        for (ei, &(u, v, esh)) in creased_edges.iter().enumerate() {
            if esh != sh {
                continue;
            }
            if group_adj[u].is_empty() {
                touched_v.push(u);
            }
            if group_adj[v].is_empty() {
                touched_v.push(v);
            }
            group_adj[u].push((v, ei));
            group_adj[v].push((u, ei));
            group_eids.push(ei);
        }
        touched_v.sort_unstable();
        touched_v.dedup();
        for &vi in &touched_v {
            group_adj[vi].sort_unstable_by_key(|&(nb, ei)| (nb, ei));
        }

        let can_pass_through = |vi: usize, adj: &[Vec<(usize, usize)>]| -> bool {
            total_cdeg[vi] == 2 && adj[vi].len() == 2 && !is_kink_corner[vi]
        };

        // 1) Open feature curves starting from junctions / endpoints / kinks
        for &start_v in &touched_v {
            if can_pass_through(start_v, &group_adj) {
                continue;
            }
            for k in 0..group_adj[start_v].len() {
                let (mut next_v, first_ei) = group_adj[start_v][k];
                if used[first_ei] {
                    continue;
                }
                used[first_ei] = true;
                let mut chain = vec![start_v, next_v];
                while can_pass_through(next_v, &group_adj) {
                    let mut stepped = None;
                    for &(cand_v, cand_ei) in &group_adj[next_v] {
                        if !used[cand_ei] {
                            used[cand_ei] = true;
                            stepped = Some(cand_v);
                            break;
                        }
                    }
                    if let Some(cv) = stepped {
                        chain.push(cv);
                        next_v = cv;
                    } else {
                        break;
                    }
                }
                out.crease_lengths.push(chain.len());
                out.crease_indices.extend(chain);
                out.crease_sharpnesses_q2.push(sh);
            }
        }

        // 2) Remaining pure closed feature loops (e.g. circular cylinder / cone / bore rims)
        for &ei0 in &group_eids {
            if used[ei0] {
                continue;
            }
            let (u0, v0, _) = creased_edges[ei0];
            used[ei0] = true;
            let mut chain = vec![u0, v0];
            let mut cur = v0;
            while cur != u0 {
                let mut stepped = None;
                for &(cand_v, cand_ei) in &group_adj[cur] {
                    if !used[cand_ei] {
                        used[cand_ei] = true;
                        stepped = Some(cand_v);
                        break;
                    }
                }
                if let Some(cv) = stepped {
                    chain.push(cv);
                    cur = cv;
                } else {
                    break;
                }
            }
            out.crease_lengths.push(chain.len());
            out.crease_indices.extend(chain);
            out.crease_sharpnesses_q2.push(sh);
        }

        for &vi in &touched_v {
            group_adj[vi].clear();
        }
    }

    out
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

/// Package entries into a Pixar/Apple USDZ-compliant uncompressed ZIP (`STORE`, method 0) where
/// every entry's payload byte offset is strictly aligned to a 64-byte boundary using the `0x1986`
/// extra-field alignment header.
fn pack_usdz_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let total_payload: usize = entries.iter().map(|(_, d)| d.len()).sum();
    let mut out = Vec::with_capacity(total_payload + entries.len() * 256 + 64);

    struct CdEntry<'a> {
        name: &'a str,
        crc: u32,
        size: u32,
        local_offset: u32,
    }
    let mut cd_entries: Vec<CdEntry<'_>> = Vec::with_capacity(entries.len());

    for &(name, data) in entries {
        let local_offset = out.len();
        let name_bytes = name.as_bytes();
        let base = local_offset + 30 + name_bytes.len();
        let rem = base % 64;
        let extra_len = if rem == 0 {
            0usize
        } else if 64 - rem >= 4 {
            64 - rem
        } else {
            64 - rem + 64
        };
        let crc = crc32_ieee(data);
        let size = data.len() as u32;

        // Local File Header (30 bytes + name + extra)
        out.extend_from_slice(&0x0403_4B50u32.to_le_bytes()); // signature
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed (2.0)
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // compression method: STORE (0)
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0u16.to_le_bytes()); // mod date
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes()); // compressed size
        out.extend_from_slice(&size.to_le_bytes()); // uncompressed size
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&(extra_len as u16).to_le_bytes());
        out.extend_from_slice(name_bytes);
        if extra_len >= 4 {
            out.extend_from_slice(&0x1986u16.to_le_bytes()); // USDZ 64-byte alignment extra tag
            out.extend_from_slice(&((extra_len - 4) as u16).to_le_bytes());
            out.resize(out.len() + (extra_len - 4), 0);
        }
        debug_assert_eq!(out.len() % 64, 0, "USDZ payload must be 64-byte aligned");
        out.extend_from_slice(data);

        cd_entries.push(CdEntry {
            name,
            crc,
            size,
            local_offset: local_offset as u32,
        });
    }

    let cd_start = out.len();
    for e in &cd_entries {
        let nb = e.name.as_bytes();
        out.extend_from_slice(&0x0201_4B50u32.to_le_bytes()); // Central Directory Header
        out.extend_from_slice(&20u16.to_le_bytes()); // version made by
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // STORE
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0u16.to_le_bytes()); // mod date
        out.extend_from_slice(&e.crc.to_le_bytes());
        out.extend_from_slice(&e.size.to_le_bytes());
        out.extend_from_slice(&e.size.to_le_bytes());
        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(&0u16.to_le_bytes()); // comment len
        out.extend_from_slice(&0u16.to_le_bytes()); // disk start
        out.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        out.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        out.extend_from_slice(&e.local_offset.to_le_bytes());
        out.extend_from_slice(nb);
    }
    let cd_size = out.len() - cd_start;

    // End of Central Directory Record (22 bytes)
    out.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // disk num
    out.extend_from_slice(&0u16.to_le_bytes()); // cd start disk
    out.extend_from_slice(&(cd_entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(cd_entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(cd_size as u32).to_le_bytes());
    out.extend_from_slice(&(cd_start as u32).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len
    out
}

/// Export a pure-Rust zero-dependency `.usdz` bundle (64-byte-aligned uncompressed ZIP)
/// containing `asset.usda` (`UsdPreviewSurface` + `PhysicsMassAPI` + `PhysicsCollisionAPI` hulls)
/// and embedded baked Normal / ORM / AO / Albedo PNG textures for Apple Quick Look, RealityKit,
/// VisionOS, and NVIDIA Omniverse / Isaac Sim.
pub fn export_usdz(asset: &AssetState, meters_per_unit: f64) -> Vec<u8> {
    let mut usda = export_usda(asset, meters_per_unit);
    let mut tex_entries: Vec<(&str, &[u8])> = Vec::new();

    if let (Some(ref br), true) = (&asset.bake_report, asset.mesh.has_uvs()) {
        tex_entries.push(("textures/normal.png", br.normal_png.as_slice()));
        let has_orm = br.orm_png.is_some();
        if let Some(ref orm) = br.orm_png {
            tex_entries.push(("textures/orm.png", orm.as_slice()));
        } else {
            tex_entries.push(("textures/ao.png", br.ao_png.as_slice()));
        }
        let has_alb = br.albedo_png.is_some();
        if let Some(ref alb) = br.albedo_png {
            tex_entries.push(("textures/albedo.png", alb.as_slice()));
        }

        let primary_mat = asset
            .mesh
            .materials
            .first()
            .or_else(|| asset.high_mesh.as_deref().and_then(|h| h.materials.first()))
            .cloned()
            .unwrap_or_default();

        let mut mat_block = String::new();
        mat_block.push_str("\n    def Scope \"BakedMaterials\"\n    {\n");
        mat_block.push_str("        def Material \"BakedPBR\"\n        {\n");
        mat_block.push_str("            token outputs:surface.connect = </Asset/BakedMaterials/BakedPBR/PBRShader.outputs:surface>\n");
        mat_block.push_str("            def Shader \"PrimvarReader\"\n            {\n");
        mat_block.push_str("                uniform token info:id = \"UsdPrimvarReader_float2\"\n");
        mat_block.push_str("                token inputs:varname = \"st\"\n");
        mat_block.push_str("                float2 outputs:result\n");
        mat_block.push_str("            }\n");
        mat_block.push_str("            def Shader \"NormalTex\"\n            {\n");
        mat_block.push_str("                uniform token info:id = \"UsdUVTexture\"\n");
        mat_block.push_str("                asset inputs:file = @textures/normal.png@\n");
        mat_block.push_str("                float2 inputs:st.connect = </Asset/BakedMaterials/BakedPBR/PrimvarReader.outputs:result>\n");
        mat_block.push_str("                float4 inputs:scale = (2, 2, 2, 2)\n");
        mat_block.push_str("                float4 inputs:bias = (-1, -1, -1, -1)\n");
        mat_block.push_str("                token inputs:sourceColorSpace = \"raw\"\n");
        mat_block.push_str("                float3 outputs:rgb\n");
        mat_block.push_str("            }\n");
        if has_orm {
            mat_block.push_str("            def Shader \"OrmTex\"\n            {\n");
            mat_block.push_str("                uniform token info:id = \"UsdUVTexture\"\n");
            mat_block.push_str("                asset inputs:file = @textures/orm.png@\n");
            mat_block.push_str("                float2 inputs:st.connect = </Asset/BakedMaterials/BakedPBR/PrimvarReader.outputs:result>\n");
            mat_block.push_str("                token inputs:sourceColorSpace = \"raw\"\n");
            mat_block.push_str("                float outputs:r\n");
            mat_block.push_str("                float outputs:g\n");
            mat_block.push_str("                float outputs:b\n");
            mat_block.push_str("            }\n");
        } else {
            mat_block.push_str("            def Shader \"AoTex\"\n            {\n");
            mat_block.push_str("                uniform token info:id = \"UsdUVTexture\"\n");
            mat_block.push_str("                asset inputs:file = @textures/ao.png@\n");
            mat_block.push_str("                float2 inputs:st.connect = </Asset/BakedMaterials/BakedPBR/PrimvarReader.outputs:result>\n");
            mat_block.push_str("                token inputs:sourceColorSpace = \"raw\"\n");
            mat_block.push_str("                float outputs:r\n");
            mat_block.push_str("            }\n");
        }
        if has_alb {
            mat_block.push_str("            def Shader \"AlbedoTex\"\n            {\n");
            mat_block.push_str("                uniform token info:id = \"UsdUVTexture\"\n");
            mat_block.push_str("                asset inputs:file = @textures/albedo.png@\n");
            mat_block.push_str("                float2 inputs:st.connect = </Asset/BakedMaterials/BakedPBR/PrimvarReader.outputs:result>\n");
            mat_block.push_str("                token inputs:sourceColorSpace = \"sRGB\"\n");
            mat_block.push_str("                float3 outputs:rgb\n");
            mat_block.push_str("            }\n");
        }
        mat_block.push_str("            def Shader \"PBRShader\"\n            {\n");
        mat_block.push_str("                uniform token info:id = \"UsdPreviewSurface\"\n");
        if has_alb {
            mat_block.push_str("                color3f inputs:diffuseColor.connect = </Asset/BakedMaterials/BakedPBR/AlbedoTex.outputs:rgb>\n");
        } else {
            let _ = writeln!(
                mat_block,
                "                color3f inputs:diffuseColor = ({:.4}, {:.4}, {:.4})",
                primary_mat.base_color[0], primary_mat.base_color[1], primary_mat.base_color[2]
            );
        }
        mat_block.push_str("                normal3f inputs:normal.connect = </Asset/BakedMaterials/BakedPBR/NormalTex.outputs:rgb>\n");
        if has_orm {
            mat_block.push_str("                float inputs:occlusion.connect = </Asset/BakedMaterials/BakedPBR/OrmTex.outputs:r>\n");
            mat_block.push_str("                float inputs:roughness.connect = </Asset/BakedMaterials/BakedPBR/OrmTex.outputs:g>\n");
            mat_block.push_str("                float inputs:metallic.connect = </Asset/BakedMaterials/BakedPBR/OrmTex.outputs:b>\n");
        } else {
            mat_block.push_str("                float inputs:occlusion.connect = </Asset/BakedMaterials/BakedPBR/AoTex.outputs:r>\n");
            let _ = writeln!(
                mat_block,
                "                float inputs:roughness = {:.4}",
                primary_mat.roughness
            );
            let _ = writeln!(
                mat_block,
                "                float inputs:metallic = {:.4}",
                primary_mat.metallic
            );
        }
        mat_block.push_str("                token outputs:surface\n");
        mat_block.push_str("            }\n");
        mat_block.push_str("        }\n");
        mat_block.push_str("    }\n");
        mat_block.push_str("    rel material:binding = </Asset/BakedMaterials/BakedPBR>\n");

        if let Some(pos) = usda.rfind('}') {
            usda.insert_str(pos, &mat_block);
        }
    }

    let usda_bytes = usda.as_bytes();
    let mut entries: Vec<(&str, &[u8])> = Vec::with_capacity(1 + tex_entries.len());
    entries.push(("asset.usda", usda_bytes));
    entries.extend(tex_entries);
    pack_usdz_zip(&entries)
}

/// Export pure-Rust Godot 4 `.tscn` (`StaticBody3D` + `ConvexPolygonShape3D` collision hulls, Y-up meters).
/// For multi-part articulated assemblies (`decompose(per_part=true)`), creates a root `Node3D`
/// with one `StaticBody3D` child per named sub-part and parents each part's collision shapes under it.
pub fn export_godot_tscn(asset: &AssetState) -> String {
    let to_yup = |p: Vec3| -> (f64, f64, f64) { (p.x, p.z, -p.y) };
    let mut sub_res = String::new();
    let mut nodes = String::new();
    let mut sub_id = 0usize;

    let has_per_part = asset
        .hull_report
        .as_ref()
        .map_or(false, |hr| hr.hulls.iter().any(|h| h.part_name.is_some()));

    if has_per_part {
        nodes.push_str("[node name=\"Asset\" type=\"Node3D\"]\n\n");
        let mut emitted_parts: Vec<String> = Vec::new();
        if let Some(ref hr) = asset.hull_report {
            for h in &hr.hulls {
                sub_id += 1;
                let coords: Vec<String> = h
                    .verts
                    .iter()
                    .map(|&v| {
                        let (x, y, z) = to_yup(v);
                        format!("{x:.4}, {y:.4}, {z:.4}")
                    })
                    .collect();
                let _ = writeln!(
                    sub_res,
                    "[sub_resource type=\"ConvexPolygonShape3D\" id=\"Hull_{sub_id}\"]\npoints = PackedVector3Array({})\n",
                    coords.join(", ")
                );
                let parent = if let Some(ref pn) = h.part_name {
                    if !emitted_parts.contains(pn) {
                        emitted_parts.push(pn.clone());
                        let _ = writeln!(
                            nodes,
                            "[node name=\"{pn}\" type=\"StaticBody3D\" parent=\".\"]\n"
                        );
                    }
                    pn.as_str()
                } else {
                    "."
                };
                let _ = writeln!(
                    nodes,
                    "[node name=\"{}\" type=\"CollisionShape3D\" parent=\"{parent}\"]\nshape = SubResource(\"Hull_{sub_id}\")\n",
                    h.name
                );
            }
        }
    } else {
        nodes.push_str("[node name=\"Asset\" type=\"StaticBody3D\"]\n\n");
        if let Some(ref hr) = asset.hull_report {
            for h in &hr.hulls {
                sub_id += 1;
                let coords: Vec<String> = h
                    .verts
                    .iter()
                    .map(|&v| {
                        let (x, y, z) = to_yup(v);
                        format!("{x:.4}, {y:.4}, {z:.4}")
                    })
                    .collect();
                let _ = writeln!(
                    sub_res,
                    "[sub_resource type=\"ConvexPolygonShape3D\" id=\"Hull_{sub_id}\"]\npoints = PackedVector3Array({})\n",
                    coords.join(", ")
                );
                let _ = writeln!(
                    nodes,
                    "[node name=\"{}\" type=\"CollisionShape3D\" parent=\".\"]\nshape = SubResource(\"Hull_{sub_id}\")\n",
                    h.name
                );
            }
        }
    }
    format!(
        "[gd_scene load_steps={} format=3]\n\n{sub_res}{nodes}",
        sub_id + 1
    )
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

fn sanitize_ident(raw: &str, fallback: &str) -> String {
    let s: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() {
        fallback.to_string()
    } else {
        s
    }
}

/// Export self-contained pure-Rust MuJoCo 3.x MJCF `.xml` with inline `<mesh>` visual/collision
/// geometry, preserved PBR `<material>`s, exact polyhedral `<inertial fullinertia="..."/>`,
/// and multi-part `<body>` hierarchy when the asset carries named sub-parts.
pub fn export_mujoco_mjcf(asset: &AssetState) -> String {
    let m = &asset.mesh;
    let phys = asset
        .physics_report
        .clone()
        .unwrap_or_else(|| Arc::new(compute_physics_report(m, None, None)));
    let model_name = xml_escape(&sanitize_ident(&m.name, "asset"));
    let mut s = String::with_capacity(m.verts.len() * 24 + 4096);

    let _ = writeln!(
        s,
        "<!-- Exported by hullyeah (pure-Rust headless robotics/sim conditioner) -->"
    );
    let _ = writeln!(s, "<mujoco model=\"{model_name}\">");
    s.push_str("  <compiler angle=\"radian\" autolimits=\"true\"/>\n");
    s.push_str("  <default>\n");
    s.push_str("    <default class=\"visual\">\n");
    s.push_str("      <geom type=\"mesh\" contype=\"0\" conaffinity=\"0\" group=\"2\"/>\n");
    s.push_str("    </default>\n");
    s.push_str("    <default class=\"collision\">\n");
    s.push_str("      <geom type=\"mesh\" contype=\"1\" conaffinity=\"1\" group=\"3\" rgba=\"0.20 0.82 0.55 0.30\"/>\n");
    s.push_str("    </default>\n");
    s.push_str("  </default>\n");

    // <asset>: materials + inline visual & convex collision meshes (zero external file deps!)
    s.push_str("  <asset>\n");
    let mut mat_names_xml: Vec<String> = Vec::new();
    if !m.materials.is_empty() {
        for (mi, pm) in m.materials.iter().enumerate() {
            let mn = xml_escape(&sanitize_ident(&pm.name, &format!("mat_{mi}")));
            let r = linear_to_srgb(pm.base_color[0] as f64);
            let g = linear_to_srgb(pm.base_color[1] as f64);
            let b = linear_to_srgb(pm.base_color[2] as f64);
            let a = pm.base_color[3] as f64;
            let spec = (0.15 + 0.75 * pm.metallic as f64).clamp(0.0, 1.0);
            let shin = (1.0 - pm.roughness as f64).clamp(0.05, 1.0);
            let _ = writeln!(
                s,
                "    <material name=\"{mn}\" rgba=\"{r:.4} {g:.4} {b:.4} {a:.4}\" specular=\"{spec:.3}\" shininess=\"{shin:.3}\"/>"
            );
            mat_names_xml.push(mn);
        }
    } else {
        s.push_str("    <material name=\"asset_pbr\" rgba=\"0.7400 0.7800 0.8400 1.0000\" specular=\"0.250\" shininess=\"0.400\"/>\n");
        mat_names_xml.push("asset_pbr".to_string());
    }

    let fmt_verts = |verts: &[Vec3]| -> String {
        verts
            .iter()
            .map(|v| format!("{:.5} {:.5} {:.5}", v.x, v.y, v.z))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let fmt_faces = |tris: &[[usize; 3]]| -> String {
        tris.iter()
            .map(|t| format!("{} {} {}", t[0], t[1], t[2]))
            .collect::<Vec<_>>()
            .join(" ")
    };

    let part_ids = m.used_part_ids();
    let mut sub_parts: Vec<(String, Mesh)> = Vec::new();
    if part_ids.len() > 1 {
        for &pid in &part_ids {
            let sub = m.extract_part_mesh(pid);
            let vname = xml_escape(&sanitize_ident(&sub.name, &format!("part_{pid}")));
            let _ = writeln!(
                s,
                "    <mesh name=\"{vname}_vis\" vertex=\"{}\" face=\"{}\"/>",
                fmt_verts(&sub.verts),
                fmt_faces(&sub.tris)
            );
            sub_parts.push((vname, sub));
        }
    } else {
        let _ = writeln!(
            s,
            "    <mesh name=\"{model_name}_vis\" vertex=\"{}\" face=\"{}\"/>",
            fmt_verts(&m.verts),
            fmt_faces(&m.tris)
        );
    }

    if let Some(ref hr) = asset.hull_report {
        for h in &hr.hulls {
            let hname = xml_escape(&sanitize_ident(&h.name, "hull"));
            let _ = writeln!(
                s,
                "    <mesh name=\"{hname}\" vertex=\"{}\"/>",
                fmt_verts(&h.verts)
            );
        }
    }
    s.push_str("  </asset>\n");

    let write_inertial = |out: &mut String, indent: &str, bi: &BodyInertia| {
        let _ = writeln!(
            out,
            "{indent}<inertial pos=\"{:.6} {:.6} {:.6}\" mass=\"{:.6}\" fullinertia=\"{:.8e} {:.8e} {:.8e} {:.8e} {:.8e} {:.8e}\"/>",
            bi.com.x,
            bi.com.y,
            bi.com.z,
            bi.mass,
            bi.inertia[0],
            bi.inertia[1],
            bi.inertia[2],
            bi.inertia[3],
            bi.inertia[4],
            bi.inertia[5]
        );
    };

    s.push_str("  <worldbody>\n");
    if sub_parts.len() > 1 {
        let _ = writeln!(s, "    <body name=\"{model_name}\">");
        s.push_str("      <freejoint/>\n");
        let per_part_hulls = asset
            .hull_report
            .as_ref()
            .map_or(false, |hr| hr.hulls.iter().any(|h| h.part_name.is_some()));
        for (vname, sub) in &sub_parts {
            let _ = writeln!(s, "      <body name=\"{vname}\">");
            if let Some(p_bi) = phys.parts.iter().find(|p| p.name == sub.name) {
                write_inertial(&mut s, "        ", p_bi);
            }
            let mat_ref = sub
                .tri_mat
                .first()
                .and_then(|&mi| mat_names_xml.get(mi as usize))
                .or_else(|| mat_names_xml.first())
                .map(|x| x.as_str())
                .unwrap_or("asset_pbr");
            let _ = writeln!(
                s,
                "        <geom class=\"visual\" mesh=\"{vname}_vis\" material=\"{mat_ref}\"/>"
            );
            if per_part_hulls {
                if let Some(ref hr) = asset.hull_report {
                    for h in hr
                        .hulls
                        .iter()
                        .filter(|h| h.part_name.as_deref() == Some(sub.name.as_str()))
                    {
                        let hname = xml_escape(&sanitize_ident(&h.name, "hull"));
                        let _ = writeln!(s, "        <geom class=\"collision\" mesh=\"{hname}\"/>");
                    }
                }
            }
            s.push_str("      </body>\n");
        }
        if !per_part_hulls {
            if let Some(ref hr) = asset.hull_report {
                for h in &hr.hulls {
                    let hname = xml_escape(&sanitize_ident(&h.name, "hull"));
                    let _ = writeln!(s, "      <geom class=\"collision\" mesh=\"{hname}\"/>");
                }
            }
        }
        s.push_str("    </body>\n");
    } else {
        let _ = writeln!(s, "    <body name=\"{model_name}\">");
        s.push_str("      <freejoint/>\n");
        write_inertial(&mut s, "      ", &phys.total);
        let mat_ref = mat_names_xml
            .first()
            .map(|x| x.as_str())
            .unwrap_or("asset_pbr");
        let _ = writeln!(
            s,
            "      <geom class=\"visual\" mesh=\"{model_name}_vis\" material=\"{mat_ref}\"/>"
        );
        if let Some(ref hr) = asset.hull_report {
            for h in &hr.hulls {
                let hname = xml_escape(&sanitize_ident(&h.name, "hull"));
                let _ = writeln!(s, "      <geom class=\"collision\" mesh=\"{hname}\"/>");
            }
        } else {
            let _ = writeln!(
                s,
                "      <geom class=\"collision\" mesh=\"{model_name}_vis\"/>"
            );
        }
        s.push_str("    </body>\n");
    }
    s.push_str("  </worldbody>\n");
    s.push_str("</mujoco>\n");
    s
}

/// Export pure-Rust ROS / Gazebo / Isaac Lab URDF `.urdf` with exact closed-form polyhedral
/// `<inertial>` tensors, preserved PBR `<material>` colors, per-hull `<collision>` entries,
/// and multi-link fixed-joint hierarchy for named assembly parts.
pub fn export_urdf(asset: &AssetState, mesh_prefix: &str) -> String {
    let m = &asset.mesh;
    let phys = asset
        .physics_report
        .clone()
        .unwrap_or_else(|| Arc::new(compute_physics_report(m, None, None)));
    let robot_name = xml_escape(&sanitize_ident(&m.name, "asset"));
    let mut s = String::with_capacity(2048);

    s.push_str("<?xml version=\"1.0\"?>\n");
    let _ = writeln!(
        s,
        "<!-- Exported by hullyeah (exact polyhedral inertia + convex collision hulls) -->"
    );
    let _ = writeln!(s, "<robot name=\"{robot_name}\">");

    let mut mat_names_xml: Vec<String> = Vec::new();
    if !m.materials.is_empty() {
        for (mi, pm) in m.materials.iter().enumerate() {
            let mn = xml_escape(&sanitize_ident(&pm.name, &format!("mat_{mi}")));
            let r = linear_to_srgb(pm.base_color[0] as f64);
            let g = linear_to_srgb(pm.base_color[1] as f64);
            let b = linear_to_srgb(pm.base_color[2] as f64);
            let a = pm.base_color[3] as f64;
            let _ = writeln!(s, "  <material name=\"{mn}\"><color rgba=\"{r:.4} {g:.4} {b:.4} {a:.4}\"/></material>");
            mat_names_xml.push(mn);
        }
    } else {
        s.push_str("  <material name=\"asset_pbr\"><color rgba=\"0.7400 0.7800 0.8400 1.0000\"/></material>\n");
        mat_names_xml.push("asset_pbr".to_string());
    }

    let write_urdf_inertial = |out: &mut String, bi: &BodyInertia| {
        out.push_str("    <inertial>\n");
        let _ = writeln!(
            out,
            "      <origin xyz=\"{:.6} {:.6} {:.6}\" rpy=\"0 0 0\"/>",
            bi.com.x, bi.com.y, bi.com.z
        );
        let _ = writeln!(out, "      <mass value=\"{:.6}\"/>", bi.mass);
        let _ = writeln!(
            out,
            "      <inertia ixx=\"{:.8e}\" ixy=\"{:.8e}\" ixz=\"{:.8e}\" iyy=\"{:.8e}\" iyz=\"{:.8e}\" izz=\"{:.8e}\"/>",
            bi.inertia[0], bi.inertia[3], bi.inertia[4], bi.inertia[1], bi.inertia[5], bi.inertia[2]
        );
        out.push_str("    </inertial>\n");
    };

    let part_ids = m.used_part_ids();
    if part_ids.len() > 1 {
        let mut root_link: Option<String> = None;
        for &pid in &part_ids {
            let sub = m.extract_part_mesh(pid);
            let lname = xml_escape(&sanitize_ident(&sub.name, &format!("part_{pid}")));
            let mat_ref = sub
                .tri_mat
                .first()
                .and_then(|&mi| mat_names_xml.get(mi as usize))
                .or_else(|| mat_names_xml.first())
                .map(|x| x.as_str())
                .unwrap_or("asset_pbr");
            let _ = writeln!(s, "  <link name=\"{lname}\">");
            if let Some(p_bi) = phys.parts.iter().find(|p| p.name == sub.name) {
                write_urdf_inertial(&mut s, p_bi);
            }
            s.push_str("    <visual>\n");
            let _ = writeln!(
                s,
                "      <geometry><mesh filename=\"{mesh_prefix}{lname}.glb\"/></geometry>"
            );
            let _ = writeln!(s, "      <material name=\"{mat_ref}\"/>");
            s.push_str("    </visual>\n");
            if let Some(ref hr) = asset.hull_report {
                for h in hr
                    .hulls
                    .iter()
                    .filter(|h| h.part_name.as_deref() == Some(sub.name.as_str()))
                {
                    let hname = xml_escape(&sanitize_ident(&h.name, "hull"));
                    let _ = writeln!(s, "    <collision name=\"{hname}\">");
                    let _ = writeln!(
                        s,
                        "      <geometry><mesh filename=\"{mesh_prefix}{hname}.stl\"/></geometry>"
                    );
                    s.push_str("    </collision>\n");
                }
            }
            s.push_str("  </link>\n");
            if let Some(ref parent) = root_link {
                let _ = writeln!(s, "  <joint name=\"joint_{lname}\" type=\"fixed\">");
                let _ = writeln!(s, "    <parent link=\"{parent}\"/>");
                let _ = writeln!(s, "    <child link=\"{lname}\"/>");
                s.push_str("    <origin xyz=\"0 0 0\" rpy=\"0 0 0\"/>\n");
                s.push_str("  </joint>\n");
            } else {
                root_link = Some(lname);
            }
        }
    } else {
        let mat_ref = mat_names_xml
            .first()
            .map(|x| x.as_str())
            .unwrap_or("asset_pbr");
        let _ = writeln!(s, "  <link name=\"{robot_name}\">");
        write_urdf_inertial(&mut s, &phys.total);
        s.push_str("    <visual>\n");
        let _ = writeln!(
            s,
            "      <geometry><mesh filename=\"{mesh_prefix}{robot_name}.glb\"/></geometry>"
        );
        let _ = writeln!(s, "      <material name=\"{mat_ref}\"/>");
        s.push_str("    </visual>\n");
        if let Some(ref hr) = asset.hull_report {
            for h in &hr.hulls {
                let hname = xml_escape(&sanitize_ident(&h.name, "hull"));
                let _ = writeln!(s, "    <collision name=\"{hname}\">");
                let _ = writeln!(
                    s,
                    "      <geometry><mesh filename=\"{mesh_prefix}{hname}.stl\"/></geometry>"
                );
                s.push_str("    </collision>\n");
            }
        } else {
            s.push_str("    <collision>\n");
            let _ = writeln!(
                s,
                "      <geometry><mesh filename=\"{mesh_prefix}{robot_name}.stl\"/></geometry>"
            );
            s.push_str("    </collision>\n");
        }
        s.push_str("  </link>\n");
    }

    s.push_str("</robot>\n");
    s
}

/// Export crisp 2×2 4-View Studio PNG (zero GPU, zero deps):
/// Top-Left: Conditioned Visual Mesh Iso | Top-Right: Color-Coded Convex Collision Hulls Iso
/// Bottom-Left: Front Elevation Profile   | Bottom-Right: Packed UV Atlas `[0, 1]^2`
#[derive(Clone, Copy, PartialEq, Eq)]
enum StudioLens {
    StudioClay,
    Zebra,
    ContactAo,
    CurvatureH,
}

/// Use the same 42-degree crease as the studio and zebra renderers.
pub(crate) fn baked_corner_normals(verts: &[Vec3], tris: &[[usize; 3]]) -> Vec<[Vec3; 3]> {
    compute_crease_corner_normals(verts, tris, 42.0_f64.to_radians().cos())
}

/// Compute crease-aware smooth corner normals (`[n0, n1, n2]` per triangle):
/// faces sharing a vertex are averaged only when `dot(n_f, n_other) >= crease_cos` (e.g. cos(42°)).
fn compute_crease_corner_normals(
    verts: &[Vec3],
    tris: &[[usize; 3]],
    crease_cos: f64,
) -> Vec<[Vec3; 3]> {
    let mut f_norms: Vec<Vec3> = Vec::with_capacity(tris.len());
    let mut f_areas: Vec<f64> = Vec::with_capacity(tris.len());
    let mut v_tris: Vec<Vec<usize>> = vec![Vec::new(); verts.len()];

    for (fi, &t) in tris.iter().enumerate() {
        let cr = (verts[t[1]] - verts[t[0]]).cross(verts[t[2]] - verts[t[0]]);
        let l = cr.len();
        f_norms.push(if l > 1e-15 {
            cr / l
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        });
        f_areas.push(0.5 * l);
        v_tris[t[0]].push(fi);
        v_tris[t[1]].push(fi);
        v_tris[t[2]].push(fi);
    }

    let mut out = Vec::with_capacity(tris.len());
    for (fi, &t) in tris.iter().enumerate() {
        let nf = f_norms[fi];
        let mut cn = [nf; 3];
        for k in 0..3 {
            let mut acc = Vec3::ZERO;
            for &nb in &v_tris[t[k]] {
                if f_norms[nb].dot(nf) >= crease_cos {
                    acc = acc + f_norms[nb] * f_areas[nb].max(1e-12);
                }
            }
            let l = acc.len();
            cn[k] = if l > 1e-15 { acc / l } else { nf };
        }
        out.push(cn);
    }
    out
}

#[inline]
fn sinc_pi(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1e-6 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

/// Software G-buffer rasterizer + 3-point Oren-Nayar studio clay / SSAO / cavity / Zebra / Curvature shader.
#[allow(clippy::too_many_arguments)]
fn render_panel_gbuffer(
    rgb: &mut [u8],
    full_w: usize,
    vx0: usize,
    vy0: usize,
    vw: usize,
    vh: usize,
    bb: crate::math::Aabb,
    verts: &[Vec3],
    tris: &[[usize; 3]],
    corner_norms: &[[Vec3; 3]],
    vert_h_norm: Option<&[f64]>,
    tri_albedos: Option<&[[f32; 3]]>,
    default_albedo: [f32; 3],
    forward: Vec3,
    up_hint: Vec3,
    lens: StudioLens,
) {
    if vw == 0 || vh == 0 || tris.is_empty() {
        return;
    }
    let center = bb.center();
    let diag = bb.diagonal().max(1e-5);
    let right = forward.cross(up_hint).norm();
    let up = right.cross(forward).norm();

    let mut min_u = f64::INFINITY;
    let mut max_u = f64::NEG_INFINITY;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &x in &[bb.min.x, bb.max.x] {
        for &y in &[bb.min.y, bb.max.y] {
            for &z in &[bb.min.z, bb.max.z] {
                let d = Vec3::new(x, y, z) - center;
                let u = d.dot(right);
                let v = d.dot(up);
                min_u = min_u.min(u);
                max_u = max_u.max(u);
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
        }
    }
    let scale = ((vw as f64 * 0.80) / (max_u - min_u).max(1e-4))
        .min((vh as f64 * 0.80) / (max_v - min_v).max(1e-4));
    let mid_u = 0.5 * (min_u + max_u);
    let mid_v = 0.5 * (min_v + max_v);

    let project = |p: Vec3| -> (f64, f64, f64) {
        let d = p - center;
        (
            vw as f64 * 0.5 + (d.dot(right) - mid_u) * scale,
            vh as f64 * 0.5 - (d.dot(up) - mid_v) * scale,
            d.dot(forward),
        )
    };

    let npix = vw * vh;
    let mut depth = vec![f32::INFINITY; npix];
    let mut g_norm = vec![[0.0_f32; 3]; npix];
    let mut g_wz = vec![0.0_f32; npix];
    let mut g_h = vec![0.0_f32; npix];
    let mut g_alb = vec![default_albedo; npix];

    for (ti, &t) in tris.iter().enumerate() {
        let a = verts[t[0]];
        let b = verts[t[1]];
        let c = verts[t[2]];
        let fn_v = (b - a).cross(c - a);
        let fn_l = fn_v.len();
        if fn_l <= 1e-15 {
            continue;
        }
        let fn_u = fn_v / fn_l;
        if fn_u.dot(forward) > 0.10 {
            continue;
        }
        let p0 = project(a);
        let p1 = project(b);
        let p2 = project(c);
        let area = (p1.0 - p0.0) * (p2.1 - p0.1) - (p1.1 - p0.1) * (p2.0 - p0.0);
        if area.abs() < 1e-5 {
            continue;
        }
        let inv_area = 1.0 / area;

        let min_x = p0.0.min(p1.0).min(p2.0).floor().max(0.0) as usize;
        let max_x = p0.0.max(p1.0).max(p2.0).ceil().min((vw - 1) as f64) as usize;
        let min_y = p0.1.min(p1.1).min(p2.1).floor().max(0.0) as usize;
        let max_y = p0.1.max(p1.1).max(p2.1).ceil().min((vh - 1) as f64) as usize;

        let cn = corner_norms[ti];
        let (h0, h1, h2) = match vert_h_norm {
            Some(hv) => (hv[t[0]], hv[t[1]], hv[t[2]]),
            None => (0.0, 0.0, 0.0),
        };
        let alb = tri_albedos.map(|arr| arr[ti]).unwrap_or(default_albedo);

        for py in min_y..=max_y {
            let fy = py as f64 + 0.5;
            for px in min_x..=max_x {
                let fx = px as f64 + 0.5;
                let w0 = ((p1.0 - fx) * (p2.1 - fy) - (p1.1 - fy) * (p2.0 - fx)) * inv_area;
                let w1 = ((p2.0 - fx) * (p0.1 - fy) - (p2.1 - fy) * (p0.0 - fx)) * inv_area;
                let w2 = 1.0 - w0 - w1;
                if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                    continue;
                }
                let z = (w0 * p0.2 + w1 * p1.2 + w2 * p2.2) as f32;
                let idx = py * vw + px;
                if z < depth[idx] {
                    depth[idx] = z;
                    let n = (cn[0] * w0 + cn[1] * w1 + cn[2] * w2).norm();
                    g_norm[idx] = [n.x as f32, n.y as f32, n.z as f32];
                    g_wz[idx] = (w0 * a.z + w1 * b.z + w2 * c.z) as f32;
                    g_h[idx] = (w0 * h0 + w1 * h1 + w2 * h2) as f32;
                    g_alb[idx] = alb;
                }
            }
        }
    }

    // Precompute phase buffer for Nyquist-antialiased Zebra stripes
    let view = forward * -1.0;
    let zebra_axis = (up * 0.72 + right * 0.55 + forward * 0.18).norm();
    let zebra_phase: Vec<f32> = if lens == StudioLens::Zebra {
        let mut ph = vec![0.0_f32; npix];
        for idx in 0..npix {
            if depth[idx].is_finite() {
                let mut n = Vec3::new(
                    g_norm[idx][0] as f64,
                    g_norm[idx][1] as f64,
                    g_norm[idx][2] as f64,
                );
                let mut ndv = n.dot(view);
                if ndv < 0.0 {
                    n = n * -1.0;
                    ndv = -ndv;
                }
                let refl = n * (2.0 * ndv) - view;
                ph[idx] = (16.0 * std::f64::consts::PI * refl.dot(zebra_axis)) as f32;
            }
        }
        ph
    } else {
        Vec::new()
    };

    // 12-tap golden-angle horizon SSAO constants (adapted from FORM-TASTE lighting.py)
    let world_radius = (0.11 * diag).max(1e-4);
    let radius_px = (world_radius * scale).clamp(3.0, 18.0);
    let inv_scale = 1.0 / scale.max(1e-6);
    let mut taps = [(0.0_f64, 0.0_f64); 12];
    for (k, tap) in taps.iter_mut().enumerate() {
        let ang = (k as f64) * 2.399963229728653;
        let r = radius_px * (((k as f64) + 0.5) / 12.0).sqrt();
        *tap = ((r * ang.cos()).round(), (r * ang.sin()).round());
    }

    // 3-point camera-anchored gallery lights (warm key, cool sky fill, crisp rim)
    let l_key = (right * 0.58 + up * 0.52 - forward * 0.63).norm();
    let l_fill = (right * -0.72 + up * 0.35 - forward * 0.60).norm();
    let l_rim = (right * -0.25 + up * 0.45 + forward * 0.86).norm();
    let lights = [
        (l_key, 2.2_f64, [1.0_f64, 244.0 / 255.0, 232.0 / 255.0]),
        (
            l_fill,
            0.75_f64,
            [220.0 / 255.0, 232.0 / 255.0, 245.0 / 255.0],
        ),
        (l_rim, 1.35_f64, [1.0_f64, 1.0, 1.0]),
    ];
    let r2 = 0.78_f64 * 0.78;
    let on_a = 1.0 - 0.5 * r2 / (r2 + 0.33);
    let on_b = 0.45 * r2 / (r2 + 0.09);
    let z_min = bb.min.z;

    for py in 0..vh {
        for px in 0..vw {
            let idx = py * vw + px;
            let d0 = depth[idx];
            if !d0.is_finite() {
                continue;
            }
            let mut n = Vec3::new(
                g_norm[idx][0] as f64,
                g_norm[idx][1] as f64,
                g_norm[idx][2] as f64,
            );
            let mut ndv = n.dot(view);
            if ndv < 0.0 {
                n = n * -1.0;
                ndv = -ndv;
            }
            let ndv = ndv.clamp(0.0, 1.0);

            // Screen-space 12-tap horizon SSAO + ground-plane contact occlusion
            let mut occ = 0.0_f64;
            for &(dx, dy) in &taps {
                let ix = (px as isize + dx as isize).clamp(0, (vw - 1) as isize) as usize;
                let iy = (py as isize + dy as isize).clamp(0, (vh - 1) as isize) as usize;
                let d_nb = depth[iy * vw + ix];
                if !d_nb.is_finite() {
                    continue;
                }
                let du = (ix as f64 - px as f64) * inv_scale;
                let dv = (py as f64 - iy as f64) * inv_scale;
                let dz = (d_nb - d0) as f64;
                let delta = right * du + up * dv + forward * dz;
                let dist = delta.len();
                if dist > 1e-7 && dist < world_radius {
                    let cos_h = delta.dot(n) / dist;
                    if cos_h > 0.04 {
                        occ += (cos_h - 0.04) * (1.0 - dist / world_radius);
                    }
                }
            }
            let ssao = (1.0 - 3.6 * occ / 12.0).clamp(0.30, 1.0);
            let ground_h = (g_wz[idx] as f64 - z_min).max(0.0);
            let floor_vis =
                1.0 - 0.55 * (-ground_h / (0.10 * diag)).exp() * 0.5 * (1.0 - n.z).clamp(0.0, 2.0);
            let ao = (ssao * floor_vis).clamp(0.22, 1.0);
            let h_val = g_h[idx] as f64;
            let cavity = (1.0 - 0.35 * (-h_val).max(0.0)).clamp(0.55, 1.0);

            let lin = match lens {
                StudioLens::StudioClay => {
                    let mut diff = [0.0_f64; 3];
                    for (l, inten, col) in &lights {
                        let nl = n.dot(*l).max(0.0);
                        if nl <= 0.0 {
                            continue;
                        }
                        let az = (view.dot(*l) - nl * ndv).max(0.0);
                        let resp = nl * (on_a + on_b * az / ndv.max(nl).max(1e-6));
                        let k = inten * resp / std::f64::consts::PI;
                        diff[0] += k * col[0];
                        diff[1] += k * col[1];
                        diff[2] += k * col[2];
                    }
                    let fres = 0.14 * (1.0 - ndv).powi(4);
                    let alb = g_alb[idx];
                    let mut out_c = [0.0_f64; 3];
                    for c in 0..3 {
                        let v = (alb[c] as f64)
                            * (0.24 * ao + 1.45 * diff[c] * (0.58 + 0.42 * ao))
                            * cavity
                            + fres;
                        out_c[c] = v / (1.0 + 0.28 * v);
                    }
                    out_c
                }
                StudioLens::Zebra => {
                    let ph = zebra_phase[idx] as f64;
                    let gx = if px > 0
                        && px + 1 < vw
                        && depth[idx - 1].is_finite()
                        && depth[idx + 1].is_finite()
                    {
                        0.5 * (zebra_phase[idx + 1] - zebra_phase[idx - 1]) as f64
                    } else {
                        0.0
                    };
                    let gy = if py > 0
                        && py + 1 < vh
                        && depth[idx - vw].is_finite()
                        && depth[idx + vw].is_finite()
                    {
                        0.5 * (zebra_phase[idx + vw] - zebra_phase[idx - vw]) as f64
                    } else {
                        0.0
                    };
                    let contrast = sinc_pi((gx / (2.0 * std::f64::consts::PI)).clamp(-1.0, 1.0))
                        * sinc_pi((gy / (2.0 * std::f64::consts::PI)).clamp(-1.0, 1.0));
                    let raw = (0.5 + 1.6 * ph.cos()).clamp(0.0, 1.0);
                    let stripe = 0.5 + contrast * (raw - 0.5);
                    let v = (0.028 + 0.85 * stripe) * (0.55 + 0.45 * ao);
                    [v, v, v]
                }
                StudioLens::ContactAo => {
                    let v = 0.78 * ao.powf(2.2) * cavity;
                    [v, v * 0.985, v * 0.96]
                }
                StudioLens::CurvatureH => {
                    let t = (h_val * 0.35).clamp(-1.0, 1.0);
                    let mid = [0.68, 0.65, 0.60];
                    let base = if t < 0.0 {
                        let s = -t;
                        [
                            mid[0] * (1.0 - s) + 0.08 * s,
                            mid[1] * (1.0 - s) + 0.26 * s,
                            mid[2] * (1.0 - s) + 0.72 * s,
                        ]
                    } else {
                        let s = t;
                        [
                            mid[0] * (1.0 - s) + 0.76 * s,
                            mid[1] * (1.0 - s) + 0.16 * s,
                            mid[2] * (1.0 - s) + 0.09 * s,
                        ]
                    };
                    let shade = 0.30 + 0.62 * n.dot(l_key).max(0.0) + 0.20 * n.dot(l_fill).max(0.0);
                    [
                        base[0] * shade * (0.55 + 0.45 * ao),
                        base[1] * shade * (0.55 + 0.45 * ao),
                        base[2] * shade * (0.55 + 0.45 * ao),
                    ]
                }
            };

            let o = ((vy0 + py) * full_w + (vx0 + px)) * 3;
            rgb[o] = (linear_to_srgb(lin[0]) * 255.0).clamp(0.0, 255.0) as u8;
            rgb[o + 1] = (linear_to_srgb(lin[1]) * 255.0).clamp(0.0, 255.0) as u8;
            rgb[o + 2] = (linear_to_srgb(lin[2]) * 255.0).clamp(0.0, 255.0) as u8;
        }
    }
}

/// Export crisp 2×2 4-View Warm Studio Clay PNG (zero GPU, zero deps):
/// Smooth crease-aware normals + 3-point Oren-Nayar lighting + 12-tap horizon SSAO + cavity darkening.
/// Top-Left: Conditioned Visual Mesh Iso | Top-Right: Color-Coded Convex Hulls (or Zebra Stripes)
/// Bottom-Left: Front Elevation Profile   | Bottom-Right: Packed UV Atlas `[0, 1]^2`
pub fn export_studio_png(asset: &AssetState, width: usize, height: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; width * height * 3];
    for y in 0..height {
        let t = y as f32 / height.max(1) as f32;
        let bg = [
            (18.0 + 10.0 * (1.0 - t)) as u8,
            (21.0 + 11.0 * (1.0 - t)) as u8,
            (27.0 + 12.0 * (1.0 - t)) as u8,
        ];
        for x in 0..width {
            let o = (y * width + x) * 3;
            rgb[o] = bg[0];
            rgb[o + 1] = bg[1];
            rgb[o + 2] = bg[2];
        }
    }

    let bb = asset.mesh.aabb();
    if !bb.is_valid() {
        return encode_png_rgb(&rgb, width as u32, height as u32);
    }

    let hw = width / 2;
    let hh = height / 2;
    let diag = bb.diagonal().max(1e-5);
    let r_scale = 0.5 * diag;
    let crease_cos = 42.0_f64.to_radians().cos();
    let mesh_norms = compute_crease_corner_normals(&asset.mesh.verts, &asset.mesh.tris, crease_cos);
    let vert_h_norm: Vec<f64> = compute_vertex_mean_curvature(&asset.mesh)
        .into_iter()
        .map(|h| h * r_scale)
        .collect();

    // Warm alabaster clay default (#DDD4C8 linear), or preserved multi-material base colors
    let warm_clay: [f32; 3] = [0.72, 0.66, 0.58];
    let tri_albedos: Option<Vec<[f32; 3]>> = if asset.mesh.has_materials() {
        Some(
            (0..asset.mesh.tris.len())
                .map(|ti| {
                    asset
                        .mesh
                        .tri_material(ti)
                        .map(|pm| [pm.base_color[0], pm.base_color[1], pm.base_color[2]])
                        .unwrap_or(warm_clay)
                })
                .collect(),
        )
    } else {
        None
    };

    let iso_fwd = Vec3::new(0.62, 0.54, -0.57).norm();
    let up_z = Vec3::new(0.0, 0.0, 1.0);

    let make_bg = |y0: usize, pw: usize, ph: usize| -> Vec<u8> {
        let mut p = vec![0u8; pw * ph * 3];
        for py in 0..ph {
            let t = (y0 + py) as f32 / height.max(1) as f32;
            let bg = [
                (18.0 + 10.0 * (1.0 - t)) as u8,
                (21.0 + 11.0 * (1.0 - t)) as u8,
                (27.0 + 12.0 * (1.0 - t)) as u8,
            ];
            for px in 0..pw {
                let o = (py * pw + px) * 3;
                p[o] = bg[0];
                p[o + 1] = bg[1];
                p[o + 2] = bg[2];
            }
        }
        p
    };
    let blit_panel = |dst: &mut [u8], src: &[u8], x0: usize, y0: usize, pw: usize, ph: usize| {
        for py in 0..ph {
            let so = py * pw * 3;
            let doff = ((y0 + py) * width + x0) * 3;
            dst[doff..doff + pw * 3].copy_from_slice(&src[so..so + pw * 3]);
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        let (p1, p2, p3, p4_opt) = std::thread::scope(|s| {
            let h1 = s.spawn(|| {
                let mut buf = make_bg(0, hw, hh);
                render_panel_gbuffer(
                    &mut buf,
                    hw,
                    0,
                    0,
                    hw,
                    hh,
                    bb,
                    &asset.mesh.verts,
                    &asset.mesh.tris,
                    &mesh_norms,
                    Some(&vert_h_norm),
                    tri_albedos.as_deref(),
                    warm_clay,
                    iso_fwd,
                    up_z,
                    StudioLens::StudioClay,
                );
                buf
            });
            let h2 = s.spawn(|| {
                let pw = width - hw;
                let mut buf = make_bg(0, pw, hh);
                if let Some(ref hr) = asset.hull_report {
                    const PALETTE: [[f32; 3]; 8] = [
                        [0.14, 0.56, 0.34],
                        [0.16, 0.42, 0.80],
                        [0.80, 0.38, 0.12],
                        [0.52, 0.26, 0.76],
                        [0.78, 0.20, 0.28],
                        [0.14, 0.62, 0.68],
                        [0.64, 0.60, 0.14],
                        [0.42, 0.52, 0.62],
                    ];
                    let mut hv: Vec<Vec3> = Vec::new();
                    let mut ht: Vec<[usize; 3]> = Vec::new();
                    let mut ha: Vec<[f32; 3]> = Vec::new();
                    for (hi, h) in hr.hulls.iter().enumerate() {
                        let base = hv.len();
                        hv.extend_from_slice(&h.verts);
                        let col = PALETTE[hi % PALETTE.len()];
                        for &t in &h.tris {
                            ht.push([base + t[0], base + t[1], base + t[2]]);
                            ha.push(col);
                        }
                    }
                    let h_norms = compute_crease_corner_normals(&hv, &ht, 0.99);
                    render_panel_gbuffer(
                        &mut buf,
                        pw,
                        0,
                        0,
                        pw,
                        hh,
                        bb,
                        &hv,
                        &ht,
                        &h_norms,
                        None,
                        Some(&ha),
                        warm_clay,
                        iso_fwd,
                        up_z,
                        StudioLens::StudioClay,
                    );
                } else {
                    render_panel_gbuffer(
                        &mut buf,
                        pw,
                        0,
                        0,
                        pw,
                        hh,
                        bb,
                        &asset.mesh.verts,
                        &asset.mesh.tris,
                        &mesh_norms,
                        Some(&vert_h_norm),
                        None,
                        warm_clay,
                        iso_fwd,
                        up_z,
                        StudioLens::Zebra,
                    );
                }
                buf
            });
            let h3 = s.spawn(|| {
                let ph = height - hh;
                let mut buf = make_bg(hh, hw, ph);
                render_panel_gbuffer(
                    &mut buf,
                    hw,
                    0,
                    0,
                    hw,
                    ph,
                    bb,
                    &asset.mesh.verts,
                    &asset.mesh.tris,
                    &mesh_norms,
                    Some(&vert_h_norm),
                    tri_albedos.as_deref(),
                    warm_clay,
                    Vec3::new(0.0, 1.0, 0.0),
                    up_z,
                    StudioLens::StudioClay,
                );
                buf
            });
            let h4 = if !asset.mesh.has_uvs() {
                Some(s.spawn(|| {
                    let pw = width - hw;
                    let ph = height - hh;
                    let mut buf = make_bg(hh, pw, ph);
                    render_panel_gbuffer(
                        &mut buf,
                        pw,
                        0,
                        0,
                        pw,
                        ph,
                        bb,
                        &asset.mesh.verts,
                        &asset.mesh.tris,
                        &mesh_norms,
                        Some(&vert_h_norm),
                        tri_albedos.as_deref(),
                        warm_clay,
                        Vec3::new(-1.0, 0.0, 0.0),
                        up_z,
                        StudioLens::StudioClay,
                    );
                    buf
                }))
            } else {
                None
            };
            (
                h1.join().unwrap(),
                h2.join().unwrap(),
                h3.join().unwrap(),
                h4.map(|h| h.join().unwrap()),
            )
        });
        blit_panel(&mut rgb, &p1, 0, 0, hw, hh);
        blit_panel(&mut rgb, &p2, hw, 0, width - hw, hh);
        blit_panel(&mut rgb, &p3, 0, hh, hw, height - hh);
        if let Some(p4) = p4_opt {
            blit_panel(&mut rgb, &p4, hw, hh, width - hw, height - hh);
        } else {
            let mut zbuf = vec![f64::INFINITY; width * height];
            let pad = 18usize;
            let uw = (width - hw).saturating_sub(pad * 2).max(16);
            let uh = (height - hh).saturating_sub(pad * 2).max(16);
            let sq = uw.min(uh);
            let ux0 = hw + (width - hw - sq) / 2;
            let uy0 = hh + (height - hh - sq) / 2;
            for py in uy0..(uy0 + sq) {
                for px in ux0..(ux0 + sq) {
                    let o = (py * width + px) * 3;
                    let border = px == ux0 || px == ux0 + sq - 1 || py == uy0 || py == uy0 + sq - 1;
                    if border {
                        rgb[o] = 66;
                        rgb[o + 1] = 84;
                        rgb[o + 2] = 108;
                    } else {
                        rgb[o] = 12;
                        rgb[o + 1] = 16;
                        rgb[o + 2] = 24;
                    }
                }
            }
            for (ti, uv3) in asset.mesh.uvs.iter().enumerate() {
                let p = |u: Vec2| -> (f64, f64, f64) {
                    (
                        ux0 as f64 + u.x * sq as f64,
                        uy0 as f64 + (1.0 - u.y) * sq as f64,
                        0.0,
                    )
                };
                let shade = 140 + ((ti * 37) % 85) as u8;
                let col = [64, shade, 215];
                raster_tri(
                    &mut rgb,
                    &mut zbuf,
                    width,
                    ux0,
                    uy0,
                    ux0 + sq,
                    uy0 + sq,
                    p(uv3[0]),
                    p(uv3[1]),
                    p(uv3[2]),
                    col,
                );
            }
        }
    }

    #[cfg(target_arch = "wasm32")]
    {
        let _ = (make_bg, blit_panel);
        render_panel_gbuffer(
            &mut rgb,
            width,
            0,
            0,
            hw,
            hh,
            bb,
            &asset.mesh.verts,
            &asset.mesh.tris,
            &mesh_norms,
            Some(&vert_h_norm),
            tri_albedos.as_deref(),
            warm_clay,
            iso_fwd,
            up_z,
            StudioLens::StudioClay,
        );
        if let Some(ref hr) = asset.hull_report {
            const PALETTE: [[f32; 3]; 8] = [
                [0.14, 0.56, 0.34],
                [0.16, 0.42, 0.80],
                [0.80, 0.38, 0.12],
                [0.52, 0.26, 0.76],
                [0.78, 0.20, 0.28],
                [0.14, 0.62, 0.68],
                [0.64, 0.60, 0.14],
                [0.42, 0.52, 0.62],
            ];
            let mut hv: Vec<Vec3> = Vec::new();
            let mut ht: Vec<[usize; 3]> = Vec::new();
            let mut ha: Vec<[f32; 3]> = Vec::new();
            for (hi, h) in hr.hulls.iter().enumerate() {
                let base = hv.len();
                hv.extend_from_slice(&h.verts);
                let col = PALETTE[hi % PALETTE.len()];
                for &t in &h.tris {
                    ht.push([base + t[0], base + t[1], base + t[2]]);
                    ha.push(col);
                }
            }
            let h_norms = compute_crease_corner_normals(&hv, &ht, 0.99);
            render_panel_gbuffer(
                &mut rgb,
                width,
                hw,
                0,
                width - hw,
                hh,
                bb,
                &hv,
                &ht,
                &h_norms,
                None,
                Some(&ha),
                warm_clay,
                iso_fwd,
                up_z,
                StudioLens::StudioClay,
            );
        } else {
            render_panel_gbuffer(
                &mut rgb,
                width,
                hw,
                0,
                width - hw,
                hh,
                bb,
                &asset.mesh.verts,
                &asset.mesh.tris,
                &mesh_norms,
                Some(&vert_h_norm),
                None,
                warm_clay,
                iso_fwd,
                up_z,
                StudioLens::Zebra,
            );
        }
        render_panel_gbuffer(
            &mut rgb,
            width,
            0,
            hh,
            hw,
            height - hh,
            bb,
            &asset.mesh.verts,
            &asset.mesh.tris,
            &mesh_norms,
            Some(&vert_h_norm),
            tri_albedos.as_deref(),
            warm_clay,
            Vec3::new(0.0, 1.0, 0.0),
            up_z,
            StudioLens::StudioClay,
        );
        if asset.mesh.has_uvs() {
            let mut zbuf = vec![f64::INFINITY; width * height];
            let pad = 18usize;
            let uw = (width - hw).saturating_sub(pad * 2).max(16);
            let uh = (height - hh).saturating_sub(pad * 2).max(16);
            let sq = uw.min(uh);
            let ux0 = hw + (width - hw - sq) / 2;
            let uy0 = hh + (height - hh - sq) / 2;
            for py in uy0..(uy0 + sq) {
                for px in ux0..(ux0 + sq) {
                    let o = (py * width + px) * 3;
                    let border = px == ux0 || px == ux0 + sq - 1 || py == uy0 || py == uy0 + sq - 1;
                    if border {
                        rgb[o] = 66;
                        rgb[o + 1] = 84;
                        rgb[o + 2] = 108;
                    } else {
                        rgb[o] = 12;
                        rgb[o + 1] = 16;
                        rgb[o + 2] = 24;
                    }
                }
            }
            for (ti, uv3) in asset.mesh.uvs.iter().enumerate() {
                let p = |u: Vec2| -> (f64, f64, f64) {
                    (
                        ux0 as f64 + u.x * sq as f64,
                        uy0 as f64 + (1.0 - u.y) * sq as f64,
                        0.0,
                    )
                };
                let shade = 140 + ((ti * 37) % 85) as u8;
                let col = [64, shade, 215];
                raster_tri(
                    &mut rgb,
                    &mut zbuf,
                    width,
                    ux0,
                    uy0,
                    ux0 + sq,
                    uy0 + sq,
                    p(uv3[0]),
                    p(uv3[1]),
                    p(uv3[2]),
                    col,
                );
            }
        } else {
            render_panel_gbuffer(
                &mut rgb,
                width,
                hw,
                hh,
                width - hw,
                height - hh,
                bb,
                &asset.mesh.verts,
                &asset.mesh.tris,
                &mesh_norms,
                Some(&vert_h_norm),
                tri_albedos.as_deref(),
                warm_clay,
                Vec3::new(-1.0, 0.0, 0.0),
                up_z,
                StudioLens::StudioClay,
            );
        }
    }

    // Crisp panel dividers
    for x in 0..width {
        let o = (hh * width + x) * 3;
        rgb[o] = 48;
        rgb[o + 1] = 60;
        rgb[o + 2] = 78;
    }
    for y in 0..height {
        let o = (y * width + hw) * 3;
        rgb[o] = 48;
        rgb[o + 1] = 60;
        rgb[o + 2] = 78;
    }

    encode_png_rgb(&rgb, width as u32, height as u32)
}

/// Export 2×2 Class-A Surface Diagnostic PNG (zero GPU, zero deps):
/// Top-Left: Zebra Reflection Stripes (Front Iso) | Top-Right: Zebra Reflection Stripes (Rear Iso)
/// Bottom-Left: Contact AO & Cavity               | Bottom-Right: Signed Mean Curvature `H` Map
pub fn export_zebra_png(asset: &AssetState, width: usize, height: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; width * height * 3];
    for y in 0..height {
        let t = y as f32 / height.max(1) as f32;
        let bg = [
            (18.0 + 10.0 * (1.0 - t)) as u8,
            (21.0 + 11.0 * (1.0 - t)) as u8,
            (27.0 + 12.0 * (1.0 - t)) as u8,
        ];
        for x in 0..width {
            let o = (y * width + x) * 3;
            rgb[o] = bg[0];
            rgb[o + 1] = bg[1];
            rgb[o + 2] = bg[2];
        }
    }

    let bb = asset.mesh.aabb();
    if !bb.is_valid() {
        return encode_png_rgb(&rgb, width as u32, height as u32);
    }

    let hw = width / 2;
    let hh = height / 2;
    let r_scale = 0.5 * bb.diagonal().max(1e-5);
    let crease_cos = 42.0_f64.to_radians().cos();
    let mesh_norms = compute_crease_corner_normals(&asset.mesh.verts, &asset.mesh.tris, crease_cos);
    let vert_h_norm: Vec<f64> = compute_vertex_mean_curvature(&asset.mesh)
        .into_iter()
        .map(|h| h * r_scale)
        .collect();
    let warm_clay: [f32; 3] = [0.72, 0.66, 0.58];
    let iso_front = Vec3::new(0.62, 0.54, -0.57).norm();
    let iso_rear = Vec3::new(-0.62, -0.54, -0.57).norm();
    let up_z = Vec3::new(0.0, 0.0, 1.0);

    let blit_panel = |dst: &mut [u8], src: &[u8], x0: usize, y0: usize, pw: usize, ph: usize| {
        for py in 0..ph {
            let so = py * pw * 3;
            let doff = ((y0 + py) * width + x0) * 3;
            dst[doff..doff + pw * 3].copy_from_slice(&src[so..so + pw * 3]);
        }
    };
    let make_bg = |y0: usize, pw: usize, ph: usize| -> Vec<u8> {
        let mut p = vec![0u8; pw * ph * 3];
        for py in 0..ph {
            let t = (y0 + py) as f32 / height.max(1) as f32;
            let bg = [
                (18.0 + 10.0 * (1.0 - t)) as u8,
                (21.0 + 11.0 * (1.0 - t)) as u8,
                (27.0 + 12.0 * (1.0 - t)) as u8,
            ];
            for px in 0..pw {
                let o = (py * pw + px) * 3;
                p[o] = bg[0];
                p[o + 1] = bg[1];
                p[o + 2] = bg[2];
            }
        }
        p
    };

    #[cfg(not(target_arch = "wasm32"))]
    let (p1, p2, p3, p4) = std::thread::scope(|s| {
        let h1 = s.spawn(|| {
            let mut buf = make_bg(0, hw, hh);
            render_panel_gbuffer(
                &mut buf,
                hw,
                0,
                0,
                hw,
                hh,
                bb,
                &asset.mesh.verts,
                &asset.mesh.tris,
                &mesh_norms,
                Some(&vert_h_norm),
                None,
                warm_clay,
                iso_front,
                up_z,
                StudioLens::Zebra,
            );
            buf
        });
        let h2 = s.spawn(|| {
            let pw = width - hw;
            let mut buf = make_bg(0, pw, hh);
            render_panel_gbuffer(
                &mut buf,
                pw,
                0,
                0,
                pw,
                hh,
                bb,
                &asset.mesh.verts,
                &asset.mesh.tris,
                &mesh_norms,
                Some(&vert_h_norm),
                None,
                warm_clay,
                iso_rear,
                up_z,
                StudioLens::Zebra,
            );
            buf
        });
        let h3 = s.spawn(|| {
            let ph = height - hh;
            let mut buf = make_bg(hh, hw, ph);
            render_panel_gbuffer(
                &mut buf,
                hw,
                0,
                0,
                hw,
                ph,
                bb,
                &asset.mesh.verts,
                &asset.mesh.tris,
                &mesh_norms,
                Some(&vert_h_norm),
                None,
                warm_clay,
                iso_front,
                up_z,
                StudioLens::ContactAo,
            );
            buf
        });
        let h4 = s.spawn(|| {
            let pw = width - hw;
            let ph = height - hh;
            let mut buf = make_bg(hh, pw, ph);
            render_panel_gbuffer(
                &mut buf,
                pw,
                0,
                0,
                pw,
                ph,
                bb,
                &asset.mesh.verts,
                &asset.mesh.tris,
                &mesh_norms,
                Some(&vert_h_norm),
                None,
                warm_clay,
                iso_front,
                up_z,
                StudioLens::CurvatureH,
            );
            buf
        });
        (
            h1.join().unwrap(),
            h2.join().unwrap(),
            h3.join().unwrap(),
            h4.join().unwrap(),
        )
    });
    #[cfg(not(target_arch = "wasm32"))]
    {
        blit_panel(&mut rgb, &p1, 0, 0, hw, hh);
        blit_panel(&mut rgb, &p2, hw, 0, width - hw, hh);
        blit_panel(&mut rgb, &p3, 0, hh, hw, height - hh);
        blit_panel(&mut rgb, &p4, hw, hh, width - hw, height - hh);
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (blit_panel, make_bg);
        render_panel_gbuffer(
            &mut rgb,
            width,
            0,
            0,
            hw,
            hh,
            bb,
            &asset.mesh.verts,
            &asset.mesh.tris,
            &mesh_norms,
            Some(&vert_h_norm),
            None,
            warm_clay,
            iso_front,
            up_z,
            StudioLens::Zebra,
        );
        render_panel_gbuffer(
            &mut rgb,
            width,
            hw,
            0,
            width - hw,
            hh,
            bb,
            &asset.mesh.verts,
            &asset.mesh.tris,
            &mesh_norms,
            Some(&vert_h_norm),
            None,
            warm_clay,
            iso_rear,
            up_z,
            StudioLens::Zebra,
        );
        render_panel_gbuffer(
            &mut rgb,
            width,
            0,
            hh,
            hw,
            height - hh,
            bb,
            &asset.mesh.verts,
            &asset.mesh.tris,
            &mesh_norms,
            Some(&vert_h_norm),
            None,
            warm_clay,
            iso_front,
            up_z,
            StudioLens::ContactAo,
        );
        render_panel_gbuffer(
            &mut rgb,
            width,
            hw,
            hh,
            width - hw,
            height - hh,
            bb,
            &asset.mesh.verts,
            &asset.mesh.tris,
            &mesh_norms,
            Some(&vert_h_norm),
            None,
            warm_clay,
            iso_front,
            up_z,
            StudioLens::CurvatureH,
        );
    }

    for x in 0..width {
        let o = (hh * width + x) * 3;
        rgb[o] = 48;
        rgb[o + 1] = 60;
        rgb[o + 2] = 78;
    }
    for y in 0..height {
        let o = (y * width + hw) * 3;
        rgb[o] = 48;
        rgb[o + 1] = 60;
        rgb[o + 2] = 78;
    }

    encode_png_rgb(&rgb, width as u32, height as u32)
}

/// Export a clean dark-studio SVG telemetry + UV Atlas inspection sheet.
pub fn export_svg_sheet(asset: &AssetState) -> String {
    let st = asset.mesh.stats();
    let mut s = String::with_capacity(16 * 1024);
    s.push_str(r##"<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="620" viewBox="0 0 1000 620">"##);
    s.push_str(r##"<rect width="1000" height="620" fill="#0d1117"/>"##);
    s.push_str(r##"<rect x="20" y="64" width="520" height="532" rx="8" fill="#131922" stroke="#283445"/>"##);
    s.push_str(r##"<rect x="560" y="64" width="420" height="532" rx="8" fill="#131922" stroke="#283445"/>"##);

    let wt_col = if st.watertight { "#3fb950" } else { "#f85149" };
    let wt_txt = if st.watertight {
        "WT=OK (MANIFOLD)"
    } else {
        "OPEN / NON-MANIFOLD"
    };
    let _ = write!(
        s,
        r##"<text x="24" y="40" fill="#e6edf3" font-family="monospace" font-size="20" font-weight="bold">HULLYEAH ASSET CONDITIONING SHEET</text>
<rect x="440" y="18" width="188" height="28" rx="6" fill="{wt_col}" opacity="0.2" stroke="{wt_col}"/>
<text x="534" y="37" text-anchor="middle" fill="{wt_col}" font-family="monospace" font-size="13" font-weight="bold">{wt_txt}</text>
<text x="40" y="92" fill="#8b949e" font-family="monospace" font-size="13" font-weight="bold">PACKED UV ATLAS [0, 1]²</text>"##
    );

    // Draw UV triangles inside [48..512] x [112..576] (464x464)
    s.push_str(
        r##"<rect x="48" y="112" width="464" height="464" fill="#0b0f16" stroke="#30363d"/>"##,
    );
    if asset.mesh.has_uvs() {
        for uv3 in &asset.mesh.uvs {
            let x0 = 48.0 + uv3[0].x * 464.0;
            let y0 = 576.0 - uv3[0].y * 464.0;
            let x1 = 48.0 + uv3[1].x * 464.0;
            let y1 = 576.0 - uv3[1].y * 464.0;
            let x2 = 48.0 + uv3[2].x * 464.0;
            let y2 = 576.0 - uv3[2].y * 464.0;
            let _ = write!(
                s,
                r##"<polygon points="{x0:.1},{y0:.1} {x1:.1},{y1:.1} {x2:.1},{y2:.1}" fill="#388bfd" fill-opacity="0.32" stroke="#58a6ff" stroke-width="0.6"/>"##
            );
        }
    }

    // Telemetry panel
    s.push_str(r##"<text x="580" y="96" fill="#8b949e" font-family="monospace" font-size="13" font-weight="bold">TELEMETRY &amp; COLLISION HULLS</text>"##);
    let sz = st.bbox.size();
    let mut lines = vec![
        format!("Asset: {}", asset.mesh.name),
        format!("Mesh: V={} F={} E={}", st.verts, st.tris, st.edges),
        format!(
            "Topology: WT={} B={} NM={} C={}",
            if st.watertight { "ok" } else { "no" },
            st.boundary_edges,
            st.non_manifold_edges,
            st.components
        ),
        format!(
            "Volume: {:.4} m³ | Area: {:.3} m²",
            st.signed_volume, st.surface_area
        ),
        format!(
            "Size: [{:.2} × {:.2} × {:.2} m] Grounded={}",
            sz.x, sz.y, sz.z, st.grounded
        ),
    ];
    if let Some(ref uv) = asset.uv_report {
        lines.push(format!(
            "UV Atlas: charts={} coverage={:.1}% overlap={}",
            uv.charts,
            uv.coverage * 100.0,
            uv.overlapping_charts
        ));
    }
    if !asset.lods.is_empty() {
        let lod_s = asset
            .lods
            .iter()
            .map(|(n, m)| format!("{n}:{}t", m.tris.len()))
            .collect::<Vec<_>>()
            .join(" ");
        lines.push(format!("LODs: {lod_s}"));
    }
    if let Some(ref hr) = asset.hull_report {
        lines.push(format!(
            "Hulls: {} (max_v={}, concavity={:.1}%)",
            hr.hulls.len(),
            hr.max_verts_per_hull,
            hr.concavity_ratio * 100.0
        ));
        lines.push(format!(
            "Hull Vol: {:.4} m³ vs Mesh {:.4} m³",
            hr.total_hull_volume, hr.mesh_volume
        ));
        for h in hr.hulls.iter().take(10) {
            lines.push(format!(
                "  • {} V={} F={} vol={:.4}",
                h.name,
                h.verts.len(),
                h.tris.len(),
                h.volume
            ));
        }
    }

    let mut y = 130;
    for l in lines {
        let _ = write!(
            s,
            r##"<text x="580" y="{y}" fill="#c9d1d9" font-family="monospace" font-size="12">{l}</text>"##
        );
        y += 24;
    }
    s.push_str("</svg>\n");
    s
}

fn raster_tri(
    rgb: &mut [u8],
    zbuf: &mut [f64],
    stride: usize,
    cx0: usize,
    cy0: usize,
    cx1: usize,
    cy1: usize,
    a: (f64, f64, f64),
    b: (f64, f64, f64),
    c: (f64, f64, f64),
    col: [u8; 3],
) {
    let min_x = a.0.min(b.0).min(c.0).floor().max(cx0 as f64) as usize;
    let max_x =
        a.0.max(b.0)
            .max(c.0)
            .ceil()
            .min(cx1.saturating_sub(1) as f64) as usize;
    let min_y = a.1.min(b.1).min(c.1).floor().max(cy0 as f64) as usize;
    let max_y =
        a.1.max(b.1)
            .max(c.1)
            .ceil()
            .min(cy1.saturating_sub(1) as f64) as usize;
    if min_x > max_x || min_y > max_y {
        return;
    }
    let edge = |p: (f64, f64), q: (f64, f64), r: (f64, f64)| -> f64 {
        (r.0 - p.0) * (q.1 - p.1) - (r.1 - p.1) * (q.0 - p.0)
    };
    let area = edge((a.0, a.1), (b.0, b.1), (c.0, c.1));
    if area.abs() < 1e-6 {
        return;
    }
    let inv = 1.0 / area;
    for py in min_y..=max_y {
        for px in min_x..=max_x {
            let p = (px as f64 + 0.5, py as f64 + 0.5);
            let w0 = edge((b.0, b.1), (c.0, c.1), p) * inv;
            let w1 = edge((c.0, c.1), (a.0, a.1), p) * inv;
            let w2 = edge((a.0, a.1), (b.0, b.1), p) * inv;
            if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                let z = w0 * a.2 + w1 * b.2 + w2 * c.2;
                let idx = py * stride + px;
                if z < zbuf[idx] {
                    zbuf[idx] = z;
                    rgb[idx * 3] = col[0];
                    rgb[idx * 3 + 1] = col[1];
                    rgb[idx * 3 + 2] = col[2];
                }
            }
        }
    }
}

pub(crate) fn encode_png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    encode_png_rgb(rgb, width, height)
}

pub fn export_normal_png(asset: &AssetState) -> Result<Vec<u8>, String> {
    asset
        .bake_report
        .as_ref()
        .map(|b| b.normal_png.clone())
        .ok_or_else(|| "no baked normal map (run `| bake_maps()` first)".into())
}

pub fn export_ao_png(asset: &AssetState) -> Result<Vec<u8>, String> {
    asset
        .bake_report
        .as_ref()
        .map(|b| b.ao_png.clone())
        .ok_or_else(|| "no baked AO map (run `| bake_maps()` first)".into())
}

pub fn export_albedo_png(asset: &AssetState) -> Result<Vec<u8>, String> {
    asset
        .bake_report
        .as_ref()
        .and_then(|b| b.albedo_png.clone())
        .ok_or_else(|| "no baked albedo map (requires multi-material, texture, or vertex colors + `| bake_maps()`)".into())
}

pub fn export_orm_png(asset: &AssetState) -> Result<Vec<u8>, String> {
    asset
        .bake_report
        .as_ref()
        .and_then(|b| b.orm_png.clone())
        .ok_or_else(|| "no baked ORM map (run `| bake_maps()` first)".into())
}

fn json_escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

// --- Minimal zero-dependency JSON parser for GLB chunk reading ---
#[allow(dead_code)]
#[derive(Debug, Clone)]
enum JVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(BTreeMap<String, JVal>),
}

impl JVal {
    fn get(&self, k: &str) -> Option<&JVal> {
        match self {
            JVal::Obj(m) => m.get(k),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&[JVal]> {
        match self {
            JVal::Arr(v) => Some(v),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            JVal::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_f64(&self) -> Option<f64> {
        match self {
            JVal::Num(n) if n.is_finite() => Some(*n),
            _ => None,
        }
    }
    fn as_usize(&self) -> Option<usize> {
        match self {
            JVal::Num(n) if *n >= 0.0 && n.is_finite() => Some(*n as usize),
            _ => None,
        }
    }
}

fn parse_json(s: &str) -> Result<JVal, String> {
    let b = s.as_bytes();
    let mut i = 0;
    parse_jval(b, &mut i, 0)
}

fn skip_jws(b: &[u8], i: &mut usize) {
    while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') {
        *i += 1;
    }
}

fn parse_jval(b: &[u8], i: &mut usize, depth: usize) -> Result<JVal, String> {
    if depth > 64 {
        return Err("GLB JSON nesting limit exceeded".into());
    }
    skip_jws(b, i);
    if *i >= b.len() {
        return Err("unexpected EOF in GLB JSON".into());
    }
    match b[*i] {
        b'{' => {
            *i += 1;
            let mut m = BTreeMap::new();
            loop {
                skip_jws(b, i);
                if *i >= b.len() {
                    return Err("unterminated object in GLB JSON".into());
                }
                if b[*i] == b'}' {
                    *i += 1;
                    return Ok(JVal::Obj(m));
                }
                let k = parse_jstr(b, i)?;
                skip_jws(b, i);
                if *i < b.len() && b[*i] == b':' {
                    *i += 1;
                } else {
                    return Err("expected ':' in GLB JSON".into());
                }
                let v = parse_jval(b, i, depth + 1)?;
                m.insert(k, v);
                skip_jws(b, i);
                if *i < b.len() && b[*i] == b',' {
                    *i += 1;
                }
            }
        }
        b'[' => {
            *i += 1;
            let mut arr = Vec::new();
            loop {
                skip_jws(b, i);
                if *i >= b.len() {
                    return Err("unterminated array in GLB JSON".into());
                }
                if b[*i] == b']' {
                    *i += 1;
                    return Ok(JVal::Arr(arr));
                }
                arr.push(parse_jval(b, i, depth + 1)?);
                skip_jws(b, i);
                if *i < b.len() && b[*i] == b',' {
                    *i += 1;
                }
            }
        }
        b'"' => Ok(JVal::Str(parse_jstr(b, i)?)),
        b't' if b[*i..].starts_with(b"true") => {
            *i += 4;
            Ok(JVal::Bool(true))
        }
        b'f' if b[*i..].starts_with(b"false") => {
            *i += 5;
            Ok(JVal::Bool(false))
        }
        b'n' if b[*i..].starts_with(b"null") => {
            *i += 4;
            Ok(JVal::Null)
        }
        _ => {
            let start = *i;
            while *i < b.len() && matches!(b[*i], b'-' | b'+' | b'0'..=b'9' | b'.' | b'e' | b'E') {
                *i += 1;
            }
            if *i == start {
                return Err("unexpected token in GLB JSON".into());
            }
            let n: f64 = std::str::from_utf8(&b[start..*i])
                .unwrap_or("0")
                .parse()
                .map_err(|_| "bad number in GLB JSON")?;
            Ok(JVal::Num(n))
        }
    }
}

fn parse_jstr(b: &[u8], i: &mut usize) -> Result<String, String> {
    if *i >= b.len() || b[*i] != b'"' {
        return Err("expected string in GLB JSON".into());
    }
    *i += 1;
    let mut out = String::new();
    while *i < b.len() {
        let c = b[*i];
        *i += 1;
        if c == b'"' {
            return Ok(out);
        }
        if c == b'\\' && *i < b.len() {
            let esc = b[*i];
            *i += 1;
            match esc {
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0C'),
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'u' if *i + 4 <= b.len() => {
                    if let Ok(hex) = std::str::from_utf8(&b[*i..*i + 4]) {
                        if let Ok(cp) = u32::from_str_radix(hex, 16) {
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                            }
                        }
                    }
                    *i += 4;
                }
                _ => out.push(esc as char),
            }
        } else {
            out.push(c as char);
        }
    }
    Err("unterminated string in GLB JSON".into())
}
