use hullyeah_core::io::{
    export_albedo_png, export_ao_png, export_glb_with_options, export_godot_tscn,
    export_mujoco_mjcf, export_normal_png, export_obj, export_orm_png, export_ply,
    export_stl_binary, export_studio_png, export_svg_sheet, export_urdf, export_usda, export_usdz,
    export_zebra_png,
};
use hullyeah_lang::Session;
use std::collections::BTreeMap;
use std::fmt::Write as FmtWrite;
use std::fs;
use std::io::{self, BufRead, Write};

/// Compact 4-tool MCP schema strictly < 650 o200k tokens total (100% parity with `bin/hullyeah-mcp.mjs`).
const TOOLS_LIST_JSON: &str = r#"{"tools":[{"name":"eval","description":"Run Hullyeah-Pipe v0.4 (Z-up m; strict rolls back failed asserts). Sources: load(path), scan_fixture(statue|arch|chair|rock|crate). Pipe(|): weld(eps,preserve_parts), repair_non_manifold, keep_largest(n,preserve_parts), prune_small(min_ratio), fix_normals, fill_holes(max_edges), rotate(x,y,z), reorient(up), align_principal(up,mode), flatten_base(tol,depth), simplify_planar(angle,tol), normalize(height,center,ground), remesh(tris,iters), subdivide(levels,compensate,crease), local_remesh(select,rings,density), voxel_remesh(res,smooth,project), decimate(tris), quadrify(angle,preserve_uvs,retopo), fair(iters,tau,restore,crease), stabilize(strength,margin), audit(gap_tol,crease), lod(0.5,0.25), uv_pack(angle,margin), bake_maps(res,samples,ao,gpu), decompose(max_hulls,concavity,max_verts,per_part), physics(density,mass). Asserts: watertight, grounded, stable, self_intersections, within_intersections, contact_islands, floating_parts, panel_rms_deg, sym_err, tip_angle_deg, components, parts, tris, val_irr, sl_1k, zf_pct, quad_ratio, quad_ang_out, ic, hulls, concavity, uv_coverage, texel_cv, omega_p95_deg, mean_ao, mass, support_margin.","inputSchema":{"type":"object","properties":{"code":{"type":"string"},"load_path":{"type":"string","description":"Optional .glb/.obj/.stl to load first."},"strict":{"type":"boolean","default":true}},"required":["code"]}},{"name":"inspect","description":"Inspect mesh topology (WT, B, NM, C, parts, materials, quads, physics, audit, bbox, UV, maps, LODs, hulls).","inputSchema":{"type":"object","properties":{}}},{"name":"tx","description":"O(1) CoW state control: checkpoint, rollback, undo, reset.","inputSchema":{"type":"object","properties":{"action":{"type":"string","enum":["checkpoint","rollback","undo","reset"]},"tag":{"type":"string"}},"required":["action"]}},{"name":"export","description":"Export .glb (+quantize), .usdz, .usda, .obj, .stl, .tscn, .xml (MJCF), .urdf, .svg, studio/zebra/normal/ao/orm/albedo .png.","inputSchema":{"type":"object","properties":{"path":{"type":"string"},"include_hulls":{"type":"boolean","default":true},"quantize":{"type":"boolean","default":false},"map":{"type":"string","enum":["studio","zebra","normal","ao","orm","albedo"]}},"required":["path"]}}]}"#;

fn main() {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut session = Session::new();

    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(req) = parse_json(trimmed) else {
            continue;
        };
        let Some(id) = req.get("id") else { continue };
        let id_str = json_encode(id);
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");

        let resp = match method {
            "initialize" => format!(
                r#"{{"jsonrpc":"2.0","id":{id_str},"result":{{"protocolVersion":"2024-11-05","capabilities":{{"tools":{{}}}},"serverInfo":{{"name":"hullyeah-mcp","version":"0.4.0"}}}}}}"#
            ),
            "tools/list" => {
                format!(r#"{{"jsonrpc":"2.0","id":{id_str},"result":{TOOLS_LIST_JSON}}}"#)
            }
            "tools/call" => {
                let params = req.get("params");
                let name = params
                    .and_then(|p| p.get("name"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let args = params.and_then(|p| p.get("arguments"));
                let (text, is_err) = handle_tool(&mut session, name, args);
                format!(
                    r#"{{"jsonrpc":"2.0","id":{id_str},"result":{{"content":[{{"type":"text","text":{}}}],"isError":{is_err}}}}}"#,
                    json_escape(&text)
                )
            }
            _ => format!(
                r#"{{"jsonrpc":"2.0","id":{id_str},"error":{{"code":-32601,"message":"method not found"}}}}"#
            ),
        };
        let _ = writeln!(stdout, "{resp}");
        let _ = stdout.flush();
    }
}

fn handle_tool(session: &mut Session, name: &str, args: Option<&JsonVal>) -> (String, bool) {
    match name {
        "eval" => {
            if let Some(lp) = args
                .and_then(|a| a.get("load_path"))
                .and_then(|v| v.as_str())
            {
                let bytes = match fs::read(lp) {
                    Ok(b) => b,
                    Err(e) => return (format!("failed to read '{lp}': {e}"), true),
                };
                let ext = lp.rsplit('.').next().unwrap_or("");
                let mname = lp
                    .rsplit('/')
                    .next()
                    .unwrap_or("asset")
                    .split('.')
                    .next()
                    .unwrap_or("asset");
                if let Err(e) = session.load_bytes(mname, ext, &bytes) {
                    return (format!("load_path failed: {e}"), true);
                }
            }
            let code = args
                .and_then(|a| a.get("code"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let strict = args
                .and_then(|a| a.get("strict"))
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let out = session.eval(code, strict);
            (out.summary, !out.ok && strict)
        }
        "inspect" => (session.inspect(), false),
        "tx" => {
            let action = args
                .and_then(|a| a.get("action"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let tag = args
                .and_then(|a| a.get("tag"))
                .and_then(|v| v.as_str())
                .unwrap_or("default");
            match action {
                "checkpoint" => {
                    session.checkpoint(tag);
                    (format!("checkpoint '{tag}' saved"), false)
                }
                "rollback" => match session.rollback(tag) {
                    Ok(()) => (format!("rolled back to '{tag}'"), false),
                    Err(e) => (e, true),
                },
                "undo" => match session.undo() {
                    Ok(()) => ("undid last op".into(), false),
                    Err(e) => (e, true),
                },
                "reset" => {
                    session.reset();
                    ("asset reset".into(), false)
                }
                _ => (format!("unknown tx action '{action}'"), true),
            }
        }
        "export" => {
            let Some(path) = args.and_then(|a| a.get("path")).and_then(|v| v.as_str()) else {
                return ("missing 'path'".into(), true);
            };
            let hulls = args
                .and_then(|a| a.get("include_hulls"))
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let quantize = args
                .and_then(|a| a.get("quantize"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let lower = path.to_ascii_lowercase();
            let res: Result<usize, String> = if lower.ends_with(".glb") {
                let b = export_glb_with_options(&session.asset, hulls, quantize);
                let n = b.len();
                fs::write(path, b).map(|_| n).map_err(|e| e.to_string())
            } else if lower.ends_with(".usdz") {
                let b = export_usdz(&session.asset, 1.0);
                let n = b.len();
                fs::write(path, b).map(|_| n).map_err(|e| e.to_string())
            } else if lower.ends_with(".ply") {
                let s = export_ply(&session.asset);
                let n = s.len();
                fs::write(path, s).map(|_| n).map_err(|e| e.to_string())
            } else if lower.ends_with(".obj") {
                let s = export_obj(&session.asset);
                let n = s.len();
                fs::write(path, s).map(|_| n).map_err(|e| e.to_string())
            } else if lower.ends_with(".stl") {
                let b = export_stl_binary(&session.asset.mesh);
                let n = b.len();
                fs::write(path, b).map(|_| n).map_err(|e| e.to_string())
            } else if lower.ends_with(".usda") {
                let s = export_usda(&session.asset, 1.0);
                let n = s.len();
                fs::write(path, s).map(|_| n).map_err(|e| e.to_string())
            } else if lower.ends_with(".tscn") {
                let s = export_godot_tscn(&session.asset);
                let n = s.len();
                fs::write(path, s).map(|_| n).map_err(|e| e.to_string())
            } else if lower.ends_with(".xml") || lower.ends_with(".mjcf") {
                let s = export_mujoco_mjcf(&session.asset);
                let n = s.len();
                fs::write(path, s).map(|_| n).map_err(|e| e.to_string())
            } else if lower.ends_with(".urdf") {
                let s = export_urdf(&session.asset, "");
                let n = s.len();
                fs::write(path, s).map(|_| n).map_err(|e| e.to_string())
            } else if lower.ends_with(".svg") {
                let s = export_svg_sheet(&session.asset);
                let n = s.len();
                fs::write(path, s).map(|_| n).map_err(|e| e.to_string())
            } else if lower.ends_with(".png") {
                let map_kind = args
                    .and_then(|a| a.get("map"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("studio");
                let bytes_res = match map_kind {
                    "zebra" => Ok(export_zebra_png(&session.asset, 760, 560)),
                    "normal" => export_normal_png(&session.asset),
                    "ao" => export_ao_png(&session.asset),
                    "orm" => export_orm_png(&session.asset),
                    "albedo" => export_albedo_png(&session.asset),
                    _ if lower.ends_with("_zebra.png") || lower.ends_with("zebra.png") => {
                        Ok(export_zebra_png(&session.asset, 760, 560))
                    }
                    _ if lower.ends_with("_normal.png") || lower.ends_with("normal.png") => {
                        export_normal_png(&session.asset)
                    }
                    _ if lower.ends_with("_ao.png") || lower.ends_with("ao.png") => {
                        export_ao_png(&session.asset)
                    }
                    _ if lower.ends_with("_orm.png") || lower.ends_with("orm.png") => {
                        export_orm_png(&session.asset)
                    }
                    _ if lower.ends_with("_albedo.png") || lower.ends_with("albedo.png") => {
                        export_albedo_png(&session.asset)
                    }
                    _ => Ok(export_studio_png(&session.asset, 760, 560)),
                };
                bytes_res.and_then(|b| {
                    let n = b.len();
                    fs::write(path, b).map(|_| n).map_err(|e| e.to_string())
                })
            } else {
                Err(
                    "unsupported extension (use .glb, .obj, .stl, .usda, .tscn, .svg, or .png)"
                        .into(),
                )
            };
            match res {
                Ok(n) => (format!("exported {path} ({n} bytes)"), false),
                Err(e) => (format!("export failed: {e}"), true),
            }
        }
        other => (format!("unknown tool '{other}'"), true),
    }
}

#[derive(Debug, Clone)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}
impl JsonVal {
    fn get(&self, k: &str) -> Option<&JsonVal> {
        match self {
            JsonVal::Obj(m) => m.get(k),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_bool(&self) -> Option<bool> {
        match self {
            JsonVal::Bool(b) => Some(*b),
            _ => None,
        }
    }
}
fn parse_json(s: &str) -> Result<JsonVal, String> {
    let mut i = 0;
    parse_val(s.as_bytes(), &mut i, 0)
}
fn skip_ws(b: &[u8], i: &mut usize) {
    while *i < b.len() && b[*i].is_ascii_whitespace() {
        *i += 1;
    }
}
fn parse_val(b: &[u8], i: &mut usize, depth: usize) -> Result<JsonVal, String> {
    if depth > 64 {
        return Err("depth".into());
    }
    skip_ws(b, i);
    if *i >= b.len() {
        return Err("eof".into());
    }
    match b[*i] {
        b'{' => {
            *i += 1;
            let mut m = BTreeMap::new();
            loop {
                skip_ws(b, i);
                if *i >= b.len() {
                    return Err("eof".into());
                }
                if b[*i] == b'}' {
                    *i += 1;
                    return Ok(JsonVal::Obj(m));
                }
                let k = parse_str(b, i)?;
                skip_ws(b, i);
                if *i < b.len() && b[*i] == b':' {
                    *i += 1;
                } else {
                    return Err("colon".into());
                }
                let v = parse_val(b, i, depth + 1)?;
                m.insert(k, v);
                skip_ws(b, i);
                if *i < b.len() && b[*i] == b',' {
                    *i += 1;
                }
            }
        }
        b'[' => {
            *i += 1;
            let mut a = Vec::new();
            loop {
                skip_ws(b, i);
                if *i >= b.len() {
                    return Err("eof".into());
                }
                if b[*i] == b']' {
                    *i += 1;
                    return Ok(JsonVal::Arr(a));
                }
                a.push(parse_val(b, i, depth + 1)?);
                skip_ws(b, i);
                if *i < b.len() && b[*i] == b',' {
                    *i += 1;
                }
            }
        }
        b'"' => Ok(JsonVal::Str(parse_str(b, i)?)),
        b't' if b[*i..].starts_with(b"true") => {
            *i += 4;
            Ok(JsonVal::Bool(true))
        }
        b'f' if b[*i..].starts_with(b"false") => {
            *i += 5;
            Ok(JsonVal::Bool(false))
        }
        b'n' if b[*i..].starts_with(b"null") => {
            *i += 4;
            Ok(JsonVal::Null)
        }
        _ => {
            let st = *i;
            while *i < b.len() && matches!(b[*i], b'-' | b'+' | b'0'..=b'9' | b'.' | b'e' | b'E') {
                *i += 1;
            }
            if *i == st {
                return Err("tok".into());
            }
            let n = std::str::from_utf8(&b[st..*i])
                .unwrap_or("0")
                .parse()
                .map_err(|_| "num")?;
            Ok(JsonVal::Num(n))
        }
    }
}
fn parse_str(b: &[u8], i: &mut usize) -> Result<String, String> {
    if *i >= b.len() || b[*i] != b'"' {
        return Err("str".into());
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
            let e = b[*i];
            *i += 1;
            match e {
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
                _ => out.push(e as char),
            }
        } else {
            out.push(c as char);
        }
    }
    Err("unterm".into())
}
fn json_escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(o, "\\u{:04x}", c as u32);
            }
            _ => o.push(c),
        }
    }
    o.push('"');
    o
}
fn json_encode(v: &JsonVal) -> String {
    match v {
        JsonVal::Null => "null".into(),
        JsonVal::Bool(b) => b.to_string(),
        JsonVal::Num(n) => {
            if (n - n.round()).abs() < 1e-9 {
                format!("{}", *n as i64)
            } else {
                format!("{n}")
            }
        }
        JsonVal::Str(s) => json_escape(s),
        JsonVal::Arr(a) => format!(
            "[{}]",
            a.iter().map(json_encode).collect::<Vec<_>>().join(",")
        ),
        JsonVal::Obj(m) => format!(
            "{{{}}}",
            m.iter()
                .map(|(k, v)| format!("{}:{}", json_escape(k), json_encode(v)))
                .collect::<Vec<_>>()
                .join(",")
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_json_parser_and_tx_roundtrip() {
        let parsed = parse_json(r#"{"code":"x = \"a\/b\"\u0021\n","strict":true}"#).unwrap();
        assert_eq!(
            parsed.get("code").and_then(|v| v.as_str()),
            Some("x = \"a/b\"!\n")
        );

        let mut sess = Session::new();
        let eval_args = parse_json(
            r#"{"code":"a = scan_fixture(\"rock\", subdiv=4) | weld() | fix_normals() | normalize(height=1.0)\nassert watertight","strict":true}"#
        ).unwrap();
        let (txt, err) = handle_tool(&mut sess, "eval", Some(&eval_args));
        assert!(!err, "eval failed: {txt}");
        assert!(txt.contains("WT=ok"));

        let ck = parse_json(r#"{"action":"checkpoint","tag":"v1"}"#).unwrap();
        assert!(!handle_tool(&mut sess, "tx", Some(&ck)).1);

        let dec = parse_json(r#"{"code":"| decimate(tris=60)","strict":true}"#).unwrap();
        assert!(!handle_tool(&mut sess, "eval", Some(&dec)).1);
        assert!(sess.asset.mesh.tris.len() <= 64);

        let rb = parse_json(r#"{"action":"rollback","tag":"v1"}"#).unwrap();
        assert!(!handle_tool(&mut sess, "tx", Some(&rb)).1);
        assert!(sess.asset.mesh.tris.len() > 100);

        // Undo restores the decimated state, reset clears
        let undo = parse_json(r#"{"action":"undo"}"#).unwrap();
        assert!(!handle_tool(&mut sess, "tx", Some(&undo)).1);
        assert!(sess.asset.mesh.tris.len() <= 64);
    }
}
