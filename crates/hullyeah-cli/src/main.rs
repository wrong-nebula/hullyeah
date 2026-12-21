use hullyeah_core::io::{
    export_albedo_png, export_ao_png, export_glb_with_options, export_godot_tscn,
    export_mujoco_mjcf, export_normal_png, export_obj, export_orm_png, export_ply,
    export_stl_binary, export_studio_png, export_svg_sheet, export_urdf, export_usda, export_usdz,
    export_zebra_png,
};
use hullyeah_core::mesh::AssetState;
use hullyeah_lang::{gbnf_grammar, scale_asset_uniform, spec_text, unit_to_meters, Session};
use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::process;
use std::sync::Arc;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_usage();
        return;
    }

    match args[0].as_str() {
        "version" | "--version" | "-V" => {
            println!("hullyeah {VERSION}");
        }
        "spec" => {
            if args.iter().any(|a| a == "--gbnf") {
                print!("{}", gbnf_grammar());
            } else {
                print!("{}", spec_text());
            }
        }
        "inspect" => run_inspect(&args[1..]),
        "eval" => run_eval(&args[1..]),
        "batch" => run_batch(&args[1..]),
        other => {
            eprintln!("unknown subcommand '{other}'");
            print_usage();
            process::exit(2);
        }
    }
}

fn require_arg(args: &[String], i: &mut usize, flag: &str) -> String {
    *i += 1;
    match args.get(*i) {
        Some(v) => v.clone(),
        None => {
            eprintln!("flag '{flag}' requires a value");
            process::exit(2);
        }
    }
}

fn run_inspect(args: &[String]) {
    let mut json_mode = false;
    let mut in_fmt: Option<String> = None;
    let mut unit_scale = 1.0_f64;
    let mut target: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json_mode = true,
            "--in-fmt" | "--fmt" => in_fmt = Some(require_arg(args, &mut i, "--in-fmt")),
            "--unit" => {
                let u = require_arg(args, &mut i, "--unit");
                unit_scale = unit_to_meters(&u).unwrap_or_else(|e| {
                    eprintln!("invalid --unit: {e}");
                    process::exit(2);
                });
            }
            "-" => target = Some("-".to_string()),
            other if !other.starts_with('-') => target = Some(other.to_string()),
            other => {
                eprintln!("unknown flag for inspect: {other}");
                process::exit(2);
            }
        }
        i += 1;
    }

    let path = target.unwrap_or_else(|| "-".to_string());
    let (name, ext, bytes) = read_mesh_input(&path, in_fmt.as_deref());

    let mut s = Session::new();
    if let Err(e) = s.load_bytes(&name, &ext, &bytes) {
        eprintln!("inspect failed: {e}");
        process::exit(1);
    }
    if (unit_scale - 1.0).abs() > 1e-12 {
        let mut work = (*s.asset).clone();
        scale_asset_uniform(&mut work, unit_scale);
        s.asset = Arc::new(work);
    }
    if json_mode {
        print!("{}", s.inspect_json());
    } else {
        print!("{}", s.inspect());
    }
}

fn run_eval(args: &[String]) {
    let mut strict = true;
    let mut json_mode = false;
    let mut quiet = false;
    let mut ue_cm = false;
    let mut include_hulls = true;
    let mut quantize = false;

    let mut in_path: Option<String> = None;
    let mut in_fmt: Option<String> = None;
    let mut in_unit_scale = 1.0_f64;
    let mut out_unit_scale = 1.0_f64;
    let mut out_fmt_override: Option<String> = None;

    let mut inline_chunks: Vec<String> = Vec::new();
    let mut script_path: Option<String> = None;

    // List of (format_tag, destination_path_or_dash)
    let mut outputs: Vec<(String, String)> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--strict" => strict = true,
            "--no-strict" => strict = false,
            "--json" => json_mode = true,
            "-q" | "--quiet" => quiet = true,
            "--ue" => ue_cm = true,
            "--no-hulls" => include_hulls = false,
            "--quantize" | "-Q" => quantize = true,
            "--in" | "-i" => in_path = Some(require_arg(args, &mut i, "--in")),
            "--in-fmt" => in_fmt = Some(require_arg(args, &mut i, "--in-fmt")),
            "--unit" | "--in-unit" => {
                let u = require_arg(args, &mut i, "--unit");
                in_unit_scale = unit_to_meters(&u).unwrap_or_else(|e| {
                    eprintln!("invalid --unit: {e}");
                    process::exit(2);
                });
            }
            "--out-unit" => {
                let u = require_arg(args, &mut i, "--out-unit");
                let m = unit_to_meters(&u).unwrap_or_else(|e| {
                    eprintln!("invalid --out-unit: {e}");
                    process::exit(2);
                });
                out_unit_scale = 1.0 / m; // meters -> target output CAD unit (e.g. mm => *1000)
            }
            "--out-fmt" => out_fmt_override = Some(require_arg(args, &mut i, "--out-fmt")),
            "-e" | "--exec" | "--pipe" => {
                inline_chunks.push(require_arg(args, &mut i, "-e"));
            }
            "--out" => {
                let p = require_arg(args, &mut i, "--out");
                outputs.push(("auto".to_string(), p));
            }
            "--glb" => outputs.push(("glb".to_string(), require_arg(args, &mut i, "--glb"))),
            "--ply" => outputs.push(("ply".to_string(), require_arg(args, &mut i, "--ply"))),
            "--obj" => outputs.push(("obj".to_string(), require_arg(args, &mut i, "--obj"))),
            "--stl" => outputs.push(("stl".to_string(), require_arg(args, &mut i, "--stl"))),
            "--usda" => outputs.push(("usda".to_string(), require_arg(args, &mut i, "--usda"))),
            "--usdz" => outputs.push(("usdz".to_string(), require_arg(args, &mut i, "--usdz"))),
            "--tscn" => outputs.push(("tscn".to_string(), require_arg(args, &mut i, "--tscn"))),
            "--mjcf" | "--xml" => {
                outputs.push(("mjcf".to_string(), require_arg(args, &mut i, "--mjcf")))
            }
            "--urdf" => outputs.push(("urdf".to_string(), require_arg(args, &mut i, "--urdf"))),
            "--render" | "--png" => {
                outputs.push(("png".to_string(), require_arg(args, &mut i, "--png")))
            }
            "--zebra" => outputs.push((
                "zebra_png".to_string(),
                require_arg(args, &mut i, "--zebra"),
            )),
            "--draw" | "--svg" => {
                outputs.push(("svg".to_string(), require_arg(args, &mut i, "--svg")))
            }
            "--normal-map" => outputs.push((
                "normal_png".to_string(),
                require_arg(args, &mut i, "--normal-map"),
            )),
            "--ao-map" => {
                outputs.push(("ao_png".to_string(), require_arg(args, &mut i, "--ao-map")))
            }
            "--albedo-map" => outputs.push((
                "albedo_png".to_string(),
                require_arg(args, &mut i, "--albedo-map"),
            )),
            "--orm-map" => outputs.push((
                "orm_png".to_string(),
                require_arg(args, &mut i, "--orm-map"),
            )),
            "-" => script_path = Some("-".to_string()),
            other if !other.starts_with('-') => script_path = Some(other.to_string()),
            other => {
                eprintln!("unknown flag: {other}");
                process::exit(2);
            }
        }
        i += 1;
    }

    // Prevent stdin collision between `--in -` and reading script from stdin
    if in_path.as_deref() == Some("-") && script_path.as_deref() == Some("-") {
        eprintln!("cannot read both input mesh (--in -) and script (-) from stdin; pass script with -e '...' or a file path");
        process::exit(2);
    }

    let mut session = Session::new();

    // 1) Optional pre-loaded mesh from `--in <path|->`
    if let Some(ref ip) = in_path {
        let (name, ext, bytes) = read_mesh_input(ip, in_fmt.as_deref());
        if let Err(e) = session.load_bytes(&name, &ext, &bytes) {
            eprintln!("failed to load input mesh '{ip}': {e}");
            process::exit(1);
        }
        if (in_unit_scale - 1.0).abs() > 1e-12 {
            let mut work = (*session.asset).clone();
            scale_asset_uniform(&mut work, in_unit_scale);
            session.asset = Arc::new(work);
        }
    }

    // 2) Assemble Hullyeah-Pipe script from `-e`, script file, or stdin (when `--in -` is not consuming stdin)
    let script = if !inline_chunks.is_empty() {
        let mut s = inline_chunks.join("\n");
        if let Some(ref sp) = script_path {
            if sp != "-" {
                let file_src = fs::read_to_string(sp).unwrap_or_else(|e| {
                    eprintln!("failed to read '{sp}': {e}");
                    process::exit(1);
                });
                s = format!("{file_src}\n{s}");
            }
        }
        s
    } else if let Some(ref sp) = script_path {
        if sp == "-" {
            read_stdin_string()
        } else {
            fs::read_to_string(sp).unwrap_or_else(|e| {
                eprintln!("failed to read '{sp}': {e}");
                process::exit(1);
            })
        }
    } else if in_path.as_deref() == Some("-") {
        // Streaming pass-through/convert (`forma ... | hullyeah eval --in - --out foo.stl`) with no ops
        String::new()
    } else {
        read_stdin_string()
    };

    // 3) Evaluate pipeline (or inspect pass-through when script is empty)
    let streams_stdout = outputs.iter().any(|(_, dest)| dest == "-");
    let outcome = session.eval(&script, strict);

    if !quiet {
        let msg = if json_mode {
            &outcome.json
        } else {
            &outcome.summary
        };
        if streams_stdout {
            eprint!("{msg}");
        } else {
            print!("{msg}");
        }
    }

    if !outcome.ok && strict {
        process::exit(if outcome.contract_failed { 3 } else { 1 });
    }

    // 4) Prepare export state (applying optional `--out-unit` conversion cleanly on a clone)
    let export_state: AssetState = if (out_unit_scale - 1.0).abs() > 1e-12 {
        let mut cloned = (*session.asset).clone();
        scale_asset_uniform(&mut cloned, out_unit_scale);
        cloned
    } else {
        (*session.asset).clone()
    };

    // 5) Write all requested outputs (supporting `-` for pure stdout streaming!)
    for (fmt_tag, dest) in outputs {
        let resolved_fmt = if fmt_tag == "auto" {
            if dest == "-" {
                out_fmt_override
                    .clone()
                    .unwrap_or_else(|| "glb".to_string())
                    .to_ascii_lowercase()
            } else {
                let ext = dest
                    .rsplit('.')
                    .next()
                    .unwrap_or("glb")
                    .to_ascii_lowercase();
                match ext.as_str() {
                    "glb" | "ply" | "obj" | "stl" | "usda" | "usdz" | "tscn" | "mjcf" | "xml"
                    | "urdf" | "svg" | "png" => ext,
                    _ => out_fmt_override
                        .clone()
                        .unwrap_or_else(|| "glb".to_string())
                        .to_ascii_lowercase(),
                }
            }
        } else {
            fmt_tag
        };

        let bytes = encode_export(&export_state, &resolved_fmt, include_hulls, ue_cm, quantize)
            .unwrap_or_else(|e| {
                eprintln!("export ({resolved_fmt}) failed: {e}");
                process::exit(1);
            });

        if dest == "-" {
            let stdout = io::stdout();
            let mut handle = stdout.lock();
            if let Err(e) = handle.write_all(&bytes).and_then(|_| handle.flush()) {
                eprintln!("failed to write stdout stream: {e}");
                process::exit(1);
            }
        } else if let Err(e) = fs::write(&dest, bytes) {
            eprintln!("failed to write '{dest}': {e}");
            process::exit(1);
        }
    }
}

fn read_mesh_input(path: &str, fmt_override: Option<&str>) -> (String, String, Vec<u8>) {
    if path == "-" {
        let mut bytes = Vec::new();
        if let Err(e) = io::stdin().read_to_end(&mut bytes) {
            eprintln!("failed to read mesh from stdin: {e}");
            process::exit(1);
        }
        let ext = fmt_override.unwrap_or("auto").to_string();
        ("stdin".to_string(), ext, bytes)
    } else {
        let bytes = fs::read(path).unwrap_or_else(|e| {
            eprintln!("failed to read '{path}': {e}");
            process::exit(1);
        });
        let ext = fmt_override
            .map(|s| s.to_string())
            .unwrap_or_else(|| path.rsplit('.').next().unwrap_or("auto").to_string());
        let name = path
            .rsplit('/')
            .next()
            .unwrap_or("mesh")
            .split('.')
            .next()
            .unwrap_or("mesh")
            .to_string();
        (name, ext, bytes)
    }
}

fn read_stdin_string() -> String {
    let mut buf = String::new();
    if let Err(e) = io::stdin().read_to_string(&mut buf) {
        eprintln!("failed to read script from stdin: {e}");
        process::exit(1);
    }
    buf
}

fn encode_export(
    asset: &AssetState,
    fmt: &str,
    include_hulls: bool,
    ue_cm: bool,
    quantize: bool,
) -> Result<Vec<u8>, String> {
    match fmt {
        "glb" => Ok(export_glb_with_options(asset, include_hulls, quantize)),
        "glb_q" | "glb-q" => Ok(export_glb_with_options(asset, include_hulls, true)),
        "ply" => Ok(export_ply(asset).into_bytes()),
        "obj" => Ok(export_obj(asset).into_bytes()),
        "stl" => Ok(export_stl_binary(&asset.mesh)),
        "usda" => Ok(export_usda(asset, if ue_cm { 0.01 } else { 1.0 }).into_bytes()),
        "usda_ue" => Ok(export_usda(asset, 0.01).into_bytes()),
        "usdz" => Ok(export_usdz(asset, if ue_cm { 0.01 } else { 1.0 })),
        "usdz_ue" => Ok(export_usdz(asset, 0.01)),
        "tscn" => Ok(export_godot_tscn(asset).into_bytes()),
        "mjcf" | "xml" => Ok(export_mujoco_mjcf(asset).into_bytes()),
        "urdf" => Ok(export_urdf(asset, "").into_bytes()),
        "svg" => Ok(export_svg_sheet(asset).into_bytes()),
        "png" | "studio" => Ok(export_studio_png(asset, 760, 560)),
        "zebra_png" | "zebra" => Ok(export_zebra_png(asset, 760, 560)),
        "normal_png" => export_normal_png(asset),
        "ao_png" => export_ao_png(asset),
        "albedo_png" => export_albedo_png(asset),
        "orm_png" => export_orm_png(asset),
        other => Err(format!("unsupported export format '{other}'")),
    }
}

fn run_batch(args: &[String]) {
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Instant;

    let mut strict = true;
    let mut quiet = false;
    let mut ue_cm = false;
    let mut include_hulls = true;
    let mut quantize = false;
    let mut out_dir: Option<String> = None;
    let mut out_fmt = "glb".to_string();
    let mut jobs: usize = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let mut inline_chunks: Vec<String> = Vec::new();
    let mut files: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--strict" => strict = true,
            "--no-strict" => strict = false,
            "-q" | "--quiet" => quiet = true,
            "--ue" => ue_cm = true,
            "--no-hulls" => include_hulls = false,
            "--quantize" | "-Q" => quantize = true,
            "--out-dir" | "-o" => out_dir = Some(require_arg(args, &mut i, "--out-dir")),
            "--out-fmt" | "--fmt" => {
                out_fmt = require_arg(args, &mut i, "--out-fmt").to_ascii_lowercase()
            }
            "--jobs" | "-j" => {
                let raw = require_arg(args, &mut i, "--jobs");
                jobs = raw.parse::<usize>().unwrap_or(0).clamp(1, 64);
            }
            "-e" | "--expr" => inline_chunks.push(require_arg(args, &mut i, "-e")),
            other if !other.starts_with('-') => files.push(other.to_string()),
            other => {
                eprintln!("unknown flag for batch: {other}");
                process::exit(2);
            }
        }
        i += 1;
    }

    if files.is_empty() {
        eprintln!("batch requires one or more input mesh files");
        process::exit(2);
    }
    if let Some(ref dir) = out_dir {
        if let Err(e) = fs::create_dir_all(dir) {
            eprintln!("failed creating --out-dir '{dir}': {e}");
            process::exit(1);
        }
    }
    let pipe_code = inline_chunks.join("\n");
    let t0 = Instant::now();
    let next_idx = AtomicUsize::new(0);
    let ok_cnt = AtomicUsize::new(0);
    let fail_cnt = AtomicUsize::new(0);
    let workers = jobs.min(files.len()).max(1);
    if workers > 1 {
        hullyeah_core::parallel::set_inner_parallel_disabled(true);
    }

    let errors: Vec<String> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            handles.push(s.spawn(|| {
                let mut local_errs = Vec::new();
                loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= files.len() {
                        break;
                    }
                    let path = &files[idx];
                    let bytes = match fs::read(path) {
                        Ok(b) => b,
                        Err(e) => {
                            fail_cnt.fetch_add(1, Ordering::Relaxed);
                            local_errs.push(format!("{path}: read failed: {e}"));
                            continue;
                        }
                    };
                    let stem = Path::new(path)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("asset");
                    let ext = Path::new(path)
                        .extension()
                        .and_then(|s| s.to_str())
                        .unwrap_or("glb")
                        .to_ascii_lowercase();
                    let mut sess = Session::new();
                    if let Err(e) = sess.load_bytes(stem, &ext, &bytes) {
                        fail_cnt.fetch_add(1, Ordering::Relaxed);
                        local_errs.push(format!("{path}: load failed: {e}"));
                        continue;
                    }
                    if !pipe_code.trim().is_empty() {
                        let rep = sess.eval(&pipe_code, strict);
                        if !rep.ok {
                            fail_cnt.fetch_add(1, Ordering::Relaxed);
                            let msg = rep.errors.join("; ");
                            local_errs.push(format!("{path}: {msg}"));
                            continue;
                        }
                    }
                    if let Some(ref dir) = out_dir {
                        match encode_export(&sess.asset, &out_fmt, include_hulls, ue_cm, quantize) {
                            Ok(out_bytes) => {
                                let out_ext = match out_fmt.as_str() {
                                    "studio" | "normal_png" | "ao_png" | "albedo_png"
                                    | "orm_png" | "zebra_png" | "zebra" => "png",
                                    "usda_ue" => "usda",
                                    "usdz_ue" => "usdz",
                                    "glb_q" | "glb-q" => "glb",
                                    "mjcf" => "xml",
                                    other => other,
                                };
                                let dest =
                                    Path::new(dir).join(format!("{stem}_{idx:04}.{out_ext}"));
                                if let Err(e) = fs::write(&dest, out_bytes) {
                                    fail_cnt.fetch_add(1, Ordering::Relaxed);
                                    local_errs.push(format!("{path}: write failed: {e}"));
                                    continue;
                                }
                            }
                            Err(e) => {
                                fail_cnt.fetch_add(1, Ordering::Relaxed);
                                local_errs.push(format!("{path}: export failed: {e}"));
                                continue;
                            }
                        }
                    }
                    ok_cnt.fetch_add(1, Ordering::Relaxed);
                }
                local_errs
            }));
        }
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let passed = ok_cnt.load(Ordering::Relaxed);
    let failed = fail_cnt.load(Ordering::Relaxed);
    let rate = (files.len() as f64) / (elapsed_ms / 1000.0).max(1e-6);
    if !quiet {
        println!(
            "BATCH [{elapsed_ms:.1}ms | {rate:.1} meshes/s | workers={workers}] ok={passed}/{} fail={failed}",
            files.len()
        );
    }
    for e in &errors {
        eprintln!("ERR {e}");
    }
    if failed > 0 {
        process::exit(3);
    }
}

fn print_usage() {
    println!(
        r#"hullyeah {VERSION} — pure-Rust headless 3D scan, CAD & robotics mesh conditioner

USAGE:
  hullyeah spec [--gbnf]
  hullyeah version | --version | -V
  hullyeah inspect [--unit m|cm|mm|um|in|ft] [--in-fmt glb|obj|stl] [--json] <file|->
  hullyeah eval [--in <file|->] [--in-fmt glb|obj|stl] [--unit m|cm|mm|um|in|ft] [--out-unit m|cm|mm|um|in|ft]
                [-e <pipe_code>] [--strict|--no-strict] [--json] [-q|--quiet] [exports...] [script.hull|-]
  hullyeah batch [--out-dir <dir>] [--out-fmt glb|obj|stl|usda|mjcf|urdf|png|zebra] [--jobs N]
                 [--strict|--no-strict] [-q|--quiet] -e <pipe_code> <files...>

STREAMING & EXPORTS (pass `-` as path to stream raw bytes to stdout; diagnostics route to stderr):
  --out <file|-> [--out-fmt <fmt>] Auto-detects format by extension (or --out-fmt / glb for `-`)
  --glb <file|-> [--quantize]      Export glTF 2.0 (multi-part + PBR/ORM + LODs + UCX_*; --quantize uses KHR_mesh_quantization)
  --obj <file|->                   Export Wavefront OBJ with UVs, groups & usemtl materials
  --stl <file|->                   Export binary STL
  --usda <file|-> [--ue]           Export OpenUSD with PhysicsMassAPI + UsdPreviewSurface + hulls
  --usdz <file|-> [--ue]           Export 64-byte-aligned USDZ bundle (USDA + embedded PBR PNGs + hulls)
  --tscn <file|->                  Export Godot 4 StaticBody3D + ConvexPolygonShape3D
  --mjcf / --xml <file|->          Export self-contained MuJoCo 3.x MJCF with exact inertia & hulls
  --urdf <file|->                  Export ROS / Gazebo / Isaac Lab URDF with exact inertia tensors
  --draw / --svg <file|->          Export UV atlas & telemetry SVG sheet
  --render / --png <file|->        Export zero-GPU 4-view warm studio clay PNG (Mesh|Hulls/Zebra|Front|UV)
  --zebra <file|->                 Export 4-view Class-A diagnostic PNG (Zebra Front/Rear|Contact AO|Curvature H)
  --normal-map / --ao-map / --orm-map / --albedo-map <file|->

EXIT CODES:
  0  Success
  1  Script, I/O, or export error
  2  Invalid CLI usage or flag
  3  Strict contract / assertion failed (auto-rolled back)"#
    );
}
