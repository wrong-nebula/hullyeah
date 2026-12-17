#!/usr/bin/env node
import { readFileSync, writeFileSync } from "node:fs";
import { getHullyeah } from "../lib/index.mjs";

const args = process.argv.slice(2);
const engine = await getHullyeah();

if (!args.length || args[0] === "-h" || args[0] === "--help") {
  console.log("hullyeah-3d v0.4.1 (WASM) — usage: hullyeah-3d spec [--gbnf] | inspect <mesh.glb|obj|stl> | eval [--strict|--no-strict] [--quantize] [--load mesh.glb] [--out file.glb] [--usdz file.usdz] [--obj file.obj] [--stl file.stl] [--usda file.usda] [--tscn file.tscn] [--draw file.svg] [--render file.png] [--zebra file.png] [--normal-map file.png] [--ao-map file.png] [--orm-map file.png] [--albedo-map file.png] [script.hull]");
  process.exit(0);
}

if (args[0] === "spec") {
  process.stdout.write(engine.spec(args.includes("--gbnf")));
  process.exit(0);
}

if (args[0] === "inspect") {
  const path = args[1];
  if (!path) process.exit(2);
  const s = engine.createSession();
  const ext = path.split(".").pop().toLowerCase();
  const name = path.split("/").pop().split(".")[0] || "mesh";
  const r = s.loadMesh(name, ext, readFileSync(path));
  process.stdout.write(r.text);
  s.free();
  process.exit(r.ok ? 0 : 1);
}

if (args[0] === "eval") {
  let strict = true;
  let quantize = false;
  let scriptPath = null;
  let loadPath = null;
  const outs = {};
  for (let i = 1; i < args.length; i++) {
    const a = args[i];
    if (a === "--strict") strict = true;
    else if (a === "--no-strict") strict = false;
    else if (a === "--quantize" || a === "-Q") quantize = true;
    else if (a === "--load") loadPath = args[++i];
    else if (a === "--out" || a === "--glb") outs.glb = args[++i];
    else if (a === "--usdz") outs.usdz = args[++i];
    else if (a === "--obj") outs.obj = args[++i];
    else if (a === "--stl") outs.stl = args[++i];
    else if (a === "--usda") outs.usda = args[++i];
    else if (a === "--tscn") outs.tscn = args[++i];
    else if (a === "--draw" || a === "--svg") outs.svg = args[++i];
    else if (a === "--render" || a === "--png") outs.png = args[++i];
    else if (a === "--zebra") outs.zebra_png = args[++i];
    else if (a === "--normal-map") outs.normal_png = args[++i];
    else if (a === "--ao-map") outs.ao_png = args[++i];
    else if (a === "--orm-map") outs.orm_png = args[++i];
    else if (a === "--albedo-map") outs.albedo_png = args[++i];
    else if (!a.startsWith("-")) scriptPath = a;
  }
  const code = scriptPath ? readFileSync(scriptPath, "utf8") : readFileSync(0, "utf8");
  const s = engine.createSession();
  if (loadPath) {
    const ext = loadPath.split(".").pop().toLowerCase();
    const name = loadPath.split("/").pop().split(".")[0] || "mesh";
    const lr = s.loadMesh(name, ext, readFileSync(loadPath));
    if (!lr.ok) { process.stderr.write(lr.text + "\n"); process.exit(1); }
  }
  const res = s.eval(code, { strict });
  process.stdout.write(res.text);
  if (!res.ok && strict) process.exit(1);
  for (const [fmt, path] of Object.entries(outs)) {
    const resolved = fmt === "glb" && quantize ? "glb_q" : fmt;
    writeFileSync(path, s.exportBytes(resolved));
  }
  s.free();
}
