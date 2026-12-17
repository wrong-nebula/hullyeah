import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, readFileSync, unlinkSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { evalPipe, exportAsset, getHullyeah, loadHullyeah } from "../lib/index.mjs";

const script = `
statue = scan_fixture("statue", subdiv=6, noise=0.006, holes=4, floaters=5, flip=0.2, scale=100)
  | weld(eps=1e-4)
  | repair_non_manifold()
  | keep_largest(1)
  | fix_normals()
  | fill_holes(max_edges=64)
  | rotate(x=0, y=0, z=15)
  | normalize(height=1.8, center=true, ground=true)
  | decimate(tris=300)
  | lod(0.5, 0.25)
  | uv_pack(angle=45, margin=0.01)
  | bake_maps(res=128, samples=16, ao="sdf")
  | decompose(max_hulls=6, concavity=0.10, max_verts=32)
  | physics(density=2700)

assert watertight
assert grounded
assert mass > 100
assert components == 1
assert tris <= 320
assert hulls <= 6
assert uv_coverage >= 0.45
assert mean_ao >= 0.20
`;

const engine = await getHullyeah();
assert.ok(engine.spec(false).includes("Hullyeah-Pipe v0.4"));
assert.ok(engine.spec(true).includes("root"));

const res = await evalPipe(script, { strict: true });
assert.equal(res.ok, true, `WASM eval failed:\n${res.text}`);
assert.ok(res.text.includes("WT=ok"));
assert.ok(res.text.includes("bake:"));

const glbBytes = await exportAsset(script, "glb");
assert.equal(new TextDecoder().decode(glbBytes.slice(0, 4)), "glTF");
assert.ok(new TextDecoder().decode(glbBytes).includes("_LOD1"), "WASM GLB must include LOD1");

const glbQBytes = await exportAsset(script, "glb_q");
assert.equal(new TextDecoder().decode(glbQBytes.slice(0, 4)), "glTF");
assert.ok(new TextDecoder().decode(glbQBytes).includes("KHR_mesh_quantization"), "WASM quantized GLB must declare KHR_mesh_quantization");
assert.ok(glbQBytes.length < glbBytes.length, "WASM quantized GLB must be smaller than unquantized GLB");

const usdzBytes = await exportAsset(script, "usdz");
assert.deepEqual([...usdzBytes.slice(0, 4)], [0x50, 0x4b, 0x03, 0x04], "WASM USDZ must start with ZIP header");
assert.ok(new TextDecoder().decode(usdzBytes).includes("asset.usda"), "WASM USDZ must contain asset.usda");

const normalBytes = await exportAsset(script, "normal_png");
assert.deepEqual([...normalBytes.slice(0, 8)], [137, 80, 78, 71, 13, 10, 26, 10]);

const aoBytes = await exportAsset(script, "ao_png");
assert.deepEqual([...aoBytes.slice(0, 8)], [137, 80, 78, 71, 13, 10, 26, 10]);

const usdaBytes = await exportAsset(script, "usda");
const usdaText = new TextDecoder().decode(usdaBytes);
assert.ok(usdaText.includes("PhysicsMeshCollisionAPI"));
assert.ok(usdaText.includes("PhysicsMassAPI"));
assert.ok(usdaText.includes('def Mesh "LOD1"'));

const tscnBytes = await exportAsset(script, "tscn");
assert.ok(new TextDecoder().decode(tscnBytes).includes("ConvexPolygonShape3D"));

const mjcfBytes = await exportAsset(script, "mjcf");
const mjcfText = new TextDecoder().decode(mjcfBytes);
assert.ok(mjcfText.includes("<mujoco ") && mjcfText.includes("fullinertia="));

const urdfBytes = await exportAsset(script, "urdf");
const urdfText = new TextDecoder().decode(urdfBytes);
assert.ok(urdfText.includes("<robot ") && urdfText.includes("<inertia ixx="));

const svgBytes = await exportAsset(script, "svg");
assert.ok(new TextDecoder().decode(svgBytes).startsWith("<svg"));

const pngBytes = await exportAsset(script, "png");
assert.deepEqual([...pngBytes.slice(0, 8)], [137, 80, 78, 71, 13, 10, 26, 10]);
assert.ok(pngBytes.length < 300_000, `Compressed studio PNG expected <300KB, got ${pngBytes.length}B`);

// Test WASM quadrify() + native quad OBJ/USDA export
const quadScript = `
box = scan_fixture("crate", subdiv=4)
  | weld(eps=1e-4)
  | fix_normals()
  | normalize(height=1.0)
  | uv_pack(angle=45, margin=0.01)
  | quadrify(angle=30)
assert watertight
assert quad_ratio >= 0.99
assert quad_ang_out <= 0.1
`;
const qRes = await evalPipe(quadScript, { strict: true });
assert.equal(qRes.ok, true, `WASM quadrify failed:\n${qRes.text}`);
assert.ok(qRes.text.includes("quads: count="), `Expected quads telemetry:\n${qRes.text}`);
const qObj = new TextDecoder().decode(await exportAsset(quadScript, "obj"));
assert.ok(qObj.split("\n").some((l) => l.startsWith("f ") && l.split(/\s+/).length === 5), "OBJ must emit native 4-vertex quads");
const qUsda = new TextDecoder().decode(await exportAsset(quadScript, "usda"));
assert.ok(qUsda.includes("int[] faceVertexCounts = [4, 4,"), "USDA must emit native quad faceVertexCounts");

// Test WASM K/R/U local_remesh()
const localScript = `
s = scan_fixture("statue", subdiv=6, holes=3, floaters=2)
  | weld(eps=1e-4)
  | keep_largest(1)
  | fix_normals()
  | normalize(height=1.8)
  | local_remesh(select="holes", rings=1, iters=3)
assert watertight
assert ic == 100
assert protected_faces > 150
`;
const lRes = await evalPipe(localScript, { strict: true });
assert.equal(lRes.ok, true, `WASM local_remesh failed:\n${lRes.text}`);
assert.ok(lRes.text.includes("local: K=") && lRes.text.includes("IC=100.0%"), `Expected local K/R/U telemetry:\n${lRes.text}`);

// Test WASM shrinkage-compensated Loop subdivide()
const subRes = await evalPipe(
  's = scan_fixture("statue", subdiv=4) | weld() | fix_normals() | normalize(height=1.8) | subdivide(levels=2, compensate=true) | assert(watertight)',
  { strict: true }
);
assert.equal(subRes.ok, true, `WASM subdivide failed:\n${subRes.text}`);
assert.ok(subRes.text.includes("WT=ok"));

// Test WASM fair() + stabilize() + audit() + zebra_png lens
const formScript = `
f = scan_fixture("statue", subdiv=5, noise=0.01, holes=2, floaters=2)
  | weld(eps=1e-4)
  | keep_largest(1)
  | fix_normals()
  | fill_holes()
  | normalize(height=1.8, center=true, ground=true)
  | flatten_base(tol=0.06)
  | fair(iters=3, tau=0.0025, restore=0.35)
  | stabilize()
  | audit()
assert watertight
assert grounded
assert stable
assert contact_islands == 1
assert floating_parts == 0
assert within_intersections == 0
`;
const fRes = await evalPipe(formScript, { strict: true });
assert.equal(fRes.ok, true, `WASM fair/stabilize/audit failed:\n${fRes.text}`);
assert.ok(fRes.text.includes("fair: iters=") && fRes.text.includes("stabilize: margin=") && fRes.text.includes("audit: islands=1"));
const zebraBytes = await exportAsset(formScript, "zebra_png");
assert.deepEqual([...zebraBytes.slice(0, 8)], [137, 80, 78, 71, 13, 10, 26, 10]);

// Test WASM binary GLB ingestion round-trip & O(1) tx checkpoint/rollback/undo!
const s = engine.createSession();
const loaded = s.loadMesh("reloaded", "glb", glbBytes);
assert.equal(loaded.ok, true, `WASM loadMesh(.glb) failed: ${loaded.text}`);

const tmpGlb = resolve("tmp_inpipe_load.glb");
writeFileSync(tmpGlb, glbBytes);
try {
  const inPipe = await evalPipe(
    `reloaded = load(${JSON.stringify(tmpGlb)})
  | weld(eps=1e-4)
  | fix_normals()
assert watertight
`,
    { strict: true }
  );
  assert.equal(inPipe.ok, true, `in-pipe WASM load() failed:\n${inPipe.text}`);
  assert.ok(inPipe.text.includes("WT=ok"), inPipe.text);
} finally {
  try { unlinkSync(tmpGlb); } catch { /* ignore */ }
}

assert.equal(s.tx("checkpoint", "snap1").ok, true);
const rDec = s.eval("| decimate(tris=80)", { strict: true });
assert.equal(rDec.ok, true);
assert.equal(s.tx("rollback", "snap1").ok, true);
assert.equal(s.tx("undo").ok, true);
assert.equal(s.tx("reset").ok, true);
s.free();

// Verify strict rollback on impossible contract still returns candidate diagnostics
const bad = await evalPipe(`${script}\nassert tris <= 10\n`, { strict: true });
assert.equal(bad.ok, false, "WASM strict mode must reject failed contract");
assert.ok(bad.text.includes("ROLLBACK") && bad.text.includes("WT=ok"), `Rollback should include candidate diagnostics:\n${bad.text}`);

// MCP JSON-RPC protocol parity test across WASM MCP (and native MCP when release binary exists)
function runMcpScript(cmd, args) {
  const msgs = [
    { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
    { jsonrpc: "2.0", id: 2, method: "tools/list", params: {} },
    {
      jsonrpc: "2.0",
      id: 3,
      method: "tools/call",
      params: { name: "eval", arguments: { code: 'a = scan_fixture("rock", subdiv=4) | weld() | fix_normals() | normalize(height=1.0)\nassert watertight', strict: true } },
    },
    { jsonrpc: "2.0", id: 4, method: "tools/call", params: { name: "tx", arguments: { action: "checkpoint", tag: "t1" } } },
    { jsonrpc: "2.0", id: 5, method: "tools/call", params: { name: "eval", arguments: { code: "| decimate(tris=60)", strict: true } } },
    { jsonrpc: "2.0", id: 6, method: "tools/call", params: { name: "tx", arguments: { action: "rollback", tag: "t1" } } },
    { jsonrpc: "2.0", id: 7, method: "tools/call", params: { name: "inspect", arguments: {} } },
  ];
  const proc = spawnSync(cmd, args, {
    input: msgs.map((m) => JSON.stringify(m)).join("\n") + "\n",
    encoding: "utf8",
    timeout: 15000,
  });
  assert.equal(proc.status, 0, `${cmd} failed: ${proc.stderr}`);
  return proc.stdout.trim().split("\n").map((l) => JSON.parse(l));
}

{
  const wasmPath = fileURLToPath(new URL("../wasm/hullyeah.wasm", import.meta.url));
  const wasmBytes = readFileSync(wasmPath);
  assert.throws(
    () => new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), {}),
    /import/i,
    "raw wasm must not instantiate with empty imports (host FS is required)"
  );
  const noFs = await loadHullyeah(wasmBytes);
  const noFsSess = noFs.createSession();
  const rockNoFs = noFsSess.eval(
    'a = scan_fixture("rock", subdiv=4) | weld() | fix_normals() | normalize(height=1.0)\nassert watertight\n',
    { strict: true }
  );
  assert.equal(rockNoFs.ok, true, `stubs must still eval scan_fixture:\n${rockNoFs.text}`);
  const loadNoFs = noFsSess.eval('x = load("missing.glb")\n', { strict: true });
  assert.equal(loadNoFs.ok, false, "in-pipe load() without readFile must fail");
  noFsSess.free();
}

const wasmMcpRes = runMcpScript(process.execPath, [resolve("bin/hullyeah-mcp.mjs")]);
const wasmTools = wasmMcpRes[1].result.tools.map((t) => t.name);
assert.deepEqual(wasmTools, ["eval", "inspect", "tx", "export"], "WASM MCP must expose all 4 tools");
assert.equal(wasmMcpRes[2].result.isError, false);
assert.equal(wasmMcpRes[3].result.isError, false);
assert.equal(wasmMcpRes[5].result.isError, false);
assert.ok(wasmMcpRes[6].result.content[0].text.includes("WT=ok"));

const nativeMcpBin = resolve("target/release/hullyeah-mcp");
let parityNote = "wasm-mcp verified";
if (existsSync(nativeMcpBin)) {
  const natRes = runMcpScript(nativeMcpBin, []);
  const natTools = natRes[1].result.tools.map((t) => t.name);
  assert.deepEqual(natTools, wasmTools, "Native and WASM MCP tool lists must match identically");
  assert.deepEqual(
    natRes[1].result.tools.map((t) => Object.keys(t.inputSchema.properties || {}).sort()),
    wasmMcpRes[1].result.tools.map((t) => Object.keys(t.inputSchema.properties || {}).sort()),
    "Native and WASM MCP tool argument schemas must match identically"
  );
  parityNote = "native + wasm MCP 100% parity verified";
}

console.log(
  `PASS: hullyeah-3d v0.4 WASM + MCP suite (.glb=${glbBytes.length}B, .glb_q=${glbQBytes.length}B, .usdz=${usdzBytes.length}B, .usda=${usdaBytes.length}B, .tscn=${tscnBytes.length}B, .svg=${svgBytes.length}B, .png=${pngBytes.length}B, ${parityNote})`
);
