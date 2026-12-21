#!/usr/bin/env node
import { createInterface } from "node:readline";
import { readFileSync, writeFileSync } from "node:fs";
import { getHullyeah } from "../lib/index.mjs";

const TOOLS = {
  tools: [
    {
      name: "eval",
      description:
        "Run Hullyeah-Pipe v0.4 (Z-up m; strict rolls back failed asserts). Sources: load(path), scan_fixture(statue|arch|chair|rock|crate). Pipe(|): weld(eps,preserve_parts), repair_non_manifold, keep_largest(n,preserve_parts), prune_small(min_ratio), fix_normals, fill_holes(max_edges), rotate(x,y,z), reorient(up), align_principal(up,mode), flatten_base(tol,depth), simplify_planar(angle,tol), normalize(height,center,ground), remesh(tris,iters), subdivide(levels,compensate,crease), local_remesh(select,rings,density), voxel_remesh(res,smooth,project), decimate(tris), quadrify(angle,preserve_uvs,retopo), fair(iters,tau,restore,crease), stabilize(strength,margin), audit(gap_tol,crease), lod(0.5,0.25), uv_pack(angle,margin), bake_maps(res,samples,ao,gpu), decompose(max_hulls,concavity,max_verts,per_part), physics(density,mass). Asserts: watertight, grounded, stable, self_intersections, within_intersections, contact_islands, floating_parts, panel_rms_deg, sym_err, tip_angle_deg, components, parts, tris, val_irr, sl_1k, zf_pct, quad_ratio, quad_ang_out, ic, hulls, concavity, uv_coverage, texel_cv, omega_p95_deg, mean_ao, mass, support_margin.",
      inputSchema: {
        type: "object",
        properties: {
          code: { type: "string" },
          load_path: { type: "string", description: "Optional .glb/.obj/.stl to load first." },
          strict: { type: "boolean", default: true },
        },
        required: ["code"],
      },
    },
    {
      name: "inspect",
      description:
        "Inspect mesh topology (WT, B, NM, C, parts, materials, quads, physics, audit, bbox, UV, maps, LODs, hulls).",
      inputSchema: { type: "object", properties: {} },
    },
    {
      name: "tx",
      description: "O(1) CoW state control: checkpoint, rollback, undo, reset.",
      inputSchema: {
        type: "object",
        properties: {
          action: { type: "string", enum: ["checkpoint", "rollback", "undo", "reset"] },
          tag: { type: "string" },
        },
        required: ["action"],
      },
    },
    {
      name: "export",
      description:
        "Export .glb (+quantize), .usdz, .usda, .obj, .stl, .tscn, .xml (MJCF), .urdf, .svg, studio/zebra/normal/ao/orm/albedo .png.",
      inputSchema: {
        type: "object",
        properties: {
          path: { type: "string" },
          include_hulls: { type: "boolean", default: true },
          quantize: { type: "boolean", default: false },
          map: { type: "string", enum: ["studio", "zebra", "normal", "ao", "orm", "albedo"] },
        },
        required: ["path"],
      },
    },
  ],
};

const engine = await getHullyeah();
const session = engine.createSession();
const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });

rl.on("line", (line) => {
  const t = line.trim();
  if (!t) return;
  let req;
  try { req = JSON.parse(t); } catch { return; }
  if (req.id === undefined) return;

  if (req.method === "initialize") {
    send({ jsonrpc: "2.0", id: req.id, result: { protocolVersion: "2024-11-05", capabilities: { tools: {} }, serverInfo: { name: "hullyeah-3d-mcp", version: "0.4.0" } } });
  } else if (req.method === "tools/list") {
    send({ jsonrpc: "2.0", id: req.id, result: TOOLS });
  } else if (req.method === "tools/call") {
    const { name, arguments: a = {} } = req.params || {};
    let text = "", isError = false;
    try {
      if (name === "eval") {
        if (a.load_path) {
          const ext = String(a.load_path).split(".").pop().toLowerCase();
          const mname = String(a.load_path).split("/").pop().split(".")[0] || "mesh";
          const lr = session.loadMesh(mname, ext, readFileSync(a.load_path));
          if (!lr.ok) throw new Error(lr.text);
        }
        const r = session.eval(a.code ?? "", { strict: a.strict ?? true });
        text = r.text; isError = !r.ok;
      } else if (name === "inspect") {
        text = session.inspect();
      } else if (name === "tx") {
        const r = session.tx(a.action ?? "", a.tag ?? "default");
        text = r.text; isError = !r.ok;
      } else if (name === "export") {
        const lower = String(a.path || "").toLowerCase();
        let fmt = lower.split(".").pop();
        if (fmt === "glb" && a.quantize) fmt = "glb_q";
        if (fmt === "png") {
          if (a.map === "zebra" || lower.endsWith("_zebra.png") || lower.endsWith("zebra.png")) fmt = "zebra_png";
          else if (a.map === "normal" || lower.endsWith("_normal.png") || lower.endsWith("normal.png")) fmt = "normal_png";
          else if (a.map === "ao" || lower.endsWith("_ao.png") || lower.endsWith("ao.png")) fmt = "ao_png";
          else if (a.map === "orm" || lower.endsWith("_orm.png") || lower.endsWith("orm.png")) fmt = "orm_png";
          else if (a.map === "albedo" || lower.endsWith("_albedo.png") || lower.endsWith("albedo.png")) fmt = "albedo_png";
        }
        const bytes = session.exportBytes(fmt, { includeHulls: a.include_hulls ?? true });
        writeFileSync(a.path, bytes);
        text = `exported ${a.path} (${bytes.length} bytes)`;
      } else {
        text = `unknown tool '${name}'`; isError = true;
      }
    } catch (e) {
      text = String(e.message || e); isError = true;
    }
    send({ jsonrpc: "2.0", id: req.id, result: { content: [{ type: "text", text }], isError } });
  } else {
    send({ jsonrpc: "2.0", id: req.id, error: { code: -32601, message: "method not found" } });
  }
});

function send(obj) { process.stdout.write(JSON.stringify(obj) + "\n"); }
