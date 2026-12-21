---
name: hullyeah
description: Condition, repair, decimate, UV-pack, generate LODs, and compute convex collision hulls for raw 3D scan / GenAI meshes (.glb, .obj, .stl) in milliseconds using Hullyeah (`hullyeah-3d`, pure-Rust/WASM). Use whenever a task involves turning messy Tripo/Meshy/Rodin/photogrammetry meshes into watertight, grounded, game-engine-ready assets for Unreal, Godot, Unity, or Three.js.
---

# Hullyeah (`hullyeah-3d`) — Headless 3D Mesh Conditioner & Convex Hull Engine

Zero-dependency pure-Rust/WASM headless mesh pipeline (`eval`, `inspect`, `tx`, `export`).

## Cross-engine goal planner

For conditioning, define a Hullyeah product with an existing mesh input or a reference to another producer. Request its output alone or alongside other goals through `achieve`. [Goal planner guide](https://github.com/wrong-nebula/forma/blob/main/examples/goal-planner/README.md)

## MCP Setup (Zero-Install)
```json
{
  "mcpServers": {
    "hullyeah": {
      "command": "npx",
      "args": ["-y", "-p", "hullyeah-3d", "hullyeah-3d-mcp"]
    }
  }
}
```

## `Hullyeah-Pipe` v0.4 Quick Reference (Z-up meters; Y-up auto-converted on `.glb`/`.tscn`)
- **Sources:** `load("mesh.glb" | ".obj" | ".stl")` (preserves glTF node transforms, `KHR_mesh_quantization`, UVs, colors & PNG albedo) · `scan_fixture("statue"|"arch"|"chair"|"rock"|"crate", subdiv=, noise=, holes=, floaters=, flip=, scale=)`
- **Repair & Orient:** `| weld(eps=1e-4, preserve_parts=)` · `| repair_non_manifold()` · `| keep_largest(1, preserve_parts=)` · `| prune_small(min_ratio=0.01)` · `| fix_normals()` · `| fill_holes(max_edges=64)` · `| rotate(x=, y=, z=)` · `| reorient(up="y")` · `| align_principal(up="z", mode="auto")` · `| flatten_base(tol=0.02)` · `| simplify_planar(angle=2.0)` · `| normalize(height=1.8, center=true, ground=true)`
- **Form Hygiene, Remesh & Bake:** `| fair(iters=3, tau=0.0025, restore=0.35, crease=60, pin_base=true)` (crease-pinned volume-preserving cotangent fairing) · `| stabilize(strength=1.0, margin=0.0)` (Make-It-Stand base-anchored equilibrium repair) · `| audit(gap_tol=0.004, crease=45)` (multi-part contact graph, split self-intersections, smooth panel RMS & bilateral symmetry) · `| remesh(tris=800, iters=3)` (crease-preserving Botsch-Kobbelt) · `| subdivide(levels=1, compensate=true, crease=)` · `| local_remesh(select="auto", rings=1, density=1.0)` (K/R/U region-locked repair) · `| voxel_remesh(res=64, smooth=2, project=true)` · `| decimate(tris=1000)` (Garland-Heckbert QEM) · `| quadrify(angle=30, preserve_uvs=true, retopo=false, all_quads=false, quads=, size=)` (analytic quadric + 4-RoSy motorcycle-graph retopo + optional 100% all-quad split & target density) · `| lod(0.5, 0.25)` · `| uv_pack(angle=45, margin=0.01)` · `| bake_maps(res=256, samples=16, ao="sdf", gpu=false)` (Normal + Packed ORM + Albedo embedded in `.glb`/`.usdz`; up to `4096²` with `--features gpu` Metal)
- **Collision & Physics:** `| decompose(max_hulls=8, concavity=0.08, max_verts=32, per_part=)` · `| physics(density=, mass=)` (exact inertia, CoM, tipping stability -> `.usdz`, `.usda`, `.xml` MJCF, `.urdf`)
- **Exports & Visual QC:** `.glb` (`--quantize` / `quantize: true` for `KHR_mesh_quantization`), 64-byte-aligned `.usdz` (`--usdz`), `.usda`, `.obj`, `.stl`, `.tscn`, `.xml` (MJCF), `.urdf`, `.svg`, `studio` 4-view warm clay + SSAO PNG (`--png`), `zebra` 4-view Class-A Zebra / Contact AO / Curvature `H` PNG (`--zebra`, MCP `map: "zebra"`, WASM `"zebra_png"`)
- **Strict Contracts (standalone or piped `| assert(...)`):** `assert watertight`, `assert grounded`, `assert stable`, `assert self_intersections == 0`, `assert within_intersections == 0`, `assert contact_islands == 1`, `assert floating_parts == 0`, `assert panel_rms_deg <= D`, `assert sym_err <= E`, `assert tip_angle_deg >= A`, `assert components == 1`, `assert tris <= N`, `assert val_irr <= R`, `assert sl_1k == 0`, `assert zf_pct == 0`, `assert quad_ratio >= R`, `assert ic == 100`, `assert hulls <= K`, `assert concavity <= R`, `assert uv_coverage >= R`, `assert texel_cv <= R`, `assert omega_p95_deg <= D`, `assert mean_ao >= R`, `assert mass <= M`, `assert support_margin >= S`
