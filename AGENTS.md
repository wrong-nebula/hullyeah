# Using Hullyeah with AI Agents

Hullyeah (`hullyeah-3d`) is a pure-Rust/WASM zero-dependency headless 3D scan & GenAI mesh conditioner, repair, Garland-Heckbert QEM decimation, UV atlas packer, LOD generator, and CoACD-style convex collision hull decomposition engine built for AI agents.

## 1. Connect via MCP (`hullyeah-3d-mcp`)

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

### Exposed Tools (`643` `o200k` tokens total — strictly `< 650`, 100% parity across native & WASM MCP)
| Tool | Purpose |
|---|---|
| `eval` | Execute transactional `Hullyeah-Pipe` v0.4 mesh conditioning code (`weld(preserve_parts=)`, `repair_non_manifold`, `align_principal`, `flatten_base`, `simplify_planar`, `remesh`, `subdivide`, `local_remesh`, `voxel_remesh`, `decimate`, `quadrify(retopo=, all_quads=, quads=, size=)`, `fair`, `stabilize`, `audit`, `lod`, `uv_pack`, `bake_maps(gpu=)`, `decompose(per_part=)`, `physics`; `strict: true` auto-rolls back failed contracts including `watertight`, `grounded`, `stable`, `self_intersections == 0`, `within_intersections == 0`, `contact_islands == 1`, `floating_parts == 0`, `panel_rms_deg`, `sym_err`, `tip_angle_deg`, while reporting candidate diagnostics). |
| `inspect` | Inspect mesh topology (`WT`, `B`, `NM`, `WC`, `C`, Kiln A.3 `val_irr`/`sl_1k`/`zf_pct`, parts, PBR materials, quads, exact inertia/stability, Tier-0 contact/symmetry audit, volume, bbox, UV coverage/`texel_cv`/Tissot `omega_p95_deg`, baked maps, LODs, collision hulls) without mutating state. |
| `tx` | O(1) `Arc` copy-on-write state control: `checkpoint`, `rollback`, `undo`, `reset`. |
| `export` | Export conditioned asset to `.glb` (multi-part + embedded Normal/ORM/AO/Albedo PBR + `TANGENT` + `LOD1`/`LOD2` + `UCX_*` collision hulls; `quantize: true` for `KHR_mesh_quantization`), 64-byte-aligned `.usdz` (OpenUSD + `UsdPreviewSurface` + embedded PBR PNGs + hulls), OpenUSD `.usda` (`PhysicsMassAPI`), `.obj` (native quads), `.stl`, Godot 4 `.tscn`, MuJoCo `.xml` (MJCF), ROS `.urdf`, UV `.svg`, 4-view warm studio clay `.png`, 4-view Class-A `zebra` diagnostic `.png`, or standalone baked `normal`/`ao`/`orm`/`albedo` PNGs. |

## 2. Shell CLI & Direct Unix Streaming

```bash
# Inspect file or piped stdin (`--json`, `--unit mm`)
hullyeah inspect --json raw_tripo_asset.glb

# Full game + robotics sim conditioning
hullyeah eval --strict --out ready.glb --usda ready.usda --tscn ready.tscn --mjcf ready.xml --urdf ready.urdf --render preview.png <<'EOF'
asset = load("raw_tripo_asset.glb")
  | weld(eps=1e-4, preserve_parts=true)
  | keep_largest(1, preserve_parts=true)
  | fix_normals()
  | fill_holes()
  | normalize(height=1.8, center=true, ground=true)
  | decimate(tris=1500)
  | lod(0.5, 0.25)
  | uv_pack(angle=45, margin=0.01)
  | decompose(max_hulls=8, concavity=0.08, max_verts=32, per_part=true)
  | physics()

assert watertight
assert grounded
assert stable
assert self_intersections == 0
assert tris <= 1600
assert hulls <= 8
assert uv_coverage >= 0.30
EOF

# Zero-temp-file Scan-to-CAD pipe (Hullyeah -> Forma)
cat raw_scan.glb \
  | hullyeah eval --in - --strict --out - --out-fmt stl --out-unit mm \
    -e '| voxel_remesh(res=64) | align_principal() | flatten_base() | simplify_planar(angle=2.0) | assert(watertight) | assert(self_intersections == 0)' \
  > cad_ready_mm.stl
```

## 3. Compiled-In `int8` Kernel Policies (`5.1 KB` Total, Zero Deps)

Hullyeah embeds 5 bit-exact pure-Rust `const i8` micro-MLPs (`hull_policy.rs`, `uv_policy.rs` ×2, `qem_policy.rs`, `ao_policy.rs`) distilled offline from exact geometric/BVH/64-spp-raytraced oracles on disjoint Forma + CC0 training seeds, accelerated with 4-wide SIMD BVH4 + NEON/AVX2 (and optional `--features gpu` zero-crate Apple Metal compute shaders). They require zero external crates or runtime weights and run identically across native CLI/MCP (`2.0 MB`) and WASM (`903 KB`), achieving **1,000/1,000 (100.0%) PASS** in `10.14s` on the held-out Forma stress suite.
