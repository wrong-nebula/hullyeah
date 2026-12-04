# Hullyeah (`hullyeah-3d`)

**A 913 KB native (826 KB WASM) pure-Rust, zero-dependency headless 3D scan, CAD & robotics mesh conditioner — featuring multi-material PBR + Packed ORM baking, multi-part assembly conditioning, exact polyhedral inertia + MuJoCo MJCF / URDF / OpenUSD Physics export, Scan-to-CAD alignment/planar simplification, quad-dominant pairing (`quadrify`), K/R/U region-locked `local_remesh`, shrinkage-compensated Loop `subdivide`, crease-aware volume-preserving `fair`, Make-It-Stand `stabilize`, Tier-0 spatial contact-graph & symmetry `audit`, warm studio clay + Zebra diagnostic PNG lenses, watertight voxel remeshing + BVH self-intersection checks, and 5 compiled-in `int8` kernel micro-models (`5.1 KB` total) for CLI, MCP server, and npm/WASM.**

Hullyeah replaces the ~1 GB **Blender + PyMeshLab + xatlas + CoACD + xNormal** conditioning stack with a single zero-dependency Rust/WASM binary that turns messy Tripo / Meshy / Rodin / photogrammetry / Forma CAD `.glb`, `.obj`, and `.stl` meshes into watertight, zero-self-intersection, grounded, remeshed/decimated, tightly UV-packed, Normal+ORM+Albedo-baked, multi-LOD, multi-part collision & physics-ready assets in milliseconds — and cleanly conditions raw scans back into Forma's CAD boolean kernel.

---

## Measured Head-to-Head (`macOS arm64`)

| Metric | Incumbent (`Blender.app` / Python `trimesh` + `xatlas`) | **`hullyeah` v0.3 (`--strict`)** | Delta |
|---|---:|---:|---:|
| **Binary / Install Footprint** | **953 MB** (`Blender.app`) | **913 KB** CLI · **897 KB** MCP · **826 KB** WASM | **~1,040× smaller** |
| **External Rust Crate Deps** | Python + C++ wheels / Qt / OpenGL | **0** (`std` only, 0 WASM imports) | Pure Rust |
| **Cold Run Latency (Repair + UV + Hull + Export)** | **1,550 ms** (`trimesh` + `xatlas`, *no QEM, 1 hull*) | **13–22 ms** (`M1`–`M4`) · **35.3 ms** median across 1,000 CAD/scan meshes | **~44×–77× faster** |
| **327k-Tri High-Poly Scan (`load + weld + repair + normals`)** | — | **`58.6 ms` load** · **`1.95 s` full 327k-tri repair** (flat-sort DSU `stats()`) | Verified on 983k raw verts |
| **Peak Memory RSS** | **99.4 MB** | **4.58 MB** (`statue`) · **4.89 MB** (`arch`) | **~21.7× less RAM** |
| **MCP Tool Schema Budget** | — | **633 `o200k` tokens** (100% native ↔ WASM parity) | Strictly `< 650` |
| **1,000-Model Held-Out Forma Stress Test** | — | **1,000 / 1,000 (100.0% PASS)** in **10.14 s** total (`P95 = 130.0 ms`, external `trimesh` oracle) | 10 families × 100 seeds |
| **Exact Polyhedral Inertia vs. `trimesh` Oracle** | `trimesh` + `scipy` | **`< 2.1e-5` rel err** (`< 1e-9` exact verts) across multi-material Forma assemblies → MJCF / URDF / OpenUSD | Auto density + stability |
| **UV Atlas Coverage (1,000-Model Held-Out Mean)** | 61.7%–70.6% (C++ `xatlas`) | **67.1%** mean across 1,000 meshes (`75.3%` flanges, `73.0%` bolts, `70.6%` enclosures) | **+6.4 pp** via `int8` UV policies |
| **CPU Normal + AO/ORM Bake (`256²` vs 64-spp RT)** | 594.5 ms (`Ray64`) | **66.8 ms** (`8.9×` faster), **`MAE = 0.0323`**, **`PSNR = 26.69 dB`**, **0 grain** | **-31.0% MAE**, **+2.25 dB** vs heuristic SDF-AO |
| **External Oracle (`trimesh`)** | — | **100%** of `UCX_*` hulls verified `WT=True, is_convex=True, V<=32` + glTF Packed ORM / Normal / Albedo / `TANGENT` / `LOD1` / `LOD2` | Verified |

### Forma ↔ Hullyeah Bidirectional Interoperability & High-Poly Toughness

| Capability | Operations / Exports |
|---|---|
| **Multi-Material PBR & Packed ORM** | Preserves per-material `baseColorFactor`, `metallic`, `roughness`, `emissive`, `usemtl`/`UsdPreviewSurface`+`GeomSubset` across all geometry ops; bakes single-draw-call glTF 2.0 **Packed ORM (`R=AO, G=Roughness, B=Metallic`)** (`--orm-map`, `map: "orm"`). |
| **Multi-Part Assembly Conditioning** | `preserve_parts=true` isolates vertex welding & component pruning across touching CAD sub-bodies; `decompose(per_part=true)` emits articulated per-part `UCX_<part>_*` hulls in `.glb`, `.usda`, `.tscn`, `.xml`, and `.urdf`. |
| **Robotics & Physics Sim Export** | `\| physics(density=, mass=)` computes exact signed-tetrahedron mass, CoM, 3×3 inertia tensor, Jacobi principal axes, auto material-name densities, and 2D support-polygon tipping stability (`assert stable`, `assert mass`, `assert support_margin`). Exports self-contained **MuJoCo 3.x MJCF (`.xml`)**, **ROS/Gazebo/Isaac URDF (`.urdf`)**, and **OpenUSD `PhysicsRigidBodyAPI` + `PhysicsMassAPI` (`.usda`)**. |
| **Scan-to-CAD Reverse Path (`Hullyeah → Forma`)** | `\| align_principal(up=, mode=)` (dominant face-normal frame + area-weighted PCA fallback), `\| flatten_base(tol=, depth=)` (exact plane-clip + ear-clipped dead-flat `z=0` datum base), and `\| simplify_planar(angle=, tol=)` (collapses coplanar/collinear facets while locking 3-plane CAD corners). |
| **High-Poly & Broken GenAI Soup Toughness** | `\| voxel_remesh(res=64, smooth=2, project=true)` (leak-proof exterior-flood-fill SDF + Freudenthal 6-tetrahedra + fold/collision-guarded BVH projection) + `assert self_intersections == 0` (BVH Möller–Trumbore check) + flat-sort DSU `stats()` (`58.6 ms` load on 327k tris). |
| **Form Hygiene, Equilibrium & Tier-0 Audit** | `\| fair(iters=3, tau=0.0025, restore=0.35, crease=60, pin_base=true)` (Dirichlet crease-pinned implicit cotangent fairing + exact volume projection), `\| stabilize(strength=1.0, margin=0.0)` (Make-It-Stand base-anchored shear -> `assert stable`, `assert tip_angle_deg`), and `\| audit(gap_tol=0.004, crease=45)` (multi-part spatial contact graph `contact_islands`, unweighted macro/micro `floating_parts`, split `within_intersections`/`cross_intersections`, smooth `panel_rms_deg`, and bilateral `sym_err`). |
| **Quad, Local K/R/U & Subdivision Ops** | `\| quadrify(angle=30, preserve_uvs=true)` (native quad `.obj`/`.usda` export + `quad_ratio`/`quad_ang_out`), `\| local_remesh(select=, rings=, density=)` (region-locked K/R/U defect/spatial refinement with `ic == 100`), `\| subdivide(levels=1, compensate=true, crease=)` (shrinkage-compensated Loop subdivision), plus Kiln A.3 topology metrics (`val_irr`, `sl_1k`, `zf_pct`). |
| **Warm Studio Clay & Zebra Diagnostic Lenses** | Zero-GPU software G-buffer renderer: crease-aware smooth normals, 3-point Oren-Nayar warm alabaster clay + 12-tap horizon SSAO + curvature cavity darkening (`--png` / `studio`), plus 4-view Nyquist-antialiased Zebra stripes + Contact AO + Curvature `H` diagnostic lens (`--zebra`, MCP `map: "zebra"`, WASM `"zebra_png"`). |
| **Unix Streaming & Shared Forma Conventions** | `--in -` / `--out -` zero-temp-file binary streaming with magic-byte `.glb`/`.stl`/`.obj` detection, `-e <pipe>`, `--unit` / `--out-unit` (`m\|cm\|mm\|um\|in\|ft`), `--json` telemetry, shared DSL verbs (`align_z0`, `move`, `scale`, `units`, `rot`), and Forma-aligned exit codes (`0/1/2/3`). |

### Compiled-In `int8` Kernel Micro-Models (`5,112 B` Total, Pure Rust `const i8`, Zero Deps)

Distilled offline from exact geometric/raytraced oracles on strictly disjoint procedural Forma training meshes (`seeds 10000..10300`) and evaluated on held-out test meshes (`seeds 0..1000`):

| # | Kernel Micro-Model | Module | Quantized Size | Held-Out Test Impact |
|---|---|---|---:|---|
| 1 | **Hull Split-Plane Scorer** | [`hull_policy.rs`](crates/hullyeah-core/src/hull_policy.rs) | `1,248 B` | **3.9× faster** 1,000-model wall (`44.4s → 10.1s`), **12.6× faster P95**, concavity `18.36% → 15.90%` |
| 2a | **UV Per-Mesh Strategy Controller** | [`uv_policy.rs`](crates/hullyeah-core/src/uv_policy.rs) | `1,468 B` | **+6.4 pp** mean UV coverage across 1,000 models (`60.7% → 67.1%`, 10/10 families improved) |
| 2b | **UV Per-Edge Seam Scorer** | [`uv_policy.rs`](crates/hullyeah-core/src/uv_policy.rs) | `748 B` | 88.4% seam-cut accuracy; up to `+17.4 pp` coverage on threaded bolts |
| 3 | **QEM Feature-Preserving Multiplier** | [`qem_policy.rs`](crates/hullyeah-core/src/qem_policy.rs) | `796 B` | `LOD 120`: **-15.4%** max Hausdorff spike (`2.16% → 1.82%`), **-26.2%** volume drift (`3.88% → 2.86%`) |
| 4 | **Multi-Cone SDF-AO Calibrator** | [`ao_policy.rs`](crates/hullyeah-core/src/ao_policy.rs) | `852 B` | `256²` bake vs 64-spp RT: **-31.0%** MAE, **+2.25 dB** PSNR, **-27.2%** crease MAE, zero grain |

Reproducible benchmark & distillation scripts: [`bench/test_1000_forma.py`](bench/test_1000_forma.py) · [`bench/train_hull_policy.py`](bench/train_hull_policy.py) · [`bench/train_uv_policy.py`](bench/train_uv_policy.py) · [`bench/train_qem_policy.py`](bench/train_qem_policy.py) · [`bench/train_ao_policy.py`](bench/train_ao_policy.py).

### Phase-2 Blind LLM Ablation (`Hullyeah-Pipe` vs. Python `trimesh + xatlas + numpy + scipy`)

Across **24 blind trials** (`flash_lite`, `flash`, `pro` × 4 tasks `M1`–`M4` × 2 conditions), graded symmetrically by an external `trimesh` oracle on exported Y-up `.glb` files:

| Metric | Python (`trimesh` + `xatlas`) | **`Hullyeah-Pipe`** | Delta |
|---|---:|---:|---:|
| **Overall `Pass@1`** | 5/12 (41.7%) | **10/12 (83.3%)** · **11/12 (91.7%)** *(post `\| assert(...)` fix)* | **+41.7 pp → +50.0 pp** |
| **Overall `Pass@3`** | 10/12 (83.3%) | **12/12 (100.0%)** *(100% by Turn 2)* | **+16.7 pp** |
| **`flash` + `pro` `Pass@1`** | 4/8 (50.0%) | **8/8 (100.0%)** | **2.0× Pass@1** |
| **Mean Turn-1 Code Tokens (`o200k`)** | 6,228.5 | **141.2** | **44.1× fewer tokens** |
| **Mean Cumulative Tokens** | 12,443.6 | **162.0** | **76.8× fewer tokens** |
| **Mean Passing Latency** | 5,129.3 ms *(med 1,616.6 ms)* | **28.7 ms** *(med 26.6 ms)* | **178.7× faster mean** |

Full audits: [`docs/PHASE1_ARCHITECTURE_AUDIT.md`](docs/PHASE1_ARCHITECTURE_AUDIT.md) · [`docs/PHASE2_LANGUAGE_ABLATION.md`](docs/PHASE2_LANGUAGE_ABLATION.md) · Reproducible harness: [`bench/eval_ablation.py`](bench/eval_ablation.py).

---

## Zero-Install Quickstart (`npx hullyeah-3d`)

### Connect via MCP (`hullyeah-3d-mcp`)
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

### Run via CLI (Including Zero-Temp-File Unix Streaming)
```bash
# Inspect any raw .glb, .obj, or .stl mesh (or `-` from stdin, with `--json` and `--unit mm`)
hullyeah inspect --json raw_scan.glb

# Condition a multi-part CAD assembly for games & robotics (glTF Packed ORM + OpenUSD Physics + MuJoCo MJCF + URDF)
hullyeah eval --strict \
  --out asset_ready.glb \
  --usda asset_ready.usda \
  --tscn asset_ready.tscn \
  --mjcf asset_ready.xml \
  --urdf asset_ready.urdf \
  --orm-map asset_orm.png \
  --render preview_4view.png \
  --zebra preview_zebra.png \
  examples/concave_arch.hull

# Stream directly via stdin/stdout for Scan-to-CAD (Hullyeah -> Forma) in mm
cat raw_tilted_scan.glb \
  | hullyeah eval --in - --strict --out - --out-fmt stl --out-unit mm \
    -e '| weld() | voxel_remesh(res=64) | align_principal() | flatten_base() | simplify_planar(angle=2.0) | assert(watertight) | assert(stable) | assert(self_intersections == 0)' \
  > cad_ready_mm.stl
```

### Embed in Node.js / Browsers / Edge Workers (`hullyeah-3d`)
```js
import { evalPipe, exportAsset } from "hullyeah-3d";

const pipeline = `
  arch = scan_fixture("arch", subdiv=5, noise=0.004, holes=2, floaters=3, flip=0.15)
    | weld(eps=1e-4)
    | keep_largest(1)
    | fix_normals()
    | fill_holes(max_edges=64)
    | normalize(height=2.3, center=true, ground=true)
    | remesh(tris=500, iters=2)
    | decimate(tris=400)
    | uv_pack(angle=45, margin=0.01)
    | bake_maps(res=256, samples=16, ao="sdf")
    | decompose(max_hulls=6, concavity=0.05, max_verts=32)

  assert watertight
  assert grounded
  assert components == 1
  assert tris <= 420
  assert hulls <= 6
  assert concavity <= 0.15
  assert uv_coverage >= 0.45
  assert texel_cv <= 0.25
`;

const diag = await evalPipe(pipeline, { strict: true });
const glbBytes    = await exportAsset(pipeline, "glb");        // glTF 2.0 + embedded Normal/ORM/Albedo PBR + TANGENT + UCX_* hulls
const normalBytes = await exportAsset(pipeline, "normal_png"); // Baked tangent-space Normal Map PNG
const aoBytes     = await exportAsset(pipeline, "ao_png");     // Baked Fast-SDF-AO Map PNG
const ormBytes    = await exportAsset(pipeline, "orm_png");    // Baked glTF Packed ORM Map PNG (R=AO, G=Rough, B=Metal)
const usdaBytes   = await exportAsset(pipeline, "usda");       // OpenUSD + UsdPhysics.MassAPI / CollisionAPI
const tscnBytes   = await exportAsset(pipeline, "tscn");       // Godot 4 StaticBody3D + ConvexPolygonShape3D
const mjcfBytes   = await exportAsset(pipeline, "mjcf");       // Self-contained MuJoCo 3.x MJCF with exact inertia
const urdfBytes   = await exportAsset(pipeline, "urdf");       // ROS / Gazebo / Isaac Lab URDF with exact inertia
const pngBytes    = await exportAsset(pipeline, "png");        // Zero-GPU 4-view Warm Studio Clay (Mesh | Hulls/Zebra | Front | UV)
const zebraBytes  = await exportAsset(pipeline, "zebra_png");  // 4-view Class-A Diagnostics (Zebra Front/Rear | Contact AO | Curvature H)
```

---

## Build From Source

```bash
cargo test
cargo build --release
npm run build:wasm
npm test
```

## License

Dual-licensed under [MIT or Apache-2.0](LICENSE).
