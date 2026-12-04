#!/usr/bin/env python3
"""
Held-out Organic-Asset Policy Benchmark Suite (`seeds 5000..5000+N`, strictly disjoint from
organic training seeds `20000+` and Forma CAD seeds `0..1000` / `10000+`).

Measures all 4 compiled-in `int8` policy domains on organic meshes:
  1. QEM Feature-Preservation (`qem_eval` at LOD 240 & LOD 120): RMS/P95/Max Hausdorff, Normal Err, Vol Drift
  2. UV Atlas Packing (`uv_pack`): Coverage, Texel CV, Overlap
  3. Convex Hull Decomposition (`decompose`): Concavity, Hull Count, Wall Time
  4. Fast-SDF AO Calibration (`ao_eval` 256x256 vs 64-spp RT): MAE, PSNR, Pearson r, Crease MAE, Speedup
"""
import argparse
import concurrent.futures
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from organic_gen import FAMILIES, HULLYEAH_BIN, generate_organic_mesh

REPO_ROOT = Path(__file__).resolve().parent.parent
QEM_EVAL = REPO_ROOT / "target/release/examples/qem_eval"
AO_EVAL = REPO_ROOT / "target/release/examples/ao_eval"


def _gen_one(args):
    seed, out_dir = args
    p = out_dir / f"org_{seed}.obj"
    fam, path = generate_organic_mesh(seed, p)
    return seed, fam, str(path)


def _eval_uv_hull_one(args):
    seed, fam, path = args
    pipe = (
        '| weld(eps=1e-4) | repair_non_manifold() | keep_largest(1) | fix_normals() '
        '| fill_holes(max_edges=96) | normalize(height=1.5, center=true, ground=true) '
        '| decimate(tris=480) | uv_pack(angle=45, margin=0.01) '
        '| decompose(max_hulls=8, concavity=0.08, max_verts=32)'
    )
    t0 = time.perf_counter()
    p = subprocess.run(
        [str(HULLYEAH_BIN), "eval", "--json", "--in", path, "-e", pipe],
        capture_output=True,
        text=True,
        timeout=30,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    if p.returncode != 0:
        return None
    d = json.loads(p.stdout)
    return {
        "seed": seed,
        "fam": fam,
        "watertight": d["watertight"],
        "uv_cov": d["uv"]["coverage"],
        "uv_cv": d["uv"]["texel_cv"],
        "uv_ov": d["uv"]["overlap"],
        "hull_cnt": d["hulls"]["count"],
        "hull_conc": d["hulls"]["concavity"],
        "ms": d["elapsed_ms"],
        "wall_ms": ms,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-start", type=int, default=5000)
    ap.add_argument("-n", "--count", type=int, default=48, help="Number of held-out organic meshes (multiple of 8)")
    ap.add_argument("--ao-count", type=int, default=32, help="Subset for 64-spp RT AO ground truth")
    ap.add_argument("--ao-res", type=int, default=128)
    ap.add_argument("--label", type=str, default="organic_eval")
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    workers = min(8, os.cpu_count() or 4)
    with tempfile.TemporaryDirectory(prefix="hy_org_eval_") as td:
        td_p = Path(td)
        t_gen = time.perf_counter()
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            items = list(ex.map(_gen_one, [(args.seed_start + i, td_p) for i in range(args.count)]))
        gen_s = time.perf_counter() - t_gen
        paths = [it[2] for it in items]

        # 1. UV + Hull evaluation via Hullyeah CLI
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            uv_hull_rows = [r for r in ex.map(_eval_uv_hull_one, items) if r is not None]

        # Per-family UV & Hull breakdown
        by_fam = {}
        for f in FAMILIES:
            sub = [r for r in uv_hull_rows if r["fam"] == f]
            if sub:
                by_fam[f] = {
                    "n": len(sub),
                    "uv_cov_pct": round(100.0 * sum(r["uv_cov"] for r in sub) / len(sub), 2),
                    "hull_conc_pct": round(100.0 * sum(r["hull_conc"] for r in sub) / len(sub), 2),
                    "mean_ms": round(sum(r["ms"] for r in sub) / len(sub), 2),
                }

        # 2. QEM evaluation via qem_eval
        qem_res = {}
        for target in [240, 120]:
            p = subprocess.run([str(QEM_EVAL), str(target)] + paths, capture_output=True, text=True, check=True)
            qem_res[f"lod_{target}"] = json.loads(p.stdout.strip())

        # 3. AO evaluation via ao_eval (balanced across all 8 families)
        ao_paths = paths[: min(args.ao_count, len(paths))]
        p_ao = subprocess.run([str(AO_EVAL), str(args.ao_res)] + ao_paths, capture_output=True, text=True, check=True)
        ao_res = json.loads(p_ao.stdout.strip())

        n_ok = len(uv_hull_rows)
        report = {
            "label": args.label,
            "held_out_meshes": n_ok,
            "gen_seconds": round(gen_s, 2),
            "watertight_pct": round(100.0 * sum(1 for r in uv_hull_rows if r["watertight"]) / max(1, n_ok), 2),
            "uv_hull": {
                "mean_uv_cov_pct": round(100.0 * sum(r["uv_cov"] for r in uv_hull_rows) / max(1, n_ok), 2),
                "mean_uv_texel_cv": round(sum(r["uv_cv"] for r in uv_hull_rows) / max(1, n_ok), 4),
                "zero_overlap_pct": round(100.0 * sum(1 for r in uv_hull_rows if r["uv_ov"] == 0) / max(1, n_ok), 2),
                "mean_hull_concavity_pct": round(100.0 * sum(r["hull_conc"] for r in uv_hull_rows) / max(1, n_ok), 2),
                "mean_hull_count": round(sum(r["hull_cnt"] for r in uv_hull_rows) / max(1, n_ok), 2),
                "mean_pipe_ms": round(sum(r["ms"] for r in uv_hull_rows) / max(1, n_ok), 2),
                "by_family": by_fam,
            },
            "qem": qem_res,
            "ao": ao_res,
        }
        txt = json.dumps(report, indent=2)
        if args.out_json:
            Path(args.out_json).write_text(txt + "\n", encoding="utf-8")
        print(txt)


if __name__ == "__main__":
    main()
