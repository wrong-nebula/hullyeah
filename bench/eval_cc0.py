#!/usr/bin/env python3
"""
Held-out Real CC0 3D Model Benchmark Suite (`manifest.json` in `/tmp/hy_cc0_test`).

Evaluates all 4 compiled-in `int8` policy domains on real-world CC0 GLBs spanning:
  - mintdotgg_cc0 (organic/stylized GenAI meshes across 38 categories)
  - kenney_quaternius_cc0 (artist-authored game assets: characters, enemies, nature, props)
  - smithsonian_cc0 (real museum photogrammetry/laser scans)
"""
import argparse
import concurrent.futures
import json
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HULLYEAH_BIN = REPO_ROOT / "target/release/hullyeah"
QEM_EVAL = REPO_ROOT / "target/release/examples/qem_eval"
AO_EVAL = REPO_ROOT / "target/release/examples/ao_eval"
DEFAULT_MANIFEST = Path("/tmp/hy_cc0_test/manifest.json")


def eval_uv_hull_one(item: dict):
    path = item["path"]
    pipe = (
        '| weld(eps=1e-4) | repair_non_manifold() | keep_largest(1) | fix_normals() '
        '| fill_holes(max_edges=128) | normalize(height=1.5, center=true, ground=true) '
        '| decimate(tris=480) | uv_pack(angle=45, margin=0.01) '
        '| decompose(max_hulls=8, concavity=0.08, max_verts=32)'
    )
    t0 = time.perf_counter()
    try:
        p = subprocess.run(
            [str(HULLYEAH_BIN), "eval", "--json", "--in", path, "-e", pipe],
            capture_output=True,
            text=True,
            timeout=35,
        )
    except Exception:
        return None
    if p.returncode != 0:
        return None
    d = json.loads(p.stdout)
    if "uv" not in d or "hulls" not in d or d.get("tris", 0) < 12:
        return None
    return {
        "id": item["id"],
        "source": item["source"],
        "category": item["category"],
        "watertight": d["watertight"],
        "uv_cov": d["uv"]["coverage"],
        "uv_cv": d["uv"]["texel_cv"],
        "uv_ov": d["uv"]["overlap"],
        "hull_cnt": d["hulls"]["count"],
        "hull_conc": d["hulls"]["concavity"],
        "ms": d["elapsed_ms"],
        "wall_ms": (time.perf_counter() - t0) * 1000.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=str, default=str(DEFAULT_MANIFEST))
    ap.add_argument("--ao-count", type=int, default=45)
    ap.add_argument("--ao-res", type=int, default=128)
    ap.add_argument("--label", type=str, default="cc0_eval")
    ap.add_argument("--out-json", type=str, default="")
    ap.add_argument("-j", "--jobs", type=int, default=min(10, os.cpu_count() or 4))
    args = ap.parse_args()

    selected = json.loads(Path(args.manifest).read_text())
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as ex:
        rows = [r for r in ex.map(eval_uv_hull_one, selected) if r is not None]

    srcs = sorted({r["source"] for r in rows})
    src_summary = {}
    for s in srcs:
        sub = [r for r in rows if r["source"] == s]
        if sub:
            src_summary[s] = {
                "n": len(sub),
                "watertight_pct": round(100.0 * sum(1 for r in sub if r["watertight"]) / len(sub), 1),
                "uv_cov_pct": round(100.0 * sum(r["uv_cov"] for r in sub) / len(sub), 2),
                "uv_texel_cv": round(sum(r["uv_cv"] for r in sub) / len(sub), 4),
                "hull_conc_pct": round(100.0 * sum(r["hull_conc"] for r in sub) / len(sub), 2),
                "mean_ms": round(sum(r["ms"] for r in sub) / len(sub), 2),
            }

    paths = [it["path"] for it in selected]

    # QEM evaluation
    qem_res = {}
    for target in [240, 120]:
        p = subprocess.run([str(QEM_EVAL), str(target)] + paths, capture_output=True, text=True, check=True)
        qem_res[f"lod_{target}"] = json.loads(p.stdout.strip())

    # Balanced AO subset across all sources, chunked in parallel
    by_s = defaultdict(list)
    for it in selected:
        by_s[it["source"]].append(it["path"])
    ao_paths, idx = [], 0
    while len(ao_paths) < min(args.ao_count, len(paths)):
        added = False
        for s in sorted(by_s.keys()):
            if idx < len(by_s[s]):
                ao_paths.append(by_s[s][idx])
                added = True
                if len(ao_paths) >= args.ao_count:
                    break
        if not added:
            break
        idx += 1

    chunk_sz = max(1, (len(ao_paths) + args.jobs - 1) // args.jobs)
    chunks = [ao_paths[i:i + chunk_sz] for i in range(0, len(ao_paths), chunk_sz)]

    def run_ao_chunk(ch):
        p = subprocess.run([str(AO_EVAL), str(args.ao_res)] + ch, capture_output=True, text=True, check=True)
        return json.loads(p.stdout.strip())

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(chunks)) as ex:
        ao_parts = list(ex.map(run_ao_chunk, chunks))

    tot_ao = sum(p["evaluated"] for p in ao_parts)
    if tot_ao > 0:
        wavg = lambda k: sum(p[k] * p["evaluated"] for p in ao_parts) / tot_ao
        ao_res = {
            "evaluated": tot_ao,
            "resolution": args.ao_res,
            "mae": round(wavg("mae"), 4),
            "rmse": round(wavg("rmse"), 4),
            "psnr_db": round(wavg("psnr_db"), 2),
            "pearson_r": round(wavg("pearson_r"), 4),
            "crease_mae": round(wavg("crease_mae"), 4),
            "bias": round(wavg("bias"), 4),
            "fast_sdf_ms": round(wavg("fast_sdf_ms"), 2),
            "raytrace_64_ms": round(wavg("raytrace_64_ms"), 2),
            "speedup_vs_rt64": round(wavg("raytrace_64_ms") / max(wavg("fast_sdf_ms"), 1e-6), 2),
        }
    else:
        ao_res = {}

    n_ok = len(rows)
    report = {
        "label": args.label,
        "held_out_cc0_meshes": n_ok,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "watertight_pct": round(100.0 * sum(1 for r in rows if r["watertight"]) / max(1, n_ok), 2),
        "uv_hull": {
            "mean_uv_cov_pct": round(100.0 * sum(r["uv_cov"] for r in rows) / max(1, n_ok), 2),
            "mean_uv_texel_cv": round(sum(r["uv_cv"] for r in rows) / max(1, n_ok), 4),
            "zero_overlap_pct": round(100.0 * sum(1 for r in rows if r["uv_ov"] == 0) / max(1, n_ok), 2),
            "mean_hull_concavity_pct": round(100.0 * sum(r["hull_conc"] for r in rows) / max(1, n_ok), 2),
            "mean_hull_count": round(sum(r["hull_cnt"] for r in rows) / max(1, n_ok), 2),
            "mean_pipe_ms": round(sum(r["ms"] for r in rows) / max(1, n_ok), 2),
            "by_source": src_summary,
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
