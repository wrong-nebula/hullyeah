#!/usr/bin/env python3
"""
Disk-safe streaming CC0 3D model collector & oracle extractor (`< 80 MB` peak disk usage).

Sources (all CC0 1.0 Public Domain, discovered via Exa):
  1. mintdotgg/free-3d-models   — 376 organic/stylized GenAI GLBs across 38 categories
  2. Touhid-HZ/shooter-asset-library — Kenney & Quaternius artist-crafted game GLBs
  3. codepawl/smithsonian-3d-glb     — Smithsonian Open Access museum scans (`engine/` GLB tier)

Strict SHA-256 deterministic 80/20 split:
  - Held-out `test` split (`--test-dir /tmp/hy_cc0_test`): keeps ~120 compact GLBs (< 80 MB total)
    for repeatable apples-to-apples before/after evaluation via `bench/eval_cc0.py`.
  - Disjoint `train` split: streams up to ~360 CC0 GLBs into per-worker temp files, runs all 4
    compiled Rust oracles (`ao_oracle`, `qem_oracle`, `uv_oracle`, `hull_oracle`), saves compact
    numeric `.npz` caches (~15 MB total), and deletes each GLB immediately!
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
HULLYEAH_BIN = REPO_ROOT / "target/release/hullyeah"
AO_ORACLE = REPO_ROOT / "target/release/examples/ao_oracle"
QEM_ORACLE = REPO_ROOT / "target/release/examples/qem_oracle"
UV_ORACLE = REPO_ROOT / "target/release/examples/uv_oracle"
HULL_ORACLE = REPO_ROOT / "target/release/examples/hull_oracle"

MINT_CATALOG_URL = "https://raw.githubusercontent.com/mintdotgg/free-3d-models/main/catalog.json"
SHOOTER_MANIFEST_URL = "https://raw.githubusercontent.com/Touhid-HZ/shooter-asset-library/main/assets/manifest.json"
SHOOTER_RAW_BASE = "https://raw.githubusercontent.com/Touhid-HZ/shooter-asset-library/main/"
SMITHSONIAN_META_URL = "https://huggingface.co/datasets/codepawl/smithsonian-3d-glb/resolve/main/metadata.jsonl"
SMITHSONIAN_RAW_BASE = "https://huggingface.co/datasets/codepawl/smithsonian-3d-glb/resolve/main/"

UA = "hullyeah-cc0-collector/0.3 (+https://github.com/wrong-nebula/hullyeah)"


def fetch_bytes(url: str, timeout: int = 25) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_json(url: str, timeout: int = 25):
    return json.loads(fetch_bytes(url, timeout=timeout).decode("utf-8"))


def split_of(item_id: str) -> str:
    h = int(hashlib.sha256(item_id.encode()).hexdigest()[:8], 16) % 100
    return "test" if h < 20 else "train"


def build_catalog(max_mint: int, max_kq: int, max_si: int) -> List[Dict]:
    items: List[Dict] = []

    # 1. Mint CC0 (all 38 organic/stylized categories, <= 2.2 MB each)
    print("Fetching Mint CC0 catalog...", flush=True)
    cat = fetch_json(MINT_CATALOG_URL)
    by_cat = defaultdict(list)
    for r in cat:
        if r.get("glbUrl") and 10_000 <= r.get("glbBytes", 0) <= 2_400_000:
            by_cat[r.get("category", "misc")].append(r)
    cats = sorted(by_cat.keys())
    picked, idx = [], 0
    while len(picked) < max_mint:
        added = False
        for c in cats:
            if idx < len(by_cat[c]):
                picked.append(by_cat[c][idx])
                added = True
                if len(picked) >= max_mint:
                    break
        if not added:
            break
        idx += 1
    for r in picked:
        iid = f"mint_{r['slug']}"
        items.append({
            "id": iid,
            "source": "mintdotgg_cc0",
            "category": r.get("category", "misc"),
            "license": "CC0-1.0",
            "url": r["glbUrl"],
            "est_bytes": r.get("glbBytes", 0),
            "split": split_of(iid),
        })
    print(f"  Mint CC0: {len(picked)} models across {len(cats)} categories.", flush=True)

    # 2. Kenney + Quaternius CC0 game GLBs (stratified with priority on characters, enemies, nature, props)
    print("Fetching Kenney/Quaternius CC0 manifest...", flush=True)
    man = fetch_json(SHOOTER_MANIFEST_URL)
    by_cat = defaultdict(list)
    for r in man:
        if r.get("src", "").endswith(".glb"):
            by_cat[r.get("category", "misc")].append(r)
    for c in by_cat:
        by_cat[c].sort(key=lambda x: x.get("name", ""))
    order = ["characters", "enemies", "nature", "props", "vehicles", "weapons", "sci_fi", "buildings", "prototype"]
    for c in sorted(by_cat.keys()):
        if c not in order:
            order.append(c)
    picked, idx = [], 0
    while len(picked) < max_kq:
        added = False
        for c in order:
            if idx < len(by_cat[c]):
                picked.append(by_cat[c][idx])
                added = True
                if len(picked) >= max_kq:
                    break
        if not added:
            break
        idx += 1
    for r in picked:
        iid = f"kq_{r['name']}"
        items.append({
            "id": iid,
            "source": "kenney_quaternius_cc0",
            "category": r.get("category", "misc"),
            "license": "CC0-1.0",
            "url": SHOOTER_RAW_BASE + urllib.parse.quote(r["src"], safe="/"),
            "est_bytes": 100_000,
            "split": split_of(iid),
        })
    print(f"  Kenney/Quaternius CC0: {len(picked)} models across {len(by_cat)} categories.", flush=True)

    # 3. Smithsonian Open Access CC0 museum scans (`engine/` uncompressed GLB <= 2.2 MB)
    print("Fetching Smithsonian CC0 metadata...", flush=True)
    try:
        raw_meta = fetch_bytes(SMITHSONIAN_META_URL, timeout=30).decode("utf-8", errors="ignore")
        cands = []
        for ln in raw_meta.splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            eng = (rec.get("files") or {}).get("engine")
            eb = rec.get("engine_bytes") or 0
            tris = rec.get("triangles") or 0
            if eng and 10_000 < eb <= 2_200_000 and 400 <= tris <= 120_000:
                cands.append((rec.get("id", ""), eng, eb))
        cands.sort(key=lambda x: x[0])
        step = max(1, len(cands) // max(1, max_si))
        picked_si = cands[::step][:max_si]
        for sid, eng_path, eb in picked_si:
            safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in sid)[:56]
            iid = f"si_{safe}"
            items.append({
                "id": iid,
                "source": "smithsonian_cc0",
                "category": "museum_scan",
                "license": "CC0-1.0",
                "url": SMITHSONIAN_RAW_BASE + urllib.parse.quote(eng_path, safe="/"),
                "est_bytes": eb,
                "split": split_of(iid),
            })
        print(f"  Smithsonian CC0: {len(picked_si)} museum scans (from {len(cands)} <=2.2MB candidates).", flush=True)
    except Exception as e:
        print(f"  Warning: Smithsonian skipped ({e})", flush=True)

    return items


def download_test_one(item: Dict, test_dir: Path) -> Optional[Dict]:
    dest = test_dir / f"{item['id']}.glb"
    if not dest.exists() or dest.stat().st_size < 100:
        try:
            data = fetch_bytes(item["url"], timeout=30)
            if len(data) < 100 or data[:4] != b"glTF":
                return None
            dest.write_bytes(data)
        except Exception:
            return None
    try:
        p = subprocess.run([str(HULLYEAH_BIN), "inspect", "--json", str(dest)], capture_output=True, text=True, timeout=15)
        if p.returncode != 0:
            dest.unlink(missing_ok=True)
            return None
        st = json.loads(p.stdout)
        if not st.get("ok") or st.get("tris", 0) < 24:
            dest.unlink(missing_ok=True)
            return None
        return {
            **item,
            "path": str(dest),
            "bytes": dest.stat().st_size,
            "verts": st["verts"],
            "tris": st["tris"],
        }
    except Exception:
        dest.unlink(missing_ok=True)
        return None


def stream_train_one(args: Tuple[int, Dict, bool, bool, bool, bool]):
    idx, item, do_ao, do_qem, do_uv, do_hull = args
    ao_rows, qem_rows, uvm_rows, uve_rows, hull_rows = [], [], [], [], []
    with tempfile.TemporaryDirectory(prefix=f"hy_s_{idx}_") as td:
        glb = Path(td) / "m.glb"
        try:
            data = fetch_bytes(item["url"], timeout=30)
            if len(data) < 100 or data[:4] != b"glTF":
                return False, item, ao_rows, qem_rows, uvm_rows, uve_rows, hull_rows
            glb.write_bytes(data)
        except Exception:
            return False, item, ao_rows, qem_rows, uvm_rows, uve_rows, hull_rows

        mesh_id = 50000 + idx
        if do_ao:
            try:
                p = subprocess.run([str(AO_ORACLE), str(glb)], capture_output=True, text=True, timeout=45)
                if p.returncode == 0:
                    for ln in p.stdout.splitlines():
                        parts = ln.split(",", 1)
                        if len(parts) == 2:
                            ao_rows.append(f"{mesh_id},{parts[1]}")
            except Exception:
                pass
        if do_qem:
            try:
                p = subprocess.run([str(QEM_ORACLE), str(glb)], capture_output=True, text=True, timeout=45)
                if p.returncode == 0:
                    for ln in p.stdout.splitlines():
                        parts = ln.split(",", 1)
                        if len(parts) == 2:
                            st = int(parts[0]) % 3
                            qem_rows.append(f"{mesh_id},{mesh_id * 3 + st},{parts[1]}")
            except Exception:
                pass
        if do_uv:
            try:
                p = subprocess.run([str(UV_ORACLE), str(glb)], capture_output=True, text=True, timeout=45)
                if p.returncode == 0:
                    for ln in p.stdout.splitlines():
                        if ln.startswith("M,"):
                            uvm_rows.append(f"{mesh_id},{ln[2:]}")
                        elif ln.startswith("E,"):
                            uve_rows.append(f"{mesh_id},{ln[2:]}")
            except Exception:
                pass
        if do_hull:
            try:
                p = subprocess.run([str(HULL_ORACLE), str(glb)], capture_output=True, text=True, timeout=45)
                if p.returncode == 0:
                    for ln in p.stdout.splitlines():
                        parts = ln.split(",", 1)
                        if len(parts) == 2:
                            gid = mesh_id * 100 + int(parts[0])
                            hull_rows.append(f"{gid},{parts[1]}")
            except Exception:
                pass

    # Temp dir + GLB automatically deleted here -> near-zero disk usage!
    ok = bool(ao_rows or qem_rows or uvm_rows or hull_rows)
    return ok, item, ao_rows, qem_rows, uvm_rows, uve_rows, hull_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mint", type=int, default=320)
    ap.add_argument("--kq", type=int, default=320)
    ap.add_argument("--si", type=int, default=80)
    ap.add_argument("--max-test", type=int, default=110, help="Compact held-out test GLBs kept on disk")
    ap.add_argument("--max-train", type=int, default=340, help="Max CC0 train GLBs streamed through oracles")
    ap.add_argument("--test-dir", type=str, default="/tmp/hy_cc0_test")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("-j", "--jobs", type=int, default=8)
    args = ap.parse_args()

    t0 = time.perf_counter()
    catalog = build_catalog(args.mint, args.kq, args.si)

    # Balance test & train subsets across all 3 sources
    def pick_balanced(pool: List[Dict], limit: int) -> List[Dict]:
        by_s = defaultdict(list)
        for r in pool:
            by_s[r["source"]].append(r)
        out, idx = [], 0
        srcs = sorted(by_s.keys())
        while len(out) < min(limit, len(pool)):
            added = False
            for s in srcs:
                if idx < len(by_s[s]):
                    out.append(by_s[s][idx])
                    added = True
                    if len(out) >= limit:
                        break
            if not added:
                break
            idx += 1
        return out

    test_pool = [r for r in catalog if r["split"] == "test"]
    train_pool = [r for r in catalog if r["split"] == "train"]
    test_plan = pick_balanced(test_pool, args.max_test)
    train_plan = pick_balanced(train_pool, args.max_train)

    # Step 1: Download compact held-out test set (< 80 MB total!)
    test_dir = Path(args.test_dir)
    test_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[Step 1] Caching {len(test_plan)} held-out CC0 test GLBs in {test_dir}...", flush=True)
    test_valid = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(download_test_one, it, test_dir) for it in test_plan]
        for f in concurrent.futures.as_completed(futs):
            r = f.result()
            if r is not None:
                test_valid.append(r)
    test_valid.sort(key=lambda x: x["id"])
    (test_dir / "manifest.json").write_text(json.dumps(test_valid, indent=2), encoding="utf-8")
    test_mb = sum(r["bytes"] for r in test_valid) / (1024 * 1024)
    print(f"  Held-out test set ready: {len(test_valid)} valid CC0 GLBs ({test_mb:.1f} MB total).", flush=True)

    # Step 2: Stream train GLBs through all 4 Rust oracles -> compact .npz caches!
    train_ok_counts = defaultdict(int)
    if not args.skip_train:
        print(f"\n[Step 2] Streaming {len(train_plan)} disjoint CC0 train GLBs through all 4 Rust oracles...", flush=True)
        ao_all, qem_all, uvm_all, uve_all, hull_all = [], [], [], [], []
        tasks = [(i, it, True, True, True, True) for i, it in enumerate(train_plan)]
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
            futs = [ex.submit(stream_train_one, t) for t in tasks]
            for f in concurrent.futures.as_completed(futs):
                ok, item, ao_r, qem_r, uvm_r, uve_r, hull_r = f.result()
                if ok:
                    train_ok_counts[item["source"]] += 1
                    ao_all.extend(ao_r)
                    qem_all.extend(qem_r)
                    uvm_all.extend(uvm_r)
                    uve_all.extend(uve_r)
                    hull_all.extend(hull_r)
                done += 1
                if done % 50 == 0 or done == len(train_plan):
                    print(
                        f"  [{done}/{len(train_plan)}] ok={sum(train_ok_counts.values())} "
                        f"ao={len(ao_all)} qem={len(qem_all)} uv_m={len(uvm_all)} uv_e={len(uve_all)} hull={len(hull_all)} "
                        f"elapsed={time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )

        def save_npz(path: Path, rows: List[str], key: str = "data"):
            arr = np.array([[float(x) for x in ln.split(",")] for ln in rows], dtype=np.float32)
            np.savez_compressed(path, **{key: arr})
            print(f"  Saved {path}: shape={arr.shape} ({path.stat().st_size / 1e6:.2f} MB)", flush=True)

        if ao_all:
            save_npz(Path("/tmp/hy_cc0_ao_oracle.npz"), ao_all)
        if qem_all:
            save_npz(Path("/tmp/hy_cc0_qem_oracle.npz"), qem_all)
        if uvm_all and uve_all:
            m_arr = np.array([[float(x) for x in ln.split(",")] for ln in uvm_all], dtype=np.float32)
            e_arr = np.array([[float(x) for x in ln.split(",")] for ln in uve_all], dtype=np.float32)
            p = Path("/tmp/hy_cc0_uv_oracle.npz")
            np.savez_compressed(p, m_data=m_arr, e_data=e_arr)
            print(f"  Saved {p}: m={m_arr.shape}, e={e_arr.shape} ({p.stat().st_size / 1e6:.2f} MB)", flush=True)
        if hull_all:
            save_npz(Path("/tmp/hy_cc0_hull_oracle.npz"), hull_all)

    by_src_test = defaultdict(int)
    for r in test_valid:
        by_src_test[r["source"]] += 1

    summary = {
        "cc0_sources": ["mintdotgg/free-3d-models", "Touhid-HZ/shooter-asset-library", "codepawl/smithsonian-3d-glb"],
        "license": "CC0-1.0",
        "held_out_test_models": len(test_valid),
        "held_out_test_mb": round(test_mb, 1),
        "held_out_test_by_source": dict(sorted(by_src_test.items())),
        "streamed_train_models": sum(train_ok_counts.values()),
        "streamed_train_by_source": dict(sorted(train_ok_counts.items())),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (REPO_ROOT / "bench/cc0_manifest_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== STREAMING CC0 CORPUS SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
