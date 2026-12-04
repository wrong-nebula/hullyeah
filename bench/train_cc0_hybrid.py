#!/usr/bin/env python3
"""
Hybrid CAD + Real CC0 Policy Distillation (`bench/train_cc0_hybrid.py`).

Distills all 5 compiled-in `int8` micro-MLP policies (`5.1 KB` total, zero extra bytes)
on a balanced mixture of:
  1. Disjoint Forma CAD training meshes (`seeds 10000..10300`)
  2. Disjoint Real CC0 3D models (`split == "train"` streamed via `bench/cc0_stream_collect.py`:
     Mint organic/stylized GLBs + Kenney/Quaternius artist GLBs + Smithsonian museum scans)

Reports separate CAD and CC0 validation metrics in both fp32 and bit-exact `int8`,
and writes pure-Rust `const i8` weights into `crates/hullyeah-core/src/`.
"""
import argparse
import concurrent.futures
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

from train_ao_policy import (
    CACHE_NPZ as CAD_AO_CACHE,
    AoCalibratorMLP,
    emit_rust_ao_policy,
    eval_i8 as eval_ao_i8,
    quantize_i8 as quant_ao_i8,
)
from train_hull_policy import (
    SplitPolicyMLP,
    emit_rust_policy as emit_rust_hull_policy,
    eval_int8_forward as eval_hull_i8,
    group_topk_recall,
    quantize_i8_matrix as quant_hull_i8,
)
from train_qem_policy import (
    CACHE_NPZ as CAD_QEM_CACHE,
    QemEdgeMLP,
    build_stage_pairs,
    emit_rust_qem_policy,
    eval_i8 as eval_qem_i8,
    mean_group_spearman,
    quantize_i8 as quant_qem_i8,
)
from train_uv_policy import (
    EdgeSeamMLP,
    MeshPackMLP,
    emit_rust_uv_policies,
    eval_i8_mlp as eval_uv_i8,
    quantize_i8 as quant_uv_i8,
)

CC0_AO_CACHE = Path("/tmp/hy_cc0_ao_oracle.npz")
CC0_QEM_CACHE = Path("/tmp/hy_cc0_qem_oracle.npz")
CC0_UV_CACHE = Path("/tmp/hy_cc0_uv_oracle.npz")
CC0_HULL_CACHE = Path("/tmp/hy_cc0_hull_oracle.npz")
CAD_UV_CACHE = Path("/tmp/hy_cad_uv_oracle.npz")
CAD_HULL_CACHE = Path("/tmp/hy_cad_hull_oracle.npz")


def split_by_id(ids: np.ndarray, seed: int = 42, frac: float = 0.85):
    uniq = np.unique(ids)
    perm = np.random.default_rng(seed).permutation(uniq)
    cut = int(frac * len(perm))
    tr_set = set(perm[:cut].tolist())
    tr = np.array([m in tr_set for m in ids])
    return tr, ~tr


def train_ao_hybrid():
    print("\n================ [1/4] HYBRID CAD + CC0 AO CALIBRATOR ================", flush=True)
    cad_data = np.load(CAD_AO_CACHE)["data"]
    cc0_data = np.load(CC0_AO_CACHE)["data"]
    print(f"CAD AO: {len(cad_data)} samples ({len(np.unique(cad_data[:,0]))} meshes) | CC0 AO: {len(cc0_data)} samples ({len(np.unique(cc0_data[:,0]))} meshes)")

    cad_tr, cad_va = split_by_id(cad_data[:, 0].astype(np.int64), 42)
    cc0_tr, cc0_va = split_by_id(cc0_data[:, 0].astype(np.int64), 43)

    X_tr = np.vstack([cad_data[cad_tr, 3:19], cc0_data[cc0_tr, 3:19]])
    y_tr = np.concatenate([cad_data[cad_tr, 1], cc0_data[cc0_tr, 1]])
    n_cad, n_cc0 = int(cad_tr.sum()), int(cc0_tr.sum())
    w_tr = np.concatenate([
        np.full(n_cad, 0.5 * (n_cad + n_cc0) / max(n_cad, 1), dtype=np.float32),
        np.full(n_cc0, 0.5 * (n_cad + n_cc0) / max(n_cc0, 1), dtype=np.float32),
    ])

    torch.manual_seed(42)
    model = AoCalibratorMLP()
    opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=1e-4)
    epochs, bs = 60, 4096
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    X_tr_t, y_tr_t, w_tr_t = torch.from_numpy(X_tr), torch.from_numpy(y_tr), torch.from_numpy(w_tr)
    n_tr = len(X_tr)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, bs):
            bi = perm[s:s + bs]
            pred = model(X_tr_t[bi])
            wb = w_tr_t[bi]
            loss = ((pred - y_tr_t[bi]) ** 2 * wb).mean() + 0.35 * ((pred - y_tr_t[bi]).abs() * wb).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        h1_tr = F.relu(model.fc1(X_tr_t))
        h2_tr = F.relu(model.fc2(h1_tr))
        a1_mul = float(127.0 / max(float(h1_tr.max().item()), 1.0))
        a2_mul = float(127.0 / max(float(h2_tr.max().item()), 1.0))
        w1, s1 = quant_ao_i8(model.fc1.weight.numpy()); b1 = model.fc1.bias.numpy()
        w2, s2 = quant_ao_i8(model.fc2.weight.numpy()); b2 = model.fc2.bias.numpy()
        w3, s3 = quant_ao_i8(model.fc3.weight.numpy()); b3 = model.fc3.bias.numpy()

    def eval_split(arr, mask):
        X_v, y_v, b_v = arr[mask, 3:19], arr[mask, 1], arr[mask, 2]
        p_i8 = eval_ao_i8(X_v, w1, s1, b1, a1_mul, w2, s2, b2, a2_mul, w3, s3, b3)
        with torch.no_grad():
            p_fp32 = model(torch.from_numpy(X_v)).numpy()
        cr = y_v < 0.60
        return {
            "base_mae": round(float(np.mean(np.abs(b_v - y_v))), 4),
            "fp32_mae": round(float(np.mean(np.abs(p_fp32 - y_v))), 4),
            "int8_mae": round(float(np.mean(np.abs(p_i8 - y_v))), 4),
            "base_crease_mae": round(float(np.mean(np.abs(b_v[cr] - y_v[cr]))), 4),
            "int8_crease_mae": round(float(np.mean(np.abs(p_i8[cr] - y_v[cr]))), 4),
            "base_r": round(float(np.corrcoef(b_v, y_v)[0, 1]), 4),
            "int8_r": round(float(np.corrcoef(p_i8, y_v)[0, 1]), 4),
        }

    cad_m, cc0_m = eval_split(cad_data, cad_va), eval_split(cc0_data, cc0_va)
    stats = {
        "meshes": int(len(np.unique(cad_data[:, 0])) + len(np.unique(cc0_data[:, 0]))),
        "rows": int(len(cad_data) + len(cc0_data)),
        "base_mae": round(0.5 * (cad_m["base_mae"] + cc0_m["base_mae"]), 4),
        "fp32_mae": round(0.5 * (cad_m["fp32_mae"] + cc0_m["fp32_mae"]), 4),
        "int8_mae": round(0.5 * (cad_m["int8_mae"] + cc0_m["int8_mae"]), 4),
        "base_r": round(0.5 * (cad_m["base_r"] + cc0_m["base_r"]), 4),
        "int8_r": round(0.5 * (cad_m["int8_r"] + cc0_m["int8_r"]), 4),
        "cad_val": cad_m,
        "cc0_val": cc0_m,
    }
    print(json.dumps(stats, indent=2), flush=True)
    emit_rust_ao_policy(w1, s1, b1, a1_mul, w2, s2, b2, a2_mul, w3, s3, b3, stats)


def train_qem_hybrid():
    print("\n================ [2/4] HYBRID CAD + CC0 QEM POLICY ================", flush=True)
    cad_data = np.load(CAD_QEM_CACHE)["data"]
    cc0_data = np.load(CC0_QEM_CACHE)["data"]
    print(f"CAD QEM: {len(cad_data)} rows ({len(np.unique(cad_data[:,0]))} meshes) | CC0 QEM: {len(cc0_data)} rows ({len(np.unique(cc0_data[:,0]))} meshes)")

    cad_tr, cad_va = split_by_id(cad_data[:, 0].astype(np.int64), 42)
    cc0_tr, cc0_va = split_by_id(cc0_data[:, 0].astype(np.int64), 43)

    tr_data = np.vstack([cad_data[cad_tr], cc0_data[cc0_tr]])
    true_log_tr, base_log_tr, X_tr = tr_data[:, 2], tr_data[:, 3], tr_data[:, 5:19]

    cad_hi, cad_lo = build_stage_pairs(cad_data[cad_tr, 1].astype(np.int64), cad_data[cad_tr, 2], seed=42, pairs_per_group=140)
    cc0_hi, cc0_lo = build_stage_pairs(cc0_data[cc0_tr, 1].astype(np.int64), cc0_data[cc0_tr, 2], seed=43, pairs_per_group=140)
    off = int(cad_tr.sum())
    tr_hi = np.concatenate([cad_hi, cc0_hi + off])
    tr_lo = np.concatenate([cad_lo, cc0_lo + off])

    # Center log-residuals PER STAGE so CAD and CC0 domain offsets never bias the ranking head!
    raw_res_tr = true_log_tr - base_log_tr
    stage_tr = tr_data[:, 1].astype(np.int64)
    y_res_tr = np.empty_like(raw_res_tr, dtype=np.float32)
    for sid in np.unique(stage_tr):
        m = stage_tr == sid
        med = float(np.median(raw_res_tr[m]))
        y_res_tr[m] = np.clip(raw_res_tr[m] - med, -2.0, 2.5)
    res_offset = float(np.median(raw_res_tr))

    torch.manual_seed(42)
    model = QemEdgeMLP()
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
    epochs, bs = 65, 2048
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X_tr_t, base_tr_t, y_res_t = torch.from_numpy(X_tr), torch.from_numpy(base_log_tr), torch.from_numpy(y_res_tr)
    hi_t, lo_t = torch.from_numpy(tr_hi), torch.from_numpy(tr_lo)
    n_tr, n_pairs = len(X_tr), len(tr_hi)

    for _ in range(epochs):
        model.train()
        p_idx, r_idx = torch.randperm(n_tr), torch.randperm(n_pairs)
        steps = max(1, n_tr // bs)
        p_bs = max(1, n_pairs // steps)
        for s in range(steps):
            bi = p_idx[s * bs:(s + 1) * bs]
            ri = r_idx[s * p_bs:(s + 1) * p_bs]
            hi_b, lo_b = hi_t[ri], lo_t[ri]
            reg_loss = F.smooth_l1_loss(model(X_tr_t[bi]), y_res_t[bi], beta=0.5)
            d_hi, d_lo = model(X_tr_t[hi_b]), model(X_tr_t[lo_b])
            rank_loss = F.softplus(-((base_tr_t[hi_b] + d_hi) - (base_tr_t[lo_b] + d_lo))).mean()
            loss = reg_loss + 2.5 * rank_loss
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        w1, s1 = quant_qem_i8(model.fc1.weight.numpy()); b1 = model.fc1.bias.numpy()
        w2, s2 = quant_qem_i8(model.fc2.weight.numpy()); b2 = model.fc2.bias.numpy()
        w3, s3 = quant_qem_i8(model.fc3.weight.numpy()); b3 = model.fc3.bias.numpy()

    def eval_split(arr, mask):
        X_v, bl, tl, tlin = arr[mask, 5:19], arr[mask, 3], arr[mask, 2], arr[mask, 4]
        st = arr[mask, 1].astype(np.int64)
        p_i8 = np.clip(eval_qem_i8(X_v, w1, s1, b1, w2, s2, b2, w3, s3, b3), -2.0, 2.5)
        with torch.no_grad():
            p_fp32 = np.clip(model(torch.from_numpy(X_v)).numpy(), -2.0, 2.5)
        return {
            "fp32_corr": round(float(np.corrcoef(bl + p_fp32, tl - res_offset)[0, 1]), 4),
            "int8_corr": round(float(np.corrcoef(bl + p_i8, tl - res_offset)[0, 1]), 4),
            "vanilla_spearman": round(mean_group_spearman(st, bl, tlin), 4),
            "int8_spearman": round(mean_group_spearman(st, bl + p_i8, tlin), 4),
        }

    cad_m, cc0_m = eval_split(cad_data, cad_va), eval_split(cc0_data, cc0_va)
    stats = {
        "meshes": int(len(np.unique(cad_data[:, 0])) + len(np.unique(cc0_data[:, 0]))),
        "rows": int(len(cad_data) + len(cc0_data)),
        "fp32_corr": round(0.5 * (cad_m["fp32_corr"] + cc0_m["fp32_corr"]), 4),
        "int8_corr": round(0.5 * (cad_m["int8_corr"] + cc0_m["int8_corr"]), 4),
        "vanilla_spearman": round(0.5 * (cad_m["vanilla_spearman"] + cc0_m["vanilla_spearman"]), 4),
        "int8_spearman": round(0.5 * (cad_m["int8_spearman"] + cc0_m["int8_spearman"]), 4),
        "cad_val": cad_m,
        "cc0_val": cc0_m,
    }
    print(json.dumps(stats, indent=2), flush=True)
    emit_rust_qem_policy(w1, s1, b1, w2, s2, b2, w3, s3, b3, stats)


def train_uv_hybrid():
    print("\n================ [3/4] HYBRID CAD + CC0 UV POLICIES ================", flush=True)
    cz = np.load(CAD_UV_CACHE)
    oz = np.load(CC0_UV_CACHE)
    cad_m_data, cad_e_data = cz["m_data"], cz["e_data"]
    cc0_m_data, cc0_e_data = oz["m_data"], oz["e_data"]
    print(f"CAD UV: {len(cad_m_data)}m/{len(cad_e_data)}e | CC0 UV: {len(cc0_m_data)}m/{len(cc0_e_data)}e")

    cm_tr, cm_va = split_by_id(cad_m_data[:, 0].astype(np.int64), 42)
    om_tr, om_va = split_by_id(cc0_m_data[:, 0].astype(np.int64), 43)
    c_tr_set = set(cad_m_data[cm_tr, 0].astype(np.int64).tolist())
    o_tr_set = set(cc0_m_data[om_tr, 0].astype(np.int64).tolist())
    ce_tr = np.array([int(x) in c_tr_set for x in cad_e_data[:, 0]])
    oe_tr = np.array([int(x) in o_tr_set for x in cc0_e_data[:, 0]])
    ce_va, oe_va = ~ce_tr, ~oe_tr

    # 1. Per-Edge Seam Scorer
    e_X_tr = np.vstack([cad_e_data[ce_tr, 2:14], cc0_e_data[oe_tr, 2:14]])
    e_y_tr = np.concatenate([cad_e_data[ce_tr, 1], cc0_e_data[oe_tr, 1]])
    torch.manual_seed(42)
    edge_model = EdgeSeamMLP()
    pos_rate = float(np.mean(e_y_tr))
    pos_weight = torch.tensor([(1.0 - pos_rate) / max(pos_rate, 1e-4)], dtype=torch.float32)
    opt_e = torch.optim.AdamW(edge_model.parameters(), lr=4e-3, weight_decay=1e-4)
    sched_e = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, T_max=100)
    Xe_tr_t, ye_tr_t = torch.from_numpy(e_X_tr), torch.from_numpy(e_y_tr)
    for _ in range(100):
        edge_model.train()
        loss = F.binary_cross_entropy_with_logits(edge_model(Xe_tr_t), ye_tr_t, pos_weight=pos_weight)
        opt_e.zero_grad(); loss.backward(); opt_e.step(); sched_e.step()
    edge_model.eval()
    with torch.no_grad():
        ew1, es1 = quant_uv_i8(edge_model.fc1.weight.numpy()); eb1 = edge_model.fc1.bias.numpy()
        ew2, es2 = quant_uv_i8(edge_model.fc2.weight.numpy()); eb2 = edge_model.fc2.bias.numpy()
        ew3, es3 = quant_uv_i8(edge_model.fc3.weight.numpy()); eb3 = edge_model.fc3.bias.numpy()

    def eval_edge(arr, mask):
        X_v, y_v = arr[mask, 2:14], arr[mask, 1]
        pred = (eval_uv_i8(X_v, ew1, es1, eb1, ew2, es2, eb2, ew3, es3, eb3).squeeze(-1) > 0.0).astype(np.float32)
        acc = float(np.mean(pred == y_v))
        tp = float(np.sum((pred == 1) & (y_v == 1)))
        fp = float(np.sum((pred == 1) & (y_v == 0)))
        fn = float(np.sum((pred == 0) & (y_v == 1)))
        return round(acc, 4), round(2 * tp / max(2 * tp + fp + fn, 1.0), 4)

    cad_e_acc, cad_e_f1 = eval_edge(cad_e_data, ce_va)
    cc0_e_acc, cc0_e_f1 = eval_edge(cc0_e_data, oe_va)

    # 2. Per-Mesh Strategy Controller (50/50 CAD + CC0 weighted)
    m_X_tr = np.vstack([cad_m_data[cm_tr, 13:29], cc0_m_data[om_tr, 13:29]])
    m_y_tr = np.vstack([cad_m_data[cm_tr, 1:13], cc0_m_data[om_tr, 1:13]])
    n_cm, n_om = int(cm_tr.sum()), int(om_tr.sum())
    mw_tr = np.concatenate([
        np.full(n_cm, 0.5 * (n_cm + n_om) / max(n_cm, 1), dtype=np.float32),
        np.full(n_om, 0.5 * (n_cm + n_om) / max(n_om, 1), dtype=np.float32),
    ])

    torch.manual_seed(42)
    mesh_model = MeshPackMLP()
    opt_m = torch.optim.AdamW(mesh_model.parameters(), lr=4e-3, weight_decay=2e-4)
    sched_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=240)
    Xm_tr_t, ym_tr_t, mw_tr_t = torch.from_numpy(m_X_tr), torch.from_numpy(m_y_tr), torch.from_numpy(mw_tr)

    for _ in range(240):
        mesh_model.train()
        pred = mesh_model(Xm_tr_t)
        mse = ((pred - ym_tr_t) ** 2).mean(dim=1) * mw_tr_t
        rank = -(F.softmax(ym_tr_t / 0.025, dim=1) * F.log_softmax(pred / 0.025, dim=1)).sum(dim=1) * mw_tr_t
        loss = 4.0 * mse.mean() + 0.15 * rank.mean()
        opt_m.zero_grad(); loss.backward(); opt_m.step(); sched_m.step()

    mesh_model.eval()
    with torch.no_grad():
        mw1, ms1 = quant_uv_i8(mesh_model.fc1.weight.numpy()); mb1 = mesh_model.fc1.bias.numpy()
        mw2, ms2 = quant_uv_i8(mesh_model.fc2.weight.numpy()); mb2 = mesh_model.fc2.bias.numpy()
        mw3, ms3 = quant_uv_i8(mesh_model.fc3.weight.numpy()); mb3 = mesh_model.fc3.bias.numpy()

    def eval_mesh(arr, mask):
        X_v, y_v = arr[mask, 13:29], arr[mask, 1:13]
        p_i8 = eval_uv_i8(X_v, mw1, ms1, mb1, mw2, ms2, mb2, mw3, ms3, mb3)
        oracle_best = float(np.mean(np.max(y_v, axis=1)))
        idxs2 = np.argsort(-p_i8, axis=1)[:, :2]
        top2 = float(np.mean([float(np.max(y_v[r, idxs2[r]])) for r in range(len(y_v))]))
        return {"oracle_obj": round(oracle_best, 4), "int8_top2_obj": round(top2, 4), "top2_capture": round(top2 / max(oracle_best, 1e-6), 4)}

    cad_m, cc0_m = eval_mesh(cad_m_data, cm_va), eval_mesh(cc0_m_data, om_va)
    stats = {
        "mesh_count": int(len(cad_m_data) + len(cc0_m_data)),
        "edge_rows": int(len(cad_e_data) + len(cc0_e_data)),
        "mesh_int8_top2_capture": round(0.5 * (cad_m["top2_capture"] + cc0_m["top2_capture"]), 4),
        "edge_int8_acc": round(0.5 * (cad_e_acc + cc0_e_acc), 4),
        "edge_int8_f1": round(0.5 * (cad_e_f1 + cc0_e_f1), 4),
        "cad_mesh_val": cad_m,
        "cc0_mesh_val": cc0_m,
        "cad_edge_val": {"acc": cad_e_acc, "f1": cad_e_f1},
        "cc0_edge_val": {"acc": cc0_e_acc, "f1": cc0_e_f1},
    }
    print(json.dumps(stats, indent=2), flush=True)
    emit_rust_uv_policies(
        (mw1, ms1, mb1, mw2, ms2, mb2, mw3, ms3, mb3),
        (ew1, es1, eb1, ew2, es2, eb2, ew3, es3, eb3),
        stats,
    )


def train_hull_hybrid():
    print("\n================ [4/4] HYBRID CAD + CC0 HULL POLICY ================", flush=True)
    cad_data = np.load(CAD_HULL_CACHE)["data"]
    cc0_data = np.load(CC0_HULL_CACHE)["data"]
    print(f"CAD Hull: {len(cad_data)} rows ({len(np.unique(cad_data[:,0]))} groups) | CC0 Hull: {len(cc0_data)} rows ({len(np.unique(cc0_data[:,0]))} groups)")

    cg_tr, cg_va = split_by_id(cad_data[:, 0].astype(np.int64), 42)
    og_tr, og_va = split_by_id(cc0_data[:, 0].astype(np.int64), 43)

    tr_all = np.vstack([cad_data[cg_tr], cc0_data[og_tr]])
    g_tr, y_tr, X_tr = tr_all[:, 0].astype(np.int64), tr_all[:, 1], tr_all[:, 2:18]
    order = np.argsort(g_tr, kind="stable")
    X_tr_s, y_tr_s, g_tr_s = torch.from_numpy(X_tr[order]), torch.from_numpy(y_tr[order]), g_tr[order]
    boundaries = np.flatnonzero(np.diff(g_tr_s)) + 1
    tr_slices = list(zip(np.concatenate([[0], boundaries]).tolist(), np.concatenate([boundaries, [len(g_tr_s)]]).tolist()))

    torch.manual_seed(42)
    model = SplitPolicyMLP(16, 32, 16)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    epochs = 90
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for _ in range(epochs):
        model.train()
        preds_all = model(X_tr_s)
        mse_loss = F.mse_loss(preds_all, y_tr_s)
        rank_losses = [-(F.softmax(y_tr_s[s:e] / 0.08, dim=0) * F.log_softmax(preds_all[s:e] / 0.08, dim=0)).sum() for s, e in tr_slices]
        loss = 2.0 * mse_loss + 0.15 * torch.stack(rank_losses).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()

    model.eval()
    with torch.no_grad():
        w1, s1 = quant_hull_i8(model.fc1.weight.numpy()); b1 = model.fc1.bias.numpy()
        w2, s2 = quant_hull_i8(model.fc2.weight.numpy()); b2 = model.fc2.bias.numpy()
        w3, s3 = quant_hull_i8(model.fc3.weight.numpy()); b3 = float(model.fc3.bias.numpy()[0])

    p_cad = eval_hull_i8(cad_data[cg_va, 2:18], w1, s1, b1, w2, s2, b2, w3, s3, b3)
    p_cc0 = eval_hull_i8(cc0_data[og_va, 2:18], w1, s1, b1, w2, s2, b2, w3, s3, b3)
    cad_rec = group_topk_recall(cad_data[cg_va, 0].astype(np.int64), cad_data[cg_va, 1], p_cad)
    cc0_rec = group_topk_recall(cc0_data[og_va, 0].astype(np.int64), cc0_data[og_va, 1], p_cc0)

    stats = {
        "total_rows": int(len(cad_data) + len(cc0_data)),
        "train_groups": int(len(tr_slices)),
        "int8_val": {
            "top4_recall": round(0.5 * (cad_rec["top4_recall"] + cc0_rec["top4_recall"]), 4),
            "top4_mean_regret": round(0.5 * (cad_rec["top4_mean_regret"] + cc0_rec["top4_mean_regret"]), 5),
        },
        "cad_val": cad_rec,
        "cc0_val": cc0_rec,
    }
    print(json.dumps(stats, indent=2), flush=True)
    emit_rust_hull_policy(w1, s1, b1, w2, s2, b2, w3, s3, b3, stats)


def collect_cad_uv_hull_caches(count: int, jobs: int):
    from train_uv_policy import collect_one as collect_uv_cad
    from train_hull_policy import collect_one as collect_hull_cad

    if not CAD_UV_CACHE.exists():
        t0 = time.perf_counter()
        print(f"Caching CAD UV oracle on {count} Forma meshes (seeds 10000..{10000+count})...", flush=True)
        ml_all, el_all = [], []
        with concurrent.futures.ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = [ex.submit(collect_uv_cad, 10000 + i, True) for i in range(count)]
            for f in concurrent.futures.as_completed(futs):
                ml, el = f.result()
                ml_all.extend(ml); el_all.extend(el)
        m_data = np.array([[float(x) for x in ln.split(",")] for ln in ml_all], dtype=np.float32)
        e_data = np.array([[float(x) for x in ln.split(",")] for ln in el_all], dtype=np.float32)
        np.savez_compressed(CAD_UV_CACHE, m_data=m_data, e_data=e_data)
        print(f"Saved {CAD_UV_CACHE}: m={m_data.shape}, e={e_data.shape} in {time.perf_counter()-t0:.1f}s", flush=True)

    if not CAD_HULL_CACHE.exists():
        t0 = time.perf_counter()
        print(f"Caching CAD Hull oracle on {count} Forma meshes (seeds 10000..{10000+count})...", flush=True)
        lines = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = [ex.submit(collect_hull_cad, 10000 + i) for i in range(count)]
            for f in concurrent.futures.as_completed(futs):
                try:
                    lines.extend(f.result())
                except Exception:
                    pass
        data = np.array([[float(x) for x in ln.split(",")] for ln in lines], dtype=np.float32)
        np.savez_compressed(CAD_HULL_CACHE, data=data)
        print(f"Saved {CAD_HULL_CACHE}: shape={data.shape} in {time.perf_counter()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", type=str, default="ao,qem,uv,hull")
    ap.add_argument("--collect-cad-caches", action="store_true")
    ap.add_argument("--cad-count", type=int, default=280)
    ap.add_argument("-j", "--jobs", type=int, default=min(10, os.cpu_count() or 4))
    args = ap.parse_args()

    if args.collect_cad_caches:
        collect_cad_uv_hull_caches(args.cad_count, args.jobs)
        return

    wanted = {p.strip().lower() for p in args.policies.split(",") if p.strip()}
    if "ao" in wanted:
        train_ao_hybrid()
    if "qem" in wanted:
        train_qem_hybrid()
    if "uv" in wanted:
        train_uv_hybrid()
    if "hull" in wanted:
        train_hull_hybrid()


if __name__ == "__main__":
    main()
