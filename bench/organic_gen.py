#!/usr/bin/env python3
"""
Deterministic, zero-dependency (NumPy + Hullyeah CLI) procedural 3D organic & artist-style
mesh generator for policy evaluation and hybrid CAD+Organic micro-model distillation.

8 diverse watertight manifold families spanning genus 0/1/2, smooth double curvature,
deep organic crevices/overhangs, thin appendages, and branching concave silhouettes:
  0. sculpt_bust        — sculpted head/neck/shoulder bust with facial/harmonic ridges
  1. organic_rock       — fBm + ridge-crevice sculpted boulder with deep cavities
  2. seashell_horn      — logarithmic spiral fluted horn / ammonite curl
  3. organic_torus_knot — (p,q) torus knot tube with organic undulating ribs (genus >= 1)
  4. mushroom_flora     — curved stem + ruffled overhanging cap (deep concave underside)
  5. sculpted_amphora   — organic fluted vessel with wavy lip and curved silhouette
  6. creature_quadruped — torso + neck + head + ears + 4 limbs + tail fused via voxel_remesh
  7. tree_coral         — branching staghorn coral / organic tree fused via voxel_remesh

Strictly disjoint seed conventions:
  - Held-out organic evaluation: seeds 5000..5200
  - Organic training / distillation: seeds 20000..20400
"""
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
HULLYEAH_BIN = REPO_ROOT / "target/release/hullyeah"

FAMILIES = [
    "sculpt_bust",
    "organic_rock",
    "seashell_horn",
    "organic_torus_knot",
    "mushroom_flora",
    "sculpted_amphora",
    "creature_quadruped",
    "tree_coral",
]


def write_obj(path: Path, verts: np.ndarray, tris: np.ndarray) -> None:
    lines = ["# procedural organic mesh\n"]
    for v in verts:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
    for t in tris:
        lines.append(f"f {int(t[0]) + 1} {int(t[1]) + 1} {int(t[2]) + 1}\n")
    path.write_text("".join(lines), encoding="utf-8")


def _icosphere(subdiv: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    verts = [
        [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
        [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
        [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
    ]
    verts = [np.array(v, dtype=np.float64) / np.linalg.norm(v) for v in verts]
    tris = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    for _ in range(subdiv):
        mid_cache = {}
        new_tris = []

        def midpoint(a: int, b: int) -> int:
            k = (a, b) if a < b else (b, a)
            if k in mid_cache:
                return mid_cache[k]
            m = verts[a] + verts[b]
            m = m / np.linalg.norm(m)
            idx = len(verts)
            verts.append(m)
            mid_cache[k] = idx
            return idx

        for a, b, c in tris:
            ab = midpoint(a, b)
            bc = midpoint(b, c)
            ca = midpoint(c, a)
            new_tris.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        tris = new_tris
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32)


def _closed_lathe(n_u: int, n_v: int, eval_ring) -> Tuple[np.ndarray, np.ndarray]:
    """Closed watertight genus-0 loft from south pole to north pole."""
    verts = []
    # South pole
    p_bot = eval_ring(0.0, 0.0, pole="bot")
    verts.append(p_bot)
    for iv in range(1, n_v):
        v = iv / n_v
        for iu in range(n_u):
            u = 2.0 * math.pi * iu / n_u
            verts.append(eval_ring(u, v, pole=None))
    p_top = eval_ring(0.0, 1.0, pole="top")
    top_idx = len(verts)
    verts.append(p_top)

    tris = []
    # Bottom fan (outward CCW looking from outside -> clockwise looking from +Z)
    for iu in range(n_u):
        iu1 = (iu + 1) % n_u
        tris.append((0, 1 + iu1, 1 + iu))
    # Middle quads
    for iv in range(n_v - 2):
        r0 = 1 + iv * n_u
        r1 = 1 + (iv + 1) * n_u
        for iu in range(n_u):
            iu1 = (iu + 1) % n_u
            a, b, c, d = r0 + iu, r0 + iu1, r1 + iu1, r1 + iu
            tris.append((a, b, c))
            tris.append((a, c, d))
    # Top fan
    r_last = 1 + (n_v - 2) * n_u
    for iu in range(n_u):
        iu1 = (iu + 1) % n_u
        tris.append((r_last + iu, r_last + iu1, top_idx))
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32)


def _closed_tube(centers: np.ndarray, radii_a: np.ndarray, radii_b: np.ndarray, n_seg: int, flute_amp: float = 0.0, flute_n: int = 5, closed_loop: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Sweep a smooth parallel-transport elliptical tube; either closed loop (genus 1) or capped endpoints."""
    m = len(centers)
    tangents = np.zeros_like(centers)
    for i in range(m):
        p_prev = centers[(i - 1) % m] if closed_loop else centers[max(0, i - 1)]
        p_next = centers[(i + 1) % m] if closed_loop else centers[min(m - 1, i + 1)]
        t = p_next - p_prev
        nrm = np.linalg.norm(t)
        tangents[i] = t / max(nrm, 1e-9)

    # Parallel transport frame
    ref = np.array([0.0, 0.0, 1.0]) if abs(tangents[0, 2]) < 0.85 else np.array([1.0, 0.0, 0.0])
    n0 = np.cross(tangents[0], ref)
    n0 /= max(np.linalg.norm(n0), 1e-9)
    normals = [n0]
    for i in range(1, m):
        v = np.cross(tangents[i - 1], tangents[i])
        s = np.linalg.norm(v)
        c = float(np.clip(np.dot(tangents[i - 1], tangents[i]), -1.0, 1.0))
        prev_n = normals[-1]
        if s > 1e-8:
            axis = v / s
            ang = math.atan2(s, c)
            # Rodrigues rotation
            nn = prev_n * math.cos(ang) + np.cross(axis, prev_n) * math.sin(ang) + axis * np.dot(axis, prev_n) * (1.0 - math.cos(ang))
        else:
            nn = prev_n
        nn = nn - tangents[i] * np.dot(nn, tangents[i])
        nn /= max(np.linalg.norm(nn), 1e-9)
        normals.append(nn)

    # Close twist seam on closed loops
    twist_step = 0.0
    if closed_loop:
        n_end = normals[-1]
        b0 = np.cross(tangents[0], normals[0])
        ang_err = math.atan2(float(np.dot(n_end, b0)), float(np.dot(n_end, normals[0])))
        twist_step = -ang_err / m

    verts = []
    for i in range(m):
        t = tangents[i]
        n = normals[i]
        b = np.cross(t, n)
        tw = twist_step * i
        for j in range(n_seg):
            ang = 2.0 * math.pi * j / n_seg + tw
            flute = 1.0 + flute_amp * math.cos(flute_n * ang + 0.3 * i)
            ca, sa = math.cos(ang), math.sin(ang)
            p = centers[i] + (n * (radii_a[i] * ca) + b * (radii_b[i] * sa)) * flute
            verts.append(p)

    tris = []
    ring_pairs = m if closed_loop else m - 1
    for i in range(ring_pairs):
        r0 = i * n_seg
        r1 = ((i + 1) % m) * n_seg
        for j in range(n_seg):
            j1 = (j + 1) % n_seg
            a, b_i, c_i, d = r0 + j, r0 + j1, r1 + j1, r1 + j
            tris.append((a, c_i, b_i))
            tris.append((a, d, c_i))

    if not closed_loop:
        c0 = len(verts)
        verts.append(centers[0] - tangents[0] * (radii_a[0] * 0.25))
        c1 = len(verts)
        verts.append(centers[-1] + tangents[-1] * (radii_a[-1] * 0.25))
        for j in range(n_seg):
            j1 = (j + 1) % n_seg
            tris.append((c0, j, j1))
            r_last = (m - 1) * n_seg
            tris.append((c1, r_last + j1, r_last + j))

    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32)


def _capsule_mesh(p0: np.ndarray, p1: np.ndarray, r0: float, r1: float, n_seg: int = 12, n_rings: int = 7) -> Tuple[np.ndarray, np.ndarray]:
    ts = np.linspace(0.0, 1.0, n_rings)
    centers = p0[None, :] * (1.0 - ts[:, None]) + p1[None, :] * ts[:, None]
    # Tapered hemispherical caps at ends
    radii = r0 * (1.0 - ts) + r1 * ts
    radii[0] *= 0.35
    radii[-1] *= 0.35
    return _closed_tube(centers, radii, radii, n_seg, closed_loop=False)


def _fuse_soup_with_hullyeah(verts_list, tris_list, out_path: Path, res: int = 38, target_tris: int = 1600) -> None:
    all_v = []
    all_t = []
    off = 0
    for v, t in zip(verts_list, tris_list):
        all_v.append(v)
        all_t.append(t + off)
        off += len(v)
    V = np.vstack(all_v)
    T = np.vstack(all_t)
    with tempfile.TemporaryDirectory(prefix="hy_org_fuse_") as td:
        raw = Path(td) / "soup.obj"
        write_obj(raw, V, T)
        pipe = (
            f'| voxel_remesh(res={res}, smooth=2, project=true) '
            f'| keep_largest(1) | fix_normals() | normalize(height=1.5, center=true, ground=true) '
            f'| decimate(tris={target_tris})'
        )
        p = subprocess.run(
            [str(HULLYEAH_BIN), "eval", "--in", str(raw), "--out", str(out_path), "-e", pipe],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if p.returncode != 0 or not out_path.exists():
            raise RuntimeError(f"voxel fuse failed: {p.stderr or p.stdout}")


def generate_organic_mesh(seed: int, out_path: Path) -> Tuple[str, Path]:
    rng = np.random.default_rng(seed)
    fam = FAMILIES[seed % len(FAMILIES)]

    if fam == "sculpt_bust":
        h = float(rng.uniform(1.3, 1.9))
        shoulder_w = float(rng.uniform(0.42, 0.58))
        head_r = float(rng.uniform(0.20, 0.27))
        nose_amp = float(rng.uniform(0.035, 0.07))
        brow_amp = float(rng.uniform(0.015, 0.035))
        twist = float(rng.uniform(-0.35, 0.35))
        ph = float(rng.uniform(0.0, 2.0 * math.pi))

        def eval_ring(u: float, v: float, pole=None):
            if pole == "bot":
                return np.array([0.0, 0.0, 0.0])
            if pole == "top":
                return np.array([0.0, 0.0, h])
            z = v * h
            # Smooth profile: plinth -> shoulders -> neck pinch -> cranial dome
            if v < 0.12:
                r = 0.28 + 0.06 * math.sin(v / 0.12 * math.pi * 0.5)
            elif v < 0.42:
                t = (v - 0.12) / 0.30
                r = 0.34 + (shoulder_w - 0.34) * math.sin(t * math.pi)
            elif v < 0.56:
                t = (v - 0.42) / 0.14
                r = 0.14 + 0.18 * (0.5 + 0.5 * math.cos(t * math.pi))
            else:
                t = (v - 0.56) / 0.44
                r = head_r * math.sin(max(0.04, t) * math.pi) ** 0.72 + 0.05 * (1.0 - t)
            uu = u + twist * v
            # Elliptical shoulders vs head
            ax = 1.0 + (0.45 if 0.15 < v < 0.46 else 0.08)
            ay = 0.68 if 0.15 < v < 0.46 else 1.08
            # Facial ridges (nose, brow, ears)
            face_mask = math.exp(-((v - 0.76) / 0.09) ** 2)
            nose = nose_amp * face_mask * max(0.0, math.cos(uu)) ** 8
            brow = brow_amp * math.exp(-((v - 0.83) / 0.04) ** 2) * max(0.0, math.cos(uu)) ** 3
            ears = 0.045 * math.exp(-((v - 0.77) / 0.05) ** 2) * (math.sin(uu) ** 6)
            clay = 0.014 * math.sin(5 * uu + ph) * math.sin(9 * v) + 0.008 * math.cos(7 * uu - 6 * v)
            rr = max(0.02, r + nose + brow + ears + clay)
            return np.array([rr * ax * math.cos(uu), rr * ay * math.sin(uu), z])

        V, T = _closed_lathe(32, 26, eval_ring)
        write_obj(out_path, V, T)

    elif fam == "organic_rock":
        V, T = _icosphere(subdiv=3)
        freqs = rng.uniform(1.8, 4.8, size=(5, 3))
        phases = rng.uniform(0.0, 2.0 * math.pi, size=5)
        amps = np.array([0.24, 0.13, 0.075, 0.04, 0.022]) * rng.uniform(0.75, 1.25)
        scale_xyz = rng.uniform(0.75, 1.35, size=3)
        disp = np.ones(len(V), dtype=np.float64)
        for k in range(5):
            arg = V @ freqs[k] + phases[k]
            # Mix smooth fBm + ridged crevice noise for organic cavities
            w = np.sin(arg) if k % 2 == 0 else (1.0 - np.abs(np.sin(arg))) * 2.0 - 1.0
            disp += amps[k] * w
        V = V * disp[:, None] * scale_xyz[None, :]
        # Gently flatten bottom for realistic grounded rock
        zmin = V[:, 2].min()
        zmax = V[:, 2].max()
        cut = zmin + 0.14 * (zmax - zmin)
        V[:, 2] = np.maximum(V[:, 2], cut)
        V[:, 2] -= V[:, 2].min()
        write_obj(out_path, V, T)

    elif fam == "seashell_horn":
        turns = float(rng.uniform(1.1, 2.2))
        n_rings = 48
        ts = np.linspace(0.0, 1.0, n_rings)
        ang = ts * turns * 2.0 * math.pi
        growth = float(rng.uniform(1.5, 2.4))
        spiral_r = 0.12 * np.exp(growth * ts)
        lift = float(rng.uniform(0.25, 0.75)) * ts * (0.4 + 0.6 * ts)
        centers = np.column_stack([spiral_r * np.cos(ang), spiral_r * np.sin(ang), lift])
        ra = 0.04 + 0.16 * (ts ** 1.35)
        rb = ra * float(rng.uniform(0.7, 1.15))
        flute_n = int(rng.integers(5, 11))
        V, T = _closed_tube(centers, ra, rb, n_seg=16, flute_amp=float(rng.uniform(0.05, 0.14)), flute_n=flute_n, closed_loop=False)
        write_obj(out_path, V, T)

    elif fam == "organic_torus_knot":
        pq_choices = [(2, 3), (3, 2), (2, 5), (3, 4), (1, 3)]
        p_k, q_k = pq_choices[int(rng.integers(0, len(pq_choices)))]
        m = 72
        ts = np.linspace(0.0, 2.0 * math.pi, m, endpoint=False)
        R = 0.65
        r_minor = float(rng.uniform(0.22, 0.34))
        c_q = np.cos(q_k * ts)
        s_q = np.sin(q_k * ts)
        rad = R + r_minor * c_q
        centers = np.column_stack([rad * np.cos(p_k * ts), rad * np.sin(p_k * ts), r_minor * s_q * float(rng.uniform(0.8, 1.3))])
        base_tube = float(rng.uniform(0.09, 0.14))
        pulse = 1.0 + float(rng.uniform(0.15, 0.32)) * np.sin(int(rng.integers(3, 8)) * ts)
        ra = base_tube * pulse
        rb = ra * float(rng.uniform(0.75, 1.25))
        V, T = _closed_tube(centers, ra, rb, n_seg=14, flute_amp=float(rng.uniform(0.04, 0.12)), flute_n=int(rng.integers(4, 8)), closed_loop=True)
        write_obj(out_path, V, T)

    elif fam == "mushroom_flora":
        h = float(rng.uniform(1.1, 1.7))
        cap_r = float(rng.uniform(0.48, 0.76))
        stem_r = float(rng.uniform(0.10, 0.17))
        bend_x = float(rng.uniform(-0.18, 0.18))
        bend_y = float(rng.uniform(-0.14, 0.14))
        ruffle_n = int(rng.integers(5, 10))
        ruffle_amp = float(rng.uniform(0.04, 0.11))
        ph = float(rng.uniform(0.0, 2.0 * math.pi))

        def eval_ring(u: float, v: float, pole=None):
            if pole == "bot":
                return np.array([0.0, 0.0, 0.0])
            if pole == "top":
                return np.array([bend_x, bend_y, h])
            # v in (0, 0.50): curved stem; (0.50, 0.68): concave underside gills; (0.68, 1.0): domed cap
            if v < 0.50:
                t = v / 0.50
                z = t * (0.64 * h)
                r = stem_r * (1.28 - 0.38 * math.sin(t * math.pi * 0.85))
                cx = bend_x * (t ** 1.6)
                cy = bend_y * (t ** 1.6)
            elif v < 0.68:
                t = (v - 0.50) / 0.18
                # Flaring outward and slightly dipping down -> deep overhanging cavity!
                z = (0.64 - 0.09 * math.sin(t * math.pi * 0.7)) * h + ruffle_amp * 0.4 * t * math.cos(ruffle_n * u + ph)
                r = stem_r * 0.92 + (cap_r - stem_r * 0.92) * (t ** 0.85)
                r *= 1.0 + ruffle_amp * t * math.sin(ruffle_n * u + ph)
                cx, cy = bend_x, bend_y
            else:
                t = (v - 0.68) / 0.32
                ang = t * math.pi * 0.5
                z = (0.58 + 0.42 * math.sin(ang)) * h + ruffle_amp * 0.35 * (1.0 - t) * math.cos(ruffle_n * u + ph)
                r = cap_r * math.cos(ang) * (1.0 + ruffle_amp * (1.0 - t) * math.sin(ruffle_n * u + ph))
                cx, cy = bend_x, bend_y
            return np.array([cx + r * math.cos(u), cy + r * math.sin(u), z])

        V, T = _closed_lathe(34, 28, eval_ring)
        write_obj(out_path, V, T)

    elif fam == "sculpted_amphora":
        h = float(rng.uniform(1.2, 1.8))
        belly_r = float(rng.uniform(0.36, 0.52))
        neck_r = float(rng.uniform(0.12, 0.20))
        rim_r = float(rng.uniform(0.24, 0.36))
        flute_n = int(rng.integers(6, 13))
        flute_amp = float(rng.uniform(0.03, 0.08))
        twist = float(rng.uniform(-0.8, 0.8))

        def eval_ring(u: float, v: float, pole=None):
            if pole == "bot":
                return np.array([0.0, 0.0, 0.0])
            if pole == "top":
                return np.array([0.0, 0.0, h * 0.88])
            if v < 0.78:
                t = v / 0.78
                z = t * h
                # Smooth amphora profile: foot -> wide belly -> pinched neck -> flared rim
                belly = belly_r * math.sin(t * math.pi) ** 0.75
                neck_pinch = 1.0 - 0.55 * math.exp(-((t - 0.76) / 0.14) ** 2)
                rim_flare = rim_r * max(0.0, (t - 0.78) / 0.22) ** 1.5
                r = max(0.06, (0.18 + belly) * neck_pinch + rim_flare)
                r *= 1.0 + flute_amp * math.sin(flute_n * (u + twist * t)) * math.sin(t * math.pi)
            else:
                # Fold inward slightly into recessed organic mouth cavity!
                t = (v - 0.78) / 0.22
                z = h * (1.0 - 0.12 * t)
                r = max(0.02, (neck_r + 0.10) * (1.0 - t))
            return np.array([r * math.cos(u), r * math.sin(u), z])

        V, T = _closed_lathe(32, 28, eval_ring)
        write_obj(out_path, V, T)

    elif fam == "creature_quadruped":
        vs, ts_l = [], []
        body_len = float(rng.uniform(0.75, 1.10))
        body_r = float(rng.uniform(0.20, 0.28))
        leg_h = float(rng.uniform(0.45, 0.70))
        leg_r = float(rng.uniform(0.065, 0.095))
        # Torso
        v, t = _capsule_mesh(np.array([-body_len * 0.5, 0.0, leg_h]), np.array([body_len * 0.5, 0.0, leg_h + 0.05]), body_r * 0.92, body_r, 14, 8)
        vs.append(v); ts_l.append(t)
        # Neck + Head + Snout
        neck_top = np.array([body_len * 0.62, 0.0, leg_h + float(rng.uniform(0.32, 0.50))])
        v, t = _capsule_mesh(np.array([body_len * 0.42, 0.0, leg_h + 0.06]), neck_top, body_r * 0.58, body_r * 0.48, 12, 6)
        vs.append(v); ts_l.append(t)
        head_tip = neck_top + np.array([float(rng.uniform(0.22, 0.34)), 0.0, float(rng.uniform(-0.08, 0.04))])
        v, t = _capsule_mesh(neck_top, head_tip, body_r * 0.62, body_r * 0.34, 12, 6)
        vs.append(v); ts_l.append(t)
        # Two ears / horns
        for sgn in (-1.0, 1.0):
            ear_base = neck_top + np.array([-0.02, sgn * 0.10, 0.08])
            ear_tip = ear_base + np.array([float(rng.uniform(-0.08, 0.05)), sgn * float(rng.uniform(0.08, 0.16)), float(rng.uniform(0.16, 0.28))])
            v, t = _capsule_mesh(ear_base, ear_tip, 0.055, 0.025, 10, 5)
            vs.append(v); ts_l.append(t)
        # 4 articulated legs (upper + lower bend)
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                hip = np.array([sx * body_len * 0.38, sy * body_r * 0.62, leg_h - 0.04])
                knee = np.array([hip[0] + float(rng.uniform(-0.08, 0.08)), hip[1] * 1.08, leg_h * 0.50])
                foot = np.array([hip[0] + float(rng.uniform(-0.06, 0.06)), hip[1] * 1.05, 0.0])
                v, t = _capsule_mesh(hip, knee, leg_r * 1.15, leg_r * 0.90, 10, 5)
                vs.append(v); ts_l.append(t)
                v, t = _capsule_mesh(knee, foot, leg_r * 0.90, leg_r * 0.72, 10, 5)
                vs.append(v); ts_l.append(t)
        # Curved tail
        t0 = np.array([-body_len * 0.48, 0.0, leg_h + 0.02])
        t1 = t0 + np.array([-0.24, float(rng.uniform(-0.14, 0.14)), float(rng.uniform(-0.05, 0.22))])
        t2 = t1 + np.array([-0.20, float(rng.uniform(-0.16, 0.16)), float(rng.uniform(0.08, 0.28))])
        v, t = _capsule_mesh(t0, t1, 0.07, 0.05, 10, 5)
        vs.append(v); ts_l.append(t)
        v, t = _capsule_mesh(t1, t2, 0.05, 0.03, 10, 5)
        vs.append(v); ts_l.append(t)
        _fuse_soup_with_hullyeah(vs, ts_l, out_path, res=36, target_tris=1500)

    else:  # tree_coral
        vs, ts_l = [], []
        trunk_h = float(rng.uniform(0.45, 0.70))
        trunk_r = float(rng.uniform(0.11, 0.16))
        p0 = np.array([0.0, 0.0, 0.0])
        p1 = np.array([float(rng.uniform(-0.08, 0.08)), float(rng.uniform(-0.08, 0.08)), trunk_h])
        v, t = _capsule_mesh(p0, p1, trunk_r * 1.25, trunk_r * 0.85, 12, 6)
        vs.append(v); ts_l.append(t)
        n_branches = int(rng.integers(4, 7))
        for bi in range(n_branches):
            az = 2.0 * math.pi * bi / n_branches + float(rng.uniform(-0.28, 0.28))
            el = float(rng.uniform(0.45, 0.95))
            blen = float(rng.uniform(0.42, 0.68))
            mid = p1 + np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)]) * blen
            v, t = _capsule_mesh(p1, mid, trunk_r * 0.72, trunk_r * 0.45, 10, 5)
            vs.append(v); ts_l.append(t)
            # Fork into 2 sub-branches
            for sgn in (-1.0, 1.0):
                az2 = az + sgn * float(rng.uniform(0.35, 0.75))
                el2 = float(rng.uniform(0.40, 1.10))
                blen2 = float(rng.uniform(0.28, 0.48))
                tip = mid + np.array([math.cos(az2) * math.cos(el2), math.sin(az2) * math.cos(el2), math.sin(el2)]) * blen2
                v, t = _capsule_mesh(mid, tip, trunk_r * 0.45, trunk_r * 0.24, 8, 5)
                vs.append(v); ts_l.append(t)
        _fuse_soup_with_hullyeah(vs, ts_l, out_path, res=36, target_tris=1500)

    return fam, out_path


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="hy_org_smoke_") as td:
        for i in range(len(FAMILIES)):
            fam, p = generate_organic_mesh(5000 + i, Path(td) / f"{i}.obj")
            out = subprocess.check_output([str(HULLYEAH_BIN), "inspect", "--json", str(p)], text=True)
            print(f"{fam:20} -> {out.strip()[:140]}")
