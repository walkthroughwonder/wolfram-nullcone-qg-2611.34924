#!/usr/bin/env python3
"""
PHASE 3 — Stage 1: 40,000-Rule Parallel Evolutionary Hunt for 4D Spin-2 Wolfram Rules
=====================================================================================
Screens >40,000 unique, non-degenerate finite DPO hypergraph rewriting rules across
9 connected multi-edge LHS topologies (binary, ternary, and quaternary 4-simplex)
using 14-core multiprocessing, exact bitset DAG reachability, strict anti-hub /
manifold-diameter geometry filters, and 24-generation Pareto + elitist evolution:

  Physical Manifold & Non-Degeneracy Filters (eliminating star-hub impostors):
    - RHS must NOT retain full LHS verbatim (prevents frozen-core hair-budding)
    - Spatial GCC fraction >= 0.80, |V_GCC| >= 24, causal events >= 40
    - Anti-hub local degree bound: max_deg <= min(26, 0.25 * |V_GCC|)
    - Non-collapsed spatial extent: BFS eccentricity >= 4 (true multi-scale balls!)

  Five Simultaneous 3+1D Vacuum Spin-2 Objectives:
    (1) Causal Myrheim-Meyer dimension   d_MM(G_C) -> 4.0  (low generational drift)
    (2) Spatial Hausdorff dimension      d_H(H_T)  -> 3.0  (genuine 3+1D spacetime)
    (3) Alexandrov diamond closure       C_diam    -> 1.0  (reconverging causal forks)
    (4) Vacuum Ricci-flat overlap proxy  |kappa|   -> 0.0
    (5) Coordinate-free ADM Weyl shear   f_Weyl    -> 1.0  (spin-0 suppression)
"""

import json
import math
import os
import random
import time
from collections import defaultdict, deque
from multiprocessing import Pool

# Prevent OpenBLAS/Accelerate thread oversubscription under 14-core multiprocessing
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
from scipy.sparse import csr_matrix, eye as sp_eye
from scipy.sparse.linalg import eigsh
from scipy.special import gamma as sp_gamma

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

_D_GRID = np.linspace(1.01, 9.50, 850)
_F2_GRID = np.array([
    float(sp_gamma(d + 1.0) * sp_gamma(d / 2.0) / (4.0 * sp_gamma(1.5 * d)))
    for d in _D_GRID
])
_F2_REV = _F2_GRID[::-1]
_D_REV = _D_GRID[::-1]


def fast_d_mm(c1: int, c2: int) -> float:
    if c1 < 6 or c2 <= 0:
        return float("nan")
    f2 = c2 / (c1 * c1)
    if f2 >= _F2_REV[-1]:
        return 1.0
    if f2 <= _F2_REV[0]:
        return 9.5
    return float(np.interp(f2, _F2_REV, _D_REV))


# =============================================================================
# 9 Connected Multi-Edge LHS Rule Families (Binary, Ternary & Quaternary 4D)
# =============================================================================

LHS_FAMILIES = {
    "B2_path": {
        "lhs": [(0, 1), (1, 2)],
        "arity": 2,
        "n_vars": 3,
        "init": [(1, 2), (2, 3), (3, 4), (4, 1), (1, 3)],
    },
    "B2_star": {
        "lhs": [(0, 1), (0, 2)],
        "arity": 2,
        "n_vars": 3,
        "init": [(1, 2), (1, 3), (2, 3), (2, 4), (3, 4), (4, 1)],
    },
    "B2_conv": {
        "lhs": [(0, 2), (1, 2)],
        "arity": 2,
        "n_vars": 3,
        "init": [(1, 3), (2, 3), (3, 4), (2, 4), (4, 1), (3, 1)],
    },
    "B3_tri": {
        "lhs": [(0, 1), (1, 2), (0, 2)],
        "arity": 2,
        "n_vars": 3,
        "init": [(1, 2), (2, 3), (1, 3), (2, 4), (3, 4), (1, 4)],
    },
    "B3_path": {
        "lhs": [(0, 1), (1, 2), (2, 3)],
        "arity": 2,
        "n_vars": 4,
        "init": [(1, 2), (2, 3), (3, 4), (4, 5), (5, 1), (1, 3), (2, 4)],
    },
    "T2_edge": {
        "lhs": [(0, 1, 2), (0, 1, 3)],
        "arity": 3,
        "n_vars": 4,
        "init": [(1, 2, 3), (1, 2, 4), (1, 3, 4), (2, 3, 4), (2, 4, 1)],
    },
    "T2_chain": {
        "lhs": [(0, 1, 2), (1, 2, 3)],
        "arity": 3,
        "n_vars": 4,
        "init": [(1, 2, 3), (2, 3, 4), (3, 4, 1), (4, 1, 2), (1, 3, 4)],
    },
    "T2_star": {
        "lhs": [(0, 1, 2), (0, 3, 4)],
        "arity": 3,
        "n_vars": 5,
        "init": [(1, 2, 3), (1, 4, 5), (2, 4, 6), (3, 5, 6), (4, 1, 2)],
    },
    "Q2_face": {
        "lhs": [(0, 1, 2, 3), (0, 1, 2, 4)],
        "arity": 4,
        "n_vars": 5,
        "init": [(1, 2, 3, 4), (1, 2, 3, 5), (1, 2, 4, 5), (2, 3, 4, 5), (2, 3, 5, 1)],
    },
}


def match_disjoint(edges, lhs):
    """Fast disjoint pattern matcher for 2-edge or 3-edge connected hypergraph patterns."""
    matches = []
    used = set()
    n_lhs = len(lhs)

    if n_lhs == 2:
        p1, p2 = lhs[0], lhs[1]
        shared_slot = None
        for idx_s, pv in enumerate(p2):
            if pv in p1:
                shared_slot = (idx_s, pv)
                break
        by_key = defaultdict(list)
        if shared_slot is not None:
            s_idx = shared_slot[0]
            for eid, tup in edges:
                by_key[tup[s_idx]].append((eid, tup))
        for eid1, t1 in edges:
            if eid1 in used:
                continue
            env1 = {}
            ok1 = True
            for pv, val in zip(p1, t1):
                if pv in env1 and env1[pv] != val:
                    ok1 = False
                    break
                env1[pv] = val
            if not ok1:
                continue
            cands = by_key.get(env1[shared_slot[1]], ()) if shared_slot is not None else edges
            for eid2, t2 in cands:
                if eid2 == eid1 or eid2 in used:
                    continue
                env = dict(env1)
                ok2 = True
                for pv, val in zip(p2, t2):
                    if pv in env and env[pv] != val:
                        ok2 = False
                        break
                    env[pv] = val
                if ok2:
                    used.add(eid1)
                    used.add(eid2)
                    matches.append(((eid1, eid2), env))
                    break
    elif lhs == [(0, 1), (1, 2), (0, 2)]:
        by_v0 = defaultdict(list)
        edge_lookup = defaultdict(list)
        for eid, tup in edges:
            by_v0[tup[0]].append((eid, tup))
            edge_lookup[tup].append(eid)
        for eid1, t1 in edges:
            if eid1 in used:
                continue
            v0, v1 = t1
            found = False
            for eid2, t2 in by_v0.get(v1, ()):
                if eid2 == eid1 or eid2 in used:
                    continue
                v2 = t2[1]
                for eid3 in edge_lookup.get((v0, v2), ()):
                    if eid3 != eid1 and eid3 != eid2 and eid3 not in used:
                        used.add(eid1); used.add(eid2); used.add(eid3)
                        matches.append(((eid1, eid2, eid3), {0: v0, 1: v1, 2: v2}))
                        found = True
                        break
                if found:
                    break
    else:
        # B3_path: [(0,1), (1,2), (2,3)]
        by_v0 = defaultdict(list)
        for eid, tup in edges:
            by_v0[tup[0]].append((eid, tup))
        for eid1, t1 in edges:
            if eid1 in used:
                continue
            v0, v1 = t1
            found = False
            for eid2, t2 in by_v0.get(v1, ()):
                if eid2 == eid1 or eid2 in used:
                    continue
                v2 = t2[1]
                for eid3, t3 in by_v0.get(v2, ()):
                    if eid3 != eid1 and eid3 != eid2 and eid3 not in used:
                        v3 = t3[1]
                        used.add(eid1); used.add(eid2); used.add(eid3)
                        matches.append(((eid1, eid2, eid3), {0: v0, 1: v1, 2: v2, 3: v3}))
                        found = True
                        break
                if found:
                    break
    return matches, used


def fast_spatial_metrics(edges, n_bfs_sources=6, check_manifold=False):
    """
    Build undirected spatial 1-skeleton on GCC, compute:
      - Lowest 3 nontrivial normalized Laplacian eigenvalues (ADM Weyl shear)
      - Spatial Hausdorff dimension d_H(H_T)
      - GCC size, GCC fraction, max degree, and BFS eccentricity (anti-hub filter!)
    """
    adj = defaultdict(set)
    for _, tup in edges:
        k = len(tup)
        for a in range(k):
            ua = tup[a]
            for b in range(a + 1, k):
                ub = tup[b]
                if ua != ub:
                    adj[ua].add(ub)
                    adj[ub].add(ua)
    n_total = len(adj)
    if n_total < 10:
        return None, float("nan"), n_total, 0.0, 999, 0

    visited = set()
    best_comp = []
    for node in adj:
        if node in visited:
            continue
        comp = []
        q = deque([node])
        visited.add(node)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nb in adj[cur]:
                if nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        if len(comp) > len(best_comp):
            best_comp = comp

    n_gcc = len(best_comp)
    gcc_frac = n_gcc / max(n_total, 1)
    if n_gcc < 10:
        return None, float("nan"), n_gcc, gcc_frac, 999, 0

    max_deg = max(len(adj[v]) for v in best_comp)
    if check_manifold:
        if n_gcc < 24 or gcc_frac < 0.80 or max_deg > min(26, int(0.25 * n_gcc)):
            return None, float("nan"), n_gcc, gcc_frac, max_deg, 0

    # BFS ball volumes V(r) up to r=6 & max eccentricity
    step_src = max(1, n_gcc // n_bfs_sources)
    sources = best_comp[::step_src][:n_bfs_sources]
    vol_r = np.zeros(7, dtype=float)
    max_ecc = 0
    for src in sources:
        dist = {src: 0}
        q = deque([src])
        while q:
            u = q.popleft()
            du = dist[u]
            if du > max_ecc:
                max_ecc = du
            if du >= 6:
                continue
            for nb in adj[u]:
                if nb not in dist:
                    dist[nb] = du + 1
                    q.append(nb)
        for d_val in dist.values():
            for r in range(d_val, 7):
                vol_r[r] += 1.0
    vol_r /= len(sources)

    if check_manifold and max_ecc < 4:
        return None, float("nan"), n_gcc, gcc_frac, max_deg, max_ecc

    r_valid, v_valid = [], []
    for r in (1, 2, 3, 4, 5, 6):
        if vol_r[r] > 1.05 and vol_r[r] < 0.72 * n_gcc:
            r_valid.append(r)
            v_valid.append(vol_r[r])
    if len(r_valid) >= 2:
        d_H = float(np.polyfit(np.log(r_valid), np.log(v_valid), 1)[0])
    elif vol_r[2] > vol_r[1] > 1.0:
        d_H = float(math.log(vol_r[2] / vol_r[1]) / math.log(2.0))
    else:
        d_H = float("nan")

    # Lowest 3 nontrivial eigenvalues of normalized Laplacian
    if n_gcc <= 110:
        idx_map = {v: i for i, v in enumerate(best_comp)}
        deg = np.array([len(adj[v]) for v in best_comp], dtype=float)
        inv_sqrt_d = 1.0 / np.sqrt(np.maximum(deg, 1.0))
        L = np.eye(n_gcc, dtype=float)
        for u in best_comp:
            iu = idx_map[u]
            su = inv_sqrt_d[iu]
            for v in adj[u]:
                iv = idx_map[v]
                L[iu, iv] = -su * inv_sqrt_d[iv]
        evals = np.linalg.eigvalsh(L)
        nontriv = evals[evals > 1e-7]
        top3 = nontriv[:3] if len(nontriv) >= 3 else None
    else:
        idx_map = {v: i for i, v in enumerate(best_comp)}
        rows, cols, vals = [], [], []
        deg = np.array([len(adj[v]) for v in best_comp], dtype=float)
        inv_sqrt_d = 1.0 / np.sqrt(np.maximum(deg, 1.0))
        for u in best_comp:
            iu = idx_map[u]
            rows.append(iu); cols.append(iu); vals.append(1.0)
            su = inv_sqrt_d[iu]
            for v in adj[u]:
                iv = idx_map[v]
                rows.append(iu); cols.append(iv); vals.append(-su * inv_sqrt_d[iv])
        L_sp = csr_matrix((vals, (rows, cols)), shape=(n_gcc, n_gcc))
        try:
            M_sp = 2.0 * sp_eye(n_gcc, format="csr") - L_sp
            ev_big = eigsh(M_sp, k=5, which="LA", return_eigenvectors=False, tol=1e-3, maxiter=400)
            evals = np.sort(2.0 - ev_big)
            nontriv = evals[evals > 1e-6]
            top3 = nontriv[:3] if len(nontriv) >= 3 else None
        except Exception:
            top3 = None

    return top3, d_H, n_gcc, gcc_frac, max_deg, max_ecc


def evaluate_rule(task):
    fam_name, rhs_tuple = task
    fam = LHS_FAMILIES[fam_name]
    lhs = fam["lhs"]
    init_edges = fam["init"]

    # Hard anti-degeneracy check: RHS cannot retain entire LHS verbatim!
    if set(lhs).issubset(set(rhs_tuple)):
        return None

    edges = [(i, tuple(e)) for i, e in enumerate(init_edges)]
    next_eid = len(edges)
    next_vid = max(max(e) for e in init_edges) + 1
    creator = {i: 0 for i in range(len(edges))}

    adj_c = [[]]
    in_c = [[]]
    next_ev = 1
    max_events = 185
    max_gens = 10
    max_edges = 600

    edge_snapshots = []
    ev_snapshots = []

    for gen in range(1, max_gens + 1):
        if next_ev >= max_events or len(edges) > max_edges:
            break
        matches, used = match_disjoint(edges, lhs)
        if not matches:
            break
        if next_ev + len(matches) > max_events:
            matches = matches[:max_events - next_ev]
            used = set(eid for eids, _ in matches for eid in eids)

        surviving = [e for e in edges if e[0] not in used]
        new_edges = []
        for eids, env in matches:
            ev = next_ev
            next_ev += 1
            adj_c.append([])
            in_c.append([])
            for p_ev in set(creator[eid] for eid in eids):
                adj_c[p_ev].append(ev)
                in_c[ev].append(p_ev)
            fresh_map = {}
            for r_pat in rhs_tuple:
                out_t = []
                for pv in r_pat:
                    if pv < 0:
                        if pv not in fresh_map:
                            fresh_map[pv] = next_vid
                            next_vid += 1
                        out_t.append(fresh_map[pv])
                    else:
                        out_t.append(env[pv])
                new_edges.append((next_eid, tuple(out_t)))
                creator[next_eid] = ev
                next_eid += 1
        edges = surviving + new_edges
        edge_snapshots.append(edges)
        ev_snapshots.append(next_ev)

    n_ev = next_ev
    if n_ev < 40 or len(edge_snapshots) < 3:
        return None

    # Strict manifold & anti-hub check on final state FIRST (fast early rejection!)
    top3_fin, d_H, n_gcc, gcc_frac, max_deg, max_ecc = fast_spatial_metrics(edges, n_bfs_sources=8, check_manifold=True)
    if top3_fin is None or math.isnan(d_H):
        return None

    # Compute spectra on previous 2 snapshots for genuine late-time ADM shear
    spectral_history = []
    for snap in edge_snapshots[-3:-1]:
        t3, _, _, _, _, _ = fast_spatial_metrics(snap, n_bfs_sources=2, check_manifold=False)
        if t3 is not None:
            spectral_history.append(t3)
    spectral_history.append(top3_fin)
    if len(spectral_history) < 2:
        return None

    # Exact bitset ancestor & descendant reachability on causal DAG (excluding root 0)
    anc = [0] * n_ev
    for u in range(1, n_ev):
        au = anc[u] | (1 << u)
        for v in adj_c[u]:
            anc[v] |= au

    prev_n = ev_snapshots[-2]
    c2_prev = sum((anc[u] & ((1 << prev_n) - 1)).bit_count() for u in range(1, prev_n))
    d_prev = fast_d_mm(prev_n - 1, c2_prev)
    c2_full = sum(x.bit_count() for x in anc[1:])
    d_full = fast_d_mm(n_ev - 1, c2_full)
    dim_drift = abs(d_full - d_prev) if (not math.isnan(d_full) and not math.isnan(d_prev)) else 1.0

    desc = [0] * n_ev
    for u in range(n_ev - 1, 0, -1):
        du = 0
        for v in adj_c[u]:
            du |= (1 << v) | desc[v]
        desc[u] = du

    leaves = [u for u in range(1, n_ev) if len(adj_c[u]) == 0]
    sub_dims = []
    for lf in leaves[:20]:
        mask = anc[lf]
        c1_s = mask.bit_count()
        if c1_s >= 14:
            c2_s = 0
            m_it = mask
            while m_it:
                lsb = m_it & -m_it
                node = lsb.bit_length() - 1
                c2_s += (anc[node] & mask).bit_count()
                m_it ^= lsb
            ds = fast_d_mm(c1_s, c2_s)
            if not math.isnan(ds):
                sub_dims.append(ds)
    d_mm = float(np.mean(sub_dims)) if sub_dims else d_full
    if math.isnan(d_mm):
        return None

    forks, reconv = 0, 0
    for u in range(1, n_ev):
        succs = adj_c[u]
        k = min(len(succs), 8)
        for i in range(k):
            di = desc[succs[i]] | (1 << succs[i])
            for j in range(i + 1, k):
                forks += 1
                if di & (desc[succs[j]] | (1 << succs[j])):
                    reconv += 1
    c_diam = reconv / forks if forks > 0 else 0.0

    undir = [set(adj_c[u]) | set(in_c[u]) for u in range(n_ev)]
    kappas = []
    edge_cnt = 0
    for u in range(1, n_ev):
        for v in adj_c[u]:
            nu = undir[u] - {v, 0}
            nv = undir[v] - {u, 0}
            union = nu | nv
            if union:
                kappas.append(2.0 * (len(nu & nv) / len(union)) - 0.5 * (abs(len(nu) - len(nv)) / len(union)))
                edge_cnt += 1
                if edge_cnt >= 180:
                    break
        if edge_cnt >= 180:
            break
    mean_ricci = float(np.mean(kappas)) if kappas else 0.0

    weyl_steps = []
    for k_h in range(1, len(spectral_history)):
        e_vec = np.log(spectral_history[k_h - 1] / spectral_history[k_h])
        ne = float(np.linalg.norm(e_vec))
        if ne > 1e-6:
            weyl_steps.append(float(np.linalg.norm(e_vec - float(np.mean(e_vec))) / ne))
    if not weyl_steps:
        return None
    f_weyl = float(np.mean(weyl_steps[-2:]))
    spin0_leak = math.sqrt(max(0.0, 1.0 - f_weyl ** 2))

    # Composite 3+1D Vacuum Spin-2 Fitness (balanced across all 5 targets + dimensional stability)
    s_d4 = math.exp(-1.15 * abs(d_mm - 4.0))
    s_d3 = math.exp(-1.00 * abs(d_H - 3.0))
    s_ci = 0.08 + 0.92 * c_diam
    s_ricci = math.exp(-1.80 * abs(mean_ricci))
    s_weyl = 0.08 + 0.92 * f_weyl
    s_stab = math.exp(-0.55 * min(dim_drift, 3.0))
    fitness = s_d4 * s_d3 * s_ci * s_ricci * s_weyl * s_stab

    return {
        "family": fam_name,
        "rhs": [list(t) for t in rhs_tuple],
        "events": n_ev,
        "n_gcc": n_gcc,
        "gcc_frac": round(gcc_frac, 3),
        "max_deg": max_deg,
        "max_ecc": max_ecc,
        "d_mm": round(d_mm, 3),
        "d_mm_full": round(d_full, 3),
        "d_H": round(d_H, 3),
        "dim_drift": round(dim_drift, 3),
        "c_diam": round(c_diam, 3),
        "mean_ricci": round(mean_ricci, 3),
        "f_weyl": round(f_weyl, 3),
        "spin0_leak": round(spin0_leak, 3),
        "fitness": round(fitness, 5),
    }


def random_rhs(fam_name, rng):
    fam = LHS_FAMILIES[fam_name]
    lhs_set = set(fam["lhs"])
    arity = fam["arity"]
    n_vars = fam["n_vars"]
    n_fresh = rng.choice([1, 1, 2])
    m_min = len(fam["lhs"]) + 1
    m_max = min(len(fam["lhs"]) + 4, 6)
    m = rng.randint(m_min, m_max)

    matched_pool = list(range(n_vars))
    fresh_pool = [-1] if n_fresh == 1 else [-1, -2]
    all_pool = matched_pool + fresh_pool

    for _ in range(30):
        rhs = []
        seen = set()
        for _ in range(m):
            for _ in range(15):
                tup = tuple(rng.choice(all_pool) for _ in range(arity))
                if len(set(tup)) == arity and tup not in seen:
                    seen.add(tup)
                    rhs.append(tup)
                    break
        if len(rhs) < m_min or lhs_set.issubset(seen):
            continue
        used_verts = {v for t in rhs for v in t}
        if (-1 in used_verts) and len(used_verts & set(matched_pool)) >= 2:
            if any((any(v < 0 for v in t) and any(v >= 0 for v in t)) for t in rhs):
                return tuple(sorted(rhs))
    return None


def mutate_rhs(fam_name, rhs_tuple, rng):
    fam = LHS_FAMILIES[fam_name]
    lhs_set = set(fam["lhs"])
    arity = fam["arity"]
    n_vars = fam["n_vars"]
    m_min = len(fam["lhs"]) + 1
    m_max = min(len(fam["lhs"]) + 4, 6)
    all_pool = list(range(n_vars)) + [-1, -2]

    rhs = [list(t) for t in rhs_tuple]
    op = rng.random()
    if op < 0.45:
        for _ in range(rng.choice([1, 1, 2])):
            ei = rng.randrange(len(rhs))
            si = rng.randrange(arity)
            rhs[ei][si] = rng.choice(all_pool)
    elif op < 0.65:
        ei = rng.randrange(len(rhs))
        rng.shuffle(rhs[ei])
    elif op < 0.82 and len(rhs) < m_max:
        for _ in range(15):
            cand = [rng.choice(all_pool) for _ in range(arity)]
            if len(set(cand)) == arity:
                rhs.append(cand)
                break
    elif len(rhs) > m_min:
        rhs.pop(rng.randrange(len(rhs)))

    cleaned, seen = [], set()
    for t in rhs:
        tt = tuple(t)
        if len(set(tt)) == arity and tt not in seen:
            seen.add(tt)
            cleaned.append(tt)
    if len(cleaned) < m_min or lhs_set.issubset(seen):
        return None
    used_verts = {v for t in cleaned for v in t}
    if -2 in used_verts and -1 not in used_verts:
        cleaned = [tuple(-1 if v == -2 else v for v in t) for t in cleaned]
        used_verts = {v for t in cleaned for v in t}
    if -1 not in used_verts or len(used_verts & set(range(n_vars))) < 2:
        return None
    if not any((any(v < 0 for v in t) and any(v >= 0 for v in t)) for t in cleaned):
        return None
    return tuple(sorted(cleaned))


def crossover_rhs(fam_name, r1, r2, rng):
    fam = LHS_FAMILIES[fam_name]
    lhs_set = set(fam["lhs"])
    m_min = len(fam["lhs"]) + 1
    m_max = min(len(fam["lhs"]) + 4, 6)
    pool = list(set(r1) | set(r2))
    if len(pool) < m_min:
        return None
    k = rng.randint(m_min, min(m_max, len(pool)))
    chosen = tuple(sorted(rng.sample(pool, k)))
    if lhs_set.issubset(set(chosen)):
        return None
    used_verts = {v for t in chosen for v in t}
    if -1 not in used_verts or len(used_verts & set(range(fam["n_vars"]))) < 2:
        return None
    return chosen


def is_pareto_nondominated(items):
    pts = np.array([
        [abs(r["d_mm"] - 4.0), abs(r["d_H"] - 3.0), -r["c_diam"], abs(r["mean_ricci"]), -r["f_weyl"]]
        for r in items
    ])
    n = len(items)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        if np.any(np.all(pts <= pts[i], axis=1) & np.any(pts < pts[i], axis=1)):
            keep[i] = False
    return [i for i in range(n) if keep[i]]


def main():
    t0 = time.time()
    rng = random.Random(20261127)
    n_workers = 14

    visited_keys = set()
    all_valid = []
    gen_stats = []
    fam_names = list(LHS_FAMILIES.keys())

    # Seed with v2.0 non-degenerate performers
    seeds = [
        ("B2_path", tuple(sorted([(0, -1), (-1, 2), (0, -2), (-2, 1), (-1, -2)]))),
        ("B2_path", tuple(sorted([(0, -1), (-1, -2), (-2, 2), (1, -1), (1, -2)]))),
        ("T2_chain", tuple(sorted([(0, 1, -1), (1, -1, 3), (-1, 2, 3), (0, -1, 2)]))),
        ("B2_star", tuple(sorted([(0, -1), (-1, 1), (-1, 2), (1, -2), (2, -2), (-1, -2)]))),
        ("T2_star", tuple(sorted([(0, 1, -1), (2, 3, -1), (4, -1, -2), (1, 4, -2), (0, 2, -2)]))),
    ]

    gen0_batch = []
    for k in seeds:
        if k not in visited_keys:
            visited_keys.add(k)
            gen0_batch.append(k)
    while len(gen0_batch) < 8000:
        fn = rng.choice(fam_names)
        rhs = random_rhs(fn, rng)
        if rhs is not None and (fn, rhs) not in visited_keys:
            visited_keys.add((fn, rhs))
            gen0_batch.append((fn, rhs))

    print(f"Launching 14-core manifold-filtered evolutionary 4D spin-2 hunt (Target: >40,000 unique rules across 9 LHS families)...")
    with Pool(processes=n_workers) as pool:
        res0 = [r for r in pool.map(evaluate_rule, gen0_batch, chunksize=40) if r is not None]
        all_valid.extend(res0)
        all_valid.sort(key=lambda x: x["fitness"], reverse=True)
        best = all_valid[0]
        gen_stats.append({
            "gen": 0, "tested_cum": len(visited_keys), "valid_cum": len(all_valid),
            "best_fitness": best["fitness"], "best_d_mm": best["d_mm"], "best_d_H": best["d_H"],
            "best_c_diam": best["c_diam"], "best_f_weyl": best["f_weyl"],
        })
        print(f"  Gen  0: tested={len(visited_keys):5d} | manifold_valid={len(all_valid):5d} | "
              f"best={best['fitness']:.4f} ({best['family']}: d_MM={best['d_mm']}, d_H={best['d_H']}, "
              f"C_dm={best['c_diam']}, Ric={best['mean_ricci']:+.3f}, Weyl={best['f_weyl']}, deg={best['max_deg']}, ecc={best['max_ecc']}) [{time.time()-t0:.1f}s]")

        for gen in range(1, 25):
            top_pool = all_valid[:220]
            pareto_idx = is_pareto_nondominated(all_valid[:700])
            pareto_pool = [all_valid[i] for i in pareto_idx]
            parents = top_pool + pareto_pool
            by_fam = defaultdict(list)
            for p in parents:
                by_fam[p["family"]].append(p)

            batch = []
            attempts = 0
            target_batch = 1350
            while len(batch) < target_batch and attempts < target_batch * 20:
                attempts += 1
                roll = rng.random()
                if roll < 0.65:
                    p = rng.choice(parents)
                    fn = p["family"]
                    rhs = mutate_rhs(fn, tuple(tuple(t) for t in p["rhs"]), rng)
                elif roll < 0.85:
                    fn = rng.choice(list(by_fam.keys()))
                    if len(by_fam[fn]) >= 2:
                        p1, p2 = rng.sample(by_fam[fn], 2)
                        rhs = crossover_rhs(fn, tuple(tuple(t) for t in p1["rhs"]), tuple(tuple(t) for t in p2["rhs"]), rng)
                    else:
                        rhs = random_rhs(fn, rng)
                else:
                    fn = rng.choice(fam_names)
                    rhs = random_rhs(fn, rng)
                if rhs is not None and (fn, rhs) not in visited_keys:
                    visited_keys.add((fn, rhs))
                    batch.append((fn, rhs))

            res_g = [r for r in pool.map(evaluate_rule, batch, chunksize=30) if r is not None]
            all_valid.extend(res_g)
            all_valid.sort(key=lambda x: x["fitness"], reverse=True)
            best = all_valid[0]
            gen_stats.append({
                "gen": gen, "tested_cum": len(visited_keys), "valid_cum": len(all_valid),
                "best_fitness": best["fitness"], "best_d_mm": best["d_mm"], "best_d_H": best["d_H"],
                "best_c_diam": best["c_diam"], "best_f_weyl": best["f_weyl"],
            })
            if gen in (1, 3, 6, 10, 15, 20, 24):
                print(f"  Gen {gen:2d}: tested={len(visited_keys):5d} | manifold_valid={len(all_valid):5d} | "
                      f"best={best['fitness']:.4f} ({best['family']}: d_MM={best['d_mm']}, d_H={best['d_H']}, "
                      f"C_dm={best['c_diam']}, Ric={best['mean_ricci']:+.3f}, Weyl={best['f_weyl']}, deg={best['max_deg']}, ecc={best['max_ecc']}) [{time.time()-t0:.1f}s]")

    pareto_idx = is_pareto_nondominated(all_valid[:1500])
    pareto_front = [all_valid[i] for i in pareto_idx]

    sweet_spot = [
        r for r in all_valid
        if (3.6 <= r["d_mm"] <= 4.4)
        and (2.4 <= r["d_H"] <= 3.6)
        and (r["c_diam"] >= 0.45)
        and (abs(r["mean_ricci"]) <= 0.18)
        and (r["f_weyl"] >= 0.65)
    ]
    ultra_sweet = [
        r for r in all_valid
        if (3.75 <= r["d_mm"] <= 4.25)
        and (2.6 <= r["d_H"] <= 3.4)
        and (r["c_diam"] >= 0.60)
        and (abs(r["mean_ricci"]) <= 0.12)
        and (r["f_weyl"] >= 0.80)
    ]

    print(f"\n=== 40,000-RULE MANIFOLD-FILTERED HUNT COMPLETE in {time.time()-t0:.1f}s ===")
    print(f"  Total unique DPO rules tested   : {len(visited_keys):,}")
    print(f"  Manifold-valid rules (no hubs!) : {len(all_valid):,}")
    print(f"  Pareto-optimal frontier size    : {len(pareto_front)}")
    print(f"  Rules in 4D Spin-2 Sweet Spot   : {len(sweet_spot)}")
    print(f"  Rules in ULTRA Sweet Spot       : {len(ultra_sweet)}")
    print("\nTop 18 Non-Degenerate 3+1D Spin-2 Champions:")
    print(f"  {'#':>2s} | {'Fam':8s} | {'Ev':>3s} | {'|V|':>3s} | {'Deg':>3s} | {'Ecc':>3s} | {'d_MM':>5s} | {'d_H':>5s} | {'C_dm':>5s} | {'Ric':>6s} | {'Weyl':>5s} | {'Fit':>6s} | RHS")
    for idx, r in enumerate(all_valid[:18], 1):
        print(f"  {idx:2d} | {r['family']:8s} | {r['events']:3d} | {r['n_gcc']:3d} | {r['max_deg']:3d} | {r['max_ecc']:3d} | "
              f"{r['d_mm']:5.3f} | {r['d_H']:5.3f} | {r['c_diam']:5.3f} | {r['mean_ricci']:+6.3f} | {r['f_weyl']:5.3f} | "
              f"{r['fitness']:6.4f} | {r['rhs']}")

    # Subsample scatter to max 6000 representative points (+ all top 500) so JSON stays compact & fast to plot
    if len(all_valid) > 6000:
        rest = all_valid[500:]
        step = max(1, len(rest) // 5500)
        plot_pool = all_valid[:500] + rest[::step]
    else:
        plot_pool = all_valid
    scatter_compact = [
        [r["d_mm"], r["d_H"], r["c_diam"], r["mean_ricci"], r["f_weyl"], r["fitness"]]
        for r in plot_pool
    ]

    out_data = {
        "total_tested": len(visited_keys),
        "total_valid": len(all_valid),
        "elapsed_sec": round(time.time() - t0, 2),
        "n_sweet_spot": len(sweet_spot),
        "n_ultra_sweet": len(ultra_sweet),
        "gen_stats": gen_stats,
        "top40": all_valid[:40],
        "pareto_front": pareto_front[:80],
        "scatter_cols": ["d_mm", "d_H", "c_diam", "mean_ricci", "f_weyl", "fitness"],
        "scatter_all": scatter_compact,
    }
    out_path = os.path.join(OUT_DIR, "evolution_results.json")
    with open(out_path, "w") as fp:
        json.dump(out_data, fp, indent=2)
    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()
