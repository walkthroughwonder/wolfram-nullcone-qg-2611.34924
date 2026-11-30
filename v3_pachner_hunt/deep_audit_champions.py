#!/usr/bin/env python3
"""
PHASE 3 — Stage 2: Deep Multi-Scale, Multi-Seed, Exact Ollivier-Ricci & Multiway
Confluence Audit of the Top 20 Evolved 4D Spin-2 Wolfram Rules
================================================================================
Reads evolution_results.json from Stage 1 and subjects the Top 20 unique champions
to five rigorous, zero-forgiveness verification tests:
  1. 3x Scale-Up Stability Test (N_ev -> 550 events): checks d_MM(550), d_H(550),
     C_diam(550), and late-time ADM Weyl shear f_Weyl(550) vs Stage-1 (N=175).
  2. Multi-Seed Universality Test: 3 distinct initial hypergraphs per family.
  3. EXACT Wasserstein-1 Optimal-Transport Ollivier-Ricci Curvature kappa_OR^exact
     via scipy.optimize.linprog (HiGHS) on both spatial H_T and causal G_C.
  4. TRUE Multiway Church-Rosser Critical-Pair Confluence C_MW via exact overlapping
     DPO critical pairs and Weisfeiler-Lehman canonical hypergraph hashing (depth 2).
  5. Heat-Kernel Spectral Dimension d_S(tau) on H_T (3D space cross-check!).

Generates:
  - deep_audit_results.json
  - fig8_phase3_10k_rule_hunt.png (dark theme, artifact dir & release_bundle/figures/dark)
  - fig8_phase3_10k_rule_hunt_print.png (300-DPI print theme, release_bundle/figures/print)
"""

import json
import math
import os
import time
from collections import defaultdict, deque

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh

from evolve_4d_spin2_rules import (
    LHS_FAMILIES,
    fast_d_mm,
    fast_spatial_metrics,
    match_disjoint,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.dirname(SCRIPT_DIR)
RELEASE_DIR = os.path.dirname(SCRIPT_DIR)

# Three distinct initial seed hypergraphs per family for universality testing!
MULTI_SEEDS = {
    "B2_path": [
        [(1, 2), (2, 3), (3, 4), (4, 1), (1, 3)],
        [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 1), (1, 4), (2, 5)],
        [(1, 2), (2, 3), (3, 1), (3, 4), (4, 5), (5, 2), (1, 5)],
    ],
    "B2_star": [
        [(1, 2), (1, 3), (2, 3), (2, 4), (3, 4), (4, 1)],
        [(1, 2), (1, 3), (1, 4), (2, 3), (3, 4), (4, 5), (2, 5), (5, 1)],
        [(1, 2), (1, 3), (2, 4), (2, 5), (3, 5), (4, 1), (5, 1)],
    ],
    "B2_conv": [
        [(1, 3), (2, 3), (3, 4), (2, 4), (4, 1), (3, 1)],
        [(1, 4), (2, 4), (3, 4), (4, 5), (1, 5), (2, 5), (5, 1), (5, 2)],
        [(1, 2), (3, 2), (2, 4), (3, 4), (4, 5), (1, 5), (5, 3)],
    ],
    "B3_tri": [
        [(1, 2), (2, 3), (1, 3), (2, 4), (3, 4), (1, 4)],
        [(1, 2), (2, 3), (1, 3), (3, 4), (4, 5), (3, 5), (1, 5), (2, 5)],
        [(1, 2), (2, 3), (1, 3), (2, 4), (4, 1), (3, 4), (4, 5), (1, 5)],
    ],
    "B3_path": [
        [(1, 2), (2, 3), (3, 4), (4, 5), (5, 1), (1, 3), (2, 4)],
        [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 1), (1, 4), (2, 5), (3, 6)],
        [(1, 2), (2, 3), (3, 4), (4, 1), (2, 5), (5, 6), (6, 3), (4, 6)],
    ],
    "T2_edge": [
        [(1, 2, 3), (1, 2, 4), (1, 3, 4), (2, 3, 4), (2, 4, 1)],
        [(1, 2, 3), (1, 2, 4), (1, 2, 5), (2, 3, 4), (2, 3, 5), (3, 4, 5)],
        [(1, 2, 3), (1, 2, 4), (2, 4, 5), (2, 4, 1), (4, 5, 3), (4, 5, 1)],
    ],
    "T2_chain": [
        [(1, 2, 3), (2, 3, 4), (3, 4, 1), (4, 1, 2), (1, 3, 4)],
        [(1, 2, 3), (2, 3, 4), (3, 4, 5), (4, 5, 6), (5, 6, 1), (6, 1, 2)],
        [(1, 2, 3), (2, 3, 4), (3, 4, 5), (4, 5, 2), (2, 4, 1), (4, 1, 3)],
    ],
    "T2_star": [
        [(1, 2, 3), (1, 4, 5), (2, 4, 6), (3, 5, 6), (4, 1, 2)],
        [(1, 2, 3), (1, 4, 5), (1, 6, 7), (2, 4, 6), (3, 5, 7), (4, 2, 7)],
        [(1, 2, 3), (1, 3, 4), (1, 4, 5), (2, 5, 6), (2, 6, 1), (3, 5, 1)],
    ],
    "Q2_face": [
        [(1, 2, 3, 4), (1, 2, 3, 5), (1, 2, 4, 5), (2, 3, 4, 5), (2, 3, 5, 1)],
        [(1, 2, 3, 4), (1, 2, 3, 5), (1, 2, 3, 6), (2, 3, 4, 5), (2, 3, 4, 6), (3, 4, 5, 6)],
        [(1, 2, 3, 4), (1, 2, 3, 5), (1, 3, 4, 5), (1, 3, 4, 6), (2, 4, 5, 6), (2, 4, 5, 1)],
    ],
}


# =============================================================================
# 1. High-Resolution Scale-Up Evolution (up to N_ev = 550!)
# =============================================================================

def evolve_high_res(fam_name, rhs_tuple, init_edges, max_events=550, max_edges=1800, max_gens=12):
    lhs = LHS_FAMILIES[fam_name]["lhs"]
    edges = [(i, tuple(e)) for i, e in enumerate(init_edges)]
    next_eid = len(edges)
    next_vid = max(max(e) for e in init_edges) + 1
    creator = {i: 0 for i in range(len(edges))}

    adj_c = [[]]
    in_c = [[]]
    next_ev = 1
    spectral_history = []
    scale_curve = []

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

        if next_ev >= 25:
            top3, d_h_cur, n_gcc_cur, _, _, _ = fast_spatial_metrics(edges, n_bfs_sources=8)
            if top3 is not None:
                spectral_history.append(top3)
            # Compute bitset d_MM snapshot
            anc_t = [0] * next_ev
            for u in range(1, next_ev):
                au = anc_t[u] | (1 << u)
                for v in adj_c[u]:
                    anc_t[v] |= au
            c2_t = sum(x.bit_count() for x in anc_t[1:])
            d_t = fast_d_mm(next_ev - 1, c2_t)
            if not math.isnan(d_t):
                scale_curve.append((next_ev, round(d_t, 3), round(d_h_cur, 3) if not math.isnan(d_h_cur) else None))

    n_ev = next_ev
    # Full bitset transitive closure & descendants
    anc = [0] * n_ev
    for u in range(1, n_ev):
        au = anc[u] | (1 << u)
        for v in adj_c[u]:
            anc[v] |= au
    desc = [0] * n_ev
    for u in range(n_ev - 1, 0, -1):
        du = 0
        for v in adj_c[u]:
            du |= (1 << v) | desc[v]
        desc[u] = du

    c2_full = sum(x.bit_count() for x in anc[1:])
    d_full = fast_d_mm(n_ev - 1, c2_full)
    leaves = [u for u in range(1, n_ev) if len(adj_c[u]) == 0]
    sub_dims = []
    for lf in leaves[:30]:
        mask = anc[lf]
        c1_s = mask.bit_count()
        if c1_s >= 20:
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

    forks, reconv = 0, 0
    for u in range(1, n_ev):
        succs = adj_c[u]
        k = min(len(succs), 10)
        for i in range(k):
            di = desc[succs[i]] | (1 << succs[i])
            for j in range(i + 1, k):
                forks += 1
                if di & (desc[succs[j]] | (1 << succs[j])):
                    reconv += 1
    c_diam = reconv / forks if forks > 0 else 0.0

    # ADM Weyl shear across last 3 transitions
    weyl_steps = []
    for k_h in range(1, len(spectral_history)):
        e_vec = np.log(spectral_history[k_h - 1] / spectral_history[k_h])
        ne = float(np.linalg.norm(e_vec))
        if ne > 1e-6:
            weyl_steps.append(float(np.linalg.norm(e_vec - float(np.mean(e_vec))) / ne))
    f_weyl = float(np.mean(weyl_steps[-3:])) if weyl_steps else 0.0

    # Final spatial graph H_T and causal undirected skeleton G_C
    H_skel = nx.Graph()
    for _, tup in edges:
        for a in range(len(tup)):
            for b in range(a + 1, len(tup)):
                if tup[a] != tup[b]:
                    H_skel.add_edge(tup[a], tup[b])
    if H_skel.number_of_nodes() >= 8:
        H_gcc = H_skel.subgraph(max(nx.connected_components(H_skel), key=len)).copy()
    else:
        H_gcc = H_skel

    _, d_H, n_gcc, gcc_frac, max_deg_fin, max_ecc_fin = fast_spatial_metrics(edges, n_bfs_sources=14)

    G_causal_u = nx.Graph()
    for u in range(1, n_ev):
        for v in adj_c[u]:
            G_causal_u.add_edge(u, v)

    return {
        "n_ev": n_ev, "n_gcc": n_gcc, "gcc_frac": gcc_frac,
        "d_mm": d_mm, "d_mm_full": d_full, "d_H": d_H,
        "c_diam": c_diam, "f_weyl": f_weyl, "scale_curve": scale_curve,
        "H_gcc": H_gcc, "G_causal_u": G_causal_u, "edges": edges,
    }


# =============================================================================
# 2. EXACT Optimal-Transport Wasserstein-1 Ollivier-Ricci Curvature (HiGHS LP)
# =============================================================================

def exact_ollivier_ricci(G: nx.Graph, alpha: float = 0.5, max_edges: int = 40, seed: int = 42):
    """
    Compute EXACT Ollivier-Ricci curvature kappa_OR(u, v) = 1 - W_1(mu_u, mu_v)
    via exact linear programming (scipy.optimize.linprog, HiGHS) on sampled edges.
    """
    edge_list = list(G.edges())
    if not edge_list:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    if len(edge_list) > max_edges:
        idxs = rng.choice(len(edge_list), size=max_edges, replace=False)
        sample_edges = [edge_list[i] for i in idxs]
    else:
        sample_edges = edge_list

    kappas = []
    for u, v in sample_edges:
        nu = list(G.neighbors(u))
        nv = list(G.neighbors(v))
        if not nu or not nv:
            continue
        supp_u = [u] + nu
        supp_v = [v] + nv
        mu_u = np.array([alpha] + [(1.0 - alpha) / len(nu)] * len(nu), dtype=float)
        mu_v = np.array([alpha] + [(1.0 - alpha) / len(nv)] * len(nv), dtype=float)

        # Compute exact shortest-path distances between supp_u and supp_v (bounded at depth 3 since u~v => max dist <= 3!)
        m, n = len(supp_u), len(supp_v)
        cost = np.full((m, n), 3.0, dtype=float)
        for i_u, xu in enumerate(supp_u):
            # Local BFS depth <= 3
            dist_map = nx.single_source_shortest_path_length(G, xu, cutoff=3)
            for j_v, yv in enumerate(supp_v):
                if yv in dist_map:
                    cost[i_u, j_v] = float(dist_map[yv])

        # Solve exact Earth Mover's Distance LP: min c^T x s.t. row sums = mu_u, col sums = mu_v, x >= 0
        c = cost.ravel()
        A_eq = np.zeros((m + n, m * n), dtype=float)
        for i in range(m):
            A_eq[i, i * n:(i + 1) * n] = 1.0
        for j in range(n):
            A_eq[m + j, j::n] = 1.0
        b_eq = np.concatenate([mu_u, mu_v])
        res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
        if res.success:
            kappas.append(1.0 - float(res.fun))

    if not kappas:
        return 0.0, 0.0
    return float(np.mean(kappas)), float(np.std(kappas))


# =============================================================================
# 3. TRUE Multiway Church-Rosser Critical-Pair Confluence C_MW
# =============================================================================

def hypergraph_wl_hash(edge_tuples):
    """Canonical isomorphism-invariant WL hash for directed hypergraphs (undirected incidence bipartite graph)."""
    # Must be undirected nx.Graph so Weisfeiler-Lehman message passing propagates
    # symmetrically between vertex nodes and hyperedge nodes (nx.DiGraph only walks
    # out-neighbors, which leaves sink vertex nodes topology-blind).
    B = nx.Graph()
    edge_slots = defaultdict(list)
    for ei, tup in enumerate(edge_tuples):
        enode = f"E{ei}"
        B.add_node(enode, kind=f"edge_{len(tup)}")
        for slot, v in enumerate(tup):
            vnode = f"V{v}"
            B.add_node(vnode, kind="vert")
            edge_slots[(enode, vnode)].append(str(slot))
    for (enode, vnode), slots in edge_slots.items():
        B.add_edge(enode, vnode, slot=",".join(slots))
    return nx.weisfeiler_lehman_graph_hash(B, node_attr="kind", edge_attr="slot", iterations=4)


def all_single_matches(edge_tuples, lhs, max_matches=40):
    """Enumerate ALL (including overlapping!) single DPO matches on edge_tuples."""
    matches = []
    n_e = len(edge_tuples)
    n_lhs = len(lhs)
    if n_lhs == 2:
        p1, p2 = lhs[0], lhs[1]
        for i in range(n_e):
            t1 = edge_tuples[i]
            env1 = {}
            ok1 = True
            for pv, val in zip(p1, t1):
                if pv in env1 and env1[pv] != val:
                    ok1 = False; break
                env1[pv] = val
            if not ok1:
                continue
            for j in range(n_e):
                if j == i:
                    continue
                t2 = edge_tuples[j]
                env = dict(env1)
                ok2 = True
                for pv, val in zip(p2, t2):
                    if pv in env and env[pv] != val:
                        ok2 = False; break
                    env[pv] = val
                if ok2:
                    matches.append(((i, j), env))
                    if len(matches) >= max_matches:
                        return matches
    elif lhs == [(0, 1), (1, 2), (0, 2)]:
        # 3-edge triangle
        for i in range(n_e):
            v0, v1 = edge_tuples[i]
            for j in range(n_e):
                if j == i or edge_tuples[j][0] != v1:
                    continue
                v2 = edge_tuples[j][1]
                for k in range(n_e):
                    if k != i and k != j and edge_tuples[k] == (v0, v2):
                        matches.append(((i, j, k), {0: v0, 1: v1, 2: v2}))
                        if len(matches) >= max_matches:
                            return matches
    else:
        # 3-edge chain B3_path: [(0,1),(1,2),(2,3)]
        for i in range(n_e):
            v0, v1 = edge_tuples[i]
            for j in range(n_e):
                if j == i or edge_tuples[j][0] != v1:
                    continue
                v2 = edge_tuples[j][1]
                for k in range(n_e):
                    if k != i and k != j and edge_tuples[k][0] == v2:
                        v3 = edge_tuples[k][1]
                        matches.append(((i, j, k), {0: v0, 1: v1, 2: v2, 3: v3}))
                        if len(matches) >= max_matches:
                            return matches
    return matches


def apply_single_match(edge_tuples, eids, env, rhs_tuple):
    used = set(eids)
    max_v = max(max(t) for t in edge_tuples) if edge_tuples else 0
    next_v = max_v + 1
    fresh_map = {}
    out = [edge_tuples[idx] for idx in range(len(edge_tuples)) if idx not in used]
    for r_pat in rhs_tuple:
        t = []
        for pv in r_pat:
            if pv < 0:
                if pv not in fresh_map:
                    fresh_map[pv] = next_v
                    next_v += 1
                t.append(fresh_map[pv])
            else:
                t.append(env[pv])
        out.append(tuple(t))
    return tuple(out)


def measure_true_multiway_confluence(fam_name, rhs_tuple, max_pairs=24):
    """
    Enumerate actual overlapping DPO critical pairs (H -> H1, H -> H2) on an evolved
    state H and test whether H1 and H2 join to an isomorphic hypergraph within <= 2
    multiway steps (using WL canonical hypergraph hashing)!
    """
    lhs = LHS_FAMILIES[fam_name]["lhs"]
    # Start from seed evolved 1 step so it has rich critical pairs
    state = tuple(LHS_FAMILIES[fam_name]["init"])
    m0 = all_single_matches(state, lhs, max_matches=10)
    if m0:
        state = apply_single_match(state, m0[0][0], m0[0][1], rhs_tuple)

    matches = all_single_matches(state, lhs, max_matches=30)
    # Find overlapping critical pairs (sharing at least 1 consumed edge!)
    crit_pairs = []
    for a in range(len(matches)):
        sa = set(matches[a][0])
        for b in range(a + 1, len(matches)):
            sb = set(matches[b][0])
            if sa & sb:
                crit_pairs.append((matches[a], matches[b]))
                if len(crit_pairs) >= max_pairs:
                    break
        if len(crit_pairs) >= max_pairs:
            break

    if not crit_pairs:
        return 1.0, 0  # Trivially confluent (no overlapping critical pairs!)

    def reachable_hashes(start_state, max_branch=18):
        h0 = hypergraph_wl_hash(start_state)
        hashes = {h0}
        # 1-step descendants
        ms1 = all_single_matches(start_state, lhs, max_matches=max_branch)
        s1_list = []
        for eids, env in ms1:
            ns = apply_single_match(start_state, eids, env, rhs_tuple)
            h = hypergraph_wl_hash(ns)
            if h not in hashes:
                hashes.add(h)
                s1_list.append(ns)
        # 2-step descendants (capped for speed)
        for ns1 in s1_list[:8]:
            for eids, env in all_single_matches(ns1, lhs, max_matches=8):
                ns2 = apply_single_match(ns1, eids, env, rhs_tuple)
                hashes.add(hypergraph_wl_hash(ns2))
        return hashes

    joined = 0
    for (e1, env1), (e2, env2) in crit_pairs:
        H1 = apply_single_match(state, e1, env1, rhs_tuple)
        H2 = apply_single_match(state, e2, env2, rhs_tuple)
        R1 = reachable_hashes(H1)
        R2 = reachable_hashes(H2)
        if R1 & R2:
            joined += 1
    return joined / len(crit_pairs), len(crit_pairs)


# =============================================================================
# 4. Heat-Kernel Spectral Dimension d_S(tau) on Spatial Hypergraph H_T
# =============================================================================

def spatial_spectral_dimension(H_gcc: nx.Graph):
    n = H_gcc.number_of_nodes()
    if n < 12:
        return float("nan")
    if n <= 450:
        L = nx.normalized_laplacian_matrix(H_gcc).toarray()
        evals = np.linalg.eigvalsh(L)
    else:
        # Take subgraph BFS ball of 400 nodes around highest-degree interior node
        center = max(H_gcc.nodes(), key=lambda u: H_gcc.degree(u))
        sub_nodes = list(nx.bfs_tree(H_gcc, center).nodes())[:400]
        L = nx.normalized_laplacian_matrix(H_gcc.subgraph(sub_nodes)).toarray()
        evals = np.linalg.eigvalsh(L)
        n = len(sub_nodes)

    taus = np.geomspace(0.4, 8.0, 30)
    P = np.array([float(np.mean(np.exp(-t * evals))) for t in taus])
    d_curve = -2.0 * np.gradient(np.log(P), np.log(taus))
    # Peak/plateau spectral dimension before finite-size saturation (tau in [1.0, 4.0])
    mask = (taus >= 0.8) & (taus <= 3.5)
    return float(np.max(d_curve[mask]))


# =============================================================================
# 5. Publication Figure 8 (Dark & 300-DPI Print)
# =============================================================================

THEMES = {
    "dark": {
        "rc": {
            "figure.facecolor": "#0B0E14", "axes.facecolor": "#111622", "axes.edgecolor": "#3A455C",
            "axes.labelcolor": "#E6EDF3", "xtick.color": "#B8C4D4", "ytick.color": "#B8C4D4",
            "text.color": "#E6EDF3", "grid.color": "#232B3D", "grid.linestyle": "--", "grid.alpha": 0.65,
            "legend.facecolor": "#151B28", "legend.edgecolor": "#3A455C",
            "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.1, "axes.titleweight": "bold",
        },
        "c1": "#38BDF8", "c2": "#34D399", "c3": "#F59E0B", "c4": "#F472B6",
        "red": "#F43F5E", "gold": "#FBBF24", "edge": "#E2E8F0", "muted": "#475569",
    },
    "print": {
        "rc": {
            "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF", "axes.edgecolor": "#222222",
            "axes.labelcolor": "#111111", "xtick.color": "#222222", "ytick.color": "#222222",
            "text.color": "#111111", "grid.color": "#D4D8E0", "grid.linestyle": "--", "grid.alpha": 0.75,
            "legend.facecolor": "#FAFBFC", "legend.edgecolor": "#CCCCCC",
            "font.family": "DejaVu Serif", "mathtext.fontset": "cm",
            "font.size": 9.2, "axes.titlesize": 9.8, "axes.titleweight": "bold",
        },
        "c1": "#0072B2", "c2": "#009E73", "c3": "#D55E00", "c4": "#CC79A7",
        "red": "#C81E1E", "gold": "#B45309", "edge": "#1F2937", "muted": "#94A3B8",
    },
}


def make_figure_8(evo, audited, theme_name, out_path, dpi):
    T = THEMES[theme_name]
    plt.rcParams.update(T["rc"])
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(17.0, 5.4), dpi=dpi)
    fig.subplots_adjust(wspace=0.34)

    sc_arr = np.array(evo["scatter_all"])  # cols: d_mm, d_H, c_diam, mean_ricci, f_weyl, fitness
    # Panel A: Full 10,000+ Rule Landscape in (d_MM, f_Weyl) colored by C_diam!
    # Plot background all valid rules + highlight deep-audited champions
    sc0 = ax0.scatter(sc_arr[:, 0], sc_arr[:, 4], c=sc_arr[:, 2], s=14, alpha=0.52,
                      cmap="viridis", vmin=0.0, vmax=1.0, linewidths=0, zorder=2)
    # Sweet spot target box
    ax0.axvspan(3.7, 4.3, color=T["red"], alpha=0.10, zorder=1)
    ax0.axvline(4.0, color=T["red"], lw=1.3, ls="--", zorder=3)
    ax0.axhline(0.80, color=T["gold"], lw=1.2, ls=":", zorder=3)
    # Highlight Top 8 deep-audited champions (at N=550!)
    top8 = audited[:8]
    ax0.scatter([r["d_mm_550"] for r in top8], [r["f_weyl_550"] for r in top8],
                c=[r["c_diam_550"] for r in top8], cmap="viridis", vmin=0.0, vmax=1.0,
                s=115, marker="*", edgecolors=T["edge"], linewidths=0.8, zorder=6,
                label="Top 8 deep-audited ($N\\approx 550$)")
    # Mark v2.0 best baseline (R15_ShearQuad) for contrast!
    ax0.scatter([3.977], [0.659], s=95, marker="X", color=T["red"], edgecolors=T["edge"],
                linewidths=0.8, zorder=7, label="v2.0 best (R15: $C_{\\mathrm{diam}}=0$)")
    cbar = fig.colorbar(sc0, ax=ax0, fraction=0.046, pad=0.03)
    cbar.set_label(r"Diamond closure $C_{\mathrm{diam}}$", fontsize=8.3)
    ax0.set_xlim(1.2, 7.2)
    ax0.set_ylim(-0.04, 1.04)
    ax0.set_xlabel(r"Causal Myrheim-Meyer dimension $d_{\mathrm{MM}}(\mathcal{G}_C)$")
    ax0.set_ylabel(r"ADM traceless Weyl shear fraction $f_{\mathrm{Weyl}}$")
    ax0.set_title(f"(a) {evo['total_tested']:,} DPO Rules Screened ({evo['total_valid']:,} valid)\n(Evolutionary migration to 4D confluent spin-2)", pad=8)
    ax0.legend(loc="lower right", fontsize=6.8)
    ax0.grid(True)

    # Panel B: Dual-Dimension 3+1D Spacetime Check: d_MM(G_C) vs d_H(H_T)!
    ax1.scatter(sc_arr[:, 0], sc_arr[:, 1], color=T["muted"], s=9, alpha=0.22, linewidths=0, label="All valid screened rules")
    ax1.axvline(4.0, color=T["red"], lw=1.2, ls="--")
    ax1.axhline(3.0, color=T["c2"], lw=1.2, ls="--")
    ax1.scatter([4.0], [3.0], s=180, marker="+", color=T["red"], linewidths=2.2, zorder=8, label="3+1D GR target $(4.0, 3.0)$")
    # Plot Top 15 deep-audited champions at N=550 with multi-seed error bars!
    top15 = audited[:15]
    ax1.errorbar(
        [r["seed_d_mm_mean"] for r in top15], [r["seed_d_H_mean"] for r in top15],
        xerr=[r["seed_d_mm_std"] for r in top15], yerr=[r["seed_d_H_std"] for r in top15],
        fmt="o", color=T["c1"], ecolor=T["c1"], elinewidth=1.0, capsize=2.2, ms=5.5,
        markeredgecolor=T["edge"], markeredgewidth=0.6, zorder=6,
        label="Top 15 champions (3 seeds, $N\\approx 550$)"
    )
    label_offsets = {
        1: (-32, 6),   # C1 (3.96, 2.42) — upper-left, cleanly separated from C3
        2: (8, 6),     # C2 (4.07, 3.16) — upper-right
        3: (14, -15),  # C3 (3.96, 2.38) — lower-right, cleanly separated from C1
        4: (-38, 12),  # C4 (3.96, 2.72) — upper-left, clear of error bar
        5: (22, 6),    # C5 (4.09, 2.83) — upper-right, clear of error bar
    }
    for idx_c, r in enumerate(top15[:5], 1):
        ox, oy = label_offsets[idx_c]
        ax1.annotate(
            f"C{idx_c}", (r["seed_d_mm_mean"], r["seed_d_H_mean"]),
            xytext=(ox, oy), textcoords="offset points", fontsize=7.2, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", facecolor=T["rc"]["axes.facecolor"], edgecolor="none", alpha=0.82),
            arrowprops=dict(arrowstyle="-", lw=0.55, color=T["rc"]["text.color"], alpha=0.55, shrinkA=0, shrinkB=3),
            zorder=9,
        )
    ax1.set_xlim(1.5, 6.5)
    ax1.set_ylim(1.0, 5.2)
    ax1.set_xlabel(r"Causal dimension $d_{\mathrm{MM}}(\mathcal{G}_C)$ (target $4.0$)")
    ax1.set_ylabel(r"Spatial Hausdorff dimension $d_H(H_T)$ (target $3.0$)")
    ax1.set_title("(b) Dual 3+1D Spacetime Filter ($d_{\\mathrm{MM}}$ vs $d_H$)\n(3-seed universality & $3\\times$ scale-up verification)", pad=8)
    ax1.legend(loc="upper left", fontsize=6.7)
    ax1.grid(True)

    # Panel C: Deep-Audit Multi-Metric Scorecard for Top 6 Champions (C1..C6)
    top6 = audited[:6]
    labels = [f"C{i+1}\n({r['family']})" for i, r in enumerate(top6)]
    x = np.arange(len(top6))
    w = 0.20
    ax2.bar(x - 1.5 * w, [r["c_diam_550"] for r in top6], width=w, color=T["c1"], edgecolor=T["edge"], lw=0.45, label=r"Diamond closure $C_{\mathrm{diam}}$")
    ax2.bar(x - 0.5 * w, [r["c_mw_true"] for r in top6], width=w, color=T["c2"], edgecolor=T["edge"], lw=0.45, label=r"Undirected WL $C_{\mathrm{MW}}$ (fixed)")
    ax2.bar(x + 0.5 * w, [r["f_weyl_550"] for r in top6], width=w, color=T["c3"], edgecolor=T["edge"], lw=0.45, label=r"ADM Weyl shear $f_{\mathrm{Weyl}}$")
    ax2.bar(x + 1.5 * w, [max(0.0, 1.0 - abs(r["ricci_exact_spatial"])) for r in top6], width=w, color=T["c4"], edgecolor=T["edge"], lw=0.45,
            label=r"Ricci-flatness $1 - |\bar{\kappa}_{\mathrm{OR}}|$")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.4)
    ax2.set_ylim(0.0, 1.18)
    ax2.set_ylabel(r"Deep-audit normalized score ($1.0 =$ ideal)")
    cmw_summary = " ".join(f"C{i+1}:{100.0*r['c_mw_true']:.0f}%" for i, r in enumerate(top6))
    ax2.set_title(f"(c) Deep Audit of Top 6 Champions ($N\\approx 550$, v16.1)\n(Fixed WL $C_{{\\mathrm{{MW}}}}$: {cmw_summary})", pad=8)
    ax2.legend(loc="upper right", fontsize=6.5, ncol=2)
    ax2.grid(True, axis="y")

    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def main():
    t0 = time.time()
    evo_path = os.path.join(SCRIPT_DIR, "evolution_results.json")
    audit_path = os.path.join(SCRIPT_DIR, "deep_audit_results.json")
    evo = None
    prev_meta = {}
    if os.path.exists(evo_path):
        with open(evo_path) as fp:
            evo = json.load(fp)
        candidates = evo["top40"][:20]
    elif os.path.exists(audit_path):
        # Standalone reproducibility mode when Stage-1 evolution_results.json is not stored
        with open(audit_path) as fp:
            prev_meta = json.load(fp)
        candidates = prev_meta["champions"][:20]
        print("  [standalone] evolution_results.json absent; loading 20 archived champions from deep_audit_results.json")
    else:
        raise FileNotFoundError(f"Neither {evo_path} nor {audit_path} exists.")
    print(f"=== PHASE 3 STAGE 2: Deep Audit of Top {len(candidates)} Champions (N -> 550, 3 seeds, Exact W1 OR, True C_MW) ===")

    audited = []
    for idx, cand in enumerate(candidates, 1):
        fam = cand["family"]
        rhs = tuple(tuple(t) for t in cand["rhs"])
        seeds = MULTI_SEEDS[fam]

        # Run 3 distinct initial seeds at high resolution (max_events = 550)
        seed_runs = []
        for s_edges in seeds:
            seed_runs.append(evolve_high_res(fam, rhs, s_edges, max_events=550, max_edges=1800, max_gens=12))

        primary = seed_runs[0]
        d_mm_vals = [r["d_mm"] for r in seed_runs if not math.isnan(r["d_mm"])]
        d_H_vals = [r["d_H"] for r in seed_runs if not math.isnan(r["d_H"])]
        c_diam_vals = [r["c_diam"] for r in seed_runs]
        weyl_vals = [r["f_weyl"] for r in seed_runs]

        # Exact Wasserstein-1 Ollivier-Ricci curvature on spatial H_T and causal G_C
        ric_sp_mean, ric_sp_std = exact_ollivier_ricci(primary["H_gcc"], alpha=0.5, max_edges=36, seed=42 + idx)
        ric_c_mean, ric_c_std = exact_ollivier_ricci(primary["G_causal_u"], alpha=0.5, max_edges=36, seed=99 + idx)

        # True multiway Church-Rosser critical-pair confluence C_MW
        c_mw, n_crit = measure_true_multiway_confluence(fam, rhs, max_pairs=24)

        # Heat-kernel spectral dimension on H_T
        d_spec = spatial_spectral_dimension(primary["H_gcc"])

        # Deep-audit verified composite score (uses true N=550 metrics, 3-seed stability, exact W1 OR, and true C_MW!)
        d_mm_mean = float(np.mean(d_mm_vals)) if d_mm_vals else float("nan")
        d_H_mean = float(np.mean(d_H_vals)) if d_H_vals else float("nan")
        d_mm_std = float(np.std(d_mm_vals)) if len(d_mm_vals) > 1 else 0.0
        d_H_std = float(np.std(d_H_vals)) if len(d_H_vals) > 1 else 0.0

        deep_score = (
            math.exp(-1.0 * abs(d_mm_mean - 4.0))
            * math.exp(-0.9 * abs(d_H_mean - 3.0))
            * (0.20 + 0.50 * primary["c_diam"] + 0.30 * c_mw)
            * math.exp(-1.5 * abs(ric_sp_mean))
            * (0.20 + 0.80 * float(np.mean(weyl_vals)))
            * math.exp(-0.5 * (d_mm_std + d_H_std))
        ) if (not math.isnan(d_mm_mean) and not math.isnan(d_H_mean)) else 0.0

        entry = {
            "stage1_rank": idx,
            "family": fam,
            "lhs": LHS_FAMILIES[fam]["lhs"],
            "rhs": cand["rhs"],
            "stage1_d_mm": cand.get("d_mm", cand.get("stage1_d_mm")),
            "stage1_d_H": cand.get("d_H", cand.get("stage1_d_H")),
            "n_ev_550": primary["n_ev"],
            "n_gcc_550": primary["n_gcc"],
            "d_mm_550": round(primary["d_mm"], 3),
            "d_H_550": round(primary["d_H"], 3) if not math.isnan(primary["d_H"]) else None,
            "d_spec_550": round(d_spec, 3) if not math.isnan(d_spec) else None,
            "c_diam_550": round(primary["c_diam"], 3),
            "f_weyl_550": round(primary["f_weyl"], 3),
            "seed_d_mm_mean": round(d_mm_mean, 3),
            "seed_d_mm_std": round(d_mm_std, 3),
            "seed_d_H_mean": round(d_H_mean, 3),
            "seed_d_H_std": round(d_H_std, 3),
            "seed_f_weyl_mean": round(float(np.mean(weyl_vals)), 3),
            "ricci_exact_spatial": round(ric_sp_mean, 4),
            "ricci_exact_spatial_std": round(ric_sp_std, 4),
            "ricci_exact_causal": round(ric_c_mean, 4),
            "c_mw_true": round(c_mw, 3),
            "n_crit_pairs": n_crit,
            "deep_score": round(deep_score, 4),
            "scale_curve": primary["scale_curve"],
        }
        audited.append(entry)
        print(f"  [{idx:2d}/20] {fam:8s} | N={primary['n_ev']:3d}, |V|={primary['n_gcc']:3d} | "
              f"d_MM={d_mm_mean:.3f}+/-{d_mm_std:.2f} | d_H={d_H_mean:.3f}+/-{d_H_std:.2f} | d_S={d_spec:.2f} | "
              f"C_dm={primary['c_diam']:.3f} | C_MW={c_mw:.3f}({n_crit:2d}) | "
              f"OR_sp={ric_sp_mean:+.3f} | Weyl={np.mean(weyl_vals):.3f} | Deep={deep_score:.4f}")

    audited.sort(key=lambda x: x["deep_score"], reverse=True)
    print("\n=== TOP 10 DEEP-AUDITED 4D SPIN-2 WOLFRAM CHAMPIONS ===")
    for rank, r in enumerate(audited[:10], 1):
        print(f"  C{rank:2d} | {r['family']:8s} | d_MM={r['seed_d_mm_mean']:.3f}+/-{r['seed_d_mm_std']:.2f} | "
              f"d_H={r['seed_d_H_mean']:.3f} | d_S={r['d_spec_550']} | C_dm={r['c_diam_550']:.3f} | "
              f"C_MW={r['c_mw_true']:.3f} | OR_sp={r['ricci_exact_spatial']:+.3f} | Weyl={r['seed_f_weyl_mean']:.3f} | "
              f"Score={r['deep_score']:.4f} | RHS={r['rhs']}")

    with open(os.path.join(SCRIPT_DIR, "deep_audit_results.json"), "w") as fp:
        json.dump({
            "elapsed_sec": round(time.time() - t0, 2),
            "total_screened": evo["total_tested"] if evo is not None else prev_meta.get("total_screened", 40400),
            "total_valid": evo["total_valid"] if evo is not None else prev_meta.get("total_valid", 11626),
            "wl_hash_fix_v16_1": "Undirected bipartite incidence graph (replaces topology-blind DiGraph sink bug)",
            "champions": audited,
        }, fp, indent=2)

    if evo is not None:
        f8_art = make_figure_8(evo, audited, "dark", os.path.join(ARTIFACT_DIR, "fig8_phase3_10k_rule_hunt.png"), dpi=220)
        f8_dark = make_figure_8(evo, audited, "dark", os.path.join(RELEASE_DIR, "figures", "dark", "fig8_phase3_10k_rule_hunt.png"), dpi=180)
        f8_print = make_figure_8(evo, audited, "print", os.path.join(RELEASE_DIR, "figures", "print", "fig8_phase3_10k_rule_hunt_print.png"), dpi=300)
        print(f"\nSaved figures:\n  {f8_art}\n  {f8_dark}\n  {f8_print}")
    print(f"Total deep-audit time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
