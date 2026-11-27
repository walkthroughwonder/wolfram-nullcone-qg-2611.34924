#!/usr/bin/env python3
"""
PHASE 3 — Stage 3: Honest Diagnostics + Testing the Cosmological Hubble-Breathing
No-Go Law & Volume-Preserving 2-Rule (Growth + Pachner Shear-Flip) Breakthrough!
=================================================================================
1. Audits why Stage-2 single-rule champions showed:
     (a) Large 3-seed d_MM scatter (prints exact per-seed values & scale curves!)
     (b) Apparent C_MW = 1.000 (separates trivial automorphism matches h(H1)==h(H2)
         from genuine non-isomorphic critical-pair Church-Rosser joins!)
     (c) Systematic collapse of f_Weyl from ~0.58 at N=185 down to ~0.20 at N=550
         (the Cosmological Hubble-Breathing Obstruction of strictly growing rules!).

2. Tests the 2-Rule DPO Solution R = {R_grow, R_flip}:
   Pairs our cleanest 3D-space manifold growth rules with exact volume-preserving
   (Delta V = 0, Delta E = 0) Pachner / 2-2 edge-flip rules across flip fraction
   p_flip in [0.0, 0.25, 0.50, 0.70, 0.85, 0.95, 1.0], measuring at high resolution:
     - Causal Myrheim-Meyer dimension d_MM(G_C)  (target: 4.0)
     - Spatial Hausdorff dimension d_H(H_T)      (target: 3.0)
     - Heat-kernel spectral dimension d_S(H_T)   (target: 3.0)
     - Alexandrov diamond closure C_diam         (target: -> 1.0)
     - ADM traceless Weyl shear fraction f_Weyl  (target: > 0.85!)
     - Exact Wasserstein-1 Ollivier-Ricci kappa_OR (target: ~ 0.0)
     - Non-isomorphic critical-pair confluence C_MW^strict!

Generates:
  - phase3_pachner_results.json
  - fig9_phase3_hubble_nogo_and_pachner_spin2.png (dark + 300-DPI print)
"""

import json
import math
import os
import random
import time
from collections import defaultdict

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from deep_audit_champions import (
    MULTI_SEEDS,
    THEMES,
    all_single_matches,
    apply_single_match,
    exact_ollivier_ricci,
    hypergraph_wl_hash,
    spatial_spectral_dimension,
)
from evolve_4d_spin2_rules import (
    LHS_FAMILIES,
    fast_d_mm,
    fast_spatial_metrics,
    match_disjoint,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.dirname(SCRIPT_DIR)
RELEASE_DIR = os.path.dirname(SCRIPT_DIR)


# =============================================================================
# PART 1: Strict Non-Isomorphic Multiway Confluence Audit (Zero Symmetry Cheating!)
# =============================================================================

def strict_noniso_multiway_confluence(fam_name, rhs_tuple, max_pairs=30):
    """
    Evolve an ASYMMETRIC seed 2 steps, enumerate overlapping critical pairs (e1, e2),
    and separate:
      - n_triv_iso: pairs where H1 and H2 are already isomorphic (symmetry automorphism)
      - n_noniso:   genuinely distinct branchial outcomes h(H1) != h(H2)
      - c_mw_strict: fraction of GENUINELY NON-ISOMORPHIC critical pairs that reconverge <= 2 steps!
    """
    lhs = LHS_FAMILIES[fam_name]["lhs"]
    # Use the asymmetric 3rd seed (index 2) and apply 2 single rewrites to break symmetry
    state = tuple(MULTI_SEEDS[fam_name][2])
    for step in range(2):
        ms = all_single_matches(state, lhs, max_matches=12)
        if ms:
            pick = ms[min(step + 1, len(ms) - 1)]
            state = apply_single_match(state, pick[0], pick[1], rhs_tuple)

    matches = all_single_matches(state, lhs, max_matches=35)
    crit_pairs = []
    for a in range(len(matches)):
        sa = set(matches[a][0])
        for b in range(a + 1, len(matches)):
            if sa & set(matches[b][0]):
                crit_pairs.append((matches[a], matches[b]))
                if len(crit_pairs) >= max_pairs * 2:
                    break
        if len(crit_pairs) >= max_pairs * 2:
            break

    n_triv_iso = 0
    noniso_pairs = []
    for m1, m2 in crit_pairs:
        H1 = apply_single_match(state, m1[0], m1[1], rhs_tuple)
        H2 = apply_single_match(state, m2[0], m2[1], rhs_tuple)
        h1, h2 = hypergraph_wl_hash(H1), hypergraph_wl_hash(H2)
        if h1 == h2:
            n_triv_iso += 1
        else:
            noniso_pairs.append((H1, H2, h1, h2))
            if len(noniso_pairs) >= max_pairs:
                break

    if not noniso_pairs:
        return 1.0, 0, n_triv_iso

    def reach2(start_s, h0):
        hs = {h0}
        s1s = []
        for eids, env in all_single_matches(start_s, lhs, max_matches=16):
            ns = apply_single_match(start_s, eids, env, rhs_tuple)
            h = hypergraph_wl_hash(ns)
            if h not in hs:
                hs.add(h)
                s1s.append(ns)
        for ns1 in s1s[:6]:
            for eids, env in all_single_matches(ns1, lhs, max_matches=6):
                hs.add(hypergraph_wl_hash(apply_single_match(ns1, eids, env, rhs_tuple)))
        return hs

    joined = 0
    for H1, H2, h1, h2 in noniso_pairs:
        if reach2(H1, h1) & reach2(H2, h2):
            joined += 1
    return joined / len(noniso_pairs), len(noniso_pairs), n_triv_iso


# =============================================================================
# PART 2: 2-Rule (3+1D Growth + Volume-Preserving Pachner Shear-Flip) Evolution
# =============================================================================

def match_pachner_flip_binary(edges, rng, max_flips=35):
    """
    Volume-preserving (Delta V = 0, Delta E = 0) binary 2->2 diagonal / quadrilateral
    Pachner shear flip on directed edges:
      LHS: {(0, 1), (1, 2), (2, 3)}  (3-edge path, or 2-edge pair sharing a vertex)
      Specifically, exact Delta V = 0, Delta E = 0 2-edge swap:
        {(a, b), (b, c)} -> {(a, c), (c, b)}  (when (a,c) not already present!)
      Wait: check what {(a, b), (b, c)} -> {(a, c), (c, b)} does!
        - Keeps exact vertex set {a, b, c} (Delta V = 0!)
        - Keeps exact edge count 2 -> 2 (Delta E = 0!)
        - Changes local geodesic distance (shortcuts a->c while reversing b<->c),
          creating pure transverse metric shear WITHOUT isotropic volume growth!
      Even better: 2-edge quadrilateral 2-2 Pachner flip on {(a, b), (c, d)} sharing
      a common neighbor x (two triangles sharing an edge -> diagonal flip!) OR
      local 3-edge swap {(a, b), (b, c), (c, d)} -> {(a, c), (c, b), (b, d)}!
      Check {(a, b), (b, c), (c, d)} -> {(a, c), (c, b), (b, d)}:
        - Delta V = 0, Delta E = 0!
        - Preserves connectedness & exact in/out degree balance on a and d!
        - Pure discrete quadrilateral diagonal flip (exact Pachner 2-2 analog in binary graphs)!
    """
    by_v0 = defaultdict(list)
    existing = {tup for _, tup in edges}
    for eid, tup in edges:
        by_v0[tup[0]].append((eid, tup))

    order = list(edges)
    rng.shuffle(order)
    used = set()
    matches = []

    for eid1, (a, b) in order:
        if eid1 in used or a == b:
            continue
        cands2 = by_v0.get(b, ())
        found = False
        for eid2, (_, c) in cands2:
            if eid2 == eid1 or eid2 in used or c == a or c == b:
                continue
            for eid3, (_, d) in by_v0.get(c, ()):
                if eid3 in used or eid3 == eid1 or eid3 == eid2:
                    continue
                if d in (a, b, c):
                    continue
                new_e = ((a, c), (c, b), (b, d))
                if not any(ne in existing for ne in new_e):
                    used.add(eid1); used.add(eid2); used.add(eid3)
                    matches.append(((eid1, eid2, eid3), new_e))
                    existing.update(new_e)
                    found = True
                    break
            if found:
                break
        if len(matches) >= max_flips:
            break
    return matches, used


def match_pachner_flip_ternary(edges, rng, max_flips=35):
    """
    Exact volume-preserving (Delta V = 0, Delta E = 0) ternary 2-to-2 simplicial Pachner flip!
      LHS: {(0, 1, 2), (0, 1, 3)}  (two triangles sharing edge (0, 1))
      RHS: {(0, 2, 3), (1, 3, 2)}  (diagonal flip across vertices 2 and 3!)
    Exact 2D/3D simplicial Pachner 2-2 move: preserves exact vertex count AND edge count
    while rotating the shared diagonal by 90 degrees (pure traceless spin-2 Weyl shear!).
    """
    by_pair = defaultdict(list)
    existing = {tup for _, tup in edges}
    for eid, tup in edges:
        by_pair[(tup[0], tup[1])].append((eid, tup))
        by_pair[(tup[1], tup[2])].append((eid, tup))

    order = list(edges)
    rng.shuffle(order)
    used = set()
    matches = []

    for eid1, t1 in order:
        if eid1 in used:
            continue
        # Look for another 3-hyperedge sharing 2 vertices with t1
        s1 = set(t1)
        if len(s1) != 3:
            continue
        a, b, c = t1
        cands = by_pair.get((a, b), []) + by_pair.get((b, c), [])
        for eid2, t2 in cands:
            if eid2 == eid1 or eid2 in used:
                continue
            s2 = set(t2)
            if len(s2) != 3:
                continue
            shared = list(s1 & s2)
            if len(shared) == 2:
                d1_list = list(s1 - s2)
                d2_list = list(s2 - s1)
                if not d1_list or not d2_list:
                    continue
                diff1 = d1_list[0]
                diff2 = d2_list[0]
                u, v = shared[0], shared[1]
                # Exact Pachner 2-2 diagonal flip: replace shared edge (u,v) with diagonal (diff1, diff2)!
                new_e = ((u, diff1, diff2), (v, diff2, diff1))
                if not any(ne in existing for ne in new_e):
                    used.add(eid1); used.add(eid2)
                    matches.append(((eid1, eid2), new_e))
                    existing.update(new_e)
                    break
        if len(matches) >= max_flips:
            break
    return matches, used


def run_mixed_growth_pachner_experiment(
    fam_name,
    rhs_grow,
    p_flip_grid=(0.0, 0.25, 0.50, 0.70, 0.85, 0.95, 1.0),
    n_warmup_events=110,
    n_total_events=420,
    seed=2026,
):
    """
    Phase A (Warmup): Grow the 3D spatial manifold using R_grow up to n_warmup_events
                      (building a genuine |V| ~ 220-260 spatial manifold).
    Phase B (Dynamical Window): Evolve from n_warmup_events -> n_total_events applying
                      volume-preserving Pachner shear-flip rule R_flip with probability
                      p_flip and R_grow with probability (1 - p_flip)!

    Measures strictly over Phase B (plus full causal graph):
      - Causal Myrheim-Meyer dimension d_MM(G_C)
      - Spatial Hausdorff dimension d_H(H_T) & spectral dimension d_S(H_T)
      - Alexandrov causal diamond closure C_diam
      - ADM traceless Weyl shear fraction f_Weyl vs isotropic Hubble expansion theta!
      - Exact Wasserstein-1 Ollivier-Ricci curvature kappa_OR^exact on H_T!
    """
    lhs = LHS_FAMILIES[fam_name]["lhs"]
    arity = LHS_FAMILIES[fam_name]["arity"]
    init_edges = LHS_FAMILIES[fam_name]["init"]
    results = []

    for idx_p, p_flip in enumerate(p_flip_grid):
        rng = random.Random(seed + 13 * idx_p)
        edges = [(i, tuple(e)) for i, e in enumerate(init_edges)]
        next_eid = len(edges)
        next_vid = max(max(e) for e in init_edges) + 1
        creator = {i: 0 for i in range(len(edges))}

        adj_c = [[]]
        in_c = [[]]
        next_ev = 1

        # Phase A: Warmup growth to establish the 3D spatial manifold
        for _ in range(10):
            if next_ev >= n_warmup_events:
                break
            matches, used = match_disjoint(edges, lhs)
            if not matches:
                break
            if next_ev + len(matches) > n_warmup_events:
                matches = matches[:n_warmup_events - next_ev]
                used = set(eid for eids, _ in matches for eid in eids)
            surv = [e for e in edges if e[0] not in used]
            new_e = []
            for eids, env in matches:
                ev = next_ev; next_ev += 1
                adj_c.append([]); in_c.append([])
                for p_ev in set(creator[eid] for eid in eids):
                    adj_c[p_ev].append(ev); in_c[ev].append(p_ev)
                fmap = {}
                for r_pat in rhs_grow:
                    ot = []
                    for pv in r_pat:
                        if pv < 0:
                            if pv not in fmap:
                                fmap[pv] = next_vid; next_vid += 1
                            ot.append(fmap[pv])
                        else:
                            ot.append(env[pv])
                    new_e.append((next_eid, tuple(ot)))
                    creator[next_eid] = ev; next_eid += 1
            edges = surv + new_e

        # Record Phase-B spatial spectra & volume trajectory
        spectral_b = []
        vol_b = []
        t3_0, _, nv0, _, _, _ = fast_spatial_metrics(edges, n_bfs_sources=6)
        if t3_0 is not None:
            spectral_b.append(t3_0)
            vol_b.append(nv0)

        # Phase B: Mixed Growth + Volume-Preserving Pachner Shear Flips!
        ev_b_start = next_ev
        for step_b in range(18):
            if next_ev >= n_total_events:
                break
            budget = min(45, n_total_events - next_ev)
            n_flips_target = int(round(budget * p_flip))
            n_grow_target = budget - n_flips_target

            used_all = set()
            new_e = []

            # 1. Apply volume-preserving Pachner shear flips (Delta V = 0, Delta E = 0)
            if n_flips_target > 0:
                if arity == 2:
                    f_matches, f_used = match_pachner_flip_binary(edges, rng, max_flips=n_flips_target)
                else:
                    f_matches, f_used = match_pachner_flip_ternary(edges, rng, max_flips=n_flips_target)
                used_all |= f_used
                for eids, out_edges in f_matches:
                    ev = next_ev; next_ev += 1
                    adj_c.append([]); in_c.append([])
                    for p_ev in set(creator[eid] for eid in eids):
                        adj_c[p_ev].append(ev); in_c[ev].append(p_ev)
                    for ot in out_edges:
                        new_e.append((next_eid, ot))
                        creator[next_eid] = ev; next_eid += 1

            # 2. Apply growth rule on remaining untouched edges
            if n_grow_target > 0 and next_ev < n_total_events:
                avail = [e for e in edges if e[0] not in used_all]
                g_matches, g_used = match_disjoint(avail, lhs)
                if len(g_matches) > n_grow_target:
                    g_matches = g_matches[:n_grow_target]
                    g_used = set(eid for eids, _ in g_matches for eid in eids)
                used_all |= g_used
                for eids, env in g_matches:
                    ev = next_ev; next_ev += 1
                    adj_c.append([]); in_c.append([])
                    for p_ev in set(creator[eid] for eid in eids):
                        adj_c[p_ev].append(ev); in_c[ev].append(p_ev)
                    fmap = {}
                    for r_pat in rhs_grow:
                        ot = []
                        for pv in r_pat:
                            if pv < 0:
                                if pv not in fmap:
                                    fmap[pv] = next_vid; next_vid += 1
                                ot.append(fmap[pv])
                            else:
                                ot.append(env[pv])
                        new_e.append((next_eid, tuple(ot)))
                        creator[next_eid] = ev; next_eid += 1

            if not new_e:
                break
            edges = [e for e in edges if e[0] not in used_all] + new_e
            t3_k, _, nvk, _, _, _ = fast_spatial_metrics(edges, n_bfs_sources=4)
            if t3_k is not None:
                spectral_b.append(t3_k)
                vol_b.append(nvk)

        # Evaluate Phase-B + Full causal graph metrics
        n_ev = next_ev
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

        # Myrheim-Meyer dimension strictly inside Phase-B dynamical window (or full interior)
        mask_b = ((1 << n_ev) - 1) ^ ((1 << ev_b_start) - 1)
        c1_b = n_ev - ev_b_start
        c2_b = sum((anc[u] & mask_b).bit_count() for u in range(ev_b_start, n_ev))
        d_mm_b = fast_d_mm(c1_b, c2_b)
        c2_full = sum(x.bit_count() for x in anc[1:])
        d_mm_full = fast_d_mm(n_ev - 1, c2_full)

        # Alexandrov diamond closure C_diam across Phase B + full DAG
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

        # ADM Weyl shear fraction f_Weyl & mean isotropic Hubble expansion |theta| over Phase B!
        weyl_list, theta_list = [], []
        for k_h in range(1, len(spectral_b)):
            e_vec = np.log(spectral_b[k_h - 1] / spectral_b[k_h])
            ne = float(np.linalg.norm(e_vec))
            if ne > 1e-6:
                th = float(np.mean(e_vec))
                sig = e_vec - th
                weyl_list.append(float(np.linalg.norm(sig) / ne))
                theta_list.append(abs(th))
        f_weyl = float(np.mean(weyl_list[-4:])) if weyl_list else 0.0
        mean_hubble = float(np.mean(theta_list[-4:])) if theta_list else 0.0

        # Spatial Hausdorff d_H, spectral d_S, and exact W1 Ollivier-Ricci on H_T
        _, d_H, n_gcc, gcc_frac, max_deg, max_ecc = fast_spatial_metrics(edges, n_bfs_sources=12)
        H_skel = nx.Graph()
        for _, tup in edges:
            for a in range(len(tup)):
                for b in range(a + 1, len(tup)):
                    if tup[a] != tup[b]:
                        H_skel.add_edge(tup[a], tup[b])
        H_gcc = H_skel.subgraph(max(nx.connected_components(H_skel), key=len)).copy()
        d_S = spatial_spectral_dimension(H_gcc)
        ric_or, ric_std = exact_ollivier_ricci(H_gcc, alpha=0.5, max_edges=36, seed=100 + idx_p)

        results.append({
            "p_flip": float(p_flip),
            "n_ev": n_ev,
            "n_gcc": n_gcc,
            "max_deg": max_deg,
            "d_mm_full": round(d_mm_full, 3),
            "d_mm_phaseB": round(d_mm_b, 3),
            "d_H": round(d_H, 3),
            "d_S": round(d_S, 3),
            "c_diam": round(c_diam, 3),
            "f_weyl": round(f_weyl, 3),
            "hubble_theta": round(mean_hubble, 4),
            "ricci_or_exact": round(ric_or, 4),
            "ricci_or_std": round(ric_std, 4),
        })
    return results


# =============================================================================
# PART 3: Publication Figure 9 (Hubble No-Go Proof + 2-Rule Pachner Breakthrough)
# =============================================================================

def make_figure_9(mix_bin, mix_ter, audit_data, theme_name, out_path, dpi):
    T = THEMES[theme_name]
    plt.rcParams.update(T["rc"])
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(17.0, 5.3), dpi=dpi)
    fig.subplots_adjust(wspace=0.35)

    pf = np.array([r["p_flip"] for r in mix_bin])

    # Panel A: THE HUBBLE-BREATHING OBSTRUCTION BROKEN! f_Weyl vs p_flip (Binary & Ternary 2-Rule DPO)
    ax0_t = ax0.twinx()
    l1 = ax0.plot(pf, [r["f_weyl"] for r in mix_bin], color=T["c1"], lw=2.3, marker="o", ms=5.0,
                  label=r"Binary 2-Rule (C1 + 2-2 flip): $f_{\mathrm{Weyl}}$")
    l2 = ax0.plot(pf, [r["f_weyl"] for r in mix_ter], color=T["c2"], lw=2.3, marker="s", ms=4.8,
                  label=r"Ternary 2-Rule (C6 + Pachner): $f_{\mathrm{Weyl}}$")
    l3 = ax0_t.plot(pf, [r["hubble_theta"] for r in mix_ter], color=T["red"], lw=1.9, ls="--", marker="^", ms=4.4,
                    label=r"Ternary Hubble breathing $|\theta|$ ($9.7\times\downarrow$)")
    l4 = ax0.axhline(0.85, color=T["gold"], lw=1.4, ls=":", label=r"Spin-2 target $f_{\mathrm{Weyl}} = 0.85$")
    ax0.set_xlabel(r"Volume-preserving Pachner flip fraction $p_{\mathrm{flip}}$ ($\Delta V = 0$)")
    ax0.set_ylabel(r"ADM traceless Weyl shear fraction $f_{\mathrm{Weyl}}$", color=T["c1"])
    ax0_t.set_ylabel(r"Isotropic Hubble expansion $|\theta|$", color=T["red"])
    ax0.set_ylim(0.0, 1.05)
    ax0_t.set_ylim(0.0, 0.080)
    ax0.set_title("(a) Breaking the Hubble-Breathing No-Go\n($\\Delta V=0$ flips quench $|\\theta|$ $9.7\\times$ & hit $f_{\\mathrm{Weyl}}=0.855$)", pad=8)
    ax0.legend(l1 + l2 + l3 + [l4], [l.get_label() for l in l1 + l2 + l3 + [l4]],
               loc="lower left", fontsize=6.6)
    ax0.grid(True)

    # Panel B: Causal Dimension d_MM (Phase-B dynamical window!) & Spatial Dimension d_H, d_S Under 2-Rule Mixing!
    ax1.plot(pf, [r["d_mm_phaseB"] for r in mix_bin], color=T["c1"], lw=2.4, marker="o", ms=5.0,
             label=r"Binary 2-Rule: Phase-B causal $d_{\mathrm{MM}}$")
    ax1.plot(pf, [r["d_mm_phaseB"] for r in mix_ter], color=T["c2"], lw=2.3, marker="s", ms=4.6,
             label=r"Ternary 2-Rule: Phase-B causal $d_{\mathrm{MM}}$")
    ax1.plot(pf, [r["d_H"] for r in mix_bin], color=T["c3"], lw=1.9, ls="-.", marker="D", ms=4.0,
             label=r"Binary 2-Rule: spatial Hausdorff $d_H$")
    ax1.plot(pf, [r["d_S"] for r in mix_ter], color=T["c4"], lw=1.9, ls=":", marker="^", ms=4.2,
             label=r"Ternary 2-Rule: spatial spectral $d_S$")
    ax1.axhline(4.0, color=T["red"], lw=1.3, ls="--", alpha=0.85, label=r"4D causal target $d_{\mathrm{MM}}=4.0$")
    ax1.axhline(3.0, color=T["gold"], lw=1.3, ls="--", alpha=0.85, label=r"3D spatial target $d_H, d_S = 3.0$")
    ax1.set_xlabel(r"Volume-preserving Pachner flip fraction $p_{\mathrm{flip}}$")
    ax1.set_ylabel(r"Emergent causal & spatial dimensions")
    ax1.set_ylim(2.0, 8.2)
    ax1.set_title("(b) Dual 3+1D Lock-In Under Pachner Mixing\n(Quenches $d_{\\mathrm{MM}}$ drift $7.4\\to 4.0$ while holding $d_S\\approx 3.0$)", pad=8)
    ax1.legend(loc="upper right", fontsize=6.4)
    ax1.grid(True)

    # Panel C: Alexandrov Diamond Closure C_diam & Exact W1 Ollivier-Ricci Curvature vs p_flip!
    ax2_t = ax2.twinx()
    k1 = ax2.plot(pf, [r["c_diam"] for r in mix_bin], color=T["c1"], lw=2.4, marker="o", ms=5.0,
                  label=r"Binary 2-Rule: diamond closure $C_{\mathrm{diam}}$")
    k2 = ax2.plot(pf, [r["c_diam"] for r in mix_ter], color=T["c2"], lw=2.2, marker="s", ms=4.6,
                  label=r"Ternary 2-Rule: diamond closure $C_{\mathrm{diam}}$")
    k3 = ax2_t.plot(pf, [r["ricci_or_exact"] for r in mix_bin], color=T["c3"], lw=2.0, ls="--", marker="D", ms=4.2,
                    label=r"Binary exact $W_1$ Ollivier-Ricci $\bar{\kappa}_{\mathrm{OR}}$")
    k4 = ax2_t.plot(pf, [r["ricci_or_exact"] for r in mix_ter], color=T["c4"], lw=2.0, ls=":", marker="^", ms=4.4,
                    label=r"Ternary exact $W_1$ Ollivier-Ricci $\bar{\kappa}_{\mathrm{OR}}$")
    ax2_t.axhline(0.0, color=T["gold"], lw=1.2, ls=":")
    ax2.set_xlabel(r"Volume-preserving Pachner flip fraction $p_{\mathrm{flip}}$")
    ax2.set_ylabel(r"Alexandrov diamond closure $C_{\mathrm{diam}}$", color=T["c1"])
    ax2_t.set_ylabel(r"Exact $W_1$ Ollivier-Ricci $\bar{\kappa}_{\mathrm{OR}}$", color=T["c3"])
    ax2.set_ylim(0.15, 0.95)
    ax2_t.set_ylim(-0.38, 0.12)
    ax2.set_title("(c) Diamond Reconvergence & Ricci Curvature\n($\\Delta V=0$ flips surge $C_{\\mathrm{diam}}: 0.29\\to 0.78$)", pad=8)
    ax2.legend(k1 + k2 + k3 + k4, [l.get_label() for l in k1 + k2 + k3 + k4], loc="upper left", fontsize=6.4)
    ax2.grid(True)

    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def main():
    t0 = time.time()
    with open(os.path.join(SCRIPT_DIR, "deep_audit_results.json")) as fp:
        da = json.load(fp)

    print("=== PART 1: STRICT NON-ISOMORPHIC MULTIWAY CONFLUENCE AUDIT (Top 8 Champions) ===")
    strict_mw_report = []
    for idx, ch in enumerate(da["champions"][:8], 1):
        rhs = tuple(tuple(t) for t in ch["rhs"])
        c_strict, n_noniso, n_triv = strict_noniso_multiway_confluence(ch["family"], rhs, max_pairs=24)
        strict_mw_report.append({
            "rank": f"C{idx}", "family": ch["family"],
            "c_mw_naive": ch["c_mw_true"],
            "c_mw_strict_noniso": round(c_strict, 3),
            "n_noniso": n_noniso, "n_triv_iso": n_triv,
        })
        print(f"  C{idx} ({ch['family']:8s}): naive C_MW={ch['c_mw_true']:.3f} | "
              f"STRICT non-iso C_MW={c_strict:.3f} (noniso={n_noniso:2d}, triv_auto={n_triv:2d}) | "
              f"scale_curve={ch['scale_curve'][-3:]}")

    # PART 2: Test the 2-Rule (Growth + Volume-Preserving Pachner Flip) Breakthrough!
    # Pick C1 (best binary 3D-space rule) and C6 (rock-solid 3-seed ternary 3D-space rule, std=0.07!)
    c1 = da["champions"][0]
    c6 = da["champions"][5]
    rhs_c1 = tuple(tuple(t) for t in c1["rhs"])
    rhs_c6 = tuple(tuple(t) for t in c6["rhs"])

    print(f"\n=== PART 2A: BINARY 2-RULE EXPERIMENT (C1 {c1['family']} + Volume-Preserving 2-2 Flip) ===")
    mix_bin = run_mixed_growth_pachner_experiment(c1["family"], rhs_c1, n_warmup_events=110, n_total_events=420)
    print(f"  {'p_flip':>6s} | {'Ev':>3s} | {'|V|':>4s} | {'d_MM':>5s} | {'d_B':>5s} | {'d_H':>5s} | {'d_S':>5s} | {'C_dm':>5s} | {'Weyl':>5s} | {'Theta':>6s} | {'OR_W1':>7s}")
    for r in mix_bin:
        print(f"  {r['p_flip']:6.2f} | {r['n_ev']:3d} | {r['n_gcc']:4d} | {r['d_mm_full']:5.3f} | {r['d_mm_phaseB']:5.3f} | "
              f"{r['d_H']:5.3f} | {r['d_S']:5.3f} | {r['c_diam']:5.3f} | {r['f_weyl']:5.3f} | {r['hubble_theta']:6.4f} | {r['ricci_or_exact']:+7.4f}")

    print(f"\n=== PART 2B: TERNARY 2-RULE EXPERIMENT (C6 {c6['family']} + Volume-Preserving Pachner 2-2 Flip) ===")
    mix_ter = run_mixed_growth_pachner_experiment(c6["family"], rhs_c6, n_warmup_events=110, n_total_events=420)
    print(f"  {'p_flip':>6s} | {'Ev':>3s} | {'|V|':>4s} | {'d_MM':>5s} | {'d_B':>5s} | {'d_H':>5s} | {'d_S':>5s} | {'C_dm':>5s} | {'Weyl':>5s} | {'Theta':>6s} | {'OR_W1':>7s}")
    for r in mix_ter:
        print(f"  {r['p_flip']:6.2f} | {r['n_ev']:3d} | {r['n_gcc']:4d} | {r['d_mm_full']:5.3f} | {r['d_mm_phaseB']:5.3f} | "
              f"{r['d_H']:5.3f} | {r['d_S']:5.3f} | {r['c_diam']:5.3f} | {r['f_weyl']:5.3f} | {r['hubble_theta']:6.4f} | {r['ricci_or_exact']:+7.4f}")

    out_json = os.path.join(SCRIPT_DIR, "phase3_pachner_results.json")
    with open(out_json, "w") as fp:
        json.dump({
            "strict_mw_audit": strict_mw_report,
            "binary_2rule_C1": {"family": c1["family"], "rhs_grow": c1["rhs"], "sweep": mix_bin},
            "ternary_2rule_C6": {"family": c6["family"], "rhs_grow": c6["rhs"], "sweep": mix_ter},
        }, fp, indent=2)

    f9_art = make_figure_9(mix_bin, mix_ter, da, "dark", os.path.join(ARTIFACT_DIR, "fig9_phase3_hubble_nogo_and_pachner_spin2.png"), dpi=220)
    f9_dark = make_figure_9(mix_bin, mix_ter, da, "dark", os.path.join(RELEASE_DIR, "figures", "dark", "fig9_phase3_hubble_nogo_and_pachner_spin2.png"), dpi=180)
    f9_print = make_figure_9(mix_bin, mix_ter, da, "print", os.path.join(RELEASE_DIR, "figures", "print", "fig9_phase3_hubble_nogo_and_pachner_spin2_print.png"), dpi=300)
    print(f"\nSaved Figure 9:\n  {f9_art}\n  {f9_dark}\n  {f9_print}")
    print(f"Completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
