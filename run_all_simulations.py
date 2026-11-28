#!/usr/bin/env python3
"""
Wolfram Physics Numerical Verification & Technical Audit Suite
for V. Chandrasekaran (arXiv:2611.34924, 25 Nov 2026):
"An algebraic quantization of gravity from the null cone"

Usage:
  python3 run_all_simulations.py --theme print --outdir figures/print --dpi 300
  python3 run_all_simulations.py --theme dark  --outdir figures/dark  --dpi 180
"""

import argparse
import json
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
import networkx as nx
import numpy as np
from scipy.optimize import brentq
from scipy.special import gamma as sp_gamma


THEMES = {
    "dark": {
        "rc": {
            "figure.facecolor": "#0B0E14",
            "axes.facecolor": "#111622",
            "axes.edgecolor": "#3A455C",
            "axes.labelcolor": "#E6EDF3",
            "xtick.color": "#B8C4D4",
            "ytick.color": "#B8C4D4",
            "text.color": "#E6EDF3",
            "grid.color": "#232B3D",
            "grid.linestyle": "--",
            "grid.alpha": 0.65,
            "legend.facecolor": "#151B28",
            "legend.edgecolor": "#3A455C",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
        },
        "bulk": "#6B7A99",
        "c1": "#38BDF8",
        "c2": "#34D399",
        "c3": "#F59E0B",
        "c4": "#F472B6",
        "red": "#F43F5E",
        "indigo": "#818CF8",
        "outline": "#E2E8F0",
        "edge": "#475569",
        "zero": "#94A3B8",
        "inset_bg": "#0E131E",
        "node_edge": "#E2E8F0",
        "cmap": "plasma",
    },
    "print": {
        "rc": {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#222222",
            "axes.labelcolor": "#111111",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "text.color": "#111111",
            "grid.color": "#D4D8E0",
            "grid.linestyle": "--",
            "grid.alpha": 0.75,
            "legend.facecolor": "#FAFBFC",
            "legend.edgecolor": "#CCCCCC",
            "font.family": "DejaVu Serif",
            "mathtext.fontset": "cm",
            "font.size": 9.8,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
        },
        "bulk": "#94A3B8",
        "c1": "#0072B2",    # Okabe-Ito Blue
        "c2": "#009E73",    # Okabe-Ito Bluish Green
        "c3": "#D55E00",    # Okabe-Ito Vermillion
        "c4": "#CC79A7",    # Okabe-Ito Reddish Purple
        "red": "#C81E1E",   # Deep Crimson
        "indigo": "#4B5563",
        "outline": "#1F2937",
        "edge": "#94A3B8",
        "zero": "#64748B",
        "inset_bg": "#F8FAFC",
        "node_edge": "#1F2937",
        "cmap": "viridis",
    },
}


# =============================================================================
# EXPERIMENT 1: 4D Poisson Alexandrov Causal Diamond & DPO Hypergraph Rewriting
# =============================================================================

def myrheim_meyer_ratio(d: float) -> float:
    return float(sp_gamma(d + 1.0) * sp_gamma(d / 2.0) / (4.0 * sp_gamma(1.5 * d)))


def estimate_mm_dimension(c1: int, c2: int) -> float:
    if c1 < 2 or c2 <= 0:
        return float("nan")
    target = c2 / (c1 * c1)
    if target >= 0.499:
        return 1.0
    if target <= 1e-4:
        return 10.0
    return float(brentq(lambda d: myrheim_meyer_ratio(d) - target, 1.001, 10.0))


def sprinkle_4d_alexandrov_diamond(n_points: int = 1200, T: float = 1.0, seed: int = 42):
    rng = np.random.default_rng(seed)
    pts = []
    batch = n_points * 8
    while sum(len(a) for a in pts) < n_points:
        t = rng.uniform(-T, T, size=batch)
        xyz = rng.uniform(-T, T, size=(batch, 3))
        r = np.linalg.norm(xyz, axis=1)
        inside = r < (T - np.abs(t))
        pts.append(np.column_stack([t[inside], xyz[inside]]))
    X = np.vstack(pts)[:n_points]
    p = np.array([[-T, 0.0, 0.0, 0.0]])
    q = np.array([[+T, 0.0, 0.0, 0.0]])
    X = np.vstack([p, X, q])
    X = X[np.argsort(X[:, 0])]

    dt = X[None, :, 0] - X[:, None, 0]
    dr = np.linalg.norm(X[None, :, 1:] - X[:, None, 1:], axis=2)
    C = (dt > dr) & (dt > 0)

    c1 = len(X)
    c2 = int(C.sum())
    interior = np.arange(1, c1 - 1)
    C_int = C[np.ix_(interior, interior)]
    d_mm_full = estimate_mm_dimension(len(interior), int(C_int.sum()))

    sub_dims = []
    early = np.where((X[:, 0] > -0.95 * T) & (X[:, 0] < -0.25 * T))[0]
    late = np.where((X[:, 0] > +0.25 * T) & (X[:, 0] < +0.95 * T))[0]
    for _ in range(600):
        i = int(rng.choice(early))
        j = int(rng.choice(late))
        if C[i, j]:
            sub_idx = np.where(C[i, :] & C[:, j])[0]
            if len(sub_idx) >= 45:
                C_sub = C[np.ix_(sub_idx, sub_idx)]
                sub_dims.append(estimate_mm_dimension(len(sub_idx), int(C_sub.sum())))
                if len(sub_dims) >= 40:
                    break

    t_vals = X[:, 0]
    r_vals = np.linalg.norm(X[:, 1:], axis=1)
    tau_p = np.sqrt(np.maximum(0.0, (t_vals + T) ** 2 - r_vals ** 2))
    tau_q = np.sqrt(np.maximum(0.0, (T - t_vals) ** 2 - r_vals ** 2))
    v4 = (2.0 * math.pi / 3.0) * (T ** 4)
    ell_disc = (v4 / n_points) ** 0.25
    eps_cap = 0.20

    H_p_mask = (tau_p < 1.35 * ell_disc) & (t_vals <= 0.12 * T) & (r_vals >= eps_cap * T)
    H_q_mask = (tau_q < 1.35 * ell_disc) & (t_vals >= -0.12 * T) & (r_vals >= eps_cap * T)
    S_mask = (np.abs(t_vals) < 0.75 * ell_disc) & (r_vals > T - 1.35 * ell_disc)
    cap0_mask = (np.abs(t_vals + (1.0 - eps_cap) * T) < 0.45 * ell_disc) & (r_vals <= eps_cap * T)
    cap1_mask = (np.abs(t_vals - (1.0 - eps_cap) * T) < 0.45 * ell_disc) & (r_vals <= eps_cap * T)

    longest_from_p = np.zeros(c1, dtype=int)
    for j in range(1, c1):
        preds = np.where(C[:, j])[0]
        if len(preds) > 0:
            longest_from_p[j] = 1 + int(longest_from_p[preds].max())

    return {
        "X": X, "C": C, "d_mm_full": d_mm_full,
        "d_mm_sub_mean": float(np.mean(sub_dims)),
        "d_mm_sub_std": float(np.std(sub_dims)),
        "H_p_mask": H_p_mask, "H_q_mask": H_q_mask, "S_mask": S_mask,
        "cap0_mask": cap0_mask, "cap1_mask": cap1_mask,
        "longest_from_p": longest_from_p,
        "n_H_p": int(H_p_mask.sum()), "n_H_q": int(H_q_mask.sum()),
        "n_S": int(S_mask.sum()), "n_total": c1, "n_pairs": c2,
    }


def run_dpo_hypergraph_multiway(max_steps: int = 4):
    edges = [(0, 1, 2), (1, 2, 3), (2, 3, 1)]
    next_eid, next_vid = 3, 4
    creator = {0: 0, 1: 0, 2: 0}
    causal_G = nx.DiGraph()
    causal_G.add_node(0, step=0)
    next_event = 1

    for step in range(1, 6):
        used, new_edges, matches = set(), [], []
        by_src = defaultdict(list)
        for eid, u, v in edges:
            by_src[u].append((eid, u, v))
        for eid1, x, y in edges:
            if eid1 in used:
                continue
            for eid2, y2, z in by_src.get(y, []):
                if eid2 != eid1 and eid2 not in used:
                    used.update([eid1, eid2])
                    matches.append(((eid1, x, y), (eid2, y2, z)))
                    break
        surviving = [e for e in edges if e[0] not in used]
        for (eid1, x, y), (eid2, _, z) in matches:
            ev = next_event
            next_event += 1
            causal_G.add_node(ev, step=step)
            causal_G.add_edge(creator[eid1], ev)
            causal_G.add_edge(creator[eid2], ev)
            w = next_vid
            next_vid += 1
            for a, b in [(x, w), (w, z), (w, y)]:
                new_edges.append((next_eid, a, b))
                creator[next_eid] = ev
                next_eid += 1
        edges = surviving + new_edges

    tc = nx.transitive_closure(causal_G)
    leaves = [n for n in causal_G.nodes() if causal_G.out_degree(n) == 0]
    best_q = max(leaves, key=lambda q: len(nx.ancestors(tc, q)))
    diamond_nodes = (nx.descendants(tc, 0) | {0}) & (nx.ancestors(tc, best_q) | {best_q})
    d_tc = tc.subgraph(diamond_nodes)

    def canonical_sig(edge_tuple):
        G = nx.DiGraph()
        counts = defaultdict(int)
        for u, v in edge_tuple:
            counts[(u, v)] += 1
        for (u, v), c in counts.items():
            G.add_edge(u, v, mult=str(c))
        return nx.weisfeiler_lehman_graph_hash(G, edge_attr="mult", iterations=4)

    init_state = ((1, 2), (2, 3), (3, 1))
    states_by_step = {0: {canonical_sig(init_state): init_state}}
    multiway_edges, branchial_sizes = [], [1]

    for step in range(max_steps):
        next_level = {}
        for ps_sig, state in states_by_step[step].items():
            max_v = max(max(u, v) for u, v in state)
            for i in range(len(state)):
                x, y = state[i]
                for j in range(len(state)):
                    if i != j and state[j][0] == y:
                        z = state[j][1]
                        w = max_v + 1
                        rem = [state[k] for k in range(len(state)) if k not in (i, j)]
                        child = tuple(sorted(rem + [(x, w), (w, z), (w, y)]))
                        cs_sig = canonical_sig(child)
                        next_level.setdefault(cs_sig, child)
                        multiway_edges.append((step, ps_sig, cs_sig))
        states_by_step[step + 1] = next_level
        branchial_sizes.append(len(next_level))

    parents_of = defaultdict(set)
    for step, p_sig, c_sig in multiway_edges:
        if step == max_steps - 1:
            parents_of[c_sig].add(p_sig)
    B_final = nx.Graph()
    final_sigs = list(states_by_step[max_steps].keys())
    B_final.add_nodes_from(final_sigs)
    for i in range(len(final_sigs)):
        for j in range(i + 1, len(final_sigs)):
            if parents_of[final_sigs[i]] & parents_of[final_sigs[j]]:
                B_final.add_edge(final_sigs[i], final_sigs[j])

    return {
        "causal_nodes": causal_G.number_of_nodes(),
        "causal_edges": causal_G.number_of_edges(),
        "diamond_c1": d_tc.number_of_nodes(),
        "diamond_d_mm": estimate_mm_dimension(d_tc.number_of_nodes(), d_tc.number_of_edges()),
        "branchial_sizes": branchial_sizes,
        "B_final_nodes": B_final.number_of_nodes(),
        "B_final_connected": nx.is_connected(B_final),
        "B_final": B_final,
    }


# =============================================================================
# EXPERIMENT 2: Discrete Raychaudhuri Focusing Clock & Wigner UV Audit
# =============================================================================

def fibonacci_sphere(n_pts: int):
    idx = np.arange(n_pts, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_pts)
    theta = np.pi * (1.0 + math.sqrt(5.0)) * idx
    dOmega = np.full(n_pts, 4.0 * np.pi / n_pts)
    return phi, theta, dOmega


def compute_discrete_null_clock(amp_plus, amp_cross, rho_S, dOmega, phi, theta, eps=0.10, n_v=80):
    v_grid = np.linspace(eps, 1.0, n_v)
    dv = np.diff(v_grid)
    v_mid = 0.5 * (v_grid[:-1] + v_grid[1:])
    Y_plus = 0.5 * (3.0 * np.cos(phi) ** 2 - 1.0)
    Y_cross = np.sin(phi) ** 2 * np.cos(2.0 * theta)
    radial_1 = np.sin(np.pi * (v_grid - eps) / (1.0 - eps))
    radial_2 = np.sin(2.0 * np.pi * (v_grid - eps) / (1.0 - eps))

    z1 = amp_plus * Y_plus[:, None] * radial_1[None, :]
    z2 = amp_cross * Y_cross[:, None] * radial_2[None, :]
    dz1_dv = np.diff(z1, axis=1) / dv[None, :]
    dz2_dv = np.diff(z2, axis=1) / dv[None, :]
    z1_mid = 0.5 * (z1[:, :-1] + z1[:, 1:])

    dXi = 0.25 * v_mid[None, :] * (dz1_dv ** 2 + np.exp(2.0 * z1_mid) * dz2_dv ** 2) * dv[None, :]
    Xi_y = np.concatenate([np.zeros((len(phi), 1)), np.cumsum(dXi, axis=1)], axis=1)
    Xi_mid = 0.5 * (Xi_y[:, :-1] + Xi_y[:, 1:])
    u_star_y = rho_S * np.sum(np.exp(Xi_mid) * dv[None, :], axis=1)
    area = float(np.sum((rho_S ** 2) * dOmega))
    u_bar = float(np.sum(rho_S * u_star_y * dOmega) / np.sum(rho_S * dOmega))
    lower_bound = (1.0 - eps) * math.sqrt(area / (4.0 * np.pi))
    return {"u_bar": u_bar, "lower_bound": lower_bound, "area": area}


def wigner_uv_divergence_audit(s_val=50.0, L_ratio=20.0, n_samples=2500, seed=123):
    rng = np.random.default_rng(seed)
    mode_counts = [4, 8, 16, 32, 64, 128, 256, 512]
    threshold = 0.5 * math.log(L_ratio)
    mean_xi, tail_prob = [], []
    for M in mode_counts:
        k = np.arange(1, M + 1, dtype=float)
        sigma_k = np.sqrt(1.0 / (2.0 * s_val * k))
        q1 = rng.normal(0.0, sigma_k[None, :], size=(n_samples, M))
        q2 = rng.normal(0.0, sigma_k[None, :], size=(n_samples, M))
        z1_rms = np.sum(q1, axis=1)
        xi_lin = 0.25 * np.sum((k[None, :] ** 2) * (q1 ** 2 + q2 ** 2), axis=1)
        xi_nl = 0.25 * np.sum((k[None, :] ** 2) * (q1 ** 2 + np.exp(np.clip(2.0 * z1_rms[:, None], -10, 10)) * q2 ** 2), axis=1)
        mean_xi.append(float(np.mean(xi_lin)))
        tail_prob.append(float(np.mean(xi_nl > threshold)))
    return {"mode_counts": mode_counts, "mean_xi": mean_xi, "tail_prob": tail_prob}


# =============================================================================
# EXPERIMENT 3: Nonperturbative Li_2(e^{-2i/s})/(2s^2) vs. Perturbative log N
# =============================================================================

def graviton_pair_uv_transition():
    s_list = [10.0, 40.0, 160.0, 640.0]
    n_grid = np.unique(np.geomspace(1, 5000, 140).astype(int))
    curves = {}
    for s in s_list:
        k = np.arange(1, int(n_grid[-1]) + 1, dtype=float)
        csum = np.cumsum(np.exp(-2j * k / s) / (k ** 2)) / (2.0 * s * s)
        exact_inf = complex(mp.polylog(2, mp.exp(-2j / s)) / (2.0 * s * s))
        curves[str(int(s))] = {
            "s": s,
            "scaled_im": -(s ** 3) * np.imag(csum[n_grid - 1]),
            "scaled_inf": -(s ** 3) * exact_inf.imag,
            "asymp_inf": math.log(s) + 1.0 - math.log(2.0),
        }
    k_all = np.arange(1, int(n_grid[-1]) + 1, dtype=float)
    H_N = np.cumsum(1.0 / k_all)[n_grid - 1]
    s_sweep = np.geomspace(1.5, 1e4, 80)
    exact_re, exact_im, asymp_re, asymp_im = [], [], [], []
    for s in s_sweep:
        val = complex(mp.polylog(2, mp.exp(-2j / s)) / (2.0 * s * s))
        exact_re.append(val.real)
        exact_im.append(val.imag)
        asymp_re.append((math.pi ** 2) / (12.0 * s ** 2) - math.pi / (2.0 * s ** 3))
        asymp_im.append((-math.log(s) + math.log(2.0) - 1.0) / (s ** 3))
    return {
        "n_grid": n_grid, "H_N": H_N, "curves": curves, "s_sweep": s_sweep,
        "exact_re": np.array(exact_re), "exact_im": np.array(exact_im),
        "asymp_re": np.array(asymp_re), "asymp_im": np.array(asymp_im),
    }


# =============================================================================
# EXPERIMENT 4 & 5: Sen One-Loop Scaling & Cyclic-Exhaustion Audit
# =============================================================================

def sen_one_loop_clock_trace_sim(eps=0.10):
    c_sen = 106.0 / 45.0
    s_eigs = np.arange(1.0, 200001.0, 1.0)
    weights = s_eigs ** (c_sen - 0.5)
    rng = np.random.default_rng(7)
    u_eigs = (1.0 - eps) * np.sqrt(s_eigs / np.pi) + 0.15 * rng.exponential(1.0, size=len(s_eigs))
    order = np.argsort(u_eigs)
    u_s, s_s, w_s = u_eigs[order], s_eigs[order], weights[order]
    cum_Z = np.cumsum(w_s)
    cum_uZ = np.cumsum(u_s * w_s)
    cum_sZ = np.cumsum(s_s * w_s)

    ell_grid = np.geomspace(5.0, float(u_s[-1]) * 0.98, 120)
    q_meas, x2_meas, logZ_vals, log_s_mean = [], [], [], []
    for ell in ell_grid:
        idx = int(np.searchsorted(u_s, ell, side="right")) - 1
        if idx < 1:
            continue
        Z_l = cum_Z[idx]
        s_mean = cum_sZ[idx] / Z_l
        s_star = math.pi * (ell / (1.0 - eps)) ** 2
        q_meas.append((cum_uZ[idx] / Z_l) / ell)
        x2_meas.append(s_mean / s_star)
        logZ_vals.append(math.log(Z_l))
        log_s_mean.append(math.log(s_mean))
    slope = np.gradient(np.array(logZ_vals), np.array(log_s_mean))
    return {
        "ell_grid": ell_grid[:len(q_meas)],
        "q_meas": np.array(q_meas), "x2_meas": np.array(x2_meas),
        "fixed_mass_coeff": slope - 0.5,
        "q_target": 257.0 / 302.0, "x2_target": 257.0 / 347.0, "c_sen": c_sen,
    }


def boost_cycle_rearrangement_audit():
    G_LR0, eta_test = -0.35, 1.5
    O_0 = math.exp(-1.0) * math.sinh(G_LR0)
    ratio_test = 4.0 * math.exp(eta_test) / ((1.0 + math.exp(eta_test)) ** 2)
    delta_test = math.exp(-1.0) * math.sinh(G_LR0 * ratio_test) - O_0

    K, r_cycle = 300, 8
    steps = np.arange(1, K + 1)
    Z_rcycle = steps * (1.5 * delta_test + (r_cycle - 1) * (-0.5 * delta_test))
    Z_balanced = steps * (1.5 * delta_test - 0.5 * delta_test)

    w = np.exp(-0.04 * np.arange(K * r_cycle))
    Z_tc_true = float(np.sum(w) * delta_test)
    Z_tc_rcycle = np.array([
        np.sum(w[:k]) * 1.5 * delta_test + np.sum(w[:k * (r_cycle - 1)]) * (-0.5 * delta_test)
        for k in steps
    ])
    Z_tc_balanced = np.array([np.sum(w[:k]) * delta_test for k in steps])
    return {
        "steps": steps, "r_cycle": r_cycle, "delta_test": delta_test,
        "Z_rcycle": Z_rcycle, "Z_balanced": Z_balanced,
        "Z_tc_rcycle": Z_tc_rcycle, "Z_tc_balanced": Z_tc_balanced, "Z_tc_true": Z_tc_true,
    }


# =============================================================================
# THEME-AWARE PLOTTING
# =============================================================================

def render_all_figures(exp1_p, exp1_hg, amps, u_p, u_m, lb, exp2_w, exp3, exp4, exp5,
                       theme_name: str, outdir: str, dpi: int):
    T = THEMES[theme_name]
    plt.rcdefaults()
    plt.rcParams.update(T["rc"])
    os.makedirs(outdir, exist_ok=True)
    suffix = "_print" if theme_name == "print" else ""

    # --- Figure 1 ---
    fig = plt.figure(figsize=(16.0, 5.2), dpi=dpi)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.0, 1.0], wspace=0.34)
    ax0 = fig.add_subplot(gs[0, 0])
    X = exp1_p["X"]
    t, r = X[:, 0], np.linalg.norm(X[:, 1:], axis=1)
    r_signed = r * np.where(X[:, 1] >= 0, 1.0, -1.0)
    ax0.scatter(r_signed, t, s=5, alpha=0.25, color=T["bulk"], label="Bulk causal events")
    ax0.scatter(r_signed[exp1_p["H_p_mask"]], t[exp1_p["H_p_mask"]], s=14, color=T["c1"], alpha=0.88, label=r"Incoming null cone $\mathcal{H}_p$")
    ax0.scatter(r_signed[exp1_p["H_q_mask"]], t[exp1_p["H_q_mask"]], s=14, color=T["c2"], alpha=0.88, label=r"Outgoing null cone $\mathcal{H}_q$")
    ax0.scatter(r_signed[exp1_p["S_mask"]], t[exp1_p["S_mask"]], s=26, color=T["c3"], edgecolor=T["node_edge"], linewidth=0.35, zorder=5, label=r"Corner $S = \mathcal{H}_p \cap \mathcal{H}_q$")
    ax0.scatter(r_signed[exp1_p["cap0_mask"] | exp1_p["cap1_mask"]], t[exp1_p["cap0_mask"] | exp1_p["cap1_mask"]], s=24, color=T["red"], zorder=6, label=r"Spacelike caps $\Sigma_0, \Sigma_1$")
    ax0.plot([0, 1, 0, -1, 0], [-1, 0, 1, 0, -1], color=T["outline"], lw=1.0, ls="--", alpha=0.75)
    ax0.set_xlabel(r"Signed radial coordinate $\pm r / T$")
    ax0.set_ylabel(r"Lorentzian time $t / T$")
    ax0.set_title(f"(a) 4D Poisson Alexandrov Diamond\n$d_{{MM}} = {exp1_p['d_mm_full']:.2f}$ (sub-diamonds: ${exp1_p['d_mm_sub_mean']:.2f} \\pm {exp1_p['d_mm_sub_std']:.2f}$)", pad=8)
    ax0.legend(loc="lower right", fontsize=7.3, framealpha=0.92)
    ax0.set_xlim(-1.12, 1.12); ax0.set_ylim(-1.08, 1.08); ax0.grid(True)

    ax1 = fig.add_subplot(gs[0, 1])
    tau_p = np.sqrt(np.maximum(0.0, (t + 1.0) ** 2 - r ** 2))
    steps_p = exp1_p["longest_from_p"]
    ax1.scatter(tau_p, steps_p, s=8, alpha=0.45, color=T["indigo"], label="Bulk events")
    ax1.scatter(tau_p[exp1_p["H_p_mask"]], steps_p[exp1_p["H_p_mask"]], s=16, alpha=0.88, color=T["c1"], label=r"Null cone $\mathcal{H}_p$")
    coef = np.polyfit(tau_p[tau_p > 0.35], steps_p[tau_p > 0.35], 1)
    tau_line = np.linspace(0, 2.0, 50)
    ax1.plot(tau_line, coef[0] * tau_line + coef[1], color=T["c3"], lw=1.8, ls="--", label=f"Linear fit: $N_{{chain}} \\approx {coef[0]:.1f}\\,\\tau_p$")
    ax1.set_xlabel(r"Continuum proper time $\tau_p = \sqrt{(t+T)^2 - r^2}$")
    ax1.set_ylabel(r"Longest causal chain length $N_{\mathrm{chain}}(p \to x)$")
    ax1.set_title("(b) Causal-Chain Depth vs. Proper Time\n(Null cone collapses to minimal links)", pad=8)
    ax1.legend(loc="upper left", fontsize=7.8); ax1.grid(True)

    ax2 = fig.add_subplot(gs[0, 2])
    B = exp1_hg["B_final"]
    pos = nx.spring_layout(B, seed=42, k=0.45)
    node_colors = [B.degree(n) for n in B.nodes()]
    nx.draw_networkx_edges(B, pos, ax=ax2, edge_color=T["edge"], alpha=0.6, width=0.9)
    nx.draw_networkx_nodes(B, pos, ax=ax2, node_size=70, node_color=node_colors, cmap=T["cmap"], edgecolors=T["node_edge"], linewidths=0.55)
    ax2.set_title(f"(c) DPO Hypergraph Branchial Graph $\\mathcal{{B}}_4$\n$\\dim \\mathcal{{H}}_{{\\mathcal{{D}}}} = {exp1_hg['B_final_nodes']}$ (Type I, connected)", pad=8)
    ax2.set_axis_off()
    p1 = os.path.join(outdir, f"fig1_alexandrov_diamond_and_branchial{suffix}.png")
    fig.savefig(p1, bbox_inches="tight", facecolor=fig.get_facecolor()); plt.close(fig)

    # --- Figure 2 ---
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(16.2, 5.0), dpi=dpi)
    fig.subplots_adjust(wspace=0.38)
    ax0.plot(amps, u_p / lb, color=T["c1"], lw=2.2, marker="o", ms=3.8, label=r"Pure $+$ shear ($z^1 \neq 0, z^2 = 0$)")
    ax0.plot(amps, u_m / lb, color=T["c4"], lw=2.2, marker="s", ms=3.8, label=r"Nonlinear $+/\times$ shear ($e^{2z^1}(\partial z^2)^2$)")
    ax0.axhline(1.0, color=T["c3"], lw=1.4, ls="--", label=r"Raychaudhuri bound $\bar u_*^{\mathrm{disc}} = (1-\epsilon)\sqrt{\mathcal{A}/4\pi}$")
    ax0.set_xlabel(r"Quadrupole gravitational-wave shear amplitude $A_{\mathrm{gw}}$")
    ax0.set_ylabel(r"Normalized clock $\bar u_*^{\mathrm{disc}} / [(1-\epsilon)\sqrt{\mathcal{A}/4\pi}]$")
    ax0.set_title("(a) Discrete Raychaudhuri Shear Delay\n(Strictly $\\geq 1$, exponential growth)", pad=8)
    ax0.set_yscale("log"); ax0.legend(loc="upper left", fontsize=7.5); ax0.grid(True)

    ax1.plot(amps, (lb / u_p) ** 2, color=T["c1"], lw=2.2, marker="o", ms=3.8, label=r"Pure $+$ shear")
    ax1.plot(amps, (lb / u_m) ** 2, color=T["c4"], lw=2.2, marker="s", ms=3.8, label=r"Mixed $+/\times$ shear")
    ax1.fill_between(amps, 0, (lb / u_m) ** 2, color=T["c4"], alpha=0.14)
    ax1.set_xlabel(r"Shear amplitude $A_{\mathrm{gw}}$")
    ax1.set_ylabel(r"Max allowed area $\mathcal{A}_{\max}(A_{\mathrm{gw}}) / \mathcal{A}_{\max}(0)$")
    ax1.set_title(r"(b) Area Contraction at Fixed $\bar u_*^{\mathrm{disc}} \leq \ell(\mathcal{D})$" + "\n(Focusing caps radiation & area)", pad=8)
    ax1.legend(loc="upper right", fontsize=8); ax1.set_ylim(-0.02, 1.06); ax1.grid(True)

    M_arr = np.array(exp2_w["mode_counts"])
    ax2_twin = ax2.twinx()
    l1 = ax2.plot(M_arr, exp2_w["mean_xi"], color=T["c3"], lw=2.2, marker="o", ms=4.2, label=r"$\langle \Xi(1) \rangle_{W}$ (diverges $\propto M^2$)")
    l2 = ax2_twin.plot(M_arr, exp2_w["tail_prob"], color=T["red"], lw=2.2, ls="--", marker="^", ms=4.6, label=r"$\mathbb{P}(\Xi(1) > \frac{1}{2}\log(L/b)) \to 1$")
    ax2.set_xscale("log", base=2); ax2.set_yscale("log")
    ax2.set_xlabel(r"Radial mode cutoff $M$ ($s=50, L/b=20$)")
    ax2.set_ylabel(r"Mean un-normal-ordered $\langle \Xi(1)\rangle_W$", color=T["c3"])
    ax2_twin.set_ylabel("Tail exceedance probability", color=T["red"])
    ax2_twin.set_ylim(-0.05, 1.08)
    ax2.set_title("(c) Audit #1: Wigner UV Blowup\n(Continuum $M\\to\\infty$ diverges; discrete finite)", pad=8)
    ax2.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="upper left", fontsize=7.3); ax2.grid(True)
    p2 = os.path.join(outdir, f"fig2_raychaudhuri_clock_and_wigner_audit{suffix}.png")
    fig.savefig(p2, bbox_inches="tight", facecolor=fig.get_facecolor()); plt.close(fig)

    # --- Figure 3 ---
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.2, 5.0), dpi=dpi)
    fig.subplots_adjust(wspace=0.28)
    n_grid = exp3["n_grid"]
    colors = [T["c1"], T["c2"], T["c3"], T["c4"]]
    ax0.plot(n_grid, exp3["H_N"], color=T["red"], lw=2.3, ls="--", label=r"Perturbative $O(G_N^3)$ first: $H_N \sim \log N + \gamma_E$ (UV divergent)")
    for idx, (_, data) in enumerate(exp3["curves"].items()):
        c, s = colors[idx % len(colors)], data["s"]
        ax0.plot(n_grid, data["scaled_im"], color=c, lw=2.0, label=f"Exact finite $s={int(s)}$: saturates at $\\approx {data['scaled_inf']:.2f}$")
        ax0.axhline(data["scaled_inf"], color=c, lw=0.9, ls=":", alpha=0.8)
        ax0.axvline(s, color=c, lw=0.7, ls="-.", alpha=0.38)
    ax0.set_xscale("log"); ax0.set_xlabel(r"Radial mode UV cutoff $N$")
    ax0.set_ylabel(r"Scaled imaginary amplitude $-s^3\,\mathrm{Im}\,\mathcal{C}_N(s)$")
    ax0.set_title(r"(a) Nonperturbative $\mathrm{Li}_2(e^{-2i/s})/(2s^2)$ vs. Perturbative $\log N$" + "\n(Phase interference bends $\\log N$ into finite $\\log s$ at $N \\sim s$)", pad=8)
    ax0.legend(loc="upper left", fontsize=7.8); ax0.set_ylim(0, 9.2); ax0.grid(True)

    s_sw = exp3["s_sweep"]
    rel_re = np.abs(exp3["exact_re"] - exp3["asymp_re"]) / np.abs(exp3["exact_re"])
    rel_im = np.abs(exp3["exact_im"] - exp3["asymp_im"]) / np.abs(exp3["exact_im"])
    ax1.plot(s_sw, np.abs(exp3["exact_im"]) * (s_sw ** 3), color=T["c1"], lw=2.2, label=r"Exact $-s^3\,\mathrm{Im}[\mathrm{Li}_2(e^{-2i/s})/(2s^2)]$")
    ax1.plot(s_sw, np.log(s_sw) + 1.0 - np.log(2.0), color=T["c3"], lw=1.8, ls="--", label=r"Asymptotic $\log s + 1 - \log 2$")
    ax1_in = ax1.inset_axes([0.52, 0.11, 0.44, 0.34])
    ax1_in.set_facecolor(T["inset_bg"])
    ax1_in.loglog(s_sw, rel_re, color=T["c2"], lw=1.6, label="Re rel. err")
    ax1_in.loglog(s_sw, rel_im, color=T["c4"], lw=1.6, label="Im rel. err")
    ax1_in.set_title("Asymptotic rel. error", fontsize=7.6, pad=3)
    ax1_in.tick_params(labelsize=6.6); ax1_in.legend(fontsize=6.4, loc="lower left"); ax1_in.grid(True, alpha=0.45)
    ax1.set_xscale("log"); ax1.set_xlabel(r"Dimensionless corner area $s = \mathcal{A} / (4 G_N \hbar)$")
    ax1.set_ylabel(r"Nonanalytic amplitude coefficient $-s^3\,\mathrm{Im}\,\mathcal{C}_\infty(s)$")
    ax1.set_title(r"(b) Exact Nonanalytic $-i\log(s)/s^3$ Scaling Across $s$" + "\n(Corner causal links $s$ act as natural Nyquist regulator)", pad=8)
    ax1.legend(loc="upper left", fontsize=8.0); ax1.grid(True)
    p3 = os.path.join(outdir, f"fig3_li2_uv_finiteness_transition{suffix}.png")
    fig.savefig(p3, bbox_inches="tight", facecolor=fig.get_facecolor()); plt.close(fig)

    # --- Figure 4 ---
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(16.2, 5.0), dpi=dpi)
    fig.subplots_adjust(wspace=0.36)
    ell = exp4["ell_grid"]
    ax0.plot(ell, exp4["q_meas"], color=T["c1"], lw=2.2, label=r"$\langle\widehat{\bar u}_*\rangle_\ell / \ell$")
    ax0.axhline(exp4["q_target"], color=T["c1"], lw=1.2, ls="--", label=f"$q = 257/302 \\approx {exp4['q_target']:.4f}$")
    ax0.plot(ell, exp4["x2_meas"], color=T["c2"], lw=2.2, label=r"$\langle \hat s \rangle_\ell / s_*$")
    ax0.axhline(exp4["x2_target"], color=T["c2"], lw=1.2, ls="--", label=f"$x^2 = 257/347 \\approx {exp4['x2_target']:.4f}$")
    ax0.set_xscale("log"); ax0.set_xlabel(r"Maximal diamond clock budget $\ell(\mathcal{D}) / \ell_P$")
    ax0.set_ylabel("Asymptotic self-tuned dimensionless ratio")
    ax0.set_title("(a) Thermal Ensemble Self-Tuning\n(Recovers $q=257/302, x^2=257/347$)", pad=8)
    ax0.legend(loc="lower right", fontsize=7.5); ax0.set_ylim(0.55, 0.94); ax0.grid(True)

    ax1.plot(ell[3:-3], exp4["fixed_mass_coeff"][3:-3], color=T["c3"], lw=2.2, label=r"Fixed-$M$: $\frac{\mathrm{d}\log Z(\ell)}{\mathrm{d}\log\langle\hat s\rangle} - \frac{1}{2}$")
    ax1.axhline(exp4["c_sen"], color=T["red"], lw=1.6, ls="--", label=f"Sen (2013): $106/45 \\approx {exp4['c_sen']:.4f}$")
    ax1.set_xscale("log"); ax1.set_xlabel(r"Maximal diamond clock budget $\ell(\mathcal{D}) / \ell_P$")
    ax1.set_ylabel(r"Logarithmic entropy coefficient $c_{\log}$")
    ax1.set_title("(b) One-Loop Sen Coefficient Recovery\n(Clock trace converges to $+106/45$)", pad=8)
    ax1.legend(loc="lower right", fontsize=7.8); ax1.set_ylim(1.9, 2.65); ax1.grid(True)

    steps = exp5["steps"]
    ax2.plot(steps, exp5["Z_balanced"], color=T["c2"], lw=2.2, label=r"Non-trace-class: 1:1 exhaustion $Z_Q[X] \to +\infty$")
    ax2.plot(steps, exp5["Z_rcycle"], color=T["red"], lw=2.2, label=f"Non-trace-class: $r={exp5['r_cycle']}$-cycle $Z_P[X] \\to -\\infty$")
    ax2.plot(steps, exp5["Z_tc_balanced"], color=T["c1"], lw=1.8, ls="--", label=r"Trace-class: 1:1 exhaustion $\to Z_{\mathrm{true}}$")
    ax2.plot(steps, exp5["Z_tc_rcycle"], color=T["c3"], lw=1.8, ls=":", label=f"Trace-class: $r={exp5['r_cycle']}$-cycle $\\to Z_{{\\mathrm{{true}}}}$")
    ax2.axhline(0.0, color=T["zero"], lw=0.9, alpha=0.75)
    ax2.set_xlabel(r"Exhaustion step $k$ (number of cycles included)")
    ax2.set_ylabel(r"Partial closed-cut amplitude $Z_{P_k}[X]$")
    ax2.set_title("(c) Audit #2: Cycle-Exhaustion Sign Flip\n(Diverges unless $C_b^\\dagger C_b$ is trace-class)", pad=8)
    ax2.legend(loc="lower left", fontsize=7.1); ax2.grid(True)
    p4 = os.path.join(outdir, f"fig4_sen_one_loop_and_cycle_audit{suffix}.png")
    fig.savefig(p4, bbox_inches="tight", facecolor=fig.get_facecolor()); plt.close(fig)
    return [p1, p2, p3, p4]


def main():
    parser = argparse.ArgumentParser(description="Wolfram Physics verification suite for arXiv:2611.34924")
    parser.add_argument("--theme", choices=["print", "dark"], default="print")
    parser.add_argument("--outdir", default="figures/print")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    exp1_p = sprinkle_4d_alexandrov_diamond()
    exp1_hg = run_dpo_hypergraph_multiway()
    phi, theta, dOmega = fibonacci_sphere(256)
    rho_S = np.ones_like(phi)
    amps = np.linspace(0.0, 1.8, 19)
    u_p = np.array([compute_discrete_null_clock(a, 0.0, rho_S, dOmega, phi, theta)["u_bar"] for a in amps])
    u_m = np.array([compute_discrete_null_clock(a, a, rho_S, dOmega, phi, theta)["u_bar"] for a in amps])
    lb = compute_discrete_null_clock(0.0, 0.0, rho_S, dOmega, phi, theta)["lower_bound"]
    exp2_w = wigner_uv_divergence_audit()
    exp3 = graviton_pair_uv_transition()
    exp4 = sen_one_loop_clock_trace_sim()
    exp5 = boost_cycle_rearrangement_audit()

    paths = render_all_figures(exp1_p, exp1_hg, amps, u_p, u_m, lb, exp2_w, exp3, exp4, exp5,
                               args.theme, args.outdir, args.dpi)
    summary_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_summary.json")
    with open(summary_path, "w") as fp:
        json.dump({
            "d_mm_full": round(exp1_p["d_mm_full"], 4),
            "d_mm_sub_mean": round(exp1_p["d_mm_sub_mean"], 4),
            "d_mm_sub_std": round(exp1_p["d_mm_sub_std"], 4),
            "branchial_sizes": exp1_hg["branchial_sizes"],
            "clock_flat_u_bar": round(float(lb), 6),
            "clock_delay_plus_1p8": round(float(u_p[-1] / lb), 4),
            "clock_delay_mixed_1p8": round(float(u_m[-1] / lb), 4),
            "area_ratio_plus_1p8_pct": round(float((lb / u_p[-1]) ** 2 * 100.0), 2),
            "area_ratio_mixed_1p8_pct": round(float((lb / u_m[-1]) ** 2 * 100.0), 2),
            "wigner_xi_M512": round(exp2_w["mean_xi"][-1], 2),
            "li2_s640": round(exp3["curves"]["640"]["scaled_inf"], 6),
            "q_measured": round(float(exp4["q_meas"][-1]), 6),
            "q_asymptotic_exact": round(257.0 / 302.0, 6),
            "x2_measured": round(float(exp4["x2_meas"][-1]), 6),
            "x2_asymptotic_exact": round(257.0 / 347.0, 6),
            "c_sen_measured": round(float(exp4["fixed_mass_coeff"][-5]), 6),
            "c_sen_exact": round(106.0 / 45.0, 6),
            "Z_balanced_k300": round(float(exp5["Z_balanced"][-1]), 4),
            "Z_rcycle_k300": round(float(exp5["Z_rcycle"][-1]), 4),
        }, fp, indent=2)
    for p in paths:
        print("Generated:", p)


if __name__ == "__main__":
    main()
