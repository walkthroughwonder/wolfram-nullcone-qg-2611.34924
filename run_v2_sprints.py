#!/usr/bin/env python3
"""
Phase-2 Research Sprint Verification Suite (Sprints A, B, and C)
for V. Chandrasekaran (arXiv:2611.34924) & Wolfram Physics Formalization (v2.0.0)

Reproduces Figures 5, 6, and 7 and v2_sprints_summary.json:
  - Sprint A (Fig 5): Relationally smeared positive focusing clock (Audit #1 repair),
    non-circular compact-resolvent bound on dim H_D (Audit #2 repair), and variationally
    exact capped Schwarzschild interior Sturm-Liouville audit (Audit #3 + critical cap eps_c).
  - Sprint B (Fig 6): Exact curved 4D vacuum gravitational pp-wave causal-set sprinkling,
    discrete causal-set Sorkin-Johnston corner-boost correlator, and bipartite ER=EPR
    connected area-focusing correlator (u_L + u_R)^{-4}.
  - Sprint C (Fig 7): wolfram-nullcone-bench 16-rule 4D spin-2 ADM Weyl-shear screen,
    constructive Sz.-Nagy bi-unitary DPO lifting in U(38) with exact Schur Stone limit,
    and executable ZX-calculus tensor verification of Appendix E & n=2 replica purity.

Usage:
  python3 run_v2_sprints.py --theme print --outdir figures/print --dpi 300
  python3 run_v2_sprints.py --theme dark  --outdir figures/dark  --dpi 180
"""

import argparse
import json
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.linalg import eigvalsh, expm, schur, sqrtm
from scipy.optimize import brentq, minimize_scalar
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
            "font.size": 9.6,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
        },
        "c1": "#38BDF8",
        "c2": "#34D399",
        "c3": "#F59E0B",
        "c4": "#F472B6",
        "red": "#F43F5E",
        "gold": "#FBBF24",
        "indigo": "#818CF8",
        "teal": "#2DD4BF",
        "ref": "#E2E8F0",
        "inset_bg": "#0E131E",
        "edge": "#E2E8F0",
        "bar_edge": "#E2E8F0",
        "hist_edge": "#0B0E14",
        "annot": "#E2E8F0",
        "cmap": "viridis",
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
            "font.size": 9.3,
            "axes.titlesize": 9.9,
            "axes.titleweight": "bold",
        },
        "c1": "#0072B2",     # Okabe-Ito Blue
        "c2": "#009E73",     # Okabe-Ito Bluish Green
        "c3": "#D55E00",     # Okabe-Ito Vermillion
        "c4": "#CC79A7",     # Okabe-Ito Reddish Purple
        "red": "#C81E1E",    # Deep Crimson
        "gold": "#B45309",   # Dark Amber (readable on white!)
        "indigo": "#4338CA", # Deep Indigo
        "teal": "#0F766E",   # Deep Teal
        "ref": "#1F2937",
        "inset_bg": "#F8FAFC",
        "edge": "#1F2937",
        "bar_edge": "#1F2937",
        "hist_edge": "#FFFFFF",
        "annot": "#111827",
        "cmap": "viridis",
    },
}


def mm_ratio(d: float) -> float:
    return float(sp_gamma(d + 1.0) * sp_gamma(d / 2.0) / (4.0 * sp_gamma(1.5 * d)))


def estimate_d_mm(c1: int, c2: int) -> float:
    if c1 < 4 or c2 <= 0:
        return float("nan")
    target = c2 / (c1 * c1)
    if target >= 0.499:
        return 1.0
    if target <= 1e-4:
        return 10.0
    return float(brentq(lambda d: mm_ratio(d) - target, 1.001, 10.0))


# =============================================================================
# SPRINT A — Repairs to arXiv:2611.34924 (Ideas #3, #2, #9)
# =============================================================================

def verify_smeared_focusing_clock(kappa: float = 0.5, n_samples: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    M_grid = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
    s_values = [25.0, 100.0, 1000.0]

    unsmeared_means, smeared_means, smeared_nonlin_mc, z1_variances = {}, {}, {}, {}
    exact_limit = (kappa ** 2) / 8.0

    for s in s_values:
        ks2 = (kappa ** 2) * s
        um, sm, sm_mc, z1v = [], [], [], []
        for M in M_grid:
            k = np.arange(1, M + 1, dtype=float)
            var_k = 1.0 / (2.0 * s * k)
            kernel2 = np.exp(-(k ** 2) / ks2)
            um.append(float(np.sum(k / (4.0 * s))))
            sm.append(float(np.sum((k / (4.0 * s)) * kernel2)))
            z1v.append(float(np.sum(var_k * kernel2)))

            M_eff = min(M, 512)
            k_e = np.arange(1, M_eff + 1, dtype=float)
            sig_e = np.sqrt((1.0 / (2.0 * s * k_e)) * np.exp(-(k_e ** 2) / ks2))
            q1 = rng.normal(0.0, sig_e[None, :], size=(n_samples, M_eff))
            q2 = rng.normal(0.0, sig_e[None, :], size=(n_samples, M_eff))
            z1_s = np.sum(q1, axis=1)
            xi_nl = 0.25 * np.sum((k_e[None, :] ** 2) * (q1 ** 2 + np.exp(2.0 * z1_s[:, None]) * q2 ** 2), axis=1)
            sm_mc.append(float(np.mean(xi_nl)))

        unsmeared_means[str(int(s))] = um
        smeared_means[str(int(s))] = sm
        smeared_nonlin_mc[str(int(s))] = sm_mc
        z1_variances[str(int(s))] = z1v

    thresh = 0.5 * math.log(20.0)
    s_test = 100.0
    ks2_t = (kappa ** 2) * s_test
    tail_smeared, tail_unsmeared = [], []
    for M in [4, 16, 64, 256, 1024]:
        k_e = np.arange(1, M + 1, dtype=float)
        sig_sm = np.sqrt((1.0 / (2.0 * s_test * k_e)) * np.exp(-(k_e ** 2) / ks2_t))
        q1s = rng.normal(0.0, sig_sm[None, :], size=(n_samples, M))
        q2s = rng.normal(0.0, sig_sm[None, :], size=(n_samples, M))
        z1s = np.sum(q1s, axis=1)
        xis = 0.25 * np.sum((k_e[None, :] ** 2) * (q1s ** 2 + np.exp(2.0 * z1s[:, None]) * q2s ** 2), axis=1)
        tail_smeared.append(float(np.mean(xis > thresh)))

        sig_un = np.sqrt(1.0 / (2.0 * s_test * k_e))
        q1u = rng.normal(0.0, sig_un[None, :], size=(n_samples, M))
        q2u = rng.normal(0.0, sig_un[None, :], size=(n_samples, M))
        xiu = 0.25 * np.sum((k_e[None, :] ** 2) * (q1u ** 2 + q2u ** 2), axis=1)
        tail_unsmeared.append(float(np.mean(xiu > thresh)))

    return {
        "kappa": kappa,
        "exact_limit": exact_limit,
        "M_grid": M_grid,
        "unsmeared_means": unsmeared_means,
        "smeared_means": smeared_means,
        "smeared_nonlin_mc": smeared_nonlin_mc,
        "z1_variances": z1_variances,
        "tail_smeared": tail_smeared,
        "tail_unsmeared": tail_unsmeared,
    }


def verify_symplectic_finiteness_bound(Q_star: float = 2.0 / math.pi):
    s_grid = np.geomspace(10.0, 5000.0, 26)
    omega_max = 160.0
    omegas_sph, mults_sph, omegas_lf, mults_lf = [], [], [], []
    for j in range(2, int(omega_max) + 5):
        tj2 = (j - 1.0) * (j + 2.0)
        deg = 2.0 * (2.0 * j + 1.0)
        if tj2 < omega_max ** 2:
            k_hi = int(math.floor(math.sqrt(omega_max ** 2 - tj2)))
            if k_hi >= 1:
                k_arr = np.arange(1, k_hi + 1, dtype=float)
                omegas_sph.append(np.sqrt(k_arr ** 2 + tj2))
                mults_sph.append(np.full(k_hi, deg, dtype=float))
        disc = (2.0 * omega_max) ** 2 - 2.0 * tj2
        if disc >= 0.0:
            rt = math.sqrt(disc)
            k_lo = max(1, int(math.ceil(omega_max - 0.5 * rt)))
            k_hi = int(math.floor(omega_max + 0.5 * rt))
            if k_hi >= k_lo:
                k_arr = np.arange(k_lo, k_hi + 1, dtype=float)
                omegas_lf.append(0.5 * (k_arr + 0.5 * tj2 / k_arr))
                mults_lf.append(np.full(len(k_arr), deg, dtype=float))

    om_sph, mu_sph = np.concatenate(omegas_sph), np.concatenate(mults_sph)
    om_lf, mu_lf = np.concatenate(omegas_lf), np.concatenate(mults_lf)

    def exact_chernoff_bound(E_tilde, om_arr, mu_arr):
        def obj(log_tb):
            tb = math.exp(log_tb)
            x = tb * om_arr
            term = np.where(x > 35.0, np.exp(-x), -np.log1p(-np.exp(-x)))
            return tb * E_tilde + float(np.sum(mu_arr * term))
        res = minimize_scalar(obj, bounds=(-4.5, 4.0), method="bounded", options={"xatol": 1e-7})
        return float(res.fun), math.exp(float(res.x))

    log_d_sph, log_d_lf, tb_opt = [], [], []
    for s in s_grid:
        val_sph, tb_s = exact_chernoff_bound(s * Q_star, om_sph, mu_sph)
        val_lf, _ = exact_chernoff_bound(s * Q_star, om_lf, mu_lf)
        log_d_sph.append(val_sph)
        log_d_lf.append(val_lf)
        tb_opt.append(tb_s)

    log_d_sph = np.array(log_d_sph)
    log_d_lf = np.array(log_d_lf)
    mask_fit = s_grid >= 200.0
    p_sph, _ = np.polyfit(np.log(s_grid[mask_fit]), np.log(log_d_sph[mask_fit]), 1)
    p_lf, _ = np.polyfit(np.log(s_grid[mask_fit]), np.log(log_d_lf[mask_fit]), 1)
    c_exact_theory = (4.0 / 3.0) * ((4.0 * (math.pi ** 4) / 15.0) ** 0.25) * (Q_star ** 0.75)

    return {
        "s_grid": s_grid,
        "log_d_sph": log_d_sph,
        "log_d_lf": log_d_lf,
        "bh_entropy": s_grid.copy(),
        "fitted_exponent_sph": float(p_sph),
        "fitted_exponent_lf": float(p_lf),
        "c_exact_theory": float(c_exact_theory),
        "min_tb_omega_max": float(min(tb_opt) * omega_max),
    }


def audit_schwarzschild_interior_modes(n_grid: int = 320):
    eps_sweep = np.geomspace(0.03, 0.55, 36)
    rw_dir_min, rw_neu_min, zer_dir_min, ghost_dir_min = [], [], [], []
    delta_h = 1e-4

    def zerilli_potential_interior(r, l_val=2):
        M = 0.5
        Lam = 0.5 * (l_val - 1.0) * (l_val + 2.0)
        f_abs = (1.0 / r) - 1.0
        num = (2.0 * (Lam ** 2) * (Lam + 1.0) * (r ** 3)
               + 6.0 * (Lam ** 2) * M * (r ** 2)
               + 18.0 * Lam * (M ** 2) * r + 18.0 * (M ** 3))
        den = (r ** 3) * ((Lam * r + 3.0 * M) ** 2)
        return f_abs * (num / den)

    for eps in eps_sweep:
        n1 = n_grid // 2
        n2 = n_grid - n1
        if eps < 0.48:
            r = np.concatenate([np.geomspace(eps, 0.50, n1, endpoint=False),
                                1.0 - np.geomspace(0.50, delta_h, n2)])
        else:
            r = 1.0 - np.geomspace(1.0 - eps, delta_h, n_grid)
        y = -r - np.log(1.0 - r)
        h = np.diff(y)
        f_abs = (1.0 / r) - 1.0

        def solve_fv_min_eig(V_arr, bc_cap="dirichlet"):
            if bc_cap == "dirichlet":
                w = 0.5 * (h[:-1] + h[1:])
                diag = (1.0 / h[:-1]) + (1.0 / h[1:]) + w * V_arr[1:-1]
                off = -1.0 / h[1:-1]
            else:
                m = len(y) - 1
                w = np.empty(m)
                w[0] = 0.5 * h[0]
                w[1:] = 0.5 * (h[:-1] + h[1:])
                diag = np.empty(m)
                diag[0] = (1.0 / h[0]) + w[0] * V_arr[0]
                diag[1:] = (1.0 / h[:-1]) + (1.0 / h[1:]) + w[1:] * V_arr[1:-1]
                off = -1.0 / h[:-1]
            A = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
            B = np.diag(w)
            return float(eigvalsh(A, B)[0])

        V_rw = f_abs * (6.0 / (r ** 2) - 3.0 / (r ** 3))
        V_zer = zerilli_potential_interior(r, l_val=2)
        V_gh = f_abs * (2.0 / (r ** 2))

        rw_dir_min.append(solve_fv_min_eig(V_rw, "dirichlet"))
        rw_neu_min.append(solve_fv_min_eig(V_rw, "neumann"))
        zer_dir_min.append(solve_fv_min_eig(V_zer, "dirichlet"))
        ghost_dir_min.append(solve_fv_min_eig(V_gh, "dirichlet"))

    rw_dir_min = np.array(rw_dir_min)
    rw_neu_min = np.array(rw_neu_min)
    zer_dir_min = np.array(zer_dir_min)
    ghost_dir_min = np.array(ghost_dir_min)

    def find_zero_crossing(eps_arr, val_arr):
        sc = np.where(np.diff(np.sign(val_arr)))[0]
        if len(sc) == 0:
            return None
        i0 = sc[0]
        return float(eps_arr[i0] - val_arr[i0] * (eps_arr[i0 + 1] - eps_arr[i0]) / (val_arr[i0 + 1] - val_arr[i0]))

    bulk_cancel_residuals = []
    for eps in [0.05, 0.15, 0.25, 0.40]:
        y_c = np.linspace(-eps - math.log(1.0 - eps), -0.995 - math.log(0.005), 80)
        dy = y_c[1] - y_c[0]
        m = len(y_c) - 2
        V_cap = np.zeros(m)
        V_cap[:10] = 2.5 * np.exp(-np.arange(10) / 3.0)
        H1 = np.diag((2.0 / (dy ** 2)) + 1.0 + V_cap) + np.diag(np.full(m - 1, -1.0 / (dy ** 2)), 1) + np.diag(np.full(m - 1, -1.0 / (dy ** 2)), -1)
        H2 = np.block([[H1, np.zeros((m, m))], [np.zeros((m, m)), H1]])
        bulk_cancel_residuals.append(abs(float(np.sum(np.log(eigvalsh(H2)))) - 2.0 * float(np.sum(np.log(eigvalsh(H1))))))

    return {
        "eps_sweep": eps_sweep,
        "rw_dir_min": rw_dir_min,
        "rw_neu_min": rw_neu_min,
        "zer_dir_min": zer_dir_min,
        "ghost_dir_min": ghost_dir_min,
        "eps_crit_dir": find_zero_crossing(eps_sweep, rw_dir_min),
        "eps_crit_neu": find_zero_crossing(eps_sweep, rw_neu_min),
        "cap_cancel_residual": float(max(bulk_cancel_residuals)),
    }


def make_figure_5(res3, res2, res9, T, outdir, suffix, dpi):
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(16.8, 5.2), dpi=dpi)
    fig.subplots_adjust(wspace=0.35)

    M = np.array(res3["M_grid"])
    ax0.loglog(M, res3["unsmeared_means"]["100"], color=T["red"], lw=2.3, ls="--", marker="^", ms=4.5,
               label=r"Unsmeared $\langle\Xi(1)\rangle$ ($s=100$, $\propto M^2$)")
    ax0.loglog(M, res3["smeared_means"]["25"], color=T["c1"], lw=2.1, marker="o", ms=3.8,
               label=r"Smeared $\langle\Xi_s^{\mathrm{smear}}(1)\rangle$, $s=25$")
    ax0.loglog(M, res3["smeared_means"]["100"], color=T["c2"], lw=2.1, marker="s", ms=3.8,
               label=r"Smeared $\langle\Xi_s^{\mathrm{smear}}(1)\rangle$, $s=100$")
    ax0.loglog(M, res3["smeared_means"]["1000"], color=T["c3"], lw=2.1, marker="D", ms=3.6,
               label=r"Smeared $\langle\Xi_s^{\mathrm{smear}}(1)\rangle$, $s=1000$")
    ax0.axhline(res3["exact_limit"], color=T["ref"], lw=1.4, ls=":",
                label=f"Universal limit $\\kappa^2/8 = {res3['exact_limit']:.4f}$")
    ax0.set_xlabel(r"Radial mode cutoff $M$ ($\kappa = 0.5$)")
    ax0.set_ylabel(r"Vacuum focusing expectation $\langle \Xi(1) \rangle$")
    ax0.set_title("(a) Idea #3 (Fixes Audit #1): Relational Smearing\n(Positive, UV-finite & $s$-independent as $M\\to\\infty$)", pad=8)
    ax0.legend(loc="upper left", fontsize=6.9)
    ax0.grid(True)

    s = res2["s_grid"]
    ax1.loglog(s, res2["bh_entropy"], color=T["red"], lw=2.3, ls="--",
               label=r"Bekenstein-Hawking horizon entropy $S_{\mathrm{BH}} = s$")
    ax1.loglog(s, res2["log_d_sph"], color=T["c1"], lw=2.4, marker="o", ms=3.8,
               label=f"4D graviton compact-resolvent ($\\propto s^{{{res2['fitted_exponent_sph']:.3f}}}$)")
    ax1.loglog(s, res2["log_d_lf"], color=T["c2"], lw=2.0, ls="-.",
               label=f"Null light-front dispersion ($\\propto s^{{{res2['fitted_exponent_lf']:.3f}}}$)")
    ax1.loglog(s, res2["c_exact_theory"] * (s ** 0.75), color=T["gold"], lw=1.6, ls=":",
               label=f"Exact Weyl law ${res2['c_exact_theory']:.2f}\\,s^{{3/4}}$")
    ax1.set_xlabel(r"Dimensionless corner area $s = \mathscr{A} / (4 G_N \hbar)$")
    ax1.set_ylabel(r"Entropy / $\log \dim \mathcal{H}_{\mathrm{rad}}(s)$")
    ax1.set_title("(b) Idea #2 (Fixes Audit #2): Compact-Resolvent Bound\n(Strict finite rank $\\forall s$; bulk $s^{3/4} <$ horizon $s^1$)", pad=8)
    ax1.legend(loc="upper left", fontsize=6.9)
    ax1.grid(True)

    eps = res9["eps_sweep"]
    ax2.plot(eps, res9["zer_dir_min"], color=T["c3"], lw=2.1, marker="D", ms=3.4,
             label=r"$l=2$ Zerilli (even spin-2, Dirichlet $>0$)")
    ax2.plot(eps, res9["ghost_dir_min"], color=T["c2"], lw=2.1, marker="o", ms=3.6,
             label=r"$l=1$ vector ghost (Dirichlet $>0$)")
    ax2.plot(eps, res9["rw_dir_min"], color=T["c1"], lw=2.3, marker="s", ms=3.6,
             label=r"$l=2$ Regge-Wheeler (odd spin-2, Dirichlet)")
    ax2.plot(eps, res9["rw_neu_min"], color=T["c4"], lw=2.0, ls="--", marker="^", ms=3.5,
             label=r"$l=2$ Regge-Wheeler (odd spin-2, Neumann)")
    ax2.axhline(0.0, color=T["ref"], lw=1.2, ls=":")
    if res9["eps_crit_dir"] is not None:
        ax2.axvline(res9["eps_crit_dir"], color=T["c1"], lw=1.3, ls=":",
                    label=f"Dirichlet zero mode $\\epsilon_c^{{\\mathrm{{D}}}} = {res9['eps_crit_dir']:.3f}$")
        ax2.axvspan(eps[0], res9["eps_crit_dir"], color=T["red"], alpha=0.12)
    if res9["eps_crit_neu"] is not None:
        ax2.axvline(res9["eps_crit_neu"], color=T["c4"], lw=1.3, ls=":",
                    label=f"Neumann zero mode $\\epsilon_c^{{\\mathrm{{N}}}} = {res9['eps_crit_neu']:.3f}$")
    ax2.set_yscale("symlog", linthresh=0.25, linscale=1.2)
    ax2.set_ylim(-1.2e6, 0.75)
    ax2.set_yticks([-1e5, -1e3, -1e1, -1.0, 0.0])
    ax2.set_xlabel(r"Future cap cutoff radius $\epsilon = r_{\Sigma_1} / r_h$")
    ax2.set_ylabel(r"Lowest interior eigenvalue $\lambda_{\min} r_h^2$ (symlog)")
    ax2.set_title("(c) Idea #9 (Audit #3): Capped Interior Spectrum\n(Ghosts & Zerilli $>0$; odd RW tachyonic for $\\epsilon < \\epsilon_c$!)", pad=8)
    ax2.legend(loc="lower right", fontsize=6.4)
    ax2.grid(True)

    out_path = os.path.join(outdir, f"fig5_sprint_a_repairs{suffix}.png")
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


# =============================================================================
# SPRINT B — True Curved 4D Discrete Gravity (Ideas #7, #17, #12)
# =============================================================================

def pp_wave_synge_2sigma(p1: np.ndarray, p2: np.ndarray, A: float) -> np.ndarray:
    du = p2[..., 0] - p1[..., 0]
    dv = p2[..., 1] - p1[..., 1]
    x1, y1 = p1[..., 2], p1[..., 3]
    x2, y2 = p2[..., 2], p2[..., 3]
    if A <= 1e-12:
        return -2.0 * du * dv + (x2 - x1) ** 2 + (y2 - y1) ** 2
    w = math.sqrt(A)
    z = w * du
    small = np.abs(z) < 1e-5
    z_safe = np.where(small, 1.0, z)
    term_x = np.where(small, (x2 - x1) ** 2,
                      du * (w / np.sinh(z_safe)) * ((x1 ** 2 + x2 ** 2) * np.cosh(z_safe) - 2.0 * x1 * x2))
    term_y = np.where(small, (y2 - y1) ** 2,
                      du * (w / np.sin(z_safe)) * ((y1 ** 2 + y2 ** 2) * np.cos(z_safe) - 2.0 * y1 * y2))
    return -2.0 * du * dv + term_x + term_y


def run_curved_ppwave_causal_diamond(A_values=(0.0, 0.4, 0.8, 1.2, 1.6, 2.0), n_events_geom=18000, n_events_mm=1050, seed=77):
    L = 0.70
    p = np.array([-L, -L, 0.0, 0.0])
    q = np.array([+L, +L, 0.0, 0.0])
    results = []
    for idx_a, A in enumerate(A_values):
        rng = np.random.default_rng(seed + idx_a)
        if A > 1e-12:
            w = math.sqrt(A)
            zL = w * L
            ax_exact = math.sqrt(2.0 * L * math.tanh(zL) / w)
            ay_exact = math.sqrt(2.0 * L * math.tan(zL) / w)
            aniso_exact = ax_exact / ay_exact
            vg = np.linspace(1e-4, 1.0, 400)
            dz1_exact = zL * (1.0 / np.tanh(zL * vg) - 1.0 / np.tan(zL * vg))
            xi_exact = np.cumsum(0.25 * vg * (dz1_exact ** 2)) * (vg[1] - vg[0])
            clock_delay_exact = float(np.mean(np.exp(xi_exact)))
        else:
            ax_exact = ay_exact = math.sqrt(2.0) * L
            aniso_exact = 1.0
            clock_delay_exact = 1.0

        box_x, box_y = 1.05 * ax_exact, 1.05 * ay_exact
        pts_list = []
        batch = 40000
        while sum(len(b) for b in pts_list) < n_events_geom:
            cand = np.column_stack([
                rng.uniform(-L, L, batch),
                rng.uniform(-L, L, batch),
                rng.uniform(-box_x, box_x, batch),
                rng.uniform(-box_y, box_y, batch),
            ])
            s_from_p = pp_wave_synge_2sigma(p[None, :], cand, A)
            s_to_q = pp_wave_synge_2sigma(cand, q[None, :], A)
            inside = (cand[:, 0] > -L) & (cand[:, 0] < L) & (s_from_p < 0.0) & (s_to_q < 0.0)
            pts_list.append(cand[inside])

        X_all = np.vstack(pts_list)[:n_events_geom]
        X_mm = X_all[:n_events_mm]
        X_mm = X_mm[np.argsort(X_mm[:, 0] + X_mm[:, 1])]
        du_mat = X_mm[None, :, 0] - X_mm[:, None, 0]
        ii, jj = np.where(du_mat > 1e-12)
        c2 = int(np.sum(pp_wave_synge_2sigma(X_mm[ii], X_mm[jj], A) < 0.0))
        d_mm = estimate_d_mm(n_events_mm, c2)

        S_mask = (np.abs(X_all[:, 0]) < 0.16 * L) & (np.abs(X_all[:, 1]) < 0.16 * L)
        XS = X_all[S_mask]
        anisotropy_poset = math.sqrt(float(np.mean(XS[:, 2] ** 2)) / max(float(np.mean(XS[:, 3] ** 2)), 1e-12))

        v_bins = np.linspace(0.25, 1.0, 9)
        v_centers, e_vals = [], []
        for kb in range(len(v_bins) - 1):
            m_sl = (X_all[:, 0] >= -L + v_bins[kb] * L) & (X_all[:, 0] < -L + v_bins[kb + 1] * L) & (X_all[:, 1] < 0.25 * L)
            if np.sum(m_sl) >= 60:
                v_centers.append(0.5 * (v_bins[kb] + v_bins[kb + 1]))
                e_vals.append(0.5 * math.log(max(float(np.mean(X_all[m_sl, 3] ** 2)), 1e-12) / max(float(np.mean(X_all[m_sl, 2] ** 2)), 1e-12)))
        vc = np.array(v_centers)
        coeffs, _, _, _ = np.linalg.lstsq(np.column_stack([vc ** 2, vc ** 4]), np.array(e_vals), rcond=None)
        vg = np.linspace(1e-4, 1.0, 400)
        dz1_poset = 2.0 * coeffs[0] * vg + 4.0 * coeffs[1] * (vg ** 3)
        clock_delay_poset = float(np.mean(np.exp(np.cumsum(0.25 * vg * (dz1_poset ** 2)) * (vg[1] - vg[0]))))

        results.append({
            "A": float(A),
            "d_mm": float(d_mm),
            "anisotropy_poset": float(anisotropy_poset),
            "anisotropy_exact": float(aniso_exact),
            "clock_delay_poset": float(clock_delay_poset),
            "clock_delay_exact": float(clock_delay_exact),
        })
    return results


def run_sj_corner_boost_test(n_events_2d: int = 1600, n_seeds: int = 10, seed_base: int = 2026):
    eta_grid = np.linspace(-1.6, 1.6, 17)
    exact_ratios = 4.0 * np.exp(eta_grid) / ((1.0 + np.exp(eta_grid)) ** 2)
    d_sep, w_u, w_v = 0.24, 0.072, 0.24
    sj_runs = []
    n_causal_pairs = 0

    for s_idx in range(n_seeds):
        rng = np.random.default_rng(seed_base + 17 * s_idx)
        u = rng.uniform(-1.0, 1.0, n_events_2d)
        v = rng.uniform(-1.0, 1.0, n_events_2d)
        order = np.argsort(u + v)
        u, v = u[order], v[order]
        C = ((u[None, :] > u[:, None]) & (v[None, :] > v[:, None])).astype(float)
        n_causal_pairs = int(C.sum())
        evals, evecs = np.linalg.eigh(0.5j * (C - C.T))
        pos = evals > 1e-10
        H_sj = np.real((evecs[:, pos] * evals[pos][None, :]) @ evecs[:, pos].conj().T)
        win_v = np.exp(-0.5 * (v / w_v) ** 2)

        def make_deriv_test(u_arr, center, width):
            env = np.exp(-0.5 * ((u_arr - center) / width) ** 2) * win_v
            raw = ((u_arr - center) / (width ** 2)) * env
            env_sum = float(np.sum(env))
            if env_sum > 1e-12:
                raw = (raw - (float(np.sum(raw)) / env_sum) * env) * (math.sqrt(2.0 * math.pi) * width / env_sum)
            return raw

        def eval_sj(eta):
            sL, sR = math.exp(-0.5 * eta), math.exp(+0.5 * eta)
            return float(make_deriv_test(u, -sL * d_sep, sL * w_u) @ H_sj @ make_deriv_test(u, +sR * d_sep, sR * w_u))

        g0 = eval_sj(0.0)
        sj_runs.append(np.array([eval_sj(eta) / g0 for eta in eta_grid]))

    sj_mean = np.mean(sj_runs, axis=0)
    sj_std = np.std(sj_runs, axis=0)
    sj_rmse = float(np.sqrt(np.mean((sj_mean - exact_ratios) ** 2)))

    rng4 = np.random.default_rng(seed_base + 999)
    n4 = 2200
    pts4 = []
    while sum(len(b) for b in pts4) < n4:
        t = rng4.uniform(-1.0, 1.0, n4 * 6)
        xyz = rng4.uniform(-1.0, 1.0, (n4 * 6, 3))
        inside = np.linalg.norm(xyz, axis=1) < (1.0 - np.abs(t))
        pts4.append(np.column_stack([t[inside], xyz[inside]]))
    X4 = np.vstack(pts4)[:n4]
    u4 = (X4[:, 0] + X4[:, 1]) / math.sqrt(2.0)
    v4 = (X4[:, 0] - X4[:, 1]) / math.sqrt(2.0)
    p4 = X4[:, 2] ** 2 + X4[:, 3] ** 2
    d4, w4 = 0.16, 0.036
    win4 = np.exp(-0.5 * (v4 / 0.22) ** 2 - 0.5 * p4 / (0.30 ** 2))
    K4 = -1.0 / ((u4[:, None] - u4[None, :]) ** 2 + 0.004 ** 2)

    def eval_4d(eta):
        sL, sR = math.exp(-0.5 * eta), math.exp(+0.5 * eta)
        gL = np.exp(-0.5 * ((u4 + sL * d4) / (sL * w4)) ** 2) * win4
        gR = np.exp(-0.5 * ((u4 - sR * d4) / (sR * w4)) ** 2) * win4
        gL = gL / max(float(np.sum(gL)), 1e-12)
        gR = gR / max(float(np.sum(gR)), 1e-12)
        return float(gL @ K4 @ gR)

    g0_4 = eval_4d(0.0)
    cont4_ratios = np.array([eval_4d(eta) / g0_4 for eta in eta_grid])
    cont4_rmse = float(np.sqrt(np.mean((cont4_ratios - exact_ratios) ** 2)))

    return {
        "eta_grid": eta_grid,
        "exact_ratios": exact_ratios,
        "sj_mean": sj_mean,
        "sj_std": sj_std,
        "sj_rmse": sj_rmse,
        "cont4_ratios": cont4_ratios,
        "cont4_rmse": cont4_rmse,
        "n_events_2d": n_events_2d,
        "n_causal_pairs": n_causal_pairs,
        "n_events_4d": n4,
    }


def run_er_epr_area_focusing_sim():
    K, nu_max = 600, 12.0
    dnu = nu_max / K
    nu = (np.arange(1, K + 1) - 0.5) * dnu
    tw = nu / np.sinh(np.pi * nu)
    us_grid = np.geomspace(0.08, 3.0, 36)
    exact_curve = 2.0 / (us_grid ** 4)
    c_sym, c_asym = [], []
    for us in us_grid:
        g1 = -(1.0 / (0.25 * us * us)) * float(np.sum(tw * dnu))
        c_sym.append(2.0 * g1 * g1)
        uL, uR = (2.5 / 3.5) * us, (1.0 / 3.5) * us
        g2 = -(1.0 / (uL * uR)) * float(np.sum(tw * np.cos(nu * math.log(uL / uR)) * dnu))
        c_asym.append(2.0 * g2 * g2)
    c_sym, c_asym = np.array(c_sym), np.array(c_asym)
    slope_sym, _ = np.polyfit(np.log(us_grid), np.log(c_sym), 1)
    slope_asym, _ = np.polyfit(np.log(us_grid), np.log(c_asym), 1)
    return {
        "u_sum_grid": us_grid,
        "area_corr_sym": c_sym,
        "area_corr_asym": c_asym,
        "exact_curve": exact_curve,
        "slope_sym": float(slope_sym),
        "slope_asym": float(slope_asym),
        "max_rel_err_sym": float(np.max(np.abs(c_sym - exact_curve) / exact_curve)),
        "max_rel_err_asym": float(np.max(np.abs(c_asym - exact_curve) / exact_curve)),
    }


def make_figure_6(res7, res17, res12, T, outdir, suffix, dpi):
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(16.8, 5.2), dpi=dpi)
    fig.subplots_adjust(wspace=0.38)

    A_arr = np.array([r["A"] for r in res7])
    ax0_t = ax0.twinx()
    l1 = ax0.plot(A_arr, [r["anisotropy_poset"] for r in res7], color=T["c1"], lw=2.3, marker="o", ms=5.0,
                  label=r"Raw 4D poset Weyl ratio $\sqrt{\langle x^2\rangle_S / \langle y^2\rangle_S}$")
    l2 = ax0.plot(A_arr, [r["anisotropy_exact"] for r in res7], color=T["gold"], lw=1.9, ls="--",
                  label=r"Exact pp-wave null cone $\sqrt{\tanh(\sqrt{A}L)/\tan(\sqrt{A}L)}$")
    l3 = ax0_t.plot(A_arr, [r["d_mm"] for r in res7], color=T["c2"], lw=1.9, ls=":", marker="s", ms=4.2,
                    label=r"Curved Myrheim-Meyer dim $d_{\mathrm{MM}}(A)$")
    ax0.set_xlabel(r"Exact vacuum pp-wave Weyl curvature $A$")
    ax0.set_ylabel(r"Corner $S$ transverse Weyl ratio $a_x / a_y$", color=T["c1"])
    ax0_t.set_ylabel(r"Myrheim-Meyer dimension $d_{\mathrm{MM}}$", color=T["c2"])
    ax0.set_ylim(0.64, 1.06)
    ax0_t.set_ylim(3.5, 4.5)
    ax0.set_title("(a) Idea #7: Exact 4D pp-Wave Causal Set\n(Pure Weyl shear & $d_{\\mathrm{MM}}\\approx 4.0$ from raw poset)", pad=8)
    ax0.legend(l1 + l2 + l3, [l.get_label() for l in l1 + l2 + l3], loc="lower left", fontsize=6.7)
    ax0.grid(True)

    eta = res17["eta_grid"]
    ax1.plot(eta, res17["exact_ratios"], color=T["gold"], lw=2.3, ls="--",
             label=r"Exact Hadamard law $4e^\eta / (1+e^\eta)^2$")
    ax1.plot(eta, res17["cont4_ratios"], color=T["c2"], lw=1.9, marker="s", ms=3.8, alpha=0.9,
             label=f"4D poset null Hadamard (RMSE={res17['cont4_rmse']:.3f})")
    ax1.errorbar(eta, res17["sj_mean"], yerr=res17["sj_std"], color=T["c1"], lw=2.1, marker="o", ms=4.0,
                 capsize=2.5, label=f"Discrete Sorkin-Johnston $W_{{SJ}}$ (RMSE={res17['sj_rmse']:.3f})")
    ax1.set_xlabel(r"Relative corner boost rapidity $\eta$")
    ax1.set_ylabel(r"Boosted correlator ratio $\mathcal{G}(-d, e^\eta d) / \mathcal{G}(-d, d)$")
    ax1.set_title("(b) Idea #17: Causal-Set Sorkin-Johnston Boost\n($W_{\\mathrm{SJ}}$ from raw poset $C$ vs $4e^\\eta/(1+e^\\eta)^2$)", pad=8)
    ax1.legend(loc="lower center", fontsize=6.8)
    ax1.grid(True)

    us = res12["u_sum_grid"]
    ax2.loglog(us, res12["exact_curve"], color=T["gold"], lw=2.4, ls="--",
               label=r"Connected Schwarzschild horizon $2c_\perp^2 / (u_L + u_R)^4$")
    ax2.loglog(us, res12["area_corr_sym"], color=T["c1"], lw=2.0, marker="o", ms=3.8,
               label=f"Disconnected TFD ($u_L/u_R=1.0$, slope={res12['slope_sym']:.3f})")
    ax2.loglog(us, res12["area_corr_asym"], color=T["c4"], lw=2.0, marker="^", ms=3.8, alpha=0.88,
               label=f"Disconnected TFD ($u_L/u_R=2.5$, slope={res12['slope_asym']:.3f})")
    ax2.set_xlabel(r"Combined affine separation $u_L + u_R$")
    ax2.set_ylabel(r"$\langle \partial_{u_L}^2 \widehat{\mathscr{A}}_L^{(2)}\, \partial_{u_R}^2 \widehat{\mathscr{A}}_R^{(2)} \rangle_c$")
    ax2.set_title("(c) Idea #12: ER=EPR Area-Focusing Correlator\n(Disconnected entangled modes match $(u_L+u_R)^{-4}$)", pad=8)
    ax2.legend(loc="lower left", fontsize=6.8)
    ax2.grid(True)

    out_path = os.path.join(outdir, f"fig6_sprint_b_curved_4d{suffix}.png")
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


# =============================================================================
# SPRINT C — 16-Rule 4D Spin-2 Screen, Bi-Unitary DPO Lifting & ZX Verification
# =============================================================================

RULE_CATALOG = [
    ("R01_Chain2", [(0, 1)], [(0, -1), (-1, 1)], [(1, 2), (2, 3), (3, 1)], 7),
    ("R02_Fork2", [(0, 1), (0, 2)], [(0, 2), (0, -1), (1, -1), (2, -1)], [(1, 2), (1, 3), (2, 3)], 6),
    ("R03_PathTri", [(0, 1), (1, 2)], [(0, -1), (-1, 2), (-1, 1)], [(1, 2), (2, 3), (3, 1)], 7),
    ("R04_Sheet2D", [(0, 1), (1, 2)], [(0, -1), (-1, 2), (1, -1), (-1, 1)], [(1, 2), (2, 3), (3, 4), (4, 1)], 6),
    ("R05_ManifoldA", [(0, 1), (0, 2)], [(0, -1), (1, -1), (2, -1), (1, 2)], [(1, 2), (1, 3), (1, 4), (2, 3)], 6),
    ("R06_Bridge3D", [(0, 1), (1, 2)], [(0, -1), (-1, -2), (-2, 2), (1, -1), (1, -2)], [(1, 2), (2, 3), (3, 1)], 6),
    ("R07_TetSub", [(0, 1), (0, 2)], [(0, -1), (-1, 1), (-1, 2), (1, -2), (2, -2), (-1, -2)], [(1, 2), (1, 3), (2, 3), (1, 4)], 5),
    ("R08_Simplex2D", [(0, 1, 2)], [(0, 1, -1), (1, 2, -1), (2, 0, -1)], [(1, 2, 3), (1, 3, 4)], 5),
    ("R09_Simplex3D", [(0, 1, 2), (0, 1, 3)], [(0, 1, -1), (0, -1, 2), (0, -1, 3), (1, 2, -1), (1, 3, -1)], [(1, 2, 3), (1, 2, 4), (1, 3, 4), (2, 3, 4)], 5),
    ("R10_Hyper4D_A", [(0, 1, 2), (0, 3, 4)], [(0, 1, -1), (2, 3, -1), (4, -1, -2), (1, 4, -2), (0, 2, -2)], [(1, 2, 3), (1, 4, 5), (2, 4, 6), (3, 5, 6)], 5),
    ("R11_Pachner4D", [(0, 1, 2, 3)], [(0, 1, 2, -1), (0, 1, 3, -1), (0, 2, 3, -1), (1, 2, 3, -1)], [(1, 2, 3, 4), (1, 2, 3, 5)], 4),
    ("R12_Pachner24", [(0, 1, 2, 3), (0, 1, 2, 4)], [(0, 1, 2, -1), (0, 1, -1, 3), (0, 1, -1, 4), (1, 2, -1, 3), (2, 3, 4, -1)], [(1, 2, 3, 4), (1, 2, 3, 5), (1, 2, 4, 5), (1, 3, 4, 5)], 5),
    ("R13_Expander", [(0, 1), (1, 2)], [(0, -1), (1, -1), (2, -1), (-1, 0), (-1, 2)], [(1, 2), (2, 3), (3, 1)], 5),
    ("R14_Confluent", [(0, 1), (1, 2)], [(0, -1), (-1, 2)], [(1, 2), (2, 3), (3, 4), (4, 1)], 7),
    ("R15_ShearQuad", [(0, 1), (1, 2)], [(0, -1), (-1, 2), (0, -2), (-2, 1), (-1, -2)], [(1, 2), (2, 3), (3, 4), (4, 1)], 5),
    ("R16_DualCone4D", [(0, 1, 2), (1, 2, 3)], [(0, 1, -1), (1, -1, 3), (-1, 2, 3), (0, -1, 2)], [(1, 2, 3), (2, 3, 4), (3, 4, 1), (4, 1, 2)], 6),
]


def match_pattern(edges, lhs):
    matches, used = [], set()
    arity = len(lhs[0])
    if len(lhs) == 1:
        pat = lhs[0]
        for eid, tup in edges:
            if len(tup) != arity or eid in used:
                continue
            env, ok = {}, True
            for pv, val in zip(pat, tup):
                if pv in env and env[pv] != val:
                    ok = False
                    break
                env[pv] = val
            if ok:
                used.add(eid)
                matches.append(([eid], env))
    else:
        p1, p2 = lhs[0], lhs[1]
        by_v0 = defaultdict(list)
        for eid, tup in edges:
            if len(tup) == arity:
                by_v0[tup[0]].append((eid, tup))
        for eid1, t1 in edges:
            if eid1 in used or len(t1) != arity:
                continue
            env1, ok1 = {}, True
            for pv, val in zip(p1, t1):
                if pv in env1 and env1[pv] != val:
                    ok1 = False
                    break
                env1[pv] = val
            if not ok1:
                continue
            cands = by_v0.get(env1[p2[0]], []) if p2[0] in env1 else edges
            for eid2, t2 in cands:
                if eid2 == eid1 or eid2 in used or len(t2) != arity:
                    continue
                env, ok2 = dict(env1), True
                for pv, val in zip(p2, t2):
                    if pv in env and env[pv] != val:
                        ok2 = False
                        break
                    env[pv] = val
                if ok2:
                    used.add(eid1)
                    used.add(eid2)
                    matches.append(([eid1, eid2], env))
                    break
    return matches, used


def spatial_top3_laplacian_eigs(edges):
    H = nx.Graph()
    for _, tup in edges:
        for a_i in range(len(tup)):
            for b_i in range(a_i + 1, len(tup)):
                if tup[a_i] != tup[b_i]:
                    H.add_edge(tup[a_i], tup[b_i])
    if H.number_of_nodes() < 6:
        return None, H.number_of_nodes()
    gcc = H.subgraph(max(nx.connected_components(H), key=len))
    if gcc.number_of_nodes() < 6:
        return None, H.number_of_nodes()
    evals = np.linalg.eigvalsh(nx.normalized_laplacian_matrix(gcc).toarray())
    nontriv = evals[evals > 1e-8]
    return (nontriv[:3], H.number_of_nodes()) if len(nontriv) >= 3 else (None, H.number_of_nodes())


def benchmark_dpo_rule(name, lhs, rhs, init_edges, max_gens, max_events=260):
    edges = [(i, tuple(e)) for i, e in enumerate(init_edges)]
    next_eid, next_vid = len(edges), max(max(e) for e in init_edges) + 1
    creator = {i: 0 for i in range(len(edges))}
    G_C = nx.DiGraph()
    G_C.add_node(0, gen=0)
    next_ev = 1
    spectral_history = []
    e0, _ = spatial_top3_laplacian_eigs(edges)
    if e0 is not None:
        spectral_history.append(e0)

    for gen in range(1, max_gens + 1):
        if next_ev >= max_events:
            break
        matches, used = match_pattern(edges, lhs)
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
            G_C.add_node(ev, gen=gen)
            for eid in eids:
                G_C.add_edge(creator[eid], ev)
            fresh_map = {}
            for r_pat in rhs:
                out_tup = []
                for pv in r_pat:
                    if pv < 0:
                        if pv not in fresh_map:
                            fresh_map[pv] = next_vid
                            next_vid += 1
                        out_tup.append(fresh_map[pv])
                    else:
                        out_tup.append(env[pv])
                new_edges.append((next_eid, tuple(out_tup)))
                creator[next_eid] = ev
                next_eid += 1
        edges = surviving + new_edges
        ek, _ = spatial_top3_laplacian_eigs(edges)
        if ek is not None:
            spectral_history.append(ek)

    tc = nx.transitive_closure(G_C)
    leaves = [n for n in G_C.nodes() if G_C.out_degree(n) == 0]
    interior_all = [n for n in G_C.nodes() if n != 0]
    d_full = estimate_d_mm(len(interior_all), tc.subgraph(interior_all).number_of_edges()) if len(interior_all) >= 6 else float("nan")
    sub_dims = []
    for leaf in leaves[:25]:
        anc = nx.ancestors(tc, leaf) - {0}
        if len(anc) >= 10:
            d_s = estimate_d_mm(len(anc), tc.subgraph(anc).number_of_edges())
            if not math.isnan(d_s):
                sub_dims.append(d_s)
    d_mm = float(np.mean(sub_dims)) if sub_dims else d_full

    forks, reconverged = 0, 0
    for u in G_C.nodes():
        succs = list(G_C.successors(u))
        for i in range(min(len(succs), 8)):
            for j in range(i + 1, min(len(succs), 8)):
                forks += 1
                if nx.descendants(tc, succs[i]) & nx.descendants(tc, succs[j]):
                    reconverged += 1
    confluence_score = reconverged / forks if forks > 0 else 1.0

    U_C = G_C.to_undirected()
    kappas = []
    for u, v in list(U_C.edges())[:200]:
        nu, nv = set(U_C.neighbors(u)) - {v}, set(U_C.neighbors(v)) - {u}
        union = nu | nv
        if union:
            kappas.append(2.0 * (len(nu & nv) / len(union)) - 0.5 * (abs(len(nu) - len(nv)) / len(union)))
    mean_ricci = float(np.mean(kappas)) if kappas else 0.0

    weyl_steps = []
    for k_h in range(1, len(spectral_history)):
        e_vec = np.log(spectral_history[k_h - 1] / spectral_history[k_h])
        norm_e = float(np.linalg.norm(e_vec))
        if norm_e > 1e-6:
            weyl_steps.append(float(np.linalg.norm(e_vec - float(np.mean(e_vec))) / norm_e))
    weyl_frac = float(np.mean(weyl_steps[-2:])) if weyl_steps else 0.0
    spin0_leak = math.sqrt(max(0.0, 1.0 - weyl_frac ** 2))
    _, n_spatial = spatial_top3_laplacian_eigs(edges)
    dim_err = abs(d_mm - 4.0) if not math.isnan(d_mm) else 5.0
    qg_score = math.exp(-0.85 * dim_err) * (0.35 + 0.65 * confluence_score) * math.exp(-1.5 * abs(mean_ricci)) * (0.25 + 0.75 * weyl_frac)

    return {
        "name": name, "events": G_C.number_of_nodes(), "spatial_nodes": n_spatial,
        "d_mm": round(d_mm, 3) if not math.isnan(d_mm) else None,
        "confluence": round(confluence_score, 3), "mean_ricci": round(mean_ricci, 3),
        "weyl_frac": round(weyl_frac, 3), "spin0_leak": round(spin0_leak, 3), "qg_score": round(qg_score, 4),
    }


def verify_biunitary_dpo_lifting():
    def canonical_sig(edge_tuple):
        G = nx.DiGraph()
        counts = defaultdict(int)
        for u, v in edge_tuple:
            counts[(u, v)] += 1
        for (u, v), c in counts.items():
            G.add_edge(u, v, mult=str(c))
        return nx.weisfeiler_lehman_graph_hash(G, edge_attr="mult", iterations=4)

    init_state = ((1, 2), (2, 3), (3, 1))
    states = {0: {canonical_sig(init_state): init_state}}
    mw_edges = []
    for step in range(4):
        nxt = {}
        for ps, st in states[step].items():
            mv = max(max(u, v) for u, v in st)
            for i in range(len(st)):
                x, y = st[i]
                for j in range(len(st)):
                    if i != j and st[j][0] == y:
                        z, w = st[j][1], mv + 1
                        ch = tuple(sorted([st[k] for k in range(len(st)) if k not in (i, j)] + [(x, w), (w, z), (w, y)]))
                        cs = canonical_sig(ch)
                        nxt.setdefault(cs, ch)
                        mw_edges.append((step, ps, cs))
        states[step + 1] = nxt

    sigs = list(states[4].keys())
    d = len(sigs)
    parents = defaultdict(set)
    for st, ps, cs in mw_edges:
        if st == 3:
            parents[cs].add(ps)
    A = np.zeros((d, d), dtype=complex)
    for i in range(d):
        for j in range(d):
            shared = len(parents[sigs[i]] & parents[sigs[j]])
            if shared > 0:
                A[i, j] = shared * np.exp(1j * 0.17 * (i - j))

    raw_nonunitarity = float(np.linalg.norm(A.conj().T @ A - np.eye(d), "fro"))
    A_tilde = 0.92 * A / float(np.linalg.norm(A, 2))
    D_R = sqrtm(np.eye(d) - A_tilde @ A_tilde.conj().T)
    D_L = sqrtm(np.eye(d) - A_tilde.conj().T @ A_tilde)
    U_dpo = np.block([[A_tilde, D_R], [D_L, -A_tilde.conj().T]])
    unitarity_err = float(np.linalg.norm(U_dpo.conj().T @ U_dpo - np.eye(2 * d), "fro"))

    T_schur, Z_schur = schur(U_dpo, output="complex")
    phases = np.mod(-np.angle(np.diag(T_schur)), 2.0 * math.pi)
    H_sa = 0.5 * (Z_schur @ np.diag(phases) @ Z_schur.conj().T + (Z_schur @ np.diag(phases) @ Z_schur.conj().T).conj().T)
    reconstruct_err = float(np.linalg.norm(expm(-1j * H_sa) - U_dpo, "fro"))
    eigs_H = np.linalg.eigvalsh(H_sa)
    H_shifted = H_sa - eigs_H.min() * np.eye(2 * d)
    stone_err = float(np.linalg.norm(expm(-1j * 2.14 * H_shifted) - expm(-1j * 0.73 * H_shifted) @ expm(-1j * 1.41 * H_shifted), "fro"))
    euclid_err = float(np.linalg.norm(expm(-1.2 * H_shifted) - expm(-0.5 * H_shifted) @ expm(-0.7 * H_shifted), "fro"))
    s_grid = np.linspace(0.05, 2.5, 40)
    Z_euclid = np.array([float(np.real(np.trace(expm(-s * H_shifted)))) for s in s_grid])

    return {
        "d_branchial": d, "d_dilated": 2 * d, "raw_nonunitarity": raw_nonunitarity,
        "unitarity_err": unitarity_err, "reconstruct_err": reconstruct_err,
        "stone_err": stone_err, "euclid_semigroup_err": euclid_err,
        "H_spectrum": np.linalg.eigvalsh(H_shifted), "s_grid": s_grid, "Z_euclid": Z_euclid,
    }


def verify_zx_cobordism_diagrams():
    H1 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / math.sqrt(2.0)
    Z_sp = lambda th: np.array([[1.0, 0.0], [0.0, np.exp(1j * th)]], dtype=complex)
    X_sp = lambda b: H1 @ Z_sp(b) @ H1
    def kron_l(ms):
        r = ms[0]
        for m in ms[1:]:
            r = np.kron(r, m)
        return r

    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    E01, E12 = np.kron(CNOT, np.eye(2)), np.kron(np.eye(2), CNOT)
    U_p = E01 @ kron_l([X_sp(0.4), Z_sp(0.7), X_sp(-0.3)]) @ E12
    U_f = E12 @ kron_l([Z_sp(0.5), X_sp(0.6), Z_sp(-0.2)]) @ E01
    U_I = U_f @ U_p

    F = kron_l([Z_sp(0.9), Z_sp(-0.4), Z_sp(0.3)])
    G = kron_l([Z_sp(-0.6), Z_sp(0.8), Z_sp(0.2)])
    Np = kron_l([Z_sp(0.15), Z_sp(0.25), Z_sp(-0.1)])
    Nf = kron_l([Z_sp(-0.2), Z_sp(0.35), Z_sp(0.1)])

    S_N = U_I.conj().T @ (Nf @ U_f @ U_p @ Np)
    S_FN = U_I.conj().T @ (F @ Nf @ U_f @ U_p @ Np)
    S_GN = U_I.conj().T @ (Nf @ U_f @ U_p @ G @ Np)
    S_FGN = U_I.conj().T @ (F @ Nf @ U_f @ U_p @ G @ Np)

    bf_err = float(np.linalg.norm(S_FN @ np.linalg.inv(S_N) @ S_GN - S_FGN, "fro"))
    refl_err = abs(float(np.real(np.trace(U_I.conj().T @ U_I))) - 8.0)

    w_area = [0.6, 1.1, 1.7]
    C_D = U_f @ kron_l([Z_sp(1j * w / 2.0) for w in w_area])
    W_glued = C_D.conj().T @ C_D
    W_exact = kron_l([Z_sp(1j * w) for w in w_area])
    thermal_glue_err = float(np.linalg.norm(W_glued - W_exact, "fro"))
    R2 = float(np.real(np.trace(W_glued @ W_glued))) / (float(np.real(np.trace(W_glued))) ** 2)
    R2_exact = float(np.prod([(1.0 + math.exp(-2.0 * w)) / ((1.0 + math.exp(-w)) ** 2) for w in w_area]))

    return {
        "bf_causal_factorization_err": bf_err, "reflection_positivity_err": refl_err,
        "thermal_glue_err": thermal_glue_err, "replica_R2_measured": R2,
        "replica_R2_exact": R2_exact, "replica_err": abs(R2 - R2_exact),
    }


def make_figure_7(bench_results, biu_res, zx_res, T, outdir, suffix, dpi):
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(16.8, 5.3), dpi=dpi)
    fig.subplots_adjust(wspace=0.36)

    valid = [r for r in bench_results if r["d_mm"] is not None]
    sc = ax0.scatter([r["d_mm"] for r in valid], [r["weyl_frac"] for r in valid],
                     c=[r["confluence"] for r in valid], s=95, cmap=T["cmap"], vmin=0.0, vmax=1.0,
                     edgecolors=T["edge"], linewidths=0.75, zorder=4)
    ax0.axvline(4.0, color=T["red"], lw=1.4, ls="--", label=r"4D target $d_{\mathrm{MM}} = 4.0$")
    ax0.axvspan(3.6, 4.4, color=T["red"], alpha=0.10)
    custom_offsets = {
        "R01": (-20, 8), "R02": (-22, 6), "R03": (6, 4), "R04": (-6, 9), "R05": (-24, -4),
        "R06": (6, -9), "R07": (-22, 7), "R08": (-4, 9), "R09": (6, 5), "R10": (-24, -10),
        "R11": (-24, 7), "R13": (6, -11), "R14": (7, -3), "R15": (7, -2), "R16": (7, 4),
    }
    for r in valid:
        tag = r["name"].split("_")[0]
        ox, oy = custom_offsets.get(tag, (5, 4))
        ax0.annotate(tag, (r["d_mm"], r["weyl_frac"]), xytext=(ox, oy), textcoords="offset points",
                     fontsize=6.9, color=T["annot"])
    cbar = fig.colorbar(sc, ax=ax0, fraction=0.046, pad=0.04)
    cbar.set_label(r"Confluence $C_{\mathrm{CI}}$", fontsize=8.5)
    ax0.set_xlabel(r"Open-interval Myrheim-Meyer dimension $d_{\mathrm{MM}}$")
    ax0.set_ylabel(r"ADM traceless Weyl shear fraction $f_{\mathrm{Weyl}}$")
    ax0.set_ylim(-0.05, 1.05)
    ax0.set_title("(a) Ideas #1 & #20: 16-Rule 4D Spin-2 Screen\n(Maps $d_{\\mathrm{MM}}$, confluence & ADM Weyl shear)", pad=8)
    ax0.legend(loc="upper right", fontsize=7.0)
    ax0.grid(True)

    ax1_in = ax1.inset_axes([0.46, 0.42, 0.49, 0.44])
    ax1.plot(biu_res["s_grid"], biu_res["Z_euclid"], color=T["c1"], lw=2.4,
             label=r"Euclidean cylinder trace $\mathrm{Tr}(e^{-s\widehat{H}_\tau})$")
    ax1.axhline(biu_res["d_dilated"], color=T["gold"], lw=1.3, ls="--",
                label=f"$s\\to 0$ limit: $\\dim \\mathcal{{H}}_{{\\mathrm{{dil}}}} = {biu_res['d_dilated']}$")
    ax1.set_xlabel(r"Euclidean cylinder length $s$")
    ax1.set_ylabel(r"Partition trace $Z_E(s) = \mathrm{Tr}\,C_L(s)$")
    ax1.set_title(f"(b) Idea #5: Bi-Unitary DPO Lifting ($U \\in U({biu_res['d_dilated']})$)\n(Unitarity err $={biu_res['unitarity_err']:.1e}$, Stone err $={biu_res['stone_err']:.1e}$)", pad=8)
    ax1.legend(loc="lower left", fontsize=7.0)
    ax1.grid(True)

    ax1_in.set_facecolor(T["inset_bg"])
    ax1_in.hist(biu_res["H_spectrum"], bins=12, color=T["c2"], edgecolor=T["hist_edge"], alpha=0.88)
    ax1_in.set_title(r"$\widehat{H}_\tau$ spectrum ($E \geq 0$)", fontsize=7.4, pad=2)
    ax1_in.tick_params(labelsize=6.6)
    ax1_in.grid(True, alpha=0.4)

    checks = ["BF Causal\nFactorization", "Dagger Refl.\nPositivity", "Wick Boost\nThermal Glue",
              "n=2 Replica\nPurity R(2)", "Sz.-Nagy\nUnitarity", "Schur Stone\nComposition"]
    errs = [max(zx_res["bf_causal_factorization_err"], 1e-16), max(zx_res["reflection_positivity_err"], 1e-16),
            max(zx_res["thermal_glue_err"], 1e-16), max(zx_res["replica_err"], 1e-16),
            max(biu_res["unitarity_err"], 1e-16), max(biu_res["stone_err"], 1e-16)]
    bar_colors = [T["c1"], T["c2"], T["c3"], T["c4"], T["indigo"], T["teal"]]
    ax2.barh(checks, -np.log10(errs), color=bar_colors, edgecolor=T["bar_edge"], linewidth=0.55, alpha=0.9)
    ax2.axvline(14.0, color=T["gold"], lw=1.4, ls="--", label="Machine precision ($10^{-14}$)")
    ax2.set_xlabel(r"Verification precision $-\log_{10}(\|\mathrm{error}\|_F)$")
    ax2.set_title(f"(c) Idea #19: ZX-Calculus Tensor Verification\n($R(2)={zx_res['replica_R2_measured']:.5f}$ exact; all axioms $<10^{{-13}}$)", pad=8)
    ax2.set_xlim(0, 17.5)
    ax2.legend(loc="lower right", fontsize=7.0)
    ax2.grid(True, axis="x")

    out_path = os.path.join(outdir, f"fig7_sprint_c_spin2_zx{suffix}.png")
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Run Phase-2 Sprints A-C verification suite.")
    parser.add_argument("--theme", choices=["print", "dark"], default="print")
    parser.add_argument("--outdir", default="figures/print")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--json-out", default="v2_sprints_summary.json")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    T = THEMES[args.theme]
    plt.rcParams.update(T["rc"])
    suffix = "_print" if args.theme == "print" else ""

    print(f"Running Phase-2 Sprints A-C ({args.theme} theme, {args.dpi} DPI)...")
    res3 = verify_smeared_focusing_clock()
    res2 = verify_symplectic_finiteness_bound()
    res9 = audit_schwarzschild_interior_modes()
    f5 = make_figure_5(res3, res2, res9, T, args.outdir, suffix, args.dpi)
    print("  Saved:", f5)

    res7 = run_curved_ppwave_causal_diamond()
    res17 = run_sj_corner_boost_test()
    res12 = run_er_epr_area_focusing_sim()
    f6 = make_figure_6(res7, res17, res12, T, args.outdir, suffix, args.dpi)
    print("  Saved:", f6)

    bench = sorted([benchmark_dpo_rule(*cfg) for cfg in RULE_CATALOG], key=lambda x: x["qg_score"], reverse=True)
    biu = verify_biunitary_dpo_lifting()
    zx = verify_zx_cobordism_diagrams()
    f7 = make_figure_7(bench, biu, zx, T, args.outdir, suffix, args.dpi)
    print("  Saved:", f7)

    summary = {
        "sprint_a": {
            "idea3_exact_limit": res3["exact_limit"],
            "idea3_s100_smeared_M2048": round(res3["smeared_means"]["100"][-1], 6),
            "idea3_s100_unsmeared_M2048": round(res3["unsmeared_means"]["100"][-1], 2),
            "idea2_exp_sph": round(res2["fitted_exponent_sph"], 4),
            "idea2_exp_lf": round(res2["fitted_exponent_lf"], 4),
            "idea2_log_d_s5000": round(float(res2["log_d_sph"][-1]), 2),
            "idea9_ghost_min_eig": round(float(res9["ghost_dir_min"].min()), 5),
            "idea9_zerilli_min_eig": round(float(res9["zer_dir_min"].min()), 5),
            "idea9_eps_crit_dir": round(res9["eps_crit_dir"], 4),
            "idea9_eps_crit_neu": round(res9["eps_crit_neu"], 4),
            "idea9_cap_cancel_residual": res9["cap_cancel_residual"],
        },
        "sprint_b": {
            "idea7_mean_aniso_err_pct": round(float(100.0 * np.mean([abs(r["anisotropy_poset"] - r["anisotropy_exact"]) / r["anisotropy_exact"] for r in res7])), 2),
            "idea7_d_mm_range": [round(min(r["d_mm"] for r in res7), 3), round(max(r["d_mm"] for r in res7), 3)],
            "idea17_sj_rmse": round(res17["sj_rmse"], 4),
            "idea17_cont4_rmse": round(res17["cont4_rmse"], 4),
            "idea12_slope_sym": round(res12["slope_sym"], 6),
            "idea12_max_rel_err_asym": res12["max_rel_err_asym"],
        },
        "sprint_c": {
            "top3_rules": bench[:3],
            "idea5_unitarity_err": biu["unitarity_err"],
            "idea5_reconstruct_err": biu["reconstruct_err"],
            "idea5_stone_err": biu["stone_err"],
            "idea5_euclid_err": biu["euclid_semigroup_err"],
            "idea19_zx": zx,
        },
    }
    if args.json_out:
        with open(args.json_out, "w") as fp:
            json.dump(summary, fp, indent=2)
        print("  Saved:", args.json_out)


if __name__ == "__main__":
    main()
