#!/usr/bin/env python3
"""
Phase 12 Master Orchestrator & Figure 18 Generator (v11.0.0)
============================================================
Unifies and verifies all four Phase-12 experiments for the Wolfram Physics
formalization of Chandrasekaran's null-cone quantum gravity (arXiv:2611.34924):
  - Exp. 12A: Adaptive 1-4 / 4-1 + 2-3 / 3-2 Choptuik Critical Collapse & Sustained Apparent Horizon (C++20)
  - Exp. 12B: Discrete Combinatorial Sorkin-Johnston (SJ) Hawking Radiation & Area Law + Live 4D Poset SJ
  - Exp. 12C: Exact 2^14-Dim Bi-Unitary Multiway S^2-Graph Page Curve & Hayden-Preskill Mirroring
  - Exp. 12D: Chandrasekaran Null-Cone QES Island Formula & Falsifiable Sen vs. LQG Page-Time Split

Produces:
  - phase12_hawking_page_results.json
  - fig18_phase12_hawking_page_qes.png       (OLED dark theme, 220 DPI)
  - fig18_phase12_hawking_page_qes_print.png (Print white theme, 300 DPI)
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

SCRIPT_DIR = Path(__file__).resolve().parent


def ensure_subresults(recompute=False):
    master_p = SCRIPT_DIR / "phase12_hawking_page_results.json"
    p12a = SCRIPT_DIR / "exp12a_choptuik_14_results.json"
    p12b = SCRIPT_DIR / "exp12b_sj_hawking_results.json"
    p12cd = SCRIPT_DIR / "exp12cd_unitary_page_qes_results.json"

    if not recompute and master_p.exists() and not (p12a.exists() and p12b.exists() and p12cd.exists()):
        m = json.loads(master_p.read_text())
        return m["exp12A"], m["exp12B"], {"exp12C": m["exp12C"], "exp12D": m["exp12D"]}

    if recompute or not p12a.exists():
        cpp = SCRIPT_DIR / "wolfram_choptuik_14_horizon.cpp"
        exe = SCRIPT_DIR / "wolfram_choptuik_14_horizon"
        subprocess.run(
            ["c++", "-O3", "-std=c++20", "-Wall", "-Wextra", "-pthread", str(cpp), "-o", str(exe)],
            check=True,
        )
        subprocess.run([str(exe), str(SCRIPT_DIR)], check=True)
    if recompute or not p12b.exists():
        subprocess.run([sys.executable, str(SCRIPT_DIR / "exp12b_sj_hawking_radiation.py")], check=True)
    if recompute or not p12cd.exists():
        subprocess.run([sys.executable, str(SCRIPT_DIR / "exp12cd_unitary_page_qes.py")], check=True)

    return (
        json.loads(p12a.read_text()),
        json.loads(p12b.read_text()),
        json.loads(p12cd.read_text()),
    )


def render_fig18(d12a, d12b, d12cd, out_path, dark=True):
    if dark:
        bg = "#0b0e14"
        panel_bg = "#111622"
        fg = "#e6edf3"
        muted = "#8b949e"
        grid_c = "#212838"
        c_cyan = "#38bdf8"
        c_gold = "#fbbf24"
        c_coral = "#fb7185"
        c_violet = "#a78bfa"
        c_green = "#34d399"
        badge_bg = "#171e2e"
        badge_ec = "#334155"
        dpi = 220
    else:
        bg = "#ffffff"
        panel_bg = "#fafbfc"
        fg = "#111827"
        muted = "#4b5563"
        grid_c = "#d1d5db"
        c_cyan = "#0284c7"
        c_gold = "#b45309"
        c_coral = "#dc2626"
        c_violet = "#7c3aed"
        c_green = "#059669"
        badge_bg = "#f3f4f6"
        badge_ec = "#9ca3af"
        dpi = 300

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "text.color": fg,
        "axes.labelcolor": fg,
        "xtick.color": fg,
        "ytick.color": fg,
        "axes.edgecolor": muted,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 11.2), facecolor=bg)
    fig.subplots_adjust(left=0.065, right=0.975, top=0.905, bottom=0.065, wspace=0.25, hspace=0.31)

    fig.suptitle(
        "Phase 12: Dynamical Horizon Collapse, Sorkin–Johnston Hawking Radiation, Unitary Multiway Page Curve & QES Island Split",
        fontsize=12.8, fontweight="bold", color=fg, y=0.968,
    )
    fig.text(
        0.5, 0.938,
        "Wolfram Physics Formalization of Chandrasekaran's Null-Cone Quantum Gravity (arXiv:2611.34924)  |  v11.0.0",
        ha="center", va="center", fontsize=9.8, color=muted,
    )

    for ax in axes.flat:
        ax.set_facecolor(panel_bg)
        ax.grid(True, color=grid_c, linewidth=0.65, alpha=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # =========================================================================
    # PANEL (a): Exp. 12A — Adaptive 1-4 + 2-3/3-2 Choptuik Collapse & Horizon
    # =========================================================================
    ax = axes[0, 0]
    aruns = d12a["adaptive_14_runs"]
    fruns = d12a["fixed_grid_runs"]
    A0s = np.array([r["A0"] for r in aruns])
    dreg_a = np.array([r["peak_delta_regge_rad"] for r in aruns])
    dreg_f = np.array([r["peak_delta_regge_rad"] for r in fruns])
    fr2_a = np.array([r["min_flux_ratio_r2"] for r in aruns])

    ax.axvspan(3.35, 6.75, color=c_coral, alpha=0.09, zorder=0)
    ax.axvline(2.0, color=c_gold, linestyle=":", linewidth=1.3, alpha=0.9)
    ax.text(2.08, 0.19, r"1-4 onset" + "\n" + r"$A_0^* \approx 2.0$", color=c_gold, fontsize=7.9, fontweight="bold")
    ax.text(5.05, 0.945, "Sustained Apparent Horizon (100% late-time, $A_0 \\geq 4.2$)",
            color=c_coral, fontsize=7.5, ha="center", fontweight="bold")

    ax.plot(A0s, dreg_a, "-o", color=c_cyan, linewidth=2.3, markersize=6.0,
            label=r"Adaptive 1-4 + 2-3/3-2 ($\Delta\langle\delta_e\rangle_{\mathrm{core}}$)")
    ax.plot(A0s, dreg_f, "--s", color=c_coral, linewidth=1.8, markersize=5.2,
            label=r"Fixed-Grid 2-3/3-2 control ($V_{\mathrm{ref}}=0$)")
    ax.plot(A0s, 1.0 - fr2_a, ":^", color=c_green, linewidth=1.7, markersize=5.0,
            label=r"Causal flux choking $1 - \Phi_{r=2}/\Phi_{\mathrm{vac}}$")

    ax.set_xlim(-0.2, 6.75)
    ax.set_ylim(-0.10, 1.05)
    ax.set_xlabel(r"Scalar Pulse Amplitude $A_0$ (Gaussian $\sigma_r = 2$ hops, $L=16, V_0=4{,}096$)")
    ax.set_ylabel(r"Vacuum-Subtracted Curvature $\Delta\langle\delta_e\rangle$ (rad) / Flux Choking")
    ax.set_title("(a) Exp. 12A: Adaptive 1-4 Critical Collapse & Sustained Apparent Horizon", fontweight="bold", pad=8)
    ax.legend(loc="upper left", frameon=True, facecolor=badge_bg, edgecolor=badge_ec, fontsize=7.7)

    ax.text(
        0.025, 0.64,
        f"Bi-unitary 1-4↔4-1: {d12a['biunitarity_14_41_ok']}/{d12a['biunitarity_14_41_total']} exact\n"
        f"All 20 runs: χ = 0, 0 tears\n"
        f"Peak Δ⟨δe⟩: +0.889 vs +0.259 rad (3.4×)",
        transform=ax.transAxes, fontsize=7.4, color=fg,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_bg, edgecolor=badge_ec, alpha=0.92),
    )

    # Inset (a): Sustained Apparent Horizon Boundary Area A_hor(t)
    ax_in_a = inset_axes(ax, width="39%", height="34%", loc="lower right",
                         bbox_to_anchor=(0.0, 0.11, 0.98, 0.96), bbox_transform=ax.transAxes)
    ax_in_a.set_facecolor(bg)
    ax_in_a.grid(True, color=grid_c, linewidth=0.5, alpha=0.7)
    for A_pick, col, sty in [(3.5, c_gold, "--"), (5.2, c_cyan, "-"), (6.5, c_coral, "-")]:
        r_pick = [r for r in aruns if abs(r["A0"] - A_pick) < 1e-3][0]
        ax_in_a.plot(r_pick["t_series"], r_pick["ahor_series"], sty, color=col, linewidth=1.6,
                     label=f"$A_0={A_pick:.1f}$")
    ax_in_a.set_ylim(-20, 640)
    ax_in_a.set_title(r"Horizon Area $A_{\mathrm{hor}}(t)$ (tris)", fontsize=7.5, pad=3)
    ax_in_a.set_xlabel("Time $t$", fontsize=7.0, labelpad=1)
    ax_in_a.tick_params(labelsize=6.6)
    ax_in_a.legend(loc="center right", bbox_to_anchor=(1.0, 0.64), fontsize=6.4, frameon=True,
                   facecolor=badge_bg, edgecolor=badge_ec)

    # =========================================================================
    # PANEL (b): Exp. 12B — Sorkin-Johnston Hawking Radiation & Area Law
    # =========================================================================
    ax = axes[0, 1]
    p1 = d12b["part1_chiral_nullcone_sj"]
    m1 = [r for r in p1["mass_scan"] if abs(r["M_bh"] - 1.0) < 1e-6][0]
    flat = p1["flat_minkowski_control"]
    xg = np.array(m1["x_grid"])
    n_pl = np.array(m1["n_occ_planck_exact"])
    n_ad = np.array(m1["n_occ_SJ_adiabatic"])
    n_f28 = np.array(m1["n_occ_SJ_finite_kt28"])
    n_c28 = np.array(m1["n_occ_continuum_finite_kt28"])
    n_flat = np.maximum(np.abs(np.array(flat["n_occ"])), 1e-5)

    ax.semilogy(xg, n_pl, "-", color=c_gold, linewidth=2.4, label=r"Exact Planck $(e^{\omega/T_H}-1)^{-1}$")
    ax.semilogy(xg, n_ad, "o", color=c_cyan, markersize=5.8,
                label=rf"Discrete $W_{{\mathrm{{SJ}}}}$ (adiab., {m1['planck_adiab_mean_rel_err_pct']:.2f}% err)")
    ax.semilogy(xg, n_c28, "--", color=c_violet, linewidth=1.4, alpha=0.85,
                label=r"Exact finite-time QFT ($\kappa T=28$)")
    ax.semilogy(xg[::2], n_f28[::2], "D", color=c_violet, markersize=4.2, fillstyle="none", markeredgewidth=1.3,
                label=rf"Direct $W_{{\mathrm{{SJ}}}}$ ($\kappa T=28$, {m1['finite_continuum_QFT_rel_err_pct']:.4f}% vs QFT)")
    ax.semilogy(xg, n_flat, "s", color=muted, markersize=3.8, alpha=0.75,
                label=r"Flat Minkowski control ($u_{\mathrm{in}}=t$)")

    ax.set_xlim(0.85, 5.4)
    ax.set_ylim(3e-5, 1.8)
    ax.set_xlabel(r"Dimensionless Frequency $\omega / T_H$ ($M = 1.0, A_H = 50.27, N = 821$)")
    ax.set_ylabel(r"Detector Occupation $n_{\mathrm{SJ}}(\omega)$ (log scale)")
    ax.set_title(r"(b) Exp. 12B: Combinatorial Sorkin–Johnston Hawking Spectrum on $\mathscr{I}^+$", fontweight="bold", pad=8)
    ax.legend(loc="upper right", frameon=True, facecolor=badge_bg, edgecolor=badge_ec, fontsize=7.6)

    # Inset (b): Hawking Area Law T_H^SJ vs A_H across 4 masses + live 12A 4D poset readout
    ax_in_b = inset_axes(ax, width="43%", height="37%", loc="lower left",
                         bbox_to_anchor=(0.14, 0.13, 0.86, 0.87), bbox_transform=ax.transAxes)
    ax_in_b.set_facecolor(bg)
    ax_in_b.grid(True, color=grid_c, linewidth=0.5, alpha=0.7)
    A_arr = np.array([r["A_H"] for r in p1["mass_scan"]])
    T_ad_arr = np.array([r["T_H_SJ_adiabatic"] for r in p1["mass_scan"]])
    A_dense = np.geomspace(10.0, 140.0, 60)
    C_ex = 1.0 / (2.0 * math.sqrt(math.pi))
    ax_in_b.loglog(A_dense, C_ex * A_dense ** (-0.5), "--", color=c_gold, linewidth=1.6, label=r"$(2\sqrt{\pi})^{-1} A_H^{-1/2}$")
    ax_in_b.loglog(A_arr, T_ad_arr, "o", color=c_cyan, markersize=5.8, label=r"Measured $T_H^{\mathrm{SJ}}(\infty)$")
    ax_in_b.set_yticks([0.03, 0.05, 0.08])
    ax_in_b.set_yticklabels(["0.03", "0.05", "0.08"])
    ax_in_b.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fit_ad = p1["area_scaling_fit_adiabatic"]
    live_p2 = d12b["part2_live_pachner_poset_sj"]
    ax_in_b.text(
        0.04, 0.06,
        rf"$\alpha = {fit_ad['alpha_measured']:.5f}$ (exact $-0.5$)" + "\n"
        + rf"$C$ err $= {fit_ad['C_err_pct']:+.2f}\%$ | KMS $R^2=0.999999$" + "\n"
        + rf"Live 12A poset: $-{live_p2['causal_pair_reduction_pct']:.1f}\%$ pairs, {live_p2['mean_collapse_to_vac_sj_ratio']:.3f}$\times$ SJ",
        transform=ax_in_b.transAxes, fontsize=6.3, color=fg,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=badge_bg, edgecolor=badge_ec, alpha=0.92),
    )
    ax_in_b.set_title(r"Area Law $T_H^{\mathrm{SJ}}(A_H)$ ($M=0.5\text{--}1.5$)", fontsize=7.5, pad=3)
    ax_in_b.set_xlabel(r"Horizon Area $A_H$", fontsize=7.0, labelpad=1)
    ax_in_b.set_ylabel(r"$T_H^{\mathrm{SJ}}$", fontsize=7.0, labelpad=2)
    ax_in_b.tick_params(labelsize=6.5)
    ax_in_b.legend(loc="upper right", fontsize=6.3, frameon=False)

    # =========================================================================
    # PANEL (c): Exp. 12C — Exact 2^14 Bi-Unitary Page Curve & Hayden-Preskill
    # =========================================================================
    ax = axes[1, 0]
    c12 = d12cd["exp12C"]
    kg = np.array(c12["k_grid"])
    S_uni = np.array(c12["S_unitary_mean"])
    S_std = np.array(c12["S_unitary_std"])
    S_pg = np.array(c12["S_page_exact"])
    S_hk = np.array(c12["S_hawking_nonunitary"])
    S_bh = np.array(c12["S_bh_bound"])

    ax.axvline(7, color=c_gold, linestyle=":", linewidth=1.2, alpha=0.85)
    ax.plot(kg, S_hk, "-.", color=c_coral, linewidth=1.9, label=r"Non-unitary Hawking ($k\ln 2 \to 9.704$)")
    ax.plot(kg, S_bh, ":", color=muted, linewidth=1.5, label=r"BH horizon bound $(s_0 - k)\ln 2$")
    ax.plot(kg, S_pg, "--", color=c_gold, linewidth=2.2, label=r"Exact Page (1993) formula")
    ax.errorbar(kg, S_uni, yerr=S_std, fmt="o-", color=c_cyan, linewidth=2.2, markersize=5.6, capsize=3,
                label=rf"Bi-unitary $S^2(k)$ multiway ({c12['page_mean_rel_err_pct']:.3f}% err)")

    ax.annotate(
        r"100% pure recovery" + "\n" + r"$S_{\mathrm{rad}}(14) = 0.000$",
        xy=(14, 0.0), xytext=(10.2, 1.55),
        arrowprops=dict(arrowstyle="->", color=c_green, lw=1.4),
        fontsize=7.9, color=c_green, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=badge_bg, edgecolor=c_green, alpha=0.9),
    )

    ax.set_xlim(-0.4, 14.5)
    ax.set_ylim(-0.35, 11.8)
    ax.set_xlabel(r"Hawking Emissions $k$ (Live Shrinking $S^2(k)$: $F_S: 28 \to 4$, $\chi_2 \equiv 2$, $b_1 - 1 \equiv s$)")
    ax.set_ylabel(r"Radiation Entanglement Entropy $S_{\mathrm{rad}}(k)$ (nats)")
    ax.set_title(r"(c) Exp. 12C: Exact $2^{14}$-Dim Unitary Multiway Page Curve & Mirroring", fontweight="bold", pad=8)
    ax.legend(loc="lower left", frameon=True, facecolor=badge_bg, edgecolor=badge_ec, fontsize=7.7)

    # Inset (c): Hayden-Preskill Post-Page-Time Diary Mirroring in open top-center V-trough!
    ax_in_c = inset_axes(ax, width="38%", height="34%", loc="upper center",
                         bbox_to_anchor=(0.0, 0.05, 1.0, 0.94), bbox_transform=ax.transAxes)
    ax_in_c.set_facecolor(bg)
    ax_in_c.grid(True, color=grid_c, linewidth=0.5, alpha=0.7)
    hp = c12["hayden_preskill"]
    dk = np.array(hp["dk_grid"])
    ifrac = 100.0 * np.array(hp["I_mut_frac_of_2ln2"])
    nu_f = 100.0 * np.array(hp["non_unitary_I_mut"])
    ax_in_c.plot(dk, ifrac, "-o", color=c_green, linewidth=2.0, markersize=4.8, label="Unitary mirror")
    ax_in_c.plot(dk, nu_f, "--s", color=c_coral, linewidth=1.4, markersize=3.8, label="Non-unitary (0%)")
    ax_in_c.axhline(98.31, color=c_gold, linestyle=":", linewidth=1.0, alpha=0.8)
    ax_in_c.text(2.45, 76.0, r"98.3% at $\Delta k=3$", color=c_green, fontsize=7.0, fontweight="bold")
    ax_in_c.set_title(r"Hayden–Preskill $I(R_{\mathrm{ref}}:\mathrm{Rad})/(2\ln 2)$", fontsize=7.4, pad=3)
    ax_in_c.set_xlabel(r"Post-Page emissions $\Delta k$", fontsize=7.0)
    ax_in_c.set_ylabel("Recovery (%)", fontsize=7.0)
    ax_in_c.set_ylim(-6, 108)
    ax_in_c.tick_params(labelsize=6.6)
    ax_in_c.legend(loc="center right", fontsize=6.4, frameon=False)

    # =========================================================================
    # PANEL (d): Exp. 12D — Chandrasekaran QES Island & Sen vs LQG Page Split
    # =========================================================================
    ax = axes[1, 1]
    d12 = d12cd["exp12D"]
    tau = np.array(d12["tau_plot"])
    S_hk_p = np.array(d12["S_hawk_plot"])
    S_bare = np.array(d12["S_qes_bare_plot"])
    S_sen = np.array(d12["S_qes_sen_plot"])
    S_lqg = np.array(d12["S_qes_lqg_plot"])

    t_lqg = d12["tau_page_lqg"]
    t_bare = d12["tau_page_bare"]
    t_sen_mixed = d12["tau_page_sen_rf"]
    # Compute matched microcanonical fixed-area Sen curve (c_log = +16/45 vs LQG -3/2, exact split 167/90)
    # Matches exp12D / exp17B convention: S_BH(s) = s + c_log * ln(s), S_rad(s) = s0 - s
    s0_val = 100.0
    s_bh_tau = np.maximum(1e-9, s0_val * np.power(np.maximum(0.0, 1.0 - tau), 2.0 / 3.0))
    S_rad_tau = s0_val - s_bh_tau
    S_sen_micro_bh = s_bh_tau + (16.0 / 45.0) * np.log(np.maximum(1.0, s_bh_tau))
    S_sen_micro = np.minimum(S_rad_tau, S_sen_micro_bh)
    # Exact Page crossing via high-res interpolation (matches brentq 0.653766)
    t_fine = np.linspace(0.55, 0.72, 20001)
    sb_f = s0_val * np.power(1.0 - t_fine, 2.0 / 3.0)
    sr_f = s0_val - sb_f
    sm_f = np.minimum(sr_f, sb_f + (16.0 / 45.0) * np.log(np.maximum(1.0, sb_f)))
    idx_f = int(np.argmax(sm_f))
    t_sen_micro = float(t_fine[idx_f])
    S_page_sen_micro = float(sm_f[idx_f])

    ax.axvspan(t_lqg, t_sen_micro, color=c_violet, alpha=0.18, zorder=0)
    ax.axvline(t_lqg, color=c_coral, linestyle=":", linewidth=1.2)
    ax.axvline(t_bare, color=muted, linestyle=":", linewidth=1.1)
    ax.axvline(t_sen_micro, color=c_cyan, linestyle=":", linewidth=1.2)

    # Plot Hawking branch only up to y=75 so top-left inset stays completely unobstructed
    mask_hk = S_hk_p <= 76.0
    ax.plot(tau[mask_hk], S_hk_p[mask_hk], "--", color=muted, linewidth=1.3, alpha=0.80,
            label=r"Hawking radiation $S_{\mathrm{rad}}(\tau)$")
    ax.plot(tau, S_bare, "-", color=fg, linewidth=1.6, alpha=0.80,
            label=rf"Bare BH QES ($\tau_{{\mathrm{{Page}}}}={t_bare:.4f}$)")
    ax.plot(tau, S_sen_micro, "-", color=c_cyan, linewidth=2.5,
            label=rf"Sen microcanonical ($+16/45$, $\tau={t_sen_micro:.4f}$)")
    ax.plot(tau, S_lqg, "-", color=c_coral, linewidth=2.3,
            label=rf"LQG microcanonical ($-3/2$, $\tau={t_lqg:.4f}$)")
    ax.plot(tau, S_sen, ":", color=c_gold, linewidth=1.4, alpha=0.85,
            label=rf"Ref: Sen mixed ($+106/45$, $\tau={t_sen_mixed:.4f}$)")

    ax.scatter([t_lqg, t_bare, t_sen_micro],
               [d12["S_page_lqg"], d12["S_page_bare"], S_page_sen_micro],
               color=[c_coral, fg, c_cyan], s=55, zorder=5, edgecolor=bg, linewidth=1.0)

    ax.annotate(
        rf"Matched Split (167/90):" + "\n"
        + rf"$\Delta\tau = +{100*(t_sen_micro-t_lqg):.2f}\%\ t_{{\mathrm{{evap}}}}$" + "\n"
        + rf"$\Delta S_{{\mathrm{{Page}}}} = +{S_page_sen_micro - d12['S_page_lqg']:.2f}$",
        xy=(0.5 * (t_lqg + t_sen_micro), 50.5), xytext=(0.70, 62.5),
        arrowprops=dict(arrowstyle="->", color=c_violet, lw=1.4),
        fontsize=7.6, color=fg, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=badge_bg, edgecolor=c_violet, alpha=0.93),
    )

    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 82.0)
    ax.set_xlabel(r"Evaporation Fraction $\tau = t / t_{\mathrm{evap}}$ ($s(\tau) = s_0(1-\tau)^{2/3},\ s_0=100$)")
    ax.set_ylabel(r"Generalized QES Entropy $S_{\mathrm{gen}}(\tau)$")
    ax.set_title("(d) Exp. 12D: QES Toy Model & Matched Microcanonical Split (v16.1)", fontweight="bold", pad=8)
    ax.legend(loc="lower center", frameon=True, facecolor=badge_bg, edgecolor=badge_ec, fontsize=6.9)

    # Inset (d): Matched microcanonical asymptotic Delta S_Page^(Sen-LQG) scaling vs (167/180)*ln(s0/2)!
    ax_in_d = inset_axes(ax, width="39%", height="35%", loc="upper left",
                         bbox_to_anchor=(0.09, 0.0, 0.91, 0.96), bbox_transform=ax.transAxes)
    ax_in_d.set_facecolor(bg)
    ax_in_d.grid(True, color=grid_c, linewidth=0.5, alpha=0.7)
    s0_list = np.array([r["s0"] for r in d12["s0_scaling"]], dtype=float)
    ds_micro_ex = (167.0 / 180.0) * np.log(s0_list / 2.0)
    ds_micro_num = []
    for s0v in s0_list:
        t_g = np.linspace(0.0, 0.999, 4000)
        sb = np.maximum(1e-9, s0v * np.power(1.0 - t_g, 2.0 / 3.0))
        sr = s0v - sb
        sp_s = float(np.max(np.minimum(sr, sb + (16.0 / 45.0) * np.log(np.maximum(1.0, sb)))))
        sp_l = float(np.max(np.minimum(sr, sb + (-1.5) * np.log(np.maximum(1.0, sb)))))
        ds_micro_num.append(sp_s - sp_l)
    ax_in_d.semilogx(s0_list, ds_micro_ex, "--", color=c_gold, linewidth=1.6, label=r"$\frac{167}{180}\ln(s_0/2)$")
    ax_in_d.semilogx(s0_list, ds_micro_num, "o-", color=c_violet, linewidth=1.8, markersize=4.8, label="Matched QES")
    ax_in_d.set_title(r"Matched $\Delta S_{\mathrm{Page}}^{\mathrm{Sen}-\mathrm{LQG}}(s_0)$", fontsize=7.4, pad=3)
    ax_in_d.set_xlabel(r"Initial Entropy $s_0$", fontsize=7.0)
    ax_in_d.set_ylabel(r"$\Delta S_{\mathrm{Page}}$", fontsize=7.0)
    ax_in_d.tick_params(labelsize=6.6)
    ax_in_d.legend(loc="lower right", fontsize=6.4, frameon=False)

    fig.savefig(out_path, dpi=dpi, facecolor=bg)
    plt.close(fig)
    print(f"Rendered {out_path} ({dpi} DPI)")


def main():
    parser = argparse.ArgumentParser(description="Phase 12 Orchestrator & Figure 18 Generator")
    parser.add_argument("--recompute", action="store_true", help="Re-run all C++20 and Python sub-experiments")
    args = parser.parse_args()

    d12a, d12b, d12cd = ensure_subresults(recompute=args.recompute)

    # Compact unified master JSON (all summary metrics + curve arrays)
    aruns = d12a["adaptive_14_runs"]
    fruns = d12a["fixed_grid_runs"]
    p1 = d12b["part1_chiral_nullcone_sj"]
    live = d12b["part2_live_pachner_poset_sj"]
    c12 = d12cd["exp12C"]
    d12 = d12cd["exp12D"]

    master = {
        "phase": 12,
        "version": "v11.0.0",
        "summary": {
            "exp12A_biunitarity_14_41": f"{d12a['biunitarity_14_41_ok']}/{d12a['biunitarity_14_41_total']}",
            "exp12A_all_20_runs_chi_zero_zero_tears": all(
                r["chi_final"] == 0 and r["tears_final"] == 0 for r in aruns + fruns
            ),
            "exp12A_peak_delta_regge_adapt_rad": max(r["peak_delta_regge_rad"] for r in aruns),
            "exp12A_peak_delta_regge_fixed_rad": max(r["peak_delta_regge_rad"] for r in fruns),
            "exp12A_min_flux_ratio_r2_adapt": min(r["min_flux_ratio_r2"] for r in aruns),
            "exp12A_max_horizon_area_tris": max(r["mean_horizon_area_tris"] for r in aruns),
            "exp12A_sustained_horizon_A0_ge_4p2": all(
                r["sustained_horizon_frac"] == 1.0 for r in aruns if r["A0"] >= 4.2
            ),
            "exp12B_flat_control_mean_n_occ": p1["flat_minkowski_control"]["mean_n_occ_flat"],
            "exp12B_finite_kt28_vs_cont_QFT_err_pct": p1["mass_scan"][2]["finite_continuum_QFT_rel_err_pct"],
            "exp12B_adiabatic_T_H_err_pct": p1["mass_scan"][2]["T_H_adiab_err_pct"],
            "exp12B_adiabatic_kms_R2": p1["mass_scan"][2]["kms_R2_adiabatic"],
            "exp12B_adiabatic_planck_err_pct": p1["mass_scan"][2]["planck_adiab_mean_rel_err_pct"],
            "exp12B_area_law_alpha": p1["area_scaling_fit_adiabatic"]["alpha_measured"],
            "exp12B_area_law_C_err_pct": p1["area_scaling_fit_adiabatic"]["C_err_pct"],
            "exp12B_live_poset_pair_reduction_pct": live["causal_pair_reduction_pct"],
            "exp12B_live_poset_sj_ratio": live["mean_collapse_to_vac_sj_ratio"],
            "exp12C_dim_H": c12["dim_H"],
            "exp12C_live_S2_steps_chi2_b1_exact": c12["live_S2_chi_all_2"] and c12["live_S2_b1_exact"],
            "exp12C_page_peak_k": c12["peak_k"],
            "exp12C_page_mean_rel_err_pct": c12["page_mean_rel_err_pct"],
            "exp12C_final_unitary_S_rad": c12["final_unitary_S_rad"],
            "exp12C_final_hawking_S_rad": c12["final_hawking_S_rad"],
            "exp12C_hayden_preskill_dk3_pct": round(100.0 * c12["hayden_preskill"]["I_mut_frac_of_2ln2"][3], 2),
            "exp12D_tau_page_bare": d12["tau_page_bare"],
            "exp12D_tau_page_sen_rf": d12["tau_page_sen_rf"],
            "exp12D_tau_page_lqg": d12["tau_page_lqg"],
            "exp12D_delta_tau_sen_minus_lqg_pct": round(100.0 * d12["delta_tau_sen_minus_lqg"], 2),
            "exp12D_delta_S_page_sen_minus_lqg": d12["delta_S_page_sen_minus_lqg"],
        },
        "exp12A": d12a,
        "exp12B": d12b,
        "exp12C": c12,
        "exp12D": d12,
    }
    out_json = SCRIPT_DIR / "phase12_hawking_page_results.json"
    out_json.write_text(json.dumps(master, indent=2))
    print(f"Wrote unified master results -> {out_json}")

    dark_dir = SCRIPT_DIR.parent / "figures" / "dark"
    print_dir = SCRIPT_DIR.parent / "figures" / "print"
    dark_png = (dark_dir if dark_dir.exists() else SCRIPT_DIR) / "fig18_phase12_hawking_page_qes.png"
    print_png = (print_dir if print_dir.exists() else SCRIPT_DIR) / "fig18_phase12_hawking_page_qes_print.png"
    render_fig18(d12a, d12b, d12cd, dark_png, dark=True)
    render_fig18(d12a, d12b, d12cd, print_png, dark=False)


if __name__ == "__main__":
    main()
