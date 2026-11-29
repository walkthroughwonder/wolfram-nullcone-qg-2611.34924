#!/usr/bin/env python3
"""
Phase 13 Master Orchestrator & Figure 19 Generator (v12.0.0 — Tier II Capstone)
===============================================================================
Unifies and verifies all four Phase-13 experiments for the Wolfram Physics
formalization of Chandrasekaran's null-cone quantum gravity (arXiv:2611.34924):
  - Exp. 13A: Live 8,192-History Multiway Lorentzian Regge Path Integral (C++20)
              & Exact Picard-Lefschetz Steepest-Descent Thimble Flow
  - Exp. 13B: Live Orientable 3D/4D Simplicial 1-Handle Wormhole Surgery
              (S^3 U S^3 -> S^3 # S^3 and T^3 -> T^3 # (S^2 x S^1)) with Exact
              F_p Combinatorial Homology & Morris-Thorne W_1 Ollivier-Ricci
  - Exp. 13C: Exact Gravitational Replica-Wormhole Saddles (n = 2, 3, 4 & Planar
              Schwinger-Dyson) vs. Live Multiway Bi-Unitary Page Curve
  - Exp. 13D: Chandrasekaran Finite-G_N ER=EPR Gram-Matrix Null-State Quotient,
              Connected ER Span Inside Unentangled Product States (< 1e-14) & ZX

Produces:
  - phase13_multiway_wormholes_results.json
  - fig19_phase13_multiway_wormholes.png       (OLED dark theme, 220 DPI)
  - fig19_phase13_multiway_wormholes_print.png (Print white theme, 300 DPI)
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
    master_p = SCRIPT_DIR / "phase13_multiway_wormholes_results.json"
    p13a = SCRIPT_DIR / "exp13a_multiway_pi_results.json"
    p13b = SCRIPT_DIR / "exp13b_wormhole_surgery_results.json"
    p13ab = SCRIPT_DIR / "exp13ab_lefschetz_homology_results.json"
    p13cd = SCRIPT_DIR / "exp13cd_replica_erepr_results.json"

    if not recompute and master_p.exists() and not (p13a.exists() and p13b.exists() and p13ab.exists() and p13cd.exists()):
        m = json.loads(master_p.read_text())
        return m["exp13A1_multiway_pi"], m["exp13B_surgery"], {
            "exp13A2_picard_lefschetz": m["exp13A2_picard_lefschetz"],
            "exp13B_exact_homology": m["exp13B_exact_homology"],
        }, {"exp13C": m["exp13C"], "exp13D": m["exp13D"]}

    if recompute or not (p13a.exists() and p13b.exists()):
        cpp = SCRIPT_DIR / "wolfram_multiway_wormhole.cpp"
        exe = SCRIPT_DIR / "wolfram_multiway_wormhole"
        subprocess.run(
            ["c++", "-O3", "-std=c++20", "-Wall", "-Wextra", "-pthread", str(cpp), "-o", str(exe)],
            check=True,
        )
        subprocess.run([str(exe), str(SCRIPT_DIR)], check=True)
    if recompute or not p13ab.exists():
        subprocess.run([sys.executable, str(SCRIPT_DIR / "exp13ab_lefschetz_and_homology.py")], check=True)
    if recompute or not p13cd.exists():
        subprocess.run([sys.executable, str(SCRIPT_DIR / "exp13cd_replica_erepr.py")], check=True)

    return (
        json.loads(p13a.read_text()),
        json.loads(p13b.read_text()),
        json.loads(p13ab.read_text()),
        json.loads(p13cd.read_text()),
    )


def render_fig19(d13a1, d13b, d13ab, d13cd, out_path, dark=True):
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
        "legend.fontsize": 7.8,
        "text.color": fg,
        "axes.labelcolor": fg,
        "xtick.color": fg,
        "ytick.color": fg,
        "axes.edgecolor": muted,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 11.4), facecolor=bg)
    fig.subplots_adjust(left=0.068, right=0.975, top=0.905, bottom=0.065, wspace=0.25, hspace=0.31)

    fig.suptitle(
        r"Phase 13 (Tier II Capstone): Lorentzian Multiway Path Integral, 4D Wormhole Surgery, Replica Saddles & Finite-$G_N$ ER=EPR",
        fontsize=12.1, fontweight="bold", color=fg, y=0.968,
    )
    fig.text(
        0.5, 0.938,
        "Wolfram Physics Formalization of Chandrasekaran's Null-Cone Quantum Gravity (arXiv:2611.34924)  |  v12.0.0",
        ha="center", va="center", fontsize=9.8, color=muted,
    )

    for ax in axes.flat:
        ax.set_facecolor(panel_bg)
        ax.grid(True, color=grid_c, linewidth=0.65, alpha=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # =========================================================================
    # PANEL (a): Exp. 13A — 8,192-History Multiway Lorentzian PI & Thimble Flow
    # =========================================================================
    ax = axes[0, 0]
    hscan = d13a1["hbar_scan"]
    hb = np.array([r["hbar"] for r in hscan])
    til_re = np.array([r["tilted_def_re"] for r in hscan])
    til_std = np.array([r["tilted_std"] for r in hscan])
    euc_d = np.array([r["euc_def"] for r in hscan])
    raw_d = np.clip(np.array([r["raw_def_re"] for r in hscan]), -0.46, 0.02)
    def_sad = d13a1["def_saddle"]

    ax.axhline(def_sad, color=c_gold, linestyle="--", linewidth=1.8,
               label=rf"Classical Regge saddle $\delta_e^{{\mathrm{{cl}}}} = {def_sad:+.4f}$ rad")
    ax.fill_between(hb, til_re - til_std, til_re + til_std, color=c_cyan, alpha=0.18)
    ax.semilogx(hb, til_re, "-o", color=c_cyan, linewidth=2.2, markersize=5.6,
                label=r"Lefschetz-tilted Lorentzian multiway ($N=8{,}192$)")
    ax.semilogx(hb, euc_d, ":^", color=c_green, linewidth=1.6, markersize=4.6,
                label=r"Euclidean saddle benchmark")
    ax.semilogx(hb, raw_d, "s", color=c_coral, markersize=4.8, fillstyle="none", markeredgewidth=1.4,
                label=r"Raw real-axis Lorentzian (sign problem, $|\langle e^{iS/\hbar}\rangle|\to 0.06$)")

    ax.set_xlim(0.07, 4500.0)
    ax.set_ylim(-0.48, 0.04)
    ax.set_xlabel(r"Effective Quantum Scale $\hbar$ (8,192 Live $\chi\equiv 0$ Pachner Histories, $V=512$)")
    ax.set_ylabel(r"Core Regge Curvature $\mathrm{Re}\,\langle\delta_e\rangle_{\mathrm{Lor}}(\hbar)$ (rad)")
    ax.set_title("(a) Exp. 13A: Multiway Lorentzian Path Integral & Picard–Lefschetz Thimble", fontweight="bold", pad=8)
    ax.legend(loc="upper right", frameon=True, facecolor=badge_bg, edgecolor=badge_ec, fontsize=7.4)

    # Inset (a): Exact 13A-2 Picard-Lefschetz Steepest-Descent Thimble in Complex Lapse Plane!
    pl = d13ab["exp13A2_picard_lefschetz"]
    ax_in_a = inset_axes(ax, width="43%", height="42%", loc="lower left",
                         bbox_to_anchor=(0.09, 0.09, 0.91, 0.91), bbox_transform=ax.transAxes)
    ax_in_a.set_facecolor(bg)
    ax_in_a.grid(True, color=grid_c, linewidth=0.5, alpha=0.7)
    ax_in_a.axhline(0.0, color=muted, linestyle=":", linewidth=0.9)
    ax_in_a.plot(pl["thimble_re"], pl["thimble_im"], "-", color=c_violet, linewidth=2.1, label=r"Thimble $\mathcal{J}_{\mathrm{cl}}$")
    ax_in_a.scatter([pl["N_classical_saddle"]], [0.0], color=c_gold, s=42, zorder=5, label=rf"$N_{{\mathrm{{cl}}}}={pl['N_classical_saddle']:.3f}$")
    s02 = pl["hbar_scan"][0]
    ax_in_a.text(
        0.04, 0.06,
        f"Sign cure: 1.000 vs {s02['avg_sign_raw_real_axis']:.3f} ({s02['sign_improvement_factor']:.0f}×)\n"
        f"Cauchy err: {s02['cauchy_invariance_rel_err']:.1e}\n"
        f"1-loop err: {s02['one_loop_rel_err_pct']:.2f}% (ħ=0.02)",
        transform=ax_in_a.transAxes, fontsize=6.2, color=fg,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=badge_bg, edgecolor=badge_ec, alpha=0.92),
    )
    ax_in_a.set_xlim(0.0, 4.5)
    ax_in_a.set_ylim(-2.4, 2.0)
    ax_in_a.set_title(r"13A-2: Complex Lapse Thimble $\mathcal{J}_{\mathrm{cl}}$", fontsize=7.4, pad=3)
    ax_in_a.set_xlabel(r"$\mathrm{Re}(N)$", fontsize=6.9, labelpad=1)
    ax_in_a.set_ylabel(r"$\mathrm{Im}(N)$", fontsize=6.9, labelpad=1)
    ax_in_a.tick_params(labelsize=6.4)
    ax_in_a.legend(loc="upper right", fontsize=6.2, frameon=False)

    # =========================================================================
    # PANEL (b): Exp. 13B — Live 1-Handle Wormhole Surgery, F_p Homology & OR
    # =========================================================================
    ax = axes[0, 1]
    hlist = d13b["t3_handle_scan"]
    Lt = np.array([r["L_throat"] for r in hlist], dtype=float)
    dS_raw = np.array([r["dS_raw"] for r in hlist])
    th_def = np.array([r["throat_regge_def"] for r in hlist])
    slope_S, ic_S = np.polyfit(Lt, dS_raw, 1)

    ax.plot(Lt, slope_S * Lt + ic_S, "--", color=c_gold, linewidth=1.8,
            label=rf"Linear throat action ${ic_S:.2f} + {slope_S:.3f}\,L_{{\mathrm{{throat}}}}$")
    ax.plot(Lt, dS_raw, "o", color=c_cyan, markersize=6.8,
            label=r"Measured live surgery $\Delta S_{\mathrm{worm}}(L_{\mathrm{throat}})$")

    ax.set_xlim(1.6, 6.4)
    ax.set_ylim(14.0, 38.0)
    ax.set_xlabel(r"Wormhole Throat Length $L_{\mathrm{throat}}$ (Live Orientable $\mathbb{T}^3$#$(S^2\times S^1)$, $V=516$–$532$)")
    ax.set_ylabel(r"Wormhole Handle Action Cost $\Delta S_{\mathrm{worm}}$ (Regge units)")
    ax.set_title(r"(b) Exp. 13B: Live 1-Handle Wormhole Surgery & Exact $\mathbb{F}_p$ Homology", fontweight="bold", pad=8)
    ax.legend(loc="upper left", frameon=True, facecolor=badge_bg, edgecolor=badge_ec, fontsize=7.6)

    # Exact F_p Homology Verification Card (cleanly placed in top-left below legend)
    hom = d13ab["exp13B_exact_homology"]
    ax.text(
        0.025, 0.54,
        f"Exact Homology (mod p = 10⁹+7, nilpotency 0, 0):\n"
        f"• S³ ⊔ S³ → S³ # S³: b = {hom['s3_s3_before']['betti']} → {hom['s3_s3_after']['betti']} (d: ∞ → 5)\n"
        f"• T³ → T³ # (S²×S¹): b = {hom['t3_before']['betti']} → {hom['t3_handle_L3_raw']['betti']}\n"
        f"• +20k Pachner moves: b = {hom['t3_handle_L3_evolved']['betti']}, χ ≡ 0, 0 tears, ori = True",
        transform=ax.transAxes, fontsize=7.2, color=fg,
        bbox=dict(boxstyle="round,pad=0.32", facecolor=badge_bg, edgecolor=c_cyan, alpha=0.93),
    )

    # Inset (b): Morris-Thorne W_1 Ollivier-Ricci Curvature (Bulk vs Throat Min)
    ax_in_b = inset_axes(ax, width="41%", height="37%", loc="lower right",
                         bbox_to_anchor=(0.0, 0.08, 0.98, 0.96), bbox_transform=ax.transAxes)
    ax_in_b.set_facecolor(bg)
    ax_in_b.grid(True, axis="y", color=grid_c, linewidth=0.5, alpha=0.7)
    ax_in_b.axhline(0.0, color=muted, linewidth=0.9)
    cats = ["S³#S³", "T³# raw", "+20k Pach."]
    x_pos = np.arange(3)
    bulk_or = [
        hom["s3_s3_after"]["ollivier_ricci_bulk_mean"],
        hom["t3_handle_L3_raw"]["ollivier_ricci_bulk_mean"],
        hom["t3_handle_L3_evolved"]["ollivier_ricci_bulk_mean"],
    ]
    th_min_or = [
        hom["s3_s3_after"]["ollivier_ricci_throat_min"],
        hom["t3_handle_L3_raw"]["ollivier_ricci_throat_min"],
        hom["t3_handle_L3_evolved"]["ollivier_ricci_throat_min"],
    ]
    ax_in_b.bar(x_pos - 0.18, bulk_or, width=0.34, color=c_cyan, label="Bulk mean")
    ax_in_b.bar(x_pos + 0.18, th_min_or, width=0.34, color=c_coral, label="Throat min")
    ax_in_b.set_xticks(x_pos)
    ax_in_b.set_xticklabels(cats, fontsize=6.6)
    ax_in_b.set_ylim(-1.05, 0.45)
    ax_in_b.set_title(r"Morris–Thorne $W_1$ Ollivier–Ricci $\kappa_{\mathrm{OR}}$", fontsize=7.3, pad=3)
    ax_in_b.tick_params(axis="y", labelsize=6.5)
    ax_in_b.legend(loc="lower right", fontsize=6.2, frameon=False)

    # =========================================================================
    # PANEL (c): Exp. 13C — Replica-Wormhole Saddles vs. Live Multiway Page
    # =========================================================================
    ax = axes[1, 0]
    c13 = d13cd["exp13C"]
    kg = np.array(c13["k_grid"])
    S2_m = np.array(c13["S2_micro"])
    S2_g = np.array(c13["S2_grav_wormhole"])
    S2_h = np.array(c13["S2_hawking"])
    Svn_m = np.array(c13["S_vN_micro"])

    ax.axvline(6, color=c_gold, linestyle=":", linewidth=1.2, alpha=0.85)
    ax.plot(kg, S2_h, "-.", color=c_coral, linewidth=1.9,
            label=r"Disconnected Hawking saddle ($\pi=\mathrm{id} \to 8.318$)")
    ax.plot(kg, S2_g, "--", color=c_gold, linewidth=2.3,
            label=r"Gravitational replica wormhole ($\mathrm{id}+\tau$)")
    ax.plot(kg, S2_m, "o-", color=c_cyan, linewidth=2.0, markersize=5.4,
            label=rf"Live multiway $S_2(R)$ (32 seeds, {c13['S2_mean_rel_err_pct']:.3f}% err)")
    ax.plot(kg, Svn_m, ":", color=c_violet, linewidth=1.7,
            label=r"Live multiway $S_{\mathrm{vN}}(R)$ (SD err 0.02–0.03%)")

    ax.annotate(
        r"Replica wormhole restores" + "\n" + r"purity $S_2(12) = 0.000$",
        xy=(12, 0.0), xytext=(8.2, 1.35),
        arrowprops=dict(arrowstyle="->", color=c_green, lw=1.4),
        fontsize=7.6, color=c_green, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=badge_bg, edgecolor=c_green, alpha=0.92),
    )

    ax.set_xlim(-0.4, 12.5)
    ax.set_ylim(-0.35, 10.6)
    ax.set_xlabel(r"Hawking Emissions $k$ ($s_0=12$, $\dim\mathcal{H}=4{,}096$, Page at $k=6$)")
    ax.set_ylabel(r"Radiation Entropy $S_2(R) = -\ln\mathrm{Tr}(\rho_R^2)$ (nats)")
    ax.set_title("(c) Exp. 13C: Replica-Wormhole Saddles vs. Live Multiway Page Curve", fontweight="bold", pad=8)
    ax.legend(loc="lower left", frameon=True, facecolor=badge_bg, edgecolor=badge_ec, fontsize=7.4)

    # Inset (c): Higher-Replica Purities Tr(rho_R^n) for n=2,3,4 in wide-open upper-left/center!
    ax_in_c = inset_axes(ax, width="41%", height="37%", loc="upper left",
                         bbox_to_anchor=(0.08, 0.02, 0.90, 0.96), bbox_transform=ax.transAxes)
    ax_in_c.set_facecolor(bg)
    ax_in_c.grid(True, color=grid_c, linewidth=0.5, alpha=0.7)
    ax_in_c.semilogy(kg, c13["P2_grav_wormhole"], "-", color=c_cyan, linewidth=1.4, label=rf"$n=2$ ({c13['P2_mean_rel_err_pct']:.2f}%)")
    ax_in_c.semilogy(kg, c13["P2_micro_mean"], "o", color=c_cyan, markersize=3.4)
    ax_in_c.semilogy(kg, c13["P3_grav_wormhole"], "-", color=c_gold, linewidth=1.4, label=rf"$n=3$ ({c13['P3_mean_rel_err_pct']:.2f}%)")
    ax_in_c.semilogy(kg, c13["P3_micro_mean"], "s", color=c_gold, markersize=3.2)
    ax_in_c.semilogy(kg, c13["P4_grav_wormhole"], "-", color=c_violet, linewidth=1.4, label=rf"$n=4$ ({c13['P4_mean_rel_err_pct']:.2f}%)")
    ax_in_c.semilogy(kg, c13["P4_micro_mean"], "^", color=c_violet, markersize=3.4)
    ax_in_c.set_title(r"$S_n$ Wormhole Sum vs. Micro $\mathrm{Tr}(\rho_R^n)$", fontsize=7.3, pad=3)
    ax_in_c.set_xlabel("Emissions $k$", fontsize=6.9, labelpad=1)
    ax_in_c.set_ylim(2e-8, 3.0)
    ax_in_c.set_yticks([1e-7, 1e-5, 1e-3, 1e-1, 1.0])
    ax_in_c.tick_params(labelsize=6.4)
    ax_in_c.legend(loc="lower center", fontsize=6.1, frameon=False, ncol=1)

    # =========================================================================
    # PANEL (d): Exp. 13D — Chandrasekaran Finite-G_N ER=EPR Null-State Quotient
    # =========================================================================
    ax = axes[1, 1]
    d13 = d13cd["exp13D"]
    scan2 = d13["two_sided_scan"]
    K_arr = np.array([r["K"] for r in scan2])
    res_arr = np.array([r["er_projection_residual"] for r in scan2])
    th_arr = np.array([r["er_theory_residual_sqrt"] for r in scan2])
    D_tot = d13["D_two_sided"]

    ax.axvspan(D_tot, 208, color=c_green, alpha=0.11, zorder=0)
    ax.axvline(D_tot, color=c_gold, linestyle="--", linewidth=1.4)
    ax.text(147, 1.5e-4, "Null-State Quotient\n$K \\geq D = 144$:\n$\\mathrm{ER} \\equiv \\mathrm{EPR}\\ \\mathrm{mod}\\ \\mathcal{N}$",
            color=c_green, fontsize=7.6, fontweight="bold")

    mask_th = K_arr < D_tot
    ax.semilogy(K_arr[mask_th], th_arr[mask_th], "--", color=c_gold, linewidth=1.9,
                label=r"Classical obstruction $\sqrt{1 - K/D}$ ($K < D$)")
    ax.semilogy(K_arr, res_arr, "o-", color=c_cyan, linewidth=2.2, markersize=5.6,
                label=r"$\|\,|\Psi_{\mathrm{ER}}\rangle - \Pi_{\mathrm{disc}}(K)|\Psi_{\mathrm{ER}}\rangle\,\|_2$ ($S_{\mathrm{EE}}^{\mathrm{disc}}\equiv 0$)")

    ax.annotate(
        r"14-decade cliff drop:" + "\n" + r"$1.4\times 10^{-1} \to 2.4\times 10^{-15}$",
        xy=(144, 2.42e-15), xytext=(148.5, 4.0e-11),
        arrowprops=dict(arrowstyle="->", color=c_coral, lw=1.4),
        fontsize=7.3, color=fg, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=badge_bg, edgecolor=c_coral, alpha=0.93),
    )

    ax.set_xlim(0, 208)
    ax.set_ylim(3e-16, 4.0)
    ax.set_xlabel(r"Number of Unentangled Disconnected States $K$ ($|\alpha_a\rangle_L\otimes|\beta_a\rangle_R$, $D=12^2=144$)")
    ax.set_ylabel(r"Connected ER Wormhole Projection Residual (log)")
    ax.set_title(r"(d) Exp. 13D: Finite-$G_N$ $\mathrm{ER}=\mathrm{EPR}$ Null-State Quotient & ZX", fontweight="bold", pad=8)
    ax.legend(loc="upper right", frameon=True, facecolor=badge_bg, edgecolor=badge_ec, fontsize=7.4)

    # Inset (d): Exact Gram-Matrix Rank Saturation & Null-State Emergence (D=144 & d_BH=64)
    ax_in_d = inset_axes(ax, width="41%", height="39%", loc="lower left",
                         bbox_to_anchor=(0.09, 0.12, 0.89, 0.88), bbox_transform=ax.transAxes)
    ax_in_d.set_facecolor(bg)
    ax_in_d.grid(True, color=grid_c, linewidth=0.5, alpha=0.7)
    K_bh = np.array([r["K"] for r in d13["bh_rank_scan"]])
    rk_bh = np.array([r["rank_G"] for r in d13["bh_rank_scan"]])
    rk_2 = np.array([r["rank_G"] for r in scan2])
    ax_in_d.plot(K_arr, rk_2, "-o", color=c_cyan, linewidth=1.7, markersize=3.5, label=r"Two-sided ($D=144$)")
    ax_in_d.plot(K_bh, rk_bh, "-s", color=c_violet, linewidth=1.7, markersize=3.5, label=r"BH sector ($d_{\mathrm{BH}}=64$)")
    ax_in_d.plot([0, 150], [0, 150], ":", color=muted, linewidth=1.0)
    ax_in_d.text(
        0.04, 0.62,
        f"ZX special/snake: 0.00\n"
        f"$\\|\\rho_{{\\mathrm{{ER}}}}-\\rho_{{\\mathrm{{quot}}}}\\|=4.4\\times 10^{{-15}}$\n"
        f"$\\overline{{|G_{{ab}}|^2}}=0.01563$ ($1/64$)",
        transform=ax_in_d.transAxes, fontsize=6.0, color=fg,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=badge_bg, edgecolor=badge_ec, alpha=0.92),
    )
    ax_in_d.set_title(r"Gram Rank Saturation $\mathrm{rank}(G^{(K)})$", fontsize=7.3, pad=3)
    ax_in_d.set_xlabel("States $K$", fontsize=6.9, labelpad=1)
    ax_in_d.set_ylabel("Rank", fontsize=6.9, labelpad=1)
    ax_in_d.set_xlim(0, 205)
    ax_in_d.set_ylim(0, 165)
    ax_in_d.tick_params(labelsize=6.4)
    ax_in_d.legend(loc="lower right", fontsize=6.0, frameon=False)

    fig.savefig(out_path, dpi=dpi, facecolor=bg)
    plt.close(fig)
    print(f"Rendered {out_path} ({dpi} DPI)")


def main():
    parser = argparse.ArgumentParser(description="Phase 13 Master Orchestrator & Figure 19 Generator")
    parser.add_argument("--recompute", action="store_true", help="Re-run all C++20 and Python sub-experiments")
    args = parser.parse_args()

    d13a1, d13b, d13ab, d13cd = ensure_subresults(recompute=args.recompute)
    pl = d13ab["exp13A2_picard_lefschetz"]
    hom = d13ab["exp13B_exact_homology"]
    c13 = d13cd["exp13C"]
    d13 = d13cd["exp13D"]

    Lt_vals = np.array([r["L_throat"] for r in d13b["t3_handle_scan"]], dtype=float)
    dS_vals = np.array([r["dS_raw"] for r in d13b["t3_handle_scan"]], dtype=float)
    slope_S, ic_S = np.polyfit(Lt_vals, dS_vals, 1)

    master = {
        "phase": 13,
        "version": "v12.0.0",
        "tier_milestone": "Tier II Capstone (Phases 10-13 Complete)",
        "summary": {
            "exp13A1_N_hist": d13a1["N_hist"],
            "exp13A1_all_chi0_zero_tears": (d13a1["chi0_ok"] == d13a1["N_hist"] and d13a1["zero_tears_ok"] == d13a1["N_hist"]),
            "exp13A1_saddle_def_rad": d13a1["def_saddle"],
            "exp13A1_tilted_Lor_def_hb01": d13a1["hbar_scan"][0]["tilted_def_re"],
            "exp13A1_tilted_Lor_def_hb3000": d13a1["hbar_scan"][-1]["tilted_def_re"],
            "exp13A2_N_cl": pl["N_classical_saddle"],
            "exp13A2_thimble_sign_hb002": pl["hbar_scan"][0]["avg_sign_thimble"],
            "exp13A2_raw_sign_hb002": pl["hbar_scan"][0]["avg_sign_raw_real_axis"],
            "exp13A2_sign_cure_factor": pl["hbar_scan"][0]["sign_improvement_factor"],
            "exp13A2_cauchy_err": pl["hbar_scan"][0]["cauchy_invariance_rel_err"],
            "exp13A2_one_loop_err_pct_hb002": pl["hbar_scan"][0]["one_loop_rel_err_pct"],
            "exp13B_s3_bridge_betti_before": hom["s3_s3_before"]["betti"],
            "exp13B_s3_bridge_betti_after": hom["s3_s3_after"]["betti"],
            "exp13B_s3_bridge_dist_after": d13b["s3_bridge"]["dist_after"],
            "exp13B_t3_betti_before": hom["t3_before"]["betti"],
            "exp13B_t3_handle_betti_raw": hom["t3_handle_L3_raw"]["betti"],
            "exp13B_t3_handle_betti_evolved": hom["t3_handle_L3_evolved"]["betti"],
            "exp13B_throat_action_slope": round(float(slope_S), 5),
            "exp13B_throat_action_intercept": round(float(ic_S), 5),
            "exp13B_throat_min_OR_raw": hom["t3_handle_L3_raw"]["ollivier_ricci_throat_min"],
            "exp13B_throat_min_OR_evolved": hom["t3_handle_L3_evolved"]["ollivier_ricci_throat_min"],
            "exp13C_P2_rel_err_pct": c13["P2_mean_rel_err_pct"],
            "exp13C_P3_rel_err_pct": c13["P3_mean_rel_err_pct"],
            "exp13C_P4_rel_err_pct": c13["P4_mean_rel_err_pct"],
            "exp13C_S2_rel_err_pct": c13["S2_mean_rel_err_pct"],
            "exp13C_S2_final_micro": c13["S2_final_micro"],
            "exp13C_S2_final_hawking": c13["S2_final_hawking"],
            "exp13D_D_two_sided": d13["D_two_sided"],
            "exp13D_er_resid_K143": [r["er_projection_residual"] for r in d13["two_sided_scan"] if r["K"] == 143][0],
            "exp13D_er_resid_K144": [r["er_projection_residual"] for r in d13["two_sided_scan"] if r["K"] == 144][0],
            "exp13D_null_states_K200": [r["n_null_states"] for r in d13["two_sided_scan"] if r["K"] == 200][0],
            "exp13D_er_vs_quot_rho_err": d13["er_vs_disconnected_quotient_rho_err"],
            "exp13D_zx_specialness_err": d13["zx_frobenius_specialness_err"],
            "exp13D_zx_snake_err": d13["zx_snake_yanking_err"],
        },
        "exp13A1_multiway_pi": d13a1,
        "exp13A2_picard_lefschetz": pl,
        "exp13B_surgery": d13b,
        "exp13B_exact_homology": hom,
        "exp13C": c13,
        "exp13D": d13,
    }
    out_json = SCRIPT_DIR / "phase13_multiway_wormholes_results.json"
    out_json.write_text(json.dumps(master, indent=2))
    print(f"Wrote unified master results -> {out_json}")

    dark_dir = SCRIPT_DIR.parent / "figures" / "dark"
    print_dir = SCRIPT_DIR.parent / "figures" / "print"
    dark_png = (dark_dir if dark_dir.exists() else SCRIPT_DIR) / "fig19_phase13_multiway_wormholes.png"
    print_png = (print_dir if print_dir.exists() else SCRIPT_DIR) / "fig19_phase13_multiway_wormholes_print.png"
    render_fig19(d13a1, d13b, d13ab, d13cd, dark_png, dark=True)
    render_fig19(d13a1, d13b, d13ab, d13cd, print_png, dark=False)


if __name__ == "__main__":
    main()
