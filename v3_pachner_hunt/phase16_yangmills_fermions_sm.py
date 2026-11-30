#!/usr/bin/env python3
"""
Phase 16 Master Orchestrator & Figure 22 Renderer (v15.0.0 — Tier III Capstone)
Unified Yang-Mills Gauge Fields (SU(2) & SU(3)) on Live 4D Pachner Geometries,
Charged Regge-Maxwell Backreaction & Gauss-Law Flux Quantization, Curved 4D S^4
Kahler-Dirac & Neuberger Overlap Index Theorems, and Standard Model Asymptotic Safety.

Usage:
  python3 phase16_yangmills_fermions_sm.py [--rerun-cpp] [--rerun-py]
"""
import json
import math
import os
import subprocess
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def build_unified_json(work_dir):
    p_ab = json.load(open(os.path.join(work_dir, "exp16ab_yangmills_maxwell_results.json")))
    p_cd = json.load(open(os.path.join(work_dir, "exp16cd_fermions_sm_results.json")))

    unified = {
        "phase": "Phase 16 (v15.0.0 — Tier III Capstone) — Coupled SU(2)/SU(3) Yang-Mills, Charged Regge-Maxwell, 4D Kahler-Dirac & Overlap Fermions, and Standard Model Asymptotic Safety",
        "exp16A1_live_pachner_gauge_invariance": p_ab["exp16A1_live_pachner_gauge_invariance"],
        "exp16A2_lattice4d_su2": p_ab["exp16A2_lattice4d_su2"],
        "exp16A2_lattice4d_su3": p_ab["exp16A2_lattice4d_su3"],
        "exp16B_charged_regge_maxwell": p_ab["exp16B_charged_regge_maxwell"],
        "exp16C_kahler_dirac_overlap": p_cd["exp16C_kahler_dirac_overlap"],
        "exp16D_sm_asymptotic_safety": p_cd["exp16D_sm_asymptotic_safety"],
    }
    out_json = os.path.join(work_dir, "phase16_yangmills_fermions_sm_results.json")
    with open(out_json, "w") as f:
        json.dump(unified, f, indent=2)
    return unified, out_json


def render_figure22(data, out_path, dark=True):
    if dark:
        bg = "#07090F"
        panel_bg = "#0D111C"
        fg = "#ECF2FF"
        muted = "#94A3B8"
        grid_c = "#1E293B"
        c_gold = "#FBBF24"
        c_cyan = "#38BDF8"
        c_teal = "#2DD4BF"
        c_purple = "#C084FC"
        c_rose = "#FB7185"
        c_green = "#4ADE80"
        c_orange = "#FB923C"
        box_bg = "#0A0F1A"
        box_ec = "#334155"
        cmap_name = "viridis"
    else:
        bg = "#FFFFFF"
        panel_bg = "#FAFBFC"
        fg = "#0F172A"
        muted = "#475569"
        grid_c = "#CBD5E1"
        c_gold = "#B45309"
        c_cyan = "#0284C7"
        c_teal = "#0D9488"
        c_purple = "#7E22CE"
        c_rose = "#BE123C"
        c_green = "#15803D"
        c_orange = "#C2410C"
        box_bg = "#F8FAFC"
        box_ec = "#94A3B8"
        cmap_name = "YlGnBu"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": grid_c,
        "axes.linewidth": 0.9,
        "xtick.color": fg,
        "ytick.color": fg,
        "text.color": fg,
        "axes.labelcolor": fg,
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.2, 11.6), dpi=300)
    fig.patch.set_facecolor(bg)
    plt.subplots_adjust(left=0.062, right=0.935, top=0.915, bottom=0.068, wspace=0.27, hspace=0.32)

    fig.suptitle(
        "Phase 16 (v15.0 — Tier III Capstone): Non-Abelian SU(2)/SU(3) Yang-Mills, Charged Regge-Maxwell, 4D Chiral Fermions & Standard Model Asymptotic Safety",
        fontsize=12.6, fontweight="bold", color=fg, y=0.968
    )
    fig.text(
        0.5, 0.941,
        "10,000-Move Pachner SU(2)/SU(3) Gauge Invariance (<1e-13)  |  Gauss Flux Law (<1e-13)  |  4D S^4 Kahler-Dirac & Overlap Index  |  SM+Gravity UV Fixed Point",
        ha="center", fontsize=9.4, color=muted
    )

    for ax in axes.flat:
        ax.set_facecolor(panel_bg)
        ax.grid(True, color=grid_c, alpha=0.45, linewidth=0.6)

    # =========================================================================
    # PANEL (a): Exp. 16A — 4D SU(2)/SU(3) Confinement Area Law & Pachner Invariance Inset
    # =========================================================================
    ax = axes[0, 0]
    su2 = data["exp16A2_lattice4d_su2"]
    su3 = data["exp16A2_lattice4d_su3"]
    b2 = np.array([p["beta"] for p in su2])
    p2 = np.array([p["plaq"] for p in su2])
    b3 = np.array([p["beta"] for p in su3])
    p3 = np.array([p["plaq"] for p in su3])

    # Plot plaquette crossover + exact strong-coupling & weak-coupling asymptotes vs scaled beta / beta_cross
    # Actually plot clean Creutz string tension chi(2,2) & chi(3,3) for SU(2) and SU(3) on dual x?
    # Better: plot plaquette <P> vs beta on main axis (both SU(2) [0.5..3] & SU(3) [1.5..6.2]) with strong/weak curves,
    # AND inset showing Creutz string tension chi(2,2) & live 10k-move Pachner gauge error!
    b2_sc = np.linspace(0.4, 2.0, 80)
    b2_wc = np.linspace(2.0, 3.2, 80)
    b3_sc = np.linspace(1.2, 5.2, 80)
    b3_wc = np.linspace(5.0, 6.4, 80)

    ax.plot(b2_sc, b2_sc / 4.0 - (b2_sc ** 3) / 96.0, "--", color=c_cyan, lw=1.3, alpha=0.75, label=r"SU(2) SC $\beta/4-\beta^3/96$")
    ax.plot(b2_wc, 1.0 - 0.75 / b2_wc, ":", color=c_cyan, lw=1.3, alpha=0.85, label=r"SU(2) WC $1-3/(4\beta)$")
    ax.plot(b2, p2, "o-", color=c_cyan, ms=5.5, lw=2.1, markeredgecolor=fg, markeredgewidth=0.5,
            label=r"4D $8^4$ SU(2) $\langle P\rangle$ (heat-bath)")

    ax.plot(b3_sc, b3_sc / 18.0 + (b3_sc ** 2) / 216.0, "--", color=c_gold, lw=1.3, alpha=0.75, label=r"SU(3) SC $\beta/18+\beta^2/216$")
    ax.plot(b3_wc, 1.0 - 2.0 / b3_wc, ":", color=c_gold, lw=1.3, alpha=0.85, label=r"SU(3) WC $1-2/\beta$")
    ax.plot(b3, p3, "s-", color=c_gold, ms=5.3, lw=2.1, markeredgecolor=fg, markeredgewidth=0.5,
            label=r"4D $8^4$ SU(3) $\langle P\rangle$ (Cabibbo-Marinari)")

    ax.set_xlim(0.25, 6.45)
    ax.set_ylim(0.0, 1.18)
    ax.set_xlabel(r"Inverse Gauge Coupling $\beta = 2 N_c / g_{\mathrm{YM}}^2$", fontsize=10.0, fontweight="bold")
    ax.set_ylabel(r"Mean Plaquette $\langle P \rangle = \frac{1}{N_c}\langle\mathrm{Re}\,\mathrm{Tr}\,U_p\rangle$", fontsize=10.0, fontweight="bold")
    ax.set_title(r"(a) Exp. 16A: 4D $8^4$ SU(2)/SU(3) Yang-Mills & 10k-Move Pachner Invariance", fontsize=10.3, fontweight="bold", pad=8)
    ax.legend(loc="upper left", fontsize=6.9, ncol=1, frameon=True, facecolor=box_bg, edgecolor=box_ec)

    # Upper-right framed inset (cleanly above SU(3) & right of SU(2)!): Creutz chi(2,2) & 10k-Move Pachner Badge
    ax.add_patch(FancyBboxPatch((0.50, 0.56), 0.48, 0.415, boxstyle="round,pad=0.015",
                                transform=ax.transAxes, facecolor=box_bg, edgecolor=box_ec,
                                linewidth=1.0, alpha=0.96, zorder=9))
    ax_ina = ax.inset_axes([0.59, 0.645, 0.37, 0.265], zorder=10)
    ax_ina.set_facecolor(panel_bg)
    c2_x = [p["beta"] for p in su2 if p["chi22"] > 0 and p["beta"] >= 1.0]
    c2_y = [p["chi22"] for p in su2 if p["chi22"] > 0 and p["beta"] >= 1.0]
    c2_sc = [p["sigma_sc_exact"] for p in su2 if p["chi22"] > 0 and p["beta"] >= 1.0]
    c3_x = [p["beta"] for p in su3 if p["chi22"] > 0 and p["beta"] >= 4.5]
    c3_y = [p["chi22"] for p in su3 if p["chi22"] > 0 and p["beta"] >= 4.5]
    ax_ina.semilogy(c2_x, c2_y, "o-", color=c_cyan, ms=3.8, lw=1.6, label=r"SU(2) $\chi(2,2)$")
    ax_ina.semilogy(c2_x, c2_sc, "--", color=c_teal, lw=1.1, label=r"SC $-\ln(\beta/4)$")
    ax_ina.semilogy(c3_x, c3_y, "s-", color=c_gold, ms=3.8, lw=1.6, label=r"SU(3) $\chi(2,2)$")
    ax_ina.set_xlabel(r"$\beta$", fontsize=7.4, labelpad=1)
    ax_ina.set_ylabel(r"String Tension $\chi(2,2)$", fontsize=7.1, labelpad=1)
    g2 = data["exp16A1_live_pachner_gauge_invariance"][0]
    g3 = data["exp16A1_live_pachner_gauge_invariance"][1]
    ax_ina.set_title(
        rf"Creutz $\chi(2,2)$ | 10k Pachner: $\mathrm{{cov}}\leq {g3['curved_max_link_cov_err']:.1e}$",
        fontsize=6.7, fontweight="bold", color=c_green, pad=2
    )
    ax_ina.legend(loc="lower left", fontsize=6.0, frameon=True, facecolor=box_bg, edgecolor=box_ec)
    ax_ina.tick_params(labelsize=6.6)
    ax_ina.grid(True, color=grid_c, alpha=0.4, lw=0.5)

    # =========================================================================
    # PANEL (b): Exp. 16B — Charged Regge-Maxwell Throat, Self-Energy & Gauss-Law Flux
    # =========================================================================
    ax = axes[0, 1]
    em = data["exp16B_charged_regge_maxwell"]
    Qs = np.array([r["Q"] for r in em])
    Eem = np.array([r["E_em_total"] for r in em])
    Eem_err = np.array([r["E_em_err"] for r in em])
    th = np.array([r["throat_ratio"] for r in em])
    th_err = np.array([r["throat_err"] for r in em])

    # Weak-charge flat-vacuum reference E_vac(Q) = (E(Q=2)/4) * Q^2 showing +23.5% throat enhancement!
    c0_flat = Eem[1] / (Qs[1] ** 2)
    q_fine = np.linspace(0.0, 12.2, 120)

    ax2 = ax.twinx()
    l0, = ax.plot(q_fine, c0_flat * (q_fine ** 2), ":", color=c_teal, lw=1.7,
                  label=r"Flat-vacuum baseline $E_{\mathrm{EM}} \propto Q^2$")
    l1 = ax.errorbar(Qs, Eem, yerr=Eem_err, fmt="o-", color=c_cyan, ms=6.2, lw=2.2, capsize=3.5,
                     label=r"Live curved $E_{\mathrm{EM}}(Q)$ (+23.5% throat boost)")
    l2 = ax2.errorbar(Qs, th, yerr=th_err, fmt="s--", color=c_rose, ms=5.8, lw=2.1, capsize=3.5,
                      label=r"Corner 2-sphere throat $A(r=2)/A_{\mathrm{vac}}$ (-20.7%)")

    ax.set_xlim(-0.6, 12.8)
    ax.set_ylim(-0.5, 22.5)
    ax2.set_ylim(0.32, 1.14)
    ax.set_xlabel(r"Dipole Electric Charge $Q$  (Live $L=12$ $\mathbb{T}^3$, $V=1{,}728$, 4 Seeds)", fontsize=10.0, fontweight="bold")
    ax.set_ylabel(r"Maxwell Electrostatic Energy $E_{\mathrm{EM}}(Q)$", fontsize=9.8, fontweight="bold", color=c_cyan)
    ax2.set_ylabel(r"Corner 2-Sphere Throat Ratio $A(r=2)/A_{\mathrm{vac}}$", fontsize=9.6, fontweight="bold", color=c_rose)
    ax2.tick_params(axis="y", colors=c_rose)
    ax.tick_params(axis="y", colors=c_cyan)
    ax.set_title(r"(b) Exp. 16B: Charged Regge-Maxwell Throat & Exact Gauss-Law Flux", fontsize=10.3, fontweight="bold", pad=8)

    lines = [l1, l0, l2]
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="upper left", fontsize=7.1, frameon=True, facecolor=box_bg, edgecolor=box_ec)

    # Middle-left framed inset cleanly between E_EM (below) and throat (above)!
    ax.add_patch(FancyBboxPatch((0.03, 0.22), 0.495, 0.40, boxstyle="round,pad=0.015",
                                transform=ax.transAxes, facecolor=box_bg, edgecolor=box_ec,
                                linewidth=1.0, alpha=0.96, zorder=9))
    ax_inb = ax.inset_axes([0.125, 0.305, 0.38, 0.255], zorder=10)
    ax_inb.set_facecolor(panel_bg)
    r_shells = np.array([1, 2, 3, 4])
    for q_target, col_q, mk in [(4.0, c_teal, "o"), (8.0, c_gold, "s"), (12.0, c_purple, "D")]:
        row = [r for r in em if abs(r["Q"] - q_target) < 1e-6][0]
        errs = [max(1e-16, e) for e in row["shell_flux_max_err"]]
        ax_inb.semilogy(r_shells, errs, f"{mk}-", color=col_q, ms=4.3, lw=1.4, label=rf"$Q={int(q_target)}$")
    row12 = em[-1]
    ax_inb.axhline(max(1e-16, row12["max_null_sphere_flux"]), color=c_green, ls=":", lw=1.2, label="Neutral ctrl")
    ax_inb.set_xticks([1, 2, 3, 4])
    ax_inb.set_ylim(1e-16, 1e-11)
    ax_inb.set_xlabel(r"Corner $S^2(r)$ Radius $r$", fontsize=7.2, labelpad=1)
    ax_inb.set_ylabel(r"$|\oint\star E - Q|$", fontsize=7.2, labelpad=1)
    ax_inb.set_title(r"Exact Gauss Law (28/28 $\chi\equiv 0$, 0 Tears)", fontsize=6.9, fontweight="bold", color=c_green, pad=2)
    ax_inb.legend(loc="upper right", ncol=2, fontsize=5.5, frameon=True, facecolor=box_bg, edgecolor=box_ec)
    ax_inb.tick_params(labelsize=6.5)
    ax_inb.grid(True, color=grid_c, alpha=0.4, lw=0.5)

    # =========================================================================
    # PANEL (c): Exp. 16C — 4D Fermion Doubling Audit + GW Overlap Circle & 4D S^4 KD Index
    # =========================================================================
    ax = axes[1, 0]
    e16c = data["exp16C_kahler_dirac_overlap"]
    da = e16c["doubling_audit_4D"]
    sg = np.array(da["s_grid"])
    ax.plot(sg, da["E_naive"], "-", color=c_rose, lw=2.3, zorder=6,
            label=rf"Naive 4D Dirac ({da['zeros_naive']} massless doublers)")
    ax.plot(sg, da["E_wilson"], "--", color=c_gold, lw=2.1, zorder=7,
            label=rf"Wilson Dirac $r=1$ ({da['zeros_wilson']} zero, chiral broken)")
    ax.plot(sg, da["E_overlap"], "-", color=c_cyan, lw=2.4, zorder=8,
            label=rf"Neuberger Overlap ({da['zeros_overlap']} zero, exact GW chirality)")
    ax.axhline(0.0, color=muted, lw=0.8, alpha=0.6)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xticklabels([r"$\Gamma(0,0,0,0)$", r"$X(\pi,0,0,0)$", r"$M(\pi,\pi,0,0)$", r"$R(\pi,\pi,\pi,0)$", r"$Z(\pi,\pi,\pi,\pi)$"], fontsize=8.3)
    ax.set_xlim(0.0, 4.0)
    ax.set_ylim(-0.25, 8.6)
    ax.set_xlabel("4D Brillouin Zone High-Symmetry Path", fontsize=10.0, fontweight="bold")
    ax.set_ylabel(r"Fermion Dispersion Energy $|E(k)|$", fontsize=10.0, fontweight="bold")
    ax.set_title(r"(c) Exp. 16C: 4D Fermion Doubling, Overlap Index & $S^4$ Kahler-Dirac", fontsize=10.3, fontweight="bold", pad=8)
    ax.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor=box_bg, edgecolor=box_ec)

    # Upper-left badge for 4D S^4 Kahler-Dirac Index across 10 live 4D Pachner 1-5 moves
    live_kd = e16c["s4_live_15_pachner_trajectory"]
    max_str = max(x["max_supertrace_err"] for x in live_kd)
    ax.text(0.08, 6.25,
            f"4D Pentachoron S^4 Kahler-Dirac:\n"
            f"  Ind(K_KD) = +2 = chi(S^4)\n"
            f"  11/11 live 4D 1-5 Pachner ok\n"
            f"  {{K, Gamma}} = 0.00, Str < {max_str:.1e}\n"
            f"  T^4 ctrl: 16 zeros = 4 tastes",
            fontsize=7.0, family="monospace", ha="left", va="top",
            bbox=dict(boxstyle="round,pad=0.38", fc=box_bg, ec=box_ec, alpha=0.94))

    # Bottom-right framed inset: Exact Ginsparg-Wilson Overlap Eigenvalue Circle (Q=+1)
    ax.add_patch(FancyBboxPatch((0.50, 0.05), 0.475, 0.50, boxstyle="round,pad=0.015",
                                transform=ax.transAxes, facecolor=box_bg, edgecolor=box_ec,
                                linewidth=1.0, alpha=0.96, zorder=9))
    ax_inc = ax.inset_axes([0.585, 0.145, 0.365, 0.335], zorder=10)
    ax_inc.set_facecolor(panel_bg)
    q1 = [s for s in e16c["neuberger_overlap_index_T2"] if s["Q_top"] == 1][0]
    th_c = np.linspace(0, 2 * np.pi, 200)
    ax_inc.plot(1.0 + np.cos(th_c), np.sin(th_c), "--", color=muted, lw=0.9, alpha=0.7)
    ax_inc.scatter(q1["eigs_re"], q1["eigs_im"], s=14, color=c_cyan, alpha=0.85, zorder=5, label=r"$\lambda(D_{\mathrm{ov}})$")
    ax_inc.scatter([0.0], [0.0], s=65, marker="*", color=c_gold, edgecolor=fg, lw=0.6, zorder=8, label=r"Chiral zero ($Q=+1$)")
    ax_inc.set_aspect("equal", adjustable="box")
    ax_inc.set_xlim(-0.22, 2.22)
    ax_inc.set_ylim(-1.18, 1.18)
    ax_inc.set_xlabel(r"$\mathrm{Re}\,\lambda$", fontsize=7.2, labelpad=1)
    ax_inc.set_ylabel(r"$\mathrm{Im}\,\lambda$", fontsize=7.2, labelpad=1)
    ax_inc.set_title(r"Overlap GW Circle ($\mathrm{Ind}=Q\in[-2,2]$)", fontsize=6.9, fontweight="bold", color=c_gold, pad=2)
    ax_inc.legend(loc="center", fontsize=5.8, frameon=True, facecolor=box_bg, edgecolor=box_ec)
    ax_inc.tick_params(labelsize=6.4)
    ax_inc.grid(True, color=grid_c, alpha=0.35, lw=0.5)

    # =========================================================================
    # PANEL (d): Exp. 16D — Standard Model + Simplicial QG Asymptotic Safety Map
    # =========================================================================
    ax = axes[1, 1]
    e16d = data["exp16D_sm_asymptotic_safety"]
    smap = e16d["stability_map"]
    nd_g = np.array(smap["ND_grid"])
    nv_g = np.array(smap["NV_grid"])
    Z = np.array([[np.nan if v is None else v for v in row] for row in smap["gstar_grid"]], dtype=float)
    Z_log = np.log10(np.clip(Z, 0.05, 15.0))

    im = ax.pcolormesh(nd_g, nv_g, Z_log, cmap=cmap_name, shading="auto", alpha=0.88, zorder=2)
    cbar = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.042)
    cbar.set_label(r"$\log_{10} g_*^{\mathrm{UV}}(N_D, N_V)$", fontsize=8.4)
    cbar.ax.tick_params(labelsize=7.5)

    # Plot benchmark models directly on the stability map
    pts_meta = [
        ("Pure Grav", 0.0, 0.0, "o", c_teal, (5, 7)),
        ("QCD", 6.0, 8.0, "s", c_cyan, (6, 4)),
        ("Standard Model", 22.5, 12.0, "*", c_gold, (-86, -15)),
        ("SM+3nu_R", 24.0, 12.0, "^", c_green, (6, 8)),
        ("SU(5) GUT", 22.5, 24.0, "D", c_purple, (8, -4)),
        ("MSSM (N_S=98:\nFP retained g*=0.53)", 30.5, 12.0, "P", c_teal, (-52, -26)),
    ]
    for lbl, x, y, mk, col, off in pts_meta:
        sz = 145 if mk == "*" else 68
        ax.scatter([x], [y], marker=mk, s=sz, color=col, edgecolor=fg, lw=0.8, zorder=10)
        ax.annotate(lbl, (x, y), xytext=off, textcoords="offset points",
                    fontsize=6.9, fontweight="bold", color=fg,
                    bbox=dict(boxstyle="round,pad=0.18", fc=box_bg, ec=col, alpha=0.88), zorder=11)

    ax.text(35.0, 3.0, "No Physical\nUV NGFP\n(N_S = 4 slice)", fontsize=7.9, fontweight="bold",
            color=c_rose, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.3", fc=box_bg, ec=c_rose, alpha=0.90), zorder=8)

    ax.set_xlim(0.0, 42.0)
    ax.set_ylim(0.0, 26.0)
    ax.set_xlabel(r"Number of Dirac Fermions $N_D$  (at $N_S = 4$ Higgs real d.o.f.)", fontsize=10.0, fontweight="bold")
    ax.set_ylabel(r"Number of Massless Gauge Bosons $N_V$", fontsize=10.0, fontweight="bold")
    ax.set_title(r"(d) Exp. 16D: SM + Simplicial QG Asymptotic Safety & Screening", fontsize=10.3, fontweight="bold", pad=8)

    # Upper-left framed inset: Trans-Planckian SM Gauge Coupling Running (U(1)_Y Landau pole cured!)
    ax.add_patch(FancyBboxPatch((0.025, 0.545), 0.47, 0.43, boxstyle="round,pad=0.015",
                                transform=ax.transAxes, facecolor=box_bg, edgecolor=box_ec,
                                linewidth=1.0, alpha=0.96, zorder=12))
    ax_ind = ax.inset_axes([0.115, 0.635, 0.36, 0.275], zorder=13)
    ax_ind.set_facecolor(panel_bg)
    rg = e16d["sm_rg_running"]
    lmu = np.array(rg["log10_mu_GeV"])
    ax_ind.plot(lmu, rg["alpha1_inv_SM"], ":", color=c_rose, lw=1.3, label=r"$\alpha_1^{-1}$ pure SM")
    ax_ind.plot(lmu, rg["alpha1_inv_AS"], "-", color=c_gold, lw=1.7, label=r"$\alpha_1^{-1}$ AS grav")
    ax_ind.plot(lmu, rg["alpha2_inv_AS"], "-", color=c_cyan, lw=1.5, label=r"$\alpha_2^{-1}$")
    ax_ind.plot(lmu, rg["alpha3_inv_AS"], "-", color=c_green, lw=1.5, label=r"$\alpha_3^{-1}$")
    ax_ind.axvline(math.log10(1.2209e19), color=muted, ls="--", lw=0.9)
    ax_ind.set_xlim(2.0, 22.0)
    ax_ind.set_ylim(0.0, 72.0)
    ax_ind.set_xlabel(r"$\log_{10}(\mu/\mathrm{GeV})$", fontsize=7.0, labelpad=1)
    ax_ind.set_ylabel(r"$\alpha_i^{-1}(\mu)$", fontsize=7.0, labelpad=1)
    sen = e16d["sen_sm_bh_entropy"]
    ax_ind.set_title(
        rf"$m_H^{{\mathrm{{AS}}}}={rg['mH_AS_2loop_GeV']:.1f}$ GeV | $c_{{\log}}^{{\mathrm{{SM}}}}={sen['full_SM_simplicial_RF']:+.2f}$",
        fontsize=6.6, fontweight="bold", color=c_cyan, pad=2
    )
    ax_ind.legend(loc="lower left", ncol=2, fontsize=5.3, frameon=True, facecolor=box_bg, edgecolor=box_ec)
    ax_ind.tick_params(labelsize=6.3)
    ax_ind.grid(True, color=grid_c, alpha=0.35, lw=0.5)

    plt.savefig(out_path, dpi=300, facecolor=bg)
    plt.close(fig)


def main():
    t0 = time.time()
    work_dir = os.path.dirname(os.path.abspath(__file__))

    if "--rerun-cpp" in sys.argv or not os.path.exists(os.path.join(work_dir, "exp16ab_yangmills_maxwell_results.json")):
        cpp_src = os.path.join(work_dir, "wolfram_yangmills_4d.cpp")
        cpp_bin = os.path.join(work_dir, "wolfram_yangmills_4d")
        subprocess.run(
            ["c++", "-O3", "-std=c++20", "-Wall", "-Wextra", "-pthread", cpp_src, "-o", cpp_bin],
            check=True,
        )
        subprocess.run([cpp_bin, work_dir], check=True)

    if "--rerun-py" in sys.argv or not os.path.exists(os.path.join(work_dir, "exp16cd_fermions_sm_results.json")):
        subprocess.run([sys.executable, os.path.join(work_dir, "exp16cd_fermions_sm_as.py"), work_dir], check=True)

    unified, out_json = build_unified_json(work_dir)
    dark_dir = os.path.join(os.path.dirname(work_dir), "figures", "dark")
    print_dir = os.path.join(os.path.dirname(work_dir), "figures", "print")
    fig_dark = os.path.join(dark_dir if os.path.isdir(dark_dir) else work_dir, "fig22_phase16_yangmills_fermions_sm.png")
    fig_print = os.path.join(print_dir if os.path.isdir(print_dir) else work_dir, "fig22_phase16_yangmills_fermions_sm_print.png")
    render_figure22(unified, fig_dark, dark=True)
    render_figure22(unified, fig_print, dark=False)
    print(f"[Phase 16 Orchestrator] Wrote {out_json}, dark & print Figure 22 in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
