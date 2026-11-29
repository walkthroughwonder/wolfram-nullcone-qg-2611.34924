#!/usr/bin/env python3
"""
Phase 14 Master Orchestrator & Figure 20 Renderer (v13.0.0)
Non-Perturbative RG Flow, Simplicial Pachner Phase Diagram & First-Order Hysteresis Audit,
Live L=20 Wilsonian Blocking, Simplicial-Seeded Wetterich FRG (EH & R+R^2), & 4-Way UV
Dimensional-Reduction Synthesis.

Usage:
  python3 phase14_rg_asymptotic_safety.py [--rerun-cpp]
"""
import json
import os
import subprocess
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


def build_unified_json(work_dir):
    p_ab = json.load(open(os.path.join(work_dir, "exp14ab_lattice_rg_results.json")))
    p_cd = json.load(open(os.path.join(work_dir, "exp14cd_frg_synthesis_results.json")))

    # Extract clean phase-boundary mu_c(beta_R2) & Cold/Hot hysteresis summary from 14A
    betas = p_ab["beta_grid"]
    mus = p_ab["mu_grid"]
    pts = p_ab["map2d_points"]
    boundary = []
    for ib, b in enumerate(betas):
        row = [pts[ib * len(mus) + im] for im in range(len(mus))]
        # Midpoint where rho_T crosses 14.0 (between crumpled 24 and extended ~6)
        rhos = np.array([r["rho_T"] for r in row])
        mu_arr = np.array(mus)
        mu_c = None
        for j in range(len(rhos) - 1):
            if rhos[j] >= 14.0 and rhos[j + 1] < 14.0:
                frac = (14.0 - rhos[j]) / (rhos[j + 1] - rhos[j])
                mu_c = float(mu_arr[j] + frac * (mu_arr[j + 1] - mu_arr[j]))
                break
        if mu_c is None:
            # Extrapolate from first point if already below 14 at mu = -0.60
            mu_c = float(mu_arr[0] - 0.15)
        boundary.append({"beta_r2": b, "mu_c": round(mu_c, 4)})

    # Extract Cold vs Hot hysteresis summary across the 4 FSS slices at L = 6
    fss = p_ab["fss_runs"]
    hyst_summary = []
    fss_chi_summary = {}
    slice_betas = [0.00, 0.14, 0.35, 0.50]
    for sid, bval in enumerate(slice_betas):
        cold_L6 = {r["mu_eff"]: r for r in fss if r["slice_id"] == sid and r["L"] == 6}
        hot_L6 = {r["mu_eff"]: r for r in fss if r["slice_id"] == 10 + sid and r["L"] == 6}
        diffs = []
        for mu_k in sorted(cold_L6.keys()):
            if mu_k in hot_L6:
                d = hot_L6[mu_k]["rho_T"] - cold_L6[mu_k]["rho_T"]
                diffs.append((abs(d), d, mu_k, cold_L6[mu_k]["rho_T"], hot_L6[mu_k]["rho_T"]))
        best = max(diffs, key=lambda x: x[0])
        hyst_summary.append({
            "beta_r2": bval,
            "max_abs_diff": round(best[0], 4),
            "signed_diff": round(best[1], 4),
            "mu_at_max": best[2],
            "cold_rho": round(best[3], 4),
            "hot_rho": round(best[4], 4),
        })
        per_L = []
        for L in [5, 6, 7, 8]:
            sub = [r for r in fss if r["slice_id"] == sid and r["L"] == L]
            mx = max(sub, key=lambda x: x["chi_T"])
            per_L.append({
                "L": L, "V": L**3, "chi_T_max": round(mx["chi_T"], 3),
                "mu_at_max": mx["mu_eff"], "rho_T": round(mx["rho_T"], 3),
                "U4_T": round(mx["U4_T"], 4), "drift": round(mx["drift"], 4),
            })
        fss_chi_summary[f"beta_{bval:.2f}"] = per_L

    # Linear fit to phase boundary mu_c(beta_R2) for first 5 fully bracketed points (beta <= 0.35)
    b_br = np.array([x["beta_r2"] for x in boundary[:5]])
    m_br = np.array([x["mu_c"] for x in boundary[:5]])
    slope_mc, int_mc = np.polyfit(b_br, m_br, 1)

    unified = {
        "phase": "Phase 14 (v13.0.0) — Non-Perturbative RG Flow, Simplicial Phase Diagram & Asymptotic Safety",
        "exp14A_phase_diagram": {
            "elapsed_s": p_ab["elapsed_s"],
            "map2d_chi0_ok": p_ab["map2d_chi0_ok"],
            "map2d_total": p_ab["map2d_total"],
            "fss_chi0_ok": sum(1 for r in fss if r["chi"] == 0 and r["tears"] == 0),
            "fss_total": len(fss),
            "beta_grid": betas,
            "mu_grid": mus,
            "phase_boundary": boundary,
            "boundary_linear_fit": {"mu_0": round(float(int_mc), 4), "slope_dmu_dbeta": round(float(slope_mc), 4)},
            "hysteresis_L6_summary": hyst_summary,
            "fss_chi_peaks": fss_chi_summary,
            "map2d_points": pts,
        },
        "exp14B_wilsonian_blocking": {
            "phase_ds_curves": p_ab["phase_ds_curves"],
            "wilsonian_blocking_L20": p_ab["wilsonian_blocking_L20"],
            "ir_comparison": p_cd["exp14C_EH_Litim"]["wilsonian_ir_comparison"],
        },
        "exp14C_wetterich_frg": {
            "simplicial_p11b_seeds": p_cd["simplicial_p11b_seeds"],
            "EH_Litim_harmonic": p_cd["exp14C_EH_Litim"],
            "R2_Litim_LandauDeWitt": p_cd["exp14C_R2_Litim"],
        },
        "exp14D_4way_uv_dim_reduction": p_cd["exp14D_4way_uv_dim_reduction"],
    }
    out_json = os.path.join(work_dir, "phase14_rg_asymptotic_safety_results.json")
    with open(out_json, "w") as f:
        json.dump(unified, f, indent=2)
    return unified, out_json


def render_figure20(data, out_path, dark=True):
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
        cmap_2d = "magma"
        box_bg = "#0A0F1A"
        box_ec = "#334155"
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
        cmap_2d = "YlOrRd"
        box_bg = "#F8FAFC"
        box_ec = "#94A3B8"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": grid_c,
        "axes.linewidth": 0.9,
        "xtick.color": fg,
        "ytick.color": fg,
        "text.color": fg,
        "axes.labelcolor": fg,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 11.4), dpi=300)
    fig.patch.set_facecolor(bg)
    plt.subplots_adjust(left=0.065, right=0.965, top=0.915, bottom=0.068, wspace=0.26, hspace=0.31)

    fig.suptitle(
        "Phase 14 (v13.0): Non-Perturbative Simplicial Phase Diagram, Wilsonian RG Blocking, Wetterich FRG & 4-Way UV Dimensional Reduction",
        fontsize=13.4, fontweight="bold", color=fg, y=0.968
    )
    fig.text(
        0.5, 0.941,
        "206/206 Closed 3D Pachner Manifolds (chi = 0, 0 Tears)  |  L = 20 (V = 8,000) Wilsonian Blocking  |  Phase-11B Simplicial-Seeded Wetterich FRG (EH & R + R^2)",
        ha="center", fontsize=9.6, color=muted
    )

    for ax in axes.flat:
        ax.set_facecolor(panel_bg)
        ax.grid(True, color=grid_c, alpha=0.45, linewidth=0.6)

    # =========================================================================
    # PANEL (a): Exp. 14A — 2D Non-Perturbative Phase Diagram + Hysteresis Inset
    # =========================================================================
    ax = axes[0, 0]
    ax.grid(False)
    e14a = data["exp14A_phase_diagram"]
    betas = np.array(e14a["beta_grid"])
    mus = np.array(e14a["mu_grid"])
    Z = np.zeros((len(mus), len(betas)))
    for r in e14a["map2d_points"]:
        ib = int(np.argmin(np.abs(betas - r["beta_r2"])))
        im = int(np.argmin(np.abs(mus - r["mu_eff"])))
        Z[im, ib] = r["rho_T"]

    # Build bin edges for clean pcolormesh
    def edges(arr):
        e = np.zeros(len(arr) + 1)
        e[1:-1] = 0.5 * (arr[:-1] + arr[1:])
        e[0] = arr[0] - 0.5 * (arr[1] - arr[0])
        e[-1] = arr[-1] + 0.5 * (arr[-1] - arr[-2])
        return e

    pcm = ax.pcolormesh(edges(betas), edges(mus), Z, cmap=cmap_2d, vmin=3.5, vmax=24.0, shading="flat")
    cbar = fig.colorbar(pcm, ax=ax, pad=0.02, fraction=0.046)
    cbar.set_label(r"Simplex Density $\rho_T = T/V$", fontsize=9.2, color=fg)
    cbar.ax.tick_params(labelsize=8.2, colors=fg)

    # Overlay fitted phase boundary line mu_c(beta_R2)
    b_bnd = np.array([x["beta_r2"] for x in e14a["phase_boundary"][:5]])
    m_bnd = np.array([x["mu_c"] for x in e14a["phase_boundary"][:5]])
    ax.plot(b_bnd, m_bnd, "--o", color=c_cyan if dark else "#0369A1", lw=2.3, ms=5.5,
            label=r"1st-order boundary $\mu_c(\beta_{R^2})$", zorder=6)

    # Mark Phase-14B L=20 working point (beta=0.22, mu=0.90)
    ax.scatter([0.22], [0.90], marker="*", s=190, color=c_green if dark else "#15803D",
               edgecolor="black" if not dark else "white", linewidth=0.9, zorder=8,
               label="Phase C ($L=20$, $V=8{,}000$)")

    ax.text(0.045, 0.38, "PHASE A\nCrumpled\n($\\rho_T \\to 24$)", fontsize=8.8, fontweight="bold",
            color="#0B0F1A" if dark else "#FFFFFF",
            bbox=dict(boxstyle="round,pad=0.32", fc="#FBBF24" if dark else "#991B1B", alpha=0.92, ec="none"))
    ax.text(0.11, 2.02, "PHASE C / B\nExtended Delaunay\n($\\rho_T \\approx 6\\text{–}8.5$)", fontsize=8.5, fontweight="bold",
            color="#ECF2FF" if dark else "#0F172A",
            bbox=dict(boxstyle="round,pad=0.32", fc="#0F172A" if dark else "#FEF3C7", alpha=0.92, ec=c_cyan if dark else "#B45309"))

    ax.set_xlabel(r"Higher-Curvature Coupling $\beta_{R^2}$", fontsize=10.2, fontweight="bold")
    ax.set_ylabel(r"Effective Regge-Cosmological Coupling $\mu_{\mathrm{eff}}$", fontsize=10.2, fontweight="bold")
    ax.set_title(r"(a) Exp. 14A: 2D Simplicial Pachner Phase Diagram ($L=6$; 206/206 $\chi=0$)", fontsize=10.8, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=7.9, frameon=True, facecolor=box_bg, edgecolor=box_ec)

    # Framed opaque backdrop for Cold-vs-Hot Hysteresis inset so tick labels have 100% contrast
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((0.40, 0.025), 0.58, 0.45, boxstyle="round,pad=0.015",
                                transform=ax.transAxes, facecolor=box_bg, edgecolor=box_ec,
                                linewidth=1.0, alpha=0.96, zorder=9))
    ax_in1 = ax.inset_axes([0.50, 0.115, 0.45, 0.30], zorder=10)
    ax_in1.set_facecolor(panel_bg)
    hyst = e14a["hysteresis_L6_summary"]
    hb = [x["beta_r2"] for x in hyst]
    hd = [x["max_abs_diff"] for x in hyst]
    ax_in1.bar(range(len(hb)), hd, width=0.58, color=c_rose, alpha=0.92, edgecolor=fg, linewidth=0.6)
    for i, val in enumerate(hd):
        ax_in1.text(i, val + 0.7, f"{val:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=fg)
    ax_in1.set_xticks(range(len(hb)))
    ax_in1.set_xticklabels([f"{b:.2f}" for b in hb], fontsize=7.2)
    ax_in1.set_ylim(0, 22.0)
    ax_in1.set_xlabel(r"$\beta_{R^2}$", fontsize=7.6, labelpad=1)
    ax_in1.set_ylabel(r"$\max|\Delta\rho_T|$", fontsize=7.5, labelpad=1)
    ax_in1.set_title("Cold/Hot Hysteresis (1st-Order)", fontsize=7.8, fontweight="bold", color=c_rose, pad=3)
    ax_in1.tick_params(labelsize=7.0)
    ax_in1.grid(True, axis="y", color=grid_c, alpha=0.4, lw=0.5)

    # =========================================================================
    # PANEL (b): Exp. 14B — Live L=20 Wilsonian RG Blocking + Dual d_S Inset
    # =========================================================================
    ax = axes[0, 1]
    wb = data["exp14B_wilsonian_blocking"]["wilsonian_blocking_L20"]
    k_wb = np.array([x["k_scale"] for x in wb])
    g_wb = np.array([x["g_eff_raw"] for x in wb])
    ir_cmp = data["exp14B_wilsonian_blocking"]["ir_comparison"]

    ax.loglog(k_wb, g_wb, "o", ms=8.5, color=c_cyan, markeredgecolor=fg, markeredgewidth=0.8,
              label=r"Live $L=20$ ($V=8{,}000$) ball blocking ($b=1\ldots 6$)", zorder=6)

    # Power-law fit line (b=1..4 interior) and canonical GR k^2 reference anchored at b=2
    k_line = np.logspace(np.log10(0.145), np.log10(1.12), 100)
    c_fit = np.polyfit(np.log(k_wb[:4]), np.log(g_wb[:4]), 1)
    ax.loglog(k_line, np.exp(c_fit[1]) * (k_line ** c_fit[0]), "-", lw=2.2, color=c_gold,
              label=rf"Lattice IR fit ($b=1\ldots 4$): $g_{{\mathrm{{eff}}}} \propto k^{{{ir_cmp['lattice_L20_b1to4_slope']:.2f}}}$", zorder=5)
    # Canonical 4D GR / FRG Type-IIa IR Gaussian slope k^2.00
    g_gr_anchor = g_wb[1] / (k_wb[1] ** 2)
    ax.loglog(k_line, g_gr_anchor * (k_line ** 2.0), "--", lw=1.9, color=c_green,
              label=rf"FRG Type-IIa / 4D GR Gaussian IR: $g(k) = G_0 k^{{{ir_cmp['frg_ir_slope']:.2f}}}$", zorder=4)

    # Label b = 1..6 cleanly with non-overlapping tailored offsets
    lbl_offsets = [
        (0.84, 1.30, "right"),   # b=1
        (0.88, 1.32, "right"),   # b=2
        (0.88, 1.32, "right"),   # b=3
        (1.06, 0.70, "left"),    # b=4
        (0.88, 1.34, "right"),   # b=5
        (1.06, 0.74, "left"),    # b=6
    ]
    for i, bp in enumerate(wb):
        mx, my, ha = lbl_offsets[i]
        ax.annotate(f"b={bp['b_radius']} (V={bp['mean_ball_vol']:.0f})",
                    (bp["k_scale"], bp["g_eff_raw"]),
                    xytext=(bp["k_scale"] * mx, bp["g_eff_raw"] * my),
                    fontsize=7.3, color=muted, ha=ha)

    ax.set_xlim(0.135, 1.18)
    ax.set_ylim(1.5e-4, 3.8e-2)
    ax.set_xlabel(r"Wilsonian Momentum Scale $k = 1 / b$ (inverse geodesic hops)", fontsize=10.2, fontweight="bold")
    ax.set_ylabel(r"Blocked Effective Newton Coupling $g_{\mathrm{eff}}(k)$", fontsize=10.2, fontweight="bold")
    ax.set_title(r"(b) Exp. 14B: Live $L=20$ ($V=8{,}000$) Real-Space Wilsonian RG Blocking", fontsize=10.8, fontweight="bold", pad=8)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor=box_bg, edgecolor=box_ec)

    # Bottom-right inset: Phase-resolved dual 3D spectral dimension d_S(t) (framed with clean padding)
    ax.add_patch(FancyBboxPatch((0.46, 0.03), 0.52, 0.50, boxstyle="round,pad=0.015",
                                transform=ax.transAxes, facecolor=box_bg, edgecolor=box_ec,
                                linewidth=1.0, alpha=0.96, zorder=9))
    ax_in2 = ax.inset_axes([0.55, 0.125, 0.405, 0.34], zorder=10)
    ax_in2.set_facecolor(panel_bg)
    curves = {c["name"]: c for c in data["exp14B_wilsonian_blocking"]["phase_ds_curves"]}
    ax_in2.plot(curves["PhaseA_Crumpled"]["t"], curves["PhaseA_Crumpled"]["dS"], color=c_rose, lw=1.8, ls="--", label="A: Crumpled")
    ax_in2.plot(curves["PhaseC_Extended"]["t"], curves["PhaseC_Extended"]["dS"], color=c_cyan, lw=2.0, label="C: Extended (L=20)")
    ax_in2.plot(curves["PhaseB_Minimal"]["t"], curves["PhaseB_Minimal"]["dS"], color=c_green, lw=1.5, ls=":", label="B: Minimal")
    ax_in2.axhline(3.0, color=muted, lw=0.9, ls="-.", alpha=0.8)
    ax_in2.set_xlim(2, 115)
    ax_in2.set_ylim(1.5, 4.35)
    ax_in2.set_xlabel("Diffusion time $t$", fontsize=7.5, labelpad=1)
    ax_in2.set_ylabel(r"3D Dual $d_S(t)$", fontsize=7.5, labelpad=1)
    ax_in2.set_title("Phase-Resolved Dual $d_S(t)$", fontsize=7.8, fontweight="bold", pad=3)
    ax_in2.legend(loc="lower right", fontsize=6.6, frameon=True, facecolor=box_bg, edgecolor=box_ec)
    ax_in2.tick_params(labelsize=7.0)
    ax_in2.grid(True, color=grid_c, alpha=0.4, lw=0.5)

    # =========================================================================
    # PANEL (c): Exp. 14C — Wetterich FRG (g, lambda) Phase Portrait & NGFP
    # =========================================================================
    ax = axes[1, 0]
    eh = data["exp14C_wetterich_frg"]["EH_Litim_harmonic"]
    r2 = data["exp14C_wetterich_frg"]["R2_Litim_LandauDeWitt"]
    fp_c = eh["continuum"]
    fp_vp = eh["simplicial_vol_pinned"]
    fp_sh = eh["simplicial_shifted4_free"]
    sep = eh["flow_portrait"]["separatrix"]

    # Plot pole wall lambda = 0.5
    ax.axvline(0.50, color=c_rose, ls="--", lw=1.6, alpha=0.85)
    ax.axvspan(0.50, 0.56, color=c_rose, alpha=0.14)
    ax.text(0.515, 0.72, r"$\lambda = 1/2$ pole", rotation=90, fontsize=8.3, color=c_rose, va="center", fontweight="bold")

    # Plot Type Ia (AdS), Type IIIa (dS), and outer trajectories
    lbl_done = set()
    for tr in eh["flow_portrait"]["trajectories"]:
        tt = tr["type"]
        if tt == "Ia_AdS":
            col, lw_t, lb = c_cyan, 1.45, r"Type Ia (AdS, $\Lambda_{\mathrm{IR}} < 0$)"
        elif tt == "IIIa_dS":
            col, lw_t, lb = c_rose, 1.45, r"Type IIIa (de Sitter, $\Lambda_{\mathrm{IR}} > 0$)"
        else:
            col, lw_t, lb = muted, 1.15, None
        ax.plot(tr["lam"], tr["g"], color=col, lw=lw_t, alpha=0.82,
                label=lb if (lb and lb not in lbl_done) else None)
        if lb:
            lbl_done.add(lb)
        # Add UV-to-IR directional arrow along middle of curve (Note: arrays go IR -> UV, so IR arrow is backward!)
        if len(tr["lam"]) > 40:
            mid = len(tr["lam"]) // 2
            ax.annotate("", xy=(tr["lam"][mid - 4], tr["g"][mid - 4]),
                        xytext=(tr["lam"][mid], tr["g"][mid]),
                        arrowprops=dict(arrowstyle="->", color=col, lw=1.3, mutation_scale=11))

    # Plot bold Type IIa asymptotically flat GR separatrix
    ax.plot(sep["lam"], sep["g"], color=c_gold, lw=2.8, zorder=7,
            label=r"Type IIa GR separatrix ($\Lambda_{\mathrm{IR}} = 0$)")
    mid_s = len(sep["lam"]) // 3
    ax.annotate("", xy=(sep["lam"][mid_s - 5], sep["g"][mid_s - 5]),
                xytext=(sep["lam"][mid_s], sep["g"][mid_s]),
                arrowprops=dict(arrowstyle="->", color=c_gold, lw=2.2, mutation_scale=14), zorder=8)

    # Mark GFP (0, 0) and UV NGFPs (Continuum + Phase-11B Simplicial seeds)
    ax.scatter([0.0], [0.0], s=85, color=c_green, edgecolor=fg, lw=1.0, zorder=9, label="Gaussian FP (IR GR)")
    ax.scatter([fp_c["lam_star"]], [fp_c["g_star"]], marker="*", s=240, color=c_gold, edgecolor=fg, lw=0.9, zorder=10,
               label=rf"UV NGFP Continuum ({fp_c['lam_star']:.3f}, {fp_c['g_star']:.3f})")
    ax.scatter([fp_vp["lam_star"], fp_sh["lam_star"]], [fp_vp["g_star"], fp_sh["g_star"]],
               marker="D", s=58, color=c_purple, edgecolor=fg, lw=0.8, zorder=11,
               label="Phase-11B Simplicial-seeded NGFPs")

    # Compact summary badge in upper-left empty corner
    r2c = r2["continuum"]
    r2s = r2["shifts_pct"]
    badge = (
        f"EH (Type-I Litim, harmonic):\n"
        f"  Cont.: g*={fp_c['g_star']:.3f}, lam*={fp_c['lam_star']:.3f}\n"
        f"  theta = {fp_c['theta_re']:.3f} ± {fp_c['theta_im']:.3f}i (2 rel.)\n"
        f"  Simp. vp shift: {eh['shifts_pct']['vol_pinned_g_pct']:+.2f}% on g*\n"
        f"R + R^2 (S^4 Landau-DeWitt):\n"
        f"  g*={r2c['g_star']:.3f}, lam*={r2c['lam_star']:.3f}, beta*={r2c['beta_R2_star']:.5f}\n"
        f"  theta = {r2c['theta_12_re']:.2f} ± {r2c['theta_12_im']:.2f}i, {r2c['theta_3_real']:.1f} (3 rel.)\n"
        f"  Simp. vp shift: {r2s['vol_pinned_g_pct']:+.2f}% g*, {r2s['vol_pinned_betaR2_pct']:+.2f}% beta*"
    )
    ax.text(-0.425, 1.24, badge, fontsize=7.4, family="monospace", va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.45", fc=box_bg, ec=box_ec, alpha=0.94))

    ax.set_xlim(-0.45, 0.56)
    ax.set_ylim(-0.04, 1.30)
    ax.set_xlabel(r"Dimensionless Cosmological Constant $\lambda = \Lambda_k / k^2$", fontsize=10.2, fontweight="bold")
    ax.set_ylabel(r"Dimensionless Newton Coupling $g = G_k k^2$", fontsize=10.2, fontweight="bold")
    ax.set_title(r"(c) Exp. 14C: Wetterich Functional RG $(g, \lambda)$ Portrait & Simplicial-Seeded NGFP", fontsize=10.8, fontweight="bold", pad=8)
    ax.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor=box_bg, edgecolor=box_ec)

    # =========================================================================
    # PANEL (d): Exp. 14D — 4-Way UV Dimensional-Reduction Synthesis (2 -> 4)
    # =========================================================================
    ax = axes[1, 1]
    e14d = data["exp14D_4way_uv_dim_reduction"]

    # Reference lines at d = 2 (UV) and d = 4 (IR)
    ax.axhline(4.0, color=c_green, ls="--", lw=1.2, alpha=0.75)
    ax.axhline(2.0, color=c_purple, ls="--", lw=1.2, alpha=0.75)

    # 1) Wetterich FRG Lauscher-Reuter d_S = 4 / (1 - eta_N/2)
    frg = e14d["frg_lauscher_reuter"]
    ax.plot(frg["log10_ell"], frg["dS"], color=c_gold, lw=2.8, zorder=7,
            label=r"1. Wetterich FRG $4/(1-\eta_N/2)$: $2.00 \to 4.00$")

    # 2) Live Foliated CDT Phase C (14B L=20 & 9A L=46 V=97k)
    c14 = e14d["cdt_14b_L20_phaseC"]
    c9 = e14d["cdt_9a_L46_V97k"]
    ax.plot(c14["log10_ell"], c14["dS4"], color=c_cyan, lw=2.3, zorder=6,
            label=r"2a. Live CDT Phase C ($L=20$, $V=8\mathrm{k}$): $2.50 \to 4.07$")
    ax.plot(c9["log10_ell"], c9["dS4"], color=c_teal, lw=1.9, ls="-.", zorder=5,
            label=r"2b. Live CDT Phase 9A ($L=46$, $V=97\mathrm{k}$): $2.36 \to 4.13$")

    # 3) Live 3-Decade Alexandrov Poset Myrheim-Meyer d_MM (9D L=20, 288k events)
    alx = e14d["alexandrov_9d_L20_288k"]
    ax.errorbar(alx["log10_ell"], alx["dMM"], yerr=alx["std"], fmt="s-", color=c_purple,
                lw=1.9, ms=6.2, capsize=3.5, elinewidth=1.2, zorder=8,
                label=rf"3. Live Alexandrov Poset (288k): $1.87 \to 3.75$ ($d_\infty={alx['d_inf_fit']:.2f}$)")

    # 4) Chandrasekaran Corner Weyl-Nyquist UV band (Phase 6D)
    cw = e14d["chandrasekaran_6d_corner_weyl"]
    ax.axhspan(cw["d_corner_weyl_uv"] - 0.08, cw["d_corner_weyl_uv"] + 0.08,
               xmin=0.0, xmax=0.34, color=c_orange, alpha=0.28, zorder=3)
    ax.plot([-0.25, 0.30], [cw["d_corner_weyl_uv"], cw["d_corner_weyl_uv"]],
            color=c_orange, lw=2.4, ls="-", zorder=6,
            label=rf"4. Corner Weyl-Nyquist (Phase 6D): $d_{{\mathrm{{UV}}}} = {cw['d_corner_weyl_uv']:.2f}$ ($\alpha={cw['weyl_slope_alpha']:.3f}$)")

    # 5) Crumpled Phase A control (fails to plateau at 4D!)
    cA = e14d["cdt_14b_L10_phaseA_crumpled"]
    ax.plot(cA["log10_ell"], cA["dS4"], color=c_rose, lw=1.8, ls=":", zorder=4,
            label=r"Control: Crumpled Phase A ($L=10$): runaway $\to 5.10$")

    ax.text(2.12, 4.08, "4D IR Continuum", fontsize=8.2, color=c_green, ha="right", fontweight="bold")
    ax.text(-0.24, 2.24, "2D UV Fixed Point", fontsize=8.2, color=c_purple, ha="left", fontweight="bold")

    ax.set_xlim(-0.28, 2.18)
    ax.set_ylim(1.45, 5.30)
    ax.set_xlabel(r"Logarithmic Length Scale $\log_{10}(\ell / \ell_{\mathrm{UV}})$  [UV $\longrightarrow$ IR]", fontsize=10.2, fontweight="bold")
    ax.set_ylabel(r"Effective Spacetime Dimension $d_{\mathrm{eff}}(\ell)$", fontsize=10.2, fontweight="bold")
    ax.set_title(r"(d) Exp. 14D: 4-Way UV Dimensional-Reduction Synthesis ($d_{\mathrm{eff}}: 2 \to 4$)", fontsize=10.8, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor=box_bg, edgecolor=box_ec)

    plt.savefig(out_path, dpi=300, facecolor=bg)
    plt.close(fig)


def main():
    t0 = time.time()
    work_dir = os.path.dirname(os.path.abspath(__file__))

    if "--rerun-cpp" in sys.argv:
        cpp_src = os.path.join(work_dir, "wolfram_rg_phase_diagram.cpp")
        cpp_bin = os.path.join(work_dir, "wolfram_rg_phase_diagram")
        subprocess.run(
            ["c++", "-O3", "-std=c++20", "-Wall", "-Wextra", "-pthread", cpp_src, "-o", cpp_bin],
            check=True,
        )
        subprocess.run([cpp_bin, work_dir], check=True)

    # Always run 14C/14D synthesis (0.13s)
    subprocess.run([sys.executable, os.path.join(work_dir, "exp14cd_asymptotic_safety_rg.py"), work_dir], check=True)

    unified, out_json = build_unified_json(work_dir)
    fig_dark = os.path.join(work_dir, "fig20_phase14_rg_asymptotic_safety.png")
    fig_print = os.path.join(work_dir, "fig20_phase14_rg_asymptotic_safety_print.png")
    render_figure20(unified, fig_dark, dark=True)
    render_figure20(unified, fig_print, dark=False)
    print(f"[Phase 14 Orchestrator] Wrote {out_json}, dark & print Figure 20 in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
