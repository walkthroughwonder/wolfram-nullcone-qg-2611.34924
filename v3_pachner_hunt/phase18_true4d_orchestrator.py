#!/usr/bin/env python3
"""
Phase 18 (True-4D Core Edition) Unified Audit Orchestrator & Publication Figure Generator.

Reads the 4 verified non-circular True-4D JSON datasets:
  - exp18a_true_4d_pachner_results.json
  - exp18b_multispin_results.json
  - exp18c_bpst_4d_overlap_results.json
  - exp18d_kerr_teukolsky_results.json
Verifies all hard scientific & numerical audit gates, writes:
  - phase18_true4d_summary.json
  - fig24_phase18_true4d_core.png (dark OLED theme)
  - fig24_phase18_true4d_core_print.png (publication print theme)

Run with:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 phase18_true4d_orchestrator.py [data_dir] [dark_copy_path]
"""
import json
import math
import pathlib
import shutil
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def build_palette(theme="dark"):
    if theme == "dark":
        return {
            "fig_bg": "#06080D",
            "ax_bg": "#0C1018",
            "inset_bg": "#0A0E16",
            "fg": "#EEF2F7",
            "muted": "#9AA6B8",
            "grid": "#1F2937",
            "spine": "#334155",
            "cyan": "#38BDF8",
            "emerald": "#34D399",
            "amber": "#FBBF24",
            "coral": "#FB7185",
            "violet": "#A78BFA",
            "sky": "#60A5FA",
            "slate": "#94A3B8",
            "badge_bg": "#0F172A",
            "badge_edge": "#334155",
            "band_alpha": 0.14,
        }
    return {
        "fig_bg": "#FFFFFF",
        "ax_bg": "#FAFBFC",
        "inset_bg": "#FFFFFF",
        "fg": "#0F172A",
        "muted": "#475569",
        "grid": "#E2E8F0",
        "spine": "#94A3B8",
        "cyan": "#0284C7",
        "emerald": "#059669",
        "amber": "#D97706",
        "coral": "#E11D48",
        "violet": "#7C3AED",
        "sky": "#2563EB",
        "slate": "#64748B",
        "badge_bg": "#F1F5F9",
        "badge_edge": "#CBD5E1",
        "band_alpha": 0.16,
    }


def style_ax(ax, p, grid_axis="both"):
    ax.set_facecolor(p["ax_bg"])
    ax.tick_params(colors=p["fg"], labelsize=8.5, length=3.5, width=0.8)
    for sp in ax.spines.values():
        sp.set_color(p["spine"])
        sp.set_linewidth(0.9)
    ax.grid(True, axis=grid_axis, color=p["grid"], linestyle="--", linewidth=0.6, alpha=0.85)


def add_badge(ax, text, x, y, p, ha="left", va="top", fontsize=7.6):
    ax.text(
        x, y, text,
        transform=ax.transAxes,
        ha=ha, va=va, fontsize=fontsize,
        color=p["fg"], family="monospace",
        bbox=dict(boxstyle="round,pad=0.38", facecolor=p["badge_bg"], edgecolor=p["badge_edge"], linewidth=0.9, alpha=0.93),
        zorder=20,
    )


def render_fig24(d18a, d18b, d18c, d18d, out_path, theme="dark"):
    p = build_palette(theme)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "axes.edgecolor": p["spine"],
        "text.color": p["fg"],
        "axes.labelcolor": p["fg"],
    })

    fig, axes = plt.subplots(2, 2, figsize=(17.6, 12.2), dpi=220, facecolor=p["fig_bg"])
    fig.subplots_adjust(left=0.062, right=0.962, top=0.905, bottom=0.062, wspace=0.25, hspace=0.29)

    fig.suptitle(
        "Phase 18 (True-4D Core Edition): 4D Pachner S⁴ EDT, Multi-Spin Schwarzschild Heat Kernel, SU(2) BPST Overlap & Exact Kerr Teukolsky",
        fontsize=13.4, fontweight="bold", color=p["fg"], y=0.968,
    )
    fig.text(
        0.5, 0.938,
        "Zero 1D/3D-as-4D proxies  •  Zero continuum background subtraction  •  ASan/UBSan + SymPy + Null-Control Audited  •  v17.0.0 True-4D Core",
        ha="center", va="center", fontsize=9.6, color=p["muted"],
    )

    # =========================================================================
    # PANEL (a): Exp 18A — True 4D Simplicial S^4 EDT Phase Transition & d_S
    # =========================================================================
    ax = axes[0, 0]
    style_ax(ax, p)
    edt_runs = [r for r in d18a["runs"] if r["label"].startswith("EDT_k2_")]
    edt_runs.sort(key=lambda r: r["kappa2"])
    k2s = np.array([r["kappa2"] for r in edt_runs])
    n0n4 = np.array([r["mean_N0_over_N4"] for r in edt_runs])
    chis = np.array([r["chi_N0"] for r in edt_runs])

    l1 = ax.plot(k2s, n0n4, "-o", color=p["cyan"], lw=2.2, ms=5.5, label=r"$N_0 / N_4$ (vertex density)", zorder=5)
    ax.axhline(0.25, color=p["cyan"], ls=":", lw=1.2, alpha=0.75)
    ax.text(3.38, 0.254, "4D BP limit 1/4", ha="right", va="bottom", fontsize=7.6, color=p["cyan"])
    ax.set_xlabel(r"4D Regge coupling $\kappa_2$  ($N_4 = 1{,}600$, closed $S^4$)", fontsize=9.4, labelpad=4)
    ax.set_ylabel(r"Vertex density $\langle N_0 / N_4 \rangle$", fontsize=9.4, color=p["cyan"])
    ax.set_xlim(-0.95, 3.55)
    ax.set_ylim(0.02, 0.285)
    ax.tick_params(axis="y", colors=p["cyan"])

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(p["coral"])
    ax2.spines["left"].set_color(p["cyan"])
    l2 = ax2.plot(k2s, chis, "--s", color=p["coral"], lw=1.8, ms=4.8, label=r"Susceptibility $\chi_{N_0}$", zorder=4)
    ax2.fill_between(k2s, 0, chis, color=p["coral"], alpha=0.10, zorder=2)
    ax2.set_ylabel(r"Susceptibility $\chi_{N_0} = \mathrm{Var}(N_0)/N_4$", fontsize=9.4, color=p["coral"])
    ax2.set_ylim(0.0, 0.135)
    ax2.tick_params(axis="y", colors=p["coral"], labelsize=8.5)

    pk_idx = int(np.argmax(chis))
    ax2.axvline(k2s[pk_idx], color=p["amber"], ls="-.", lw=1.1, alpha=0.75)
    ax2.annotate(
        f"Peak $\\chi_{{N_0}}={chis[pk_idx]:.3f}$\nat $\\kappa_2={k2s[pk_idx]:.2f}$",
        xy=(k2s[pk_idx], chis[pk_idx]),
        xytext=(k2s[pk_idx] + 0.55, chis[pk_idx] + 0.012),
        fontsize=8.0, color=p["amber"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=p["amber"], lw=1.1),
    )

    ax.text(-0.82, 0.115, "Crumpled\nphase", fontsize=8.0, color=p["muted"], style="italic")
    ax.text(2.85, 0.220, "Branched polymer", fontsize=7.8, color=p["muted"], style="italic", ha="center")

    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=7.9,
              frameon=True, facecolor=p["badge_bg"], edgecolor=p["badge_edge"], labelcolor=p["fg"])

    # Inset created on ax2 so it renders cleanly ABOVE the secondary susceptibility curve
    ins_a = ax2.inset_axes([0.55, 0.21, 0.42, 0.40], zorder=18)
    style_ax(ins_a, p)
    ins_a.set_facecolor(p["inset_bg"])
    ins_a.patch.set_alpha(0.97)
    run_cr = next(r for r in d18a["runs"] if r["label"] == "FSS_Crumpled_N6400")
    run_bp = next(r for r in d18a["runs"] if r["label"] == "FSS_BP_N6400")
    sig_cr = np.arange(2, min(101, len(run_cr["dS_curve"])))
    ds_cr = np.array(run_cr["dS_curve"][2:len(sig_cr) + 2], dtype=float)
    sig_bp = np.arange(2, min(101, len(run_bp["dS_curve"])))
    ds_bp = np.array(run_bp["dS_curve"][2:len(sig_bp) + 2], dtype=float)
    ins_a.plot(sig_cr, ds_cr, color=p["emerald"], lw=1.8, label=f"Crumpled N4=6400 ({run_cr['dS_sig100']:.2f})")
    ins_a.plot(sig_bp, ds_bp, color=p["violet"], lw=1.8, label=f"BP N4=6400 ({run_bp['dS_sig100']:.2f})")
    ins_a.axhline(4.0 / 3.0, color=p["violet"], ls=":", lw=1.0, alpha=0.8)
    ins_a.text(98, 1.46, "4/3", ha="right", fontsize=7.0, color=p["violet"])
    ins_a.set_title(r"Spectral dimension $d_S(\sigma)$ ($N_4=6{,}400$)", fontsize=7.6, color=p["fg"], pad=2.5)
    ins_a.set_xlabel(r"Diffusion time $\sigma$", fontsize=7.2, labelpad=1.5)
    ins_a.set_ylabel(r"$d_S$", fontsize=7.4, labelpad=1.5)
    ins_a.set_xlim(2, 102)
    ins_a.set_ylim(0.9, 4.1)
    ins_a.tick_params(labelsize=6.8)
    ins_a.legend(loc="upper right", fontsize=6.4, frameon=True, facecolor=p["badge_bg"], edgecolor=p["badge_edge"], labelcolor=p["fg"])

    sa = d18a["self_audit"]
    add_badge(
        ax2,
        f"χ₄≡2 (19/19) | Rev 300/300\nΔS err={sa['max_local_dS_err']:.1e}\n2-state Boltz: {sa['sym_boltz_rel_err']*100:.2f}%",
        0.02, 0.77, p, fontsize=7.2,
    )
    ax.set_title("(a) Exp 18A: True 4D Simplicial S⁴ Pachner Engine (All 5 Moves)", fontsize=10.3, fontweight="bold", pad=8)

    # =========================================================================
    # PANEL (b): Exp 18B — Zero-Background-Subtraction Multi-Spin S^2 x D^2
    # =========================================================================
    ax = axes[0, 1]
    style_ax(ax, p, grid_axis="x")
    rows_b = [
        ("Spin-0 Scalar\n(+1/45)",       d18b["spin_sectors"]["scalar"]["RF_deg3"],  d18b["spin_sectors"]["scalar"]["FREE_deg3"],  d18b["spin_sectors"]["scalar"]["b4_exact"],  d18b["spin_sectors"]["scalar"]["RF_deg3_err_pct"],  p["cyan"]),
        ("Spin-1/2 Dirac\n(-7/90)",      d18b["spin_sectors"]["dirac"]["RF_deg3"],   d18b["spin_sectors"]["dirac"]["FREE_deg3"],   d18b["spin_sectors"]["dirac"]["b4_exact"],   d18b["spin_sectors"]["dirac"]["RF_deg3_err_pct"],   p["violet"]),
        ("Spin-1 Vector\n(-11/45)",      d18b["spin_sectors"]["vec"]["RF_deg3"],     d18b["spin_sectors"]["vec"]["FREE_deg3"],     d18b["spin_sectors"]["vec"]["b4_exact"],     d18b["spin_sectors"]["vec"]["RF_deg3_err_pct"],     p["sky"]),
        ("Spin-1 Maxwell\n(-13/45)",     d18b["spin_sectors"]["maxwell"]["RF_deg3"], d18b["spin_sectors"]["maxwell"]["FREE_deg3"], d18b["spin_sectors"]["maxwell"]["b4_exact"], d18b["spin_sectors"]["maxwell"]["RF_deg3_err_pct"], p["emerald"]),
        ("Spin-2 Graviton\n(+212/45)",   d18b["spin_sectors"]["grav"]["RF_deg3"],    d18b["spin_sectors"]["grav"]["FREE_deg3"],    d18b["spin_sectors"]["grav"]["b4_exact"],    d18b["spin_sectors"]["grav"]["RF_deg3_err_pct"],    p["amber"]),
        ("IR Grav+γ c_log\n(+199/90)",   d18b["sen_clog_combinations"]["grav_photon"]["RF_deg3"], d18b["sen_clog_combinations"]["grav_photon"]["FREE_deg3"], d18b["sen_clog_combinations"]["grav_photon"]["exact_value"], d18b["sen_clog_combinations"]["grav_photon"]["RF_deg3_err_pct"], p["coral"]),
        ("Full SM+Grav c_log\n(+37/24)", d18b["sen_clog_combinations"]["full_sm_plus_gravity"]["RF_deg3"], d18b["sen_clog_combinations"]["full_sm_plus_gravity"]["FREE_deg3"], d18b["sen_clog_combinations"]["full_sm_plus_gravity"]["exact_value"], d18b["sen_clog_combinations"]["full_sm_plus_gravity"]["RF_deg3_err_pct"], p["coral"]),
    ]

    y_pos = np.arange(len(rows_b))[::-1]
    ax.axvspan(0.99, 1.01, color=p["emerald"], alpha=p["band_alpha"], label=r"$\pm 1\%$ exact band")
    ax.axvline(1.0, color=p["emerald"], ls="--", lw=1.3)
    ax.axhline(1.5, color=p["spine"], ls=":", lw=1.0, alpha=0.85)

    for idx, (lbl, rf3, free3, ex, err_pct, col) in enumerate(rows_b):
        y = y_pos[idx]
        r_rf3 = rf3 / ex
        r_free3 = free3 / ex
        ax.hlines(y, min(r_rf3, r_free3, 1.0), max(r_rf3, r_free3, 1.0), color=col, lw=1.5, alpha=0.55)
        ax.scatter([r_rf3], [y], color=col, s=68, marker="o", edgecolor=p["fig_bg"], linewidth=0.9, zorder=6,
                   label="2-mesh Richardson RF-deg3" if idx == 0 else None)
        ax.scatter([r_free3], [y], color=col, s=56, marker="D", facecolor="none", linewidth=1.6, zorder=6,
                   label="Unconstrained FREE-deg3 (a₂ free)" if idx == 0 else None)
        ax.text(1.046, y, f"{rf3:+.5f}  ({err_pct:.2f}%)", va="center", ha="left", fontsize=7.9,
                family="monospace", color=p["fg"], fontweight="bold" if idx in (4, 6) else "normal")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows_b], fontsize=8.1)
    ax.set_xlim(0.935, 1.116)
    ax.set_ylim(-1.60, 6.65)
    ax.set_xticks([0.94, 0.96, 0.98, 1.00, 1.02, 1.04])
    ax.set_xlabel(r"Measured / Exact Ratio  ($B_4^{\mathrm{Rich}} / B_4^{\mathrm{exact}}$  on $r \in [1, 2.52]$, zero background sub.)", fontsize=9.0, labelpad=4)
    ax.legend(loc="lower center", ncol=2, fontsize=7.2, frameon=True, facecolor=p["badge_bg"], edgecolor=p["badge_edge"], labelcolor=p["fg"])

    au_b = d18b["audit_summary"]
    min_snr_k = au_b["min_flat_null_snr"] / 1000.0
    max_snr_k = max(v["flat_null_snr"] for v in d18b["spin_sectors"].values()) / 1000.0
    add_badge(
        ax,
        f"All 5 spins RF3 ≤ {au_b['max_spin_RF_deg3_err_pct']:.2f}%\n"
        f"SM+Grav FREE3: {au_b['sm_plus_gravity_FREE_deg3_err_pct']:.2f}%\n"
        f"Flat SNR: {min_snr_k:.1f}k–{max_snr_k:.0f}k:1\n"
        f"Shell C² r ≥ {au_b['min_shell_weyl_pearson_r']:.5f}",
        0.015, 0.63, p, fontsize=7.0,
    )
    ax.set_title("(b) Exp 18B: 4D Schwarzschild Multi-Spin P₂-FEM Heat Kernel & SM+Grav c_log", fontsize=10.3, fontweight="bold", pad=8)

    # =========================================================================
    # PANEL (c): Exp 18C — 4D SU(2) BPST Instantons & 4D Overlap Index
    # =========================================================================
    ax = axes[1, 0]
    style_ax(ax, p)
    loc = d18c["zero_mode_localization_Q_plus1"]
    shells = loc["radial_shells"]
    rs = np.array([s["r"] for s in shells])
    rho_ov = np.array([s["rho_overlap_mean"] for s in shells])
    rho_th = np.array([s["rho_thooft_mean"] for s in shells])
    act_raw = np.array([s["action_density_mean"] for s in shells])
    # Normalize action density to unit probability sum across 256 sites (weighted by n_sites)
    n_sites_sh = np.array([s["n_sites"] for s in shells], dtype=float)
    act_prob = act_raw / np.sum(act_raw * n_sites_sh)

    ax.semilogy(rs, rho_ov, "-o", color=p["cyan"], lw=2.3, ms=6.8, zorder=6,
                label=r"4D Overlap zero mode $|\psi_0(r)|^2$ ($Q=+1$)")
    ax.semilogy(rs, rho_th, "--s", color=p["amber"], lw=1.9, ms=5.6, zorder=5,
                label=rf"Analytic 't Hooft $(r^2+\rho^2)^{{-3}}$ ($r={loc['pearson_vs_thooft_profile']:.4f}$)")
    ax.semilogy(rs, act_prob, ":^", color=p["emerald"], lw=1.9, ms=5.8, zorder=5,
                label=rf"4D $SU(2)$ YM action density ($r={loc['pearson_vs_ym_action_density']:.4f}$)")
    ax.axhline(1.0 / 256.0, color=p["slate"], ls="-.", lw=1.1, alpha=0.8, label="Uniform 1/256 baseline")

    ax.annotate(
        f"Core 16-site frac = {loc['core_16site_probability_frac']*100:.1f}%\n({loc['core_enrichment_factor']:.2f}× uniform)",
        xy=(rs[0], rho_ov[0]),
        xytext=(1.28, 0.036),
        fontsize=7.8, color=p["cyan"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=p["cyan"], lw=1.1),
    )
    ax.set_xlabel(r"4D Euclidean distance $r$ from BPST center ($\rho = 1.35$, $4^4$ lattice, $N_{\mathrm{dof}}=2{,}048$)", fontsize=9.1, labelpad=4)
    ax.set_ylabel(r"Mean per-site probability / normalized density", fontsize=9.3)
    ax.set_xlim(0.88, 3.15)
    ax.set_ylim(1.2e-5, 0.14)
    ax.legend(loc="lower left", fontsize=7.3, frameon=True, facecolor=p["badge_bg"], edgecolor=p["badge_edge"], labelcolor=p["fg"])

    # Inset: m0 Wilson mass topological step & plateau
    ins_c = ax.inset_axes([0.57, 0.62, 0.40, 0.34], zorder=15)
    style_ax(ins_c, p)
    ins_c.set_facecolor(p["inset_bg"])
    ins_c.patch.set_alpha(0.97)
    m0s = np.array([x["m0"] for x in d18c["m0_plateau"]])
    inds = np.array([x["ind_overlap"] for x in d18c["m0_plateau"]])
    mc = 4.0 * (1.0 - math.cos(math.pi / 4.0))
    ins_c.step(m0s, inds, where="mid", color=p["violet"], lw=2.0)
    ins_c.scatter(m0s, inds, color=p["violet"], s=28, zorder=6)
    ins_c.axvline(mc, color=p["coral"], ls="--", lw=1.1)
    ins_c.text(mc - 0.04, 0.55, f"$m_c={mc:.2f}$", ha="right", fontsize=7.0, color=p["coral"], fontweight="bold")
    ins_c.set_title(r"Wilson-mass plateau $\mathrm{Ind}(D_{\mathrm{ov}})$", fontsize=7.6, color=p["fg"], pad=2.5)
    ins_c.set_xlabel(r"Wilson mass $m_0$", fontsize=7.2, labelpad=1.5)
    ins_c.set_ylabel("Index", fontsize=7.4, labelpad=1.5)
    ins_c.set_yticks([0, 1])
    ins_c.set_ylim(-0.2, 1.28)
    ins_c.set_xlim(0.1, 1.95)
    ins_c.tick_params(labelsize=6.8)

    bpst_comm = next(s["max_nonabelian_comm_F"] for s in d18c["sectors"] if s["name"] == "BPST_SU2_Inst_Q+1")
    bc = d18c["bc_diagnostic"]
    add_badge(
        ax,
        f"5/5 sectors Q∈[-2..+2] exact\n"
        f"GW ≤ {d18c['max_gw_err']:.1e} | dSpec={d18c['gauge_invariance_audit']['max_delta_lowest6_sq_evals']:.1e}\n"
        f"||[F,F]||={bpst_comm:.3f} (BPST) vs 0 (Q=0,±2)\n"
        f"Anti-P BC gap: {bc['periodic_Q1_gap']:.1e}→{bc['anti_periodic_Q1_gap']:.2f}",
        0.02, 0.45, p, fontsize=6.9,
    )
    ax.set_title("(c) Exp 18C: 4D Non-Abelian SU(2) BPST Instantons & 4D Overlap Index", fontsize=10.3, fontweight="bold", pad=8)

    # =========================================================================
    # PANEL (d): Exp 18D — Exact 4D Kerr Teukolsky & Sasaki-Nakamura Spin-2
    # =========================================================================
    ax = axes[1, 1]
    style_ax(ax, p)
    scans = d18d["sasaki_nakamura_scattering"]
    curve_specs = [
        ("Kerr_chi0.9999_m+2", r"$\chi=0.9999, m=+2$ (+124.5%)", p["coral"],   "-o", 2.3),
        ("Kerr_chi0.99_m+2",   r"$\chi=0.99, m=+2$ (+55.5%)",     p["amber"],   "-s", 2.1),
        ("Kerr_chi0.90_m+2",   r"$\chi=0.90, m=+2$ (+5.97%)",     p["cyan"],    "-^", 1.9),
        ("Kerr_chi0.70_m+2",   r"$\chi=0.70, m=+2$ (+0.27%)",     p["emerald"], "-d", 1.6),
        ("Schw_chi0.00_m+2",   r"$\chi=0.00$ Schw null ($Z\leq 0$)", p["slate"], "--x", 1.4),
        ("Kerr_chi0.99_m-2",   r"$\chi=0.99, m=-2$ null ($Z\leq 0$)", p["violet"], ":v", 1.5),
    ]
    ax.axhline(0.0, color=p["fg"], ls="-", lw=0.9, alpha=0.55)
    ax.axhline(138.0, color=p["coral"], ls=":", lw=1.2, alpha=0.8)
    ax.text(0.145, 141.5, "Teukolsky–Press extremal limit (+138%)", fontsize=7.6, color=p["coral"], ha="left")

    for key, lbl, col, fmt, lw in curve_specs:
        pts = scans[key]
        ws = np.array([pt["omega"] for pt in pts])
        zs = np.array([pt["superradiance_Z_pct"] for pt in pts])
        # Clip deeply absorbed points at -22% for visual clarity while marking the sharp cliff
        ax.plot(ws, np.clip(zs, -22.0, 150.0), fmt, color=col, lw=lw, ms=4.8, label=lbl, zorder=5)

    ax.set_xlabel(r"Gravitational-wave frequency $M\omega$  ($s=-2, \ell=2$)", fontsize=9.3, labelpad=4)
    ax.set_ylabel(r"Superradiant amplification $Z = (|R|^2 - 1)\times 100\%$", fontsize=9.2)
    ax.set_xlim(0.12, 1.03)
    ax.set_ylim(-26.0, 156.0)
    ax.legend(loc="lower left", bbox_to_anchor=(0.015, 0.14), fontsize=7.1,
              frameon=True, facecolor=p["badge_bg"], edgecolor=p["badge_edge"], labelcolor=p["fg"])

    # Inset: Complex Leaver Kerr QNM trajectories (l=2, n=0, m=+2, 0, -2)
    ins_d = ax.inset_axes([0.11, 0.50, 0.42, 0.36], zorder=15)
    style_ax(ins_d, p)
    ins_d.set_facecolor(p["inset_bg"])
    ins_d.patch.set_alpha(0.97)
    qnm = d18d["qnm_branches_l2_n0"]
    for br, col, lbl in [("m=+2", p["coral"], "m=+2"), ("m=+0", p["cyan"], "m=0"), ("m=-2", p["violet"], "m=-2")]:
        rows = qnm[br]
        re = [r["Re_Mw"] for r in rows]
        im = [r["Im_Mw"] for r in rows]
        ins_d.plot(re, im, "-o", color=col, lw=1.6, ms=3.0, label=lbl)
    ins_d.scatter([qnm["m=+2"][0]["Re_Mw"]], [qnm["m=+2"][0]["Im_Mw"]], color=p["amber"], s=36, zorder=8)
    ins_d.text(0.375, -0.098, "χ=0", fontsize=6.6, color=p["amber"], ha="center")
    ins_d.text(0.86, -0.042, "χ=.99", fontsize=6.6, color=p["coral"], ha="center")
    ins_d.set_title(r"Exact Leaver QNMs $\ell=2, n=0$ ($\chi: 0\to 0.99$)", fontsize=7.2, color=p["fg"], pad=2.5)
    ins_d.set_xlabel(r"$\mathrm{Re}(M\omega)$", fontsize=7.0, labelpad=1.0)
    ins_d.set_ylabel(r"$\mathrm{Im}(M\omega)$", fontsize=7.0, labelpad=1.0)
    ins_d.set_xlim(0.25, 0.93)
    ins_d.set_ylim(-0.106, -0.020)
    ins_d.tick_params(labelsize=6.5)
    ins_d.legend(loc="lower right", fontsize=6.4, frameon=True, facecolor=p["badge_bg"], edgecolor=p["badge_edge"], labelcolor=p["fg"])

    p6a_diff = d18d["phase6a_retraction_closure"]["exact_static_teukolsky_spin_invariance"]["max_diff_across_all_spins"]
    add_badge(
        ax,
        f"BCS QNM err={d18d['max_bcs_rel_err']:.2e}\n"
        f"Flux |R|²+T=1 err ≤ {d18d['max_flux_conservation_err']:.1e}\n"
        f"a=0 RW err={d18d['a0_regge_wheeler_identity_err']:.1e}\n"
        f"Ph6A static Teuk spin-inv={p6a_diff:.1e}",
        0.555, 0.88, p, fontsize=6.8,
    )
    ax.set_title("(d) Exp 18D: Exact 4D Kerr Teukolsky & Sasaki–Nakamura Spin-2 Audit", fontsize=10.3, fontweight="bold", pad=8)

    fig.savefig(out_path, dpi=220, facecolor=p["fig_bg"])
    plt.close(fig)


def main():
    data_dir = pathlib.Path(sys.argv[1]) if len(sys.argv) >= 2 else pathlib.Path(".")
    dark_copy = pathlib.Path(sys.argv[2]) if len(sys.argv) >= 3 else None

    d18a = json.loads((data_dir / "exp18a_true_4d_pachner_results.json").read_text())
    d18b = json.loads((data_dir / "exp18b_multispin_results.json").read_text())
    d18c = json.loads((data_dir / "exp18c_bpst_4d_overlap_results.json").read_text())
    d18d = json.loads((data_dir / "exp18d_kerr_teukolsky_results.json").read_text())

    # Hard verification gates across all 4 modules
    sa = d18a["self_audit"]
    gates = {
        "18A_reversibility_300_of_300": (sa["rev15_ok"] == 100 and sa["rev24_ok"] == 100 and sa["rev33_ok"] == 100),
        "18A_local_global_dS_lt_1e12": (sa["max_local_dS_err"] < 1e-12),
        "18A_all_chi4_exact_and_0_bad_tets": (sa["all_chi4_ok"] and sa["bad_tets_total"] == 0),
        "18A_2state_symmetry_boltzmann_lt_1pct": (sa["sym_boltz_rel_err"] < 0.01),
        "18B_all_5_spins_RF3_lt_1pct": bool(d18b["audit_summary"]["all_spins_sub_1pct_RF3"]),
        "18B_sm_plus_gravity_RF3_lt_1pct": (d18b["audit_summary"]["sm_plus_gravity_RF_deg3_err_pct"] < 1.0),
        "18B_sm_plus_gravity_FREE3_lt_1pct": (d18b["audit_summary"]["sm_plus_gravity_FREE_deg3_err_pct"] < 1.0),
        "18B_flat_null_snr_gt_1000": (d18b["audit_summary"]["min_flat_null_snr"] > 1000.0),
        "18B_shell_weyl_pearson_gt_0p9999": (d18b["audit_summary"]["min_shell_weyl_pearson_r"] > 0.9999),
        "18C_all_5_sectors_exact_index": bool(d18c["all_5_sectors_exact"]),
        "18C_gw_identity_lt_1e12": (d18c["max_gw_err"] < 1e-12),
        "18C_gauge_invariance_exact": bool(d18c["gauge_invariance_audit"]["exact_gauge_invariant"]),
        "18C_bpst_zero_mode_pearson_gt_0p97": (d18c["zero_mode_localization_Q_plus1"]["pearson_vs_thooft_profile"] > 0.97),
        "18D_a0_regge_wheeler_lt_1e15": (d18d["a0_regge_wheeler_identity_err"] < 1e-15),
        "18D_bcs_qnm_rel_err_lt_1e7": (d18d["max_bcs_rel_err"] < 1e-7),
        "18D_flux_conservation_lt_5e5": (d18d["max_flux_conservation_err"] < 5e-5),
        "18D_schw_and_counterrot_null_lt_1": (d18d["schw_max_R_sq"] <= 1.0 and d18d["counter_rot_max_R_sq"] <= 1.0),
        "18D_phase6a_static_teukolsky_spin_invariant": bool(d18d["phase6a_retraction_closure"]["exact_static_teukolsky_spin_invariance"]["strictly_spin_independent"]),
    }

    n_pass = sum(gates.values())
    n_tot = len(gates)
    print(f"=== PHASE 18 TRUE-4D CORE AUDIT GATES: {n_pass}/{n_tot} PASSED ===")
    for k, v in gates.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    assert n_pass == n_tot, "One or more Phase 18 audit gates FAILED!"

    summary = {
        "phase": "Phase 18 (v17.0.0 True-4D Core Edition)",
        "gates_passed": n_pass,
        "gates_total": n_tot,
        "all_gates_passed": True,
        "gates": gates,
        "highlights": {
            "18A_max_local_dS_err": sa["max_local_dS_err"],
            "18A_2state_boltz_err_pct": round(sa["sym_boltz_rel_err"] * 100.0, 3),
            "18A_chi_N0_peak": max(r["chi_N0"] for r in d18a["runs"]),
            "18A_dS_crumpled_N6400": next(r["dS_sig100"] for r in d18a["runs"] if r["label"] == "FSS_Crumpled_N6400"),
            "18A_dS_bp_N6400": next(r["dS_sig100"] for r in d18a["runs"] if r["label"] == "FSS_BP_N6400"),
            "18B_spin_errs_RF3_pct": {k: v["RF_deg3_err_pct"] for k, v in d18b["spin_sectors"].items()},
            "18B_sm_plus_grav_RF3": d18b["sen_clog_combinations"]["full_sm_plus_gravity"]["RF_deg3"],
            "18B_sm_plus_grav_FREE3": d18b["sen_clog_combinations"]["full_sm_plus_gravity"]["FREE_deg3"],
            "18C_max_gw_err": d18c["max_gw_err"],
            "18C_pearson_thooft": d18c["zero_mode_localization_Q_plus1"]["pearson_vs_thooft_profile"],
            "18C_pearson_action": d18c["zero_mode_localization_Q_plus1"]["pearson_vs_ym_action_density"],
            "18D_max_bcs_rel_err": d18d["max_bcs_rel_err"],
            "18D_max_flux_err": d18d["max_flux_conservation_err"],
            "18D_peak_Z_chi099_pct": d18d["peak_superradiance_chi099_pct"],
            "18D_peak_Z_chi09999_pct": d18d["peak_superradiance_chi09999_pct"],
            "18D_phase6a_spin_inv_diff": d18d["phase6a_retraction_closure"]["exact_static_teukolsky_spin_invariance"]["max_diff_across_all_spins"],
        },
    }
    (data_dir / "phase18_true4d_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    fig_dark_dir = data_dir.parent / "figures" / "dark"
    fig_print_dir = data_dir.parent / "figures" / "print"
    if fig_dark_dir.is_dir() and fig_print_dir.is_dir():
        dark_out = fig_dark_dir / "fig24_phase18_true4d_core.png"
        print_out = fig_print_dir / "fig24_phase18_true4d_core_print.png"
    else:
        dark_out = data_dir / "fig24_phase18_true4d_core.png"
        print_out = data_dir / "fig24_phase18_true4d_core_print.png"
    render_fig24(d18a, d18b, d18c, d18d, dark_out, theme="dark")
    render_fig24(d18a, d18b, d18c, d18d, print_out, theme="print")
    if dark_copy is not None:
        shutil.copy2(dark_out, dark_copy)
        print(f"Copied dark figure -> {dark_copy}")
    print(f"Rendered -> {dark_out} & {print_out}")


if __name__ == "__main__":
    main()
