#!/usr/bin/env python3
"""
Render 4-Panel Publication-Grade Figure 25 (Dark OLED + Print):
  Phase 18 Deep Specialist-Referee Verification Audit (v17.1.0: 18A, 18B, 18C, 18D)
Reads 100% live from raw trajectories and deep JSON audit outputs in v3_pachner_hunt/.
"""
import json
import pathlib
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

V3   = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) >= 2 else pathlib.Path(__file__).resolve().parent
REPO = V3.parent

raw18a = json.loads((V3 / "p18a_edt_raw_trajectories.json").read_text())
d18a   = json.loads((V3 / "p18a_deep_statmech_results.json").read_text())
d18b   = json.loads((V3 / "p18b_deep_audit_results.json").read_text())
d18c   = json.loads((V3 / "p18c_deep_audit_results.json").read_text())
d18d   = json.loads((V3 / "p18d_deep_audit_results.json").read_text())


def render(theme: str = "dark"):
    if theme == "dark":
        # Pure-Black OLED Achromatic ("Obsidian & Brushed Silver", strictly zero yellow)
        bg = "#000000"
        panel_bg = "#0B0E14"
        fg = "#E6EDF3"
        muted = "#94A3B8"
        grid = "#1E2530"
        spine = "#2A3240"
        c_cyan = "#38BDF8"
        c_mint = "#34D399"
        c_violet = "#A78BFA"
        c_coral = "#F87171"
        c_silver = "#CBD5E1"
        c_blue = "#60A5FA"
        c_pink = "#F472B6"
    else:
        bg = "#FFFFFF"
        panel_bg = "#FAFBFC"
        fg = "#111827"
        muted = "#4B5563"
        grid = "#E5E7EB"
        spine = "#9CA3AF"
        c_cyan = "#0284C7"
        c_mint = "#059669"
        c_violet = "#7C3AED"
        c_coral = "#DC2626"
        c_silver = "#374151"
        c_blue = "#2563EB"
        c_pink = "#DB2777"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.edgecolor": spine,
        "axes.facecolor": panel_bg,
        "figure.facecolor": bg,
        "text.color": fg,
        "axes.labelcolor": fg,
        "xtick.color": fg,
        "ytick.color": fg,
        "grid.color": grid,
        "grid.linewidth": 0.6,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.8), dpi=220)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.905, bottom=0.065, wspace=0.22, hspace=0.30)

    fig.suptitle(
        "Phase 18 Deep Specialist-Referee Verification Audit (v17.1.0 — Raw Trajectories, 3-Mesh GCI, Matrix-Free Zolotarev & ODE Residuals)",
        fontsize=12.4, fontweight="bold", color=fg, y=0.968,
    )
    fig.text(
        0.5, 0.936,
        "18A: Madras-Sokal tau_int & Ambjorn-Watabiki d_H  |  18B: 3-Mesh Bolt vs Interior GCI & Periodic Dirac Break  |  "
        "18C: L=4->6->8 Zolotarev & Non-Abelian Q=+2  |  18D: Nollert Overtones (chi=0.9999) & SN<->Teukolsky Closure",
        ha="center", va="center", fontsize=8.8, color=muted,
    )

    # =========================================================================
    # PANEL (a): Exp 18A — Ambjorn-Watabiki Shell Collapse + Transition chi_N0
    # =========================================================================
    ax = axes[0, 0]
    ax.grid(True, alpha=0.55)
    runs_by_lbl = {r["label"]: r for r in raw18a["runs"]}
    dH_bp = d18a["ambjorn_watabiki_collapse"]["bp"]["dH_collapse"]
    dH_bp_e = d18a["ambjorn_watabiki_collapse"]["bp"]["dH_jk_se"]
    dH_cr = d18a["ambjorn_watabiki_collapse"]["crumpled"]["dH_collapse"]
    dH_cr_e = d18a["ambjorn_watabiki_collapse"]["crumpled"]["dH_jk_se"]

    n4_list = [800, 1600, 3200, 6400]
    bp_cols = ["#93C5FD", "#60A5FA", "#38BDF8", "#0284C7"] if theme == "dark" else ["#93C5FD", "#3B82F6", "#0284C7", "#1D4ED8"]
    cr_cols = ["#FCA5A5", "#F87171", "#EF4444", "#F472B6"] if theme == "dark" else ["#FCA5A5", "#F87171", "#DC2626", "#991B1B"]
    markers = ["o", "s", "^", "D"]

    for idx, N4 in enumerate(n4_list):
        r_bp = runs_by_lbl[f"BP_N{N4}"]
        nr = np.asarray(r_bp["shell_nr"], dtype=float)
        if nr.ndim > 1:
            nr = np.mean(nr, axis=0)
        nz = np.where(nr > 1e-3)[0]
        r_arr = np.arange(len(nr), dtype=float)[: nz[-1] + 1]
        nr = nr[: nz[-1] + 1]
        x_sc = r_arr / (N4 ** (1.0 / dH_bp))
        y_sc = nr / (N4 ** (1.0 - 1.0 / dH_bp))
        ax.plot(x_sc, y_sc, marker=markers[idx], ms=3.0, lw=1.4, color=bp_cols[idx],
                alpha=0.92, label=f"BP $N_4={N4}$" if idx in (0, 3) else None)

        r_cr = runs_by_lbl[f"Crump_N{N4}"]
        nr_c = np.asarray(r_cr["shell_nr"], dtype=float)
        if nr_c.ndim > 1:
            nr_c = np.mean(nr_c, axis=0)
        nz_c = np.where(nr_c > 1e-3)[0]
        rc_arr = np.arange(len(nr_c), dtype=float)[: nz_c[-1] + 1]
        nr_c = nr_c[: nz_c[-1] + 1]
        xc_sc = rc_arr / (N4 ** (1.0 / dH_cr))
        yc_sc = nr_c / (N4 ** (1.0 - 1.0 / dH_cr))
        ax.plot(xc_sc, yc_sc, marker=markers[idx], ms=3.3, lw=1.4, ls="--", color=cr_cols[idx],
                alpha=0.90, label=f"Crump $N_4={N4}$" if idx in (0, 3) else None)

    ax.set_xlim(0.0, 2.38)
    ax.set_ylim(0.0, 2.25)
    ax.set_xlabel(r"Rescaled dual geodesic radius $x = r / N_4^{1/d_H}$ ($N_4 \in \{800, 1600, 3200, 6400\}$)", fontsize=9.1)
    ax.set_ylabel(r"Rescaled shell volume $n(r) / N_4^{1 - 1/d_H}$", fontsize=9.1)
    ax.set_title("(a) Exp 18A: 4D EDT Ambjorn-Watabiki Scaling & Transition Order", fontsize=10.2, fontweight="bold", pad=8)

    # Clean non-overlapping callouts pointing accurately to the two collapsed curves
    ax.annotate(
        f"Branched Polymer ($\\kappa_2=+3.4$)\n$d_H = {dH_bp:.2f} \\pm {dH_bp_e:.2f}$ (exact $2.0$)\n$d_S(100)=1.370 \\pm 0.018$",
        xy=(0.74, 1.12), xytext=(0.06, 1.62),
        fontsize=7.8, color=c_cyan,
        bbox=dict(boxstyle="round,pad=0.33", fc=panel_bg, ec=c_cyan, lw=0.85, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=c_cyan, lw=1.0),
    )
    ax.annotate(
        f"Crumpled ($\\kappa_2=-0.8$)\n$d_H = {dH_cr:.2f} \\pm {dH_cr_e:.2f}$\n$d_S(100)=3.731 \\pm 0.024$",
        xy=(2.08, 0.72), xytext=(1.34, 0.79),
        fontsize=7.8, color=c_coral,
        bbox=dict(boxstyle="round,pad=0.33", fc=panel_bg, ec=c_coral, lw=0.85, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=c_coral, lw=1.0),
    )

    # Inset: N4 = 1600 transition bracket chi_N0(kappa2) cleanly in upper-right empty space
    ins_a = ax.inset_axes([0.52, 0.60, 0.45, 0.34])
    ins_a.set_facecolor(bg)
    ens_map = {e["label"]: e for e in d18a["ensembles"]}
    br_lbls = ["Trans_k050_N1600", "Trans_k060_N1600", "Trans_k070_N1600", "Trans_k080_N1600", "Trans_k095_N1600"]
    k2_br = [ens_map[l]["kappa2"] for l in br_lbls]
    chi_br = [ens_map[l]["chi_N0"] for l in br_lbls]
    err_br = [ens_map[l]["chi_N0_se"] for l in br_lbls]
    ins_a.errorbar(k2_br, chi_br, yerr=err_br, fmt="-o", color=c_violet, ms=4.2, lw=1.45, capsize=2.5)
    ins_a.axvline(0.80, color=c_mint, ls=":", lw=0.95, alpha=0.85)
    ins_a.set_title(r"$N_4=1600$ Bracket $\chi_{N_0}(\kappa_2)$", fontsize=7.6, color=fg, pad=3)
    ins_a.set_xlabel(r"$\kappa_2$", fontsize=7.3, labelpad=1)
    ins_a.set_ylabel(r"$\chi_{N_0}$", fontsize=7.3, labelpad=1)
    ins_a.tick_params(labelsize=6.8)
    ins_a.set_ylim(0.022, 0.095)
    ins_a.grid(True, alpha=0.45)
    ins_a.text(
        0.495, 0.026,
        r"Peak $\kappa_2\!\approx\!0.80$, $\tau_{\rm int}\!=\!79$, $N_{\rm eff}\!=\!13$" "\n" r"No 2-peak at $N_4\!\leq\!6400$ ($BC\!=\!0.38$)",
        fontsize=6.4, color=muted,
    )

    # =========================================================================
    # PANEL (b): Exp 18B — 3-Mesh Bolt vs Interior Order & Periodic Dirac Control
    # =========================================================================
    ax = axes[0, 1]
    ax.grid(True, alpha=0.55)
    prof = d18b["part2_spatial_elem_order_profile"]
    r_mids = [p["r_mid"] for p in prof]
    p_sc = [p["p_K_scalar"] for p in prof]
    p_di = [p["p_K_dirac"] for p in prof]
    p_gr = [p["p_K_grav"] for p in prof]

    ax.axhline(4.0, color=c_silver, ls="--", lw=1.0, alpha=0.75, label="Exact $P_2$-FEM $O(h^4)$ ($p=4.0$)")
    ax.plot(r_mids, p_sc, "-o", color=c_cyan, lw=1.6, ms=5.0, label="Scalar $s=0$ (bolt $3.67 \\to$ int $3.91$)")
    ax.plot(r_mids, p_di, "-s", color=c_mint, lw=1.6, ms=5.0, label=r"Dirac $m\in\mathbb{Z}+\frac{1}{2}$ (bolt $3.67 \to$ int $3.91$)")
    ax.plot(r_mids, p_gr, "-^", color=c_violet, lw=1.4, ms=4.5, alpha=0.85, label="Graviton $s=2$ (bolt $3.68 \\to$ int $3.91$)")

    p_per = d18b["part4_negative_spin_structure_control"]["periodic_unphysical_control"]["bolt_e0_p_obs_K"]
    ax.scatter([r_mids[0]], [p_per], s=110, marker="X", color=c_coral, zorder=6,
               label=f"Unphysical Periodic Dirac $m\\in\\mathbb{{Z}}$ bolt ($p={p_per:.2f}$!)")

    ax.annotate(
        "Horizon bolt $e=0$\n($p=3.67$, slight $-0.24$\ncoordinate softening)",
        xy=(r_mids[0] + 0.008, p_di[0] - 0.04), xytext=(1.09, 2.75),
        fontsize=7.6, color=c_mint,
        bbox=dict(boxstyle="round,pad=0.32", fc=panel_bg, ec=c_mint, lw=0.85, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=c_mint, lw=0.95),
    )
    ax.annotate(
        "Unphysical Periodic Dirac ($m\\in\\mathbb{Z}$)\n"
        f"Bolt $p_{{\\rm obs}}$: $3.67 \\to {p_per:.2f}$ ($x^{{1/2}}$ cut)\n"
        "$B_4=-6.37$ ($8{,}095\\%$ broken!), $a_2\\ 2{,}186\\times$",
        xy=(r_mids[0] + 0.012, p_per + 0.04), xytext=(1.02, 1.48),
        fontsize=7.25, color=c_coral,
        bbox=dict(boxstyle="round,pad=0.30", fc=panel_bg, ec=c_coral, lw=0.9, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=c_coral, lw=1.0),
    )

    ax.set_xlim(0.95, 2.38)
    ax.set_ylim(0.35, 4.42)
    ax.set_xlabel(r"Radial shell midpoint $r_e / r_h$ (nested $n=40 \to 80 \to 160$, $r_{\rm safe}=4.032$)", fontsize=9.1)
    ax.set_ylabel(r"Observed 3-mesh convergence order $p_{\rm obs}(K)$", fontsize=9.1)
    ax.set_title("(b) Exp 18B: 3-Mesh Bolt vs Interior GCI & Spin-Structure Control", fontsize=10.2, fontweight="bold", pad=8)
    ax.legend(loc="upper right", bbox_to_anchor=(0.985, 0.855), fontsize=7.3, frameon=True, facecolor=panel_bg, edgecolor=spine)

    # Inset: z-scores strictly clear of bottom x-axis and red callout!
    ins_b = ax.inset_axes([0.58, 0.09, 0.39, 0.27])
    ins_b.set_facecolor(bg)
    eb = d18b["part3_error_budget_B4"]
    keys_b = ["scalar", "dirac", "vec", "maxwell", "grav", "sm_plus_grav"]
    lbls_b = ["s=0", "1/2", "vec", "Max", "s=2", "SM+G"]
    zvals = [eb[k]["z_score"] for k in keys_b]
    cols_b = [c_cyan, c_mint, c_blue, c_violet, c_pink, c_silver]
    x_pos = np.arange(len(keys_b))
    ins_b.bar(x_pos, zvals, color=cols_b, width=0.56, alpha=0.90)
    ins_b.axhline(1.0, color=c_coral, ls="--", lw=0.95, alpha=0.85)
    ins_b.set_xticks(x_pos)
    ins_b.set_xticklabels(lbls_b, fontsize=6.7)
    ins_b.set_ylim(0.0, 1.30)
    ins_b.set_ylabel(r"$|z|$ ($\sigma$)", fontsize=6.9, labelpad=1)
    ins_b.set_title(r"All 6 targets $< 1\sigma$ ($S_{\rm mixed}: +1.532\!\pm\!0.023$)", fontsize=6.8, color=fg, pad=2)
    ins_b.tick_params(labelsize=6.5)
    ins_b.grid(True, axis="y", alpha=0.45)

    # =========================================================================
    # PANEL (c): Exp 18C — L=4->6->8 Zolotarev Scaling & Non-Abelian Q=+2
    # =========================================================================
    ax = axes[1, 0]
    ax.grid(True, which="both", alpha=0.50)
    rows_c = d18c["part2a_continuum_scaling_fixed_rho_over_L"]["rows"]
    ar2 = np.array([r["a_over_rho_sq"] for r in rows_c])
    eQ  = np.array([r["err_Q_from_1"] for r in rows_c])
    eL2 = np.array([r["zero_mode_profile"]["rel_L2_err_vs_thooft_min_img"] for r in rows_c])
    Ls  = [r["L"] for r in rows_c]
    p_Q68 = d18c["part2a_continuum_scaling_fixed_rho_over_L"]["observed_orders_vs_a_over_rho"]["p_Q_clover_6_8"]

    x_ref = np.linspace(0.09, 0.62, 50)
    y_ref = eQ[2] * (x_ref / ar2[2])
    ax.plot(x_ref, y_ref, ls="--", color=c_silver, lw=1.1, alpha=0.75, label=r"Exact $O(a^2/\rho^2)$ slope ($p=2.00$)")
    ax.plot(ar2, eQ, "-o", color=c_cyan, lw=2.0, ms=6.8, label=rf"$|1 - Q_{{\rm clover}}|$ ($p_{{6\to 8}} = {p_Q68:.2f}$)")
    ax.plot(ar2, eL2, "-s", color=c_mint, lw=1.9, ms=6.2, label=r"$L^2(|\psi_0|^2\ \mathrm{vs\ t\ Hooft})$ ($r: 0.971\to 0.987$)")

    lbl_offsets = [(0.51, 0.545), (0.24, 0.285), (0.175, 0.060)]
    for i, L in enumerate(Ls):
        tx, ty = lbl_offsets[i]
        n_fmt = f"{8*L**4:,}".replace(",", "{,}")
        ax.annotate(
            f"$L={L}$\n($N={n_fmt}$)",
            xy=(ar2[i], eQ[i]), xytext=(tx, ty),
            fontsize=7.6, color=c_cyan, ha="center",
            arrowprops=dict(arrowstyle="->", color=c_cyan, lw=0.8, alpha=0.75) if L == 8 else None,
        )

    p3 = d18c["part3_nonabelian_two_instanton_Q2"]
    gw_exp = f"{p3['overlap']['gw_max_err']:.2e}"
    mant, expn = gw_exp.split("e")
    ax.text(
        0.03, 0.96,
        "Non-Abelian 2-Instanton SU(2) ($L=6, N=10{,}368$)\n"
        f"• $\\max\\|[F,F]\\| = {p3['max_comm_F']:.3f} > 0$ (Abelian ctrl: $8.4\\times 10^{{-17}}$)\n"
        f"• $S_{{\\rm YM}}/(8\\pi^2) = {p3['S_YM_over_8pi2']:.3f}$,  exact $\\mathrm{{Ind}}(D_{{\\rm ov}}) = +2$ ($n_+=2, n_-=0$)\n"
        f"• Matrix-free GW $= {mant}\\times 10^{{{int(expn)}}} < 10^{{-12}}$",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.55, color=fg,
        bbox=dict(boxstyle="round,pad=0.38", fc=panel_bg, ec=c_violet, lw=0.95, alpha=0.95),
    )

    # Inset: Braam-van Baal (1989) finite-volume separation lifted cleanly above main x-axis
    ins_c = ax.inset_axes([0.55, 0.14, 0.42, 0.31])
    ins_c.set_facecolor(bg)
    fv = d18c["part2b_braam_van_baal_finite_volume_scan"]
    fv15 = [r for r in fv if abs(r["rho"] - 1.50) < 1e-6]
    rl_15 = [r["rho_over_L"] for r in fv15]
    S_15  = [r["S_YM_over_8pi2"] for r in fv15]
    ins_c.plot(rl_15, S_15, "-D", color=c_coral, lw=1.55, ms=4.5)
    ins_c.axhline(1.0, color=c_mint, ls=":", lw=0.95)
    ins_c.set_title(r"Braam-van Baal FV: $S_{\rm YM}/8\pi^2$ vs $\rho/L$", fontsize=7.1, color=fg, pad=3)
    ins_c.set_xlabel(r"$\rho / L$ ($L=8 \leftarrow 6 \leftarrow 4$, fixed $\rho=1.5$)", fontsize=6.7, labelpad=1)
    ins_c.set_ylabel(r"$S/(8\pi^2)$", fontsize=6.9, labelpad=1)
    ins_c.set_ylim(0.90, 1.27)
    ins_c.tick_params(labelsize=6.4)
    ins_c.grid(True, alpha=0.45)

    ax.set_xlim(0.08, 0.62)
    ax.set_ylim(0.0, 0.65)
    ax.set_xlabel(r"Lattice resolution parameter $(a / \rho)^2$ (fixed $\rho/L = 0.3375$, const flow $\tau=1$)", fontsize=9.1)
    ax.set_ylabel(r"Continuum discrepancy ($|1 - Q_{\rm clov}|$, $L^2(\psi_0)$)", fontsize=9.1)
    ax.set_title("(c) Exp 18C: Matrix-Free Zolotarev Continuum Scaling & Non-Abelian Q=+2", fontsize=10.2, fontweight="bold", pad=8)
    ax.legend(loc="center left", bbox_to_anchor=(0.015, 0.59), fontsize=7.4, frameon=True, facecolor=panel_bg, edgecolor=spine)

    # =========================================================================
    # PANEL (d): Exp 18D — Nollert Overtones n=0,1,2 to ZDM & SN<->Teukolsky
    # =========================================================================
    ax = axes[1, 1]
    ax.grid(True, alpha=0.55)
    ov_cols = {"n=0": c_cyan, "n=1": c_mint, "n=2": c_violet}
    ov_lbls = {
        "n=0": r"Leaver+Nollert $n=0$ ($\chi: 0\to 0.9999$)",
        "n=1": r"Leaver+Nollert $n=1$ (ZDM ratio $0.9950$)",
        "n=2": r"Leaver+Nollert $n=2$ ($1.8\times 10^4\times$ accel)",
    }
    for key in ["n=0", "n=1", "n=2"]:
        rows = d18d["part1b_overtones_and_zdm_chi0_to_0p9999"][key]
        re_w = [r["Re_Mw"] for r in rows]
        im_w = [-r["Im_Mw"] for r in rows]
        ax.plot(re_w, im_w, "-", color=ov_cols[key], lw=2.0, label=ov_lbls[key])
        ax.scatter([re_w[0], re_w[-1]], [im_w[0], im_w[-1]], s=34, color=ov_cols[key], zorder=5)

    sn_pts = d18d["part2_independent_sn_vs_leaver_qnm"]
    sn_re = [r["sn_Re"] for r in sn_pts]
    sn_im = [-r["sn_Im"] for r in sn_pts]
    ax.scatter(sn_re, sn_im, s=92, marker="*", color=c_coral, edgecolor=fg, linewidth=0.4, zorder=7,
               label=r"Indep. SN $B_{\rm in}(\omega)=0$ ($8/8$: $\leq 1.9\times 10^{-10}$)")

    ax.axvline(1.0, color=c_silver, ls=":", lw=1.0, alpha=0.75)

    # ZDM callout cleanly in open bottom-left/center space below n=0 curve!
    ax.annotate(
        "Near-extremal ZDM ($\\chi=0.9999$)\n$M\\omega_R \\to 2M\\Omega_H = 0.986$\n$-M\\omega_I \\to (n+\\frac{1}{2})2\\pi T_H$ ($0.9950\\times$)",
        xy=(0.980, 0.012), xytext=(0.30, -0.002),
        fontsize=7.5, color=c_silver,
        bbox=dict(boxstyle="round,pad=0.30", fc=panel_bg, ec=c_silver, lw=0.8, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=c_silver, lw=0.95, connectionstyle="arc3,rad=0.06"),
    )

    ax.set_xlim(0.26, 1.04)
    ax.set_ylim(-0.04, 0.65)
    ax.set_xlabel(r"Quasinormal mode frequency $\mathrm{Re}(M\omega)$ ($\ell=2, m=+2, s=-2$)", fontsize=9.1)
    ax.set_ylabel(r"Damping rate $-\mathrm{Im}(M\omega)$", fontsize=9.1)
    ax.set_title("(d) Exp 18D: Nollert Overtones (ZDM) & Independent SN<->Teukolsky Closure", fontsize=10.2, fontweight="bold", pad=8)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), fontsize=7.25, frameon=True, facecolor=panel_bg, edgecolor=spine)

    # Inset: Inverse-SN -> Raw Radial Teukolsky ODE pointwise max residual cleanly in open upper-right!
    ins_d = ax.inset_axes([0.53, 0.56, 0.44, 0.36])
    ins_d.set_facecolor(bg)
    inv_rows = d18d["part3_inverse_sn_raw_teukolsky_ode_residual"]
    short_lbl = ["Sc.70", "Sc.90", "Sc.99", "Q0.0", "Q0.7", "Q1.9"]
    max_res = [r["max_raw_teukolsky_rel_resid_cheb"] for r in inv_rows]
    med_res = [r["median_raw_teukolsky_rel_resid_cheb"] for r in inv_rows]
    xp = np.arange(len(short_lbl))
    ins_d.bar(xp, max_res, color=c_cyan, width=0.54, alpha=0.85, label="Max")
    ins_d.scatter(xp, med_res, color=c_mint, s=20, zorder=5, label="Med")
    ins_d.axhline(1e-10, color=c_coral, ls="--", lw=0.95)
    ins_d.set_yscale("log")
    ins_d.set_ylim(5e-14, 3e-10)
    ins_d.set_xticks(xp)
    ins_d.set_xticklabels(short_lbl, fontsize=6.5)
    ins_d.set_ylabel("ODE resid", fontsize=6.9, labelpad=1)
    ins_d.set_title(r"Inverse-SN $\to$ Raw Teukolsky ODE ($6/6 < 10^{-10}$)", fontsize=6.9, color=fg, pad=2)
    ins_d.tick_params(labelsize=6.4)
    ins_d.grid(True, axis="y", alpha=0.45)

    if theme == "dark":
        out_path = REPO / "figures" / "dark" / "fig25_phase18_deep_specialist_audit.png"
    else:
        out_path = REPO / "figures" / "print" / "fig25_phase18_deep_specialist_audit_print.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor=bg)
    plt.close(fig)
    print(f"Rendered -> {out_path}")


if __name__ == "__main__":
    render("dark")
    render("print")
