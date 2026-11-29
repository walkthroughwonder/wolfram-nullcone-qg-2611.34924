#!/usr/bin/env python3
"""
Phase 14C & 14D: Simplicial-Seeded Wetterich Functional RG (Einstein-Hilbert & R+R^2)
                 Asymptotic Safety Fixed Point + 4-Way UV Dimensional-Reduction Synthesis

Reads live Phase-14A/14B lattice results (exp14ab_lattice_rg_results.json) and prior
verified Phase-6D, Phase-9A/9D, and Phase-11B simplicial results, computes:
  - Exp. 14C-1: Exact 4D Type-I Litim Einstein-Hilbert Wetterich FRG (harmonic gauge)
                for Continuum vs. live Phase-11B simplicial S^4 heat-kernel seeds.
  - Exp. 14C-2: Exact global (g, lambda) RG phase portrait: Type Ia (AdS), Type IIa
                (asymptotically flat GR separatrix), and Type IIIa (de Sitter), plus
                quantitative comparison of IR g(k) ~ k^2 against live L=20 Wilsonian
                ball blocking (Exp. 14B).
  - Exp. 14C-3: Exact 3-coupling R + R^2 Wetterich FRG on S^4 (Landau-DeWitt gauge,
                Codello-Percacci-Rahmede 2008/2009) for Continuum vs. live Phase-11B
                simplicial S^4 (B_0, B_2, B_4) heat-kernel seeds -> 3 UV-attractive
                relevant directions (theta_{1,2}, theta_3).
  - Exp. 14D:   4-way UV dimensional-reduction synthesis aligning FRG d_S(k) = 4/(1 - eta_N/2),
                live foliated CDT 1 + d_S^(3D) (Phase 14B L=20 & Phase 9A L=46 + crumpled control),
                live 3-decade Alexandrov Myrheim-Meyer d_MM (Phase 9D), and Chandrasekaran
                null-cone corner Weyl-Nyquist UV scaling (Phase 6D).

Writes exp14cd_frg_synthesis_results.json in the same directory (or argv[1]).
"""
import json
import math
import os
import sys
import time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, fsolve


# =============================================================================
# 14C-1 & 14C-2: Exact 4D Type-I Litim Einstein-Hilbert Wetterich FRG (alpha=1)
# (Reuter 1998; Litim 2004 PRL 92, 201301; Codello-Percacci-Rahmede 2009)
# =============================================================================
def phi_litim(n, p, w):
    return 1.0 / (math.gamma(n + 1) * (1.0 + w) ** p)


def tphi_litim(n, p, w):
    return 1.0 / (math.gamma(n + 2) * (1.0 + w) ** p)


def eh_eta_and_betas(g, lam, r0=1.0, r2=1.0):
    """Exact 4D Type-I Litim EH anomalous dimension and beta functions.
    r0 scales the b_0 vacuum/DOF trace; r2 scales the b_2 curvature trace."""
    w = -2.0 * lam
    B1 = (r2 / (3.0 * np.pi)) * (
        5.0 * phi_litim(1, 1, w)
        - 18.0 * phi_litim(2, 2, w)
        - 4.0 * phi_litim(1, 1, 0.0)
        - 6.0 * phi_litim(2, 2, 0.0)
    )
    B2 = (r2 / (6.0 * np.pi)) * (
        -5.0 * tphi_litim(1, 1, w) + 18.0 * tphi_litim(2, 2, w)
    )
    eta = (g * B1) / (1.0 - g * B2)
    bg = (2.0 + eta) * g
    bl = (eta - 2.0) * lam + (r0 * g / (2.0 * np.pi)) * (
        10.0 * phi_litim(2, 1, w)
        - 8.0 * phi_litim(2, 1, 0.0)
        - 5.0 * eta * tphi_litim(2, 1, w)
    )
    return float(eta), float(bg), float(bl)


def solve_eh_ngfp(r0=1.0, r2=1.0):
    fp = fsolve(
        lambda y: eh_eta_and_betas(y[0], y[1], r0, r2)[1:], [0.70, 0.19], xtol=1e-12
    )
    eta_s, bg_s, bl_s = eh_eta_and_betas(fp[0], fp[1], r0, r2)
    res = float(np.hypot(bg_s, bl_s))
    eps = 1e-7
    J = np.zeros((2, 2))
    for j in range(2):
        dy = np.zeros(2)
        dy[j] = eps
        _, bg_p, bl_p = eh_eta_and_betas(fp[0] + dy[0], fp[1] + dy[1], r0, r2)
        _, bg_m, bl_m = eh_eta_and_betas(fp[0] - dy[0], fp[1] - dy[1], r0, r2)
        J[:, j] = [(bg_p - bg_m) / (2 * eps), (bl_p - bl_m) / (2 * eps)]
    eigs = -np.linalg.eigvals(J)
    # Sort so positive imaginary part is first
    eigs = sorted(eigs, key=lambda z: -z.imag)
    return {
        "r0": r0,
        "r2": r2,
        "g_star": float(fp[0]),
        "lam_star": float(fp[1]),
        "g_lam_star": float(fp[0] * fp[1]),
        "eta_N_star": float(eta_s),
        "theta_re": float(eigs[0].real),
        "theta_im": float(abs(eigs[0].imag)),
        "residual": res,
        "J": J.tolist(),
    }


def integrate_eh_trajectories(fp_dict):
    """Integrate the exact Type IIa asymptotically flat GR separatrix directly along
    the GFP (0, 0) UV-unstable manifold (g_0, g_0/(8*pi)) forward in RG time t = ln(k/k_0)
    into the UV NGFP (g*, lam*), plus a clean family of Type Ia (AdS) and Type IIIa (dS)
    trajectories integrated both UV-ward and IR-ward."""
    gs, ls = fp_dict["g_star"], fp_dict["lam_star"]

    def rhs_uv(t, y):
        g, lam = y
        if lam >= 0.495 or lam <= -5.0 or g > 3.5 or g < 0.0:
            return [0.0, 0.0]
        _, bg, bl = eh_eta_and_betas(g, lam, 1.0, 1.0)
        return [bg, bl]

    def rhs_ir(s, y):
        g, lam = y
        if lam >= 0.492 or lam <= -1.5 or g > 3.0 or g <= 1e-12:
            return [0.0, 0.0]
        _, bg, bl = eh_eta_and_betas(g, lam, 1.0, 1.0)
        return [-bg, -bl]

    def stop_ir(s, y):
        g, lam = y
        return min(0.488 - lam, lam + 1.0, 2.2 - g)

    stop_ir.terminal = True

    # 1) Exact Type IIa separatrix: start on GFP UV-unstable eigenvector (g0, g0/(8*pi))
    #    where any transverse deviation decays as e^(-2t), snapping onto the exact separatrix
    #    and spiraling directly into the UV NGFP!
    g0_init = 2.0e-5
    y0_sep = [g0_init, g0_init / (8.0 * np.pi)]
    sol_sep = solve_ivp(
        rhs_uv, [0.0, 14.0], y0_sep, rtol=1e-11, atol=1e-14, dense_output=True, max_step=0.02
    )
    t_raw = np.linspace(0.0, 12.0, 800)
    y_sep = sol_sep.sol(t_raw)
    g_sep, l_sep = y_sep[0], y_sep[1]
    eta_sep = np.array([eh_eta_and_betas(g_sep[i], l_sep[i])[0] for i in range(len(t_raw))])
    dS_frg = 4.0 / (1.0 - 0.5 * eta_sep)

    # Define crossover scale k_* where eta_N = -1.0 (midpoint of d_S = 4 -> 2 flow)
    idx_mid = int(np.argmin(np.abs(eta_sep + 1.0)))
    t_sep = t_raw - t_raw[idx_mid]  # t < 0 is IR (d_S -> 4), t > 0 is UV (d_S -> 2)
    k_ratio = np.exp(t_sep)

    # Exact IR Gaussian scaling g(k) = G_0 k^2 for deep IR (t in [-5.0, -2.5])
    ir_mask = (t_sep >= -5.0) & (t_sep <= -2.5)
    ir_slope = float(np.polyfit(t_sep[ir_mask], np.log(g_sep[ir_mask]), 1)[0])
    G0_eff = float(np.median(g_sep[ir_mask] / (k_ratio[ir_mask] ** 2)))
    G_over_G0 = g_sep / (G0_eff * (k_ratio ** 2))

    # 2) Clean family of Type Ia (AdS, lam < lam_sep) & Type IIIa (dS, lam > lam_sep) curves
    #    Seed just off the separatrix at g_seed and integrate BOTH UV-ward (into NGFP) & IR-ward!
    family = []
    seeds = [
        ("TypeIa_AdS_1", "Ia_AdS", [0.18, -0.015]),
        ("TypeIa_AdS_2", "Ia_AdS", [0.18, -0.08]),
        ("TypeIa_AdS_3", "Ia_AdS", [0.30, -0.22]),
        ("TypeIIIa_dS_1", "IIIa_dS", [0.18, +0.025]),
        ("TypeIIIa_dS_2", "IIIa_dS", [0.18, +0.09]),
        ("TypeIIIa_dS_3", "IIIa_dS", [0.30, +0.20]),
        ("Outer_AdS", "outer", [1.35, -0.28]),
        ("Outer_dS", "outer", [1.35, +0.26]),
    ]
    for name, ftype, y_seed in seeds:
        sol_u = solve_ivp(rhs_uv, [0.0, 6.0], y_seed, rtol=1e-9, atol=1e-11, max_step=0.04)
        sol_d = solve_ivp(
            rhs_ir, [0.0, 5.0], y_seed, events=stop_ir, rtol=1e-9, atol=1e-11, max_step=0.04
        )
        # Concatenate IR-to-UV (reverse sol_d then append sol_u)
        g_cat = np.concatenate([sol_d.y[0][::-1], sol_u.y[0][1:]])
        l_cat = np.concatenate([sol_d.y[1][::-1], sol_u.y[1][1:]])
        idx_sub = np.linspace(0, len(g_cat) - 1, min(180, len(g_cat)), dtype=int)
        family.append(
            {
                "name": name,
                "type": ftype,
                "g": [round(float(x), 6) for x in g_cat[idx_sub]],
                "lam": [round(float(x), 6) for x in l_cat[idx_sub]],
            }
        )

    sub = np.linspace(0, len(t_sep) - 1, 200, dtype=int)
    return {
        "ir_g_power_slope": ir_slope,
        "G0_eff": G0_eff,
        "separatrix": {
            "t_ln_k_over_kstar": [round(float(x), 5) for x in t_sep[sub]],
            "g": [round(float(x), 6) for x in g_sep[sub]],
            "lam": [round(float(x), 6) for x in l_sep[sub]],
            "eta_N": [round(float(x), 6) for x in eta_sep[sub]],
            "dS_FRG": [round(float(x), 6) for x in dS_frg[sub]],
            "G_over_G0": [round(float(x), 6) for x in G_over_G0[sub]],
        },
        "trajectories": family,
    }


# =============================================================================
# 14C-3: Exact 3-Coupling R + R^2 Wetterich FRG on S^4 (Landau-DeWitt alpha=0)
# (Codello-Percacci-Rahmede 2008 PRL 100, 131301; 2009 Ann. Phys. 324, 414)
# =============================================================================
def _p_mul(a, b):
    return np.array(
        [a[0] * b[0], a[0] * b[1] + a[1] * b[0], a[0] * b[2] + a[1] * b[1] + a[2] * b[0]]
    )


def _p_inv(d):
    i0 = 1.0 / d[0]
    u1 = d[1] * i0
    u2 = d[2] * i0
    return np.array([i0, -u1 * i0, (u1 * u1 - u2) * i0])


def _p_div(a, b):
    return _p_mul(a, _p_inv(b))


def _trace_poly(N_q2, N_q1, N_q0, D, b0, b2, b4, prefactor):
    num = (
        b0 * N_q2
        + b2 * np.array([0.0, N_q1[0], N_q1[1]])
        + b4 * np.array([0.0, 0.0, N_q0[0]])
    )
    return (prefactor / (16.0 * np.pi ** 2)) * _p_div(num, D)


def frg_r2_eval_rhs(g, dg, r_scales=(1.0, 1.0, 1.0)):
    g0, g1, g2 = g
    dg0, dg1, dg2 = dg
    r0, r2, r4 = r_scales
    phi = np.array([g0, g1, g2])
    phip = np.array([g1, 2.0 * g2, 0.0])
    phipp = np.array([2.0 * g2, 0.0, 0.0])
    dphip = np.array([dg1, 2.0 * dg2, 0.0])
    dphipp = np.array([2.0 * dg2, 0.0, 0.0])
    dt_f1 = dphip + 2.0 * phip - 2.0 * np.array([0.0, phipp[0], phipp[1]])
    dt_f2 = dphipp

    # 1) Spin-2 TT (5 DOF, exact S^4 heat kernel: b0=5, b2=-5/6, b4=-1/432)
    N_TT_q2 = -phip - dt_f1 / 6.0
    N_TT_q1 = -2.0 * phip - dt_f1 * 0.5
    N_TT_q0 = -2.0 * phip - dt_f1
    D_TT = -_p_mul(phip, np.array([1.0, -1.0 / 3.0, 0.0])) - phi
    T_TT = _trace_poly(
        N_TT_q2, N_TT_q1, N_TT_q0, D_TT, 5.0 * r0, (-5.0 / 6.0) * r2, (-1.0 / 432.0) * r4, 0.5
    )

    # 2) Physical trace scalar s (1 DOF, minus 5 l=1 conformal Killing modes)
    b4_s = (29.0 / 2160.0 - 5.0 / 24.0) * r4
    term_p = 6.0 * phip + 9.0 * _p_mul(phipp, np.array([4.0, -4.0 / 3.0, 0.0]))
    N_s_q2 = 0.5 * term_p + 0.5 * dt_f1 + 9.0 * _p_mul(dt_f2, np.array([0.25, -1.0 / 9.0, 0.0]))
    N_s_q1 = term_p + 1.5 * dt_f1 + 9.0 * _p_mul(dt_f2, np.array([2.0 / 3.0, -1.0 / 3.0, 0.0]))
    N_s_q0 = term_p + 3.0 * dt_f1 + 9.0 * _p_mul(dt_f2, np.array([1.0, -2.0 / 3.0, 0.0]))
    one_m_r3 = np.array([1.0, -1.0 / 3.0, 0.0])
    D_s = (
        9.0 * _p_mul(phipp, _p_mul(one_m_r3, one_m_r3))
        + 3.0 * _p_mul(phip, one_m_r3)
        + 2.0 * phi
        - np.array([0.0, phip[0], phip[1]])
    )
    T_s = _trace_poly(N_s_q2, N_s_q1, N_s_q0, D_s, 1.0 * r0, (1.0 / 6.0) * r2, b4_s, 0.5)

    # 3) Ghosts & York Jacobians in Landau-DeWitt gauge (minus 10 Killing & 6 conf-Killing modes)
    b4_gh1 = (-7.0 / 1440.0 - 10.0 / 24.0) * r4
    b4_gh0 = (29.0 / 2160.0 - 6.0 / 24.0) * r4
    c1 = np.array([1.0, 0.0, 0.0])
    c2 = np.array([2.0, 0.0, 0.0])
    T_gh1 = _trace_poly(
        c1, c2, c2, np.array([1.0, -0.25, 0.0]), 3.0 * r0, 0.25 * r2, b4_gh1, -0.5
    )
    T_gh0 = _trace_poly(
        c1, c2, c2, np.array([1.0, -1.0 / 3.0, 0.0]), 1.0 * r0, (1.0 / 6.0) * r2, b4_gh0, -0.5
    )
    return T_TT + T_s + T_gh1 + T_gh0


def solve_r2_ngfp(r_scales=(1.0, 1.0, 1.0)):
    def res_fn(g, dg):
        return np.array([dg[0] + 4.0 * g[0], dg[1] + 2.0 * g[1], dg[2]]) - frg_r2_eval_rhs(
            g, dg, r_scales
        )

    def beta_fn(g):
        c0 = res_fn(g, np.zeros(3))
        A = np.zeros((3, 3))
        for j in range(3):
            e = np.zeros(3)
            e[j] = 1.0
            A[:, j] = res_fn(g, e) - c0
        return -np.linalg.solve(A, c0)

    fp = fsolve(lambda x: res_fn(x, [0.0, 0.0, 0.0]), [0.0033, -0.0134, 0.0016], xtol=1e-12)
    res_norm = float(np.linalg.norm(res_fn(fp, [0.0, 0.0, 0.0])))
    g_star = float(-1.0 / (16.0 * np.pi * fp[1]))
    lam_star = float(-fp[0] / (2.0 * fp[1]))
    beta_r2_star = float(fp[2])
    eps = 1e-7
    J = np.zeros((3, 3))
    for j in range(3):
        dx = np.zeros(3)
        dx[j] = eps
        J[:, j] = (beta_fn(fp + dx) - beta_fn(fp - dx)) / (2.0 * eps)
    eigs = -np.linalg.eigvals(J)
    # Identify real vs complex-conjugate pair
    real_eigs = [float(z.real) for z in eigs if abs(z.imag) < 1e-6]
    cplx_eigs = [z for z in eigs if abs(z.imag) >= 1e-6]
    cplx_eigs.sort(key=lambda z: -z.imag)
    n_relevant = int(sum(1 for z in eigs if z.real > 0))
    return {
        "r_scales": list(r_scales),
        "g0_star": float(fp[0]),
        "g1_star": float(fp[1]),
        "g2_star": float(fp[2]),
        "g_star": g_star,
        "lam_star": lam_star,
        "g_lam_star": float(g_star * lam_star),
        "beta_R2_star": beta_r2_star,
        "theta_12_re": float(cplx_eigs[0].real),
        "theta_12_im": float(abs(cplx_eigs[0].imag)),
        "theta_3_real": float(real_eigs[0]),
        "n_uv_relevant": n_relevant,
        "residual": res_norm,
    }


def main():
    t0 = time.time()
    out_dir = sys.argv[1] if len(sys.argv) >= 2 else os.path.dirname(os.path.abspath(__file__))

    # Load live Phase-14A/14B results
    p14ab_path = os.path.join(out_dir, "exp14ab_lattice_rg_results.json")
    p14ab = json.load(open(p14ab_path))

    # Load prior verified Phase-11B, Phase-9A/9D, Phase-6D results (auto-discover relative or bundle)
    bundle_dir = os.path.normpath(
        os.path.join(out_dir, "..", "release_bundle", "v3_pachner_hunt")
    )
    if not os.path.isdir(bundle_dir):
        bundle_dir = out_dir  # portable mode inside v3_pachner_hunt/

    p11 = json.load(open(os.path.join(bundle_dir, "phase11_lichnerowicz_sen_results.json")))
    p9 = json.load(open(os.path.join(bundle_dir, "phase9_cpp_engine_results.json")))
    p6 = json.load(open(os.path.join(bundle_dir, "phase6_kerr_a4_horizon_ks_results.json")))

    # Extract exact live Phase-11B S^4 simplicial heat-kernel ratios (B_0, B_2, B_4) vs exact continuum
    t11 = p11["exp11B"]["exact_targets"]
    vp11 = p11["exp11B"]["extrapolated_fits"]["vol_pinned"]
    sh11 = p11["exp11B"]["extrapolated_fits"]["shifted4_free"]

    r_vp = (
        vp11["B0_mesh"] / t11["B0"],
        vp11["B2"] / t11["B2"],
        vp11["B4"] / t11["B4_christensen_duff"],
    )
    r_sh = (
        sh11["B0"] / t11["B0"],
        sh11["B2"] / t11["B2"],
        sh11["B4"] / t11["B4_christensen_duff"],
    )

    # --- 14C-1: 2-Coupling EH Wetterich FRG (Continuum vs Simplicial-Seeded) ---
    eh_cont = solve_eh_ngfp(1.0, 1.0)
    eh_vp = solve_eh_ngfp(r_vp[0], r_vp[1])
    eh_sh = solve_eh_ngfp(r_sh[0], r_sh[1])

    # --- 14C-2: Global (g, lam) Phase Portrait & Type-IIa Separatrix ---
    eh_flow = integrate_eh_trajectories(eh_cont)

    # Compare 14B live Wilsonian blocking IR exponent with FRG Type-IIa IR Gaussian slope (2.000)
    wb = p14ab["wilsonian_blocking_L20"]
    k_wb = np.array([x["k_scale"] for x in wb])
    g_wb = np.array([x["g_eff_raw"] for x in wb])
    wb_slope_all6 = float(np.polyfit(np.log(k_wb), np.log(g_wb), 1)[0])
    wb_slope_b1to4 = float(np.polyfit(np.log(k_wb[:4]), np.log(g_wb[:4]), 1)[0])

    # --- 14C-3: 3-Coupling R + R^2 Wetterich FRG (Continuum vs Simplicial-Seeded) ---
    r2_cont = solve_r2_ngfp((1.0, 1.0, 1.0))
    r2_vp = solve_r2_ngfp(r_vp)
    r2_sh = solve_r2_ngfp(r_sh)

    # --- 14D: 4-Way UV Dimensional-Reduction Synthesis (d_S: 2 -> 4) ---
    # Normalize all 4 scale flows onto a common logarithmic length scale log10(ell / ell_UV):
    # 1) FRG Type-IIa separatrix: t_arr runs from IR (t < 0) to UV (t > 0), so reverse for UV -> IR!
    sep = eh_flow["separatrix"]
    t_arr = np.array(sep["t_ln_k_over_kstar"])[::-1]
    frg_dS = np.array(sep["dS_FRG"])[::-1]
    frg_eta = np.array(sep["eta_N"])[::-1]
    # ell / ell_* = k_* / k = exp(-t); shift so UV transition starts near log10(ell/ell_UV) = 0
    frg_log10_ell = (-t_arr) / np.log(10.0) + 0.55

    # 2) Live Phase-14B L=20 Extended Phase C (and Phase A crumpled control) foliated CDT: 1 + d_S^(3D)(t)
    # Diffusion length ell ~ sqrt(t) -> log10(ell / ell_UV) = 0.5 * log10(t)
    pC_14b = [x for x in p14ab["phase_ds_curves"] if x["name"] == "PhaseC_Extended"][0]
    pA_14b = [x for x in p14ab["phase_ds_curves"] if x["name"] == "PhaseA_Crumpled"][0]
    cdt_14b_log10_ell = 0.5 * np.log10(np.array(pC_14b["t"], dtype=float))
    cdt_14b_dS4 = 1.0 + np.array(pC_14b["dS"], dtype=float)
    cdt_14b_crumpled_dS4 = 1.0 + np.array(pA_14b["dS"], dtype=float)

    # Live Phase-9A massive V=97,336 (L=46, T=666,882) foliated CDT: 1 + d_S^(3D)(t)
    run9a_L46 = [x for x in p9["exp9A"]["runs"] if x["L"] == 46][0]
    cdt_9a_log10_ell = 0.5 * np.log10(np.array(run9a_L46["dS_ts"], dtype=float))
    cdt_9a_dS4 = 1.0 + np.array(run9a_L46["dS_vals"], dtype=float)

    # 3) Live Phase-9D 3-decade open Alexandrov Myrheim-Meyer dimension (L=20, 288,136 events)
    # Linear scale ell ~ |I|^(1/4), normalized to first bin |I|_0 = sqrt(40*100) = 63.25
    run9d_L20 = [x for x in p9["exp9D"]["runs"] if x["L"] == 20][0]
    alex_I = [math.sqrt(b["lo"] * b["hi"]) for b in run9d_L20["bins"] if b["n"] > 0]
    alex_dMM = [b["mean"] for b in run9d_L20["bins"] if b["n"] > 0]
    alex_std = [b["std"] for b in run9d_L20["bins"] if b["n"] > 0]
    alex_log10_ell = 0.25 * np.log10(np.array(alex_I) / alex_I[0]) + 0.15

    # 4) Chandrasekaran / Phase-6D Corner Weyl-Nyquist UV regulator
    # k_max(s) = kappa * s^alpha => Weyl law in d_corner dimensions: k_max ~ N^(1/d_corner)
    # Since s ~ V_S - 2 is the corner mode count N_modes, alpha = 1/d_corner => d_corner = 1/alpha!
    weyl_alpha = float(p6["exp6D"]["weyl_slope"])
    d_corner_weyl = 1.0 / weyl_alpha
    kappa_fit = float(p6["exp6D"]["kappa_fit"])
    xi_fe_mean = float(p6["exp6D"]["xi_fe_mean"])
    xi_fe_std = float(p6["exp6D"]["xi_fe_std"])

    # Build unified results dictionary
    out = {
        "elapsed_s": round(time.time() - t0, 3),
        "simplicial_p11b_seeds": {
            "exact_targets": t11,
            "vol_pinned_ratios": {"r0": round(r_vp[0], 6), "r2": round(r_vp[1], 6), "r4": round(r_vp[2], 6)},
            "shifted4_free_ratios": {"r0": round(r_sh[0], 6), "r2": round(r_sh[1], 6), "r4": round(r_sh[2], 6)},
        },
        "exp14C_EH_Litim": {
            "continuum": eh_cont,
            "simplicial_vol_pinned": eh_vp,
            "simplicial_shifted4_free": eh_sh,
            "shifts_pct": {
                "vol_pinned_g_pct": round(100.0 * (eh_vp["g_star"] - eh_cont["g_star"]) / eh_cont["g_star"], 3),
                "vol_pinned_lam_pct": round(100.0 * (eh_vp["lam_star"] - eh_cont["lam_star"]) / eh_cont["lam_star"], 3),
                "vol_pinned_theta_re_pct": round(100.0 * (eh_vp["theta_re"] - eh_cont["theta_re"]) / eh_cont["theta_re"], 3),
                "shifted4_g_pct": round(100.0 * (eh_sh["g_star"] - eh_cont["g_star"]) / eh_cont["g_star"], 3),
                "shifted4_lam_pct": round(100.0 * (eh_sh["lam_star"] - eh_cont["lam_star"]) / eh_cont["lam_star"], 3),
                "shifted4_theta_re_pct": round(100.0 * (eh_sh["theta_re"] - eh_cont["theta_re"]) / eh_cont["theta_re"], 3),
            },
            "flow_portrait": eh_flow,
            "wilsonian_ir_comparison": {
                "frg_ir_slope": round(eh_flow["ir_g_power_slope"], 5),
                "lattice_L20_b1to4_slope": round(wb_slope_b1to4, 5),
                "lattice_L20_b1to6_slope": round(wb_slope_all6, 5),
                "canonical_4d_gr": 2.0,
            },
        },
        "exp14C_R2_Litim": {
            "continuum": r2_cont,
            "simplicial_vol_pinned": r2_vp,
            "simplicial_shifted4_free": r2_sh,
            "shifts_pct": {
                "vol_pinned_g_pct": round(100.0 * (r2_vp["g_star"] - r2_cont["g_star"]) / r2_cont["g_star"], 3),
                "vol_pinned_betaR2_pct": round(100.0 * (r2_vp["beta_R2_star"] - r2_cont["beta_R2_star"]) / r2_cont["beta_R2_star"], 3),
                "vol_pinned_theta12_re_pct": round(100.0 * (r2_vp["theta_12_re"] - r2_cont["theta_12_re"]) / r2_cont["theta_12_re"], 3),
                "vol_pinned_theta3_pct": round(100.0 * (r2_vp["theta_3_real"] - r2_cont["theta_3_real"]) / r2_cont["theta_3_real"], 3),
                "shifted4_g_pct": round(100.0 * (r2_sh["g_star"] - r2_cont["g_star"]) / r2_cont["g_star"], 3),
                "shifted4_betaR2_pct": round(100.0 * (r2_sh["beta_R2_star"] - r2_cont["beta_R2_star"]) / r2_cont["beta_R2_star"], 3),
                "shifted4_theta12_re_pct": round(100.0 * (r2_sh["theta_12_re"] - r2_cont["theta_12_re"]) / r2_cont["theta_12_re"], 3),
                "shifted4_theta3_pct": round(100.0 * (r2_sh["theta_3_real"] - r2_cont["theta_3_real"]) / r2_cont["theta_3_real"], 3),
            },
        },
        "exp14D_4way_uv_dim_reduction": {
            "frg_lauscher_reuter": {
                "dS_uv": round(float(frg_dS[0]), 5),
                "dS_ir": round(float(frg_dS[-1]), 5),
                "eta_uv": round(float(frg_eta[0]), 5),
                "eta_ir": round(float(frg_eta[-1]), 5),
                "log10_ell": [round(float(x), 4) for x in frg_log10_ell],
                "dS": [round(float(x), 5) for x in frg_dS],
                "eta_N": [round(float(x), 5) for x in frg_eta],
            },
            "cdt_14b_L20_phaseC": {
                "dS4_uv_t2": round(float(cdt_14b_dS4[0]), 4),
                "dS4_t4": round(float(cdt_14b_dS4[2]), 4),
                "dS4_ir_t40": round(float(cdt_14b_dS4[38]), 4),
                "dS4_ir_t100": round(float(cdt_14b_dS4[98]), 4),
                "log10_ell": [round(float(x), 4) for x in cdt_14b_log10_ell],
                "dS4": [round(float(x), 5) for x in cdt_14b_dS4],
            },
            "cdt_14b_L10_phaseA_crumpled": {
                "dS4_t4": round(float(cdt_14b_crumpled_dS4[2]), 4),
                "dS4_t100": round(float(cdt_14b_crumpled_dS4[98]), 4),
                "log10_ell": [round(float(x), 4) for x in cdt_14b_log10_ell],
                "dS4": [round(float(x), 5) for x in cdt_14b_crumpled_dS4],
            },
            "cdt_9a_L46_V97k": {
                "dS4_t1": round(float(cdt_9a_dS4[0]), 4),
                "dS4_t3": round(float(cdt_9a_dS4[1]), 4),
                "dS4_ir_peak": round(float(np.max(cdt_9a_dS4)), 4),
                "log10_ell": [round(float(x), 4) for x in cdt_9a_log10_ell],
                "dS4": [round(float(x), 5) for x in cdt_9a_dS4],
            },
            "alexandrov_9d_L20_288k": {
                "dMM_uv": round(float(alex_dMM[0]), 4),
                "dMM_ir": round(float(alex_dMM[-1]), 4),
                "d_inf_fit": p9["exp9D"]["l20_asymptotic_fit"]["d_inf"],
                "d_inf_se": p9["exp9D"]["l20_asymptotic_fit"]["d_inf_se"],
                "I_mid": [round(float(x), 2) for x in alex_I],
                "log10_ell": [round(float(x), 4) for x in alex_log10_ell],
                "dMM": [round(float(x), 5) for x in alex_dMM],
                "std": [round(float(x), 5) for x in alex_std],
            },
            "chandrasekaran_6d_corner_weyl": {
                "weyl_slope_alpha": round(weyl_alpha, 5),
                "d_corner_weyl_uv": round(d_corner_weyl, 4),
                "kappa_fit": round(kappa_fit, 5),
                "xi_fe_mean": round(xi_fe_mean, 5),
                "xi_fe_std": round(xi_fe_std, 5),
            },
        },
    }

    out_path = os.path.join(out_dir, "exp14cd_frg_synthesis_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"[14C-1 EH Litim] Continuum : g*={eh_cont['g_star']:.6f}, lam*={eh_cont['lam_star']:.6f}, "
          f"theta={eh_cont['theta_re']:.5f} +/- {eh_cont['theta_im']:.5f}i (res={eh_cont['residual']:.1e})")
    print(f"[14C-1 EH Litim] Simp vp   : g*={eh_vp['g_star']:.6f} ({out['exp14C_EH_Litim']['shifts_pct']['vol_pinned_g_pct']:+.2f}%), "
          f"lam*={eh_vp['lam_star']:.6f}, theta={eh_vp['theta_re']:.5f} +/- {eh_vp['theta_im']:.5f}i")
    print(f"[14C-1 EH Litim] Simp sh4  : g*={eh_sh['g_star']:.6f} ({out['exp14C_EH_Litim']['shifts_pct']['shifted4_g_pct']:+.2f}%), "
          f"lam*={eh_sh['lam_star']:.6f}, theta={eh_sh['theta_re']:.5f} +/- {eh_sh['theta_im']:.5f}i")
    print(f"[14C-2 IR Match] FRG Type-IIa IR slope={eh_flow['ir_g_power_slope']:.5f} | "
          f"Live L=20 Wilsonian blocking: b=1..4 slope={wb_slope_b1to4:.4f}, b=1..6 slope={wb_slope_all6:.4f} (GR=2.000)")
    print(f"[14C-3 R+R^2]    Continuum : g*={r2_cont['g_star']:.5f}, lam*={r2_cont['lam_star']:.5f}, "
          f"beta_R2*={r2_cont['beta_R2_star']:.6f}, theta={r2_cont['theta_12_re']:.4f} +/- {r2_cont['theta_12_im']:.4f}i, "
          f"theta3={r2_cont['theta_3_real']:.3f} ({r2_cont['n_uv_relevant']} UV-relevant, res={r2_cont['residual']:.1e})")
    print(f"[14C-3 R+R^2]    Simp vp   : g*={r2_vp['g_star']:.5f} ({out['exp14C_R2_Litim']['shifts_pct']['vol_pinned_g_pct']:+.2f}%), "
          f"beta_R2*={r2_vp['beta_R2_star']:.6f} ({out['exp14C_R2_Litim']['shifts_pct']['vol_pinned_betaR2_pct']:+.2f}%), "
          f"theta={r2_vp['theta_12_re']:.4f} +/- {r2_vp['theta_12_im']:.4f}i, theta3={r2_vp['theta_3_real']:.3f}")
    print(f"[14C-3 R+R^2]    Simp sh4  : g*={r2_sh['g_star']:.5f} ({out['exp14C_R2_Litim']['shifts_pct']['shifted4_g_pct']:+.2f}%), "
          f"beta_R2*={r2_sh['beta_R2_star']:.6f} ({out['exp14C_R2_Litim']['shifts_pct']['shifted4_betaR2_pct']:+.2f}%), "
          f"theta={r2_sh['theta_12_re']:.4f} +/- {r2_sh['theta_12_im']:.4f}i, theta3={r2_sh['theta_3_real']:.3f}")
    print(f"[14D 4-Way UV->IR] FRG dS: {frg_dS[0]:.3f}->{frg_dS[-1]:.3f} (eta: {frg_eta[0]:.3f}->{frg_eta[-1]:.3f}) | "
          f"CDT L=20 PhaseC: {cdt_14b_dS4[0]:.3f}->{cdt_14b_dS4[38]:.3f} | CDT L=46 V=97k: {cdt_9a_dS4[0]:.3f}->{np.max(cdt_9a_dS4):.3f} | "
          f"Alex L=20: {alex_dMM[0]:.3f}->{alex_dMM[-1]:.3f} | Corner Weyl d_UV={d_corner_weyl:.3f} (alpha={weyl_alpha:.4f})")
    print(f"Wrote {out_path} in {out['elapsed_s']:.3f}s")


if __name__ == "__main__":
    main()
