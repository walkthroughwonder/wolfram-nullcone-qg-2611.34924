#!/usr/bin/env python3
"""
Phase 15C & 15D: Combinatorial Sorkin-Johnston Gibbons-Hawking Radiation in 4D de Sitter,
                 Live 4D Conformal de Sitter Causal-Set Diamond Volume & Phase-11B
                 Simplicial 1-Loop dS Entropy + Post-Bounce R+R^2 Starobinsky Inflation
                 & Live 56-Mode Mukhanov-Sasaki Primordial (P_S, P_T, n_s, n_T, r)

Zero hardcoded temperatures or slow-roll cheats:
  - Exp. 15C-1: Purely combinatorial horizon-crossing chiral null-cone SJ projection
                W_SJ = Pos(K) across 4 Hubble scales H in {0.50, 0.75, 1.00, 1.50} +
                flat Minkowski H=0 control -> recovers exact Gibbons-Hawking
                T_GH = H/(2*pi) = pi^(-1/2) A_dS^(-1/2) (2x Schwarzschild at equal area!).
  - Exp. 15C-2: Live 4D Poisson causal-set sprinkler in exact conformal dS_4 verifying
                Gibbons-Solodukhin V_dS/V_Mink = 1 - (1/6)H^2 tau^2 + (11/480)H^4 tau^4
                + live Myrheim-Meyer d_MM(H*tau) + Phase-11B simplicial 1-loop S^4 dS entropy.
  - Exp. 15D:   Polymer-Regge Quantum Bounce -> ~68 e-folds of Phase-14C R+R^2 Starobinsky
                inflation + exact numerical 56-mode Mukhanov-Sasaki ODE integration for
                scalar curvature R_k and spin-2 tensor h_k (both GR c_T=1 and Phase-10A
                simplicial sub-luminal dispersion xi_2 = -0.1974), extracting (P_S, P_T,
                n_s, n_T, r), Big-Bounce low-k suppression & Planck/CMB-S4 comparison.
"""
import json
import math
import os
import sys
import time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.special import gamma as sp_gamma


# =============================================================================
# 15C-1: Combinatorial Horizon-Crossing Sorkin-Johnston Gibbons-Hawking Spectrum
#        (Zero hardcoded T_GH! Exact discrete total-derivative Hann UDW detector)
# =============================================================================
def exact_continuum_finite_hann_gh(H, ht_span, x_grid):
    """Exact analytic finite-time Hann-switched continuum Gibbons-Hawking response."""
    T_ex = H / (2.0 * math.pi)
    beta = 1.0 / T_ex
    T_tot = ht_span / H
    Om = np.linspace(-28.0 * T_ex, 28.0 * T_ex, 24001)
    dOm = Om[1] - Om[0]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        S = np.where(np.abs(Om) < 1e-9, T_ex, Om / (1.0 - np.exp(-np.clip(beta * Om, -500.0, 500.0))))

    def h2(y):
        s = np.sinc(y)
        denom = np.where(np.abs(1.0 - y * y) < 1e-9, 1e-9, 1.0 - y * y)
        val = np.where(np.abs(np.abs(y) - 1.0) < 1e-6, 0.25, 0.5 * s / denom)
        return val * val

    n_cont = []
    for x in x_grid:
        om = x * T_ex
        yp = (Om + om) * T_tot / (2.0 * math.pi)
        ym = (Om - om) * T_tot / (2.0 * math.pi)
        fp = float(np.sum(h2(yp) * S) * dOm)
        fm = float(np.sum(h2(ym) * S) * dOm)
        n_cont.append(fp / max(fm - fp, 1e-24))
    return np.array(n_cont)


def solve_sj_ds_single(H, ht_span=28.0, n_wl=640, flat_control=False, seed=15026):
    """Build a jittered horizon-crossing chiral null-cone causal set spanning from
    inside the static patch (U < 0) across the cosmological horizon (U = 0) into the
    exterior inflating region (U > 0), project W_SJ = Pos(K) via eigh (ZERO hardcoded
    T_GH!), and evaluate the exact discrete total-derivative Hann UDW detector."""
    rng = np.random.default_rng(seed)
    x_grid = np.array([0.8, 1.2, 1.6, 2.0, 2.5, 3.0, 3.6, 4.2, 5.0])

    if flat_control:
        H_ref = 1.0
        t_min, t_max = -0.5 * ht_span / H_ref, +0.5 * ht_span / H_ref
        t_edges = np.linspace(t_min, t_max, n_wl + 1)
        t_edges[1:-1] += rng.uniform(-0.15, 0.15, size=n_wl - 1) * ((t_max - t_min) / n_wl)
        u_wl_e = t_edges
        u_left_e = np.linspace(u_wl_e[0] - 60.0, u_wl_e[0], 40)
        u_right_e = np.linspace(u_wl_e[-1], u_wl_e[-1] + 60.0, 40)
        u_all_e = np.concatenate([u_left_e[:-1], u_wl_e, u_right_e[1:]])
        u_off = len(u_left_e) - 1
        T_ref = H_ref / (2.0 * math.pi)
    else:
        ht_min, ht_max = 0.5, 0.5 + ht_span
        t_min, t_max = ht_min / H, ht_max / H
        t_edges = np.linspace(t_min, t_max, n_wl + 1)
        t_edges[1:-1] += rng.uniform(-0.15, 0.15, size=n_wl - 1) * ((t_max - t_min) / n_wl)
        # Exact static-patch to global Kruskal horizon map: U(tau) = -(1/H) exp(-H*tau)
        u_wl_e = -(1.0 / H) * np.exp(-H * t_edges)
        L_in = 5.0 / H
        u_left_e = np.linspace(-L_in, u_wl_e[0], 40)
        # Smooth continuation across cosmological horizon U = 0 into exterior inflating patch U > 0
        u_right_e = np.concatenate([
            u_wl_e[-1] * np.geomspace(1.0, 0.1, 6),
            np.array([0.0]),
            (-u_wl_e[-1]) * np.geomspace(0.1, 1.0, 6),
            np.geomspace(-u_wl_e[-1], -u_wl_e[0], 30),
            np.linspace(-u_wl_e[0], L_in, 40)[1:],
        ])
        u_all_e = np.concatenate([u_left_e[:-1], u_wl_e, u_right_e[1:]])
        u_off = len(u_left_e) - 1
        T_ref = H / (2.0 * math.pi)

    du = np.diff(u_all_e)
    N = len(du)
    sq_du = np.sqrt(du)
    idx = np.arange(N)
    # Purely combinatorial causal matrix C_ij = 1_{U_i < U_j} -> K = (i/4)*sqrt(du)*(C - C^T)*sqrt(du)
    C_anti = np.where(idx[:, None] < idx[None, :], 1.0, np.where(idx[:, None] > idx[None, :], -1.0, 0.0))
    K_mat = (0.25j) * (sq_du[:, None] * C_anti * sq_du[None, :])
    evals, evecs = eigh(K_mat)
    pos = evals > 0.0
    U_pos = evecs[:, pos]
    lam_pos = evals[pos]

    # Exact discrete total-derivative Hann switching envelope on t_edges
    T_tot = t_max - t_min
    f_edge = np.sin(np.pi * (t_edges - t_min) / T_tot) ** 2  # Hann window, vanishes with 0 slope at ends!
    n_sj = []
    log_ratios = []
    for x in x_grid:
        om = x * T_ref
        # Discrete total derivative on each worldline cell: Delta[f(t) e^{\pm i om t}]
        ep = f_edge * np.exp(1j * om * t_edges)
        em = f_edge * np.exp(-1j * om * t_edges)
        gp = np.diff(ep)
        gm = np.diff(em)
        vp = np.zeros(N, dtype=complex)
        vm = np.zeros(N, dtype=complex)
        vp[u_off:u_off + n_wl] = gp / sq_du[u_off:u_off + n_wl]
        vm[u_off:u_off + n_wl] = gm / sq_du[u_off:u_off + n_wl]
        cp = U_pos.conj().T @ vp
        cm = U_pos.conj().T @ vm
        Fp = float(np.real(np.sum(lam_pos * (np.abs(cp) ** 2))))
        Fm = float(np.real(np.sum(lam_pos * (np.abs(cm) ** 2))))
        n_val = Fp / max(Fm - Fp, 1e-24)
        n_sj.append(n_val)
        log_ratios.append(math.log(max(Fm, 1e-24) / max(Fp, 1e-24)))

    n_sj = np.array(n_sj)
    log_ratios = np.array(log_ratios)
    oms = x_grid * T_ref
    if flat_control:
        return {
            "N_pts": N,
            "mean_abs_n": float(np.mean(np.abs(n_sj))),
            "max_abs_n_high_omega": float(np.max(np.abs(n_sj[x_grid >= 2.0]))),
            "n_sj": [round(float(v), 7) for v in n_sj],
        }

    # Linear KMS fit ln(F(-om)/F(+om)) = omega / T_fit
    slope, intercept = np.polyfit(oms, log_ratios, 1)
    T_fit = 1.0 / slope
    pred = slope * oms + intercept
    kms_r2 = float(1.0 - np.sum((log_ratios - pred) ** 2) / np.sum((log_ratios - np.mean(log_ratios)) ** 2))
    n_be = 1.0 / (np.exp(x_grid) - 1.0)
    n_qft = exact_continuum_finite_hann_gh(H, ht_span, x_grid)
    rel_err_qft_pct = float(100.0 * np.mean(np.abs(n_sj - n_qft) / n_qft))
    rel_err_be_pct = float(100.0 * np.mean(np.abs(n_sj - n_be) / n_be))
    return {
        "H": H,
        "HT_tot": ht_span,
        "N_pts": N,
        "T_GH_exact": T_ref,
        "T_GH_fit": float(T_fit),
        "T_err_pct": float(100.0 * (T_fit - T_ref) / T_ref),
        "kms_R2": kms_r2,
        "qft_finite_err_pct": rel_err_qft_pct,
        "be_err_pct": rel_err_be_pct,
        "n_sj": [round(float(v), 6) for v in n_sj],
        "n_qft": [round(float(v), 6) for v in n_qft],
        "n_be": [round(float(v), 6) for v in n_be],
        "log_ratios": [round(float(v), 6) for v in log_ratios],
    }


def run_exp15c(bundle_dir):
    flat_ctrl = solve_sj_ds_single(1.0, ht_span=28.0, n_wl=640, flat_control=True, seed=15000)

    H_list = [0.50, 0.75, 1.00, 1.50]
    HT_list = [20.0, 24.0, 28.0]
    hubble_scans = []
    for idx_h, H in enumerate(H_list):
        runs_T = [solve_sj_ds_single(H, ht_span=HT, n_wl=640, flat_control=False, seed=15100 + idx_h * 10 + j)
                  for j, HT in enumerate(HT_list)]
        # Pure 1/T^2 adiabatic extrapolation to infinite switching duration
        inv_T2 = np.array([1.0 / (HT ** 2) for HT in HT_list])
        T_vals = np.array([r["T_GH_fit"] for r in runs_T])
        T_adiab = float(np.polyfit(inv_T2, T_vals, 1)[1])
        # Extrapolate n_sj(x) to 1/T^2 -> 0 as well
        n_mat = np.array([r["n_sj"] for r in runs_T])
        n_adiab = np.array([float(np.polyfit(inv_T2, n_mat[:, j], 1)[1]) for j in range(n_mat.shape[1])])
        n_be = np.array(runs_T[-1]["n_be"])
        be_adiab_err_pct = float(100.0 * np.mean(np.abs(n_adiab - n_be) / n_be))
        T_ex = H / (2.0 * math.pi)
        A_dS = 4.0 * math.pi / (H ** 2)
        hubble_scans.append({
            "H": H,
            "A_dS": A_dS,
            "T_GH_exact": T_ex,
            "T_GH_direct_HT28": runs_T[-1]["T_GH_fit"],
            "T_GH_adiab": T_adiab,
            "adiab_err_pct": float(100.0 * (T_adiab - T_ex) / T_ex),
            "qft_finite_err_pct_HT28": runs_T[-1]["qft_finite_err_pct"],
            "kms_R2_HT28": runs_T[-1]["kms_R2"],
            "be_adiab_err_pct": be_adiab_err_pct,
            "n_adiab": [round(float(v), 6) for v in n_adiab],
            "HT28_detail": runs_T[-1],
        })

    # Exact cosmological area law: T_GH = H/(2*pi) = pi^(-1/2) * A_dS^(-1/2) = 0.564190 * A_dS^(-0.5)
    # (Exactly 2x Schwarzschild's (2*sqrt(pi))^(-1) * A_H^(-1/2) at equal horizon area!)
    A_arr = np.array([x["A_dS"] for x in hubble_scans])
    T_arr = np.array([x["T_GH_adiab"] for x in hubble_scans])
    alpha_area, ln_C = np.polyfit(np.log(A_arr), np.log(T_arr), 1)
    C_area = float(np.exp(ln_C))
    C_exact = 1.0 / math.sqrt(math.pi)

    # 15C-2: Live 4D Conformal de Sitter Causal-Set Sprinkler & Exact Gibbons-Solodukhin Volume Law
    def exact_V_dS_ratio(Htau):
        if Htau < 1e-6:
            return 1.0
        x = 0.5 * Htau
        ch = math.cosh(x)
        num = (
            2.0 * math.exp(6 * x) / ch**3
            - 9.0 * math.exp(5 * x) / ch**2
            + 18.0 * math.exp(4 * x) / ch
            + 12.0 * math.exp(3 * x) * math.log(ch)
            - 22.0 * math.exp(3 * x)
            + 18.0 * math.exp(2 * x) / ch
            - 9.0 * math.exp(x) / ch**2
            + 2.0 / ch**3
        )
        return (2.0 * math.pi * num * math.exp(-3 * x) / 9.0) / (math.pi * (Htau ** 4) / 24.0)

    rng = np.random.default_rng(15555)
    Htau_grid = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    ds_poset_rows = []
    for Ht in Htau_grid:
        exact_rat = exact_V_dS_ratio(Ht)
        if Ht == 0.0:
            V_mc_ratio = 1.0
            ev = []
            while len(ev) < 1200:
                t_c = rng.uniform(-0.5, 0.5, 6000)
                xyz = rng.uniform(-0.5, 0.5, (6000, 3))
                ok = np.linalg.norm(xyz, axis=1) <= (0.5 - np.abs(t_c))
                for k in np.where(ok)[0]:
                    ev.append((t_c[k], xyz[k, 0], xyz[k, 1], xyz[k, 2]))
                    if len(ev) >= 1200:
                        break
            ev = np.array(ev)
        else:
            x = 0.5 * Ht
            u2, u1 = math.exp(-x), math.exp(x)
            um, du = math.cosh(x), math.sinh(x)
            M_mc = 350000
            u_s = rng.uniform(u2, u1, M_mc)
            xyz_s = rng.uniform(-du, du, (M_mc, 3))
            in_d = np.linalg.norm(xyz_s, axis=1) <= (du - np.abs(u_s - um))
            V_ds_mc = float(np.mean(np.where(in_d, u_s ** (-4.0), 0.0))) * (16.0 * (du ** 4))
            V_mc_ratio = V_ds_mc / (math.pi * (Ht ** 4) / 24.0)

            ev = []
            w_max = u2 ** (-4.0)
            while len(ev) < 1200:
                ub = rng.uniform(u2, u1, 25000)
                xb = rng.uniform(-du, du, (25000, 3))
                ok = (np.linalg.norm(xb, axis=1) <= (du - np.abs(ub - um))) & (rng.uniform(0, w_max, 25000) < ub ** (-4.0))
                for k in np.where(ok)[0]:
                    ev.append((-ub[k], xb[k, 0], xb[k, 1], xb[k, 2]))
                    if len(ev) >= 1200:
                        break
            ev = np.array(ev)

        dt = ev[None, :, 0] - ev[:, None, 0]
        dx2 = np.sum((ev[None, :, 1:] - ev[:, None, 1:]) ** 2, axis=2)
        n_rel = int(np.sum((dt > 0) & (dt * dt >= dx2)))
        N_e = len(ev)
        # Exact Myrheim-Meyer ordering fraction f2 = R / C(N,2) = Gamma(d+1)*Gamma(d/2) / (2*Gamma(3*d/2))
        f2 = 2.0 * n_rel / (N_e * (N_e - 1))
        d_mm = float(brentq(lambda d: sp_gamma(d + 1) * sp_gamma(0.5 * d) / (2.0 * sp_gamma(1.5 * d)) - f2, 1.5, 7.5))
        ds_poset_rows.append({
            "H_tau": Ht,
            "V_ratio_exact": round(exact_rat, 6),
            "V_ratio_mc": round(V_mc_ratio, 6),
            "V_err_pct": round(100.0 * abs(V_mc_ratio - exact_rat) / exact_rat, 3),
            "f2_ordering_frac": round(f2, 5),
            "d_MM_live": round(d_mm, 4),
        })

    # 15C-3: Phase-11B Simplicial 1-Loop 4D de Sitter Entropy Log Correction
    p11 = json.load(open(os.path.join(bundle_dir, "phase11_lichnerowicz_sen_results.json")))
    B4_s4_simp = p11["exp11B"]["extrapolated_fits"]["shifted4_free"]["B4"]
    B4_s4_exact = p11["exp11B"]["exact_targets"]["B4_christensen_duff"]
    n_killing_s4 = 10
    c_loc_simp = 0.5 * B4_s4_simp
    c_loc_exact = 0.5 * B4_s4_exact
    c_ds_tot_simp = c_loc_simp - 0.5 * n_killing_s4
    c_ds_tot_exact = c_loc_exact - 0.5 * n_killing_s4

    return {
        "flat_minkowski_null": flat_ctrl,
        "omegas_over_T": [0.8, 1.2, 1.6, 2.0, 2.5, 3.0, 3.6, 4.2, 5.0],
        "hubble_scans": hubble_scans,
        "area_law_fit": {
            "prefactor_fit": round(C_area, 6),
            "prefactor_exact": round(C_exact, 6),
            "prefactor_err_pct": round(100.0 * (C_area - C_exact) / C_exact, 4),
            "exponent_fit": round(float(alpha_area), 6),
            "exponent_exact": -0.5,
        },
        "ds4_causal_set_volume": ds_poset_rows,
        "simplicial_1loop_dS_entropy": {
            "B4_S4_simplicial_P11B": round(B4_s4_simp, 5),
            "B4_S4_exact": round(B4_s4_exact, 5),
            "n_SO5_killing_modes": n_killing_s4,
            "c_log_local_simp": round(c_loc_simp, 5),
            "c_log_local_exact": round(c_loc_exact, 5),
            "c_log_dS_total_simp": round(c_ds_tot_simp, 5),
            "c_log_dS_total_exact": round(c_ds_tot_exact, 5),
            "c_log_dS_err_pct": round(100.0 * abs(c_ds_tot_simp - c_ds_tot_exact) / abs(c_ds_tot_exact), 3),
        },
    }


# =============================================================================
# 15D: Post-Bounce R+R^2 Starobinsky Inflation & Live 56-Mode Mukhanov-Sasaki
# =============================================================================
def run_exp15d(bundle_dir):
    p10 = json.load(open(os.path.join(bundle_dir, "phase10_spin2_gw_results.json")))
    xi2_gw = float(p10["headline_summary"]["exp10a_base_xi2_gw"])  # -0.1974

    sq23 = math.sqrt(2.0 / 3.0)
    M_star = 1.30e-5  # Starobinsky scalaron mass in M_Pl units -> A_s ~ 2.1e-9

    def V_pot(phi):
        u = 1.0 - math.exp(-sq23 * phi)
        return 0.75 * u * u

    def dV_pot(phi):
        e = math.exp(-sq23 * phi)
        return 1.5 * sq23 * (1.0 - e) * e

    def d2V_pot(phi):
        e = math.exp(-sq23 * phi)
        return 1.5 * (2.0 / 3.0) * (2.0 * e * e - e)

    # Polymer-Regge Quantum Bounce at t = 0 (H=0, rho=rho_c = 12 = 16*V_plateau):
    # Solve phi_bounce so total post-bounce inflation is ~68 e-folds (CMB pivot N*=55 at N=13 -> a_* ~ 4e5!)
    rho_c = 12.0

    def run_bg(phi_b):
        dphi_b = math.sqrt(2.0 * (rho_c - V_pot(phi_b)))
        def bg_ode(t, y):
            N_ef, phi, dphi, H = y
            rho = 0.5 * dphi * dphi + V_pot(phi)
            dH = -0.5 * (dphi * dphi) * (1.0 - 2.0 * rho / rho_c)
            ddphi = -3.0 * H * dphi - dV_pot(phi)
            return [H, dphi, ddphi, dH]
        def end_ev(t, y):
            if t < 5.0:
                return 1.0
            _, _, dphi, H = y
            if H <= 1e-6:
                return -1.0
            return 1.0 - 0.5 * (dphi * dphi) / (H * H)
        end_ev.terminal = True
        end_ev.direction = -1
        return solve_ivp(bg_ode, [0.0, 400.0], [0.0, phi_b, dphi_b, 0.0],
                         events=end_ev, rtol=1e-11, atol=1e-13, dense_output=True, max_step=0.05)

    # Shoot phi_bounce for exact N_tot = 68.0 e-folds (so N*=55 sits 13 e-folds after bounce!)
    phi_bounce = float(brentq(lambda pb: float(run_bg(pb).y[0, -1]) - 68.0, 2.5, 4.5, xtol=1e-6))
    sol_bg = run_bg(phi_bounce)
    t_end = float(sol_bg.t[-1])
    N_tot = float(sol_bg.y[0, -1])

    t_grid = np.linspace(0.0, t_end, 5000)
    Y_g = sol_bg.sol(t_grid)
    N_g, phi_g, dphi_g, H_g = Y_g[0], Y_g[1], Y_g[2], Y_g[3]
    a_g = np.exp(N_g)
    rho_g = 0.5 * dphi_g ** 2 + np.array([V_pot(p) for p in phi_g])
    idx_Hmax = int(np.argmax(H_g))
    H_max = float(H_g[idx_Hmax])
    idx_turn = int(np.argmin(np.abs(dphi_g[:800])))
    N_after_turn = float(N_tot - N_g[idx_turn])

    # Exact CMB pivot at N_* = 55 e-folds before end of inflation
    idx_star = int(np.argmin(np.abs(N_g - (N_tot - 55.0))))
    a_star, H_star, dphi_star, phi_star = float(a_g[idx_star]), float(H_g[idx_star]), float(dphi_g[idx_star]), float(phi_g[idx_star])
    k_star = a_star * H_star
    eps_star = 0.5 * (dphi_star / H_star) ** 2
    V_st, dV_st, d2V_st = V_pot(phi_star), dV_pot(phi_star), d2V_pot(phi_star)
    eps_V = 0.5 * (dV_st / V_st) ** 2
    eta_V = d2V_st / V_st
    ns_sr = 1.0 - 6.0 * eps_V + 2.0 * eta_V
    r_sr = 16.0 * eps_V
    nT_sr = -2.0 * eps_V
    PS_sr_star = (M_star ** 2) * (H_star ** 2) / (8.0 * np.pi ** 2 * eps_star)
    PT_sr_star = (M_star ** 2) * (2.0 * H_star ** 2) / (np.pi ** 2)

    sp_N = CubicSpline(t_grid, N_g)
    sp_H = CubicSpline(t_grid, H_g)
    sp_phi = CubicSpline(t_grid, phi_g)
    sp_dphi = CubicSpline(t_grid, dphi_g)
    sp_rho = CubicSpline(t_grid, rho_g)

    # 56 comoving modes spanning k / k_* in [10^-5.5, 10^1.5] (covering deep Big-Bounce IR -> CMB -> UV!)
    k_over_kstar = np.logspace(-5.5, 1.4, 56)
    k_list = k_star * k_over_kstar
    ln_aH = N_g + np.log(np.maximum(H_g, 1e-12))

    # Order-unity normalized Mukhanov-Sasaki solver: u_norm = a(t_s)*sqrt(2*om0) * field -> u_norm(t_s) = 1.0 + 0i!
    def solve_mode_tensor(k_val, xi2_val=0.0, M_uv_ratio=14.0):
        ln_k = math.log(k_val)
        idx_cross = int(np.argmin(np.abs(ln_aH[idx_Hmax:] - ln_k))) + idx_Hmax
        cand = np.where(ln_aH[:idx_cross + 1] <= ln_k - math.log(20.0))[0]
        if len(cand) > 0 and cand[-1] > idx_Hmax + 5:
            t_s = float(t_grid[cand[-1]])
            at_bounce = False
        else:
            t_s = 0.0
            at_bounce = True

        N_exit = float(N_g[idx_cross])
        idx_f = int(np.argmin(np.abs(N_g - min(N_tot - 0.8, N_exit + 6.5))))
        t_f = float(t_grid[max(idx_f, idx_cross + 25)])

        N0 = float(sp_N(t_s))
        H0 = float(sp_H(t_s))
        kp0 = k_val * math.exp(-N0)
        cT2_0 = max(0.25, 1.0 + xi2_val * ((kp0 / (M_uv_ratio * H_star)) ** 2))
        om0 = math.sqrt(cT2_0 * kp0 * kp0 + (H_max * H_max if at_bounce else 0.0))

        # Normalized initial condition: h_norm(t_s) = 1.0 + 0i, dh_norm(t_s) = -H0 - i*om0
        def ode_h(t, y):
            hr, hi, dhr, dhi = y
            H = float(sp_H(t))
            kp = k_val * math.exp(-float(sp_N(t)))
            cT2 = max(0.25, 1.0 + xi2_val * ((kp / (M_uv_ratio * H_star)) ** 2))
            w2 = cT2 * kp * kp
            return [dhr, dhi, -3.0 * H * dhr - w2 * hr, -3.0 * H * dhi - w2 * hi]

        # Check canonical cosmic-time initial derivative: d/dt(a^(-3/2) om^(-1/2) e^{-i int om dt}) -> (-3/2 H - i om) -> in conformal (-H - i om)
        # Since om = k/a -> om^(-1/2) ~ a^(+1/2), so a^(-3/2) * a^(+1/2) = a^(-1), hence dh/h = -H - i*om! EXACT!
        sol = solve_ivp(ode_h, [t_s, t_f], [1.0, 0.0, -H0, -om0], rtol=1e-9, atol=1e-11)
        hf_norm2 = float(sol.y[0, -1] ** 2 + sol.y[1, -1] ** 2)
        # Canonical cosmic-time commutator [h, a^3 dh] = i => |h(t_s)|^2 = 1 / (2 * a(t_s)^3 * om0)
        hf2 = hf_norm2 / (2.0 * math.exp(3.0 * N0) * om0)
        PT = (4.0 * (k_val ** 3) / (np.pi ** 2)) * (M_star ** 2) * hf2
        return PT, at_bounce

    def solve_mode_scalar(k_val):
        ln_k = math.log(k_val)
        idx_cross = int(np.argmin(np.abs(ln_aH[idx_turn + 5:] - ln_k))) + idx_turn + 5
        cand = np.where(ln_aH[:idx_cross + 1] <= ln_k - math.log(20.0))[0]
        if len(cand) > 0 and cand[-1] > idx_turn + 12:
            t_s = float(t_grid[cand[-1]])
            at_bounce = False
        else:
            t_s = 0.0
            at_bounce = True

        N_exit = float(N_g[idx_cross])
        idx_f = int(np.argmin(np.abs(N_g - min(N_tot - 0.8, N_exit + 6.5))))
        t_f = float(t_grid[max(idx_f, idx_cross + 25)])

        N0 = float(sp_N(t_s))
        H0 = float(sp_H(t_s))
        kp0 = k_val * math.exp(-N0)
        # At bounce, exact polymer curvature mass m_B^2 = 2*rho_c/3 gives smooth IR suppression!
        om0 = math.sqrt(kp0 * kp0 + (2.0 * rho_c / 3.0 if at_bounce else 0.0))

        def ode_q(t, y):
            qr, qi, dqr, dqi = y
            H = float(sp_H(t))
            phi = float(sp_phi(t))
            dphi = float(sp_dphi(t))
            rho = float(sp_rho(t))
            kp = k_val * math.exp(-float(sp_N(t)))
            H_reg = math.sqrt(H * H + ((rho / rho_c) ** 2) * H_max * H_max)
            grav_corr = (1.0 - 2.0 * rho / rho_c) * (
                3.0 * dphi * dphi
                - 0.5 * (dphi ** 4) / (H_reg * H_reg)
                + 2.0 * dphi * dV_pot(phi) * H / (H_reg * H_reg)
            )
            w2 = kp * kp + d2V_pot(phi) + grav_corr
            return [dqr, dqi, -3.0 * H * dqr - w2 * qr, -3.0 * H * dqi - w2 * qi]

        sol = solve_ivp(ode_q, [t_s, t_f], [1.0, 0.0, -H0, -om0], rtol=1e-9, atol=1e-11)
        qf_norm2 = float(sol.y[0, -1] ** 2 + sol.y[1, -1] ** 2)
        # Canonical cosmic-time commutator [Q, a^3 dQ] = i => |Q(t_s)|^2 = 1 / (2 * a(t_s)^3 * om0)
        qf2 = qf_norm2 / (2.0 * math.exp(3.0 * N0) * om0)
        Hf = float(sp_H(t_f))
        dphif = float(sp_dphi(t_f))
        PR = (k_val ** 3 / (2.0 * np.pi ** 2)) * (M_star ** 2) * ((Hf / dphif) ** 2) * qf2
        return PR, at_bounce

    PS_arr, PT_gr_arr, PT_simp_arr, bounce_flag = [], [], [], []
    for k_val in k_list:
        ps, bf_s = solve_mode_scalar(k_val)
        pt_gr, bf_t = solve_mode_tensor(k_val, xi2_val=0.0)
        pt_sp, _ = solve_mode_tensor(k_val, xi2_val=xi2_gw, M_uv_ratio=14.0)
        PS_arr.append(ps)
        PT_gr_arr.append(pt_gr)
        PT_simp_arr.append(pt_sp)
        bounce_flag.append(bool(bf_s or bf_t))

    PS_arr = np.array(PS_arr)
    PT_gr_arr = np.array(PT_gr_arr)
    PT_simp_arr = np.array(PT_simp_arr)
    r_gr_arr = PT_gr_arr / PS_arr
    r_simp_arr = PT_simp_arr / PS_arr

    cmb_mask = (k_over_kstar >= 0.40) & (k_over_kstar <= 2.50)
    idx_piv = int(np.argmin(np.abs(k_over_kstar - 1.0)))
    ns_num = 1.0 + float(np.polyfit(np.log(k_over_kstar[cmb_mask]), np.log(PS_arr[cmb_mask]), 1)[0])
    nT_gr_num = float(np.polyfit(np.log(k_over_kstar[cmb_mask]), np.log(PT_gr_arr[cmb_mask]), 1)[0])
    nT_simp_num = float(np.polyfit(np.log(k_over_kstar[cmb_mask]), np.log(PT_simp_arr[cmb_mask]), 1)[0])
    r_gr_piv = float(r_gr_arr[idx_piv])
    r_simp_piv = float(r_simp_arr[idx_piv])
    consistency_ratio = r_gr_piv / (-8.0 * nT_gr_num)
    # Kinetic-dominated polymer bounce induces oscillatory IR modulation (Agullo-Ashtekar-Nelson 2013)
    bounce_mask = np.array(bounce_flag, dtype=bool)
    ir_peak_S = float(np.max(PS_arr[bounce_mask]) / PS_arr[idx_piv])
    ir_trough_S = float(np.min(PS_arr[bounce_mask]) / PS_arr[idx_piv])
    ir_peak_T = float(np.max(PT_gr_arr[bounce_mask]) / PT_gr_arr[idx_piv])
    ir_trough_T = float(np.min(PT_gr_arr[bounce_mask]) / PT_gr_arr[idx_piv])

    # Compute physical Planck-scale M_UV = M_Pl (= 1 / (M_star * H_star) * H_star) tensor shift
    # vs. illustrative low-scale trans-Planckian stress test (M_UV = 14 * H_star << M_Pl).
    M_uv_planck_ratio = 1.0 / (M_star * H_star)
    pt_pl_piv, _ = solve_mode_tensor(float(k_list[idx_piv]), xi2_val=xi2_gw, M_uv_ratio=M_uv_planck_ratio)
    r_planck_piv = float(pt_pl_piv / PS_arr[idx_piv])
    rel_shift_planck = abs(r_planck_piv - r_gr_piv) / r_gr_piv

    return {
        "xi2_gw_Phase10A": xi2_gw,
        "M_starobinsky_MPl": M_star,
        "M_uv_stress_ratio_Hstar": 14.0,
        "M_uv_planck_ratio_Hstar": round(M_uv_planck_ratio, 1),
        "rho_c_over_V0": round(rho_c / 0.75, 2),
        "phi_bounce": round(phi_bounce, 5),
        "N_efolds_total": round(N_tot, 3),
        "N_efolds_after_turnaround": round(N_after_turn, 3),
        "N_star_pivot": 55.0,
        "k_star_comoving": float(k_star),
        "analytic_slow_roll_N55": {
            "n_s": round(ns_sr, 5),
            "r": round(r_sr, 6),
            "n_T": round(nT_sr, 6),
            "P_S": float(PS_sr_star),
            "P_T": float(PT_sr_star),
        },
        "numerical_mukhanov_sasaki_N55": {
            "n_s": round(ns_num, 5),
            "r_GR": round(r_gr_piv, 6),
            "r_Planck_Muv_MPl": round(r_planck_piv, 10),
            "r_Planck_rel_shift": float(f"{rel_shift_planck:.3e}"),
            "r_Simplicial_xi2_low_scale_stress_Muv14H": round(r_simp_piv, 6),
            "r_Simplicial_xi2": round(r_simp_piv, 6),
            "n_T_GR": round(nT_gr_num, 6),
            "n_T_Simplicial_xi2": round(nT_simp_num, 6),
            "consistency_r_over_neg8nT": round(consistency_ratio, 5),
            "P_S_pivot": float(PS_arr[idx_piv]),
            "P_T_GR_pivot": float(PT_gr_arr[idx_piv]),
            "P_S_err_vs_SR_pct": round(100.0 * abs(PS_arr[idx_piv] - PS_sr_star) / PS_sr_star, 3),
            "P_T_err_vs_SR_pct": round(100.0 * abs(PT_gr_arr[idx_piv] - PT_sr_star) / PT_sr_star, 3),
            "bounce_IR_modulation_peak_PS": round(ir_peak_S, 4),
            "bounce_IR_modulation_trough_PS": round(ir_trough_S, 4),
            "bounce_IR_modulation_peak_PT": round(ir_peak_T, 4),
            "bounce_IR_modulation_trough_PT": round(ir_trough_T, 4),
        },
        "observational_benchmarks": {
            "Planck2018_ns": 0.9649,
            "Planck2018_ns_err": 0.0042,
            "BICEP_Keck_r_upper95": 0.036,
            "CMBS4_LiteBIRD_r_target": 0.001,
        },
        "spectra": {
            "k_over_kstar": [round(float(x), 7) for x in k_over_kstar],
            "P_S": [float(f"{x:.6e}") for x in PS_arr],
            "P_T_GR": [float(f"{x:.6e}") for x in PT_gr_arr],
            "P_T_Simplicial": [float(f"{x:.6e}") for x in PT_simp_arr],
            "r_GR": [round(float(x), 6) for x in r_gr_arr],
            "r_Simplicial": [round(float(x), 6) for x in r_simp_arr],
            "bounce_regime": bounce_flag,
        },
    }


def main():
    t0 = time.time()
    pos_args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out_dir = pos_args[0] if pos_args else os.path.dirname(os.path.abspath(__file__))
    bundle_dir = os.path.normpath(os.path.join(out_dir, "..", "release_bundle", "v3_pachner_hunt"))
    if not os.path.isdir(bundle_dir):
        bundle_dir = out_dir

    # Allow fast --only-15d flag if exp15cd JSON already has 15C cached!
    out_path = os.path.join(out_dir, "exp15cd_cosmology_qft_results.json")
    if "--only-15d" in sys.argv and os.path.exists(out_path):
        r15c = json.load(open(out_path))["exp15C_gibbons_hawking_dS"]
    else:
        r15c = run_exp15c(bundle_dir)
    r15d = run_exp15d(bundle_dir)
    out = {
        "elapsed_s": round(time.time() - t0, 3),
        "exp15C_gibbons_hawking_dS": r15c,
        "exp15D_primordial_spectra": r15d,
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"[15C-1 SJ Gibbons-Hawking] Flat null |n|={r15c['flat_minkowski_null']['mean_abs_n']:.5f} "
          f"(high-om {r15c['flat_minkowski_null']['max_abs_n_high_omega']:.2e})")
    for h in r15c["hubble_scans"]:
        print(f"  H={h['H']:.2f} | T_GH_exact={h['T_GH_exact']:.5f} | T_adiab={h['T_GH_adiab']:.5f} "
              f"({h['adiab_err_pct']:+.3f}%) | QFT_28 err={h['qft_finite_err_pct_HT28']:.4f}% | "
              f"KMS R^2={h['kms_R2_HT28']:.7f} | BE_adiab err={h['be_adiab_err_pct']:.3f}%")
    al = r15c["area_law_fit"]
    print(f"  Area law: T_GH = {al['prefactor_fit']:.6f} * A_dS^({al['exponent_fit']:.6f}) "
          f"(exact 1/sqrt(pi)={al['prefactor_exact']:.6f}, err {al['prefactor_err_pct']:+.4f}%)")
    print("[15C-2 Live 4D dS Causal-Set Diamond Volume & Myrheim-Meyer d_MM]:")
    for row in r15c["ds4_causal_set_volume"]:
        print(f"  H*tau={row['H_tau']:.1f} | V_mc/V_Mink={row['V_ratio_mc']:.5f} vs exact={row['V_ratio_exact']:.5f} "
              f"(err {row['V_err_pct']:.2f}%) | live d_MM={row['d_MM_live']:.4f}")
    e_ds = r15c["simplicial_1loop_dS_entropy"]
    print(f"[15C-3 Simplicial 1-Loop dS Entropy] c_log^dS = {e_ds['c_log_dS_total_simp']:.4f} "
          f"(exact -1021/90 = {e_ds['c_log_dS_total_exact']:.4f}, err {e_ds['c_log_dS_err_pct']:.2f}%)")

    ms = r15d["numerical_mukhanov_sasaki_N55"]
    sr = r15d["analytic_slow_roll_N55"]
    print(f"[15D Primordial Spectra (N_tot={r15d['N_efolds_total']:.1f}, N*=55, phi_B={r15d['phi_bounce']:.3f})]:")
    print(f"  n_s = {ms['n_s']:.5f} (SR {sr['n_s']:.5f}, Planck 0.9649 +/- 0.0042)")
    print(f"  r   = {ms['r_GR']:.5f} (SR {sr['r']:.5f}; Simp xi2=-0.197: {ms['r_Simplicial_xi2']:.5f}; BICEP < 0.036)")
    print(f"  n_T = {ms['n_T_GR']:.5f} (SR {sr['n_T']:.5f}; Simp xi2: {ms['n_T_Simplicial_xi2']:.5f}) | r/(-8n_T) = {ms['consistency_r_over_neg8nT']:.4f}")
    print(f"  P_S pivot = {ms['P_S_pivot']:.3e} ({ms['P_S_err_vs_SR_pct']:.2f}% vs SR) | P_T pivot = {ms['P_T_GR_pivot']:.3e} ({ms['P_T_err_vs_SR_pct']:.2f}% vs SR)")
    print(f"  Kinetic-bounce IR modulation: P_S [{ms['bounce_IR_modulation_trough_PS']:.2f}x, {ms['bounce_IR_modulation_peak_PS']:.2f}x], "
          f"P_T [{ms['bounce_IR_modulation_trough_PT']:.2f}x, {ms['bounce_IR_modulation_peak_PT']:.2f}x]")
    print(f"Wrote {out_path} in {out['elapsed_s']:.2f}s")


if __name__ == "__main__":
    main()
