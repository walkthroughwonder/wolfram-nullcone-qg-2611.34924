#!/usr/bin/env python3
"""
Phase 18A Deep Specialist Statistical Mechanics Audit:
Reads ONLY raw unbinned MCMC trajectories {N0(t), N4(t)}, per-snapshot d_S(sigma),
and raw dual-graph BFS shell-volume histograms n(r) from p18a_edt_raw_trajectories.json.

Computes:
  1. Madras-Sokal (1988) automatic-window integrated autocorrelation time tau_int
     (c = 6 windowing) and effective sample size N_eff = N / (2 * tau_int) for N0, N4, N0/N4.
  2. Binned jackknife error bars (block size B >= max(4, ceil(4 * tau_int))) on:
     - Vertex susceptibility chi_N0 = Var(N0) / <N4> and normalized susceptibility N4 * Var(N0/N4)
     - Spectral dimensions d_S(sigma = 6, 20, 50, 100) across snapshots
     - Central-moment kurtosis Binder cumulant U4 = 1 - <(dx)^4> / (3 <(dx)^2>^2)
       (Gaussian = 0, symmetric two-peak bimodal -> +2/3)
       AND Challa-Landau-Binder cumulant V4 = 1 - <x^4> / (3 <x^2>^2) (Gaussian = 2/3, bimodal < 2/3)
  3. Histogram bimodality test (Sarle bimodality coefficient BC = (skew^2 + 1) / kurt vs 5/9 = 0.5556,
     plus 2-peak valley-to-peak dip ratio on N0/N4) across N4 in {800, 1600, 3200, 6400} at kappa2 = 0.70.
  4. Independent Hausdorff dimension d_H extraction via Ambjorn-Watabiki (1995) shell-volume
     scaling collapse: n(r; N4) / N4^(1 - 1/d_H) vs x = r / N4^(1/d_H), plus cross-checks from
     <r> ~ N4^(1/d_H) and n_max ~ N4^(1 - 1/d_H).

Run with:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 v3_pachner_hunt/exp18a_deep_statmech_audit.py [data_dir]
"""
import json
import math
import pathlib
import sys
import numpy as np
from scipy.optimize import minimize_scalar


def madras_sokal_tau_int(x, c_win=6.0):
    """Madras-Sokal (1988) automatic-window integrated autocorrelation time tau_int (in sample units)."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    dx = x - np.mean(x)
    var = float(np.dot(dx, dx) / n)
    if var < 1e-18:
        return 0.5, 0, float(n), True
    # Exact FFT autocorrelation
    n_fft = 1 << int(math.ceil(math.log2(2 * n)))
    f = np.fft.rfft(dx, n=n_fft)
    ac = np.fft.irfft(f * np.conj(f), n=n_fft)[:n]
    gamma = ac / np.arange(n, 0, -1)
    rho = gamma / gamma[0]

    tau = 0.5
    W_star = n // 2
    converged = False
    max_W = min(n // 2, n - 2)
    for W in range(1, max_W + 1):
        tau += float(rho[W])
        if tau <= 0.0:
            tau = 0.5
            W_star = W
            converged = True
            break
        if W >= c_win * tau:
            W_star = W
            converged = True
            break
    n_eff = n / (2.0 * max(0.5, tau))
    return float(tau), int(W_star), float(n_eff), converged


def binned_jackknife(arr, stat_fn, n_blocks=None, min_block=4):
    """Compute estimate and binned jackknife standard error on 1D or 2D time series."""
    arr = np.asarray(arr, dtype=np.float64)
    n = len(arr)
    if n_blocks is None:
        n_blocks = max(5, min(20, n // max(1, min_block)))
    bsize = n // n_blocks
    if bsize < 1 or n_blocks < 3:
        val = float(stat_fn(arr))
        return val, float("nan"), 1
    trimmed = arr[: n_blocks * bsize]
    full_val = float(stat_fn(trimmed))
    jk = np.empty(n_blocks, dtype=np.float64)
    for b in range(n_blocks):
        mask = np.ones(n_blocks * bsize, dtype=bool)
        mask[b * bsize : (b + 1) * bsize] = False
        jk[b] = float(stat_fn(trimmed[mask]))
    jk_mean = float(np.mean(jk))
    se = math.sqrt(((n_blocks - 1.0) / n_blocks) * float(np.sum((jk - jk_mean) ** 2)))
    return full_val, se, n_blocks


def bimodality_diagnostics(x):
    """Compute skewness, kurtosis, Sarle bimodality coefficient BC, and smoothed 2-peak valley ratio."""
    x = np.asarray(x, dtype=np.float64)
    dx = x - np.mean(x)
    s2 = float(np.mean(dx ** 2))
    if s2 < 1e-18:
        return {"skew": 0.0, "kurt": 3.0, "sarle_BC": 0.3333, "two_peak_valley_ratio": 1.0, "bimodal_peaks": False}
    skew = float(np.mean(dx ** 3) / (s2 ** 1.5))
    kurt = float(np.mean(dx ** 4) / (s2 ** 2))
    # Finite-sample Sarle BC = (g1^2 + 1) / (g2 + 3 * (n-1)^2 / ((n-2)(n-3)))
    n = len(x)
    g2 = kurt - 3.0
    bc = (skew * skew + 1.0) / max(1e-9, g2 + 3.0 * ((n - 1.0) ** 2) / ((n - 2.0) * (n - 3.0)))

    # Kernel-smoothed histogram on 60 grid points (Silverman bandwidth) to detect true dual peaks
    std = math.sqrt(s2)
    bw = 1.06 * std * (n ** (-0.2))
    grid = np.linspace(float(np.min(x)), float(np.max(x)), 80)
    diff = (grid[:, None] - x[None, :]) / max(bw, 1e-12)
    kde = np.mean(np.exp(-0.5 * diff * diff), axis=1) / (bw * math.sqrt(2.0 * math.pi))
    # Local maxima
    peaks = [i for i in range(1, len(kde) - 1) if kde[i] > kde[i - 1] and kde[i] > kde[i + 1]]
    valley_ratio = 1.0
    has_two = False
    if len(peaks) >= 2:
        # Take two highest separated peaks
        peaks_sorted = sorted(peaks, key=lambda idx: kde[idx], reverse=True)
        p1, p2 = sorted(peaks_sorted[:2])
        if p2 - p1 >= 4:
            valley = float(np.min(kde[p1 : p2 + 1]))
            min_peak = min(float(kde[p1]), float(kde[p2]))
            valley_ratio = valley / max(min_peak, 1e-18)
            has_two = valley_ratio < 0.85
    return {
        "skew": round(skew, 4),
        "kurt": round(kurt, 4),
        "sarle_BC": round(bc, 4),
        "two_peak_valley_ratio": round(valley_ratio, 4),
        "bimodal_peaks": has_two,
        "kde_grid": [round(float(v), 5) for v in grid[::2]],
        "kde_density": [round(float(v), 5) for v in kde[::2]],
    }


def ambjorn_watabiki_collapse(runs_list, dH_bounds=(1.2, 25.0)):
    """Extract independent Hausdorff dimension d_H via Ambjorn-Watabiki shell-volume collapse:
       F_N(x) = n(r; N4) / N4^(1 - 1/d_H)  vs  x = r / N4^(1/d_H)
    Minimizes normalized pairwise L2 residual over overlapping x-support across all N4 in runs_list!
    """
    curves = []
    for r in runs_list:
        N4 = float(np.mean(r["ts_N4"]))
        nr = np.asarray(r["shell_nr"], dtype=np.float64)
        rs = np.arange(len(nr), dtype=np.float64)
        # Keep strictly positive shells r >= 1
        mask = (rs >= 1.0) & (nr > 1e-6 * np.max(nr))
        curves.append((N4, rs[mask], nr[mask]))

    def collapse_loss(dH):
        # Compute scaled (x, F) curves
        scaled = []
        for N4, rs, nr in curves:
            s_x = N4 ** (1.0 / dH)
            s_y = N4 ** (1.0 - 1.0 / dH)
            scaled.append((rs / s_x, nr / s_y))
        # Common overlapping x-range covering the bulk (10% to 90% of smallest xmax)
        x_lo = max(c[0][0] for c in scaled)
        x_hi = min(c[0][-1] for c in scaled)
        if x_hi <= x_lo * 1.1:
            return 1e6
        xg = np.linspace(x_lo, x_hi, 80)
        Fs = np.vstack([np.interp(xg, cx, cy) for cx, cy in scaled])
        mean_F = np.mean(Fs, axis=0)
        denom = float(np.sum(mean_F ** 2))
        if denom < 1e-18:
            return 1e6
        # Relative L2 variance around master curve
        num = float(np.mean(np.sum((Fs - mean_F[None, :]) ** 2, axis=1)))
        return num / denom

    # Coarse grid search + Brent refinement
    grid_dH = np.linspace(dH_bounds[0], dH_bounds[1], 160)
    losses = [collapse_loss(d) for d in grid_dH]
    best_idx = int(np.argmin(losses))
    lo = grid_dH[max(0, best_idx - 2)]
    hi = grid_dH[min(len(grid_dH) - 1, best_idx + 2)]
    opt = minimize_scalar(collapse_loss, bounds=(lo, hi), method="bounded")
    dH_best = float(opt.x)
    loss_best = float(opt.fun)

    # Leave-one-volume-out jackknife on d_H (if >= 4 volumes)
    dH_loo = []
    if len(runs_list) >= 4:
        for drop in range(len(runs_list)):
            sub_curves = [curves[i] for i in range(len(curves)) if i != drop]
            def sub_loss(dH):
                scaled = [(rs / (N4 ** (1.0 / dH)), nr / (N4 ** (1.0 - 1.0 / dH))) for N4, rs, nr in sub_curves]
                xl = max(c[0][0] for c in scaled); xh = min(c[0][-1] for c in scaled)
                if xh <= xl * 1.1: return 1e6
                xg = np.linspace(xl, xh, 80)
                Fs = np.vstack([np.interp(xg, cx, cy) for cx, cy in scaled])
                mf = np.mean(Fs, axis=0)
                return float(np.mean(np.sum((Fs - mf[None, :]) ** 2, axis=1))) / max(float(np.sum(mf ** 2)), 1e-18)
            o_sub = minimize_scalar(sub_loss, bounds=dH_bounds, method="bounded")
            dH_loo.append(float(o_sub.x))
    dH_loo_arr = np.asarray(dH_loo, dtype=np.float64)
    dH_loo_std = float(np.std(dH_loo_arr, ddof=1)) if len(dH_loo_arr) >= 2 else float("nan")
    # Exact delete-1 jackknife SE = sqrt((m-1)/m * sum (theta_i - mean)^2) = ((m-1)/sqrt(m)) * std(ddof=1)
    m_loo = len(dH_loo_arr)
    dH_jk_se = (
        math.sqrt(((m_loo - 1.0) / m_loo) * float(np.sum((dH_loo_arr - np.mean(dH_loo_arr)) ** 2)))
        if m_loo >= 2 else float("nan")
    )

    # Cross-check power laws: <r> ~ N4^(1/d_H) and n_max ~ N4^(1 - 1/d_H)
    N4s = np.array([float(np.mean(r["ts_N4"])) for r in runs_list])
    r_means = np.array([float(np.mean(r["snap_mean_r"])) for r in runs_list])
    n_maxes = np.array([float(np.max(r["shell_nr"])) for r in runs_list])
    slope_r = float(np.polyfit(np.log(N4s), np.log(r_means), 1)[0])
    slope_nmax = float(np.polyfit(np.log(N4s), np.log(n_maxes), 1)[0])
    dH_from_r = (1.0 / slope_r) if slope_r > 0.01 else float("inf")
    dH_from_nmax = (1.0 / max(1e-6, 1.0 - slope_nmax)) if slope_nmax < 0.99 else float("inf")

    return {
        "dH_collapse": round(dH_best, 3),
        "dH_loo_std_ddof1": round(dH_loo_std, 3) if math.isfinite(dH_loo_std) else None,
        "dH_jk_se": round(dH_jk_se, 3) if math.isfinite(dH_jk_se) else None,
        "collapse_rel_L2_rms": round(math.sqrt(loss_best), 4),
        "dH_from_mean_r_scaling": round(dH_from_r, 3) if math.isfinite(dH_from_r) else None,
        "dH_from_nmax_scaling": round(dH_from_nmax, 3) if math.isfinite(dH_from_nmax) else None,
        "slope_mean_r": round(slope_r, 4),
        "slope_nmax": round(slope_nmax, 4),
        "hit_upper_bound": bool(dH_best > dH_bounds[1] - 0.5),
    }


def main():
    data_dir = pathlib.Path(sys.argv[1]) if len(sys.argv) >= 2 else pathlib.Path(__file__).resolve().parent
    raw = json.loads((data_dir / "p18a_edt_raw_trajectories.json").read_text())
    runs = raw["runs"]

    print("====================================================================================")
    print(" EXP 18A DEEP AUDIT: 4D EDT MADRAS-SOKAL tau_int, BINDER U4 & AMBJORN-WATABIKI d_H")
    print("====================================================================================")

    analyzed = []
    for r in runs:
        N0 = np.asarray(r["ts_N0"], dtype=np.float64)
        N4 = np.asarray(r["ts_N4"], dtype=np.float64)
        rho = N0 / N4
        n_samp = len(N0)

        tau_N0, W_N0, neff_N0, conv_N0 = madras_sokal_tau_int(N0)
        tau_N4, W_N4, neff_N4, conv_N4 = madras_sokal_tau_int(N4)
        tau_rho, W_rho, neff_rho, conv_rho = madras_sokal_tau_int(rho)

        # Choose conservative jackknife block size >= max(4, ceil(4 * tau_int(rho)))
        bmin = max(4, int(math.ceil(4.0 * tau_rho)))
        n_blk = max(5, min(20, n_samp // bmin))

        # Stacked array [N0, N4] so chi_N0 and Binder cumulants use identical paired blocks
        pair = np.column_stack([N0, N4])
        chi_N0, chi_N0_se, nb_used = binned_jackknife(
            pair, lambda p: float(np.var(p[:, 0], ddof=1) / np.mean(p[:, 1])), n_blocks=n_blk
        )
        chi_rho, chi_rho_se, _ = binned_jackknife(
            pair, lambda p: float(np.mean(p[:, 1]) * np.var(p[:, 0] / p[:, 1], ddof=1)), n_blocks=n_blk
        )
        # Central-moment kurtosis Binder cumulant U4 = 1 - m4 / (3 * m2^2) (Gaussian = 0, symmetric bimodal -> +2/3)
        def binder_cent(v):
            d = v - np.mean(v)
            m2 = np.mean(d ** 2)
            return float(1.0 - np.mean(d ** 4) / max(3.0 * m2 * m2, 1e-30))
        # Challa-Landau-Binder raw-moment V4 = 1 - <x^4> / (3 <x^2>^2)
        def binder_raw(v):
            m2 = np.mean(v ** 2)
            return float(1.0 - np.mean(v ** 4) / max(3.0 * m2 * m2, 1e-30))

        U4_rho, U4_rho_se, _ = binned_jackknife(rho, binder_cent, n_blocks=n_blk)
        U4_N0, U4_N0_se, _   = binned_jackknife(N0, binder_cent, n_blocks=n_blk)
        V4_rho, V4_rho_se, _ = binned_jackknife(rho, binder_raw, n_blocks=n_blk)

        # Binned jackknife on per-snapshot spectral dimension d_S(sigma = 20, 50, 100)
        snaps = np.asarray(r["snap_dS"], dtype=np.float64)  # shape (n_snaps, 4) -> [6, 20, 50, 100]
        dS_stats = {}
        for idx, sig in enumerate([6, 20, 50, 100]):
            vals = snaps[:, idx]
            m_val, se_val, _ = binned_jackknife(vals, np.mean, n_blocks=min(10, max(4, len(vals) // 2)))
            dS_stats[f"dS_{sig}"] = round(m_val, 4)
            dS_stats[f"dS_{sig}_se"] = round(se_val, 4)

        bimod = bimodality_diagnostics(rho)
        smr = np.asarray(r["snap_mean_r"], dtype=np.float64)
        if len(smr) >= 4 and np.std(smr[:-1]) > 1e-12 and np.std(smr[1:]) > 1e-12:
            r_lag1 = float(np.corrcoef(smr[:-1], smr[1:])[0, 1])
        else:
            r_lag1 = 0.0
        half_r = max(1, len(smr) // 2)
        r_half_drift = float(np.mean(smr[half_r:]) - np.mean(smr[:half_r]))
        rec = {
            "label": r["label"], "phase_tag": r["phase_tag"],
            "kappa2": r["kappa2"], "N4_target": r["N4_target"],
            "n_samples": n_samp, "steps_per_sample": r["steps_per_sample"],
            "mean_N4": round(float(np.mean(N4)), 2),
            "std_N4": round(float(np.std(N4, ddof=1)), 2),
            "mean_N0_over_N4": round(float(np.mean(rho)), 5),
            "chi4_final": r["chi4_final"], "bad_tets_final": r["bad_tets_final"],
            "max_prob_err": r["max_prob_err"],
            "madras_sokal": {
                "tau_int_N0_samples": round(tau_N0, 2), "W_N0": W_N0, "N_eff_N0": round(neff_N0, 1), "conv_N0": conv_N0,
                "tau_int_N4_samples": round(tau_N4, 2), "W_N4": W_N4, "N_eff_N4": round(neff_N4, 1), "conv_N4": conv_N4,
                "tau_int_rho_samples": round(tau_rho, 2), "W_rho": W_rho, "N_eff_rho": round(neff_rho, 1), "conv_rho": conv_rho,
                "tau_int_rho_sweeps_N4": round(tau_rho * r["steps_per_sample"] / r["N4_target"], 1),
            },
            "jackknife_n_blocks": nb_used,
            "chi_N0": round(chi_N0, 4), "chi_N0_se": round(chi_N0_se, 4),
            "chi_rho": round(chi_rho, 4), "chi_rho_se": round(chi_rho_se, 4),
            "binder_U4_rho": round(U4_rho, 4), "binder_U4_rho_se": round(U4_rho_se, 4),
            "binder_U4_N0": round(U4_N0, 4), "binder_U4_N0_se": round(U4_N0_se, 4),
            "binder_V4_rho": round(V4_rho, 6), "binder_V4_rho_se": round(V4_rho_se, 6),
            "bimodality": bimod,
            "mean_r": round(float(np.mean(smr)), 3),
            "snap_mean_r_lag1_autocorr": round(r_lag1, 4),
            "snap_mean_r_half_split_drift": round(r_half_drift, 3),
            "max_diam": r["max_diam"],
            "spectral_dim": dS_stats,
        }
        analyzed.append(rec)
        print(f"  {r['label']:18s} | N0/N4={rec['mean_N0_over_N4']:.4f} | tau(rho)={tau_rho:5.1f} (Neff={neff_rho:5.1f}, nb={nb_used:2d}) "
              f"| chiN0={chi_N0:6.3f}+-{chi_N0_se:5.3f} | U4={U4_rho:+.3f}+-{U4_rho_se:.3f} (BC={bimod['sarle_BC']:.3f}) "
              f"| dS(100)={dS_stats['dS_100']:.3f}+-{dS_stats['dS_100_se']:.3f} | r_lag1={r_lag1:+.3f}")

    # Ambjorn-Watabiki shell-volume scaling collapse by phase
    print("\n--- Ambjorn-Watabiki Shell-Volume Scaling Collapse for Independent Hausdorff Dimension d_H ---")
    collapse = {}
    for ptag, bounds in [("bp", (1.2, 6.0)), ("transition", (1.5, 16.0)), ("crumpled", (2.0, 25.0))]:
        subset = [r for r in runs if r["phase_tag"] == ptag]
        subset.sort(key=lambda x: x["N4_target"])
        aw = ambjorn_watabiki_collapse(subset, dH_bounds=bounds)
        collapse[ptag] = aw
        print(f"  Phase={ptag:10s} (N4=800..6400) | AW collapse d_H = {aw['dH_collapse']:.3f} (JK SE={aw['dH_jk_se']}, LOO std={aw['dH_loo_std_ddof1']}, L2 rms={aw['collapse_rel_L2_rms']:.4f}) "
              f"| from <r>: {aw['dH_from_mean_r_scaling']} | from n_max: {aw['dH_from_nmax_scaling']}")

    # Transition FSS summary (chi_N0 scaling exponent gamma/nu*d_H ~ 1 for first-order!)
    trans_runs = sorted([a for a in analyzed if a["phase_tag"] == "transition"], key=lambda x: x["N4_target"])
    t_N4 = np.array([a["mean_N4"] for a in trans_runs])
    t_chi = np.array([a["chi_N0"] for a in trans_runs])
    t_chi_rho = np.array([a["chi_rho"] for a in trans_runs])
    alpha_chi = float(np.polyfit(np.log(t_N4), np.log(np.maximum(t_chi, 1e-6)), 1)[0])
    alpha_chi_rho = float(np.polyfit(np.log(t_N4), np.log(np.maximum(t_chi_rho, 1e-6)), 1)[0])

    # Bracket scan at N4=1600 to check pseudocritical peak location
    br_runs = sorted([a for a in analyzed if a["N4_target"] == 1600 and a["phase_tag"] in ("bracket", "transition")],
                     key=lambda x: x["kappa2"])
    peak_br = max(br_runs, key=lambda x: x["chi_rho"])
    print(f"\n--- Transition Order Diagnostics (kappa2 = 0.70, N4 = 800..6400) ---")
    print(f"  N4=1600 peak susceptibility bracket: peak at kappa2 = {peak_br['kappa2']:.2f} "
          f"(chi_rho={peak_br['chi_rho']:.3f}+-{peak_br['chi_rho_se']:.3f}, U4={peak_br['binder_U4_rho']:+.3f}, BC={peak_br['bimodality']['sarle_BC']:.3f})")
    print(f"  Fixed-k2=0.70 FSS susceptibility slopes: chi_N0 ~ N4^{alpha_chi:.3f}, chi_rho ~ N4^{alpha_chi_rho:.3f}")
    print(f"  NOTE (candid): First-order signature requires BOTH U4 > 0 / bimodality at pseudocritical kappa2_c(N4) "
          f"AND chi_peak ~ N4^1; fixed kappa2=0.70 misses shifting kappa2_c(N4) as N4 grows!")

    payload = {
        "module": "18A_Deep_4D_EDT_StatMech_Autocorr_Binder_AW",
        "engine_elapsed_s": raw["elapsed_s"],
        "ensembles": analyzed,
        "ambjorn_watabiki_collapse": collapse,
        "transition_order_summary": {
            "N4_1600_bracket_peak_kappa2": peak_br["kappa2"],
            "N4_1600_bracket_peak_chi_rho": peak_br["chi_rho"],
            "N4_1600_bracket_peak_U4_rho": peak_br["binder_U4_rho"],
            "N4_1600_bracket_peak_sarle_BC": peak_br["bimodality"]["sarle_BC"],
            "fixed_k070_chi_N0_scaling_exp": round(alpha_chi, 3),
            "fixed_k070_chi_rho_scaling_exp": round(alpha_chi_rho, 3),
            "min_N_eff_across_all_16": min(a["madras_sokal"]["N_eff_rho"] for a in analyzed),
            "max_tau_int_rho_samples": max(a["madras_sokal"]["tau_int_rho_samples"] for a in analyzed),
        },
        "audit_verdict": {
            "all_16_topology_chi4_eq_2_zero_bad_tets": all(a["chi4_final"] == 2 and a["bad_tets_final"] == 0 for a in analyzed),
            "all_16_spectral_prob_conserved_lt_1e12": all(a["max_prob_err"] < 1e-12 for a in analyzed),
            "bp_aw_hausdorff_near_2_strict_0p25": abs(collapse["bp"]["dH_collapse"] - 2.0) < 0.25,
            "bp_aw_hausdorff_within_1sigma_jk": bool(
                collapse["bp"]["dH_jk_se"] is not None and abs(collapse["bp"]["dH_collapse"] - 2.0) < collapse["bp"]["dH_jk_se"]
            ),
            "crumpled_aw_hausdorff_large_gt_4": collapse["crumpled"]["dH_collapse"] > 4.0,
            "bp_dS_100_consistent_with_4_over_3": abs(next(a for a in analyzed if a["label"] == "BP_N6400")["spectral_dim"]["dS_100"] - 4.0 / 3.0) < 0.15,
        },
    }
    out_path = data_dir / "p18a_deep_statmech_results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved -> {out_path}")
    print("Audit gates:", payload["audit_verdict"])


if __name__ == "__main__":
    main()
