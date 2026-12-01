#!/usr/bin/env python3
"""
Exp 18B Analysis: Zero-Background-Subtraction 2-Mesh P2-FEM Richardson Extraction
of Multi-Spin 4D Euclidean Schwarzschild (S^2 x D^2) Heat-Kernel Coefficients
(s = 0, 1/2, 1_vec, 1_Maxwell, 2_graviton) and Full SM + Gravity Sen c_log = +37/24.

Reads raw C++20 Talbot-contour P2-FEM traces:
  - exp18b_schw_n80.json, exp18b_schw_n160.json
  - exp18b_flat_n80.json, exp18b_flat_n160.json
and writes compact audited summary:
  - exp18b_multispin_results.json

Run with:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 exp18b_multispin_analyze.py [data_dir]
"""
import json
import math
import pathlib
import sys
import numpy as np


SPINS = [
    ("scalar",  "Spin-0 Real Scalar",     1, +1.0 / 45.0,    "+1/45"),
    ("dirac",   "Spin-1/2 Dirac (4-c)",   4, -7.0 / 90.0,    "-7/90"),
    ("vec",     "Spin-1 Vector (4-c)",    4, -11.0 / 45.0,   "-11/45"),
    ("maxwell", "Spin-1 Maxwell (phys)",  2, -13.0 / 45.0,   "-13/45"),
    ("grav",    "Spin-2 Graviton (phys)", 2, +212.0 / 45.0,  "+212/45"),
]

# Physical Sen (2012) bulk c_log = (1/2) * (n_S*B4_s - n_D*B4_D + n_V*B4_M + n_G*B4_G)
CLOG_COMBOS = [
    ("pure_gravity",          "Pure Gravity (s=2)",             dict(scalar=0, dirac=0.0,  maxwell=0,  grav=1), +106.0 / 45.0,  "+106/45"),
    ("grav_photon",           "Gravity + Photon (IR)",          dict(scalar=0, dirac=0.0,  maxwell=1,  grav=1), +199.0 / 90.0,  "+199/90"),
    ("grav_photon_3nu",       "Gravity + Photon + 3 Weyl nu",   dict(scalar=0, dirac=1.5,  maxwell=1,  grav=1), +817.0 / 360.0, "+817/360"),
    ("full_sm_plus_gravity",  "Full Massless SM + Gravity",     dict(scalar=4, dirac=22.5, maxwell=12, grav=1), +37.0 / 24.0,   "+37/24"),
]


def fit_t2K(t_vals, k_vals, mode="RF-deg3"):
    """Uniform polynomial least-squares fit to t^2 * K(t) = a0 + [a2*t] + a4*t^2 + a6*t^3 + [a8*t^4]."""
    t = np.asarray(t_vals, dtype=np.float64)
    y = (t * t) * np.asarray(k_vals, dtype=np.float64)
    if mode == "RF-deg3":
        cols = [np.ones_like(t), t * t, t ** 3]
        idx_a4 = 1
    elif mode == "RF-deg4":
        cols = [np.ones_like(t), t * t, t ** 3, t ** 4]
        idx_a4 = 1
    elif mode == "FREE-deg3":
        cols = [np.ones_like(t), t, t * t, t ** 3]
        idx_a4 = 2
    else:
        raise ValueError(mode)
    A = np.column_stack(cols)
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    resid = float(np.max(np.abs(A @ coef - y)))
    out = {"a0": float(coef[0]), "a4": float(coef[idx_a4]), "max_t2K_resid": resid}
    if mode == "FREE-deg3":
        out["a2"] = float(coef[1])
    return out


def load_pair(data_dir, geom):
    d80 = json.loads((data_dir / f"exp18b_{geom}_n80.json").read_text())
    d160 = json.loads((data_dir / f"exp18b_{geom}_n160.json").read_text())
    x80 = np.array(d80["x_grid"], dtype=np.float64)
    x160 = np.array(d160["x_grid"], dtype=np.float64)
    mesh_diff = float(np.max(np.abs(x160[::2] - x80)))
    assert mesh_diff < 1e-11, f"Non-nested mesh for {geom}: {mesh_diff}"
    v80 = np.array(d80["elem_vol4"], dtype=np.float64)
    v160 = np.array(d160["elem_vol4"], dtype=np.float64)
    vol_diff = float(np.max(np.abs((v160[0::2] + v160[1::2]) - v80)))
    assert vol_diff < 1e-8, f"Volume mismatch for {geom}: {vol_diff}"
    assert d80["t_vals"] == d160["t_vals"], "t_vals mismatch"
    return d80, d160, mesh_diff, vol_diff


def richardson_elem_traces(d80, d160):
    """Returns dict[spin] -> (K_80, K_160_paired, K_rich) each shape (n_t, 80)."""
    out = {}
    for key, _, _, _, _ in SPINS:
        k80 = np.array(d80[f"elem_tr_{key}"], dtype=np.float64)
        k160 = np.array(d160[f"elem_tr_{key}"], dtype=np.float64)
        k160_p = k160[:, 0::2] + k160[:, 1::2]
        k_rich = (16.0 * k160_p - k80) / 15.0
        out[key] = (k80, k160_p, k_rich)
    return out


def main():
    data_dir = pathlib.Path(sys.argv[1]) if len(sys.argv) >= 2 else pathlib.Path(".")
    s80, s160, sm_diff, sv_diff = load_pair(data_dir, "schw")
    f80, f160, fm_diff, fv_diff = load_pair(data_dir, "flat")

    t_vals = np.array(s80["t_vals"], dtype=np.float64)
    t_sub_mask = t_vals >= 0.062  # 7-pt sensitivity subset
    x_grid = np.array(s80["x_grid"], dtype=np.float64)
    r_grid = 1.0 + x_grid * x_grid
    rmid_s = np.array(s80["elem_rmid"], dtype=np.float64)
    rmid_f = np.array(f80["elem_rmid"], dtype=np.float64)
    vol4_s = np.array(s80["elem_vol4"], dtype=np.float64)
    vol4_f = np.array(f80["elem_vol4"], dtype=np.float64)
    n_elem = len(rmid_s)

    # Exact element Weyl curvature fraction: int_e C^2 dV_4 / int_{full S^2 x D^2} C^2 dV_4 = (1/r_lo^3 - 1/r_hi^3)
    elem_weyl_frac = np.array([1.0 / (r_grid[e] ** 3) - 1.0 / (r_grid[e + 1] ** 3) for e in range(n_elem)])

    # Primary curved region: smooth horizon-inclusive S^2 x D^2 interior r in [1.0, 2.52] (93.76% of total curvature!)
    # Secondary off-horizon shell-scaling region: r in [1.46, 2.52] (18 shells spanning 22x change in C^2 = 12/r^6)
    # Volume-matched flat R^3 x S^1 deep interior null control: r in [2.75, 3.30] (strictly < r_safe = 1.12 * r_cut_est = 4.032)
    r_safe_flat = float(f80["r_cut_est"]) * 1.12
    hor_mask = rmid_s <= 2.52
    shell_mask = (rmid_s >= 1.46) & (rmid_s <= 2.52)
    flat_mask = (rmid_f >= 2.75) & (rmid_f <= 3.30)

    weyl_frac_hor = float(np.sum(elem_weyl_frac[hor_mask]))
    weyl_frac_shell = float(np.sum(elem_weyl_frac[shell_mask]))
    vol4_hor = float(np.sum(vol4_s[hor_mask]))
    vol4_flat = float(np.sum(vol4_f[flat_mask]))

    schw_tr = richardson_elem_traces(s80, s160)
    flat_tr = richardson_elem_traces(f80, f160)

    print("===============================================================================")
    print(" EXP 18B: ZERO-BACKGROUND-SUBTRACTION MULTI-SPIN 4D SCHWARZSCHILD (P2-FEM)")
    print("===============================================================================")
    print(f"Nested mesh audit:  schw dx={sm_diff:.2e}, dV={sv_diff:.2e} | flat dx={fm_diff:.2e}, dV={fv_diff:.2e}")
    print(f"Primary Schw region: r in [1.000, 2.520] ({int(hor_mask.sum())} elems, {weyl_frac_hor*100:.2f}% total Weyl C^2, V4={vol4_hor:.2f})")
    print(f"Shell-profile zone:  r in [1.485, 2.488] ({int(shell_mask.sum())} elems, {weyl_frac_shell*100:.2f}% total Weyl C^2)")
    print(f"Flat null interior:  r in [{rmid_f[flat_mask][0]:.4f}, {rmid_f[flat_mask][-1]:.4f}] ({int(flat_mask.sum())} elems, V4={vol4_flat:.2f}, strictly < r_safe={r_safe_flat:.3f})\n")

    spin_results = {}
    radial_profiles = {}

    for key, label, dof, b4_exact, frac_str in SPINS:
        k80_s, k160_s, kr_s = schw_tr[key]
        _, _, kr_f = flat_tr[key]

        y80 = np.sum(k80_s[:, hor_mask], axis=1)
        y160 = np.sum(k160_s[:, hor_mask], axis=1)
        yr_hor = np.sum(kr_s[:, hor_mask], axis=1)
        yr_sh = np.sum(kr_s[:, shell_mask], axis=1)
        yr_fl = np.sum(kr_f[:, flat_mask], axis=1)

        f80_fit = fit_t2K(t_vals, y80, "RF-deg3")
        f160_fit = fit_t2K(t_vals, y160, "RF-deg3")
        rf3 = fit_t2K(t_vals, yr_hor, "RF-deg3")
        rf4 = fit_t2K(t_vals, yr_hor, "RF-deg4")
        free3 = fit_t2K(t_vals, yr_hor, "FREE-deg3")
        rf3_t62 = fit_t2K(t_vals[t_sub_mask], yr_hor[t_sub_mask], "RF-deg3")
        free3_t62 = fit_t2K(t_vals[t_sub_mask], yr_hor[t_sub_mask], "FREE-deg3")
        sh_rf3 = fit_t2K(t_vals, yr_sh, "RF-deg3")
        fl_rf3 = fit_t2K(t_vals, yr_fl, "RF-deg3")

        b4_80 = f80_fit["a4"] / weyl_frac_hor
        b4_160 = f160_fit["a4"] / weyl_frac_hor
        b4_rf3 = rf3["a4"] / weyl_frac_hor
        b4_rf4 = rf4["a4"] / weyl_frac_hor
        b4_free3 = free3["a4"] / weyl_frac_hor
        b4_rf3_t62 = rf3_t62["a4"] / weyl_frac_hor
        b4_free3_t62 = free3_t62["a4"] / weyl_frac_hor
        b4_sh_rf3 = sh_rf3["a4"] / weyl_frac_shell

        a0_exact = dof * vol4_hor / (16.0 * math.pi * math.pi)
        a0_err_pct = abs(rf3["a0"] - a0_exact) / a0_exact * 100.0
        flat_a4 = fl_rf3["a4"]
        flat_snr = abs(rf3["a4"]) / max(abs(flat_a4), 1e-18)

        # Shell-by-shell local Weyl density profile across 18 off-horizon shells r in [1.485, 2.488]
        shell_rows = []
        for e in np.where(shell_mask)[0]:
            fe = fit_t2K(t_vals, kr_s[:, e], "RF-deg3")
            b4_loc = fe["a4"] / elem_weyl_frac[e]
            c2_mid = 12.0 / (rmid_s[e] ** 6)
            shell_rows.append({
                "elem": int(e),
                "r_mid": round(float(rmid_s[e]), 5),
                "C2_mid": round(float(c2_mid), 6),
                "a4_elem": float(fe["a4"]),
                "a4_exact_elem": float(b4_exact * elem_weyl_frac[e]),
                "b4_local": round(float(b4_loc), 6),
                "rel_err_pct": round(abs(b4_loc - b4_exact) / abs(b4_exact) * 100.0, 3),
            })
        radial_profiles[key] = shell_rows
        r_corr = float(np.corrcoef([r["a4_elem"] for r in shell_rows], [r["a4_exact_elem"] for r in shell_rows])[0, 1])

        spin_results[key] = {
            "label": label,
            "dof": dof,
            "exact_fraction": frac_str,
            "b4_exact": round(b4_exact, 8),
            "convergence_RF_deg3": {
                "n80": round(b4_80, 6),
                "n160": round(b4_160, 6),
                "richardson_80_160": round(b4_rf3, 6),
                "err_n80_pct": round(abs(b4_80 - b4_exact) / abs(b4_exact) * 100.0, 3),
                "err_n160_pct": round(abs(b4_160 - b4_exact) / abs(b4_exact) * 100.0, 3),
                "err_rich_pct": round(abs(b4_rf3 - b4_exact) / abs(b4_exact) * 100.0, 3),
            },
            "RF_deg3": round(b4_rf3, 6),
            "RF_deg3_err_pct": round(abs(b4_rf3 - b4_exact) / abs(b4_exact) * 100.0, 3),
            "RF_deg4": round(b4_rf4, 6),
            "RF_deg4_err_pct": round(abs(b4_rf4 - b4_exact) / abs(b4_exact) * 100.0, 3),
            "FREE_deg3": round(b4_free3, 6),
            "FREE_deg3_err_pct": round(abs(b4_free3 - b4_exact) / abs(b4_exact) * 100.0, 3),
            "FREE_a2_ricci_flat_check": float(free3["a2"]),
            "RF_deg3_t062": round(b4_rf3_t62, 6),
            "RF_deg3_t062_err_pct": round(abs(b4_rf3_t62 - b4_exact) / abs(b4_exact) * 100.0, 3),
            "FREE_deg3_t062": round(b4_free3_t62, 6),
            "FREE_deg3_t062_err_pct": round(abs(b4_free3_t62 - b4_exact) / abs(b4_exact) * 100.0, 3),
            "off_horizon_shells_RF_deg3": round(b4_sh_rf3, 6),
            "off_horizon_shells_RF_deg3_err_pct": round(abs(b4_sh_rf3 - b4_exact) / abs(b4_exact) * 100.0, 3),
            "weyl_volume_a0_err_pct": round(a0_err_pct, 6),
            "flat_null_a4_raw": float(flat_a4),
            "flat_null_a4_per_V4": float(flat_a4 / vol4_flat),
            "flat_null_snr": round(float(flat_snr), 1),
            "shell_weyl_pearson_r": round(r_corr, 7),
        }

        print(f"  {label:22s} ({frac_str:>7s}={b4_exact:+.6f}) | "
              f"n80={b4_80:+.4f}->n160={b4_160:+.5f}->Rich RF3={b4_rf3:+.6f} ({spin_results[key]['RF_deg3_err_pct']:.2f}%) | "
              f"FREE3={b4_free3:+.6f} ({spin_results[key]['FREE_deg3_err_pct']:.2f}%) | "
              f"FlatSNR={flat_snr:,.0f}:1 | r(C^2)={r_corr:.6f}")

    # Physical Sen c_log combinations computed directly from raw combined traces (ZERO background subtraction)
    print("\n--- Physical Sen c_log Bulk Combinations (Direct Combined Trace, Zero Background Subtraction) ---")
    clog_results = {}
    for cid, cname, weights, exact_val, frac_str in CLOG_COMBOS:
        y_hor = np.zeros_like(t_vals)
        y_fl = np.zeros_like(t_vals)
        for sp, mult in weights.items():
            if mult == 0:
                continue
            sgn = -1.0 if sp == "dirac" else +1.0
            _, _, kr_s = schw_tr[sp]
            _, _, kr_f = flat_tr[sp]
            y_hor += 0.5 * sgn * mult * np.sum(kr_s[:, hor_mask], axis=1)
            y_fl += 0.5 * sgn * mult * np.sum(kr_f[:, flat_mask], axis=1)

        f_rf3 = fit_t2K(t_vals, y_hor, "RF-deg3")
        f_rf4 = fit_t2K(t_vals, y_hor, "RF-deg4")
        f_free3 = fit_t2K(t_vals, y_hor, "FREE-deg3")
        f_rf3_t62 = fit_t2K(t_vals[t_sub_mask], y_hor[t_sub_mask], "RF-deg3")
        f_fl = fit_t2K(t_vals, y_fl, "RF-deg3")

        c_rf3 = f_rf3["a4"] / weyl_frac_hor
        c_rf4 = f_rf4["a4"] / weyl_frac_hor
        c_free3 = f_free3["a4"] / weyl_frac_hor
        c_rf3_t62 = f_rf3_t62["a4"] / weyl_frac_hor
        snr_c = abs(f_rf3["a4"]) / max(abs(f_fl["a4"]), 1e-18)

        clog_results[cid] = {
            "label": cname,
            "field_content": weights,
            "exact_fraction": frac_str,
            "exact_value": round(exact_val, 8),
            "RF_deg3": round(c_rf3, 6),
            "RF_deg3_err_pct": round(abs(c_rf3 - exact_val) / abs(exact_val) * 100.0, 3),
            "RF_deg4": round(c_rf4, 6),
            "RF_deg4_err_pct": round(abs(c_rf4 - exact_val) / abs(exact_val) * 100.0, 3),
            "FREE_deg3": round(c_free3, 6),
            "FREE_deg3_err_pct": round(abs(c_free3 - exact_val) / abs(exact_val) * 100.0, 3),
            "RF_deg3_t062": round(c_rf3_t62, 6),
            "RF_deg3_t062_err_pct": round(abs(c_rf3_t62 - exact_val) / abs(exact_val) * 100.0, 3),
            "flat_null_a4_raw": float(f_fl["a4"]),
            "flat_null_snr": round(float(snr_c), 1),
        }
        print(f"  {cname:30s} ({frac_str:>8s}={exact_val:+.6f}) | "
              f"RF3={c_rf3:+.6f} ({clog_results[cid]['RF_deg3_err_pct']:.3f}%) | "
              f"FREE3={c_free3:+.6f} ({clog_results[cid]['FREE_deg3_err_pct']:.3f}%) | "
              f"RF3(t>=.062)={c_rf3_t62:+.6f} ({clog_results[cid]['RF_deg3_t062_err_pct']:.3f}%) | "
              f"FlatSNR={snr_c:,.0f}:1")

    payload = {
        "experiment": "18B_4D_Schwarzschild_MultiSpin_P2FEM_Richardson",
        "method": "Zero-background-subtraction 2-mesh P2-FEM (n=80 -> 160) Richardson extrapolation + complex banded LDL^T Takahashi-Talbot contour",
        "solver_metadata": {
            "x_max": s80["x_max"],
            "r_cut_est": s80["r_cut_est"],
            "lam_cut": s80["lam_cut"],
            "N_quad": s80["N_quad"],
            "schw_b_tasks": s80["b_tasks"],
            "schw_f_tasks": s80["f_tasks"],
            "flat_b_tasks": f80["b_tasks"],
            "flat_f_tasks": f80["f_tasks"],
            "elapsed_s_schw_n80": s80["elapsed_s"],
            "elapsed_s_schw_n160": s160["elapsed_s"],
            "elapsed_s_flat_n80": f80["elapsed_s"],
            "elapsed_s_flat_n160": f160["elapsed_s"],
            "nested_mesh_max_dx": max(sm_diff, fm_diff),
            "nested_mesh_max_dV": max(sv_diff, fv_diff),
            "t_vals": s80["t_vals"],
            "primary_region": "horizon-inclusive r in [1.000, 2.520]",
            "primary_n_elems": int(hor_mask.sum()),
            "primary_weyl_frac": round(weyl_frac_hor, 8),
            "primary_vol4": round(vol4_hor, 4),
            "shell_profile_r_range": [round(float(rmid_s[shell_mask][0]), 5), round(float(rmid_s[shell_mask][-1]), 5)],
            "flat_null_r_range": [round(float(rmid_f[flat_mask][0]), 5), round(float(rmid_f[flat_mask][-1]), 5)],
            "flat_null_vol4": round(vol4_flat, 4),
        },
        "spin_sectors": spin_results,
        "sen_clog_combinations": clog_results,
        "radial_weyl_profiles": radial_profiles,
        "audit_summary": {
            "max_spin_RF_deg3_err_pct": max(v["RF_deg3_err_pct"] for v in spin_results.values()),
            "max_spin_RF_deg3_t062_err_pct": max(v["RF_deg3_t062_err_pct"] for v in spin_results.values()),
            "max_spin_FREE_deg3_err_pct": max(v["FREE_deg3_err_pct"] for v in spin_results.values()),
            "min_flat_null_snr": min(v["flat_null_snr"] for v in spin_results.values()),
            "min_shell_weyl_pearson_r": min(v["shell_weyl_pearson_r"] for v in spin_results.values()),
            "sm_plus_gravity_RF_deg3_err_pct": clog_results["full_sm_plus_gravity"]["RF_deg3_err_pct"],
            "sm_plus_gravity_FREE_deg3_err_pct": clog_results["full_sm_plus_gravity"]["FREE_deg3_err_pct"],
            "all_spins_sub_1pct_RF3": all(v["RF_deg3_err_pct"] < 1.0 for v in spin_results.values()),
        },
    }
    out_path = data_dir / "exp18b_multispin_results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
