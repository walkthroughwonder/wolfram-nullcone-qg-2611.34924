#!/usr/bin/env python3
"""
Phase 18B Deep Specialist Audit:
  1. True 3-mesh nested refinement (n = 40, 80, 160; matched x_max = 2.2, r_cut_est = 3.6
     so r_safe = 4.032 strictly encloses flat_mask r in [2.75, 3.30]!) run fresh from
     wolfram_schwarzschild_multispin.cpp for BOTH Schwarzschild and flat R^3 x S^1.
  2. Separate observed convergence order p_obs = log2(|K40-K80|/|K80-K160|) and Roache GCI
     for:
       - Horizon bolt element (e = 0, containing the x = 0 conical bolt!)
       - Smooth interior shells (e >= 1, r in [1.01, 2.52], plus shell-by-shell spot checks)
       - Full horizon-inclusive bulk and flat R^3 x S^1 interior
     across ALL 5 spins (scalar, dirac, vec, maxwell, grav) + Full SM+Gravity Sen S_mixed.
     (Candidly reports any degraded bolt order without hiding it!)
  3. Systematic sweeps of x_max (at exact constant proper-distance ds) and fit windows
     [t_min, t_max] + polynomial models (RF-deg3, RF-deg4, FREE-deg3), reporting
     B_4 +- sigma_disc +- sigma_fit with explicit mixed-ensemble S_mixed labels.
  4. Negative spin-structure control: flips Dirac from physical anti-periodic m in Z + 1/2
     to unphysical periodic m in Z on D^2 (via minimal patch to fermion Matsubara loop),
     proving bolt regularity / e=0 convergence and B_4 = -7/90 break cleanly while flat
     R^3 x S^1 (non-contractible S^1) stays null!

Run with:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 v3_pachner_hunt/exp18b_deep_3mesh_audit.py [out_dir]
"""
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np

RB_V3 = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(RB_V3))
import exp18b_multispin_analyze as e18b


def build_periodic_dirac_cpp(src_path: pathlib.Path, dst_path: pathlib.Path):
    """Create a minimal single-purpose negative-control C++20 variant flipping ONLY
    Dirac Matsubara quantization from anti-periodic m in Z+1/2 to unphysical periodic m in Z."""
    src = src_path.read_text()
    old_loop = """    for (int k = 0; k <= m_max; ++k) {
        int m2 = 2 * k + 1; // m = k + 1/2
        double meff = std::max(0.0, 0.5 * double(m2) - 0.5);
        double m_term = (meff * meff) / (B_max * B_max);
        for (int kap = 1; kap <= l_max + 1; ++kap) {
            double k_term = double((kap - 1) * kap) / (r_safe * r_safe);
            double lb = m_term + k_term;
            if (lb <= lam_cut) f_tasks.push_back({m2, kap, lb});
        }
    }"""
    new_loop = """    for (int k = 0; k <= m_max; ++k) {
        int m2 = 2 * k; // NEGATIVE CONTROL: unphysical periodic Dirac m in Z on D^2!
        double meff = std::max(0.0, 0.5 * double(m2) - 0.5);
        double m_term = (meff * meff) / (B_max * B_max);
        for (int kap = 1; kap <= l_max + 1; ++kap) {
            double k_term = double((kap - 1) * kap) / (r_safe * r_safe);
            double lb = m_term + k_term;
            if (lb <= lam_cut) f_tasks.push_back({m2, kap, lb});
        }
    }"""
    assert old_loop in src, "Expected fermion task loop not found"
    old_deg = """            // Weight: 2 (for +-m) * 2 (for +-kappa S^2 eigenspinors) * 2*kap (degeneracy per sign) = 8*kap
            double deg = 8.0 * double(kap);"""
    new_deg = """            // Periodic m=0 has 1 Matsubara mode (deg=4*kap); m>=1 has +-m (deg=8*kap)
            double deg = (m2 == 0 ? 4.0 : 8.0) * double(kap);"""
    assert old_deg in src, "Expected fermion degeneracy line not found"
    # Note: in eval_pot for SEC_DIRAC with m2 == 0, m2*r^2 - 1 = -1 and m2*r^2 + 1 = +1 (no m2==1 branch needed),
    # and in sector_info spins2 = {-1, +1} so m2 = 0, 2, 4... NEVER equals spins2[c] => Dirichlet at bolt x=0!
    patched = src.replace(old_loop, new_loop, 1).replace(old_deg, new_deg, 1)
    dst_path.write_text(patched)


def proper_s(x: float) -> float:
    return x * math.sqrt(1.0 + x * x) + math.asinh(x)


def inv_proper_s(s_target: float) -> float:
    x = max(0.1, 0.5 * s_target)
    for _ in range(40):
        x -= (proper_s(x) - s_target) / (2.0 * math.sqrt(1.0 + x * x))
    return x


def three_mesh_gci_metrics(k40, k80, k160, t_vals, wf, fit_mode="RF-deg3"):
    """Compute exact 3-mesh p_obs & Roache GCI on raw trace K(t=0.072) AND on extracted a4/wf."""
    idx_t = 3  # t = 0.072
    d12_K = abs(float(k40[idx_t] - k80[idx_t]))
    d23_K = abs(float(k80[idx_t] - k160[idx_t]))
    p_K = math.log(d12_K / max(d23_K, 1e-30)) / math.log(2.0) if d12_K > 1e-30 else float("nan")
    gci_K_12 = 1.25 * d12_K / max(2.0 ** max(0.5, min(6.0, p_K)) - 1.0, 1e-12) if math.isfinite(p_K) else float("nan")
    gci_K_23 = 1.25 * d23_K / max(2.0 ** max(0.5, min(6.0, p_K)) - 1.0, 1e-12) if math.isfinite(p_K) else float("nan")
    # Roache asymptotic-range ratio using FORMAL order p_formal = 4 (non-tautological; = 1.0 iff p_obs == 4.0!)
    ar_K_formal_p4 = gci_K_12 / max((2.0 ** 4.0) * gci_K_23, 1e-30) if math.isfinite(p_K) else float("nan")

    # Also check ALL 9 t-values median/min p_obs(K) so we don't cherry-pick one t!
    p_all_t = []
    for it in range(len(t_vals)):
        a = abs(float(k40[it] - k80[it]))
        b = abs(float(k80[it] - k160[it]))
        if a > 1e-15 and b > 1e-15:
            p_all_t.append(math.log(a / b) / math.log(2.0))

    b40  = e18b.fit_t2K(t_vals, k40,  fit_mode)["a4"] / wf
    b80  = e18b.fit_t2K(t_vals, k80,  fit_mode)["a4"] / wf
    b160 = e18b.fit_t2K(t_vals, k160, fit_mode)["a4"] / wf
    d12_B = abs(b40 - b80)
    d23_B = abs(b80 - b160)
    p_B = math.log(d12_B / max(d23_B, 1e-30)) / math.log(2.0) if d12_B > 1e-30 else float("nan")
    p_cl = max(0.5, min(6.0, p_B)) if math.isfinite(p_B) else 4.0
    gci_B_23 = 1.25 * d23_B / (2.0 ** p_cl - 1.0)
    b_rich_40_80  = (16.0 * b80 - b40) / 15.0
    b_rich_80_160 = (16.0 * b160 - b80) / 15.0
    # Richardson-level GCI (conservative p=4 on Rich(40->80) vs Rich(80->160))
    u_disc_rich_p4 = 1.25 * abs(b_rich_80_160 - b_rich_40_80) / 15.0
    u_disc_rich_p6 = 1.25 * abs(b_rich_80_160 - b_rich_40_80) / 63.0
    return {
        "p_obs_K_t072": round(p_K, 4) if math.isfinite(p_K) else None,
        "p_obs_K_min_all_t": round(min(p_all_t), 4) if p_all_t else None,
        "p_obs_K_max_all_t": round(max(p_all_t), 4) if p_all_t else None,
        "GCI_K_80_160": gci_K_23,
        "AR_K_formal_p4": round(ar_K_formal_p4, 4) if math.isfinite(ar_K_formal_p4) else None,
        "B4_n40": round(b40, 6), "B4_n80": round(b80, 6), "B4_n160": round(b160, 6),
        "p_obs_B4": round(p_B, 4) if math.isfinite(p_B) else None,
        "GCI_B4_80_160_unextrap": round(gci_B_23, 6),
        "B4_rich_40_80": round(b_rich_40_80, 6),
        "B4_rich_80_160": round(b_rich_80_160, 6),
        "sigma_disc_rich_p4": round(u_disc_rich_p4, 6),
        "sigma_disc_rich_p6": round(u_disc_rich_p6, 6),
    }


def main():
    out_dir = pathlib.Path(sys.argv[1]) if len(sys.argv) >= 2 else pathlib.Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    print("================================================================================")
    print(" EXP 18B DEEP AUDIT: 3-MESH BOLT vs INTERIOR GCI, ERROR BUDGET & SPIN STRUCTURE")
    print("================================================================================")

    cxx = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        raise RuntimeError("No C++20 compiler found (set CXX or install c++/g++/clang++)")

    with tempfile.TemporaryDirectory(prefix="p18b_deep_") as tmp:
        work = pathlib.Path(tmp)
        exe_std = work / "ms_std"
        subprocess.run(
            [cxx, "-O3", "-std=c++20", "-Wall", "-Wextra", "-Wpedantic", "-pthread",
             str(RB_V3 / "wolfram_schwarzschild_multispin.cpp"), "-o", str(exe_std)],
            check=True,
        )
        per_cpp = work / "ms_periodic_dirac.cpp"
        build_periodic_dirac_cpp(RB_V3 / "wolfram_schwarzschild_multispin.cpp", per_cpp)
        exe_per = work / "ms_per"
        subprocess.run(
            [cxx, "-O3", "-std=c++20", "-Wall", "-Wextra", "-Wpedantic", "-pthread",
             str(per_cpp), "-o", str(exe_per)],
            check=True,
        )

        def run_ms(exe, geom, n_elem, x_max, r_cut, lam_cut, n_quad, tag):
            out_j = work / f"{tag}.json"
            subprocess.run(
                [str(exe), geom, str(n_elem), str(x_max), str(r_cut), str(lam_cut), str(n_quad), "16", str(out_j)],
                check=True, stdout=subprocess.DEVNULL,
            )
            return json.loads(out_j.read_text())

        # ---------------------------------------------------------------------
        # 1. Fresh Matched 3-Mesh Nested Runs (n = 40, 80, 160; x_max=2.2, r_cut_est=3.6)
        #    r_safe = 3.6 * 1.12 = 4.032 >> 3.30 (strictly encloses flat_mask!)
        # ---------------------------------------------------------------------
        print("\n--- Part 1: Fresh Matched 3-Mesh Runs (n=40, 80, 160; x_max=2.2, r_cut_est=3.6 => r_safe=4.032) ---")
        s40  = run_ms(exe_std, "schw",  40, 2.2, 3.6, 850, 20, "s40")
        s80  = run_ms(exe_std, "schw",  80, 2.2, 3.6, 850, 20, "s80")
        s160 = run_ms(exe_std, "schw", 160, 2.2, 3.6, 850, 20, "s160")
        f40  = run_ms(exe_std, "flat",  40, 2.2, 3.6, 850, 20, "f40")
        p_f80 = out_dir / "exp18b_flat_n80.json" if (out_dir / "exp18b_flat_n80.json").exists() else (RB_V3 / "exp18b_flat_n80.json")
        p_f160 = out_dir / "exp18b_flat_n160.json" if (out_dir / "exp18b_flat_n160.json").exists() else (RB_V3 / "exp18b_flat_n160.json")
        if p_f80.exists() and p_f160.exists():
            f80 = json.loads(p_f80.read_text())
            f160 = json.loads(p_f160.read_text())
            if (f80.get("n_elem") == 80 and abs(f80.get("x_max", 0) - 2.2) < 1e-9 and abs(f80.get("r_cut_est", 0) - 3.6) < 1e-9
                    and f160.get("n_elem") == 160 and abs(f160.get("x_max", 0) - 2.2) < 1e-9 and abs(f160.get("r_cut_est", 0) - 3.6) < 1e-9):
                print("  Reused verified flat n=80/160 (r_cut_est=3.6) JSONs.", flush=True)
            else:
                f80  = run_ms(exe_std, "flat",  80, 2.2, 3.6, 850, 20, "f80")
                f160 = run_ms(exe_std, "flat", 160, 2.2, 3.6, 850, 20, "f160")
        else:
            f80  = run_ms(exe_std, "flat",  80, 2.2, 3.6, 850, 20, "f80")
            f160 = run_ms(exe_std, "flat", 160, 2.2, 3.6, 850, 20, "f160")

        t_vals = np.array(s40["t_vals"], dtype=np.float64)
        x40 = np.array(s40["x_grid"]); x80 = np.array(s80["x_grid"]); x160 = np.array(s160["x_grid"])
        nest_err = max(float(np.max(np.abs(x80[::2] - x40))), float(np.max(np.abs(x160[::4] - x40))))
        assert nest_err < 1e-11
        r40_grid = 1.0 + x40 * x40
        rmid40 = np.array(s40["elem_rmid"])
        i_end_40 = int(np.where(rmid40 <= 2.52)[0][-1]) + 1  # exact common physical region across n=40,80,160!

        # Exact Weyl curvature fractions:
        #   bolt element e = 0: r in [1.0, r40_grid[1]]
        #   smooth interior e = 1 .. i_end_40-1: r in [r40_grid[1], r40_grid[i_end_40]]
        #   full horizon-inclusive e = 0 .. i_end_40-1: r in [1.0, r40_grid[i_end_40]]
        wf_bolt = 1.0 - 1.0 / (r40_grid[1] ** 3)
        wf_int  = 1.0 / (r40_grid[1] ** 3) - 1.0 / (r40_grid[i_end_40] ** 3)
        wf_full = 1.0 - 1.0 / (r40_grid[i_end_40] ** 3)
        print(f"  Nested max|dx|={nest_err:.2e} | Bolt e=0: r in [1.0, {r40_grid[1]:.5f}] (wf={wf_bolt:.5f}) "
              f"| Interior e=1..{i_end_40-1}: r in [{r40_grid[1]:.5f}, {r40_grid[i_end_40]:.5f}] (wf={wf_int:.5f})")

        # Helper to extract aggregated trace for element range [e0, e1) on coarse n=40 grid
        def get_3mesh_traces(d40, d80, d160, e0, e1):
            out = {}
            for sp in ["scalar", "dirac", "vec", "maxwell", "grav"]:
                k40  = np.array(d40[f"elem_tr_{sp}"])[:, e0:e1].sum(axis=1)
                k80  = np.array(d80[f"elem_tr_{sp}"])[:, 2*e0:2*e1].sum(axis=1)
                k160 = np.array(d160[f"elem_tr_{sp}"])[:, 4*e0:4*e1].sum(axis=1)
                out[sp] = (k40, k80, k160)
            # Full SM + Gravity mixed-ensemble bulk c_log combination: S_mixed = +37/24
            out["sm_plus_grav"] = tuple(
                0.5 * (4.0 * out["scalar"][i] - 22.5 * out["dirac"][i] + 12.0 * out["maxwell"][i] + out["grav"][i])
                for i in range(3)
            )
            return out

        tr_bolt = get_3mesh_traces(s40, s80, s160, 0, 1)
        tr_int  = get_3mesh_traces(s40, s80, s160, 1, i_end_40)
        tr_full = get_3mesh_traces(s40, s80, s160, 0, i_end_40)

        # Flat interior mask strictly inside r_safe = 4.032
        rf40 = np.array(f40["elem_rmid"])
        mf40 = (rf40 >= 2.75) & (rf40 <= 3.30)
        if0, if1 = int(np.where(mf40)[0][0]), int(np.where(mf40)[0][-1]) + 1
        tr_flat = get_3mesh_traces(f40, f80, f160, if0, if1)
        vol_flat = float(np.sum(np.array(f40["elem_vol4"])[if0:if1]))

        exact_targets = {
            "scalar": +1.0 / 45.0, "dirac": -7.0 / 90.0, "vec": -11.0 / 45.0,
            "maxwell": -13.0 / 45.0, "grav": +212.0 / 45.0, "sm_plus_grav": +37.0 / 24.0,
        }

        print("\n--- Part 2: SEPARATE 3-Mesh p_obs & Roache GCI: Horizon Bolt (e=0) vs Smooth Interior (e>=1) ---")
        bolt_gci = {}
        int_gci = {}
        full_gci = {}
        flat_gci = {}
        for sp, ex in exact_targets.items():
            bolt_gci[sp] = three_mesh_gci_metrics(*tr_bolt[sp], t_vals, wf_bolt)
            int_gci[sp]  = three_mesh_gci_metrics(*tr_int[sp],  t_vals, wf_int)
            full_gci[sp] = three_mesh_gci_metrics(*tr_full[sp], t_vals, wf_full)
            # Flat null: normalize by 1.0 (raw a4)
            fk40, fk80, fk160 = tr_flat[sp]
            p_fl_K = math.log(abs(fk40[3] - fk80[3]) / max(abs(fk80[3] - fk160[3]), 1e-30)) / math.log(2.0)
            fk_rich = (16.0 * fk160 - fk80) / 15.0
            fl_a4 = e18b.fit_t2K(t_vals, fk_rich, "RF-deg3")["a4"]
            flat_gci[sp] = {
                "p_obs_K_t072": round(p_fl_K, 4),
                "flat_a4_rich": float(fl_a4),
                "flat_a4_per_V4": float(fl_a4 / vol_flat),
                "snr_vs_curved": round(abs(full_gci[sp]["B4_rich_80_160"] * wf_full) / max(abs(fl_a4), 1e-18), 1),
            }
            print(f"  {sp:12s} | BOLT e=0: p(K)={bolt_gci[sp]['p_obs_K_t072']:.3f} [{bolt_gci[sp]['p_obs_K_min_all_t']:.2f}..{bolt_gci[sp]['p_obs_K_max_all_t']:.2f}], "
                  f"p(B4)={bolt_gci[sp]['p_obs_B4']:.3f}, Rich={bolt_gci[sp]['B4_rich_80_160']:+.4f} "
                  f"| INT e>=1: p(K)={int_gci[sp]['p_obs_K_t072']:.3f}, p(B4)={int_gci[sp]['p_obs_B4']:.3f}, Rich={int_gci[sp]['B4_rich_80_160']:+.5f} "
                  f"| FLAT p(K)={p_fl_K:.3f}, SNR={flat_gci[sp]['snr_vs_curved']:,.0f}:1")

        # Also check element-by-element p_obs(K, t=0.072) across e = 0, 1, 2, 5, 10, 15 to show exact spatial profile!
        elem_profile = []
        for e in [0, 1, 2, 5, 10, 15]:
            tr_e = get_3mesh_traces(s40, s80, s160, e, e + 1)
            row_e = {"elem_n40": e, "r_mid": round(float(rmid40[e]), 4), "r_lo": round(float(r40_grid[e]), 4), "r_hi": round(float(r40_grid[e+1]), 4)}
            for sp in ["scalar", "dirac", "vec", "maxwell", "grav"]:
                k40, k80, k160 = tr_e[sp]
                row_e[f"p_K_{sp}"] = round(math.log(abs(k40[3] - k80[3]) / max(abs(k80[3] - k160[3]), 1e-30)) / math.log(2.0), 4)
            elem_profile.append(row_e)

        # ---------------------------------------------------------------------
        # 3. Systematic Sweeps: x_max (constant proper-distance ds) & Fit Windows [t_min, t_max]
        # ---------------------------------------------------------------------
        print("\n--- Part 3: Systematic x_max (const-ds) & Fit-Window Sweeps -> B4 +- sigma_disc +- sigma_fit ---")
        ds_ref = proper_s(2.2) / 80.0
        xm_60  = inv_proper_s(60.0 * ds_ref)
        xm_100 = inv_proper_s(100.0 * ds_ref)
        d60_box  = run_ms(exe_std, "schw",  60, xm_60,  3.6, 850, 20, "box60")
        d100_box = run_ms(exe_std, "schw", 100, xm_100, 3.6, 850, 20, "box100")

        # Exact shared elements e = 0 .. 2*i_end_40 on n=80 grid (identical across n=60, 80, 100!)
        n_sh80 = 2 * i_end_40
        assert float(np.max(np.abs(np.array(d60_box["x_grid"][:n_sh80+1]) - np.array(s80["x_grid"][:n_sh80+1])))) < 1e-9
        assert float(np.max(np.abs(np.array(d100_box["x_grid"][:n_sh80+1]) - np.array(s80["x_grid"][:n_sh80+1])))) < 1e-9

        def sum_box(d_j):
            out = {}
            for sp in ["scalar", "dirac", "vec", "maxwell", "grav"]:
                out[sp] = np.array(d_j[f"elem_tr_{sp}"])[:, :n_sh80].sum(axis=1)
            out["sm_plus_grav"] = 0.5 * (4.0*out["scalar"] - 22.5*out["dirac"] + 12.0*out["maxwell"] + out["grav"])
            return out

        b60_tr, b80_tr, b100_tr = sum_box(d60_box), sum_box(s80), sum_box(d100_box)
        box_sys = {}
        for sp in exact_targets:
            v60  = e18b.fit_t2K(t_vals, b60_tr[sp],  "RF-deg3")["a4"] / wf_full
            v80  = e18b.fit_t2K(t_vals, b80_tr[sp],  "RF-deg3")["a4"] / wf_full
            v100 = e18b.fit_t2K(t_vals, b100_tr[sp], "RF-deg3")["a4"] / wf_full
            box_sys[sp] = {"diff_1p82_vs_2p53": abs(v60 - v100), "diff_2p20_vs_2p53": abs(v80 - v100)}

        # Fit-window & model sweep on Richardson (n=80 -> 160) full horizon-inclusive trace
        fit_windows = [
            ("full_045_138_RF3",  (0.045, 0.138), "RF-deg3"),
            ("low6_045_108_RF3",  (0.045, 0.108), "RF-deg3"),
            ("mid7_053_122_RF3",  (0.053, 0.122), "RF-deg3"),
            ("hi7_062_138_RF3",   (0.062, 0.138), "RF-deg3"),
            ("hi6_072_138_RF3",   (0.072, 0.138), "RF-deg3"),
            ("full_045_138_RF4",  (0.045, 0.138), "RF-deg4"),
            ("full_045_138_FREE3",(0.045, 0.138), "FREE-deg3"),
        ]
        error_budget = {}
        for sp, ex in exact_targets.items():
            _, k80, k160 = tr_full[sp]
            kr = (16.0 * k160 - k80) / 15.0
            win_vals = {}
            for wname, (tlo, thi), mode in fit_windows:
                m = (t_vals >= tlo - 1e-9) & (t_vals <= thi + 1e-9)
                win_vals[wname] = float(e18b.fit_t2K(t_vals[m], kr[m], mode)["a4"] / wf_full)
            central = win_vals["full_045_138_RF3"]
            # sigma_fit = half-range across all RF3 windows + model spread vs RF4/FREE3
            rf3_vals = [win_vals[k] for k in win_vals if k.endswith("_RF3")]
            sig_win = 0.5 * (max(rf3_vals) - min(rf3_vals))
            sig_mod = 0.5 * max(abs(win_vals["full_045_138_FREE3"] - central), abs(win_vals["full_045_138_RF4"] - central))
            sig_fit = math.sqrt(sig_win ** 2 + sig_mod ** 2)
            sig_disc = full_gci[sp]["sigma_disc_rich_p4"]
            sig_box = box_sys[sp]["diff_2p20_vs_2p53"]
            sig_tot = math.sqrt(sig_disc ** 2 + sig_fit ** 2 + sig_box ** 2)
            z = abs(central - ex) / max(sig_tot, 1e-12)
            error_budget[sp] = {
                "ensemble_label": "Sen mixed-ensemble S_mixed (fixed M, unfixed J) bulk c_log" if sp == "sm_plus_grav" else "4D Schwarzschild bulk B_4",
                "exact": round(ex, 8),
                "B4_central_RF3": round(central, 6),
                "sigma_disc_p4": round(sig_disc, 6),
                "sigma_fit_window": round(sig_win, 6),
                "sigma_fit_model": round(sig_mod, 6),
                "sigma_fit_total": round(sig_fit, 6),
                "sigma_box_constds": sig_box,
                "sigma_total": round(sig_tot, 6),
                "z_score": round(z, 3),
                "window_sweep": {k: round(v, 6) for k, v in win_vals.items()},
            }
            print(f"  {sp:12s}: {central:+.6f} +- {sig_disc:.5f} (disc) +- {sig_fit:.5f} (fit) [box {sig_box:.1e}] "
                  f"| exact={ex:+.6f} | z={z:.2f}sigma")

        # Also check all 4 Sen mixed-ensemble S_mixed bulk c_log combinations
        sen_mixed_combos = {}
        for cid, cname, wts, ex_v, fstr in e18b.CLOG_COMBOS:
            k80_c = np.zeros_like(t_vals); k160_c = np.zeros_like(t_vals); k40_c = np.zeros_like(t_vals)
            for sp_k, mult in wts.items():
                if mult == 0: continue
                sgn = -1.0 if sp_k == "dirac" else +1.0
                c40, c80, c160 = tr_full[sp_k]
                k40_c  += 0.5 * sgn * mult * c40
                k80_c  += 0.5 * sgn * mult * c80
                k160_c += 0.5 * sgn * mult * c160
            m3 = three_mesh_gci_metrics(k40_c, k80_c, k160_c, t_vals, wf_full)
            kr_c = (16.0 * k160_c - k80_c) / 15.0
            win_c = {}
            for wname, (tl, th), md in fit_windows:
                m = (t_vals >= tl - 1e-9) & (t_vals <= th + 1e-9)
                win_c[wname] = float(e18b.fit_t2K(t_vals[m], kr_c[m], md)["a4"] / wf_full)
            c_nom = win_c["full_045_138_RF3"]
            rf3_c = [win_c[k] for k in win_c if k.endswith("_RF3")]
            s_win = 0.5 * (max(rf3_c) - min(rf3_c))
            s_mod = 0.5 * max(abs(win_c["full_045_138_FREE3"] - c_nom), abs(win_c["full_045_138_RF4"] - c_nom))
            s_fit = math.sqrt(s_win ** 2 + s_mod ** 2)
            s_disc = m3["sigma_disc_rich_p4"]
            s_tot = math.sqrt(s_disc**2 + s_fit**2)
            sen_mixed_combos[cid] = {
                "label": f"{cname} [Sen S_mixed bulk]", "exact_fraction": fstr, "exact": round(ex_v, 8),
                "c_log_RF3": round(c_nom, 6), "sigma_disc": round(s_disc, 6),
                "sigma_fit_window": round(s_win, 6), "sigma_fit_model": round(s_mod, 6),
                "sigma_fit": round(s_fit, 6),
                "z_score": round(abs(c_nom - ex_v) / max(s_tot, 1e-12), 3),
            }

        # ---------------------------------------------------------------------
        # 4. NEGATIVE SPIN-STRUCTURE CONTROL: Unphysical Periodic Dirac m in Z on D^2!
        # ---------------------------------------------------------------------
        print("\n--- Part 4: Negative Spin-Structure Control (Unphysical Periodic Dirac m in Z on D^2) ---")
        sp40  = run_ms(exe_per, "schw",  40, 2.2, 3.6, 850, 20, "sp40")
        sp80  = run_ms(exe_per, "schw",  80, 2.2, 3.6, 850, 20, "sp80")
        sp160 = run_ms(exe_per, "schw", 160, 2.2, 3.6, 850, 20, "sp160")
        fp80  = run_ms(exe_per, "flat",  80, 2.2, 3.6, 850, 20, "fp80")
        fp160 = run_ms(exe_per, "flat", 160, 2.2, 3.6, 850, 20, "fp160")

        # Bolt (e=0), full horizon-inclusive, and off-horizon shells (r in [1.5, 2.52]) for periodic Dirac
        per_bolt = get_3mesh_traces(sp40, sp80, sp160, 0, 1)["dirac"]
        per_full = get_3mesh_traces(sp40, sp80, sp160, 0, i_end_40)["dirac"]
        i_off = int(np.where(rmid40 >= 1.50)[0][0])
        wf_off = 1.0 / (r40_grid[i_off] ** 3) - 1.0 / (r40_grid[i_end_40] ** 3)
        per_off  = get_3mesh_traces(sp40, sp80, sp160, i_off, i_end_40)["dirac"]
        std_off  = get_3mesh_traces(s40, s80, s160, i_off, i_end_40)["dirac"]

        # Measure bolt p_obs(K) for periodic vs anti-periodic Dirac!
        p_bolt_anti = bolt_gci["dirac"]["p_obs_K_t072"]
        p_bolt_per  = math.log(abs(per_bolt[0][3] - per_bolt[1][3]) / max(abs(per_bolt[1][3] - per_bolt[2][3]), 1e-30)) / math.log(2.0)

        kr_per_full = (16.0 * per_full[2] - per_full[1]) / 15.0
        kr_per_off  = (16.0 * per_off[2]  - per_off[1])  / 15.0
        kr_std_off  = (16.0 * std_off[2]  - std_off[1])  / 15.0
        f_per_rf3   = e18b.fit_t2K(t_vals, kr_per_full, "RF-deg3")
        f_per_free3 = e18b.fit_t2K(t_vals, kr_per_full, "FREE-deg3")
        f_std_free3 = e18b.fit_t2K(t_vals, (16.0 * tr_full["dirac"][2] - tr_full["dirac"][1]) / 15.0, "FREE-deg3")
        b4_per_full = f_per_rf3["a4"] / wf_full
        b4_per_free = f_per_free3["a4"] / wf_full
        b4_per_off  = e18b.fit_t2K(t_vals, kr_per_off, "RF-deg3")["a4"] / wf_off
        b4_std_off  = e18b.fit_t2K(t_vals, kr_std_off, "RF-deg3")["a4"] / wf_off

        # Flat periodic Dirac control (S^1 is non-contractible => periodic spin structure IS smooth on R^3 x S^1!)
        fp_k80  = np.array(fp80["elem_tr_dirac"])[:, 2*if0:2*if1].sum(axis=1)
        fp_k160 = np.array(fp160["elem_tr_dirac"])[:, 4*if0:4*if1].sum(axis=1)
        fp_a4 = e18b.fit_t2K(t_vals, (16.0 * fp_k160 - fp_k80) / 15.0, "RF-deg3")["a4"]

        dirac_exact = -7.0 / 90.0
        spin_control = {
            "dirac_exact_B4": round(dirac_exact, 8),
            "antiperiodic_physical": {
                "bolt_e0_p_obs_K": p_bolt_anti,
                "full_B4_RF3": error_budget["dirac"]["B4_central_RF3"],
                "full_FREE3_a2_bolt_defect": float(f_std_free3["a2"]),
                "off_horizon_B4_RF3": round(b4_std_off, 6),
                "rel_err_full_pct": round(abs(error_budget["dirac"]["B4_central_RF3"] - dirac_exact) / abs(dirac_exact) * 100.0, 3),
            },
            "periodic_unphysical_control": {
                "bolt_e0_p_obs_K": round(p_bolt_per, 4),
                "full_B4_RF3": round(b4_per_full, 6),
                "full_B4_FREE3": round(b4_per_free, 6),
                "full_FREE3_a2_bolt_defect": float(f_per_free3["a2"]),
                "off_horizon_r_ge_1p5_B4_RF3": round(b4_per_off, 6),
                "rel_err_full_pct": round(abs(b4_per_full - dirac_exact) / abs(dirac_exact) * 100.0, 2),
                "a2_bolt_defect_amplification": round(abs(f_per_free3["a2"]) / max(abs(f_std_free3["a2"]), 1e-12), 1),
                "flat_R3xS1_periodic_a4_null": float(fp_a4),
            },
            "bolt_broken_cleanly": bool(abs(b4_per_full - dirac_exact) / abs(dirac_exact) > 0.50 and abs(f_per_free3["a2"]) > 10.0 * abs(f_std_free3["a2"])),
            "off_horizon_remains_near_exact": bool(abs(b4_per_off - dirac_exact) / abs(dirac_exact) < 0.05),
        }
        print(f"  Anti-periodic (physical m in Z+1/2): bolt p(K)={p_bolt_anti:.3f} | full B4={error_budget['dirac']['B4_central_RF3']:+.6f} ({spin_control['antiperiodic_physical']['rel_err_full_pct']:.2f}%) | FREE a2={f_std_free3['a2']:+.3e}")
        print(f"  Periodic (UNPHYSICAL m in Z on D^2): bolt p(K)={p_bolt_per:.3f} | full B4={b4_per_full:+.6f} ({spin_control['periodic_unphysical_control']['rel_err_full_pct']:.1f}% BROKEN!) | FREE a2={f_per_free3['a2']:+.3e} ({spin_control['periodic_unphysical_control']['a2_bolt_defect_amplification']:.0f}x bolt defect!)")
        print(f"  Off-horizon (r>=1.50, screened from bolt): periodic B4={b4_per_off:+.6f} vs anti-periodic {b4_std_off:+.6f} | Flat R3xS1 periodic a4={fp_a4:+.2e}")

        elapsed = time.perf_counter() - t_all
        payload = {
            "module": "18B_Deep_3Mesh_Bolt_vs_Interior_GCI_SpinStructure",
            "elapsed_s": round(elapsed, 2),
            "mesh_setup": {
                "n_elems": [40, 80, 160], "x_max": 2.2, "r_cut_est": 3.6, "r_safe": 3.6 * 1.12,
                "flat_r_range": [round(float(rf40[if0]), 4), round(float(rf40[if1-1]), 4)],
                "flat_strictly_inside_rsafe": bool(float(rf40[if1-1]) < 3.6 * 1.12),
                "nested_max_dx": nest_err,
                "bolt_e0_r_range": [1.0, round(float(r40_grid[1]), 6)],
                "interior_r_range": [round(float(r40_grid[1]), 6), round(float(r40_grid[i_end_40]), 6)],
            },
            "part2_bolt_e0_gci": bolt_gci,
            "part2_smooth_interior_gci": int_gci,
            "part2_full_region_gci": full_gci,
            "part2_flat_null_gci": flat_gci,
            "part2_spatial_elem_order_profile": elem_profile,
            "part3_error_budget_B4": error_budget,
            "part3_sen_mixed_ensemble_combos": sen_mixed_combos,
            "part4_negative_spin_structure_control": spin_control,
            "audit_verdict": {
                "flat_mask_strictly_inside_rsafe": bool(float(rf40[if1-1]) < 3.6 * 1.12),
                "all_5_spins_interior_p_obs_K_near_4": all(abs(int_gci[sp]["p_obs_K_t072"] - 4.0) < 0.15 for sp in ["scalar", "dirac", "vec", "maxwell", "grav"]),
                "all_6_targets_within_2sigma": all(v["z_score"] <= 2.0 for v in error_budget.values()),
                "periodic_dirac_breaks_bolt_cleanly": spin_control["bolt_broken_cleanly"],
                "periodic_dirac_off_horizon_stays_valid": spin_control["off_horizon_remains_near_exact"],
            },
        }
        out_path = out_dir / "p18b_deep_audit_results.json"
        out_path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nSaved -> {out_path} ({elapsed:.2f} s)")
        print("Audit gates:", payload["audit_verdict"])


if __name__ == "__main__":
    main()
