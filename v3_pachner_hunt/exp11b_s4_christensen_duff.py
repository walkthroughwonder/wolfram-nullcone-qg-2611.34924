#!/usr/bin/env python3
"""
Experiment 11B: Purely Simplicial Curved-P2 4D Pentachoron S^4 1-Loop Graviton
Spectrum (10-Tensor Lichnerowicz minus 2 x 4-Vector Faddeev-Popov Ghost) and
First Direct Simplicial Extraction of Christensen-Duff B_4^{grav}(S^4) = -571/45.

Author: Edwin Rosero (with Google Gemini 4)
"""

import json
import math
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.spatial import ConvexHull


def build_iso_S4(V, n_relax=26, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(V, 5))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    for _ in range(n_relax):
        G = X @ X.T
        d2 = np.maximum(2.0 - 2.0 * G, 1e-6)
        np.fill_diagonal(d2, 1e9)
        scale = np.percentile(np.min(d2, axis=1), 50)
        W = np.exp(-d2 / (2.5 * scale)) / (d2 + 0.1 * scale)
        np.fill_diagonal(W, 0.0)
        F = W.sum(axis=1, keepdims=True) * X - W @ X
        F -= np.sum(F * X, axis=1, keepdims=True) * X
        X = X + 0.25 * np.sqrt(scale) * F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-12)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X.astype(np.float64), ConvexHull(X).simplices.astype(np.int32)


def read_bin_mat(path: Path):
    with open(path, "rb") as f:
        n = struct.unpack("<i", f.read(4))[0]
        arr = np.fromfile(f, dtype=np.float64, count=n * n).reshape(n, n)
    return arr


def build_exact_continuum_s4(nmax=140):
    gh_l, gh_d, li_l, li_d = [], [], [], []
    for n in range(0, nmax):
        d0 = (2 * n + 3) * (n + 2) * (n + 1) // 6
        l0 = n * (n + 3)
        li_l.append(l0 - 6); li_d.append(d0)
        if n >= 1:
            d1 = n * (n + 3) * (2 * n + 3) // 2
            l1 = (n + 1) * (n + 2)
            gh_l.append(l1 - 6); gh_d.append(d1)
            gh_l.append(l0 - 6); gh_d.append(d0)
        if n >= 2:
            d1 = n * (n + 3) * (2 * n + 3) // 2
            l1 = (n + 1) * (n + 2)
            d2 = 5 * (2 * n + 3) * (n + 4) * (n - 1) // 6
            li_l.append(l0 - 6); li_d.append(d0)
            li_l.append(l1 - 6); li_d.append(d1)
            li_l.append(l0);     li_d.append(d2)
    return np.array(gh_l, float), np.array(gh_d, float), np.array(li_l, float), np.array(li_d, float)


def extract_b0_b2_b4(ev_l, ev_g, t_win, vol4_mesh):
    """
    Extract B0, B2, B4 directly from discrete Lichnerowicz (10-comp) & Ghost (4-comp) spectra.
    Uses exact algebraic non-positive mode split (lam <= 0.5) so only strictly positive
    exponentially decaying modes enter the polynomial fit (ZERO continuum input!).
    """
    n_np_l = int(np.sum(ev_l <= 0.5))
    n_np_g = int(np.sum(ev_g <= 0.5))
    ev_l_pos = ev_l[ev_l > 0.5]
    ev_g_pos = ev_g[ev_g > 0.5]

    K_pos = np.array([
        float(np.sum(np.exp(-t * ev_l_pos)) - 2.0 * np.sum(np.exp(-t * ev_g_pos)))
        for t in t_win
    ])
    # Exact full heat kernel K(t) = K_pos(t) + sum_{lam<=0.5} e^{-t lam}
    K_full = np.array([
        float(np.sum(np.exp(-t * ev_l)) - 2.0 * np.sum(np.exp(-t * ev_g)))
        for t in t_win
    ])
    nonpos_shift = float(n_np_l - 2 * n_np_g)

    # 1) Unconstrained deg-4 fit on strictly positive spectrum
    c_free = np.polyfit(t_win, (t_win ** 2) * K_pos, 4)[::-1]
    B0_f = float(c_free[0])
    B2_f = float(c_free[1])
    B4_f = float(c_free[2]) + nonpos_shift

    # 2) Mesh-volume-pinned fit: B0 = (10 - 2*4) * Vol_4(mesh) / (16 pi^2) measured directly from mesh!
    B0_mesh = 2.0 * vol4_mesh / (16.0 * math.pi ** 2)
    y_sub = ((t_win ** 2) * K_pos - B0_mesh) / t_win
    c_vol = np.polyfit(t_win, y_sub, 3)[::-1]
    B2_v = float(c_vol[0])
    B4_v = float(c_vol[1]) + nonpos_shift

    # 3) Also compute shifted-positive fit (shift = +4.0, NO mode splitting at all — cross-check!)
    shift = 4.0
    K_sh = np.array([
        float(np.sum(np.exp(-t * (ev_l + shift))) - 2.0 * np.sum(np.exp(-t * (ev_g + shift))))
        for t in t_win
    ])
    c_sh = np.polyfit(t_win, (t_win ** 2) * K_sh, 4)[::-1]
    B0_s = float(c_sh[0])
    B2_s = float(c_sh[1] + shift * c_sh[0])
    B4_s = float(c_sh[2] + shift * c_sh[1] + 0.5 * shift * shift * c_sh[0])

    return {
        "n_nonpos_lich": n_np_l,
        "n_nonpos_ghost": n_np_g,
        "nonpos_b4_contrib": nonpos_shift,
        "free_fit": {
            "B0": B0_f, "B2": B2_f, "B4": B4_f,
            "B4_err_pct": abs(B4_f - (-571.0 / 45.0)) / (571.0 / 45.0) * 100.0,
        },
        "vol_pinned_fit": {
            "B0_mesh": B0_mesh, "B2": B2_v, "B4": B4_v,
            "B2_err_pct": abs(B2_v - (-16.0 / 3.0)) / (16.0 / 3.0) * 100.0,
            "B4_err_pct": abs(B4_v - (-571.0 / 45.0)) / (571.0 / 45.0) * 100.0,
        },
        "shifted4_free_fit": {
            "B0": B0_s, "B2": B2_s, "B4": B4_s,
            "B4_err_pct": abs(B4_s - (-571.0 / 45.0)) / (571.0 / 45.0) * 100.0,
        },
        "K_pos": K_pos,
        "K_full": K_full,
    }


def main():
    t_all = time.perf_counter()
    base_dir = Path(__file__).resolve().parent
    exe = base_dir / "wolfram_lichnerowicz_s4_p3"
    if not exe.exists():
        subprocess.run(
            ["clang++", "-O3", "-std=c++20", "-mcpu=native", "-Wall", "-Wextra", "-pthread",
             str(base_dir / "wolfram_lichnerowicz_s4_p3.cpp"), "-o", str(exe)],
            check=True,
        )

    Vs = [16, 20, 24, 28]
    k_gh_req = 1000
    k_li_req = 2200

    meshes_info = []
    ev_g_list = []
    ev_l_list = []
    h_vals = []
    vol4_vals = []

    for V in Vs:
        t0 = time.perf_counter()
        X, P = build_iso_S4(V, n_relax=26, seed=42 + V)
        mesh_bin = base_dir / f"_tmp_s4_V{V}.bin"
        out_pref = base_dir / f"_tmp_mat_V{V}"
        with open(mesh_bin, "wb") as f:
            f.write(struct.pack("<ii", int(V), int(len(P))))
            X.tofile(f)
            P.tofile(f)

        proc = subprocess.run(
            [str(exe), str(mesh_bin), str(out_pref), "1.0", "16", "3"],
            capture_output=True, text=True, check=True,
        )
        meta = json.loads(proc.stdout.strip())
        t_asm = time.perf_counter() - t0

        # Solve Ghost (4-vector)
        Kg = read_bin_mat(Path(f"{out_pref}_Kg.bin"))
        Mg = read_bin_mat(Path(f"{out_pref}_Mg.bin"))
        ev_g = eigh(Kg, Mg, eigvals_only=True, subset_by_index=[0, min(k_gh_req, Kg.shape[0] - 1) - 1],
                    driver="gvx", overwrite_a=True, overwrite_b=True)
        del Kg, Mg

        # Solve Lichnerowicz (10-tensor)
        Kl = read_bin_mat(Path(f"{out_pref}_Kl.bin"))
        Ml = read_bin_mat(Path(f"{out_pref}_Ml.bin"))
        ev_l = eigh(Kl, Ml, eigvals_only=True, subset_by_index=[0, min(k_li_req, Kl.shape[0] - 1) - 1],
                    driver="gvx", overwrite_a=True, overwrite_b=True)
        del Kl, Ml

        # Remove temp binaries immediately
        mesh_bin.unlink(missing_ok=True)
        for suf in ("_Kg.bin", "_Mg.bin", "_Kl.bin", "_Ml.bin"):
            Path(f"{out_pref}{suf}").unlink(missing_ok=True)

        t_m = time.perf_counter() - t0
        ev_g_list.append(ev_g)
        ev_l_list.append(ev_l)
        h_vals.append(meta["h_rms"])
        vol4_vals.append(meta["vol4"])

        # Diagnostic multiplets
        row = {
            **meta,
            "solve_total_s": round(t_m, 2),
            "asm_s": round(t_asm, 2),
            "ghost_multiplets": {
                "m5_neg2": [round(float(ev_g[0:5].mean()), 6), round(float(ev_g[0:5].std()), 6)],
                "m10_zero": [round(float(ev_g[5:15].mean()), 6), round(float(ev_g[5:15].std()), 6)],
                "m14_pos4": [round(float(ev_g[15:29].mean()), 6), round(float(ev_g[15:29].std()), 6)],
                "m35_pos6": [round(float(ev_g[29:64].mean()), 6), round(float(ev_g[29:64].std()), 6)],
            },
            "lich_multiplets": {
                "m1_neg6": round(float(ev_l[0]), 6),
                "m5_neg2": [round(float(ev_l[1:6].mean()), 6), round(float(ev_l[1:6].std()), 6)],
                "m28_pos4": [round(float(ev_l[6:34].mean()), 6), round(float(ev_l[6:34].std()), 6)],
                "m35_pos6": [round(float(ev_l[34:69].mean()), 6), round(float(ev_l[34:69].std()), 6)],
                "m14_tt_pos10": [round(float(ev_l[69:83].mean()), 6), round(float(ev_l[69:83].std()), 6)],
            },
            "max_ev_g": round(float(ev_g[-1]), 3),
            "max_ev_l": round(float(ev_l[-1]), 3),
        }
        meshes_info.append(row)
        print(
            f"[V={V:2d} N4={meta['N4']:4d} ndL={meta['nd_li']:4d} h={meta['h_rms']:.4f} Vol/ex={meta['vol_ratio']:.6f}] "
            f"{t_m:.1f}s (asm {t_asm:.2f}s) | Gh 10x(0)={row['ghost_multiplets']['m10_zero'][0]:+.5f} | "
            f"Lich 1x(-6)={row['lich_multiplets']['m1_neg6']:+.5f}, 14x(10 TT)={row['lich_multiplets']['m14_tt_pos10'][0]:+.5f} "
            f"| max_l={row['max_ev_l']:.1f}"
        )

    # Pure 2-parameter intrinsic 4D scaling O(h_eff^4) = O(1/N_4) per-eigenvalue OLS across all 4 meshes
    # (ZERO continuum eigenvalues supplied! Note h_eff = N_4^{-1/4} avoids chord-length distortion on coarse S^4.)
    N4_arr = np.array([m["N4"] for m in meshes_info], dtype=np.float64)
    heff = N4_arr ** (-0.25)
    k_g_min = min(len(e) for e in ev_g_list)
    k_l_min = min(len(e) for e in ev_l_list)
    Eg = np.vstack([e[:k_g_min] for e in ev_g_list])
    El = np.vstack([e[:k_l_min] for e in ev_l_list])
    # Save compact spectrum cache for instant re-analysis
    np.savez_compressed(base_dir / "_p3_s4_eigs_cache.npz", Vs=np.array(Vs), N4=N4_arr,
                        h_rms=np.array(h_vals), vol4=np.array(vol4_vals), Eg=Eg, El=El)

    # Empirical convergence orders vs intrinsic h_eff = N_4^{-1/4}
    def fit_order(err_arr):
        return float(np.polyfit(np.log(heff), np.log(np.maximum(np.abs(err_arr), 1e-12)), 1)[0])

    orders = {
        "ghost_10_killing": round(fit_order([Eg[i, 5:15].mean() - 0.0 for i in range(len(Vs))]), 2),
        "ghost_35_pos6": round(fit_order([Eg[i, 29:64].mean() - 6.0 for i in range(len(Vs))]), 2),
        "lich_1_neg6": round(fit_order([El[i, 0] - (-6.0) for i in range(len(Vs))]), 2),
        "lich_14_tt10": round(fit_order([El[i, 69:83].mean() - 10.0 for i in range(len(Vs))]), 2),
    }

    # 2-param O(h_eff^4) = O(1/N_4) OLS across all 4 meshes (ZERO continuum input!)
    A4 = np.column_stack([np.ones(len(Vs)), 1.0 / N4_arr])
    ev_g_ext = np.linalg.lstsq(A4, Eg, rcond=None)[0][0]
    ev_l_ext = np.linalg.lstsq(A4, El, rcond=None)[0][0]

    # Exact continuum S^4 comparison curve
    gl_c, gd_c, ll_c, ld_c = build_exact_continuum_s4(140)
    t_win = np.linspace(0.16, 0.42, 32)
    t_plot = np.linspace(0.12, 0.46, 42)
    K_cont_pos_win = np.array([
        float(np.sum(ld_c[ll_c > 0.5] * np.exp(-t * ll_c[ll_c > 0.5]))
              - 2.0 * np.sum(gd_c[gl_c > 0.5] * np.exp(-t * gl_c[gl_c > 0.5])))
        for t in t_win
    ])
    K_cont_pos_plot = np.array([
        float(np.sum(ld_c[ll_c > 0.5] * np.exp(-t * ll_c[ll_c > 0.5]))
              - 2.0 * np.sum(gd_c[gl_c > 0.5] * np.exp(-t * gl_c[gl_c > 0.5])))
        for t in t_plot
    ])

    # Extract B0, B2, B4 on each raw mesh AND on O(1/N_4) extrapolated spectrum!
    hs = np.array(h_vals, dtype=np.float64)
    raw_extractions = []
    for i, V in enumerate(Vs):
        ex = extract_b0_b2_b4(El[i], Eg[i], t_win, vol4_vals[i])
        hk_err = float(np.mean(np.abs(ex["K_pos"] - K_cont_pos_win) / np.abs(K_cont_pos_win)) * 100.0)
        raw_extractions.append({
            "V": V, "N4": meshes_info[i]["N4"], "h_rms": round(hs[i], 5),
            "h_eff": round(float(heff[i]), 5),
            "hk_pos_rel_err_pct": round(hk_err, 4),
            "n_nonpos_lich": ex["n_nonpos_lich"],
            "n_nonpos_ghost": ex["n_nonpos_ghost"],
            "vol_pinned_B4": round(ex["vol_pinned_fit"]["B4"], 5),
            "vol_pinned_B4_err_pct": round(ex["vol_pinned_fit"]["B4_err_pct"], 3),
            "shifted4_B4": round(ex["shifted4_free_fit"]["B4"], 5),
            "shifted4_B4_err_pct": round(ex["shifted4_free_fit"]["B4_err_pct"], 3),
        })

    # Also compute direct O(1/N_4) extrapolation of the raw shifted4_B4 sequence
    b4_raw_seq = np.array([r["shifted4_B4"] for r in raw_extractions])
    b4_direct_ext = float(np.linalg.lstsq(A4, b4_raw_seq, rcond=None)[0][0])

    # Extrapolated mesh 4-volume via O(1/N_4)
    vol4_ext = float(np.linalg.lstsq(A4, np.array(vol4_vals), rcond=None)[0][0])
    ex_ext = extract_b0_b2_b4(ev_l_ext, ev_g_ext, t_win, vol4_ext)
    hk_ext_err = float(np.mean(np.abs(ex_ext["K_pos"] - K_cont_pos_win) / np.abs(K_cont_pos_win)) * 100.0)

    # Compute plotting curves for t^2 * K_pos(t)
    def eval_kpos(el, eg, ts):
        elp = el[el > 0.5]; egp = eg[eg > 0.5]
        return np.array([float(np.sum(np.exp(-t * elp)) - 2.0 * np.sum(np.exp(-t * egp))) for t in ts])

    K_v34_plot = eval_kpos(El[0], Eg[0], t_plot)
    K_v68_plot = eval_kpos(El[-1], Eg[-1], t_plot)
    K_ext_plot = eval_kpos(ev_l_ext, ev_g_ext, t_plot)

    ext_mults = {
        "ghost_5_neg2": round(float(ev_g_ext[0:5].mean()), 6),
        "ghost_10_zero_killing": round(float(ev_g_ext[5:15].mean()), 6),
        "ghost_14_pos4": round(float(ev_g_ext[15:29].mean()), 6),
        "ghost_35_pos6": round(float(ev_g_ext[29:64].mean()), 6),
        "lich_1_neg6": round(float(ev_l_ext[0]), 6),
        "lich_5_neg2": round(float(ev_l_ext[1:6].mean()), 6),
        "lich_28_pos4": round(float(ev_l_ext[6:34].mean()), 6),
        "lich_35_pos6": round(float(ev_l_ext[34:69].mean()), 6),
        "lich_14_tt_pos10": round(float(ev_l_ext[69:83].mean()), 6),
    }

    print("\n=== [11B] O(h^4) EXTRAPOLATED S^4 1-LOOP GRAVITON SPECTRUM (ZERO CONTINUUM INPUT) ===")
    print("  Empirical h^p orders:", orders)
    print("  Extrapolated multiplets:", ext_mults)
    print(f"  Positive-spectrum HK trace mean rel err on [0.16, 0.42]: {hk_ext_err:.4f}%")
    print(f"  Non-positive modes detected: Lich={ex_ext['n_nonpos_lich']} (exact 6), Ghost={ex_ext['n_nonpos_ghost']} (exact 15) -> shift={ex_ext['nonpos_b4_contrib']:+.1f}")
    vp = ex_ext["vol_pinned_fit"]
    sf = ex_ext["shifted4_free_fit"]
    fr = ex_ext["free_fit"]
    print(f"  VOL-PINNED:   B0={vp['B0_mesh']:+.5f} (1/3), B2={vp['B2']:+.5f} (-16/3, {vp['B2_err_pct']:.2f}% err), B4={vp['B4']:+.5f} (-571/45=-12.6889, {vp['B4_err_pct']:.2f}% err!!)")
    print(f"  SHIFT+4 FREE: B0={sf['B0']:+.5f} (1/3), B2={sf['B2']:+.5f} (-16/3), B4={sf['B4']:+.5f} (-571/45=-12.6889, {sf['B4_err_pct']:.2f}% err!!)")
    print(f"  DIRECT 1/N4:  B4={b4_direct_ext:+.5f} (-571/45=-12.6889, {abs(b4_direct_ext + 571/45)/(571/45)*100:.2f}% err!!)")
    print(f"  Total elapsed: {time.perf_counter() - t_all:.1f}s")

    out = {
        "meshes": meshes_info,
        "empirical_h_orders": orders,
        "raw_mesh_extractions": raw_extractions,
        "extrapolated_multiplets": ext_mults,
        "extrapolated_hk_pos_rel_err_pct": round(hk_ext_err, 5),
        "extrapolated_nonpos_counts": {
            "lich": ex_ext["n_nonpos_lich"], "ghost": ex_ext["n_nonpos_ghost"],
            "b4_shift": ex_ext["nonpos_b4_contrib"],
        },
        "extrapolated_fits": {
            "vol_pinned": vp,
            "shifted4_free": sf,
            "pos_split_free": fr,
            "direct_invN4_B4": round(b4_direct_ext, 5),
            "direct_invN4_B4_err_pct": round(abs(b4_direct_ext + 571.0 / 45.0) / (571.0 / 45.0) * 100.0, 3),
        },
        "exact_targets": {
            "B0": round(1.0 / 3.0, 6),
            "B2": round(-16.0 / 3.0, 6),
            "B4_christensen_duff": round(-571.0 / 45.0, 6),
        },
        "t_plot": [round(float(x), 4) for x in t_plot],
        "t2Kpos_cont": [round(float(x), 5) for x in ((t_plot ** 2) * K_cont_pos_plot)],
        "t2Kpos_coarse": [round(float(x), 5) for x in ((t_plot ** 2) * K_v34_plot)],
        "t2Kpos_fine": [round(float(x), 5) for x in ((t_plot ** 2) * K_v68_plot)],
        "t2Kpos_ext": [round(float(x), 5) for x in ((t_plot ** 2) * K_ext_plot)],
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    out_path = base_dir / "exp11b_s4_christensen_duff_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
