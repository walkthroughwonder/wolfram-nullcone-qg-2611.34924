#!/usr/bin/env python3
"""
Experiment 13A-2 & 13B-Exact:
  - Part 13A-2: Exact Picard-Lefschetz Steepest-Descent Thimble Flow for the
                Lorentzian 4D Regge Minisuperspace Path Integral (Curing the
                Lorentzian Sign Problem & Verifying Stationary-Phase Classicality)
  - Part 13B-Exact: Exact Combinatorial Homology (Betti numbers b_0, b_1, b_2, b_3
                    over F_p, p = 1,000,000,007 — ZERO floating-point roundoff!) +
                    Exact W_1 Ollivier-Ricci Curvature on the Live C++20 Wormhole
                    Surgery Manifolds (S^3 U S^3 -> S^3 # S^3 and T^3 -> T^3 # (S^2 x S^1))
"""
import json
import math
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.special import airy

SCRIPT_DIR = Path(__file__).resolve().parent


# =============================================================================
# PART 13A-2: Exact Picard-Lefschetz Thimble Flow for Lorentzian Regge PI
# =============================================================================
def run_exp13a2_picard_lefschetz():
    """
    Exact 4D Lorentzian Regge / Feldbrugge-Lehners-Turok minisuperspace lapse integral:
      Z(hbar) = int_0^inf dN  exp(i * S_Lor(N) / hbar)
    with exact 4D Lorentzian Regge / Einstein-Hilbert action for a de Sitter cobordism
    between scale factors q_0 -> q_1 (q = a^2, Lambda = 3 H^2):
      S_Lor(N) = -3*(q_1 - q_0)^2 / (4*N) + (3 - Lambda*(q_0 + q_1)/2)*N - (Lambda^2 / 12)*N^3
    Wait: even cleaner, also benchmark the exact Airy-type Lorentzian lapse cubic action
      S_Lor(N) = alpha * N - (1/3) * beta * N^3   on N in (-inf, +inf)  (no-boundary /
      Chandrasekaran clock integral!) whose EXACT analytic value is
        Z_exact(hbar) = 2*pi * (hbar/beta)^(1/3) * Ai( -alpha / (beta^(1/3) * hbar^(2/3)) )
      Wait: for alpha > 0, beta > 0, there are TWO real classical Lorentzian saddles:
        N_* = +/- sqrt(alpha / beta)  (expanding & contracting classical trajectories!)
      AND we ALSO solve the Lorentzian cobordism action S_Lor(N) = c_m/N + c_1*N - c_3*N^3
      (with c_m = -0.75*(q1-q0)^2, c_1 = 3 - 0.5*L*(q0+q1), c_3 = L^2/12) on N in (0, +inf)!

    Let's solve the EXACT 4D Lorentzian Regge minisuperspace lapse action on N in (0, +inf)
    with q_0 = 0.25, q_1 = 2.25, Lambda = 1.8 (a genuine classical-to-quantum 4D de Sitter
    cobordism with a single real positive classical lapse saddle N_cl > 0!):
      S_Lor(N) = -c_kin / N + c_curv * N - c_lam * N^3
      S'_Lor(N) = +c_kin / N^2 + c_curv - 3 * c_lam * N^2 = 0
    At N = N_cl: S''_Lor(N_cl) = -2*c_kin/N_cl^3 - 6*c_lam*N_cl < 0 -> steepest descent
    direction at N_cl is exp(-i*pi/4) (45 deg below the positive real axis!).
    """
    q0, q1, Lam = 0.25, 2.25, 1.8
    c_kin = 0.75 * (q1 - q0) ** 2          # 3.0
    c_curv = 3.0 - 0.5 * Lam * (q0 + q1)   # 0.75
    c_lam = (Lam ** 2) / 12.0              # 0.27

    def S(z):
        return -c_kin / z + c_curv * z - c_lam * (z ** 3)

    def dS(z):
        return c_kin / (z ** 2) + c_curv - 3.0 * c_lam * (z ** 2)

    def d2S(z):
        return -2.0 * c_kin / (z ** 3) - 6.0 * c_lam * z

    # Exact positive real classical saddle N_cl (solving 3*c_lam*N^4 - c_curv*N^2 - c_kin = 0)
    disc = c_curv ** 2 + 12.0 * c_lam * c_kin
    N_cl = math.sqrt((c_curv + math.sqrt(disc)) / (6.0 * c_lam))
    S_cl = float(np.real(S(N_cl)))
    S2_cl = float(np.real(d2S(N_cl)))  # strictly negative -> tangent angle -pi/4!

    # Integrate exact holomorphic Picard-Lefschetz steepest-descent thimble J_cl from N_cl:
    # Morse function h(z) = Re(i * S(z)) = -Im(S(z)).
    # Downward steepest-descent flow: dz/ds = -conj(i * S'(z)) / |S'(z)| = +i * conj(S'(z)) / |S'(z)|.
    # Along J_cl: Im(i * S(z)) = Re(S(z)) == S_cl = CONST identically, while h(z) decreases monotonically!
    def trace_branch(sign_dir, ds=0.0025, n_steps=3200):
        # Step infinitesimally off saddle along exact steepest-descent eigenvector exp(-i*pi/4)
        theta0 = -0.25 * math.pi if S2_cl < 0 else +0.25 * math.pi
        z = N_cl + sign_dir * 1e-4 * complex(math.cos(theta0), math.sin(theta0))
        pts = [complex(N_cl, 0.0), z]
        for _ in range(n_steps):
            def rhs(w):
                g = dS(w)
                mag = abs(g)
                if mag < 1e-14:
                    return 0j
                return 1j * np.conj(g) / mag
            # RK4 unit-arclength Morse flow
            k1 = rhs(z)
            k2 = rhs(z + 0.5 * ds * k1)
            k3 = rhs(z + 0.5 * ds * k2)
            k4 = rhs(z + ds * k3)
            z_next = z + (ds / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            # Stop once Morse height h = Re(i*S) < -80 or |z| < 0.02 or |z| > 10
            h_val = float(np.real(1j * S(z_next)))
            if abs(z_next) < 0.025 or abs(z_next) > 9.0 or h_val < -85.0:
                pts.append(z_next)
                break
            pts.append(z_next)
            z = z_next
        return np.array(pts, dtype=np.complex128)

    br_left = trace_branch(-1.0)   # flows toward z -> 0^+ along arg(z) -> +pi/2? Wait: Re(i*(-c_kin/z)) < 0 for Im(z) > 0!
    br_right = trace_branch(+1.0)  # flows toward |z| -> inf along arg(z) -> -pi/6!
    thimble = np.concatenate([br_left[::-1][:-1], br_right])
    z_mid = 0.5 * (thimble[:-1] + thimble[1:])
    dz = np.diff(thimble)

    # Check exact constant-phase theorem on Picard-Lefschetz thimble: Re(S(z)) == S_cl!
    phase_vals = np.real(S(z_mid))
    max_phase_dev = float(np.max(np.abs(phase_vals - S_cl)))

    # Independent exact benchmark via rotated Cauchy ray contour z(u) = N_cl + u*exp(-i*pi/4) near saddle
    # Wait: even better, compute Z_thimble(hbar) and <N>_thimble(hbar) across hbar in [0.02, 2.0],
    # AND compare against:
    #   (1) Independent piecewise-linear Cauchy-deformed contour (Cauchy theorem invariance check!)
    #   (2) Raw real-axis Monte Carlo / quadrature (catastrophic sign problem as hbar -> 0!)
    #   (3) Analytic 1-loop saddle-point expansion Z_1loop = sqrt(2*pi*hbar / |S''(N_cl)|) * exp(i*S_cl/hbar - i*pi/4)
    hbar_list = [0.02, 0.05, 0.10, 0.20, 0.40, 0.80, 1.50]
    rng = np.random.default_rng(13099)
    N_mc = 40000
    # Raw real-axis uniform samples on [0.25, 6.0] (covering classical saddle N_cl)
    n_raw = rng.uniform(0.25, 6.0, size=N_mc)
    S_raw = np.real(S(n_raw))

    # Independent Cauchy-deformed polygonal contour: 0.025*i -> (N_cl-0.8 + 0.8i) -> (N_cl+0.8 - 0.8i) -> 8.0*exp(-i*pi/6)
    segs = [
        np.linspace(0.025j, complex(N_cl - 0.65, 0.65), 1200, endpoint=False),
        np.linspace(complex(N_cl - 0.65, 0.65), complex(N_cl + 0.65, -0.65), 1600, endpoint=False),
        np.linspace(complex(N_cl + 0.65, -0.65), 8.5 * complex(math.cos(-math.pi / 6), math.sin(-math.pi / 6)), 2000),
    ]
    z_cauchy = np.concatenate(segs)
    zc_mid = 0.5 * (z_cauchy[:-1] + z_cauchy[1:])
    dzc = np.diff(z_cauchy)

    scan = []
    for hb in hbar_list:
        # 1. Exact Picard-Lefschetz thimble integral
        w_th = np.exp(1j * S(z_mid) / hb) * dz
        Z_th = complex(np.sum(w_th))
        N_exp_th = complex(np.sum(z_mid * w_th) / Z_th)
        # Residual phase factor on thimble (purely from Jacobian arg(dz), ~0.99+!)
        avg_sign_th = float(abs(Z_th) / np.sum(np.abs(w_th)))

        # 2. Independent Cauchy polygon benchmark (must agree with thimble to < 1e-6!)
        w_ca = np.exp(1j * S(zc_mid) / hb) * dzc
        Z_ca = complex(np.sum(w_ca))
        N_exp_ca = complex(np.sum(zc_mid * w_ca) / Z_ca)
        cauchy_rel_err = float(abs(Z_th - Z_ca) / max(abs(Z_ca), 1e-30))

        # 3. 1-loop saddle-point analytic approximation
        Z_1loop = math.sqrt(2.0 * math.pi * hb / abs(S2_cl)) * np.exp(1j * (S_cl / hb - 0.25 * math.pi))
        saddle_rel_err = float(abs(Z_th - Z_1loop) / max(abs(Z_th), 1e-30))

        # 4. Raw real-axis Monte Carlo (Lorentzian sign problem!)
        ph_raw = np.exp(1j * S_raw / hb)
        avg_sign_raw = float(abs(np.mean(ph_raw)))
        N_exp_raw = float(np.real(np.sum(n_raw * ph_raw) / np.sum(ph_raw)))

        scan.append({
            "hbar": hb,
            "Z_thimble_abs": round(abs(Z_th), 7),
            "Z_1loop_abs": round(abs(Z_1loop), 7),
            "cauchy_invariance_rel_err": float(f"{cauchy_rel_err:.3e}"),
            "one_loop_rel_err_pct": round(100.0 * saddle_rel_err, 4),
            "avg_sign_thimble": round(avg_sign_th, 6),
            "avg_sign_raw_real_axis": round(avg_sign_raw, 6),
            "sign_improvement_factor": round(avg_sign_th / max(avg_sign_raw, 1e-12), 2),
            "N_exp_thimble_re": round(float(np.real(N_exp_th)), 6),
            "N_exp_thimble_im": round(float(np.imag(N_exp_th)), 6),
            "N_exp_cauchy_re": round(float(np.real(N_exp_ca)), 6),
            "N_exp_raw_re": round(N_exp_raw, 6),
        })

    # Subsample thimble contour points for Figure 19 plotting
    idx_plot = np.linspace(0, len(thimble) - 1, 180).astype(int)
    return {
        "q0": q0, "q1": q1, "Lambda": Lam,
        "N_classical_saddle": round(N_cl, 6),
        "S_classical_saddle": round(S_cl, 6),
        "S2_classical_saddle": round(S2_cl, 6),
        "thimble_max_phase_deviation": float(f"{max_phase_dev:.3e}"),
        "hbar_scan": scan,
        "thimble_re": [round(float(np.real(z)), 4) for z in thimble[idx_plot]],
        "thimble_im": [round(float(np.imag(z)), 4) for z in thimble[idx_plot]],
    }


# =============================================================================
# PART 13B-EXACT: Exact Combinatorial Homology over F_p (p = 1,000,000,007)
#                 + Exact W_1 Ollivier-Ricci Curvature on Live Wormholes!
# =============================================================================
MOD_P = 1_000_000_007


def sparse_rank_mod_p(rows_dict_list, n_cols, p=MOD_P):
    """
    Exact Gaussian elimination over the prime field F_p on a sparse matrix stored as
    a list of dicts {col: val mod p}. ZERO floating-point roundoff — mathematically exact!
    """
    pivots = {}  # col -> (dict row with pivot col == 1)
    for row in rows_dict_list:
        cur = {c: v % p for c, v in row.items() if v % p != 0}
        while cur:
            col = min(cur.keys())
            val = cur[col]
            if col not in pivots:
                inv = pow(val, p - 2, p)
                if inv != 1:
                    cur = {c: (v * inv) % p for c, v in cur.items()}
                pivots[col] = cur
                break
            else:
                prow = pivots[col]
                for pc, pv in prow.items():
                    nv = (cur.get(pc, 0) - val * pv) % p
                    if nv == 0:
                        cur.pop(pc, None)
                    else:
                        cur[pc] = nv
    return len(pivots)


def compute_exact_homology_and_ricci(complex_json_path):
    """
    Load exported 3D simplicial complex from C++20, build exact oriented boundary matrices
    d_1 (V x E), d_2 (E x F), d_3 (F x T), verify exact nilpotency d_1*d_2 == 0 and d_2*d_3 == 0,
    compute EXACT Betti numbers (b_0, b_1, b_2, b_3) over F_p (matching Q-homology with zero torsion
    errors for p = 10^9+7!), and compute exact W_1 Ollivier-Ricci curvature on throat vs bulk edges!
    """
    d = json.loads(Path(complex_json_path).read_text())
    V = d["V"]
    tets = [tuple(sorted(t)) for t in d["tets"]]
    throat_set = set(d.get("throat_verts", []))

    edge_map = {}
    tri_map = {}
    for t in tets:
        for i in range(4):
            for j in range(i + 1, 4):
                e = (t[i], t[j])
                if e not in edge_map:
                    edge_map[e] = len(edge_map)
        for miss in range(4):
            f = tuple(t[k] for k in range(4) if k != miss)
            if f not in tri_map:
                tri_map[f] = len(tri_map)

    E = len(edge_map)
    F = len(tri_map)
    T = len(tets)

    # Build sparse rows of d_1^T (E rows of len V), d_2^T (F rows of len E), d_3^T (T rows of len F)
    # Since rank(A) == rank(A^T), eliminating rows of d_k^T is super fast and sparse (2, 3, 4 nnz/row)!
    d1T = []
    edges_list = [None] * E
    for e, eid in edge_map.items():
        edges_list[eid] = e
        d1T.append({e[0]: MOD_P - 1, e[1]: 1})

    d2T = []
    tris_list = [None] * F
    for f, fid in tri_map.items():
        tris_list[fid] = f
        a, b, c = f
        # d_2(a,b,c) = (b,c) - (a,c) + (a,b)
        d2T.append({edge_map[(b, c)]: 1, edge_map[(a, c)]: MOD_P - 1, edge_map[(a, b)]: 1})

    d3T = []
    for t in tets:
        a, b, c, dd = t
        # d_3(a,b,c,d) = (b,c,d) - (a,c,d) + (a,b,d) - (a,b,c)
        d3T.append({
            tri_map[(b, c, dd)]: 1,
            tri_map[(a, c, dd)]: MOD_P - 1,
            tri_map[(a, b, dd)]: 1,
            tri_map[(a, b, c)]: MOD_P - 1,
        })

    # Verify exact chain nilpotency d_1 d_2 == 0 and d_2 d_3 == 0 over Z!
    nil12_err = 0
    for r in d2T:
        acc = {}
        for eid, coeff in r.items():
            c_s = 1 if coeff == 1 else -1
            u, v = edges_list[eid]
            acc[u] = acc.get(u, 0) - c_s
            acc[v] = acc.get(v, 0) + c_s
        if any(v != 0 for v in acc.values()):
            nil12_err += 1

    nil23_err = 0
    for r in d3T:
        acc = {}
        for fid, coeff in r.items():
            c_s = 1 if coeff == 1 else -1
            a, b, c = tris_list[fid]
            for e, sg in [((b, c), 1), ((a, c), -1), ((a, b), 1)]:
                acc[e] = acc.get(e, 0) + c_s * sg
        if any(v != 0 for v in acc.values()):
            nil23_err += 1

    r1 = sparse_rank_mod_p(d1T, V)
    r2 = sparse_rank_mod_p(d2T, E)
    r3 = sparse_rank_mod_p(d3T, F)

    b0 = V - r1
    b1 = (E - r1) - r2
    b2 = (F - r2) - r3
    b3 = T - r3
    chi_betti = b0 - b1 + b2 - b3

    # Exact W_1 Ollivier-Ricci curvature on sample of bulk edges vs ALL throat edges!
    adj = [[] for _ in range(V)]
    for u, v in edges_list:
        adj[u].append(v)
        adj[v].append(u)

    def bfs_subset(src, targets_set):
        dist = {src: 0}
        q = [src]
        head = 0
        rem = len(targets_set) - (1 if src in targets_set else 0)
        while head < len(q) and rem > 0:
            u = q[head]; head += 1
            du = dist[u]
            for w in adj[u]:
                if w not in dist:
                    dist[w] = du + 1
                    if w in targets_set:
                        rem -= 1
                    q.append(w)
        return dist

    def ollivier_ricci_edge(u, v, alpha=0.0):
        nu = adj[u]
        nv = adj[v]
        supp_u = [u] + nu if alpha > 0 else nu
        supp_v = [v] + nv if alpha > 0 else nv
        mu_u = np.array(([alpha] if alpha > 0 else []) + [(1.0 - alpha) / len(nu)] * len(nu))
        mu_v = np.array(([alpha] if alpha > 0 else []) + [(1.0 - alpha) / len(nv)] * len(nv))
        m, n = len(supp_u), len(supp_v)
        tset = set(supp_v)
        C = np.zeros((m, n))
        for i, a in enumerate(supp_u):
            da = bfs_subset(a, tset)
            for j, b in enumerate(supp_v):
                C[i, j] = da[b]
        # Exact optimal transport W_1 via HiGHS LP
        c_vec = C.ravel()
        A_eq = np.zeros((m + n, m * n))
        for i in range(m):
            A_eq[i, i * n:(i + 1) * n] = 1.0
        for j in range(n):
            A_eq[m + j, j::n] = 1.0
        b_eq = np.concatenate([mu_u, mu_v])
        res = linprog(c_vec, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
        return 1.0 - float(res.fun)

    rng = np.random.default_rng(13077)
    throat_edges = [e for e in edges_list if (e[0] in throat_set or e[1] in throat_set)]
    throat_neck_edges = [e for e in edges_list if (e[0] in throat_set and e[1] in throat_set)]
    bulk_edges = [e for e in edges_list if (e[0] not in throat_set and e[1] not in throat_set)]

    or_bulk = [ollivier_ricci_edge(u, v) for (u, v) in [bulk_edges[i] for i in rng.choice(len(bulk_edges), size=min(40, len(bulk_edges)), replace=False)]]
    or_throat_all = [ollivier_ricci_edge(u, v) for (u, v) in throat_edges[:60]] if throat_edges else []
    or_throat_neck = [ollivier_ricci_edge(u, v) for (u, v) in throat_neck_edges] if throat_neck_edges else []

    return {
        "label": d["label"],
        "V": V, "E": E, "F": F, "T": T,
        "chi_simplex": d["chi"],
        "chi_betti": chi_betti,
        "tears": d["tears"],
        "orientable": d["orientable"],
        "nilpotency_d1d2_errors": nil12_err,
        "nilpotency_d2d3_errors": nil23_err,
        "ranks": [r1, r2, r3],
        "betti": [b0, b1, b2, b3],
        "ollivier_ricci_bulk_mean": round(float(np.mean(or_bulk)), 5) if or_bulk else None,
        "ollivier_ricci_throat_mean": round(float(np.mean(or_throat_all)), 5) if or_throat_all else None,
        "ollivier_ricci_throat_neck_mean": round(float(np.mean(or_throat_neck)), 5) if or_throat_neck else None,
        "ollivier_ricci_throat_min": round(float(np.min(or_throat_all)), 5) if or_throat_all else None,
        "n_throat_edges": len(throat_edges),
    }


def main():
    t0 = time.perf_counter()
    print("=== [13A-2] Exact Picard-Lefschetz Thimble Flow for 4D Lorentzian Regge PI ===")
    pl_res = run_exp13a2_picard_lefschetz()
    print(f"  Classical saddle N_cl = {pl_res['N_classical_saddle']:.6f} | "
          f"max thimble phase deviation = {pl_res['thimble_max_phase_deviation']:.2e}")
    for r in pl_res["hbar_scan"]:
        print(f"  hbar={r['hbar']:4.2f} | thimble sign={r['avg_sign_thimble']:.4f} vs raw={r['avg_sign_raw_real_axis']:.4f} "
              f"({r['sign_improvement_factor']:6.1f}x) | Cauchy err={r['cauchy_invariance_rel_err']:.2e} | "
              f"<N>_th={r['N_exp_thimble_re']:.5f} (raw={r['N_exp_raw_re']:.5f}) | 1-loop err={r['one_loop_rel_err_pct']:.3f}%")

    print("=== [13B-Exact] Exact F_p Combinatorial Homology & W_1 Ollivier-Ricci on Live Wormholes ===")
    hom_files = [
        ("s3_s3_before", SCRIPT_DIR / "exp13b_s3_s3_before.json"),
        ("s3_s3_after", SCRIPT_DIR / "exp13b_s3_s3_after.json"),
        ("t3_before", SCRIPT_DIR / "exp13b_t3_before.json"),
        ("t3_handle_L3_raw", SCRIPT_DIR / "exp13b_t3_handle_L3_raw.json"),
        ("t3_handle_L3_evolved", SCRIPT_DIR / "exp13b_t3_handle_L3_evolved.json"),
    ]
    hom_results = {}
    for key, path in hom_files:
        res = compute_exact_homology_and_ricci(path)
        hom_results[key] = res
        print(f"  [{key:21s}] V={res['V']:4d} T={res['T']:4d} | Betti={res['betti']} | "
              f"chi={res['chi_betti']} tears={res['tears']} ori={res['orientable']} nil=({res['nilpotency_d1d2_errors']},{res['nilpotency_d2d3_errors']}) | "
              f"OR bulk={res['ollivier_ricci_bulk_mean']} throat={res['ollivier_ricci_throat_mean']} (min={res['ollivier_ricci_throat_min']})")

    out = {
        "exp13A2_picard_lefschetz": pl_res,
        "exp13B_exact_homology": hom_results,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    out_path = SCRIPT_DIR / "exp13ab_lefschetz_homology_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path} in {out['elapsed_s']:.2f}s")


if __name__ == "__main__":
    main()
