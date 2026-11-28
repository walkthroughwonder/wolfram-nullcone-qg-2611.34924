#!/usr/bin/env python3
"""
Experiment 10A: Exact 3D Simplicial Regge-Einstein Spin-2 Spectrum,
Helicity-±2 Orthogonality, Discrete UV Dispersion, and Live-Pachner
Topological Gauge Invariance.

Author: Edwin Rosero (with Google Gemini 4)
"""

import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, eigvals


def build_jittered_waveguide(Lx=3, Ly=3, Lz=24, jitter=0.08, seed=42):
    """Build irregular jittered periodic Kuhn triangulation of T^3."""
    rng = np.random.default_rng(seed)
    V = Lx * Ly * Lz
    box = np.array([float(Lx), float(Ly), float(Lz)])

    def vid(x, y, z):
        return ((x % Lx) * Ly + (y % Ly)) * Lz + (z % Lz)

    coords = np.zeros((V, 3), dtype=np.float64)
    for x in range(Lx):
        for y in range(Ly):
            for z in range(Lz):
                coords[vid(x, y, z)] = np.array([x, y, z], dtype=np.float64) + rng.uniform(
                    -jitter, jitter, size=3
                )
    coords = np.mod(coords, box)

    tets = []
    for x in range(Lx):
        for y in range(Ly):
            for z in range(Lz):
                v000 = vid(x, y, z)
                v100 = vid(x + 1, y, z)
                v010 = vid(x, y + 1, z)
                v001 = vid(x, y, z + 1)
                v110 = vid(x + 1, y + 1, z)
                v101 = vid(x + 1, y, z + 1)
                v011 = vid(x, y + 1, z + 1)
                v111 = vid(x + 1, y + 1, z + 1)
                tets.append(tuple(sorted((v000, v100, v110, v111))))
                tets.append(tuple(sorted((v000, v100, v101, v111))))
                tets.append(tuple(sorted((v000, v010, v110, v111))))
                tets.append(tuple(sorted((v000, v010, v011, v111))))
                tets.append(tuple(sorted((v000, v001, v101, v111))))
                tets.append(tuple(sorted((v000, v001, v011, v111))))

    return coords, tets, box


def min_img_vec(dx, box):
    return dx - box * np.round(dx / box)


def signed_tet_vol_local(pa, pb, pc, pd):
    return np.linalg.det(np.stack([pb - pa, pc - pa, pd - pa], axis=1)) / 6.0


def apply_convex_pachner_23_flips(coords, tets, box, target_flips=120, seed=137):
    """
    Execute strictly convex Euclidean Pachner 2-3 bistellar flips on a periodic 3-manifold
    so the flat Euclidean embedding (zero deficit angles) and chi=0 remain EXACT.
    """
    rng = np.random.default_rng(seed)
    tet_list = [tuple(sorted(t)) for t in tets]
    alive = [True] * len(tet_list)

    tri_to_tets = defaultdict(list)
    edge_set = set()
    for tid, t in enumerate(tet_list):
        a, b, c, d = t
        for tri in ((a, b, c), (a, b, d), (a, c, d), (b, c, d)):
            tri_to_tets[tri].append(tid)
        for u, v in ((a, b), (a, c), (a, d), (b, c), (b, d), (c, d)):
            edge_set.add((u, v))

    # Build list of candidate triangles
    flips_done = 0
    tris = list(tri_to_tets.keys())
    rng.shuffle(tris)

    for tri in tris:
        if flips_done >= target_flips:
            break
        tids = tri_to_tets.get(tri, [])
        if len(tids) != 2:
            continue
        t0, t1 = tids[0], tids[1]
        if not (alive[t0] and alive[t1]):
            continue
        a, b, c = tri
        p = [u for u in tet_list[t0] if u not in tri][0]
        q = [u for u in tet_list[t1] if u not in tri][0]
        if p == q:
            continue
        new_edge = (p, q) if p < q else (q, p)
        if new_edge in edge_set:
            continue

        # Local tangent-space coordinates anchored at vertex a (periodic unwrapped)
        pa = np.zeros(3)
        pb = min_img_vec(coords[b] - coords[a], box)
        pc = min_img_vec(coords[c] - coords[a], box)
        pp = min_img_vec(coords[p] - coords[a], box)
        pq = min_img_vec(coords[q] - coords[a], box)

        # Ensure edge (p,q) isn't wrapping across half-box or overly stretched (avoid sliver tets)
        dpq = pq - pp
        if np.any(np.abs(dpq) >= 0.45 * box) or float(np.linalg.norm(dpq)) > 2.45:
            continue

        # Check strict convexity of bipyramid (p, q; a, b, c):
        # Line segment p->q must intersect the strict interior of triangle (a, b, c).
        # Equivalently: parent tets (a,b,c,p) and (a,b,c,q) lie on opposite sides of plane (a,b,c),
        # AND the 3 child tets (p,q,a,b), (p,q,b,c), (p,q,c,a) all have strictly the SAME sign
        # and sum of absolute volumes equals sum of parent absolute volumes!
        v_p = signed_tet_vol_local(pa, pb, pc, pp)
        v_q = signed_tet_vol_local(pa, pb, pc, pq)
        if v_p * v_q >= 0.0:
            continue
        vol_parent = abs(v_p) + abs(v_q)
        if vol_parent < 1e-4:
            continue

        vc0 = signed_tet_vol_local(pp, pq, pa, pb)
        vc1 = signed_tet_vol_local(pp, pq, pb, pc)
        vc2 = signed_tet_vol_local(pp, pq, pc, pa)
        # All 3 child tets must have strictly same sign and non-degenerate volume
        min_child = min(abs(vc0), abs(vc1), abs(vc2))
        if min_child < 0.12 * vol_parent:
            continue
        if not ((vc0 > 0 and vc1 > 0 and vc2 > 0) or (vc0 < 0 and vc1 < 0 and vc2 < 0)):
            continue
        if abs((abs(vc0) + abs(vc1) + abs(vc2)) - vol_parent) > 1e-10 * vol_parent:
            continue

        # Execute exact Pachner 2-3 flip!
        alive[t0] = False
        alive[t1] = False
        for old_tid in (t0, t1):
            oa, ob, oc, od = tet_list[old_tid]
            for ot in ((oa, ob, oc), (oa, ob, od), (oa, oc, od), (ob, oc, od)):
                if old_tid in tri_to_tets[ot]:
                    tri_to_tets[ot].remove(old_tid)

        new_tets = [
            tuple(sorted((p, q, a, b))),
            tuple(sorted((p, q, b, c))),
            tuple(sorted((p, q, c, a))),
        ]
        for nt in new_tets:
            ntid = len(tet_list)
            tet_list.append(nt)
            alive.append(True)
            na, nb, nc, nd = nt
            for ntri in ((na, nb, nc), (na, nb, nd), (na, nc, nd), (nb, nc, nd)):
                tri_to_tets[ntri].append(ntid)
        edge_set.add(new_edge)
        flips_done += 1

    final_tets = [tet_list[i] for i in range(len(tet_list)) if alive[i]]
    return final_tets, flips_done


def tet_dihedrals_from_s(s6):
    """
    Exact dihedral angles for a tetrahedron from its 6 squared edge lengths
    s6 = [s01, s02, s03, s12, s13, s23] via Cayley-Menger / Gram matrix.
    """
    s01, s02, s03, s12, s13, s23 = s6
    # Gram matrix of edge vectors e1=x1-x0, e2=x2-x0, e3=x3-x0:
    # g_ij = 0.5*(s_{0i} + s_{0j} - s_{ij})
    G = np.array(
        [
            [s01, 0.5 * (s01 + s02 - s12), 0.5 * (s01 + s03 - s13)],
            [0.5 * (s01 + s02 - s12), s02, 0.5 * (s02 + s03 - s23)],
            [0.5 * (s01 + s03 - s13), 0.5 * (s02 + s03 - s23), s03],
        ],
        dtype=np.float64,
    )
    # Vertex normals in barycentric coords: N^T G^{-1} N gives face normal inner products.
    # Let f_k be outward normal of face opposite vertex k (k=0,1,2,3):
    # In dual basis of (e1,e2,e3):
    # n1 = -G^{-1} u1, n2 = -G^{-1} u2, n3 = -G^{-1} u3, n0 = -(n1+n2+n3)
    # So Gram matrix of face normals is F = B^T G^{-1} B where B has cols [(-1,-1,-1), (1,0,0), (0,1,0), (0,0,1)]
    Ginv = np.linalg.inv(G)
    # rows of C = [-1,-1,-1; 1,0,0; 0,1,0; 0,0,1]
    s_col = -np.sum(Ginv, axis=1)
    s_tot = -np.sum(s_col)
    F = np.empty((4, 4), dtype=np.float64)
    F[0, 0] = s_tot
    F[0, 1:] = s_col
    F[1:, 0] = s_col
    F[1:, 1:] = Ginv
    norms = np.sqrt(np.diag(F))
    # Edge (a,b) is opposite faces (c,d) where {a,b,c,d}={0,1,2,3}
    # Dihedral angle at edge (a,b) is arccos(-F[c,d] / (norms[c]*norms[d]))
    # Order of s6: (0,1)->opp(2,3), (0,2)->opp(1,3), (0,3)->opp(1,2),
    #              (1,2)->opp(0,3), (1,3)->opp(0,2), (2,3)->opp(0,1)
    opp = ((2, 3), (1, 3), (1, 2), (0, 3), (0, 2), (0, 1))
    th = np.empty(6, dtype=np.float64)
    for idx, (c, d) in enumerate(opp):
        val = -F[c, d] / (norms[c] * norms[d])
        val = max(-1.0, min(1.0, val))
        th[idx] = math.acos(val)
    return th


def analyze_triangulation(name, coords, tets, box, check_dw=False):
    t_start = time.perf_counter()
    V = len(coords)
    T = len(tets)
    Lx, Ly, Lz = int(box[0]), int(box[1]), int(box[2])

    # Build edge & triangle indexing + verify manifold invariants
    edge_to_id = {}
    edges = []
    tris = defaultdict(int)
    tet_eids = np.zeros((T, 6), dtype=np.int32)
    tet_local_coords = np.zeros((T, 4, 3), dtype=np.float64)
    tet_vols = np.zeros(T, dtype=np.float64)

    for tid, (v0, v1, v2, v3) in enumerate(tets):
        verts = (v0, v1, v2, v3)
        for f in ((v0, v1, v2), (v0, v1, v3), (v0, v2, v3), (v1, v2, v3)):
            tris[f] += 1
        p0 = np.zeros(3)
        p1 = min_img_vec(coords[v1] - coords[v0], box)
        p2 = min_img_vec(coords[v2] - coords[v0], box)
        p3 = min_img_vec(coords[v3] - coords[v0], box)
        tet_local_coords[tid] = np.stack([p0, p1, p2, p3], axis=0)
        tet_vols[tid] = abs(np.linalg.det(np.stack([p1, p2, p3], axis=1))) / 6.0

        pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
        for k, (ia, ib) in enumerate(pairs):
            u, w = verts[ia], verts[ib]
            key = (u, w) if u < w else (w, u)
            eid = edge_to_id.get(key)
            if eid is None:
                eid = len(edges)
                edge_to_id[key] = eid
                edges.append(key)
            tet_eids[tid, k] = eid

    E = len(edges)
    F = len(tris)
    chi = V - E + F - T
    bad_tris = sum(1 for cnt in tris.values() if cnt != 2)

    # Edge vectors, lengths, squared lengths, and midpoints
    edge_vecs = np.zeros((E, 3), dtype=np.float64)
    edge_mids = np.zeros((E, 3), dtype=np.float64)
    for eid, (u, w) in enumerate(edges):
        dv = min_img_vec(coords[w] - coords[u], box)
        edge_vecs[eid] = dv
        edge_mids[eid] = np.mod(coords[u] + 0.5 * dv, box)
    s0 = np.sum(edge_vecs ** 2, axis=1)
    l0 = np.sqrt(s0)

    # Assemble exact Regge Hessian H_{ee'} = d^2(sum l_e delta_e)/(ds_e ds_e')
    # By Schlafli identity: dS/ds_e = (delta_e)/(2 l_e).
    # At flat background (delta_e = 0):
    #   H_{ee'} = d/ds_e' (delta_e / (2 l_e)) = - (1 / (2 l_e)) * sum_{t ni e,e'} d(theta_{e,t})/ds_{e'}
    # And symmetrize (guaranteed symmetric by Schlafli!).
    H = np.zeros((E, E), dtype=np.float64)
    G_pos = np.zeros((E, E), dtype=np.float64)
    G_dw = np.zeros((E, E), dtype=np.float64) if check_dw else None
    theta_sum = np.zeros(E, dtype=np.float64)

    # Exact symmetric metric basis ordering: h = [h_xx, h_yy, h_zz, h_xy, h_xz, h_yz]
    # ds_e = dx^2 h_xx + dy^2 h_yy + dz^2 h_zz + 2 dx dy h_xy + 2 dx dz h_xz + 2 dy dz h_yz
    # Standard inner product: h_ij h^ij = h_xx^2 + h_yy^2 + h_zz^2 + 2(h_xy^2 + h_xz^2 + h_yz^2)
    M_pos = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    # DeWitt supermetric: G^{ijkl} = 0.5(g^{ik}g^{jl}+g^{il}g^{jk}) - g^{ij}g^{kl}
    # -> h_ij h^ij - (tr h)^2
    M_dw = M_pos.copy()
    M_dw[:3, :3] -= 1.0

    # Also build P1-FEM massless scalar (K_phi, M_phi) on exact same mesh
    K_phi = np.zeros((V, V), dtype=np.float64)
    M_phi = np.zeros((V, V), dtype=np.float64)

    eps_fd = 1e-6
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))

    # Store per-tet D^{-1} for TT projection of eigenvectors
    tet_Dinv = np.zeros((T, 6, 6), dtype=np.float64)

    for tid in range(T):
        eids = tet_eids[tid]
        s_loc = s0[eids].copy()
        th0 = tet_dihedrals_from_s(s_loc)
        for k in range(6):
            theta_sum[eids[k]] += th0[k]

        # Central difference Jacobian d(theta_k)/d(s_j) on this tet (exact to ~1e-11)
        J = np.zeros((6, 6), dtype=np.float64)
        for j in range(6):
            ds = eps_fd * s_loc[j]
            s_p = s_loc.copy()
            s_m = s_loc.copy()
            s_p[j] += ds
            s_m[j] -= ds
            J[:, j] = (tet_dihedrals_from_s(s_p) - tet_dihedrals_from_s(s_m)) / (2.0 * ds)

        # Contribution to H: -1/(2 l_e) * J_{kj}
        for k in range(6):
            ek = eids[k]
            coef = -0.5 / l0[ek]
            for j in range(6):
                H[ek, eids[j]] += coef * J[k, j]

        # Local bijection D_tau: h6 -> ds6
        pts = tet_local_coords[tid]
        D = np.zeros((6, 6), dtype=np.float64)
        for k, (ia, ib) in enumerate(pairs):
            d = pts[ib] - pts[ia]
            D[k, 0] = d[0] * d[0]
            D[k, 1] = d[1] * d[1]
            D[k, 2] = d[2] * d[2]
            D[k, 3] = 2.0 * d[0] * d[1]
            D[k, 4] = 2.0 * d[0] * d[2]
            D[k, 5] = 2.0 * d[1] * d[2]
        Dinv = np.linalg.inv(D)
        tet_Dinv[tid] = Dinv
        Vt = tet_vols[tid]

        Gp_loc = Vt * (Dinv.T @ M_pos @ Dinv)
        G_pos[np.ix_(eids, eids)] += Gp_loc
        if check_dw:
            Gdw_loc = Vt * (Dinv.T @ M_dw @ Dinv)
            G_dw[np.ix_(eids, eids)] += Gdw_loc

        # P1-FEM scalar stiffness & consistent mass on exact same tet
        Emat = np.stack([pts[1] - pts[0], pts[2] - pts[0], pts[3] - pts[0]], axis=0)  # 3x3 rows
        # grad phi_1,2,3 = cols of Emat^{-1}; grad phi_0 = -(grad1+grad2+grad3)
        Einv = np.linalg.inv(Emat)
        grads = np.zeros((4, 3), dtype=np.float64)
        grads[1:, :] = Einv.T
        grads[0, :] = -np.sum(grads[1:, :], axis=0)
        verts = tets[tid]
        Ke = Vt * (grads @ grads.T)
        Me = (Vt / 20.0) * (np.ones((4, 4)) + np.eye(4))
        for a_i in range(4):
            va = verts[a_i]
            for b_i in range(4):
                vb = verts[b_i]
                K_phi[va, vb] += Ke[a_i, b_i]
                M_phi[va, vb] += Me[a_i, b_i]

    deficits = 2.0 * math.pi - theta_sum
    max_flat_deficit = float(np.max(np.abs(deficits)))
    hessian_asym = float(np.max(np.abs(H - H.T)))
    H = 0.5 * (H + H.T)
    G_pos = 0.5 * (G_pos + G_pos.T)

    # Exact discrete diffeomorphism nullspace Z_diff (E x 3V):
    # Moving vertex v by dv shifts edge e=(u,w) squared length by ds_e = 2 (x_w - x_u) . (dv_w - dv_u)
    Z_diff = np.zeros((E, 3 * V), dtype=np.float64)
    for eid, (u, w) in enumerate(edges):
        dv = edge_vecs[eid]
        Z_diff[eid, 3 * w : 3 * w + 3] = 2.0 * dv
        Z_diff[eid, 3 * u : 3 * u + 3] = -2.0 * dv
    max_diffeo_res = float(np.max(np.abs(H @ Z_diff)))

    # Solve exact generalized eigenproblem (-4 H) v = omega^2 G_pos v
    evals, evecs = eigh(-4.0 * H, G_pos)

    tol_zero = 1e-5
    n_conf = int(np.sum(evals < -tol_zero))
    n_zero = int(np.sum(np.abs(evals) <= tol_zero))
    n_pos = int(np.sum(evals > tol_zero))

    # Optional ADM-DeWitt diagnostic
    dw_complex_modes = None
    dw_max_imag = None
    if check_dw:
        G_dw = 0.5 * (G_dw + G_dw.T)
        # Solve on orthogonal complement of exact zero modes (via standard inv or general eig)
        # Project onto non-zero subspace of (-4H) using G_pos-orthonormal eigenvectors
        nz_mask = np.abs(evals) > tol_zero
        U_nz = evecs[:, nz_mask]
        A_red = U_nz.T @ (-4.0 * H) @ U_nz
        B_red = U_nz.T @ G_dw @ U_nz
        dw_eigs = eigvals(A_red, B_red)
        imag_parts = np.abs(np.imag(dw_eigs))
        dw_complex_modes = int(np.sum(imag_parts > 1e-4))
        dw_max_imag = float(np.max(imag_parts))

    # Scalar dispersion on exact same mesh (both consistent mass M_phi and lumped mass M_lump)
    phi_evals, phi_evecs = eigh(K_phi, M_phi)
    M_lump = np.diag(np.sum(M_phi, axis=1))
    phi_lump_evals, phi_lump_evecs = eigh(K_phi, M_lump)
    z_verts = coords[:, 2]

    # Helper to compute per-tet metric h6(tau) from an edge perturbation eigenvector ds
    # and project onto longitudinal plane waves exp(i k_z z) for each polarization component:
    # h_+ = (h_xx - h_yy)/sqrt(2), h_x = sqrt(2) h_xy, trace = (h_xx+h_yy+h_zz)/sqrt(3), etc.
    tet_z = np.zeros(T, dtype=np.float64)
    for tid in range(T):
        v0 = tets[tid][0]
        tet_z[tid] = (coords[v0, 2] + np.mean(tet_local_coords[tid, :, 2])) % Lz

    def tt_overlap_for_kz(vec_ds, kz):
        # Compute cell-wise metric tensor h6[tid] = Dinv[tid] @ vec_ds[tet_eids[tid]]
        ds_tet = vec_ds[tet_eids]  # (T, 6)
        h6 = np.einsum("tij,tj->ti", tet_Dinv, ds_tet)  # (T, 6)
        # Total positive-metric norm squared = sum_t V_t (h_xx^2+h_yy^2+h_zz^2+2(h_xy^2+h_xz^2+h_yz^2))
        w = tet_vols
        p_plus_t = 0.5 * (h6[:, 0] - h6[:, 1]) ** 2
        p_cross_t = 2.0 * (h6[:, 3] ** 2)
        p_tot_t = (
            h6[:, 0] ** 2
            + h6[:, 1] ** 2
            + h6[:, 2] ** 2
            + 2.0 * (h6[:, 3] ** 2 + h6[:, 4] ** 2 + h6[:, 5] ** 2)
        )
        p_tot = float(np.sum(w * p_tot_t))
        p_tt = float(np.sum(w * (p_plus_t + p_cross_t)))
        tt_frac = p_tt / p_tot if p_tot > 0 else 0.0

        # Complex plane-wave projections at k_z for h_+ and h_x
        phase = np.exp(-1j * kz * tet_z)
        h_plus = (h6[:, 0] - h6[:, 1]) / math.sqrt(2.0)
        h_cross = math.sqrt(2.0) * h6[:, 3]
        vol_tot = float(np.sum(w))
        c_plus = np.sum(w * h_plus * phase) / vol_tot
        c_cross = np.sum(w * h_cross * phase) / vol_tot
        # Plane-wave fraction at ±k_z: 2 * (|c_+|^2 + |c_x|^2) / (p_tot / vol_tot)
        pw_frac = 2.0 * (abs(c_plus) ** 2 + abs(c_cross) ** 2) / (p_tot / vol_tot)
        return tt_frac, pw_frac, c_plus, c_cross

    # Identify exact longitudinal spin-2 quartets for m = 1..7 (k_z = 2*pi*m/Lz)
    pos_indices = np.where(evals > tol_zero)[0]
    gw_modes = []
    scalar_modes = []

    for m in range(1, 8):
        kz = 2.0 * math.pi * m / Lz
        # Score positive spin-2 eigenvectors by their longitudinal k_z TT plane-wave power
        scored = []
        for idx in pos_indices:
            # Quick frequency window filter (c_gw in [0.55, 1.15])
            w2 = evals[idx]
            if w2 < (0.45 * kz) ** 2 or w2 > (1.20 * kz) ** 2:
                continue
            tt_f, pw_f, cp, cx = tt_overlap_for_kz(evecs[:, idx], kz)
            scored.append((pw_f, tt_f, w2, idx, cp, cx))
        scored.sort(key=lambda x: -x[0])
        top4 = scored[:4]
        w2_vals = [x[2] for x in top4]
        tt_vals = [x[1] for x in top4]
        pw_vals = [x[0] for x in top4]

        # Build the 4D eigenspace's pure h_+ and h_x orthogonal modes and verify helicity orthogonality
        if len(top4) == 4:
            sub_idx = [x[3] for x in top4]
            # Complex polarization vectors (c_plus, c_cross) for the 4 degenerate eigenvectors
            # Verify that the 4-eigenvector basis spans BOTH h_+ and h_x equally with exact orthogonality
            V4 = evecs[:, sub_idx]
            # Project h_+ cos(kz z) and h_x cos(kz z) into V4 (G_pos-orthonormal!)
            # First construct ideal edge perturbations for h_+ cos(kz z) and h_x cos(kz z)
            # ds_e = (dx^2 - dy^2) cos(kz z_e) for h_+, and 2 dx dy cos(kz z_e) for h_x
            cos_e = np.cos(kz * edge_mids[:, 2])
            ideal_p = (edge_vecs[:, 0] ** 2 - edge_vecs[:, 1] ** 2) * cos_e
            ideal_x = (2.0 * edge_vecs[:, 0] * edge_vecs[:, 1]) * cos_e
            # Project onto V4 in G_pos inner product
            c_p = V4.T @ (G_pos @ ideal_p)
            c_x = V4.T @ (G_pos @ ideal_x)
            u_p = V4 @ c_p
            u_x = V4 @ c_x
            pol_ortho = abs(float(u_p @ (G_pos @ u_x))) / math.sqrt(
                float(u_p @ (G_pos @ u_p)) * float(u_x @ (G_pos @ u_x))
            )
        else:
            pol_ortho = float("nan")

        w2_mean = float(np.mean(w2_vals))
        w2_std = float(np.std(w2_vals))
        c_gw = math.sqrt(w2_mean) / kz
        gw_modes.append(
            {
                "m": m,
                "kz": kz,
                "omega2_mean": w2_mean,
                "omega2_std": w2_std,
                "omega2_quartet": [float(v) for v in w2_vals],
                "c_gw": c_gw,
                "tt_frac_mean": float(np.mean(tt_vals)),
                "tt_frac_quartet": [float(v) for v in tt_vals],
                "pw_frac_mean": float(np.mean(pw_vals)),
                "pol_ortho_cos": pol_ortho,
            }
        )

        # Match longitudinal scalar doublet (cos, sin) at exact same kz (consistent & lumped mass)
        def match_scalar_doublet(sevals, sevecs, Mmat):
            scored_s = []
            s_pos = np.where(sevals > 1e-8)[0]
            c_v = np.cos(kz * z_verts)
            s_v = np.sin(kz * z_verts)
            # Gram-Schmidt orthonormalize span{cos, sin} in Mmat inner product
            Mc = Mmat @ c_v
            nc = math.sqrt(float(c_v @ Mc))
            e1 = c_v / nc
            Me1 = Mc / nc
            proj = float(s_v @ Me1)
            s_orth = s_v - proj * e1
            Ms = Mmat @ s_orth
            ns = math.sqrt(float(s_orth @ Ms))
            e2 = s_orth / ns
            Me2 = Ms / ns
            for idx in s_pos:
                w2 = sevals[idx]
                if w2 < (0.45 * kz) ** 2 or w2 > (1.45 * kz) ** 2:
                    continue
                vec = sevecs[:, idx]
                norm2 = float(vec @ (Mmat @ vec))
                a1 = float(vec @ Me1)
                a2 = float(vec @ Me2)
                pw_s = (a1 * a1 + a2 * a2) / norm2
                scored_s.append((pw_s, w2))
            scored_s.sort(key=lambda x: -x[0])
            top2 = scored_s[:2]
            w2_m = float(np.mean([x[1] for x in top2]))
            return w2_m, [float(x[1]) for x in top2], float(np.mean([x[0] for x in top2]))

        w2_phi, doub_phi, pw_phi = match_scalar_doublet(phi_evals, phi_evecs, M_phi)
        w2_lump, doub_lump, pw_lump = match_scalar_doublet(phi_lump_evals, phi_lump_evecs, M_lump)
        scalar_modes.append(
            {
                "m": m,
                "kz": kz,
                "omega2_mean": w2_phi,
                "omega2_doublet": doub_phi,
                "c_phi": math.sqrt(w2_phi) / kz,
                "pw_frac_mean": pw_phi,
                "omega2_lump_mean": w2_lump,
                "c_phi_lump": math.sqrt(w2_lump) / kz,
                "pw_lump_frac_mean": pw_lump,
            }
        )

    # Fit dispersion: omega^2 / k^2 = c0^2 * (1 + xi2 * k^2 + xi4 * k^4) on clean IR-to-mid band m=1..5
    ks = np.array([d["kz"] for d in gw_modes])
    y_gw = np.array([d["omega2_mean"] / (d["kz"] ** 2) for d in gw_modes])
    y_phi = np.array([d["omega2_mean"] / (d["kz"] ** 2) for d in scalar_modes])
    y_lump = np.array([d["omega2_lump_mean"] / (d["kz"] ** 2) for d in scalar_modes])

    # Primary clean band fit m=1..5 (below half-Nyquist)
    X5 = np.column_stack([np.ones(5), ks[:5] ** 2, ks[:5] ** 4])
    beta_gw, *_ = np.linalg.lstsq(X5, y_gw[:5], rcond=None)
    beta_phi, *_ = np.linalg.lstsq(X5, y_phi[:5], rcond=None)
    beta_lump, *_ = np.linalg.lstsq(X5, y_lump[:5], rcond=None)

    c_gw_0 = math.sqrt(float(beta_gw[0]))
    xi2_gw = float(beta_gw[1] / beta_gw[0])
    xi4_gw = float(beta_gw[2] / beta_gw[0])

    c_phi_0 = math.sqrt(float(beta_phi[0]))
    xi2_phi = float(beta_phi[1] / beta_phi[0])
    xi4_phi = float(beta_phi[2] / beta_phi[0])

    c_lump_0 = math.sqrt(float(beta_lump[0]))
    xi2_lump = float(beta_lump[1] / beta_lump[0])
    xi4_lump = float(beta_lump[2] / beta_lump[0])

    # Full-band m=1..7 fit for transparency
    X7 = np.column_stack([np.ones_like(ks), ks ** 2, ks ** 4])
    b_gw_7, *_ = np.linalg.lstsq(X7, y_gw, rcond=None)
    b_phi_7, *_ = np.linalg.lstsq(X7, y_phi, rcond=None)
    c_gw_7 = math.sqrt(float(b_gw_7[0]))
    xi2_gw_7 = float(b_gw_7[1] / b_gw_7[0])
    c_phi_7 = math.sqrt(float(b_phi_7[0]))
    xi2_phi_7 = float(b_phi_7[1] / b_phi_7[0])

    elapsed = time.perf_counter() - t_start
    return {
        "name": name,
        "dims": [Lx, Ly, Lz],
        "V": V,
        "E": E,
        "F": F,
        "T": T,
        "chi": chi,
        "bad_tris": bad_tris,
        "max_flat_deficit": max_flat_deficit,
        "hessian_asym": hessian_asym,
        "max_diffeo_residual": max_diffeo_res,
        "n_zero": n_zero,
        "expected_zero_3V_plus_3": 3 * V + 3,
        "n_conformal_neg": n_conf,
        "expected_conformal_V_minus_1": V - 1,
        "n_physical_spin2_pos": n_pos,
        "expected_spin2_E_minus_4V_minus_2": E - 4 * V - 2,
        "dw_complex_modes": dw_complex_modes,
        "dw_max_imag": dw_max_imag,
        "c_gw_0": c_gw_0,
        "xi2_gw": xi2_gw,
        "xi4_gw": xi4_gw,
        "c_phi_0": c_phi_0,
        "xi2_phi": xi2_phi,
        "xi4_phi": xi4_phi,
        "c_phi_lump_0": c_lump_0,
        "xi2_phi_lump": xi2_lump,
        "xi4_phi_lump": xi4_lump,
        "c_gw_over_c_phi": c_gw_0 / c_phi_0,
        "c_gw_over_c_phi_lump": c_gw_0 / c_lump_0,
        "rel_speed_err_pct": abs(c_gw_0 / c_phi_0 - 1.0) * 100.0,
        "full_band_m1_to_7": {
            "c_gw_0": c_gw_7,
            "xi2_gw": xi2_gw_7,
            "c_phi_0": c_phi_7,
            "xi2_phi": xi2_phi_7,
            "c_gw_over_c_phi": c_gw_7 / c_phi_7,
        },
        "gw_modes": gw_modes,
        "scalar_modes": scalar_modes,
        "elapsed_s": elapsed,
    }


def main():
    out_dir = Path(__file__).resolve().parent
    coords, tets_base, box = build_jittered_waveguide(Lx=3, Ly=3, Lz=24, jitter=0.08, seed=42)
    print(f"Built irregular jittered waveguide: V={len(coords)}, T={len(tets_base)}")

    res_base = analyze_triangulation("jittered_waveguide", coords, tets_base, box, check_dw=True)
    print(
        f"[BASE] V={res_base['V']} E={res_base['E']} T={res_base['T']} chi={res_base['chi']} "
        f"max|delta0|={res_base['max_flat_deficit']:.2e} max|HZ|={res_base['max_diffeo_residual']:.2e}"
    )
    print(
        f"       modes: zero={res_base['n_zero']}/{res_base['expected_zero_3V_plus_3']}, "
        f"conf={res_base['n_conformal_neg']}/{res_base['expected_conformal_V_minus_1']}, "
        f"spin2={res_base['n_physical_spin2_pos']}/{res_base['expected_spin2_E_minus_4V_minus_2']}"
    )
    print(
        f"       ADM-DeWitt diagnostic: complex_modes={res_base['dw_complex_modes']}, "
        f"max|Im|={res_base['dw_max_imag']:.4f}"
    )
    print(
        f"       IR limit: c_gw(0)={res_base['c_gw_0']:.6f}, c_phi(0)={res_base['c_phi_0']:.6f}, "
        f"ratio={res_base['c_gw_over_c_phi']:.6f} ({res_base['rel_speed_err_pct']:.4f}% err)"
    )
    print(
        f"       UV disp:  xi2_gw={res_base['xi2_gw']:+.5f}, xi4_gw={res_base['xi4_gw']:+.5f} | "
        f"xi2_phi={res_base['xi2_phi']:+.5f}"
    )
    m1 = res_base["gw_modes"][0]
    print(
        f"       m=1: TT={m1['tt_frac_mean']*100:.2f}%, pol_ortho={m1['pol_ortho_cos']:.2e}, "
        f"w2={m1['omega2_mean']:.5f}±{m1['omega2_std']:.5f}"
    )

    # Apply live convex Euclidean Pachner 2-3 flips!
    tets_flip, n_flips = apply_convex_pachner_23_flips(
        coords, tets_base, box, target_flips=120, seed=137
    )
    print(f"\nExecuted {n_flips} convex Euclidean Pachner 2-3 flips -> T={len(tets_flip)}")
    res_flip = analyze_triangulation("pachner_flipped_waveguide", coords, tets_flip, box, check_dw=False)
    res_flip["n_pachner_23_flips"] = n_flips
    print(
        f"[FLIP] V={res_flip['V']} E={res_flip['E']} T={res_flip['T']} chi={res_flip['chi']} "
        f"max|delta0|={res_flip['max_flat_deficit']:.2e} max|HZ|={res_flip['max_diffeo_residual']:.2e}"
    )
    print(
        f"       modes: zero={res_flip['n_zero']}/{res_flip['expected_zero_3V_plus_3']}, "
        f"conf={res_flip['n_conformal_neg']}/{res_flip['expected_conformal_V_minus_1']}, "
        f"spin2={res_flip['n_physical_spin2_pos']}/{res_flip['expected_spin2_E_minus_4V_minus_2']}"
    )
    print(
        f"       IR limit: c_gw(0)={res_flip['c_gw_0']:.6f}, c_phi(0)={res_flip['c_phi_0']:.6f}, "
        f"ratio={res_flip['c_gw_over_c_phi']:.6f} ({res_flip['rel_speed_err_pct']:.4f}% err)"
    )
    print(
        f"       UV disp:  xi2_gw={res_flip['xi2_gw']:+.5f}, xi4_gw={res_flip['xi4_gw']:+.5f} | "
        f"xi2_phi={res_flip['xi2_phi']:+.5f}"
    )
    m1f = res_flip["gw_modes"][0]
    print(
        f"       m=1: TT={m1f['tt_frac_mean']*100:.2f}%, pol_ortho={m1f['pol_ortho_cos']:.2e}, "
        f"w2={m1f['omega2_mean']:.5f}±{m1f['omega2_std']:.5f}"
    )

    out = {"base": res_base, "pachner_flipped": res_flip}
    out_path = out_dir / "exp10a_regge_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
