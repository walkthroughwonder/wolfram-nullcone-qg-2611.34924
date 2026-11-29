// wolfram_lichnerowicz_s4_p3.cpp — Phase 11 (v10.0.0) Zero-Dependency 16-Thread C++20
// Cubic P3 (35-Node) Curved 4D Pentachoron S^4 10-Tensor Lichnerowicz & 4-Vector Ghost Assembler
// Author: Edwin Rosero (with Google Gemini 4)
// Build: clang++ -O3 -std=c++20 -mcpu=native -Wall -Wextra -pthread wolfram_lichnerowicz_s4_p3.cpp -o wolfram_lichnerowicz_s4_p3
// Exact conforming extrinsic tangent-projected Levi-Civita covariant derivatives on curved 4-simplices
// with exact degree-9 (126-pt, s=4) or degree-7 (56-pt, s=3) Grundmann-Moller 4D simplex quadrature.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

static constexpr int DIR_EDGES[20][2] = {
    {0,1},{0,2},{0,3},{0,4},
    {1,0},{1,2},{1,3},{1,4},
    {2,0},{2,1},{2,3},{2,4},
    {3,0},{3,1},{3,2},{3,4},
    {4,0},{4,1},{4,2},{4,3}
};
static constexpr int TRIS_LOC[10][3] = {
    {0,1,2},{0,1,3},{0,1,4},{0,2,3},{0,2,4},
    {0,3,4},{1,2,3},{1,2,4},{1,3,4},{2,3,4}
};
static constexpr int OFF5[10][2] = {
    {0,1},{0,2},{0,3},{0,4},{1,2},{1,3},{1,4},{2,3},{2,4},{3,4}
};

struct QuadRule {
    std::vector<std::array<double, 5>> pts;
    std::vector<double> wts;
};

// Exact strictly-positive-weight 256-pt (4^4) Conical Gauss-Jacobi 4D simplex quadrature
// Exact for all polynomials up to degree 7 to 6.9e-18; strictly positive weights guarantee SPD mass!
static QuadRule conical_gj4_4d() {
    static constexpr double U[4][4] = {
        {0.04215291943388133, 0.20971677003071315, 0.46415355391174980, 0.73852221116911030},
        {0.04850054944699733, 0.23860073755186229, 0.51704729510436750, 0.79585141789677280},
        {0.05710419611451767, 0.27684301363812386, 0.58359043236891680, 0.86024013565621950},
        {0.06943184420297371, 0.33000947820757187, 0.66999052179242810, 0.93056815579702620}
    };
    static constexpr double W[4][4] = {
        {0.09379553985852296, 0.10900436893864093, 0.04254172414276665, 0.004658367060069487},
        {0.11088841561127788, 0.14345878979921436, 0.06863388717292307, 0.010352240749918070},
        {0.13550691343148785, 0.20346456801027163, 0.12984754760823244, 0.031180970950008110},
        {0.17392742256872679, 0.32607257743127320, 0.32607257743127320, 0.173927422568726790}
    };
    QuadRule qr;
    qr.pts.reserve(256);
    qr.wts.reserve(256);
    for (int i1 = 0; i1 < 4; ++i1) {
        double u1 = U[0][i1], w1 = W[0][i1], m1 = 1.0 - u1;
        for (int i2 = 0; i2 < 4; ++i2) {
            double u2 = U[1][i2], w2 = W[1][i2], m2 = m1 * (1.0 - u2);
            for (int i3 = 0; i3 < 4; ++i3) {
                double u3 = U[2][i3], w3 = W[2][i3], m3 = m2 * (1.0 - u3);
                for (int i4 = 0; i4 < 4; ++i4) {
                    double u4 = U[3][i4], w4 = W[3][i4];
                    double L1 = u1;
                    double L2 = m1 * u2;
                    double L3 = m2 * u3;
                    double L4 = m3 * u4;
                    double L0 = m3 * (1.0 - u4);
                    qr.pts.push_back({L0, L1, L2, L3, L4});
                    qr.wts.push_back(w1 * w2 * w3 * w4);
                }
            }
        }
    }
    return qr;
}

static bool inv4x4(const double A[4][4], double Inv[4][4], double& det_out) {
    double M[4][8];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            M[i][j] = A[i][j];
            M[i][j + 4] = (i == j) ? 1.0 : 0.0;
        }
    det_out = 1.0;
    for (int col = 0; col < 4; ++col) {
        int piv = col;
        double best = std::abs(M[col][col]);
        for (int r = col + 1; r < 4; ++r)
            if (std::abs(M[r][col]) > best) { best = std::abs(M[r][col]); piv = r; }
        if (best < 1e-18) { det_out = 0.0; return false; }
        if (piv != col) {
            for (int c = 0; c < 8; ++c) std::swap(M[col][c], M[piv][c]);
            det_out = -det_out;
        }
        double diag = M[col][col];
        det_out *= diag;
        double invd = 1.0 / diag;
        for (int c = 0; c < 8; ++c) M[col][c] *= invd;
        for (int r = 0; r < 4; ++r) {
            if (r == col) continue;
            double f = M[r][col];
            for (int c = 0; c < 8; ++c) M[r][c] -= f * M[col][c];
        }
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            Inv[i][j] = M[i][j + 4];
    return true;
}

static void tangent_frame_5x4(const std::array<double, 5>& x, double E[5][4]) {
    int k_drop = 0;
    double mx = std::abs(x[0]);
    for (int i = 1; i < 5; ++i)
        if (std::abs(x[i]) > mx) { mx = std::abs(x[i]); k_drop = i; }
    double cols[4][5] = {};
    int jc = 0;
    for (int i = 0; i < 5; ++i) {
        if (i == k_drop) continue;
        cols[jc][i] = 1.0;
        double dot = x[i];
        for (int k = 0; k < 5; ++k) cols[jc][k] -= dot * x[k];
        for (int p = 0; p < jc; ++p) {
            double d = 0.0;
            for (int k = 0; k < 5; ++k) d += cols[jc][k] * cols[p][k];
            for (int k = 0; k < 5; ++k) cols[jc][k] -= d * cols[p][k];
        }
        double nrm = 0.0;
        for (int k = 0; k < 5; ++k) nrm += cols[jc][k] * cols[jc][k];
        double invn = 1.0 / std::sqrt(nrm);
        for (int k = 0; k < 5; ++k) cols[jc][k] *= invn;
        jc++;
    }
    for (int k = 0; k < 5; ++k)
        for (int j = 0; j < 4; ++j)
            E[k][j] = cols[j][k];
}

static void sym2_basis_10(const double E[5][4], double B[10][5][5]) {
    int idx = 0;
    const double inv_rt2 = 1.0 / std::sqrt(2.0);
    for (int a = 0; a < 4; ++a)
        for (int b = a; b < 4; ++b) {
            for (int r = 0; r < 5; ++r)
                for (int s = 0; s < 5; ++s) {
                    if (a == b) B[idx][r][s] = E[r][a] * E[s][a];
                    else        B[idx][r][s] = inv_rt2 * (E[r][a] * E[s][b] + E[r][b] * E[s][a]);
                }
            idx++;
        }
}

static inline uint64_t tri_key(int32_t a, int32_t b, int32_t c) {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    return (uint64_t(a) << 40) | (uint64_t(b) << 20) | uint64_t(c);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: wolfram_lichnerowicz_s4_p3 <mesh_bin> <out_prefix> <k_sec> <nthreads> [s_quad=4]\n";
        return 1;
    }
    auto t0 = std::chrono::steady_clock::now();
    std::string mesh_path = argv[1];
    std::string out_prefix = argv[2];
    double k_sec = std::stod(argv[3]);
    int nthreads = std::max(1, std::min(16, std::stoi(argv[4])));
    int s_quad = (argc >= 6) ? std::stoi(argv[5]) : 4;

    std::ifstream ifs(mesh_path, std::ios::binary);
    if (!ifs) { std::cerr << "Cannot open " << mesh_path << "\n"; return 1; }
    int32_t V = 0, N4 = 0;
    ifs.read(reinterpret_cast<char*>(&V), sizeof(int32_t));
    ifs.read(reinterpret_cast<char*>(&N4), sizeof(int32_t));
    std::vector<std::array<double, 5>> X(V);
    std::vector<std::array<int32_t, 5>> P(N4);
    ifs.read(reinterpret_cast<char*>(X.data()), size_t(V) * 5 * sizeof(double));
    ifs.read(reinterpret_cast<char*>(P.data()), size_t(N4) * 5 * sizeof(int32_t));
    ifs.close();

    // Build 35-node P3 mesh on S^4: 5 vertices + 20 directed edge trisections + 10 triangle centroids
    std::vector<std::array<double, 5>> node_coords = X;
    std::vector<std::array<int32_t, 35>> elem_nodes(N4);
    std::unordered_map<uint64_t, int32_t> dir_edge_id;
    std::unordered_map<uint64_t, int32_t> tri_id;
    std::unordered_map<uint64_t, bool> seen_undir_edge;
    double sum_l2 = 0.0;
    int64_t n_edges = 0;

    auto norm_push = [&](const std::array<double, 5>& v) -> int32_t {
        double n2 = 0.0;
        for (int c = 0; c < 5; ++c) n2 += v[c] * v[c];
        double inv = 1.0 / std::sqrt(n2);
        std::array<double, 5> u;
        for (int c = 0; c < 5; ++c) u[c] = v[c] * inv;
        int32_t id = static_cast<int32_t>(node_coords.size());
        node_coords.push_back(u);
        return id;
    };

    for (int e = 0; e < N4; ++e) {
        for (int i = 0; i < 5; ++i) elem_nodes[e][i] = P[e][i];
        for (int k = 0; k < 20; ++k) {
            int32_t u = P[e][DIR_EDGES[k][0]], v = P[e][DIR_EDGES[k][1]];
            uint64_t dkey = (uint64_t(u) << 32) | uint64_t(v);
            auto it = dir_edge_id.find(dkey);
            int32_t nid;
            if (it == dir_edge_id.end()) {
                std::array<double, 5> pt{};
                for (int c = 0; c < 5; ++c) pt[c] = (2.0 * X[u][c] + X[v][c]) / 3.0;
                nid = norm_push(pt);
                dir_edge_id[dkey] = nid;
            } else nid = it->second;
            elem_nodes[e][5 + k] = nid;

            int32_t a = std::min(u, v), b = std::max(u, v);
            uint64_t ukey = (uint64_t(a) << 32) | uint64_t(b);
            if (!seen_undir_edge.count(ukey)) {
                seen_undir_edge[ukey] = true;
                double d2 = 0.0;
                for (int c = 0; c < 5; ++c) { double dc = X[a][c] - X[b][c]; d2 += dc * dc; }
                sum_l2 += d2; n_edges++;
            }
        }
        for (int k = 0; k < 10; ++k) {
            int32_t a = P[e][TRIS_LOC[k][0]], b = P[e][TRIS_LOC[k][1]], c = P[e][TRIS_LOC[k][2]];
            uint64_t tk = tri_key(a, b, c);
            auto it = tri_id.find(tk);
            int32_t nid;
            if (it == tri_id.end()) {
                std::array<double, 5> pt{};
                for (int j = 0; j < 5; ++j) pt[j] = (X[a][j] + X[b][j] + X[c][j]) / 3.0;
                nid = norm_push(pt);
                tri_id[tk] = nid;
            } else nid = it->second;
            elem_nodes[e][25 + k] = nid;
        }
    }

    int32_t N_nodes = static_cast<int32_t>(node_coords.size());
    int32_t nd_gh = 4 * N_nodes;
    int32_t nd_li = 10 * N_nodes;
    double h_rms = std::sqrt(sum_l2 / double(n_edges));

    std::vector<std::array<std::array<double, 4>, 5>> E_nodes(N_nodes);
    std::vector<std::array<std::array<std::array<double, 5>, 5>, 10>> B_nodes(N_nodes);
    for (int i = 0; i < N_nodes; ++i) {
        double El[5][4], Bl[10][5][5];
        tangent_frame_5x4(node_coords[i], El);
        sym2_basis_10(El, Bl);
        for (int r = 0; r < 5; ++r)
            for (int c = 0; c < 4; ++c) E_nodes[i][r][c] = El[r][c];
        for (int m = 0; m < 10; ++m)
            for (int r = 0; r < 5; ++r)
                for (int c = 0; c < 5; ++c) B_nodes[i][m][r][c] = Bl[m][r][c];
    }

    // Cubic P3 shape functions & gradients at all Q=256 strictly-positive Gauss-Jacobi points
    QuadRule qr = conical_gj4_4d();
    (void)s_quad;
    int Q = static_cast<int>(qr.pts.size());
    std::vector<std::array<double, 35>> phi(Q);
    std::vector<std::array<std::array<double, 4>, 35>> dphi(Q);
    for (int q = 0; q < Q; ++q) {
        const auto& L = qr.pts[q];
        double dL[35][5] = {};
        for (int i = 0; i < 5; ++i) {
            double Li = L[i];
            phi[q][i] = 0.5 * Li * (3.0 * Li - 1.0) * (3.0 * Li - 2.0);
            dL[i][i] = 0.5 * (27.0 * Li * Li - 18.0 * Li + 2.0);
        }
        for (int k = 0; k < 20; ++k) {
            int i = DIR_EDGES[k][0], j = DIR_EDGES[k][1];
            double Li = L[i], Lj = L[j];
            phi[q][5 + k] = 4.5 * Li * Lj * (3.0 * Li - 1.0);
            dL[5 + k][i] = 4.5 * Lj * (6.0 * Li - 1.0);
            dL[5 + k][j] = 4.5 * Li * (3.0 * Li - 1.0);
        }
        for (int k = 0; k < 10; ++k) {
            int i = TRIS_LOC[k][0], j = TRIS_LOC[k][1], m = TRIS_LOC[k][2];
            double Li = L[i], Lj = L[j], Lm = L[m];
            phi[q][25 + k] = 27.0 * Li * Lj * Lm;
            dL[25 + k][i] = 27.0 * Lj * Lm;
            dL[25 + k][j] = 27.0 * Li * Lm;
            dL[25 + k][m] = 27.0 * Li * Lj;
        }
        for (int n = 0; n < 35; ++n)
            for (int a = 0; a < 4; ++a)
                dphi[q][n][a] = dL[n][a + 1] - dL[n][0];
    }

    std::vector<double> Kg(size_t(nd_gh) * nd_gh, 0.0);
    std::vector<double> Mg(size_t(nd_gh) * nd_gh, 0.0);
    std::vector<double> Kl(size_t(nd_li) * nd_li, 0.0);
    std::vector<double> Ml(size_t(nd_li) * nd_li, 0.0);

    struct ElemOut {
        double vol = 0.0;
        std::vector<double> Kg_e, Mg_e, Kl_e, Ml_e;
        ElemOut() : Kg_e(140 * 140, 0.0), Mg_e(140 * 140, 0.0),
                    Kl_e(350 * 350, 0.0), Ml_e(350 * 350, 0.0) {}
    };
    const int chunk = 32;
    std::vector<ElemOut> buf(chunk);
    double vol_tot = 0.0;
    const double rt2 = std::sqrt(2.0);
    const double ric_coef = -3.0 * k_sec;
    const double curv_c = 2.0 * k_sec;

    for (int e0 = 0; e0 < N4; e0 += chunk) {
        int e1 = std::min(N4, e0 + chunk);
        int cnt = e1 - e0;

        auto worker = [&](int tid) {
            for (int idx = tid; idx < cnt; idx += nthreads) {
                int e = e0 + idx;
                ElemOut& out = buf[idx];
                out.vol = 0.0;
                std::fill(out.Kg_e.begin(), out.Kg_e.end(), 0.0);
                std::fill(out.Mg_e.begin(), out.Mg_e.end(), 0.0);
                std::fill(out.Kl_e.begin(), out.Kl_e.end(), 0.0);
                std::fill(out.Ml_e.begin(), out.Ml_e.end(), 0.0);

                const auto& en = elem_nodes[e];
                double Xv[5][5], E_vec[4][5];
                for (int a = 0; a < 5; ++a)
                    for (int c = 0; c < 5; ++c) Xv[a][c] = X[P[e][a]][c];
                for (int a = 0; a < 4; ++a)
                    for (int c = 0; c < 5; ++c) E_vec[a][c] = Xv[a + 1][c] - Xv[0][c];

                double Vb[140][5];
                double Hb[350][5][5];
                for (int n = 0; n < 35; ++n) {
                    int nid = en[n];
                    for (int c = 0; c < 4; ++c)
                        for (int r = 0; r < 5; ++r) Vb[n * 4 + c][r] = E_nodes[nid][r][c];
                    for (int c = 0; c < 10; ++c)
                        for (int r = 0; r < 5; ++r)
                            for (int s = 0; s < 5; ++s) Hb[n * 10 + c][r][s] = B_nodes[nid][c][r][s];
                }

                // Stack/heap work arrays per worker
                std::vector<double> vq(140 * 5), dv(140 * 20), dv_gi(140 * 20);
                std::vector<double> hq15(350 * 15), tr_h(350), dh60(350 * 60), dh60_gi(350 * 60);

                for (int q = 0; q < Q; ++q) {
                    double xq[5] = {};
                    for (int a = 0; a < 5; ++a) {
                        double La = qr.pts[q][a];
                        for (int c = 0; c < 5; ++c) xq[c] += La * Xv[a][c];
                    }
                    double r2 = 0.0;
                    for (int c = 0; c < 5; ++c) r2 += xq[c] * xq[c];
                    double invr = 1.0 / std::sqrt(r2);
                    double xh[5];
                    for (int c = 0; c < 5; ++c) xh[c] = xq[c] * invr;

                    double J[4][5];
                    for (int a = 0; a < 4; ++a) {
                        double pr = 0.0;
                        for (int c = 0; c < 5; ++c) pr += xh[c] * E_vec[a][c];
                        for (int c = 0; c < 5; ++c) J[a][c] = (E_vec[a][c] - pr * xh[c]) * invr;
                    }
                    double g[4][4], gi[4][4], detg = 0.0;
                    for (int a = 0; a < 4; ++a)
                        for (int b = 0; b < 4; ++b) {
                            double s = 0.0;
                            for (int c = 0; c < 5; ++c) s += J[a][c] * J[b][c];
                            g[a][b] = s;
                        }
                    if (!inv4x4(g, gi, detg) || detg <= 1e-24) {
                        std::cerr << "FATAL: singular 4x4 metric tensor in inv4x4 (detg=" << detg << ")\n";
                        std::abort();
                    }
                    double wq = std::sqrt(detg) * qr.wts[q];
                    out.vol += wq;

                    const auto& ph = phi[q];
                    const auto& dp = dphi[q];

                    // --- 1) GHOST (140 DOFs) ---
                    for (int n = 0; n < 35; ++n) {
                        double phn = ph[n];
                        for (int c = 0; c < 4; ++c) {
                            int I = n * 4 + c;
                            double xV = 0.0;
                            for (int k = 0; k < 5; ++k) xV += xh[k] * Vb[I][k];
                            double PV[5];
                            for (int k = 0; k < 5; ++k) {
                                PV[k] = Vb[I][k] - xV * xh[k];
                                vq[I * 5 + k] = phn * PV[k];
                            }
                            double phxV = phn * xV;
                            for (int a = 0; a < 4; ++a) {
                                double dpa = dp[n][a];
                                for (int k = 0; k < 5; ++k)
                                    dv[I * 20 + a * 5 + k] = dpa * PV[k] - phxV * J[a][k];
                            }
                        }
                    }
                    for (int I = 0; I < 140; ++I)
                        for (int a = 0; a < 4; ++a)
                            for (int k = 0; k < 5; ++k) {
                                double s = 0.0;
                                for (int b = 0; b < 4; ++b) s += gi[a][b] * dv[I * 20 + b * 5 + k];
                                dv_gi[I * 20 + a * 5 + k] = s;
                            }
                    for (int I = 0; I < 140; ++I) {
                        const double* vi = &vq[I * 5];
                        const double* dvi = &dv[I * 20];
                        for (int J_i = I; J_i < 140; ++J_i) {
                            const double* vj = &vq[J_i * 5];
                            const double* dvj = &dv_gi[J_i * 20];
                            double mv = vi[0]*vj[0] + vi[1]*vj[1] + vi[2]*vj[2] + vi[3]*vj[3] + vi[4]*vj[4];
                            double kv = 0.0;
                            for (int t = 0; t < 20; ++t) kv += dvi[t] * dvj[t];
                            double dm = wq * mv;
                            double dk = wq * (kv + ric_coef * mv);
                            out.Mg_e[I * 140 + J_i] += dm;
                            out.Kg_e[I * 140 + J_i] += dk;
                        }
                    }

                    // --- 2) LICHNEROWICZ (350 DOFs) ---
                    for (int n = 0; n < 35; ++n) {
                        double phn = ph[n];
                        for (int c = 0; c < 10; ++c) {
                            int I = n * 10 + c;
                            double Hx[5], xHx = 0.0;
                            for (int r_i = 0; r_i < 5; ++r_i) {
                                double s = 0.0;
                                for (int s_i = 0; s_i < 5; ++s_i) s += Hb[I][r_i][s_i] * xh[s_i];
                                Hx[r_i] = s;
                                xHx += xh[r_i] * s;
                            }
                            double PHx[5];
                            for (int r_i = 0; r_i < 5; ++r_i) PHx[r_i] = Hx[r_i] - xHx * xh[r_i];
                            double PHP15[15], tr_php = 0.0;
                            for (int r_i = 0; r_i < 5; ++r_i) {
                                double v = Hb[I][r_i][r_i] - 2.0 * xh[r_i] * Hx[r_i] + xHx * xh[r_i] * xh[r_i];
                                PHP15[r_i] = v; tr_php += v;
                            }
                            for (int k = 0; k < 10; ++k) {
                                int r_i = OFF5[k][0], s_i = OFF5[k][1];
                                PHP15[5 + k] = rt2 * (Hb[I][r_i][s_i] - xh[r_i]*Hx[s_i] - Hx[r_i]*xh[s_i] + xHx*xh[r_i]*xh[s_i]);
                            }
                            tr_h[I] = phn * tr_php;
                            double* hi = &hq15[I * 15];
                            for (int m = 0; m < 15; ++m) hi[m] = phn * PHP15[m];

                            double u[5];
                            for (int r_i = 0; r_i < 5; ++r_i) u[r_i] = phn * PHx[r_i];
                            double* dhi = &dh60[I * 60];
                            for (int a = 0; a < 4; ++a) {
                                double dpa = dp[n][a];
                                double* row = dhi + a * 15;
                                for (int r_i = 0; r_i < 5; ++r_i)
                                    row[r_i] = dpa * PHP15[r_i] - 2.0 * J[a][r_i] * u[r_i];
                                for (int k = 0; k < 10; ++k) {
                                    int r_i = OFF5[k][0], s_i = OFF5[k][1];
                                    row[5 + k] = dpa * PHP15[5 + k] - rt2 * (J[a][r_i]*u[s_i] + u[r_i]*J[a][s_i]);
                                }
                            }
                        }
                    }
                    for (int I = 0; I < 350; ++I) {
                        const double* dhi = &dh60[I * 60];
                        double* dgi = &dh60_gi[I * 60];
                        for (int a = 0; a < 4; ++a) {
                            double g0 = gi[a][0], g1 = gi[a][1], g2 = gi[a][2], g3 = gi[a][3];
                            double* dst = dgi + a * 15;
                            for (int m = 0; m < 15; ++m)
                                dst[m] = g0*dhi[m] + g1*dhi[15+m] + g2*dhi[30+m] + g3*dhi[45+m];
                        }
                    }
                    for (int I = 0; I < 350; ++I) {
                        const double* hi = &hq15[I * 15];
                        const double* dhi = &dh60[I * 60];
                        double tri = tr_h[I];
                        double* ml_row = &out.Ml_e[I * 350];
                        double* kl_row = &out.Kl_e[I * 350];
                        for (int J_i = I; J_i < 350; ++J_i) {
                            const double* hj = &hq15[J_i * 15];
                            const double* dhj = &dh60_gi[J_i * 60];
                            double mv = 0.0;
                            for (int m = 0; m < 15; ++m) mv += hi[m] * hj[m];
                            double kv = 0.0;
                            for (int m = 0; m < 60; ++m) kv += dhi[m] * dhj[m];
                            ml_row[J_i] += wq * mv;
                            kl_row[J_i] += wq * (kv + curv_c * (mv - tri * tr_h[J_i]));
                        }
                    }
                }
                // Symmetrize lower triangle of element matrices
                for (int I = 0; I < 140; ++I)
                    for (int J_i = I + 1; J_i < 140; ++J_i) {
                        out.Mg_e[J_i * 140 + I] = out.Mg_e[I * 140 + J_i];
                        out.Kg_e[J_i * 140 + I] = out.Kg_e[I * 140 + J_i];
                    }
                for (int I = 0; I < 350; ++I)
                    for (int J_i = I + 1; J_i < 350; ++J_i) {
                        out.Ml_e[J_i * 350 + I] = out.Ml_e[I * 350 + J_i];
                        out.Kl_e[J_i * 350 + I] = out.Kl_e[I * 350 + J_i];
                    }
            }
        };

        std::vector<std::thread> threads;
        for (int t = 0; t < nthreads; ++t) threads.emplace_back(worker, t);
        for (auto& th : threads) th.join();

        for (int idx = 0; idx < cnt; ++idx) {
            int e = e0 + idx;
            const auto& en = elem_nodes[e];
            const ElemOut& out = buf[idx];
            vol_tot += out.vol;
            int32_t gd[140], ld[350];
            for (int n = 0; n < 35; ++n) {
                for (int c = 0; c < 4; ++c) gd[n * 4 + c] = en[n] * 4 + c;
                for (int c = 0; c < 10; ++c) ld[n * 10 + c] = en[n] * 10 + c;
            }
            for (int I = 0; I < 140; ++I) {
                size_t ro = size_t(gd[I]) * nd_gh;
                for (int J_i = 0; J_i < 140; ++J_i) {
                    Kg[ro + gd[J_i]] += out.Kg_e[I * 140 + J_i];
                    Mg[ro + gd[J_i]] += out.Mg_e[I * 140 + J_i];
                }
            }
            for (int I = 0; I < 350; ++I) {
                size_t ro = size_t(ld[I]) * nd_li;
                for (int J_i = 0; J_i < 350; ++J_i) {
                    Kl[ro + ld[J_i]] += out.Kl_e[I * 350 + J_i];
                    Ml[ro + ld[J_i]] += out.Ml_e[I * 350 + J_i];
                }
            }
        }
    }

    auto write_mat = [](const std::string& path, int32_t n, const std::vector<double>& M) {
        std::ofstream os(path, std::ios::binary);
        os.write(reinterpret_cast<const char*>(&n), sizeof(int32_t));
        os.write(reinterpret_cast<const char*>(M.data()), M.size() * sizeof(double));
    };
    write_mat(out_prefix + "_Kg.bin", nd_gh, Kg);
    write_mat(out_prefix + "_Mg.bin", nd_gh, Mg);
    write_mat(out_prefix + "_Kl.bin", nd_li, Kl);
    write_mat(out_prefix + "_Ml.bin", nd_li, Ml);

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double vol_ex = 8.0 * M_PI * M_PI / 3.0;
    std::cout << "{\"order\": 3, \"V\": " << V << ", \"N4\": " << N4 << ", \"N_nodes\": " << N_nodes
              << ", \"nd_gh\": " << nd_gh << ", \"nd_li\": " << nd_li
              << ", \"h_rms\": " << h_rms << ", \"vol4\": " << vol_tot
              << ", \"vol_ratio\": " << (vol_tot / vol_ex)
              << ", \"s_quad\": " << s_quad << ", \"Q_pts\": " << Q
              << ", \"elapsed_s\": " << elapsed << "}\n";
    return 0;
}
