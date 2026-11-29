// =============================================================================
// Phase 11C-2: First-Principles 1-Loop 4D Graviton Heat Kernel on Smooth
// Euclidean Schwarzschild (S^2 x D^2) via Exact Covariant 10-Tensor
// Lichnerowicz - 2 x 4-Vector Faddeev-Popov Ghost Radial P2 FEM
// + Complex Banded LDL^T + Takahashi Exact Band Inverse + Talbot Contour.
//
// ZERO hardcoded continuum heat-kernel coefficients (no 53/45, 212/45, 106/45).
// Compiles cleanly with zero external dependencies:
//   c++ -O3 -std=c++20 -Wall -Wextra -pthread wolfram_schwarzschild_sen.cpp -o wolfram_schwarzschild_sen
// =============================================================================
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using cpx = std::complex<double>;

static constexpr double PI = 3.14159265358979323846264338327950288;
static constexpr double SQRT2 = 1.41421356237309504880168872420969808;

// 5-point Gauss-Legendre on [0, 1] (exact for degree <= 9)
static constexpr double GP_X[5] = {
    0.04691007703066800360,
    0.23076534494715845449,
    0.50000000000000000000,
    0.76923465505284154551,
    0.95308992296933199640
};
static constexpr double GP_W[5] = {
    0.11846344252809454376,
    0.23931433524968323402,
    0.28444444444444444444,
    0.23931433524968323402,
    0.11846344252809454376
};

enum ModeGeom { GEOM_SCHW = 0, GEOM_FLAT_R3S1 = 1 };
enum Sector { SEC_GHOST_ODD = 0, SEC_GHOST_EVEN = 1, SEC_LICH_ODD = 2, SEC_LICH_EVEN = 3 };

struct GeomPoint {
    double invA, invB, invr, al, be, W, K01, K23, K02, K12;
};

static inline GeomPoint eval_geom(double x, ModeGeom geom) {
    GeomPoint g{};
    if (geom == GEOM_SCHW) {
        // 2M = 1 units: r = 1 + x^2, A = 2*sqrt(r), B = 2*x/sqrt(r)
        double r = 1.0 + x * x;
        double s = std::sqrt(r);
        double A = 2.0 * s;
        double B = 2.0 * x / s;
        g.invA = 1.0 / A;
        g.invB = 1.0 / B;
        g.invr = 1.0 / r;
        g.al = 1.0 / (2.0 * x * r * s);
        g.be = x / (r * s);
        g.W = A * B * r * r; // 4 * x * (1+x^2)^2
        double invr3 = 1.0 / (r * r * r);
        g.K01 = invr3;
        g.K23 = invr3;
        g.K02 = -0.5 * invr3;
        g.K12 = -0.5 * invr3;
    } else {
        // Flat thermal R^3 x S^1 (exact Schwarzschild asymptotic flat control):
        // ds^2 = dx^2 + 4 dtau^2 + x^2 dOmega_2^2 (A=1, B=2, r=x, Riemann = 0)
        // Shift coordinate x_phys = x_min + x so r = x_phys > 0 on radial shell!
        // Actually use r(x) = 1.0 + x^2, A(x) = 2*x? No: simplest exact flat R^3 x S^1:
        // ds^2 = A^2 dx^2 + 4 dtau^2 + r^2 dOmega_2^2 with r(x) = 1.0 + 2*x, A(x) = 2.0 (so dr = A dx = 2 dx)!
        // Check: dr/dx = 2 = A => ds^2 = dr^2 + 4 dtau^2 + r^2 dOmega_2^2 -> EXACTLY FLAT R^3 x S^1!
        double r = 1.0 + 2.0 * x;
        double A = 2.0;
        double B = 2.0;
        g.invA = 0.5;
        g.invB = 0.5;
        g.invr = 1.0 / r;
        g.al = 0.0;
        g.be = 1.0 / r; // r'/(A*r) = 2/(2*r) = 1/r
        g.W = A * B * r * r; // 4 * r^2
        g.K01 = g.K23 = g.K02 = g.K12 = 0.0;
    }
    return g;
}

static inline double cent_sq(double x, int m, int s, const GeomPoint& g, ModeGeom geom) {
    if (geom == GEOM_SCHW && m == s) {
        // Exact cancellation-free: m*invB - s*al = s * x * (2 + x^2) / (2 * (1+x^2)^(3/2))
        double r = 1.0 + x * x;
        double v = s * x * (2.0 + x * x) / (2.0 * r * std::sqrt(r));
        return v * v;
    }
    double v = m * g.invB - s * g.al;
    return v * v;
}

static int sector_info(int ell, Sector sec, int spins[7]) {
    if (sec == SEC_GHOST_ODD) {
        if (ell < 1) return 0;
        spins[0] = 0;
        return 1;
    } else if (sec == SEC_GHOST_EVEN) {
        spins[0] = +1; spins[1] = -1; spins[2] = 0;
        return (ell >= 1) ? 3 : 2;
    } else if (sec == SEC_LICH_ODD) {
        if (ell < 1) return 0;
        spins[0] = +1; spins[1] = -1; spins[2] = 0;
        return (ell >= 2) ? 3 : 2;
    } else {
        spins[0] = 0; spins[1] = +2; spins[2] = -2; spins[3] = 0;
        spins[4] = +1; spins[5] = -1; spins[6] = 0;
        if (ell >= 2) return 7;
        if (ell == 1) return 6;
        return 4;
    }
}

static inline void eval_pot(double x, int m, int ell, Sector sec, ModeGeom geom,
                            double P[7][7], int nc, const GeomPoint& g) {
    for (int i = 0; i < nc; ++i)
        for (int j = 0; j < nc; ++j)
            P[i][j] = 0.0;
    double L = double(ell) * double(ell + 1);
    double be2 = g.be * g.be;
    double invr2 = g.invr * g.invr;
    double c0  = cent_sq(x, m,  0, g, geom);
    double cp1 = cent_sq(x, m, +1, g, geom);
    double cm1 = cent_sq(x, m, -1, g, geom);

    if (sec == SEC_GHOST_ODD) {
        P[0][0] = c0 + be2 + (L - 1.0) * invr2;
    } else if (sec == SEC_GHOST_EVEN) {
        P[0][0] = cp1 + be2 + L * invr2;
        P[1][1] = cm1 + be2 + L * invr2;
        P[0][1] = P[1][0] = be2;
        if (nc == 3) {
            P[2][2] = c0 + be2 + (L - 1.0) * invr2;
            double c02 = -std::sqrt(2.0 * L) * g.be * g.invr;
            P[0][2] = P[2][0] = c02;
            P[1][2] = P[2][1] = c02;
        }
    } else if (sec == SEC_LICH_ODD) {
        P[0][0] = cp1 + 3.0 * be2 + (L - 1.0) * invr2 + g.K02 + g.K12;
        P[1][1] = cm1 + 3.0 * be2 + (L - 1.0) * invr2 + g.K02 + g.K12;
        P[0][1] = P[1][0] = 2.0 * be2 + g.K02 - g.K12;
        if (nc == 3) {
            P[2][2] = c0 + 2.0 * be2 + (L - 4.0) * invr2 + 2.0 * g.K23;
            double c02 = -std::sqrt(2.0 * (L - 2.0)) * g.be * g.invr;
            P[0][2] = P[2][0] = c02;
            P[1][2] = P[2][1] = c02;
        }
    } else {
        double cp2 = cent_sq(x, m, +2, g, geom);
        double cm2 = cent_sq(x, m, -2, g, geom);
        P[0][0] = c0  + 2.0 * be2 + L * invr2 - 2.0 * g.K01;
        P[1][1] = cp2 + 2.0 * be2 + L * invr2 + 2.0 * g.K01;
        P[2][2] = cm2 + 2.0 * be2 + L * invr2 + 2.0 * g.K01;
        P[3][3] = c0  + 2.0 * be2 + L * invr2 - 2.0 * g.K23;
        P[0][1] = P[1][0] = SQRT2 * be2;
        P[0][2] = P[2][0] = SQRT2 * be2;
        P[0][3] = P[3][0] = -2.0 * be2 - 2.0 * g.K02 - 2.0 * g.K12;
        double c13 = SQRT2 * (-be2 - g.K02 + g.K12);
        P[1][3] = P[3][1] = c13;
        P[2][3] = P[3][2] = c13;
        if (nc >= 6) {
            P[4][4] = cp1 + 3.0 * be2 + (L - 1.0) * invr2 + g.K02 + g.K12;
            P[5][5] = cm1 + 3.0 * be2 + (L - 1.0) * invr2 + g.K02 + g.K12;
            double c04 = -std::sqrt(2.0 * L) * g.be * g.invr;
            double c14 = -2.0 * std::sqrt(L) * g.be * g.invr;
            P[0][4] = P[4][0] = c04;
            P[0][5] = P[5][0] = c04;
            P[1][4] = P[4][1] = c14;
            P[2][5] = P[5][2] = c14;
            P[3][4] = P[4][3] = -c04;
            P[3][5] = P[5][3] = -c04;
            P[4][5] = P[5][4] = 2.0 * be2 + g.K02 - g.K12;
        }
        if (nc == 7) {
            P[6][6] = c0 + 2.0 * be2 + (L - 4.0) * invr2 + 2.0 * g.K23;
            double c46 = -std::sqrt(2.0 * (L - 2.0)) * g.be * g.invr;
            P[4][6] = P[6][4] = c46;
            P[5][6] = P[6][5] = c46;
        }
    }
}

struct RadialMesh {
    int n_elem;
    int n_nodes;
    double x_max;
    std::vector<double> x_grid; // size n_elem + 1
    std::vector<double> elem_vol4; // 8*pi^2 * int_{x_e}^{x_{e+1}} W(x) dx
    std::vector<double> elem_rmid;
    std::vector<double> elem_xmid;
};

// Invert proper radial distance s(x) = int_0^x 2*sqrt(1+u^2) du = x*sqrt(1+x^2) + asinh(x)
static double invert_proper_s(double s_target) {
    if (s_target <= 0.0) return 0.0;
    double x = 0.5 * s_target;
    for (int it = 0; it < 12; ++it) {
        double r = std::sqrt(1.0 + x * x);
        double f = x * r + std::asinh(x) - s_target;
        double df = 2.0 * r;
        double dx = f / df;
        x -= dx;
        if (x < 0.0) x = 0.0;
        if (std::abs(dx) < 1e-14) break;
    }
    return x;
}

static RadialMesh build_mesh(int n_elem, double x_max, ModeGeom geom) {
    RadialMesh rm;
    rm.n_elem = n_elem;
    rm.n_nodes = 2 * n_elem + 1;
    rm.x_max = x_max;
    rm.x_grid.resize(n_elem + 1);
    double s_max = x_max * std::sqrt(1.0 + x_max * x_max) + std::asinh(x_max);
    for (int i = 0; i <= n_elem; ++i) {
        double frac = double(i) / double(n_elem);
        if (geom == GEOM_SCHW) {
            // Exact UNIFORM proper geodesic distance spacing from horizon bolt x=0 to x_max!
            rm.x_grid[i] = invert_proper_s(frac * s_max);
        } else {
            rm.x_grid[i] = x_max * frac;
        }
    }
    rm.elem_vol4.resize(n_elem, 0.0);
    rm.elem_rmid.resize(n_elem, 0.0);
    rm.elem_xmid.resize(n_elem, 0.0);
    for (int e = 0; e < n_elem; ++e) {
        double x0 = rm.x_grid[e], x1 = rm.x_grid[e + 1];
        double h = x1 - x0;
        double xm = 0.5 * (x0 + x1);
        rm.elem_xmid[e] = xm;
        rm.elem_rmid[e] = (geom == GEOM_SCHW) ? (1.0 + xm * xm) : (1.0 + 2.0 * xm);
        double iv = 0.0;
        for (int q = 0; q < 5; ++q) {
            double xq = x0 + h * GP_X[q];
            GeomPoint gp = eval_geom(xq, geom);
            iv += h * GP_W[q] * gp.W;
        }
        rm.elem_vol4[e] = 8.0 * PI * PI * iv;
    }
    return rm;
}

// Compute per-element heat-kernel trace int_{e} K_sec(t; x) dV4 for one (m, ell, sec)
// across ALL requested t values!
// Returns elem_tr[it * n_elem + e] (accumulated into caller buffer with weight factor).
struct Workspace {
    std::vector<double> Kband, Mband;
    std::vector<double> elem_m_ab; // n_elem * 9 (3x3 local mass matrix per element)
    std::vector<cpx> A, L, Z, D;
    std::vector<int> dof_map;
};

static void compute_sector_traces(
    int m, int ell, Sector sec, ModeGeom geom,
    const RadialMesh& rm,
    const std::vector<double>& t_vals,
    double lam_lb,
    double weight, // (2*l+1) * (m==0 ? 1 : 2) * (+1 for Lich, -2 for Ghost)
    int N_quad,
    Workspace& ws,
    std::vector<double>& out_elem_tr // size n_t * n_elem
) {
    int spins[7];
    int nc = sector_info(ell, sec, spins);
    if (nc == 0) return;

    int n_elem = rm.n_elem;
    int n_nodes = rm.n_nodes;
    int bw = 3 * nc - 1;
    int stride = bw + 1;

    // Build free DOF map
    ws.dof_map.assign(n_nodes * nc, -1);
    int N = 0;
    for (int node = 0; node < n_nodes; ++node) {
        for (int c = 0; c < nc; ++c) {
            if (geom == GEOM_SCHW) {
                if (node == 0 && m != spins[c]) continue;
                if (node == n_nodes - 1) continue;
            } else {
                // Flat R^3 x S^1 shell [r_min=1, r_max]: Dirichlet at both boundaries,
                // interior elements insulated exponentially from both ends!
                if (node == 0 || node == n_nodes - 1) continue;
            }
            ws.dof_map[node * nc + c] = N++;
        }
    }
    if (N == 0) return;

    ws.Kband.assign(size_t(N) * stride, 0.0);
    ws.Mband.assign(size_t(N) * stride, 0.0);
    ws.elem_m_ab.assign(size_t(n_elem) * 9, 0.0);

    // Assemble symmetric lower band Kband[i*stride + d] = K_{i+d, i}
    double P[7][7];
    for (int e = 0; e < n_elem; ++e) {
        double x0 = rm.x_grid[e], x1 = rm.x_grid[e + 1];
        double h = x1 - x0;
        double invh = 1.0 / h;
        int nodes[3] = {2 * e, 2 * e + 1, 2 * e + 2};
        double* em = &ws.elem_m_ab[size_t(e) * 9];

        for (int q = 0; q < 5; ++q) {
            double xi = GP_X[q];
            double xq = x0 + h * xi;
            double wq = h * GP_W[q];
            double Nv[3] = {2.0 * (xi - 0.5) * (xi - 1.0), -4.0 * xi * (xi - 1.0), 2.0 * xi * (xi - 0.5)};
            double dNv[3] = {(4.0 * xi - 3.0) * invh, (-8.0 * xi + 4.0) * invh, (4.0 * xi - 1.0) * invh};
            GeomPoint gp = eval_geom(xq, geom);
            eval_pot(xq, m, ell, sec, geom, P, nc, gp);
            double wW = wq * gp.W;
            double invA2 = gp.invA * gp.invA;

            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    double m_ab = wW * Nv[a] * Nv[b];
                    double k_ab = wW * invA2 * dNv[a] * dNv[b];
                    em[a * 3 + b] += m_ab;
                    for (int ca = 0; ca < nc; ++ca) {
                        int ia = ws.dof_map[nodes[a] * nc + ca];
                        if (ia < 0) continue;
                        for (int cb = 0; cb < nc; ++cb) {
                            int ib = ws.dof_map[nodes[b] * nc + cb];
                            if (ib < 0 || ia < ib) continue; // lower triangle only: ia >= ib
                            int d = ia - ib;
                            double kval = m_ab * P[ca][cb];
                            if (ca == cb) {
                                ws.Mband[size_t(ib) * stride + d] += m_ab;
                                kval += k_ab;
                            }
                            ws.Kband[size_t(ib) * stride + d] += kval;
                        }
                    }
                }
            }
        }
    }

    // Shift only for the GPY negative-mode sector (m=0, l=0, lich_even) on Schwarzschild!
    double shift = (geom == GEOM_SCHW && sec == SEC_LICH_EVEN && m == 0 && ell == 0) ? 1.5 : 0.0;

    ws.A.resize(size_t(N) * stride);
    ws.L.resize(size_t(N) * stride);
    ws.Z.resize(size_t(N) * stride);
    ws.D.resize(N);

    double h_th = 2.0 * PI / double(N_quad);
    int half_q = N_quad / 2;
    const double sig = 0.6122, mu = 0.5017, nu = 0.2645, c_cot = 0.6407;

    int n_t = int(t_vals.size());
    for (int it = 0; it < n_t; ++it) {
        double t = t_vals[it];
        if (t * lam_lb > 36.0) continue; // exp(-36) < 2.3e-16: exact machine-zero skip!
        double pref = weight * std::exp(t * shift) * (h_th / PI);
        double* dst = &out_elem_tr[size_t(it) * n_elem];

        for (int k = 0; k < half_q; ++k) {
            double th = (k + 0.5) * h_th;
            double u = c_cot * th;
            double su = std::sin(u);
            double cot_u = std::cos(u) / su;
            double csc2_u = 1.0 / (su * su);
            cpx z(N_quad * (-sig + mu * th * cot_u), N_quad * nu * th);
            cpx dz(N_quad * mu * (cot_u - u * csc2_u), N_quad * nu);
            cpx ez_dz = std::exp(z) * dz;

            // Build H = (z + t*shift) * M + t * K in ws.A
            cpx z_eff = z + t * shift;
            for (int i = 0; i < N; ++i) {
                int dmax = std::min(bw, N - 1 - i);
                size_t base = size_t(i) * stride;
                for (int d = 0; d <= dmax; ++d) {
                    ws.A[base + d] = z_eff * ws.Mband[base + d] + t * ws.Kband[base + d];
                }
            }

            // Complex symmetric banded LDL^T
            for (int i = 0; i < N; ++i) {
                int dmax = std::min(bw, N - 1 - i);
                size_t base = size_t(i) * stride;
                cpx di = ws.A[base];
                ws.D[i] = di;
                cpx invD = 1.0 / di;
                ws.L[base] = 1.0;
                for (int d = 1; d <= dmax; ++d) {
                    ws.L[base + d] = ws.A[base + d] * invD;
                }
                for (int d1 = 1; d1 <= dmax; ++d1) {
                    cpx v = ws.L[base + d1] * di;
                    size_t row1 = size_t(i + d1) * stride;
                    for (int d2 = d1; d2 <= dmax; ++d2) {
                        ws.A[row1 + (d2 - d1)] -= v * ws.L[base + d2];
                    }
                }
            }

            // Takahashi exact band inverse backward pass
            for (int i = N - 1; i >= 0; --i) {
                int dmax = std::min(bw, N - 1 - i);
                size_t base = size_t(i) * stride;
                for (int d = dmax; d >= 1; --d) {
                    int j = i + d;
                    cpx s(0.0, 0.0);
                    for (int koff = 1; koff <= dmax; ++koff) {
                        int r = i + koff;
                        cpx zval = (r <= j) ? ws.Z[size_t(r) * stride + (j - r)]
                                            : ws.Z[size_t(j) * stride + (r - j)];
                        s += ws.L[base + koff] * zval;
                    }
                    ws.Z[base + d] = -s;
                }
                cpx s0(0.0, 0.0);
                for (int koff = 1; koff <= dmax; ++koff) {
                    s0 += ws.L[base + koff] * ws.Z[base + koff];
                }
                ws.Z[base] = 1.0 / ws.D[i] - s0;
            }

            // Accumulate per-element Tr(M_e * Z) directly from the band!
            for (int e = 0; e < n_elem; ++e) {
                int nodes[3] = {2 * e, 2 * e + 1, 2 * e + 2};
                const double* em = &ws.elem_m_ab[size_t(e) * 9];
                cpx tr_e(0.0, 0.0);
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        double mab = em[a * 3 + b];
                        for (int c = 0; c < nc; ++c) {
                            int ia = ws.dof_map[nodes[a] * nc + c];
                            int ib = ws.dof_map[nodes[b] * nc + c];
                            if (ia < 0 || ib < 0) continue;
                            int lo = std::min(ia, ib);
                            int hi = std::max(ia, ib);
                            tr_e += mab * ws.Z[size_t(lo) * stride + (hi - lo)];
                        }
                    }
                }
                dst[e] += pref * std::imag(ez_dz * tr_e);
            }
        }
    }
}

int main(int argc, char** argv) {
    // CLI: ./wolfram_schwarzschild_sen [geom: schw|flat] [n_elem] [x_max] [r_cut_est] [lam_cut] [N_quad] [n_threads] [out_json]
    if (argc >= 2 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help")) {
        std::fprintf(stderr, "Usage: %s [schw|flat] [n_elem] [x_max] [r_cut_est] [lam_cut] [N_quad] [n_threads] [out_json]\n", argv[0]);
        return 0;
    }
    ModeGeom geom = GEOM_SCHW;
    int n_elem = 80;
    double x_max = 2.6;
    double r_cut_est = 3.25; // determines (m, l) ellipsoid cutoff
    double lam_cut = 850.0;
    int N_quad = 20;
    int n_threads = std::max(1, int(std::thread::hardware_concurrency()));
    std::string out_path = "exp11c_sen_raw.json";

    if (argc >= 2 && std::string(argv[1]) == "flat") geom = GEOM_FLAT_R3S1;
    if (argc >= 3) n_elem = std::max(2, std::atoi(argv[2]));
    if (argc >= 4) x_max = std::max(0.1, std::atof(argv[3]));
    if (argc >= 5) r_cut_est = std::max(1.05, std::atof(argv[4]));
    if (argc >= 6) lam_cut = std::max(10.0, std::atof(argv[5]));
    if (argc >= 7) {
        N_quad = std::max(4, std::atoi(argv[6]));
        if (N_quad % 2 != 0) N_quad += 1;
    }
    if (argc >= 8) n_threads = std::max(1, std::atoi(argv[7]));
    if (argc >= 9) out_path = argv[8];

    auto t0_wall = std::chrono::steady_clock::now();
    RadialMesh rm = build_mesh(n_elem, x_max, geom);

    // 9 heat-kernel times in clean asymptotic window [0.025, 0.095] (in 2M=1 units)
    std::vector<double> t_vals = {0.025, 0.030, 0.036, 0.043, 0.051, 0.060, 0.070, 0.082, 0.095};
    int n_t = int(t_vals.size());

    // Build list of (m, ell) tasks inside safe ellipsoid for r <= r_cut_est (with spin-2 margin):
    double B_max = 2.0; // global supremum of B(x) on Schwarzschild AND flat R^3 x S^1!
    if (geom == GEOM_SCHW) {
        double xc = std::sqrt(std::max(0.0, r_cut_est - 1.0));
        B_max = std::min(2.0, 2.0 * xc / std::sqrt(1.0 + xc * xc) * 1.08);
    }
    double r_safe = r_cut_est * 1.12;
    int m_max = int(std::ceil(B_max * std::sqrt(lam_cut))) + 4;
    int l_max = int(std::ceil(r_safe * std::sqrt(lam_cut))) + 4;

    struct Task { int m; int ell; double lam_lb; };
    std::vector<Task> tasks;
    for (int m = 0; m <= m_max; ++m) {
        double meff = std::max(0.0, double(m) - 2.0);
        double m_term = (meff * meff) / (B_max * B_max);
        for (int ell = 0; ell <= l_max; ++ell) {
            double l_term = (double(ell) * double(ell + 1)) / (r_safe * r_safe);
            double lb = m_term + l_term;
            if (lb <= lam_cut) {
                tasks.push_back({m, ell, lb});
            }
        }
    }

    std::fprintf(stderr,
        "[11C-2] geom=%s n_elem=%d x_max=%.2f r_cut_est=%.2f lam_cut=%.0f N_quad=%d | m_max=%d l_max=%d tasks=%zu threads=%d\n",
        (geom == GEOM_SCHW ? "schw" : "flat"), n_elem, x_max, r_cut_est, lam_cut, N_quad,
        m_max, l_max, tasks.size(), n_threads);

    std::atomic<size_t> next_idx{0};
    std::mutex acc_mtx;
    std::vector<double> tot_lich(size_t(n_t) * n_elem, 0.0);
    std::vector<double> tot_ghost(size_t(n_t) * n_elem, 0.0);

    auto worker = [&]() {
        Workspace ws;
        std::vector<double> loc_lich(size_t(n_t) * n_elem, 0.0);
        std::vector<double> loc_ghost(size_t(n_t) * n_elem, 0.0);
        while (true) {
            size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= tasks.size()) break;
            int m = tasks[idx].m;
            int ell = tasks[idx].ell;
            double lb = tasks[idx].lam_lb;
            double deg = double(2 * ell + 1) * (m == 0 ? 1.0 : 2.0);
            compute_sector_traces(m, ell, SEC_LICH_ODD,  geom, rm, t_vals, lb, deg, N_quad, ws, loc_lich);
            compute_sector_traces(m, ell, SEC_LICH_EVEN, geom, rm, t_vals, lb, deg, N_quad, ws, loc_lich);
            compute_sector_traces(m, ell, SEC_GHOST_ODD, geom, rm, t_vals, lb, deg, N_quad, ws, loc_ghost);
            compute_sector_traces(m, ell, SEC_GHOST_EVEN,geom, rm, t_vals, lb, deg, N_quad, ws, loc_ghost);
        }
        std::lock_guard<std::mutex> lk(acc_mtx);
        for (size_t i = 0; i < tot_lich.size(); ++i) {
            tot_lich[i] += loc_lich[i];
            tot_ghost[i] += loc_ghost[i];
        }
    };

    std::vector<std::thread> threads;
    for (int t = 0; t < n_threads; ++t) threads.emplace_back(worker);
    for (auto& th : threads) th.join();

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_wall).count();
    std::fprintf(stderr, "[11C-2] Done in %.2f s!\n", elapsed);

    // Write JSON output with element geometry + tot_lich + tot_ghost + tot_grav (= tot_lich - 2*tot_ghost)
    FILE* fp = std::fopen(out_path.c_str(), "w");
    if (!fp) { std::perror("fopen"); return 1; }
    std::fprintf(fp, "{\n");
    std::fprintf(fp, "  \"geom\": \"%s\",\n", (geom == GEOM_SCHW ? "schw" : "flat"));
    std::fprintf(fp, "  \"n_elem\": %d, \"x_max\": %.6f, \"r_cut_est\": %.6f, \"lam_cut\": %.2f,\n",
                 n_elem, x_max, r_cut_est, lam_cut);
    std::fprintf(fp, "  \"N_quad\": %d, \"m_max\": %d, \"l_max\": %d, \"n_tasks\": %zu, \"elapsed_s\": %.3f,\n",
                 N_quad, m_max, l_max, tasks.size(), elapsed);

    auto write_vec = [&](const char* name, const std::vector<double>& v, bool comma) {
        std::fprintf(fp, "  \"%s\": [", name);
        for (size_t i = 0; i < v.size(); ++i) {
            std::fprintf(fp, "%.12g%s", v[i], (i + 1 < v.size() ? ", " : ""));
        }
        std::fprintf(fp, "]%s\n", comma ? "," : "");
    };
    write_vec("t_vals", t_vals, true);
    write_vec("x_grid", rm.x_grid, true);
    write_vec("elem_xmid", rm.elem_xmid, true);
    write_vec("elem_rmid", rm.elem_rmid, true);
    write_vec("elem_vol4", rm.elem_vol4, true);

    std::vector<double> tot_grav(tot_lich.size());
    for (size_t i = 0; i < tot_lich.size(); ++i) tot_grav[i] = tot_lich[i] - 2.0 * tot_ghost[i];

    auto write_mat = [&](const char* name, const std::vector<double>& M, bool comma) {
        std::fprintf(fp, "  \"%s\": [\n", name);
        for (int it = 0; it < n_t; ++it) {
            std::fprintf(fp, "    [");
            for (int e = 0; e < n_elem; ++e) {
                std::fprintf(fp, "%.12g%s", M[size_t(it) * n_elem + e], (e + 1 < n_elem ? ", " : ""));
            }
            std::fprintf(fp, "]%s\n", (it + 1 < n_t ? "," : ""));
        }
        std::fprintf(fp, "  ]%s\n", comma ? "," : "");
    };
    write_mat("elem_tr_lich", tot_lich, true);
    write_mat("elem_tr_ghost", tot_ghost, true);
    write_mat("elem_tr_grav", tot_grav, false);
    std::fprintf(fp, "}\n");
    std::fclose(fp);
    return 0;
}
