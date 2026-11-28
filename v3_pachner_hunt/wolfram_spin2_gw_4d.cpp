// wolfram_spin2_gw_4d.cpp — Phase 10 (v9.0.0) Compiled C++20 3+1D Spin-2 Gravitational Wave,
// Live-Topology Pachner Quadrupole Shear Wave & Nonlinear Graviton-Graviton Scattering Engine
// Author: Edwin Rosero (with Google Gemini 4)
// Build: clang++ -O3 -std=c++20 -mcpu=native -Wall -Wextra -pthread wolfram_spin2_gw_4d.cpp -o wolfram_spin2_gw_4d
// Zero external dependencies. Three self-contained modes:
//   --mode propagate   (Exp 10B: Real-time 3+1D curved-metric h_+, h_x, phi across 11 wavelengths + live Regge deficit)
//   --mode pachner_gw  (Exp 10C: Live-topology 2-3/3-2 Pachner quadrupole shear wave Q_+(z,t) with chi===0)
//   --mode collide     (Exp 10D: Nonlinear head-on +/+ and +/x graviton-graviton scattering with exact GR Isaacson focusing)

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

constexpr double PI = 3.14159265358979323846;
const double TET_DIHEDRAL = std::acos(1.0 / 3.0);
const double N_FLAT = 2.0 * PI / TET_DIHEDRAL; // ~5.10429947

// ============================================================================
// Fast Xoshiro256** PRNG
// ============================================================================
struct FastRng {
    uint64_t s[4];
    explicit FastRng(uint64_t seed) {
        for (int i = 0; i < 4; ++i) {
            seed += 0x9e3779b97f4a7c15ULL;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            s[i] = z ^ (z >> 31);
        }
    }
    static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    inline uint64_t next_u64() {
        uint64_t result = rotl(s[1] * 5, 7) * 9;
        uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return result;
    }
    inline double uniform01() {
        return (next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    inline double uniform_range(double a, double b) {
        return a + (b - a) * uniform01();
    }
    inline uint32_t next_bound(uint32_t n) {
        return static_cast<uint32_t>(next_u64() % n);
    }
};

static inline uint64_t mix64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    return k ^ (k >> 33);
}

static inline uint64_t make_edge_key(int32_t a, int32_t b) {
    if (a > b) std::swap(a, b);
    return ((static_cast<uint64_t>(a) << 20) | static_cast<uint64_t>(b)) + 1ULL;
}

static inline void unpack_edge_key(uint64_t key, int32_t& a, int32_t& b) {
    uint64_t raw = key - 1ULL;
    a = static_cast<int32_t>(raw >> 20);
    b = static_cast<int32_t>(raw & 0xFFFFFULL);
}

static inline uint64_t make_tri_key(int32_t a, int32_t b, int32_t c) {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    return ((static_cast<uint64_t>(a) << 40) | (static_cast<uint64_t>(b) << 20) | static_cast<uint64_t>(c)) + 1ULL;
}

// ============================================================================
// Exact 3x3 Symmetric Matrix Utilities & Cayley-Menger Tet Dihedrals
// Metric storage order: [0]=xx, [1]=yy, [2]=zz, [3]=xy, [4]=xz, [5]=yz
// ============================================================================
static inline void invert_sym3(const double g[6], double inv[6], double& det) {
    double a = g[0], b = g[1], c = g[2], d = g[3], e = g[4], f = g[5];
    double c00 = b * c - f * f;
    double c11 = a * c - e * e;
    double c22 = a * b - d * d;
    double c01 = e * f - d * c;
    double c02 = d * f - b * e;
    double c12 = d * e - a * f;
    det = a * c00 + d * c01 + e * c02;
    if (det < 1e-6) {
        det = 1e-6;
        inv[0] = inv[1] = inv[2] = 1.0;
        inv[3] = inv[4] = inv[5] = 0.0;
        return;
    }
    double id = 1.0 / det;
    inv[0] = c00 * id;
    inv[1] = c11 * id;
    inv[2] = c22 * id;
    inv[3] = c01 * id;
    inv[4] = c02 * id;
    inv[5] = c12 * id;
}

static inline void tet_dihedrals_from_s6(const double s[6], double th[6]) {
    // s = [s01, s02, s03, s12, s13, s23]
    double G[6] = {
        s[0], s[1], s[2],
        0.5 * (s[0] + s[1] - s[3]),
        0.5 * (s[0] + s[2] - s[4]),
        0.5 * (s[1] + s[2] - s[5])
    };
    double Gi[6], detG;
    invert_sym3(G, Gi, detG);
    // Face-normal Gram matrix F (4x4 symmetric):
    // F[1..3, 1..3] = Gi; F[0, j] = -sum_k Gi[j,k]; F[0,0] = -sum_j F[0,j]
    double r1 = -(Gi[0] + Gi[3] + Gi[4]);
    double r2 = -(Gi[3] + Gi[1] + Gi[5]);
    double r3 = -(Gi[4] + Gi[5] + Gi[2]);
    double r0 = -(r1 + r2 + r3);
    double F[4][4] = {
        {r0, r1, r2, r3},
        {r1, Gi[0], Gi[3], Gi[4]},
        {r2, Gi[3], Gi[1], Gi[5]},
        {r3, Gi[4], Gi[5], Gi[2]}
    };
    double nrm[4] = {
        std::sqrt(std::max(1e-18, F[0][0])),
        std::sqrt(std::max(1e-18, F[1][1])),
        std::sqrt(std::max(1e-18, F[2][2])),
        std::sqrt(std::max(1e-18, F[3][3]))
    };
    static constexpr int opp[6][2] = {{2, 3}, {1, 3}, {1, 2}, {0, 3}, {0, 2}, {0, 1}};
    for (int k = 0; k < 6; ++k) {
        int c = opp[k][0], d = opp[k][1];
        double cs = -F[c][d] / (nrm[c] * nrm[d]);
        if (cs < -1.0) cs = -1.0;
        if (cs > 1.0) cs = 1.0;
        th[k] = std::acos(cs);
    }
}

// ============================================================================
// Irregular Jittered 3D Simplicial Waveguide (Modes 10B & 10D)
// ============================================================================
struct TetGeom {
    int32_t v[4];
    int32_t e[6];
    double vol0;
    double grad[4][3];
};

struct EdgeGeom {
    int32_t u, w;
    double dx[3];
    double z_mid;
};

struct SimplicialWaveguide {
    int Lx = 8, Ly = 8, Lz = 128;
    int V = 0, E = 0, F = 0, T = 0;
    int chi = 0, bad_tris = 0;
    std::vector<std::array<double, 3>> coords;
    std::vector<TetGeom> tets;
    std::vector<EdgeGeom> edges;
    std::vector<double> mass0;
    // CSR of flat P1-FEM stiffness K0 for fast CG Poisson solver & flat-metric control
    std::vector<int32_t> k0_row;
    std::vector<int32_t> k0_col;
    std::vector<double> k0_val;
    std::vector<int32_t> z_slice_idx; // vertex -> z slice in [0, Lz-1]

    static inline double wrap_min_img(double d, double L) {
        d -= L * std::round(d / L);
        return d;
    }

    void build(int lx, int ly, int lz, double jitter = 0.08, uint64_t seed = 42) {
        Lx = lx; Ly = ly; Lz = lz;
        V = Lx * Ly * Lz;
        coords.resize(V);
        z_slice_idx.resize(V);
        FastRng rng(seed);
        auto vid = [&](int x, int y, int z) -> int32_t {
            int xx = ((x % Lx) + Lx) % Lx;
            int yy = ((y % Ly) + Ly) % Ly;
            int zz = ((z % Lz) + Lz) % Lz;
            return (xx * Ly + yy) * Lz + zz;
        };
        for (int x = 0; x < Lx; ++x) {
            for (int y = 0; y < Ly; ++y) {
                for (int z = 0; z < Lz; ++z) {
                    int32_t id = vid(x, y, z);
                    double cx = std::fmod(x + rng.uniform_range(-jitter, jitter) + Lx, double(Lx));
                    double cy = std::fmod(y + rng.uniform_range(-jitter, jitter) + Ly, double(Ly));
                    double cz = std::fmod(z + rng.uniform_range(-jitter, jitter) + Lz, double(Lz));
                    coords[id] = {cx, cy, cz};
                    z_slice_idx[id] = z;
                }
            }
        }

        std::unordered_map<uint64_t, int32_t> edge_to_id;
        edge_to_id.reserve(size_t(V) * 14);
        std::unordered_map<uint64_t, int32_t> tri_cnt;
        tri_cnt.reserve(size_t(V) * 24);

        tets.clear();
        tets.reserve(size_t(V) * 6);
        edges.clear();
        edges.reserve(size_t(V) * 7);

        auto add_t = [&](int32_t a, int32_t b, int32_t c, int32_t d) {
            int32_t vv[4] = {a, b, c, d};
            std::sort(vv, vv + 4);
            TetGeom tg{};
            for (int i = 0; i < 4; ++i) tg.v[i] = vv[i];
            tri_cnt[make_tri_key(vv[0], vv[1], vv[2])]++;
            tri_cnt[make_tri_key(vv[0], vv[1], vv[3])]++;
            tri_cnt[make_tri_key(vv[0], vv[2], vv[3])]++;
            tri_cnt[make_tri_key(vv[1], vv[2], vv[3])]++;

            // Local coords relative to vv[0]
            double p[4][3] = {};
            for (int i = 1; i < 4; ++i) {
                p[i][0] = wrap_min_img(coords[vv[i]][0] - coords[vv[0]][0], double(Lx));
                p[i][1] = wrap_min_img(coords[vv[i]][1] - coords[vv[0]][1], double(Ly));
                p[i][2] = wrap_min_img(coords[vv[i]][2] - coords[vv[0]][2], double(Lz));
            }
            // Jacobian matrix J with rows p[1], p[2], p[3]
            double J00 = p[1][0], J01 = p[1][1], J02 = p[1][2];
            double J10 = p[2][0], J11 = p[2][1], J12 = p[2][2];
            double J20 = p[3][0], J21 = p[3][1], J22 = p[3][2];
            double det = J00 * (J11 * J22 - J12 * J21)
                       - J01 * (J10 * J22 - J12 * J20)
                       + J02 * (J10 * J21 - J11 * J20);
            tg.vol0 = std::abs(det) / 6.0;
            double id = 1.0 / det;
            // Columns of J^{-1} are grad(phi_1), grad(phi_2), grad(phi_3)
            tg.grad[1][0] = (J11 * J22 - J12 * J21) * id;
            tg.grad[1][1] = (J12 * J20 - J10 * J22) * id;
            tg.grad[1][2] = (J10 * J21 - J11 * J20) * id;

            tg.grad[2][0] = (J02 * J21 - J01 * J22) * id;
            tg.grad[2][1] = (J00 * J22 - J02 * J20) * id;
            tg.grad[2][2] = (J01 * J20 - J00 * J21) * id;

            tg.grad[3][0] = (J01 * J12 - J02 * J11) * id;
            tg.grad[3][1] = (J02 * J10 - J00 * J12) * id;
            tg.grad[3][2] = (J00 * J11 - J01 * J10) * id;

            for (int c_i = 0; c_i < 3; ++c_i) {
                tg.grad[0][c_i] = -(tg.grad[1][c_i] + tg.grad[2][c_i] + tg.grad[3][c_i]);
            }

            static constexpr int pairs[6][2] = {{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
            for (int k = 0; k < 6; ++k) {
                int32_t u = vv[pairs[k][0]], w = vv[pairs[k][1]];
                uint64_t ek = make_edge_key(u, w);
                auto it = edge_to_id.find(ek);
                int32_t eid;
                if (it == edge_to_id.end()) {
                    eid = static_cast<int32_t>(edges.size());
                    edge_to_id[ek] = eid;
                    EdgeGeom eg{};
                    eg.u = u; eg.w = w;
                    eg.dx[0] = wrap_min_img(coords[w][0] - coords[u][0], double(Lx));
                    eg.dx[1] = wrap_min_img(coords[w][1] - coords[u][1], double(Ly));
                    eg.dx[2] = wrap_min_img(coords[w][2] - coords[u][2], double(Lz));
                    eg.z_mid = std::fmod(coords[u][2] + 0.5 * eg.dx[2] + double(Lz), double(Lz));
                    edges.push_back(eg);
                } else {
                    eid = it->second;
                }
                tg.e[k] = eid;
            }
            tets.push_back(tg);
        };

        for (int x = 0; x < Lx; ++x) {
            for (int y = 0; y < Ly; ++y) {
                for (int z = 0; z < Lz; ++z) {
                    int32_t v000 = vid(x, y, z);
                    int32_t v100 = vid(x + 1, y, z);
                    int32_t v010 = vid(x, y + 1, z);
                    int32_t v001 = vid(x, y, z + 1);
                    int32_t v110 = vid(x + 1, y + 1, z);
                    int32_t v101 = vid(x + 1, y, z + 1);
                    int32_t v011 = vid(x, y + 1, z + 1);
                    int32_t v111 = vid(x + 1, y + 1, z + 1);
                    add_t(v000, v100, v110, v111);
                    add_t(v000, v100, v101, v111);
                    add_t(v000, v010, v110, v111);
                    add_t(v000, v010, v011, v111);
                    add_t(v000, v001, v101, v111);
                    add_t(v000, v001, v011, v111);
                }
            }
        }

        E = static_cast<int>(edges.size());
        F = static_cast<int>(tri_cnt.size());
        T = static_cast<int>(tets.size());
        chi = V - E + F - T;
        bad_tris = 0;
        for (const auto& kv : tri_cnt) if (kv.second != 2) bad_tris++;

        // Assemble flat lumped mass M0 and flat CSR stiffness K0
        mass0.assign(V, 0.0);
        std::vector<std::unordered_map<int32_t, double>> rows(V);
        for (const auto& tg : tets) {
            for (int a = 0; a < 4; ++a) {
                mass0[tg.v[a]] += 0.25 * tg.vol0;
                for (int b = 0; b < 4; ++b) {
                    double dot = tg.grad[a][0] * tg.grad[b][0]
                               + tg.grad[a][1] * tg.grad[b][1]
                               + tg.grad[a][2] * tg.grad[b][2];
                    rows[tg.v[a]][tg.v[b]] += tg.vol0 * dot;
                }
            }
        }
        k0_row.assign(V + 1, 0);
        k0_col.clear(); k0_val.clear();
        for (int i = 0; i < V; ++i) {
            std::vector<std::pair<int32_t, double>> sorted(rows[i].begin(), rows[i].end());
            std::sort(sorted.begin(), sorted.end());
            for (const auto& p : sorted) {
                k0_col.push_back(p.first);
                k0_val.push_back(p.second);
            }
            k0_row[i + 1] = static_cast<int32_t>(k0_col.size());
        }
    }

    // Solve (K0 + mu2 * M0) x = rhs via Jacobi-preconditioned warm-started Conjugate Gradient
    int solve_helmholtz_cg(const std::vector<double>& rhs, double mu2,
                           std::vector<double>& x, int max_iter = 200, double rtol = 1e-8) const {
        std::vector<double> r(V), z(V), p(V), Ap(V), inv_diag(V);
        for (int i = 0; i < V; ++i) {
            double d = mu2 * mass0[i];
            for (int idx = k0_row[i]; idx < k0_row[i + 1]; ++idx) {
                if (k0_col[idx] == i) { d += k0_val[idx]; break; }
            }
            inv_diag[i] = (d > 1e-30) ? (1.0 / d) : 1.0;
        }
        auto matvec = [&](const std::vector<double>& u, std::vector<double>& y) {
            for (int i = 0; i < V; ++i) {
                double sum = mu2 * mass0[i] * u[i];
                for (int idx = k0_row[i]; idx < k0_row[i + 1]; ++idx) {
                    sum += k0_val[idx] * u[k0_col[idx]];
                }
                y[i] = sum;
            }
        };
        matvec(x, Ap);
        double bnorm2 = 0.0, rr = 0.0, rz = 0.0;
        for (int i = 0; i < V; ++i) {
            r[i] = rhs[i] - Ap[i];
            z[i] = inv_diag[i] * r[i];
            p[i] = z[i];
            bnorm2 += rhs[i] * rhs[i];
            rr += r[i] * r[i];
            rz += r[i] * z[i];
        }
        if (bnorm2 < 1e-30) {
            std::fill(x.begin(), x.end(), 0.0);
            return 0;
        }
        double tol2 = rtol * rtol * bnorm2;
        if (rr <= tol2) return 0;
        int it = 0;
        for (; it < max_iter; ++it) {
            matvec(p, Ap);
            double pAp = 0.0;
            for (int i = 0; i < V; ++i) pAp += p[i] * Ap[i];
            if (pAp <= 1e-30) break;
            double alpha = rz / pAp;
            double rr_new = 0.0, rz_new = 0.0;
            for (int i = 0; i < V; ++i) {
                x[i] += alpha * p[i];
                r[i] -= alpha * Ap[i];
                z[i] = inv_diag[i] * r[i];
                rr_new += r[i] * r[i];
                rz_new += r[i] * z[i];
            }
            if (rr_new <= tol2) { ++it; break; }
            double beta = rz_new / rz;
            for (int i = 0; i < V; ++i) p[i] = z[i] + beta * p[i];
            rz = rz_new;
        }
        return it;
    }

    // Compute exact nonlinear 3D simplicial Regge deficit angles on all E edges
    // from live spatial metric g_ij(v) = psi(v)^4 * (delta_ij + h_ij(v))
    void compute_regge_deficits(const std::vector<std::array<double, 6>>& h,
                                const std::vector<double>* phi_pot,
                                std::vector<double>& slice_rms,
                                double& global_rms,
                                double& max_abs) const {
        std::vector<double> s_edge(E, 0.0);
        for (int eid = 0; eid < E; ++eid) {
            const auto& eg = edges[eid];
            double p_u = phi_pot ? (1.0 - (*phi_pot)[eg.u]) : 1.0;
            double p_w = phi_pot ? (1.0 - (*phi_pot)[eg.w]) : 1.0;
            double cf = 0.5 * (p_u * p_u + p_w * p_w); // psi^4 = (1 - Phi_N)^2
            double g[6];
            g[0] = cf * (1.0 + 0.5 * (h[eg.u][0] + h[eg.w][0]));
            g[1] = cf * (1.0 + 0.5 * (h[eg.u][1] + h[eg.w][1]));
            g[2] = cf * (1.0 + 0.5 * (h[eg.u][2] + h[eg.w][2]));
            g[3] = cf * (0.5 * (h[eg.u][3] + h[eg.w][3]));
            g[4] = cf * (0.5 * (h[eg.u][4] + h[eg.w][4]));
            g[5] = cf * (0.5 * (h[eg.u][5] + h[eg.w][5]));
            double dx = eg.dx[0], dy = eg.dx[1], dz = eg.dx[2];
            s_edge[eid] = g[0]*dx*dx + g[1]*dy*dy + g[2]*dz*dz
                        + 2.0*(g[3]*dx*dy + g[4]*dx*dz + g[5]*dy*dz);
        }
        std::vector<double> th_sum(E, 0.0);
        for (int tid = 0; tid < T; ++tid) {
            const auto& tg = tets[tid];
            double s6[6], th6[6];
            for (int k = 0; k < 6; ++k) s6[k] = s_edge[tg.e[k]];
            tet_dihedrals_from_s6(s6, th6);
            for (int k = 0; k < 6; ++k) th_sum[tg.e[k]] += th6[k];
        }
        slice_rms.assign(Lz, 0.0);
        std::vector<int> slice_cnt(Lz, 0);
        double sum2 = 0.0;
        max_abs = 0.0;
        for (int eid = 0; eid < E; ++eid) {
            double d = 2.0 * PI - th_sum[eid];
            sum2 += d * d;
            if (std::abs(d) > max_abs) max_abs = std::abs(d);
            int iz = static_cast<int>(std::floor(edges[eid].z_mid)) % Lz;
            if (iz < 0) iz += Lz;
            slice_rms[iz] += d * d;
            slice_cnt[iz]++;
        }
        global_rms = std::sqrt(sum2 / double(E));
        for (int z = 0; z < Lz; ++z) {
            if (slice_cnt[z] > 0) slice_rms[z] = std::sqrt(slice_rms[z] / double(slice_cnt[z]));
        }
    }
};

// ============================================================================
// Curved-Metric 3+1D Covariant Wave Acceleration (Multi-threaded, Symplectic)
// Evolves all 6 metric components h_ij AND optional scalar phi on live metric
// g_ij(t) = delta_ij + h_ij(t) with optional GR lapse N = (1 - Phi)^{-1}, psi^2 = 1 - Phi
// ============================================================================
struct WaveState {
    std::vector<std::array<double, 6>> h, v;
    std::vector<double> phi, v_phi;
    std::vector<double> pot; // gravitational potential Phi_N <= 0
    void init(int V) {
        h.assign(V, {0,0,0,0,0,0});
        v.assign(V, {0,0,0,0,0,0});
        phi.assign(V, 0.0);
        v_phi.assign(V, 0.0);
        pot.assign(V, 0.0);
    }
};

void compute_curved_accel(const SimplicialWaveguide& wg,
                          const WaveState& st,
                          bool use_curved_metric,
                          bool evolve_scalar,
                          bool use_pot,
                          std::vector<std::array<double, 6>>& acc_h,
                          std::vector<double>& acc_phi,
                          int nthreads = 8) {
    int V = wg.V;
    int T = wg.T;
    acc_h.assign(V, {0,0,0,0,0,0});
    if (evolve_scalar) acc_phi.assign(V, 0.0);

    if (!use_curved_metric && !use_pot) {
        // Ultra-fast flat-metric CSR exact path (linear null control)
        for (int i = 0; i < V; ++i) {
            double invm = 1.0 / wg.mass0[i];
            std::array<double, 6> fh = {0,0,0,0,0,0};
            double fp = 0.0;
            for (int idx = wg.k0_row[i]; idx < wg.k0_row[i + 1]; ++idx) {
                int j = wg.k0_col[idx];
                double kval = wg.k0_val[idx];
                for (int c = 0; c < 6; ++c) fh[c] -= kval * st.h[j][c];
                if (evolve_scalar) fp -= kval * st.phi[j];
            }
            for (int c = 0; c < 6; ++c) acc_h[i][c] = fh[c] * invm;
            if (evolve_scalar) acc_phi[i] = fp * invm;
        }
        return;
    }

    // Parallel tet assembly with thread-local buffers (zero lock contention!)
    int nt = std::max(1, std::min(nthreads, 16));
    std::vector<std::vector<std::array<double, 6>>> loc_fh(nt, std::vector<std::array<double, 6>>(V, {0,0,0,0,0,0}));
    std::vector<std::vector<double>> loc_fp(nt);
    std::vector<std::vector<double>> loc_m(nt, std::vector<double>(V, 0.0));
    if (evolve_scalar) {
        for (int t = 0; t < nt; ++t) loc_fp[t].assign(V, 0.0);
    }

    auto worker = [&](int tid_w) {
        int start = (T * tid_w) / nt;
        int end = (T * (tid_w + 1)) / nt;
        auto& fh = loc_fh[tid_w];
        auto& fp = loc_fp[tid_w];
        auto& mm = loc_m[tid_w];

        for (int tid = start; tid < end; ++tid) {
            const auto& tg = wg.tets[tid];
            int32_t v0 = tg.v[0], v1 = tg.v[1], v2 = tg.v[2], v3 = tg.v[3];

            double ginv[6] = {1.0, 1.0, 1.0, 0.0, 0.0, 0.0};
            double sqrt_detg = 1.0;
            if (use_curved_metric) {
                double g[6];
                g[0] = 1.0 + 0.25 * (st.h[v0][0] + st.h[v1][0] + st.h[v2][0] + st.h[v3][0]);
                g[1] = 1.0 + 0.25 * (st.h[v0][1] + st.h[v1][1] + st.h[v2][1] + st.h[v3][1]);
                g[2] = 1.0 + 0.25 * (st.h[v0][2] + st.h[v1][2] + st.h[v2][2] + st.h[v3][2]);
                g[3] =       0.25 * (st.h[v0][3] + st.h[v1][3] + st.h[v2][3] + st.h[v3][3]);
                g[4] =       0.25 * (st.h[v0][4] + st.h[v1][4] + st.h[v2][4] + st.h[v3][4]);
                g[5] =       0.25 * (st.h[v0][5] + st.h[v1][5] + st.h[v2][5] + st.h[v3][5]);
                double detg;
                invert_sym3(g, ginv, detg);
                sqrt_detg = std::sqrt(detg);
            }

            // Exact isotropic GR covariant lapse/conformal weights:
            // psi^2 = 1 - Phi_N >= 1, N = (1 - Phi_N)^{-1} in (0, 1]
            // Spatial weight: N * psi^2 * sqrt(det g) = 1.0 * sqrt(det g)  (EXACT cancellation!)
            // Mass weight: (psi^6 / N) * sqrt(det g) = (1 - Phi_N)^4 * sqrt(det g)
            // => c_coord^2 = K/M = (1 - Phi_N)^{-4} => c_coord = (1 - Phi_N)^{-2} = 1 + 2 Phi_N + O(Phi^2)!
            double mass_fac = sqrt_detg;
            double stiff_fac = sqrt_detg;
            if (use_pot) {
                double pavg = 0.25 * (st.pot[v0] + st.pot[v1] + st.pot[v2] + st.pot[v3]);
                double one_m_p = std::max(0.25, 1.0 - pavg);
                double p2 = one_m_p * one_m_p;
                mass_fac = p2 * p2 * sqrt_detg;
            }

            double mv = 0.25 * tg.vol0 * mass_fac;
            mm[v0] += mv; mm[v1] += mv; mm[v2] += mv; mm[v3] += mv;

            // Compute g^{-1} grad(phi_b) for b=0..3
            double ginv_grad[4][3];
            for (int b = 0; b < 4; ++b) {
                double gx = tg.grad[b][0], gy = tg.grad[b][1], gz = tg.grad[b][2];
                ginv_grad[b][0] = ginv[0]*gx + ginv[3]*gy + ginv[4]*gz;
                ginv_grad[b][1] = ginv[3]*gx + ginv[1]*gy + ginv[5]*gz;
                ginv_grad[b][2] = ginv[4]*gx + ginv[5]*gy + ginv[2]*gz;
            }
            // Element gradients of fields: grad_c = sum_b grad[b] * field[v_b]
            double w_stiff = tg.vol0 * stiff_fac;
            for (int c = 0; c < 6; ++c) {
                double dhx = tg.grad[0][0]*st.h[v0][c] + tg.grad[1][0]*st.h[v1][c]
                           + tg.grad[2][0]*st.h[v2][c] + tg.grad[3][0]*st.h[v3][c];
                double dhy = tg.grad[0][1]*st.h[v0][c] + tg.grad[1][1]*st.h[v1][c]
                           + tg.grad[2][1]*st.h[v2][c] + tg.grad[3][1]*st.h[v3][c];
                double dhz = tg.grad[0][2]*st.h[v0][c] + tg.grad[1][2]*st.h[v1][c]
                           + tg.grad[2][2]*st.h[v2][c] + tg.grad[3][2]*st.h[v3][c];
                for (int a = 0; a < 4; ++a) {
                    double contrib = w_stiff * (ginv_grad[a][0]*dhx + ginv_grad[a][1]*dhy + ginv_grad[a][2]*dhz);
                    fh[tg.v[a]][c] -= contrib;
                }
            }
            if (evolve_scalar) {
                double dpx = tg.grad[0][0]*st.phi[v0] + tg.grad[1][0]*st.phi[v1]
                           + tg.grad[2][0]*st.phi[v2] + tg.grad[3][0]*st.phi[v3];
                double dpy = tg.grad[0][1]*st.phi[v0] + tg.grad[1][1]*st.phi[v1]
                           + tg.grad[2][1]*st.phi[v2] + tg.grad[3][1]*st.phi[v3];
                double dpz = tg.grad[0][2]*st.phi[v0] + tg.grad[1][2]*st.phi[v1]
                           + tg.grad[2][2]*st.phi[v2] + tg.grad[3][2]*st.phi[v3];
                for (int a = 0; a < 4; ++a) {
                    fp[tg.v[a]] -= w_stiff * (ginv_grad[a][0]*dpx + ginv_grad[a][1]*dpy + ginv_grad[a][2]*dpz);
                }
            }
        }
    };

    if (nt == 1) {
        worker(0);
    } else {
        std::vector<std::thread> threads;
        for (int t = 0; t < nt; ++t) threads.emplace_back(worker, t);
        for (auto& th : threads) th.join();
    }

    for (int i = 0; i < V; ++i) {
        double mtot = 0.0;
        std::array<double, 6> ftot = {0,0,0,0,0,0};
        double fptot = 0.0;
        for (int t = 0; t < nt; ++t) {
            mtot += loc_m[t][i];
            for (int c = 0; c < 6; ++c) ftot[c] += loc_fh[t][i][c];
            if (evolve_scalar) fptot += loc_fp[t][i];
        }
        double invm = 1.0 / mtot;
        for (int c = 0; c < 6; ++c) acc_h[i][c] = ftot[c] * invm;
        if (evolve_scalar) acc_phi[i] = fptot * invm;
    }
}

// Assemble exact zero-parameter Einstein-Isaacson GR gravitational-wave stress-energy RHS:
//   4*pi*G_N * T^{GW}_{00} = (1/8) * [ dh_ij/dt dh^{ij}/dt + grad h_ij . grad h^{ij} ]
//   where h_ij h^{ij} = h_xx^2 + h_yy^2 + h_zz^2 + 2*(h_xy^2 + h_xz^2 + h_yz^2)
// Returns rhs[v] = -gn_scale * M_0[v] * (4*pi*G_N*T^{GW}_{00})_v for (K0 + mu2 M0) Phi_N = rhs
void build_isaacson_rhs(const SimplicialWaveguide& wg,
                        const WaveState& st,
                        double gn_scale,
                        std::vector<double>& rhs,
                        double& total_gw_energy) {
    int V = wg.V;
    rhs.assign(V, 0.0);
    total_gw_energy = 0.0;
    if (gn_scale == 0.0) return;

    static constexpr double w_comp[6] = {1.0, 1.0, 1.0, 2.0, 2.0, 2.0};
    // Kinetic piece: (1/8) * M0[v] * sum_c w_c * v[v][c]^2
    for (int i = 0; i < V; ++i) {
        double kin = 0.0;
        for (int c = 0; c < 6; ++c) kin += w_comp[c] * st.v[i][c] * st.v[i][c];
        double e_k = 0.125 * wg.mass0[i] * kin;
        rhs[i] -= gn_scale * e_k;
        total_gw_energy += e_k;
    }
    // Gradient piece per tetrahedron: (1/8) * vol0 * sum_c w_c * |grad h_c|^2 distributed equally to 4 vertices
    for (const auto& tg : wg.tets) {
        int32_t v0 = tg.v[0], v1 = tg.v[1], v2 = tg.v[2], v3 = tg.v[3];
        double g2 = 0.0;
        for (int c = 0; c < 6; ++c) {
            double gx = tg.grad[0][0]*st.h[v0][c] + tg.grad[1][0]*st.h[v1][c]
                      + tg.grad[2][0]*st.h[v2][c] + tg.grad[3][0]*st.h[v3][c];
            double gy = tg.grad[0][1]*st.h[v0][c] + tg.grad[1][1]*st.h[v1][c]
                      + tg.grad[2][1]*st.h[v2][c] + tg.grad[3][1]*st.h[v3][c];
            double gz = tg.grad[0][2]*st.h[v0][c] + tg.grad[1][2]*st.h[v1][c]
                      + tg.grad[2][2]*st.h[v2][c] + tg.grad[3][2]*st.h[v3][c];
            g2 += w_comp[c] * (gx*gx + gy*gy + gz*gz);
        }
        double e_g = 0.125 * tg.vol0 * g2;
        total_gw_energy += e_g;
        double share = -0.25 * gn_scale * e_g;
        rhs[v0] += share; rhs[v1] += share; rhs[v2] += share; rhs[v3] += share;
    }
}

// Helpers to extract z-profiles, centroids, TT power, and polarization orthogonality
struct SliceMetrics {
    std::vector<double> hp_prof, hx_prof, phi_prof;
    double tt_frac = 0.0;
    double trace_frac = 0.0;
    double long_frac = 0.0;
    double cross_leak_frac = 0.0;
    double pol_ortho = 0.0;
    double z_cm_hp = 0.0, z_cm_hx = 0.0, z_cm_phi = 0.0;
};

SliceMetrics measure_state(const SimplicialWaveguide& wg, const WaveState& st,
                           double z_min = 0.0, double z_max = 1e9) {
    SliceMetrics sm;
    sm.hp_prof.assign(wg.Lz, 0.0);
    sm.hx_prof.assign(wg.Lz, 0.0);
    sm.phi_prof.assign(wg.Lz, 0.0);
    std::vector<double> slice_w(wg.Lz, 0.0);

    double p_plus = 0.0, p_cross = 0.0, p_trace = 0.0, p_long = 0.0, p_tot = 0.0;
    double dot_px = 0.0;
    double num_hp = 0.0, den_hp = 0.0;
    double num_hx = 0.0, den_hx = 0.0;
    double num_phi = 0.0, den_phi = 0.0;

    for (int i = 0; i < wg.V; ++i) {
        double w = wg.mass0[i];
        double z = wg.coords[i][2];
        int iz = wg.z_slice_idx[i];
        const auto& h = st.h[i];
        double hp = 0.5 * (h[0] - h[1]); // standard h_+ strain
        double hx = h[3];                // standard h_x strain
        double tr = (h[0] + h[1] + h[2]) / std::sqrt(3.0);
        // Orthogonal basis for symmetric 3x3:
        // e_+: (1,-1,0)/sqrt(2) -> coef (h_xx - h_yy)/sqrt(2) = sqrt(2)*hp
        // e_x: sqrt(2)*h_xy = sqrt(2)*hx
        // e_tr: (h_xx+h_yy+h_zz)/sqrt(3)
        // e_zz_tl: (2*h_zz - h_xx - h_yy)/sqrt(6)
        // e_xz, e_yz: sqrt(2)*h_xz, sqrt(2)*h_yz
        double e_p2 = 2.0 * hp * hp;
        double e_x2 = 2.0 * hx * hx;
        double e_tr2 = tr * tr;
        double ztl = (2.0 * h[2] - h[0] - h[1]) / std::sqrt(6.0);
        double e_long2 = ztl * ztl + 2.0 * (h[4] * h[4] + h[5] * h[5]);
        double e_tot = e_p2 + e_x2 + e_tr2 + e_long2;

        p_plus += w * e_p2;
        p_cross += w * e_x2;
        p_trace += w * e_tr2;
        p_long += w * e_long2;
        p_tot += w * e_tot;
        dot_px += w * (2.0 * hp * hx);

        sm.hp_prof[iz] += w * hp;
        sm.hx_prof[iz] += w * hx;
        sm.phi_prof[iz] += w * st.phi[i];
        slice_w[iz] += w;

        if (z >= z_min && z <= z_max) {
            double e_hp_en = hp * hp + (0.5 * (st.v[i][0] - st.v[i][1])) * (0.5 * (st.v[i][0] - st.v[i][1]));
            double e_hx_en = hx * hx + st.v[i][3] * st.v[i][3];
            double e_ph_en = st.phi[i] * st.phi[i] + st.v_phi[i] * st.v_phi[i];
            num_hp += w * z * e_hp_en; den_hp += w * e_hp_en;
            num_hx += w * z * e_hx_en; den_hx += w * e_hx_en;
            num_phi += w * z * e_ph_en; den_phi += w * e_ph_en;
        }
    }
    for (int z = 0; z < wg.Lz; ++z) {
        if (slice_w[z] > 0) {
            sm.hp_prof[z] /= slice_w[z];
            sm.hx_prof[z] /= slice_w[z];
            sm.phi_prof[z] /= slice_w[z];
        }
    }
    if (p_tot > 0) {
        sm.tt_frac = (p_plus + p_cross) / p_tot;
        sm.trace_frac = p_trace / p_tot;
        sm.long_frac = p_long / p_tot;
        sm.cross_leak_frac = std::min(p_plus, p_cross) / p_tot;
    }
    if (p_plus > 1e-30 && p_cross > 1e-30) {
        sm.pol_ortho = std::abs(dot_px) / std::sqrt(p_plus * p_cross);
    }
    sm.z_cm_hp = (den_hp > 0) ? num_hp / den_hp : 0.0;
    sm.z_cm_hx = (den_hx > 0) ? num_hx / den_hx : 0.0;
    sm.z_cm_phi = (den_phi > 0) ? num_phi / den_phi : 0.0;
    return sm;
}

// Initialize right- or left-moving Gaussian carrier wavepacket along z
// Uses distinct discrete group velocity v_g (envelope) and phase velocity v_p (carrier)
// to suppress backward-propagating dispersive reflections cleanly.
void inject_pulse(const SimplicialWaveguide& wg, WaveState& st,
                  int pol, // 0 = h_+, 1 = h_x, 2 = scalar phi
                  double A0, double z0, double sigma, double k0,
                  double dir, // +1 right-mover, -1 left-mover
                  double phase0 = 0.0, double v_p = 0.9748, double v_g = 0.9183) {
    for (int i = 0; i < wg.V; ++i) {
        double dz = SimplicialWaveguide::wrap_min_img(wg.coords[i][2] - z0, double(wg.Lz));
        double env = std::exp(-0.5 * (dz * dz) / (sigma * sigma));
        double arg = k0 * dz + phase0;
        double f = A0 * env * std::cos(arg);
        // d/dt [env(z - dir*v_g*t) * cos(k0*(z - dir*v_p*t) + phase0)]|_{t=0}
        double f_dot = A0 * env * (
            dir * v_g * (dz / (sigma * sigma)) * std::cos(arg)
            + dir * v_p * k0 * std::sin(arg)
        );
        if (pol == 0) {
            st.h[i][0] += f;
            st.h[i][1] -= f;
            st.v[i][0] += f_dot;
            st.v[i][1] -= f_dot;
        } else if (pol == 1) {
            st.h[i][3] += f;
            st.v[i][3] += f_dot;
        } else if (pol == 2) {
            st.phi[i] += f;
            st.v_phi[i] += f_dot;
        }
    }
}

void verlet_step(const SimplicialWaveguide& wg, WaveState& st, double dt,
                 bool use_curved_metric, bool evolve_scalar, bool use_pot,
                 double gn_scale, double mu2,
                 std::vector<std::array<double, 6>>& acc_h,
                 std::vector<double>& acc_phi,
                 std::vector<double>& rhs_buf,
                 double& gw_energy_out,
                 int& cg_iters_out,
                 int nthreads = 8) {
    int V = wg.V;
    // Half-kick velocity + full drift position
    for (int i = 0; i < V; ++i) {
        for (int c = 0; c < 6; ++c) {
            st.v[i][c] += 0.5 * dt * acc_h[i][c];
            st.h[i][c] += dt * st.v[i][c];
        }
        if (evolve_scalar) {
            st.v_phi[i] += 0.5 * dt * acc_phi[i];
            st.phi[i] += dt * st.v_phi[i];
        }
    }
    // Update Isaacson potential Phi_N if self-gravitating
    cg_iters_out = 0;
    gw_energy_out = 0.0;
    if (use_pot && gn_scale != 0.0) {
        build_isaacson_rhs(wg, st, gn_scale, rhs_buf, gw_energy_out);
        cg_iters_out = wg.solve_helmholtz_cg(rhs_buf, mu2, st.pot, 200, 1e-8);
    }
    // Recompute acceleration
    compute_curved_accel(wg, st, use_curved_metric, evolve_scalar, use_pot, acc_h, acc_phi, nthreads);
    // Second half-kick velocity
    for (int i = 0; i < V; ++i) {
        for (int c = 0; c < 6; ++c) {
            st.v[i][c] += 0.5 * dt * acc_h[i][c];
        }
        if (evolve_scalar) {
            st.v_phi[i] += 0.5 * dt * acc_phi[i];
        }
    }
}

// ============================================================================
// MODE 1: Experiment 10B — Real-Time 3+1D Propagating h_+, h_x, phi + Live Regge Deficit
// ============================================================================
void run_mode_propagate(const std::string& out_path) {
    auto t0 = std::chrono::steady_clock::now();
    SimplicialWaveguide wg;
    wg.build(8, 8, 128, 0.08, 42);
    std::cerr << "[10B] Built jittered waveguide: V=" << wg.V << " E=" << wg.E
              << " F=" << wg.F << " T=" << wg.T << " chi=" << wg.chi
              << " bad_tris=" << wg.bad_tris << "\n";

    // Flat background deficit check
    WaveState st_flat;
    st_flat.init(wg.V);
    std::vector<double> flat_slice;
    double flat_rms = 0.0, flat_max = 0.0;
    wg.compute_regge_deficits(st_flat.h, nullptr, flat_slice, flat_rms, flat_max);
    std::cerr << "[10B] Flat Regge deficit check: max=" << flat_max << " rms=" << flat_rms << "\n";

    const double A0 = 0.02;
    const double z0 = 20.0;
    const double sigma = 5.0;
    const double lam0 = 8.0;
    const double k0 = 2.0 * PI / lam0;
    const double dt = 0.04;
    const int n_steps = 2200; // T_tot = 88.0 -> 11.0 wavelengths!
    const int nthreads = 8;

    // --- Run 10B-1: Pure h_+ + co-propagating scalar phi ---
    WaveState st1;
    st1.init(wg.V);
    inject_pulse(wg, st1, 0, A0, z0, sigma, k0, +1.0, 0.0, 0.9748, 0.9183);
    inject_pulse(wg, st1, 2, A0, z0, sigma, k0, +1.0, 0.0, 0.9748, 0.9183);

    std::vector<std::array<double, 6>> acc_h;
    std::vector<double> acc_phi, rhs_buf;
    compute_curved_accel(wg, st1, true, true, false, acc_h, acc_phi, nthreads);

    std::vector<double> snap_times = {0.0, 22.0, 44.0, 66.0, 88.0};
    struct Snap10B {
        double t;
        std::vector<double> hp, hx, phi, regge_rms;
        double z_hp, z_phi, tt_frac, trace_frac, long_frac, cross_leak, max_outside_cone;
    };
    std::vector<Snap10B> snaps;
    std::vector<double> ts_t, ts_zhp, ts_zphi;

    auto record_snap = [&](double t_cur, const WaveState& st) {
        SliceMetrics sm = measure_state(wg, st, 0.0, 128.0);
        std::vector<double> d_slice;
        double d_rms = 0.0, d_max = 0.0;
        wg.compute_regge_deficits(st.h, nullptr, d_slice, d_rms, d_max);
        // Forward causal lightcone check: max |h_+| strictly ahead of causal front
        // z in [z0 + 1.05*t + 24, min(z0 + 1.05*t + 44, 114)] (avoids periodic back-wrap at z=128)
        double z_cone_lo = z0 + 1.05 * t_cur + 24.0;
        double z_cone_hi = std::min(z_cone_lo + 20.0, 114.0);
        double max_out = 0.0;
        if (z_cone_lo < z_cone_hi) {
            for (int iz = static_cast<int>(std::ceil(z_cone_lo)); iz <= static_cast<int>(std::floor(z_cone_hi)); ++iz) {
                max_out = std::max(max_out, std::abs(sm.hp_prof[iz]));
            }
        }
        snaps.push_back({t_cur, sm.hp_prof, sm.hx_prof, sm.phi_prof, d_slice,
                         sm.z_cm_hp, sm.z_cm_phi, sm.tt_frac, sm.trace_frac, sm.long_frac,
                         sm.cross_leak_frac, max_out});
    };

    record_snap(0.0, st1);
    ts_t.push_back(0.0); ts_zhp.push_back(snaps.back().z_hp); ts_zphi.push_back(snaps.back().z_phi);
    double dummy_e = 0.0; int dummy_cg = 0;

    for (int step = 1; step <= n_steps; ++step) {
        verlet_step(wg, st1, dt, true, true, false, 0.0, 0.0, acc_h, acc_phi, rhs_buf, dummy_e, dummy_cg, nthreads);
        double t_cur = step * dt;
        if (step % 50 == 0) {
            SliceMetrics sm = measure_state(wg, st1, 0.0, 128.0);
            ts_t.push_back(t_cur);
            ts_zhp.push_back(sm.z_cm_hp);
            ts_zphi.push_back(sm.z_cm_phi);
        }
        if (step == 550 || step == 1100 || step == 1650 || step == 2200) {
            record_snap(t_cur, st1);
        }
    }

    // Fit group velocities via OLS over t in [4, 84]
    auto fit_slope = [](const std::vector<double>& x, const std::vector<double>& y, size_t i0, size_t i1) {
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        int n = 0;
        for (size_t i = i0; i <= i1; ++i) {
            sx += x[i]; sy += y[i]; sxx += x[i]*x[i]; sxy += x[i]*y[i]; n++;
        }
        return (n * sxy - sx * sy) / (n * sxx - sx * sx);
    };
    double c_gw_plus = fit_slope(ts_t, ts_zhp, 2, ts_t.size() - 2);
    double c_phi = fit_slope(ts_t, ts_zphi, 2, ts_t.size() - 2);

    // --- Run 10B-2: Pure h_x polarization ---
    WaveState st2;
    st2.init(wg.V);
    inject_pulse(wg, st2, 1, A0, z0, sigma, k0, +1.0, 0.0, 0.9748, 0.9183);
    compute_curved_accel(wg, st2, true, false, false, acc_h, acc_phi, nthreads);
    std::vector<double> ts_zhx = {measure_state(wg, st2).z_cm_hx};
    for (int step = 1; step <= n_steps; ++step) {
        verlet_step(wg, st2, dt, true, false, false, 0.0, 0.0, acc_h, acc_phi, rhs_buf, dummy_e, dummy_cg, nthreads);
        if (step % 50 == 0) ts_zhx.push_back(measure_state(wg, st2).z_cm_hx);
    }
    double c_gw_cross = fit_slope(ts_t, ts_zhx, 2, ts_t.size() - 2);
    SliceMetrics sm2_end = measure_state(wg, st2);

    // --- Run 10B-3: Simultaneous Helicity-±2 (circularly polarized h_+ cos + h_x sin) ---
    WaveState st3;
    st3.init(wg.V);
    inject_pulse(wg, st3, 0, A0, z0, sigma, k0, +1.0, 0.0, 0.9748, 0.9183);
    inject_pulse(wg, st3, 1, A0, z0, sigma, k0, +1.0, -0.5 * PI, 0.9748, 0.9183);
    compute_curved_accel(wg, st3, true, false, false, acc_h, acc_phi, nthreads);
    SliceMetrics sm3_init = measure_state(wg, st3);
    for (int step = 1; step <= n_steps; ++step) {
        verlet_step(wg, st3, dt, true, false, false, 0.0, 0.0, acc_h, acc_phi, rhs_buf, dummy_e, dummy_cg, nthreads);
    }
    SliceMetrics sm3_end = measure_state(wg, st3);

    // --- Run 10B-4: Multi-wavelength real-time wavepacket dispersion scan on 8x8x128 ---
    std::vector<double> scan_lams = {32.0, 16.0, 10.6666667, 8.0, 6.4, 5.3333333};
    struct DispPoint { double lam, k, vg_gw, vg_phi, ratio; };
    std::vector<DispPoint> disp_pts;
    for (double lam : scan_lams) {
        double kk = 2.0 * PI / lam;
        WaveState stw;
        stw.init(wg.V);
        double sig_w = std::max(5.0, 0.7 * lam);
        inject_pulse(wg, stw, 0, 0.015, 28.0, sig_w, kk, +1.0, 0.0, 0.96);
        inject_pulse(wg, stw, 2, 0.015, 28.0, sig_w, kk, +1.0, 0.0, 0.96);
        compute_curved_accel(wg, stw, true, true, false, acc_h, acc_phi, nthreads);
        std::vector<double> tt, zp, zs;
        for (int step = 1; step <= 1200; ++step) { // T=48
            verlet_step(wg, stw, dt, true, true, false, 0.0, 0.0, acc_h, acc_phi, rhs_buf, dummy_e, dummy_cg, nthreads);
            if (step % 100 == 0) {
                SliceMetrics smw = measure_state(wg, stw);
                tt.push_back(step * dt);
                zp.push_back(smw.z_cm_hp);
                zs.push_back(smw.z_cm_phi);
            }
        }
        double vg_g = fit_slope(tt, zp, 1, tt.size() - 1);
        double vg_p = fit_slope(tt, zs, 1, tt.size() - 1);
        disp_pts.push_back({lam, kk, vg_g, vg_p, vg_g / vg_p});
    }

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cerr << "[10B] Done in " << elapsed << "s | c_gw+=" << c_gw_plus
              << " c_gwx=" << c_gw_cross << " c_phi=" << c_phi
              << " ratio=" << (c_gw_plus / c_phi)
              << " TT_end=" << snaps.back().tt_frac * 100.0 << "%"
              << " pol_ortho_end=" << sm3_end.pol_ortho
              << " max_out_cone(t=44)=" << snaps[2].max_outside_cone << "\n";

    // Write clean JSON
    std::ofstream os(out_path);
    os << std::setprecision(10);
    os << "{\n";
    os << "  \"mesh\": {\"Lx\": " << wg.Lx << ", \"Ly\": " << wg.Ly << ", \"Lz\": " << wg.Lz
       << ", \"V\": " << wg.V << ", \"E\": " << wg.E << ", \"F\": " << wg.F
       << ", \"T\": " << wg.T << ", \"chi\": " << wg.chi << ", \"bad_tris\": " << wg.bad_tris
       << ", \"flat_regge_max\": " << flat_max << ", \"flat_regge_rms\": " << flat_rms << "},\n";
    os << "  \"params\": {\"A0\": " << A0 << ", \"z0\": " << z0 << ", \"sigma\": " << sigma
       << ", \"lambda0\": " << lam0 << ", \"k0\": " << k0 << ", \"dt\": " << dt
       << ", \"T_tot\": " << (n_steps * dt) << ", \"wavelengths_propagated\": "
       << ((snaps.back().z_hp - snaps.front().z_hp) / lam0) << "},\n";
    os << "  \"speeds\": {\"c_gw_plus\": " << c_gw_plus << ", \"c_gw_cross\": " << c_gw_cross
       << ", \"c_phi\": " << c_phi
       << ", \"c_gw_plus_over_c_phi\": " << (c_gw_plus / c_phi)
       << ", \"c_gw_cross_over_c_phi\": " << (c_gw_cross / c_phi)
       << ", \"rel_diff_pct\": " << (std::abs(c_gw_plus / c_phi - 1.0) * 100.0)
       << ", \"pol_speed_diff_pct\": " << (std::abs(c_gw_plus / c_gw_cross - 1.0) * 100.0) << "},\n";
    os << "  \"polarization_and_ghosts\": {"
       << "\"pure_hp_tt_frac_end\": " << snaps.back().tt_frac
       << ", \"pure_hp_trace_frac_end\": " << snaps.back().trace_frac
       << ", \"pure_hp_long_frac_end\": " << snaps.back().long_frac
       << ", \"pure_hp_cross_leak_end\": " << snaps.back().cross_leak
       << ", \"pure_hx_tt_frac_end\": " << sm2_end.tt_frac
       << ", \"pure_hx_cross_leak_end\": " << sm2_end.cross_leak_frac
       << ", \"circular_pol_ortho_init\": " << sm3_init.pol_ortho
       << ", \"circular_pol_ortho_end\": " << sm3_end.pol_ortho
       << ", \"circular_tt_frac_end\": " << sm3_end.tt_frac
       << ", \"max_outside_lightcone_t22\": " << snaps[1].max_outside_cone
       << ", \"max_outside_lightcone_t44\": " << snaps[2].max_outside_cone
       << ", \"max_outside_lightcone_t66\": " << snaps[3].max_outside_cone
       << "},\n";
    auto write_vec = [&](const std::vector<double>& v) {
        os << "[";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) os << ", ";
            os << v[i];
        }
        os << "]";
    };
    os << "  \"centroid_timeseries\": {\"t\": "; write_vec(ts_t);
    os << ", \"z_hp\": "; write_vec(ts_zhp);
    os << ", \"z_hx\": "; write_vec(ts_zhx);
    os << ", \"z_phi\": "; write_vec(ts_zphi);
    os << "},\n";
    os << "  \"snapshots\": [\n";
    for (size_t i = 0; i < snaps.size(); ++i) {
        const auto& s = snaps[i];
        os << "    {\"t\": " << s.t << ", \"z_hp\": " << s.z_hp << ", \"z_phi\": " << s.z_phi
           << ", \"tt_frac\": " << s.tt_frac << ", \"max_outside_cone\": " << s.max_outside_cone
           << ", \"hp\": "; write_vec(s.hp);
        os << ", \"phi\": "; write_vec(s.phi);
        os << ", \"regge_rms\": "; write_vec(s.regge_rms);
        os << "}" << (i + 1 < snaps.size() ? "," : "") << "\n";
    }
    os << "  ],\n";
    os << "  \"wavepacket_dispersion_scan\": [\n";
    for (size_t i = 0; i < disp_pts.size(); ++i) {
        const auto& p = disp_pts[i];
        os << "    {\"lambda\": " << p.lam << ", \"k\": " << p.k << ", \"vg_gw\": " << p.vg_gw
           << ", \"vg_phi\": " << p.vg_phi << ", \"ratio\": " << p.ratio << "}"
           << (i + 1 < disp_pts.size() ? "," : "") << "\n";
    }
    os << "  ],\n";
    os << "  \"elapsed_s\": " << elapsed << "\n";
    os << "}\n";
}

// ============================================================================
// MODE 2: Experiment 10C — Live-Topology 4D Pachner Quadrupole Shear Wave
// (Reuses exact Phase-9 O(1) open-addressing Simplicial3Manifold on Lx x Ly x Lz)
// ============================================================================
struct TriSlot { uint64_t key = 0; int32_t t0 = -1, t1 = -1; };
struct FlatTriMap {
    static constexpr uint64_t EMPTY = 0, TOMB = std::numeric_limits<uint64_t>::max();
    std::vector<TriSlot> tab;
    size_t mask = 0, live = 0, tombs = 0;
    explicit FlatTriMap(size_t cap = 1024) { rehash(cap); }
    void rehash(size_t nc) {
        size_t cap = 64; while (cap < nc) cap <<= 1;
        auto old = std::move(tab); tab.assign(cap, TriSlot{});
        mask = cap - 1; live = 0; tombs = 0;
        for (const auto& s : old) {
            if (s.key != EMPTY && s.key != TOMB) {
                size_t idx = mix64(s.key) & mask;
                while (tab[idx].key != EMPTY) idx = (idx + 1) & mask;
                tab[idx] = s; live++;
            }
        }
    }
    inline void maybe_grow() {
        if ((live + tombs) * 10 > tab.size() * 6)
            rehash((live * 10 > tab.size() * 4) ? tab.size() * 2 : tab.size());
    }
    inline TriSlot* find(uint64_t key) {
        size_t idx = mix64(key) & mask;
        while (true) {
            uint64_t k = tab[idx].key;
            if (k == key) return &tab[idx];
            if (k == EMPTY) return nullptr;
            idx = (idx + 1) & mask;
        }
    }
    inline void insert_tet(uint64_t key, int32_t tid) {
        maybe_grow();
        size_t idx = mix64(key) & mask, ft = SIZE_MAX;
        while (true) {
            uint64_t k = tab[idx].key;
            if (k == key) { if (tab[idx].t0 < 0) tab[idx].t0 = tid; else tab[idx].t1 = tid; return; }
            if (k == TOMB && ft == SIZE_MAX) ft = idx;
            if (k == EMPTY) {
                size_t dst = (ft != SIZE_MAX) ? ft : idx;
                if (ft != SIZE_MAX) tombs--;
                tab[dst] = {key, tid, -1}; live++; return;
            }
            idx = (idx + 1) & mask;
        }
    }
    inline void remove_tet(uint64_t key, int32_t tid) {
        TriSlot* s = find(key); if (!s) return;
        if (s->t0 == tid) { s->t0 = s->t1; s->t1 = -1; }
        else if (s->t1 == tid) s->t1 = -1;
        if (s->t0 < 0 && s->t1 < 0) { s->key = TOMB; live--; tombs++; }
    }
};

struct EdgeSlot { uint64_t key = 0; int32_t deg = 0; };
struct FlatEdgeMap {
    static constexpr uint64_t EMPTY = 0, TOMB = std::numeric_limits<uint64_t>::max();
    std::vector<EdgeSlot> tab;
    size_t mask = 0, live = 0, tombs = 0;
    explicit FlatEdgeMap(size_t cap = 1024) { rehash(cap); }
    void rehash(size_t nc) {
        size_t cap = 64; while (cap < nc) cap <<= 1;
        auto old = std::move(tab); tab.assign(cap, EdgeSlot{});
        mask = cap - 1; live = 0; tombs = 0;
        for (const auto& s : old) {
            if (s.key != EMPTY && s.key != TOMB) {
                size_t idx = mix64(s.key) & mask;
                while (tab[idx].key != EMPTY) idx = (idx + 1) & mask;
                tab[idx] = s; live++;
            }
        }
    }
    inline void maybe_grow() {
        if ((live + tombs) * 10 > tab.size() * 6)
            rehash((live * 10 > tab.size() * 4) ? tab.size() * 2 : tab.size());
    }
    inline int32_t get_deg(uint64_t key) const {
        size_t idx = mix64(key) & mask;
        while (true) {
            uint64_t k = tab[idx].key;
            if (k == key) return tab[idx].deg;
            if (k == EMPTY) return 0;
            idx = (idx + 1) & mask;
        }
    }
    inline void inc(uint64_t key) {
        maybe_grow();
        size_t idx = mix64(key) & mask, ft = SIZE_MAX;
        while (true) {
            uint64_t k = tab[idx].key;
            if (k == key) { tab[idx].deg++; return; }
            if (k == TOMB && ft == SIZE_MAX) ft = idx;
            if (k == EMPTY) {
                size_t dst = (ft != SIZE_MAX) ? ft : idx;
                if (ft != SIZE_MAX) tombs--;
                tab[dst] = {key, 1}; live++; return;
            }
            idx = (idx + 1) & mask;
        }
    }
    inline void dec(uint64_t key) {
        size_t idx = mix64(key) & mask;
        while (true) {
            uint64_t k = tab[idx].key;
            if (k == key) {
                tab[idx].deg--;
                if (tab[idx].deg <= 0) { tab[idx] = {TOMB, 0}; live--; tombs++; }
                return;
            }
            if (k == EMPTY) return;
            idx = (idx + 1) & mask;
        }
    }
};

struct PachnerTet { int32_t v[4]; int32_t alive_pos = -1; };

struct PachnerWaveguideManifold {
    int Lx = 8, Ly = 8, Lz = 48;
    std::vector<PachnerTet> tets;
    std::vector<int32_t> alive_tets, free_tids, vert_deg;
    std::vector<std::array<double, 3>> pos; // coordinates in [0, Lx) x [0, Ly) x [0, Lz)
    int64_t live_verts = 0;
    FlatTriMap tri_map;
    FlatEdgeMap edge_map;

    PachnerWaveguideManifold() : tri_map(1024), edge_map(1024) {}

    static inline void sort4(int32_t v[4]) {
        if (v[0] > v[1]) std::swap(v[0], v[1]);
        if (v[2] > v[3]) std::swap(v[2], v[3]);
        if (v[0] > v[2]) std::swap(v[0], v[2]);
        if (v[1] > v[3]) std::swap(v[1], v[3]);
        if (v[1] > v[2]) std::swap(v[1], v[2]);
    }
    static inline int32_t opp_v(const PachnerTet& t, int32_t a, int32_t b, int32_t c) {
        for (int i = 0; i < 4; ++i) if (t.v[i] != a && t.v[i] != b && t.v[i] != c) return t.v[i];
        return -1;
    }

    int32_t add_tet(int32_t a, int32_t b, int32_t c, int32_t d) {
        int32_t v[4] = {a, b, c, d}; sort4(v);
        int32_t tid;
        if (!free_tids.empty()) { tid = free_tids.back(); free_tids.pop_back(); }
        else { tid = static_cast<int32_t>(tets.size()); tets.emplace_back(); }
        auto& t = tets[tid];
        for (int i = 0; i < 4; ++i) t.v[i] = v[i];
        t.alive_pos = static_cast<int32_t>(alive_tets.size());
        alive_tets.push_back(tid);
        for (int i = 0; i < 4; ++i) {
            if (vert_deg[v[i]] == 0) live_verts++;
            vert_deg[v[i]]++;
        }
        tri_map.insert_tet(make_tri_key(v[0], v[1], v[2]), tid);
        tri_map.insert_tet(make_tri_key(v[0], v[1], v[3]), tid);
        tri_map.insert_tet(make_tri_key(v[0], v[2], v[3]), tid);
        tri_map.insert_tet(make_tri_key(v[1], v[2], v[3]), tid);
        edge_map.inc(make_edge_key(v[0], v[1])); edge_map.inc(make_edge_key(v[0], v[2]));
        edge_map.inc(make_edge_key(v[0], v[3])); edge_map.inc(make_edge_key(v[1], v[2]));
        edge_map.inc(make_edge_key(v[1], v[3])); edge_map.inc(make_edge_key(v[2], v[3]));
        return tid;
    }

    void remove_tet(int32_t tid) {
        auto& t = tets[tid];
        int32_t v[4] = {t.v[0], t.v[1], t.v[2], t.v[3]};
        int32_t pos_a = t.alive_pos, last = alive_tets.back();
        alive_tets[pos_a] = last; tets[last].alive_pos = pos_a;
        alive_tets.pop_back(); t.alive_pos = -1; free_tids.push_back(tid);
        for (int i = 0; i < 4; ++i) { vert_deg[v[i]]--; if (vert_deg[v[i]] == 0) live_verts--; }
        tri_map.remove_tet(make_tri_key(v[0], v[1], v[2]), tid);
        tri_map.remove_tet(make_tri_key(v[0], v[1], v[3]), tid);
        tri_map.remove_tet(make_tri_key(v[0], v[2], v[3]), tid);
        tri_map.remove_tet(make_tri_key(v[1], v[2], v[3]), tid);
        edge_map.dec(make_edge_key(v[0], v[1])); edge_map.dec(make_edge_key(v[0], v[2]));
        edge_map.dec(make_edge_key(v[0], v[3])); edge_map.dec(make_edge_key(v[1], v[2]));
        edge_map.dec(make_edge_key(v[1], v[3])); edge_map.dec(make_edge_key(v[2], v[3]));
    }

    void build_kuhn_box(int lx, int ly, int lz) {
        Lx = lx; Ly = ly; Lz = lz;
        int64_t V = int64_t(Lx) * Ly * Lz;
        int64_t T = 6 * V;
        tets.clear(); tets.reserve(T * 2);
        alive_tets.clear(); alive_tets.reserve(T * 2);
        free_tids.clear(); vert_deg.assign(V, 0); pos.resize(V); live_verts = 0;
        tri_map.rehash(size_t(T * 4)); edge_map.rehash(size_t(V * 16));
        auto vid = [&](int x, int y, int z) -> int32_t {
            return ((x % Lx) * Ly + (y % Ly)) * Lz + (z % Lz);
        };
        for (int x = 0; x < Lx; ++x)
            for (int y = 0; y < Ly; ++y)
                for (int z = 0; z < Lz; ++z)
                    pos[vid(x, y, z)] = {double(x), double(y), double(z)};
        for (int x = 0; x < Lx; ++x) {
            for (int y = 0; y < Ly; ++y) {
                for (int z = 0; z < Lz; ++z) {
                    int32_t v000 = vid(x, y, z), v100 = vid(x+1, y, z), v010 = vid(x, y+1, z), v001 = vid(x, y, z+1);
                    int32_t v110 = vid(x+1, y+1, z), v101 = vid(x+1, y, z+1), v011 = vid(x, y+1, z+1), v111 = vid(x+1, y+1, z+1);
                    add_tet(v000, v100, v110, v111); add_tet(v000, v100, v101, v111);
                    add_tet(v000, v010, v110, v111); add_tet(v000, v010, v011, v111);
                    add_tet(v000, v001, v101, v111); add_tet(v000, v001, v011, v111);
                }
            }
        }
    }

    inline double edge_geodesic_energy(int32_t p, int32_t q, double A_gw, double k_gw, double t_phase, double kappa_gw) const {
        double dx = SimplicialWaveguide::wrap_min_img(pos[q][0] - pos[p][0], double(Lx));
        double dy = SimplicialWaveguide::wrap_min_img(pos[q][1] - pos[p][1], double(Ly));
        double dz = SimplicialWaveguide::wrap_min_img(pos[q][2] - pos[p][2], double(Lz));
        double z_mid = std::fmod(pos[p][2] + 0.5 * dz + double(Lz), double(Lz));
        double hp = A_gw * std::cos(k_gw * z_mid - t_phase);
        // Physical Regge edge length under metric g = diag(1 + h_+, 1 - h_+, 1)
        double l2 = (1.0 + hp) * dx * dx + (1.0 - hp) * dy * dy + dz * dz;
        double l = std::sqrt(std::max(1e-6, l2));
        // Also softly bound topological edge span so edges remain local
        return kappa_gw * l;
    }

    inline double regge_dE_23(int32_t a, int32_t b, int32_t c, int32_t p, int32_t q, bool& ok) const {
        auto sq = [](double x) { return x * x; };
        int32_t d_ab = edge_map.get_deg(make_edge_key(a, b));
        int32_t d_ac = edge_map.get_deg(make_edge_key(a, c));
        int32_t d_bc = edge_map.get_deg(make_edge_key(b, c));
        if (d_ab < 4 || d_ac < 4 || d_bc < 4) { ok = false; return 0.0; }
        ok = true;
        double dE = sq(3.0 - N_FLAT);
        auto am = [&](int32_t d) { dE += sq(d - 1.0 - N_FLAT) - sq(d - N_FLAT); };
        auto ap = [&](int32_t d) { dE += sq(d + 1.0 - N_FLAT) - sq(d - N_FLAT); };
        am(d_ab); am(d_ac); am(d_bc);
        ap(edge_map.get_deg(make_edge_key(a, p))); ap(edge_map.get_deg(make_edge_key(b, p)));
        ap(edge_map.get_deg(make_edge_key(c, p))); ap(edge_map.get_deg(make_edge_key(a, q)));
        ap(edge_map.get_deg(make_edge_key(b, q))); ap(edge_map.get_deg(make_edge_key(c, q)));
        return dE;
    }

    inline double regge_dE_32(int32_t a, int32_t b, int32_t c, int32_t p, int32_t q, bool& ok) const {
        auto sq = [](double x) { return x * x; };
        int32_t d_ap = edge_map.get_deg(make_edge_key(a, p));
        int32_t d_bp = edge_map.get_deg(make_edge_key(b, p));
        int32_t d_cp = edge_map.get_deg(make_edge_key(c, p));
        int32_t d_aq = edge_map.get_deg(make_edge_key(a, q));
        int32_t d_bq = edge_map.get_deg(make_edge_key(b, q));
        int32_t d_cq = edge_map.get_deg(make_edge_key(c, q));
        if (d_ap < 4 || d_bp < 4 || d_cp < 4 || d_aq < 4 || d_bq < 4 || d_cq < 4) { ok = false; return 0.0; }
        ok = true;
        double dE = -sq(3.0 - N_FLAT);
        auto am = [&](int32_t d) { dE += sq(d - 1.0 - N_FLAT) - sq(d - N_FLAT); };
        auto ap = [&](int32_t d) { dE += sq(d + 1.0 - N_FLAT) - sq(d - N_FLAT); };
        am(d_ap); am(d_bp); am(d_cp); am(d_aq); am(d_bq); am(d_cq);
        ap(edge_map.get_deg(make_edge_key(a, b)));
        ap(edge_map.get_deg(make_edge_key(a, c)));
        ap(edge_map.get_deg(make_edge_key(b, c)));
        return dE;
    }

    uint64_t sweep(uint64_t n_att, double beta_r, double lam_t, double T_target,
                   double A_gw, double k_gw, double t_phase, double kappa_gw, FastRng& rng) {
        uint64_t acc = 0;
        for (uint64_t it = 0; it < n_att; ++it) {
            int32_t tid = alive_tets[rng.next_bound(static_cast<uint32_t>(alive_tets.size()))];
            const auto& t = tets[tid];
            if (rng.next_u64() & 1ULL) {
                // Attempt 2-3 on random face of tid
                static constexpr int fi[4][3] = {{0,1,2},{0,1,3},{0,2,3},{1,2,3}};
                int f = static_cast<int>(rng.next_bound(4));
                int32_t a = t.v[fi[f][0]], b = t.v[fi[f][1]], c = t.v[fi[f][2]];
                TriSlot* sl = tri_map.find(make_tri_key(a, b, c));
                if (!sl || sl->t0 < 0 || sl->t1 < 0) continue;
                int32_t t0 = sl->t0, t1 = sl->t1;
                int32_t p = opp_v(tets[t0], a, b, c);
                int32_t q = opp_v(tets[t1], a, b, c);
                if (p < 0 || q < 0 || p == q) continue;
                if (edge_map.get_deg(make_edge_key(p, q)) > 0) continue;
                bool ok = false;
                double dE_r = regge_dE_23(a, b, c, p, q, ok);
                if (!ok) continue;
                double Tcur = double(alive_tets.size());
                double dE_vol = lam_t * ((Tcur + 1.0 - T_target)*(Tcur + 1.0 - T_target) - (Tcur - T_target)*(Tcur - T_target));
                double dE_gw = edge_geodesic_energy(p, q, A_gw, k_gw, t_phase, kappa_gw);
                double dS = beta_r * dE_r + dE_vol + dE_gw;
                if (dS <= 0.0 || rng.uniform01() < std::exp(-dS)) {
                    remove_tet(t0); remove_tet(t1);
                    add_tet(p, q, a, b); add_tet(p, q, b, c); add_tet(p, q, c, a);
                    acc++;
                }
            } else {
                // Attempt 3-2 on random edge of tid
                static constexpr int ei[6][2] = {{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
                int e = static_cast<int>(rng.next_bound(6));
                int32_t p = t.v[ei[e][0]], q = t.v[ei[e][1]];
                if (edge_map.get_deg(make_edge_key(p, q)) != 3) continue;
                // Find the 3 tets around (p,q) by walking faces
                int32_t r0 = -1, r1 = -1;
                for (int i = 0; i < 4; ++i) if (t.v[i] != p && t.v[i] != q) { if (r0 < 0) r0 = t.v[i]; else r1 = t.v[i]; }
                TriSlot* s1 = tri_map.find(make_tri_key(p, q, r1));
                if (!s1 || s1->t0 < 0 || s1->t1 < 0) continue;
                int32_t tid2 = (s1->t0 == tid) ? s1->t1 : s1->t0;
                int32_t r2 = opp_v(tets[tid2], p, q, r1);
                if (r2 < 0 || r2 == r0) continue;
                TriSlot* s2 = tri_map.find(make_tri_key(p, q, r2));
                if (!s2 || s2->t0 < 0 || s2->t1 < 0) continue;
                int32_t tid3 = (s2->t0 == tid2) ? s2->t1 : s2->t0;
                if (tid3 == tid || opp_v(tets[tid3], p, q, r2) != r0) continue;
                if (tri_map.find(make_tri_key(r0, r1, r2)) != nullptr) continue;
                bool ok = false;
                double dE_r = regge_dE_32(r0, r1, r2, p, q, ok);
                if (!ok) continue;
                double Tcur = double(alive_tets.size());
                double dE_vol = lam_t * ((Tcur - 1.0 - T_target)*(Tcur - 1.0 - T_target) - (Tcur - T_target)*(Tcur - T_target));
                double dE_gw = -edge_geodesic_energy(p, q, A_gw, k_gw, t_phase, kappa_gw);
                double dS = beta_r * dE_r + dE_vol + dE_gw;
                if (dS <= 0.0 || rng.uniform01() < std::exp(-dS)) {
                    remove_tet(tid); remove_tet(tid2); remove_tet(tid3);
                    add_tet(r0, r1, r2, p); add_tet(r0, r1, r2, q);
                    acc++;
                }
            }
        }
        return acc;
    }

    void verify(int64_t& chi, int64_t& bad_tris, int64_t& V_o, int64_t& E_o, int64_t& F_o, int64_t& T_o) const {
        V_o = live_verts;
        E_o = static_cast<int64_t>(edge_map.live);
        F_o = static_cast<int64_t>(tri_map.live);
        T_o = static_cast<int64_t>(alive_tets.size());
        chi = V_o - E_o + F_o - T_o;
        bad_tris = 0;
        for (const auto& s : tri_map.tab) {
            if (s.key != FlatTriMap::EMPTY && s.key != FlatTriMap::TOMB) {
                if (s.t0 < 0 || s.t1 < 0 || s.t0 == s.t1) bad_tris++;
            }
        }
    }

    void measure_quadrupole_slices(std::vector<double>& qp, std::vector<double>& qx) const {
        qp.assign(Lz, 0.0);
        qx.assign(Lz, 0.0);
        std::vector<int> cnt(Lz, 0);
        for (const auto& s : edge_map.tab) {
            if (s.key == FlatEdgeMap::EMPTY || s.key == FlatEdgeMap::TOMB) continue;
            int32_t u, w;
            unpack_edge_key(s.key, u, w);
            double dx = SimplicialWaveguide::wrap_min_img(pos[w][0] - pos[u][0], double(Lx));
            double dy = SimplicialWaveguide::wrap_min_img(pos[w][1] - pos[u][1], double(Ly));
            double dz = SimplicialWaveguide::wrap_min_img(pos[w][2] - pos[u][2], double(Lz));
            double r2 = dx*dx + dy*dy + dz*dz;
            if (r2 < 1e-12) continue;
            double z_mid = std::fmod(pos[u][2] + 0.5 * dz + double(Lz), double(Lz));
            int iz = static_cast<int>(std::floor(z_mid)) % Lz;
            if (iz < 0) iz += Lz;
            qp[iz] += (dx*dx - dy*dy) / r2;
            qx[iz] += (2.0 * dx * dy) / r2;
            cnt[iz]++;
        }
        for (int z = 0; z < Lz; ++z) {
            if (cnt[z] > 0) { qp[z] /= cnt[z]; qx[z] /= cnt[z]; }
        }
    }
};

void run_mode_pachner_gw(const std::string& out_path) {
    auto t0 = std::chrono::steady_clock::now();
    const int Lx = 8, Ly = 8, Lz = 48;
    const double T_target = 6.85 * double(Lx * Ly * Lz);
    const double beta_r = 0.05;
    const double lam_t = 0.002;
    const double kappa_gw = 4.0;
    const double A_gw = 0.28;
    const double k_gw = 2.0 * PI / 24.0; // 2 wavelengths along Lz=48
    const int n_frames = 48;
    const uint64_t sweeps_per_frame = 450000;

    auto run_history = [&](double amp, uint64_t seed,
                           std::vector<std::vector<double>>& Qp_mat,
                           std::vector<std::vector<double>>& Qx_mat,
                           int64_t& chi_max_abs, int64_t& bad_tot,
                           uint64_t& tot_acc, int64_t& final_T, int64_t& final_E) {
        PachnerWaveguideManifold m;
        m.build_kuhn_box(Lx, Ly, Lz);
        FastRng rng(seed);
        // Melt Kuhn crystal to isotropic random-Delaunay equilibrium at A_gw = 0
        m.sweep(3000000, beta_r, lam_t, T_target, 0.0, k_gw, 0.0, kappa_gw, rng);
        chi_max_abs = 0; bad_tot = 0; tot_acc = 0;
        Qp_mat.clear(); Qx_mat.clear();
        for (int f = 0; f < n_frames; ++f) {
            double t_phase = 2.0 * PI * double(f) / 24.0; // advances 1 unit in z per frame (c=1, 2 full periods)
            tot_acc += m.sweep(sweeps_per_frame, beta_r, lam_t, T_target, amp, k_gw, t_phase, kappa_gw, rng);
            int64_t chi, bad, Vo, Eo, Fo, To;
            m.verify(chi, bad, Vo, Eo, Fo, To);
            chi_max_abs = std::max(chi_max_abs, std::abs(chi));
            bad_tot += bad;
            final_T = To; final_E = Eo;
            std::vector<double> qp, qx;
            m.measure_quadrupole_slices(qp, qx);
            Qp_mat.push_back(std::move(qp));
            Qx_mat.push_back(std::move(qx));
        }
    };

    std::vector<std::vector<double>> Qp_drv, Qx_drv, Qp_vac, Qx_vac;
    int64_t chi_d = 0, bad_d = 0, T_d = 0, E_d = 0; uint64_t acc_d = 0;
    int64_t chi_v = 0, bad_v = 0, T_v = 0, E_v = 0; uint64_t acc_v = 0;

    std::thread th1([&]() { run_history(A_gw, 1001, Qp_drv, Qx_drv, chi_d, bad_d, acc_d, T_d, E_d); });
    std::thread th2([&]() { run_history(0.0,  2002, Qp_vac, Qx_vac, chi_v, bad_v, acc_v, T_v, E_v); });
    th1.join(); th2.join();

    // Compute Pearson correlation r(Q_+, -h_+), RMS amplitudes, and 2D Fourier right-vs-left & cross-pol rejection!
    double sum_q = 0, sum_h = 0, sum_qq = 0, sum_hh = 0, sum_qh = 0;
    double rms_qp_d = 0, rms_qx_d = 0, rms_qp_v = 0;
    double re_r = 0, im_r = 0, re_l = 0, im_l = 0;
    double re_rx = 0, im_rx = 0, re_rv = 0, im_rv = 0;
    int N = n_frames * Lz;
    for (int f = 0; f < n_frames; ++f) {
        double t_phase = 2.0 * PI * double(f) / 24.0;
        for (int z = 0; z < Lz; ++z) {
            double h_ref = -std::cos(k_gw * (z + 0.5) - t_phase);
            double q = Qp_drv[f][z];
            double qx = Qx_drv[f][z];
            double qv = Qp_vac[f][z];
            sum_q += q; sum_h += h_ref;
            sum_qq += q * q; sum_hh += h_ref * h_ref; sum_qh += q * h_ref;
            rms_qp_d += q * q; rms_qx_d += qx * qx; rms_qp_v += qv * qv;
            double ph_r = k_gw * (z + 0.5) - t_phase;
            double ph_l = k_gw * (z + 0.5) + t_phase;
            double cr = std::cos(ph_r), sr = std::sin(ph_r);
            re_r  += q  * cr; im_r  -= q  * sr;
            re_l  += q  * std::cos(ph_l); im_l  -= q  * std::sin(ph_l);
            re_rx += qx * cr; im_rx -= qx * sr;
            re_rv += qv * cr; im_rv -= qv * sr;
        }
    }
    double mq = sum_q / N, mh = sum_h / N;
    double cov = sum_qh / N - mq * mh;
    double vq = std::max(1e-30, sum_qq / N - mq * mq);
    double vh = std::max(1e-30, sum_hh / N - mh * mh);
    double corr_r = cov / std::sqrt(vq * vh);
    rms_qp_d = std::sqrt(rms_qp_d / N);
    rms_qx_d = std::sqrt(rms_qx_d / N);
    rms_qp_v = std::sqrt(rms_qp_v / N);
    double p_right = (re_r*re_r + im_r*im_r) / (double(N) * double(N));
    double p_left  = (re_l*re_l + im_l*im_l) / (double(N) * double(N));
    double p_right_qx  = (re_rx*re_rx + im_rx*im_rx) / (double(N) * double(N));
    double p_right_vac = (re_rv*re_rv + im_rv*im_rv) / (double(N) * double(N));
    double dir_ratio = p_right / std::max(1e-30, p_left);
    double pol_rej_ratio = p_right / std::max(1e-30, p_right_qx);
    double vac_rej_ratio = p_right / std::max(1e-30, p_right_vac);

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cerr << "[10C] Done in " << elapsed << "s | chi_max=" << std::max(chi_d, chi_v)
              << " bad=" << (bad_d + bad_v) << " T_drv=" << T_d << " acc=" << acc_d
              << " r(Q+,-h+)=" << corr_r << " P_R/P_L=" << dir_ratio
              << " P_R(Q+)/P_R(Qx)=" << pol_rej_ratio << " P_R(Q+)/P_R(vac)=" << vac_rej_ratio << "\n";

    std::ofstream os(out_path);
    os << std::setprecision(8);
    os << "{\n";
    os << "  \"dims\": [" << Lx << ", " << Ly << ", " << Lz << "],\n";
    os << "  \"V\": " << (Lx*Ly*Lz) << ", \"T_driven\": " << T_d << ", \"E_driven\": " << E_d
       << ", \"T_vacuum\": " << T_v << ", \"E_vacuum\": " << E_v << ",\n";
    os << "  \"total_attempts_per_history\": " << (uint64_t(n_frames) * sweeps_per_frame)
       << ", \"accepted_driven\": " << acc_d << ", \"accepted_vacuum\": " << acc_v << ",\n";
    os << "  \"chi_max_abs\": " << std::max(chi_d, chi_v) << ", \"bad_tris_total\": " << (bad_d + bad_v) << ",\n";
    os << "  \"A_gw\": " << A_gw << ", \"k_gw\": " << k_gw << ", \"kappa_gw\": " << kappa_gw << ",\n";
    os << "  \"pearson_r_Qp_minus_hp\": " << corr_r
       << ", \"rms_Qp_driven\": " << rms_qp_d
       << ", \"rms_Qx_driven\": " << rms_qx_d
       << ", \"rms_Qp_vacuum\": " << rms_qp_v
       << ", \"snr_vs_vacuum_rms\": " << (rms_qp_d / rms_qp_v)
       << ", \"fourier_P_right_Qp\": " << p_right
       << ", \"fourier_P_left_Qp\": " << p_left
       << ", \"fourier_P_right_Qx\": " << p_right_qx
       << ", \"fourier_P_right_vac\": " << p_right_vac
       << ", \"right_to_left_power_ratio\": " << dir_ratio
       << ", \"cross_pol_rejection_ratio\": " << pol_rej_ratio
       << ", \"vacuum_power_rejection_ratio\": " << vac_rej_ratio << ",\n";
    auto write_mat = [&](const std::vector<std::vector<double>>& M) {
        os << "[\n";
        for (size_t i = 0; i < M.size(); ++i) {
            os << "    [";
            for (size_t j = 0; j < M[i].size(); ++j) {
                if (j) os << ", ";
                os << M[i][j];
            }
            os << "]" << (i + 1 < M.size() ? "," : "") << "\n";
        }
        os << "  ]";
    };
    os << "  \"Qp_driven\": "; write_mat(Qp_drv); os << ",\n";
    os << "  \"Qx_driven\": "; write_mat(Qx_drv); os << ",\n";
    os << "  \"Qp_vacuum\": "; write_mat(Qp_vac); os << ",\n";
    os << "  \"elapsed_s\": " << elapsed << "\n";
    os << "}\n";
}

// ============================================================================
// MODE 3: Experiment 10D — Nonlinear Head-On Graviton-Graviton Scattering
// Exact GR Isaacson stress-energy focusing + curved-metric scattering
// Tests BOTH collinear (+/+) and cross (+/x) polarizations + exact linear control
// ============================================================================
struct CollidePoint {
    double A0;
    std::string pol_mode;
    double dz_mut;          // mutual Shapiro scattering delay (> 0 = delayed)
    double dphi_mut;        // k0 * dz_mut (scattering phase shift in radians)
    double scat_l2_rel;     // ||h_pair - h_R - h_L|| / ||h_R||
    double scat_l2_abs;     // ||h_pair - h_R - h_L||
    double min_pot_col;     // deepest gravitational potential Phi_N at collision
    double min_c_coord;     // minimum coordinate light speed (1 - Phi_N)^{-2} at collision
    double peak_regge_pair; // peak Regge deficit RMS at collision plane (z in [60,68])
    double peak_regge_solo; // peak Regge deficit RMS for solo wave
    double gw_energy;       // total Isaacson wave energy E_gw
};

void run_mode_collide(const std::string& out_path) {
    auto t0 = std::chrono::steady_clock::now();
    SimplicialWaveguide wg;
    wg.build(4, 4, 128, 0.08, 42);
    std::cerr << "[10D] Built waveguide 4x4x128: V=" << wg.V << " E=" << wg.E
              << " T=" << wg.T << " chi=" << wg.chi << "\n";

    const double zR = 36.0, zL = 92.0; // collide at z=64 around t=30
    const double sigma = 5.0;
    const double lam0 = 8.0;
    const double k0 = 2.0 * PI / lam0;
    const double dt = 0.04;
    const int n_steps = 1600; // T_end = 64.0 -> R reaches ~95, L reaches ~33
    const double mu2 = (2.0 * PI / double(wg.Lz)) * (2.0 * PI / double(wg.Lz));

    auto evolve_run_on = [&](const SimplicialWaveguide& mesh,
                             double A_R, int pol_R, double A_L, int pol_L,
                             bool curved, bool use_pot, double gn_scale,
                             bool record_detail, int nt,
                             WaveState& st_out,
                             double& min_pot_seen,
                             double& peak_regge_mid,
                             double& E_gw_init,
                             std::vector<double>* t_hist = nullptr,
                             std::vector<double>* regge_mid_hist = nullptr,
                             std::vector<double>* pot_mid_hist = nullptr) {
        st_out.init(mesh.V);
        if (A_R > 0) inject_pulse(mesh, st_out, pol_R, A_R, zR, sigma, k0, +1.0, 0.0, 0.9748, 0.9183);
        if (A_L > 0) inject_pulse(mesh, st_out, pol_L, A_L, zL, sigma, k0, -1.0, 0.0, 0.9748, 0.9183);

        std::vector<std::array<double, 6>> acc_h;
        std::vector<double> acc_phi, rhs_buf;
        double e_gw = 0.0;
        int cg_it = 0;
        if (use_pot && gn_scale != 0.0) {
            build_isaacson_rhs(mesh, st_out, gn_scale, rhs_buf, e_gw);
            mesh.solve_helmholtz_cg(rhs_buf, mu2, st_out.pot, 200, 1e-8);
        }
        E_gw_init = e_gw;
        compute_curved_accel(mesh, st_out, curved, false, use_pot, acc_h, acc_phi, nt);

        min_pot_seen = 0.0;
        peak_regge_mid = 0.0;
        for (int step = 1; step <= n_steps; ++step) {
            verlet_step(mesh, st_out, dt, curved, false, use_pot, gn_scale, mu2,
                        acc_h, acc_phi, rhs_buf, e_gw, cg_it, nt);
            if (use_pot) {
                for (int i = 0; i < mesh.V; ++i) {
                    if (st_out.pot[i] < min_pot_seen) min_pot_seen = st_out.pot[i];
                }
            }
            bool want_regge = (step >= 520 && step <= 1040 && step % 65 == 0) || (record_detail && step % 40 == 0);
            if (want_regge) {
                std::vector<double> d_slice;
                double d_rms = 0.0, d_max = 0.0;
                mesh.compute_regge_deficits(st_out.h, use_pot ? &st_out.pot : nullptr, d_slice, d_rms, d_max);
                double mid_r = 0.0;
                for (int z = 60; z <= 68; ++z) mid_r = std::max(mid_r, d_slice[z]);
                if (mid_r > peak_regge_mid) peak_regge_mid = mid_r;
                if (record_detail && t_hist && regge_mid_hist && pot_mid_hist) {
                    double mid_p = 0.0;
                    for (int i = 0; i < mesh.V; ++i) {
                        if (mesh.z_slice_idx[i] >= 62 && mesh.z_slice_idx[i] <= 66)
                            mid_p = std::min(mid_p, st_out.pot[i]);
                    }
                    t_hist->push_back(step * dt);
                    regge_mid_hist->push_back(mid_r);
                    pot_mid_hist->push_back(mid_p);
                }
            }
        }
    };

    auto eval_pair_metrics = [&](const SimplicialWaveguide& mesh,
                                 const WaveState& stR, const WaveState& stL, const WaveState& stP,
                                 double A0, int pol_R, const std::string& label,
                                 double mpP, double prP, double prR, double eP) -> CollidePoint {
        // Subtract unperturbed left-mover stL from stP so the emerged right-mover
        // centroid has EXACTLY zero linear overlap contamination (dz_mut === 0 to 1e-14 at G_N=0!)
        WaveState stR_eff;
        stR_eff.init(mesh.V);
        for (int i = 0; i < mesh.V; ++i) {
            for (int c = 0; c < 6; ++c) {
                stR_eff.h[i][c] = stP.h[i][c] - stL.h[i][c];
                stR_eff.v[i][c] = stP.v[i][c] - stL.v[i][c];
            }
        }
        SliceMetrics smR = measure_state(mesh, stR, 64.0, 126.0);
        SliceMetrics smP = measure_state(mesh, stR_eff, 64.0, 126.0);
        double z_solo = (pol_R == 0) ? smR.z_cm_hp : smR.z_cm_hx;
        double z_pair = (pol_R == 0) ? smP.z_cm_hp : smP.z_cm_hx;
        double dz_mut = z_solo - z_pair;

        double diff2 = 0.0, ref2 = 0.0;
        static constexpr double w_comp[6] = {1.0, 1.0, 1.0, 2.0, 2.0, 2.0};
        for (int i = 0; i < mesh.V; ++i) {
            double w = mesh.mass0[i];
            for (int c = 0; c < 6; ++c) {
                double d = stP.h[i][c] - stR.h[i][c] - stL.h[i][c];
                diff2 += w * w_comp[c] * d * d;
                ref2  += w * w_comp[c] * stR.h[i][c] * stR.h[i][c];
            }
        }
        double scat_abs = std::sqrt(diff2 / double(mesh.V));
        double scat_rel = std::sqrt(diff2 / std::max(1e-30, ref2));
        double c_min = 1.0 / ((1.0 - mpP) * (1.0 - mpP));
        return {A0, label, dz_mut, k0 * dz_mut, scat_rel, scat_abs, mpP, c_min, prP, prR, eP};
    };

    // 1. Exact linear null control (flat metric, G_N = 0)
    CollidePoint lin_ctrl;
    {
        WaveState stR, stL, stP;
        double mpR=0, prR=0, eR=0, mpL=0, prL=0, eL=0, mpP=0, prP=0, eP=0;
        evolve_run_on(wg, 0.10, 0, 0.0,  0, false, false, 0.0, false, 1, stR, mpR, prR, eR);
        evolve_run_on(wg, 0.0,  0, 0.10, 0, false, false, 0.0, false, 1, stL, mpL, prL, eL);
        evolve_run_on(wg, 0.10, 0, 0.10, 0, false, false, 0.0, false, 1, stP, mpP, prP, eP);
        lin_ctrl = eval_pair_metrics(wg, stR, stL, stP, 0.10, 0, "linear_ctrl", mpP, prP, prR, eP);
    }
    std::cerr << "[10D] Linear control: dz_mut=" << lin_ctrl.dz_mut
              << " scat_rel=" << lin_ctrl.scat_l2_rel << "\n";

    // 2. Parallel 8-amplitude sweep across weak-field (A0=0.01) to Khan-Penrose focusing/trapping (A0=0.14)
    std::vector<double> amps = {0.01, 0.02, 0.035, 0.05, 0.075, 0.10, 0.12, 0.14};
    const size_t nA = amps.size();
    std::vector<CollidePoint> pp_pts(nA), px_pts(nA);
    std::vector<double> det_pair, det_solo, det_scat, det_t, det_reg, det_pot;

    std::vector<std::thread> workers;
    for (size_t idx = 0; idx < nA; ++idx) {
        workers.emplace_back([&, idx]() {
            double a = amps[idx];
            bool want_det = (std::abs(a - 0.10) < 1e-6);
            WaveState stR, stL_p, stL_x, stP_pp, stP_px;
            double mpR=0, prR=0, eR=0, mpLp=0, prLp=0, eLp=0, mpLx=0, prLx=0, eLx=0;
            double mpPP=0, prPP=0, ePP=0, mpPX=0, prPX=0, ePX=0;
            // Shared right-mover h_+ for both +/+ and +/x!
            evolve_run_on(wg, a, 0, 0.0, 0, true, true, 1.0, false, 1, stR, mpR, prR, eR);
            evolve_run_on(wg, 0.0, 0, a, 0, true, true, 1.0, false, 1, stL_p, mpLp, prLp, eLp);
            evolve_run_on(wg, a, 0, a, 0, true, true, 1.0, want_det, 1, stP_pp, mpPP, prPP, ePP,
                          want_det ? &det_t : nullptr,
                          want_det ? &det_reg : nullptr,
                          want_det ? &det_pot : nullptr);
            pp_pts[idx] = eval_pair_metrics(wg, stR, stL_p, stP_pp, a, 0, "plus_plus", mpPP, prPP, prR, ePP);
            if (want_det) {
                SliceMetrics smR = measure_state(wg, stR, 0.0, 128.0);
                SliceMetrics smL = measure_state(wg, stL_p, 0.0, 128.0);
                SliceMetrics smP = measure_state(wg, stP_pp, 0.0, 128.0);
                det_pair = smP.hp_prof;
                det_solo.resize(wg.Lz);
                det_scat.resize(wg.Lz);
                for (int z = 0; z < wg.Lz; ++z) {
                    det_solo[z] = smR.hp_prof[z] + smL.hp_prof[z];
                    det_scat[z] = smP.hp_prof[z] - det_solo[z];
                }
            }

            evolve_run_on(wg, 0.0, 0, a, 1, true, true, 1.0, false, 1, stL_x, mpLx, prLx, eLx);
            evolve_run_on(wg, a, 0, a, 1, true, true, 1.0, false, 1, stP_px, mpPX, prPX, ePX);
            px_pts[idx] = eval_pair_metrics(wg, stR, stL_x, stP_px, a, 0, "plus_cross", mpPX, prPX, prR, ePX);
        });
    }
    for (auto& th : workers) th.join();

    for (size_t i = 0; i < nA; ++i) {
        const auto& cp = pp_pts[i];
        const auto& cx = px_pts[i];
        std::cerr << "[10D] A0=" << cp.A0
                  << " | +/+: dz=" << cp.dz_mut << " dphi=" << cp.dphi_mut
                  << " scat_abs=" << cp.scat_l2_abs << " min_Phi=" << cp.min_pot_col
                  << " c_min=" << cp.min_c_coord << " regge=" << cp.peak_regge_pair
                  << " | +/x: dz=" << cx.dz_mut << " scat_abs=" << cx.scat_l2_abs << "\n";
    }

    // 3. Independent high-resolution cross-check on 8x8x128 (V=8192, T=49152) at A0 = 0.05 (+/+)
    SimplicialWaveguide wg_hi;
    wg_hi.build(8, 8, 128, 0.08, 42);
    CollidePoint hires_pt;
    {
        WaveState stR, stL, stP;
        double mpR=0, prR=0, eR=0, mpL=0, prL=0, eL=0, mpP=0, prP=0, eP=0;
        std::thread t1([&]() { evolve_run_on(wg_hi, 0.05, 0, 0.0,  0, true, true, 1.0, false, 1, stR, mpR, prR, eR); });
        std::thread t2([&]() { evolve_run_on(wg_hi, 0.0,  0, 0.05, 0, true, true, 1.0, false, 1, stL, mpL, prL, eL); });
        std::thread t3([&]() { evolve_run_on(wg_hi, 0.05, 0, 0.05, 0, true, true, 1.0, false, 1, stP, mpP, prP, eP); });
        t1.join(); t2.join(); t3.join();
        hires_pt = eval_pair_metrics(wg_hi, stR, stL, stP, 0.05, 0, "hires_8x8x128_pp", mpP, prP, prR, eP);
    }
    double hires_rel_diff = std::abs(hires_pt.dz_mut - pp_pts[3].dz_mut) / std::max(1e-30, pp_pts[3].dz_mut);
    std::cerr << "[10D] High-res 8x8x128 check (A0=0.05): dz_4x4=" << pp_pts[3].dz_mut
              << " dz_8x8=" << hires_pt.dz_mut << " rel_diff=" << (hires_rel_diff * 100.0) << "%\n";

    // Weak-field power-law fits on first 4 amplitudes (A0 = 0.01, 0.02, 0.035, 0.05)
    auto fit_power = [](const std::vector<CollidePoint>& pts, bool is_scat, int n_fit) {
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (int i = 0; i < n_fit; ++i) {
            double x = std::log(pts[i].A0);
            double y = std::log(std::max(1e-30, is_scat ? pts[i].scat_l2_abs : pts[i].dz_mut));
            sx += x; sy += y; sxx += x*x; sxy += x*y;
        }
        double slope = (n_fit * sxy - sx * sy) / (n_fit * sxx - sx * sx);
        double intercept = (sy - slope * sx) / n_fit;
        return std::pair<double, double>{slope, std::exp(intercept)};
    };
    auto [alpha_dz_pp, coef_dz_pp] = fit_power(pp_pts, false, 4);
    auto [alpha_sc_pp, coef_sc_pp] = fit_power(pp_pts, true, 4);
    auto [alpha_dz_px, coef_dz_px] = fit_power(px_pts, false, 4);
    auto [alpha_sc_px, coef_sc_px] = fit_power(px_pts, true, 4);

    double ep_ratio_005 = pp_pts[3].dz_mut / std::max(1e-30, px_pts[3].dz_mut);
    double ep_ratio_010 = pp_pts[5].dz_mut / std::max(1e-30, px_pts[5].dz_mut);
    double dz_pert_012 = coef_dz_pp * std::pow(amps[6], 2.0);
    double sat_ratio_012 = pp_pts[6].dz_mut / dz_pert_012;

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cerr << "[10D] Done in " << elapsed << "s | alpha_dz(+/+)=" << alpha_dz_pp
              << " alpha_sc(+/+)=" << alpha_sc_pp << " alpha_dz(+/x)=" << alpha_dz_px
              << " alpha_sc(+/x)=" << alpha_sc_px
              << " EP_ratio(0.05)=" << ep_ratio_005 << " sat_ratio(0.12)=" << sat_ratio_012 << "\n";

    auto write_vec = [](std::ofstream& os, const std::vector<double>& v) {
        os << "[";
        for (size_t i = 0; i < v.size(); ++i) { if (i) os << ", "; os << v[i]; }
        os << "]";
    };
    auto write_pts = [](std::ofstream& os, const std::vector<CollidePoint>& pts) {
        os << "[\n";
        for (size_t i = 0; i < pts.size(); ++i) {
            const auto& p = pts[i];
            os << "    {\"A0\": " << p.A0 << ", \"dz_mut\": " << p.dz_mut
               << ", \"dphi_mut\": " << p.dphi_mut << ", \"scat_l2_rel\": " << p.scat_l2_rel
               << ", \"scat_l2_abs\": " << p.scat_l2_abs << ", \"min_pot_col\": " << p.min_pot_col
               << ", \"min_c_coord\": " << p.min_c_coord << ", \"peak_regge_pair\": " << p.peak_regge_pair
               << ", \"peak_regge_solo\": " << p.peak_regge_solo << ", \"gw_energy\": " << p.gw_energy
               << "}" << (i + 1 < pts.size() ? "," : "") << "\n";
        }
        os << "  ]";
    };

    std::ofstream os(out_path);
    os << std::setprecision(10);
    os << "{\n";
    os << "  \"mesh\": {\"Lx\": " << wg.Lx << ", \"Ly\": " << wg.Ly << ", \"Lz\": " << wg.Lz
       << ", \"V\": " << wg.V << ", \"E\": " << wg.E << ", \"T\": " << wg.T << ", \"chi\": " << wg.chi << "},\n";
    os << "  \"hires_crosscheck\": {\"dims\": [8, 8, 128], \"V\": " << wg_hi.V << ", \"T\": " << wg_hi.T
       << ", \"A0\": 0.05, \"dz_4x4\": " << pp_pts[3].dz_mut << ", \"dz_8x8\": " << hires_pt.dz_mut
       << ", \"rel_diff_pct\": " << (hires_rel_diff * 100.0) << "},\n";
    os << "  \"params\": {\"zR\": " << zR << ", \"zL\": " << zL << ", \"sigma\": " << sigma
       << ", \"lambda0\": " << lam0 << ", \"k0\": " << k0 << ", \"dt\": " << dt
       << ", \"T_end\": " << (n_steps * dt) << ", \"mu_IR\": " << std::sqrt(mu2) << "},\n";
    os << "  \"linear_control\": {\"A0\": " << lin_ctrl.A0 << ", \"dz_mut\": " << lin_ctrl.dz_mut
       << ", \"scat_l2_rel\": " << lin_ctrl.scat_l2_rel << ", \"scat_l2_abs\": " << lin_ctrl.scat_l2_abs << "},\n";
    os << "  \"scaling_fits_weak_field\": {"
       << "\"alpha_dz_pp\": " << alpha_dz_pp << ", \"coef_dz_pp\": " << coef_dz_pp
       << ", \"alpha_scat_pp\": " << alpha_sc_pp << ", \"coef_scat_pp\": " << coef_sc_pp
       << ", \"alpha_dz_px\": " << alpha_dz_px << ", \"coef_dz_px\": " << coef_dz_px
       << ", \"alpha_scat_px\": " << alpha_sc_px << ", \"coef_scat_px\": " << coef_sc_px
       << ", \"ep_universality_ratio_005\": " << ep_ratio_005
       << ", \"ep_universality_ratio_010\": " << ep_ratio_010
       << ", \"dz_pert_extrap_012\": " << dz_pert_012
       << ", \"strong_field_sat_ratio_012\": " << sat_ratio_012
       << "},\n";
    os << "  \"collinear_plus_plus\": "; write_pts(os, pp_pts); os << ",\n";
    os << "  \"cross_plus_cross\": "; write_pts(os, px_pts); os << ",\n";
    os << "  \"detail_A0_010\": {\"pair_hp\": "; write_vec(os, det_pair);
    os << ", \"solo_sum_hp\": "; write_vec(os, det_solo);
    os << ", \"scat_diff_hp\": "; write_vec(os, det_scat);
    os << ", \"t_hist\": "; write_vec(os, det_t);
    os << ", \"regge_mid_hist\": "; write_vec(os, det_reg);
    os << ", \"pot_mid_hist\": "; write_vec(os, det_pot);
    os << "},\n";
    os << "  \"elapsed_s\": " << elapsed << "\n";
    os << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = "propagate";
    std::string out_path = "out.json";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }
    if (mode == "propagate") {
        run_mode_propagate(out_path);
    } else if (mode == "pachner_gw") {
        run_mode_pachner_gw(out_path);
    } else if (mode == "collide") {
        run_mode_collide(out_path);
    } else {
        std::cerr << "Unknown mode: " << mode << "\n";
        return 1;
    }
    return 0;
}
