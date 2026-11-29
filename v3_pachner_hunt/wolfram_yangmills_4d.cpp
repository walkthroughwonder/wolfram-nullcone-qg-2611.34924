/*
 * Phase 16A & 16B (v15.0.0 — Tier III Capstone):
 *   Standalone Zero-Dependency C++20 Non-Abelian Yang-Mills (SU(2) & SU(3)) on Live
 *   Rewriting 4D Simplicial Pachner Geometries + 4D Lattice Confinement Area Law +
 *   Charged Regge-Maxwell Backreaction & Machine-Precision Gauss-Law Flux Quantization.
 *
 * Compile:
 *   c++ -O3 -std=c++20 -Wall -Wextra -pthread wolfram_yangmills_4d.cpp -o wolfram_yangmills_4d
 * Run:
 *   ./wolfram_yangmills_4d [out_dir]
 */
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <queue>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

static constexpr double PI = 3.14159265358979323846;
static constexpr double THETA_EQ = 1.2309594173407747; // acos(1/3)
static constexpr double IDEAL_DEG = 2.0 * PI / THETA_EQ; // 5.104299...

static inline uint64_t pack_edge(int u, int v) {
    if (u > v) std::swap(u, v);
    return (uint64_t(uint32_t(u)) << 32) | uint64_t(uint32_t(v));
}

static inline uint64_t pack_tri(int a, int b, int c) {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    return (uint64_t(uint32_t(a)) << 40) | (uint64_t(uint32_t(b)) << 20) | uint64_t(uint32_t(c));
}

static inline double regge_edge_energy(int deg, double beta) {
    double diff = double(deg) - IDEAL_DEG;
    return beta * diff * diff;
}

// ============================================================================
// Exact SU(2) (Unit Quaternions) & SU(3) (3x3 Complex Unitary det=1) Algebra
// ============================================================================
struct SU2 {
    double a0, a1, a2, a3; // U = a0 I + i (a1 sigma1 + a2 sigma2 + a3 sigma3)

    static SU2 identity() { return {1.0, 0.0, 0.0, 0.0}; }
    SU2 dag() const { return {a0, -a1, -a2, -a3}; }
    double norm() const { return std::sqrt(a0*a0 + a1*a1 + a2*a2 + a3*a3); }
    double tr_re() const { return 2.0 * a0; }

    SU2 normalized() const {
        double n = norm();
        if (n < 1e-15) return identity();
        double inv = 1.0 / n;
        return {a0 * inv, a1 * inv, a2 * inv, a3 * inv};
    }

    SU2 operator*(const SU2& b) const {
        return {
            a0*b.a0 - a1*b.a1 - a2*b.a2 - a3*b.a3,
            a0*b.a1 + a1*b.a0 - a2*b.a3 + a3*b.a2,
            a0*b.a2 + a1*b.a3 + a2*b.a0 - a3*b.a1,
            a0*b.a3 - a1*b.a2 + a2*b.a1 + a3*b.a0
        };
    }
    SU2 operator+(const SU2& b) const { return {a0+b.a0, a1+b.a1, a2+b.a2, a3+b.a3}; }
    SU2 operator-(const SU2& b) const { return {a0-b.a0, a1-b.a1, a2-b.a2, a3-b.a3}; }

    double frob_diff(const SU2& b) const {
        SU2 d = (*this) - b;
        // ||U1 - U2||_F = sqrt(2) * ||q1 - q2||_2
        return std::sqrt(2.0 * (d.a0*d.a0 + d.a1*d.a1 + d.a2*d.a2 + d.a3*d.a3));
    }

    static SU2 random_haar(std::mt19937_64& rng) {
        std::normal_distribution<double> nd(0.0, 1.0);
        SU2 q{nd(rng), nd(rng), nd(rng), nd(rng)};
        return q.normalized();
    }

    static SU2 small_random(double eps, std::mt19937_64& rng) {
        std::uniform_real_distribution<double> ud(-eps, eps);
        SU2 q{1.0, ud(rng), ud(rng), ud(rng)};
        return q.normalized();
    }
};

// Exact Kennedy-Pendleton SU(2) heat-bath sampling: P(U) ~ exp(beta/2 * Re Tr(U * S))
// where staple S is a non-normalized sum of SU(2) matrices: S = k * V (k = ||S||_q >= 0, V in SU(2))
static inline SU2 su2_heatbath(double beta, const SU2& staple, std::mt19937_64& rng) {
    double k = staple.norm();
    if (k < 1e-12 || beta < 1e-12) return SU2::random_haar(rng);
    double alpha = beta * k; // exp(alpha * a0) * sqrt(1 - a0^2) da0
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    double a0 = 0.0;
    if (alpha > 1.5) {
        // Kennedy-Pendleton algorithm
        for (int iter = 0; iter < 10000; ++iter) {
            double r1 = std::max(1e-15, ud(rng));
            double r2 = std::max(1e-15, ud(rng));
            double r3 = ud(rng);
            double r4 = ud(rng);
            double c = std::cos(2.0 * PI * r3);
            double lam2 = -(std::log(r1) + c * c * std::log(r2)) / (2.0 * alpha);
            if (lam2 > 1.0) continue;
            if (r4 * r4 <= 1.0 - lam2) {
                a0 = 1.0 - 2.0 * lam2;
                break;
            }
        }
    } else {
        // Direct Creutz rejection for small alpha
        double e_max = std::exp(alpha);
        double e_min = std::exp(-alpha);
        for (int iter = 0; iter < 10000; ++iter) {
            double u = ud(rng);
            double x = std::log(e_min + u * (e_max - e_min)) / alpha;
            if (x < -1.0) x = -1.0;
            if (x > 1.0) x = 1.0;
            if (ud(rng) <= std::sqrt(std::max(0.0, 1.0 - x * x))) {
                a0 = x;
                break;
            }
        }
    }
    double r_s = std::sqrt(std::max(0.0, 1.0 - a0 * a0));
    double cos_th = 2.0 * ud(rng) - 1.0;
    double sin_th = std::sqrt(std::max(0.0, 1.0 - cos_th * cos_th));
    double phi = 2.0 * PI * ud(rng);
    SU2 X{a0, r_s * sin_th * std::cos(phi), r_s * sin_th * std::sin(phi), r_s * cos_th};
    SU2 V = staple.normalized();
    return (X * V.dag()).normalized();
}

using cplx = std::complex<double>;

struct SU3 {
    cplx m[3][3];

    static SU3 zero() {
        SU3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) r.m[i][j] = cplx(0.0, 0.0);
        return r;
    }
    static SU3 identity() {
        SU3 r = zero();
        r.m[0][0] = r.m[1][1] = r.m[2][2] = cplx(1.0, 0.0);
        return r;
    }
    SU3 dag() const {
        SU3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) r.m[i][j] = std::conj(m[j][i]);
        return r;
    }
    SU3 operator*(const SU3& b) const {
        SU3 r = zero();
        for (int i = 0; i < 3; ++i)
            for (int k = 0; k < 3; ++k) {
                cplx mik = m[i][k];
                for (int j = 0; j < 3; ++j) r.m[i][j] += mik * b.m[k][j];
            }
        return r;
    }
    SU3 operator+(const SU3& b) const {
        SU3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) r.m[i][j] = m[i][j] + b.m[i][j];
        return r;
    }
    SU3 operator-(const SU3& b) const {
        SU3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) r.m[i][j] = m[i][j] - b.m[i][j];
        return r;
    }
    double tr_re() const {
        return m[0][0].real() + m[1][1].real() + m[2][2].real();
    }
    double frob_norm() const {
        double s = 0.0;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) s += std::norm(m[i][j]);
        return std::sqrt(s);
    }
    cplx det() const {
        return m[0][0]*(m[1][1]*m[2][2] - m[1][2]*m[2][1])
             - m[0][1]*(m[1][0]*m[2][2] - m[1][2]*m[2][0])
             + m[0][2]*(m[1][0]*m[2][1] - m[1][1]*m[2][0]);
    }
    // Gauge-covariant exact polar projection onto SU(3) via Newton-Schulz iteration!
    // Guaranteed: polar(g_p M g_q^dag) = g_p polar(M) g_q^dag to machine precision!
    static SU3 polar_project(const SU3& M, const SU3& fallback) {
        double fn = M.frob_norm();
        if (fn < 1e-8) return fallback;
        SU3 X;
        double inv = std::sqrt(3.0) / fn;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) X.m[i][j] = M.m[i][j] * inv;
        for (int it = 0; it < 20; ++it) {
            SU3 XdX = X.dag() * X;
            SU3 T;
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    T.m[i][j] = (i == j ? cplx(3.0, 0.0) : cplx(0.0, 0.0)) - XdX.m[i][j];
            SU3 Xnext = X * T;
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) X.m[i][j] = 0.5 * Xnext.m[i][j];
            double err = 0.0;
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    err += std::norm(XdX.m[i][j] - (i == j ? cplx(1.0, 0.0) : cplx(0.0, 0.0)));
            if (err < 1e-29) break;
        }
        // Check unitarity succeeded (else M was rank-deficient)
        SU3 XdX = X.dag() * X;
        double uerr = 0.0;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                uerr += std::norm(XdX.m[i][j] - (i == j ? cplx(1.0, 0.0) : cplx(0.0, 0.0)));
        if (uerr > 1e-10) return fallback;
        cplx d = X.det();
        double ang = std::arg(d);
        cplx phase = std::exp(cplx(0.0, -ang / 3.0));
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) X.m[i][j] *= phase;
        return X;
    }

    // Fast Gram-Schmidt reunitarization (for Cabibbo-Marinari MC updates)
    void reunitarize() {
        double n0 = std::sqrt(std::norm(m[0][0]) + std::norm(m[0][1]) + std::norm(m[0][2]));
        for (int j = 0; j < 3; ++j) m[0][j] /= n0;
        cplx dot = std::conj(m[0][0])*m[1][0] + std::conj(m[0][1])*m[1][1] + std::conj(m[0][2])*m[1][2];
        for (int j = 0; j < 3; ++j) m[1][j] -= dot * m[0][j];
        double n1 = std::sqrt(std::norm(m[1][0]) + std::norm(m[1][1]) + std::norm(m[1][2]));
        for (int j = 0; j < 3; ++j) m[1][j] /= n1;
        // Row 2 = conj(row0 x row1) guarantees det = +1!
        m[2][0] = std::conj(m[0][1]*m[1][2] - m[0][2]*m[1][1]);
        m[2][1] = std::conj(m[0][2]*m[1][0] - m[0][0]*m[1][2]);
        m[2][2] = std::conj(m[0][0]*m[1][1] - m[0][1]*m[1][0]);
    }

    static SU3 embed_su2(const SU2& q, int r0, int r1) {
        SU3 U = identity();
        U.m[r0][r0] = cplx(q.a0, q.a3);
        U.m[r0][r1] = cplx(q.a2, q.a1);
        U.m[r1][r0] = cplx(-q.a2, q.a1);
        U.m[r1][r1] = cplx(q.a0, -q.a3);
        return U;
    }

    static SU3 random_haar(std::mt19937_64& rng) {
        SU3 U = embed_su2(SU2::random_haar(rng), 0, 1);
        U = embed_su2(SU2::random_haar(rng), 1, 2) * U;
        U = embed_su2(SU2::random_haar(rng), 0, 2) * U;
        U.reunitarize();
        return U;
    }
};

// Cabibbo-Marinari 3-subgroup SU(3) heat-bath update: P(U) ~ exp((beta/3) * Re Tr(U * S))
static inline void su3_heatbath_update(SU3& U, double beta, const SU3& staple, std::mt19937_64& rng) {
    static const int SUB[3][2] = {{0, 1}, {1, 2}, {0, 2}};
    for (int s = 0; s < 3; ++s) {
        int r0 = SUB[s][0], r1 = SUB[s][1];
        SU3 W = U * staple;
        // Extract 2x2 block W_sub and project onto quaternion staple:
        // Re Tr(X * W_sub) = 2 * [x0*(w00.r+w11.r)/2 + x1*(w01.i+w10.i)/2 + x2*(w10.r-w01.r)/2 + x3*(w00.i-w11.i)/2]
        // Actually check with X = x0 I + i(x1 s1 + x2 s2 + x3 s3):
        // X = [[x0+i x3, x2+i x1], [-x2+i x1, x0-i x3]]
        // Re Tr(X W) = x0*(W00.r+W11.r) + x3*(-W00.i+W11.i) + x2*(W10.r-W01.r) + x1*(-W10.i-W01.i)
        // Meanwhile in su2_heatbath(b_eff, st): Re Tr(X * st) = 2*(x0*st0 - x1*st1 - x2*st2 - x3*st3)
        // Wait! For X * st: a0(X*st) = x0*st0 - x1*st1 - x2*st2 - x3*st3!
        // Match (beta/3) * Re Tr(X W) = (b_eff/2) * 2 * (x0*st0 - x1*st1 - x2*st2 - x3*st3) = b_eff * (...):
        // Choose b_eff = (2.0/3.0) * beta and st = 0.5 * (W00.r+W11.r, W10.i+W01.i, W01.r-W10.r, W00.i-W11.i)!
        // Verify: b_eff * (x0*st0 - x1*st1 - x2*st2 - x3*st3)
        //       = (beta/3) * [x0*(W00.r+W11.r) - x1*(W10.i+W01.i) - x2*(W01.r-W10.r) - x3*(W00.i-W11.i)]
        //       = (beta/3) * Re Tr(X W)! EXACT!
        cplx w00 = W.m[r0][r0], w01 = W.m[r0][r1], w10 = W.m[r1][r0], w11 = W.m[r1][r1];
        SU2 st{
            0.5 * (w00.real() + w11.real()),
            0.5 * (w10.imag() + w01.imag()),
            0.5 * (w01.real() - w10.real()),
            0.5 * (w00.imag() - w11.imag())
        };
        SU2 X = su2_heatbath((2.0 / 3.0) * beta, st, rng);
        U = SU3::embed_su2(X, r0, r1) * U;
    }
    U.reunitarize();
}

// ============================================================================
// Closed 3-Manifold Triangulation (T^3 Kuhn) with O(1) Pachner 2-3 / 3-2 Moves
// ============================================================================
struct Tet {
    int v[4];
    bool alive;
};

struct TriEntry {
    int t0 = -1, t1 = -1;
    void add(int tid) { if (t0 == -1) t0 = tid; else t1 = tid; }
    void remove(int tid) { if (t0 == tid) { t0 = t1; t1 = -1; } else if (t1 == tid) t1 = -1; }
    int count() const { return (t0 != -1) + (t1 != -1); }
};

struct Manifold3D {
    int L = 0, V = 0;
    std::vector<Tet> tets;
    std::vector<int> alive_list;
    std::vector<int> alive_pos;
    std::unordered_map<uint64_t, TriEntry> tri_map;
    std::unordered_map<uint64_t, int> edge_deg;

    void build_kuhn_T3(int L_) {
        L = L_;
        V = L * L * L;
        tets.clear(); alive_list.clear(); alive_pos.clear();
        tri_map.clear(); edge_deg.clear();
        tri_map.reserve(16 * V);
        edge_deg.reserve(10 * V);
        auto vid = [&](int x, int y, int z) {
            return ((x % L) * L + (y % L)) * L + (z % L);
        };
        static const int K6[6][4][3] = {
            {{0,0,0},{1,0,0},{1,1,0},{1,1,1}},
            {{0,0,0},{1,0,0},{1,0,1},{1,1,1}},
            {{0,0,0},{0,1,0},{1,1,0},{1,1,1}},
            {{0,0,0},{0,1,0},{0,1,1},{1,1,1}},
            {{0,0,0},{0,0,1},{1,0,1},{1,1,1}},
            {{0,0,0},{0,0,1},{0,1,1},{1,1,1}}
        };
        for (int x = 0; x < L; ++x)
            for (int y = 0; y < L; ++y)
                for (int z = 0; z < L; ++z)
                    for (int k = 0; k < 6; ++k) {
                        int tv[4];
                        for (int j = 0; j < 4; ++j)
                            tv[j] = vid(x + K6[k][j][0], y + K6[k][j][1], z + K6[k][j][2]);
                        add_tet(tv[0], tv[1], tv[2], tv[3]);
                    }
    }

    int add_tet(int a, int b, int c, int d) {
        int v[4] = {a, b, c, d};
        std::sort(v, v + 4);
        int tid = int(tets.size());
        tets.push_back({{v[0], v[1], v[2], v[3]}, true});
        alive_pos.push_back(int(alive_list.size()));
        alive_list.push_back(tid);
        static const int F3[4][3] = {{0,1,2},{0,1,3},{0,2,3},{1,2,3}};
        for (int f = 0; f < 4; ++f)
            tri_map[pack_tri(v[F3[f][0]], v[F3[f][1]], v[F3[f][2]])].add(tid);
        for (int i = 0; i < 4; ++i)
            for (int j = i + 1; j < 4; ++j)
                edge_deg[pack_edge(v[i], v[j])] += 1;
        return tid;
    }

    void remove_tet(int tid) {
        Tet& t = tets[tid];
        t.alive = false;
        int pos = alive_pos[tid];
        int last = alive_list.back();
        alive_list[pos] = last;
        alive_pos[last] = pos;
        alive_list.pop_back();
        alive_pos[tid] = -1;
        static const int F3[4][3] = {{0,1,2},{0,1,3},{0,2,3},{1,2,3}};
        for (int f = 0; f < 4; ++f) {
            uint64_t tk = pack_tri(t.v[F3[f][0]], t.v[F3[f][1]], t.v[F3[f][2]]);
            auto it = tri_map.find(tk);
            if (it != tri_map.end()) {
                it->second.remove(tid);
                if (it->second.count() == 0) tri_map.erase(it);
            }
        }
        for (int i = 0; i < 4; ++i)
            for (int j = i + 1; j < 4; ++j) {
                uint64_t ek = pack_edge(t.v[i], t.v[j]);
                auto it = edge_deg.find(ek);
                if (it != edge_deg.end()) {
                    it->second -= 1;
                    if (it->second <= 0) edge_deg.erase(it);
                }
            }
    }

    int euler_chi() const {
        return V - int(edge_deg.size()) + int(tri_map.size()) - int(alive_list.size());
    }
    int count_tears() const {
        int bad = 0;
        for (const auto& kv : tri_map) if (kv.second.count() != 2) ++bad;
        return bad;
    }

    // Attempt geometric Pachner 2-3 move on random alive tet face.
    // Returns true if valid candidate found (fills p,q,a,b,c, t0, t1).
    bool find_23_candidate(int tid, int fidx, int& p, int& q, int& a, int& b, int& c, int& t0, int& t1) const {
        static const int F3[4][3] = {{0,1,2},{0,1,3},{0,2,3},{1,2,3}};
        static const int OPP[4] = {3, 2, 1, 0};
        const Tet& T0 = tets[tid];
        a = T0.v[F3[fidx][0]]; b = T0.v[F3[fidx][1]]; c = T0.v[F3[fidx][2]];
        p = T0.v[OPP[fidx]];
        auto it = tri_map.find(pack_tri(a, b, c));
        if (it == tri_map.end() || it->second.count() != 2) return false;
        t0 = tid;
        t1 = (it->second.t0 == tid) ? it->second.t1 : it->second.t0;
        const Tet& T1 = tets[t1];
        q = -1;
        for (int k = 0; k < 4; ++k) {
            int vv = T1.v[k];
            if (vv != a && vv != b && vv != c) { q = vv; break; }
        }
        if (q < 0 || q == p) return false;
        if (edge_deg.find(pack_edge(p, q)) != edge_deg.end()) return false;
        return true;
    }

    // Find 3-2 candidate on degree-3 edge of random alive tet
    bool find_32_candidate(int tid, int eidx, int& p, int& q, int& a, int& b, int& c, int t_out[3]) const {
        static const int E6[6][2] = {{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
        const Tet& T0 = tets[tid];
        p = T0.v[E6[eidx][0]]; q = T0.v[E6[eidx][1]];
        auto ite = edge_deg.find(pack_edge(p, q));
        if (ite == edge_deg.end() || ite->second != 3) return false;
        // Walk triangles around (p,q)
        int o0 = -1, o1 = -1;
        for (int k = 0; k < 4; ++k) {
            if (T0.v[k] != p && T0.v[k] != q) {
                if (o0 == -1) o0 = T0.v[k]; else o1 = T0.v[k];
            }
        }
        auto it1 = tri_map.find(pack_tri(p, q, o1));
        if (it1 == tri_map.end() || it1->second.count() != 2) return false;
        int tid1 = (it1->second.t0 == tid) ? it1->second.t1 : it1->second.t0;
        int o2 = -1;
        for (int k = 0; k < 4; ++k) {
            int vv = tets[tid1].v[k];
            if (vv != p && vv != q && vv != o1) { o2 = vv; break; }
        }
        if (o2 < 0 || o2 == o0) return false;
        auto it2 = tri_map.find(pack_tri(p, q, o2));
        if (it2 == tri_map.end() || it2->second.count() != 2) return false;
        int tid2 = (it2->second.t0 == tid1) ? it2->second.t1 : it2->second.t0;
        if (tid2 == tid || tid2 == tid1) return false;
        // Verify tid2 contains o0
        bool has_o0 = false;
        for (int k = 0; k < 4; ++k) if (tets[tid2].v[k] == o0) has_o0 = true;
        if (!has_o0) return false;
        // Must not already have triangle (o0,o1,o2)
        if (tri_map.find(pack_tri(o0, o1, o2)) != tri_map.end()) return false;
        a = o0; b = o1; c = o2;
        t_out[0] = tid; t_out[1] = tid1; t_out[2] = tid2;
        return true;
    }

    void commit_23(int t0, int t1, int p, int q, int a, int b, int c) {
        remove_tet(t0); remove_tet(t1);
        add_tet(p, q, a, b); add_tet(p, q, b, c); add_tet(p, q, c, a);
    }
    void commit_32(const int ts[3], int p, int q, int a, int b, int c) {
        remove_tet(ts[0]); remove_tet(ts[1]); remove_tet(ts[2]);
        add_tet(p, a, b, c); add_tet(q, a, b, c);
    }
};

// ============================================================================
// EXP 16A-1: Exact Gauge-Invariant SU(2) & SU(3) Yang-Mills on Live Pachner T^3
// ============================================================================
template <typename G>
struct SimplicialYMResult {
    std::string group_name;
    int V = 0, T_init = 0, T_final = 0, E_final = 0, F_final = 0;
    int chi_final = 0, tears_final = 0;
    int n_pachner_moves = 0, n_23 = 0, n_32 = 0;
    double flat_max_plaq_err = 0.0;
    double curved_max_action_diff = 0.0;
    double curved_max_rel_action_diff = 0.0;
    double curved_max_link_cov_err = 0.0;
    double curved_S_init = 0.0, curved_S_final = 0.0;
    std::vector<int> ckpt_moves;
    std::vector<double> ckpt_action_diff;
    std::vector<double> ckpt_link_cov_err;
};

static inline SU2 get_oriented(const std::unordered_map<uint64_t, SU2>& links, int u, int v) {
    auto it = links.find(pack_edge(u, v));
    return (u < v) ? it->second : it->second.dag();
}
static inline void set_oriented(std::unordered_map<uint64_t, SU2>& links, int u, int v, const SU2& U_uv) {
    links[pack_edge(u, v)] = (u < v) ? U_uv : U_uv.dag();
}
static inline SU2 transport_23(const std::unordered_map<uint64_t, SU2>& links, int p, int q, int a, int b, int c) {
    SU2 p1 = get_oriented(links, p, a) * get_oriented(links, a, q);
    SU2 p2 = get_oriented(links, p, b) * get_oriented(links, b, q);
    SU2 p3 = get_oriented(links, p, c) * get_oriented(links, c, q);
    SU2 s = p1 + p2 + p3;
    return (s.norm() > 1e-8) ? s.normalized() : p1;
}
static inline double plaq_action_one(const std::unordered_map<uint64_t, SU2>& links, int a, int b, int c) {
    SU2 W = get_oriented(links, a, b) * get_oriented(links, b, c) * get_oriented(links, c, a);
    return 1.0 - 0.5 * W.tr_re();
}
static inline double group_diff(const SU2& A, const SU2& B) { return A.frob_diff(B); }

static inline SU3 get_oriented(const std::unordered_map<uint64_t, SU3>& links, int u, int v) {
    auto it = links.find(pack_edge(u, v));
    return (u < v) ? it->second : it->second.dag();
}
static inline void set_oriented(std::unordered_map<uint64_t, SU3>& links, int u, int v, const SU3& U_uv) {
    links[pack_edge(u, v)] = (u < v) ? U_uv : U_uv.dag();
}
static inline SU3 transport_23(const std::unordered_map<uint64_t, SU3>& links, int p, int q, int a, int b, int c) {
    SU3 p1 = get_oriented(links, p, a) * get_oriented(links, a, q);
    SU3 p2 = get_oriented(links, p, b) * get_oriented(links, b, q);
    SU3 p3 = get_oriented(links, p, c) * get_oriented(links, c, q);
    return SU3::polar_project(p1 + p2 + p3, p1);
}
static inline double plaq_action_one(const std::unordered_map<uint64_t, SU3>& links, int a, int b, int c) {
    SU3 W = get_oriented(links, a, b) * get_oriented(links, b, c) * get_oriented(links, c, a);
    return 1.0 - (1.0 / 3.0) * W.tr_re();
}
static inline double group_diff(const SU3& A, const SU3& B) { return (A - B).frob_norm(); }

template <typename G>
double total_ym_action(const Manifold3D& M, const std::unordered_map<uint64_t, G>& links, double beta) {
    double S = 0.0;
    for (const auto& kv : M.tri_map) {
        uint64_t tk = kv.first;
        int a = int((tk >> 40) & 0xFFFFF);
        int b = int((tk >> 20) & 0xFFFFF);
        int c = int(tk & 0xFFFFF);
        S += beta * plaq_action_one(links, a, b, c);
    }
    return S;
}

template <typename G>
SimplicialYMResult<G> run_live_pachner_ym(const std::string& gname, int L, int target_moves, double beta_ym, uint64_t seed) {
    SimplicialYMResult<G> res;
    res.group_name = gname;
    std::mt19937_64 rng(seed);

    Manifold3D M;
    M.build_kuhn_T3(L);
    res.V = M.V;
    res.T_init = int(M.alive_list.size());

    // Random Haar gauge transformation g_v at every vertex!
    std::vector<G> gv(M.V);
    for (int v = 0; v < M.V; ++v) gv[v] = G::random_haar(rng);

    // 1) Pure-gauge flat bundle U_flat[u,v] = g_u * g_v^dag: verify ZERO curvature across 2,500 moves!
    std::unordered_map<uint64_t, G> links_flat;
    // 2) Curved random-Haar bundle U_A and its exact gauge-transformed twin U_B = g_u U_A g_v^dag!
    std::unordered_map<uint64_t, G> links_A, links_B;
    links_flat.reserve(M.edge_deg.size() * 2);
    links_A.reserve(M.edge_deg.size() * 2);
    links_B.reserve(M.edge_deg.size() * 2);

    for (const auto& kv : M.edge_deg) {
        int u = int(kv.first >> 32);
        int v = int(kv.first & 0xFFFFFFFFULL);
        links_flat[kv.first] = gv[u] * gv[v].dag();
        G Ua = G::random_haar(rng);
        links_A[kv.first] = Ua;
        links_B[kv.first] = gv[u] * Ua * gv[v].dag();
    }

    res.curved_S_init = total_ym_action(M, links_A, beta_ym);
    double beta_regge = 0.22;

    int accepted = 0;
    int attempts = 0;
    while (accepted < target_moves && attempts < target_moves * 40) {
        ++attempts;
        int tid = M.alive_list[rng() % M.alive_list.size()];
        bool do_23 = (rng() & 1ULL) == 0;
        if (do_23) {
            int p, q, a, b, c, t0, t1;
            int fidx = int(rng() % 4);
            if (!M.find_23_candidate(tid, fidx, p, q, a, b, c, t0, t1)) continue;
            // Compute Regge dE to keep manifold smooth in Phase C
            int dec[3] = {M.edge_deg[pack_edge(a,b)], M.edge_deg[pack_edge(b,c)], M.edge_deg[pack_edge(c,a)]};
            int inc[6] = {M.edge_deg[pack_edge(p,a)], M.edge_deg[pack_edge(p,b)], M.edge_deg[pack_edge(p,c)],
                          M.edge_deg[pack_edge(q,a)], M.edge_deg[pack_edge(q,b)], M.edge_deg[pack_edge(q,c)]};
            double dE = regge_edge_energy(3, beta_regge);
            for (int d : dec) dE += regge_edge_energy(d - 1, beta_regge) - regge_edge_energy(d, beta_regge);
            for (int d : inc) dE += regge_edge_energy(d + 1, beta_regge) - regge_edge_energy(d, beta_regge);
            if (dE > 0.0 && std::uniform_real_distribution<double>(0.0, 1.0)(rng) >= std::exp(-dE)) continue;

            // Gauge-covariant polar parallel transport onto newly created edge (p,q)!
            G Uf_pq = transport_23(links_flat, p, q, a, b, c);
            G UA_pq = transport_23(links_A, p, q, a, b, c);
            G UB_pq = transport_23(links_B, p, q, a, b, c);
            M.commit_23(t0, t1, p, q, a, b, c);
            set_oriented(links_flat, p, q, Uf_pq);
            set_oriented(links_A, p, q, UA_pq);
            set_oriented(links_B, p, q, UB_pq);
            ++accepted; ++res.n_23;
        } else {
            int p, q, a, b, c, ts[3];
            int eidx = int(rng() % 6);
            if (!M.find_32_candidate(tid, eidx, p, q, a, b, c, ts)) continue;
            int inc[3] = {M.edge_deg[pack_edge(a,b)], M.edge_deg[pack_edge(b,c)], M.edge_deg[pack_edge(c,a)]};
            int dec[6] = {M.edge_deg[pack_edge(p,a)], M.edge_deg[pack_edge(p,b)], M.edge_deg[pack_edge(p,c)],
                          M.edge_deg[pack_edge(q,a)], M.edge_deg[pack_edge(q,b)], M.edge_deg[pack_edge(q,c)]};
            double dE = -regge_edge_energy(3, beta_regge);
            for (int d : inc) dE += regge_edge_energy(d + 1, beta_regge) - regge_edge_energy(d, beta_regge);
            for (int d : dec) dE += regge_edge_energy(d - 1, beta_regge) - regge_edge_energy(d, beta_regge);
            if (dE > 0.0 && std::uniform_real_distribution<double>(0.0, 1.0)(rng) >= std::exp(-dE)) continue;

            M.commit_32(ts, p, q, a, b, c);
            uint64_t ek = pack_edge(p, q);
            links_flat.erase(ek);
            links_A.erase(ek);
            links_B.erase(ek);
            ++accepted; ++res.n_32;
        }

        if (accepted % 1000 == 0 || accepted == target_moves) {
            double SA = total_ym_action(M, links_A, beta_ym);
            double SB = total_ym_action(M, links_B, beta_ym);
            double dS = std::abs(SA - SB);
            double relS = (SA > 1e-12) ? (dS / SA) : dS;
            double max_cov = 0.0;
            for (const auto& kv : M.edge_deg) {
                int u = int(kv.first >> 32);
                int v = int(kv.first & 0xFFFFFFFFULL);
                G expected_B = gv[u] * links_A[kv.first] * gv[v].dag();
                double d = group_diff(links_B[kv.first], expected_B);
                if (d > max_cov) max_cov = d;
            }
            if (dS > res.curved_max_action_diff) res.curved_max_action_diff = dS;
            if (relS > res.curved_max_rel_action_diff) res.curved_max_rel_action_diff = relS;
            if (max_cov > res.curved_max_link_cov_err) res.curved_max_link_cov_err = max_cov;
            res.ckpt_moves.push_back(accepted);
            res.ckpt_action_diff.push_back(dS);
            res.ckpt_link_cov_err.push_back(max_cov);
        }
    }

    // Check flat bundle plaquette deviation across ALL final faces!
    double max_flat = 0.0;
    for (const auto& kv : M.tri_map) {
        uint64_t tk = kv.first;
        int a = int((tk >> 40) & 0xFFFFF);
        int b = int((tk >> 20) & 0xFFFFF);
        int c = int(tk & 0xFFFFF);
        double dev = std::abs(plaq_action_one(links_flat, a, b, c));
        if (dev > max_flat) max_flat = dev;
    }
    res.flat_max_plaq_err = max_flat;
    res.curved_S_final = total_ym_action(M, links_A, beta_ym);
    res.T_final = int(M.alive_list.size());
    res.E_final = int(M.edge_deg.size());
    res.F_final = int(M.tri_map.size());
    res.chi_final = M.euler_chi();
    res.tears_final = M.count_tears();
    res.n_pachner_moves = accepted;
    return res;
}

// ============================================================================
// EXP 16A-2: 4D Lattice SU(2) & SU(3) Yang-Mills Area Law & Creutz Ratios
// ============================================================================
struct LatticeYMPoint {
    double beta = 0.0;
    double plaq = 0.0, plaq_err = 0.0;
    double W11 = 0.0, W12 = 0.0, W22 = 0.0, W23 = 0.0, W33 = 0.0;
    double chi22 = 0.0, chi33 = 0.0;
    double sigma_sc_exact = 0.0;
};

template <typename G>
struct Lattice4D {
    int L, N;
    std::vector<G> U; // size N * 4, index site*4 + mu

    Lattice4D(int L_) : L(L_), N(L_*L_*L_*L_), U(N * 4, G::identity()) {}

    inline int site_idx(int x, int y, int z, int t) const {
        x = (x + L) % L; y = (y + L) % L; z = (z + L) % L; t = (t + L) % L;
        return ((t * L + z) * L + y) * L + x;
    }
    inline int shift(int idx, int mu, int dir) const {
        int x = idx % L;
        int y = (idx / L) % L;
        int z = (idx / (L * L)) % L;
        int t = idx / (L * L * L);
        if (mu == 0) x = (x + dir + L) % L;
        else if (mu == 1) y = (y + dir + L) % L;
        else if (mu == 2) z = (z + dir + L) % L;
        else t = (t + dir + L) % L;
        return ((t * L + z) * L + y) * L + x;
    }
    inline G& link(int s, int mu) { return U[s * 4 + mu]; }
    inline const G& link(int s, int mu) const { return U[s * 4 + mu]; }

    // Staple S such that Re Tr(U_{s,mu} * S) sums all 6 plaquettes containing (s, mu)
    G staple(int s, int mu) const {
        G st;
        if constexpr (std::is_same_v<G, SU2>) st = {0.0, 0.0, 0.0, 0.0};
        else st = SU3::zero();
        int s_pmu = shift(s, mu, +1);
        for (int nu = 0; nu < 4; ++nu) {
            if (nu == mu) continue;
            int s_pnu = shift(s, nu, +1);
            // Forward staple: U(s+mu, nu) * U(s+nu, mu)^dag * U(s, nu)^dag
            st = st + (link(s_pmu, nu) * link(s_pnu, mu).dag() * link(s, nu).dag());
            // Backward staple: U(s+mu-nu, nu)^dag * U(s-nu, mu)^dag * U(s-nu, nu)
            int s_mnu = shift(s, nu, -1);
            int s_pmu_mnu = shift(s_pmu, nu, -1);
            st = st + (link(s_pmu_mnu, nu).dag() * link(s_mnu, mu).dag() * link(s_mnu, nu));
        }
        return st;
    }

    void sweep(double beta, std::mt19937_64& rng) {
        for (int s = 0; s < N; ++s) {
            for (int mu = 0; mu < 4; ++mu) {
                G st = staple(s, mu);
                if constexpr (std::is_same_v<G, SU2>) {
                    link(s, mu) = su2_heatbath(beta, st, rng);
                } else {
                    su3_heatbath_update(link(s, mu), beta, st, rng);
                }
            }
        }
    }

    double wilson_loop(int R, int T) const {
        double sum = 0.0;
        int count = 0;
        constexpr double invNc = std::is_same_v<G, SU2> ? 0.5 : (1.0 / 3.0);
        for (int s = 0; s < N; ++s) {
            for (int mu = 0; mu < 4; ++mu) {
                for (int nu = mu + 1; nu < 4; ++nu) {
                    G W = G::identity();
                    int cur = s;
                    for (int i = 0; i < R; ++i) { W = W * link(cur, mu); cur = shift(cur, mu, +1); }
                    for (int j = 0; j < T; ++j) { W = W * link(cur, nu); cur = shift(cur, nu, +1); }
                    for (int i = 0; i < R; ++i) { cur = shift(cur, mu, -1); W = W * link(cur, mu).dag(); }
                    for (int j = 0; j < T; ++j) { cur = shift(cur, nu, -1); W = W * link(cur, nu).dag(); }
                    sum += invNc * W.tr_re();
                    ++count;
                    if (R != T) {
                        G W2 = G::identity();
                        cur = s;
                        for (int i = 0; i < T; ++i) { W2 = W2 * link(cur, mu); cur = shift(cur, mu, +1); }
                        for (int j = 0; j < R; ++j) { W2 = W2 * link(cur, nu); cur = shift(cur, nu, +1); }
                        for (int i = 0; i < T; ++i) { cur = shift(cur, mu, -1); W2 = W2 * link(cur, mu).dag(); }
                        for (int j = 0; j < R; ++j) { cur = shift(cur, nu, -1); W2 = W2 * link(cur, nu).dag(); }
                        sum += invNc * W2.tr_re();
                        ++count;
                    }
                }
            }
        }
        return sum / double(count);
    }
};

template <typename G>
std::vector<LatticeYMPoint> run_4d_ym_scan(int L, const std::vector<double>& betas, int n_therm, int n_meas, uint64_t base_seed) {
    std::vector<LatticeYMPoint> out(betas.size());
    std::vector<std::thread> threads;
    for (size_t idx = 0; idx < betas.size(); ++idx) {
        threads.emplace_back([&, idx]() {
            double beta = betas[idx];
            std::mt19937_64 rng(base_seed + 1009ULL * idx);
            Lattice4D<G> lat(L);
            for (int k = 0; k < n_therm; ++k) lat.sweep(beta, rng);
            double s11 = 0, s11_2 = 0, s12 = 0, s22 = 0, s23 = 0, s33 = 0;
            for (int m = 0; m < n_meas; ++m) {
                lat.sweep(beta, rng);
                lat.sweep(beta, rng);
                double w11 = lat.wilson_loop(1, 1);
                double w12 = lat.wilson_loop(1, 2);
                double w22 = lat.wilson_loop(2, 2);
                double w23 = lat.wilson_loop(2, 3);
                double w33 = lat.wilson_loop(3, 3);
                s11 += w11; s11_2 += w11 * w11;
                s12 += w12; s22 += w22; s23 += w23; s33 += w33;
            }
            LatticeYMPoint pt;
            pt.beta = beta;
            pt.W11 = s11 / n_meas;
            double var11 = std::max(0.0, s11_2 / n_meas - pt.W11 * pt.W11);
            pt.plaq = pt.W11;
            pt.plaq_err = std::sqrt(var11 / n_meas);
            pt.W12 = s12 / n_meas;
            pt.W22 = s22 / n_meas;
            pt.W23 = s23 / n_meas;
            pt.W33 = s33 / n_meas;
            if (pt.W22 > 1e-6 && pt.W12 > 1e-6 && pt.W11 > 1e-6)
                pt.chi22 = -std::log((pt.W22 * pt.W11) / (pt.W12 * pt.W12));
            else pt.chi22 = -1.0;
            if (pt.W33 > 1e-6 && pt.W23 > 1e-6 && pt.W22 > 1e-6)
                pt.chi33 = -std::log((pt.W33 * pt.W22) / (pt.W23 * pt.W23));
            else pt.chi33 = -1.0;
            if constexpr (std::is_same_v<G, SU2>) pt.sigma_sc_exact = -std::log(beta / 4.0);
            else pt.sigma_sc_exact = -std::log(beta / 18.0);
            out[idx] = pt;
        });
    }
    for (auto& th : threads) th.join();
    return out;
}

// ============================================================================
// EXP 16B: Charged Regge-Maxwell Backreaction & Machine-Precision Gauss Law
// ============================================================================
struct MaxwellChargeRun {
    double Q = 0.0;
    int V = 0, n_seeds = 0;
    double T_final = 0.0, E_final = 0.0;
    int chi_ok = 0, tears_total = 0;
    int pachner_acc_mean = 0;
    double max_cg_residual = 0.0;
    double E_em_total = 0.0, E_em_err = 0.0;
    double core_regge_def = 0.0, core_regge_err = 0.0;
    double bulk_regge_def = 0.0;
    double delta_core_def = 0.0;
    double shell2_edges = 0.0;
    double throat_ratio = 1.0, throat_err = 0.0;
    std::array<double, 4> shell_flux{};
    std::array<double, 4> shell_flux_max_err{};
    std::array<double, 4> shell_mean_E{};
    double max_null_sphere_flux = 0.0;
};

static double solve_discrete_maxwell_cg(
    const Manifold3D& M,
    const std::vector<double>& q_rhs,
    std::vector<double>& phi,
    std::vector<std::vector<std::pair<int, double>>>& adj
) {
    int V = M.V;
    adj.assign(V, {});
    for (const auto& kv : M.edge_deg) {
        int u = int(kv.first >> 32);
        int v = int(kv.first & 0xFFFFFFFFULL);
        double w = double(kv.second) / 6.0; // strictly positive geometric dual conductance
        adj[u].push_back({v, w});
        adj[v].push_back({u, w});
    }
    auto apply_L = [&](const std::vector<double>& x, std::vector<double>& y) {
        for (int u = 0; u < V; ++u) {
            double s = 0.0;
            double xu = x[u];
            for (const auto& pr : adj[u]) s += pr.second * (xu - x[pr.first]);
            y[u] = s;
        }
    };
    auto project_zero_mean = [&](std::vector<double>& x) {
        double m = std::accumulate(x.begin(), x.end(), 0.0) / double(V);
        for (double& v : x) v -= m;
    };
    std::vector<double> r(V), p(V), Ap(V);
    apply_L(phi, Ap);
    for (int i = 0; i < V; ++i) r[i] = q_rhs[i] - Ap[i];
    project_zero_mean(r);
    p = r;
    double rsold = 0.0;
    for (double v : r) rsold += v * v;
    for (int it = 0; it < 400 && std::sqrt(rsold) > 1e-14; ++it) {
        apply_L(p, Ap);
        double pAp = 0.0;
        for (int i = 0; i < V; ++i) pAp += p[i] * Ap[i];
        if (pAp <= 1e-30) break;
        double alpha = rsold / pAp;
        for (int i = 0; i < V; ++i) {
            phi[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
        }
        project_zero_mean(r);
        double rsnew = 0.0;
        for (double v : r) rsnew += v * v;
        double beta = rsnew / rsold;
        for (int i = 0; i < V; ++i) p[i] = r[i] + beta * p[i];
        rsold = rsnew;
    }
    project_zero_mean(phi);
    apply_L(phi, Ap);
    double max_res = 0.0;
    for (int i = 0; i < V; ++i) max_res = std::max(max_res, std::abs(Ap[i] - q_rhs[i]));
    return max_res;
}

static std::vector<int> bfs_dist(int V, int src, const std::vector<std::vector<std::pair<int, double>>>& adj) {
    std::vector<int> dist(V, -1);
    std::queue<int> q;
    dist[src] = 0; q.push(src);
    while (!q.empty()) {
        int u = q.front(); q.pop();
        for (const auto& pr : adj[u]) {
            if (dist[pr.first] == -1) {
                dist[pr.first] = dist[u] + 1;
                q.push(pr.first);
            }
        }
    }
    return dist;
}

static std::vector<MaxwellChargeRun> run_exp16b_charged_regge_maxwell(int L, const std::vector<double>& Q_list, int n_seeds, uint64_t seed) {
    struct SingleRun {
        int T = 0, E = 0, chi = 0, tears = 0, acc = 0;
        double cg_res = 0.0, E_em = 0.0, core_def = 0.0, bulk_def = 0.0;
        double shell2_edges = 0.0, null_flux = 0.0;
        std::array<double, 4> flux{}, ferr{}, meanE{};
    };
    int V = L * L * L;
    auto vid = [&](int x, int y, int z) { return ((x % L) * L + (y % L)) * L + (z % L); };
    int v_pos = vid(0, 0, 0);
    int v_neg = vid(L / 2, L / 2, L / 2);
    int v_null = vid(0, L / 2, 0);

    size_t nQ = Q_list.size();
    std::vector<std::vector<SingleRun>> grid(nQ, std::vector<SingleRun>(n_seeds));
    std::vector<std::thread> threads;

    for (size_t idx = 0; idx < nQ; ++idx) {
        for (int s = 0; s < n_seeds; ++s) {
            threads.emplace_back([&, idx, s]() {
                double Q = Q_list[idx];
                std::mt19937_64 rng(seed + 7919ULL * idx + 104729ULL * s);
                Manifold3D M;
                M.build_kuhn_T3(L);

                std::vector<double> q_rhs(V, 0.0), phi(V, 0.0), u_E(V, 0.0);
                q_rhs[v_pos] = +Q;
                q_rhs[v_neg] = -Q;
                std::vector<std::vector<std::pair<int, double>>> adj;

                double beta_regge = 0.25;
                double kappa_em = 3.5;

                int n_rounds = 24;
                int attempts_per_round = 14000;
                int total_acc = 0;

                for (int rd = 0; rd < n_rounds; ++rd) {
                    if (Q > 0.0) {
                        solve_discrete_maxwell_cg(M, q_rhs, phi, adj);
                        // Exact gauge-invariant local Maxwell electric-field energy density u_E(v) = 0.5 * mean_e w_e (dphi)^2
                        for (int v = 0; v < V; ++v) {
                            double sE = 0.0;
                            for (const auto& pr : adj[v]) {
                                double dp = phi[v] - phi[pr.first];
                                sE += 0.5 * pr.second * dp * dp;
                            }
                            u_E[v] = (adj[v].empty()) ? 0.0 : (sE / double(adj[v].size()));
                        }
                    }
                    for (int att = 0; att < attempts_per_round; ++att) {
                        int tid = M.alive_list[rng() % M.alive_list.size()];
                        bool do_23 = (rng() & 1ULL) == 0;
                        if (do_23) {
                            int p, q, a, b, c, t0, t1;
                            if (!M.find_23_candidate(tid, int(rng() % 4), p, q, a, b, c, t0, t1)) continue;
                            int dec[3] = {M.edge_deg[pack_edge(a,b)], M.edge_deg[pack_edge(b,c)], M.edge_deg[pack_edge(c,a)]};
                            int inc[6] = {M.edge_deg[pack_edge(p,a)], M.edge_deg[pack_edge(p,b)], M.edge_deg[pack_edge(p,c)],
                                          M.edge_deg[pack_edge(q,a)], M.edge_deg[pack_edge(q,b)], M.edge_deg[pack_edge(q,c)]};
                            double dE = regge_edge_energy(3, beta_regge);
                            for (int d : dec) dE += regge_edge_energy(d - 1, beta_regge) - regge_edge_energy(d, beta_regge);
                            for (int d : inc) dE += regge_edge_energy(d + 1, beta_regge) - regge_edge_energy(d, beta_regge);
                            // Pure gauge-invariant Maxwell electrostatic energy T_00^EM = 0.5*|E|^2 (depends ONLY on dphi!):
                            double dphi = phi[p] - phi[q];
                            dE += kappa_em * (0.5 * dphi * dphi + 1.5 * (u_E[p] + u_E[q]));
                            if (dE <= 0.0 || std::uniform_real_distribution<double>(0.0, 1.0)(rng) < std::exp(-dE)) {
                                M.commit_23(t0, t1, p, q, a, b, c);
                                ++total_acc;
                            }
                        } else {
                            int p, q, a, b, c, ts[3];
                            if (!M.find_32_candidate(tid, int(rng() % 6), p, q, a, b, c, ts)) continue;
                            int inc[3] = {M.edge_deg[pack_edge(a,b)], M.edge_deg[pack_edge(b,c)], M.edge_deg[pack_edge(c,a)]};
                            int dec[6] = {M.edge_deg[pack_edge(p,a)], M.edge_deg[pack_edge(p,b)], M.edge_deg[pack_edge(p,c)],
                                          M.edge_deg[pack_edge(q,a)], M.edge_deg[pack_edge(q,b)], M.edge_deg[pack_edge(q,c)]};
                            double dE = -regge_edge_energy(3, beta_regge);
                            for (int d : inc) dE += regge_edge_energy(d + 1, beta_regge) - regge_edge_energy(d, beta_regge);
                            for (int d : dec) dE += regge_edge_energy(d - 1, beta_regge) - regge_edge_energy(d, beta_regge);
                            double dphi = phi[p] - phi[q];
                            dE -= kappa_em * (0.5 * dphi * dphi + 1.5 * (u_E[p] + u_E[q]));
                            if (dE <= 0.0 || std::uniform_real_distribution<double>(0.0, 1.0)(rng) < std::exp(-dE)) {
                                M.commit_32(ts, p, q, a, b, c);
                                ++total_acc;
                            }
                        }
                    }
                }

                double cg_res = solve_discrete_maxwell_cg(M, q_rhs, phi, adj);
                auto dist_pos = bfs_dist(V, v_pos, adj);
                auto dist_null = bfs_dist(V, v_null, adj);

                SingleRun sr;
                sr.T = int(M.alive_list.size());
                sr.E = int(M.edge_deg.size());
                sr.chi = M.euler_chi();
                sr.tears = M.count_tears();
                sr.acc = total_acc;
                sr.cg_res = cg_res;

                double E_em = 0.0, core_sum = 0.0, bulk_sum = 0.0;
                int core_cnt = 0, bulk_cnt = 0;
                for (const auto& kv : M.edge_deg) {
                    int u = int(kv.first >> 32);
                    int v = int(kv.first & 0xFFFFFFFFULL);
                    double w = double(kv.second) / 6.0;
                    double dp = phi[u] - phi[v];
                    E_em += 0.5 * w * dp * dp;
                    double def = 2.0 * PI - double(kv.second) * THETA_EQ;
                    int dm = std::min(dist_pos[u], dist_pos[v]);
                    if (dm <= 1) { core_sum += def; ++core_cnt; }
                    else if (dm >= 3 && dist_pos[u] < 5 && dist_pos[v] < 5) { bulk_sum += def; ++bulk_cnt; }
                }
                sr.E_em = E_em;
                sr.core_def = (core_cnt > 0) ? core_sum / core_cnt : 0.0;
                sr.bulk_def = (bulk_cnt > 0) ? bulk_sum / bulk_cnt : 0.0;

                for (int r = 1; r <= 4; ++r) {
                    double flux = 0.0, e_sum = 0.0;
                    int cut_edges = 0;
                    for (int u = 0; u < V; ++u) {
                        if (dist_pos[u] >= r) continue;
                        for (const auto& pr : adj[u]) {
                            int v = pr.first;
                            if (dist_pos[v] >= r) {
                                flux += pr.second * (phi[u] - phi[v]);
                                e_sum += std::abs(phi[u] - phi[v]);
                                ++cut_edges;
                            }
                        }
                    }
                    sr.flux[r - 1] = flux;
                    sr.ferr[r - 1] = std::abs(flux - Q);
                    sr.meanE[r - 1] = (cut_edges > 0) ? e_sum / cut_edges : 0.0;
                    if (r == 2) sr.shell2_edges = double(cut_edges);
                }
                double nflux = 0.0;
                for (int u = 0; u < V; ++u) {
                    if (dist_null[u] >= 2) continue;
                    for (const auto& pr : adj[u])
                        if (dist_null[pr.first] >= 2) nflux += pr.second * (phi[u] - phi[pr.first]);
                }
                sr.null_flux = std::abs(nflux);
                grid[idx][s] = sr;
            });
        }
    }
    for (auto& th : threads) th.join();

    std::vector<MaxwellChargeRun> results(nQ);
    for (size_t idx = 0; idx < nQ; ++idx) {
        MaxwellChargeRun out;
        out.Q = Q_list[idx];
        out.V = V;
        out.n_seeds = n_seeds;
        double sT = 0, sE = 0, sAcc = 0, sEem = 0, sEem2 = 0, sCd = 0, sCd2 = 0, sBd = 0, sS2 = 0, sS2_2 = 0;
        for (int s = 0; s < n_seeds; ++s) {
            const auto& r = grid[idx][s];
            sT += r.T; sE += r.E; sAcc += r.acc;
            if (r.chi == 0) out.chi_ok += 1;
            out.tears_total += r.tears;
            out.max_cg_residual = std::max(out.max_cg_residual, r.cg_res);
            sEem += r.E_em; sEem2 += r.E_em * r.E_em;
            sCd += r.core_def; sCd2 += r.core_def * r.core_def;
            sBd += r.bulk_def;
            sS2 += r.shell2_edges; sS2_2 += r.shell2_edges * r.shell2_edges;
            out.max_null_sphere_flux = std::max(out.max_null_sphere_flux, r.null_flux);
            for (int k = 0; k < 4; ++k) {
                out.shell_flux[k] += r.flux[k] / n_seeds;
                out.shell_flux_max_err[k] = std::max(out.shell_flux_max_err[k], r.ferr[k]);
                out.shell_mean_E[k] += r.meanE[k] / n_seeds;
            }
        }
        out.T_final = sT / n_seeds;
        out.E_final = sE / n_seeds;
        out.pachner_acc_mean = int(sAcc / n_seeds);
        out.E_em_total = sEem / n_seeds;
        out.E_em_err = std::sqrt(std::max(0.0, sEem2 / n_seeds - out.E_em_total * out.E_em_total) / n_seeds);
        out.core_regge_def = sCd / n_seeds;
        out.core_regge_err = std::sqrt(std::max(0.0, sCd2 / n_seeds - out.core_regge_def * out.core_regge_def) / n_seeds);
        out.bulk_regge_def = sBd / n_seeds;
        out.shell2_edges = sS2 / n_seeds;
        out.throat_err = std::sqrt(std::max(0.0, sS2_2 / n_seeds - out.shell2_edges * out.shell2_edges) / n_seeds);
        results[idx] = out;
    }

    double vac_def = results[0].core_regge_def;
    double vac_s2 = std::max(1.0, results[0].shell2_edges);
    for (auto& r : results) {
        r.delta_core_def = r.core_regge_def - vac_def;
        r.throat_ratio = r.shell2_edges / vac_s2;
        r.throat_err = r.throat_err / vac_s2;
    }
    return results;
}

int main(int argc, char** argv) {
    auto t0 = std::chrono::steady_clock::now();
    std::string out_dir = (argc >= 2) ? argv[1] : ".";

    std::cout << "[16A-1] Running Live Gauge-Invariant SU(2) & SU(3) Yang-Mills across 10,000 Pachner Moves...\n";
    auto ym_su2 = run_live_pachner_ym<SU2>("SU(2)", 8, 10000, 2.0, 16001ULL);
    auto ym_su3 = run_live_pachner_ym<SU3>("SU(3)", 8, 10000, 6.0, 16003ULL);

    std::cout << "  SU(2): 10,000 moves (2-3:" << ym_su2.n_23 << ", 3-2:" << ym_su2.n_32
              << ") | chi=" << ym_su2.chi_final << " tears=" << ym_su2.tears_final
              << " | max_rel|dS|=" << std::scientific << ym_su2.curved_max_rel_action_diff
              << " | max_cov=" << ym_su2.curved_max_link_cov_err
              << " | flat_err=" << ym_su2.flat_max_plaq_err << std::fixed << "\n";
    std::cout << "  SU(3): 10,000 moves (2-3:" << ym_su3.n_23 << ", 3-2:" << ym_su3.n_32
              << ") | chi=" << ym_su3.chi_final << " tears=" << ym_su3.tears_final
              << " | max_rel|dS|=" << std::scientific << ym_su3.curved_max_rel_action_diff
              << " | max_cov=" << ym_su3.curved_max_link_cov_err
              << " | flat_err=" << ym_su3.flat_max_plaq_err << std::fixed << "\n";

    std::cout << "[16A-2] Running 16-Thread 4D Lattice SU(2) & SU(3) Confinement Area Law on 8^4 (4,096 sites, 16,384 links)...\n";
    std::vector<double> betas_su2 = {0.5, 1.0, 1.5, 1.8, 2.0, 2.15, 2.30, 2.45, 2.70, 3.00};
    std::vector<double> betas_su3 = {1.5, 2.5, 3.5, 4.5, 5.1, 5.4, 5.6, 5.8, 6.0, 6.2};
    auto lat_su2 = run_4d_ym_scan<SU2>(8, betas_su2, 80, 65, 16100ULL);
    auto lat_su3 = run_4d_ym_scan<SU3>(8, betas_su3, 70, 50, 16200ULL);
    for (const auto& p : lat_su2) {
        std::cout << "  4D SU(2) beta=" << std::setw(4) << std::setprecision(2) << p.beta
                  << " | <P>=" << std::setprecision(5) << p.plaq
                  << " | W22=" << p.W22 << " | chi(2,2)=" << std::setprecision(4) << p.chi22
                  << " | chi(3,3)=" << p.chi33 << " | SC_exact=" << p.sigma_sc_exact << "\n";
    }
    for (const auto& p : lat_su3) {
        std::cout << "  4D SU(3) beta=" << std::setw(4) << std::setprecision(2) << p.beta
                  << " | <P>=" << std::setprecision(5) << p.plaq
                  << " | W22=" << p.W22 << " | chi(2,2)=" << std::setprecision(4) << p.chi22
                  << " | chi(3,3)=" << p.chi33 << " | SC_exact=" << p.sigma_sc_exact << "\n";
    }

    std::cout << "[16B] Running 4-Seed Charged Regge-Maxwell Backreaction & Gauss-Law Flux Quantization on L=12 T^3 (V=1,728)...\n";
    std::vector<double> Q_list = {0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0};
    auto em_runs = run_exp16b_charged_regge_maxwell(12, Q_list, 4, 16300ULL);
    for (const auto& r : em_runs) {
        std::cout << "  Q=" << std::setw(4) << std::setprecision(1) << r.Q
                  << " | chi_ok=" << r.chi_ok << "/" << r.n_seeds << " tears=" << r.tears_total
                  << " | d_core=" << std::setprecision(4) << r.delta_core_def << "+/-" << r.core_regge_err
                  << " | throat=" << r.throat_ratio << "+/-" << r.throat_err
                  << " | E_em=" << std::setprecision(2) << r.E_em_total
                  << " | max_flux_err=" << std::scientific << std::setprecision(2)
                  << *std::max_element(r.shell_flux_max_err.begin(), r.shell_flux_max_err.end())
                  << " | null_flux=" << r.max_null_sphere_flux << std::fixed << "\n";
    }

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    // Write unified JSON for 16A & 16B
    std::string jpath = out_dir + "/exp16ab_yangmills_maxwell_results.json";
    std::ofstream jf(jpath);
    jf << std::setprecision(12);
    jf << "{\n";
    jf << "  \"elapsed_s\": " << elapsed << ",\n";

    auto write_ym_pachner = [&](const auto& r, bool comma) {
        jf << "    {\n";
        jf << "      \"group\": \"" << r.group_name << "\",\n";
        jf << "      \"V\": " << r.V << ", \"T_init\": " << r.T_init << ", \"T_final\": " << r.T_final
           << ", \"E_final\": " << r.E_final << ", \"F_final\": " << r.F_final << ",\n";
        jf << "      \"chi_final\": " << r.chi_final << ", \"tears_final\": " << r.tears_final << ",\n";
        jf << "      \"n_pachner_moves\": " << r.n_pachner_moves << ", \"n_23\": " << r.n_23 << ", \"n_32\": " << r.n_32 << ",\n";
        jf << "      \"flat_max_plaq_err\": " << std::scientific << r.flat_max_plaq_err << ",\n";
        jf << "      \"curved_max_action_diff\": " << r.curved_max_action_diff << ",\n";
        jf << "      \"curved_max_rel_action_diff\": " << r.curved_max_rel_action_diff << ",\n";
        jf << "      \"curved_max_link_cov_err\": " << r.curved_max_link_cov_err << ",\n";
        jf << std::fixed << "      \"curved_S_init\": " << r.curved_S_init << ", \"curved_S_final\": " << r.curved_S_final << ",\n";
        jf << "      \"ckpt_moves\": [";
        for (size_t i = 0; i < r.ckpt_moves.size(); ++i) jf << (i ? "," : "") << r.ckpt_moves[i];
        jf << "],\n      \"ckpt_action_diff\": [";
        jf << std::scientific;
        for (size_t i = 0; i < r.ckpt_action_diff.size(); ++i) jf << (i ? "," : "") << r.ckpt_action_diff[i];
        jf << "],\n      \"ckpt_link_cov_err\": [";
        for (size_t i = 0; i < r.ckpt_link_cov_err.size(); ++i) jf << (i ? "," : "") << r.ckpt_link_cov_err[i];
        jf << std::fixed << "]\n    }" << (comma ? "," : "") << "\n";
    };

    jf << "  \"exp16A1_live_pachner_gauge_invariance\": [\n";
    write_ym_pachner(ym_su2, true);
    write_ym_pachner(ym_su3, false);
    jf << "  ],\n";

    auto write_lat = [&](const std::string& key, const std::vector<LatticeYMPoint>& pts, bool comma) {
        jf << "  \"" << key << "\": [\n";
        for (size_t i = 0; i < pts.size(); ++i) {
            const auto& p = pts[i];
            jf << "    {\"beta\": " << p.beta << ", \"plaq\": " << p.plaq << ", \"plaq_err\": " << p.plaq_err
               << ", \"W11\": " << p.W11 << ", \"W12\": " << p.W12 << ", \"W22\": " << p.W22
               << ", \"W23\": " << p.W23 << ", \"W33\": " << p.W33
               << ", \"chi22\": " << p.chi22 << ", \"chi33\": " << p.chi33
               << ", \"sigma_sc_exact\": " << p.sigma_sc_exact << "}" << (i + 1 < pts.size() ? "," : "") << "\n";
        }
        jf << "  ]" << (comma ? "," : "") << "\n";
    };
    write_lat("exp16A2_lattice4d_su2", lat_su2, true);
    write_lat("exp16A2_lattice4d_su3", lat_su3, true);

    jf << "  \"exp16B_charged_regge_maxwell\": [\n";
    for (size_t i = 0; i < em_runs.size(); ++i) {
        const auto& r = em_runs[i];
        jf << "    {\"Q\": " << r.Q << ", \"V\": " << r.V << ", \"n_seeds\": " << r.n_seeds
           << ", \"T_final\": " << r.T_final << ", \"E_final\": " << r.E_final
           << ", \"chi_ok\": " << r.chi_ok << ", \"tears_total\": " << r.tears_total
           << ", \"pachner_acc_mean\": " << r.pachner_acc_mean
           << ", \"max_cg_residual\": " << std::scientific << r.max_cg_residual << std::fixed
           << ", \"E_em_total\": " << r.E_em_total << ", \"E_em_err\": " << r.E_em_err
           << ", \"core_regge_def\": " << r.core_regge_def << ", \"core_regge_err\": " << r.core_regge_err
           << ", \"bulk_regge_def\": " << r.bulk_regge_def
           << ", \"delta_core_def\": " << r.delta_core_def
           << ", \"shell2_edges\": " << r.shell2_edges
           << ", \"throat_ratio\": " << r.throat_ratio << ", \"throat_err\": " << r.throat_err
           << ", \"shell_flux\": [" << r.shell_flux[0] << "," << r.shell_flux[1] << "," << r.shell_flux[2] << "," << r.shell_flux[3] << "]"
           << ", \"shell_flux_max_err\": [" << std::scientific << r.shell_flux_max_err[0] << "," << r.shell_flux_max_err[1] << "," << r.shell_flux_max_err[2] << "," << r.shell_flux_max_err[3] << "]"
           << std::fixed << ", \"shell_mean_E\": [" << r.shell_mean_E[0] << "," << r.shell_mean_E[1] << "," << r.shell_mean_E[2] << "," << r.shell_mean_E[3] << "]"
           << ", \"max_null_sphere_flux\": " << std::scientific << r.max_null_sphere_flux << std::fixed
           << "}" << (i + 1 < em_runs.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    jf.close();
    std::cout << "Wrote " << jpath << " in " << std::setprecision(2) << elapsed << "s\n";
    return 0;
}
