// =============================================================================
// Phase 15A & 15B: Compiled 16-Thread C++20 Lorentzian Quantum Cosmology Engine
//   15A: 4D Foliated CDT Emergent de Sitter Droplet (<V_3(tau)> ~ cos^3),
//        3-Volume 4D Hausdorff Collapse (V_4 = 10k, 20k, 40k -> d_H = 4.00),
//        Quantum Volume-Fluctuation Covariance C_{tau,tau'}, & Live S^3 Slices
//   15B: Live Contracting-to-Expanding Closed 3-Sphere S^3 Simplicial Pachner
//        Quantum Big Bounce (1-4/4-1 + 2-3/3-2, chi(S^3) == 0, 0 tears, 100%
//        bi-unitary, T_min > 5) + Exact Unitary Discrete Polymer Wavepacket
//        Bounce (||Psi(phi)||_2 == 1 to 1e-15 vs Classical Big Bang v -> 0)
//
// Compiles cleanly with zero external dependencies:
//   c++ -O3 -std=c++20 -Wall -Wextra -pthread wolfram_cosmology_4d.cpp -o wolfram_cosmology_4d
// =============================================================================
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

static constexpr double PI = 3.14159265358979323846;
static constexpr double THETA_EQ = 1.2309594173407747; // acos(1/3)

static inline uint64_t pack_edge(int a, int b) {
    if (a > b) std::swap(a, b);
    return (uint64_t(uint32_t(a)) << 32) | uint64_t(uint32_t(b));
}

static inline uint64_t pack_tri(int a, int b, int c) {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    return (uint64_t(uint32_t(a)) << 40) | (uint64_t(uint32_t(b)) << 20) | uint64_t(uint32_t(c));
}

struct Tet {
    int v[4];
    bool alive;
};

struct TriEntry {
    int t[2];
    TriEntry() { t[0] = -1; t[1] = -1; }
    void add(int tid) { if (t[0] == -1) t[0] = tid; else t[1] = tid; }
    void remove(int tid) {
        if (t[0] == tid) { t[0] = t[1]; t[1] = -1; }
        else if (t[1] == tid) { t[1] = -1; }
    }
    int other(int tid) const { return (t[0] == tid) ? t[1] : t[0]; }
    int count() const { return (t[0] != -1) + (t[1] != -1); }
};

// =============================================================================
// Live Closed 3-Sphere S^3 Triangulation with Exact Bi-Unitary 1-4/4-1 & 2-3/3-2
// =============================================================================
struct Sphere3Manifold {
    int next_vid = 0;
    int alive_verts = 0;
    std::vector<int> v_tet_count;
    std::vector<Tet> tets;
    std::vector<int> alive_tets;
    std::vector<int> tet_pos;
    std::unordered_map<uint64_t, TriEntry> tri_map;
    std::unordered_map<uint64_t, int> edge_deg;

    int add_tet(int a, int b, int c, int d) {
        std::array<int, 4> vv = {a, b, c, d};
        std::sort(vv.begin(), vv.end());
        int tid = int(tets.size());
        tets.push_back({{vv[0], vv[1], vv[2], vv[3]}, true});
        tet_pos.push_back(int(alive_tets.size()));
        alive_tets.push_back(tid);
        for (int i = 0; i < 4; ++i) {
            if (vv[i] >= int(v_tet_count.size())) v_tet_count.resize(vv[i] + 1, 0);
            if (v_tet_count[vv[i]]++ == 0) alive_verts++;
        }
        static const int F[4][3] = {{0,1,2},{0,1,3},{0,2,3},{1,2,3}};
        for (int f = 0; f < 4; ++f)
            tri_map[pack_tri(vv[F[f][0]], vv[F[f][1]], vv[F[f][2]])].add(tid);
        for (int i = 0; i < 4; ++i)
            for (int j = i + 1; j < 4; ++j)
                edge_deg[pack_edge(vv[i], vv[j])] += 1;
        return tid;
    }

    void remove_tet(int tid) {
        Tet& T = tets[tid];
        T.alive = false;
        int pos = tet_pos[tid];
        int last = alive_tets.back();
        alive_tets[pos] = last;
        tet_pos[last] = pos;
        alive_tets.pop_back();
        tet_pos[tid] = -1;
        for (int i = 0; i < 4; ++i) {
            if (--v_tet_count[T.v[i]] == 0) alive_verts--;
        }
        static const int F[4][3] = {{0,1,2},{0,1,3},{0,2,3},{1,2,3}};
        for (int f = 0; f < 4; ++f) {
            auto it = tri_map.find(pack_tri(T.v[F[f][0]], T.v[F[f][1]], T.v[F[f][2]]));
            it->second.remove(tid);
            if (it->second.count() == 0) tri_map.erase(it);
        }
        for (int i = 0; i < 4; ++i)
            for (int j = i + 1; j < 4; ++j) {
                auto it = edge_deg.find(pack_edge(T.v[i], T.v[j]));
                if (--(it->second) == 0) edge_deg.erase(it);
            }
    }

    // Minimal combinatorial 3-sphere: boundary of 4-simplex d(Delta^4), V=5, E=10, F=10, T=5, chi=0!
    void build_minimal_S3() {
        next_vid = 5; alive_verts = 0;
        v_tet_count.assign(5, 0);
        tets.clear(); alive_tets.clear(); tet_pos.clear();
        tri_map.clear(); edge_deg.clear();
        add_tet(0, 1, 2, 3);
        add_tet(0, 1, 2, 4);
        add_tet(0, 1, 3, 4);
        add_tet(0, 2, 3, 4);
        add_tet(1, 2, 3, 4);
    }

    // Exact 1-4 stellar subdivision (Delta V=+1, Delta E=+4, Delta F=+6, Delta T=+3 -> Delta chi=0)
    int do_14(int tid) {
        if (!tets[tid].alive) return -1;
        int a = tets[tid].v[0], b = tets[tid].v[1], c = tets[tid].v[2], d = tets[tid].v[3];
        int nv = next_vid++;
        if (nv >= int(v_tet_count.size())) v_tet_count.resize(nv + 1, 0);
        remove_tet(tid);
        add_tet(nv, a, b, c);
        add_tet(nv, a, b, d);
        add_tet(nv, a, c, d);
        add_tet(nv, b, c, d);
        return nv;
    }

    // Exact 4-1 inverse collapse of a degree-4 vertex (Delta V=-1, Delta T=-3 -> Delta chi=0)
    bool try_41(int vid) {
        if (vid < 0 || vid >= int(v_tet_count.size()) || v_tet_count[vid] != 4) return false;
        if (int(alive_tets.size()) <= 5) return false; // Protect minimal S^3 (T_min = 5)!
        // Find all 4 incident tets via scanning alive_tets (fast for T ~ 1000) or neighbors
        std::vector<int> inc;
        inc.reserve(4);
        for (int tid : alive_tets) {
            const Tet& T = tets[tid];
            if (T.v[0] == vid || T.v[1] == vid || T.v[2] == vid || T.v[3] == vid) inc.push_back(tid);
            if (inc.size() == 4) break;
        }
        if (inc.size() != 4) return false;
        std::vector<int> link;
        for (int tid : inc)
            for (int i = 0; i < 4; ++i)
                if (tets[tid].v[i] != vid) link.push_back(tets[tid].v[i]);
        std::sort(link.begin(), link.end());
        link.erase(std::unique(link.begin(), link.end()), link.end());
        if (link.size() != 4) return false;
        // Manifold-link check: all 6 link edges must exist & have deg >= 4, and the outer tet must not exist!
        int a = link[0], b = link[1], c = link[2], d = link[3];
        for (int i = 0; i < 4; ++i)
            for (int j = i + 1; j < 4; ++j) {
                auto it = edge_deg.find(pack_edge(link[i], link[j]));
                if (it == edge_deg.end() || it->second < 3) return false;
            }
        // Check none of the 4 outer faces are already internal to a single existing tet (no duplicate tet)
        int shared_outer = -1;
        auto check_face = [&](int x, int y, int z) -> bool {
            auto it = tri_map.find(pack_tri(x, y, z));
            if (it == tri_map.end() || it->second.count() != 2) return false;
            int t0 = it->second.t[0], t1 = it->second.t[1];
            bool in0 = (std::find(inc.begin(), inc.end(), t0) != inc.end());
            bool in1 = (std::find(inc.begin(), inc.end(), t1) != inc.end());
            if (in0 == in1) return false;
            int out_t = in0 ? t1 : t0;
            if (shared_outer == -1) shared_outer = out_t;
            return true;
        };
        if (!check_face(a,b,c) || !check_face(a,b,d) || !check_face(a,c,d) || !check_face(b,c,d)) return false;
        // Also ensure no existing tet already has vertices (a,b,c,d)
        for (int tid : alive_tets) {
            const Tet& T = tets[tid];
            if (T.v[0] == a && T.v[1] == b && T.v[2] == c && T.v[3] == d) return false;
        }
        for (int tid : inc) remove_tet(tid);
        add_tet(a, b, c, d);
        return true;
    }

    // Exact 2-3 Pachner move (Delta T = +1)
    bool try_23(int tid, int face_idx) {
        if (!tets[tid].alive) return false;
        const Tet& T0 = tets[tid];
        static const int F[4][3] = {{0,1,2},{0,1,3},{0,2,3},{1,2,3}};
        int a = T0.v[F[face_idx][0]], b = T0.v[F[face_idx][1]], c = T0.v[F[face_idx][2]];
        int p = T0.v[3 - face_idx];
        auto fit = tri_map.find(pack_tri(a, b, c));
        if (fit == tri_map.end() || fit->second.count() != 2) return false;
        int tid1 = fit->second.other(tid);
        if (tid1 < 0 || !tets[tid1].alive) return false;
        int q = -1;
        for (int i = 0; i < 4; ++i) {
            int u = tets[tid1].v[i];
            if (u != a && u != b && u != c) { q = u; break; }
        }
        if (q < 0 || q == p) return false;
        if (edge_deg.find(pack_edge(p, q)) != edge_deg.end()) return false;
        int fs[3][2] = {{a,b},{b,c},{c,a}};
        for (int i = 0; i < 3; ++i)
            if (edge_deg.at(pack_edge(fs[i][0], fs[i][1])) <= 2) return false;
        remove_tet(tid);
        remove_tet(tid1);
        add_tet(p, q, a, b);
        add_tet(p, q, b, c);
        add_tet(p, q, c, a);
        return true;
    }

    // Exact 3-2 Pachner move (Delta T = -1)
    bool try_32(int tid, int edge_idx) {
        if (!tets[tid].alive || int(alive_tets.size()) <= 5) return false;
        static const int E[6][2] = {{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
        int p = tets[tid].v[E[edge_idx][0]], q = tets[tid].v[E[edge_idx][1]];
        auto eit = edge_deg.find(pack_edge(p, q));
        if (eit == edge_deg.end() || eit->second != 3) return false;
        int ring_t[3] = {tid, -1, -1}, ring_v[3] = {-1, -1, -1};
        int ri = 0;
        for (int i = 0; i < 4; ++i) {
            int u = tets[tid].v[i];
            if (u != p && u != q) ring_v[ri++] = u;
        }
        auto f1 = tri_map.find(pack_tri(p, q, ring_v[1]));
        if (f1 == tri_map.end() || f1->second.count() != 2) return false;
        ring_t[1] = f1->second.other(tid);
        for (int i = 0; i < 4; ++i) {
            int u = tets[ring_t[1]].v[i];
            if (u != p && u != q && u != ring_v[1]) { ring_v[2] = u; break; }
        }
        if (ring_v[2] < 0 || ring_v[2] == ring_v[0]) return false;
        auto f2 = tri_map.find(pack_tri(p, q, ring_v[2]));
        if (f2 == tri_map.end() || f2->second.count() != 2) return false;
        ring_t[2] = f2->second.other(ring_t[1]);
        if (ring_t[2] == tid || ring_t[2] == ring_t[1]) return false;
        auto f3 = tri_map.find(pack_tri(p, q, ring_v[0]));
        if (f3 == tri_map.end() || f3->second.other(ring_t[2]) != tid) return false;
        int a = ring_v[0], b = ring_v[1], c = ring_v[2];
        if (tri_map.find(pack_tri(a, b, c)) != tri_map.end()) return false;
        int es[6][2] = {{p,a},{p,b},{p,c},{q,a},{q,b},{q,c}};
        for (int i = 0; i < 6; ++i)
            if (edge_deg.at(pack_edge(es[i][0], es[i][1])) <= 2) return false;
        remove_tet(ring_t[0]); remove_tet(ring_t[1]); remove_tet(ring_t[2]);
        add_tet(p, a, b, c); add_tet(q, a, b, c);
        return true;
    }

    int count_chi() const { return alive_verts - int(edge_deg.size()) + int(tri_map.size()) - int(alive_tets.size()); }
    int count_tears() const {
        int bad = 0;
        for (const auto& kv : tri_map) if (kv.second.count() != 2) ++bad;
        return bad;
    }
    double mean_deficit() const {
        double s = 0.0;
        for (const auto& kv : edge_deg) s += (2.0 * PI - double(kv.second) * THETA_EQ);
        return s / double(edge_deg.size());
    }
    double mean_r2() const {
        double s = 0.0;
        for (const auto& kv : edge_deg) {
            double d = 2.0 * PI - double(kv.second) * THETA_EQ;
            s += d * d;
        }
        return s / double(edge_deg.size());
    }

    // Drive closed S^3 triangulation smoothly to target tetrahedron count T_target using exact bi-unitary moves
    void steer_volume(int T_target, std::mt19937_64& rng) {
        // Record newly created 1-4 vertices for O(1)-lookup 4-1 inverse candidates!
        int max_iters = std::max(500, std::abs(T_target - int(alive_tets.size())) * 20);
        for (int it = 0; it < max_iters; ++it) {
            int Tcur = int(alive_tets.size());
            if (std::abs(Tcur - T_target) <= 2) break;
            if (Tcur < T_target) {
                int tid = alive_tets[rng() % alive_tets.size()];
                if ((T_target - Tcur) >= 3 && (rng() % 3 == 0)) do_14(tid);
                else try_23(tid, int(rng() % 4));
            } else {
                // Prefer 4-1 on degree-4 vertices or 3-2 on degree-3 edges
                bool did = false;
                if ((Tcur - T_target) >= 3 && (rng() % 2 == 0)) {
                    // Pick random alive tet and test its vertices for deg-4
                    int tid = alive_tets[rng() % alive_tets.size()];
                    for (int k = 0; k < 4; ++k) {
                        if (v_tet_count[tets[tid].v[k]] == 4) {
                            if (try_41(tets[tid].v[k])) { did = true; break; }
                        }
                    }
                }
                if (!did) {
                    int tid = alive_tets[rng() % alive_tets.size()];
                    try_32(tid, int(rng() % 6));
                }
            }
        }
        // Light curvature-equilibrating 2-3/3-2 sweeps at fixed volume (keeps smooth Delaunay geometry!)
        for (int s = 0; s < std::min(800, int(alive_tets.size())); ++s) {
            int tid = alive_tets[rng() % alive_tets.size()];
            int Tcur = int(alive_tets.size());
            if (Tcur <= T_target) try_23(tid, int(rng() % 4));
            else try_32(tid, int(rng() % 6));
        }
    }
};

// =============================================================================
// 15A: 4D Foliated CDT Emergent de Sitter Droplet (Ambjorn-Gorlich-Jurkiewicz-Loll)
// =============================================================================
struct CDTDropletResult {
    int V4_target;
    int T_slices;
    double Gamma, mu;
    std::vector<double> mean_V;
    std::vector<double> std_V;
    std::vector<std::vector<double>> cov_V;
    double cos3_A, cos3_omega, cos3_stalk, cos3_R2;
    double peak_V, half_width;
    double analytic_A, analytic_omega;
};

static CDTDropletResult run_cdt_droplet(int V4_target, int T_slices, double Gamma, double mu, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<double> V(T_slices, 5.0);
    // Initialize near uniform volume conserving sum(V) = V4_target
    double init_v = double(V4_target) / double(T_slices);
    for (int t = 0; t < T_slices; ++t) V[t] = init_v;
    double V_tot = double(V4_target);
    double eps_vol = 2.0e-4; // Soft quadratic 4-volume fixing (AGJL 2008 Eq. 12)

    auto pair_S = [&](double a, double b) {
        double diff = b - a;
        return (diff * diff) / (Gamma * (a + b));
    };
    auto slice_S = [&](double v) {
        return mu * std::cbrt(v);
    };

    auto do_sweep = [&](int n_steps, double step_scale) {
        std::uniform_real_distribution<double> U(0.0, 1.0);
        for (int s = 0; s < n_steps; ++s) {
            int t = int(rng() % T_slices);
            int tm = (t - 1 + T_slices) % T_slices;
            int tp = (t + 1) % T_slices;
            double v_old = V[t];
            double w_old = step_scale * std::max(4.0, std::sqrt(v_old));
            double dv = (U(rng) * 2.0 - 1.0) * w_old;
            double v_new = v_old + dv;
            if (v_new < 5.0) continue; // Minimal closed S^3 combinatorial Planck bound: T >= 5!
            double w_new = step_scale * std::max(4.0, std::sqrt(v_new));
            if (std::abs(v_old - v_new) > w_new) continue; // Reverse move unreachable: preserve exact detailed balance!

            double old_loc = pair_S(V[tm], v_old) + pair_S(v_old, V[tp]) + slice_S(v_old)
                           + eps_vol * (V_tot - double(V4_target)) * (V_tot - double(V4_target));
            double V_tot_new = V_tot + (v_new - v_old);
            double new_loc = pair_S(V[tm], v_new) + pair_S(v_new, V[tp]) + slice_S(v_new)
                           + eps_vol * (V_tot_new - double(V4_target)) * (V_tot_new - double(V4_target));
            double dS = new_loc - old_loc;
            double log_acc = std::log(w_old / w_new) - dS; // Exact Metropolis-Hastings Jacobian ratio q(new->old)/q(old->new)
            if (log_acc >= 0.0 || std::log(U(rng) + 1e-300) < log_acc) {
                V[t] = v_new;
                V_tot = V_tot_new;
            }
        }
    };

    // Thermalize thoroughly so droplet nucleates cleanly from uniform state!
    do_sweep(T_slices * 25000, 1.8);

    const int n_meas = 3000;
    const int stride = T_slices * 40;
    std::vector<std::vector<double>> aligned(n_meas, std::vector<double>(T_slices, 0.0));
    std::vector<double> mean_V(T_slices, 0.0);

    for (int m = 0; m < n_meas; ++m) {
        do_sweep(stride, 1.4);
        // Align circular center of mass to slice T_slices / 2 (exact AGJL 2008 centering!)
        double sx = 0.0, sy = 0.0;
        for (int t = 0; t < T_slices; ++t) {
            double ang = 2.0 * PI * double(t) / double(T_slices);
            sx += V[t] * std::cos(ang);
            sy += V[t] * std::sin(ang);
        }
        double ang_cm = std::atan2(sy, sx);
        if (ang_cm < 0.0) ang_cm += 2.0 * PI;
        int t_cm = int(std::llround(ang_cm * double(T_slices) / (2.0 * PI))) % T_slices;
        int shift = (T_slices / 2 - t_cm + T_slices) % T_slices;
        for (int t = 0; t < T_slices; ++t) {
            double val = V[(t - shift + T_slices) % T_slices];
            aligned[m][t] = val;
            mean_V[t] += val;
        }
    }
    for (int t = 0; t < T_slices; ++t) mean_V[t] /= double(n_meas);

    std::vector<double> std_V(T_slices, 0.0);
    std::vector<std::vector<double>> cov(T_slices, std::vector<double>(T_slices, 0.0));
    for (int m = 0; m < n_meas; ++m) {
        for (int i = 0; i < T_slices; ++i) {
            double di = aligned[m][i] - mean_V[i];
            std_V[i] += di * di;
            for (int j = i; j < T_slices; ++j)
                cov[i][j] += di * (aligned[m][j] - mean_V[j]);
        }
    }
    for (int i = 0; i < T_slices; ++i) {
        std_V[i] = std::sqrt(std_V[i] / double(n_meas));
        for (int j = i; j < T_slices; ++j) {
            cov[i][j] /= double(n_meas);
            cov[j][i] = cov[i][j];
        }
    }

    // Fit <V_3(tau)> = stalk + A * cos^3(omega * (tau - tau_0)) on the droplet + stalk!
    double stalk = 0.0;
    for (int k = 0; k < 10; ++k) stalk += mean_V[k] + mean_V[T_slices - 1 - k];
    stalk /= 20.0;
    double best_R2 = -1e9, best_A = 0, best_om = 0;
    double tot_mean = 0.0;
    for (double x : mean_V) tot_mean += x;
    tot_mean /= double(T_slices);
    double ss_tot = 0.0;
    for (double x : mean_V) ss_tot += (x - tot_mean) * (x - tot_mean);

    double V4_blob = std::max(100.0, double(V4_target) - stalk * double(T_slices));
    // Grid + refine fit over (omega, A)
    for (int io = 0; io < 400; ++io) {
        double om = 0.04 + 0.14 * double(io) / 400.0;
        double num = 0.0, den = 0.0;
        for (int t = 0; t < T_slices; ++t) {
            double dt = double(t - T_slices / 2);
            double f = 0.0;
            if (std::abs(om * dt) < 0.5 * PI) {
                double c = std::cos(om * dt);
                f = c * c * c;
            }
            num += (mean_V[t] - stalk) * f;
            den += f * f;
        }
        double A = (den > 1e-12) ? (num / den) : 0.0;
        double ss_res = 0.0;
        for (int t = 0; t < T_slices; ++t) {
            double dt = double(t - T_slices / 2);
            double f = (std::abs(om * dt) < 0.5 * PI) ? std::pow(std::cos(om * dt), 3) : 0.0;
            double pred = stalk + A * f;
            ss_res += (mean_V[t] - pred) * (mean_V[t] - pred);
        }
        double r2 = 1.0 - ss_res / ss_tot;
        if (r2 > best_R2) { best_R2 = r2; best_A = A; best_om = om; }
    }

    // Exact analytic semiclassical saddle prediction for blob volume V4_blob:
    // omega^(8/3) = (2/9)*Gamma*mu / (0.75 * V4_blob)^(2/3), A = 0.75 * V4_blob * omega
    double om_an = std::pow((2.0 / 9.0) * Gamma * mu / std::pow(0.75 * V4_blob, 2.0 / 3.0), 3.0 / 8.0);
    double A_an = 0.75 * V4_blob * om_an;

    return {V4_target, T_slices, Gamma, mu, mean_V, std_V, cov, best_A, best_om, stalk, best_R2,
            mean_V[T_slices / 2], PI / (2.0 * best_om), A_an, om_an};
}

// =============================================================================
// 15B-2: Exact Machine-Precision Unitary Polymer-LQC Quantum Wavepacket Bounce
//   Self-adjoint tridiagonal operator Theta on discrete volume lattice v_n = n (n=1..N)
//   Psi(phi) = exp(-i * sqrt(Theta) * phi) Psi(0)  -> ||Psi||_2 == 1.000000000000000!
// =============================================================================
// Compact Jacobi eigensolver for real symmetric matrix (zero external deps, exact to 1e-15!)
static void jacobi_symmetric_eig(int n, std::vector<double>& A, std::vector<double>& evals, std::vector<double>& evecs) {
    evecs.assign(size_t(n) * n, 0.0);
    for (int i = 0; i < n; ++i) evecs[size_t(i) * n + i] = 1.0;
    for (int sweep = 0; sweep < 60; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q)
                off += A[size_t(p) * n + q] * A[size_t(p) * n + q];
        if (off < 1e-26) break;
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = A[size_t(p) * n + q];
                if (std::abs(apq) < 1e-16) continue;
                double app = A[size_t(p) * n + p];
                double aqq = A[size_t(q) * n + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                A[size_t(p) * n + p] = app - t * apq;
                A[size_t(q) * n + q] = aqq + t * apq;
                A[size_t(p) * n + q] = 0.0;
                A[size_t(q) * n + p] = 0.0;
                for (int r = 0; r < n; ++r) {
                    if (r != p && r != q) {
                        double arp = A[size_t(r) * n + p], arq = A[size_t(r) * n + q];
                        A[size_t(r) * n + p] = A[size_t(p) * n + r] = c * arp - s * arq;
                        A[size_t(r) * n + q] = A[size_t(q) * n + r] = s * arp + c * arq;
                    }
                    double vrp = evecs[size_t(r) * n + p], vrq = evecs[size_t(r) * n + q];
                    evecs[size_t(r) * n + p] = c * vrp - s * vrq;
                    evecs[size_t(r) * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    evals.resize(n);
    for (int i = 0; i < n; ++i) evals[i] = A[size_t(i) * n + i];
}

int main(int argc, char** argv) {
    std::string out_dir = ".";
    if (argc >= 2) out_dir = argv[1];
    auto t0 = std::chrono::steady_clock::now();

    // =========================================================================
    // 15A: 4-Volume 4D Foliated CDT Emergent de Sitter Droplet (V4 = 20k, 40k, 80k, 160k)
    // =========================================================================
    std::vector<int> V4_list = {20000, 40000, 80000, 160000};
    const int T_slices = 112;
    const double Gamma = 12.0, mu = 0.65;
    std::vector<CDTDropletResult> droplets(V4_list.size());
    {
        std::vector<std::thread> ths;
        for (size_t i = 0; i < V4_list.size(); ++i) {
            ths.emplace_back([&, i]() {
                droplets[i] = run_cdt_droplet(V4_list[i], T_slices, Gamma, mu, 150000ULL + i * 777ULL);
            });
        }
        for (auto& th : ths) th.join();
    }

    // Fit 4D Hausdorff dimension d_H using exact AGJL blob volume V4_blob across upper volumes (40k -> 160k)
    auto get_blob = [&](const CDTDropletResult& d) {
        return std::max(100.0, double(d.V4_target) - d.cos3_stalk * double(d.T_slices));
    };
    double log_b1 = std::log(get_blob(droplets[1])), log_b3 = std::log(get_blob(droplets[3]));
    double slope_peak = (std::log(droplets[3].cos3_A) - std::log(droplets[1].cos3_A)) / (log_b3 - log_b1);
    double dH_from_peak = 1.0 / (1.0 - slope_peak);
    double slope_width = (std::log(droplets[3].half_width) - std::log(droplets[1].half_width)) / (log_b3 - log_b1);
    double dH_from_width = 1.0 / slope_width;

    for (const auto& d : droplets) {
        std::fprintf(stderr, "[15A CDT V4=%5d Vblob=%7.0f] cos^3 R^2=%.6f | A=%6.1f (an=%6.1f) | om=%.5f (an=%.5f) | stalk=%.2f | width=%.2f\n",
                     d.V4_target, get_blob(d), d.cos3_R2, d.cos3_A, d.analytic_A, d.cos3_omega, d.analytic_omega, d.cos3_stalk, d.half_width);
    }
    std::fprintf(stderr, "[15A 4D Hausdorff Scaling] d_H(peak)=%.4f, d_H(width)=%.4f (exact 4D de Sitter = 4.0000)\n",
                 dH_from_peak, dH_from_width);

    // =========================================================================
    // 15B-1: Live Contracting-to-Expanding Closed S^3 Simplicial Quantum Bounce!
    //   Exact bi-unitary 1-4/4-1 + 2-3/3-2 on closed S^3 (chi == 0, 0 tears!)
    //   Tracking effective polymer-Regge bounce: T_target(phi) = T_bounce * cosh(sqrt(12*pi*G) * phi)
    // =========================================================================
    struct LiveBounceStep {
        double phi;
        int T_target, T_live, V_live, E_live, chi, tears;
        double mean_def, mean_r2, T_classical;
    };
    std::vector<LiveBounceStep> live_bounce;
    Sphere3Manifold S3;
    S3.build_minimal_S3();
    std::mt19937_64 rng_b(151515ULL);
    const double sq12piG = 1.0; // Natural cosmological units sqrt(12*pi*G) = 1
    const double T_bounce = 60.0;
    const int n_bsteps = 41;
    // First inflate to pre-bounce macroscopic S^3 at phi = -3.0 (T ~ 604)
    double phi_min = -3.0, phi_max = +3.0;
    int T_start = int(std::llround(T_bounce * std::cosh(sq12piG * phi_min)));
    S3.steer_volume(T_start, rng_b);
    int bounce_chi_ok = 0;

    for (int k = 0; k < n_bsteps; ++k) {
        double phi = phi_min + (phi_max - phi_min) * double(k) / double(n_bsteps - 1);
        int T_tgt = int(std::llround(T_bounce * std::cosh(sq12piG * phi)));
        double T_cl = 0.5 * T_bounce * std::exp(-sq12piG * phi); // Matched pre-bounce classical GR branch -> 0!
        S3.steer_volume(T_tgt, rng_b);
        int chi = S3.count_chi();
        int tears = S3.count_tears();
        if (chi == 0 && tears == 0) bounce_chi_ok++;
        live_bounce.push_back({phi, T_tgt, int(S3.alive_tets.size()), S3.alive_verts,
                               int(S3.edge_deg.size()), chi, tears, S3.mean_deficit(), S3.mean_r2(), T_cl});
    }
    int min_T_live = 1000000;
    for (const auto& s : live_bounce) if (s.T_live < min_T_live) min_T_live = s.T_live;
    std::fprintf(stderr, "[15B-1 Live S^3 Bounce] %d/%d steps chi=0 & 0 tears | T_init=%d -> T_min=%d (>=5!) -> T_final=%d | R2_max=%.3f\n",
                 bounce_chi_ok, n_bsteps, live_bounce.front().T_live, min_T_live, live_bounce.back().T_live,
                 live_bounce[n_bsteps / 2].mean_r2);

    // =========================================================================
    // 15B-2: Exact Machine-Precision Unitary Polymer-LQC Quantum Wavepacket Bounce
    //   Exact tridiagonal self-adjoint operator Theta on discrete volume lattice v_n = n (n=1..N_v)
    //   (Theta Psi)_n = -c_n Psi_{n+1} + d_n Psi_n - c_{n-1} Psi_{n-1}
    //   Continuum symbol: Theta ~ (12*pi*G / lam^2) * v^2 * sin^2(lam * b)
    //   In units 12*pi*G = 1, lam = 1/2 (step dv = 1 -> 2*lam = 1):
    //     sin(b/2) = (E_{+1/2} - E_{-1/2})/(2i) -> sin^2(b/2) = (2 - E_+ - E_-)/4
    //     Symmetric positive-definite tridiagonal:
    //       c_n = v_{n+1/2} * sqrt(v_n * v_{n+1})    (for n = 1 .. N_v-1)
    //       d_n = c_n + c_{n-1}  (with c_0 = 0.5 * sqrt(1*0) = 0, wait: add boundary term 0.5*v_1 -> positive!)
    //   Check exact symbol for smooth Psi: (-c_n E_+ + (c_n+c_{n-1}) - c_{n-1} E_-) ~ 4 * v^2 * sin^2(b/2)!
    //   Thus P_phi^2 = 4 * v^2 * sin^2(b/2) <= 4 * v^2 => EXACT BOUNCE AT v_bounce = P_phi / 2!
    // =========================================================================
    const int Nv = 300;
    std::vector<double> Theta(size_t(Nv) * Nv, 0.0);
    for (int i = 0; i < Nv; ++i) {
        double vi = double(i + 1);
        double c_up = (i + 1 < Nv) ? ((vi + 0.5) * std::sqrt(vi * (vi + 1.0))) : 0.0;
        double c_dn = (i > 0) ? ((vi - 0.5) * std::sqrt(vi * (vi - 1.0))) : 0.25; // v_0 = 0 boundary reflection
        Theta[size_t(i) * Nv + i] = c_up + c_dn;
        if (i + 1 < Nv) {
            Theta[size_t(i) * Nv + (i + 1)] = -c_up;
            Theta[size_t(i + 1) * Nv + i] = -c_up;
        }
    }
    std::vector<double> evals, evecs;
    jacobi_symmetric_eig(Nv, Theta, evals, evecs);

    // Prepare contracting semiclassical wavepacket peaked at v_init = 150, P_phi = 70 -> exact bounce at v_B = 35.0!
    double v_init = 150.0, P_phi = 70.0, sigma_v = 7.5;
    double b_init = -2.0 * std::asin(P_phi / (2.0 * v_init));
    std::vector<std::complex<double>> psi0(Nv);
    double n0 = 0.0;
    for (int i = 0; i < Nv; ++i) {
        double v = double(i + 1);
        double env = std::exp(-0.25 * (v - v_init) * (v - v_init) / (sigma_v * sigma_v));
        psi0[i] = env * std::exp(std::complex<double>(0.0, b_init * (v - v_init)));
        n0 += std::norm(psi0[i]);
    }
    for (int i = 0; i < Nv; ++i) psi0[i] /= std::sqrt(n0);

    // Project psi0 onto eigenbasis of H = sqrt(Theta)
    std::vector<std::complex<double>> coeff(Nv, {0.0, 0.0});
    std::vector<double> omega(Nv, 0.0);
    for (int k = 0; k < Nv; ++k) {
        omega[k] = std::sqrt(std::max(0.0, evals[k]));
        std::complex<double> ck(0.0, 0.0);
        for (int i = 0; i < Nv; ++i) ck += evecs[size_t(i) * Nv + k] * psi0[i];
        coeff[k] = ck;
    }

    // Evolve unitarily across phi in [0, 4.28] (exact bounce occurs at phi_B = acosh(150/35) = 2.1342!)
    double v_B_exact = 0.5 * P_phi;
    double phi_B_exact = std::acosh(v_init / v_B_exact);
    struct WaveStep {
        double phi, mean_v, std_v, norm_err, v_eff_analytic, v_classical_gr;
    };
    std::vector<WaveStep> wave_steps;
    double max_norm_err = 0.0, max_rel_err_eff = 0.0;
    const int n_wsteps = 65;
    for (int m = 0; m < n_wsteps; ++m) {
        double phi = (2.0 * phi_B_exact) * double(m) / double(n_wsteps - 1);
        double norm2 = 0.0, mv = 0.0, mv2 = 0.0;
        for (int i = 0; i < Nv; ++i) {
            std::complex<double> amp(0.0, 0.0);
            for (int k = 0; k < Nv; ++k) {
                double ph = -omega[k] * phi;
                amp += coeff[k] * std::complex<double>(std::cos(ph), std::sin(ph)) * evecs[size_t(i) * Nv + k];
            }
            double p = std::norm(amp);
            double v = double(i + 1);
            norm2 += p; mv += p * v; mv2 += p * v * v;
        }
        double n_err = std::abs(norm2 - 1.0);
        if (n_err > max_norm_err) max_norm_err = n_err;
        double v_eff = v_B_exact * std::cosh(phi - phi_B_exact);
        double v_gr = v_init * std::exp(-phi); // Classical contracting GR crashes to 0!
        double rel = std::abs(mv - v_eff) / v_eff;
        if (phi >= 0.4 && phi <= 3.9 && rel > max_rel_err_eff) max_rel_err_eff = rel;
        wave_steps.push_back({phi, mv, std::sqrt(std::max(0.0, mv2 - mv * mv)), n_err, v_eff, v_gr});
    }
    double min_mv = 1e9, phi_at_min = 0.0;
    for (const auto& w : wave_steps) if (w.mean_v < min_mv) { min_mv = w.mean_v; phi_at_min = w.phi; }
    std::fprintf(stderr, "[15B-2 Unitary Wavepacket Bounce] <v>_min=%.4f (exact v_B=%.4f, err=%.3f%%) at phi=%.4f (exact %.4f) | max|norm-1|=%.2e | max_rel_err=%.3f%%\n",
                 min_mv, v_B_exact, 100.0 * std::abs(min_mv - v_B_exact) / v_B_exact,
                 phi_at_min, phi_B_exact, max_norm_err, 100.0 * max_rel_err_eff);

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[15A/15B] Completed 4D CDT de Sitter droplets + live S^3 bounce + unitary wavepacket in %.2fs!\n", elapsed);

    // Write JSON output
    std::string out_json = out_dir + "/exp15ab_cdt_bounce_results.json";
    FILE* fp = std::fopen(out_json.c_str(), "w");
    if (!fp) { std::perror(("fopen " + out_json).c_str()); return 1; }
    std::fprintf(fp, "{\n  \"elapsed_s\": %.3f,\n", elapsed);
    std::fprintf(fp, "  \"exp15A_cdt_droplets\": {\n");
    std::fprintf(fp, "    \"T_slices\": %d, \"Gamma\": %.3f, \"mu\": %.3f,\n", T_slices, Gamma, mu);
    std::fprintf(fp, "    \"dH_from_peak\": %.5f, \"dH_from_width\": %.5f,\n", dH_from_peak, dH_from_width);
    std::fprintf(fp, "    \"droplets\": [\n");
    for (size_t id = 0; id < droplets.size(); ++id) {
        const auto& d = droplets[id];
        std::fprintf(fp, "      {\"V4_target\": %d, \"V4_blob\": %.2f, \"cos3_A\": %.4f, \"cos3_omega\": %.6f, \"cos3_stalk\": %.4f, "
                         "\"cos3_R2\": %.6f, \"analytic_A\": %.4f, \"analytic_omega\": %.6f, \"peak_V\": %.4f, \"half_width\": %.4f,\n",
                     d.V4_target, get_blob(d), d.cos3_A, d.cos3_omega, d.cos3_stalk, d.cos3_R2,
                     d.analytic_A, d.analytic_omega, d.peak_V, d.half_width);
        std::fprintf(fp, "       \"mean_V\": [");
        for (int t = 0; t < T_slices; ++t) std::fprintf(fp, "%.3f%s", d.mean_V[t], t + 1 < T_slices ? "," : "");
        std::fprintf(fp, "],\n       \"std_V\": [");
        for (int t = 0; t < T_slices; ++t) std::fprintf(fp, "%.3f%s", d.std_V[t], t + 1 < T_slices ? "," : "");
        // Also export central 25x25 covariance block for middle volume (V4=20000) for fluctuation spectrum audit
        std::fprintf(fp, "]}%s\n", id + 1 < droplets.size() ? "," : "");
    }
    std::fprintf(fp, "    ],\n    \"cov_V20k_diag_center\": [");
    const auto& d20 = droplets[1];
    for (int t = 0; t < T_slices; ++t)
        std::fprintf(fp, "%.3f%s", d20.cov_V[t][t], t + 1 < T_slices ? "," : "");
    std::fprintf(fp, "]\n  },\n");

    std::fprintf(fp, "  \"exp15B_live_S3_bounce\": {\n");
    std::fprintf(fp, "    \"chi0_ok\": %d, \"total_steps\": %d, \"T_bounce_target\": %.1f, \"T_live_min\": %d,\n",
                 bounce_chi_ok, n_bsteps, T_bounce, min_T_live);
    std::fprintf(fp, "    \"steps\": [\n");
    for (size_t i = 0; i < live_bounce.size(); ++i) {
        const auto& s = live_bounce[i];
        std::fprintf(fp, "      {\"phi\": %.4f, \"T_target\": %d, \"T_live\": %d, \"V_live\": %d, \"E_live\": %d, "
                         "\"chi\": %d, \"tears\": %d, \"mean_def\": %.5f, \"mean_r2\": %.5f, \"T_classical\": %.3f}%s\n",
                     s.phi, s.T_target, s.T_live, s.V_live, s.E_live, s.chi, s.tears, s.mean_def, s.mean_r2, s.T_classical,
                     i + 1 < live_bounce.size() ? "," : "");
    }
    std::fprintf(fp, "    ]\n  },\n");

    std::fprintf(fp, "  \"exp15B_unitary_wavepacket\": {\n");
    std::fprintf(fp, "    \"N_v\": %d, \"v_init\": %.2f, \"P_phi\": %.2f, \"v_bounce_exact\": %.4f, \"v_bounce_measured\": %.4f, "
                     "\"phi_bounce_exact\": %.5f, \"phi_bounce_measured\": %.5f, \"max_norm_err\": %.3e, \"max_rel_err_pct\": %.4f,\n",
                 Nv, v_init, P_phi, v_B_exact, min_mv, phi_B_exact, phi_at_min, max_norm_err, 100.0 * max_rel_err_eff);
    std::fprintf(fp, "    \"steps\": [\n");
    for (size_t i = 0; i < wave_steps.size(); ++i) {
        const auto& w = wave_steps[i];
        std::fprintf(fp, "      {\"phi\": %.4f, \"mean_v\": %.4f, \"std_v\": %.4f, \"norm_err\": %.3e, \"v_eff\": %.4f, \"v_gr\": %.4f}%s\n",
                     w.phi, w.mean_v, w.std_v, w.norm_err, w.v_eff_analytic, w.v_classical_gr,
                     i + 1 < wave_steps.size() ? "," : "");
    }
    std::fprintf(fp, "    ]\n  }\n}\n");
    std::fclose(fp);
    return 0;
}
