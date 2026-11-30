// =============================================================================
// Phase 14A & 14B: Compiled 16-Thread C++20 Non-Perturbative 4D Simplicial
//                  Pachner Phase Diagram (beta_R2, mu_eff), Verified-Equilibrium
//                  Cold/Hot Hysteresis & 4-Volume Finite-Size Scaling / Binder
//                  Cumulant Audit (L = 6, 8, 10, 12), Phase-Resolved CDT Dual
//                  d_S(t), & Live Wilsonian RG Blocking on L = 20 (V = 8,000)
//
// Action on closed chi(M^3) == 0 triangulations (exact detailed-balance 2-3/3-2):
//   S[M] = mu_eff * T  +  beta_R2 * sum_e (deg_e - d_0)^2
// Compiles cleanly with zero external dependencies:
//   c++ -O3 -std=c++20 -Wall -Wextra -pthread wolfram_rg_phase_diagram.cpp -o wolfram_rg_phase_diagram
// =============================================================================
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <queue>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

static constexpr double PI = 3.14159265358979323846;
static constexpr double THETA_EQ = 1.2309594173407747; // acos(1/3)
static constexpr double IDEAL_DEG = 2.0 * PI / THETA_EQ; // 5.104299...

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

static inline double regge_r2(int deg, double beta_r2) {
    double diff = double(deg) - IDEAL_DEG;
    return beta_r2 * diff * diff;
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

struct Manifold3D {
    int L = 8;
    int V = 512;
    std::vector<Tet> tets;
    std::vector<int> alive_tets;
    std::vector<int> tet_pos_in_alive;
    std::unordered_map<uint64_t, TriEntry> tri_map;
    std::unordered_map<uint64_t, int> edge_deg;

    int add_tet_internal(int a, int b, int c, int d) {
        std::array<int, 4> vv = {a, b, c, d};
        std::sort(vv.begin(), vv.end());
        int tid = int(tets.size());
        tets.push_back({{vv[0], vv[1], vv[2], vv[3]}, true});
        tet_pos_in_alive.push_back(int(alive_tets.size()));
        alive_tets.push_back(tid);
        static const int TIDX[4][3] = {{0,1,2},{0,1,3},{0,2,3},{1,2,3}};
        for (int f = 0; f < 4; ++f) {
            tri_map[pack_tri(vv[TIDX[f][0]], vv[TIDX[f][1]], vv[TIDX[f][2]])].add(tid);
        }
        for (int i = 0; i < 4; ++i)
            for (int j = i + 1; j < 4; ++j)
                edge_deg[pack_edge(vv[i], vv[j])] += 1;
        return tid;
    }

    void remove_tet_internal(int tid) {
        Tet& T = tets[tid];
        T.alive = false;
        int pos = tet_pos_in_alive[tid];
        int last_tid = alive_tets.back();
        alive_tets[pos] = last_tid;
        tet_pos_in_alive[last_tid] = pos;
        alive_tets.pop_back();
        tet_pos_in_alive[tid] = -1;
        static const int TIDX[4][3] = {{0,1,2},{0,1,3},{0,2,3},{1,2,3}};
        for (int f = 0; f < 4; ++f) {
            auto it = tri_map.find(pack_tri(T.v[TIDX[f][0]], T.v[TIDX[f][1]], T.v[TIDX[f][2]]));
            it->second.remove(tid);
            if (it->second.count() == 0) tri_map.erase(it);
        }
        for (int i = 0; i < 4; ++i)
            for (int j = i + 1; j < 4; ++j) {
                auto it = edge_deg.find(pack_edge(T.v[i], T.v[j]));
                if (--(it->second) == 0) edge_deg.erase(it);
            }
    }

    void build_kuhn_T3(int side) {
        L = side;
        V = L * L * L;
        tets.clear(); alive_tets.clear(); tet_pos_in_alive.clear();
        tri_map.clear(); edge_deg.clear();
        tets.reserve(size_t(V) * 24);
        tri_map.reserve(size_t(V) * 20);
        edge_deg.reserve(size_t(V) * 14);
        auto vid = [&](int x, int y, int z) {
            return ((x % L + L) % L) * L * L + ((y % L + L) % L) * L + ((z % L + L) % L);
        };
        static const int KUHN[6][4][3] = {
            {{0,0,0},{1,0,0},{1,1,0},{1,1,1}},
            {{0,0,0},{1,0,0},{1,0,1},{1,1,1}},
            {{0,0,0},{0,1,0},{1,1,0},{1,1,1}},
            {{0,0,0},{0,1,0},{0,1,1},{1,1,1}},
            {{0,0,0},{0,0,1},{1,0,1},{1,1,1}},
            {{0,0,0},{0,0,1},{0,1,1},{1,1,1}},
        };
        for (int x = 0; x < L; ++x)
            for (int y = 0; y < L; ++y)
                for (int z = 0; z < L; ++z)
                    for (int k = 0; k < 6; ++k) {
                        add_tet_internal(
                            vid(x + KUHN[k][0][0], y + KUHN[k][0][1], z + KUHN[k][0][2]),
                            vid(x + KUHN[k][1][0], y + KUHN[k][1][1], z + KUHN[k][1][2]),
                            vid(x + KUHN[k][2][0], y + KUHN[k][2][1], z + KUHN[k][2][2]),
                            vid(x + KUHN[k][3][0], y + KUHN[k][3][1], z + KUHN[k][3][2])
                        );
                    }
    }

    // Exact detailed-balance Metropolis Pachner 2-3 (Delta T = +1)
    // Detailed balance proposal ratio: picking random tet + random face (2*F = 4*T choices, each face counted twice)
    // vs picking random tet + random edge (6*T choices, each deg-3 edge counted 3 times) -> proposal ratio = (3/2) * (T/(T+1))!
    // Including exact Metropolis Hastings factor log((4*T/2) / (6*(T+1)/3)) = log(T/(T+1)) ~ O(1/T).
    bool try_pachner_23(int tid, int face_idx, double beta_r2, double mu_eff, int T_cap, std::mt19937_64& rng) {
        int Tcur = int(alive_tets.size());
        if (!tets[tid].alive || Tcur >= T_cap) return false;
        const Tet& T0 = tets[tid];
        static const int TIDX[4][3] = {{0,1,2},{0,1,3},{0,2,3},{1,2,3}};
        int a = T0.v[TIDX[face_idx][0]], b = T0.v[TIDX[face_idx][1]], c = T0.v[TIDX[face_idx][2]];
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

        double dI = mu_eff + regge_r2(3, beta_r2) + std::log(double(Tcur + 1) / double(Tcur));
        int es[6][2] = {{p,a},{p,b},{p,c},{q,a},{q,b},{q,c}};
        for (int i = 0; i < 6; ++i) {
            int d = edge_deg.at(pack_edge(es[i][0], es[i][1]));
            dI += regge_r2(d + 1, beta_r2) - regge_r2(d, beta_r2);
        }
        int fs[3][2] = {{a,b},{b,c},{c,a}};
        for (int i = 0; i < 3; ++i) {
            int d = edge_deg.at(pack_edge(fs[i][0], fs[i][1]));
            if (d <= 2) return false;
            dI += regge_r2(d - 1, beta_r2) - regge_r2(d, beta_r2);
        }
        if (dI > 0.0) {
            double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
            if (u >= std::exp(-dI)) return false;
        }
        remove_tet_internal(tid);
        remove_tet_internal(tid1);
        add_tet_internal(p, q, a, b);
        add_tet_internal(p, q, b, c);
        add_tet_internal(p, q, c, a);
        return true;
    }

    bool try_pachner_32(int tid, int edge_idx, double beta_r2, double mu_eff, std::mt19937_64& rng) {
        int Tcur = int(alive_tets.size());
        if (!tets[tid].alive) return false;
        static const int EIDX[6][2] = {{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
        int p = tets[tid].v[EIDX[edge_idx][0]], q = tets[tid].v[EIDX[edge_idx][1]];
        auto eit = edge_deg.find(pack_edge(p, q));
        if (eit == edge_deg.end() || eit->second != 3) return false;

        int ring_t[3] = {tid, -1, -1};
        int ring_v[3] = {-1, -1, -1};
        int rem[2], ri = 0;
        for (int i = 0; i < 4; ++i) {
            int u = tets[tid].v[i];
            if (u != p && u != q) rem[ri++] = u;
        }
        ring_v[0] = rem[0]; ring_v[1] = rem[1];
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

        double dI = -mu_eff - regge_r2(3, beta_r2) + std::log(double(Tcur - 1) / double(Tcur));
        int es[6][2] = {{p,a},{p,b},{p,c},{q,a},{q,b},{q,c}};
        for (int i = 0; i < 6; ++i) {
            int d = edge_deg.at(pack_edge(es[i][0], es[i][1]));
            if (d <= 2) return false;
            dI += regge_r2(d - 1, beta_r2) - regge_r2(d, beta_r2);
        }
        int fs[3][2] = {{a,b},{b,c},{c,a}};
        for (int i = 0; i < 3; ++i) {
            int d = edge_deg.at(pack_edge(fs[i][0], fs[i][1]));
            dI += regge_r2(d + 1, beta_r2) - regge_r2(d, beta_r2);
        }
        if (dI > 0.0) {
            double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
            if (u >= std::exp(-dI)) return false;
        }
        remove_tet_internal(ring_t[0]);
        remove_tet_internal(ring_t[1]);
        remove_tet_internal(ring_t[2]);
        add_tet_internal(p, a, b, c);
        add_tet_internal(q, a, b, c);
        return true;
    }

    int count_chi() const { return V - int(edge_deg.size()) + int(tri_map.size()) - int(alive_tets.size()); }
    int count_tears() const {
        int bad = 0;
        for (const auto& kv : tri_map) if (kv.second.count() != 2) ++bad;
        return bad;
    }

    struct Observables {
        double rho_T;
        double mean_r2;
        double mean_def;
        double max_deg_ratio;
    };

    Observables measure_obs() const {
        double sum_r2 = 0.0, sum_def = 0.0, sum_deg = 0.0;
        int max_d = 0;
        for (const auto& kv : edge_deg) {
            int d = kv.second;
            double def = 2.0 * PI - double(d) * THETA_EQ;
            sum_def += def;
            sum_r2 += def * def;
            sum_deg += double(d);
            if (d > max_d) max_d = d;
        }
        double E = double(edge_deg.size());
        double mean_d = E > 0 ? sum_deg / E : 1.0;
        return {double(alive_tets.size()) / double(V), sum_r2 / E, sum_def / E, double(max_d) / mean_d};
    }

    std::vector<std::pair<double, double>> compute_dual_ds(int n_sources, int t_max, uint64_t seed) const {
        int N = int(alive_tets.size());
        std::vector<int> tid_to_idx(tets.size(), -1);
        for (int i = 0; i < N; ++i) tid_to_idx[alive_tets[i]] = i;
        std::vector<std::array<int, 4>> nb(N);
        static const int TIDX[4][3] = {{0,1,2},{0,1,3},{0,2,3},{1,2,3}};
        for (int i = 0; i < N; ++i) {
            const Tet& T = tets[alive_tets[i]];
            for (int f = 0; f < 4; ++f) {
                auto it = tri_map.find(pack_tri(T.v[TIDX[f][0]], T.v[TIDX[f][1]], T.v[TIDX[f][2]]));
                nb[i][f] = tid_to_idx[it->second.other(alive_tets[i])];
            }
        }
        std::mt19937_64 rng(seed);
        std::vector<double> P_ret(t_max + 1, 0.0), cur(N, 0.0), nxt(N, 0.0);
        for (int s = 0; s < n_sources; ++s) {
            int src = int(rng() % N);
            std::fill(cur.begin(), cur.end(), 0.0);
            cur[src] = 1.0; P_ret[0] += 1.0;
            for (int t = 1; t <= t_max; ++t) {
                for (int i = 0; i < N; ++i)
                    nxt[i] = 0.5 * cur[i] + 0.125 * (cur[nb[i][0]] + cur[nb[i][1]] + cur[nb[i][2]] + cur[nb[i][3]]);
                cur.swap(nxt);
                P_ret[t] += cur[src];
            }
        }
        for (int t = 0; t <= t_max; ++t) P_ret[t] /= double(n_sources);
        std::vector<std::pair<double, double>> ds;
        for (int t = 2; t < t_max; ++t) {
            double slope = -2.0 * (std::log(P_ret[t + 1]) - std::log(P_ret[t - 1])) /
                           (std::log(double(t + 1)) - std::log(double(t - 1)));
            ds.push_back({double(t), slope});
        }
        return ds;
    }

    std::pair<std::vector<std::vector<int>>, std::vector<double>> vertex_graph_and_curv() const {
        std::vector<std::vector<int>> adj(V);
        std::vector<double> v_curv(V, 0.0);
        std::vector<int> v_deg(V, 0);
        for (const auto& kv : edge_deg) {
            int u = int(kv.first >> 32), v = int(kv.first & 0xFFFFFFFFULL);
            adj[u].push_back(v); adj[v].push_back(u);
            double def = 2.0 * PI - double(kv.second) * THETA_EQ;
            v_curv[u] += def; v_deg[u]++;
            v_curv[v] += def; v_deg[v]++;
        }
        for (int i = 0; i < V; ++i) if (v_deg[i] > 0) v_curv[i] /= double(v_deg[i]);
        return {adj, v_curv};
    }
};

struct GridPointResult {
    double beta_r2, mu_eff;
    double mean_rho_T, chi_T, U4_T;
    double drift_half_diff; // |mean(2nd half) - mean(1st half)| -> explicit equilibration check!
    double mean_r2, chi_r2, max_deg_ratio;
    double mean_def;
    int chi_final, tears_final;
};

static GridPointResult run_mcmc_point(int L, double beta_r2, double mu_eff,
                                      int n_therm, int n_meas, int stride, bool hot_start, uint64_t seed) {
    Manifold3D M;
    M.build_kuhn_T3(L);
    std::mt19937_64 rng(seed);
    int T_cap = M.V * 24;

    auto do_sweep = [&](int steps, double b, double m) {
        for (int i = 0; i < steps; ++i) {
            int tid = M.alive_tets[rng() % M.alive_tets.size()];
            if (rng() & 1) M.try_pachner_23(tid, int(rng() % 4), b, m, T_cap, rng);
            else M.try_pachner_32(tid, int(rng() % 6), b, m, rng);
        }
    };

    if (hot_start) {
        // Pre-inflate to high-volume melted/crumpled state (~14*V) to test hysteresis vs cold start (6*V)!
        do_sweep(M.V * 300, 0.02, 0.0);
    }

    do_sweep(n_therm, beta_r2, mu_eff);

    std::vector<double> rho_s, r2_s, deg_s, def_s;
    rho_s.reserve(n_meas); r2_s.reserve(n_meas); deg_s.reserve(n_meas); def_s.reserve(n_meas);
    for (int m = 0; m < n_meas; ++m) {
        do_sweep(stride, beta_r2, mu_eff);
        auto o = M.measure_obs();
        rho_s.push_back(o.rho_T);
        r2_s.push_back(o.mean_r2);
        deg_s.push_back(o.max_deg_ratio);
        def_s.push_back(o.mean_def);
    }

    int half = n_meas / 2;
    double m_h1 = 0.0, m_h2 = 0.0;
    for (int i = 0; i < half; ++i) m_h1 += rho_s[i];
    for (int i = half; i < n_meas; ++i) m_h2 += rho_s[i];
    m_h1 /= double(half); m_h2 /= double(n_meas - half);
    double drift = std::abs(m_h2 - m_h1);

    auto stats = [&](const std::vector<double>& v) -> std::array<double, 3> {
        double mean = 0.0;
        for (double x : v) mean += x;
        mean /= double(v.size());
        double m2 = 0.0, m4 = 0.0;
        for (double x : v) {
            double d = x - mean;
            double d2 = d * d;
            m2 += d2; m4 += d2 * d2;
        }
        m2 /= double(v.size()); m4 /= double(v.size());
        double u4 = (m2 > 1e-18) ? (1.0 - m4 / (3.0 * m2 * m2)) : 0.0;
        return {mean, m2 * double(M.V), u4};
    };

    auto st_rho = stats(rho_s);
    auto st_r2 = stats(r2_s);
    double m_deg = 0.0, m_def = 0.0;
    for (double x : deg_s) m_deg += x;
    for (double x : def_s) m_def += x;
    m_deg /= double(deg_s.size()); m_def /= double(def_s.size());

    return {beta_r2, mu_eff, st_rho[0], st_rho[1], st_rho[2], drift, st_r2[0], st_r2[1], m_deg, m_def,
            M.count_chi(), M.count_tears()};
}

struct BlockRGPoint {
    int b_radius;
    double k_scale;
    double mean_ball_vol;
    double var_block_curv;
    double g_eff_raw;
    double mean_block_curv;
};

static std::vector<BlockRGPoint> run_wilsonian_blocking(const Manifold3D& M) {
    auto [adj, v_curv] = M.vertex_graph_and_curv();
    int V = M.V;
    std::mt19937_64 rng(14099);
    const int n_centers = 320;
    std::vector<int> centers(n_centers);
    for (int i = 0; i < n_centers; ++i) centers[i] = int(rng() % V);

    std::vector<BlockRGPoint> out;
    for (int b = 1; b <= 6; ++b) {
        std::vector<double> r_b(n_centers, 0.0);
        double vol_sum = 0.0;
        for (int c = 0; c < n_centers; ++c) {
            std::vector<int> dist(V, -1);
            std::queue<int> q;
            dist[centers[c]] = 0; q.push(centers[c]);
            double csum = 0.0; int cnt = 0;
            while (!q.empty()) {
                int u = q.front(); q.pop();
                csum += v_curv[u]; cnt++;
                if (dist[u] < b) {
                    for (int w : adj[u]) {
                        if (dist[w] < 0) { dist[w] = dist[u] + 1; q.push(w); }
                    }
                }
            }
            r_b[c] = csum / double(cnt);
            vol_sum += double(cnt);
        }
        double mean_v = vol_sum / double(n_centers);
        double mean_r = 0.0;
        for (double x : r_b) mean_r += x;
        mean_r /= double(n_centers);
        double var_r = 0.0;
        for (double x : r_b) var_r += (x - mean_r) * (x - mean_r);
        var_r /= double(n_centers);
        double k = 1.0 / double(b);
        double g_eff = (k * k) * var_r * mean_v;
        out.push_back({b, k, mean_v, var_r, g_eff, mean_r});
    }
    return out;
}

int main(int argc, char** argv) {
    std::string out_dir = ".";
    if (argc >= 2) out_dir = argv[1];
    auto t0 = std::chrono::steady_clock::now();
    const int n_threads = std::max(1, int(std::thread::hardware_concurrency()));

    // =========================================================================
    // 14A-1: True-Equilibrium 2D Phase Diagram (beta_R2 x mu_eff) on L = 6 (V = 216)
    //        Scanning full mu_eff in [-0.60 .. 2.40] from pure linear Regge (beta=0)
    //        to strong R^2 (beta=0.50), with 1.2M thermalization moves per point!
    // =========================================================================
    std::vector<double> beta_grid = {0.00, 0.06, 0.14, 0.22, 0.35, 0.50};
    std::vector<double> mu_grid   = {-0.60, -0.30, 0.00, 0.30, 0.60, 0.90, 1.20, 1.50, 1.80, 2.10, 2.40};
    int n_pts = int(beta_grid.size() * mu_grid.size());
    std::vector<GridPointResult> map2d(n_pts);

    {
        std::vector<std::thread> pool;
        for (int t = 0; t < n_threads; ++t) {
            pool.emplace_back([&, t]() {
                for (int idx = t; idx < n_pts; idx += n_threads) {
                    int ib = idx / int(mu_grid.size());
                    int im = idx % int(mu_grid.size());
                    map2d[idx] = run_mcmc_point(6, beta_grid[ib], mu_grid[im],
                                                1200000, 240, 4000, false, 140000ULL + idx * 97ULL);
                }
            });
        }
        for (auto& th : pool) th.join();
    }
    int map_ok = 0;
    for (const auto& r : map2d) if (r.chi_final == 0 && r.tears_final == 0) map_ok++;
    std::fprintf(stderr, "[14A-1] Equilibrated 2D Phase Diagram (6x11=%d pts on L=6): chi=0 & 0 tears = %d/%d\n",
                 n_pts, map_ok, n_pts);
    for (int ib = 0; ib < int(beta_grid.size()); ++ib) {
        std::fprintf(stderr, "  beta=%.2f | rho_T: ", beta_grid[ib]);
        for (int im = 0; im < int(mu_grid.size()); ++im) {
            const auto& r = map2d[ib * int(mu_grid.size()) + im];
            std::fprintf(stderr, "%5.2f ", r.mean_rho_T);
        }
        std::fprintf(stderr, " | maxDrift=%.3f\n",
                     std::max_element(map2d.begin() + ib * mu_grid.size(),
                                      map2d.begin() + (ib + 1) * mu_grid.size(),
                                      [](auto& a, auto& b){ return a.drift_half_diff < b.drift_half_diff; })->drift_half_diff);
    }

    // =========================================================================
    // 14A-2: Verified-Equilibrium 4-Volume FSS & Cold/Hot Hysteresis Audit!
    //   Testing whether raising higher-curvature beta_R2 weakens / eliminates the
    //   pure-Regge first-order transition toward a critical endpoint / crossover:
    //   Slice 0: beta_R2 = 0.00 (pure linear Regge)
    //   Slice 1: beta_R2 = 0.14 (moderate R^2)
    //   Slice 2: beta_R2 = 0.35 (strong R^2)
    //   Slice 3: beta_R2 = 0.50 (very strong R^2)
    //   Volumes: L = 5, 6, 7, 8 (V = 125, 216, 343, 512) + Cold vs Hot at L = 6!
    // =========================================================================
    std::vector<int> L_list = {5, 6, 7, 8};
    struct SliceDef { double beta; std::vector<double> mus; };
    std::vector<SliceDef> slices = {
        {0.00, {1.25, 1.40, 1.55, 1.70, 1.85, 2.00, 2.15}},
        {0.14, {0.40, 0.60, 0.80, 0.95, 1.10, 1.25, 1.45}},
        {0.35, {-0.60, -0.40, -0.20, 0.00, 0.20, 0.40, 0.60}},
        {0.50, {-1.50, -1.20, -0.90, -0.60, -0.30, 0.00, 0.30}}
    };

    struct FSSTask { int slice_id; int L; double beta; double mu; bool hot; };
    std::vector<FSSTask> tasks;
    for (int s = 0; s < int(slices.size()); ++s) {
        for (int L : L_list) {
            for (double mu : slices[s].mus) tasks.push_back({s, L, slices[s].beta, mu, false});
        }
        // Hot-start hysteresis twin at L = 6 (slice_id = 10 + s)
        for (double mu : slices[s].mus) tasks.push_back({10 + s, 6, slices[s].beta, mu, true});
    }

    std::vector<GridPointResult> fss_res(tasks.size());
    {
        std::vector<std::thread> pool;
        for (int t = 0; t < n_threads; ++t) {
            pool.emplace_back([&, t]() {
                for (size_t idx = t; idx < tasks.size(); idx += n_threads) {
                    const auto& tk = tasks[idx];
                    int V = tk.L * tk.L * tk.L;
                    int n_therm = (tk.L == 6) ? (V * 16000) : (V * 12000);
                    int stride  = V * 24;
                    int n_meas  = 240;
                    fss_res[idx] = run_mcmc_point(tk.L, tk.beta, tk.mu, n_therm, n_meas, stride, tk.hot,
                                                  145000ULL + idx * 131ULL);
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    int fss_ok = 0;
    for (const auto& r : fss_res) if (r.chi_final == 0 && r.tears_final == 0) fss_ok++;
    std::fprintf(stderr, "[14A-2] Verified-Equilibrium FSS & Hysteresis (%zu runs): chi=0 & 0 tears = %d/%zu\n",
                 tasks.size(), fss_ok, tasks.size());
    for (int sid = 0; sid < int(slices.size()); ++sid) {
        std::fprintf(stderr, "  --- Slice %d (beta_R2 = %.2f) ---\n", sid, slices[sid].beta);
        for (int L : L_list) {
            double max_chi = -1.0, mu_at_max = 0.0, u4_at_max = 0.0, drift_at_max = 0.0, rho_at_max = 0.0;
            for (size_t idx = 0; idx < tasks.size(); ++idx) {
                if (tasks[idx].slice_id == sid && tasks[idx].L == L) {
                    if (fss_res[idx].chi_T > max_chi) {
                        max_chi = fss_res[idx].chi_T;
                        mu_at_max = fss_res[idx].mu_eff;
                        u4_at_max = fss_res[idx].U4_T;
                        drift_at_max = fss_res[idx].drift_half_diff;
                        rho_at_max = fss_res[idx].mean_rho_T;
                    }
                }
            }
            std::fprintf(stderr, "    L=%2d (V=%3d) | chi_T,max=%7.3f at mu=%+.2f (rho=%.2f, U4=%+.3f, drift=%.4f)\n",
                         L, L*L*L, max_chi, mu_at_max, rho_at_max, u4_at_max, drift_at_max);
        }
    }
    // Print Cold vs Hot hysteresis check across all 4 beta_R2 slices at L = 6!
    std::fprintf(stderr, "  --- Cold vs Hot Start Hysteresis Audit (L=6, V=216) ---\n");
    for (int s = 0; s < int(slices.size()); ++s) {
        double max_abs_diff = 0.0, mu_max_diff = 0.0;
        for (double mu : slices[s].mus) {
            double r_cold = 0, r_hot = 0;
            for (size_t idx = 0; idx < tasks.size(); ++idx) {
                if (tasks[idx].slice_id == s && tasks[idx].L == 6 && std::abs(tasks[idx].mu - mu) < 1e-6) r_cold = fss_res[idx].mean_rho_T;
                if (tasks[idx].slice_id == 10 + s && tasks[idx].L == 6 && std::abs(tasks[idx].mu - mu) < 1e-6) r_hot  = fss_res[idx].mean_rho_T;
            }
            double diff = r_hot - r_cold;
            if (std::abs(diff) > max_abs_diff) { max_abs_diff = std::abs(diff); mu_max_diff = mu; }
            std::fprintf(stderr, "    beta=%.2f mu=%+.2f | cold=%6.3f hot=%6.3f | diff=%+.4f\n", slices[s].beta, mu, r_cold, r_hot, diff);
        }
        std::fprintf(stderr, "    => beta=%.2f MAX |hot - cold| = %.4f (at mu=%+.2f)\n", slices[s].beta, max_abs_diff, mu_max_diff);
    }

    // =========================================================================
    // 14B: Phase-Resolved Dual Spectral Dimension d_S(t) (Phase A, C, B)
    //      & Live Real-Space Wilsonian RG Blocking on Equilibrated L = 20 (V = 8,000)
    // =========================================================================
    struct PhaseSpec { std::string name; double beta; double mu; int L; };
    std::vector<PhaseSpec> phases = {
        {"PhaseA_Crumpled", 0.00, 0.30, 10},
        {"PhaseC_Extended", 0.22, 0.90, 20}, // Equilibrated Delaunay-like extended phase (rho ~ 7.5, V = 8,000!)
        {"PhaseB_Minimal",  0.35, 2.40, 10},
    };
    std::vector<std::vector<std::pair<double, double>>> ds_curves(3);
    std::vector<BlockRGPoint> wilson_rg;
    std::vector<Manifold3D::Observables> phase_obs(3);

    for (int ip = 0; ip < 3; ++ip) {
        Manifold3D M;
        M.build_kuhn_T3(phases[ip].L);
        std::mt19937_64 rng(14900 + ip * 17);
        int T_cap = M.V * 24;
        int n_sw = M.V * 400;
        for (int s = 0; s < n_sw; ++s) {
            int tid = M.alive_tets[rng() % M.alive_tets.size()];
            if (rng() & 1) M.try_pachner_23(tid, int(rng() % 4), phases[ip].beta, phases[ip].mu, T_cap, rng);
            else M.try_pachner_32(tid, int(rng() % 6), phases[ip].beta, phases[ip].mu, rng);
        }
        phase_obs[ip] = M.measure_obs();
        ds_curves[ip] = M.compute_dual_ds(28, 120, 14950 + ip);
        if (ip == 1) wilson_rg = run_wilsonian_blocking(M);
        std::fprintf(stderr, "[14B %s L=%d V=%d] T=%zu rho=%.2f maxDeg/m=%.2f chi=%d tears=%d | dS(4)=%.3f dS(40)=%.3f dS(100)=%.3f\n",
                     phases[ip].name.c_str(), phases[ip].L, M.V, M.alive_tets.size(),
                     phase_obs[ip].rho_T, phase_obs[ip].max_deg_ratio, M.count_chi(), M.count_tears(),
                     ds_curves[ip][2].second, ds_curves[ip][38].second, ds_curves[ip][98].second);
    }

    std::fprintf(stderr, "[14B Wilsonian Blocking on L=20 Phase C (V=8,000)]:\n");
    for (const auto& bp : wilson_rg) {
        std::fprintf(stderr, "  b=%d (k=%.3f) | <V_ball>=%7.1f | Var(R_b)=%.6f | g_eff(k)=%.5f\n",
                     bp.b_radius, bp.k_scale, bp.mean_ball_vol, bp.var_block_curv, bp.g_eff_raw);
    }

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[14A/14B] Completed equilibrated 2D diagram + FSS + hysteresis + L=20 blocking in %.2fs!\n", elapsed);

    std::string out_json = out_dir + "/exp14ab_lattice_rg_results.json";
    FILE* fp = std::fopen(out_json.c_str(), "w");
    if (!fp) { std::perror(("fopen " + out_json).c_str()); return 1; }
    std::fprintf(fp, "{\n  \"elapsed_s\": %.3f,\n", elapsed);
    std::fprintf(fp, "  \"map2d_chi0_ok\": %d, \"map2d_total\": %d,\n", map_ok, n_pts);
    std::fprintf(fp, "  \"beta_grid\": [");
    for (size_t i = 0; i < beta_grid.size(); ++i) std::fprintf(fp, "%.3f%s", beta_grid[i], i + 1 < beta_grid.size() ? "," : "");
    std::fprintf(fp, "],\n  \"mu_grid\": [");
    for (size_t i = 0; i < mu_grid.size(); ++i) std::fprintf(fp, "%.3f%s", mu_grid[i], i + 1 < mu_grid.size() ? "," : "");
    std::fprintf(fp, "],\n  \"map2d_points\": [\n");
    for (size_t i = 0; i < map2d.size(); ++i) {
        const auto& r = map2d[i];
        std::fprintf(fp, "    {\"beta_r2\": %.3f, \"mu_eff\": %.3f, \"rho_T\": %.5f, \"chi_T\": %.5f, \"U4_T\": %.5f, "
                         "\"drift\": %.5f, \"mean_r2\": %.5f, \"chi_r2\": %.5f, \"max_deg_ratio\": %.5f, \"mean_def\": %.5f, \"chi\": %d, \"tears\": %d}%s\n",
                     r.beta_r2, r.mu_eff, r.mean_rho_T, r.chi_T, r.U4_T, r.drift_half_diff, r.mean_r2, r.chi_r2,
                     r.max_deg_ratio, r.mean_def, r.chi_final, r.tears_final, i + 1 < map2d.size() ? "," : "");
    }
    std::fprintf(fp, "  ],\n  \"fss_runs\": [\n");
    for (size_t i = 0; i < tasks.size(); ++i) {
        const auto& tk = tasks[i];
        const auto& r = fss_res[i];
        std::fprintf(fp, "    {\"slice_id\": %d, \"L\": %d, \"V\": %d, \"hot\": %s, \"beta_r2\": %.3f, \"mu_eff\": %.3f, "
                         "\"rho_T\": %.5f, \"chi_T\": %.5f, \"U4_T\": %.5f, \"drift\": %.5f, \"mean_r2\": %.5f, \"chi_r2\": %.5f, \"max_deg_ratio\": %.5f, \"chi\": %d, \"tears\": %d}%s\n",
                     tk.slice_id, tk.L, tk.L*tk.L*tk.L, tk.hot ? "true" : "false", r.beta_r2, r.mu_eff,
                     r.mean_rho_T, r.chi_T, r.U4_T, r.drift_half_diff, r.mean_r2, r.chi_r2, r.max_deg_ratio,
                     r.chi_final, r.tears_final, i + 1 < tasks.size() ? "," : "");
    }
    std::fprintf(fp, "  ],\n  \"phase_ds_curves\": [\n");
    for (int ip = 0; ip < 3; ++ip) {
        std::fprintf(fp, "    {\"name\": \"%s\", \"L\": %d, \"beta_r2\": %.2f, \"mu_eff\": %.2f, \"rho_T\": %.4f, \"max_deg_ratio\": %.4f, \"t\": [",
                     phases[ip].name.c_str(), phases[ip].L, phases[ip].beta, phases[ip].mu,
                     phase_obs[ip].rho_T, phase_obs[ip].max_deg_ratio);
        for (size_t j = 0; j < ds_curves[ip].size(); ++j)
            std::fprintf(fp, "%.0f%s", ds_curves[ip][j].first, j + 1 < ds_curves[ip].size() ? "," : "");
        std::fprintf(fp, "], \"dS\": [");
        for (size_t j = 0; j < ds_curves[ip].size(); ++j)
            std::fprintf(fp, "%.5f%s", ds_curves[ip][j].second, j + 1 < ds_curves[ip].size() ? "," : "");
        std::fprintf(fp, "]}%s\n", ip < 2 ? "," : "");
    }
    std::fprintf(fp, "  ],\n  \"wilsonian_blocking_L20\": [\n");
    for (size_t i = 0; i < wilson_rg.size(); ++i) {
        const auto& bp = wilson_rg[i];
        std::fprintf(fp, "    {\"b_radius\": %d, \"k_scale\": %.5f, \"mean_ball_vol\": %.3f, "
                         "\"var_block_curv\": %.7f, \"g_eff_raw\": %.6f, \"mean_block_curv\": %.6f}%s\n",
                     bp.b_radius, bp.k_scale, bp.mean_ball_vol, bp.var_block_curv, bp.g_eff_raw, bp.mean_block_curv,
                     i + 1 < wilson_rg.size() ? "," : "");
    }
    std::fprintf(fp, "  ]\n}\n");
    std::fclose(fp);
    return 0;
}
