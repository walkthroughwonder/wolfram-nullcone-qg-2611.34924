// ============================================================================
// p18a_edt_deep_engine.cpp — Deep Specialist 4D EDT Statistical Mechanics Engine
//
// Derived strictly from wolfram_pachner_4d_true.cpp (identical 5-move Pachner
// engine, exact Hastings ratios, exact local Delta_S, exact S^4 topology).
// Upgrades measurement layer to dump:
//   1. Unbinned MCMC time series {N0(t), N4(t), N2(t), maxVfrac(t)} at fine
//      intervals for Madras-Sokal tau_int, N_eff, Binder cumulants U4/V4,
//      bimodality histogram, and binned jackknife error bars.
//   2. Per-snapshot spectral dimension curves d_S^{(k)}(sigma) for genuine
//      binned jackknife error bars on d_S(sigma).
//   3. Full dual-graph BFS shell-volume histograms n(r) averaged over snapshots
//      & random roots for independent Ambjorn-Watabiki Hausdorff collapse d_H.
//
// Ensembles run in parallel across N4 in {800, 1600, 3200, 6400}:
//   - Transition zone: kappa2 = 0.70 (N4 = 800, 1600, 3200, 6400)
//                      + transition-peak brackets kappa2 = 0.50, 0.60, 0.80, 0.90 at N4 = 1600
//   - Crumpled phase : kappa2 = -0.80 (N4 = 800, 1600, 3200, 6400)
//   - Branched polymer: kappa2 = +3.40 (N4 = 800, 1600, 3200, 6400)
//
// Author: Edwin Rosero (with Google Gemini 4)
// Build: clang++ -O3 -std=c++20 -Wall -Wextra -pthread p18a_edt_deep_engine.cpp -o p18a_edt_deep_engine
// ============================================================================
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr double PI = 3.1415926535897932384626433832795;
const double THETA0_4D = std::acos(0.25);

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct EdgeKey { int a, b; bool operator==(const EdgeKey &o) const { return a == o.a && b == o.b; } };
struct EdgeHash {
    size_t operator()(const EdgeKey &k) const {
        return static_cast<size_t>(splitmix64((uint64_t(uint32_t(k.a)) << 32) | uint32_t(k.b)));
    }
};
struct TriKey { int a, b, c; bool operator==(const TriKey &o) const { return a == o.a && b == o.b && c == o.c; } };
struct TriHash {
    size_t operator()(const TriKey &k) const {
        uint64_t h = splitmix64(uint32_t(k.a));
        h = splitmix64(h ^ (uint64_t(uint32_t(k.b)) + 0x9e3779b97f4a7c15ULL));
        h = splitmix64(h ^ (uint64_t(uint32_t(k.c)) + 0x517cc1b727220a95ULL));
        return static_cast<size_t>(h);
    }
};
struct TetKey { int a, b, c, d; bool operator==(const TetKey &o) const { return a == o.a && b == o.b && c == o.c && d == o.d; } };
struct TetHash {
    size_t operator()(const TetKey &k) const {
        uint64_t h = splitmix64((uint64_t(uint32_t(k.a)) << 32) | uint32_t(k.b));
        h = splitmix64(h ^ ((uint64_t(uint32_t(k.c)) << 32) | uint32_t(k.d)));
        return static_cast<size_t>(h);
    }
};
struct PentKey {
    std::array<int, 5> v;
    bool operator==(const PentKey &o) const { return v == o.v; }
    bool operator<(const PentKey &o) const { return v < o.v; }
};
struct PentHash {
    size_t operator()(const PentKey &k) const {
        uint64_t h = splitmix64((uint64_t(uint32_t(k.v[0])) << 32) | uint32_t(k.v[1]));
        h = splitmix64(h ^ ((uint64_t(uint32_t(k.v[2])) << 32) | uint32_t(k.v[3])));
        h = splitmix64(h ^ uint32_t(k.v[4]));
        return static_cast<size_t>(h);
    }
};

inline EdgeKey make_edge(int x, int y) { if (x > y) std::swap(x, y); return {x, y}; }
inline TriKey make_tri(int x, int y, int z) {
    if (x > y) std::swap(x, y);
    if (y > z) std::swap(y, z);
    if (x > y) std::swap(x, y);
    return {x, y, z};
}
inline TetKey make_tet(int a, int b, int c, int d) {
    int arr[4] = {a, b, c, d}; std::sort(arr, arr + 4); return {arr[0], arr[1], arr[2], arr[3]};
}
inline TetKey pent_face_tet(const std::array<int, 5> &v, int omit) {
    int arr[4]; int k = 0;
    for (int i = 0; i < 5; ++i) if (i != omit) arr[k++] = v[i];
    return {arr[0], arr[1], arr[2], arr[3]};
}

constexpr int PENT_EDGES[10][2] = {{0,1},{0,2},{0,3},{0,4},{1,2},{1,3},{1,4},{2,3},{2,4},{3,4}};
constexpr int PENT_TRIS[10][3]  = {{0,1,2},{0,1,3},{0,1,4},{0,2,3},{0,2,4},{0,3,4},{1,2,3},{1,2,4},{1,3,4},{2,3,4}};

struct ActionParams {
    double kappa2 = 1.0, kappa4 = 2.0, beta_r2 = 0.0, beta_meas = 0.0, eps_vol = 0.0;
    int N4_target = 6;
};
inline double tri_term(int deg, const ActionParams &ap) {
    if (deg <= 0) return 0.0;
    double val = 0.0;
    if (ap.beta_r2 != 0.0) { double eps = 2.0 * PI - deg * THETA0_4D; val += ap.beta_r2 * (eps * eps) / double(deg); }
    if (ap.beta_meas != 0.0) val -= ap.beta_meas * std::log(double(deg));
    return val;
}

struct SmallVec {
    std::vector<int> data;
    void add(int x) { data.push_back(x); }
    void remove(int x) {
        for (size_t i = 0; i < data.size(); ++i) {
            if (data[i] == x) { data[i] = data.back(); data.pop_back(); return; }
        }
    }
    int size() const { return static_cast<int>(data.size()); }
    bool empty() const { return data.empty(); }
};
struct Pent { std::array<int, 5> v; bool alive = false; int alive_pos = -1; };

class Manifold4D {
public:
    std::vector<Pent> pents;
    std::vector<int> alive_pents, free_pents;
    int next_vid = 0;
    std::unordered_map<int, SmallVec> vert_pents;
    std::unordered_map<EdgeKey, SmallVec, EdgeHash> edge_pents;
    std::unordered_map<TriKey, SmallVec, TriHash> tri_pents;
    std::unordered_map<TetKey, std::array<int, 2>, TetHash> tet_adj;
    std::unordered_map<PentKey, int, PentHash> pent_set;

    Manifold4D() { init_s4_minimal(); }
    void init_s4_minimal() {
        pents.clear(); alive_pents.clear(); free_pents.clear();
        vert_pents.clear(); edge_pents.clear(); tri_pents.clear(); tet_adj.clear(); pent_set.clear();
        next_vid = 6;
        for (int omit = 0; omit < 6; ++omit) {
            std::array<int, 5> v; int k = 0;
            for (int i = 0; i < 6; ++i) if (i != omit) v[k++] = i;
            add_pent(v);
        }
    }
    int N0() const { return static_cast<int>(vert_pents.size()); }
    int N1() const { return static_cast<int>(edge_pents.size()); }
    int N2() const { return static_cast<int>(tri_pents.size()); }
    int N3() const { return static_cast<int>(tet_adj.size()); }
    int N4() const { return static_cast<int>(alive_pents.size()); }

    int add_pent(std::array<int, 5> v) {
        std::sort(v.begin(), v.end());
        int pid;
        if (!free_pents.empty()) {
            pid = free_pents.back(); free_pents.pop_back();
            pents[pid].v = v; pents[pid].alive = true;
        } else {
            pid = static_cast<int>(pents.size());
            pents.push_back({v, true, -1});
        }
        pents[pid].alive_pos = static_cast<int>(alive_pents.size());
        alive_pents.push_back(pid);
        pent_set[{v}] = pid;
        for (int i = 0; i < 5; ++i) vert_pents[v[i]].add(pid);
        for (int i = 0; i < 10; ++i) {
            edge_pents[make_edge(v[PENT_EDGES[i][0]], v[PENT_EDGES[i][1]])].add(pid);
            tri_pents[make_tri(v[PENT_TRIS[i][0]], v[PENT_TRIS[i][1]], v[PENT_TRIS[i][2]])].add(pid);
        }
        for (int i = 0; i < 5; ++i) {
            TetKey tk = pent_face_tet(v, i);
            auto it = tet_adj.find(tk);
            if (it == tet_adj.end()) tet_adj[tk] = {pid, -1};
            else { if (it->second[0] == -1) it->second[0] = pid; else it->second[1] = pid; }
        }
        return pid;
    }

    void remove_pent(int pid) {
        auto v = pents[pid].v;
        pents[pid].alive = false;
        int pos = pents[pid].alive_pos;
        int last_pid = alive_pents.back();
        alive_pents[pos] = last_pid;
        pents[last_pid].alive_pos = pos;
        alive_pents.pop_back();
        pents[pid].alive_pos = -1;
        free_pents.push_back(pid);
        pent_set.erase({v});
        for (int i = 0; i < 5; ++i) {
            auto it = vert_pents.find(v[i]); it->second.remove(pid);
            if (it->second.empty()) vert_pents.erase(it);
        }
        for (int i = 0; i < 10; ++i) {
            auto ite = edge_pents.find(make_edge(v[PENT_EDGES[i][0]], v[PENT_EDGES[i][1]]));
            ite->second.remove(pid); if (ite->second.empty()) edge_pents.erase(ite);
            auto itt = tri_pents.find(make_tri(v[PENT_TRIS[i][0]], v[PENT_TRIS[i][1]], v[PENT_TRIS[i][2]]));
            itt->second.remove(pid); if (itt->second.empty()) tri_pents.erase(itt);
        }
        for (int i = 0; i < 5; ++i) {
            auto it = tet_adj.find(pent_face_tet(v, i));
            if (it->second[0] == pid) it->second[0] = -1;
            else if (it->second[1] == pid) it->second[1] = -1;
            if (it->second[0] == -1 && it->second[1] == -1) tet_adj.erase(it);
        }
    }

    bool has_edge(int a, int b) const { return edge_pents.find(make_edge(a, b)) != edge_pents.end(); }
    bool has_tri(int a, int b, int c) const { return tri_pents.find(make_tri(a, b, c)) != tri_pents.end(); }
    bool has_tet(int a, int b, int c, int d) const { return tet_adj.find(make_tet(a, b, c, d)) != tet_adj.end(); }
    bool has_pent(const std::array<int, 5> &v) const {
        PentKey pk{v}; std::sort(pk.v.begin(), pk.v.end());
        return pent_set.find(pk) != pent_set.end();
    }
    int tri_degree(const TriKey &tk) const {
        auto it = tri_pents.find(tk); return (it == tri_pents.end()) ? 0 : it->second.size();
    }

    double compute_delta_S_stencil(
        const std::vector<std::array<int, 5>> &rem_pents,
        const std::vector<std::array<int, 5>> &add_pents,
        const ActionParams &ap
    ) const {
        int dN4 = static_cast<int>(add_pents.size()) - static_cast<int>(rem_pents.size());
        int n4_old = N4(), n4_new = n4_old + dN4;
        std::array<TriKey, 20> uniq_tris;
        std::array<int, 20> delta_deg;
        int n_u = 0;
        auto touch = [&](const TriKey &tk, int sgn) {
            for (int i = 0; i < n_u; ++i) if (uniq_tris[i] == tk) { delta_deg[i] += sgn; return; }
            uniq_tris[n_u] = tk; delta_deg[n_u] = sgn; n_u++;
        };
        for (const auto &p : rem_pents)
            for (int i = 0; i < 10; ++i) touch(make_tri(p[PENT_TRIS[i][0]], p[PENT_TRIS[i][1]], p[PENT_TRIS[i][2]]), -1);
        for (const auto &p : add_pents)
            for (int i = 0; i < 10; ++i) touch(make_tri(p[PENT_TRIS[i][0]], p[PENT_TRIS[i][1]], p[PENT_TRIS[i][2]]), +1);
        int dN2 = 0; double d_tri_nl = 0.0;
        for (int i = 0; i < n_u; ++i) {
            int d_old = tri_degree(uniq_tris[i]), d_new = d_old + delta_deg[i];
            if (d_old == 0 && d_new > 0) dN2 += 1;
            else if (d_old > 0 && d_new == 0) dN2 -= 1;
            if ((ap.beta_r2 != 0.0 || ap.beta_meas != 0.0) && d_old != d_new)
                d_tri_nl += tri_term(d_new, ap) - tri_term(d_old, ap);
        }
        double dS = -ap.kappa2 * double(dN2) + ap.kappa4 * double(dN4) + d_tri_nl;
        if (ap.eps_vol != 0.0) {
            double dv_old = double(n4_old - ap.N4_target), dv_new = double(n4_new - ap.N4_target);
            dS += ap.eps_vol * (dv_new * dv_new - dv_old * dv_old);
        }
        return dS;
    }

    struct Plan15 { int pid = -1, w = -1; std::vector<std::array<int, 5>> rem, add; };
    bool propose_15(int pid, Plan15 &pl) const {
        if (!pents[pid].alive) return false;
        pl.pid = pid; pl.w = next_vid; pl.rem = {pents[pid].v}; pl.add.clear(); pl.add.reserve(5);
        for (int i = 0; i < 5; ++i) { auto nv = pents[pid].v; nv[i] = pl.w; std::sort(nv.begin(), nv.end()); pl.add.push_back(nv); }
        return true;
    }
    void apply_15(const Plan15 &pl) {
        next_vid = std::max(next_vid, pl.w + 1); remove_pent(pl.pid);
        for (const auto &nv : pl.add) add_pent(nv);
    }

    struct Plan51 { int w = -1; std::vector<int> rem_pids; std::vector<std::array<int, 5>> rem, add; };
    bool propose_51(int w, Plan51 &pl) const {
        auto it = vert_pents.find(w);
        if (it == vert_pents.end() || it->second.size() != 5) return false;
        std::array<int, 5> lv; int n_lv = 0;
        pl.rem_pids = it->second.data; pl.rem.clear();
        for (int pid : pl.rem_pids) {
            pl.rem.push_back(pents[pid].v);
            for (int x : pents[pid].v) {
                if (x == w) continue;
                bool seen = false;
                for (int j = 0; j < n_lv; ++j) if (lv[j] == x) { seen = true; break; }
                if (!seen) { if (n_lv >= 5) return false; lv[n_lv++] = x; }
            }
        }
        if (n_lv != 5) return false;
        std::sort(lv.begin(), lv.end());
        if (has_pent(lv)) return false;
        pl.w = w; pl.add = {lv}; return true;
    }
    void apply_51(const Plan51 &pl) { for (int pid : pl.rem_pids) remove_pent(pid); add_pent(pl.add[0]); }

    struct Plan24 { int p0 = -1, p1 = -1; std::vector<std::array<int, 5>> rem, add; };
    bool propose_24(int pid, int face_idx, Plan24 &pl) const {
        if (!pents[pid].alive) return false;
        TetKey tk = pent_face_tet(pents[pid].v, face_idx);
        auto it = tet_adj.find(tk);
        if (it == tet_adj.end()) return false;
        int other = (it->second[0] == pid) ? it->second[1] : it->second[0];
        if (other < 0 || !pents[other].alive) return false;
        int u = pents[pid].v[face_idx], w = -1;
        for (int x : pents[other].v) if (x != tk.a && x != tk.b && x != tk.c && x != tk.d) { w = x; break; }
        if (w < 0 || u == w || has_edge(u, w)) return false;
        pl.p0 = pid; pl.p1 = other; pl.rem = {pents[pid].v, pents[other].v}; pl.add.clear(); pl.add.reserve(4);
        int tv[4] = {tk.a, tk.b, tk.c, tk.d};
        for (int omit = 0; omit < 4; ++omit) {
            std::array<int, 5> nv; int k = 0;
            for (int i = 0; i < 4; ++i) if (i != omit) nv[k++] = tv[i];
            nv[3] = u; nv[4] = w; std::sort(nv.begin(), nv.end());
            if (has_pent(nv)) return false;
            pl.add.push_back(nv);
        }
        return true;
    }
    void apply_24(const Plan24 &pl) {
        remove_pent(pl.p0); remove_pent(pl.p1);
        for (const auto &nv : pl.add) add_pent(nv);
    }

    struct Plan42 { std::vector<int> rem_pids; std::vector<std::array<int, 5>> rem, add; };
    bool propose_42(int u, int w, Plan42 &pl) const {
        auto it = edge_pents.find(make_edge(u, w));
        if (it == edge_pents.end() || it->second.size() != 4) return false;
        pl.rem_pids = it->second.data; pl.rem.clear();
        std::array<int, 4> lv; int n_lv = 0;
        for (int pid : pl.rem_pids) {
            pl.rem.push_back(pents[pid].v);
            for (int x : pents[pid].v) {
                if (x == u || x == w) continue;
                bool seen = false;
                for (int j = 0; j < n_lv; ++j) if (lv[j] == x) { seen = true; break; }
                if (!seen) { if (n_lv >= 4) return false; lv[n_lv++] = x; }
            }
        }
        if (n_lv != 4) return false;
        std::sort(lv.begin(), lv.end());
        if (has_tet(lv[0], lv[1], lv[2], lv[3])) return false;
        std::array<int, 5> np0 = {lv[0], lv[1], lv[2], lv[3], u};
        std::array<int, 5> np1 = {lv[0], lv[1], lv[2], lv[3], w};
        std::sort(np0.begin(), np0.end()); std::sort(np1.begin(), np1.end());
        if (has_pent(np0) || has_pent(np1)) return false;
        pl.add = {np0, np1}; return true;
    }
    void apply_42(const Plan42 &pl) {
        for (int pid : pl.rem_pids) remove_pent(pid);
        add_pent(pl.add[0]); add_pent(pl.add[1]);
    }

    struct Plan33 { std::vector<int> rem_pids; std::vector<std::array<int, 5>> rem, add; };
    bool propose_33(int a, int b, int c, Plan33 &pl) const {
        auto it = tri_pents.find(make_tri(a, b, c));
        if (it == tri_pents.end() || it->second.size() != 3) return false;
        pl.rem_pids = it->second.data; pl.rem.clear();
        std::array<int, 3> lv; int n_lv = 0;
        for (int pid : pl.rem_pids) {
            pl.rem.push_back(pents[pid].v);
            for (int x : pents[pid].v) {
                if (x == a || x == b || x == c) continue;
                bool seen = false;
                for (int j = 0; j < n_lv; ++j) if (lv[j] == x) { seen = true; break; }
                if (!seen) { if (n_lv >= 3) return false; lv[n_lv++] = x; }
            }
        }
        if (n_lv != 3) return false;
        std::sort(lv.begin(), lv.end());
        if (has_tri(lv[0], lv[1], lv[2])) return false;
        int tr[3] = {a, b, c};
        pl.add.clear(); pl.add.reserve(3);
        for (int omit = 0; omit < 3; ++omit) {
            std::array<int, 5> nv; int k = 0;
            for (int i = 0; i < 3; ++i) if (i != omit) nv[k++] = tr[i];
            nv[2] = lv[0]; nv[3] = lv[1]; nv[4] = lv[2];
            std::sort(nv.begin(), nv.end());
            if (has_pent(nv)) return false;
            pl.add.push_back(nv);
        }
        return true;
    }
    void apply_33(const Plan33 &pl) {
        for (int pid : pl.rem_pids) remove_pent(pid);
        for (const auto &nv : pl.add) add_pent(nv);
    }

    double max_vert_frac() const {
        int max_vd = 0;
        for (const auto &kv : vert_pents) if (kv.second.size() > max_vd) max_vd = kv.second.size();
        return double(max_vd) / double(std::max(1, N4()));
    }

    int audit_chi4(int &bad_tets) const {
        bad_tets = 0;
        for (const auto &kv : tet_adj) {
            if (kv.second[0] < 0 || kv.second[1] < 0 || !pents[kv.second[0]].alive || !pents[kv.second[1]].alive)
                bad_tets++;
        }
        return N0() - N1() + N2() - N3() + N4();
    }

    void build_dual_graph(std::vector<std::array<int, 5>> &adj) const {
        int n = N4();
        adj.assign(n, {-1, -1, -1, -1, -1});
        for (int i = 0; i < n; ++i) {
            int pid = alive_pents[i];
            for (int f = 0; f < 5; ++f) {
                auto it = tet_adj.find(pent_face_tet(pents[pid].v, f));
                int nb = (it->second[0] == pid) ? it->second[1] : it->second[0];
                adj[i][f] = pents[nb].alive_pos;
            }
        }
    }

    // Dual-graph BFS returning BOTH <r>, diameter, AND full averaged shell-volume histogram n(r)!
    void accumulate_shell_volumes(int n_src, uint64_t seed, std::vector<double> &shell_sum,
                                  double &mean_r_out, int &max_diam_out) const {
        std::vector<std::array<int, 5>> adj;
        build_dual_graph(adj);
        int n = static_cast<int>(adj.size());
        std::mt19937_64 rng(seed);
        std::vector<int> dist(n), q(n);
        double sum_dist = 0.0;
        long long cnt_dist = 0;
        int max_diam = 0;
        for (int s = 0; s < n_src; ++s) {
            int root = static_cast<int>(rng() % n);
            std::fill(dist.begin(), dist.end(), -1);
            dist[root] = 0;
            int head = 0, tail = 0;
            q[tail++] = root;
            while (head < tail) {
                int u = q[head++];
                int du = dist[u];
                if (du >= static_cast<int>(shell_sum.size())) shell_sum.resize(du + 1, 0.0);
                shell_sum[du] += 1.0;
                if (du > max_diam) max_diam = du;
                if (du > 0) { sum_dist += du; cnt_dist++; }
                for (int k = 0; k < 5; ++k) {
                    int nb = adj[u][k];
                    if (dist[nb] == -1) { dist[nb] = du + 1; q[tail++] = nb; }
                }
            }
        }
        mean_r_out = sum_dist / double(std::max(1LL, cnt_dist));
        max_diam_out = max_diam;
    }

    // Exact probability-conserving lazy random-walk 4D dual spectral dimension d_S(sigma)
    void measure_spectral_dim_4d(int max_sigma, int n_src, uint64_t seed,
                                 std::vector<double> &dS_out, double &max_prob_err) const {
        std::vector<std::array<int, 5>> adj;
        build_dual_graph(adj);
        int n = static_cast<int>(adj.size());
        std::mt19937_64 rng(seed);
        std::vector<double> P_sum(max_sigma + 1, 0.0), p(n, 0.0), p_next(n, 0.0);
        max_prob_err = 0.0;
        for (int s = 0; s < n_src; ++s) {
            int root = static_cast<int>(rng() % n);
            std::fill(p.begin(), p.end(), 0.0);
            p[root] = 1.0; P_sum[0] += 1.0;
            for (int sig = 1; sig <= max_sigma; ++sig) {
                std::fill(p_next.begin(), p_next.end(), 0.0);
                for (int u = 0; u < n; ++u) {
                    double pu = p[u];
                    if (pu == 0.0) continue;
                    p_next[u] += 0.5 * pu;
                    double share = 0.1 * pu;
                    const auto &nbs = adj[u];
                    p_next[nbs[0]] += share; p_next[nbs[1]] += share; p_next[nbs[2]] += share;
                    p_next[nbs[3]] += share; p_next[nbs[4]] += share;
                }
                p.swap(p_next);
                P_sum[sig] += p[root];
                if (sig == max_sigma) {
                    double tot = 0.0; for (double val : p) tot += val;
                    max_prob_err = std::max(max_prob_err, std::abs(tot - 1.0));
                }
            }
        }
        dS_out.assign(max_sigma + 1, 0.0);
        for (int sig = 2; sig < max_sigma; ++sig) {
            double num = std::log((P_sum[sig + 1] / n_src) / (P_sum[sig - 1] / n_src));
            double den = std::log(double(sig + 1) / double(sig - 1));
            dS_out[sig] = -2.0 * num / den;
        }
    }
};

struct MoveStats { long long prop[5] = {}, acc[5] = {}; };

static bool mc_step_4d(Manifold4D &M, const ActionParams &ap, std::mt19937_64 &rng,
                       std::uniform_real_distribution<double> &u01, MoveStats &st) {
    int mt = static_cast<int>(rng() % 5);
    st.prop[mt]++;
    int n4 = M.N4();
    auto acc_fn = [&](double dS, int n4_new, auto apply_fn) -> bool {
        double log_acc = std::log(double(n4) / double(n4_new)) - dS;
        if (log_acc >= 0.0 || std::log(u01(rng) + 1e-300) < log_acc) { apply_fn(); st.acc[mt]++; return true; }
        return false;
    };
    if (mt == 0) {
        Manifold4D::Plan15 pl;
        if (!M.propose_15(M.alive_pents[rng() % n4], pl)) return false;
        return acc_fn(M.compute_delta_S_stencil(pl.rem, pl.add, ap), n4 + 4, [&]() { M.apply_15(pl); });
    } else if (mt == 1) {
        if (n4 <= 6) return false;
        int pid = M.alive_pents[rng() % n4];
        Manifold4D::Plan51 pl;
        if (!M.propose_51(M.pents[pid].v[rng() % 5], pl)) return false;
        return acc_fn(M.compute_delta_S_stencil(pl.rem, pl.add, ap), n4 - 4, [&]() { M.apply_51(pl); });
    } else if (mt == 2) {
        Manifold4D::Plan24 pl;
        if (!M.propose_24(M.alive_pents[rng() % n4], static_cast<int>(rng() % 5), pl)) return false;
        return acc_fn(M.compute_delta_S_stencil(pl.rem, pl.add, ap), n4 + 2, [&]() { M.apply_24(pl); });
    } else if (mt == 3) {
        if (n4 <= 6) return false;
        int pid = M.alive_pents[rng() % n4], e_idx = static_cast<int>(rng() % 10);
        Manifold4D::Plan42 pl;
        if (!M.propose_42(M.pents[pid].v[PENT_EDGES[e_idx][0]], M.pents[pid].v[PENT_EDGES[e_idx][1]], pl)) return false;
        return acc_fn(M.compute_delta_S_stencil(pl.rem, pl.add, ap), n4 - 2, [&]() { M.apply_42(pl); });
    } else {
        int pid = M.alive_pents[rng() % n4], t_idx = static_cast<int>(rng() % 10);
        Manifold4D::Plan33 pl;
        if (!M.propose_33(M.pents[pid].v[PENT_TRIS[t_idx][0]], M.pents[pid].v[PENT_TRIS[t_idx][1]], M.pents[pid].v[PENT_TRIS[t_idx][2]], pl)) return false;
        return acc_fn(M.compute_delta_S_stencil(pl.rem, pl.add, ap), n4, [&]() { M.apply_33(pl); });
    }
}

struct DeepJob {
    std::string label, phase_tag;
    double kappa2;
    int N4_target, n_therm, n_samples, steps_per_sample, n_spec_snaps, n_bfs_snaps;
    uint64_t seed;
};

struct DeepResult {
    DeepJob job;
    double kappa4_frozen = 0.0, elapsed_s = 0.0, max_prob_err = 0.0;
    int chi4_final = 0, bad_tets_final = 0, max_diam = 0;
    long long acc[5] = {}, prop[5] = {};
    std::vector<int> ts_N0, ts_N4, ts_N2;
    std::vector<double> ts_maxVfrac;
    std::vector<double> shell_nr; // averaged dual shell volume n(r) per root!
    std::vector<double> snap_mean_r;
    std::vector<std::array<double, 4>> snap_dS; // [dS(6), dS(20), dS(50), dS(100)] per snapshot for jackknife!
};

static DeepResult run_deep_job(const DeepJob &job) {
    auto t0 = std::chrono::steady_clock::now();
    Manifold4D M;
    std::mt19937_64 rng(job.seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    ActionParams ap;
    ap.kappa2 = job.kappa2;
    ap.kappa4 = 2.0 * job.kappa2 + 1.20;
    ap.eps_vol = 0.002;
    ap.N4_target = job.N4_target;

    MoveStats st_th;
    int grow_blocks = 24;
    int bsteps = std::max(8000, job.n_therm / grow_blocks);
    for (int b = 0; b < grow_blocks; ++b) {
        for (int i = 0; i < bsteps; ++i) mc_step_4d(M, ap, rng, u01, st_th);
        if (b < grow_blocks / 2) {
            ap.kappa4 += 0.0012 * double(M.N4() - job.N4_target);
        }
    }
    // Freeze kappa4 completely before recording unbinned time series (strict detailed balance!)

    DeepResult res;
    res.job = job;
    res.kappa4_frozen = ap.kappa4;
    res.ts_N0.reserve(job.n_samples);
    res.ts_N4.reserve(job.n_samples);
    res.ts_N2.reserve(job.n_samples);
    res.ts_maxVfrac.reserve(job.n_samples);

    MoveStats st_meas;
    std::vector<double> shell_sum;
    long long total_bfs_roots = 0;
    int bfs_stride = std::max(1, job.n_samples / job.n_bfs_snaps);
    int spec_stride = std::max(1, job.n_samples / job.n_spec_snaps);
    int n_bfs_src = 32;

    for (int s = 0; s < job.n_samples; ++s) {
        for (int i = 0; i < job.steps_per_sample; ++i) mc_step_4d(M, ap, rng, u01, st_meas);
        res.ts_N0.push_back(M.N0());
        res.ts_N4.push_back(M.N4());
        res.ts_N2.push_back(M.N2());
        res.ts_maxVfrac.push_back(M.max_vert_frac());

        if (s % bfs_stride == 0) {
            double mr = 0.0; int dm = 0;
            M.accumulate_shell_volumes(n_bfs_src, job.seed + 7919ULL * (s + 1), shell_sum, mr, dm);
            total_bfs_roots += n_bfs_src;
            res.snap_mean_r.push_back(mr);
            if (dm > res.max_diam) res.max_diam = dm;
        }
        if (s % spec_stride == 0) {
            std::vector<double> dS;
            double pe = 0.0;
            M.measure_spectral_dim_4d(110, 24, job.seed + 131071ULL * (s + 1), dS, pe);
            res.max_prob_err = std::max(res.max_prob_err, pe);
            res.snap_dS.push_back({dS[6], dS[20], dS[50], dS[100]});
        }
    }

    res.shell_nr.resize(shell_sum.size());
    for (size_t r = 0; r < shell_sum.size(); ++r)
        res.shell_nr[r] = shell_sum[r] / double(std::max(1LL, total_bfs_roots));
    res.chi4_final = M.audit_chi4(res.bad_tets_final);
    for (int m = 0; m < 5; ++m) { res.acc[m] = st_meas.acc[m]; res.prop[m] = st_meas.prop[m]; }
    res.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

} // namespace

int main(int argc, char **argv) {
    std::string out_dir = ".";
    bool smoke = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--smoke") smoke = true;
        else out_dir = arg;
    }
    auto t_all = std::chrono::steady_clock::now();

    // 16 ensembles running concurrently across 16 cores with 4-5x deeper thermalization
    // & measurement budgets (~150 s wall time) to resolve tau_int, N_eff & BP diameter!
    std::vector<DeepJob> jobs;
    if (smoke) {
        jobs = {
            {"Smoke_Trans_N200", "transition", 0.70, 200, 120000, 120, 400, 10, 10, 28901},
        };
    } else {
        jobs = {
        // Transition FSS at kappa2 = 0.70 across N4 in {800, 1600, 3200, 6400}
        {"Trans_k070_N800",  "transition",  0.70,  800,  8000000, 2400,  8000, 48, 48, 28101},
        {"Trans_k070_N1600", "transition",  0.70, 1600, 14000000, 2400, 12000, 48, 48, 28102},
        {"Trans_k070_N3200", "transition",  0.70, 3200, 24000000, 1800, 20000, 40, 40, 28103},
        {"Trans_k070_N6400", "transition",  0.70, 6400, 36000000, 1400, 30000, 32, 32, 28104},
        // Transition peak brackets at N4 = 1600 (bracketing pseudocritical kappa2_c!)
        {"Trans_k050_N1600", "bracket",     0.50, 1600, 12000000, 2000, 12000, 36, 36, 28105},
        {"Trans_k060_N1600", "bracket",     0.60, 1600, 12000000, 2000, 12000, 36, 36, 28106},
        {"Trans_k080_N1600", "bracket",     0.80, 1600, 12000000, 2000, 12000, 36, 36, 28107},
        {"Trans_k095_N1600", "bracket",     0.95, 1600, 12000000, 2000, 12000, 36, 36, 28108},
        // Crumpled phase FSS at kappa2 = -0.80 across N4 in {800, 1600, 3200, 6400}
        {"Crump_N800",       "crumpled",   -0.80,  800,  8000000, 2000,  8000, 40, 40, 28201},
        {"Crump_N1600",      "crumpled",   -0.80, 1600, 14000000, 2000, 12000, 40, 40, 28202},
        {"Crump_N3200",      "crumpled",   -0.80, 3200, 24000000, 1600, 20000, 36, 36, 28203},
        {"Crump_N6400",      "crumpled",   -0.80, 6400, 36000000, 1200, 30000, 28, 28, 28204},
        // Branched Polymer FSS at kappa2 = +3.40 across N4 in {800, 1600, 3200, 6400}
        {"BP_N800",          "bp",          3.40,  800, 10000000, 2000,  8000, 40, 40, 28301},
        {"BP_N1600",         "bp",          3.40, 1600, 18000000, 2000, 12000, 40, 40, 28302},
        {"BP_N3200",         "bp",          3.40, 3200, 32000000, 1600, 20000, 36, 36, 28303},
        {"BP_N6400",         "bp",          3.40, 6400, 48000000, 1200, 30000, 28, 28, 28304},
        };
    }

    // Fail fast on unwritable output directory before running Monte Carlo trajectories
    std::string out_path = out_dir + "/p18a_edt_raw_trajectories.json";
    std::ofstream jf(out_path);
    if (!jf.is_open()) {
        std::cerr << "[18A-Deep] ERROR: failed to open output path " << out_path << "\n";
        return 1;
    }

    std::vector<DeepResult> results(jobs.size());
    int n_threads = std::max(1, std::min(int(jobs.size()), int(std::thread::hardware_concurrency())));
    std::cerr << "[18A-Deep] Launching " << jobs.size() << " unbinned 4D EDT trajectories on " << n_threads << " threads...\n";
    {
        std::vector<std::thread> pool;
        for (int t = 0; t < n_threads; ++t) {
            pool.emplace_back([&, t]() {
                for (size_t idx = t; idx < jobs.size(); idx += n_threads) {
                    results[idx] = run_deep_job(jobs[idx]);
                }
            });
        }
        for (auto &th : pool) th.join();
    }

    double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
    jf << std::setprecision(9);
    jf << "{\n  \"engine\": \"wolfram_pachner_4d_deep_audit.cpp\",\n  \"elapsed_s\": " << tot_s << ",\n  \"runs\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto &r = results[i];
        jf << "    {\n";
        jf << "      \"label\": \"" << r.job.label << "\", \"phase_tag\": \"" << r.job.phase_tag << "\",\n";
        jf << "      \"kappa2\": " << r.job.kappa2 << ", \"kappa4_frozen\": " << r.kappa4_frozen << ",\n";
        jf << "      \"N4_target\": " << r.job.N4_target << ", \"n_therm\": " << r.job.n_therm
           << ", \"n_samples\": " << r.job.n_samples << ", \"steps_per_sample\": " << r.job.steps_per_sample << ",\n";
        jf << "      \"elapsed_s\": " << r.elapsed_s << ", \"chi4_final\": " << r.chi4_final
           << ", \"bad_tets_final\": " << r.bad_tets_final << ", \"max_prob_err\": " << r.max_prob_err
           << ", \"max_diam\": " << r.max_diam << ",\n";
        auto dump_iv = [&](const char *k, const std::vector<int> &v) {
            jf << "      \"" << k << "\": [";
            for (size_t j = 0; j < v.size(); ++j) { if (j) jf << ","; jf << v[j]; }
            jf << "],\n";
        };
        auto dump_dv = [&](const char *k, const std::vector<double> &v, bool comma) {
            jf << "      \"" << k << "\": [";
            for (size_t j = 0; j < v.size(); ++j) { if (j) jf << ","; jf << std::setprecision(6) << v[j]; }
            jf << std::setprecision(9) << "]" << (comma ? "," : "") << "\n";
        };
        dump_iv("ts_N0", r.ts_N0);
        dump_iv("ts_N4", r.ts_N4);
        dump_iv("ts_N2", r.ts_N2);
        dump_dv("ts_maxVfrac", r.ts_maxVfrac, true);
        dump_dv("shell_nr", r.shell_nr, true);
        dump_dv("snap_mean_r", r.snap_mean_r, true);
        jf << "      \"snap_dS\": [";
        for (size_t j = 0; j < r.snap_dS.size(); ++j) {
            if (j) jf << ",";
            jf << "[" << std::setprecision(5) << r.snap_dS[j][0] << "," << r.snap_dS[j][1]
               << "," << r.snap_dS[j][2] << "," << r.snap_dS[j][3] << "]";
        }
        jf << "]\n    }" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    jf.close();
    bool ok = true;
    for (const auto &r : results) {
        if (r.chi4_final != 2 || r.bad_tets_final != 0 || r.max_prob_err >= 1e-12) ok = false;
    }
    std::cout << "[18A-Deep] Completed " << results.size() << " raw trajectories in " << std::setprecision(2)
              << std::fixed << tot_s << " s -> " << out_path << " (invariants=" << (ok ? "PASS" : "FAIL") << ")\n";
    return ok ? 0 : 1;
}
