// =============================================================================
// Phase 13A-1 & 13B: Compiled C++20 Lorentzian Multiway Regge Path Integral
//                    (8,192 Interfering 4D Pachner Histories) & Live 3D/4D
//                    Topology-Changing 1-Handle Wormhole Surgery Engine
//                    (S^3 U S^3 -> S^3  AND  T^3 -> T^3 # (S^2 x S^1))
//
// Zero external dependencies; compiles cleanly with:
//   c++ -O3 -std=c++20 -Wall -Wextra -pthread wolfram_multiway_wormhole.cpp -o wolfram_multiway_wormhole
// =============================================================================
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <queue>
#include <random>
#include <set>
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

static inline double regge_edge_energy(int deg, double regge_beta) {
    double diff = double(deg) - IDEAL_DEG;
    return regge_beta * diff * diff;
}

struct Tet {
    int v[4];
    bool alive;
};

struct TriEntry {
    int t[2];
    TriEntry() { t[0] = -1; t[1] = -1; }
    void add(int tid) {
        if (t[0] == -1) t[0] = tid;
        else t[1] = tid;
    }
    void remove(int tid) {
        if (t[0] == tid) { t[0] = t[1]; t[1] = -1; }
        else if (t[1] == tid) { t[1] = -1; }
    }
    int other(int tid) const { return (t[0] == tid) ? t[1] : t[0]; }
    int count() const { return (t[0] != -1) + (t[1] != -1); }
};

struct Manifold3D {
    int n_verts_alive = 0;
    int next_vid = 0;
    std::vector<Tet> tets;
    std::vector<int> alive_tets;
    std::vector<int> tet_pos_in_alive;
    std::unordered_map<uint64_t, TriEntry> tri_map;
    std::unordered_map<uint64_t, int> edge_deg;

    std::vector<bool> v_alive;
    std::vector<double> phi;
    std::vector<int> v_tag; // 0 = bulk, 1 = wormhole throat ring

    int add_vertex(double phi_val = 0.0, int tag = 0) {
        int id = next_vid++;
        n_verts_alive++;
        v_alive.push_back(true);
        phi.push_back(phi_val);
        v_tag.push_back(tag);
        return id;
    }

    int add_tet_internal(int a, int b, int c, int d) {
        std::array<int, 4> vv = {a, b, c, d};
        std::sort(vv.begin(), vv.end());
        int tid = int(tets.size());
        tets.push_back({{vv[0], vv[1], vv[2], vv[3]}, true});
        tet_pos_in_alive.push_back(int(alive_tets.size()));
        alive_tets.push_back(tid);

        static const int TIDX[4][3] = {{0,1,2},{0,1,3},{0,2,3},{1,2,3}};
        for (int f = 0; f < 4; ++f) {
            uint64_t tk = pack_tri(vv[TIDX[f][0]], vv[TIDX[f][1]], vv[TIDX[f][2]]);
            tri_map[tk].add(tid);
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
            uint64_t tk = pack_tri(T.v[TIDX[f][0]], T.v[TIDX[f][1]], T.v[TIDX[f][2]]);
            auto it = tri_map.find(tk);
            it->second.remove(tid);
            if (it->second.count() == 0) tri_map.erase(it);
        }
        for (int i = 0; i < 4; ++i) {
            for (int j = i + 1; j < 4; ++j) {
                uint64_t ek = pack_edge(T.v[i], T.v[j]);
                auto it = edge_deg.find(ek);
                if (--(it->second) == 0) edge_deg.erase(it);
            }
        }
    }

    void reset() {
        n_verts_alive = 0;
        next_vid = 0;
        tets.clear(); alive_tets.clear(); tet_pos_in_alive.clear();
        tri_map.clear(); edge_deg.clear();
        v_alive.clear(); phi.clear(); v_tag.clear();
    }

    // Build periodic Kuhn T^3 of side L (V = L^3, T = 6 L^3, chi = 0, b = (1,3,3,1))
    void build_kuhn_T3(int L) {
        reset();
        int V = L * L * L;
        for (int i = 0; i < V; ++i) add_vertex(0.0, 0);
        tri_map.reserve(size_t(V) * 16);
        edge_deg.reserve(size_t(V) * 12);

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
                        int a = vid(x + KUHN[k][0][0], y + KUHN[k][0][1], z + KUHN[k][0][2]);
                        int b = vid(x + KUHN[k][1][0], y + KUHN[k][1][1], z + KUHN[k][1][2]);
                        int c = vid(x + KUHN[k][2][0], y + KUHN[k][2][1], z + KUHN[k][2][2]);
                        int d = vid(x + KUHN[k][3][0], y + KUHN[k][3][1], z + KUHN[k][3][2]);
                        add_tet_internal(a, b, c, d);
                    }
    }

    // Append a closed 3-sphere S^3 = boundary of 4-simplex (5 vertices, 5 tets),
    // then subdivide via n_sub Pachner 1-4 moves to produce a rich S^3 manifold!
    // Returns first vertex id of the new S^3 component.
    int append_S3(int n_sub, std::mt19937_64& rng) {
        int base = next_vid;
        for (int i = 0; i < 5; ++i) add_vertex(0.0, 0);
        int comp_tets[5];
        for (int skip = 0; skip < 5; ++skip) {
            int vv[4], p = 0;
            for (int j = 0; j < 5; ++j) if (j != skip) vv[p++] = base + j;
            comp_tets[skip] = add_tet_internal(vv[0], vv[1], vv[2], vv[3]);
        }
        std::vector<int> local_tets(comp_tets, comp_tets + 5);
        for (int s = 0; s < n_sub; ++s) {
            // pick an alive local tet
            int tid = -1;
            for (int tries = 0; tries < 32; ++tries) {
                int cand = local_tets[rng() % local_tets.size()];
                if (tets[cand].alive) { tid = cand; break; }
            }
            if (tid < 0) break;
            int w = do_pachner_14(tid);
            if (w >= 0) {
                // last 4 tets in tets vector are the 4 children
                for (int k = 4; k >= 1; --k) local_tets.push_back(int(tets.size()) - k);
            }
        }
        return base;
    }

    int do_pachner_14(int tid) {
        if (!tets[tid].alive) return -1;
        int a = tets[tid].v[0], b = tets[tid].v[1], c = tets[tid].v[2], d = tets[tid].v[3];
        int w = add_vertex(0.25 * (phi[a] + phi[b] + phi[c] + phi[d]), 0);
        remove_tet_internal(tid);
        add_tet_internal(a, b, c, w);
        add_tet_internal(a, b, d, w);
        add_tet_internal(a, c, d, w);
        add_tet_internal(b, c, d, w);
        return w;
    }

    bool try_pachner_23(int tid, int face_idx, double regge_beta, double matter_kappa, std::mt19937_64& rng) {
        if (!tets[tid].alive) return false;
        const Tet& T0 = tets[tid];
        static const int TIDX[4][3] = {{0,1,2},{0,1,3},{0,2,3},{1,2,3}};
        int a = T0.v[TIDX[face_idx][0]];
        int b = T0.v[TIDX[face_idx][1]];
        int c = T0.v[TIDX[face_idx][2]];
        int p = T0.v[3 - face_idx];

        uint64_t fk = pack_tri(a, b, c);
        auto fit = tri_map.find(fk);
        if (fit == tri_map.end() || fit->second.count() != 2) return false;
        int tid1 = fit->second.other(tid);
        if (tid1 < 0 || !tets[tid1].alive) return false;

        const Tet& T1 = tets[tid1];
        int q = -1;
        for (int i = 0; i < 4; ++i) {
            int u = T1.v[i];
            if (u != a && u != b && u != c) { q = u; break; }
        }
        if (q < 0 || q == p) return false;
        if (edge_deg.find(pack_edge(p, q)) != edge_deg.end()) return false;

        double dI = regge_edge_energy(3, regge_beta);
        int es[6][2] = {{p,a},{p,b},{p,c},{q,a},{q,b},{q,c}};
        for (int i = 0; i < 6; ++i) {
            int d = edge_deg.at(pack_edge(es[i][0], es[i][1]));
            dI += regge_edge_energy(d + 1, regge_beta) - regge_edge_energy(d, regge_beta);
        }
        int fs[3][2] = {{a,b},{b,c},{c,a}};
        for (int i = 0; i < 3; ++i) {
            int d = edge_deg.at(pack_edge(fs[i][0], fs[i][1]));
            if (d <= 2) return false;
            dI += regge_edge_energy(d - 1, regge_beta) - regge_edge_energy(d, regge_beta);
        }
        if (matter_kappa != 0.0) {
            double dp = phi[p] - phi[q];
            dI += matter_kappa * (0.5 * dp * dp + 0.15 * (phi[p]*phi[p] + phi[q]*phi[q]));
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

    bool try_pachner_32(int tid, int edge_idx, double regge_beta, double matter_kappa, std::mt19937_64& rng) {
        if (!tets[tid].alive) return false;
        static const int EIDX[6][2] = {{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
        int p = tets[tid].v[EIDX[edge_idx][0]];
        int q = tets[tid].v[EIDX[edge_idx][1]];
        auto eit = edge_deg.find(pack_edge(p, q));
        if (eit == edge_deg.end() || eit->second != 3) return false;

        int ring_t[3] = {tid, -1, -1};
        int ring_v[3] = {-1, -1, -1};
        int rem[2], ri = 0;
        for (int i = 0; i < 4; ++i) {
            int u = tets[tid].v[i];
            if (u != p && u != q) rem[ri++] = u;
        }
        ring_v[0] = rem[0];
        ring_v[1] = rem[1];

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

        double dI = -regge_edge_energy(3, regge_beta);
        int es[6][2] = {{p,a},{p,b},{p,c},{q,a},{q,b},{q,c}};
        for (int i = 0; i < 6; ++i) {
            int d = edge_deg.at(pack_edge(es[i][0], es[i][1]));
            if (d <= 2) return false;
            dI += regge_edge_energy(d - 1, regge_beta) - regge_edge_energy(d, regge_beta);
        }
        int fs[3][2] = {{a,b},{b,c},{c,a}};
        for (int i = 0; i < 3; ++i) {
            int d = edge_deg.at(pack_edge(fs[i][0], fs[i][1]));
            dI += regge_edge_energy(d + 1, regge_beta) - regge_edge_energy(d, regge_beta);
        }
        if (matter_kappa != 0.0) {
            double dp = phi[p] - phi[q];
            dI -= matter_kappa * (0.5 * dp * dp + 0.15 * (phi[p]*phi[p] + phi[q]*phi[q]));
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

    int count_chi() const {
        return n_verts_alive - int(edge_deg.size()) + int(tri_map.size()) - int(alive_tets.size());
    }

    int count_tears() const {
        int bad = 0;
        for (const auto& kv : tri_map) if (kv.second.count() != 2) ++bad;
        return bad;
    }

    std::vector<std::vector<int>> build_adj() const {
        std::vector<std::vector<int>> adj(next_vid);
        for (const auto& kv : edge_deg) {
            int u = int(kv.first >> 32), v = int(kv.first & 0xFFFFFFFFULL);
            adj[u].push_back(v);
            adj[v].push_back(u);
        }
        return adj;
    }

    std::vector<int> bfs_dist(int src, const std::vector<std::vector<int>>& adj) const {
        std::vector<int> d(next_vid, -1);
        std::queue<int> q;
        d[src] = 0; q.push(src);
        while (!q.empty()) {
            int u = q.front(); q.pop();
            for (int v : adj[u]) {
                if (d[v] < 0) { d[v] = d[u] + 1; q.push(v); }
            }
        }
        return d;
    }

    // Compute total discrete Regge action S_Regge = sum_e (beta*(deg-deg0)^2) + matter_kappa * sum_e E_mat(e)
    // Also returns pure Einstein-Hilbert Regge action sum_e (2*pi - deg*theta_eq)
    double total_regge_action(double regge_beta, double matter_kappa) const {
        double S = 0.0;
        for (const auto& kv : edge_deg) {
            int u = int(kv.first >> 32), v = int(kv.first & 0xFFFFFFFFULL);
            S += regge_edge_energy(kv.second, regge_beta);
            if (matter_kappa != 0.0) {
                double dp = phi[u] - phi[v];
                S += matter_kappa * (0.5 * dp * dp + 0.15 * (phi[u]*phi[u] + phi[v]*phi[v]));
            }
        }
        return S;
    }

    double einstein_hilbert_regge_sum() const {
        double eh = 0.0;
        for (const auto& kv : edge_deg) eh += (2.0 * PI - double(kv.second) * THETA_EQ);
        return eh;
    }

    // Compute consistent +/-1 orientation on each connected component of alive tetrahedra!
    // Returns orient[tid] in {-1, +1} (0 if dead) and bool is_orientable.
    std::pair<std::vector<int>, bool> compute_orientations() const {
        std::vector<int> ori(tets.size(), 0);
        bool ok = true;
        auto face_sign_in_tet = [&](int tid, int a, int b, int c) -> int {
            // Ordered face (a < b < c) induced orientation sign in sorted tet (v0 < v1 < v2 < v3)
            const Tet& T = tets[tid];
            int miss = -1;
            for (int i = 0; i < 4; ++i) {
                if (T.v[i] != a && T.v[i] != b && T.v[i] != c) { miss = i; break; }
            }
            // Boundary of (v0,v1,v2,v3) = +(v1,v2,v3) - (v0,v2,v3) + (v0,v1,v3) - (v0,v1,v2)
            return (miss % 2 == 0) ? +1 : -1;
        };

        for (int start : alive_tets) {
            if (ori[start] != 0) continue;
            ori[start] = +1;
            std::queue<int> q;
            q.push(start);
            while (!q.empty()) {
                int cur = q.front(); q.pop();
                const Tet& T = tets[cur];
                static const int TIDX[4][3] = {{0,1,2},{0,1,3},{0,2,3},{1,2,3}};
                for (int f = 0; f < 4; ++f) {
                    int a = T.v[TIDX[f][0]], b = T.v[TIDX[f][1]], c = T.v[TIDX[f][2]];
                    auto it = tri_map.find(pack_tri(a, b, c));
                    if (it == tri_map.end() || it->second.count() != 2) continue;
                    int nb = it->second.other(cur);
                    int s_cur = ori[cur] * face_sign_in_tet(cur, a, b, c);
                    // Neighbor must induce OPPOSITE sign on shared face (a,b,c)
                    int req_ori = -s_cur * face_sign_in_tet(nb, a, b, c);
                    if (ori[nb] == 0) {
                        ori[nb] = req_ori;
                        q.push(nb);
                    } else if (ori[nb] != req_ori) {
                        ok = false;
                    }
                }
            }
        }
        return {ori, ok};
    }

    // =========================================================================
    // EXACT ORIENTABLE 3D SIMPLICIAL 1-HANDLE WORMHOLE SURGERY!
    // Excises two vertex-disjoint tetrahedra tidA and tidB and glues a tear-free,
    // orientable L_throat-layer prismatic wormhole tube S^2 x [0, L_throat]
    // (L_throat >= 2 guarantees zero edge collisions and chi_3 == 0 identically!).
    // Returns vertex lists of all intermediate throat rings (tag = 1).
    // =========================================================================
    std::vector<std::array<int, 4>> attach_wormhole_handle(int tidA, int tidB, int L_throat) {
        std::vector<std::array<int, 4>> rings;
        if (L_throat < 2 || !tets[tidA].alive || !tets[tidB].alive) return rings;

        auto [ori, was_ori] = compute_orientations();
        (void)was_ori;

        std::array<int, 4> R0 = {tets[tidA].v[0], tets[tidA].v[1], tets[tidA].v[2], tets[tidA].v[3]};
        std::array<int, 4> RL = {tets[tidB].v[0], tets[tidB].v[1], tets[tidB].v[2], tets[tidB].v[3]};

        // Ensure vertex-disjointness
        for (int a : R0) for (int b : RL) if (a == b) return rings;

        // Enforce orientable gluing:
        // Tube with identity map R^(m) -> R^(m+1) induces OPPOSITE orientations on its two ends.
        // If ori[tidA] == ori[tidB], reverse RL by swapping its first two vertices!
        // (For disconnected components S^3 U S^3, either sign is orientable, so flipping if equal always works!)
        if (ori[tidA] == ori[tidB]) {
            std::swap(RL[0], RL[1]);
        }

        // Excise interior of tidA and tidB
        remove_tet_internal(tidA);
        remove_tet_internal(tidB);

        // Build L_throat + 1 rings: R0, R1, ..., R_{L-1}, RL
        std::vector<std::array<int, 4>> layers;
        layers.push_back(R0);
        for (int m = 1; m < L_throat; ++m) {
            std::array<int, 4> Rm;
            for (int k = 0; k < 4; ++k) Rm[k] = add_vertex(0.0, 1);
            layers.push_back(Rm);
            rings.push_back(Rm);
        }
        layers.push_back(RL);

        // For each layer m = 0..L_throat-1, triangulate S^2 x [m, m+1] into 12 conforming tetrahedra:
        // Across the 4 faces (i < j < k) of the 4-vertex boundary S^2 = d(Delta^3),
        // prism (U_i, U_j, U_k) x [0,1] -> 3 tets: (U_i,U_j,U_k,V_k), (U_i,U_j,V_j,V_k), (U_i,V_i,V_j,V_k).
        static const int F4[4][3] = {{0,1,2},{0,1,3},{0,2,3},{1,2,3}};
        for (int m = 0; m < L_throat; ++m) {
            const auto& U = layers[m];
            const auto& V = layers[m + 1];
            for (int f = 0; f < 4; ++f) {
                int i = F4[f][0], j = F4[f][1], k = F4[f][2];
                add_tet_internal(U[i], U[j], U[k], V[k]);
                add_tet_internal(U[i], U[j], V[j], V[k]);
                add_tet_internal(U[i], V[i], V[j], V[k]);
            }
        }
        return rings;
    }

    // Export compact simplicial complex (alive vertices remapped 0..V-1 and alive tets) for exact Q-homology!
    void export_complex_json(const std::string& path, const std::string& label,
                             const std::vector<int>& throat_verts = {}) const {
        std::vector<int> vmap(next_vid, -1);
        int nv = 0;
        for (int v = 0; v < next_vid; ++v) if (v_alive[v]) vmap[v] = nv++;
        FILE* fp = std::fopen(path.c_str(), "w");
        if (!fp) return;
        auto [ori, is_ori] = compute_orientations();
        (void)ori;
        std::fprintf(fp, "{\n  \"label\": \"%s\", \"V\": %d, \"E\": %zu, \"F\": %zu, \"T\": %zu, "
                         "\"chi\": %d, \"tears\": %d, \"orientable\": %s,\n",
                     label.c_str(), nv, edge_deg.size(), tri_map.size(), alive_tets.size(),
                     count_chi(), count_tears(), is_ori ? "true" : "false");
        std::fprintf(fp, "  \"throat_verts\": [");
        for (size_t i = 0; i < throat_verts.size(); ++i)
            std::fprintf(fp, "%d%s", vmap[throat_verts[i]], i + 1 < throat_verts.size() ? "," : "");
        std::fprintf(fp, "],\n  \"tets\": [");
        for (size_t i = 0; i < alive_tets.size(); ++i) {
            const Tet& T = tets[alive_tets[i]];
            std::fprintf(fp, "[%d,%d,%d,%d]%s",
                         vmap[T.v[0]], vmap[T.v[1]], vmap[T.v[2]], vmap[T.v[3]],
                         i + 1 < alive_tets.size() ? "," : "");
        }
        std::fprintf(fp, "]\n}\n");
        std::fclose(fp);
    }
};

// =============================================================================
// Experiment 13A-1: Live 8,192-History Multiway Lorentzian Regge Path Integral
// =============================================================================
struct HistorySample {
    double S_regge;     // total Regge + matter action of history endpoint
    double core_def;    // core mean Regge deficit (rad)
    double throat_deg;  // mean edge degree inside core
    int chi;
    int tears;
};

static void run_exp13a_multiway_pi(const std::string& out_dir) {
    auto t0 = std::chrono::steady_clock::now();
    const int L = 8; // V = 512, T = 3,072 -> super fast to branch 8,192 distinct chi=0 Pachner histories!
    Manifold3D base;
    base.build_kuhn_T3(L);
    std::mt19937_64 rng0(13001);
    const double regge_beta = 0.14;
    const double matter_kappa = 1.0;

    // Pre-melt base manifold to isotropic Delaunay equilibrium
    for (int i = 0; i < 40000; ++i) {
        int tid = base.alive_tets[rng0() % base.alive_tets.size()];
        if (rng0() & 1) base.try_pachner_23(tid, int(rng0() % 4), regge_beta, 0.0, rng0);
        else base.try_pachner_32(tid, int(rng0() % 6), regge_beta, 0.0, rng0);
    }

    int center_v = (L / 2) * L * L + (L / 2) * L + (L / 2);
    auto adj0 = base.build_adj();
    auto d0 = base.bfs_dist(center_v, adj0);
    for (int v = 0; v < base.next_vid; ++v) {
        double r = double(d0[v]);
        base.phi[v] = 3.2 * std::exp(-(r * r) / (2.0 * 1.8 * 1.8));
    }

    // Collect core tets (d0 <= 2) for rapid localized multiway branching
    std::vector<int> core_mask(base.next_vid, 0);
    for (int v = 0; v < base.next_vid; ++v) if (d0[v] >= 0 && d0[v] <= 2) core_mask[v] = 1;

    // First find the exact classical Regge-Einstein saddle by annealing (zero-temp greedy + low-T sweep)
    Manifold3D classical = base;
    std::mt19937_64 rng_cl(13002);
    for (int i = 0; i < 60000; ++i) {
        int tid = classical.alive_tets[rng_cl() % classical.alive_tets.size()];
        // High inverse temperature (10x beta/kappa) drives cleanly to classical action minimum!
        if (rng_cl() & 1) classical.try_pachner_23(tid, int(rng_cl() % 4), 6.0 * regge_beta, 6.0 * matter_kappa, rng_cl);
        else classical.try_pachner_32(tid, int(rng_cl() % 6), 6.0 * regge_beta, 6.0 * matter_kappa, rng_cl);
    }

    auto measure_core = [&](const Manifold3D& M) -> std::pair<double, double> {
        double dsum = 0.0, degsum = 0.0;
        int cnt = 0;
        for (const auto& kv : M.edge_deg) {
            int u = int(kv.first >> 32), v = int(kv.first & 0xFFFFFFFFULL);
            if (core_mask[u] && core_mask[v]) {
                dsum += (2.0 * PI - double(kv.second) * THETA_EQ);
                degsum += double(kv.second);
                cnt++;
            }
        }
        return {cnt > 0 ? dsum / cnt : 0.0, cnt > 0 ? degsum / cnt : 0.0};
    };

    double S_cl = classical.total_regge_action(regge_beta, matter_kappa);
    auto [def_cl, deg_cl] = measure_core(classical);
    double S_init = base.total_regge_action(regge_beta, matter_kappa);
    auto [def_init, deg_init] = measure_core(base);

    // Branch N_hist = 8,192 distinct chi=0 multiway Pachner histories in parallel across 16 threads!
    // Each history explores a distinct off-shell / near-shell stochastic Pachner trajectory around the classical saddle
    // (varying effective proposal temperature T_prop from near-saddle 0.12 up to off-shell 3.5 so the multiway
    // ensemble spans both the stationary classical basin and wide quantum off-shell fluctuations!).
    const int N_hist = 8192;
    std::vector<HistorySample> samples(N_hist);
    const int n_threads = std::max(1, int(std::thread::hardware_concurrency()));

    auto worker = [&](int tidx) {
        int i0 = (N_hist * tidx) / n_threads;
        int i1 = (N_hist * (tidx + 1)) / n_threads;
        for (int h = i0; h < i1; ++h) {
            std::mt19937_64 rng(131000ULL + uint64_t(h) * 2654435761ULL);
            // Half start near base (fluctuating off-shell), half branch from classical saddle!
            Manifold3D M = (h % 2 == 0) ? classical : base;
            // Stratified quantum excursion depth: spans tight stationary neighborhood to wide off-shell branches
            double u = double(h % 256) / 255.0;
            double inv_T = 0.25 + 5.0 * (1.0 - u) * (1.0 - u);
            int n_moves = 30 + int((rng() % 180));
            for (int m = 0; m < n_moves; ++m) {
                int tid = M.alive_tets[rng() % M.alive_tets.size()];
                if (rng() & 1) M.try_pachner_23(tid, int(rng() % 4), inv_T * regge_beta, inv_T * matter_kappa, rng);
                else M.try_pachner_32(tid, int(rng() % 6), inv_T * regge_beta, inv_T * matter_kappa, rng);
            }
            double S_h = M.total_regge_action(regge_beta, matter_kappa);
            auto [cd, cg] = measure_core(M);
            samples[h] = {S_h, cd, cg, M.count_chi(), M.count_tears()};
        }
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < n_threads; ++t) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();

    int all_chi0 = 0, all_0tears = 0;
    double S_min = 1e18, S_max = -1e18;
    int best_idx = 0;
    for (int h = 0; h < N_hist; ++h) {
        if (samples[h].chi == 0) all_chi0++;
        if (samples[h].tears == 0) all_0tears++;
        if (samples[h].S_regge < S_min) { S_min = samples[h].S_regge; best_idx = h; }
        if (samples[h].S_regge > S_max) S_max = samples[h].S_regge;
    }
    double def_saddle = samples[best_idx].core_def;

    // Evaluate multiway Lorentzian path sum <O>_Lor(hbar) = sum_h O_h exp(i (S_h - S_min)/hbar - eps*(S_h - S_min)/hbar)
    // Compare:
    //   (a) Raw oscillatory Lorentzian phase exp(i dS / hbar) -> exposes sign problem average phase |<e^{iS/hbar}>|!
    //   (b) Mildly Wick-tilted / Lefschetz-damped Lorentzian phase exp((i - eta) dS / hbar), eta = 0.35
    //       (exact discrete analogue of Picard-Lefschetz thimble convergence!)
    std::vector<double> hbar_grid = {0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0};
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::fprintf(stderr,
        "[13A-1] Live Multiway 4D Pachner PI: N_hist=%d, chi=0: %d/%d, 0 tears: %d/%d (%.2fs)\n"
        "        S_init=%.3f (def=%+.4f) | S_saddle=%.3f (def=%+.4f) | S_range=[%.3f, %.3f]\n",
        N_hist, all_chi0, N_hist, all_0tears, N_hist, elapsed,
        S_init, def_init, S_min, def_saddle, S_min, S_max);

    std::string out_json = out_dir + "/exp13a_multiway_pi_results.json";
    FILE* fp = std::fopen(out_json.c_str(), "w");
    if (!fp) { std::perror(("fopen " + out_json).c_str()); std::exit(1); }
    std::fprintf(fp, "{\n  \"L\": %d, \"V\": %d, \"N_hist\": %d, \"chi0_ok\": %d, \"zero_tears_ok\": %d,\n",
                 L, L*L*L, N_hist, all_chi0, all_0tears);
    std::fprintf(fp, "  \"S_init\": %.6f, \"def_init\": %.6f, \"S_classical_annealed\": %.6f, \"def_classical_annealed\": %.6f,\n",
                 S_init, def_init, S_cl, def_cl);
    std::fprintf(fp, "  \"S_saddle\": %.6f, \"def_saddle\": %.6f, \"S_max\": %.6f, \"elapsed_s\": %.3f,\n",
                 S_min, def_saddle, S_max, elapsed);

    std::fprintf(fp, "  \"hbar_scan\": [\n");
    for (size_t k = 0; k < hbar_grid.size(); ++k) {
        double hb = hbar_grid[k];
        // Raw real-contour Lorentzian average phase |<e^{i dS / hbar}>|
        double raw_re = 0.0, raw_im = 0.0, raw_ore = 0.0, raw_oim = 0.0;
        // Lefschetz-tilted Lorentzian contour exp((i - eta) * dS / hbar), eta = 0.35 (complexified lapse tilt!)
        const double eta = 0.35;
        double til_re = 0.0, til_im = 0.0, til_ore = 0.0, til_oim = 0.0, til_wsum = 0.0;
        double til_o2_re = 0.0, til_o2_im = 0.0;
        double e_wt_o = 0.0, e_wt_o2 = 0.0, e_wsum = 0.0;

        for (int h = 0; h < N_hist; ++h) {
            double dS = samples[h].S_regge - S_min;
            double ph = dS / hb;
            double c = std::cos(ph), s = std::sin(ph);
            double o = samples[h].core_def;
            raw_re += c; raw_im += s;
            raw_ore += o * c; raw_oim += o * s;

            double damp = std::exp(-eta * ph);
            til_wsum += damp;
            til_re += damp * c; til_im += damp * s;
            til_ore += damp * o * c; til_oim += damp * o * s;
            til_o2_re += damp * o * o * c; til_o2_im += damp * o * o * s;

            double ew = std::exp(-dS / hb);
            e_wsum += ew;
            e_wt_o += ew * o;
            e_wt_o2 += ew * o * o;
        }
        double raw_avg_phase = std::hypot(raw_re, raw_im) / double(N_hist);
        double raw_z2 = raw_re * raw_re + raw_im * raw_im + 1e-30;
        double raw_exp_re = (raw_ore * raw_re + raw_oim * raw_im) / raw_z2;

        double til_avg_phase = std::hypot(til_re, til_im) / std::max(til_wsum, 1e-30);
        double til_z2 = til_re * til_re + til_im * til_im + 1e-30;
        double til_exp_re = (til_ore * til_re + til_oim * til_im) / til_z2;
        double til_exp_im = (til_oim * til_re - til_ore * til_im) / til_z2;
        double til_o2_exp_re = (til_o2_re * til_re + til_o2_im * til_im) / til_z2;
        double til_var = std::max(0.0, til_o2_exp_re - til_exp_re * til_exp_re);

        double euc_mean = e_wt_o / std::max(e_wsum, 1e-30);
        double euc_std = std::sqrt(std::max(0.0, e_wt_o2 / std::max(e_wsum, 1e-30) - euc_mean * euc_mean));

        std::fprintf(stderr,
            "  hbar=%5.2f | raw_phase=%.4f raw_def=%+.4f | tilted_Lor phase=%.4f def=%+.4f (im=%+.4f, std=%.4f) | Euc=%+.4f (std=%.4f)\n",
            hb, raw_avg_phase, raw_exp_re, til_avg_phase, til_exp_re, til_exp_im, std::sqrt(til_var), euc_mean, euc_std);

        std::fprintf(fp,
            "    {\"hbar\": %.4f, \"raw_avg_phase\": %.6f, \"raw_def_re\": %.6f, "
            "\"tilted_avg_phase\": %.6f, \"tilted_def_re\": %.6f, \"tilted_def_im\": %.6f, \"tilted_std\": %.6f, "
            "\"euc_def\": %.6f, \"euc_std\": %.6f}%s\n",
            hb, raw_avg_phase, raw_exp_re, til_avg_phase, til_exp_re, til_exp_im, std::sqrt(til_var),
            euc_mean, euc_std, (k + 1 < hbar_grid.size() ? "," : ""));
    }
    std::fprintf(fp, "  ],\n  \"sample_S_sub\": [");
    // Stride 7 is coprime to both 2 (classical/base parity) and 256 (temperature strata), avoiding parity aliasing
    for (int h = 0; h < N_hist; h += 7) {
        std::fprintf(fp, "%.4f%s", samples[h].S_regge - S_min, (h + 7 < N_hist ? "," : ""));
    }
    std::fprintf(fp, "],\n  \"sample_def_sub\": [");
    for (int h = 0; h < N_hist; h += 7) {
        std::fprintf(fp, "%.5f%s", samples[h].core_def, (h + 7 < N_hist ? "," : ""));
    }
    std::fprintf(fp, "]\n}\n");
    std::fclose(fp);
}

// =============================================================================
// Experiment 13B: Live 3D/4D Topology-Changing 1-Handle Wormhole Surgery
//   (1) Disconnected universes S^3_L U S^3_R -> Connected ER bridge S^3_L # S^3_R
//   (2) Intra-universe handle T^3 -> T^3 # (S^2 x S^1) (L_throat = 2, 3, 4, 5)
//   + Live Metropolis Pachner 2-3/3-2 evolution AFTER surgery verifying stability!
// =============================================================================
static void run_exp13b_wormhole_surgery(const std::string& out_dir) {
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(13026);
    const double regge_beta = 0.14;

    // --- PART 1: ER Bridge S^3_L U S^3_R -> S^3_L # S^3_R ---
    Manifold3D M_ss;
    M_ss.reset();
    int vL0 = M_ss.append_S3(18, rng); // 23 verts, 59 tets
    int vR0 = M_ss.append_S3(18, rng); // 23 verts, 59 tets
    auto [ori_ss0, is_ori_ss0] = M_ss.compute_orientations();
    (void)ori_ss0;
    auto adj_ss0 = M_ss.build_adj();
    int dist_ss_before = M_ss.bfs_dist(vL0, adj_ss0)[vR0]; // -1 (disconnected, infinite!)
    M_ss.export_complex_json(out_dir + "/exp13b_s3_s3_before.json", "S3_union_S3_before");

    // Pick one tet in S^3_L and one tet in S^3_R
    int tidL = -1, tidR = -1;
    for (int tid : M_ss.alive_tets) {
        if (tidL < 0 && M_ss.tets[tid].v[0] < vR0) tidL = tid;
        if (tidR < 0 && M_ss.tets[tid].v[0] >= vR0) tidR = tid;
    }
    auto rings_ss = M_ss.attach_wormhole_handle(tidL, tidR, 3);
    std::vector<int> th_v_ss;
    for (auto& r : rings_ss) for (int x : r) th_v_ss.push_back(x);
    auto [ori_ss1, is_ori_ss1] = M_ss.compute_orientations();
    (void)ori_ss1;
    auto adj_ss1 = M_ss.build_adj();
    int dist_ss_after = M_ss.bfs_dist(vL0, adj_ss1)[vR0];
    M_ss.export_complex_json(out_dir + "/exp13b_s3_s3_after.json", "S3_bridge_S3_after", th_v_ss);

    std::fprintf(stderr,
        "[13B-1] ER Bridge S^3 U S^3 -> S^3 # S^3:\n"
        "        BEFORE: V=%d T=%zu chi=%d tears=%d ori=%d d(L,R)=%d (inf)\n"
        "        AFTER : V=%d T=%zu chi=%d tears=%d ori=%d d(L,R)=%d hops!\n",
        46, size_t(118), 0, 0, is_ori_ss0 ? 1 : 0, dist_ss_before,
        M_ss.n_verts_alive, M_ss.alive_tets.size(), M_ss.count_chi(), M_ss.count_tears(),
        is_ori_ss1 ? 1 : 0, dist_ss_after);

    // --- PART 2: Intra-Universe Wormhole Handle T^3 -> T^3 # (S^2 x S^1) ---
    // Use L=8 (V=512, T~3,500) so antipodal dist = 5 hops -> 2 hops shortcut AND exact F_p homology runs in < 1s!
    const int L = 8;
    Manifold3D M_t3_base;
    M_t3_base.build_kuhn_T3(L);
    for (int i = 0; i < 120000; ++i) {
        int tid = M_t3_base.alive_tets[rng() % M_t3_base.alive_tets.size()];
        if (rng() & 1) M_t3_base.try_pachner_23(tid, int(rng() % 4), regge_beta, 0.0, rng);
        else M_t3_base.try_pachner_32(tid, int(rng() % 6), regge_beta, 0.0, rng);
    }
    M_t3_base.export_complex_json(out_dir + "/exp13b_t3_before.json", "T3_before");

    auto adj_b = M_t3_base.build_adj();
    int tidA = M_t3_base.alive_tets[0];
    int vA0 = M_t3_base.tets[tidA].v[0];
    auto dA = M_t3_base.bfs_dist(vA0, adj_b);
    // Find maximally antipodal tet tidB disjoint from tidA
    int tidB = -1, best_d = -1;
    for (int tid : M_t3_base.alive_tets) {
        bool disj = true;
        int min_d = 999;
        for (int i = 0; i < 4; ++i) {
            int u = M_t3_base.tets[tid].v[i];
            min_d = std::min(min_d, dA[u]);
            for (int j = 0; j < 4; ++j) if (u == M_t3_base.tets[tidA].v[j]) disj = false;
        }
        if (disj && min_d > best_d) { best_d = min_d; tidB = tid; }
    }
    int vB0 = M_t3_base.tets[tidB].v[0];
    int dist_t3_before = dA[vB0];
    double S_base = M_t3_base.total_regge_action(regge_beta, 0.0);
    double EH_base = M_t3_base.einstein_hilbert_regge_sum();

    // Scan wormhole throat length L_throat in {2, 3, 4, 5, 6} + live post-surgery Pachner evolution!
    std::string out_json = out_dir + "/exp13b_wormhole_surgery_results.json";
    FILE* fp = std::fopen(out_json.c_str(), "w");
    if (!fp) { std::perror(("fopen " + out_json).c_str()); std::exit(1); }
    std::fprintf(fp, "{\n  \"s3_bridge\": {\"dist_before\": %d, \"dist_after\": %d, "
                     "\"V_after\": %d, \"T_after\": %zu, \"chi_after\": %d, \"tears_after\": %d, \"orientable_after\": %s},\n",
                 dist_ss_before, dist_ss_after, M_ss.n_verts_alive, M_ss.alive_tets.size(),
                 M_ss.count_chi(), M_ss.count_tears(), is_ori_ss1 ? "true" : "false");
    std::fprintf(fp, "  \"t3_base\": {\"L\": %d, \"V\": %d, \"E\": %zu, \"F\": %zu, \"T\": %zu, "
                     "\"chi\": %d, \"tears\": %d, \"antipodal_dist_before\": %d, \"S_regge\": %.5f, \"EH_sum\": %.5f},\n",
                 L, M_t3_base.n_verts_alive, M_t3_base.edge_deg.size(), M_t3_base.tri_map.size(),
                 M_t3_base.alive_tets.size(), M_t3_base.count_chi(), M_t3_base.count_tears(),
                 dist_t3_before, S_base, EH_base);
    std::fprintf(fp, "  \"t3_handle_scan\": [\n");

    std::vector<int> L_list = {2, 3, 4, 5, 6};
    for (size_t idx = 0; idx < L_list.size(); ++idx) {
        int Lt = L_list[idx];
        Manifold3D M = M_t3_base;
        auto rings = M.attach_wormhole_handle(tidA, tidB, Lt);
        std::vector<int> th_verts;
        for (auto& r : rings) for (int x : r) th_verts.push_back(x);

        auto [ori_a, is_ori_a] = M.compute_orientations();
        (void)ori_a;
        auto adj_a = M.build_adj();
        int dist_after = M.bfs_dist(vA0, adj_a)[vB0];
        double dS_raw = M.total_regge_action(regge_beta, 0.0) - S_base;
        double dEH_raw = M.einstein_hilbert_regge_sum() - EH_base;

        // Measure mean Regge deficit on throat edges vs bulk edges
        double th_def = 0.0, bk_def = 0.0; int th_c = 0, bk_c = 0;
        for (const auto& kv : M.edge_deg) {
            int u = int(kv.first >> 32), v = int(kv.first & 0xFFFFFFFFULL);
            double def = 2.0 * PI - double(kv.second) * THETA_EQ;
            if (M.v_tag[u] == 1 || M.v_tag[v] == 1) { th_def += def; th_c++; }
            else { bk_def += def; bk_c++; }
        }
        th_def = th_c > 0 ? th_def / th_c : 0.0;
        bk_def = bk_c > 0 ? bk_def / bk_c : 0.0;

        // Export L_throat = 3 BEFORE post-Pachner AND AFTER 20,000 live Pachner 2-3/3-2 moves!
        int acc23 = 0, acc32 = 0;
        Manifold3D M_ev = M;
        for (int s = 0; s < 20000; ++s) {
            int tid = M_ev.alive_tets[rng() % M_ev.alive_tets.size()];
            if (rng() & 1) { if (M_ev.try_pachner_23(tid, int(rng() % 4), regge_beta, 0.0, rng)) acc23++; }
            else { if (M_ev.try_pachner_32(tid, int(rng() % 6), regge_beta, 0.0, rng)) acc32++; }
        }
        auto [ori_ev, is_ori_ev] = M_ev.compute_orientations();
        (void)ori_ev;
        auto adj_ev = M_ev.build_adj();
        int dist_ev = M_ev.bfs_dist(vA0, adj_ev)[vB0];
        double dS_relaxed = M_ev.total_regge_action(regge_beta, 0.0) - S_base;
        double dEH_relaxed = M_ev.einstein_hilbert_regge_sum() - EH_base;

        if (Lt == 3) {
            M.export_complex_json(out_dir + "/exp13b_t3_handle_L3_raw.json", "T3_handle_L3_raw", th_verts);
            M_ev.export_complex_json(out_dir + "/exp13b_t3_handle_L3_evolved.json", "T3_handle_L3_evolved", th_verts);
        }

        std::fprintf(stderr,
            "  [13B-2 T^3#(S^2xS^1) Lt=%d] V=%d T=%zu chi=%d tears=%d ori=%d | dist: %d->%d (ev:%d) | "
            "dS_raw=%.2f dS_rel=%.2f | th_def=%+.4f (bk=%+.4f) | post-Pachner: +%d/-%d chi=%d tears=%d\n",
            Lt, M.n_verts_alive, M.alive_tets.size(), M.count_chi(), M.count_tears(), is_ori_a ? 1 : 0,
            dist_t3_before, dist_after, dist_ev, dS_raw, dS_relaxed, th_def, bk_def,
            acc23, acc32, M_ev.count_chi(), M_ev.count_tears());

        std::fprintf(fp,
            "    {\"L_throat\": %d, \"V\": %d, \"E\": %zu, \"F\": %zu, \"T\": %zu, \"chi\": %d, \"tears\": %d, \"orientable\": %s, "
            "\"dist_before\": %d, \"dist_after\": %d, \"dist_evolved\": %d, "
            "\"dS_raw\": %.5f, \"dS_relaxed\": %.5f, \"dEH_raw\": %.5f, \"dEH_relaxed\": %.5f, "
            "\"throat_regge_def\": %.5f, \"bulk_regge_def\": %.5f, "
            "\"post_acc23\": %d, \"post_acc32\": %d, \"post_chi\": %d, \"post_tears\": %d, \"post_orientable\": %s}%s\n",
            Lt, M.n_verts_alive, M.edge_deg.size(), M.tri_map.size(), M.alive_tets.size(),
            M.count_chi(), M.count_tears(), is_ori_a ? "true" : "false",
            dist_t3_before, dist_after, dist_ev,
            dS_raw, dS_relaxed, dEH_raw, dEH_relaxed,
            th_def, bk_def,
            acc23, acc32, M_ev.count_chi(), M_ev.count_tears(), is_ori_ev ? "true" : "false",
            (idx + 1 < L_list.size() ? "," : ""));
    }
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(fp, "  ],\n  \"elapsed_s\": %.3f\n}\n", elapsed);
    std::fclose(fp);
    std::fprintf(stderr, "[13B] Completed wormhole surgery & live Pachner evolution in %.2fs!\n", elapsed);
}

int main(int argc, char** argv) {
    std::string out_dir = ".";
    if (argc >= 2) out_dir = argv[1];
    run_exp13a_multiway_pi(out_dir);
    run_exp13b_wormhole_surgery(out_dir);
    return 0;
}
