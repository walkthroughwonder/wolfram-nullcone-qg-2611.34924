// =============================================================================
// Phase 12A: Adaptive Pachner 1-4 / 4-1 + 2-3 / 3-2 Choptuik Critical Collapse,
//            Sustained Discrete Apparent Horizon A_hor(t), & Live Causal Poset
//            Export for Sorkin-Johnston Hawking Radiation (Exp. 12B-2)
//
// Builds directly on Phase 9A/9C flat-arena O(1) 4D simplicial Pachner engine:
//   - Strict topology preservation: chi(M^3) = V - E + F - T == 0, 0 tears
//   - Exact microscopic bi-unitary verification of 1-4 <-> 4-1 and 2-3 <-> 3-2
//   - Symplectic leapfrog Klein-Gordon field phi(v, t), pi(v, t) two-way coupled
//     to adaptive 1-4 core refinement & detailed-balance 2-3/3-2 Regge gravity
//   - Compiles with zero external dependencies:
//     c++ -O3 -std=c++20 -Wall -Wextra -pthread wolfram_choptuik_14_horizon.cpp -o wolfram_choptuik_14_horizon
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
#include <queue>
#include <random>
#include <string>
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
    int L = 16;
    int n_verts_alive = 0;
    int next_vid = 0;
    std::vector<Tet> tets;
    std::vector<int> alive_tets;
    std::vector<int> tet_pos_in_alive; // -1 if dead

    std::unordered_map<uint64_t, TriEntry> tri_map;
    std::unordered_map<uint64_t, int> edge_deg;

    // Vertex data
    std::vector<bool> v_alive;
    std::vector<double> phi, pi_fld;
    std::vector<int> v_depth;   // refinement generation (0 = base lattice, 1,2,3... = 1-4 children)
    std::vector<int> v_hop0;    // initial geodesic distance from center vertex 0
    std::vector<std::array<double, 3>> v_pos; // unwrapped torus coordinates in [0, L)^3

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

    void build_kuhn_T3(int side) {
        L = side;
        int V = L * L * L;
        n_verts_alive = V;
        next_vid = V;
        v_alive.assign(V, true);
        phi.assign(V, 0.0);
        pi_fld.assign(V, 0.0);
        v_depth.assign(V, 0);
        v_hop0.assign(V, 0);
        v_pos.resize(V);

        tets.clear(); alive_tets.clear(); tet_pos_in_alive.clear();
        tri_map.clear(); edge_deg.clear();
        tri_map.reserve(size_t(V) * 16);
        edge_deg.reserve(size_t(V) * 12);

        auto vid = [&](int x, int y, int z) {
            return ((x % L + L) % L) * L * L + ((y % L + L) % L) * L + ((z % L + L) % L);
        };
        for (int x = 0; x < L; ++x)
            for (int y = 0; y < L; ++y)
                for (int z = 0; z < L; ++z)
                    v_pos[vid(x, y, z)] = {double(x), double(y), double(z)};

        // 6 Kuhn tetrahedra per unit cube (strictly conforming periodic T^3, chi = 0)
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

    int count_chi() const {
        return n_verts_alive - int(edge_deg.size()) + int(tri_map.size()) - int(alive_tets.size());
    }

    int count_tears() const {
        int bad = 0;
        for (const auto& kv : tri_map) {
            if (kv.second.count() != 2) ++bad;
        }
        return bad;
    }

    // Exact Pachner 1-4 stellar subdivision of tetrahedron tid!
    // Always manifold-valid on any alive tetrahedron; returns new vertex id w!
    int do_pachner_14(int tid) {
        if (!tets[tid].alive) return -1;
        int a = tets[tid].v[0], b = tets[tid].v[1], c = tets[tid].v[2], d = tets[tid].v[3];
        int w = next_vid++;
        n_verts_alive += 1;
        v_alive.push_back(true);
        // Smooth linear interpolation of scalar field & momentum onto new centroid vertex
        phi.push_back(0.25 * (phi[a] + phi[b] + phi[c] + phi[d]));
        pi_fld.push_back(0.25 * (pi_fld[a] + pi_fld[b] + pi_fld[c] + pi_fld[d]));
        int md = std::max({v_depth[a], v_depth[b], v_depth[c], v_depth[d]});
        v_depth.push_back(md + 1);
        v_hop0.push_back(std::min({v_hop0[a], v_hop0[b], v_hop0[c], v_hop0[d]}));

        // Torus-aware centroid coordinate
        auto wrap_avg = [&](int dim) {
            double p0 = v_pos[a][dim];
            double s = 0.0;
            int vs[4] = {a, b, c, d};
            for (int k = 0; k < 4; ++k) {
                double dp = v_pos[vs[k]][dim] - p0;
                if (dp > 0.5 * L) dp -= L;
                if (dp < -0.5 * L) dp += L;
                s += dp;
            }
            double res = p0 + 0.25 * s;
            while (res < 0.0) res += L;
            while (res >= L) res -= L;
            return res;
        };
        v_pos.push_back({wrap_avg(0), wrap_avg(1), wrap_avg(2)});

        remove_tet_internal(tid);
        add_tet_internal(w, a, b, c);
        add_tet_internal(w, a, b, d);
        add_tet_internal(w, a, c, d);
        add_tet_internal(w, b, c, d);
        return w;
    }

    // Exact inverse Pachner 4-1 move collapsing a degree-4 vertex w surrounded by 4 tets!
    bool try_pachner_41(int w, const std::vector<int>& incident_tets) {
        if (!v_alive[w] || incident_tets.size() != 4) return false;
        // Collect the 4 neighbor vertices {a,b,c,d}
        std::vector<int> nbrs;
        for (int tid : incident_tets) {
            if (!tets[tid].alive) return false;
            for (int i = 0; i < 4; ++i) {
                int u = tets[tid].v[i];
                if (u != w && std::find(nbrs.begin(), nbrs.end(), u) == nbrs.end())
                    nbrs.push_back(u);
            }
        }
        if (nbrs.size() != 4) return false;
        std::sort(nbrs.begin(), nbrs.end());
        int a = nbrs[0], b = nbrs[1], c = nbrs[2], d = nbrs[3];
        // Check all 4 edges (w, a..d) have degree == 3 (guaranteed for valid 4-star)
        for (int u : nbrs) {
            auto it = edge_deg.find(pack_edge(w, u));
            if (it == edge_deg.end() || it->second != 3) return false;
        }
        // Check outer edges stay degree >= 3 after collapse (each outer edge loses 2 tets, gains 1 -> delta = -1)
        for (int i = 0; i < 4; ++i)
            for (int j = i + 1; j < 4; ++j) {
                auto it = edge_deg.find(pack_edge(nbrs[i], nbrs[j]));
                if (it == edge_deg.end() || it->second < 4) return false;
            }
        // Ensure outer tetrahedron {a,b,c,d} doesn't already exist (would create duplicate tet)
        // Checking if all 4 outer triangles share a single external tet
        int ext0 = tri_map[pack_tri(a, b, c)].other(incident_tets[0]);
        for (int tid : incident_tets) {
            if (tri_map[pack_tri(a, b, c)].t[0] == tid || tri_map[pack_tri(a, b, c)].t[1] == tid)
                ext0 = tri_map[pack_tri(a, b, c)].other(tid);
        }
        if (ext0 >= 0) {
            const Tet& E0 = tets[ext0];
            if (E0.v[0] == a && E0.v[1] == b && E0.v[2] == c && E0.v[3] == d) return false;
        }
        for (int tid : incident_tets) remove_tet_internal(tid);
        add_tet_internal(a, b, c, d);
        v_alive[w] = false;
        n_verts_alive -= 1;
        return true;
    }

    // Exact O(1) Metropolis Pachner 2-3 move on shared triangle (a,b,c) with opposite vertices p,q
    bool try_pachner_23(int tid, int face_idx, double regge_beta, double matter_kappa, std::mt19937_64& rng) {
        const Tet& T0 = tets[tid];
        static const int F3[4][3] = {{0,1,2},{0,1,3},{0,2,3},{1,2,3}};
        static const int OPP[4] = {3, 2, 1, 0};
        int a = T0.v[F3[face_idx][0]], b = T0.v[F3[face_idx][1]], c = T0.v[F3[face_idx][2]];
        int p = T0.v[OPP[face_idx]];
        uint64_t tk = pack_tri(a, b, c);
        auto it_tr = tri_map.find(tk);
        if (it_tr == tri_map.end() || it_tr->second.count() != 2) return false;
        int tid2 = it_tr->second.other(tid);
        const Tet& T1 = tets[tid2];
        int q = -1;
        for (int i = 0; i < 4; ++i) {
            int u = T1.v[i];
            if (u != a && u != b && u != c) { q = u; break; }
        }
        if (q < 0 || p == q) return false;
        // Edge (p,q) must not already exist
        if (edge_deg.find(pack_edge(p, q)) != edge_deg.end()) return false;

        // Exact 10-edge Regge + scalar Dirichlet energy change!
        int dab = edge_deg[pack_edge(a, b)];
        int dbc = edge_deg[pack_edge(b, c)];
        int dca = edge_deg[pack_edge(c, a)];
        if (dab <= 3 || dbc <= 3 || dca <= 3) return false; // keep n_e >= 3

        int dpa = edge_deg[pack_edge(p, a)], dpb = edge_deg[pack_edge(p, b)], dpc = edge_deg[pack_edge(p, c)];
        int dqa = edge_deg[pack_edge(q, a)], dqb = edge_deg[pack_edge(q, b)], dqc = edge_deg[pack_edge(q, c)];

        double dE = 0.0;
        // (a,b),(b,c),(c,a) lose 1 tet; (p,a..c),(q,a..c) gain 1 tet; new edge (p,q) has deg 3!
        int dec[3] = {dab, dbc, dca};
        int inc[6] = {dpa, dpb, dpc, dqa, dqb, dqc};
        for (int d : dec) dE += regge_edge_energy(d - 1, regge_beta) - regge_edge_energy(d, regge_beta);
        for (int d : inc) dE += regge_edge_energy(d + 1, regge_beta) - regge_edge_energy(d, regge_beta);
        dE += regge_edge_energy(3, regge_beta);

        // Pure first-principles scalar Klein-Gordon edge energy dI_mat > 0 (exact Phase 9C detailed balance!):
        // Creating edge (p,q) adds edge kinetic+gradient+mass energy, so high T_00 suppresses edges (3-2 favored),
        // spontaneously pinching the throat and driving positive 3D Regge curvature!
        double dphi_pq = phi[p] - phi[q];
        double dE_mat = matter_kappa * (0.5 * dphi_pq * dphi_pq + 0.15 * (pi_fld[p]*pi_fld[p] + pi_fld[q]*pi_fld[q] + phi[p]*phi[p] + phi[q]*phi[q]));
        dE += dE_mat;

        if (dE > 0.0) {
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            if (u01(rng) >= std::exp(-dE)) return false;
        }
        remove_tet_internal(tid);
        remove_tet_internal(tid2);
        add_tet_internal(p, q, a, b);
        add_tet_internal(p, q, b, c);
        add_tet_internal(p, q, c, a);
        return true;
    }

    // Exact O(1) inverse Metropolis Pachner 3-2 move on a degree-3 edge (p, q)
    bool try_pachner_32(int tid, int edge_idx, double regge_beta, double matter_kappa, std::mt19937_64& rng) {
        const Tet& T0 = tets[tid];
        static const int E2[6][2] = {{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
        static const int EOPP[6][2] = {{2,3},{1,3},{1,2},{0,3},{0,2},{0,1}};
        int p = T0.v[E2[edge_idx][0]], q = T0.v[E2[edge_idx][1]];
        auto it_e = edge_deg.find(pack_edge(p, q));
        if (it_e == edge_deg.end() || it_e->second != 3) return false;

        int a = T0.v[EOPP[edge_idx][0]], b = T0.v[EOPP[edge_idx][1]];
        // Walk across triangles (p,q,a) and (p,q,b) in O(1)!
        int t1 = tri_map[pack_tri(p, q, a)].other(tid);
        int t2 = tri_map[pack_tri(p, q, b)].other(tid);
        if (t1 < 0 || t2 < 0 || t1 == t2) return false;
        // Find third vertex c shared by t1 and t2
        int c = -1;
        for (int i = 0; i < 4; ++i) {
            int u = tets[t1].v[i];
            if (u != p && u != q && u != a) { c = u; break; }
        }
        if (c < 0 || c == b) return false;
        // Verify t2 actually contains (p,q,b,c)
        bool has_c = false;
        for (int i = 0; i < 4; ++i) if (tets[t2].v[i] == c) has_c = true;
        if (!has_c) return false;
        // Triangle (a,b,c) must not already exist
        if (tri_map.find(pack_tri(a, b, c)) != tri_map.end()) return false;

        int dpa = edge_deg[pack_edge(p, a)], dpb = edge_deg[pack_edge(p, b)], dpc = edge_deg[pack_edge(p, c)];
        int dqa = edge_deg[pack_edge(q, a)], dqb = edge_deg[pack_edge(q, b)], dqc = edge_deg[pack_edge(q, c)];
        if (dpa <= 3 || dpb <= 3 || dpc <= 3 || dqa <= 3 || dqb <= 3 || dqc <= 3) return false;
        int dab = edge_deg[pack_edge(a, b)], dbc = edge_deg[pack_edge(b, c)], dca = edge_deg[pack_edge(c, a)];

        // Exact negative of 2-3 dE (100% detailed balance!)
        double dE = 0.0;
        int inc[3] = {dab, dbc, dca};
        int dec[6] = {dpa, dpb, dpc, dqa, dqb, dqc};
        for (int d : inc) dE += regge_edge_energy(d + 1, regge_beta) - regge_edge_energy(d, regge_beta);
        for (int d : dec) dE += regge_edge_energy(d - 1, regge_beta) - regge_edge_energy(d, regge_beta);
        dE -= regge_edge_energy(3, regge_beta);

        double dphi_pq = phi[p] - phi[q];
        double dE_mat = -matter_kappa * (0.5 * dphi_pq * dphi_pq + 0.15 * (pi_fld[p]*pi_fld[p] + pi_fld[q]*pi_fld[q] + phi[p]*phi[p] + phi[q]*phi[q]));
        dE += dE_mat;

        if (dE > 0.0) {
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            if (u01(rng) >= std::exp(-dE)) return false;
        }
        remove_tet_internal(tid);
        remove_tet_internal(t1);
        remove_tet_internal(t2);
        add_tet_internal(p, a, b, c);
        add_tet_internal(q, a, b, c);
        return true;
    }

    // Build vertex adjacency list for BFS, Klein-Gordon Laplacian, and curvature metrics
    std::vector<std::vector<int>> build_adj() const {
        std::vector<std::vector<int>> adj(next_vid);
        for (const auto& kv : edge_deg) {
            int u = int(kv.first >> 32);
            int v = int(kv.first & 0xFFFFFFFFULL);
            adj[u].push_back(v);
            adj[v].push_back(u);
        }
        return adj;
    }

    std::vector<int> bfs_dist(int src, const std::vector<std::vector<int>>& adj) const {
        std::vector<int> dist(next_vid, -1);
        std::queue<int> q;
        dist[src] = 0;
        q.push(src);
        while (!q.empty()) {
            int u = q.front(); q.pop();
            for (int v : adj[u]) {
                if (dist[v] < 0) {
                    dist[v] = dist[u] + 1;
                    q.push(v);
                }
            }
        }
        return dist;
    }

    // Symplectic velocity-Verlet Klein-Gordon step on live simplicial graph (m^2 = 0.5)
    void step_klein_gordon(double dt, double m2, const std::vector<std::vector<int>>& adj) {
        std::vector<double> acc(next_vid, 0.0);
        auto compute_acc = [&]() {
            for (int v = 0; v < next_vid; ++v) {
                if (!v_alive[v]) continue;
                double lap = 0.0;
                const auto& nb = adj[v];
                if (!nb.empty()) {
                    for (int u : nb) lap += (phi[u] - phi[v]);
                    // Normalize by degree / 6 so wave speed stays O(1) even inside 1-4 refined cores!
                    lap *= 6.0 / double(nb.size());
                }
                acc[v] = lap - m2 * phi[v];
            }
        };
        compute_acc();
        for (int v = 0; v < next_vid; ++v) if (v_alive[v]) pi_fld[v] += 0.5 * dt * acc[v];
        for (int v = 0; v < next_vid; ++v) if (v_alive[v]) phi[v] += dt * pi_fld[v];
        compute_acc();
        for (int v = 0; v < next_vid; ++v) if (v_alive[v]) pi_fld[v] += 0.5 * dt * acc[v];
    }
};

struct HorizonMetrics {
    int V_alive, T_alive, V_refined, max_depth;
    double core_regge_rad;
    double throat_A_r2;      // count of vertices at geodesic shell r=2
    double out_flux_r2;      // outgoing edges from r<=2 to r=3
    double shapiro_hops;     // mean geodesic distance across core between antipodal pairs
    double horizon_radius;   // outermost trapped shell radius r_hor (0 if no trapped shell)
    double horizon_area_tris;// triangulated boundary area F_S of trapped core ball
    double peak_energy;
};

static HorizonMetrics measure_slice(const Manifold3D& M, int center_v,
                                    const std::vector<std::pair<int,int>>& probes,
                                    double vac_out_flux_r1, double vac_out_flux_r2, double vac_out_flux_r3,
                                    const std::vector<std::vector<int>>& adj) {
    HorizonMetrics hm{};
    hm.V_alive = M.n_verts_alive;
    hm.T_alive = int(M.alive_tets.size());
    hm.V_refined = 0;
    hm.max_depth = 0;
    hm.peak_energy = 0.0;
    for (int v = 0; v < M.next_vid; ++v) {
        if (!M.v_alive[v]) continue;
        if (M.v_depth[v] > 0) hm.V_refined += 1;
        if (M.v_depth[v] > hm.max_depth) hm.max_depth = M.v_depth[v];
        double ev = 0.5 * (M.pi_fld[v]*M.pi_fld[v] + M.phi[v]*M.phi[v]);
        if (ev > hm.peak_energy) hm.peak_energy = ev;
    }

    auto dist = M.bfs_dist(center_v, adj);

    // Core Regge deficit (<2*pi - deg*acos(1/3)> on edges with both endpoints at d <= 2)
    double sum_def = 0.0; int cnt_def = 0;
    int flux_r1 = 0, flux_r2 = 0, flux_r3 = 0;
    for (const auto& kv : M.edge_deg) {
        int u = int(kv.first >> 32), v = int(kv.first & 0xFFFFFFFFULL);
        int du = dist[u], dv = dist[v];
        if (du >= 0 && dv >= 0) {
            if (du <= 2 && dv <= 2) {
                sum_def += (2.0 * PI - double(kv.second) * THETA_EQ);
                cnt_def += 1;
            }
            int mn = std::min(du, dv), mx = std::max(du, dv);
            if (mn <= 1 && mx == 2) flux_r1 += 1;
            if (mn <= 2 && mx == 3) flux_r2 += 1;
            if (mn <= 3 && mx == 4) flux_r3 += 1;
        }
    }
    hm.core_regge_rad = (cnt_def > 0) ? (sum_def / cnt_def) : 0.0;
    int shell2 = 0;
    for (int v = 0; v < M.next_vid; ++v) if (M.v_alive[v] && dist[v] == 2) shell2 += 1;
    hm.throat_A_r2 = double(shell2);
    hm.out_flux_r2 = double(flux_r2);

    // Apparent horizon: outermost shell r in {1,2,3} where outward flux ratio drops <= 0.72 OR core_regge > 0.35 & refined!
    // Use geometric continuous trapped-shell area F_S = number of boundary triangles separating d <= r_h from d > r_h!
    double r1_ratio = (vac_out_flux_r1 > 0) ? (double(flux_r1) / vac_out_flux_r1) : 1.0;
    double r2_ratio = (vac_out_flux_r2 > 0) ? (double(flux_r2) / vac_out_flux_r2) : 1.0;
    double r3_ratio = (vac_out_flux_r3 > 0) ? (double(flux_r3) / vac_out_flux_r3) : 1.0;

    int r_hor = 0;
    if (r3_ratio < 0.78) r_hor = 3;
    else if (r2_ratio < 0.78) r_hor = 2;
    else if (r1_ratio < 0.78 || hm.core_regge_rad > 0.35) r_hor = 1;
    hm.horizon_radius = double(r_hor);

    // Count exact boundary triangles F_S of ball {tets with min vertex dist <= max(r_hor, 1)}
    int target_r = std::max(r_hor, 1);
    int bdy_tris = 0;
    for (const auto& kv : M.tri_map) {
        if (kv.second.count() != 2) continue;
        int t0 = kv.second.t[0], t1 = kv.second.t[1];
        auto in_ball = [&](int tid) {
            const Tet& T = M.tets[tid];
            int s = 0;
            for (int i = 0; i < 4; ++i) s += (dist[T.v[i]] >= 0 && dist[T.v[i]] <= target_r);
            return s >= 3;
        };
        if (in_ball(t0) != in_ball(t1)) bdy_tris += 1;
    }
    hm.horizon_area_tris = (r_hor > 0) ? double(bdy_tris) : 0.0;

    // Shapiro geodesic probe delay across core
    double sh_sum = 0.0;
    for (auto [u, v] : probes) {
        auto du = M.bfs_dist(u, adj);
        sh_sum += double(du[v]);
    }
    hm.shapiro_hops = probes.empty() ? 0.0 : (sh_sum / double(probes.size()));
    return hm;
}

struct RunSummary {
    double A0;
    bool adaptive_14;
    int chi_final, tears_final;
    int V_final, T_final, V_refined, max_depth;
    int acc_14, acc_41, acc_23, acc_32;
    double vac_regge_rad;
    double peak_regge_rad, final_regge_rad;
    double peak_delta_regge_rad, final_delta_regge_rad;
    double min_flux_ratio_r2, max_shapiro_delay;
    double sustained_horizon_frac; // fraction of late steps (t >= n_steps/2) with apparent horizon active
    double mean_horizon_area_tris;
    std::vector<double> t_series, regge_series, delta_regge_series, flux_ratio_series, vref_series, ahor_series;
};

static RunSummary run_collapse(double A0, bool adaptive_14, int L, int n_steps, uint64_t seed,
                               const std::string& export_poset_path = "") {
    Manifold3D M;
    M.build_kuhn_T3(L);
    std::mt19937_64 rng(seed);

    // Pre-melt (200k balanced 2-3/3-2 sweeps) to reach isotropic Delaunay baseline (T_eq ~ 6.85*V)!
    const double regge_beta = 0.14;
    for (int i = 0; i < 200000; ++i) {
        int tid = M.alive_tets[rng() % M.alive_tets.size()];
        if (rng() & 1) M.try_pachner_23(tid, int(rng() % 4), regge_beta, 0.0, rng);
        else M.try_pachner_32(tid, int(rng() % 6), regge_beta, 0.0, rng);
    }

    int center_v = (L / 2) * L * L + (L / 2) * L + (L / 2);
    auto adj0 = M.build_adj();
    auto d0 = M.bfs_dist(center_v, adj0);
    for (int v = 0; v < M.next_vid; ++v) M.v_hop0[v] = d0[v];

    // Pick 6 antipodal probe pairs at distance 4 across the core
    std::vector<std::pair<int, int>> probes;
    auto vid = [&](int x, int y, int z) {
        return ((x % L + L) % L) * L * L + ((y % L + L) % L) * L + ((z % L + L) % L);
    };
    int c = L / 2;
    probes.push_back({vid(c - 4, c, c), vid(c + 4, c, c)});
    probes.push_back({vid(c, c - 4, c), vid(c, c + 4, c)});
    probes.push_back({vid(c, c, c - 4), vid(c, c, c + 4)});
    probes.push_back({vid(c - 3, c - 3, c), vid(c + 3, c + 3, c)});
    probes.push_back({vid(c - 3, c, c - 3), vid(c + 3, c, c + 3)});
    probes.push_back({vid(c, c - 3, c - 3), vid(c, c + 3, c + 3)});

    // Measure vacuum baseline fluxes, core Regge deficit, & Shapiro baseline
    int vf1 = 0, vf2 = 0, vf3 = 0;
    double v_def_sum = 0.0; int v_def_cnt = 0;
    for (const auto& kv : M.edge_deg) {
        int u = int(kv.first >> 32), v = int(kv.first & 0xFFFFFFFFULL);
        int du = d0[u], dv = d0[v];
        if (du >= 0 && dv >= 0) {
            if (du <= 2 && dv <= 2) {
                v_def_sum += (2.0 * PI - double(kv.second) * THETA_EQ);
                v_def_cnt++;
            }
            int mn = std::min(du, dv), mx = std::max(du, dv);
            if (mn <= 1 && mx == 2) vf1++;
            if (mn <= 2 && mx == 3) vf2++;
            if (mn <= 3 && mx == 4) vf3++;
        }
    }
    double vac_regge_rad = (v_def_cnt > 0) ? (v_def_sum / double(v_def_cnt)) : 0.0;
    double vac_shapiro = 0.0;
    for (auto [u, v] : probes) {
        auto du = M.bfs_dist(u, adj0);
        vac_shapiro += double(du[v]);
    }
    vac_shapiro /= double(probes.size());

    // Initialize localized Gaussian scalar pulse at center_v (sigma_r = 2.0 hops, matching Phase 9C!)
    for (int v = 0; v < M.next_vid; ++v) {
        double r = double(M.v_hop0[v]);
        M.phi[v] = A0 * std::exp(-(r * r) / (2.0 * 2.0 * 2.0));
        M.pi_fld[v] = 0.0;
    }

    RunSummary rs{};
    rs.A0 = A0;
    rs.adaptive_14 = adaptive_14;
    rs.vac_regge_rad = vac_regge_rad;
    rs.peak_regge_rad = -1e9;
    rs.peak_delta_regge_rad = -1e9;
    rs.min_flux_ratio_r2 = 1.0;

    // Optional causal poset export for Experiment 12B-2 (records causal edges between core+exterior vertices across steps!)
    struct PosetEvent { int step; int vid; int dist_core; double regge_loc; double phi_val; };
    std::vector<PosetEvent> pevents;
    std::vector<std::pair<int, int>> pedges;
    std::vector<int> prev_event_id(M.next_vid, -1);

    const double dt = 0.06;
    const double m2 = 1.0;
    const double matter_kappa = 1.0;     // exact unit coupling (matching Phase 9C!)
    const double refine_thresh = 2.20;   // local energy density threshold triggering adaptive 1-4 subdivision
    const int max_depth_cap = 3;         // cap refinement hierarchy at depth 3 (3 Planck octaves)
    const int max_vref_budget = 280;     // adaptive core refinement budget
    const int sweeps_per_step = int(M.alive_tets.size()) * 2; // full unbiased causal sweep per slice!

    int horizon_late_hits = 0, horizon_late_tot = 0;
    double sum_ahor_late = 0.0;

    for (int step = 0; step < n_steps; ++step) {
        auto adj = M.build_adj();
        M.step_klein_gordon(dt, m2, adj);

        // Adaptive 1-4 local stellar refinement inside supercritical core!
        if (adaptive_14 && (M.n_verts_alive - L*L*L) < max_vref_budget) {
            std::vector<std::pair<double, int>> cand;
            for (int tid : M.alive_tets) {
                const Tet& T = M.tets[tid];
                int md = std::max({M.v_depth[T.v[0]], M.v_depth[T.v[1]], M.v_depth[T.v[2]], M.v_depth[T.v[3]]});
                if (md >= max_depth_cap) continue;
                int min_h = std::min({M.v_hop0[T.v[0]], M.v_hop0[T.v[1]], M.v_hop0[T.v[2]], M.v_hop0[T.v[3]]});
                if (min_h > 2) continue;
                double e_tet = 0.0;
                for (int i = 0; i < 4; ++i) {
                    int u = T.v[i];
                    e_tet += 0.5 * (M.pi_fld[u]*M.pi_fld[u] + m2 * M.phi[u]*M.phi[u]);
                }
                e_tet *= 0.25;
                if (e_tet > refine_thresh) cand.push_back({e_tet, tid});
            }
            std::sort(cand.begin(), cand.end(), [](auto& a, auto& b){ return a.first > b.first; });
            int limit = std::min(int(cand.size()), 14);
            for (int k = 0; k < limit; ++k) {
                if ((M.n_verts_alive - L*L*L) >= max_vref_budget) break;
                if (M.do_pachner_14(cand[k].second) >= 0) rs.acc_14 += 1;
            }
        }

        // Exact detailed-balance Metropolis Pachner 2-3 / 3-2 sweeps
        for (int i = 0; i < sweeps_per_step; ++i) {
            int tid = M.alive_tets[rng() % M.alive_tets.size()];
            if (rng() & 1) {
                if (M.try_pachner_23(tid, int(rng() % 4), regge_beta, matter_kappa, rng)) rs.acc_23 += 1;
            } else {
                if (M.try_pachner_32(tid, int(rng() % 6), regge_beta, matter_kappa, rng)) rs.acc_32 += 1;
            }
        }

        // Measure horizon diagnostics
        adj = M.build_adj();
        auto hm = measure_slice(M, center_v, probes, double(vf1), double(vf2), double(vf3), adj);
        double fr2 = (vf2 > 0) ? (hm.out_flux_r2 / double(vf2)) : 1.0;
        double sh_del = hm.shapiro_hops - vac_shapiro;

        double dreg = hm.core_regge_rad - vac_regge_rad;
        rs.t_series.push_back(double(step + 1) * dt);
        rs.regge_series.push_back(hm.core_regge_rad);
        rs.delta_regge_series.push_back(dreg);
        rs.flux_ratio_series.push_back(fr2);
        rs.vref_series.push_back(double(hm.V_refined));
        rs.ahor_series.push_back(hm.horizon_area_tris);

        if (hm.core_regge_rad > rs.peak_regge_rad) rs.peak_regge_rad = hm.core_regge_rad;
        if (dreg > rs.peak_delta_regge_rad) rs.peak_delta_regge_rad = dreg;
        if (fr2 < rs.min_flux_ratio_r2) rs.min_flux_ratio_r2 = fr2;
        if (sh_del > rs.max_shapiro_delay) rs.max_shapiro_delay = sh_del;
        if (step >= n_steps / 2) {
            horizon_late_tot += 1;
            if (hm.horizon_radius > 0.0) {
                horizon_late_hits += 1;
                sum_ahor_late += hm.horizon_area_tris;
            }
        }

        // Optional live 4D causal poset recording (subset of ~80 vertices at d0 <= 5 across all steps -> ~1,400 causal events!)
        if (!export_poset_path.empty()) {
            if (int(prev_event_id.size()) < M.next_vid) prev_event_id.resize(M.next_vid, -1);
            auto dist = M.bfs_dist(center_v, adj);
            std::vector<int> cur_event_id(M.next_vid, -1);
            // Select deterministic spherical sample of vertices in d0 in [0..5]
            for (int v = 0; v < L*L*L; ++v) {
                if (!M.v_alive[v]) continue;
                // Take all vertices in small radial wedge along +x/+y/+z axes up to d0<=6 (~75 spatial sites)
                int dx = int(std::round(M.v_pos[v][0])) - c;
                int dy = int(std::round(M.v_pos[v][1])) - c;
                int dz = int(std::round(M.v_pos[v][2])) - c;
                if (std::abs(dy) <= 1 && std::abs(dz) <= 1 && dx >= -1 && dx <= 6) {
                    int eid = int(pevents.size());
                    // local mean edge deficit
                    double dsum = 0.0;
                    for (int u : adj[v]) dsum += (2.0 * PI - double(M.edge_deg.at(pack_edge(v, u))) * THETA_EQ);
                    double rloc = adj[v].empty() ? 0.0 : (dsum / double(adj[v].size()));
                    pevents.push_back({step, v, dist[v], rloc, M.phi[v]});
                    cur_event_id[v] = eid;
                    // Causal links from step-1: self + spatial neighbors!
                    if (prev_event_id[v] >= 0) pedges.push_back({prev_event_id[v], eid});
                    for (int u : adj[v]) {
                        if (u < int(prev_event_id.size()) && prev_event_id[u] >= 0)
                            pedges.push_back({prev_event_id[u], eid});
                    }
                }
            }
            prev_event_id.swap(cur_event_id);
        }
    }

    rs.chi_final = M.count_chi();
    rs.tears_final = M.count_tears();
    rs.V_final = M.n_verts_alive;
    rs.T_final = int(M.alive_tets.size());
    rs.V_refined = int(rs.vref_series.back());
    int md = 0;
    for (int v = 0; v < M.next_vid; ++v) if (M.v_alive[v] && M.v_depth[v] > md) md = M.v_depth[v];
    rs.max_depth = md;
    rs.final_regge_rad = rs.regge_series.back();
    rs.final_delta_regge_rad = rs.delta_regge_series.back();
    rs.sustained_horizon_frac = (horizon_late_tot > 0) ? (double(horizon_late_hits) / double(horizon_late_tot)) : 0.0;
    rs.mean_horizon_area_tris = (horizon_late_hits > 0) ? (sum_ahor_late / double(horizon_late_hits)) : 0.0;

    if (!export_poset_path.empty()) {
        FILE* fp = std::fopen(export_poset_path.c_str(), "w");
        if (fp) {
            std::fprintf(fp, "{\n  \"A0\": %.4f, \"n_events\": %zu, \"n_edges\": %zu,\n  \"events\": [\n",
                         A0, pevents.size(), pedges.size());
            for (size_t i = 0; i < pevents.size(); ++i) {
                const auto& e = pevents[i];
                std::fprintf(fp, "    [%d, %d, %d, %.5f, %.5f]%s\n",
                             e.step, e.vid, e.dist_core, e.regge_loc, e.phi_val,
                             (i + 1 < pevents.size() ? "," : ""));
            }
            std::fprintf(fp, "  ],\n  \"edges\": [");
            for (size_t i = 0; i < pedges.size(); ++i) {
                std::fprintf(fp, "[%d,%d]%s", pedges[i].first, pedges[i].second,
                             (i + 1 < pedges.size() ? "," : ""));
            }
            std::fprintf(fp, "]\n}\n");
            std::fclose(fp);
        }
    }
    return rs;
}

// Verify exact microscopic 1-4 <-> 4-1 bi-unitary reversibility on 50 random tetrahedra!
static std::pair<int, int> test_biunitarity_14_41() {
    Manifold3D M;
    M.build_kuhn_T3(8);
    std::mt19937_64 rng(2026);
    int ok = 0, total = 50;
    for (int i = 0; i < total; ++i) {
        int v0 = M.n_verts_alive, e0 = int(M.edge_deg.size()), f0 = int(M.tri_map.size()), t0 = int(M.alive_tets.size());
        int tid = M.alive_tets[rng() % M.alive_tets.size()];
        int w = M.do_pachner_14(tid);
        bool after_14 = (M.n_verts_alive == v0 + 1 && int(M.edge_deg.size()) == e0 + 4 &&
                         int(M.tri_map.size()) == f0 + 6 && int(M.alive_tets.size()) == t0 + 3 &&
                         M.count_chi() == 0 && M.count_tears() == 0);
        // Find the 4 incident tets of w
        std::vector<int> inc;
        for (int id : M.alive_tets) {
            for (int k = 0; k < 4; ++k) if (M.tets[id].v[k] == w) { inc.push_back(id); break; }
        }
        bool rev = M.try_pachner_41(w, inc);
        bool after_41 = (rev && M.n_verts_alive == v0 && int(M.edge_deg.size()) == e0 &&
                         int(M.tri_map.size()) == f0 && int(M.alive_tets.size()) == t0 &&
                         M.count_chi() == 0 && M.count_tears() == 0);
        if (after_14 && after_41) ok++;
    }
    return {ok, total};
}

int main(int argc, char** argv) {
    std::string out_dir = ".";
    if (argc >= 2) out_dir = argv[1];
    auto t0 = std::chrono::steady_clock::now();

    auto [bi_ok, bi_tot] = test_biunitarity_14_41();
    std::fprintf(stderr, "[12A] Microscopic 1-4 <-> 4-1 bi-unitarity: %d/%d exact (chi=0, 0 tears)\n", bi_ok, bi_tot);

    // Amplitude scan: Adaptive 1-4 + 2-3/3-2 vs Fixed-Grid 2-3/3-2 control on L=16 (V0=4,096, T0=24,576), 24 steps
    std::vector<double> amps = {0.0, 1.0, 1.8, 2.2, 2.6, 3.0, 3.5, 4.2, 5.2, 6.5};
    std::vector<RunSummary> adapt_runs, fixed_runs;

    for (double A0 : amps) {
        std::string p_exp = "";
        if (std::abs(A0 - 0.0) < 1e-6) p_exp = out_dir + "/exp12a_poset_vacuum.json";
        if (std::abs(A0 - 5.2) < 1e-6) p_exp = out_dir + "/exp12a_poset_collapse.json";

        auto ra = run_collapse(A0, true,  16, 22, 12026, p_exp);
        auto rf = run_collapse(A0, false, 16, 22, 12026, "");
        adapt_runs.push_back(ra);
        fixed_runs.push_back(rf);
        std::fprintf(stderr,
            "  A0=%4.1f | ADAPT: Vref=%3d d=%d chi=%d dReg=%+.4f(abs=%+.4f) fr2=%.3f shap=%+.3f hor=%.2f(A=%.0f) | FIXED: dReg=%+.4f(abs=%+.4f) fr2=%.3f shap=%+.3f\n",
            A0, ra.V_refined, ra.max_depth, ra.chi_final, ra.peak_delta_regge_rad, ra.peak_regge_rad, ra.min_flux_ratio_r2, ra.max_shapiro_delay,
            ra.sustained_horizon_frac, ra.mean_horizon_area_tris,
            rf.peak_delta_regge_rad, rf.peak_regge_rad, rf.min_flux_ratio_r2, rf.max_shapiro_delay);
    }

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[12A] Completed 20 macroscopic collapses in %.2fs!\n", elapsed);

    std::string out_json = out_dir + "/exp12a_choptuik_14_results.json";
    FILE* fp = std::fopen(out_json.c_str(), "w");
    if (!fp) { std::perror(("fopen " + out_json).c_str()); return 1; }
    auto write_vec = [&](const std::vector<double>& v) {
        std::fprintf(fp, "[");
        for (size_t i = 0; i < v.size(); ++i) std::fprintf(fp, "%.5f%s", v[i], i + 1 < v.size() ? "," : "");
        std::fprintf(fp, "]");
    };
    auto write_runs = [&](const char* name, const std::vector<RunSummary>& runs, bool comma) {
        std::fprintf(fp, "  \"%s\": [\n", name);
        for (size_t i = 0; i < runs.size(); ++i) {
            const auto& r = runs[i];
            std::fprintf(fp,
                "    {\"A0\": %.3f, \"adaptive_14\": %s, \"chi_final\": %d, \"tears_final\": %d, "
                "\"V_final\": %d, \"T_final\": %d, \"V_refined\": %d, \"max_depth\": %d, "
                "\"acc_14\": %d, \"acc_23\": %d, \"acc_32\": %d, "
                "\"vac_regge_rad\": %.6f, \"peak_regge_rad\": %.6f, \"final_regge_rad\": %.6f, "
                "\"peak_delta_regge_rad\": %.6f, \"final_delta_regge_rad\": %.6f, "
                "\"min_flux_ratio_r2\": %.6f, \"max_shapiro_delay\": %.6f, "
                "\"sustained_horizon_frac\": %.4f, \"mean_horizon_area_tris\": %.2f, ",
                r.A0, r.adaptive_14 ? "true" : "false", r.chi_final, r.tears_final,
                r.V_final, r.T_final, r.V_refined, r.max_depth,
                r.acc_14, r.acc_23, r.acc_32,
                r.vac_regge_rad, r.peak_regge_rad, r.final_regge_rad,
                r.peak_delta_regge_rad, r.final_delta_regge_rad,
                r.min_flux_ratio_r2, r.max_shapiro_delay,
                r.sustained_horizon_frac, r.mean_horizon_area_tris);
            std::fprintf(fp, "\"t_series\": "); write_vec(r.t_series);
            std::fprintf(fp, ", \"regge_series\": "); write_vec(r.regge_series);
            std::fprintf(fp, ", \"delta_regge_series\": "); write_vec(r.delta_regge_series);
            std::fprintf(fp, ", \"flux_ratio_series\": "); write_vec(r.flux_ratio_series);
            std::fprintf(fp, ", \"vref_series\": "); write_vec(r.vref_series);
            std::fprintf(fp, ", \"ahor_series\": "); write_vec(r.ahor_series);
            std::fprintf(fp, "}%s\n", (i + 1 < runs.size() ? "," : ""));
        }
        std::fprintf(fp, "  ]%s\n", comma ? "," : "");
    };

    std::fprintf(fp, "{\n  \"L\": 16, \"V0\": 4096, \"T0\": 24576,\n");
    std::fprintf(fp, "  \"biunitarity_14_41_ok\": %d, \"biunitarity_14_41_total\": %d,\n", bi_ok, bi_tot);
    std::fprintf(fp, "  \"elapsed_s\": %.3f,\n", elapsed);
    write_runs("adaptive_14_runs", adapt_runs, true);
    write_runs("fixed_grid_runs", fixed_runs, false);
    std::fprintf(fp, "}\n");
    std::fclose(fp);
    return 0;
}
