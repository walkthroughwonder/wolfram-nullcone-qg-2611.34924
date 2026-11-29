// wolfram_pachner_4d.cpp — Phase 9 (v8.0.0) High-Throughput C++20 4D Simplicial Pachner Engine
// Author: Edwin Rosero (with Google Gemini 4)
// Build: clang++ -O3 -std=c++20 -mcpu=native -pthread wolfram_pachner_4d.cpp -o wolfram_pachner_4d
// Zero external dependencies. Exact O(1) Pachner 2-3 / 3-2 / 1-4 / 4-1 moves with strict chi=0
// and 100% degree-2 triangle invariants, 16-thread CDT dual spectral dimension, 16-thread
// local open Alexandrov sub-diamond Myrheim-Meyer flow, and 16-thread live symplectic
// Klein-Gordon + 4D Pachner Choptuik critical collapse.

#include <algorithm>
#include <atomic>
#include <array>
#include <cassert>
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
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

constexpr double PI = 3.14159265358979323846;
const double TET_DIHEDRAL = std::acos(1.0 / 3.0);
const double N_FLAT = 2.0 * PI / TET_DIHEDRAL; // ~5.10429947

// Fast SplitMix64 / Xoshiro256** PRNG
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
// Open-Addressing Flat Hash Tables (zero pointer chasing, O(1) lookup)
// ============================================================================
struct TriSlot {
    uint64_t key = 0; // 0 = empty, UINT64_MAX = tombstone
    int32_t t0 = -1;
    int32_t t1 = -1;
};

struct FlatTriMap {
    static constexpr uint64_t EMPTY = 0;
    static constexpr uint64_t TOMB = std::numeric_limits<uint64_t>::max();
    std::vector<TriSlot> tab;
    size_t mask = 0;
    size_t live = 0;
    size_t tombs = 0;

    explicit FlatTriMap(size_t init_cap = 1024) { rehash(init_cap); }

    void rehash(size_t new_cap) {
        size_t cap = 64;
        while (cap < new_cap) cap <<= 1;
        std::vector<TriSlot> old = std::move(tab);
        tab.assign(cap, TriSlot{});
        mask = cap - 1;
        live = 0;
        tombs = 0;
        for (const auto& s : old) {
            if (s.key != EMPTY && s.key != TOMB) {
                size_t idx = mix64(s.key) & mask;
                while (tab[idx].key != EMPTY) idx = (idx + 1) & mask;
                tab[idx] = s;
                live++;
            }
        }
    }

    inline void maybe_grow() {
        if ((live + tombs) * 10 > tab.size() * 6) {
            size_t target = (live * 10 > tab.size() * 4) ? tab.size() * 2 : tab.size();
            rehash(target);
        }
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

    inline const TriSlot* find(uint64_t key) const {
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
        size_t idx = mix64(key) & mask;
        size_t first_tomb = SIZE_MAX;
        while (true) {
            uint64_t k = tab[idx].key;
            if (k == key) {
                if (tab[idx].t0 < 0) tab[idx].t0 = tid;
                else tab[idx].t1 = tid;
                return;
            }
            if (k == TOMB && first_tomb == SIZE_MAX) first_tomb = idx;
            if (k == EMPTY) {
                size_t dst = (first_tomb != SIZE_MAX) ? first_tomb : idx;
                if (first_tomb != SIZE_MAX) tombs--;
                tab[dst].key = key;
                tab[dst].t0 = tid;
                tab[dst].t1 = -1;
                live++;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    inline void remove_tet(uint64_t key, int32_t tid) {
        TriSlot* s = find(key);
        if (!s) return;
        if (s->t0 == tid) { s->t0 = s->t1; s->t1 = -1; }
        else if (s->t1 == tid) { s->t1 = -1; }
        if (s->t0 < 0 && s->t1 < 0) {
            s->key = TOMB;
            live--;
            tombs++;
        }
    }
};

struct EdgeSlot {
    uint64_t key = 0;
    int32_t deg = 0;
};

struct FlatEdgeMap {
    static constexpr uint64_t EMPTY = 0;
    static constexpr uint64_t TOMB = std::numeric_limits<uint64_t>::max();
    std::vector<EdgeSlot> tab;
    size_t mask = 0;
    size_t live = 0;
    size_t tombs = 0;

    explicit FlatEdgeMap(size_t init_cap = 1024) { rehash(init_cap); }

    void rehash(size_t new_cap) {
        size_t cap = 64;
        while (cap < new_cap) cap <<= 1;
        std::vector<EdgeSlot> old = std::move(tab);
        tab.assign(cap, EdgeSlot{});
        mask = cap - 1;
        live = 0;
        tombs = 0;
        for (const auto& s : old) {
            if (s.key != EMPTY && s.key != TOMB) {
                size_t idx = mix64(s.key) & mask;
                while (tab[idx].key != EMPTY) idx = (idx + 1) & mask;
                tab[idx] = s;
                live++;
            }
        }
    }

    inline void maybe_grow() {
        if ((live + tombs) * 10 > tab.size() * 6) {
            size_t target = (live * 10 > tab.size() * 4) ? tab.size() * 2 : tab.size();
            rehash(target);
        }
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
        size_t idx = mix64(key) & mask;
        size_t first_tomb = SIZE_MAX;
        while (true) {
            uint64_t k = tab[idx].key;
            if (k == key) { tab[idx].deg++; return; }
            if (k == TOMB && first_tomb == SIZE_MAX) first_tomb = idx;
            if (k == EMPTY) {
                size_t dst = (first_tomb != SIZE_MAX) ? first_tomb : idx;
                if (first_tomb != SIZE_MAX) tombs--;
                tab[dst].key = key;
                tab[dst].deg = 1;
                live++;
                return;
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
                if (tab[idx].deg <= 0) {
                    tab[idx].key = TOMB;
                    tab[idx].deg = 0;
                    live--;
                    tombs++;
                }
                return;
            }
            if (k == EMPTY) return;
            idx = (idx + 1) & mask;
        }
    }
};

// ============================================================================
// Exact Arena Simplicial3Manifold (O(1) Pachner 2-3 / 3-2 / 1-4 / 4-1)
// ============================================================================
struct Tet {
    int32_t v[4];
    int32_t creator_ev = 0;
    int32_t alive_pos = -1; // -1 if dead
};

struct InvariantReport {
    int64_t V = 0, E = 0, F = 0, T = 0, chi = 0, bad_tris = 0, min_edeg = 0;
    double mean_edeg = 0.0, std_edeg = 0.0, mean_deficit = 0.0;
};

struct Simplicial3Manifold {
    std::vector<Tet> tets;
    std::vector<int32_t> alive_tets;
    std::vector<int32_t> free_tids;
    std::vector<int32_t> vert_deg;
    std::vector<std::array<float, 3>> vert_pos; // torus coords in [0, 1)^3
    int32_t L_grid = 0;
    int64_t live_verts = 0;
    FlatTriMap tri_map;
    FlatEdgeMap edge_map;

    Simplicial3Manifold() : tri_map(1024), edge_map(1024) {}

    static inline void sort4(int32_t v[4]) {
        if (v[0] > v[1]) std::swap(v[0], v[1]);
        if (v[2] > v[3]) std::swap(v[2], v[3]);
        if (v[0] > v[2]) std::swap(v[0], v[2]);
        if (v[1] > v[3]) std::swap(v[1], v[3]);
        if (v[1] > v[2]) std::swap(v[1], v[2]);
    }

    int32_t add_tet(int32_t a, int32_t b, int32_t c, int32_t d, int32_t creator_ev = 0) {
        int32_t v[4] = {a, b, c, d};
        sort4(v);
        int32_t tid;
        if (!free_tids.empty()) {
            tid = free_tids.back();
            free_tids.pop_back();
        } else {
            tid = static_cast<int32_t>(tets.size());
            tets.emplace_back();
        }
        Tet& t = tets[tid];
        for (int i = 0; i < 4; ++i) t.v[i] = v[i];
        t.creator_ev = creator_ev;
        t.alive_pos = static_cast<int32_t>(alive_tets.size());
        alive_tets.push_back(tid);

        for (int i = 0; i < 4; ++i) {
            int32_t u = v[i];
            if (u >= static_cast<int32_t>(vert_deg.size())) vert_deg.resize(u + 1, 0);
            if (vert_deg[u] == 0) live_verts++;
            vert_deg[u]++;
        }
        tri_map.insert_tet(make_tri_key(v[0], v[1], v[2]), tid);
        tri_map.insert_tet(make_tri_key(v[0], v[1], v[3]), tid);
        tri_map.insert_tet(make_tri_key(v[0], v[2], v[3]), tid);
        tri_map.insert_tet(make_tri_key(v[1], v[2], v[3]), tid);

        edge_map.inc(make_edge_key(v[0], v[1]));
        edge_map.inc(make_edge_key(v[0], v[2]));
        edge_map.inc(make_edge_key(v[0], v[3]));
        edge_map.inc(make_edge_key(v[1], v[2]));
        edge_map.inc(make_edge_key(v[1], v[3]));
        edge_map.inc(make_edge_key(v[2], v[3]));
        return tid;
    }

    void remove_tet(int32_t tid) {
        Tet& t = tets[tid];
        int32_t v[4] = {t.v[0], t.v[1], t.v[2], t.v[3]};
        int32_t pos = t.alive_pos;
        int32_t last_tid = alive_tets.back();
        alive_tets[pos] = last_tid;
        tets[last_tid].alive_pos = pos;
        alive_tets.pop_back();
        t.alive_pos = -1;
        free_tids.push_back(tid);

        for (int i = 0; i < 4; ++i) {
            vert_deg[v[i]]--;
            if (vert_deg[v[i]] == 0) live_verts--;
        }
        tri_map.remove_tet(make_tri_key(v[0], v[1], v[2]), tid);
        tri_map.remove_tet(make_tri_key(v[0], v[1], v[3]), tid);
        tri_map.remove_tet(make_tri_key(v[0], v[2], v[3]), tid);
        tri_map.remove_tet(make_tri_key(v[1], v[2], v[3]), tid);

        edge_map.dec(make_edge_key(v[0], v[1]));
        edge_map.dec(make_edge_key(v[0], v[2]));
        edge_map.dec(make_edge_key(v[0], v[3]));
        edge_map.dec(make_edge_key(v[1], v[2]));
        edge_map.dec(make_edge_key(v[1], v[3]));
        edge_map.dec(make_edge_key(v[2], v[3]));
    }

    // Build exact periodic Kuhn triangulation of T^3 with L^3 vertices and 6*L^3 tetrahedra (chi === 0)
    void build_kuhn_T3(int32_t L) {
        L_grid = L;
        int64_t V = static_cast<int64_t>(L) * L * L;
        int64_t T = 6 * V;
        tets.clear(); tets.reserve(T * 2);
        alive_tets.clear(); alive_tets.reserve(T * 2);
        free_tids.clear();
        vert_deg.assign(V, 0);
        vert_pos.resize(V);
        live_verts = 0;
        tri_map.rehash(static_cast<size_t>(T * 4));
        edge_map.rehash(static_cast<size_t>(V * 16));

        auto vid = [L](int x, int y, int z) -> int32_t {
            return ((x % L) * L + (y % L)) * L + (z % L);
        };
        for (int x = 0; x < L; ++x)
            for (int y = 0; y < L; ++y)
                for (int z = 0; z < L; ++z)
                    vert_pos[vid(x, y, z)] = {float(x) / L, float(y) / L, float(z) / L};

        for (int x = 0; x < L; ++x) {
            for (int y = 0; y < L; ++y) {
                for (int z = 0; z < L; ++z) {
                    int32_t v000 = vid(x, y, z);
                    int32_t v100 = vid(x + 1, y, z);
                    int32_t v010 = vid(x, y + 1, z);
                    int32_t v001 = vid(x, y, z + 1);
                    int32_t v110 = vid(x + 1, y + 1, z);
                    int32_t v101 = vid(x + 1, y, z + 1);
                    int32_t v011 = vid(x, y + 1, z + 1);
                    int32_t v111 = vid(x + 1, y + 1, z + 1);
                    add_tet(v000, v100, v110, v111, 0);
                    add_tet(v000, v100, v101, v111, 0);
                    add_tet(v000, v010, v110, v111, 0);
                    add_tet(v000, v010, v011, v111, 0);
                    add_tet(v000, v001, v101, v111, 0);
                    add_tet(v000, v001, v011, v111, 0);
                }
            }
        }
    }

    InvariantReport verify_invariants() const {
        InvariantReport r;
        r.V = live_verts;
        r.E = static_cast<int64_t>(edge_map.live);
        r.F = static_cast<int64_t>(tri_map.live);
        r.T = static_cast<int64_t>(alive_tets.size());
        r.chi = r.V - r.E + r.F - r.T;
        r.bad_tris = 0;
        for (const auto& s : tri_map.tab) {
            if (s.key != FlatTriMap::EMPTY && s.key != FlatTriMap::TOMB) {
                if (s.t0 < 0 || s.t1 < 0 || s.t0 == s.t1) r.bad_tris++;
            }
        }
        double sum_n = 0.0, sum_n2 = 0.0;
        int64_t cnt = 0;
        r.min_edeg = 1000000;
        for (const auto& s : edge_map.tab) {
            if (s.key != FlatEdgeMap::EMPTY && s.key != FlatEdgeMap::TOMB) {
                sum_n += s.deg;
                sum_n2 += double(s.deg) * s.deg;
                if (s.deg < r.min_edeg) r.min_edeg = s.deg;
                cnt++;
            }
        }
        if (cnt > 0) {
            r.mean_edeg = sum_n / cnt;
            double var = std::max(0.0, sum_n2 / cnt - r.mean_edeg * r.mean_edeg);
            r.std_edeg = std::sqrt(var);
            r.mean_deficit = 2.0 * PI - r.mean_edeg * TET_DIHEDRAL;
        }
        return r;
    }

    static inline int32_t opposite_vertex(const Tet& t, int32_t a, int32_t b, int32_t c) {
        for (int i = 0; i < 4; ++i) {
            int32_t u = t.v[i];
            if (u != a && u != b && u != c) return u;
        }
        return -1;
    }

    // Exact Regge energy delta for ALL 10 affected edges of 2-3 (abc + p, q)
    inline double regge_dE_23(int32_t a, int32_t b, int32_t c, int32_t p, int32_t q, bool& ok) const {
        // Triangle edges (a,b),(a,c),(b,c): deg -> deg - 1 (must stay >= 3 => deg >= 4)
        // Outer edges (a,p),(b,p),(c,p),(a,q),(b,q),(c,q): deg -> deg + 1
        // New edge (p,q): 0 -> 3
        auto sq = [](double x) { return x * x; };
        int32_t d_ab = edge_map.get_deg(make_edge_key(a, b));
        int32_t d_ac = edge_map.get_deg(make_edge_key(a, c));
        int32_t d_bc = edge_map.get_deg(make_edge_key(b, c));
        if (d_ab < 4 || d_ac < 4 || d_bc < 4) { ok = false; return 0.0; }
        ok = true;
        double dE = sq(3.0 - N_FLAT);
        auto add_minus = [&](int32_t d) { dE += sq(d - 1.0 - N_FLAT) - sq(d - N_FLAT); };
        auto add_plus  = [&](int32_t d) { dE += sq(d + 1.0 - N_FLAT) - sq(d - N_FLAT); };
        add_minus(d_ab); add_minus(d_ac); add_minus(d_bc);
        add_plus(edge_map.get_deg(make_edge_key(a, p)));
        add_plus(edge_map.get_deg(make_edge_key(b, p)));
        add_plus(edge_map.get_deg(make_edge_key(c, p)));
        add_plus(edge_map.get_deg(make_edge_key(a, q)));
        add_plus(edge_map.get_deg(make_edge_key(b, q)));
        add_plus(edge_map.get_deg(make_edge_key(c, q)));
        return dE;
    }

    // Exact Regge energy delta for ALL 10 affected edges of 3-2 (edge p,q with ring a,b,c)
    // Exact negative of regge_dE_23!
    inline double regge_dE_32(int32_t a, int32_t b, int32_t c, int32_t p, int32_t q, bool& ok) const {
        // Removed edge (p,q): 3 -> 0
        // Outer edges (a,p),(b,p),(c,p),(a,q),(b,q),(c,q): deg -> deg - 1 (must stay >= 3 => deg >= 4)
        // Ring edges (a,b),(a,c),(b,c): deg -> deg + 1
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
        auto add_minus = [&](int32_t d) { dE += sq(d - 1.0 - N_FLAT) - sq(d - N_FLAT); };
        auto add_plus  = [&](int32_t d) { dE += sq(d + 1.0 - N_FLAT) - sq(d - N_FLAT); };
        add_minus(d_ap); add_minus(d_bp); add_minus(d_cp);
        add_minus(d_aq); add_minus(d_bq); add_minus(d_cq);
        add_plus(edge_map.get_deg(make_edge_key(a, b)));
        add_plus(edge_map.get_deg(make_edge_key(a, c)));
        add_plus(edge_map.get_deg(make_edge_key(b, c)));
        return dE;
    }

    // Attempt Pachner 2-3 on triangle (a,b,c). Returns true if accepted; fills parents[0..1]
    bool try_pachner_23(int32_t a, int32_t b, int32_t c, int32_t ev_id,
                        double regge_beta, double lam_T, int64_t T0, double dI_mat,
                        int32_t slice_start, int32_t max_vdeg, FastRng* rng,
                        int32_t out_parents[2] = nullptr, int32_t* out_p = nullptr, int32_t* out_q = nullptr) {
        TriSlot* ts = tri_map.find(make_tri_key(a, b, c));
        if (!ts || ts->t0 < 0 || ts->t1 < 0) return false;
        int32_t t0 = ts->t0, t1 = ts->t1;
        if (slice_start > 0 && (tets[t0].creator_ev >= slice_start || tets[t1].creator_ev >= slice_start)) return false;
        int32_t p = opposite_vertex(tets[t0], a, b, c);
        int32_t q = opposite_vertex(tets[t1], a, b, c);
        if (p < 0 || q < 0 || p == q) return false;
        if (edge_map.get_deg(make_edge_key(p, q)) > 0) return false;
        if (max_vdeg > 0 && (vert_deg[p] >= max_vdeg || vert_deg[q] >= max_vdeg)) return false;

        bool ok = true;
        double dI_reg = regge_dE_23(a, b, c, p, q, ok);
        if (!ok) return false;

        if (rng != nullptr) {
            int64_t Tn = static_cast<int64_t>(alive_tets.size());
            double dI_vol = lam_T * (double((Tn + 1 - T0) * (Tn + 1 - T0)) - double((Tn - T0) * (Tn - T0)));
            double dI = regge_beta * dI_reg + dI_vol + dI_mat;
            if (dI > 0.0 && rng->uniform01() > std::exp(-std::min(50.0, dI))) return false;
        }

        if (out_parents) { out_parents[0] = tets[t0].creator_ev; out_parents[1] = tets[t1].creator_ev; }
        if (out_p) *out_p = p;
        if (out_q) *out_q = q;

        remove_tet(t0);
        remove_tet(t1);
        add_tet(a, b, p, q, ev_id);
        add_tet(b, c, p, q, ev_id);
        add_tet(c, a, p, q, ev_id);
        return true;
    }

    // Attempt Pachner 3-2 starting from a tet t0 containing degree-3 edge (p, q)
    bool try_pachner_32_from_tet(int32_t t0, int32_t p, int32_t q, int32_t ev_id,
                                 double regge_beta, double lam_T, int64_t T0, double dI_mat,
                                 int32_t slice_start, FastRng* rng,
                                 int32_t out_parents[3] = nullptr) {
        if (tets[t0].alive_pos < 0) return false;
        if (edge_map.get_deg(make_edge_key(p, q)) != 3) return false;
        // Find the other 2 vertices a, b of t0
        int32_t a = -1, b = -1;
        for (int i = 0; i < 4; ++i) {
            int32_t u = tets[t0].v[i];
            if (u != p && u != q) {
                if (a < 0) a = u; else b = u;
            }
        }
        if (a < 0 || b < 0) return false;
        // Walk across triangles (p, q, a) and (p, q, b) to find t1 and t2 in O(1)!
        TriSlot* s1 = tri_map.find(make_tri_key(p, q, a));
        TriSlot* s2 = tri_map.find(make_tri_key(p, q, b));
        if (!s1 || !s2) return false;
        int32_t t1 = (s1->t0 == t0) ? s1->t1 : s1->t0;
        int32_t t2 = (s2->t0 == t0) ? s2->t1 : s2->t0;
        if (t1 < 0 || t2 < 0 || t1 == t2 || t1 == t0 || t2 == t0) return false;
        if (slice_start > 0 && (tets[t0].creator_ev >= slice_start ||
                                tets[t1].creator_ev >= slice_start ||
                                tets[t2].creator_ev >= slice_start)) return false;

        int32_t c1 = opposite_vertex(tets[t1], p, q, a);
        int32_t c2 = opposite_vertex(tets[t2], p, q, b);
        if (c1 < 0 || c1 != c2 || c1 == p || c1 == q || c1 == a || c1 == b) return false;
        int32_t c = c1;
        // Ensure triangle (a, b, c) does not already exist
        if (tri_map.find(make_tri_key(a, b, c)) != nullptr) return false;

        bool ok = true;
        double dI_reg = regge_dE_32(a, b, c, p, q, ok);
        if (!ok) return false;

        if (rng != nullptr) {
            int64_t Tn = static_cast<int64_t>(alive_tets.size());
            double dI_vol = lam_T * (double((Tn - 1 - T0) * (Tn - 1 - T0)) - double((Tn - T0) * (Tn - T0)));
            double dI = regge_beta * dI_reg + dI_vol + dI_mat;
            if (dI > 0.0 && rng->uniform01() > std::exp(-std::min(50.0, dI))) return false;
        }

        if (out_parents) {
            out_parents[0] = tets[t0].creator_ev;
            out_parents[1] = tets[t1].creator_ev;
            out_parents[2] = tets[t2].creator_ev;
        }

        remove_tet(t0);
        remove_tet(t1);
        remove_tet(t2);
        add_tet(a, b, c, p, ev_id);
        add_tet(a, b, c, q, ev_id);
        return true;
    }

    // Pachner 1-4 and 4-1 for complete 4-move bi-unitarity test
    int32_t do_pachner_14(int32_t tid, int32_t ev_id) {
        if (tets[tid].alive_pos < 0) return -1;
        int32_t a = tets[tid].v[0], b = tets[tid].v[1], c = tets[tid].v[2], d = tets[tid].v[3];
        int32_t w = static_cast<int32_t>(vert_deg.size());
        vert_deg.push_back(0);
        remove_tet(tid);
        add_tet(w, a, b, c, ev_id);
        add_tet(w, a, b, d, ev_id);
        add_tet(w, a, c, d, ev_id);
        add_tet(w, b, c, d, ev_id);
        return w;
    }

    bool do_pachner_41(int32_t w, int32_t tid0, int32_t ev_id) {
        if (w < 0 || w >= static_cast<int32_t>(vert_deg.size()) || vert_deg[w] != 4) return false;
        if (tets[tid0].alive_pos < 0) return false;
        int32_t a = -1, b = -1, c = -1;
        for (int i = 0; i < 4; ++i) {
            int32_t u = tets[tid0].v[i];
            if (u != w) {
                if (a < 0) a = u; else if (b < 0) b = u; else c = u;
            }
        }
        TriSlot* s1 = tri_map.find(make_tri_key(w, a, b));
        TriSlot* s2 = tri_map.find(make_tri_key(w, a, c));
        TriSlot* s3 = tri_map.find(make_tri_key(w, b, c));
        if (!s1 || !s2 || !s3) return false;
        int32_t t1 = (s1->t0 == tid0) ? s1->t1 : s1->t0;
        int32_t t2 = (s2->t0 == tid0) ? s2->t1 : s2->t0;
        int32_t t3 = (s3->t0 == tid0) ? s3->t1 : s3->t0;
        if (t1 < 0 || t2 < 0 || t3 < 0) return false;
        int32_t d1 = opposite_vertex(tets[t1], w, a, b);
        int32_t d2 = opposite_vertex(tets[t2], w, a, c);
        int32_t d3 = opposite_vertex(tets[t3], w, b, c);
        if (d1 < 0 || d1 != d2 || d1 != d3 || d1 == w || d1 == a || d1 == b || d1 == c) return false;
        if (t1 == tid0 || t2 == tid0 || t3 == tid0 || t1 == t2 || t1 == t3 || t2 == t3) return false;
        // Exact simplicial-complex link/manifold guard: forbid creating a duplicate tetrahedron (a,b,c,d1)
        TriSlot* so0 = tri_map.find(make_tri_key(a, b, c));
        TriSlot* so1 = tri_map.find(make_tri_key(a, b, d1));
        TriSlot* so2 = tri_map.find(make_tri_key(a, c, d1));
        TriSlot* so3 = tri_map.find(make_tri_key(b, c, d1));
        if (!so0 || !so1 || !so2 || !so3) return false;
        int32_t ext0 = (so0->t0 == tid0) ? so0->t1 : so0->t0;
        int32_t ext1 = (so1->t0 == t1)   ? so1->t1 : so1->t0;
        int32_t ext2 = (so2->t0 == t2)   ? so2->t1 : so2->t0;
        int32_t ext3 = (so3->t0 == t3)   ? so3->t1 : so3->t0;
        if (ext0 >= 0 && ext0 == ext1 && ext0 == ext2 && ext0 == ext3) return false;
        remove_tet(tid0); remove_tet(t1); remove_tet(t2); remove_tet(t3);
        add_tet(a, b, c, d1, ev_id);
        return true;
    }

    // Verify 100% microscopic bi-unitarity: 2-3 -> 3-2 and 1-4 -> 4-1 exact reversals
    std::pair<int, int> test_biunitarity(int n_trials, FastRng& rng) {
        int ok = 0, total = 0;
        // 2-3 -> 3-2 trials
        for (int tries = 0; tries < n_trials * 5 && total < n_trials / 2; ++tries) {
            int32_t tid = alive_tets[rng.next_bound(static_cast<uint32_t>(alive_tets.size()))];
            const Tet& t = tets[tid];
            int f = rng.next_bound(4);
            int32_t a = t.v[(f + 1) & 3], b = t.v[(f + 2) & 3], c = t.v[(f + 3) & 3];
            int32_t p = -1, q = -1;
            int64_t T_before = alive_tets.size(), E_before = edge_map.live;
            if (try_pachner_23(a, b, c, 0, 0.0, 0.0, 0, 0.0, 0, 0, nullptr, nullptr, &p, &q)) {
                total++;
                // Find one of the newly created tets containing (p,q) -> alive_tets.back()
                int32_t new_tid = alive_tets.back();
                bool rev = try_pachner_32_from_tet(new_tid, p, q, 0, 0.0, 0.0, 0, 0.0, 0, nullptr, nullptr);
                if (rev && static_cast<int64_t>(alive_tets.size()) == T_before &&
                    static_cast<int64_t>(edge_map.live) == E_before &&
                    tri_map.find(make_tri_key(a, b, c)) != nullptr) {
                    ok++;
                }
            }
        }
        // 1-4 -> 4-1 trials
        for (int i = 0; i < n_trials / 2; ++i) {
            int32_t tid = alive_tets[rng.next_bound(static_cast<uint32_t>(alive_tets.size()))];
            int64_t T_before = alive_tets.size(), V_before = live_verts;
            int32_t w = do_pachner_14(tid, 0);
            total++;
            int32_t new_tid = alive_tets.back();
            bool rev = do_pachner_41(w, new_tid, 0);
            if (rev && static_cast<int64_t>(alive_tets.size()) == T_before && live_verts == V_before) {
                ok++;
            }
        }
        return {ok, total};
    }

    // Fast random Pachner 2-3 / 3-2 Metropolis sweep. Returns {attempted, accepted_23, accepted_32}
    std::array<int64_t, 3> run_metropolis(int64_t n_attempts, double regge_beta, double lam_T,
                                          int64_t T0, FastRng& rng, int32_t max_vdeg = 60) {
        int64_t acc23 = 0, acc32 = 0;
        static constexpr int edge_pairs[6][2] = {{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
        for (int64_t step = 0; step < n_attempts; ++step) {
            int32_t tid = alive_tets[rng.next_bound(static_cast<uint32_t>(alive_tets.size()))];
            uint64_t r = rng.next_u64();
            if (r & 1ULL) {
                int f = static_cast<int>((r >> 1) & 3ULL);
                const Tet& t = tets[tid];
                int32_t a = t.v[(f == 0) ? 1 : 0];
                int32_t b = t.v[(f <= 1) ? 2 : 1];
                int32_t c = t.v[(f <= 2) ? 3 : 2];
                if (try_pachner_23(a, b, c, 0, regge_beta, lam_T, T0, 0.0, 0, max_vdeg, &rng)) acc23++;
            } else {
                int ei = static_cast<int>((r >> 1) % 6ULL);
                int32_t p = tets[tid].v[edge_pairs[ei][0]];
                int32_t q = tets[tid].v[edge_pairs[ei][1]];
                if (try_pachner_32_from_tet(tid, p, q, 0, regge_beta, lam_T, T0, 0.0, 0, &rng)) acc32++;
            }
        }
        return {n_attempts, acc23, acc32};
    }

    // Strict volume-preserving (Delta T === 0) paired 2-3 / 3-2 shear sweep (zero global Hubble breathing!)
    void run_strict_fixed_T_pairs(int64_t n_pairs, double regge_beta, FastRng& rng, int32_t max_vdeg = 65) {
        static constexpr int edge_pairs[6][2] = {{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
        int64_t T_lock = static_cast<int64_t>(alive_tets.size());
        int64_t done = 0;
        for (int64_t guard = 0; guard < n_pairs * 40 && done < n_pairs; ++guard) {
            int64_t Tn = static_cast<int64_t>(alive_tets.size());
            int32_t tid = alive_tets[rng.next_bound(static_cast<uint32_t>(alive_tets.size()))];
            if (Tn <= T_lock) {
                int f = rng.next_bound(4);
                const Tet& t = tets[tid];
                int32_t a = t.v[(f == 0) ? 1 : 0];
                int32_t b = t.v[(f <= 1) ? 2 : 1];
                int32_t c = t.v[(f <= 2) ? 3 : 2];
                try_pachner_23(a, b, c, 0, regge_beta, 0.0, T_lock, 0.0, 0, max_vdeg, &rng);
            } else {
                int ei = rng.next_bound(6);
                int32_t p = tets[tid].v[edge_pairs[ei][0]];
                int32_t q = tets[tid].v[edge_pairs[ei][1]];
                if (try_pachner_32_from_tet(tid, p, q, 0, regge_beta, 0.0, T_lock, 0.0, 0, &rng)) done++;
            }
        }
        // Close any leftover +1 tet so Delta T === 0 identically!
        while (static_cast<int64_t>(alive_tets.size()) > T_lock) {
            int32_t tid = alive_tets[rng.next_bound(static_cast<uint32_t>(alive_tets.size()))];
            int ei = rng.next_bound(6);
            try_pachner_32_from_tet(tid, tets[tid].v[edge_pairs[ei][0]], tets[tid].v[edge_pairs[ei][1]],
                                    0, regge_beta, 0.0, T_lock, 0.0, 0, &rng);
        }
    }

    // Measure 3 lowest nontrivial eigenvalues of live normalized graph Laplacian L_norm
    // via Gram-Schmidt subspace iteration on (2I - L_norm) seeded with the 3 fundamental T^3 harmonics.
    // Exact O(E) graph-intrinsic ADM inverse-metric eigenvalues (identical to Phase 4's top3_laplacian_eigs!).
    std::array<double, 3> measure_torus_adm_lambdas() const {
        int32_t V = static_cast<int32_t>(vert_pos.size());
        std::vector<int32_t> rp, ci;
        build_primal_csr(V, rp, ci);
        std::vector<double> sqrt_d(V, 0.0), inv_sqrt_d(V, 0.0);
        double d_norm2 = 0.0;
        for (int32_t u = 0; u < V; ++u) {
            double d = double(rp[u + 1] - rp[u]);
            sqrt_d[u] = std::sqrt(d);
            inv_sqrt_d[u] = (d > 0.0) ? (1.0 / sqrt_d[u]) : 0.0;
            d_norm2 += d;
        }
        double inv_dnorm = 1.0 / std::sqrt(std::max(1.0, d_norm2));
        std::vector<double> phi0(V);
        for (int32_t u = 0; u < V; ++u) phi0[u] = sqrt_d[u] * inv_dnorm;

        // Seed 3 vectors with cos(2*pi*x), cos(2*pi*y), cos(2*pi*z) weighted by sqrt(deg)
        std::vector<double> U[3], W[3];
        const double two_pi = 2.0 * PI;
        for (int k = 0; k < 3; ++k) {
            U[k].resize(V); W[k].resize(V);
            for (int32_t u = 0; u < V; ++u)
                U[k][u] = sqrt_d[u] * std::cos(two_pi * vert_pos[u][k]);
        }
        auto orth = [&](std::vector<double> X[3]) {
            for (int k = 0; k < 3; ++k) {
                double dot0 = 0.0;
                for (int32_t u = 0; u < V; ++u) dot0 += X[k][u] * phi0[u];
                for (int32_t u = 0; u < V; ++u) X[k][u] -= dot0 * phi0[u];
                for (int j = 0; j < k; ++j) {
                    double dot = 0.0;
                    for (int32_t u = 0; u < V; ++u) dot += X[k][u] * X[j][u];
                    for (int32_t u = 0; u < V; ++u) X[k][u] -= dot * X[j][u];
                }
                double n2 = 0.0;
                for (int32_t u = 0; u < V; ++u) n2 += X[k][u] * X[k][u];
                double invn = 1.0 / std::sqrt(std::max(1e-30, n2));
                for (int32_t u = 0; u < V; ++u) X[k][u] *= invn;
            }
        };
        orth(U);
        // 60 shifted power iterations: W = (2I - L_norm) U = U + D^{-1/2} A D^{-1/2} U
        for (int it = 0; it < 60; ++it) {
            for (int k = 0; k < 3; ++k) {
                for (int32_t u = 0; u < V; ++u) {
                    double s = 0.0;
                    for (int32_t idx = rp[u]; idx < rp[u + 1]; ++idx) {
                        int32_t v = ci[idx];
                        s += U[k][v] * inv_sqrt_d[v];
                    }
                    W[k][u] = U[k][u] + inv_sqrt_d[u] * s;
                }
            }
            for (int k = 0; k < 3; ++k) U[k].swap(W[k]);
            orth(U);
        }
        // Compute Rayleigh quotients lambda_k = <U_k | L_norm | U_k> = 1 - <U_k | D^{-1/2} A D^{-1/2} | U_k>
        std::array<double, 3> lams = {0.0, 0.0, 0.0};
        for (int k = 0; k < 3; ++k) {
            double q = 0.0;
            for (int32_t u = 0; u < V; ++u) {
                double s = 0.0;
                for (int32_t idx = rp[u]; idx < rp[u + 1]; ++idx) {
                    int32_t v = ci[idx];
                    s += U[k][v] * inv_sqrt_d[v];
                }
                q += U[k][u] * (U[k][u] - inv_sqrt_d[u] * s);
            }
            lams[k] = std::max(1e-12, q);
        }
        std::sort(lams.begin(), lams.end());
        return lams;
    }

    // Build 4-regular dual tetrahedron adjacency (compact index 0..T-1)
    void build_dual_graph(std::vector<std::array<int32_t, 4>>& dual_nbrs) const {
        int32_t T = static_cast<int32_t>(alive_tets.size());
        dual_nbrs.assign(T, {-1, -1, -1, -1});
        for (int32_t pos = 0; pos < T; ++pos) {
            int32_t tid = alive_tets[pos];
            const Tet& t = tets[tid];
            uint64_t fkeys[4] = {
                make_tri_key(t.v[0], t.v[1], t.v[2]),
                make_tri_key(t.v[0], t.v[1], t.v[3]),
                make_tri_key(t.v[0], t.v[2], t.v[3]),
                make_tri_key(t.v[1], t.v[2], t.v[3])
            };
            for (int f = 0; f < 4; ++f) {
                const TriSlot* s = tri_map.find(fkeys[f]);
                int32_t other = (s->t0 == tid) ? s->t1 : s->t0;
                dual_nbrs[pos][f] = tets[other].alive_pos;
            }
        }
    }

    // Build primal CSR adjacency graph on vertices 0..V-1
    void build_primal_csr(int32_t V, std::vector<int32_t>& row_ptr, std::vector<int32_t>& col_idx) const {
        std::vector<int32_t> deg(V, 0);
        for (const auto& s : edge_map.tab) {
            if (s.key != FlatEdgeMap::EMPTY && s.key != FlatEdgeMap::TOMB) {
                int32_t u, v; unpack_edge_key(s.key, u, v);
                if (u < V && v < V) { deg[u]++; deg[v]++; }
            }
        }
        row_ptr.assign(V + 1, 0);
        for (int32_t i = 0; i < V; ++i) row_ptr[i + 1] = row_ptr[i] + deg[i];
        col_idx.resize(row_ptr[V]);
        std::vector<int32_t> cur = row_ptr;
        for (const auto& s : edge_map.tab) {
            if (s.key != FlatEdgeMap::EMPTY && s.key != FlatEdgeMap::TOMB) {
                int32_t u, v; unpack_edge_key(s.key, u, v);
                if (u < V && v < V) {
                    col_idx[cur[u]++] = v;
                    col_idx[cur[v]++] = u;
                }
            }
        }
    }
};

// ============================================================================
// 16-Thread Exact CDT Dual Spectral Dimension d_S(t) on 4-Regular G*_tet
// ============================================================================
struct SpectralResult {
    std::vector<int> ts;
    std::vector<double> ret_prob;
    std::vector<double> dS;
    double dS_uv = 0.0, dS_mid = 0.0, dS_ir = 0.0;
};

SpectralResult compute_dual_spectral_parallel(const Simplicial3Manifold& M, int t_max, int n_sources, int n_threads, uint64_t seed) {
    std::vector<std::array<int32_t, 4>> nbrs;
    M.build_dual_graph(nbrs);
    int32_t T = static_cast<int32_t>(nbrs.size());

    FastRng rng(seed);
    std::vector<int32_t> sources(n_sources);
    for (int i = 0; i < n_sources; ++i) sources[i] = rng.next_bound(static_cast<uint32_t>(T));

    std::vector<std::vector<double>> thr_sum(n_threads, std::vector<double>(t_max + 1, 0.0));
    std::atomic<int> next_src{0};

    auto worker = [&](int tid_thr) {
        std::vector<double> p(T, 0.0), p_next(T, 0.0);
        std::vector<int32_t> active, next_active;
        std::vector<uint8_t> in_next(T, 0);
        active.reserve(T); next_active.reserve(T);

        while (true) {
            int s_idx = next_src.fetch_add(1);
            if (s_idx >= n_sources) break;
            int32_t src = sources[s_idx];

            // Sparse-to-dense hybrid lazy random walk: P_{t+1} = 0.5*P_t + 0.125 * sum_{nbr} P_t
            p[src] = 1.0;
            active.clear();
            active.push_back(src);
            bool dense = false;
            thr_sum[tid_thr][0] += 1.0;

            for (int t = 1; t <= t_max; ++t) {
                if (!dense && static_cast<int32_t>(active.size()) > T / 5) {
                    dense = true;
                }
                if (!dense) {
                    next_active.clear();
                    for (int32_t u : active) {
                        double pu = p[u];
                        if (pu == 0.0) continue;
                        double stay = 0.5 * pu;
                        double push = 0.125 * pu;
                        p_next[u] += stay;
                        if (!in_next[u]) { in_next[u] = 1; next_active.push_back(u); }
                        const auto& nb = nbrs[u];
                        for (int k = 0; k < 4; ++k) {
                            int32_t v = nb[k];
                            p_next[v] += push;
                            if (!in_next[v]) { in_next[v] = 1; next_active.push_back(v); }
                        }
                        p[u] = 0.0;
                    }
                    for (int32_t u : next_active) { p[u] = p_next[u]; p_next[u] = 0.0; in_next[u] = 0; }
                    active.swap(next_active);
                } else {
                    for (int32_t u = 0; u < T; ++u) {
                        const auto& nb = nbrs[u];
                        p_next[u] = 0.5 * p[u] + 0.125 * (p[nb[0]] + p[nb[1]] + p[nb[2]] + p[nb[3]]);
                    }
                    p.swap(p_next);
                }
                thr_sum[tid_thr][t] += p[src];
            }
            if (!dense) {
                for (int32_t u : active) p[u] = 0.0;
            } else {
                std::fill(p.begin(), p.end(), 0.0);
                std::fill(p_next.begin(), p_next.end(), 0.0);
            }
        }
    };

    std::vector<std::thread> pool;
    for (int i = 0; i < n_threads; ++i) pool.emplace_back(worker, i);
    for (auto& th : pool) th.join();

    SpectralResult res;
    res.ret_prob.assign(t_max + 1, 0.0);
    for (int t = 0; t <= t_max; ++t) {
        double s = 0.0;
        for (int i = 0; i < n_threads; ++i) s += thr_sum[i][t];
        res.ret_prob[t] = s / n_sources;
    }
    res.ts.resize(t_max);
    res.dS.resize(t_max);
    for (int i = 0; i < t_max; ++i) {
        int t = i + 1;
        res.ts[i] = t;
        double dlnP, dlnt;
        if (i == 0) {
            dlnP = std::log(res.ret_prob[2]) - std::log(res.ret_prob[1]);
            dlnt = std::log(2.0) - std::log(1.0);
        } else if (i == t_max - 1) {
            dlnP = std::log(res.ret_prob[t_max]) - std::log(res.ret_prob[t_max - 1]);
            dlnt = std::log(double(t_max)) - std::log(double(t_max - 1));
        } else {
            dlnP = std::log(res.ret_prob[t + 1]) - std::log(res.ret_prob[t - 1]);
            dlnt = std::log(double(t + 1)) - std::log(double(t - 1));
        }
        res.dS[i] = -2.0 * (dlnP / dlnt);
    }
    res.dS_uv = res.dS[std::min(3, t_max - 1)]; // t=4
    res.dS_mid = res.dS[std::min(49, t_max - 1)]; // t=50
    // Average d_S over IR plateau t in [120, min(200, t_max)]
    int ir0 = std::min(119, t_max - 1), ir1 = std::min(199, t_max - 1);
    double sum_ir = 0.0;
    for (int i = ir0; i <= ir1; ++i) sum_ir += res.dS[i];
    res.dS_ir = sum_ir / std::max(1, ir1 - ir0 + 1);
    return res;
}

// ============================================================================
// Exact Myrheim-Meyer Inversion R(d) = Gamma(d+1)*Gamma(d/2) / (4*Gamma(3d/2))
// ============================================================================
static inline double mm_R(double d) {
    return std::exp(std::lgamma(d + 1.0) + std::lgamma(0.5 * d) - std::log(4.0) - std::lgamma(1.5 * d));
}

static inline double invert_d_mm(int64_t n, int64_t c2) {
    if (n < 5 || c2 <= 0) return std::numeric_limits<double>::quiet_NaN();
    double R = 2.0 * double(c2) / (double(n) * double(n - 1));
    if (R <= 1e-6 || R >= 0.9999) return std::numeric_limits<double>::quiet_NaN();
    double lo = 1.001, hi = 12.0;
    for (int it = 0; it < 60; ++it) {
        double mid = 0.5 * (lo + hi);
        if (mm_R(mid) > R) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
}

// ============================================================================
// Mode 1: bench_scaling (Experiments 9A & 9D-i: V=1,000 -> 97,336, T -> 584,016)
// ============================================================================
void run_bench_scaling(int n_threads) {
    std::vector<int> Ls = {10, 16, 22, 32, 46}; // V = 1000, 4096, 10648, 32768, 97336
    std::cout << "{\n  \"mode\": \"bench_scaling\",\n  \"threads\": " << n_threads << ",\n  \"runs\": [\n";
    for (size_t idx = 0; idx < Ls.size(); ++idx) {
        int L = Ls[idx];
        auto t_start = std::chrono::steady_clock::now();
        Simplicial3Manifold M;
        M.build_kuhn_T3(L);
        auto t_built = std::chrono::steady_clock::now();
        double build_sec = std::chrono::duration<double>(t_built - t_start).count();

        int64_t V0 = M.live_verts;
        int64_t T_eq = static_cast<int64_t>(6.85 * double(V0));
        FastRng rng(20260900ULL + L);

        // Test 100% bi-unitarity (50 2-3/3-2 + 50 1-4/4-1)
        auto [bi_ok, bi_tot] = M.test_biunitarity(100, rng);

        // Phase 1: Melt Kuhn crystal into isotropic 3D Delaunay-equilibrium T_eq = 6.85*V!
        double lam_T = 0.005;
        int64_t n_melt = std::max<int64_t>(1500000, T_eq * 22);
        M.run_metropolis(n_melt, 0.14, lam_T, T_eq, rng, 65);

        // Phase 2: Dedicated stationary-equilibrium throughput benchmark!
        int64_t n_attempts = 2000000;
        auto t_mc0 = std::chrono::steady_clock::now();
        auto counts = M.run_metropolis(n_attempts, 0.14, lam_T, T_eq, rng, 65);
        auto t_mc1 = std::chrono::steady_clock::now();
        double mc_sec = std::chrono::duration<double>(t_mc1 - t_mc0).count();
        int64_t acc_tot = counts[1] + counts[2];
        double att_per_sec = double(counts[0]) / mc_sec;
        double acc_per_sec = double(acc_tot) / mc_sec;

        // Measure ADM stationary spin-2 shear f_Weyl across 8 strict Delta-T === 0 volume-preserving slices!
        int64_t T_stat = static_cast<int64_t>(M.alive_tets.size());
        std::vector<double> f_weyls, thetas;
        auto lam_prev = M.measure_torus_adm_lambdas();
        int64_t slice_pairs = std::max<int64_t>(5000, T_stat / 4);
        for (int s = 0; s < 8; ++s) {
            M.run_strict_fixed_T_pairs(slice_pairs, 0.14, rng, 65);
            auto lam_now = M.measure_torus_adm_lambdas();
            double ev[3];
            for (int k = 0; k < 3; ++k) ev[k] = std::log(lam_prev[k] / lam_now[k]);
            double nrm = std::sqrt(ev[0]*ev[0] + ev[1]*ev[1] + ev[2]*ev[2]);
            if (nrm > 1e-12) {
                double th = (ev[0] + ev[1] + ev[2]) / 3.0;
                double sig = std::sqrt((ev[0]-th)*(ev[0]-th) + (ev[1]-th)*(ev[1]-th) + (ev[2]-th)*(ev[2]-th));
                f_weyls.push_back(sig / nrm);
                thetas.push_back(std::abs(th));
            }
            lam_prev = lam_now;
        }
        double mean_fw = std::accumulate(f_weyls.begin(), f_weyls.end(), 0.0) / std::max<size_t>(1, f_weyls.size());
        double mean_th = std::accumulate(thetas.begin(), thetas.end(), 0.0) / std::max<size_t>(1, thetas.size());

        auto inv = M.verify_invariants();

        // 16-thread CDT dual spectral dimension d_S(t), t=1..220
        int t_max = 220;
        int n_src = (L <= 22) ? 96 : 64;
        auto t_sp0 = std::chrono::steady_clock::now();
        auto sp = compute_dual_spectral_parallel(M, t_max, n_src, n_threads, 99100ULL + L);
        auto t_sp1 = std::chrono::steady_clock::now();
        double sp_sec = std::chrono::duration<double>(t_sp1 - t_sp0).count();

        std::cerr << "[9A/9D] L=" << L << " V=" << inv.V << " T=" << inv.T
                  << " chi=" << inv.chi << " bad_tris=" << inv.bad_tris
                  << " | att/s=" << std::fixed << std::setprecision(0) << att_per_sec
                  << " acc/s=" << acc_per_sec
                  << " | <n_e>=" << std::setprecision(4) << inv.mean_edeg
                  << " f_Weyl=" << std::setprecision(3) << mean_fw
                  << " | d_S(4)=" << sp.dS_uv << " d_S(50)=" << sp.dS_mid << " d_S_IR=" << sp.dS_ir
                  << " (sp=" << std::setprecision(2) << sp_sec << "s)\n";

        std::cout << "    {\n";
        std::cout << "      \"L\": " << L << ", \"V\": " << inv.V << ", \"E\": " << inv.E
                  << ", \"F\": " << inv.F << ", \"T\": " << inv.T
                  << ", \"chi\": " << inv.chi << ", \"bad_tris\": " << inv.bad_tris
                  << ", \"min_edeg\": " << inv.min_edeg << ",\n";
        std::cout << "      \"build_sec\": " << std::fixed << std::setprecision(4) << build_sec
                  << ", \"mc_sec\": " << mc_sec << ", \"sp_sec\": " << sp_sec << ",\n";
        std::cout << "      \"biunitary_ok\": " << bi_ok << ", \"biunitary_total\": " << bi_tot << ",\n";
        std::cout << "      \"attempts\": " << counts[0] << ", \"accepted_23\": " << counts[1]
                  << ", \"accepted_32\": " << counts[2]
                  << ", \"attempts_per_sec\": " << std::setprecision(1) << att_per_sec
                  << ", \"accepted_per_sec\": " << acc_per_sec << ",\n";
        std::cout << "      \"mean_edeg\": " << std::setprecision(5) << inv.mean_edeg
                  << ", \"std_edeg\": " << inv.std_edeg
                  << ", \"mean_deficit\": " << inv.mean_deficit
                  << ", \"f_Weyl\": " << std::setprecision(4) << mean_fw
                  << ", \"abs_theta\": " << std::setprecision(6) << mean_th << ",\n";
        std::cout << "      \"dS_uv_t4\": " << std::setprecision(4) << sp.dS_uv
                  << ", \"dS_mid_t50\": " << sp.dS_mid
                  << ", \"dS_ir_120_200\": " << sp.dS_ir << ",\n";
        std::cout << "      \"dS_ts\": [";
        for (int t = 1; t <= t_max; t += 2) {
            if (t > 1) std::cout << ",";
            std::cout << t;
        }
        std::cout << "],\n      \"dS_vals\": [";
        for (int t = 1; t <= t_max; t += 2) {
            if (t > 1) std::cout << ",";
            std::cout << std::setprecision(4) << sp.dS[t - 1];
        }
        std::cout << "]\n    }" << (idx + 1 < Ls.size() ? "," : "") << "\n";
    }
    std::cout << "  ]\n}\n";
}

// ============================================================================
// Mode 2: alexandrov (Experiment 9D-ii: Macroscopic Open Alexandrov Sub-Diamonds
// across TWO FULL DECADES of volume |I| in [40, 12000] on V=4,096 & V=10,648)
// ============================================================================
void run_alexandrov(int n_threads) {
    // Bin edges spanning nearly THREE FULL DECADES of open Alexandrov volume!
    const std::vector<std::pair<int, int>> bins = {
        {40, 100}, {100, 250}, {250, 600}, {600, 1500}, {1500, 4000}, {4000, 10000}, {10000, 26000}
    };
    std::vector<int> Ls = {8, 12, 16, 20}; // V = 512, 1,728, 4,096, 8,000 (Phase-4 scale -> macroscopic!)
    std::cout << "{\n  \"mode\": \"alexandrov\",\n  \"runs\": [\n";

    for (size_t ri = 0; ri < Ls.size(); ++ri) {
        int L = Ls[ri];
        Simplicial3Manifold M;
        M.build_kuhn_T3(L);
        int32_t V = static_cast<int32_t>(M.live_verts);
        int64_t T_eq = static_cast<int64_t>(6.85 * double(V));
        FastRng rng(888000ULL + L);
        // Heavy melting to destroy all Kuhn cubic anisotropy & reach isotropic equilibrium T_eq = 6.85*V!
        double lam_T = 0.005;
        M.run_metropolis(T_eq * 24, 0.14, lam_T, T_eq, rng, 65);
        for (int32_t tid : M.alive_tets) M.tets[tid].creator_ev = 0;

        // Foliated causal Pachner production slices recording EXACT Phase-4 union causal DAG ({vert_last_ev} | {tet_creators})
        int n_slices = (L <= 12) ? 24 : ((L == 16) ? 32 : 36);
        std::vector<std::vector<int32_t>> adj_fwd(1);
        std::vector<std::vector<int32_t>> adj_bwd(1);
        std::vector<int32_t> ev_slice(1, 0);
        std::vector<std::array<float, 3>> ev_pos(1, {0.0f, 0.0f, 0.0f});
        std::vector<int32_t> vert_last_ev(V, 0);
        int32_t next_ev = 1;

        static constexpr int edge_pairs[6][2] = {{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
        int64_t moves_per_slice = T_eq * 14;
        for (int sl = 1; sl <= n_slices; ++sl) {
            int32_t slice_start = next_ev;
            std::vector<std::pair<int32_t, int32_t>> new_v_ev;
            for (int64_t att = 0; att < moves_per_slice; ++att) {
                int32_t tid = M.alive_tets[rng.next_bound(static_cast<uint32_t>(M.alive_tets.size()))];
                bool want_32 = ((rng.next_u64() & 1ULL) != 0);
                if (!want_32) {
                    int f = rng.next_bound(4);
                    const Tet& t = M.tets[tid];
                    int32_t a = t.v[(f == 0) ? 1 : 0];
                    int32_t b = t.v[(f <= 1) ? 2 : 1];
                    int32_t c = t.v[(f <= 2) ? 3 : 2];
                    int32_t p = -1, q = -1;
                    int32_t parents[2];
                    if (M.try_pachner_23(a, b, c, next_ev, 0.14, lam_T, T_eq, 0.0, slice_start, 65, &rng, parents, &p, &q)) {
                        int32_t eid = next_ev++;
                        adj_fwd.emplace_back();
                        adj_bwd.emplace_back();
                        ev_slice.push_back(sl);
                        ev_pos.push_back(M.vert_pos[a]);
                        int32_t bipy[5] = {a, b, c, p, q};
                        int32_t uniq_p[8]; int np = 0;
                        auto add_parent = [&](int32_t pe) {
                            if (pe > 0 && pe < slice_start) {
                                for (int j = 0; j < np; ++j) if (uniq_p[j] == pe) return;
                                uniq_p[np++] = pe;
                            }
                        };
                        for (int k = 0; k < 5; ++k) { add_parent(vert_last_ev[bipy[k]]); new_v_ev.push_back({bipy[k], eid}); }
                        add_parent(parents[0]); add_parent(parents[1]);
                        for (int j = 0; j < np; ++j) {
                            adj_fwd[uniq_p[j]].push_back(eid);
                            adj_bwd[eid].push_back(uniq_p[j]);
                        }
                    }
                } else {
                    int ei = rng.next_bound(6);
                    int32_t p = M.tets[tid].v[edge_pairs[ei][0]];
                    int32_t q = M.tets[tid].v[edge_pairs[ei][1]];
                    int32_t a = -1, b = -1;
                    for (int k = 0; k < 4; ++k) {
                        int32_t u = M.tets[tid].v[k];
                        if (u != p && u != q) { if (a < 0) a = u; else b = u; }
                    }
                    int32_t c = -1;
                    if (a >= 0 && b >= 0) {
                        TriSlot* s1 = M.tri_map.find(make_tri_key(p, q, a));
                        if (s1) {
                            int32_t t1 = (s1->t0 == tid) ? s1->t1 : s1->t0;
                            if (t1 >= 0) c = Simplicial3Manifold::opposite_vertex(M.tets[t1], p, q, a);
                        }
                    }
                    int32_t parents[3];
                    if (c >= 0 && M.try_pachner_32_from_tet(tid, p, q, next_ev, 0.14, lam_T, T_eq, 0.0, slice_start, &rng, parents)) {
                        int32_t eid = next_ev++;
                        adj_fwd.emplace_back();
                        adj_bwd.emplace_back();
                        ev_slice.push_back(sl);
                        ev_pos.push_back(M.vert_pos[p]);
                        int32_t bipy[5] = {a, b, c, p, q};
                        int32_t uniq_p[8]; int np = 0;
                        auto add_parent = [&](int32_t pe) {
                            if (pe > 0 && pe < slice_start) {
                                for (int j = 0; j < np; ++j) if (uniq_p[j] == pe) return;
                                uniq_p[np++] = pe;
                            }
                        };
                        for (int k = 0; k < 5; ++k) { add_parent(vert_last_ev[bipy[k]]); new_v_ev.push_back({bipy[k], eid}); }
                        add_parent(parents[0]); add_parent(parents[1]); add_parent(parents[2]);
                        for (int j = 0; j < np; ++j) {
                            adj_fwd[uniq_p[j]].push_back(eid);
                            adj_bwd[eid].push_back(uniq_p[j]);
                        }
                    }
                }
            }
            for (auto [v_u, ev_u] : new_v_ev) vert_last_ev[v_u] = ev_u;
        }

        auto inv = M.verify_invariants();
        int32_t n_ev = next_ev;

        // Parallel local open Alexandrov sub-diamond sampling across dt = 4..24 slices!
        // Select timelike pairs (p, q) near the spatial axis of p (zero torus wrap!) so ALL 6 bins [40..12000] fill!
        std::vector<int32_t> cand_p;
        for (int32_t u = 1; u < n_ev; ++u) {
            if (ev_slice[u] >= 2 && ev_slice[u] <= 8 && !adj_fwd[u].empty()) cand_p.push_back(u);
        }
        {
            std::mt19937_64 shuf(77700ULL + L);
            std::shuffle(cand_p.begin(), cand_p.end(), shuf);
            if (cand_p.size() > 110) cand_p.resize(110);
        }

        std::vector<std::vector<std::vector<double>>> thr_bins(
            n_threads, std::vector<std::vector<double>>(bins.size()));
        std::atomic<size_t> next_pi{0};

        auto torus_d2 = [](const std::array<float, 3>& a, const std::array<float, 3>& b) -> float {
            float dx = std::abs(a[0] - b[0]); if (dx > 0.5f) dx = 1.0f - dx;
            float dy = std::abs(a[1] - b[1]); if (dy > 0.5f) dy = 1.0f - dy;
            float dz = std::abs(a[2] - b[2]); if (dz > 0.5f) dz = 1.0f - dz;
            return dx*dx + dy*dy + dz*dz;
        };

        auto alex_worker = [&](int thr_id) {
            std::vector<int32_t> fwd_stamp(n_ev, 0);
            std::vector<int32_t> bwd_stamp(n_ev, 0);
            std::vector<int32_t> local_idx(n_ev, -1);
            int32_t stamp = 1;
            std::vector<int32_t> fwd_list, interval_nodes;
            FastRng lrng(123456ULL + thr_id * 997 + L);
            int max_dt = std::min(30, n_slices - 4);
            float max_r2 = (0.20f) * (0.20f); // near timelike center of lightcone!

            while (true) {
                size_t pi = next_pi.fetch_add(1);
                if (pi >= cand_p.size()) break;
                int32_t p = cand_p[pi];
                int32_t sp = ev_slice[p];
                int32_t cur_st = stamp++;
                fwd_list.clear();
                fwd_stamp[p] = cur_st;
                fwd_list.push_back(p);
                for (size_t qi = 0; qi < fwd_list.size(); ++qi) {
                    int32_t u = fwd_list[qi];
                    if (ev_slice[u] >= sp + max_dt) continue;
                    for (int32_t v : adj_fwd[u]) {
                        if (fwd_stamp[v] != cur_st && ev_slice[v] <= sp + max_dt) {
                            fwd_stamp[v] = cur_st;
                            fwd_list.push_back(v);
                        }
                    }
                }
                if (fwd_list.size() < 60) continue;

                // Stratify central timelike q candidates by slice separation dt = 4..max_dt!
                std::vector<int32_t> by_dt[32];
                for (size_t i = 1; i < fwd_list.size(); ++i) {
                    int32_t q = fwd_list[i];
                    int dt = ev_slice[q] - sp;
                    if (dt >= 4 && dt <= max_dt && torus_d2(ev_pos[p], ev_pos[q]) <= max_r2) {
                        by_dt[dt].push_back(q);
                    }
                }
                for (int dt = 4; dt <= max_dt; dt += 2) {
                    if (by_dt[dt].empty()) continue;
                    int n_pick = std::min<int>((dt >= 22 ? 2 : 3), static_cast<int>(by_dt[dt].size()));
                    for (int tq = 0; tq < n_pick; ++tq) {
                        int32_t q = by_dt[dt][lrng.next_bound(static_cast<uint32_t>(by_dt[dt].size()))];
                        int32_t bst = stamp++;
                        interval_nodes.clear();
                        bwd_stamp[q] = bst;
                        interval_nodes.push_back(q);
                        bool too_big = false;
                        for (size_t bi = 0; bi < interval_nodes.size(); ++bi) {
                            int32_t u = interval_nodes[bi];
                            for (int32_t prev : adj_bwd[u]) {
                                if (fwd_stamp[prev] == cur_st && bwd_stamp[prev] != bst) {
                                    bwd_stamp[prev] = bst;
                                    interval_nodes.push_back(prev);
                                    if (interval_nodes.size() > 26500) { too_big = true; break; }
                                }
                            }
                            if (too_big) break;
                        }
                        if (too_big) continue;
                        int32_t c1 = static_cast<int32_t>(interval_nodes.size()) - 2;
                        if (c1 < bins.front().first || c1 >= bins.back().second) continue;

                        std::vector<int32_t> open_nodes;
                        open_nodes.reserve(c1);
                        for (int32_t u : interval_nodes) {
                            if (u != p && u != q) open_nodes.push_back(u);
                        }
                        std::sort(open_nodes.begin(), open_nodes.end());
                        for (int32_t i = 0; i < c1; ++i) local_idx[open_nodes[i]] = i;

                        int words = (c1 + 63) / 64;
                        std::vector<uint64_t> anc(static_cast<size_t>(c1) * words, 0ULL);
                        int64_t c2 = 0;
                        for (int32_t i = 0; i < c1; ++i) {
                            int32_t u = open_nodes[i];
                            uint64_t* ai = &anc[static_cast<size_t>(i) * words];
                            for (int32_t prev : adj_bwd[u]) {
                                if (bwd_stamp[prev] == bst && prev != p) {
                                    int32_t j = local_idx[prev];
                                    if (j >= 0 && j < i) {
                                        ai[j >> 6] |= (1ULL << (j & 63));
                                        const uint64_t* aj = &anc[static_cast<size_t>(j) * words];
                                        for (int w = 0; w < words; ++w) ai[w] |= aj[w];
                                    }
                                }
                            }
                            for (int w = 0; w < words; ++w) c2 += __builtin_popcountll(ai[w]);
                        }
                        for (int32_t u : open_nodes) local_idx[u] = -1;

                        double dmm = invert_d_mm(c1, c2);
                        if (!std::isnan(dmm)) {
                            for (size_t b = 0; b < bins.size(); ++b) {
                                if (c1 >= bins[b].first && c1 < bins[b].second) {
                                    thr_bins[thr_id][b].push_back(dmm);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        };

        std::vector<std::thread> pool;
        for (int i = 0; i < n_threads; ++i) pool.emplace_back(alex_worker, i);
        for (auto& th : pool) th.join();

        std::cerr << "[9D-Alex] L=" << L << " V=" << inv.V << " T=" << inv.T << " chi=" << inv.chi
                  << " events=" << (n_ev - 1) << "\n";
        std::cout << "    {\n";
        std::cout << "      \"L\": " << L << ", \"V\": " << inv.V << ", \"T\": " << inv.T
                  << ", \"chi\": " << inv.chi << ", \"n_events\": " << (n_ev - 1) << ",\n";
        std::cout << "      \"bins\": [\n";
        for (size_t b = 0; b < bins.size(); ++b) {
            std::vector<double> vals;
            for (int t = 0; t < n_threads; ++t)
                vals.insert(vals.end(), thr_bins[t][b].begin(), thr_bins[t][b].end());
            double mean = 0, sd = 0, med = 0;
            if (!vals.empty()) {
                std::sort(vals.begin(), vals.end());
                mean = std::accumulate(vals.begin(), vals.end(), 0.0) / vals.size();
                double v = 0;
                for (double x : vals) v += (x - mean) * (x - mean);
                sd = std::sqrt(v / vals.size());
                med = vals[vals.size() / 2];
            }
            std::cerr << "        |I| in [" << bins[b].first << "," << bins[b].second << "): n="
                      << vals.size() << " mean=" << std::fixed << std::setprecision(4) << mean
                      << " ± " << sd << " (med=" << med << ")\n";
            std::cout << "        {\"lo\": " << bins[b].first << ", \"hi\": " << bins[b].second
                      << ", \"n\": " << vals.size()
                      << ", \"mean\": " << std::fixed << std::setprecision(4) << mean
                      << ", \"std\": " << sd << ", \"med\": " << med << "}"
                      << (b + 1 < bins.size() ? "," : "") << "\n";
        }
        std::cout << "      ]\n    }" << (ri + 1 < Ls.size() ? "," : "") << "\n";
    }
    std::cout << "  ]\n}\n";
}

// ============================================================================
// Mode 3: choptuik (Experiment 9C: Macroscopic V=4,096 & V=10,648 Live
// Symplectic Klein-Gordon + Unbiased Causal 4D Pachner Collapse Scan)
// ============================================================================
struct ChoptuikRow {
    double A0 = 0;
    int64_t V = 0, T = 0, chi = 0, bad_tris = 0;
    double final_curv = 0, final_curv_std = 0;
    double throat_ratio = 1.0, throat_pinch = 0.0, throat_pinch_std = 0.0;
    double flux_ratio = 1.0, flux_choke = 0.0, flux_choke_std = 0.0;
    double shapiro_dl = 0.0, shapiro_dl_std = 0.0;
    double vac_geo = 0.0, final_geo = 0.0;
    int64_t total_acc = 0;
};

static void bfs_distances(int32_t V, const std::vector<int32_t>& row_ptr,
                          const std::vector<int32_t>& col_idx, int32_t src,
                          std::vector<int32_t>& dist) {
    dist.assign(V, -1);
    std::vector<int32_t> q;
    q.reserve(V);
    dist[src] = 0;
    q.push_back(src);
    for (size_t i = 0; i < q.size(); ++i) {
        int32_t u = q[i];
        int32_t du = dist[u] + 1;
        for (int32_t idx = row_ptr[u]; idx < row_ptr[u + 1]; ++idx) {
            int32_t v = col_idx[idx];
            if (dist[v] < 0) {
                dist[v] = du;
                q.push_back(v);
            }
        }
    }
}

void run_choptuik_for_L(int L, const std::vector<double>& amps, int n_steps, int n_threads,
                        std::vector<ChoptuikRow>& out_rows) {
    // Build & melt base manifold to isotropic 3D Delaunay equilibrium T_eq = 6.85*V!
    Simplicial3Manifold M0;
    M0.build_kuhn_T3(L);
    int32_t V = static_cast<int32_t>(M0.live_verts);
    int64_t T_eq = static_cast<int64_t>(6.85 * double(V));
    FastRng rng0(20269000ULL + L);
    double lam_T = 0.005;
    M0.run_metropolis(T_eq * 14, 0.14, lam_T, T_eq, rng0, 65);
    for (int32_t tid : M0.alive_tets) M0.tets[tid].creator_ev = 0;

    // Extract radial distance from center vertex 0 & 8 antipodal core-spanning geodesic probe pairs on shell r=3
    std::vector<int32_t> rp0, ci0, dist0;
    M0.build_primal_csr(V, rp0, ci0);
    int32_t center_v = (L / 2) * L * L + (L / 2) * L + (L / 2);
    bfs_distances(V, rp0, ci0, center_v, dist0);

    int r_probe = (L >= 20) ? 3 : 3;
    std::vector<int32_t> ring;
    for (int32_t v = 0; v < V; ++v) if (dist0[v] == r_probe) ring.push_back(v);
    std::vector<std::pair<int32_t, int32_t>> d_pairs;
    std::vector<uint8_t> used(V, 0);
    std::vector<int32_t> dtmp;
    for (int32_t vs : ring) {
        if (d_pairs.size() >= 8) break;
        if (used[vs]) continue;
        bfs_distances(V, rp0, ci0, vs, dtmp);
        int32_t best_v = -1, best_d = -1;
        for (int32_t vd : ring) {
            if (!used[vd] && dtmp[vd] > best_d) { best_d = dtmp[vd]; best_v = vd; }
        }
        if (best_v >= 0 && best_d >= 5) {
            d_pairs.push_back({vs, best_v});
            used[vs] = 1; used[best_v] = 1;
        }
    }

    // Snapshot base tets for independent parallel copies
    std::vector<std::array<int32_t, 4>> base_tets;
    base_tets.reserve(M0.alive_tets.size());
    for (int32_t tid : M0.alive_tets) {
        const Tet& t = M0.tets[tid];
        base_tets.push_back({t.v[0], t.v[1], t.v[2], t.v[3]});
    }

    const int n_seeds = 4;
    size_t n_tasks = amps.size() * n_seeds;
    std::vector<ChoptuikRow> raw_rows(n_tasks);
    std::atomic<size_t> next_ti{0};

    auto worker = [&]() {
        const double m2 = 1.0, dt_sub = 0.05;
        const double sigma_r = 2.0;
        const double regge_beta = 0.14;
        std::vector<int32_t> rp, ci, d_bfs;

        while (true) {
            size_t ti = next_ti.fetch_add(1);
            if (ti >= n_tasks) break;
            size_t ai = ti / n_seeds;
            int sd = static_cast<int>(ti % n_seeds);
            double A0 = amps[ai];

            Simplicial3Manifold M;
            M.L_grid = L;
            M.vert_deg.assign(V, 0);
            M.vert_pos = M0.vert_pos;
            M.tri_map.rehash(base_tets.size() * 4);
            M.edge_map.rehash(V * 16);
            for (const auto& bt : base_tets) M.add_tet(bt[0], bt[1], bt[2], bt[3], 0);
            int64_t T_init = static_cast<int64_t>(M.alive_tets.size());
            double lam_vol = 0.0002;

            FastRng rng(20269500ULL + L * 10000ULL + sd * 9973ULL + static_cast<uint64_t>(A0 * 100.0));
            std::vector<double> phi(V, 0.0), pi(V, 0.0), lap(V, 0.0);
            for (int32_t v = 0; v < V; ++v) {
                double r = double(dist0[v]);
                phi[v] = A0 * std::exp(-(r * r) / (2.0 * sigma_r * sigma_r));
            }

            auto apply_lap = [&](const std::vector<int32_t>& rptr, const std::vector<int32_t>& cidx,
                                 const std::vector<double>& x, std::vector<double>& out) {
                for (int32_t u = 0; u < V; ++u) {
                    int32_t deg = rptr[u + 1] - rptr[u];
                    double s = 0.0;
                    for (int32_t k = rptr[u]; k < rptr[u + 1]; ++k) s += x[cidx[k]];
                    out[u] = deg * x[u] - s;
                }
            };

            auto leapfrog_half = [&]() {
                M.build_primal_csr(V, rp, ci);
                apply_lap(rp, ci, phi, lap);
                for (int32_t u = 0; u < V; ++u) pi[u] -= 0.5 * dt_sub * (lap[u] + m2 * phi[u]);
                for (int32_t u = 0; u < V; ++u) phi[u] += dt_sub * pi[u];
                apply_lap(rp, ci, phi, lap);
                for (int32_t u = 0; u < V; ++u) pi[u] -= 0.5 * dt_sub * (lap[u] + m2 * phi[u]);
            };

            double last_curv = 0.0;
            double throat_sum = 0.0, flux_sum = 0.0, geo_sum = 0.0;
            int tail_cnt = 0;
            int64_t total_acc = 0;

            static constexpr int edge_pairs[6][2] = {{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
            int64_t sweep_attempts = T_init * 3; // rich full unbiased sweep per slice!

            for (int step = 1; step <= n_steps; ++step) {
                leapfrog_half();

                // Unbiased causal Pachner 2-3 / 3-2 sweep coupled to live conserved KG stress-energy T00(p,q)
                for (int64_t att = 0; att < sweep_attempts; ++att) {
                    int32_t tid = M.alive_tets[rng.next_bound(static_cast<uint32_t>(M.alive_tets.size()))];
                    uint64_t r = rng.next_u64();
                    if (r & 1ULL) {
                        int f = static_cast<int>((r >> 1) & 3ULL);
                        const Tet& t = M.tets[tid];
                        int32_t a = t.v[(f == 0) ? 1 : 0];
                        int32_t b = t.v[(f <= 1) ? 2 : 1];
                        int32_t c = t.v[(f <= 2) ? 3 : 2];
                        TriSlot* ts = M.tri_map.find(make_tri_key(a, b, c));
                        if (!ts || ts->t0 < 0 || ts->t1 < 0) continue;
                        int32_t p = Simplicial3Manifold::opposite_vertex(M.tets[ts->t0], a, b, c);
                        int32_t q = Simplicial3Manifold::opposite_vertex(M.tets[ts->t1], a, b, c);
                        if (p < 0 || q < 0 || p == q) continue;
                        double dphi = phi[p] - phi[q];
                        double dI_mat = 0.5 * dphi * dphi + 0.15 * (pi[p]*pi[p] + pi[q]*pi[q] + m2*(phi[p]*phi[p] + phi[q]*phi[q]));
                        if (M.try_pachner_23(a, b, c, step, regge_beta, lam_vol, T_init, dI_mat, step, 65, &rng))
                            total_acc++;
                    } else {
                        int ei = static_cast<int>((r >> 1) % 6ULL);
                        int32_t p = M.tets[tid].v[edge_pairs[ei][0]];
                        int32_t q = M.tets[tid].v[edge_pairs[ei][1]];
                        double dphi = phi[p] - phi[q];
                        double dI_mat = -(0.5 * dphi * dphi + 0.15 * (pi[p]*pi[p] + pi[q]*pi[q] + m2*(phi[p]*phi[p] + phi[q]*phi[q])));
                        if (M.try_pachner_32_from_tet(tid, p, q, step, regge_beta, lam_vol, T_init, dI_mat, step, &rng))
                            total_acc++;
                    }
                }

                leapfrog_half();

                // Measure observables on tail slices
                if (step >= n_steps - 3) {
                    double core_s = 0, far_s = 0;
                    int64_t core_n = 0, far_n = 0, A_throat = 0, flux_out = 0;
                    for (const auto& s : M.edge_map.tab) {
                        if (s.key != FlatEdgeMap::EMPTY && s.key != FlatEdgeMap::TOMB) {
                            int32_t u, v; unpack_edge_key(s.key, u, v);
                            int dmin = std::min(dist0[u], dist0[v]);
                            int dmax = std::max(dist0[u], dist0[v]);
                            double def = 2.0 * PI - s.deg * TET_DIHEDRAL;
                            if (dmin <= 1) { core_s += def; core_n++; }
                            else if (dmin >= 4) { far_s += def; far_n++; }
                            if (dmin == 1 && dmax == 2) A_throat++;
                            if (dmin <= 2 && dmax >= 3) flux_out += s.deg;
                        }
                    }
                    last_curv = (core_s / std::max<int64_t>(1, core_n)) - (far_s / std::max<int64_t>(1, far_n));
                    throat_sum += double(A_throat);
                    flux_sum += double(flux_out);

                    M.build_primal_csr(V, rp, ci);
                    double gsum = 0.0;
                    for (auto [vs, vd] : d_pairs) {
                        bfs_distances(V, rp, ci, vs, d_bfs);
                        gsum += double(d_bfs[vd]);
                    }
                    geo_sum += gsum / std::max<size_t>(1, d_pairs.size());
                    tail_cnt++;
                }
            }

            auto inv = M.verify_invariants();
            ChoptuikRow row;
            row.A0 = A0;
            row.V = inv.V; row.T = inv.T; row.chi = inv.chi; row.bad_tris = inv.bad_tris;
            row.final_curv = last_curv;
            row.throat_ratio = throat_sum / tail_cnt; // raw A_throat first, normalized below
            row.flux_ratio = flux_sum / tail_cnt;
            row.final_geo = geo_sum / tail_cnt;
            row.total_acc = total_acc;
            raw_rows[ti] = row;
        }
    };

    int nt = std::min<int>(n_threads, static_cast<int>(n_tasks));
    std::vector<std::thread> pool;
    for (int i = 0; i < nt; ++i) pool.emplace_back(worker);
    for (auto& th : pool) th.join();

    // Compute vacuum baseline averaged over A0 = 0 seeds (ai = 0)
    double vac_A = 0, vac_F = 0, vac_G = 0;
    for (int sd = 0; sd < n_seeds; ++sd) {
        vac_A += raw_rows[sd].throat_ratio;
        vac_F += raw_rows[sd].flux_ratio;
        vac_G += raw_rows[sd].final_geo;
    }
    vac_A /= n_seeds; vac_F /= n_seeds; vac_G /= n_seeds;

    out_rows.resize(amps.size());
    for (size_t ai = 0; ai < amps.size(); ++ai) {
        double m_curv = 0, m_pinch = 0, m_choke = 0, m_shap = 0, m_tr = 0, m_fr = 0;
        int64_t sum_T = 0, sum_acc = 0, max_bad = 0, sum_chi = 0;
        std::vector<double> vc, vp, vf, vs;
        for (int sd = 0; sd < n_seeds; ++sd) {
            const auto& r = raw_rows[ai * n_seeds + sd];
            double tr = r.throat_ratio / vac_A;
            double pn = std::max(0.0, 1.0 - tr);
            double fr = r.flux_ratio / vac_F;
            double ch = std::max(0.0, 1.0 - fr);
            double sh = r.final_geo - vac_G;
            vc.push_back(r.final_curv); vp.push_back(pn); vf.push_back(ch); vs.push_back(sh);
            m_curv += r.final_curv; m_pinch += pn; m_choke += ch; m_shap += sh; m_tr += tr; m_fr += fr;
            sum_T += r.T; sum_acc += r.total_acc; sum_chi += std::abs(r.chi);
            if (r.bad_tris > max_bad) max_bad = r.bad_tris;
        }
        m_curv /= n_seeds; m_pinch /= n_seeds; m_choke /= n_seeds; m_shap /= n_seeds; m_tr /= n_seeds; m_fr /= n_seeds;
        auto calc_sd = [](const std::vector<double>& v, double m) {
            double s = 0; for (double x : v) s += (x - m) * (x - m);
            return std::sqrt(s / v.size());
        };
        ChoptuikRow agg;
        agg.A0 = amps[ai]; agg.V = V; agg.T = sum_T / n_seeds; agg.chi = sum_chi; agg.bad_tris = max_bad;
        agg.final_curv = m_curv; agg.final_curv_std = calc_sd(vc, m_curv);
        agg.throat_ratio = m_tr; agg.throat_pinch = m_pinch; agg.throat_pinch_std = calc_sd(vp, m_pinch);
        agg.flux_ratio = m_fr; agg.flux_choke = m_choke; agg.flux_choke_std = calc_sd(vf, m_choke);
        agg.shapiro_dl = m_shap; agg.shapiro_dl_std = calc_sd(vs, m_shap);
        agg.total_acc = sum_acc / n_seeds;
        out_rows[ai] = agg;
    }
}

void run_choptuik(int n_threads) {
    std::vector<double> amps = {0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.5, 3.2, 4.0, 5.2, 6.8, 9.0, 12.0, 16.0};
    std::vector<int> Ls = {16, 22}; // V = 4,096 (T~28k) and V = 10,648 (T~73k), 4 seeds each!
    std::cout << "{\n  \"mode\": \"choptuik\",\n  \"n_seeds\": 4,\n  \"scans\": [\n";
    for (size_t si = 0; si < Ls.size(); ++si) {
        int L = Ls[si];
        auto t0 = std::chrono::steady_clock::now();
        std::vector<ChoptuikRow> rows;
        run_choptuik_for_L(L, amps, 22, n_threads, rows);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        std::cerr << "[9C-Choptuik] L=" << L << " (V=" << rows[0].V << ", T=" << rows[0].T
                  << ") finished 14x4=56 runs in " << std::fixed << std::setprecision(2) << sec << "s\n";
        for (const auto& r : rows) {
            std::cerr << "  A0=" << std::setw(5) << std::setprecision(1) << r.A0
                      << " curv=" << std::showpos << std::setprecision(4) << r.final_curv << std::noshowpos
                      << "±" << std::setprecision(3) << r.final_curv_std
                      << " pinch=" << std::setprecision(1) << (r.throat_pinch * 100.0) << "%±" << (r.throat_pinch_std * 100.0) << "%"
                      << " choke=" << std::setprecision(1) << (r.flux_choke * 100.0) << "%"
                      << " shap=" << std::showpos << std::setprecision(3) << r.shapiro_dl << std::noshowpos
                      << "±" << std::setprecision(2) << r.shapiro_dl_std
                      << " chi=" << r.chi << " bad=" << r.bad_tris << "\n";
        }

        std::cout << "    {\n";
        std::cout << "      \"L\": " << L << ", \"V\": " << rows[0].V << ", \"elapsed_sec\": "
                  << std::fixed << std::setprecision(3) << sec << ",\n";
        std::cout << "      \"rows\": [\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& r = rows[i];
            std::cout << "        {\"A0\": " << std::setprecision(2) << r.A0
                      << ", \"V\": " << r.V << ", \"T\": " << r.T
                      << ", \"chi\": " << r.chi << ", \"bad_tris\": " << r.bad_tris
                      << ", \"final_curv\": " << std::setprecision(5) << r.final_curv
                      << ", \"final_curv_std\": " << r.final_curv_std
                      << ", \"throat_ratio\": " << std::setprecision(4) << r.throat_ratio
                      << ", \"throat_pinch\": " << r.throat_pinch
                      << ", \"throat_pinch_std\": " << r.throat_pinch_std
                      << ", \"flux_ratio\": " << r.flux_ratio
                      << ", \"flux_choke\": " << r.flux_choke
                      << ", \"flux_choke_std\": " << r.flux_choke_std
                      << ", \"shapiro_dl\": " << r.shapiro_dl
                      << ", \"shapiro_dl_std\": " << r.shapiro_dl_std
                      << ", \"total_acc\": " << r.total_acc << "}"
                      << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        std::cout << "      ]\n    }" << (si + 1 < Ls.size() ? "," : "") << "\n";
    }
    std::cout << "  ]\n}\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = "bench_scaling";
    int n_threads = static_cast<int>(std::thread::hardware_concurrency());
    if (n_threads <= 0) n_threads = 8;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--threads" && i + 1 < argc) n_threads = std::atoi(argv[++i]);
    }
    if (mode == "bench_scaling") run_bench_scaling(n_threads);
    else if (mode == "alexandrov") run_alexandrov(n_threads);
    else if (mode == "choptuik") run_choptuik(n_threads);
    else {
        std::cerr << "Unknown mode: " << mode << "\n";
        return 1;
    }
    return 0;
}
