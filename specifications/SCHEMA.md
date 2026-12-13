# 4D Simplicial Pachner Certifying Specification Schema (`v1.1.0`)

This repository mirrors the exact 3-layer certifying architecture established in
`discrete-jacobian`:

```text
specifications/     Formal specification of the 4D S⁴ = ∂Δ⁵ seed, bistellar moves,
       │            and required topological / bi-unitary / Dehn–Sommerville invariants
       ▼
implementations/    Untrusted C++20 4D Pachner engine (`pachner_4d_certifier.cpp`)
       │            - Validates seed_manifold, seed_vertices, expected_seed_f_vector,
       │              expected_chi4, and required_move_kinds from spec JSON
       │            - Executes an ergodic move-coverage trajectory (unconditional acceptance
       │              of proposed PL-manifold moves, NOT Metropolis-Hastings EDT) exercising
       │              all 5 moves: (1,5), (2,4), (3,3), (4,2), (5,1)
       │            - Audits local vs global Regge ΔS to < 1e-12 in float64 at runtime
       │            - Emits compact 6-vertex ∂Δ⁵ witness traces into Lean 4
       ▼
proofs/             Zero-dependency Lean 4.36.0 kernel verifier (Trusted Computing Base)
                    - Enforces FULL 4D PL-manifold simplicial link legality in `isLegalMove`:
                        star_K(σ) ⊆ remPents  ∧  τ ∉ faces(K)
                      where σ = remSimplex (mask=false vertices) and τ = addSimplex (mask=true)
                    - Proves 7 universal 4D PL-Pachner theorems (for ANY closed 4-pseudomanifold K
                      and ANY PL-legal 4D bistellar move m):
                        1. `closed4_double_counting`: 2 * N3 = 5 * N4
                        2. `cluster6_tet_incidence`: every tet of ∂Δ⁵ has incidence 0 or 2
                        3. `pachner_preserves_closed_pseudomanifold`
                        4. `pachner_biunitary`: applyPachner K' m.dual = some K
                        5. `pachner_preserves_chi4_and_ds`: directly coupled to `applyPachner`
                           and `fVector` (chi4 K' = chi4 K ∧ dsTet K' ∧ (dsTri K → dsTri K'))
                        6. `pachner_trace_sound_and_biunitary`: multi-step preservation + round-trip
                        7. `checkCertifiedS4Trace_sound`: sound executable verifier for S⁴ traces
                    - Plus 2 ground S⁴ seed facts (`s4Seed_isClosed4Pseudomanifold`,
                      `s4Seed_fVector_and_chi4`), 1 non-manifold pinch-rejection regression theorem
                      (`audit_pinch_counterexample_rejected`), and 1 live C++20 trajectory cert
                      (`live_s4_trajectory_certified`) — 11 audited theorems total in `proofs/`
                    - Audited uncached via `lake env lean VerifyAxioms.lean` against strict allowlist
                      ⊆ {propext, Classical.choice, Quot.sound} + source escape-hatch scan
```

## Unified 6-Vertex `∂Δ⁵` Move Witness Encoding & PL-Manifold Link Legality

Every 4D Pachner bistellar move on a 6-vertex cluster `C = (a0 < a1 < a2 < a3 < a4 < a5)` is
uniquely encoded by `C` together with a 6-bit mask `(m0, m1, m2, m3, m4, m5) : Bool⁶` indicating
which of the 6 pentachora of `∂Δ⁵(C)` are removed (`1 ≤ popcount ≤ 5`); the complementary
`6 - popcount` pentachora are inserted. Let `σ` (`remSimplex`) be the vertices with mask `false`
(the interior simplex shared by every pentachoron in `remPents`), and `τ` (`addSimplex`) be the
complementary vertices with mask `true` (the dual simplex created by `addPents`).

`Pachner4D.isLegalMove K m` enforces the exact simplicial PL-manifold bistellar conditions:
1. `ClusterValid m.cluster` (`a0 < a1 < a2 < a3 < a4 < a5`)
2. `1 ≤ |remPents| ≤ 5`
3. `remPents ⊆ K`
4. `star_K(σ) ⊆ remPents`: no pentachoron in `K \ remPents` contains `σ`
5. `τ ∉ faces(K)`: no pentachoron in `K` contains `τ`

This simultaneously covers all five move-specific link conditions:

| Popcount | Move Kind | `σ` (removed) | `τ` (created) | Link Guard (`star_K(σ) = rem ∧ τ ∉ K`) | `Δ(N0, N1, N2, N3, N4)` | Dual Move |
|---|---|---|---|---|---|---|
| 1 | `(1, 5)` | pentachoron (5v) | new vertex `w` (1v) | `w ∉ V(K)` (rejects vertex pinch!) | `(+1, +5, +10, +10, +4)` | `(5, 1)` |
| 2 | `(2, 4)` | shared tet (4v) | opposite edge (2v) | opposite edge `∉ E(K)` | `(0, +1, +4, +5, +2)` | `(4, 2)` |
| 3 | `(3, 3)` | shared tri (3v) | opposite tri (3v) | `deg_K(σ) = 3` and opposite tri `∉ F(K)` | `(0, 0, 0, 0, 0)` | `(3, 3)` |
| 4 | `(4, 2)` | shared edge (2v) | opposite tet (4v) | `deg_K(σ) = 4` and opposite tet `∉ T(K)` | `(0, -1, -4, -5, -2)` | `(2, 4)` |
| 5 | `(5, 1)` | collapsed vertex (1v) | new pentachoron (5v) | `deg_K(σ) = 5` and new pent `∉ K` | `(-1, -5, -10, -10, -4)` | `(1, 5)` |

## Trust Boundary

| Property | Checked by Lean 4.36.0 Kernel? | Checked by C++20 Engine? |
|---|---|---|
| Full PL-manifold bistellar link legality (`star_K(σ) = rem ∧ τ ∉ faces(K)`) | **YES** (`isLegalMove`) | Yes (`propose_*`) |
| Closed 4-pseudomanifold closure (`2*N3 = 5*N4`, sorted/nodup) | **YES** (`pachner_preserves_closed_pseudomanifold`) | Yes |
| Exact `χ₄ = 2` and Dehn–Sommerville (`dsTet`, `dsTri`) on concrete `fVector` | **YES** (`pachner_preserves_chi4_and_ds`) | Yes |
| Exact microscopic bi-unitarity & full trajectory round-trip | **YES** (`pachner_biunitary`, `pachner_trace_sound_and_biunitary`) | No (Lean only) |
| Rejection of non-manifold `(1,5)` vertex pinch (`χ₄ = 2 → 1`) | **YES** (`audit_pinch_counterexample_rejected`) | Yes |
| Local vs global Regge action `|ΔS_local - ΔS_global| < 1e-12` | No (float64 C++ audit only) | **YES** |
