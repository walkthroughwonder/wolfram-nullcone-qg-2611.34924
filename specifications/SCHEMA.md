# 4D Simplicial Pachner Certifying Specification Schema (`v1.0.0`)

This repository mirrors the exact 3-layer certifying architecture established in
`discrete-jacobian`:

```text
specifications/     Formal specification of the 4D S⁴ = ∂Δ⁵ seed, bistellar moves,
       │            and required topological / bi-unitary / Dehn–Sommerville invariants
       ▼
implementations/    Untrusted C++20 4D Pachner engine (`pachner_4d_certifier.cpp`)
       │            - Executes live 4D Pachner trajectories exercising all 5 moves:
       │              (1,5), (2,4), (3,3), (4,2), (5,1)
       │            - Checks local vs global Regge ΔS to < 1e-12 at runtime
       │            - Emits compact 6-vertex ∂Δ⁵ witness traces into Lean 4
       ▼
proofs/             Zero-dependency Lean 4.36.0 kernel verifier (Trusted Computing Base)
                    - Proves universally (for ANY complex K and ANY legal 4D move m):
                        1. `closed4_double_counting`: 2 * N3 = 5 * N4
                        2. `pachner_preserves_closed_pseudomanifold`
                        3. `pachner_biunitary`: applyPachner K' m.dual = some K
                        4. `pachner_trace_sound_and_biunitary`: exact multi-step round-trip
                        5. `pachner_4d_all_five_preserve_chi4_and_ds`
                    - Kernel-verifies every step of the C++20 live trajectory (all 5 moves,
                      χ₄ = 2, Dehn–Sommerville, closed 4-pseudomanifold, round-trip bi-unitarity)
                    - Audited by `VerifyAxioms.lean` (0 sorry, 0 native_decide, 0 custom axioms)
```

## Unified 6-Vertex `∂Δ⁵` Move Witness Encoding

Every 4D Pachner bistellar move on a 6-vertex cluster `C = (a0 < a1 < a2 < a3 < a4 < a5)` is
uniquely encoded by `C` together with a 6-bit mask `(m0, m1, m2, m3, m4, m5) : Bool⁶` indicating
which of the 6 pentachora of `∂Δ⁵(C)` are removed (`1 ≤ popcount ≤ 5`); the complementary
`6 - popcount` pentachora are inserted:

| Popcount | Move Kind | `Δ(N0, N1, N2, N3, N4)` | Dual Move (flip all 6 bits) |
|---|---|---|---|
| 1 | `(1, 5)` stellar subdivision | `(+1, +5, +10, +10, +4)` | `(5, 1)` |
| 2 | `(2, 4)` | `(0, +1, +4, +5, +2)` | `(4, 2)` |
| 3 | `(3, 3)` self-dual shear flip | `(0, 0, 0, 0, 0)` | `(3, 3)` |
| 4 | `(4, 2)` | `(0, -1, -4, -5, -2)` | `(2, 4)` |
| 5 | `(5, 1)` vertex collapse | `(-1, -5, -10, -10, -4)` | `(1, 5)` |

This unifies all 5 moves under a single combinatorial theorem (`cluster6_tet_incidence`) and directly
realizes `WolframNullCone.AxiomsDaggerSMC` Axiom 5 (microscopic bi-unitarity) on concrete 4D
triangulations.
