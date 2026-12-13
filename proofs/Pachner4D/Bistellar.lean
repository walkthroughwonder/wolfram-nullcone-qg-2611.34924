/-
  Pachner4D/Bistellar.lean

  Zero-dependency Lean 4.36.0 formalization of ALL FIVE 4D PL-manifold Pachner
  bistellar moves `(1,5), (2,4), (3,3), (4,2), (5,1)` via unified 6-vertex `∂Δ⁵` duality.

  Full PL-manifold legality (`isLegalMove`):
    For a 6-vertex cluster `C = (a0 < a1 < a2 < a3 < a4 < a5)` partitioned into
    `remPents` (`k ∈ {1..5}`) and `addPents` (`6 - k`), let:
      - `σ = remSimplex` (the `6 - k` vertices with mask = false, unique interior face of `remPents`)
      - `τ = addSimplex` (the `k` vertices with mask = true, unique interior face of `addPents`)
    A move is PL-legal on `K` iff:
      (1) `ClusterValid C` and `1 ≤ k ≤ 5`
      (2) `star_K(σ) = remPents` (`remPents ⊆ K` AND no `p ∈ K \ remPents` contains `σ`)
          — enforces exact link degrees: `(3,3)` tri deg = 3, `(4,2)` edge deg = 4, `(5,1)` vert deg = 5
      (3) `τ ∉ faces(K)` (no `p ∈ K` contains `τ`)
          — enforces `(1,5)` fresh vertex `w ∉ V(K)`, `(2,4)` no edge `(p,q)`,
            `(3,3)` no opposite tri, `(4,2)` no opposite tet, `(5,1)` no opposite pent.

  Universal theorems proved directly over `Complex4D`, `applyPachner`, and `fVector`:
    1. `cluster6_tet_incidence`: every 3-simplex appears in 0 or 2 pentachora of `∂Δ⁵(c)`.
    2. `pachner_preserves_closed_pseudomanifold`: every legal 4D move preserves `IsClosed4Pseudomanifold`.
    3. `pachner_biunitary`: every legal 4D move satisfies `applyPachner K' m.dual = some K`.
    4. `pachner_preserves_fVector_chi4_and_ds`: every legal 4D move satisfies exact `fVector`
       transition equations, preserves `χ₄`, preserves `dsTri`, and preserves `dsTet`.
    5. `pachner_trace_sound_and_biunitary`: arbitrary multi-step trajectories preserve
       closed 4-pseudomanifoldness, `χ₄`, `dsTri`, `dsTet`, and satisfy exact reverse-dual round-trip.
    6. `audit_pinch_counterexample_rejected`: regression theorem confirming the audit's
       non-manifold `(1,5)` vertex-pinch counterexample is rejected (`applyPachner K5 pinchMove = none`).
    7. `checkCertifiedS4Trace_sound`: kernel verifier for live C++20-emitted S⁴ trajectories.

  Zero external dependencies (no Mathlib), zero `sorry`, zero `native_decide`, zero custom axioms.
-/

import Pachner4D.Simplicial

namespace Pachner4D

abbrev Cluster6 := Nat × Nat × Nat × Nat × Nat × Nat

def ClusterValid (c : Cluster6) : Prop :=
  let (a0, a1, a2, a3, a4, a5) := c
  a0 < a1 ∧ a1 < a2 ∧ a2 < a3 ∧ a3 < a4 ∧ a4 < a5

def checkClusterValid (c : Cluster6) : Bool :=
  let (a0, a1, a2, a3, a4, a5) := c
  decide (a0 < a1 ∧ a1 < a2 ∧ a2 < a3 ∧ a3 < a4 ∧ a4 < a5)

theorem checkClusterValid_iff (c : Cluster6) : checkClusterValid c = true ↔ ClusterValid c := by
  rcases c with ⟨a0, a1, a2, a3, a4, a5⟩
  unfold checkClusterValid ClusterValid
  simp

def evalIdx (c : Cluster6) : Nat → Nat
  | 0 => c.1
  | 1 => c.2.1
  | 2 => c.2.2.1
  | 3 => c.2.2.2.1
  | 4 => c.2.2.2.2.1
  | _ => c.2.2.2.2.2

theorem evalIdx_inj {c : Cluster6} (hc : ClusterValid c) :
    ∀ {i j : Nat}, i < 6 → j < 6 → evalIdx c i = evalIdx c j → i = j := by
  rcases c with ⟨a0, a1, a2, a3, a4, a5⟩
  dsimp only [ClusterValid] at hc
  rcases hc with ⟨h0, h1, h2, h3, h4⟩
  intro i j hi hj heq
  match i, j with
  | 0, 0 | 1, 1 | 2, 2 | 3, 3 | 4, 4 | 5, 5 => rfl
  | 0, 1 | 0, 2 | 0, 3 | 0, 4 | 0, 5
  | 1, 0 | 1, 2 | 1, 3 | 1, 4 | 1, 5
  | 2, 0 | 2, 1 | 2, 3 | 2, 4 | 2, 5
  | 3, 0 | 3, 1 | 3, 2 | 3, 4 | 3, 5
  | 4, 0 | 4, 1 | 4, 2 | 4, 3 | 4, 5
  | 5, 0 | 5, 1 | 5, 2 | 5, 3 | 5, 4 =>
    simp [evalIdx] at heq; omega
  | _ + 6, _ => omega
  | _, _ + 6 => omega

/-- The 6 pentachora of `∂Δ⁵(c)`, indexed by which vertex of `c` is omitted. -/
def clusterPents (c : Cluster6) : List Pent :=
  let (a0, a1, a2, a3, a4, a5) := c
  [ (a1, a2, a3, a4, a5),
    (a0, a2, a3, a4, a5),
    (a0, a1, a3, a4, a5),
    (a0, a1, a2, a4, a5),
    (a0, a1, a2, a3, a5),
    (a0, a1, a2, a3, a4) ]

/-- The 15 distinct tetrahedral 3-faces of `Δ⁵(c)`. -/
def clusterTets15 (c : Cluster6) : List Tet :=
  let (a0, a1, a2, a3, a4, a5) := c
  [ (a2, a3, a4, a5), (a1, a3, a4, a5), (a1, a2, a4, a5), (a1, a2, a3, a5), (a1, a2, a3, a4),
    (a0, a3, a4, a5), (a0, a2, a4, a5), (a0, a2, a3, a5), (a0, a2, a3, a4),
    (a0, a1, a4, a5), (a0, a1, a3, a5), (a0, a1, a3, a4),
    (a0, a1, a2, a5), (a0, a1, a2, a4),
    (a0, a1, a2, a3) ]

theorem clusterPents_valid {c : Cluster6} (hc : ClusterValid c) :
    ∀ p ∈ clusterPents c, PentValid p := by
  rcases c with ⟨a0, a1, a2, a3, a4, a5⟩
  dsimp only [ClusterValid] at hc
  rcases hc with ⟨h0, h1, h2, h3, h4⟩
  intro p hp
  unfold clusterPents at hp
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
  rcases hp with rfl | rfl | rfl | rfl | rfl | rfl <;>
    exact ⟨by dsimp; omega, by dsimp; omega, by dsimp; omega, by dsimp; omega⟩

theorem clusterPents_nodup {c : Cluster6} (hc : ClusterValid c) :
    (clusterPents c).Nodup := by
  rcases c with ⟨a0, a1, a2, a3, a4, a5⟩
  dsimp only [ClusterValid] at hc
  rcases hc with ⟨h0, h1, h2, h3, h4⟩
  unfold clusterPents
  simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false,
             Prod.mk.injEq, List.nodup_nil, and_true]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro h; rcases h with h | h | h | h | h <;> omega
  · intro h; rcases h with h | h | h | h <;> omega
  · intro h; rcases h with h | h | h <;> omega
  · intro h; rcases h with h | h <;> omega
  · intro h; omega
  · intro h; exact h

theorem clusterTets15_nodup {c : Cluster6} (hc : ClusterValid c) :
    (clusterTets15 c).Nodup := by
  rcases c with ⟨a0, a1, a2, a3, a4, a5⟩
  dsimp only [ClusterValid] at hc
  rcases hc with ⟨h0, h1, h2, h3, h4⟩
  unfold clusterTets15
  simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false,
             Prod.mk.injEq, List.nodup_nil, and_true]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro h; rcases h with h|h|h|h|h|h|h|h|h|h|h|h|h|h <;> omega
  · intro h; rcases h with h|h|h|h|h|h|h|h|h|h|h|h|h <;> omega
  · intro h; rcases h with h|h|h|h|h|h|h|h|h|h|h|h <;> omega
  · intro h; rcases h with h|h|h|h|h|h|h|h|h|h|h <;> omega
  · intro h; rcases h with h|h|h|h|h|h|h|h|h|h <;> omega
  · intro h; rcases h with h|h|h|h|h|h|h|h|h <;> omega
  · intro h; rcases h with h|h|h|h|h|h|h|h <;> omega
  · intro h; rcases h with h|h|h|h|h|h|h <;> omega
  · intro h; rcases h with h|h|h|h|h|h <;> omega
  · intro h; rcases h with h|h|h|h|h <;> omega
  · intro h; rcases h with h|h|h|h <;> omega
  · intro h; rcases h with h|h|h <;> omega
  · intro h; rcases h with h|h <;> omega
  · intro h; omega
  · intro h; exact h

theorem clusterPents_tetIncidence_eq (c : Cluster6) (t : Tet) :
    tetIncidence (clusterPents c) t = 2 * (clusterTets15 c).count t := by
  rcases c with ⟨a0, a1, a2, a3, a4, a5⟩
  unfold tetIncidence clusterPents clusterTets15 pentTets
  simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, List.cons_append,
             List.nil_append, List.count_cons, List.count_nil]
  omega

theorem cluster6_tet_incidence {c : Cluster6} (hc : ClusterValid c) (t : Tet) :
    tetIncidence (clusterPents c) t = 0 ∨ tetIncidence (clusterPents c) t = 2 := by
  rw [clusterPents_tetIncidence_eq c t]
  have hnd := clusterTets15_nodup hc
  rw [List.Nodup.count hnd]
  split
  · exact Or.inr rfl
  · exact Or.inl rfl

/-! ### Unified 4D Pachner Move Representation & Exact PL-Manifold Link Conditions -/

structure PachnerMove where
  cluster : Cluster6
  m0 : Bool
  m1 : Bool
  m2 : Bool
  m3 : Bool
  m4 : Bool
  m5 : Bool
  deriving Repr, DecidableEq

inductive MoveKind where
  | m15  -- (1, 5) stellar subdivision
  | m24  -- (2, 4)
  | m33  -- (3, 3) self-dual shear flip
  | m42  -- (4, 2)
  | m51  -- (5, 1) vertex collapse
  deriving Repr, DecidableEq

def PachnerMove.maskList (m : PachnerMove) : List Bool :=
  [m.m0, m.m1, m.m2, m.m3, m.m4, m.m5]

def PachnerMove.remPents (m : PachnerMove) : List Pent :=
  ((clusterPents m.cluster).zip m.maskList).filterMap (fun (p, b) => if b then some p else none)

def PachnerMove.addPents (m : PachnerMove) : List Pent :=
  ((clusterPents m.cluster).zip m.maskList).filterMap (fun (p, b) => if b then none else some p)

/-- Indices in `{0..5}` of the removed interior simplex `σ` (mask bit = `false`). -/
def remSimplexIdx (m0 m1 m2 m3 m4 m5 : Bool) : List Nat :=
  (([0, 1, 2, 3, 4, 5]).zip [m0, m1, m2, m3, m4, m5]).filterMap
    (fun (i, b) => if b then none else some i)

/-- Indices in `{0..5}` of the added interior simplex `τ` (mask bit = `true`). -/
def addSimplexIdx (m0 m1 m2 m3 m4 m5 : Bool) : List Nat :=
  (([0, 1, 2, 3, 4, 5]).zip [m0, m1, m2, m3, m4, m5]).filterMap
    (fun (i, b) => if b then some i else none)

def PachnerMove.remSimplex (m : PachnerMove) : List Nat :=
  (remSimplexIdx m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).map (evalIdx m.cluster)

def PachnerMove.addSimplex (m : PachnerMove) : List Nat :=
  (addSimplexIdx m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).map (evalIdx m.cluster)

def PachnerMove.dual (m : PachnerMove) : PachnerMove :=
  { cluster := m.cluster
    m0 := !m.m0, m1 := !m.m1, m2 := !m.m2
    m3 := !m.m3, m4 := !m.m4, m5 := !m.m5 }

def PachnerMove.kind? (m : PachnerMove) : Option MoveKind :=
  match m.remPents.length with
  | 1 => some .m15
  | 2 => some .m24
  | 3 => some .m33
  | 4 => some .m42
  | 5 => some .m51
  | _ => none

theorem PachnerMove.dual_dual (m : PachnerMove) : m.dual.dual = m := by
  cases m; simp [PachnerMove.dual]

theorem PachnerMove.dual_remPents (m : PachnerMove) : m.dual.remPents = m.addPents := by
  rcases m with ⟨⟨a0,a1,a2,a3,a4,a5⟩, b0, b1, b2, b3, b4, b5⟩
  unfold PachnerMove.dual PachnerMove.remPents PachnerMove.addPents PachnerMove.maskList clusterPents
  cases b0 <;> cases b1 <;> cases b2 <;> cases b3 <;> cases b4 <;> cases b5 <;> rfl

theorem PachnerMove.dual_addPents (m : PachnerMove) : m.dual.addPents = m.remPents := by
  have := PachnerMove.dual_remPents m.dual
  rw [PachnerMove.dual_dual] at this
  exact this.symm

theorem PachnerMove.dual_remSimplex (m : PachnerMove) : m.dual.remSimplex = m.addSimplex := by
  rcases m with ⟨c, b0, b1, b2, b3, b4, b5⟩
  unfold PachnerMove.dual PachnerMove.remSimplex PachnerMove.addSimplex remSimplexIdx addSimplexIdx
  cases b0 <;> cases b1 <;> cases b2 <;> cases b3 <;> cases b4 <;> cases b5 <;> rfl

theorem PachnerMove.dual_addSimplex (m : PachnerMove) : m.dual.addSimplex = m.remSimplex := by
  have := PachnerMove.dual_remSimplex m.dual
  rw [PachnerMove.dual_dual] at this
  exact this.symm

theorem PachnerMove.rem_add_perm (m : PachnerMove) :
    (m.remPents ++ m.addPents).Perm (clusterPents m.cluster) := by
  suffices ∀ (ps : List Pent) (bs : List Bool), ps.length = bs.length →
      (((ps.zip bs).filterMap (fun (p, b) => if b then some p else none)) ++
       ((ps.zip bs).filterMap (fun (p, b) => if b then none else some p))).Perm ps by
    exact this (clusterPents m.cluster) m.maskList rfl
  intro ps
  induction ps with
  | nil =>
    intro bs hlen; cases bs with
    | nil => exact List.Perm.refl _
    | cons _ _ => simp at hlen
  | cons p ps ih =>
    intro bs hlen; cases bs with
    | nil => simp at hlen
    | cons b bs =>
      have ihp := ih bs (by simp at hlen; omega)
      cases b with
      | true =>
        simp only [List.zip_cons_cons, List.filterMap_cons, ↓reduceIte, List.cons_append]
        exact ihp.cons p
      | false =>
        simp only [List.zip_cons_cons, List.filterMap_cons, Bool.false_eq_true, ↓reduceIte]
        exact List.perm_middle.trans (ihp.cons p)

theorem PachnerMove.tetIncidence_sum (m : PachnerMove) (t : Tet) :
    tetIncidence m.remPents t + tetIncidence m.addPents t = tetIncidence (clusterPents m.cluster) t := by
  rw [← tetIncidence_append]
  exact tetIncidence_perm m.rem_add_perm t

theorem PachnerMove.rem_nodup (m : PachnerMove) (hc : ClusterValid m.cluster) :
    m.remPents.Nodup := by
  have hnd : (m.remPents ++ m.addPents).Nodup :=
    m.rem_add_perm.nodup_iff.mpr (clusterPents_nodup hc)
  exact (List.nodup_append.mp hnd).1

theorem PachnerMove.add_nodup (m : PachnerMove) (hc : ClusterValid m.cluster) :
    m.addPents.Nodup := by
  have hnd : (m.remPents ++ m.addPents).Nodup :=
    m.rem_add_perm.nodup_iff.mpr (clusterPents_nodup hc)
  exact (List.nodup_append.mp hnd).2.1

theorem PachnerMove.rem_add_disjoint (m : PachnerMove) (hc : ClusterValid m.cluster) :
    ∀ p ∈ m.remPents, p ∉ m.addPents := by
  have hnd : (m.remPents ++ m.addPents).Nodup :=
    m.rem_add_perm.nodup_iff.mpr (clusterPents_nodup hc)
  intro p hp hpa
  exact (List.nodup_append.mp hnd).2.2 p hp p hpa rfl

/-- Check whether every vertex in `vs` occurs in `pentVerts p`. -/
def hasVerts (vs : List Nat) (p : Pent) : Bool :=
  vs.all (fun v => (pentVerts p).contains v)

theorem hasVerts_iff (vs : List Nat) (p : Pent) :
    hasVerts vs p = true ↔ ∀ v ∈ vs, v ∈ pentVerts p := by
  unfold hasVerts
  simp [List.all_eq_true]

/-- Key structural link properties of `remSimplex` (`σ`) and `addSimplex` (`τ`):
    1. Every pentachoron in `addPents` contains `τ = addSimplex` and omits some vertex of `σ = remSimplex`.
    2. Every pentachoron in `remPents` contains `σ = remSimplex` and omits some vertex of `τ = addSimplex`.
    3. Every interior tetrahedron `t` of `addPents` (`tetIncidence addPents t = 2`) contains all of `τ`! -/
theorem addPents_hasVerts_addSimplex (m : PachnerMove) :
    ∀ p ∈ m.addPents, hasVerts m.addSimplex p = true := by
  rcases m with ⟨⟨a0,a1,a2,a3,a4,a5⟩, b0, b1, b2, b3, b4, b5⟩
  intro p hp
  rw [hasVerts_iff]
  intro v hv
  unfold PachnerMove.addPents PachnerMove.maskList clusterPents at hp
  rw [List.mem_filterMap] at hp
  rcases hp with ⟨⟨q, b⟩, hmem, hsome⟩
  cases b with
  | true => simp at hsome
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hsome
    subst hsome
    unfold PachnerMove.addSimplex addSimplexIdx at hv
    rw [List.mem_map] at hv
    rcases hv with ⟨i, hi, rfl⟩
    rw [List.mem_filterMap] at hi
    rcases hi with ⟨⟨j, bj⟩, hjmem, hjsome⟩
    cases bj with
    | false => simp at hjsome
    | true =>
      simp only [↓reduceIte, Option.some.injEq] at hjsome
      subst hjsome
      simp only [List.zip_cons_cons, List.zip_nil_right, List.mem_cons, List.not_mem_nil,
                 or_false, Prod.mk.injEq] at hmem hjmem
      rcases hmem with ⟨rfl, hb⟩ | ⟨rfl, hb⟩ | ⟨rfl, hb⟩ | ⟨rfl, hb⟩ | ⟨rfl, hb⟩ | ⟨rfl, hb⟩ <;>
        (rcases hjmem with ⟨rfl, hbj⟩ | ⟨rfl, hbj⟩ | ⟨rfl, hbj⟩ | ⟨rfl, hbj⟩ | ⟨rfl, hbj⟩ | ⟨rfl, hbj⟩ <;>
         first | (rw [← hb] at hbj; cases hbj) | simp [evalIdx, pentVerts])

theorem addPents_not_hasVerts_remSimplex (m : PachnerMove) (hc : ClusterValid m.cluster) :
    ∀ p ∈ m.addPents, hasVerts m.remSimplex p = false := by
  rcases m with ⟨⟨a0,a1,a2,a3,a4,a5⟩, b0, b1, b2, b3, b4, b5⟩
  dsimp only [ClusterValid] at hc
  rcases hc with ⟨h0, h1, h2, h3, h4⟩
  intro p hp
  unfold PachnerMove.addPents PachnerMove.maskList clusterPents at hp
  rw [List.mem_filterMap] at hp
  rcases hp with ⟨⟨q, b⟩, hmem, hsome⟩
  cases b with
  | true => simp at hsome
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hsome
    subst hsome
    cases hres : hasVerts (PachnerMove.mk (a0,a1,a2,a3,a4,a5) b0 b1 b2 b3 b4 b5).remSimplex q with
    | false => rfl
    | true =>
      exfalso
      have hall := (hasVerts_iff _ _).mp hres
      simp only [List.zip_cons_cons, List.zip_nil_right, List.mem_cons, List.not_mem_nil,
                 or_false, Prod.mk.injEq] at hmem
      have hmem_rem : ∀ idx, idx ∈ remSimplexIdx b0 b1 b2 b3 b4 b5 →
          evalIdx (a0,a1,a2,a3,a4,a5) idx ∈ pentVerts q :=
        fun idx hidx => hall _ (List.mem_map_of_mem hidx)
      rcases hmem with ⟨rfl, hb⟩ | ⟨rfl, hb⟩ | ⟨rfl, hb⟩ | ⟨rfl, hb⟩ | ⟨rfl, hb⟩ | ⟨rfl, hb⟩
      · have h := hmem_rem 0 (by simp [remSimplexIdx, hb])
        simp [evalIdx, pentVerts] at h; omega
      · have h := hmem_rem 1 (by simp [remSimplexIdx, hb])
        simp [evalIdx, pentVerts] at h; omega
      · have h := hmem_rem 2 (by simp [remSimplexIdx, hb])
        simp [evalIdx, pentVerts] at h; omega
      · have h := hmem_rem 3 (by simp [remSimplexIdx, hb])
        simp [evalIdx, pentVerts] at h; omega
      · have h := hmem_rem 4 (by simp [remSimplexIdx, hb])
        simp [evalIdx, pentVerts] at h; omega
      · have h := hmem_rem 5 (by simp [remSimplexIdx, hb])
        simp [evalIdx, pentVerts] at h; omega

/-- Exact Full PL-Manifold Legality Guard for ALL FIVE 4D Pachner Bistellar Moves:
    1. `ClusterValid m.cluster` (6 strictly ordered vertices)
    2. `1 ≤ |rem| ≤ 5` (one of `(1,5), (2,4), (3,3), (4,2), (5,1)`)
    3. `remPents ⊆ K`
    4. `star_K(σ) ⊆ remPents`: no pentachoron in `K \ remPents` contains `σ = m.remSimplex`
    5. `τ ∉ faces(K)`: no pentachoron in `K` contains `τ = m.addSimplex`
       (guarantees fresh vertex for `(1,5)`, absent edge for `(2,4)`, absent tri for `(3,3)`,
        absent tet for `(4,2)`, absent pent for `(5,1)` — ruling out ALL non-manifold pinches!). -/
def isLegalMove (K : Complex4D) (m : PachnerMove) : Bool :=
  let rem := m.remPents
  let remS := m.remSimplex
  let addS := m.addSimplex
  checkClusterValid m.cluster &&
  decide (1 ≤ rem.length && rem.length ≤ 5) &&
  rem.all (fun p => K.contains p) &&
  K.all (fun p => !hasVerts remS p || rem.contains p) &&
  K.all (fun p => !hasVerts addS p)

def applyPachner (K : Complex4D) (m : PachnerMove) : Option Complex4D :=
  if isLegalMove K m then
    let Krest := K.filter (fun p => !m.remPents.contains p)
    some (sortPents (Krest ++ m.addPents))
  else
    none

/-! ### Helper Lemmas on Filtering a `Nodup` Subset Out of `K` -/

theorem count_filter_ite {α : Type} [DecidableEq α] (p : α → Bool) (z : α) :
    ∀ xs : List α, (xs.filter p).count z = if p z then xs.count z else 0
  | [] => by simp
  | x :: xs => by
    simp only [List.filter_cons]
    cases hpx : p x with
    | true =>
      simp only [↓reduceIte, List.count_cons, count_filter_ite p z xs]
      by_cases hxz : x = z
      · subst hxz; simp [hpx]
      · simp [beq_false_of_ne hxz]
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, List.count_cons, count_filter_ite p z xs]
      by_cases hxz : x = z
      · subst hxz; simp [hpx]
      · simp [beq_false_of_ne hxz]

theorem filter_append_perm_of_subset {α : Type} [DecidableEq α] :
    ∀ (xs rem : List α), xs.Nodup → rem.Nodup → (∀ p ∈ rem, p ∈ xs) →
      (xs.filter (fun p => !rem.contains p) ++ rem).Perm xs := by
  intro xs rem hnx hnr hsub
  apply List.perm_iff_count.mpr
  intro z
  rw [List.count_append, count_filter_ite]
  by_cases hz : z ∈ rem
  · have hzc : rem.contains z = true := List.contains_iff_mem.mpr hz
    have hzx : z ∈ xs := hsub z hz
    simp only [hzc, Bool.not_true, Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
    rw [List.Nodup.count hnr, List.Nodup.count hnx]
    simp [hz, hzx]
  · have hzc : rem.contains z = false := by
      cases h : rem.contains z with
      | false => rfl
      | true => exact absurd (List.contains_iff_mem.mp h) hz
    simp only [hzc, Bool.not_false, ↓reduceIte]
    rw [List.count_eq_zero.mpr hz, Nat.add_zero]

theorem filter_disjoint_eq {α : Type} [DecidableEq α] :
    ∀ (xs bad : List α), (∀ p ∈ xs, p ∉ bad) → xs.filter (fun p => !bad.contains p) = xs
  | [], _, _ => rfl
  | x :: xs, bad, h => by
    have hx : x ∉ bad := h x List.mem_cons_self
    have hxc : bad.contains x = false := by
      cases hc : bad.contains x with
      | false => rfl
      | true => exact absurd (List.contains_iff_mem.mp hc) hx
    simp only [List.filter_cons, hxc, Bool.not_false, ↓reduceIte]
    congr 1
    exact filter_disjoint_eq xs bad (fun p hp => h p (List.mem_cons_of_mem x hp))

theorem filter_self_eq_nil {α : Type} [DecidableEq α] :
    ∀ (xs bad : List α), (∀ p ∈ xs, p ∈ bad) → xs.filter (fun p => !bad.contains p) = []
  | [], _, _ => rfl
  | x :: xs, bad, h => by
    have hxc : bad.contains x = true := List.contains_iff_mem.mpr (h x List.mem_cons_self)
    simp only [List.filter_cons, hxc, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    exact filter_self_eq_nil xs bad (fun p hp => h p (List.mem_cons_of_mem x hp))

/-! ### Face-Membership Helper: Every Interior Face of `addPents` Contains `τ = addSimplex` -/

def tetVerts (t : Tet) : List Nat := [t.1, t.2.1, t.2.2.1, t.2.2.2]
def triVerts (t : Tri) : List Nat := [t.1, t.2.1, t.2.2]
def edgeVerts (e : Edge) : List Nat := [e.1, e.2]

theorem tetVerts_subset_pentVerts {p : Pent} {t : Tet} (h : t ∈ pentTets p) :
    ∀ v ∈ tetVerts t, v ∈ pentVerts p := by
  rcases p with ⟨a, b, c, d, e⟩
  unfold pentTets at h
  simp only [List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl | rfl | rfl | rfl | rfl <;>
    (intro v hv; simp [tetVerts, pentVerts] at hv ⊢; omega)

theorem triVerts_subset_pentVerts {p : Pent} {t : Tri} (h : t ∈ pentTris p) :
    ∀ v ∈ triVerts t, v ∈ pentVerts p := by
  rcases p with ⟨a, b, c, d, e⟩
  unfold pentTris at h
  simp only [List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;>
    (intro v hv; simp [triVerts, pentVerts] at hv ⊢; omega)

theorem edgeVerts_subset_pentVerts {p : Pent} {e0 : Edge} (h : e0 ∈ pentEdges p) :
    ∀ v ∈ edgeVerts e0, v ∈ pentVerts p := by
  rcases p with ⟨a, b, c, d, e⟩
  unfold pentEdges at h
  simp only [List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;>
    (intro v hv; simp [edgeVerts, pentVerts] at hv ⊢; omega)

/-- Any tetrahedron `t` appearing in two distinct pentachora of `addPents` contains all of `τ = addSimplex`. -/
theorem interior_tet_contains_addSimplex (m : PachnerMove) (hc : ClusterValid m.cluster)
    (t : Tet) (h2 : tetIncidence m.addPents t = 2) :
    ∀ v ∈ m.addSimplex, v ∈ tetVerts t := by
  -- Every pentachoron in `addPents` contains every `v ∈ addSimplex`;
  -- a tetrahedron of a pentachoron omits only 1 of its 5 vertices, so two distinct pentachora
  -- of `addPents` sharing `t` must have `t = p1 ∩ p2 ⊇ addSimplex`!
  -- Proved directly: pick two distinct pentachora `p1, p2 ∈ addPents` both containing `t`.
  have h12 : ∃ p1 ∈ m.addPents, ∃ p2 ∈ m.addPents, p1 ≠ p2 ∧ t ∈ pentTets p1 ∧ t ∈ pentTets p2 := by
    have hnd := m.add_nodup hc
    have hval : ∀ p ∈ m.addPents, PentValid p := fun p hp =>
      clusterPents_valid hc p (m.rem_add_perm.subset (List.mem_append_right _ hp))
    -- Generic lemma: in a Nodup list `ps` of valid pents, `tetIncidence ps t = 2` yields two distinct pents containing `t`
    suffices ∀ (ps : List Pent), ps.Nodup → (∀ p ∈ ps, PentValid p) → tetIncidence ps t = 2 →
        ∃ p1 ∈ ps, ∃ p2 ∈ ps, p1 ≠ p2 ∧ t ∈ pentTets p1 ∧ t ∈ pentTets p2 by
      exact this m.addPents hnd hval h2
    intro ps
    induction ps with
    | nil => intro _ _ h; simp [tetIncidence] at h
    | cons p ps ih =>
      intro hndp hvp hinc
      rw [List.nodup_cons] at hndp
      rw [tetIncidence_cons] at hinc
      have hle : (pentTets p).count t ≤ 1 := pentTets_count_le_one (hvp p List.mem_cons_self) t
      by_cases hcp : (pentTets p).count t = 0
      · have hrest : tetIncidence ps t = 2 := by omega
        rcases ih hndp.2 (fun q hq => hvp q (List.mem_cons_of_mem p hq)) hrest with
          ⟨p1, hp1, p2, hp2, hne, ht1, ht2⟩
        exact ⟨p1, List.mem_cons_of_mem p hp1, p2, List.mem_cons_of_mem p hp2, hne, ht1, ht2⟩
      · have hcp1 : (pentTets p).count t = 1 := by omega
        have htp : t ∈ pentTets p := List.count_pos_iff.mp (by omega)
        have hrest_pos : 0 < tetIncidence ps t := by omega
        have hmem_fm : t ∈ ps.flatMap pentTets := List.count_pos_iff.mp hrest_pos
        rw [List.mem_flatMap] at hmem_fm
        rcases hmem_fm with ⟨q, hq, htq⟩
        have hpq : p ≠ q := fun heq => hndp.1 (heq ▸ hq)
        exact ⟨p, List.mem_cons_self, q, List.mem_cons_of_mem p hq, hpq, htp, htq⟩
  rcases h12 with ⟨p1, hp1, p2, hp2, hne, ht1, ht2⟩
  intro v hv
  have hv1 : v ∈ pentVerts p1 := (hasVerts_iff _ _).mp (addPents_hasVerts_addSimplex m p1 hp1) v hv
  have hv2 : v ∈ pentVerts p2 := (hasVerts_iff _ _).mp (addPents_hasVerts_addSimplex m p2 hp2) v hv
  -- If `v ∉ tetVerts t`, then `pentVerts p1` and `pentVerts p2` both equal `{v} ∪ tetVerts t`, so `p1 = p2`, contradiction!
  have hval1 : PentValid p1 := clusterPents_valid hc p1 (m.rem_add_perm.subset (List.mem_append_right _ hp1))
  have hval2 : PentValid p2 := clusterPents_valid hc p2 (m.rem_add_perm.subset (List.mem_append_right _ hp2))
  -- Prove: for valid `p1, p2`, if `t ∈ pentTets p1 ∧ t ∈ pentTets p2 ∧ v ∈ pentVerts p1 ∧ v ∈ pentVerts p2 ∧ v ∉ tetVerts t`, then `p1 = p2`!
  by_cases hvt : v ∈ tetVerts t
  · exact hvt
  · exfalso
    apply hne
    -- Every element of `pentVerts p1` is either `v` or in `tetVerts t` (since `t` omits only 1 vertex of `p1`, and `v ∉ tetVerts t` must be that omitted vertex!).
    have hp_verts_eq : ∀ u, u ∈ pentVerts p1 ↔ u ∈ pentVerts p2 := by
      have hchar : ∀ (p : Pent), PentValid p → t ∈ pentTets p → v ∈ pentVerts p → v ∉ tetVerts t →
          ∀ u, u ∈ pentVerts p ↔ u = v ∨ u ∈ tetVerts t := by
        intro p hvp htp hvpv hvnt u
        rcases p with ⟨a, b, c, d, e⟩
        dsimp only [PentValid] at hvp
        rcases hvp with ⟨h1, h2, h3, h4⟩
        unfold pentTets at htp
        simp only [List.mem_cons, List.not_mem_nil, or_false] at htp
        rcases htp with rfl | rfl | rfl | rfl | rfl <;>
          (simp only [pentVerts, tetVerts, List.mem_cons, List.not_mem_nil, or_false] at hvpv hvnt ⊢;
           constructor
           · intro hu; rcases hvpv with rfl|rfl|rfl|rfl|rfl <;> omega
           · intro hu; rcases hu with rfl | hu <;> rcases hvpv with rfl|rfl|rfl|rfl|rfl <;> omega)
      intro u
      rw [hchar p1 hval1 ht1 hv1 hvt u, hchar p2 hval2 ht2 hv2 hvt u]
    -- Two strictly sorted 5-tuples with identical vertex sets are identical!
    have hsorted_eq : ∀ (p q : Pent), PentValid p → PentValid q →
        (∀ u, u ∈ pentVerts p ↔ u ∈ pentVerts q) → p = q := by
      intro p q hp hq hiff
      have h1 : IsSorted LinOrd.le (pentVerts p) := by
        rcases p with ⟨a,b,c,d,e⟩; dsimp [PentValid] at hp
        exact ⟨by simp [LinOrd.le]; omega, by simp [LinOrd.le]; omega,
               by simp [LinOrd.le]; omega, by simp [LinOrd.le]; omega, trivial⟩
      have h2 : IsSorted LinOrd.le (pentVerts q) := by
        rcases q with ⟨a,b,c,d,e⟩; dsimp [PentValid] at hq
        exact ⟨by simp [LinOrd.le]; omega, by simp [LinOrd.le]; omega,
               by simp [LinOrd.le]; omega, by simp [LinOrd.le]; omega, trivial⟩
      have hn1 : (pentVerts p).Nodup := by
        rcases p with ⟨a,b,c,d,e⟩; dsimp [PentValid] at hp
        simp [pentVerts]; omega
      have hn2 : (pentVerts q).Nodup := by
        rcases q with ⟨a,b,c,d,e⟩; dsimp [PentValid] at hq
        simp [pentVerts]; omega
      have hperm : (pentVerts p).Perm (pentVerts q) := by
        apply List.perm_iff_count.mpr; intro u
        by_cases hu : u ∈ pentVerts p
        · have hu' := (hiff u).mp hu
          simp [List.Nodup.count hn1, List.Nodup.count hn2, hu, hu']
        · have hu' : u ∉ pentVerts q := fun h => hu ((hiff u).mpr h)
          simp [List.Nodup.count hn1, List.Nodup.count hn2, hu, hu']
      have heq := sorted_eq_of_perm _ _ h1 h2 hperm
      rcases p with ⟨a1,b1,c1,d1,e1⟩; rcases q with ⟨a2,b2,c2,d2,e2⟩
      simp [pentVerts] at heq
      rcases heq with ⟨rfl, rfl, rfl, rfl, rfl⟩; rfl
    exact hsorted_eq p1 p2 hval1 hval2 hp_verts_eq

/-! ### UNIVERSAL THEOREM 1: Closed 4-Pseudomanifold Preservation (Full PL-Manifold Legality) -/

theorem pachner_preserves_closed_pseudomanifold (K K' : Complex4D) (m : PachnerMove)
    (hM : IsClosed4Pseudomanifold K)
    (hStep : applyPachner K m = some K') :
    IsClosed4Pseudomanifold K' := by
  unfold applyPachner at hStep
  cases hleg : isLegalMove K m with
  | false => simp [hleg] at hStep
  | true =>
    simp only [hleg, ↓reduceIte, Option.some.injEq] at hStep
    subst hStep
    unfold isLegalMove at hleg
    simp only [Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true, Bool.not_eq_true',
               decide_eq_true_eq] at hleg
    rcases hleg with ⟨⟨⟨⟨hc_bool, _⟩, hrem_in⟩, _hstar⟩, htau_out⟩
    have hc : ClusterValid m.cluster := (checkClusterValid_iff m.cluster).mp hc_bool
    let Krest := K.filter (fun p => !m.remPents.contains p)
    have hrem_sub : ∀ p ∈ m.remPents, p ∈ K := fun p hp => List.contains_iff_mem.mp (hrem_in p hp)
    have hadd_disj : ∀ p ∈ m.addPents, p ∉ K := fun p hp hmem => by
      have h1 := addPents_hasVerts_addSimplex m p hp
      have h0 := htau_out p hmem
      rw [h1] at h0; cases h0
    have hK_perm : (Krest ++ m.remPents).Perm K :=
      filter_append_perm_of_subset K m.remPents hM.2.1 (m.rem_nodup hc) hrem_sub
    have hK'_perm : (sortPents (Krest ++ m.addPents)).Perm (Krest ++ m.addPents) :=
      sortPents_perm _
    refine ⟨sortBy_sorted _, ?_, ?_, ?_⟩
    · rw [hK'_perm.nodup_iff, List.nodup_append]
      refine ⟨hM.2.1.filter _, m.add_nodup hc, ?_⟩
      intro a ha b hb heq
      subst heq
      exact hadd_disj a hb (List.mem_filter.mp ha).1
    · intro p hp
      have hp' : p ∈ Krest ++ m.addPents := hK'_perm.subset hp
      rw [List.mem_append] at hp'
      rcases hp' with hr | ha
      · exact hM.2.2.1 p (List.mem_filter.mp hr).1
      · exact clusterPents_valid hc p (m.rem_add_perm.subset (List.mem_append_right _ ha))
    · intro t
      have hinc_K' : tetIncidence (sortPents (Krest ++ m.addPents)) t =
                     tetIncidence Krest t + tetIncidence m.addPents t := by
        rw [tetIncidence_perm hK'_perm t, tetIncidence_append]
      have hinc_K : tetIncidence K t = tetIncidence Krest t + tetIncidence m.remPents t := by
        rw [← tetIncidence_perm hK_perm t, tetIncidence_append]
      have hsum := m.tetIncidence_sum t
      have hcl := cluster6_tet_incidence hc t
      have hKt := hM.2.2.2 t
      rw [hinc_K']
      by_cases hadd2 : tetIncidence m.addPents t = 2
      · -- `t` is an interior tet of `add`, hence contains `τ = addSimplex`, so `tetIncidence K t = 0`!
        have ht_zero : tetIncidence K t = 0 := by
          cases hpos : tetIncidence K t with
          | zero => rfl
          | succ n =>
            exfalso
            have hmem : t ∈ K.flatMap pentTets := List.count_pos_iff.mp (by unfold tetIncidence at hpos; omega)
            rw [List.mem_flatMap] at hmem
            rcases hmem with ⟨p, hpK, htp⟩
            have hhas : hasVerts m.addSimplex p = true :=
              (hasVerts_iff _ _).mpr (fun v hv =>
                tetVerts_subset_pentVerts htp v (interior_tet_contains_addSimplex m hc t hadd2 v hv))
            have hno := htau_out p hpK
            rw [hhas] at hno; cases hno
        omega
      · omega

/-! ### UNIVERSAL THEOREM 2: Exact Microscopic Bi-Unitarity (Full PL-Manifold Legality!) -/

theorem pachner_biunitary (K K' : Complex4D) (m : PachnerMove)
    (hM : IsClosed4Pseudomanifold K)
    (hStep : applyPachner K m = some K') :
    applyPachner K' m.dual = some K := by
  unfold applyPachner at hStep
  cases hleg : isLegalMove K m with
  | false => simp [hleg] at hStep
  | true =>
    simp only [hleg, ↓reduceIte, Option.some.injEq] at hStep
    subst hStep
    unfold isLegalMove at hleg
    simp only [Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true, Bool.not_eq_true',
               decide_eq_true_eq] at hleg
    rcases hleg with ⟨⟨⟨⟨hc_bool, hlen_rem⟩, hrem_in⟩, hstar⟩, htau_out⟩
    have hc : ClusterValid m.cluster := (checkClusterValid_iff m.cluster).mp hc_bool
    let Krest := K.filter (fun p => !m.remPents.contains p)
    let K' := sortPents (Krest ++ m.addPents)
    have hrem_sub : ∀ p ∈ m.remPents, p ∈ K := fun p hp => List.contains_iff_mem.mp (hrem_in p hp)
    have hadd_disj : ∀ p ∈ m.addPents, p ∉ K := fun p hp hmem => by
      have h1 := addPents_hasVerts_addSimplex m p hp
      have h0 := htau_out p hmem
      rw [h1] at h0; cases h0
    have hK_perm : (Krest ++ m.remPents).Perm K :=
      filter_append_perm_of_subset K m.remPents hM.2.1 (m.rem_nodup hc) hrem_sub
    have hK'_perm : K'.Perm (Krest ++ m.addPents) := sortPents_perm _
    have hdual_leg : isLegalMove K' m.dual = true := by
      unfold isLegalMove
      rw [m.dual_remPents, m.dual_remSimplex, m.dual_addSimplex]
      have hcluster_eq : m.dual.cluster = m.cluster := rfl
      rw [hcluster_eq]
      simp only [Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true, Bool.not_eq_true',
                 decide_eq_true_eq]
      refine ⟨⟨⟨⟨hc_bool, ?_⟩, ?_⟩, ?_⟩, ?_⟩
      · have hsum_len : m.remPents.length + m.addPents.length = 6 := by
          rw [← List.length_append, m.rem_add_perm.length_eq]; rfl
        omega
      · intro p hp
        exact List.contains_iff_mem.mpr (hK'_perm.symm.subset (List.mem_append_right _ hp))
      · -- `star_{K'}(τ) ⊆ addPents`: any `p ∈ Krest` has `hasVerts τ p = false`!
        intro p hpK'
        have hmem := hK'_perm.subset hpK'
        rw [List.mem_append] at hmem
        rcases hmem with hkr | hadd
        · exact Or.inl (htau_out p (List.mem_filter.mp hkr).1)
        · exact Or.inr (List.contains_iff_mem.mpr hadd)
      · -- `σ ∉ faces(K')`: neither `Krest` nor `addPents` contains `σ = remSimplex`!
        intro p hpK'
        have hmem := hK'_perm.subset hpK'
        rw [List.mem_append] at hmem
        rcases hmem with hkr | hadd
        · have hpK := (List.mem_filter.mp hkr).1
          have hpNotRem := (List.mem_filter.mp hkr).2
          simp only [Bool.not_eq_true'] at hpNotRem
          rcases hstar p hpK with hno | hyes
          · exact hno
          · rw [hpNotRem] at hyes; cases hyes
        · exact addPents_not_hasVerts_remSimplex m hc p hadd
    change applyPachner K' m.dual = some K
    unfold applyPachner
    simp only [hdual_leg, ↓reduceIte, Option.some.injEq]
    rw [m.dual_remPents, m.dual_addPents]
    have hKrest_disj_add : ∀ p ∈ Krest, p ∉ m.addPents :=
      fun p hp ha => hadd_disj p ha (List.mem_filter.mp hp).1
    have hflt_perm : (K'.filter (fun p => !m.addPents.contains p)).Perm Krest := by
      have hp1 : (K'.filter (fun p => !m.addPents.contains p)).Perm
                 ((Krest ++ m.addPents).filter (fun p => !m.addPents.contains p)) :=
        hK'_perm.filter _
      rw [List.filter_append, filter_disjoint_eq Krest m.addPents hKrest_disj_add,
          filter_self_eq_nil m.addPents m.addPents (fun _ h => h), List.append_nil] at hp1
      exact hp1
    have hfinal_perm : (K'.filter (fun p => !m.addPents.contains p) ++ m.remPents).Perm K :=
      (hflt_perm.append_right m.remPents).trans hK_perm
    exact (sortPents_eq_of_perm hfinal_perm).trans (sortPents_id_of_sorted hM.1)

/-! ### UNIVERSAL THEOREM 3: Exact Coupled `fVector`, `χ₄`, and Dehn–Sommerville Preservation! -/

/-- Generic `Nodup` symmetric-difference cardinality law:
    if `A ∩ R = ∅`, `B ∩ S = ∅`, and `A ∪ R = B ∪ S` as sets (all `Nodup`),
    then `A.length + R.length = B.length + S.length`. -/
theorem nodup_symdiff_length {α : Type} [DecidableEq α]
    (A B R S : List α)
    (hnA : A.Nodup) (hnB : B.Nodup) (hnR : R.Nodup) (hnS : S.Nodup)
    (hdAR : ∀ x ∈ A, x ∉ R) (hdBS : ∀ x ∈ B, x ∉ S)
    (heq : ∀ x, (x ∈ A ∨ x ∈ R) ↔ (x ∈ B ∨ x ∈ S)) :
    A.length + R.length = B.length + S.length := by
  have h1 : (A ++ R).Nodup := List.nodup_append.mpr ⟨hnA, hnR, fun a ha r hr h => hdAR a ha (h ▸ hr)⟩
  have h2 : (B ++ S).Nodup := List.nodup_append.mpr ⟨hnB, hnS, fun b hb s hs h => hdBS b hb (h ▸ hs)⟩
  have hperm : (A ++ R).Perm (B ++ S) := by
    apply List.perm_iff_count.mpr
    intro x
    have hm : x ∈ A ++ R ↔ x ∈ B ++ S := by
      rw [List.mem_append, List.mem_append]; exact heq x
    by_cases hx : x ∈ A ++ R
    · have hx' := hm.mp hx
      simp [List.Nodup.count h1, List.Nodup.count h2, hx, hx']
    · have hx' : x ∉ B ++ S := fun h => hx (hm.mpr h)
      simp [List.Nodup.count h1, List.Nodup.count h2, hx, hx']
  have hlen := hperm.length_eq
  rw [List.length_append, List.length_append] at hlen
  exact hlen

-- Canonical `Δ⁵` index-face lists on `{0, 1, 2, 3, 4, 5}` (sizes 6, 15, 20, 15):
def idxVerts6 : List Nat := [0, 1, 2, 3, 4, 5]
def idxEdges15 : List Edge :=
  [(0,1),(0,2),(0,3),(0,4),(0,5),(1,2),(1,3),(1,4),(1,5),(2,3),(2,4),(2,5),(3,4),(3,5),(4,5)]
def idxTris20 : List Tri :=
  [(0,1,2),(0,1,3),(0,1,4),(0,1,5),(0,2,3),(0,2,4),(0,2,5),(0,3,4),(0,3,5),(0,4,5),
   (1,2,3),(1,2,4),(1,2,5),(1,3,4),(1,3,5),(1,4,5),(2,3,4),(2,3,5),(2,4,5),(3,4,5)]
def idxTets15 : List Tet := clusterTets15 (0, 1, 2, 3, 4, 5)

def evalEdge (c : Cluster6) (e : Edge) : Edge := (evalIdx c e.1, evalIdx c e.2)
def evalTri (c : Cluster6) (t : Tri) : Tri := (evalIdx c t.1, evalIdx c t.2.1, evalIdx c t.2.2)
def evalTet (c : Cluster6) (t : Tet) : Tet :=
  (evalIdx c t.1, evalIdx c t.2.1, evalIdx c t.2.2.1, evalIdx c t.2.2.2)

def subListBool (sub sup : List Nat) : Bool := sub.all (fun v => sup.contains v)

def remOnlyIdx {α : Type} (all : List α) (verts : α → List Nat) (b0 b1 b2 b3 b4 b5 : Bool) : List α :=
  let rs := remSimplexIdx b0 b1 b2 b3 b4 b5
  all.filter (fun x => subListBool rs (verts x))

def addOnlyIdx {α : Type} (all : List α) (verts : α → List Nat) (b0 b1 b2 b3 b4 b5 : Bool) : List α :=
  let as := addSimplexIdx b0 b1 b2 b3 b4 b5
  all.filter (fun x => subListBool as (verts x))

def idxRemPents (b0 b1 b2 b3 b4 b5 : Bool) : List Pent :=
  (PachnerMove.mk (0, 1, 2, 3, 4, 5) b0 b1 b2 b3 b4 b5).remPents

def idxAddPents (b0 b1 b2 b3 b4 b5 : Bool) : List Pent :=
  (PachnerMove.mk (0, 1, 2, 3, 4, 5) b0 b1 b2 b3 b4 b5).addPents

/-- Finite combinatorial identity on `Δ⁵` checked across all 64 bitmasks by pure kernel `decide`:
    For every dimension `d ∈ {0, 1, 2, 3}` and any valid bistellar mask (`1 ≤ k ≤ 5`):
    1. A `d`-face of `Δ⁵` contains `σ` iff it lies in `rem` and NOT in `add`.
    2. A `d`-face of `Δ⁵` contains `τ` iff it lies in `add` and NOT in `rem`.
    3. The face-count differences `(addOnly_d.length - remOnly_d.length)` satisfy:
       - `Δχ₄ = 0`
       - `2 * ΔN3 = 5 * ΔN4`
       - `ΔN2 = 2 * ΔN0 + 2 * ΔN4`. -/
def checkMaskFaceLaws (b0 b1 b2 b3 b4 b5 : Bool) : Bool :=
  let rp := idxRemPents b0 b1 b2 b3 b4 b5
  let ap := idxAddPents b0 b1 b2 b3 b4 b5
  if !(1 ≤ rp.length && rp.length ≤ 5) then true
  else
    let rs := remSimplexIdx b0 b1 b2 b3 b4 b5
    let as_ := addSimplexIdx b0 b1 b2 b3 b4 b5
    let checkDim {α : Type} [BEq α] (all : List α) (pf : Pent → List α) (fv : α → List Nat) : Bool :=
      let rf := rp.flatMap pf
      let af := ap.flatMap pf
      all.all (fun x =>
        (subListBool rs (fv x) == (rf.contains x && !af.contains x)) &&
        (subListBool as_ (fv x) == (af.contains x && !rf.contains x)))
    let ok0 := checkDim idxVerts6 pentVerts (fun v => [v])
    let ok1 := checkDim idxEdges15 pentEdges edgeVerts
    let ok2 := checkDim idxTris20 pentTris triVerts
    let ok3 := checkDim idxTets15 pentTets tetVerts
    let r0 : Int := (remOnlyIdx idxVerts6 (fun v => [v]) b0 b1 b2 b3 b4 b5).length
    let a0 : Int := (addOnlyIdx idxVerts6 (fun v => [v]) b0 b1 b2 b3 b4 b5).length
    let r1 : Int := (remOnlyIdx idxEdges15 edgeVerts b0 b1 b2 b3 b4 b5).length
    let a1 : Int := (addOnlyIdx idxEdges15 edgeVerts b0 b1 b2 b3 b4 b5).length
    let r2 : Int := (remOnlyIdx idxTris20 triVerts b0 b1 b2 b3 b4 b5).length
    let a2 : Int := (addOnlyIdx idxTris20 triVerts b0 b1 b2 b3 b4 b5).length
    let r3 : Int := (remOnlyIdx idxTets15 tetVerts b0 b1 b2 b3 b4 b5).length
    let a3 : Int := (addOnlyIdx idxTets15 tetVerts b0 b1 b2 b3 b4 b5).length
    let r4 : Int := rp.length
    let a4 : Int := ap.length
    let d0 := a0 - r0
    let d1 := a1 - r1
    let d2 := a2 - r2
    let d3 := a3 - r3
    let d4 := a4 - r4
    ok0 && ok1 && ok2 && ok3 &&
    (d0 - d1 + d2 - d3 + d4 == 0) &&
    (2 * d3 == 5 * d4) &&
    (d2 == 2 * d0 + 2 * d4)

theorem all_masks_satisfy_face_laws (b0 b1 b2 b3 b4 b5 : Bool) :
    checkMaskFaceLaws b0 b1 b2 b3 b4 b5 = true := by
  cases b0 <;> cases b1 <;> cases b2 <;> cases b3 <;> cases b4 <;> cases b5 <;> decide

theorem nodup_map_inj {α β : Type} {f : α → β} {dom : List α}
    (hinj : ∀ x ∈ dom, ∀ y ∈ dom, f x = f y → x = y) :
    ∀ xs : List α, xs.Nodup → (∀ x ∈ xs, x ∈ dom) → (xs.map f).Nodup
  | [], _, _ => List.nodup_nil
  | x :: xs, hnd, hsub => by
    rw [List.nodup_cons] at hnd
    rw [List.map_cons, List.nodup_cons]
    refine ⟨?_, nodup_map_inj hinj xs hnd.2 (fun y hy => hsub y (List.mem_cons_of_mem x hy))⟩
    intro hm
    rw [List.mem_map] at hm
    rcases hm with ⟨y, hy, hfy⟩
    have heq := hinj y (hsub y (List.mem_cons_of_mem x hy)) x (hsub x List.mem_cons_self) hfy
    subst heq
    exact hnd.1 hy

/-- Generic dimension-`d` face-count transfer theorem across ANY PL-legal 4D Pachner move:
    links `foldUnique (K'.flatMap pf)` directly to `foldUnique (K.flatMap pf)` via `remOnlyIdx` / `addOnlyIdx`. -/
theorem pachner_face_count_transfer {α : Type} [DecidableEq α] [LinOrd α]
    (K K' : Complex4D) (m : PachnerMove)
    (hM : IsClosed4Pseudomanifold K)
    (hStep : applyPachner K m = some K')
    (pf : Pent → List α)
    (fv : α → List Nat)
    (allIdx : List α)
    (eval : Cluster6 → α → α)
    (hAllNd : allIdx.Nodup)
    (hEvalInj : ∀ c, ClusterValid c → ∀ x ∈ allIdx, ∀ y ∈ allIdx, eval c x = eval c y → x = y)
    (hEvalPent : ∀ c, ∀ p ∈ clusterPents (0, 1, 2, 3, 4, 5),
      ∀ q, q = (evalIdx c p.1, evalIdx c p.2.1, evalIdx c p.2.2.1, evalIdx c p.2.2.2.1, evalIdx c p.2.2.2.2) →
      pf q = (pf p).map (eval c))
    (hAllCov : ∀ p ∈ clusterPents (0, 1, 2, 3, 4, 5), ∀ x ∈ pf p, x ∈ allIdx)
    (hFvSub : ∀ p x, x ∈ pf p → ∀ v ∈ fv x, v ∈ pentVerts p)
    (hFvEval : ∀ c x, fv (eval c x) = (fv x).map (evalIdx c))
    (hMaskLaw : ∀ x ∈ allIdx,
      (subListBool (remSimplexIdx m.m0 m.m1 m.m2 m.m3 m.m4 m.m5) (fv x) = true ↔
        x ∈ (idxRemPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).flatMap pf ∧
        x ∉ (idxAddPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).flatMap pf) ∧
      (subListBool (addSimplexIdx m.m0 m.m1 m.m2 m.m3 m.m4 m.m5) (fv x) = true ↔
        x ∈ (idxAddPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).flatMap pf ∧
        x ∉ (idxRemPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).flatMap pf)) :
    (foldUnique (K'.flatMap pf)).length +
      (remOnlyIdx allIdx fv m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).length =
    (foldUnique (K.flatMap pf)).length +
      (addOnlyIdx allIdx fv m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).length := by
  unfold applyPachner at hStep
  cases hleg : isLegalMove K m with
  | false => simp [hleg] at hStep
  | true =>
    simp only [hleg, ↓reduceIte, Option.some.injEq] at hStep
    subst hStep
    unfold isLegalMove at hleg
    simp only [Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true, Bool.not_eq_true',
               decide_eq_true_eq] at hleg
    rcases hleg with ⟨⟨⟨⟨hc_bool, _⟩, hrem_in⟩, hstar⟩, htau_out⟩
    have hc : ClusterValid m.cluster := (checkClusterValid_iff m.cluster).mp hc_bool
    let Krest := K.filter (fun p => !m.remPents.contains p)
    let K' := sortPents (Krest ++ m.addPents)
    have hrem_sub : ∀ p ∈ m.remPents, p ∈ K := fun p hp => List.contains_iff_mem.mp (hrem_in p hp)
    have hK_perm : (Krest ++ m.remPents).Perm K :=
      filter_append_perm_of_subset K m.remPents hM.2.1 (m.rem_nodup hc) hrem_sub
    have hK'_perm : K'.Perm (Krest ++ m.addPents) := sortPents_perm _
    let evalP : Pent → Pent := fun p =>
      (evalIdx m.cluster p.1, evalIdx m.cluster p.2.1, evalIdx m.cluster p.2.2.1,
       evalIdx m.cluster p.2.2.2.1, evalIdx m.cluster p.2.2.2.2)
    have hrem_eq : m.remPents = (idxRemPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).map evalP := by
      rcases m with ⟨⟨a0,a1,a2,a3,a4,a5⟩, b0, b1, b2, b3, b4, b5⟩
      unfold PachnerMove.remPents idxRemPents PachnerMove.maskList clusterPents evalP evalIdx
      cases b0 <;> cases b1 <;> cases b2 <;> cases b3 <;> cases b4 <;> cases b5 <;> rfl
    have hadd_eq : m.addPents = (idxAddPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).map evalP := by
      rcases m with ⟨⟨a0,a1,a2,a3,a4,a5⟩, b0, b1, b2, b3, b4, b5⟩
      unfold PachnerMove.addPents idxAddPents PachnerMove.maskList clusterPents evalP evalIdx
      cases b0 <;> cases b1 <;> cases b2 <;> cases b3 <;> cases b4 <;> cases b5 <;> rfl
    have hfm_rem : m.remPents.flatMap pf =
        ((idxRemPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).flatMap pf).map (eval m.cluster) := by
      rw [hrem_eq, List.flatMap_map, List.map_flatMap]
      have hsub : ∀ p ∈ idxRemPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5, p ∈ clusterPents (0,1,2,3,4,5) := by
        intro p hp
        exact (PachnerMove.rem_add_perm (PachnerMove.mk (0,1,2,3,4,5) m.m0 m.m1 m.m2 m.m3 m.m4 m.m5)).subset
          (List.mem_append_left _ hp)
      clear hrem_eq hadd_eq
      generalize idxRemPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5 = L at hsub ⊢
      induction L with
      | nil => rfl
      | cons p ps ih =>
        simp only [List.flatMap_cons]
        rw [hEvalPent m.cluster p (hsub p List.mem_cons_self) (evalP p) rfl,
            ih (fun q hq => hsub q (List.mem_cons_of_mem p hq))]
    have hfm_add : m.addPents.flatMap pf =
        ((idxAddPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).flatMap pf).map (eval m.cluster) := by
      rw [hadd_eq, List.flatMap_map, List.map_flatMap]
      have hsub : ∀ p ∈ idxAddPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5, p ∈ clusterPents (0,1,2,3,4,5) := by
        intro p hp
        exact (PachnerMove.rem_add_perm (PachnerMove.mk (0,1,2,3,4,5) m.m0 m.m1 m.m2 m.m3 m.m4 m.m5)).subset
          (List.mem_append_right _ hp)
      clear hrem_eq hadd_eq hfm_rem
      generalize idxAddPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5 = L at hsub ⊢
      induction L with
      | nil => rfl
      | cons p ps ih =>
        simp only [List.flatMap_cons]
        rw [hEvalPent m.cluster p (hsub p List.mem_cons_self) (evalP p) rfl,
            ih (fun q hq => hsub q (List.mem_cons_of_mem p hq))]
    let Ridx := remOnlyIdx allIdx fv m.m0 m.m1 m.m2 m.m3 m.m4 m.m5
    let Sidx := addOnlyIdx allIdx fv m.m0 m.m1 m.m2 m.m3 m.m4 m.m5
    let R := Ridx.map (eval m.cluster)
    let S := Sidx.map (eval m.cluster)
    have hR_nd : R.Nodup :=
      nodup_map_inj (hEvalInj m.cluster hc) Ridx (hAllNd.filter _) (fun x hx => (List.mem_filter.mp hx).1)
    have hS_nd : S.Nodup :=
      nodup_map_inj (hEvalInj m.cluster hc) Sidx (hAllNd.filter _) (fun x hx => (List.mem_filter.mp hx).1)
    have hlen_R : R.length = Ridx.length := List.length_map _
    have hlen_S : S.length = Sidx.length := List.length_map _
    have hmem_K : ∀ y, y ∈ foldUnique (K.flatMap pf) ↔
        y ∈ Krest.flatMap pf ∨ y ∈ m.remPents.flatMap pf := by
      intro y
      rw [mem_foldUnique, List.mem_flatMap]
      constructor
      · rintro ⟨p, hpK, hy⟩
        have hpm := hK_perm.symm.subset hpK
        rw [List.mem_append] at hpm
        rcases hpm with h1 | h2
        · exact Or.inl (List.mem_flatMap.mpr ⟨p, h1, hy⟩)
        · exact Or.inr (List.mem_flatMap.mpr ⟨p, h2, hy⟩)
      · intro h
        rcases h with h1 | h2
        · rcases List.mem_flatMap.mp h1 with ⟨p, hp, hy⟩
          exact ⟨p, hK_perm.subset (List.mem_append_left _ hp), hy⟩
        · rcases List.mem_flatMap.mp h2 with ⟨p, hp, hy⟩
          exact ⟨p, hK_perm.subset (List.mem_append_right _ hp), hy⟩
    have hmem_K' : ∀ y, y ∈ foldUnique (K'.flatMap pf) ↔
        y ∈ Krest.flatMap pf ∨ y ∈ m.addPents.flatMap pf := by
      intro y
      rw [mem_foldUnique, List.mem_flatMap]
      constructor
      · rintro ⟨p, hpK', hy⟩
        have hpm := hK'_perm.subset hpK'
        rw [List.mem_append] at hpm
        rcases hpm with h1 | h2
        · exact Or.inl (List.mem_flatMap.mpr ⟨p, h1, hy⟩)
        · exact Or.inr (List.mem_flatMap.mpr ⟨p, h2, hy⟩)
      · intro h
        rcases h with h1 | h2
        · rcases List.mem_flatMap.mp h1 with ⟨p, hp, hy⟩
          exact ⟨p, hK'_perm.symm.subset (List.mem_append_left _ hp), hy⟩
        · rcases List.mem_flatMap.mp h2 with ⟨p, hp, hy⟩
          exact ⟨p, hK'_perm.symm.subset (List.mem_append_right _ hp), hy⟩
    -- Helper: if `subListBool sub (fv x) = true` and `eval m.cluster x ∈ pf p`, then `hasVerts (sub.map (evalIdx m.cluster)) p = true`!
    have hsub_to_hasVerts : ∀ (sub : List Nat) (x : α) (p : Pent),
        subListBool sub (fv x) = true → eval m.cluster x ∈ pf p →
        hasVerts (sub.map (evalIdx m.cluster)) p = true := by
      intro sub x p hsb hx_pf
      rw [hasVerts_iff]
      intro v hv
      rw [List.mem_map] at hv
      rcases hv with ⟨i, hi, rfl⟩
      unfold subListBool at hsb
      simp only [List.all_eq_true] at hsb
      have hi_fv : i ∈ fv x := List.contains_iff_mem.mp (hsb i hi)
      have hv_fve : evalIdx m.cluster i ∈ fv (eval m.cluster x) := by
        rw [hFvEval]; exact List.mem_map_of_mem hi_fv
      exact hFvSub p (eval m.cluster x) hx_pf (evalIdx m.cluster i) hv_fve
    have hdK'R : ∀ y ∈ foldUnique (K'.flatMap pf), y ∉ R := by
      intro y hyK' hyR
      rw [List.mem_map] at hyR
      rcases hyR with ⟨x, hxR, rfl⟩
      have hxAll : x ∈ allIdx := (List.mem_filter.mp hxR).1
      have hxSub : subListBool (remSimplexIdx m.m0 m.m1 m.m2 m.m3 m.m4 m.m5) (fv x) = true :=
        (List.mem_filter.mp hxR).2
      have hnotAdd : x ∉ (idxAddPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).flatMap pf :=
        ((hMaskLaw x hxAll).1.mp hxSub).2
      rw [hmem_K'] at hyK'
      rcases hyK' with hkr | hadd
      · rcases List.mem_flatMap.mp hkr with ⟨p, hpKr, hxp⟩
        have hpK := (List.mem_filter.mp hpKr).1
        have hpNotRem := (List.mem_filter.mp hpKr).2
        simp only [Bool.not_eq_true'] at hpNotRem
        have hhas : hasVerts m.remSimplex p = true := hsub_to_hasVerts _ x p hxSub hxp
        rcases hstar p hpK with hno | hyes
        · rw [hhas] at hno; cases hno
        · rw [hpNotRem] at hyes; cases hyes
      · rw [hfm_add, List.mem_map] at hadd
        rcases hadd with ⟨x', hx', heq⟩
        have hx'All : x' ∈ allIdx := by
          rcases List.mem_flatMap.mp hx' with ⟨p, hp, hxp⟩
          exact hAllCov p ((PachnerMove.rem_add_perm (PachnerMove.mk (0,1,2,3,4,5) m.m0 m.m1 m.m2 m.m3 m.m4 m.m5)).subset (List.mem_append_right _ hp)) x' hxp
        have hxx' := hEvalInj m.cluster hc x' hx'All x hxAll heq
        subst hxx'
        exact hnotAdd hx'
    have hdKS : ∀ y ∈ foldUnique (K.flatMap pf), y ∉ S := by
      intro y hyK hyS
      rw [List.mem_map] at hyS
      rcases hyS with ⟨x, hxS, rfl⟩
      have hxSub : subListBool (addSimplexIdx m.m0 m.m1 m.m2 m.m3 m.m4 m.m5) (fv x) = true :=
        (List.mem_filter.mp hxS).2
      rw [mem_foldUnique, List.mem_flatMap] at hyK
      rcases hyK with ⟨p, hpK, hxp⟩
      have hhas : hasVerts m.addSimplex p = true := hsub_to_hasVerts _ x p hxSub hxp
      have hno := htau_out p hpK
      rw [hhas] at hno; cases hno
    have hset_eq : ∀ y, (y ∈ foldUnique (K'.flatMap pf) ∨ y ∈ R) ↔
                        (y ∈ foldUnique (K.flatMap pf) ∨ y ∈ S) := by
      intro y
      rw [hmem_K', hmem_K]
      constructor
      · intro h
        rcases h with (hkr | hadd) | hR
        · exact Or.inl (Or.inl hkr)
        · rw [hfm_add, List.mem_map] at hadd
          rcases hadd with ⟨x, hxAdd, rfl⟩
          have hxAll : x ∈ allIdx := by
            rcases List.mem_flatMap.mp hxAdd with ⟨p, hp, hxp⟩
            exact hAllCov p ((PachnerMove.rem_add_perm (PachnerMove.mk (0,1,2,3,4,5) m.m0 m.m1 m.m2 m.m3 m.m4 m.m5)).subset (List.mem_append_right _ hp)) x hxp
          by_cases hxRem : x ∈ (idxRemPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).flatMap pf
          · exact Or.inl (Or.inr (by rw [hfm_rem]; exact List.mem_map_of_mem hxRem))
          · have hsub := (hMaskLaw x hxAll).2.mpr ⟨hxAdd, hxRem⟩
            exact Or.inr (List.mem_map_of_mem (List.mem_filter.mpr ⟨hxAll, hsub⟩))
        · rw [List.mem_map] at hR
          rcases hR with ⟨x, hxR, rfl⟩
          have hxAll := (List.mem_filter.mp hxR).1
          have hxSub := (List.mem_filter.mp hxR).2
          have hxRem := ((hMaskLaw x hxAll).1.mp hxSub).1
          exact Or.inl (Or.inr (by rw [hfm_rem]; exact List.mem_map_of_mem hxRem))
      · intro h
        rcases h with (hkr | hrem) | hS
        · exact Or.inl (Or.inl hkr)
        · rw [hfm_rem, List.mem_map] at hrem
          rcases hrem with ⟨x, hxRem, rfl⟩
          have hxAll : x ∈ allIdx := by
            rcases List.mem_flatMap.mp hxRem with ⟨p, hp, hxp⟩
            exact hAllCov p ((PachnerMove.rem_add_perm (PachnerMove.mk (0,1,2,3,4,5) m.m0 m.m1 m.m2 m.m3 m.m4 m.m5)).subset (List.mem_append_left _ hp)) x hxp
          by_cases hxAdd : x ∈ (idxAddPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).flatMap pf
          · exact Or.inl (Or.inr (by rw [hfm_add]; exact List.mem_map_of_mem hxAdd))
          · have hsub := (hMaskLaw x hxAll).1.mpr ⟨hxRem, hxAdd⟩
            exact Or.inr (List.mem_map_of_mem (List.mem_filter.mpr ⟨hxAll, hsub⟩))
        · rw [List.mem_map] at hS
          rcases hS with ⟨x, hxS, rfl⟩
          have hxAll := (List.mem_filter.mp hxS).1
          have hxSub := (List.mem_filter.mp hxS).2
          have hxAdd := ((hMaskLaw x hxAll).2.mp hxSub).1
          exact Or.inl (Or.inr (by rw [hfm_add]; exact List.mem_map_of_mem hxAdd))
    have hlen := nodup_symdiff_length (foldUnique (K'.flatMap pf)) (foldUnique (K.flatMap pf)) R S
      (foldUnique_nodup _) (foldUnique_nodup _) hR_nd hS_nd hdK'R hdKS hset_eq
    rw [hlen_R, hlen_S] at hlen
    exact hlen

/-- UNIVERSAL COUPLED THEOREM 3:
    For EVERY closed 4-pseudomanifold `K` and EVERY PL-legal 4D Pachner move `m`
    (all 5 types: `(1,5), (2,4), (3,3), (4,2), (5,1)`) yielding `K'`:
      1. `chi4 K' = chi4 K` (exact Euler characteristic invariance on concrete `fVector`!)
      2. `dsTet K'` (`2 * N3(K') = 5 * N4(K')`)
      3. `dsTri K → dsTri K'` (`N2 + 4 = 2*N0 + 2*N4` preserved directly on concrete `fVector`!) -/
theorem pachner_preserves_chi4_and_ds (K K' : Complex4D) (m : PachnerMove)
    (hM : IsClosed4Pseudomanifold K)
    (hStep : applyPachner K m = some K') :
    chi4 K' = chi4 K ∧ dsTet K' ∧ (dsTri K → dsTri K') := by
  have hM' := pachner_preserves_closed_pseudomanifold K K' m hM hStep
  have hdsTet' : dsTet K' := closed4_double_counting K' hM'
  -- Extract the validity & `N4` relation from `hStep`
  have hleg_full : isLegalMove K m = true ∧
      K'.length + (idxRemPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).length =
      K.length + (idxAddPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).length := by
    unfold applyPachner at hStep
    cases hleg : isLegalMove K m with
    | false => simp [hleg] at hStep
    | true =>
      simp only [hleg, ↓reduceIte, Option.some.injEq] at hStep
      subst hStep
      have hc_bool : checkClusterValid m.cluster = true := by
        unfold isLegalMove at hleg; simp only [Bool.and_eq_true] at hleg; exact hleg.1.1.1.1
      have hrem_in : ∀ p ∈ m.remPents, p ∈ K := by
        unfold isLegalMove at hleg; simp only [Bool.and_eq_true, List.all_eq_true] at hleg
        exact fun p hp => List.contains_iff_mem.mp (hleg.1.1.2 p hp)
      have hc := (checkClusterValid_iff m.cluster).mp hc_bool
      let Krest := K.filter (fun p => !m.remPents.contains p)
      have hKp := filter_append_perm_of_subset K m.remPents hM.2.1 (m.rem_nodup hc) hrem_in
      have hK'p : (sortPents (Krest ++ m.addPents)).Perm (Krest ++ m.addPents) :=
        sortPents_perm (Krest ++ m.addPents)
      have hl1 := hKp.length_eq
      have hl2 := hK'p.length_eq
      rw [List.length_append] at hl1 hl2
      dsimp only [Krest] at hl1 hl2
      have hrlen : m.remPents.length = (idxRemPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).length := by
        rcases m with ⟨c, b0, b1, b2, b3, b4, b5⟩
        unfold PachnerMove.remPents idxRemPents PachnerMove.maskList clusterPents
        cases b0 <;> cases b1 <;> cases b2 <;> cases b3 <;> cases b4 <;> cases b5 <;> rfl
      have halen : m.addPents.length = (idxAddPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).length := by
        rcases m with ⟨c, b0, b1, b2, b3, b4, b5⟩
        unfold PachnerMove.addPents idxAddPents PachnerMove.maskList clusterPents
        cases b0 <;> cases b1 <;> cases b2 <;> cases b3 <;> cases b4 <;> cases b5 <;> rfl
      exact ⟨rfl, by omega⟩
  have hlen_bounds : 1 ≤ (idxRemPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).length ∧
                     (idxRemPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).length ≤ 5 := by
    have hleg := hleg_full.1
    unfold isLegalMove at hleg
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hleg
    have hrlen : m.remPents.length = (idxRemPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).length := by
      rcases m with ⟨c, b0, b1, b2, b3, b4, b5⟩
      unfold PachnerMove.remPents idxRemPents PachnerMove.maskList clusterPents
      cases b0 <;> cases b1 <;> cases b2 <;> cases b3 <;> cases b4 <;> cases b5 <;> rfl
    omega
  -- Unpack the kernel-decided `checkMaskFaceLaws` for `(m.m0 .. m.m5)`
  have hlaw := all_masks_satisfy_face_laws m.m0 m.m1 m.m2 m.m3 m.m4 m.m5
  unfold checkMaskFaceLaws at hlaw
  have hguard : (!(1 ≤ (idxRemPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).length &&
                   (idxRemPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).length ≤ 5)) = false := by
    simp [hlen_bounds.1, hlen_bounds.2]
  simp only [hguard, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, List.all_eq_true,
             beq_iff_eq] at hlaw
  rcases hlaw with ⟨⟨⟨⟨⟨⟨hok0, hok1⟩, hok2⟩, hok3⟩, hdchi⟩, _hddst⟩, hddstri⟩
  -- Helper to convert boolean iff from `checkDim` into Prop iff
  have toPropIff : ∀ {α : Type} [DecidableEq α] (all : List α) (pf : Pent → List α) (fv : α → List Nat),
      (∀ x ∈ all,
        (subListBool (remSimplexIdx m.m0 m.m1 m.m2 m.m3 m.m4 m.m5) (fv x) =
          (((idxRemPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).flatMap pf).contains x &&
           !((idxAddPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).flatMap pf).contains x)) ∧
        (subListBool (addSimplexIdx m.m0 m.m1 m.m2 m.m3 m.m4 m.m5) (fv x) =
          (((idxAddPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).flatMap pf).contains x &&
           !((idxRemPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).flatMap pf).contains x))) →
      ∀ x ∈ all,
        (subListBool (remSimplexIdx m.m0 m.m1 m.m2 m.m3 m.m4 m.m5) (fv x) = true ↔
          x ∈ (idxRemPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).flatMap pf ∧
          x ∉ (idxAddPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).flatMap pf) ∧
        (subListBool (addSimplexIdx m.m0 m.m1 m.m2 m.m3 m.m4 m.m5) (fv x) = true ↔
          x ∈ (idxAddPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).flatMap pf ∧
          x ∉ (idxRemPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).flatMap pf) := by
    intro α _ all pf fv h x hx
    have ⟨h1, h2⟩ := h x hx
    rw [h1, h2]
    simp only [Bool.and_eq_true, Bool.not_eq_true', List.contains_iff_mem]
    constructor
    · constructor
      · rintro ⟨ha, hb⟩
        exact ⟨ha, fun hm => by
          have ht := List.contains_iff_mem.mpr hm
          rw [hb] at ht; cases ht⟩
      · rintro ⟨ha, hb⟩
        exact ⟨ha, by
          cases hc : ((idxAddPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).flatMap pf).contains x with
          | false => rfl
          | true => exact absurd (List.contains_iff_mem.mp hc) hb⟩
    · constructor
      · rintro ⟨ha, hb⟩
        exact ⟨ha, fun hm => by
          have ht := List.contains_iff_mem.mpr hm
          rw [hb] at ht; cases ht⟩
      · rintro ⟨ha, hb⟩
        exact ⟨ha, by
          cases hc : ((idxRemPents m.m0 m.m1 m.m2 m.m3 m.m4 m.m5).flatMap pf).contains x with
          | false => rfl
          | true => exact absurd (List.contains_iff_mem.mp hc) hb⟩
  -- Apply `pachner_face_count_transfer` to all 4 dimensions:
  have hN0 := pachner_face_count_transfer K K' m hM hStep
    pentVerts (fun v => [v]) idxVerts6 evalIdx
    (by decide)
    (fun c hc x hx y hy heq => evalIdx_inj hc (by simp [idxVerts6] at hx; omega) (by simp [idxVerts6] at hy; omega) heq)
    (fun c p hp q hq => by
      subst hq; unfold clusterPents at hp; simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with rfl|rfl|rfl|rfl|rfl|rfl <;> rfl)
    (by decide)
    (fun p x hx v hv => by simp at hv; subst hv; exact hx)
    (fun c x => rfl)
    (toPropIff idxVerts6 pentVerts (fun v => [v]) hok0)
  have hN1 := pachner_face_count_transfer K K' m hM hStep
    pentEdges edgeVerts idxEdges15 evalEdge
    (by decide)
    (fun c hc x hx y hy heq => by
      rcases x with ⟨x1, x2⟩; rcases y with ⟨y1, y2⟩
      simp only [evalEdge, Prod.mk.injEq] at heq
      have hxlt : x1 < 6 ∧ x2 < 6 := by simp [idxEdges15] at hx; rcases hx with h|h|h|h|h|h|h|h|h|h|h|h|h|h|h <;> omega
      have hylt : y1 < 6 ∧ y2 < 6 := by simp [idxEdges15] at hy; rcases hy with h|h|h|h|h|h|h|h|h|h|h|h|h|h|h <;> omega
      exact Prod.ext (evalIdx_inj hc hxlt.1 hylt.1 heq.1) (evalIdx_inj hc hxlt.2 hylt.2 heq.2))
    (fun c p hp q hq => by
      subst hq; unfold clusterPents at hp; simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with rfl|rfl|rfl|rfl|rfl|rfl <;> rfl)
    (by decide)
    (fun p x hx v hv => edgeVerts_subset_pentVerts hx v hv)
    (fun c x => by rcases x with ⟨a, b⟩; rfl)
    (toPropIff idxEdges15 pentEdges edgeVerts hok1)
  have hN2 := pachner_face_count_transfer K K' m hM hStep
    pentTris triVerts idxTris20 evalTri
    (by decide)
    (fun c hc x hx y hy heq => by
      rcases x with ⟨x1, x2, x3⟩; rcases y with ⟨y1, y2, y3⟩
      simp only [evalTri, Prod.mk.injEq] at heq
      have hxlt : x1 < 6 ∧ x2 < 6 ∧ x3 < 6 := by
        simp [idxTris20] at hx; rcases hx with h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h <;> omega
      have hylt : y1 < 6 ∧ y2 < 6 ∧ y3 < 6 := by
        simp [idxTris20] at hy; rcases hy with h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h <;> omega
      exact Prod.ext (evalIdx_inj hc hxlt.1 hylt.1 heq.1)
        (Prod.ext (evalIdx_inj hc hxlt.2.1 hylt.2.1 heq.2.1) (evalIdx_inj hc hxlt.2.2 hylt.2.2 heq.2.2)))
    (fun c p hp q hq => by
      subst hq; unfold clusterPents at hp; simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with rfl|rfl|rfl|rfl|rfl|rfl <;> rfl)
    (by decide)
    (fun p x hx v hv => triVerts_subset_pentVerts hx v hv)
    (fun c x => by rcases x with ⟨a, b, d⟩; rfl)
    (toPropIff idxTris20 pentTris triVerts hok2)
  have hN3 := pachner_face_count_transfer K K' m hM hStep
    pentTets tetVerts idxTets15 evalTet
    (by decide)
    (fun c hc x hx y hy heq => by
      rcases x with ⟨x1, x2, x3, x4⟩; rcases y with ⟨y1, y2, y3, y4⟩
      simp only [evalTet, Prod.mk.injEq] at heq
      have hxlt : x1 < 6 ∧ x2 < 6 ∧ x3 < 6 ∧ x4 < 6 := by
        simp [idxTets15, clusterTets15] at hx; rcases hx with h|h|h|h|h|h|h|h|h|h|h|h|h|h|h <;> omega
      have hylt : y1 < 6 ∧ y2 < 6 ∧ y3 < 6 ∧ y4 < 6 := by
        simp [idxTets15, clusterTets15] at hy; rcases hy with h|h|h|h|h|h|h|h|h|h|h|h|h|h|h <;> omega
      exact Prod.ext (evalIdx_inj hc hxlt.1 hylt.1 heq.1)
        (Prod.ext (evalIdx_inj hc hxlt.2.1 hylt.2.1 heq.2.1)
          (Prod.ext (evalIdx_inj hc hxlt.2.2.1 hylt.2.2.1 heq.2.2.1)
            (evalIdx_inj hc hxlt.2.2.2 hylt.2.2.2 heq.2.2.2))))
    (fun c p hp q hq => by
      subst hq; unfold clusterPents at hp; simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with rfl|rfl|rfl|rfl|rfl|rfl <;> rfl)
    (fun p hp x hx => by
      have hall : ((clusterPents (0,1,2,3,4,5)).all (fun p => (pentTets p).all (fun x => idxTets15.contains x))) = true := by decide
      simp only [List.all_eq_true, List.contains_iff_mem] at hall
      exact hall p hp x hx)
    (fun p x hx v hv => tetVerts_subset_pentVerts hx v hv)
    (fun c x => by rcases x with ⟨a, b, d, e⟩; rfl)
    (toPropIff idxTets15 pentTets tetVerts hok3)
  have hN4 := hleg_full.2
  refine ⟨?_, hdsTet', ?_⟩
  · unfold chi4 fVector uniqueVerts uniqueEdges uniqueTris uniqueTets
    dsimp only
    omega
  · intro hdsTriK
    unfold dsTri uniqueTris uniqueVerts at hdsTriK ⊢
    omega

/-! ### Multi-Step Trace Execution & Universal Trajectory Preservation + Bi-Unitarity -/

def runTrace (K : Complex4D) : List PachnerMove → Option Complex4D
  | [] => some K
  | m :: ms =>
    match applyPachner K m with
    | none => none
    | some K' => runTrace K' ms

def reverseDual (ms : List PachnerMove) : List PachnerMove :=
  (ms.map PachnerMove.dual).reverse

theorem pachner_trace_sound_and_biunitary :
    ∀ (ms : List PachnerMove) (K0 Kn : Complex4D),
      IsClosed4Pseudomanifold K0 →
      runTrace K0 ms = some Kn →
      IsClosed4Pseudomanifold Kn ∧
      chi4 Kn = chi4 K0 ∧
      dsTet Kn ∧
      (dsTri K0 → dsTri Kn) ∧
      runTrace Kn (reverseDual ms) = some K0
  | [], K0, Kn, hM, hrun => by
    simp only [runTrace, Option.some.injEq] at hrun
    subst hrun
    exact ⟨hM, rfl, closed4_double_counting K0 hM, fun h => h, rfl⟩
  | m :: ms, K0, Kn, hM, hrun => by
    unfold runTrace at hrun
    cases hstep : applyPachner K0 m with
    | none => simp [hstep] at hrun
    | some K1 =>
      simp only [hstep] at hrun
      have hM1 := pachner_preserves_closed_pseudomanifold K0 K1 m hM hstep
      have ⟨hchi1, _, hdstri1⟩ := pachner_preserves_chi4_and_ds K0 K1 m hM hstep
      have ⟨hMn, hchin, hdstn, hdstrin, hrev⟩ := pachner_trace_sound_and_biunitary ms K1 Kn hM1 hrun
      have hback := pachner_biunitary K0 K1 m hM hstep
      refine ⟨hMn, hchin.trans hchi1, hdstn, fun h => hdstrin (hdstri1 h), ?_⟩
      have hrun_append : ∀ (as bs : List PachnerMove) (A B C : Complex4D),
          runTrace A as = some B → runTrace B bs = some C → runTrace A (as ++ bs) = some C := by
        intro as
        induction as with
        | nil =>
          intro bs A B C h1 h2
          simp only [runTrace, Option.some.injEq] at h1
          subst h1; exact h2
        | cons x xs ih =>
          intro bs A B C h1 h2
          rw [List.cons_append]
          unfold runTrace at h1 ⊢
          cases hx : applyPachner A x with
          | none => simp [hx] at h1
          | some A' =>
            simp only [hx] at h1 ⊢
            exact ih bs A' B C h1 h2
      have hrev_cons : reverseDual (m :: ms) = reverseDual ms ++ [m.dual] := by
        simp [reverseDual]
      rw [hrev_cons]
      exact hrun_append (reverseDual ms) [m.dual] Kn K1 K0 hrev (by simp [runTrace, hback])

/-! ### Minimal 4-Sphere Seed `S⁴ = ∂Δ⁵` & Pinch Regression Theorem -/

def s4Seed : Complex4D := sortPents (clusterPents (0, 1, 2, 3, 4, 5))

theorem s4Seed_isClosed4Pseudomanifold : IsClosed4Pseudomanifold s4Seed := by
  have hc : ClusterValid (0, 1, 2, 3, 4, 5) := ⟨by omega, by omega, by omega, by omega, by omega⟩
  have hp : s4Seed.Perm (clusterPents (0, 1, 2, 3, 4, 5)) := sortPents_perm _
  refine ⟨sortBy_sorted _, hp.nodup_iff.mpr (clusterPents_nodup hc), ?_, ?_⟩
  · intro p hm; exact clusterPents_valid hc p (hp.subset hm)
  · intro t; rw [tetIncidence_perm hp t]; exact cluster6_tet_incidence hc t

theorem s4Seed_fVector_and_chi4 :
    fVector s4Seed = (6, 15, 20, 15, 6) ∧ chi4 s4Seed = 2 ∧ dsTet s4Seed ∧ dsTri s4Seed := by
  unfold dsTet dsTri
  refine ⟨by decide, by decide, by decide, by decide⟩

/-- Forensic Audit Regression Theorem (F1):
    Reproduces the exact 5-step `(1,5)` sequence on `S⁴` reaching `K5` (`f = (11,40,70,65,26)`,
    `χ₄ = 2`) and proves that attempting a non-manifold `(1,5)` vertex pinch on `(1,2,3,4,5)`
    reusing existing distant vertex `10` is REJECTED by PL-manifold `applyPachner`. -/
def auditPinchSetup : List PachnerMove := [
  { cluster := (0,1,2,3,4,6),  m0 := false, m1 := false, m2 := false, m3 := false, m4 := false, m5 := true },
  { cluster := (0,1,2,3,6,7),  m0 := false, m1 := false, m2 := false, m3 := false, m4 := false, m5 := true },
  { cluster := (0,1,2,6,7,8),  m0 := false, m1 := false, m2 := false, m3 := false, m4 := false, m5 := true },
  { cluster := (0,1,6,7,8,9),  m0 := false, m1 := false, m2 := false, m3 := false, m4 := false, m5 := true },
  { cluster := (0,6,7,8,9,10), m0 := false, m1 := false, m2 := false, m3 := false, m4 := false, m5 := true }
]

def auditPinchMove : PachnerMove :=
  { cluster := (1,2,3,4,5,10), m0 := false, m1 := false, m2 := false, m3 := false, m4 := false, m5 := true }

set_option maxRecDepth 4096 in
theorem audit_pinch_counterexample_rejected :
    ∃ K5, runTrace s4Seed auditPinchSetup = some K5 ∧
          fVector K5 = (11, 40, 70, 65, 26) ∧
          chi4 K5 = 2 ∧
          applyPachner K5 auditPinchMove = none := by
  cases h : runTrace s4Seed auditPinchSetup with
  | none => exact absurd h (by decide)
  | some K5 =>
    have htr := pachner_trace_sound_and_biunitary auditPinchSetup s4Seed K5 s4Seed_isClosed4Pseudomanifold h
    have hchi : chi4 K5 = 2 := htr.2.1.trans s4Seed_fVector_and_chi4.2.1
    refine ⟨K5, rfl, ?_, hchi, ?_⟩
    · have : (match runTrace s4Seed auditPinchSetup with | some K => fVector K == (11,40,70,65,26) | none => false) = true := by decide
      rw [h] at this; simpa using this
    · have : (match runTrace s4Seed auditPinchSetup with | some K => applyPachner K auditPinchMove == none | none => false) = true := by decide
      rw [h] at this; simpa using this

/-! ### Certified Live S⁴ Trace Verifier (Now Fast + Full PL-Manifold Legal!) -/

def TraceEveryStepValid : Complex4D → List PachnerMove → Prop
  | K, [] => IsClosed4Pseudomanifold K ∧ chi4 K = 2 ∧ dsTet K ∧ dsTri K
  | K, m :: ms =>
    IsClosed4Pseudomanifold K ∧ chi4 K = 2 ∧ dsTet K ∧ dsTri K ∧
    ∃ K', applyPachner K m = some K' ∧ applyPachner K' m.dual = some K ∧
      TraceEveryStepValid K' ms

def checkAllFiveKinds (ms : List PachnerMove) : Bool :=
  ms.any (fun m => m.kind? == some .m15) &&
  ms.any (fun m => m.kind? == some .m24) &&
  ms.any (fun m => m.kind? == some .m33) &&
  ms.any (fun m => m.kind? == some .m42) &&
  ms.any (fun m => m.kind? == some .m51)

def AllFiveKindsCovered (ms : List PachnerMove) : Prop :=
  (∃ m ∈ ms, m.kind? = some .m15) ∧
  (∃ m ∈ ms, m.kind? = some .m24) ∧
  (∃ m ∈ ms, m.kind? = some .m33) ∧
  (∃ m ∈ ms, m.kind? = some .m42) ∧
  (∃ m ∈ ms, m.kind? = some .m51)

theorem checkAllFiveKinds_sound (ms : List PachnerMove) (h : checkAllFiveKinds ms = true) :
    AllFiveKindsCovered ms := by
  unfold checkAllFiveKinds at h
  simp only [Bool.and_eq_true, List.any_eq_true, beq_iff_eq] at h
  rcases h with ⟨⟨⟨⟨h15, h24⟩, h33⟩, h42⟩, h51⟩
  exact ⟨h15, h24, h33, h42, h51⟩

/-- Because `pachner_preserves_chi4_and_ds` proves `χ₄`, `dsTet`, and `dsTri` preservation
    UNIVERSALLY for every PL-legal move, verifying a live trajectory only needs to check
    `runTrace s4Seed ms |>.isSome = true` (zero per-step `fVector` recomputation)! -/
theorem traceEveryStepValid_of_runTrace :
    ∀ (ms : List PachnerMove) (K Kf : Complex4D),
      IsClosed4Pseudomanifold K → chi4 K = 2 → dsTri K →
      runTrace K ms = some Kf →
      TraceEveryStepValid K ms
  | [], K, Kf, hM, hchi, hds, hrun => by
    simp only [runTrace, Option.some.injEq] at hrun
    subst hrun
    exact ⟨hM, hchi, closed4_double_counting K hM, hds⟩
  | m :: ms, K, Kf, hM, hchi, hds, hrun => by
    unfold runTrace at hrun
    cases hstep : applyPachner K m with
    | none => simp [hstep] at hrun
    | some K' =>
      simp only [hstep] at hrun
      have hM' := pachner_preserves_closed_pseudomanifold K K' m hM hstep
      have ⟨hchi', _, hds'⟩ := pachner_preserves_chi4_and_ds K K' m hM hstep
      have hbi := pachner_biunitary K K' m hM hstep
      exact ⟨hM, hchi, closed4_double_counting K hM, hds,
             K', hstep, hbi,
             traceEveryStepValid_of_runTrace ms K' Kf hM' (hchi'.trans hchi) (hds' hds) hrun⟩

def ValidCertifiedS4Trace (ms : List PachnerMove) : Prop :=
  AllFiveKindsCovered ms ∧
  TraceEveryStepValid s4Seed ms ∧
  ∃ Kf, runTrace s4Seed ms = some Kf ∧
        IsClosed4Pseudomanifold Kf ∧
        chi4 Kf = 2 ∧
        dsTet Kf ∧
        dsTri Kf ∧
        runTrace Kf (reverseDual ms) = some s4Seed

def checkCertifiedS4Trace (ms : List PachnerMove) : Bool :=
  checkAllFiveKinds ms && (runTrace s4Seed ms).isSome

theorem checkCertifiedS4Trace_sound (ms : List PachnerMove)
    (h : checkCertifiedS4Trace ms = true) :
    ValidCertifiedS4Trace ms := by
  unfold checkCertifiedS4Trace at h
  simp only [Bool.and_eq_true] at h
  have h5 := checkAllFiveKinds_sound ms h.1
  cases hrun : runTrace s4Seed ms with
  | none => rw [hrun] at h; simp at h
  | some Kf =>
    have hM0 := s4Seed_isClosed4Pseudomanifold
    have ⟨_, hchi0, _, hds0⟩ := s4Seed_fVector_and_chi4
    have hvalid := traceEveryStepValid_of_runTrace ms s4Seed Kf hM0 hchi0 hds0 hrun
    have ⟨hMf, hchif, hdstf, hdstrif, hbi⟩ := pachner_trace_sound_and_biunitary ms s4Seed Kf hM0 hrun
    exact ⟨h5, hvalid, Kf, hrun, hMf, hchif.trans hchi0, hdstf, hdstrif hds0, hbi⟩

end Pachner4D
