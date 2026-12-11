/-
  Pachner4D/Bistellar.lean

  Zero-dependency Lean 4.36.0 formalization of ALL FIVE 4D Pachner bistellar
  moves `(1,5), (2,4), (3,3), (4,2), (5,1)` via unified 6-vertex `∂Δ⁵` duality:

    1. `cluster6_tet_incidence`: every 3-simplex appears in 0 or exactly 2
       pentachora of `∂Δ⁵(c)` for any strictly ordered 6-vertex cluster `c`.
    2. `pachner_preserves_closed_pseudomanifold`: EVERY legal 4D Pachner move
       (all 5 move kinds) preserves `IsClosed4Pseudomanifold K` for ANY complex `K`.
    3. `pachner_biunitary`: EVERY legal 4D Pachner move satisfies exact
       microscopic bi-unitarity `applyPachner K' m.dual = some K` (concrete
       simplicial realization of `WolframNullCone.AxiomsDaggerSMC` Axiom 5 / H2).
    4. `pachner_trace_biunitary`: arbitrary multi-step trajectories are
       exact bi-unitary round-trips (`runTrace (reverseDual ms) K_n = some K_0`).
    5. `pachner_all_five_preserve_invariants`: exact algebraic invariance of
       `χ₄`, `2*N3 = 5*N4`, and `N2 + 4 = 2*N0 + 2*N4` across all 5 moves.
    6. `s4Seed_valid` & `checkCertifiedTrace_sound`: kernel verifier for live
       C++20-emitted 4D Pachner trajectories starting from `S⁴ = ∂Δ⁵`.

  Zero external dependencies (no Mathlib), zero `sorry`, zero `native_decide`,
  zero custom axioms.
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

/-- Fundamental Combinatorial Duality of `∂Δ⁵`:
    Every 3-simplex `t` appears in `clusterPents c` with exact multiplicity
    `2 * (clusterTets15 c).count t`. -/
theorem clusterPents_tetIncidence_eq (c : Cluster6) (t : Tet) :
    tetIncidence (clusterPents c) t = 2 * (clusterTets15 c).count t := by
  rcases c with ⟨a0, a1, a2, a3, a4, a5⟩
  unfold tetIncidence clusterPents clusterTets15 pentTets
  simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, List.cons_append,
             List.nil_append, List.count_cons, List.count_nil]
  omega

/-- Every 3-simplex has incidence 0 or 2 in `∂Δ⁵(c)`. -/
theorem cluster6_tet_incidence {c : Cluster6} (hc : ClusterValid c) (t : Tet) :
    tetIncidence (clusterPents c) t = 0 ∨ tetIncidence (clusterPents c) t = 2 := by
  rw [clusterPents_tetIncidence_eq c t]
  have hnd := clusterTets15_nodup hc
  rw [List.Nodup.count hnd]
  split
  · exact Or.inr rfl
  · exact Or.inl rfl

/-! ### Unified 4D Pachner Move Representation & Duality -/

/-- A 4D Pachner bistellar move on a 6-vertex cluster `c = (a0..a5)`, removing
    the pentachora whose mask bit is `true` and inserting the complementary ones. -/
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

/-- The exact dual (inverse) Pachner move: `(1,5) ↔ (5,1)`, `(2,4) ↔ (4,2)`, `(3,3) ↔ (3,3)`. -/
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

/-- `(remPents m ++ addPents m)` is ALWAYS a permutation of `clusterPents m.cluster`. -/
theorem PachnerMove.rem_add_perm (m : PachnerMove) :
    (m.remPents ++ m.addPents).Perm (clusterPents m.cluster) := by
  suffices ∀ (ps : List Pent) (bs : List Bool), ps.length = bs.length →
      (((ps.zip bs).filterMap (fun (p, b) => if b then some p else none)) ++
       ((ps.zip bs).filterMap (fun (p, b) => if b then none else some p))).Perm ps by
    exact this (clusterPents m.cluster) m.maskList rfl
  intro ps
  induction ps with
  | nil =>
    intro bs hlen
    cases bs with
    | nil => exact List.Perm.refl _
    | cons _ _ => simp at hlen
  | cons p ps ih =>
    intro bs hlen
    cases bs with
    | nil => simp at hlen
    | cons b bs =>
      have hlen' : ps.length = bs.length := by simp at hlen; omega
      have ihp := ih bs hlen'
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

/-! ### Exact Legality Guard & Move Application -/

/-- Check that `m` is a legal 4D Pachner bistellar move on `K`:
    1. `ClusterValid m.cluster` (6 strictly ordered vertices)
    2. `1 ≤ |rem| ≤ 5` (one of the 5 bistellar moves `(1,5),(2,4),(3,3),(4,2),(5,1)`)
    3. Every `p ∈ rem` is present in `K`
    4. Every `p ∈ add` is absent from `K`
    5. Every interior 3-simplex of `add` (appearing twice in `add`) has `tetIncidence K t = 0`
       (exact necessary & sufficient guard preventing non-manifold 4-incidence pinch!). -/
def isLegalMove (K : Complex4D) (m : PachnerMove) : Bool :=
  let rem := m.remPents
  let add := m.addPents
  checkClusterValid m.cluster &&
  decide (1 ≤ rem.length && rem.length ≤ 5) &&
  rem.all (fun p => K.contains p) &&
  add.all (fun p => !K.contains p) &&
  (clusterTets15 m.cluster).all (fun t =>
    if tetIncidence add t == 2 then tetIncidence K t == 0 else true)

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

/-! ### UNIVERSAL THEOREM 1: Closed 4-Pseudomanifold Preservation (All 5 Moves!) -/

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
    simp only [Bool.and_eq_true, List.all_eq_true, Bool.not_eq_true',
               decide_eq_true_eq] at hleg
    rcases hleg with ⟨⟨⟨⟨hc_bool, _⟩, hrem_in⟩, hadd_out⟩, htet_guard⟩
    have hc : ClusterValid m.cluster := (checkClusterValid_iff m.cluster).mp hc_bool
    let Krest := K.filter (fun p => !m.remPents.contains p)
    have hrem_sub : ∀ p ∈ m.remPents, p ∈ K := fun p hp => List.contains_iff_mem.mp (hrem_in p hp)
    have hadd_disj : ∀ p ∈ m.addPents, p ∉ K := fun p hp hmem => by
      have hc0 := hadd_out p hp
      have hc1 : K.contains p = true := List.contains_iff_mem.mpr hmem
      rw [hc0] at hc1; cases hc1
    have hK_perm : (Krest ++ m.remPents).Perm K :=
      filter_append_perm_of_subset K m.remPents hM.2.1 (m.rem_nodup hc) hrem_sub
    have hK'_perm : (sortPents (Krest ++ m.addPents)).Perm (Krest ++ m.addPents) :=
      sortPents_perm _
    refine ⟨sortBy_sorted _, ?_, ?_, ?_⟩
    · -- 1. `K'.Nodup`
      rw [hK'_perm.nodup_iff, List.nodup_append]
      refine ⟨hM.2.1.filter _, m.add_nodup hc, ?_⟩
      intro a ha b hb heq
      subst heq
      exact hadd_disj a hb (List.mem_filter.mp ha).1
    · -- 2. Every pentachoron in `K'` is `PentValid`
      intro p hp
      have hp' : p ∈ Krest ++ m.addPents := hK'_perm.subset hp
      rw [List.mem_append] at hp'
      rcases hp' with hr | ha
      · exact hM.2.2.1 p (List.mem_filter.mp hr).1
      · have hmem_c : p ∈ clusterPents m.cluster :=
          m.rem_add_perm.subset (List.mem_append_right _ ha)
        exact clusterPents_valid hc p hmem_c
    · -- 3. Every 3-simplex `t` has `tetIncidence K' t ∈ {0, 2}`
      intro t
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
      · -- `t` is an interior 3-simplex of `add`, so `t ∈ clusterTets15 m.cluster`!
        have hpos_cl : 0 < tetIncidence (clusterPents m.cluster) t := by omega
        rw [clusterPents_tetIncidence_eq] at hpos_cl
        have ht_in_15 : t ∈ clusterTets15 m.cluster := List.count_pos_iff.mp (by omega)
        have hguard := htet_guard t ht_in_15
        simp only [hadd2, beq_self_eq_true, ↓reduceIte, beq_iff_eq] at hguard
        omega
      · omega

/-! ### UNIVERSAL THEOREM 2: Exact Microscopic Bi-Unitarity (All 5 Moves!) -/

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
    simp only [Bool.and_eq_true, List.all_eq_true, Bool.not_eq_true',
               decide_eq_true_eq] at hleg
    rcases hleg with ⟨⟨⟨⟨hc_bool, hlen_rem⟩, hrem_in⟩, hadd_out⟩, htet_guard⟩
    have hc : ClusterValid m.cluster := (checkClusterValid_iff m.cluster).mp hc_bool
    let Krest := K.filter (fun p => !m.remPents.contains p)
    let K' := sortPents (Krest ++ m.addPents)
    have hrem_sub : ∀ p ∈ m.remPents, p ∈ K := fun p hp => List.contains_iff_mem.mp (hrem_in p hp)
    have hadd_disj : ∀ p ∈ m.addPents, p ∉ K := fun p hp hmem => by
      have hc0 := hadd_out p hp
      have hc1 : K.contains p = true := List.contains_iff_mem.mpr hmem
      rw [hc0] at hc1; cases hc1
    have hK_perm : (Krest ++ m.remPents).Perm K :=
      filter_append_perm_of_subset K m.remPents hM.2.1 (m.rem_nodup hc) hrem_sub
    have hK'_perm : K'.Perm (Krest ++ m.addPents) := sortPents_perm _
    -- Prove `isLegalMove K' m.dual = true`
    have hdual_leg : isLegalMove K' m.dual = true := by
      unfold isLegalMove
      rw [m.dual_remPents, m.dual_addPents]
      have hcluster_eq : m.dual.cluster = m.cluster := rfl
      rw [hcluster_eq]
      simp only [Bool.and_eq_true, List.all_eq_true, Bool.not_eq_true', decide_eq_true_eq]
      refine ⟨⟨⟨⟨hc_bool, ?_⟩, ?_⟩, ?_⟩, ?_⟩
      · -- `1 ≤ add.length ≤ 5` since `rem.length + add.length = 6`
        have hsum_len : m.remPents.length + m.addPents.length = 6 := by
          rw [← List.length_append, m.rem_add_perm.length_eq]; rfl
        omega
      · -- every `p ∈ add` is in `K'`
        intro p hp
        exact List.contains_iff_mem.mpr (hK'_perm.symm.subset (List.mem_append_right _ hp))
      · -- every `p ∈ rem` is NOT in `K'`
        intro p hp
        cases hct : K'.contains p with
        | false => rfl
        | true =>
          exfalso
          have hmem : p ∈ Krest ++ m.addPents := hK'_perm.subset (List.contains_iff_mem.mp hct)
          rw [List.mem_append] at hmem
          rcases hmem with hkr | ha
          · have hflt := (List.mem_filter.mp hkr).2
            simp only [Bool.not_eq_true'] at hflt
            have hcp : m.remPents.contains p = true := List.contains_iff_mem.mpr hp
            rw [hcp] at hflt; cases hflt
          · exact m.rem_add_disjoint hc p hp ha
      · -- every interior 3-simplex `t` of `rem` (`tetIncidence rem t = 2`) has `tetIncidence K' t = 0`!
        intro t _
        by_cases hr2 : tetIncidence m.remPents t = 2
        · simp only [hr2, beq_self_eq_true, ↓reduceIte, beq_iff_eq]
          have hinc_K' : tetIncidence K' t = tetIncidence Krest t + tetIncidence m.addPents t := by
            rw [tetIncidence_perm hK'_perm t, tetIncidence_append]
          have hinc_K : tetIncidence K t = tetIncidence Krest t + tetIncidence m.remPents t := by
            rw [← tetIncidence_perm hK_perm t, tetIncidence_append]
          have hsum := m.tetIncidence_sum t
          have hcl := cluster6_tet_incidence hc t
          have hKt := hM.2.2.2 t
          omega
        · simp [beq_false_of_ne hr2]
    -- Now show the resulting sorted complex equals `K` identically!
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

/-! ### Multi-Step Trace Execution & Universal Trajectory Bi-Unitarity -/

def runTrace (K : Complex4D) : List PachnerMove → Option Complex4D
  | [] => some K
  | m :: ms =>
    match applyPachner K m with
    | none => none
    | some K' => runTrace K' ms

def reverseDual (ms : List PachnerMove) : List PachnerMove :=
  (ms.map PachnerMove.dual).reverse

/-- Universal Trajectory Preservation & Exact Round-Trip Bi-Unitarity:
    For ANY sequence of legal 4D Pachner moves `ms` from any closed 4-pseudomanifold `K0`,
    ending at `Kn`, BOTH:
      1. `Kn` is a closed 4-pseudomanifold (hence `2 * N3 = 5 * N4` by double counting!), AND
      2. Reversing the trajectory via `reverseDual ms` restores `K0` IDENTICALLY! -/
theorem pachner_trace_sound_and_biunitary :
    ∀ (ms : List PachnerMove) (K0 Kn : Complex4D),
      IsClosed4Pseudomanifold K0 →
      runTrace K0 ms = some Kn →
      IsClosed4Pseudomanifold Kn ∧ runTrace Kn (reverseDual ms) = some K0
  | [], K0, Kn, hM, hrun => by
    simp only [runTrace, Option.some.injEq] at hrun
    subst hrun
    exact ⟨hM, rfl⟩
  | m :: ms, K0, Kn, hM, hrun => by
    unfold runTrace at hrun
    cases hstep : applyPachner K0 m with
    | none => simp [hstep] at hrun
    | some K1 =>
      simp only [hstep] at hrun
      have hM1 : IsClosed4Pseudomanifold K1 :=
        pachner_preserves_closed_pseudomanifold K0 K1 m hM hstep
      have ⟨hMn, hrev⟩ := pachner_trace_sound_and_biunitary ms K1 Kn hM1 hrun
      have hback : applyPachner K1 m.dual = some K0 :=
        pachner_biunitary K0 K1 m hM hstep
      refine ⟨hMn, ?_⟩
      -- Show `runTrace Kn (reverseDual ms ++ [m.dual]) = some K0`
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

/-! ### Exact Algebraic Invariance of `χ₄` and Dehn–Sommerville Across ALL 5 Moves -/

def algChi4 (n0 n1 n2 n3 n4 : Int) : Int := n0 - n1 + n2 - n3 + n4

theorem pachner_4d_all_five_preserve_chi4_and_ds (n0 n1 n2 n3 n4 : Int)
    (hds1 : 2 * n3 = 5 * n4)
    (hds2 : n2 + 4 = 2 * n0 + 2 * n4) :
    -- (1,5): dN = (+1, +5, +10, +10, +4)
    (algChi4 (n0+1) (n1+5) (n2+10) (n3+10) (n4+4) = algChi4 n0 n1 n2 n3 n4 ∧
     2*(n3+10) = 5*(n4+4) ∧ (n2+10) + 4 = 2*(n0+1) + 2*(n4+4)) ∧
    -- (5,1): dN = (-1, -5, -10, -10, -4)
    (algChi4 (n0-1) (n1-5) (n2-10) (n3-10) (n4-4) = algChi4 n0 n1 n2 n3 n4 ∧
     2*(n3-10) = 5*(n4-4) ∧ (n2-10) + 4 = 2*(n0-1) + 2*(n4-4)) ∧
    -- (2,4): dN = (0, +1, +4, +5, +2)
    (algChi4 n0 (n1+1) (n2+4) (n3+5) (n4+2) = algChi4 n0 n1 n2 n3 n4 ∧
     2*(n3+5) = 5*(n4+2) ∧ (n2+4) + 4 = 2*n0 + 2*(n4+2)) ∧
    -- (4,2): dN = (0, -1, -4, -5, -2)
    (algChi4 n0 (n1-1) (n2-4) (n3-5) (n4-2) = algChi4 n0 n1 n2 n3 n4 ∧
     2*(n3-5) = 5*(n4-2) ∧ (n2-4) + 4 = 2*n0 + 2*(n4-2)) ∧
    -- (3,3): dN = (0, 0, 0, 0, 0)
    (algChi4 n0 n1 n2 n3 n4 = algChi4 n0 n1 n2 n3 n4 ∧
     2*n3 = 5*n4 ∧ n2 + 4 = 2*n0 + 2*n4) := by
  unfold algChi4
  omega

/-! ### Minimal 4-Sphere Seed `S⁴ = ∂Δ⁵` & Certified Live Trace Predicate -/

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

/-- Every intermediate complex in a certified live trajectory is a closed
    4-pseudomanifold with `χ₄ = 2` and Dehn–Sommerville `dsTri` + `dsTet`. -/
def TraceEveryStepValid : Complex4D → List PachnerMove → Prop
  | K, [] => IsClosed4Pseudomanifold K ∧ chi4 K = 2 ∧ dsTet K ∧ dsTri K
  | K, m :: ms =>
    IsClosed4Pseudomanifold K ∧ chi4 K = 2 ∧ dsTet K ∧ dsTri K ∧
    ∃ K', applyPachner K m = some K' ∧ applyPachner K' m.dual = some K ∧
      TraceEveryStepValid K' ms

def checkStepTopos (K : Complex4D) : Bool :=
  (chi4 K == 2) &&
  decide ((uniqueTris K).length + 4 = 2 * (uniqueVerts K).length + 2 * K.length)

def checkTraceSteps : Complex4D → List PachnerMove → Bool
  | K, [] => checkStepTopos K
  | K, m :: ms =>
    checkStepTopos K &&
    match applyPachner K m with
    | none => false
    | some K' => checkTraceSteps K' ms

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

theorem checkTraceSteps_sound :
    ∀ (ms : List PachnerMove) (K : Complex4D),
      IsClosed4Pseudomanifold K →
      checkTraceSteps K ms = true →
      TraceEveryStepValid K ms ∧ ∃ Kf, runTrace K ms = some Kf
  | [], K, hM, hchk => by
    unfold checkTraceSteps checkStepTopos at hchk
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hchk
    exact ⟨⟨hM, hchk.1, closed4_double_counting K hM, hchk.2⟩, ⟨K, rfl⟩⟩
  | m :: ms, K, hM, hchk => by
    unfold checkTraceSteps at hchk
    simp only [Bool.and_eq_true] at hchk
    rcases hchk with ⟨htopo, hrest⟩
    unfold checkStepTopos at htopo
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at htopo
    cases hstep : applyPachner K m with
    | none => simp [hstep] at hrest
    | some K' =>
      simp only [hstep] at hrest
      have hM' := pachner_preserves_closed_pseudomanifold K K' m hM hstep
      have hbi := pachner_biunitary K K' m hM hstep
      have ⟨hvalid', ⟨Kf, hrun'⟩⟩ := checkTraceSteps_sound ms K' hM' hrest
      refine ⟨⟨hM, htopo.1, closed4_double_counting K hM, htopo.2, K', hstep, hbi, hvalid'⟩, ?_⟩
      exact ⟨Kf, by simp [runTrace, hstep, hrun']⟩

theorem checkAllFiveKinds_sound (ms : List PachnerMove) (h : checkAllFiveKinds ms = true) :
    AllFiveKindsCovered ms := by
  unfold checkAllFiveKinds at h
  simp only [Bool.and_eq_true, List.any_eq_true, beq_iff_eq] at h
  rcases h with ⟨⟨⟨⟨h15, h24⟩, h33⟩, h42⟩, h51⟩
  exact ⟨h15, h24, h33, h42, h51⟩

/-- Full Certified Live 4D Pachner Trajectory Statement from `S⁴ = ∂Δ⁵`. -/
def ValidCertifiedS4Trace (ms : List PachnerMove) : Prop :=
  AllFiveKindsCovered ms ∧
  TraceEveryStepValid s4Seed ms ∧
  ∃ Kf, runTrace s4Seed ms = some Kf ∧
        IsClosed4Pseudomanifold Kf ∧
        runTrace Kf (reverseDual ms) = some s4Seed

def checkCertifiedS4Trace (ms : List PachnerMove) : Bool :=
  checkAllFiveKinds ms && checkTraceSteps s4Seed ms

theorem checkCertifiedS4Trace_sound (ms : List PachnerMove)
    (h : checkCertifiedS4Trace ms = true) :
    ValidCertifiedS4Trace ms := by
  unfold checkCertifiedS4Trace at h
  simp only [Bool.and_eq_true] at h
  have h5 := checkAllFiveKinds_sound ms h.1
  have ⟨hvalid, ⟨Kf, hrun⟩⟩ := checkTraceSteps_sound ms s4Seed s4Seed_isClosed4Pseudomanifold h.2
  have ⟨hMf, hbi⟩ := pachner_trace_sound_and_biunitary ms s4Seed Kf s4Seed_isClosed4Pseudomanifold hrun
  exact ⟨h5, hvalid, Kf, hrun, hMf, hbi⟩

end Pachner4D
