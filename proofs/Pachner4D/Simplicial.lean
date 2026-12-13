/-
  Pachner4D/Simplicial.lean

  Zero-dependency Lean 4.36.0 formalization of 4D simplicial triangulations:
    - Strictly ordered k-simplices (`Edge`, `Tri`, `Tet`, `Pent`)
    - Exact boundary face extraction (`pentTets`, `pentTris`, `pentEdges`, `pentVerts`)
    - Canonical sorted complex representation (`Complex4D`)
    - Exact 3-simplex incidence `tetIncidence K t`
    - Closed 4-pseudomanifold invariant `IsClosed4Pseudomanifold K`
    - Exact f-vector `(N0, N1, N2, N3, N4)`, Euler characteristic `χ₄`,
      and Dehn–Sommerville identities (`2*N3 = 5*N4`, `N2 + 4 = 2*N0 + 2*N4`)
    - Universal double-counting theorem: `IsClosed4Pseudomanifold K → 2 * N3 K = 5 * N4 K`

  Zero external dependencies (no Mathlib), zero `sorry`, zero custom axioms.
-/

namespace Pachner4D

abbrev Edge := Nat × Nat
abbrev Tri  := Nat × Nat × Nat
abbrev Tet  := Nat × Nat × Nat × Nat
abbrev Pent := Nat × Nat × Nat × Nat × Nat
abbrev Complex4D := List Pent

def PentValid (p : Pent) : Prop :=
  p.1 < p.2.1 ∧ p.2.1 < p.2.2.1 ∧ p.2.2.1 < p.2.2.2.1 ∧ p.2.2.2.1 < p.2.2.2.2

def checkPentValid (p : Pent) : Bool :=
  decide (p.1 < p.2.1 ∧ p.2.1 < p.2.2.1 ∧ p.2.2.1 < p.2.2.2.1 ∧ p.2.2.2.1 < p.2.2.2.2)

theorem checkPentValid_iff (p : Pent) : checkPentValid p = true ↔ PentValid p := by
  unfold checkPentValid PentValid
  simp

/-- The 5 tetrahedral 3-faces of a strictly ordered pentachoron `(a, b, c, d, e)`. -/
def pentTets (p : Pent) : List Tet :=
  let (a, b, c, d, e) := p
  [(b, c, d, e), (a, c, d, e), (a, b, d, e), (a, b, c, e), (a, b, c, d)]

/-- The 10 triangular 2-faces of `(a, b, c, d, e)`. -/
def pentTris (p : Pent) : List Tri :=
  let (a, b, c, d, e) := p
  [(a,b,c), (a,b,d), (a,b,e), (a,c,d), (a,c,e),
   (a,d,e), (b,c,d), (b,c,e), (b,d,e), (c,d,e)]

/-- The 10 edges of `(a, b, c, d, e)`. -/
def pentEdges (p : Pent) : List Edge :=
  let (a, b, c, d, e) := p
  [(a,b), (a,c), (a,d), (a,e), (b,c), (b,d), (b,e), (c,d), (c,e), (d,e)]

/-- The 5 vertices of `(a, b, c, d, e)`. -/
def pentVerts (p : Pent) : List Nat :=
  let (a, b, c, d, e) := p
  [a, b, c, d, e]

theorem pentTets_length (p : Pent) : (pentTets p).length = 5 := rfl

theorem pentTets_nodup {p : Pent} (hp : PentValid p) : (pentTets p).Nodup := by
  rcases p with ⟨a, b, c, d, e⟩
  dsimp only [PentValid] at hp
  rcases hp with ⟨h1, h2, h3, h4⟩
  unfold pentTets
  simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false,
             Prod.mk.injEq, List.nodup_nil, and_true]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro h; rcases h with h | h | h | h <;> omega
  · intro h; rcases h with h | h | h <;> omega
  · intro h; rcases h with h | h <;> omega
  · intro h; omega
  · intro h; exact h

theorem pentTets_count_le_one {p : Pent} (hp : PentValid p) (t : Tet) :
    (pentTets p).count t ≤ 1 := by
  have hnd := pentTets_nodup hp
  rw [List.Nodup.count hnd]
  split <;> omega

/-! ### Decidable Total Order & Canonical Sorting on Simplices -/

class LinOrd (α : Type) [DecidableEq α] where
  le : α → α → Bool
  le_refl : ∀ x, le x x = true
  le_trans : ∀ x y z, le x y = true → le y z = true → le x z = true
  le_total : ∀ x y, le x y = true ∨ le y x = true
  le_antisymm : ∀ x y, le x y = true → le y x = true → x = y

instance : LinOrd Nat where
  le a b := decide (a ≤ b)
  le_refl _ := by simp
  le_trans _ _ _ h1 h2 := by simp only [decide_eq_true_eq] at *; omega
  le_total _ _ := by simp only [decide_eq_true_eq]; omega
  le_antisymm _ _ h1 h2 := by simp only [decide_eq_true_eq] at *; omega

def pairLe {α β : Type} [DecidableEq α] [LinOrd α] [DecidableEq β] [LinOrd β]
    (x y : α × β) : Bool :=
  if x.1 == y.1 then LinOrd.le x.2 y.2 else LinOrd.le x.1 y.1

instance {α β : Type} [DecidableEq α] [LinOrd α] [DecidableEq β] [LinOrd β] :
    LinOrd (α × β) where
  le := pairLe
  le_refl x := by simp [pairLe, LinOrd.le_refl]
  le_trans x y z h1 h2 := by
    unfold pairLe at *
    by_cases hxy : x.1 = y.1
    · simp only [hxy, beq_self_eq_true, ↓reduceIte] at h1
      by_cases hyz : y.1 = z.1
      · simp only [hyz, beq_self_eq_true, ↓reduceIte] at h2
        have hxz : x.1 = z.1 := hxy.trans hyz
        simp only [hxz, beq_self_eq_true, ↓reduceIte]
        exact LinOrd.le_trans x.2 y.2 z.2 h1 h2
      · have hyzb : (y.1 == z.1) = false := beq_false_of_ne hyz
        have hxzb : (x.1 == z.1) = false := beq_false_of_ne (by rw [hxy]; exact hyz)
        simp only [hyzb, Bool.false_eq_true, ↓reduceIte] at h2
        simp only [hxzb, Bool.false_eq_true, ↓reduceIte]
        rw [hxy]; exact h2
    · have hxyb : (x.1 == y.1) = false := beq_false_of_ne hxy
      simp only [hxyb, Bool.false_eq_true, ↓reduceIte] at h1
      by_cases hyz : y.1 = z.1
      · have hxzb : (x.1 == z.1) = false := beq_false_of_ne (by rw [← hyz]; exact hxy)
        simp only [hxzb, Bool.false_eq_true, ↓reduceIte]
        rw [← hyz]; exact h1
      · have hyzb : (y.1 == z.1) = false := beq_false_of_ne hyz
        simp only [hyzb, Bool.false_eq_true, ↓reduceIte] at h2
        have hxz_le := LinOrd.le_trans x.1 y.1 z.1 h1 h2
        by_cases hxz : x.1 = z.1
        · exfalso
          exact hxy (LinOrd.le_antisymm x.1 y.1 h1 (by rw [hxz]; exact h2))
        · have hxzb : (x.1 == z.1) = false := beq_false_of_ne hxz
          simp only [hxzb, Bool.false_eq_true, ↓reduceIte]
          exact hxz_le
  le_total x y := by
    unfold pairLe
    by_cases hxy : x.1 = y.1
    · have hyx : y.1 = x.1 := hxy.symm
      simp only [hxy, beq_self_eq_true, ↓reduceIte]
      exact LinOrd.le_total x.2 y.2
    · simp only [beq_false_of_ne hxy, beq_false_of_ne (Ne.symm hxy), Bool.false_eq_true, ↓reduceIte]
      exact LinOrd.le_total x.1 y.1
  le_antisymm x y h1 h2 := by
    unfold pairLe at h1 h2
    by_cases hxy : x.1 = y.1
    · have hyx : y.1 = x.1 := hxy.symm
      simp only [hxy, beq_self_eq_true, ↓reduceIte] at h1
      simp only [hyx, beq_self_eq_true, ↓reduceIte] at h2
      exact Prod.ext hxy (LinOrd.le_antisymm x.2 y.2 h1 h2)
    · simp only [beq_false_of_ne hxy, Bool.false_eq_true, ↓reduceIte] at h1
      simp only [beq_false_of_ne (Ne.symm hxy), Bool.false_eq_true, ↓reduceIte] at h2
      exact absurd (LinOrd.le_antisymm x.1 y.1 h1 h2) hxy

def insertBy {α : Type} (le : α → α → Bool) (x : α) : List α → List α
  | [] => [x]
  | y :: ys => if le x y then x :: y :: ys else y :: insertBy le x ys

def sortBy {α : Type} (le : α → α → Bool) : List α → List α
  | [] => []
  | x :: xs => insertBy le x (sortBy le xs)

def IsSorted {α : Type} (le : α → α → Bool) : List α → Prop
  | [] => True
  | [_] => True
  | x :: y :: ys => le x y = true ∧ IsSorted le (y :: ys)

theorem insertBy_perm {α : Type} (le : α → α → Bool) (x : α) :
    ∀ xs : List α, (insertBy le x xs).Perm (x :: xs)
  | [] => List.Perm.refl _
  | y :: ys => by
    unfold insertBy
    cases le x y with
    | true => exact List.Perm.refl _
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact ((insertBy_perm le x ys).cons y).trans (List.Perm.swap x y ys)

theorem sortBy_perm {α : Type} (le : α → α → Bool) :
    ∀ xs : List α, (sortBy le xs).Perm xs
  | [] => List.Perm.refl _
  | x :: xs => (insertBy_perm le x (sortBy le xs)).trans ((sortBy_perm le xs).cons x)

theorem insertBy_sorted {α : Type} [DecidableEq α] [LinOrd α] (x : α) :
    ∀ xs : List α, IsSorted LinOrd.le xs → IsSorted LinOrd.le (insertBy LinOrd.le x xs)
  | [], _ => trivial
  | [y], _ => by
    unfold insertBy
    cases h : LinOrd.le x y with
    | true => exact ⟨h, trivial⟩
    | false =>
      have hyx : LinOrd.le y x = true := by
        rcases LinOrd.le_total x y with h1 | h2
        · rw [h] at h1; cases h1
        · exact h2
      exact ⟨hyx, trivial⟩
  | y :: z :: zs, ⟨hyz, hrest⟩ => by
    unfold insertBy
    cases hxy : LinOrd.le x y with
    | true => exact ⟨hxy, hyz, hrest⟩
    | false =>
      have hyx : LinOrd.le y x = true := by
        rcases LinOrd.le_total x y with h1 | h2
        · rw [hxy] at h1; cases h1
        · exact h2
      have ih := insertBy_sorted x (z :: zs) hrest
      unfold insertBy at ih ⊢
      cases hxz : LinOrd.le x z with
      | true => simp only [hxz] at ih ⊢; exact ⟨hyx, ih⟩
      | false => simp only [hxz] at ih ⊢; exact ⟨hyz, ih⟩

theorem sortBy_sorted {α : Type} [DecidableEq α] [LinOrd α] :
    ∀ xs : List α, IsSorted LinOrd.le (sortBy LinOrd.le xs)
  | [] => trivial
  | x :: xs => insertBy_sorted x (sortBy LinOrd.le xs) (sortBy_sorted xs)

theorem isSorted_head_le_all {α : Type} [DecidableEq α] [LinOrd α] :
    ∀ (x : α) (xs : List α), IsSorted LinOrd.le (x :: xs) → ∀ y ∈ xs, LinOrd.le x y = true
  | _, [], _, _, h => nomatch h
  | x, z :: zs, ⟨hxz, hrest⟩, y, hy => by
    simp only [List.mem_cons] at hy
    rcases hy with rfl | hmem
    · exact hxz
    · exact LinOrd.le_trans x z y hxz (isSorted_head_le_all z zs hrest y hmem)

theorem isSorted_tail {α : Type} (le : α → α → Bool) {x : α} {xs : List α} :
    IsSorted le (x :: xs) → IsSorted le xs := by
  cases xs with
  | nil => intro _; trivial
  | cons _ _ => intro h; exact h.2

theorem sorted_eq_of_perm {α : Type} [DecidableEq α] [LinOrd α] :
    ∀ (xs ys : List α), IsSorted LinOrd.le xs → IsSorted LinOrd.le ys → xs.Perm ys → xs = ys
  | [], [], _, _, _ => rfl
  | [], _ :: _, _, _, hp => by have := hp.length_eq; simp at this
  | _ :: _, [], _, _, hp => by have := hp.length_eq; simp at this
  | x :: xs, y :: ys, hxs, hys, hp => by
    have hx_in_y : x ∈ y :: ys := hp.subset List.mem_cons_self
    have hy_in_x : y ∈ x :: xs := hp.symm.subset List.mem_cons_self
    have hxy : LinOrd.le x y = true := by
      simp only [List.mem_cons] at hy_in_x
      rcases hy_in_x with rfl | hm
      · exact LinOrd.le_refl _
      · exact isSorted_head_le_all x xs hxs y hm
    have hyx : LinOrd.le y x = true := by
      simp only [List.mem_cons] at hx_in_y
      rcases hx_in_y with rfl | hm
      · exact LinOrd.le_refl _
      · exact isSorted_head_le_all y ys hys x hm
    have heq : x = y := LinOrd.le_antisymm x y hxy hyx
    subst heq
    congr 1
    exact sorted_eq_of_perm xs ys (isSorted_tail _ hxs) (isSorted_tail _ hys)
      (List.Perm.cons_inv hp)

def dedupSorted {α : Type} [BEq α] : List α → List α
  | [] => []
  | [x] => [x]
  | x :: y :: ys => if x == y then dedupSorted (y :: ys) else x :: dedupSorted (y :: ys)

def sortDedup {α : Type} [DecidableEq α] [LinOrd α] (xs : List α) : List α :=
  dedupSorted (sortBy LinOrd.le xs)

def sortPents (K : Complex4D) : Complex4D := sortBy LinOrd.le K

theorem sortPents_perm (K : Complex4D) : (sortPents K).Perm K := sortBy_perm LinOrd.le K

theorem sortPents_eq_of_perm {K1 K2 : Complex4D} (hp : K1.Perm K2) :
    sortPents K1 = sortPents K2 :=
  sorted_eq_of_perm _ _ (sortBy_sorted K1) (sortBy_sorted K2)
    ((sortPents_perm K1).trans (hp.trans (sortPents_perm K2).symm))

theorem sortPents_id_of_sorted {K : Complex4D} (hs : IsSorted LinOrd.le K) :
    sortPents K = K :=
  sorted_eq_of_perm _ _ (sortBy_sorted K) hs (sortPents_perm K)

/-! ### 3-Simplex Incidence & Closed 4-Pseudomanifold Invariant -/

/-- Exact number of pentachora in `K` incident to tetrahedron `t`. -/
def tetIncidence (K : Complex4D) (t : Tet) : Nat :=
  (K.flatMap pentTets).count t

theorem tetIncidence_nil (t : Tet) : tetIncidence [] t = 0 := rfl

theorem tetIncidence_cons (p : Pent) (K : Complex4D) (t : Tet) :
    tetIncidence (p :: K) t = (pentTets p).count t + tetIncidence K t := by
  unfold tetIncidence
  rw [List.flatMap_cons, List.count_append]

theorem tetIncidence_append (K1 K2 : Complex4D) (t : Tet) :
    tetIncidence (K1 ++ K2) t = tetIncidence K1 t + tetIncidence K2 t := by
  unfold tetIncidence
  rw [List.flatMap_append, List.count_append]

theorem tetIncidence_perm {K1 K2 : Complex4D} (hp : K1.Perm K2) (t : Tet) :
    tetIncidence K1 t = tetIncidence K2 t := by
  unfold tetIncidence
  have hfm : (K1.flatMap pentTets).Perm (K2.flatMap pentTets) := by
    induction hp with
    | nil => exact List.Perm.refl _
    | cons x _ ih =>
      simp only [List.flatMap_cons]
      exact ih.append_left (pentTets x)
    | swap x y l =>
      simp only [List.flatMap_cons, ← List.append_assoc]
      exact (List.perm_append_comm).append_right _
    | trans _ _ ih1 ih2 => exact ih1.trans ih2
  exact hfm.count_eq t

/-- A finite 4D simplicial complex `K` is a **closed 4-pseudomanifold** iff:
    1. `K` is sorted and duplicate-free (`IsSorted`, `Nodup`),
    2. Every pentachoron `p ∈ K` is strictly vertex-ordered (`PentValid p`),
    3. Every 3-simplex `t` appears in either 0 or exactly 2 pentachora of `K`
       (zero boundary tetrahedra, zero non-manifold branching). -/
def IsClosed4Pseudomanifold (K : Complex4D) : Prop :=
  IsSorted LinOrd.le K ∧
  K.Nodup ∧
  (∀ p ∈ K, PentValid p) ∧
  (∀ t : Tet, tetIncidence K t = 0 ∨ tetIncidence K t = 2)

/-! ### Exact f-Vector, Euler Characteristic, and Universal Double-Counting -/

def insertUnique {α : Type} [DecidableEq α] (le : α → α → Bool) (x : α) : List α → List α
  | [] => [x]
  | y :: ys =>
    if x == y then y :: ys
    else if le x y then x :: y :: ys
    else y :: insertUnique le x ys

def foldUnique {α : Type} [DecidableEq α] [LinOrd α] (xs : List α) : List α :=
  xs.foldl (fun acc x => insertUnique LinOrd.le x acc) []

theorem mem_insertUnique {α : Type} [DecidableEq α] (le : α → α → Bool) (x z : α) :
    ∀ xs : List α, z ∈ insertUnique le x xs ↔ z = x ∨ z ∈ xs
  | [] => by simp [insertUnique]
  | y :: ys => by
    unfold insertUnique
    by_cases hxy : x = y
    · subst hxy
      simp only [beq_self_eq_true, ↓reduceIte, List.mem_cons]
      constructor
      · intro h; exact Or.inr h
      · intro h; rcases h with rfl | h'; exact Or.inl rfl; exact h'
    · simp only [beq_false_of_ne hxy, Bool.false_eq_true, ↓reduceIte]
      cases le x y with
      | true => simp
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte, List.mem_cons, mem_insertUnique le x z ys]
        constructor
        · intro h; rcases h with rfl | rfl | hm
          · exact Or.inr (Or.inl rfl)
          · exact Or.inl rfl
          · exact Or.inr (Or.inr hm)
        · intro h; rcases h with rfl | rfl | hm
          · exact Or.inr (Or.inl rfl)
          · exact Or.inl rfl
          · exact Or.inr (Or.inr hm)

theorem insertUnique_sorted {α : Type} [DecidableEq α] [LinOrd α] (x : α) :
    ∀ xs : List α, IsSorted LinOrd.le xs → IsSorted LinOrd.le (insertUnique LinOrd.le x xs)
  | [], _ => trivial
  | [y], _ => by
    unfold insertUnique
    by_cases hxy : x = y
    · subst hxy; simp [IsSorted]
    · simp only [beq_false_of_ne hxy, Bool.false_eq_true, ↓reduceIte]
      cases hle : LinOrd.le x y with
      | true => exact ⟨hle, trivial⟩
      | false =>
        have hyx : LinOrd.le y x = true := by
          rcases LinOrd.le_total x y with h1 | h2
          · rw [hle] at h1; cases h1
          · exact h2
        exact ⟨hyx, trivial⟩
  | y :: z :: zs, ⟨hyz, hrest⟩ => by
    unfold insertUnique
    by_cases hxy : x = y
    · subst hxy; simp [IsSorted, hyz, hrest]
    · simp only [beq_false_of_ne hxy, Bool.false_eq_true, ↓reduceIte]
      cases hle : LinOrd.le x y with
      | true => exact ⟨hle, hyz, hrest⟩
      | false =>
        have hyx : LinOrd.le y x = true := by
          rcases LinOrd.le_total x y with h1 | h2
          · rw [hle] at h1; cases h1
          · exact h2
        have ih := insertUnique_sorted x (z :: zs) hrest
        unfold insertUnique at ih ⊢
        by_cases hxz : x = z
        · subst hxz
          simp only [beq_self_eq_true, ↓reduceIte] at ih ⊢
          exact ⟨hyz, ih⟩
        · simp only [beq_false_of_ne hxz, Bool.false_eq_true, ↓reduceIte] at ih ⊢
          cases hlez : LinOrd.le x z with
          | true => simp only [hlez, ↓reduceIte] at ih ⊢; exact ⟨hyx, ih⟩
          | false => simp only [hlez, Bool.false_eq_true, ↓reduceIte] at ih ⊢; exact ⟨hyz, ih⟩

theorem insertUnique_nodup {α : Type} [DecidableEq α] [LinOrd α] (x : α) :
    ∀ xs : List α, IsSorted LinOrd.le xs → xs.Nodup → (insertUnique LinOrd.le x xs).Nodup
  | [], _, _ => by simp [insertUnique]
  | y :: ys, hsort, hnd => by
    rw [List.nodup_cons] at hnd
    unfold insertUnique
    by_cases hxy : x = y
    · subst hxy; simp [List.nodup_cons, hnd.1, hnd.2]
    · simp only [beq_false_of_ne hxy, Bool.false_eq_true, ↓reduceIte]
      cases hle : LinOrd.le x y with
      | true =>
        simp only [↓reduceIte, List.nodup_cons, List.mem_cons]
        refine ⟨?_, hnd.1, hnd.2⟩
        intro hm
        rcases hm with rfl | hys
        · exact hxy rfl
        · have hyx := isSorted_head_le_all y ys hsort x hys
          exact hxy (LinOrd.le_antisymm x y hle hyx)
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte, List.nodup_cons, mem_insertUnique]
        refine ⟨?_, insertUnique_nodup x ys (isSorted_tail _ hsort) hnd.2⟩
        intro hm
        rcases hm with rfl | hys
        · exact hxy rfl
        · exact hnd.1 hys

theorem foldl_insertUnique_inv {α : Type} [DecidableEq α] [LinOrd α] :
    ∀ (xs acc : List α), IsSorted LinOrd.le acc → acc.Nodup →
      let res := xs.foldl (fun a x => insertUnique LinOrd.le x a) acc
      IsSorted LinOrd.le res ∧ res.Nodup ∧ (∀ z, z ∈ res ↔ z ∈ acc ∨ z ∈ xs)
  | [], acc, hs, hnd => ⟨hs, hnd, fun z => by simp⟩
  | x :: xs, acc, hs, hnd => by
    simp only [List.foldl_cons]
    have hs1 := insertUnique_sorted x acc hs
    have hnd1 := insertUnique_nodup x acc hs hnd
    have ⟨hs2, hnd2, hmem2⟩ := foldl_insertUnique_inv xs (insertUnique LinOrd.le x acc) hs1 hnd1
    refine ⟨hs2, hnd2, fun z => ?_⟩
    rw [hmem2 z, mem_insertUnique, List.mem_cons]
    constructor
    · intro h; rcases h with (rfl | hacc) | hxs
      · exact Or.inr (Or.inl rfl)
      · exact Or.inl hacc
      · exact Or.inr (Or.inr hxs)
    · intro h; rcases h with hacc | rfl | hxs
      · exact Or.inl (Or.inr hacc)
      · exact Or.inl (Or.inl rfl)
      · exact Or.inr hxs

theorem dedupSorted_sorted_nodup {α : Type} [DecidableEq α] [LinOrd α] :
    ∀ xs : List α, IsSorted LinOrd.le xs →
      IsSorted LinOrd.le (dedupSorted xs) ∧ (dedupSorted xs).Nodup
  | [], _ => ⟨trivial, List.nodup_nil⟩
  | [_], _ => ⟨trivial, by simp [dedupSorted]⟩
  | x :: y :: ys, ⟨hxy, hrest⟩ => by
    unfold dedupSorted
    by_cases heq : x = y
    · subst heq
      simp only [beq_self_eq_true, ↓reduceIte]
      exact dedupSorted_sorted_nodup (x :: ys) hrest
    · simp only [beq_false_of_ne heq, Bool.false_eq_true, ↓reduceIte]
      have ⟨hs, hnd⟩ := dedupSorted_sorted_nodup (y :: ys) hrest
      have hmem_orig : ∀ {zs : List α} {z : α}, z ∈ dedupSorted zs → z ∈ zs := by
        intro zs
        induction zs with
        | nil => intro _ h; cases h
        | cons u us ihu =>
          cases us with
          | nil => intro z hz; simpa [dedupSorted] using hz
          | cons v vs =>
            intro z hz
            unfold dedupSorted at hz
            by_cases huv : u = v
            · subst huv; simp only [beq_self_eq_true, ↓reduceIte] at hz
              exact List.mem_cons_of_mem u (ihu hz)
            · simp only [beq_false_of_ne huv, Bool.false_eq_true, ↓reduceIte, List.mem_cons] at hz
              rcases hz with rfl | hz'
              · exact List.mem_cons_self
              · exact List.mem_cons_of_mem u (ihu hz')
      have hx_not : x ∉ dedupSorted (y :: ys) := by
        intro hm
        have hm' := hmem_orig hm
        simp only [List.mem_cons] at hm'
        rcases hm' with rfl | hys
        · exact heq rfl
        · exact heq (LinOrd.le_antisymm x y hxy (isSorted_head_le_all y ys hrest x hys))
      refine ⟨?_, List.nodup_cons.mpr ⟨hx_not, hnd⟩⟩
      cases hd : dedupSorted (y :: ys) with
      | nil => trivial
      | cons z zs =>
        rw [hd] at hs
        have hz_mem : z ∈ y :: ys := hmem_orig (hd ▸ List.mem_cons_self)
        have hxz : LinOrd.le x z = true := by
          simp only [List.mem_cons] at hz_mem
          rcases hz_mem with rfl | hys
          · exact hxy
          · exact LinOrd.le_trans x y z hxy (isSorted_head_le_all y ys hrest z hys)
        exact ⟨hxz, hs⟩

theorem foldUnique_eq_sortDedup {α : Type} [DecidableEq α] [LinOrd α] (xs : List α) :
    foldUnique xs = sortDedup xs := by
  unfold foldUnique sortDedup
  have ⟨hs1, hnd1, hmem1⟩ := foldl_insertUnique_inv xs [] trivial List.nodup_nil
  have ⟨hs2, hnd2⟩ := dedupSorted_sorted_nodup (sortBy LinOrd.le xs) (sortBy_sorted xs)
  apply sorted_eq_of_perm _ _ hs1 hs2
  apply List.perm_iff_count.mpr
  intro z
  have hiff : z ∈ xs.foldl (fun a x => insertUnique LinOrd.le x a) [] ↔
              z ∈ dedupSorted (sortBy LinOrd.le xs) := by
    rw [hmem1 z]
    simp only [List.not_mem_nil, false_or]
    -- `z ∈ dedupSorted (sortBy le xs) ↔ z ∈ xs`
    have hmem_dedup : ∀ ys : List α, z ∈ dedupSorted ys ↔ z ∈ ys := by
      intro ys
      induction ys with
      | nil => simp [dedupSorted]
      | cons a as iha =>
        cases as with
        | nil => simp [dedupSorted]
        | cons b bs =>
          unfold dedupSorted
          by_cases hab : a = b
          · subst hab; simp only [beq_self_eq_true, ↓reduceIte, iha, List.mem_cons]
            exact ⟨Or.inr, fun h => by rcases h with rfl | h'; exact Or.inl rfl; exact h'⟩
          · simp only [beq_false_of_ne hab, Bool.false_eq_true, ↓reduceIte, List.mem_cons, iha]
    rw [hmem_dedup]
    exact ((sortBy_perm LinOrd.le xs).mem_iff).symm
  by_cases hz : z ∈ xs.foldl (fun a x => insertUnique LinOrd.le x a) []
  · have hz2 := hiff.mp hz
    simp [List.Nodup.count hnd1, List.Nodup.count hnd2, hz, hz2]
  · have hz2 : z ∉ dedupSorted (sortBy LinOrd.le xs) := fun h => hz (hiff.mpr h)
    simp [List.Nodup.count hnd1, List.Nodup.count hnd2, hz, hz2]

theorem mem_foldUnique {α : Type} [DecidableEq α] [LinOrd α] (xs : List α) (z : α) :
    z ∈ foldUnique xs ↔ z ∈ xs := by
  unfold foldUnique
  have h := (foldl_insertUnique_inv xs [] trivial List.nodup_nil).2.2 z
  simpa using h

theorem foldUnique_nodup {α : Type} [DecidableEq α] [LinOrd α] (xs : List α) :
    (foldUnique xs).Nodup :=
  (foldl_insertUnique_inv xs [] trivial List.nodup_nil).2.1

def uniqueVerts (K : Complex4D) : List Nat  := foldUnique (K.flatMap pentVerts)
def uniqueEdges (K : Complex4D) : List Edge := foldUnique (K.flatMap pentEdges)
def uniqueTris  (K : Complex4D) : List Tri  := foldUnique (K.flatMap pentTris)
def uniqueTets  (K : Complex4D) : List Tet  := foldUnique (K.flatMap pentTets)

def fVector (K : Complex4D) : Nat × Nat × Nat × Nat × Nat :=
  ((uniqueVerts K).length, (uniqueEdges K).length, (uniqueTris K).length,
   (uniqueTets K).length, K.length)

def chi4 (K : Complex4D) : Int :=
  let (n0, n1, n2, n3, n4) := fVector K
  (n0 : Int) - (n1 : Int) + (n2 : Int) - (n3 : Int) + (n4 : Int)

def dsTet (K : Complex4D) : Prop :=
  2 * (uniqueTets K).length = 5 * K.length

def dsTri (K : Complex4D) : Prop :=
  (uniqueTris K).length + 4 = 2 * (uniqueVerts K).length + 2 * K.length

/-- Sum of `xs.count u` over all unique elements of a sorted list equals `xs.length`. -/
theorem sum_count_eq_length_aux {α : Type} [DecidableEq α] [LinOrd α] :
    ∀ (xs : List α), IsSorted LinOrd.le xs →
      ((dedupSorted xs).map (fun u => xs.count u)).sum = xs.length
  | [], _ => rfl
  | [x], _ => by simp [dedupSorted]
  | x :: y :: ys, ⟨hxy, hrest⟩ => by
    unfold dedupSorted
    by_cases heq : x = y
    · subst heq
      simp only [beq_self_eq_true, ↓reduceIte]
      have ih := sum_count_eq_length_aux (x :: ys) hrest
      -- `x` appears once in `dedupSorted (x :: ys)`, and every other element `u ≠ x` has same count in `x :: x :: ys` and `x :: ys`!
      -- Even simpler: prove by induction on `dedupSorted` count directly via `xs = replicate k x ++ rest`!
      -- Wait: let's prove cleanly via `count_cons` + `dedupSorted_head_eq`!
      have hhead : ∃ tl, dedupSorted (x :: ys) = x :: tl ∧ x ∉ tl := by
        -- Prove generally: for any sorted `a :: as`, `dedupSorted (a :: as) = a :: tl` with `∀ z ∈ tl, a ≠ z`!
        suffices ∀ (a : α) (as : List α), IsSorted LinOrd.le (a :: as) →
            ∃ tl, dedupSorted (a :: as) = a :: tl ∧ a ∉ tl by
          exact this x ys hrest
        intro a as
        induction as with
        | nil => intro _; exact ⟨[], rfl, by simp⟩
        | cons b bs ihb =>
          intro hs
          unfold dedupSorted
          by_cases hab : a = b
          · subst hab
            simp only [beq_self_eq_true, ↓reduceIte]
            exact ihb (isSorted_tail _ hs)
          · have habb : (a == b) = false := beq_false_of_ne hab
            simp only [habb, Bool.false_eq_true, ↓reduceIte]
            refine ⟨dedupSorted (b :: bs), rfl, ?_⟩
            intro hmem
            -- Every element of `dedupSorted (b :: bs)` is in `b :: bs`, hence `b ≤ z`, while `a < b`!
            have hmem_orig : ∀ {zs : List α} {z : α}, z ∈ dedupSorted zs → z ∈ zs := by
              intro zs
              induction zs with
              | nil => intro _ h; cases h
              | cons u us ihu =>
                cases us with
                | nil => intro z hz; simpa [dedupSorted] using hz
                | cons v vs =>
                  intro z hz
                  unfold dedupSorted at hz
                  by_cases huv : u = v
                  · subst huv
                    simp only [beq_self_eq_true, ↓reduceIte] at hz
                    exact List.mem_cons_of_mem u (ihu hz)
                  · simp only [beq_false_of_ne huv, Bool.false_eq_true, ↓reduceIte, List.mem_cons] at hz
                    rcases hz with rfl | hz'
                    · exact List.mem_cons_self
                    · exact List.mem_cons_of_mem u (ihu hz')
            have ha_in_b : a ∈ b :: bs := hmem_orig hmem
            simp only [List.mem_cons] at ha_in_b
            rcases ha_in_b with rfl | hm'
            · exact hab rfl
            · have hba : LinOrd.le b a = true := isSorted_head_le_all b bs (isSorted_tail _ hs) a hm'
              exact hab (LinOrd.le_antisymm a b hs.1 hba)
      rcases hhead with ⟨tl, htl, hnot⟩
      rw [htl] at ih ⊢
      simp only [List.map_cons, List.sum_cons, List.count_cons, beq_self_eq_true, ↓reduceIte] at ih ⊢
      have htl_eq : tl.map (fun u => (ys.count u + if (x == u) = true then 1 else 0) +
                                     if (x == u) = true then 1 else 0) =
                    tl.map (fun u => ys.count u + if (x == u) = true then 1 else 0) := by
        apply List.map_congr_left
        intro u hu
        have hne : x ≠ u := fun h => hnot (h ▸ hu)
        simp [beq_false_of_ne hne]
      rw [htl_eq]
      simp only [List.length_cons] at ih ⊢
      omega
    · have hneq : (x == y) = false := beq_false_of_ne heq
      simp only [hneq, Bool.false_eq_true, ↓reduceIte, List.map_cons, List.sum_cons]
      have ih := sum_count_eq_length_aux (y :: ys) hrest
      have hx_not_yys : x ∉ y :: ys := by
        intro hmem
        simp only [List.mem_cons] at hmem
        rcases hmem with rfl | hm'
        · exact heq rfl
        · have hyx : LinOrd.le y x = true := isSorted_head_le_all y ys hrest x hm'
          exact heq (LinOrd.le_antisymm x y hxy hyx)
      have hx_cnt : (x :: y :: ys).count x = 1 := by
        rw [List.count_cons_self, List.count_eq_zero.mpr hx_not_yys]
      have hmem_orig : ∀ {zs : List α} {z : α}, z ∈ dedupSorted zs → z ∈ zs := by
        intro zs
        induction zs with
        | nil => intro _ h; cases h
        | cons u us ihu =>
          cases us with
          | nil => intro z hz; simpa [dedupSorted] using hz
          | cons v vs =>
            intro z hz
            unfold dedupSorted at hz
            by_cases huv : u = v
            · subst huv; simp only [beq_self_eq_true, ↓reduceIte] at hz
              exact List.mem_cons_of_mem u (ihu hz)
            · simp only [beq_false_of_ne huv, Bool.false_eq_true, ↓reduceIte, List.mem_cons] at hz
              rcases hz with rfl | hz'
              · exact List.mem_cons_self
              · exact List.mem_cons_of_mem u (ihu hz')
      have hmap_eq : (dedupSorted (y :: ys)).map (fun u => (x :: y :: ys).count u) =
                     (dedupSorted (y :: ys)).map (fun u => (y :: ys).count u) := by
        apply List.map_congr_left
        intro u hu
        have hu_mem : u ∈ y :: ys := hmem_orig hu
        have hne : u ≠ x := fun h => hx_not_yys (h ▸ hu_mem)
        simp [List.count_cons, beq_false_of_ne (Ne.symm hne)]
      rw [hx_cnt, hmap_eq, ih]
      simp [Nat.add_comm]

theorem mem_dedupSorted_iff {α : Type} [DecidableEq α] (z : α) :
    ∀ xs : List α, z ∈ dedupSorted xs ↔ z ∈ xs
  | [] => by simp [dedupSorted]
  | [x] => by simp [dedupSorted]
  | x :: y :: ys => by
    unfold dedupSorted
    by_cases hxy : x = y
    · subst hxy
      simp only [beq_self_eq_true, ↓reduceIte, mem_dedupSorted_iff z (x :: ys), List.mem_cons]
      constructor
      · intro h; exact Or.inr h
      · intro h; rcases h with rfl | h'; exact Or.inl rfl; exact h'
    · simp only [beq_false_of_ne hxy, Bool.false_eq_true, ↓reduceIte, List.mem_cons,
                 mem_dedupSorted_iff z (y :: ys)]

theorem flatMap_pentTets_length : ∀ K : Complex4D, (K.flatMap pentTets).length = 5 * K.length
  | [] => rfl
  | p :: ps => by
    rw [List.flatMap_cons, List.length_append, pentTets_length, flatMap_pentTets_length ps, List.length_cons]
    omega

theorem sum_map_const {α : Type} (c : Nat) : ∀ xs : List α, (xs.map (fun _ => c)).sum = c * xs.length
  | [] => by simp
  | _ :: xs => by
    simp only [List.map_cons, List.sum_cons, List.length_cons, sum_map_const c xs, Nat.mul_succ]
    omega

/-- Universal Double-Counting Theorem (4D Dehn–Sommerville Face-Pairing Identity):
    For EVERY closed 4-pseudomanifold `K` (of arbitrary size `N4`),
    `2 * N3 = 5 * N4` holds identically! -/
theorem closed4_double_counting (K : Complex4D) (hM : IsClosed4Pseudomanifold K) :
    dsTet K := by
  unfold dsTet uniqueTets
  rw [foldUnique_eq_sortDedup]
  unfold sortDedup
  let allT := K.flatMap pentTets
  let sortedT := sortBy LinOrd.le allT
  have hperm : sortedT.Perm allT := sortBy_perm LinOrd.le allT
  have hsum := sum_count_eq_length_aux sortedT (sortBy_sorted allT)
  have hlen : sortedT.length = 5 * K.length := by
    rw [hperm.length_eq]
    exact flatMap_pentTets_length K
  have hconst : (dedupSorted sortedT).map (fun u => sortedT.count u) =
                (dedupSorted sortedT).map (fun _ => 2) := by
    apply List.map_congr_left
    intro u hu
    have hu_mem : u ∈ sortedT := (mem_dedupSorted_iff u sortedT).mp hu
    have hu_all : u ∈ allT := hperm.subset hu_mem
    have hcnt_eq : sortedT.count u = tetIncidence K u := hperm.count_eq u
    have hpos : 0 < tetIncidence K u := List.count_pos_iff.mpr hu_all
    rcases hM.2.2.2 u with h0 | h2
    · omega
    · rw [hcnt_eq, h2]
  rw [hconst, sum_map_const 2] at hsum
  show 2 * (dedupSorted sortedT).length = 5 * K.length
  omega

end Pachner4D
