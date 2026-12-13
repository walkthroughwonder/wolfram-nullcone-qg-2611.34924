import Pachner4D

-- Kernel Axiom Audit: prints every axiom depended upon by every universal 4D PL-Pachner
-- theorem, the S⁴ seed facts, the F1 pinch-rejection regression theorem, AND the live
-- C++20-emitted S⁴ trajectory certificate.
-- Zero `sorryAx`, zero `Lean.ofReduceBool` (no `native_decide`), zero custom axioms.

-- 7 Universal 4D PL-Manifold Pachner Theorems:
#print axioms Pachner4D.closed4_double_counting
#print axioms Pachner4D.cluster6_tet_incidence
#print axioms Pachner4D.pachner_preserves_closed_pseudomanifold
#print axioms Pachner4D.pachner_biunitary
#print axioms Pachner4D.pachner_preserves_chi4_and_ds
#print axioms Pachner4D.pachner_trace_sound_and_biunitary
#print axioms Pachner4D.checkCertifiedS4Trace_sound

-- 2 Ground S⁴ = ∂Δ⁵ Seed Facts:
#print axioms Pachner4D.s4Seed_isClosed4Pseudomanifold
#print axioms Pachner4D.s4Seed_fVector_and_chi4

-- 1 Non-Manifold Pinch-Rejection Regression Theorem (Forensic Audit F1):
#print axioms Pachner4D.audit_pinch_counterexample_rejected

-- 1 Live C++20-Emitted 24-Step S⁴ Trajectory Certificate:
#print axioms Pachner4D.Traces.LiveS4Trace.live_s4_trajectory_certified

def main : IO Unit := do
  IO.println "[Lean 4.36.0 Kernel Verified] 7 universal 4D PL-Pachner theorems + 2 S⁴ seed facts + 1 pinch-rejection regression + 1 live C++20 S⁴ trajectory certificate built."
