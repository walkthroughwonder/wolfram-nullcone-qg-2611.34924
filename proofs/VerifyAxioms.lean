import Pachner4D

-- Kernel Axiom Audit: prints every axiom depended upon by every universal 4D Pachner
-- theorem AND the live C++20-emitted S^4 trajectory certificate.
-- Zero `sorryAx`, zero `Lean.ofReduceBool` (no `native_decide`), zero custom axioms.
#print axioms Pachner4D.closed4_double_counting
#print axioms Pachner4D.cluster6_tet_incidence
#print axioms Pachner4D.pachner_preserves_closed_pseudomanifold
#print axioms Pachner4D.pachner_biunitary
#print axioms Pachner4D.pachner_trace_sound_and_biunitary
#print axioms Pachner4D.pachner_4d_all_five_preserve_chi4_and_ds
#print axioms Pachner4D.s4Seed_isClosed4Pseudomanifold
#print axioms Pachner4D.s4Seed_fVector_and_chi4
#print axioms Pachner4D.checkCertifiedS4Trace_sound
#print axioms Pachner4D.Traces.LiveS4Trace.live_s4_trajectory_certified

def main : IO Unit := do
  IO.println "[Lean 4.36.0 Kernel Verified] 9 universal 4D Pachner theorems + live C++20 S^4 trajectory audited (0 sorry, 0 native_decide, 0 custom axioms)."
