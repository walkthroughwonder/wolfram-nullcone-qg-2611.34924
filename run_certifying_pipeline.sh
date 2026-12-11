#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.elan/bin:$PATH"
ROOT="$(cd "$(dirname "$0")" && pwd)"

echo "=== [1/4] Building C++20 4D Pachner Certifier (-O3 -std=c++20 -Wall -Wextra) ==="
mkdir -p "$ROOT/proofs/Pachner4D/Traces"
c++ -O3 -std=c++20 -Wall -Wextra \
  "$ROOT/implementations/pachner_4d_certifier.cpp" \
  -o "$ROOT/implementations/pachner_4d_certifier"

echo "=== [2/4] Executing live 4D Pachner trajectory from specifications/pachner_4d_s4.spec.json ==="
"$ROOT/implementations/pachner_4d_certifier" \
  "$ROOT/specifications/pachner_4d_s4.spec.json" \
  "$ROOT/specifications/live_s4_trace.cert.json" \
  "$ROOT/proofs"

echo "=== [3/4] Lean 4.36.0 kernel verification of Pachner4D + LiveS4Trace ==="
cd "$ROOT/proofs"
OUT="$(lake build 2>&1)"
echo "$OUT"
if echo "$OUT" | grep -E "sorryAx|Lean\.ofReduceBool|Lean\.trustCompiler"; then
  echo "AUDIT FAILED: forbidden axiom detected in proofs/!" >&2
  exit 1
fi
./.lake/build/bin/VerifyAxioms

echo "=== [4/4] Regression check on existing lean4_proofs/ (28 WolframNullCone theorems) ==="
cd "$ROOT/lean4_proofs"
OUT2="$(lake build 2>&1)"
echo "$OUT2"
if echo "$OUT2" | grep -E "sorryAx|Lean\.ofReduceBool|Lean\.trustCompiler"; then
  echo "AUDIT FAILED: forbidden axiom detected in lean4_proofs/!" >&2
  exit 1
fi
./.lake/build/bin/verify_axioms

echo "=== ALL 4D PACHNER + WOLFRAM NULL-CONE CHECKS PASSED (0 sorry, 0 native_decide, 0 custom axioms) ==="
