#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.elan/bin:$PATH"
ROOT="$(cd "$(dirname "$0")" && pwd)"

audit_lean_project() {
  local proj_dir="$1"
  local verify_file="$2"
  local expected_min="$3"
  local label="$4"

  echo "  -> Source escape-hatch scan in $label ($proj_dir)..."
  python3 - "$proj_dir" <<'PY'
import pathlib, re, sys

root = pathlib.Path(sys.argv[1])
patterns = [
    ("sorry", re.compile(r"\bsorry\b")),
    ("admit", re.compile(r"\badmit\b")),
    ("axiom", re.compile(r"\baxiom\b")),
    ("native_decide", re.compile(r"\bnative_decide\b")),
    ("unsafe", re.compile(r"\bunsafe\b")),
    ("partial", re.compile(r"\bpartial\b")),
    ("implemented_by", re.compile(r"implemented_by")),
    ("extern", re.compile(r"@\[[^\]]*extern")),
    ("opaque", re.compile(r"\bopaque\b")),
]
hits = []
for p in sorted(root.rglob("*.lean")):
    if ".lake" in p.parts:
        continue
    in_block = False
    for lineno, raw in enumerate(p.read_text().splitlines(), 1):
        line = raw
        if in_block:
            if "-/" in line:
                line = line.split("-/", 1)[1]
                in_block = False
            else:
                continue
        while "/-" in line:
            pre, rest = line.split("/-", 1)
            if "-/" in rest:
                line = pre + rest.split("-/", 1)[1]
            else:
                line = pre
                in_block = True
                break
        code = line.split("--", 1)[0]
        code = re.sub(r'"(?:\\.|[^"\\])*"', '""', code)
        if not code.strip():
            continue
        for name, rx in patterns:
            if rx.search(code):
                hits.append(f"{p.relative_to(root)}:{lineno}: forbidden `{name}` -> {raw.strip()}")

if hits:
    print("ESCAPE-HATCH SCAN FAILED:", file=sys.stderr)
    for h in hits:
        print("  " + h, file=sys.stderr)
    sys.exit(1)
print(f"  [OK] Source scan clean across {sum(1 for p in root.rglob('*.lean') if '.lake' not in p.parts)} .lean files.")
PY

  echo "  -> Uncached strict-allowlist kernel axiom audit in $label (lake env lean $verify_file)..."
  (
    cd "$proj_dir"
    local dump
    dump="$(lake env lean "$verify_file" 2>&1)"
    echo "$dump"
    AUDIT_DUMP="$dump" python3 - "$expected_min" <<'PY'
import os, re, sys

expected_min = int(sys.argv[1])
allowed = {"propext", "Classical.choice", "Quot.sound"}

# Re-join Lean pretty-printer line wraps (each #print axioms entry starts with a single quote `'`)
records = []
for raw in os.environ["AUDIT_DUMP"].splitlines():
    s = raw.strip()
    if not s:
        continue
    if s.startswith("'") or s.startswith("warning:") or s.startswith("error:"):
        records.append(s)
    elif records:
        records[-1] += " " + s
    else:
        records.append(s)

thm_count = 0
bad = []
rx_deps = re.compile(r"^'([^']+)' depends on axioms: \[([^\]]*)\]$")
rx_none = re.compile(r"^'([^']+)' does not depend on any axioms$")

for line in records:
    if line.startswith("warning:") or line.startswith("error:"):
        bad.append(f"Lean diagnostic: {line}")
        continue
    m = rx_deps.match(line)
    if m:
        thm_count += 1
        thm, ax_str = m.group(1), m.group(2)
        axs = [a.strip() for a in ax_str.split(",") if a.strip()]
        disallowed = [a for a in axs if a not in allowed]
        if disallowed:
            bad.append(f"{thm}: disallowed axioms {disallowed}")
        continue
    m0 = rx_none.match(line)
    if m0:
        thm_count += 1
        continue
    bad.append(f"Unrecognized audit line: {line}")

if thm_count < expected_min:
    bad.append(f"Expected at least {expected_min} audited theorems, got {thm_count} (cache-blind or missing #print axioms!)")

if bad:
    print("STRICT AXIOM ALLOWLIST AUDIT FAILED:", file=sys.stderr)
    for b in bad:
        print("  " + b, file=sys.stderr)
    sys.exit(1)

print(f"  [OK] Strict allowlist passed: {thm_count}/{expected_min} theorems audited, all axioms ⊆ {{propext, Classical.choice, Quot.sound}}.")
PY
  )
}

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
(cd "$ROOT/proofs" && lake build && ./.lake/build/bin/VerifyAxioms)
audit_lean_project "$ROOT/proofs" "VerifyAxioms.lean" 11 "proofs (Pachner4D)"

echo "=== [4/4] Regression check on existing lean4_proofs/ (28 WolframNullCone theorems) ==="
(cd "$ROOT/lean4_proofs" && lake build && ./.lake/build/bin/verify_axioms)
audit_lean_project "$ROOT/lean4_proofs" "VerifyAxioms.lean" 28 "lean4_proofs (WolframNullCone)"

echo "=== ALL 4D PACHNER (11) + WOLFRAM NULL-CONE (28) CHECKS PASSED (39/39 strict-allowlist clean) ==="
