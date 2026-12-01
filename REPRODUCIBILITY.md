# Reproducibility & Formal Verification Guide (`v17.1.0` — True-4D Core & Specialist-Referee Deep-Audit Edition)

This repository provides a self-contained, audit-hardened reproducibility capsule for *Null-Cone Algebraic Quantum Gravity in the Wolfram Model* (analyzing Venkatesa Chandrasekaran, `arXiv:2611.34924`). For the complete 14-module verified non-circular core table, `v17.1.0` specialist-referee deep verification error budgets (`18A`–`18D`), `v16.1.0`–`v17.0.0` code/figure/prose audits, explicit retractions, and dimensionality/scope relabeling, see [`AUDIT_AND_ERRATA.md`](AUDIT_AND_ERRATA.md).

- **Author:** Edwin Rosero (`edwinrosero@gmail.com`) — interactive research & engineering collaboration with Google Gemini 4
- **Concept Zenodo DOI (always resolves to latest):** `https://doi.org/10.5281/zenodo.24602840`

---

## 1. One-Command Verification (`reproduce_all.sh`)

Run the fast verification harness (~20–35 seconds on a modern laptop) to verify the Lean 4.36.0 finite-check suite (`28/28`), compile all **12 ISO C++20 engines** with `-Wall -Wextra` (zero warnings), validate all **38 archived JSON datasets** plus **18/18 Phase 18 True-4D gates** and **`v17.1.0` specialist deep-audit gates** (`18A` 4/5 strict & 5/5 1σ-JK, `18B` 5/5, `18C` 6/6, `18D` 5/5), and **verify** (read-only) every digest in `sha256_manifest.txt`:

```bash
bash reproduce_all.sh --verify-fast
```

To clean `lean4_proofs/.lake` after verification:

```bash
bash reproduce_all.sh --verify-fast --clean-lake
```

To re-execute all **12 compiled C++20 engines** (including Phase 18's `wolfram_pachner_4d_true --smoke`, `wolfram_schwarzschild_multispin`, and `wolfram_pachner_4d_deep_audit --smoke`) with validated CLI flags into an isolated temporary output directory:

```bash
bash reproduce_all.sh --full
```

To reproduce the four Phase 18 (`v17.0.0`) True-4D Core modules and the `v17.1.0` deep specialist-referee audits directly from source:

```bash
# Exp 18A: True 4D S^4 Pachner Engine (all 5 moves, 19 runs, ~28 s)
c++ -O3 -std=c++20 -Wall -Wextra -Wpedantic -pthread v3_pachner_hunt/wolfram_pachner_4d_true.cpp -o /tmp/p4d
/tmp/p4d /tmp/p18_out

# Exp 18B: Multi-Spin 4D Schwarzschild P2-FEM Richardson Heat Kernel (~3 min total for 4 meshes)
c++ -O3 -std=c++20 -Wall -Wextra -Wpedantic -pthread v3_pachner_hunt/wolfram_schwarzschild_multispin.cpp -o /tmp/ms4d
for n in 80 160; do /tmp/ms4d schw $n 2.2 3.0 850 20 16 /tmp/p18_out/exp18b_schw_n${n}.json; /tmp/ms4d flat $n 2.2 3.6 850 20 16 /tmp/p18_out/exp18b_flat_n${n}.json; done
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 v3_pachner_hunt/exp18b_multispin_analyze.py /tmp/p18_out

# Exp 18C: 4D Non-Abelian SU(2) BPST Instantons & 4D Overlap Index (~87 s)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 v3_pachner_hunt/exp18c_bpst_4d_overlap.py /tmp/p18_out

# Exp 18D: Exact 4D Kerr Teukolsky & Sasaki-Nakamura Spin-2 Audit (~41 s)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 v3_pachner_hunt/exp18d_kerr_teukolsky_exact.py /tmp/p18_out

# Unified 18-Gate Audit & Figure 24 (dark + print)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 v3_pachner_hunt/phase18_true4d_orchestrator.py v3_pachner_hunt

# v17.1.0 Deep Specialist-Referee Stress Test & Figure 25 (dark + print)
c++ -O3 -std=c++20 -Wall -Wextra -Wpedantic -pthread v3_pachner_hunt/wolfram_pachner_4d_deep_audit.cpp -o /tmp/p4d_deep
/tmp/p4d_deep /tmp/p18_deep                                                           # 16 unbinned trajectories (~150 s)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 v3_pachner_hunt/exp18a_deep_statmech_audit.py /tmp/p18_deep
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 v3_pachner_hunt/exp18b_deep_3mesh_audit.py /tmp/p18_deep
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 v3_pachner_hunt/exp18c_deep_zolotarev_audit.py /tmp/p18_deep
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 v3_pachner_hunt/exp18d_deep_nollert_sn_audit.py /tmp/p18_deep
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 v3_pachner_hunt/phase18_deep_audit_figure.py v3_pachner_hunt
```

Maintainer-only manifest regeneration (never run automatically during `--verify-fast`):

```bash
bash reproduce_all.sh --verify-fast --update-manifest --clean-lake
```

---

## 2. Independent Lean 4.36.0 Audit (`lean4_proofs/`)

The Lean 4 package has **zero external dependencies** (no Mathlib download required) and compiles from cold cache in `< 2 seconds`:

```bash
cd lean4_proofs
lake clean
lake build
lake exe verify_axioms
```

Expected audit verdict:
- **28 theorems** kernel-checked across 4 modular files (`AxiomsDaggerSMC.lean`, `FocusingClockUV.lean`, `CompactResolventFiniteness.lean`, `HubbleNoGoAndTopology.lean`).
- **0 `sorry`** and **0 custom axioms** (`#print axioms` prints only `[]`, `[propext, Quot.sound]`, or `[propext, Classical.choice, Quot.sound]`).
- **Scope note:** These 28 theorems are machine-checked **finite algebraic, combinatorial, and rational-arithmetic consistency checks** (corrected in `v16.1.0` for MSSM `N_S = 98` real scalars $\implies B_1 = +111$ and matched microcanonical Sen-vs-LQG split `167/90`), NOT formal proofs of continuum quantum gravity or infinite-dimensional PDE measure theory.

---

## 3. Multi-Threaded C++20 Engine Suite (`v3_pachner_hunt/*.cpp`)

All **12 engines** compile warning-free with any ISO C++20 compiler (`g++ >= 11` or `clang++ >= 14`):

```bash
c++ -O3 -std=c++20 -Wall -Wextra -pthread v3_pachner_hunt/<engine>.cpp -o /tmp/<engine>
```

For Python scripts that call dense linear algebra (`numpy.linalg.eigh` / `scipy.linalg.eigh`), set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` to avoid BLAS thread contention on Apple Silicon / OpenBLAS hosts.

---

## 4. Archival Container Recipe (`Dockerfile`)

An archival Ubuntu 24.04 `Dockerfile` (including `g++`, `numpy`, `scipy`, `matplotlib`, `mpmath`, `networkx`, `sympy`, and Lean `v4.36.0`) is included for Linux container hosts:

```bash
docker build -t wolfram-nullcone-qg:v16.1 .
docker run --rm wolfram-nullcone-qg:v16.1
```

*(Note: `Dockerfile` is supplied as an archival Linux build recipe; host verification on macOS arm64 was performed natively via `bash reproduce_all.sh --verify-fast --clean-lake`.)*

---

## 5. Modular LaTeX Manuscripts (`journal_papers/`)

Four modular, audit-hardened LaTeX manuscripts in `journal_papers/` compile directly against `../references.bib` and `../figures/print/*.png`, with all numerical values verified against archived JSON datasets:
1. `paper1_cqg_pachner_spin2_grav.tex` (*Classical and Quantum Gravity*)
2. `paper2_jhep_nullcone_sen_page_wormholes.tex` (*Journal of High Energy Physics*)
3. `paper3_prd_asymptotic_safety_cosmology_sm.tex` (*Physical Review D*)
4. `paper4_complex_systems_wolfram_lean4.tex` (*Complex Systems*)

---

## 6. Cryptographic Integrity (`sha256_manifest.txt`)

Verify file integrity independently on Linux (`sha256sum -c sha256_manifest.txt`) or macOS (`shasum -a 256 -c sha256_manifest.txt`).
