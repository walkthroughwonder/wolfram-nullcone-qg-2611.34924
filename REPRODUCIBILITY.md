# Reproducibility & Formal Verification Guide (`v16.0.0` — Tier IV Grand Finale)

This repository provides a complete, self-contained reproducibility capsule for all **17 phases** of *Null-Cone Algebraic Quantum Gravity in the Wolfram Model* (analyzing Venkatesa Chandrasekaran, `arXiv:2611.34924`).

- **Author:** Edwin Rosero (`edwinrosero@gmail.com`) — interactive research & engineering collaboration with Google Gemini 4
- **Concept Zenodo DOI (always resolves to latest):** `https://doi.org/10.5281/zenodo.24602840`

---

## 1. One-Command Verification (`reproduce_all.sh`)

Run the fast verification harness (~15–30 seconds on a modern laptop) to verify the Lean 4.36.0 proof kernel, compile all 9 ISO C++20 simplicial engines, validate all archived JSON datasets, and regenerate `sha256_manifest.txt`:

```bash
bash reproduce_all.sh --verify-fast
```

To keep the workspace free of `.lake/` build artifacts after Lean verification:

```bash
bash reproduce_all.sh --verify-fast --clean-lake
```

To additionally re-execute all 9 C++20 engines from scratch (multi-threaded; ~15–45 minutes depending on CPU cores):

```bash
bash reproduce_all.sh --full
```

---

## 2. Independent Lean 4.36.0 Kernel Audit (`lean4_proofs/`)

The Lean 4 proof library has **zero external dependencies** (no Mathlib download required) and compiles from cold cache in `< 2 seconds`:

```bash
cd lean4_proofs
lake clean
lake build
lake exe verify_axioms
```

Expected audit verdict:
- **28 theorems** kernel-checked across 4 modular files (`AxiomsDaggerSMC.lean`, `FocusingClockUV.lean`, `CompactResolventFiniteness.lean`, `HubbleNoGoAndTopology.lean`).
- **0 `sorry`** and **0 custom axioms** (`#print axioms` prints only `[]`, `[propext, Quot.sound]`, or `[propext, Classical.choice, Quot.sound]`).
- **Scope note:** The Lean 4 library formalizes the exact discrete, algebraic, and combinatorial cores of Theorems 3.1, 6.1, 6.2, and 9.1, topological Pachner invariants ($\Delta\chi = 0$, $b_1(S^*) = s+1$), and exact 1-loop rational anomaly identities rather than continuum PDE measure theory.

---

## 3. Multi-Threaded C++20 Engine Suite (`v3_pachner_hunt/*.cpp`)

All 9 engines compile cleanly with any ISO C++20 compiler (`g++ >= 11` or `clang++ >= 14`):

```bash
c++ -O3 -std=c++20 -pthread v3_pachner_hunt/<engine>.cpp -o /tmp/<engine>
```

For Python scripts that call dense linear algebra (`numpy.linalg.eigh` / `scipy.linalg.eigh`), set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` to avoid BLAS thread contention on Apple Silicon / OpenBLAS hosts.

---

## 4. Archival Container Recipe (`Dockerfile`)

An archival Ubuntu 24.04 `Dockerfile` is included for Linux container hosts:

```bash
docker build -t wolfram-nullcone-qg:v16 .
docker run --rm wolfram-nullcone-qg:v16
```

*(Note: `Dockerfile` is supplied as a standard archival build recipe; host verification on macOS arm64 was performed natively via `bash reproduce_all.sh --verify-fast --clean-lake`.)*

---

## 5. Peer-Reviewed Journal Submission Suite (`journal_papers/`)

Four modular, self-contained LaTeX manuscripts targeting distinct venues are included under `journal_papers/`:
1. `paper1_cqg_pachner_spin2_grav.tex` (*Classical and Quantum Gravity*)
2. `paper2_jhep_nullcone_sen_page_wormholes.tex` (*Journal of High Energy Physics*)
3. `paper3_prd_asymptotic_safety_cosmology_sm.tex` (*Physical Review D*)
4. `paper4_complex_systems_wolfram_lean4.tex` (*Complex Systems*)

Each compiles directly against `../references.bib` and `../figures/print/*.png`.

---

## 6. Cryptographic Integrity (`sha256_manifest.txt`)

Verify file integrity on Linux (`sha256sum -c sha256_manifest.txt`) or macOS (`shasum -a 256 -c sha256_manifest.txt`).
