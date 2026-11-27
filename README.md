# Null-Cone Algebraic Quantum Gravity in the Wolfram Model (`v2.0.0`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24602840.svg)](https://doi.org/10.5281/zenodo.24602840)

**Categorical $\dagger$-SMC Realization, Analytical Repairs, Curved 4D Discrete Gravity, and 4D Spin-2 Screening for Chandrasekaran ([arXiv:2611.34924](https://arxiv.org/abs/2611.34924))**

> **Zenodo Concept DOI:** [`10.5281/zenodo.24602840`](https://doi.org/10.5281/zenodo.24602840) &nbsp;|&nbsp; **Compiled v2.0 Paper (PDF):** [`wolfram_nullcone_2611_34924.pdf`](wolfram_nullcone_2611_34924.pdf) &nbsp;|&nbsp; **LaTeX:** [`paper.tex`](paper.tex) &nbsp;|&nbsp; **Phase-1 Suite:** [`run_all_simulations.py`](run_all_simulations.py) &nbsp;|&nbsp; **Phase-2 Suite:** [`run_v2_sprints.py`](run_v2_sprints.py) &nbsp;|&nbsp; **Wolfram Language:** [`wolfram_nullcone_formalization.wl`](wolfram_nullcone_formalization.wl)

This repository contains the complete **v2.0.0** working paper, Overleaf-ready LaTeX source, reproducible Python & Wolfram Language simulation suites, and all seven publication figures formalizing, auditing, repairing, and extending Venkatesa Chandrasekaran's *"An algebraic quantization of gravity from the null cone"* (`arXiv:2611.34924`, submitted 25 Nov 2026) within the **Wolfram Physics Project**.

---

## What's New in `v2.0.0` (Phase-2 Sprints A, B, and C)

### Sprint A — Analytical Repairs to `arXiv:2611.34924` & Capped Interior Discovery (Section 6, Fig. 5)
- **Audit #1 CLOSED (Theorem 6.1):** Relationally smearing the shear with corner-area Planck resolution $k_s = \kappa\sqrt{s}$ yields a **strictly positive, UV-finite, $s$-independent** vacuum focusing expectation $\langle\widehat{\Xi}_s^{\mathrm{smear}}(1)\rangle \to \kappa^2/8$ ($0.03125$ at $\kappa=0.5$; full nonlinear MC $0.031237$ at $s=1000$, tail exceedance `0.0000` vs. un-smeared `1.0000`).
- **Audit #2 CLOSED (Theorem 6.2):** The 4D coupled radial-angular graviton focusing operator has **strictly compact resolvent**, proving $\dim\mathcal{H}_{\mathscr{D}} < \infty$ directly **without non-trace-class $r$-cycles**, with exact Berezin–Lieb entropy scaling $\log d_{\mathrm{rad}}(s) \approx 2.15\,s^{3/4} < S_{\mathrm{BH}} = s$ ($\log d_{\mathrm{rad}}(5000) \le 1{,}236.13 \ll 5{,}000$; fitted exponents `0.7662` spherical, `0.7604` light-front).
- **Audit #3 RESOLVED + NEW DISCOVERY:** Variationally exact Sturm–Liouville spectral audit on the capped Schwarzschild interior $r \in [\epsilon r_h, r_h]$ confirms $l=1$ vector ghosts ($\lambda_{\min} \ge 0.1838$) and $l=2$ even Zerilli modes ($\lambda_{\min} \ge 0.2068$) are strictly lifted ($>0$) and smooth cap determinants cancel to $3.41\times 10^{-13}$, **while discovering a supercritical Hardy cap bound** on odd-parity $l=2$ Regge–Wheeler modes ($V_{\mathrm{RW}}(y) \sim -3/(4y^2) < -1/(4y^2)$): exact zero modes cross at **$\epsilon_c^{\mathrm{Dir}} = 0.0437\,r_h$** (Dirichlet) and **$\epsilon_c^{\mathrm{Neu}} = 0.3610\,r_h$** (Neumann), turning BKL-tachyonic below $\epsilon_c$.

### Sprint B — True Curved 4D Discrete Gravity & $\mathrm{ER}=\mathrm{EPR}$ (Section 7, Fig. 6)
- **Exact Curved 4D Vacuum Gravitational pp-Wave Causal Set:** Covariant sprinkling ($\sqrt{-g}\equiv 1$, $R_{ab}\equiv 0$) via closed-form curved Synge world function recovers $d_{\mathrm{MM}}(A) \in [3.870, 4.010]$, corner Weyl anisotropy matching $\sqrt{\tanh(\sqrt{A}L)/\tan(\sqrt{A}L)}$ to **2.03% mean error**, and monotonic Raychaudhuri focusing clock delay (`1.0001` to `1.0062` vs. exact `1.0000` to `1.0054`).
- **Discrete Causal-Set Sorkin–Johnston Corner Boost:** Pure poset-derived $W_{\mathrm{SJ}}$ from $i\Delta = \frac{i}{2}(C - C^T)$ ($N=1{,}600$, 10 seeds) tracks Chandrasekaran's $4e^\eta/(1+e^\eta)^2$ boost law to **`RMSE = 0.0741`** (4D poset null Hadamard: **`RMSE = 0.0165`**).
- **Bipartite $\mathrm{ER}=\mathrm{EPR}$ Area-Focusing Correlator:** Two completely disconnected Hartle–Hawking horizons reproduce the connected-horizon $(u_L+u_R)^{-4}$ law for both symmetric ($u_L/u_R=1.0$) and asymmetric ($u_L/u_R=2.5$) cuts with exact slope **`-4.000000`** and max relative error **`1.60e-15`**.

### Sprint C — `wolfram-nullcone-bench`, Bi-Unitary Lifting & ZX Verification (Section 8, Fig. 7)
- **16-Rule 4D Spin-2 Screen (`wolfram-nullcone-bench`):** Screens 16 binary/ternary/quaternary DPO rules using a coordinate-free ADM spectral metric-velocity split into spin-2 traceless Weyl shear ($f_{\mathrm{Weyl}}$) vs. spin-0 isotropic breathing. Three rules hit $d_{\mathrm{MM}} \in [3.947, 4.091]$ (`R15_ShearQuad`: $d_{\mathrm{MM}}=3.977, f_{\mathrm{Weyl}}=0.659$; `R06_Bridge3D`: $d_{\mathrm{MM}}=3.947, \bar{\kappa}=-0.031, C_{\mathrm{CI}}=0.209$), mapping the exact Pareto frontier while honestly leaving simultaneous $d_{\mathrm{MM}}\approx 4, C_{\mathrm{CI}}\to 1, \bar{\kappa}\approx 0, f_{\mathrm{Weyl}}>0.85$ as the open evolutionary target.
- **Constructive Sz.-Nagy Bi-Unitary DPO Lifting ($U(38)$) & Executable ZX Engine:** Lifts the concrete non-unitary $B_4$ branchial matrix ($d=19$, non-unitarity `192.271`) into $U(38)$ (unitarity error `1.36e-14`), extracts $\widehat{H}_\tau \ge 0$ via complex Schur logarithm (`2.89e-14` reconstruction, `2.02e-14` Stone composition, `4.50e-15` Euclidean semigroup), and verifies Buchholz–Fredenhagen factorization (`1.04e-15`), reflection positivity (`8.88e-15`), Wick thermal gluing (`2.97e-16`), and $n=2$ replica purity $R(2)=0.25056815$ (`5.55e-17`).

---

## Visual Summary (All 7 Reproducible Figures)

### Phase-2 Figures (New in `v2.0.0`)

#### Figure 5 — Sprint A: Relational Clock Smearing, Compact-Resolvent Bound, and Capped Schwarzschild Interior Spectrum
![Figure 5](figures/dark/fig5_sprint_a_repairs.png)

#### Figure 6 — Sprint B: Exact Curved 4D pp-Wave Causal Set, Sorkin–Johnston Boost, and $\mathrm{ER}=\mathrm{EPR}$ Focusing
![Figure 6](figures/dark/fig6_sprint_b_curved_4d.png)

#### Figure 7 — Sprint C: 16-Rule 4D Spin-2 Screen, Bi-Unitary Sz.-Nagy DPO Lifting, and ZX-Calculus Verification
![Figure 7](figures/dark/fig7_sprint_c_spin2_zx.png)

### Phase-1 Baseline Figures (`v1.0.x`)

#### Figure 1 — 4D Poisson Alexandrov Diamond, Causal-Chain Depth, and DPO Branchial Graph
![Figure 1](figures/dark/fig1_alexandrov_diamond_and_branchial.png)

#### Figure 2 — Discrete Raychaudhuri Shear Clock & Wigner UV Blowup (Audit #1)
![Figure 2](figures/dark/fig2_raychaudhuri_clock_and_wigner_audit.png)

#### Figure 3 — Nonperturbative $\mathrm{Li}_2(e^{-2i/s})/(2s^2)$ vs. Perturbative $\log N$ UV Transition
![Figure 3](figures/dark/fig3_li2_uv_finiteness_transition.png)

#### Figure 4 — Thermal Self-Tuning ($q = 257/302$, Sen $+106/45$) & Cyclic-Exhaustion Sign Flip (Audit #2)
![Figure 4](figures/dark/fig4_sen_one_loop_and_cycle_audit.png)

---

## Quick Reproduction

```bash
# Phase-1 baseline benchmarks (Figures 1-4 + results_summary.json)
python3 run_all_simulations.py --theme print --outdir figures/print --dpi 300
python3 run_all_simulations.py --theme dark  --outdir figures/dark  --dpi 180

# Phase-2 Sprints A, B, and C (Figures 5-7 + v2_sprints_summary.json)
python3 run_v2_sprints.py --theme print --outdir figures/print --dpi 300 --json-out v2_sprints_summary.json
python3 run_v2_sprints.py --theme dark  --outdir figures/dark  --dpi 180 --json-out ""

# Wolfram Language package (Mathematica / Wolfram Engine)
wolframscript -file wolfram_nullcone_formalization.wl
```

---

## Author & Citation

**Edwin Rosero** (Independent Researcher) — `edwinrosero@gmail.com` · [`github.com/walkthroughwonder`](https://github.com/walkthroughwonder)

```bibtex
@misc{Rosero2026WolframNullConeV2,
  author       = {Rosero, Edwin},
  title        = {Null-Cone Algebraic Quantum Gravity in the Wolfram Model (v2.0): Categorical $\dagger$-SMC Realization, Analytical Repairs, Curved 4D Discrete Gravity, and 4D Spin-2 Screening for arXiv:2611.34924},
  year         = {2026},
  month        = {11},
  version      = {2.0.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24602840},
  url          = {https://doi.org/10.5281/zenodo.24602840}
}
```

## License
MIT License for code (`run_all_simulations.py`, `run_v2_sprints.py`, `wolfram_nullcone_formalization.wl`); CC-BY 4.0 for manuscript, documentation, and figures.
