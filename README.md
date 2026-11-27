# Null-Cone Algebraic Quantum Gravity in the Wolfram Model

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24602840.svg)](https://doi.org/10.5281/zenodo.24602840)

**Categorical $\dagger$-SMC Realization, Numerical Benchmarks, and Technical Audit of Chandrasekaran ([arXiv:2611.34924](https://arxiv.org/abs/2611.34924))**

> **Zenodo DOI:** [`10.5281/zenodo.24602840`](https://doi.org/10.5281/zenodo.24602840) ([`v1.0.2`](https://doi.org/10.5281/zenodo.24602841)) &nbsp;|&nbsp; **Compiled 8-Page Paper:** [`wolfram_nullcone_2611_34924.pdf`](wolfram_nullcone_2611_34924.pdf) &nbsp;|&nbsp; **LaTeX Source:** [`paper.tex`](paper.tex) &nbsp;|&nbsp; **Python:** [`run_all_simulations.py`](run_all_simulations.py) &nbsp;|&nbsp; **Wolfram Language:** [`wolfram_nullcone_formalization.wl`](wolfram_nullcone_formalization.wl)

This repository contains the complete working paper, Overleaf-ready LaTeX source, reproducible Python & Wolfram Language simulation suite, and publication figures formalizing and auditing Venkatesa Chandrasekaran's *"An algebraic quantization of gravity from the null cone"* (`arXiv:2611.34924`, submitted 25 Nov 2026) within the mathematical apparatus of the **Wolfram Physics Project**.

---

## Key Results at a Glance

1. **Categorical $\dagger$-SMC Theorem (Section 3):** Proves under four explicit microscopic hypotheses **(H1)–(H4)** that a path-weighted, causally invariant DPO hypergraph cobordism functor $\mathcal{Z}_L : \mathbf{Cob}^{\mathrm{null}}(\mathbf{Hyp}_{\mathrm{CI}}) \to \mathbf{Hilb}_{\mathrm{Type\,I}}$ realizes all five Lorentzian cobordism axioms of Appendix E of `arXiv:2611.34924` in ZX-calculus form, yielding isometric equivalence with Euclidean cylinder traces.
2. **Numerical Benchmarks (Section 4):**
   - **4D Poisson Alexandrov Diamond & DPO Branchial Space:** Open-interval Myrheim–Meyer dimension $d_{\mathrm{MM}} = 4.0287$ (40 interior sub-diamonds: $4.07 \pm 0.37$); explicit DPO multiway rule yields a connected finite branchial graph $\mathcal{B}_4$ ($\dim \mathcal{H}_{\mathscr{D}} = 19$, Type I).
   - **Discrete Raychaudhuri Focusing Clock:** Exact shear-free saturation $\bar u_*^{\mathrm{disc}}(0) = 0.900000$; quadrupole mixed $+/\times$ shear delays the clock by $3.79\times$, contracting maximum allowed corner area to $6.94\%$ at fixed step budget $\ell(\mathscr{D})$.
   - **$\operatorname{Li}_2$ UV Transition:** Exact finite-$s$ graviton pair sum tracks perturbative $O(G_N^3)$ $H_N \sim \log N$ for $N \ll s$ and bends cleanly at the discrete Nyquist corner-link scale $N \sim s$ onto $\operatorname{Li}_2(e^{-2i/s})/(2s^2)$.
   - **Sen One-Loop Self-Tuning:** Discrete thermal clock trace dynamically self-tunes to $q = 257/302 \approx 0.8510$, $x^2 = 257/347 \approx 0.7406$, and fixed-mass logarithmic coefficient $+106/45 \approx 2.3556$ (matching Ashoke Sen's `arXiv:1205.0971` mixed-ensemble coefficient).
3. **Referee-Grade Technical Audit (Section 5):** Identifies five concrete mathematical subtleties in `arXiv:2611.34924`—most critically:
   - **Audit #1:** Quadratic UV blowup ($\langle\Xi(1)\rangle_W \propto M^2 \to \infty$) of the un-normal-ordered focusing functional $\widehat{\Xi}_y(v)$ under the continuum Gaussian Wigner measure.
   - **Audit #2:** Non-trace-class exhaustion-order sign flip in the cyclic-permutation proof of $\dim\mathcal{H}_{\mathscr{D}} < \infty$ (where an $r$-cycle exhaustion drives $Z_{P_k}[X] \to -\infty$ while a balanced exhaustion drives $Z_{Q_k}[X] \to +\infty$, unless $\operatorname{Tr}(C_b^\dagger C_b) < \infty$ is already presupposed).

---

## Visual Summary (Reproducible Figures)

### Figure 1 — 4D Poisson Alexandrov Diamond, Causal-Chain Depth, and DPO Branchial Graph
![Figure 1](figures/dark/fig1_alexandrov_diamond_and_branchial.png)

### Figure 2 — Discrete Raychaudhuri Shear Clock & Wigner UV Blowup (Audit #1)
![Figure 2](figures/dark/fig2_raychaudhuri_clock_and_wigner_audit.png)

### Figure 3 — Nonperturbative $\mathrm{Li}_2(e^{-2i/s})/(2s^2)$ vs. Perturbative $\log N$ UV Transition
![Figure 3](figures/dark/fig3_li2_uv_finiteness_transition.png)

### Figure 4 — Thermal Self-Tuning ($q = 257/302$, Sen $+106/45$) & Cyclic-Exhaustion Sign Flip (Audit #2)
![Figure 4](figures/dark/fig4_sen_one_loop_and_cycle_audit.png)

---

## Repository Contents

| File | Description |
| :--- | :--- |
| `wolfram_nullcone_2611_34924.pdf` | Compiled 8-page publication-typeset PDF working paper |
| `paper.tex` + `references.bib` | Overleaf / Zenodo / arXiv-ready LaTeX source (`unsrt` bibliography) |
| `run_all_simulations.py` | Self-contained Python 3.12 script reproducing Experiments 1–5 & all 4 figures |
| `wolfram_nullcone_formalization.wl` | Native Wolfram Language package (`WolframNullConeQG`) for Mathematica / Wolfram Engine |
| `results_summary.json` | Exact numerical output snapshot from the executed run |
| `figures/print/` | 300-DPI light-theme Okabe–Ito academic figures (embedded in PDF / LaTeX) |
| `figures/dark/` | 180-DPI dark-theme figures (shown above) |

---

## Quick Reproduction

### Python (requires `numpy`, `scipy`, `matplotlib`, `networkx`, `mpmath`)
```bash
# Regenerate 300-DPI print figures and results_summary.json
python3 run_all_simulations.py --theme print --outdir figures/print --dpi 300

# Regenerate dark-theme web figures
python3 run_all_simulations.py --theme dark --outdir figures/dark --dpi 180
```

### Wolfram Language (Mathematica / Wolfram Engine / Wolfram Cloud)
```bash
wolframscript -file wolfram_nullcone_formalization.wl
```

---

## Author & Citation

**Edwin Rosero** (Independent Researcher) — `edwinrosero@gmail.com` · [`github.com/walkthroughwonder`](https://github.com/walkthroughwonder)

```bibtex
@misc{Rosero2026WolframNullCone,
  author       = {Rosero, Edwin},
  title        = {Null-Cone Algebraic Quantum Gravity in the Wolfram Model: Categorical $\dagger$-SMC Realization, Numerical Benchmarks, and Technical Audit of arXiv:2611.34924},
  year         = {2026},
  month        = {11},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24602840},
  url          = {https://doi.org/10.5281/zenodo.24602840}
}
```

## License
MIT License for code (`run_all_simulations.py`, `wolfram_nullcone_formalization.wl`); CC-BY 4.0 for manuscript, documentation, and figures.
