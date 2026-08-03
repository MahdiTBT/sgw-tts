# SGW-TTS — Slope-Weighted Global Time–Temperature Superposition

[![Python](https://img.shields.io/badge/python-3.9%E2%80%933.12-blue.svg)](#installation)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Reproducible](https://img.shields.io/badge/paper-fully%20reproducible-brightgreen.svg)](#reproducing-the-paper)

**SGW-TTS** builds viscoelastic master curves by shifting *all* isotherms of *both*
DMA channels (storage `E'` and loss `E''`) at once, with an objective that weights
each frequency segment by its local slope — steep, information-rich segments align
by horizontal registration, flat plateaus by vertical residuals. Every weight, noise
gate and robust error scale is calibrated from the data itself; there is nothing to
hand-tune. A final *spectrum-consistent* stage fits a causal discrete relaxation
spectrum (a dense Prony comb with non-negative intensities) to the assembled master
curve, so the output is not just a curve but a constitutive model ready for FEM.

This repository is the companion code for the manuscript

> M. Tayyebati, J. Engelhardt Simon, B. N. Legarth, C. Berggreen,
> *"A Slope-Weighted Global Algorithm and an Eight-Method Benchmark for
> Time–Temperature Superposition of Viscoelastic Materials"* (under review, 2026).

It contains the SGW-TTS method, faithful re-implementations of **seven published
TTS methods** used as benchmarks, the full **22-isotherm DGEBA epoxy data set**,
the benchmark results, and scripts that regenerate **every figure and table in the
paper** from scratch.

<p align="center">
  <img src="figures/Figure_10.png" width="85%"
       alt="Master curves assembled by the eight benchmarked methods">
  <br>
  <em>Master curves assembled by the eight methods at T<sub>ref</sub> = 55 °C.
  The five two-channel/geometry-based methods agree; the single-channel and
  parametric ones drift.</em>
</p>

---

## Contents

- [Why another TTS method?](#why-another-tts-method)
- [How SGW-TTS works](#how-sgw-tts-works)
- [Benchmark at a glance](#benchmark-at-a-glance)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Minimal API](#minimal-api)
- [Reproducing the paper](#reproducing-the-paper)
- [Repository layout](#repository-layout)
- [The eight methods](#the-eight-methods)
- [The data set](#the-data-set)
- [Documentation](#documentation)
- [Citing](#citing)
- [License and authors](#license-and-authors)

---

## Why another TTS method?

Time–temperature superposition turns a set of narrow-band isothermal DMA sweeps
into one broadband master curve by shifting each isotherm along the log-frequency
axis. Classical automated methods share three structural weaknesses:

1. **Pairwise error accumulation** — most methods shift isotherm *k+1* onto
   isotherm *k* and chain the results, so every pairwise error propagates into
   all subsequent shifts.
2. **Single-channel objectives** — many methods look only at `E'`, discarding the
   loss channel that carries most of the information near the glass transition.
3. **Hand-tuned settings** — overlap thresholds, smoothing windows and weighting
   constants that silently stop working when the noise level or temperature grid
   changes.

SGW-TTS addresses all three: one **global** optimisation over all shifts
simultaneously, a **dual-channel** objective, and **self-calibration** of every
internal constant from the measured noise level.

## How SGW-TTS works

<p align="center">
  <img src="figures/Figure_7.png" width="85%"
       alt="SGW-TTS objective: pair set, flat and steep regimes, slope weight">
</p>

The pipeline has four stages (details in [`docs/method.md`](docs/method.md)):

1. **Smoothing and noise estimation.** Each isotherm/channel is Savitzky–Golay
   smoothed; the robust residual scale (MAD × 1.4826) yields the noise amplitude
   σ̂ that gates every downstream setting.
2. **Slope-weighted global objective.** For every isotherm pair within reach
   (adjacent and second-neighbour), overlapping segments contribute a blend of a
   vertical MSE term and a horizontal closed-form-shift (CFS) term. The blend
   weight `w = s̄²/(s̄² + s₀²)` follows the local slope s̄ — flat regions trust
   vertical residuals, steep regions trust horizontal registration (panels (b)–(d)
   above). Contributions are aggregated with a pseudo-Huber loss whose scale is
   set by σ̂.
3. **Global optimisation.** Differential evolution over all shift increments at
   once (monotonicity enforced by construction; multi-start above 1 % noise),
   refined by L-BFGS-B.
4. **Spectrum-consistent stage (v3).** With shifts warm-started from stage 3, the
   master curve is required to be representable by a causal Maxwell comb (2 modes
   per decade, NNLS for the intensities, variable projection over the shifts).
   Output: shift factors *and* `{τᵢ, gᵢ, E₀, E∞}` — a ready Abaqus `*VISCO` card.

## Benchmark at a glance

All eight methods run on the same data through one harness. Two headline tables
(full tables and metric definitions in [`docs/benchmark.md`](docs/benchmark.md)):

**Real DGEBA data** (22 isotherms, T_ref = 55 °C):

| Method | Span [dec] | σ(Δlog E′) | CR | Runtime [s] |
|---|---:|---:|---:|---:|
| **SGW-TTS** | 22.12 | 0.022 | 0.996 | 26.2 |
| pyvisco | 26.38 | 0.045 | 0.933 | 0.04 |
| GP-MAP | 22.79 | 0.020 | 0.996 | 224.9 |
| CFS | 22.05 | 0.023 | 0.997 | 0.02 |
| MAL | 22.01 | 0.022 | 0.997 | 0.33 |
| MNAT | 25.04 | 0.033 | 0.968 | 0.08 |
| KK | 20.64 | 0.089 | 0.960 | 0.13 |
| CDF | 25.19 | 0.074 | 0.951 | 38.0 |

**Synthetic data with known WLF ground truth** — mean shift-factor MAE
[decades] over five noise realisations at σ = 1.5 %:

| | SGW-TTS | pyvisco | GP-MAP | CFS | MAL | MNAT | KK | CDF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MAE | **0.037** | 736* | 2.11 | 0.104 | 0.104 | 0.539 | 0.572 | 0.427 |

\* pyvisco's power-law alignment diverged on one of the five realisations.

SGW-TTS has the lowest mean error of the eight methods at **every** noise level
from 0.25 % to 3 % (0.002–0.061 decades; a factor 2.8–11 below the closed-form
and arc-length methods). The spectrum stage reproduces the measured moduli with
log-space R² = 0.999 (storage) and 0.994 (loss) over the 25-decade window.

## Installation

Python 3.9–3.12. From the repository root:

```bash
pip install -r requirements.txt
```

No build or install step is needed — the scripts add the repository to
`sys.path` themselves. (`numpy`, `scipy`, `pandas`, `matplotlib`,
`scikit-learn`, `seaborn`.)

## Quick start

```bash
python scripts/smoke_test.py
```

runs SGW-TTS end-to-end on the real data (≈ half a minute) and prints the
recovered shift span, the identified spectrum (E₀, E∞) and the log-space fit
quality — a green light that your environment works.

## Minimal API

```python
from new_method import DMADataReader
from sgw_v3 import GlobalMasterCurveV3

data = DMADataReader().read('new_method/Data')   # {T: DataFrame(f, Storage, Loss)}

method = GlobalMasterCurveV3()
result = method.build(data, T_ref=55.0)

result.log_shift_factors    # log10(aT) per temperature
result.master_curve         # assembled master curve (DataFrame)
method.spectrum_            # {'tau', 'g', 'E0', 'E_inf', ...} -> Abaqus *VISCO
method.spec_info_           # fit diagnostics (log-space R2, mode count, ...)
```

`GlobalMasterCurveV2` (in `sgw_v2.py`) is the same alignment method without the
spectrum stage. `new_method/global_master_curve.py` holds the original v1 for
reference, and `prony_v2.py` provides a free-τ Prony fitter with a relative-error
objective as an alternative compaction step.

## Reproducing the paper

Every number, figure and table in the manuscript regenerates from this
repository:

| Command | Produces | Time |
|---|---|---|
| `python scripts/run_full.py real` | Tables 3–4 (all 8 methods on real data) | ≈ 5 min |
| `python scripts/run_full.py noise` | Table 5 + Fig 14–15 data (8 methods × 7 noise levels × 5 seeds) | 1–3 h* |
| `python scripts/gen_figs.py all` | Figures 8–16 → `figures/` | ≈ 2 min |
| `python scripts/gen_schematics.py` | Figures 1–7 (method schematics) → `figures/` | seconds |
| `python scripts/gen_tables.py` | LaTeX table bodies → stdout | seconds |
| `python scripts/kk_sensitivity.py` | Booij–Thoone score perturbation analysis | ≈ 1 min |

\* GP-MAP, CDF and SGW-TTS dominate the cost. The repository ships with the exact result CSVs
used in the manuscript (`results/`), so `gen_figs.py` and `gen_tables.py` work
immediately without re-running the benchmark. The noise sweep uses the five
fixed seeds of the paper (42, 7, 101, 202, 303).

Figures are written as vector PDF (as embedded in the manuscript) plus a
600 dpi PNG preview, at Elsevier artwork sizes (155/140 mm, 8.5 pt Times).

## Repository layout

```
sgw-tts/
├── sgw_v3.py               SGW-TTS with the spectrum-consistent stage (the method of the paper)
├── sgw_v2.py               SGW-TTS alignment stage only (self-calibrating global shifting)
├── prony_v2.py             free-τ Prony compaction with relative-error objective (optional)
├── new_method/             core package
│   ├── data_reader.py         DMA data reader ({T: DataFrame(f, Storage, Loss)})
│   ├── global_master_curve.py original v1 method (reference)
│   ├── comparison_methods.py  CFS, pyvisco, MAL, MNAT re-implementations
│   ├── kramers_kronig_method.py  KK shifting (Rouleau)
│   ├── cdf_method.py          CDF parametric envelope method (Álvarez-Vázquez)
│   ├── prony_fitter.py        NNLS spectrum fitter (Honerkamp–Weese comb)
│   ├── temperature_models.py  WLF and Arrhenius fits of log aT(T)
│   ├── utils.py               master-curve assembly, metrics, helpers
│   └── Data/                  22 DGEBA epoxy isotherms (T*.txt, 0–105 °C)
├── scripts/                reproduction scripts (see table above)
├── results/                benchmark outputs used in the manuscript (CSV/NPY)
├── figures/                all 16 paper figures (PDF + PNG), regenerable
├── docs/
│   ├── method.md              the SGW-TTS pipeline, stage by stage
│   ├── benchmark.md           the 8 methods, metrics, full result tables
│   └── figure_qc.md           the 16-item artwork QC rubric the figures pass
├── requirements.txt
├── CITATION.cff
└── LICENSE                 MIT
```

## The eight methods

| # | Method | Idea | Reference |
|---|---|---|---|
| 1 | **SGW-TTS** | slope-weighted global dual-channel objective + causal spectrum stage | this work |
| 2 | CFS | closed-form shifting: equal areas in the overlap window | Gergesova et al., 2011 |
| 3 | pyvisco | power-law (level-sampling) least-squares shifting | Springer et al., 2023 |
| 4 | MAL | minimum arc length of the assembled path | Cho 2008; Maiti 2016 |
| 5 | MNAT | analytical-derivative peak matching | Naya et al., 2013 |
| 6 | GP-MAP | Gaussian-process posterior alignment (MAP) | Lennon et al., 2023 |
| 7 | KK | Kramers–Kronig phase-consistency shifting | Rouleau et al., 2013 |
| 8 | CDF | parametric cumulative-distribution envelope | Álvarez-Vázquez et al., 2020 |

Methods 2–8 are independent re-implementations against the published equations
(each module's docstring cites its source equation by number); schematic
explanations of all eight are in [`docs/benchmark.md`](docs/benchmark.md) and
Figures 1–7.

## The data set

`new_method/Data/` contains 22 isothermal DMA frequency sweeps of a DGEBA-based
epoxy resin from 0 °C to 105 °C in 5 °C steps (0.1–100 Hz, storage and loss
modulus). The files are whitespace-delimited instrument exports (`T0.txt` …
`T105.txt`) and load with `DMADataReader`. The synthetic
benchmark generates its own data from a WLF ground truth and needs no external
files.

## Documentation

- [`docs/method.md`](docs/method.md) — the SGW-TTS pipeline in detail: noise
  estimation, the slope-weighted objective, self-calibration, optimisation, and
  the spectrum-consistent stage.
- [`docs/benchmark.md`](docs/benchmark.md) — how each of the seven comparison
  methods works (with the paper's schematics), the quality metrics, and the
  complete result tables.
- Module docstrings — every module opens with a docstring stating what it
  implements and which equation/reference it follows.

## Citing

If you use this code or the data set, please cite the manuscript:

```bibtex
@article{Tayyebati2026SGWTTS,
  title   = {A Slope-Weighted Global Algorithm and an Eight-Method Benchmark for
             Time--Temperature Superposition of Viscoelastic Materials},
  author  = {Tayyebati, Mahdi and Engelhardt Simon, Jamie and
             Legarth, Brian Nyvang and Berggreen, Christian},
  year    = {2026},
  note    = {Under review}
}
```

Machine-readable metadata is in [`CITATION.cff`](CITATION.cff) (GitHub's "Cite
this repository" button).

### Method references

The algorithmic building blocks used across the package, also cited in the
docstring of the module that implements each one:

| Component | Reference | DOI |
|---|---|---|
| Closed-form shifting (CFS) | Gergesova, Zupančič, Saprunov & Emri, *The closed form t-T-P shifting (CFS) algorithm*, Journal of Rheology, 2011 | [10.1122/1.3503529](https://doi.org/10.1122/1.3503529) |
| Minimum arc length (MAL) | Cho, Yeo & Jeon, *Geometric interpretation of linear viscoelasticity and time–temperature superposition*, AIP Conference Proceedings, 2008 | [10.1063/1.2964610](https://doi.org/10.1063/1.2964610) |
| Minimum arc length (MAL) | Maiti, *A geometry-based approach to determining time–temperature superposition shifts in aging experiments*, Rheologica Acta, 2016 | [10.1007/s00397-015-0898-z](https://doi.org/10.1007/s00397-015-0898-z) |
| Smoothing and derivatives | Savitzky & Golay, *Smoothing and differentiation of data by simplified least squares procedures*, Analytical Chemistry, 1964 | [10.1021/ac60214a047](https://doi.org/10.1021/ac60214a047) |
| Robust (pseudo-Huber) loss | Huber, *Robust estimation of a location parameter*, The Annals of Mathematical Statistics, 1964 | [10.1214/aoms/1177703732](https://doi.org/10.1214/aoms/1177703732) |
| Isotonic repair (PAVA) | Barlow, Bartholomew, Bremner & Brunk, *Statistical Inference under Order Restrictions*, Wiley, 1972 | — |
| Non-negative least squares | Lawson & Hanson, *Solving Least Squares Problems*, SIAM, 1995 | [10.1137/1.9781611971217](https://doi.org/10.1137/1.9781611971217) |
| Relaxation-spectrum comb | Honerkamp & Weese, *Determination of the relaxation spectrum by a regularization method*, Macromolecules, 1989 | [10.1021/ma00201a036](https://doi.org/10.1021/ma00201a036) |
| Differential evolution | Storn & Price, *Differential Evolution — a simple and efficient heuristic for global optimization over continuous spaces*, Journal of Global Optimization, 1997 | [10.1023/A:1008202821328](https://doi.org/10.1023/A:1008202821328) |
| L-BFGS-B optimiser | Byrd, Lu, Nocedal & Zhu, *A limited memory algorithm for bound constrained optimization*, SIAM Journal on Scientific Computing, 1995 | [10.1137/0916069](https://doi.org/10.1137/0916069) |

## License and authors

MIT — see [LICENSE](LICENSE).

Developed at the Technical University of Denmark (DTU):
**Mahdi Tayyebati** (corresponding, matay@dtu.dk), **Jamie Engelhardt Simon**,
**Brian Nyvang Legarth**, **Christian Berggreen**.

Issues and pull requests are welcome — if you apply SGW-TTS to a new material
system, we would love to hear about it.
