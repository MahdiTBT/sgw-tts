# The eight-method benchmark

All eight methods run through one harness (`scripts/run_full.py`) on identical
inputs: the real 22-isotherm DGEBA data set and a synthetic benchmark with a
known WLF ground truth at seven noise levels and five fixed seeds
(42, 7, 101, 202, 303). This page sketches each comparison method, defines the
quality metrics, and lists the complete result tables shipped in `results/`.

## The seven comparison methods

Each is an independent re-implementation of the published algorithm; the module
docstrings cite the exact source equations.

### CFS — closed-form shifting (Gergesova et al., 2011)

<img src="../figures/Figure_1.png" width="75%">

Panel (a): the pairwise shift has a closed-form solution that makes the areas
enclosed between two neighbouring isotherms in their overlap window equal.
Exact and instantaneous, but strictly pairwise and single-pair-window — errors
chain. Implementation: `new_method/comparison_methods.py`.

### pyvisco — power-law level sampling (Springer et al., 2023)

Panel (b) above: each level of `log E'` sampled in the overlap gives a
horizontal distance; a least-squares fit of a local power law aligns them. Fast,
but sensitive to plateau noise, where levels are nearly parallel to the
frequency axis. Implementation: `new_method/comparison_methods.py`.

### MAL — minimum arc length (Cho 2008; Maiti 2016)

<img src="../figures/Figure_2.png" width="75%">

A wrong shift makes the pooled, frequency-sorted path zig-zag between the two
isotherms (panel (a)); the correct shift minimises the total arc length of that
assembled path (panel (b)). Implementation: `new_method/comparison_methods.py`.

### MNAT — derivative peak matching (Naya et al., 2013)

<img src="../figures/Figure_3.png" width="75%">

Fits an analytical model to each isotherm, differentiates, and aligns the
derivative peaks over the common range. Single-channel and dependent on the
model fit of the derivative. Implementation: `new_method/comparison_methods.py`.

### GP-MAP — Gaussian-process alignment (Lennon et al., 2023)

<img src="../figures/Figure_4.png" width="75%">

Each isotherm becomes a GP posterior; the shift maximises the joint posterior
where the ±σ bands of neighbouring isotherms overlap. Statistically principled
and accurate, but by far the slowest method in the benchmark.
Implementation: `new_method/comparison_methods.py`.

### KK — Kramers–Kronig phase consistency (Rouleau et al., 2013)

<img src="../figures/Figure_5.png" width="75%">

For a trial shift, the phase φ predicted from `E'` through the Kramers–Kronig
relations is compared with the measured phase; the optimal shift minimises the
residual (shaded). Physics-based but sensitive to the numerical differentiation
it requires. Implementation: `new_method/kramers_kronig_method.py`.

### CDF — parametric distribution envelope (Álvarez-Vázquez et al., 2020)

<img src="../figures/Figure_6.png" width="75%">

Models the whole family of isotherms as one cumulative-distribution-function
envelope with a temperature-dependent scale parameter; shifting follows from
the fitted parameters, including extrapolation beyond the laboratory window.
Robust to noise but limited by the rigidity of the 3-parameter model.
Implementation: `new_method/cdf_method.py`.

## Quality metrics

| Metric | Meaning | Where computed |
|---|---|---|
| MAE [decades] | mean absolute error of recovered `log10 a_T` vs the known WLF ground truth (synthetic only) | `scripts/run_full.py` |
| Span [decades] | reduced-frequency width of the assembled master curve | `scripts/run_full.py` |
| `S_jumps`, `L_jumps` | 3σ discontinuity counts of the pooled storage/loss traces | `scripts/run_full.py` (`s_jumps`) |
| σ(Δlog E′) | pooled-trace roughness: std of first differences of the sorted master curve | `scripts/run_full.py` (`roughness`) |
| `S_KK` | Booij–Thoone causality score of the pooled trace (differentiation-based; fragile — see the paper's sensitivity analysis and `scripts/kk_sensitivity.py`) | `new_method/utils.py` (`compute_kk_score`) |
| CR | causal representability: log-space variance fraction of the master curve explained by the best non-negative causal spectrum fit; introduced in the paper as the discriminating physics metric | `scripts/run_full.py` (`cr_score`) |
| E_a [kJ/mol] | apparent Arrhenius activation energy of `log a_T(T)` over 0–65 °C | `scripts/run_full.py` (`arr_subtg`), `new_method/temperature_models.py` |

## Results on the real DGEBA data (Table 3 of the paper)

| Method | Span [dec] | S_jumps | L_jumps | σ(Δlog E′) | S_KK | CR | Runtime [s] |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SGW-TTS** | 22.12 | 40 | 10 | 0.022 | −3.7 | 0.996 | 26.2 |
| pyvisco | 26.38 | 35 | 40 | 0.045 | −4.8 | 0.933 | 0.04 |
| GP-MAP | 22.79 | 33 | 8 | 0.020 | −4.3 | 0.996 | 224.9 |
| CFS | 22.05 | 30 | 14 | 0.023 | −5.0 | 0.997 | 0.02 |
| MAL | 22.01 | 33 | 11 | 0.022 | −1.4 | 0.997 | 0.33 |
| MNAT | 25.04 | 44 | 14 | 0.033 | −40.1 | 0.968 | 0.08 |
| KK | 20.64 | 36 | 25 | 0.089 | −80.4 | 0.960 | 0.13 |
| CDF | 25.19 | 14 | 0 | 0.074 | −20.5 | 0.951 | 38.0 |

The five two-channel / geometry-based methods (SGW-TTS, GP-MAP, CFS, MAL and,
with caveats, pyvisco) agree on a ≈ 22-decade span; the apparent activation
energy of SGW-TTS (358 kJ/mol) sits in the middle of the six-method consensus.
CR separates the field where the differentiation-based `S_KK` cannot: the
leading group sits at 0.996–0.997, the single-channel and parametric methods
fall clearly below.

## Results on the synthetic noise sweep (Table 5 / Figures 14–15)

Mean shift-factor MAE [decades] over five realisations per level
(`results/noise_all8_mean.csv`; standard deviations in
`results/noise_all8_std.csv`; per-seed values in `results/noise_all8_raw.csv`):

| σ [%] | SGW-TTS | pyvisco | GP-MAP | CFS | MAL | MNAT | KK | CDF |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | **0.002** | 5.21 | 5.73 | 0.025 | 0.027 | 0.624 | 0.459 | 0.369 |
| 0.5 | **0.003** | 7.00 | 3.48 | 0.029 | 0.033 | 0.613 | 0.514 | 0.377 |
| 1 | **0.007** | 6.73 | 4.25 | 0.052 | 0.053 | 0.543 | 0.549 | 0.389 |
| 1.5 | **0.037** | 736* | 2.11 | 0.104 | 0.104 | 0.539 | 0.572 | 0.427 |
| 2 | **0.044** | 4.40 | 2.20 | 0.139 | 0.137 | 0.518 | 0.635 | 0.436 |
| 3 | **0.061** | 2.08 | 1.46 | 0.268 | 0.274 | 0.647 | 0.529 | 0.468 |
| 5 | 0.300 | 2.08 | **0.299** | 0.598 | 0.599 | 1.04 | 0.894 | 0.538 |

\* pyvisco diverged on one of the five σ = 1.5 % realisations
(MAE ≈ 3.7 × 10³ on that seed); its five-seed median at that level is 3.0.

SGW-TTS is lowest at every level up to 3 % — by a factor 2.8–11 over the
closed-form and arc-length methods — and within noise of GP-MAP at 5 %,
at roughly a ninth of GP-MAP's cost.

<p align="center">
  <img src="../figures/Figure_15.png" width="85%"
       alt="MAE versus noise amplitude for the eight methods">
</p>

## Reproducing these tables

```bash
python scripts/run_full.py real     # real-data table  (~5 min)
python scripts/run_full.py noise    # noise sweep      (1-3 h)
python scripts/gen_tables.py        # LaTeX table bodies from results/
```

The exact CSVs behind the manuscript ship in `results/`, so the tables and
figures regenerate without re-running anything.
