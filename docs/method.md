# The SGW-TTS method, stage by stage

This page explains what the code in `sgw_v2.py` (alignment) and `sgw_v3.py`
(alignment + spectrum) actually does, in the order it does it. Equation numbers
refer to the manuscript; every constant named here is set *by the data*, not by
the user.

<p align="center">
  <img src="../figures/Figure_7.png" width="90%"
       alt="SGW-TTS objective: pair set, flat and steep regimes, weight curve">
</p>

## 0. Notation

The input is a set of isothermal DMA sweeps `{T_k: (f, E', E'')}`. TTS seeks one
horizontal shift `log10 a_T(T_k)` per temperature so that all isotherms collapse
onto a single master curve in reduced frequency `f·a_T`. SGW-TTS works in
`(log10 f, log10 E)` space throughout and assumes thermorheological simplicity
with unit vertical shifts (`b_T = 1`).

## 1. Smoothing and noise self-calibration

Each isotherm and channel is smoothed with a Savitzky–Golay filter (window and
order chosen from the sweep length). The residuals `r` between raw and smoothed
data give a robust noise estimate

```
sigma_log = 1.4826 * median(|r - median(r)|)      # MAD -> std, Gaussian-consistent
sigma_hat = sigma_log * ln(10)                    # relative noise amplitude
```

`sigma_hat` is the single dial that gates everything downstream: the pseudo-Huber
scale, the shrinkage-prior gain, and whether multi-start optimisation engages
(above 1 % estimated noise). This is why the method has no user-tunable settings.

## 2. The slope-weighted pair objective

**Pair set.** Instead of chaining pairwise shifts, SGW-TTS scores a *set* of
isotherm pairs — all adjacent pairs plus second-neighbours (`d_max = 2`, panel
(a) of the figure above) — under one common shift vector. Second-neighbour pairs
brace the chain: a locally plausible but globally wrong shift breaks the
second-neighbour overlaps and is penalised.

**The two error channels.** For a candidate shift, each overlapping pair segment
contributes two complementary residuals:

- a **vertical MSE term** — the log-modulus gap between the two curves in the
  overlap window (meaningful where the curve is flat, panel (b));
- a **horizontal CFS term** — the closed-form area-based shift discrepancy,
  i.e. how far the candidate shift is from the horizontal registration the
  overlap itself implies (meaningful where the curve is steep, panel (c),
  since `Δx ≈ ΔS / s̄`).

**The slope weight.** The two are blended by the local mean slope `s̄` of the
smoothed curve in the overlap:

```
w(s̄) = s̄² / (s̄² + s0²)        # panel (d); s0 = 0.05 per decade
```

so flat plateaus (`s̄ ≪ s0`) are scored by the vertical term and steep glass
transitions (`s̄ ≫ s0`) by the horizontal term, with a smooth handover. Both
channels (`E'` and `E''`) contribute, which anchors the transition region where
the loss modulus carries most of the information.

**Robust aggregation.** Pair contributions are combined with a pseudo-Huber
loss whose scale is set by `sigma_hat`, so a single bad overlap (a noisy tail,
a temperature step with little overlap) cannot dominate the objective.

**Regularisation.** A curvature term keeps `log a_T(T)` smooth in temperature
and a magnitude (shrinkage) term — down-weighted by a factor 0.3 relative to
curvature and *gated off by the noise gain* when the data are clean — prevents
span inflation under heavy noise. Both are normalised by the temperature
spacing, so non-uniform temperature grids are handled correctly.

## 3. Global optimisation

The shifts are parameterised as non-negative increments between neighbouring
temperatures, which enforces monotonicity by construction. Differential
evolution (Storn–Price) explores the full increment vector jointly (≈ 1000
evaluations), and L-BFGS-B polishes the best candidate. Above 1 % estimated
noise, a best-of-three multi-start guards against secondary basins — in the
paper's noise sweep this rule removed a tenfold-error outlier at σ = 2 %.

## 4. The spectrum-consistent stage (`sgw_v3.py`)

The alignment stages compare *data to data*. The final stage compares *data to
physics*: the master curve must be representable by a causal generalised-Maxwell
spectrum. A dense comb of relaxation times (2 modes per decade of reduced
frequency, Honerkamp–Weese style) with non-negative intensities `beta_i >= 0`
models both channels from the same spectrum:

```
E'(w)  = E_inf + sum_i beta_i * (tau_i w)^2 / (1 + (tau_i w)^2)
E''(w) =         sum_i beta_i * (tau_i w)   / (1 + (tau_i w)^2)
```

For fixed shifts the intensities solve a non-negative linear least-squares
problem (NNLS, milliseconds), so the shifts are refined on the *concentrated*
(variable-projection) objective with relative `1/E` weighting — all 25 decades
count equally. Because Maxwell kernels satisfy the Kramers–Kronig relations
exactly, the fitted master curve is causal by construction.

**Outputs.** On the paper's DGEBA data the stage retains 51 modes and identifies
`E0 = 3497 MPa`, `E_inf = 16.8 MPa`, with log-space `R² = 0.999` (storage) and
`0.994` (loss) over the full 25-decade window:

<p align="center">
  <img src="../figures/Figure_16.png" width="90%"
       alt="Spectrum-consistent fit of the SGW-TTS master curve">
</p>

A coarser 1-mode-per-decade comb gives a 28-term card (`R² = 0.999 / 0.993`)
whose `{tau_i, g_i}` pairs drop directly into an Abaqus `*VISCO` material
definition. `prony_v2.py` offers an alternative free-τ compaction with a
relative-error objective.

## Where to look in the code

| Stage | Code |
|---|---|
| Data reading | `new_method/data_reader.py` |
| Noise self-calibration | `sgw_v2.py` (`estimate_noise_log10`) |
| Pair objective, slope weight, pseudo-Huber | `sgw_v2.py` (`_compute_overlap_error`, `_global_objective`) |
| Monotone seeding and PAVA | `sgw_v2.py` (`_chain_seed`, `_pava_decreasing`) |
| DE + L-BFGS-B, multi-start | `sgw_v2.py` (`GlobalMasterCurveV2.build`) |
| Spectrum stage (NNLS, variable projection) | `sgw_v3.py`, `new_method/prony_fitter.py` |
| WLF / Arrhenius fits of the shifts | `new_method/temperature_models.py` |
| Master-curve assembly and metrics | `new_method/utils.py` |
