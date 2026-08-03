"""Reference implementations of five published TTS shifting methods.

This module re-implements the core shifting algorithms of five published
TTS methods so they can be compared head-to-head with the
``GlobalMasterCurve`` method (this package) on identical data, using the
same data reader and the same downstream Prony / WLF / Arrhenius analysis.

Implemented methods
-------------------

1. ``PyviscoMethod``
   * Algorithm: sequential pairwise shifting via power-law fits with
     MSE alignment in log-log space.
   * Source code: NREL/pyvisco, file ``master.py``, function ``get_aT``.
   * Repository: https://github.com/NREL/pyvisco
   * Reference: Springer, M. (2022). "pyvisco: A Python library for
     viscoelastic material characterization." NREL Open-Source Software.

2. ``MastercurvesMethod``
   * Algorithm: fit a Gaussian Process to each curve, then optimize all
     shift factors simultaneously via maximum a posteriori (MAP)
     estimation on a pairwise GP log-likelihood loss.
   * Source code: krlennon/mastercurves, file ``mc.py``, ``superpose``.
   * Repository: https://github.com/krlennon/mastercurves
   * Reference: Lennon, K.R., McKinley, G.H., Swan, J.W. (2023).
     "A data-driven method for automated data superposition with
     applications in soft matter science."
     *Data-Centric Engineering* 4, e13.
   * DOI: https://doi.org/10.1017/dce.2023.3
   * Preprint: https://arxiv.org/abs/2204.09521

3. ``CFSMethod``
   * Algorithm: closed-form sequential shifting using horizontal distance
     between curves at matching modulus levels (median over levels for
     robustness to outliers).
   * Reference: Gergesova, M., Zupancic, B., Saprunov, I., Emri, I.
     (2011). "The closed form t-T-P shifting (CFS) algorithm."
     *Journal of Rheology* 55(1), 1-16.
   * DOI: https://doi.org/10.1122/1.3503529
   * Frequency-domain extension: Gergesova et al. (2016),
     *Rheologica Acta* 55, 351-364.
     DOI: https://doi.org/10.1007/s00397-016-0925-8

4. ``MinArcLengthMethod``
   * Algorithm: simultaneous optimization of all shift factors to
     minimize the total arc length of the assembled master curve in
     log-log space.
   * Reference: Bae, J.-E., Cho, K.S., Seo, K.-H., Kang, D.-G. (2011).
     "Application of geometric algorithm of time-temperature
     superposition to linear viscoelasticity of rubber compounds."
     *Korea-Australia Rheology Journal* 23(2), 81-87.
   * DOI: https://doi.org/10.1007/s13367-011-0011-9
   * Related: Cho, K.S. (2009). "Geometric interpretation method for
     the time-temperature superposition of linear viscoelastic
     materials." *Journal of Rheology* 53(5), 1239-1262.
     DOI: https://doi.org/10.1122/1.3156005
   * Related: Maiti, A. (2016). "A geometry-based approach to
     determining time-temperature superposition shifts in aging
     experiments." *Rheologica Acta* 55, 83-90.
     DOI: https://doi.org/10.1007/s00397-015-0898-z

5. ``MNATMethod``
   * Algorithm: fit B-splines to each curve, then minimize the L1
     distance between the first derivatives of adjacent pairs.
   * Reference: Meneses, A., Naya, S., Francisco-Fernandez, M.,
     Lopez-Beceiro, J., Gracia-Fernandez, C., Tarrio-Saavedra, J. (2023).
     "TTS package: Computational tools for the application of the
     Time Temperature Superposition principle."
     *Heliyon* 9(5), e15816.
   * DOI: https://doi.org/10.1016/j.heliyon.2023.e15816
   * PMC: https://pmc.ncbi.nlm.nih.gov/articles/PMC10192834/
   * R package on CRAN:
     https://cran.r-project.org/web/packages/TTS/index.html

All methods produce a uniform ``MethodResult`` dataclass so the
comparison code in the example notebooks can treat all results identically.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Dict

from scipy.interpolate import UnivariateSpline

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RationalQuadratic, ConstantKernel, WhiteKernel,
)

logger = logging.getLogger(__name__)


@dataclass
class MethodResult:
    """Unified result format for all comparison methods.

    Attributes
    ----------
    method_name : str
    temperatures : np.ndarray
    log_shift_factors : np.ndarray
        log10(a_T) for each temperature (reference = 0).
    T_ref : float
    master_curve : pd.DataFrame
        Columns: ['f_reduced', 'Storage', 'Loss', 'Temperature', 'log10_aT']
        f_reduced in log10(Hz), Storage and Loss in log10 scale.
    runtime_s : float
    extra_info : dict
        Method-specific diagnostics.
    """
    method_name: str
    temperatures: np.ndarray
    log_shift_factors: np.ndarray
    T_ref: float
    master_curve: pd.DataFrame
    runtime_s: float
    extra_info: dict = field(default_factory=dict)


# ----------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------

def _prepare_log_data(data, temperatures):
    """Convert data dict to log10 (f, Storage, Loss) arrays per temperature."""
    log_data = {}
    for T in temperatures:
        df = data[T].sort_values('f')
        log_data[T] = (
            np.log10(df['f'].values),
            np.log10(df['Storage'].values),
            np.log10(df['Loss'].values),
        )
    return log_data


def _assemble_master_curve(data, temperatures, log_shifts):
    """Build master curve DataFrame from raw data and shifts."""
    frames = []
    for T, shift in zip(temperatures, log_shifts):
        df = data[T].copy()
        frames.append(pd.DataFrame({
            'f_reduced': np.log10(df['f'].values) + shift,
            'Storage': np.log10(df['Storage'].values),
            'Loss': np.log10(df['Loss'].values),
            'Temperature': T,
            'log10_aT': shift,
        }))
    return pd.concat(frames, ignore_index=True).sort_values(
        'f_reduced', ignore_index=True
    )


# ======================================================================
# Method 1: Pyvisco-style sequential shifting
# ======================================================================

class PyviscoMethod:
    """Sequential pairwise shifting (pyvisco-style).

    Replicates the NREL pyvisco master curve algorithm:
      1. Sort temperatures.
      2. Choose reference temperature index.
      3. For each adjacent pair (i, i+1), find the shift that minimizes
         the squared difference of log(modulus) in the overlap region.
         (Pyvisco fits a power law per curve first; we use the data
         directly which is functionally equivalent for log-log linear
         data and simpler.)
      4. Shifts accumulate outward from the reference.

    Parameters
    ----------
    modulus : {'Storage', 'Loss'}
        Which modulus to use for alignment.
    use_powerlaw : bool
        If True, fit a power law (linear in log-log) to each curve and
        align via the fits. If False, align raw data directly.
    """

    def __init__(self, modulus='Storage', use_powerlaw=True):
        if modulus not in ('Storage', 'Loss'):
            raise ValueError("modulus must be 'Storage' or 'Loss'")
        self.modulus = modulus
        self.use_powerlaw = use_powerlaw

    def build(self, data, T_ref):
        """Run sequential shifting and return MethodResult."""
        t0 = time.time()
        temperatures = np.array(sorted(data.keys()))
        if T_ref not in temperatures:
            T_ref = float(temperatures[np.argmin(np.abs(temperatures - T_ref))])
        ref_idx = int(np.where(temperatures == T_ref)[0][0])

        log_data = _prepare_log_data(data, temperatures)
        modulus_idx = 1 if self.modulus == 'Storage' else 2
        # Extract (log_f, log_y) per temperature
        curves = {T: (log_data[T][0], log_data[T][modulus_idx])
                  for T in temperatures}

        shifts = np.zeros(len(temperatures))

        # Right side: T > T_ref (shifts go negative)
        for i in range(ref_idx + 1, len(temperatures)):
            log_f_a, log_y_a = curves[temperatures[i - 1]]
            log_f_b, log_y_b = curves[temperatures[i]]
            shift_pair = self._pairwise_shift(
                log_f_a, log_y_a, shifts[i - 1],
                log_f_b, log_y_b,
            )
            shifts[i] = shift_pair

        # Left side: T < T_ref (shifts go positive)
        for i in range(ref_idx - 1, -1, -1):
            log_f_a, log_y_a = curves[temperatures[i + 1]]
            log_f_b, log_y_b = curves[temperatures[i]]
            shift_pair = self._pairwise_shift(
                log_f_a, log_y_a, shifts[i + 1],
                log_f_b, log_y_b,
            )
            shifts[i] = shift_pair

        master = _assemble_master_curve(data, temperatures, shifts)
        runtime = time.time() - t0

        return MethodResult(
            method_name='pyvisco-style sequential',
            temperatures=temperatures,
            log_shift_factors=shifts,
            T_ref=T_ref,
            master_curve=master,
            runtime_s=runtime,
            extra_info={'modulus': self.modulus, 'use_powerlaw': self.use_powerlaw},
        )

    def _pairwise_shift(self, log_f_a, log_y_a, shift_a,
                         log_f_b, log_y_b):
        """Find shift_b such that curve B aligns with shifted curve A.

        Uses MSE in the overlap region. Returns the absolute shift_b
        (already includes the cumulative offset shift_a from previous pairs).
        """
        f_a_shifted = log_f_a + shift_a

        if self.use_powerlaw:
            # Fit linear log-log model: log_y = m*log_f + c
            mA, cA = np.polyfit(log_f_a, log_y_a, 1)
            mB, cB = np.polyfit(log_f_b, log_y_b, 1)

            # Power-law-shifted curve A (already shifted):
            # y_A_at(x) = (mA * x_unshifted + cA) where x_unshifted = x - shift_a
            # i.e. y_A_at(x) = mA*(x - shift_a) + cA
            # So in shifted coords: y_A_at(x) = mA*x + (cA - mA*shift_a)
            cA_eff = cA - mA * shift_a
            mA_eff = mA

            # We want to find shift_b such that B's power law (after shift)
            # best matches A's power law in their overlap region.
            # B-shifted: y_B(x) = mB*(x - shift_b) + cB = mB*x + (cB - mB*shift_b)

            # If slopes are similar, the optimal shift makes the intercepts match
            # (after evaluating at common x).
            # We can find shift_b analytically by minimizing
            # int [(yA - yB)^2] in overlap; but since slopes generally differ,
            # we just take the simple solution at a representative x = mean of overlap.
            overlap_lo = max(f_a_shifted.min(), log_f_b.min())  # log_f_b unshifted
            overlap_hi = min(f_a_shifted.max(), log_f_b.max())
            if overlap_hi > overlap_lo:
                x_mid = (overlap_lo + overlap_hi) / 2
            else:
                x_mid = (f_a_shifted.mean() + log_f_b.mean()) / 2

            # At x_mid: yA = mA_eff*x_mid + cA_eff
            # Set yB(x_mid) = yA(x_mid):
            #   mB*x_mid + cB - mB*shift_b = mA_eff*x_mid + cA_eff
            #   shift_b = (mB*x_mid + cB - (mA_eff*x_mid + cA_eff)) / mB
            if abs(mB) > 1e-10:
                shift_b = (mB * x_mid + cB - (mA_eff * x_mid + cA_eff)) / mB
            else:
                shift_b = 0.0

            # Polish via grid + scalar optimize on actual data
            return self._polish_with_scalar(
                log_f_a, log_y_a, shift_a, log_f_b, log_y_b, shift_b,
            )
        else:
            # Direct MSE on raw data
            return self._polish_with_scalar(
                log_f_a, log_y_a, shift_a, log_f_b, log_y_b, 0.0,
            )

    @staticmethod
    def _polish_with_scalar(log_f_a, log_y_a, shift_a,
                             log_f_b, log_y_b, init):
        """Refine shift via scipy.optimize.minimize_scalar (bounded MSE)."""
        f_a_shifted = log_f_a + shift_a

        def _obj(sv):
            f_b_shifted = log_f_b + sv
            lo = max(f_a_shifted.min(), f_b_shifted.min())
            hi = min(f_a_shifted.max(), f_b_shifted.max())
            if hi <= lo:
                return 1e6
            grid = np.linspace(lo, hi, 50)
            ya = np.interp(grid, f_a_shifted, log_y_a)
            yb = np.interp(grid, f_b_shifted, log_y_b)
            return float(np.mean((ya - yb) ** 2))

        # Search around the init value
        bracket = (init - 5.0, init + 5.0)
        res = minimize_scalar(_obj, bounds=bracket, method='bounded')
        return float(res.x)


# ======================================================================
# Method 2: Mastercurves-style GP + MAP shifting
# ======================================================================

class MastercurvesMethod:
    """GP + MAP shifting (mastercurves-style).

    Replicates the spirit of the Lennon-McKinley-Swan 2023 algorithm
    (`github.com/krlennon/mastercurves`):

      1. Fit a Gaussian Process Regressor to each curve in
         (log_f, log_y) using a composite kernel
         (RationalQuadratic + ConstantKernel + WhiteKernel).
      2. Optimize all free shift factors SIMULTANEOUSLY to minimize the
         sum of pairwise negative log-likelihoods.
      3. Optimization via SLSQP / L-BFGS-B with bounds.

    Deviation from paper: the original algorithm performs SEQUENTIAL
    pairwise optimization (inner analytic vertical shift, outer
    non-convex horizontal shift) with MAP priors, and supports both
    horizontal AND vertical shifts. Our implementation does
    simultaneous horizontal-only optimization without MAP priors.
    Same objective family, different optimization strategy.

    Reference: Lennon, K.R., McKinley, G.H., Swan, J.W. (2023).
    "A data-driven method for automated data superposition with
    applications in soft matter science."
    Data-Centric Engineering 4, e13.
    DOI: https://doi.org/10.1017/dce.2023.3
    arXiv: https://arxiv.org/abs/2204.09521

    Parameters
    ----------
    modulus : {'Storage', 'Loss'}
    n_overlap_points : int
        Number of points to evaluate the GP at in each overlap region.
    shift_bounds : tuple
        (lo, hi) bounds on each free shift in log10(a_T) decades.
    de_kwargs : dict or None
        Extra kwargs for scipy.optimize.minimize.
    """

    def __init__(self, modulus='Storage', n_overlap_points=40,
                 shift_bounds=(-15.0, 15.0), de_kwargs=None):
        if modulus not in ('Storage', 'Loss'):
            raise ValueError("modulus must be 'Storage' or 'Loss'")
        self.modulus = modulus
        self.n_overlap_points = n_overlap_points
        self.shift_bounds = shift_bounds
        self.de_kwargs = de_kwargs or {}

    def build(self, data, T_ref):
        """Run GP+MAP shifting and return MethodResult."""
        t0 = time.time()
        temperatures = np.array(sorted(data.keys()))
        if T_ref not in temperatures:
            T_ref = float(temperatures[np.argmin(np.abs(temperatures - T_ref))])
        ref_idx = int(np.where(temperatures == T_ref)[0][0])

        log_data = _prepare_log_data(data, temperatures)
        modulus_idx = 1 if self.modulus == 'Storage' else 2

        # Fit GPs per curve
        gps = {}
        for T in temperatures:
            log_f = log_data[T][0]
            log_y = log_data[T][modulus_idx]
            gp = self._fit_single_gp(log_f, log_y)
            gps[T] = gp

        # Initial guess: linearly interpolated based on temperature
        # (a conservative starting point)
        n_free = len(temperatures) - 1
        T_arr = np.array(temperatures, dtype=float)
        # Use a rough estimate: shift proportional to (T - T_ref) with slope -0.2
        slope_init = -0.2  # ~one decade per 5C
        x0_full = slope_init * (T_arr - T_ref)
        x0 = np.delete(x0_full, ref_idx)

        bounds = [self.shift_bounds] * n_free

        def _objective(shift_vector):
            shifts_full = np.insert(shift_vector, ref_idx, 0.0)
            return self._neg_log_posterior(shifts_full, temperatures, gps,
                                            log_data, modulus_idx)

        defaults = {'method': 'L-BFGS-B', 'options': {'maxiter': 500, 'ftol': 1e-10}}
        params = {**defaults, **self.de_kwargs}
        result = minimize(_objective, x0, bounds=bounds, **params)

        shifts = np.insert(result.x, ref_idx, 0.0)
        master = _assemble_master_curve(data, temperatures, shifts)
        runtime = time.time() - t0

        return MethodResult(
            method_name='mastercurves-style GP+MAP',
            temperatures=temperatures,
            log_shift_factors=shifts,
            T_ref=T_ref,
            master_curve=master,
            runtime_s=runtime,
            extra_info={
                'modulus': self.modulus,
                'final_loss': float(result.fun),
                'optimizer_success': bool(result.success),
                'nfev': int(result.nfev),
            },
        )

    @staticmethod
    def _fit_single_gp(log_f, log_y):
        """Fit a GP with kernel = RationalQuadratic + Constant + White."""
        # Composite kernel (matches mastercurves)
        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * RationalQuadratic(length_scale=1.0, alpha=1.0,
                                 length_scale_bounds=(1e-2, 1e2),
                                 alpha_bounds=(1e-2, 1e2))
            + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 1e0))
        )
        gp = GaussianProcessRegressor(
            kernel=kernel, n_restarts_optimizer=2,
            normalize_y=True, alpha=1e-8,
        )
        gp.fit(log_f.reshape(-1, 1), log_y)
        return gp

    def _neg_log_posterior(self, shifts, temperatures, gps, log_data,
                            modulus_idx):
        """Sum of pairwise GP-based negative log-likelihoods over adjacent pairs."""
        total = 0.0
        n = len(temperatures)
        # Also a small smoothness prior to help convergence
        diffs = np.diff(shifts)
        prior = 0.01 * np.sum(diffs ** 2)
        total += prior

        for i in range(n - 1):
            T_a = temperatures[i]
            T_b = temperatures[i + 1]
            log_f_a = log_data[T_a][0]
            log_y_a = log_data[T_a][modulus_idx]
            log_f_b = log_data[T_b][0]
            log_y_b = log_data[T_b][modulus_idx]

            shifted_f_a = log_f_a + shifts[i]
            shifted_f_b = log_f_b + shifts[i + 1]

            lo = max(shifted_f_a.min(), shifted_f_b.min())
            hi = min(shifted_f_a.max(), shifted_f_b.max())
            if hi <= lo:
                # Penalize gap
                total += 1.0 * (lo - hi) ** 2
                continue

            grid = np.linspace(lo, hi, self.n_overlap_points)

            # Evaluate GP_a at grid, compare with shifted B's data interpolated at grid
            # Predictions of GP_a at grid (note: GP was fit on unshifted f, so we
            # need to query at grid - shift_a)
            grid_in_a_frame = (grid - shifts[i]).reshape(-1, 1)
            mean_a, std_a = gps[T_a].predict(grid_in_a_frame, return_std=True)

            # Interpolate B-shifted data at grid
            yb_at = np.interp(grid, shifted_f_b, log_y_b)

            sigma2 = std_a ** 2 + 1e-6
            nll_ab = np.sum((yb_at - mean_a) ** 2 / (2 * sigma2)
                              + 0.5 * np.log(sigma2))

            # Symmetric: GP_b vs A-shifted data
            grid_in_b_frame = (grid - shifts[i + 1]).reshape(-1, 1)
            mean_b, std_b = gps[T_b].predict(grid_in_b_frame, return_std=True)
            ya_at = np.interp(grid, shifted_f_a, log_y_a)
            sigma2_b = std_b ** 2 + 1e-6
            nll_ba = np.sum((ya_at - mean_b) ** 2 / (2 * sigma2_b)
                              + 0.5 * np.log(sigma2_b))

            total += (nll_ab + nll_ba) / self.n_overlap_points

        return float(total)


# ======================================================================
# Method 3: CFS — Closed-Form Shifting (Gergesova et al. 2011)
# ======================================================================

class CFSMethod:
    """Closed-Form Shifting (Gergesova 2011) — horizontal distance at
    matching modulus.

    For each adjacent temperature pair, samples a set of modulus levels
    common to both curves. At each level Y_k, computes the horizontal
    distance dx_k between the two curves (via inverse interpolation).
    The pairwise shift is the median of these distances. Shifts accumulate
    outward from the reference temperature.

    This is the gold-standard sequential method in viscoelastic literature.
    Different from PyviscoMethod which uses VERTICAL distance.

    Reference: Gergesova M., Zupancic B., Saprunov I., Emri I. (2011),
    "The closed form t-T-P shifting (CFS) algorithm", J. Rheology 55(1):1-16.
    DOI: 10.1122/1.3503529

    Parameters
    ----------
    modulus : {'Storage', 'Loss'}
        Which modulus to use. Note: Loss modulus is non-monotonic (has a
        peak); CFS may give unreliable results unless restricted to one
        side of the peak. Default: 'Storage' (always monotonic).
    n_levels : int
        Number of modulus levels to sample for the median.
    """

    def __init__(self, modulus='Storage', n_levels=50):
        if modulus not in ('Storage', 'Loss'):
            raise ValueError("modulus must be 'Storage' or 'Loss'")
        self.modulus = modulus
        self.n_levels = n_levels

    def build(self, data, T_ref):
        t0 = time.time()
        temperatures = np.array(sorted(data.keys()))
        if T_ref not in temperatures:
            T_ref = float(temperatures[np.argmin(np.abs(temperatures - T_ref))])
        ref_idx = int(np.where(temperatures == T_ref)[0][0])

        log_data = _prepare_log_data(data, temperatures)
        modulus_idx = 1 if self.modulus == 'Storage' else 2

        n = len(temperatures)
        shifts = np.zeros(n)

        # Right side
        for i in range(ref_idx + 1, n):
            log_f_a = log_data[temperatures[i - 1]][0]
            log_y_a = log_data[temperatures[i - 1]][modulus_idx]
            log_f_b = log_data[temperatures[i]][0]
            log_y_b = log_data[temperatures[i]][modulus_idx]
            shifts[i] = self._cfs_pair(log_f_a, log_y_a, shifts[i - 1],
                                         log_f_b, log_y_b)

        # Left side
        for i in range(ref_idx - 1, -1, -1):
            log_f_a = log_data[temperatures[i + 1]][0]
            log_y_a = log_data[temperatures[i + 1]][modulus_idx]
            log_f_b = log_data[temperatures[i]][0]
            log_y_b = log_data[temperatures[i]][modulus_idx]
            shifts[i] = self._cfs_pair(log_f_a, log_y_a, shifts[i + 1],
                                         log_f_b, log_y_b)

        master = _assemble_master_curve(data, temperatures, shifts)
        runtime = time.time() - t0

        return MethodResult(
            method_name='CFS (Gergesova 2011)',
            temperatures=temperatures,
            log_shift_factors=shifts,
            T_ref=T_ref,
            master_curve=master,
            runtime_s=runtime,
            extra_info={'modulus': self.modulus, 'n_levels': self.n_levels},
        )

    def _cfs_pair(self, log_f_a, log_y_a, shift_a, log_f_b, log_y_b):
        """Pairwise CFS shift via inverse interpolation."""
        f_a_shifted = log_f_a + shift_a
        y_lo = max(log_y_a.min(), log_y_b.min())
        y_hi = min(log_y_a.max(), log_y_b.max())
        if y_hi <= y_lo:
            return 0.0
        levels = np.linspace(y_lo, y_hi, self.n_levels)
        oa = np.argsort(log_y_a)
        ob = np.argsort(log_y_b)
        x_a_at = np.interp(levels, log_y_a[oa], f_a_shifted[oa])
        x_b_at = np.interp(levels, log_y_b[ob], log_f_b[ob])
        return float(np.median(x_a_at - x_b_at))


# ======================================================================
# Method 4: Minimum Arc Length (Bae et al. 2015)
# ======================================================================

class MinArcLengthMethod:
    """Minimum Arc Length - global geometry-based shifting.

    The total arc length of the assembled master curve in (log f, log E')
    space is

        L = sum_k sqrt((dx_k)^2 + (dy_k)^2)

    where (dx_k, dy_k) are the differences between adjacent points after
    sorting by reduced frequency. A perfectly aligned master curve has
    minimum arc length (it traces a smooth single line). Misalignment
    introduces zigzags that increase L.

    Deviation from the original papers: the geometric arc-length
    algorithm of Bae et al. 2011 / Cho 2009 proceeds sequentially
    between adjacent temperature pairs after a polynomial pre-smooth.
    Here we optimize all shift factors simultaneously via L-BFGS-B on
    the raw data, warm-started from CFS, which avoids error accumulation
    along the temperature chain.

    References
    ----------
    * Bae, J.-E., Cho, K.S., Seo, K.-H., Kang, D.-G. (2011).
      "Application of geometric algorithm of time-temperature
      superposition to linear viscoelasticity of rubber compounds."
      Korea-Australia Rheology Journal 23(2), 81-87.
      DOI: https://doi.org/10.1007/s13367-011-0011-9
    * Cho, K.S. (2009). "Geometric interpretation method for the time-
      temperature superposition of linear viscoelastic materials."
      Journal of Rheology 53(5), 1239-1262.
      DOI: https://doi.org/10.1122/1.3156005
    * Maiti, A. (2016). "A geometry-based approach to determining
      time-temperature superposition shifts in aging experiments."
      Rheologica Acta 55, 83-90.
      DOI: https://doi.org/10.1007/s00397-015-0898-z

    Parameters
    ----------
    modulus : {'Storage', 'Loss', 'Both', 'TanDelta'}
        Which viscoelastic function to evaluate the arc length for:

        * ``'Storage'`` / ``'Loss'``: use a single modulus channel.
        * ``'Both'``: ``L = L_storage + L_loss`` (default).
        * ``'TanDelta'``: use ``log10(tan delta) = log10(Loss) -
          log10(Storage)``. This matches the original Bae et al. 2011
          paper, which uses tan-delta precisely because it is
          invariant to vertical shifts of the moduli.
    shift_bounds : tuple
        (lo, hi) bounds on each free shift in log10 decades.
    """

    def __init__(self, modulus='Both', shift_bounds=(-15.0, 15.0)):
        if modulus not in ('Storage', 'Loss', 'Both', 'TanDelta'):
            raise ValueError(
                "modulus must be 'Storage', 'Loss', 'Both', or 'TanDelta'"
            )
        self.modulus = modulus
        self.shift_bounds = shift_bounds

    def build(self, data, T_ref):
        t0 = time.time()
        temperatures = np.array(sorted(data.keys()))
        if T_ref not in temperatures:
            T_ref = float(temperatures[np.argmin(np.abs(temperatures - T_ref))])
        ref_idx = int(np.where(temperatures == T_ref)[0][0])

        log_data = _prepare_log_data(data, temperatures)

        # Initial guess: warm-start from CFS (much better than linear)
        cfs = CFSMethod(modulus='Storage', n_levels=50)
        cfs_res = cfs.build(data, T_ref=T_ref)
        x0_full = cfs_res.log_shift_factors.copy()
        x0 = np.delete(x0_full, ref_idx)
        bounds = [self.shift_bounds] * len(x0)

        def _arc_length(shift_vector):
            shifts = np.insert(shift_vector, ref_idx, 0.0)
            # Build all (x, y) points from all curves
            xs_all = []
            ys_all_S = []
            ys_all_L = []
            ys_all_TD = []
            for i, T in enumerate(temperatures):
                log_f, log_S, log_L = log_data[T]
                xs_all.append(log_f + shifts[i])
                ys_all_S.append(log_S)
                ys_all_L.append(log_L)
                # log10(tan delta) = log10(Loss) - log10(Storage)
                ys_all_TD.append(log_L - log_S)
            xs = np.concatenate(xs_all)
            yS = np.concatenate(ys_all_S)
            yL = np.concatenate(ys_all_L)
            yTD = np.concatenate(ys_all_TD)
            order = np.argsort(xs)
            xs = xs[order]
            yS = yS[order]
            yL = yL[order]
            yTD = yTD[order]
            dx = np.diff(xs)
            L_total = 0.0
            if self.modulus in ('Storage', 'Both'):
                dy = np.diff(yS)
                L_total += float(np.sum(np.sqrt(dx ** 2 + dy ** 2)))
            if self.modulus in ('Loss', 'Both'):
                dy = np.diff(yL)
                L_total += float(np.sum(np.sqrt(dx ** 2 + dy ** 2)))
            if self.modulus == 'TanDelta':
                # Paper fidelity: arc length of (log f_reduced, log tan delta)
                dy = np.diff(yTD)
                L_total = float(np.sum(np.sqrt(dx ** 2 + dy ** 2)))
            return L_total

        from scipy.optimize import minimize as _minimize
        result = _minimize(_arc_length, x0, bounds=bounds,
                            method='L-BFGS-B',
                            options={'maxiter': 500, 'ftol': 1e-10})

        shifts = np.insert(result.x, ref_idx, 0.0)
        master = _assemble_master_curve(data, temperatures, shifts)
        runtime = time.time() - t0

        return MethodResult(
            method_name='MinArcLength (Bae et al. 2011 / Cho 2009)',
            temperatures=temperatures,
            log_shift_factors=shifts,
            T_ref=T_ref,
            master_curve=master,
            runtime_s=runtime,
            extra_info={
                'modulus': self.modulus,
                'final_arc_length': float(result.fun),
                'optimizer_success': bool(result.success),
            },
        )


# ======================================================================
# Method 5: MNAT — Derivative-Based (Naya et al. / TTS R package)
# ======================================================================

class MNATMethod:
    """MNAT - derivative-based shifting (TTS R package).

    For each curve, fit a smooth B-spline. For each adjacent pair, find
    the shift that minimizes the L1 distance between the FIRST DERIVATIVES
    of the two splines in their overlap region. Matching derivatives
    rather than absolute values is robust to small vertical offsets and
    captures the local shape of the curve.

    Deviation note: the Meneses/Naya 2023 paper (Eq. 9) gives a
    closed-form "L1-area divided by property range" estimator; our
    implementation directly minimizes the L1 of derivative values via
    ``minimize_scalar``. The two are closely related but not identical.

    Reference: Meneses A., Naya S., Francisco-Fernandez M.,
    Lopez-Beceiro J., Gracia-Fernandez C., Tarrio-Saavedra J. (2023).
    "TTS package: Computational tools for the application of the Time
    Temperature Superposition principle." Heliyon 9(5):e15816.
    DOI: https://doi.org/10.1016/j.heliyon.2023.e15816
    Open access: https://pmc.ncbi.nlm.nih.gov/articles/PMC10192834/

    Parameters
    ----------
    modulus : {'Storage', 'Loss'}
    spline_smoothing : float
        Smoothing factor `s` for UnivariateSpline (0 = interpolating).
    n_grid : int
        Number of points to evaluate derivatives in overlap region.
    shift_bounds : tuple
        (lo, hi) bounds on the per-pair shift search.
    """

    def __init__(self, modulus='Storage', spline_smoothing=0.001,
                 n_grid=80, shift_bounds=(-20.0, 20.0)):
        if modulus not in ('Storage', 'Loss'):
            raise ValueError("modulus must be 'Storage' or 'Loss'")
        self.modulus = modulus
        self.spline_smoothing = spline_smoothing
        self.n_grid = n_grid
        self.shift_bounds = shift_bounds

    def build(self, data, T_ref):
        t0 = time.time()
        temperatures = np.array(sorted(data.keys()))
        if T_ref not in temperatures:
            T_ref = float(temperatures[np.argmin(np.abs(temperatures - T_ref))])
        ref_idx = int(np.where(temperatures == T_ref)[0][0])

        log_data = _prepare_log_data(data, temperatures)
        modulus_idx = 1 if self.modulus == 'Storage' else 2

        # Fit a spline derivative function per curve
        splines = {}
        for T in temperatures:
            log_f = log_data[T][0]
            log_y = log_data[T][modulus_idx]
            try:
                # k=3 cubic spline. s controls smoothing.
                spl = UnivariateSpline(log_f, log_y,
                                        k=min(3, len(log_f) - 1),
                                        s=self.spline_smoothing * len(log_f))
            except Exception:
                # Fallback: degree-2 with no smoothing
                spl = UnivariateSpline(log_f, log_y, k=2, s=0)
            splines[T] = spl

        n = len(temperatures)
        # Warm-start from CFS to get a good starting point for the
        # local search at each pair (derivatives can be noisy).
        cfs = CFSMethod(modulus=self.modulus, n_levels=50)
        cfs_res = cfs.build(data, T_ref=T_ref)
        cfs_shifts = cfs_res.log_shift_factors
        shifts = cfs_shifts.copy()
        shifts[ref_idx] = 0.0

        # Refine each pair via derivative matching
        # Right side
        for i in range(ref_idx + 1, n):
            T_a = temperatures[i - 1]
            T_b = temperatures[i]
            shifts[i] = self._derivative_match_shift_warmed(
                log_data[T_a][0], splines[T_a], shifts[i - 1],
                log_data[T_b][0], splines[T_b],
                init_shift_b=cfs_shifts[i],
            )

        # Left side
        for i in range(ref_idx - 1, -1, -1):
            T_a = temperatures[i + 1]
            T_b = temperatures[i]
            shifts[i] = self._derivative_match_shift_warmed(
                log_data[T_a][0], splines[T_a], shifts[i + 1],
                log_data[T_b][0], splines[T_b],
                init_shift_b=cfs_shifts[i],
            )

        # Enforce monotonicity post-hoc (small tolerance)
        for i in range(1, n):
            if shifts[i] > shifts[i - 1]:
                shifts[i] = shifts[i - 1] - 0.05

        master = _assemble_master_curve(data, temperatures, shifts)
        runtime = time.time() - t0

        return MethodResult(
            method_name='MNAT (Naya 2023)',
            temperatures=temperatures,
            log_shift_factors=shifts,
            T_ref=T_ref,
            master_curve=master,
            runtime_s=runtime,
            extra_info={'modulus': self.modulus,
                         'spline_smoothing': self.spline_smoothing},
        )

    def _derivative_match_shift_warmed(self, log_f_a, spl_a, shift_a,
                                         log_f_b, spl_b, init_shift_b):
        """Find shift_b that aligns the derivative of curve B onto A.

        Searches in a narrow window around init_shift_b (warm-started by CFS).
        """
        d_a = spl_a.derivative()
        d_b = spl_b.derivative()
        f_a_shifted = log_f_a + shift_a

        def _obj(sv):
            f_b_shifted = log_f_b + sv
            lo = max(f_a_shifted.min(), f_b_shifted.min())
            hi = min(f_a_shifted.max(), f_b_shifted.max())
            if hi <= lo:
                return 1e6
            grid = np.linspace(lo, hi, self.n_grid)
            try:
                da_vals = d_a(grid - shift_a)
                db_vals = d_b(grid - sv)
            except Exception:
                return 1e6
            # L1 distance is more robust to spline-derivative noise
            return float(np.mean(np.abs(da_vals - db_vals)))

        # Search in a window of +/- 1.5 decades around the CFS estimate.
        # Clamp the window inside shift_bounds; if the window collapses,
        # widen it to a small minimum width.
        lo = max(init_shift_b - 1.5, self.shift_bounds[0])
        hi = min(init_shift_b + 1.5, self.shift_bounds[1])
        if hi <= lo:
            # init outside bounds; fall back to the global bounds
            lo, hi = self.shift_bounds
            if hi <= lo:
                return float(init_shift_b)
        res = minimize_scalar(_obj, bounds=(lo, hi), method='bounded')
        return float(res.x)
