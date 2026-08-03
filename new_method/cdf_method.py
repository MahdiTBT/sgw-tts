"""CDF-based global TTS shifting method (Method H).

This module models the master curve of the (normalized) storage modulus
``u(log f) = (log10 E' - log10 E_inf) / (log10 E_0 - log10 E_inf)`` as a
single parametric CDF ``F(log_f; mu, sigma)`` shared by all temperatures,
and fits per-temperature horizontal shifts ``log10(a_T_i)`` so the
union of shifted points overlaps the single master CDF. The glassy and
rubbery asymptotes ``log10 E_0`` and ``log10 E_inf`` are taken from the
global data extremes (this replaces the paper's free-parameter fit of
``E_0`` / ``E_inf`` on relaxation-modulus data).

Two CDF families are supported: logistic and Gumbel (extreme value).

Algorithmic notes
-----------------
This is adapted from Alvarez-Vazquez et al. 2020 to the DMA
frequency-domain setting:

* The original paper operates on the relaxation modulus ``E(t)`` and
  treats ``1 - E*(t)`` as a CDF over log-time. Here we operate on the
  storage modulus ``E'(f)`` (monotonically increasing with log f) and
  treat the normalized ``E'`` directly as a CDF over log-frequency.
* The paper uses a single shared shape parameter (``sigma``) across all
  temperatures, with per-temperature ``mu_i`` absorbed into a smooth
  ``Q(T*)``. Our implementation shares ``sigma`` across all T but leaves
  the shifts ``log10(a_T_i)`` free (no WLF/Arrhenius prior), so that
  the method output can be fed into a subsequent temperature-model fit.
* Because every DMA temperature measurement typically covers the same
  narrow frequency window (~3 decades), fitting each curve to its own
  CDF independently (as in earlier versions of this module) produces
  ``mu_i`` values dominated by the window center; the resulting shifts
  are artificially small. The shared-shape joint formulation below
  avoids this by forcing every shifted curve to lie on a single global
  CDF; discrimination between curves then comes from *overlap* on the
  master curve, not from per-curve location alone.

References
----------
Alvarez-Vazquez, A., Fernandez-Canteli, A., Castillo Ron, E.,
Fernandez Fernandez, P., Muniz-Calvente, M., Lamela Rey, M.J. (2020).
"A Novel Approach to Describe the Time-Temperature Conversion among
Relaxation Curves of Viscoelastic Materials."
*Materials* (MDPI) 13(8), 1809.
DOI: https://doi.org/10.3390/ma13081809
Open access: https://pmc.ncbi.nlm.nih.gov/articles/PMC7215287/
"""

import logging
import time

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, differential_evolution, minimize
from scipy.special import erf

from .comparison_methods import (
    MethodResult, _assemble_master_curve, _prepare_log_data, CFSMethod,
)

logger = logging.getLogger(__name__)


def _logistic_cdf(x, mu, sigma):
    return 1.0 / (1.0 + np.exp(-(x - mu) / sigma))


def _gumbel_cdf(x, mu, sigma):
    z = (x - mu) / sigma
    return np.exp(-np.exp(-z))


def _normal_cdf(x, mu, sigma):
    """Standard normal CDF used in Alvarez-Vazquez et al. 2020, Eq. (10)."""
    return 0.5 * (1.0 + erf((x - mu) / (sigma * np.sqrt(2.0))))


_CDF_FAMILIES = {
    'logistic': _logistic_cdf,
    'gumbel': _gumbel_cdf,
    'normal': _normal_cdf,
}


class CDFMethod:
    """Global CDF-based TTS shifting (Method H, Alvarez-Vazquez 2020).

    Fits a single parametric CDF ``F(log_f; mu, sigma)`` to the union
    of all temperatures' normalized storage-modulus data, with one
    horizontal shift ``log10(a_T_i)`` per temperature. The master-curve
    CDF shape is shared across temperatures (following the paper's use
    of a single ``sigma`` for all T); the ``log10(a_T_i)`` values are
    the quantities of interest.

    Parameters
    ----------
    family : {'logistic', 'gumbel', 'normal'}
        CDF family for the master curve (default 'logistic'). The paper
        uses 'normal' (Eq. 10) and 'gumbel' (Eq. 14) distributions;
        'logistic' is a convenient close analogue of 'normal' with a
        closed-form CDF.
    joint : bool
        If True (default), perform the shared-shape joint optimization
        described above. If False, fall back to per-T independent fits
        (legacy behavior, retained for ablation studies).
    use_cfs_warmstart : bool
        If True (default), seed the joint optimization with CFS shift
        factors. Strongly recommended for DMA data with narrow measured
        frequency windows.
    use_differential_evolution : bool
        If True (default), run a DE global search before L-BFGS-B local
        refinement. Helps escape the trivial "shifts=0" local minimum
        when warm-start is unavailable.
    smoothness_weight : float
        Weight for a second-difference-of-shift-vs-T penalty; emulates
        the smooth ``Q(T*)`` shift-factor model used in Alvarez-Vazquez
        et al. 2020. Default 0.05.
    monotonicity_weight : float
        Weight for a penalty on positive consecutive differences of
        shift vs T (shifts should decrease with increasing T for
        frequency-domain master curves). Default 0.1.
    """

    def __init__(self, family='logistic', joint=True, use_cfs_warmstart=True,
                 use_differential_evolution=True, smoothness_weight=0.05,
                 monotonicity_weight=0.1):
        if family not in _CDF_FAMILIES:
            raise ValueError(
                f"family must be one of {list(_CDF_FAMILIES)}; got {family}"
            )
        self.family = family
        self.joint = joint
        self.use_cfs_warmstart = use_cfs_warmstart
        self.use_differential_evolution = use_differential_evolution
        self.smoothness_weight = smoothness_weight
        self.monotonicity_weight = monotonicity_weight
        self._cdf = _CDF_FAMILIES[family]

    def build(self, data, T_ref):
        t0 = time.time()
        temperatures = np.array(sorted(data.keys()))
        if T_ref not in temperatures:
            T_ref = float(temperatures[np.argmin(np.abs(temperatures - T_ref))])
        ref_idx = int(np.where(temperatures == T_ref)[0][0])
        log_data = _prepare_log_data(data, temperatures)

        # Optional CFS warm-start: seeds the joint optimization so it
        # starts near the CFS solution rather than at zero shifts.
        warm_shifts = np.zeros(len(temperatures))
        if self.use_cfs_warmstart:
            try:
                cfs_shifts = CFSMethod(modulus='Storage', n_levels=50).build(
                    data, T_ref=T_ref
                ).log_shift_factors
                if np.all(np.isfinite(cfs_shifts)):
                    warm_shifts = cfs_shifts
                else:
                    logger.warning(
                        "CDF: CFS warm-start produced non-finite shifts; "
                        "using zero warm-start."
                    )
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning(f"CDF: CFS warm-start failed ({exc}); "
                               f"using zero warm-start.")

        if self.joint:
            shifts, mu_master, sigma_master, mus_equiv = self._fit_joint_shared_shape(
                log_data, temperatures, ref_idx, warm_shifts
            )
            sigmas_equiv = np.full_like(mus_equiv, sigma_master)
        else:
            mus_equiv, sigmas_equiv = self._fit_independent(
                log_data, temperatures
            )
            mu_master = float(mus_equiv[ref_idx])
            sigma_master = float(np.median(sigmas_equiv))
            shifts = mus_equiv[ref_idx] - mus_equiv

        # Anchor exactly to ref_idx
        shifts = shifts - shifts[ref_idx]

        master = _assemble_master_curve(data, temperatures, shifts)
        runtime = time.time() - t0

        return MethodResult(
            method_name=f'CDF ({self.family}, Alvarez-Vazquez 2020)',
            temperatures=temperatures,
            log_shift_factors=shifts,
            T_ref=T_ref,
            master_curve=master,
            runtime_s=runtime,
            extra_info={
                'family': self.family,
                'joint': self.joint,
                'mu_master': mu_master,
                'sigma_master': sigma_master,
                'mus': mus_equiv.tolist(),
                'sigmas': sigmas_equiv.tolist(),
            },
        )

    @staticmethod
    def _normalize_global(log_S_all):
        """Normalize an array of log(E') values to [0, 1] using global
        min and max across all temperatures."""
        lo, hi = float(log_S_all.min()), float(log_S_all.max())
        if hi - lo < 1e-9:
            return None, lo, hi
        return (log_S_all - lo) / (hi - lo), lo, hi

    def _fit_independent(self, log_data, temperatures):
        """Legacy path: fit a separate CDF to each temperature's
        normalized E'. Produces artificially small shifts for narrow-
        window DMA data; kept only for ablation studies."""
        n = len(temperatures)
        mus = np.zeros(n)
        sigmas = np.zeros(n)
        for i, T in enumerate(temperatures):
            log_f, log_S, _ = log_data[T]
            lo, hi = log_S.min(), log_S.max()
            if hi - lo < 1e-9:
                logger.warning(f"CDF fit at T={T} skipped (flat curve)")
                mus[i] = float(np.median(log_f))
                sigmas[i] = 1.0
                continue
            u = (log_S - lo) / (hi - lo)
            try:
                p0 = (float(np.median(log_f)),
                      max(0.05, (log_f.max() - log_f.min()) / 6.0))
                popt, _ = curve_fit(
                    self._cdf, log_f, u, p0=p0, maxfev=5000,
                    bounds=([log_f.min() - 5, 1e-3],
                            [log_f.max() + 5, 1e3]),
                )
                mus[i] = popt[0]
                sigmas[i] = popt[1]
            except Exception as exc:
                logger.warning(f"CDF fit at T={T} failed ({exc}); using median")
                mus[i] = float(np.median(log_f))
                sigmas[i] = 1.0
        return mus, sigmas

    def _fit_joint_shared_shape(self, log_data, temperatures, ref_idx,
                                warm_shifts):
        """Joint fit of a single master CDF with shared shape and per-T
        horizontal shifts.

        Decision variables
        ------------------
        ``[shift_0, shift_1, ..., shift_{n-1}, mu_master, log_sigma]``
        with ``shift[ref_idx]`` constrained to zero (enforced by
        subtracting the reference shift after each iteration).

        Objective
        ---------
        Mean squared residual between globally normalized data and the
        master CDF evaluated at shifted log-frequency:

            sum_i sum_k ( u_i_k - F(log_f_i_k + shift_i; mu, sigma) )^2

        where ``u_i_k`` is normalized using the global min/max of
        ``log10 E'`` across all temperatures.
        """
        n = len(temperatures)
        cdf = self._cdf

        # Stack the data. Drop any points where log(E') is not finite
        # (e.g., negative/zero Storage or Loss after noise application).
        log_f_list = []
        log_S_list = []
        for T in temperatures:
            lf, lS, _ = log_data[T]
            finite = np.isfinite(lf) & np.isfinite(lS)
            log_f_list.append(lf[finite])
            log_S_list.append(lS[finite])

        if any(len(lf) < 3 for lf in log_f_list):
            logger.warning(
                "CDF joint fit: at least one temperature has < 3 finite "
                "points; falling back to independent per-T fit."
            )
            mus, sigmas = self._fit_independent(log_data, temperatures)
            shifts = mus[ref_idx] - mus
            return shifts, float(mus[ref_idx]), float(np.median(sigmas)), mus

        # Global normalization bounds.
        all_log_S = np.concatenate(log_S_list)
        u_all, lo, hi = self._normalize_global(all_log_S)
        if u_all is None:
            logger.warning("CDF joint fit: all curves flat; shifts set to 0")
            zeros = np.zeros(n)
            return zeros, 0.0, 1.0, zeros

        u_per_T = [(log_S - lo) / (hi - lo) for log_S in log_S_list]

        # Bounds for shifts: generous but finite. When a CFS warmstart
        # is provided we trust its scale; otherwise go wide.
        all_logf = np.concatenate(log_f_list)
        logf_span = float(all_logf.max() - all_logf.min())
        warm_span = float(
            np.max(np.abs(warm_shifts - warm_shifts[ref_idx]))
        ) if np.all(np.isfinite(warm_shifts)) else 0.0
        shift_bound = max(20.0, 4.0 * logf_span, 2.0 * warm_span + 5.0)

        # mu_master bounds: within the union of possibly-shifted frequencies.
        mu_lo = float(all_logf.min() - shift_bound)
        mu_hi = float(all_logf.max() + shift_bound)

        # Initial guesses (shift for ref index is dropped in the
        # free-variable vector below).
        shifts0 = warm_shifts - warm_shifts[ref_idx]
        mu0 = float(np.median(all_logf))
        sigma0 = max(0.5, logf_span / 4.0)

        # Anchor shift[ref_idx] = 0 by eliminating it from the variables.
        mask = np.ones(n, dtype=bool)
        mask[ref_idx] = False

        def unpack_full(x_free):
            shifts_ = np.zeros(n)
            shifts_[mask] = x_free[: n - 1]
            mu_ = x_free[n - 1]
            sigma_ = np.exp(x_free[n])
            return shifts_, mu_, sigma_

        T_arr = np.asarray(temperatures, dtype=float)

        def objective_free(x_free):
            shifts_, mu_, sigma_ = unpack_full(x_free)
            total = 0.0
            n_pts = 0
            for i in range(n):
                log_f = log_f_list[i]
                u = u_per_T[i]
                pred = cdf(log_f + shifts_[i], mu_, sigma_)
                total += float(np.sum((pred - u) ** 2))
                n_pts += len(u)
            data_cost = total / max(n_pts, 1)

            # Smoothness regularization: penalize large 2nd differences
            # of shift-vs-temperature. Analogous to the paper's use of a
            # smooth Q(T*) = exp(theta_1 T* + theta_0) model for shifts.
            if n >= 3 and self.smoothness_weight > 0.0:
                dT1 = T_arr[1:] - T_arr[:-1]
                ds1 = shifts_[1:] - shifts_[:-1]
                # Finite-difference first derivative on T.
                m_ = ds1 / np.maximum(dT1, 1e-9)
                # Second difference of slopes.
                curv = m_[1:] - m_[:-1]
                smooth_cost = float(np.mean(curv ** 2))
            else:
                smooth_cost = 0.0

            # Monotonicity regularization: shifts should decrease with
            # increasing T (for frequency-domain master curves built at
            # a reference in the middle of the T range). We penalize
            # positive consecutive differences of shift vs T.
            if n >= 2 and self.monotonicity_weight > 0.0:
                ds1 = shifts_[1:] - shifts_[:-1]
                mono_violations = np.maximum(ds1, 0.0)
                mono_cost = float(np.mean(mono_violations ** 2))
            else:
                mono_cost = 0.0

            return (data_cost
                    + self.smoothness_weight * smooth_cost
                    + self.monotonicity_weight * mono_cost)

        bounds_free = (
            [(-shift_bound, shift_bound)] * (n - 1)
            + [(mu_lo, mu_hi), (np.log(1e-2), np.log(1e2))]
        )
        x0_free = np.concatenate(
            [shifts0[mask], [mu0, np.log(max(sigma0, 1e-6))]]
        )

        # Optional global optimization via differential evolution to
        # escape the shifts=0 basin when no good warmstart is available.
        if self.use_differential_evolution:
            try:
                de_res = differential_evolution(
                    objective_free, bounds=bounds_free, x0=x0_free,
                    maxiter=150, popsize=15, tol=1e-8, seed=42,
                    polish=False, init='sobol',
                )
                if np.isfinite(de_res.fun) and de_res.fun < objective_free(x0_free):
                    x0_free = de_res.x
            except Exception as exc:  # pragma: no cover - defensive
                logger.debug(f"CDF: DE failed ({exc}); using warmstart.")

        result = minimize(
            objective_free, x0_free, bounds=bounds_free, method='L-BFGS-B',
            options={'maxiter': 500, 'ftol': 1e-10},
        )
        shifts, mu_master, sigma_master = unpack_full(result.x)

        # Ensure ref shift is exactly zero (robust to numerical jitter).
        shifts = shifts - shifts[ref_idx]

        # Derive the "equivalent mu_i" reported for inspection:
        # after shifting, each T has mu_i = mu_master - shifts[i].
        mus_equiv = mu_master - shifts

        return shifts, float(mu_master), float(sigma_master), mus_equiv
