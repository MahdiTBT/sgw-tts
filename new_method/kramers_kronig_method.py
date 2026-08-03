"""Kramers-Kronig consistency-based TTS shifting method (Method G).

This module implements a sequential pairwise shift algorithm in which the
optimal shift between two adjacent temperature curves is the one that
makes the partial master curve obey the Kramers-Kronig (KK) relation
between storage and loss modulus.

For a linear viscoelastic material, the storage and loss moduli are
related by the KK integral. A common local approximation is

    E''_KK(omega) ~= (pi/2) * |dE'(omega)/d(ln omega)|

When two temperature curves are correctly shifted onto a single master
curve, the loss modulus predicted by this KK relation from the merged
storage data should match the measured loss data. We use the mean
squared error between predicted and measured E'' as the alignment
objective for each pair, then accumulate the per-pair shifts outward
from a reference temperature.

References
----------
* Rouleau, L., Deu, J.-F., Legay, A., Le Lay, F. (2013).
  "Application of Kramers-Kronig relations to time-temperature
  superposition for viscoelastic materials."
  *Mechanics of Materials* 65, 66-75.
  DOI: https://doi.org/10.1016/j.mechmat.2013.06.001

* Lorenz, B., Pyckhout-Hintzen, W., Persson, B.N.J. (2014).
  "Master curves for elastomers from time-temperature superposition
  using Kramers-Kronig relations."
  *Polymer* 55(2), 565-571.
  DOI: https://doi.org/10.1016/j.polymer.2013.12.033

* Booij, H.C., Thoone, G.P.J.M. (1982). "Generalization of Kramers-Kronig
  transforms and some approximations of relations between viscoelastic
  quantities." *Rheologica Acta* 21, 15-24.
  DOI: https://doi.org/10.1007/BF01520701
"""

import logging
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from .comparison_methods import (
    MethodResult, _assemble_master_curve, _prepare_log_data, CFSMethod,
)

logger = logging.getLogger(__name__)


class KramersKronigMethod:
    """Sequential pairwise TTS shifting using Kramers-Kronig consistency.

    For each adjacent temperature pair the algorithm searches for the
    horizontal shift that minimizes the squared error between the
    measured loss modulus and the loss modulus predicted from the
    storage modulus via the BOOIJ-THOONE 1982 local approximation of
    the Kramers-Kronig relation:

        E''_KK(omega) ~= (pi/2) * |dE'(omega) / d(ln omega)|.

    Shifts accumulate outward from the reference temperature.

    Deviation note: Rouleau et al. 2013 (the paper cited in our
    benchmark as the "KK" method) explicitly argues that this local
    Booij-Thoone approximation is "not good enough" for experimental
    DMA data and instead uses the exact Parot-Duperray 2007 numerical
    integration combined with SIMULTANEOUS joint optimization of both
    horizontal and vertical shift coefficients. Our implementation is
    a simpler approximation of that idea and should be interpreted
    accordingly: the KK score is useful for RELATIVE comparison
    between methods, not as an absolute measure of KK consistency.

    Parameters
    ----------
    n_search : int
        Number of bracket evaluations passed to `scipy.optimize.minimize_scalar`
        as the `maxiter` option (default: 200).
    shift_bounds : tuple of float
        ``(lo, hi)`` bounds in log10(a_T) per pair (default: (-15, 15)).
    n_grid : int
        Number of grid points used in the overlap region for the local
        KK derivative.
    """

    def __init__(self, n_search=200, shift_bounds=(-15.0, 15.0),
                 n_grid=80):
        self.n_search = n_search
        self.shift_bounds = shift_bounds
        self.n_grid = n_grid

    def build(self, data, T_ref):
        t0 = time.time()
        temperatures = np.array(sorted(data.keys()))
        if T_ref not in temperatures:
            T_ref = float(temperatures[np.argmin(np.abs(temperatures - T_ref))])
        ref_idx = int(np.where(temperatures == T_ref)[0][0])

        log_data = _prepare_log_data(data, temperatures)
        n = len(temperatures)

        # CFS warm-start: gives a per-pair shift estimate around which we
        # refine using the KK objective in a small +/- 2 decade window.
        # Without this warm-start the KK objective is degenerate over the
        # full shift_bounds range and the optimizer pins to a boundary.
        cfs_shifts = CFSMethod(modulus='Storage', n_levels=50).build(
            data, T_ref=T_ref
        ).log_shift_factors
        shifts = cfs_shifts.copy()
        shifts[ref_idx] = 0.0

        # Right side - refine each pair around the CFS estimate
        for i in range(ref_idx + 1, n):
            shifts[i] = self._kk_pair_shift(
                log_data[temperatures[i - 1]], shifts[i - 1],
                log_data[temperatures[i]],
                init_shift=cfs_shifts[i],
            )

        # Left side
        for i in range(ref_idx - 1, -1, -1):
            shifts[i] = self._kk_pair_shift(
                log_data[temperatures[i + 1]], shifts[i + 1],
                log_data[temperatures[i]],
                init_shift=cfs_shifts[i],
            )

        # Enforce monotonicity post-hoc
        for i in range(1, n):
            if shifts[i] > shifts[i - 1]:
                shifts[i] = shifts[i - 1] - 0.05

        master = _assemble_master_curve(data, temperatures, shifts)
        runtime = time.time() - t0

        return MethodResult(
            method_name='Kramers-Kronig (Rouleau 2013)',
            temperatures=temperatures,
            log_shift_factors=shifts,
            T_ref=T_ref,
            master_curve=master,
            runtime_s=runtime,
            extra_info={
                'n_search': self.n_search,
                'shift_bounds': self.shift_bounds,
            },
        )

    def _kk_pair_shift(self, log_data_a, shift_a, log_data_b,
                        init_shift=None, search_window=2.0):
        """Find shift_b minimising KK-prediction error between curves a and b.

        Searches in a narrow window of ``+/- search_window`` decades
        around ``init_shift`` (CFS warm-start), since the KK objective
        is highly multi-modal over the full shift_bounds range.
        """
        log_f_a, log_S_a, log_L_a = log_data_a
        log_f_b, log_S_b, log_L_b = log_data_b

        f_a_shifted = log_f_a + shift_a

        def _kk_error(sv):
            f_b_shifted = log_f_b + sv
            lo = max(f_a_shifted.min(), f_b_shifted.min())
            hi = min(f_a_shifted.max(), f_b_shifted.max())
            if hi - lo < 0.05:  # need at least 0.05 decade overlap
                return 1e6

            grid = np.linspace(lo, hi, self.n_grid)
            # Combine the two storage curves on the grid (mean of two interpolants)
            S_a = np.interp(grid, f_a_shifted, log_S_a)
            S_b = np.interp(grid, f_b_shifted, log_S_b)
            log_S_merged = 0.5 * (S_a + S_b)

            # KK prediction of E'': (pi/2) |dE'/d(ln omega)|
            S_lin = 10 ** log_S_merged
            ln_omega = (np.log10(2 * np.pi) + grid) * np.log(10.0)
            dS_dln = np.gradient(S_lin, ln_omega)
            L_pred = (np.pi / 2.0) * np.abs(dS_dln)
            log_L_pred = np.log10(np.where(L_pred > 0, L_pred, 1e-30))

            # Measured E'' from the two curves merged on the grid
            L_a = np.interp(grid, f_a_shifted, log_L_a)
            L_b = np.interp(grid, f_b_shifted, log_L_b)
            log_L_meas = 0.5 * (L_a + L_b)

            return float(np.mean((log_L_pred - log_L_meas) ** 2))

        # Narrow search around CFS warm-start
        if init_shift is None:
            lo, hi = self.shift_bounds
        else:
            lo = max(init_shift - search_window, self.shift_bounds[0])
            hi = min(init_shift + search_window, self.shift_bounds[1])
            if hi <= lo:
                lo, hi = self.shift_bounds
        res = minimize_scalar(
            _kk_error,
            bounds=(lo, hi),
            method='bounded',
            options={'maxiter': self.n_search},
        )
        return float(res.x)
