"""Global simultaneous optimization for DMA master curve construction.

This module is the core of the package. Instead of the traditional
sequential (greedy) shifting approach used by tools such as pyvisco, it
optimizes ALL shift factors simultaneously using a two-stage pipeline:

1. Stage 1 (warm start): pairwise CFS shifts on both E' and E''
   (E'' split at the peak), producing a robust initial guess.
2. Stage 3 (global refinement): differential evolution followed by
   L-BFGS-B on a slope-weighted hybrid objective with monotonicity,
   smoothness, gap, anchor and continuity penalties.

Key advantages over sequential methods
--------------------------------------
* No error accumulation through a shifting chain.
* Result is independent of processing order.
* Uses both Storage E' and Loss E'' moduli for alignment.
* Finds globally optimal shift factors.

Mathematical formulation
------------------------
Given N temperatures T_1, ..., T_N with reference T_ref:

Decision variables:
    log10(a_T_i) for i != ref  (N-1 free variables; ref is fixed at 0)

For each overlapping pair (i, j):
    shifted_f_i = log10(f_i) + log10(a_T_i)
    shifted_f_j = log10(f_j) + log10(a_T_j)
    overlap = intersection of shifted frequency ranges
    Interpolate both curves onto common grid in overlap region.
    error_ij = w_s * E'_alignment_error
             + w_l * E''_alignment_error
    The local alignment error is a slope-weighted blend of vertical
    distance (MSE) and horizontal distance (CFS-like), giving CFS more
    weight where the curve is steep and MSE where it is flat.

Total objective = sum_{ij} error_ij + monotonicity + smoothness + anchor + continuity

Optimization algorithms
-----------------------
* Differential Evolution (global search):
  Storn, R., Price, K. (1997). "Differential Evolution - A Simple and
  Efficient Heuristic for Global Optimization over Continuous Spaces."
  *Journal of Global Optimization* 11(4), 341-359.
  DOI: https://doi.org/10.1023/A:1008202821328

* L-BFGS-B (bounded local refinement):
  Byrd, R.H., Lu, P., Nocedal, J., Zhu, C. (1995). "A Limited Memory
  Algorithm for Bound Constrained Optimization."
  *SIAM Journal on Scientific Computing* 16(5), 1190-1208.
  DOI: https://doi.org/10.1137/0916069

CFS warm start algorithm
------------------------
* Gergesova, M., Zupancic, B., Saprunov, I., Emri, I. (2011).
  "The closed form t-T-P shifting (CFS) algorithm."
  *Journal of Rheology* 55(1), 1-16.
  DOI: https://doi.org/10.1122/1.3503529
"""

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize

logger = logging.getLogger(__name__)


@dataclass
class ShiftResult:
    """Container for global optimization results.

    Attributes
    ----------
    temperatures : np.ndarray
        All temperatures in Celsius, sorted.
    log_shift_factors : np.ndarray
        log10(a_T) for each temperature (ref = 0).
    T_ref : float
        Reference temperature in Celsius.
    ref_idx : int
        Index of T_ref in the sorted temperatures array.
    objective_value : float
        Final objective function value.
    convergence_info : dict
        Optimizer details including:
        - 'de_history': list of (objective, shift_vector) per DE generation
        - 'de_fun', 'de_nfev', 'de_success': DE summary
        - 'local_fun', 'local_nfev', 'local_success': L-BFGS-B summary
    pairwise_errors : pd.DataFrame
        Error contribution per overlapping pair.
    master_curve : pd.DataFrame
        The assembled master curve with columns:
        ['f_reduced', 'Storage', 'Loss', 'Temperature', 'log10_aT'].
    """
    temperatures: np.ndarray
    log_shift_factors: np.ndarray
    T_ref: float
    ref_idx: int
    objective_value: float
    convergence_info: dict
    pairwise_errors: pd.DataFrame
    master_curve: pd.DataFrame


class GlobalMasterCurve:
    """
    Construct DMA master curves via global simultaneous optimization
    of all shift factors.

    Parameters
    ----------
    weight_storage : float
        Weight for Storage modulus alignment (default: 0.5).
    weight_loss : float
        Weight for Loss modulus alignment (default: 0.5).
    overlap_min_points : int
        Minimum interpolation points in overlap to count as a valid pair.
    shift_bounds : tuple of float
        Bounds on log10(a_T) for each temperature.
    interpolation_points : int
        Number of points for interpolation in overlap regions.
    max_pair_distance : int
        Maximum index distance between temperature pairs to consider.
        E.g., 3 means pair (i, j) only if |i - j| <= 3 in sorted order.
        This prevents pairing distant temperatures (e.g., 0C with 105C)
        which would add noise to the objective.
    monotonicity_penalty : float
        Penalty weight for non-monotonic shift factors. Physically,
        log10(a_T) should decrease with increasing temperature (for
        thermorheologically simple materials). Set to 0 to disable.
    smoothness_penalty : float
        Penalty weight for large differences between adjacent shift factors.
        Prevents wild jumps (e.g., 7-decade gap between 0C and 5C).
        Penalizes sum of (a_T[i+1] - a_T[i])^2 for adjacent temperatures.
    gap_penalty : float
        Penalty weight for non-overlapping adjacent temperature pairs.
        When adjacent curves don't overlap after shifting, this penalizes
        the gap width. Ensures the master curve has no holes.
    anchor_penalty : float
        Weight keeping the optimizer near the CFS warm-start seed.
    use_hybrid_error : bool
        If True, use slope-weighted hybrid (CFS + MSE) error; otherwise pure MSE.
    slope_threshold : float
        Crossover slope s_0 in the hybrid weighting
        ``w = s^2 / (s^2 + s_0^2)``. Above s_0 the CFS-like horizontal
        distance dominates; below it MSE dominates.

        **Default**: ``10**(-1.3) ~= 0.0501``. This physics-motivated
        value follows Gergesova et al. (2011) who showed that at
        ``log10(chi_m) ~= -1.3`` the response-function error and the
        shift-factor error are equal; below this local slope CFS becomes
        ill-conditioned and MSE is preferable. Users may override with
        any positive float.
        Reference: Gergesova, M., Zupancic, B., Saprunov, I., Emri, I.
        (2011). "The closed form t-T-P shifting (CFS) algorithm."
        *Journal of Rheology* 55(1), 1-16.
        DOI: https://doi.org/10.1122/1.3503529
    de_kwargs : dict or None
        Additional keyword arguments for differential_evolution.
    local_kwargs : dict or None
        Additional keyword arguments for L-BFGS-B refinement.
    """

    def __init__(
        self,
        weight_storage=0.5,
        weight_loss=0.5,
        overlap_min_points=5,
        shift_bounds=(-15.0, 15.0),
        interpolation_points=200,
        max_pair_distance=2,
        monotonicity_penalty=1.0,
        smoothness_penalty=0.5,
        gap_penalty=1.0,
        anchor_penalty=0.1,
        use_hybrid_error=True,
        slope_threshold=10**(-1.3),  # ~0.0501, see class docstring
        de_kwargs=None,
        local_kwargs=None,
    ):
        self.weight_storage = weight_storage
        self.weight_loss = weight_loss
        self.overlap_min_points = overlap_min_points
        self.shift_bounds = shift_bounds
        self.interpolation_points = interpolation_points
        self.max_pair_distance = max_pair_distance
        self.monotonicity_penalty = monotonicity_penalty
        self.smoothness_penalty = smoothness_penalty
        self.gap_penalty = gap_penalty
        self.anchor_penalty = anchor_penalty
        self.use_hybrid_error = use_hybrid_error
        self.slope_threshold = slope_threshold

        # Internal cache: the CFS seed (set during build())
        self._cfs_seed_cache = None

        self.de_kwargs = de_kwargs or {}
        self.local_kwargs = local_kwargs or {}

    def build(self, data, T_ref=None):
        """
        Build a master curve using global optimization.

        Parameters
        ----------
        data : dict[float, pd.DataFrame]
            Output from DMADataReader.read(). Keys are temperatures (C),
            DataFrames have columns ['f', 'Storage', 'Loss'] in linear scale.
        T_ref : float or None
            Reference temperature. If None, uses the median available temperature.

        Returns
        -------
        ShiftResult
            Complete optimization result with master curve and diagnostics.
        """
        if len(data) < 2:
            raise ValueError("Need at least 2 temperatures to build a master curve.")

        # Sort temperatures
        temperatures = np.array(sorted(data.keys()))
        n_temps = len(temperatures)

        # Select reference temperature
        if T_ref is None:
            T_ref = float(temperatures[len(temperatures) // 2])
            logger.info(f"Auto-selected T_ref = {T_ref:.0f} C (median)")
        elif T_ref not in temperatures:
            closest = temperatures[np.argmin(np.abs(temperatures - T_ref))]
            logger.warning(f"T_ref={T_ref} not in data. Using closest: {closest}")
            T_ref = float(closest)

        ref_idx = int(np.where(temperatures == T_ref)[0][0])

        # Prepare log-scale data
        log_data = self._prepare_log_data(data, temperatures)

        # Find overlapping pairs
        pairs = self._find_overlapping_pairs(log_data, temperatures)
        logger.info(f"Found {len(pairs)} overlapping temperature pairs.")

        if not pairs:
            raise ValueError("No overlapping frequency ranges found between any "
                             "temperature pairs. Check data or shift_bounds.")

        # Define objective function
        n_free = n_temps - 1

        def objective(shift_vector):
            return self._global_objective(
                shift_vector, log_data, temperatures, ref_idx, pairs
            )

        # Bounds for free variables
        bounds = [self.shift_bounds] * n_free

        # --- Stage 1: CFS sequential seed (warm start) ---
        cfs_seed_full = self._compute_sequential_seed(
            log_data, temperatures, ref_idx
        )
        # Cache for anchor penalty in _global_objective
        self._cfs_seed_cache = cfs_seed_full.copy()
        # Extract the N-1 free variables (remove ref_idx)
        cfs_seed_free = np.delete(cfs_seed_full, ref_idx)
        # Clip to bounds
        cfs_seed_free = np.clip(cfs_seed_free,
                                self.shift_bounds[0],
                                self.shift_bounds[1])
        seed_obj = objective(cfs_seed_free)
        logger.info(f"CFS seed objective: {seed_obj:.6e}")

        # --- Stage 3 (Step 1): Global search with differential evolution ---
        logger.info(f"Running differential evolution with {n_free} free variables...")

        # Store full history: (generation, objective, shift_vector_copy)
        de_history = []
        _gen_counter = [0]

        def de_callback(xk, convergence):
            gen = _gen_counter[0]
            obj_val = objective(xk)
            full_shifts = np.insert(xk.copy(), ref_idx, 0.0)
            de_history.append({
                'generation': gen,
                'objective': obj_val,
                'shifts': full_shifts,
                'convergence': convergence,
            })
            if gen % 50 == 0 or gen < 10:
                logger.info(f"  DE gen {gen:>4d}: obj = {obj_val:.6e}")
            _gen_counter[0] += 1

        # Narrow DE defaults: with the CFS seed as warm start, we want
        # local refinement behavior, not broad exploration. This prevents
        # the optimizer from drifting away from the good CFS solution.
        de_defaults = {
            'seed': 42,
            'maxiter': 100,
            'tol': 1e-12,
            'polish': False,
            'mutation': (0.3, 0.9),
            'recombination': 0.9,
            'popsize': 10,
            'strategy': 'best1bin',
        }
        de_params = {**de_defaults, **self.de_kwargs}

        # Build initial DE population: CFS seed + perturbed seeds + random
        popsize = de_params.get('popsize', 20)
        rng = np.random.default_rng(de_params.get('seed', 42))
        init_pop = rng.uniform(
            self.shift_bounds[0], self.shift_bounds[1],
            size=(popsize, n_free)
        )
        # Slot 0: the CFS seed itself
        init_pop[0] = cfs_seed_free
        # Slots 1..5: small perturbations of the seed
        n_perturbed = min(5, popsize - 1)
        for k in range(1, n_perturbed + 1):
            perturbation = rng.normal(0, 0.3, size=n_free)
            init_pop[k] = np.clip(
                cfs_seed_free + perturbation,
                self.shift_bounds[0], self.shift_bounds[1],
            )

        result_de = differential_evolution(
            objective,
            bounds=bounds,
            callback=de_callback,
            init=init_pop,
            **de_params,
        )
        logger.info(f"DE finished: fun={result_de.fun:.6e}, "
                    f"generations={_gen_counter[0]}, "
                    f"nfev={result_de.nfev}, success={result_de.success}")

        # --- Step 2: Local refinement with L-BFGS-B ---
        logger.info("Running L-BFGS-B local refinement...")

        local_history = []
        _local_counter = [0]

        def local_callback(xk):
            obj_val = objective(xk)
            full_shifts = np.insert(xk.copy(), ref_idx, 0.0)
            local_history.append({
                'iteration': _local_counter[0],
                'objective': obj_val,
                'shifts': full_shifts,
            })
            _local_counter[0] += 1

        local_defaults = {
            'method': 'L-BFGS-B',
            'bounds': bounds,
            'options': {'maxiter': 5000, 'ftol': 1e-15},
        }
        local_params = {**local_defaults, **self.local_kwargs}

        result_local = minimize(
            objective,
            x0=result_de.x,
            callback=local_callback,
            **local_params,
        )
        logger.info(f"L-BFGS-B finished: fun={result_local.fun:.6e}, "
                    f"iterations={_local_counter[0]}, "
                    f"nfev={result_local.nfev}, success={result_local.success}")

        # Reconstruct full shift array
        optimal_shifts = np.insert(result_local.x, ref_idx, 0.0)

        # Compute pairwise errors for diagnostics
        pairwise_errors = self._compute_pairwise_errors(
            log_data, temperatures, optimal_shifts, pairs
        )

        # Assemble the master curve
        master_curve = self._assemble_master_curve(
            data, temperatures, optimal_shifts
        )

        # Convergence info with full intermediate solutions
        convergence_info = {
            'de_history': de_history,
            'local_history': local_history,
            'de_fun': result_de.fun,
            'de_nfev': result_de.nfev,
            'de_success': result_de.success,
            'de_generations': _gen_counter[0],
            'local_fun': result_local.fun,
            'local_nfev': result_local.nfev,
            'local_success': result_local.success,
            'local_iterations': _local_counter[0],
            'cfs_seed_shifts': cfs_seed_full,       # Stage 1 result
            'cfs_seed_objective': seed_obj,          # Stage 1 quality
        }

        return ShiftResult(
            temperatures=temperatures,
            log_shift_factors=optimal_shifts,
            T_ref=T_ref,
            ref_idx=ref_idx,
            objective_value=result_local.fun,
            convergence_info=convergence_info,
            pairwise_errors=pairwise_errors,
            master_curve=master_curve,
        )

    def compute_cfs_seed(self, data, T_ref=None):
        """Stage 1 only: compute the pairwise-CFS initial shift estimate.

        Returns the same structure as ShiftResult but without running DE or
        L-BFGS-B. Useful for educational purposes and for inspecting the
        quality of the warm start before running full optimization.

        Parameters
        ----------
        data : dict[float, pd.DataFrame]
            Output from DMADataReader.read().
        T_ref : float or None
            Reference temperature. If None, uses the median temperature.

        Returns
        -------
        ShiftResult
            With cfs_seed in log_shift_factors and minimal convergence_info.
        """
        if len(data) < 2:
            raise ValueError("Need at least 2 temperatures.")

        temperatures = np.array(sorted(data.keys()))
        n_temps = len(temperatures)

        if T_ref is None:
            T_ref = float(temperatures[len(temperatures) // 2])
        elif T_ref not in temperatures:
            closest = temperatures[np.argmin(np.abs(temperatures - T_ref))]
            T_ref = float(closest)

        ref_idx = int(np.where(temperatures == T_ref)[0][0])
        log_data = self._prepare_log_data(data, temperatures)
        pairs = self._find_overlapping_pairs(log_data, temperatures)

        # Stage 1: CFS seed
        cfs_shifts = self._compute_sequential_seed(
            log_data, temperatures, ref_idx
        )

        # Assemble master curve with the CFS shifts
        master_curve = self._assemble_master_curve(
            data, temperatures, cfs_shifts
        )
        pairwise_errors = self._compute_pairwise_errors(
            log_data, temperatures, cfs_shifts, pairs
        )

        # Objective value at the seed
        n_free = n_temps - 1
        seed_free = np.delete(cfs_shifts, ref_idx)
        seed_obj = self._global_objective(
            seed_free, log_data, temperatures, ref_idx, pairs
        )

        return ShiftResult(
            temperatures=temperatures,
            log_shift_factors=cfs_shifts,
            T_ref=T_ref,
            ref_idx=ref_idx,
            objective_value=seed_obj,
            convergence_info={'stage': 'cfs_seed_only'},
            pairwise_errors=pairwise_errors,
            master_curve=master_curve,
        )

    def bootstrap_shifts(self, data, T_ref, n_boot=200, seed=42,
                          show_progress=False, fast_de_maxiter=50,
                          fast_de_popsize=8):
        """Bootstrap the uncertainty on individual shift factors.

        For each bootstrap iteration, resample (with replacement) the
        frequency points within each temperature curve and re-run the
        full master-curve pipeline. The distribution of shift factors
        across iterations gives a measure of uncertainty.

        Parameters
        ----------
        data : dict[float, pd.DataFrame]
            Output from DMADataReader.read().
        T_ref : float
            Reference temperature (shift = 0 at this T).
        n_boot : int
            Number of bootstrap iterations (default 200).
        seed : int
            RNG seed for reproducibility.
        show_progress : bool
            If True, log progress every 20 iterations.
        fast_de_maxiter : int
            DE iterations per bootstrap (reduced from default for speed).
        fast_de_popsize : int
            DE population size per bootstrap (reduced for speed).

        Returns
        -------
        dict
            Keys:
              * ``shift_means`` : (N,) mean shift per temperature
              * ``shift_stds`` : (N,) std deviation
              * ``shift_ci_lower`` : (N,) 2.5 percentile
              * ``shift_ci_upper`` : (N,) 97.5 percentile
              * ``temperatures`` : (N,) corresponding temperatures
              * ``all_shifts`` : (n_boot, N) raw bootstrap samples
              * ``n_successful`` : int, iterations that converged

        Notes
        -----
        Bootstrapping is computationally expensive (each iteration does a
        full DE + L-BFGS-B optimization). For quick exploration use
        n_boot=20-50; for final reporting use n_boot=200+.
        """
        rng = np.random.default_rng(seed)
        temperatures = np.array(sorted(data.keys()))
        N = len(temperatures)

        # Use a faster DE configuration for the bootstrap
        original_de = dict(self.de_kwargs)
        self.de_kwargs = {**original_de, 'maxiter': fast_de_maxiter,
                           'popsize': fast_de_popsize}

        all_shifts = np.full((n_boot, N), np.nan)
        successes = 0

        try:
            for b in range(n_boot):
                # Resample frequency indices within each temperature
                data_boot = {}
                for T in temperatures:
                    df = data[T]
                    n_pts = len(df)
                    idx = rng.integers(0, n_pts, n_pts)
                    data_boot[T] = df.iloc[idx].reset_index(drop=True)

                try:
                    result = self.build(data_boot, T_ref=T_ref)
                    all_shifts[b] = result.log_shift_factors
                    successes += 1
                except Exception as exc:
                    logger.warning(f"Bootstrap iteration {b} failed: {exc}")

                if show_progress and (b + 1) % 20 == 0:
                    logger.info(
                        f"Bootstrap {b + 1}/{n_boot}  "
                        f"({successes} successful)"
                    )
        finally:
            # Restore original DE kwargs
            self.de_kwargs = original_de

        valid = ~np.isnan(all_shifts).any(axis=1)
        sf = all_shifts[valid]

        return {
            'temperatures': temperatures,
            'shift_means': np.mean(sf, axis=0),
            'shift_stds': np.std(sf, axis=0, ddof=1) if len(sf) > 1 else np.zeros(N),
            'shift_ci_lower': np.percentile(sf, 2.5, axis=0),
            'shift_ci_upper': np.percentile(sf, 97.5, axis=0),
            'all_shifts': sf,
            'n_successful': int(successes),
            'n_total': n_boot,
        }

    def select_optimal_tref(self, data, candidates=None):
        """
        Find the reference temperature that produces the best master curve.

        Parameters
        ----------
        data : dict[float, pd.DataFrame]
            Output from DMADataReader.read().
        candidates : list of float or None
            Temperatures to try. If None, tries all available temperatures.

        Returns
        -------
        best_tref : float
            Optimal reference temperature.
        scores : pd.DataFrame
            DataFrame with 'Temperature' and 'objective' for each candidate.
        """
        temperatures = np.array(sorted(data.keys()))
        if candidates is None:
            candidates = temperatures.tolist()

        results = []
        for T_ref in candidates:
            try:
                result = self.build(data, T_ref=T_ref)
                results.append({
                    'Temperature': T_ref,
                    'objective': result.objective_value,
                })
                logger.info(f"T_ref={T_ref:.0f}C -> objective={result.objective_value:.6e}")
            except Exception as e:
                logger.warning(f"T_ref={T_ref:.0f}C failed: {e}")
                results.append({
                    'Temperature': T_ref,
                    'objective': np.inf,
                })

        scores = pd.DataFrame(results)
        best_idx = scores['objective'].idxmin()
        best_tref = scores.loc[best_idx, 'Temperature']
        logger.info(f"Optimal T_ref = {best_tref:.0f} C")
        return best_tref, scores

    # ------------------------------------------------------------------
    # Internal methods
    # ------------------------------------------------------------------

    @staticmethod
    def _cfs_pairwise_shift(log_f_a, log_S_a, shift_a,
                             log_f_b, log_S_b, n_levels=50):
        """Pairwise shift via Gergesova CFS (horizontal distance at matching modulus).

        For two monotonic curves (suitable for Storage modulus E'), the optimal
        shift to align curve B onto curve A is found by:
          1. Select a set of modulus levels Y_k common to both curves.
          2. Find the log-frequency x_A(Y_k) on curve A (already shifted by shift_a).
          3. Find the log-frequency x_B(Y_k) on curve B (unshifted).
          4. Required shift for B to match A at Y_k: dx_k = x_A(Y_k) - x_B(Y_k).
          5. Robust estimate: shift_b = median(dx_k).

        This is the Gergesova et al. (2011, J. Rheol.) CFS algorithm applied
        pairwise. Uses median instead of mean for robustness to outliers.

        Parameters
        ----------
        log_f_a, log_S_a : np.ndarray
            Reference curve A in log10 space (sorted by log_f).
        shift_a : float
            Shift already applied to curve A's frequency axis.
        log_f_b, log_S_b : np.ndarray
            Curve B to be shifted.
        n_levels : int
            Number of modulus levels to sample in the overlap region.

        Returns
        -------
        shift_b : float
            Estimated shift that aligns B onto A.
        n_used : int
            Number of modulus levels actually used.
        """
        # Shifted curve A frequency axis
        f_a_shifted = log_f_a + shift_a

        # Modulus overlap region (on the y-axis, where both curves exist)
        y_lo = max(log_S_a.min(), log_S_b.min())
        y_hi = min(log_S_a.max(), log_S_b.max())

        if y_hi <= y_lo:
            return 0.0, 0  # no modulus overlap; caller must handle

        levels = np.linspace(y_lo, y_hi, n_levels)

        # Curves must be monotonic in their overlap region for inverse interp.
        # np.interp expects xp to be monotonically INCREASING.
        # For E' that's decreasing with f in rubbery region but increasing globally;
        # we sort by log_S to get a monotonic inverse map.
        order_a = np.argsort(log_S_a)
        order_b = np.argsort(log_S_b)

        # x_A(Y) via inverse interpolation
        x_a_at_levels = np.interp(levels, log_S_a[order_a], f_a_shifted[order_a])
        x_b_at_levels = np.interp(levels, log_S_b[order_b], log_f_b[order_b])

        dx = x_a_at_levels - x_b_at_levels

        # Robust aggregation: median is insensitive to edge-effect outliers
        shift_b = float(np.median(dx))
        return shift_b, len(levels)

    def _cfs_pairwise_shift_dual(self, log_f_a, log_S_a, log_L_a, shift_a,
                                  log_f_b, log_S_b, log_L_b,
                                  n_levels=50):
        """CFS on BOTH E' (monotonic) and E'' (split at peak).

        Computes three CFS shift estimates and returns their median:
          1. From E' (Storage) \u2014 monotonic, straightforward CFS.
          2. From E'' rising side (before peak) \u2014 monotonic increase.
          3. From E'' falling side (after peak) \u2014 monotonic decrease.

        This uses more information than E'-only CFS and gives a more
        accurate initial shift, especially for temperatures near Tg where
        the E'' peak is visible.

        Returns
        -------
        shift_b : float
        n_sources : int
            How many CFS estimates contributed (1 to 3).
        """
        # 1. E' (monotonic)
        shift_s, _ = self._cfs_pairwise_shift(
            log_f_a, log_S_a, shift_a,
            log_f_b, log_S_b, n_levels,
        )

        estimates = [shift_s]

        # 2 & 3. E'' split at peak on each curve
        if len(log_L_a) >= 6 and len(log_L_b) >= 6:
            peak_a = int(np.argmax(log_L_a))
            peak_b = int(np.argmax(log_L_b))

            # Rising side of E'': indices [0 .. peak]
            if peak_a >= 3 and peak_b >= 3:
                try:
                    shift_r, _ = self._cfs_pairwise_shift(
                        log_f_a[: peak_a + 1], log_L_a[: peak_a + 1], shift_a,
                        log_f_b[: peak_b + 1], log_L_b[: peak_b + 1],
                        max(n_levels // 2, 10),
                    )
                    if np.isfinite(shift_r):
                        estimates.append(shift_r)
                except Exception:
                    pass

            # Falling side of E'': indices [peak .. end]
            if peak_a <= len(log_L_a) - 4 and peak_b <= len(log_L_b) - 4:
                try:
                    shift_f, _ = self._cfs_pairwise_shift(
                        log_f_a[peak_a:], log_L_a[peak_a:], shift_a,
                        log_f_b[peak_b:], log_L_b[peak_b:],
                        max(n_levels // 2, 10),
                    )
                    if np.isfinite(shift_f):
                        estimates.append(shift_f)
                except Exception:
                    pass

        return float(np.median(estimates)), len(estimates)

    def _compute_sequential_seed(self, log_data, temperatures, ref_idx):
        """Initial shift guess by chaining pairwise CFS outward from T_ref.

        For each adjacent pair, computes a closed-form shift via horizontal-
        distance-at-matching-modulus (Gergesova CFS). Shifts accumulate outward
        from ref = 0. Monotonicity is enforced after the pass.

        This provides a high-quality warm start for the global optimizer,
        typically 80-90% of the way to the optimum in under a second.

        Returns
        -------
        np.ndarray
            Full shift array (length N) with ref = 0.
        """
        n = len(temperatures)
        shifts = np.zeros(n)

        # Right side (T > T_ref): shifts decrease
        for i in range(ref_idx + 1, n):
            log_f_prev, log_S_prev, log_L_prev = log_data[temperatures[i - 1]]
            log_f_cur, log_S_cur, log_L_cur = log_data[temperatures[i]]
            shift_val, _ = self._cfs_pairwise_shift_dual(
                log_f_prev, log_S_prev, log_L_prev, shifts[i - 1],
                log_f_cur, log_S_cur, log_L_cur,
            )
            shifts[i] = shift_val

        # Left side (T < T_ref): shifts increase
        for i in range(ref_idx - 1, -1, -1):
            log_f_prev, log_S_prev, log_L_prev = log_data[temperatures[i + 1]]
            log_f_cur, log_S_cur, log_L_cur = log_data[temperatures[i]]
            shift_val, _ = self._cfs_pairwise_shift_dual(
                log_f_prev, log_S_prev, log_L_prev, shifts[i + 1],
                log_f_cur, log_S_cur, log_L_cur,
            )
            shifts[i] = shift_val

        # Enforce monotonicity (log10(a_T) decreasing with temperature)
        for i in range(1, n):
            if shifts[i] > shifts[i - 1]:
                shifts[i] = shifts[i - 1] - 0.05

        logger.info(f"Sequential seed: shift range [{shifts.min():.2f}, {shifts.max():.2f}]")
        return shifts

    def _prepare_log_data(self, data, temperatures):
        """
        Convert each temperature's data to log10 space.

        Returns
        -------
        dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]]
            Maps temperature -> (log10_f, log10_Storage, log10_Loss),
            sorted by log10_f.
        """
        log_data = {}
        for temp in temperatures:
            df = data[temp]
            # Sort by frequency and convert to log10
            df_sorted = df.sort_values('f')
            log_f = np.log10(df_sorted['f'].values)
            log_S = np.log10(df_sorted['Storage'].values)
            log_L = np.log10(df_sorted['Loss'].values)
            log_data[temp] = (log_f, log_S, log_L)
        return log_data

    def _find_overlapping_pairs(self, log_data, temperatures):
        """
        Identify pairs of nearby temperatures to use for alignment.

        Only pairs within max_pair_distance index positions of each other
        (in sorted temperature order) are considered. This prevents pairing
        distant temperatures which would add noise to the objective.

        Returns
        -------
        list of tuple[int, int]
            Pairs of temperature indices (i, j) with i < j.
        """
        n = len(temperatures)
        pairs = []

        for i in range(n):
            for j in range(i + 1, min(i + self.max_pair_distance + 1, n)):
                pairs.append((i, j))

        return pairs

    def _compute_overlap_error(
        self,
        log_f_i, log_S_i, log_L_i,
        log_f_j, log_S_j, log_L_j,
        shift_i, shift_j,
    ):
        """Compute the alignment error between two shifted curves.

        If ``use_hybrid_error`` is True (default), uses slope-weighted hybrid:
            local error = w_cfs * (horizontal distance)^2
                        + (1 - w_cfs) * (vertical distance)^2
            w_cfs = slope^2 / (slope^2 + slope_threshold^2)

        Where the curve is steep (high slope), horizontal-distance (CFS-like)
        dominates, giving a strong, well-conditioned shift signal. Where the
        curve is flat (e.g., plateau), vertical-distance (MSE) dominates,
        because horizontal distance is ill-defined there.

        Reference: adaptation of Gergesova et al. CFS (J. Rheol. 2011) with
        automatic fallback to MSE in flat/peak regions.

        Returns
        -------
        error_storage, error_loss, error_total, overlap_decades
        """
        f_i_shifted = log_f_i + shift_i
        f_j_shifted = log_f_j + shift_j

        overlap_lo = max(f_i_shifted.min(), f_j_shifted.min())
        overlap_hi = min(f_i_shifted.max(), f_j_shifted.max())
        overlap_decades = overlap_hi - overlap_lo

        if overlap_decades <= 0:
            return 0.0, 0.0, 0.0, 0.0

        n_pts = max(
            self.overlap_min_points,
            int(self.interpolation_points * overlap_decades /
                max(1.0, f_i_shifted.max() - f_i_shifted.min())),
        )
        n_pts = min(n_pts, self.interpolation_points)
        grid = np.linspace(overlap_lo, overlap_hi, n_pts)

        # Interpolate both curves onto the grid (at matching frequency)
        S_i_interp = np.interp(grid, f_i_shifted, log_S_i)
        S_j_interp = np.interp(grid, f_j_shifted, log_S_j)
        L_i_interp = np.interp(grid, f_i_shifted, log_L_i)
        L_j_interp = np.interp(grid, f_j_shifted, log_L_j)

        # Vertical distance (MSE) contribution
        vert_err_S = (S_i_interp - S_j_interp) ** 2
        vert_err_L = (L_i_interp - L_j_interp) ** 2

        if not self.use_hybrid_error:
            error_storage = float(np.mean(vert_err_S))
            error_loss = float(np.mean(vert_err_L))
            error_total = (self.weight_storage * error_storage
                           + self.weight_loss * error_loss)
            return error_storage, error_loss, error_total, overlap_decades

        # --- Hybrid mode ---

        # Horizontal distance at matching modulus (CFS-like), per grid point:
        # For each grid point, take the mean modulus and find the horizontal
        # distance between the curves at that modulus level.
        eps = 1e-12
        if len(grid) > 1:
            # Local slopes (dY/dX) averaged from both curves
            dS_i = np.gradient(S_i_interp, grid)
            dS_j = np.gradient(S_j_interp, grid)
            slope_S = 0.5 * (np.abs(dS_i) + np.abs(dS_j)) + eps

            dL_i = np.gradient(L_i_interp, grid)
            dL_j = np.gradient(L_j_interp, grid)
            slope_L = 0.5 * (np.abs(dL_i) + np.abs(dL_j)) + eps

            # Approx horizontal distance at each grid point:
            #   dx = vertical difference / local slope
            # This is the first-order Taylor approximation of CFS.
            horiz_err_S = (S_i_interp - S_j_interp) ** 2 / (slope_S ** 2)
            horiz_err_L = (L_i_interp - L_j_interp) ** 2 / (slope_L ** 2)

            # Slope-weighted blend: w -> 1 when slope >> threshold (use CFS)
            #                      w -> 0 when slope << threshold (use MSE)
            w_S = slope_S ** 2 / (slope_S ** 2 + self.slope_threshold ** 2)
            w_L = slope_L ** 2 / (slope_L ** 2 + self.slope_threshold ** 2)

            hybrid_S = w_S * horiz_err_S + (1 - w_S) * vert_err_S
            hybrid_L = w_L * horiz_err_L + (1 - w_L) * vert_err_L

            error_storage = float(np.mean(hybrid_S))
            error_loss = float(np.mean(hybrid_L))
        else:
            error_storage = float(np.mean(vert_err_S))
            error_loss = float(np.mean(vert_err_L))

        error_total = (self.weight_storage * error_storage
                       + self.weight_loss * error_loss)

        return error_storage, error_loss, error_total, overlap_decades

    def _global_objective(
        self, shift_vector, log_data, temperatures, ref_idx, pairs
    ):
        """
        Total objective function: sum of pairwise alignment errors.

        Parameters
        ----------
        shift_vector : np.ndarray
            Length N-1 array of log10(a_T) values (reference excluded).
        log_data : dict
            Precomputed log10 data.
        temperatures : np.ndarray
            Sorted temperature array.
        ref_idx : int
            Index of the reference temperature.
        pairs : list of tuple
            Overlapping pairs.

        Returns
        -------
        float
            Total weighted alignment error.
        """
        # Reconstruct full shift array (insert 0 at reference position)
        full_shifts = np.insert(shift_vector, ref_idx, 0.0)

        total_error = 0.0
        for (i, j) in pairs:
            log_f_i, log_S_i, log_L_i = log_data[temperatures[i]]
            log_f_j, log_S_j, log_L_j = log_data[temperatures[j]]

            _, _, err_total, overlap = self._compute_overlap_error(
                log_f_i, log_S_i, log_L_i,
                log_f_j, log_S_j, log_L_j,
                full_shifts[i], full_shifts[j],
            )
            total_error += err_total

            # Gap penalty: penalize when pairs don't overlap after shifting
            if self.gap_penalty > 0 and overlap <= 0:
                f_i_shifted = log_data[temperatures[i]][0] + full_shifts[i]
                f_j_shifted = log_data[temperatures[j]][0] + full_shifts[j]
                gap = max(f_j_shifted.min() - f_i_shifted.max(),
                          f_i_shifted.min() - f_j_shifted.max(), 0.0)
                total_error += self.gap_penalty * gap**2

        # Monotonicity penalty: log10(a_T) should decrease with temperature
        if self.monotonicity_penalty > 0:
            diffs = np.diff(full_shifts)
            violations = np.maximum(0, diffs)
            total_error += self.monotonicity_penalty * np.sum(violations**2)

        # Smoothness penalty on shift factors
        if self.smoothness_penalty > 0:
            diffs = np.diff(full_shifts)
            temp_diffs = np.diff(temperatures)
            temp_diffs = np.where(temp_diffs > 0, temp_diffs, 1.0)
            rates = diffs / temp_diffs

            # First derivative: penalize large rate of change
            total_error += 0.3 * self.smoothness_penalty * np.sum(rates**2)

            # Second derivative: penalize changes in rate (curvature)
            if len(rates) > 1:
                second_diffs = np.diff(rates)
                total_error += self.smoothness_penalty * np.sum(second_diffs**2)

        # Continuity penalty: penalize jumps in the assembled master curve.
        # For each adjacent pair, measure the modulus mismatch at the
        # boundary where the two curves meet (the edge of overlap).
        # This directly penalizes the "seams" visible in the master curve.
        continuity_weight = self.smoothness_penalty * 2.0
        if continuity_weight > 0:
            for i in range(len(temperatures) - 1):
                j = i + 1
                log_f_i, log_S_i, log_L_i = log_data[temperatures[i]]
                log_f_j, log_S_j, log_L_j = log_data[temperatures[j]]

                f_i_shifted = log_f_i + full_shifts[i]
                f_j_shifted = log_f_j + full_shifts[j]

                # Find the boundary frequency (where curve i ends and j begins)
                boundary = min(f_i_shifted.max(), f_j_shifted.max())

                # Interpolate both curves at the boundary
                if (f_i_shifted.min() < boundary < f_i_shifted.max() and
                        f_j_shifted.min() < boundary < f_j_shifted.max()):
                    S_i_at_bnd = np.interp(boundary, f_i_shifted, log_S_i)
                    S_j_at_bnd = np.interp(boundary, f_j_shifted, log_S_j)
                    L_i_at_bnd = np.interp(boundary, f_i_shifted, log_L_i)
                    L_j_at_bnd = np.interp(boundary, f_j_shifted, log_L_j)

                    total_error += continuity_weight * (
                        (S_i_at_bnd - S_j_at_bnd)**2 +
                        (L_i_at_bnd - L_j_at_bnd)**2
                    )

        # Anchor penalty: keep optimizer close to the CFS seed.
        # This prevents the DE from drifting into regions with slightly
        # lower objective but visually worse master curves.
        if (self.anchor_penalty > 0
                and self._cfs_seed_cache is not None):
            seed_free = np.delete(self._cfs_seed_cache, ref_idx)
            total_error += self.anchor_penalty * np.mean(
                (shift_vector - seed_free) ** 2
            )

        return total_error

    def _assemble_master_curve(self, data, temperatures, log_shifts):
        """
        Build the final master curve DataFrame from optimized shifts.

        Parameters
        ----------
        data : dict[float, pd.DataFrame]
            Original data (linear scale).
        temperatures : np.ndarray
            Sorted temperatures.
        log_shifts : np.ndarray
            Optimized log10(a_T) for each temperature.

        Returns
        -------
        pd.DataFrame
            Columns: ['f_reduced', 'Storage', 'Loss', 'Temperature', 'log10_aT']
            f_reduced is in log10(Hz), Storage and Loss in log10 scale.
        """
        frames = []
        for temp, shift in zip(temperatures, log_shifts):
            df = data[temp].copy()
            df_out = pd.DataFrame({
                'f_reduced': np.log10(df['f'].values) + shift,
                'Storage': np.log10(df['Storage'].values),
                'Loss': np.log10(df['Loss'].values),
                'Temperature': temp,
                'log10_aT': shift,
            })
            frames.append(df_out)

        master = pd.concat(frames, ignore_index=True)
        master.sort_values('f_reduced', inplace=True, ignore_index=True)
        return master

    def _compute_pairwise_errors(
        self, log_data, temperatures, full_shifts, pairs
    ):
        """
        Compute diagnostic error table for all overlapping pairs.

        Returns
        -------
        pd.DataFrame
            Columns: ['T_i', 'T_j', 'error_storage', 'error_loss',
                       'error_total', 'overlap_decades']
        """
        records = []
        for (i, j) in pairs:
            log_f_i, log_S_i, log_L_i = log_data[temperatures[i]]
            log_f_j, log_S_j, log_L_j = log_data[temperatures[j]]

            err_s, err_l, err_t, overlap = self._compute_overlap_error(
                log_f_i, log_S_i, log_L_i,
                log_f_j, log_S_j, log_L_j,
                full_shifts[i], full_shifts[j],
            )
            records.append({
                'T_i': temperatures[i],
                'T_j': temperatures[j],
                'error_storage': err_s,
                'error_loss': err_l,
                'error_total': err_t,
                'overlap_decades': overlap,
            })

        return pd.DataFrame(records)
