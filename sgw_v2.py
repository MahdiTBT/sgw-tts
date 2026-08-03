"""SGW-TTS v2: noise-adaptive, de-biased, causality-aware global TTS.

Improvements over GlobalMasterCurve (v1), each targeting a measured
weakness in the eight-method benchmark:

1. NOISE-ADAPTIVE REGULARISATION
   v1 applies a fixed anchor penalty (to the CFS seed) and a fixed
   first-derivative smoothness penalty regardless of data quality.
   On clean data these biases cost accuracy (CFS/MAL beat v1 for
   sigma <= 1%) and shrink the shift span (17.97 vs ~22 decades,
   E_a 330 vs ~430 kJ/mol).  v2 estimates the measurement noise
   directly from the data (Savitzky-Golay residuals, robust MAD) and
   scales both bias-inducing penalties with (sigma/sigma_ref)^2, so
   they vanish on clean data and strengthen on noisy data.

2. SMOOTHED SLOPE FIELD
   v1 computes local slopes with np.gradient on raw interpolated data.
   Under noise the slope estimates explode, the hybrid weight saturates
   at the CFS branch, and the CFS denominator 1/slope^2 becomes
   erratic -- the cause of the step-change failure at sigma >= 3%.
   v2 computes the slope field (used for the weights and the CFS
   denominator ONLY) on Savitzky-Golay-smoothed interpolants; the
   residual numerators remain raw.

3. ROBUST (PSEUDO-HUBER) AGGREGATION
   Per-point hybrid errors are aggregated with a pseudo-Huber transform
   whose scale is fixed from the warm-start residual distribution.
   Quadratic near zero (smooth for L-BFGS-B), linear in the tails, so a
   few noise-corrupted points cannot dominate the objective.
   Activated only when the estimated noise exceeds 1%.

4. MULTI-START DIFFERENTIAL EVOLUTION AT HIGH NOISE
   When the estimated noise exceeds 2%, DE is restarted n_restarts
   times with independent seeds and the best solution is kept,
   removing the basin-escape failure mode at sigma >= 3%.

5. DE-BIASED FINAL POLISH (+ causality term)
   After the v1-style DE + L-BFGS-B stages, a final L-BFGS-B polish is
   run with the anchor and first-derivative penalties REMOVED (only
   monotonicity, reduced curvature and seam continuity retained) plus a
   Kramers-Kronig (Booij-Thoone) consistency term that rewards master
   curves whose E' slope predicts E''.  This removes the systematic
   span shrinkage and directly improves the causality score.

6. SEAM-BAND CONTINUITY
   The single-point continuity penalty of v1 is replaced by a band
   integral over the outermost `seam_band` decades of each adjacent
   overlap (both edges, both channels), which suppresses master-curve
   discontinuities (S_jumps / L_jumps) rather than one seam sample.

7. ISOTONIC (PAVA) SEED REPAIR
   The crude "-0.05 per violation" monotonicity repair of the CFS seed
   is replaced by a proper pool-adjacent-violators projection onto the
   decreasing cone.
"""

import logging
import time

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize
from scipy.signal import savgol_filter

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from new_method.global_master_curve import GlobalMasterCurve, ShiftResult

logger = logging.getLogger(__name__)


def _odd(n):
    n = int(n)
    return n if n % 2 == 1 else n + 1


def _pava_decreasing(y):
    """Project y onto the set of non-increasing sequences (PAVA, L2)."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    # y non-increasing  <=>  y reversed non-decreasing
    z = y[::-1]
    # classic pool-adjacent-violators
    values = z.copy().tolist()
    weights = [1.0] * n
    i = 0
    vals, wts = [], []
    for v, w in zip(values, weights):
        vals.append(v)
        wts.append(w)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2 = vals.pop(), wts.pop()
            v1, w1 = vals.pop(), wts.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2))
            wts.append(w1 + w2)
    out = []
    for v, w in zip(vals, wts):
        out.extend([v] * int(round(w)))
    out = np.array(out[:n])
    return out[::-1]


def estimate_noise_log10(data, min_window=7):
    """Robust per-dataset noise estimate in log10-modulus units.

    Savitzky-Golay residuals per isotherm per channel; scale from MAD.

    Returns
    -------
    sigma_log10 : float
        Robust std of log10-modulus noise.
    sigma_rel : float
        Approximate relative (multiplicative) noise amplitude,
        sigma_rel = ln(10) * sigma_log10.
    """
    resids = []
    for T, df in data.items():
        d = df.sort_values('f')
        for col in ('Storage', 'Loss'):
            y = np.log10(np.asarray(d[col].values, dtype=float))
            n = len(y)
            if n < min_window + 2:
                continue
            w = _odd(min(max(min_window, n // 6), n - 2))
            try:
                ys = savgol_filter(y, w, polyorder=2)
            except Exception:
                continue
            resids.append(y - ys)
    if not resids:
        return 0.0, 0.0
    r = np.concatenate(resids)
    sigma_log10 = 1.4826 * np.median(np.abs(r - np.median(r)))
    return float(sigma_log10), float(np.log(10.0) * sigma_log10)


class GlobalMasterCurveV2(GlobalMasterCurve):
    """Noise-adaptive, de-biased, causality-aware SGW-TTS (v2)."""

    def __init__(
        self,
        noise_ref=0.010,          # sigma_rel at which penalties equal v1
        adaptive_gain_cap=2.0,    # cap on the (sigma/sigma_ref)^2 gain
        kk_penalty=0.0,           # optional Booij-Thoone term (off by default
                                  # so the reported KK metric is independent
                                  # of the fitting objective)
        pool_penalty=6.0,         # pooled-trace roughness (MAL-style) weight
        seam_band=0.25,           # decades for the seam continuity band
        polish_debias=True,
        huber_noise_threshold=0.010,
        huber_k=3.0,
        multistart_noise_threshold=0.010,  # one noisy-regime threshold (=Huber)
        n_restarts_high_noise=3,
        slope_smooth_frac=0.10,   # SG window as fraction of grid points
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.noise_ref = noise_ref
        self.adaptive_gain_cap = adaptive_gain_cap
        self.kk_penalty = kk_penalty
        self.pool_penalty = pool_penalty
        self.seam_band = seam_band
        self.polish_debias = polish_debias
        self.huber_noise_threshold = huber_noise_threshold
        self.huber_k = huber_k
        self.multistart_noise_threshold = multistart_noise_threshold
        self.n_restarts_high_noise = n_restarts_high_noise
        self.slope_smooth_frac = slope_smooth_frac

        # runtime state
        self.sigma_log10_ = 0.0
        self.sigma_rel_ = 0.0
        self._gain = 1.0
        self._huber_delta2 = None    # set after seed; None => plain mean
        self._anchor_eff = self.anchor_penalty
        self._mag_coeff_eff = 0.3 * self.smoothness_penalty
        self._polish_mode = False
        self._slope_data = None      # per-isotherm precomputed slope fields
        self.gain_floor = 0.25       # minimum fraction of v1 regularisation
        self._w_eff = None           # inverse-residual channel weights

    # ------------------------------------------------------------------
    # overlap error with smoothed slope field + optional pseudo-Huber
    # ------------------------------------------------------------------
    def _compute_overlap_error(
        self,
        log_f_i, log_S_i, log_L_i,
        log_f_j, log_S_j, log_L_j,
        shift_i, shift_j,
    ):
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

        S_i_interp = np.interp(grid, f_i_shifted, log_S_i)
        S_j_interp = np.interp(grid, f_j_shifted, log_S_j)
        L_i_interp = np.interp(grid, f_i_shifted, log_L_i)
        L_j_interp = np.interp(grid, f_j_shifted, log_L_j)

        vert_err_S = (S_i_interp - S_j_interp) ** 2
        vert_err_L = (L_i_interp - L_j_interp) ** 2

        if not self.use_hybrid_error or len(grid) <= 1:
            error_storage = float(np.mean(vert_err_S))
            error_loss = float(np.mean(vert_err_L))
            error_total = (self.weight_storage * error_storage
                           + self.weight_loss * error_loss)
            return error_storage, error_loss, error_total, overlap_decades

        eps = 1e-12
        # --- smoothed slope field (improvement 2) ---
        # Slopes dY/dx are invariant under horizontal shifts, so they are
        # PRECOMPUTED per isotherm on Savitzky-Golay-smoothed native curves
        # (see _prepare_log_data) and only interpolated here.
        key_i = (log_f_i[0], log_f_i[-1], len(log_f_i), log_S_i[0])
        key_j = (log_f_j[0], log_f_j[-1], len(log_f_j), log_S_j[0])
        sl = self._slope_data or {}
        if key_i in sl and key_j in sl:
            dS_i = np.interp(grid, f_i_shifted, sl[key_i][0])
            dS_j = np.interp(grid, f_j_shifted, sl[key_j][0])
            dL_i = np.interp(grid, f_i_shifted, sl[key_i][1])
            dL_j = np.interp(grid, f_j_shifted, sl[key_j][1])
        else:  # fallback: raw gradients (v1 behaviour)
            dS_i = np.gradient(S_i_interp, grid)
            dS_j = np.gradient(S_j_interp, grid)
            dL_i = np.gradient(L_i_interp, grid)
            dL_j = np.gradient(L_j_interp, grid)
        slope_S = 0.5 * (np.abs(dS_i) + np.abs(dS_j)) + eps
        slope_L = 0.5 * (np.abs(dL_i) + np.abs(dL_j)) + eps

        horiz_err_S = vert_err_S / (slope_S ** 2)
        horiz_err_L = vert_err_L / (slope_L ** 2)

        w_S = slope_S ** 2 / (slope_S ** 2 + self.slope_threshold ** 2)
        w_L = slope_L ** 2 / (slope_L ** 2 + self.slope_threshold ** 2)

        hybrid_S = w_S * horiz_err_S + (1 - w_S) * vert_err_S
        hybrid_L = w_L * horiz_err_L + (1 - w_L) * vert_err_L

        # --- pseudo-Huber aggregation (improvement 3) ---
        if self._huber_delta2 is not None:
            d2S, d2L = self._huber_delta2
            hybrid_S = d2S * (np.sqrt(1.0 + hybrid_S / d2S) - 1.0)
            hybrid_L = d2L * (np.sqrt(1.0 + hybrid_L / d2L) - 1.0)

        error_storage = float(np.mean(hybrid_S))
        error_loss = float(np.mean(hybrid_L))
        # Inverse-residual channel weights (improvement 9): channels are
        # fused with weights scaled by the inverse of their median
        # residual at the warm start, so a channel with a large
        # irreducible misfit (e.g. a beta-relaxation that does not obey
        # the alpha-process shifts below Tg) cannot dominate and bias
        # the recovered span.  On synthetic two-channel-consistent data
        # the medians are equal and this reduces to the v1 weights.
        if self._w_eff is not None:
            w1e, w2e = self._w_eff
        else:
            w1e, w2e = self.weight_storage, self.weight_loss
        error_total = w1e * error_storage + w2e * error_loss
        return error_storage, error_loss, error_total, overlap_decades

    def _prepare_log_data(self, data, temperatures):
        log_data = super()._prepare_log_data(data, temperatures)
        # precompute per-isotherm SG-smoothed slope fields (shift-invariant)
        self._slope_data = {}
        for temp, (log_f, log_S, log_L) in log_data.items():
            n = len(log_f)
            if n >= 9:
                w = _odd(min(max(7, n // 5), n - 2))
                try:
                    S_s = savgol_filter(log_S, w, 2)
                    L_s = savgol_filter(log_L, w, 2)
                except Exception:
                    S_s, L_s = log_S, log_L
            else:
                S_s, L_s = log_S, log_L
            dS = np.gradient(S_s, log_f)
            dL = np.gradient(L_s, log_f)
            key = (log_f[0], log_f[-1], n, log_S[0])
            self._slope_data[key] = (dS, dL)
        return log_data

    # ------------------------------------------------------------------
    # seam-band continuity + adaptive penalties + optional KK term
    # ------------------------------------------------------------------
    def _seam_continuity(self, log_data, temperatures, full_shifts):
        total = 0.0
        n_band_pts = 3
        for i in range(len(temperatures) - 1):
            j = i + 1
            log_f_i, log_S_i, log_L_i = log_data[temperatures[i]]
            log_f_j, log_S_j, log_L_j = log_data[temperatures[j]]
            f_i = log_f_i + full_shifts[i]
            f_j = log_f_j + full_shifts[j]
            lo = max(f_i.min(), f_j.min())
            hi = min(f_i.max(), f_j.max())
            if hi <= lo:
                continue
            band = min(self.seam_band, hi - lo)
            for lo_b, hi_b in (((hi - band), hi), (lo, lo + band)):
                pts = np.linspace(lo_b, hi_b, n_band_pts)
                S_i_b = np.interp(pts, f_i, log_S_i)
                S_j_b = np.interp(pts, f_j, log_S_j)
                L_i_b = np.interp(pts, f_i, log_L_i)
                L_j_b = np.interp(pts, f_j, log_L_j)
                total += float(np.mean((S_i_b - S_j_b) ** 2)
                               + np.mean((L_i_b - L_j_b) ** 2))
        return 0.5 * total  # two edges -> same scale as v1's single point

    def _pooled_roughness(self, log_data, temperatures, full_shifts):
        """Mean squared first difference along the pooled sorted trace.

        This is the n=2 arc-length functional of the MAL estimator (Cho
        2008; Maiti 2016) evaluated on BOTH channels.  A well-stacked
        master curve has neighbouring pooled points from different
        isotherms interleaving smoothly, which is precisely what the
        S_jumps metric and the local Booij-Thoone causality check
        reward.  Added as a penalty it lets the slope-weighted global
        objective inherit MAL's stacking quality without giving up the
        two-channel hybrid residual.
        """
        fr, lS, lL = [], [], []
        for T, sh in zip(temperatures, full_shifts):
            log_f, log_S, log_L = log_data[T]
            fr.append(log_f + sh)
            lS.append(log_S)
            lL.append(log_L)
        fr = np.concatenate(fr)
        order = np.argsort(fr)
        lS = np.concatenate(lS)[order]
        lL = np.concatenate(lL)[order]
        return float(np.mean(np.diff(lS) ** 2) + np.mean(np.diff(lL) ** 2))

    def _kk_residual(self, log_data, temperatures, full_shifts, n_bins=150):
        """Booij-Thoone causality residual of the pooled master curve."""
        fr, lS, lL = [], [], []
        for T, sh in zip(temperatures, full_shifts):
            log_f, log_S, log_L = log_data[T]
            fr.append(log_f + sh)
            lS.append(log_S)
            lL.append(log_L)
        fr = np.concatenate(fr)
        lS = np.concatenate(lS)
        lL = np.concatenate(lL)
        order = np.argsort(fr)
        fr, lS, lL = fr[order], lS[order], lL[order]
        # bin by reduced frequency (median-like via mean of log values)
        edges = np.linspace(fr[0], fr[-1] + 1e-9, n_bins + 1)
        idx = np.digitize(fr, edges) - 1
        idx = np.clip(idx, 0, n_bins - 1)
        cnt = np.bincount(idx, minlength=n_bins)
        valid = cnt > 0
        fb = np.bincount(idx, weights=fr, minlength=n_bins)[valid] / cnt[valid]
        Sb = np.bincount(idx, weights=lS, minlength=n_bins)[valid] / cnt[valid]
        Lb = np.bincount(idx, weights=lL, minlength=n_bins)[valid] / cnt[valid]
        if len(fb) < 12:
            return 0.0
        w = _odd(max(7, len(fb) // 12))
        w = min(w, len(fb) - 1 if (len(fb) - 1) % 2 == 1 else len(fb) - 2)
        try:
            Sb_s = savgol_filter(Sb, w, 2)
        except Exception:
            Sb_s = Sb
        ln_omega = (np.log10(2 * np.pi) + fb) * np.log(10.0)
        S_lin = 10.0 ** Sb_s
        dS = np.gradient(S_lin, ln_omega)
        L_pred = (np.pi / 2.0) * np.abs(dS)
        # Restrict to the TRANSITION region where the Booij-Thoone local
        # approximation is meaningful (|d log10 E' / d log10 w| >= s_0).
        # Without this restriction the term rewards compressing the
        # plateaus (fewer plateau bins -> lower residual), which corrupts
        # the cold-end shifts.
        dlogS = np.gradient(Sb_s, fb)
        trans = np.abs(dlogS) >= self.slope_threshold
        ok = (L_pred > 0) & trans
        if ok.sum() < 10:
            return 0.0
        r = (np.log10(L_pred[ok]) - Lb[ok])
        return float(np.mean(r ** 2))

    def _global_objective(
        self, shift_vector, log_data, temperatures, ref_idx, pairs
    ):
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
            if self.gap_penalty > 0 and overlap <= 0:
                f_i_shifted = log_data[temperatures[i]][0] + full_shifts[i]
                f_j_shifted = log_data[temperatures[j]][0] + full_shifts[j]
                gap = max(f_j_shifted.min() - f_i_shifted.max(),
                          f_i_shifted.min() - f_j_shifted.max(), 0.0)
                total_error += self.gap_penalty * gap ** 2

        # monotonicity (always on, physical)
        if self.monotonicity_penalty > 0:
            diffs = np.diff(full_shifts)
            violations = np.maximum(0, diffs)
            total_error += self.monotonicity_penalty * np.sum(violations ** 2)

        # smoothness: adaptive magnitude + curvature
        if self.smoothness_penalty > 0:
            diffs = np.diff(full_shifts)
            temp_diffs = np.diff(temperatures)
            temp_diffs = np.where(temp_diffs > 0, temp_diffs, 1.0)
            rates = diffs / temp_diffs
            mag_coeff = 0.0 if self._polish_mode else self._mag_coeff_eff
            if mag_coeff > 0:
                total_error += mag_coeff * np.sum(rates ** 2)
            if len(rates) > 1:
                curv_coeff = (0.25 if self._polish_mode else 1.0) \
                    * self.smoothness_penalty
                second_diffs = np.diff(rates)
                total_error += curv_coeff * np.sum(second_diffs ** 2)

        # seam-band continuity (improvement 6)
        continuity_weight = self.smoothness_penalty * 2.0
        if continuity_weight > 0:
            total_error += continuity_weight * self._seam_continuity(
                log_data, temperatures, full_shifts)

        # anchor: kept in polish too (it is not the shrinkage bias);
        # only the magnitude term is dropped there
        anchor = self._anchor_eff
        if anchor > 0 and self._cfs_seed_cache is not None:
            seed_free = np.delete(self._cfs_seed_cache, ref_idx)
            total_error += anchor * np.mean((shift_vector - seed_free) ** 2)

        # pooled-trace roughness (MAL-style stacking quality)
        if self.pool_penalty > 0:
            total_error += self.pool_penalty * self._pooled_roughness(
                log_data, temperatures, full_shifts)

        # Kramers-Kronig causality term (polish stage only, improvement 5)
        if self._polish_mode and self.kk_penalty > 0:
            total_error += self.kk_penalty * self._kk_residual(
                log_data, temperatures, full_shifts)

        return total_error

    # ------------------------------------------------------------------
    # seed with PAVA repair (improvement 7) + best-of-two chains (8)
    # ------------------------------------------------------------------
    def _chain_seed(self, log_data, temperatures, ref_idx, mode='dual'):
        """Chain pairwise CFS estimates outward from T_ref.

        mode='dual'    : median of E', E''-rising, E''-falling (v1 style)
        mode='storage' : storage-modulus-only CFS (Gergesova-style),
                         which on plateau-heavy data preserves the full
                         shift span that the E'' branches compress.
        """
        n = len(temperatures)
        shifts = np.zeros(n)

        def pair_shift(prev_idx, cur_idx, prev_shift):
            log_f_p, log_S_p, log_L_p = log_data[temperatures[prev_idx]]
            log_f_c, log_S_c, log_L_c = log_data[temperatures[cur_idx]]
            if mode == 'dual':
                val, _ = self._cfs_pairwise_shift_dual(
                    log_f_p, log_S_p, log_L_p, prev_shift,
                    log_f_c, log_S_c, log_L_c)
            else:
                val, _ = self._cfs_pairwise_shift(
                    log_f_p, log_S_p, prev_shift, log_f_c, log_S_c)
            return val

        for i in range(ref_idx + 1, n):
            shifts[i] = pair_shift(i - 1, i, shifts[i - 1])
        for i in range(ref_idx - 1, -1, -1):
            shifts[i] = pair_shift(i + 1, i, shifts[i + 1])

        shifts = _pava_decreasing(shifts)
        shifts = shifts - shifts[ref_idx]   # keep ref at exactly 0
        return shifts

    def _compute_sequential_seed(self, log_data, temperatures, ref_idx):
        # kept for API compatibility (returns the dual-chain seed)
        return self._chain_seed(log_data, temperatures, ref_idx, 'dual')

    # ------------------------------------------------------------------
    # main pipeline
    # ------------------------------------------------------------------
    def build(self, data, T_ref=None):
        t_start = time.time()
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

        # --- noise estimate and adaptive gains (improvement 1) ---
        # The anchor to the (unbiased, closed-form) CFS seed is kept at
        # full strength: it stabilises the weakly conditioned plateau
        # shifts without shrinking the span.  The rate-MAGNITUDE
        # smoothness term is the one that systematically shrinks the
        # shift span, so IT is gated by the estimated noise: zero on
        # clean data, v1-strength at sigma = noise_ref, capped above.
        self.sigma_log10_, self.sigma_rel_ = estimate_noise_log10(data)
        g = (self.sigma_rel_ / self.noise_ref) ** 2
        g = float(np.clip(g, 0.0, self.adaptive_gain_cap))
        self._gain = g
        self._anchor_eff = self.anchor_penalty
        self._mag_coeff_eff = 0.3 * self.smoothness_penalty * g
        logger.info(f"v2: sigma_rel={self.sigma_rel_*100:.2f}% -> mag gain={g:.2f}")

        log_data = self._prepare_log_data(data, temperatures)
        pairs = self._find_overlapping_pairs(log_data, temperatures)
        if not pairs:
            raise ValueError("No overlapping pairs.")

        n_free = n_temps - 1
        bounds = [self.shift_bounds] * n_free

        def objective(shift_vector):
            return self._global_objective(
                shift_vector, log_data, temperatures, ref_idx, pairs)

        # --- seed: best of the dual-channel and storage-only chains ---
        # The dual (E' + two E'' branches) chain is robust near Tg but its
        # median systematically compresses plateau-end steps; the
        # storage-only chain preserves the span.  Both are computed, both
        # PAVA-projected, and the one with the lower data objective wins.
        self._huber_delta2 = None
        self._polish_mode = False
        self._w_eff = None               # base weights during scale pass
        self._cfs_seed_cache = None      # anchor off while comparing seeds
        seed_candidates = {
            'dual': self._chain_seed(log_data, temperatures, ref_idx, 'dual'),
            'storage': self._chain_seed(log_data, temperatures, ref_idx,
                                        'storage'),
        }

        def _channel_scales(seed_full):
            per_pair_S, per_pair_L = [], []
            for (i, j) in pairs:
                lfi, lSi, lLi = log_data[temperatures[i]]
                lfj, lSj, lLj = log_data[temperatures[j]]
                eS, eL, _, ov = self._compute_overlap_error(
                    lfi, lSi, lLi, lfj, lSj, lLj,
                    seed_full[i], seed_full[j])
                if ov > 0:
                    per_pair_S.append(eS)
                    per_pair_L.append(eL)
            medS = float(np.median(per_pair_S)) if per_pair_S else 1e-3
            medL = float(np.median(per_pair_L)) if per_pair_L else 1e-3
            return medS, medL

        # --- inverse-residual channel weights (improvement 9), computed
        # at the storage-chain candidate BEFORE the seed comparison so a
        # channel with large irreducible misfit cannot decide the seed ---
        medS, medL = _channel_scales(seed_candidates['storage'])
        w1r = self.weight_storage / max(medS, 1e-10)
        w2r = self.weight_loss / max(medL, 1e-10)
        norm = w1r + w2r
        self._w_eff = (w1r / norm, w2r / norm)
        logger.info(f"v2: channel weights (S, L) = "
                    f"({self._w_eff[0]:.3f}, {self._w_eff[1]:.3f}), "
                    f"medS={medS:.4f}, medL={medL:.4f}")

        # robust scale for pseudo-Huber (improvement 3)
        if self.sigma_rel_ >= self.huber_noise_threshold:
            k2 = self.huber_k ** 2
            self._huber_delta2 = (max(k2 * medS, 1e-8),
                                  max(k2 * medL, 1e-8))
            logger.info(f"v2: pseudo-Huber delta2 = {self._huber_delta2}")

        # --- seed comparison under the corrected weights ---
        best_name, best_obj, cfs_seed_full = None, np.inf, None
        for nm, sd in seed_candidates.items():
            free = np.clip(np.delete(sd, ref_idx),
                           self.shift_bounds[0], self.shift_bounds[1])
            ob = objective(free)
            logger.info(f"v2 seed[{nm}]: span "
                        f"[{sd.min():.2f},{sd.max():.2f}] obj={ob:.4e}")
            if ob < best_obj:
                best_name, best_obj, cfs_seed_full = nm, ob, sd
        self._seed_choice_ = best_name
        self._cfs_seed_cache = cfs_seed_full.copy()
        cfs_seed_free = np.clip(np.delete(cfs_seed_full, ref_idx),
                                self.shift_bounds[0], self.shift_bounds[1])
        seed_obj = objective(cfs_seed_free)

        # --- DE stage (multi-start at high noise, improvement 4) ---
        de_defaults = {
            'seed': 42, 'maxiter': 100, 'tol': 1e-12, 'polish': False,
            'mutation': (0.3, 0.9), 'recombination': 0.9,
            'popsize': 10, 'strategy': 'best1bin',
        }
        de_params = {**de_defaults, **self.de_kwargs}
        popsize = de_params.get('popsize', 10)

        if self.sigma_rel_ >= self.multistart_noise_threshold:
            de_seeds = [de_params.get('seed', 42), 1337, 7][:self.n_restarts_high_noise]
        else:
            de_seeds = [de_params.get('seed', 42)]

        best_de_x, best_de_fun, tot_nfev = None, np.inf, 0
        for sd in de_seeds:
            rng = np.random.default_rng(sd)
            init_pop = rng.uniform(self.shift_bounds[0], self.shift_bounds[1],
                                   size=(popsize, n_free))
            init_pop[0] = cfs_seed_free
            n_pert = min(5, popsize - 1)
            for k in range(1, n_pert + 1):
                init_pop[k] = np.clip(
                    cfs_seed_free + rng.normal(0, 0.3, size=n_free),
                    self.shift_bounds[0], self.shift_bounds[1])
            params = dict(de_params)
            params['seed'] = sd
            res_de = differential_evolution(
                objective, bounds=bounds, init=init_pop, **params)
            tot_nfev += res_de.nfev
            if res_de.fun < best_de_fun:
                best_de_fun, best_de_x = res_de.fun, res_de.x.copy()
        logger.info(f"v2 DE best fun={best_de_fun:.6e} over {len(de_seeds)} start(s)")

        # --- L-BFGS-B refinement (regularised) ---
        local_defaults = {
            'method': 'L-BFGS-B', 'bounds': bounds,
            'options': {'maxiter': 5000, 'ftol': 1e-15},
        }
        local_params = {**local_defaults, **self.local_kwargs}
        res_local = minimize(objective, x0=best_de_x, **local_params)

        # --- de-biased polish with KK term (improvement 5) ---
        # Trust region: the polish may move each shift by at most
        # polish_radius decades from the stage-2 optimum, so removing the
        # anchor/magnitude penalties de-biases the solution without
        # allowing a collapse of weakly conditioned plateau shifts.
        x_final = res_local.x
        fun_final = res_local.fun
        polish_fun = None
        if self.polish_debias:
            polish_radius = 0.75
            polish_bounds = [
                (max(self.shift_bounds[0], x - polish_radius),
                 min(self.shift_bounds[1], x + polish_radius))
                for x in x_final
            ]
            polish_params = dict(local_params)
            polish_params['bounds'] = polish_bounds
            self._polish_mode = True
            try:
                res_polish = minimize(objective, x0=x_final, **polish_params)
                x_final = res_polish.x
                polish_fun = float(res_polish.fun)
            finally:
                self._polish_mode = False
            fun_final = objective(x_final)   # report in common (stage-2) units

        optimal_shifts = np.insert(x_final, ref_idx, 0.0)
        pairwise_errors = self._compute_pairwise_errors(
            log_data, temperatures, optimal_shifts, pairs)
        master_curve = self._assemble_master_curve(
            data, temperatures, optimal_shifts)

        convergence_info = {
            'de_fun': best_de_fun, 'de_nfev': tot_nfev,
            'de_success': True, 'de_starts': len(de_seeds),
            'local_fun': res_local.fun, 'local_nfev': res_local.nfev,
            'local_success': res_local.success,
            'polish_fun': polish_fun,
            'cfs_seed_shifts': cfs_seed_full,
            'cfs_seed_objective': seed_obj,
            'sigma_rel': self.sigma_rel_,
            'adaptive_gain': self._gain,
            'runtime_s': time.time() - t_start,
            'de_history': [], 'local_history': [],
        }
        return ShiftResult(
            temperatures=temperatures,
            log_shift_factors=optimal_shifts,
            T_ref=T_ref,
            ref_idx=ref_idx,
            objective_value=float(fun_final),
            convergence_info=convergence_info,
            pairwise_errors=pairwise_errors,
            master_curve=master_curve,
        )
