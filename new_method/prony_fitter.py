"""Prony series fitting for DMA master curves.

Fits a generalized Maxwell model (Prony series) to master curve data
following the Abaqus convention.

Formulation (Abaqus)
--------------------
* Dimensionless relaxation modulus:
      g_R(t) = 1 - sum_i g_i * (1 - exp(-t/tau_i))
* Relaxation modulus:
      E(t) = E_0 * g_R(t) = E_inf + sum_i (E_0 * g_i) * exp(-t/tau_i)
      where E_inf = E_0 * (1 - sum(g_i))
* Frequency domain (storage E', loss E''):
      E'(w)  = E_0*(1 - sum(g_i)) + E_0 * sum[g_i * tau_i^2*w^2 / (1+tau_i^2*w^2)]
      E''(w) = E_0 * sum[g_i * tau_i*w / (1 + tau_i^2*w^2)]
      where w = 2*pi*f is angular frequency in rad/s.
* Constraints (Abaqus + thermodynamic):
      g_i >= 0  (positive spring constants)
      sum(g_i) < 1  (positive equilibrium modulus)
      tau_i > 0  (positive relaxation times)

References
----------
* Generalized Maxwell model and Prony series formulation:
  Ferry, J.D. (1980). *Viscoelastic Properties of Polymers*, 3rd ed.
  Wiley. ISBN: 978-0-471-04894-7.

* Abaqus implementation of viscoelastic Prony series:
  Dassault Systemes (2024). *Abaqus Analysis User's Manual*,
  Section 22.7: Time domain viscoelasticity.
  URL: https://abaqus-docs.mit.edu/2017/English/SIMACAEMATRefMap/simamat-c-timevisco.htm

* Tau optimization via L-BFGS-B:
  Byrd, R.H., Lu, P., Nocedal, J., Zhu, C. (1995).
  "A Limited Memory Algorithm for Bound Constrained Optimization."
  *SIAM J. Sci. Comput.* 16(5), 1190-1208.
  DOI: https://doi.org/10.1137/0916069

* Non-negative least squares (NNLS) for the linear sub-problem when
  optimizing coefficients with fixed tau:
  Lawson, C.L., Hanson, R.J. (1995). *Solving Least Squares Problems*,
  Classics in Applied Mathematics 15, SIAM.
  DOI: https://doi.org/10.1137/1.9781611971217

* Model selection via AIC/BIC:
  Burnham, K.P., Anderson, D.R. (2002). *Model Selection and Multimodel
  Inference: A Practical Information-Theoretic Approach*, 2nd ed.
  Springer. DOI: https://doi.org/10.1007/b97636

* Tau optimization simultaneously with coefficients (NASA RELFIT):
  Bradshaw, R.D., Brinson, L.C. (1997). "A sign-control method for fitting
  and interconverting material functions for linearly viscoelastic
  solids." *Mechanics of Time-Dependent Materials* 1, 85-108.
  DOI: https://doi.org/10.1023/A:1009772212705
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.metrics import r2_score

logger = logging.getLogger(__name__)


@dataclass
class PronyResult:
    """Container for Prony series fitting results.

    Attributes
    ----------
    tau : np.ndarray
        Relaxation times.
    e : np.ndarray
        Prony coefficients.
    E_0 : float
        Reference modulus.
    r2_storage : float
        R-squared for Storage modulus fit.
    r2_loss : float
        R-squared for Loss modulus fit.
    n_terms : int
        Number of Prony terms used.
    model_selection_scores : pd.DataFrame or None
        AIC/BIC scores if auto-selection was used.
    """
    tau: np.ndarray
    e: np.ndarray
    E_0: float
    r2_storage: float
    r2_loss: float
    n_terms: int
    model_selection_scores: pd.DataFrame = None


class PronyFitter:
    """
    Fit Prony series (generalized Maxwell model) to master curve data.

    Parameters
    ----------
    E_infty : float or None
        Reference modulus for objective normalization. If None, estimated from data.
    lambda_reg : float
        L2 regularization weight on Prony coefficients.
    n_terms : int or None
        Fixed number of Prony terms. If None and auto_select=True, determined
        automatically via AIC/BIC.
    auto_select_criterion : str
        Criterion for automatic term selection: 'aic' or 'bic'.
    """

    def __init__(
        self,
        E_infty=None,
        lambda_reg=0.05,
        lambda_spacing=0.5,
        n_terms=None,
        auto_select_criterion='bic',
        optimize_tau=True,
        max_n_terms=None,
    ):
        """
        Parameters
        ----------
        E_infty : float or None
            Reference modulus; estimated from data if None.
        lambda_reg : float
            L2 regularization on Prony coefficients g_i. Higher = smoother fit.
        lambda_spacing : float
            Penalty on uneven tau spacing during tau optimization. Prevents
            tau values from clustering (which produces oscillations).
        n_terms : int or None
            Fixed number of terms; if None, auto-select via BIC/AIC.
        auto_select_criterion : 'aic' or 'bic'
        optimize_tau : bool
            If True, optimize tau positions jointly with g_i and E_0.
        max_n_terms : int or None
            Cap on n_terms during auto-selection. If None, capped at
            max_decades + 2 (to avoid over-parameterization).
        """
        self.E_infty = E_infty
        self.lambda_reg = lambda_reg
        self.lambda_spacing = lambda_spacing
        self.n_terms = n_terms
        self.auto_select_criterion = auto_select_criterion
        self.optimize_tau = optimize_tau
        self.max_n_terms = max_n_terms

        self._result = None
        self._df_filtered = None

    def fit(self, master_curve, checkpoint=None, rolling_window=20):
        """
        Fit Prony series to master curve data.

        Parameters
        ----------
        master_curve : pd.DataFrame
            Must have columns ['f_reduced', 'Storage', 'Loss'].
            f_reduced in log10(Hz), Storage and Loss in log10 scale.
        checkpoint : float or None
            Complex modulus threshold for filtering (linear scale).
            If None, uses all data.
        rolling_window : int
            Window size for rolling mean smoothing.

        Returns
        -------
        PronyResult
        """
        # Convert from log10 to linear scale
        df = pd.DataFrame({
            'f': 10**master_curve['f_reduced'].values,
            'Storage': 10**master_curve['Storage'].values,
            'Loss': 10**master_curve['Loss'].values,
        })
        df.sort_values('f', inplace=True, ignore_index=True)

        # Convert to angular frequency
        df['omega'] = 2 * np.pi * df['f']

        # Compute complex modulus for filtering
        df['Complex'] = np.sqrt(df['Storage']**2 + df['Loss']**2)

        # Bin overlapping data from multiple temperatures into frequency bins.
        # Use MEDIAN (not mean) to preserve Loss peak shape and resist outliers.
        n_bins = min(500, len(df) // 3)
        if n_bins > 10:
            df['f_bin'] = pd.cut(np.log10(df['f']), bins=n_bins, labels=False)
            df = df.groupby('f_bin', observed=True).agg({
                'f': 'median', 'omega': 'median',
                'Storage': 'median', 'Loss': 'median', 'Complex': 'median',
            }).reset_index(drop=True)
            df.sort_values('f', inplace=True, ignore_index=True)
            logger.info(f"Binned to {len(df)} frequency points")

        df.dropna(inplace=True)

        # Filter by checkpoint only if explicitly provided
        if checkpoint is not None:
            df = df[df['Complex'] < checkpoint].copy()
            logger.info(f"Filtered by checkpoint={checkpoint:.1f}: {len(df)} points remain")

        if len(df) < 5:
            raise ValueError(
                f"Too few data points ({len(df)}) after filtering with "
                f"checkpoint={checkpoint:.0f}. Try increasing the checkpoint value."
            )

        self._df_filtered = df

        # Estimate E_infty from data if not provided
        if self.E_infty is None:
            self.E_infty = df['Storage'].max()
            logger.info(f"E_infty estimated from data: {self.E_infty:.1f}")

        omega = df['omega'].values
        E_s = df['Storage'].values
        E_l = df['Loss'].values
        f_min = df['f'].min()
        f_max = df['f'].max()

        if self.n_terms is not None:
            # Fixed number of terms
            tau = self._compute_tau(f_min, f_max, self.n_terms)
            self._result = self._fit_single(omega, E_s, E_l, tau)
        else:
            # Automatic selection of n_terms
            self._result = self._auto_select(omega, E_s, E_l, f_min, f_max)

        # Tau optimization: refine tau positions jointly with e_i and E_0
        if self.optimize_tau:
            logger.info("Optimizing tau positions jointly with coefficients...")
            self._result = self._optimize_tau(
                omega, E_s, E_l, self._result.tau
            )
            # Preserve model selection scores from auto-select
            if hasattr(self, '_auto_scores'):
                self._result.model_selection_scores = self._auto_scores

        return self._result

    def predict(self, f):
        """
        Predict Storage and Loss moduli at given frequencies.

        Parameters
        ----------
        f : array-like
            Frequencies in Hz.

        Returns
        -------
        Storage_pred : np.ndarray
        Loss_pred : np.ndarray
        """
        if self._result is None:
            raise ValueError("No fit results. Call fit() first.")
        omega = 2 * np.pi * np.asarray(f)
        S = self.prony_storage(omega, self._result.e, self._result.tau, self._result.E_0)
        L = self.prony_loss(omega, self._result.e, self._result.tau, self._result.E_0)
        return S, L

    def get_parameters(self):
        """
        Return Prony parameters as a DataFrame.

        Returns
        -------
        pd.DataFrame
            Columns: 'tau', 'e', with E_0 as an attribute.
        float
            E_0 value.
        """
        if self._result is None:
            raise ValueError("No fit results. Call fit() first.")
        df = pd.DataFrame({'tau': self._result.tau, 'e': self._result.e})
        return df, self._result.E_0

    def plot_fit(self, ax=None):
        """
        Plot experimental vs fitted Storage and Loss moduli.

        Returns
        -------
        fig : matplotlib.figure.Figure
        """
        if self._result is None or self._df_filtered is None:
            raise ValueError("No fit results. Call fit() first.")

        df = self._df_filtered
        omega = df['omega'].values

        fitted_S = self.prony_storage(
            omega, self._result.e, self._result.tau, self._result.E_0
        )
        fitted_L = self.prony_loss(
            omega, self._result.e, self._result.tau, self._result.E_0
        )

        if ax is None:
            fig, axs = plt.subplots(1, 2, figsize=(12, 5))
        else:
            axs = ax
            fig = axs[0].get_figure()

        # Storage
        axs[0].plot(df['f'], df['Storage'], 'b.-', markersize=3,
                    label='Master Curve')
        axs[0].plot(df['f'], fitted_S, 'r--', linewidth=2,
                    label=f'Prony Fit ($R^2$={self._result.r2_storage:.3f})')
        axs[0].set_xlabel(r'Frequency $f$ [Hz]')
        axs[0].set_ylabel(r"Storage Modulus $E'$ [MPa]")
        axs[0].set_xscale('log')
        axs[0].set_yscale('log')
        axs[0].legend()
        axs[0].grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)

        # Loss
        axs[1].plot(df['f'], df['Loss'], 'b.-', markersize=3,
                    label='Master Curve')
        axs[1].plot(df['f'], fitted_L, 'r--', linewidth=2,
                    label=f'Prony Fit ($R^2$={self._result.r2_loss:.3f})')
        axs[1].set_xlabel(r'Frequency $f$ [Hz]')
        axs[1].set_ylabel(r"Loss Modulus $E''$ [MPa]")
        axs[1].set_xscale('log')
        axs[1].set_yscale('log')
        axs[1].legend()
        axs[1].grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)

        plt.tight_layout()
        return fig

    def plot_model_selection(self, ax=None):
        """
        Plot AIC/BIC vs number of Prony terms.

        Returns
        -------
        fig : matplotlib.figure.Figure
        """
        if self._result is None or self._result.model_selection_scores is None:
            raise ValueError("No model selection data. Run fit() with auto selection.")

        scores = self._result.model_selection_scores

        if ax is None:
            fig, ax1 = plt.subplots(figsize=(8, 5))
        else:
            ax1 = ax
            fig = ax1.get_figure()

        ax1.plot(scores['n_terms'], scores['bic'], 'bo-', label='BIC')
        ax1.plot(scores['n_terms'], scores['aic'], 'rs--', label='AIC')
        ax1.set_xlabel('Number of Prony Terms')
        ax1.set_ylabel('Information Criterion')
        ax1.legend(loc='upper left')
        ax1.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)

        ax2 = ax1.twinx()
        ax2.plot(scores['n_terms'], scores['r2_storage'], 'g^-', alpha=0.7,
                 label='$R^2$ Storage')
        ax2.plot(scores['n_terms'], scores['r2_loss'], 'mv-', alpha=0.7,
                 label='$R^2$ Loss')
        ax2.set_ylabel('$R^2$ Score')
        ax2.legend(loc='upper right')

        plt.title('Prony Series Model Selection')
        plt.tight_layout()
        return fig

    # ------------------------------------------------------------------
    # Static methods: Prony series formulas
    # ------------------------------------------------------------------

    @staticmethod
    def prony_storage(omega, e, tau, E_0):
        """
        Vectorized Prony series Storage modulus E'(omega).

        E'(w) = E_0*(1 - sum(e_i)) + E_0 * sum[e_i * tau_i^2*w^2 / (1 + tau_i^2*w^2)]
        """
        e = np.asarray(e)
        tau = np.asarray(tau)
        omega = np.asarray(omega)

        tau2_w2 = (tau[:, None]**2) * (omega[None, :]**2)
        return E_0 * (1 - np.sum(e)) + E_0 * np.sum(
            e[:, None] * tau2_w2 / (1 + tau2_w2), axis=0
        )

    @staticmethod
    def prony_loss(omega, e, tau, E_0):
        """
        Vectorized Prony series Loss modulus E''(omega).

        E''(w) = E_0 * sum[e_i * tau_i*w / (1 + tau_i^2*w^2)]
        """
        e = np.asarray(e)
        tau = np.asarray(tau)
        omega = np.asarray(omega)

        tau_w = tau[:, None] * omega[None, :]
        tau2_w2 = (tau[:, None]**2) * (omega[None, :]**2)
        return E_0 * np.sum(e[:, None] * tau_w / (1 + tau2_w2), axis=0)

    # ------------------------------------------------------------------
    # Internal methods
    # ------------------------------------------------------------------

    def _compute_tau(self, f_min, f_max, n_terms):
        """Compute log-spaced relaxation times across the frequency range."""
        log_f_min = np.ceil(np.log10(f_min))
        log_f_max = np.floor(np.log10(f_max))
        return np.logspace(log_f_min, log_f_max, n_terms)

    def _objective_full(self, params, omega, E_s, E_l, n_terms,
                        E_s_scale, E_l_scale):
        """Objective for joint tau + coefficient optimization.

        Optimizes log10(tau), g_i, and E_0 simultaneously with two
        regularization terms:
          1. L2 on g_i (smooth small coefficients)
          2. Spacing penalty on tau (prevents clustering \u2192 no oscillations)

        Follows Abaqus convention: g_i in [0,1], sum(g_i) < 1.
        params layout: [log10(tau_0..n-1), g_0..n-1, E_0]
        """
        log_tau = params[:n_terms]
        g = params[n_terms:2 * n_terms]
        E_0 = params[2 * n_terms]

        tau = 10**log_tau

        E_s_pred = self.prony_storage(omega, g, tau, E_0)
        E_l_pred = self.prony_loss(omega, g, tau, E_0)

        # Coefficient L2 regularization
        reg = self.lambda_reg * np.sum(g**2)

        # Tau spacing regularization: penalize non-uniform log-spacing.
        # Without this, the optimizer clusters tau values together, causing
        # oscillatory predictions in the Loss modulus.
        spacing_reg = 0.0
        if n_terms >= 3 and self.lambda_spacing > 0:
            sorted_log_tau = np.sort(log_tau)
            spacings = np.diff(sorted_log_tau)
            expected = (sorted_log_tau[-1] - sorted_log_tau[0]) / (n_terms - 1)
            spacing_reg = self.lambda_spacing * np.sum(
                (spacings - expected) ** 2
            )

        return (
            np.sum((E_s - E_s_pred)**2) / E_s_scale
            + np.sum((E_l - E_l_pred)**2) / E_l_scale
            + reg
            + spacing_reg
        )

    def _optimize_tau(self, omega, E_s, E_l, tau_init):
        """Optimize tau positions jointly with g_i and E_0.

        Uses the fixed-tau solution as initial guess, then optimizes
        all parameters simultaneously via L-BFGS-B.

        Tau values are optimized in log10 space for numerical conditioning.
        g_i are bounded to [0, 1] (Abaqus convention).
        The sum(g_i) < 1 constraint is enforced post-hoc.

        References:
            - NASA RELFIT (TM-2000-210123): iterative tau + coefficient optimization
            - Springer 2018: optimal discrete-time Prony series
            - Abaqus: g_i = E_i/E_0, sum(g_i) < 1 for positive E_inf

        Parameters
        ----------
        omega : np.ndarray
            Angular frequencies (rad/s).
        E_s, E_l : np.ndarray
            Storage and Loss modulus data.
        tau_init : np.ndarray
            Initial tau from fixed log-spacing.

        Returns
        -------
        PronyResult
        """
        n = len(tau_init)

        # Get baseline from fixed-tau fit
        fixed_result = self._fit_single(omega, E_s, E_l, tau_init)

        # Precompute normalization scales
        E_s_scale = max(np.mean(E_s**2), 1e-10)
        E_l_scale = max(np.mean(E_l**2), 1e-10)

        # Build initial guess
        log_tau_init = np.log10(tau_init)
        x0 = np.concatenate([log_tau_init, fixed_result.e, [fixed_result.E_0]])

        # Bounds
        log_f_range = np.log10(omega.max() / (2 * np.pi)) - np.log10(omega.min() / (2 * np.pi))
        tau_margin = max(2.0, log_f_range * 0.15)
        tau_lo = np.log10(omega.min() / (2 * np.pi)) - tau_margin
        tau_hi = np.log10(omega.max() / (2 * np.pi)) + tau_margin

        bounds = [(tau_lo, tau_hi)] * n   # log10(tau)
        bounds += [(0, 1)] * n             # g_i (Abaqus: 0 <= g_i <= 1)
        bounds += [(1.0, None)]            # E_0 > 0

        result = minimize(
            self._objective_full,
            x0,
            args=(omega, E_s, E_l, n, E_s_scale, E_l_scale),
            bounds=bounds,
            method='L-BFGS-B',
            options={'maxiter': 5000, 'ftol': 1e-15},
        )

        # Extract and sort by tau
        log_tau_opt = result.x[:n]
        g_opt = result.x[n:2 * n]
        E_0_opt = result.x[2 * n]
        tau_opt = 10**log_tau_opt

        order = np.argsort(tau_opt)
        tau_opt = tau_opt[order]
        g_opt = g_opt[order]

        # Enforce sum(g_i) < 1 if violated
        if np.sum(g_opt) >= 1.0:
            g_opt = g_opt * 0.99 / np.sum(g_opt)

        S_pred = self.prony_storage(omega, g_opt, tau_opt, E_0_opt)
        L_pred = self.prony_loss(omega, g_opt, tau_opt, E_0_opt)

        r2_s = r2_score(E_s, S_pred)
        r2_l = r2_score(E_l, L_pred)

        logger.info(f"Tau-optimized Prony: n={n}, R2_S={r2_s:.4f}, R2_L={r2_l:.4f} "
                    f"(fixed-tau was R2_S={fixed_result.r2_storage:.4f}, "
                    f"R2_L={fixed_result.r2_loss:.4f})")

        return PronyResult(
            tau=tau_opt, e=g_opt, E_0=E_0_opt,
            r2_storage=r2_s, r2_loss=r2_l, n_terms=n,
        )

    def _objective(self, params, omega, E_s, E_l, tau):
        """L-BFGS-B objective with L2 regularization.

        Normalizes Storage and Loss errors independently so that the
        smaller Loss modulus gets equal weight in the optimization.
        """
        e = params[:-1]
        E_0 = params[-1]

        E_s_pred = self.prony_storage(omega, e, tau, E_0)
        E_l_pred = self.prony_loss(omega, e, tau, E_0)

        reg = self.lambda_reg * np.sum(e**2)

        # Normalize each modulus by its own scale so Loss isn't invisible
        E_s_scale = max(np.mean(E_s**2), 1e-10)
        E_l_scale = max(np.mean(E_l**2), 1e-10)

        return (
            np.sum((E_s - E_s_pred)**2) / E_s_scale
            + np.sum((E_l - E_l_pred)**2) / E_l_scale
            + reg
        )

    def _fit_single(self, omega, E_s, E_l, tau):
        """Fit Prony series with fixed tau."""
        n = len(tau)
        x0 = np.append(np.ones(n) * 0.5, 1.0)
        bounds = [(0, 1)] * n + [(0, None)]

        result = minimize(
            self._objective,
            x0,
            args=(omega, E_s, E_l, tau),
            bounds=bounds,
            method='L-BFGS-B',
        )

        e_fit = result.x[:-1]
        E_0_fit = result.x[-1]

        S_pred = self.prony_storage(omega, e_fit, tau, E_0_fit)
        L_pred = self.prony_loss(omega, e_fit, tau, E_0_fit)

        r2_s = r2_score(E_s, S_pred)
        r2_l = r2_score(E_l, L_pred)

        if not result.success:
            logger.warning("Prony optimization did not converge.")
        else:
            logger.info(f"Prony fit: n_terms={n}, R2_S={r2_s:.4f}, R2_L={r2_l:.4f}")

        return PronyResult(
            tau=tau, e=e_fit, E_0=E_0_fit,
            r2_storage=r2_s, r2_loss=r2_l, n_terms=n,
        )

    def _auto_select(self, omega, E_s, E_l, f_min, f_max):
        """Automatic selection of optimal number of Prony terms."""
        log_f_min = np.ceil(np.log10(f_min))
        log_f_max = np.floor(np.log10(f_max))
        max_decades = int(log_f_max - log_f_min + 1)
        M = len(omega)

        # Cap n_terms to prevent over-parameterization.
        # Default: max_decades + 2 (roughly one term per decade + a few extras).
        # Too many terms \u2192 tau values cluster \u2192 oscillatory Prony predictions.
        upper = self.max_n_terms if self.max_n_terms else max_decades + 2
        n_range = range(2, min(upper + 1, max_decades + 6))
        scores = []
        best_result_obj = None
        best_criterion_val = np.inf
        best_n = None
        best_tau = None

        for n in n_range:
            tau = np.logspace(log_f_min, log_f_max, n)
            x0 = np.append(np.ones(n) * 0.5, 1.0)
            bounds = [(0, 1)] * n + [(0, None)]

            result = minimize(
                self._objective,
                x0,
                args=(omega, E_s, E_l, tau),
                bounds=bounds,
                method='L-BFGS-B',
            )

            e_fit = result.x[:-1]
            E_0_fit = result.x[-1]

            S_pred = self.prony_storage(omega, e_fit, tau, E_0_fit)
            L_pred = self.prony_loss(omega, e_fit, tau, E_0_fit)

            rss = np.sum((E_s - S_pred)**2) + np.sum((E_l - L_pred)**2)
            k = n + 1

            if rss > 0 and M > 0:
                log_lik = M * np.log(rss / M)
            else:
                log_lik = -np.inf

            aic = log_lik + 2 * k
            bic = log_lik + k * np.log(M)

            r2_s = r2_score(E_s, S_pred)
            r2_l = r2_score(E_l, L_pred)

            scores.append({
                'n_terms': n, 'aic': aic, 'bic': bic,
                'rss': rss, 'r2_storage': r2_s, 'r2_loss': r2_l,
            })

            crit = bic if self.auto_select_criterion == 'bic' else aic
            if crit < best_criterion_val:
                best_criterion_val = crit
                best_result_obj = result
                best_n = n
                best_tau = tau

        scores_df = pd.DataFrame(scores)
        self._auto_scores = scores_df  # preserve for tau optimization step

        logger.info(f"Auto Prony: best n_terms={best_n} "
                    f"({self.auto_select_criterion.upper()}={best_criterion_val:.2f})")

        e_best = best_result_obj.x[:-1]
        E_0_best = best_result_obj.x[-1]

        S_pred = self.prony_storage(omega, e_best, best_tau, E_0_best)
        L_pred = self.prony_loss(omega, e_best, best_tau, E_0_best)

        return PronyResult(
            tau=best_tau,
            e=e_best,
            E_0=E_0_best,
            r2_storage=r2_score(E_s, S_pred),
            r2_loss=r2_score(E_l, L_pred),
            n_terms=best_n,
            model_selection_scores=scores_df,
        )
