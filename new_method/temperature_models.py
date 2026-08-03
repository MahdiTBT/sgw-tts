"""Temperature-dependent shift factor models.

Fits three classical models to the relationship between temperature and
shift factor log10(a_T):

* **Polynomial** (empirical, any degree).
* **Williams-Landel-Ferry (WLF)** equation.
  Reference: Williams, M.L., Landel, R.F., Ferry, J.D. (1955).
  "The Temperature Dependence of Relaxation Mechanisms in Amorphous
  Polymers and Other Glass-Forming Liquids."
  *Journal of the American Chemical Society* 77(14), 3701-3707.
  DOI: https://doi.org/10.1021/ja01619a008
* **Arrhenius** equation for thermally activated processes.
  Reference: Arrhenius, S. (1889). "Ueber die Reaktionsgeschwindigkeit
  bei der Inversion von Rohrzucker durch Sauren."
  *Zeitschrift fur physikalische Chemie* 4U(1), 226-248.
  DOI: https://doi.org/10.1515/zpch-1889-0416

The WLF fit is constrained with literature-based bounds on C1, C2 and
includes a bootstrap procedure for uncertainty quantification.
"""

import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score

logger = logging.getLogger(__name__)


class TemperatureModels:
    """
    Fit and compare temperature-shift factor models.

    Supports three models:
      - Polynomial: log10(a_T) = a_n*T^n + ... + a_1*T + a_0
      - WLF: log10(a_T) = -C1*(T - T_ref) / (C2 + T - T_ref)
      - Arrhenius: ln(a_T) = Ea/R * (1/T - 1/T_ref)  [T in Kelvin]

    Parameters
    ----------
    T : array-like
        Temperatures in Celsius.
    log_aT : array-like
        Shift factors in log10 scale.
    T_ref : float
        Reference temperature in Celsius.
    """

    def __init__(self, T, log_aT, T_ref):
        self.T = np.asarray(T, dtype=float)
        self.log_aT = np.asarray(log_aT, dtype=float)
        self.T_ref = float(T_ref)

        # Polynomial fit results
        self.poly_degree = None
        self.poly_coeffs = None
        self.poly_r2 = None

        # WLF fit results
        self.wlf_C1 = None
        self.wlf_C2 = None
        self.wlf_r2 = None

        # Arrhenius fit results
        self.Ea = None
        self.arrhenius_intercept = None
        self.arrhenius_r2 = None

    def fit_polynomial(self, degree=3):
        """
        Fit a polynomial to (T, log10(a_T)).

        Parameters
        ----------
        degree : int
            Polynomial degree.

        Returns
        -------
        coeffs : np.ndarray
            Polynomial coefficients [a_n, ..., a_0].
        r2 : float
            R-squared.
        """
        self.poly_degree = degree
        self.poly_coeffs = np.polyfit(self.T, self.log_aT, degree)
        y_pred = np.polyval(self.poly_coeffs, self.T)
        self.poly_r2 = r2_score(self.log_aT, y_pred)

        logger.info(f"Polynomial fit (deg={degree}): R2={self.poly_r2:.4f}")
        return self.poly_coeffs, self.poly_r2

    def fit_wlf(self, C1_bounds=(0.1, 100.0), C2_bounds=(5.0, 500.0),
                n_starts=20):
        """
        Fit the Williams-Landel-Ferry equation with physical constraints.

        WLF: log10(a_T) = -C1 * (T - T_ref) / (C2 + T - T_ref)

        Literature-based physical ranges (sources: Wikipedia WLF equation,
        TA Instruments TN-144, Ferry "Viscoelastic Properties of Polymers"):
          - Universal constants at T_ref = T_g: C1 ~ 17.44, C2 ~ 51.6 K
          - Typical ranges: C1 in [1, 40], C2 in [20, 300]
          - Epoxy resins: C1 ~ 5.7, C2 ~ 97 K
          - C1 and C2 must be positive for physically meaningful results
          - The WLF equation applies in the range [T_g, T_g + 100 C]

        A multi-start approach is used: the fitting is repeated with
        different initial guesses spread across the bounded region, and
        the best (highest R2) physically valid result is kept.

        Parameters
        ----------
        C1_bounds : tuple of float
            (min, max) bounds for C1 (default: 0.1 to 100).
        C2_bounds : tuple of float
            (min, max) bounds for C2 (default: 5 to 500).
        n_starts : int
            Number of random initial guesses to try (default: 20).

        Returns
        -------
        C1 : float or None
        C2 : float or None
        r2 : float or None
        """
        def wlf_model(T, C1, C2):
            return -C1 * (T - self.T_ref) / (C2 + T - self.T_ref)

        bounds_lower = [C1_bounds[0], C2_bounds[0]]
        bounds_upper = [C1_bounds[1], C2_bounds[1]]

        # Generate initial guesses: known universal values + random spread
        rng = np.random.default_rng(42)
        starts = [
            (17.44, 51.6),   # universal at Tg
            (8.86, 101.6),   # universal at Tg + 50
            (5.0, 100.0),    # epoxy-like
            (10.0, 50.0),
            (20.0, 150.0),
            (30.0, 200.0),
        ]
        for _ in range(n_starts - len(starts)):
            c1 = rng.uniform(C1_bounds[0], C1_bounds[1])
            c2 = rng.uniform(C2_bounds[0], C2_bounds[1])
            starts.append((c1, c2))

        best_r2 = -np.inf
        best_popt = None

        for c1_0, c2_0 in starts:
            try:
                popt, _ = curve_fit(
                    wlf_model, self.T, self.log_aT,
                    p0=[c1_0, c2_0],
                    bounds=(bounds_lower, bounds_upper),
                    maxfev=10000,
                )
                y_pred = wlf_model(self.T, *popt)
                r2 = r2_score(self.log_aT, y_pred)

                if r2 > best_r2:
                    best_r2 = r2
                    best_popt = popt
            except (RuntimeError, ValueError):
                continue

        if best_popt is not None:
            self.wlf_C1, self.wlf_C2 = best_popt
            self.wlf_r2 = best_r2
            logger.info(f"WLF fit: C1={self.wlf_C1:.3f}, C2={self.wlf_C2:.3f}, "
                        f"R2={self.wlf_r2:.4f} (best of {n_starts} starts)")
        else:
            logger.warning("WLF fitting failed for all initial guesses.")
            self.wlf_C1 = self.wlf_C2 = self.wlf_r2 = None

        return self.wlf_C1, self.wlf_C2, self.wlf_r2

    def fit_wlf_bootstrap(self, n_resamples=200, seed=42,
                          C1_bounds=(0.1, 100.0), C2_bounds=(5.0, 500.0)):
        """Bootstrap WLF fit for uncertainty quantification.

        Resamples the (T, log_aT) data with replacement `n_resamples` times,
        fits WLF to each resample, and reports the distribution of C1, C2.
        This gives a confidence band on the WLF prediction instead of a
        single deterministic fit.

        Returns
        -------
        dict with keys:
            C1_median, C1_ci : float, (lo, hi)
            C2_median, C2_ci : float, (lo, hi)
            all_C1, all_C2   : np.ndarray of individual fit results
            log_aT_band      : callable  band(T_array) -> (lo, median, hi)
            predictions      : np.ndarray of shape (n_resamples, len(T_grid))
            T_grid           : np.ndarray for plotting
        """
        def wlf_model(T, C1, C2, Tref):
            return -C1 * (T - Tref) / (C2 + T - Tref)

        rng = np.random.default_rng(seed)
        N = len(self.T)

        # Grid to evaluate band on
        T_grid = np.linspace(self.T.min() - 5, self.T.max() + 5, 200)

        all_C1, all_C2, all_r2 = [], [], []
        predictions = []

        bounds_lower = [C1_bounds[0], C2_bounds[0]]
        bounds_upper = [C1_bounds[1], C2_bounds[1]]

        for _ in range(n_resamples):
            idx = rng.integers(0, N, N)
            T_boot = self.T[idx]
            y_boot = self.log_aT[idx]

            # Fit WLF with a few starts
            best_r2_b = -np.inf
            best_c = None
            for c1_0, c2_0 in [(17.44, 51.6), (10.0, 100.0),
                                (30.0, 200.0), (5.0, 50.0)]:
                try:
                    popt, _ = curve_fit(
                        lambda T, C1, C2: wlf_model(T, C1, C2, self.T_ref),
                        T_boot, y_boot,
                        p0=[c1_0, c2_0],
                        bounds=(bounds_lower, bounds_upper),
                        maxfev=5000,
                    )
                    pred = wlf_model(T_boot, *popt, self.T_ref)
                    r2 = r2_score(y_boot, pred)
                    if r2 > best_r2_b:
                        best_r2_b = r2
                        best_c = popt
                except Exception:
                    continue

            if best_c is None:
                continue
            all_C1.append(best_c[0])
            all_C2.append(best_c[1])
            all_r2.append(best_r2_b)
            predictions.append(wlf_model(T_grid, *best_c, self.T_ref))

        all_C1 = np.array(all_C1)
        all_C2 = np.array(all_C2)
        predictions = np.array(predictions)

        # Compute percentile band of log_aT across resamples
        lo = np.percentile(predictions, 2.5, axis=0)
        med = np.percentile(predictions, 50.0, axis=0)
        hi = np.percentile(predictions, 97.5, axis=0)

        logger.info(
            f"WLF bootstrap ({n_resamples} resamples): "
            f"C1={np.median(all_C1):.2f} [{np.percentile(all_C1,2.5):.2f}, "
            f"{np.percentile(all_C1,97.5):.2f}], "
            f"C2={np.median(all_C2):.2f} "
            f"[{np.percentile(all_C2,2.5):.2f}, {np.percentile(all_C2,97.5):.2f}]"
        )

        return {
            'C1_median': float(np.median(all_C1)),
            'C1_ci': (float(np.percentile(all_C1, 2.5)),
                      float(np.percentile(all_C1, 97.5))),
            'C2_median': float(np.median(all_C2)),
            'C2_ci': (float(np.percentile(all_C2, 2.5)),
                      float(np.percentile(all_C2, 97.5))),
            'r2_median': float(np.median(all_r2)),
            'all_C1': all_C1,
            'all_C2': all_C2,
            'T_grid': T_grid,
            'band_lo': lo,
            'band_median': med,
            'band_hi': hi,
        }

    def fit_arrhenius(self, R=8.314):
        """
        Fit the Arrhenius model.

        ln(a_T) = Ea/R * (1/T - 1/T_ref)  [T in Kelvin]

        Parameters
        ----------
        R : float
            Gas constant in J/(mol*K).

        Returns
        -------
        Ea : float
            Activation energy in J/mol.
        r2 : float
        """
        T_K = self.T + 273.15
        T_ref_K = self.T_ref + 273.15

        x = 1.0 / T_K - 1.0 / T_ref_K
        y = np.log(10**self.log_aT)  # convert log10(a_T) to ln(a_T)

        slope, intercept = np.polyfit(x, y, 1)
        y_pred = slope * x + intercept

        self.Ea = slope * R
        self.arrhenius_intercept = intercept
        self.arrhenius_r2 = r2_score(y, y_pred)

        logger.info(f"Arrhenius fit: Ea={self.Ea / 1000:.2f} kJ/mol, "
                    f"R2={self.arrhenius_r2:.4f}")
        return self.Ea, self.arrhenius_r2

    def fit_all(self, poly_degree=3):
        """
        Fit all three models and return a comparison table.

        Parameters
        ----------
        poly_degree : int
            Degree for polynomial fit.

        Returns
        -------
        pd.DataFrame
            Comparison table with model name, parameters, and R2.
        """
        self.fit_polynomial(degree=poly_degree)
        self.fit_wlf()
        self.fit_arrhenius()

        records = []

        if self.poly_coeffs is not None:
            records.append({
                'Model': 'Polynomial',
                'Parameters': f'degree={self.poly_degree}',
                'R2': self.poly_r2,
            })

        if self.wlf_C1 is not None:
            records.append({
                'Model': 'WLF',
                'Parameters': f'C1={self.wlf_C1:.3f}, C2={self.wlf_C2:.3f}',
                'R2': self.wlf_r2,
            })

        if self.Ea is not None:
            records.append({
                'Model': 'Arrhenius',
                'Parameters': f'Ea={self.Ea / 1000:.2f} kJ/mol',
                'R2': self.arrhenius_r2,
            })

        return pd.DataFrame(records)

    def predict(self, T_new, model='best'):
        """
        Predict log10(a_T) at new temperatures.

        Parameters
        ----------
        T_new : array-like
            New temperatures in Celsius.
        model : str
            Which model to use: 'polynomial', 'wlf', 'arrhenius', or 'best'.
            'best' selects the model with highest R2.

        Returns
        -------
        np.ndarray
            Predicted log10(a_T).
        """
        T_new = np.asarray(T_new, dtype=float)

        if model == 'best':
            models = {}
            if self.poly_r2 is not None:
                models['polynomial'] = self.poly_r2
            if self.wlf_r2 is not None:
                models['wlf'] = self.wlf_r2
            if self.arrhenius_r2 is not None:
                models['arrhenius'] = self.arrhenius_r2
            if not models:
                raise ValueError("No models fitted yet. Call fit_all() first.")
            model = max(models, key=models.get)
            logger.info(f"Using best model: {model}")

        if model == 'polynomial':
            if self.poly_coeffs is None:
                raise ValueError("Polynomial not fitted.")
            return np.polyval(self.poly_coeffs, T_new)

        elif model == 'wlf':
            if self.wlf_C1 is None:
                raise ValueError("WLF not fitted.")
            return -self.wlf_C1 * (T_new - self.T_ref) / (
                self.wlf_C2 + T_new - self.T_ref
            )

        elif model == 'arrhenius':
            if self.Ea is None:
                raise ValueError("Arrhenius not fitted.")
            T_K = T_new + 273.15
            T_ref_K = self.T_ref + 273.15
            R = 8.314
            ln_aT = (self.Ea / R * (1.0 / T_K - 1.0 / T_ref_K)
                      + self.arrhenius_intercept)
            return ln_aT / np.log(10)  # convert ln to log10

        else:
            raise ValueError(f"Unknown model: {model}")

    def plot_comparison(self, ax=None):
        """
        Plot data and all fitted models overlaid for comparison.

        Returns
        -------
        fig : matplotlib.figure.Figure
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))
        else:
            fig = ax.get_figure()

        T_plot = np.linspace(self.T.min(), self.T.max(), 300)

        ax.plot(self.T, self.log_aT, 'ko', markersize=8, label='Data', zorder=5)

        if self.poly_coeffs is not None:
            Y_poly = np.polyval(self.poly_coeffs, T_plot)
            ax.plot(T_plot, Y_poly, 'b-', linewidth=2,
                    label=f'Polynomial (deg={self.poly_degree}), '
                          f'$R^2$={self.poly_r2:.4f}')

        if self.wlf_C1 is not None:
            Y_wlf = -self.wlf_C1 * (T_plot - self.T_ref) / (
                self.wlf_C2 + T_plot - self.T_ref
            )
            ax.plot(T_plot, Y_wlf, 'r--', linewidth=2,
                    label=f'WLF ($C_1$={self.wlf_C1:.2f}, $C_2$={self.wlf_C2:.2f}), '
                          f'$R^2$={self.wlf_r2:.4f}')

        if self.Ea is not None:
            T_K_plot = T_plot + 273.15
            T_ref_K = self.T_ref + 273.15
            R = 8.314
            ln_aT = (self.Ea / R * (1.0 / T_K_plot - 1.0 / T_ref_K)
                      + self.arrhenius_intercept)
            log10_aT = ln_aT / np.log(10)
            ax.plot(T_plot, log10_aT, 'g-.', linewidth=2,
                    label=f'Arrhenius ($E_a$={self.Ea / 1000:.1f} kJ/mol), '
                          f'$R^2$={self.arrhenius_r2:.4f}')

        ax.set_xlabel('Temperature [C]')
        ax.set_ylabel(r'$\log_{10}(a_T)$')
        ax.set_title('Shift Factor Models Comparison')
        ax.legend()
        ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
        plt.tight_layout()
        return fig

    def get_polynomial(self):
        """Return the fitted polynomial as np.poly1d."""
        if self.poly_coeffs is None:
            raise ValueError("No polynomial fit. Call fit_polynomial() first.")
        return np.poly1d(self.poly_coeffs)

    def get_wlf_function(self):
        """Return a callable WLF function: f(T) -> log10(a_T)."""
        if self.wlf_C1 is None:
            raise ValueError("No WLF fit. Call fit_wlf() first.")
        C1, C2, T_ref = self.wlf_C1, self.wlf_C2, self.T_ref

        def wlf(T):
            return -C1 * (T - T_ref) / (C2 + T - T_ref)

        return wlf
