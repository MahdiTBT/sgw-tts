"""PronyFitterV2: relative-error objective + adaptive tau refinement.

Why v1 misfits the glass-rubber knee
------------------------------------
v1 minimises SQUARED LINEAR residuals normalised by the mean-square
modulus.  With a glassy/rubbery contrast of ~130x, the rubbery half of
the master curve (tens of MPa) contributes ~1e-4 of the objective of
the glassy half (thousands of MPa): the optimiser simply cannot see the
knee or the plateau.  That is exactly where the paper's Fig. 17 shows
residuals (R2_S = 0.974).

v2 changes
----------
1. RELATIVE-ERROR OBJECTIVE: residuals (pred-data)/data on both
   channels -- equivalent to log-space fitting to first order -- so all
   twenty decades count equally.  This is the standard recommendation
   for wide-range viscoelastic fits (cf. Singh, Soulages & Ewoldt 2019
   on residual weighting).
2. ADAPTIVE TAU INSERTION: after the joint tau optimisation, up to
   `max_extra_terms` additional relaxation times are inserted at the
   frequency of the largest remaining log-space residual and the fit is
   repeated; an insertion is kept only if it improves log-space R2.
3. Log-space R2 reported (r2_storage_log / r2_loss_log) alongside the
   linear-space values for backward comparability.
"""

import logging

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import r2_score

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from new_method.prony_fitter import PronyFitter, PronyResult

logger = logging.getLogger(__name__)


class PronyFitterV2(PronyFitter):

    def __init__(self, *args, max_extra_terms=5, insert_tol=1e-3,
                 lin_blend=0.25, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_extra_terms = max_extra_terms
        self.insert_tol = insert_tol
        # lin_blend in [0, 1]: 0 = pure relative-error objective,
        # 1 = pure v1 (normalised linear) objective.  A small linear
        # admixture keeps the absolute fit of the loss peak while the
        # relative term fixes the knee and the rubbery plateau.
        self.lin_blend = lin_blend

    # ---------------- relative-error objectives ----------------
    def _objective(self, params, omega, E_s, E_l, tau):
        e = params[:-1]
        E_0 = params[-1]
        E_s_pred = self.prony_storage(omega, e, tau, E_0)
        E_l_pred = self.prony_loss(omega, e, tau, E_0)
        reg = self.lambda_reg * np.sum(e ** 2)
        rs = (E_s_pred - E_s) / np.maximum(E_s, 1e-12)
        rl = (E_l_pred - E_l) / np.maximum(E_l, 1e-12)
        rel = np.mean(rs ** 2) + np.mean(rl ** 2)
        b = getattr(self, 'lin_blend', 0.0)
        if b > 0:
            lin = (np.mean((E_s - E_s_pred) ** 2) / max(np.mean(E_s ** 2), 1e-10)
                   + np.mean((E_l - E_l_pred) ** 2) / max(np.mean(E_l ** 2), 1e-10))
            return (1 - b) * rel + b * lin + reg
        return rel + reg

    def _objective_full(self, params, omega, E_s, E_l, n_terms,
                        E_s_scale, E_l_scale):
        log_tau = params[:n_terms]
        g = params[n_terms:2 * n_terms]
        E_0 = params[2 * n_terms]
        tau = 10 ** log_tau
        E_s_pred = self.prony_storage(omega, g, tau, E_0)
        E_l_pred = self.prony_loss(omega, g, tau, E_0)
        reg = self.lambda_reg * np.sum(g ** 2)
        spacing_reg = 0.0
        if n_terms >= 3 and self.lambda_spacing > 0:
            sorted_log_tau = np.sort(log_tau)
            spacings = np.diff(sorted_log_tau)
            expected = (sorted_log_tau[-1] - sorted_log_tau[0]) / (n_terms - 1)
            spacing_reg = self.lambda_spacing * np.sum((spacings - expected) ** 2)
        rs = (E_s_pred - E_s) / np.maximum(E_s, 1e-12)
        rl = (E_l_pred - E_l) / np.maximum(E_l, 1e-12)
        rel = np.mean(rs ** 2) + np.mean(rl ** 2)
        b = getattr(self, 'lin_blend', 0.0)
        if b > 0:
            lin = (np.mean((E_s - E_s_pred) ** 2) / max(np.mean(E_s ** 2), 1e-10)
                   + np.mean((E_l - E_l_pred) ** 2) / max(np.mean(E_l ** 2), 1e-10))
            rel = (1 - b) * rel + b * lin
        return rel + reg + spacing_reg

    # ---------------- adaptive tau insertion ----------------
    @staticmethod
    def _log_r2(y_true, y_pred):
        ok = (y_true > 0) & (y_pred > 0)
        if ok.sum() < 5:
            return float('nan')
        return r2_score(np.log10(y_true[ok]), np.log10(y_pred[ok]))

    def _refit_with_tau(self, omega, E_s, E_l, tau_init, e_init, E0_init):
        n = len(tau_init)
        E_s_scale = max(np.mean(E_s ** 2), 1e-10)
        E_l_scale = max(np.mean(E_l ** 2), 1e-10)
        x0 = np.concatenate([np.log10(tau_init), e_init, [E0_init]])
        log_f_range = (np.log10(omega.max() / (2 * np.pi))
                       - np.log10(omega.min() / (2 * np.pi)))
        tau_margin = max(2.0, log_f_range * 0.15)
        tau_lo = np.log10(omega.min() / (2 * np.pi)) - tau_margin
        tau_hi = np.log10(omega.max() / (2 * np.pi)) + tau_margin
        bounds = ([(tau_lo, tau_hi)] * n) + ([(0, 1)] * n) + [(1.0, None)]
        res = minimize(self._objective_full, x0,
                       args=(omega, E_s, E_l, n, E_s_scale, E_l_scale),
                       bounds=bounds, method='L-BFGS-B',
                       options={'maxiter': 5000, 'ftol': 1e-15})
        log_tau = res.x[:n]
        g = res.x[n:2 * n]
        E0 = res.x[2 * n]
        tau = 10 ** log_tau
        order = np.argsort(tau)
        tau, g = tau[order], g[order]
        if np.sum(g) >= 1.0:
            g = g * 0.99 / np.sum(g)
        return tau, g, E0

    def fit(self, master_curve, checkpoint=None, rolling_window=20):
        # Phase 1: parent (linear-objective) fit for a known-good start.
        base_fitter = PronyFitter(
            E_infty=self.E_infty, lambda_reg=self.lambda_reg,
            lambda_spacing=self.lambda_spacing, n_terms=self.n_terms,
            auto_select_criterion=self.auto_select_criterion,
            optimize_tau=self.optimize_tau, max_n_terms=self.max_n_terms)
        result = base_fitter.fit(master_curve, checkpoint=checkpoint,
                                 rolling_window=rolling_window)
        self._df_filtered = base_fitter._df_filtered
        df = self._df_filtered
        omega = df['omega'].values
        E_s = df['Storage'].values
        E_l = df['Loss'].values

        tau, g, E0 = result.tau, result.e, result.E_0
        S_pred = self.prony_storage(omega, g, tau, E0)
        L_pred = self.prony_loss(omega, g, tau, E0)
        best_score = 0.5 * (self._log_r2(E_s, S_pred) + self._log_r2(E_l, L_pred))

        # Phase 2: relative-error refinement warm-started from phase 1,
        # accepted only if it improves the log-space fit.
        tau_r, g_r, E0_r = self._refit_with_tau(omega, E_s, E_l, tau, g, E0)
        S_r = self.prony_storage(omega, g_r, tau_r, E0_r)
        L_r = self.prony_loss(omega, g_r, tau_r, E0_r)
        score_r = 0.5 * (self._log_r2(E_s, S_r) + self._log_r2(E_l, L_r))
        if np.isfinite(score_r) and score_r > best_score:
            tau, g, E0 = tau_r, g_r, E0_r
            S_pred, L_pred = S_r, L_r
            best_score = score_r
            logger.info(f"v2 Prony: relative-error refinement accepted "
                        f"(log-R2 {best_score:.4f})")

        for it in range(self.max_extra_terms):
            # largest remaining log residual (mean of channels)
            rS = np.abs(np.log10(np.maximum(S_pred, 1e-12)) - np.log10(E_s))
            rL = np.abs(np.log10(np.maximum(L_pred, 1e-12)) - np.log10(E_l))
            r = 0.5 * (rS + rL)
            k = int(np.argmax(r))
            new_tau = 1.0 / omega[k]
            tau_try = np.append(tau, new_tau)
            g_try = np.append(g, 0.01)
            order = np.argsort(tau_try)
            tau_try, g_try = tau_try[order], g_try[order]
            tau_new, g_new, E0_new = self._refit_with_tau(
                omega, E_s, E_l, tau_try, g_try, E0)
            S_new = self.prony_storage(omega, g_new, tau_new, E0_new)
            L_new = self.prony_loss(omega, g_new, tau_new, E0_new)
            score = 0.5 * (self._log_r2(E_s, S_new) + self._log_r2(E_l, L_new))
            if score > best_score + self.insert_tol:
                tau, g, E0 = tau_new, g_new, E0_new
                S_pred, L_pred = S_new, L_new
                best_score = score
                logger.info(f"v2 Prony: inserted tau={new_tau:.3e}s "
                            f"(n={len(tau)}), log-R2={score:.4f}")
            else:
                break

        res = PronyResult(
            tau=tau, e=g, E_0=E0,
            r2_storage=r2_score(E_s, S_pred),
            r2_loss=r2_score(E_l, L_pred),
            n_terms=len(tau),
            model_selection_scores=result.model_selection_scores,
        )
        # extra diagnostics
        res.r2_storage_log = self._log_r2(E_s, S_pred)
        res.r2_loss_log = self._log_r2(E_l, L_pred)
        self._result = res
        return res
