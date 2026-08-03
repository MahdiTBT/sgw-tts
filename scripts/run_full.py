"""Reproduce every number in the manuscript: 8-method benchmark.

Usage (from the package root or anywhere):
    python scripts/run_full.py real            # real DGEBA data, all methods
    python scripts/run_full.py noise           # noise sweep (paper: 5 seeds)
    python scripts/run_full.py noise --seeds 2 # quicker, fewer replicates

Outputs CSV/NPY files to <package root>/results/.
Expect roughly 6 min for `real` and 1-3 h for `noise` (GP-MAP, CDF and
SGW-TTS dominate the noise-sweep cost).
"""
import argparse, logging, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
logging.disable(logging.INFO)

from new_method import GlobalMasterCurve, DMADataReader
from new_method.comparison_methods import (CFSMethod, MinArcLengthMethod,
                                           PyviscoMethod, MNATMethod,
                                           MastercurvesMethod)
from new_method.kramers_kronig_method import KramersKronigMethod
from new_method.cdf_method import CDFMethod
from new_method.temperature_models import TemperatureModels
from new_method.utils import compute_kk_score, generate_synthetic_dma
from sgw_v3 import GlobalMasterCurveV3

RESULTS = ROOT / 'results'
RESULTS.mkdir(exist_ok=True)
DATA_DIR = ROOT / 'new_method' / 'Data'
SYNTH_TREF = 100.0

METHODS = [
    ('SGW-TTS', lambda: GlobalMasterCurveV3()),
    ('pyvisco', lambda: PyviscoMethod(modulus='Storage')),
    ('GP-MAP', lambda: MastercurvesMethod()),
    ('CFS', lambda: CFSMethod(modulus='Storage')),
    ('MAL', lambda: MinArcLengthMethod(modulus='Both')),
    ('MNAT', lambda: MNATMethod(modulus='Storage')),
    ('KK', lambda: KramersKronigMethod()),
    ('CDF', lambda: CDFMethod(family='logistic', joint=True)),
]
FKEY = {'SGW-TTS': 'SGWTTS', 'GP-MAP': 'GPMAP'}


def make_synth(noise_pct, seed):
    temps = np.arange(60.0, 141.0, 5.0)
    return generate_synthetic_dma(
        temps, T_ref=SYNTH_TREF, C1=10.0, C2=100.0,
        noise_pct=noise_pct, seed=seed), temps


def s_jumps(mc, col):
    order = np.argsort(mc['f_reduced'].values)
    dy = np.diff(mc[col].values[order])
    thr = 3 * np.std(dy)
    return int(np.sum(np.abs(dy) > thr)) if thr > 0 else 0


def roughness(mc, col):
    order = np.argsort(mc['f_reduced'].values)
    return float(np.std(np.diff(mc[col].values[order])))


def arr_subtg(temps, shifts, lo=0.0, hi=65.0):
    m = (temps >= lo) & (temps <= hi)
    tm = TemperatureModels(temps[m], shifts[m], T_ref=float(np.mean(temps[m])))
    Ea, r2 = tm.fit_arrhenius()
    return Ea / 1000.0, r2


def run_real():
    reader = DMADataReader()
    data = reader.read(str(DATA_DIR))
    temps = np.array(sorted(data.keys()))
    helper = GlobalMasterCurveV3()
    pooled = helper._pooled_arrays(data, temps)
    logw0, Ep, Epp, iso_idx = pooled

    def cr_score(shifts):
        logw = logw0 + np.asarray(shifts)[iso_idx]
        tau = helper._tau_grid(logw)
        E_inf, beta, _, _ = helper._solve_spectrum(logw, Ep, Epp, tau)
        keep = beta > 1e-12
        Kp, Kpp = helper._design(logw, tau[keep])
        Ep_h = E_inf + Kp @ beta[keep]
        Epp_h = Kpp @ beta[keep]
        def lr2(y, p):
            ok = (y > 0) & (p > 0)
            s = np.log10(y[ok]) - np.log10(p[ok])
            d = np.log10(y[ok]) - np.mean(np.log10(y[ok]))
            return 1 - np.sum(s ** 2) / np.sum(d ** 2)
        return lr2(Ep, Ep_h), lr2(Epp, Epp_h)

    rows = []
    for name, factory in METHODS:
        t0 = time.time()
        try:
            m = factory()
            r = m.build(data, T_ref=55.0)
            rt = time.time() - t0
            sh = np.asarray(r.log_shift_factors)
            mc = r.master_curve
            Ea, ar2 = arr_subtg(temps, sh)
            crS, crL = cr_score(sh)
            rows.append({
                'Method': name,
                'Shift_min': round(sh.min(), 2),
                'Shift_max': round(sh.max(), 2),
                'Span': round(sh.max() - sh.min(), 2),
                'S_jumps': s_jumps(mc, 'Storage'),
                'L_jumps': s_jumps(mc, 'Loss'),
                'sigma_dS': round(roughness(mc, 'Storage'), 5),
                'sigma_dL': round(roughness(mc, 'Loss'), 5),
                'KK_score': round(compute_kk_score(mc), 2),
                'CR_S': round(crS, 4), 'CR_L': round(crL, 4),
                'CR_mean': round(0.5 * (crS + crL), 4),
                'Ea_kJmol': round(Ea, 1), 'Arr_R2': round(ar2, 3),
                'Runtime_s': round(rt, 2),
            })
            np.save(RESULTS / f'shifts_{FKEY.get(name, name)}.npy', sh)
            if name == 'SGW-TTS':
                mc.to_csv(RESULTS / 'master_SGW.csv', index=False)
                s = m.spectrum_
                pd.DataFrame({'tau_s': s['tau'], 'g_i': s['g']}).to_csv(
                    RESULTS / 'spectrum_2perdec.csv', index=False)
                (RESULTS / 'spectrum_meta.txt').write_text(
                    f"E0={s['E0']:.2f} Einf={s['E_inf']:.2f} "
                    f"n={s['n_modes']} "
                    f"logR2S={m.spec_info_['r2_log_storage_model']:.4f} "
                    f"logR2L={m.spec_info_['r2_log_loss_model']:.4f}\n")
                # coarse 1-mode-per-decade comb: the 28-term FEM card
                # (Table 6 of the paper; read by scripts/gen_tables.py)
                m1 = GlobalMasterCurveV3(modes_per_decade=1.0)
                m1.build(data, T_ref=55.0)
                s1 = m1.spectrum_
                pd.DataFrame({'tau_s': s1['tau'],
                              'g_i': s1['g']}).to_csv(
                    RESULTS / 'spectrum_1perdec.csv', index=False)
                (RESULTS / 'spectrum1_meta.txt').write_text(
                    f"E0={s1['E0']:.2f} Einf={s1['E_inf']:.2f} "
                    f"n={s1['n_modes']} "
                    f"logR2S={m1.spec_info_['r2_log_storage_model']:.4f} "
                    f"logR2L={m1.spec_info_['r2_log_loss_model']:.4f}\n")
            print(f'[real] {name}: done ({rt:.1f} s)', flush=True)
        except Exception as e:
            print(f'[real] {name} FAILED: {e}', flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / 'real_all8.csv', index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def run_noise(seeds):
    levels = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
    recs = []
    for lv in levels:
        for sd in seeds:
            (data, truth), temps = make_synth(lv, sd)
            ref_idx = int(np.where(temps == SYNTH_TREF)[0][0])
            for name, factory in METHODS:
                t0 = time.time()
                try:
                    r = factory().build(data, T_ref=SYNTH_TREF)
                    err = np.delete(
                        np.asarray(r.log_shift_factors) - truth, ref_idx)
                    mae = float(np.mean(np.abs(err)))
                    rmse = float(np.sqrt(np.mean(err ** 2)))
                except Exception as e:
                    print(f'[noise] {name} {lv} {sd} FAILED: {e}', flush=True)
                    mae, rmse = np.nan, np.nan
                recs.append({'noise_pct': lv, 'seed': sd, 'method': name,
                             'MAE': mae, 'RMSE': rmse,
                             'runtime_s': time.time() - t0})
                print(f'[noise] lv={lv} sd={sd} {name}: MAE={mae:.4f} '
                      f'({time.time()-t0:.0f} s)', flush=True)
                pd.DataFrame(recs).to_csv(
                    RESULTS / 'noise_all8_raw.csv', index=False)
    df = pd.DataFrame(recs)
    mean = df.groupby(['noise_pct', 'method'])['MAE'].mean().unstack()
    std = df.groupby(['noise_pct', 'method'])['MAE'].std(ddof=1).unstack()
    mean.to_csv(RESULTS / 'noise_all8_mean.csv')
    std.to_csv(RESULTS / 'noise_all8_std.csv')
    print(mean.to_string())


PAPER_SEEDS = [42, 7, 101, 202, 303]   # the five realisations of the paper

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['real', 'noise'])
    ap.add_argument('--seeds', type=int, default=5)
    a = ap.parse_args()
    if a.what == 'real':
        run_real()
    else:
        seeds = (PAPER_SEEDS[:a.seeds] if a.seeds <= len(PAPER_SEEDS)
                 else PAPER_SEEDS + list(range(1000, 1000 + a.seeds - 5)))
        run_noise(seeds)
