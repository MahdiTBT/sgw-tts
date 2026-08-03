"""Emit the LaTeX bodies of Tables 3-6 from the results CSVs."""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
ORDER = ['SGW-TTS', 'pyvisco', 'GP-MAP', 'CFS', 'MAL', 'MNAT', 'KK', 'CDF']

real = pd.read_csv(RESULTS / 'real_all8.csv').set_index('Method').reindex(ORDER)

print('% ---- Table 3 body ----')
for m, r in real.iterrows():
    print(f"{m:8s} & ${r.Span:.2f}$ & {int(r.S_jumps)} & {int(r.L_jumps)} & "
          f"${r.sigma_dS:.4f}$ & ${r.KK_score:.1f}$ & ${r.CR_mean:.4f}$ & "
          f"${r.Runtime_s:.2f}$ \\\\")

print('% ---- Table 4 body ----')
for m, r in real.iterrows():
    print(f"{m:8s} & ${r.Ea_kJmol:.1f}$ & ${r.Arr_R2:.3f}$ \\\\")

raw = pd.read_csv(RESULTS / 'noise_all8_raw.csv')
g15 = raw[raw['noise_pct'] == 1.5].groupby('method').agg(
    MAE=('MAE', 'mean'), MAEs=('MAE', 'std'),
    RMSE=('RMSE', 'mean'), RT=('runtime_s', 'mean'))
order5 = g15.sort_values('MAE').index
print('% ---- Table 5 body (sigma = 1.5 %, mean +/- std over 5 seeds) ----')
for m in order5:
    r = g15.loc[m]
    print(f"{m:8s} & ${r.MAE:.4f} \\pm {r.MAEs:.4f}$ & ${r.RMSE:.4f}$ & "
          f"${r.RT:.2f}$ \\\\")

spec = pd.read_csv(RESULTS / 'spectrum_1perdec.csv') \
    if (RESULTS / 'spectrum_1perdec.csv').exists() \
    else pd.read_csv(RESULTS / 'spectrum_2perdec.csv')
print(f'% ---- Table 6: {len(spec)} modes (tau_s, g_i) ----')
for i, r in spec.iterrows():
    print(f"{i+1:2d} & ${r.tau_s:.3e}$ & ${r.g_i:.3e}$ \\\\")
