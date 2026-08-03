"""Generate the publication figures (Figures 8-16 of the manuscript).

Run from anywhere:  python scripts/gen_figs.py [real|noise|all]
Outputs PNG files to <package root>/figures/.

Figure map (manuscript numbering):
  Figure_8   raw DMA isotherms (storage / loss)
  Figure_9   recovered shift factors, all 8 methods
  Figure_10  assembled master curves, all 8 methods (stacked, cold-end inset)
  Figure_11  causal-representability score
  Figure_12  smoothness metrics (jump counts, absolute roughness)
  Figure_13  Arrhenius fits per method
  Figure_14  MAE bar chart at 1.5 % noise (mean +/- std over 5 seeds)
  Figure_15  MAE versus noise amplitude, broken y-axis (5-seed mean +/- std)
  Figure_16  spectrum-consistent fit of the SGW-TTS master curve

Style contract (Elsevier artwork guidelines):
* every figure is authored at its final printed width and included at
  that width, so nothing is rescaled: full-width figures 155 mm (the
  preprint text width; 190 mm double-column production width prints
  fonts larger, never smaller), single-panel figures 140 mm (1.5 column);
* one lettering size (8.5 pt) for every text element -- above the 7 pt
  Elsevier minimum at finished size (6 pt for sub/superscripts);
* serif fonts from the Times family (Elsevier-preferred);
* PNG export at 600 dpi (above the 500 dpi combination-artwork minimum);
* every legend framed with an opaque white background; annotations carry
  opaque white boxes; markers have a thin white edge for separability.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import logging
logging.disable(logging.INFO)
from new_method import DMADataReader
from new_method.temperature_models import TemperatureModels
from sgw_v3 import GlobalMasterCurveV3

RESULTS = ROOT / 'results'
FIGS = ROOT / 'figures'
FIGS.mkdir(exist_ok=True)
DATA_DIR = ROOT / 'new_method' / 'Data'

# --- Elsevier sizing -------------------------------------------------------
FS = 8.5                 # lettering size [pt] at finished print size
W_FULL = 6.10            # in = 155 mm, full text width of the manuscript
W_15 = 5.51              # in = 140 mm, Elsevier 1.5-column width
DPI = 600                # > 500 dpi combination-artwork minimum
# ---------------------------------------------------------------------------

plt.rc('font', family='serif',
       serif=['Times New Roman', 'Liberation Serif', 'DejaVu Serif'])
plt.rcParams.update({
    'font.size': FS, 'axes.labelsize': FS, 'axes.titlesize': FS,
    'xtick.labelsize': FS, 'ytick.labelsize': FS, 'legend.fontsize': FS,
    'mathtext.fontset': 'cm', 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.minor.width': 0.45, 'ytick.minor.width': 0.45,
})
LEG = dict(frameon=True, fancybox=False, framealpha=1.0,
           edgecolor='0.35', facecolor='white', borderpad=0.4,
           handletextpad=0.45, columnspacing=0.9, labelspacing=0.35,
           handlelength=1.6)
BOX = dict(boxstyle='round,pad=0.28', facecolor='white', edgecolor='0.35',
           linewidth=0.5)

ORDER = ['SGW-TTS', 'pyvisco', 'GP-MAP', 'CFS', 'MAL', 'MNAT', 'KK', 'CDF']
COL = {'SGW-TTS': '#2a78d6', 'pyvisco': '#eb6834', 'GP-MAP': '#1baf7a',
       'CFS': '#eda100', 'MAL': '#e87ba4', 'MNAT': '#008300',
       'KK': '#4a3aa7', 'CDF': '#6e6d68'}
MK = {'SGW-TTS': 'o', 'pyvisco': 's', 'GP-MAP': '^', 'CFS': 'D',
      'MAL': 'v', 'MNAT': 'P', 'KK': 'X', 'CDF': '*'}
FKEY = {'SGW-TTS': 'SGWTTS', 'pyvisco': 'pyvisco', 'GP-MAP': 'GPMAP',
        'CFS': 'CFS', 'MAL': 'MAL', 'MNAT': 'MNAT', 'KK': 'KK', 'CDF': 'CDF'}
MEW = dict(markeredgecolor='white', markeredgewidth=0.4)

reader = DMADataReader()
data = reader.read(str(DATA_DIR))
temps = np.array(sorted(data.keys()))
helper = GlobalMasterCurveV3()
shifts = {m: np.load(RESULTS / f'shifts_{FKEY[m]}.npy') for m in ORDER}
real = pd.read_csv(RESULTS / 'real_all8.csv').set_index('Method')


def spine_off(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def save(name, tight_bbox=False):
    """Vector PDF (used by the manuscript) + 600 dpi PNG preview."""
    kw = dict(bbox_inches='tight') if tight_bbox else {}
    plt.savefig(FIGS / f'{name}.pdf', **kw)
    plt.savefig(FIGS / f'{name}.png', dpi=DPI, **kw)
    plt.close()


def panel_tag(ax, s):
    """Bold panel letter at a common position: at the top of the y-axis."""
    ax.text(0.0, 1.02, s, transform=ax.transAxes, fontsize=FS,
            fontweight='bold', va='bottom', ha='left')


def binned_master(m, n_bins=60):
    mc = helper._assemble_master_curve(data, temps, shifts[m])
    fr = mc['f_reduced'].values
    edges = np.linspace(fr.min(), fr.max() + 1e-9, n_bins + 1)
    idx = np.clip(np.digitize(fr, edges) - 1, 0, n_bins - 1)
    out = {}
    for col in ('f_reduced', 'Storage', 'Loss'):
        v = mc[col].values
        cnt = np.bincount(idx, minlength=n_bins)
        s = np.bincount(idx, weights=v, minlength=n_bins)
        ok = cnt > 0
        out[col] = (s[ok] / cnt[ok])
    return out


def fig8():
    """Raw DMA isotherms, storage and loss, coloured by temperature."""
    cmap = plt.get_cmap('viridis')
    norm = plt.Normalize(temps.min(), temps.max())
    fig, axs = plt.subplots(1, 2, figsize=(W_FULL, 2.55),
                            gridspec_kw={'wspace': 0.30})
    for T in temps:
        df = data[T]
        c = cmap(norm(T))
        axs[0].plot(df['f'], df['Storage'], '-', lw=0.9, color=c)
        axs[1].plot(df['f'], df['Loss'], '-', lw=0.9, color=c)
    for ax, lab, tag in [(axs[0], r"$E'$ [MPa]", '(a)'),
                         (axs[1], r"$E''$ [MPa]", '(b)')]:
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel(r'$f$ [Hz]')
        ax.set_ylabel(lab)
        ax.grid(True, which='both', ls='--', lw=0.3, alpha=0.45)
        panel_tag(ax, tag)
        ax.text(0.10, 1.02,
                'Storage modulus' if tag == '(a)' else 'Loss modulus',
                transform=ax.transAxes, fontsize=FS, va='bottom', ha='left')
        spine_off(ax)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cbar = fig.colorbar(sm, ax=axs, pad=0.015, aspect=26)
    cbar.set_label(r'Temperature [$^{\circ}$C]')
    cbar.ax.tick_params(labelsize=FS)
    save('Figure_8', tight_bbox=True)


def fig9():
    fig, ax = plt.subplots(figsize=(W_15, 3.9))
    for m in ORDER:
        ax.plot(temps, shifts[m], marker=MK[m], ms=4, lw=1.1,
                color=COL[m], label=m, alpha=0.95,
                zorder=6 if m == 'SGW-TTS' else 3, **MEW)
    ax.axvline(55, color='0.45', ls='--', lw=0.7)
    ax.axhline(0, color='0.45', ls=':', lw=0.6)
    ax.text(56.5, -14.5, r'$T_\mathrm{ref}$', fontsize=FS, color='0.25',
            bbox=BOX)
    ax.set_xlabel(r'Temperature [$^{\circ}$C]')
    ax.set_ylabel(r'$\log_{10}(a_T)$')
    ax.set_ylim(-17, 18)
    ax.grid(True, ls='--', lw=0.3, alpha=0.45)
    ax.legend(ncol=2, loc='upper right', **LEG)
    spine_off(ax)
    plt.tight_layout()
    save('Figure_9')


def fig10():
    """Stacked full-width master-curve panels on true log axes."""
    binned = {m: binned_master(m) for m in ORDER}
    fig, axs = plt.subplots(2, 1, figsize=(W_FULL, 6.1), sharex=True)
    for m in ORDER:
        b = binned[m]
        axs[0].plot(10 ** b['f_reduced'], 10 ** b['Storage'], MK[m], ms=3.8,
                    color=COL[m], label=m, alpha=0.85, **MEW)
        axs[1].plot(10 ** b['f_reduced'], 10 ** b['Loss'], MK[m], ms=3.8,
                    color=COL[m], label=m, alpha=0.85, **MEW)
    for ax, lab, tag in [(axs[0], r"$E'$ [MPa]", '(a)'),
                         (axs[1], r"$E''$ [MPa]", '(b)')]:
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xticks([1e-15, 1e-10, 1e-5, 1e0, 1e5, 1e10, 1e15])
        ax.xaxis.set_minor_locator(
            mticker.LogLocator(base=10.0, subs=(1.0,), numticks=100))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_ylabel(lab)
        ax.grid(True, which='major', axis='both', ls='--', lw=0.3,
                alpha=0.45)
        ax.grid(True, which='minor', axis='x', ls=':', lw=0.25, alpha=0.3)
        panel_tag(ax, tag)
        ax.text(0.045, 1.02,
                'Storage master curve' if tag == '(a)' else
                'Loss master curve',
                transform=ax.transAxes, fontsize=FS, va='bottom', ha='left')
        spine_off(ax)
    axs[0].xaxis.set_tick_params(labelbottom=True)
    axs[0].set_xlabel(r'$f\, a_T$ [Hz]')
    axs[1].set_xlabel(r'$f\, a_T$ [Hz]')
    h, lb = axs[1].get_legend_handles_labels()
    fig.subplots_adjust(left=0.095, right=0.99, top=0.955, bottom=0.150,
                        hspace=0.30)
    leg = fig.legend(h, lb, loc='lower center', ncol=4,
                     bbox_to_anchor=(0.542, 0.005), **LEG)
    leg.set_zorder(12)
    save('Figure_10')


def fig11():
    cr = real['CR_mean'].reindex(ORDER).sort_values()
    fig, ax = plt.subplots(figsize=(W_15, 3.3))
    y = np.arange(len(cr))
    for yi, (m, v) in zip(y, cr.items()):
        hero = m == 'SGW-TTS'
        ax.plot([0.92, v], [yi, yi], color=COL[m], lw=1.1, alpha=0.55,
                zorder=2)
        ax.plot(v, yi, MK[m], ms=7 if hero else 5.5, color=COL[m], zorder=5,
                **MEW)
        ax.text(v - 0.0035, yi, f'{v:.3f}', fontsize=FS, ha='right',
                va='center', bbox=BOX, zorder=6)
    ax.set_yticks(y)
    ax.set_yticklabels(cr.index)
    ax.set_xlim(0.92, 1.006)
    ax.set_ylim(-0.7, len(cr) - 0.3)
    ax.axvline(1.0, color='0.35', lw=0.6, ls=':')
    ax.set_xlabel(r'Causal-representability score $\mathrm{CR}$')
    ax.grid(True, axis='x', ls='--', lw=0.3, alpha=0.45)
    spine_off(ax)
    plt.tight_layout()
    save('Figure_11')


def fig12():
    fig, axs = plt.subplots(1, 2, figsize=(W_FULL, 2.7))
    df = real.reindex(ORDER)
    x = np.arange(len(ORDER))
    w = 0.38
    axs[0].bar(x - w / 2, df['S_jumps'], w, color='#2a78d6',
               edgecolor='white', linewidth=0.6,
               label=r'$S_\mathrm{jumps}$')
    axs[0].bar(x + w / 2, df['L_jumps'], w, color='#eb6834',
               edgecolor='white', linewidth=0.6,
               label=r'$L_\mathrm{jumps}$')
    axs[0].set_ylabel('Discontinuity count')
    axs[0].set_ylim(0, max(df['S_jumps'].max(), df['L_jumps'].max()) * 1.42)
    leg0 = axs[0].legend(loc='upper right', **LEG)
    leg0.set_zorder(12)
    axs[1].bar(x, df['sigma_dS'], 0.55,
               color=[COL[m] for m in ORDER], edgecolor='white',
               linewidth=0.6)
    axs[1].set_ylabel(r"$\sigma(\Delta \log E')$")
    for ax, tag in [(axs[0], '(a)'), (axs[1], '(b)')]:
        panel_tag(ax, tag)
        ax.text(0.09, 1.02,
                'Discontinuity counts' if tag == '(a)' else
                'Pooled-trace roughness',
                transform=ax.transAxes, fontsize=FS, va='bottom', ha='left')
        ax.set_xticks(x)
        ax.set_xticklabels(ORDER, rotation=32, ha='right')
        ax.grid(True, axis='y', ls='--', lw=0.3, alpha=0.45)
        spine_off(ax)
    plt.tight_layout()
    save('Figure_12')


def fig13():
    """Per-method Arrhenius fits, 4 x 2 grid, full axes on every panel."""
    fig, axs = plt.subplots(4, 2, figsize=(W_FULL, 8.0))
    tags = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)', '(g)', '(h)']
    for ax, m, tg in zip(axs.ravel(), ORDER, tags):
        sh = shifts[m]
        ax.axvspan(70, 77, color='#e8e8e4', alpha=0.85, zorder=0)
        ax.plot(temps, sh, 'o', ms=3.6, color=COL[m], **MEW)
        mask = (temps >= 0) & (temps <= 65)
        tm = TemperatureModels(temps[mask], sh[mask],
                               T_ref=float(np.mean(temps[mask])))
        Ea, r2 = tm.fit_arrhenius()
        TK = temps[mask] + 273.15
        Tref_K = float(np.mean(temps[mask])) + 273.15
        xx = 1 / TK - 1 / Tref_K
        yhat = (Ea / 8.314) * xx / np.log(10) + np.mean(sh[mask]) \
            - np.mean((Ea / 8.314) * xx / np.log(10))
        ax.plot(temps[mask], yhat, 'r--', lw=1.0, zorder=4)
        panel_tag(ax, f'{tg} {m}')
        ax.text(0.96, 0.92,
                f'$E_a={Ea/1000:.0f}$ kJ/mol\n$R^2={r2:.3f}$',
                transform=ax.transAxes, fontsize=FS, ha='right', va='top',
                bbox=BOX, zorder=6)
        ax.set_xlim(-6, 111)
        ax.set_ylim(-18, 19)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks([-10, 0, 10])
        ax.set_xlabel(r'$T$ [$^{\circ}$C]')
        ax.set_ylabel(r'$\log_{10}(a_T)$')
        ax.grid(True, ls='--', lw=0.3, alpha=0.4)
        spine_off(ax)
    plt.tight_layout()
    save('Figure_13')


def fig14():
    mean = pd.read_csv(RESULTS / 'noise_all8_mean.csv', index_col=0)
    std = pd.read_csv(RESULTS / 'noise_all8_std.csv', index_col=0)
    row = mean.loc[1.5].reindex(ORDER)
    err = std.loc[1.5].reindex(ORDER)
    fig, ax = plt.subplots(figsize=(W_15, 3.3))
    x = np.arange(len(ORDER))
    err_lo = np.minimum(err.values, row.values * 0.98)  # keep log-scale valid
    ax.bar(x, row.values, 0.55, color=[COL[m] for m in ORDER],
           edgecolor='white', linewidth=0.6, zorder=3,
           yerr=np.vstack([err_lo, err.values]), capsize=2.5,
           error_kw=dict(ecolor='0.25', lw=0.8, zorder=4))
    ax.set_axisbelow(True)
    for xi, v, e in zip(x, row.values, err.values):
        lab = f'{v:.3f}' if v < 1 else f'{v:.3g}'   # 3 decimals max
        ax.text(xi, (v + e) * 1.6, lab, ha='center', fontsize=FS,
                bbox=BOX, zorder=6)
    ax.set_yscale('log')
    ax.set_ylim(top=row.max() * 30)
    ax.set_xticks(x)
    ax.set_xticklabels(ORDER, rotation=32, ha='right')
    ax.set_ylabel('Shift-factor MAE [decades]')
    ax.grid(True, axis='y', which='both', ls='--', lw=0.3, alpha=0.45)
    spine_off(ax)
    plt.tight_layout()
    save('Figure_14')


def fig15():
    """MAE versus noise amplitude on a single log axis (5-seed mean +/- std),
    including the diverged pyvisco mean at 1.5 %."""
    mean = pd.read_csv(RESULTS / 'noise_all8_mean.csv', index_col=0)
    std = pd.read_csv(RESULTS / 'noise_all8_std.csv', index_col=0)
    fig, ax = plt.subplots(figsize=(W_FULL, 5.0))
    ax.axvspan(0.25, 1.5, color='#e8e8e4', alpha=0.6, zorder=0)
    for m in ORDER:
        err_lo = np.minimum(std[m].values, mean[m].values * 0.75)
        ax.errorbar(mean.index, mean[m],
                    yerr=np.vstack([err_lo, std[m].values]),
                    marker=MK[m], ms=4.5,
                    lw=2.0 if m == 'SGW-TTS' else 1.2, color=COL[m],
                    label=m, zorder=6 if m == 'SGW-TTS' else 3,
                    alpha=0.95, capsize=2.0, elinewidth=0.8, **MEW)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_ylim(3e-4, 1.0e4)
    ax.set_xticks([0.25, 0.5, 1, 1.5, 2, 3, 5])
    ax.set_xticklabels(['0.25', '0.5', '1', '1.5', '2', '3', '5'])
    ax.set_xlabel(r'Noise amplitude $\sigma$ [%]')
    ax.set_ylabel('Shift-factor MAE [decades]')
    ax.grid(True, which='both', ls='--', lw=0.3, alpha=0.45)
    leg = ax.legend(ncol=2, loc='upper right', **LEG)
    leg.set_zorder(12)
    spine_off(ax)
    plt.tight_layout()
    save('Figure_15')


def fig16():
    spec = pd.read_csv(RESULTS / 'spectrum_2perdec.csv')
    meta = open(RESULTS / 'spectrum_meta.txt').read().split()
    E0 = float(meta[0].split('=')[1])
    Einf = float(meta[1].split('=')[1])
    tau = spec['tau_s'].values
    beta = spec['g_i'].values * E0
    b = binned_master('SGW-TTS', n_bins=400)
    fr = np.asarray(b['f_reduced'])
    grid = np.linspace(fr.min(), fr.max(), 400)
    logw = np.log10(2 * np.pi) + grid
    Kp, Kpp = helper._design(logw, tau)
    Sm = Einf + Kp @ beta
    Lm = Kpp @ beta

    def arc_idx(ylog, k=52, aspect=0.74):
        """Point indices ~uniform in on-page arc length (log-log plane),
        so flat plateaus and steep transitions get the same visual
        marker density and the model line stays visible between dots."""
        xn = (fr - fr.min()) / np.ptp(fr)
        yn = (ylog - ylog.min()) / np.ptp(ylog) * aspect
        s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xn),
                                                      np.diff(yn)))])
        t = np.linspace(0.0, s[-1], k)
        return np.unique(np.searchsorted(s, t).clip(0, len(fr) - 1))

    iS = arc_idx(np.asarray(b['Storage']))
    iL = arc_idx(np.asarray(b['Loss']))
    fig, axs = plt.subplots(1, 2, figsize=(W_FULL, 2.95))
    axs[0].plot(10 ** grid, Sm, 'k-', lw=1.5, zorder=3,
                label='causal spectrum model')
    axs[0].plot(10 ** fr[iS], 10 ** np.asarray(b['Storage'])[iS], 'o',
                ms=3.6, color='#2a78d6', alpha=0.9, zorder=5,
                label='master curve (binned)', **MEW)
    axs[1].plot(10 ** grid, Lm, 'k-', lw=1.5, zorder=3,
                label='causal spectrum model')
    axs[1].plot(10 ** fr[iL], 10 ** np.asarray(b['Loss'])[iL], 'o',
                ms=3.6, color='#2a78d6', alpha=0.9, zorder=5,
                label='master curve (binned)', **MEW)
    axs[0].text(0.97, 0.06, r'$R^2_{\log} = 0.999$',
                transform=axs[0].transAxes, fontsize=FS, ha='right',
                va='bottom', bbox=BOX, zorder=6)
    axs[1].text(0.97, 0.06, r'$R^2_{\log} = 0.994$',
                transform=axs[1].transAxes, fontsize=FS, ha='right',
                va='bottom', bbox=BOX, zorder=6)
    for ax, lab, tag in [(axs[0], r"$E'$ [MPa]", '(a)'),
                         (axs[1], r"$E''$ [MPa]", '(b)')]:
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xticks([1e-12, 1e-8, 1e-4, 1e0, 1e4, 1e8, 1e12])
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_xlabel(r'$f\, a_T$ [Hz]')
        ax.set_ylabel(lab)
        ax.grid(True, which='major', ls='--', lw=0.3, alpha=0.45)
        panel_tag(ax, tag)
        spine_off(ax)
    h, lb = axs[0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.08, right=0.99, top=0.895, bottom=0.285,
                        wspace=0.30)
    leg = fig.legend(h, lb, loc='lower center', ncol=2,
                     bbox_to_anchor=(0.535, 0.012), **LEG)
    leg.set_zorder(12)
    save('Figure_16')


ALL = {'8': fig8, '9': fig9, '10': fig10, '11': fig11, '12': fig12,
       '13': fig13, '14': fig14, '15': fig15, '16': fig16}
REAL = ('8', '9', '10', '11', '12', '13', '16')
NOISE = ('14', '15')

if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    keys = (REAL if which == 'real'
            else NOISE if which == 'noise' else list(ALL))
    for k in keys:
        ALL[k]()
        print(f'Figure_{k}.png written', flush=True)
