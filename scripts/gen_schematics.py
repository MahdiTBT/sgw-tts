"""Generate the schematic figures (Figures 1-7 of the manuscript).

Run from anywhere:  python scripts/gen_schematics.py
Outputs PDF (vector, used by the manuscript) and PNG (600 dpi preview)
to <package root>/figures/.

Figure map (manuscript numbering):
  Figure_1  (a) CFS area construction, (b) pyvisco level sampling
  Figure_2  MAL arc length: (a) sub-optimal zig-zag, (b) optimal smooth path
  Figure_3  MNAT derivative matching: (a) isotherms, (b) derivatives
  Figure_4  GP-MAP posterior-band alignment
  Figure_5  KK shifting: (a) trial shift, (b) sub-optimal phase, (c) optimal
  Figure_6  CDF single-distribution construction
  Figure_7  SGW-TTS objective: (a) pair set, (b) flat, (c) steep, (d) weight

Style contract identical to gen_figs.py (Elsevier artwork guidelines):
155 mm full-width / 140 mm 1.5-column authoring size, one 8.5 pt
lettering size, Times-family serif, bold panel tags at the top of the
y-axis, vector PDF output.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / 'figures'
FIGS.mkdir(exist_ok=True)

FS = 8.5
W_FULL = 6.10            # in = 155 mm
W_15 = 5.51              # in = 140 mm
DPI = 600

plt.rc('font', family='serif',
       serif=['Times New Roman', 'Liberation Serif', 'DejaVu Serif'])
plt.rcParams.update({
    'font.size': FS, 'axes.labelsize': FS, 'axes.titlesize': FS,
    'xtick.labelsize': FS, 'ytick.labelsize': FS, 'legend.fontsize': FS,
    'mathtext.fontset': 'cm', 'axes.linewidth': 0.6,
})
LEG = dict(frameon=True, fancybox=False, framealpha=1.0,
           edgecolor='0.35', facecolor='white', borderpad=0.4,
           handletextpad=0.45, columnspacing=0.9, labelspacing=0.35,
           handlelength=1.7)
BOX = dict(boxstyle='round,pad=0.28', facecolor='white', edgecolor='0.35',
           linewidth=0.5)

BLUE, RED, GREEN, GREY = '#1f4e79', '#c0392b', '#1e8449', '0.45'
LBLUE = '#7fb2d9'

# master sigmoid in (log f, log E') space
YR, YG, K, C = 1.45, 3.55, 1.05, 0.0
DLT = 3.2                       # the true shift between T_k and T_{k+1}


def M(x):
    return YR + (YG - YR) / (1 + np.exp(-K * (np.asarray(x) - C)))


def Minv(y):
    return C - np.log((YG - YR) / (np.asarray(y) - YR) - 1) / K


def dM(x):
    e = np.exp(-K * (np.asarray(x) - C))
    return (YG - YR) * K * e / (1 + e) ** 2


def panel_tag(ax, s):
    ax.text(0.0, 1.02, s, transform=ax.transAxes, fontsize=FS,
            fontweight='bold', va='bottom', ha='left')


def bare(ax, xlabel=r'$\log f$', ylabel=r"$\log E'$"):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def save(fig, name):
    fig.savefig(FIGS / f'{name}.pdf')
    fig.savefig(FIGS / f'{name}.png', dpi=DPI)
    plt.close(fig)


XK = np.linspace(-2.0, 4.6, 240)          # T_k lab window
XK1 = np.linspace(-0.8, 4.4, 200)         # T_{k+1} lab window


def trio(ax, arrow=True, label_at=None):
    """Draw T_k, T_{k+1} and the correctly shifted T_{k+1}."""
    ax.plot(XK, M(XK), color=BLUE, lw=1.5, label=r'$T_k$', zorder=4)
    ax.plot(XK1, M(XK1 - DLT), color=RED, lw=1.5, label=r'$T_{k+1}$',
            zorder=4)
    ax.plot(XK1 - DLT, M(XK1 - DLT), '--', color=GREEN, lw=1.3,
            dashes=(4.5, 2.4), label=r'$T_{k+1}$ (shifted)', zorder=6)
    if arrow:
        yA = M(0.35)
        x_to, x_from = Minv(yA), Minv(yA) + DLT
        ax.annotate('', xy=(x_to, yA), xytext=(x_from, yA),
                    arrowprops=dict(arrowstyle='->', lw=0.9, color='0.3',
                                    shrinkA=0, shrinkB=1,
                                    connectionstyle='arc3,rad=-0.25'))
        # centred over the arrow's mid-point, inside the bow of the
        # sagging shaft (same treatment as Figure 1)
        ax.text((x_to + x_from) / 2, yA + 0.03, r'$\log a_T$',
                ha='center', va='bottom', fontsize=FS)


def fig1():
    fig, axs = plt.subplots(1, 2, figsize=(W_FULL, 3.1),
                            gridspec_kw={'wspace': 0.16})
    e_lo, e_hi = M(-2.0), M(1.2)
    ee = np.linspace(e_lo, e_hi, 120)
    xl, xr = Minv(ee), Minv(ee) + DLT
    for ax, mode, tg in [(axs[0], 'area', '(a)'), (axs[1], 'levels', '(b)')]:
        trio(ax, arrow=False)
        # shift arrow along the TOP edge of the band, corner dot to corner
        # dot, arching through the empty wedge between the band and T_k
        ax.annotate('', xy=(1.2, e_hi), xytext=(1.2 + DLT, e_hi),
                    arrowprops=dict(arrowstyle='->', lw=0.9, color='0.3',
                                    shrinkA=3, shrinkB=3,
                                    connectionstyle='arc3,rad=-0.15'))
        # label centred over the arrow's mid-point, in the bow of the
        # sagging shaft, clear of both the shaft and T_k above
        ax.text(2.8, e_hi + 0.03, r'$\log a_T$',
                ha='center', va='bottom', fontsize=FS, zorder=7)
        if mode == 'area':
            ax.fill(np.concatenate([xl, xr[::-1]]),
                    np.concatenate([ee, ee[::-1]]),
                    color=LBLUE, alpha=0.30, lw=0, zorder=1)
        else:
            for e in np.linspace(e_lo, e_hi, 11)[:-1]:
                ax.plot([Minv(e), Minv(e) + DLT], [e, e], color=LBLUE,
                        lw=0.6, alpha=0.85, zorder=1)
        for xx, yy in [(-2.0, e_lo), (1.2, e_hi),
                       (-2.0 + DLT, e_lo), (1.2 + DLT, e_hi)]:
            ax.plot(xx, yy, 'o', ms=2.6, color='0.15', zorder=5)
        ax.text(0.565, 0.30, 'Overlap\nwindow', transform=ax.transAxes,
                ha='center', color=BLUE, style='italic', fontsize=FS,
                bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='none',
                          alpha=1.0))
        bare(ax)
        panel_tag(ax, tg)
        ax.text(0.09, 1.02, 'Closed-form shifting (CFS)' if mode == 'area'
                else 'pyvisco power-law shifting', transform=ax.transAxes,
                fontsize=FS, va='bottom', ha='left')
        ax.set_xlim(-4.6, 5.1)
        ax.set_ylim(1.25, 3.85)
    h, lb = axs[0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.075, right=0.985, top=0.894, bottom=0.213,
                        wspace=0.16)
    leg = fig.legend(h, lb, loc='lower center', ncol=3,
                     bbox_to_anchor=(0.53, 0.005), **LEG)
    leg.set_zorder(12)
    save(fig, 'Figure_1')


def fig2():
    fig, axs = plt.subplots(1, 2, figsize=(W_FULL, 3.25),
                            gridspec_kw={'wspace': 0.14})
    xs_k = np.linspace(-2.0, 2.6, 20)
    xs_k1 = np.linspace(-0.8, 4.4, 20)
    for ax, good, tg in [(axs[0], False, '(a)'), (axs[1], True, '(b)')]:
        dlt = DLT if good else DLT - 1.1     # under-shifted in (a)
        ax.plot(xs_k, M(xs_k), '-o', color=BLUE, lw=1.4, ms=2.6,
                label=r'$T_k$', zorder=5)
        ax.plot(xs_k1, M(xs_k1 - DLT), '-o', color=RED, lw=1.4, ms=2.6,
                label=r'$T_{k+1}$', zorder=5)
        xg = xs_k1 - dlt
        yg = M(xs_k1 - DLT)
        ax.plot(xg, yg, '--', color=GREEN, lw=1.3, dashes=(5, 2.5),
                label=r'$T_{k+1}$ (shifted)', zorder=6)
        # assembled (pooled, sorted) path
        px = np.concatenate([xs_k, xg])
        py = np.concatenate([M(xs_k), yg])
        o = np.argsort(px)
        ax.plot(px[o], py[o], '-', color=LBLUE, lw=0.6, alpha=0.9,
                label='Assembled path', zorder=2)
        yA = M(0.0)
        x_to = Minv(yA) + (0 if good else 1.1)
        x_from = Minv(yA) + DLT
        ax.annotate('', xy=(x_to, yA), xytext=(x_from, yA),
                    arrowprops=dict(arrowstyle='->', lw=0.9, color='0.3',
                                    shrinkA=3, shrinkB=2,
                                    connectionstyle='arc3,rad=-0.28'))
        lab = r'$\log a_T^{*}$' if good else r'$\log a_T$'
        ax.text(x_to + (1.20 if good else 0.42), yA - 0.26, lab,
                ha='center', va='top', fontsize=FS)
        if good:
            # leader ends on the smooth joint where the green tail meets T_k
            ax.annotate('Smooth path\n(minimum arc)',
                        xy=(-1.55, M(-1.55) + 0.03), xytext=(-4.45, 2.42),
                        fontsize=FS, color='#2471a3', ha='left',
                        arrowprops=dict(arrowstyle='->', lw=0.8,
                                        color='#2471a3', shrinkB=2))
        else:
            # leader ends inside the zig-zag strands between blue and green
            ax.annotate('Zig-zag\n(long arc)',
                        xy=(0.75, 2.45), xytext=(-4.45, 2.85),
                        fontsize=FS, color='#2471a3', ha='left', zorder=7,
                        arrowprops=dict(arrowstyle='->', lw=0.8,
                                        color='#2471a3', shrinkB=2,
                                        zorder=7))
        bare(ax)
        panel_tag(ax, tg)
        ax.text(0.09, 1.02, 'Optimal shift' if good else 'Sub-optimal shift',
                transform=ax.transAxes, fontsize=FS, va='bottom', ha='left')
        ax.set_xlim(-4.6, 5.1)
        ax.set_ylim(1.25, 3.95)
    h, lb = axs[1].get_legend_handles_labels()
    fig.subplots_adjust(left=0.075, right=0.985, top=0.898, bottom=0.203,
                        wspace=0.14)
    leg = fig.legend(h, lb, loc='lower center', ncol=4,
                     bbox_to_anchor=(0.53, 0.006), **LEG)
    leg.set_zorder(12)
    save(fig, 'Figure_2')


def fig3():
    fig, axs = plt.subplots(2, 1, figsize=(W_15, 4.95))
    ax = axs[0]
    trio(ax)
    bare(ax)
    panel_tag(ax, '(a)')
    ax.text(0.048, 1.02, 'Adjacent isotherms', transform=ax.transAxes,
            fontsize=FS, va='bottom', ha='left')
    ax.set_xlim(-4.6, 5.1)
    ax.set_ylim(1.25, 3.9)
    # (b) derivatives
    ax = axs[1]
    xx = np.linspace(-4.6, 7.6, 400)
    ax.plot(xx, dM(xx), color=BLUE, lw=1.5, zorder=4)
    ax.plot(xx, dM(xx - DLT), color=RED, lw=1.5, zorder=4)
    ax.plot(xx, dM(xx), '--', color=GREEN, lw=1.2, dashes=(5, 2.5),
            zorder=5)
    ymax = dM(0)
    # common-range level lines between the two bells (right flank of T_k
    # bell to the T_{k+1} bell)
    for yy in np.linspace(0.10 * ymax, 0.90 * ymax, 9):
        d = np.arccosh(np.sqrt(ymax / yy)) * 2 / K
        ax.plot([C + d, C + DLT + d], [yy, yy], color=LBLUE, lw=0.55,
                alpha=0.85, zorder=1)
    for cx, col, lab, ha, dx in [(C, BLUE, r'$T_k$ peak', 'right', -0.32),
                                 (C + DLT, RED, r'$T_{k+1}$ peak',
                                  'left', 0.32)]:
        ax.plot([cx, cx], [0, ymax * 1.16], ':', color=col, lw=0.7,
                alpha=0.7)
        ax.text(cx + dx, ymax * 1.10, lab, color=col, ha=ha, va='bottom',
                fontsize=FS)
    ax.annotate('', xy=(C + 0.02, ymax * 1.30),
                xytext=(C + DLT - 0.02, ymax * 1.30),
                arrowprops=dict(arrowstyle='->', lw=0.9, color='0.3',
                                shrinkA=0, shrinkB=0,
                                connectionstyle='arc3,rad=-0.18'))
    ax.text(C + DLT / 2, ymax * 1.37, r'$\log a_T$', ha='center',
            fontsize=FS)
    ax.text(3.85, ymax * 0.42, 'Common\nrange', color='#2471a3',
            ha='center', style='italic', fontsize=FS,
            bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none',
                      alpha=1.0), zorder=6)
    bare(ax, ylabel=r"$\mathrm{d}(\log E')/\mathrm{d}(\log f)$")
    panel_tag(ax, '(b)')
    ax.text(0.048, 1.02, 'Analytical derivatives', transform=ax.transAxes,
            fontsize=FS, va='bottom', ha='left')
    ax.set_xlim(-4.6, 7.6)
    ax.set_ylim(0, ymax * 1.52)
    h, lb = axs[0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.085, right=0.985, top=0.93, bottom=0.133,
                        hspace=0.34)
    leg = fig.legend(h, lb, loc='lower center', ncol=3,
                     bbox_to_anchor=(0.535, 0.005), **LEG)
    leg.set_zorder(12)
    save(fig, 'Figure_3')


def fig4():
    fig, ax = plt.subplots(figsize=(W_15, 3.6))
    band = lambda x: 0.05 + 0.10 * (np.abs(x - x.mean()) /
                                    (x.max() - x.min()) * 2) ** 2
    xkp = np.concatenate([[XK[0] - 0.06], XK, [XK[-1] + 0.04]])
    xk1p = np.concatenate([[XK1[0] - 0.06], XK1, [XK1[-1] + 0.04]])
    ax.fill_between(xkp, M(xkp) - band(xkp), M(xkp) + band(xkp),
                    color=BLUE, alpha=0.16, lw=0)
    ax.fill_between(xk1p, M(xk1p - DLT) - band(xk1p),
                    M(xk1p - DLT) + band(xk1p),
                    color=RED, alpha=0.14, lw=0)
    ax.fill_between(xk1p - DLT, M(xk1p - DLT) - band(xk1p),
                    M(xk1p - DLT) + band(xk1p), color=GREEN, alpha=0.15,
                    lw=0)
    trio(ax, arrow=True)
    ax.annotate('GP bands\nalign here', xy=(-0.5, M(-0.5)),
                xytext=(-4.3, 2.95), fontsize=FS, color='#2471a3',
                ha='left',
                arrowprops=dict(arrowstyle='->', lw=0.8, color='#2471a3',
                                shrinkB=2))
    h, lb = ax.get_legend_handles_labels()
    h.append(plt.Rectangle((0, 0), 1, 1, fc=BLUE, alpha=0.16, ec='none'))
    lb.append(r'GP $\pm\sigma$ band')
    ax.legend(h, lb, loc='lower right', **LEG)
    bare(ax)
    ax.set_xlim(-4.6, 5.1)
    ax.set_ylim(1.2, 3.95)
    fig.tight_layout()
    save(fig, 'Figure_4')


def fig5():
    fig = plt.figure(figsize=(W_FULL, 5.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.42,
                          wspace=0.14)
    ax = fig.add_subplot(gs[0, :])
    trio(ax)
    bare(ax)
    panel_tag(ax, '(a)')
    ax.text(0.042, 1.02, 'Trial shift', transform=ax.transAxes,
            fontsize=FS, va='bottom', ha='left')
    ax.set_xlim(-4.6, 5.1)
    ax.set_ylim(1.25, 3.9)
    ha5, la5 = ax.get_legend_handles_labels()

    xx = np.linspace(-5, 5, 400)
    bell = lambda x, c, w, a: a * np.exp(-((x - c) / w) ** 2 / 2)
    for j, (good, tg) in enumerate([(False, '(b)'), (True, '(c)')]):
        ax = fig.add_subplot(gs[1, j])
        if good:
            ym = bell(xx, 0.0, 1.35, 1.0)
            yk = bell(xx, 0.05, 1.40, 0.965)
        else:
            ym = bell(xx, -0.8, 1.25, 1.0)
            yk = bell(xx, 0.55, 1.55, 0.72)
        ax.plot(xx, ym, color='#e67e22', lw=1.5,
                label=r'$\varphi$ (measured)')
        ax.plot(xx, yk, '--', color='#a04000', lw=1.3,
                label=r'$\varphi$ (KK predicted)')
        ax.fill_between(xx, ym, yk, color='#e67e22', alpha=0.22, lw=0,
                        label='KK residual')
        ax.text(0.09, 1.02, 'Optimal shift' if good else 'Sub-optimal shift',
                transform=ax.transAxes, fontsize=FS, va='bottom', ha='left')
        bare(ax, ylabel=r'$\varphi$')
        panel_tag(ax, tg)
        ax.set_ylim(0, 1.4)
        if j == 1:
            hc5, lc5 = ax.get_legend_handles_labels()
    # one shared legend for the whole figure: row 1 = panel (a) styles,
    # row 2 = panel (b)/(c) styles (ncol fills column-wise)
    h = [v for pair in zip(ha5, hc5) for v in pair]
    lb = [v for pair in zip(la5, lc5) for v in pair]
    fig.subplots_adjust(left=0.075, right=0.985, top=0.94, bottom=0.158)
    leg = fig.legend(h, lb, loc='lower center', ncol=3,
                     bbox_to_anchor=(0.53, 0.005), **LEG)
    leg.set_zorder(12)
    save(fig, 'Figure_5')


def fig6():
    fig, ax = plt.subplots(figsize=(W_FULL, 3.7))
    E0, EI = 3.4, 1.5
    D = lambda x, c: EI + (E0 - EI) / (1 + np.exp(0.9 * (np.asarray(x) - c)))
    t_inf, t_sup = -3.0, 3.5
    xx_full = np.linspace(-6.2, 8.2, 400)
    xw = np.linspace(t_inf, t_sup, 200)
    # single CDF model through T_k, extended by extrapolation
    ax.plot(xx_full, D(xx_full, 2.0), '-.', color='0.55', lw=1.6,
            dashes=(6, 2, 1, 2), label='CDF model', zorder=2)
    ax.plot(xw, D(xw, 4.0), color='#a9cce3', lw=1.2,
            label=r'$T_1$ (lowest $T$)', zorder=3)
    ax.plot(xw, D(xw, 2.0), color=BLUE, lw=1.6, label=r'$T_k$', zorder=4)
    ax.plot(xw, D(xw, -0.5), color=RED, lw=1.6, label=r'$T_{k+1}$',
            zorder=4)
    ax.plot(xw, D(xw, -2.8), color='#f1948a', lw=1.2,
            label=r'$T_4$ (highest $T$)', zorder=3)
    xs = np.linspace(t_inf + 2.5, t_sup + 2.5, 120)
    ax.plot(xs, D(xs, 2.0), '--', color=GREEN, lw=1.4, dashes=(5, 2.5),
            label=r'$T_{k+1}$ (shifted)', zorder=5)
    E_mid = 0.5 * (E0 + EI)
    ax.annotate('', xy=(1.93, E_mid), xytext=(-0.35, E_mid),
                arrowprops=dict(arrowstyle='->', lw=0.9, color='0.3',
                                shrinkA=2, shrinkB=2,
                                connectionstyle='arc3,rad=-0.22'))
    ax.text(0.8, E_mid - 0.08, r'$\log a_T$', ha='center', va='top',
            fontsize=FS)
    for tv, lab in [(t_inf, r'$t_\mathrm{inf}$'), (t_sup, r'$t_\mathrm{sup}$')]:
        ax.axvline(tv, color='0.6', ls=':', lw=0.7)
        ax.text(tv, -0.045, lab, ha='center', va='top', color='0.4',
                fontsize=FS, transform=ax.get_xaxis_transform())
    for yv in (E0, EI):
        ax.axhline(yv, color='0.75', ls=':', lw=0.6, zorder=1)
    ax.set_yticks([E0, EI])
    ax.set_yticklabels([r'$E_0$', r'$E_\infty$'])
    ax.set_xticks([])
    for x_t, lab in [(-4.7, 'Extrapolation'), (0.25, 'Data'),
                     (6.0, 'Extrapolation')]:
        ax.text(x_t, E0 + 0.17, lab, color='0.55', style='italic',
                ha='center', fontsize=FS)
    ax.text(6.0, 3.02, r'$Q(T^{*})$ = scale parameter' + '\n(temperature effect)',
            ha='center', style='italic', color='0.35', fontsize=FS,
            bbox=BOX)
    ax.set_xlabel(r'$\log t$')
    ax.set_ylabel(r'$E^{*}$')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.set_xlim(-6.2, 8.2)
    ax.set_ylim(EI - 0.55, E0 + 0.38)
    leg = ax.legend(loc='center left', bbox_to_anchor=(0.005, 0.52),
                    **LEG)
    leg.set_zorder(12)
    fig.tight_layout()
    save(fig, 'Figure_6')


def fig7():
    fig = plt.figure(figsize=(W_FULL, 4.9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.5,
                          wspace=0.42)
    # (a) pair set
    ax = fig.add_subplot(gs[0, :])
    xk7 = np.linspace(-2.0, 3.6, 200)
    xk17 = np.linspace(-0.8, 4.0, 200)
    x2 = np.linspace(0.4, 5.6, 200)          # T_{k+2}
    ax.axvspan(-4.4, -1.6, color=LBLUE, alpha=0.12, zorder=0)
    ax.axvspan(-1.6, 1.2, color=LBLUE, alpha=0.26, zorder=0)
    ax.axvspan(3.2, 6.4, color='#f5cba7', alpha=0.30, zorder=0)
    ax.text(-3.0, 1.175, '2nd', color='#5d84a6', ha='center', fontsize=FS)
    ax.text(-0.2, 1.175, r'$\mathcal{P}$: adjacent ($d_{\max}=2$)',
            color='#2e5d84', ha='center', fontsize=FS)
    ax.text(5.1, 1.175, 'Flat region', color='#ca6f1e', ha='center',
            style='italic', fontsize=FS)
    ax.plot(xk7, M(xk7), color=BLUE, lw=1.5, label=r'$T_k$', zorder=5)
    ax.plot(xk17, M(xk17 - DLT), color=RED, lw=1.5, label=r'$T_{k+1}$',
            zorder=5)
    ax.plot(x2, M(x2 - 2 * DLT), ':', color='#7d3c98', lw=1.4,
            label=r'$T_{k+2}$ (2nd)', zorder=4)
    ax.plot(xk17 - DLT, M(xk17 - DLT), '--', color=GREEN, lw=1.3,
            dashes=(5, 2.5), label='correct shift', zorder=6)
    ax.plot(xk17 - DLT + 1.6, M(xk17 - DLT), '--', color='0.6', lw=1.1,
            dashes=(4, 2.5), label='bad shift', zorder=3)
    yA = M(0.7)
    ax.annotate('', xy=(Minv(yA), yA), xytext=(Minv(yA) + DLT, yA),
                arrowprops=dict(arrowstyle='->', lw=0.9, color='0.3',
                                shrinkA=0, shrinkB=1,
                                connectionstyle='arc3,rad=-0.2'))
    ax.text(2.15, 2.34, r'$\log a_T$', ha='center', va='center',
            fontsize=FS, zorder=8)
    bare(ax)
    panel_tag(ax, '(a)')
    ax.text(0.042, 1.02, r'Pair set $\mathcal{P}$ and candidate shifts',
            transform=ax.transAxes, fontsize=FS, va='bottom', ha='left')
    ax.set_xlim(-4.4, 6.4)
    ax.set_ylim(1.10, 4.75)
    leg = ax.legend(loc='upper right', ncol=3, **LEG)
    leg.set_zorder(12)

    # (b) flat regime
    ax = fig.add_subplot(gs[1, 0])
    xf = np.linspace(0.8, 5.4, 120)
    yb = M(xf)
    yg = M(xf - 0.9)
    ax.plot(xf, yb, color=BLUE, lw=1.5, zorder=4)
    ax.plot(xf, yg, '--', color='0.6', lw=1.2, zorder=3)
    ax.fill_between(xf, yb, yg, color='#f5cba7', alpha=0.4, lw=0, zorder=1)
    for xa in (1.3, 2.2, 3.1):
        ax.annotate('', xy=(xa, M(xa)), xytext=(xa, M(xa - 0.9)),
                    arrowprops=dict(arrowstyle='<->', lw=1.0,
                                    color='#e67e22', mutation_scale=8,
                                    shrinkA=0, shrinkB=0))
        ax.plot(xa, M(xa - 0.9), 'x', ms=3.5, color='#e67e22', zorder=5)
    for xa in (4.0, 4.8):
        ax.plot(xa, M(xa - 0.9), 'x', ms=3.5, color='#e67e22', zorder=5)
    ax.text(0.16, 1.02, r'Flat: $\bar{s}\ll s_0$, $w\to 0$',
            transform=ax.transAxes, fontsize=FS, va='bottom', ha='left')
    ax.text(0.56, 0.13, 'MSE dom.\nCFS $\\approx 0$', fontsize=FS,
            transform=ax.transAxes, ha='center', color='#ca6f1e', bbox=BOX)
    bare(ax)
    panel_tag(ax, '(b)')
    ax.set_ylim(2.4, 3.75)

    # (c) steep regime
    ax = fig.add_subplot(gs[1, 1])
    xs = np.linspace(-2.2, 2.2, 120)
    ax.plot(xs, M(xs), color=BLUE, lw=1.5, zorder=4)
    ax.plot(xs + 1.4, M(xs), '--', color='0.6', lw=1.2, zorder=3)
    for ya in np.linspace(M(-1.4), M(0.9), 4):
        ax.annotate('', xy=(Minv(ya), ya), xytext=(Minv(ya) + 1.4, ya),
                    arrowprops=dict(arrowstyle='<->', lw=1.0, color=BLUE,
                                    mutation_scale=8, shrinkA=0,
                                    shrinkB=0))
        ax.plot(Minv(ya), ya, 'x', ms=3.5, color='#e67e22', zorder=5)
    ax.text(0.16, 1.02, r'Steep: $\bar{s}\gg s_0$, $w\to 1$',
            transform=ax.transAxes, fontsize=FS, va='bottom', ha='left')
    ax.text(0.05, 0.93, 'CFS dom.\nMSE $\\approx 0$', fontsize=FS,
            transform=ax.transAxes, ha='left', va='top', color='#2e5d84',
            bbox=BOX)
    ax.text(0.97, 0.08, r'$\Delta x \approx \Delta S/\bar{s}_k$',
            fontsize=FS, transform=ax.transAxes, ha='right', bbox=BOX)
    bare(ax)
    panel_tag(ax, '(c)')
    ax.set_xlim(-2.4, 3.9)

    # (d) weighting function
    ax = fig.add_subplot(gs[1, 2])
    s0 = 0.05
    ss = np.logspace(-3, 0.5, 300)
    ww = ss ** 2 / (ss ** 2 + s0 ** 2)
    ax.axvspan(1e-3, s0, color='#f5cba7', alpha=0.4, zorder=0)
    ax.axvspan(s0, 10 ** 0.5, color=LBLUE, alpha=0.22, zorder=0)
    ax.plot(ss, ww, color='k', lw=1.5, zorder=4)
    ax.axvline(s0, color='0.4', ls='--', lw=0.8)
    ax.text(s0 * 1.35, 0.06, r'$s_0$', fontsize=FS, color='0.3')
    ax.text(0.06, 0.72, 'MSE\ndom.', transform=ax.transAxes, fontsize=FS,
            color='#ca6f1e', ha='left')
    ax.text(0.93, 0.45, 'CFS\ndom.', transform=ax.transAxes, fontsize=FS,
            color='#2e5d84', ha='right')
    ax.set_xscale('log')
    ax.set_xlim(1e-3, 10 ** 0.5)
    ax.set_ylim(0, 1.06)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xticks([1e-2, 1e-1, 1e0])
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel(r'Local slope $\bar{s}_k$')
    ax.set_ylabel(r'$w(\bar{s}_k)$')
    ax.text(0.16, 1.013, r'$w=\bar{s}^2/(\bar{s}^2+s_0^2)$',
            transform=ax.transAxes, fontsize=FS, va='bottom', ha='left')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    panel_tag(ax, '(d)')

    save(fig, 'Figure_7')


if __name__ == '__main__':
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7):
        f()
        print(f'{f.__name__} written', flush=True)
