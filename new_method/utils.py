"""
Shared utilities for the DMA Global Master Curve package.

Provides publication-quality plotting configuration, figure helpers,
color maps, and result export functions.
"""

import logging
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns

logging.basicConfig(level=logging.INFO)


def configure_plotting():
    """
    Apply publication-quality matplotlib styling.
    Uses Times New Roman serif font and Computer Modern math text.
    """
    plt.rc('font', family='serif', serif='Times New Roman')
    plt.rcParams.update({
        'font.size': 13,
        'axes.titlesize': 16,
        'axes.labelsize': 16,
        'legend.fontsize': 13,
        'mathtext.fontset': 'cm',
        'font.family': 'serif',
    })
    figure_width_mm = 180
    aspect_ratio = 4 / 3
    figure_width_inches = figure_width_mm / 25.4
    figure_height_inches = figure_width_inches / aspect_ratio
    plt.rcParams['figure.figsize'] = (figure_width_inches, figure_height_inches)
    pd.options.display.float_format = '{:.3f}'.format
    np.set_printoptions(precision=3, suppress=True)


def publication_figure(nrows=1, ncols=1, width_mm=180, aspect=4 / 3):
    """
    Create a figure with publication-quality dimensions.

    Parameters
    ----------
    nrows : int
        Number of subplot rows.
    ncols : int
        Number of subplot columns.
    width_mm : float
        Total figure width in millimeters.
    aspect : float
        Width-to-height ratio.

    Returns
    -------
    fig : matplotlib.figure.Figure
    axs : matplotlib.axes.Axes or array of Axes
    """
    width_in = width_mm / 25.4
    height_in = width_in / aspect
    fig, axs = plt.subplots(nrows, ncols, figsize=(width_in, height_in))
    return fig, axs


def temperature_colormap(temperatures):
    """
    Generate a consistent color list for a sorted array of temperatures.

    Parameters
    ----------
    temperatures : array-like
        Temperature values (Celsius).

    Returns
    -------
    list
        List of RGBA color tuples, one per temperature.
    """
    n = len(temperatures)
    return sns.color_palette("coolwarm", n)


def plot_raw_data(data, ax=None):
    """
    Plot unshifted Storage and Loss moduli vs frequency for all temperatures.

    Parameters
    ----------
    data : dict[float, pd.DataFrame]
        Keys are temperatures (C), values have columns ['f', 'Storage', 'Loss'].
    ax : tuple of Axes or None
        If None, creates a new figure with two subplots.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    temps = sorted(data.keys())
    colors = temperature_colormap(temps)

    if ax is None:
        fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    else:
        axs = ax
        fig = axs[0].get_figure()

    for temp, color in zip(temps, colors):
        df = data[temp]
        label = f"{temp:.0f} C"
        axs[0].plot(df['f'], df['Storage'], label=label, color=color, linewidth=1.2)
        axs[1].plot(df['f'], df['Loss'], label=label, color=color, linewidth=1.2)

    for i, ylabel in enumerate([
        r"Storage Modulus $E'$ [MPa]",
        r"Loss Modulus $E''$ [MPa]",
    ]):
        axs[i].set_xlabel(r"Frequency $f$ [Hz]")
        axs[i].set_ylabel(ylabel)
        axs[i].set_xscale('log')
        axs[i].set_yscale('log')
        axs[i].grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)

    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=min(6, len(temps)),
               bbox_to_anchor=(0.5, -0.12), fontsize=10)
    plt.tight_layout(rect=[0, 0.05, 1, 1.0])
    return fig


def plot_master_curve(master_curve, T_ref, color_by_temperature=True, ax=None):
    """
    Plot the assembled master curve with color coding by source temperature.

    Parameters
    ----------
    master_curve : pd.DataFrame
        Must have columns ['f_reduced', 'Storage', 'Loss', 'Temperature'].
        f_reduced in log10(Hz), moduli in log10 scale.
    T_ref : float
        Reference temperature (for title).
    color_by_temperature : bool
        If True, color points by source temperature.
    ax : tuple of Axes or None

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    if ax is None:
        fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    else:
        axs = ax
        fig = axs[0].get_figure()

    if color_by_temperature and 'Temperature' in master_curve.columns:
        temps = sorted(master_curve['Temperature'].unique())
        colors = temperature_colormap(temps)
        color_map = dict(zip(temps, colors))

        for temp in temps:
            mask = master_curve['Temperature'] == temp
            subset = master_curve[mask].sort_values('f_reduced')
            c = color_map[temp]
            axs[0].plot(10**subset['f_reduced'], 10**subset['Storage'],
                        color=c, linewidth=1.2, label=f"{temp:.0f} C")
            axs[1].plot(10**subset['f_reduced'], 10**subset['Loss'],
                        color=c, linewidth=1.2, label=f"{temp:.0f} C")
    else:
        mc = master_curve.sort_values('f_reduced')
        axs[0].plot(10**mc['f_reduced'], 10**mc['Storage'], 'b-', linewidth=1.2)
        axs[1].plot(10**mc['f_reduced'], 10**mc['Loss'], 'b-', linewidth=1.2)

    for i, ylabel in enumerate([
        r"Storage Modulus $E'$ [MPa]",
        r"Loss Modulus $E''$ [MPa]",
    ]):
        axs[i].set_xlabel(r"Reduced Frequency $f \cdot a_T$ [Hz]")
        axs[i].set_ylabel(ylabel)
        axs[i].set_xscale('log')
        axs[i].set_yscale('log')
        axs[i].grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
        axs[i].set_title(f"Master Curve at $T_{{ref}}$ = {T_ref:.0f} C")

    if color_by_temperature:
        handles, labels = axs[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center',
                   ncol=min(6, len(temps)), bbox_to_anchor=(0.5, -0.12),
                   fontsize=10)
    plt.tight_layout(rect=[0, 0.05, 1, 1.0])
    return fig


def plot_shift_factors(temperatures, log_shifts, T_ref, ax=None):
    """
    Plot log10(a_T) vs Temperature.

    Parameters
    ----------
    temperatures : array-like
        Temperatures in Celsius.
    log_shifts : array-like
        log10(a_T) shift factors.
    T_ref : float
        Reference temperature.
    ax : Axes or None

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.get_figure()

    ax.plot(temperatures, log_shifts, 'ko-', markersize=8, linewidth=1.5)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.axvline(x=T_ref, color='red', linestyle='--', alpha=0.5,
               label=f"$T_{{ref}}$ = {T_ref:.0f} C")
    ax.set_xlabel("Temperature [C]")
    ax.set_ylabel(r"$\log_{10}(a_T)$")
    ax.set_title("Shift Factors")
    ax.legend()
    ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
    plt.tight_layout()
    return fig


def plot_pairwise_errors(pairwise_errors, ax=None):
    """
    Heatmap of pairwise alignment errors between temperatures.

    Parameters
    ----------
    pairwise_errors : pd.DataFrame
        Must have columns ['T_i', 'T_j', 'error_total'].
    ax : Axes or None

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 7))
    else:
        fig = ax.get_figure()

    temps = sorted(set(pairwise_errors['T_i'].tolist() +
                       pairwise_errors['T_j'].tolist()))
    n = len(temps)
    temp_idx = {t: i for i, t in enumerate(temps)}
    matrix = np.full((n, n), np.nan)

    for _, row in pairwise_errors.iterrows():
        i = temp_idx[row['T_i']]
        j = temp_idx[row['T_j']]
        matrix[i, j] = row['error_total']
        matrix[j, i] = row['error_total']

    temp_labels = [f"{t:.0f}" for t in temps]
    sns.heatmap(matrix, xticklabels=temp_labels, yticklabels=temp_labels,
                cmap='YlOrRd', annot=True, fmt='.2e', ax=ax,
                mask=np.isnan(matrix))
    ax.set_xlabel("Temperature [C]")
    ax.set_ylabel("Temperature [C]")
    ax.set_title("Pairwise Alignment Errors")
    plt.tight_layout()
    return fig


def plot_convergence(convergence_info, ax=None):
    """
    Plot optimizer convergence history (DE + L-BFGS-B).

    Parameters
    ----------
    convergence_info : dict
        Must contain 'de_history' (list of dicts with 'generation' and 'objective')
        and optionally 'local_history' (list of dicts with 'iteration' and 'objective').
    ax : Axes or None

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))
    else:
        fig = ax.get_figure()

    de_hist = convergence_info.get('de_history', [])
    local_hist = convergence_info.get('local_history', [])

    # DE phase
    if de_hist:
        gens = [h['generation'] for h in de_hist]
        objs = [h['objective'] for h in de_hist]
        ax.plot(gens, objs, 'b.-', markersize=3, linewidth=1,
                label=f'Differential Evolution ({len(gens)} gen)')

    # L-BFGS-B phase (offset x-axis to continue after DE)
    if local_hist:
        offset = (max(gens) + 1) if (de_hist and gens) else 0
        iters = [offset + h['iteration'] for h in local_hist]
        objs_l = [h['objective'] for h in local_hist]
        ax.plot(iters, objs_l, 'r.-', markersize=3, linewidth=1,
                label=f'L-BFGS-B ({len(iters)} iter)')

        # Vertical line separating phases
        if de_hist:
            ax.axvline(x=offset - 0.5, color='gray', linestyle=':', alpha=0.7)
            ax.text(offset - 0.5, ax.get_ylim()[1] * 0.9, ' L-BFGS-B',
                    fontsize=9, color='gray', va='top')

    if 'local_fun' in convergence_info:
        ax.axhline(y=convergence_info['local_fun'], color='green', linestyle='--',
                    alpha=0.7, label=f"Final: {convergence_info['local_fun']:.4e}")

    ax.set_xlabel("Iteration (DE generations + L-BFGS-B iterations)")
    ax.set_ylabel("Objective Function Value")
    ax.set_title("Optimization Convergence")
    ax.set_yscale('log')
    ax.legend(loc='upper right')
    ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
    plt.tight_layout()
    return fig


def compare_methods(sequential_master_curve, global_result, T_ref=None):
    """
    Side-by-side comparison of sequential vs global master curves.

    Parameters
    ----------
    sequential_master_curve : pd.DataFrame
        From the old method. Must have columns ['f', 'Storage'].
    global_result : ShiftResult
        From the global optimization.
    T_ref : float or None

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))

    # Sequential
    seq = sequential_master_curve.sort_values('f')
    axs[0].plot(10**seq['f'], 10**seq['Storage'], 'b.', markersize=2, alpha=0.5)
    axs[0].set_title("Sequential Method (Storage)")
    axs[0].set_xlabel(r"Reduced Frequency [Hz]")
    axs[0].set_ylabel(r"$E'$ [MPa]")
    axs[0].set_xscale('log')
    axs[0].set_yscale('log')
    axs[0].grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)

    # Global
    gc = global_result.master_curve.sort_values('f_reduced')
    axs[1].plot(10**gc['f_reduced'], 10**gc['Storage'], 'r.', markersize=2, alpha=0.5)
    axs[1].set_title("Global Optimization (Storage)")
    axs[1].set_xlabel(r"Reduced Frequency [Hz]")
    axs[1].set_ylabel(r"$E'$ [MPa]")
    axs[1].set_xscale('log')
    axs[1].set_yscale('log')
    axs[1].grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)

    plt.tight_layout()
    return fig


def plot_overlap_diagnostic(data, T_a, T_b, shift_a=0.0, shift_b=0.0,
                             modulus='Storage', n_levels=10, ax=None):
    """Visualize overlap between two temperature curves (educational).

    Three panels:
      1. Left:  Curves before shifting, their raw frequency ranges.
      2. Middle: Curves after shifting (shift_a, shift_b), with overlap
         region shaded.
      3. Right: Horizontal distances at matching modulus levels
         (CFS visualization) and derived shift estimate.

    Parameters
    ----------
    data : dict[float, pd.DataFrame]
        Loaded DMA data from DMADataReader.
    T_a, T_b : float
        Two temperatures to compare (in Celsius, keys of `data`).
    shift_a, shift_b : float
        Horizontal shifts (in log10 decades) to apply before visualization.
    modulus : {'Storage', 'Loss'}
        Which modulus to visualize.
    n_levels : int
        Number of modulus levels to show in the CFS panel.
    ax : array of 3 Axes or None
        If None, a new figure is created.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    if ax is None:
        fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    else:
        axs = ax
        fig = axs[0].get_figure()

    df_a = data[T_a].sort_values('f')
    df_b = data[T_b].sort_values('f')
    log_f_a = np.log10(df_a['f'].values)
    log_f_b = np.log10(df_b['f'].values)
    log_y_a = np.log10(df_a[modulus].values)
    log_y_b = np.log10(df_b[modulus].values)

    f_a_shifted = log_f_a + shift_a
    f_b_shifted = log_f_b + shift_b

    # --- Panel 1: Before shifting ---
    axs[0].plot(10**log_f_a, 10**log_y_a, 'b.-', label=f"T={T_a:.0f}\u00b0C")
    axs[0].plot(10**log_f_b, 10**log_y_b, 'r.-', label=f"T={T_b:.0f}\u00b0C")
    axs[0].set_xscale('log')
    axs[0].set_yscale('log')
    axs[0].set_xlabel(r"Frequency $f$ [Hz]")
    axs[0].set_ylabel(rf"${modulus[0]}'$ [MPa]" if modulus == 'Storage'
                       else rf"$E''$ [MPa]")
    axs[0].set_title("1. Raw curves (before shifting)")
    axs[0].legend()
    axs[0].grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.5)

    # --- Panel 2: After shifting, overlap region highlighted ---
    axs[1].plot(10**f_a_shifted, 10**log_y_a, 'b.-',
                label=f"T={T_a:.0f}\u00b0C  (shift={shift_a:+.2f})")
    axs[1].plot(10**f_b_shifted, 10**log_y_b, 'r.-',
                label=f"T={T_b:.0f}\u00b0C  (shift={shift_b:+.2f})")

    overlap_lo = max(f_a_shifted.min(), f_b_shifted.min())
    overlap_hi = min(f_a_shifted.max(), f_b_shifted.max())
    if overlap_hi > overlap_lo:
        axs[1].axvspan(10**overlap_lo, 10**overlap_hi, color='green',
                       alpha=0.15, label=f"Overlap = {overlap_hi-overlap_lo:.2f} dec")

    axs[1].set_xscale('log')
    axs[1].set_yscale('log')
    axs[1].set_xlabel(r"Reduced frequency $f \cdot a_T$ [Hz]")
    axs[1].set_ylabel(rf"${modulus[0]}'$ [MPa]" if modulus == 'Storage'
                       else rf"$E''$ [MPa]")
    axs[1].set_title("2. After shifting (overlap highlighted)")
    axs[1].legend()
    axs[1].grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.5)

    # --- Panel 3: CFS horizontal distances at matching modulus ---
    if overlap_hi > overlap_lo:
        # Pick modulus levels within both curves' modulus ranges
        y_lo = max(log_y_a.min(), log_y_b.min())
        y_hi = min(log_y_a.max(), log_y_b.max())
        if y_hi > y_lo:
            levels = np.linspace(y_lo, y_hi, n_levels)

            # Inverse interpolation to find frequency at each modulus level
            order_a = np.argsort(log_y_a)
            order_b = np.argsort(log_y_b)
            x_a_at = np.interp(levels, log_y_a[order_a], f_a_shifted[order_a])
            x_b_at = np.interp(levels, log_y_b[order_b], f_b_shifted[order_b])

            # Plot the curves
            axs[2].plot(f_a_shifted, 10**log_y_a, 'b.-',
                        label=f"T={T_a:.0f}\u00b0C", alpha=0.6)
            axs[2].plot(f_b_shifted, 10**log_y_b, 'r.-',
                        label=f"T={T_b:.0f}\u00b0C", alpha=0.6)

            # Arrows showing horizontal distance at each level
            for lvl, xa, xb in zip(levels, x_a_at, x_b_at):
                axs[2].annotate(
                    '', xy=(xa, 10**lvl), xytext=(xb, 10**lvl),
                    arrowprops=dict(arrowstyle='<->', color='green',
                                    alpha=0.7, lw=1.2),
                )

            dx = x_a_at - x_b_at
            dx_median = np.median(dx)
            axs[2].text(
                0.05, 0.95,
                f"CFS horizontal distances:\n"
                f"median = {dx_median:+.3f} dec\n"
                f"std = {dx.std():.3f} dec\n"
                f"=> shift B by +{dx_median:.3f}\n   to match A",
                transform=axs[2].transAxes,
                va='top', ha='left', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
            )

    axs[2].set_yscale('log')
    axs[2].set_xlabel(r"Reduced log frequency $\log_{10}(f \cdot a_T)$")
    axs[2].set_ylabel(rf"${modulus[0]}'$ [MPa]" if modulus == 'Storage'
                       else rf"$E''$ [MPa]")
    axs[2].set_title("3. Horizontal distances at matching modulus (CFS)")
    axs[2].legend(loc='lower right')
    axs[2].grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.5)

    plt.tight_layout()
    return fig


def plot_overlap_comparison(data, T_a, T_b, trial_shifts=None,
                             modulus='Storage', ax=None):
    """Show alignment error as a function of trial shift value.

    Sweeps a range of shift values and computes three alignment metrics:
      * MSE (vertical distance at matching frequency)
      * CFS-like (horizontal distance at matching modulus)
      * Hybrid (slope-weighted blend)

    The minimum of each curve indicates the optimal shift by that metric.
    All three should agree closely for well-behaved data.

    Parameters
    ----------
    data : dict[float, pd.DataFrame]
    T_a, T_b : float
        Reference and shifting temperatures.
    trial_shifts : np.ndarray or None
        Trial shift values. If None, uses np.linspace(-3, 3, 100).
    modulus : {'Storage', 'Loss'}
    ax : Axes or None

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    if trial_shifts is None:
        trial_shifts = np.linspace(-3, 3, 100)

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))
    else:
        fig = ax.get_figure()

    df_a = data[T_a].sort_values('f')
    df_b = data[T_b].sort_values('f')
    log_f_a = np.log10(df_a['f'].values)
    log_f_b = np.log10(df_b['f'].values)
    log_y_a = np.log10(df_a[modulus].values)
    log_y_b = np.log10(df_b[modulus].values)

    mse_vals, cfs_vals, hybrid_vals = [], [], []
    for sv in trial_shifts:
        fb = log_f_b + sv
        lo = max(log_f_a.min(), fb.min())
        hi = min(log_f_a.max(), fb.max())
        if hi <= lo:
            mse_vals.append(np.nan)
            cfs_vals.append(np.nan)
            hybrid_vals.append(np.nan)
            continue

        grid = np.linspace(lo, hi, 80)
        y_a_at = np.interp(grid, log_f_a, log_y_a)
        y_b_at = np.interp(grid, fb, log_y_b)

        vert_err = (y_a_at - y_b_at) ** 2

        # Horizontal distance via inverse interp (CFS at single level)
        y_lo = max(log_y_a.min(), log_y_b.min())
        y_hi = min(log_y_a.max(), log_y_b.max())
        if y_hi > y_lo:
            lvls = np.linspace(y_lo, y_hi, 50)
            oa = np.argsort(log_y_a)
            ob = np.argsort(log_y_b)
            xa = np.interp(lvls, log_y_a[oa], log_f_a[oa])
            xb = np.interp(lvls, log_y_b[ob], (log_f_b + sv)[ob])
            cfs_err = np.mean((xa - xb) ** 2)
        else:
            cfs_err = np.nan

        # Slope-weighted hybrid
        dy = np.gradient(y_a_at, grid)
        slope = np.abs(dy) + 1e-6
        w = slope ** 2 / (slope ** 2 + 0.3 ** 2)
        horiz_err_pt = vert_err / (slope ** 2)
        hybrid_pt = w * horiz_err_pt + (1 - w) * vert_err

        mse_vals.append(np.mean(vert_err))
        cfs_vals.append(cfs_err)
        hybrid_vals.append(np.mean(hybrid_pt))

    ax.plot(trial_shifts, mse_vals, 'b-', label='MSE (vertical)', linewidth=1.6)
    ax.plot(trial_shifts, cfs_vals, 'g-', label='CFS (horizontal)', linewidth=1.6)
    ax.plot(trial_shifts, hybrid_vals, 'r-', label='Hybrid (slope-weighted)', linewidth=2)

    # Mark the minima
    for vals, color, name in [
        (mse_vals, 'b', 'MSE'),
        (cfs_vals, 'g', 'CFS'),
        (hybrid_vals, 'r', 'Hybrid'),
    ]:
        arr = np.array(vals, dtype=float)
        if np.any(~np.isnan(arr)):
            idx = int(np.nanargmin(arr))
            ax.axvline(trial_shifts[idx], color=color, linestyle=':',
                       alpha=0.5)

    ax.set_xlabel(r"Trial shift applied to curve B  $\log_{10}(a_T)$")
    ax.set_ylabel("Alignment error")
    ax.set_yscale('log')
    ax.set_title(f"Alignment metrics vs shift  (T_a={T_a:.0f}\u00b0C  ->  T_b={T_b:.0f}\u00b0C, {modulus})")
    ax.legend()
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.5)
    plt.tight_layout()
    return fig


def plot_wlf_with_band(T, log_aT, T_ref, bootstrap_result, ax=None):
    """Plot WLF fit with bootstrap 95% confidence band.

    Parameters
    ----------
    T : array-like
        Temperatures (C).
    log_aT : array-like
        Measured shift factors log10(a_T).
    T_ref : float
        Reference temperature (C).
    bootstrap_result : dict
        Output from TemperatureModels.fit_wlf_bootstrap().
    ax : Axes or None

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5.5))
    else:
        fig = ax.get_figure()

    br = bootstrap_result
    T_grid = br['T_grid']

    # 95% confidence band
    ax.fill_between(T_grid, br['band_lo'], br['band_hi'],
                    color='red', alpha=0.2,
                    label='WLF 95% bootstrap CI')
    # Median prediction
    ax.plot(T_grid, br['band_median'], 'r-', linewidth=2.5,
            label=(f"WLF median  "
                    f"($C_1={br['C1_median']:.2f}$, "
                    f"$C_2={br['C2_median']:.2f}$)"))
    # Data points
    ax.plot(T, log_aT, 'ko', markersize=7, label='Data', zorder=10)

    # Dashed lines at CI bounds for C1, C2
    ax.axvline(T_ref, color='gray', linestyle=':', alpha=0.5,
               label=f'$T_{{ref}} = {T_ref:.0f}$\u00b0C')

    ax.set_xlabel('Temperature [\u00b0C]')
    ax.set_ylabel(r'$\log_{10}(a_T)$')
    ax.set_title(
        f"WLF fit with bootstrap uncertainty  "
        f"($R^2 = {br['r2_median']:.4f}$)"
    )
    ax.legend()
    ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.5)
    plt.tight_layout()
    return fig


def export_results(shift_result, output_dir, prefix=''):
    """
    Save master curve, shift factors, and pairwise errors to CSV files.

    Parameters
    ----------
    shift_result : ShiftResult
        The optimization result.
    output_dir : Path
        Directory to save files.
    prefix : str
        Optional prefix for filenames.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    shift_result.master_curve.to_csv(
        output_dir / f"{prefix}master_curve.csv", index=False
    )

    shift_df = pd.DataFrame({
        'Temperature_C': shift_result.temperatures,
        'log10_aT': shift_result.log_shift_factors,
    })
    shift_df.to_csv(output_dir / f"{prefix}shift_factors.csv", index=False)

    shift_result.pairwise_errors.to_csv(
        output_dir / f"{prefix}pairwise_errors.csv", index=False
    )

    logging.info(f"Results exported to {output_dir}")


# ======================================================================
# Kramers-Kronig consistency score (Task 1C)
# ======================================================================

def compute_kk_score(master_curve, min_points=10):
    """Approximate Kramers-Kronig consistency score for a master curve.

    For a thermorheologically simple linear viscoelastic material, the
    storage and loss moduli are related by Kramers-Kronig (KK) integrals.
    A widely used local approximation for the KK relation is:

        E''_KK(omega) ~= (pi/2) * |dE'(omega) / d(ln omega)|

    This function evaluates the local KK-predicted loss modulus from the
    storage modulus of the assembled master curve, then computes the
    R-squared between the prediction and the actual loss modulus.

    Higher values (closer to 1.0) indicate a more physically consistent
    master curve. Negative values indicate the prediction is worse than
    using a constant (mean) — the master curve is poorly assembled.

    The full KK integral requires data over an infinite frequency range,
    so the local-derivative approximation here is standard practice for
    finite-bandwidth master curves; absolute values should be compared
    *between methods* on the same dataset, not against an absolute scale.

    Parameters
    ----------
    master_curve : pd.DataFrame
        Must contain columns ``f_reduced``, ``Storage``, ``Loss`` (all in
        log10 scale) — the standard format produced by every method's
        ``MethodResult.master_curve``.
    min_points : int
        Minimum number of valid points after filtering to compute a score.
        Below this, returns NaN with a warning.

    Returns
    -------
    float
        KK consistency R-squared (typically in [-Inf, 1]). NaN if too few
        valid points.

    References
    ----------
    Booij, H.C., Thoone, G.P.J.M. (1982). "Generalization of Kramers-Kronig
    transforms and some approximations of relations between viscoelastic
    quantities." *Rheologica Acta* 21, 15-24.
    DOI: https://doi.org/10.1007/BF01520701

    Tschoegl, N.W. (1989). *The Phenomenological Theory of Linear
    Viscoelastic Behavior*, Springer. ISBN: 978-3-642-73604-9.
    """
    from sklearn.metrics import r2_score

    df = master_curve.copy()
    df = df.dropna(subset=['f_reduced', 'Storage', 'Loss'])
    df = df.sort_values('f_reduced').reset_index(drop=True)
    # Average duplicate f_reduced points
    df = df.groupby('f_reduced', as_index=False).mean(numeric_only=True)
    if len(df) < min_points:
        logging.warning(
            f"compute_kk_score: only {len(df)} points after cleaning, "
            f"need >= {min_points}; returning NaN"
        )
        return float('nan')

    # Convert to ln(omega):  log10(omega) = log10(2 pi) + f_reduced
    log10_omega = np.log10(2 * np.pi) + df['f_reduced'].values
    ln_omega = log10_omega * np.log(10.0)

    log10_S = df['Storage'].values
    # Convert Storage from log10 scale to linear for the gradient
    S_linear = 10 ** log10_S
    # dS/d(ln omega), where S is in LINEAR units
    dS_dln_omega = np.gradient(S_linear, ln_omega)

    # KK approximation for E''
    Lpred = (np.pi / 2.0) * np.abs(dS_dln_omega)

    # Compare in log10 space (master curve provides Loss in log10)
    log10_L_actual = df['Loss'].values
    log10_L_pred = np.log10(np.where(Lpred > 0, Lpred, np.nan))

    valid = np.isfinite(log10_L_pred) & np.isfinite(log10_L_actual)
    if valid.sum() < min_points:
        logging.warning(
            f"compute_kk_score: only {int(valid.sum())} valid prediction "
            f"points; returning NaN"
        )
        return float('nan')

    return float(r2_score(log10_L_actual[valid], log10_L_pred[valid]))


# ======================================================================
# Synthetic DMA data generator (extracted from notebooks for re-use)
# ======================================================================

def generate_synthetic_dma(temperatures, T_ref, C1, C2,
                            e_array=None, tau_array=None,
                            E_0=3000.0,
                            f_per_decade=8, f_min=0.1, f_max=100.0,
                            noise_pct=1.5, seed=42):
    """Generate synthetic DMA frequency-sweep data with KNOWN shift factors.

    Builds a Prony-series storage and loss modulus, applies known WLF shift
    factors at each temperature, and adds multiplicative log-normal noise.

    Useful for benchmarking TTS methods against ground-truth shift factors.

    Parameters
    ----------
    temperatures : array-like of float
        Temperatures in degrees Celsius.
    T_ref : float
        Reference temperature (degrees Celsius).
    C1, C2 : float
        Williams-Landel-Ferry constants. Must satisfy
        ``T - (T_ref - C2) > 0`` for all temperatures (avoid singularity).
    e_array, tau_array : array-like or None
        Prony coefficients g_i and relaxation times tau_i.
        Defaults: ``e_array = [0.10, 0.15, 0.20, 0.25, 0.18, 0.08, 0.03]``,
        ``tau_array = logspace(-6, 6, 7)``.
    E_0 : float
        Reference modulus E_0 in MPa.
    f_per_decade, f_min, f_max : float
        Frequency sampling (Hz) per temperature.
    noise_pct : float
        Multiplicative log-normal noise as percentage (0 = no noise).
    seed : int
        RNG seed for reproducibility.

    Returns
    -------
    data : dict[float, pd.DataFrame]
        Keys = temperatures, values = DataFrame with columns
        ``f``, ``Storage``, ``Loss`` (all in linear units).
    true_shifts : np.ndarray
        Ground-truth log10(a_T) for each temperature in input order.

    Notes
    -----
    The Prony storage and loss formulas follow the Abaqus convention:

        E'(omega) = E_0 (1 - sum g_i) + E_0 sum_i [g_i tau_i^2 omega^2 / (1 + tau_i^2 omega^2)]
        E''(omega) = E_0 sum_i [g_i tau_i omega / (1 + tau_i^2 omega^2)]

    The WLF shift is applied as a frequency multiplier:
        omega_eff = 2 pi * f * 10^log10(a_T)
    """
    rng = np.random.default_rng(seed)
    if e_array is None:
        e_array = np.array([0.10, 0.15, 0.20, 0.25, 0.18, 0.08, 0.03])
    else:
        e_array = np.asarray(e_array)
    if tau_array is None:
        tau_array = np.logspace(-6, 6, len(e_array))
    else:
        tau_array = np.asarray(tau_array)

    n_pts = int(np.log10(f_max / f_min) * f_per_decade) + 1
    f_meas = np.logspace(np.log10(f_min), np.log10(f_max), n_pts)

    def _wlf(T):
        return -C1 * (T - T_ref) / (C2 + T - T_ref)

    def _prony_S(omega):
        tw2 = (tau_array[:, None] ** 2) * (omega[None, :] ** 2)
        return E_0 * (1 - np.sum(e_array)) + E_0 * np.sum(
            e_array[:, None] * tw2 / (1 + tw2), axis=0
        )

    def _prony_L(omega):
        tw2 = (tau_array[:, None] ** 2) * (omega[None, :] ** 2)
        return E_0 * np.sum(
            e_array[:, None] * (tau_array[:, None] * omega[None, :])
            / (1 + tw2), axis=0
        )

    data = {}
    true_shifts = np.zeros(len(temperatures))
    for i, T in enumerate(temperatures):
        log_aT = _wlf(T)
        true_shifts[i] = log_aT
        omega_eff = 2 * np.pi * f_meas * (10 ** log_aT)
        S = _prony_S(omega_eff)
        L = _prony_L(omega_eff)
        sigma = noise_pct / 100.0
        S_noisy = S * np.exp(rng.normal(0, sigma, S.shape))
        L_noisy = L * np.exp(rng.normal(0, sigma, L.shape))
        data[float(T)] = pd.DataFrame(
            {'f': f_meas, 'Storage': S_noisy, 'Loss': L_noisy}
        )
    return data, true_shifts
