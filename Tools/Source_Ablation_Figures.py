"""Publication-grade comparison figures for TLCN hydrology + CS regression metrics & source ablation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
COSINE_REG_TABLES_CSV = (
    ROOT
    / 'Workspace'
    / '06_Evaluation'
    / '07_CosineAndRegression_LamaHCEExt'
    / 'Tables'
    / 'cosine_regression_family_scores.csv'
)
COSINE_REG_FAMILY_CSV = (
    ROOT
    / 'Workspace'
    / '06_Evaluation'
    / '06_RegressionMetrics_LamaHCEExt'
    / 'downloads'
    / 'CosineAndFullRegression_V1'
    / 'cosine_reg_output'
    / 'cosine_regression_family_scores.csv'
)
REG_TABLES_CSV = (
    ROOT
    / 'Workspace'
    / '06_Evaluation'
    / '06_RegressionMetrics_LamaHCEExt'
    / 'Tables'
    / 'regression_family_scores.csv'
)
REG_FAMILY_CSV = (
    ROOT
    / 'Workspace'
    / '06_Evaluation'
    / '06_RegressionMetrics_LamaHCEExt'
    / 'downloads'
    / 'Version5'
    / 'regression_metrics_output'
    / 'regression_family_scores.csv'
)
EVAL_PER_BASIN_CSV = (
    ROOT
    / 'Workspace'
    / '06_Evaluation'
    / '06_RegressionMetrics_LamaHCEExt'
    / 'downloads'
    / 'Version5'
    / 'regression_metrics_output'
    / 'Evaluation_metrics.csv'
)
ATTR_CSV = (
    ROOT
    / 'Workspace'
    / '07_Demo'
    / '03_D3_LamaHCEExt_Demo'
    / 'downloads'
    / 'lamah-ce-ext'
    / 'lamah_ce_ext'
    / 'LamaH_extended'
    / 'A_basins_total_upstrm'
    / '1_attributes'
    / 'Catchment_attributes.csv'
)
ABL_DIR = ROOT / 'Workspace' / '05_Training' / '18_Source_Ablation'
ABL_TABLES_DIR = ABL_DIR / 'Tables'
ABL_FIG_DIR = ABL_DIR / 'Figures'
REG_FIG_DIR = ROOT / 'Workspace' / '06_Evaluation' / '07_CosineAndRegression_LamaHCEExt' / 'Figures'

OKABE_ITO = {
    'blue': '#0072B2',
    'vermilion': '#D55E00',
    'teal': '#009E73',
    'purple': '#CC79A7',
    'orange': '#E69F00',
    'sky': '#56B4E9',
    'grey': '#666666',
    'black': '#1A1A1A',
}

SOURCE_DISPLAY = {
    'q': 'Q (qmean, qmax)',
    'mswep': 'MSWEP',
    'eobs': 'E-OBS',
    'gleam': 'GLEAM',
    'era5l': 'ERA5-Land',
}
ATTRIB_LABELS = {
    'area_calc': 'Area',
    'elev_mean': 'Elev. mean',
    'slope_mean': 'Slope mean',
    'p_mean': 'Precip. mean',
    'et0_mean': 'PET (ET0)',
    'arid_1': 'Aridity (PET/P)',
    'p_season': 'P seasonality',
    'frac_snow': 'Snow fraction',
    'hi_prec_fr': 'Heavy P freq.',
    'forest_fra': 'Forest frac.',
    'glac_fra': 'Glacier frac.',
    'geol_perme': 'Geol. perm.',
}


def _configure_style() -> None:
    plt.rcParams.update({
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'axes.edgecolor': '#333333',
        'axes.linewidth': 0.8,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'font.size': 9.5,
        'axes.titlesize': 10.2,
        'axes.titleweight': 'bold',
        'axes.labelsize': 9.3,
        'xtick.labelsize': 8.3,
        'ytick.labelsize': 8.3,
        'legend.frameon': True,
        'legend.framealpha': 0.94,
        'legend.edgecolor': '#CCCCCC',
    })


def _save_fig(fig: plt.Figure, targets: list[Path]) -> list[Path]:
    saved = []
    for path in targets:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches='tight')
        saved.append(path)
    plt.close(fig)
    return saved


def _resolve_reg_csv() -> Path:
    for cand in (COSINE_REG_TABLES_CSV, COSINE_REG_FAMILY_CSV, REG_TABLES_CSV):
        if cand.exists():
            return cand
    return REG_FAMILY_CSV


def _quantile_binned_median(x: np.ndarray, y: np.ndarray, n_bins: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    valid = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[valid], y[valid]
    edges = np.unique(np.quantile(xv, np.linspace(0.0, 1.0, n_bins + 1)))
    centers, med, q25, q75 = [], [], [], []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        sel = (xv >= lo) & (xv <= hi if i == len(edges) - 2 else xv < hi)
        if sel.sum() >= 5:
            centers.append(float(np.median(xv[sel])))
            med.append(float(np.median(yv[sel])))
            q25.append(float(np.quantile(yv[sel], 0.25)))
            q75.append(float(np.quantile(yv[sel], 0.75)))
    return np.asarray(centers), np.asarray(med), np.asarray(q25), np.asarray(q75)


def _sig_stars(p: float | None) -> str:
    if p is None or not np.isfinite(p):
        return ''
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return ''


def plot_fig01_input_progression(reg_df: pd.DataFrame, out_targets: list[Path] | None = None) -> list[Path]:
    """Fig 01: Hydrological vs Cosine vs Regression progression from Persistence & DLinear to B* (B3 P10S12)."""
    _configure_style()
    ordered = [
        ('Persistence_qmax', 'Persistence (qmax)'),
        ('DLinear', 'DLinear'),
        ('SeqLSTM_Q', 'BiasCast Orig. (SeqLSTM_Q)'),
        ('SeqLSTM_Q_A4', 'A4 (Reimpl. Baseline)'),
        ('SeqLSTM_Q_B0', 'B0 (30-ep, qmean m³/s)'),
        ('SeqLSTM_Q_B1a', 'B1a (qmean → mm/day)'),
        ('SeqLSTM_Q_B1b', 'B1b (+ qmax mm/day)'),
        ('SeqLSTM_Q_B2', 'B2 (5-Src Masked Mean + Filter)'),
        ('SeqLSTM_Q_B3_P05S05', 'B3 (Mask P05S05)'),
        ('SeqLSTM_Q_B3_P10S12', 'B* = B3 (Mask P10S12)'),
    ]
    sub = reg_df[
        (reg_df['source_table'] == 'Evaluation_metrics.csv')
        & (reg_df['scope'] == 'common_source_all')
        & (reg_df['family'].isin([k for k, _ in ordered]))
    ].copy()
    if sub.empty:
        raise ValueError('No Evaluation_metrics.csv common_source_all rows found for Fig 01')

    has_cosine = 'Cosine_similarity' in set(sub['metric'])
    if has_cosine:
        metrics_spec = [
            ('NSE', '(a) Median NSE ↑', '{:.4f}'),
            ('Cosine_similarity', '(b) Median Cosine Similarity ↑', '{:.4f}'),
            ('NRMSE_sigma', '(c) Median $\\mathrm{NRMSE}_\\sigma$ ↓', '{:.4f}'),
            ('RMSE', '(d) Median RMSE ↓ (mm/day)', '{:.3f}'),
        ]
        figsize = (18.2, 5.8)
    else:
        metrics_spec = [
            ('NSE', '(a) Median NSE ↑', '{:.4f}'),
            ('NRMSE_sigma', '(b) Median $\\mathrm{NRMSE}_\\sigma$ ↓', '{:.4f}'),
            ('RMSE', '(c) Median RMSE ↓ (mm/day)', '{:.3f}'),
        ]
        figsize = (15.4, 5.6)

    y_pos = np.arange(len(ordered))
    colors = [
        OKABE_ITO['vermilion'] if k == 'SeqLSTM_Q_B3_P10S12' else (OKABE_ITO['blue'] if k.startswith('SeqLSTM_Q_B') else OKABE_ITO['grey'])
        for k, _ in ordered
    ]

    fig, axes = plt.subplots(1, len(metrics_spec), figsize=figsize, sharey=True)
    for ax, (metric, title, fmt) in zip(axes, metrics_spec):
        m_df = sub[sub['metric'] == metric].set_index('family')
        means = [float(m_df.loc[k, 'mean_of_basin_medians']) for k, _ in ordered]
        sds = [
            0.0 if pd.isna(m_df.loc[k, 'sd_of_basin_medians']) else float(m_df.loc[k, 'sd_of_basin_medians'])
            for k, _ in ordered
        ]
        n_runs = [int(m_df.loc[k, 'n_runs']) for k, _ in ordered]
        ref_orig = means[2]
        ax.axvline(ref_orig, color='#888888', ls='--', lw=1.0, zorder=1, label='BiasCast Orig.')

        lo_v = min(v - sd for v, sd in zip(means, sds))
        hi_v = max(v + sd for v, sd in zip(means, sds))
        span = max(hi_v - lo_v, 0.05)

        for idx, (y, val, sd, col, nr) in enumerate(zip(y_pos, means, sds, colors, n_runs)):
            is_best = ordered[idx][0] == 'SeqLSTM_Q_B3_P10S12'
            ax.errorbar(
                val,
                y,
                xerr=sd if sd > 0 else None,
                fmt='D' if is_best else 'o',
                ms=8.5 if is_best else 6.2,
                color=col,
                ecolor=col,
                elinewidth=1.4,
                capsize=3,
                zorder=3,
            )
            tag = fmt.format(val) + (' [1s]' if nr == 1 else f' ±{sd:.3f}' if metric == 'RMSE' else f' ±{sd:.4f}')
            offset = sd + 0.03 * span
            ax.text(
                val + offset,
                y,
                tag,
                va='center',
                ha='left',
                fontsize=7.3,
                fontweight='bold' if is_best else 'normal',
                color=col,
            )

        ax.set_xlim(lo_v - 0.10 * span, hi_v + 0.44 * span)
        ax.set_title(title, pad=8)
        ax.grid(axis='x', alpha=0.28, lw=0.6)
        ax.grid(axis='y', alpha=0.15, lw=0.5)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([lbl for _, lbl in ordered])
    axes[0].get_yticklabels()[-1].set_fontweight('bold')
    axes[0].get_yticklabels()[-1].set_color(OKABE_ITO['vermilion'])
    axes[0].legend(loc='upper left', fontsize=7.8)
    src_note = '07_CosineAndRegression_LamaHCEExt (common_source_all)' if has_cosine else '06_RegressionMetrics_LamaHCEExt (common_source_all)'
    fig.suptitle(
        'Input Architecture Progression Across Hydrological, Cosine & Regression Metrics (Test 2014–2017, N = 451 | mean ± SD)',
        fontsize=11.5,
        fontweight='bold',
        y=1.02,
    )
    fig.text(
        0.5,
        -0.02,
        f'Source: {src_note}. [1s] = single-seed baseline. B* = B3 (P10S12). Note NRMSE_sigma^2 = 1 - NSE.',
        ha='center',
        fontsize=8.2,
        color='#555555',
    )
    fig.tight_layout()
    targets = out_targets or [
        REG_FIG_DIR / 'Reg_01_Input_Progression_Hydro_vs_Regression.png',
    ]
    return _save_fig(fig, targets)


def plot_fig02_backbone_and_robustness(reg_df: pd.DataFrame, out_targets: list[Path] | None = None) -> list[Path]:
    """Fig 02: Backbone (x1), C2 missing-source scenarios S0-S4 RMSE, and H multi-lead NRMSE_sigma."""
    _configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4))

    cores = [
        ('SF_s4d_L4_x1_lr1e-3_C2', 'S4D (x1)'),
        ('SF_transformer_L2_x1_lr1e-3_C2', 'Transformer (x1)'),
        ('SF_gru_L2_x1_lr1e-3_C2', 'GRU (x1)'),
        ('SF_lstm_L2_x1_lr1e-3_C2', 'LSTM (x1)'),
        ('SF_mamba_L2_x1_lr1e-3_C2', 'Mamba (x1)'),
    ]
    ev_c2 = reg_df[(reg_df['source_table'] == 'Evaluation_metrics.csv') & (reg_df['scope'] == 'common_source_all')]
    nrmse_sub = ev_c2[ev_c2['metric'] == 'NRMSE_sigma'].set_index('family')
    nse_sub = ev_c2[ev_c2['metric'] == 'NSE'].set_index('family')
    rmse_sub = ev_c2[ev_c2['metric'] == 'RMSE'].set_index('family')
    has_cos = 'Cosine_similarity' in set(ev_c2['metric'])
    cos_sub = ev_c2[ev_c2['metric'] == 'Cosine_similarity'].set_index('family') if has_cos else None

    ax = axes[0]
    y_c = np.arange(len(cores))
    core_colors = [OKABE_ITO['vermilion'], OKABE_ITO['teal'], OKABE_ITO['orange'], OKABE_ITO['blue'], OKABE_ITO['purple']]
    hi_vals = []
    for idx, ((fam, lbl), col) in enumerate(zip(cores, core_colors)):
        val = float(nrmse_sub.loc[fam, 'mean_of_basin_medians'])
        sd = float(nrmse_sub.loc[fam, 'sd_of_basin_medians'])
        nse_v = float(nse_sub.loc[fam, 'mean_of_basin_medians'])
        rmse_v = float(rmse_sub.loc[fam, 'mean_of_basin_medians'])
        hi_vals.append(val + sd)
        ax.errorbar(val, y_c[idx], xerr=sd, fmt='o', ms=7, color=col, ecolor=col, elinewidth=1.5, capsize=3)
        extra = f', Cos {float(cos_sub.loc[fam, "mean_of_basin_medians"]):.3f}' if cos_sub is not None else ''
        ax.text(
            val + sd + 0.0025,
            y_c[idx],
            f'{val:.4f}±{sd:.4f} (NSE {nse_v:.3f}{extra}, RMSE {rmse_v:.3f})',
            va='center',
            ha='left',
            fontsize=7.2,
            color='#222222',
        )
    ax.set_yticks(y_c)
    ax.set_yticklabels([lbl for _, lbl in cores])
    ax.set_xlim(0.515, max(hi_vals) + 0.115 if has_cos else max(hi_vals) + 0.095)
    ax.set_xlabel('$\\mathrm{NRMSE}_\\sigma$ ↓ ($\\mathrm{RMSE} / \\sigma_{\\mathrm{obs}}$)')
    ax.set_title('(a) C2 Temporal Cores (x1, S0)', pad=8)
    ax.grid(axis='x', alpha=0.28, lw=0.6)

    ax = axes[1]
    scenarios = ['S0', 'S1_Q1', 'S1_Q3', 'S1_Q7', 'S2', 'S3', 'S4']
    scen_labels = ['S0\nFull', 'S1_Q1\n1d Q-gap', 'S1_Q3\n3d Q-gap', 'S1_Q7\n7d Q-gap', 'S2\nNo Q', 'S3\nMet Lag', 'S4\nQ1+Met']
    sc_df = reg_df[
        reg_df['source_table'].str.startswith('C2_scenarios/')
        & (reg_df['scope'] == 'common_source_all')
        & (reg_df['metric'] == 'RMSE')
    ]
    x_sc = np.arange(len(scenarios))
    for (fam, lbl), col, mk in zip(
        [
            ('SF_lstm_L2_x1_lr1e-3_C2', 'LSTM (x1)'),
            ('SF_mamba_L2_x1_lr1e-3_C2', 'Mamba (x1)'),
            ('SF_gru_L2_x1_lr1e-3_C2', 'GRU (x1)'),
            ('SF_transformer_L2_x1_lr1e-3_C2', 'Transformer (x1)'),
            ('SF_s4d_L4_x1_lr1e-3_C2', 'S4D (x1)'),
        ],
        [OKABE_ITO['blue'], OKABE_ITO['purple'], OKABE_ITO['orange'], OKABE_ITO['teal'], OKABE_ITO['vermilion']],
        ['o', 's', '^', 'D', 'v'],
    ):
        f_sc = sc_df[sc_df['family'] == fam].set_index('scenario')
        ys = [float(f_sc.loc[s, 'mean_of_basin_medians']) for s in scenarios]
        es = [float(f_sc.loc[s, 'sd_of_basin_medians']) for s in scenarios]
        ax.errorbar(x_sc, ys, yerr=es, fmt=f'{mk}-', ms=5, lw=1.4, capsize=2.5, color=col, label=lbl)
    ax.set_xticks(x_sc)
    ax.set_xticklabels(scen_labels, fontsize=7.5)
    ax.set_ylabel('Median RMSE ↓ (mm/day)')
    ax.set_ylim(1.09, 1.67)
    ax.set_title('(b) Missing-Input Stress Scenarios (S0–S4)', pad=8)
    ax.legend(fontsize=7.4, loc='upper left', ncol=2)
    ax.grid(alpha=0.28, lw=0.6)

    ax = axes[2]
    h_df = reg_df[
        reg_df['source_table'].str.startswith('H/')
        & (reg_df['scope'] == 'common_source_all')
        & (reg_df['metric'] == 'NRMSE_sigma')
    ]
    leads = list(range(1, 8))
    pers_h = h_df[h_df['family'] == 'Persistence_qmax'].set_index('lead')
    ax.plot(
        leads,
        [float(pers_h.loc[l, 'mean_of_basin_medians']) for l in leads],
        'k--',
        lw=1.4,
        label='Persistence (qmax)',
    )
    h_specs = [
        ('SF_lstm_L2_x1_lr1e-3_Hgefs', 'LSTM Hgefs', OKABE_ITO['blue'], 'o-'),
        ('SF_mamba_L2_x1_lr1e-3_Hgefs', 'Mamba Hgefs', OKABE_ITO['purple'], 's-'),
        ('SF_lstm_L2_x1_lr1e-3_Hhybrid', 'LSTM Hhybrid', OKABE_ITO['sky'], '^:'),
        ('SF_mamba_L2_x1_lr1e-3_Hhybrid', 'Mamba Hhybrid', OKABE_ITO['vermilion'], 'D:'),
    ]
    for fam, lbl, col, fmt in h_specs:
        sub_h = h_df[h_df['family'] == fam].set_index('lead')
        ys = [float(sub_h.loc[l, 'mean_of_basin_medians']) for l in leads]
        es = [float(sub_h.loc[l, 'sd_of_basin_medians']) for l in leads]
        ax.errorbar(leads, ys, yerr=es, fmt=fmt, ms=5, lw=1.4, capsize=2.5, color=col, label=lbl)
    ax.set_xticks(leads)
    ax.set_xlabel('Lead time (days)')
    ax.set_ylabel('Median $\\mathrm{NRMSE}_\\sigma$ ↓')
    ax.set_title('(c) Multi-Lead Error Growth (H, Leads 1–7)', pad=8)
    ax.legend(fontsize=7.3, loc='lower right')
    ax.grid(alpha=0.28, lw=0.6)

    fig.suptitle(
        'Regression Performance Across C2 Backbones, Missing-Input Scenarios, and Multi-Lead Horizons (mean ± SD, Test 2014–2017)',
        fontsize=11.3,
        fontweight='bold',
        y=1.02,
    )
    fig.tight_layout()
    targets = out_targets or [
        REG_FIG_DIR / 'Reg_02_Backbone_And_Robustness_Regression.png',
    ]
    return _save_fig(fig, targets)


def plot_fig03_seed111_era5l_diagnostic(out_targets: list[Path] | None = None) -> list[Path]:
    """Preliminary Seed 111 without-ERA5-Land diagnostic (kept for provenance)."""
    _configure_style()
    abl_paths = sorted((ABL_DIR / 'downloads' / '18_ABL_without_era5l_Seed111').rglob('test_metrics.csv'))
    if len(abl_paths) != 1:
        raise FileNotFoundError(f'Expected 1 test_metrics.csv for Seed 111 ERA5L, found {abl_paths}')

    ev = pd.read_csv(EVAL_PER_BASIN_CSV)
    full = ev[(ev['run'] == 'SeqLSTM_Q_B3_P10S12_seed111') & (ev['scope'] == 'native')][['basin_id', 'NSE']].copy()
    full['basin_id'] = full['basin_id'].astype(int)
    abl = pd.read_csv(abl_paths[0]).rename(columns={'basin': 'basin_id', 'NSE': 'NSE_abl'})[['basin_id', 'NSE_abl']]
    abl['basin_id'] = abl['basin_id'].astype(int)
    attrs = pd.read_csv(ATTR_CSV, sep=';')[['ID', 'p_mean', 'arid_1', 'frac_snow']].rename(columns={'ID': 'basin_id'})
    attrs['basin_id'] = attrs['basin_id'].astype(int)

    merged = full.merge(abl, on='basin_id', how='inner').merge(attrs, on='basin_id', how='inner')
    merged['dNSE'] = merged['NSE_abl'] - merged['NSE']
    valid = merged['dNSE'].dropna().to_numpy()
    n_imp, n_deg = int((valid > 0).sum()), int((valid <= 0).sum())
    med_d = float(np.median(valid))
    q25, q75 = float(np.quantile(valid, 0.25)), float(np.quantile(valid, 0.75))
    rho_p, p_p = spearmanr(merged['p_mean'], merged['dNSE'], nan_policy='omit')
    rho_a, p_a = spearmanr(merged['arid_1'], merged['dNSE'], nan_policy='omit')
    rho_s, p_s = spearmanr(merged['frac_snow'], merged['dNSE'], nan_policy='omit')

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0))
    ax = axes[0]
    lo, hi = -0.08, 0.08
    n_out = int(((valid < lo) | (valid > hi)).sum())
    ax.axvspan(q25, q75, color=OKABE_ITO['sky'], alpha=0.22, label=f'IQR [{q25:+.4f}, {q75:+.4f}]')
    ax.hist(np.clip(valid, lo, hi), bins=np.linspace(lo, hi, 33), color=OKABE_ITO['blue'], edgecolor='white', lw=0.6, alpha=0.85)
    ax.axvline(0.0, color=OKABE_ITO['black'], ls='--', lw=1.2, label='Zero baseline')
    ax.axvline(med_d, color=OKABE_ITO['vermilion'], ls='-', lw=1.8, label=f'Median ΔNSE = {med_d:+.4f}')
    ax.set_xlabel('ΔNSE = NSE(without ERA5-Land) − NSE(full)')
    ax.set_ylabel('Number of basins')
    ax.set_title('(a) Basin ΔNSE Distribution (clipped to ±0.08)', pad=8)
    ax.text(
        0.03, 0.96, f'Improved (>0): {n_imp}/451\nDegraded (≤0): {n_deg}/451\nClipped edges: {n_out}',
        transform=ax.transAxes, va='top', fontsize=7.8, bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#CCCCCC'),
    )
    ax.legend(loc='upper right', fontsize=7.5)
    ax.grid(alpha=0.22, lw=0.6)

    for ax_i, col, title, rho, pv, extra in [
        (axes[1], 'p_mean', '(b) Effect vs Precipitation (p_mean)', rho_p, p_p, f'frac_snow ρ={rho_s:+.4f} (p={p_s:.2f})'),
        (axes[2], 'arid_1', '(c) Effect vs Aridity Index (PET/P)', rho_a, p_a, ''),
    ]:
        ax_i.axhline(0.0, color='#666666', ls='--', lw=1.0)
        ax_i.scatter(merged[col], merged['dNSE'], s=14, alpha=0.45, color=OKABE_ITO['blue'], edgecolors='none')
        cx, my, bq25, bq75 = _quantile_binned_median(merged[col].to_numpy(), merged['dNSE'].to_numpy())
        ax_i.fill_between(cx, bq25, bq75, color=OKABE_ITO['vermilion'], alpha=0.16, label='Decile IQR')
        ax_i.plot(cx, my, 'o-', color=OKABE_ITO['vermilion'], lw=1.8, ms=4.5, label='Decile median')
        ax_i.set_ylim(-0.085, 0.085)
        ax_i.set_xlabel(col)
        ax_i.set_ylabel('ΔNSE (without ERA5-Land − full)')
        ax_i.set_title(title, pad=8)
        txt = f'Spearman ρ = {rho:+.4f}\np = {pv:.2e}' + (f'\n{extra}' if extra else '')
        ax_i.text(0.97, 0.96, txt, transform=ax_i.transAxes, ha='right', va='top', fontsize=7.8,
                  bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#CCCCCC'))
        ax_i.legend(loc='lower left', fontsize=7.5)
        ax_i.grid(alpha=0.22, lw=0.6)

    fig.suptitle('Single-Seed Diagnostic: Removing ERA5-Land (Seed 111, native N = 451)', fontsize=11.0, fontweight='bold', y=1.03)
    fig.tight_layout()
    return _save_fig(fig, out_targets or [ABL_FIG_DIR / 'ABL_05_Seed111_ERA5L_Diagnostic.png'])


def plot_fig04_ablation_comparison(
    summary_df: pd.DataFrame,
    out_targets: list[Path],
    title: str = 'Five-Source Input Ablation: Retrain vs Inference-Only Impact (B* = B3 P10S12, 3 seeds, Common Test Mask)',
) -> list[Path]:
    """Fig 03 (full) / 04a (partial): 2x2 grouped bar chart comparing 5 sources across NSE, RMSE, NRMSE_sigma, Cosine."""
    _configure_style()
    source_order = [
        ('q', 'Without Q\n(qmean, qmax)'),
        ('mswep', 'Without\nMSWEP'),
        ('eobs', 'Without\nE-OBS'),
        ('gleam', 'Without\nGLEAM'),
        ('era5l', 'Without\nERA5-Land'),
    ]
    modes = [m for m in ('retrain', 'inference_only') if m in set(summary_df['experiment_type'])]
    metrics = [
        ('delta_NSE', '(a) ΔNSE (ablated − full)  [negative = hurt]'),
        ('delta_RMSE', '(b) ΔRMSE (mm/day, ablated − full)  [positive = hurt]'),
        ('delta_NRMSE_sigma', '(c) ΔNRMSE$_\\sigma$ (ablated − full)  [positive = hurt]'),
        ('delta_Cosine_similarity', '(d) ΔCosine similarity (ablated − full)  [negative = hurt]'),
    ]
    mode_style = {
        'retrain': ('Retrain (3-seed re-trained)', OKABE_ITO['blue']),
        'inference_only': ('Inference-Only (fixed B* weights)', OKABE_ITO['vermilion']),
    }

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 8.6), sharex=True)
    x = np.arange(len(source_order))
    width = 0.37 if len(modes) == 2 else 0.54
    legend_handles = None

    for ax, (m_key, m_title) in zip(axes.flat, metrics):
        ax.axhline(0.0, color='#333333', lw=1.0, ls='--')
        handles_here = []
        for m_idx, exp_type in enumerate(modes):
            lbl, col = mode_style.get(exp_type, (exp_type, OKABE_ITO['teal']))
            offset = (m_idx - 0.5) * width if len(modes) == 2 else 0.0
            sub = summary_df[summary_df['experiment_type'] == exp_type].set_index('source')
            vals = [float(sub.loc[s, f'{m_key}_mean']) for s, _ in source_order]
            sds = [float(sub.loc[s, f'{m_key}_sd']) for s, _ in source_order]
            pvals = [
                float(sub.loc[s, f'{m_key}_p']) if f'{m_key}_p' in sub.columns else np.nan
                for s, _ in source_order
            ]
            bars = ax.bar(x + offset, vals, width=width * 0.88, yerr=sds, capsize=3, color=col, alpha=0.88, label=lbl)
            handles_here.append(bars)
            y_span = max([abs(v) + abs(sd) for v, sd in zip(vals, sds)] + [0.005])
            other_sub = summary_df[summary_df['experiment_type'] == modes[1 - m_idx]].set_index('source') if len(modes) == 2 else None
            for idx_b, (bar, (s_k, _), v, sd, pv) in enumerate(zip(bars, source_order, vals, sds, pvals)):
                star = _sig_stars(pv)
                va = 'bottom' if v >= 0 else 'top'
                extra_stagger = 0.0
                if other_sub is not None and s_k in other_sub.index:
                    v_other = float(other_sub.loc[s_k, f'{m_key}_mean'])
                    sd_other = float(other_sub.loc[s_k, f'{m_key}_sd'])
                    if (v >= 0) == (v_other >= 0) and abs((v + np.sign(v) * sd) - (v_other + np.sign(v_other) * sd_other)) < 0.14 * y_span:
                        if m_idx == 1:
                            extra_stagger = 0.085 * y_span
                pad = (sd + 0.045 * y_span + extra_stagger) * (1 if v >= 0 else -1)
                x_nudge = (-0.025 if m_idx == 0 else +0.025) if len(modes) == 2 else 0.0
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0 + x_nudge,
                    v + pad,
                    f'{v:+.4f}{star}',
                    ha='center',
                    va=va,
                    fontsize=6.7,
                    color='#222222',
                )
        if legend_handles is None:
            legend_handles = handles_here
        ax.set_title(m_title, pad=8)
        ax.grid(axis='y', alpha=0.25, lw=0.6)
        ax.margins(y=0.22)

    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels([lbl for _, lbl in source_order])
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels([lbl for _, lbl in source_order])
    fig.legend(
        handles=legend_handles,
        labels=[mode_style.get(m, (m, ''))[0] for m in modes],
        loc='upper center',
        bbox_to_anchor=(0.5, 0.965),
        ncol=len(modes),
        fontsize=9.0,
    )
    fig.suptitle(title, fontsize=11.5, fontweight='bold', y=1.01)
    fig.text(
        0.5,
        -0.01,
        'Bars: mean ± SD over seeds (111, 222, 333) on unified common mask (N = 451). Paired Wilcoxon + Holm (5 sources): * p<0.05, ** p<0.01, *** p<0.001.',
        ha='center',
        fontsize=8.1,
        color='#555555',
    )
    fig.tight_layout(rect=(0.0, 0.01, 1.0, 0.93))
    return _save_fig(fig, out_targets)


def plot_fig05_basin_distributions_and_q98(
    per_basin_delta: pd.DataFrame,
    q98_summary: pd.DataFrame,
    out_targets: list[Path],
    infer_q98_summary: pd.DataFrame | None = None,
    mode_label: str = 'Retrain',
) -> list[Path]:
    """Fig 04 (full) / 05 (partial): Per-basin ΔNSE distribution across 5 sources & pre-test A1 q98 extreme impact."""
    _configure_style()
    source_order = [('era5l', 'Without ERA5-Land'), ('gleam', 'Without GLEAM'), ('eobs', 'Without E-OBS'), ('mswep', 'Without MSWEP'), ('q', 'Without Q')]

    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.7), gridspec_kw={'width_ratios': [1.22, 1.0]})

    ax = axes[0]
    ax.axvline(0.0, color='#333333', ls='--', lw=1.1)
    data = [per_basin_delta[per_basin_delta['source'] == s]['delta_NSE'].dropna().to_numpy() for s, _ in source_order]
    bp = ax.boxplot(
        data,
        orientation='horizontal',
        patch_artist=True,
        showfliers=False,
        whis=(5, 95),
        widths=0.52,
        medianprops={'color': '#1A1A1A', 'lw': 1.8},
    )
    pal = [OKABE_ITO['teal'], OKABE_ITO['sky'], OKABE_ITO['orange'], OKABE_ITO['purple'], OKABE_ITO['vermilion']]
    for patch, col in zip(bp['boxes'], pal):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)

    w_lo = min(float(np.quantile(arr, 0.05)) for arr in data)
    w_hi = max(float(np.quantile(arr, 0.95)) for arr in data)
    span = max(0.05, w_hi - w_lo)
    ax.set_xlim(min(w_lo - 0.06 * span, -0.04), w_hi + 0.65 * span)
    for idx, arr in enumerate(data, start=1):
        pct_deg = 100.0 * float(np.mean(arr < 0.0))
        med = float(np.median(arr))
        ax.text(
            w_hi + 0.62 * span,
            idx,
            f'med {med:+.4f} | {pct_deg:.1f}% hurt',
            va='center',
            ha='right',
            fontsize=7.6,
            bbox=dict(boxstyle='round,pad=0.22', fc='white', alpha=0.95, ec='#CCCCCC'),
        )
    ax.set_yticks(np.arange(1, len(source_order) + 1))
    ax.set_yticklabels([lbl for _, lbl in source_order])
    ax.set_xlabel(f'ΔNSE = NSE({mode_label} ablated) − NSE(full) across 451 basins')
    ax.set_title(f'(a) Per-Basin ΔNSE Distribution ({mode_label}, 5%–95% whiskers)', pad=8)
    ax.grid(axis='x', alpha=0.25, lw=0.6)

    ax = axes[1]
    q_order = [('full', 'Full B*')] + [(s, lbl.replace('Without ', 'No ')) for s, lbl in reversed(source_order)]
    q_sub = q98_summary.set_index('mode')
    yq = np.arange(len(q_order))
    rmse_vals = [float(q_sub.loc[m, 'q98_RMSE_mean']) for m, _ in q_order]
    rmse_sds = [float(q_sub.loc[m, 'q98_RMSE_sd']) for m, _ in q_order]
    bias_vals = [float(q_sub.loc[m, 'q98_signed_bias_mean']) for m, _ in q_order]
    bias_sds = [float(q_sub.loc[m, 'q98_signed_bias_sd']) for m, _ in q_order]

    ax.barh(yq + 0.18, rmse_vals, height=0.34, xerr=rmse_sds, capsize=2.5, color=OKABE_ITO['blue'], alpha=0.88, label=f'q98 RMSE ({mode_label})')
    ax.barh(yq - 0.18, bias_vals, height=0.34, xerr=bias_sds, capsize=2.5, color=OKABE_ITO['vermilion'], alpha=0.88, label=f'q98 Bias ({mode_label})')

    if infer_q98_summary is not None and not infer_q98_summary.empty:
        iq_sub = infer_q98_summary.set_index('mode')
        i_rmse = [float(iq_sub.loc[m, 'q98_RMSE_mean']) if m in iq_sub.index else np.nan for m, _ in q_order]
        i_bias = [float(iq_sub.loc[m, 'q98_signed_bias_mean']) if m in iq_sub.index else np.nan for m, _ in q_order]
        ax.scatter(i_rmse, yq + 0.18, marker='D', s=28, facecolors='white', edgecolors=OKABE_ITO['black'], lw=1.1, zorder=5, label='Inference-Only ref.')
        ax.scatter(i_bias, yq - 0.18, marker='D', s=28, facecolors='white', edgecolors=OKABE_ITO['black'], lw=1.1, zorder=5)

    ax.axvline(0.0, color='#333333', lw=0.9)
    ax.set_yticks(yq)
    ax.set_yticklabels([lbl for _, lbl in q_order])
    ax.set_xlabel('Extreme High-Flow Error (mm/day, obs ≥ A1 pre-test q98)')
    ax.set_title('(b) Extreme High-Flow Tail Performance (obs ≥ q98)', pad=8)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.8)
    ax.grid(axis='x', alpha=0.25, lw=0.6)

    fig.suptitle(
        'Basin-Level Sensitivity and Pre-Test A1 q98 High-Flow Tail Impact Under Source Ablation',
        fontsize=11.4,
        fontweight='bold',
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig(fig, out_targets)


def plot_fig05_hydro_mechanisms(hydro_df: pd.DataFrame, out_targets: list[Path]) -> list[Path]:
    """Fig 05: Spearman rho heatmap between 5-source retrain delta NSE and 12 LamaH-CE attributes."""
    _configure_style()
    sub = hydro_df[hydro_df['experiment_type'] == 'retrain'].copy()
    if sub.empty:
        sub = hydro_df.copy()
    sources = ['q', 'mswep', 'eobs', 'gleam', 'era5l']
    attribs = [a for a in ATTRIB_LABELS if a in set(sub['attribute'])]

    mat = np.full((len(sources), len(attribs)), np.nan)
    pmat = np.full((len(sources), len(attribs)), np.nan)
    idx_sub = sub.set_index(['source', 'attribute'])
    for i, s in enumerate(sources):
        for j, a in enumerate(attribs):
            if (s, a) in idx_sub.index:
                mat[i, j] = float(idx_sub.loc[(s, a), 'spearman_rho_delta_nse'])
                pmat[i, j] = float(idx_sub.loc[(s, a), 'p_holm_within_source'])

    vlim = max(0.35, float(np.ceil(np.nanmax(np.abs(mat)) * 10.0) / 10.0))
    fig, ax = plt.subplots(figsize=(15.0, 5.2))
    im = ax.imshow(mat, cmap='coolwarm', vmin=-vlim, vmax=vlim, aspect='auto')
    cbar = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.92)
    cbar.set_label('Spearman ρ(attribute, ΔNSE)  [negative = attribute amplifies drop]', fontsize=8.8)

    for i in range(len(sources)):
        for j in range(len(attribs)):
            val = mat[i, j]
            pv = pmat[i, j]
            if np.isfinite(val):
                star = '**' if pv < 0.001 else ('*' if pv < 0.05 else '')
                txt_col = 'white' if abs(val) > 0.62 * vlim else '#1A1A1A'
                ax.text(j, i, f'{val:+.2f}{star}', ha='center', va='center', fontsize=8.0, fontweight='bold' if star else 'normal', color=txt_col)

    ax.set_xticks(np.arange(len(attribs)))
    ax.set_xticklabels([ATTRIB_LABELS[a] for a in attribs], rotation=28, ha='right', fontsize=8.6)
    ax.set_yticks(np.arange(len(sources)))
    ax.set_yticklabels([f'Without {SOURCE_DISPLAY[s]}' for s in sources], fontsize=9.0)
    ax.spines['top'].set_visible(True)
    ax.spines['right'].set_visible(True)
    ax.set_title(
        'Physical Attribution of Source Importance: Spearman ρ(Catchment Attribute, Retrain ΔNSE) Across 451 Basins',
        pad=10,
        fontsize=11.0,
    )
    fig.text(
        0.5,
        -0.03,
        'Holm-Bonferroni adjusted across 12 attributes per source: * p_holm < 0.05, ** p_holm < 0.001. Negative ρ means higher attribute -> larger NSE loss.',
        ha='center',
        fontsize=8.2,
        color='#555555',
    )
    fig.tight_layout()
    return _save_fig(fig, out_targets)


def plot_fig06_learning_curves(
    curves_df: pd.DataFrame,
    fam_df: pd.DataFrame,
    out_targets: list[Path],
) -> list[Path]:
    """Fig 06: 2x3 30-epoch 3-seed val/test NSE learning bands & retrain-vs-inference recovery summary."""
    _configure_style()
    sources = ['q', 'mswep', 'eobs', 'gleam', 'era5l']
    nse_fam = fam_df[fam_df['metric'] == 'NSE'].set_index(['experiment_type', 'source'])
    full_nse = float(nse_fam.loc[('full_replay', 'full'), 'mean_of_basin_medians'])

    fig, axes = plt.subplots(2, 3, figsize=(15.8, 8.6))
    for panel_idx, (ax, s) in enumerate(zip(axes.flat[:5], sources)):
        sub = curves_df[curves_df['source'] == s]
        grp = sub.groupby('epoch', as_index=True).agg(
            val_m=('val_nse_median', 'mean'),
            val_s=('val_nse_median', 'std'),
            test_m=('test_nse_median', 'mean'),
            test_s=('test_nse_median', 'std'),
        )
        ep = grp.index.to_numpy()
        ax.fill_between(ep, grp['val_m'] - grp['val_s'], grp['val_m'] + grp['val_s'], color=OKABE_ITO['blue'], alpha=0.16)
        ax.plot(ep, grp['val_m'], '-', color=OKABE_ITO['blue'], lw=1.7, label='Val NSE (mean ± SD)')
        test_pts = sub.dropna(subset=['test_nse_median'])
        n_test_ep = int(grp['test_m'].notna().sum())
        if n_test_ep >= 10:
            ax.fill_between(ep, grp['test_m'] - grp['test_s'], grp['test_m'] + grp['test_s'], color=OKABE_ITO['teal'], alpha=0.18)
            ax.plot(ep, grp['test_m'], '-', color=OKABE_ITO['teal'], lw=1.7, label='Test NSE (mean ± SD)')
        elif not test_pts.empty:
            ax.scatter(
                test_pts['epoch'],
                test_pts['test_nse_median'],
                marker='D',
                s=34,
                color=OKABE_ITO['teal'],
                edgecolors='#1A1A1A',
                linewidths=0.6,
                zorder=5,
                label='Test NSE (best ckpt / seed)',
            )

        ax.axhline(full_nse, color='#222222', ls='--', lw=1.1, label=f'Full B* Test ({full_nse:.4f})')
        inf_nse = float(nse_fam.loc[('inference_only', s), 'mean_of_basin_medians']) if ('inference_only', s) in nse_fam.index else np.nan
        if np.isfinite(inf_nse):
            ax.axhline(inf_nse, color=OKABE_ITO['vermilion'], ls=':', lw=1.4, label=f'Infer-Only ({inf_nse:.4f})')

        ax.set_title(f'({chr(97 + panel_idx)}) Without {SOURCE_DISPLAY[s]}', pad=7)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Median NSE')
        ax.set_xlim(1, 30)
        lo_candidates = [0.50]
        if not test_pts.empty:
            lo_candidates.append(float(test_pts['test_nse_median'].min()) - 0.025)
        if np.isfinite(inf_nse):
            lo_candidates.append(inf_nse - 0.03)
        ax.set_ylim(min(lo_candidates), 0.80)
        ax.grid(alpha=0.25, lw=0.6)
        if panel_idx in (0, 2):
            handles_p, labels_p = ax.get_legend_handles_labels()
            if panel_idx == 2:
                # Avoid duplicate legend except adding missing continuous Test NSE entry if panel 0 only had best-ckpt stars
                pass
            ax.legend(loc='lower right', fontsize=7.0)

    # Panel (f): Recovery summary (Inference-Only -> Retrain -> Full B*)
    ax = axes.flat[5]
    y_s = np.arange(len(sources))
    ax.axvline(full_nse, color='#222222', ls='--', lw=1.2, label=f'Full B* ({full_nse:.4f})')
    inf_vals = [float(nse_fam.loc[('inference_only', s), 'mean_of_basin_medians']) for s in sources]
    ret_vals = [float(nse_fam.loc[('retrain', s), 'mean_of_basin_medians']) for s in sources]
    ret_sds = [float(nse_fam.loc[('retrain', s), 'sd_of_basin_medians']) for s in sources]

    for y, iv, rv, rsd in zip(y_s, inf_vals, ret_vals, ret_sds):
        arrow_col = OKABE_ITO['teal'] if rv >= iv else OKABE_ITO['orange']
        ax.plot([iv, rv], [y, y], '-', color='#888888', lw=2.0, zorder=2)
        ax.annotate('', xy=(rv, y), xytext=(iv, y), arrowprops=dict(arrowstyle='->', color=arrow_col, lw=1.6), zorder=3)
    ax.scatter(inf_vals, y_s, s=55, color=OKABE_ITO['vermilion'], marker='o', zorder=4, label='Inference-Only')
    ax.errorbar(ret_vals, y_s, xerr=ret_sds, fmt='s', ms=6.8, color=OKABE_ITO['blue'], ecolor=OKABE_ITO['blue'], capsize=3, zorder=5, label='Retrained (3-seed)')

    for y, iv, rv, rsd in zip(y_s, inf_vals, ret_vals, ret_sds):
        drop_inf = full_nse - iv
        rec = rv - iv
        pct = 100.0 * rec / drop_inf if drop_inf > 0.002 else np.nan
        txt = f'{rv:.4f}' + (f' (+{pct:.0f}% rec.)' if np.isfinite(pct) else f' (Δ{rec:+.4f})')
        right_edge = max(iv, rv + (rsd if np.isfinite(rsd) else 0.0))
        ax.text(right_edge + 0.004, y, txt, va='center', ha='left', fontsize=7.2, color='#222222')

    ax.set_yticks(y_s)
    ax.set_yticklabels([f'No {SOURCE_DISPLAY[s]}' for s in sources])
    lo_x = min(inf_vals + ret_vals) - 0.025
    ax.set_xlim(lo_x, full_nse + 0.098)
    ax.set_xlabel('Test Median NSE ↑')
    ax.set_title('(f) Weight-Adaptation Recovery (Infer -> Retrain)', pad=7)
    ax.legend(loc='upper left', fontsize=7.3)
    ax.grid(alpha=0.25, lw=0.6)

    fig.suptitle(
        'Retraining Learning Dynamics (30 Epochs, 3 Seeds) & Weight-Adaptation Recovery vs Inference-Only Ablation',
        fontsize=11.4,
        fontweight='bold',
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig(fig, out_targets)


def build_ablation_comparison_df(fam_df: pd.DataFrame, paired_df: pd.DataFrame) -> pd.DataFrame:
    """Reshape long Source_Ablation_Evaluate tables into Fig 03 comparison table."""
    rows = []
    for exp_type in ('retrain', 'inference_only'):
        sub_f = fam_df[fam_df['experiment_type'] == exp_type]
        if sub_f.empty:
            continue
        sub_p = paired_df[paired_df['experiment_type'] == exp_type].set_index(['source', 'metric'])
        f_idx = sub_f.set_index(['source', 'metric'])
        for s in ['q', 'mswep', 'eobs', 'gleam', 'era5l']:
            if (s, 'NSE') not in f_idx.index:
                continue
            row = {'experiment_type': exp_type, 'source': s}
            for mk in ('NSE', 'RMSE', 'NRMSE_sigma', 'Cosine_similarity'):
                row[f'delta_{mk}_mean'] = float(f_idx.loc[(s, mk), 'mean_delta_vs_full'])
                row[f'delta_{mk}_sd'] = float(f_idx.loc[(s, mk), 'sd_delta_vs_full'])
                row[f'delta_{mk}_p'] = float(sub_p.loc[(s, mk), 'p_holm']) if (s, mk) in sub_p.index else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def render_full_suite(tables_dir: Path = ABL_TABLES_DIR, allow_partial: bool = False) -> list[Path]:
    """Render all 6 final 300-DPI figures to Workspace/ and Document/07_Report/Local/figures/."""
    checks_path = tables_dir / 'Ablation_evaluation_checks.json'
    if not allow_partial:
        if not checks_path.exists():
            raise FileNotFoundError(f'Missing {checks_path}; run Source_Ablation_Evaluate.py first')
        checks = json.loads(checks_path.read_text(encoding='utf-8'))
        if not checks.get('complete_15_of_15', False):
            raise RuntimeError(f'Strict --full-suite requires complete_15_of_15 == True, got {checks}')
    saved: list[Path] = []
    reg_df = pd.read_csv(_resolve_reg_csv())
    saved.extend(plot_fig01_input_progression(reg_df))
    saved.extend(plot_fig02_backbone_and_robustness(reg_df))

    fam_df = pd.read_csv(tables_dir / 'Ablation_family_summary.csv')
    paired_df = pd.read_csv(tables_dir / 'Ablation_paired_wilcoxon_holm.csv')
    pb_df = pd.read_csv(tables_dir / 'Ablation_per_basin.csv')
    hydro_df = pd.read_csv(tables_dir / 'Ablation_hydrological_spearman.csv')
    curves_df = pd.read_csv(tables_dir / 'Ablation_learning_curves.csv')

    comp_df = build_ablation_comparison_df(fam_df, paired_df)
    saved.extend(
        plot_fig04_ablation_comparison(
            comp_df,
            [ABL_FIG_DIR / 'ABL_01_Retrain_vs_Inference.png'],
        )
    )

    # Fig 04: Per-basin retrain ΔNSE vs full_replay + pre-test q98 comparison
    full_pb = pb_df[pb_df['experiment_type'] == 'full_replay'][['seed', 'basin_id', 'NSE']].rename(columns={'NSE': 'full_NSE'})
    ret_pb = pb_df[pb_df['experiment_type'] == 'retrain'][['source', 'seed', 'basin_id', 'NSE']].merge(full_pb, on=['seed', 'basin_id'])
    ret_pb['delta_NSE'] = ret_pb['NSE'] - ret_pb['full_NSE']
    basin_delta = ret_pb.groupby(['source', 'basin_id'], as_index=False)['delta_NSE'].mean()

    def _q98_tbl(exp_type: str) -> pd.DataFrame:
        rows = []
        base = fam_df[(fam_df['experiment_type'] == 'full_replay')].set_index('metric')
        rows.append({
            'mode': 'full',
            'q98_RMSE_mean': float(base.loc['q98_RMSE', 'mean_of_basin_medians']),
            'q98_RMSE_sd': float(base.loc['q98_RMSE', 'sd_of_basin_medians']),
            'q98_signed_bias_mean': float(base.loc['q98_signed_bias', 'mean_of_basin_medians']),
            'q98_signed_bias_sd': float(base.loc['q98_signed_bias', 'sd_of_basin_medians']),
        })
        sub = fam_df[fam_df['experiment_type'] == exp_type].set_index(['source', 'metric'])
        for s in ['q', 'mswep', 'eobs', 'gleam', 'era5l']:
            rows.append({
                'mode': s,
                'q98_RMSE_mean': float(sub.loc[(s, 'q98_RMSE'), 'mean_of_basin_medians']),
                'q98_RMSE_sd': float(sub.loc[(s, 'q98_RMSE'), 'sd_of_basin_medians']),
                'q98_signed_bias_mean': float(sub.loc[(s, 'q98_signed_bias'), 'mean_of_basin_medians']),
                'q98_signed_bias_sd': float(sub.loc[(s, 'q98_signed_bias'), 'sd_of_basin_medians']),
            })
        return pd.DataFrame(rows)

    saved.extend(
        plot_fig05_basin_distributions_and_q98(
            basin_delta,
            _q98_tbl('retrain'),
            [ABL_FIG_DIR / 'ABL_02_Basin_And_Q98.png'],
            infer_q98_summary=_q98_tbl('inference_only'),
            mode_label='Retrain',
        )
    )
    saved.extend(
        plot_fig05_hydro_mechanisms(
            hydro_df,
            [ABL_FIG_DIR / 'ABL_03_Hydro_Mechanisms.png'],
        )
    )
    saved.extend(
        plot_fig06_learning_curves(
            curves_df,
            fam_df,
            [ABL_FIG_DIR / 'ABL_04_Learning_Curves.png'],
        )
    )
    return saved


def _run_synthetic_ablation_tests(test_dir: Path) -> list[Path]:
    test_dir.mkdir(parents=True, exist_ok=True)
    sources = ['q', 'mswep', 'eobs', 'gleam', 'era5l']
    rng = np.random.default_rng(123)
    sum_rows = []
    for exp_type, scale in [('inference_only', 1.25), ('retrain', 0.85)]:
        bases = {'q': -0.095, 'mswep': -0.024, 'eobs': -0.015, 'gleam': -0.008, 'era5l': -0.004}
        for s in sources:
            dn = bases[s] * scale
            sum_rows.append({
                'experiment_type': exp_type,
                'source': s,
                'delta_NSE_mean': dn,
                'delta_NSE_sd': abs(dn) * 0.08 + 0.002,
                'delta_NSE_p': 1e-6 if abs(dn) > 0.01 else 0.04,
                'delta_RMSE_mean': -dn * 2.1,
                'delta_RMSE_sd': abs(dn) * 0.18 + 0.004,
                'delta_RMSE_p': 1e-5 if abs(dn) > 0.01 else 0.03,
                'delta_NRMSE_sigma_mean': -dn * 0.9,
                'delta_NRMSE_sigma_sd': abs(dn) * 0.07 + 0.002,
                'delta_NRMSE_sigma_p': 1e-5 if abs(dn) > 0.01 else 0.04,
                'delta_Cosine_similarity_mean': dn * 0.35,
                'delta_Cosine_similarity_sd': abs(dn) * 0.03 + 0.001,
                'delta_Cosine_similarity_p': 1e-4 if abs(dn) > 0.01 else 0.12,
            })
    p3 = plot_fig04_ablation_comparison(pd.DataFrame(sum_rows), [test_dir / 'Fig_03_TEST.png'])
    basin_rows = [{'source': s, 'delta_NSE': float(v)} for s, mu in {'q': -0.09, 'mswep': -0.02, 'eobs': -0.012, 'gleam': -0.006, 'era5l': -0.003}.items() for v in rng.normal(mu, 0.025, 451)]
    q98_rows = [
        {'mode': m, 'q98_RMSE_mean': 3.4 + i * 0.12, 'q98_RMSE_sd': 0.05, 'q98_signed_bias_mean': -0.85 - i * 0.1, 'q98_signed_bias_sd': 0.06}
        for i, m in enumerate(['full', 'era5l', 'gleam', 'eobs', 'mswep', 'q'])
    ]
    p4 = plot_fig05_basin_distributions_and_q98(pd.DataFrame(basin_rows), pd.DataFrame(q98_rows), [test_dir / 'Fig_04_TEST.png'])
    return p3 + p4


def render_available_ablation_plots() -> list[Path]:
    """Render Fig 04a / Fig 05 from downloaded InferenceOnly before all 15 retrains complete."""
    saved: list[Path] = []
    infer_dir = ABL_DIR / 'downloads' / '18_ABL_InferenceOnly' / 'abl_infer_output'
    if not (infer_dir / 'inference_ablation_family_summary.csv').is_file():
        return saved
    fam = pd.read_csv(infer_dir / 'inference_ablation_family_summary.csv')
    paired = pd.read_csv(infer_dir / 'inference_ablation_paired_deltas.csv')
    pb = pd.read_csv(infer_dir / 'inference_ablation_per_basin.csv')
    sources = ['q', 'mswep', 'eobs', 'gleam', 'era5l']
    rows = []
    for s in sources:
        sub_p = paired[paired['mode'] == f'without_{s}']
        rows.append({
            'experiment_type': 'inference_only',
            'source': s,
            'delta_NSE_mean': float(sub_p['delta_NSE_median'].mean()),
            'delta_NSE_sd': float(sub_p['delta_NSE_median'].std(ddof=1)),
            'delta_NSE_p': float(sub_p['wilcoxon_p_delta_nse'].median()),
            'delta_RMSE_mean': float(sub_p['delta_RMSE_median'].mean()),
            'delta_RMSE_sd': float(sub_p['delta_RMSE_median'].std(ddof=1)),
            'delta_NRMSE_sigma_mean': float(sub_p['delta_NRMSE_sigma_median'].mean()),
            'delta_NRMSE_sigma_sd': float(sub_p['delta_NRMSE_sigma_median'].std(ddof=1)),
            'delta_Cosine_similarity_mean': float(sub_p['delta_Cosine_median'].mean()),
            'delta_Cosine_similarity_sd': float(sub_p['delta_Cosine_median'].std(ddof=1)),
        })
    saved.extend(
        plot_fig04_ablation_comparison(
            pd.DataFrame(rows),
            [ABL_FIG_DIR / 'Fig_04a_InferenceOnly_5Sources.png'],
            title='Five-Source Inference-Only Ablation on Fixed B* Checkpoints (3 seeds, Common Test Mask)',
        )
    )
    full_pb = pb[pb['mode'] == 'full_replay'][['seed', 'basin', 'NSE']].rename(columns={'NSE': 'full_NSE'})
    basin_deltas = []
    for s in sources:
        abl_pb = pb[pb['mode'] == f'without_{s}'][['seed', 'basin', 'NSE']].merge(full_pb, on=['seed', 'basin'])
        abl_pb['delta_NSE'] = abl_pb['NSE'] - abl_pb['full_NSE']
        mean_b = abl_pb.groupby('basin')['delta_NSE'].mean().reset_index()
        mean_b['source'] = s
        basin_deltas.append(mean_b[['source', 'delta_NSE']])
    q98_rows = []
    for mode_key, out_key in [('full_replay', 'full')] + [(f'without_{s}', s) for s in sources]:
        row = fam[fam['mode'] == mode_key].iloc[0]
        q98_rows.append({
            'mode': out_key,
            'q98_RMSE_mean': float(row['q98_RMSE_median_mean3']),
            'q98_RMSE_sd': float(row['q98_RMSE_median_sd3']),
            'q98_signed_bias_mean': float(row['q98_signed_bias_median_mean3']),
            'q98_signed_bias_sd': float(row['q98_signed_bias_median_sd3']),
        })
    saved.extend(
        plot_fig05_basin_distributions_and_q98(
            pd.concat(basin_deltas, ignore_index=True),
            pd.DataFrame(q98_rows),
            [ABL_FIG_DIR / 'Fig_05_Ablation_Basin_Distributions_And_Q98.png'],
            mode_label='Inference-Only',
        )
    )
    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description='Render publication figures for regression metrics and source ablation')
    parser.add_argument('--existing', action='store_true', help='Render Fig 01, Fig 02, and Seed 111 diagnostic')
    parser.add_argument('--auto', action='store_true', help='Render existing figures plus partial InferenceOnly figures')
    parser.add_argument('--full-suite', action='store_true', help='Render all 6 final 300-DPI figures from complete tables')
    parser.add_argument('--allow-partial', action='store_true', help='Allow --full-suite on partial evaluation tables')
    parser.add_argument('--tables-dir', type=Path, default=ABL_TABLES_DIR)
    parser.add_argument('--test-ablation-plots', type=Path, default=None, help='Render synthetic Fig 03/04 tests into this folder')
    args = parser.parse_args()

    if not any((args.existing, args.auto, args.full_suite, args.test_ablation_plots is not None)):
        args.existing = True

    outputs: list[Path] = []
    if args.full_suite:
        outputs.extend(render_full_suite(args.tables_dir, allow_partial=args.allow_partial))
    else:
        if args.existing or args.auto:
            reg_df = pd.read_csv(_resolve_reg_csv())
            outputs.extend(plot_fig01_input_progression(reg_df))
            outputs.extend(plot_fig02_backbone_and_robustness(reg_df))
            outputs.extend(plot_fig03_seed111_era5l_diagnostic())
        if args.auto:
            outputs.extend(render_available_ablation_plots())
    if args.test_ablation_plots is not None:
        outputs.extend(_run_synthetic_ablation_tests(args.test_ablation_plots))

    for p in outputs:
        print('RENDERED:', p)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
