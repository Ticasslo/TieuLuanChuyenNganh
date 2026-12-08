"""Render 300-DPI Okabe-Ito publication figures for Backward Component Ablation (LOCO)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOCO_DIR = ROOT / 'Workspace' / '05_Training' / '19_Component_Ablation'
TABLES_DIR = LOCO_DIR / 'Tables'
FIG_DIR = LOCO_DIR / 'Figures'

OKABE_ITO = {
    'blue': '#0072B2',
    'vermilion': '#D55E00',
    'teal': '#009E73',
    'orange': '#E69F00',
    'purple': '#CC79A7',
    'sky': '#56B4E9',
    'black': '#1A1A1A',
    'grey': '#6E6E6E',
}

VARIANT_ORDER = (
    'full_bstar',
    'no_masking',
    'old_filter',
    'input_replacing',
    'no_qmax',
    'no_unit_conv',
)

VARIANT_LABEL = {
    'full_bstar': 'Full B* (P10S12)',
    'no_masking': 'w/o Source Masking (B2)',
    'old_filter': 'w/o Fixed Sample Filter',
    'input_replacing': 'w/o Per-Src Masked Mean (Input Repl.)',
    'no_qmax': 'w/o Past qmax',
    'no_unit_conv': 'w/o Unit Conv (Q in m³/s)',
}

VARIANT_COLOR = {
    'full_bstar': OKABE_ITO['black'],
    'no_masking': OKABE_ITO['teal'],
    'old_filter': OKABE_ITO['sky'],
    'input_replacing': OKABE_ITO['orange'],
    'no_qmax': OKABE_ITO['blue'],
    'no_unit_conv': OKABE_ITO['vermilion'],
}

VARIANT_MARKER = {
    'full_bstar': 'o',
    'no_masking': 's',
    'old_filter': '^',
    'input_replacing': 'D',
    'no_qmax': 'v',
    'no_unit_conv': 'P',
}

SCENARIOS = ('S0', 'S1_Q1', 'S1_Q3', 'S1_Q7', 'S2', 'S3', 'S4')
SCEN_LABELS = [
    'S0\nFull',
    'S1_Q1\n1d Q-gap',
    'S1_Q3\n3d Q-gap',
    'S1_Q7\n7d Q-gap',
    'S2\nNo Q',
    'S3\nMet Lag',
    'S4\nQ1+Met',
]


def _configure_style() -> None:
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9.5,
        'axes.titlesize': 10.6,
        'axes.titleweight': 'bold',
        'axes.labelsize': 9.2,
        'axes.edgecolor': '#333333',
        'axes.linewidth': 0.8,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'legend.frameon': True,
        'legend.framealpha': 0.94,
        'legend.edgecolor': '#CCCCCC',
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
    })


def _save_fig(fig: plt.Figure, targets: list[Path]) -> list[Path]:
    saved = []
    for p in targets:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300, bbox_inches='tight', facecolor='white')
        saved.append(p)
    plt.close(fig)
    return saved


def _sig_stars(p: float) -> str:
    if not np.isfinite(p):
        return ''
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return ''


def plot_fig01_s0_vs_scenarios(
    fam_df: pd.DataFrame,
    rob_sum: pd.DataFrame,
    paired_df: pd.DataFrame,
    out_targets: list[Path],
) -> list[Path]:
    """Fig 01: Panel (a) delta NSE vs Full B* on Test S0 vs S1-S4 balanced; (b) NSE S0-S4 trajectory; (c) RMSE S0-S4 trajectory."""
    _configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(18.4, 5.8), gridspec_kw={'width_ratios': [1.22, 1.0, 1.0]})

    # Panel (a): ΔNSE vs Full B* for the 4 architectural components inside the masked regime + explicit callout for B2
    ax = axes[0]
    present_vars = [v for v in VARIANT_ORDER if v in set(fam_df['variant'])]
    masked_abl = [v for v in ('no_unit_conv', 'no_qmax', 'input_replacing', 'old_filter') if v in present_vars]
    y = np.arange(len(masked_abl))
    h = 0.34

    f_s0 = fam_df[(fam_df['scenario'] == 'S0') & (fam_df['metric'] == 'NSE')].set_index('variant')
    r_idx = rob_sum.set_index('variant')
    p_s0 = paired_df[(paired_df['scenario'] == 'S0') & (paired_df['metric'] == 'NSE')].set_index('variant')
    p_bal = paired_df[(paired_df['scenario'] == 'S1_S4_balanced') & (paired_df['metric'] == 'NSE')].set_index('variant')

    if masked_abl:
        v_s0 = [float(f_s0.loc[v, 'mean_delta_vs_full_bstar']) for v in masked_abl]
        e_s0 = [float(f_s0.loc[v, 'sd_delta_vs_full_bstar']) for v in masked_abl]
        v_bal = [float(r_idx.loc[v, 'NSE_S1_S4_balanced_delta_mean']) for v in masked_abl]
        e_bal = [float(r_idx.loc[v, 'NSE_S1_S4_balanced_delta_sd']) for v in masked_abl]

        ax.axvline(0.0, color='#333333', lw=1.0, ls='--')
        ax.barh(y + h / 2, v_s0, height=h * 0.90, xerr=e_s0, capsize=2.5, color=OKABE_ITO['blue'], alpha=0.88, label='Test S0 (Full inputs)')
        ax.barh(y - h / 2, v_bal, height=h * 0.90, xerr=e_bal, capsize=2.5, color=OKABE_ITO['vermilion'], alpha=0.88, label='Test S1–S4 (Missing-input balanced)')

        lo_x = min([v - (e if np.isfinite(e) else 0) for v, e in zip(v_s0 + v_bal, e_s0 + e_bal)] + [-0.018])
        hi_x = max([v + (e if np.isfinite(e) else 0) for v, e in zip(v_s0 + v_bal, e_s0 + e_bal)] + [0.008])
        x_span = max(0.020, hi_x - lo_x)

        for idx, var in enumerate(masked_abl):
            for val, err, dy, p_tbl in (
                (v_s0[idx], e_s0[idx], +h / 2, p_s0),
                (v_bal[idx], e_bal[idx], -h / 2, p_bal),
            ):
                pv = float(p_tbl.loc[var, 'p_holm']) if var in p_tbl.index else np.nan
                star = _sig_stars(pv)
                e_pad = err if np.isfinite(err) else 0.0
                if val >= 0:
                    ax.text(val + e_pad + 0.018 * x_span, idx + dy, f'{val:+.4f}{star}', va='center', ha='left', fontsize=7.3)
                else:
                    ax.text(val - e_pad - 0.018 * x_span, idx + dy, f'{val:+.4f}{star}', va='center', ha='right', fontsize=7.3)

        ax.set_xlim(lo_x - 0.36 * x_span, hi_x + 0.32 * x_span)
    ax.set_yticks(y)
    ax.set_yticklabels([VARIANT_LABEL[v] for v in masked_abl], fontsize=8.3)
    ax.set_xlabel('Δ Median NSE vs Full B* (ablated − Full B*)')
    ax.set_title('(a) Component Ablation ΔNSE (Masked Regime)', pad=8)
    ax.legend(loc='upper left', fontsize=7.4)
    if 'no_masking' in present_vars:
        b2_s0 = float(f_s0.loc['no_masking', 'mean_delta_vs_full_bstar'])
        b2_bal = float(r_idx.loc['no_masking', 'NSE_S1_S4_balanced_delta_mean'])
        b2_s0_p = _sig_stars(float(p_s0.loc['no_masking', 'p_holm']) if 'no_masking' in p_s0.index else np.nan)
        b2_bal_p = _sig_stars(float(p_bal.loc['no_masking', 'p_holm']) if 'no_masking' in p_bal.index else np.nan)
        ax.text(
            0.03,
            0.04,
            f'Off-scale reference (w/o Source Masking [B2]):\nS0: {b2_s0:+.4f}{b2_s0_p}  |  S1–S4 balanced: {b2_bal:+.4f}{b2_bal_p}',
            transform=ax.transAxes,
            ha='left',
            va='bottom',
            fontsize=7.3,
            bbox=dict(boxstyle='round,pad=0.30', fc='#FFF6EE', ec=OKABE_ITO['teal'], lw=1.0),
        )
    ax.set_ylim(-0.75, len(masked_abl) - 0.35)
    ax.grid(axis='x', alpha=0.25, lw=0.6)

    # Panel (b): Zoomed NSE trajectory across masked-training variants (legible component separation!)
    # Panel (c): Full-scale RMSE trajectory across ALL 6 variants (showing B2 collapse vs masked models)
    x = np.arange(len(SCENARIOS))
    masked_vars = [v for v in VARIANT_ORDER if v in present_vars and v != 'no_masking']
    panel_specs = [
        (axes[1], masked_vars, 'NSE', 'Median NSE ↑', '(b) Masked-Regime NSE Across Scenarios (S0–S4)', 'lower left'),
        (axes[2], present_vars, 'RMSE', 'Median RMSE ↓ (mm/day)', '(c) All 6 Variants RMSE Across Scenarios (S0–S4)', 'upper left'),
    ]
    for ax_p, var_list, mk, ylabel, ptitle, leg_loc in panel_specs:
        sub_m = fam_df[fam_df['metric'] == mk].set_index(['variant', 'scenario'])
        for var in var_list:
            ys = [float(sub_m.loc[(var, s), 'mean_of_basin_medians']) for s in SCENARIOS]
            es = [float(sub_m.loc[(var, s), 'sd_of_basin_medians']) for s in SCENARIOS]
            lw = 2.3 if var == 'full_bstar' else 1.5
            ls = '-' if var != 'no_masking' else '--'
            ax_p.errorbar(
                x,
                ys,
                yerr=es,
                fmt=f'{VARIANT_MARKER[var]}{ls}',
                ms=5.0,
                lw=lw,
                capsize=2.2,
                color=VARIANT_COLOR[var],
                label=VARIANT_LABEL[var],
            )
        ax_p.set_xticks(x)
        ax_p.set_xticklabels(SCEN_LABELS, fontsize=7.6)
        ax_p.set_ylabel(ylabel)
        ax_p.set_title(ptitle, pad=8)
        ax_p.grid(alpha=0.25, lw=0.6)
        ax_p.legend(loc=leg_loc, fontsize=6.9)

    fig.suptitle(
        'Backward Component Ablation (LOCO) on B* = B3 P10S12 (3 Seeds, Unified Test Common Mask, N = 451)',
        fontsize=11.4,
        fontweight='bold',
        y=1.01,
    )
    fig.text(
        0.5,
        -0.015,
        'Paired Wilcoxon + Holm (5 LOCO components vs Full B*): * p<0.05, ** p<0.01, *** p<0.001. Error bars show sample SD over seeds 111, 222, 333.',
        ha='center',
        fontsize=8.0,
        color='#555555',
    )
    fig.tight_layout()
    return _save_fig(fig, out_targets)


def plot_fig02_mechanisms_area_q98(
    area_df: pd.DataFrame,
    fam_df: pd.DataFrame,
    all_pb_df: pd.DataFrame,
    out_targets: list[Path],
) -> list[Path]:
    """Fig 02: (a) Catchment area quartile ΔNSE; (b) pre-test A1 q98 extreme-flow RMSE on S0 & S2; (c) per-basin ΔNSE boxplot."""
    _configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.7), gridspec_kw={'width_ratios': [1.05, 1.05, 1.15]})

    # Panel (a): Area quartile ΔNSE on S0
    ax = axes[0]
    a_s0 = area_df[area_df['scenario'] == 'S0']
    quarts = ['Q1_smallest', 'Q2', 'Q3', 'Q4_largest']
    q_labels = ['Q1\nSmallest', 'Q2', 'Q3', 'Q4\nLargest']
    xq = np.arange(len(quarts))
    ax.axhline(0.0, color='#333333', lw=1.0, ls='--')
    for var in ('no_unit_conv', 'no_qmax', 'input_replacing', 'old_filter', 'no_masking'):
        sub = a_s0[a_s0['variant'] == var].set_index('area_quartile')
        if sub.empty:
            continue
        ys = [float(sub.loc[q, 'delta_NSE_vs_full_median']) for q in quarts]
        ax.plot(xq, ys, marker=VARIANT_MARKER[var], lw=1.7, ms=5.5, color=VARIANT_COLOR[var], label=VARIANT_LABEL[var])
    ax.set_xticks(xq)
    ax.set_xticklabels(q_labels, fontsize=8.4)
    ax.set_ylabel('Median ΔNSE vs Full B* (S0)')
    ax.set_title('(a) Basin-Area Stratification (area_calc Q1–Q4)', pad=8)
    ax.margins(y=0.14)
    y_bot, y_top = ax.get_ylim()
    ax.set_ylim(y_bot - 0.0045, y_top)
    ax.legend(loc='lower right', fontsize=7.0)
    ax.grid(alpha=0.25, lw=0.6)

    # Panel (b): q98 RMSE across variants on S0 vs S2 (No Past Q)
    ax = axes[1]
    present_vars = [v for v in VARIANT_ORDER if v in set(fam_df['variant'])]
    q_df = fam_df[fam_df['metric'] == 'q98_RMSE'].set_index(['variant', 'scenario'])
    yv = np.arange(len(present_vars))
    h = 0.36
    s0_q = [float(q_df.loc[(v, 'S0'), 'mean_of_basin_medians']) for v in present_vars]
    s0_e = [float(q_df.loc[(v, 'S0'), 'sd_of_basin_medians']) for v in present_vars]
    s2_q = [float(q_df.loc[(v, 'S2'), 'mean_of_basin_medians']) for v in present_vars]
    s2_e = [float(q_df.loc[(v, 'S2'), 'sd_of_basin_medians']) for v in present_vars]
    ax.barh(yv + h / 2, s0_q, height=h * 0.9, xerr=s0_e, capsize=2.2, color=OKABE_ITO['blue'], alpha=0.88, label='S0 (Full inputs)')
    ax.barh(yv - h / 2, s2_q, height=h * 0.9, xerr=s2_e, capsize=2.2, color=OKABE_ITO['vermilion'], alpha=0.88, label='S2 (Past Q missing)')
    max_q = max(v + (e if np.isfinite(e) else 0) for v, e in zip(s0_q + s2_q, s0_e + s2_e))
    min_q = min(v - (e if np.isfinite(e) else 0) for v, e in zip(s0_q + s2_q, s0_e + s2_e))
    ax.set_xlim(max(0.0, min_q * 0.85), max_q * 1.12)
    for idx, (q0, e0, q2, e2) in enumerate(zip(s0_q, s0_e, s2_q, s2_e)):
        ax.text(q0 + (e0 if np.isfinite(e0) else 0) + 0.04, idx + h / 2, f'{q0:.2f}', va='center', ha='left', fontsize=7.1)
        ax.text(q2 + (e2 if np.isfinite(e2) else 0) + 0.04, idx - h / 2, f'{q2:.2f}', va='center', ha='left', fontsize=7.1)
    ax.set_yticks(yv)
    ax.set_yticklabels([VARIANT_LABEL[v] for v in present_vars], fontsize=8.0)
    ax.set_xlabel('Median Extreme-Flow RMSE ↓ (mm/day, obs ≥ A1 q98)')
    ax.set_title('(b) High-Flow Tail Error (Pre-Test A1 q98)', pad=8)
    ax.legend(loc='lower right', fontsize=7.4)
    ax.grid(axis='x', alpha=0.25, lw=0.6)

    # Panel (c): Per-basin ΔNSE boxplot (S1_S4_balanced) zoomed on masked-regime components + clipped callout for B2
    ax = axes[2]
    sub_bal = all_pb_df[all_pb_df['scenario'] == 'S1_S4_balanced']
    base_b = sub_bal[sub_bal['variant'] == 'full_bstar'].groupby('basin_id')['NSE'].mean()
    abl_order = [v for v in ('no_unit_conv', 'no_qmax', 'input_replacing', 'old_filter') if v in present_vars]
    deltas_data = []
    for var in abl_order:
        v_b = sub_bal[sub_bal['variant'] == var].groupby('basin_id')['NSE'].mean()
        common = base_b.index.intersection(v_b.index)
        deltas_data.append((v_b.loc[common] - base_b.loc[common]).dropna().to_numpy())

    ax.axvline(0.0, color='#333333', lw=1.0, ls='--')
    if deltas_data:
        bp = ax.boxplot(
            deltas_data,
            orientation='horizontal',
            patch_artist=True,
            showfliers=False,
            whis=(5, 95),
            widths=0.50,
            medianprops={'color': '#1A1A1A', 'lw': 1.7},
        )
        for patch, var in zip(bp['boxes'], abl_order):
            patch.set_facecolor(VARIANT_COLOR[var])
            patch.set_alpha(0.78)

        w_lo = min(float(np.quantile(arr, 0.05)) for arr in deltas_data)
        w_hi = max(float(np.quantile(arr, 0.95)) for arr in deltas_data)
        span = max(0.04, w_hi - w_lo)
        ax.set_xlim(min(w_lo - 0.08 * span, -0.05), w_hi + 0.72 * span)
        for idx, arr in enumerate(deltas_data, start=1):
            pct_deg = 100.0 * float(np.mean(arr < 0.0))
            med = float(np.median(arr))
            ax.text(
                w_hi + 0.68 * span,
                idx,
                f'med {med:+.4f} | {pct_deg:.1f}% hurt',
                va='center',
                ha='right',
                fontsize=7.3,
                bbox=dict(boxstyle='round,pad=0.20', fc='white', alpha=0.95, ec='#CCCCCC'),
            )
    ax.set_yticks(np.arange(1, len(abl_order) + 1))
    ax.set_yticklabels([VARIANT_LABEL[v] for v in abl_order], fontsize=8.0)
    if 'no_masking' in present_vars:
        v_b2 = sub_bal[sub_bal['variant'] == 'no_masking'].groupby('basin_id')['NSE'].mean()
        common_b2 = base_b.index.intersection(v_b2.index)
        d_b2 = (v_b2.loc[common_b2] - base_b.loc[common_b2]).dropna().to_numpy()
        ax.text(
            0.03,
            0.03,
            f'Off-scale (w/o Source Masking [B2]): med {np.median(d_b2):+.4f} (p5={np.quantile(d_b2, 0.05):.2f}) | {100.0*np.mean(d_b2<0):.1f}% hurt',
            transform=ax.transAxes,
            ha='left',
            va='bottom',
            fontsize=7.2,
            bbox=dict(boxstyle='round,pad=0.26', fc='#FFF6EE', ec=OKABE_ITO['teal'], lw=1.0),
        )
        ax.set_ylim(0.15, len(abl_order) + 0.55)
    ax.set_xlabel('ΔNSE (Variant − Full B*) on S1–S4 Balanced (N = 451)')
    ax.set_title('(c) Per-Basin ΔNSE Under Missing-Input Stress', pad=8)
    ax.grid(axis='x', alpha=0.25, lw=0.6)

    fig.suptitle(
        'Physical & Tail-Flow Mechanisms of Input Architecture Components (B* LOCO, N = 451 Basins)',
        fontsize=11.4,
        fontweight='bold',
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig(fig, out_targets)


def main() -> int:
    parser = argparse.ArgumentParser(description='Render LOCO Component Ablation figures')
    parser.add_argument('--tables-dir', type=Path, default=TABLES_DIR)
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()

    tdir: Path = args.tables_dir
    checks = json.loads((tdir / 'LOCO_evaluation_checks.json').read_text(encoding='utf-8'))
    if not args.allow_partial and not checks.get('all_passed'):
        raise RuntimeError(f'Strict figure rendering requires all_passed == True: {checks}')

    fam_df = pd.read_csv(tdir / 'LOCO_family_summary.csv')
    rob_sum = pd.read_csv(tdir / 'LOCO_robustness_summary.csv')
    paired_df = pd.read_csv(tdir / 'LOCO_paired_wilcoxon_holm.csv')
    area_df = pd.read_csv(tdir / 'LOCO_area_quartile_breakdown.csv')
    pb_df = pd.read_csv(tdir / 'LOCO_per_basin_metrics.csv')

    # Reconstruct S1_S4_balanced per-basin means cleanly for Fig 02(c)
    sub_s1 = pb_df[pb_df['scenario'].isin(('S1_Q1', 'S1_Q3', 'S1_Q7'))].groupby(['variant', 'seed', 'basin_id'], as_index=False)['NSE'].mean()
    sub_s1['scenario'] = 'S1_mean'
    bal_src = pd.concat([sub_s1[['variant', 'seed', 'scenario', 'basin_id', 'NSE']], pb_df[pb_df['scenario'].isin(('S2', 'S3', 'S4'))][['variant', 'seed', 'scenario', 'basin_id', 'NSE']]], ignore_index=True)
    bal_pb = bal_src.groupby(['variant', 'seed', 'basin_id'], as_index=False)['NSE'].mean()
    bal_pb['scenario'] = 'S1_S4_balanced'

    saved: list[Path] = []
    saved.extend(
        plot_fig01_s0_vs_scenarios(
            fam_df,
            rob_sum,
            paired_df,
            [
                FIG_DIR / 'LOCO_01_S0_vs_Operational_Robustness.png',
            ],
        )
    )
    saved.extend(
        plot_fig02_mechanisms_area_q98(
            area_df,
            fam_df,
            bal_pb,
            [
                FIG_DIR / 'LOCO_02_Mechanisms_Area_and_Q98.png',
            ],
        )
    )
    for p in saved:
        print('RENDERED:', p)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
