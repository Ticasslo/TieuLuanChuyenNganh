"""Publication-grade 300-DPI figures for 20_PerSource_Stress (Cross-Stress Matrix, Dose-Response, 2-Src)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STRESS_DIR = ROOT / 'Workspace' / '05_Training' / '20_PerSource_Stress'
DEFAULT_TABLES_DIR = STRESS_DIR / 'Tables'
FIG_DIR = STRESS_DIR / 'Figures'

OKABE_ITO = {
    'blue': '#0072B2',
    'vermilion': '#D55E00',
    'teal': '#009E73',
    'orange': '#E69F00',
    'purple': '#CC79A7',
    'sky': '#56B4E9',
    'black': '#222222',
    'grey': '#7A7A7A',
}

VARIANT_ORDER_7 = ('full_bstar', 'b3_p05s05', 'no_unit_conv', 'no_qmax', 'input_replacing', 'old_filter', 'no_masking')
VARIANT_LABEL = {
    'full_bstar': 'Full B* (P10S12)',
    'b3_p05s05': 'Mask P05S05 (5%/5%)',
    'no_unit_conv': 'w/o Unit Conv (Q m³/s)',
    'no_qmax': 'w/o Past qmax',
    'input_replacing': 'Input Replacing (Gauch25)',
    'old_filter': 'w/o Fixed Filter',
    'no_masking': 'w/o Source Masking (B2)',
    'only_eobs_q': 'Retrain Only E-OBS + Q (2-Src)',
}

SCEN_10_ORDER = (
    'drop_GLEAM',
    'drop_MSWEP',
    'drop_ERA5L',
    'drop_EOBS',
    'drop_Q',
    'drop_ERA5L_GLEAM',
    'drop_ERA5L_EOBS',
    'drop_SAT',
    'drop_EOBS_Q',
    'drop_ALL_MET',
)
SCEN_10_LABEL = {
    'drop_GLEAM': '-GLEAM',
    'drop_MSWEP': '-MSWEP',
    'drop_ERA5L': '-ERA5L',
    'drop_EOBS': '-EOBS',
    'drop_Q': '-Q (S2)',
    'drop_ERA5L_GLEAM': '-ERA5L\n-GLEAM',
    'drop_ERA5L_EOBS': '-ERA5L\n-EOBS',
    'drop_SAT': '-SAT\n(3 met)',
    'drop_EOBS_Q': '-EOBS\n-Q',
    'drop_ALL_MET': '-ALL MET\n(only Q)',
}


def _configure_style() -> None:
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9.0,
        'axes.titlesize': 10.2,
        'axes.titleweight': 'bold',
        'axes.labelsize': 9.0,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.dpi': 300,
    })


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


def _save_fig(fig: plt.Figure, targets: list[Path]) -> list[Path]:
    saved = []
    for p in targets:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300, bbox_inches='tight', facecolor='white')
        saved.append(p)
    plt.close(fig)
    return saved


def plot_fig01_stress_matrix(
    fam_df: pd.DataFrame,
    mm_ir_df: pd.DataFrame,
    uc_df: pd.DataFrame,
    out_targets: list[Path],
) -> list[Path]:
    """Fig 9: (a) 7 x 10 cross-stress ΔNSE heatmap; (b) Masked Mean vs Input Replacing; (c) Unit Conv mechanism."""
    _configure_style()
    fig = plt.figure(figsize=(19.2, 8.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.48, 1.05], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.38)
    ax_hm = fig.add_subplot(gs[:, 0])
    ax_ir = fig.add_subplot(gs[0, 1])
    ax_uc = fig.add_subplot(gs[1, 1])

    # Panel (a): 7 x 10 ΔNSE vs own S0 heatmap across 7 5-source variants and 10 outage scenarios
    nse_idx = fam_df[fam_df['metric'] == 'NSE'].set_index(['variant', 'scenario'])
    present_vars = [v for v in VARIANT_ORDER_7 if (v, 'S0') in nse_idx.index]
    present_scens = [s for s in SCEN_10_ORDER if all((v, s) in nse_idx.index for v in present_vars)]

    delta_mat = np.full((len(present_vars), len(present_scens)), np.nan, dtype=np.float64)
    level_mat = np.full_like(delta_mat, np.nan)
    s0_vals = {}
    for i, v in enumerate(present_vars):
        s0 = float(nse_idx.loc[(v, 'S0'), 'mean_of_basin_medians'])
        s0_vals[v] = s0
        for j, s in enumerate(present_scens):
            lv = float(nse_idx.loc[(v, s), 'mean_of_basin_medians'])
            level_mat[i, j] = lv
            delta_mat[i, j] = lv - s0

    norm = TwoSlopeNorm(vmin=-0.28, vcenter=0.0, vmax=0.025)
    im = ax_hm.imshow(delta_mat, cmap='RdBu', norm=norm, aspect='auto')
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.032, pad=0.02, extend='min')
    cbar.set_label('Δ Median NSE vs Own S0 (clipped at -0.28)', fontsize=8.4)

    for i in range(len(present_vars)):
        for j in range(len(present_scens)):
            dv = delta_mat[i, j]
            lv = level_mat[i, j]
            if not np.isfinite(dv):
                continue
            txt_col = 'white' if (dv <= -0.14 or dv >= 0.018) else '#1A1A1A'
            ax_hm.text(
                j,
                i,
                f'{dv:+.3f}\n({lv:.3f})',
                ha='center',
                va='center',
                fontsize=7.3,
                fontweight='bold' if abs(dv) >= 0.05 else 'normal',
                color=txt_col,
            )

    if 'drop_Q' in present_scens and 'drop_ERA5L_GLEAM' in present_scens:
        split_x = present_scens.index('drop_Q') + 0.5
        ax_hm.axvline(split_x, color='#111111', lw=2.0, ls='-')
        ax_hm.text(split_x - 0.15, -0.62, 'Single-Source Outages (1 group)', ha='right', va='bottom', fontsize=8.2, fontweight='bold', color='#333333')
        ax_hm.text(split_x + 0.15, -0.62, 'Compound Outages (2–4 groups)', ha='left', va='bottom', fontsize=8.2, fontweight='bold', color=OKABE_ITO['vermilion'])

    ax_hm.set_xticks(np.arange(len(present_scens)))
    ax_hm.set_xticklabels([SCEN_10_LABEL[s] for s in present_scens], fontsize=7.8)
    ax_hm.set_yticks(np.arange(len(present_vars)))
    ax_hm.set_yticklabels([f"{VARIANT_LABEL[v]}\n[S0={s0_vals[v]:.3f}]" for v in present_vars], fontsize=8.0)
    ax_hm.set_title('(a) Cross-Architecture Per-Source & Compound Outage Matrix: ΔNSE vs Own S0 (top) & NSE (bottom)', pad=28)

    # Panel (b): Masked Mean (Full B*) vs Input Replacing (Gauch 2025) across 10 outage scenarios on ΔNSE & ΔKGE (IR - Full B*)
    ir_sub = mm_ir_df[mm_ir_df['scenario'].isin(present_scens)].copy()
    if not ir_sub.empty:
        ir_nse = ir_sub[ir_sub['metric'] == 'NSE'].set_index('scenario')
        ir_kge = ir_sub[ir_sub['metric'] == 'KGE'].set_index('scenario')
        x = np.arange(len(present_scens))
        w = 0.36
        d_nse = [float(ir_nse.loc[s, 'delta_ir_minus_full']) if s in ir_nse.index else np.nan for s in present_scens]
        d_kge = [float(ir_kge.loc[s, 'delta_ir_minus_full']) if s in ir_kge.index else np.nan for s in present_scens]
        p_nse = [float(ir_nse.loc[s, 'p_holm_vs_full']) if s in ir_nse.index else np.nan for s in present_scens]
        p_kge = [float(ir_kge.loc[s, 'p_holm_vs_full']) if s in ir_kge.index else np.nan for s in present_scens]

        ax_ir.axhline(0.0, color='#222222', lw=1.0, ls='--')
        ax_ir.bar(x - w / 2, d_nse, width=w * 0.92, color=OKABE_ITO['blue'], alpha=0.88, label='ΔNSE (Input Replacing − Full B*)')
        ax_ir.bar(x + w / 2, d_kge, width=w * 0.92, color=OKABE_ITO['vermilion'], alpha=0.88, label='ΔKGE (Input Replacing − Full B*)')
        vals_all = [v for v in (d_nse + d_kge) if np.isfinite(v)]
        lo = min(vals_all + [-0.02])
        hi = max(vals_all + [0.01])
        sp = max(0.03, hi - lo)
        ax_ir.set_ylim(lo - 0.26 * sp, hi + 0.22 * sp)
        for idx, (vn, vk, pn, pk) in enumerate(zip(d_nse, d_kge, p_nse, p_kge)):
            for xv, val, pv in ((idx - w / 2, vn, pn), (idx + w / 2, vk, pk)):
                if not np.isfinite(val):
                    continue
                st = _sig_stars(pv)
                if st:
                    y_pos = val + (0.02 * sp if val >= 0 else -0.02 * sp)
                    ax_ir.text(xv, y_pos, st, ha='center', va='bottom' if val >= 0 else 'top', fontsize=7.0, fontweight='bold')
        ax_ir.set_xticks(x)
        ax_ir.set_xticklabels([SCEN_10_LABEL[s].replace('\n', ' ') for s in present_scens], rotation=26, ha='right', fontsize=7.3)
        ax_ir.set_ylabel('Input Replacing − Masked Mean (B*)')
        ax_ir.set_title('(b) Masked Mean (Full B*) vs Input Replacing (Gauch 2025): Negative = Masked Mean Wins', pad=8)
        ax_ir.legend(loc='lower left', fontsize=7.6)
        ax_ir.grid(axis='y', alpha=0.25, lw=0.6)

    # Panel (c): Unit Conversion (mm/d vs m3/s) mechanistic drop sensitivity
    uc_scens = [s for s in ('S0', 'drop_EOBS', 'drop_Q', 'drop_ERA5L_EOBS', 'drop_SAT', 'drop_ALL_MET') if s in set(uc_df['scenario'])]
    if uc_scens:
        uc_nse = uc_df[uc_df['metric'] == 'NSE'].set_index('scenario')
        uc_q98 = uc_df[uc_df['metric'] == 'q98_RMSE'].set_index('scenario')
        x = np.arange(len(uc_scens))
        w = 0.35
        b_nse = [float(uc_nse.loc[s, 'full_bstar']) for s in uc_scens]
        u_nse = [float(uc_nse.loc[s, 'no_unit_conv']) for s in uc_scens]
        ax_uc.bar(x - w / 2, b_nse, width=w * 0.9, color=OKABE_ITO['blue'], alpha=0.90, label='Full B* (qmean/qmax mm/d)')
        ax_uc.bar(x + w / 2, u_nse, width=w * 0.9, color=OKABE_ITO['orange'], alpha=0.90, label='w/o Unit Conv (qmean/qmax m³/s)')
        lo_u = min(b_nse + u_nse)
        hi_u = max(b_nse + u_nse)
        sp_u = max(0.08, hi_u - lo_u)
        ax_uc.set_ylim(lo_u - 0.12 * sp_u, hi_u + 0.28 * sp_u)
        for idx, s in enumerate(uc_scens):
            diff = float(uc_nse.loc[s, 'level_delta_no_unit_conv_minus_full'])
            y_top = max(b_nse[idx], u_nse[idx])
            ax_uc.text(idx, y_top + 0.03 * sp_u, f'{diff:+.3f}', ha='center', va='bottom', fontsize=7.5, fontweight='bold', color='#D55E00' if diff < 0 else '#0072B2')
        ax_uc.set_xticks(x)
        uc_labels = {
            'S0': 'S0',
            'drop_EOBS': '-EOBS',
            'drop_Q': '-Q',
            'drop_ERA5L_EOBS': '-ERA5L\n-EOBS',
            'drop_SAT': '-SAT',
            'drop_ALL_MET': '-ALL MET',
        }
        ax_uc.set_xticklabels([uc_labels.get(s, s.replace('drop_', '-')) for s in uc_scens], fontsize=7.9)
        ax_uc.set_ylabel('Median NSE ↑')
        ax_uc.set_title('(c) Unit Conversion Trade-Off Across Q-Present vs Q-Absent Regimes (Δ = no_unit_conv − B*)', pad=8)
        ax_uc.legend(loc='upper right', fontsize=7.6)
        ax_uc.grid(axis='y', alpha=0.25, lw=0.6)

    fig.suptitle(
        'Cross-Architecture Robustness Under Per-Source & Compound Outages (20_PerSource_Stress, 3 Seeds, N = 451 Basins)',
        fontsize=11.6,
        fontweight='bold',
        y=0.99,
    )
    return _save_fig(fig, out_targets)


def plot_fig02_doseresponse_and_2src(
    dr_df: pd.DataFrame,
    o2_df: pd.DataFrame,
    out_targets: list[Path],
) -> list[Path]:
    """Fig 10: (a) Masking dose-response B2 -> P05S05 -> P10S12; (b) 5-source Full B* vs retrained 2-source Only E-OBS + Q."""
    _configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(17.2, 6.0), gridspec_kw={'width_ratios': [1.0, 1.15]})

    # Panel (a): Dose-response curves B2 -> P05S05 -> P10S12 with zoomed P05S05->P10S12 inset
    ax = axes[0]
    regimes = [
        ('S0', 'S0 (Full 5 sources)', OKABE_ITO['black'], 'o'),
        ('single_5src_mean', 'Single-Source Drop Mean (5)', OKABE_ITO['teal'], '^'),
        ('S1_S4_balanced', 'S1–S4 Operational Missing', OKABE_ITO['blue'], 's'),
        ('compound_5mode_mean', 'Compound Outage Mean (5)', OKABE_ITO['vermilion'], 'D'),
    ]
    x = np.arange(3)
    dr_nse = dr_df[dr_df['metric'] == 'NSE'].set_index('scenario')
    axins = ax.inset_axes([0.40, 0.08, 0.57, 0.43])
    for scen, lbl, col, mk in regimes:
        if scen not in dr_nse.index:
            continue
        ys = [
            float(dr_nse.loc[scen, 'no_masking_mean']),
            float(dr_nse.loc[scen, 'b3_p05s05_mean']),
            float(dr_nse.loc[scen, 'full_bstar_mean']),
        ]
        ax.plot(x, ys, marker=mk, lw=2.1, ms=6.2, color=col, label=lbl)
        # Only label x=0 cleanly on outer axis (above positive points, below negative -0.566)
        ax.annotate(f'{ys[0]:.3f}', (0, ys[0]), textcoords='offset points', xytext=(0, 9 if ys[0] >= 0 else -14), ha='center', fontsize=7.8, color=col, fontweight='bold')
        axins.plot([1, 2], ys[1:], marker=mk, lw=1.9, ms=5.5, color=col)
        # Avoid exact collision at S1_S4_balanced (0.622) vs compound (0.603) by tiny y nudges
        y_nudge_1 = -3 if scen == 'compound_5mode_mean' else (2 if scen == 'S1_S4_balanced' else 0)
        y_nudge_2 = -2 if scen == 'compound_5mode_mean' else 0
        axins.annotate(f'{ys[1]:.3f}', (1, ys[1]), textcoords='offset points', xytext=(-7, y_nudge_1), ha='right', va='center', fontsize=7.3, color=col, fontweight='bold')
        axins.annotate(f'{ys[2]:.3f}', (2, ys[2]), textcoords='offset points', xytext=(7, y_nudge_2), ha='left', va='center', fontsize=7.3, color=col, fontweight='bold')

    axins.set_xlim(0.72, 2.34)
    axins.set_ylim(0.575, 0.742)
    axins.set_xticks([1, 2])
    axins.set_xticklabels(['P05S05\n(5%/5%)', 'P10S12\n(10%/12%)'], fontsize=7.2)
    axins.tick_params(axis='y', labelsize=7.0)
    axins.set_title('Zoomed: P05S05 → P10S12', fontsize=7.8, pad=4)
    axins.grid(alpha=0.25, lw=0.5)
    axins.patch.set_facecolor('#FAFAFA')

    ax.axvline(2.0, color='#333333', lw=1.0, ls=':', alpha=0.7)
    ax.set_xlim(-0.18, 2.18)
    ax.set_ylim(-0.68, 1.00)
    ax.set_xticks(x)
    ax.set_xticklabels(['No Masking\n(B2: 0% / 0%)', 'Moderate Masking\n(P05S05: 5% / 5%)', 'Proposed Masking\n(P10S12 [B*]: 10% / 12%)'], fontsize=8.3)
    ax.set_ylabel('Median NSE ↑')
    ax.set_title('(a) Masking Dose–Response: Selecting P10S12 Over P05S05 & B2', pad=10)
    ax.legend(loc='upper center', ncol=2, fontsize=7.4, frameon=True)
    ax.grid(alpha=0.25, lw=0.6)

    # Panel (b): 5-source Full B* vs retrained 2-source Only E-OBS + Q
    ax = axes[1]
    o2_all = o2_df[(o2_df['stratum'] == 'ALL') & (o2_df['metric'] == 'NSE')].set_index('contrast')
    o2_q98 = o2_df[(o2_df['stratum'] == 'ALL') & (o2_df['metric'] == 'q98_RMSE')].set_index('contrast')
    c_order = [c for c in ('S0', 'S1_mean', 'drop_Q', 'drop_EOBS', 'drop_EOBS_Q', 'drop_SAT_vs_2srcS0') if c in o2_all.index]
    c_labels = {
        'S0': 'S0\n(Full Own Inputs)',
        'S1_mean': 'S1 Mean\n(Short Q Gaps)',
        'drop_Q': '-Q (S2)\n(No Past Q)',
        'drop_EOBS': '-EOBS\n(Obs Outage)',
        'drop_EOBS_Q': '-EOBS-Q\n(Dual Outage)',
        'drop_SAT_vs_2srcS0': 'B* (-SAT Inf.)\nvs 2-Src (S0)',
    }
    if c_order:
        xc = np.arange(len(c_order))
        w = 0.36
        b_v = [float(o2_all.loc[c, 'full_bstar_mean']) for c in c_order]
        b_e = [float(o2_all.loc[c, 'full_bstar_sd']) for c in c_order]
        o_v = [float(o2_all.loc[c, 'only_eobs_q_mean']) for c in c_order]
        o_e = [float(o2_all.loc[c, 'only_eobs_q_sd']) for c in c_order]
        ax.bar(xc - w / 2, b_v, width=w * 0.90, yerr=b_e, capsize=2.5, color=OKABE_ITO['blue'], alpha=0.90, label='Full B* (5 Sources + Masked Mean + P10S12)')
        ax.bar(xc + w / 2, o_v, width=w * 0.90, yerr=o_e, capsize=2.5, color=OKABE_ITO['purple'], alpha=0.90, label='Retrained Only E-OBS + Q (2 Sources)')

        ax.set_ylim(-0.04, 1.02)
        ax.axhline(0.0, color='#222222', lw=0.9, ls='-')
        sp_c = 0.85
        for idx, c in enumerate(c_order):
            for xv, val, err in ((idx - w / 2, b_v[idx], b_e[idx]), (idx + w / 2, o_v[idx], o_e[idx])):
                ep = err if np.isfinite(err) else 0.0
                ax.text(xv, val + ep + 0.015 * sp_c, f'{val:.3f}', ha='center', va='bottom', fontsize=7.0)
            pv = float(o2_all.loc[c, 'p_holm_within_stratum_metric']) if 'p_holm_within_stratum_metric' in o2_all.columns else np.nan
            st = _sig_stars(pv)
            top = max(b_v[idx], o_v[idx]) + 0.068 * sp_c
            q_txt = ''
            if c in o2_q98.index:
                dq = float(o2_q98.loc[c, 'delta_2src_minus_5src'])
                q_txt = f'\nΔq98={dq:+.2f}'
            ax.text(idx, top, f'{st}{q_txt}', ha='center', va='bottom', fontsize=6.7, color='#333333')

        ax.set_xticks(xc)
        ax.set_xticklabels([c_labels[c] for c in c_order], fontsize=7.8)
        ax.set_ylabel('Median NSE ↑')
        ax.set_title('(b) Parsimony vs Operational Redundancy: 5 Sources (Full B*) vs 2 Sources (Only E-OBS+Q)', pad=10)
        ax.legend(loc='upper center', ncol=1, fontsize=7.6, frameon=True)
        ax.grid(axis='y', alpha=0.25, lw=0.6)

    fig.suptitle(
        'Masking Strength Dose–Response & Why Global Reanalysis/Satellite Sources Remain Essential (3 Seeds, N = 451)',
        fontsize=11.4,
        fontweight='bold',
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig(fig, out_targets)


def main() -> int:
    parser = argparse.ArgumentParser(description='Render 20_PerSource_Stress figures.')
    parser.add_argument('--tables-dir', type=Path, default=DEFAULT_TABLES_DIR)
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()

    tdir: Path = args.tables_dir
    checks = json.loads((tdir / 'STRESS_evaluation_checks.json').read_text(encoding='utf-8'))
    if not args.allow_partial and not checks.get('all_passed'):
        raise RuntimeError(f'Strict figure rendering requires all_passed == True: {checks}')

    fam_df = pd.read_csv(tdir / 'STRESS_family_summary.csv')
    mm_ir_df = pd.read_csv(tdir / 'STRESS_masked_mean_vs_input_replacing.csv')
    uc_df = pd.read_csv(tdir / 'STRESS_unit_conv_mechanism.csv')
    dr_df = pd.read_csv(tdir / 'STRESS_masking_doseresponse.csv')
    o2_df = pd.read_csv(tdir / 'STRESS_only_eobs_q_vs_full_bstar.csv')

    saved: list[Path] = []
    saved.extend(
        plot_fig01_stress_matrix(
            fam_df,
            mm_ir_df,
            uc_df,
            [
                FIG_DIR / 'STRESS_01_PerSource_and_Compound_Matrix.png',
            ],
        )
    )
    saved.extend(
        plot_fig02_doseresponse_and_2src(
            dr_df,
            o2_df,
            [
                FIG_DIR / 'STRESS_02_Masking_DoseResponse_and_OnlyEOBSQ.png',
            ],
        )
    )
    for p in saved:
        print('RENDERED:', p)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
