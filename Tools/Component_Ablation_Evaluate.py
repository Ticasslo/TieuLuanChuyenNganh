"""Unified float64 evaluator for all 6 LOCO Component Ablation families x 3 seeds x 7 test scenarios (126 contracts)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
LOCO_DIR = ROOT / 'Workspace' / '05_Training' / '19_Component_Ablation'
DOWNLOADS_DIR = LOCO_DIR / 'downloads'
DEFAULT_TABLES_DIR = LOCO_DIR / 'Tables'
DEFAULT_Q98_PATHS = (
    ROOT / 'Workspace' / '05_Training' / '18_Source_Ablation' / 'Tables' / 'A1_pretest_q98_thresholds.csv',
    ROOT
    / 'Workspace'
    / '06_Evaluation'
    / '06_RegressionMetrics_LamaHCEExt'
    / 'downloads'
    / 'CosineAndFullRegression_V1'
    / 'cosine_reg_output'
    / 'A1_pretest_q98_thresholds.csv',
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

VARIANTS = (
    'full_bstar',
    'no_unit_conv',
    'no_qmax',
    'input_replacing',
    'old_filter',
    'no_masking',
)
ABLATED_VARIANTS = VARIANTS[1:]
SEEDS = (111, 222, 333)
SCENARIOS = ('S0', 'S1_Q1', 'S1_Q3', 'S1_Q7', 'S2', 'S3', 'S4')
S1_SCENS = ('S1_Q1', 'S1_Q3', 'S1_Q7')
CORE_METRICS = (
    'NSE',
    'PNSE',
    'KGE',
    'r',
    'alpha',
    'beta',
    'MSE',
    'RMSE',
    'NRMSE_sigma',
    'NRMSE_mean',
    'Cosine_similarity',
    'q98_RMSE',
    'q98_signed_bias',
    'q98_rel_bias',
)
LOWER_BETTER = {'MSE', 'RMSE', 'NRMSE_sigma', 'NRMSE_mean', 'q98_RMSE'}
PAIRED_METRICS = (
    'NSE',
    'PNSE',
    'KGE',
    'r',
    'RMSE',
    'NRMSE_sigma',
    'NRMSE_mean',
    'Cosine_similarity',
    'q98_RMSE',
    'q98_signed_bias',
    'q98_rel_bias',
)
ROBUSTNESS_METRICS = ('NSE', 'PNSE', 'KGE', 'RMSE', 'NRMSE_sigma', 'Cosine_similarity', 'q98_RMSE')
HYDRO_ATTRIBS = (
    'area_calc',
    'elev_mean',
    'slope_mean',
    'p_mean',
    'et0_mean',
    'arid_1',
    'p_season',
    'frac_snow',
    'hi_prec_fr',
    'forest_fra',
    'glac_fra',
    'geol_perme',
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as fp:
        for block in iter(lambda: fp.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def basin_id(val) -> str:
    s = str(val).strip()
    if s.endswith('.0') and s[:-2].lstrip('-').isdigit():
        s = s[:-2]
    return str(int(s))


def holm_bonferroni(pvals: list[float]) -> list[float]:
    indexed = [(i, p) for i, p in enumerate(pvals) if np.isfinite(p)]
    out = [np.nan] * len(pvals)
    if not indexed:
        return out
    indexed.sort(key=lambda item: item[1])
    m = len(indexed)
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, max(running_max, (m - rank) * p))
        running_max = adj
        out[orig_idx] = float(adj)
    return out


def compute_basin_metrics(
    obs: np.ndarray, sim: np.ndarray, pers: np.ndarray, mask: np.ndarray, q98_thresh: float
) -> dict[str, float | int]:
    """Compute all metrics in float64 on a fixed mask with exact NRMSE_sigma^2 == 1 - NSE check."""
    m = np.asarray(mask, dtype=bool)
    n = int(m.sum())
    out: dict[str, float | int] = {k: np.nan for k in CORE_METRICS}
    out['n'] = n
    out['n_q98'] = 0
    if n == 0:
        return out

    o = np.asarray(obs, dtype=np.float64)[m]
    s = np.asarray(sim, dtype=np.float64)[m]
    p = np.asarray(pers, dtype=np.float64)[m]
    obs_const = bool(np.all(o == o[0]))
    sim_const = bool(np.all(s == s[0]))

    with np.errstate(over='raise', invalid='raise', divide='raise'):
        mo = float(o[0]) if obs_const else float(o.mean())
        ms = float(s[0]) if sim_const else float(s.mean())
        co = o - mo
        cs = s - ms
        vo = 0.0 if obs_const else float(np.sum(co ** 2))
        vs = 0.0 if sim_const else float(np.sum(cs ** 2))
        sse = float(np.sum((s - o) ** 2))
        mse = sse / n
        rmse = math.sqrt(mse)
        out['MSE'] = mse
        out['RMSE'] = rmse

        if vo > 0.0:
            nse = 1.0 - sse / vo
            nrmse_sigma = rmse / math.sqrt(vo / n)
            if abs(nrmse_sigma ** 2 - (1.0 - nse)) > 1e-12 * max(1.0, abs(1.0 - nse)):
                raise FloatingPointError('Identity NRMSE_sigma^2 == 1 - NSE violated')
            out['NSE'] = nse
            out['NRMSE_sigma'] = nrmse_sigma

        if mo != 0.0:
            out['NRMSE_mean'] = rmse / abs(mo)

        alpha = math.sqrt(vs / vo) if vo > 0.0 else np.nan
        beta = (ms / mo) if mo != 0.0 else np.nan
        out['alpha'] = alpha
        out['beta'] = beta
        if n >= 2 and vo > 0.0 and vs > 0.0:
            r = float(np.clip(float(np.dot(co / math.sqrt(vo), cs / math.sqrt(vs))), -1.0, 1.0))
            out['r'] = r
        else:
            r = np.nan

        if np.isfinite(r) and np.isfinite(alpha) and np.isfinite(beta):
            out['KGE'] = 1.0 - math.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)

        norm_o = float(np.linalg.norm(o))
        norm_s = float(np.linalg.norm(s))
        if norm_o > 0.0 and norm_s > 0.0:
            out['Cosine_similarity'] = float(np.clip(float(np.dot(o / norm_o, s / norm_s)), -1.0, 1.0))

        sp = float(np.sum((p - o) ** 2))
        if sp > 0.0:
            out['PNSE'] = 1.0 - sse / sp

        if np.isfinite(q98_thresh):
            qm = o >= float(q98_thresh)
            nq = int(qm.sum())
            out['n_q98'] = nq
            if nq > 0:
                oq = o[qm]
                sq = s[qm]
                err_q = sq - oq
                out['q98_RMSE'] = math.sqrt(float(np.mean(err_q ** 2)))
                signed = float(np.mean(err_q))
                out['q98_signed_bias'] = signed
                oq_mean = float(np.mean(oq))
                if oq_mean > 0.0:
                    out['q98_rel_bias'] = signed / oq_mean

    return out


def resolve_q98_thresholds(q98_csv: Path | None, expected_ids: tuple[str, ...]) -> dict[str, float]:
    path = q98_csv
    if path is None:
        for cand in DEFAULT_Q98_PATHS:
            if cand.exists():
                path = cand
                break
    if path is None or not path.exists():
        raise FileNotFoundError('Missing A1_pretest_q98_thresholds.csv')
    df = pd.read_csv(path, dtype={'basin_id': str})
    df['basin_id'] = df['basin_id'].map(basin_id)
    if len(df) != 451 or df['basin_id'].duplicated().any():
        raise ValueError(f'Invalid basin count in {path}')
    if not (df['reference_start'].eq('1981-01-01').all() and df['reference_end'].eq('2013-12-31').all()):
        raise ValueError(f'Non-pretest reference window in {path}')
    lookup = dict(zip(df['basin_id'], df['q98_mm_day'].astype(float)))
    missing = set(expected_ids) - set(lookup)
    if missing:
        raise ValueError(f'Missing {len(missing)} basins in {path}')
    return {bid: float(lookup[bid]) for bid in expected_ids}


def verify_manifest_paths(root: Path, manifest_path: Path, paths: list[Path]) -> None:
    man_df = pd.read_csv(manifest_path)
    man_idx = {
        str(r['file']).replace('\\', '/'): (int(r['bytes']), str(r['sha256']).lower())
        for _, r in man_df.iterrows()
    }
    for p in paths:
        rel = p.relative_to(root).as_posix()
        if rel not in man_idx:
            raise ValueError(f'Missing {rel} in {manifest_path}')
        exp_b, exp_sha = man_idx[rel]
        if p.stat().st_size != exp_b or sha256_file(p).lower() != exp_sha:
            raise ValueError(f'SHA-256/byte mismatch for {p} vs {manifest_path}')


def _read_npz(path: Path) -> tuple[pd.DatetimeIndex, tuple[str, ...], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        return (
            pd.DatetimeIndex(d['dates']).as_unit('ns'),
            tuple(basin_id(x) for x in d['basin_ids']),
            np.array(d['area_gov_km2'], dtype=np.float64),
            np.array(d['obs_mm_day'], dtype=np.float64),
            np.array(d['persistence_mm_day'], dtype=np.float64),
            np.array(d['sim_mm_day'], dtype=np.float64),
        )


def verify_native_test_metrics(run_root: Path, variant: str, seed: int, ctx: dict) -> tuple[float, float]:
    """Verify S0 test_results.p matches native test_metrics.csv within float32 tolerance."""
    exp_name = f'LOCO_{variant}_seed{seed}'
    pred_hits = sorted((run_root / 'b3_runs').glob(f'{exp_name}_*/test/best_model/test_results.p'))
    if len(pred_hits) != 1:
        raise FileNotFoundError(f'Expected 1 test_results.p for {exp_name}, found {pred_hits}')
    pred_path = pred_hits[0]
    run_dir = pred_path.parents[2]
    tm_path = pred_path.parent / 'test_metrics.csv'
    cfg_path = run_dir / 'config.yml'
    verify_manifest_paths(run_root, run_root / 'b3_output' / 'manifest.csv', [pred_path, tm_path, cfg_path])

    cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8-sig'))
    clip = cfg.get('clip_targets_to_zero', [])
    clip_list = [clip] if isinstance(clip, str) else (clip or [])
    clip_to_zero = 'qmax' in clip_list

    with pred_path.open('rb') as fp:
        saved = pickle.load(fp)
    if len(saved) != 451:
        raise ValueError(f'Expected 451 basins in {pred_path}, found {len(saved)}')
    key_map = {basin_id(k): k for k in saved}

    dates: pd.DatetimeIndex = ctx['dates']
    ids: tuple[str, ...] = ctx['ids']
    raw = np.full((len(dates), len(ids)), np.nan, dtype=np.float64)
    obs_native = np.full_like(raw, np.nan)
    for j, bid in enumerate(ids):
        xr_ = saved[key_map[bid]]['1D']['xr']
        if not pd.DatetimeIndex(xr_['date'].values).as_unit('ns').equals(dates):
            raise ValueError(f'Date mismatch in {pred_path} basin {bid}')
        obs_native[:, j] = xr_['qmax_obs'].transpose('date', 'time_step').values[:, 0]
        raw[:, j] = xr_['qmax_sim'].transpose('date', 'time_step').values[:, 0]
    sim = np.maximum(raw, 0.0) if clip_to_zero else raw

    tm_df = pd.read_csv(tm_path, dtype={'basin': str})
    tm_df['basin'] = tm_df['basin'].map(basin_id)
    tm_idx = tm_df.set_index('basin')
    native_tol = {'NSE': 1e-6, 'KGE': 2e-5}
    native_err = {'NSE': 0.0, 'NSE_rel': 0.0, 'KGE': 0.0}
    for j, bid in enumerate(ids):
        row = tm_idx.loc[bid]
        m = np.isfinite(obs_native[:, j]) & np.isfinite(raw[:, j])
        m_raw = compute_basin_metrics(obs_native[:, j], raw[:, j], ctx['pers'][:, j], m, np.nan)
        m_clip = compute_basin_metrics(obs_native[:, j], sim[:, j], ctx['pers'][:, j], m, np.nan)
        for mk in ('NSE', 'KGE'):
            rv = float(row[mk]) if pd.notna(row[mk]) else np.nan
            if np.isfinite(rv):
                diffs = [abs(rv - float(v)) for v in (m_raw[mk], m_clip[mk]) if np.isfinite(v)]
                if not diffs:
                    raise ValueError(f'Native test_metrics finite mismatch {variant} seed {seed} {bid} {mk}')
                err = float(np.nanmin(diffs))
                rel = err / max(1.0, abs(rv))
                native_err[mk] = max(native_err[mk], err)
                if mk == 'NSE':
                    native_err['NSE_rel'] = max(native_err['NSE_rel'], rel)
                    if not np.isfinite(rel) or rel > native_tol['NSE']:
                        raise ValueError(f'Native test_metrics mismatch {variant} seed {seed} {bid} NSE: abs={err}, rel={rel}')
                else:
                    if not np.isfinite(err) or err > native_tol[mk]:
                        raise ValueError(f'Native test_metrics mismatch {variant} seed {seed} {bid} {mk}: err={err}')
    return native_err['NSE'], native_err['NSE_rel'], native_err['KGE']


def compute_robustness_tables(per_basin_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute S1_mean=(Q1+Q3+Q7)/3 and S1_S4_balanced=(S1_mean+S2+S3+S4)/4 per seed & family."""
    piv = per_basin_df.pivot_table(
        index=['variant', 'seed', 'basin_id'],
        columns='scenario',
        values=list(ROBUSTNESS_METRICS),
        aggfunc='first',
    )
    seed_rows = []
    # Also construct per-basin aggregated table for S1_mean & S1_S4_balanced downstream Wilcoxon/Spearman.
    derived_pb_rows = []
    for (variant, seed), grp in per_basin_df.groupby(['variant', 'seed'], sort=False):
        s_meds = grp.groupby('scenario')[list(ROBUSTNESS_METRICS)].median()
        row = {'variant': variant, 'seed': int(seed)}
        for mk in ROBUSTNESS_METRICS:
            s0 = float(s_meds.loc['S0', mk])
            s1m = float(np.mean([s_meds.loc[s, mk] for s in S1_SCENS]))
            s2 = float(s_meds.loc['S2', mk])
            s3 = float(s_meds.loc['S3', mk])
            s4 = float(s_meds.loc['S4', mk])
            bal = float(np.mean([s1m, s2, s3, s4]))
            row[f'{mk}_S0'] = s0
            row[f'{mk}_S1_mean'] = s1m
            row[f'{mk}_S2'] = s2
            row[f'{mk}_S3'] = s3
            row[f'{mk}_S4'] = s4
            row[f'{mk}_S1_S4_balanced'] = bal
            row[f'{mk}_deg_S1_S4_vs_S0'] = bal - s0
        seed_rows.append(row)

    # Derive per-basin S1_mean and S1_S4_balanced values directly on each basin.
    for (variant, seed, bid), sub in per_basin_df.groupby(['variant', 'seed', 'basin_id'], sort=False):
        by_s = sub.set_index('scenario')
        for agg_name, fn in (
            ('S1_mean', lambda col: float(np.mean([by_s.loc[s, col] for s in S1_SCENS]))),
            (
                'S1_S4_balanced',
                lambda col: float(
                    np.mean([
                        np.mean([by_s.loc[s, col] for s in S1_SCENS]),
                        by_s.loc['S2', col],
                        by_s.loc['S3', col],
                        by_s.loc['S4', col],
                    ])
                ),
            ),
        ):
            rec = {'variant': variant, 'seed': int(seed), 'scenario': agg_name, 'basin_id': bid}
            for mk in ROBUSTNESS_METRICS:
                rec[mk] = fn(mk)
            derived_pb_rows.append(rec)

    seed_rob_df = pd.DataFrame(seed_rows)
    return seed_rob_df, pd.DataFrame(derived_pb_rows)


def compute_robustness_summary(seed_rob_df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        c
        for c in seed_rob_df.columns
        if c not in ('variant', 'seed')
    ]
    base = seed_rob_df[seed_rob_df['variant'] == 'full_bstar'].set_index('seed')
    rows = []
    for variant, grp in seed_rob_df.groupby('variant', sort=False):
        row = {'variant': variant, 'n_seeds': len(grp)}
        for col in cols:
            vals = grp[col].dropna().to_numpy(dtype=np.float64)
            row[f'{col}_mean'] = float(np.mean(vals)) if len(vals) else np.nan
            row[f'{col}_sd'] = float(np.std(vals, ddof=1)) if len(vals) == 3 else np.nan
            if variant != 'full_bstar' and not base.empty:
                deltas = [
                    float(r[col] - base.loc[int(r['seed']), col])
                    for _, r in grp.iterrows()
                    if int(r['seed']) in base.index and np.isfinite(r[col]) and np.isfinite(base.loc[int(r['seed']), col])
                ]
                row[f'{col}_delta_mean'] = float(np.mean(deltas)) if len(deltas) == len(grp) else np.nan
                row[f'{col}_delta_sd'] = float(np.std(deltas, ddof=1)) if len(deltas) == 3 else np.nan
            else:
                row[f'{col}_delta_mean'] = 0.0 if variant == 'full_bstar' else np.nan
                row[f'{col}_delta_sd'] = 0.0 if variant == 'full_bstar' else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def compute_paired_tests(all_pb_df: pd.DataFrame) -> pd.DataFrame:
    """Paired Wilcoxon + Holm-Bonferroni across the 5 LOCO ablations for each scenario & metric."""
    present_abl = [v for v in ABLATED_VARIANTS if v in set(all_pb_df['variant'])]
    scen_order = [s for s in ('S0', 'S1_Q1', 'S1_Q3', 'S1_Q7', 'S1_mean', 'S2', 'S3', 'S4', 'S1_S4_balanced') if s in set(all_pb_df['scenario'])]
    rows = []
    for scen in scen_order:
        sub_sc = all_pb_df[all_pb_df['scenario'] == scen]
        base = sub_sc[sub_sc['variant'] == 'full_bstar']
        base_b = base.groupby('basin_id')
        metrics_here = [m for m in PAIRED_METRICS if m in sub_sc.columns]
        for mk in metrics_here:
            base_m = base_b[mk].mean()
            base_c = base_b[mk].count()
            cand_rows = []
            raw_pvals = []
            for var in present_abl:
                sub = sub_sc[sub_sc['variant'] == var]
                req = len(sub['seed'].unique())
                abl_b = sub.groupby('basin_id')[mk].mean()
                abl_c = sub.groupby('basin_id')[mk].count()
                valid_ids = [
                    bid
                    for bid in abl_b.index
                    if bid in base_m.index
                    and base_c.loc[bid] == len(base['seed'].unique())
                    and abl_c.loc[bid] == req
                    and np.isfinite(base_m.loc[bid])
                    and np.isfinite(abl_b.loc[bid])
                ]
                diffs = (abl_b.loc[valid_ids] - base_m.loc[valid_ids]).to_numpy(dtype=np.float64)
                sd_d = float(np.std(diffs, ddof=1)) if len(diffs) >= 2 else np.nan
                mean_d = float(np.mean(diffs)) if len(diffs) else np.nan
                med_d = float(np.median(diffs)) if len(diffs) else np.nan
                dz = (mean_d / sd_d) if (np.isfinite(sd_d) and sd_d > 0.0) else np.nan
                degraded = (diffs > 0.0) if mk in LOWER_BETTER else (diffs < 0.0)
                pct_deg = float(100.0 * np.mean(degraded)) if len(diffs) else np.nan
                nz = diffs[diffs != 0.0]
                if len(nz) >= 10:
                    res = wilcoxon(diffs, zero_method='wilcox', alternative='two-sided')
                    stat_v, p_v = float(res.statistic), float(res.pvalue)
                else:
                    stat_v, p_v = np.nan, np.nan
                cand_rows.append({
                    'scenario': scen,
                    'variant': var,
                    'metric': mk,
                    'n_seeds': req,
                    'n_paired_basins': len(diffs),
                    'median_delta': med_d,
                    'mean_delta': mean_d,
                    'sd_delta': sd_d,
                    'cohens_dz': dz,
                    'pct_basins_degraded': pct_deg,
                    'wilcoxon_stat': stat_v,
                    'p_value': p_v,
                })
                raw_pvals.append(p_v)
            for row, ph in zip(cand_rows, holm_bonferroni(raw_pvals)):
                row['p_holm'] = ph
                rows.append(row)
    return pd.DataFrame(rows)


def compute_attribute_and_area_tables(all_pb_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute catchment Spearman rho(attrib, delta_NSE) and area_calc quartile breakdown."""
    if not ATTR_CSV.exists():
        raise FileNotFoundError(f'Missing {ATTR_CSV}')
    attr = pd.read_csv(ATTR_CSV, sep=';')
    attr['basin_id'] = attr['ID'].map(basin_id)
    attr = attr.set_index('basin_id')

    spearman_rows = []
    area_rows = []
    scen_evals = [s for s in ('S0', 'S1_S4_balanced', 'S2') if s in set(all_pb_df['scenario'])]

    # Pre-assign basin area quartiles on 451 valid basins.
    all_bids = sorted(set(all_pb_df['basin_id']))
    area_series = pd.to_numeric(attr.loc[all_bids, 'area_calc'], errors='coerce')
    q_labels, q_bins = pd.qcut(
        area_series, 4, labels=['Q1_smallest', 'Q2', 'Q3', 'Q4_largest'], retbins=True
    )

    for scen in scen_evals:
        sub_sc = all_pb_df[all_pb_df['scenario'] == scen]
        base = sub_sc[sub_sc['variant'] == 'full_bstar']
        base_nse = base.groupby('basin_id')['NSE'].mean()

        # Spearman correlations
        for var in [v for v in ABLATED_VARIANTS if v in set(sub_sc['variant'])]:
            sub = sub_sc[sub_sc['variant'] == var]
            abl_nse = sub.groupby('basin_id')['NSE'].mean()
            common_ids = [b for b in abl_nse.index if b in base_nse.index and b in attr.index]
            delta_nse = abl_nse.loc[common_ids] - base_nse.loc[common_ids]
            tmp_rows = []
            pvals = []
            for col in HYDRO_ATTRIBS:
                x = pd.to_numeric(attr.loc[common_ids, col], errors='coerce').to_numpy(dtype=np.float64)
                y = delta_nse.to_numpy(dtype=np.float64)
                valid = np.isfinite(x) & np.isfinite(y)
                if int(valid.sum()) >= 20 and np.unique(x[valid]).size > 2:
                    rho, p = spearmanr(x[valid], y[valid])
                    rho_v, p_v = float(rho), float(p)
                else:
                    rho_v, p_v = np.nan, np.nan
                tmp_rows.append({
                    'scenario': scen,
                    'variant': var,
                    'attribute': col,
                    'n_basins': int(valid.sum()),
                    'spearman_rho_delta_nse': rho_v,
                    'p_value': p_v,
                })
                pvals.append(p_v)
            for row, ph in zip(tmp_rows, holm_bonferroni(pvals)):
                row['p_holm_within_variant'] = ph
                spearman_rows.append(row)

        # Area quartile breakdown across present variants
        for var in [v for v in VARIANTS if v in set(sub_sc['variant'])]:
            sub = sub_sc[sub_sc['variant'] == var]
            var_b = sub.groupby('basin_id')[['NSE', 'KGE', 'RMSE', 'NRMSE_sigma', 'q98_RMSE']].mean()
            var_b['area_quartile'] = q_labels.loc[var_b.index]
            for qlbl, qgrp in var_b.groupby('area_quartile', observed=True):
                q_ids = list(qgrp.index)
                d_nse = (qgrp['NSE'] - base_nse.loc[q_ids]).dropna()
                area_vals = area_series.loc[q_ids]
                area_rows.append({
                    'scenario': scen,
                    'variant': var,
                    'area_quartile': str(qlbl),
                    'area_min_km2': float(area_vals.min()),
                    'area_max_km2': float(area_vals.max()),
                    'n_basins': len(q_ids),
                    'NSE_median': float(qgrp['NSE'].median()),
                    'KGE_median': float(qgrp['KGE'].median()),
                    'RMSE_median': float(qgrp['RMSE'].median()),
                    'NRMSE_sigma_median': float(qgrp['NRMSE_sigma'].median()),
                    'q98_RMSE_median': float(qgrp['q98_RMSE'].median()),
                    'delta_NSE_vs_full_median': float(d_nse.median()) if var != 'full_bstar' else 0.0,
                    'pct_degraded_nse': float(100.0 * (d_nse < 0).mean()) if var != 'full_bstar' else 0.0,
                })

    return pd.DataFrame(spearman_rows), pd.DataFrame(area_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description='Evaluate all 6 LOCO Component Ablation families across Test S0-S4.')
    parser.add_argument('--allow-partial', action='store_true', help='Allow incomplete run set while training executes.')
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_TABLES_DIR)
    parser.add_argument('--q98-csv', type=Path, default=None)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx: dict = {}
    contracts: dict[tuple[str, int, str], np.ndarray] = {}
    missing_jobs = []
    learn_infos = []
    curve_frames = []
    max_s0_replay_diff = 0.0
    max_native_err_nse = 0.0
    max_native_rel_err_nse = 0.0
    max_native_err_kge = 0.0

    # 1. Load 19_LOCO_Ref_Scenarios (full_bstar + no_masking)
    ref_root = DOWNLOADS_DIR / '19_LOCO_Ref_Scenarios'
    ref_vc = ref_root / 'verified_complete.json'
    if ref_vc.exists():
        ref_out = ref_root / 'loco_ref_output'
        ref_sum = json.loads((ref_out / 'loco_ref_scenarios_summary.json').read_text(encoding='utf-8'))
        if not ref_sum.get('complete'):
            raise ValueError('19_LOCO_Ref_Scenarios not marked complete')
        max_s0_replay_diff = max(max_s0_replay_diff, float(ref_sum['max_s0_replay_diff']))
        man_path = ref_out / 'manifest.csv'
        req_npz = []
        for variant in ('full_bstar', 'no_masking'):
            for seed in SEEDS:
                for scen in SCENARIOS:
                    p = ref_out / 'contracts' / f'LOCO_{variant}_seed{seed}_test_{scen}_lead1.npz'
                    req_npz.append(p)
        verify_manifest_paths(ref_root, man_path, req_npz + [ref_out / 'loco_ref_scenarios_summary.json'])
        for variant in ('full_bstar', 'no_masking'):
            for seed in SEEDS:
                for scen in SCENARIOS:
                    p = ref_out / 'contracts' / f'LOCO_{variant}_seed{seed}_test_{scen}_lead1.npz'
                    dates, ids, area, obs, pers, sim = _read_npz(p)
                    if not ctx:
                        ctx = {'dates': dates, 'ids': ids, 'area': area, 'obs': obs, 'pers': pers}
                    elif (
                        not dates.equals(ctx['dates'])
                        or ids != ctx['ids']
                        or not np.array_equal(obs, ctx['obs'], equal_nan=True)
                        or not np.array_equal(pers, ctx['pers'], equal_nan=True)
                    ):
                        raise ValueError(f'Context mismatch in {p}')
                    contracts[(variant, seed, scen)] = sim
    else:
        missing_jobs.append('19_LOCO_Ref_Scenarios')

    # 2. Load 12 LOCO retrain jobs
    for variant in ('no_unit_conv', 'no_qmax', 'input_replacing', 'old_filter'):
        for seed in SEEDS:
            job_name = f'19_LOCO_{variant}_Seed{seed}'
            run_root = DOWNLOADS_DIR / job_name
            vc_path = run_root / 'verified_complete.json'
            if not vc_path.exists():
                missing_jobs.append(job_name)
                continue
            b3_out = run_root / 'b3_output'
            exp_name = f'LOCO_{variant}_seed{seed}'
            abl_path = b3_out / 'loco_ablation.json'
            scen_sum_path = b3_out / 'loco_scenarios_summary.json'
            sum_path = b3_out / f'summary_{exp_name}.json'
            curve_path = b3_out / f'curve_{exp_name}.csv'
            man_path = b3_out / 'manifest.csv'
            npz_paths = [
                b3_out / 'contracts' / f'LOCO_{variant}_seed{seed}_test_{scen}_lead1.npz'
                for scen in SCENARIOS
            ]
            verify_manifest_paths(
                run_root, man_path, [abl_path, scen_sum_path, sum_path, curve_path] + npz_paths
            )
            abl = json.loads(abl_path.read_text(encoding='utf-8'))
            scen_sum = json.loads(scen_sum_path.read_text(encoding='utf-8'))
            summary = json.loads(sum_path.read_text(encoding='utf-8'))
            if abl.get('variant') != variant or int(abl.get('seed', -1)) != seed:
                raise ValueError(f'Identity mismatch in {abl_path}')
            if not summary.get('evaluation_checks_passed') or not summary.get('mask_preflight', {}).get('passed'):
                raise ValueError(f'Gate check failed in {sum_path}')
            max_s0_replay_diff = max(max_s0_replay_diff, float(scen_sum['s0_raw_max_abs_diff_vs_saved']))

            for scen, p in zip(SCENARIOS, npz_paths):
                dates, ids, area, obs, pers, sim = _read_npz(p)
                if not ctx:
                    ctx = {'dates': dates, 'ids': ids, 'area': area, 'obs': obs, 'pers': pers}
                elif (
                    not dates.equals(ctx['dates'])
                    or ids != ctx['ids']
                    or not np.array_equal(obs, ctx['obs'], equal_nan=True)
                    or not np.array_equal(pers, ctx['pers'], equal_nan=True)
                ):
                    raise ValueError(f'Context mismatch in {p}')
                contracts[(variant, seed, scen)] = sim

            err_nse, rel_nse, err_kge = verify_native_test_metrics(run_root, variant, seed, ctx)
            max_native_err_nse = max(max_native_err_nse, err_nse)
            max_native_rel_err_nse = max(max_native_rel_err_nse, rel_nse)
            max_native_err_kge = max(max_native_err_kge, err_kge)

            learn_infos.append({
                'variant': variant,
                'seed': seed,
                'n_train_samples': int(abl['n_train_samples']),
                'n_params': int(abl['n_params']),
                'saved_epoch': int(summary['saved_epoch']),
                'true_best_epoch': int(summary['true_best_epoch']),
                'train_hours': float(summary['train_hours']),
                'val_nse_best': float(summary['val_nse_median_best_model']),
                'test_nse_best': float(summary['test_nse_median_best_model']),
                'test_kge_best': float(summary['test_kge_median_best_model']),
                'native_max_err_nse': err_nse,
                'native_max_err_kge': err_kge,
                's0_replay_diff': float(scen_sum['s0_raw_max_abs_diff_vs_saved']),
            })
            curve = pd.read_csv(curve_path)
            curve_frames.append(
                pd.DataFrame({
                    'variant': variant,
                    'seed': seed,
                    'epoch': curve['epoch'].astype(int),
                    'train_loss': curve['loss huấn luyện'].astype(float),
                    'val_loss': curve['loss validation'].astype(float),
                    'val_nse_median': curve['NSE trung vị validation (tệp)'].astype(float),
                    'val_kge_median': curve['KGE trung vị validation (tệp)'].astype(float),
                    'test_nse_median': curve['NSE trung vị test'].astype(float),
                    'test_kge_median': curve['KGE trung vị test'].astype(float),
                    'train_minutes': curve['phút huấn luyện'].astype(float),
                })
            )

    if not args.allow_partial and (missing_jobs or len(contracts) != 126):
        raise RuntimeError(
            f'Strict mode requires 13/13 jobs and 126 contracts; missing={missing_jobs}, loaded={len(contracts)}'
        )
    if not ctx or not contracts:
        raise RuntimeError('No completed LOCO contracts found')

    q98_lookup = resolve_q98_thresholds(args.q98_csv, ctx['ids'])

    # Strict unified common mask across all loaded contracts
    common_mask = np.isfinite(ctx['obs']) & np.isfinite(ctx['pers'])
    for arr in contracts.values():
        common_mask &= np.isfinite(arr)

    per_basin_rows = []
    seed_rows = []
    for (variant, seed, scen), sim in sorted(contracts.items()):
        b_rows = []
        for j, bid in enumerate(ctx['ids']):
            m = compute_basin_metrics(ctx['obs'][:, j], sim[:, j], ctx['pers'][:, j], common_mask[:, j], q98_lookup[bid])
            b_rows.append(m)
            per_basin_rows.append({'variant': variant, 'seed': seed, 'scenario': scen, 'basin_id': bid, **m})
        bdf = pd.DataFrame(b_rows)
        s_row = {
            'variant': variant,
            'seed': seed,
            'scenario': scen,
            'finite_basins_nse': int(bdf['NSE'].notna().sum()),
            'finite_basins_q98': int(bdf['q98_RMSE'].notna().sum()),
            'basins_nse_gt_0_5': int((bdf['NSE'] > 0.5).sum()),
            'valid_pairs': int(bdf['n'].sum()),
            'valid_q98_pairs': int(bdf['n_q98'].sum()),
        }
        for mk in CORE_METRICS:
            s_row[f'{mk}_median'] = float(bdf[mk].median())
            s_row[f'{mk}_mean'] = float(bdf[mk].mean())
        seed_rows.append(s_row)

    per_basin_df = pd.DataFrame(per_basin_rows)
    seed_df = pd.DataFrame(seed_rows)

    base_seed = seed_df[seed_df['variant'] == 'full_bstar'].set_index(['scenario', 'seed'])
    fam_rows = []
    for (variant, scen), grp in seed_df.groupby(['variant', 'scenario'], sort=False):
        n_runs = len(grp)
        for mk in CORE_METRICS:
            vals = grp[f'{mk}_median'].dropna().to_numpy(dtype=np.float64)
            n_fin = int(vals.size)
            deltas = []
            for _, r in grp.iterrows():
                key = (scen, int(r['seed']))
                if key in base_seed.index:
                    sv = r[f'{mk}_median']
                    bv = base_seed.loc[key, f'{mk}_median']
                    if np.isfinite(sv) and np.isfinite(bv):
                        deltas.append(float(sv - bv))
            fam_rows.append({
                'variant': variant,
                'scenario': scen,
                'metric': mk,
                'n_seeds': n_runs,
                'mean_of_basin_medians': float(np.mean(vals)) if n_fin == n_runs and n_fin > 0 else np.nan,
                'sd_of_basin_medians': float(np.std(vals, ddof=1)) if n_runs == 3 and n_fin == 3 else np.nan,
                'mean_delta_vs_full_bstar': float(np.mean(deltas)) if len(deltas) == n_runs and deltas else np.nan,
                'sd_delta_vs_full_bstar': float(np.std(deltas, ddof=1)) if len(deltas) == 3 else np.nan,
                'valid_pairs_per_seed': int(grp['valid_pairs'].iloc[0]),
            })
    fam_df = pd.DataFrame(fam_rows)

    seed_rob_df, derived_pb_df = compute_robustness_tables(per_basin_df)
    rob_sum_df = compute_robustness_summary(seed_rob_df)
    all_pb_df = pd.concat([per_basin_df, derived_pb_df], ignore_index=True)

    paired_df = compute_paired_tests(all_pb_df)
    spearman_df, area_df = compute_attribute_and_area_tables(all_pb_df)
    learn_df = pd.DataFrame(learn_infos)
    curves_df = pd.concat(curve_frames, ignore_index=True) if curve_frames else pd.DataFrame()

    per_basin_df.to_csv(out_dir / 'LOCO_per_basin_metrics.csv', index=False)
    seed_df.to_csv(out_dir / 'LOCO_seed_summary.csv', index=False)
    fam_df.to_csv(out_dir / 'LOCO_family_summary.csv', index=False)
    seed_rob_df.to_csv(out_dir / 'LOCO_robustness_family_balanced.csv', index=False)
    rob_sum_df.to_csv(out_dir / 'LOCO_robustness_summary.csv', index=False)
    paired_df.to_csv(out_dir / 'LOCO_paired_wilcoxon_holm.csv', index=False)
    spearman_df.to_csv(out_dir / 'LOCO_attribute_spearman.csv', index=False)
    area_df.to_csv(out_dir / 'LOCO_area_quartile_breakdown.csv', index=False)
    learn_df.to_csv(out_dir / 'LOCO_learning_runs.csv', index=False)
    curves_df.to_csv(out_dir / 'LOCO_learning_curves.csv', index=False)

    checks = {
        'allow_partial': bool(args.allow_partial),
        'missing_jobs': missing_jobs,
        'contracts_loaded': len(contracts),
        'variants_loaded': sorted({v for v, _, _ in contracts}),
        'retrain_runs_loaded': len(learn_infos),
        'common_mask_valid_pairs': int(common_mask.sum()),
        'common_mask_valid_basins': int((common_mask.sum(axis=0) > 0).sum()),
        'max_s0_replay_diff': float(max_s0_replay_diff),
        'native_test_metrics_max_err_nse': float(max_native_err_nse),
        'native_test_metrics_max_rel_err_nse': float(max_native_rel_err_nse),
        'native_test_metrics_max_err_kge': float(max_native_err_kge),
        'complete_13_of_13': (not missing_jobs) and len(contracts) == 126,
        'all_passed': (not missing_jobs)
        and len(contracts) == 126
        and max_s0_replay_diff <= 2e-5
        and max_native_rel_err_nse <= 1e-6
        and max_native_err_kge <= 2e-5,
    }
    (out_dir / 'LOCO_evaluation_checks.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')

    files = sorted(p for p in out_dir.rglob('*') if p.is_file() and p.name != 'manifest.csv')
    manifest = pd.DataFrame([
        {'file': p.relative_to(out_dir).as_posix(), 'bytes': p.stat().st_size, 'sha256': sha256_file(p)}
        for p in files
    ])
    manifest.to_csv(out_dir / 'manifest.csv', index=False)
    print('Completed Component_Ablation_Evaluate:', json.dumps(checks))


if __name__ == '__main__':
    main()
