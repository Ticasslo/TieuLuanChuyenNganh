"""CPU Kaggle notebook: complete CS regression + Cosine similarity metrics & A1 pre-test q98 export."""

from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

A2_RUNS = ('SeqLSTM_Q', 'SeqLSTM_noQ', 'EncDec_Q', 'EncDec_noQ', 'D_FC', 'D_RA')
SCENARIOS = ('S0', 'S1_Q1', 'S1_Q3', 'S1_Q7', 'S2', 'S3', 'S4')
LEADS = (1, 2, 3, 4, 5, 6, 7)
SEEDS = (111, 222, 333)
H_CONFIGS = ('lstm_L2_x1_lr1e-3', 'mamba_L2_x1_lr1e-3')
H_MODES = ('past', 'hybrid', 'gefs', 'perfect')
D_CONFIGS = ('lstm_L2_x1_lr1e-3', 'mamba_L2_x1_lr1e-3', 's4d_L4_x1_lr1e-3')
METRIC_COLS = ('NSE', 'PNSE', 'KGE', 'r', 'MSE', 'RMSE', 'NRMSE_sigma', 'NRMSE_mean', 'Cosine_similarity')
VERIFY_METRICS = ('NSE', 'PNSE', 'KGE', 'r')
TOL = 1e-9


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


def family_of_run(run_name: str) -> tuple[str, int | None]:
    if run_name.startswith('DLinear_seed_'):
        return 'DLinear', int(run_name.rsplit('_', 1)[-1])
    m = re.match(r'^(.+)_seed(111|222|333)$', run_name)
    if m:
        return m.group(1), int(m.group(2))
    return run_name, None


def unique_file(root: Path, filename: str) -> Path:
    hits = sorted(Path(root).rglob(filename))
    if not hits:
        raise FileNotFoundError(f'Expected at least 1 {filename} under {root}, found 0')
    if len(hits) == 1:
        return hits[0]
    hashes = {sha256_file(p) for p in hits}
    if len(hashes) != 1:
        raise FileNotFoundError(f'Found {len(hits)} conflicting {filename} under {root}: {hits}')
    return hits[0]


def compute_metrics_float64(obs, sim, persistence, mask) -> dict:
    """Compute NSE, PNSE, KGE, r, MSE, RMSE, NRMSE_sigma, NRMSE_mean, and Cosine_similarity in float64."""
    o_all = np.asarray(obs, dtype=np.float64)
    s_all = np.asarray(sim, dtype=np.float64)
    p_all = np.asarray(persistence, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    n = int(m.sum())
    out = {k: np.nan for k in METRIC_COLS}
    out['n'] = n
    if n == 0:
        return out

    o = o_all[m]
    s = s_all[m]
    p = p_all[m]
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
            sigma_o = math.sqrt(vo / n)
            nrmse_sigma = rmse / sigma_o
            if abs(nrmse_sigma ** 2 - (1.0 - nse)) > 1e-12:
                raise FloatingPointError('Identity NRMSE_sigma^2 == 1 - NSE violated')
            out['NSE'] = nse
            out['NRMSE_sigma'] = nrmse_sigma

        if mo != 0.0:
            out['NRMSE_mean'] = rmse / abs(mo)

        alpha = math.sqrt(vs / vo) if vo > 0.0 else np.nan
        beta = (ms / mo) if mo != 0.0 else np.nan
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

    return out


def read_npz_sim(path: Path, expected_dates: pd.DatetimeIndex, expected_ids: tuple[str, ...]) -> np.ndarray:
    with np.load(path, allow_pickle=False) as d:
        dates = pd.DatetimeIndex(d['dates']).as_unit('ns')
        ids = tuple(basin_id(x) for x in d['basin_ids'])
        if not dates.equals(expected_dates) or ids != expected_ids:
            raise ValueError(f'Context mismatch in {path.name}')
        return np.array(d['sim_mm_day'], dtype=np.float64)


def load_a2_sims(a2_root: Path, dates: pd.DatetimeIndex, ids: tuple[str, ...]) -> dict[str, np.ndarray]:
    sims = {}
    for name in A2_RUNS:
        run_dir = a2_root / 'runs' / name
        pred_path = unique_file(run_dir, 'test_results.p')
        cfg = yaml.safe_load(unique_file(run_dir, 'config.yml').read_text(encoding='utf-8-sig'))
        clip = cfg.get('clip_targets_to_zero', [])
        clip_list = [clip] if isinstance(clip, str) else (clip or [])
        with pred_path.open('rb') as fp:
            saved = pickle.load(fp)
        key_map = {basin_id(k): k for k in saved}
        raw = np.full((len(dates), len(ids)), np.nan, dtype=np.float64)
        for j, bid in enumerate(ids):
            xr_ = saved[key_map[bid]]['1D']['xr']
            raw[:, j] = xr_['qmax_sim'].transpose('date', 'time_step').values[:, 0]
        sims[name] = np.maximum(raw, 0.0) if 'qmax' in clip_list else raw
    return sims


def score_table(
    source_table: str,
    period: str,
    scenario: str,
    lead: int,
    ids: tuple[str, ...],
    obs: np.ndarray,
    persistence: np.ndarray,
    sim_by_run: dict[str, np.ndarray],
    shared_mask: np.ndarray,
    eval_ref_df: pd.DataFrame,
) -> tuple[list[dict], list[dict], float]:
    """Compute seed medians and cross-verify against Evaluation V13 common_source_all rows."""
    eval_sub = eval_ref_df[eval_ref_df['scope'] == 'common_source_all'].copy()
    eval_sub['basin_id'] = eval_sub['basin_id'].map(basin_id)
    eval_idx = eval_sub.set_index(['run', 'basin_id'])
    expected_runs = set(eval_sub['run'].unique())
    if set(sim_by_run) != expected_runs:
        raise ValueError(
            f'{source_table}: run set mismatch! missing={sorted(expected_runs - set(sim_by_run))}, '
            f'extra={sorted(set(sim_by_run) - expected_runs)}'
        )

    max_err = 0.0
    seed_rows = []
    per_run_basin_metrics = {}
    for run_name in sorted(sim_by_run):
        sim = sim_by_run[run_name]
        rows_b = []
        for j, bid in enumerate(ids):
            m = compute_metrics_float64(obs[:, j], sim[:, j], persistence[:, j], shared_mask[:, j])
            ref_row = eval_idx.loc[(run_name, bid)]
            if int(ref_row['n']) != m['n']:
                raise ValueError(f'{source_table} {run_name} basin {bid}: n mismatch {m["n"]} vs {ref_row["n"]}')
            for mk in VERIFY_METRICS:
                rv = float(ref_row[mk]) if pd.notna(ref_row[mk]) else np.nan
                ov = float(m[mk])
                if np.isnan(rv) != np.isnan(ov):
                    raise ValueError(f'{source_table} {run_name} {bid} {mk}: NaN mismatch')
                if np.isfinite(rv):
                    err = abs(rv - ov)
                    max_err = max(max_err, err)
                    if err > TOL:
                        raise ValueError(f'{source_table} {run_name} {bid} {mk}: err={err} > {TOL}')
            rows_b.append(m)

        bdf = pd.DataFrame(rows_b)
        per_run_basin_metrics[run_name] = bdf
        fam, seed = family_of_run(run_name)
        valid_nse = int(bdf['NSE'].notna().sum())
        row_out = {
            'source_table': source_table,
            'period': period,
            'scenario': scenario,
            'lead': lead,
            'scope': 'common_source_all',
            'run': run_name,
            'family': fam,
            'seed': '' if seed is None else seed,
            'finite_basins': valid_nse,
            'valid_pairs': int(bdf['n'].sum()),
            'basins_nse_gt_0_5': int((bdf['NSE'] > 0.5).sum()),
        }
        for mk in METRIC_COLS:
            row_out[f'{mk}_median'] = float(bdf[mk].median())
            row_out[f'{mk}_mean'] = float(bdf[mk].mean())
        seed_rows.append(row_out)

    # Aggregate 3-seed mean +- sample SD
    seed_df = pd.DataFrame(seed_rows)
    fam_rows = []
    for fam, grp in seed_df.groupby('family', sort=True):
        n_runs = len(grp)
        for mk in METRIC_COLS:
            vals = grp[f'{mk}_median'].dropna().to_numpy(dtype=np.float64)
            n_fin = int(vals.size)
            mean_v = float(np.mean(vals)) if (n_runs == 1 and n_fin == 1) or (n_runs == n_fin and n_fin > 0) else np.nan
            sd_v = float(np.std(vals, ddof=1)) if n_runs == 3 and n_fin == 3 else np.nan
            fam_rows.append({
                'source_table': source_table,
                'period': period,
                'scenario': scenario,
                'lead': lead,
                'scope': 'common_source_all',
                'family': fam,
                'metric': mk,
                'n_runs': n_runs,
                'n_finite_runs': n_fin,
                'mean_of_basin_medians': mean_v,
                'sd_of_basin_medians': sd_v,
                'finite_basins_min': int(grp['finite_basins'].min()),
                'finite_basins_max': int(grp['finite_basins'].max()),
                'valid_pairs_min': int(grp['valid_pairs'].min()),
                'valid_pairs_max': int(grp['valid_pairs'].max()),
                'status': 'ok' if n_fin == n_runs else 'undefined',
            })
    return seed_rows, fam_rows, max_err


def main() -> None:
    is_kaggle = Path('/kaggle/working').exists()
    input_root = Path(os.environ.get('COSINE_INPUT_ROOT', '/kaggle/input' if is_kaggle else '.'))
    work_dir = Path('/kaggle/working') if is_kaggle else Path('cosine_reg_work')
    out_dir = work_dir / 'cosine_reg_output'
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pre-test A1 q98 thresholds
    a1_path = unique_file(input_root, 'A1_P10_qmax_level_thresholds.csv')
    levels = pd.read_csv(a1_path, dtype={'basin_id': str})
    levels['basin_id'] = levels['basin_id'].map(basin_id)
    if len(levels) != 451 or levels['basin_id'].duplicated().any():
        raise ValueError('A1_P10_qmax_level_thresholds.csv must have 451 unique basins')
    if not (levels['reference_start'].eq('1981-01-01').all() and levels['reference_end'].eq('2013-12-31').all()):
        raise ValueError('A1 thresholds do not match pre-test reference 1981-2013')
    bounds = levels[['q30_mm_day', 'q80_mm_day', 'q98_mm_day']].to_numpy(dtype=np.float64)
    if not np.isfinite(bounds).all() or (bounds < 0).any() or not (np.diff(bounds, axis=1) > 0).all():
        raise ValueError('Invalid q30/q80/q98 threshold ordering')
    levels.to_csv(out_dir / 'A1_pretest_q98_thresholds.csv', index=False)

    # 2. Discover A3 context, Evaluation V13, and compare roots
    eval_summary_path = unique_file(input_root, 'Evaluation_summary.json')
    eval_root = eval_summary_path.parent

    a3_pers_path = unique_file(input_root, 'A3_persistence_predictions.npz')
    a3_root = a3_pers_path.parent
    with np.load(a3_pers_path, allow_pickle=False) as d:
        dates = pd.DatetimeIndex(d['dates']).as_unit('ns')
        ids = tuple(basin_id(x) for x in d['basin_ids'])
        obs = np.array(d['obs_source_mm_day'], dtype=np.float64)
        pers = np.array(d['persistence_qmax_mm_day'], dtype=np.float64)
        pers_aux = np.array(d['persistence_qmean_aux_mm_day'], dtype=np.float64)
    if tuple(levels['basin_id']) != ids and set(levels['basin_id']) != set(ids):
        raise ValueError('A1 basin_ids mismatch A3')

    a2_roots = [p.parent for p in sorted(input_root.rglob('environment.json')) if all((p.parent / 'runs' / r).is_dir() for r in A2_RUNS)]
    if len(a2_roots) != 1:
        raise ValueError(f'Expected 1 A2 root, found {a2_roots}')
    a2_root = a2_roots[0]

    a4_root = unique_file(input_root, 'a4_summary.json').parent
    b0_root = unique_file(input_root, 'b0_summary.json').parent
    b1_root = unique_file(input_root, 'b1_summary.json').parent
    b2_root = unique_file(input_root, 'b2_summary.json').parent
    b3_root = unique_file(input_root, 'b3_summary.json').parent
    c2_root = unique_file(input_root, 'c2_summary.json').parent
    c2_scen_root = unique_file(input_root, 'c2_scenarios_summary.json').parent
    d_root = unique_file(input_root, 'd_summary.json').parent

    # 3. Main S0 Evaluation_metrics.csv (56 runs)
    main_sims: dict[str, np.ndarray] = {}
    main_sims.update(load_a2_sims(a2_root, dates, ids))
    main_sims['Persistence_qmax'] = pers
    main_sims['Persistence_qmean_aux'] = pers_aux
    for seed in SEEDS:
        with np.load(unique_file(a3_root / 'dlinear' / f'seed_{seed}', 'test_predictions.npz'), allow_pickle=False) as d:
            main_sims[f'DLinear_seed_{seed}'] = np.array(d['sim_mm_day'], dtype=np.float64)
    for cmp_root in (a4_root, b0_root, b1_root, b2_root, b3_root, c2_root):
        for p in sorted((cmp_root / 'contracts').glob('*_test_S0_lead1.npz')):
            with np.load(p, allow_pickle=False) as d:
                meta = json.loads(str(d['metadata_json'].item()))
                main_sims[meta['run']] = np.array(d['sim_mm_day'], dtype=np.float64)

    main_mask = np.isfinite(obs) & np.isfinite(pers)
    for arr in main_sims.values():
        main_mask &= np.isfinite(arr)

    all_seed_rows: list[dict] = []
    all_fam_rows: list[dict] = []
    max_verify_err = 0.0

    sr, fr, err = score_table(
        'Evaluation_metrics.csv',
        'test',
        'S0',
        1,
        ids,
        obs,
        pers,
        main_sims,
        main_mask,
        pd.read_csv(eval_root / 'Evaluation_metrics.csv', dtype={'basin_id': str}),
    )
    all_seed_rows.extend(sr)
    all_fam_rows.extend(fr)
    max_verify_err = max(max_verify_err, err)

    # 4. C2 Scenarios (S0..S4)
    c2_mask_npz = eval_root / 'C2_scenarios' / 'Evaluation_C2_scenarios_common_mask.npz'
    with np.load(c2_mask_npz, allow_pickle=False) as d:
        scen_mask = np.array(d['mask'], dtype=bool)
    c2_only_sims = {k: v for k, v in main_sims.items() if k.startswith('SF_') and '_C2_seed' in k}
    for scen in SCENARIOS:
        if scen == 'S0':
            scen_sims = dict(c2_only_sims)
        else:
            scen_sims = {}
            for base_run in c2_only_sims:
                p = unique_file(c2_scen_root / 'contracts', f'{base_run}_test_{scen}_lead1.npz')
                scen_sims[base_run] = read_npz_sim(p, dates, ids)
        scen_sims['Persistence_qmax'] = pers
        rel_tbl = f'C2_scenarios/Evaluation_C2_scenarios_metrics_{scen}.csv'
        sr, fr, err = score_table(
            rel_tbl,
            'test',
            scen,
            1,
            ids,
            obs,
            pers,
            scen_sims,
            scen_mask,
            pd.read_csv(eval_root / rel_tbl, dtype={'basin_id': str}),
        )
        all_seed_rows.extend(sr)
        all_fam_rows.extend(fr)
        max_verify_err = max(max_verify_err, err)

    # 5. Multi-lead H (leads 1..7)
    h_mask_npz = eval_root / 'H' / 'Evaluation_H_common_mask.npz'
    with np.load(h_mask_npz, allow_pickle=False) as d:
        h_mask = np.array(d['mask'], dtype=bool)
        h_dates = pd.DatetimeIndex(d['dates']).as_unit('ns')
    trim = LEADS[-1] - 1
    obs_h = obs[trim:-trim]
    source_q = np.vstack((pers[:1], obs))
    for lead in LEADS:
        pers_h = source_q[LEADS[-1] - lead : len(source_q) - trim - lead]
        h_sims = {'Persistence_qmax': pers_h}
        for cfg_name in H_CONFIGS:
            for mode in H_MODES:
                for seed in SEEDS:
                    run_name = f'SF_{cfg_name}_H{mode}_seed{seed}'
                    p = unique_file(input_root, f'{run_name}_test_S0_lead{lead}.npz')
                    h_sims[run_name] = read_npz_sim(p, h_dates, ids)
        rel_tbl = f'H/Evaluation_H_metrics_lead{lead}.csv'
        sr, fr, err = score_table(
            rel_tbl,
            'test',
            'S0',
            lead,
            ids,
            obs_h,
            pers_h,
            h_sims,
            h_mask,
            pd.read_csv(eval_root / rel_tbl, dtype={'basin_id': str}),
        )
        all_seed_rows.extend(sr)
        all_fam_rows.extend(fr)
        max_verify_err = max(max_verify_err, err)

    # 6. 730-day window D vs 365-day C2
    d_mask_npz = eval_root / 'D' / 'Evaluation_D_common_mask.npz'
    with np.load(d_mask_npz, allow_pickle=False) as d:
        d_mask = np.array(d['mask'], dtype=bool)
    d_sims = {'Persistence_qmax': pers}
    for cfg_name in D_CONFIGS:
        for seed in SEEDS:
            c2_k = f'SF_{cfg_name}_C2_seed{seed}'
            d_k = f'SF_{cfg_name}_D_seed{seed}'
            d_sims[c2_k] = c2_only_sims[c2_k]
            d_sims[d_k] = read_npz_sim(unique_file(d_root / 'contracts', f'{d_k}_test_S0_lead1.npz'), dates, ids)
    rel_tbl = 'D/Evaluation_D_metrics.csv'
    sr, fr, err = score_table(
        rel_tbl, 'test', 'S0', 1, ids, obs, pers, d_sims, d_mask, pd.read_csv(eval_root / rel_tbl, dtype={'basin_id': str})
    )
    all_seed_rows.extend(sr)
    all_fam_rows.extend(fr)
    max_verify_err = max(max_verify_err, err)

    pd.DataFrame(all_seed_rows).to_csv(out_dir / 'cosine_regression_seed_scores.csv', index=False)
    pd.DataFrame(all_fam_rows).to_csv(out_dir / 'cosine_regression_family_scores.csv', index=False)

    checks = {
        'tables_verified': 16,
        'seed_rows': len(all_seed_rows),
        'family_rows': len(all_fam_rows),
        'max_abs_diff_vs_evaluation_v13': max_verify_err,
        'tolerance': TOL,
        'a1_pretest_q98_basins': len(levels),
        'all_passed': max_verify_err <= TOL and len(levels) == 451,
    }
    (out_dir / 'verification_checks.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')

    files = sorted(p for p in out_dir.rglob('*') if p.is_file() and p.name != 'manifest.csv')
    manifest = pd.DataFrame([
        {'file': p.relative_to(work_dir).as_posix(), 'bytes': p.stat().st_size, 'sha256': sha256_file(p)}
        for p in files
    ])
    manifest.to_csv(out_dir / 'manifest.csv', index=False)
    print('Completed 07_CosineAndRegression_Complete:', checks)


if __name__ == '__main__':
    main()
