"""Unified common-mask evaluator for all 15 retrain + 15 inference-only + 3 full-replay source ablation runs."""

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
ABL_DIR = ROOT / 'Workspace' / '05_Training' / '18_Source_Ablation'
DOWNLOADS_DIR = ABL_DIR / 'downloads'
INFER_OUT_DIR = DOWNLOADS_DIR / '18_ABL_InferenceOnly' / 'abl_infer_output'
DEFAULT_TABLES_DIR = ABL_DIR / 'Tables'
DEFAULT_CONTRACTS_DIR = ABL_DIR / 'contracts'
DEFAULT_Q98_PATHS = (
    DEFAULT_TABLES_DIR / 'A1_pretest_q98_thresholds.csv',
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

SOURCES = ('era5l', 'eobs', 'mswep', 'gleam', 'q')
SEEDS = (111, 222, 333)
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
PAIRED_TEST_METRICS = (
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
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open('rb') as fp:
        for block in iter(lambda: fp.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def basin_id(val) -> str:
    """Normalize integer catchment ID strings reliably."""
    s = str(val).strip()
    if s.endswith('.0') and s[:-2].lstrip('-').isdigit():
        s = s[:-2]
    return str(int(s))


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Adjust finite p-values using Holm-Bonferroni step-down procedure."""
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
    obs: np.ndarray,
    sim: np.ndarray,
    pers: np.ndarray,
    mask: np.ndarray,
    q98_thresh: float,
) -> dict[str, float | int]:
    """Compute continuous, cosine, normalized-RMSE, and pre-test q98 tail metrics in float64."""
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
            if abs(nrmse_sigma ** 2 - (1.0 - nse)) > 1e-12:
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
    """Load official A1 pre-test (1981-2013) q98 thresholds in mm/day."""
    path = q98_csv
    if path is None:
        for cand in DEFAULT_Q98_PATHS:
            if cand.exists():
                path = cand
                break
    if path is None or not path.exists():
        raise FileNotFoundError(
            'Missing A1_pretest_q98_thresholds.csv; run 07_CosineAndRegression_Complete first or pass --q98-csv'
        )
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


def load_context_and_inference(allow_partial: bool) -> tuple[dict, dict[tuple[str, str, int], np.ndarray], dict]:
    """Load full_replay context, replay_verification check, and all 15 inference_only predictions."""
    replay_json = INFER_OUT_DIR / 'replay_verification.json'
    if not replay_json.exists():
        raise FileNotFoundError(f'Missing {replay_json}')
    replay_info = json.loads(replay_json.read_text(encoding='utf-8'))
    if not replay_info.get('all_seeds_exact_replay', False):
        raise ValueError(f'replay_verification.json did not pass exact replay: {replay_info}')

    ctx: dict = {}
    sims: dict[tuple[str, str, int], np.ndarray] = {}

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

    for seed in SEEDS:
        p = INFER_OUT_DIR / 'contracts' / f'ABL_infer_full_replay_seed{seed}_test_S0_lead1.npz'
        dates, ids, area, obs, pers, sim = _read_npz(p)
        if not ctx:
            ctx = {'dates': dates, 'ids': ids, 'area': area, 'obs': obs, 'pers': pers}
        else:
            if not dates.equals(ctx['dates']) or ids != ctx['ids']:
                raise ValueError(f'Context mismatch in {p.name}')
            if not np.array_equal(obs, ctx['obs'], equal_nan=True) or not np.array_equal(pers, ctx['pers'], equal_nan=True):
                raise ValueError(f'Canonical obs/pers mismatch in {p.name}')
        sims[('full_replay', 'full', seed)] = sim

    for src in SOURCES:
        for seed in SEEDS:
            p = INFER_OUT_DIR / 'contracts' / f'ABL_infer_without_{src}_seed{seed}_test_S0_lead1.npz'
            if not p.exists():
                if allow_partial:
                    continue
                raise FileNotFoundError(f'Missing {p}')
            dates, ids, _, obs, pers, sim = _read_npz(p)
            if not dates.equals(ctx['dates']) or ids != ctx['ids']:
                raise ValueError(f'Context mismatch in {p.name}')
            if not np.array_equal(obs, ctx['obs'], equal_nan=True) or not np.array_equal(pers, ctx['pers'], equal_nan=True):
                raise ValueError(f'Canonical obs/pers mismatch in {p.name}')
            sims[('inference_only', src, seed)] = sim

    return ctx, sims, replay_info


def verify_and_load_retrain_run(
    src: str,
    seed: int,
    ctx: dict,
    contracts_dir: Path,
    export_contracts: bool,
) -> tuple[np.ndarray, dict, pd.DataFrame, float]:
    """Verify completed retrain run, cross-check native test_metrics.csv, export contract NPZ, and return sim + curve."""
    run_root = DOWNLOADS_DIR / f'18_ABL_without_{src}_Seed{seed}'
    vc_path = run_root / 'verified_complete.json'
    b3_out = run_root / 'b3_output'
    sa_path = b3_out / 'source_ablation.json'
    sum_path = b3_out / f'summary_ABL_without_{src}_seed{seed}.json'
    curve_path = b3_out / f'curve_ABL_without_{src}_seed{seed}.csv'
    manifest_path = b3_out / 'manifest.csv'

    for req in (vc_path, sa_path, sum_path, curve_path, manifest_path):
        if not req.exists():
            raise FileNotFoundError(f'Missing retrain artifact: {req}')

    sa = json.loads(sa_path.read_text(encoding='utf-8'))
    if sa.get('source') != src or sa.get('mode') != 'retrain' or int(sa.get('seed', -1)) != seed:
        raise ValueError(f'source_ablation.json identity mismatch in {sa_path}')
    if len(sa.get('checks', [])) != 5 or not all(all(bool(v) for k, v in row.items() if k != 'source') for row in sa['checks']):
        raise ValueError(f'source_ablation.json self-checks failed in {sa_path}')

    summary = json.loads(sum_path.read_text(encoding='utf-8'))
    if not summary.get('evaluation_checks_passed') or not summary.get('mask_preflight', {}).get('passed'):
        raise ValueError(f'Summary gate checks failed in {sum_path}')
    if int(summary.get('expected_test_NSE_IDs', 0)) != 451 or int(summary.get('actual_test_NSE_IDs', 0)) != 451:
        raise ValueError(f'Unexpected test basin count in {sum_path}')

    pred_hits = sorted((run_root / 'b3_runs').glob(f'ABL_without_{src}_seed{seed}_*/test/best_model/test_results.p'))
    if len(pred_hits) != 1:
        raise FileNotFoundError(f'Expected 1 test_results.p for {src} seed {seed}, found {pred_hits}')
    pred_path = pred_hits[0]
    run_dir = pred_path.parents[2]
    cfg_path = run_dir / 'config.yml'
    tm_path = pred_path.parent / 'test_metrics.csv'

    # Verify SHA-256 & byte size against b3_output/manifest.csv
    man_df = pd.read_csv(manifest_path)
    man_idx = {str(r['file']).replace('\\', '/'): (int(r['bytes']), str(r['sha256']).lower()) for _, r in man_df.iterrows()}
    for chk_path in (sa_path, sum_path, curve_path, pred_path, tm_path, cfg_path):
        rel = chk_path.relative_to(run_root).as_posix()
        if rel not in man_idx:
            raise ValueError(f'Missing {rel} in {manifest_path}')
        exp_bytes, exp_sha = man_idx[rel]
        if chk_path.stat().st_size != exp_bytes or sha256_file(chk_path).lower() != exp_sha:
            raise ValueError(f'SHA-256/byte mismatch for {chk_path} vs {manifest_path}')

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
        d_xr = pd.DatetimeIndex(xr_['date'].values).as_unit('ns')
        if not d_xr.equals(dates):
            raise ValueError(f'Date mismatch in {pred_path} basin {bid}')
        obs_native[:, j] = xr_['qmax_obs'].transpose('date', 'time_step').values[:, 0]
        raw[:, j] = xr_['qmax_sim'].transpose('date', 'time_step').values[:, 0]

    sim = np.maximum(raw, 0.0) if clip_to_zero else raw

    # Cross-verify native test_metrics.csv
    tm_df = pd.read_csv(tm_path, dtype={'basin': str})
    tm_df['basin'] = tm_df['basin'].map(basin_id)
    tm_idx = tm_df.set_index('basin')
    native_tol = {'NSE': 1e-6, 'KGE': 2e-5}
    native_err = {'NSE': 0.0, 'KGE': 0.0}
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
                    raise ValueError(f'Native test_metrics finite mismatch (metric NaN) {src} seed {seed} {bid} {mk}')
                err = float(np.nanmin(diffs))
                native_err[mk] = max(native_err[mk], err)
                if not np.isfinite(err) or err > native_tol[mk]:
                    raise ValueError(f'Native test_metrics mismatch {src} seed {seed} {bid} {mk}: err={err} > tol={native_tol[mk]}')

    if export_contracts:
        contracts_dir.mkdir(parents=True, exist_ok=True)
        out_npz = contracts_dir / f'ABL_retrain_without_{src}_seed{seed}_test_S0_lead1.npz'
        meta = {
            'mode': 'retrain',
            'source': src,
            'seed': seed,
            'period': 'test',
            'scenario': 'S0',
            'lead': 1,
            'library_commit': summary.get('library_commit'),
            'clip_to_zero': clip_to_zero,
            'run_dir': run_dir.name,
        }
        np.savez_compressed(
            out_npz,
            dates=dates.strftime('%Y-%m-%d').to_numpy(),
            basin_ids=np.asarray(ids),
            area_gov_km2=ctx['area'],
            obs_mm_day=ctx['obs'],
            persistence_mm_day=ctx['pers'],
            sim_raw_mm_day=raw,
            sim_mm_day=sim,
            metadata_json=np.asarray(json.dumps(meta)),
        )

    curve = pd.read_csv(curve_path)
    curve_clean = pd.DataFrame({
        'source': src,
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
    info = {
        'source': src,
        'seed': seed,
        'saved_epoch': int(summary['saved_epoch']),
        'true_best_epoch': int(summary['true_best_epoch']),
        'train_hours': float(summary['train_hours']),
        'val_nse_best': float(summary['val_nse_median_best_model']),
        'test_nse_best': float(summary['test_nse_median_best_model']),
        'test_kge_best': float(summary['test_kge_median_best_model']),
        'native_max_err_nse': native_err['NSE'],
        'native_max_err_kge': native_err['KGE'],
        'native_max_err': max(native_err.values()),
    }
    return sim, info, curve_clean, native_err['NSE'], native_err['KGE']


def compute_paired_tests(per_basin_df: pd.DataFrame) -> pd.DataFrame:
    """Compute 3-seed per-basin averaged paired Wilcoxon tests + Holm-Bonferroni across 5 sources."""
    base = per_basin_df[per_basin_df['experiment_type'] == 'full_replay'].copy()
    base_b = base.groupby('basin_id')[list(PAIRED_TEST_METRICS)].mean()
    # Require finite across all 3 seeds in baseline for each metric
    base_cnt = base.groupby('basin_id')[list(PAIRED_TEST_METRICS)].count()

    rows = []
    for exp_type in ('retrain', 'inference_only'):
        sub_exp = per_basin_df[per_basin_df['experiment_type'] == exp_type]
        if sub_exp.empty:
            continue
        present_sources = [s for s in SOURCES if s in set(sub_exp['source'])]
        for metric in PAIRED_TEST_METRICS:
            cand_rows = []
            raw_pvals = []
            for src in present_sources:
                sub = sub_exp[sub_exp['source'] == src]
                seeds_here = sorted(sub['seed'].unique())
                req_seeds = len(seeds_here)
                abl_b = sub.groupby('basin_id')[metric].mean()
                abl_cnt = sub.groupby('basin_id')[metric].count()
                valid_ids = [
                    bid
                    for bid in abl_b.index
                    if bid in base_b.index
                    and base_cnt.loc[bid, metric] == 3
                    and abl_cnt.loc[bid] == req_seeds
                    and np.isfinite(base_b.loc[bid, metric])
                    and np.isfinite(abl_b.loc[bid])
                ]
                diffs = (abl_b.loc[valid_ids] - base_b.loc[valid_ids, metric]).to_numpy(dtype=np.float64)
                sd_d = float(np.std(diffs, ddof=1)) if len(diffs) >= 2 else np.nan
                mean_d = float(np.mean(diffs)) if len(diffs) else np.nan
                med_d = float(np.median(diffs)) if len(diffs) else np.nan
                dz = (mean_d / sd_d) if (np.isfinite(sd_d) and sd_d > 0.0) else np.nan
                degraded = (diffs > 0.0) if metric in LOWER_BETTER else (diffs < 0.0)
                pct_deg = float(100.0 * np.mean(degraded)) if len(diffs) else np.nan
                nz = diffs[diffs != 0.0]
                if len(nz) >= 10:
                    res = wilcoxon(diffs, zero_method='wilcox', alternative='two-sided')
                    stat_v, p_v = float(res.statistic), float(res.pvalue)
                else:
                    stat_v, p_v = np.nan, np.nan
                cand_rows.append({
                    'experiment_type': exp_type,
                    'source': src,
                    'metric': metric,
                    'n_seeds': req_seeds,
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
            adj = holm_bonferroni(raw_pvals)
            for row, ph in zip(cand_rows, adj):
                row['p_holm'] = ph
                rows.append(row)
    return pd.DataFrame(rows)


def compute_hydro_correlations(per_basin_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Spearman correlations between basin delta NSE and catchment attributes."""
    if not ATTR_CSV.exists():
        raise FileNotFoundError(f'Missing {ATTR_CSV}')
    attr = pd.read_csv(ATTR_CSV, sep=';')
    attr['basin_id'] = attr['ID'].map(basin_id)
    attr = attr.set_index('basin_id')

    base = per_basin_df[per_basin_df['experiment_type'] == 'full_replay']
    base_nse = base[base.groupby('basin_id')['NSE'].transform('count') == 3].groupby('basin_id')['NSE'].mean()

    rows = []
    for exp_type in ('retrain', 'inference_only'):
        sub_exp = per_basin_df[per_basin_df['experiment_type'] == exp_type]
        if sub_exp.empty:
            continue
        for src in [s for s in SOURCES if s in set(sub_exp['source'])]:
            sub = sub_exp[sub_exp['source'] == src]
            req = len(sub['seed'].unique())
            abl_nse = sub[sub.groupby('basin_id')['NSE'].transform('count') == req].groupby('basin_id')['NSE'].mean()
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
                    'experiment_type': exp_type,
                    'source': src,
                    'attribute': col,
                    'n_basins': int(valid.sum()),
                    'spearman_rho_delta_nse': rho_v,
                    'p_value': p_v,
                })
                pvals.append(p_v)
            for row, ph in zip(tmp_rows, holm_bonferroni(pvals)):
                row['p_holm_within_source'] = ph
                rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description='Evaluate all 15 retrain + 15 inference-only ablation runs.')
    parser.add_argument('--allow-partial', action='store_true', help='Allow incomplete retrain set during monitoring.')
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_TABLES_DIR)
    parser.add_argument('--contracts-dir', type=Path, default=DEFAULT_CONTRACTS_DIR)
    parser.add_argument('--q98-csv', type=Path, default=None)
    parser.add_argument('--skip-contract-export', action='store_true')
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx, sims, replay_info = load_context_and_inference(args.allow_partial)
    q98_lookup = resolve_q98_thresholds(args.q98_csv, ctx['ids'])

    retrain_infos = []
    curve_frames = []
    max_native_err_nse = 0.0
    max_native_err_kge = 0.0
    missing_retrains = []
    for src in SOURCES:
        for seed in SEEDS:
            vc = DOWNLOADS_DIR / f'18_ABL_without_{src}_Seed{seed}' / 'verified_complete.json'
            if not vc.exists():
                missing_retrains.append(f'without_{src}_Seed{seed}')
                continue
            sim, info, curve_df, err_nse, err_kge = verify_and_load_retrain_run(
                src, seed, ctx, args.contracts_dir, not args.skip_contract_export
            )
            sims[('retrain', src, seed)] = sim
            retrain_infos.append(info)
            curve_frames.append(curve_df)
            max_native_err_nse = max(max_native_err_nse, err_nse)
            max_native_err_kge = max(max_native_err_kge, err_kge)

    if not args.allow_partial and missing_retrains:
        raise RuntimeError(f'Missing {len(missing_retrains)} retrain runs in strict mode: {missing_retrains}')

    # Unified strict common mask across every run included in this evaluation
    common_mask = np.isfinite(ctx['obs']) & np.isfinite(ctx['pers'])
    for arr in sims.values():
        common_mask &= np.isfinite(arr)

    per_basin_rows = []
    seed_rows = []
    for (exp_type, src, seed), sim in sorted(sims.items()):
        mode_lbl = 'full_replay' if exp_type == 'full_replay' else f'{exp_type}_without_{src}'
        b_rows = []
        for j, bid in enumerate(ctx['ids']):
            m = compute_basin_metrics(ctx['obs'][:, j], sim[:, j], ctx['pers'][:, j], common_mask[:, j], q98_lookup[bid])
            b_rows.append(m)
            per_basin_rows.append({
                'experiment_type': exp_type,
                'source': src,
                'mode': mode_lbl,
                'seed': seed,
                'basin_id': bid,
                **m,
            })
        bdf = pd.DataFrame(b_rows)
        s_row = {
            'experiment_type': exp_type,
            'source': src,
            'mode': mode_lbl,
            'seed': seed,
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

    # Family summary + delta vs full_replay (paired across seeds 111/222/333 when available)
    base_seed = seed_df[seed_df['experiment_type'] == 'full_replay'].set_index('seed')
    fam_rows = []
    for (exp_type, src), grp in seed_df.groupby(['experiment_type', 'source'], sort=True):
        n_runs = len(grp)
        for mk in CORE_METRICS:
            vals = grp[f'{mk}_median'].dropna().to_numpy(dtype=np.float64)
            n_fin = int(vals.size)
            deltas = []
            for _, r in grp.iterrows():
                sv = r[f'{mk}_median']
                bv = base_seed.loc[int(r['seed']), f'{mk}_median']
                if np.isfinite(sv) and np.isfinite(bv):
                    deltas.append(float(sv - bv))
            fam_rows.append({
                'experiment_type': exp_type,
                'source': src,
                'metric': mk,
                'n_seeds': n_runs,
                'n_finite_seeds': n_fin,
                'mean_of_basin_medians': float(np.mean(vals)) if n_fin == n_runs and n_fin > 0 else np.nan,
                'sd_of_basin_medians': float(np.std(vals, ddof=1)) if n_runs == 3 and n_fin == 3 else np.nan,
                'mean_delta_vs_full': float(np.mean(deltas)) if len(deltas) == n_runs and deltas else np.nan,
                'sd_delta_vs_full': float(np.std(deltas, ddof=1)) if n_runs == 3 and len(deltas) == 3 else np.nan,
                'valid_pairs_per_seed': int(grp['valid_pairs'].iloc[0]),
            })
    fam_df = pd.DataFrame(fam_rows)

    paired_df = compute_paired_tests(per_basin_df)
    hydro_df = compute_hydro_correlations(per_basin_df)

    learn_df = pd.DataFrame(retrain_infos)
    if not learn_df.empty:
        learn_summary_df = (
            learn_df.groupby('source', as_index=False)
            .agg(
                n_seeds=('seed', 'count'),
                saved_epoch_mean=('saved_epoch', 'mean'),
                saved_epoch_sd=('saved_epoch', 'std'),
                train_hours_mean=('train_hours', 'mean'),
                train_hours_sd=('train_hours', 'std'),
                val_nse_mean=('val_nse_best', 'mean'),
                val_nse_sd=('val_nse_best', 'std'),
                test_nse_mean=('test_nse_best', 'mean'),
                test_nse_sd=('test_nse_best', 'std'),
                test_kge_mean=('test_kge_best', 'mean'),
                test_kge_sd=('test_kge_best', 'std'),
            )
        )
    else:
        learn_summary_df = pd.DataFrame()
    curves_df = pd.concat(curve_frames, ignore_index=True) if curve_frames else pd.DataFrame()

    per_basin_df.to_csv(out_dir / 'Ablation_per_basin.csv', index=False)
    seed_df.to_csv(out_dir / 'Ablation_seed_summary.csv', index=False)
    fam_df.to_csv(out_dir / 'Ablation_family_summary.csv', index=False)
    paired_df.to_csv(out_dir / 'Ablation_paired_wilcoxon_holm.csv', index=False)
    hydro_df.to_csv(out_dir / 'Ablation_hydrological_spearman.csv', index=False)
    learn_df.to_csv(out_dir / 'Ablation_learning_runs.csv', index=False)
    learn_summary_df.to_csv(out_dir / 'Ablation_learning_summary.csv', index=False)
    curves_df.to_csv(out_dir / 'Ablation_learning_curves.csv', index=False)

    checks = {
        'allow_partial': bool(args.allow_partial),
        'retrain_runs_loaded': len(retrain_infos),
        'missing_retrain_runs': missing_retrains,
        'inference_runs_loaded': sum(1 for k in sims if k[0] == 'inference_only'),
        'full_replay_runs_loaded': sum(1 for k in sims if k[0] == 'full_replay'),
        'common_mask_valid_pairs': int(common_mask.sum()),
        'common_mask_valid_basins': int((common_mask.sum(axis=0) > 0).sum()),
        'replay_max_abs_diff': float(replay_info['overall_max_abs_diff']),
        'native_test_metrics_max_err_nse': float(max_native_err_nse),
        'native_test_metrics_max_err_kge': float(max_native_err_kge),
        'native_test_metrics_max_err': float(max(max_native_err_nse, max_native_err_kge)),
        'complete_15_of_15': len(retrain_infos) == 15 and not missing_retrains,
    }
    (out_dir / 'Ablation_evaluation_checks.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')

    files = sorted(p for p in out_dir.rglob('*') if p.is_file() and p.name != 'manifest.csv')
    manifest = pd.DataFrame([
        {'file': p.relative_to(out_dir).as_posix(), 'bytes': p.stat().st_size, 'sha256': sha256_file(p)}
        for p in files
    ])
    manifest.to_csv(out_dir / 'manifest.csv', index=False)
    print('Completed Source_Ablation_Evaluate:', json.dumps(checks))


if __name__ == '__main__':
    main()
