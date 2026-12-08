"""Unified float64 strict evaluator for 20_PerSource_Stress (Track 1 + Track 2 + Dose-Response)."""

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
STRESS_DIR = ROOT / 'Workspace' / '05_Training' / '20_PerSource_Stress'
DOWNLOADS_DIR = STRESS_DIR / 'downloads'
DEFAULT_TABLES_DIR = STRESS_DIR / 'Tables'

ABL18_INFER_DIR = ROOT / 'Workspace' / '05_Training' / '18_Source_Ablation' / 'downloads' / '18_ABL_InferenceOnly'
LOCO19_DL_DIR = ROOT / 'Workspace' / '05_Training' / '19_Component_Ablation' / 'downloads'

DEFAULT_Q98_PATHS = (
    ROOT / 'Workspace' / '05_Training' / '18_Source_Ablation' / 'Tables' / 'A1_pretest_q98_thresholds.csv',
    ROOT / 'Workspace' / '06_Evaluation' / '06_RegressionMetrics_LamaHCEExt' / 'downloads' / 'CosineAndFullRegression_V1' / 'cosine_reg_output' / 'A1_pretest_q98_thresholds.csv',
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

SEEDS = (111, 222, 333)
UNIFIED_VARIANTS = ('full_bstar', 'b3_p05s05', 'no_unit_conv', 'no_qmax', 'input_replacing', 'old_filter', 'no_masking')
ALL_VARIANTS = UNIFIED_VARIANTS + ('only_eobs_q',)
ALL_STRESS_SCENARIOS = (
    'S0',
    'drop_ERA5L',
    'drop_EOBS',
    'drop_MSWEP',
    'drop_GLEAM',
    'drop_Q',
    'drop_ERA5L_GLEAM',
    'drop_EOBS_Q',
    'drop_ERA5L_EOBS',
    'drop_SAT',
    'drop_ALL_MET',
)
SINGLE_MET_SCENARIOS = ('drop_ERA5L', 'drop_EOBS', 'drop_MSWEP', 'drop_GLEAM')
SINGLE_5SRC_SCENARIOS = ('drop_ERA5L', 'drop_EOBS', 'drop_MSWEP', 'drop_GLEAM', 'drop_Q')
COMPOUND_5MODE_SCENARIOS = ('drop_ERA5L_GLEAM', 'drop_EOBS_Q', 'drop_ERA5L_EOBS', 'drop_SAT', 'drop_ALL_MET')
ALL_10_OUTAGE_SCENARIOS = SINGLE_5SRC_SCENARIOS + COMPOUND_5MODE_SCENARIOS
LOCO_OP_SCENARIOS = ('S1_Q1', 'S1_Q3', 'S1_Q7', 'S3', 'S4')
S1_SCENS = ('S1_Q1', 'S1_Q3', 'S1_Q7')
ONLY_EOBS_Q_SCENARIOS = ('S0', 'S1_Q1', 'S1_Q3', 'S1_Q7', 'drop_Q', 'drop_EOBS', 'drop_EOBS_Q')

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
COMPOSITE_METRICS = ('NSE', 'PNSE', 'KGE', 'r', 'alpha', 'beta', 'RMSE', 'NRMSE_sigma', 'Cosine_similarity', 'q98_RMSE', 'q98_signed_bias', 'q98_rel_bias')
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

LOCO_VARIANT_SEEDS = (
    ('no_qmax', 111),
    ('no_unit_conv', 111),
    ('no_qmax', 222),
    ('no_unit_conv', 222),
    ('no_qmax', 333),
    ('no_unit_conv', 333),
    ('input_replacing', 111),
    ('old_filter', 111),
    ('input_replacing', 222),
    ('old_filter', 222),
    ('input_replacing', 333),
    ('old_filter', 333),
)


def _find_stress_contract_root(downloads_dir: Path, variant: str, seed: int) -> Path | None:
    target = f'STRESS_{variant}_seed{seed}_test_S0_lead1.npz'
    if not downloads_dir.is_dir():
        return None
    for sub in sorted(downloads_dir.iterdir()):
        if sub.is_dir() and (sub / 'verified_complete.json').is_file() and (sub / 'stress_output' / 'contracts' / target).is_file():
            return sub
    return None
ABL18_SRC_MAP = {
    'drop_ERA5L': 'era5l',
    'drop_EOBS': 'eobs',
    'drop_MSWEP': 'mswep',
    'drop_GLEAM': 'gleam',
}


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
    """Compute all 14 metrics in float64 on a fixed mask with scale-aware NRMSE_sigma^2 == 1 - NSE check."""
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


def compute_contract_metrics_batch(
    obs: np.ndarray,
    sim: np.ndarray,
    pers: np.ndarray,
    mask: np.ndarray,
    q98_vec: np.ndarray,
    basin_ids: tuple[str, ...],
) -> list[dict[str, float | int]]:
    """Vectorized float64 computation over all N=451 basins, spot-verified against compute_basin_metrics."""
    m = np.asarray(mask, dtype=bool)
    n_basins = obs.shape[1]
    n_vec = m.sum(axis=0).astype(int)
    rows: list[dict[str, float | int]] = []

    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        m_f = m.astype(np.float64)
        o0 = np.where(m, obs, 0.0)
        s0 = np.where(m, sim, 0.0)
        p0 = np.where(m, pers, 0.0)
        inv_n = np.where(n_vec > 0, 1.0 / np.maximum(n_vec, 1), np.nan)
        mo = o0.sum(axis=0) * inv_n
        ms = s0.sum(axis=0) * inv_n

        co = np.where(m, o0 - mo[None, :], 0.0)
        cs = np.where(m, s0 - ms[None, :], 0.0)
        vo = np.sum(co * co, axis=0)
        vs = np.sum(cs * cs, axis=0)
        err = np.where(m, s0 - o0, 0.0)
        sse = np.sum(err * err, axis=0)
        mse = sse * inv_n
        rmse = np.sqrt(mse)

        sp = np.sum(np.where(m, (p0 - o0) ** 2, 0.0), axis=0)
        norm_o = np.sqrt(np.sum(o0 * o0, axis=0))
        norm_s = np.sqrt(np.sum(s0 * s0, axis=0))
        dot_os = np.sum(o0 * s0, axis=0)
        dot_co_cs = np.sum(co * cs, axis=0)

        qm = m & (obs >= q98_vec[None, :])
        nq_vec = qm.sum(axis=0).astype(int)
        oq0 = np.where(qm, obs, 0.0)
        err_q = np.where(qm, sim - obs, 0.0)
        sse_q = np.sum(err_q * err_q, axis=0)
        sum_eq = np.sum(err_q, axis=0)
        sum_oq = np.sum(oq0, axis=0)

    for j, bid in enumerate(basin_ids):
        n = int(n_vec[j])
        out: dict[str, float | int] = {k: np.nan for k in CORE_METRICS}
        out['n'] = n
        out['n_q98'] = int(nq_vec[j])
        if n == 0:
            rows.append(out)
            continue
        out['MSE'] = float(mse[j])
        out['RMSE'] = float(rmse[j])
        vo_j = float(vo[j])
        vs_j = float(vs[j])
        mo_j = float(mo[j])
        ms_j = float(ms[j])
        if vo_j > 0.0:
            nse = 1.0 - float(sse[j]) / vo_j
            nrmse_sigma = float(rmse[j]) / math.sqrt(vo_j / n)
            if abs(nrmse_sigma ** 2 - (1.0 - nse)) > 1e-12 * max(1.0, abs(1.0 - nse)):
                raise FloatingPointError(f'Identity NRMSE_sigma^2 == 1 - NSE violated on {bid}')
            out['NSE'] = nse
            out['NRMSE_sigma'] = nrmse_sigma
        if mo_j != 0.0:
            out['NRMSE_mean'] = float(rmse[j]) / abs(mo_j)
        alpha = math.sqrt(vs_j / vo_j) if vo_j > 0.0 else np.nan
        beta = (ms_j / mo_j) if mo_j != 0.0 else np.nan
        out['alpha'] = alpha
        out['beta'] = beta
        r = float(np.clip(float(dot_co_cs[j]) / math.sqrt(vo_j * vs_j), -1.0, 1.0)) if (n >= 2 and vo_j > 0.0 and vs_j > 0.0) else np.nan
        out['r'] = r
        if np.isfinite(r) and np.isfinite(alpha) and np.isfinite(beta):
            out['KGE'] = 1.0 - math.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)
        if norm_o[j] > 0.0 and norm_s[j] > 0.0:
            out['Cosine_similarity'] = float(np.clip(float(dot_os[j]) / (float(norm_o[j]) * float(norm_s[j])), -1.0, 1.0))
        if sp[j] > 0.0:
            out['PNSE'] = 1.0 - float(sse[j]) / float(sp[j])
        nq = int(nq_vec[j])
        if nq > 0:
            out['q98_RMSE'] = math.sqrt(float(sse_q[j]) / nq)
            signed = float(sum_eq[j]) / nq
            out['q98_signed_bias'] = signed
            oq_mean = float(sum_oq[j]) / nq
            if oq_mean > 0.0:
                out['q98_rel_bias'] = signed / oq_mean
        rows.append(out)
    return rows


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


class ManifestCache:
    """Lazy verifier ensuring each external manifest.csv is checked cleanly."""

    def __init__(self) -> None:
        self._cache: dict[Path, dict[str, tuple[int | None, str]]] = {}
        self._verified: set[tuple[Path, Path]] = set()

    def verify(self, root: Path, manifest_path: Path, path: Path) -> None:
        key = (manifest_path.resolve(), path.resolve())
        if key in self._verified:
            return
        if manifest_path not in self._cache:
            man_df = pd.read_csv(manifest_path)
            col = 'file' if 'file' in man_df else 'tệp'
            idx = {}
            for _, r in man_df.iterrows():
                rel = str(r[col]).replace('\\', '/')
                nb = int(r['bytes']) if 'bytes' in man_df and pd.notna(r['bytes']) else None
                idx[rel] = (nb, str(r['sha256']).lower())
            self._cache[manifest_path] = idx
        idx = self._cache[manifest_path]
        rel_root = path.relative_to(root).as_posix()
        rel_par = path.relative_to(manifest_path.parent).as_posix()
        hit = idx.get(rel_root) or idx.get(rel_par)
        if hit is None:
            raise ValueError(f'Missing {rel_root} / {rel_par} in {manifest_path}')
        exp_b, exp_sha = hit
        if exp_b is not None and path.stat().st_size != exp_b:
            raise ValueError(f'Byte size mismatch for {path} vs {manifest_path}')
        if sha256_file(path).lower() != exp_sha:
            raise ValueError(f'SHA-256 mismatch for {path} vs {manifest_path}')
        self._verified.add(key)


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


def _check_ctx(ctx: dict, path: Path) -> np.ndarray:
    dates, ids, area, obs, pers, sim = _read_npz(path)
    if not ctx:
        ctx.update({'dates': dates, 'ids': ids, 'area': area, 'obs': obs, 'pers': pers})
    elif (
        not dates.equals(ctx['dates'])
        or ids != ctx['ids']
        or not np.array_equal(obs, ctx['obs'], equal_nan=True)
        or not np.array_equal(pers, ctx['pers'], equal_nan=True)
    ):
        raise ValueError(f'Context mismatch in {path}')
    return sim


def _verify_native_2src(run_root: Path, seed: int, ctx: dict, mc: ManifestCache) -> tuple[float, float, float]:
    st_out = run_root / 'stress_output'
    man_path = st_out / 'manifest.csv'
    tdir = st_out / 'train_run'
    pred_path = tdir / 'test' / 'best_model' / 'test_results.p'
    tm_path = tdir / 'test' / 'best_model' / 'test_metrics.csv'
    cfg_path = tdir / 'config.yml'
    for p in (pred_path, tm_path, cfg_path):
        mc.verify(run_root, man_path, p)

    cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8-sig'))
    clip = cfg.get('clip_targets_to_zero', [])
    clip_list = [clip] if isinstance(clip, str) else (clip or [])
    clip_to_zero = 'qmax' in clip_list

    with pred_path.open('rb') as fp:
        saved = pickle.load(fp)
    if len(saved) != 451:
        raise ValueError(f'Expected 451 basins in {pred_path}, found {len(saved)}')
    key_map = {basin_id(k): k for k in saved}
    dates, ids = ctx['dates'], ctx['ids']
    raw = np.full((len(dates), len(ids)), np.nan, dtype=np.float64)
    obs_native = np.full_like(raw, np.nan)
    for j, bid in enumerate(ids):
        xr_ = saved[key_map[bid]]['1D']['xr']
        if not pd.DatetimeIndex(xr_['date'].values).as_unit('ns').equals(dates):
            raise ValueError(f'Date mismatch in {pred_path} basin {bid}')
        obs_native[:, j] = xr_['qmax_obs'].transpose('date', 'time_step').values[:, 0]
        raw[:, j] = xr_['qmax_sim'].transpose('date', 'time_step').values[:, 0]
    sim = np.maximum(raw, 0.0) if clip_to_zero else raw

    tm_idx = pd.read_csv(tm_path, dtype={'basin': str})
    tm_idx['basin'] = tm_idx['basin'].map(basin_id)
    tm_idx = tm_idx.set_index('basin')
    max_nse, max_rel_nse, max_kge = 0.0, 0.0, 0.0
    for j, bid in enumerate(ids):
        row = tm_idx.loc[bid]
        m = np.isfinite(obs_native[:, j]) & np.isfinite(raw[:, j])
        m_raw = compute_basin_metrics(obs_native[:, j], raw[:, j], ctx['pers'][:, j], m, np.nan)
        m_clip = compute_basin_metrics(obs_native[:, j], sim[:, j], ctx['pers'][:, j], m, np.nan)
        for mk in ('NSE', 'KGE'):
            rv = float(row[mk]) if pd.notna(row[mk]) else np.nan
            if np.isfinite(rv):
                err = float(np.nanmin([abs(rv - float(v)) for v in (m_raw[mk], m_clip[mk]) if np.isfinite(v)]))
                if mk == 'NSE':
                    rel = err / max(1.0, abs(rv))
                    max_nse = max(max_nse, err)
                    max_rel_nse = max(max_rel_nse, rel)
                    if rel > 1e-6:
                        raise ValueError(f'Native NSE mismatch only_eobs_q seed {seed} {bid}: rel={rel}')
                else:
                    max_kge = max(max_kge, err)
                    if err > 2e-5:
                        raise ValueError(f'Native KGE mismatch only_eobs_q seed {seed} {bid}: err={err}')
    return max_nse, max_rel_nse, max_kge


def _paired_summary(vals_a: pd.Series, vals_b: pd.Series, mk: str) -> dict:
    """Compare Series vals_b minus vals_a (b = challenger, a = baseline/full_bstar) across aligned basin IDs."""
    common = [bid for bid in vals_a.index if bid in vals_b.index and np.isfinite(vals_a.loc[bid]) and np.isfinite(vals_b.loc[bid])]
    diffs = (vals_b.loc[common] - vals_a.loc[common]).to_numpy(dtype=np.float64)
    sd_d = float(np.std(diffs, ddof=1)) if len(diffs) >= 2 else np.nan
    mean_d = float(np.mean(diffs)) if len(diffs) else np.nan
    med_d = float(np.median(diffs)) if len(diffs) else np.nan
    dz = (mean_d / sd_d) if (np.isfinite(sd_d) and sd_d > 0.0) else np.nan
    degraded = (diffs > 0.0) if mk in LOWER_BETTER else (diffs < 0.0)
    nz = diffs[diffs != 0.0]
    if len(nz) >= 10:
        res = wilcoxon(diffs, zero_method='wilcox', alternative='two-sided')
        stat_v, p_v = float(res.statistic), float(res.pvalue)
    else:
        stat_v, p_v = np.nan, np.nan
    return {
        'n_paired_basins': len(diffs),
        'median_delta': med_d,
        'mean_delta': mean_d,
        'sd_delta': sd_d,
        'cohens_dz': dz,
        'pct_basins_degraded': float(100.0 * np.mean(degraded)) if len(diffs) else np.nan,
        'pct_basins_base_better': float(100.0 * np.mean(degraded)) if len(diffs) else np.nan,
        'wilcoxon_stat': stat_v,
        'p_value': p_v,
    }


def _tail_stats(nse_vals: np.ndarray) -> dict[str, float]:
    fin = nse_vals[np.isfinite(nse_vals)]
    if not len(fin):
        return {'P10_NSE': np.nan, 'P25_NSE': np.nan, 'pct_basins_NSE_lt_0': np.nan, 'pct_basins_NSE_lt_05': np.nan}
    return {
        'P10_NSE': float(np.quantile(fin, 0.10)),
        'P25_NSE': float(np.quantile(fin, 0.25)),
        'pct_basins_NSE_lt_0': float(100.0 * np.mean(fin < 0.0)),
        'pct_basins_NSE_lt_05': float(100.0 * np.mean(fin < 0.5)),
    }


def _compute_composite_rows(per_basin_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute composite scenario aggregations per seed & per basin (matching Component_Ablation semantics)."""
    composite_defs: dict[str, tuple[str, ...]] = {
        'single_met_mean': SINGLE_MET_SCENARIOS,
        'single_5src_mean': SINGLE_5SRC_SCENARIOS,
        'compound_5mode_mean': COMPOUND_5MODE_SCENARIOS,
        'all_10outage_mean': ALL_10_OUTAGE_SCENARIOS,
        'S1_mean': S1_SCENS,
    }
    seed_rows = []
    pb_rows = []
    for (variant, seed), grp in per_basin_df.groupby(['variant', 'seed'], sort=False):
        avail = set(grp['scenario'])
        by_s_med = grp.groupby('scenario')[list(COMPOSITE_METRICS)].median()
        by_s_nse = grp.groupby('scenario')['NSE'].apply(lambda x: _tail_stats(x.to_numpy(dtype=np.float64))).unstack()
        piv_b = grp.pivot_table(index='basin_id', columns='scenario', values=list(COMPOSITE_METRICS), aggfunc='first')

        for comp_name, req_scens in list(composite_defs.items()) + [('S1_S4_balanced', ('S1_Q1', 'S1_Q3', 'S1_Q7', 'drop_Q', 'S3', 'S4'))]:
            if not set(req_scens).issubset(avail):
                continue
            row = {'variant': variant, 'seed': int(seed), 'composite': comp_name}
            for mk in COMPOSITE_METRICS:
                if comp_name == 'S1_S4_balanced':
                    s1m = float(np.mean([by_s_med.loc[s, mk] for s in S1_SCENS]))
                    row[f'{mk}_median'] = float(np.mean([s1m, by_s_med.loc['drop_Q', mk], by_s_med.loc['S3', mk], by_s_med.loc['S4', mk]]))
                else:
                    row[f'{mk}_median'] = float(np.mean([by_s_med.loc[s, mk] for s in req_scens]))
            for tk in ('P10_NSE', 'P25_NSE', 'pct_basins_NSE_lt_0', 'pct_basins_NSE_lt_05'):
                if comp_name == 'S1_S4_balanced':
                    s1t = float(np.mean([by_s_nse.loc[s, tk] for s in S1_SCENS]))
                    row[tk] = float(np.mean([s1t, by_s_nse.loc['drop_Q', tk], by_s_nse.loc['S3', tk], by_s_nse.loc['S4', tk]]))
                else:
                    row[tk] = float(np.mean([by_s_nse.loc[s, tk] for s in req_scens]))
            seed_rows.append(row)

            # Vectorized per-basin composite average for paired tests & Spearman
            comp_frame = pd.DataFrame({'variant': variant, 'seed': int(seed), 'scenario': comp_name, 'basin_id': piv_b.index})
            for mk in COMPOSITE_METRICS:
                sub_mk = piv_b[mk]
                if comp_name == 'S1_S4_balanced':
                    s1_avg = sub_mk[list(S1_SCENS)].mean(axis=1)
                    vals = pd.concat([s1_avg, sub_mk[['drop_Q', 'S3', 'S4']]], axis=1).mean(axis=1)
                else:
                    vals = sub_mk[list(req_scens)].mean(axis=1)
                comp_frame[mk] = vals.to_numpy(dtype=np.float64)
            pb_rows.append(comp_frame)

    return pd.DataFrame(seed_rows), (pd.concat(pb_rows, ignore_index=True) if pb_rows else pd.DataFrame())


def main() -> int:
    parser = argparse.ArgumentParser(description='Strict float64 evaluator for 20_PerSource_Stress.')
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_TABLES_DIR)
    parser.add_argument('--q98-csv', type=Path, default=None)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    mc = ManifestCache()

    ctx: dict = {}
    contracts: dict[tuple[str, int, str], np.ndarray] = {}
    missing_sources: list[str] = []
    max_s0_replay_diff = 0.0
    cross_exp_checks: dict[str, float] = {}
    native_2src_errs = {'max_nse': 0.0, 'max_rel_nse': 0.0, 'max_kge': 0.0}
    retrain_2src_infos: list[dict] = []

    print('[1/5] Loading contracts & verifying SHA-256 manifests...', flush=True)
    # 1. Cross-experiment reference checks from 18_ABL_InferenceOnly & 19_LOCO_Ref_Scenarios
    abl18_man = ABL18_INFER_DIR / 'abl_infer_output' / 'manifest.csv'
    loco_ref_root = LOCO19_DL_DIR / '19_LOCO_Ref_Scenarios'
    loco_ref_man = loco_ref_root / 'loco_ref_output' / 'manifest.csv'

    # Load full_bstar single drops from 18_ABL_InferenceOnly and drop_Q (=S2) + S1-S4 from 19_LOCO_Ref_Scenarios
    max_18_vs_19_s2_diff = 0.0
    ref19_s0: dict[tuple[str, int], np.ndarray] = {}
    for seed in SEEDS:
        # 18 single met drops
        for scen, src18 in ABL18_SRC_MAP.items():
            p = ABL18_INFER_DIR / 'abl_infer_output' / 'contracts' / f'ABL_infer_without_{src18}_seed{seed}_test_S0_lead1.npz'
            mc.verify(ABL18_INFER_DIR, abl18_man, p)
            contracts[('full_bstar', seed, scen)] = _check_ctx(ctx, p)
        # 19 LOCO_Ref_Scenarios S0, S1-S4, S2 (=drop_Q) for full_bstar and no_masking
        p_18_q = ABL18_INFER_DIR / 'abl_infer_output' / 'contracts' / f'ABL_infer_without_q_seed{seed}_test_S0_lead1.npz'
        mc.verify(ABL18_INFER_DIR, abl18_man, p_18_q)
        sim_18_q = _check_ctx(ctx, p_18_q)

        for var in ('full_bstar', 'no_masking'):
            for scen19 in ('S0', 'S1_Q1', 'S1_Q3', 'S1_Q7', 'S2', 'S3', 'S4'):
                p19 = loco_ref_root / 'loco_ref_output' / 'contracts' / f'LOCO_{var}_seed{seed}_test_{scen19}_lead1.npz'
                mc.verify(loco_ref_root, loco_ref_man, p19)
                sim19 = _check_ctx(ctx, p19)
                if scen19 == 'S0':
                    ref19_s0[(var, seed)] = sim19
                elif scen19 == 'S2':
                    contracts[(var, seed, 'drop_Q')] = sim19
                    if var == 'full_bstar':
                        max_18_vs_19_s2_diff = max(max_18_vs_19_s2_diff, float(np.nanmax(np.abs(sim_18_q - sim19))))
                elif scen19 in LOCO_OP_SCENARIOS:
                    contracts[(var, seed, scen19)] = sim19

    cross_exp_checks['max_abs_diff_18ABL_without_q_vs_19LOCO_full_bstar_S2'] = max_18_vs_19_s2_diff

    # 2. Load 20_STRESS_Ref_Bstar_B2 (full_bstar S0+compound & no_masking 10 scenarios)
    max_s0_cross_exp_diff = 0.0
    ref_b2_dir = DOWNLOADS_DIR / '20_STRESS_Ref_Bstar_B2'
    if (ref_b2_dir / 'verified_complete.json').is_file():
        st_out = ref_b2_dir / 'stress_output'
        ref_sum = json.loads((st_out / 'stress_summary.json').read_text(encoding='utf-8'))
        max_s0_replay_diff = max(max_s0_replay_diff, float(ref_sum['max_s0_replay_diff']))
        man = st_out / 'manifest.csv'
        for seed in SEEDS:
            for scen in ('S0',) + COMPOUND_5MODE_SCENARIOS:
                p = st_out / 'contracts' / f'STRESS_full_bstar_seed{seed}_test_{scen}_lead1.npz'
                mc.verify(ref_b2_dir, man, p)
                sim = _check_ctx(ctx, p)
                contracts[('full_bstar', seed, scen)] = sim
                if scen == 'S0':
                    max_s0_cross_exp_diff = max(max_s0_cross_exp_diff, float(np.nanmax(np.abs(sim - ref19_s0[('full_bstar', seed)]))))
            for scen in ('S0',) + SINGLE_MET_SCENARIOS + COMPOUND_5MODE_SCENARIOS:
                p = st_out / 'contracts' / f'STRESS_no_masking_seed{seed}_test_{scen}_lead1.npz'
                mc.verify(ref_b2_dir, man, p)
                sim = _check_ctx(ctx, p)
                contracts[('no_masking', seed, scen)] = sim
                if scen == 'S0':
                    max_s0_cross_exp_diff = max(max_s0_cross_exp_diff, float(np.nanmax(np.abs(sim - ref19_s0[('no_masking', seed)]))))
    else:
        missing_sources.append('20_STRESS_Ref_Bstar_B2')

    # 3. Load 20_STRESS_Ref_P05S05 (16 scenarios x 3 seeds = 48 contracts)
    p05_dir = DOWNLOADS_DIR / '20_STRESS_Ref_P05S05'
    if (p05_dir / 'verified_complete.json').is_file():
        st_out = p05_dir / 'stress_output'
        ref_sum = json.loads((st_out / 'stress_summary.json').read_text(encoding='utf-8'))
        max_s0_replay_diff = max(max_s0_replay_diff, float(ref_sum['max_s0_replay_diff']))
        man = st_out / 'manifest.csv'
        for seed in SEEDS:
            for scen in ALL_STRESS_SCENARIOS + LOCO_OP_SCENARIOS:
                p = st_out / 'contracts' / f'STRESS_b3_p05s05_seed{seed}_test_{scen}_lead1.npz'
                mc.verify(p05_dir, man, p)
                contracts[('b3_p05s05', seed, scen)] = _check_ctx(ctx, p)
    else:
        missing_sources.append('20_STRESS_Ref_P05S05')

    # 4. Load 6 LOCO stress bundles + 19_Component_Ablation drop_Q (=S2) + S0 cross-check
    for variant, seed in LOCO_VARIANT_SEEDS:
        # Reuse drop_Q (=S2) & cross-check S0 against 19_LOCO
        loco_root = LOCO19_DL_DIR / f'19_LOCO_{variant}_Seed{seed}'
        loco_man = loco_root / 'b3_output' / 'manifest.csv'
        p19_s2 = loco_root / 'b3_output' / 'contracts' / f'LOCO_{variant}_seed{seed}_test_S2_lead1.npz'
        mc.verify(loco_root, loco_man, p19_s2)
        contracts[(variant, seed, 'drop_Q')] = _check_ctx(ctx, p19_s2)

        kdir = _find_stress_contract_root(DOWNLOADS_DIR, variant, seed)
        if kdir is None:
            missing_tag = f'STRESS_{variant}_seed{seed}'
            if missing_tag not in missing_sources:
                missing_sources.append(missing_tag)
            continue
        st_out = kdir / 'stress_output'
        ssum = json.loads((st_out / 'stress_summary.json').read_text(encoding='utf-8'))
        max_s0_replay_diff = max(max_s0_replay_diff, float(ssum['max_s0_replay_diff']))
        man = st_out / 'manifest.csv'
        for scen in ('S0',) + SINGLE_MET_SCENARIOS + COMPOUND_5MODE_SCENARIOS:
            p = st_out / 'contracts' / f'STRESS_{variant}_seed{seed}_test_{scen}_lead1.npz'
            mc.verify(kdir, man, p)
            sim = _check_ctx(ctx, p)
            contracts[(variant, seed, scen)] = sim
            if scen == 'S0':
                p19_s0 = loco_root / 'b3_output' / 'contracts' / f'LOCO_{variant}_seed{seed}_test_S0_lead1.npz'
                mc.verify(loco_root, loco_man, p19_s0)
                sim19_s0 = _check_ctx(ctx, p19_s0)
                max_s0_cross_exp_diff = max(max_s0_cross_exp_diff, float(np.nanmax(np.abs(sim - sim19_s0))))

    # 5. Load Track-2 retrain kernels: 20_STRESS_Only_EOBS_Q_Seed{111,222,333}
    for seed in SEEDS:
        kname = f'20_STRESS_Only_EOBS_Q_Seed{seed}'
        kdir = DOWNLOADS_DIR / kname
        if not (kdir / 'verified_complete.json').is_file():
            missing_sources.append(kname)
            continue
        st_out = kdir / 'stress_output'
        ssum = json.loads((st_out / 'stress_summary.json').read_text(encoding='utf-8'))
        env2 = json.loads((st_out / 'environment.json').read_text(encoding='utf-8'))
        max_s0_replay_diff = max(max_s0_replay_diff, float(ssum['max_s0_replay_diff']))
        man = st_out / 'manifest.csv'
        for scen in ONLY_EOBS_Q_SCENARIOS:
            p = st_out / 'contracts' / f'STRESS_only_eobs_q_seed{seed}_test_{scen}_lead1.npz'
            mc.verify(kdir, man, p)
            contracts[('only_eobs_q', seed, scen)] = _check_ctx(ctx, p)
        en, erel, ek = _verify_native_2src(kdir, seed, ctx, mc)
        native_2src_errs['max_nse'] = max(native_2src_errs['max_nse'], en)
        native_2src_errs['max_rel_nse'] = max(native_2src_errs['max_rel_nse'], erel)
        native_2src_errs['max_kge'] = max(native_2src_errs['max_kge'], ek)
        retrain_2src_infos.append({
            'seed': seed,
            'best_epoch': int(env2['best_epoch']),
            'val_nse_best': float(env2['val_nse_best']),
            'train_hours': float(env2['train_hours']),
            'n_train_samples': int(env2['n_train_samples']),
            'n_params': int(env2['n_params']),
            's0_replay_diff': float(ssum['max_s0_replay_diff']),
            'native_rel_err_nse': erel,
            'native_err_kge': ek,
        })

    expected_total_entries = 7 * 3 * 11 + 3 * 5 + 2 * 3 * 5 + 3 * 7  # 231 + 15 + 30 + 21 = 297
    if not args.allow_partial and (missing_sources or len(contracts) != expected_total_entries):
        raise RuntimeError(
            f'Strict mode requires 11/11 sources & {expected_total_entries} contract entries; '
            f'missing={missing_sources}, loaded={len(contracts)}'
        )

    cross_exp_checks['max_abs_diff_S0_20STRESS_vs_19LOCO_across_18pairs'] = max_s0_cross_exp_diff
    q98_lookup = resolve_q98_thresholds(args.q98_csv, ctx['ids'])

    common_mask = np.isfinite(ctx['obs']) & np.isfinite(ctx['pers'])
    for arr in contracts.values():
        common_mask &= np.isfinite(arr)

    # 6. Compute float64 metrics for all contracts (vectorized batch with scalar parity check)
    print(f'[2/5] Computing float64 metrics for {len(contracts)} contracts...', flush=True)
    q98_vec = np.array([q98_lookup[bid] for bid in ctx['ids']], dtype=np.float64)
    per_basin_frames = []
    seed_rows = []
    spot_checked = False
    for (variant, seed, scen), sim in sorted(contracts.items()):
        b_rows = compute_contract_metrics_batch(ctx['obs'], sim, ctx['pers'], common_mask, q98_vec, ctx['ids'])
        if not spot_checked:
            for j_chk in (0, 100, 250, 450):
                sc_ref = compute_basin_metrics(ctx['obs'][:, j_chk], sim[:, j_chk], ctx['pers'][:, j_chk], common_mask[:, j_chk], q98_vec[j_chk])
                for mk_c in CORE_METRICS:
                    np.testing.assert_allclose(b_rows[j_chk][mk_c], sc_ref[mk_c], rtol=1e-13, atol=1e-13, equal_nan=True)
            spot_checked = True
        bdf = pd.DataFrame(b_rows)
        bdf.insert(0, 'basin_id', ctx['ids'])
        bdf.insert(0, 'scenario', scen)
        bdf.insert(0, 'seed', seed)
        bdf.insert(0, 'variant', variant)
        per_basin_frames.append(bdf)
        tstats = _tail_stats(bdf['NSE'].to_numpy(dtype=np.float64))
        s_row = {
            'variant': variant,
            'seed': seed,
            'scenario': scen,
            'finite_basins_nse': int(bdf['NSE'].notna().sum()),
            'finite_basins_q98': int(bdf['q98_RMSE'].notna().sum()),
            'valid_pairs': int(bdf['n'].sum()),
            'valid_q98_pairs': int(bdf['n_q98'].sum()),
            **tstats,
        }
        for mk in CORE_METRICS:
            s_row[f'{mk}_median'] = float(bdf[mk].median())
            s_row[f'{mk}_mean'] = float(bdf[mk].mean())
        seed_rows.append(s_row)

    per_basin_df = pd.concat(per_basin_frames, ignore_index=True)
    seed_df = pd.DataFrame(seed_rows)
    print('[3/5] Computing family summaries, composites, and paired Wilcoxon+Holm...', flush=True)

    # 7. Family summary across all variants x scenarios x metrics + tail risk on NSE
    base_seed = seed_df[seed_df['variant'] == 'full_bstar'].set_index(['scenario', 'seed'])
    fam_rows = []
    for (variant, scen), grp in seed_df.groupby(['variant', 'scenario'], sort=False):
        n_runs = len(grp)
        for mk in CORE_METRICS:
            vals = grp[f'{mk}_median'].dropna().to_numpy(dtype=np.float64)
            deltas = []
            for _, r in grp.iterrows():
                key = (scen, int(r['seed']))
                if key in base_seed.index:
                    sv, bv = r[f'{mk}_median'], base_seed.loc[key, f'{mk}_median']
                    if np.isfinite(sv) and np.isfinite(bv):
                        deltas.append(float(sv - bv))
            fam_rows.append({
                'variant': variant,
                'scenario': scen,
                'metric': mk,
                'n_seeds': n_runs,
                'mean_of_basin_medians': float(np.mean(vals)) if len(vals) == n_runs and len(vals) else np.nan,
                'sd_of_basin_medians': float(np.std(vals, ddof=1)) if n_runs == 3 and len(vals) == 3 else np.nan,
                'mean_delta_vs_full_bstar': float(np.mean(deltas)) if len(deltas) == n_runs and deltas else np.nan,
                'sd_delta_vs_full_bstar': float(np.std(deltas, ddof=1)) if len(deltas) == 3 else np.nan,
                'P10_NSE_mean': float(grp['P10_NSE'].mean()) if mk == 'NSE' else np.nan,
                'P25_NSE_mean': float(grp['P25_NSE'].mean()) if mk == 'NSE' else np.nan,
                'pct_basins_NSE_lt_0_mean': float(grp['pct_basins_NSE_lt_0'].mean()) if mk == 'NSE' else np.nan,
                'pct_basins_NSE_lt_05_mean': float(grp['pct_basins_NSE_lt_05'].mean()) if mk == 'NSE' else np.nan,
                'valid_pairs_per_seed': int(grp['valid_pairs'].iloc[0]),
            })
    fam_df = pd.DataFrame(fam_rows)

    # 8. Composites table
    comp_seed_df, comp_pb_df = _compute_composite_rows(per_basin_df)
    all_pb_df = pd.concat([per_basin_df, comp_pb_df], ignore_index=True)

    comp_base = comp_seed_df[comp_seed_df['variant'] == 'full_bstar'].set_index(['composite', 'seed'])
    comp_fam_rows = []
    for (variant, comp), grp in comp_seed_df.groupby(['variant', 'composite'], sort=False):
        n_runs = len(grp)
        for mk in COMPOSITE_METRICS:
            vals = grp[f'{mk}_median'].dropna().to_numpy(dtype=np.float64)
            deltas = []
            for _, r in grp.iterrows():
                key = (comp, int(r['seed']))
                if key in comp_base.index:
                    deltas.append(float(r[f'{mk}_median'] - comp_base.loc[key, f'{mk}_median']))
            comp_fam_rows.append({
                'variant': variant,
                'composite': comp,
                'metric': mk,
                'n_seeds': n_runs,
                'mean_of_basin_medians': float(np.mean(vals)) if len(vals) else np.nan,
                'sd_of_basin_medians': float(np.std(vals, ddof=1)) if n_runs == 3 else np.nan,
                'mean_delta_vs_full_bstar': float(np.mean(deltas)) if len(deltas) == n_runs and deltas else np.nan,
                'sd_delta_vs_full_bstar': float(np.std(deltas, ddof=1)) if len(deltas) == 3 else np.nan,
                'P10_NSE_mean': float(grp['P10_NSE'].mean()) if mk == 'NSE' else np.nan,
                'pct_basins_NSE_lt_0_mean': float(grp['pct_basins_NSE_lt_0'].mean()) if mk == 'NSE' else np.nan,
            })
    comp_df = pd.DataFrame(comp_fam_rows)

    # 9. Pre-compute seed-mean per-basin table once, then run Paired Wilcoxon + Holm vs full_bstar
    basin_avg_df = all_pb_df.groupby(['variant', 'scenario', 'basin_id'], sort=False)[list(COMPOSITE_METRICS)].mean()

    paired_rows = []
    all_scens = [s for s in ALL_STRESS_SCENARIOS + ('single_met_mean', 'single_5src_mean', 'compound_5mode_mean', 'all_10outage_mean', 'S1_Q1', 'S1_Q3', 'S1_Q7', 'S1_mean', 'S3', 'S4', 'S1_S4_balanced') if s in set(all_pb_df['scenario'])]
    chal_vars = [v for v in ALL_VARIANTS if v != 'full_bstar' and v in set(all_pb_df['variant'])]
    for scen in all_scens:
        try:
            base_grp = basin_avg_df.xs(('full_bstar', scen), level=('variant', 'scenario'))
        except KeyError:
            continue
        present_vars = []
        var_grps = {}
        for var in chal_vars:
            try:
                var_grps[var] = basin_avg_df.xs((var, scen), level=('variant', 'scenario'))
                present_vars.append(var)
            except KeyError:
                pass
        for mk in [m for m in PAIRED_METRICS if m in basin_avg_df.columns]:
            base_m = base_grp[mk]
            cands, pvals = [], []
            for var in present_vars:
                abl_m = var_grps[var][mk]
                ps = _paired_summary(base_m, abl_m, mk)
                cands.append({'scenario': scen, 'variant': var, 'metric': mk, **ps})
                pvals.append(ps['p_value'])
            for r, ph in zip(cands, holm_bonferroni(pvals)):
                r['p_holm'] = ph
                paired_rows.append(r)
    paired_df = pd.DataFrame(paired_rows)
    print('[4/5] Computing mechanism, dose-response, parsimony, and Spearman tables...', flush=True)

    # 10. Dedicated table: Masked Mean (full_bstar) vs Input Replacing (Gauch 2025)
    mm_ir_rows = []
    if 'input_replacing' in set(all_pb_df['variant']) and 'full_bstar' in set(all_pb_df['variant']):
        ir_scens = [s for s in ALL_STRESS_SCENARIOS + ('single_met_mean', 'single_5src_mean', 'compound_5mode_mean', 'all_10outage_mean') if s in set(all_pb_df['scenario'])]
        ir_metrics = ('NSE', 'KGE', 'r', 'alpha', 'beta', 'RMSE', 'NRMSE_sigma', 'Cosine_similarity', 'q98_RMSE', 'q98_signed_bias')
        p_lookup = paired_df.set_index(['scenario', 'variant', 'metric']) if not paired_df.empty else pd.DataFrame()
        # Lookup full_bstar & input_replacing seed summaries (scenario + composite unified)
        f_idx = fam_df.set_index(['variant', 'scenario', 'metric'])
        c_idx = comp_df.set_index(['variant', 'composite', 'metric'])
        for scen in ir_scens:
            sub_sc = all_pb_df[all_pb_df['scenario'] == scen]
            b_pb = sub_sc[sub_sc['variant'] == 'full_bstar']
            i_pb = sub_sc[sub_sc['variant'] == 'input_replacing']
            for mk in ir_metrics:
                if (scen, 'input_replacing', mk) in p_lookup.index:
                    pr = p_lookup.loc[(scen, 'input_replacing', mk)]
                    med_d, pct_deg, p_h = float(pr['median_delta']), float(pr['pct_basins_degraded']), float(pr['p_holm'])
                else:
                    ps = _paired_summary(b_pb.groupby('basin_id')[mk].mean(), i_pb.groupby('basin_id')[mk].mean(), mk)
                    med_d, pct_deg, p_h = ps['median_delta'], ps['pct_basins_degraded'], ps['p_value']
                if ('full_bstar', scen, mk) in f_idx.index:
                    bm, bsd = float(f_idx.loc[('full_bstar', scen, mk), 'mean_of_basin_medians']), float(f_idx.loc[('full_bstar', scen, mk), 'sd_of_basin_medians'])
                    im, isd = float(f_idx.loc[('input_replacing', scen, mk), 'mean_of_basin_medians']), float(f_idx.loc[('input_replacing', scen, mk), 'sd_of_basin_medians'])
                    p10_b = float(f_idx.loc[('full_bstar', scen, mk), 'P10_NSE_mean'])
                    p10_i = float(f_idx.loc[('input_replacing', scen, mk), 'P10_NSE_mean'])
                    lt0_b = float(f_idx.loc[('full_bstar', scen, mk), 'pct_basins_NSE_lt_0_mean'])
                    lt0_i = float(f_idx.loc[('input_replacing', scen, mk), 'pct_basins_NSE_lt_0_mean'])
                else:
                    bm, bsd = float(c_idx.loc[('full_bstar', scen, mk), 'mean_of_basin_medians']), float(c_idx.loc[('full_bstar', scen, mk), 'sd_of_basin_medians'])
                    im, isd = float(c_idx.loc[('input_replacing', scen, mk), 'mean_of_basin_medians']), float(c_idx.loc[('input_replacing', scen, mk), 'sd_of_basin_medians'])
                    p10_b = float(c_idx.loc[('full_bstar', scen, mk), 'P10_NSE_mean'])
                    p10_i = float(c_idx.loc[('input_replacing', scen, mk), 'P10_NSE_mean'])
                    lt0_b = float(c_idx.loc[('full_bstar', scen, mk), 'pct_basins_NSE_lt_0_mean'])
                    lt0_i = float(c_idx.loc[('input_replacing', scen, mk), 'pct_basins_NSE_lt_0_mean'])
                mm_ir_rows.append({
                    'scenario': scen,
                    'metric': mk,
                    'full_bstar_mean': bm,
                    'full_bstar_sd': bsd,
                    'input_replacing_mean': im,
                    'input_replacing_sd': isd,
                    'delta_ir_minus_full': im - bm,
                    'paired_median_delta': med_d,
                    'pct_basins_ir_worse': pct_deg,
                    'p_holm_vs_full': p_h,
                    'full_bstar_P10_NSE': p10_b,
                    'input_replacing_P10_NSE': p10_i,
                    'full_bstar_pct_NSE_lt_0': lt0_b,
                    'input_replacing_pct_NSE_lt_0': lt0_i,
                })
    mm_ir_df = pd.DataFrame(mm_ir_rows)

    # 11. Unit Conv mechanism table (S0 -> outage differential between no_unit_conv & full_bstar)
    uc_rows = []
    if 'no_unit_conv' in set(per_basin_df['variant']) and 'full_bstar' in set(per_basin_df['variant']):
        uc_scens = [s for s in ('S0', 'drop_Q', 'drop_EOBS', 'drop_ERA5L_EOBS', 'drop_SAT', 'drop_ALL_MET') if s in set(per_basin_df['scenario'])]
        f_idx = fam_df.set_index(['variant', 'scenario', 'metric'])
        s0_b_nse = per_basin_df[(per_basin_df['variant'] == 'full_bstar') & (per_basin_df['scenario'] == 'S0')].groupby('basin_id')['NSE'].mean()
        s0_u_nse = per_basin_df[(per_basin_df['variant'] == 'no_unit_conv') & (per_basin_df['scenario'] == 'S0')].groupby('basin_id')['NSE'].mean()
        for scen in uc_scens:
            for mk in ('NSE', 'KGE', 'RMSE', 'q98_RMSE'):
                b_val = float(f_idx.loc[('full_bstar', scen, mk), 'mean_of_basin_medians'])
                u_val = float(f_idx.loc[('no_unit_conv', scen, mk), 'mean_of_basin_medians'])
                b_s0 = float(f_idx.loc[('full_bstar', 'S0', mk), 'mean_of_basin_medians'])
                u_s0 = float(f_idx.loc[('no_unit_conv', 'S0', mk), 'mean_of_basin_medians'])
                diff_p_val = np.nan
                if mk == 'NSE' and scen != 'S0':
                    sc_b = per_basin_df[(per_basin_df['variant'] == 'full_bstar') & (per_basin_df['scenario'] == scen)].groupby('basin_id')['NSE'].mean()
                    sc_u = per_basin_df[(per_basin_df['variant'] == 'no_unit_conv') & (per_basin_df['scenario'] == scen)].groupby('basin_id')['NSE'].mean()
                    drop_diff = (sc_u - s0_u_nse) - (sc_b - s0_b_nse)
                    nz = drop_diff.dropna().to_numpy()
                    if len(nz[nz != 0.0]) >= 10:
                        diff_p_val = float(wilcoxon(nz, alternative='two-sided').pvalue)
                uc_rows.append({
                    'scenario': scen,
                    'metric': mk,
                    'full_bstar': b_val,
                    'full_bstar_drop_from_own_S0': b_val - b_s0,
                    'no_unit_conv': u_val,
                    'no_unit_conv_drop_from_own_S0': u_val - u_s0,
                    'level_delta_no_unit_conv_minus_full': u_val - b_val,
                    'drop_diff_no_unit_conv_minus_full': (u_val - u_s0) - (b_val - b_s0),
                    'p_value_differential_drop': diff_p_val,
                })
    uc_df = pd.DataFrame(uc_rows)
    if not uc_df.empty:
        m_p = uc_df['p_value_differential_drop'].notna()
        uc_df['p_holm_differential_drop'] = np.nan
        uc_df.loc[m_p, 'p_holm_differential_drop'] = holm_bonferroni(uc_df.loc[m_p, 'p_value_differential_drop'].tolist())

    # 12. Masking Dose-Response table: B2 (0/0) -> P05S05 (5%/5%) -> P10S12 (full_bstar, 10%/12%)
    dr_rows = []
    dr_vars = [v for v in ('no_masking', 'b3_p05s05', 'full_bstar') if v in set(all_pb_df['variant'])]
    dr_scens = [s for s in ('S0', 'S1_Q1', 'S1_Q3', 'S1_Q7', 'S1_mean', 'drop_Q', 'S3', 'S4', 'S1_S4_balanced', 'drop_ERA5L', 'drop_EOBS', 'drop_MSWEP', 'drop_GLEAM', 'drop_ERA5L_GLEAM', 'drop_EOBS_Q', 'drop_ERA5L_EOBS', 'drop_SAT', 'drop_ALL_MET', 'single_5src_mean', 'compound_5mode_mean', 'all_10outage_mean') if s in set(all_pb_df['scenario'])]
    f_idx = fam_df.set_index(['variant', 'scenario', 'metric'])
    c_idx = comp_df.set_index(['variant', 'composite', 'metric'])
    raw_p_p10_vs_p05 = []
    for scen in dr_scens:
        sub_sc = all_pb_df[all_pb_df['scenario'] == scen]
        for mk in ('NSE', 'KGE', 'RMSE', 'q98_RMSE'):
            rec = {'scenario': scen, 'metric': mk}
            for v in dr_vars:
                if (v, scen, mk) in f_idx.index:
                    rec[f'{v}_mean'] = float(f_idx.loc[(v, scen, mk), 'mean_of_basin_medians'])
                    rec[f'{v}_sd'] = float(f_idx.loc[(v, scen, mk), 'sd_of_basin_medians'])
                elif (v, scen, mk) in c_idx.index:
                    rec[f'{v}_mean'] = float(c_idx.loc[(v, scen, mk), 'mean_of_basin_medians'])
                    rec[f'{v}_sd'] = float(c_idx.loc[(v, scen, mk), 'sd_of_basin_medians'])
            if 'b3_p05s05' in dr_vars and 'full_bstar' in dr_vars:
                b_m = sub_sc[sub_sc['variant'] == 'full_bstar'].groupby('basin_id')[mk].mean()
                p05_m = sub_sc[sub_sc['variant'] == 'b3_p05s05'].groupby('basin_id')[mk].mean()
                ps = _paired_summary(p05_m, b_m, mk)
                rec['delta_P10S12_minus_P05S05'] = rec.get('full_bstar_mean', np.nan) - rec.get('b3_p05s05_mean', np.nan)
                rec['paired_med_delta_P10S12_minus_P05S05'] = ps['median_delta']
                rec['pct_basins_P10S12_better'] = float(100.0 - ps['pct_basins_degraded']) if np.isfinite(ps['pct_basins_degraded']) else np.nan
                rec['p_val_P10S12_vs_P05S05'] = ps['p_value']
                raw_p_p10_vs_p05.append(ps['p_value'])
            dr_rows.append(rec)
    dr_df = pd.DataFrame(dr_rows)
    if 'p_val_P10S12_vs_P05S05' in dr_df.columns:
        dr_df['p_holm_P10S12_vs_P05S05'] = holm_bonferroni(dr_df['p_val_P10S12_vs_P05S05'].tolist())

    # 13. Parsimony vs Operational Redundancy table: Full B* (5 sources) vs Only E-OBS + Q (2 sources retrain)
    attr = pd.read_csv(ATTR_CSV, sep=';')
    attr['basin_id'] = attr['ID'].map(basin_id)
    attr = attr.set_index('basin_id')
    all_bids = sorted(ctx['ids'])
    elev_q = pd.qcut(pd.to_numeric(attr.loc[all_bids, 'elev_mean']), 4, labels=['E1_lowland', 'E2', 'E3', 'E4_alpine'])
    area_q = pd.qcut(pd.to_numeric(attr.loc[all_bids, 'area_calc']), 4, labels=['Q1_smallest', 'Q2', 'Q3', 'Q4_largest'])

    o2_rows = []
    if 'only_eobs_q' in set(all_pb_df['variant']) and 'full_bstar' in set(all_pb_df['variant']):
        contrasts = [(s, s, s) for s in ONLY_EOBS_Q_SCENARIOS + ('S1_mean',)] + [
            ('drop_SAT_vs_2srcS0', 'drop_SAT', 'S0'),
            ('allMet_S0_vs_2srcS0', 'S0', 'S0'),
        ]
        # Avoid duplicate S0 label -> label as ('drop_SAT_vs_2srcS0', 'drop_SAT', 'S0') only beyond exact matches
        contrasts = [(s, s, s) for s in ONLY_EOBS_Q_SCENARIOS + ('S1_mean',)] + [('drop_SAT_vs_2srcS0', 'drop_SAT', 'S0')]
        strata = [('ALL', all_bids)] + [(f'elev_{lbl}', list(elev_q[elev_q == lbl].index)) for lbl in elev_q.cat.categories] + [(f'area_{lbl}', list(area_q[area_q == lbl].index)) for lbl in area_q.cat.categories]
        for label, b_scen, o2_scen in contrasts:
            b_all = all_pb_df[(all_pb_df['variant'] == 'full_bstar') & (all_pb_df['scenario'] == b_scen)]
            o_all = all_pb_df[(all_pb_df['variant'] == 'only_eobs_q') & (all_pb_df['scenario'] == o2_scen)]
            for mk in ('NSE', 'KGE', 'RMSE', 'Cosine_similarity', 'q98_RMSE', 'q98_signed_bias'):
                for st_name, bid_list in strata:
                    if st_name != 'ALL' and mk not in ('NSE', 'KGE'):
                        continue
                    b_sub = b_all[b_all['basin_id'].isin(bid_list)]
                    o_sub = o_all[o_all['basin_id'].isin(bid_list)]
                    b_seed_meds = b_sub.groupby('seed')[mk].median()
                    o_seed_meds = o_sub.groupby('seed')[mk].median()
                    bm = float(b_seed_meds.mean())
                    bsd = float(b_seed_meds.std(ddof=1)) if len(b_seed_meds) == 3 else np.nan
                    om = float(o_seed_meds.mean())
                    osd = float(o_seed_meds.std(ddof=1)) if len(o_seed_meds) == 3 else np.nan
                    ps = _paired_summary(b_sub.groupby('basin_id')[mk].mean(), o_sub.groupby('basin_id')[mk].mean(), mk)
                    o2_rows.append({
                        'contrast': label,
                        'full_bstar_scenario': b_scen,
                        'only_eobs_q_scenario': o2_scen,
                        'stratum': st_name,
                        'n_basins': len(bid_list),
                        'metric': mk,
                        'full_bstar_mean': bm,
                        'full_bstar_sd': bsd,
                        'only_eobs_q_mean': om,
                        'only_eobs_q_sd': osd,
                        'delta_2src_minus_5src': om - bm,
                        **ps,
                    })
    o2_df = pd.DataFrame(o2_rows)
    if not o2_df.empty:
        for (st_name, mk), grp_idx in o2_df.groupby(['stratum', 'metric']).groups.items():
            o2_df.loc[grp_idx, 'p_holm_within_stratum_metric'] = holm_bonferroni(o2_df.loc[grp_idx, 'p_value'].tolist())

    # 14. Spearman attribute attributions across stress contrasts
    sp_rows = []
    sp_contrasts = [
        ('input_replacing', 'drop_Q', 'S0_vs_drop_Q', 'drop_Q', 'drop_Q'),
        ('input_replacing', 'drop_EOBS', 'drop_EOBS', 'drop_EOBS', 'drop_EOBS'),
        ('input_replacing', 'drop_ALL_MET', 'drop_ALL_MET', 'drop_ALL_MET', 'drop_ALL_MET'),
        ('input_replacing', 'compound_5mode_mean', 'compound_5mode_mean', 'compound_5mode_mean', 'compound_5mode_mean'),
        ('only_eobs_q', 'S0', 'S0_2src_minus_5src', 'S0', 'S0'),
        ('only_eobs_q', 'drop_Q', 'dropQ_2src_minus_5src', 'drop_Q', 'drop_Q'),
        ('only_eobs_q', 'drop_SAT_vs_2srcS0', '2srcS0_minus_5src_drop_SAT', 'drop_SAT', 'S0'),
        ('no_unit_conv', 'drop_Q', 'dropQ_no_unit_conv', 'drop_Q', 'drop_Q'),
        ('no_unit_conv', 'drop_ALL_MET', 'dropALLMET_no_unit_conv', 'drop_ALL_MET', 'drop_ALL_MET'),
    ]
    for var, scen_lbl, c_name, b_scen, v_scen in sp_contrasts:
        b_nse = all_pb_df[(all_pb_df['variant'] == 'full_bstar') & (all_pb_df['scenario'] == b_scen)].groupby('basin_id')['NSE'].mean()
        v_nse = all_pb_df[(all_pb_df['variant'] == var) & (all_pb_df['scenario'] == v_scen)].groupby('basin_id')['NSE'].mean()
        if b_nse.empty or v_nse.empty:
            continue
        common_ids = [b for b in v_nse.index if b in b_nse.index and b in attr.index]
        delta = v_nse.loc[common_ids] - b_nse.loc[common_ids]
        tmp_r, pvs = [], []
        for col in HYDRO_ATTRIBS:
            x = pd.to_numeric(attr.loc[common_ids, col], errors='coerce').to_numpy(dtype=np.float64)
            y = delta.to_numpy(dtype=np.float64)
            valid = np.isfinite(x) & np.isfinite(y)
            if int(valid.sum()) >= 20 and np.unique(x[valid]).size > 2:
                rho, p = spearmanr(x[valid], y[valid])
                rho_v, p_v = float(rho), float(p)
            else:
                rho_v, p_v = np.nan, np.nan
            tmp_r.append({
                'variant': var, 'contrast': c_name, 'attribute': col,
                'n_basins': int(valid.sum()), 'spearman_rho_delta_nse': rho_v, 'p_value': p_v,
            })
            pvs.append(p_v)
        for r, ph in zip(tmp_r, holm_bonferroni(pvs)):
            r['p_holm_within_contrast'] = ph
            sp_rows.append(r)
    sp_df = pd.DataFrame(sp_rows)

    # 15. Write all CSV outputs
    print('[5/5] Writing CSV outputs and SHA-256 manifest...', flush=True)
    per_basin_df.to_csv(out_dir / 'STRESS_per_basin_metrics.csv', index=False)
    seed_df.to_csv(out_dir / 'STRESS_seed_summary.csv', index=False)
    fam_df.to_csv(out_dir / 'STRESS_family_summary.csv', index=False)
    comp_df.to_csv(out_dir / 'STRESS_composite_summary.csv', index=False)
    paired_df.to_csv(out_dir / 'STRESS_paired_wilcoxon_holm.csv', index=False)
    mm_ir_df.to_csv(out_dir / 'STRESS_masked_mean_vs_input_replacing.csv', index=False)
    uc_df.to_csv(out_dir / 'STRESS_unit_conv_mechanism.csv', index=False)
    dr_df.to_csv(out_dir / 'STRESS_masking_doseresponse.csv', index=False)
    o2_df.to_csv(out_dir / 'STRESS_only_eobs_q_vs_full_bstar.csv', index=False)
    sp_df.to_csv(out_dir / 'STRESS_attribute_spearman.csv', index=False)
    if retrain_2src_infos:
        pd.DataFrame(retrain_2src_infos).to_csv(out_dir / 'STRESS_only_eobs_q_retrain_runs.csv', index=False)

    all_passed = (
        not missing_sources
        and len(contracts) == expected_total_entries
        and int(common_mask.sum()) == 657347
        and int((common_mask.sum(axis=0) > 0).sum()) == 451
        and max_s0_replay_diff <= 2e-5
        and max_s0_cross_exp_diff <= 1e-6
        and max_18_vs_19_s2_diff == 0.0
        and native_2src_errs['max_rel_nse'] <= 1e-6
        and native_2src_errs['max_kge'] <= 2e-5
    )
    checks = {
        'allow_partial': bool(args.allow_partial),
        'missing_sources': missing_sources,
        'contracts_loaded': len(contracts),
        'expected_contracts': expected_total_entries,
        'variants_loaded': sorted({v for v, _, _ in contracts}),
        'common_mask_valid_pairs': int(common_mask.sum()),
        'common_mask_valid_basins': int((common_mask.sum(axis=0) > 0).sum()),
        'max_s0_replay_diff': float(max_s0_replay_diff),
        'native_2src_errs': native_2src_errs,
        **cross_exp_checks,
        'all_11_complete': (not missing_sources) and len(contracts) == expected_total_entries,
        'all_passed': bool(all_passed),
    }
    (out_dir / 'STRESS_evaluation_checks.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')

    files = sorted(p for p in out_dir.rglob('*') if p.is_file() and p.name != 'manifest.csv')
    manifest = pd.DataFrame([{'file': p.relative_to(out_dir).as_posix(), 'bytes': p.stat().st_size, 'sha256': sha256_file(p)} for p in files])
    manifest.to_csv(out_dir / 'manifest.csv', index=False)
    print('Completed PerSource_Stress_Evaluate:', json.dumps(checks))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
