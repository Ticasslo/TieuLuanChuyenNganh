"""Inference-only cross-architecture per-source & compound stress test kernel: 20_STRESS_ArchFilter_Seed222."""

from __future__ import annotations

import copy
import gc
import importlib.metadata as md
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

KERNEL_NAME = '20_STRESS_ArchFilter_Seed222'
KIND = 'loco'
EXPECTED_CONTRACTS = 20
NH_REPO = 'https://github.com/Ticasslo/neuralhydrology.git'
NH_COMMIT = '2ccaa147a6ec87d0f56fa3e2f11b1bf38079253f'
TARGETS = json.loads('[\n  {\n    "variant": "input_replacing",\n    "seed": 222,\n    "scenarios": [\n      "S0",\n      "drop_ERA5L",\n      "drop_EOBS",\n      "drop_MSWEP",\n      "drop_GLEAM",\n      "drop_ERA5L_GLEAM",\n      "drop_EOBS_Q",\n      "drop_ERA5L_EOBS",\n      "drop_SAT",\n      "drop_ALL_MET"\n    ]\n  },\n  {\n    "variant": "old_filter",\n    "seed": 222,\n    "scenarios": [\n      "S0",\n      "drop_ERA5L",\n      "drop_EOBS",\n      "drop_MSWEP",\n      "drop_GLEAM",\n      "drop_ERA5L_GLEAM",\n      "drop_EOBS_Q",\n      "drop_ERA5L_EOBS",\n      "drop_SAT",\n      "drop_ALL_MET"\n    ]\n  }\n]')

# <<< HELPER_START >>>
"""Shared runtime helpers for cross-architecture single- & compound-source stress evaluation.

Extends Component_Ablation helpers without modifying any files inside NeuralHydrology/.
"""


import copy
import gc
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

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

STRESS_SCENARIOS = (
    'S0',
    'drop_ERA5L',
    'drop_EOBS',
    'drop_MSWEP',
    'drop_GLEAM',
    'drop_ERA5L_GLEAM',
    'drop_EOBS_Q',
    'drop_ERA5L_EOBS',
    'drop_SAT',
    'drop_ALL_MET',
)

P05S05_SCENARIOS = ALL_STRESS_SCENARIOS + ('S1_Q1', 'S1_Q3', 'S1_Q7', 'S3', 'S4')

ONLY_EOBS_Q_SCENARIOS = ('S0', 'S1_Q1', 'S1_Q3', 'S1_Q7', 'drop_Q', 'drop_EOBS', 'drop_EOBS_Q')

DROP_SOURCE_MAP = {
    'S0': (),
    'drop_ERA5L': ('ERA5L',),
    'drop_EOBS': ('EOBS',),
    'drop_MSWEP': ('MSWEP',),
    'drop_GLEAM': ('GLEAM',),
    'drop_Q': ('Q',),
    'drop_ERA5L_GLEAM': ('ERA5L', 'GLEAM'),
    'drop_EOBS_Q': ('EOBS', 'Q'),
    'drop_ERA5L_EOBS': ('ERA5L', 'EOBS'),
    'drop_SAT': ('ERA5L', 'MSWEP', 'GLEAM'),
    'drop_ALL_MET': ('ERA5L', 'EOBS', 'MSWEP', 'GLEAM'),
}

PARTIAL_STRESS_SCENARIOS = ('S1_Q1', 'S1_Q3', 'S1_Q7', 'S3', 'S4')

Q_HINDCAST_COLS = ('qmean_mmd', 'qmax_mmd', 'qmean_m3s', 'qmax_m3s')

EXPECTED_STRESS_PARAMS = {
    'full_bstar': 84865,
    'b3_p05s05': 84865,
    'no_masking': 84865,
    'no_unit_conv': 84865,
    'no_qmax': 84849,
    'input_replacing': 84897,
    'old_filter': 84865,
    'only_eobs_q': 84433,
}


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open('rb') as fp:
        for block in iter(lambda: fp.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def verify_source_groups(groups: list[list[str]], mode: str = '5src') -> dict[str, list[str]]:
    """Assert canonical source-group ordering and return {source_name: columns} map."""
    if mode == '5src':
        if len(groups) != 5:
            raise ValueError(f'Expected 5 hindcast source groups, got {len(groups)}: {groups}')
        source_map: dict[str, list[str]] = {}
        for idx, (src, prefix) in enumerate([('ERA5L', 'ERA5L_'), ('EOBS', 'EOBS_'), ('MSWEP', 'MSWEP_'), ('GLEAM', 'GLEAM_')]):
            if not groups[idx] or not all(col.startswith(prefix) for col in groups[idx]):
                raise ValueError(f'Group {idx} mismatch for {prefix!r}: {groups[idx]}')
            source_map[src] = list(groups[idx])
        if not groups[4] or not all(col in Q_HINDCAST_COLS for col in groups[4]):
            raise ValueError(f'Group 4 mismatch for Q columns: {groups[4]}')
        source_map['Q'] = list(groups[4])
        return source_map
    if mode == 'only_eobs_q':
        if len(groups) != 2:
            raise ValueError(f'Expected 2 hindcast source groups for only_eobs_q, got {len(groups)}: {groups}')
        if not groups[0] or not all(col.startswith('EOBS_') for col in groups[0]):
            raise ValueError(f'Group 0 mismatch for EOBS_: {groups[0]}')
        if list(groups[1]) != ['qmean_mmd', 'qmax_mmd']:
            raise ValueError(f'Group 1 mismatch for Q in only_eobs_q: {groups[1]}')
        return {'EOBS': list(groups[0]), 'Q': list(groups[1])}
    raise ValueError(f'Unknown source group mode: {mode!r}')


def mask_per_source_inputs(batch: dict, scenario: str, groups: list[list[str]], mode: str = '5src') -> dict:
    """Apply full-window or operational partial-window NaN masking without mutating batch."""
    if scenario not in DROP_SOURCE_MAP and scenario not in PARTIAL_STRESS_SCENARIOS:
        raise ValueError(f'Unknown stress scenario: {scenario!r}')
    source_map = verify_source_groups(groups, mode=mode)
    if scenario == 'S0':
        return batch
    import torch

    hidden = dict(batch['x_d_hindcast'])
    if scenario in DROP_SOURCE_MAP:
        for src in DROP_SOURCE_MAP[scenario]:
            if src not in source_map:
                raise ValueError(f'Scenario {scenario!r} requires source {src!r}, absent from mode {mode!r}')
            for name in source_map[src]:
                hidden[name] = torch.full_like(hidden[name], float('nan'))
        return dict(batch, x_d_hindcast=hidden)

    if scenario.startswith('S1_Q'):
        k = int(scenario[-1])
        for name in source_map['Q']:
            masked = hidden[name].clone()
            if masked.shape[1] < k:
                raise ValueError(f'Sequence length {masked.shape[1]} < {k} for {scenario}')
            masked[:, -k:, :] = float('nan')
            hidden[name] = masked
        return dict(batch, x_d_hindcast=hidden)

    if scenario in ('S3', 'S4'):
        if 'ERA5L' not in source_map or 'GLEAM' not in source_map:
            raise ValueError(f'Scenario {scenario!r} requires ERA5L and GLEAM, absent from mode {mode!r}')
        for name in source_map['ERA5L']:
            masked = hidden[name].clone()
            if masked.shape[1] < 5:
                raise ValueError(f'Sequence length {masked.shape[1]} < 5 for {scenario}')
            masked[:, -5:, :] = float('nan')
            hidden[name] = masked
        for name in source_map['GLEAM']:
            hidden[name] = torch.full_like(hidden[name], float('nan'))
        if scenario == 'S4':
            for name in source_map['Q']:
                masked = hidden[name].clone()
                masked[:, -1:, :] = float('nan')
                hidden[name] = masked
        return dict(batch, x_d_hindcast=hidden)

    raise AssertionError(f'Unhandled scenario {scenario!r}')


def build_q_input_dir(
    lamah_dir: Path, work_dir: Path, basins: list[str], normalize_q: bool = True
) -> tuple[Path, np.ndarray, pd.Series]:
    """Construct temporary LamaH_q_mmd_input or LamaH_q_m3s_input directory."""
    import shutil
    from neuralhydrology.datasetzoo.lamah import _normalize_discharge, load_lamah_attributes, load_lamah_discharge

    dir_name = 'LamaH_q_mmd_input' if normalize_q else 'LamaH_q_m3s_input'
    q_dir = work_dir / dir_name
    if q_dir.exists():
        shutil.rmtree(q_dir)
    sub_a = 'A_basins_total_upstrm'
    ts_daily = Path('2_timeseries') / 'daily'
    area_series = load_lamah_attributes(lamah_dir, sub_dataset='lamah_a')['area_gov']
    areas = area_series.loc[basins].to_numpy(dtype=np.float64)
    if not np.isfinite(areas).all() or (areas <= 0).any():
        raise ValueError('Invalid area_gov values')

    (q_dir / sub_a / ts_daily).mkdir(parents=True, exist_ok=True)
    for link, target in [
        (q_dir / sub_a / '1_attributes', lamah_dir / sub_a / '1_attributes'),
        (q_dir / 'D_gauges', lamah_dir / 'D_gauges'),
    ]:
        if not (link.exists() or link.is_symlink()):
            link.symlink_to(target, target_is_directory=True)

    date_cols = ['YYYY', 'MM', 'DD']
    q_src = {'qmean_mmd': 'qmean', 'qmax_mmd': 'qmax'} if normalize_q else {'qmean_m3s': 'qmean', 'qmax_m3s': 'qmax'}
    for basin in basins:
        forcing = pd.read_csv(lamah_dir / sub_a / ts_daily / f'ID_{basin}.csv', sep=';', dtype=str, keep_default_na=False)
        keys = pd.to_datetime(forcing[date_cols].astype(int).rename(columns={'YYYY': 'year', 'MM': 'month', 'DD': 'day'}))
        for col, src in q_src.items():
            q_vals = load_lamah_discharge(
                lamah_dir, basin, temporal_resolution='1D', normalize_discharge=False, target_name=src
            )[src]
            if normalize_q:
                q_vals = _normalize_discharge(ser=q_vals, area=area_series.loc[basin], temporal_resolution='1D')
            forcing[col] = keys.map(q_vals).map(lambda v: '' if pd.isna(v) else format(v, '.17g'))
        forcing.to_csv(q_dir / sub_a / ts_daily / f'ID_{basin}.csv', sep=';', index=False)
    return q_dir, areas, area_series


def load_canonical_obs_and_pers(
    lamah_dir: Path, basins: list[str], test_dates: pd.DatetimeIndex, area_series: pd.Series
) -> tuple[np.ndarray, np.ndarray]:
    """Load float64 observed qmax and lag-1 persistence in mm/day from LamaH D_gauges."""
    from neuralhydrology.datasetzoo.lamah import _normalize_discharge, load_lamah_discharge

    pers_dates = test_dates - pd.Timedelta(days=1)
    obs_mat = np.full((len(test_dates), len(basins)), np.nan, dtype=np.float64)
    pers_mat = np.full((len(test_dates), len(basins)), np.nan, dtype=np.float64)
    for j, basin in enumerate(basins):
        raw_q = load_lamah_discharge(
            lamah_dir, basin, temporal_resolution='1D', normalize_discharge=False, target_name='qmax'
        )['qmax']
        norm_q = _normalize_discharge(ser=raw_q, area=area_series.loc[basin], temporal_resolution='1D')
        obs_mat[:, j] = norm_q.reindex(test_dates).to_numpy(dtype=np.float64)
        pers_mat[:, j] = norm_q.reindex(pers_dates).to_numpy(dtype=np.float64)
    return obs_mat, pers_mat


def extract_results_matrices(
    results: dict, basins: list[str], test_dates: pd.DatetimeIndex, clip_to_zero: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract aligned (T, N) float64 native_obs, raw_sim, and clipped_sim matrices from Tester output."""
    key_map = {str(int(str(k).strip())): k for k in results}
    if len(key_map) != len(results) or set(key_map) != set(basins):
        raise ValueError('Basin key mismatch in tester results')
    native = np.full((len(test_dates), len(basins)), np.nan, dtype=np.float64)
    raw = np.full((len(test_dates), len(basins)), np.nan, dtype=np.float64)
    for j, b in enumerate(basins):
        xr_ = results[key_map[b]]['1D']['xr']
        if (
            not np.array_equal(xr_['time_step'].values, [0])
            or not pd.DatetimeIndex(xr_['date'].values).as_unit('ns').equals(test_dates)
        ):
            raise ValueError(f'Axis mismatch for basin {b}')
        native[:, j] = xr_['qmax_obs'].transpose('date', 'time_step').values[:, 0]
        raw[:, j] = xr_['qmax_sim'].transpose('date', 'time_step').values[:, 0]
    sim = np.maximum(raw, 0.0) if clip_to_zero else raw.copy()
    return native, raw, sim


def check_stress_preflight(
    cfg, variant: str, scenarios: tuple[str, ...] = STRESS_SCENARIOS, mode: str = '5src'
) -> dict:
    """Verify parameter count, embedding layout, S0 replay, and zero leakage across stress modes."""
    import torch
    from neuralhydrology.modelzoo import get_model

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    cfg_p = copy.deepcopy(cfg)
    cfg_p.update_config({'device': device})
    model = get_model(cfg_p).to(device).eval()
    n_params = int(sum(p.numel() for p in model.parameters()))
    expected_params = EXPECTED_STRESS_PARAMS[variant]
    if n_params != expected_params:
        raise ValueError(f'Variant {variant}: expected {expected_params} params, got {n_params}')

    groups = [list(g) for g in cfg_p.hindcast_inputs]
    verify_source_groups(groups, mode=mode)
    n_hind_emb = len(model.hindcast_embedding_net.dynamics_embeddings)
    n_fcst_emb = len(model.forecast_embedding_net.dynamics_embeddings)
    if variant == 'input_replacing':
        if n_hind_emb != 1 or n_fcst_emb != 1:
            raise ValueError(f'input_replacing requires 1 shared embedding, got {n_hind_emb}/{n_fcst_emb}')
    elif mode == 'only_eobs_q':
        if n_hind_emb != 2 or n_fcst_emb != 1:
            raise ValueError(f'only_eobs_q requires 2/1 embeddings, got {n_hind_emb}/{n_fcst_emb}')
    else:
        if n_hind_emb != 5 or n_fcst_emb != 1:
            raise ValueError(f'Variant {variant} requires 5/1 embeddings, got {n_hind_emb}/{n_fcst_emb}')

    torch.manual_seed(0)
    batch = {
        'x_d_hindcast': {n: torch.randn(2, 364, 1, device=device) for g in groups for n in g},
        'x_d_forecast': {n: torch.randn(2, 1, 1, device=device) for g in cfg_p.forecast_inputs for n in g},
        'x_s': torch.randn(2, len(cfg_p.static_attributes), device=device),
    }
    fcst_orig = {k: v.clone() for k, v in batch['x_d_forecast'].items()}
    stat_orig = batch['x_s'].clone()
    with torch.no_grad():
        ref_out = model(batch)['y_hat']
        scen_deltas = {}
        for scen in scenarios:
            masked_batch = mask_per_source_inputs(batch, scen, groups, mode=mode)
            out = model(masked_batch)['y_hat']
            if not torch.isfinite(out).all():
                raise FloatingPointError(f'Non-finite preflight output for {variant}/{scen}')
            for fk, fv in fcst_orig.items():
                torch.testing.assert_close(masked_batch['x_d_forecast'][fk], fv, rtol=0, atol=0)
            torch.testing.assert_close(masked_batch['x_s'], stat_orig, rtol=0, atol=0)
            if scen == 'S0':
                torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
            else:
                delta = float((out - ref_out).abs().max().item())
                if delta <= 1e-6:
                    raise RuntimeError(f'{variant}/{scen} produced zero output change vs S0')
                scen_deltas[scen] = delta
                changed = dict(batch, x_d_hindcast={k: v.clone() for k, v in batch['x_d_hindcast'].items()})
                for name in batch['x_d_hindcast']:
                    nan_pos = masked_batch['x_d_hindcast'][name].isnan()
                    changed['x_d_hindcast'][name][nan_pos] = 9876.0
                out_mut = model(mask_per_source_inputs(changed, scen, groups, mode=mode))['y_hat']
                torch.testing.assert_close(out, out_mut, rtol=0, atol=0)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        'variant': variant,
        'n_params': n_params,
        'n_hindcast_embeddings': n_hind_emb,
        'n_forecast_embeddings': n_fcst_emb,
        'scenarios_verified': list(scenarios),
        'scenario_deltas_vs_s0': scen_deltas,
        'zero_leakage_asserted': True,
    }


def run_stress_scenarios_and_export(
    tester,
    run_dir: Path,
    lamah_dir: Path,
    basins: list[str],
    area_series: pd.Series,
    out_contracts_dir: Path,
    tag: str,
    seed: int,
    scenarios: tuple[str, ...],
    library_commit: str,
    extra_meta: dict | None = None,
    mode: str = '5src',
) -> dict:
    """Run requested per-source & compound stress scenarios once per basin and export .npz contracts."""
    import torch

    if 'S0' not in scenarios:
        raise ValueError('scenarios must include S0 for replay verification')

    started = time.time()
    out_contracts_dir.mkdir(parents=True, exist_ok=True)
    tester._load_weights(epoch='best')
    model = tester.model
    model.eval()

    saved_results_path = run_dir / 'test' / 'best_model' / 'test_results.p'
    with saved_results_path.open('rb') as fp:
        saved_results = pickle.load(fp)

    cfg = tester.cfg
    groups = [list(g) for g in cfg.hindcast_inputs]
    verify_source_groups(groups, mode=mode)
    test_start = pd.Timestamp(cfg.test_start_date[0] if isinstance(cfg.test_start_date, list) else cfg.test_start_date)
    test_end = pd.Timestamp(cfg.test_end_date[0] if isinstance(cfg.test_end_date, list) else cfg.test_end_date)
    test_dates = pd.date_range(test_start, test_end, freq='D').as_unit('ns')
    test_dates_d = test_dates.to_numpy().astype('datetime64[D]')
    n_days, n_basins = len(test_dates), len(basins)

    clip_list = cfg.clip_targets_to_zero or []
    clip_to_zero = 'qmax' in ([clip_list] if isinstance(clip_list, str) else clip_list)
    areas = area_series.loc[basins].to_numpy(dtype=np.float64)
    obs_canonical, pers_canonical = load_canonical_obs_and_pers(lamah_dir, basins, test_dates, area_series)
    saved_native, saved_raw, _saved_sim = extract_results_matrices(saved_results, basins, test_dates, clip_to_zero)
    if not np.allclose(saved_native, obs_canonical, rtol=1e-5, atol=1e-5, equal_nan=True):
        raise RuntimeError(f'{tag} seed {seed}: saved native obs diverged from canonical LamaH qmax')

    feat_scale_f32 = np.float32(tester.scaler['xarray_feature_scale']['qmax'].values.item())
    feat_center_f32 = np.float32(tester.scaler['xarray_feature_center']['qmax'].values.item())

    raw_mats = {s: np.full((n_days, n_basins), np.nan, dtype=np.float64) for s in scenarios}
    native_obs_mat = np.full((n_days, n_basins), np.nan, dtype=np.float64)

    with torch.no_grad():
        for j, basin in enumerate(basins):
            ds = tester.cached_datasets[basin]
            loader = tester._get_loader(ds)
            row_chunks = []
            obs_chunks = []
            scen_chunks = {s: [] for s in scenarios}
            for batch in loader:
                dates_b = np.asarray(batch['date'][:, -1]).astype('datetime64[D]')
                row_idx = np.searchsorted(test_dates_d, dates_b)
                if not np.array_equal(test_dates_d[row_idx], dates_b):
                    raise ValueError(f'{tag} seed {seed} basin {basin}: test date outside test_dates')
                row_chunks.append(row_idx)
                obs_chunks.append((batch['y'][:, -1, 0].cpu().numpy() * feat_scale_f32 + feat_center_f32).astype(np.float64))
                for scen in scenarios:
                    masked = mask_per_source_inputs(batch, scen, groups, mode=mode)
                    prepared = model.pre_model_hook(masked, is_train=False)
                    yhat = (model(prepared)['y_hat'][:, -1, 0].cpu().numpy() * feat_scale_f32 + feat_center_f32).astype(np.float64)
                    if np.isinf(yhat).any():
                        raise FloatingPointError(f'{tag} seed {seed} {basin} {scen}: infinite prediction')
                    scen_chunks[scen].append(yhat)
            rows_all = np.concatenate(row_chunks)
            native_obs_mat[rows_all, j] = np.concatenate(obs_chunks)
            for scen in scenarios:
                raw_mats[scen][rows_all, j] = np.concatenate(scen_chunks[scen])

    if not np.allclose(native_obs_mat, saved_native, rtol=1e-5, atol=1e-5, equal_nan=True):
        raise RuntimeError(f'{tag} seed {seed}: replayed obs mismatch vs saved test_results.p')

    s0_raw_diff = float(np.nanmax(np.abs(raw_mats['S0'] - saved_raw)))
    if (
        not np.array_equal(np.isfinite(raw_mats['S0']), np.isfinite(saved_raw))
        or not np.allclose(raw_mats['S0'], saved_raw, rtol=1e-6, atol=2e-5, equal_nan=True)
    ):
        raise RuntimeError(f'{tag} seed {seed}: S0 raw replay mismatch ({s0_raw_diff:.3e})')

    s0_sim = np.maximum(raw_mats['S0'], 0.0) if clip_to_zero else raw_mats['S0'].copy()
    s0_finite = np.isfinite(s0_sim)
    scenario_summary = {}
    exported_files = []
    for scen in scenarios:
        raw_m = raw_mats[scen]
        sim_m = np.maximum(raw_m, 0.0) if clip_to_zero else raw_m.copy()
        if not np.array_equal(np.isfinite(sim_m), s0_finite):
            raise RuntimeError(f'{tag} seed {seed} {scen}: finite prediction mask changed vs S0')
        if scen != 'S0':
            delta_s0 = float(np.nanmax(np.abs(sim_m - s0_sim)))
            if delta_s0 <= 1e-5:
                raise RuntimeError(f'{tag} seed {seed} {scen}: predictions identical to S0 ({delta_s0:.3e})')
        else:
            delta_s0 = 0.0

        meta = {
            'variant': tag,
            'seed': int(seed),
            'period': 'test',
            'scenario': scen,
            'lead': 1,
            'library_commit': library_commit,
            'clip_to_zero': clip_to_zero,
            's0_replay_max_abs_diff': s0_raw_diff if scen == 'S0' else None,
        }
        if extra_meta:
            meta.update(extra_meta)
        npz_path = out_contracts_dir / f'{tag}_seed{seed}_test_{scen}_lead1.npz'
        np.savez_compressed(
            npz_path,
            dates=test_dates_d,
            origin_dates=test_dates_d,
            persistence_source_dates=test_dates_d - np.timedelta64(1, 'D'),
            basin_ids=np.array(basins),
            area_gov_km2=areas,
            obs_mm_day=obs_canonical,
            persistence_mm_day=pers_canonical,
            sim_raw_mm_day=raw_m,
            sim_mm_day=sim_m,
            metadata_json=json.dumps(meta, ensure_ascii=False, sort_keys=True),
        )
        exported_files.append(npz_path.name)

        nses, rmses = [], []
        for j in range(n_basins):
            m = np.isfinite(obs_canonical[:, j]) & np.isfinite(sim_m[:, j])
            if m.sum() >= 2:
                o = obs_canonical[m, j]
                s = sim_m[m, j]
                sse = float(np.sum((s - o) ** 2))
                vo = float(np.sum((o - o.mean()) ** 2))
                if vo > 0:
                    nses.append(1.0 - sse / vo)
                rmses.append(float(np.sqrt(sse / m.sum())))
        scenario_summary[scen] = {
            'median_NSE': float(np.nanmedian(nses)),
            'median_RMSE': float(np.nanmedian(rmses)),
            'max_abs_diff_vs_s0': delta_s0,
            'contract_file': npz_path.name,
        }

    del saved_results
    gc.collect()
    return {
        'tag': tag,
        'seed': int(seed),
        's0_raw_max_abs_diff_vs_saved': s0_raw_diff,
        'elapsed_seconds': round(time.time() - started, 2),
        'contracts': exported_files,
        'scenarios': scenario_summary,
    }
# <<< HELPER_END >>>

def inside(root: Path, relative: str) -> Path:
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f'Path escapes input root: {relative}')
    return path


def find_unique_dir(root: Path, name: str) -> Path:
    hits = sorted(p for p in root.rglob(name) if p.is_dir())
    if len(hits) != 1:
        raise FileNotFoundError(f'Expected 1 directory {name} under {root}, found {len(hits)}: {hits}')
    return hits[0]


def check_manifest_subset(root: Path, manifest_path: Path, required: list[Path]) -> None:
    manifest = pd.read_csv(manifest_path)
    col = 'file' if 'file' in manifest else 'tệp'
    known = dict(zip(manifest[col], manifest['sha256']))
    for path in required:
        rel = path.resolve().relative_to(root.resolve()).as_posix()
        if rel not in known:
            raise ValueError(f'Manifest missing required file: {rel}')
        if sha256_file(path) != known[rel]:
            raise ValueError(f'SHA-256 mismatch for {rel}')


def discover_ref_checkpoints(input_root: Path, target_kind: str) -> dict[tuple[str, int], dict]:
    found: dict[tuple[str, int], dict] = {}
    if target_kind == 'ref':
        patterns = (('b3_output', 'full_bstar'), ('b2_output', 'no_masking'))
        expected = {(t['variant'], s) for t in TARGETS for s in t['seeds']}
    elif target_kind == 'ref_p05s05':
        patterns = (('b3_output', 'b3_p05s05'),)
        expected = {(t['variant'], s) for t in TARGETS for s in t['seeds']}
    else:
        raise ValueError(f'Unsupported ref target_kind: {target_kind!r}')

    for folder_name, variant in patterns:
        for env_path in sorted(input_root.rglob(f'{folder_name}/environment.json')):
            env = json.loads(env_path.read_text(encoding='utf-8'))
            if variant == 'full_bstar':
                if env.get('step') != 'B3' or env.get('mask_level') != 'P10S12':
                    continue
            elif variant == 'b3_p05s05':
                if env.get('step') != 'B3' or env.get('mask_level') != 'P05S05':
                    continue
            else:
                if env.get('step') != 'B2':
                    continue
            seed = int(env['seed'])
            key = (variant, seed)
            if key in found:
                raise RuntimeError(f'Duplicate ref input for {key}')
            root = env_path.parent.parent
            run_dir = inside(root, env['run_dir'])
            required = [
                env_path,
                run_dir / 'config.yml',
                run_dir / 'best_model.pt',
                run_dir / 'train_data' / 'train_data_scaler.yml',
                run_dir / 'test' / 'best_model' / 'test_results.p',
                run_dir / 'test' / 'best_model' / 'test_metrics.csv',
            ]
            check_manifest_subset(root, env_path.parent / 'manifest.csv', required)
            found[key] = {'variant': variant, 'seed': seed, 'env_path': env_path, 'env': env, 'root': root, 'run_dir': run_dir}
    if not expected.issubset(found):
        raise RuntimeError(f'Missing ref checkpoints: expected {sorted(expected)}, found {sorted(found)}')
    return found


def discover_loco_checkpoints(input_root: Path) -> dict[tuple[str, int], dict]:
    found: dict[tuple[str, int], dict] = {}
    for env_path in sorted(input_root.rglob('b3_output/environment.json')):
        env = json.loads(env_path.read_text(encoding='utf-8'))
        if env.get('step') != 'LOCO_component_ablation':
            continue
        variant = str(env['loco_variant'])
        seed = int(env['seed'])
        key = (variant, seed)
        if key in found:
            raise RuntimeError(f'Duplicate LOCO input for {key}')
        root = env_path.parent.parent
        run_dir = inside(root, env['run_dir'])
        required = [
            env_path,
            run_dir / 'config.yml',
            run_dir / 'best_model.pt',
            run_dir / 'train_data' / 'train_data_scaler.yml',
            run_dir / 'test' / 'best_model' / 'test_results.p',
            run_dir / 'test' / 'best_model' / 'test_metrics.csv',
        ]
        check_manifest_subset(root, env_path.parent / 'manifest.csv', required)
        found[key] = {'variant': variant, 'seed': seed, 'env_path': env_path, 'env': env, 'root': root, 'run_dir': run_dir}
    expected = {(t['variant'], int(t['seed'])) for t in TARGETS}
    if set(found) != expected:
        raise RuntimeError(f'Expected LOCO checkpoints {sorted(expected)}, found {sorted(found)}')
    return found


def main() -> None:
    t_start = time.time()
    is_kaggle = Path('/kaggle/working').exists()
    input_root = Path(os.environ.get('STRESS_INPUT_ROOT', '/kaggle/input' if is_kaggle else '.'))
    work_dir = Path('/kaggle/working') if is_kaggle else Path('stress_work')
    out_dir = work_dir / 'stress_output'
    contracts_dir = out_dir / 'contracts'
    contracts_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', f'git+{NH_REPO}@{NH_COMMIT}'], check=True)
    import torch
    from ruamel.yaml import YAML
    from neuralhydrology.evaluation import get_tester
    from neuralhydrology.utils.config import Config
    from neuralhydrology.utils.errors import NoEvaluationDataError

    direct = json.loads(md.distribution('neuralhydrology').read_text('direct_url.json') or '{}')
    if direct.get('vcs_info', {}).get('commit_id') != NH_COMMIT:
        raise RuntimeError('Installed neuralhydrology commit mismatch')

    lamah_dir = find_unique_dir(input_root, 'LamaH_extended')
    exp_dir = find_unique_dir(input_root, 'Experiments')
    basins = [str(int(x)) for x in (exp_dir / 'basins_filtered.txt').read_text().split()]
    if len(basins) != 451 or len(set(basins)) != 451:
        raise RuntimeError('Expected 451 unique basins in basins_filtered.txt')

    if KIND in ('ref', 'ref_p05s05'):
        ckpt_map = discover_ref_checkpoints(input_root, KIND)
        run_queue = [
            (t['variant'], int(s), tuple(t['scenarios']))
            for t in TARGETS
            for s in t['seeds']
        ]
    else:
        ckpt_map = discover_loco_checkpoints(input_root)
        run_queue = [
            (t['variant'], int(t['seed']), tuple(t['scenarios']))
            for t in TARGETS
        ]

    need_mmd = any(v != 'no_unit_conv' for v, _, _ in run_queue)
    need_m3s = any(v == 'no_unit_conv' for v, _, _ in run_queue)
    q_dirs: dict[bool, Path] = {}
    area_series = None
    yaml_rt = YAML(typ='safe')
    reports = []
    preflights = {}
    try:
        if need_mmd:
            qd, _areas, area_series = build_q_input_dir(lamah_dir, work_dir, basins, normalize_q=True)
            q_dirs[True] = qd
        if need_m3s:
            qd3, _areas3, area_s3 = build_q_input_dir(lamah_dir, work_dir, basins, normalize_q=False)
            q_dirs[False] = qd3
            if area_series is None:
                area_series = area_s3

        for variant, seed, scenarios in run_queue:
            info = ckpt_map[(variant, seed)]
            src_run = info['run_dir']
            normalize_q = (variant != 'no_unit_conv')
            q_dir = q_dirs[normalize_q]
            work_run = work_dir / f'stress_run_{variant}_seed{seed}'
            if work_run.exists():
                shutil.rmtree(work_run)
            (work_run / 'train_data').mkdir(parents=True, exist_ok=True)
            (work_run / 'img_log').mkdir(parents=True, exist_ok=True)
            (work_run / 'test' / 'best_model').mkdir(parents=True, exist_ok=True)

            shutil.copy2(src_run / 'best_model.pt', work_run / 'best_model.pt')
            shutil.copy2(src_run / 'train_data' / 'train_data_scaler.yml', work_run / 'train_data' / 'train_data_scaler.yml')
            shutil.copy2(
                src_run / 'test' / 'best_model' / 'test_results.p',
                work_run / 'test' / 'best_model' / 'test_results.p',
            )

            basin_file = work_run / 'test_basins.txt'
            basin_file.write_text('\n'.join(basins) + '\n', encoding='utf-8')

            cfg_dict = yaml_rt.load((src_run / 'config.yml').read_text(encoding='utf-8-sig'))
            cfg_dict.update({
                'data_dir': str(q_dir),
                'run_dir': str(work_run),
                'train_dir': str(work_run / 'train_data'),
                'img_log_dir': str(work_run / 'img_log'),
                'train_basin_file': str(basin_file),
                'validation_basin_file': str(basin_file),
                'test_basin_file': str(basin_file),
                'device': 'cuda:0' if torch.cuda.is_available() else 'cpu',
                'num_workers': 2,
                'verbose': 0,
                'data_on_gpu': bool(torch.cuda.is_available()),
            })
            cfg_path = work_run / 'config.yml'
            YAML().dump(cfg_dict, cfg_path)
            cfg_seed = Config(cfg_path)

            if variant not in preflights:
                preflights[variant] = check_stress_preflight(cfg_seed, variant, scenarios=scenarios, mode='5src')

            tester = get_tester(cfg=cfg_seed, run_dir=work_run, period='test', init_model=True)
            skipped = []
            for b in tester.basins:
                try:
                    tester.cached_datasets[b] = tester._get_dataset(b)
                except NoEvaluationDataError:
                    skipped.append(b)
            if skipped:
                raise RuntimeError(f'{variant} seed {seed}: skipped basins: {skipped}')

            rep = run_stress_scenarios_and_export(
                tester=tester,
                run_dir=work_run,
                lamah_dir=lamah_dir,
                basins=basins,
                area_series=area_series,
                out_contracts_dir=contracts_dir,
                tag=f'STRESS_{variant}',
                seed=seed,
                scenarios=scenarios,
                library_commit=NH_COMMIT,
                extra_meta={
                    'variant': variant,
                    'source_notebook': info['env'].get('notebook'),
                    'source_env_sha256': sha256_file(info['env_path']),
                },
                mode='5src',
            )
            reports.append(rep)
            d_eobs = rep['scenarios'].get('drop_EOBS', {}).get('median_NSE')
            d_sat = rep['scenarios'].get('drop_SAT', {}).get('median_NSE')
            d_allm = rep['scenarios'].get('drop_ALL_MET', {}).get('median_NSE')
            print(
                f"Done {variant} seed {seed}: S0 diff={rep['s0_raw_max_abs_diff_vs_saved']:.2e}, "
                f"S0={rep['scenarios']['S0']['median_NSE']:.4f} | drop_EOBS={d_eobs} | drop_SAT={d_sat} | drop_ALL_MET={d_allm} ({rep['elapsed_seconds']}s)",
                flush=True,
            )
            del tester
            shutil.rmtree(work_run, ignore_errors=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        total_contracts = sum(len(r['contracts']) for r in reports)
        if total_contracts != EXPECTED_CONTRACTS:
            raise RuntimeError(f'Expected {EXPECTED_CONTRACTS} contracts, exported {total_contracts}')

        summary_payload = {
            'complete': True,
            'kernel_name': KERNEL_NAME,
            'kind': KIND,
            'expected_contracts': EXPECTED_CONTRACTS,
            'total_contracts': total_contracts,
            'max_s0_replay_diff': max(r['s0_raw_max_abs_diff_vs_saved'] for r in reports),
            'runs': reports,
        }
        (out_dir / 'stress_summary.json').write_text(json.dumps(summary_payload, indent=2), encoding='utf-8')

        env_payload = {
            'notebook': KERNEL_NAME,
            'step': 'STRESS_per_source_and_compound',
            'kind': KIND,
            'library_commit': NH_COMMIT,
            'python': platform.python_version(),
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
            'preflights': preflights,
            'expected_contracts': EXPECTED_CONTRACTS,
            'total_contracts': total_contracts,
            'max_s0_replay_diff': summary_payload['max_s0_replay_diff'],
            'runtime_minutes': round((time.time() - t_start) / 60.0, 3),
        }
        (out_dir / 'environment.json').write_text(json.dumps(env_payload, indent=2), encoding='utf-8')
    finally:
        for qd in q_dirs.values():
            if qd.exists():
                shutil.rmtree(qd, ignore_errors=True)

    files = sorted(p for p in out_dir.rglob('*') if p.is_file() and p.name != 'manifest.csv')
    manifest = pd.DataFrame([
        {'file': p.relative_to(work_dir).as_posix(), 'bytes': p.stat().st_size, 'sha256': sha256_file(p)}
        for p in files
    ])
    manifest.to_csv(out_dir / 'manifest.csv', index=False)
    print(f'Completed {KERNEL_NAME} ({len(files)} files, {EXPECTED_CONTRACTS} contracts) cleanly in {(time.time() - t_start)/60.0:.2f} min')


if __name__ == '__main__':
    main()
