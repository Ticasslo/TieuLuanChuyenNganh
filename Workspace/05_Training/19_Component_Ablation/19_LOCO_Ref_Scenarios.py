"""Run Test S0-S4 missing-input scenario inference on verified 08_B3 (Full B*) and 06_B2 (No Source Masking) checkpoints.

Exports 42 compressed .npz test contracts (2 variants x 3 seeds x 7 scenarios) +
loco_ref_scenarios_summary.json + environment.json + manifest.csv under
/kaggle/working/loco_ref_output.
"""

from __future__ import annotations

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

NH_REPO = 'https://github.com/Ticasslo/neuralhydrology.git'
NH_COMMIT = '2ccaa147a6ec87d0f56fa3e2f11b1bf38079253f'
SEEDS = (111, 222, 333)
REF_VARIANTS = ('full_bstar', 'no_masking')

# <<< HELPER_START >>>
"""Shared runtime helpers for Backward Component Ablation (LOCO) on B* (SeqLSTM_Q_B3_P10S12).

Supports runtime patching of neuralhydrology.datasetzoo.basedataset inside Kaggle
execution kernels (never modifying the local repository), GPU preflight checks across
S0-S4, and fast single-pass test scenario contract (.npz) export.
"""


import copy
import gc
import hashlib
import importlib
import inspect
import json
import pickle
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCENARIOS = ('S0', 'S1_Q1', 'S1_Q3', 'S1_Q7', 'S2', 'S3', 'S4')
Q_HINDCAST_COLS = ('qmean_mmd', 'qmax_mmd', 'qmean_m3s', 'qmax_m3s')

EXPECTED_LOCO_PARAMS = {
    'full_bstar': 84865,
    'no_masking': 84865,
    'no_unit_conv': 84865,
    'no_qmax': 84849,
    'input_replacing': 84897,
    'old_filter': 84865,
}

EXPECTED_LOCO_SAMPLES = {
    'no_unit_conv': 1112307,
    'no_qmax': 1112307,
    'input_replacing': 1112307,
    'old_filter': 1094272,
}


def sha256_file(path: Path) -> str:
    """Compute SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open('rb') as fp:
        for block in iter(lambda: fp.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def mask_inputs(batch: dict, scenario: str) -> dict:
    """Apply post-normalization operational scenario masking matching 04_C2_LamaHCEExt_Scenarios."""
    if scenario not in SCENARIOS:
        raise ValueError(f'Unknown scenario: {scenario!r}')
    if scenario == 'S0':
        return batch
    hidden = dict(batch['x_d_hindcast'])
    for name, values in hidden.items():
        n = 0
        if name in Q_HINDCAST_COLS:
            if scenario.startswith('S1_Q'):
                n = int(scenario[-1])
            elif scenario == 'S2':
                n = values.shape[1]
            elif scenario == 'S4':
                n = 1
        if scenario in ('S3', 'S4'):
            if name.startswith('ERA5L_'):
                n = 5
            elif name.startswith('GLEAM_'):
                n = values.shape[1]
        if n:
            masked = values.clone()
            masked[:, -n:, :] = float('nan')
            hidden[name] = masked
    return dict(batch, x_d_hindcast=hidden)


def apply_basedataset_source_transform(source: str, mode: str) -> tuple[str, dict]:
    """Return patched basedataset.py source code and metadata without writing outside target caller."""
    a1 = 'if self.is_train and self.cfg.nan_handling_method != "masked_mean":'
    a2 = 'if self.is_train and self.cfg.nan_handling_method == "masked_mean":'
    orig_sha = hashlib.sha256(source.encode('utf-8')).hexdigest()

    if mode == 'none':
        return source, {'mode': mode, 'patched': False, 'original_sha256': orig_sha, 'patched_sha256': orig_sha}

    if source.count(a1) != 1 or source.count(a2) != 1:
        raise RuntimeError(f'Unexpected anchor counts in basedataset.py: a1={source.count(a1)}, a2={source.count(a2)}')

    if mode == 'input_replacing_keep_filter':
        r1 = 'if self.is_train and self.cfg.nan_handling_method not in ("masked_mean", "input_replacing"):'
        r2 = 'if self.is_train and self.cfg.nan_handling_method in ("masked_mean", "input_replacing"):'
        modified = source.replace(a1, r1).replace(a2, r2)
    elif mode == 'old_strict_filter':
        r1 = 'if self.is_train:'
        modified = source.replace(a1, r1)
    else:
        raise ValueError(f'Unknown basedataset patch mode: {mode!r}')

    if modified == source:
        raise RuntimeError(f'Source transform {mode!r} produced no changes')
    compile(modified, '<basedataset_patched>', 'exec')
    patch_sha = hashlib.sha256(modified.encode('utf-8')).hexdigest()
    return modified, {
        'mode': mode,
        'patched': True,
        'original_sha256': orig_sha,
        'patched_sha256': patch_sha,
    }


def install_basedataset_patch(mode: str) -> dict:
    """Runtime-patch installed neuralhydrology.datasetzoo.basedataset on disk and in active module."""
    if mode == 'none':
        return {'mode': 'none', 'patched': False}
    mod = importlib.import_module('neuralhydrology.datasetzoo.basedataset')
    path = Path(inspect.getfile(mod))
    original = path.read_text(encoding='utf-8')
    if f'LOCO_PATCH:{mode}' in original:
        sha = hashlib.sha256(original.encode('utf-8')).hexdigest()
        return {'file': path.name, 'mode': mode, 'already_patched': True, 'patched_sha256': sha}
    modified, meta = apply_basedataset_source_transform(original, mode)
    modified = f'# LOCO_PATCH:{mode}\n' + modified
    compile(modified, str(path), 'exec')
    old_class = mod.BaseDataset
    original_method = old_class._create_lookup_table
    path.write_text(modified, encoding='utf-8')
    exec(compile(modified, str(path), 'exec'), mod.__dict__)
    old_class._create_lookup_table = mod.BaseDataset._create_lookup_table
    old_class._loco_original_create_lookup_table = original_method
    mod.BaseDataset = old_class
    ds_pkg = importlib.import_module('neuralhydrology.datasetzoo')
    live_src = inspect.getsource(ds_pkg.LamaH._create_lookup_table)
    if mode == 'input_replacing_keep_filter' and 'input_replacing' not in live_src:
        raise RuntimeError('Patched LamaH._create_lookup_table missing input_replacing patch')
    if mode == 'old_strict_filter' and 'if self.is_train:' not in live_src:
        raise RuntimeError('Patched LamaH._create_lookup_table missing old_strict_filter patch')
    meta.update(
        file=path.name,
        already_patched=False,
        reloaded_sha256=hashlib.sha256(modified.encode('utf-8')).hexdigest(),
        live_class_verified=True,
    )
    return meta


def build_q_input_dir(
    lamah_dir: Path, work_dir: Path, basins: list[str], normalize_q: bool = True
) -> tuple[Path, np.ndarray, pd.Series]:
    """Construct temporary LamaH_q_mmd_input or LamaH_q_m3s_input directory."""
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


def check_loco_preflight(cfg, variant: str, expected_params: int | None = None) -> dict:
    """Verify exact architecture, parameter count, S0-S4 masking, and zero leakage on GPU."""
    import torch
    from neuralhydrology.modelzoo import get_model

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required for check_loco_preflight')
    cfg_p = copy.deepcopy(cfg)
    cfg_p.update_config({'device': 'cuda:0'})
    model = get_model(cfg_p).cuda().eval()
    n_params = int(sum(p.numel() for p in model.parameters()))
    target_params = EXPECTED_LOCO_PARAMS[variant] if expected_params is None else expected_params
    if n_params != target_params:
        raise ValueError(f'Variant {variant}: expected {target_params} params, got {n_params}')

    n_hind_emb = len(model.hindcast_embedding_net.dynamics_embeddings)
    n_fcst_emb = len(model.forecast_embedding_net.dynamics_embeddings)
    if variant == 'input_replacing':
        if n_hind_emb != 1 or n_fcst_emb != 1:
            raise ValueError(f'input_replacing requires 1 shared embedding, got {n_hind_emb}/{n_fcst_emb}')
    else:
        if n_hind_emb != 5 or n_fcst_emb != 1:
            raise ValueError(f'Variant {variant} requires 5/1 embeddings, got {n_hind_emb}/{n_fcst_emb}')

    torch.manual_seed(0)
    batch = {
        'x_d_hindcast': {n: torch.randn(2, 364, 1, device='cuda') for g in cfg_p.hindcast_inputs for n in g},
        'x_d_forecast': {n: torch.randn(2, 1, 1, device='cuda') for g in cfg_p.forecast_inputs for n in g},
        'x_s': torch.randn(2, len(cfg_p.static_attributes), device='cuda'),
    }
    with torch.no_grad():
        ref_out = model(batch)['y_hat']
        scen_deltas = {}
        for scen in SCENARIOS:
            masked_batch = mask_inputs(batch, scen)
            out = model(masked_batch)['y_hat']
            if not torch.isfinite(out).all():
                raise FloatingPointError(f'Non-finite preflight output for {variant}/{scen}')
            if scen == 'S0':
                torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
            else:
                delta = float((out - ref_out).abs().max().item())
                if delta <= 1e-6:
                    raise RuntimeError(f'{variant}/{scen} produced zero output change vs S0')
                scen_deltas[scen] = delta
                changed = dict(batch, x_d_hindcast={k: v.clone() for k, v in batch['x_d_hindcast'].items()})
                for name, orig_val in batch['x_d_hindcast'].items():
                    nan_pos = masked_batch['x_d_hindcast'][name].isnan()
                    changed['x_d_hindcast'][name][nan_pos] = 9876.0
                out_mut = model(mask_inputs(changed, scen))['y_hat']
                torch.testing.assert_close(out, out_mut, rtol=0, atol=0)
    del model
    torch.cuda.empty_cache()
    return {
        'variant': variant,
        'n_params': n_params,
        'n_hindcast_embeddings': n_hind_emb,
        'n_forecast_embeddings': n_fcst_emb,
        'scenarios_verified': list(SCENARIOS),
        'scenario_deltas_vs_s0': scen_deltas,
        'zero_leakage_asserted': True,
    }


def run_test_scenarios_and_export(
    tester,
    run_dir: Path,
    lamah_dir: Path,
    basins: list[str],
    area_series: pd.Series,
    out_contracts_dir: Path,
    tag: str,
    seed: int,
    library_commit: str,
    extra_meta: dict | None = None,
) -> dict:
    """Run S0-S4 test inference once per basin on GPU and export 7 compressed .npz contracts."""
    import torch

    started = time.time()
    out_contracts_dir.mkdir(parents=True, exist_ok=True)
    tester._load_weights(epoch='best')
    model = tester.model
    model.eval()

    saved_results_path = run_dir / 'test' / 'best_model' / 'test_results.p'
    with saved_results_path.open('rb') as fp:
        saved_results = pickle.load(fp)

    cfg = tester.cfg
    test_start = pd.Timestamp(cfg.test_start_date[0] if isinstance(cfg.test_start_date, list) else cfg.test_start_date)
    test_end = pd.Timestamp(cfg.test_end_date[0] if isinstance(cfg.test_end_date, list) else cfg.test_end_date)
    test_dates = pd.date_range(test_start, test_end, freq='D').as_unit('ns')
    test_dates_d = test_dates.to_numpy().astype('datetime64[D]')
    n_days, n_basins = len(test_dates), len(basins)

    clip_list = cfg.clip_targets_to_zero or []
    clip_to_zero = 'qmax' in ([clip_list] if isinstance(clip_list, str) else clip_list)
    areas = area_series.loc[basins].to_numpy(dtype=np.float64)
    obs_canonical, pers_canonical = load_canonical_obs_and_pers(lamah_dir, basins, test_dates, area_series)
    saved_native, saved_raw, saved_sim = extract_results_matrices(saved_results, basins, test_dates, clip_to_zero)
    if not np.allclose(saved_native, obs_canonical, rtol=1e-5, atol=1e-5, equal_nan=True):
        raise RuntimeError(f'{tag} seed {seed}: saved native obs diverged from canonical LamaH qmax')

    feat_scale_f32 = np.float32(tester.scaler['xarray_feature_scale']['qmax'].values.item())
    feat_center_f32 = np.float32(tester.scaler['xarray_feature_center']['qmax'].values.item())

    raw_mats = {s: np.full((n_days, n_basins), np.nan, dtype=np.float64) for s in SCENARIOS}
    native_obs_mat = np.full((n_days, n_basins), np.nan, dtype=np.float64)

    with torch.no_grad():
        for j, basin in enumerate(basins):
            ds = tester.cached_datasets[basin]
            loader = tester._get_loader(ds)
            row_chunks = []
            obs_chunks = []
            scen_chunks = {s: [] for s in SCENARIOS}
            for batch in loader:
                dates_b = np.asarray(batch['date'][:, -1]).astype('datetime64[D]')
                row_idx = np.searchsorted(test_dates_d, dates_b)
                if not np.array_equal(test_dates_d[row_idx], dates_b):
                    raise ValueError(f'{tag} seed {seed} basin {basin}: test date outside test_dates')
                row_chunks.append(row_idx)
                obs_chunks.append((batch['y'][:, -1, 0].cpu().numpy() * feat_scale_f32 + feat_center_f32).astype(np.float64))
                for scen in SCENARIOS:
                    masked = mask_inputs(batch, scen)
                    prepared = model.pre_model_hook(masked, is_train=False)
                    yhat = (model(prepared)['y_hat'][:, -1, 0].cpu().numpy() * feat_scale_f32 + feat_center_f32).astype(np.float64)
                    if np.isinf(yhat).any():
                        raise FloatingPointError(f'{tag} seed {seed} {basin} {scen}: infinite prediction')
                    scen_chunks[scen].append(yhat)
            rows_all = np.concatenate(row_chunks)
            native_obs_mat[rows_all, j] = np.concatenate(obs_chunks)
            for scen in SCENARIOS:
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
    for scen in SCENARIOS:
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

        # Compute quick median NSE/KGE/RMSE summary on finite obs & sim per basin for logging.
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


def discover_ref_inputs(input_root: Path) -> dict[tuple[str, int], dict]:
    found: dict[tuple[str, int], dict] = {}
    for folder_name, variant in (('b3_output', 'full_bstar'), ('b2_output', 'no_masking')):
        for env_path in sorted(input_root.rglob(f'{folder_name}/environment.json')):
            env = json.loads(env_path.read_text(encoding='utf-8'))
            if variant == 'full_bstar':
                if env.get('step') != 'B3' or env.get('mask_level') != 'P10S12':
                    continue
            else:
                if env.get('step') != 'B2':
                    continue
            seed = int(env['seed'])
            if seed not in SEEDS:
                continue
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

    expected = {(v, s) for v in REF_VARIANTS for s in SEEDS}
    if set(found) != expected:
        raise RuntimeError(f'Expected 6 ref inputs {sorted(expected)}, found {sorted(found)}')
    return found


def main() -> None:
    t_start = time.time()
    is_kaggle = Path('/kaggle/working').exists()
    input_root = Path(os.environ.get('LOCO_REF_INPUT_ROOT', '/kaggle/input' if is_kaggle else '.'))
    work_dir = Path('/kaggle/working') if is_kaggle else Path('loco_ref_work')
    out_dir = work_dir / 'loco_ref_output'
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

    ref_inputs = discover_ref_inputs(input_root)
    q_dir, _areas, area_series = build_q_input_dir(lamah_dir, work_dir, basins, normalize_q=True)

    yaml_rt = YAML(typ='safe')
    reports = []
    preflight_report = None
    try:
        for variant in REF_VARIANTS:
            for seed in SEEDS:
                info = ref_inputs[(variant, seed)]
                src_run = info['run_dir']
                work_run = work_dir / f'ref_run_{variant}_seed{seed}'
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
                    'device': 'cuda:0',
                    'num_workers': 2,
                    'verbose': 0,
                    'data_on_gpu': True,
                })
                cfg_path = work_run / 'config.yml'
                YAML().dump(cfg_dict, cfg_path)
                cfg_seed = Config(cfg_path)

                if preflight_report is None:
                    preflight_report = check_loco_preflight(cfg_seed, variant, expected_params=84865)

                tester = get_tester(cfg=cfg_seed, run_dir=work_run, period='test', init_model=True)
                skipped = []
                for b in tester.basins:
                    try:
                        tester.cached_datasets[b] = tester._get_dataset(b)
                    except NoEvaluationDataError:
                        skipped.append(b)
                if skipped:
                    raise RuntimeError(f'{variant} seed {seed}: skipped basins: {skipped}')

                rep = run_test_scenarios_and_export(
                    tester=tester,
                    run_dir=work_run,
                    lamah_dir=lamah_dir,
                    basins=basins,
                    area_series=area_series,
                    out_contracts_dir=contracts_dir,
                    tag=f'LOCO_{variant}',
                    seed=seed,
                    library_commit=NH_COMMIT,
                    extra_meta={
                        'variant': variant,
                        'source_notebook': info['env'].get('notebook'),
                        'source_env_sha256': sha256_file(info['env_path']),
                    },
                )
                reports.append(rep)
                print(
                    f'Done {variant} seed {seed}: S0 diff={rep["s0_raw_max_abs_diff_vs_saved"]:.2e}, '
                    f'NSE(S0/S2/S4)={rep["scenarios"]["S0"]["median_NSE"]:.4f}/'
                    f'{rep["scenarios"]["S2"]["median_NSE"]:.4f}/'
                    f'{rep["scenarios"]["S4"]["median_NSE"]:.4f} ({rep["elapsed_seconds"]}s)',
                    flush=True,
                )
                del tester
                shutil.rmtree(work_run, ignore_errors=True)
                gc.collect()
                torch.cuda.empty_cache()

        summary_payload = {
            'complete': True,
            'ref_variants': list(REF_VARIANTS),
            'seeds': list(SEEDS),
            'total_contracts': sum(len(r['contracts']) for r in reports),
            'max_s0_replay_diff': max(r['s0_raw_max_abs_diff_vs_saved'] for r in reports),
            'runs': reports,
        }
        (out_dir / 'loco_ref_scenarios_summary.json').write_text(
            json.dumps(summary_payload, indent=2), encoding='utf-8'
        )
        env_payload = {
            'notebook': '19_LOCO_Ref_Scenarios',
            'step': 'LOCO_ref_scenarios',
            'library_commit': NH_COMMIT,
            'python': platform.python_version(),
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
            'preflight': preflight_report,
            'total_contracts': summary_payload['total_contracts'],
            'max_s0_replay_diff': summary_payload['max_s0_replay_diff'],
            'runtime_minutes': round((time.time() - t_start) / 60.0, 3),
        }
        (out_dir / 'environment.json').write_text(json.dumps(env_payload, indent=2), encoding='utf-8')
    finally:
        if q_dir.exists():
            shutil.rmtree(q_dir)

    files = sorted(p for p in out_dir.rglob('*') if p.is_file() and p.name != 'manifest.csv')
    manifest = pd.DataFrame([
        {'file': p.relative_to(work_dir).as_posix(), 'bytes': p.stat().st_size, 'sha256': sha256_file(p)}
        for p in files
    ])
    manifest.to_csv(out_dir / 'manifest.csv', index=False)
    print(f'Completed 19_LOCO_Ref_Scenarios ({len(files)} files) cleanly in {(time.time() - t_start)/60.0:.2f} min')


if __name__ == '__main__':
    main()
