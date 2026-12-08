"""Inference-only 5-source ablation and exact S0 full replay on fixed B3 P10S12 checkpoints."""

from __future__ import annotations

import gc
import hashlib
import importlib
import importlib.metadata as md
import inspect
import json
import math
import os
import pickle
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

NH_REPO = 'https://github.com/Ticasslo/neuralhydrology.git'
NH_COMMIT = '2ccaa147a6ec87d0f56fa3e2f11b1bf38079253f'
SOURCES = ('era5l', 'eobs', 'mswep', 'gleam', 'q')
SEEDS = (111, 222, 333)
MODES = ('full_replay',) + tuple(f'without_{s}' for s in SOURCES)
METRIC_NAMES = (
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

INSERT = '''        # Source ablation: fixed mask after loader augmentation, before embedding.
        experiment = self.cfg.experiment_name
        if experiment.startswith('ABL_without_'):
            source = experiment.split('_')[2]
            if source not in ('era5l', 'eobs', 'mswep', 'gleam', 'q'):
                raise ValueError('Unknown ablation source: ' + source)
            groups = self.cfg.hindcast_inputs
            index = ('era5l', 'eobs', 'mswep', 'gleam', 'q').index(source)
            if list(map(len, groups)) != [21, 7, 1, 2, 2]:
                raise ValueError('Ablation requires the verified five B3 source groups')
            hidden = dict(data['x_d_hindcast'])
            for name in groups[index]:
                hidden[name] = torch.full_like(hidden[name], torch.nan)
            data = dict(data, x_d_hindcast=hidden)
'''


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as fp:
        for block in iter(lambda: fp.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def inside(root: Path, relative: str) -> Path:
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f'Path escapes input root: {relative}')
    return path


def ablation_source(experiment_name: str) -> str | None:
    if experiment_name.startswith('ABL_full_'):
        return 'full'
    if experiment_name.startswith('ABL_without_'):
        src = experiment_name.split('_')[2]
        if src in SOURCES:
            return src
    return None


def compute_pair_metrics(obs, sim, persistence=None, mask=None) -> dict:
    """Compute hydrological and CS/AI regression metrics in float64 on a fixed mask."""
    arrays = [np.asarray(x, dtype=np.float64) for x in (obs, sim)]
    if persistence is not None:
        arrays.append(np.asarray(persistence, dtype=np.float64))
    if any(x.ndim != 1 or x.shape != arrays[0].shape for x in arrays):
        raise ValueError('Series must be 1D with identical shapes')
    if any(np.isinf(x).any() for x in arrays):
        raise ValueError('Infinite values found in metric series')

    if mask is None:
        mask = np.logical_and.reduce([np.isfinite(x) for x in arrays])
    else:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != arrays[0].shape:
            raise ValueError('Mask shape mismatch')
        if any(not np.isfinite(x[mask]).all() for x in arrays):
            raise ValueError('Mask includes non-finite values')

    n = int(mask.sum())
    result = {k: np.nan for k in METRIC_NAMES}
    result['n'] = n
    result['n_q98'] = 0
    if n == 0:
        return result

    o = arrays[0][mask]
    s = arrays[1][mask]
    obs_constant = bool(np.all(o == o[0]))
    sim_constant = bool(np.all(s == s[0]))

    with np.errstate(over='raise', invalid='raise', divide='raise'):
        mo = float(o[0]) if obs_constant else float(o.mean())
        ms = float(s[0]) if sim_constant else float(s.mean())
        co = o - mo
        cs = s - ms
        vo = 0.0 if obs_constant else float(np.sum(co ** 2))
        vs = 0.0 if sim_constant else float(np.sum(cs ** 2))
        sse = float(np.sum((s - o) ** 2))
        mse = sse / n
        rmse = math.sqrt(mse)
        result['MSE'] = mse
        result['RMSE'] = rmse

        if vo > 0.0:
            nse = 1.0 - sse / vo
            sigma_o = math.sqrt(vo / n)
            nrmse_sigma = rmse / sigma_o
            if abs(nrmse_sigma ** 2 - (1.0 - nse)) > 1e-12:
                raise FloatingPointError('Identity NRMSE_sigma^2 == 1 - NSE violated')
            result['NSE'] = nse
            result['NRMSE_sigma'] = nrmse_sigma
            result['alpha'] = math.sqrt(vs / vo)

        if mo != 0.0:
            result['beta'] = ms / mo
            result['NRMSE_mean'] = rmse / abs(mo)

        if n >= 2 and vo > 0.0 and vs > 0.0:
            r = float(np.dot(co / math.sqrt(vo), cs / math.sqrt(vs)))
            result['r'] = float(np.clip(r, -1.0, 1.0))

        if all(np.isfinite(result[k]) for k in ('r', 'alpha', 'beta')):
            result['KGE'] = 1.0 - math.sqrt(
                (result['r'] - 1.0) ** 2 + (result['alpha'] - 1.0) ** 2 + (result['beta'] - 1.0) ** 2
            )

        norm_o = float(np.linalg.norm(o))
        norm_s = float(np.linalg.norm(s))
        if norm_o > 0.0 and norm_s > 0.0:
            cos_sim = float(np.dot(o / norm_o, s / norm_s))
            result['Cosine_similarity'] = float(np.clip(cos_sim, -1.0, 1.0))

        if persistence is not None:
            p = arrays[2][mask]
            sp = float(np.sum((p - o) ** 2))
            if sp > 0.0:
                result['PNSE'] = 1.0 - sse / sp

        q98_thresh = float(np.quantile(o, 0.98))
        tail = o >= q98_thresh
        n_tail = int(tail.sum())
        result['n_q98'] = n_tail
        if n_tail > 0:
            ot = o[tail]
            st = s[tail]
            err_tail = st - ot
            result['q98_RMSE'] = float(math.sqrt(np.mean(err_tail ** 2)))
            result['q98_signed_bias'] = float(np.mean(err_tail))
            mean_ot = float(np.mean(ot))
            if mean_ot != 0.0:
                result['q98_rel_bias'] = float((np.mean(st) - mean_ot) / abs(mean_ot))

    return result


def install_ablation() -> dict:
    module = importlib.import_module('neuralhydrology.modelzoo.sequential_forecast_lstm')
    path = Path(inspect.getfile(module))
    original = path.read_text(encoding='utf-8')
    anchor = '        x_h = self.hindcast_embedding_net(data)'
    if 'Source ablation: fixed mask' in original:
        return {
            'file': path.name,
            'already_patched': True,
            'patched_sha256': hashlib.sha256(original.encode()).hexdigest(),
        }
    if original.count(anchor) != 1:
        raise RuntimeError('Unexpected anchor count in sequential_forecast_lstm.py')
    modified = original.replace(anchor, INSERT + anchor)
    compile(modified, str(path), 'exec')
    old_class = module.SequentialForecastLSTM
    original_forward = old_class.forward
    path.write_text(modified, encoding='utf-8')
    exec(compile(modified, str(path), 'exec'), module.__dict__)
    old_class.forward = module.SequentialForecastLSTM.forward
    old_class._ablation_original_forward = original_forward
    module.SequentialForecastLSTM = old_class
    return {
        'file': path.name,
        'already_patched': False,
        'original_sha256': hashlib.sha256(original.encode()).hexdigest(),
        'patched_sha256': hashlib.sha256(modified.encode()).hexdigest(),
    }


def check_ablation_preflight(cfg) -> list[dict]:
    import copy
    import torch
    from neuralhydrology.modelzoo import get_model

    if not torch.cuda.is_available():
        raise RuntimeError('GPU required for ablation preflight')
    cfg = copy.deepcopy(cfg)
    cfg.update_config({'device': 'cuda:0', 'experiment_name': 'ABL_full_preflight'})
    model = get_model(cfg).cuda().eval()
    groups = cfg.hindcast_inputs
    if list(map(len, groups)) != [21, 7, 1, 2, 2]:
        raise ValueError('Unexpected hindcast group counts')
    batch = {
        'x_d_hindcast': {n: torch.randn(2, 364, 1, device='cuda') for g in groups for n in g},
        'x_d_forecast': {n: torch.randn(2, 1, 1, device='cuda') for g in cfg.forecast_inputs for n in g},
        'x_s': torch.randn(2, len(cfg.static_attributes), device='cuda'),
    }
    reference = model._ablation_original_forward(batch)['y_hat']
    torch.testing.assert_close(reference, model(batch)['y_hat'], rtol=0, atol=0)
    embedding = model.hindcast_embedding_net
    rows = []
    for index, source in enumerate(SOURCES):
        cfg.update_config({'experiment_name': f'ABL_without_{source}_preflight'})
        captured = []
        hook = model.hindcast_embedding_net.register_forward_pre_hook(lambda _m, args: captured.append(args[0]))
        out = model(batch)['y_hat']
        hook.remove()
        if not torch.isfinite(out).all():
            raise FloatingPointError(f'Non-finite output during {source} preflight')
        seen = captured[-1]
        for j, grp in enumerate(groups):
            for name in grp:
                if j == index:
                    assert seen['x_d_hindcast'][name].isnan().all()
                else:
                    torch.testing.assert_close(seen['x_d_hindcast'][name], batch['x_d_hindcast'][name], rtol=0, atol=0)
        changed = dict(batch, x_d_hindcast=dict(batch['x_d_hindcast']))
        for name in groups[index]:
            changed['x_d_hindcast'][name] = torch.full_like(changed['x_d_hindcast'][name], 9876.0)
        torch.testing.assert_close(out, model(changed)['y_hat'], rtol=0, atol=0)
        rows.append({'source': source, 'preflight_ok': True})
    empty = {n: torch.full_like(v, torch.nan) for n, v in batch['x_d_hindcast'].items()}
    assert torch.count_nonzero(embedding._masked_mean_embedding(empty)) == 0
    del model
    torch.cuda.empty_cache()
    return rows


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


def find_unique_dir(root: Path, name: str) -> Path:
    hits = sorted(p for p in root.rglob(name) if p.is_dir())
    if len(hits) != 1:
        raise FileNotFoundError(f'Expected 1 directory {name} under {root}, found {len(hits)}: {hits}')
    return hits[0]


def build_q_mmd_dir(lamah_dir: Path, work_dir: Path, basins: list[str]) -> tuple[Path, np.ndarray, pd.Series]:
    """Construct temporary LamaH_q_mmd_input identical to 08_B3 Part 3."""
    from neuralhydrology.datasetzoo.lamah import _normalize_discharge, load_lamah_attributes, load_lamah_discharge

    q_dir = work_dir / 'LamaH_q_mmd_input'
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
    q_src = {'qmean_mmd': 'qmean', 'qmax_mmd': 'qmax'}
    for basin in basins:
        forcing = pd.read_csv(lamah_dir / sub_a / ts_daily / f'ID_{basin}.csv', sep=';', dtype=str, keep_default_na=False)
        keys = pd.to_datetime(forcing[date_cols].astype(int).rename(columns={'YYYY': 'year', 'MM': 'month', 'DD': 'day'}))
        for col, src in q_src.items():
            raw_q = load_lamah_discharge(
                lamah_dir, basin, temporal_resolution='1D', normalize_discharge=False, target_name=src
            )[src]
            norm_q = _normalize_discharge(ser=raw_q, area=area_series.loc[basin], temporal_resolution='1D')
            forcing[col] = keys.map(norm_q).map(lambda v: '' if pd.isna(v) else format(v, '.17g'))
        forcing.to_csv(q_dir / sub_a / ts_daily / f'ID_{basin}.csv', sep=';', index=False)
    return q_dir, areas, area_series


def load_canonical_obs_and_pers(
    lamah_dir: Path, basins: list[str], test_dates: pd.DatetimeIndex, area_series: pd.Series
) -> tuple[np.ndarray, np.ndarray]:
    """Load float64 observed qmax and lag-1 persistence directly from LamaH D_gauges."""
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
    """Extract aligned (T, N) float64 native_obs, raw_sim, and clipped_sim matrices."""
    key_map = {str(int(str(k).strip())): k for k in results}
    if len(key_map) != len(results) or set(key_map) != set(basins):
        raise ValueError('Basin key mismatch in tester results')
    native = np.full((len(test_dates), len(basins)), np.nan, dtype=np.float64)
    raw = np.full((len(test_dates), len(basins)), np.nan, dtype=np.float64)
    for j, b in enumerate(basins):
        xr_ = results[key_map[b]]['1D']['xr']
        if (not np.array_equal(xr_['time_step'].values, [0])
                or not pd.DatetimeIndex(xr_['date'].values).as_unit('ns').equals(test_dates)):
            raise ValueError(f'Axis mismatch for basin {b}')
        native[:, j] = xr_['qmax_obs'].transpose('date', 'time_step').values[:, 0]
        raw[:, j] = xr_['qmax_sim'].transpose('date', 'time_step').values[:, 0]
    sim = np.maximum(raw, 0.0) if clip_to_zero else raw.copy()
    return native, raw, sim


def main() -> None:
    t_start = time.time()
    is_kaggle = Path('/kaggle/working').exists()
    input_root = Path(os.environ.get('ABL_INFER_INPUT_ROOT', '/kaggle/input' if is_kaggle else '.'))
    work_dir = Path('/kaggle/working') if is_kaggle else Path('abl_infer_work')
    out_dir = work_dir / 'abl_infer_output'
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

    patch_meta = install_ablation()

    lamah_dir = find_unique_dir(input_root, 'LamaH_extended')
    exp_dir = find_unique_dir(input_root, 'Experiments')
    basins_canonical = [str(int(x)) for x in (exp_dir / 'basins_filtered.txt').read_text().split()]
    if len(basins_canonical) != 451 or len(set(basins_canonical)) != 451:
        raise RuntimeError('Expected 451 unique basins in basins_filtered.txt')

    b3_inputs = {}
    for env_path in sorted(input_root.rglob('b3_output/environment.json')):
        env = json.loads(env_path.read_text(encoding='utf-8'))
        if env.get('step') == 'B3' and env.get('mask_level') == 'P10S12' and env.get('seed') in SEEDS:
            seed = int(env['seed'])
            if seed in b3_inputs:
                raise RuntimeError(f'Duplicate B3 P10S12 input for seed {seed}')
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
            b3_inputs[seed] = {'env_path': env_path, 'env': env, 'root': root, 'run_dir': run_dir}

    if sorted(b3_inputs) != list(SEEDS):
        raise RuntimeError(f'Expected B3 P10S12 inputs for seeds {SEEDS}, found {sorted(b3_inputs)}')

    q_dir, area_vec, area_series = build_q_mmd_dir(lamah_dir, work_dir, basins_canonical)

    yaml_rt = YAML(typ='safe')
    cfg0_raw = yaml_rt.load((b3_inputs[111]['run_dir'] / 'config.yml').read_text(encoding='utf-8-sig'))
    test_dates = pd.date_range(
        pd.to_datetime(str(cfg0_raw['test_start_date']), dayfirst=True),
        pd.to_datetime(str(cfg0_raw['test_end_date']), dayfirst=True),
    ).as_unit('ns')
    obs_canonical, pers_canonical = load_canonical_obs_and_pers(lamah_dir, basins_canonical, test_dates, area_series)

    replay_report = {'seeds': {}, 'all_seeds_exact_replay': False, 'overall_max_abs_diff': 0.0}
    per_basin_rows = []
    paired_rows = []
    preflight_rows = None

    try:
        for seed in SEEDS:
            info = b3_inputs[seed]
            src_run = info['run_dir']
            work_run = work_dir / f'replay_seed{seed}'
            if work_run.exists():
                shutil.rmtree(work_run)
            (work_run / 'train_data').mkdir(parents=True, exist_ok=True)
            (work_run / 'img_log').mkdir(parents=True, exist_ok=True)

            shutil.copy2(src_run / 'best_model.pt', work_run / 'best_model.pt')
            shutil.copy2(src_run / 'train_data' / 'train_data_scaler.yml', work_run / 'train_data' / 'train_data_scaler.yml')

            with (src_run / 'test' / 'best_model' / 'test_results.p').open('rb') as fp:
                saved_results = pickle.load(fp)
            saved_basins = sorted({str(int(str(k).strip())) for k in saved_results}, key=lambda x: basins_canonical.index(x))
            if saved_basins != basins_canonical:
                raise RuntimeError(f'Seed {seed}: saved test_results basin set mismatch')

            basin_file = work_run / 'test_basins.txt'
            basin_file.write_text('\n'.join(basins_canonical) + '\n', encoding='utf-8')

            cfg_dict = yaml_rt.load((src_run / 'config.yml').read_text(encoding='utf-8-sig'))
            clip_list = cfg_dict.get('clip_targets_to_zero', []) or []
            clip_to_zero = 'qmax' in ([clip_list] if isinstance(clip_list, str) else clip_list)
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
            cfg_out_path = work_run / 'config.yml'
            YAML().dump(cfg_dict, cfg_out_path)
            cfg_seed = Config(cfg_out_path)
            if str(cfg_seed.data_dir) != str(q_dir):
                raise RuntimeError(f'Seed {seed}: data_dir update mismatch')

            if preflight_rows is None:
                preflight_rows = check_ablation_preflight(cfg_seed)

            saved_native, saved_raw, saved_sim = extract_results_matrices(saved_results, basins_canonical, test_dates, clip_to_zero)

            tester = get_tester(cfg=cfg_seed, run_dir=work_run, period='test', init_model=True)
            skipped = []
            for b in tester.basins:
                try:
                    tester.cached_datasets[b] = tester._get_dataset(b)
                except NoEvaluationDataError:
                    skipped.append(b)
            if skipped:
                raise RuntimeError(f'Seed {seed}: skipped basins in inference: {skipped}')

            mode_raw = {}
            mode_sim = {}
            for mode in MODES:
                exp_name = f'ABL_full_seed{seed}' if mode == 'full_replay' else f'ABL_{mode}_seed{seed}'
                expected_src = 'full' if mode == 'full_replay' else mode.split('_', 1)[1]
                tester.cfg.update_config({'experiment_name': exp_name})
                tester.model.cfg.update_config({'experiment_name': exp_name})
                tester.cfg._cfg['experiment_name'] = exp_name
                tester.model.cfg._cfg['experiment_name'] = exp_name
                if ablation_source(tester.model.cfg.experiment_name) != expected_src:
                    raise RuntimeError(f'Experiment name mismatch before evaluate: {tester.model.cfg.experiment_name}')

                res = tester.evaluate(epoch='best', save_results=False, metrics=cfg_seed.metrics)
                native_m, raw_m, sim_m = extract_results_matrices(res, basins_canonical, test_dates, clip_to_zero)
                if not np.allclose(native_m, obs_canonical, rtol=1e-5, atol=1e-5, equal_nan=True):
                    raise RuntimeError(f'Seed {seed} {mode}: native obs diverged from LamaH canonical qmax')

                if mode == 'full_replay':
                    obs_diff = float(np.nanmax(np.abs(native_m - saved_native)))
                    raw_diff = float(np.nanmax(np.abs(raw_m - saved_raw)))
                    sim_diff = float(np.nanmax(np.abs(sim_m - saved_sim)))
                    max_diff = max(obs_diff, raw_diff, sim_diff)
                    if max_diff > 1e-6 or not np.array_equal(np.isfinite(raw_m), np.isfinite(saved_raw)):
                        raise RuntimeError(f'Seed {seed} S0 replay mismatch: max_diff={max_diff}')
                    replay_report['seeds'][str(seed)] = {
                        'obs_max_abs_diff': obs_diff,
                        'raw_max_abs_diff': raw_diff,
                        'sim_max_abs_diff': sim_diff,
                        'max_abs_diff': max_diff,
                        'exact_replay': True,
                    }
                    replay_report['overall_max_abs_diff'] = max(replay_report['overall_max_abs_diff'], max_diff)
                else:
                    delta_vs_full = float(np.nanmax(np.abs(sim_m - mode_sim['full_replay'])))
                    if delta_vs_full <= 1e-5:
                        raise RuntimeError(f'Seed {seed} {mode}: masked pass identical to full_replay!')

                mode_raw[mode] = raw_m
                mode_sim[mode] = sim_m

                npz_path = contracts_dir / f'ABL_infer_{mode}_seed{seed}_test_S0_lead1.npz'
                dates_d = test_dates.to_numpy().astype('datetime64[D]')
                np.savez_compressed(
                    npz_path,
                    dates=dates_d,
                    basin_ids=np.array(basins_canonical),
                    area_gov_km2=area_vec,
                    obs_mm_day=obs_canonical,
                    persistence_mm_day=pers_canonical,
                    sim_raw_mm_day=raw_m,
                    sim_mm_day=sim_m,
                    metadata_json=json.dumps({
                        'mode': mode,
                        'seed': seed,
                        'period': 'test',
                        'scenario': 'S0',
                        'lead': 1,
                        'library_commit': NH_COMMIT,
                        'clip_to_zero': clip_to_zero,
                    }),
                )

            # Evaluate all 6 modes per basin on the strict common finite mask for this seed.
            common_mask = np.isfinite(obs_canonical) & np.isfinite(pers_canonical)
            for mode in MODES:
                common_mask &= np.isfinite(mode_sim[mode])

            seed_basin_metrics = {mode: [] for mode in MODES}
            for j, basin in enumerate(basins_canonical):
                m_j = common_mask[:, j]
                for mode in MODES:
                    met = compute_pair_metrics(
                        obs_canonical[:, j], mode_sim[mode][:, j], pers_canonical[:, j], mask=m_j
                    )
                    seed_basin_metrics[mode].append(met)
                    per_basin_rows.append({'seed': seed, 'mode': mode, 'basin': basin, **met})

            full_df = pd.DataFrame(seed_basin_metrics['full_replay'])
            for mode in MODES:
                if mode == 'full_replay':
                    continue
                abl_df = pd.DataFrame(seed_basin_metrics[mode])
                delta_nse = (abl_df['NSE'] - full_df['NSE']).to_numpy(dtype=np.float64)
                delta_kge = (abl_df['KGE'] - full_df['KGE']).to_numpy(dtype=np.float64)
                delta_rmse = (abl_df['RMSE'] - full_df['RMSE']).to_numpy(dtype=np.float64)
                delta_nrmse = (abl_df['NRMSE_sigma'] - full_df['NRMSE_sigma']).to_numpy(dtype=np.float64)
                delta_cos = (abl_df['Cosine_similarity'] - full_df['Cosine_similarity']).to_numpy(dtype=np.float64)
                delta_q98_bias = (abl_df['q98_signed_bias'] - full_df['q98_signed_bias']).to_numpy(dtype=np.float64)

                valid_nse = delta_nse[np.isfinite(delta_nse)]
                p_val = np.nan
                if valid_nse.size > 0 and np.any(valid_nse != 0.0):
                    p_val = float(wilcoxon(valid_nse, alternative='two-sided', zero_method='wilcox').pvalue)

                paired_rows.append({
                    'seed': seed,
                    'mode': mode,
                    'n_basins_valid_nse': int(valid_nse.size),
                    'delta_NSE_median': float(np.nanmedian(delta_nse)),
                    'delta_NSE_mean': float(np.nanmean(delta_nse)),
                    'delta_KGE_median': float(np.nanmedian(delta_kge)),
                    'delta_RMSE_median': float(np.nanmedian(delta_rmse)),
                    'delta_NRMSE_sigma_median': float(np.nanmedian(delta_nrmse)),
                    'delta_Cosine_median': float(np.nanmedian(delta_cos)),
                    'delta_q98_signed_bias_median': float(np.nanmedian(delta_q98_bias)),
                    'pct_basins_nse_degraded': float(np.mean(valid_nse < 0.0) * 100.0) if valid_nse.size else np.nan,
                    'wilcoxon_p_delta_nse': p_val,
                })

            del tester, saved_results, mode_raw, mode_sim
            gc.collect()
            torch.cuda.empty_cache()

        replay_report['all_seeds_exact_replay'] = (
            sorted(replay_report['seeds']) == [str(s) for s in SEEDS]
            and all(v['exact_replay'] for v in replay_report['seeds'].values())
        )
        (out_dir / 'replay_verification.json').write_text(json.dumps(replay_report, indent=2), encoding='utf-8')

        per_basin_df = pd.DataFrame(per_basin_rows)
        per_basin_df.to_csv(out_dir / 'inference_ablation_per_basin.csv', index=False)

        seed_summary_rows = []
        for (mode, seed), grp in per_basin_df.groupby(['mode', 'seed'], sort=False):
            row = {'mode': mode, 'seed': int(seed), 'n_basins': len(grp)}
            row['basins_nse_gt_0_5'] = int((grp['NSE'] > 0.5).sum())
            for col in METRIC_NAMES:
                row[f'{col}_median'] = float(grp[col].median())
                row[f'{col}_mean'] = float(grp[col].mean())
            seed_summary_rows.append(row)
        seed_df = pd.DataFrame(seed_summary_rows)
        seed_df.to_csv(out_dir / 'inference_ablation_seed_summary.csv', index=False)

        family_rows = []
        for mode in MODES:
            sub = seed_df[seed_df['mode'] == mode]
            row = {'mode': mode, 'n_seeds': len(sub)}
            row['basins_nse_gt_0_5_mean'] = float(sub['basins_nse_gt_0_5'].mean())
            row['basins_nse_gt_0_5_sd'] = float(sub['basins_nse_gt_0_5'].std(ddof=1))
            for col in METRIC_NAMES:
                mcol = f'{col}_median'
                row[f'{col}_median_mean3'] = float(sub[mcol].mean())
                row[f'{col}_median_sd3'] = float(sub[mcol].std(ddof=1))
            family_rows.append(row)
        pd.DataFrame(family_rows).to_csv(out_dir / 'inference_ablation_family_summary.csv', index=False)

        paired_df = pd.DataFrame(paired_rows)
        paired_df.to_csv(out_dir / 'inference_ablation_paired_deltas.csv', index=False)

        env_payload = {
            'notebook': '18_ABL_InferenceOnly',
            'step': 'B3_source_ablation_inference_only',
            'library_commit': NH_COMMIT,
            'python': platform.python_version(),
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
            'patch': patch_meta,
            'preflight': preflight_rows,
            'replay_exact_ok': replay_report['all_seeds_exact_replay'],
            'overall_max_abs_diff': replay_report['overall_max_abs_diff'],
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
    print('Completed 18_ABL_InferenceOnly cleanly in', round((time.time() - t_start) / 60.0, 2), 'minutes')


if __name__ == '__main__':
    main()
