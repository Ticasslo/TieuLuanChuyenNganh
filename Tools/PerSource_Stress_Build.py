"""Build 11 Kaggle scripts (8 Track-1 inference + 3 Track-2 2-source retrain) for 20_PerSource_Stress.

Generates self-contained scripts directly under:
  Workspace/05_Training/20_PerSource_Stress/<script_name>.py
never modifying NeuralHydrology/ or any existing 18/19 artifacts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PerSource_Stress import (
    ONLY_EOBS_Q_SCENARIOS,
    P05S05_SCENARIOS,
    STRESS_SCENARIOS,
)

ROOT = Path(__file__).resolve().parents[1]
STRESS_DIR = ROOT / 'Workspace' / '05_Training' / '20_PerSource_Stress'
REF_META_PATH = ROOT / '.cache' / 'archive_local_states' / '19_Component_Ablation' / '19_LOCO_Ref_Scenarios' / 'kernel-metadata.json'
NH_COMMIT = '2ccaa147a6ec87d0f56fa3e2f11b1bf38079253f'
DOCKER_IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435'

BSTAR_COMPOUND_AND_S0 = (
    'S0',
    'drop_ERA5L_GLEAM',
    'drop_EOBS_Q',
    'drop_ERA5L_EOBS',
    'drop_SAT',
    'drop_ALL_MET',
)

STATIC_ATTRIBUTES_33 = [
    'area_calc', 'elev_mean', 'elev_med', 'elev_std', 'elev_ran',
    'slope_mean', 'mvert_dist', 'mvert_ang', 'elon_ratio', 'strm_dens',
    'p_mean', 'et0_mean', 'eta_mean', 'arid_1', 'arid_2',
    'p_season', 'frac_snow', 'hi_prec_fr', 'hi_prec_du', 'lo_prec_fr',
    'lo_prec_du', 'lc_dom', 'agr_fra', 'bare_fra', 'forest_fra',
    'lake_fra', 'urban_fra', 'lai_max', 'lai_diff', 'ndvi_max',
    'ndvi_min', 'gvf_max', 'gvf_diff',
]

EOBS_COLS_7 = ['EOBS_tg', 'EOBS_tn', 'EOBS_tx', 'EOBS_rr', 'EOBS_pp', 'EOBS_fg', 'EOBS_qq']
ECMWF_FORECAST_5 = [['ECMWF_t2m', 'ECMWF_d2m', 'ECMWF_ssrd', 'ECMWF_tp', 'ECMWF_e']]

KERNEL_SPECS = [
    {
        'name': '20_STRESS_Ref_Bstar_B2',
        'kind': 'ref',
        'priority': 1,
        'expected_contracts': 48,
        'targets': [
            {'variant': 'full_bstar', 'seeds': [111, 222, 333], 'scenarios': list(BSTAR_COMPOUND_AND_S0)},
            {'variant': 'no_masking', 'seeds': [111, 222, 333], 'scenarios': list(STRESS_SCENARIOS)},
        ],
    },
    {
        'name': '20_STRESS_Ref_P05S05',
        'kind': 'ref_p05s05',
        'priority': 1,
        'expected_contracts': 48,
        'targets': [
            {'variant': 'b3_p05s05', 'seeds': [111, 222, 333], 'scenarios': list(P05S05_SCENARIOS)},
        ],
    },
    {
        'name': '20_STRESS_QFeature_Seed111',
        'kind': 'loco',
        'priority': 1,
        'expected_contracts': 20,
        'targets': [
            {'variant': 'no_qmax', 'seed': 111, 'scenarios': list(STRESS_SCENARIOS)},
            {'variant': 'no_unit_conv', 'seed': 111, 'scenarios': list(STRESS_SCENARIOS)},
        ],
    },
    {
        'name': '20_STRESS_QFeature_Seed222',
        'kind': 'loco',
        'priority': 1,
        'expected_contracts': 20,
        'targets': [
            {'variant': 'no_qmax', 'seed': 222, 'scenarios': list(STRESS_SCENARIOS)},
            {'variant': 'no_unit_conv', 'seed': 222, 'scenarios': list(STRESS_SCENARIOS)},
        ],
    },
    {
        'name': '20_STRESS_QFeature_Seed333',
        'kind': 'loco',
        'priority': 1,
        'expected_contracts': 20,
        'targets': [
            {'variant': 'no_qmax', 'seed': 333, 'scenarios': list(STRESS_SCENARIOS)},
            {'variant': 'no_unit_conv', 'seed': 333, 'scenarios': list(STRESS_SCENARIOS)},
        ],
    },
    {
        'name': '20_STRESS_ArchFilter_Seed111',
        'kind': 'loco',
        'priority': 1,
        'expected_contracts': 20,
        'targets': [
            {'variant': 'input_replacing', 'seed': 111, 'scenarios': list(STRESS_SCENARIOS)},
            {'variant': 'old_filter', 'seed': 111, 'scenarios': list(STRESS_SCENARIOS)},
        ],
    },
    {
        'name': '20_STRESS_ArchFilter_Seed222',
        'kind': 'loco',
        'priority': 1,
        'expected_contracts': 20,
        'targets': [
            {'variant': 'input_replacing', 'seed': 222, 'scenarios': list(STRESS_SCENARIOS)},
            {'variant': 'old_filter', 'seed': 222, 'scenarios': list(STRESS_SCENARIOS)},
        ],
    },
    {
        'name': '20_STRESS_ArchFilter_Seed333',
        'kind': 'loco',
        'priority': 1,
        'expected_contracts': 20,
        'targets': [
            {'variant': 'input_replacing', 'seed': 333, 'scenarios': list(STRESS_SCENARIOS)},
            {'variant': 'old_filter', 'seed': 333, 'scenarios': list(STRESS_SCENARIOS)},
        ],
    },
    {
        'name': '20_STRESS_Only_EOBS_Q_Seed111',
        'kind': 'retrain_2src',
        'priority': 2,
        'seed': 111,
        'expected_contracts': 7,
        'targets': [
            {'variant': 'only_eobs_q', 'seed': 111, 'scenarios': list(ONLY_EOBS_Q_SCENARIOS)},
        ],
    },
    {
        'name': '20_STRESS_Only_EOBS_Q_Seed222',
        'kind': 'retrain_2src',
        'priority': 2,
        'seed': 222,
        'expected_contracts': 7,
        'targets': [
            {'variant': 'only_eobs_q', 'seed': 222, 'scenarios': list(ONLY_EOBS_Q_SCENARIOS)},
        ],
    },
    {
        'name': '20_STRESS_Only_EOBS_Q_Seed333',
        'kind': 'retrain_2src',
        'priority': 2,
        'seed': 333,
        'expected_contracts': 7,
        'targets': [
            {'variant': 'only_eobs_q', 'seed': 333, 'scenarios': list(ONLY_EOBS_Q_SCENARIOS)},
        ],
    },
]


def build_only_eobs_q_base_config(seed: int) -> dict:
    """Return exact B* hyperparameter dictionary restricted to 2 hindcast sources (E-OBS + Q)."""
    hindcast_2src = [list(EOBS_COLS_7), ['qmean_mmd', 'qmax_mmd']]
    forecast_5 = [list(g) for g in ECMWF_FORECAST_5]
    return {
        'batch_size': 256,
        'cache_validation_data': True,
        'clip_gradient_norm': 1,
        'clip_targets_to_zero': ['qmax'],
        'dataset': 'lamah_a',
        'dynamic_inputs': hindcast_2src + forecast_5,
        'dynamics_embedding': {'type': 'fc', 'hiddens': [16], 'activation': 'tanh', 'dropout': 0.0},
        'early_stopping_metric': 'NSE',
        'early_stopping_min_delta': 0.005,
        'early_stopping_mode': 'max',
        'early_stopping_patience': 30,
        'epochs': 30,
        'experiment_name': f'STRESS_only_eobs_q_seed{int(seed)}',
        'forcings': 'lamah_a',
        'forecast_input_mode': 'all',
        'forecast_inputs': forecast_5,
        'forecast_overlap': 0,
        'forecast_seq_length': 1,
        'head': 'regression',
        'hidden_size': 128,
        'hindcast_inputs': hindcast_2src,
        'initial_forget_bias': 3,
        'learning_rate': 0.001,
        'log_interval': 5,
        'log_n_figures': 0,
        'log_tensorboard': True,
        'loss': 'NSE',
        'lr_scheduler': {'T_max': 30, 'eta_min': 1e-05, 'type': 'CosineAnnealingLR'},
        'metrics': ['NSE', 'KGE'],
        'model': 'sequential_forecast_lstm',
        'nan_handling_method': 'masked_mean',
        'nan_sequence_probability': 0.12,
        'nan_step_probability': 0.1,
        'num_workers': 2,
        'number_of_basins': 451,
        'optimizer': 'Adam',
        'output_activation': 'linear',
        'output_dropout': 0.3,
        'predict_last_n': 1,
        'save_train_data': False,
        'save_validation_results': True,
        'save_weights_every': 1,
        'seed': int(seed),
        'seq_length': 365,
        'static_attributes': list(STATIC_ATTRIBUTES_33),
        'statics_embedding': {'type': 'fc', 'hiddens': [16], 'activation': 'tanh', 'dropout': 0.0},
        'target_variables': ['qmax'],
        'test_start_date': '01/01/2014',
        'test_end_date': '31/12/2017',
        'timestep_counter': False,
        'train_start_date': '01/01/2003',
        'train_end_date': '31/12/2009',
        'use_basin_id_encoding': False,
        'validate_every': 1,
        'validation_start_date': '01/01/2010',
        'validation_end_date': '31/12/2013',
        'verbose': 0,
    }


def _shared_discovery_helpers_src() -> str:
    return '''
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
'''


def _render_infer_kernel_script(spec: dict, helper_src: str) -> str:
    kernel_name = spec['name']
    kind = spec['kind']
    targets_json = json.dumps(spec['targets'], ensure_ascii=False, indent=2)
    expected_contracts = int(spec['expected_contracts'])

    return f'''"""Inference-only cross-architecture per-source & compound stress test kernel: {kernel_name}."""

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

KERNEL_NAME = {kernel_name!r}
KIND = {kind!r}
EXPECTED_CONTRACTS = {expected_contracts}
NH_REPO = 'https://github.com/Ticasslo/neuralhydrology.git'
NH_COMMIT = {NH_COMMIT!r}
TARGETS = json.loads({targets_json!r})

# <<< HELPER_START >>>
{helper_src}
# <<< HELPER_END >>>

{_shared_discovery_helpers_src().strip()}


def discover_ref_checkpoints(input_root: Path, target_kind: str) -> dict[tuple[str, int], dict]:
    found: dict[tuple[str, int], dict] = {{}}
    if target_kind == 'ref':
        patterns = (('b3_output', 'full_bstar'), ('b2_output', 'no_masking'))
        expected = {{(t['variant'], s) for t in TARGETS for s in t['seeds']}}
    elif target_kind == 'ref_p05s05':
        patterns = (('b3_output', 'b3_p05s05'),)
        expected = {{(t['variant'], s) for t in TARGETS for s in t['seeds']}}
    else:
        raise ValueError(f'Unsupported ref target_kind: {{target_kind!r}}')

    for folder_name, variant in patterns:
        for env_path in sorted(input_root.rglob(f'{{folder_name}}/environment.json')):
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
                raise RuntimeError(f'Duplicate ref input for {{key}}')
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
            found[key] = {{'variant': variant, 'seed': seed, 'env_path': env_path, 'env': env, 'root': root, 'run_dir': run_dir}}
    if not expected.issubset(found):
        raise RuntimeError(f'Missing ref checkpoints: expected {{sorted(expected)}}, found {{sorted(found)}}')
    return found


def discover_loco_checkpoints(input_root: Path) -> dict[tuple[str, int], dict]:
    found: dict[tuple[str, int], dict] = {{}}
    for env_path in sorted(input_root.rglob('b3_output/environment.json')):
        env = json.loads(env_path.read_text(encoding='utf-8'))
        if env.get('step') != 'LOCO_component_ablation':
            continue
        variant = str(env['loco_variant'])
        seed = int(env['seed'])
        key = (variant, seed)
        if key in found:
            raise RuntimeError(f'Duplicate LOCO input for {{key}}')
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
        found[key] = {{'variant': variant, 'seed': seed, 'env_path': env_path, 'env': env, 'root': root, 'run_dir': run_dir}}
    expected = {{(t['variant'], int(t['seed'])) for t in TARGETS}}
    if set(found) != expected:
        raise RuntimeError(f'Expected LOCO checkpoints {{sorted(expected)}}, found {{sorted(found)}}')
    return found


def main() -> None:
    t_start = time.time()
    is_kaggle = Path('/kaggle/working').exists()
    input_root = Path(os.environ.get('STRESS_INPUT_ROOT', '/kaggle/input' if is_kaggle else '.'))
    work_dir = Path('/kaggle/working') if is_kaggle else Path('stress_work')
    out_dir = work_dir / 'stress_output'
    contracts_dir = out_dir / 'contracts'
    contracts_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', f'git+{{NH_REPO}}@{{NH_COMMIT}}'], check=True)
    import torch
    from ruamel.yaml import YAML
    from neuralhydrology.evaluation import get_tester
    from neuralhydrology.utils.config import Config
    from neuralhydrology.utils.errors import NoEvaluationDataError

    direct = json.loads(md.distribution('neuralhydrology').read_text('direct_url.json') or '{{}}')
    if direct.get('vcs_info', {{}}).get('commit_id') != NH_COMMIT:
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
    q_dirs: dict[bool, Path] = {{}}
    area_series = None
    yaml_rt = YAML(typ='safe')
    reports = []
    preflights = {{}}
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
            work_run = work_dir / f'stress_run_{{variant}}_seed{{seed}}'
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
            basin_file.write_text('\\n'.join(basins) + '\\n', encoding='utf-8')

            cfg_dict = yaml_rt.load((src_run / 'config.yml').read_text(encoding='utf-8-sig'))
            cfg_dict.update({{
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
            }})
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
                raise RuntimeError(f'{{variant}} seed {{seed}}: skipped basins: {{skipped}}')

            rep = run_stress_scenarios_and_export(
                tester=tester,
                run_dir=work_run,
                lamah_dir=lamah_dir,
                basins=basins,
                area_series=area_series,
                out_contracts_dir=contracts_dir,
                tag=f'STRESS_{{variant}}',
                seed=seed,
                scenarios=scenarios,
                library_commit=NH_COMMIT,
                extra_meta={{
                    'variant': variant,
                    'source_notebook': info['env'].get('notebook'),
                    'source_env_sha256': sha256_file(info['env_path']),
                }},
                mode='5src',
            )
            reports.append(rep)
            d_eobs = rep['scenarios'].get('drop_EOBS', {{}}).get('median_NSE')
            d_sat = rep['scenarios'].get('drop_SAT', {{}}).get('median_NSE')
            d_allm = rep['scenarios'].get('drop_ALL_MET', {{}}).get('median_NSE')
            print(
                f"Done {{variant}} seed {{seed}}: S0 diff={{rep['s0_raw_max_abs_diff_vs_saved']:.2e}}, "
                f"S0={{rep['scenarios']['S0']['median_NSE']:.4f}} | drop_EOBS={{d_eobs}} | drop_SAT={{d_sat}} | drop_ALL_MET={{d_allm}} ({{rep['elapsed_seconds']}}s)",
                flush=True,
            )
            del tester
            shutil.rmtree(work_run, ignore_errors=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        total_contracts = sum(len(r['contracts']) for r in reports)
        if total_contracts != EXPECTED_CONTRACTS:
            raise RuntimeError(f'Expected {{EXPECTED_CONTRACTS}} contracts, exported {{total_contracts}}')

        summary_payload = {{
            'complete': True,
            'kernel_name': KERNEL_NAME,
            'kind': KIND,
            'expected_contracts': EXPECTED_CONTRACTS,
            'total_contracts': total_contracts,
            'max_s0_replay_diff': max(r['s0_raw_max_abs_diff_vs_saved'] for r in reports),
            'runs': reports,
        }}
        (out_dir / 'stress_summary.json').write_text(json.dumps(summary_payload, indent=2), encoding='utf-8')

        env_payload = {{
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
        }}
        (out_dir / 'environment.json').write_text(json.dumps(env_payload, indent=2), encoding='utf-8')
    finally:
        for qd in q_dirs.values():
            if qd.exists():
                shutil.rmtree(qd, ignore_errors=True)

    files = sorted(p for p in out_dir.rglob('*') if p.is_file() and p.name != 'manifest.csv')
    manifest = pd.DataFrame([
        {{'file': p.relative_to(work_dir).as_posix(), 'bytes': p.stat().st_size, 'sha256': sha256_file(p)}}
        for p in files
    ])
    manifest.to_csv(out_dir / 'manifest.csv', index=False)
    print(f'Completed {{KERNEL_NAME}} ({{len(files)}} files, {{EXPECTED_CONTRACTS}} contracts) cleanly in {{(time.time() - t_start)/60.0:.2f}} min')


if __name__ == '__main__':
    main()
'''


def _render_retrain_2src_kernel_script(spec: dict, helper_src: str) -> str:
    kernel_name = spec['name']
    seed = int(spec['seed'])
    expected_contracts = int(spec['expected_contracts'])
    scenarios = list(spec['targets'][0]['scenarios'])
    cfg_template = build_only_eobs_q_base_config(seed)

    return f'''"""Standalone 30-epoch 2-source (E-OBS + Q) parsimony retrain & stress export: {kernel_name}."""

from __future__ import annotations

import copy
import gc
import importlib.metadata as md
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

KERNEL_NAME = {kernel_name!r}
KIND = 'retrain_2src'
RUN_SEED = {seed}
EXPECTED_CONTRACTS = {expected_contracts}
SCENARIOS = tuple({scenarios!r})
NH_REPO = 'https://github.com/Ticasslo/neuralhydrology.git'
NH_COMMIT = {NH_COMMIT!r}
BASE_CONFIG = json.loads({json.dumps(cfg_template, ensure_ascii=False, indent=2)!r})

# <<< HELPER_START >>>
{helper_src}
# <<< HELPER_END >>>

{_shared_discovery_helpers_src().strip()}


def _same_weights(a: dict, b: dict) -> bool:
    import torch
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def _parse_training_curve(stdout_text: str, run_dir: Path) -> tuple[pd.DataFrame, int | None]:
    line_re = re.compile(r'^(\\d{{4}}-\\d\\d-\\d\\d \\d\\d:\\d\\d:\\d\\d,\\d{{3}}): (.*)$')
    loss_re = re.compile(r'^Epoch (\\d+) average loss: .*?avg_total_loss: ([-\\w.]+)')
    val_re = re.compile(r'^Epoch (\\d+) average validation loss: ([-\\w.]+)')
    metric_re = re.compile(r'\\b(NSE|KGE): ([-\\w.]+)')
    rows: dict[int, dict] = {{}}
    for raw in stdout_text.splitlines():
        m = line_re.match(raw)
        if not m:
            continue
        msg = m.group(2)
        if (mm := loss_re.match(msg)):
            e = int(mm.group(1))
            rows.setdefault(e, {{'epoch': e}})['train_avg_loss'] = float(mm.group(2))
        elif (mm := val_re.match(msg)):
            e = int(mm.group(1))
            rec = rows.setdefault(e, {{'epoch': e}})
            rec['val_avg_loss'] = float(mm.group(2))
            for k, v in metric_re.findall(msg):
                rec[f'val_{{k.lower()}}_log'] = float(v)

    for p in sorted((run_dir / 'validation').glob('model_epoch*/validation_metrics.csv')):
        e = int(p.parent.name[-3:])
        df = pd.read_csv(p, index_col=0)
        rec = rows.setdefault(e, {{'epoch': e}})
        rec['val_nse_median'] = float(df['NSE'].median())
        rec['val_kge_median'] = float(df['KGE'].median())
        rec['val_n_basins'] = int(len(df))

    curve = pd.DataFrame(sorted(rows.values(), key=lambda r: r['epoch']))
    best_ep = int(curve.loc[curve['val_nse_median'].idxmax(), 'epoch']) if 'val_nse_median' in curve else None
    return curve, best_ep


def main() -> None:
    t_start = time.time()
    is_kaggle = Path('/kaggle/working').exists()
    input_root = Path(os.environ.get('STRESS_INPUT_ROOT', '/kaggle/input' if is_kaggle else '.'))
    work_dir = Path('/kaggle/working') if is_kaggle else Path('stress_work')
    out_dir = work_dir / 'stress_output'
    contracts_dir = out_dir / 'contracts'
    contracts_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', f'git+{{NH_REPO}}@{{NH_COMMIT}}'], check=True)
    import torch
    from ruamel.yaml import YAML
    from neuralhydrology.datasetzoo import get_dataset
    from neuralhydrology.evaluation import get_tester
    from neuralhydrology.utils.config import Config
    from neuralhydrology.utils.errors import NoEvaluationDataError

    direct = json.loads(md.distribution('neuralhydrology').read_text('direct_url.json') or '{{}}')
    if direct.get('vcs_info', {{}}).get('commit_id') != NH_COMMIT:
        raise RuntimeError('Installed neuralhydrology commit mismatch')

    lamah_dir = find_unique_dir(input_root, 'LamaH_extended')
    exp_dir = find_unique_dir(input_root, 'Experiments')
    basins = [str(int(x)) for x in (exp_dir / 'basins_filtered.txt').read_text().split()]
    if len(basins) != 451 or len(set(basins)) != 451:
        raise RuntimeError('Expected 451 unique basins in basins_filtered.txt')

    q_dir = None
    runs_dir = work_dir / 'retrain_2src_runs'
    cfg_dir = work_dir / 'retrain_2src_configs'
    count_dir = work_dir / 'retrain_2src_count_tmp'
    if runs_dir.exists():
        shutil.rmtree(runs_dir)
    if count_dir.exists():
        shutil.rmtree(count_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir.mkdir(parents=True, exist_ok=True)

    try:
        q_dir, _areas, area_series = build_q_input_dir(lamah_dir, work_dir, basins, normalize_q=True)
        basin_file = cfg_dir / 'basins_filtered.txt'
        basin_file.write_text('\\n'.join(basins) + '\\n', encoding='utf-8')

        cfg_dict = copy.deepcopy(BASE_CONFIG)
        cfg_dict.update({{
            'data_dir': str(q_dir),
            'run_dir': str(runs_dir),
            'train_basin_file': str(basin_file),
            'validation_basin_file': str(basin_file),
            'test_basin_file': str(basin_file),
            'device': 'cuda:0' if torch.cuda.is_available() else 'cpu',
            'data_on_gpu': bool(torch.cuda.is_available()),
        }})
        cfg_path = cfg_dir / f"{{cfg_dict['experiment_name']}}.yml"
        YAML().dump(cfg_dict, cfg_path)
        cfg_nh = Config(cfg_path)

        # Count training samples on CPU using real BaseDataset and verify 2-source preflight.
        cfg_count = Config(cfg_path)
        cfg_count.train_dir = count_dir
        cfg_count.device = 'cpu'
        ds_train = get_dataset(cfg=cfg_count, is_train=True, period='train', scaler={{}})
        n_train_samples = int(len(ds_train))
        del ds_train
        if count_dir.exists():
            shutil.rmtree(count_dir)
        if n_train_samples <= 1000000:
            raise RuntimeError(f'Unexpected low train sample count for only_eobs_q: {{n_train_samples}}')

        preflight = check_stress_preflight(cfg_nh, 'only_eobs_q', scenarios=SCENARIOS, mode='only_eobs_q')
        print(
            f"Preflight passed: {{cfg_dict['experiment_name']}} | params={{preflight['n_params']}} | "
            f"samples={{n_train_samples}} | hind_emb={{preflight['n_hindcast_embeddings']}}",
            flush=True,
        )

        # 30-epoch training subprocess matching B3 / LOCO protocol.
        stdout_log = out_dir / f"train_{{cfg_dict['experiment_name']}}_stdout.log"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', PYTHONUNBUFFERED='1')
        cmd = [sys.executable, '-m', 'neuralhydrology.nh_run', 'train', '--config-file', str(cfg_path)]
        t_train = time.time()
        with stdout_log.open('w', encoding='utf-8') as fout:
            proc = subprocess.Popen(cmd, stdout=fout, stderr=subprocess.STDOUT, env=env, cwd=str(work_dir))
            n_seen = 0
            keys = ('average loss', 'average validation loss', 'New best model', 'stopped early', 'Error', 'Traceback')
            while True:
                done = proc.poll() is not None
                hrs = (time.time() - t_train) / 3600.0
                lines = [l.rstrip() for l in stdout_log.read_text(errors='replace').splitlines() if any(k in l for k in keys)]
                for l in lines[n_seen:]:
                    print(f'[{{hrs:.2f}}h] {{l}}', flush=True)
                n_seen = len(lines)
                if done:
                    break
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    pass
            if proc.returncode != 0:
                raise RuntimeError(f'Training failed with exit code {{proc.returncode}}')
        train_hours = (time.time() - t_train) / 3600.0

        runs = sorted(runs_dir.glob(f"{{cfg_dict['experiment_name']}}_*"))
        if len(runs) != 1:
            raise RuntimeError(f'Expected 1 run dir, found {{runs}}')
        run_dir = runs[0]
        epoch_files = sorted(run_dir.glob('model_epoch*.pt'))
        if len(epoch_files) != 30:
            raise RuntimeError(f'Expected 30 epoch checkpoints, found {{len(epoch_files)}}')

        best_sd = torch.load(run_dir / 'best_model.pt', map_location='cpu', weights_only=True)
        matched_epochs = [int(p.stem[-3:]) for p in epoch_files if _same_weights(best_sd, torch.load(p, map_location='cpu', weights_only=True))]
        if len(matched_epochs) != 1:
            raise RuntimeError(f'Expected unique best_model.pt match, got {{matched_epochs}}')
        saved_epoch = matched_epochs[0]

        curve, val_best_epoch = _parse_training_curve(stdout_log.read_text(encoding='utf-8', errors='replace'), run_dir)
        curve.to_csv(out_dir / 'learning_curve.csv', index=False)

        # Native best_model test evaluation (produces test_results.p + test_metrics.csv for S0 replay check).
        cfg_saved = Config(run_dir / 'config.yml')
        tester = get_tester(cfg=cfg_saved, run_dir=run_dir, period='test', init_model=True)
        skipped = []
        for b in tester.basins:
            try:
                tester.cached_datasets[b] = tester._get_dataset(b)
            except NoEvaluationDataError:
                skipped.append(b)
        if skipped:
            raise RuntimeError(f'only_eobs_q seed {{RUN_SEED}}: skipped test basins: {{skipped}}')
        tester.evaluate(epoch='best', save_results=True, metrics=cfg_saved.metrics)

        rep = run_stress_scenarios_and_export(
            tester=tester,
            run_dir=run_dir,
            lamah_dir=lamah_dir,
            basins=basins,
            area_series=area_series,
            out_contracts_dir=contracts_dir,
            tag='STRESS_only_eobs_q',
            seed=RUN_SEED,
            scenarios=SCENARIOS,
            library_commit=NH_COMMIT,
            extra_meta={{
                'variant': 'only_eobs_q',
                'n_train_samples': n_train_samples,
                'n_params': preflight['n_params'],
                'best_epoch': saved_epoch,
            'val_best_epoch': val_best_epoch,
            'best_epoch_matches_val_max': bool(saved_epoch == val_best_epoch),
                'train_hours': round(train_hours, 4),
                'source_notebook': KERNEL_NAME,
            }},
            mode='only_eobs_q',
        )
        del tester
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Copy lightweight provenance files into stress_output/train_run so manifest covers everything.
        dst_run = out_dir / 'train_run'
        (dst_run / 'train_data').mkdir(parents=True, exist_ok=True)
        (dst_run / 'test' / 'best_model').mkdir(parents=True, exist_ok=True)
        shutil.copy2(run_dir / 'config.yml', dst_run / 'config.yml')
        shutil.copy2(run_dir / 'best_model.pt', dst_run / 'best_model.pt')
        shutil.copy2(run_dir / 'train_data' / 'train_data_scaler.yml', dst_run / 'train_data' / 'train_data_scaler.yml')
        shutil.copy2(run_dir / 'test' / 'best_model' / 'test_metrics.csv', dst_run / 'test' / 'best_model' / 'test_metrics.csv')
        shutil.copy2(run_dir / 'test' / 'best_model' / 'test_results.p', dst_run / 'test' / 'best_model' / 'test_results.p')

        summary_payload = {{
            'complete': True,
            'kernel_name': KERNEL_NAME,
            'kind': KIND,
            'expected_contracts': EXPECTED_CONTRACTS,
            'total_contracts': len(rep['contracts']),
            'max_s0_replay_diff': rep['s0_raw_max_abs_diff_vs_saved'],
            'runs': [rep],
        }}
        (out_dir / 'stress_summary.json').write_text(json.dumps(summary_payload, indent=2), encoding='utf-8')

        env_payload = {{
            'notebook': KERNEL_NAME,
            'step': 'STRESS_only_eobs_q_retrain',
            'kind': KIND,
            'variant': 'only_eobs_q',
            'seed': RUN_SEED,
            'run_dir': 'stress_output/train_run',
            'best_epoch': saved_epoch,
            'val_best_epoch': val_best_epoch,
            'best_epoch_matches_val_max': bool(saved_epoch == val_best_epoch),
            'val_nse_best': float(curve.loc[curve['epoch'] == saved_epoch, 'val_nse_median'].iloc[0]),
            'train_hours': round(train_hours, 4),
            'n_train_samples': n_train_samples,
            'n_params': preflight['n_params'],
            'library_commit': NH_COMMIT,
            'python': platform.python_version(),
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
            'preflights': {{'only_eobs_q': preflight}},
            'expected_contracts': EXPECTED_CONTRACTS,
            'total_contracts': len(rep['contracts']),
            'max_s0_replay_diff': summary_payload['max_s0_replay_diff'],
            'runtime_minutes': round((time.time() - t_start) / 60.0, 3),
        }}
        (out_dir / 'environment.json').write_text(json.dumps(env_payload, indent=2), encoding='utf-8')
        print(
            f"Completed {{KERNEL_NAME}}: best_ep={{saved_epoch}} | val_NSE={{env_payload['val_nse_best']:.4f}} | "
            f"S0={{rep['scenarios']['S0']['median_NSE']:.4f}} | drop_Q={{rep['scenarios']['drop_Q']['median_NSE']:.4f}} | "
            f"drop_EOBS={{rep['scenarios']['drop_EOBS']['median_NSE']:.4f}} | drop_EOBS_Q={{rep['scenarios']['drop_EOBS_Q']['median_NSE']:.4f}}",
            flush=True,
        )
    finally:
        for d in (q_dir, runs_dir, cfg_dir, count_dir):
            if d is not None and d.exists():
                shutil.rmtree(d, ignore_errors=True)

    files = sorted(p for p in out_dir.rglob('*') if p.is_file() and p.name != 'manifest.csv')
    manifest = pd.DataFrame([
        {{'file': p.relative_to(work_dir).as_posix(), 'bytes': p.stat().st_size, 'sha256': sha256_file(p)}}
        for p in files
    ])
    manifest.to_csv(out_dir / 'manifest.csv', index=False)
    print(f'Completed {{KERNEL_NAME}} ({{len(files)}} files, {{EXPECTED_CONTRACTS}} contracts) cleanly in {{(time.time() - t_start)/60.0:.2f}} min')


if __name__ == '__main__':
    main()
'''


def _render_kernel_script(spec: dict, helper_src: str) -> str:
    if spec['kind'] == 'retrain_2src':
        return _render_retrain_2src_kernel_script(spec, helper_src)
    return _render_infer_kernel_script(spec, helper_src)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--owner', default='')
    args = parser.parse_args()

    ref_meta = json.loads(REF_META_PATH.read_text(encoding='utf-8')) if REF_META_PATH.is_file() else {}
    docker_image = ref_meta.get('docker_image', DOCKER_IMAGE)
    pinning_type = ref_meta.get('docker_image_pinning_type', 'original')

    helper_lines = (ROOT / 'Tools' / 'PerSource_Stress.py').read_text(encoding='utf-8').splitlines()
    helper_src = '\n'.join(line for line in helper_lines if not line.startswith('from __future__ import'))

    STRESS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    for spec in KERNEL_SPECS:
        name = spec['name']
        slug = name.lower().replace('_', '-')
        script_path = STRESS_DIR / f'{name}.py'
        script_src = _render_kernel_script(spec, helper_src)
        script_path.write_text(script_src, encoding='utf-8')

        if args.owner:
            stage_dir = ROOT / '.cache' / 'stress-stage' / name
            stage_dir.mkdir(parents=True, exist_ok=True)
            meta = {
                'id': f'{args.owner}/{slug}',
                'title': name,
                'code_file': f'{name}.py',
                'language': 'python',
                'kernel_type': 'script',
                'is_private': True,
                'enable_gpu': True,
                'enable_tpu': False,
                'enable_internet': True,
                'docker_image': docker_image,
                'docker_image_pinning_type': pinning_type,
                'dataset_sources': ['hunhngcthng/lamah-ce-ext'],
                'competition_sources': [],
                'kernel_sources': [],
                'model_sources': [],
                'keywords': [],
            }
            (stage_dir / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
        manifest_rows.append((name, spec['kind'], spec['priority'], spec['expected_contracts']))

    print(f'Staged {len(manifest_rows)} stress scripts under {STRESS_DIR}:')
    total_c = 0
    for name, kind, prio, exp_c in manifest_rows:
        total_c += exp_c
        print(f'  P{prio} {kind:12s} | {name:30s} | contracts={exp_c}')
    print(f'TOTAL NEW CONTRACTS TO EXPORT: {total_c}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
