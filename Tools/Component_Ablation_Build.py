"""Build 12 Backward Component Ablation (LOCO) training kernels from 08_B3 P10S12 scripts.

Generates self-contained scripts + kernel-metadata.json under:
  Workspace/05_Training/19_Component_Ablation/19_LOCO_<variant>_Seed<N>/
never modifying the official NeuralHydrology repository or 08_B3 source scripts.
"""

from __future__ import annotations

import argparse
import ast
import base64
import csv
import hashlib
import json
import re
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_BASE = ROOT / 'Workspace' / '05_Training' / '19_Component_Ablation'
DOCKER_IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435'

VARIANTS = ('no_unit_conv', 'no_qmax', 'input_replacing', 'old_filter')
SEEDS = (111, 222, 333)
EXPECTED_PARAMS = {
    'no_unit_conv': 84865,
    'no_qmax': 84849,
    'input_replacing': 84897,
    'old_filter': 84865,
}
EXPECTED_SAMPLES = {
    'no_unit_conv': 1112307,
    'no_qmax': 1112307,
    'input_replacing': 1112307,
    'old_filter': 1094272,
}


def replace_once(text: str, old: str, new: str, label: str) -> str:
    """Replace an exact single occurrence or fail loudly."""
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f'Expected 1 occurrence for {label!r}, found {count}')
    return text.replace(old, new)


def build_reference_prefix(reference_root: Path, seed: int) -> str:
    """Bundle verified B2 config/scaler/audit files without weights or secrets."""
    ref = reference_root.resolve()
    env_path = ref / 'b2_output' / 'environment.json'
    reference_env = json.loads(env_path.read_text(encoding='utf-8'))
    if reference_env['seed'] != seed:
        raise ValueError(f'Reference seed mismatch: expected {seed}, got {reference_env["seed"]}')
    selected = [
        'b2_output/environment.json',
        'b2_output/manifest.csv',
        'b2_output/B2_train_dataset_check.csv',
        reference_env['run_dir'] + '/config.yml',
        reference_env['run_dir'] + '/train_data/train_data_scaler.yml',
    ]
    original_manifest = {
        r['file']: r['sha256'] for r in csv.DictReader((ref / 'b2_output' / 'manifest.csv').open(encoding='utf-8-sig'))
    }
    bundle = {}
    for relative in selected:
        path = (ref / relative).resolve()
        if not path.is_relative_to(ref):
            raise ValueError(f'Invalid reference path: {relative}')
        raw = path.read_bytes()
        if relative != 'b2_output/manifest.csv' and hashlib.sha256(raw).hexdigest() != original_manifest.get(relative):
            raise ValueError('Reference hash mismatch: ' + relative)
        bundle[relative] = {'sha256': hashlib.sha256(raw).hexdigest(), 'base64': base64.b64encode(raw).decode()}
    encoded = base64.b64encode(zlib.compress(json.dumps(bundle).encode())).decode()
    return f'''# %% Phần 0 - Khôi phục tham chiếu B2 đã kiểm SHA-256
import base64, zlib, json, hashlib
from pathlib import Path
REFERENCE_ROOT = Path('/kaggle/working/ablation_reference')
bundle = json.loads(zlib.decompress(base64.b64decode({encoded!r})))
for relative, item in bundle.items():
    path = (REFERENCE_ROOT / relative).resolve()
    if not path.is_relative_to(REFERENCE_ROOT.resolve()):
        raise ValueError('Invalid bundled path')
    raw = base64.b64decode(item['base64'])
    if hashlib.sha256(raw).hexdigest() != item['sha256']:
        raise ValueError('Reference bundle corrupted')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
print('Verified B2 reference bundle:', len(bundle), 'files, seed', {seed})
'''


def build_variant_script(variant: str, seed: int, reference_root: Path | None, best_only_test: bool) -> str:
    """Transform official 08_B3_LamaHCEExt_Train_P10S12 script into a LOCO variant script."""
    original = ROOT / f'Workspace/05_Training/08_B3_LamaHCEExt_Train/08_B3_LamaHCEExt_Train_P10S12_Seed{seed}.py'
    text = original.read_text(encoding='utf-8')

    # Inject live T4 gate check (matches Source_Ablation_Build.py).
    setup_text = (ROOT / 'Workspace/04_Setup/01_B2_LamaHCEExt_DataLoader/01_B2_LamaHCEExt_DataLoader.py').read_text(
        encoding='utf-8'
    )
    gate = next(n for n in ast.parse(setup_text).body if isinstance(n, ast.FunctionDef) and n.name == 'b2_run_t4_gate')
    gate_source = ast.get_source_segment(setup_text, gate)
    marker = '# Output thật của Phần 9.3 notebook Setup B2 đã Save Version trên T4.'
    text = replace_once(text, marker, gate_source + '\nB2_CURRENT_GATE=b2_run_t4_gate()\n\n' + marker, 't4_gate')
    if best_only_test:
        cleanup_gate = (
            "for _tmp_item in (WORK_DIR/'b2_t4_check').glob('*'):\n"
            "    if _tmp_item.is_dir() and (_tmp_item.name.startswith('library_') or _tmp_item.name.startswith('tmp_')):\n"
            "        shutil.rmtree(_tmp_item, ignore_errors=True)\n"
        )
        text = replace_once(
            text, 'B2_CURRENT_GATE=b2_run_t4_gate()\n', 'B2_CURRENT_GATE=b2_run_t4_gate()\n' + cleanup_gate, 'gate_clean'
        )
    text = replace_once(
        text,
        't4_paths=sorted({p.resolve() for p in t4_paths})',
        "t4_paths=[(WORK_DIR/'b2_t4_check/B2_t4_check.json').resolve()]",
        't4_paths_override',
    )

    # Inject Phần 0 (verified B2 reference bundle) and route B2 discovery to REFERENCE_ROOT.
    if reference_root is not None:
        prefix = build_reference_prefix(reference_root, seed)
        text = prefix + '\n' + text
        text = replace_once(
            text,
            "for path in sorted(SEARCH_ROOT.rglob('b2_output/environment.json')):",
            "for path in sorted(REFERENCE_ROOT.rglob('b2_output/environment.json')):",
            'b2_ref_search',
        )
        anc = '    for relative, digest in zip(manifest[col],manifest.sha256):\n'
        text = replace_once(
            text,
            anc,
            anc
            + '        if Path(root).resolve()==REFERENCE_ROOT.resolve() and relative not in '
            '{p.resolve().relative_to(Path(root).resolve()).as_posix() for p in required}:\n'
            '            continue\n',
            'manifest_subset_ref',
        )

    # Keep B2_ENV check anchored on B2's own q_inputs (["qmean_mmd", "qmax_mmd"]).
    text = replace_once(
        text,
        "or B2_ENV.get('q_inputs')!=Q_USE or not B2_ENV.get('summary',{}).get('ready_for_evaluation')",
        "or B2_ENV.get('q_inputs')!=[\"qmean_mmd\", \"qmax_mmd\"] or not B2_ENV.get('summary',{}).get('ready_for_evaluation')",
        'b2_env_q_inputs',
    )

    exp_name = f'LOCO_{variant}_seed{seed}'
    loco_tag = f'LOCO_{variant}'
    expected_params = EXPECTED_PARAMS[variant]
    expected_samples = EXPECTED_SAMPLES[variant]
    helper_src = '\n'.join(
        line
        for line in (ROOT / 'Tools' / 'Component_Ablation.py').read_text(encoding='utf-8').splitlines()
        if not line.startswith('from __future__ import')
    )

    # Inject helper functions right before Phần 3 so Phần 3/4/6.5 share them cleanly.
    p3_anchor = '# %% Phần 3 -'
    text = replace_once(
        text,
        p3_anchor,
        f'# %% Phần 2.9 - Nạp helper Component Ablation (LOCO)\n{helper_src}\n'
        f'LOCO_VARIANT = {variant!r}\nLOCO_TAG = {loco_tag!r}\n'
        f'LOCO_EXP_NAME = {exp_name!r}\n'
        f'EXPECTED_PARAMS_LOCO = {expected_params}\nEXPECTED_SAMPLES_LOCO = {expected_samples}\n\n'
        + p3_anchor,
        'p3_helper_inject',
    )

    # Variant-specific Part 3 & Part 4 transforms.
    if variant == 'no_unit_conv':
        text = replace_once(
            text,
            'Q_NEW = ["qmean_mmd", "qmax_mmd"]        # cột Q mm/ngày theo area_gov dựng ở Phần 3 (như B1a)\n'
            'Q_USE = ["qmean_mmd", "qmax_mmd"]        # cột B3 đưa vào config thay Q_OLD (qmax_mmd ngay sau qmean_mmd)',
            'Q_NEW = ["qmean_m3s", "qmax_m3s"]        # LOCO no_unit_conv: giữ Q quá khứ ở m³/s\n'
            'Q_USE = ["qmean_m3s", "qmax_m3s"]        # nhãn qmax vẫn giữ mm/ngày theo config tác giả',
            'no_unit_conv_q_vars',
        )
        text = replace_once(text, 'Q_DIR = WORK_DIR / "LamaH_q_mmd_input"', 'Q_DIR = WORK_DIR / "LamaH_q_m3s_input"', 'qdir_m3s')
        text = replace_once(text, 'Q_SRC = {"qmean_mmd": "qmean", "qmax_mmd": "qmax"}', 'Q_SRC = {"qmean_m3s": "qmean", "qmax_m3s": "qmax"}', 'qsrc_m3s')
        text = replace_once(
            text,
            'forcing[new] = fmt(forcing["_key"].map(q_mmd(LAMAH_DIR, basin, src)))',
            'forcing[new] = fmt(forcing["_key"].map(q_raw(LAMAH_DIR, basin, src)))',
            'write_q_raw_m3s',
        )
        text = replace_once(
            text,
            '    qm, qx = w["qmean_mmd"].to_numpy(), w["qmax_mmd"].to_numpy()\n'
            '    label = q_mmd(Q_DIR, b, "qmax").reindex(df.index).loc[win_start:win_end].to_numpy()\n'
            '    mean_ref = q_mmd(Q_DIR, b, "qmean").reindex(df.index).loc[win_start:win_end].to_numpy()',
            '    qm, qx = w["qmean_m3s"].to_numpy(), w["qmax_m3s"].to_numpy()\n'
            '    label = q_raw(Q_DIR, b, "qmax").reindex(df.index).loc[win_start:win_end].to_numpy()\n'
            '    mean_ref = q_raw(Q_DIR, b, "qmean").reindex(df.index).loc[win_start:win_end].to_numpy()',
            'check_q_raw_m3s',
        )
        text = replace_once(
            text,
            'if not Q_DIR.resolve().is_relative_to(WORK_DIR.resolve()) or Q_DIR.name!=\'LamaH_q_mmd_input\':',
            'if not Q_DIR.resolve().is_relative_to(WORK_DIR.resolve()) or Q_DIR.name!=\'LamaH_q_m3s_input\':',
            'p8_qdir_m3s_cleanup',
        )

    # Apply base dataset runtime patch before importing basedataset/get_dataset in Phần 4!
    patch_mode = (
        'input_replacing_keep_filter'
        if variant == 'input_replacing'
        else ('old_strict_filter' if variant == 'old_filter' else 'none')
    )
    p4_import_anchor = 'import neuralhydrology.datasetzoo.basedataset as nh_basedataset'
    text = replace_once(
        text,
        p4_import_anchor,
        f'BASEDATASET_PATCH = install_basedataset_patch({patch_mode!r})\n'
        + 'print("BaseDataset patch status:", BASEDATASET_PATCH)\n'
        + p4_import_anchor,
        'p4_patch_install',
    )

    if variant == 'no_qmax':
        text = replace_once(
            text,
            "EXP_NAME=f'B3_{MASK_LEVEL}_SeqLSTM_Q_seed{RUN_SEED}'",
            "Q_USE=['qmean_mmd']\n"
            "for _k in ('hindcast_inputs', 'dynamic_inputs'):\n"
            "    _groups = [[col for col in grp if col != 'qmax_mmd'] for grp in cfg_b3.as_dict()[_k]]\n"
            "    cfg_b3.update_config({_k: _groups})\n"
            "EXP_NAME=LOCO_EXP_NAME",
            'no_qmax_cfg',
        )
    elif variant == 'no_unit_conv':
        text = replace_once(
            text,
            "EXP_NAME=f'B3_{MASK_LEVEL}_SeqLSTM_Q_seed{RUN_SEED}'",
            "_qmap = {'qmean_mmd': 'qmean_m3s', 'qmax_mmd': 'qmax_m3s'}\n"
            "for _k in ('hindcast_inputs', 'dynamic_inputs'):\n"
            "    _groups = [[_qmap.get(col, col) for col in grp] for grp in cfg_b3.as_dict()[_k]]\n"
            "    cfg_b3.update_config({_k: _groups})\n"
            "EXP_NAME=LOCO_EXP_NAME",
            'no_unit_conv_cfg',
        )
    elif variant == 'input_replacing':
        text = replace_once(
            text,
            "EXP_NAME=f'B3_{MASK_LEVEL}_SeqLSTM_Q_seed{RUN_SEED}'",
            "cfg_b3.update_config({'nan_handling_method': 'input_replacing'})\n"
            "EXP_NAME=LOCO_EXP_NAME",
            'input_replacing_cfg',
        )
    elif variant == 'old_filter':
        text = replace_once(
            text,
            "EXP_NAME=f'B3_{MASK_LEVEL}_SeqLSTM_Q_seed{RUN_SEED}'",
            "EXP_NAME=LOCO_EXP_NAME",
            'old_filter_cfg',
        )

    # Relax/adjust config assertion block lines 619-624 per variant cleanly.
    expected_hind_lens = [21, 7, 1, 2, 1] if variant == 'no_qmax' else [21, 7, 1, 2, 2]
    expected_nan_method = 'input_replacing' if variant == 'input_replacing' else 'masked_mean'
    text = replace_once(
        text,
        "if (list(map(len,cfg_nh.hindcast_inputs))!=[21,7,1,2,2]\n"
        "        or list(map(len,cfg_nh.forecast_inputs))!=[5]\n"
        "        or cfg_nh.nan_handling_method!='masked_mean' or cfg_nh.nan_step_probability!=P_STEP\n"
        "        or cfg_nh.nan_sequence_probability!=P_SEQUENCE or cfg_nh.timestep_counter\n"
        "        or cfg_nh.forecast_input_mode!='all'):\n"
        "    raise ValueError('Cấu hình không đúng ablation B3 một ngày.')",
        f"if (list(map(len,cfg_nh.hindcast_inputs))!={expected_hind_lens!r}\n"
        "        or list(map(len,cfg_nh.forecast_inputs))!=[5]\n"
        f"        or cfg_nh.nan_handling_method!={expected_nan_method!r} or cfg_nh.nan_step_probability!=P_STEP\n"
        "        or cfg_nh.nan_sequence_probability!=P_SEQUENCE or cfg_nh.timestep_counter\n"
        "        or cfg_nh.forecast_input_mode!='all'):\n"
        "    raise ValueError('Cấu hình không đúng LOCO protocol.')",
        'loco_cfg_assert',
    )

    # Adjust dataset sample & parameter count assertions lines 655-656.
    text = replace_once(
        text,
        "counts=pd.DataFrame([{'samples':n_samples,'steps_per_epoch':n_steps,'parameters':n_params,\n"
        "    'expected_samples':1112307,'expected_parameters':84865,'passed':n_samples==1112307 and n_params==84865}])",
        "counts=pd.DataFrame([{'samples':n_samples,'steps_per_epoch':n_steps,'parameters':n_params,\n"
        "    'expected_samples':EXPECTED_SAMPLES_LOCO,'expected_parameters':EXPECTED_PARAMS_LOCO,\n"
        "    'passed':n_samples==EXPECTED_SAMPLES_LOCO and n_params==EXPECTED_PARAMS_LOCO}])",
        'loco_counts_assert',
    )

    # Adjust scaler & B2 count comparison lines 664-675 cleanly per variant.
    old_scaler_block = (
        "source_scaler=load_scaler(B2_RUN)\n"
        "if set(source_scaler)!=set(ds.scaler):\n"
        "    raise ValueError('Scaler B3 khác bộ khóa B2.')\n"
        "for key,value in source_scaler.items():\n"
        "    if hasattr(value,'data_vars'):\n"
        "        for name in value.data_vars:\n"
        "            np.testing.assert_allclose(ds.scaler[key][name].values,value[name].values,\n"
        "                                       rtol=1e-7,atol=1e-7,equal_nan=True)\n"
        "    else:\n"
        "        pd.testing.assert_series_equal(ds.scaler[key],value,check_exact=False,rtol=1e-12,atol=1e-12)\n"
        "if n_samples!=int(B2_COUNTS.iloc[0]['samples']) or n_params!=int(B2_COUNTS.iloc[0]['parameters']):\n"
        "    raise ValueError('Số mẫu/tham số B3 khác B2 cùng seed.')"
    )
    new_scaler_block = (
        "source_scaler=load_scaler(B2_RUN)\n"
        "if set(source_scaler)!=set(ds.scaler):\n"
        "    raise ValueError('Scaler LOCO khác bộ khóa B2.')\n"
        "_skip_vars = {'qmean_mmd', 'qmax_mmd'} if LOCO_VARIANT == 'no_unit_conv' else ({'qmax_mmd'} if LOCO_VARIANT == 'no_qmax' else set())\n"
        "for key,value in source_scaler.items():\n"
        "    if hasattr(value,'data_vars'):\n"
        "        for name in value.data_vars:\n"
        "            if name in _skip_vars:\n"
        "                continue\n"
        "            np.testing.assert_allclose(ds.scaler[key][name].values,value[name].values,\n"
        "                                       rtol=1e-7,atol=1e-7,equal_nan=True)\n"
        "    else:\n"
        "        pd.testing.assert_series_equal(ds.scaler[key],value,check_exact=False,rtol=1e-12,atol=1e-12)\n"
        "if LOCO_VARIANT == 'no_unit_conv':\n"
        "    if 'qmean_mmd' in ds.scaler['xarray_feature_scale'] or 'qmax_mmd' in ds.scaler['xarray_feature_scale']:\n"
        "        raise ValueError('no_unit_conv leaked mmd input into scaler')\n"
        "    _std_m3s = float(ds.scaler['xarray_feature_scale']['qmean_m3s'].values.item())\n"
        "    _std_mmd = float(source_scaler['xarray_feature_scale']['qmean_mmd'].values.item())\n"
        "    if not (_std_m3s > 4.0 * _std_mmd and 14.0 < _std_m3s < 18.0):\n"
        "        raise ValueError(f'no_unit_conv unexpected qmean_m3s std: {_std_m3s:.4f} vs qmean_mmd {_std_mmd:.4f}')\n"
        "if LOCO_VARIANT == 'no_qmax' and 'qmax_mmd' in ds.scaler['xarray_feature_scale']:\n"
        "    raise ValueError('no_qmax unexpectedly retained qmax_mmd in scaler')\n"
        "if n_samples != EXPECTED_SAMPLES_LOCO or n_params != EXPECTED_PARAMS_LOCO:\n"
        "    raise ValueError(f'Sample/param mismatch: {n_samples}/{n_params} vs {EXPECTED_SAMPLES_LOCO}/{EXPECTED_PARAMS_LOCO}')"
    )
    text = replace_once(text, old_scaler_block, new_scaler_block, 'loco_scaler_check')

    # Inject LOCO GPU preflight right before Phần 5.
    p5_anchor = '# %% Phần 5 -'
    p45_inject = f'''# %% Phần 4.1 - Kiểm LOCO preflight (kiến trúc, số tham số, kịch bản S0-S4) trên T4
LOCO_PREFLIGHT = check_loco_preflight(Config(CFG_PATH), LOCO_VARIANT, EXPECTED_PARAMS_LOCO)
LOCO_META = {{
    'variant': LOCO_VARIANT,
    'tag': LOCO_TAG,
    'experiment_name': LOCO_EXP_NAME,
    'seed': RUN_SEED,
    'parent_notebook': {original.name!r},
    'parent_sha256': {hashlib.sha256(original.read_bytes()).hexdigest()!r},
    'basedataset_patch': BASEDATASET_PATCH,
    'preflight': LOCO_PREFLIGHT,
    'n_train_samples': int(n_samples),
    'n_params': int(n_params),
    'test_eval_mode': {'best_and_saved_epoch_only' if best_only_test else 'all_epochs'!r},
}}
(OUT_DIR / 'loco_ablation.json').write_text(json.dumps(LOCO_META, indent=2), encoding='utf-8')
print('LOCO preflight passed:', LOCO_EXP_NAME, 'params=', n_params, 'samples=', n_samples)

'''
    text = replace_once(text, p5_anchor, p45_inject + p5_anchor, 'p5_preflight_inject')

    # Apply --best-only-test optimization to Phần 6 + Phần 7.
    if best_only_test:
        p6_old_loop = 'test_rows, test_min, per_basin_best = [], [], None\nfor e in EPOCHS + ["best"]:'
        p6_new_loop = (
            'TEST_TARGET_EPOCHS = [SAVED_EPOCH] if SAVED_EPOCH is not None else []\n'
            'test_rows, test_min, per_basin_best = [], [], None\nfor e in TEST_TARGET_EPOCHS + ["best"]:'
        )
        p6_old_chk = (
            '          ("Có test_metrics.csv cho mọi epoch + best", f"{TEST_EPOCHS[\'NSE trung vị test\'].notna().sum()} + 1",\n'
            '           f"{len(EPOCHS)} + 1", TEST_EPOCHS["NSE trung vị test"].notna().sum() == len(EPOCHS)),'
        )
        p6_new_chk = (
            '          ("Có test_metrics.csv cho epoch chọn + best", f"{TEST_EPOCHS[\'NSE trung vị test\'].notna().sum()} + 1",\n'
            '           f"{len(TEST_TARGET_EPOCHS)} + 1", len(TEST_TARGET_EPOCHS) == 1 and TEST_EPOCHS["NSE trung vị test"].notna().sum() == 1),'
        )
        p7_old_plot = '    ax.plot(CURVE["epoch"], CURVE[f"{metric} trung vị test"], "s-", ms=3, color="C3", label=lab_test)'
        p7_new_plot = '    ax.plot(CURVE["epoch"], CURVE[f"{metric} trung vị test"], "*", ms=9, color="C3", label=f"{lab_test} (best)")'
        text = replace_once(text, p6_old_loop, p6_new_loop, 'best_only_loop')
        text = replace_once(text, p6_old_chk, p6_new_chk, 'best_only_chk')
        text = replace_once(text, p7_old_plot, p7_new_plot, 'best_only_plot')

    # Inject Phần 6.5 (Test S0-S4 Scenario Inference & Contract Export) right before Phần 7!
    p7_anchor = '# %% Phần 7 -'
    p65_inject = '''# %% Phần 6.5 - Suy luận kịch bản thiếu nguồn kỳ test (S0, S1_Q1/3/7, S2, S3, S4) và xuất 7 hợp đồng NPZ
TEST_SCENARIOS_REPORT = run_test_scenarios_and_export(
    tester=tester,
    run_dir=RUN_DIR,
    lamah_dir=LAMAH_DIR,
    basins=basins,
    area_series=AREA,
    out_contracts_dir=OUT_DIR / 'contracts',
    tag=LOCO_TAG,
    seed=RUN_SEED,
    library_commit=NH_COMMIT,
    extra_meta={
        'variant': LOCO_VARIANT,
        'n_train_samples': int(n_samples),
        'n_params': int(n_params),
    },
)
(OUT_DIR / 'loco_scenarios_summary.json').write_text(json.dumps(TEST_SCENARIOS_REPORT, indent=2), encoding='utf-8')
show(
    f'Test S0-S4 ({LOCO_EXP_NAME})',
    pd.DataFrame.from_dict(TEST_SCENARIOS_REPORT['scenarios'], orient='index')
    .reset_index(names='scenario')
    .round(5),
)
del tester
gc.collect()
torch.cuda.empty_cache()

'''
    text = replace_once(text, p7_anchor, p65_inject + p7_anchor, 'p65_scenarios_inject')

    # Update Part 8 environment metadata notebook field cleanly.
    text = replace_once(
        text,
        "    'notebook':f'08_B3_LamaHCEExt_Train_{MASK_LEVEL}_Seed{RUN_SEED}','step':'B3'",
        "    'notebook':f'19_LOCO_{LOCO_VARIANT}_Seed{RUN_SEED}','step':'LOCO_component_ablation',"
        "'loco_variant':LOCO_VARIANT,'basedataset_patch':BASEDATASET_PATCH",
        'p8_env_notebook',
    )
    text = replace_once(
        text,
        "SUMMARY.update(step='B3',mask_level=MASK_LEVEL,",
        "SUMMARY.update(step='LOCO_component_ablation',loco_variant=LOCO_VARIANT,n_params=int(n_params),"
        "n_train_samples=int(n_samples),scenarios_elapsed_s=TEST_SCENARIOS_REPORT['elapsed_seconds'],mask_level=MASK_LEVEL,",
        'p8_summary_update',
    )
    return text


def write_kernel_metadata(
    folder: Path, owner: str, name: str, title: str, code_file: str, kernel_sources: list[str] | None = None
) -> None:
    slug = f'{owner}/{name.lower().replace("_", "-")}'
    meta = {
        'id': slug,
        'title': title,
        'code_file': code_file,
        'language': 'python',
        'kernel_type': 'script',
        'is_private': True,
        'enable_gpu': True,
        'enable_tpu': False,
        'enable_internet': True,
        'docker_image': DOCKER_IMAGE,
        'docker_image_pinning_type': 'original',
        'dataset_sources': ['hunhngcthng/lamah-ce-ext'],
        'competition_sources': [],
        'kernel_sources': kernel_sources or [],
        'model_sources': [],
        'keywords': [],
    }
    (folder / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=VARIANTS)
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--owner', default='')
    parser.add_argument('--reference-root', type=Path)
    parser.add_argument('--best-only-test', action='store_true')
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--stage-all', action='store_true')
    args = parser.parse_args()

    OUT_BASE.mkdir(parents=True, exist_ok=True)
    if args.stage_all:
        assignments = [
            (variant, seed)
            for variant in ('no_unit_conv', 'no_qmax', 'input_replacing', 'old_filter')
            for seed in SEEDS
        ]
        for variant, seed in assignments:
            name = f'19_LOCO_{variant}_Seed{seed}'
            ref_root = ROOT / '.cache' / f'ablation-reference{seed}'
            script_text = build_variant_script(variant, seed, ref_root, best_only_test=True)
            code_file = f'{name}.py'
            (OUT_BASE / code_file).write_text(script_text, encoding='utf-8')
            if args.owner:
                stage_dir = ROOT / '.cache' / 'loco-stage' / name
                stage_dir.mkdir(parents=True, exist_ok=True)
                write_kernel_metadata(stage_dir, args.owner, name, name, code_file, kernel_sources=[])
            print(f'Staged {name} -> {len(script_text.splitlines())} lines')

        ref_file = OUT_BASE / '19_LOCO_Ref_Scenarios.py'
        template = ref_file.read_text(encoding='utf-8')
        helper_body = '\n'.join(
            line
            for line in (ROOT / 'Tools' / 'Component_Ablation.py').read_text(encoding='utf-8').splitlines()
            if not line.startswith('from __future__ import')
        )
        start_m, end_m = '# <<< HELPER_START >>>', '# <<< HELPER_END >>>'
        block = f'{start_m}\n{helper_body}\n{end_m}'
        anchor = "HELPER_PLACEHOLDER = '__COMPONENT_ABLATION_HELPER__'"
        if start_m in template and end_m in template:
            rendered = re.sub(
                re.escape(start_m) + r'.*?' + re.escape(end_m),
                lambda _m: block,
                template,
                count=1,
                flags=re.DOTALL,
            )
        elif anchor in template:
            rendered = template.replace(anchor, block)
        else:
            raise RuntimeError('Missing helper markers in 19_LOCO_Ref_Scenarios.py')
        rendered = rendered.replace("variant='full_bstar' if False else 'old_filter'", "variant")
        rendered = rendered.replace("check_loco_preflight(cfg_seed, 'old_filter', expected_params=84865)", "check_loco_preflight(cfg_seed, variant, expected_params=84865)")
        ref_file.write_text(rendered, encoding='utf-8')
        if args.owner:
            ref_stage = ROOT / '.cache' / 'loco-stage' / '19_LOCO_Ref_Scenarios'
            ref_stage.mkdir(parents=True, exist_ok=True)
            write_kernel_metadata(
                folder=ref_stage,
                owner=args.owner,
                name='19_LOCO_Ref_Scenarios',
                title='19_LOCO_Ref_Scenarios',
                code_file='19_LOCO_Ref_Scenarios.py',
                kernel_sources=[],
            )
        print('Staged 19_LOCO_Ref_Scenarios ->', len(rendered.splitlines()), 'lines')
        return

    if not args.variant or not args.seed:
        parser.error('--variant and --seed are required unless --stage-all is set')

    name = f'19_LOCO_{args.variant}_Seed{args.seed}'
    folder = args.out_dir if args.out_dir else OUT_BASE
    folder.mkdir(parents=True, exist_ok=True)
    script_text = build_variant_script(args.variant, args.seed, args.reference_root, args.best_only_test)
    code_file = f'{name}.py'
    (folder / code_file).write_text(script_text, encoding='utf-8')
    if args.owner:
        stage_dir = ROOT / '.cache' / 'loco-stage' / name
        stage_dir.mkdir(parents=True, exist_ok=True)
        write_kernel_metadata(
            folder=stage_dir,
            owner=args.owner,
            name=name,
            title=name,
            code_file=code_file,
            kernel_sources=[],
        )
    print(f'Generated {folder / code_file} ({len(script_text.splitlines())} lines)')


if __name__ == '__main__':
    main()
