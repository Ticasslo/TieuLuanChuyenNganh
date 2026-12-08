# Sinh notebook bổ sung từ B3 chính thức, giữ nguyên bản nguồn.
import argparse
import ast
import base64
import csv
import zlib
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--source', choices=['era5l','eobs','mswep','gleam','q','full'], required=True)
parser.add_argument('--seed', type=int, choices=[111,222,333], required=True)
parser.add_argument('--metadata', type=Path)
parser.add_argument('--reference-root', type=Path)
parser.add_argument('--owner', default='')
parser.add_argument('--best-only-test', action='store_true')
args = parser.parse_args()
original = ROOT / f'Workspace/05_Training/08_B3_LamaHCEExt_Train/08_B3_LamaHCEExt_Train_P10S12_Seed{args.seed}.py'
text = original.read_text(encoding='utf-8')
# Re-run the original T4 setup gate in the actual execution environment.
# A new notebook can receive a newer Kaggle image even when the old digest is supplied.
setup_text=(ROOT/'Workspace/04_Setup/01_B2_LamaHCEExt_DataLoader/01_B2_LamaHCEExt_DataLoader.py').read_text(encoding='utf-8')
gate=next(n for n in ast.parse(setup_text).body if isinstance(n,ast.FunctionDef) and n.name=='b2_run_t4_gate')
gate_source=ast.get_source_segment(setup_text,gate)
marker='# Output thật của Phần 9.3 notebook Setup B2 đã Save Version trên T4.'
if text.count(marker)!=1:
    raise RuntimeError('Missing original T4 gate anchor')
text=text.replace(marker,gate_source+'\nB2_CURRENT_GATE=b2_run_t4_gate()\n\n'+marker)
if args.best_only_test:
    cleanup_gate = (
        "for _tmp_item in (WORK_DIR/'b2_t4_check').glob('*'):\n"
        "    if _tmp_item.is_dir() and (_tmp_item.name.startswith('library_') or _tmp_item.name.startswith('tmp_')):\n"
        "        shutil.rmtree(_tmp_item, ignore_errors=True)\n"
    )
    text = text.replace('B2_CURRENT_GATE=b2_run_t4_gate()\n', 'B2_CURRENT_GATE=b2_run_t4_gate()\n' + cleanup_gate)
text=text.replace("t4_paths=sorted({p.resolve() for p in t4_paths})", "t4_paths=[(WORK_DIR/'b2_t4_check/B2_t4_check.json').resolve()]")
if args.reference_root:
    ref=args.reference_root.resolve()
    env_path=ref/'b2_output/environment.json'
    reference_env=json.loads(env_path.read_text(encoding='utf-8'))
    if reference_env['seed']!=args.seed:
        raise ValueError('Reference seed mismatch')
    selected=['b2_output/environment.json','b2_output/manifest.csv','b2_output/B2_train_dataset_check.csv',
              reference_env['run_dir']+'/config.yml',reference_env['run_dir']+'/train_data/train_data_scaler.yml']
    original_manifest={r['file']:r['sha256'] for r in csv.DictReader((ref/'b2_output/manifest.csv').open(encoding='utf-8-sig'))}
    bundle={}
    for relative in selected:
        path=(ref/relative).resolve()
        if not path.is_relative_to(ref):raise ValueError('Invalid reference path')
        raw=path.read_bytes()
        if relative!='b2_output/manifest.csv' and hashlib.sha256(raw).hexdigest()!=original_manifest.get(relative):
            raise ValueError('Reference hash mismatch: '+relative)
        bundle[relative]={'sha256':hashlib.sha256(raw).hexdigest(),'base64':base64.b64encode(raw).decode()}
    encoded=base64.b64encode(zlib.compress(json.dumps(bundle).encode())).decode()
    prefix=f'''# %% Phần 0 - Khôi phục tham chiếu B2 đã kiểm SHA-256
# Chỉ gồm config/scaler/audit, không gồm token, signed URL hoặc weights B2.
import base64,zlib,json,hashlib
from pathlib import Path
REFERENCE_ROOT=Path('/kaggle/working/ablation_reference')
bundle=json.loads(zlib.decompress(base64.b64decode({encoded!r})))
for relative,item in bundle.items():
    path=(REFERENCE_ROOT/relative).resolve()
    if not path.is_relative_to(REFERENCE_ROOT.resolve()):raise ValueError('Invalid bundled path')
    raw=base64.b64decode(item['base64'])
    if hashlib.sha256(raw).hexdigest()!=item['sha256']:raise ValueError('Reference bundle corrupted')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(raw)
print('Verified reference bundle:',len(bundle),'original files, seed',{args.seed})
'''
    text=prefix+'\n'+text
    text=text.replace("for path in sorted(SEARCH_ROOT.rglob('b2_output/environment.json')):","for path in sorted(REFERENCE_ROOT.rglob('b2_output/environment.json')):")
    anchor="    for relative, digest in zip(manifest[col],manifest.sha256):\n"
    if text.count(anchor)!=1:raise ValueError('Manifest verifier anchor changed')
    text=text.replace(anchor,anchor+"        # Only referenced B2 files were transferred; output manifests still get full verification.\n        if Path(root).resolve()==REFERENCE_ROOT.resolve() and relative not in {p.resolve().relative_to(Path(root).resolve()).as_posix() for p in required}:\n            continue\n")
helper = (ROOT/'Tools/Source_Ablation.py').read_text(encoding='utf-8')
tag = 'full' if args.source=='full' else 'without_'+args.source
name = f'18_ABL_{tag}_Seed{args.seed}'
experiment = f'ABL_{tag}_seed{args.seed}'
folder = ROOT/'Workspace/05_Training/18_Source_Ablation'
folder.mkdir(parents=True,exist_ok=True)
injection = f'''# %% Phần 4.1 - Cài mask cố định và kiểm cơ chế trên GPU
{helper}
PATCH = install_ablation()
PREFLIGHT = check_ablation(Config(CFG_PATH))
source_cfg = Config(CFG_PATH)
source_cfg.update_config({{'experiment_name':{experiment!r}}})
# Chỉ đổi tên cấu hình để forward biết nguồn cần bỏ; mọi khóa khoa học khác giữ nguyên.
before_cfg=Config(CFG_PATH).as_dict()
after_cfg=source_cfg.as_dict()
if {{k for k in before_cfg if before_cfg[k]!=after_cfg[k]}} != {{'experiment_name'}}:
    raise ValueError('Ablation thay cấu hình ngoài experiment_name')
EXP_NAME={experiment!r}
CFG_PATH=CFG_DIR/(EXP_NAME+'.yml')
source_cfg.dump_config(CFG_DIR,filename=CFG_PATH.name)
ABLATION_META={{'source':{args.source!r},'mode':'retrain','seed':{args.seed},
    'parent_notebook':{original.name!r},'parent_sha256':{hashlib.sha256(original.read_bytes()).hexdigest()!r},
    'patch':PATCH,'checks':PREFLIGHT,'sample_selection':'unchanged B3 dataset before masking',
    'mask_location':'model forward after loader augmentation, all periods',
    'masking_rule':'NaN historical group; masked mean excludes unavailable groups',
    'test_eval_mode':{'best_and_saved_epoch_only' if args.best_only_test else 'all_epochs'!r}}}
(OUT_DIR/'source_ablation.json').write_text(json.dumps(ABLATION_META,indent=2),encoding='utf-8')
print('Ablation preflight passed:',EXP_NAME)
'''
anchor='# %% Phần 5 -'
if text.count(anchor)!=1:
    raise RuntimeError('B3 structure changed')
text=text.replace(anchor,injection+'\n'+anchor)
if args.best_only_test:
    p6_old_loop = 'test_rows, test_min, per_basin_best = [], [], None\nfor e in EPOCHS + ["best"]:'
    p6_new_loop = 'TEST_TARGET_EPOCHS = [SAVED_EPOCH] if SAVED_EPOCH is not None else []\ntest_rows, test_min, per_basin_best = [], [], None\nfor e in TEST_TARGET_EPOCHS + ["best"]:'
    p6_old_chk = ('          ("Có test_metrics.csv cho mọi epoch + best", f"{TEST_EPOCHS[\'NSE trung vị test\'].notna().sum()} + 1",\n'
                  '           f"{len(EPOCHS)} + 1", TEST_EPOCHS["NSE trung vị test"].notna().sum() == len(EPOCHS)),')
    p6_new_chk = ('          ("Có test_metrics.csv cho epoch chọn + best", f"{TEST_EPOCHS[\'NSE trung vị test\'].notna().sum()} + 1",\n'
                  '           f"{len(TEST_TARGET_EPOCHS)} + 1", len(TEST_TARGET_EPOCHS) == 1 and TEST_EPOCHS["NSE trung vị test"].notna().sum() == 1),')
    p7_old_plot = '    ax.plot(CURVE["epoch"], CURVE[f"{metric} trung vị test"], "s-", ms=3, color="C3", label=lab_test)'
    p7_new_plot = '    ax.plot(CURVE["epoch"], CURVE[f"{metric} trung vị test"], "*", ms=9, color="C3", label=f"{lab_test} (best)")'
    for old_s, new_s in ((p6_old_loop, p6_new_loop), (p6_old_chk, p6_new_chk), (p7_old_plot, p7_new_plot)):
        if text.count(old_s) != 1:
            raise RuntimeError(f'Anchor count != 1 for best-only-test: {old_s[:60]}')
        text = text.replace(old_s, new_s)
proto_patch = "env['protocol']=dict(env['protocol'],test_every_epoch=False,test_eval_mode='best_and_saved_epoch_only')\n" if args.best_only_test else ""
text += f'''
# %% Phần 9 - Định danh output ablation và làm mới manifest
env['parent_notebook']=env['notebook']
{proto_patch}env.update(notebook={name!r},step='SourceAblation',source_ablation=ABLATION_META)
(OUT_DIR/'environment.json').write_text(json.dumps(env,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
files=sorted(p for directory in (RUN_DIR,OUT_DIR,CFG_DIR) for p in directory.rglob('*') if p.is_file() and p.name!='manifest.csv')
pd.DataFrame([{{'file':p.relative_to(WORK_DIR).as_posix(),'bytes':p.stat().st_size,'sha256':sha256(p)}} for p in files]).to_csv(OUT_DIR/'manifest.csv',index=False)
print('Source ablation completed:',{tag!r},{args.seed})
'''
compile(text,name,'exec')
(folder/(name+'.py')).write_text(text,encoding='utf-8')
stage=ROOT/'.cache/ablation-stage'/name
stage.mkdir(parents=True,exist_ok=True)
cells=[dict(cell_type='code',id=f'part-{i}',metadata={},source='# %% '+part,execution_count=None,outputs=[])
       for i,part in enumerate(text.split('# %% ')[1:],1)]
# All generated cells are source only; executed notebook is downloaded separately.
(stage/'notebook.ipynb').write_text(json.dumps(dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}},cells=cells),ensure_ascii=False),encoding='utf-8')
if args.owner and args.metadata:
    meta=json.loads(args.metadata.read_text(encoding='utf-8'))
    meta.pop('id_no',None)
    meta.update(id=args.owner+'/'+name.lower().replace('_','-'),title=name,code_file='notebook.ipynb',
                kernel_type='notebook',is_private=True,enable_gpu=True,enable_internet=True,machine_shape='NvidiaTeslaT4')
    meta['docker_image_pinning_type']='original'
    if args.reference_root:
        meta['kernel_sources']=[]
    (stage/'kernel-metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
print(stage)
