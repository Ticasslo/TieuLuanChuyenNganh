# Bổ sung chỉ số regression từ Output Evaluation Version 13.
# Kaggle: CPU, Internet Off; gắn Output 01_Evaluation_LamaHCEExt Version 13.
# Phần 1-4 đã chạy trên Kaggle Version 5; xem output tải về để kiểm chứng.
# Mục lục: 1. Kiểm Input; 2. Kiểm công thức; 3. Tính chỉ số;
# 4. Tổng hợp theo scope và seed, xuất bảng và manifest.

# %% Phần 1 - Kiểm nguồn và cấu trúc Output Evaluation V13
# Chỉ đọc artifact; chưa tính chỉ số và không ghi đè Output cũ.
from pathlib import Path
import csv
import hashlib
import platform
from collections import Counter

EXPECTED_HASHES = {
    'Evaluation_metrics.csv': '8fe82523bf5579207fafcc1af7f8b323b1c72220196dd321f143032f2fd9dfbd',
    'D/Evaluation_D_metrics.csv': 'a4ac6e3b5eea532d923342455a20b34a76c3a216904d2b93d7578ebad8189f38',
}
REQUIRED_COLUMNS = {'run', 'period', 'scenario', 'lead', 'seed', 'scope',
                    'basin_id', 'n', 'sse_model', 'obs_tss', 'NSE', 'NSE_status', 'KGE'}
ROW_KEY = ('run', 'period', 'scenario', 'lead', 'seed', 'scope', 'basin_id')

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

if Path('/kaggle/input').is_dir():
    candidates = sorted(Path('/kaggle/input').rglob('Evaluation_metrics.csv'))
else:
    # Dò từ thư mục làm việc hoặc vị trí script, không gắn cứng ổ đĩa người dùng.
    starts = [Path.cwd()]
    if '__file__' in globals():
        starts.append(Path(__file__).resolve().parent)
    roots = {p for start in starts for p in (start, *start.parents)
             if (p / 'Workspace/06_Evaluation').is_dir()}
    candidates = sorted({p for root in roots for p in
        (root / 'Workspace/06_Evaluation/01_Evaluation_LamaHCEExt/downloads/Evaluation_V13').rglob('Evaluation_metrics.csv')})
if len(candidates) != 1:
    raise RuntimeError(f'Cần đúng một Output Evaluation V13, thấy {len(candidates)} bảng chính. Gắn đúng Version 13 và bỏ Input trùng.')
INPUT_ROOT = candidates[0].parent
print('Python:', platform.python_version())
print('Nguồn:', INPUT_ROOT)
print('Đơn vị theo hợp đồng nguồn: mm/ngày. Chưa tính chỉ số bổ sung.')

INPUT_AUDIT = []
for relative, expected in EXPECTED_HASHES.items():
    path = INPUT_ROOT / relative
    if not path.is_file():
        raise FileNotFoundError(f'Thiếu artifact đã đối chiếu: {relative}')
    actual = digest(path)
    if actual != expected:
        raise RuntimeError(f'Checksum khác bản V13 đã đối chiếu: {relative}. Không tự thay hash; kiểm lại nguồn trước.')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'{relative}: thiếu cột {sorted(missing)}')
        keys, counts, runs, basins = set(), Counter(), set(), set()
        for row in reader:
            key = tuple(row[k] for k in ROW_KEY)
            if key in keys:
                raise ValueError(f'{relative}: trùng khóa {key}')
            keys.add(key)
            runs.add(row['run'])
            basins.add(row['basin_id'])
            counts[(row['period'], row['scenario'], row['lead'], row['scope'])] += 1
    if not keys:
        raise ValueError(f'{relative}: bảng rỗng')
    INPUT_AUDIT.append({'file': relative, 'sha256': actual, 'rows': len(keys), 'runs': len(runs), 'basins': len(basins)})
    print(f'\n{relative}: hash khớp; {len(keys):,} dòng; {len(runs)} run; {len(basins)} lưu vực')
    for key, count in sorted(counts.items()):
        print('  period/scenario/lead/scope:', key, '| rows:', count)

checks = INPUT_ROOT / 'Evaluation_checks.csv'
if not checks.is_file():
    raise FileNotFoundError('Thiếu Evaluation_checks.csv')
with checks.open(encoding='utf-8-sig', newline='') as stream:
    reader = csv.DictReader(stream)
    if not {'case', 'passed'} <= set(reader.fieldnames or []):
        raise ValueError('Bảng checks sai cấu trúc')
    rows = list(reader)
if not rows or any(row['passed'].strip().lower() != 'true' for row in rows):
    raise ValueError('Checks nguồn rỗng hoặc có ca chưa đạt; kiểm lại Output trước.')
print(f'\nChecks nguồn ghi nhận: {len(rows)}/{len(rows)} đạt. Đây không thay thế kiểm thử chỉ số mới.')
for partition in ('H', 'C2_scenarios'):
    folder = INPUT_ROOT / partition
    tables = sorted(p.relative_to(INPUT_ROOT).as_posix() for p in folder.rglob('*.csv')) if folder.is_dir() else []
    print(f'\n{partition}: {len(tables)} bảng; chưa kiểm schema/đủ thống kê.')
    for name in (name for name in tables if 'metrics' in Path(name).stem.lower()):
        print(' ', name)
print('\nHoàn tất Phần 1: Input đã đối chiếu.')

# %% Phần 2 - Công thức và kiểm chứng độc lập
# Các chuỗi dưới đây chỉ kiểm thử hàm tính, không phải kết quả nghiên cứu.
import math
import numpy as np
import pandas as pd

def regression_errors(n, sse, tss):
    if not np.isfinite(n) or n < 0 or n != int(n):
        raise ValueError('Số mẫu phải là số nguyên không âm')
    if n == 0:
        return (math.nan, math.nan, 'no_valid_pairs', 'no_valid_pairs')
    if not np.isfinite(sse) or not np.isfinite(tss) or min(sse, tss) < 0:
        raise ValueError('SSE/TSS phải hữu hạn và không âm khi có mẫu')
    return (math.sqrt(sse / n), math.sqrt(sse / tss) if tss > 0 else math.nan,
            'ok', 'ok' if tss > 0 else 'obs_zero_variance')

METRIC_TESTS = []
for label, obs, sim, expected_rmse in (
    ('perfect', [1, 2, 3], [1, 2, 3], 0),
    ('fixed_bias', [1, 2, 3], [2, 3, 4], 1),
    ('constant_obs', [2, 2, 2], [1, 2, 3], math.sqrt(2/3)),
    ('missing_pair', [1, math.nan, 3], [2, 2, 4], 1),
    ('empty', [], [], math.nan),
):
    obs, sim = np.asarray(obs, dtype=np.float64), np.asarray(sim, dtype=np.float64)
    valid = np.isfinite(obs) & np.isfinite(sim)
    obs, sim = obs[valid], sim[valid]
    n = len(obs)
    sse = float(np.sum((sim-obs)**2)) if n else math.nan
    tss = float(np.sum((obs-obs.mean())**2)) if n else math.nan
    rmse, nrmse, rs, ns = regression_errors(n, sse, tss)
    if n:
        if not math.isclose(rmse, expected_rmse, rel_tol=1e-10, abs_tol=1e-10):
            raise AssertionError(label)
        if tss > 0:
            direct = np.sqrt(np.mean((sim-obs)**2)) / np.std(obs, ddof=0)
            if not math.isclose(nrmse, direct, rel_tol=1e-10, abs_tol=1e-10):
                raise AssertionError(label + ': normalization')
            if not math.isclose(nrmse*nrmse, 1-(1-sse/tss), rel_tol=1e-10, abs_tol=1e-10):
                raise AssertionError(label + ': NSE identity')
        elif not (math.isnan(nrmse) and ns == 'obs_zero_variance'):
            raise AssertionError(label + ': zero variance')
    elif not (math.isnan(rmse) and math.isnan(nrmse) and rs == ns == 'no_valid_pairs'):
        raise AssertionError(label + ': empty')
    METRIC_TESTS.append({'case': label, 'passed': True})
for args in ((-1, 1, 1), (1.5, 1, 1), (1, -1, 1), (1, 1, -1), (1, math.nan, 1)):
    try:
        regression_errors(*args)
    except ValueError:
        METRIC_TESTS.append({'case': 'reject_' + str(args), 'passed': True})
    else:
        raise AssertionError('Không từ chối thống kê không hợp lệ')
# Kiểm tổng hợp: trung vị mỗi seed lần lượt là 2, 5, 8.
probe = np.array([[1, 2, 100], [4, 5, 200], [7, 8, 300]], dtype=float)
medians = np.median(probe, axis=1)
if medians.mean() != 5 or medians.std(ddof=1) != 3:
    raise AssertionError('Sai thứ tự tổng hợp hoặc ddof')
METRIC_TESTS.append({'case': 'median_then_mean_sample_sd', 'passed': True})
print(pd.DataFrame(METRIC_TESTS).to_string(index=False))
print('Phần 2 đạt:', len(METRIC_TESTS), 'kiểm tra; chưa tính kết quả thực nghiệm.')

# %% Phần 3 - Tính RMSE và NRMSE theo lưu vực từ thống kê đã lưu
# Giữ nguyên scope, kỳ, lead và seed; không gộp các phân vùng.
import json
TABLE_PATHS = [INPUT_ROOT / 'Evaluation_metrics.csv', INPUT_ROOT / 'D/Evaluation_D_metrics.csv']
TABLE_PATHS += [INPUT_ROOT / f'H/Evaluation_H_metrics_lead{k}.csv' for k in range(1, 8)]
TABLE_PATHS += [INPUT_ROOT / f'C2_scenarios/Evaluation_C2_scenarios_metrics_{s}.csv'
                for s in ('S0', 'S1_Q1', 'S1_Q3', 'S1_Q7', 'S2', 'S3', 'S4')]
OUTPUT_ROOT = (Path('/kaggle/working') if Path('/kaggle/working').is_dir()
               else Path('.cache/regression-metrics-local')) / 'regression_metrics_output'
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
TABLE_AUDIT, REGRESSION_TABLES = [], []
for path in TABLE_PATHS:
    if not path.is_file():
        raise FileNotFoundError(f'Thiếu phân vùng bắt buộc: {path.name}')
    frame = pd.read_csv(path, dtype={'run': str, 'basin_id': str})
    if not REQUIRED_COLUMNS <= set(frame.columns) or frame.empty:
        raise ValueError(f'Schema/rỗng: {path.name}')
    if frame.duplicated(list(ROW_KEY)).any():
        raise ValueError(f'Trùng khóa: {path.name}')
    n = frame['n'].to_numpy(dtype=np.float64)
    sse = frame['sse_model'].to_numpy(dtype=np.float64)
    tss = frame['obs_tss'].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(n) & (n >= 0) & (n == np.floor(n))):
        raise ValueError(f'n sai: {path.name}')
    has = n > 0
    if not np.all(np.isfinite(sse[has]) & np.isfinite(tss[has]) & (sse[has] >= 0) & (tss[has] >= 0)):
        raise ValueError(f'SSE/TSS sai: {path.name}')
    ok = has & (tss > 0)
    rmse, nrmse = np.full(len(frame), np.nan), np.full(len(frame), np.nan)
    rmse[has] = np.sqrt(sse[has] / n[has])
    nrmse[ok] = np.sqrt(sse[ok] / tss[ok])
    if not np.array_equal(frame['NSE_status'].eq('ok').to_numpy(), ok):
        raise ValueError(f'Trạng thái NSE không khớp thống kê: {path.name}')
    if not np.allclose(nrmse[ok] ** 2, 1-frame.loc[ok, 'NSE'].to_numpy(), rtol=1e-10, atol=1e-10):
        raise AssertionError(f'NRMSE/NSE không khớp: {path.name}')
    frame['RMSE'] = rmse
    frame['NRMSE_sigma'] = nrmse
    frame['RMSE_status'] = np.where(has, 'ok', 'no_valid_pairs')
    frame['NRMSE_sigma_status'] = np.where(ok, 'ok', np.where(has, 'obs_zero_variance', 'no_valid_pairs'))
    relative = path.relative_to(INPUT_ROOT).as_posix()
    frame['source_table'] = relative
    REGRESSION_TABLES.append(frame)
    target = OUTPUT_ROOT / path.relative_to(INPUT_ROOT)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False, encoding='utf-8-sig')
    TABLE_AUDIT.append({'source_table': relative, 'sha256': digest(path), 'rows': len(frame),
                        'finite_RMSE': int(has.sum()), 'finite_NRMSE_sigma': int(ok.sum()),
                        'identity_max_abs_error': float(np.max(np.abs(nrmse[ok]**2-(1-frame.loc[ok,'NSE'])))) if ok.any() else None})
pd.DataFrame(TABLE_AUDIT).to_csv(OUTPUT_ROOT/'input_audit.csv', index=False)
pd.DataFrame(METRIC_TESTS).to_csv(OUTPUT_ROOT/'metric_checks.csv', index=False)
PROTOCOL = {'source':'Evaluation V13', 'unit':'mm/day', 'normalization':'observed population standard deviation on the same evaluation dates',
            'ddof_obs':0,'undefined_denominator':'NaN, no epsilon','training_runs':0,
            'scope':'Inherited unchanged per source row; no pooling across scopes or leads',
            'numpy':np.__version__, 'pandas':pd.__version__, 'python':platform.python_version()}
(OUTPUT_ROOT/'protocol.json').write_text(json.dumps(PROTOCOL,ensure_ascii=False,indent=2),encoding='utf-8')
pd.DataFrame([{'file':p.relative_to(OUTPUT_ROOT).as_posix(),'sha256':digest(p)}
              for p in sorted(OUTPUT_ROOT.rglob('*')) if p.is_file() and p.name!='manifest.csv']).to_csv(OUTPUT_ROOT/'manifest.csv',index=False)
print(pd.DataFrame(TABLE_AUDIT).to_string(index=False))
print('Phần 3: đã xuất',len(TABLE_AUDIT),'bảng. Chưa tổng hợp mean ± SD qua seed.')

# %% Phần 4 - Tổng hợp từng run và ba seed
# Không biến đổi NSE đã tổng hợp thành NRMSE; mỗi metric lấy trung vị riêng.
import re
SEED_ROWS = []
GROUP_KEYS = ['source_table','period','scenario','lead','scope','run','seed']
for frame in REGRESSION_TABLES:
    for key, block in frame.groupby(GROUP_KEYS,dropna=False,sort=True):
        context = dict(zip(GROUP_KEYS,key))
        seed = context['seed']
        match = re.search(r'_seed_?(111|222|333)$',context['run'])
        if pd.notna(seed):
            if not match or int(match.group(1)) != int(seed):
                raise ValueError('Tên run/seed chưa khớp: '+str(context))
            family = context['run'][:match.start()]
        else:
            if match:
                raise ValueError('Thiếu metadata seed: '+context['run'])
            family = context['run']
        for metric in ('NSE','KGE','PNSE','RMSE','NRMSE_sigma'):
            valid = np.isfinite(block[metric].to_numpy(dtype=float))
            SEED_ROWS.append(dict(**context,family=family,metric=metric,
                total_basins=len(block),finite_basins=int(valid.sum()),
                valid_pairs=int(block['n'].sum()),
                median=float(block.loc[valid,metric].median()) if valid.any() else math.nan))
SEED_SCORES=pd.DataFrame(SEED_ROWS)
FAMILY_KEYS=['source_table','period','scenario','lead','scope','family','metric']
FAMILY_ROWS=[]
for key,block in SEED_SCORES.groupby(FAMILY_KEYS,dropna=False,sort=True):
    seeded=block['seed'].notna()
    if seeded.any():
        if not seeded.all() or len(block)!=3 or set(block['seed'])!={111,222,333}:
            raise ValueError('Không đủ đúng ba seed: '+str(key))
    elif len(block)!=1:
        raise ValueError('Gộp nhầm các run không có seed: '+str(key))
    values=block['median'].to_numpy(dtype=float)
    valid=np.isfinite(values)
    # Không tổng hợp ít seed hơn giao thức khi một seed không có chỉ số.
    complete=bool(valid.all())
    FAMILY_ROWS.append(dict(zip(FAMILY_KEYS,key)) | {
        'n_runs':len(block),'n_finite_runs':int(valid.sum()),
        'mean_of_basin_medians':float(values.mean()) if complete else math.nan,
        'sd_of_basin_medians':float(values.std(ddof=1)) if complete and len(values)>1 else math.nan,
        'finite_basins_min':int(block['finite_basins'].min()),
        'finite_basins_max':int(block['finite_basins'].max()),
        'valid_pairs_min':int(block['valid_pairs'].min()),
        'valid_pairs_max':int(block['valid_pairs'].max()),
        'status':'ok' if complete else 'undefined_metric_in_run'})
FAMILY_SCORES=pd.DataFrame(FAMILY_ROWS)
SEED_SCORES.to_csv(OUTPUT_ROOT/'regression_seed_scores.csv',index=False,encoding='utf-8-sig')
FAMILY_SCORES.to_csv(OUTPUT_ROOT/'regression_family_scores.csv',index=False,encoding='utf-8-sig')
PROTOCOL.update(aggregation='Basin median per run, then mean and sample SD across seeds 111/222/333; singleton SD undefined',
                separate_keys=FAMILY_KEYS,undefined_seed='No partial-seed mean')
(OUTPUT_ROOT/'protocol.json').write_text(json.dumps(PROTOCOL,ensure_ascii=False,indent=2),encoding='utf-8')
pd.DataFrame([{'file':p.relative_to(OUTPUT_ROOT).as_posix(),'sha256':digest(p)}
              for p in sorted(OUTPUT_ROOT.rglob('*')) if p.is_file() and p.name!='manifest.csv']).to_csv(OUTPUT_ROOT/'manifest.csv',index=False)
preview=FAMILY_SCORES[(FAMILY_SCORES.source_table=='Evaluation_metrics.csv') &
    (FAMILY_SCORES.scope=='common_source_all') & FAMILY_SCORES.family.eq('SF_lstm_L2_x1_lr1e-3_C2')]
print(preview[['family','metric','mean_of_basin_medians','sd_of_basin_medians','n_runs']].to_string(index=False))
print('Phần 4:',len(SEED_SCORES),'dòng theo run;',len(FAMILY_SCORES),'dòng tổng hợp. Không thay đổi báo cáo.')
