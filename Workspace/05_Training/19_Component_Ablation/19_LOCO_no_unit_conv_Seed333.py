# %% Phần 0 - Khôi phục tham chiếu B2 đã kiểm SHA-256
import base64, zlib, json, hashlib
from pathlib import Path
REFERENCE_ROOT = Path('/kaggle/working/ablation_reference')
bundle = json.loads(zlib.decompress(base64.b64decode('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')))
for relative, item in bundle.items():
    path = (REFERENCE_ROOT / relative).resolve()
    if not path.is_relative_to(REFERENCE_ROOT.resolve()):
        raise ValueError('Invalid bundled path')
    raw = base64.b64decode(item['base64'])
    if hashlib.sha256(raw).hexdigest() != item['sha256']:
        raise ValueError('Reference bundle corrupted')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
print('Verified B2 reference bundle:', len(bundle), 'files, seed', 333)

# B3 P10S12 - che theo nguồn khi train, p_step=0.1, p_sequence=0.12, seed 333.
# GPU T4, Internet On. Gắn đủ ba Input dưới đây bằng Add Input trên Kaggle:
# 1. Dataset hunhngcthng/lamah-ce-ext.
# 2. Output 01_B2_LamaHCEExt_DataLoader - bản T4 đạt 57 + 4 ca, cùng Output đã dùng cho B2.
# 3. Output 06_B2_LamaHCEExt_Train_Seed333 - Version 1.
# Gắn nguyên Output notebook nguồn; mã tự đọc các tệp từ manifest.
# Output run này: /kaggle/working/b3_output, /kaggle/working/b3_runs, /kaggle/working/b3_configs.
# Mục lục: 1 môi trường; 2 config B2; 3 dựng Q; 4 config/mẫu/scaler/probe che; 5 train; 6 checkpoint/test; 7 hình; 8 manifest.
# %% Phần 1 - Cài thư viện NeuralHydrology từ fork của nhóm, kiểm môi trường
# Dùng commit B2 đã kiểm; B3 chỉ đổi cấu hình che; kiểm T4 đã Save trước khi cài và chạy.
import importlib
import importlib.metadata as md
import json
import hashlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
from IPython.display import HTML, display

NH_REPO = "https://github.com/Ticasslo/neuralhydrology.git"
NH_COMMIT = "2ccaa147a6ec87d0f56fa3e2f11b1bf38079253f"   # Cùng commit B2, không đổi mã thư viện
CHECK_LIBS = ["numpy", "pandas", "xarray", "torch", "scipy", "numba", "ruamel.yaml", "matplotlib", "tensorboard", "tqdm"]
NH_MODULES = ["neuralhydrology.nh_run", "neuralhydrology.training.logger", "neuralhydrology.datautils.gpu_loader",
              "neuralhydrology.evaluation.tester", "neuralhydrology.modelzoo.sequential_forecast_lstm"]
TORCH_A4 = "2.11.0+cu128"                # torch của A4, B0 (ảnh Kaggle 10/2026); khác thì chỉ cảnh báo

RUN_SEED = 333                           # 111 là hạt giống của tác giả (config.yml); 222, 333 như A4, B0, B1a
assert RUN_SEED in (111, 222, 333), "RUN_SEED phải là 111, 222 hoặc 333"

MASK_LEVEL = 'P10S12'
P_STEP = 0.1
P_SEQUENCE = 0.12

IS_KAGGLE = Path("/kaggle/working").exists()
WORK_DIR = Path("/kaggle/working") if IS_KAGGLE else Path("b3_work")
OUT_DIR = WORK_DIR / "b3_output"        # bảng, hình, tóm tắt, môi trường (Phần 5-8); thư mục run ở b3_runs/
WORK_DIR.mkdir(parents=True, exist_ok=True)


def installed_versions(libs):
    # Phiên bản đang cài trên đĩa (không phụ thuộc thứ đã nạp vào bộ nhớ).
    out = {}
    for lib in libs:
        try:
            out[lib] = md.version(lib)
        except md.PackageNotFoundError:
            out[lib] = None
    return out


def mem_gb(key):
    # Đọc /proc/meminfo (kB) => GB.
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1]) / 1024 ** 2
    return None


def show(title, df):
    display(HTML(f"<h4 style='margin:12px 0 4px'>{title}</h4>"))
    display(df.style.hide(axis="index"))


if any(name=='neuralhydrology' or name.startswith('neuralhydrology.') for name in sys.modules):
    raise RuntimeError('Cần phiên sạch trước khi cài B3.')

def b2_run_t4_gate():
    # B2 - Cổng kiểm trên Kaggle T4 trước khi gộp vào research.
    # Chạy nguyên tệp trong một cell tạm, hoặc python B2_T4_Check.py.
    # Không huấn luyện B2 chính thức; kiểm thư viện bằng dữ liệu fixture của repo.
    import hashlib
    import importlib.util
    import json
    import os
    from pathlib import Path
    import platform
    import subprocess
    import sys
    import tempfile
    import xml.etree.ElementTree as ET

    import torch

    NH_REPO = 'https://github.com/Ticasslo/neuralhydrology.git'
    NH_COMMIT = '2ccaa147a6ec87d0f56fa3e2f11b1bf38079253f'
    WORK = Path('/kaggle/working')
    if not WORK.is_dir() or not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Cần Kaggle T4, Internet On; đây không phải kiểm CPU hoặc huấn luyện B2 chính thức.')
    if importlib.util.find_spec('pytest') is None:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pytest'], check=True)

    OUT = WORK / 'b2_t4_check'
    OUT.mkdir(exist_ok=True)
    if (OUT / 'B2_t4_check.json').exists():
        raise RuntimeError('Đã có kết quả T4 trong phiên này; dùng phiên sạch để tránh trộn bằng chứng.')
    checkout = Path(tempfile.mkdtemp(prefix='library_', dir=OUT))
    subprocess.run(['git', 'clone', '--no-checkout', NH_REPO, str(checkout)], check=True)
    subprocess.run(['git', '-C', str(checkout), 'checkout', '--detach', NH_COMMIT], check=True)
    actual_commit = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
    if actual_commit != NH_COMMIT:
        raise RuntimeError('Source checkout khác commit B2 đã pin.')

    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', PYTHONUNBUFFERED='1', PYTHONPATH=str(checkout))


    def run_tests(name, args, expected):
        report = OUT / f'{name}.xml'
        log = OUT / f'{name}.log'
        command = [sys.executable, '-m', 'pytest', *args, '-q', '-p', 'no:cacheprovider',
                   '--basetemp', str(OUT / f'tmp_{name}'), '--junitxml', str(report)]
        with log.open('w', encoding='utf-8') as fp:
            process = subprocess.Popen(command, cwd=checkout, env=env, stdout=fp, stderr=subprocess.STDOUT)
            while True:
                try:
                    process.wait(timeout=45)
                    break
                except subprocess.TimeoutExpired:
                    print(f'{name}: đang chạy; log {log.name}', flush=True)
        print(log.read_text(encoding='utf-8', errors='replace')[-4000:])
        if process.returncode or not report.is_file():
            raise RuntimeError(f'{name} không đạt; giữ log và XML để đối chiếu.')
        suites = ET.parse(report).getroot()
        nodes = [suites] if suites.tag == 'testsuite' else list(suites.iter('testsuite'))
        counts = {key: sum(int(node.get(key, 0)) for node in nodes)
                  for key in ('tests', 'failures', 'errors', 'skipped')}
        if counts != dict(tests=expected, failures=0, errors=0, skipped=0):
            raise RuntimeError(f'{name}: cần đủ {expected} kiểm không skip, thực tế {counts}')
        return counts


    # B2 có 14 kiểm kể cả CUDA; sequential_forecast có đủ 43 kiểm.
    results = {'b2_and_cores': run_tests('b2_and_cores',
        ['test/test_b2_source_inputs.py', 'test/test_sequential_forecast.py'], 57)}

    # Fixture mặc định của bốn kiểm dài dùng CPU. Chỉ đổi bản clone tạm sang cuda:0,
    # để bốn phép so DataLoader/GpuBatchLoader chạy huấn luyện và evaluation thật trên T4.
    config_path = checkout / 'test/test_configs/daily_regression.test.yml'
    original = config_path.read_bytes()
    text = original.decode('utf-8')
    if text.count('device: cpu') != 1:
        raise RuntimeError('Config fixture đã thay đổi, cần rà lại trước khi đặt CUDA.')
    try:
        config_path.write_text(text.replace('device: cpu', 'device: cuda:0'), encoding='utf-8')
        results['four_training_cuda'] = run_tests('four_training_cuda',
            ['test/test_gpu_loader.py', '-k', 'training_and_evaluation_identical'], 4)
    finally:
        config_path.write_bytes(original)

    result = {'complete': True, 'library_commit': actual_commit, 'device': torch.cuda.get_device_name(0),
              'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda,
              'results': results, 'long_training_fixture_device': 'cuda:0',
              'fixture_config_restored': config_path.read_bytes() == original,
              'official_B2_training_started': False, 'research_merged': False}
    (OUT / 'B2_t4_check.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    files = sorted(p for p in OUT.iterdir() if p.is_file() and p.name != 'manifest.json')
    (OUT / 'manifest.json').write_text(json.dumps([
        {'file': p.name, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in files], indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print('Đã kiểm T4; gửi B2_t4_check.json, manifest.json và hai log/XML để rà trước khi gộp research.')
    return result
B2_CURRENT_GATE=b2_run_t4_gate()
for _tmp_item in (WORK_DIR/'b2_t4_check').glob('*'):
    if _tmp_item.is_dir() and (_tmp_item.name.startswith('library_') or _tmp_item.name.startswith('tmp_')):
        shutil.rmtree(_tmp_item, ignore_errors=True)

# Output thật của Phần 9.3 notebook Setup B2 đã Save Version trên T4.
import xml.etree.ElementTree as ET
T4_INPUT=Path(os.environ.get('B3_INPUT_ROOT','/kaggle/input' if IS_KAGGLE else '.'))
t4_paths=set(T4_INPUT.rglob('B2_t4_check.json')) if T4_INPUT.exists() else set()
if (WORK_DIR/'b2_t4_check/B2_t4_check.json').is_file():
    t4_paths.add(WORK_DIR/'b2_t4_check/B2_t4_check.json')
t4_paths=[(WORK_DIR/'b2_t4_check/B2_t4_check.json').resolve()]
if len(t4_paths)!=1:
    raise RuntimeError('CHỜ KIỂM T4: gắn Output notebook Setup B2 đã chạy Phần 9.3 trên T4; '
                       f'cần đúng một B2_t4_check.json, thấy {len(t4_paths)}. Không bắt đầu huấn luyện.')
T4_REPORT_PATH=t4_paths[0]
T4_REPORT=json.loads(T4_REPORT_PATH.read_text(encoding='utf-8'))
T4_MANIFEST_PATH=T4_REPORT_PATH.parent/'manifest.json'
t4_manifest=json.loads(T4_MANIFEST_PATH.read_text(encoding='utf-8'))
known={row['file']:row['sha256'] for row in t4_manifest}
required={'B2_t4_check.json','b2_and_cores.xml','b2_and_cores.log','four_training_cuda.xml','four_training_cuda.log'}
if len(known)!=len(t4_manifest) or not required.issubset(known):
    raise ValueError('Manifest kiểm T4 thiếu tệp hoặc trùng tên.')
for name,digest in known.items():
    p=(T4_REPORT_PATH.parent/name).resolve()
    if Path(name).is_absolute() or not p.is_relative_to(T4_REPORT_PATH.parent):
        raise ValueError('Đường dẫn manifest T4 ra ngoài nguồn.')
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
        raise ValueError(f'Output T4 sai hash: {name}')
if (T4_REPORT.get('complete') is not True or T4_REPORT.get('library_commit')!=NH_COMMIT
        or 'T4' not in T4_REPORT.get('device','') or T4_REPORT.get('fixture_config_restored') is not True
        or T4_REPORT.get('long_training_fixture_device')!='cuda:0'
        or T4_REPORT.get('python')!=platform.python_version()
        or T4_REPORT.get('torch')!=md.version('torch')):
    raise ValueError('Kiểm T4 chưa đạt hoặc khác commit/Python/PyTorch của phiên train.')
for name,expected in [('b2_and_cores',57),('four_training_cuda',4)]:
    needed=dict(tests=expected,failures=0,errors=0,skipped=0)
    tree=ET.parse(T4_REPORT_PATH.parent/f'{name}.xml').getroot()
    suites=[tree] if tree.tag=='testsuite' else list(tree.iter('testsuite'))
    counts={key:sum(int(node.get(key,0)) for node in suites) for key in needed}
    if T4_REPORT.get('results',{}).get(name)!=needed or counts!=needed:
        raise ValueError(f'Kiểm T4 {name} thiếu ca, skip hoặc không đạt: {counts}')
print('Kiểm T4 đã đạt đúng commit, đủ 57 + 4 ca không skip; tiếp tục chuẩn bị seed',RUN_SEED)

before = installed_versions(CHECK_LIBS)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", f"git+{NH_REPO}@{NH_COMMIT}"], check=True)
after = installed_versions(CHECK_LIBS)
importlib.invalidate_caches()  # để tiến trình đang chạy thấy gói vừa cài

# Xác nhận pip cài đúng commit (pip ghi nguồn cài vào direct_url.json)
direct = json.loads(md.distribution("neuralhydrology").read_text("direct_url.json") or "{}")
installed_commit = direct.get("vcs_info", {}).get("commit_id")
changed = [k for k in CHECK_LIBS if before[k] != after[k]]
show("Thư viện (sau khi cài fork)", pd.DataFrame({
    "Thư viện": ["neuralhydrology"] + CHECK_LIBS,
    "Phiên bản": [f"{md.version('neuralhydrology')} (commit {installed_commit[:7] if installed_commit else '?'})"]
                 + [after[k] or "THIẾU" for k in CHECK_LIBS],
    "pip đổi?": [""] + [f"từ {before[k]}" if k in changed else "" for k in CHECK_LIBS]}))

import torch  # nạp sau khi cài để in đúng thiết bị

n_gpu = torch.cuda.device_count()
gpus = [f"{i}: {torch.cuda.get_device_name(i)} (cc {'.'.join(map(str, torch.cuda.get_device_capability(i)))}, "
        f"{torch.cuda.get_device_properties(i).total_memory / 1024 ** 3:.1f} GB)" for i in range(n_gpu)]
build_date = Path("/etc/build_date").read_text().strip() if Path("/etc/build_date").exists() else "không có"
ENV = {
    "Python": platform.python_version(),
    "torch / CUDA của torch": f"{torch.__version__} / {torch.version.cuda}",
    "cuDNN": torch.backends.cudnn.version(),
    "Số GPU": n_gpu,
    "GPU": "; ".join(gpus) or "không có GPU",
    "Số CPU": os.cpu_count(),
    "RAM tổng / còn trống (GB)": f"{mem_gb('MemTotal'):.1f} / {mem_gb('MemAvailable'):.1f}",
    "Đĩa trống ở WORK_DIR (GB)": f"{shutil.disk_usage(WORK_DIR).free / 1024 ** 3:.1f}",
    "Ngày dựng ảnh Kaggle": build_date,
}
show("Môi trường", pd.DataFrame({"Mục": list(ENV), "Giá trị": [str(v) for v in ENV.values()]}))

# Thử nạp các module sẽ dùng: nh_run (huấn luyện), logger (cần tensorboard), bộ nạp trên GPU, tester (chấm test
# 30 epoch ở Phần 6), mô hình SeqLSTM
import_ok = {}
for mod in NH_MODULES:
    try:
        importlib.import_module(mod)
        import_ok[mod] = "ĐẠT"
    except Exception as e:  # in lỗi thật để biết thiếu gì
        import_ok[mod] = f"LỖI: {type(e).__name__}: {e}"

from neuralhydrology.utils.config import Config

checks = {
    "Cài đúng commit B3 đã gộp research": installed_commit == NH_COMMIT,
    "pip không đổi thư viện có sẵn": not changed,
    "Có GPU T4 (dùng GPU 0)": n_gpu >= 1 and "T4" in gpus[0],
    "Có tensorboard": after["tensorboard"] is not None,
    **{f"Nạp {m.split('.')[-1]}": v == "ĐẠT" for m, v in import_ok.items()},
    "Config có khóa data_on_gpu": isinstance(getattr(Config, "data_on_gpu", None), property),
}
show("Điều kiện", pd.DataFrame({"Điều kiện": list(checks), "Đạt": ["ĐẠT" if v else "KHÔNG" for v in checks.values()]}))
for mod, v in import_ok.items():
    if v != "ĐẠT":
        print(f"{mod}: {v}")

if torch.__version__ != TORCH_A4:
    print(f"Cảnh báo: torch {torch.__version__} khác bản của A4, B0 ({TORCH_A4}) - ảnh Kaggle đã đổi; ghi lại khi so sánh.")
if changed:
    print("Cảnh báo: pip đã đổi thư viện có sẵn - huấn luyện chạy ở tiến trình mới nên dùng bản mới; ghi lại khi so sánh.")
# Save & Run All không dừng ở dòng in => lỗi phải raise để không tốn giờ GPU cho các Phần sau
if not all(v for k, v in checks.items() if k != "pip không đổi thư viện có sẵn"):
    raise RuntimeError("Phần 1 CHƯA đạt (dòng KHÔNG ở bảng Điều kiện) - dừng notebook")
print(f"=> Đạt. Hạt giống {RUN_SEED}. Chạy Phần 2.")




# %% Phần 2 - Tìm dữ liệu, danh sách lưu vực, config tác giả của run SeqLSTM có Q
# Chỉ đọc, như B0 Phần 2: tìm dữ liệu và kết quả tác giả trong Input, đọc config.yml của run SeqLSTM có Q nhúng đơn giản,
# kiểm đúng run bằng các siêu tham số, rồi xếp mọi khóa config vào 3 nhóm: giữ nguyên / đổi ở Phần 4 / bỏ.
# Khác B0: hindcast_inputs và dynamic_inputs cùng đổi ở Phần 4 (qmean => qmean_mmd, qmax_mmd tại cùng vị trí). dynamic_inputs là
# danh sách cột bộ nạp đọc vào bộ nhớ (basedataset.py dòng 350-353, 575-586); hindcast_inputs, forecast_inputs chỉ lấy lại
# từ các cột đó (dòng 172-176), thư viện không tự dựng dynamic_inputs (config.py dòng 360-362 ở f229e02) => phải đổi cả hai danh sách.
# Kiểm dynamic_inputs của tác giả = hindcast_inputs + forecast_inputs. Tên cột mới phải nằm ngoài _VALID_TARGETS của
# bộ nạp (lamah.py dòng 18, 122-135): tên trong danh sách đó bị đọc lại từ D_gauges thay vì tệp khí tượng.
# Chạy sau Phần 1 trong cùng phiên để dùng đúng seed và thư viện đã kiểm.
import os
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import HTML, display
from ruamel.yaml import YAML

from neuralhydrology.datasetzoo.lamah import _VALID_TARGETS

IS_KAGGLE = Path("/kaggle/working").exists()
SEARCH_ROOT = Path(os.environ.get("LAMAH_ROOT", "/kaggle/input" if IS_KAGGLE else "."))
WORK_DIR = Path("/kaggle/working") if IS_KAGGLE else Path("b3_work")
AUTHOR_RUN_REL = ("Sequential_Forecast_LSTM/Sequential_Forecast_LSTM_with_q/"
                  "Sequential_Forecast_LSTM_RA_with_q_Simple_Embedding")
N_BASINS = 451
Q_OLD = "qmean"                          # cột Q quá khứ của tác giả (m³/s)
Q_NEW = ["qmean_m3s", "qmax_m3s"]        # LOCO no_unit_conv: giữ Q quá khứ ở m³/s
Q_USE = ["qmean_m3s", "qmax_m3s"]        # nhãn qmax vẫn giữ mm/ngày theo config tác giả
# Giá trị phải có trong config tác giả (như B0 Phần 2) - lệch là đọc nhầm run
EXPECTED = {"model": "sequential_forecast_lstm", "seed": 111, "hidden_size": 128, "batch_size": 256, "epochs": 30,
            "learning_rate": 0.001, "output_dropout": 0.3, "seq_length": 365, "forecast_seq_length": 1,
            "early_stopping_patience": 5, "early_stopping_min_delta": 0.005, "early_stopping_metric": "NSE",
            "loss": "NSE", "clip_gradient_norm": 1, "target_variables": ["qmax"]}
# Khóa đổi ở Phần 4: 12 khóa của B0 (đường dẫn, thiết bị, số tiến trình đọc, thanh tiến độ, hạt giống, tên run, giao thức
# 30 epoch, dữ liệu sẵn trên GPU) + 2 danh sách biến; khóa bỏ như B0
KEYS_CHANGE = ["data_dir", "run_dir", "train_basin_file", "validation_basin_file", "test_basin_file",
               "device", "num_workers", "verbose", "seed", "experiment_name", "early_stopping_patience", "data_on_gpu",
               "hindcast_inputs", "dynamic_inputs"]
KEYS_DROP = ["commit_hash", "package_version", "number_of_basins", "train_dir", "img_log_dir"]


def show(title, df):
    display(HTML(f"<h4 style='margin:12px 0 4px'>{title}</h4>"))
    display(df.style.hide(axis="index"))


def find_dir(root, name):
    # Thư mục duy nhất tên `name` dưới `root`; báo lỗi rõ nếu không có hoặc có nhiều.
    hits = sorted(p for p in root.rglob(name) if p.is_dir())
    if len(hits) != 1:
        raise FileNotFoundError(f"Cần đúng 1 thư mục '{name}' dưới {root}, thấy {len(hits)}: {hits} - kiểm Input lamah-ce-ext")
    return hits[0]


def brief(value, width=90):
    # Rút gọn giá trị config để bảng dễ đọc (danh sách dài => số phần tử + vài phần tử đầu).
    if isinstance(value, list) and len(value) > 4:
        text = f"[{len(value)}] " + ", ".join(map(str, value[:3])) + ", ..."
    else:
        text = str(value)
    return text if len(text) <= width else text[:width - 3] + "..."


# (1) Đường dẫn, danh sách lưu vực, tệp của run tác giả
LAMAH_DIR = find_dir(SEARCH_ROOT, "LamaH_extended")
EXP_DIR = find_dir(SEARCH_ROOT, "Experiments")
BASIN_FILE = EXP_DIR / "basins_filtered.txt"
basins = BASIN_FILE.read_text().split()
AUTHOR_RUN = EXP_DIR / AUTHOR_RUN_REL
AUTHOR_FILES = {"config": AUTHOR_RUN / "config.yml", "best_model.pt": AUTHOR_RUN / "best_model.pt",
                "scaler": AUTHOR_RUN / "train_data" / "train_data_scaler.yml",
                "test_metrics": AUTHOR_RUN / "test" / "best_model" / "test_metrics.csv"}
show("Đường dẫn và tệp", pd.DataFrame(
    [("Dữ liệu", str(LAMAH_DIR), ""), ("Kết quả tác giả", str(EXP_DIR), ""),
     ("Danh sách lưu vực", str(BASIN_FILE), f"{len(basins)} lưu vực, {len(set(basins))} mã khác nhau")]
    + [(f"Run tác giả: {k}", str(p.relative_to(EXP_DIR)), "có" if p.exists() else "THIẾU") for k, p in AUTHOR_FILES.items()],
    columns=["mục", "đường dẫn", "ghi chú"]))
if len(basins) != N_BASINS or len(set(basins)) != N_BASINS or not all(p.exists() for p in AUTHOR_FILES.values()):
    raise RuntimeError("Thiếu tệp của run tác giả hoặc danh sách lưu vực không đủ 451 mã khác nhau")

# (2) Config tác giả: kiểm đúng run, vị trí qmean, tên cột mới
AUTHOR_CFG = YAML(typ="safe").load(AUTHOR_FILES["config"].read_text(encoding="utf-8"))
exp_rows = [{"khóa": k, "mong đợi": brief(v), "trong config": brief(AUTHOR_CFG.get(k)),
             "khớp": "ĐẠT" if AUTHOR_CFG.get(k) == v else "KHÔNG"} for k, v in EXPECTED.items()]
groups = {"hindcast_inputs": AUTHOR_CFG["hindcast_inputs"], "forecast_inputs": AUTHOR_CFG["forecast_inputs"],
          "static_attributes": AUTHOR_CFG["static_attributes"]}
hind = groups["hindcast_inputs"]
dyn = AUTHOR_CFG["dynamic_inputs"]
dyn_ok = dyn == hind + groups["forecast_inputs"]
all_inputs = dyn + hind + groups["forecast_inputs"] + groups["static_attributes"]
new_in_cfg = [c for c in Q_NEW if c in all_inputs]
new_in_targets = [c for c in Q_NEW if c.lower() in _VALID_TARGETS]
exp_rows += [{"khóa": "số biến quá khứ / ngày t / thuộc tính", "mong đợi": "32 / 5 / 33",
              "trong config": " / ".join(str(len(v)) for v in groups.values()),
              "khớp": "ĐẠT" if [len(v) for v in groups.values()] == [32, 5, 33] else "KHÔNG"},
             {"khóa": f"{Q_OLD} ở pha quá khứ, đúng 1 lần", "mong đợi": "1 lần", "trong config": f"{hind.count(Q_OLD)} lần",
              "khớp": "ĐẠT" if hind.count(Q_OLD) == 1 else "KHÔNG"},
             {"khóa": "dynamic_inputs = hindcast_inputs + forecast_inputs (đúng thứ tự)", "mong đợi": "trùng",
              "trong config": f"{len(dyn)} biến, " + ("trùng" if dyn_ok else "KHÁC"), "khớp": "ĐẠT" if dyn_ok else "KHÔNG"},
             {"khóa": f"{Q_OLD} không ở pha ngày t", "mong đợi": "không",
              "trong config": "có" if Q_OLD in groups["forecast_inputs"] else "không",
              "khớp": "ĐẠT" if Q_OLD not in groups["forecast_inputs"] else "KHÔNG"},
             {"khóa": "tên cột mới chưa có trong config", "mong đợi": "chưa có",
              "trong config": ", ".join(new_in_cfg) or "chưa có", "khớp": "ĐẠT" if not new_in_cfg else "KHÔNG"},
             {"khóa": "tên cột mới ngoài _VALID_TARGETS của bộ nạp", "mong đợi": f"ngoài {_VALID_TARGETS}",
              "trong config": ", ".join(new_in_targets) or "ngoài", "khớp": "ĐẠT" if not new_in_targets else "KHÔNG"}]
show("Kiểm đúng run SeqLSTM có Q nhúng đơn giản", pd.DataFrame(exp_rows))
print(f"Biến quá khứ của tác giả ({len(hind)}), {Q_OLD} ở vị trí {hind.index(Q_OLD) + 1 if Q_OLD in hind else '-'}:")
print(", ".join(hind))

# (3) Mọi khóa config: giữ / đổi ở Phần 4 / bỏ
key_rows = []
for k in sorted(set(AUTHOR_CFG) | set(KEYS_CHANGE)):
    action = "đổi ở Phần 4" if k in KEYS_CHANGE else ("bỏ (thư viện tự ghi)" if k in KEYS_DROP else "giữ")
    key_rows.append({"khóa": k, "giá trị tác giả": brief(AUTHOR_CFG.get(k, "(không có, mặc định)")), "xử lý": action})
key_df = pd.DataFrame(key_rows).sort_values(["xử lý", "khóa"], key=lambda s: s.map(
    {"đổi ở Phần 4": 0, "bỏ (thư viện tự ghi)": 1, "giữ": 2}) if s.name == "xử lý" else s)
show(f"Khóa config ({len(AUTHOR_CFG)} khóa của tác giả): {sum(key_df['xử lý'] == 'giữ')} giữ, "
     f"{sum(key_df['xử lý'] == 'đổi ở Phần 4')} đổi, {sum(key_df['xử lý'].str.startswith('bỏ'))} bỏ", key_df)

# (4) NSE test của tác giả (mốc so ở Phần 6)
author_metrics = pd.read_csv(AUTHOR_FILES["test_metrics"], dtype={"basin": str}).set_index("basin")
AUTHOR_TEST_NSE_MEDIAN = float(author_metrics["NSE"].median())  # pandas bỏ NaN khi tính trung vị
show("NSE test của tác giả (test_metrics.csv)", pd.DataFrame([{
    "số lưu vực": len(author_metrics), "có NSE": int(author_metrics["NSE"].notna().sum()),
    "NaN": ", ".join(author_metrics.index[author_metrics["NSE"].isna()]) or "-",
    "NSE trung vị": round(AUTHOR_TEST_NSE_MEDIAN, 6), "KGE trung vị": round(float(author_metrics["KGE"].median()), 6),
    "khớp danh sách lưu vực": "ĐẠT" if set(author_metrics.index) == set(basins) else "KHÔNG"}]))

ok = all(r["khớp"] == "ĐẠT" for r in exp_rows) and set(author_metrics.index) == set(basins)
if not ok:
    raise RuntimeError("Phần 2 CHƯA đạt (dòng KHÔNG ở trên) - dừng notebook")
print("=> Đạt. Chạy Phần 3.")



# Nhận config B2 cùng seed Version 1; giữ nguyên artifact và tên metadata cũ.
import hashlib



def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def inside(root, relative):
    root=Path(root).resolve()
    path=(root/relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f'Đường dẫn nằm ngoài nguồn Input: {relative}')
    return path


def check_manifest(root, manifest_path, required):
    manifest=pd.read_csv(manifest_path)
    col='file' if 'file' in manifest else 'tệp'
    if col not in manifest or 'sha256' not in manifest or manifest[col].duplicated().any():
        raise ValueError(f'Manifest sai cột/trùng đường dẫn: {manifest_path}')
    known=set(manifest[col])
    for path in required:
        relative=path.resolve().relative_to(Path(root).resolve()).as_posix()
        if relative not in known:
            raise ValueError(f'Manifest thiếu tệp được đọc: {relative}')
    for relative, digest in zip(manifest[col],manifest.sha256):
        if Path(root).resolve()==REFERENCE_ROOT.resolve() and relative not in {p.resolve().relative_to(Path(root).resolve()).as_posix() for p in required}:
            continue
        path=inside(root,relative)
        if not path.is_file() or sha256(path)!=digest:
            raise ValueError(f'Không khớp manifest: {relative}')
    return manifest

B2_VERSION=1
hits=[]
for path in sorted(REFERENCE_ROOT.rglob('b2_output/environment.json')):
    env=json.loads(path.read_text(encoding='utf-8'))
    if env.get('seed')==RUN_SEED and env.get('step')=='B2':
        hits.append((path,env))
if len(hits)!=1:
    raise RuntimeError(f'Cần đúng một Output B2 seed {RUN_SEED} Version 1, thấy {len(hits)}.')
B2_ENV_PATH,B2_ENV=hits[0]
B2_ROOT=B2_ENV_PATH.parent.parent
B2_RUN=inside(B2_ROOT,B2_ENV['run_dir'])
B2_CONFIG_PATH=B2_RUN/'config.yml'
B2_SCALER_PATH=B2_RUN/'train_data/train_data_scaler.yml'
B2_COUNT_PATH=B2_ENV_PATH.parent/'B2_train_dataset_check.csv'
source_name=f'06_B2_LamaHCEExt_Train_Seed{RUN_SEED}'
if (B2_ENV.get('neuralhydrology_commit')!=NH_COMMIT
        or B2_ENV.get('notebook') not in {source_name,f'07_B2_LamaHCEExt_Train_Seed{RUN_SEED}'}
        or B2_ENV.get('experiment_name')!=f'B2_SeqLSTM_Q_seed{RUN_SEED}'
        or B2_ENV.get('q_inputs')!=["qmean_mmd", "qmax_mmd"] or not B2_ENV.get('summary',{}).get('ready_for_evaluation')
        or any(B2_ENV.get('protocol',{}).get(k)!=v for k,v in {
            'epochs':30,'early_stopping_patience':30,'data_on_gpu':True,'test_every_epoch':True,'deterministic':False}.items())):
    raise ValueError('Output nguồn không khớp B2 Version 1 đã chấm bằng Evaluation Version 7.')
check_manifest(B2_ROOT,B2_ENV_PATH.parent/'manifest.csv',
               [B2_ENV_PATH,B2_CONFIG_PATH,B2_SCALER_PATH,B2_COUNT_PATH])
if sha256(B2_CONFIG_PATH)!=B2_ENV['config_sha256']:
    raise ValueError('Config B2 khác hash environment.')
B2_RAW=YAML(typ='safe').load(B2_CONFIG_PATH.read_text(encoding='utf-8-sig'))
B2_COUNTS=pd.read_csv(B2_COUNT_PATH)
if len(B2_COUNTS)!=1 or not B2_COUNTS['passed'].eq(True).all():
    raise ValueError('Audit tập mẫu B2 không đạt.')
B2_IDENTITY={'notebook':source_name,'notebook_in_environment':B2_ENV['notebook'],'version':B2_VERSION,
    'seed':RUN_SEED,'library_commit':NH_COMMIT,'config_sha256':sha256(B2_CONFIG_PATH),
    'environment_sha256':sha256(B2_ENV_PATH),'manifest_sha256':sha256(B2_ENV_PATH.parent/'manifest.csv'),
    'scaler_sha256':sha256(B2_SCALER_PATH)}
B1_IDENTITY=B2_ENV['B1b_source']
show('Nguồn B2 cùng seed đã đối chiếu',pd.DataFrame([B2_IDENTITY]))
# %% Phần 2.9 - Nạp helper Component Ablation (LOCO)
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
LOCO_VARIANT = 'no_unit_conv'
LOCO_TAG = 'LOCO_no_unit_conv'
LOCO_EXP_NAME = 'LOCO_no_unit_conv_seed333'
EXPECTED_PARAMS_LOCO = 84865
EXPECTED_SAMPLES_LOCO = 1112307

# %% Phần 3 - Dựng thư mục dữ liệu có cột qmean_mmd, qmax_mmd
# Bộ nạp chỉ đọc đầu vào từ tệp khí tượng (lamah.py dòng 116-119), Q nằm ở tệp trạm D_gauges => thêm 2 cột vào tệp khí
# tượng của 451 lưu vực, như B0 Phần 3 nhưng theo mm/ngày (mã B1 cũ, commit a06a224, đã chạy đạt; lamah.py, basedataset.py
# không đổi giữa dda45fc và f229e02). Đổi đơn vị bằng chính hàm của thư viện: load_lamah_discharge (số âm -999 => NaN,
# lamah.py dòng 228-229) rồi _normalize_discharge với area_gov (dòng 303-308, cùng phép tính bộ nạp dùng cho nhãn qmax).
# Ghi 17 chữ số có nghĩa (đủ để float64 đọc lại đúng), ô thiếu để trống. Cột cũ chép nguyên từng ký tự; không thêm cột
# qmean m³/s. Thuộc tính và D_gauges trỏ liên kết về bản gốc. Tệp đã có đủ 2 cột (Persistence) thì bỏ qua.
# Giống hệt B1a Phần 3 (đạt ở bản chạy tương tác B1a: 451 tệp, lệch 7.8e-14, ô trống trùng qmean m³/s). B3 đưa cả
# hai cột vào config (Phần 4).
# Kiểm: (1) đủ 451 tệp, area_gov dương; (2) 3 lưu vực ngẫu nhiên giữ nguyên cột cũ; (3) cả 451 lưu vực, đọc bằng
# load_lamah_forcing (đúng đường bộ nạp đọc đầu vào): qmax_mmd trùng nhãn qmax bộ nạp dựng, qmean_mmd trùng qmean D_gauges
# đổi đơn vị cùng cách (lệch tương đối <= 1e-12: pandas đọc lại số 17 chữ số có thể lệch bit cuối); ô trống qmean_mmd trùng ô trống qmean m³/s mà B0 dùng
# (giữ mặt nạ Q nguồn; B3 giữ bộ lọc mẫu đã kiểm của B2); qmean_mmd, qmax_mmd cùng mặt nạ; không âm; qmax_mmd >= qmean_mmd; (4) thống kê trong khoảng
# tính chuẩn hóa (chỉ in, thư viện tự tính ở Phần 5).
# Cần chạy Phần 2 trước trong phiên (dùng LAMAH_DIR, WORK_DIR, basins, AUTHOR_FILES, Q_NEW, show).
import random
import time

from neuralhydrology.datasetzoo.lamah import (_normalize_discharge, load_lamah_attributes, load_lamah_discharge,
                                              load_lamah_forcing)
from neuralhydrology.utils.config import Config

Q_DIR = WORK_DIR / "LamaH_q_m3s_input"
SUB_A = "A_basins_total_upstrm"
TS_DAILY = Path("2_timeseries") / "daily"
DATE_COLS = ["YYYY", "MM", "DD"]
Q_SRC = {"qmean_m3s": "qmean", "qmax_m3s": "qmax"}  # cột mới => cột của D_gauges
assert list(Q_SRC) == Q_NEW
N_CHECK = 3
LABEL_TOL = 1e-12  # lệch tương đối tối đa giữa cột ghi ra và giá trị tính lại (bản chạy tương tác đo được 7.8e-14)
random.seed(0)


def read_text_csv(path, usecols=None):
    # Đọc CSV ';' dạng chữ (không đổi sang số), ô trống giữ là chuỗi rỗng; thêm khóa ngày dạng số để ghép.
    df = pd.read_csv(path, sep=";", dtype=str, keep_default_na=False, usecols=usecols)
    df["_key"] = pd.to_datetime(df[DATE_COLS].astype(int).rename(columns={"YYYY": "year", "MM": "month", "DD": "day"}))
    return df


def q_raw(data_dir, basin, src):
    # Q (m³/s) của D_gauges, -999 => NaN, đúng hàm bộ nạp gọi cho nhãn.
    return load_lamah_discharge(data_dir, basin, temporal_resolution="1D", normalize_discharge=False, target_name=src)[src]


def q_mmd(data_dir, basin, src):
    # Q (m³/s) => mm/ngày theo area_gov, đúng phép tính bộ nạp dùng cho nhãn.
    return _normalize_discharge(ser=q_raw(data_dir, basin, src), area=AREA.loc[basin], temporal_resolution="1D")


def fmt(ser):
    # float64 => chữ 17 chữ số có nghĩa, NaN => ô trống
    return ser.map(lambda v: "" if pd.isna(v) else format(v, ".17g"))


def build_basin_file(basin):
    # Ghép 2 cột Q mm/ngày vào tệp khí tượng theo ngày; ghi qua tệp tạm rồi đổi tên để không để lại tệp dở.
    forcing = read_text_csv(LAMAH_DIR / SUB_A / TS_DAILY / f"ID_{basin}.csv")
    for new, src in Q_SRC.items():
        forcing[new] = fmt(forcing["_key"].map(q_raw(LAMAH_DIR, basin, src)))
    dst = Q_DIR / SUB_A / TS_DAILY / f"ID_{basin}.csv"
    tmp = dst.with_suffix(".tmp")
    forcing.drop(columns="_key").to_csv(tmp, sep=";", index=False)
    tmp.rename(dst)


def has_new_cols(path):
    return path.exists() and all(c in path.open().readline().strip().split(";") for c in Q_NEW)


def rel_diff(a, b):
    # Lệch tương đối lớn nhất trên các ô cả hai có số, và số ô khác trạng thái trống.
    both = ~np.isnan(a) & ~np.isnan(b)
    rel = np.abs(a[both] - b[both]) / np.maximum(np.abs(b[both]), 1e-300)
    return (float(rel.max()) if rel.size else 0.0), int((np.isnan(a) != np.isnan(b)).sum())


# (1) Dựng thư mục
t0 = time.time()
AREA = load_lamah_attributes(LAMAH_DIR, sub_dataset="lamah_a")["area_gov"]
area_ok = bool(np.isfinite(AREA.loc[basins]).all() and (AREA.loc[basins] > 0).all())
(Q_DIR / SUB_A / TS_DAILY).mkdir(parents=True, exist_ok=True)
for link, target in [(Q_DIR / SUB_A / "1_attributes", LAMAH_DIR / SUB_A / "1_attributes"),
                     (Q_DIR / "D_gauges", LAMAH_DIR / "D_gauges")]:
    if not (link.exists() or link.is_symlink()):
        link.symlink_to(target, target_is_directory=True)
todo = [b for b in basins if not has_new_cols(Q_DIR / SUB_A / TS_DAILY / f"ID_{b}.csv")]
for b in todo:
    build_basin_file(b)
files = [Q_DIR / SUB_A / TS_DAILY / f"ID_{b}.csv" for b in basins]
n_ok = sum(has_new_cols(f) for f in files)
show("Thư mục Q đã dựng", pd.DataFrame([
    ("Thư mục", str(Q_DIR)),
    ("Tệp khí tượng có qmean_mmd, qmax_mmd", f"{n_ok} / {len(basins)} (dựng mới {len(todo)}, có sẵn {len(basins) - len(todo)})"),
    ("area_gov của 451 lưu vực", f"{AREA.loc[basins].min():.1f} - {AREA.loc[basins].max():,.1f} km², "
                                 + ("đều dương" if area_ok else "CÓ GIÁ TRỊ KHÔNG HỢP LỆ")),
    ("Dung lượng", f"{sum(f.stat().st_size for f in files if f.exists()) / 1e9:.2f} GB"),
    ("Liên kết", "A_basins_total_upstrm/1_attributes, D_gauges => bản gốc"),
    ("Thời gian dựng", f"{time.time() - t0:.0f} giây"),
], columns=["mục", "giá trị"]))

# (2) 3 lưu vực ngẫu nhiên: cột cũ giữ nguyên từng ký tự, chỉ thêm đúng 2 cột
rows = []
for b in random.sample(basins, N_CHECK):
    src = read_text_csv(LAMAH_DIR / SUB_A / TS_DAILY / f"ID_{b}.csv")
    new = read_text_csv(Q_DIR / SUB_A / TS_DAILY / f"ID_{b}.csv")
    rows.append({"lưu vực": b, "số cột cũ / mới": f"{src.shape[1] - 1} / {new.shape[1] - 1}",
                 "cột thêm": ", ".join(c for c in new.columns if c not in src.columns),
                 "cột cũ giữ nguyên": "ĐẠT" if new.drop(columns=Q_NEW).equals(src) else "KHÔNG"})
show(f"Kiểm {N_CHECK} lưu vực ngẫu nhiên (số cột không tính cột khóa ngày)", pd.DataFrame(rows))

# (3) Cả 451 lưu vực, đọc lại bằng đường của bộ nạp, căn theo ngày của tệp khí tượng như _load_basin_data
#     (lamah.py dòng 107-135), từ ngày đầu khởi động kỳ train tới hết kỳ test
cfg_author = Config(AUTHOR_FILES["config"])
win_start = cfg_author.train_start_date - pd.Timedelta(days=cfg_author.seq_length - 1)
win_end = cfg_author.test_end_date
t1 = time.time()
area_q = load_lamah_attributes(Q_DIR, sub_dataset="lamah_a")["area_gov"]
assert area_q.loc[basins].equals(AREA.loc[basins]), "area_gov đọc từ thư mục Q khác bản gốc"
n_days = n_neg = n_order = n_mask_mm = n_nan_b0 = n_nan_label = n_nan_mean = 0
max_rel_label = max_rel_mean = 0.0
bad = {"qmax_mmd khác nhãn": [], "qmean_mmd khác qmean D_gauges": [], "ô trống qmean_mmd khác qmean m³/s": [],
       "mặt nạ qmean_mmd khác qmax_mmd": []}
norm_vals = {c: [] for c in Q_NEW}
for b in basins:
    df = load_lamah_forcing(Q_DIR, b, sub_dataset="lamah_a")
    w = df.loc[win_start:win_end]
    qm, qx = w["qmean_m3s"].to_numpy(), w["qmax_m3s"].to_numpy()
    label = q_raw(Q_DIR, b, "qmax").reindex(df.index).loc[win_start:win_end].to_numpy()
    mean_ref = q_raw(Q_DIR, b, "qmean").reindex(df.index).loc[win_start:win_end].to_numpy()
    mean_m3s = q_raw(Q_DIR, b, "qmean").reindex(df.index).loc[win_start:win_end].to_numpy()
    r_label, nan_label = rel_diff(qx, label)
    r_mean, nan_mean = rel_diff(qm, mean_ref)
    nan_b0 = int((np.isnan(qm) != np.isnan(mean_m3s)).sum())
    mask_mm = int((np.isnan(qm) != np.isnan(qx)).sum())
    n_days += len(w)
    max_rel_label, max_rel_mean = max(max_rel_label, r_label), max(max_rel_mean, r_mean)
    n_nan_label, n_nan_mean, n_nan_b0, n_mask_mm = n_nan_label + nan_label, n_nan_mean + nan_mean, n_nan_b0 + nan_b0, n_mask_mm + mask_mm
    n_neg += int((qm < 0).sum() + (qx < 0).sum())
    n_order += int((qx < qm).sum())
    for key, bad_b in [("qmax_mmd khác nhãn", r_label > LABEL_TOL or nan_label),
                       ("qmean_mmd khác qmean D_gauges", r_mean > LABEL_TOL or nan_mean),
                       ("ô trống qmean_mmd khác qmean m³/s", nan_b0), ("mặt nạ qmean_mmd khác qmax_mmd", mask_mm)]:
        if bad_b:
            bad[key].append(b)
    nw = df.loc[win_start:cfg_author.train_end_date]
    for c in Q_NEW:
        norm_vals[c].append(nw[c].to_numpy())
check_rows = [
    {"kiểm": "ngày-lưu vực đã kiểm", "kết quả": f"{n_days:,}", "đạt": ""},
    {"kiểm": "qmax_mmd so với nhãn qmax (lệch tương đối lớn nhất; ô trống khác)",
     "kết quả": f"{max_rel_label:.3g}; {n_nan_label:,}", "đạt": max_rel_label <= LABEL_TOL and n_nan_label == 0},
    {"kiểm": "qmean_mmd so với qmean D_gauges đổi đơn vị (lệch tương đối lớn nhất; ô trống khác)",
     "kết quả": f"{max_rel_mean:.3g}; {n_nan_mean:,}", "đạt": max_rel_mean <= LABEL_TOL and n_nan_mean == 0},
    {"kiểm": "ô trống qmean_mmd khác ô trống qmean m³/s của B0", "kết quả": f"{n_nan_b0:,}", "đạt": n_nan_b0 == 0},
    {"kiểm": "mặt nạ qmean_mmd khác qmax_mmd", "kết quả": f"{n_mask_mm:,}", "đạt": n_mask_mm == 0},
    {"kiểm": "giá trị âm", "kết quả": f"{n_neg:,}", "đạt": n_neg == 0},
    {"kiểm": "qmax_mmd < qmean_mmd", "kết quả": f"{n_order:,}", "đạt": n_order == 0}]
show(f"Kiểm cả {len(basins)} lưu vực, {win_start.date()} - {win_end.date()} ({time.time() - t1:.0f} giây)",
     pd.DataFrame(check_rows).assign(đạt=lambda d: d["đạt"].map({True: "ĐẠT", False: "KHÔNG", "": ""})))
for name, ids in bad.items():
    if ids:
        print(f"Lưu vực {name}:", ", ".join(ids[:20]), "..." if len(ids) > 20 else "")

# (4) Thống kê trong khoảng tính chuẩn hóa (364 ngày khởi động + kỳ train, basedataset.py dòng 437-449); chỉ in
stat_rows = []
for c in Q_NEW:
    arr = np.concatenate(norm_vals[c])
    stat_rows.append({"cột": c, "trung bình (mm/ngày)": f"{np.nanmean(arr):.4f}", "độ lệch chuẩn": f"{np.nanstd(arr):.4f}",
                      "ô trống": f"{np.isnan(arr).sum():,} / {arr.size:,} ({np.isnan(arr).mean():.2%})"})
show(f"Thống kê {win_start.date()} - {cfg_author.train_end_date.date()}, {len(basins)} lưu vực", pd.DataFrame(stat_rows))

ok = (n_ok == len(basins) and area_ok and all(r["cột cũ giữ nguyên"] == "ĐẠT" for r in rows)
      and all(r["đạt"] is True for r in check_rows[1:]))
if not ok:
    raise RuntimeError("Phần 3 CHƯA đạt (dòng KHÔNG ở trên) - dừng notebook")
print("=> Đạt. Chạy Phần 4.")




# %% Phần 4 - Cấu hình B3, kiểm mẫu, scaler và nhánh che trên T4
# B3 chỉ đổi hai xác suất so với B2; che sau chuẩn hóa khi lấy mẫu, không đổi lookup/scaler/nhãn.
import copy
import gc
import math
import shutil
BASEDATASET_PATCH = install_basedataset_patch('none')
print("BaseDataset patch status:", BASEDATASET_PATCH)
import neuralhydrology.datasetzoo.basedataset as nh_basedataset
from neuralhydrology.datasetzoo import get_dataset
from neuralhydrology.modelzoo import get_model
from neuralhydrology.datautils.source_groups import configure_lamah_b2
from neuralhydrology.datautils.utils import load_scaler
from neuralhydrology.datautils.gpu_loader import GpuBatchLoader
from torch.utils.data import DataLoader

RUNS_DIR=WORK_DIR/'b3_runs'
CFG_DIR=WORK_DIR/'b3_configs'
COUNT_DIR=WORK_DIR/'b3_count_tmp'
CFG_DIR.mkdir(parents=True,exist_ok=True)
cfg_source=Config({k:copy.deepcopy(v) for k,v in B2_RAW.items() if k not in KEYS_DROP})
expected=copy.deepcopy(AUTHOR_CFG)
for key in ('hindcast_inputs','dynamic_inputs'):
    values=['qmean_mmd' if x=='qmean' else x for x in expected[key]]
    values.insert(values.index('qmean_mmd')+1,'qmax_mmd')
    expected[key]=values
expected.update(epochs=30,early_stopping_patience=30,data_on_gpu=True)
reference=configure_lamah_b2(Config(expected)).as_dict()
actual=cfg_source.as_dict()
runtime={'data_dir','run_dir','train_basin_file','validation_basin_file','test_basin_file',
         'device','num_workers','verbose','seed','experiment_name'}|set(KEYS_DROP)
different=[k for k in set(reference)|set(actual) if k not in runtime and reference.get(k)!=actual.get(k)]
if different:
    raise ValueError(f'Config nguồn không phải B2 đã bàn giao: {sorted(different)}')
cfg_b3=copy.deepcopy(cfg_source)
cfg_b3.update_config(dict(nan_step_probability=P_STEP,nan_sequence_probability=P_SEQUENCE))
scientific_delta=[k for k in set(actual)|set(cfg_b3.as_dict())
                  if k not in runtime and actual.get(k)!=cfg_b3.as_dict().get(k)]
if set(scientific_delta)!={'nan_step_probability','nan_sequence_probability'}:
    raise ValueError(f'B3 đổi ngoài hai xác suất: {scientific_delta}')
_qmap = {'qmean_mmd': 'qmean_m3s', 'qmax_mmd': 'qmax_m3s'}
for _k in ('hindcast_inputs', 'dynamic_inputs'):
    _groups = [[_qmap.get(col, col) for col in grp] for grp in cfg_b3.as_dict()[_k]]
    cfg_b3.update_config({_k: _groups})
EXP_NAME=LOCO_EXP_NAME
cfg_b3.update_config(dict(data_dir=str(Q_DIR),run_dir=str(RUNS_DIR),train_basin_file=str(BASIN_FILE),
    validation_basin_file=str(BASIN_FILE),test_basin_file=str(BASIN_FILE),device='cuda:0',
    num_workers=2,verbose=0,seed=RUN_SEED,experiment_name=EXP_NAME,data_on_gpu=True))
CFG_PATH=CFG_DIR/f'{EXP_NAME}.yml'
if CFG_PATH.exists():
    raise RuntimeError(f'Đã có config {CFG_PATH}; dùng phiên mới để tránh ghi đè run.')
cfg_b3.dump_config(CFG_DIR,filename=CFG_PATH.name)
cfg_nh=Config(CFG_PATH)
if (list(map(len,cfg_nh.hindcast_inputs))!=[21, 7, 1, 2, 2]
        or list(map(len,cfg_nh.forecast_inputs))!=[5]
        or cfg_nh.nan_handling_method!='masked_mean' or cfg_nh.nan_step_probability!=P_STEP
        or cfg_nh.nan_sequence_probability!=P_SEQUENCE or cfg_nh.timestep_counter
        or cfg_nh.forecast_input_mode!='all'):
    raise ValueError('Cấu hình không đúng LOCO protocol.')
OUT_DIR.mkdir(parents=True,exist_ok=True)
pd.DataFrame([{'key':k,'B2':actual.get(k),'B3':cfg_b3.as_dict().get(k)}
              for k in sorted(scientific_delta)]).to_csv(OUT_DIR/'B3_config_delta.csv',index=False)
# Đếm bằng BaseDataset thật; chỉ bắt mảng trước chuẩn hóa rồi gọi nguyên phương thức gốc.
if COUNT_DIR.exists():
    raise RuntimeError('Đã có thư mục count tạm; dùng phiên sạch.')
cfg_count=Config(CFG_PATH)
cfg_count.train_dir=COUNT_DIR
cfg_count.device='cpu'
original=nh_basedataset.BaseDataset._setup_normalization
grabbed={}
def capture(self,xr):
    grabbed['xr']=xr[Q_USE].load()
    original(self,xr)
nh_basedataset.BaseDataset._setup_normalization=capture
try:
    ds=get_dataset(cfg=cfg_count,is_train=True,period='train',scaler={})
finally:
    nh_basedataset.BaseDataset._setup_normalization=original
n_samples=len(ds)
n_steps=math.ceil(n_samples/cfg_count.batch_size)
n_params=sum(p.numel() for p in get_model(cfg_count).parameters())
stat_rows=[]
for name in Q_USE:
    values=grabbed['xr'][name].transpose('basin','date').sel(basin=basins).to_numpy().astype(float)
    expected_values=np.stack(norm_vals[name])
    same=values.shape==expected_values.shape and np.array_equal(np.isfinite(values),np.isfinite(expected_values))
    both=np.isfinite(values)&np.isfinite(expected_values) if same else np.zeros(1,dtype=bool)
    rel=float(np.max(np.abs(values[both]-expected_values[both])/np.maximum(np.abs(expected_values[both]),1e-6))) if same and both.any() else np.nan
    stat_rows.append({'variable':name,'finite':int(np.isfinite(values).sum()),'max_relative_error':rel,'passed':same and rel<=1e-6})
counts=pd.DataFrame([{'samples':n_samples,'steps_per_epoch':n_steps,'parameters':n_params,
    'expected_samples':EXPECTED_SAMPLES_LOCO,'expected_parameters':EXPECTED_PARAMS_LOCO,
    'passed':n_samples==EXPECTED_SAMPLES_LOCO and n_params==EXPECTED_PARAMS_LOCO}])
OUT_DIR.mkdir(parents=True,exist_ok=True)
counts.to_csv(OUT_DIR/'B3_train_dataset_check.csv',index=False)
pd.DataFrame(stat_rows).to_csv(OUT_DIR/'B3_Q_normalization_check.csv',index=False)
show('Tập mẫu B3 và số tham số',counts)
show('Mảng Q trước chuẩn hóa so với Phần 3',pd.DataFrame(stat_rows))

# So sánh scaler đã fit trước khi che với scaler B2 được kiểm hash ở Phần 2.
source_scaler=load_scaler(B2_RUN)
if set(source_scaler)!=set(ds.scaler):
    raise ValueError('Scaler LOCO khác bộ khóa B2.')
_skip_vars = {'qmean_mmd', 'qmax_mmd'} if LOCO_VARIANT == 'no_unit_conv' else ({'qmax_mmd'} if LOCO_VARIANT == 'no_qmax' else set())
for key,value in source_scaler.items():
    if hasattr(value,'data_vars'):
        for name in value.data_vars:
            if name in _skip_vars:
                continue
            np.testing.assert_allclose(ds.scaler[key][name].values,value[name].values,
                                       rtol=1e-7,atol=1e-7,equal_nan=True)
    else:
        pd.testing.assert_series_equal(ds.scaler[key],value,check_exact=False,rtol=1e-12,atol=1e-12)
if LOCO_VARIANT == 'no_unit_conv':
    if 'qmean_mmd' in ds.scaler['xarray_feature_scale'] or 'qmax_mmd' in ds.scaler['xarray_feature_scale']:
        raise ValueError('no_unit_conv leaked mmd input into scaler')
    _std_m3s = float(ds.scaler['xarray_feature_scale']['qmean_m3s'].values.item())
    _std_mmd = float(source_scaler['xarray_feature_scale']['qmean_mmd'].values.item())
    if not (_std_m3s > 4.0 * _std_mmd and 14.0 < _std_m3s < 18.0):
        raise ValueError(f'no_unit_conv unexpected qmean_m3s std: {_std_m3s:.4f} vs qmean_mmd {_std_mmd:.4f}')
if LOCO_VARIANT == 'no_qmax' and 'qmax_mmd' in ds.scaler['xarray_feature_scale']:
    raise ValueError('no_qmax unexpectedly retained qmax_mmd in scaler')
if n_samples != EXPECTED_SAMPLES_LOCO or n_params != EXPECTED_PARAMS_LOCO:
    raise ValueError(f'Sample/param mismatch: {n_samples}/{n_params} vs {EXPECTED_SAMPLES_LOCO}/{EXPECTED_PARAMS_LOCO}')
if not counts.passed.all() or not all(row['passed'] for row in stat_rows):
    raise ValueError('Kiểm tập mẫu/chuẩn hóa B3 chưa khớp dữ liệu đã kiểm độc lập.')

def b3_mask_preflight(dataset,device):
    # Mô hình/batch tạm, một bước optimizer kiểm gradient; tiến trình train chính khởi tạo lại seed/trọng số.
    probe=copy.copy(dataset)
    probe.cfg=copy.deepcopy(dataset.cfg)
    probe.num_samples=min(128,len(dataset))
    probe.lookup_table={i:dataset.lookup_table[i] for i in range(probe.num_samples)}
    used={b for b,_ in probe.lookup_table.values()}
    for name in ('_x_d','_y','_dates','_attributes','_per_basin_target_stds'):
        setattr(probe,name,{k:v for k,v in getattr(dataset,name).items() if k in used})
    reference=copy.copy(probe)
    reference.is_train=False
    plain=next(iter(DataLoader(reference,batch_size=probe.num_samples,collate_fn=reference.collate_fn)))
    loader=GpuBatchLoader(probe,batch_size=probe.num_samples,device=device,shuffle=False)
    blocks={k:v.clone() for k,v in loader._blocks.items()}
    y_before=loader._y.clone()
    batch=next(iter(loader))
    added_count=0
    for phase,groups in (('x_d_hindcast',probe.cfg.hindcast_inputs),('x_d_forecast',probe.cfg.forecast_inputs)):
        for group in groups:
            valid=torch.stack([plain[phase][k].isfinite() for k in group]).all(dim=0)
            masks=[]
            for key in group:
                original=plain[phase][key].to(device)
                value=batch[phase][key]
                kept=value.isfinite()
                torch.testing.assert_close(value[kept],original[kept],rtol=0,atol=0)
                if (original.isnan() & value.isfinite()).any():
                    raise ValueError('Che dữ liệu đã điền lại giá trị thiếu gốc.')
                added=original.isfinite() & value.isnan()
                added_count+=int(added.sum())
                masks.append(added.cpu()[valid])
            if any(not torch.equal(masks[0],m) for m in masks[1:]):
                raise ValueError(f'Các biến của cùng nguồn không dùng chung mặt nạ: {group}')
    if not added_count:
        raise ValueError('Probe không đi qua nhánh che ngẫu nhiên.')
    torch.testing.assert_close(batch['y'].cpu(),plain['y'],rtol=0,atol=0,equal_nan=True)
    for key,value in blocks.items():
        torch.testing.assert_close(value,loader._blocks[key],rtol=0,atol=0,equal_nan=True)
    torch.testing.assert_close(y_before,loader._y,rtol=0,atol=0,equal_nan=True)
    model=get_model(probe.cfg).to(device)
    model.train()
    optimizer=torch.optim.Adam(model.parameters(),lr=probe.cfg.learning_rate)
    pred=model(batch)['y_hat'][:,-1:]
    target=batch['y'][:,-1:]
    finite=torch.isfinite(target)
    if not pred.isfinite().all() or not finite.any():
        raise ValueError('Probe B3 có dự báo không hữu hạn hoặc không có nhãn.')
    loss=(pred[finite]-target[finite]).square().mean()
    loss.backward()
    if any(p.grad is not None and not p.grad.isfinite().all() for p in model.parameters()):
        raise ValueError('Gradient B3 không hữu hạn.')
    optimizer.step()
    if any(not p.isfinite().all() for p in model.parameters()):
        raise ValueError('Trọng số B3 không hữu hạn sau optimizer.')
    # is_train=False tắt che dù config vẫn giữ P_STEP/P_SEQUENCE.
    evaluation=next(iter(GpuBatchLoader(reference,batch_size=probe.num_samples,device=device,shuffle=False)))
    for phase in ('x_d_hindcast','x_d_forecast'):
        for key in plain[phase]:
            torch.testing.assert_close(evaluation[phase][key].cpu(),plain[phase][key],rtol=0,atol=0,equal_nan=True)
    return {'device':str(device),'samples':probe.num_samples,'added_missing_values':added_count,
            'source_group_masks_shared':True,'stored_inputs_and_targets_unchanged':True,
            'evaluation_masking_disabled':True,'forward_backward_optimizer_finite':True,
            'probe_optimizer_steps':1,'official_optimizer_steps':0,'passed':True}

if not torch.cuda.is_available():
    raise RuntimeError('Cần T4 để kiểm nhánh che B3 trước huấn luyện.')
B3_PREFLIGHT=b3_mask_preflight(ds,'cuda:0')
pd.DataFrame([B3_PREFLIGHT]).to_csv(OUT_DIR/'B3_mask_preflight.csv',index=False)
show('Kiểm che B3 trên dữ liệu thật/T4 trước train',pd.DataFrame([B3_PREFLIGHT]))
del ds,grabbed,source_scaler
gc.collect()
torch.cuda.empty_cache()
if not COUNT_DIR.resolve().is_relative_to(WORK_DIR.resolve()) or COUNT_DIR.name!='b3_count_tmp':
    raise ValueError('Thư mục count ngoài working.')
shutil.rmtree(COUNT_DIR)
print('Phần 4 đạt: chỉ đổi hai xác suất; mẫu/scaler khớp B2; probe T4 đạt. Chạy Phần 5.')
# %% Phần 4.1 - Kiểm LOCO preflight (kiến trúc, số tham số, kịch bản S0-S4) trên T4
LOCO_PREFLIGHT = check_loco_preflight(Config(CFG_PATH), LOCO_VARIANT, EXPECTED_PARAMS_LOCO)
LOCO_META = {
    'variant': LOCO_VARIANT,
    'tag': LOCO_TAG,
    'experiment_name': LOCO_EXP_NAME,
    'seed': RUN_SEED,
    'parent_notebook': '08_B3_LamaHCEExt_Train_P10S12_Seed333.py',
    'parent_sha256': '74ab0c3a3caf6803e6e72512dcc28d227df0d9b52c07bbc34a4c5ff61abf69bc',
    'basedataset_patch': BASEDATASET_PATCH,
    'preflight': LOCO_PREFLIGHT,
    'n_train_samples': int(n_samples),
    'n_params': int(n_params),
    'test_eval_mode': 'best_and_saved_epoch_only',
}
(OUT_DIR / 'loco_ablation.json').write_text(json.dumps(LOCO_META, indent=2), encoding='utf-8')
print('LOCO preflight passed:', LOCO_EXP_NAME, 'params=', n_params, 'samples=', n_samples)

# %% Phần 5 - Huấn luyện hạt giống RUN_SEED (30 epoch, validation mỗi epoch)
# Như A4 Phần 5: chạy "python -m neuralhydrology.nh_run train" thành tiến trình riêng trên GPU 0 (lỗi của thư viện không
# làm treo kernel, log đầy đủ ghi ra tệp). Thư viện tự tạo b3_runs/B3_SeqLSTM_Q_seed<N>_<ddmm_hhmmss>/, lưu
# model_epochNNN.pt mỗi epoch, validation/model_epochNNN/validation_metrics.csv, best_model.pt, output.log, tệp tensorboard.
# Thêm so với A4: mỗi 1 phút in kèm bộ nhớ và mức dùng GPU 0 (nvidia-smi); thời gian huấn luyện và validation từng epoch
# tính từ mốc giờ trong log ("%(asctime)s: %(message)s", logging_utils.py dòng 21):
#   huấn luyện epoch e = "Epoch e average loss" trừ dòng log cuối của epoch e-1 (epoch 1: dòng "Early stopping enabled",
#     dòng cuối của bước dựng, basetrainer.py dòng 224 - sau khi dựng dataset, bộ nạp, mô hình);
#   validation epoch e = "Epoch e average validation loss" trừ "Epoch e average loss" (gồm cả lưu trọng số epoch, vài giây);
#   validation epoch 1 gồm cả dựng dataset validation lần đầu (cache_validation_data).
# Kiểm cuối: mã thoát 0, đúng một thư mục run, đủ số epoch của config (không dừng sớm), có best_model.pt => thiếu là
# dừng notebook. Epoch ghi best_model.pt sau cùng là epoch NSE trung vị validation cao nhất (bản sửa e794d7c) và thời gian
# chỉ cảnh báo, không dừng: run đã xong, Phần 6-8 vẫn phải chấm test và lưu kết quả (Phần 6 kiểm lại bằng tensor).
# Số epoch, tên run đọc từ CFG_PATH nên cell TEST tạm dùng lại được mã này với config ngắn.
# Cần chạy Phần 1-4 trước trong phiên (dùng CFG_PATH, RUNS_DIR, OUT_DIR, WORK_DIR, Config, show).
import re
import time

POLL_S = 60                                               # in tiến trình mỗi 1 phút
LOG_KEYS = ("average loss", "average validation loss", "New best model", "stopped early", "Error", "Traceback")
cfg_run = Config(CFG_PATH)
N_EPOCHS, EXP_NAME = cfg_run.epochs, cfg_run.experiment_name
STDOUT_LOG = OUT_DIR / f"train_{EXP_NAME}_stdout.log"      # stdout + stderr của tiến trình (giữ cả traceback nếu lỗi)


def gpu_now():
    # Bộ nhớ đang dùng (MiB) và mức dùng (%) của GPU 0 theo nvidia-smi; None nếu không đọc được.
    try:
        out = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=memory.used,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        mem, util = (int(x) for x in out.strip().split(","))
        return mem, util
    except Exception:
        return None


old_runs = sorted(RUNS_DIR.glob(f"{EXP_NAME}_*"))
if old_runs:
    raise RuntimeError(f"Đã có thư mục run {EXP_NAME}: {[p.name for p in old_runs]} - kiểm trước khi chạy lại.")
OUT_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)

env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONUNBUFFERED="1")
cmd = [sys.executable, "-m", "neuralhydrology.nh_run", "train", "--config-file", str(CFG_PATH)]
gpu_samples = []                                           # (giờ từ lúc bắt đầu, MiB, %)
t_start = time.time()
with STDOUT_LOG.open("w") as fout:
    proc = subprocess.Popen(cmd, stdout=fout, stderr=subprocess.STDOUT, env=env, cwd=str(WORK_DIR))
    print(f"Bắt đầu {time.strftime('%H:%M:%S')}, {EXP_NAME}, {N_EPOCHS} epoch, PID {proc.pid}")
    n_seen = 0
    while True:
        done = proc.poll() is not None
        hours = (time.time() - t_start) / 3600
        g = None if done else gpu_now()
        if g:
            gpu_samples.append((hours, *g))
        lines = [l.rstrip() for l in STDOUT_LOG.read_text(errors="replace").splitlines() if any(k in l for k in LOG_KEYS)]
        for l in lines[n_seen:]:
            print(f"[{hours:.2f} giờ] {l}")
        n_seen = len(lines)
        if g:
            print(f"[{hours:.2f} giờ] GPU 0: {g[0]:,} MiB, {g[1]}%")
        if done:
            break
        try:
            proc.wait(timeout=POLL_S)                      # chờ tối đa 1 phút, thoát ngay khi tiến trình xong
        except subprocess.TimeoutExpired:
            pass
TRAIN_HOURS = (time.time() - t_start) / 3600

# Bảng theo epoch: loss huấn luyện, loss và chỉ số trung vị validation, thời gian, epoch ghi best_model.pt
runs = sorted(RUNS_DIR.glob(f"{EXP_NAME}_*"))
RUN_DIR = runs[0] if len(runs) == 1 else None
epoch_files = sorted(RUN_DIR.glob("model_epoch*.pt")) if RUN_DIR else []
val_dirs = sorted((RUN_DIR / "validation").glob("model_epoch*")) if RUN_DIR else []
text = STDOUT_LOG.read_text(errors="replace")

line_re = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}): (.*)$")
loss_re = re.compile(r"^Epoch (\d+) average loss: .*?avg_total_loss: ([-\w.]+)")
val_re = re.compile(r"^Epoch (\d+) average validation loss: ([-\w.]+)")
metric_re = re.compile(r"\b(NSE|KGE): ([-\w.]+)")
best_re = re.compile(r"^New best model saved at epoch (\d+)")
rows, last_mark, best_epochs = {}, None, []
for raw in text.splitlines():
    m = line_re.match(raw)
    if not m:
        continue
    ts, msg = pd.Timestamp(m.group(1).replace(",", ".")), m.group(2)
    if msg.startswith("Early stopping enabled"):
        last_mark = ts
    elif (mm := loss_re.match(msg)):
        e = int(mm.group(1))
        rows[e] = {"epoch": e, "loss huấn luyện": float(mm.group(2)), "_t_loss": ts,
                   "phút huấn luyện": (ts - last_mark).total_seconds() / 60 if last_mark is not None else np.nan}
        last_mark = ts
    elif (mm := val_re.match(msg)):
        e = int(mm.group(1))
        rows[e].update({"loss validation": float(mm.group(2)),
                        **{f"{k} trung vị validation": float(v) for k, v in metric_re.findall(msg)},
                        "phút validation": (ts - rows[e]["_t_loss"]).total_seconds() / 60})
        last_mark = ts
    elif (mm := best_re.match(msg)):
        best_epochs.append(int(mm.group(1)))
        last_mark = ts
TRAIN_LOG = pd.DataFrame(sorted(rows.values(), key=lambda r: r["epoch"])).drop(columns="_t_loss", errors="ignore")
nse_col = "NSE trung vị validation"
if len(TRAIN_LOG):
    TRAIN_LOG["ghi best_model.pt"] = TRAIN_LOG["epoch"].isin(best_epochs).map({True: "có", False: ""})
    TRAIN_LOG.to_csv(OUT_DIR / f"train_{EXP_NAME}_epochs.csv", index=False)
    show(f"Theo epoch - {EXP_NAME}", TRAIN_LOG.round(5))
GPU_LOG = pd.DataFrame(gpu_samples, columns=["giờ", "MiB", "%"])
GPU_LOG.to_csv(OUT_DIR / f"train_{EXP_NAME}_gpu.csv", index=False)

has_val = nse_col in TRAIN_LOG and TRAIN_LOG[nse_col].notna().any()
BEST_EPOCH = best_epochs[-1] if best_epochs else None
argmax_epoch = int(TRAIN_LOG.loc[TRAIN_LOG[nse_col].idxmax(), "epoch"]) if has_val else None
if has_val:
    show("Thời gian và bộ nhớ", pd.DataFrame([
        ("Huấn luyện (phút/epoch, trung vị)", f"{TRAIN_LOG['phút huấn luyện'].median():.2f}"),
        ("Validation (phút/lượt, trung vị từ epoch 2)", f"{TRAIN_LOG['phút validation'].iloc[1:].median():.2f}"),
        ("Validation epoch 1 (gồm dựng dataset)", f"{TRAIN_LOG['phút validation'].iloc[0]:.2f}"),
        ("Tổng thời gian tiến trình", f"{TRAIN_HOURS:.2f} giờ"),
        ("Bộ nhớ GPU 0 lớn nhất trong các lần đọc (nvidia-smi)", f"{GPU_LOG['MiB'].max():,} MiB" if len(GPU_LOG) else "chưa đọc"),
        ("Mức dùng GPU 0 trung vị trong các lần đọc", f"{GPU_LOG['%'].median():.0f}%" if len(GPU_LOG) else "chưa đọc"),
    ], columns=["mục", "giá trị"]))

n_val = int(TRAIN_LOG[nse_col].notna().sum()) if has_val else 0
checks = [("Mã thoát của tiến trình", proc.returncode, "0", proc.returncode == 0),
          ("Số thư mục run", len(runs), "1", len(runs) == 1),
          ("Số model_epoch*.pt / thư mục validation", f"{len(epoch_files)} / {len(val_dirs)}", f"{N_EPOCHS} / {N_EPOCHS}",
           len(epoch_files) == len(val_dirs) == N_EPOCHS),
          ("Số epoch có NSE validation trong log", n_val, N_EPOCHS, n_val == N_EPOCHS),
          ("Dừng sớm", "có" if "stopped early" in text else "không", "không", "stopped early" not in text),
          ("Có best_model.pt", bool(RUN_DIR and (RUN_DIR / "best_model.pt").exists()), "True",
           bool(RUN_DIR and (RUN_DIR / "best_model.pt").exists())),
          ("Epoch ghi best_model.pt sau cùng / epoch NSE validation cao nhất", f"{BEST_EPOCH} / {argmax_epoch}",
           "bằng nhau", BEST_EPOCH is not None and BEST_EPOCH == argmax_epoch),
          ("Thời gian huấn luyện", f"{TRAIN_HOURS:.2f} giờ", "<= 10 giờ", TRAIN_HOURS <= 10)]
N_HARD = 6                                                 # 6 dòng đầu thiếu là không chấm test được => dừng notebook
show("Kiểm", pd.DataFrame([{"mục": a, "giá trị": str(b), "cần": str(c), "đạt": "ĐẠT" if d else "KHÔNG",
                            "thiếu thì": "dừng" if i < N_HARD else "cảnh báo"} for i, (a, b, c, d) in enumerate(checks)]))
print(f"Thư mục run: {RUN_DIR}")
if not all(c[3] for c in checks[:N_HARD]):
    print("\n".join(text.splitlines()[-40:]))
    raise RuntimeError(f"Phần 5 CHƯA đạt - 40 dòng cuối của {STDOUT_LOG.name} in ở trên; dừng notebook")
print("=> Đạt. Chạy Phần 6." if all(c[3] for c in checks) else
      "=> Cảnh báo (dòng KHÔNG ở trên) - vẫn chạy Phần 6-8 để chấm test và lưu kết quả, xem lại sau.")




# %% Phần 6 - Chấm test mọi epoch và best_model.pt, kiểm best_model.pt
# Theo dõi test mỗi epoch (họp GVHD 25/10/2026); chọn mô hình vẫn chỉ theo NSE trung vị validation (02_Pipeline.md Mục 6.1).
# (1) best_model.pt: so từng tensor với mọi model_epochNNN.pt, phải trùng đúng một epoch và là epoch Phần 5 ghi sau cùng.
# (2) Validation: NSE, KGE trung vị 451 lưu vực từng epoch từ validation/model_epochNNN/validation_metrics.csv
#     (tester.py _save_results), đối chiếu số in trong log; epoch NSE cao nhất phải là epoch của best_model.pt.
# (3) Test 2014-2017 cho mọi epoch: một Tester kỳ test (get_tester, init_model=True), dựng dataset 451 lưu vực một lần vào
#     cached_datasets rồi gọi evaluate(epoch=e) cho từng epoch và "best". Tester đọc cache ở mọi kỳ khi
#     cache_validation_data bật, chỉ tự ghi cache ở kỳ validation (tester.py dòng 232-241) => tự điền cache trước; với
#     data_on_gpu, bản trên GPU gắn vào dataset (tester.py dòng 165-172) nên dựng một lần. Kết quả ghi như eval_run:
#     test/model_epochNNN/test_metrics.csv, test/best_model/. Chỉ giữ test_results.p của best_model.pt (notebook so sánh
#     dựng NPZ từ tệp này), xóa của các epoch khác để gọn Output.
# (4) Kiểm cache không đổi kết quả: chấm lại best_model.pt bằng Tester mới không cache (như eval_run), so NSE từng lưu vực.
# Cần chạy Phần 1-5 trước trong phiên (dùng RUN_DIR, TRAIN_LOG, BEST_EPOCH, EXP_NAME, TRAIN_HOURS, RUN_SEED, OUT_DIR,
# AUTHOR_TEST_NSE_MEDIAN, author_metrics, basins, show).
import torch
from neuralhydrology.evaluation import get_tester
from neuralhydrology.utils.errors import NoEvaluationDataError

LOG_TOL = 1e-4                                             # log in chỉ số 5 chữ số thập phân
SAME_TOL = 1e-6                                            # cùng trọng số => cùng chỉ số


def epoch_of(path):
    return int(path.stem[-3:])


def same_weights(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def period_label(cfg, period):
    # "validation 2010-2013" từ ngày bắt đầu, kết thúc trong config (không ghi cứng kỳ dữ liệu).
    start, end = getattr(cfg, f"{period}_start_date"), getattr(cfg, f"{period}_end_date")
    start, end = (s[0] if isinstance(s, list) else s for s in (start, end))
    return f"{period} {start.year}-{end.year}"


def metric_medians(results):
    # evaluate trả {lưu vực: {tần suất: {chỉ số: giá trị, "xr": ...}}}; trả Series NSE, KGE theo lưu vực.
    df = pd.DataFrame({b: {k: v for k, v in next(iter(r.values())).items() if k in ("NSE", "KGE")}
                       for b, r in results.items()}).T
    return df.reindex(columns=["NSE", "KGE"]).astype(float)


def nse_target_ids(results):
    # B3 giữ cả ID thiếu Q quá khứ; eligibility NSE phụ thuộc nhãn, không cố định 450 như B1b.
    eligible = set()
    for basin, result in results.items():
        observed = np.asarray(result['1D']['xr']['qmax_obs'].values).ravel()
        observed = observed[np.isfinite(observed)]
        if len(observed) > 1 and np.sum((observed - observed.mean()) ** 2) > 0:
            eligible.add(str(int(basin)))
    return eligible


cfg_saved = Config(RUN_DIR / "config.yml")                 # config thư viện ghi trong thư mục run
epoch_files = sorted(RUN_DIR.glob("model_epoch*.pt"))
EPOCHS = [epoch_of(p) for p in epoch_files]

# (1) epoch của best_model.pt
best_sd = torch.load(RUN_DIR / "best_model.pt", map_location="cpu", weights_only=True)
match = [epoch_of(p) for p in epoch_files if same_weights(best_sd, torch.load(p, map_location="cpu", weights_only=True))]
SAVED_EPOCH = match[0] if len(match) == 1 else None

# (2) validation theo epoch từ tệp
val_rows = []
for e in EPOCHS:
    m = pd.read_csv(RUN_DIR / "validation" / f"model_epoch{e:03d}" / "validation_metrics.csv", index_col=0)
    val_rows.append({"epoch": e, "NSE trung vị validation (tệp)": float(m["NSE"].median()),
                     "KGE trung vị validation (tệp)": float(m["KGE"].median()), "số lưu vực validation": len(m)})
CURVE = TRAIN_LOG.merge(pd.DataFrame(val_rows), on="epoch", how="outer")
CURVE["khớp log"] = ((CURVE["NSE trung vị validation (tệp)"] - CURVE["NSE trung vị validation"]).abs() <= LOG_TOL) & \
                    ((CURVE["KGE trung vị validation (tệp)"] - CURVE["KGE trung vị validation"]).abs() <= LOG_TOL)
TRUE_BEST = int(CURVE.loc[CURVE["NSE trung vị validation (tệp)"].idxmax(), "epoch"])

# (3) test mọi epoch bằng một Tester có cache
t0 = time.time()
tester = get_tester(cfg=cfg_saved, run_dir=RUN_DIR, period="test", init_model=True)
skipped = []
for b in tester.basins:
    try:
        tester.cached_datasets[b] = tester._get_dataset(b)
    except NoEvaluationDataError:
        skipped.append(b)
BUILD_MIN = (time.time() - t0) / 60
print(f"Dựng dataset test {len(tester.cached_datasets)} lưu vực: {BUILD_MIN:.1f} phút; bỏ qua {len(skipped)} {skipped}")

TEST_TARGET_EPOCHS = [SAVED_EPOCH] if SAVED_EPOCH is not None else []
test_rows, test_min, per_basin_best = [], [], None
for e in TEST_TARGET_EPOCHS + ["best"]:
    t1 = time.time()
    res = tester.evaluate(epoch=e, save_results=True, metrics=cfg_saved.metrics)
    test_min.append((time.time() - t1) / 60)
    pb = metric_medians(res)
    sub = "best_model" if e == "best" else f"model_epoch{e:03d}"
    f_metrics = RUN_DIR / "test" / sub / "test_metrics.csv"
    nse_file = float(pd.read_csv(f_metrics, index_col=0)["NSE"].median())
    if e == "best":
        per_basin_best = pb
        expected_nse_ids = nse_target_ids(res)
        actual_nse_ids = {str(int(b)) for b in pb.index[np.isfinite(pb['NSE'])]}
    else:
        (RUN_DIR / "test" / sub / "test_results.p").unlink(missing_ok=True)
    test_rows.append({"epoch": e, "NSE trung vị test": float(pb["NSE"].median()), "KGE trung vị test": float(pb["KGE"].median()),
                      "lưu vực có NSE test": int(pb["NSE"].notna().sum()), "_nse_file": nse_file})
    if e != "best" and (e % 5 == 0 or e == EPOCHS[-1]):
        print(f"  test epoch {e}: NSE trung vị {test_rows[-1]['NSE trung vị test']:.4f}, {test_min[-1]:.2f} phút")
TEST_ALL = pd.DataFrame(test_rows)
best_row = TEST_ALL[TEST_ALL["epoch"] == "best"].iloc[0]
TEST_EPOCHS = TEST_ALL[TEST_ALL["epoch"] != "best"].astype({"epoch": int}).drop(columns="_nse_file")
CURVE = CURVE.merge(TEST_EPOCHS, on="epoch", how="left")
CURVE["ghi chú"] = [("best_model.pt" if e == SAVED_EPOCH else "") + (" + NSE val cao nhất" if e == TRUE_BEST else "")
                    for e in CURVE["epoch"]]
CURVE.to_csv(OUT_DIR / f"curve_{EXP_NAME}.csv", index=False)
show(f"Theo epoch - {EXP_NAME} ({period_label(cfg_saved, 'validation')}, {period_label(cfg_saved, 'test')}, "
     f"trung vị {len(basins)} lưu vực)",
     CURVE[["epoch", "loss huấn luyện", "loss validation", "NSE trung vị validation (tệp)", "KGE trung vị validation (tệp)",
            "NSE trung vị test", "KGE trung vị test", "ghi chú"]].round(5))
TEST_EVAL_MIN = float(np.median(test_min))
print(f"Chấm test: trung vị {TEST_EVAL_MIN:.2f} phút/epoch, tổng {sum(test_min) + BUILD_MIN:.1f} phút kể cả dựng dataset")

# (4) chấm lại best_model.pt bằng Tester mới không cache, không ghi tệp (như eval_run)
t1 = time.time()
fresh = metric_medians(get_tester(cfg=cfg_saved, run_dir=RUN_DIR, period="test", init_model=True)
                       .evaluate(epoch="best", save_results=False, metrics=cfg_saved.metrics))
FRESH_MIN = (time.time() - t1) / 60
both = per_basin_best.join(fresh, rsuffix="_fresh", how="outer")
diff_fresh = float((both["NSE"] - both["NSE_fresh"]).abs().max())
nan_same = bool((both["NSE"].isna() == both["NSE_fresh"].isna()).all())

ep_saved = TEST_EPOCHS.set_index("epoch").loc[SAVED_EPOCH] if SAVED_EPOCH in EPOCHS else None
show(f"{period_label(cfg_saved, 'test')} - {EXP_NAME}", pd.DataFrame([
    {"mô hình": f"best_model.pt (epoch {SAVED_EPOCH})", "NSE trung vị test": best_row["NSE trung vị test"],
     "KGE trung vị test": best_row["KGE trung vị test"], "lưu vực có NSE test": best_row["lưu vực có NSE test"]},
    {"mô hình": "tác giả (best_model.pt, Zenodo)", "NSE trung vị test": AUTHOR_TEST_NSE_MEDIAN,
     "KGE trung vị test": float(author_metrics["KGE"].median()),
     "lưu vực có NSE test": int(author_metrics["NSE"].notna().sum())}]).round(5))

SUMMARY = {"seed": RUN_SEED, "experiment_name": EXP_NAME, "run_dir": RUN_DIR.name, "n_epochs": len(EPOCHS),
           "saved_epoch": SAVED_EPOCH, "true_best_epoch": TRUE_BEST,
           "val_nse_median_best_model": float(CURVE.set_index("epoch").loc[SAVED_EPOCH, "NSE trung vị validation (tệp)"])
           if SAVED_EPOCH else None,
           "test_nse_median_best_model": float(best_row["NSE trung vị test"]),
           "test_kge_median_best_model": float(best_row["KGE trung vị test"]),
           "author_test_nse_median": AUTHOR_TEST_NSE_MEDIAN, "train_hours": TRAIN_HOURS,
           "test_eval_minutes_median": TEST_EVAL_MIN, "test_build_minutes": BUILD_MIN,
           "library_commit": NH_COMMIT}
(OUT_DIR / f"summary_{EXP_NAME}.json").write_text(json.dumps(SUMMARY, indent=2))

checks = [("best_model.pt trùng tensor với đúng 1 epoch", match, "1 epoch", len(match) == 1),
          ("Epoch best_model.pt = epoch Phần 5 ghi sau cùng = epoch NSE validation cao nhất (tệp)",
           f"{SAVED_EPOCH} / {BEST_EPOCH} / {TRUE_BEST}", "bằng nhau", SAVED_EPOCH == BEST_EPOCH == TRUE_BEST),
          ("NSE, KGE validation tệp khớp log (từng epoch)", f"{int(CURVE['khớp log'].sum())} / {len(CURVE)}",
           f"sai lệch <= {LOG_TOL}", bool(CURVE["khớp log"].all())),
          ("Validation đủ danh sách lưu vực mỗi epoch", sorted(CURVE["số lưu vực validation"].unique().tolist()), str(len(basins)),
           CURVE["số lưu vực validation"].eq(len(basins)).all()),
          ("Có test_metrics.csv cho epoch chọn + best", f"{TEST_EPOCHS['NSE trung vị test'].notna().sum()} + 1",
           f"{len(TEST_TARGET_EPOCHS)} + 1", len(TEST_TARGET_EPOCHS) == 1 and TEST_EPOCHS["NSE trung vị test"].notna().sum() == 1),
          ("NSE trung vị test: kết quả trả về khớp tệp ghi", f"{(TEST_ALL['NSE trung vị test'] - TEST_ALL['_nse_file']).abs().max():.1e}",
           f"<= {SAME_TOL}", (TEST_ALL["NSE trung vị test"] - TEST_ALL["_nse_file"]).abs().max() <= SAME_TOL),
          ("Test best_model.pt = test epoch cùng trọng số (NSE trung vị)",
           f"{abs(best_row['NSE trung vị test'] - ep_saved['NSE trung vị test']):.1e}" if ep_saved is not None else "-",
           f"<= {SAME_TOL}", ep_saved is not None and abs(best_row["NSE trung vị test"] - ep_saved["NSE trung vị test"]) <= SAME_TOL),
          ("Có cache / không cache: lệch NSE lớn nhất từng lưu vực (best_model.pt)", f"{diff_fresh:.1e}, NaN trùng: {nan_same}",
           f"<= {SAME_TOL}, NaN trùng", diff_fresh <= SAME_TOL and nan_same),
          ("ID có NSE test khớp ID có nhãn đủ và biến thiên", len(actual_nse_ids),
           str(len(expected_nse_ids)), actual_nse_ids == expected_nse_ids),
          ("Chỉ còn test_results.p của best_model.pt", len(list((RUN_DIR / "test").glob("*/test_results.p"))), "1",
           len(list((RUN_DIR / "test").glob("*/test_results.p"))) == 1)]
show("Kiểm", pd.DataFrame([{"mục": a, "giá trị": str(b), "cần": c, "đạt": "ĐẠT" if d else "KHÔNG"} for a, b, c, d in checks]))
EVALUATION_CHECKS_OK = bool(all(c[3] for c in checks))
SUMMARY.update(evaluation_checks_passed=EVALUATION_CHECKS_OK,
    expected_test_NSE_IDs=len(expected_nse_ids), actual_test_NSE_IDs=len(actual_nse_ids))
(OUT_DIR / f"summary_{EXP_NAME}.json").write_text(json.dumps(SUMMARY, indent=2), encoding='utf-8')
pd.DataFrame([{'check': a, 'actual': str(b), 'expected': c, 'passed': bool(d)}
              for a, b, c, d in checks]).to_csv(OUT_DIR / f'evaluation_checks_{EXP_NAME}.csv', index=False)
print(f"Tester không cache chấm best_model.pt: {FRESH_MIN:.1f} phút")
# Không raise: huấn luyện đã xong, Phần 7-8 vẫn phải vẽ, ghi môi trường và dọn thư mục; dòng KHÔNG xem lại ở notebook so sánh
print("=> Đạt. Chạy Phần 7." if all(c[3] for c in checks) else
      "=> CHƯA đạt (dòng KHÔNG ở trên) - vẫn chạy Phần 7-8 để lưu kết quả, xem lại sau.")




# %% Phần 6.5 - Suy luận kịch bản thiếu nguồn kỳ test (S0, S1_Q1/3/7, S2, S3, S4) và xuất 7 hợp đồng NPZ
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

# %% Phần 7 - Hình đường học theo epoch và loss theo bước
# Một hình 4 ô (chữ trong hình tiếng Anh, chú thích tiếng Việt in ngay dưới bằng caption):
#   (a) loss NSE* trung bình theo epoch của kỳ huấn luyện và validation (log Phần 5);
#   (b) NSE trung vị validation và test theo epoch (Phần 6), vạch epoch best_model.pt;
#   (c) KGE trung vị validation và test theo epoch (thư viện tính cùng NSE, metrics: [NSE, KGE]);
#   (d) loss huấn luyện theo bước đọc từ tệp sự kiện tensorboard trong thư mục run (thẻ train/total_loss, ghi mỗi
#       log_interval bước - logger.py dòng 105-127) kèm trung bình trượt, trục ngang đổi ra epoch.
# Kỳ validation, test lấy từ config; lưu b3_output/Figures/B3_Curve_<tên run>.png, tải về đặt ở
# Workspace/05_Training/08_B3_LamaHCEExt_Train/Figures/.
# Cần chạy Phần 1-6 trước trong phiên (dùng CURVE, SAVED_EPOCH, RUN_DIR, cfg_saved, period_label, EXP_NAME, RUN_SEED,
# OUT_DIR, basins).
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

STEP_TAG = "train/total_loss"


def caption(text):
    # Chú thích tiếng Việt in ngay dưới hình (chữ trong hình tiếng Anh).
    print(f"Hình: {text}")


def vn(x, digits=3):
    # Số thập phân trong chú thích tiếng Việt dùng dấu phẩy.
    return f"{x:.{digits}f}".replace(".", ",")


# Loss theo bước từ tensorboard
ea = EventAccumulator(str(RUN_DIR), size_guidance={"scalars": 0})
ea.Reload()
steps = pd.DataFrame([(ev.step, ev.value) for ev in ea.Scalars(STEP_TAG)], columns=["step", "loss"]) \
    if STEP_TAG in ea.Tags()["scalars"] else pd.DataFrame(columns=["step", "loss"])
n_epochs = int(CURVE["epoch"].max())
steps_per_epoch = steps["step"].max() / n_epochs if len(steps) else np.nan
steps["epoch"] = steps["step"] / steps_per_epoch
window = int(min(200, max(5, len(steps) // 20)))           # điểm ghi (mỗi log_interval bước)
steps["trung bình trượt"] = steps["loss"].rolling(window, center=True, min_periods=1).mean()
steps.to_csv(OUT_DIR / f"steps_{EXP_NAME}.csv", index=False)

lab_val, lab_test = period_label(cfg_saved, "validation"), period_label(cfg_saved, "test")
FIG_DIR = OUT_DIR / "Figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
ax = axes[0, 0]
ax.plot(CURVE["epoch"], CURVE["loss huấn luyện"], "o-", ms=3, label="train")
ax.plot(CURVE["epoch"], CURVE["loss validation"], "s-", ms=3, label=lab_val)
ax.set(xlabel="epoch", ylabel="mean NSE* loss", title="(a) Loss per epoch")
for ax, metric, title in [(axes[0, 1], "NSE", "(b) Median NSE per epoch"), (axes[1, 0], "KGE", "(c) Median KGE per epoch")]:
    ax.plot(CURVE["epoch"], CURVE[f"{metric} trung vị validation (tệp)"], "o-", ms=3, color="C2", label=lab_val)
    ax.plot(CURVE["epoch"], CURVE[f"{metric} trung vị test"], "*", ms=9, color="C3", label=f"{lab_test} (best)")
    ax.set(xlabel="epoch", ylabel=f"median {metric} of {len(basins)} basins", title=title)
ax = axes[1, 1]
ax.plot(steps["epoch"], steps["loss"], lw=0.4, alpha=0.35, color="C0", label=f"every {cfg_saved.log_interval} steps")
ax.plot(steps["epoch"], steps["trung bình trượt"], lw=1.5, color="C1", label=f"moving average ({window} points)")
ax.set(xlabel="epoch", ylabel="NSE* loss per batch", title="(d) Training loss per step")
for ax in axes.flat:
    if SAVED_EPOCH is not None and ax is not axes[1, 1]:
        ax.axvline(SAVED_EPOCH, color="grey", ls="--", lw=1, label=f"best_model.pt (epoch {SAVED_EPOCH})")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.20), ncol=2)
fig.suptitle(f"B3 Sequential Forecast LSTM, qmean + qmax in mm/day, {MASK_LEVEL}, seed {RUN_SEED}: learning curves ({n_epochs} epochs)")
fig.tight_layout(h_pad=4.0)
fig_path = FIG_DIR / f"B3_Curve_{EXP_NAME}.png"
fig.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.show()
best = CURVE.set_index("epoch").loc[SAVED_EPOCH] if SAVED_EPOCH is not None else None
caption(f"đường học của hạt giống {RUN_SEED} qua {n_epochs} epoch. (a) loss NSE* trung bình mỗi epoch của kỳ huấn luyện "
        f"và kỳ validation; loss huấn luyện giảm trong khi loss validation tăng là dấu hiệu quá khớp. (b), (c) NSE và KGE "
        f"trung vị {len(basins)} lưu vực của kỳ validation (dùng để chọn mô hình) và kỳ test (chỉ để theo dõi); vạch xám là "
        f"epoch lưu thành best_model.pt"
        + (f" (epoch {SAVED_EPOCH}: NSE validation {vn(best['NSE trung vị validation (tệp)'])}, "
           f"NSE test {vn(best['NSE trung vị test'])})" if best is not None else "")
        + f". (d) loss của từng lô {cfg_saved.batch_size} mẫu, ghi mỗi {cfg_saved.log_interval} bước ({len(steps)} điểm), đường cam là "
        f"trung bình trượt {window} điểm; trục ngang đổi ra epoch ({steps_per_epoch:.0f} bước/epoch).")
print(f"Đã lưu {fig_path}")
print("=> Đạt. Chạy Phần 8." if len(steps) else "=> CHƯA có loss theo bước (không đọc được tệp tensorboard) - xem lại.")




# %% Phần 8 - Lưu nguồn B2/B1b, môi trường và manifest
# Manifest bao phủ cả config, trọng số, summary, curve, environment; không cần giữ cây Q tạm.
from importlib import metadata
ENV_LIBS=['neuralhydrology','torch','numpy','pandas','xarray','scipy','numba','ruamel.yaml','tensorboard']
installed=json.loads(metadata.distribution('neuralhydrology').read_text('direct_url.json'))['vcs_info']['commit_id']
if installed!=NH_COMMIT:
    raise ValueError('Commit thư viện thay đổi trong phiên.')
SUMMARY.update(step='LOCO_component_ablation',loco_variant=LOCO_VARIANT,n_params=int(n_params),n_train_samples=int(n_samples),scenarios_elapsed_s=TEST_SCENARIOS_REPORT['elapsed_seconds'],mask_level=MASK_LEVEL,nan_step_probability=P_STEP,nan_sequence_probability=P_SEQUENCE,
    ready_for_evaluation=EVALUATION_CHECKS_OK,B1b_source=B1_IDENTITY,B2_source=B2_IDENTITY,mask_preflight=B3_PREFLIGHT)
(OUT_DIR/f'summary_{EXP_NAME}.json').write_text(json.dumps(SUMMARY,ensure_ascii=False,indent=2),encoding='utf-8')
env={'seed':RUN_SEED,'experiment_name':EXP_NAME,'run_dir':RUN_DIR.relative_to(WORK_DIR).as_posix(),
    'notebook':f'19_LOCO_{LOCO_VARIANT}_Seed{RUN_SEED}','step':'LOCO_component_ablation','loco_variant':LOCO_VARIANT,'basedataset_patch':BASEDATASET_PATCH,'python':sys.version.split()[0],
    'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu','neuralhydrology_commit':NH_COMMIT,
    'config_sha256':sha256(RUN_DIR/'config.yml'),'libs':{name:metadata.version(name) for name in ENV_LIBS},
    'protocol':{'epochs':cfg_saved.epochs,'early_stopping_patience':cfg_saved.early_stopping_patience,
        'data_on_gpu':cfg_saved.data_on_gpu,'test_every_epoch':True,'deterministic':False},
    'summary':SUMMARY,'q_inputs':Q_USE,'mask_level':MASK_LEVEL,
     'masking':{'nan_step_probability':P_STEP,'nan_sequence_probability':P_SEQUENCE,'training_only':True},
     'B2_source':B2_IDENTITY,'mask_preflight':B3_PREFLIGHT,'B1b_source':B1_IDENTITY,'T4_check_sha256':sha256(T4_REPORT_PATH),
    'q_dir_note':'Phần 3 dựng lại đúng quy trình B1b Version 1; hai cột Q mm/ngày; không đổi đơn vị lần hai.'}
(OUT_DIR/'environment.json').write_text(json.dumps(env,ensure_ascii=False,indent=2),encoding='utf-8')
files=sorted(p for directory in (RUN_DIR,OUT_DIR,CFG_DIR) for p in directory.rglob('*') if p.is_file() and p.name!='manifest.csv')
manifest=pd.DataFrame([{'file':p.relative_to(WORK_DIR).as_posix(),'bytes':p.stat().st_size,'sha256':sha256(p)} for p in files])
manifest.to_csv(OUT_DIR/'manifest.csv',index=False)
check_manifest(WORK_DIR,OUT_DIR/'manifest.csv',[RUN_DIR/'config.yml',OUT_DIR/'environment.json'])
if not Q_DIR.resolve().is_relative_to(WORK_DIR.resolve()) or Q_DIR.name!='LamaH_q_m3s_input':
    raise ValueError('Thư mục Q tạm ngoài working; không xóa.')
shutil.rmtree(Q_DIR)
show('Output B3 và hash',manifest.assign(sha256=manifest.sha256.str[:12]))
if not EVALUATION_CHECKS_OK:
    raise RuntimeError('Đã lưu log, trọng số và audit, nhưng kiểm checkpoint/evaluation chưa đạt; '
                       'không bàn giao run này cho Compare như kết quả hợp lệ.')
print('Hoàn tất B3 seed',RUN_SEED,'; Save Version rồi gắn đủ sáu Output vào 09_B3_LamaHCEExt_Compare.')
