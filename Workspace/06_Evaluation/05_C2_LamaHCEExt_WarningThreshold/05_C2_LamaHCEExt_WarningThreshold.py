# %% [markdown]
# # 05_C2_LamaHCEExt_WarningThreshold
#
# Ngưỡng phát cảnh báo lũ trên dự báo C2. Ngưỡng quan trắc (Gumbel A1) giữ nguyên; dự báo phát cảnh báo khi vượt
# f x ngưỡng, f = 0,50-1,00 bước 0,05. f chọn riêng cho từng cấu hình C2 trên kỳ validation 2010-2013 (CSI cộng số
# trận của 3 hạt giống), rồi chấm trên test 2014-2017. Không huấn luyện: dự báo validation bằng best_model.pt của
# 24 run C2 trên T4. Kaggle: Copy & Edit từ 01_D1_LamaHCEExt_Inference Version 2 (giữ ảnh cu128 và Input), thêm
# Output 01_A1_LamaHCEExt_Explore Version 3. Hướng dẫn: 05_C2_LamaHCEExt_WarningThreshold.md.
#
# MỤC LỤC
#   Phần 1 - Nguồn, manifest và hợp đồng C2 (giữ nguyên văn từ D1)
#   Phần 2 - Hàm dự báo dùng config, checkpoint, scaler đã lưu (giữ nguyên văn từ D1)
#   Phần 3 - Hàm đọc ngưỡng A1 và chấm sự kiện (giữ nguyên văn từ bộ đánh giá)
#   Phần 4 - Cài thư viện, nạp 24 run C2, ngưỡng A1, quan trắc validation
#   Phần 5 - Dự báo kỳ validation trên T4, kiểm NSE với bàn giao C2
#   Phần 6 - Quét hệ số f trên validation và test
#   Phần 7 - Chọn f trên validation, chấm test
#   Phần 8 - Hình
#   Phần 9 - Lưu bảng, environment, manifest

# %% Phần 1 - Nguồn, manifest và hợp đồng C2
from pathlib import Path, PurePosixPath
import hashlib
import json
import platform
import subprocess
import sys
from importlib import metadata


MODEL_FILES = ("config.yml", "best_model.pt", "train_data/train_data_scaler.yml")
C2_DEFAULT = "SF_gru_L2_x1_lr1e-3_C2_seed111"


def install_library(commit, mamba_cpu=False):
    packages = ("ruamel.yaml", "tensorboard", "psutil") if mamba_cpu else ("ruamel.yaml", "tensorboard")
    dependencies = [p for p in packages if not package_installed(p)]
    if mamba_cpu:
        dependencies.append("mambapy==1.2.0")
    if dependencies:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", *dependencies])
    if installed_commit() != commit:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--force-reinstall", "--no-deps", "--quiet",
                               f"git+https://github.com/Ticasslo/neuralhydrology.git@{commit}"])
    if installed_commit() != commit:
        raise RuntimeError("Bản thư viện đang cài khác commit đã ghim.")


def package_installed(name):
    try:
        metadata.version(name)
    except metadata.PackageNotFoundError:
        return False
    return True


def installed_commit():
    try:
        source = metadata.distribution("neuralhydrology").read_text("direct_url.json")
        return json.loads(source or "{}").get("vcs_info", {}).get("commit_id")
    except metadata.PackageNotFoundError:
        return None


def install_mamba_cuda(input_root):
    import torch

    path = unique_file(input_root, "build_info.json")
    info = read_json(path)
    expected = {key: info[key] for key in ("python", "torch", "torch_cuda")}
    expected["gpu_cc"] = (7, 5)
    actual = dict(python=platform.python_version(), torch=torch.__version__, torch_cuda=torch.version.cuda,
                  gpu_cc=torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None)
    mismatches = [f"{key}: đang là {value!r}, wheel cần {expected[key]!r}"
                  for key, value in actual.items() if value != expected[key]]
    if mismatches:
        raise ValueError(f"Môi trường D1 khác wheel từ {path}: " + " | ".join(mismatches)
                         + ". Chạy bằng ảnh T4 cu128 của notebook C2 đã lưu.")
    wheels = [contained_file(path.parent, name) for name in info["wheels"]]
    if any(sha256(p) != info["wheels"][p.name] for p in wheels):
        raise ValueError("SHA-256 wheel Mamba sai.")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", *map(str, wheels)])


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def locate_raw(root):
    candidates = {p.parents[2] for p in root.rglob("Gauge_attributes.csv")
                  if p.parent.name == "1_attributes" and p.parent.parent.name == "D_gauges"
                  and (p.parents[2] / "A_basins_total_upstrm/1_attributes/Catchment_attributes.csv").is_file()}
    if len(candidates) != 1:
        raise ValueError(f"Cần đúng một thư mục dữ liệu LamaH Extended, tìm thấy {len(candidates)}.")
    return candidates.pop()


def compare_inputs(input_root):
    a3 = unique_file(input_root, "A3_persistence_predictions.npz").parent
    context, paths = read_context(a3)
    if len(context["ids"]) != 451:
        raise ValueError("Cần đúng 451 lưu vực theo mốc A3.")
    compare = unique_file(input_root, "c2_summary.json").parent
    records, _, _, _ = c2_records(compare, paths)
    return context, compare, records


def record_run(record):
    return f"SF_{record['conf']}_C2_seed{record['seed']}"


def c2_train_sources(root, records):
    env_paths = {}
    for path in root.rglob("environment.json"):
        if path.parent.name == "c_output":
            env_paths.setdefault(sha256(path), []).append(path)
    sources = {}
    for record in records:
        handoff = record["handoff"]
        candidates = env_paths.get(record["source"]["environment_sha256"], [])
        if len(candidates) != 1:
            raise FileNotFoundError(f"Cần đúng một Output Version 1 của {record['train_notebook']}.")
        path = candidates[0]
        env = read_json(path)
        if (env["run_dir"] != handoff["thư mục run"] or env["notebook"] != record["train_notebook"]
                or env["neuralhydrology_commit"] != FREEZE_C or env["summary"]["status"] != "xong"
                or env["summary"]["saved_epoch"] != record["epoch"]
                or env["summary"]["n_params"] != record["cfg"]["n_params"]
                or env["config_sha256"] != handoff["sha256 config.yml"]):
            raise ValueError(f"Nguồn huấn luyện khác bàn giao: {record['train_notebook']}")
        run = env["run_dir"]
        files = {name: contained_file(path.parent.parent, f"{run}/{name}") for name in MODEL_FILES}
        if any(sha256(file) != handoff[f"sha256 {file.name}"] for file in files.values()):
            raise ValueError(f"Checkpoint, config hoặc scaler sai hash: {record['train_notebook']}")
        sources[record_run(record)] = files
    return sources


def export_manifest(root, paths):
    table = pd.DataFrame(dict(file=p.relative_to(root).as_posix(), bytes=p.stat().st_size, sha256=sha256(p)) for p in paths)
    table.to_csv(root / "manifest.csv", index=False)


def c2_winners(records):
    # Mỗi cấu hình lấy một seed theo validation. Tie-break seed nhỏ hơn.
    winners = {}
    for record in sorted(records, key=lambda r: (-r["seed_info"]["val"], r["seed"], r["conf"])):
        winners.setdefault(record["conf"], record)
    return list(winners.values())


def d_demo_sources(input_root, context, c2_compare_dir):
    summary_path = unique_file(input_root, "d_summary.json", required=False)
    if summary_path is None:
        return None, [], {}
    d_root = summary_path.parent
    files, _ = verified_manifest(d_root)
    required = {"d_summary.json", "D_handoff.csv", "D_demo_runs.csv"}
    if not required.issubset(files):
        raise ValueError(f"{D_COMPARE_NOTEBOOK}: thiếu tệp bàn giao {sorted(required - set(files))}.")
    summary = read_json(files["d_summary.json"])
    s4d_inc = summary.get("S4D_included")
    if not isinstance(s4d_inc, bool):
        raise ValueError("d_summary.json thiếu cờ boolean S4D_included.")
    expected_confs = list(D_CONFIGS if s4d_inc else D_CONFIGS[:-1])
    inputs = summary.get("inputs") or {}
    if (summary.get("complete") is not True or summary.get("notebook") != D_COMPARE_NOTEBOOK
            or summary.get("step") != "D" or summary.get("library_commit") != FREEZE_C
            or summary.get("configs") != expected_confs
            or inputs.get("C2_manifest_sha256") != sha256(Path(c2_compare_dir) / "manifest.csv")):
        raise ValueError("Bàn giao D Compare chưa hoàn tất hoặc khác C2 Compare / freeze-C.")
    handoff = pd.read_csv(files["D_handoff.csv"]).set_index(["configuration", "seed"], verify_integrity=True)
    demo_runs = pd.read_csv(files["D_demo_runs.csv"])
    if len(demo_runs) != len(expected_confs) or set(demo_runs["configuration"]) != set(expected_confs):
        raise ValueError("D_demo_runs.csv không khớp danh sách cấu hình D.")
    env_paths = {}
    for path in Path(input_root).rglob("environment.json"):
        if path.parent.name == "c_output":
            env_paths.setdefault(sha256(path), []).append(path)
    ref_base = Forecast(name="A3", sim=context["persistence"], raw=context["persistence"], **context).validate()
    records, sources = [], {}
    for _, demo_row in demo_runs.iterrows():
        conf, seed = str(demo_row["configuration"]), int(demo_row["seed"])
        h_row = handoff.loc[(conf, seed)]
        run = str(h_row["run"])
        if run != str(demo_row["run"]) or str(h_row["demo"]).lower() != "true":
            raise ValueError(f"D_demo_runs.csv lệch D_handoff.csv tại {run}.")
        rel = str(h_row["contract_npz"])
        if rel not in files or sha256(files[rel]) != str(h_row["sha256_contract_npz"]):
            raise ValueError(f"NPZ D thiếu hoặc sai SHA-256: {rel}")
        ref = read_contract(files[rel])
        check_same_context(ref_base, ref)
        ref.obs, ref.persistence, ref.area = context["obs"], context["persistence"], context["area"]
        candidates = env_paths.get(str(h_row["sha256_environment_json"]), [])
        if len(candidates) != 1:
            raise FileNotFoundError(f"Cần gắn đúng một Output huấn luyện của {h_row['notebook']} cho {run}.")
        env_path = candidates[0]
        env = read_json(env_path)
        run_dir = str(h_row["run_dir"])
        if (env.get("run_dir") != run_dir or env.get("notebook") != str(h_row["notebook"])
                or env.get("neuralhydrology_commit") != FREEZE_C
                or env.get("summary", {}).get("status") != "xong"
                or env.get("summary", {}).get("seq_length") != 730
                or env.get("summary", {}).get("saved_epoch") != int(h_row["selected_epoch"])
                or env.get("summary", {}).get("n_params") != int(h_row["n_params"])
                or env.get("config_sha256") != str(h_row["sha256_config_yml"])):
            raise ValueError(f"Nguồn huấn luyện D khác D_handoff.csv: {h_row['notebook']}")
        sha_keys = {"config.yml": "sha256_config_yml", "best_model.pt": "sha256_best_model_pt",
                    "train_data/train_data_scaler.yml": "sha256_train_data_scaler_yml"}
        model_files = {name: contained_file(env_path.parent.parent, f"{run_dir}/{name}") for name in MODEL_FILES}
        if any(sha256(f) != str(h_row[sha_keys[name]]) for name, f in model_files.items()):
            raise ValueError(f"Checkpoint, config hoặc scaler D sai SHA-256: {h_row['notebook']}")
        sources[run] = model_files
        records.append(dict(
            run=run, conf=conf, core=str(h_row["core"]), seed=seed, epoch=int(h_row["selected_epoch"]),
            n_params=int(h_row["n_params"]), seq_length=730, contract=files[rel], forecast=ref,
            notebook=str(h_row["notebook"]),
        ))
    return d_root, records, sources


def audit_prediction(series, ref, index):
    prediction, observation = align_basin_lead(*series, ref.dates, ref.lead)
    result = dict(days=len(ref.dates),
                max_obs_abs_error=compare_arrays(observation, ref.obs[:, index], 1e-5, 1e-5),
                max_raw_abs_error=compare_arrays(prediction, ref.raw[:, index], PRED_ATOL, PRED_RTOL),
                max_clip_abs_error=compare_arrays(np.maximum(prediction, 0), ref.sim[:, index], PRED_ATOL, PRED_RTOL))
    return prediction, result

import numpy as np
import pandas as pd

from dataclasses import dataclass, field
import itertools
import math
import re

METRICS = ("NSE", "PNSE", "KGE", "r", "alpha", "beta")

FREEZE_C = "db6dc1ffcd8c14994cd80be3ed8ff417002c01a1"

C2_NOTEBOOK = "13_C2_LamaHCEExt_Compare"

C2_CONFIGS = ("lstm_L2_x1_lr1e-3", "gru_L2_x1_lr1e-3", "transformer_L2_x1_lr1e-3",
              "transformer_L2_x3_lr5e-4", "s4d_L4_x1_lr1e-3", "s4d_L4_x3_lr1e-3",
              "mamba_L2_x1_lr1e-3", "mamba_L4_x3_lr1e-3")

C2_SEEDS = (111, 222, 333)

D_CONFIGS = ("lstm_L2_x1_lr1e-3", "mamba_L2_x1_lr1e-3", "s4d_L4_x1_lr1e-3")

D_COMPARE_NOTEBOOK = "17_D_LamaHCEExt_Compare"

LOG_FLOOR_MM_DAY = 1e-6

TEST_START, TEST_END = "2014-01-01", "2017-12-31"

SUPPLEMENTARY_EVENT_TOLERANCE_DAYS = 1

def primary_event_tolerance_days(lead, forecast_horizon=None):
    """Dung sai của chính hạn đang chấm; tổng số hạn chỉ kiểm hợp đồng."""
    if not isinstance(lead, int) or isinstance(lead, bool) or not 1 <= lead <= 7:
        raise ValueError("lead phải là số nguyên 1–7")
    horizon = lead if forecast_horizon is None else forecast_horizon
    if (not isinstance(horizon, int) or isinstance(horizon, bool)
            or not lead <= horizon <= 7):
        raise ValueError("forecast_horizon phải là số nguyên từ lead đến 7")
    return lead // 3

def basin_id(value):
    value = str(value).strip()
    if not value.isdecimal():
        raise ValueError(f"ID không phải số nguyên không âm: {value!r}")
    return str(int(value))

@dataclass
class Forecast:
    name: str
    dates: pd.DatetimeIndex
    ids: tuple
    area: np.ndarray
    obs: np.ndarray
    sim: np.ndarray
    persistence: np.ndarray
    raw: np.ndarray
    period: str = "test"
    scenario: str = "S0"
    lead: int = 1
    seed: int | None = None
    native_obs: np.ndarray | None = None
    metadata: dict = field(default_factory=dict)

    def validate(self):
        self.dates = pd.DatetimeIndex(self.dates).as_unit("ns")
        if (len(self.dates) == 0 or self.dates.hasnans or self.dates.has_duplicates
                or self.dates.tz is not None or not self.dates.equals(self.dates.normalize())
                or not self.dates.equals(pd.date_range(self.dates[0], self.dates[-1], freq="D"))):
            raise ValueError("Cần lịch ngày liên tục, duy nhất, tăng dần, không múi giờ")
        normalized = tuple(basin_id(x) for x in self.ids)
        if not normalized or len(set(normalized)) != len(normalized):
            raise ValueError("ID rỗng hoặc trùng sau chuẩn hóa")
        self.ids = normalized
        if "forecast_horizon" in self.metadata and self.metadata["forecast_horizon"] is None:
            raise ValueError("forecast_horizon khai báo trong metadata phải là số nguyên")
        primary_event_tolerance_days(self.lead, self.metadata.get("forecast_horizon"))
        if not self.name or not self.period or not self.scenario:
            raise ValueError("Thiếu tên, kỳ hoặc kịch bản")
        if any(re.fullmatch(r"[A-Za-z0-9_-]+", value) is None for value in (self.period, self.scenario)):
            raise ValueError("Tên kỳ/kịch bản chỉ gồm chữ ASCII, số, gạch dưới hoặc gạch nối")
        self.area = np.asarray(self.area, dtype=np.float64)
        if self.area.shape != (len(self.ids),) or not np.isfinite(self.area).all() or (self.area <= 0).any():
            raise ValueError("area_gov phải hữu hạn, dương và khớp ID")
        shape = (len(self.dates), len(self.ids))
        for name in ("obs", "sim", "persistence", "raw", "native_obs"):
            value = getattr(self, name)
            if value is None and name == "native_obs":
                continue
            value = np.asarray(value, dtype=np.float64)
            if value.shape != shape or np.isinf(value).any():
                raise ValueError(f"{name}: sai kích thước hoặc có vô cực")
            if name in {"obs", "persistence", "native_obs"} and (value[np.isfinite(value)] < 0).any():
                raise ValueError(f"{name}: có quan trắc âm sau hợp đồng loader")
            setattr(self, name, value)
        return self

    @property
    def group(self):
        return self.period, self.scenario, self.lead

def check_same_context(left, right):
    if (not left.dates.equals(right.dates) or left.ids != right.ids
            or not np.array_equal(left.area, right.area)):
        raise ValueError("Các dự báo so sánh khác lịch, ID hoặc diện tích")
    for key in ("obs", "persistence"):
        if not np.array_equal(getattr(left, key), getattr(right, key), equal_nan=True):
            raise ValueError(f"Khác {key} chuẩn; không tự thay chuỗi hoặc nới mặt nạ")

def metrics(obs, sim, persistence=None, mask=None):
    arrays = [np.asarray(x, dtype=np.float64) for x in (obs, sim)]
    if persistence is not None:
        arrays.append(np.asarray(persistence, dtype=np.float64))
    if any(x.ndim != 1 or x.shape != arrays[0].shape for x in arrays):
        raise ValueError("Chuỗi phải 1D và cùng kích thước")
    if any(np.isinf(x).any() for x in arrays):
        raise ValueError("Có vô cực trong chuỗi")
    if mask is None:
        mask = np.logical_and.reduce([np.isfinite(x) for x in arrays])
    else:
        mask = np.asarray(mask)
        if mask.dtype != np.bool_ or mask.shape != arrays[0].shape:
            raise ValueError("mask phải boolean cùng kích thước")
        if any(not np.isfinite(x[mask]).all() for x in arrays):
            raise ValueError("mask chọn ngày không hữu hạn")
    result = {key: np.nan for key in METRICS}
    result.update({key + "_status": "no_valid_pairs" for key in METRICS})
    result.update(n=int(mask.sum()), sse_model=np.nan, sse_persistence=np.nan, obs_tss=np.nan)
    if not result["n"]:
        return result
    observed, predicted = [x[mask] for x in arrays[:2]]
    obs_constant = bool(np.all(observed == observed[0]))
    sim_constant = bool(np.all(predicted == predicted[0]))
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        mo = float(observed[0]) if obs_constant else float(observed.mean())
        ms = float(predicted[0]) if sim_constant else float(predicted.mean())
        co, cs = observed - mo, predicted - ms
        vo = 0.0 if obs_constant else float(np.sum(co ** 2))
        vs = 0.0 if sim_constant else float(np.sum(cs ** 2))
        sse = float(np.sum((predicted - observed) ** 2))
        result.update(sse_model=sse, obs_tss=vo)
        if vo > 0:
            result.update(NSE=1 - sse / vo, NSE_status="ok", alpha=math.sqrt(vs / vo), alpha_status="ok")
        else:
            result.update(NSE_status="obs_zero_variance", alpha_status="obs_zero_variance")
        if mo != 0:
            result.update(beta=ms / mo, beta_status="ok")
        else:
            result["beta_status"] = "obs_mean_zero"
        if result["n"] < 2:
            result["r_status"] = "insufficient_pairs"
        elif vo == 0:
            result["r_status"] = "obs_zero_variance"
        elif vs == 0:
            result["r_status"] = "sim_constant"
        else:
            r = float(np.dot(co / math.sqrt(vo), cs / math.sqrt(vs)))
            result.update(r=float(np.clip(r, -1, 1)), r_status="ok")
        missing = [key for key in ("r", "alpha", "beta") if result[key + "_status"] != "ok"]
        if missing:
            result["KGE_status"] = "undefined_components:" + ",".join(missing)
        else:
            result.update(KGE=1 - math.sqrt(sum((result[key] - 1) ** 2 for key in ("r", "alpha", "beta"))), KGE_status="ok")
        if persistence is None:
            result["PNSE_status"] = "persistence_not_provided"
        else:
            sp = float(np.sum((arrays[2][mask] - observed) ** 2))
            result["sse_persistence"] = sp
            if sp > 0:
                result.update(PNSE=1 - sse / sp, PNSE_status="ok")
            else:
                result["PNSE_status"] = "persistence_sse_zero"
    if any(not np.isfinite(result[key]) for key in METRICS if result[key + "_status"] == "ok"):
        raise FloatingPointError("Chỉ số khai báo ok nhưng không hữu hạn")
    return result

def unique_file(root, pattern, required=True):
    found = sorted(Path(root).rglob(pattern))
    if len(found) > 1:
        raise ValueError(f"Có {len(found)} nguồn {pattern}; chỉ định thư mục riêng: {found}")
    if not found and required:
        raise FileNotFoundError(f"Thiếu {pattern} dưới {root}; Add Input Output đã Save Version")
    return found[0] if found else None

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def read_context(a3_root):
    path = unique_file(a3_root, "A3_persistence_predictions.npz")
    with np.load(path, allow_pickle=False) as data:
        dates = pd.DatetimeIndex(data["dates"]).as_unit("ns")
        if not dates.equals(pd.date_range(TEST_START, TEST_END)):
            raise ValueError("Ngữ cảnh A3 không đúng toàn kỳ test 2014–2017")
        if not np.array_equal(data["source_dates"], data["dates"] - np.timedelta64(1, "D")):
            raise ValueError("Sai ngày nguồn persistence")
        context = dict(dates=dates, ids=tuple(basin_id(x) for x in data["basin_ids"]),
                       obs=np.array(data["obs_source_mm_day"], dtype=float),
                       persistence=np.array(data["persistence_qmax_mm_day"], dtype=float))
    raw_path = unique_file(a3_root, "A3_Q_source_window.npz")
    with np.load(raw_path, allow_pickle=False) as data:
        if tuple(basin_id(x) for x in data["basin_ids"]) != context["ids"]:
            raise ValueError("ID nguồn Q khác persistence")
        source_dates = pd.DatetimeIndex(data["dates"]).as_unit("ns")
        if not source_dates.equals(pd.date_range("2013-12-31", TEST_END)):
            raise ValueError("Nguồn Q cần đủ lịch test cộng một ngày trước test")
        context["area"] = np.array(data["area_gov_km2"], dtype=float)
        q = np.array(data["qmax_numeric_m3_s"], dtype=float)
        q[q < 0] = np.nan
        physical = q * 86.4 / context["area"][None, :]
        for stored, derived in ((context["obs"], physical[1:]), (context["persistence"], physical[:-1])):
            if not np.allclose(stored, derived, rtol=1e-12, atol=1e-12, equal_nan=True):
                raise ValueError("Persistence/obs không khớp Q gốc hoặc diện tích")
    return context, [path, raw_path]

def read_contract(path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata_json"].item()))
        required = ("run", "period", "scenario", "lead", "forecast_horizon", "seed", "unit", "config_sha256", "library_commit", "clip_to_zero")
        if any(key not in meta for key in required) or meta["unit"] != "mm/day_area_gov":
            raise ValueError("Thiếu metadata hoặc sai đơn vị hợp đồng")
        if not isinstance(meta["clip_to_zero"], bool):
            raise ValueError("clip_to_zero phải boolean")
        if meta["forecast_horizon"] is None:
            raise ValueError("forecast_horizon trong hợp đồng phải là số nguyên")
        primary_event_tolerance_days(meta["lead"], meta["forecast_horizon"])
        dates = np.array(data["dates"], dtype="datetime64[D]")
        if (not np.array_equal(data["origin_dates"], dates - np.timedelta64(int(meta["lead"]) - 1, "D"))
                or not np.array_equal(data["persistence_source_dates"], dates - np.timedelta64(int(meta["lead"]), "D"))):
            raise ValueError("Sai origin hoặc persistence nhiều hạn")
        raw = np.array(data["sim_raw_mm_day"], dtype=float)
        sim = np.array(data["sim_mm_day"], dtype=float)
        expected = np.maximum(raw, 0) if meta["clip_to_zero"] else raw
        if not np.array_equal(sim, expected, equal_nan=True):
            raise ValueError("sim khác chính sách clip")
        result = Forecast(name=meta["run"], period=meta["period"], scenario=meta["scenario"], lead=meta["lead"],
                          seed=meta["seed"], dates=pd.DatetimeIndex(dates), ids=tuple(data["basin_ids"]),
                          area=np.array(data["area_gov_km2"]), obs=np.array(data["obs_mm_day"]),
                          persistence=np.array(data["persistence_mm_day"]), sim=sim, raw=raw, metadata=meta)
    return result.validate()

def digest_string(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None

def contained_file(root, name):
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        raise ValueError(f"Đường dẫn manifest sai: {name!r}")
    rel = PurePosixPath(name)
    root = Path(root).resolve()
    path = root.joinpath(*rel.parts).resolve()
    if (rel.is_absolute() or ".." in rel.parts or rel.as_posix() != name
            or not path.is_relative_to(root) or not path.is_file()):
        raise ValueError(f"Tệp không hợp lệ trong bàn giao: {name}")
    return path

def verified_manifest(root, manifest=None):
    root = Path(root)
    manifest = Path(manifest) if manifest is not None else root / "manifest.csv"
    table = pd.read_csv(manifest, dtype={"sha256": str})
    column = "file" if "file" in table else "tệp"
    if not {column, "sha256"} <= set(table) or table.empty or table[column].duplicated().any():
        raise ValueError(f"Manifest thiếu cột, rỗng hoặc trùng: {manifest}")
    files, checks = {}, []
    for row in table.to_dict("records"):
        name = row[column]
        path = contained_file(root, name)
        digest = sha256(path)
        size = path.stat().st_size
        if row["sha256"] != digest or ("bytes" in row and row["bytes"] != size):
            raise ValueError(f"Manifest sai SHA-256 hoặc bytes: {name}")
        files[name] = path
        checks.append(dict(file=name, path=str(path), bytes=size, sha256=digest, passed=True))
    return files, pd.DataFrame(checks)

def c2_records(root, context_paths=(), b3_root=None, b0_noise=None):
    root = Path(root)
    files, checks = verified_manifest(root)
    summary = json.loads(files["c2_summary.json"].read_text(encoding="utf-8"))
    env = json.loads(files["environment.json"].read_text(encoding="utf-8"))
    if (summary.get("complete") is not True or summary.get("step") != "C2" or summary.get("epochs") != 30
            or summary.get("seeds") != list(C2_SEEDS) or summary.get("library_commit") != FREEZE_C
            or env.get("notebook") != C2_NOTEBOOK or env.get("complete") is not True
            or env.get("library_commit_of_runs") != FREEZE_C):
        raise ValueError("C2 Compare sai giao thức hoặc commit")
    inputs = env["inputs"]
    if inputs["A3"]["version"] != 1 or any(inputs["A3"]["files"].get(p.name) != sha256(p) for p in context_paths):
        raise ValueError("C2 Compare dùng A3 khác Input đánh giá")
    if b3_root is not None and inputs["B3_Compare"] != {
        "version": 1, "b3_summary_sha256": sha256(Path(b3_root) / "b3_summary.json"),
        "manifest_sha256": sha256(Path(b3_root) / "manifest.csv")}:
        raise ValueError("C2 Compare dùng B3 khác Input đánh giá")
    if b0_noise is not None and not np.isclose(summary["bstar"]["noise_sd"], b0_noise, atol=1e-12, rtol=0):
        raise ValueError("C2 Compare dùng ngưỡng nhiễu B0 khác")
    if set(summary["configs"]) != set(C2_CONFIGS):
        raise ValueError("C2 Compare cần đúng tám cấu hình")
    handoff = pd.read_csv(files["Tables/C2_handoff.csv"], encoding="utf-8-sig")
    audits = pd.read_csv(files["Tables/C2_contract_check.csv"], encoding="utf-8-sig")
    keys = ["cấu hình", "hạt giống"]
    expected = set(itertools.product(C2_CONFIGS, C2_SEEDS))
    for table in (handoff, audits):
        if len(table) != 24 or set(table[keys].itertuples(index=False, name=None)) != expected:
            raise ValueError("Bảng C2 không đủ đúng 24 cấu hình/seed")
    handoff, audits = handoff.set_index(keys), audits.set_index(keys)
    expected_names = {f"{c}_seed{s}": f"contracts/SF_{c}_C2_seed{s}_test_S0_lead1.npz" for c,s in expected}
    if (summary["contracts"] != expected_names or set(inputs["C2"]) != set(expected_names)
            or {n for n in files if n.endswith(".npz")} != set(expected_names.values())):
        raise ValueError("Danh sách NPZ C2 sai hoặc không đủ")
    records = []
    for conf in C2_CONFIGS:
        cfg = summary["configs"][conf]
        core, depth, level, lr = conf.split("_")
        if (cfg["core"] != core or cfg["depth"] != int(depth[1:]) or cfg["level"] != int(level[1:])
                or cfg["lr"] != float(lr[2:]) or cfg["n_seeds"] != 3
                or type(cfg["n_params"]) is not int or abs(cfg["n_params"] / (84865 * cfg["level"]) - 1) > .01
                or set(cfg["seeds"]) != {str(s) for s in C2_SEEDS}):
            raise ValueError(f"C2 sai định danh/tham số: {conf}")
        for seed in C2_SEEDS:
            key = f"{conf}_seed{seed}"
            seed_info = cfg["seeds"][str(seed)]
            row = handoff.loc[(conf, seed)]
            audit = audits.loc[(conf, seed)]
            source = inputs["C2"][key]
            name = expected_names[key]
            epoch = seed_info["selected_epoch"]
            notebook = f"12_C2_Train_{conf}_Seed{seed}" + ("_Cont" if cfg["level"] == 3 else "")
            hashes = [row[f"sha256 {n}"] for n in ("best_model.pt", "config.yml", "train_data_scaler.yml")]
            if (type(epoch) is not int or not 1 <= epoch <= 30 or row["epoch chọn"] != epoch
                    or audit["epoch chọn"] != epoch or row["notebook"] != notebook or source["notebook"] != notebook
                    or not digest_string(source["environment_sha256"]) or not all(map(digest_string, hashes))
                    or row["NPZ"] != name or audit["tệp"] != PurePosixPath(name).name
                    or pd.isna(audit["đạt"]) or str(audit["đạt"]).lower() != "true"
                    or not np.isclose(row["NSE val"], seed_info["val"], atol=1e-12, rtol=0)
                    or not np.isclose(row["NSE test"], seed_info["test"], atol=1e-12, rtol=0)
                    or not np.isclose(audit["NSE trung vị (thư viện)"], seed_info["test"], atol=1e-12, rtol=0)):
                raise ValueError(f"C2 bảng bàn giao khác nguồn: {key}")
            records.append(dict(conf=conf, seed=seed, cfg=cfg, epoch=epoch, train_notebook=notebook,
                                seed_info=seed_info, source=source, handoff=row, audit=audit,
                                contract=files[name], path=name))
    return records, files, checks, summary

def c2_forecast(record, context):
    r = record
    f = read_contract(r["contract"])
    meta = f.metadata
    cfg, a, handoff = r["cfg"], r["audit"], r["handoff"]
    name = f"SF_{r['conf']}_C2_seed{r['seed']}"
    expected = dict(run=name, period="test", scenario="S0", lead=1, forecast_horizon=1, seed=r["seed"],
                    clip_to_zero=True, step="C2", model="sequential_forecast", core=cfg["core"], depth=cfg["depth"],
                    level=cfg["level"], learning_rate=cfg["lr"], config=r["conf"], n_params=cfg["n_params"],
                    selected_epoch=r["epoch"], grad_guard_skipped_steps=r["seed_info"]["grad_guard_skipped_steps"],
                    training_notebook=r["train_notebook"], library_commit=FREEZE_C,
                    config_sha256=handoff["sha256 config.yml"])
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError(f"C2 metadata sai: {name}")
    check_same_context(Forecast(name="A3", sim=context["persistence"], raw=context["persistence"], **context), f)
    nse = np.array([metrics(f.obs[:, j], f.sim[:, j])["NSE"] for j in range(len(f.ids))])
    median = float(np.nanmedian(nse))
    if (str(a["clip_to_zero"]).lower() != "true" or a["ngày-lưu vực có sim"] != np.isfinite(f.sim).sum()
            or a["dự báo âm trước chặn"] != (f.raw < 0).sum()
            or not np.isclose(a["NSE trung vị từ NPZ (obs A3)"], median, atol=1e-8, rtol=0)
            or not np.isclose(r["seed_info"]["test"], median, atol=1e-5, rtol=0)):
        raise ValueError(f"C2 audit clip/mặt nạ/NSE sai: {name}")
    f.obs, f.persistence, f.area = context["obs"], context["persistence"], context["area"]
    f.metadata = dict(meta, compare_notebook=C2_NOTEBOOK, compare_version_expected=1, training_notebook_version_expected=1,
                      source_file_sha256=sha256(r["contract"]), source=str(r["contract"]),
                      checkpoint_sha256=handoff["sha256 best_model.pt"], checkpoint_bytes_verified=False,
                      scaler_sha256=handoff["sha256 train_data_scaler.yml"])
    return f, dict(run=name, configuration_id=r["conf"], seed=r["seed"], selected_epoch=r["epoch"],
                   n_params=cfg["n_params"], IDs=len(f.ids), target_days=len(f.dates),
                   finite_prediction_day_IDs=int(np.isfinite(f.sim).sum()), canonical_context_matches=True,
                   native_test_NSE=r["seed_info"]["test"], NPZ_test_NSE=median,
                   contract_sha256=f.metadata["source_file_sha256"], checkpoint_sha256=f.metadata["checkpoint_sha256"])


# %% Phần 2 - Hàm dự báo dùng config, checkpoint, scaler đã lưu
from collections import OrderedDict
from bisect import bisect_left
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import copy
import threading

import numpy as np
import pandas as pd


PRED_ATOL, PRED_RTOL = 2e-5, 1e-6
HRES = ("ECMWF_t2m", "ECMWF_d2m", "ECMWF_ssrd", "ECMWF_tp", "ECMWF_e")


def qmax_m3_s(mm_day, area_gov):
    return mm_day * area_gov / 86.4


def compare_arrays(actual, reference, atol, rtol):
    if actual.shape != reference.shape or not np.array_equal(np.isfinite(actual), np.isfinite(reference)):
        raise ValueError("Kích thước hoặc mặt nạ hữu hạn khác dự báo nguồn.")
    if not np.allclose(actual, reference, atol=atol, rtol=rtol, equal_nan=True) or np.isinf(actual).any():
        raise ValueError(f"Dự báo khác nguồn, max abs={np.nanmax(np.abs(actual-reference)):.8g}")
    delta = np.abs(actual[np.isfinite(actual)] - reference[np.isfinite(reference)])
    return float(delta.max(initial=0))


def on_cpu_mamba(cfg):
    from mambapy.mamba import MambaBlock, MambaConfig
    from neuralhydrology.modelzoo.sequential_forecast import SequentialForecast
    from neuralhydrology.modelzoo.sf_cores import ResidualCore, mamba_expand

    # Dựng phần nhúng và head qua cùng lớp của fork; thay duy nhất lõi Mamba CUDA.
    shell = copy.deepcopy(cfg)
    shell.update_config({"sf_core": "s4d", "sf_layers": 0})
    model = SequentialForecast(shell)

    def block(width):
        config = MambaConfig(d_model=width, n_layers=1, d_state=cfg.sf_mamba_d_state,
                             d_conv=cfg.sf_mamba_d_conv, use_cuda=False)
        config.d_inner = int(width * mamba_expand(cfg, width))
        return MambaBlock(config)

    model.core = ResidualCore(cfg, model.hindcast_embedding_net.output_size, block)
    model.cfg = cfg
    return model


class DemoForecaster:
    def __init__(self, run, raw_dir, ids, areas, scratch, device="cuda:0", *, n_params=None):
        import torch
        from neuralhydrology.datautils.utils import load_scaler
        from neuralhydrology.datasetzoo.lamah import (
            LamaH, load_lamah_attributes, load_lamah_discharge, load_lamah_forcing, _normalize_discharge,
        )
        from neuralhydrology.modelzoo import get_model
        from neuralhydrology.utils.config import Config

        class DemoLamaH(LamaH):
            def _load_basin_data(self, basin):
                frame = super()._load_basin_data(basin)
                for name in ("qmean", "qmax"):
                    flow = load_lamah_discharge(self.cfg.data_dir, basin, temporal_resolution="1D",
                                                normalize_discharge=False, target_name=name)[name]
                    flow = _normalize_discharge(ser=flow, area=self._basin_area.loc[basin],
                                                temporal_resolution="1D").reindex(frame.index)
                    # C2/H/D đọc lại CSV với định dạng %.17g khi dựng q*_mmd.
                    frame[f"{name}_mmd"] = pd.read_csv(StringIO(flow.to_csv(index=False, header=["q"],
                                                                         float_format="%.17g")))["q"].to_numpy()
                return frame

        self.torch, self.dataset_type = torch, DemoLamaH
        self.load_forcing = load_lamah_forcing
        self.device = torch.device(device)
        ids = tuple(map(str, ids))
        areas = np.asarray(areas)
        if (len(ids) != len(areas) or len(set(ids)) != len(ids)
                or not np.isfinite(areas).all() or np.any(areas <= 0)):
            raise ValueError("ID hoặc diện tích lưu vực không hợp lệ.")
        self.areas = dict(zip(ids, areas))
        attrs = load_lamah_attributes(Path(raw_dir), sub_dataset="lamah_a").loc[list(ids), "area_gov"]
        if not np.array_equal(attrs.to_numpy(), areas):
            raise ValueError("Diện tích lưu vực của dữ liệu demo khác A3.")
        run = Path(run)
        cfg = Config(run / "config.yml")
        self.length, self.horizon = cfg.seq_length, cfg.forecast_seq_length
        self.mode = cfg.forecast_input_mode
        checks = (
            ("model", cfg.model, cfg.model == "sequential_forecast"),
            ("dataset", cfg.dataset, cfg.dataset == "lamah_a"),
            ("seq_length/forecast_seq_length", (self.length, self.horizon),
             (self.length, self.horizon) in ((365, 1), (371, 7), (730, 1))),
            ("predict_last_n", cfg.predict_last_n, cfg.predict_last_n == self.horizon),
            ("forecast_overlap", cfg.forecast_overlap, cfg.forecast_overlap in (None, 0)),
            ("target_variables", cfg.target_variables, cfg.target_variables == ["qmax"]),
            ("clip_targets_to_zero", cfg.clip_targets_to_zero, "qmax" in cfg.clip_targets_to_zero),
            ("additional_feature_files", cfg.additional_feature_files, not cfg.additional_feature_files),
            ("use_basin_id_encoding", cfg.use_basin_id_encoding, not cfg.use_basin_id_encoding),
        )
        invalid = [f"{key}={value!r}" for key, value, valid in checks if not valid]
        if invalid:
            raise ValueError(f"{run.name}: config ngoài giao thức C2/H/D ({', '.join(invalid)}).")
        self.scratch = TemporaryDirectory(dir=scratch)
        basins = Path(self.scratch.name) / "basins.txt"
        basins.write_text("\n".join(ids) + "\n", encoding="utf-8")
        cfg.update_config(dict(data_dir=Path(raw_dir), train_basin_file=basins,
                               validation_basin_file=basins, test_basin_file=basins, device=device))
        self.cfg = cfg
        self.dates = pd.date_range(self.cfg.test_start_date, self.cfg.test_end_date)
        self.forecast_features = tuple(self.cfg.forecast_inputs_flattened)
        self.accepts_hres = set(self.forecast_features) == set(HRES) and self.mode in ("all", "first_day")
        self.scaler = load_scaler(run)
        self.centers = self.scaler["xarray_feature_center"]
        self.scales = self.scaler["xarray_feature_scale"]
        if self.device.type == "cpu" and self.cfg.sf_core == "mamba":
            self.model = on_cpu_mamba(self.cfg)
        else:
            self.model = get_model(self.cfg)
        self.model.to(self.device)
        weights = torch.load(run / "best_model.pt", map_location=self.device, weights_only=True)
        self.model.load_state_dict(weights, strict=True)
        if n_params is not None and sum(p.numel() for p in self.model.parameters() if p.requires_grad) != n_params:
            raise ValueError("Số tham số khác bản bàn giao.")
        self.model.eval()
        self.cache = OrderedDict()
        self.lock = threading.RLock()

    def close(self):
        self.scratch.cleanup()

    def _dataset(self, basin):
        if basin not in self.areas:
            raise ValueError(f"Lưu vực ngoài tập đánh giá: {basin}")
        if basin not in self.cache:
            dataset = self.dataset_type(self.cfg, is_train=False, period="test", basin=basin,
                                        scaler=copy.deepcopy(self.scaler))
            if dataset.is_train or dataset._compute_scaler:
                raise ValueError("Demo cần dùng scaler train đã lưu.")
            self.cache[basin] = dataset
            if len(self.cache) > 2:
                self.cache.popitem(last=False)
        self.cache.move_to_end(basin)
        return self.cache[basin]

    def _forward(self, batch):
        dates = np.asarray(batch["date"]).astype("datetime64[D]")
        if (dates.ndim != 2 or dates.shape[1] != self.length or not np.all(np.diff(dates, axis=1) == np.timedelta64(1, "D"))
                or any(v.shape[1] != self.length-self.horizon for v in batch["x_d_hindcast"].values())
                or any(v.shape[1] != self.horizon for v in batch["x_d_forecast"].values())):
            raise ValueError("Lịch hoặc độ dài các pha khác config đã lưu.")
        with self.torch.inference_mode():
            predictions = self.model(self.model.pre_model_hook(batch, is_train=False))["y_hat"]
        values = predictions[:, -self.horizon:, 0].cpu().numpy()
        obs = batch["y"][:, -self.horizon:, 0].cpu().numpy()
        # Giữ dtype của phép hoàn nguyên trong Tester (scaler có thể lưu float64).
        scale = self.scales[["qmax"]].to_array().values
        center = self.centers[["qmax"]].to_array().values
        return dates[:, -self.horizon:], values * scale + center, obs * scale + center

    def predict_basin(self, basin, batch_size=None):
        from neuralhydrology.datautils.gpu_loader import GpuBatchLoader

        with self.lock:
            loader = GpuBatchLoader(self._dataset(str(basin)), batch_size=batch_size or self.cfg.batch_size,
                                    device=self.device, shuffle=False, with_dates=True)
            return tuple(np.concatenate(chunks) for chunks in zip(*(self._forward(batch) for batch in loader)))

    def _window(self, basin, origin_date):
        day = pd.Timestamp(origin_date)
        last = day + pd.Timedelta(days=self.horizon - 1)
        if day not in self.dates or last not in self.dates:
            raise ValueError("Cửa sổ dự báo phải nằm trong kỳ test.")
        dataset = self._dataset(basin)
        daily = dataset._dates[basin]["1D"]
        last_date = last.to_datetime64()
        # H bắt đầu mẫu khi đủ bảy ngày đích trong kỳ test. Chỉ mục lookup khác chỉ số lịch.
        def end_date(index):
            _, positions = dataset.lookup_table[index]
            return daily[positions[0]]

        index = bisect_left(range(len(dataset)), last_date, key=end_date)
        if index == len(dataset) or end_date(index) != last_date:
            raise ValueError("Ngày này không có cửa sổ hoàn chỉnh trong lookup.")
        batch = dataset.collate_fn([dataset[index]])
        for key, value in batch.items():
            if self.torch.is_tensor(value):
                batch[key] = value.to(self.device)
            elif isinstance(value, dict):
                batch[key] = {k: v.to(self.device) for k, v in value.items()}
        if np.asarray(batch["date"])[0, -self.horizon] != day.to_datetime64():
            raise ValueError("Ngày đầu dự báo khác lịch lookup.")
        return batch

    def _raw_hres(self, basin, day):
        if not self.accepts_hres:
            raise ValueError("Run này không nhận ECMWF HRES ngày đầu.")
        frame = self.load_forcing(self.cfg.data_dir, basin, self.cfg.dataset, temporal_resolution="1D")
        return frame.loc[pd.Timestamp(day), list(HRES)].to_dict()

    def _apply_hres(self, inputs, raw, hres, rain_multiplier, temperature_delta):
        values = dict(hres or {})
        if set(values) - set(HRES) or not all(np.isfinite(v) for v in values.values()):
            raise ValueError("ECMWF HRES thay thế cần đúng tên biến và giá trị hữu hạn.")
        if not np.isfinite(rain_multiplier) or rain_multiplier < 0 or not np.isfinite(temperature_delta):
            raise ValueError("Hệ số mưa cần hữu hạn và không âm. Mức cộng nhiệt cần hữu hạn.")
        for name, apply, change in (("ECMWF_tp", rain_multiplier != 1, lambda v: v * rain_multiplier),
                                    ("ECMWF_t2m", temperature_delta != 0, lambda v: v + temperature_delta)):
            if apply:
                old = values.get(name, raw[name])
                if not np.isfinite(old):
                    raise ValueError(f"Thiếu {name} ngày đầu.")
                values[name] = change(old)
        for name, value in values.items():
            scale = self.scales[name].item()
            if not np.isfinite(scale) or scale <= 0 or (name == "ECMWF_tp" and value < 0):
                raise ValueError(f"Giá trị ECMWF HRES ngoài miền: {name}")
            # LamaH chuyển giá trị về float32 trước khi dùng scaler.
            value = np.float32(value)
            normalized = (value - self.centers[name].to_numpy()) / self.scales[name].to_numpy()
            if not np.isfinite(normalized):
                raise ValueError(f"Giá trị ECMWF HRES ngoài miền: {name}")
            inputs[name] = inputs[name].clone()
            inputs[name][:, 0, :] = float(normalized)

    def predict(self, basin, origin_date, hres=None, *, rain_multiplier=1.0, temperature_delta=0.0):
        # hres là các giá trị ngày đầu trong đơn vị của dữ liệu phát hành.
        basin = str(basin)
        with self.lock:
            batch = self._window(basin, origin_date)
            if hres is not None or rain_multiplier != 1.0 or temperature_delta != 0.0:
                original = self._raw_hres(basin, origin_date)
                self._apply_hres(batch["x_d_forecast"], original, hres, rain_multiplier, temperature_delta)
            days, raw, _ = self._forward(batch)
        if not np.isfinite(raw).all():
            raise ValueError("Dự báo có giá trị không hữu hạn.")
        clipped = np.maximum(raw[0], 0)
        return [dict(basin_id=basin, origin_date=str(days[0, 0]), target_date=str(day), lead=k,
                     qmax_raw_mm_day=float(raw[0, k-1]), qmax_mm_day=float(clipped[k-1]),
                     qmax_m3_s=float(qmax_m3_s(clipped[k-1], self.areas[basin])))
                for k, day in enumerate(days[0], 1)]


def align_basin_lead(dates, raw, obs, reference_dates, lead):
    days = dates[:, lead-1]
    reference_dates = np.asarray(reference_dates, dtype="datetime64[D]")
    index = np.searchsorted(days, reference_dates)
    if np.any(index >= len(days)) or not np.array_equal(days[index], reference_dates):
        raise ValueError(f"Lịch dự báo hạn {lead} khác hợp đồng.")
    return raw[index, lead-1], obs[index, lead-1]

# %% Phần 3 - Hàm đọc ngưỡng A1 và chấm sự kiện (giữ nguyên văn từ bộ đánh giá)
# Chép nguyên văn từ Workspace/06_Evaluation/01_Evaluation_LamaHCEExt/01_Evaluation_LamaHCEExt.py (Evaluation V13).
RETURN_PERIODS = (1.5, 2.0, 5.0, 10.0)


def read_thresholds(a1_root, ids):
    level_path = unique_file(a1_root, "A1_P10_qmax_level_thresholds.csv")
    flood_path = unique_file(a1_root, "A1_P10_flood_return_levels.csv")
    levels = pd.read_csv(level_path, dtype={"basin_id": str})
    levels["basin_id"] = levels.basin_id.map(basin_id)
    if levels.basin_id.duplicated().any() or set(levels.basin_id) != set(ids):
        raise ValueError("Ngưỡng mức không đúng danh sách ID")
    if not (levels.reference_start.eq("1981-01-01").all() and levels.reference_end.eq("2013-12-31").all()):
        raise ValueError("Ngưỡng mức không đúng tham chiếu 1981–2013")
    levels = levels.set_index("basin_id").reindex(ids)
    bounds = levels[["q30_mm_day", "q80_mm_day", "q98_mm_day"]].to_numpy(dtype=float)
    if not np.isfinite(bounds).all() or not (np.diff(bounds, axis=1) > 0).all():
        raise ValueError("Ngưỡng mức thiếu, suy biến hoặc sai thứ tự")
    floods = pd.read_csv(flood_path, dtype={"basin_id": str})
    floods["basin_id"] = floods.basin_id.map(basin_id)
    floods = floods.loc[floods.policy.eq("half_calendar_primary")].copy()
    if floods.duplicated(["basin_id", "return_period_years"]).any():
        raise ValueError("Ngưỡng lũ bị trùng")
    expected = pd.MultiIndex.from_product([ids, RETURN_PERIODS], names=["basin_id", "return_period_years"])
    floods = floods.set_index(["basin_id", "return_period_years"])
    if set(floods.index) != set(expected):
        raise ValueError("Ngưỡng lũ không đủ ID × bốn T")
    floods = floods.reindex(expected)
    if (not np.isfinite(floods.threshold_mm_day).all() or (floods.threshold_mm_day < 0).any()
            or not floods.fit_status.eq("fit_defined").all() or (floods.n_years < 3).any()):
        raise ValueError("Ngưỡng Gumbel hoặc số năm fit không hợp lệ")
    return levels, floods, [level_path, flood_path]


def ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def exceedance_runs(values, threshold):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or np.isinf(values).any() or not np.isfinite(threshold):
        raise ValueError("Chuỗi/ngưỡng sự kiện không hợp lệ")
    above = np.isfinite(values) & (values > threshold)
    starts = np.flatnonzero(above & ~np.r_[False, above[:-1]])
    ends = np.flatnonzero(above & ~np.r_[above[1:], False])
    runs = []
    for number, (start, end) in enumerate(zip(starts, ends), 1):
        part = values[start:end + 1]
        peaks = np.flatnonzero(part == part.max()) + start
        runs.append(dict(start=int(start), end=int(end), peak=float(part.max()),
                         first_peak=int(peaks[0]), last_peak=int(peaks[-1]), above_days=int(end - start + 1),
                         onset_observed=bool(start > 0 and np.isfinite(values[start - 1])),
                         ending_observed=bool(end + 1 < len(values) and np.isfinite(values[end + 1])),
                         members=[number]))
    return runs


def uswrc(values, runs, area_km2):
    if not np.isfinite(area_km2) or area_km2 <= 0:
        raise ValueError("Diện tích USWRC phải dương")
    minimum = math.ceil(5 + math.log(area_km2 / 1.609344 ** 2))
    minimum = max(1, minimum)
    values = np.asarray(values, dtype=float)
    stack, audit = [], []
    for event in runs:
        stack.append(dict(event, members=list(event["members"])))
        while len(stack) >= 2:
            left, right = stack[-2:]
            a, b = left["last_peak"], right["first_peak"]
            between = values[a + 1:b]
            missing = bool((~np.isfinite(between)).any())
            valley = float(between.min()) if len(between) and not missing else np.nan
            distance_ok = b - a >= minimum
            recession_ok = bool(np.isfinite(valley) and valley < .75 * min(left["peak"], right["peak"]))
            decision = "unresolved_missing" if missing else "separate" if distance_ok and recession_ok else "merge"
            audit.append(dict(left_members="|".join(map(str, left["members"])),
                              right_members="|".join(map(str, right["members"])), decision=decision,
                              peak_distance_days=b - a, minimum_days=minimum, valley=valley))
            if decision != "merge":
                break
            peak = max(left["peak"], right["peak"])
            highest = [x for x in (left, right) if x["peak"] == peak]
            merged = dict(start=left["start"], end=right["end"], peak=peak,
                          first_peak=min(x["first_peak"] for x in highest),
                          last_peak=max(x["last_peak"] for x in highest),
                          above_days=left["above_days"] + right["above_days"],
                          onset_observed=left["onset_observed"], ending_observed=right["ending_observed"],
                          members=left["members"] + right["members"])
            stack[-2:] = [merged]
    return stack, audit


def match_events(observed, predicted, tolerance):
    if not isinstance(tolerance, int) or isinstance(tolerance, bool) or tolerance < 0:
        raise ValueError("tolerance phải là số nguyên ngày không âm")
    n, m = len(observed), len(predicted)
    score = [[(0, 0)] * (m + 1) for _ in range(n + 1)]
    action = np.zeros((n + 1, m + 1), dtype=np.int8)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            choices = [(score[i - 1][j], 1), (score[i][j - 1], 2)]
            distance = abs(observed[i - 1]["start"] - predicted[j - 1]["start"])
            if distance <= tolerance:
                prev = score[i - 1][j - 1]
                choices.append(((prev[0] + 1, prev[1] - distance), 3))
            score[i][j], action[i, j] = max(choices, key=lambda x: (x[0], x[1]))
    pairs = []
    i, j = n, m
    while i and j:
        step = action[i, j]
        if step == 3:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    return list(reversed(pairs))


def event_rates(hit, missed, false_alarm):
    return dict(POD=ratio(hit, hit + missed), FAR=ratio(false_alarm, hit + false_alarm),
                precision=ratio(hit, hit + false_alarm), F1=ratio(2 * hit, 2 * hit + missed + false_alarm),
                CSI=ratio(hit, hit + missed + false_alarm))


def score_events(obs, sim, threshold, area, mask, lead=1, grouped=True, forecast_horizon=None,
                 tolerance=None, case_rows=None):
    primary_tolerance = primary_event_tolerance_days(lead, forecast_horizon)
    if tolerance is None:
        tolerance = primary_tolerance
    if not isinstance(tolerance, int) or isinstance(tolerance, bool) or tolerance < 0:
        raise ValueError("tolerance phải là số nguyên ngày không âm")
    observed, predicted = [np.asarray(x, dtype=float).copy() for x in (obs, sim)]
    if np.asarray(mask).dtype != np.bool_ or np.asarray(mask).shape != observed.shape or predicted.shape != observed.shape:
        raise ValueError("Sai mặt nạ sự kiện")
    if not np.isfinite(observed[mask]).all() or not np.isfinite(predicted[mask]).all():
        raise ValueError("Sự kiện chọn ngày không hữu hạn")
    observed[~mask], predicted[~mask] = np.nan, np.nan
    all_events, eligible, audits = [], [], []
    for values in (observed, predicted):
        events = exceedance_runs(values, threshold)
        audit = []
        if grouped:
            events, audit = uswrc(values, events, area)
        accepted = []
        for event in events:
            start = event["start"]
            full_radius = (start - tolerance >= 0 and start + tolerance < len(mask)
                           and bool(np.all(mask[start - tolerance:start + tolerance + 1])))
            if event["onset_observed"] and event["ending_observed"] and full_radius:
                accepted.append(event)
        all_events.append(events)
        eligible.append(accepted)
        audits.append(audit)
    obs_events, sim_events = eligible
    pairs = match_events(obs_events, sim_events, tolerance)
    hit = len(pairs)
    missed, false_alarm = len(obs_events) - hit, len(sim_events) - hit
    timing = [sim_events[j]["first_peak"] - obs_events[i]["first_peak"] for i, j in pairs]
    result = dict(hit=hit, missed=missed, false_alarm=false_alarm, matching_tolerance_days=tolerance,
                  observed_total=len(all_events[0]), predicted_total=len(all_events[1]),
                  observed_censored=len(all_events[0]) - len(obs_events),
                  predicted_censored=len(all_events[1]) - len(sim_events),
                  unresolved_obs=sum(x["decision"] == "unresolved_missing" for x in audits[0]),
                  unresolved_sim=sum(x["decision"] == "unresolved_missing" for x in audits[1]),
                  timing_signed_sum=sum(timing), timing_abs_sum=sum(abs(x) for x in timing),
                  mean_peak_timing_days=float(np.mean(timing)) if timing else np.nan,
                  mean_abs_peak_timing_days=float(np.mean(np.abs(timing))) if timing else np.nan,
                  valid_days=int(mask.sum()), **event_rates(hit, missed, false_alarm))
    details = [dict(obs_onset=obs_events[i]["start"], sim_onset=sim_events[j]["start"],
                    obs_peak=obs_events[i]["first_peak"], sim_peak=sim_events[j]["first_peak"],
                    peak_timing_days=sim_events[j]["first_peak"] - obs_events[i]["first_peak"])
               for i, j in pairs]
    if case_rows is not None:
        case_rows.extend(dict(status="hit", **row) for row in details)
        matched_obs = {i for i, _ in pairs}
        matched_sim = {j for _, j in pairs}
        for events, matched, prefix, status in ((obs_events, matched_obs, "obs", "missed"),
                                                (sim_events, matched_sim, "sim", "false_alarm")):
            case_rows.extend({"status": status, f"{prefix}_onset": event["start"],
                              f"{prefix}_peak": event["first_peak"]}
                             for i, event in enumerate(events) if i not in matched)
    return result, details

# %% Phần 4 - Cài thư viện, nạp 24 run C2, ngưỡng A1, quan trắc validation
# Mỗi run C2 kiểm sha256 checkpoint/config/scaler với bàn giao C2 (hàm của D1); test lấy NPZ C2 S0 hạn 1.
import copy
import os
import time
from multiprocessing import Pool

import torch
from IPython.display import display

if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
    raise RuntimeError("Chọn Kaggle GPU T4 cho notebook này.")
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/warning_output")
TABLES, FIGURES = OUT / "Tables", OUT / "Figures"
for folder in (TABLES, FIGURES, OUT / "tmp"):
    folder.mkdir(parents=True, exist_ok=True)
install_mamba_cuda(INPUT)
install_library(FREEZE_C)
from neuralhydrology.datautils.gpu_loader import GpuBatchLoader      # noqa: E402
from neuralhydrology.datasetzoo.lamah import load_lamah_discharge    # noqa: E402

FACTORS = tuple(round(0.50 + 0.05 * k, 2) for k in range(11))       # 0,50 ... 1,00
TOLERANCES = (0, 1)                                                  # 0: bảng chính hạn 1; 1: bảng phụ ±1 ngày
SAME_PARAM = ("lstm_L2_x1_lr1e-3", "gru_L2_x1_lr1e-3", "transformer_L2_x1_lr1e-3",
              "s4d_L4_x1_lr1e-3", "mamba_L2_x1_lr1e-3")              # mức cùng tham số (RQ3)
LABEL = {"lstm": "LSTM", "gru": "GRU", "transformer": "Transformer", "s4d": "S4D", "mamba": "Mamba"}
NSE_VAL_TOL = 1e-4                    # lệch NSE trung vị validation cho phép so với notebook huấn luyện C2
TEST_COMMON_DAY_IDS = 657347          # giao 24 run C2 + persistence của Evaluation V10 (Evaluation_C2_scenarios_coverage.csv, S0)
DATA_KEYS = ("seq_length", "forecast_seq_length", "predict_last_n", "hindcast_inputs", "forecast_inputs",
             "static_attributes", "target_variables", "validation_start_date", "validation_end_date")
started = time.time()

context, compare_dir, records = compare_inputs(INPUT)
sources = c2_train_sources(INPUT, records)
raw_dir = locate_raw(INPUT)
IDS, AREA = context["ids"], context["area"]
RUNS = [record_run(r) for r in records]
META = pd.DataFrame([dict(run=record_run(r), configuration=r["conf"], seed=r["seed"], core=r["cfg"]["core"],
                          level=r["cfg"]["level"], epoch=r["epoch"], n_params=r["cfg"]["n_params"],
                          NSE_val_C2=r["seed_info"]["val"], NSE_test_C2=r["seed_info"]["test"]) for r in records])
TEST_SIM = {record_run(r): c2_forecast(r, context)[0].sim for r in records}

a1_root = unique_file(INPUT, "A1_P10_qmax_level_thresholds.csv").parent
_, floods, a1_paths = read_thresholds(a1_root, IDS)
THR = {T: floods.threshold_mm_day.xs(T, level="return_period_years").reindex(IDS).to_numpy(float)
       for T in RETURN_PERIODS}

models = {record_run(r): DemoForecaster(sources[record_run(r)]["best_model.pt"].parent, raw_dir, IDS, AREA,
                                        OUT / "tmp", n_params=r["cfg"]["n_params"]) for r in records}
first = models[RUNS[0]]


def same_value(a, b):
    if hasattr(a, "equals"):
        return a.equals(b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_value(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    return bool(a == b)


# cùng cấu hình dữ liệu và cùng bộ chuẩn hóa => dựng dataset validation một lần mỗi lưu vực cho cả 24 run
for run, m in models.items():
    bad = [k for k in DATA_KEYS if getattr(m.cfg, k) != getattr(first.cfg, k)]
    if bad or not same_value(m.scaler, first.scaler):
        raise ValueError(f"{run}: khác {RUNS[0]} ở {bad or 'scaler'}; không dùng chung dataset được.")
VAL_DATES = pd.date_range(first.cfg.validation_start_date, first.cfg.validation_end_date)

# Quan trắc và persistence validation theo cách của A3: qmax m3/s gốc, giá trị âm => thiếu, đổi mm/ngày theo area_gov
obs_rows = []
for j, b in enumerate(IDS):
    q = load_lamah_discharge(raw_dir, b, temporal_resolution="1D", normalize_discharge=False, target_name="qmax")["qmax"]
    q = q.reindex(pd.date_range(VAL_DATES[0] - pd.Timedelta(days=1), VAL_DATES[-1])).to_numpy(float)
    q[q < 0] = np.nan
    obs_rows.append(q * 86.4 / AREA[j])
obs_rows = np.array(obs_rows).T
VAL_OBS, VAL_PERSISTENCE = obs_rows[1:], obs_rows[:-1]
print(f"{len(RUNS)} run C2, {len(IDS)} lưu vực, validation {VAL_DATES[0].date()} - {VAL_DATES[-1].date()}, "
      f"ngưỡng A1 từ {a1_root}")
display(META.round(6))

# %% Phần 5 - Dự báo kỳ validation trên T4, kiểm NSE với bàn giao C2
# Lô GPU dựng một lần mỗi lưu vực và đưa qua 24 mô hình; lưu vực đầu tiên kiểm lại bằng dataset dựng riêng từng mô hình.
VAL_RAW = {run: np.full((len(VAL_DATES), len(IDS)), np.nan) for run in RUNS}
reuse_check = []
day_index = VAL_DATES.to_numpy().astype("datetime64[D]")
for j, b in enumerate(IDS):
    ds = first.dataset_type(first.cfg, is_train=False, period="validation", basin=b, scaler=copy.deepcopy(first.scaler))
    if len(ds) == 0:
        continue
    batches = list(GpuBatchLoader(ds, batch_size=first.cfg.batch_size, device=first.device, shuffle=False,
                                  with_dates=True))
    for run, m in models.items():
        d, s, o = (np.concatenate(c) for c in zip(*(m._forward(x) for x in batches)))
        idx = np.searchsorted(day_index, d[:, 0])
        if np.any(idx >= len(day_index)) or not np.array_equal(day_index[idx], d[:, 0]):
            raise ValueError(f"{run} {b}: ngày dự báo ngoài kỳ validation")
        VAL_RAW[run][idx, j] = s[:, 0]
        if not np.array_equal(np.isfinite(o[:, 0]), np.isfinite(VAL_OBS[idx, j])) or not np.allclose(
                o[:, 0], VAL_OBS[idx, j], rtol=1e-5, atol=1e-5, equal_nan=True):
            raise ValueError(f"{run} {b}: nhãn của dataset khác qmax gốc đổi mm/ngày")
        if j == 0:
            own = m.dataset_type(m.cfg, is_train=False, period="validation", basin=b, scaler=copy.deepcopy(m.scaler))
            s2 = np.concatenate([m._forward(x)[1] for x in GpuBatchLoader(own, batch_size=m.cfg.batch_size,
                                                                         device=m.device, shuffle=False, with_dates=True)])
            reuse_check.append(dict(run=run, max_abs_diff=float(np.nanmax(np.abs(s2[:, 0] - s[:, 0])))))
    if j % 50 == 0:
        print(f"validation {j + 1}/{len(IDS)} lưu vực, {(time.time() - started) / 60:.1f} phút", flush=True)
reuse_check = pd.DataFrame(reuse_check)
if (reuse_check.max_abs_diff > 1e-5).any():
    raise ValueError("Dùng chung lô GPU cho nhiều mô hình làm đổi dự báo")
VAL_SIM = {run: np.maximum(v, 0) for run, v in VAL_RAW.items()}      # chặn âm như clip_targets_to_zero


def nse_median(obs, sim):
    values = [metrics(obs[:, j], sim[:, j])["NSE"] for j in range(obs.shape[1])]
    return float(np.nanmedian(values))


META["NSE_val_T4"] = [nse_median(VAL_OBS, VAL_SIM[r]) for r in META.run]
META["NSE_val_diff"] = META.NSE_val_T4 - META.NSE_val_C2
META["NSE_test_NPZ"] = [nse_median(context["obs"], TEST_SIM[r]) for r in META.run]
META["reuse_max_abs_diff"] = reuse_check.set_index("run").reindex(META.run).max_abs_diff.to_numpy()
display(META[["run", "NSE_val_C2", "NSE_val_T4", "NSE_val_diff", "NSE_test_C2", "NSE_test_NPZ",
              "reuse_max_abs_diff"]].style.hide(axis="index").format(precision=7))
if (META.NSE_val_diff.abs() > NSE_VAL_TOL).any():
    raise ValueError("NSE trung vị validation tính lại khác số của notebook huấn luyện C2")
for run, m in models.items():
    m.close()
del models
torch.cuda.empty_cache()

# %% Phần 6 - Quét hệ số f trên validation và test
# Báo khi dự báo > f x ngưỡng tương đương score_events(obs, sim / f, ngưỡng): phép so ngưỡng đổi chỗ được và luật gộp
# USWRC (khoảng cách đỉnh, đáy < 0,75 đỉnh nhỏ) không đổi khi nhân cả chuỗi với hằng số dương.
# Giao chấm của mỗi kỳ: quan trắc + persistence + đủ 24 run hữu hạn (như Evaluation V10 phần kịch bản C2).
def common(obs, persistence, sims):
    mask = np.isfinite(obs) & np.isfinite(persistence)
    for sim in sims.values():
        mask &= np.isfinite(sim)
    return mask


PERIODS = {"validation": dict(obs=VAL_OBS, sim=VAL_SIM, mask=common(VAL_OBS, VAL_PERSISTENCE, VAL_SIM)),
           "test": dict(obs=context["obs"], sim=TEST_SIM, mask=common(context["obs"], context["persistence"], TEST_SIM))}
coverage = pd.DataFrame([dict(period=p, days=v["mask"].shape[0], common_day_IDs=int(v["mask"].sum()),
                              IDs_with_days=int(v["mask"].any(axis=0).sum())) for p, v in PERIODS.items()])
display(coverage.style.hide(axis="index"))
if int(PERIODS["test"]["mask"].sum()) != TEST_COMMON_DAY_IDS:
    raise ValueError("Giao test khác Evaluation V10 phần kịch bản C2 (S0)")


def sweep(task):
    period, run, T, tol = task
    obs, mask, sim = PERIODS[period]["obs"], PERIODS[period]["mask"], PERIODS[period]["sim"][run]
    rows = []
    for f in FACTORS:
        h = mi = fa = 0
        for j in range(len(IDS)):
            if not mask[:, j].any():
                continue
            r, _ = score_events(obs[:, j], sim[:, j] / f, float(THR[T][j]), float(AREA[j]), mask[:, j],
                                lead=1, tolerance=tol)
            h, mi, fa = h + r["hit"], mi + r["missed"], fa + r["false_alarm"]
        rows.append(dict(period=period, run=run, T=T, tolerance=tol, factor=f, hit=h, missed=mi, false_alarm=fa,
                         **event_rates(h, mi, fa)))
    return rows


tasks = [(p, r, T, tol) for p in PERIODS for r in RUNS for T in RETURN_PERIODS for tol in TOLERANCES]
with Pool(os.cpu_count()) as pool:
    SWEEP = pd.DataFrame([row for rows in pool.map(sweep, tasks) for row in rows]).merge(
        META[["run", "configuration", "seed", "core", "level"]], on="run")
print(f"Quét {len(tasks)} nhóm x {len(FACTORS)} hệ số xong, {(time.time() - started) / 60:.1f} phút", flush=True)

# %% Phần 7 - Chọn f trên validation, chấm test
# Mỗi cấu hình: f có CSI cao nhất khi cộng số trận 3 hạt giống trên validation; bằng nhau => f lớn hơn (ít báo nhầm hơn).
# Luật chung (độ nhạy): một f cho mọi lõi, cộng số trận 15 run mức cùng tham số.
COUNTS = ["hit", "missed", "false_alarm"]


def pick(table, keys):
    pooled = table.groupby(keys + ["factor"], as_index=False)[COUNTS].sum()
    pooled["CSI_val"] = pooled.hit / (pooled.hit + pooled.missed + pooled.false_alarm)
    return (pooled.sort_values(["CSI_val", "factor"], ascending=False).groupby(keys, as_index=False).first()
            [keys + ["factor", "CSI_val"]].rename(columns={"factor": "factor_selected"}))


val = SWEEP[SWEEP.period.eq("validation")]
RULE = pick(val, ["configuration", "T", "tolerance"])
SHARED = pick(val[val.configuration.isin(SAME_PARAM)], ["T", "tolerance"]).rename(
    columns={"factor_selected": "factor_shared", "CSI_val": "CSI_val_shared"})
test = SWEEP[SWEEP.period.eq("test")]
keys = ["run", "T", "tolerance"]
cols = ["factor", "hit", "false_alarm", "missed", "POD", "FAR", "CSI"]


def at(f_col):
    # hàng test ở hệ số f_col (f chọn riêng cho cấu hình hoặc f chung)
    rows = test.merge(RULE.merge(SHARED, on=["T", "tolerance"]), on=["configuration", "T", "tolerance"])
    return rows[np.isclose(rows.factor, rows[f_col])][keys + cols]


SELECTED = (META[["run", "configuration", "seed", "core", "level"]]
            .merge(test[test.factor.eq(1.0)][keys + cols], on="run")
            .merge(at("factor_selected"), on=keys, suffixes=("_f1", "_sel"))
            .merge(at("factor_shared").rename(columns={c: c + "_shared" for c in cols}), on=keys))
SELECTED["dCSI"] = SELECTED.CSI_sel - SELECTED.CSI_f1
agg = {f"{m}_{s}": ["mean", "std"] for m in ("POD", "FAR", "CSI") for s in ("f1", "sel", "shared")}
agg.update({f"{c}_{s}": "mean" for c in ("hit", "false_alarm") for s in ("f1", "sel")})
agg.update(dCSI=["mean", "std"], factor_sel="first", seed="count")
SUMMARY = SELECTED.groupby(["configuration", "core", "level", "T", "tolerance"]).agg(agg)
SUMMARY.columns = ["_".join(c) if c[1] not in ("", "first", "count") else c[0] for c in SUMMARY.columns]
SUMMARY = SUMMARY.reset_index().rename(columns={"seed": "seeds"})
SUMMARY["seeds_CSI_up"] = SELECTED.assign(up=SELECTED.dCSI > 0).groupby(
    ["configuration", "T", "tolerance"]).up.sum().reindex(
    pd.MultiIndex.from_frame(SUMMARY[["configuration", "T", "tolerance"]])).to_numpy()
display(RULE.pivot_table(index="configuration", columns=["tolerance", "T"], values="factor_selected"))
display(SHARED.style.hide(axis="index").format(precision=4))
show = SUMMARY[SUMMARY.configuration.isin(SAME_PARAM) & SUMMARY.tolerance.eq(0)]
display(show[["configuration", "T", "factor_sel", "POD_f1_mean", "POD_sel_mean", "FAR_f1_mean", "FAR_sel_mean",
              "CSI_f1_mean", "CSI_f1_std", "CSI_sel_mean", "CSI_sel_std", "dCSI_mean", "dCSI_std", "seeds_CSI_up"]]
        .style.hide(axis="index").format(precision=3))

# %% Phần 8 - Hình
# (a)-(d) mỗi chu kỳ lặp lại một ô; năm cấu hình mức cùng tham số, ghép cùng ngày khởi phát (bảng chính).
import matplotlib.pyplot as plt                                     # noqa: E402

COLORS = {"lstm": "#1d6fa5", "gru": "#c2622d", "transformer": "#8a4f9e", "s4d": "#5b8c3a", "mamba": "#0f8a84"}
CONF_CORE = META.drop_duplicates("configuration").set_index("configuration").core


def caption(text):
    print(f"Hình: {text}")


def chosen(conf, T, tol=0):
    return float(RULE[(RULE.configuration == conf) & (RULE["T"] == T) & (RULE.tolerance == tol)].factor_selected.iloc[0])


pooled_val = val[val.tolerance.eq(0)].groupby(["configuration", "T", "factor"], as_index=False)[COUNTS].sum()
pooled_val["CSI"] = pooled_val.hit / (pooled_val.hit + pooled_val.missed + pooled_val.false_alarm)
fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), sharey=False)
for ax, T, letter in zip(axes, RETURN_PERIODS, "abcd"):
    for conf in SAME_PARAM:
        d = pooled_val[(pooled_val.configuration == conf) & (pooled_val["T"] == T)].sort_values("factor")
        ax.plot(d.factor, d.CSI, "-o", ms=3, color=COLORS[CONF_CORE[conf]], label=LABEL[CONF_CORE[conf]])
        f = chosen(conf, T)
        ax.plot([f], d[d.factor == f].CSI, "*", ms=13, color=COLORS[CONF_CORE[conf]])
    ax.set_title(f"({letter}) {T:g}-year return period")
    ax.set_xlabel("Warning factor f (forecast > f x threshold)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("CSI on validation (3 seeds pooled)")
handles, labels = axes[0].get_legend_handles_labels()
handles.append(plt.Line2D([], [], ls="", marker="*", c="k", ms=11))
labels.append("factor selected")
fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.0, 0.9))
fig.suptitle(f"Choosing the warning factor on validation {VAL_DATES[0].year}-{VAL_DATES[-1].year} "
             f"(C2 same-parameter configurations, same-day onset matching)")
fig.tight_layout()
fig.savefig(FIGURES / "Warning_CSI_validation.png", dpi=150, bbox_inches="tight")
plt.show()
f_range = RULE[RULE.configuration.isin(SAME_PARAM) & RULE.tolerance.eq(0)].factor_selected
caption(f"CSI trên validation (cộng số trận 3 hạt giống) theo hệ số cảnh báo f của năm cấu hình C2 mức cùng tham số; "
        f"ngôi sao là f được chọn, nằm trong khoảng {f_range.min():.2f}-{f_range.max():.2f}. CSI phạt cả bỏ sót lẫn "
        f"báo nhầm nên có đỉnh: f quá thấp báo nhầm tăng nhanh hơn số trận bắt thêm.")

test0 = test[test.tolerance.eq(0)].groupby(["configuration", "T", "factor"], as_index=False)[["POD", "FAR", "CSI"]].mean()
fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), sharey=True)
for ax, T, letter in zip(axes, RETURN_PERIODS, "abcd"):
    for conf in SAME_PARAM:
        d = test0[(test0.configuration == conf) & (test0["T"] == T)].sort_values("factor")
        color = COLORS[CONF_CORE[conf]]
        ax.plot(d.FAR, d.POD, "-", color=color, lw=1.4, label=LABEL[CONF_CORE[conf]])
        one, sel = d[d.factor == 1.0], d[d.factor == chosen(conf, T)]
        ax.plot(one.FAR, one.POD, "o", color=color, ms=6, mfc="white")
        ax.plot(sel.FAR, sel.POD, "*", color=color, ms=12)
    ax.set_title(f"({letter}) {T:g}-year return period")
    ax.set_xlabel("False alarm ratio (FAR)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Probability of detection (POD)")
handles, labels = axes[0].get_legend_handles_labels()
handles += [plt.Line2D([], [], ls="", marker="o", mfc="white", mec="k"), plt.Line2D([], [], ls="", marker="*", c="k", ms=11)]
labels += ["warning at 1.0 x threshold", "factor selected on validation"]
fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.0, 0.9))
test_dates = context["dates"]
fig.suptitle(f"C2 flood warnings on test {test_dates[0].year}-{test_dates[-1].year}: f = {FACTORS[0]:.2f}-{FACTORS[-1]:.2f}, "
             f"mean of 3 seeds, same-day onset matching")
fig.tight_layout()
fig.savefig(FIGURES / "Warning_POD_FAR_test.png", dpi=150, bbox_inches="tight")
plt.show()
caption("Đường POD-FAR trên test (trung bình 3 hạt giống) khi f chạy từ 0,50 (phải trên) tới 1,00 (vòng tròn rỗng, cách "
        "chấm của bộ đánh giá); ngôi sao là f chọn trên validation của chính cấu hình đó. Ngôi sao cao hơn vòng tròn là "
        "bắt thêm trận, lệch phải là báo nhầm thêm.")

s0 = SUMMARY[SUMMARY.configuration.isin(SAME_PARAM) & SUMMARY.tolerance.eq(0)]
fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
x = np.arange(len(SAME_PARAM))
for ax, T, letter in zip(axes, RETURN_PERIODS, "abcd"):
    d = s0[s0["T"] == T].set_index("configuration").reindex(SAME_PARAM)
    ax.bar(x - 0.2, d.CSI_f1_mean, 0.4, yerr=d.CSI_f1_std, color="#b8c4cc", capsize=3, label="f = 1.0")
    ax.bar(x + 0.2, d.CSI_sel_mean, 0.4, yerr=d.CSI_sel_std, color=[COLORS[CONF_CORE[c]] for c in SAME_PARAM],
           capsize=3, label="selected f")
    ax.set_xticks(x, [LABEL[CONF_CORE[c]] for c in SAME_PARAM], rotation=30)
    ax.set_title(f"({letter}) {T:g}-year return period")
    ax.grid(alpha=0.3, axis="y")
axes[0].set_ylabel("CSI on test (mean ± SD of 3 seeds)")
handles = [plt.Rectangle((0, 0), 1, 1, color="#b8c4cc"), plt.Rectangle((0, 0), 1, 1, color="#555555")]
fig.legend(handles, ["warning at 1.0 x threshold", "factor selected on validation"], loc="upper left",
           bbox_to_anchor=(1.0, 0.9))
fig.suptitle("CSI on test before and after lowering the warning factor (same-day onset matching)")
fig.tight_layout()
fig.savefig(FIGURES / "Warning_CSI_test.png", dpi=150, bbox_inches="tight")
plt.show()
up = int((s0.seeds_CSI_up == s0.seeds).sum())
caption(f"CSI trên test ở f = 1 (xám) và ở f chọn trên validation (màu), trung bình ± độ lệch chuẩn 3 hạt giống; "
        f"{up}/{len(s0)} tổ hợp cấu hình x chu kỳ có CSI tăng ở cả 3 hạt giống.")

# %% Phần 9 - Lưu bảng, environment, manifest
np.savez_compressed(OUT / "C2_validation_lead1.npz", dates=VAL_DATES.to_numpy().astype("datetime64[D]"),
                    basin_ids=np.array(IDS), area_gov_km2=AREA, obs_mm_day=VAL_OBS, persistence_mm_day=VAL_PERSISTENCE,
                    runs=np.array(RUNS), sim_raw_mm_day=np.stack([VAL_RAW[r] for r in RUNS]).astype(np.float32))
META.to_csv(TABLES / "Warning_run_check.csv", index=False)
coverage.to_csv(TABLES / "Warning_coverage.csv", index=False)
SWEEP.to_csv(TABLES / "Warning_sweep.csv", index=False)
RULE.merge(SHARED, on=["T", "tolerance"]).to_csv(TABLES / "Warning_rule.csv", index=False)
SELECTED.to_csv(TABLES / "Warning_selected_test.csv", index=False)
SUMMARY.to_csv(TABLES / "Warning_selected_summary.csv", index=False)
summary = dict(complete=True, notebook="05_C2_LamaHCEExt_WarningThreshold", library_commit=FREEZE_C, runs=len(RUNS),
               IDs=len(IDS), validation=[str(VAL_DATES[0].date()), str(VAL_DATES[-1].date())],
               test=[str(test_dates[0].date()), str(test_dates[-1].date())], factors=list(FACTORS),
               tolerances=list(TOLERANCES), common_day_IDs=coverage.set_index("period").common_day_IDs.to_dict(),
               max_abs_NSE_val_diff=float(META.NSE_val_diff.abs().max()),
               max_abs_reuse_diff=float(META.reuse_max_abs_diff.max()),
               C2_compare_manifest_sha256=sha256(compare_dir / "manifest.csv"),
               A1_files={p.name: sha256(p) for p in a1_paths}, minutes=round((time.time() - started) / 60, 1))
write_json(OUT / "warning_summary.json", summary)
write_json(OUT / "environment.json", dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                                          torch=torch.__version__, torch_cuda=torch.version.cuda,
                                          gpu=torch.cuda.get_device_name(0), neuralhydrology_commit=FREEZE_C,
                                          C2_compare_version_expected=1, C2_train_version_expected=1,
                                          A1_version_expected=3, A3_version_expected=1))
outputs = sorted(p for p in OUT.rglob("*") if p.is_file() and "tmp" not in p.relative_to(OUT).parts)
export_manifest(OUT, outputs)
print(json.dumps(summary, ensure_ascii=False, indent=2))
print("Gửi warning_summary.json, environment.json, manifest.csv, Tables/, Figures/ (C2_validation_lead1.npz giữ trên Kaggle).")
