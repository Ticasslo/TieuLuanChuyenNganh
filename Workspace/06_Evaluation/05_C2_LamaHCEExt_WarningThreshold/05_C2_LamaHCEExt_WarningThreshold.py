# =============================================================================
# Ngưỡng cảnh báo lũ trên dự báo C2: hạ ngưỡng báo (hệ số f x ngưỡng Gumbel của lưu vực) để đổi báo nhầm lấy ít bỏ
# sót (góp ý GVHD họp 27/9/2026: ưu tiên báo động nhầm hơn bỏ sót lũ). Ngưỡng của quan trắc giữ nguyên; chỉ luật báo trên
# dự báo đổi. Một luật chung (hệ số f cho mỗi chu kỳ lặp lại) chọn trên kỳ validation 2010-2013 bằng CSI gộp số trận của
# LSTM và GRU (hai lõi dẫn đầu C2), rồi áp nguyên cho cả năm lõi trên kỳ test 2014-2017.
# Chạy trên máy (CPU), không huấn luyện: dùng best_model.pt của 5 run C2 trong gói demo (mỗi lõi một run, như trang demo)
# và DemoRuntime/forecast.py (cùng hàm dự báo của demo D2-D4). Chỉ LSTM, GRU chạy lại kỳ validation: trên CPU 4 luồng
# một lưu vực mất LSTM 19 giây, Transformer 57 giây, S4D 10 giây, Mamba (mambapy) khoảng 130 giây => năm lõi khoảng
# 27 giờ; LSTM + GRU dùng chung dataset mỗi lưu vực, đo được 68 phút. Kỳ test dùng chuỗi dự báo của gói demo (D1: lệch 0 mm/ngày so với NPZ C2). Hàm đoạn vượt, gộp USWRC, ghép sự kiện lấy nguyên văn từ
# Workspace/06_Evaluation/01_Evaluation_LamaHCEExt/01_Evaluation_LamaHCEExt.py.
# Chạy (từ gốc repo, môi trường có fork freeze-H2 + mambapy, ví dụ môi trường demo H):
#   python Workspace/06_Evaluation/05_C2_LamaHCEExt_WarningThreshold/05_C2_LamaHCEExt_WarningThreshold.py \
#       --bundle D:/TLCN/Website_Bundle --raw <LamaH_extended> --a1 <thư mục Tables của A1> --cache <thư mục tạm>
#
# MỤC LỤC
#   Phần 1 - Đường dẫn, hàm của bộ đánh giá, ngưỡng A1
#   Phần 2 - Năm run C2: kiểm sha256 best_model.pt với bảng bàn giao C2
#   Phần 3 - Dự báo kỳ validation của LSTM, GRU (CPU), kiểm NSE trung vị với số của notebook huấn luyện
#   Phần 4 - Quét hệ số f trên validation, chọn một f chung cho mỗi chu kỳ lặp lại theo CSI gộp
#   Phần 5 - Chấm kỳ test ở f = 1 và f đã chọn
#   Phần 6 - Hình đường POD-FAR trên test
#   Phần 7 - Danh mục tệp

# %% Phần 1 - Đường dẫn, hàm của bộ đánh giá, ngưỡng A1
import argparse
import ast
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EVAL_PY = ROOT / "Workspace/06_Evaluation/01_Evaluation_LamaHCEExt/01_Evaluation_LamaHCEExt.py"
HANDOFF = ROOT / "Workspace/05_Training/13_C2_LamaHCEExt_Compare/Tables/C2_handoff.csv"
TABLES, FIGURES = HERE / "Tables", HERE / "Figures"
RUNS = {"LSTM": "SF_lstm_L2_x1_lr1e-3_C2_seed333", "GRU": "SF_gru_L2_x1_lr1e-3_C2_seed111",
        "Transformer": "SF_transformer_L2_x1_lr1e-3_C2_seed222", "S4D": "SF_s4d_L4_x1_lr1e-3_C2_seed222",
        "Mamba": "SF_mamba_L4_x3_lr1e-3_C2_seed222"}
RETURN_PERIODS = (1.5, 2.0, 5.0, 10.0)
FACTORS = tuple(np.round(np.arange(0.50, 1.0001, 0.05), 2))
TOLERANCES = (0, 1)                      # 0: bảng chính (cùng ngày bắt đầu, hạn 1); 1: bảng phụ ±1 ngày
VAL_CORES = ("LSTM", "GRU")              # lõi chạy lại kỳ validation để chọn luật cảnh báo
NSE_TOL = 1e-4                          # CPU so với GPU T4: lệch NSE trung vị validation cho phép

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", type=Path, required=True)
ap.add_argument("--raw", type=Path, required=True)
ap.add_argument("--a1", type=Path, required=True)
ap.add_argument("--cache", type=Path, required=True)
args = ap.parse_args()
sys.stdout.reconfigure(encoding="utf-8")
TABLES.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)
args.cache.mkdir(parents=True, exist_ok=True)

# Lấy nguyên văn các hàm sự kiện của bộ đánh giá (theo tên, không chép tay)
NEEDED = ("ratio", "exceedance_runs", "uswrc", "match_events")
tree = ast.parse(EVAL_PY.read_text(encoding="utf-8"))
src = [ast.get_source_segment(EVAL_PY.read_text(encoding="utf-8"), n) for n in tree.body
       if isinstance(n, ast.FunctionDef) and n.name in NEEDED]
if len(src) != len(NEEDED):
    raise RuntimeError("Không tìm đủ hàm sự kiện trong bộ đánh giá")
EV = {"np": np, "math": __import__("math")}
exec("\n\n".join(src), EV)
exceedance_runs, uswrc, match_events = EV["exceedance_runs"], EV["uswrc"], EV["match_events"]

cat = json.loads((args.bundle / "catalog.json").read_text(encoding="utf-8"))
IDS = [str(i) for i in cat["ids"]]
AREAS = np.array([float(cat["areas"][i]) for i in IDS])
TO_MM = 86.4 / AREAS[:, None]
fl = pd.read_csv(args.a1 / "A1_P10_flood_return_levels.csv", dtype={"basin_id": str})
fl = fl[fl.policy.eq("half_calendar_primary")].assign(basin_id=lambda d: d.basin_id.map(lambda x: str(int(x))))
THR = fl.set_index(["basin_id", "return_period_years"]).threshold_mm_day
if set(THR.index) != {(b, t) for b in IDS for t in RETURN_PERIODS} or not np.isfinite(THR).all():
    raise RuntimeError("Ngưỡng Gumbel A1 không đủ 451 lưu vực x 4 chu kỳ lặp lại")


def events(values, threshold, area, mask, tol):
    # Như score_events của bộ đánh giá: gộp USWRC, bỏ sự kiện không thấy đầu/cuối hoặc cửa sổ ghép có ngày thiếu
    v = np.where(mask, values, np.nan)
    ev, _ = uswrc(v, exceedance_runs(v, threshold), area)
    return [e for e in ev if e["onset_observed"] and e["ending_observed"] and e["start"] - tol >= 0
            and e["start"] + tol < len(mask) and mask[e["start"] - tol:e["start"] + tol + 1].all()]


def score(obs, sim, factors, tol):
    # Gộp 451 lưu vực: số trận bắt, bỏ sót, báo nhầm khi báo lũ ở f x ngưỡng; ngưỡng quan trắc giữ nguyên
    rows = []
    mask = np.isfinite(obs) & np.isfinite(sim)
    for T in RETURN_PERIODS:
        obs_ev = {k: events(obs[k], float(THR[(b, T)]), AREAS[k], mask[k], tol) for k, b in enumerate(IDS)
                  if mask[k].any()}
        for f in factors:
            h = mi = fa = 0
            for k, o in obs_ev.items():
                s = events(sim[k], f * float(THR[(IDS[k], T)]), AREAS[k], mask[k], tol)
                n = len(match_events(o, s, tol))
                h, mi, fa = h + n, mi + len(o) - n, fa + len(s) - n
            rows.append(dict(T=T, factor=f, tolerance=tol, hit=h, missed=mi, false_alarm=fa,
                             POD=h / (h + mi), FAR=fa / (h + fa) if h + fa else np.nan, CSI=h / (h + mi + fa)))
    return pd.DataFrame(rows)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# %% Phần 2 - Năm run C2: kiểm sha256 best_model.pt với bảng bàn giao C2
handoff = pd.read_csv(HANDOFF)
check = []
for core, run in RUNS.items():
    conf, seed = run.removeprefix("SF_").split("_C2_seed")
    row = handoff[(handoff["cấu hình"] == conf) & (handoff["hạt giống"] == int(seed))]
    if len(row) != 1:
        raise RuntimeError(f"{run}: không có trong C2_handoff.csv")
    got = sha256(args.bundle / "checkpoints" / run / "best_model.pt")
    check.append(dict(core=core, run=run, epoch=int(row["epoch chọn"].iloc[0]), NSE_val_C2=float(row["NSE val"].iloc[0]),
                      NSE_test_C2=float(row["NSE test"].iloc[0]), sha256_ok=got == row["sha256 best_model.pt"].iloc[0]))
check = pd.DataFrame(check)
print(check.to_string(index=False))
if not check.sha256_ok.all():
    raise RuntimeError("best_model.pt trong gói demo khác bản bàn giao C2")

# %% Phần 3 - Dự báo kỳ validation của LSTM, GRU (CPU), kiểm NSE trung vị với số của notebook huấn luyện
sys.path.insert(0, str(ROOT / "Workspace/07_Demo"))
from DemoRuntime.forecast import DemoForecaster                      # noqa: E402
from neuralhydrology.datautils.gpu_loader import GpuBatchLoader      # noqa: E402

VAL_CACHE = args.cache / "C2_validation_lead1.npz"
if VAL_CACHE.exists():
    z = np.load(VAL_CACHE)
    VAL_DATES, VAL_OBS = z["dates"], z["obs"]
    VAL_SIM = {core: z[core] for core in VAL_CORES}
else:
    models = {core: DemoForecaster(args.bundle / "checkpoints" / RUNS[core], args.raw, IDS, AREAS, args.cache,
                                   device="cpu") for core in VAL_CORES}
    first = next(iter(models.values()))
    for core, m in models.items():
        # cùng dữ liệu, cùng bộ chuẩn hóa => dựng dataset một lần cho các lõi
        same = all(getattr(m.cfg, k) == getattr(first.cfg, k) for k in
                   ("seq_length", "hindcast_inputs", "forecast_inputs", "validation_start_date", "validation_end_date"))
        if not same or not m.scaler["xarray_feature_center"].equals(first.scaler["xarray_feature_center"]):
            raise RuntimeError(f"{core}: config dữ liệu hoặc bộ chuẩn hóa khác LSTM")
    VAL_DATES = pd.date_range(first.cfg.validation_start_date, first.cfg.validation_end_date).to_numpy("datetime64[D]")
    VAL_OBS = np.full((len(IDS), len(VAL_DATES)), np.nan)
    VAL_SIM = {core: np.full_like(VAL_OBS, np.nan) for core in VAL_CORES}
    t0 = time.time()
    for k, b in enumerate(IDS):
        ds = first.dataset_type(first.cfg, is_train=False, period="validation", basin=b,
                                scaler=copy.deepcopy(first.scaler))
        if len(ds) == 0:
            continue
        for core, m in models.items():
            loader = GpuBatchLoader(ds, batch_size=512, device=m.device, shuffle=False, with_dates=True)
            d, s, o = (np.concatenate(c) for c in zip(*(m._forward(x) for x in loader)))
            idx = np.searchsorted(VAL_DATES, d[:, 0])
            VAL_SIM[core][k, idx] = np.maximum(s[:, 0], 0)               # chặn âm như clip_targets_to_zero
            VAL_OBS[k, idx] = o[:, 0]
        if k % 50 == 0:
            print(f"validation {k + 1}/{len(IDS)} lưu vực, {(time.time() - t0) / 60:.1f} phút", flush=True)
    np.savez_compressed(VAL_CACHE, dates=VAL_DATES, obs=VAL_OBS, **VAL_SIM)


def nse_median(obs, sim):
    vals = []
    for o, s in zip(obs, sim):
        m = np.isfinite(o) & np.isfinite(s)
        if m.sum() > 1 and np.var(o[m]) > 0:
            vals.append(1 - np.sum((s[m] - o[m]) ** 2) / np.sum((o[m] - o[m].mean()) ** 2))
    return float(np.median(vals)), len(vals)


check["NSE_val_CPU"] = [nse_median(VAL_OBS, VAL_SIM[c])[0] if c in VAL_CORES else np.nan for c in check.core]
check["NSE_val_diff"] = check.NSE_val_CPU - check.NSE_val_C2
print(check[["core", "NSE_val_C2", "NSE_val_CPU", "NSE_val_diff"]].to_string(index=False))
if (check.NSE_val_diff.dropna().abs() > NSE_TOL).any():
    raise RuntimeError("NSE trung vị validation chạy lại khác số của notebook huấn luyện C2")

# %% Phần 4 - Quét hệ số f trên validation, chọn một f chung cho mỗi chu kỳ lặp lại theo CSI gộp
val = pd.concat([score(VAL_OBS, VAL_SIM[c], FACTORS, tol).assign(core=c) for c in VAL_CORES for tol in TOLERANCES])
pooled = val.groupby(["T", "tolerance", "factor"], as_index=False)[["hit", "missed", "false_alarm"]].sum()
pooled["CSI"] = pooled.hit / (pooled.hit + pooled.missed + pooled.false_alarm)
# f có CSI gộp hai lõi cao nhất; bằng nhau => lấy f lớn hơn (ít báo nhầm hơn)
rule = (pooled.sort_values(["CSI", "factor"], ascending=[False, False]).groupby(["T", "tolerance"], as_index=False)
        .first()[["T", "tolerance", "factor", "CSI"]].rename(columns={"factor": "factor_selected", "CSI": "CSI_val"}))
print(rule.to_string(index=False))
best = pd.concat([rule.assign(core=c) for c in RUNS])

# %% Phần 5 - Chấm kỳ test ở f = 1 và f đã chọn
test_obs = np.load(args.bundle / "observed.npy") * TO_MM
test = []
for core, run in RUNS.items():
    sim = np.load(args.bundle / f"series/{run}_lead1.npy") * TO_MM
    for tol in TOLERANCES:
        test.append(score(test_obs, sim, FACTORS, tol).assign(core=core))
test = pd.concat(test)
check["NSE_test_bundle"] = [nse_median(test_obs, np.load(args.bundle / f"series/{r}_lead1.npy") * TO_MM)[0]
                            for r in check.run]
summary = best.merge(test[test.factor == 1.0][["core", "T", "tolerance", "POD", "FAR", "CSI"]],
                     on=["core", "T", "tolerance"])
sel = test.merge(best, left_on=["core", "T", "tolerance", "factor"],
                 right_on=["core", "T", "tolerance", "factor_selected"])
summary = summary.merge(sel[["core", "T", "tolerance", "POD", "FAR", "CSI"]], on=["core", "T", "tolerance"],
                        suffixes=("_f1", "_sel"))
val.to_csv(TABLES / "Warning_validation_sweep.csv", index=False)
rule.to_csv(TABLES / "Warning_rule.csv", index=False)
test.to_csv(TABLES / "Warning_test_sweep.csv", index=False)
summary.to_csv(TABLES / "Warning_selected_test.csv", index=False)
check.to_csv(TABLES / "Warning_run_check.csv", index=False)
pd.set_option("display.width", 220)
print(summary.round(3).to_string(index=False))

# %% Phần 6 - Hình đường POD-FAR trên test
import matplotlib                                                    # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                      # noqa: E402

COLORS = {"LSTM": "#1d6fa5", "GRU": "#c2622d", "Transformer": "#8a4f9e", "S4D": "#5b8c3a", "Mamba": "#0f8a84"}
fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), sharey=True)
for ax, T, letter in zip(axes, RETURN_PERIODS, "abcd"):
    for core in RUNS:
        d = test[(test.core == core) & (test["T"] == T) & (test.tolerance == 0)].sort_values("factor")
        ax.plot(d.FAR, d.POD, "-", color=COLORS[core], lw=1.4, label=core)
        one = d[d.factor == 1.0]
        ax.plot(one.FAR, one.POD, "o", color=COLORS[core], ms=6, mfc="white")
        f = best[(best.core == core) & (best["T"] == T) & (best.tolerance == 0)].factor_selected.iloc[0]
        s = d[d.factor == f]
        ax.plot(s.FAR, s.POD, "*", color=COLORS[core], ms=12)
    ax.set_title(f"({letter}) {T:g}-year return period")
    ax.set_xlabel("False alarm ratio (FAR)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Probability of detection (POD)")
handles, labels = axes[0].get_legend_handles_labels()
handles += [plt.Line2D([], [], ls="", marker="o", mfc="white", mec="k"), plt.Line2D([], [], ls="", marker="*", c="k", ms=11)]
labels += ["warning at 1.0 x threshold", "factor selected on validation (LSTM + GRU)"]
fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.0, 0.9))
fig.suptitle(f"C2 flood warnings on test 2014-2017: warning when forecast > f x Gumbel threshold, "
             f"f = {FACTORS[0]:.2f}-{FACTORS[-1]:.2f}, same-day onset matching")
fig.tight_layout()
fig.savefig(FIGURES / "Warning_POD_FAR_test.png", dpi=150, bbox_inches="tight")

# %% Phần 7 - Danh mục tệp
files = sorted(p for p in (*TABLES.iterdir(), *FIGURES.iterdir()) if p.is_file())
pd.DataFrame([dict(file=p.relative_to(HERE).as_posix(), sha256=sha256(p)) for p in files]).to_csv(
    HERE / "manifest.csv", index=False)
print("Xong:", len(files), "tệp")
