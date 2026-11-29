# Dựng static/data/warning.json cho mục "Cảnh báo lũ" từ bảng của notebook 05_C2_LamaHCEExt_WarningThreshold Version 1
# (Workspace/06_Evaluation/05_C2_LamaHCEExt_WarningThreshold/Tables): năm cấu hình C2 mức cùng tham số, mỗi chu kỳ lặp lại
# và mỗi dung sai ghép một dòng (f chọn trên validation, POD/FAR/CSI test ở f = 1 và ở f đã chọn, trung bình ± độ lệch
# chuẩn 3 hạt giống) và đường POD-FAR test theo f (trung bình 3 hạt giống). Kiểm sha256 theo manifest.csv của notebook.
# Chạy: python build_warning.py

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "06_Evaluation" / "05_C2_LamaHCEExt_WarningThreshold"
OUT = HERE / "static" / "data" / "warning.json"
CONFIGS = {"lstm": "lstm_L2_x1_lr1e-3", "gru": "gru_L2_x1_lr1e-3", "transformer": "transformer_L2_x1_lr1e-3",
           "s4d": "s4d_L4_x1_lr1e-3", "mamba": "mamba_L2_x1_lr1e-3"}
TABLES = ("Tables/Warning_selected_summary.csv", "Tables/Warning_sweep.csv", "Tables/Warning_rule.csv")
METRICS = ("POD", "FAR", "CSI")


def check_manifest():
    # Bảng phải trùng sha256 của Output Kaggle => không dựng từ bản đã sửa tay
    manifest = pd.read_csv(SOURCE / "manifest.csv").set_index("file")
    for name in TABLES:
        digest = hashlib.sha256((SOURCE / name).read_bytes()).hexdigest()
        if digest != manifest.loc[name, "sha256"]:
            raise ValueError(f"{name} lệch sha256 so với manifest.csv")


def r(value, nd=6):
    return round(float(value), nd)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    check_manifest()
    summary = pd.read_csv(SOURCE / TABLES[0])
    sweep = pd.read_csv(SOURCE / TABLES[1])
    rule = pd.read_csv(SOURCE / TABLES[2])
    run_info = json.loads((SOURCE / "warning_summary.json").read_text(encoding="utf-8"))
    by_config = {v: k for k, v in CONFIGS.items()}

    rows = []
    for _, x in summary[summary.configuration.isin(CONFIGS.values())].iterrows():
        row = dict(core=by_config[x.configuration], T=float(x["T"]), tolerance=int(x.tolerance), factor=r(x.factor_sel, 2),
                   seeds_CSI_up=int(x.seeds_CSI_up), seeds=int(x.seeds),
                   hit=[r(x.hit_f1_mean, 1), r(x.hit_sel_mean, 1)],
                   false_alarm=[r(x.false_alarm_f1_mean, 1), r(x.false_alarm_sel_mean, 1)])
        for m in METRICS:
            row[m] = dict(f1=[r(x[f"{m}_f1_mean"]), r(x[f"{m}_f1_std"])], sel=[r(x[f"{m}_sel_mean"]), r(x[f"{m}_sel_std"])])
        rows.append(row)
    if len(rows) != len(CONFIGS) * 4 * 2:
        raise ValueError(f"Thiếu dòng tóm tắt: {len(rows)}")

    test = sweep[sweep.period.eq("test") & sweep.configuration.isin(CONFIGS.values())]
    if not (test.groupby(["configuration", "T", "tolerance", "factor"]).size() == 3).all():
        raise ValueError("Đường quét test không đủ 3 hạt giống ở mọi điểm.")
    means = test.groupby(["configuration", "T", "tolerance", "factor"])[list(METRICS)].mean()
    curves = []
    for (conf, T, tol), part in means.groupby(level=[0, 1, 2]):
        part = part.droplevel([0, 1, 2]).sort_index()
        curves.append(dict(core=by_config[conf], T=float(T), tolerance=int(tol), factor=[r(f, 2) for f in part.index],
                           **{m: [r(v) for v in part[m]] for m in METRICS}))
    # Số trận quan trắc không phụ thuộc run hay f (cùng giao chấm) => kiểm rồi lấy một giá trị mỗi chu kỳ, dung sai
    events = (test.hit + test.missed).groupby([test["T"], test.tolerance])
    if not (events.nunique() == 1).all():
        raise ValueError("Số trận quan trắc khác nhau giữa các run.")
    observed = {f"{T:g}_{tol}": int(v) for (T, tol), v in events.first().items()}
    shared = {f"{T:g}_{tol}": r(v, 2) for (T, tol), v in rule.groupby(["T", "tolerance"]).factor_shared.first().items()}

    data = dict(schema=1, source="05_C2_LamaHCEExt_WarningThreshold Version 1", factors=run_info["factors"],
                periods=[1.5, 2.0, 5.0, 10.0], cores=list(CONFIGS), configs=CONFIGS, observed_events=observed,
                shared_factor=shared, common_day_ids=run_info["common_day_IDs"], rows=rows, curves=curves)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{OUT.relative_to(HERE)}: {len(rows)} dòng, {len(curves)} đường, {OUT.stat().st_size / 1e3:.1f} kB")


if __name__ == "__main__":
    main()
