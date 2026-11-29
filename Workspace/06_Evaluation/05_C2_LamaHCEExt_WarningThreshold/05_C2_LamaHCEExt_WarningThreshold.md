# Ngưỡng cảnh báo lũ trên dự báo C2

Notebook: `05_C2_LamaHCEExt_WarningThreshold.py` (Kaggle GPU T4, không huấn luyện).

## 1. Mục đích

Ở kết quả chính của bộ đánh giá (Chương 6 Mục 6.9.5), năm lõi C2 chỉ bắt được 9,5–15,4% số trận lũ chu kỳ hai năm khi bắt buộc cùng ngày khởi phát, và mọi lõi hụt đỉnh (%BiasFHV trung vị âm, Mục 6.8.1). Góp ý GVHD (`Document/02_Meetings/Meeting_2026-09-27.md`) đặt ưu tiên báo động nhầm hơn bỏ sót lũ (`02_Pipeline.md` Mục 6.2). Notebook hỏi: không huấn luyện lại, chỉ hạ **ngưỡng phát cảnh báo** trên chính dự báo C2, thì bắt thêm được bao nhiêu trận và chịu thêm bao nhiêu báo nhầm.

## 2. Luật cảnh báo và cách chọn hệ số

- Ngưỡng lũ quan trắc giữ nguyên như bộ đánh giá: Gumbel L-moments, chu kỳ lặp lại T = 1,5; 2; 5; 10 năm, mẫu `half_calendar_primary`, quan trắc 01/01/1981–31/12/2013 (`Workspace/02_Exploration/01_A1_LamaHCEExt_Explore/01_A1_LamaHCEExt_Explore.md` Mục 10.4). Một trận lũ thật vẫn là đoạn quan trắc vượt ngưỡng này.
- Chỉ phía dự báo đổi: phát cảnh báo khi dự báo vượt **f × ngưỡng**, f = 0,50–1,00, bước 0,05; f = 1 là cách chấm của bộ đánh giá. Ví dụ: lưu vực 243 (257,7 km²) có ngưỡng hai năm 11,79 mm/ngày, khoảng 35,2 m³/s (Q = q × diện tích / 86,4); với f = 0,80, cảnh báo phát khi dự báo vượt 9,43 mm/ngày, khoảng 28,1 m³/s.
- Chấm bằng nguyên văn `score_events` và các hàm gộp USWRC, ghép một–một của `Workspace/06_Evaluation/01_Evaluation_LamaHCEExt/01_Evaluation_LamaHCEExt.py`, gọi với chuỗi dự báo chia cho f. Hai cách tương đương chính xác: dự báo/f > ngưỡng khi và chỉ khi dự báo > f × ngưỡng, còn luật gộp USWRC (khoảng cách hai đỉnh, đáy dưới 0,75 lần đỉnh nhỏ hơn) không đổi khi nhân cả chuỗi với một hằng số dương. Bảng chính ghép cùng ngày khởi phát, bảng phụ ±1 ngày.
- Giao chấm mỗi kỳ: ngày–lưu vực có quan trắc, persistence và dự báo hữu hạn của đủ 24 run C2. Trên test, giao này là giao của Evaluation V10 phần kịch bản C2 (S0, 657.347 ngày–lưu vực), nên số trận ở f = 1 phải trùng bảng chính thức `Archive/Version10/C2_scenarios/Evaluation_C2_scenarios_events_pooled_S0.csv`.
- **Chọn f riêng cho từng cấu hình** trên kỳ validation 2010–2013: f có CSI cao nhất khi cộng số trận của 3 hạt giống; bằng nhau thì lấy f lớn hơn (ít báo nhầm hơn). CSI = h/(h+m+f) phạt cả bỏ sót lẫn báo nhầm nên có đỉnh, không cho hạ ngưỡng vô hạn. Test không tham gia chọn. Phân tích độ nhạy: một f chung cho mọi lõi, cộng số trận 15 run mức cùng tham số.
- Kỳ validation không có trong NPZ bàn giao C2, nên notebook dự báo lại bằng `best_model.pt` của 24 run C2 trên T4, cùng lớp dự báo `DemoForecaster` của D1. Kiểm: sha256 checkpoint, config, scaler khớp bàn giao C2; NSE trung vị validation tính lại lệch số của notebook huấn luyện không quá 10⁻⁴; nhãn của dataset trùng qmax gốc đổi mm/ngày; dùng chung một lô GPU cho 24 mô hình không đổi dự báo (kiểm ở lưu vực đầu tiên).

## 3. Chạy trên Kaggle

| Cài đặt | Giá trị |
|---|---|
| Tạo notebook | Copy & Edit `01_D1_LamaHCEExt_Inference` Version 2 (giữ ảnh T4 cu128 và Input của D1), đổi tên thành `05_C2_LamaHCEExt_WarningThreshold`, thay toàn bộ mã bằng tệp `.py` này |
| Thiết bị | GPU T4, Internet On (cài fork `freeze-C` từ GitHub) |
| Input có sẵn từ D1 | `lamah-ce-ext`, Output `02_A3_LamaHCEExt_Benchmarks` V1, `13_C2_LamaHCEExt_Compare` V1, `01_0_MambaSSM_Build` V1, Output Version 1 của 24 notebook ở cột `notebook` của `Workspace/05_Training/13_C2_LamaHCEExt_Compare/Tables/C2_handoff.csv` (x3 dùng bản `_Cont`); các Input bước D của D1 không dùng, để nguyên được |
| Input thêm | Output `01_A1_LamaHCEExt_Explore` Version 3 (`A1_P10_flood_return_levels.csv`, `A1_P10_qmax_level_thresholds.csv`) |
| Thư viện | `freeze-C` = `db6dc1ffcd8c14994cd80be3ed8ff417002c01a1` (cùng run C2) |
| Output | `/kaggle/working/warning_output` |

Nếu không Copy & Edit được D1, Copy & Edit một notebook huấn luyện C2 bất kỳ Version 1 (ảnh cu128) rồi gắn đủ 29 Input ở bảng.

Bản chính thức: **Version 1** (`05_C2_LamaHCEExt_WarningThreshold.ipynb`, Save & Run All 80,2 phút trên T4, trong đó dự báo validation 451 lưu vực × 24 run 74,5 phút). Repo giữ `Tables/`, `Figures/`, `warning_summary.json`, `environment.json`, `manifest.csv` trùng sha256 với Output; `C2_validation_lead1.npz` (dự báo validation 24 run, 65,5 MB) chỉ nằm trong Output Kaggle.

## 4. Kiểm tra

| Kiểm | Kết quả |
|---|---|
| NSE trung vị validation tính lại so với notebook huấn luyện C2 (24 run) | lệch lớn nhất 3,5 × 10⁻⁸ (`Tables/Warning_run_check.csv`) |
| Dùng chung một lô GPU cho 24 mô hình | lệch 0 ở lưu vực đầu tiên |
| Giao chấm | validation 656.268, test 657.347 ngày–lưu vực, cả hai đủ 451 lưu vực (`Tables/Warning_coverage.csv`) |
| Số trận ở f = 1 trên test so với Evaluation V10 C2 S0 | trùng hit, missed, false alarm ở cả 96 dòng (24 run × 4 chu kỳ) của bảng cùng ngày và 96 dòng của bảng ±1 ngày (`Archive/Version10/C2_scenarios/Evaluation_C2_scenarios_events_pooled_S0.csv`, `..._tolerance1_S0.csv`) |
| Manifest | 12/12 tệp trùng sha256 |

Dòng cuối cho thấy bộ chấm của notebook là đúng bộ chấm chính thức, nên mọi khác biệt ở f < 1 chỉ do hạ ngưỡng phát cảnh báo.

## 5. Kết quả

### 5.1. Hệ số chọn trên validation

Trên validation, CSI theo f có một đỉnh rõ ở mọi lõi và mọi chu kỳ (`Figures/Warning_CSI_validation.png`): hạ ngưỡng từ 1,00 làm CSI tăng vì bắt thêm trận nhanh hơn báo nhầm thêm, qua đỉnh thì báo nhầm lấn át. Ở 64 tổ hợp (8 cấu hình × 4 chu kỳ × 2 dung sai), f được chọn chỉ nằm trong 0,70–0,90: 0,70 hai lần, 0,75 mười chín lần, 0,80 hai mươi ba lần, 0,85 mười chín lần, 0,90 một lần (`Tables/Warning_rule.csv`). f chung cho 15 run mức cùng tham số là 0,80 ở mọi chu kỳ, trừ T = 2 năm cùng ngày (0,75) và T = 1,5 năm ±1 ngày (0,85).

![CSI validation theo hệ số cảnh báo](Figures/Warning_CSI_validation.png)

*Hình 1. CSI trên validation 2010–2013 (cộng số trận của 3 hạt giống) theo hệ số f của năm cấu hình mức cùng tham số, ghép cùng ngày khởi phát, bốn chu kỳ lặp lại (a)–(d); ngôi sao là f được chọn. Mọi đường có đỉnh trong khoảng 0,70–0,85 rồi giảm khi tiến về 0,50.*

### 5.2. Kết quả trên test

Bảng dưới ở chu kỳ hai năm (1.073 trận quan trắc trên giao test), trung bình ± độ lệch chuẩn 3 hạt giống, mức cùng tham số. Mũi tên đọc là "từ f = 1 sang f đã chọn".

| Lõi | f (cùng ngày) | Bắt được | Báo nhầm | POD (%) | FAR (%) | CSI (%) | CSI ±1 ngày (%), f riêng |
|---|---:|---:|---:|---:|---:|---:|---:|
| LSTM | 0,75 | 165 → 298 | 321 → 1.061 | 15,4 ± 1,4 → 27,8 ± 0,4 | 66,1 → 78,0 | 11,8 ± 1,0 → 14,0 ± 0,6 | 25,8 → 30,4 (0,85) |
| GRU | 0,80 | 163 → 273 | 332 → 878 | 15,2 ± 1,6 → 25,4 ± 2,3 | 67,0 → 76,2 | 11,6 ± 0,9 → 14,0 ± 0,5 | 24,4 → 29,8 (0,85) |
| Transformer | 0,75 | 156 → 304 | 346 → 1.156 | 14,5 ± 1,2 → 28,3 ± 1,2 | 68,9 → 79,1 | 11,0 ± 0,8 → 13,6 ± 0,6 | 22,1 → 29,0 (0,80) |
| S4D | 0,75 | 101 → 229 | 197 → 732 | 9,4 ± 1,6 → 21,4 ± 2,3 | 66,1 → 76,1 | 8,0 ± 1,4 → 12,7 ± 1,6 | 17,7 → 29,2 (0,75) |
| Mamba | 0,80 | 145 → 260 | 304 → 802 | 13,5 ± 1,7 → 24,2 ± 2,3 | 67,5 → 75,3 | 10,5 ± 0,9 → 13,8 ± 0,5 | 24,3 → 29,2 (0,85) |

Nguồn: `Tables/Warning_selected_summary.csv` (đủ 8 cấu hình, 4 chu kỳ, 2 dung sai), từng run ở `Tables/Warning_selected_test.csv`, đường quét đủ 11 hệ số ở `Tables/Warning_sweep.csv`.

![POD-FAR trên test](Figures/Warning_POD_FAR_test.png)

*Hình 2. Đường POD–FAR trên test 2014–2017 (trung bình 3 hạt giống) khi f chạy từ 1,00 (vòng tròn rỗng, cách chấm của bộ đánh giá) xuống 0,50, bốn chu kỳ (a)–(d), ghép cùng ngày; ngôi sao là f chọn trên validation. Mọi ngôi sao cao hơn và lệch phải so với vòng tròn: bắt nhiều hơn, báo nhầm nhiều hơn.*

![CSI trên test trước và sau](Figures/Warning_CSI_test.png)

*Hình 3. CSI trên test ở f = 1 (xám) và ở f chọn trên validation (màu), trung bình ± độ lệch chuẩn 3 hạt giống, bốn chu kỳ (a)–(d), ghép cùng ngày.*

Đọc kết quả:

- **Hạ ngưỡng giúp ổn định ở mọi run.** CSI test tăng ở đủ 192/192 trường hợp (24 run × 4 chu kỳ × 2 dung sai), POD tăng ở 192/192, FAR tăng ở 183/192. Ở chu kỳ hai năm cùng ngày, POD tăng 10,3–13,8 điểm phần trăm, gấp 6–12 lần độ lệch chuẩn hạt giống của POD ở f = 1 (1,2–1,7 điểm).
- **Giá là báo nhầm.** Cùng ngày, mỗi trận bắt thêm kèm 3,6–6,1 báo nhầm thêm tùy lõi và chu kỳ (chu kỳ hai năm: 4,2 ở S4D tới 5,6 ở LSTM), FAR lên 75–79%. Với dung sai ±1 ngày, tỉ lệ này ở chu kỳ hai năm chỉ 1,6–2,1 và FAR 48–57%: nhiều "báo nhầm" cùng ngày thật ra là cảnh báo đến sớm hoặc muộn một ngày.
- **Khoảng cách giữa các lõi thu hẹp.** Ở f = 1, S4D kém LSTM 3,9 điểm CSI (chu kỳ hai năm, cùng ngày); ở f đã chọn còn 1,3 điểm, và cả năm lõi nằm trong 12,7–14,0%. Phần lớn chênh lệch về bắt lũ ở f = 1 đến từ mức hụt đỉnh khác nhau, nên hiệu chỉnh ngưỡng bù được một phần. Thứ hạng LSTM, GRU ≥ Mamba > Transformer, S4D về NSE (Chương 6 Mục 6.6.10) vì vậy không chuyển nguyên sang bắt lũ sau hiệu chỉnh.
- **Chọn riêng từng cấu hình không hơn một f chung.** Trên test, ở 120 trường hợp mức cùng tham số, f riêng cho CSI cao hơn f chung 37 lần, bằng 45 lần, thấp hơn 38 lần. f ổn định quanh 0,75–0,85 cho mọi lõi, nên một hệ số chung khoảng 0,80 là đủ khi vận hành; bảng giữ f riêng làm kết quả chính vì đó là quy tắc định trước.
- **Ngưỡng không gỡ được phần lệch ngày.** Ở f đã chọn, POD ±1 ngày (40,5–47,2% ở chu kỳ hai năm) vẫn cao hơn nhiều POD cùng ngày (21,4–28,3%). Đây là giới hạn của dữ liệu ngày và của dự báo một ngày, không phải của ngưỡng.

### 5.3. Giới hạn

- Ngưỡng Gumbel dựng từ quan trắc 1981–2013 (A1 Mục 10.4), có trùng kỳ validation 2010–2013 dùng để chọn f, không trùng test 2014–2017.
- f chọn theo CSI, coi bỏ sót và báo nhầm nặng như nhau. Nếu đặt nặng bỏ sót hơn (Pipeline Mục 6.2), f tối ưu sẽ nhỏ hơn; đường POD–FAR ở Hình 2 cho phép đọc điểm làm việc khác.
- Đây là hiệu chỉnh trên dự báo điểm. Mô hình không cho xác suất vượt ngưỡng, nên không đọc được độ tin cậy của từng cảnh báo. Đầu ra xác suất (CMAL) là hướng của khóa luận.
- FAR 75–79% cùng ngày chưa đủ cho cảnh báo vận hành. Kết quả là phân tích độ nhạy của luật cảnh báo, không phải hệ thống cảnh báo.
