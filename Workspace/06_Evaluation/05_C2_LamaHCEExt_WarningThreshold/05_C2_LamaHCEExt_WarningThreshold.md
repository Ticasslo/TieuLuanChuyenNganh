# Ngưỡng cảnh báo lũ trên dự báo C2

Tệp mã: `05_C2_LamaHCEExt_WarningThreshold.py` (chạy trên máy, CPU, không huấn luyện). Kết quả: `Tables/`, `Figures/Warning_POD_FAR_test.png`, `manifest.csv` (sha256 mọi tệp output).

## 1. Mục đích

Ở kết quả chính của bộ đánh giá (Chương 6 Mục 6.9.5), năm lõi C2 chỉ bắt được 9,5–15,4% số trận lũ chu kỳ hai năm khi bắt buộc cùng ngày khởi phát, và nới dung sai ±1 ngày làm POD gần gấp đôi. Nghĩa là nhiều trận bị bỏ sót vì dự báo lên chậm một ngày hoặc thấp hơn đỉnh thật (%BiasFHV trung vị âm, Mục 6.8.1). Góp ý GVHD (họp 27/9/2026, `Document/02_Meetings/Meeting_2026-09-27.md`) đặt ưu tiên **báo động nhầm hơn bỏ sót lũ** (`02_Pipeline.md` Mục 6.2).

Phân tích này hỏi: không huấn luyện lại, chỉ đổi **luật phát cảnh báo** trên chính dự báo C2, thì đổi được bao nhiêu báo nhầm lấy bao nhiêu trận bắt thêm.

## 2. Luật cảnh báo

- Ngưỡng lũ của mỗi lưu vực giữ nguyên như bộ đánh giá: ngưỡng Gumbel L-moments chu kỳ lặp lại T = 1,5; 2; 5; 10 năm, mẫu `half_calendar_primary`, quan trắc 01/01/1981–31/12/2013 (`Workspace/02_Exploration/01_A1_LamaHCEExt_Explore/01_A1_LamaHCEExt_Explore.md` Mục 10.4). Một trận lũ quan trắc vẫn là đoạn quan trắc vượt ngưỡng này.
- Chỉ phía dự báo đổi: phát cảnh báo khi dự báo vượt **f × ngưỡng**, với hệ số f từ 0,50 tới 1,00, bước 0,05. f = 1 là cách chấm của bộ đánh giá.
- Ví dụ: lưu vực 243 (257,7 km²) có ngưỡng hai năm 11,79 mm/ngày, tức khoảng 35,2 m³/s (Q = q × diện tích / 86,4). Với f = 0,80, cảnh báo phát khi dự báo vượt 9,43 mm/ngày (khoảng 28,1 m³/s). Ngày quan trắc vượt 11,79 mm/ngày vẫn là ngày lũ thật.
- Trích sự kiện, gộp cụm USWRC, bỏ sự kiện không thấy đầu hoặc cuối và ghép một–một dùng nguyên văn các hàm `exceedance_runs`, `uswrc`, `match_events` của `Workspace/06_Evaluation/01_Evaluation_LamaHCEExt/01_Evaluation_LamaHCEExt.py` (mã đọc hàm theo tên bằng `ast`, không chép tay). Bảng chính ghép cùng ngày khởi phát (dung sai 0), bảng phụ ±1 ngày, như Mục 6.9.1 của Chương 6.
- Số trận cộng dồn trên 451 lưu vực rồi mới tính POD = h/(h+m), FAR = f/(h+f), CSI = h/(h+m+f), với h là số trận bắt được, m là bỏ sót, f là báo nhầm.

## 3. Mô hình và kiểm đầu vào

Mỗi lõi một run C2, đúng run trang demo dùng (gói `Website_Bundle`, D3/D4): LSTM `L2_x1_lr1e-3` hạt giống 333, GRU `L2_x1_lr1e-3` 111, Transformer `L2_x1_lr1e-3` 222, S4D `L4_x1_lr1e-3` 222, Mamba `L4_x3_lr1e-3` 222.

- sha256 của `best_model.pt` trong gói khớp `Workspace/05_Training/13_C2_LamaHCEExt_Compare/Tables/C2_handoff.csv` ở cả năm run (`Tables/Warning_run_check.csv`).
- Kỳ test 2014–2017 dùng chuỗi dự báo hạn 1 của gói demo, đã kiểm lệch 0 mm/ngày so với NPZ C2 ở D1 (`Workspace/07_Demo/01_D1_LamaHCEExt_Inference/01_D1_LamaHCEExt_Inference.md`). NSE trung vị test tính lại từ chuỗi này trùng bảng bàn giao C2 ở cả năm run.
- Kỳ validation 2010–2013 không có trong NPZ bàn giao, nên được dự báo lại trên CPU bằng `Workspace/07_Demo/DemoRuntime/forecast.py` (cùng hàm dự báo của demo) cho **LSTM và GRU**, hai lõi có NSE validation cao nhất C2. NSE trung vị validation chạy lại lệch số của notebook huấn luyện 5,9 × 10⁻⁸ (LSTM 0,768126) và 5,0 × 10⁻⁸ (GRU 0,770726). Hai lõi mất 67,7 phút cho 451 lưu vực (CPU 4 luồng). Transformer, S4D và Mamba không chạy lại validation: trên CPU một lưu vực mất khoảng 57 giây (Transformer) tới 130 giây (Mamba qua `mambapy`), năm lõi cộng lại khoảng 27 giờ.

## 4. Chọn hệ số f trên validation

Một luật chung cho mọi lõi: với mỗi chu kỳ T và mỗi dung sai, chọn f có CSI cao nhất khi cộng số trận của LSTM và GRU trên validation; nếu bằng nhau thì lấy f lớn hơn (ít báo nhầm hơn). CSI được chọn vì phạt cả bỏ sót lẫn báo nhầm, nên không cho phép hạ ngưỡng vô hạn. Test không tham gia vào bước chọn.

CSI gộp LSTM + GRU trên validation, ghép cùng ngày (`Tables/Warning_validation_sweep.csv`):

| f | T = 1,5 năm | T = 2 năm | T = 5 năm | T = 10 năm |
|---:|---:|---:|---:|---:|
| 0,50 | 0,108 | 0,102 | 0,075 | 0,064 |
| 0,60 | 0,141 | 0,136 | 0,104 | 0,112 |
| 0,70 | 0,166 | 0,168 | 0,138 | 0,158 |
| 0,75 | 0,177 | 0,174 | 0,147 | 0,168 |
| 0,80 | 0,189 | **0,175** | 0,152 | 0,173 |
| 0,85 | **0,190** | 0,173 | **0,153** | **0,179** |
| 0,90 | 0,189 | 0,171 | 0,141 | 0,169 |
| 0,95 | 0,181 | 0,164 | 0,135 | 0,150 |
| 1,00 | 0,170 | 0,155 | 0,116 | 0,141 |

Luật chọn được (`Tables/Warning_rule.csv`): **f = 0,85** ở T = 1,5; 5; 10 năm và **f = 0,80** ở T = 2 năm khi ghép cùng ngày; f = 0,85 ở cả bốn chu kỳ khi ghép ±1 ngày. CSI đạt đỉnh trong khoảng 0,80–0,85 và các giá trị lân cận chênh nhau dưới 0,003, nên luật không nhạy với bước lưới.

## 5. Kết quả trên test 2014–2017

Ghép cùng ngày khởi phát, f = 1 so với f đã chọn (`Tables/Warning_selected_test.csv`, số trận ở `Tables/Warning_test_sweep.csv`). Mỗi run có mặt nạ ngày hữu hạn riêng nên số trận quan trắc ở T = 2 năm là 1.073, khác 1.066 của giao chung nhiều run ở Mục 6.9.5.

| Lõi | T (năm) | f | Bắt được | Báo nhầm | POD (%) | FAR (%) | CSI (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| LSTM | 1,5 | 1,00 → 0,85 | 324 → 483 | 641 → 1.170 | 17,4 → 25,9 | 66,4 → 70,8 | 12,9 → 15,9 |
| GRU | 1,5 | 1,00 → 0,85 | 344 → 516 | 729 → 1.329 | 18,4 → 27,6 | 67,9 → 72,0 | 13,3 → 16,1 |
| Transformer | 1,5 | 1,00 → 0,85 | 293 → 461 | 688 → 1.290 | 15,7 → 24,7 | 70,1 → 73,7 | 11,5 → 14,6 |
| S4D | 1,5 | 1,00 → 0,85 | 213 → 346 | 460 → 912 | 11,4 → 18,5 | 68,4 → 72,5 | 9,2 → 12,5 |
| Mamba | 1,5 | 1,00 → 0,85 | 304 → 488 | 742 → 1.313 | 16,3 → 26,1 | 70,9 → 72,9 | 11,7 → 15,3 |
| LSTM | 2 | 1,00 → 0,80 | 182 → 265 | 326 → 788 | 17,0 → 24,7 | 64,2 → 74,8 | 13,0 → 14,2 |
| GRU | 2 | 1,00 → 0,80 | 170 → 282 | 338 → 888 | 15,8 → 26,3 | 66,5 → 75,9 | 12,0 → 14,4 |
| Transformer | 2 | 1,00 → 0,80 | 153 → 263 | 311 → 815 | 14,3 → 24,5 | 67,0 → 75,6 | 11,1 → 13,9 |
| S4D | 2 | 1,00 → 0,80 | 97 → 184 | 203 → 538 | 9,0 → 17,1 | 67,7 → 74,5 | 7,6 → 11,4 |
| Mamba | 2 | 1,00 → 0,80 | 157 → 249 | 341 → 890 | 14,6 → 23,2 | 68,5 → 78,1 | 11,1 → 12,7 |
| LSTM | 5 | 1,00 → 0,85 | 38 → 67 | 101 → 210 | 11,0 → 19,4 | 72,7 → 75,8 | 8,5 → 12,1 |
| GRU | 5 | 1,00 → 0,85 | 38 → 55 | 105 → 221 | 11,0 → 15,9 | 73,4 → 80,1 | 8,4 → 9,7 |
| Transformer | 5 | 1,00 → 0,85 | 34 → 61 | 83 → 173 | 9,9 → 17,7 | 70,9 → 73,9 | 7,9 → 11,8 |
| S4D | 5 | 1,00 → 0,85 | 21 → 38 | 48 → 107 | 6,1 → 11,0 | 69,6 → 73,8 | 5,3 → 8,4 |
| Mamba | 5 | 1,00 → 0,85 | 27 → 60 | 101 → 210 | 7,8 → 17,4 | 78,9 → 77,8 | 6,1 → 10,8 |
| LSTM | 10 | 1,00 → 0,85 | 17 → 26 | 57 → 112 | 9,6 → 14,6 | 77,0 → 81,2 | 7,2 → 9,0 |
| GRU | 10 | 1,00 → 0,85 | 13 → 21 | 58 → 116 | 7,3 → 11,8 | 81,7 → 84,7 | 5,5 → 7,1 |
| Transformer | 10 | 1,00 → 0,85 | 8 → 21 | 38 → 90 | 4,5 → 11,8 | 82,6 → 81,1 | 3,7 → 7,8 |
| S4D | 10 | 1,00 → 0,85 | 6 → 11 | 18 → 52 | 3,4 → 6,2 | 75,0 → 82,5 | 3,1 → 4,8 |
| Mamba | 10 | 1,00 → 0,85 | 6 → 16 | 45 → 107 | 3,4 → 9,0 | 88,2 → 87,0 | 2,7 → 5,6 |

Ghép ±1 ngày, f = 1 → 0,85, T = 2 năm: POD LSTM 30,4 → 41,8%, GRU 29,7 → 42,3%, Transformer 26,7 → 40,4%, S4D 18,4 → 29,6%, Mamba 31,4 → 46,5%; FAR tăng 8–14 điểm phần trăm (35,8 → 47,8% ở LSTM); CSI tăng ở cả năm lõi (LSTM 26,0 → 30,3%).

![Đường POD–FAR theo hệ số cảnh báo trên test](Figures/Warning_POD_FAR_test.png)

*Hình. Mỗi đường là một lõi C2 khi hệ số f chạy từ 0,50 (phải trên: báo nhiều, bắt nhiều, nhầm nhiều) tới 1,00 (vòng tròn rỗng: cách chấm của bộ đánh giá); ngôi sao là f chọn trên validation bằng LSTM + GRU. Bốn ô (a)–(d) là bốn chu kỳ lặp lại 1,5; 2; 5; 10 năm, ghép cùng ngày khởi phát. Ở mọi lõi và mọi chu kỳ, ngôi sao nằm cao hơn vòng tròn (POD tăng) và lệch phải (FAR tăng); ở T = 10 năm đường gấp khúc vì chỉ có 178 trận quan trắc.*

## 6. Đọc kết quả

- **Hạ ngưỡng báo khoảng 15–20% làm tăng số trận bắt được ở mọi lõi và mọi chu kỳ**, đồng thời tăng CSI ở cả 40 tổ hợp (5 lõi × 4 chu kỳ × 2 dung sai) trên test, dù f được chọn trên kỳ khác và chỉ bằng hai lõi. Ở T = 2 năm, ghép cùng ngày, POD tăng 7,7–10,5 điểm phần trăm (LSTM 17,0 → 24,7%).
- **Giá phải trả là báo nhầm**: ở T = 2 năm mỗi trận bắt thêm kèm khoảng 4–6 lần báo nhầm thêm (LSTM bắt thêm 83 trận, báo nhầm thêm 462). FAR lên khoảng 75–78%, tức khoảng ba phần tư cảnh báo không trùng ngày khởi phát một trận lũ thật. Theo thứ tự ưu tiên của đề tài (bỏ sót tệ hơn báo nhầm), đây là đánh đổi chấp nhận được cho một lớp cảnh báo sớm, nhưng chưa đủ để dùng làm cảnh báo vận hành.
- Hệ số tối ưu dưới 1 là cùng chiều với việc mô hình hụt đỉnh (%BiasFHV trung vị âm ở mọi lõi C2, Chương 6 Mục 6.8.1): dự báo thường thấp hơn đỉnh thật nên một ngưỡng báo thấp hơn bù một phần sai lệch này.
- Thứ hạng các lõi gần như không đổi so với f = 1: ở T = 1,5 và 2 năm GRU và LSTM bắt nhiều trận nhất, S4D luôn bắt ít nhất; Mamba hưởng lợi nhiều ở ±1 ngày (POD cao nhất 46,5%) nhưng FAR ghép cùng ngày cao nhất.
- **Phần lệch ngày khởi phát không giải quyết được bằng ngưỡng**: kể cả ở f đã chọn, POD ±1 ngày (41,8% với LSTM, T = 2 năm) vẫn cao hơn nhiều POD cùng ngày (24,7%). Với dữ liệu ngày, mô hình chỉ thấy qmax đến ngày t − 1 và dự báo thời tiết ngày t; trận lũ khởi phát ngay trong ngày t mà mưa ngày t bị dự báo thời tiết đánh giá thấp thì chỉ hiện ra trong dự báo của ngày sau, khi qmax ngày t đã vào đầu vào. Persistence là trường hợp cực đoan của hiện tượng này (POD cùng ngày 0, POD ±1 ngày gần 100%, Chương 6 Mục 6.9.3). Đây là giới hạn thông tin của độ phân giải ngày, là lý do hướng dữ liệu giờ ở khóa luận (Chương 8 Mục 8.4).

## 7. Giới hạn

- f được chọn trên validation của **LSTM và GRU**, rồi áp cho cả năm lõi. Với Transformer, S4D và Mamba, luật là chuyển giao chứ không tối ưu riêng; CSI test của ba lõi này vẫn tăng ở cả 8 tổ hợp chu kỳ × dung sai.
- Ngưỡng Gumbel dựng từ quan trắc 1981–2013, có trùng kỳ validation 2010–2013 (không trùng test). Trùng này giống nhau ở f = 1 và ở f đã chọn nên không làm lệch phép so trên test.
- Mỗi lõi một run (một hạt giống), không có độ lệch chuẩn hạt giống; Mục 6.9.5 cho thấy độ lệch chuẩn POD giữa ba hạt giống ở f = 1, T = 2 năm là 1,4 (LSTM), 1,7 (GRU) và 1,9 điểm phần trăm (Mamba L4 x3), nhỏ hơn mức tăng 7,7–10,5 điểm ở đây.
- Luật cảnh báo là xác định trên dự báo điểm hạn 1 ngày; không có xác suất vượt ngưỡng (cần đầu ra xác suất như CMAL, Klotz và cs., HESS 2022) và chưa áp cho bước H (hạn 2–7).

## 8. Tệp

| Tệp | Nội dung |
|---|---|
| `Tables/Warning_run_check.csv` | Năm run: epoch, NSE val/test của C2, sha256 khớp, NSE validation chạy lại trên CPU (LSTM, GRU), NSE test tính lại từ gói demo |
| `Tables/Warning_validation_sweep.csv` | Validation, LSTM và GRU: số trận, POD, FAR, CSI theo T × f × dung sai |
| `Tables/Warning_rule.csv` | f chọn cho mỗi T × dung sai và CSI gộp validation |
| `Tables/Warning_test_sweep.csv` | Test, năm lõi: số trận, POD, FAR, CSI theo T × f × dung sai |
| `Tables/Warning_selected_test.csv` | Test, năm lõi: POD, FAR, CSI ở f = 1 và f đã chọn |
| `Figures/Warning_POD_FAR_test.png` | Đường POD–FAR theo f trên test |
