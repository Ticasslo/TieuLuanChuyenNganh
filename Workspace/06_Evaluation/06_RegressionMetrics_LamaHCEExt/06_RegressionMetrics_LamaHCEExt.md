# Đánh giá bổ sung nhóm chỉ số hồi quy (MSE, RMSE, NRMSE_sigma)

Báo cáo này tổng hợp kết quả tính bổ sung các chỉ số hồi quy phụ thuộc thang đo (`RMSE`) và chuẩn hóa theo độ phân tán quan trắc (`NRMSE_sigma`) trên toàn bộ kết quả kiểm tra và kịch bản đã chốt của [Evaluation Version 13](../01_Evaluation_LamaHCEExt/01_Evaluation_LamaHCEExt.md), bảo đảm nhất quán đơn vị `mm/ngày` cho bài toán dự báo lưu lượng đỉnh ngày tới (`qmax`) trên 451 lưu vực.

## 1. Mục tiêu và phạm vi

- Tính bổ sung `RMSE` (`mm/ngày`) và `NRMSE_sigma` (tỉ số giữa `RMSE` và độ lệch chuẩn quần thể quan trắc $\sigma_{\text{obs}}$ trên đúng các ngày hợp lệ của từng lưu vực) từ hai tổng bình phương đã có sẵn là `sse_model` và `obs_tss` mà không huấn luyện lại mô hình.
- Tách riêng từng tổ hợp nguồn (`source_table`, `period`, `scenario`, `lead`, `scope`, `family`, `metric`), tuyệt đối không gộp chéo giữa `native`, `common_source_all` và `paired_source` hay giữa các hạn dự báo.
- Đối với trường hợp đầy đủ cả `MSE`, `NRMSE_mean` và `Cosine_similarity` cùng các biểu đồ tổng hợp, xem tiếp bước kế cận tại [07_CosineAndRegression_LamaHCEExt](../07_CosineAndRegression_LamaHCEExt/07_CosineAndRegression_LamaHCEExt.md).

## 2. Nguồn dữ liệu và kiểm chứng toán học

- Mã nguồn thực thi: [06_RegressionMetrics_LamaHCEExt.py](06_RegressionMetrics_LamaHCEExt.py).
- Giao thức và cấu hình kiểm toán lưu tại [Tables/protocol.json](Tables/protocol.json), [Tables/input_audit.csv](Tables/input_audit.csv) và [Tables/metric_checks.csv](Tables/metric_checks.csv).
- Kiểm chứng SHA-256 khớp toàn bộ 16 bảng CSV nguồn từ Evaluation V13 (`Evaluation_metrics.csv`, `D/Evaluation_D_metrics.csv`, 7 bảng `H` từ hạn 1 đến 7 ngày và 7 bảng `C2_scenarios` từ `S0` đến `S4`).
- Mọi bản kiểm tra đơn vị công thức trong `metric_checks.csv` (mẫu hoàn hảo, sai số hằng số, chuỗi quan trắc hằng số `NaN`, cặp thiếu, đầu vào âm hoặc `NaN`, tổng hợp trung vị theo lưu vực rồi trung bình và độ lệch chuẩn mẫu theo 3 seed) đều đạt 100%; sai số tối đa của đồng nhất thức đại số $\text{NRMSE}_\sigma^2 = 1 - \text{NSE}$ trên toàn bộ 16 bảng đạt tối đa $8{,}53 \times 10^{-14}$.

## 3. Kết quả chuẩn hóa trên phạm vi chung `common_source_all`

Tổng hợp đầy đủ 2.355 dòng theo họ mô hình lưu tại [Tables/regression_family_scores.csv](Tables/regression_family_scores.csv) và 6.375 dòng theo từng seed tại [Tables/regression_seed_scores.csv](Tables/regression_seed_scores.csv) (bảng danh mục băm kiểm toàn bộ tại [Tables/manifest.csv](Tables/manifest.csv)). Trên phạm vi `common_source_all` (451 lưu vực, giai đoạn test 2014–2017):

| Họ mô hình | NSE ↑ | NRMSE_sigma ↓ | RMSE ↓ (mm/ngày) |
| --- | ---: | ---: | ---: |
| `Persistence_qmax` (1 seed) | 0,3500 | 0,8062 | 1,6868 |
| `DLinear` (3 seed) | 0,3802 ± 0,0024 | 0,7873 ± 0,0015 | 1,5751 ± 0,0070 |
| `SeqLSTM_Q` (BiasCast gốc, 1 seed) | 0,7053 | 0,5429 | 1,1633 |
| `SeqLSTM_Q_A4` (tái lập, 3 seed) | 0,7016 ± 0,0056 | 0,5462 ± 0,0052 | 1,1696 ± 0,0228 |
| `SeqLSTM_Q_B0` (nền 30 epoch, 3 seed) | 0,7056 ± 0,0017 | 0,5426 ± 0,0016 | 1,1669 ± 0,0215 |
| `SeqLSTM_Q_B1a` (đổi đơn vị Q, 3 seed) | 0,7076 ± 0,0069 | 0,5407 ± 0,0064 | 1,1402 ± 0,0185 |
| `SeqLSTM_Q_B1b` (thêm qmax quá khứ, 3 seed) | 0,7183 ± 0,0086 | 0,5308 ± 0,0081 | 1,1355 ± 0,0125 |
| `SeqLSTM_Q_B2` (masked mean 5 nguồn, 3 seed) | 0,7226 ± 0,0010 | 0,5267 ± 0,0009 | 1,1161 ± 0,0055 |
| `SeqLSTM_Q_B3_P05S05` (che 0,05/0,05, 3 seed) | 0,7176 ± 0,0032 | 0,5314 ± 0,0030 | 1,1327 ± 0,0047 |
| `SeqLSTM_Q_B3_P10S12` (`B*`, 3 seed) | 0,7193 ± 0,0040 | 0,5298 ± 0,0038 | 1,1383 ± 0,0076 |
| `SF_lstm_L2_x1_lr1e-3_C2` (3 seed) | 0,7184 ± 0,0014 | 0,5307 ± 0,0013 | 1,1315 ± 0,0125 |
| `SF_mamba_L2_x1_lr1e-3_C2` (3 seed) | 0,7209 ± 0,0057 | 0,5283 ± 0,0054 | 1,1383 ± 0,0164 |

## 4. Nhận xét

1. `NRMSE_sigma` phản ánh đúng đồng nhất thức $\text{NRMSE}_\sigma = \sqrt{1 - \text{NSE}}$ trên từng lưu vực, giữ nguyên thứ tự xếp hạng từ các mốc cơ sở (`Persistence_qmax`, `DLinear`) qua chuỗi cải tiến `B0 → B1a → B1b → B2 → B3 (P10S12)` và các lõi chuỗi thời gian `C2`.
2. Trên mặt bằng 451 lưu vực có phương sai lưu lượng đỉnh khác nhau nhiều bậc, trung vị `RMSE` theo lưu vực của các mô hình thuộc khối cải tiến đầu vào và các lõi `C2` tập trung quanh `1,1161–1,1383 mm/ngày`, giảm đáng kể so với `1,6868 mm/ngày` của `Persistence_qmax` và `1,5751 mm/ngày` của `DLinear`.

## 5. Tài liệu liên kết

- Mã tính toán: [06_RegressionMetrics_LamaHCEExt.py](06_RegressionMetrics_LamaHCEExt.py).
- Bảng tổng hợp: [Tables/regression_family_scores.csv](Tables/regression_family_scores.csv), [Tables/regression_seed_scores.csv](Tables/regression_seed_scores.csv), [Tables/input_audit.csv](Tables/input_audit.csv), [Tables/metric_checks.csv](Tables/metric_checks.csv), [Tables/protocol.json](Tables/protocol.json), [Tables/manifest.csv](Tables/manifest.csv).
- Bước tính đầy đủ `MSE`, `NRMSE_mean`, `Cosine_similarity` và biểu đồ: [07_CosineAndRegression_LamaHCEExt](../07_CosineAndRegression_LamaHCEExt/07_CosineAndRegression_LamaHCEExt.md).
