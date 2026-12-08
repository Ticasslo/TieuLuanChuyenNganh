# Đánh giá đầy đủ bộ chỉ số hồi quy (MSE, RMSE, NRMSE_sigma, NRMSE_mean, Cosine_similarity) và ngưỡng lũ tiền kiểm định

Báo cáo này ghi lại lần tính lại trực tiếp bằng `float64` từ chuỗi dự báo lưu trữ gốc trên 451 lưu vực để bổ sung đầy đủ cả ba chỉ số không suy ra trực tiếp được từ `sse_model` và `obs_tss` ở [06_RegressionMetrics_LamaHCEExt](../06_RegressionMetrics_LamaHCEExt/06_RegressionMetrics_LamaHCEExt.md), gồm `MSE`, `NRMSE_mean` và `Cosine_similarity`, đồng thời xuất bảng ngưỡng `q98` tính thuần trên giai đoạn tiền kiểm định (`1981–2013`).

## 1. Mục tiêu và tập chỉ số

Bộ chỉ số đầy đủ được đánh giá song song trên mặt nạ chung `common_source_all` gồm 9 thước đo: bốn chỉ số thủy văn (`NSE`, `PNSE`, `KGE`, `r`) và năm chỉ số hồi quy – tương đồng vector (`MSE` tính theo $(\text{mm/ngày})^2$, `RMSE` theo `mm/ngày`, `NRMSE_sigma` = $\text{RMSE}/\sigma_{\text{obs}}$, `NRMSE_mean` = $\text{RMSE}/\mu_{\text{obs}}$ và `Cosine_similarity` = $\frac{\langle \hat{y}, y \rangle}{\|\hat{y}\|_2 \|y\|_2}$). Khi phân tích cần tách bạch hai tính chất toán học:

1. `Cosine_similarity` là chỉ số bất biến tỉ lệ thuận (scale-invariant): nó đo chính xác hướng tương đồng hình dạng chuỗi thời gian đỉnh lũ nhưng không phát hiện được sai số tỉ lệ tuyến tính dương $\hat{y} = c \cdot y$ ($c > 0, c \neq 1$), do đó bắt buộc đọc kèm `RMSE` và độ lệch cực trị (`q98_RMSE`, `q98_signed_bias`).
2. Ngược lại, `NSE` không bị chặn dưới (unbounded below, $\text{NSE} \in (-\infty, 1]$), khiến giá trị trung bình cộng qua lưu vực dễ bị kéo méo mạnh khi có một vài lưu vực đổ vỡ; vì vậy đề tài ưu tiên trung vị theo lưu vực kèm độ lệch chuẩn qua 3 seed và tỉ lệ phần trăm lưu vực có $\text{NSE} < 0$.

## 2. Triển khai và kiểm chứng ngang hàng

- Mã nguồn tính toán: [07_CosineAndRegression_LamaHCEExt.py](07_CosineAndRegression_LamaHCEExt.py).
- Mã nguồn vẽ biểu đồ xuất bản: [Tools/Source_Ablation_Figures.py](../../../Tools/Source_Ablation_Figures.py).
- Kiểm chứng tổng thể lưu tại [Tables/verification_checks.json](Tables/verification_checks.json): đã đối chiếu toàn bộ 16 bảng từ Evaluation V13 (`425` dòng theo seed và `1.413` dòng theo họ mô hình), sai lệch tuyệt đối lớn nhất giữa giá trị `NSE`, `PNSE`, `KGE`, `r` tính lại bằng `float64` với bảng gốc là $4{,}55 \times 10^{-13}$ (ngưỡng cho phép $10^{-9}$), kiểm tra đủ 451 lưu vực cho [Tables/A1_pretest_q98_thresholds.csv](Tables/A1_pretest_q98_thresholds.csv), trạng thái `all_passed = true`.

## 3. Kết quả chuỗi tiến hóa đầu vào và 5 lõi thời gian (test 2014–2017, S0)

Tổng hợp đầy đủ lưu tại [Tables/cosine_regression_family_scores.csv](Tables/cosine_regression_family_scores.csv) và [Tables/cosine_regression_seed_scores.csv](Tables/cosine_regression_seed_scores.csv) (kiểm băm tại [Tables/manifest.csv](Tables/manifest.csv)):

| Họ mô hình | NSE ↑ | Cosine similarity ↑ | NRMSE_sigma ↓ | NRMSE_mean ↓ | RMSE ↓ (mm/ngày) | MSE ↓ ($(\text{mm/ngày})^2$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Persistence_qmax` (1 seed) | 0,3500 | 0,8299 | 0,8062 | 0,8674 | 1,6868 | 2,8454 |
| `DLinear` (3 seed) | 0,3802 ± 0,0024 | 0,8314 ± 0,0021 | 0,7873 | 0,8349 | 1,5751 | 2,4809 |
| `SeqLSTM_Q` (BiasCast gốc, 1 seed) | 0,7053 | 0,9233 | 0,5429 | 0,6071 | 1,1633 | 1,3532 |
| `SeqLSTM_Q_A4` (tái lập, 3 seed) | 0,7016 ± 0,0056 | 0,9226 ± 0,0014 | 0,5462 | 0,5936 | 1,1696 | 1,3683 |
| `SeqLSTM_Q_B0` (nền 30 epoch, 3 seed) | 0,7056 ± 0,0017 | 0,9224 ± 0,0015 | 0,5426 | 0,5957 | 1,1669 | 1,3620 |
| `SeqLSTM_Q_B1a` (đổi đơn vị Q, 3 seed) | 0,7076 ± 0,0069 | 0,9231 ± 0,0006 | 0,5407 | 0,5967 | 1,1402 | 1,3003 |
| `SeqLSTM_Q_B1b` (+ qmax quá khứ, 3 seed) | 0,7183 ± 0,0086 | 0,9253 ± 0,0031 | 0,5308 | 0,5729 | 1,1355 | 1,2894 |
| `SeqLSTM_Q_B2` (masked mean 5 nguồn, 3 seed) | 0,7226 ± 0,0010 | 0,9260 ± 0,0016 | 0,5267 | 0,5757 | 1,1161 | 1,2457 |
| `SeqLSTM_Q_B3_P05S05` (che 0,05/0,05, 3 seed) | 0,7176 ± 0,0032 | 0,9269 ± 0,0010 | 0,5314 | 0,5754 | 1,1327 | 1,2830 |
| `SeqLSTM_Q_B3_P10S12` (`B*`, 3 seed) | 0,7193 ± 0,0040 | 0,9254 ± 0,0014 | 0,5298 | 0,5829 | 1,1383 | 1,2958 |
| `SF_lstm_L2_x1_lr1e-3_C2` (3 seed) | 0,7184 ± 0,0014 | 0,9260 ± 0,0023 | 0,5307 | 0,5802 | 1,1315 | 1,2805 |
| `SF_gru_L2_x1_lr1e-3_C2` (3 seed) | 0,7119 ± 0,0059 | 0,9241 ± 0,0017 | 0,5367 | 0,5862 | 1,1268 | 1,2699 |
| `SF_mamba_L2_x1_lr1e-3_C2` (3 seed) | 0,7209 ± 0,0057 | 0,9259 ± 0,0012 | 0,5283 | 0,5835 | 1,1383 | 1,2960 |
| `SF_transformer_L2_x1_lr1e-3_C2` (3 seed) | 0,7002 ± 0,0065 | 0,9212 ± 0,0015 | 0,5475 | 0,5934 | 1,1563 | 1,3370 |
| `SF_s4d_L4_x1_lr1e-3_C2` (3 seed) | 0,6931 ± 0,0056 | 0,9194 ± 0,0021 | 0,5540 | 0,6025 | 1,1840 | 1,4018 |

![Tiến trình cải tiến đầu vào trên 4 thước đo NSE, Cosine similarity, NRMSE_sigma và RMSE](Figures/Reg_01_Input_Progression_Hydro_vs_Regression.png)

*Hình 1. Tiến trình cải tiến khối dữ liệu đầu vào từ các mốc đơn giản (`Persistence_qmax`, `DLinear`) và bài cơ sở `BiasCast` gốc (`SeqLSTM_Q`) đến mô hình `B*` (`B3 P10S12`) trên cả bốn chỉ số thủy văn và hồi quy (trung vị theo lưu vực, trung bình ± độ lệch chuẩn trên 3 seed).*

## 4. Kết quả trên kịch bản vận hành (C2), nhiều hạn (H) và cửa sổ dài (D)

- **Kịch bản thiếu đầu vào vận hành (`C2_scenarios`):** Cả ba lõi hồi quy (`LSTM`, `GRU`, `Mamba` ở cỡ 1×) giữ ổn định trên `S0` (NSE từ `0,7117` đến `0,7204`, Cosine similarity `0,9240–0,9264`, RMSE `1,1316–1,1394 mm/ngày`), chỉ suy giảm mạnh khi mất lưu lượng `Q` ở `S2` (NSE còn `0,5766–0,6032`, Cosine similarity `0,8941–0,8978`, RMSE tăng lên `1,3663–1,4188 mm/ngày`) hoặc mất đồng thời cả hai nguồn (`S4`).
- **Dự báo 1–7 ngày (`H`):** Trên cấu hình thực tế dùng dự báo GEFSv12 (`Hgefs`), `LSTM` đạt NSE từ `0,6343` (Cosine `0,9073`, RMSE `1,2692 mm/ngày`) ở hạn 1 ngày xuống `0,2396` (Cosine `0,7775`, RMSE `1,8035 mm/ngày`) ở hạn 7 ngày; `Mamba Hgefs` giữ diễn biến tương đồng (`0,6475` ở hạn 1 xuống `0,2252` ở hạn 7), vượt xa mốc `Persistence_qmax` (`0,3454` xuống `-0,5100`) và chế độ chỉ dùng quá khứ `Hpast` (`0,4860` xuống `0,0878`).
- **Cửa sổ 730 ngày (`D`):** Tăng độ dài lịch sử từ 365 lên 730 ngày giữ ổn định kỹ năng hồi quy (`LSTM D` NSE `0,7162`, Cosine `0,9257`; `Mamba D` NSE `0,7180`, Cosine `0,9258`; `S4D D` nhích từ `0,6933` lên `0,6986`).

![So sánh các lõi C2, kịch bản thiếu đầu vào S0–S4 và suy giảm theo hạn H 1–7 ngày bằng chỉ số hồi quy](Figures/Reg_02_Backbone_And_Robustness_Regression.png)

*Hình 2. Đối chiếu hiệu năng theo nhóm chỉ số hồi quy chuẩn hóa: (a) 5 lõi thời gian ở S0, (b) đường cong RMSE theo 7 kịch bản vận hành S0–S4, và (c) tốc độ tăng NRMSE_sigma qua 7 hạn dự báo từ ngày 1 đến ngày 7.*

## 5. Tài liệu liên kết

- Mã tính toán: [07_CosineAndRegression_LamaHCEExt.py](07_CosineAndRegression_LamaHCEExt.py).
- Mã vẽ biểu đồ: [Tools/Source_Ablation_Figures.py](../../../Tools/Source_Ablation_Figures.py).
- Bảng dữ liệu: [Tables/cosine_regression_family_scores.csv](Tables/cosine_regression_family_scores.csv), [Tables/cosine_regression_seed_scores.csv](Tables/cosine_regression_seed_scores.csv), [Tables/A1_pretest_q98_thresholds.csv](Tables/A1_pretest_q98_thresholds.csv), [Tables/verification_checks.json](Tables/verification_checks.json), [Tables/manifest.csv](Tables/manifest.csv).
