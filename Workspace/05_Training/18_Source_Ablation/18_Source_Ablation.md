# Thực nghiệm Ablation 5 nguồn dữ liệu đầu vào trên B*

Báo cáo này trình bày toàn bộ thiết kế và kết quả đánh giá vai trò độc lập của 5 nguồn dữ liệu lịch sử đầu vào (`Q`, `MSWEP`, `E-OBS`, `GLEAM`, `ERA5-Land`) đối với mô hình LSTM cải tiến `B*` (`B3 P10S12`), tách bạch rõ tác động suy diễn khi mô hình đã huấn luyện bị mất nguồn đột xuất (`Inference-Only`) và giá trị thông tin không thể thay thế sau khi mạng được phép huấn luyện lại (`Retrain`) qua đủ 3 seed (`111`, `222`, `333`).

## 1. Mục tiêu và thiết kế thực nghiệm

1. **Inference-Only (chỉ suy diễn với che nguồn theo mask):** Sử dụng nguyên 3 checkpoint `B*` (`B3 P10S12`) đã huấn luyện đủ 5 nguồn và tắt toàn bộ chuỗi lịch sử của đúng một nguồn trong suốt kỳ kiểm tra `2014–2017` thông qua `nan_step_mask` ở mức 100%, phản ánh tình huống nguồn đo bị sự cố khi vận hành thời gian thực. Thực thi tại [18_ABL_InferenceOnly.py](18_ABL_InferenceOnly.py).
2. **Retrain-Without-Source (huấn luyện lại bỏ hoàn toàn 1 nguồn):** Giữ nguyên toàn bộ kiến trúc `B*` (hyperparameter, lịch che nguồn, hạt giống, số lượng mẫu huấn luyện gốc trước khi che) và bỏ một nguồn khỏi đầu vào suốt quá trình huấn luyện–kiểm định–kiểm tra trên cả 3 seed `111`, `222`, `333` (15 cấu hình). Mã nguồn từng cấu hình nằm phẳng trong thư mục này (`18_ABL_without_*_Seed*.py`), cùng bộ tạo cấu hình tại [Tools/Source_Ablation_Build.py](../../../Tools/Source_Ablation_Build.py), lớp phụ trợ ở [Tools/Source_Ablation.py](../../../Tools/Source_Ablation.py) và bộ đánh giá thống nhất ở [Tools/Source_Ablation_Evaluate.py](../../../Tools/Source_Ablation_Evaluate.py).

## 2. Kiểm chứng toàn vẹn và hợp đồng dữ liệu

Kết quả kiểm tra lưu tại [Tables/Ablation_evaluation_checks.json](Tables/Ablation_evaluation_checks.json) và [Tables/Ablation_learning_runs.csv](Tables/Ablation_learning_runs.csv):

- Toàn bộ `15/15` cấu hình Retrain (`5 nguồn × 3 seed`) và `15/15` cặp suy diễn Inference-Only cùng `3/3` bản phát lại `full_replay` tải về đầy đủ; tập hợp điểm thời gian hợp lệ chung gồm `657.347` cặp ngày–lưu vực trên đủ `451/451` lưu vực.
- Sai khác cực đại khi phát lại `full_replay` so với kết quả test gốc của `B*` bằng `0,0` (`replay_max_abs_diff = 0.0`).
- Sai khác cực đại giữa chỉ số `NSE`/`KGE` tính lại theo `float64` trên phạm vi native với log gốc từ PyTorch nhỏ hơn $4{,}13 \times 10^{-7}$ (`NSE`) và $1{,}34 \times 10^{-5}$ (`KGE`), khẳng định toàn bộ đường dẫn mặt nạ và đánh giá khớp hoàn toàn.

## 3. Kết quả tổng hợp: Inference-Only đối chiếu Retrain (3 seed)

Bảng dưới tổng hợp trung bình ± độ lệch chuẩn theo 3 seed của trung vị 451 lưu vực từ [Tables/Ablation_family_summary.csv](Tables/Ablation_family_summary.csv) và kiểm định ghép cặp Wilcoxon + hiệu chỉnh Holm từ [Tables/Ablation_paired_wilcoxon_holm.csv](Tables/Ablation_paired_wilcoxon_holm.csv), so với mốc đầy đủ 5 nguồn `full_replay` (`NSE = 0,7172 ± 0,0031`, `RMSE = 1,1457 ± 0,0122 mm/ngày`, `NRMSE_sigma = 0,5318 ± 0,0029`, `Cosine = 0,9254 ± 0,0014`, `q98_RMSE = 6,9407 ± 0,0144 mm/ngày`):

| Chế độ | Nguồn bị loại bỏ | NSE ↑ | ΔNSE ghép cặp ($p_{\text{Holm}}$) | % lưu vực suy giảm NSE | RMSE ↓ (mm/ngày) | Cosine ↓↑ | q98_RMSE ↓ (mm/ngày) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Retrain | Bỏ `Q` (`qmean, qmax`) | 0,6315 ± 0,0048 | -0,0761 ($1{,}49 \times 10^{-69}$) | 94,46% | 1,3257 ± 0,0043 | 0,9022 ± 0,0020 | 7,5199 ± 0,1086 |
| Retrain | Bỏ `E-OBS` | 0,6802 ± 0,0052 | -0,0241 ($2{,}35 \times 10^{-50}$) | 82,26% | 1,1911 ± 0,0125 | 0,9161 ± 0,0014 | 7,1827 ± 0,0810 |
| Retrain | Bỏ `GLEAM` | 0,7163 ± 0,0004 | +0,0011 ($4{,}35 \times 10^{-1}$) | 45,68% | 1,1316 ± 0,0089 | 0,9258 ± 0,0014 | 6,8551 ± 0,0750 |
| Retrain | Bỏ `ERA5-Land` | 0,7184 ± 0,0054 | +0,0016 ($1{,}26 \times 10^{-2}$) | 45,45% | 1,1319 ± 0,0138 | 0,9259 ± 0,0013 | 6,9274 ± 0,0770 |
| Retrain | Bỏ `MSWEP` | 0,7228 ± 0,0076 | +0,0025 ($5{,}01 \times 10^{-7}$) | 39,47% | 1,1320 ± 0,0110 | 0,9270 ± 0,0010 | 7,0062 ± 0,1500 |
| Inference-Only | Bỏ `Q` (`qmean, qmax`) | 0,5998 ± 0,0133 | -0,1081 ($8{,}70 \times 10^{-74}$) | 97,12% | 1,3792 ± 0,0221 | 0,8972 ± 0,0017 | 7,7633 ± 0,1908 |
| Inference-Only | Bỏ `E-OBS` | 0,6799 ± 0,0080 | -0,0317 ($8{,}99 \times 10^{-58}$) | 86,47% | 1,2025 ± 0,0203 | 0,9151 ± 0,0015 | 7,3136 ± 0,0962 |
| Inference-Only | Bỏ `ERA5-Land` | 0,7125 ± 0,0051 | +0,0010 ($2{,}60 \times 10^{-1}$) | 46,78% | 1,1337 ± 0,0101 | 0,9242 ± 0,0018 | 6,8242 ± 0,0834 |
| Inference-Only | Bỏ `MSWEP` | 0,7189 ± 0,0061 | +0,0027 ($1{,}39 \times 10^{-9}$) | 34,81% | 1,1402 ± 0,0067 | 0,9250 ± 0,0012 | 6,8266 ± 0,0679 |
| Inference-Only | Bỏ `GLEAM` | 0,7205 ± 0,0041 | +0,0020 ($1{,}03 \times 10^{-5}$) | 41,46% | 1,1383 ± 0,0003 | 0,9258 ± 0,0012 | 6,9269 ± 0,0417 |

![Đối chiếu tác động bỏ từng nguồn giữa hai chế độ Retrain và Inference-Only](Figures/ABL_01_Retrain_vs_Inference.png)

*Hình 1. Độ suy giảm (hoặc cải thiện) trung bình trên 3 seed khi loại bỏ từng nguồn dữ liệu theo hai chế độ Retrain và Inference-Only trên bốn chỉ số NSE, RMSE, NRMSE_sigma và Cosine similarity.*

![Phân bố thay đổi NSE theo lưu vực và sai số đỉnh lũ q98 khi bỏ từng nguồn](Figures/ABL_02_Basin_And_Q98.png)

*Hình 2. Phân bố $\Delta\text{NSE}$ trên 451 lưu vực (Retrain) và so sánh sai số RMSE, độ lệch có dấu của nhóm đỉnh lũ vượt ngưỡng tiền kiểm định `q98`.*

## 4. Phân tích cơ chế thủy văn và đường cong học tập

- **Hệ phân tầng 5 nguồn:** Hai nguồn giữ thông tin không thể thay thế bằng các nguồn còn lại là **lưu lượng quan trắc quá khứ `Q`** (mất `Q` làm NSE tụt xuống `0,6315` khi retrain và `0,5998` khi tắt lúc suy diễn, 94,5–97,1% lưu vực suy giảm) và **khí tượng trạm mặt đất `E-OBS`** (NSE tụt xuống `0,6802` / `0,6799`, 82,3–86,5% lưu vực suy giảm). Ngược lại, trong cấu hình sẵn 5 nguồn đã có sẵn `E-OBS` + dự báo `ECMWF HRES`, ba nguồn vệ tinh/tái phân tích còn lại (`ERA5-Land`, `GLEAM`, `MSWEP`) mang tính **dư thừa chéo (cross-source redundancy)**: bỏ riêng lẻ từng nguồn hầu như giữ nguyên hoặc cải thiện nhẹ NSE trung vị trên mặt bằng 451 lưu vực.
- **Tương quan Spearman theo thuộc tính lưu vực** (từ [Tables/Ablation_hydrological_spearman.csv](Tables/Ablation_hydrological_spearman.csv)): mức thiệt hại do thiếu `E-OBS` gắn chặt với độ cao (`elev_mean`: $\rho = +0{,}495$ khi retrain và $+0{,}518$ khi inference-only, $p_{\text{Holm}} \le 3{,}2 \times 10^{-28}$), bốc thoát hơi tiềm năng (`et0_mean`: $\rho = -0{,}416$ / $-0{,}493$), tỉ lệ tuyết (`frac_snow`: $\rho = +0{,}363$ / $+0{,}395$) và độ khô hạn (`arid_1`): lưu vực thấp–ấm–khô phụ thuộc mạnh vào `E-OBS`, trong khi lưu vực núi cao có nguồn vệ tinh/tái phân tích giữ tín hiệu tuyết tốt hơn. Với `GLEAM`, chênh lệch khi suy diễn tương quan âm với lượng mưa trung bình `p_mean` ($\rho = -0{,}337$, $p_{\text{Holm}} = 2{,}4 \times 10^{-12}$) và dương với chỉ số khô hạn `arid_1` ($\rho = +0{,}314$).
- **Đường cong học tập và đối chứng đơn lẻ:** Tổng hợp quá trình huấn luyện 15 run tại [Tables/Ablation_learning_summary.csv](Tables/Ablation_learning_summary.csv) và [Tables/Ablation_learning_curves.csv](Tables/Ablation_learning_curves.csv) cho thấy mỗi run hoàn thành ổn định trong ~2,14–2,23 giờ trên GPU T4; toàn bộ `15/15` run đều khớp `saved_epoch == true_best_epoch`.

![Liên hệ Spearman giữa chênh lệch NSE và các đặc trưng vật lý lưu vực](Figures/ABL_03_Hydro_Mechanisms.png)

*Hình 3. Tương quan hạng Spearman (kèm hiệu chỉnh Holm) giữa $\Delta\text{NSE}$ khi loại bỏ từng nguồn và 12 đặc trưng thủy văn–địa hình của 451 lưu vực.*

![Đường cong học tập validation và test của 15 cấu hình Retrain theo 3 seed](Figures/ABL_04_Learning_Curves.png)

*Hình 4. Diễn biến `val NSE` theo epoch và phân bố điểm `test NSE` tối ưu của 5 nhóm Retrain qua 3 seed (`111`, `222`, `333`).*

![Chẩn đoán định tính ban đầu khi bỏ ERA5-Land ở seed 111](Figures/ABL_05_Seed111_ERA5L_Diagnostic.png)

*Hình 5. Chẩn đoán phân bố $\Delta\text{NSE}$ ban đầu trên seed 111 khi bỏ `ERA5-Land` theo lượng mưa trung bình `p_mean` và chỉ số khô hạn `arid_1`.*

## 5. Tài liệu và bảng kết quả

- Mã suy diễn: [18_ABL_InferenceOnly.py](18_ABL_InferenceOnly.py); mã tạo & xử lý dữ liệu: [Tools/Source_Ablation.py](../../../Tools/Source_Ablation.py), [Tools/Source_Ablation_Build.py](../../../Tools/Source_Ablation_Build.py), [Tools/Source_Ablation_Evaluate.py](../../../Tools/Source_Ablation_Evaluate.py), [Tools/Source_Ablation_Figures.py](../../../Tools/Source_Ablation_Figures.py).
- Bảng đã kiểm chứng: [Tables/Ablation_evaluation_checks.json](Tables/Ablation_evaluation_checks.json), [Tables/Ablation_family_summary.csv](Tables/Ablation_family_summary.csv), [Tables/Ablation_seed_summary.csv](Tables/Ablation_seed_summary.csv), [Tables/Ablation_paired_wilcoxon_holm.csv](Tables/Ablation_paired_wilcoxon_holm.csv), [Tables/Ablation_hydrological_spearman.csv](Tables/Ablation_hydrological_spearman.csv), [Tables/Ablation_learning_summary.csv](Tables/Ablation_learning_summary.csv), [Tables/Ablation_learning_runs.csv](Tables/Ablation_learning_runs.csv), [Tables/Ablation_learning_curves.csv](Tables/Ablation_learning_curves.csv), [Tables/A1_pretest_q98_thresholds.csv](Tables/A1_pretest_q98_thresholds.csv), [Tables/manifest.csv](Tables/manifest.csv). Bảng chi tiết từng lưu vực (`Ablation_per_basin.csv`) được lưu cục bộ không đưa vào cây kiểm soát phiên bản do kích thước lớn.
- Mở rộng phân tách vai trò từng cải tiến kỹ thuật và ma trận mất nguồn chéo: xem [19_Component_Ablation](../19_Component_Ablation/19_Component_Ablation.md) và [20_PerSource_Stress](../20_PerSource_Stress/20_PerSource_Stress.md).
