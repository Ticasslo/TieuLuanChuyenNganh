# Thực nghiệm Backward Component Ablation (LOCO) 5 thành phần trên B*

Báo cáo này đánh giá cô lập đóng góp riêng biệt của từng trong 5 thành phần cấu thành mô hình LSTM cải tiến `B*` (`B3 P10S12`) theo thiết kế loại trừ ngược từng thành phần (**Leave-One-Component-Out — LOCO**), kiểm định đồng thời cả trên điều kiện đầy đủ dữ liệu (`S0`) lẫn 6 kịch bản thiếu dữ liệu vận hành (`S1_Q1`, `S1_Q3`, `S1_Q7`, `S2`, `S3`, `S4`).

## 1. Cấu hình đối chứng 6 biến thể

Tất cả biến thể huấn luyện mới đều dùng chung bộ dữ liệu `lamah-ce-ext`, chung hàm mất mát, chung cấu hình `SequentialForecastLSTM` (~84,8 nghìn tham số) và 3 seed `111`, `222`, `333`:

| Biến thể | Số lần chạy | Thành phần bị gỡ bỏ so với `B*` | Ý nghĩa kiểm chứng |
| --- | :---: | --- | --- |
| `full_bstar` | Checkpoint gốc + 3 seed | Đầy đủ 5 thành phần (`B3 P10S12`) | Mốc tham chiếu chuẩn |
| `no_masking` (`B2`) | Checkpoint gốc + 3 seed | Bỏ che nguồn khi huấn luyện (`P0S0`) | Đo vai trò riêng của stochastic source masking |
| `old_filter` | 3 seed (`19_LOCO_old_filter_Seed*`) | Khôi phục bộ lọc mẫu cũ (rơi từ 1.112.307 xuống 1.094.272 mẫu) | Đo độ lệch lấy mẫu khi loại cửa sổ có NaN |
| `input_replacing` | 3 seed (`19_LOCO_input_replacing_Seed*`) | Thay Per-Source Masked Mean bằng một embedding gộp có flag thiếu nguồn | Đo hiệu quả cấu trúc nhúng riêng từng nguồn |
| `no_qmax` | 3 seed (`19_LOCO_no_qmax_Seed*`) | Bỏ đặc trưng `qmax_mmd` khỏi lịch sử `Q` | Đo đóng góp riêng của thông tin đỉnh lũ quá khứ |
| `no_unit_conv` | 3 seed (`19_LOCO_no_unit_conv_Seed*`) | Giữ `qmean` theo đơn vị $\text{m}^3/\text{s}$ như bài gốc trong khi nhãn theo `mm/ngày` | Đo vai trò chuẩn hóa đơn vị dòng chảy theo diện tích |

Toàn bộ 13 mã nguồn thực thi nằm phẳng trong thư mục này (`19_LOCO_Ref_Scenarios.py` và 12 kịch bản huấn luyện `19_LOCO_<variant>_Seed*.py`), sinh từ [Tools/Component_Ablation_Build.py](../../../Tools/Component_Ablation_Build.py) kèm lớp hỗ trợ [Tools/Component_Ablation.py](../../../Tools/Component_Ablation.py).

## 2. Kiểm chứng hợp đồng dữ liệu và tính nhất quán

Kết quả kiểm chứng ở [Tables/LOCO_evaluation_checks.json](Tables/LOCO_evaluation_checks.json) và [Tables/LOCO_learning_runs.csv](Tables/LOCO_learning_runs.csv) cho thấy:

- Đủ `13/13` gói thực nghiệm hoàn thành và nạp thành công `126` hợp đồng dự báo `.npz` trên mặt nạ chung `657.347` cặp ngày–lưu vực của `451/451` lưu vực.
- Sai lệch khi phát lại `S0` bằng `0,0` (`max_s0_replay_diff = 0.0`); sai khác đối chiếu chỉ số với log gốc trên Kaggle nhỏ hơn $1{,}50 \times 10^{-7}$ (tương đối cho NSE) và $1{,}13 \times 10^{-5}$ (cho KGE); giá trị `saved_epoch` trùng khớp 100% với `true_best_epoch` trên cả `12/12` lần huấn luyện lại.

## 3. Kết quả định lượng trên S0 và trung bình cân bằng vận hành S1–S4

Bảng tổng hợp từ [Tables/LOCO_robustness_summary.csv](Tables/LOCO_robustness_summary.csv) và kiểm định Wilcoxon ghép cặp + hiệu chỉnh Holm tại [Tables/LOCO_paired_wilcoxon_holm.csv](Tables/LOCO_paired_wilcoxon_holm.csv):

| Biến thể | NSE S0 ↑ | ΔNSE S0 ghép cặp ($p_{\text{Holm}}$) | NSE S1_mean ↑ | NSE S2 ↑ (mất `Q`) | NSE S3 ↑ (trễ met) | NSE S4 ↑ (Q1+met) | NSE `S1_S4_balanced` ↑ | RMSE balanced ↓ (mm/ngày) | Cosine balanced ↑ | q98_RMSE S0 ↓ / balanced ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_bstar` (`B*`) | 0,7172 ± 0,0031 | mốc | 0,6455 | 0,5998 | 0,7156 | 0,6596 | 0,6551 ± 0,0078 | 1,2661 | 0,9098 | 6,9407 / 7,3702 |
| `no_unit_conv` | 0,7077 ± 0,0062 | -0,0077 ($1{,}16 \times 10^{-13}$) | 0,6309 | 0,6199 | 0,7097 | 0,6565 | 0,6542 ± 0,0054 | 1,2808 | 0,9094 | 7,0089 / 7,3901 |
| `no_qmax` | 0,7030 ± 0,0073 | -0,0115 ($3{,}77 \times 10^{-28}$) | 0,6368 | 0,5961 | 0,6989 | 0,6516 | 0,6458 ± 0,0066 | 1,2839 | 0,9080 | 7,1388 / 7,4150 |
| `input_replacing` | 0,7208 ± 0,0023 | +0,0030 ($3{,}97 \times 10^{-6}$) | 0,6432 | 0,5750 | 0,7203 | 0,6669 | 0,6514 ± 0,0061 | 1,2819 | 0,9106 | 6,8983 / 7,4955 |
| `old_filter` | 0,7158 ± 0,0035 | +0,0007 ($1{,}51 \times 10^{-1}$) | 0,6447 | 0,5969 | 0,7163 | 0,6538 | 0,6529 ± 0,0058 | 1,2655 | 0,9093 | 6,8753 / 7,3414 |
| `no_masking` (`B2`) | 0,7207 ± 0,0013 | +0,0052 ($1{,}66 \times 10^{-6}$) | 0,1919 | -0,0929 | 0,3542 | 0,2916 | 0,1862 ± 0,0229 | 1,9440 | 0,8133 | 6,9269 / 9,3312 |

![So sánh hiệu năng S0 và độ bền vận hành qua 6 kịch bản S1–S4 của 6 biến thể LOCO](Figures/LOCO_01_S0_vs_Operational_Robustness.png)

*Hình 1. Tác động loại trừ ngược từng thành phần trên điều kiện đầy đủ `S0` (cả chuỗi biến đổi so với `B*`) và qua 6 kịch bản thiếu dữ liệu vận hành `S1–S4`.*

## 4. Phân rã cơ chế: diện tích lưu vực, đỉnh lũ q98 và bản đồ đánh đổi

1. **Vai trò chuẩn hóa đơn vị (`no_unit_conv`):** Khi `Q` quá khứ vẫn giữ ở đơn vị $\text{m}^3/\text{s}$, chỉ số trên `S0` sụt rõ rệt trên 65,4% lưu vực ($\Delta\text{NSE} = -0{,}0077$, $p_{\text{Holm}} = 1{,}16 \times 10^{-13}$). Phân tách theo tứ phân vị diện tích ở [Tables/LOCO_area_quartile_breakdown.csv](Tables/LOCO_area_quartile_breakdown.csv) cho thấy tổn thất tập trung mạnh nhất ở nhóm lưu vực nhỏ nhất **Q1** ($3{,}97\text{–}51{,}36\text{ km}^2$: trung vị NSE tụt từ `0,6864` xuống `0,6509`, $\Delta\text{NSE} = -0{,}0170$), gấp hơn ba lần mức sụt ở **Q4** ($221{,}28\text{–}15.025{,}61\text{ km}^2$, $\Delta\text{NSE} = -0{,}0054$). Khi mất `Q` hoàn toàn ở `S2`, `no_unit_conv` đạt `0,6199` cao hơn `0,5998` của `full_bstar` bởi nó vốn ỷ lại ít hơn vào đầu vào `Q` nhiễu tỉ lệ trong lúc huấn luyện.
2. **Vai trò đặc trưng đỉnh lũ `qmax` (`no_qmax`):** Bỏ `qmax` làm giảm đồng thời hiệu năng ở mọi tứ phân vị diện tích trên `S0` ($\Delta\text{NSE} = -0{,}0115$ trên 74,5% lưu vực, $p_{\text{Holm}} = 3{,}77 \times 10^{-28}$), làm sai số cực trị `q98_RMSE` tăng từ `6,9407` lên `7,1388 mm/ngày`, đồng thời tiếp tục kém hơn `B*` ở toàn bộ trung bình vận hành (`0,6458` so với `0,6551`, $p_{\text{Holm}} = 9{,}18 \times 10^{-17}$).
3. **Vai trò che nguồn khi huấn luyện (`no_masking` vs `B*`):** Khi đủ dữ liệu (`S0`), bỏ bước che nguồn giúp `B2` nhỉnh hơn một chút (`0,7207` so với `0,7172`), nhưng khi gặp kịch bản mất nguồn thật, `no_masking` đổ vỡ toàn diện (`S1_S4_balanced = 0,1862`, `S2 = -0,0929`, `RMSE balanced = 1,9440 mm/ngày`, 100% lưu vực bị suy giảm, $p_{\text{Holm}} = 6{,}36 \times 10^{-75}$).
4. **Vai trò Per-Source Masked Mean (`input_replacing`) và lọc mẫu (`old_filter`):** `input_replacing` nhỉnh hơn `B*` 0,0030 trên `S0` nhưng dễ bị tổn thương hơn rõ rệt ngay khi mất toàn bộ kênh `Q` ở `S2` (`0,5750` so với `0,5998`, $\Delta = -0{,}0203$, 64,3% lưu vực kém đi, $p_{\text{Holm}} = 2{,}27 \times 10^{-14}$) và trên trung bình `S1_S4_balanced` (`0,6514` so với `0,6551`, $p_{\text{Holm}} = 4{,}37 \times 10^{-3}$). `old_filter` gần như tương đương về trung vị điểm số vì độ hụt mẫu chỉ ~1,6% (`18.035` mẫu), nhưng làm thay đổi tập hợp ngày học và khiến một bước giảm nhẹ trên `S4` (`0,6538` so với `0,6596`).

![Cơ chế ảnh hưởng theo diện tích lưu vực, sai số đỉnh lũ q98 và tương quan Spearman thuộc tính](Figures/LOCO_02_Mechanisms_Area_and_Q98.png)

*Hình 2. Phân tích cơ chế nội tại qua LOCO: (a) suy giảm $\Delta\text{NSE}$ ở `S0` theo tứ phân vị diện tích lưu vực của `no_unit_conv` và `no_qmax`, (b) sai số `q98_RMSE` ở `S0` và trung bình vận hành, (c) tương quan Spearman thuộc tính lưu vực trên `LOCO_attribute_spearman`.*

## 5. Tài liệu và bảng kết quả

- Mã sinh, đánh giá & đồ thị: [Tools/Component_Ablation.py](../../../Tools/Component_Ablation.py), [Tools/Component_Ablation_Build.py](../../../Tools/Component_Ablation_Build.py), [Tools/Component_Ablation_Evaluate.py](../../../Tools/Component_Ablation_Evaluate.py), [Tools/Component_Ablation_Figures.py](../../../Tools/Component_Ablation_Figures.py).
- Bảng đã kiểm chứng: [Tables/LOCO_evaluation_checks.json](Tables/LOCO_evaluation_checks.json), [Tables/LOCO_family_summary.csv](Tables/LOCO_family_summary.csv), [Tables/LOCO_seed_summary.csv](Tables/LOCO_seed_summary.csv), [Tables/LOCO_robustness_summary.csv](Tables/LOCO_robustness_summary.csv), [Tables/LOCO_robustness_family_balanced.csv](Tables/LOCO_robustness_family_balanced.csv), [Tables/LOCO_paired_wilcoxon_holm.csv](Tables/LOCO_paired_wilcoxon_holm.csv), [Tables/LOCO_area_quartile_breakdown.csv](Tables/LOCO_area_quartile_breakdown.csv), [Tables/LOCO_attribute_spearman.csv](Tables/LOCO_attribute_spearman.csv), [Tables/LOCO_learning_runs.csv](Tables/LOCO_learning_runs.csv), [Tables/LOCO_learning_curves.csv](Tables/LOCO_learning_curves.csv), [Tables/manifest.csv](Tables/manifest.csv). Bảng chi tiết từng lưu vực (`LOCO_per_basin_metrics.csv`) lưu cục bộ ngoài git.
- Phân tích mở rộng theo góc nhìn chéo 7 biến thể × 11 trạng thái mất nguồn và đường cong liều–đáp ứng: xem tiếp [20_PerSource_Stress](../20_PerSource_Stress/20_PerSource_Stress.md).
