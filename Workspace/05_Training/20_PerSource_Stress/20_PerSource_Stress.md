# Thử nghiệm Stress chéo theo từng nguồn, liều lượng che nguồn và mô hình đối chứng 2 nguồn

Báo cáo này tổng hợp ba trục thực nghiệm mở rộng hoàn thiện lớp bảo vệ thực nghiệm cho phần cải tiến đầu vào: (1) ma trận thử nghiệm chéo `7 biến thể × 11 trạng thái thiếu nguồn đơn & tổ hợp`, (2) đường cong liều–đáp ứng mức che nguồn từ `B2` (0%) qua `B3 P05S05` (5%/5%) đến `B* = B3 P10S12` (10%/12%) trên toàn bộ 16 trạng thái, và (3) mô hình đối chứng huấn luyện lại chỉ gồm 2 nguồn cốt lõi (`Only E-OBS + Q`).

## 1. Cấu trúc thử nghiệm và kiểm chứng hợp đồng dữ liệu

Hệ thống thực thi gồm `11` mã nguồn độc lập lưu phẳng trong thư mục này:

- Hai kịch bản tham chiếu đa trạng thái: [20_STRESS_Ref_Bstar_B2.py](20_STRESS_Ref_Bstar_B2.py) (`full_bstar` 6 kịch bản + `no_masking` 10 kịch bản × 3 seed) và [20_STRESS_Ref_P05S05.py](20_STRESS_Ref_P05S05.py) (`b3_p05s05` 16 kịch bản × 3 seed).
- Sáu kịch bản suy diễn chéo trên các biến thể LOCO: nhóm đặc trưng dòng chảy `20_STRESS_QFeature_Seed{111,222,333}.py` (`no_qmax`, `no_unit_conv`) và nhóm kiến trúc–lọc `20_STRESS_ArchFilter_Seed{111,222,333}.py` (`input_replacing`, `old_filter`).
- Ba kịch bản huấn luyện mới 2 nguồn: `20_STRESS_Only_EOBS_Q_Seed{111,222,333}.py`.

Kiểm toán tại [Tables/STRESS_evaluation_checks.json](Tables/STRESS_evaluation_checks.json) và [Tables/manifest.csv](Tables/manifest.csv) xác nhận đủ `297` mục hợp đồng dự báo (`237` hợp đồng sinh mới + tái sử dụng không sửa đổi `60` hợp đồng từ thí nghiệm `18` và `19`) trên mặt nạ chung `657.347` cặp ngày–lưu vực của `451/451` lưu vực, `max_s0_replay_diff = 0.0`, sai khác phát lại chéo với `18_Source_Ablation` và `19_Component_Ablation` đều bằng `0,0`, trạng thái `all_passed = true`.

## 2. Kết quả ma trận chéo 7 biến thể × 11 trạng thái (Track 1)

Tổng hợp trung vị NSE trung bình qua 3 seed từ [Tables/STRESS_family_summary.csv](Tables/STRESS_family_summary.csv) và [Tables/STRESS_composite_summary.csv](Tables/STRESS_composite_summary.csv):

| Biến thể | `S0` | `drop_GLEAM` | `drop_MSWEP` | `drop_ERA5L` | `drop_EOBS` | `drop_Q` | `drop_SAT` | `drop_ALL_MET` | `drop_EOBS_Q` | `single_5src_mean` | `compound_5mode_mean` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_bstar` (`B*`) | 0,7172 | 0,7205 | 0,7189 | 0,7125 | 0,6799 | 0,5998 | 0,7081 | 0,5876 | 0,5147 | 0,6863 ± 0,0062 | 0,6350 ± 0,0038 |
| `b3_p05s05` | 0,7165 | 0,7161 | 0,7152 | 0,7097 | 0,6653 | 0,5389 | 0,6674 | 0,5411 | 0,4270 | 0,6690 ± 0,0083 | 0,5929 ± 0,0151 |
| `no_unit_conv` | 0,7077 | 0,7065 | 0,7128 | 0,7127 | 0,6708 | 0,6199 | 0,6997 | 0,5570 | 0,5307 | 0,6845 ± 0,0056 | 0,6272 ± 0,0036 |
| `no_qmax` | 0,7030 | 0,7032 | 0,7040 | 0,7009 | 0,6400 | 0,5961 | 0,6966 | 0,5556 | 0,5114 | 0,6688 ± 0,0057 | 0,6141 ± 0,0075 |
| `input_replacing` | 0,7208 | 0,7224 | 0,7207 | 0,7197 | 0,6773 | 0,5750 | 0,7159 | 0,6049 | 0,4886 | 0,6830 ± 0,0029 | 0,6352 ± 0,0030 |
| `old_filter` | 0,7158 | 0,7169 | 0,7187 | 0,7145 | 0,6733 | 0,5969 | 0,7056 | 0,6000 | 0,5147 | 0,6841 ± 0,0053 | 0,6371 ± 0,0062 |
| `no_masking` (`B2`) | 0,7207 | 0,6454 | 0,5699 | 0,5907 | 0,5480 | -0,0929 | -1,6787 | -1,5817 | -0,1694 | 0,4522 ± 0,0076 | -0,5657 ± 0,1164 |

Ba phát hiện cơ chế chính từ ma trận ([Tables/STRESS_masked_mean_vs_input_replacing.csv](Tables/STRESS_masked_mean_vs_input_replacing.csv) và [Tables/STRESS_unit_conv_mechanism.csv](Tables/STRESS_unit_conv_mechanism.csv)):

1. **Không che nguồn sụp đổ dây chuyền dưới stress tổ hợp:** `no_masking` đạt `0,7207` trên `S0` nhưng sụp xuống `-1,6787` khi mất nhóm vệ tinh/tái phân tích `drop_SAT` và `-1,5817` khi mất toàn bộ khí tượng lịch sử `drop_ALL_MET` (trung bình 5 trạng thái tổ hợp còn `-0,5657 ± 0,1164`).
2. **Biểu diễn đánh đổi chính xác giữa Masked Mean (`full_bstar`) và `input_replacing`:** Dưới trạng thái thiếu nguồn đơn (`single_5src_mean`), `full_bstar` nhỉnh hơn `input_replacing` (`0,6863` so với `0,6830`, $p_{\text{Holm}} = 6{,}0 \times 10^{-4}$), nổi bật khi mất `Q` (`0,5998` so với `0,5750`) và `drop_EOBS_Q` (`0,5147` so với `0,4886`), đồng thời ở trạng thái còn đầy đủ khí tượng hoặc mất từng phần nhỏ thì `input_replacing` giữ mức cao trên `drop_ALL_MET` (`0,6049` so với `0,5876`) nhờ còn lớp biểu diễn đồng thời cờ báo thiếu. Hai kiến trúc hợp chung tạo ranh giới đánh đổi rõ rệt tùy bài toán mất `Q` hay mất khí tượng hoàn toàn.
3. **Cơ chế bất đối xứng của chuyển đổi đơn vị `no_unit_conv`:** So sánh độ tụt từ `S0` của chính nó qua [Tables/STRESS_unit_conv_mechanism.csv](Tables/STRESS_unit_conv_mechanism.csv) xác nhận `no_unit_conv` kém hơn `B*` ở `S0` (`0,7077` so với `0,7172`), tụt sâu hơn `B*` thêm `-0,0210` ($p_{\text{Holm}} < 10^{-4}$) khi mất hết khí tượng (`drop_ALL_MET`: tụt `-0,1506` từ `S0` của chính nó so với `-0,1296` ở `B*`, chỉ còn `0,5570` so với `0,5876`) do phải bấu víu vào đầu vào `Q` chưa chuẩn hóa diện tích. Ngược lại khi mất chính nguồn `Q` sai đơn vị (`drop_Q`), độ sụt của `no_unit_conv` ít hơn `B*` (`-0,0878` so với `-0,1174`, mức `0,6199` so với `0,5998`, chênh mức sụt `+0,0296`, $p_{\text{Holm}} < 10^{-4}$).

![Ma trận stress 7 biến thể qua 10 kịch bản đơn & tổ hợp cùng cơ chế đánh đổi](Figures/STRESS_01_PerSource_and_Compound_Matrix.png)

*Hình 1. Ma trận NSE của 7 biến thể trên 10 trạng thái mất nguồn đơn/tổ hợp (trái) và đối chiếu trực tiếp hai cặp cơ chế Masked Mean vs Input Replacing và tác động bất đối xứng của chuẩn hóa đơn vị `Q`.*

## 3. Đường cong liều–đáp ứng mức che nguồn (`B2 -> P05S05 -> P10S12`)

Từ [Tables/STRESS_masking_doseresponse.csv](Tables/STRESS_masking_doseresponse.csv), tăng cường độ che nguồn trong lúc huấn luyện từ `0%` (`no_masking`) qua `5%/5%` (`b3_p05s05`) lên `10%/12%` (`full_bstar`) không gây đánh đổi trên điều kiện đủ đầu vào `S0` (`0,7207 -> 0,7165 -> 0,7172`, `P10S12` vs `P05S05` cho $p_{\text{Holm}} = 1{,}000$), nhưng tạo bước cải thiện **đơn điệu nghiêm ngặt** ở **toàn bộ 15/15 trạng thái mất nguồn**:

- Trên `S1_Q1 -> S1_Q7`: NSE tăng từ `0,6595 -> 0,6716` (`S1_Q1`), `0,6139 -> 0,6450` (`S1_Q3`), `0,5703 -> 0,6199` (`S1_Q7`, toàn bộ đều có $p_{\text{Holm}} < 10^{-4}$).
- Trên `drop_Q`: NSE tăng từ `-0,0929` (`no_masking`) lên `0,5389` (`P05S05`) và `0,5998` (`P10S12`, vượt trội ở 86,9% lưu vực, $\Delta = +0{,}0455$, $p_{\text{Holm}} < 10^{-4}$).
- Trên mất nhóm tổ hợp: `drop_SAT` tăng `0,6674 -> 0,7081` (`+0,0407`), `drop_ALL_MET` tăng `0,5411 -> 0,5876` (`+0,0465`), `drop_EOBS_Q` tăng `0,4270 -> 0,5147` (`+0,0877`, đều có $p_{\text{Holm}} < 10^{-4}$).

## 4. Mô hình đối chứng 2 nguồn (`Only E-OBS + Q`) so với 5 nguồn (`B*`)

Huấn luyện lại mới hoàn toàn 3 seed chỉ dùng hai nguồn lịch sử cốt lõi `E-OBS` và `Q` (`84.433` tham số, cùng `1.112.307` mẫu trong ~1,80 giờ/run theo [Tables/STRESS_only_eobs_q_retrain_runs.csv](Tables/STRESS_only_eobs_q_retrain_runs.csv)) và đối chiếu với `full_bstar` tại [Tables/STRESS_only_eobs_q_vs_full_bstar.csv](Tables/STRESS_only_eobs_q_vs_full_bstar.csv):

- **Khi đủ đầu vào (`S0`):** `Only E-OBS + Q` đạt NSE `0,7228 ± 0,0042` (`KGE = 0,7836`, `RMSE = 1,1257 mm/ngày`, `q98_RMSE = 6,7356 mm/ngày`), nhỉnh hơn `full_bstar` ở `S0` (`0,7172`, $p_{\text{Holm}} < 10^{-4}$) và cao hơn rõ rệt trạng thái `full_bstar` bị tắt mất 3 nguồn vệ tinh (`drop_SAT = 0,7081`, $\Delta = +0{,}0147$, 79,8% lưu vực tốt hơn, $p_{\text{Holm}} < 10^{-4}$). Điều này cho thấy khi biết trước chỉ có `E-OBS + Q`, việc huấn luyện gọn trên 2 nguồn loại bỏ được nhiễu tương tác từ 3 nguồn vệ tinh/tái phân tích.
- **Đánh đổi khi mất nguồn cốt lõi:** Mô hình 2 nguồn mất lớp đệm dự phòng khí tượng khi trạm mặt đất `E-OBS` hoặc `Q` gặp sự cố (`drop_EOBS`: `0,6525` so với `0,6799` của 5 nguồn, kém ở 65,9% lưu vực; `drop_Q`: `0,5809` so với `0,5998`, kém ở 63,0% lưu vực; và khi mất đồng thời cả `E-OBS + Q` tại `drop_EOBS_Q`, mô hình 2 nguồn sụp xuống **`0,0608 ± 0,0553`** với `RMSE = 2,2296 mm/ngày` trong khi mô hình 5 nguồn vẫn giữ được **`0,5147 ± 0,0101`**, kém ở 99,1% lưu vực, $p_{\text{Holm}} < 10^{-4}$). Vì vậy, giá trị thực sự của 3 nguồn vệ tinh/tái phân tích (`ERA5-Land`, `GLEAM`, `MSWEP`) trong mô hình `B*` nằm ở **bảo hiểm dự phòng vật lý khi `E-OBS` hoặc `Q` vắng mặt** chứ không phải ở việc đẩy đỉnh hiệu năng tại `S0`.

![Đường cong liều–đáp ứng mức che nguồn và đối chứng 2 nguồn Only E-OBS + Q vs 5 nguồn](Figures/STRESS_02_Masking_DoseResponse_and_OnlyEOBSQ.png)

*Hình 2. Đường cong liều–đáp ứng của cơ chế che nguồn `B2 -> P05S05 -> P10S12` trên các trạng thái stress (trái) và đối chiếu đánh đổi giữa mô hình 2 nguồn `Only E-OBS + Q` với mô hình 5 nguồn `B*` khi đủ đầu vào lẫn khi mất `E-OBS`, `Q` (phải).*

## 5. Tài liệu và bảng kết quả

- Mã nguồn khung & đánh giá: [Tools/PerSource_Stress.py](../../../Tools/PerSource_Stress.py), [Tools/PerSource_Stress_Build.py](../../../Tools/PerSource_Stress_Build.py), [Tools/PerSource_Stress_Evaluate.py](../../../Tools/PerSource_Stress_Evaluate.py), [Tools/PerSource_Stress_Figures.py](../../../Tools/PerSource_Stress_Figures.py).
- Bảng đã kiểm chứng: [Tables/STRESS_evaluation_checks.json](Tables/STRESS_evaluation_checks.json), [Tables/STRESS_family_summary.csv](Tables/STRESS_family_summary.csv), [Tables/STRESS_composite_summary.csv](Tables/STRESS_composite_summary.csv), [Tables/STRESS_seed_summary.csv](Tables/STRESS_seed_summary.csv), [Tables/STRESS_paired_wilcoxon_holm.csv](Tables/STRESS_paired_wilcoxon_holm.csv), [Tables/STRESS_masking_doseresponse.csv](Tables/STRESS_masking_doseresponse.csv), [Tables/STRESS_masked_mean_vs_input_replacing.csv](Tables/STRESS_masked_mean_vs_input_replacing.csv), [Tables/STRESS_unit_conv_mechanism.csv](Tables/STRESS_unit_conv_mechanism.csv), [Tables/STRESS_only_eobs_q_vs_full_bstar.csv](Tables/STRESS_only_eobs_q_vs_full_bstar.csv), [Tables/STRESS_only_eobs_q_retrain_runs.csv](Tables/STRESS_only_eobs_q_retrain_runs.csv), [Tables/STRESS_attribute_spearman.csv](Tables/STRESS_attribute_spearman.csv), [Tables/manifest.csv](Tables/manifest.csv). Bảng chi tiết từng lưu vực (`STRESS_per_basin_metrics.csv`) lưu cục bộ ngoài git.
