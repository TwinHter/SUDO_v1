# Sáu run tiếp theo — khép ba seed 1.7B trước, rồi 0.6B

Đã chuẩn bị; **chưa chạy training**. Chạy năm notebook1.7B trước. Chỉ chạy
Run49 sau khi các run đó hoàn tất và đã tổng hợp đủ ba seed42/123/2026 của
Main NoSwap, NoFormat NoSwap và LDW3.5 NoFormat NoSwap.

| Thứ tự | Notebook | Model | Seed | LDW / FTW / EW | Mục đích |
|---:|---|---|---:|---|---|
| 1 | [Run41 Main NoSwap](Run41_V39_Sem1Tok_MainNoSwap_PW09_PWeight05_17B_s123.ipynb) | 1.7B | 123 | 3 / 0.05 / 0.5 | Ghép Run40/38 s42/2026 thành ba seed Main |
| 2 | [Run37 NoFormat NoSwap](Run37_V39_Sem1Tok_NoFormatNoSwap_PW09_PWeight05_17B_s2026.ipynb) | 1.7B | 2026 | 3 / 0 / 0.5 | Ghép Run35/36 s42/123 thành ba seed NoFormat |
| 3 | [Run46 LDW3.5 NoFormat](Run46_V39_Sem1Tok_LDW35_NoFormatNoSwap_PW09_PWeight05_17B_s42.ipynb) | 1.7B | 42 | 3.5 / 0 / 0.5 | Đối chứng Run35 |
| 4 | [Run47 LDW3.5 NoFormat](Run47_V39_Sem1Tok_LDW35_NoFormatNoSwap_PW09_PWeight05_17B_s123.ipynb) | 1.7B | 123 | 3.5 / 0 / 0.5 | Đối chứng Run36 |
| 5 | [Run48 LDW3.5 NoFormat](Run48_V39_Sem1Tok_LDW35_NoFormatNoSwap_PW09_PWeight05_17B_s2026.ipynb) | 1.7B | 2026 | 3.5 / 0 / 0.5 | Seed thứ ba cho LDW3.5; đối chứng Run37 |
| 6 | [Run49 Main NoSwap 0.6B](Run49_V39_Sem1Tok_MainNoSwap_PW09_PWeight05_06B_s42.ipynb) | 0.6B | 42 | 3 / 0.05 / 0.5 | Chạy sau năm run trên; scaling cùng recipe Main Run40 |

Run37/41/46/47 là các notebook đã chuẩn bị trước đó, gom vào đây để tiện chạy;
giữ nguyên executable cells/settings/OUTPUT_DIR. Chỉ chạy một bản mỗi run,
không tính việc copy thành thí nghiệm hoặc seed mới. Run48/49 có output riêng.

## Độ phủ hiện tại và sau đợt này

| Nhóm | Đã hoàn tất | Cần trong đợt này | Sau khi hoàn tất |
|---|---|---|---|
| Main NoSwap1.7B | s42/2026, Run40/38 | Run41 s123 | 3/3 seed |
| NoFormat NoSwap1.7B | s42/123, Run35/36 | Run37 s2026 | 3/3 seed |
| LDW3.5 NoFormat NoSwap1.7B | Chưa có | Run46/47/48 | 3/3 seed |
| Gold-Only lịch sử, Swap ON | s42/123/2026, Run33/31/32 | Không chạy lại | Đã3/3 seed |
| EW1.0 NoSwap1.7B | s2026, Run39 | Tạm không mở rộng | Vẫn1 seed, không báo cáo như ablation3 seed |
| Main NoSwap0.6B | Chưa có đúng recipe này | Run49 s42, sau khi đủ1.7B | 1/3 seed; còn123/2026 cho đợt scaling sau |

EW1.0 chỉ là thăm dò, thấp hơn EW0.5 ở cặp seed2026. Run45 s42 đã chuẩn bị
nhưng tạm không nằm trong sáu slot này để ưu tiên ba seed cho LDW3.5 và bắt đầu
scaling. Không kết luận EW1 luôn kém từ một seed. Nếu đưa EW1 vào bảng ablation
ba seed sau này thì còn s42/123; không coi nhánh này đã hoàn tất.

Các biến thể pw0.5/0.7/0.9/1.0 thuộc cùng họ **Proposed method (V3.9)** trong
báo cáo; không chạy thêm ba seed cho từng pw. Các điều kiện Swap, format, EW,
LDW và model vẫn ghi rõ để đối chiếu; nhiều runs cùng seed không tạo thêm seed
độc lập. Xem [báo cáo tổng hợp](../../../../results/reports/SUMMARY_EXPERIMENT_RESULTS.md).

## Cấu hình và cách chạy

Cả sáu: pw0.9/p_w0.5, TrainSwap OFF / Lockstep Sym-TTA ON, nhãn semantic
1-token ` First / Second / Same / Missing`, K1660/selection seed42, NF4 QLoRA
r16/alpha32/dropout0.05, T4×2 DDP batch1/accum4 mỗi GPU (effective batch8),
LR2e-4, 3epochs, No K5/Soup/ordinal soft/SAME margin/localization/label smoothing.
NoFormat chỉ bỏ standalone format CE nhóm -1; giữ prompt/target, teacher forcing,
evidence-line CE và constrained4-label decoder.

Run49 dùng Qwen3-0.6B revision
[`c1899de289a04d12100db370d81485cdf75e47ca`](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json),
khác model/revision so với Main Run40 nhưng giữ nguyên train/loss/inference.
3epochs để đối chiếu cùng recipe1.7B, không trộn với các0.6B5epochs/Swap ON/coded
labels lịch sử. Cấu hình0.6B cố định LDW3/FTW0.05/EW0.5; không tự đổi theo Test
hoặc theo kết quả LDW3.5 sắp chạy. Token contract/lengths được kiểm trước training;
input/total limits2048/2560, không truncate. Chưa chạy model/tokenizer để đo
chiều dài hay xác nhận hiệu năng0.6B với recipe này.

Import từng notebook vào Kaggle, bật **GPU T4×2 + Internet**, attach:

- [Gold: nhphuoc/data-training](https://www.kaggle.com/datasets/nhphuoc/data-training)
- [Teacher raw GPT0611](https://www.kaggle.com/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126)

Đường dẫn đã điền; Run All từ đầu, không cần checkpoint/helper upload. Best chọn
bằng Val Macro-Class F1, tie-band0.001 rồi Exact/later epoch; sau đó Test. Inference
chỉ nhận reviews. Đây là sáu notebook để bạn chạy, chưa launch Kaggle jobs.

Builder: [build_wave12_next_6_runs.py](../../../resources/build_wave12_next_6_runs.py).
Kiểm tra tĩnh code cells/exported workers, capture8 roles, literal settings,
runtime hashes và outputs rỗng. Không chạy unit tests, smoke, model hoặc training.
