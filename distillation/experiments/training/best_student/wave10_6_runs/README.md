# Wave10 — ba notebook còn trong kế hoạch

Đã chuẩn bị, **chưa chạy training**: Run37, Run41 và Run45. Ưu tiên Run41 + Run37 trước.
Run42–44 Gold-Only NoSwap đã bỏ theo yêu cầu; không chạy lại Gold-Only.

| Notebook | Seed | K | EW | Format weight | Mục đích / Main đối chứng |
|---|---:|---:|---:|---:|---|
| [Run37 — NoFormat](Run37_V39_Sem1Tok_NoFormatNoSwap_PW09_PWeight05_17B_s2026.ipynb) | 2026 | 1660 | 0.5 | 0 | Hoàn thiện NoFormat ba seed; so Run38 đã hoàn tất |
| [Run41 — Main NoSwap](Run41_V39_Sem1Tok_MainNoSwap_PW09_PWeight05_17B_s123.ipynb) | 123 | 1660 | 0.5 | 0.05 | Hoàn thiện Main ba seed; đối chứng Run36 |
| [Run45 — EW1.0 NoSwap](Run45_V39_Sem1Tok_EW1NoSwap_PW09_PWeight05_17B_s42.ipynb) | 42 | 1660 | 1.0 | 0.05 | Seed thứ hai sau Run39; so Main Run40 đã hoàn tất |

Run37 là cùng thí nghiệm trong Wave9: bản gom vào đây giữ nguyên mọi code cell,
settings và OUTPUT_DIR gốc. Chỉ chạy **một** bản Run37; không tính thành seed mới.
Run41/45 có OUTPUT_DIR riêng dưới `/kaggle/working/best_student_w10_r…`.

## Cấu hình giữ cố định

Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, NF4 QLoRA
r16/alpha32/dropout0.05, T4×2 DDP, 3epochs, LR2e-4, batch1/accum4 mỗi GPU
(effective batch8). Mỗi epoch3320 Gold pairs; 415 attempted updates/epoch.
**pw0.9/p_w0.5; TrainSwap OFF, Lockstep Sym-TTA ON.** LDW3, Main FTW0.05/EW0.5.
Semantic 1-token ` First / Second / Same / Missing`; selection seed42.
No K5/Soup/ordinal soft/SAME margin/localization/label smoothing.

Gold-Only pw0.9/p_w0.5 đã đủ ba seed42/123/2026 ở Run33/31/32 (TrainSwap ON).
Ba biến thể NoSwap Run42–44 vừa chuẩn bị đã hủy, không cần chạy để lấp slot.
Kết quả Gold-Only cũ giữ đúng cấu hình Swap ON; không dùng như đối chứng chỉ khác
evidence với Main NoSwap.

NoFormat chỉ bỏ standalone format CE nhóm -1. Prompt/target/template,
teacher forcing, evidence-line CE và decoder chấm4 nhãn giữ nguyên. Đây không
phải phép đo khả năng tự sinh format khi dùng free-generation.

Best checkpoint chọn bằng Val Macro-Class F1, tie-band0.001 rồi Exact/later epoch;
Test sau selection. Val/Test chỉ nhận reviews. Train mới từ base model, không
cần checkpoint cũ hoặc upload helper. Input/total limits2048/2560, không truncate;
Main lịch sử đo max1362/1533, notebook kiểm tra lengths trước training.

## Chạy trên Kaggle

Import từng notebook, bật **GPU T4×2 + Internet**, attach:

- [Gold: nhphuoc/data-training](https://www.kaggle.com/datasets/nhphuoc/data-training)
- [Teacher raw GPT0611](https://www.kaggle.com/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126)

Settings đã điền đường dẫn Gold và
`teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl`; Run All từ đầu.

## EW1.0 hiện có kết quả gì?

| Cùng seed2026, NoSwap | Val F1 | Test F1 | Test Exact |
|---|---:|---:|---:|
| Main Run38, EW0.5 | 0.6955 | 0.7052 | 0.4000 |
| Run39, EW1.0 | 0.6891 | 0.6989 | 0.3659 |
| EW1.0 − EW0.5, điểm % | -0.64 | -0.62 | -3.41 |

Một cặp seed chưa đủ kết luận qua seed. Run45 kiểm tra thêm seed42, không thay
EW0.5 của Main. Sau bộ này, nếu tất cả hoàn tất: Main và NoFormat
đủ seed42/123/2026; EW1.0 có42/2026, còn thiếu123 nếu muốn báo cáo ba seed.

Builder: [build_wave10_6_runs.py](../../../resources/build_wave10_6_runs.py).
Đã đối chiếu literal settings, capture8 roles, compile code cells/worker và kiểm
runtime hashes với Run40; Run37 executable cells khớp bản Wave9. Không chạy
unit tests, smoke, model, tokenizer hoặc training; chưa có kết quả cho hai run mới Run41/45.
