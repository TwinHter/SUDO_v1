# Hai run LDW3.5 — EW0.5, NoFormat, NoSwap

Đã chuẩn bị, **chưa chạy training**. Chỉ tăng `LABEL_DECISION_WEIGHT` từ3.0
lên3.5 so với NoFormat Run35/36 cùng seed; Main mặc định chưa thay đổi.

| Notebook | Seed | LDW | EW | Format weight | Đối chứng cùng seed |
|---|---:|---:|---:|---:|---|
| [Run46](Run46_V39_Sem1Tok_LDW35_NoFormatNoSwap_PW09_PWeight05_17B_s42.ipynb) | 42 | 3.5 | 0.5 | 0 | Run35 đã hoàn tất, LDW3.0 |
| [Run47](Run47_V39_Sem1Tok_LDW35_NoFormatNoSwap_PW09_PWeight05_17B_s123.ipynb) | 123 | 3.5 | 0.5 | 0 | Run36 đã hoàn tất, LDW3.0 |

Loss: `3.5 × decision_loss + 0.5 × weighted_aspect_evidence_ce`.
Tỷ lệ hệ số decision:evidence là **7:1**, không phải tỷ lệ gradient/token thực tế.

Giữ Qwen3-1.7B/pinned revision, NF4 QLoRA r16/alpha32/dropout0.05, 3epochs,
LR2e-4, T4×2 DDP batch1/accum4 mỗi GPU (effective batch8), K1660,
selection seed42, pw0.9/p_w0.5. **TrainSwap OFF / Lockstep Sym-TTA ON**.
Nhãn giữ ` First / Second / Same / Missing`, hard-active targets và evaluator
giữ nguyên. No K5/Soup/ordinal soft/SAME margin/localization/label smoothing.

NoFormat chỉ bỏ standalone format-token CE nhóm -1. Prompt/target/template,
teacher forcing, evidence-line CE và decoder chấm4 nhãn giữ nguyên;
`format_ce` vẫn được tính để log, hệ số tối ưu bằng0.

Import notebook vào Kaggle, bật **GPU T4×2 + Internet**, attach:

- [Gold: nhphuoc/data-training](https://www.kaggle.com/datasets/nhphuoc/data-training)
- [Teacher raw GPT0611](https://www.kaggle.com/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126)

Đường dẫn Gold/Teacher và OUTPUT_DIR riêng đã điền sẵn; Run All từ đầu.
Không cần checkpoint cũ/helper upload. Best chọn bằng Val Macro-Class F1,
tie-band0.001 rồi Exact/later epoch; Test sau selection, input chỉ có reviews.

Builder: [build_wave11_2_ldw35_runs.py](../../../resources/build_wave11_2_ldw35_runs.py).
Kiểm tra tĩnh: literal settings chỉ đổi LDW/output, runtime hashes khớp Run35/36,
capture8 roles, code cells và exported worker compile, outputs rỗng.
Không chạy unit tests, smoke, tokenizer/model hoặc training.
