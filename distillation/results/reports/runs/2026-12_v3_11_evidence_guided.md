# V3.11 Evidence-Guided LM Readout — tải ngày 02/12/2026

Hai version hoàn tất; ID được đối chiếu trực tiếp với `/kf/<scriptVersionId>/` trong từng output URL do Kaggle trả về. Không suy version từ slug/latest. Ngày trên tiêu đề là ngày tải, không suy thành ngày training.

Student Qwen3-1.7B, pinned SHA70d244cc; NF4, LoRA16/32/0.05, 2 GPU, LR2e-4, warmup0.03, 3 epochs, seed42. Giữ 3.320 Gold pairs/epoch, frozen1.660 Teacher GPT0611 K5-gated; decision3 / format0.25 / evidence0.5 / localization0.1, rho0.1. Giữ evaluator MISSING hiện có và Sym-TTA.

| ScriptVersionId | Gate init | Best checkpoint | Val F1 | Test F1 | Exact | App | Aro | Pal | Tas | Invalid |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 376780840 | 0.05 | epoch_2.5 | 0.6851 | 0.6808 | 0.3512 | 0.6777 | 0.7038 | 0.6275 | 0.6946 | 0 |
| 376773910 | 0.0 | epoch_2.5 | 0.6787 | 0.6733 | 0.3293 | 0.6676 | 0.7308 | 0.6723 | 0.6413 | 0 |

## Lưu trữ và audit tải về

- **sv376780840:** `distillation/results/student/student-qwen3-1.7b-v3.11-evidence-guided-g005-gpt0611-k5gated-sv376780840`. Status `complete`; 1.245 attempted updates, 1240 successful, 5 skipped; training_seconds=6905.14 (không tính thành wall time toàn session). Validation gate-off diagnostic của best model: **0.6491**, không dùng chọn lại checkpoint.
- **sv376773910:** `distillation/results/student/student-qwen3-1.7b-v3.11-evidence-guided-g000-gpt0611-k5gated-sv376773910`. Status `complete`; 1.245 attempted updates, 1240 successful, 5 skipped; training_seconds=6544.86 (không tính thành wall time toàn session). Validation gate-off diagnostic của best model: **0.3303**, không dùng chọn lại checkpoint.

Mỗi run chỉ giữ **adapter epoch2.5 + guided readout + tokenizer** (~88MiB checkpoint assets), không tải full merged base hay adapter epochs2/3. Kèm decoder và runtime đúng run để tái sử dụng readout. Cần pinned Qwen base khi load adapter; vanilla generate không thay thế guided inference. Giữ completion/config, history, metrics/predictions validation/test, bootstrap, rank events và alignment/gating/localization audit. Manifest ghi URL nguồn, ID version, bytes và SHA256.

Đã đối chiếu adapter/config/readout SHA256 với checkpoint metadata; parse JSON/JSONL; test đủ410 IDs duy nhất ở cả hai run, invalid0; best2.5 đúng argmax validation. Không chạy tests, model inference, training hoặc chỉnh source notebook.
