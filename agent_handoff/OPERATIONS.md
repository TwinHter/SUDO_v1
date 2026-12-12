# Tệp, dữ liệu và vận hành

Mọi đường dẫn code dưới đây tương đối với root repo SUDO. Đừng sao chép đường dẫn
`/Users/...` từ một máy sang máy khác. URL Drive cần quyền riêng của chủ sở hữu.

## Source đang dùng

- `distillation/experiments/training/best_student/SUDO_V3_9_BestStudent_Full_Kaggle.ipynb`
- `distillation/experiments/training/best_student/SUDO_V3_9_Sem1Tok_GoldOnly_Colab_s2026.ipynb`
- `distillation/experiments/training/best_student/wave9_6_ablation_runs/`
- `distillation/experiments/resources/build_best_student.py`
- `distillation/experiments/resources/build_wave9_6_ablation_runs.py`
- `distillation/experiments/resources/student_label_first_clean.py`
- `distillation/experiments/resources/rationale_localization.py`

Main builder vẫn cần parent V3.8, source spans và các helpers dùng chung. Không
ignore cả student_v3 hoặc xoá rationale_localization chỉ vì chứa code nhánh cũ.
Wave9 builder lấy parent Run34 trong wave8 và helper build_wave6; giữ các bản này.
Không rebuild toàn bộ wave lịch sử để “đồng bộ” recipe hiện tại.

## Kaggle inputs và compute

GPU T4×2 + Internet; attach:

- `https://www.kaggle.com/datasets/nhphuoc/data-training`
- `https://www.kaggle.com/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126`

Paths đã điền trong settings:

```text
/kaggle/input/datasets/nhphuoc/data-training
/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl
```

Dùng raw GPT0611 cho recipe mới, không đổi sang bản k5gated. GoldOnly có thể vẫn
mount/hash/parse Teacher trong bước prep nhưng không có evidence targets K0/EW0.
Không cần upload helpers hoặc checkpoint cũ để train mới. OUTPUT_DIR phải khác khi
đổi config/contract; không dùng lại cache/job identity của recipe khác.

## Nhận kết quả Kaggle

Thực hiện theo `skills/sudo-kaggle-results/SKILL.md`: stage tạm, xác nhận owner/slug,
model/seed/data/label/loss/source hashes, checkpoint-selection và status. Curate best
epoch theo Val, giữ metrics/provenance/predictions; cập nhật báo cáo hai tầng.
Run thành công thêm Tier1+Tier2; failed/partial chỉ ghi Tier2. Download-only không
phải quyền sửa code/rebuild notebook. Chỉ dọn staging sau khi bản curate được xác minh.

Dùng công cụ/API có sẵn trên host nhận. Không cần script cục bộ từ thư mục Gemini
riêng của người gửi. Nếu thiếu quyền private Kaggle/Drive, yêu cầu chủ sở hữu cấp
quyền; không tìm token/credentials trong filesystem để chuyển cho agent khác.

## Checkpoint trên Drive

Folder có sẵn: https://drive.google.com/drive/folders/1zPLoBKnc2Ds17c_07_uBq3puOiX3-mvu

Gói Run13–34 (22 checkpoint,242 files):
https://drive.google.com/file/d/1QdNYGAOOlJ1F77yHu-9fjNRv3Ws6ZbSN/view

Checksum và receipt theo file:
`distillation/results/reports/runs/2026-12-12_checkpoint_offload.json`.
Các đợt cũ: `distillation/docs/DRIVE_COLAB_INDEX.md`.

Khôi phục đã được người dùng yêu cầu/cấp quyền, từ root repo:

```bash
tar -xzf sudo_student_ckpts_2026-12-12_v39_wave3_wave8.tar.gz
```

Đối chiếu SHA-256 gói trước khi extract; giữ relative paths. Không tạo folder Drive
mới cho từng run nếu folder archive hiện tại đáp ứng nhu cầu. Upload/xoá local cần
quyền theo nhiệm vụ; chỉ prune sau khi bản remote được xác minh.

## Quyền và kiểm tra

Không unit tests/test scripts khi chưa có yêu cầu rõ ràng. Parse JSON, đọc AST,
compile in-memory và rà links/settings là kiểm tra tĩnh, không phải training smoke
hoặc bằng chứng GPU pass. Không tự cài model, dùng GPU, launch jobs, commit/push
hoặc gửi tin cho người khác chỉ từ một ví dụ trong gói handoff.
Commit/push/download/upload permissions cần xác định ở phiên nhận; không kế thừa
quyền từ chat đã kết thúc. Gói này không chứa token, raw transcript hoặc dữ liệu train.
