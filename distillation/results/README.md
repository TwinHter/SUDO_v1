# SUDO result artifacts

Tra cứu máy đọc tại [`RESULT_INDEX.json`](RESULT_INDEX.json). Mỗi Student folder có `artifact.json`; mỗi Teacher dataset có sidecar `*.artifact.json` cùng basename.

## Hồ sơ gửi AI review

[gpt-teacher-review/REVIEW_BRIEF.md](reports/stuffs/gpt-teacher-review/REVIEW_BRIEF.md) là một file tự đủ thông tin về Teacher GPT, cách Student học, kết quả đối chiếu, điểm yếu và hướng cải thiện; kèm nguyên văn prompt Phase 1/2. Chỉ cần gửi file này cho ChatGPT Web.

## File giữ trên Git và file local

- **Trên Git:** báo cáo Markdown, `metrics.json`, cấu hình, metadata nguồn tải/checkpoint và manifest đầy đủ của Run62–130. Manifest giữ số liệu validation từng epoch để kiểm tra cách chọn checkpoint tốt nhất.
- **171 manifest Student cũ:** [Danh mục](reports/runs/historical_student_manifest.json) lưu ID, đường dẫn, SHA-256, cấu hình và điểm có sẵn trong từng bản gốc. Bản đầy đủ nằm trong lịch sử Git tại commit ghi ở `source_commit`. Bản ZIP local nằm trong `results/archive/`.
- **Khôi phục** từ root repo bằng `python3 distillation/tools/restore_student_manifests.py all` hoặc thay `all` bằng một `artifact_id` trong danh mục. Script dùng ZIP local nếu có, nếu thiếu thì đọc Git và kiểm tra SHA-256 từng file. Clone nông cần lấy lịch sử chứa commit nguồn.
- **Chỉ local, đã ignore:** worker Python sinh ra, snapshot RAG/selection chi tiết, các file tokenizer/checkpoint và  toàn bộ PNG, HTML, CSV (kể cả báo cáo cuối và `validation_history.csv`); prediction JSON, mẫu prompt/target chi tiết, `train_examples.json`, thứ tự curriculum từng epoch, Teacher JSONL, dataset và checkpoint. Các file này còn phục vụ đọc báo cáo, tính lại metric, phân tích lỗi hoặc tái hiện supervision; không xoá chỉ vì bị ignore.
- **Đã dọn:** `validation_epoch_*.json` khi toàn bộ metric/loss đã khớp với `manifest.json`; metric GPU lặp lại trong manifest; prediction shards đã ghép đủ vào file chính; bản CSV trùng byte với report chính. Báo cáo cuối và metadata gốc được giữ nguyên.

Các bản JSON audit/selection/environment/enhancement rời đã được bỏ khi toàn bộ nội dung trùng với một phần trong `manifest.json`. Đọc tại `training_audit`, `fixed_pair_budget` (gồm selection và reproducibility), `enhancement_manifest` hoặc `enhancement_manifest.mix`; vị trí chính xác của từng bản đã bỏ được ghi trong lịch sử dọn file. Những bản chứa thông tin riêng vẫn được giữ. Báo cáo GPU rời trong archive chỉ được bỏ khi trùng hoàn toàn với `gpu_per_device` của báo cáo tổng; hai bản prediction trong `metric_recovery/` trùng byte với prediction Student V1 cũng đã bỏ, giữ bản chính trong Student folder.

`download_provenance.json` ghi danh sách/hash tại thời điểm tải, không phải danh mục file hiện còn. (Nhật ký dọn file cũ tháng 10/2026 đã được gỡ bỏ ngày 23/11/2026.)

## Báo cáo luồng dữ liệu cho reviewer

- [Flow tổng quan](reports/DISTILLATION_FLOW_OVERVIEW.md): đúng ba sơ đồ riêng — Teacher inference, Student train và Student val/test; kèm format/ví dụ dữ liệu và định nghĩa Rationale/Label-First.
- [Flow chi tiết mọi version](reports/DISTILLATION_FLOW_DETAILED.md): input/output, ví dụ, selection, loss, bridge, Soft KD và Hard Stage 2; đối chiếu source ngày 23/10/2026.

Hai file đọc độc lập; nội dung quan trọng nằm trong report, không yêu cầu reviewer mở dataset hoặc notebook để hiểu flow.

## Quy ước tên

```text
{role}-{model}-{version}-{type}-{teacher-source?}-{format}-{YYYY-MM-DD}-{progress}-{variant?}
```

- `role`: `teacher` hoặc `student`.
- `version`: version implementation/contract (`v1`, `v2`, `v3`, `v4`).
- `type`: `evidence`, `rationale`, `label-first`, `hard-distillation`.
- `progress`: `complete`, `partial`, `complete-strict`, `complete-priority-mix`, `complete-legacy`.
- `strict`: chỉ các record đạt validator strict.
- `priority-mix`: file train gồm high trước low theo manifest.
- `legacy`: giữ để truy vết; không dùng làm implementation mới.

## Teacher datasets chính

Ngày 30/10/2026 đã xoá 6 export recovered/expanded/priority-mix (kể cả hai export 14B V2 chứa recovery) và các sidecar liên quan. Chỉ dùng Teacher inference cho run mới; selection trong Student và merge/dedup tương thích vẫn được phép. Kết quả Student, checkpoint và provenance lịch sử giữ nguyên.

| Mục đích | Artifact |
|---|---|
| Hai lượt mới V3.1/V6.1 với Teacher 8B V4/P6 | [`teacher-qwen3-8b-v4-p6-evidence-semantic-2026-10-16-complete.jsonl`](teacher/teacher-qwen3-8b-v4-p6-evidence-semantic-2026-10-16-complete.jsonl) |
| Student V2 với Teacher 8B | [`teacher-qwen3-8b-v2-evidence-semantic-2026-09-29-complete.jsonl`](teacher/teacher-qwen3-8b-v2-evidence-semantic-2026-09-29-complete.jsonl) |
| Student V3 với Teacher 8B | [`teacher-qwen3-8b-v3-evidence-semantic-2026-09-30-complete-strict.jsonl`](teacher/teacher-qwen3-8b-v3-evidence-semantic-2026-09-30-complete-strict.jsonl) |
| Teacher 14B V3 strict, 1.313 records | [`teacher-qwen3-14b-v3-evidence-semantic-2026-09-30-complete-strict.jsonl`](teacher/teacher-qwen3-14b-v3-evidence-semantic-2026-09-30-complete-strict.jsonl) |

## Cách đọc nhanh

1. Chọn artifact có `train_ready=true` trong `RESULT_INDEX.json`.
2. Không dùng file có `progress=partial` để làm comparison cuối.
3. Với Student, dùng `best_checkpoint` trong `artifact.json`.
4. Các đường dẫn Kaggle nằm trong manifest lịch sử có thể giữ tên upload cũ; `artifact_id` là tên chuẩn trong workspace hiện tại.

## Checkpoint trên Drive

Các đợt offload, link tải và cách khôi phục được ghi tại
[Drive index](../docs/DRIVE_COLAB_INDEX.md).
Checkpoint không đưa vào Git. Chỉ xoá binary local sau khi bản sao Drive được xác minh;
metrics, predictions và metadata phục vụ phân tích vẫn giữ trong workspace.
