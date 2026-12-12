# SUDO — bàn giao nhanh cho AI agent

Chỉ cần gửi **hai file trong folder này**. Snapshot ngày **12/12/2026**.
Đọc [CONTEXT.md](CONTEXT.md) để biết quyết định, sinh Teacher, kết quả và việc tiếp theo.
Khi cần sửa code, người nhận cần có repo SUDO và quyền truy cập datasets tương ứng.

## Prompt copy

```text
Bạn tiếp quản dự án SUDO. Đọc agent_handoff/CONTEXT.md và bảng đường dẫn trong
agent_handoff/README.md; nếu có repo, đọc thêm AGENTS.md ở root.
Giữ cấu hình đã chốt, phân biệt kết quả đã chạy và notebook mới chuẩn bị.
Chỉ mở file liên quan đến nhiệm vụ; không tự chạy training/tests hay đổi phương pháp.
Sau khi đọc, tóm tắt ngắn trạng thái và chờ tôi giao việc.
```

## File quan trọng: ở đâu, chứa gì

Mọi path dưới đây tương đối với root repo; một số artifact chỉ có local/Kaggle/Drive.

| Path | Lưu gì / dùng khi nào |
|---|---|
| `distillation/results/reports/SUMMARY_EXPERIMENT_RESULTS.md` | **File tổng hợp kết quả chính**: leaderboard, bảng từng run, mean/std. Đọc đầu tiên khi hỏi kết quả. |
| `distillation/results/reports/runs/` | Audit chi tiết theo wave/họ, ablation và failed/partial. V3.9: `2026-12_v3_9_best_student_ablations.md`. |
| `distillation/results/student/<run>/` | `manifest.json`: config, hashes, lịch sử Val, best checkpoint và Test; metrics/predictions phục vụ tính lại. Checkpoint nặng đã offload, không mặc định còn local. |
| `distillation/results/teacher/` | Teacher JSONL và sidecar manifest: số lượng, priority/reject, policy và checksum. JSONL chỉ local/nguồn tải; không tự thay alias local vào Main. |
| `distillation/results/RESULT_INDEX.json` | Danh mục artifact máy đọc, có thể chậm hơn các run mới; đối chiếu summary/manifests. |
| `distillation/experiments/training/teacher/` | Notebook sinh Teacher Qwen Legacy/V2/V3/V4. Đây là inference tạo supervision. |
| `distillation/experiments/training/best_student/` | Mẫu Main/GoldOnly, baseline V3.1 và notebook các wave. `wave9_6_ablation_runs/` là sáu run35–40 đang chuẩn bị. |
| `distillation/experiments/resources/` | Source training/eval và builders. Main: `student_label_first_clean.py`, `build_best_student.py`; Wave9: `build_wave9_6_ablation_runs.py`. |
| `distillation/docs/TODO_NEXT_RUNS.md` | Hàng đợi run, thiếu seed/đối chứng nào và trạng thái hoàn tất. |
| `distillation/docs/SPEC_IMPLEMENTATION_REFERENCE.md`, `GUIDE_TRAINING.md` | Hợp đồng/prompt/validator và hướng dẫn nhiều phiên bản; các mục cũ không phải default Main. |
| `distillation/docs/DRIVE_COLAB_INDEX.md` | Link Drive/Colab, các archive checkpoint và cách khôi phục. Receipt có hash: `distillation/results/reports/runs/2026-12-12_checkpoint_offload.json`. |
| `.agents/skills/`, `.agents/agents/`, `AGENTS.md` | Workflow download/settings/cleanup, vai trò agent và quy tắc repo. Không cần copy lại vào gói này. |
| `distillation/results/reports/runs/2026-12-12_retired_implementations_manifest.json` | Danh mục/checksum/commit khôi phục aspect-wise/WUP/baseline cũ/RAG đã ignore; bản local vẫn giữ. |

Handoff Gemini cũ ở `distillation/docs/SUDO_MAIN_HANDOFF.md` là lịch sử tới01/12;
ưu tiên context hiện tại và lời người dùng mới hơn. Không cần chuyển raw transcript,
cache, secret hoặc thư mục bộ nhớ riêng của Gemini/Codex để tiếp quản.
