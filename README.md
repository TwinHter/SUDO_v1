# SUDO

Phương pháp đang chốt: **V3.9 Best Student Label-First** cho so sánh hai reviews theo
appearance/aroma/palate/taste. Target semantic First/Second/Same/Missing,
pw0.9/p_w0.5, TrainSwap OFF, Lockstep Sym-TTA ON.

## Bắt đầu

| Nhu cầu | Tài liệu |
|---|---|
| Chuyển context cho AI agent khác | [Bộ bàn giao agent_handoff](agent_handoff/README.md) |
| Prompt tiếp quản để copy | [Prompt tiếp quản](agent_handoff/README.md#prompt-copy) |
| Notebook Main/GoldOnly | [Best Student](distillation/experiments/training/best_student/README_ABLATIONS.md) |
| Sáu run đang chuẩn bị | [Wave9 Run35–40](distillation/experiments/training/best_student/wave9_6_ablation_runs/README.md) |
| Kết quả và leaderboard | [Summary](distillation/results/reports/SUMMARY_EXPERIMENT_RESULTS.md) |
| Checkpoint và cách khôi phục | [Drive index](distillation/docs/DRIVE_COLAB_INDEX.md) |
| Source, builders và nhánh distillation khác | [Experiments](distillation/experiments/README.md) |
| Paper 1 · WUP-QA | [Bản thảo và tài liệu phản biện](research/manuscripts/paper1_wup_qa/) · [Notebook Kaggle](research/manuscripts/paper1_wup_qa/kaggle_runs/) |
| Paper 2 · Distillation | [Bản tiếng Anh](research/manuscripts/paper2_distillation/overleaf_draft.tex) · [Bản tiếng Việt](research/manuscripts/paper2_distillation/overleaf_draft_vi/main.tex) · [Kế hoạch chỉnh sửa](research/manuscripts/paper2_distillation/DISTILLATION_PAPER_ENHANCEMENT_PLAN.md) |

## Source và artifact

`distillation/experiments/resources/` chứa module và builders dùng chung;
`distillation/experiments/training/best_student/` chứa notebook Main và các wave.
Gold data và Teacher corpus lấy từ datasets Kaggle ghi trong settings; preprocessing
code/documentation còn ở `data/`. Không đưa checkpoint/datasets/credentials vào Git.
Metrics và báo cáo nằm trong `distillation/results/`; predictions và dump chi tiết
được giữ local. Quy tắc repo ở [AGENTS.md](AGENTS.md), workflow ở `.agents/`.
Không chạy tests tự động; chỉ chạy khi người dùng yêu cầu rõ ràng.

## Các hướng đã nghỉ

Aspect-wise, WUP/WordNet, baseline ngoài distillation và RAG đã chuyển thành
**local-only/ignored**, giữ bản trên máy nhưng bỏ tracking. Baseline V3.1 New trong
Best Student và kết quả lịch sử vẫn giữ trên Git.
[Danh mục và cách khôi phục từ commit lịch sử](distillation/results/reports/runs/2026-12-12_retired_implementations_manifest.json).
Các guide/report cũ mô tả nghiên cứu trước đây, không tự trở thành TODO mới.
