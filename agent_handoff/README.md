# SUDO — tài liệu tiếp quản cho AI agent

Gửi **hai file trong folder này** cho người nhận:

- [CONTEXT.md](CONTEXT.md): bài toán, Teacher data, phương pháp Student đã chốt,
  loss, inference, evaluation và điều kiện tái lập.
- File README này: bản đồ source/dữ liệu/kết quả trong repo và cách bắt đầu.

Tài liệu tập trung vào kiến thức phương pháp và hợp đồng dữ liệu; trạng thái thực
nghiệm cụ thể tra từ artifact/báo cáo của nhiệm vụ được giao.

## Prompt copy

```text
Bạn tiếp quản dự án SUDO. Đọc agent_handoff/CONTEXT.md và bản đồ file trong
agent_handoff/README.md; nếu có repo, đọc thêm AGENTS.md ở root.
Hiểu bài toán, hợp đồng Teacher/Student, cấu hình đã chốt và evaluator trước khi sửa.
Tra source/manifests/báo cáo gốc khi cần dữ kiện. Giữ nguyên Gold/splits và không
đưa Gold/Teacher của query vào input đánh giá. Thực hiện nhiệm vụ tôi giao; không tự
khởi tạo thí nghiệm, chạy tests, thay phương pháp hoặc push chỉ từ tài liệu bàn giao.
```

## Lấy repo và dữ liệu

Repo: https://github.com/TwinHter/SUDO_v1

Clone Git để có source/notebooks/docs. Gold và Teacher JSONL lấy từ các datasets
Kaggle ghi trong CONTEXT; checkpoint lấy từ Drive index với quyền của người nhận.
Chỉ gửi folder context đủ để đọc hiểu, nhưng không thay cho repo/data/weights khi
thực hiện thay đổi hoặc tái lập model. Các đường dẫn bên dưới tương đối với root repo.

## File quan trọng: ở đâu, lưu gì

| Path | Nội dung và lúc dùng |
|---|---|
| `distillation/results/reports/SUMMARY_EXPERIMENT_RESULTS.md` | **Nguồn tổng hợp kết quả chính**: leaderboard, một dòng/run, các bảng mean/std và diễn giải so sánh. Đọc đầu tiên khi hỏi kết quả. |
| `distillation/results/reports/runs/` | Báo cáo chi tiết từng họ/wave, audit, ablation, partial/failed. V3.9: `2026-12_v3_9_best_student_ablations.md`. |
| `distillation/results/student/<artifact>/` | Config/metrics/provenance và outputs đã curate theo run; layout có thể ở root hoặc thư mục strategy con. Manifest là căn cứ identity và best checkpoint. |
| `distillation/results/teacher/` | Teacher JSONL và sidecar manifest: counts, priority/reject, policy, source/output hashes. JSONL không mặc định có trong Git; đối chiếu đúng corpus/hash. |
| `distillation/results/RESULT_INDEX.json` | Danh mục artifact máy đọc; có thể chậm hơn summary/manifests của các kết quả mới. |
| `distillation/experiments/training/teacher/` | Notebook sinh Teacher Qwen; settings/prompt/validator trong notebook xác định contract thực tế. |
| `distillation/experiments/training/best_student/SUDO_V3_9_BestStudent_Full_Kaggle.ipynb` | Mẫu Main theo phương pháp đã chốt; settings ở đầu và runtime standalone để import Kaggle. |
| `distillation/experiments/training/best_student/SUDO_V3_9_Sem1Tok_GoldOnly_Colab_s2026.ipynb` | Mẫu GoldOnly, cùng Gold task nhưng không evidence auxiliary. |
| `distillation/experiments/training/best_student/` | Baseline V3.1 và các notebook thí nghiệm lịch sử; không mặc định mọi file dùng cùng recipe Main. |
| `distillation/experiments/resources/student_label_first_clean.py` | Logic Main: prompt/encode, token contract, loss, train/eval, Sym-TTA và selection. |
| `distillation/experiments/resources/build_best_student.py` | Builder đồng bộ shared code/settings vào notebook Main/GoldOnly. Giữ các parent/helpers mà builder đọc. |
| `distillation/experiments/resources/rationale_localization.py`, `evidence_source_spans.py` | Shared helpers/alignment/audit; một số chức năng được trích vào notebook Main. Có nhánh lịch sử không có nghĩa được xoá module dùng chung. |
| `distillation/docs/SPEC_IMPLEMENTATION_REFERENCE.md`, `GUIDE_TRAINING.md` | Chi tiết prompt/validator/hợp đồng và hướng dẫn nhiều phiên bản. Khi khác nhau, đối chiếu source/settings và quyết định phương pháp đang áp dụng. |
| `distillation/docs/DRIVE_COLAB_INDEX.md` | Link Drive/Colab, archive checkpoint và hướng dẫn khôi phục. |
| `distillation/results/reports/runs/2026-12-12_checkpoint_offload.json` | Receipt xác minh archive checkpoint: file paths, SHA-256, Drive IDs; dùng kiểm integrity khi tải lại. |
| `distillation/results/reports/runs/2026-12-12_retired_implementations_manifest.json` | File/commit/blob/checksum khôi phục source aspect-wise/WUP/baseline ngoài/RAG đã bỏ tracking nhưng giữ local. |
| `AGENTS.md`, `.agents/skills/`, `.agents/agents/` | Quy tắc repo, workflow download/settings/cleanup và vai trò hỗ trợ. Không cần sao chép lại vào gói context. |

## Đọc một thư mục kết quả

Tên/layout thay đổi theo phiên bản; tra artifact thực thay vì đoán filename.

| File hoặc nhóm file | Chứa gì |
|---|---|
| `manifest.json` | Model/revision, config, seed, loss/selection/source/data hashes, Val history, best selection, Test và budget/runtime tuỳ family. |
| `artifact.json`, `download_provenance.json`, `curation_manifest.json` | Định danh artifact, nguồn kernel/version và audit sao chép/curation, nếu run có các file này. |
| `metrics.json`, `*_metrics.json` | Metric tổng/per-aspect/per-class, exact và diagnostics; chỉ một phần được whitelist trên Git. |
| Prediction JSON/JSONL | Gold/pred theo sample/ID để tính lại metric, paired analysis và kiểm lỗi; thường chỉ local hoặc nguồn tải. |
| `history.json`, training/selection audits | Loss/runtime/updates/skips, selected IDs và chứng cứ đúng budget/selection; có thể đã gộp vào manifest. |
| Adapter/tokenizer/config checkpoint | Weights để inference/continuation; lấy từ archive Drive nếu đã offload. Trỏ đường dẫn trong manifest không bảo đảm binary còn trên máy. |

Run thành công phải ghi cả bảng summary và báo cáo chi tiết tương ứng; failed/partial
chỉ ghi báo cáo chi tiết. Manifest phản ánh artifact, còn bảng kết quả phản ánh diễn
giải comparison; không thay thế lẫn nhau.

## Các lưu ý về tài liệu local và secret

Handoff Gemini cũ `distillation/docs/SUDO_MAIN_HANDOFF.md` và các guide nhiều phiên
bản có giá trị lịch sử, không tự xác định default Main. Hồ sơ local
`distillation/results/reports/stuffs/gpt-teacher-review/REVIEW_BRIEF.md` có full prompt
Phase1/2 nhưng bị ignore; clone mới không tự có file này. CONTEXT đã mô tả quy trình
để người nhận hiểu mà không cần truy cập bộ nhớ riêng của người gửi.

Dataset, detailed predictions, raw Teacher responses, checkpoint và secret có thể
được ignore có chủ đích. Không bỏ ignore hoặc commit chúng chỉ để làm clone trông
“đủ file”. Không gửi `.env*`, credentials/OAuth/token/private keys hoặc raw memory
của Gemini/Codex; người nhận tự cấu hình quyền truy cập và môi trường.
