# SUDO — bộ bàn giao cho AI agent

Snapshot ngày **12/12/2026**. Phạm vi đang chốt: **V3.9 Best Student, semantic labels,
TrainSwap OFF**. Đây là context chọn lọc theo source/manifest/quyết định đã ghi lại.

## Cách đưa cho người khác

1. Chia sẻ repo SUDO cùng toàn bộ thư mục `agent_handoff/`.
2. Dán nội dung [START_PROMPT.md](START_PROMPT.md) vào agent của họ.
3. Nếu chỉ chuyển folder này, agent vẫn đọc được quyết định, công thức, kết quả,
   kế hoạch và thao tác khôi phục; cần clone repo để sửa code hoặc chạy notebook.
4. Notebook training trên Kaggle cần hai datasets trong [OPERATIONS.md](OPERATIONS.md).
   Checkpoint đã ở Drive riêng; chủ sở hữu cấp quyền khi người nhận thực sự cần.

## Thứ tự đọc

| File | Nội dung |
|---|---|
| [START_PROMPT.md](START_PROMPT.md) | Prompt tiếp quản có thể copy nguyên khối |
| [AGENT_RULES.md](AGENT_RULES.md) | Quy tắc repo, quyền và testing policy |
| [BRAIN.md](BRAIN.md) | Quyết định đã chốt, lý do và điều không được suy diễn |
| [CONTEXT.md](CONTEXT.md) | Trạng thái hiện tại, Wave9 và việc tiếp theo |
| [IMPLEMENTATION.md](IMPLEMENTATION.md) | Prompt, targets, loss, Sym-TTA và metric |
| [EXPERIMENTS.md](EXPERIMENTS.md) | Kết quả đã có và giới hạn so sánh |
| [OPERATIONS.md](OPERATIONS.md) | Dataset, builders, nguồn báo cáo, Drive và vận hành |
| [RETIRED_IMPLEMENTATIONS.md](RETIRED_IMPLEMENTATIONS.md) | Nhánh chỉ giữ local và cách khôi phục từ Git |
| [state.json](state.json) | Settings thực, hashes và kết quả trích từ manifests |
| [RETIRED_FILES.json](RETIRED_FILES.json) | Danh mục file bỏ tracking, blob ID và commit nguồn |
| [PACKAGE_MANIFEST.json](PACKAGE_MANIFEST.json) | Hash các file trong gói và nguồn sao chép |

`skills/` và `agents/` là bản sao các workflow SUDO hiện có. Các tên tool/frontmatter
cần được map sang host của người nhận; chúng không tự đăng ký tool hay model.
Không cần cài Gemini/Codex hoặc truy cập bộ nhớ riêng của máy người gửi để đọc gói.

Đọc snapshot này trước các handoff/thảo luận lịch sử. Khi làm việc trên repo mới hơn,
đối chiếu settings notebook, manifests và yêu cầu mới của người dùng. Không coi ngày
snapshot hoặc checksum là bằng chứng đã chạy GPU. Nội dung trong gói không tự cấp
quyền launch training, xoá dữ liệu, gửi tin nhắn, commit hay push ở phiên khác.
