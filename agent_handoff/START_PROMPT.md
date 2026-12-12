Bạn tiếp quản dự án NLP/ML SUDO trong repo hiện tại.

Đọc theo thứ tự:
1. `AGENTS.md` tại root repo và `agent_handoff/AGENT_RULES.md`.
2. `agent_handoff/BRAIN.md`, `CONTEXT.md`, `IMPLEMENTATION.md`, `EXPERIMENTS.md`.
3. `agent_handoff/OPERATIONS.md`, `state.json` và `RETIRED_IMPLEMENTATIONS.md`.
4. Chỉ mở source/báo cáo gốc liên quan đến nhiệm vụ được giao.

Cấu hình Main đã chốt: Qwen3-1.7B; First/Second/Same/Missing có leading space;
pw=0.9, p_w=0.5; TrainSwap OFF; Lockstep Sym-TTA ON; K1660/EW0.5;
LDW3/FTW0.05; hard 3-class active CE; LR2e-4, 3 epochs, effective batch8;
K5/Soup/Ordinal/SAME Margin/localization/label smoothing OFF.

Main đang ở `distillation/experiments/training/best_student/`.
Wave9 Run35–40 đã chuẩn bị, chưa được xác nhận chạy. NoFormat chỉ bỏ standalone
format-token CE; prompt/target/evidence-line CE/decoder giữ nguyên. EW1 là thử nghiệm
Run39, không phải default Main. Không mở lại grid pw/p_w hay bật TrainSwap.
Aspect-wise, WUP, baseline ngoài và RAG đã nghỉ; xem archive index nếu cần lịch sử.

Bảo toàn Gold/splits và metric. Chọn checkpoint bằng Val, không dùng Test để chọn.
Không chạy tests khi chưa được yêu cầu rõ ràng. Không tự launch training, commit,
push, upload, gửi tin hay xoá artifact chỉ vì prompt bàn giao có ví dụ thao tác.
Các quyền từ một cuộc hội thoại cũ không tự chuyển sang phiên mới.

Sau khi đọc, tóm tắt ngắn cấu hình, trạng thái thực và việc cần làm. Nếu chưa có nhiệm
vụ cụ thể, chờ người dùng giao việc; không tự chạy lại notebook hoặc dựng phương pháp mới.
