# TODO — Hàng Đợi Thí Nghiệm Đóng Paper SUDO (cập nhật 30/12/2026)

> **Trạng thái hiện tại (sau Wave 24):** Đã hoàn tất **60/60 runs chính** (3 mô hình nền × 4 cấu hình huấn luyện × 5 seeds `42, 123, 2026, 7, 999` → kín toàn bộ 15/15 dòng của Bảng VI và Phụ lục C) + **3 runs kiểm chứng `PW1.0`** (`Run101–103`). Không còn thí nghiệm P0 nào thiếu; bản thảo EN/VI đã cập nhật hoàn chỉnh và qua kiểm định văn phong vòng 2. Chi tiết số liệu: [SUMMARY_EXPERIMENT_RESULTS.md](../results/reports/SUMMARY_EXPERIMENT_RESULTS.md).

---

## P0 — Đã hoàn tất 100%

- [x] **`Qwen3-0.6B` — `Flat 4-label CE` (`w_pres = w_+ = 1`, `Loc08`, 5 seeds `42, 123, 2026, 7, 999` → `Run126–130`):**
  - *Kết quả (30/12/2026):* Test Macro-F1 **`65.12 ± 1.04`** (Micro-F1 `64.57`, Acc `74.22`); Full Model (`66.36 ± 0.34`) vượt **`+1.23` điểm** trên **5/5 seeds** (`+1.12` First, `+1.49` Second, `+1.08` Same) và giảm SD >3×. Đã cập nhật vào Bảng VI, Phụ lục C, Mục V-B, VI-A và VII.

---

## P1 — Đối chứng mở rộng theo phản biện reviewer (tùy chọn nếu cần bảo vệ thêm)

- [ ] **Đánh giá 2 lượt giải mã độc lập vs. đồng bộ từng bước (*lockstep*) *(0 GPU train — chỉ chạy eval từ checkpoint đã lưu)*:**
  - So sánh gộp logits sau 2 lượt tự hồi quy độc lập (không đồng bộ lịch sử) với *lockstep* trên cùng checkpoint Full Model để tách riêng lợi ích của bước đồng bộ lịch sử, kèm thống kê số trường hợp vi phạm đối xứng thực tế sau khi đảo đầu vào.
- [ ] **`Vanilla LoRA SFT` (`Vocab CE` + `w/o Span Loc` + `Original-order decoding`, 5 seeds trên `Qwen3-1.7B`):**
  - *Mục đích:* Tách rạch ròi mức tăng tổng của toàn bộ khung 3 thành phần so với tinh chỉnh LoRA chuẩn trên cùng mô hình nền.
- [ ] **Kiểm chứng Order-Swap Training Augmentation (`ENABLE_TRAIN_SWAP = True`, `Loc08`, `Qwen3-0.6B` hoặc `Qwen3-1.7B`):**
  - *Mục đích:* Kiểm tra xem việc thêm cặp đảo thứ tự lúc huấn luyện có thu hẹp khoảng sụt của nhánh đảo (`0.85–2.28` điểm dưới lịch sử đồng bộ, lớn nhất ở `0.6B` dẫn tới `-0.36` khi giải mã đối xứng) hay không.
- [ ] **Đối chứng đoạn trích ngẫu nhiên / lệch khía cạnh (`Random-span control`, 5 seeds trên `Qwen3-1.7B` hoặc `Llama-3.2-1B`):**
  - *Mục đích:* Xác minh mức cải thiện `+0.66 / +1.15` của đầu định vị đến từ đúng nội dung đoạn trích theo khía cạnh thay vì hiệu ứng điều chuẩn tổng quát.

---

## P2 — Kiểm định phụ không tốn GPU (nếu nộp hội nghị lớn)

- [ ] **Kiểm định thủ công 50–100 cặp đoạn trích huấn luyện & 50–100 lỗi `Same ↔ Directional`:** Định lượng chất lượng trích xuất của `GPT-6.1 Sol` và phân tách lỗi mô hình với độ mơ hồ chủ quan của nhãn.
- [ ] **Cập nhật citation chính thức của SUDO `[1]`** (nếu bản KDD '26 đã có thông tin trang/DOI chính thức thay cho `arXiv:2601.13575v1`).
- [ ] **Hoàn thiện Hình 1** (`fig_method_overview.pdf` / `fig_method_overview_vi.pdf`) khi tác giả vẽ lại bản cuối.
- [ ] **Đối chứng cắt độ dài `max_length = 880`:** Đo tỷ lệ cặp bị cắt ở `880` token (hoặc chạy đối chứng `Qwen3-1.7B` ở `max_length = 880`) để tách ảnh hưởng độ dài ngữ cảnh so với BART/T5 trong [1].

---

## Lịch sử đã hoàn tất
- **Wave 1–16:** Chốt công thức `V3.9` (`1token_semantic`, `4-logit hierarchical`, `Loc08`, `NoFormat`, `NoSwap`, `Lockstep Sym-TTA`), hoàn tất 3 seed `Qwen3-1.7B Full` (`r65–67`) và `Qwen3-0.6B w/o Loc` (`r59–61`).
- **Wave 17–20 (`r74–97`, 24/24 COMPLETE):** Hoàn tất 3 seed (`42, 123, 2026`) cho `Qwen3-0.6B Full / Vocab CE`, `Qwen3-1.7B Vocab CE / Flat 4-label CE / w/o Loc`, và `Llama-3.2-1B Full / Vocab CE / w/o Loc`.
- **Wave 21 (`r98–103`, 6/6 COMPLETE):** Hoàn tất 3 seed `Llama-3.2-1B Flat 4-label CE` (`r98–100`) và 3 seed kiểm chứng `Qwen3-1.7B PW1.0` (`r101–103`: `68.74 ± 0.51` vs `PW0.9` `69.65 ± 0.95`, chốt giữ `PW0.9`).
- **Wave 22 (`r104–114`, 11/11 COMPLETE):** Mở rộng đủ 11 cấu hình sang `seed 7`.
- **Wave 23 (`r115–125`, 11/11 COMPLETE):** Mở rộng đủ 11 cấu hình sang `seed 999`.
- **Wave 24 (`r126–130`, 5/5 COMPLETE):** Hoàn tất 5 seeds (`42, 123, 2026, 7, 999`) cho `Qwen3-0.6B Flat 4-label CE` (`65.12 ± 1.04`, thua Full Model `−1.23` trên 5/5 seeds) → **đủ 60/60 runs huấn luyện (15/15 dòng bảng ablation)**.
