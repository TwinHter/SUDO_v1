# Báo Cáo Rà Soát Còn Lại — Paper 1 (SUDO Revision)

> **Cập nhật:** 2026-12-30  
> **Hai file đối chiếu:** `SUDO_Revision.docx` (16 trang) và [Response_to_Reviewers.docx](https://docs.google.com/document/d/1jDF5oRiUZ1luP8ZSCV0tZ3QMDZzv1gtv/edit) (14 trang).  
> **Đã sửa xong (theo `Nhan_xet_reviewer.docx`):** Giải thích `w/o Structured QA Prompt` (52.39%) < `SUDO T5*` (56.79%) ở §6.2; bổ sung siêu tham số `Qwen2.5-1.5B-Instruct` ở Appendix B; viết lại đóng góp *Structured QA text-to-text* ở §1 & §7; đồng bộ 100% số mục & số bảng sang số Ả Rập (`Section 1–8`, `Table 1–10`) trong phần chữ của `Response_to_Reviewers.docx`.

---

## 1. Điểm cần tác giả cân nhắc / chốt

- [ ] **(Từ `Nhan_xet_reviewer.docx`) Ghi rõ số lượt chạy `N` và danh sách random seeds (§5.2 & chú thích Table 5):**
  - Reviewer #1 (Comment 4) từng nhắc *"averaged over 10 runs"*. Hiện bài chỉ ghi `"across repeated runs"` và chưa ghi rõ các hàng không có `± SD` là chạy 1 lượt, nên vòng sau có thể bị hỏi lại.
- [ ] **(Từ `Nhan_xet_reviewer.docx`) Tránh hiểu nhầm giữa `Table R1` và `Table 8`:**
  - Thực tế **không lệch số liệu**: `Table R1` (R1 C4) là trung bình của **Table 5** (`60.46% → 61.65%`), còn **Table 8 (§6.4)** là cặp run đơn tách biệt (`60.51% → 62.82%`), khớp với **`Table R2`** (R1 C8).
  - *Cách làm rõ nhanh:* Thêm `(corresponding to Table 5)` ở chú thích `Table R1` và `(corresponding to Table 8)` ở chú thích `Table R2`.
- [ ] **(Đối chiếu bản thảo) Thứ tự tài liệu tham khảo `[1]–[15]`:**
  - Hiện trích dẫn xuất hiện lần đầu không theo thứ tự tăng dần (`[3] → [1], [2] → [4]...`). Chỉ cần đánh số lại nếu tạp chí bắt buộc thứ tự xuất hiện (kiểu IEEE).

---

## 2. Bắt buộc xử lý trước khi nộp (lệch / thiếu rõ ràng)

- [ ] **Trang 1 `Response_to_Reviewers.docx`:** Điền 2 chỗ tô vàng còn trống (`Manuscript ID: [to fill in]` và đổi `Conference: [to fill in]` → `Journal: <tên tạp chí>`).
- [ ] **R1 C6 (Trang 7 `Response_to_Reviewers.docx`, mục `Examples.`):**
  - Response đang ghi có 4 ví dụ (`“copper”`, `“citrus”`, `“tongue”`, `“date”`), nhưng `SUDO_Revision.docx` §6.5 chỉ có 2 ví dụ là **`“copper”`** và **`“date”`** (không có `“tongue”`, còn `“citrus”` chỉ ở Appendix B). Cần sửa câu này cho khớp đúng 2 ví dụ trong §6.5.
- [ ] **6 ảnh chụp tô xanh cũ trong `Response_to_Reviewers.docx` đang hiện sai số bảng / câu cũ:**
  - **R1 C1 (Tr. 3, ảnh 2):** chụp câu Intro cũ.
  - **R1 C7 (Tr. 8, 2 ảnh):** trong ảnh ghi `Table II`.
  - **R2 C1 (Tr. 11, 1 ảnh):** trong ảnh ghi **`Table IX`** (đúng là `Table 8`).
  - **R2 C3 (Tr. 12–13, 2 ảnh):** trong ảnh ghi **`Table VII(a)`, `Table VII(b)`, `Table V`** (đúng là `Table 10(a)`, `Table 10(b)`, `Table 5`).
  - *Khuyến nghị:* Xóa hết các ảnh chụp đoạn tô xanh cũ (chỉ giữ lại **Figure 1** ở R2 C4) vì khung trích dẫn xám phía trên đã khớp 100%.

---

## 3. Lỗi nhỏ nên sửa nhanh

- [ ] **R1 C8 (Trang 9 `Response_to_Reviewers.docx`):** Cập nhật 1 câu trích dẫn cho khớp đúng với §6.4 (`"improved ... judgments"` → `"improves ... classes"`).
- [ ] **Eq. (8) (Trang 4 `SUDO_Revision.docx`):** Đổi dấu chấm `.` cuối công thức thành dấu phẩy `,` để không bị ngắt câu giữa chừng.
- [ ] **Figure 3 (Trang 6) & Table 2 (Trang 7 `SUDO_Revision.docx`):** Sửa `"Up to four per review"` → `"Up to four per aspect per review"` cho khớp §4.3.
- [ ] **Khớp chữ giữa §6.2 và Table 2 (`SUDO_Revision.docx`):** §6.2 đang ghi `"full fine-tuning (Table 2)"` trong khi Table 2 dòng LoRA của SUDO T5 ghi `"Not reported"` → đổi nhẹ §6.2 thành `"standard fine-tuning"` (hoặc sửa ô Table 2 nếu chắc chắn bài gốc `[3]` dùng full fine-tuning).
- [ ] **Trình bày nhỏ:** Kéo chú thích Table 6 về cùng Trang 10 (đang rớt sang đầu Trang 11), giữ liền chữ `"where"` (Tr. 3) và `"Table 1."` (Tr. 15), đổi 6 dấu gạch dài `–` còn sót trong `Response_to_Reviewers.docx` về `-`.
