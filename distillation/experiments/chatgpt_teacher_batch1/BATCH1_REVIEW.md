# Batch 1 — ChatGPT Teacher evidence audit

Ngày kiểm tra: 31/10/2026. Kiểm tra read-only input và output; không sửa prompt, reviews, Gold labels hoặc evidence. Đây là audit kỹ thuật + nhận xét nội dung, không phải benchmark accuracy của Teacher.

## Kết quả kỹ thuật

| Kiểm tra | Kết quả |
|---|---:|
| Pair IDs | 50/50, đúng thứ tự 0–49, không trùng/thiếu |
| Aspect lines | 200/200; đủ hai review sides |
| Validator Teacher V4/P6 hiện tại | 50/50 PASS |
| Token grounding đúng review, case/punctuation-insensitive | Không phát hiện từ ngoài source |
| Nhãn/target relation leakage theo validator | Không phát hiện |
| Review/aspect sides | 400 = 271 có evidence +129 NONE |
| Evidence tối đa |14 từ/review/aspect |
| Sides 13–14 từ |28 /271 có evidence |
| High /low theo priority hiện tại |29 /21 pairs |

Đã gọi trực tiếp các hàm parse/grounding/priority trích bằng AST từ `SUDO_Teacher_Supervision_V4.ipynb`. Không kiểm được EOS hoặc generation NLL qua chat, không gán giả các trường này. High/low không phải semantic-correct/incorrect. Trong 21 low pairs: 21 có side vượt high cap12; 0 có chunk không contiguous sau normalization; hai nhóm có thể giao nhau. Tất cả vẫn đạt cap14 và token grounding V4.

Input gồm50 pairs nhưng chỉ25 review texts duy nhất; nhiều evidence được lặp vì cùng review xuất hiện ở nhiều pair. Vì vậy batch đầu chưa đại diện được toàn tập3.320 pairs hay chất lượng độc lập trên100reviews khác nhau.

## Nhận xét nội dung có dẫn chứng

### 1. General sentiment bị gán vào appearance

IDs41,45,46,49 dùng `Absolutely awful ; Very light appearance` cho review bắt đầu `Absolutely awful! Very light appearance and a skunky smell.`

`Very light appearance` đúng aspect; `Absolutely awful!` là nhận xét chung, không có liên kết rõ riêng với appearance. Token grounding vẫn PASS vì cả hai cụm đều trong review. Đây là lỗi selection có cơ sở, không phải hallucination từ mới.

### 2. Taste bị chuyển thành aroma

IDs31,32,37,39 dùng `clove, nutmeg, and alcohol` làm aroma. Source nói: `the flavor was dominated by clove, nutmeg, and alcohol`.

Cụm đúng source nhưng ngữ cảnh chỉ rõ flavor, chưa hỗ trợ aroma. Gold aroma non-MISSING ở một số pair có thể tạo xung đột với việc chỉ trích aspect evidence; không nên giải quyết bằng cách chuyển evidence taste sang aroma hoặc sửa Gold khi audit.

IDs24,27,28,29 cũng dùng `good floral notes ; prescence of orange` cho aroma trong source `I tasted good floral notes, and a prescence of orange...`. Đây tiếp tục là evidence thuộc ngữ cảnh taste; cụm `Spice is present` đứng riêng thì mơ hồ hơn. Không cộng các ví dụ này thành tỷ lệ semantic-error tổng vì chưa có nhãn audit độc lập toàn bộ400sides.

### 3. Evidence đôi khi mất liên kết hoặc quá vụn

IDs22,23,26,28 có appearance `decent 1/2 head ; remained`. Source là `a decent 1/2" head that remained for the entire time I drank it`. Chọn riêng `remained` làm mất thông tin head retention hữu ích; không phải lỗi từ ngoài source.

IDs30,31,34,38 dùng aroma `Wonderful, inviting ; aroma` từ `Wonderful, inviting color and aroma`. Ý nguồn vẫn có cơ sở, nhưng fragment tách rời khó đọc hơn một cụm giữ liên kết.

### 4. NONE chịu ảnh hưởng Gold, không chỉ nội dung từng review

Cùng review có `little too watered down`: ID18 giữ cụm này cho palate, nhưng ID19 gán NONE ở đúng review đó. Review còn lại ID19 có `robust yet refreshing mouthfeel`, trong khi Gold palate=MISSING. Đây là dấu hiệu căng thẳng giữa Gold-authoritative/presence rules và nguồn văn bản; chưa thể khẳng định chỉ là Teacher sai hay Gold sai từ audit này. Không thay mapping hay evaluation.

### Điểm tốt

- Giữ evidence phía có thông tin khi Gold MISSING: ID1, palate là `Review 1: NONE | Review 2: full-bodied brew`.
- Giữ negation ở nhiều chỗ, ví dụ IDs40–43 appearance `doesn't pour good ; doesn't have a head`.
- Không thiếu ID, không trộn từ khác review, không vượt14 từ, format đủ đều cho parser.

## Kết luận và bước tiếp

Batch50 hoạt động tốt về format/grounding, nhưng chưa đủ cơ sở gọi là50/50 đúng ngữ nghĩa. Chưa nên coi nó là supervision sạch hoàn toàn hoặc kết luận tốt hơnQwen từ acceptance100%.

Có thể tiếp tục pilot batch50; trước khi sinh toàn tập nên quyết định có bổ sung một rule ngắn về aspect-context/general sentiment và temporal context hay không. Giữ bản gốc này để so sánh; nếu đổi prompt thì đánh dấu revision mới, không âm thầm thay data. Không cần tăng word cap hoặc reasoning chỉ dựa vào lỗi này. Cần lưu model hiển thị, reasoning và thời gian chạy thực tế; các thông tin này chưa xác minh từ output TXT.

## File fingerprints

- Input SHA256: `d5924a4a2e19264cd93e33469bb953ab366c3911401aa5df5fb81ff0f81a92fa`.
- Output SHA256: `3c8a3234be404d6c89ca3b644b9a4e02cca31d40be123788c60438da4cc382aa`.
- Prompt hiện có SHA256: `fa615e5d24fa9724a6fe8df3d7eea6bdfb48d9d1343061e93847a8f820c0cf59` (không tự xác nhận người dùng đã dán chính xác bản này).
