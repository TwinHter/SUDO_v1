# ChatGPT Teacher — batches of 50 pairs

## Thực hiện

1. Mở chat mới; chọn cố định model. Khuyến nghị thử reasoning **Medium** (hoặc **Standard/default** nếu giao diện chỉ có lựa chọn đó). Đây là cấu hình pilot, chưa có bằng chứng là tối ưu. Không cần High/Extended ngay từ đầu.
2. Upload một `batchN_input.jsonl` (mỗi chat một batch); copy toàn bộ `PROMPT.txt` vào tin nhắn. Không cần skill, custom GPT hay Deep Research. Tắt Search. Nếu muốn tải file output, có thể dùng chức năng phân tích/tạo file sẵn có; đó chỉ phục vụ đọc/ghi và kiểm tra, không thay việc model trích evidence.
3. Yêu cầu output `batchN_input_evidence.txt` theo đúng tên input; tải về **nguyên bản** vào folder này. Không sửa nội dung evidence; không nhờ chat tự viết lại cho đủ validation.
4. Gửi lại folder/output để kiểm tra đủ ID của batch, format, grounding và word count trước khi dùng làm Teacher supervision. Đây là pilot, chưa tự động coi output hợp lệ hoặc upload thẳng vào Student.

## Cấu hình cố định

- Nguồn: `data/sudo/data/reviews/beer-com-reviews_train.csv`; chỉ train split, 50 dòng đầu, ID zero-based 0–49; chọn tuần tự để thử flow, không khẳng định đại diện toàn tập.
- Review giữ nguyên đầy đủ; không đưa ratings, tên beer hay profile vào input.
- Mapping như Teacher: 1→R1; -1→R2; 0→SAME; rỗng/NaN/2→MISSING.
- Prompt rules được rút gọn từ `SUDO_Teacher_Supervision_V4.ipynb`, revision `p6-evaluative-context`; gold + evidence + semantic; giữ nguyên hai few-shot, thêm wrapper batch/ID và yêu cầu file cho chat. Prompt dùng lại cho mọi batch JSONL cùng schema, không cố định tên file, số mẫu hoặc khoảng ID.
- Cap hiện tại **12 từ/review/aspect**, tổng qua mọi chunk, không phải 12 từ/chunk. Chunks ngăn bằng `;`; `|` ngăn hai review. Đồng nhất với cap Teacher V3 và ngưỡng độ dài high của Teacher V4. High còn phụ thuộc grounding/format, không chỉ số từ.
- Không có API temperature/seed/snapshot hay EOS/NLL đáng tin cậy từ chat: không bịa các trường này. Reasoning do giao diện quản lý, không thể đặt bằng câu lệnh trong prompt.
- Output text là artifact gốc; cần validator + adapter schema có provenance trước khi dùng cho Student. Không gán giả metadata của Qwen hay `finish_reason=eos` để qua loader.

## Provenance

- Ngày chuẩn bị: 2026-10-31 (Asia/Ho_Chi_Minh).
- SHA256 train CSV: `719b679bffe5d88874bbeab461b5670117c40347c519c4f4d8aa7f9cd013be7d`.
- SHA256 batch input: `d5924a4a2e19264cd93e33469bb953ab366c3911401aa5df5fb81ff0f81a92fa`.
- SHA256 Teacher notebook: `08438b4e8ccd7d2f5f0a6dc45278df6b64d8102a07ece1b3203400c2a8ba7891`.
- SHA256 PROMPT.txt: `c5c5f45ef9ecb278dad8543198f354be733f0a13dcdae34c0fa7f40a101a37ef`.
- Số records: 50; ID duy nhất: 50; bốn gold labels/record.

Ghi sau khi chạy (không tự đoán):
- Model hiển thị: ...
- Reasoning đã chọn: ...
- Ngày/giờ sinh: ...
- Chat URL (tuỳ chọn): ...
- Có thiếu/cắt output hoặc đổi model giữa lượt không: ...

## Thay đổi word cap — 31/10/2026

- Prompt hiện tại: cap12; chỉ đổi `Maximum 14` thành `Maximum 12`, giữ nguyên rules khác và hai few-shot.
- Prompt trước thay đổi: cap14, SHA256 `fa615e5d24fa9724a6fe8df3d7eea6bdfb48d9d1343061e93847a8f820c0cf59`. Có thể tái tạo nguyên bản bằng cách đảo đúng thay đổi này.
- Batch1 và batch2 đã được audit theo cap14; không sửa output hoặc gán ngược rằng chúng đã chạy với cap12. Batch1 có28sides13–14từ thuộc21pairs; batch2 tối đa12từ. Các đánh giá pilot trước là kết quả lịch sử theo cap14; report riêng đã xoá sau khi review.
- Teacher V3 mặc định MAX_EVIDENCE_WORDS=12; Teacher V4 mặc định MAX_EVIDENCE_WORDS=14, HIGH_PRIORITY_MAX_EVIDENCE_WORDS=12. Không sửa notebooks trong lần này. Đồng nhất cap chưa làm prompt/model/selection và dữ liệu hoàn toàn tương đương.

## Toàn bộ batches — cập nhật31/10/2026

-67batch inputs phủ đúng3.320train pairs:66batch×50 +batch67×20.
- Batch1:ID0–49; giữ nguyên input/output hiện có; report pilot đã xoá sau khi review.
- Batch2 mới:ID50–99,50pairs. Đã xoá input30pairsID50–79, output và report của pilotbatch2 cũ theo yêu cầu; cần chạy lại batch2 mới. Không coi output30pairs cũ là kết quả batch50.
- Batch3:ID100–149; tiếp tục tương tự; batch67:ID3300–3319.
- Dùng chung PROMPT.txt hiện tại, cap12từ/review/aspect; không thay tên file hoặc ID trong prompt.
- Mỗi batch mở chat mới, giữ cùng model/reasoning; upload đúng một input, dán prompt. Lưu output nguyên bản bên cạnh input.
- BATCH_MANIFEST.json ghi range/count/checksum của từng batch, nguồnCSV và dấu vết ba file pilot30pairs đã xoá. Không chứa evidence đã chỉnh sửa.
- Các batches mới chưa chạy inference; tạo input không có nghĩa đã có Teacher output hoặc đã accepted.
