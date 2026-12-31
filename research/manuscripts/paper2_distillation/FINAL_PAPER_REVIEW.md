# Phản biện hai vòng cho bài báo SUDO

**Khuyến nghị trước khi gửi bài · Sửa lớn về cách trình bày bằng chứng.** Có thể giữ hướng nghiên cứu và cả ba thành phần. Đóng góp rõ nhất là cách duy trì hai lịch sử dự đoán tương ứng khi đảo đầu vào. Phát hiện thực nghiệm đáng nhấn mạnh nhất là mô hình thường nhầm giữa *có ưu tiên* và *không rõ ưu tiên*, còn lỗi đảo hẳn sản phẩm được thích ít gặp hơn. Chưa có cơ sở gọi đây là trần hiệu năng của SUDO.

**Phạm vi.** Hai reviewer nhận ngữ cảnh riêng, chỉ đọc [bản EN](overleaf_draft.tex) và [bản VI](overleaf_draft_vi/main.tex). Vòng 1 đọc độc lập. Vòng 2 phản biện phương án viết lại và các giới hạn diễn giải do người tổng hợp gửi bằng văn bản. Chỉ người tổng hợp đối chiếu [TODO](../../../distillation/docs/TODO_NEXT_RUNS.md) khi phân loại công việc ở mục 8. Các số dòng dưới đây trỏ vào hai bản gốc, theo thứ tự EN / VI.

**Trạng thái.** Đây là tài liệu đề xuất để tác giả duyệt. Hai bản TeX và TODO được giữ nguyên. Chưa đối chiếu bài gốc SUDO, mã nguồn, dự đoán, log, hình, bản PDF hay tài liệu bên ngoài. Các phép tính trong báo cáo là kiểm tra nội bộ từ bảng đã in, không phải kết quả chạy mới.

## 1. Quyết định biên tập nên duyệt trước

| Quyết định | Khuyến nghị | Căn cứ |
|---|---|---|
| Thông điệp chính | Giữ hai trục nghiên cứu là cấu trúc nhãn và tính nhất quán khi đảo thứ tự. Dùng phân tích lỗi để giải thích vai trò của đoạn trích. | Đối xứng có điều kiện chứng minh được. Tác động lên Macro-F1 có cả hai dấu. |
| Điểm số mở bài | Đặt **69.65 bên cạnh 68.02** trên Qwen3-1.7B. Đưa 57.33 của T5-large vào phần so sánh hệ thống. | Chênh 12.32 điểm với T5 và 22.41 với ChatGPT-5.1 không xác định phần đóng góp của từng thành phần. |
| Vai trò của span | **Giữ** trong phương pháp và phân tích lỗi. Chỉ tuyên bố tác động quan sát được lên dự đoán nhãn. | Số lỗi Same ↔ có hướng trung bình giảm ở cả ba backbone. Lỗi liên quan Missing biến động khác nhau. Chưa đo độc lập khả năng định vị. |
| Cách kể kết quả | Phân biệt điểm tuyệt đối, đối chứng cùng backbone và phân tích lỗi. Đưa seed và hệ số chi tiết vào phụ lục. | Mức chênh nhỏ mô tả các cấu hình cụ thể. Ba lượt chạy không đủ cho kết luận về cả họ mô hình. |
| Nhu cầu chạy thêm | Ưu tiên kiểm tra nguồn và protocol. Chỉ chạy đối chứng mới khi muốn bảo vệ một tuyên bố mạnh hơn. | Có thể sửa nhiều điểm ngay bằng cách giới hạn phát biểu. Thêm seed không giải quyết sai mẫu số hoặc thiếu đối chứng. |

### Kết luận của hai reviewer sau hai vòng

| Vai trò | Vòng 1 | Vòng 2 và cách chốt |
|---|---|---|
| Reviewer NLP | Chỉ ra bất nhất Micro-F1, công thức thiếu nhánh, đối chứng thay nhiều yếu tố và giới hạn của chứng minh đối xứng. | Chấp nhận hướng sửa có điều kiện. Yêu cầu nêu miền bia, ba lớp chấm điểm, tách giám sát span khỏi chất lượng định vị và không gán lợi ích riêng cho đồng bộ lịch sử. Còn phải xác minh nguồn và giao thức. |
| Độc giả mới và biên tập EN–VI | Phát hiện câu dẫn quá tải, lẫn nghĩa Same, mâu thuẫn với bảng theo khía cạnh, mẫu số và nhiều chỗ VI dịch rộng hơn EN. | Chấp nhận mạch bài sau khi yêu cầu định nghĩa Same/Missing sớm, mô tả chính xác phép căn logit, tránh diễn đạt khiến người đọc tưởng nhãn First giữ nguyên khi đảo và đưa kết quả RQ1 trở lại kết luận. |

**Điểm thống nhất.** Sau vòng 2 có thể chốt phương án biên tập. Chưa thể xác nhận bản thảo sẵn sàng nộp khi các mục kiểm chứng P0 ở mục 8 còn mở.

## 2. Những lỗi cần xử lý trước khi công bố

### 2.1. Một hàng baseline không thỏa kiểm tra số học

**EN 227–245, 268, 281 / VI 244–262, 285, 298.** Bảng tổng thể ghi Qwen3-4B-Instruct (3-shot) có Micro-P = 27.43, Micro-R = 36.90 và Micro-F1 = 31.81. Từ hai cột đầu,

$$
H(27.43,36.90)=\frac{2(27.43)(36.90)}{27.43+36.90}\approx31.468.
$$

Nếu P, R và F1 tính trên cùng tập dự đoán gộp, F1 phải bằng trung bình điều hòa này trong sai số làm tròn. Nếu ba cột là trung bình cùng trọng số trên cùng tập lượt chạy, tính lõm của trung bình điều hòa cho $\overline{F1}\le H(\bar P,\bar R)$. Giá trị 31.81 vượt cận khoảng 0.34 điểm. Làm tròn hai chữ số không giải thích được mức này.

**Quyết định đề xuất.** Đối chiếu hàng gốc, thứ tự cột, số lượt, cách gộp và ngoại lệ theo baseline. Chưa dùng hàng này để lập luận. Nếu nguồn cũng ghi vậy, giữ dấu vết số công bố và chú thích bất nhất hoặc lược các ô chưa xác minh khi tác giả duyệt. **Không thay 31.81 bằng 31.47.** Phép kiểm này không áp trực tiếp cho Macro-F1 từ Macro-P và Macro-R như một đẳng thức.

### 2.2. Công thức loss phải xác định trên đủ bốn nhãn

**EN 140–152, 172–177, 491–492 / VI 157–169, 189–194, 508–509.** $p_{a,c}$ chỉ định nghĩa khi $c\in\mathcal C=\{\mathrm{First},\mathrm{Second},\mathrm{Same}\}$. Nhân chỉ báo bằng 0 không định nghĩa được $p_{a,\mathrm{Missing}}$. Câu quy về CE phẳng hiện cũng thiếu trường hợp này.

Giữ $q_a$ là xác suất có đủ thông tin ở cả hai bài và $p_{a,c}$ là xác suất có điều kiện trên ba nhãn so sánh. Cả hai được tính từ cùng bốn logit. Ký hiệu $\alpha_{+}$ dưới đây chỉ đặt tên cho trọng số lớp dương đã có, tránh lẫn với hệ số LoRA.

$$
\ell_a =
\begin{cases}
-w_{\mathrm{pres}}\alpha_{+}\log q_a-\log p_{a,y_a}, & y_a\in\mathcal C,\\
-w_{\mathrm{pres}}\log(1-q_a), & y_a=\mathrm{Missing}.
\end{cases}
$$

- Khi $w_{\mathrm{pres}}=\alpha_{+}=1$, hai dòng lần lượt bằng $-\log(q_a p_{a,y_a})$ và $-\log(1-q_a)$. Đây là CE bốn nhãn.
- Theo phụ lục, $w_{\mathrm{pres}}=0.5$ và $\alpha_{+}=0.9$. Hệ số trên hai số hạng về khả năng so sánh là 0.45 và 0.50, còn hệ số của $-\log p_{a,y_a}$ là 1. Không nói toàn bộ gradient giảm một nửa. Không suy từ trọng số ra chiều biến động lỗi sau huấn luyện.
- Giải mã vẫn chọn cực đại trên bốn nhãn. Tránh vẽ hay mô tả một bộ phân loại nhị phân riêng có ngưỡng quyết định.
- Thống nhất thang loss. Phụ lục ghi $3.0\mathcal L_{\mathrm{decision}}+0.8\mathcal L_{\mathrm{loc}}$. Nếu viết dạng trong thân bài, cần nêu rõ hệ số chung 3.0 và tỷ lệ $\lambda=0.8/3.0$. Cùng tỷ lệ không bảo đảm cùng quá trình tối ưu, nhất là khi có cắt gradient.

**Câu EN đề xuất.** “We compute both terms from the same four logits. The availability term has a separate weight for positive examples. With both weights set to one, the loss reduces to four-class cross-entropy.”

### 2.3. Những nhận định trái bảng hoặc thiếu điều kiện

| EN / VI | Vấn đề | Cách chốt |
|---|---|---|
| 35, 41, 56, 465 / 52, 58, 73, 482 | “neutral evaluations” dễ đồng nhất Same với cảm xúc trung tính. | Hai bài có thể cùng khen hoặc cùng chê. Same cần đủ thông tin ở hai bài nhưng không cho thấy ưu tiên rõ. Missing là thiếu thông tin ở ít nhất một bài. |
| 307–322 / 324–339 | “Palate remains the hardest aspect across all systems” sai ở FastText + SVM. | “All three of our models score lowest on palate.” FastText + SVM thấp nhất ở taste (44.02 so với 48.78 ở palate). 63.3% Missing của palate là trên toàn tập. Không suy ra số cặp train hay nguyên nhân từ tỷ lệ này. |
| 400–411, 427 / 417–428, 444 | Chú thích gán một mẫu số cho nhiều đại lượng. | Hai cột lỗi đầu chia tổng số lỗi. Same/Active chỉ xét lỗi có cả nhãn thật và dự đoán thuộc ba lớp so sánh. Missing F1 là độ đo riêng. Định nghĩa M = Missing, A = ba lớp so sánh, Dir = First hoặc Second. |
| 451 / 468 | Llama có tổng lỗi availability 86.4 → 96.7 và +11.9% nếu cộng ô đã làm tròn. | Với ba lần chạy và số đếm nguyên, hai ô 26.7 và 59.7 tương ứng 80 và 179 lỗi gộp. Hai ô sau tương ứng 93 và 197. Tính từ tổng cho 259/3 và 290/3. Đề nghị bỏ tỷ lệ phụ hoặc tính lại từ dữ liệu gốc trước khi thay. |
| 400–411, 445–446 / 417–428, 462–463 | “pooled” có thể không đúng với Missing F1 của Qwen3-0.6B. | Từ các ô làm tròn và 578 nhãn Missing mỗi lượt, có thể suy ra 1,547 TP, 100 FP và 187 FN gộp. F1 gộp xấp xỉ 91.51%, bảng ghi 91.50%. Có thể là trung bình F1 từng lượt. Xác minh cách gộp, không tự sửa 0.01. |
| 460 / 477 | “favors the second review more often than the gold distribution” lẫn số đếm và tỷ trọng. | Trong dự đoán gốc của Llama, Second nhiều hơn First (288.3 so với 268.0). Trong nhãn chuẩn, Second ít hơn First (298 so với 326). Không nói 288.3 cao hơn 298. |
| 460 / 477 | Hai số 66.48 và 66.51 đặt sau mức tăng của palate gây hiểu nhầm. | Đây là Macro-F1 chung của một seed. Để ở phụ lục. Thay “causing” bằng hai quan sát riêng về nhánh đảo và kết quả gộp. |
| 161, 500 / 178, 517 | EN “below 0.05” và VI “không quá 0.05” khác dấu. VI tự thêm “so với phần còn lại”. | Xác nhận nhóm tham chiếu, đơn vị và bất đẳng thức. Chỉ dùng “xấp xỉ phân bố” khi chưa xác nhận khớp chính xác. |

**Không gắn cờ nhầm do làm tròn.** Bảng ablation đã nói rõ $\Delta$ tính trước khi làm tròn. Giữ các mức +0.72, +1.14, +0.08 và −0.50 như công bố trong bản thảo, kể cả khi trừ hai giá trị hiển thị ra số khác 0.01.

## 3. Cách trả lời ba câu hỏi nghiên cứu

### RQ1 — Đóng góp của việc giới hạn tập nhãn và đặt trọng số

**EN 43–47, 137, 320, 360–363, 420, 465 / VI 60–64, 154, 337, 377–380, 437, 482.**

> How do restricting the softmax to four labels and reweighting the loss affect Macro-F1, jointly and where separately evaluated?

| Backbone | CE toàn bộ từ vựng | CE phẳng bốn nhãn | Bốn nhãn có trọng số | Có thể kết luận |
|---|---:|---:|---:|---|
| Qwen3-1.7B | 68.02 | 68.94 | 69.65 | Có cả bước trung gian. Chênh trung bình toàn bộ là +1.63 điểm. |
| Llama-3.2-1B-Instruct | 67.28 | Chưa báo cáo | 67.35 | Chênh trung bình nhỏ. Chưa có kiểm định tương đương. |
| Qwen3-0.6B | 65.35 | Chưa báo cáo | 66.34 | Chỉ quan sát được thay đổi kết hợp. |

Ở một vị trí nhãn, với cùng vector logit, CE toàn từ vựng bằng CE phẳng bốn nhãn trừ $\log P_{\mathrm{vocab}}(\mathcal Y)$, trong đó $P_{\mathrm{vocab}}(\mathcal Y)$ là tổng xác suất của bốn nhãn hợp lệ. Số hạng thêm khuyến khích mô hình dành xác suất cho tập nhãn hợp lệ. Khi bộ giải mã đã giới hạn lựa chọn vào bốn token, đáng đặt câu hỏi xem có cần tối ưu số hạng này không. Đây là động cơ phù hợp hơn việc coi mọi xác suất ngoài tập nhãn đều có hại.

Trên Qwen3-1.7B, bản thảo báo chênh +0.92 ở bước đầu và +0.72 ở bước sau. Chỉ diễn giải bước đầu là hiệu ứng đổi miền chuẩn hóa sau khi xác nhận vị trí tính loss, cách lấy trung bình và thang loss giống nhau. Bước sau thay **đồng thời** hai hệ số. Không gán riêng +0.72 cho một hệ số, không cộng các chênh đã làm tròn để tái tạo +1.63. Kết quả của một Llama không đủ để kết luận khác biệt theo họ mô hình.

**Câu EN có thể dùng ngay.** “On Qwen3-1.7B, mean Macro-F1 was 68.02 with full-vocabulary cross-entropy, 68.94 with unweighted four-label cross-entropy, and 69.65 with the weighted objective. Only Qwen3-1.7B has an intermediate comparison that separates label restriction from the joint change in the two loss weights.”

### RQ2 — Đối xứng và độ chính xác là hai kết quả khác nhau

**EN 179–195, 258, 366, 458–460 / VI 196–212, 275, 383, 475–477.**

> When does reversing the reviews yield the corresponding label sequence, and how does symmetric decoding affect Macro-F1?

1. **Cơ chế.** $\pi$ đổi First ↔ Second, giữ Same và Missing. Với vector logit, hoán đổi hai tọa độ tương ứng. Với lịch sử, áp dụng cho từng nhãn. Nếu nhánh gốc chọn First ở appearance, nhánh đảo nhận Second trước khi cả hai dự đoán aroma. Hai lịch sử có cùng ý nghĩa, chuỗi token có thể khác.
2. **Điều kiện.** Bước đầu có lịch sử rỗng. Nếu hai lịch sử tương ứng theo $\pi$, đảo đầu vào sẽ đổi vai hai nhánh và hoán vị vector điểm trung bình. Khi tính điểm tất định và mỗi bước có cực đại duy nhất sau gộp, nhãn tiếp theo cũng hoán vị theo $\pi$. Lặp lập luận đến taste. Nếu giữ diễn giải xác suất, softmax của logit trung bình bằng trung bình nhân của hai phân phối đã căn nhãn **sau khi chuẩn hóa lại**.
3. **Quan sát.** Bất đồng 13.73% trên Qwen3-1.7B, 12.76% trên Llama và 14.84% trên Qwen3-0.6B được đo trước gộp tại các bước có lịch sử đồng bộ và cực đại riêng duy nhất. Phải căn nhãn trước khi so sánh. Các tỷ lệ này không đo hai lượt tự hồi quy độc lập. Có 9/4,920 vị trí gộp qua ba lượt Qwen3-1.7B bị hòa cực đại. Không thể từ đó suy ra số lần vi phạm đối xứng thực tế hay tuyên bố 0% mâu thuẫn.
4. **Đánh đổi.** So với thứ tự gốc tại cùng checkpoint, Macro-F1 trung bình thay đổi +0.46, +0.36 và −0.50 điểm theo thứ tự mô hình trên. Gộp hai nhánh làm tăng số lượt tính điểm. Chưa đo thời gian hay bộ nhớ. Nhánh đảo yếu hơn và điểm gộp thấp hơn có thể cùng xuất hiện mà chưa chứng minh quan hệ nhân quả.
5. **Tính mới.** Gộp kết quả sau hai lượt độc lập cũng có thể thỏa đối xứng. Điểm riêng của lockstep là hai lịch sử luôn tương ứng **trước** bước kế tiếp. So sánh hiện có đo tác động chung của chấm hai thứ tự và đồng bộ lịch sử.

**Câu EN đề xuất.** “At each step, we align the reversed logits, average the two vectors, and append the selected label to each history in its own review order. The comparison with original-order decoding measures the joint effect of scoring both orders and synchronizing their histories.”

### RQ3 — Vì sao nên giữ giám sát đoạn trích

**EN 158–177, 369, 416–453 / VI 175–194, 386, 433–470.**

> Which errors recur across models, and how do their counts change with span supervision?

| Backbone | Macro-F1 có span trừ bỏ span | Số lỗi Same ↔ First/Second trung bình, bỏ → có span | Lỗi liên quan Missing |
|---|---:|---:|---|
| Qwen3-1.7B | +1.14 | 283.7 → 271.0 | Bớt dự đoán so sánh khi thiếu thông tin, tăng bỏ sót so sánh |
| Llama-3.2-1B-Instruct | +1.19 | 302.3 → 284.3 | Cả hai chiều nhầm đều tăng |
| Qwen3-0.6B | +0.26 | 308.0 → 302.3 | Hai chiều thay đổi ngược với Qwen3-1.7B. Lỗi đảo hướng tăng từ 13.3 lên 18.0 |

Các số đếm là trung bình mỗi lượt trên 1,640 vị trí. Cả ba mô hình đều có ít lỗi Same ↔ có hướng hơn **xét theo trung bình**. Các lỗi Missing không giảm đồng đều. Quan sát này có giá trị vì mục tiêu phụ dạy định vị cụm từ, nhưng thay đổi nhất quán nhất xuất hiện ở một loại lỗi so sánh. Chưa có bằng chứng mô hình đã học đúng vị trí, hiểu cường độ cảm xúc tốt hơn, hay lợi ích đến từ nội dung chính xác của đoạn trích.

Trong ba mô hình đầy đủ, Same ↔ có hướng chiếm **71.44%–72.68% tổng số lỗi**, còn First ↔ Second chiếm **2.46%–4.33%**. Tỷ trọng chịu ảnh hưởng bởi tần suất nhãn và số kiểu nhầm được gộp. Có thể minh họa bằng cách đọc ma trận Qwen3-1.7B theo hàng. Trong 438 vị trí Same, trung bình 63.3 + 61.3 bị đoán có hướng. Trong 326 + 298 vị trí có hướng, 77.3 + 69.0 bị đoán Same và 4.0 + 5.3 bị đảo hướng. Muốn thêm tỷ lệ có điều kiện vào paper, tính lại từ số đếm nguyên trước.

**Câu EN đề xuất.** “With span supervision, all three models made fewer errors on average between Same and the two directional labels. Errors involving Missing varied across models. These counts describe the comparison predictions. The study does not independently measure how accurately the auxiliary head locates relevant phrases in unseen reviews.”

## 4. Mạch bài và các đoạn đề xuất sau vòng 2

| Phần | Cách biên tập |
|---|---|
| Title | Có thể giữ tên hiện tại. Nếu muốn chỉ rõ can thiệp, cân nhắc *Structured Training and Symmetric Decoding for Implicit Aspect-Level Preference Inference Across Reviews*. |
| Introduction | Dùng một ví dụ giả định. Cùng tác giả miêu tả mùi hai loại bia tích cực tương đương và không tỏ rõ thích loại nào hơn, nên aroma có thể là Same. Chỉ một bài bàn về cảm giác trong miệng, nên palate là Missing. Nêu ràng buộc đảo thứ tự rồi đặt ba RQ. Bỏ danh sách đóng góp lặp. |
| Related Work | Nối ba hướng liên quan trực tiếp tới ba lựa chọn. Bất đồng giữa hai lần chấm không tự tạo ra nhãn Same. Tránh khẳng định phương pháp sinh giải thích dài làm giảm chất lượng khi không có đối chứng. |
| Method | Giữ thứ tự bốn khía cạnh, định nghĩa tập nhãn, loss hai trường hợp và quy nạp đối xứng. Nêu rõ một token có khoảng trắng đầu trên tokenizer được khảo sát. Không so hiệu quả với mã tùy ý. Đưa chi tiết BCE định vị đã xác minh vào phụ lục. |
| Setup | Nêu cách hình thành nhãn, chia theo tác giả, cách chọn checkpoint và decoder dùng ở validation. Các baseline lấy từ công bố có giới hạn đầu vào, cách huấn luyện và ngân sách suy luận khác nhau. 880 token là thiết lập được báo cáo, chưa cho biết bao nhiêu mẫu bị cắt. |
| Results | Nêu vị trí hệ thống trong bảng tổng thể rồi chuyển sang đối chứng cùng mô hình. Chọn một kết quả đáng giải thích cho mỗi RQ. Để bảng lưu toàn bộ chi tiết. |
| Discussion | Ưu tiên nhầm Same, thay đổi theo span và tính nhất quán theo thứ tự. Giới hạn trong 41 người viết thuộc một miền sản phẩm. Chưa tách được lỗi mô hình khỏi sự mơ hồ của nhãn. |
| Appendix | Giữ cấu hình và seed đã báo cáo, mô tả chính xác prompt lịch sử và các mặc định baseline. Không sửa hồi tố prompt để làm nó có vẻ chặt chẽ hơn. |

### Abstract EN đề xuất

> Given two beer reviews by the same author, the SUDO benchmark asks which product the author prefers for each of four aspects. If both reviews discuss an aspect without indicating a clear preference, the label is Same. If either review omits it, the label is Missing. We evaluate three small autoregressive models from the Qwen3 and Llama-3.2 families. Our loss separately weights whether both reviews discuss an aspect and which comparison label applies when they do. During training, teacher-selected phrases supervise an auxiliary token classifier that we remove at inference. At each decoding step, we average aligned logits from both review orders and update each history with the label appropriate to that order. Under deterministic scoring with a unique maximum at every step, reversing the reviews swaps First and Second and preserves Same and Missing. Across three runs, Qwen3-1.7B averaged 69.65% Macro-F1 over the three comparison classes, compared with 68.02% for full-vocabulary cross-entropy on the same backbone. Symmetric decoding raised mean Macro-F1 on two models and lowered it by 0.50 points on Qwen3-0.6B. With span supervision, all three models made fewer errors on average between Same and a directional label. These confusions still accounted for 71.44%–72.68% of errors in the full models.

### Tóm tắt VI tương ứng

> Với hai bài đánh giá bia của cùng một tác giả, bộ dữ liệu SUDO đặt ra câu hỏi người viết thích sản phẩm nào hơn ở từng khía cạnh trong bốn khía cạnh được xét. Nếu cả hai bài cùng đề cập đến một khía cạnh nhưng không thể hiện rõ sự ưu tiên, nhãn là Same. Nếu ít nhất một bài không đề cập đến khía cạnh đó, nhãn là Missing. Chúng tôi đánh giá ba mô hình ngôn ngữ tự hồi quy cỡ nhỏ thuộc hai họ Qwen3 và Llama-3.2. Hàm mất mát đặt trọng số riêng cho việc xác định hai bài có cùng đề cập đến khía cạnh hay không và việc chọn nhãn so sánh khi cả hai cùng đề cập. Trong quá trình huấn luyện, các cụm từ do mô hình giáo viên chọn được dùng để giám sát một bộ phân loại token phụ. Chúng tôi loại bỏ bộ phân loại này khi suy luận. Ở mỗi bước giải mã, chúng tôi quy đổi logit của hai thứ tự đầu vào về cùng thứ tự nhãn rồi lấy trung bình. Mỗi nhánh cập nhật lịch sử bằng nhãn tương ứng với thứ tự bài đánh giá của mình. Khi điểm số được tính tất định và mỗi bước có một nhãn duy nhất đạt điểm cao nhất, đảo thứ tự hai bài sẽ hoán đổi First và Second, đồng thời giữ nguyên Same và Missing. Qua ba lần chạy, Qwen3-1.7B đạt Macro-F1 trung bình 69.65% trên ba lớp so sánh, so với 68.02% khi dùng entropy chéo trên toàn bộ từ vựng với cùng mô hình nền. Giải mã đối xứng làm tăng Macro-F1 trung bình trên hai mô hình và giảm 0.50 điểm trên Qwen3-0.6B. Khi có giám sát đoạn trích, cả ba mô hình đều ít nhầm Same với một nhãn có hướng hơn xét theo số lỗi trung bình. Nhóm lỗi này vẫn chiếm 71.44%–72.68% tổng số lỗi của các mô hình đầy đủ.

### Evaluation Metrics EN đề xuất

> We pool counts across the four aspects before computing F1 for First, Second, and Same. Macro-F1 is the arithmetic mean of these three scores. Micro-F1 uses the sums of true positives, false positives, and false negatives across the three classes. Predicting Missing for a gold comparison label incurs a false negative for that class. Predicting a comparison label for a gold Missing instance incurs a false positive for the predicted class. A correct Missing prediction contributes no true positive to these metrics. For each aspect, we repeat the calculation using only that aspect.

Giữ một công thức F1 nếu cần. Không lấy trung bình bốn Macro-F1 theo khía cạnh để thay thế điểm tổng thể. Accuracy bốn nhãn vẫn tính các dự đoán Missing đúng.

### Conclusion EN đề xuất

> The weighted four-label objective yielded higher mean Macro-F1 than full-vocabulary cross-entropy on the two Qwen3 models. The means were close on Llama-3.2-1B-Instruct. With deterministic scoring and a unique maximum at each step, reversing the reviews swaps First and Second and leaves Same and Missing unchanged. This consistency came with higher mean Macro-F1 on two models and lower mean Macro-F1 on Qwen3-0.6B. Across all three models, span supervision was associated with fewer confusions between Same and directional labels. These confusions remained the most frequent errors on SUDO.

### Kết luận VI tương ứng

> Trên hai mô hình Qwen3, hàm mục tiêu bốn nhãn có trọng số cho Macro-F1 trung bình cao hơn entropy chéo trên toàn bộ từ vựng. Trên Llama-3.2-1B-Instruct, hai giá trị trung bình gần nhau. Khi tính điểm tất định và mỗi bước có một nhãn duy nhất đạt điểm cao nhất, đảo thứ tự hai bài đánh giá sẽ hoán đổi First và Second, đồng thời giữ nguyên Same và Missing. Với giải mã đối xứng, Macro-F1 trung bình tăng trên hai mô hình và giảm trên Qwen3-0.6B. Ở cả ba mô hình, số lỗi trung bình do nhầm Same với nhãn có hướng thấp hơn khi có giám sát đoạn trích. Đây vẫn là loại lỗi phổ biến nhất trên SUDO.

## 5. Rà văn phong tiếng Anh và các dấu hiệu thường gọi là “AI watermark”

Không thể xác định tác giả hay nguồn sinh văn bản qua dấu câu và từ vựng. Mục tiêu ở đây là loại diễn đạt lặp khuôn, khó hiểu hoặc mạnh hơn bằng chứng. Đối chiếu phần từ Abstract đến Conclusion cho thấy **19 lần dùng “while”**. Không thấy mẫu “Not only ... but also ...” hay nhóm từ *delve, leverage, underscore, nuanced, multifaceted, pivotal, comprehensive, seamless, notably, crucially, sheds light on* trong văn xuôi chính. Bảy chuỗi `---` đều là ô bảng không áp dụng, không phải dấu gạch chen giữa câu. Giữ các dấu nối đúng chức năng trong tên mô hình, thuật ngữ và khoảng số.

| Dòng EN | Cụm hiện tại | Phương án tự nhiên hơn hoặc quyết định biên tập |
|---|---|---|
| 35 | “both whether both reviews discuss it” | “Does each review discuss the aspect?” |
| 35 | “controls for individual writing style and rating leniency” | “Pairing reviews by the same author reduces variation between writers.” Không khẳng định kiểm soát mọi biến thiên của một người. |
| 35, 465 | “First, ... Second, ... Third, ... Overall, aligning ... enables ...” | Dùng các động từ cụ thể về huấn luyện và giải mã. Kết bằng kết quả lỗi ở mục 4. |
| 41 | “written under independent usage experiences”, “addresses this gap” | “A reviewer may describe two products in separate reviews without comparing them directly.” |
| 43, 137 | “much easier”, “spreads probability across irrelevant vocabulary tokens” | “Full-vocabulary cross-entropy normalizes over the entire vocabulary. At decoding time, only four labels are valid.” |
| 45, 52 | “we organize this study around three research questions”, “Our main contributions are summarized as follows” | Giữ “We ask three questions.” Bỏ đoạn dẫn thứ hai nếu bỏ danh sách trùng. |
| 54–56 | “fixed-slot structured prompting with single-token semantic labels”, “cross-backbone error analysis” | “We assign each aspect a fixed output position and represent each label with one token.” / “We compare error types across models.” |
| 68 | “we examine supervising a lightweight training-only token head” | “A teacher model selects phrases from the reviews to supervise an auxiliary token classifier.” |
| 79 | “both review orders average aligned four-label logits” | “The decoder aligns and averages the logits from the two orders, then updates both histories.” |
| 86 | Một câu chứa cặp đầu vào, danh sách bốn khía cạnh, vector nhãn, hai tập và ánh xạ | “The model predicts one label for each aspect in the fixed sequence of appearance, aroma, palate, and taste.” Tách định nghĩa tập nhãn và phép hoán vị thành câu riêng. |
| 100 | “Olfactory characteristics perceived through smell and nose” | “The beer’s scent and aroma notes.” |
| 131 | “discard lexical priors”, “preserve natural semantic meaning and map cleanly” | “With a leading space, each label is a single token in the Qwen3 and Llama-3.2 tokenizers used here.” |
| 136, 157, 182 | Ba nhãn đoạn “Motivation.” rồi thêm tiêu đề cơ chế | Mở mỗi tiểu mục bằng lý do trực tiếp, giữ tiêu đề tiểu mục hiện có. |
| 147–152 | “Using a single weight”, “to gently limit”, “easier availability gate” | Dùng công thức hai trường hợp ở mục 2.2. Để giá trị hệ số ở phụ lục. |
| 158, 161 | “keeps inference strictly label-only”, “without over-relying on teacher annotations” | “We use teacher-selected phrases for 1,660 of the 3,320 training pairs. We remove the auxiliary head at inference.” |
| 163, 170 | “the balanced optimum stays aligned” | “The second term rewards assigning greater probability mass to the selected tokens.” Nếu giữ nhận định về nghiệm tối ưu, cần nêu điều kiện và chứng minh. |
| 172 | “To keep per-epoch compute fixed” | “Training uses the original order of each review pair.” Không đánh đồng số cặp với chi phí tính toán. |
| 186 | “equivalent to taking the geometric mean” | “The resulting distribution is the normalized geometric mean of the aligned distributions.” Hoặc bỏ ngoặc này. |
| 203 | Câu lồng số cặp, số người, số vị trí và mọi nhãn | “The test split contains 410 pairs from 41 reviewers. Its 1,640 aspect labels comprise ...” |
| 250–258 | “the strongest baselines in each category”, “We instantiate our framework ... namely” | “We compare with the following published SUDO baselines.” / “We fine-tuned three models.” |
| 318–320 | “Unadapted LLMs struggle”, “perform higher”, nhiều lần “reaches” | “Qwen3-1.7B averaged 69.65 Macro-F1. The published T5-large baseline scored 57.33 under a different protocol.” |
| 329, 379 | Chú thích nhiều mệnh đề lồng ngoặc | “Scores are means over three runs. We report sample standard deviations for Macro-F1. We compute each difference before rounding.” Bổ sung chiều hiệu và định nghĩa Acc. |
| 360–369 | “isolates each component”, “individual seed trajectories”, “winning 2 of 3 seeds” | “We compare variants on the same backbone.” / “per-seed scores”. Chuyển diễn giải theo seed xuống phụ lục. |
| 366, 460 | “lowering ... by −0.50”, “drop ... by −0.50” | “Mean Macro-F1 fell by 0.50 points.” |
| 369 | “removing ... lowers ... winning all three seeds” | “The models with span supervision had higher mean Macro-F1 on all three backbones.” Câu cũ khiến người đọc khó xác định cấu hình nào thắng. |
| 374 | “Same-vs.-Directional Confusion Dominates Observed Errors on SUDO” | “Distinguishing Same from First and Second” |
| 416, 418, 451 | “Table ... details”, “Table ... shows”, “Table ... compares” | “Across the three models, 71.44%–72.68% of errors involved Same and a directional label.” Dẫn bảng sau phát hiện. |
| 418, 453 | “Note that because ...”, “Illustratively, even when ...”, “preferred over Same” | “Two positive descriptions can differ in intensity without establishing a clear preference.” Chỉ nêu hạn chế về độ đồng thuận một lần. |
| 458 | “Inspecting pre-averaging branch logits ... shows that ...” | “Before averaging, we aligned the labels and compared the two branches under synchronized histories. We included only steps with a unique maximum in each branch.” |
| 460 | “confirming why equivariance should be stated strictly ...” | “Nine of 4,920 pooled predictions had tied maxima. None tied First with Second.” Nêu rõ đây là Qwen3-1.7B. |
| 468 | “wider ... broader generality” | “The test set covers 41 reviewers in a single product domain.” |
| 475, 505 | “pinned checkpoints”, “Because individual released scripts may vary locally” | “We used the following checkpoints.” / “We report the defaults in Appendices D and H of the SUDO paper.” Chỉ dùng “pinned” khi có revision. |

## 6. Đồng bộ EN–VI và thuật ngữ

Đối chiếu hai nguồn cho thấy các hàng điểm chính, dấu của chênh lệch, công thức và danh mục tham khảo tương ứng. Hai bản có thể cùng mắc một lỗi khoa học. Các chỗ dưới đây cần xử lý riêng ở bản dịch.

| Dòng VI | Điểm cần chỉnh | Cách viết đề xuất |
|---|---|---|
| 52, 72, 88, 96, 475 | “lịch sử chung”, “cùng lịch sử” | “Hai lịch sử được đồng bộ qua phép hoán đổi nhãn.” Nhãn có hướng được biểu diễn ngược nhau. |
| 52, 360, 366, 372, 383, 475, 477 | “giải mã một chiều” | “Giải mã theo thứ tự gốc” cho đối chứng cụ thể, “giải mã theo một thứ tự” khi nói chung. |
| 103, 117–119 | Palate thiếu *smoothness*. Aroma và taste dễ lẫn. | Appearance = ngoại quan. Aroma = mùi hương. Palate = cảm giác trong miệng, gồm độ đậm, kết cấu, độ mượt và cảm giác sủi bọt. Taste = hương vị và hậu vị. |
| 135–138 | Thiếu phạm vi “for the aspect” ở hai nhãn có hướng | “Xét riêng khía cạnh này, người viết thích sản phẩm trong bài đánh giá thứ nhất/thứ hai hơn.” |
| 148, 154, 169 | “làm mất nghĩa tiền huấn luyện”, “ba lớp active”, “trọng số dương” | Bỏ nhận định chưa kiểm chứng. Dùng “ba lớp so sánh” và “trọng số của lớp dương”. |
| 175, 180 | “việc học sinh các đoạn giải thích dài”, thiếu ý *learned* | “Mô-đun phụ được huấn luyện để xác định các cụm từ liên quan.” / “Vectơ nhúng của từng khía cạnh được học trong quá trình huấn luyện.” |
| 220 | “415 người viết độc lập” | “415 người viết khác nhau. Các tập huấn luyện, xác thực và kiểm thử không có người viết chung.” |
| 346, 383, 386 | Chiều hiệu mơ hồ, lặp dấu âm | “Lấy Macro-F1 của mô hình đầy đủ trừ Macro-F1 của từng biến thể trước khi làm tròn.” Viết “giảm 0.50 điểm”. |
| 388, 437, 468, 470 | “phân tích sâu”, “lỗi rò rỉ biên”, “cân đo cường độ” | “Thảo luận và phân tích lỗi”, “lỗi nhầm giữa Missing và các nhãn so sánh”, “so sánh mức độ đánh giá”. |
| 477, 482 | “dịch tỷ lệ ... về 282.0 so với 264.3”, “giữ nguyên chiều ưu tiên” | Gọi 282.0 và 264.3 là số đếm trung bình. Nêu rõ đổi First ↔ Second để giữ nguyên sản phẩm được ưu tiên. |
| 492, 517, 537 | “mã phiên bản cố định”, thiếu “unique”, “500 warmup” | “Tên checkpoint”, “một vị trí khớp liên tiếp duy nhất sau chuẩn hóa”, “500 bước warmup”. |

**Prompt và hình.** Giữ nguyên tiếng Anh của system prompt và user prompt đã chạy. Hai dòng mô tả chỗ chèn văn bản được dịch trong bản VI. Làm rõ đây là chỗ giữ chỗ, không phải hai prompt khác ngôn ngữ. Cần kiểm tra hình riêng khi được phép, nhất là cách ghi logit, hướng mũi tên và nhãn đưa lại vào từng nhánh. Hai reviewer không xem tệp hình.

## 7. Những nhận định nên giữ, hạ mức hoặc bỏ

| Giữ | Hạ mức hoặc bỏ |
|---|---|
| Điểm Macro-F1 và Micro-F1, độ lệch chuẩn, chiều hiệu, thiết lập đã báo cáo. | Tuyên bố “vượt trội” hoặc “tương đương” khi chỉ có chênh trung bình. Phân biệt so sánh toàn hệ thống với đối chứng cùng backbone. |
| Đồng bộ từng bước và điều kiện toán học của phép đảo. | Khẳng định đầu ra luôn đối xứng tuyệt đối, không có mâu thuẫn, hoặc điểm tăng riêng nhờ lockstep. |
| Khác biệt về nhóm lỗi khi thêm giám sát đoạn trích. | Khẳng định teacher tìm đúng bằng chứng, mô hình đã học giải thích, hoặc bằng chứng đạt trần. |
| Phạm vi một miền, giới hạn về nhãn và chất lượng định vị chưa đo. | Suy đoán rằng SUDO mơ hồ đến một mức định lượng cụ thể. Không tuyên bố thiếu tài liệu ở nguồn gốc nếu chưa tra cứu lại. |
| Tên đúng của từng model được đánh giá và thiết lập gốc trong phụ lục. | Danh sách dài các hướng đã bỏ, lịch sử thử tham số, số hiệu run và kế hoạch chạy tiếp trong phần chính. |
| Câu chữ khớp protocol thật, kể cả khi cần chỉ ra khác biệt với baseline. | Sửa nội dung prompt lịch sử, đổi tên model dựa vào suy đoán, hoặc bỏ điều kiện so sánh quan trọng để tránh bị phản biện. |

## 8. Đề xuất cho TODO, chưa ghi vào file gốc

Phần này do người tổng hợp lập sau hai vòng. Đánh dấu **mới**, **mở rộng** hoặc **đã có** để tránh tạo việc trùng. Ưu tiên phản ánh rủi ro đối với bài hiện tại, không thay đổi thứ tự chạy trong TODO.

### P0 — Cần kiểm tra trước khi chốt số liệu và phương pháp

- [ ] **Mới · Nguồn baseline và nhãn SUDO.** Dò từng ô baseline với bảng gốc, đặc biệt hàng Qwen3-4B, số lần chạy của từng nhóm, cách tính Micro, tên phiên bản model, giới hạn 880 token và các mặc định ở phụ lục. Xác nhận nhãn được tạo bởi ai và căn cứ nào cho phép gọi là sở thích người viết. Ghi nguồn, bảng và dòng, ưu tiên bản xuất bản chính thức nếu có. Không tự suy từ repo hoặc tên thương mại.
- [ ] **Mới · Tính lại bảng từ số liệu chưa làm tròn.** Phân biệt gộp số đếm với trung bình độ đo từng lần chạy. Kiểm tra Missing F1 của Qwen3-0.6B, tổng lỗi Llama, tỷ trọng theo biến thể và chiều hiệu. Ghi định nghĩa ngay trong chú thích. Lưu bảng đối chiếu sai lệch nếu có.
- [ ] **Mới · Protocol của các đối chứng.** Xác nhận vị trí tính CE, mặt nạ tiền tố, teacher forcing, mẫu số khi lấy trung bình, hệ số tương đối với loss span, quy trình chọn checkpoint và decoder validation. Nêu rõ mức nào dùng cùng checkpoint và mức nào huấn luyện riêng. Nếu thiếu bằng chứng, chỉ so kết quả các cấu hình.
- [ ] **Mở rộng P0.3 · Teacher và đoạn trích.** Xác minh chuỗi “ChatGPT Sol 6.1 (Reasoning High)” bằng ID, thời điểm, prompt, dữ liệu cung cấp cho teacher, việc có dùng nhãn chuẩn hay không và tiêu chí hậu kiểm. Làm rõ chọn 1,660 cặp, 1,655 cặp có ít nhất một đơn vị căn chỉnh được, 9,713 đơn vị hợp lệ, nhóm tham chiếu của ngưỡng 0.05 và cách xử lý đoạn trống. Các số này mô tả độ phủ, không đo chất lượng.
- [ ] **Mới · Chi tiết tái lập.** Ghi revision checkpoint và tokenizer nếu còn lưu. Kiểm tra tuyên bố trọng số mirror giống hệt, ngày trong chat template, thiết lập thinking từng model, điều kiện một token có khoảng trắng đầu. Đối chiếu prompt thực tế với hai chỉ dẫn “Return the first line exactly as” và “illustrate the format”. Xác nhận BCE cân bằng áp dụng độ dịch ở đâu, hệ số chuẩn hóa, trường hợp không có token nền và hệ số chung của loss.

### P1 — Có thể cải thiện bằng phân tích hoặc suy luận bổ sung

- [ ] **Mới · Bất định theo người viết.** Nếu còn dự đoán và ID người viết, lấy mẫu bootstrap ghép cặp theo 41 người viết, giữ mọi cặp và bốn khía cạnh của mỗi người được lấy mẫu. Dùng cùng mẫu cho hai cấu hình, tính lại Macro-F1 trong từng lượt rồi lấy trung bình chênh lệch. Báo khoảng bất định theo người viết tách khỏi biến thiên theo seed. Không xem 4,920 lượt dự đoán là 4,920 quan sát độc lập.
- [ ] **Mở rộng P1 về thứ tự · Đồng bộ lịch sử.** Báo số bước hợp lệ, số hòa trước và sau gộp, quy tắc phá hòa và tỷ lệ vi phạm sau khi đảo đầu vào thực tế. Với cùng checkpoint và ngân sách hai nhánh, so gộp sau hai lượt tự hồi quy độc lập với gộp đồng bộ từng bước. Đối chứng này giúp đánh giá lợi ích riêng của đồng bộ. Nếu thiếu logit hoặc checkpoint, ghi rõ phần chưa đo.
- [ ] **Mở rộng P0.3 và P2 · Đánh giá thủ công.** Dùng mẫu kiểm tra span và lỗi Same ↔ có hướng đã có trong TODO. Chốt tiêu chí trước khi đọc, phân biệt thiếu thông tin, chưa rõ ưu tiên và đảo hướng. Nếu có hai người đánh giá, ghi đồng thuận trước khi hòa giải. Mẫu chỉ gồm lỗi không đại diện cho toàn test.
- [ ] **Mới · Bổ sung tỷ lệ có điều kiện.** Từ ma trận chưa làm tròn, báo xác suất đoán có hướng khi nhãn là Same, đoán Same khi nhãn có hướng và đảo hướng trực tiếp. Dùng đúng mẫu số theo hàng.

### P2 — Chỉ ưu tiên huấn luyện nếu cần mở rộng kết luận

| Câu hỏi cần trả lời | Đối chứng | Đối chiếu TODO hiện có |
|---|---|---|
| Hai bước của RQ1 có lặp lại trên mô hình khác không? | CE phẳng bốn nhãn trên Llama-3.2-1B-Instruct và Qwen3-0.6B. | Đã có P0.1. Nếu có ngân sách huấn luyện, ưu tiên hai đối chứng này. |
| Toàn bộ phương pháp hơn tinh chỉnh chuẩn trên cùng backbone bao nhiêu? | CE ở vị trí nhãn, không span, giải mã thứ tự gốc. Ưu tiên Qwen3-1.7B nếu đây là tuyên bố chính. | Đã có đối chứng tương tự ở P0.1 và P0.2. |
| Tác động đến từ đúng nội dung đoạn trích hay từ việc thêm nhiệm vụ phụ? | Đoạn ngẫu nhiên khớp độ dài, số mẫu, hệ số, hoặc hoán đổi khía cạnh. | Đã có P2. Cần thiết nếu muốn tuyên bố cơ chế nhân quả về evidence. |
| Có thể tách hai trọng số hay hiệu ứng độ dài không? | Đối chứng từng hệ số, đối chứng giới hạn đầu vào tương ứng. | Đã có P1 và P2. Chỉ cần nếu giữ tuyên bố riêng về các yếu tố này. |

**Chưa cần mở rộng mặc định.** Kế hoạch tăng số seed đã có trong TODO. Có thể làm sau khi kiểm tra protocol. Không cần thêm thí nghiệm cho các hướng đã bỏ nếu bản thảo không sử dụng chúng để lập luận.

## 9. Checklist tác giả duyệt

- [ ] Duyệt thông điệp về tính nhất quán và lỗi Same, giữ span như một phân tích thực nghiệm.
- [ ] Chọn abstract và kết luận ở mục 4, quyết định có giữ T5-large trong abstract hay để ở Results.
- [ ] Chốt cách viết loss hai trường hợp, định nghĩa từng mẫu số và điều kiện đối xứng.
- [ ] Đối chiếu các mục P0 trước khi cho phép sửa số liệu hoặc khẳng định về protocol.
- [ ] Chọn mức tuyên bố cần bảo vệ trước khi dành thêm ngân sách huấn luyện.
- [ ] Khi cho phép chỉnh TeX, áp dụng song song EN–VI và kiểm tra bản dựng hai cột, hình, bảng, tham chiếu và tràn dòng.

**Kết luận cuối.** Bản thảo có thể kể một câu chuyện khoa học rõ ràng với kết quả hiện có. Trọng tâm là phép đảo nhãn được bảo đảm trong điều kiện cụ thể, hiệu ứng Macro-F1 thay đổi theo mô hình và một nhóm lỗi lặp lại trên cả ba backbone. Phần còn thiếu cấp thiết nhất là xác minh nguồn và quy trình đo.
