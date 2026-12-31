# SUDO · Nhận xét và đề xuất sửa bản thảo

Tài liệu để tác giả duyệt trước khi sửa [bản thảo tiếng Anh](overleaf_draft.tex). Số liệu bao gồm các đối chứng Qwen3-1.7B mới hoàn thành ở Wave 19. Các đoạn tiếng Anh dưới đây là đề xuất biên tập.

## 1. Những quyết định cần duyệt

- [ ] Đặt câu hỏi trung tâm về cách học và giải mã bốn nhãn khi hai review có thể đề cập đến những khía cạnh khác nhau.
- [ ] Đưa lỗi phân biệt `Same` với `First` hoặc `Second` lên Abstract và Discussion. Đây là loại lỗi chiếm 71,4–72,7% tổng số lỗi trên cả ba backbone.
- [ ] Giữ hai đóng góp phương pháp chính gồm hàm mất mát trên bốn nhãn và giải mã đối xứng theo từng khía cạnh.
- [ ] Giữ định vị đoạn bằng chứng như một thí nghiệm phụ. Thay hàng Gold-only cũ bằng đối chứng cùng trọng số và thêm CE bốn lớp.
- [ ] Bỏ baseline WordNet nội bộ cùng các nhận xét phụ thuộc vào nó. Dùng T5 của nhóm tác giả SUDO làm mốc so sánh hệ thống.
- [ ] Chuyển seed, bảng siêu tham số, quy tắc chọn checkpoint chi tiết và quy trình lấy mẫu sang phụ lục.

**Câu hỏi dẫn dắt bài báo** — Khi hai review cùng đề cập đến một khía cạnh, mô hình gặp khó ở việc xác định sản phẩm nào được ưa thích hay ở việc quyết định liệu người viết có thể hiện ưu tiên rõ ràng hay không?

## 2. Phát hiện chính về lỗi dự đoán

Mỗi mô hình dự đoán bốn nhãn cho mỗi cặp review. Bảng dưới gộp số lỗi của ba lần huấn luyện trên cùng tập test. Mẫu số là tổng số **dự đoán sai**, gồm cả lỗi liên quan đến `Missing`. Một cặp review có thể đóng góp nhiều lỗi.

| Backbone | Tổng lỗi | Same ↔ First/Second | First ↔ Second |
|---|---:|---:|---:|
| Qwen3-0.6B | 1.248 | 907 (72,68%) | 54 (4,33%) |
| Llama-3.2-1B-Instruct | 1.187 | 853 (71,86%) | 44 (3,71%) |
| Qwen3-1.7B | 1.138 | 813 (71,44%) | 28 (2,46%) |

Ở Qwen3-1.7B, nếu chỉ xét những lỗi mà cả nhãn đúng và dự đoán đều thuộc ba lớp được chấm, `Same` xuất hiện trong 813/841 lỗi (96,67%). Nên dùng tỷ lệ 71,44% ở phần chính để người đọc có mẫu số thống nhất giữa các mô hình.

Tỷ trọng lỗi `Same` ↔ nhãn có hướng trên Qwen3-1.7B cũng gần nhau giữa các cấu hình. CE toàn từ vựng đạt 71,79%, CE bốn nhãn 71,71%, Gold-only 71,88% và Full 71,44%. Số lỗi tuyệt đối tương ứng là 855, 834, 851 và 813. Tỷ trọng gần nhau vẫn có thể đi kèm mức giảm số lỗi thực tế.

**Cách diễn giải.** Các mô hình thường nhầm việc có hay không có ưu tiên rõ ràng. Việc đoán ngược hoàn toàn bên được ưu tiên ít gặp hơn. Phân bố này mô tả các hệ thống đã đánh giá trên SUDO. Muốn ước lượng trần hiệu năng còn cần dữ liệu về độ đồng thuận của người gán nhãn hoặc kết quả của người đọc trên cùng giao thức.

**Ví dụ thay thế cho phần Further Analysis.** Cặp test số 153, đánh số từ 0, có hai đoạn về ngoại quan là “Nice dark brew, with a decent head” và “an excellent color, which is a dark garnet”. Gold là `Same`, còn cả ba lần huấn luyện Full Qwen3-1.7B đều chọn `Second`. Trường hợp này minh họa khoảng cách giữa hai lời khen và một kết luận ưu tiên. Khi đưa vào bài, nên cho người đọc đủ ngữ cảnh và tránh suy đoán động cơ của mô hình từ riêng từ “excellent”.

> Across the three backbones, 71.4–72.7% of errors involved confusion between a directional preference and Same. Direct reversals of the preferred item accounted for 2.5–4.3%. This pattern also appeared across the training objectives evaluated on Qwen3-1.7B.

## 3. Đối chứng mới và phạm vi kết luận

### 3.1. Bảng thay cho ablation Qwen3-1.7B

Điểm là Test Macro-F1 trên thang 100, trung bình ± độ lệch chuẩn mẫu. Δ tính bằng **Full trừ phương án đối chứng** trên số liệu chưa làm tròn. Khoảng 95% được tính bằng bootstrap ghép cặp theo người viết review.

| Phương án | Macro-F1 | Δ (điểm) | Khoảng 95% của Δ |
|---|---:|---:|---:|
| Full | 69,65 ± 0,95 | — | — |
| CE toàn từ vựng | 68,02 ± 0,95 | +1,63 | [+0,53, +2,77] |
| CE bốn nhãn | 68,94 ± 1,30 | +0,72 | [−0,44, +1,88] |
| Gold-only, bỏ định vị span | 68,52 ± 1,22 | +1,14 | [−0,09, +2,42] |
| Chỉ giải mã thứ tự gốc | 69,20 ± 0,53 | +0,46 | [−0,62, +1,58] |

Chỉ cần một bảng này trong thân bài. Các cột Precision, Recall, Accuracy, kết quả từng lần huấn luyện và chi tiết bootstrap có thể đưa xuống phụ lục. Xóa các câu ở phần Ablation và Limitations nói rằng còn thiếu hai đối chứng đã hoàn thành.

### 3.2. Đóng góp của hàm mất mát

Với mỗi khía cạnh, hệ thống phải phân biệt trường hợp thiếu đề cập với ba quan hệ còn lại. Khi cả hai review đề cập đến khía cạnh đó, hệ thống tiếp tục phân biệt hai hướng ưu tiên và `Same`. Cách phân rã xác suất này cho phép điều chỉnh trọng số của hai quyết định trong cùng phân phối bốn nhãn.

CE toàn từ vựng và CE bốn nhãn cùng tính loss tại bốn vị trí quyết định. Khác biệt đầu tiên là tập logit dùng trong mẫu số softmax. Bước tiếp theo áp dụng trọng số cho quyết định về sự hiện diện của khía cạnh.

| Phép so sánh | Δ Macro-F1 | Khoảng 95% |
|---|---:|---:|
| CE bốn nhãn − CE toàn từ vựng | +0,92 | [−0,27, +2,09] |
| Full − CE bốn nhãn | +0,72 | [−0,44, +1,88] |
| Full − CE toàn từ vựng | +1,63 | [+0,53, +2,77] |

Kết luận có căn cứ nhất là hiệu quả của **hai thay đổi kết hợp**. Tác dụng riêng của mỗi thay đổi còn bất định. Các phép so sánh trên cũng chưa xác định được tương tác giữa hai thay đổi.

> On Qwen3-1.7B, the weighted four-label objective improved Macro-F1 by 1.63 points over full-vocabulary cross-entropy. The unweighted four-class objective achieved an intermediate score of 68.94. The paired intervals for the two individual changes both included zero.

### 3.3. Có nên giữ teacher span localization?

**Đề xuất giữ một đoạn phân tích phụ.** Nhãn của một cặp review cho biết quan hệ giữa hai sản phẩm. Span bổ sung vị trí các cụm từ liên quan trong từng review. Một phía vẫn có thể chứa bằng chứng hữu ích ngay cả khi nhãn của cặp là `Missing`. Đó là lý do hợp lý để thử thêm giám sát ở mức token.

| Loại lỗi trung bình trên 1.640 vị trí test | Qwen3-1.7B Gold-only | Qwen3-1.7B Full | Qwen3-0.6B Gold-only | Qwen3-0.6B Full |
|---|---:|---:|---:|---:|
| Missing → một trong ba nhãn còn lại | 58,3 | 48,7 | 50,0 | 62,3 |
| Một trong ba nhãn còn lại → Missing | 43,0 | 50,3 | 45,3 | 33,3 |
| Same ↔ First/Second | 283,7 | 271,0 | 308,3 | 302,3 |
| First ↔ Second | 9,7 | 9,3 | 13,3 | 18,0 |

Ở 1.7B, Full ít đưa ra kết luận khi gold là `Missing`, đồng thời bỏ sót nhiều trường hợp có nhãn so sánh hơn. Tổng số lỗi qua ranh giới `Missing` giảm từ 101,3 xuống 99,0. Ở 0.6B, hai loại lỗi chuyển dịch theo chiều ngược lại. Hiệu ứng Macro-F1 trên 0.6B là +0,26 điểm với khoảng 95% [−0,89, +1,45].

Điểm đáng thảo luận là sự khác nhau giữa **tìm được mô tả liên quan** và **suy ra sở thích từ hai mô tả**. Các thí nghiệm hiện có đo tác động của việc thêm giám sát span lên nhãn cuối. Để kết luận về chất lượng định vị trên dữ liệu mới cần span được đánh giá độc lập trên tập giữ lại. Chuyển chẩn đoán recall và score gap trên train xuống phụ lục hoặc lược bỏ.

> On Qwen3-1.7B, span supervision reduced the number of comparisons predicted for gold Missing cases but increased the number of missed comparisons. The pattern reversed on Qwen3-0.6B. The effect of span supervision on this decision therefore varied across the two backbones.

### 3.4. Giải mã đối xứng giải quyết vấn đề gì?

Đảo hai review phải đổi `First` và `Second`, đồng thời giữ `Same` và `Missing`. Một lựa chọn khác nhau ở khía cạnh đầu sẽ thay đổi lịch sử dùng cho khía cạnh sau. Cơ chế lockstep gộp điểm sau khi ánh xạ nhãn về cùng thứ tự, rồi đưa cùng một quyết định vào cả hai lịch sử theo thứ tự tương ứng.

| Backbone | Hai nhánh bất đồng trước khi gộp | Tỷ lệ |
|---|---:|---:|
| Qwen3-0.6B | 729 / 4.912 | 14,84% |
| Llama-3.2-1B-Instruct | 626 / 4.907 | 12,76% |
| Qwen3-1.7B | 673 / 4.900 | 13,73% |

Mẫu số gồm các vị trí có cực đại duy nhất ở cả hai nhánh. So sánh argmax của `z_12` với `z_21_mapped` khi các quyết định trước đã đồng bộ. Đo bất đồng giữa hai chuỗi giải mã độc lập sẽ cần cho mỗi nhánh tự xây dựng toàn bộ lịch sử.

Với phép tính xác định và cực đại duy nhất, đổi thứ tự đầu vào làm hoán vị đầu ra theo đúng ánh xạ nhãn ở từng bước. Trên Qwen3-1.7B, 9/4.920 vị trí có đồng hạng ở cực đại sau gộp, đều giữa `Same` và một nhãn có hướng. Đây là số vị trí hòa điểm. Để báo tỷ lệ vi phạm thực tế cần so sánh trực tiếp đầu ra sau khi đảo đầu vào.

Giữ chứng minh ngắn và giải thích chi phí duy trì hai lịch sử cùng hai KV-cache. Chỉ cần báo chênh lệch F1 trong bảng. Dùng thuật ngữ *order equivariance* cho tính chất hoán vị nhãn.

## 4. Chuẩn hóa định nghĩa và công thức

### Nhãn và khía cạnh

| Nhãn | Mã SUDO | Diễn giải |
|---|---|---|
| First | +1 | Người viết ưu tiên sản phẩm thứ nhất ở khía cạnh đang xét. |
| Second | −1 | Người viết ưu tiên sản phẩm thứ hai. |
| Same | 0 | Cả hai review đều đề cập khía cạnh này, nhưng mô tả tương tự hoặc chưa xác lập được hướng ưu tiên. |
| Missing | null | Ít nhất một review không đề cập khía cạnh này. |

Nên dùng định nghĩa của bộ dữ liệu ở phần Problem Formulation. Cụm *insufficient evidence* trong bản thảo có thể bao trùm cả trường hợp hai mô tả đều hiện diện nhưng khó so sánh. [SUDO, §3.1.2](https://arxiv.org/pdf/2601.13575#page=3)

| Khía cạnh | Mô tả ngắn cho người đọc |
|---|---|
| Appearance | Ngoại quan, màu sắc, độ trong, bọt bia |
| Aroma | Mùi và các nốt hương cảm nhận bằng khứu giác |
| Palate | Cảm giác trong miệng, độ đậm thân bia, kết cấu, độ sủi |
| Taste | Vị, độ ngọt, đắng và hậu vị |

### Ký hiệu gợi ý

Gọi $x=(r_1,r_2)$, $h_a=(x,y_{<a})$, $\mathcal C=\{\mathrm{First},\mathrm{Second},\mathrm{Same}\}$ và $\mathcal Y=\mathcal C\cup\{\mathrm{Missing}\}$. Trong huấn luyện, lịch sử dùng nhãn gold. Khi giải mã, lịch sử dùng dự đoán trước đó. Đặt $q_a=P(y_a\in\mathcal C\mid h_a)$ và $p_{a,c}=P(y_a=c\mid y_a\in\mathcal C,h_a)$ cho $c\in\mathcal C$. Cả hai xác suất đều suy ra từ cùng bốn logits.

$$
\ell_a =
\begin{cases}
-\alpha\log(1-q_a), & y_a=\mathrm{Missing},\\
-\alpha\beta\log q_a-\log p_{a,y_a}, & y_a\in\mathcal C.
\end{cases}
$$

Dạng từng trường hợp tránh tham chiếu đến xác suất có điều kiện tại `Missing`. Hai hệ số $\alpha=p_w$ và $\beta=w_{\mathrm{pos}}$ đều bằng 1 sẽ cho CE bốn lớp. Dùng ký hiệu nhất quán giữa hình và phần mô tả, đồng thời phân biệt $\alpha$ của loss với hệ số LoRA trong phụ lục.

**Metrics.** Gộp số đếm của bốn khía cạnh trước khi tính F1 từng lớp. Macro-F1 là trung bình F1 trên ba lớp trong $\mathcal C$. Dự đoán đúng `Missing` không cộng TP. Nhầm một lớp được chấm thành `Missing` tạo FN cho lớp gold. Chiều ngược lại tạo FP cho lớp dự đoán. Accuracy xét cả bốn lớp. Bảng phân bố nhãn và ba tập reviewer trong bản thảo khớp CSV.

### Hình phương pháp

Trong [Figure 1](fig_method_overview.pdf), đổi “Decision Head” thành “Four label logits from the LM head”, đổi “Prior Gold Labels” thành “Previous gold labels during teacher forcing” và đổi “Sync both KV-caches” thành “Update both decoding histories”. Mỗi nhánh có cache riêng. Head định vị span chỉ dùng khi train.

## 5. Baseline và tài liệu tham khảo

| Baseline do tác giả SUDO báo cáo | Macro-F1 |
|---|---:|
| FastText + SVM, toàn pipeline | 51,05 |
| Fine-tuned BART | 55,72 |
| Fine-tuned T5 | 57,33 |
| Llama-3.2-3B-Instruct, few-shot | 27,24 |
| Qwen3-4B-Instruct, few-shot | 29,49 |

Số liệu khớp [Bảng 3](https://arxiv.org/pdf/2601.13575#page=7) và [Bảng 4](https://arxiv.org/pdf/2601.13575#page=10). Bảng 3 ghi trung bình mười lần chạy. Đề xuất dùng Macro-F1 làm cột chung. Hai Micro-F1 few-shot công bố vượt cận trên tính theo trung bình điều hòa của precision và recall trung bình. Nếu trích lại, ghi rõ nguồn và giữ nguyên giá trị công bố.

Đưa cấu hình mặc định do tác giả báo cáo vào phụ lục. Tác giả dùng BART-large và T5-large với giới hạn đầu vào 880 token. Cấu hình chung gồm AdamW, LR $2\times10^{-4}$, weight decay 0,01, batch 4, tích lũy gradient 4 bước, tối đa 15 epoch, warmup 500 bước, giảm LR tuyến tính và early stopping với patience 5. Prompt few-shot gồm ba ví dụ. Một số notebook phát hành có cấu hình riêng, vì vậy cần ghi phạm vi của các giá trị mặc định. [SUDO, Phụ lục D](https://arxiv.org/pdf/2601.13575#page=12) · [Hình 10–11](https://arxiv.org/pdf/2601.13575#page=14)

Chênh lệch 12,32 điểm so với T5 là so sánh hai hệ thống hoàn chỉnh. Muốn đánh giá đóng góp của một thành phần, dùng các đối chứng cùng backbone ở mục 3.

**Các chỉnh sửa thư mục tài liệu tham khảo**

- Thay bản arXiv của Zheng et al. bằng [NeurIPS 2023](https://doi.org/10.52202/075280-2020).
- Bổ sung [QLoRA, NeurIPS 2023](https://doi.org/10.52202/075280-0441) khi mô tả backbone NF4 4-bit lúc huấn luyện và ghi rõ đánh giá sau khi gộp adapter ở FP16.
- Dẫn [Meta Llama 3.2 Model Card](https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/MODEL_CARD.md) và [Qwen3-1.7B Model Card](https://huggingface.co/Qwen/Qwen3-1.7B) cho phiên bản cụ thể.
- Bổ sung trang 8003–8017 cho [Hsieh et al., Findings of ACL 2023](https://aclanthology.org/2023.findings-acl.507/). Giữ nguồn chính thức về [hierarchical cross-entropy](https://openaccess.thecvf.com/content_CVPR_2020/html/Bertinetto_Making_Better_Mistakes_Leveraging_Class_Hierarchies_With_Deep_Networks_CVPR_2020_paper.html) và [gộp điểm theo thứ tự trình bày](https://aclanthology.org/2024.acl-long.511/).
- Giữ [SUDO trên arXiv](https://arxiv.org/abs/2601.13575) vì chưa xác minh được bản kỷ yếu chính thức.

## 6. Cách sửa từng phần

| Phần | Đề xuất |
|---|---|
| Abstract | Một kết quả chính, một so sánh cùng backbone và một phát hiện về lỗi. |
| Introduction | Dẫn bằng ví dụ, đặt câu hỏi về việc xác định hướng ưu tiên và tính nhất quán khi đảo review. |
| Related Work | Giải thích quan hệ với khai thác ý kiến so sánh, phân cấp nhãn, rationale và thiên lệch vị trí. |
| Methodology | Định nghĩa nhãn trước. Nêu vấn đề mỗi thành phần giải quyết trước khi đưa công thức. |
| Experimental Setup | Giữ split, metric, baseline, nguyên tắc chọn checkpoint bằng validation và cách tổng hợp kết quả. |
| Results | Bảng chính, ablation cùng cấu hình và khoảng bất định. Lược các câu đọc lại từng ô. |
| Discussion | Dẫn bằng lỗi liên quan đến Same. Phân tích hai chiều lỗi Missing và bất đồng giữa hai thứ tự. |
| Conclusion | Giới hạn kết luận trong miền review bia, 41 reviewer test và các backbone đã đánh giá. |
| Appendix | Đặt chi tiết tái lập ở đây, gồm cả cấu hình baseline, prompt, seed và bootstrap. |

**Nhận xét từ hai vòng phản biện.** Vòng đầu chỉ đọc bản thảo, reviewer đặt vấn đề về cách quy mức tăng cho loss phân cấp, đối chứng span và thiếu số đo bất đồng. Vòng hai xem xét các phân tích bổ sung, reviewer đề nghị nhấn mạnh bằng chứng cho hiệu ứng kết hợp, phân biệt bất đồng có lịch sử đồng bộ với hai lượt chạy độc lập, và đối chiếu cấu trúc lỗi giữa các biến thể.

## 7. Abstract đề xuất

> Inferring preferences from separate reviews requires a model to determine whether both texts discuss an aspect and whether their descriptions favor either item. We study this problem on SUDO, a benchmark of beer reviews paired by reviewer. We predict one of four labels for each aspect and use a hierarchical objective to weight aspect availability and conditional preference separately. We also examine whether training on teacher-selected text spans helps the model identify supported comparisons. During inference, a symmetric decoder combines scores from both review orders and feeds each decision back into both histories. Qwen3-1.7B achieves 69.65 Macro-F1, exceeding the fine-tuned T5 baseline reported on SUDO by 12.32 points. On the same backbone, the weighted four-label objective improves Macro-F1 by 1.63 points over full-vocabulary cross-entropy. Across three backbones, 71.4–72.7% of errors involve distinguishing a directional preference from no clear preference.

## Phụ lục nội bộ · Nguồn số liệu và cách tái lập

Các mã run dưới đây giúp tác giả đối chiếu số liệu khi sửa bảng. [Báo cáo tổng hợp](../../../distillation/results/reports/SUMMARY_EXPERIMENT_RESULTS.md) · [Manifest và prediction](../../../distillation/results/student/) · [Implementation](../../../distillation/experiments/resources/student_label_first_clean.py)

| Hệ thống | Full | CE toàn từ vựng | CE bốn nhãn | Gold-only cùng trọng số |
|---|---|---|---|---|
| Qwen3-1.7B | 65–67 | 80–82 | 86–88 | 89–91 |
| Qwen3-0.6B | 74–76 | 77–79 | — | 59–61 |
| Llama-3.2-1B-Instruct | 83–85 | — | — | — |

- Các nhóm theo thứ tự seed 42, 123, 2026. Kết quả original-only lấy từ cùng checkpoint Full, mỗi lượt giải mã tự xây dựng lịch sử riêng.
- Chọn các checkpoint cách Macro-F1 validation cao nhất tối đa 0,001 trên thang 0–1. Ưu tiên exact match cao hơn, sau đó ưu tiên epoch muộn hơn. Quy tắc này thực sự được dùng ở Run81 và Run89.
- Đối chiếu `id`, `sample_hash` và gold với CSV test. Mỗi reviewer đóng góp 10 cặp × 4 khía cạnh. Mỗi lần lấy mẫu lại 41 reviewer có hoàn lại, cùng chỉ số cho các hệ thống và seed. Tính lại Macro-F1 gộp theo từng mô hình, rồi lấy trung bình chênh lệch ghép cặp.
- Sử dụng 20.000 mẫu với NumPy `default_rng(42).integers(0, 41, size=(20000, 41))`. Thứ tự reviewer theo lần xuất hiện đầu tiên trong CSV. Lấy phân vị 2,5% và 97,5%. Khoảng này phản ánh lấy mẫu reviewer với các mô hình đã train được giữ cố định, chưa hiệu chỉnh nhiều phép so sánh.
- Teacher tạo span trên tập train, có quyền truy cập nhãn train trong quy trình kiểm tra. Ghi rõ giới hạn lưu vết phiên bản ChatGPT và tham số sinh. Biện pháp hỗ trợ tái lập là cung cấp prompt, tiêu chí audit và định danh tập span được sử dụng.
