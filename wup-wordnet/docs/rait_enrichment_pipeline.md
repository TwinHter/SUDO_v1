# Báo cáo pipeline RAIT Enrichment

## 1. Tổng quan

Pipeline mới được cài đặt trong `wup-wordnet/notebooks/rait/rait-enrichment.ipynb`. Nó giữ nguyên kiến trúc RAIT, LoRA fine-tuning và phần diagnostics của notebook `llm-sudo-rait-2-diagnosis-31-05.ipynb`, đồng thời bổ sung cơ chế enrichment theo `wup-wordnet/notebooks/phuoc/phuoc-code-22-07.ipynb`.

Mục tiêu của enrichment là tìm các danh từ trong hai review có quan hệ ngữ nghĩa với bốn aspect `appearance`, `aroma`, `palate`, `taste`, sau đó chèn trực tiếp các từ tìm được vào prompt. Model vì vậy nhận được thêm gợi ý về những từ trong review có khả năng thuộc từng aspect.

Luồng tổng quát:

```text
RAIT JSON sample
    |
    +-- Retrieved examples: review1_context_k + review2_context_k
    |
    +-- Actual input: review1_input + review2_input
    |
    v
spaCy tokenization + POS tagging
    |
    v
WordNet Wu–Palmer matching với seed của từng aspect
    |
    v
Enriched aspect-word blocks
    |
    v
System prompt + default examples + enriched RAIT examples + enriched actual input
    |
    v
Tokenization và mask prompt tokens
    |
    v
Qwen2.5-1.5B-Instruct + LoRA fine-tuning
    |
    v
JSON generation -> parsing -> metrics + diagnostics
```

## 2. Dữ liệu đầu vào

Cell cấu hình khai báo ba file RAIT:

- Train: `train_rait_multi.json`
- Validation: `val_rait_multi.json`
- Test: `test_rait_multi.json`

Luồng train hiện tại trực tiếp nạp train và validation. `test_file` mới chỉ được khai báo để dùng cho thí nghiệm sau, chưa được gọi trong `train_model()` hoặc cell chạy cuối.

Mỗi sample chính gồm:

- `review1_input`, `review2_input`: cặp review cần dự đoán.
- `target_label`: nhãn của cặp review chính.
- `review1_context_k`, `review2_context_k`: cặp review truy hồi thứ `k` dùng làm few-shot example.
- `target_label_k`: nhãn của example truy hồi thứ `k`.

Pipeline lấy tối đa `config.num_examples` example truy hồi. Review trong context được giới hạn theo số ký tự bằng `config.max_review_len`; review chính không bị cắt ở bước tạo prompt nhưng toàn bộ chuỗi vẫn bị giới hạn bởi `config.max_length` khi tokenize.

## 3. Từ điển miền và seed theo aspect

Pipeline mới không còn sinh seed trực tiếp từ chuỗi definition. Ba cấu trúc có thể chỉnh trong `TrainingConfig` được dùng:

| Aspect | Exact domain terms | WuP seeds |
|---|---|---|
| Appearance | color, hue, clarity, opacity, foam, head, lacing | color, hue, clarity, opacity |
| Aroma | aroma, odor, scent, fragrance, bouquet | aroma, odor, scent, fragrance, bouquet |
| Palate | mouthfeel, carbonation, texture, viscosity, body | mouthfeel, carbonation, texture, viscosity, body |
| Taste | taste, sweetness, bitterness, sourness, saltiness, aftertaste | taste, sweetness, bitterness, sourness, saltiness, aftertaste |

Exact terms được validate để bảo đảm không có từ nào thuộc đồng thời hai aspect. Ngoài ra, blocklist miền beer loại các từ chung như `beer`, `brew`, `ale`, `lager`, `batch`, `review`, `approval`, `hint`, `tasting`, `suds` trước khi chúng có thể trở thành evidence.

## 4. Enrichment bằng spaCy và WordNet

### 4.1 Phân tích review

Mỗi cặp review được đưa qua `en_core_web_sm`. Parser và NER bị tắt vì pipeline chỉ cần token, lemma và POS tag. Mặc định chỉ xét token có POS là `NOUN` hoặc `PROPN`. Token được spaCy đánh dấu là stopword bị loại trước khi thực hiện bất kỳ phép tính Wu–Palmer nào.

### 4.2 Chính sách ba tầng

Với mỗi token hợp lệ:

1. Lấy surface form và lemma, chuyển về chữ thường.
2. Nếu surface hoặc lemma nằm trong blocklist, loại ngay và không gọi WordNet.
3. Nếu surface hoặc lemma nằm trong exact domain terms, map trực tiếp vào aspect sở hữu duy nhất với điểm `1.0`, sau đó dừng xử lý token này.
4. Chỉ các từ không exact và không bị block mới được mở rộng bằng WuP.
5. Để giảm nhiễu đa nghĩa, WuP chỉ dùng noun synset đầu tiên (most-frequent sense) của candidate và seed, không lấy maximum trên mọi word sense như phiên bản trước.
6. Với mỗi aspect, lấy điểm cao nhất giữa candidate và các WuP seed của aspect đó.
7. Candidate chỉ được nhận nếu điểm aspect đích `>= enrichment_wup_threshold=0.8`, đồng thời điểm của tất cả aspect cạnh tranh `<= enrichment_cross_aspect_threshold=0.6`.

Nhờ exact mapping tách biệt, các từ miền rõ ràng như `head`, `lacing`, `mouthfeel`, `aftertaste` không bị cross-aspect WuP loại nhầm. Điều kiện hai ngưỡng chỉ áp dụng cho phần mở rộng semantic.

### 4.3 Hợp nhất hai review

Các từ tìm được từ Review 1 và Review 2 được hợp nhất theo từng aspect. Nếu cùng một từ xuất hiện nhiều lần, pipeline giữ điểm đích cao nhất. Evidence sau đó được xếp theo điểm WuP giảm dần, dùng thứ tự alphabet để phá hòa, và chỉ giữ tối đa `enrichment_max_evidence_per_aspect=5` từ cho mỗi aspect.

Ví dụ block enrichment được thêm vào prompt:

```text
### ENRICHED ASPECT WORDS FOUND IN THESE REVIEWS
- Appearance: color, foam, head
- Aroma: aroma, scent
- Palate: body, carbonation
- Taste: bitterness, aftertaste
```

Aspect không tìm thấy từ liên quan sẽ không được in. Nếu không tìm thấy từ nào cho cả bốn aspect, toàn bộ block enrichment được bỏ qua.

### 4.4 Cache

Pipeline cache hai cấp:

- Cache Wu–Palmer similarity của từng cặp từ.
- Cache toàn bộ enrichment block theo cặp review và cấu hình enrichment.

Điều này tránh tính lại WordNet cho cùng một example ở các epoch sau. Cache hiện dùng `maxsize=None`, vì vậy sẽ giữ kết quả trong RAM đến khi kernel kết thúc.

## 5. Cách enrichment được đưa vào RAIT prompt

Prompt hoàn chỉnh có thứ tự:

1. `SYSTEM_PROMPT`: định nghĩa nhiệm vụ, bốn aspect, luật so sánh và JSON schema.
2. Hai default examples cố định nếu `use_default_examples=True`.
3. Các retrieved examples từ RAIT.
4. Cặp review actual input.
5. Marker `OUTPUT:`.

Enrichment được tính riêng và chèn ngay sau mỗi cặp review của:

- Các retrieved examples.
- Actual input cần dự đoán.

Hai default examples cố định vẫn được giữ nguyên như notebook RAIT gốc và hiện không có enrichment block riêng.

Mẫu cấu trúc của một retrieved example:

```text
### EXAMPLE k
INPUT:
Review1:
"..."
Review2:
"..."
### ENRICHED ASPECT WORDS FOUND IN THESE REVIEWS
- Appearance: ...
- Aroma: ...
OUTPUT:
{
    "appearance": 1,
    "aroma": 0,
    "palate": null,
    "taste": -1
}
```

## 6. Nhãn và training sample

Nhãn gốc được chuẩn hóa thành JSON với bốn key bắt buộc:

- `1`: Review 1 tốt hơn.
- `-1`: Review 2 tốt hơn.
- `0`: hai review tương đương hoặc biểu đạt trung tính đối với aspect.
- `null`: một hoặc cả hai review không cung cấp đủ thông tin cho aspect. Trong phần metric nội bộ, `null` được biểu diễn bằng số `2`.

Chuỗi train là:

```text
[SYSTEM + EXAMPLES + ACTUAL INPUT + OUTPUT:] + [TARGET JSON + EOS]
```

Khi `mask_prompt_tokens=True`, token thuộc phần prompt được đặt label `-100`. Loss vì vậy chỉ được tính trên target JSON và EOS, không tính trên phần input.

## 7. Model và LoRA fine-tuning

Model mặc định là `Qwen/Qwen2.5-1.5B-Instruct`, được tải ở FP16 hoặc BF16 theo `config.bf16`.

LoRA được gắn vào:

- Attention projections: `q_proj`, `k_proj`, `v_proj`, `o_proj`.
- MLP projections: `gate_proj`, `up_proj`, `down_proj`.

Cấu hình mặc định:

| Nhóm | Giá trị chính |
|---|---|
| LoRA | `r=16`, `alpha=32`, `dropout=0.05` |
| Training | 3 epochs, batch size 1, eval batch size 1, gradient accumulation 16 |
| Optimization | learning rate `1e-4`, AdamW, weight decay `0.01` |
| Context | `max_length=3072`, truncation từ bên trái |
| Retrieval | 2 retrieved examples + 2 default examples |
| Enrichment | target threshold `0.8`, cross-aspect threshold `0.6`, top 5 evidence/aspect, bỏ stopword, POS `NOUN/PROPN` |
| Generation | tối đa 64 token mới, beam search 3 beams |

Model được evaluate và lưu theo epoch. Checkpoint có validation loss thấp nhất được nạp lại ở cuối quá trình.

## 8. Inference và đánh giá

Inference dùng left padding và beam search. Model phải sinh một JSON object có đúng bốn aspect. Output được parse về bốn nhãn; giá trị thiếu hoặc không parse được mặc định thành `null`/`2`.

Phần đánh giá giữ nguyên logic của notebook diagnosis:

- Micro precision, recall và F1 trên các class `-1`, `0`, `1`.
- Macro precision, recall và F1 theo class.
- Kết quả riêng cho từng aspect.
- Confusion matrix gồm cả `NULL`.
- NULL/comparable detection metrics.
- Exact match trên cả bốn aspect.
- Thống kê loại lỗi, token length, sample khó và file CSV/JSON diagnostics.

Sau khi train, validation luôn được đánh giá. Train set chỉ được inference toàn bộ nếu `run_inference=True`. Có thể bỏ qua train và chạy checkpoint có sẵn bằng `run_training=False` và `run_checkpoint_inference=True`.

## 9. Cell hyperparameter tập trung

Toàn bộ tham số có thể điều chỉnh được gom trong một cell `TrainingConfig`, chia thành các nhóm:

- Model.
- Đường dẫn dữ liệu.
- Prompt/retrieval.
- WordNet enrichment.
- LoRA.
- Training và precision.
- Generation/evaluation.
- Output/debug.

Để chạy một thí nghiệm mới, chỉ cần sửa object `config = TrainingConfig()` trong cell này; không cần tạo các cell `my_config0`, `my_config1`, ... như notebook cũ.

Các hyperparameter quan trọng nhất cho ablation enrichment:

```python
enrichment_enabled = True       # bật/tắt toàn bộ enrichment
enrichment_wup_threshold = 0.8  # độ chặt của semantic matching
enrichment_cross_aspect_threshold = 0.6
enrichment_max_evidence_per_aspect = 5
enrichment_pos_tags = ("NOUN", "PROPN")
enrichment_exact_terms = {...}     # map trực tiếp, disjoint giữa aspect
enrichment_wup_seeds = {...}       # seed cho semantic expansion
enrichment_blocklist = {...}       # loại trước exact/WuP
num_examples = 2                # số retrieved examples
use_default_examples = True
```

## 10. Điểm khác với hai notebook nguồn

So với notebook RAIT diagnosis:

- Thêm spaCy + WordNet Wu–Palmer enrichment.
- Enrich cả retrieved examples lẫn actual input.
- Cache enrichment để giảm chi phí qua nhiều epoch.
- Gom các cấu hình rải rác vào một `TrainingConfig` duy nhất.
- Bỏ các cell chạy nhiều cấu hình `my_config0` đến `my_config3`.

So với notebook của Phước:

- Giữ noun filtering và Wu–Palmer threshold, nhưng thêm exact domain mapping, blocklist và primary-sense restriction để giảm false positive.
- Chuyển từ T5 seq2seq sang Qwen causal LM + LoRA.
- Chuyển từ prompt một cặp review sang RAIT prompt có default examples và retrieved examples.
- Output chuyển thành JSON thay vì chuỗi `appearance X aroma X ...`.
- Thêm cache toàn bộ enrichment block để phù hợp với Dataset được đọc lại qua nhiều epoch.

## 11. Lưu ý và giới hạn hiện tại

- Wu–Palmer chỉ dùng noun synset, nên adjective mô tả như `bitter`, `smooth`, `cloudy` có thể bị bỏ qua nếu spaCy không gán chúng là noun/proper noun.
- Cross-aspect threshold có thể loại cả những từ hữu ích nhưng có nghĩa gần với nhiều aspect; cần theo dõi số evidence còn lại sau lọc.
- WordNet similarity phản ánh quan hệ taxonomy chung, không hoàn toàn đặc thù cho miền beer review; primary-sense restriction giảm nhưng không loại bỏ hoàn toàn vấn đề này.
- `maxsize=None` giúp cache nhanh nhưng có thể tiêu thụ nhiều RAM với dataset rất lớn.
- Enrichment làm prompt dài hơn và có thể tăng nguy cơ truncation khi dùng nhiều retrieved examples.
- Hai default examples cố định chưa được enrich; chỉ retrieved examples và actual input được enrich.
- Notebook đã được kiểm tra cấu trúc JSON và cú pháp Python nhưng cần chạy thực nghiệm trên Kaggle/GPU để đo thời gian, mức dùng RAM và thay đổi metric thực tế.

## 12. Tương thích PEFT và TorchAO trên Kaggle

Pipeline hiện tại fine-tune LoRA trên model FP16/BF16 thông thường và không sử dụng TorchAO quantization. Một số image Kaggle cài sẵn `torchao` cũ; khi `trl` kéo về PEFT mới, PEFT có thể phát hiện package này và báo lỗi phiên bản ngay lúc `get_peft_model()` inject adapter.

Cell dependency vì vậy chủ động gỡ package TorchAO tùy chọn trước khi import PEFT:

```bash
pip uninstall -y torchao
```

Cell import in phiên bản của `torch`, `transformers`, `peft`, `accelerate`, `bitsandbytes` và xác nhận `torchao` không được cài. Sau khi thay đổi dependency trong một session đã import PEFT, cần restart kernel rồi chạy notebook từ đầu để Python không giữ module cũ trong bộ nhớ.

## 13. Đề xuất thí nghiệm

Để đánh giá đóng góp thực sự của enrichment, nên giữ nguyên seed và data split rồi chạy ít nhất:

1. Baseline: `enrichment_enabled=False`.
2. Enrichment mặc định: threshold `0.8`.
3. Target threshold thấp hơn: `0.7` hoặc `0.75` để tăng recall của từ liên quan.
4. Target threshold cao hơn: `0.85` hoặc `0.9` để tăng precision.
5. Giữ target threshold `0.8` và thử cross-aspect threshold `0.5`, `0.6`, `0.7`.
6. So sánh top 3, top 5 và top 10 evidence/aspect.
7. So sánh độ dài prompt, tỷ lệ chạm `max_length`, thời gian mỗi epoch và F1 theo từng aspect.

Kết quả nên được so sánh đặc biệt ở `palate` và `appearance`, vì đây thường là các aspect ít từ mô tả trực tiếp hơn `taste` và `aroma`.
