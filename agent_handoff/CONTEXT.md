# SUDO — bài toán, phương pháp và hợp đồng tái lập

Tài liệu được đồng bộ từ session Gemini SUDO `1902a20a-7e43-4806-add6-4b3c258d4334`,
các quyết định người dùng đến step8224, source hiện tại và artifacts đến Run85.
Đợt đồng bộ này chỉ cập nhật handoff, không sửa paper/slide hoặc tạo thí nghiệm. Các quyết định mới bên dưới thay thế mô tả
Main sinh evidence trong bản handoff cũ; tên notebook/template cũ không tự đổi recipe.
Đọc cùng `README.md` trong folder này để tìm đúng file trong repo. Nội dung không
phụ thuộc lịch chạy hoặc máy cá nhân; nếu code hay quyết định thay đổi, đối chiếu
lại source và artifact của thí nghiệm đang xử lý.

## 1. Bài toán cần giải

Input là **hai beer reviews của cùng một người viết**. Model dự đoán quan hệ ưu tiên
của người đó giữa hai review, độc lập trên bốn khía cạnh. Đây là so sánh theo aspect,
không phải phân loại sentiment chung, dự đoán rating hay chọn review thắng toàn cục.

| Aspect | Nội dung cần đọc trong review |
|---|---|
| appearance | Màu sắc, độ trong, head/foam, lacing và diện mạo |
| aroma | Mùi, nose, hương ngửi được |
| palate | Mouthfeel, body, carbonation, độ mượt và texture |
| taste | Flavor, sweetness/bitterness, aftertaste, finish |

Mỗi aspect nhận một trong bốn nhãn:

| Nhãn evaluator | Token model | Ý nghĩa |
|---|---|---|
| R1 | ` First` | Review1 được ưu tiên hơn Review2 ở aspect đó |
| R2 | ` Second` | Review2 được ưu tiên hơn Review1 ở aspect đó |
| SAME | ` Same` | Cả hai có evidence cho aspect nhưng không có ưu tiên rõ ràng |
| MISSING | ` Missing` | Ít nhất một review thiếu evidence đủ để so sánh aspect |

`Same` không đồng nghĩa cả hai đều khen; cả hai đều chê nhưng không có khác biệt rõ
cũng có thể Same. Hai review cùng không nói tới aspect phải là Missing, không phải
Same. Không suy ra taste từ aroma hoặc chất lượng một aspect từ rating toàn bài.

Ví dụ minh hoạ, không phải mẫu dữ liệu huấn luyện:

```text
Review1: A wonderful floral aroma, but thin and watery in the mouth.
Review2: The aroma is faint and disappointing, but the mouthfeel is rich and creamy.
appearance= Missing aroma= First palate= Second taste= Missing
```

Thứ tự aspect cố định: **appearance → aroma → palate → taste**. Đảo thứ tự hai
review phải đổi First↔Second, còn Same/Missing giữ nguyên.

## 2. Gold data và định danh mẫu

Train/Val/Test có **3320/420/410 pairs**. Giữ nguyên splits, review texts, Gold và
mapping nhãn của pipeline; không tạo nhãn từ review Rate. Mỗi prepared pair có ID,
hai review, Gold của bốn aspect và sample hash; dùng các trường này để đối chiếu
artifact với dữ liệu nguồn thay vì chỉ so số lượng records.

Teacher phục vụ auxiliary supervision trên train. Gold labels vẫn là supervision
chính. Val dùng chọn checkpoint, Test dùng đánh giá sau selection. Không đưa Gold
hoặc Teacher evidence của query Val/Test vào model input. Không chọn lại checkpoint
hay hyperparams bằng Test. Khi phân tích lỗi/so sánh hai model, phải ghép đúng pair
IDs và samples; không giả định hai prediction files có cùng thứ tự dòng.

## 3. Teacher: sinh gì, bằng cách nào, dùng bản nào

### 3.1. Loại supervision

Teacher chạy **offline inference để trích evidence**, không fine-tune Teacher.
Student học từ target evidence dạng text cùng Gold labels. Main không nhận soft
logits của Teacher và không dùng KL distillation làm objective.

Corpus Main là **GPT0611 raw**, do người dùng sinh qua ChatGPT Web theo quy trình:

```text
train reviews + Gold
→ Phase1: trích evidence từng review/aspect
→ Phase2: audit chất lượng và consistency
→ export JSONL + manifest
→ Student importer revalidate và chọn subset auxiliary
```

Gold có thể xuất hiện trong prompt Teacher ở điều kiện `gold`; điều này khác với
việc đưa Gold vào input Student lúc đánh giá. Không tự xác định một commercial
model ID hoặc reasoning level nếu artifact không xác minh thông tin đó.

### 3.2. Trích evidence và audit

Phase1 xét từng review/aspect độc lập. Dùng source words/chunks thuộc đúng review,
giữ negation, intensity và scope; các chunks ngăn bằng `;`. Corpus GPT0611 dùng tối
đa **12 từ cho mỗi review/aspect**. Thiếu thông tin thì `NONE`; không bịa evidence,
paraphrase thành từ ngoài nguồn hoặc ép `NONE` chỉ để khớp quan hệ Gold.

**NONE và MISSING khác cấp độ:** NONE là thiếu evidence của một review tại một
aspect; MISSING là quan hệ của cả pair. Một pair Gold MISSING vẫn có thể có evidence
hợp lệ ở một phía. Không xoá evidence phía đó hoặc ép cả hai phía thành NONE.

Phase2 audit, không tự sửa lại Phase1 hay Gold. High trong quy trình GPT nghĩa là
tám phía review/aspect PASS; không đồng nghĩa mọi Gold-consistency audit đều phải
COMPATIBLE. Phân biệt groundedness/format checks với semantic correctness: quote
có trong nguồn chưa đủ chứng minh model hiểu đúng ưu tiên.

Phase1 tổ chức theo `id → aspects → review_1/review_2`; khi serialize cho Student,
evidence có bốn dòng theo đúng aspect order:

```text
appearance: Review 1: <chunks hoặc NONE> | Review 2: <chunks hoặc NONE>
aroma: Review 1: <chunks hoặc NONE> | Review 2: <chunks hoặc NONE>
palate: Review 1: <chunks hoặc NONE> | Review 2: <chunks hoặc NONE>
taste: Review 1: <chunks hoặc NONE> | Review 2: <chunks hoặc NONE>
```

Record export còn có identity/priority theo contract. Dùng importer hiện có để đọc
schema thực tế; không đổi format chỉ vì một ví dụ JSON hoặc một prompt cũ khác nó.
Request files, retry IDs và quality-review/rejected records là artifact vận hành,
không được coi trực tiếp là accepted Teacher training data.

### 3.3. Teacher Qwen và các corpus lịch sử

Các notebook trong `distillation/experiments/training/teacher/` sinh supervision bằng
Teacher Qwen, với các phiên bản Legacy/V2/V3/V4. V4 hỗ trợ `gold/no_gold`,
`evidence/explanation`, full hoặc hard requests. V4 có default word cap14 và High
strict cap12; không vì cùng tên V4 mà coi cùng prompt revision/P6 hoặc giống GPT0611.
Main hiện dùng GPT0611, không âm thầm thay bằng Qwen hay corpus K5-gated.

Khi sinh tiếp/merge Teacher, giữ model, prompt hash/revision, condition, label format,
output date và stable IDs. Resume dùng START_FROM/EXTRA_IDS/RETRY_IDS đúng settings;
merge chỉ các shards cùng identity, deduplicate, kiểm coverage/count/hash và ghi
manifest nguồn. Không sửa Gold/evidence để làm kết quả Student đẹp hơn.

### 3.4. Input chính xác để tái lập Main

Gold dataset: `nhphuoc/data-training`.
Teacher dataset: `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126` bản **raw**.

```text
DATASET_PATH:
/kaggle/input/datasets/nhphuoc/data-training

TEACHER_FULL_PATH:
/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl
```

Teacher SHA-256 tham chiếu của Main:
`91399d53ebc3ebc14d49a802783f92201673577d3ef750d397735ecdd1307b86`.

Alias `distillation/results/teacher/teacher-chatgpt-evidence-semantic-3320.jsonl`
đã được ghi nhận có hash
`60e5875b060c399e51ffa2492e29d0d1e6fe3f1ca2be1b9ae789ec8a641cd20e`, khác bản Main.
Không thay hai file chỉ vì cùng3320 records hoặc tên gần giống. Lấy đúng dataset và
đối chiếu checksum. Raw JSONL bị ignore nên clone Git không tự có Teacher data.

## 4. Chiến thuật Student đã chốt

### 4.1. Main hiện tại: Teacher span localization, không sinh evidence

Người dùng đã chốt **hướng localization cho paper** trong session Gemini. Ba phần
phương pháp là: Teacher span grounding, two-stage four-logit decision loss kết hợp
localization loss, và constrained symmetric inference. Cấu hình hiện dùng trong
`research/manuscripts/paper2_distillation/overleaf_draft.tex` là **Loc08, runs65/66/67**.

Input chỉ gồm instructions/định nghĩa nhãn và hai reviews, không có Teacher evidence,
Gold hoặc few-shot examples. Target chỉ có bốn nhãn, ví dụ format:

```text
appearance= First aroma= Second palate= Same taste= Missing
```

Teacher phrases được align vào token positions của review để tạo auxiliary span
targets cho một head bốn kênh theo aspect, dùng final hidden states và context của
cả pair. Gradient cập nhật head và LoRA chung. `EW=0`, `FTW=0`, `lambda_loc=0.8`,
`drop_trailing_text=True`: không gắn khối evidence vào chuỗi target. Lúc đánh giá,
chỉ dùng label decoder; localization head không tham gia quyết định nhãn.

**GoldOnly Clean** cũng chỉ nhận hai reviews và sinh bốn nhãn; K0/EW0/loc0. Một số
notebook vẫn yêu cầu mount Teacher để shared preparation đọc/hash/revalidate dữ liệu,
nhưng không có selected Teacher pairs hay Teacher supervision trong objective của
GoldOnly. Không nói Teacher file được đưa vào input model chỉ vì notebook attach nó.

### 4.1a. Phạm vi ablation đã chốt

Người dùng chỉ yêu cầu **Full Model và ablation bỏ từng một trong ba phương pháp**;
không mặc định thêm Vanilla SFT bỏ tất cả, tách thêm Flat4CE, hoặc chạy lại seed/recipe
đã có. Ba thành phần là: (1) Teacher span localization; (2) Two-Stage Four-Logit
objective; (3) Symmetric Inference. Vocab CE là đối chứng bỏ toàn bộ thành phần(2),
không phải objective của Full Model: CE trên full vocabulary tại bốn nhãn single-token,
mean bốn aspect, `3*L_vocab_ce + 0.8*L_loc`; pw/p_w không dùng trong nhánh này.
Constrained four-label inference vẫn giữ nguyên. Không gọi Vocab CE là Flat4CE.

Đối chứng hiện có: Qwen0.6B Full74–76, w/o localization59–61, w/o objective77–79;
Qwen1.7B Full65–67, w/o objective80–82, w/o localization53–55 **khác pw1.0**.
w/o symmetric inference dùng `original_only_prediction` của chính checkpoint Full,
không cần train thêm; không tự chọn checkpoint khác bằng Orig/Test.

**Run83–85 đã được người dùng đổi sang Llama Full**, thay cho đề xuất Qwen1.7B
GoldOnly pw0.9 trước đó. Không dùng lời review cũ để gọi83–85 là GoldOnly hoặc xóa
confound pw của53–55. Quyết định này được chốt ở Gemini step8165/8174, hiện khớp
notebooks và manifests đã chạy. Artifact/config là căn cứ cuối khi số run được tái dùng.

### 4.1b. Các recipe evidence lịch sử cần phân biệt

V3.9 Main cũ dùng Label-First và sinh evidence như auxiliary target trên subset K:

```text
appearance= First aroma= Second palate= Same taste= Missing
<EVIDENCE>
appearance: Review 1: ... | Review 2: ...
aroma: Review 1: ... | Review 2: ...
palate: Review 1: ... | Review 2: ...
taste: Review 1: ... | Review 2: ...
```

Target labels luôn lấy Gold. Mọi pair học Gold; chỉ subset K thêm marker/evidence.
Recipe cũ dùng mean CE theo bốn evidence lines với weights1/1/0.4/0.75.

**MainB+** (`evidence_loss_mode="content_token_mean"`, runs56–58, backbone0.6B)
vẫn sinh trailing evidence khi train, nhưng chỉ tính mean CE trên các giá trị
chunks/NONE, bỏ boilerplate khỏi evidence loss và không dùng aspect weights cứng.
FTW0 khiến boilerplate chuyển về nhóm-1 không góp gradient. Đây là objective khác
recipe cũ và khác Loc08; không gọi cả ba là cùng một ablation chỉ đổi seed.

Train dùng teacher forcing. Label slots nằm trước evidence nên causal attention
không nhìn thấy evidence ở phía sau khi dự đoán nhãn. Auxiliary evidence tác động
qua tham số chung; không được mô tả thành “đưa Teacher evidence vào label input”.
Inference dừng ở nhãn, không yêu cầu sinh evidence và không có retrieval/RAG.

### 4.2. Semantic one-token contract

`LABEL_ENCODING="1token_semantic"`: model dùng đúng các strings ` First`, ` Second`,
` Same`, ` Missing`, gồm leading space và đúng hoa/thường. Mỗi giá trị phải là một
token riêng với tokenizer đã pin. Không quay lại mã A/B/C/D, không mặc định các
strings R1/R2/SAME/MISSING cũng đều một token.

`clean_token_contract` kiểm token IDs và biên nối aspect prefix/nhãn/aspect kế tiếp.
Artifacts/evaluator ánh xạ token model về R1/R2/SAME/MISSING; hai cách biểu diễn có
vai trò khác nhau. Giữ cùng prompt/serialization train và inference.

Llama Full dùng `unsloth/Llama-3.2-1B-Instruct`, revision
`5a8abab4a5d6f164389b1079fb721cfab8d7126c`; token IDs tương ứng bốn nhãn là
`5629/10657/26823/36364`, tokenizer_size128256. Không dùng IDs của Qwen cho Llama.
`clean_prompt` giữ nhánh Qwen qua helper hiện tại, còn non-Qwen gọi
`apply_chat_template(..., date_string='26 Jul 2024')`, không truyền cờ Qwen-only
`enable_thinking=False`; ngày cố định tránh prompt/hash đổi theo ngày chạy.
Kết quả Llama Full kiểm tra chuyển sang backbone khác, chưa cô lập gain của từng
thành phần trên Llama vì chưa có các đối chứng tương ứng trong artifacts này.

### 4.3. Chọn auxiliary mà không tăng số Gold pairs

`EVIDENCE_PAIRS=1660`, chọn trên train bằng dynamic MILP, selection seed42 tách khỏi
training seed. Ưu tiên candidates High, cân bằng Gold marginals bốn aspect × bốn nhãn
để chênh phân bố giữa nhóm có/không evidence không vượt `max_gap=0.05` theo selector.
Đây không phải ép các lớp có số lượng bằng nhau. `allow_smaller_quota=False`: thiếu
quota khả thi phải báo lỗi thay vì tự giảm K hoặc thay split.

Mỗi epoch vẫn có3320 logical Gold pair records; không append selected pairs thành
một tập Gold examples lặp. Loc08 chỉ thêm span targets cho subset, không thêm text
target. Nhánh trailing evidence lịch sử mới nối evidence vào target của subset.
Budget pairs/updates giữ cố định không có nghĩa mọi recipe có cùng token compute.

### 4.4. Cấu hình Main localization trong paper

| Thành phần | Giá trị |
|---|---|
| Base Student | `Qwen/Qwen3-1.7B` |
| Model revision | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Adaptation | NF4 QLoRA, r16, alpha32, dropout0.05 |
| LoRA targets | q/k/v/o_proj và gate/up/down_proj |
| Train | 3epochs, LR2e-4, warmup0.03, weight_decay0.01 |
| Batch | T4×2 DDP, batch1×accum4 mỗi GPU = effective batch8 |
| Token limits | input2048, total2560; không tự truncate vượt giới hạn |
| Decision | `4logit`: Presence BCE + hard3-class active CE |
| Presence | pw=`presence_pos_weight`=0.9; p_w=`presence_weight`=0.5 |
| Loss weights | decision3.0, standalone format0, evidence0, localization0.8 |
| Localization | 4-channel head, dim128, head LR5e-4, rho0.1, mass_weight0.25, prior calibration ON |
| Localization reduction | `aspect_weights=None`: mean đều các nhóm review/aspect có aligned span hợp lệ |
| Train target | Chỉ nhãn; `drop_trailing_text=True` |
| TrainSwap | **OFF**, dùng thứ tự review gốc khi train |
| Lockstep Sym-TTA | **ON** lúc inference |
| K5 gating / LoRA soup | OFF / OFF |
| Ordinal soft / SAME margin | OFF / weight0 |
| Label smoothing | 0 |

Ở budget3320 pairs/batch8, có415 attempted optimizer updates/epoch,1245/3epochs.
Successful updates có thể thấp hơn nếu scaler skip; đọc artifact thay vì suy từ
settings. Không gọi NF4 training và merged FP16 evaluation là cùng numerical path.
Không thay hyperparams đã chốt hoặc trộn kết quả khác recipe mà không ghi rõ.

## 5. Loss: chính xác đang tối ưu gì

Với logits bốn nhãn z, đặt A={First,Second,Same}, a=1 nếu Gold active:

```text
q = sum_{c∈A} exp(z_c) / sum_{c∈A∪{Missing}} exp(z_c)
r_y = exp(z_y) / sum_{c∈A} exp(z_c)

ell_decision = p_w * [-pw*a*log(q) - (1-a)*log(1-q)] - a*log(r_y)
L_decision = mean ell_decision trên bốn aspect
L_Main_Loc08 = 3*L_decision + 0.8*L_loc
```

Hạng active-class CE bằng0 khi Gold Missing. Presence chia Active/Missing; active CE
phân biệt First/Second/Same. pw nhân positive Active term, p_w nhân toàn Presence
BCE. Với logits cố định, tăng pw tăng phạt bỏ sót gold Active; không bảo đảm FN sau
training giảm đơn điệu. Đây không phải differentiable F1 hay flat4-class CE.

`L_loc` chỉ áp dụng trên selected pairs và các nhóm `(review, aspect)` có span align
hợp lệ. `NONE`/alignment lỗi không biến thành một nhóm toàn negative. Với nhóm có
positive tokens P và background tokens B, score u và `s=sigmoid(u-log(rho))`:

```text
ell_loc = mean_P[-log(s)] + rho*mean_B[-log(1-s)]
          + 0.25*(logsumexp(u trên P∪B) - logsumexp(u trên P))
L_loc = mean ell_loc trên các nhóm hợp lệ của pair; bằng0 nếu không có nhóm
```

Background là weak/unlabeled, không phải mọi token ngoài quote đều chắc chắn không
liên quan. Nhóm không có background dùng positive BCE không dịch prior, mass term0.
`aspect_weights=None` không ép mỗi aspect đóng góp bằng nhau trên toàn corpus:
aspect có nhiều nhóm hợp lệ vẫn xuất hiện nhiều hơn. Main Loc08 không dùng các
weights evidence-line1/1/0.4/0.75 dù manifest còn giữ chúng làm trường cấu hình cũ.

Objective lịch sử: Main cũ `3*L_decision + 0.05*L_format + 0.5*L_evidence`;
NoFormat cũ bỏ term format; MainB+ dùng `3*L_decision + 0.5*L_evidence_content`;
GoldOnly Clean chỉ `3*L_decision`. Các reduction khác nhau nên EW/λ_loc bằng nhau
không có nghĩa gradient hoặc áp lực supervision bằng nhau.

Implementation lấy logits vị trí t−1 để dự đoán token t và tính decision trên đúng
bốn label logits. Masks/reductions của nhánh sinh evidence lịch sử:

- Nhóm -2: decision labels, reduce mean theo bốn aspect.
- Nhóm -1: standalone format-token CE; gồm token cấu trúc ngoài evidence lines.
- Nhóm0..3: evidence lines theo aspect. Mỗi nhóm lấy mean token CE, nhân aspect
  weight rồi lấy mean bốn nhóm; nhóm không có token đóng góp0.

Các term reduce độc lập nên nhãn không bị chìm trong hàng trăm evidence/format
tokens. Các hệ số là trọng số objective, không phải phần trăm token hay tổng loss.

Nếu gặp ablation “NoFormat”, hiểu là tắt **standalone format CE**, không phải xoá
mọi supervision cấu trúc. Evidence groups chứa cả dòng evidence và boilerplate;
prompt, target, teacher forcing và decoder vẫn giữ. FTW0 có thể vẫn log format CE
mà term đó không góp gradient. Bỏ format CE có thể đổi F1 qua tham số chung; không
có bảo đảm kết quả không đổi.

## 6. Inference, Sym-TTA và metric

### 6.1. Constrained autoregressive label decoding

Decoder đi lần lượt bốn aspect. Code nạp sẵn aspect name/dấu `=` rồi chấm bốn label
tokens; nhãn đã chọn trở thành context của aspect sau. Nó không dùng `generate()`
tự do để tự viết toàn bộ format. Vì vậy invalid_count=0 không chứng minh khả năng
free-form format generation, và label metrics không phải điểm chất lượng evidence.

### 6.2. Lockstep Sym-TTA

Có hai nhánh với (Review1,Review2) và (Review2,Review1). Ở mỗi aspect:

1. Lấy logits bốn nhãn ở cả hai nhánh.
2. Ánh xạ nhánh đảo về hệ quy chiếu nhánh gốc: First↔Second, Same/Missing giữ nguyên.
3. Lấy trung bình **raw logits**, chốt một nhãn chung.
4. Nạp nhãn chung vào lịch sử nhánh gốc; nạp nhãn đã swap vào nhánh đảo, rồi chuyển
   aspect kế tiếp.

Như vậy hai nhánh dùng lịch sử quyết định đồng bộ. Không mô tả thuật toán thành hai
chuỗi tự đoán độc lập rồi vote cuối hoặc arithmetic mean probabilities. TrainSwap
OFF chỉ tắt augmentation lúc train, không tắt cặp đảo lúc inference. Đối xứng không
tự chứng minh accuracy; tie-handling và số học hữu hạn cần theo implementation.

### 6.3. Selection và cách đọc điểm

Mỗi candidate checkpoint được đánh giá trên Val với cùng inference protocol. Chọn
Val Macro-Class F1 cao nhất; các candidate cách max không quá0.001 vào tie-band,
rồi ưu tiên Val Pair Exact cao hơn, sau đó epoch/candidate muộn hơn. Test dùng
checkpoint đã chọn, không chọn lại bằng Test. Main không dùng LoRA soup.

Metric chính là macro F1 của **R1/R2/SAME**. Gold Missing/pred Missing được loại khỏi
metric này; mismatch giữa Missing và nhãn active vẫn góp FP/FN. Pair Exact đòi đúng
cả bốn aspect, có tính Missing. Không thay bằng accuracy tính tất cả Missing,
micro F1 hoặc trung bình F1 bốn lớp mà vẫn gọi cùng metric chính.

Khi tổng hợp nhiều seed, chỉ gộp cùng phương pháp/hyperparams/data/selection protocol;
ghi mean±sample std, ddof1 và số seed. Dữ liệu reviewer có cấu trúc cụm: nhiều pair
không đồng nghĩa nhiều quan sát độc lập. Chênh nhỏ/một seed không tự chứng minh gain
ổn định hoặc ý nghĩa thống kê. Không chọn hyperparams dựa trên single best Test.

## 7. Kết quả tham chiếu và nơi tra cứu

Nguồn chính là `distillation/results/reports/SUMMARY_EXPERIMENT_RESULTS.md`;
audit chi tiết ở `distillation/results/reports/runs/`. Khi có kết quả mới, tra nguồn
này và manifests thay vì coi bảng context là leaderboard luôn mới.

Các nhóm chính đã có đủ seed42/123/2026, số dưới đây đọc từ manifests (sample std):

| Backbone / recipe | Runs | pw | Val F1 mean±std | Test F1 mean±std |
|---|---|---:|---:|---:|
| 1.7B Main cũ, FTW0.05/EW0.5, NoSwap | 40/41/38 | 0.9 | 0.6917±0.0067 | 0.6985±0.0109 |
| 1.7B trailing evidence NoFormat, EW0.5, NoSwap | 35/36/37 | 0.9 | 0.6943±0.0084 | 0.7003±0.0161 |
| 1.7B LDW3.5, NoFormat, EW0.5, NoSwap | 46/47/48 | 0.9 | 0.6887±0.0060 | 0.6911±0.0155 |
| 1.7B Main Clean, NoFormat, EW0.5, NoSwap | 50/51/52 | 1.0 | 0.6945±0.0163 | 0.6837±0.0044 |
| 1.7B GoldOnly Clean, NoFormat, NoSwap | 53/54/55 | 1.0 | 0.6921±0.0051 | 0.6929±0.0131 |
| 1.7B Loc03, EW0/FTW0, NoSwap | 62/63/64 | 0.9 | 0.6883±0.0101 | 0.6892±0.0132 |
| **1.7B Loc08 — Main paper, EW0/FTW0, NoSwap** | **65/66/67** | **0.9** | **0.6943±0.0191** | **0.6965±0.0095** |
| 0.6B MainB+ content CE, NoFormat, NoSwap | 56/57/58 | 0.9 | 0.6692±0.0091 | 0.6576±0.0066 |
| 0.6B GoldOnly Clean, NoFormat, NoSwap | 59/60/61 | 0.9 | 0.6563±0.0078 | 0.6608±0.0131 |
| 1.7B Loc08 K1200, NoSwap | 68/69/70 | 0.9 | 0.6894±0.0155 | 0.6944±0.0099 |
| 1.7B Loc15 K1660, NoSwap | 71/72/73 | 0.9 | 0.6927±0.0120 | 0.6979±0.0117 |
| 0.6B Loc08 Full, EW0/FTW0, NoSwap | 74/75/76 | 0.9 | 0.6571±0.0080 | 0.6634±0.0044 |
| 0.6B Loc08 Vocab CE, NoSwap | 77/78/79 | không dùng | 0.6662±0.0044 | 0.6535±0.0104 |
| 1.7B Loc08 Vocab CE, NoSwap | 80/81/82 | không dùng | 0.6819±0.0098 | 0.6802±0.0095 |
| Llama-3.2-1B Loc08 Full, NoSwap | 83/84/85 | 0.9 | 0.6764±0.0050 | 0.6735±0.0122 |

Tất cả các nhóm này giữ p_w0.5 trong settings; Vocab CE không sử dụng pw/p_w; không so backbone mà bỏ qua objective/pw khác nhau.
0.6B pin revision `c1899de289a04d12100db370d81485cdf75e47ca`, cùng budget3epochs.
Run49 là Main0.6B recipe cũ một seed. Run68–85 đã curate đủ; mỗi nhóm ba seed
phải ghép đúng model/objective/K/λ. Tra summary/manifests để biết coverage, không
suy trạng thái chỉ từ notebook. Loc08/K1660 vẫn là Main1.7B đã chốt trên Val;
Test Loc15 cao hơn không là lý do đổi Main sau khi xem Test.

Các giá trị pw0.5/0.7/0.9/1 thuộc **cùng họ Proposed method** trong report, nhưng
giữ nguyên cấu hình/seed của từng phép đo. Không chọn Test cao nhất của mỗi seed
giữa các pw để dựng mean; không gộp Swap/format/EW/localization/backbone khác nhau
thành ba lần lặp cùng recipe. Chọn cấu hình bằng Val, sau đó báo cáo Test của cấu
hình ấy. Bảng paper không cần cột Val; hồ sơ audit vẫn phải giữ Val selection.

Đối chứng lịch sử pw0.9/p_w0.5, Swap ON, cùng seed42/123/2026:

| Nhóm | TrainSwap của kết quả này | Val F1 mean±std | Test F1 mean±std | Test Exact mean±std |
|---|---|---:|---:|---:|
| Main K1660/EW0.5 | ON | 0.6943±0.0038 | 0.7009±0.0111 | 0.3724±0.0291 |
| GoldOnly K0/EW0 | ON | 0.6927±0.0045 | 0.6875±0.0049 | 0.3472±0.0075 |

Main tương ứng artifact runs20/26/34; GoldOnly33/31/32. Main−GoldOnly Test F1 trung
bình khoảng+1.33 điểm phần trăm, nhưng độ lớn thay đổi giữa seed. Run26 s123 đạt
Val0.6928/Test0.7128/Exact0.4049, là mốc single-seed đã ghi nhận, không là chứng minh
mọi gain ổn định. Không gán các số Swap ON này cho cấu hình đã chốt Swap OFF.

Bảng pw lịch sử có thể cho thứ hạng Val/Test khác nhau; pw0.9/p_w0.5 là cấu hình
người dùng đã chốt, không gọi là optimum toàn cục. Teacher tốt về groundedness
không tự bảo đảm Student tốt; khi so corpus phải xét quota, selected IDs, prompt,
seed, budget và numerical/evaluation protocol.

### 7.1. Diễn giải từ session Gemini và giới hạn bằng chứng

Evidence không mặc định tạo gain cộng dồn với decision loss và symmetric inference.
Ở0.6B, MainB+ hơn GoldOnly **+1.29 điểm phần trăm Val**, thắng cả ba seed; trên Test,
mean lại thấp hơn khoảng0.32 điểm. Hai mệnh đề khác split, phải giữ rõ.

Loc08 hơn GoldOnly Clean1.7B khoảng **+0.22 điểm Val / +0.36 điểm Test**, nhưng chỉ
thắng một trong ba seed trên Val và còn khác pw0.9 so với1.0. Đây là đối chứng có
confound, không đủ để quy mọi chênh lệch precision/recall cho localization. Các
ablation flat four-logit ở setup lịch sử một seed không thay cho đối chứng Loc08.
Loc08 Vocab CE nay đã đủ ba seed ở cả0.6B77–79 và1.7B80–82. Chênh lệch so các model cũ cũng không cô lập một thành phần.

Phân tích Gemini trên Val gợi ý lỗi còn lại tập trung vào Same↔First/Second và
các họ model có nhiều lỗi chồng lấp. Diễn giải “1.7B bão hòa”, “gradient interference”
hoặc “trần Bayes” chỉ là giả thuyết; agreement/lỗi chung và scalar loss không chứng
minh giới hạn tối ưu hay xung đột gradient. Không tự triển khai khuyến nghị tiếp theo
hoặc coi lời khuyên của subagent là quyết định mới của người dùng.

Trên0.6B Loc08, Vocab CE có Val cao hơn Full nhưng Test thấp hơn; Sym-TTA Full
cũng có thể thấp hơn Orig trên Test dù tốt hơn Val. Không gọi đảo chiều là “nhiễu
chắc chắn”, không khẳng định mọi thành phần đều tăng F1 trên mọi backbone/split.
Số Gemini từng báo VocabCE0.6B Val0.6664 khác selected-checkpoint mean0.6662:
Run79 chọnepoch2 theo Exact tie-break trong F1 band0.001, không lấyepoch3 chỉ vì F1
cao hơn. Dùng best/selection_metadata để tổng hợp, không max riêng từng metric.

### 7.2. Quy ước paper đã yêu cầu

Paper chính ở `research/manuscripts/paper2_distillation/overleaf_draft.tex`; paper1 để tham khảo ở
`research/manuscripts/paper1_wup_qa/paper1_wup_qa.tex`. Bản preview trong brain Gemini chỉ là bản
xem tiện, không phải dependency để agent ở máy khác làm việc.

Method trình bày ba phần nêu ở4.1, giải thích lý do chọn span grounding và loss,
không lặp dài dòng bài toán/hyperparams. Bảng chính/ablation dùng Macro Precision,
Recall, F1, Micro F1 và four-class slot Accuracy; bảng theo lớp dùng Support/P/R/F1.
Người dùng đã thay yêu cầu FP/FN trước đó bằng các metric này, đồng thời yêu cầu
bỏ luận điểm latency/tốc độ và giảm polarity/order flips khỏi trọng tâm đánh giá.
Phân tích lựa chọn/cải tiến dùng Val; Test chỉ báo cáo sau selection. Giữ các giới
hạn/confounds có ảnh hưởng diễn giải, không biến gain nhỏ thành kết luận mạnh.

Baseline prompting LLaMA3.2-3B/Qwen3-4B trong draft được trích từ SUDO gốc, không
phải runs mới của repo. Không gọi Teacher8B là baseline inference8B. Khi sửa citation
hoặc số từ paper ngoài, kiểm lại nguồn; draft không thay chứng cứ nguồn gốc.

Gemini báo đã đồng bộ bảy slide ngày18/12/2026 tại
https://docs.google.com/presentation/d/1-JKdqthJso203cCs6SrlyUd1TRy2oMG4RtrNXsoNjCY/edit
sang Loc08/labels-only/hai loss, không TrainSwap/format/evidence CE. Đây là provenance
trong session, chưa đọc lại nội dung live trong lần đồng bộ này. Paper local vẫn có
Block(b) lịch sử một seed và footnote GoldOnly pw1.0; không mặc định paper/slide đã
nhận kết quả80–85 chỉ vì artifacts/report đã đủ. Không tự sửa tài liệu external.

## 8. Tái lập và làm việc từ máy khác

Clone repo và đọc README/AGENTS. Source/notebook/docs/curated metadata nằm trên Git;
datasets, detailed predictions, raw Teacher outputs và weights có thể chỉ ở
Kaggle/local/Drive. Không hiểu file bị ignore là file đã mất hoặc không cần để tái lập.
Không dùng đường dẫn `/Users/...` của máy cũ. Thiết lập runtime từ notebook đang dùng,
không lấy requirements của một baseline khác làm môi trường chuẩn cho Main.

Để tái lập Main paper, dùng notebook Loc08 trong `best_student/wave15_6_loc_runs/`
(Run65/66/67), không lấy template `Full_Kaggle` cũ làm Loc08. Bật GPU T4×2 và
Internet, attach hai datasets đã nêu. Notebook chứa runtime cần thiết và settings;
không cần upload thư mục resources hay checkpoint cũ khi train mới từ base model.
Máy không có CUDA có thể đọc/sửa source và kiểm tra tĩnh; không phải môi trường
đã xác minh cho NF4/DDP training. Một GPU phải điều chỉnh accumulation để giữ budget
và ghi rõ môi trường; không âm thầm đổi protocol của một comparison.

Để đánh giá lại checkpoint, lấy đúng adapter/tokenizer/config từ Drive qua
`distillation/docs/DRIVE_COLAB_INDEX.md`, kiểm checksum, base model/revision và label
contract. Không tải toàn bộ weights lên Git. Dùng folder Drive đã có khi được giao
upload. Theo yêu cầu người dùng, upload chỉ dựa vào trạng thái thành công và Drive ID
làm receipt: không tải ngược, không thêm bước kiểm chứng sau upload. Chỉ xoá local
khi đã được giao và upload thành công. Run80–85 áp quy tắc mới; receipts các đợt trước
có thể ghi verification khác. Checkpoint binaries của các run đã offload, tra Drive
index và receipts18/12 Wave16–17/Wave18; metadata/metrics/predictions vẫn giữ local.

Khi thay code, sửa shared module và builder tương ứng, chỉ regenerate notebook thuộc
nhiệm vụ. Không rebuild cả lịch sử để áp recipe mới. `build_best_student.py` còn cần
parent notebook V3.8 và shared helpers; không xoá parent chỉ vì tên cũ. Giữ terminal
`remember_worker_cell` capture đúng và kiểm code được export cho worker, không chỉ
cell hiển thị. Model/tokenizer/data/selection/loss/prompt/source identity tham gia
provenance/cache key; cấu hình khác cần output/cache phù hợp, không tái dùng job cũ.

Khi nhận artifact, stage tạm rồi kiểm status, IDs/samples, contract, hashes và
checkpoint selection. Giữ best theo Val cùng metrics/predictions/provenance. Run
thành công cập nhật cả summary và báo cáo chi tiết; failed/partial chỉ ghi báo cáo
chi tiết. Chỉ dọn bản download sau khi bản curate đủ và được xác minh.

Các nhánh aspect-wise, WUP/WordNet, baseline ngoài distillation và dedicated RAG đã
local-only/ignored; lịch sử source khôi phục được qua manifest trong reports/runs/.
Baseline V3.1 New, báo cáo kết quả và shared helpers vẫn là tài liệu đối chiếu.
Không sửa Legacy, Gold hoặc corpus Teacher lịch sử ngoài phạm vi nhiệm vụ.

Không chuyển API keys, token, cookies, private keys, `.env*` hoặc bộ nhớ riêng chứa
thông tin cá nhân sang agent khác. Người nhận tự có quyền dataset/Drive và cấu hình
secret qua môi trường của họ. Tuân thủ AGENTS: không chạy tests nếu chưa được yêu cầu
rõ ràng; không tự launch training, commit/push, gửi tin hoặc xoá artifact từ một ví
dụ trong context. Context mô tả phương pháp, không cấp quyền thao tác ngoài nhiệm vụ.
