# SUDO — bài toán, phương pháp và hợp đồng tái lập

Tài liệu phương pháp và dữ liệu được đối chiếu với source/manifests ngày12/12/2026.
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

### 4.1. Label-First + auxiliary evidence

Main là **V3.9 Best Student Label-First**. Input chỉ gồm system instructions và hai
reviews. Target luôn bắt đầu bằng dòng nhãn của bốn aspect. Ví dụ format:

```text
appearance= First aroma= Second palate= Same taste= Missing
<EVIDENCE>
appearance: Review 1: ... | Review 2: ...
aroma: Review 1: ... | Review 2: ...
palate: Review 1: ... | Review 2: ...
taste: Review 1: ... | Review 2: ...
```

Các nhãn trên chỉ minh hoạ format; target thực lấy Gold. Mọi train pair học Gold;
chỉ subset K có Teacher evidence mới thêm marker và khối evidence. GoldOnly là đối
chứng cùng Gold task nhưng K0/EW0, target không có khối evidence.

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

### 4.3. Chọn auxiliary mà không tăng số Gold pairs

`EVIDENCE_PAIRS=1660`, chọn trên train bằng dynamic MILP, selection seed42 tách khỏi
training seed. Ưu tiên candidates High, cân bằng Gold marginals bốn aspect × bốn nhãn
để chênh phân bố giữa nhóm có/không evidence không vượt `max_gap=0.05` theo selector.
Đây không phải ép các lớp có số lượng bằng nhau. `allow_smaller_quota=False`: thiếu
quota khả thi phải báo lỗi thay vì tự giảm K hoặc thay split.

Mỗi epoch vẫn có3320 logical Gold pair records. Gắn thêm evidence vào target của
subset, không append chúng thành một tập Gold examples lặp. Điều này kiểm soát số
pairs/optimizer updates; nhiều evidence tokens vẫn làm compute khác GoldOnly.

### 4.4. Cấu hình chuẩn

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
| Loss weights | decision3.0, standalone format0.05, evidence0.5 |
| Evidence aspect weights | appearance1.0, aroma1.0, palate0.4, taste0.75 |
| TrainSwap | **OFF**, dùng thứ tự review gốc khi train |
| Lockstep Sym-TTA | **ON** lúc inference |
| K5 gating / LoRA soup | OFF / OFF |
| Ordinal soft / SAME margin | OFF / weight0 |
| Localization / label smoothing | weight0 / 0 |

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
L = 3*L_decision + 0.05*L_format + 0.5*L_evidence
```

Hạng active-class CE bằng0 khi Gold Missing. Presence chia Active/Missing; active CE
phân biệt First/Second/Same. pw nhân positive Active term, p_w nhân toàn Presence
BCE. Với logits cố định, tăng pw tăng phạt bỏ sót gold Active; không bảo đảm FN sau
training giảm đơn điệu. Đây không phải differentiable F1 hay flat4-class CE.

Implementation lấy logits vị trí t−1 để dự đoán token t và tính decision trên đúng
bốn label logits. Masks/reductions tách theo nhóm:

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

Đối chứng lịch sử pw0.9/p_w0.5 cùng seed42/123/2026:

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

## 8. Tái lập và làm việc từ máy khác

Clone repo và đọc README/AGENTS. Source/notebook/docs/curated metadata nằm trên Git;
datasets, detailed predictions, raw Teacher outputs và weights có thể chỉ ở
Kaggle/local/Drive. Không hiểu file bị ignore là file đã mất hoặc không cần để tái lập.
Không dùng đường dẫn `/Users/...` của máy cũ. Thiết lập runtime từ notebook đang dùng,
không lấy requirements của một baseline khác làm môi trường chuẩn cho Main.

Để train trên Kaggle, import Main notebook trong `best_student/`, bật GPU T4×2 và
Internet, attach hai datasets đã nêu. Notebook chứa runtime cần thiết và settings;
không cần upload thư mục resources hay checkpoint cũ khi train mới từ base model.
Máy không có CUDA có thể đọc/sửa source và kiểm tra tĩnh; không phải môi trường
đã xác minh cho NF4/DDP training. Một GPU phải điều chỉnh accumulation để giữ budget
và ghi rõ môi trường; không âm thầm đổi protocol của một comparison.

Để đánh giá lại checkpoint, lấy đúng adapter/tokenizer/config từ Drive qua
`distillation/docs/DRIVE_COLAB_INDEX.md`, kiểm checksum, base model/revision và label
contract. Không tải toàn bộ weights lên Git. Dùng folder Drive đã có khi được giao
upload; chỉ prune local sau khi bản remote đã được xác minh.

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
