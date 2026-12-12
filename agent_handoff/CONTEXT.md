# Context SUDO — 12/12/2026

## 1. Bài toán và cấu hình đã chốt

So sánh hai beer reviews của cùng người viết theo appearance → aroma → palate → taste.
Train/Val/Test = 3320/420/410 pairs; bảo toàn Gold/splits, không dùng review Rate làm nhãn.

Main **V3.9 Best Student Label-First**, Qwen3-1.7B revision
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`: NF4 QLoRA r16/alpha32/dropout0.05,
3epochs, LR2e-4, T4×2 DDP, batch1×accum4 mỗi GPU = effective batch8.

- Model target: ` First / Second / Same / Missing` có leading space; evaluator dùng
  `R1/R2/SAME/MISSING`. Missing khi ít nhất một review thiếu evidence cho aspect.
- **pw=0.9, p_w=0.5; TrainSwap OFF; Lockstep Sym-TTA ON.** Không mở lại grid pw/p_w.
- Main: K1660 Teacher pairs, selection seed42; LDW3/FTW0.05/EW0.5.
  K5, Soup, ordinal soft targets, SAME margin, localization, label smoothing OFF.
- Loss = `3*decision + 0.05*format_CE + 0.5*evidence_CE`. Decision là Presence BCE
  cộng hard3-class CE khi Gold active. pw nhân positive Active term; p_w nhân toàn
  Presence BCE. Active gồm First/Second/Same. Evidence aspect weights1/1/0.4/0.75.
- Label-First target bắt đầu bằng `appearance= First aroma= Second palate= Same taste= Missing`
  (chỉ ví dụ format); K selected pairs mới thêm `<EVIDENCE>` và bốn dòng evidence phía sau.
  GoldOnly vẫn học Gold labels, khác ở K0/EW0 nên không có evidence target.
- Inference chỉ nhận reviews. Sym-TTA ánh xạ First↔Second của nhánh đảo, trung bình
  raw logits từng aspect, chốt một nhãn rồi nạp nhãn tương ứng vào cả hai lịch sử.
- Chọn best bằng Val Macro-Class F1, tie-band0.001 rồi Val Exact/later epoch;
  Test chạy sau selection. F1 trên R1/R2/SAME, loại Missing/Missing; mismatch vẫn góp
  FP/FN. Pair Exact đòi đúng đủ4 nhãn, gồm Missing. Không chọn lại config bằng Test.

## 2. Context sinh dữ liệu Teacher

**Teacher là offline inference tạo supervision, không phải fine-tune Teacher.**
Chỉ dùng train reviews/Gold cho corpus train; không đưa Gold hoặc Teacher evidence
của Val/Test vào input Student khi đánh giá.

**Corpus Main dùng: GPT0611 raw**, do người dùng sinh qua ChatGPT Web:
`reviews + Gold → Phase1 trích evidence → Phase2 audit → export JSONL cho Student`.
Phase1 xử lý từng review/aspect độc lập, giữ negation/intensity/scope; dùng từ/chunks
có trong đúng review, ngăn chunks bằng `;`, tối đa12 từ/review/aspect; thiếu thì NONE.
Không bịa evidence hoặc ép NONE để khớp Gold. Phase2 audit chất lượng và consistency,
không sửa Phase1 hay Gold. Không tự gán một commercial model ID/reasoning level khi
artifact không xác minh thông tin đó.

Phase1 có cấu trúc `id → aspects → review_1/review_2`; export evidence thành bốn dòng:

```text
appearance: Review 1: <chunks hoặc NONE> | Review 2: <chunks hoặc NONE>
aroma: Review 1: <chunks hoặc NONE> | Review 2: <chunks hoặc NONE>
palate: Review 1: <chunks hoặc NONE> | Review 2: <chunks hoặc NONE>
taste: Review 1: <chunks hoặc NONE> | Review 2: <chunks hoặc NONE>
```

High của quy trình GPT được xác định khi tám phía review/aspect PASS, không đồng
nghĩa mọi Gold-consistency audit đều COMPATIBLE. Student revalidate hard checks,
chọn balanced High-priority K1660; không coi quality-review/retry/request shards là
accepted training data. Cap guard importer14 không cho phép tự viết lại corpus12 từ.

**Teacher Qwen lịch sử** có notebooks V2/V3/V4 trong `training/teacher/`;
V4 hỗ trợ `gold/no_gold`, `evidence/explanation`, full hoặc hard requests.
V4 default cap14, High strict cap12; phải kiểm actual prompt revision/hash, không
coi mọi notebook V4 là cùng P6 hay giống GPT0611. Resume giữ model/prompt/condition/
format/OUTPUT_DATE; START_FROM/EXTRA_IDS/RETRY_IDS theo settings. Merge chỉ các shard
cùng identity, deduplicate theo ID, kiểm counts/coverage/hash và giữ manifest.
Không sửa Gold hay “repair” evidence để làm kết quả đẹp hơn.

**Nguồn dữ liệu hiện tại** trên Kaggle:

```text
/kaggle/input/datasets/nhphuoc/data-training
/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl
```

Attach `nhphuoc/data-training` và `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126`
bản raw; không đổi sang k5gated. Teacher SHA-256 Main đã dùng:
`91399d53ebc3ebc14d49a802783f92201673577d3ef750d397735ecdd1307b86`.

Lưu ý: alias local `distillation/results/teacher/teacher-chatgpt-evidence-semantic-3320.jsonl`
có hash `60e5875b060c399e51ffa2492e29d0d1e6fe3f1ca2be1b9ae789ec8a641cd20e`,
khác input Main. File dated0611 hiện không có trong repo local tại snapshot này;
lấy đúng dataset Kaggle khi cần tái lập, không thay alias chỉ vì cùng3320 records.
Chi tiết Phase1/2 đầy đủ còn trong hồ sơ local
`distillation/results/reports/stuffs/gpt-teacher-review/REVIEW_BRIEF.md` (ignored;
người nhận clone mới không tự có). Dùng phần mô tả ở đây để hiểu quy trình hiện tại.

## 3. Kết quả và việc tiếp theo

Main/GoldOnly lịch sử pw0.9/p_w0.5 đã đủ seed42/123/2026 nhưng **TrainSwap ON**:

| Seed | Main run / Val / Test | GoldOnly run / Val / Test |
|---:|---|---|
| 42 | 20 / 0.6914 / 0.6908 | 33 / 0.6969 / 0.6903 |
| 123 | 26 / 0.6928 / 0.7128 | 31 / 0.6879 / 0.6819 |
| 2026 | 34 / 0.6986 / 0.6990 | 32 / 0.6933 / 0.6904 |

Test mean±sample std: Main0.7009±0.0111, GoldOnly0.6875±0.0049.
Lợi ích evidence khác giữa seed; không kết luận gain ổn định hay evidence vô ích.
Không gán kết quả Swap ON cho recipe NoSwap mới, hoặc gộp khác hyperparams thành
multi-seed robustness. Cùng Gold pairs/updates không đồng nghĩa cùng token compute.

**Wave9 Run35–40 đã chuẩn bị/review tĩnh, chưa có kết quả GPU**:

| Runs | Seed | Nội dung |
|---|---|---|
| 35/36/37 | 42/123/2026 | NoSwap, bỏ riêng standalone format CE (FTW0), EW0.5 |
| 38/40 | 2026/42 | Main NoSwap, FTW0.05/EW0.5 |
| 39 | 2026 | NoSwap, thử EW1; đối chứng Run38, không đổi quota K |

NoFormat giữ prompt/target/teacher-forcing/decoder; evidence-line CE vẫn gồm
boilerplate. Không gọi là bỏ mọi format supervision. Decoder nạp sẵn aspect prefixes
và chấm4 tokens; Invalid0 không chứng minh model free-generate đúng format.
Bỏ FTW vẫn có thể đổi F1 vì chung tham số LoRA.

Tiếp theo: thu kết quả Wave9 khi người dùng gửi link; Main NoSwap seed123 còn thiếu;
GoldOnly NoSwap ba seed còn thiếu. Mẫu GoldOnly Colab seed2026 đã chuẩn bị, chưa
hoàn tất training. Ưu tiên đủ ablation1.7B trước scaling0.6B. EW1 chỉ là thử nghiệm.

## 4. Vận hành và nơi cập nhật

Kết quả thành công phải cập nhật **SUMMARY_EXPERIMENT_RESULTS.md + báo cáo runs/**;
failed/partial chỉ ghi runs/. Download vào staging, audit identity/IDs/hashes,
curate metrics/predictions/provenance và best checkpoint theo Val; chỉ dọn staging
sau xác minh. Download-only không tự bao gồm sửa code/rebuild notebook.

Đã offload22 checkpoint Run13–34, đủ242 adapter/tokenizer/config files vào Drive
folder có sẵn `SUDO/archive_checkpoints`; xác minh SHA-256 sau tải lại rồi prune88
file nặng local. Link và cách khôi phục: `distillation/docs/DRIVE_COLAB_INDEX.md`.
Đừng tạo thêm folder Drive tràn lan; dùng folder đã có khi được yêu cầu upload.

Aspect-wise/WUP/baseline ngoài/RAG đã ignore, bỏ tracking61 source files nhưng còn
local; danh mục khôi phục ở `2026-12-12_retired_implementations_manifest.json` trong
reports/runs/. Giữ baseline V3.1 New, shared source, parent notebooks và báo cáo lịch sử.
Không ignore cả student_v3 hoặc xoá helpers Main/Wave9 chỉ vì có nhánh RAG cũ.

Các notebook mới đã kiểm tra tĩnh, chưa GPU/tests. Không tự chạy tests/training,
commit/push, gửi tin hoặc xoá artifact nếu nhiệm vụ chưa cấp quyền. Không sửa Legacy.
Không gửi secret/raw transcript/bộ nhớ riêng sang agent khác. `.env*`, credentials,
API keys, OAuth/token/private keys phải ở local và ignore; không in giá trị secret.
