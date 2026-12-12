# V7.1 Colab — Qwen, Google Drive resume và supervision audit

## Phạm vi và trạng thái

Notebook mới: `SUDO_Student_EvidenceFirst_V7_1_Large_Colab.ipynb`.
Base: `SUDO_Student_EvidenceFirst_V7_1.ipynb`, tức V7.1 gốc có run Qwen3-1.7B / Teacher8B-P6 / K1200 đạt Val0.6583, Test0.6936.
Không lấy runtime V7.1 Clean/GPT Test0.6478 làm nền. Các notebook gốc giữ nguyên.

Mục tiêu là sửa hệ thống và hỗ trợ **Qwen3-1.7B, Qwen3-4B hoặc Qwen3-8B**, một GPU A100/L4 trên Colab, dùng corpus GPT0611 K5-gated hiện có. Mặc định 4B; chưa tự chọn model hoặc tăng batch theo GPU. Đây không phải chiến thuật comparison mới.

Đã chạy builder và compile các cells cùng source ghép của notebook, không chạy unit tests, smoke, pip install, download dataset, Qwen forward/generate hoặc training. Chưa đo thời gian/VRAM thực tế và chưa chứng minh model lớn hơn cho F1 cao hơn.

## Những điểm xác nhận từ code, và cách xử lý

| Điểm | Bằng chứng / ảnh hưởng | Xử lý trong bản mới |
|---|---|---|
| Chặn 4B/8B | Setup gốc chỉ cho phép 0.6B/1.7B | Hỗ trợ dense Qwen3-1.7B/4B/8B; không hard-code hidden size, số layers hoặc tied embeddings |
| Phụ thuộc Kaggle | Setup/launcher dùng `/kaggle/input`, worker capture từ IPython và cấu hình GPU Kaggle | Download bằng kagglehub; chạy trực tiếp trên một Colab GPU; không cần history capture hay repository helpers |
| Full-sequence vocabulary logits | Loss gốc tính CE trên logits của cả prompt, cast full tensor sang FP32 dù prompt bị ignore | Giữ full-review attention; `logits_to_keep=positions-1` chỉ project các vị trí dự đoán target, CE FP32 theo block32 với checkpointing |
| Model revision không cố định | `from_pretrained(STUDENT_MODEL)` ở bản gốc không pin commit | Resolve Hub SHA trước tokenizer/model, lưu trong config và dùng lại đúng SHA trên rerun |
| EVAL nằm trong training key gốc | Đổi budget/batch evaluation có thể làm invalid cache và train lại | Training key không chứa EVAL/RUN_TEST; giữ ba epoch adapters để evaluation lại bằng cache key riêng |
| Cache chưa bao phủ toàn bộ thay đổi source | Training key gốc có config/examples nhưng không hash đầy đủ code | Hash source dependencies/runtime/prompts/data/metrics/importer/selection và các cấu hình contract có ảnh hưởng |
| Alignment prompt/target dựa trên nối hai token streams | `tokenized_example` gốc tokenize prompt/target riêng; chưa chứng minh lỗi xuất hiện trên corpus | Tokenize full concatenation, kiểm tra prefix không đổi và offsets của ranh giới; fail trước weights nếu không thỏa |
| Metadata false-NONE | Corpus gated có `gold_k5_false_none_sides`; importer gốc không dùng trường này để mask CE | Chỉ mask loss trên literal NONE được flag; không sửa text Teacher, không tự phục hồi span hoặc recompute K5 |
| Checkpoint/resume | Callback gốc di chuyển Trainer checkpoint; cấu trúc không phải resume path chuẩn được bảo đảm | Auto-mount Drive; lưu đầy đủ adapter, optimizer, scheduler, scaler, RNG, cursor và audit references. Resume latest full state; best validation là bản export riêng |
| Validation/reload precision | Live validation và fresh reload có thể khác dtype các tham số không quantize nếu chỉ prepare k-bit ở train | Prepare cùng policy cho cả hai; native BF16/FP16 autocast khi generation. Không đổi backbone hoặc quantization giữa live validation và reload |
| Dependencies cũ | Pin SciPy1.13.1 có thể downgrade không cần thiết; cài từng gói | Một lần pip cho các gói cần thiết; SciPy>=1.13,<2; không chủ động thay Torch/CUDA/numpy; numpy có sẵn không phải lý do tự buộc restart |

Các điểm alignment/cache/K5 là sửa rủi ro hoặc hành vi thiếu hỗ trợ, **không phải bằng chứng chúng đã gây ra F1 thấp trong run lịch sử**. Bản gốc cũng đã có dtype guard capability>=8, nên không báo sai rằng run đó chắc chắn dùng BF16 trên T4.

## Objective và data flow

```text
Train, selected K1200:
System Evidence-First + hai reviews
    -> Qwen3 + LoRA
    -> 4 dòng evidence + <LABELS> + 4 semantic labels + EOS

Train, 2120 pairs còn lại:
System Label-only + hai reviews
    -> cùng Qwen3 + LoRA
    -> 4 semantic labels + EOS

Val/Test, mọi pair:
System Evidence-First + hai reviews
    -> Student tự sinh evidence rồi labels trong cùng một chuỗi
    -> parse phần sau <LABELS>
    -> evaluator labels hiện có
```

Không có Teacher evidence hoặc query Gold trong input Student. Evidence target dùng Teacher chỉ ở train. Thứ tự causal bảo đảm labels trên selected training pairs có thể attend Teacher prefix; ở evaluation prefix do Student tự sinh. Thiết kế này vẫn có teacher-forcing exposure mismatch, chưa được giải quyết chỉ bằng các bản vá hệ thống.

Loss cho mỗi original pair:

`L_i = mean CE(label-section tokens) + alpha × mean CE(evidence-section tokens)`.

Trung bình loss theo original pairs. `alpha=1.0` mặc định; nonselected pair có evidence term0. Evidence và marker thuộc section phụ; final label text gồm format và EOS thuộc section chính. Không thêm four-class decision loss, semantic token mới, SAME margin, head, swap, Sym-TTA, soup hoặc Bridge.

Mask false-NONE chỉ bỏ CE token đó; literal NONE vẫn nằm trong teacher-forced context. Đây là giới hạn của việc dùng corpus gated đã có, không được diễn giải mask là đã sửa nội dung hay khôi phục evidence thiếu.

## Dữ liệu và selection

- Gold Kaggle Dataset: `nhphuoc/data-training`.
- Teacher Kaggle Dataset: `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated`.
- File: `teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl`.
- Expected SHA256: `0008b038a48d0181c3bbd2c396e6d8c466b5b9139ae5be85b7945dfba286ba71`, lấy từ metadata các runs gated trước. Khi thực thi phải khớp trước model load; không chỉ dựa vào filename.
- Không tạo, ghi đè hoặc recover Teacher data. Runtime đọc corpus đã upload, kiểm tra ID/sample hash/Gold/contract/grounding/priority bằng importer V7.1 gốc; lưu quyết định import thực tế.
- Gold vẫn 3320train /420val /410test; 332/42/41reviewers và splits disjoint. Không dùng rating columns.
- Quota K1200 cố định để giữ mốc tốt nhất của V7.1 gốc. Chọn bằng solver cân bằng marginal theo 4aspect ×4label, gap<=0.05 giữa selected/nonselected; minimize low subject to balance. **Không ép mỗi lớp có cùng số mẫu.** Không đủ quota/constraint thì fail; không tự hạ K.
- Cache selection độc lập model; cùng corpus/seed/SciPy/contract tạo cùng selection file. Để so4B/8B chặt chẽ, giữ file `selection_manifest.json` và có thể chỉ định nó bằng `SELECTION_MANIFEST_PATH` ở run sau.
- Selected High/Low thực tế và số mask chỉ biết sau importer/preflight trên dataset tải được; không khẳng định trước rằng đủ1200High hoặc đã xác minh nội dung Kaggle hiện tại.

GPT0611 K5-gated chính nó là artifact materialized từ bước gating trước đây, không đồng nghĩa raw GPT generation. Theo yêu cầu hiện tại, dùng nguyên artifact này; không tái xử lý UNKNOWN hoặc chuyển sang raw GPT một cách ngầm định.

## Hyperparameters và cách chạy

Mặc định Qwen3-4B; có thể chọn1.7B hoặc8B trong cell Settings. RUN_NAME/OUTPUT_DIR mặc định phụ thuộc model, quota và seed nên các run khác model không đè lên nhau. Khi đổi learning config khác, đặt RUN_NAME mới; không ghi đè experiment đã chạy.

| Tham số | Giá trị |
|---|---|
| GPU | 1 A100/L4; không yêu cầu hai T4 |
| Quantization | NF4 + double quantization |
| Compute | Native BF16 trên GPU hỗ trợ; FP16+GradScaler fallback |
| Epochs / LR | 3 /2e-4 |
| Batch / accumulation | Mặc định1 original pair /8; nếu đổi batch2 thì settings tính accumulation4. Effective batch8 |
| Budget | 415 attempted updates/epoch,1245 tổng; ghi riêng successful/skipped |
| LoRA | r16,alpha32,dropout0.05; q/k/v/o/gate/up/down |
| Weight decay / clip | 0.01 /1.0 |
| Warmup | 0.0, giữ lịch gốc V7.1; không gọi đây là LR/warmup tối ưu đã chứng minh cho4B/8B |
| Evidence pairs / weight | 1200 /1.0 |
| Input / total | 2048 /2560; full reviews, fail on overflow |
| Generation | Greedy, thinking off,384 new tokens, eval batch2 |
| Checkpoint | Mỗi100 attempted updates **hoặc**15phút, tại optimizer boundary kế tiếp; thêm đầu run và cuối epoch; giữ hai full states gần nhất |
| Seed | 42 trên Python/numpy/Torch/CPU/CUDA; deterministic warn-only, không hứa bitwise equality giữa hardware/versions |

1. Upload notebook vào Colab, chọn A100/L4 và fresh GPU runtime. Cho phép mount Google Drive khi Colab hỏi.
2. Nếu Dataset cần login: thêm Colab Secret `KAGGLE_API_TOKEN` và cho phép notebook đọc, hoặc dùng Kaggle credentials sẵn có. Không gửi key qua chat. Public resources có thể download không cần key tùy quyền truy cập thực tế.
3. Chọn Qwen Student ở cell Settings rồi Run All. Mặc định download hai datasets trực tiếp từ Kaggle; có thể override paths nếu đã có file. Không cần upload repository Python helpers.
4. Preflight chạy trước Student weights: exact Teacher SHA, benchmark counts/splits, actual import/selection, full train/eval prompt lengths, target budget và source/config signatures.
5. Train ba epochs; validation ngay cuối mỗi epoch bằng model đang có. Trước validation luôn commit full training state. Lưu adapter từng epoch và publish best validation ngay khi có cải thiện.
6. Chọn best bằng validation macro-class F1, tie lấy epoch sớm hơn. Test đúng best nếu RUN_TEST=True.
7. ZIP `best_checkpoint_and_results.zip` nằm trên Drive trong OUTPUT_DIR. Các full resume states, best và audit đã commit cũng nằm trên Drive; `/content` chỉ giữ staging/cache tạm.

`PREPARE_ONLY=True` chỉ chạy chuẩn bị tokenizer/data, không nạp Student weights. Notebook không tự chạy memory smoke và không bảo đảm fit/thời gian chỉ vì account Research có A100/L4. GPU cấp phát và giới hạn phiên do Colab quyết định.

## Checkpoint trên Drive và chạy tiếp

Thư mục mặc định: `/content/drive/MyDrive/SUDO/student_v7/<RUN_NAME>/`.

- **Tiếp tục train:** `resume_latest.json` trỏ tới checkpoint đầy đủ mới nhất; không lấy best cũ cùng optimizer mới để tiếp tục. State chứa LoRA, optimizer, scheduler, GradScaler, RNG Python/numpy/Torch/CPU/CUDA, thứ tự parameter, epoch và vị trí pair tiếp theo, counters và references audit.
- **Inference/test:** `best_checkpoint.json` trỏ tới adapter + tokenizer tốt nhất theo validation; không ghi đè bằng checkpoint rolling. Chỉ có best sau khi hoàn tất ít nhất một lượt validation.
- **Giữ gì:** hai rolling full states, ba adapter theo epoch để đổi evaluation mà không train lại, và một best export riêng. Không lưu base weights 4B/8B hoặc full FP16 merged model vào Drive.
- **Commit:** ghi staging local, copy Drive, đóng file rồi mới ghi READY/hash manifest và cập nhật pointer. Kiểm checksum khi reload. Nếu checkpoint mới lỗi, thử state hợp lệ gần trước; nếu tất cả state không dùng được thì dừng, không tự train từ đầu.
- **Khi Colab ngắt:** Run All lại cùng notebook/settings/Drive path. Bỏ qua phần đã commit. Các updates sau checkpoint cuối hoặc prediction chunk chưa commit có thể phải chạy lại; không thể bảo đảm không mất một update nào khi VM bị xoá đột ngột.
- **Trong validation:** lưu prediction chunks mặc định mỗi20pairs. Rerun tiếp từ chunk đã lưu; không lặp toàn bộ validation/test. Full state cuối epoch được lưu trước validation nên không cần train lại epoch nếu ngắt lúc evaluation.
- **Sau hoàn tất:** `training_complete.json` chặn mọi optimizer update lặp. Test chỉ chạy best validation và dùng cache nếu đã có. Không tự tăng epochs, tự đổi batch/model hoặc retry OOM bằng cấu hình khác.

Checkpoint cadence là giới hạn theo attempted updates/thời gian tính từ lần lưu trước, được kiểm tra tại optimizer boundary; không phải snapshot giữa gradient accumulation. Với8original pairs/update, mốc100updates tương ứng tối đa800pairs trước khi mốc thời gian yêu cầu lưu sớm hơn. Thời gian Drive I/O được log riêng; không lưu optimizer sau từng pair.

## Evaluation, cache và artifacts

- Evaluator `parse_labels/prf/score_predictions` được nhúng nguyên từ V7.1. Macro F1 chỉ R1/R2/SAME; MISSING/MISSING excluded, active->MISSING là FN, MISSING->active là FP; giữ invalid và exact match.
- Lưu raw Student evidence, labels, generated token counts, cap hits và evidence layout failures. Không tự sửa response bằng Gold hoặc Teacher.
- Audit tự động có lexical grounding từng review/aspect, absent words, số chunks liên tục, word cap và NONE. **Không xác minh ngữ nghĩa, negation, comparison scope hoặc evidence có đủ để suy ra Gold.** Grounded không đồng nghĩa hữu ích/faithful.
- Training/evaluation keys tách riêng. Đổi EVAL hoặc RUN_TEST không train lại; đổi chu kỳ checkpoint cũng không đổi training key. Đổi generation/batch evaluation có thể cần evaluation lại. Đổi data/model/learning config/dependency hoặc source hash thì phải dùng RUN_NAME mới hoặc khôi phục đúng môi trường, không overwrite run cũ.
- Export ZIP chỉ chứa **best_checkpoint**, root config, audit thuộc training lineage đã commit và evaluation hiện tại. Không có các epoch adapters, rolling optimizer/RNG states, base weights hoặc audit chunks mồ côi sau interruption.

| Artifact | Thông tin dùng phân tích |
|---|---|
| `run_config.json`, `inference_config.json`, `preflight.json` | Exact base revision, source/dependency hashes, prompts, config, token maxima, GPU/precision, quota và budget |
| `selection_manifest.json`, `teacher_import.jsonl`, `training_catalog.jsonl` | IDs thật được chọn, balance, importer decisions, effective high/low, lý do không chọn, review/Gold, target evidence và mask/token counts |
| `audit/train_chunks/*.json` + `audit/COMMITTED_CHUNKS.json` | Loss theo ID/aspect/review, selected status, token counts, exposure/update index, update thành công/skipped, LR, gradient norm, scaler, VRAM, compute time và session ID |
| `audit/learning_trajectories.jsonl`, `audit/learning_summary.json` | Label-value/evidence-value CE đầu/cuối và delta trên cùng ID/aspect; nhóm selected/nonselected theo Gold; exposure integrity; auxiliary giảm nhưng label không giảm |
| `training_history.json`, `training_complete.json` | Epoch losses, auxiliary loss share, validation F1, attempted/successful/skipped updates, GPU sessions, compute và checkpoint time |
| `evaluation_*/{val,test}_epoch_*_predictions.jsonl` | Output raw đầy đủ, Gold/prediction, sample hash/reviewer, Student evidence, độ dài và lexical audit |
| `evaluation_*/{val,test}_epoch_*_metrics.json` | Official F1, per-aspect/class, confusion 4nhãn + INVALID, SAME↔R1/R2, polarity flips, active↔MISSING, label metrics theo nhóm grounding/layout |

Audit loss lấy từ forward train sẵn có, không thêm probe model calls. Summary tổng hợp CPU một lần khi training hoàn tất và reuse nếu references không đổi; events đã commit vẫn có trên Drive nếu run chưa xong. Train CE là teacher-forced và phụ thuộc thứ tự exposure, **không phải phép chứng minh Teacher gây ra cải thiện**. Không lưu confidence/logits inference hoặc dùng Teacher để chấm lại ý nghĩa evidence.

Precision được kiểm tra khi resume; không tự đổi BF16↔FP16 giữa run. Source/config/package và RNG được giữ, nhưng chuyển GPU hoặc thư viện/kernel khác vẫn không bảo đảm tái hiện bitwise.

## Góc nhìn khoa học và giới hạn kết luận

Đây là scaling + portability/hardening của V7.1, không phải phép so chỉ thay kích thước Student với run P6 lịch sử: Teacher đã đổi từ Qwen8B/P6 sang GPT gated, precision/hardware và mask false-NONE cũng khác. Có thể so4B với8B trong cùng notebook/corpus/quota/seed/eval policy, nhưng token compute và wall time tăng theo backbone.

Mốc Test0.6936 của V7.1 gốc là tham chiếu lịch sử, không phải ngưỡng bảo đảm. Cần xem cùng validation, per-aspect/SAME confusion và số evidence cap/format failures. Không suy ra Student đã sử dụng evidence một cách faithful chỉ vì labels ở sau evidence trong causal context.

## Tài liệu kỹ thuật đã đối chiếu

- Official Qwen3-4B: https://huggingface.co/Qwen/Qwen3-4B
- Official Qwen3-8B: https://huggingface.co/Qwen/Qwen3-8B
- Transformers4.56.2 Qwen3 `logits_to_keep` và causal cache: https://huggingface.co/docs/transformers/v4.56.2/en/model_doc/qwen3
- Kagglehub dataset download/authentication: https://github.com/Kaggle/kagglehub
- Colab resource limits: https://research.google.com/colaboratory/faq.html
- PEFT0.17.1 adapter lifecycle: https://github.com/huggingface/peft/blob/v0.17.1/src/peft/peft_model.py

Các nguồn này xác nhận API/khả năng hỗ trợ, không chứng minh hyperparameters hay F1 tốt nhất cho SUDO.
