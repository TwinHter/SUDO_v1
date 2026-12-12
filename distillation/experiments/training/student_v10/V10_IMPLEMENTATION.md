# V10 — Qwen pairwise scoring + evidence distillation

Implemented 25/11/2026. Chưa chạy training hoặc test suite. Đây là nhánh độc lập;
không sửa V3/V6/V8/V9, Teacher data, preprocessing, splits hoặc evaluator.

## Ý tưởng và input/output

```text
System + synthetic few-shot + Review 1 → Qwen/LoRA dùng chung → d1[4], p1[4], evidence1[4]
System + synthetic few-shot + Review 2 → cùng Qwen/LoRA/head → d2[4], p2[4], evidence2[4]
                                               ↓
                           Δ[4] = d1[4] − d2[4] → Rao–Kupper → bốn labels
```

- Mỗi nhánh chỉ thấy một review của query. Không có Gold hoặc Teacher evidence của query trong prompt.
- Một Qwen3-1.7B, một LoRA, một bộ head dùng chung; không train hai model độc lập.
- Bốn aspect được xử lý đồng thời. Hai sequences/review branches vẫn thuộc **một original pair**.
- Head lấy hidden states tại bốn aspect query positions trong full-tokenized prompt,
  trước target evidence. Causal attention ngăn head nhìn target trong teacher forcing.
- LM head sinh bốn dòng `<aspect>: <evidence>`; head số trả bốn scalar và bốn xác suất có thông tin.
- Evidence và điểm là hai output song song. Chưa có ràng buộc buộc score dựa trên evidence được sinh.

## Điểm, SAME và MISSING

Điểm là số thực không giới hạn, không phải rating sao; chỉ chênh lệch có ý nghĩa so sánh.
Logistic temperature cố định 1. Mỗi aspect có half-gap dương được học (`softplus`, khởi tạo 1.15).
Không có center lệch hoặc pair-dependent tie head: đảo review tự đổi dấu Δ và hoán đổi R1/R2
trong chế độ eval xác định. SAME/MISSING bất biến với thứ tự.

Với Δ=d1−d2 và gap δ:

```text
P(R1 | active)   = sigmoid(Δ−δ)
P(R2 | active)   = sigmoid(−Δ−δ)
P(SAME | active) = 1−P(R1 | active)−P(R2 | active)
P(active)       = sigmoid(presence_logit_1) × sigmoid(presence_logit_2)
P(MISSING)      = 1−P(active)
```

Code tính bằng log-probabilities ổn định, không trừ các xác suất gần 1 trong loss.
Gold CE là NLL trên đủ bốn lớp; MISSING không bị coi là điểm thấp và không bị loại khỏi training.
Side-presence auxiliary dùng nhãn K5 suy từ **Gold train** theo helper V9.2 hiện có;
không dùng Gold val/test để suy presence hoặc lọc prediction.

## Loss và gradient

```text
L_pair = mean_4aspects(Gold NLL)
       + EVIDENCE_LOSS_WEIGHT × evidence_CE
       + RANKING.side_presence_weight × side_presence_BCE
```

- Gold NLL đã bao gồm so sánh Rao–Kupper và pair presence; không cộng lại loss MISSING lần hai.
- Evidence CE: mean token CE từng side/aspect hợp lệ, rồi mean các groups hợp lệ của pair.
  Pair không được chọn Teacher có evidence loss 0 nhưng vẫn học đủ Gold labels.
- Prompt, few-shot, padding và Teacher false-NONE đã được K5 xác định không tính evidence CE.
- Δ truyền gradient dấu ngược vào d1/d2. Không parse điểm từ text, không detach hai điểm,
  không cần điểm Gold độc lập và không cần RL. Một optimizer cập nhật chung LoRA/head.
- Chỉ tạo vocabulary logits ở response positions, chia chunk 64 tokens và recompute khi backward.

## Few-shot tổng hợp

`FEWSHOT = {"enabled": True, "n": 2}`. Đặt `enabled=False` hoặc `n=0` để tắt.
Hai ví dụ nằm ngay trong prompt cell, mỗi ví dụ gồm một review, evidence bốn aspect và điểm thủ công.

1. Appearance tích cực `0.7`, aroma mạnh nhưng tiêu cực `−0.8`, palate tích cực `0.6`, taste tích cực `0.8`.
2. Appearance tiêu cực `−0.6`, aroma nhẹ nhưng tích cực `0.7`, không có palate (`NONE`, score=None), taste tiêu cực `−0.8`.

Các con số là **minh hoạ chủ quan do ta gán**, không phải annotation từ dataset hoặc thang điểm đã hiệu chuẩn.
Chúng chỉ là context, không thêm examples/Gold exposures và không tính MSE hay CE trên demo scores.
Không bảo đảm head mới khởi tạo sẽ tuân đúng thang số của demonstrations.
Query LM chỉ được yêu cầu sinh evidence; scores thật được head trả riêng trong artifacts.
Few-shot cố định, giống nhau cho hai nhánh và tất cả splits; không có retrieval hay held-out demos.

## Chạy trên Kaggle

Notebook: `SUDO_Student_PairwiseEvidence_V10.ipynb` trong cùng folder này.
Import một notebook, attach hai datasets dưới đây, bật Internet và **2×T4**, rồi Run All:

```python
DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"
TEACHER_FULL_PATH = "/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated/teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl"
```

Không cần upload Python helpers, checkpoint, RAG index hoặc few-shot file.
Selection cố định **1.660 High IDs**, cùng manifest của V9.2; kiểm Teacher/data hashes,
không tự chuyển sang file Teacher khác hoặc chọn lại IDs. Importer/priority/K5 gating giữ nguyên.
Đủ **3.320 Gold pairs/epoch**, thêm evidence trên selected pairs, không append Gold records.

Defaults: Qwen3-1.7B NF4/double quantization, 3 epochs, LoRA16/32/dropout0.05,
LoRA LR2e-4, head5e-4, threshold1e-2, warmup5%, evidence weight1, presence weight0.25,
batch/GPU1 pair × accumulation4 × 2 GPUs = **8 pairs/update** (16 review sequences), seed42.
3 epochs dự kiến **1.245 attempted updates**; scheduler chỉ tiến khi GradScaler thực sự update.
T4 dùng FP16 + GradScaler. Các giá trị là điểm xuất phát kế thừa V9.2, chưa được chứng minh tối ưu cho V10.

Caps mỗi branch: 2048 input / 2560 total. Preflight đo full prompts/targets trước load weights;
vượt cap sẽ báo lỗi, không truncate. Hai nhánh có thể tăng activation memory so với V9;
chưa đo VRAM/time trên T4. `SMOKE.enabled=True` là tuỳ chọn người dùng tự chạy, không chạy test split.

## Evaluation, output và kiểm chứng

- Chọn `checkpoint-best/` theo validation Macro-Class F1, giữ một best checkpoint (LoRA, head, tokenizer, metadata).
- `RUN_TEST=True`: sau selection, tính đủ test bằng prompts chỉ có reviews và fixed synthetic demos.
- Dùng nguyên `score_predictions`/MISSING semantics của V9.2. F1 chấm nhãn, không chấm evidence.
- `*_predictions.jsonl` có d1/d2/Δ/xác suất/presence/Gold. `history.json` có losses, Gold exposure count,
  successful/attempted/skipped updates, gradient norm LoRA/head và gradient score ở cả hai nhánh.
- `train_epoch*_rank*.jsonl` có diễn biến theo pair/aspect; `run_setup.json`, `fixed_selection.json`,
  `teacher_decisions.jsonl`, K5 audit và demo provenance được lưu.
- Mặc định sinh evidence cho 8 held-out pairs trong `test_generated_evidence.jsonl` để xem xét định tính,
  không tác động nhãn/F1. Đặt `EVAL.generate_evidence_pairs=0` để tắt, tăng để xuất nhiều hơn.
- Completed run cùng training key được reuse. Đổi options evaluation không retrain;
  đổi model/few-shot/loss/source/data cần OUTPUT_DIR khác. Không có resume giữa chừng;
  partial run được báo rõ thay vì âm thầm chạy lại.

Đã chạy builder và kiểm tra cú pháp trong lúc tạo notebook; **không chạy tests, model forward/backward
hoặc training GPU**. Không khẳng định import là chắc chắn hoàn tất training trên mọi Kaggle image.

## Giới hạn nghiên cứu

Điểm độc lập từng review hạn chế khả năng cross-review comparison; SAME còn chứa trường hợp không xác lập
ưu tiên nên không phải lúc nào cũng biểu diễn tốt trên một trục. Teacher đã thấy cả pair có thể chọn evidence
khác nhau cho cùng một review ở các pair khác nhau; preflight ghi số prompt có nhiều target, không tự sửa data.
Auxiliary evidence loss không chứng minh evidence là nguyên nhân của điểm số. Chưa dùng Reader, Bridge, RAG,
score distillation, pseudo-score targets hoặc ép generated evidence vào score input.

Cơ sở tham khảo: [GRM, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/71f7154547c748c8041505521ca433ab-Abstract-Conference.html)
cho shared LM/reward head; [RankNet](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/)
cho pairwise gradients; [Rao–Kupper](https://www.tandfonline.com/doi/abs/10.1080/01621459.1967.10482901)
cho ties. V10 là adaptation bốn aspect với Teacher evidence, không phải reproduce nguyên bản.
