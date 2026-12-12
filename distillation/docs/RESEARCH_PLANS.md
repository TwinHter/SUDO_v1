# Kế hoạch nghiên cứu distillation

Gom tài liệu ngày 16/10/2026.

Giữ các kế hoạch và lựa chọn nghiên cứu đã thảo luận. Đây không phải hướng dẫn defaults Student V4–V6. Aspect-wise là kế hoạch, không phải implementation đã hoàn tất; main inference hiện tại vẫn dự đoán bốn aspects đồng thời.

- [Kế hoạch distillation V2 để mentor review](#mentor-plan)
- [Đề xuất aspect-wise với rationale dài](#aspect-wise-plan)


---

<a id="mentor-plan"></a>

## Kế hoạch distillation V2 để mentor review

## Kế hoạch distillation cho SUDO — bản mentor review V2

Mỗi input là hai review của cùng một người. Student luôn dự đoán đồng thời bốn target theo thứ tự:

```text
appearance=<LABEL> aroma=<LABEL> palate=<LABEL> taste=<LABEL>
```

Semantic format dùng `{R1, R2, SAME, MISSING}`. Numeric format dùng mapping `R1→1`, `R2→-1`, `SAME→0`, `MISSING→null`.

Kế hoạch gốc nằm trong [SUDO_Distillation_Strategies.xlsx](SUDO_Distillation_Strategies.xlsx). Notebook cũ được giữ nguyên để bảo toàn experiment. Implementation mới và hướng dẫn theo version nằm trong [`../experiments/`](../experiments/README.md):

| Thành phần | Notebook mới |
|---|---|
| Teacher supervision | [`SUDO_Teacher_Supervision_V2.ipynb`](../experiments/training/teacher/SUDO_Teacher_Supervision_V2.ipynb) |
| Student distillation thông thường | [`SUDO_Student_Distillation_V2.ipynb`](../experiments/training/student_v2/SUDO_Student_Distillation_V2.ipynb) |
| Label-first sửa lại | [`SUDO_Student_LabelFirst_V2.ipynb`](../experiments/training/student_v2/SUDO_Student_LabelFirst_V2.ipynb) |
| Soft-label KD | [`SUDO_SoftLabel_KD_V2.ipynb`](../experiments/training/student_v2/SUDO_SoftLabel_KD_V2.ipynb) |
| Hard Distillation và Hard-SFT | [`SUDO_Student_Hard_V2.ipynb`](../experiments/training/student_v2/SUDO_Student_Hard_V2.ipynb) |

### 1. Nguyên tắc chung

Teacher chỉ chạy offline inference trên train split; không fine-tune Teacher và không đọc test labels:

```text
Train split → Teacher inference → supervision JSONL → unload Teacher → train Student
```

Main task của Student không thay đổi:

```text
Review 1 + Review 2 → đủ 4 labels trong một response
```

Auxiliary explanation, evidence, soft labels và hard correction không thay đổi prediction space. Checkpoint/hyperparameter được chọn bằng validation. Test chỉ dùng báo cáo cuối.

Mỗi output được parse từng aspect độc lập. Aspect thiếu, trùng hoặc sai format thành `INVALID`; không bỏ cả pair. Báo cáo gồm accuracy, precision, recall, F1 tổng và từng aspect; micro F1, macro-class F1, macro-aspect F1, weighted F1; TP/FP/FN/TN cho `R1/R2/SAME`; pair exact-match; invalid rate; thời gian, throughput, GPU memory và CPU RSS.

`MISSING` không phải positive class trong PRF ba lớp theo baseline, nhưng mọi mismatch với `MISSING` vẫn tạo FP/FN tương ứng và được tính khi mine hard samples.

### 2. Teacher supervision generation

Notebook: [`SUDO_Teacher_Supervision_V2.ipynb`](../experiments/training/teacher/SUDO_Teacher_Supervision_V2.ipynb).

#### 2.1 Hai chế độ condition

```python
TEACHER_CONDITION = "gold"  # "gold" hoặc "no_gold"
```

**Gold-conditioned — mặc định:** Teacher nhận hai review và gold labels của các aspect được yêu cầu. Gold chỉ giúp tìm đúng evidence. Teacher không được dự đoán lại, sửa, lặp lại hoặc diễn đạt target relation.

**Label-free — ablation:** prompt chỉ chứa hai review. Gold có thể còn trong metadata để join với dataset nhưng không xuất hiện trong prompt. Chế độ này đo tác dụng của target conditioning.

#### 2.2 Hai dạng supervision

```python
TEACHER_SUPERVISION = "explanation"  # "explanation" hoặc "evidence"
```

**Explanation:** mỗi aspect là một câu dưới 15 từ, chỉ mô tả evidence/contrast:

```text
aroma: Review 1 mentions faint citrus, while Review 2 describes floral citrus notes.
```

Không được dùng target label hoặc verdict như `better`, `worse`, `preferred`, `winner`, `superior`, `inferior`, `equal`, `same`.

**Structured evidence:** mỗi aspect có hai phrase, tối đa tám từ mỗi side:

```text
aroma: Review 1: faint citrus | Review 2: floral, citrus
```

Nếu một side không có evidence rõ, dùng `NONE`. `Review 1/2` chỉ là tên nguồn text, không encode target relation.

#### 2.3 Contract và quality checks

Contract ghi cả condition và supervision:

```text
sudo_gold_explanation_v2
sudo_gold_evidence_v2
sudo_no_gold_explanation_v2
sudo_no_gold_evidence_v2
```

Record lưu `id`, `sample_hash`, Teacher model, label format, temperature/config liên quan, condition, supervision, contract, gold metadata, requested aspects, output, quality status, prompt hash và EOS status.

Validation deterministic kiểm tra format, aspect order, độ dài, target/verdict semantic hoặc numeric bị cấm, `NONE`, EOS và metadata. Riêng structured evidence, từng span phải xuất hiện trong đúng Review 1/2 sau normalization case, punctuation và whitespace; không fuzzy match rộng. Free-form explanation không bị source-span check. Không dùng model audit. Response sai được retry; hết retry thì chuyển sang quality-review file và không đưa vào Student.

### 3. Distillation thông thường

Notebook: [`SUDO_Student_Distillation_V2.ipynb`](../experiments/training/student_v2/SUDO_Student_Distillation_V2.ipynb).

Strategy 1 dùng hai task độc lập:

```text
[LABEL] + reviews → đủ 4 gold labels
[RATIONALE]/[EVIDENCE] + reviews → Teacher auxiliary supervision
```

Prompt tokens mask bằng `-100`; loss chỉ tính assistant target. Sampling xấp xỉ:

```text
L = α L_label + (1 − α) L_aux
```

Giá trị khởi đầu phù hợp là `α=0.7`. Inference chỉ dùng `[LABEL]` và chỉ sinh bốn labels. Hướng này dựa trên [Distilling Step-by-Step](https://aclanthology.org/2023.findings-acl.507/).

### 4. Label-first / CoT-Augmented Distillation V2

Notebook: [`SUDO_Student_LabelFirst_V2.ipynb`](../experiments/training/student_v2/SUDO_Student_LabelFirst_V2.ipynb).

#### 4.1 Kết quả cũ

Metric được tính lại theo logic baseline:

| Strategy cũ | Test accuracy | Test micro F1 | Test macro-class F1 | Pair exact |
|---|---:|---:|---:|---:|
| Rationale multi-task | 0.6121 | 0.6149 | 0.6183 | 0.3000 |
| Label-first | 0.5047 | 0.5171 | 0.5148 | 0.2146 |
| Chênh lệch Label-first | −0.1074 | −0.0978 | −0.1035 | −0.0854 |

Cả hai có `0` invalid pair nên parser không giải thích mức giảm. Audit implementation cũ cho thấy:

1. Target Label-first khoảng 124 token, label-only khoảng 15 token; mean loss theo token làm explanation chi phối gradient.
2. Run cũ chỉ có 3.210 combined examples vì bỏ row thiếu Teacher rationale; multi-task luôn giữ label examples.
3. Inference cũ sinh cả `<WHY>` dù evaluation chỉ cần labels, chậm khoảng 5–6 lần.
4. Labels đúng là nằm trước rationale và prompt tokens đã được mask; vấn đề chính không phải đảo target hay mask toàn assistant response.
5. Kết quả label-before-rationale trong paper không bảo đảm combined target tốt hơn multi-task branch riêng ở bài toán bốn output.

#### 4.2 Target V2

```text
appearance=R1 aroma=R2 palate=SAME taste=MISSING
<WHY>
...
```

hoặc:

```text
appearance=R1 aroma=R2 palate=SAME taste=MISSING
<EVIDENCE>
...
```

#### 4.3 Những điểm đã sửa

- Giữ label-only example cho toàn bộ train rows.
- Thêm combined examples từ Teacher records hợp lệ.
- `LABEL_ONLY_FRACTION=0.50` điều khiển label-only/combined.
- `LABEL_TOKEN_WEIGHT=8.0`, `AUX_TOKEN_WEIGHT=1.0` áp weighted token CE để phần nhãn không bị auxiliary text lấn át.
- Label span được align bằng offset của full tokenized target; notebook decode và in label/aux spans trước train.
- Prompt tokens vẫn mask `-100`; labels và auxiliary assistant tokens không bị mask nhầm.
- `truncation=False`; vượt giới hạn sẽ báo lỗi thay vì cắt.
- EOS được giữ trong target train.
- Evaluation cắt output ở newline đầu và parse đúng bốn labels đầu.
- Structured evidence là mặc định vì ngắn hơn explanation.
- Checkpoint chọn bằng validation macro-class F1.

Đây là experiment mới, không coi là cùng implementation với run Label-first cũ. Tham khảo [CoT-Augmented Distillation](https://aclanthology.org/2024.emnlp-main.349/).

### 5. Soft-label Knowledge Distillation

Notebook: [`SUDO_SoftLabel_KD_V2.ipynb`](../experiments/training/student_v2/SUDO_SoftLabel_KD_V2.ipynb).

#### 5.1 Teacher probability extraction

Teacher không nhận gold. Với từng pair và aspect, Teacher chấm bốn candidate labels. Vì candidate có thể có số token khác nhau, score dùng mean log-probability theo số candidate tokens:

```text
s(y) = (1 / |y|) Σ_t log p(y_t | prompt, y_<t)
q_T(y|x) = softmax(s_T(y) / T)
```

Không dùng raw probability token đầu và không dùng raw sum khiến candidate ngắn được ưu tiên. Teacher và Student dùng cùng length-normalized score.

JSONL lưu:

```json
{
  "id": 123,
  "sample_hash": "...",
  "teacher_model": "Qwen/Qwen3-8B",
  "label_format": "semantic",
  "temperature": 2.0,
  "candidate_order": ["R1", "R2", "SAME", "MISSING"],
  "probabilities": {"appearance": [0.70, 0.05, 0.20, 0.05]},
  "length_normalized_sequence_scores": {"appearance": [0.0, 0.0, 0.0, 0.0]},
  "candidate_token_counts": {"appearance": [1, 1, 1, 2]},
  "score_normalization": "mean_log_probability_per_candidate_token",
  "kd_task": "aspect_level_auxiliary"
}
```

Hai GPU chấm hai shard độc lập. Sau khi merge JSONL, Teacher process kết thúc và giải phóng GPU.

#### 5.2 Student objective

Main target vẫn là một dòng bốn gold labels. Student chấm cùng candidate sequences:

```text
L = L_gold + kd_lambda × T² × KL(q_T || q_S)
```

```python
KD = {
    "lambda": 0.5,
    "temperature": 2.0,
    "candidate_microbatch": 4,
}
```

Một pair cần `4 aspects × 4 labels = 16` candidate sequences, nên strategy này chậm hơn SFT. `candidate_microbatch` giảm memory mà không đổi objective.

KL ở đây là **aspect-level auxiliary soft-label KD** bằng single-aspect prompts. Gold CE và inference vẫn là joint prediction đủ bốn labels; đây không phải exact joint-output KD.

Notebook kiểm tra `id`, `sample_hash`, Teacher model, label format, temperature, candidate order, probability shape và tổng probability trước train.

```python
RUN_STAGE = "teacher"  # chỉ sinh soft-label JSONL
RUN_STAGE = "student"  # đọc TEACHER_SOFT_LABEL_PATH
RUN_STAGE = "all"      # sinh, unload Teacher, rồi train Student
```

### 6. Hard Distillation V2

Notebook: [`SUDO_Student_Hard_V2.ipynb`](../experiments/training/student_v2/SUDO_Student_Hard_V2.ipynb).

```text
Stage 1 → Hard mining → Teacher correction → Stage 2
```

#### 6.1 Stage 1

Hai lựa chọn:

```text
Base → Gold-SFT full train
Base → Full multi-task distillation
```

Chọn `ckpt_full_best` bằng validation macro-class F1, không dùng test. Checkpoint cần adapter/full weights, tokenizer/config và metadata.

#### 6.2 Hard mining

Chạy checkpoint Stage 1 trên toàn bộ train với prompt đủ bốn aspect. Lưu full gold, full prediction, `wrong_aspects`, `wrong_aspect_count` và checkpoint identity.

Pair là hard khi `wrong_aspect_count >= MIN_WRONG_ASPECTS`; mặc định `MIN_WRONG_ASPECTS=2`. Sai `MISSING` và `INVALID` vẫn được tính.

Nếu cap hard set:

Nếu cap hard set, implementation hiện tại random-sample có seed. Không confidence mining hoặc transition stratification ở V2 này.

```python
PIPELINE_STAGE = "mine"
```

Output `hard_requests.jsonl` được chuyển sang Teacher V2:

```python
MODE = "hard"
TEACHER_CONDITION = "gold"
TEACHER_SUPERVISION = "evidence"
```

#### 6.3 Teacher hard correction

Teacher nhận reviews, full gold labels, full Student prediction và `wrong_aspects`. Teacher chỉ sinh evidence cho wrong aspects:

```text
aroma: Review 1: faint citrus | Review 2: floral, citrus
taste: Review 1: rich malt finish | Review 2: thin finish
```

Teacher không output target relation, không đổi gold, không làm lại aspect đúng. Record phải khớp `request_key`, `sample_hash`, checkpoint identity, wrong-aspect list và contract `sudo_gold_evidence_v2`.

#### 6.4 Stage 2

Stage 2 tách train thành hai pool rời nhau: normal và hard. Gold pool được sample deterministic với tổng kích thước bằng train gốc và `HARD_LABEL_FRACTION` là tỷ lệ hard thực tế:

```text
[LABEL] + reviews → đủ 4 gold labels
```

Hard-KD thêm Teacher evidence chỉ cho correction:

```text
[HARD_EVIDENCE] + reviews + Requested aspects: aroma, taste
→ evidence cho aroma và taste
```

Student không bao giờ được train thành model chỉ predict wrong aspects.

```python
HARD_LABEL_FRACTION = 0.30
HARD_EVIDENCE_FRACTION = 0.15
```

Hard full-label examples chiếm khoảng 30% contributing Gold pool. Cả hai mode có cùng matched auxiliary slots: Hard-KD dùng Teacher evidence, Hard-SFT dùng zero-loss controls. Vì vậy dataset length, batch count và optimizer-step budget bằng nhau. Teacher evidence thiếu cho một scheduled ID sẽ báo lỗi thay vì âm thầm thay đổi comparison. Continued LoRA khởi đầu với `epochs=2`, `learning_rate=2e-5`. Nếu Stage-2 validation không vượt Stage 1, rollback.

#### 6.5 Hard-SFT control

```python
STAGE2_MODE = "hard_sft"
```

Control dùng cùng Stage-1 checkpoint, hard set, seed, epoch, LR, Gold pool và auxiliary-slot count; các control slots có loss weight bằng 0.

```python
STAGE2_MODE = "hard_kd"
```

Nhánh chính thay matched zero-loss slots bằng Teacher correction evidence. `comparison_budget_key` kiểm tra cùng checkpoint, hard IDs, sampling plan và train settings. Chênh lệch `hard_kd − hard_sft` vì vậy chủ yếu đo đóng góp Teacher evidence thay vì thêm optimizer updates.

### 7. Experiment matrix

| ID | Khởi tạo | Supervision | Training | Mục đích |
|---|---|---|---|---|
| E0 | Base | Không | Gold-SFT full | Baseline sạch |
| E1 | Base | Teacher explanation/evidence | Multi-task | Distillation thường |
| E2-old | Base | Teacher rationale | Label-first cũ | Negative result |
| E2-v2 | Base | Structured evidence | Weighted Label-first + label replay | Kiểm tra bản sửa |
| E3 | `ckpt_full_best` | Không | Full replay + hard four-label replay | Hard-SFT control |
| E4 | `ckpt_full_best` | Teacher hard correction | Full replay + hard four-label replay + hard evidence | One-round hard KD |
| E5 | Base | Teacher soft probabilities | Gold CE + KL | Soft-label KD |
| E6 | Base | No-gold evidence/explanation | Multi-task/Label-first | Conditioning ablation |
| E7 | `ckpt_full_best` | 2–3 hard candidates | Consistency-filtered hard KD | Supervision diversity |

E3/E4 phải giữ cùng hard set, seed, epoch, LR và replay ratio.

### 8. Optimization tiếp theo

- **Multiple-supervision sampling:** sinh 2–3 candidates cho hard subset, lọc deterministic và chọn candidate ngắn nhất rõ evidence. Xem [Symbolic CoT Distillation](https://aclanthology.org/2023.acl-long.150/).
- **Confidence-aware mining:** ưu tiên confident-but-wrong rồi stratify theo aspect/transition. Gần định nghĩa hard negative của [PGKD](https://aclanthology.org/2024.emnlp-main.215/).
- **Teacher-generated hard data:** sinh pair mới quanh error patterns. Cần audit labels, duplicate và leakage.
- **Sequence-level KD:** pseudo-label unlabeled review pairs; không thay gold hiện có. Xem [Sequence-Level KD](https://aclanthology.org/D16-1139/).
- **On-policy KD:** Teacher đánh giá output Student trong nhiều vòng; chi phí cao hơn. Xem [GKD](https://openreview.net/pdf?id=3zKtaqxLhW).
- **Aspect-aware auxiliary:** main task vẫn bốn labels, auxiliary yêu cầu một hoặc hai aspect và sampling cân bằng bốn aspect.

### 9. Thứ tự chạy đề xuất

1. Teacher V2 `gold + evidence` trên full train.
2. E1 multi-task hoặc E2-v2 Label-first.
3. E5 Soft-label KD độc lập.
4. Chọn Stage-1 best checkpoint bằng validation.
5. Hard V2 với `PIPELINE_STAGE="mine"`.
6. Teacher V2 `MODE="hard"` trên hard requests.
7. Hard V2 chạy cả `hard_sft` và `hard_kd` cùng settings.
8. Chọn final checkpoint bằng validation rồi mới chạy test.

### 10. Câu hỏi mentor cần quyết định

1. Stage 1 hard KD dùng Gold-SFT hay best checkpoint E1?
2. Teacher full mặc định dùng `gold + evidence` hay giữ cả explanation?
3. Label-first thử `LABEL_TOKEN_WEIGHT ∈ {4, 8}` hay tune rộng hơn?
4. Soft KD thử `kd_lambda ∈ {0.25, 0.5, 1.0}` và `T ∈ {1, 2, 4}` ở mức nào?
5. Hard replay dùng `0.8/0.2` hay `0.7/0.3`?
6. Có cap hard set không; nếu có, cap bao nhiêu sau khi giữ multi-error pairs?
7. Có thêm confidence-aware mining ngay vòng đầu không?

### Tài liệu nghiên cứu chính

- Hsieh et al., 2023 — [Distilling Step-by-Step](https://aclanthology.org/2023.findings-acl.507/).
- Wadhwa et al., 2024 — [Investigating Mysteries of CoT-Augmented Distillation](https://aclanthology.org/2024.emnlp-main.349/).
- Di Palo et al., 2024 — [Performance-Guided LLM Knowledge Distillation](https://aclanthology.org/2024.emnlp-main.215/).
- Li et al., 2023 — [Symbolic Chain-of-Thought Distillation](https://aclanthology.org/2023.acl-long.150/).
- Kim and Rush, 2016 — [Sequence-Level Knowledge Distillation](https://aclanthology.org/D16-1139/).
- Gu et al., 2024 — [MiniLLM](https://openreview.net/pdf?id=5h0qf7IBZZ).
- Agarwal et al., 2024 — [On-Policy Distillation](https://openreview.net/pdf?id=3zKtaqxLhW).


---

<a id="aspect-wise-plan"></a>

## Đề xuất aspect-wise với rationale dài

## Plan: Aspect-wise Student training with long rationales

### Status

This is an implementation plan only. It does not modify the current Teacher or Student notebooks.

Create a separate notebook when this plan is implemented:

```text
distillation/SUDO_Student_AspectWise.ipynb
```

The notebook will train and infer **one or two requested aspects per model call** instead of always requesting all four aspects in one response.

### Objective

The main objective is to let the Student learn longer, aspect-specific rationales without having to generate four labels and four rationales in a single completion.

Expected benefits:

- More output-token budget for each requested aspect.
- Less interference between appearance, aroma, palate, and taste.
- Easier validation of label–rationale consistency for each aspect.
- A malformed answer affects only one or two aspects instead of the entire pair.
- Training examples can focus on explicit evidence for a smaller task.

Costs:

- Each review pair requires two to four inference calls to obtain all four aspects.
- Evaluation and prediction code must aggregate multiple partial responses.
- The same review text is encoded repeatedly, increasing total inference compute.
- Pair-level exact match can only be calculated after all partial outputs are joined.

### Important data limitation

Changing a four-aspect prompt into an aspect-wise prompt does not make existing rationales longer.

The current Teacher v4 contract limits every rationale to fewer than 15 words. It can be used for short evidence supervision, but it cannot teach the Student to produce genuinely long rationales.

To train long rationales, `TEACHER_ASPECTWISE_PATH` must contain longer targets. There are two possible sources:

1. Generate a new aspect-wise Teacher dataset with one or two aspects per request and an explicit longer rationale budget. This is the recommended source.
2. Reuse an older long-rationale Teacher dataset only after deterministic format checks and a separate semantic-quality review. The older 14B data previously showed label–rationale contradictions, so it must not be accepted automatically.

Recommended long-rationale contract:

- Approximately 30–60 words per aspect.
- Maximum configured independently, for example `MAX_RATIONALE_WORDS = 60`.
- Evidence and explanation must remain specific to the requested aspect.
- No conclusion that contradicts the provided gold label.
- No hidden chain-of-thought request. The target is a concise, user-visible justification based on review evidence.
- Output only the requested aspects.

### Unit of data: aspect-wise view

The original dataset row remains the review pair. The notebook derives multiple **views** from each row.

Each view contains one or two requested aspects:

```json
{
  "source_id": 123,
  "view_id": "123__aroma-taste",
  "sample_hash": "...",
  "requested_aspects": ["aroma", "taste"],
  "aspect_count": 2,
  "review_1": "...",
  "review_2": "...",
  "gold_labels": {
    "aroma": "R2",
    "taste": "MISSING"
  },
  "teacher_rationales": {
    "aroma": "...",
    "taste": "..."
  },
  "label_format": "semantic"
}
```

`requested_aspects` and `aspect_count` are persisted metadata. The prompt is built from this metadata; aspect selection must not be inferred from target text.

### Aspect grouping policy

Keep canonical order everywhere:

```python
ASPECTS = ["appearance", "aroma", "palate", "taste"]
```

Recommended setting:

```python
ASPECTS_PER_REQUEST = [1, 2]
```

This means the training data may contain both one-aspect and two-aspect views. It does not mean randomly omitting gold supervision.

#### Recommended default: deterministic mixed views

For every source row, create two two-aspect views covering all aspects:

```text
[appearance, aroma]
[palate, taste]
```

Then create one additional single-aspect view, selected deterministically from `source_id` and `SEED`, while balancing the four aspects across the dataset.

This produces three views per review pair:

- Two views with two aspects.
- One view with one aspect.
- Every aspect appears at least once.
- About 20% of derived aspect occurrences come from single-aspect requests.

Expose the policy as metadata and settings:

```python
VIEW_POLICY = "paired_plus_one_balanced"
ASPECTS_PER_REQUEST = [1, 2]
SINGLE_ASPECT_VIEW_FRACTION = 1.0  # one additional single view per source row
```

If compute is limited, support these alternatives:

```text
paired_only       -> 2 views/row: [appearance, aroma], [palate, taste]
single_only       -> 4 views/row: one aspect per view
mixed_random      -> deterministic seeded grouping, still covering all four aspects
```

`paired_only` is the recommended low-cost inference policy. `single_only` gives the cleanest aspect isolation but doubles inference calls relative to paired requests.

Never split train/validation/test after creating views. Split at the original review-pair level first, then derive views inside each split to prevent leakage.

### Training task

Train one response containing a label and a rationale for each requested aspect.

Recommended system prompt:

```text
You are an expert beer-review analyst.

Compare two reviews written by the same person only for the requested aspects.

Aspects:
appearance: color, clarity, head/foam, lacing
aroma: smell, nose, and aroma notes
palate: mouthfeel, body, carbonation, smoothness, texture
taste: flavor, sweetness, bitterness, aftertaste, finish

Labels:
R1 = Review 1 is better for the aspect.
R2 = Review 2 is better for the aspect.
SAME = both reviews contain sufficient evidence with no clear preference.
MISSING = at least one review lacks sufficient evidence for the aspect.

Use only explicit, aspect-specific evidence. For each requested aspect, output its label followed by a concise rationale. Do not discuss unrequested aspects. Preserve the requested aspect order.
```

Recommended user prompt:

```text
Review 1:
{review_1}

Review 2:
{review_2}

Requested aspects: aroma, taste

Return the label and rationale for each requested aspect.
```

Recommended target format:

```text
aroma=R2
Rationale: {long_aroma_rationale}
taste=MISSING
Rationale: {long_taste_rationale}
```

For a single-aspect view, output exactly one label and one rationale:

```text
palate=SAME
Rationale: {long_palate_rationale}
```

The output parser must require exactly the requested aspect set. Missing, duplicated, or extra aspects make the response malformed.

### Label and rationale loss

Long rationale tokens would dominate ordinary token-level cross-entropy. Use an explicit weighted objective.

Recommended default:

```python
LABEL_LOSS_WEIGHT = 0.7
RATIONALE_LOSS_WEIGHT = 0.3
```

For every aspect block:

1. Identify label-token positions.
2. Identify rationale-token positions.
3. Compute mean CE separately for label and rationale tokens.
4. Combine them as:

```python
loss = 0.7 * label_ce + 0.3 * rationale_ce
```

Then average the combined loss across examples. Do not use total token count as the implicit weight because a 60-word rationale would overwhelm a short label.

The configured values and actual label/rationale token counts must be printed before training and saved in the run manifest.

### Long-rationale validation

The deterministic filter should validate form, not claim to fully judge semantic correctness.

For each requested aspect, check:

- The aspect exists exactly once.
- The label is one of the allowed labels for the active format.
- The rationale is present and reaches EOS.
- Word count is within configured minimum and maximum bounds.
- No unrequested aspect heading appears.
- No explicit label or verdict contradicts the gold label.
- The rationale does not contain unsupported-format markers or generation artifacts.

Suggested settings:

```python
MIN_RATIONALE_WORDS = 20
MAX_RATIONALE_WORDS = 60
```

Length alone is not a quality metric. Also audit a fixed random sample from each aspect and each label before training.

### Inference and aggregation

The final task still requires four aspect predictions. Use the selected inference policy to create partial requests and then join them by `source_id`.

#### Recommended inference policy

Use two calls per review pair:

```text
Call 1: requested_aspects=[appearance, aroma]
Call 2: requested_aspects=[palate, taste]
```

Aggregate into:

```json
{
  "id": 123,
  "labels": {
    "appearance": "R1",
    "aroma": "R2",
    "palate": "SAME",
    "taste": "MISSING"
  },
  "rationales": {
    "appearance": "...",
    "aroma": "...",
    "palate": "...",
    "taste": "..."
  },
  "partial_outputs": [
    {"requested_aspects": ["appearance", "aroma"], "raw_output": "..."},
    {"requested_aspects": ["palate", "taste"], "raw_output": "..."}
  ]
}
```

If one partial call is malformed, preserve valid results from the other call and mark only the affected aspects as parse failures. Support a configurable retry for the failed partial request.

For controlled experiments, evaluate both:

```python
INFERENCE_ASPECTS_PER_REQUEST = 2  # primary, two calls per pair
# or
INFERENCE_ASPECTS_PER_REQUEST = 1  # ablation, four calls per pair
```

Do not mix these two inference policies inside the same reported test result.

### Evaluation

After aggregation, calculate the normal project metrics from the four joined labels:

- Accuracy, precision, recall, and F1 overall.
- Metrics per aspect.
- Metrics per scored class using the baseline TP/FP/FN/TN definitions.
- Micro F1, macro-class F1, and macro-aspect F1.
- Pair exact-match accuracy after all four aspects are available.
- `MISSING` is excluded from scored classes according to the baseline metric implementation.

Also report aspect-wise generation metrics:

- Parse success rate per aspect.
- Complete four-aspect aggregation rate.
- Mean and p95 rationale words per aspect.
- Mean generated tokens per request.
- Label–rationale deterministic conflict count.
- Inference seconds per partial request and per complete review pair.
- Review pairs per second after aggregation.
- Peak allocated/reserved VRAM and process RAM.
- Retry count and retry success rate.

Inference cost comparisons must use complete review pairs rather than raw model calls.

### Proposed settings at the top of the notebook

```python
LABEL_FORMAT = ["semantic"]
STUDENT_MODEL = "Qwen/Qwen3-1.7B"
TEACHER_ASPECTWISE_PATH = "/kaggle/input/.../teacher-aspectwise-long.jsonl"
DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"
OUTPUT_DIR = "/kaggle/working/sudo_student_aspectwise"

VIEW_POLICY = "paired_plus_one_balanced"
ASPECTS_PER_REQUEST = [1, 2]
INFERENCE_ASPECTS_PER_REQUEST = 2

MIN_RATIONALE_WORDS = 20
MAX_RATIONALE_WORDS = 60
LABEL_LOSS_WEIGHT = 0.7
RATIONALE_LOSS_WEIGHT = 0.3

NUM_GPUS = 2
QUANT_4BIT = True
SEED = 42

TRAIN = {
    "epochs": 2,
    "learning_rate": 2e-4,
    "batch_size": 1,
    "gradient_accumulation": 4,
    "weight_decay": 0.01,
    "max_input_tokens": 1536,
    "max_train_tokens": 1792,
    "gradient_checkpointing": True,
    "logging_steps": 20,
}

EVAL = {
    "batch_size": 1,
    "max_new_tokens": 256,
    "print_samples": 2,
    "retries": 1,
}
```

Token limits are initial values only. Before training, measure input, target, and total token distributions for every view type. Print median, p95, maximum, and overflow counts. Do not silently truncate inputs or rationale targets.

### Notebook pipeline

#### Stage 1: load and validate data

- Load original splits.
- Load long-rationale Teacher data.
- Validate IDs, hashes, gold labels, requested aspects, contract, EOS, and rationale form.
- Reject invalid records with grouped reasons.

#### Stage 2: create aspect-wise views

- Derive views after the original split is known.
- Preserve canonical aspect order.
- Ensure all four aspects are covered for every source row under the selected policy.
- Save view metadata and a reproducible manifest.
- Report counts by `aspect_count`, requested-aspect combination, aspect, and label.

#### Stage 3: tokenize and inspect

- Build full prompts and targets.
- Print one or two complete samples for every view size.
- Report input, target, and total token distributions.
- Report actual label and rationale token proportions.

#### Stage 4: train

- Train LoRA with DDP when two GPUs are selected.
- Use weighted label/rationale loss.
- Display `tqdm` progress.
- Log train loss components separately: total, label CE, and rationale CE.
- Save a checkpoint after every epoch in `OUTPUT_DIR/checkpoints/`.

#### Stage 5: validation after every epoch

- Predict partial outputs using the configured inference grouping.
- Aggregate all four aspects per source row.
- Print label metrics and rationale diagnostics.
- Print random complete prompts, raw partial outputs, parsed outputs, and gold targets.

#### Stage 6: final test

- Run the same fixed inference policy used for validation.
- Save raw partial responses as well as aggregated predictions.
- Produce JSON and HTML reports.
- Include runtime and memory metrics based on complete review pairs.

### Output artifacts

```text
OUTPUT_DIR/
  <label_format>/
    aspectwise_views_manifest.json
    aspectwise_train_views.jsonl
    teacher_data_audit.json
    token_length_report.json
    train_metrics.jsonl
    validation_history.csv
    test_partial_outputs.jsonl
    test_aggregated_predictions.json
    test_report.html
    manifest.json
  checkpoints/
    <short-checkpoint-name>/
```

### Experiments to compare

Keep all model and optimizer settings fixed when comparing grouping policies.

1. Two aspects per request (`paired_only`): two inference calls per pair.
2. One aspect per request (`single_only`): four inference calls per pair.
3. Mixed 1–2 aspect training with two-aspect inference (`paired_plus_one_balanced`): recommended main run.
4. Short Teacher evidence versus long Teacher rationale, if both valid datasets exist.

Compare label F1, pair exact match, rationale validity, complete aggregation rate, wall time per review pair, and peak memory.

### Acceptance checks for future implementation

1. Every training record stores `requested_aspects` and `aspect_count` metadata.
2. Every prompt and target contains only the requested aspects.
3. Aspect order is canonical and reproducible.
4. Views are created after dataset splitting; no source pair crosses splits.
5. Every source row has all four aspects covered by its derived views.
6. One-aspect views produce exactly one label and one rationale.
7. Two-aspect views produce exactly two labels and two rationales.
8. Long-rationale targets satisfy the configured length contract.
9. Label and rationale losses are computed and logged separately.
10. Long rationales cannot dominate loss merely through token count.
11. Validation and test aggregate partial outputs into exactly four aspects per source row.
12. A malformed partial response does not discard valid results from another partial response.
13. Metrics match the existing baseline TP/FP/FN/TN implementation.
14. Runtime is reported per complete review pair, including all partial calls.
15. Checkpoints are saved after every epoch under `OUTPUT_DIR/checkpoints/`.
