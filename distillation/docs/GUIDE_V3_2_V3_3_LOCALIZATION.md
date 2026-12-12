# Rationale V3.2 / V3.3 — generation with auxiliary localization

Both versions extend **Rationale V3.1**, keeping its pretrained CausalLM/LM head, prompts, Gold format, splits, importer and evaluator. They do not use the V8/V9 label classification heads. Localization predicts where the **selected Teacher evidence** occurs; these masks are incomplete weak annotations, not exhaustive aspect/sentiment annotations.

## Run on Kaggle

Each run has its own standalone notebook with complete settings and a distinct `OUTPUT_DIR`. **Import, attach the two datasets below, enable Internet / 2×T4, and Run All. No settings edit or helper upload is required.**

| Run | Notebook in `3/` | Objective | `lambda_loc` | Output folder under `/kaggle/working/` |
|---|---|---|---:|---|
| A | `SUDO_Student_Rationale_V3_2_GoldOnly_Control.ipynb` | Gold labels only | 0.0 | `student_v3_2_rationale_gpt0611_runA_loc0` |
| B | `SUDO_Student_Rationale_V3_2.ipynb` | Gold labels + localization | 0.1 | `student_v3_2_rationale_gpt0611_runB_loc01` |
| C | `SUDO_Student_Rationale_V3_3_NoLocalization_Control.ipynb` | Gold labels + separate evidence generation | 0.0 | `student_v3_3_rationale_gpt0611_runC_loc0` |
| D | `SUDO_Student_Rationale_V3_3.ipynb` | Gold labels + separate evidence generation + localization | 0.1 | `student_v3_3_rationale_gpt0611_runD_loc01` |

Compare **B−A** and **D−C** on validation. Start with A/B, then C/D; on two accounts A and B can run in parallel, followed by C and D. All runs start from the same base Student, not from each other's checkpoints. They keep the same 3,320 Gold pairs, frozen 1,660 Teacher IDs, seed42, 3 epochs, effective batch8 and planned1,245 optimizer updates. Only C/D include evidence-generation sequences. Controls retain the localization module/computation with coefficient0 to keep the loop and initialization comparable; A has no Teacher-derived training loss. Runtime metadata records the effective configuration; notebook `preset_defaults` describes the shipped settings, not training results.

Attach these existing datasets, enable Internet and **2×T4**, then Run All:

```text
/kaggle/input/datasets/nhphuoc/data-training
/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl
```

Python helpers and the reference selection manifest are embedded. No additional upload/checkpoint is required. `SOURCE_SPANS_PATH=None` builds the sidecar locally before loading model weights. `PREPARE_ONLY=True` stops after alignment/token preflight; `False` starts training. No Teacher/API calls are made.

Defaults retain V3.1's Qwen3-1.7B, NF4 + double quantization, 3 epochs, LR 2e-4, LoRA16/32/dropout0.05, seven projections, weight decay0.01, gradient clipping1.0, batch/GPU1 and accumulation4. Input cap2048, total cap2560; reviews are not truncated. T4 uses **FP16 + GradScaler**, with BF16 allowed only on native-capable hardware. The V3.1 parent is unchanged. All four presets add `TRAIN["warmup_ratio"]=0.03`: linear warmup for `ceil(1245×0.03)=38` successful scheduler advances, then linear decay against the planned1,245-update budget. This is an experimental project setting, not a claimed SUDO optimum. Validation selects the best macro-F1 checkpoint; `RUN_TEST=True` evaluates it using unchanged label/MISSING semantics. Inference is greedy with thinking disabled and a40-token label cap; raw predictions are saved for checking completeness.

Localization runs B/D use these experimental defaults (A/C set only `lambda_loc=0.0`):

```python
LOCALIZATION = {"projection_dim": 128, "lambda_loc": 0.1, "rho": 0.1}
EVIDENCE_LOSS_WEIGHT = 1.0  # V3.3; verified GPT06/11 V3.1 reference value
```

These are initial experimental settings, not claimed optimal or derived from a PU risk estimator. V3.2 does not render/tokenize an evidence-generation task; its effective evidence-generation coefficient is zero.

## Memory check before the main run

For V3.3 in particular, one original pair can flatten into **two task sequences**. `batch_size=1` therefore has a larger footprint than V3.2.

1. Set `MEMORY_SMOKE_ONLY=True`, leave `PREPARE_ONLY=False` and `RESUME_CHECKPOINT_PATH=None`, then Run All on **2×T4**.
2. The worker chooses the selected pair with the largest `number_of_sequences × padded_length` (ties by total length/ID), with both label and evidence tasks for V3.3. Every GPU/microbatch uses this probe at the configured batch size and full accumulation count, through forward, backward and optimizer step. The same pair is repeated **only inside this disposable memory probe**.
3. It stops after one successful optimizer update, allowing at most3attempts for GradScaler overflow recovery. Warmup initially has LR0 under the usual linear-warmup convention; the optimizer still executes and allocates its state. A passed probe does not establish learning quality. OOM writes the failing rank's report before propagating the error; the combined report may be absent if DDP aborts.
4. Inspect `OUTPUT_DIR/semantic/rationale/memory_smoke/report.json` and `rank0.json`/`rank1.json`, plus `memory_smoke.log`. Reports contain pair/task lengths, attempted/successful/skipped updates, and peak allocated/reserved bytes **on each rank**. Peaks include resident model memory and the training step after resetting peak counters.
5. Set `MEMORY_SMOKE_ONLY=False` and Run All for the main experiment. The probe worker exits and its modified weights/optimizer are discarded; main training starts fresh. No validation/test, adapter, epoch checkpoint or completed training manifest is produced by the probe. The probe flag is separate from the training key.

A passed longest-pair probe is a targeted check, not a guarantee against every later memory issue. No automatic truncation, task removal or `logits_to_keep` change is applied. If this probe OOMs, response-position LM projection is a separate next optimization: [Qwen3 v4.56.2](https://huggingface.co/docs/transformers/v4.56.2/en/model_doc/qwen3) exposes `logits_to_keep`, but its returned positions must be aligned with shifted CE targets. Do not enable it without that mapping and loss/gradient checks.

## Data and selection

The default reference is the actual GPT06/11 Rationale V3.1.0 selection manifest, not a new mining/balancing run. Teacher SHA256, original Gold/sample hashes, selected priorities and IDs are checked. There are **3,320 Gold pairs and 1,660 selected High IDs**. Alignment errors never replace IDs, reduce the Gold pool, or backfill a quota. To use another Teacher/selection, provide its real `SELECTION_MANIFEST_PATH`; a mismatched Teacher/Gold hash fails before training.

The sidecar preserves every original train ID, both review hashes, importer-winning Teacher record/line provenance, original and canonical evidence, chunk status, source quotes and offsets. Raw Teacher JSONL and Gold CSV are never overwritten. When duplicate Teacher IDs exist, provenance follows the importer winner, not the last raw line.

Offline flow:

```text
Teacher JSONL + original Gold rows + existing selected IDs
  → exact/normalized contiguous chunk matching in the corresponding review only
  → Unicode [start,end) source spans and quote checks
  → full rendered-chat token offsets and masked token targets
```

Exact matches are preferred; fallback permits NFKC, case, punctuation and whitespace normalization with offsets mapped back to the original string. No token-set/fuzzy semantic matching. Unresolvable repeated occurrences are ambiguous. Any bad chunk disables localization for that whole review/aspect, while other groups and Gold remain. Duplicate/overlapping spans are merged for masks, retaining chunk provenance.

**NONE is ignored for localization**, not converted into an all-negative review. Unselected pairs and invalid groups are also ignored. Background means unselected review tokens for a valid group, with small weight; it is not confirmed absence of aspect information.

## Forward and loss

Main label input remains the original system prompt + reviews, without Teacher evidence, source markers, audit status or Gold response text. Gold is only the teacher-forced response target. Localization uses final decoder token states plus the last **input-prefix** state, before any Gold response:

```text
reviews → existing label-task CausalLM forward → pretrained LM head → four labels
                         └ final token states + input-prefix state
                           → small shared auxiliary head → four independent token logits
```

The auxiliary head does not replace/project the main LM prediction path. It reads the final decoder output through a hook, without a second Qwen forward, all-layer hidden-state outputs, attention outputs, or a forced attention backend. Pair context sees both reviews; it does not turn earlier causal token states into bidirectional states.

For valid review/aspect group g:

```text
L_group = mean positive-token BCE + rho × mean weak-background-token BCE
L_loc(pair) = mean L_group over that pair's valid groups; zero if none

V3.2: L_pair = L_label + lambda_loc × L_loc
V3.3: L_pair = L_label + lambda_e × L_evidence_generation + lambda_loc × L_loc
L_batch = mean L_pair over ORIGINAL pairs
```

Label/evidence losses retain V3.1 response-token means, including EOS. A selected pair's evidence task remains a separate prompt and sequence. Invalid localization does not cancel its otherwise eligible evidence-generation target. A token may be positive for multiple aspects; the head uses BCE, not a softmax over aspects. Ignore positions use masks, never a valid BCE target of -100.

Default budget: one Gold objective per pair/epoch; **415 optimizer windows/epoch, 1,245 total**. V3.2 has3,320 sequences/epoch; V3.3 has4,980. Evidence generation adds compute, not a second Gold coefficient. DDP/accumulation divide by the real original-pair count in each window, including partial windows. A compute-only zero-loss dummy may synchronize an empty rank in tiny uneven runs; it is never counted as a Gold exposure. Default3,320 needs no such dummy.

Encoded pairs use the reference manifest order independently of `SEED`. The epoch sampler alone uses `SEED + epoch`; changing to seed123 preserves selected Teacher IDs and every Gold pair.

The explicit pair-window loop retains the parent optimizer family (paged AdamW8bit for NF4), bias/norm decay exclusion, 3% linear warmup followed by linear decay, clipping1.0 and seed42. Set `TRAIN["warmup_ratio"]=0.0` only for an explicit zero-warmup control. Ratio, resolved warmup count, planned budget and success-only advance policy enter the training key/checkpoint metadata. Resume restores the scheduler and asserts its position equals successful optimizer updates. Shuffle implementation differs from HF Trainer; objective equivalence is tested, **bitwise full-training parity is not claimed**.

## Evaluation and checkpoints

Validation/test: reviews only → original LM generation → original parser/evaluator. The auxiliary head is not executed. Best checkpoint selection remains validation macro-class F1, with the parent's strict-greater tie policy. Both GPUs handle validation/test shards.

**MISSING/NONE evaluation semantics are unchanged:** PRF is over R1/R2/SAME; Gold MISSING + predicted MISSING is excluded from PRF, Gold MISSING predicted as a real class counts FP, and real Gold predicted MISSING counts FN. Teacher evidence `NONE` does not modify these rules or Gold labels.

Epoch checkpoints are under `OUTPUT_DIR/checkpoints/`, named with model, semantic format, version, epoch and UTC datetime. They contain LoRA, localization head/config, tokenizer, optimizer/scheduler/scaler, per-rank RNG and selection/span/config provenance. Best inference adapter is under `OUTPUT_DIR/semantic/rationale/adapter/` and also includes the auxiliary head for audit; label generation needs only its normal LoRA/tokenizer files.

Resume with `RESUME_CHECKPOINT_PATH` pointing at a full epoch checkpoint, retaining the same `OUTPUT_DIR`, config and source/data hashes. The earlier best adapter must remain available. A different completed run key is rejected before replacing its preprocessing artifacts. Changing only `RUN_TEST` does not change the training key; cached completed training can run the test afterwards. Train and validation rows are hashed into training provenance. Test rows are separate: changing test data invalidates evaluation, without changing the training key. The evaluation key also covers best-adapter file hashes, generation settings, tokenizer, and evaluator/generation source.

`MODEL_REVISION="main"` resolves to an immutable Hub commit before tokenization; model and tokenizer both load that SHA. Resume/completed runs reuse their recorded SHA, with runtime model/tokenizer identity checks. Set an explicit commit SHA to pin a new run across sessions. No model weights are loaded during this resolution.

Epoch checkpoints and the completion manifest record cumulative `attempted_updates`, `successful_optimizer_updates`, and `scaler_skipped_updates`; resume restores all three. `actual_optimizer_steps` means successful updates. The planned1,245 windows are attempts, not a guarantee of1,245 successful updates. An FP16 overflow is logged, skipped by GradScaler, and does not advance the scheduler or replay Gold pairs. Missing gradient paths still fail. Non-quantized training explicitly enables non-reentrant gradient checkpointing when requested, with a runtime assertion.

## Commands from repository root

Generate notebooks after shared-source edits:

```bash
python3 -B distillation/experiments/resources/build_localization_notebooks.py
```

Build the real source-span sidecar offline (no model inference):

```bash
python3 -B distillation/experiments/resources/evidence_source_spans.py \
  --teacher distillation/experiments/chatgpt_teacher_enhanced_2026-11-05/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl \
  --gold-train data/sudo/data/reviews/beer-com-reviews_train.csv \
  --selection distillation/results/student/student-qwen3-1.7b-v3.1.0-rationale-teacher-gpt0611-semantic-2026-11-14-complete-k1660-w1/teacher_priority_selection.json \
  --output distillation/results/teacher/gpt0611-localization
```

Add `--validate-only` to that command to validate saved joins/hashes/quotes without rebuilding. CPU tests/tiny-model smoke, with offline mode and no weight downloads:

```bash
python3 -B -m unittest distillation.tests.test_rationale_localization -v
```

Full V3.2/V3.3 training is the final Run All cell of the respective standalone notebook, not the offline source-span CLI. Full training/Teacher generation was **not** run during implementation.

## Artifacts and checks already performed

Real-data sidecars and audit samples: `distillation/results/teacher/gpt0611-localization/`:

- `source_spans.jsonl`, `source_spans.meta.json`: full train IDs, alignment provenance and selected/non-selected coverage by aspect/side.
- `alignment_audit_30.jsonl`: valid, NONE and ambiguous examples with offsets, quotes/context and ignore reasons.
- `token_preflight.json`: saved real Qwen tokenizer full-sequence checks; label/evidence IDs and response masks match V3.1 on all eligible tasks; val/test caps checked without Teacher targets.

Measured source coverage before training: selected13,280 groups =9,713valid +3,483NONE +84ambiguous; **1,655 selected pairs have a valid group**. Five selected pairs have no localization but retain Gold/evidence-generation objectives as appropriate. This measures span usability, not semantic evidence quality.

Real-token preflight measured maximum label input1,287, label total1,301 and evidence total1,454 tokens. Validation/test label-input maxima1,218/954. Current caps2048/2560 have headroom. No Qwen weights were downloaded/run for these measurements.

CPU checks exercised chunk normalization/offsets, ambiguity, dedup, token boundaries, overlap, padding/response/few-shot exclusion, original-pair loss parity at lambda_loc0, empty groups, finite head/LoRA gradients, a single LM forward, causal response leakage, mask independence, accumulation, tiny-model updates for both versions, save/load and head-free generation. Main prompts/data/metric source is copied verbatim from V3.1. The original full suite was not rerun after later edits. Targeted review-regression checks are described below. Two-process Gloo initially failed to resolve the local loopback interface; an explicit-interface fallback is included but unverified. **Qwen/NF4/NCCL two-GPU smoke and full training remain unrun.**

Training emits `preflight.json`, `provenance.json`, `training_audit.json`, per-rank events, validation predictions/metrics, `manifest.json`, and test predictions/`metrics.json`. Logs separate label/evidence/localization losses and weighted contributions, Gold/selected/guided counts, positive/background scores/counts, token selection rate and Teacher-token recall at a fixed10% review-token budget. These are **weak Teacher-mask agreement**, not ground-truth evidence accuracy or proof of causal benefit. Sigmoid scores are uncalibrated. With positive/background group means and rho0.1, a constant score can minimize that restricted loss near0.909: a high fraction above0.5 is therefore not success by itself. Read positive-minus-background score separation, Teacher-token precision and recall at fixed10% coverage together. The objective is unchanged.

Alignment only verifies source positions. For `not sweet` → `sweet`, alignment can be valid while the Teacher omitted a meaning-changing negation. The omitted word can receive weak-background supervision. Existing `alignment_audit_30.jsonl` includes source contexts to review these cases. There is no semantic-quality guarantee, automatic repair, or corpus regeneration; distinguish mapping correctness, qualifier completeness and comparative label usefulness.

## Review fixes (20/11/2026)

Confirmed and fixed: training-seed coupling to manifest order; early AMP overflow blocked by gradient debug; attempted steps mislabeled as actual; missing non-quantized gradient-checkpointing enable; incomplete training/evaluation identity and unpinned model/tokenizer; duplicate external sidecars hidden by a dict; prompt/padding vocabulary logits unnecessarily upcast for CE. Sparse response CE keeps the same task/pair means and gradients. Full FP16 LM logits are still produced; T4 peak VRAM/longest-pair profiling is not yet measured. The opt-in memory probe below is implemented but has not been run on CUDA.

Targeted CPU regression checks cover alternate sampler seeds/frozen IDs, duplicate-sidecar rejection, sparse-vs-dense loss and gradient equivalence, simulated first-update overflow with one successful scheduler step and no Gold replay, evaluation-key mutation, and generated loader revision/checkpointing wiring. These checks do not replace Qwen/NF4/CUDA GradScaler/NCCL validation. No full training was run. Older checkpoints from before the source/key changes cannot be silently resumed as this implementation.

## Comparisons and research scope

Compare Gold-only (V3.2 lambda_loc0), V3.1 Rationale, V3.2, V3.3, holding Teacher/IDs, Gold updates, seed and backbone settings fixed. V3.3 lambda_loc0 is a same-code generative-objective control. Report tokens/runtime/memory separately; equal Gold updates do not imply equal compute. Random-mask controls are deferred.

This is a causal-LM adaptation of generation + auxiliary tagging, not a reproduction of SeqLab's encoder/ACS pipeline ([SeqLab](https://aclanthology.org/2026.emnlp-main.1531/)). Rationale agreement alone does not establish better label prediction ([Carton et al., 2022](https://aclanthology.org/2022.findings-acl.86/)). The background weight reflects incomplete weak annotation; this implementation does not implement or claim the Conf-MPU estimator ([Zhou et al., 2022](https://aclanthology.org/2022.acl-long.498/)). No F1 improvement is claimed before experiments.

Warmup/memory-probe update: targeted CPU tests cover the38-step schedule, decay, scheduler-state restoration, success-only stepping after a simulated overflow, longest padded-pair choice, isolated tiny-model probe, simulated OOM reporting, and settings generation. GPU memory values remain unmeasured; CPU tests mock CUDA memory APIs and cannot stand in for a Kaggle smoke. Localization loss, rho0.1/lambda_loc0.1, selected IDs and evaluation semantics are unchanged.
