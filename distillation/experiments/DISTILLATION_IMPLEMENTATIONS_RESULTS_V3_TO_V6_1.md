# SUDO distillation: implementations, observed results, and limitations (V3–V6.1)

**Snapshot: 25 October 2026. Language: English. Intended reader: a research reviewer or ChatGPT Work.**

This document is self-contained: the task, implementation differences, numerical results, concrete failure examples, and limits of the evidence are included below. Reading repository hyperlinks or downloading datasets is not required. The companion document, `DISTILLATION_ENHANCEMENT_DIRECTIONS.md`, describes research-inspired proposals; those proposals must not be mistaken for implemented or evaluated features.

The report covers **24 completed local Student runs: nine V3, nine V3.1, two V4, and four V6.1**. V5 and V6 exist in code, but no completed run with their Token Cleaning feature enabled was verified in the local results. This is a snapshot of downloaded artifacts, not a query for newer Kaggle runs.

## 1. Main findings

- The highest observed test Macro-class F1 within this scope is **0.705329**, from **Rationale V3, Student Qwen3-1.7B, Teacher Qwen3-14B V3**. Larger Teacher models therefore do not uniformly underperform in this experiment collection.
- With Teacher 8B V4/P6, the strongest observed V6.1 test result is **0.693124**, using **512 bridge pairs and scale 0.1**. Its validation F1 is lower than the earlier 256-pair/0.1 configuration. A better test score alone does not establish a better configuration.
- V3.1 fixes a training-budget confound: every original train row retains one Gold-label objective and one pair record per epoch. However, Rationale still processes extra evidence sequences, so it does not fix compute or token exposure.
- Raising evidence weight from 0.4 to 1.0 helps three of four recent Student/strategy combinations on test, but hurts Label-First 1.7B. Improvements are also uneven across aspects. Evidence weight is not a universal solution.
- The accepted Teacher pool can contain incomplete evidence even at high priority. A verified selected training example returns `aroma: ... NONE ... NONE` despite an explicit positive aroma statement in one review. Grounding and formatting checks do not certify semantic completeness.
- Bridge runs add training records and optimizer updates. No completed matched Gold-replay control was found. The current results cannot isolate the effect of Teacher evidence from extra Gold exposure, changed scheduling, and additional optimization.
- All 24 runs were rescored from their 410 test predictions using the existing baseline evaluator. Overall and per-aspect precision, recall, F1, and accuracy match the stored metrics within `1e-12`. All 24 have zero invalid test predictions. No training or inference was rerun for this report.

## 2. Task, data, and evaluation

### 2.1 Prediction problem

Each example contains two beer reviews written by the same person. The Student predicts **four labels jointly**, one for each aspect:

| Aspect | Meaning |
|---|---|
| Appearance | Color, clarity, head/foam, and lacing |
| Aroma | Smell, nose, and aroma notes |
| Palate | Mouthfeel, body, carbonation, smoothness, and texture |
| Taste | Flavor, sweetness, bitterness, aftertaste, and finish |

| Semantic label | Meaning used by the prompts |
|---|---|
| R1 | Review 1 is preferred for that aspect |
| R2 | Review 2 is preferred for that aspect |
| SAME | Both reviews contain aspect evidence, but no clear relative preference is established |
| MISSING | At least one review lacks sufficient evidence for that aspect |

The dataset already supplies Gold comparison labels. Teacher generation does not create or replace those labels. The numeric mapping is `1 → R1`, `-1 → R2`, `0 → SAME`, and null/NaN/legacy `2 → MISSING`. All results discussed here use semantic outputs.

### 2.2 Dataset composition and split audit

| Split | Pair rows | Aspect targets | Non-MISSING targets | MISSING targets | Unique authors |
|---|---:|---:|---:|---:|---:|
| Train | 3,320 | 13,280 | 8,178 | 5,102 | 332 |
| Validation | 420 | 1,680 | 1,075 | 605 | 42 |
| Test | 410 | 1,640 | 1,062 | 578 | 41 |

Train label counts:

| Aspect | R1 | R2 | SAME | MISSING |
|---|---:|---:|---:|---:|
| Appearance | 657 | 619 | 941 | 1,103 |
| Aroma | 554 | 499 | 859 | 1,408 |
| Palate | 343 | 356 | 467 | 2,154 |
| Taste | 990 | 941 | 952 | 437 |

Test label counts:

| Aspect | R1 | R2 | SAME | MISSING |
|---|---:|---:|---:|---:|
| Appearance | 83 | 80 | 106 | 141 |
| Aroma | 72 | 57 | 108 | 173 |
| Palate | 54 | 51 | 76 | 229 |
| Taste | 117 | 110 | 148 | 35 |

An exact-text audit, after case folding and whitespace normalization, found **zero shared review texts, zero shared unordered review pairs, and zero shared author names between any two splits**. This rules out those specific forms of overlap; it is not a semantic near-duplicate audit.

Reviews are reused within each split: 3,320 train rows contain 1,661 distinct normalized review texts and 3,316 distinct unordered text pairs. Validation has 210 distinct review texts; test has 205. Thus, “3,320 unique pairs” in a training manifest means 3,320 distinct row IDs, not 3,320 statistically independent text pairs. For a final paper, uncertainty estimates should account for within-author/review dependence rather than assume every aspect prediction is independent. No split was changed.

### 2.3 Metric semantics

The headline score is **test Macro-class F1**, computed by pooling aspect-level confusion counts and then averaging F1 over `R1`, `R2`, and `SAME`. It is **not** the mean of the four aspect F1 values and is **not** four-class F1 including MISSING.

The existing baseline semantics are preserved:

- Gold MISSING, prediction MISSING: excluded from three-class TP/FP/FN.
- Gold class, prediction MISSING: FN for the Gold class.
- Gold MISSING, prediction class: FP for the predicted class.
- Wrong non-MISSING class: FN for the Gold class and FP for the predicted class.
- Primary accuracy: correct non-MISSING predictions divided by the 1,062 non-MISSING test targets.
- Pair exact match: all four predictions must match, including MISSING.

Consequently, “MISSING is not an F1 class” does not mean all examples involving MISSING are ignored. Per-aspect Macro-class F1 uses the same rule within an aspect. Evidence text is not part of the main validation/test metric.

The best epoch is selected by validation Macro-class F1, with the recorded tie policy. Test scores are reported for that checkpoint. Gold-label cross-entropy, sometimes measured on a configured subset, is a separate teacher-forced diagnostic; it is not evidence-quality evaluation.

## 3. Teacher supervision: input, output, and actual guarantees

### 3.1 Data flow

```text
Train reviews + four Gold labels
    + system rules + worked examples
    → frozen pretrained Teacher inference
    → four aspect-evidence lines
    → deterministic validation / retry of invalid generations
    → accepted supervision joined to the original train row
```

The Teacher is **not fine-tuned** in this pipeline. “Teacher data” means generated supervision. Teacher access to Gold labels is intentional during train-supervision generation. Neither Gold labels nor Teacher evidence is supplied to the ordinary Student validation/test input.

Output contract:

```text
appearance: Review 1: <chunks or NONE> | Review 2: <chunks or NONE>
aroma: Review 1: <chunks or NONE> | Review 2: <chunks or NONE>
palate: Review 1: <chunks or NONE> | Review 2: <chunks or NONE>
taste: Review 1: <chunks or NONE> | Review 2: <chunks or NONE>
```

Chunks use semicolons; spacing around `;` is optional. The word cap applies to the **sum of chunks on one review side of one aspect**, not to a whole pair or a fixed number of chunks. `NONE` records insufficient evidence on a particular review side; for MISSING, evidence from an informative side should still be retained.

### 3.2 Teacher sources actually relevant to these runs

| Source name in this report | Origin and acceptance policy | Available accepted rows | Typical use in evaluated runs |
|---|---|---:|---|
| 8B V3 | Native Qwen3-8B V3 multi-span evidence; strict copied chunks, cap 12 words/side/aspect | 1,683 high | V3: 1,423 selected high rows |
| 14B V3 | Native Qwen3-14B V3 plus a priority mix | 1,313 high + 110 low = 1,423 | V3 and early V3.1: all 1,423 |
| 8B V3-R | Existing V3 generations revalidated/exported under the V4 contract; **not regenerated with the P6 prompt** | 1,683 high + 250 low = 1,933 | V4/V6.1: 1,423 high rows |
| 8B P6 | Fresh Qwen3-8B generation using Teacher V4/P6 | 1,153 high + 649 low = 1,802 | V4/V6.1: 1,423; recent V3.1: 900 |

Native V3 checks individual contiguous chunks in the correct source review, ignoring case, punctuation, and whitespace differences. V4 permits shortened/noncontiguous evidence if every normalized output word occurs in the corresponding review. High priority retains the stricter V3-style grounding and 12-word cap; low priority can include relaxed token grounding, 13–14-word sides, or permitted layout recovery. Exact low-priority eligibility also depends on the Student import policy; priority alone is not sufficient to bypass revalidation.

The P6 corpus processed all **3,320 requests**: 1,802 accepted and 1,518 rejected. “Complete” therefore means generation coverage is complete, not that every pair has accepted evidence. All original Gold rows remain usable for Student label training.

P6 adds or clarifies independent review-side inspection, retaining an informative side for MISSING, evaluative context rather than assuming stronger intensity is better, contextual aspect recognition, two worked examples including two meanings of SAME, and retry instructions that regenerate without requiring full sentences. Its configured input cap is 2,560 tokens; generated evidence cap is 14 words per side/aspect, with 12 as the stricter high-priority boundary. The generation limit and word cap are different constraints.

**What acceptance does not prove:** source words can be present while an aspect is misidentified, relevant words are omitted, polarity or scope is distorted, or the selected descriptors do not explain a relative preference. Token-set grounding does not preserve source word order or negation attachment by itself. High/low is an operational validity tier, not a verified semantic-quality score. No additional model-based evidence audit is used.

## 4. Student methods and version differences

Let `x` be the two reviews and task instructions, `y` the four Gold labels, and `e` the Teacher evidence. Losses below are response-token cross-entropies; prompt and padding tokens are masked. All main label targets retain the four aspects, including MISSING.

### 4.1 Rationale versus Label-First

**Rationale uses two tasks on the same Student model:**

```text
Label task:    system + two reviews → four Gold labels
Evidence task: system + two reviews → four Teacher evidence lines
Validation/test: label-task system + two reviews → four predicted labels
```

Evidence is a target, not an input to the ordinary label task. Separate instructions distinguish the tasks. The label task is not required to generate evidence before making a decision. Auxiliary evidence gradients can affect the shared model, but the design does not ensure that a predicted label is causally based on the generated evidence.

**Label-First uses a combined response on evidence-supervised examples:**

```text
Input:  system + two reviews
Target: appearance=... aroma=... palate=... taste=...
        <EVIDENCE>
        appearance: Review 1: ... | Review 2: ...
        aroma: Review 1: ... | Review 2: ...
        palate: Review 1: ... | Review 2: ...
        taste: Review 1: ... | Review 2: ...
```

Other examples stop after the label line. In validation/test, the same task context receives only the reviews. The parser scores the first label line; an evidence suffix, if generated, is not scored and the short generation budget need not complete it. Under causal attention, preceding label tokens cannot attend to later evidence tokens. This is answer-first auxiliary supervision, not evidence-first reasoning at inference.

### 4.2 Version map

| Student version | Main implementation | Evidence selection / budget | Observed local status |
|---|---|---|---|
| V3 Rationale | Separate label/evidence task sequences; mean loss per sequence | Append auxiliary records to all Gold rows; high-before-low selection | Evaluated |
| V3 Label-First | Label line then evidence; label token weight 8, auxiliary weight 1 | All Gold label-only records plus selected combined records | Evaluated |
| V3.1 Rationale | One pair record containing one label sequence and optional separate evidence sequence; additive pair loss | Explicit evidence quota; recent runs use label-balanced selection | Evaluated |
| V3.1 Label-First | One sequence per pair; optional evidence suffix; additive section-mean loss | Same fixed pair budget and recent balanced selector | Evaluated |
| V4 | V3-style appended mix, plus evidence curriculum; Label-First adds section normalization | High-before-low quota; optional swap augmentation | Rationale evaluated; no completed Label-First result verified |
| V5 | V4 + Token Cleaning | Mask selected auxiliary lexical-token losses using frozen scoring models | Implemented; no enabled-feature result verified |
| V6 | V5 + evidence-to-label bridge | Retains Token Cleaning and adds bridge/replay records | Implemented; no enabled-feature result verified |
| V6.1 | **V4 + bridge, independently of V5** | Same base mix as V4 plus bridge/replay records; no Token Cleaning | Rationale evaluated; no completed Label-First result verified |

V3.1 is a separate fixed-budget branch, not a component inherited automatically by V4–V6.1. Student version and Teacher data version are independent. A Student V3.1 can use Teacher V4 evidence when explicitly configured for that contract.

### 4.3 V3: sequence mix and weighted label section

For `N = 3,320` and label-only fraction `f = 0.7`, the appended quota is:

```text
K = round(N × (1 − f) / f) = 1,423
Training records = N + K = 4,743
```

For Rationale these are 3,320 label sequences plus 1,423 evidence sequences. For Label-First they are 3,320 label-only sequences plus 1,423 combined sequences. The latter also repeats Gold labels on the selected combined records; it is not the same Gold-label exposure as Rationale.

Rationale averages response CE within each sequence, then averages sequence losses. Therefore a long evidence response does not dominate merely by contributing more token positions to a global token sum. Label-First V3 uses:

```text
L_combined = (8 × sum(label-token CE) + sum(aux-token CE))
             / (8 × number_of_label_tokens + number_of_aux_tokens)
```

Thus, `8:1` token weights are not an 8:1 section-loss ratio. A longer evidence suffix changes the aggregate label/evidence coefficient. Label spans are aligned to the full tokenized target, rather than inferred from an independently tokenized label prefix.

### 4.4 V3.1: fixed pair/update budget and label-balanced evidence selection

Each original row appears once per epoch as a pair record, and always has label supervision:

```text
L_pair = L_label + λ × I(pair selected for evidence) × L_evidence
L_batch = mean of L_pair over original pair records
```

Gold-label loss keeps coefficient 1. Missing evidence contributes zero auxiliary loss. The Rationale collator flattens one or two task sequences per pair and maps the losses back to the owner pair. Label-First computes means for the label and evidence sections of one sequence. Both methods average over pairs, not over whichever task sequences happen to be present in a batch.

With `K=900`, all 3,320 pairs receive label supervision; 900 also receive evidence supervision and 2,420 do not. Rationale processes **4,220 task sequences per epoch**, whereas Label-First processes **3,320 sequences**, with longer targets on 900 of them. Neither claim implies equal token compute to a label-only control.

The recent selector is determined **in code**, not by manually editing the Teacher data. It selects eligible row IDs under 16 marginal constraints: four labels for each of four aspects. For every aspect/label group:

```text
abs(P(label | evidence-selected) − P(label | not-selected)) ≤ max_gap
```

Recent runs use `max_gap=0.05`. An integer program prefers high over low priority subject to these constraints, with seeded tie costs. If configured, it can reduce an infeasible requested quota; logs report the actual quota and composition. It does not enforce all joint four-label combinations or equalize class frequencies. It approximates the original dataset marginals rather than making all labels equally common.

All eight recent P6 V3.1 runs selected the exact same **900 IDs = 857 high + 43 low**. Their maximum selected-versus-unselected marginal gap is 5.00 percentage points; the same-quota high-first reference gap was 18.76 points. This verifies balance, not an F1 benefit from balance: no matched unbalanced-selector run is included in those eight results.

**Fraction and loss weight are different knobs.** Evidence coverage is `K/N = 27.11%`; λ is the loss coefficient on selected pairs. In expectation, the auxiliary coefficient is approximately `λ × K/N`, before differences in actual CE values. With λ=0.4 it is about 0.1084; with λ=1.0 it is about 0.2711. By comparison, V3's 70:30 Rationale sequence mix has auxiliary/main relative sampling coefficient `0.3/0.7 ≈ 0.4286`. These are accounting comparisons, not equivalent optimization trajectories. A numeric λ near 0.4 is not automatically equivalent to the earlier 70:30 mix; Teacher source, quota, normalization, and updates also matter. Label-First has the additional repeated-label and section-weighting differences.

An earlier V3.1 Label-First run used Teacher 14B V3, λ=0.3, 1,423 evidence pairs, and the earlier high-first selector. It is reported separately rather than treated as a member of the recent balanced 900-pair sweep.

### 4.5 V4 enhancements

**H1 — section-normalized Label-First loss.** Compute separate label/evidence mean CEs, then use a fixed section coefficient:

```text
L_combined = α × mean(label CE) + (1 − α) × mean(evidence CE)
```

`SECTION_ALPHA=None` derives α as the mean of the earlier weighted-token coefficients over selected targets. This makes the coefficient independent of each example's evidence length while retaining a comparable aggregate scale. Label-only records have their normal label objective. H1 does not affect the evaluated Rationale runs.

**H4 — frozen-score curriculum.** A frozen base Student, or an explicitly configured reference, scores lexical evidence-token NLL. Auxiliary records are ordered from easier toward harder using a seeded mixture of difficulty rank and random priority. At three epochs, default strength decays **0.6 → 0.3 → 0**. Gold slot locations are preserved and all auxiliary slots are used each epoch. It changes order, not quota, and does not measure whether evidence improves Gold-label prediction.

**H6 — optional review swap.** Replace a configured fraction of label-only slots by a swapped review order, mapping R1↔R2 and leaving SAME/MISSING unchanged. It does not append extra examples. **All evaluated V4/V6.1 runs here used `SWAP_FRACTION=0.0`**, so no reported gain can be attributed to swap augmentation.

### 4.6 V5: Token Cleaning

The current default retains 60% of eligible lexical evidence tokens per auxiliary example, selected by:

```text
score(token) = NLL_frozen_base(token) − NLL_frozen_reference(token)
```

Higher scores are retained. The reference must be a compatible trained V4 adapter of the same Student model/strategy; model identity and provenance are checked. Training still initializes a fresh Student from the base model rather than continuing that reference checkpoint.

Cleaning masks auxiliary **loss positions**. It does not delete input/target tokens from the causal context or shorten the sequence. Labels, structural tokens, NONE, and EOS are protected. Retained lexical-token losses are normalized over retained positions. Controls `random` and `off` exist. The curriculum also uses the configured reference scores, so comparisons must match that reference or account for the changed curriculum difficulty source.

The motivation is to focus supervision on learnable/useful lexical information. The score itself is not a semantic-quality certificate. There are no verified enabled-feature results here, so effectiveness, training speed, and optimal retention remain untested. Extra offline scoring is required; shorter context or lower VRAM should not be claimed merely from masking loss.

### 4.7 V6 and V6.1: evidence-to-label bridge

The bridge adds a third training task on selected evidence-supervised train rows:

```text
Input:  system + two reviews + Teacher evidence
Target: all four Gold labels
```

Its per-example loss is multiplied by `task_scale`. V6 includes V5 Token Cleaning; **V6.1 removes that dependency and adds bridge directly to V4**. Both offer:

| Mode | Extra branch input | Extra branch target | Purpose |
|---|---|---|---|
| evidence | Reviews + Teacher evidence | Four Gold labels | Evidence-to-decision supervision |
| replay | Same selected reviews without evidence | Same four Gold labels | Matched extra-Gold/updates control |
| off | No extra branch | — | Base implementation |

Evidence and replay use matching eligible IDs, branch instructions, scale, and planned update budget; eligibility checks both input forms. A reproducibility fingerprint records the shared comparison settings. The reviewed implementation contains this control mechanism, but no completed matched replay result was found.

For Rationale, conceptually:

```text
L_epoch = [sum(label losses) + sum(evidence losses)
           + scale × sum(bridge label losses)] / total training records
```

Actual optimization uses mini-batches and DDP padding. Adding bridge records changes not only the extra loss but also the record average, update count, data order, and LR schedule. `task_scale=0.1` is not “10% of the dataset,” “10% of total loss,” or “10% of gradients.”

Ordinary validation/test remains **reviews → four labels**. Teacher evidence is never supplied there. This is train-only privileged information transfer, not a two-stage evidence-generation inference pipeline. Whether the Student learns to use the evidence branch, rather than ignore it, is not established by label F1 alone.

## 5. Training environment and resource accounting

The recent configurations use Kaggle **2×NVIDIA T4**, Qwen3-1.7B or Qwen3-0.6B, NF4 4-bit loading, LoRA rank 16/alpha 32/dropout 0.05, attention and MLP projection targets, LR `2e-4`, weight decay `0.01`, gradient checkpointing, batch 1 per GPU, gradient accumulation 4, and effective pair/record batch 8. Seed is 42. Recent Student input/total training caps are **2,048/2,560 tokens**, with full reviews and fail-fast length checks rather than silent truncation. Historical V3 run caps must be read from their run settings; they were not uniformly identical to these recent caps.

Student training uses DDP across both GPUs; inference is sharded across replicas. Offline curriculum/scoring can initially occupy one GPU before the two-rank training stage. Per-rank audits verify that both ranks train; single-GPU activity during scoring is not evidence that DDP failed.

Recent V3.1 runs use 415 optimizer updates per epoch: 1,245 for three epochs or 2,075 for five. A 4,743-record V4 mix pads to 4,744 records and uses 593 updates/epoch. Adding 256 bridge records pads 4,999 to 5,000 and uses 625; adding 512 pads 5,255 to 5,256 and uses 657.

For the 1.7B P6 Rationale λ=1 V3.1 run, label target length is median 14 / max 17 tokens, and the 900 evidence targets are median 91 / p95 129.05 / max 168 tokens. Maximum total sequence length in that preflight audit is 1,301, below its configured cap. These are measurements for this run, not a promise that every future bridge/prompt configuration fits.

The V4 P6 auxiliary pool contains **128,051 target tokens**, of which **42,665** are marked lexical evidence tokens. The rest includes aspect/review formatting, separators, NONE, and other protected structure. Only about one third of those target positions are lexical. This identifies a substantial structural component of the auxiliary task; it does not prove that all nonlexical supervision is useless, since NONE and side/aspect structure carry information.

## 6. Completed results

All metric values are decimals. `Epochs/best` means completed training epochs / validation-selected checkpoint epoch. Dates follow curated artifact metadata; historical timestamps can use UTC, while recent artifacts use Asia/Ho_Chi_Minh. A date is an artifact/run date, not a newly inferred wall-clock start time. Run IDs below are local report identifiers.

### 6.1 V3: full historical matrix within scope

| ID | Date | Teacher | Student | Strategy | Epochs/best | Val F1 | Test F1 | Test micro F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|---|
| A01 | 2026-10-03 | 8B | 0.6B | Rationale | 3/3 | 0.643382 | 0.640636 | 0.635505 | 0.633710 |
| A02 | 2026-10-09 | 14B | 0.6B | Rationale | 3/3 | 0.641446 | 0.651539 | 0.646313 | 0.647834 |
| A03 | 2026-10-10 | 14B | 0.6B | Rationale | 5/5 | 0.664881 | 0.658758 | 0.653346 | 0.661959 |
| A04 | 2026-10-12 | 8B | 0.6B | Label-First | 5/3 | 0.652838 | 0.668267 | 0.663198 | 0.660075 |
| A05 | 2026-10-12 | 14B | 0.6B | Label-First | 5/4 | 0.657997 | 0.664526 | 0.659187 | 0.663842 |
| A06 | 2026-10-03 | 8B | 1.7B | Rationale | 3/2 | 0.690291 | 0.677464 | 0.670423 | 0.672316 |
| A07 | 2026-10-09 | 14B | 1.7B | Rationale | 3/3 | 0.680766 | 0.705329 | 0.698694 | 0.705273 |
| A08 | 2026-10-03 | 8B | 1.7B | Label-First | 3/2 | 0.680039 | 0.692800 | 0.687059 | 0.687382 |
| A09 | 2026-10-09 | 14B | 1.7B | Label-First | 3/3 | 0.680056 | 0.688372 | 0.682652 | 0.683616 |

Each V3 run uses 4,743 training records per epoch. The two 14B→0.6B Rationale rows are separate runs with three versus five epochs, not duplicate results or two Student sizes.

### 6.2 V3.1: earlier 14B run and recent 8B/P6 sweep

| ID | Date | Teacher | Student | Strategy | Evidence pairs | λ | Epochs/best | Val F1 | Test F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|---|---|
| B01 | 2026-10-17 | 14B V3 | 0.6B | Label-First | 1423 | 0.3 | 5/4 | 0.657316 | 0.641042 | 0.637476 |
| B02 | 2026-10-22 | 8B P6 | 0.6B | Rationale | 900 | 0.4 | 5/5 | 0.657505 | 0.630745 | 0.631827 |
| B03 | 2026-10-23 | 8B P6 | 0.6B | Rationale | 900 | 1.0 | 5/5 | 0.662265 | 0.657321 | 0.656309 |
| B04 | 2026-10-22 | 8B P6 | 0.6B | Label-First | 900 | 0.4 | 5/5 | 0.662452 | 0.646860 | 0.648776 |
| B05 | 2026-10-23 | 8B P6 | 0.6B | Label-First | 900 | 1.0 | 5/5 | 0.658731 | 0.655475 | 0.655367 |
| B06 | 2026-10-21 | 8B P6 | 1.7B | Label-First | 900 | 0.4 | 3/3 | 0.670224 | 0.688198 | 0.684557 |
| B07 | 2026-10-22 | 8B P6 | 1.7B | Label-First | 900 | 1.0 | 3/3 | 0.676052 | 0.677931 | 0.673258 |
| B08 | 2026-10-21 | 8B P6 | 1.7B | Rationale | 900 | 0.4 | 3/3 | 0.686570 | 0.683737 | 0.676083 |
| B09 | 2026-10-22 | 8B P6 | 1.7B | Rationale | 900 | 1.0 | 3/3 | 0.693264 | 0.691123 | 0.689266 |

Only B01 uses Teacher 14B V3 and the earlier 1,423-pair/high-first configuration. B02–B09 use the same P6 Teacher source, the same selected 900 IDs, the same balance tolerance 0.05, and seed 42. In those eight runs, 1.7B uses three epochs and 0.6B uses five; best epoch is the final epoch for every run. Student-size comparisons therefore do not match epoch/update budgets.

### 6.3 V4 and V6.1 Rationale, Student 1.7B

| ID | Date | Student version | Teacher | Bridge pairs × scale | Epochs/best | Val F1 | Test F1 | Test micro F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|---|
| C01 | 2026-10-17 | V4 | 8B V3-R | off | 3/3 | 0.681612 | 0.666328 | 0.660723 | 0.662900 |
| C02 | 2026-10-17 | V4 | 8B P6 | off | 3/3 | 0.679498 | 0.672186 | 0.665728 | 0.667608 |
| C03 | 2026-10-17 | V6.1 | 8B V3-R | 256 × 0.1 | 3/2 | 0.670086 | 0.678327 | 0.673954 | 0.667608 |
| C04 | 2026-10-17 | V6.1 | 8B P6 | 256 × 0.1 | 3/3 | 0.683303 | 0.680953 | 0.674506 | 0.675141 |
| C05 | 2026-10-23 | V6.1 | 8B P6 | 256 × 0.5 | 3/3 | 0.672739 | 0.689822 | 0.683712 | 0.679849 |
| C06 | 2026-10-23 | V6.1 | 8B P6 | 512 × 0.1 | 3/3 | 0.674708 | 0.693124 | 0.687001 | 0.689266 |

All six runs complete three epochs. C03 selects epoch 2; the others select epoch 3. C01/C03 use 8B V3-R; the others use fresh 8B P6. All have zero invalid predictions.

**Identity correction:** C05/C06 were downloaded from a kernel whose slug contains `student-v5-2210`. The enhancement manifests and checkpoint metadata identify **V6.1 with Token Cleaning off**, so they are not V5 results.

### 6.4 Per-aspect test Macro-class F1

These are not averaged to obtain the headline pooled Macro-class F1.

| ID | Appearance | Aroma | Palate | Taste |
|---|---|---|---|---|
| A01 | 0.652299 | 0.728702 | 0.598087 | 0.598642 |
| A02 | 0.664983 | 0.706462 | 0.604913 | 0.630575 |
| A03 | 0.687460 | 0.704885 | 0.616065 | 0.628169 |
| A04 | 0.712307 | 0.722306 | 0.561842 | 0.652036 |
| A05 | 0.659215 | 0.742862 | 0.628841 | 0.635102 |
| A06 | 0.693023 | 0.713800 | 0.644066 | 0.657163 |
| A07 | 0.716488 | 0.729049 | 0.631220 | 0.719716 |
| A08 | 0.713302 | 0.731943 | 0.622888 | 0.684945 |
| A09 | 0.720892 | 0.723052 | 0.627852 | 0.672569 |
| B01 | 0.629192 | 0.668630 | 0.634088 | 0.631548 |
| B02 | 0.629404 | 0.670230 | 0.593389 | 0.623636 |
| B03 | 0.648328 | 0.680250 | 0.658334 | 0.645686 |
| B04 | 0.636943 | 0.712168 | 0.584440 | 0.644556 |
| B05 | 0.646891 | 0.719020 | 0.582853 | 0.655404 |
| B06 | 0.685283 | 0.727849 | 0.651103 | 0.682138 |
| B07 | 0.650923 | 0.739101 | 0.648226 | 0.671846 |
| B08 | 0.663971 | 0.733329 | 0.638866 | 0.687300 |
| B09 | 0.700685 | 0.740369 | 0.598493 | 0.695410 |
| C01 | 0.681537 | 0.693228 | 0.603406 | 0.664603 |
| C02 | 0.681536 | 0.717864 | 0.601466 | 0.667771 |
| C03 | 0.703407 | 0.746782 | 0.577773 | 0.656098 |
| C04 | 0.689662 | 0.715378 | 0.627635 | 0.677905 |
| C05 | 0.674602 | 0.742525 | 0.629119 | 0.694957 |
| C06 | 0.710329 | 0.759911 | 0.633656 | 0.667105 |

### 6.5 Resource measurements for the recent 1.7B P6 comparisons

| ID | Pair/record count per epoch, before padding | Evidence-supervised source IDs | Task sequences per epoch, before padding | Total optimizer updates | Trainer runtime, hours |
|---|---|---|---|---|---|
| B06 | 3320 | 900 | 3320 | 1245 | 6.377 |
| B07 | 3320 | 900 | 3320 | 1245 | 6.803 |
| B08 | 3320 | 900 | 4220 | 1245 | 7.042 |
| B09 | 3320 | 900 | 4220 | 1245 | 7.311 |
| C02 | 4743 | 1423 | 4743 | 1779 | 7.056 |
| C04 | 4999 | 1423 | 4999 | 1875 | 7.541 |
| C05 | 4999 | 1423 | 4999 | 1875 | 8.146 |
| C06 | 5255 | 1423 | 5255 | 1971 | 8.487 |

Reported Trainer runtime includes its validation/callback work, but not all external preprocessing/scoring or final test inference. V4 P6 offline scoring was about 20.3 minutes; the earlier P6 V6.1 scoring was about 19.1 minutes. Different session throughput and sequence work prevent interpreting runtime differences as a controlled speed benchmark.

As a concrete two-GPU audit, B09's third epoch has 1,660 pair records on each rank and 2,103/2,117 task sequences respectively. Peak allocated memory in that epoch is approximately 7.38/7.30 GB. This confirms work on both GPUs while showing that evidence-sequence exposure is not exactly equal per rank. Allocated memory and allocator-reserved memory are distinct; reserved memory is not an additional tensor allocation to add on top.

### 6.6 Class balance and additional test metrics

Macro precision/recall average over the same three scored classes. Pair exact match also requires correct MISSING decisions. The final column counts Gold-MISSING aspect targets incorrectly emitted as a scored class; these contribute false positives under the preserved evaluator.

| ID | Macro precision | Macro recall | Pair exact match | F1 R1 | F1 R2 | F1 SAME | Gold MISSING → class count |
|---|---|---|---|---|---|---|---|
| A01 | 0.648426 | 0.634614 | 0.304878 | 0.652733 | 0.663248 | 0.605928 | 44 |
| A02 | 0.658594 | 0.647049 | 0.317073 | 0.670906 | 0.666667 | 0.617044 | 50 |
| A03 | 0.665984 | 0.657845 | 0.309756 | 0.682927 | 0.666667 | 0.626680 | 65 |
| A04 | 0.677561 | 0.661787 | 0.373171 | 0.706767 | 0.673874 | 0.624161 | 41 |
| A05 | 0.663405 | 0.666411 | 0.326829 | 0.685888 | 0.683938 | 0.623751 | 57 |
| A06 | 0.677463 | 0.678282 | 0.329268 | 0.707463 | 0.705882 | 0.619048 | 53 |
| A07 | 0.702315 | 0.708974 | 0.346341 | 0.722741 | 0.736134 | 0.657111 | 61 |
| A08 | 0.692814 | 0.692796 | 0.351220 | 0.723077 | 0.711409 | 0.643914 | 44 |
| A09 | 0.687674 | 0.689255 | 0.339024 | 0.712286 | 0.711921 | 0.640909 | 49 |
| B01 | 0.635096 | 0.649158 | 0.343902 | 0.667674 | 0.676190 | 0.579261 | 47 |
| B02 | 0.634672 | 0.630189 | 0.317073 | 0.639478 | 0.645270 | 0.607487 | 55 |
| B03 | 0.657033 | 0.658808 | 0.339024 | 0.670886 | 0.686869 | 0.614208 | 52 |
| B04 | 0.643036 | 0.651577 | 0.339024 | 0.659306 | 0.667763 | 0.613511 | 54 |
| B05 | 0.652359 | 0.661361 | 0.336585 | 0.681745 | 0.680445 | 0.604236 | 56 |
| B06 | 0.692412 | 0.685753 | 0.348780 | 0.720000 | 0.698305 | 0.646288 | 45 |
| B07 | 0.678707 | 0.677762 | 0.368293 | 0.719243 | 0.688852 | 0.625698 | 45 |
| B08 | 0.688316 | 0.679976 | 0.343902 | 0.714286 | 0.703704 | 0.633222 | 44 |
| B09 | 0.691404 | 0.692157 | 0.378049 | 0.715655 | 0.705107 | 0.652608 | 47 |
| C01 | 0.665128 | 0.667657 | 0.331707 | 0.682171 | 0.694491 | 0.622322 | 50 |
| C02 | 0.682843 | 0.665934 | 0.346341 | 0.689873 | 0.694097 | 0.632588 | 49 |
| C03 | 0.684025 | 0.685042 | 0.356098 | 0.715068 | 0.721202 | 0.598710 | 43 |
| C04 | 0.688508 | 0.675709 | 0.351220 | 0.712500 | 0.694885 | 0.635473 | 49 |
| C05 | 0.699955 | 0.681521 | 0.356098 | 0.714976 | 0.707692 | 0.646799 | 43 |
| C06 | 0.693849 | 0.692914 | 0.370732 | 0.704268 | 0.726334 | 0.648770 | 47 |

## 7. What the comparisons support

### 7.1 Teacher size is not a monotonic performance predictor

Within V3, switching Teacher 8B to 14B raises 1.7B Rationale F1 from **0.677464 to 0.705329** (+2.79 percentage points), while 1.7B Label-First falls from **0.692800 to 0.688372** (−0.44 points). For 0.6B Label-First, it falls from **0.668267 to 0.664526** (−0.37 points); the three-epoch Rationale comparison rises from **0.640636 to 0.651539** (+1.09 points).

Therefore the claim “14B data is generally worse because the Teacher is larger” is unsupported. Teacher model, accepted coverage, selection, evidence content, and Student strategy interact. The 14B V3 priority mix includes 110 low rows whereas the 8B V3 selections contain 1,423 high rows. These are not model-size-only ablations, and priority is not semantic ground truth.

### 7.2 V3.1 changes supervision and optimization, not just record count

The earlier Teacher-14B 0.6B Label-First comparison is especially informative: V3 gives **0.664526**, while early V3.1 gives **0.641042** (−2.35 points), both using the 1,423-row Teacher priority mix. V3.1 removes appended combined records and their repeated Gold-label exposure, changes the loss to additive section means, and reduces five-epoch updates from the 4,743-record schedule to 2,075. This supports a real performance difference but does not isolate its cause to any one of those changes.

Recent 8B/P6 V3.1 cannot be treated as a pure upgrade comparison against native-8B V3: Teacher generation, selected IDs, evidence coverage, weighting, and updates change together. The fixed-record design improves experimental accounting; a lower F1 does not show that fixed-budget distillation is conceptually invalid, nor that adding more records was the only source of the earlier gain.

### 7.3 More auxiliary weight has strategy- and aspect-dependent effects

Matched recent P6 comparisons, λ=0.4 → 1.0:

| Student / strategy | Δ validation F1, percentage points | Δ test F1, percentage points |
|---|---:|---:|
| 1.7B Rationale | +0.67 | +0.74 |
| 1.7B Label-First | +0.58 | −1.03 |
| 0.6B Rationale | +0.48 | +2.66 |
| 0.6B Label-First | −0.37 | +0.86 |

For 1.7B Rationale, overall test improves but palate drops **0.638866 → 0.598493** (−4.04 points). For 1.7B Label-First, appearance drops **0.685283 → 0.650923** while aroma rises **0.727849 → 0.739101**. This rules out “larger auxiliary weight improves all aspects” as an explanation.

The two Label-First comparisons have opposing validation/test directions. Hyperparameters should not be chosen by retrospectively taking the better test result. The current record does not establish a single best weight across model sizes and objectives.

### 7.4 V4 curriculum has no isolated demonstrated gain

With the V3-origin 8B corpus, historical Rationale V3 is **0.677464**, V4 is **0.666328**, and V6.1 is **0.678327**. V4 does not exceed this earlier V3 reference. The code adds curriculum ordering and changes the surrounding implementation, but there is no matched V4 random-order control here. Hence the results do not establish that curriculum helps or hurts in isolation.

Switching V4's Teacher from V3-R to P6 raises test F1 **0.666328 → 0.672186** (+0.59 points). The same switch in the original V6.1 comparison raises **0.678327 → 0.680953** (+0.26 points). The pools have the same size, but only **841 of 1,423 selected IDs overlap**, with 582 unique IDs on either side. High/low composition changes from 1,423/0 to 1,153/270. These are Teacher-corpus-and-selection comparisons, not clean prompt-only ablations.

### 7.5 Bridge has promising test results but unresolved controls

Compared with P6 V4, the original 256/0.1 V6.1 run improves validation **0.679498 → 0.683303** and test **0.672186 → 0.680953**. This is directionally consistent evidence on both splits for that configuration.

Increasing 256/0.1 to 256/0.5 increases test by 0.89 points but reduces validation by 1.06 points. Increasing 256/0.1 to 512/0.1 increases test by 1.22 points but reduces validation by 0.86 points. The stronger/larger bridge settings therefore do not currently give a consistent validation improvement.

Logged bridge contributions are approximately **0.384%, 1.612%, and 0.799% of objective value** for P6 256/0.1, 256/0.5, and 512/0.1 respectively. They are not gradient norms or causal contribution estimates. A small scalar loss share does not prove negligible learning effect; increasing it is not guaranteed to improve transfer.

The P6 bridge variants use **1,875 or 1,971 updates**, versus V4's 1,779. The 512/0.1 result is only **0.000324** above historical V3 1.7B Label-First/8B (**0.692800**), or about **0.03 percentage points**. This is near parity, not evidence of meaningful superiority. It remains below V3 1.7B Rationale/14B (**0.705329**).

## 8. Current weaknesses: evidence, interpretation, and what is still unknown

### 8.1 Incomplete evidence can pass high-priority validation

**Actual train row 43, selected as high priority in the recent 900-pair P6 runs:**

```text
Gold: appearance=SAME aroma=MISSING palate=MISSING taste=SAME

Review 1 excerpt:
"However, the aroma is attractive and the lager has a dark color compared to its other Coors beers."

Accepted Teacher aroma target:
aroma: Review 1: NONE | Review 2: NONE
```

Review 1 explicitly supplies an aroma assessment, yet the accepted target drops it. The provided Gold MISSING only requires at least one insufficient side; it does not justify replacing an informative side by NONE. The prompt says to retain informative-side evidence, but the current deterministic checks do not establish its presence semantically.

This is a confirmed failure mode, not a measured error rate. It shows that high priority can still supervise an omission. It does not establish how many of the 900 targets have this issue or prove that this example caused a particular test error.

### 8.2 Grounded descriptors need not explain the preferred side

**Actual P6 train row 0, accepted low priority; not selected in the recent 900-pair set:**

```text
Gold includes appearance=R1.

Accepted appearance evidence:
Review 1: deep reddish hue ; big white rocky head ; extensive lacing
Review 2: medium golden hue ; champagne like bubbles ; tight foamy head
```

These source-grounded descriptions identify appearance properties. They do not, on their own, demonstrate why the writer prefers R1 rather than R2. A darker color, larger head, or particular bubbles are not universally better. This is a limitation of interpreting extraction as a complete explanation of Gold, not proof that the Gold label is wrong. It also illustrates why acceptance rate is not a measure of decision-support quality.

The example is included as a corpus-level illustration, not as a target used in the eight recent 900-pair runs. Source words being present does not ensure that omitted evaluation or negation context has been preserved.

### 8.3 Teacher coverage and selected coverage are different bottlenecks

P6 has 1,802 accepted rows (54.28% of all 3,320), while the recent V3.1 experiments use 900 (27.11% of all pairs; 49.94% of accepted rows). All 3,320 still train the label objective. V4/V6.1 use 1,423 auxiliary rows (42.86% of Gold pairs), including 270 low-priority rows.

Rejected Teacher evidence and unselected accepted evidence have different meanings. The former fails the applicable contract; the latter can be valid but omitted by quota/balance. Selecting more evidence is a feasible hypothesis, not an observed improvement. High-only selection is also not automatically more representative: the measured high-first 900-pair marginal gap was 18.76 points.

### 8.4 The auxiliary task can reward structure without decision transfer

The target-length and lexical-token measurements in Section 5 show substantial format/NONE supervision. In Rationale, evidence generation is a separate task. In Label-First, labels causally precede evidence. In V6.1, the bridge receives privileged Teacher evidence during training but is not used at inference. Each design permits learning extraction or format regularities without proving that evidence improves the review-only decision rule.

This is an architectural limitation supported by input/output and loss definitions. It is not evidence that the Student never uses relevant review content. Direct attribution, counterfactual evidence tests, and matched controls have not yet established how much of the gain is evidence-mediated.

### 8.5 Aggregate F1 hides important trade-offs

Palate has only **181 non-MISSING test targets**, versus 375 for taste, and 2,154 of 3,320 train palate targets are MISSING. Its effective comparison supervision differs substantially from other aspects. Recent results often show palate as a weak aspect, but sample imbalance alone is not a demonstrated cause of every palate error.

For V6.1 P6, 512/0.1 has better appearance/aroma/palate than 256/0.5, but taste is lower (**0.667105 versus 0.694957**). With the V3-origin Teacher, V6.1 improves R1/R2 F1 over V4 but SAME recall drops **0.6301 → 0.5297**; correct SAME predictions fall from 276 to 232. Aggregate F1 gains can reflect a changed precision/recall balance rather than uniform improvement.

### 8.6 Actual test examples show gains and regressions, not their causes

The following excerpts are copied from test data. IDs are zero-based CSV row indices. Quoted snippets are shortened only by selecting complete relevant source passages; model predictions are the stored outputs. They are illustrative cases, not an error-prevalence estimate.

**Test row 15, palate: stronger evidence loss loses a previously correct label.**

```text
Review 1: "It felt thick and creamy as I let it sit in my mouth for a while"
Review 2: "Taste and Mouthfeel were very pleasing with a nice crisp hop flavor and a good malt finish."
Gold palate: R2
Rationale V3.1 / 1.7B / λ=0.4: R2
Rationale V3.1 / 1.7B / λ=1.0: MISSING
```

Both reviews contain mouthfeel information, so the regression includes an aspect-evidence detection failure relative to Gold. This exemplifies the aggregate palate decline; it does not show which training target caused it.

**Test row 31, appearance: stronger Label-First evidence weight changes SAME to R2.**

```text
Review 1: "The appearance is a hazy white-ish color which is definitely true to style."
Review 2: "Appearance is cloudy, which is true to the wit bier style."
Gold appearance: SAME
Label-First V3.1 / 1.7B / λ=0.4: SAME
Label-First V3.1 / 1.7B / λ=1.0: R2
```

Both sources contain appearance descriptions. The case illustrates preference/SAME instability, not a format failure. The model also saw the full reviews, so these excerpts should not be treated as its complete context.

**Test row 30, taste: the higher overall-scoring bridge run is wrong on this pair.**

```text
Review 1: "This white ale has a very citrusy aroma that is complimented by a wonderful slightly bitter taste."
Review 2: "This ale on lees, which is a fancy term for bottled conditioned ale, has a wonderful spice kick to it that I just can't place."
Gold taste: SAME
V6.1 / 256 bridge pairs / scale 0.5: SAME
V6.1 / 512 bridge pairs / scale 0.1: R1
```

Both pairs/scale differ in this illustration; it is not a one-parameter causal comparison. The case supports reporting per-aspect and pair-level errors alongside the overall score.

### 8.7 Better training CE does not ensure better generalization or calibration

In 0.6B Rationale V3.1/P6 with λ=1.0, mean train label CE falls **0.2420 → 0.0226** across five epochs. Validation Gold-label CE rises from **0.2479 to 0.4307**, while validation F1 rises **0.5335 → 0.6623**. CE and discrete F1 capture different behavior. This is evidence of a widening train/validation loss gap and possible confidence/generalization issues, not proof that a particular calibration diagnosis is correct.

An analogous tension occurs for 1.7B Rationale λ=1: train label CE falls **0.2335 → 0.0753**, validation label CE rises **0.1889 → 0.2286**, and validation F1 rises **0.6405 → 0.6933**. Increasing epochs because train CE is improving would therefore be insufficient justification on its own.

### 8.8 Experimental evidence is still insufficient for strong causal claims

- These reported comparisons do not provide a multi-seed stability estimate; recent sweeps use seed 42. Small gaps are not demonstrated significant differences.
- V3→V3.1 changes both optimization budget and objective composition; recent comparisons also change Teacher corpus and evidence selection.
- Bridge has no completed matched replay control. More updates, Gold exposure, and a longer LR schedule remain confounds.
- Curriculum has no isolated matched random-order control in the reported V4 runs. Swap is off. V5/V6 Token Cleaning has no verified result.
- Teacher grounding has no representative semantic-quality annotation rate. Two concrete failure cases establish existence, not prevalence.
- No matched λ=0 fixed-budget control was verified among these 24 runs. Historical Gold-only/baseline scores with different training/evaluation conditions cannot prove the incremental effect of these specific current configurations.
- Checkpoints were validation-selected, but repeated inspection of many test configurations makes retrospective selection less confirmatory. For paper claims, freeze candidate settings and evaluation rules before the final comparison.

## 9. Research claims that are and are not currently supported

| Claim | Assessment from the available evidence |
|---|---|
| Structured evidence can be used to train a joint four-label Student | Supported by working code and completed evaluated runs |
| V3.1 keeps the original pair-record and optimizer-update budget | Supported by pair exposure and step audits; extra token/sequence compute remains |
| Balanced selection matches per-aspect label marginals within configured tolerance | Supported for the recent 900-ID subset; not full joint-label balance |
| All accepted/high-priority evidence is semantically correct and complete | Contradicted by an actual selected high-priority omission example |
| Teacher 14B consistently gives worse Student results than 8B | Contradicted by the V3 Rationale results |
| A larger evidence loss weight is universally better | Contradicted by Label-First 1.7B and per-aspect regressions |
| Bridge alone causes the observed improvements | Not established without matched replay/budget controls |
| V5 Token Cleaning improves F1 or reduces sequence compute | Not established; no verified enabled-feature result and masking does not shorten sequences |
| V6.1 is V5 with a renamed version number | Incorrect; it inherits V4 and leaves Token Cleaning off |
| Main Student evaluation leaks Gold or Teacher evidence into input | Not present in the inspected ordinary validation/test path; bridge evidence is train-only |
| The newest version outperforms every earlier implementation | Unsupported by the tables; V3 remains the highest observed result in scope |

## 10. Focus for the next review and experiments

This section separates practical next runs from methodological controls and unimplemented research directions. It does not claim predicted F1 gains.

1. **Inspect evidence utility, not only contract acceptance.** Measure informative-side omissions, aspect relevance, and preservation of evaluative context on a small deterministic sample. The selected train-row-43 failure gives a concrete category to inspect. Do not equate low priority with incorrect evidence or silently rewrite labels/data to improve results.
2. **Test coverage independently of loss strength.** A feasible next P6 Rationale V3.1 run keeps Student 1.7B, λ=1.0, three epochs, seed/LR/budget settings, and changes K from 900 to 1,200 under the same 0.05 marginal constraint. The existing code's feasibility check selected 1,200 = 1,057 high + 143 low, max gap approximately 4.97 points. This configuration has not produced a verified result in this snapshot. Pair updates remain 415/epoch; evidence sequences and compute increase.
3. **Avoid assuming still stronger bridge is automatically better.** The missing 512/0.5 setting completes a simple strength/count grid, but the observed validation declines justify caution. Choose using validation, and record each aspect and exposure budget.
4. **For an evidence-effect claim, use controls already supported by code.** V3.1 λ=0 can test the fixed-Gold objective; V6.1 replay can match bridge IDs, scale, and optimizer steps without Teacher evidence. These are required for interpretation, not evidence that the controls have already been run. Token compute can still differ and should be reported.
5. **Evaluate task coupling and evidence selection before attributing failures only to hyperparameters.** Rationale separates tasks; Label-First puts evidence after labels; bridge transfers from privileged train-only input. The companion enhancement document proposes Student-aware evidence selection, explicit task coupling, contrastive evidence supervision, cascaded evidence-first inference, and decision-level soft-label KD. These are future adaptations with different compute and inference trade-offs, not current evaluated capabilities.
6. **Respect the Kaggle budget.** Reuse the existing frozen Teacher corpus where possible. Offline scoring, extra sequences, reference checkpoints, and longer inference all count toward feasibility even if example counts are unchanged. True V5 requires a compatible reference adapter for scoring; V3.1 and V6.1 do not require a previous Student checkpoint.

Questions for the reviewing model: Which observed failures should be addressed first? Which design changes can improve evidence-to-decision transfer within 2×T4? Which explanation of the score gaps is supported, merely plausible, or contradicted? Which minimal comparisons would separate evidence value from extra training? Distinguish those questions from a request to invent a wholly different task or resource-intensive pipeline.

## 11. Artifact identity and verification notes

This report was prepared from actual notebook code, per-run manifests, checkpoint metadata, metrics, selected-ID audits, Teacher JSONL records, and test predictions. Current code explains available behavior; recorded run settings determine what was active historically. Notebook defaults are not retroactively assigned to completed runs.

Relevant implementation files, all in the same experiments directory:

- `SUDO_Teacher_Supervision_V3.ipynb`, `SUDO_Teacher_Supervision_V4.ipynb`.
- `SUDO_Student_Distillation_V3.ipynb`, `SUDO_Student_LabelFirst_V3.ipynb`.
- `SUDO_Student_Rationale_V3_1.ipynb`, `SUDO_Student_LabelFirst_V3_1.ipynb`.
- `SUDO_Student_Rationale_V4.ipynb` / `SUDO_Student_LabelFirst_V4.ipynb`.
- Corresponding Rationale / LabelFirst notebooks for V5, V6, and V6_1.
- `resources/student_enhancements.py`, embedded in the standalone V4–V6.1 notebooks.

Primary Teacher identities:

| Corpus | SHA256 |
|---|---|
| 8B V3 strict | `3ae9c58aead3b8c5124a17edc2199dc6194b8372d687917ccd47492926105de1` |
| 14B V3 priority mix | `5708ffa33d80a563568b60a3ff8a5794de404f054a68e5cff4a59f510432abba` |
| 8B V3-R exported under V4 contract | `0841958e92ec9e300e8a4eb73dd185c71914f53baea34c7ac8614f5f14c1b3ca` |
| 8B V4/P6 fresh generation | `2f30434980a40a2abe6b2696fa8247d9a6dd6cb383b09054347f27cdb88263e1` |

The recent 900-ID subset has SHA256 `8577fbd468f2c1e7de454381de7bc5bd8b885a63f8e6c57eeba00654019567b0` for its serialized sorted IDs. P6 generation was kept separate from V3-R; these corpora were not merged into one prompt-equivalent dataset.

Run provenance, included as plain identifiers rather than links:

| ID | Kaggle scriptVersionId, if recorded | Curated result folder basename |
|---|---|---|
| A01 | Not recorded in inspected metadata | `student-qwen3-0.6b-v3-rationale-teacher8b-evidence-semantic-2026-10-03-complete` |
| A02 | Not recorded in inspected metadata | `student-qwen3-0.6b-v3-rationale-teacher14b-evidence-semantic-2026-10-09-complete` |
| A03 | Not recorded in inspected metadata | `student-qwen3-0.6b-v3-rationale-teacher14b-evidence-semantic-2026-10-10-complete-e5` |
| A04 | 357738313 | `student-qwen3-0.6b-v3-label-first-teacher8b-evidence-semantic-2026-10-12-complete` |
| A05 | 357738463 | `student-qwen3-0.6b-v3-label-first-teacher14b-evidence-semantic-2026-10-12-complete` |
| A06 | Not recorded in inspected metadata | `student-qwen3-1.7b-v3-rationale-teacher8b-evidence-semantic-2026-10-03-complete` |
| A07 | Not recorded in inspected metadata | `student-qwen3-1.7b-v3-rationale-teacher14b-evidence-semantic-2026-10-09-complete` |
| A08 | Not recorded in inspected metadata | `student-qwen3-1.7b-v3-label-first-teacher8b-evidence-semantic-2026-10-03-complete` |
| A09 | Not recorded in inspected metadata | `student-qwen3-1.7b-v3-label-first-teacher14b-evidence-semantic-2026-10-09-complete` |
| B01 | Not recorded in inspected metadata | `student-qwen3-0.6b-v3.1-label-first-teacher14b-v3-evidence-semantic-2026-10-17-complete` |
| B02 | 360859152 | `student-qwen3-0.6b-v3.1-rationale-teacher8b-v4-p6-evidence-semantic-2026-10-22-complete-sv360859152` |
| B03 | 361196416 | `student-qwen3-0.6b-v3.1-rationale-teacher8b-v4-p6-evidence-semantic-2026-10-23-complete-sv361196416` |
| B04 | 360859349 | `student-qwen3-0.6b-v3.1-label-first-teacher8b-v4-p6-evidence-semantic-2026-10-22-complete-sv360859349` |
| B05 | 361196551 | `student-qwen3-0.6b-v3.1-label-first-teacher8b-v4-p6-evidence-semantic-2026-10-23-complete-sv361196551` |
| B06 | Not recorded in inspected metadata | `student-qwen3-1.7b-v3.1-label-first-teacher8b-v4-p6-evidence-semantic-2026-10-21-complete` |
| B07 | 360865894 | `student-qwen3-1.7b-v3.1-label-first-teacher8b-v4-p6-evidence-semantic-2026-10-22-complete-sv360865894` |
| B08 | Not recorded in inspected metadata | `student-qwen3-1.7b-v3.1-rationale-teacher8b-v4-p6-evidence-semantic-2026-10-21-complete` |
| B09 | 360865721 | `student-qwen3-1.7b-v3.1-rationale-teacher8b-v4-p6-evidence-semantic-2026-10-22-complete-sv360865721` |
| C01 | 359080352 | `student-qwen3-1.7b-v4-rationale-teacher8b-v3-evidence-semantic-2026-10-17-complete-sv359080352` |
| C02 | 359113898 | `student-qwen3-1.7b-v4-rationale-teacher8b-v4-p6-evidence-semantic-2026-10-17-complete-sv359113898` |
| C03 | 359109774 | `student-qwen3-1.7b-v6.1-rationale-teacher8b-v3-evidence-semantic-2026-10-17-complete-sv359109774` |
| C04 | 359114697 | `student-qwen3-1.7b-v6.1-rationale-teacher8b-v4-p6-evidence-semantic-2026-10-17-complete-sv359114697` |
| C05 | 361206497 | `student-qwen3-1.7b-v6.1-rationale-teacher8b-v4-p6-evidence-semantic-2026-10-23-complete-bridge256-s0p5-sv361206497` |
| C06 | 361206648 | `student-qwen3-1.7b-v6.1-rationale-teacher8b-v4-p6-evidence-semantic-2026-10-23-complete-bridge512-s0p1-sv361206648` |

Verification used the existing `rebuild_test_report.py` baseline evaluator against the test CSV, including sample-hash checks when present. The 24 overall/per-aspect metric comparisons passed; no data splits, label mapping, evaluator semantics, model checkpoints, Teacher records, Student code, or Legacy notebooks were modified to prepare this document.
