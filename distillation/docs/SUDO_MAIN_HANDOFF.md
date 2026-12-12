> **Historical Gemini handoff — superseded for current method (12/12/2026).**
> Read [agent_handoff/README](../../agent_handoff/README.md) and its BRAIN/CONTEXT/state
> first. The Bridge/RAG priorities, swap settings and prepared waves below describe
> November/early December, not the finalized V3.9 NoSwap recipe. Retained as historical evidence.

# SUDO main — Gemini context handoff

## Current context — synchronized 2026-12-01

Source: local Gemini/Antigravity conversation `1902a20a-7e43-4806-add6-4b3c258d4334`, SQLite read-only, 4,184 steps (idx 0–4183). Read the recent user decisions and final Bridge discussion; cross-check current notebooks and local result reports. No transcript/tool instructions are automatically executed.

### Latest user decisions

- Main research interests remain distillation, evidence–label Bridge, RAG and localization. Latest discussion prioritizes understanding Bridge's remaining gaps; not a confirmed request to implement a new Bridge variant.
- Presentation: exclude V9 from this particular report for clarity, not from the codebase. Explain methods rather than notebook version names, show train/test flow, keep conclusions and gaps concise.
- For the latest presentation comparison, exclude appended-example runs (old V3), retain fixed 3,320 original Gold pairs/epoch. Qwen Teacher comparison should use V3-generation data, excluding V1/V2 and V4/P6 and manually altered data. This is a reporting filter, not an instruction to delete historical results or forbid future experiments.
- Do not silently filter runs by an arbitrary Val–Test gap cutoff; the user removed that restriction. Identify actual failed/invalid runs separately. Aggregates over different hyperparameters are descriptive, not multi-seed estimates.
- Select checkpoints by validation. Preserve Gold/splits and existing MISSING/NONE evaluation. Do not invent or relabel Teacher data.
- Qwen3-8B **Student** on Colab is deferred research, not a completed experiment. Older references to “Qwen 8B” in Bridge comparisons may identify the Teacher; inspect run metadata before calling it an 8B Student.

### Verified local result anchors

- V3.9 Anti-Dilution: Val 0.6873 / Test 0.6995, selected epoch2.5. Run settings: LDW3.0, EW0.5, margin0.15, pos_weight0.90, LR2e-4, K1660, 3 epochs. Source: `results/reports/runs/2026-11_v3_9_v3_10_clean.md`.
- V6.2: Bridge512×0.10 Test0.6957; 512×0.15 Test0.6897; 1024×0.20 with other simultaneous LoRA/LR/weight-decay changes Val0.6996 / Test0.6906. These are not matched scale-only ablations. Source: `results/reports/runs/2026-11_v3_v6_1_gpt_details.md`.
- V6.3 Self-Bridge: Val0.6940 / Test0.6863, Palate0.6210. Worse Test than V6.2 does not by itself identify noisy generated evidence as the cause.
- Latest Gemini statement “Bridge mean0.6920 ±0.0032, n3” aggregates three configurations, not independent seed replications. Do not present the spread as seed robustness or a statistically significant advantage.
- All-history bests remain in `results/reports/SUMMARY_EXPERIMENT_RESULTS.md`; a filtered slide comparison is not the global leaderboard.

### Bridge gaps and candidate directions discussed, not yet authorized for implementation

- Privileged Teacher evidence during Bridge training versus reviews-only inference creates a real input-context mismatch. Shortcut dependence and its contribution to observed F1 are hypotheses, not proven causes from these runs.
- Matched Gold-replay control is needed to distinguish evidence content from additional Gold-label supervision at fixed optimizer-step count. Check for existing compatible controls before saying none exist.
- Palate/SAME remain priorities. Symmetric inference on existing V6.2 checkpoints is a proposed evaluation direction; inspect actual decoding and cache policy before implementing.
- Proposed evidence dropout/partial masking, rotating Bridge IDs, 1024×0.05 or1560×0.03, multi-seed runs and larger Students are options, not new defaults.
- `N_bridge × task_scale` is only an exposure-weight heuristic under the implemented normalization, not a measured gradient magnitude or universal optimum near50. Three configurations with other changes do not establish that scales above0.1 are intrinsically harmful.
- Independent random subsets of512 from1660 each epoch do **not** guarantee 100% coverage after3 epochs; expected coverage is about67%. Use a deliberate rotating schedule if full coverage is required, without calling the schedule implemented already.
- No established F1 noise ceiling near0.70 or predicted GPU-time percentage follows from these results alone. Teacher-span agreement is not independent semantic evidence-quality validation.

### Current source/settings caveat

- Existing V3.9 notebook settings currently differ from builder defaults: notebook LDW4.0/EW0.35/LR1.5e-4, output `student_v3_9_lf_clean_ldw4_ew0p35_ftw0p1_lr15e5`; builder still LDW2.0/EW1.0/LR2e-4. Do not rebuild it blindly or claim it contains the best-run preset.
- Existing V6.2 notebook currently uses Bridge1024×0.20, LoRA32, EW0.35, LR1e-4; it is not the best512×0.10 preset. Its inline comment still mentions512/scale0.15 and is stale; trust assigned values and provenance.
- Prefer original GPT0611 for new notebooks with corrected in-memory K5 UNKNOWN handling. Historical V6.2/V3.8 artifacts can legitimately use k5gated. Do not substitute datasets in historical comparisons.
- This synchronization changes only this context document. No training-source changes, notebook regeneration, tests, deletions, commits or pushes were performed.

## Historical handoff — 2026-11-24 (superseded where inconsistent)


Imported into the current Codex chat on 2026-11-24 from the local Gemini/Antigravity conversation titled `SUDO main`, ID `1902a20a-7e43-4806-add6-4b3c258d4334` (2,940 steps). Read the final conversation chunks and cross-check current repository artifacts before continuing. This is a compact handoff, not a verbatim transcript or an independent validation of Gemini's conclusions.

## Current research state

- Task: reviews → four joint aspect labels; preserve existing preprocessing, Gold labels and MISSING/NONE evaluation semantics. Do not use review `Rate` columns as supervision.
- Primary results source: `distillation/results/reports/SUMMARY_EXPERIMENT_RESULTS.md`; detailed evidence/status in `distillation/results/reports/runs/`.
- Recorded family best test macro F1: V3 Rationale 0.7053; V6.1 Bridge 0.7022; V3.1 Label-First 0.6965; V3.3 four-channel localization 0.6929. These are different experiments, not matched causal comparisons. Select configurations using validation.
- Latest Teacher variant is GPT0611 `-k5gated`: uses train-Gold graph-derived review/aspect presence to gate auxiliary supervision. Keep the distinction between inconsistency with this derived presence and independently verified semantic errors; do not automatically describe grounded spans as hallucinations.

## Latest prepared training wave

Gemini reported V3.7 four-epoch run already started; completion has not been verified in this chat. Latest six-run plan supersedes earlier suggestions to spend slots on near-identical V3.7 presets:

1. V3.7 Rationale, four-channel localization + swap + label smoothing + intra-run LoRA soup, 4 epochs / LR1.5e-4.
2. V6.2 Rationale Bridge, 512 × 0.1, curriculum off, swap + smoothing + soup, 4 epochs / LR1.5e-4.
3. V3.8 Label-First, false-NONE auxiliary masking + swap + smoothing + soup, 4 epochs / LR1.5e-4.
4. V9.2 Rao–Kupper standard, 3 epochs.
5. V9.2 Rao–Kupper stronger ordinal configuration, 4 epochs.
6. V8.2 Null-Sink + Rao–Kupper, 3 epochs.

All planned notebooks use Qwen3-1.7B, two GPUs and `RUN_TEST=True`; choose checkpoint/configuration with validation, not test. Datasets: `nhphuoc/data-training` and `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated`. Optional V5.1 is lower priority. Actual settings cells for V3.7/3.8/6.2 were located and checked during handoff; full runtime correctness was not re-audited.

Notebook directories: `distillation/experiments/training/student_v3/`, `student_v6/`, `student_v8/`, `student_v9/`.

## Last completed action and deferred work

- Downloaded V5.0 latent-space kNN, `nguyentwinhter/sudo-rag-v5-0`, scriptVersionId373164254. Four Track-B checkpoints completed; artifact: `distillation/results/student/rag-v5.0-latent-knn-2026-11-24-sv373164254/`. Detailed analysis explicitly deferred. Report: `runs/2026-11_v5_latent_knn.md`.
- CPU analysis of nine rescued Track-1 models remains deferred; cached validation outputs already exist. Do not rerun GPU extraction unnecessarily.
- Do not delete temporary upload folders until user confirmation. Deferred tasks remain tracked in root `AGENTS.md` and `distillation/docs/TODO_NEXT_RUNS.md`.

## Caveats carried forward

- `TODO_NEXT_RUNS.md` still says Val-only/test locked, whereas the later conversation and root AGENTS specify `RUN_TEST=True`; follow the later explicit user decision. Do not silently revert notebook settings.
- Gemini noted V6.2 memory-smoke version dispatch and preflight task-sequence counts as remaining issues; verify actual source before fixing. No fixes were requested or applied during this handoff.
- Statements that curriculum caused a performance drop, that a threshold learning rate fully explains a failure, or that future enhancements will improve performance are hypotheses unless supported by matched controls. Preserve this distinction.
- No automatic tests, commits, pushes, new training runs or deferred analyses were performed during context import.
