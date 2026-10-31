# V7 Evidence-First — train complete, test missing

Student Qwen3-1.7B, Teacher Qwen3-8B V4/P6, semantic. Kaggle version2 / scriptVersionId362900747.

- Training: 3 epochs, 1,779 updates, both GPUs; all epoch budget/token checks pass.
- Mix: 3,320 Gold-only + 1,423 evidence-first examples (1,153 high + 270 low). Token weights labels8 / auxiliary1; label-only fraction0.70.
- Best validation Macro-class F1: **0.6531**, epoch3. Per-epoch F1: 0.6127, 0.6450, 0.6531.
- Train runtime: 11.00h. GPU peak allocated5.493GB each; reserved13.812/14.262GB.
- Test metrics/predictions are absent. Worker statuses are199 each; they do not prove saved test completion or explain why output stopped. No test F1 reported.
- Retained only best epoch3 adapter/tokenizer plus results/metadata. SHA256 matches exported best adapter.
- Next: run test evaluation with this adapter; training does not need to be repeated to obtain the missing test result.
