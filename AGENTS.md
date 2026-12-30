# Repository Agent Instructions

## Current Method and Portable Handoff — 2026-12-12

Read the two-file handoff: `agent_handoff/README.md` and `agent_handoff/CONTEXT.md`
before using older Gemini/Bridge/RAG handoffs. Main is V3.9 Best Student:
semantic First/Second/Same/Missing, pw0.9/p_w0.5, TrainSwap OFF, Sym-TTA ON.
Distinguish the finalized method from historical measurements; verify each comparison
against its actual artifact configuration and evaluation protocol.

Aspect-wise, WUP/WordNet, classic `baseline/`, and dedicated RAG implementations
are retired/local-only; see `distillation/results/reports/runs/2026-12-12_retired_implementations_manifest.json` for exact paths and
Git recovery references. Keep V3.1 New in Best Student, shared modules, parent
notebooks, results and historical comparison reports. Do not reactivate retired
branches or rebuild historical waves just because an old guide describes them.

## Context Compaction — Main Agent and All Subagents
- Target compaction at **70% of the usable context window consumed** (30% remaining), using runtime context telemetry when available. Do not confuse cumulative/billed tokens with active context usage or invent a percentage when telemetry is unavailable.
- At that threshold, use the host's supported compaction mechanism when exposed. First preserve a concise continuation summary: objective, latest user decisions, constraints/permissions, completed and pending work, relevant files/functions, key evidence, unresolved findings, verification actually performed, active tool/session references, and the next concrete action. Exclude secrets and raw data dumps.
- If native compaction is not exposed to the agent, keep that continuation summary ready in context and use bounded reads while the host manages compaction. A summary or a literal `/compact` message is **not** proof that compaction occurred; do not claim exact-threshold automatic compaction from prompt instructions alone.
- After compaction, continue the same task from the summary. Reopen only necessary source sections; do not repeat completed work, restart training/downloads, create a replacement chat, or expand authorization. Preserve the testing policy and distinguish verified facts from hypotheses.
- Every subagent follows this same policy independently. Include a concise continuation summary in a parent handoff when context pressure threatens completion.

## Repository Map (Token-Saving Reference)
- `distillation/experiments/resources/` — Shared Python training/eval modules (`student_*.py`, `rationale_localization.py`, `track1_eval_suite.py`, `rag_v5_*.py`) and notebook builders (`build_*.py`).
- `distillation/experiments/training/` — Active Kaggle/Colab notebooks by family (`student_v2`–`v10/`, `teacher/`, `training_plan/`); **do not edit** `student_legacy/`.
- `distillation/results/reports/SUMMARY_EXPERIMENT_RESULTS.md` — Tier-1 primary results & leaderboard (read first).
- `distillation/results/reports/runs/` — Tier-2 per-wave/family audit logs, ablations, and failed/partial run statuses.
- `distillation/results/student/` & `teacher/` — Curated run artifacts, best-epoch checkpoints, predictions, `.npz` embeddings, and `RESULT_INDEX.json`.
- `distillation/docs/` — Guides & plans (`SUDO_MAIN_HANDOFF.md`, `TODO_NEXT_RUNS.md`, `DRIVE_COLAB_INDEX.md`, `GUIDE_TRAINING.md`, `SPEC_IMPLEMENTATION_REFERENCE.md`, `RESEARCH_PLANS.md`).
- `distillation/tools/` & `tools/web_oracle/` — CLI utilities (Kaggle download, Track 1 data packing, Web Oracle batch/eval).
- `distillation/tests/` — CPU `unittest` suite (run only on explicit user request).
- `data/` — Shared datasets (`sudo/`, `aspect_reviews/`, `retrieval_context/`).
- `aspect-wise/`, `wup-wordnet/`, `baseline/` — Retired local-only implementations; not included in a fresh working tree. `research/` holds manuscripts/papers.
- `.agents/skills/` & `.agents/agents/` — Project-local skills (`sudo-kaggle-results`, `sudo-training-settings`, `sudo-workspace-maintenance`) and custom subagents.

## Subagents (`.agents/agents/`)
- `sudo-research-critic` *(read-only)* — Plan-vs-Implementation review, cross-run fact-checking, slide/paper critique, and routing findings to verifier or builder.
- `sudo-verifier-analyst` *(audit + optional fix + CPU eval)* — Logic/implementation & pre-flight notebook audit, targeted fixes (only when requested), and offline CPU eval/calibration/ensembling/error analysis.
- `sudo-experiment-builder` *(full dev)* — Implement training modules, update `build_*.py`, regenerate notebooks, and populate run-ready settings cells.
- `sudo-kaggle-curator` *(Kaggle ops)* — Download, audit, curate best-epoch outputs, update 2-tier reports, and clean temporary staging folders.

## Testing Policy
- **Do NOT run tests automatically** after editing code or rebuilding notebooks.
- Only run unit tests, test suites (e.g., `unittest`, `pytest`, `distillation/tests/*`), or verification test scripts when the user **explicitly asks** to run tests.

## Checkpoint Upload Preference
- Khi người dùng yêu cầu upload checkpoint hoặc artifact lên Drive, không tải ngược để xác minh và không thêm bước kiểm chứng sau upload. Dùng trạng thái upload thành công và Drive ID làm receipt; giữ nguyên các bước xoá local đã được người dùng cho phép.
