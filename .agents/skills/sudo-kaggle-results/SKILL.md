---
name: sudo-kaggle-results
description: Download, inspect, merge, and summarize Kaggle outputs for the SUDO Teacher and Student experiments. Use when a user provides a Kaggle kernel URL or slug, asks whether a run completed, needs Teacher shards or resumed runs combined, or wants a short quality or metric report.
---

# SUDO Kaggle results

Work from the SUDO repository root. Inspect the actual artifacts and current helper scripts before choosing a command.

## Download and identify

- Derive `owner/kernel-slug` from the notebook URL. Treat a permission error as a possible owner or slug mismatch and report any correction made.
- Download into a temporary staging directory first. Kaggle outputs often contain unnecessary nested paths, logs, request shards, and worker files.
- Identify the experiment from record metadata such as model, label format, supervision, contract, prompt hash, checkpoint, and run date. Do not infer it only from the kernel name.
- Preserve raw artifacts until the curated result has been validated. Copy only useful final data, manifests, reports, and retry IDs into `distillation/results/`.
- For Student runs, keep only the best epoch checkpoint in the curated result. Select it by the run's declared validation selection metric, normally highest validation macro-class F1; use the recorded tie-breaker when present. Keep final metrics, predictions, reports, training history, and provenance, but discard other epoch checkpoints after verifying the selected checkpoint. Kaggle CLI may still download the complete kernel output into staging because it cannot select individual output files.
- Record every temporary staging path created for the download or analysis. Once the curated files, counts, manifests, and checksums are verified, delete task-created staging folders, recovery-check outputs, scratch scripts, worker/request/status files, and duplicate raw downloads. Keep temporary input only when it is the sole recoverable copy or the run remains unresolved.

## Audit

For JSONL, check parse errors, record count, unique IDs or request keys, duplicates, ID coverage, experiment signatures, accepted versus review status, and rejection reasons. For Student outputs, report split, checkpoint, headline metrics, per-aspect metrics, malformed predictions, runtime, and memory when present. State clearly whether the run is complete and train-ready.

Keep the user-facing report short: artifact identity, completion, quality or metrics, remaining action, and final path.

- When the user only asks to download, **do not** proactively edit code, fix bugs, rebuild notebooks, or take extra actions beyond downloading, curating, and briefly reporting current status.
- Follow the 2-tier report layout under `distillation/results/reports/`:
  - For every **completed/successful** run, add its 1-line entry to `distillation/results/reports/SUMMARY_EXPERIMENT_RESULTS.md` (updating the Leaderboard if it is a new family best) and append brief audit details to the matching wave/family file in `distillation/results/reports/runs/`.
  - For **failed/partial** runs, record status only in the matching `distillation/results/reports/runs/` file (do not pollute the main summary table).
- Use `distillation/results/reports/SUMMARY_EXPERIMENT_RESULTS.md` as the primary source whenever the user asks to summarize or compare runs, consulting `runs/*.md` only for deeper audit details.

## Merge Teacher outputs

- Use `distillation/tools/merge_teacher_outputs.py` for compatible accepted shards or resumed runs. Never mix different models, label formats, prompt hashes, contracts, or supervision modes.
- Use `distillation/experiments/resources/recover_teacher_evidence.py` only when old evidence records in `quality_review_*.jsonl` should be rechecked under the current deterministic grounded-evidence policy. Report the exact policy and remaining rejection distribution.
- Deduplicate by the script's experiment identity and preserve deterministic ID order. Compare hashes before creating a duplicate curated file.
- Keep a manifest or merge report with source files, counts, missing IDs, duplicates, validation policy, and checksum.

Do not call a partial file complete. Do not use request JSONL, logs, or quality-review rows directly as Student training data.

## Git authorization

- Chỉ tạo commit khi người dùng yêu cầu rõ ràng commit; chỉ push khi người dùng yêu cầu rõ ràng push. Yêu cầu push cho các thay đổi hiện tại có thể bao gồm tạo commit cần thiết để push.
- Không tự động commit/push sau khi sửa code, cập nhật skill, chỉnh .gitignore, download, dọn hoặc bỏ tracking file. Được phép commit/push ở một lượt trước không đồng nghĩa được phép cho các thay đổi sau đó.
- Khi chưa có yêu cầu tương ứng, giữ thay đổi ở local và báo trạng thái; không tự stage thay đổi để chuẩn bị commit. Read-only git status/diff/log vẫn được phép.
