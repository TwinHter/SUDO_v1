---
name: sudo-workspace-maintenance
description: Clean, rename, and reorganize files for the SUDO experiment workspace while preserving notebooks, curated results, documentation links, and reproducibility. Use when the user asks to remove obsolete logs or files, simplify folder structure, or standardize names.
---

# SUDO workspace maintenance

Inventory the actual tree, file sizes, references, and Git state before changing anything. Prefer a shallow structure centered on:

- `distillation/experiments/training/` for active/Legacy notebooks, training guides and the HTML/JSON status tracker;
- `distillation/experiments/resources/` for notebook support tools and run guides;
- `distillation/results/teacher/`, `student/`, `metric_recovery/`, and `reports/` for curated outputs;
- `distillation/tools/` for reusable command-line utilities;
- `distillation/docs/` for consolidated documentation when present.

## Rules

- Never modify Legacy notebooks unless the user explicitly changes that scope.
- Classify deletion candidates before removing them: caches, duplicated downloads, obsolete logs, temporary worker/request/status files, superseded reports, and empty directories.
- Obtain explicit confirmation for destructive deletion when it has not already been authorized. Show compact groups rather than an overwhelming file list.
- Before renaming or moving, search notebook, Markdown, HTML, Python, and state-file references. Update callers in the same change.
- Avoid adding a directory level for a single file. Use short names that still identify model, supervision, label format, status, and date when those fields matter.
- Preserve raw data until a merged or recovered artifact has matching counts, a manifest, and a verified checksum. Avoid keeping duplicate curated files with identical hashes.
- Track temporary scripts, staging downloads, recovery checks, generated worker files, and scratch directories created during the task. After final artifacts pass validation, remove those task-created intermediates before reporting completion. Never remove a raw source that is the only recoverable copy.
- Limit automatic cleanup to files created by the current task or unambiguous disposable caches. Historical archives and pre-existing logs require the normal inventory and confirmation flow.
- After changes, verify links, scripts, notebook JSON validity, and `git status`. Report only the new structure, removed groups, renamed paths, and unresolved items.

## Git authorization

- Chỉ tạo commit khi người dùng yêu cầu rõ ràng commit; chỉ push khi người dùng yêu cầu rõ ràng push. Yêu cầu push cho các thay đổi hiện tại có thể bao gồm tạo commit cần thiết để push.
- Không tự động commit/push sau khi sửa code, cập nhật skill, chỉnh .gitignore, download, dọn hoặc bỏ tracking file. Được phép commit/push ở một lượt trước không đồng nghĩa được phép cho các thay đổi sau đó.
- Khi chưa có yêu cầu tương ứng, giữ thay đổi ở local và báo trạng thái; không tự stage thay đổi để chuẩn bị commit. Read-only git status/diff/log vẫn được phép.
