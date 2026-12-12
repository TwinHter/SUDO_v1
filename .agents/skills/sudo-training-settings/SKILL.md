---
name: sudo-training-settings
description: Propose and verify settings for SUDO Teacher generation, ordinary Student distillation, Label-First, Soft-Label KD, Hard Stage 2, and checkpoint continuation. Use when preparing a Kaggle run or checking whether a configuration matches an existing artifact.
---

# SUDO training settings

Inspect the notebook/version requested by the user and `distillation/docs/GUIDE_TRAINING.md` before recommending values. For current implementation details, use `distillation/docs/SPEC_SPEC_IMPLEMENTATION_REFERENCE.md` alongside that guide. Do not edit or recommend Legacy notebooks.

## Select the run

Distinguish these cases explicitly:

- Teacher full generation with `gold` or `no_gold`, and `explanation` or grounded `evidence` supervision.
- Ordinary Student distillation from a complete Teacher JSONL.
- Label-First or Soft-Label auxiliary experiments.
- Hard Stage 2 from a Stage-1 Student checkpoint, a fixed hard manifest, and Teacher data.
- Resume Teacher generation by stable output date, start anchor, and explicit retry IDs.
- Continue Student training from a compatible full checkpoint or LoRA adapter.

Teacher notebooks run inference to generate supervision; they do not fine-tune Teacher weights.

## Build the recommendation

- Verify every input path, model identity, label format, supervision contract, and checkpoint type against actual files.
- Use both Kaggle T4 GPUs when the notebook supports them. Explain whether this means inference sharding or DDP training.
- Base token limits on measured full-prompt and target distributions. Leave safe headroom and state whether overflow errors or truncation occur.
- Keep the top settings cell easy to copy. Include only fields used by that notebook, then explain the few consequential choices.
- Khi người dùng chốt cấu hình và yêu cầu cập nhật notebook, sửa trực tiếp cell settings của từng notebook được chọn: điền đầy đủ đường dẫn Kaggle dataset/Teacher đã cung cấp, hyperparameters và OUTPUT_DIR riêng cho mỗi run. Mục tiêu là import notebook, attach các input datasets, bật GPU/Internet rồi Run All; không để placeholder hoặc yêu cầu người dùng tự ghép các đoạn config. Kiểm tra cell capture và standalone worker; phân biệt static/smoke checks với việc đã chạy training thực tế.
- For resume runs, keep the original date and experiment signature. Do not reuse cached output after changing prompts, contracts, model, label format, or relevant validators.
- For comparisons, keep seed, Stage-1 checkpoint, data IDs, optimizer settings, and effective update budget aligned unless the experiment intentionally changes them.

Before declaring a configuration ready, check that its notebook functions and worker-cell capture match the supplied settings syntax, especially quote-tolerant `remember_worker_cell` markers.

## Git authorization

- Chỉ tạo commit khi người dùng yêu cầu rõ ràng commit; chỉ push khi người dùng yêu cầu rõ ràng push. Yêu cầu push cho các thay đổi hiện tại có thể bao gồm tạo commit cần thiết để push.
- Không tự động commit/push sau khi sửa code, cập nhật skill, chỉnh .gitignore, download, dọn hoặc bỏ tracking file. Được phép commit/push ở một lượt trước không đồng nghĩa được phép cho các thay đổi sau đó.
- Khi chưa có yêu cầu tương ứng, giữ thay đổi ở local và báo trạng thái; không tự stage thay đổi để chuẩn bị commit. Read-only git status/diff/log vẫn được phép.
