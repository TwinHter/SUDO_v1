# Workspace Cleanup & Rollback Manifest (2026-11-29)

- **Executed at:** `2026-11-29 12:17:50 +0700`
- **Approved scope:** Groups **A + B + C + D** (zero Git-tracked files deleted; zero metrics, predictions, manifests, training logs, or checkpoints of `>= 0.66` runs deleted).
- **Total unique files deleted:** `572` files (**`5.31 GB`** / `5435.8 MB`).

## Rollback Capability Summary

| Nhóm | Dung lượng độc lập | Khả năng khôi phục (Rollback) |
|---|---:|---|
| **A. Cache & resume state thừa** | `1389.9 MB` *(tổng gốc `1824.1 MB`, trùng `434.2 MB` với nhóm D)* | Không dùng cho inference; không cần rollback cho eval. Nếu cần resume/train lại, chạy lại notebook tương ứng từ `manifest.json` được giữ nguyên. |
| **B. Raw dump `train_examples.json`** (`13` file) | `130.6 MB` | Tái tạo tất định từ tập train gốc + teacher JSONL + seed lưu trong `manifest.json` của từng run. |
| **C. Staging upload Kaggle** (`2` thư mục) | `851.3 MB` | **Rollback 100% cả 2 cách:** (1) tải lại từ Kaggle Dataset bằng `kaggle datasets download`, hoặc (2) build lại offline bằng script (`build_k5gated_teacher_dataset.py` / `pack_track1_data.py`). Toàn bộ manifest & audit JSON được lưu nguyên văn bên dưới. |
| **D. Checkpoints của 23 run yếu `< 0.66`** | `3064.0 MB` | Toàn bộ `metrics`, `predictions`, `manifest`, `reproducibility`, `logs` vẫn còn trên đĩa. Các run có Kaggle kernel slug bên dưới tải lại trực tiếp bằng `kaggle kernels output <slug>`. 4 run legacy không có slug cần train lại từ `manifest.json` giữ nguyên nếu cần. |

---

## Nhóm C — Kaggle Staging Folders (100% Rebuildable & Restorable)

### `k5gated_upload` (`10.96 MB`, `5` files)
- **Original path:** `distillation/experiments/chatgpt_teacher_enhanced_2026-11-05/k5gated_upload`
- **Kaggle Dataset slug:** `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated`
- **Rollback via Kaggle CLI:**
  ```bash
  kaggle datasets download -d nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated -p distillation/experiments/chatgpt_teacher_enhanced_2026-11-05/k5gated_upload --unzip
  ```
- **Rollback offline (deterministic rebuild):**
  ```bash
  python3 distillation/experiments/resources/build_k5gated_teacher_dataset.py
  ```

### `track_1_data_upload` (`840.31 MB`, `132` files)
- **Original path:** `distillation/experiments/evaluation/track_1_data_upload`
- **Kaggle Dataset slug:** `nguyentwinhter/track-1-data`
- **Rollback via Kaggle CLI:**
  ```bash
  kaggle datasets download -d nguyentwinhter/track-1-data -p distillation/experiments/evaluation/track_1_data_upload --unzip
  ```
- **Rollback offline (deterministic rebuild):**
  ```bash
  python3 distillation/tools/pack_track1_data.py
  ```

<details><summary>Archived <code>k5gated_upload/dataset-metadata.json</code> &amp; <code>k5_gating_audit.json</code></summary>

```json
{
  "title": "SUDO Teacher GPT0611 Evidence Semantic K5-Gated",
  "id": "nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated",
  "licenses": [
    {
      "name": "CC0-1.0"
    }
  ]
}
```
```json
{
  "kaggle_slug": "nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated",
  "gold_k5_version": "k5gated_v1",
  "base_teacher_file": "teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl",
  "base_teacher_sha256": "91399d53ebc3ebc14d49a802783f92201673577d3ef750d397735ecdd1307b86",
  "k5gated_teacher_file": "teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl",
  "k5gated_teacher_sha256": "0008b038a48d0181c3bbd2c396e6d8c466b5b9139ae5be85b7945dfba286ba71",
  "k5gated_selection_file": "teacher_priority_selection_k5gated.json",
  "k5gated_selection_sha256": "77969c0b213233afbbfd61ea693f09ea869bc7122f3be5f7f0dd1e72fe5853cb",
  "train_graph_audit": {
    "total_pair_aspect_slots": 13264,
    "graph_fit_error_slots": 3,
    "graph_fit_accuracy": 0.999774,
    "review_mention_counts_by_aspect": {
      "appearance": {
        "mentioned": 1299,
        "unmentioned": 362
      },
      "aroma": {
        "mentioned": 1193,
        "unmentioned": 468
      },
      "palate": {
        "mentioned": 936,
        "unmentioned": 725
      },
      "taste": {
        "mentioned": 1537,
        "unmentioned": 124
      }
    },
    "review_mention_rates_by_aspect": {
      "appearance": 0.7821,
      "aroma": 0.7182,
      "palate": 0.5635,
      "taste": 0.9253
    }
  },
  "all_3320_stats": {
    "total_records": 3320,
    "records_modified": 908,
    "hallucinated_cleared_total": 1151,
    "hallucinated_cleared_by_aspect": {
      "appearance": 159,
      "aroma": 116,
      "palate": 668,
      "taste": 208
    },
    "hallucinated_skipped_active_gold": 2,
    "false_none_flagged_total": 1309,
    "false_none_flagged_by_aspect": {
      "appearance": 156,
      "aroma": 608,
      "palate": 477,
      "taste": 68
    },
    "false_none_in_missing_pair": 810,
    "false_none_in_active_pair": 499
  },
  "selected_k1660_stats": {
    "total_records": 1660,
    "records_modified": 405,
    "hallucinated_cleared_total": 491,
    "hallucinated_cleared_by_aspect": {
      "appearance": 76,
      "aroma": 57,
      "palate": 277,
      "taste": 81
    },
    "hallucinated_skipped_active_gold": 0,
    "false_none_flagged_total": 653,
    "false_none_flagged_by_aspect": {
      "appearance": 84,
      "aroma": 307,
      "palate": 229,
      "taste": 33
    },
    "false_none_in_missing_pair": 417,
    "false_none_in_active_pair": 236
  },
  "checked_selection_verified_ids": 1660
}
```
</details>

<details><summary>Archived <code>track_1_data_upload/dataset-metadata.json</code> &amp; <code>track1_manifest.json</code></summary>

```json
{
  "title": "SUDO Track 1 Eval Suite Data",
  "id": "nguyentwinhter/track-1-data",
  "licenses": [
    {
      "name": "CC0-1.0"
    }
  ]
}
```
```json
{
  "schema": "sudo-track1-data-v1",
  "created_at": "2026-11-23T12:29:04.235187+00:00",
  "kaggle_slug": "nguyentwinhter/track-1-data",
  "checkpoints": {
    "v31_lf": {
      "source_rel": "distillation/results/student/student-qwen3-1.7b-v3.1-label-first-teacher-gpt0611-evidence-semantic-2026-11-08-complete-k900-w1/checkpoints/Qwen3-1.7B_sem_v31_lf_e3_261108-062916Z",
      "bytes": 85812212,
      "files": [
        "README.md",
        "adapter_config.json",
        "adapter_model.safetensors",
        "added_tokens.json",
        "chat_template.jinja",
        "checkpoint_metadata.json",
        "merges.txt",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "trainer_state.json",
        "vocab.json"
      ]
    },
    "v31_rat": {
      "source_rel": "distillation/results/student/student-qwen3-1.7b-v3.1-rationale-teacher-gpt0611-evidence-semantic-2026-11-08-complete-k1660-w1/checkpoints/Qwen3-1.7B_sem_v31_rat_e3_261108-080259Z",
      "bytes": 85824853,
      "files": [
        "README.md",
        "adapter_config.json",
        "adapter_model.safetensors",
        "added_tokens.json",
        "chat_template.jinja",
        "checkpoint_metadata.json",
        "merges.txt",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "trainer_state.json",
        "vocab.json"
      ]
    },
    "v33_4ch": {
      "source_rel": "distillation/results/student/student-qwen3-1.7b-v3.3-rationale-rund-gpt0611-semantic-2026-11-22-seed42-4ch/checkpoint-best-e2",
      "bytes": 87996469,
      "files": [
        "README.md",
        "adapter_config.json",
        "adapter_model.safetensors",
        "added_tokens.json",
        "chat_template.jinja",
        "checkpoint_metadata.json",
        "localization_config.json",
        "localization_head.pt",
        "merges.txt",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json"
      ]
    },
    "v33_ord": {
      "source_rel": "distillation/results/student/student-qwen3-1.7b-v3.3-rationale-4ch-ordinal-gpt0611-semantic-2026-11-23-seed42/checkpoint-best-e3",
      "bytes": 89081357,
      "files": [
        "README.md",
        "adapter_config.json",
        "adapter_model.safetensors",
        "added_tokens.json",
        "chat_template.jinja",
        "checkpoint_metadata.json",
        "localization_config.json",
        "localization_head.pt",
        "merges.txt",
        "ordinal_config.json",
        "ordinal_head.pt",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json"
      ]
    },
    "v31_ord": {
      "source_rel": "distillation/results/student/student-qwen3-1.7b-v3.1-rationale-ordinal-gpt0611-semantic-2026-11-23-seed42/checkpoint-best-e2",
      "bytes": 89061999,
      "files": [
        "README.md",
        "adapter_config.json",
        "adapter_model.safetensors",
        "added_tokens.json",
        "chat_template.jinja",
        "checkpoint_metadata.json",
        "localization_config.json",
        "localization_head.pt",
        "merges.txt",
        "ordinal_config.json",
        "ordinal_head.pt",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json"
      ]
    },
    "v34_rag2": {
      "source_rel": "distillation/results/student/student-qwen3-1.7b-v3.4-rationale-rag2-gpt0611-semantic-2026-11-20-complete-k1660-w1-seed42-sv371870728/checkpoint-best-e3",
      "bytes": 85745754,
      "files": [
        "README.md",
        "adapter_config.json",
        "adapter_model.safetensors",
        "added_tokens.json",
        "chat_template.jinja",
        "checkpoint_metadata.json",
        "merges.txt",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json"
      ]
    },
    "v9_b2": {
      "source_rel": "distillation/results/student/student-qwen3-1.7b-v9-b2-gpt0611-semantic-2026-11-22-seed42-sv372602603/checkpoints/Qwen3-1.7B_sem_v9_student_B2_e3_261122-153126Z",
      "bytes": 86763453,
      "files": [
        "README.md",
        "adapter_config.json",
        "adapter_model.safetensors",
        "added_tokens.json",
        "chat_template.jinja",
        "checkpoint_metadata.json",
        "head.pt",
        "merges.txt",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json"
      ]
    },
    "v91_ord": {
      "source_rel": "distillation/results/student/student-qwen3-1.7b-v9.1-ordinal-b2-gpt0611-semantic-2026-11-23-seed42/checkpoints/Qwen3-1.7B_sem_v9.1_student_B2_e3_261122-215754Z",
      "bytes": 86763712,
      "files": [
        "README.md",
        "adapter_config.json",
        "adapter_model.safetensors",
        "added_tokens.json",
        "chat_template.jinja",
        "checkpoint_metadata.json",
        "head.pt",
        "merges.txt",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json"
      ]
    },
    "v81_a1": {
      "source_rel": "distillation/results/student/student-qwen3-1.7b-v8.1-a1-gpt0611-semantic-2026-11-23-seed42/checkpoints/Qwen3-1.7B_sem_v8.1_A1_e3_261122-203001Z",
      "bytes": 89266276,
      "files": [
        "README.md",
        "adapter_config.json",
        "adapter_model.safetensors",
        "added_tokens.json",
        "chat_template.jinja",
        "checkpoint_metadata.json",
        "head.pt",
        "merges.txt",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json"
      ]
    },
    "v8_a1": {
      "source_rel": "distillation/results/student/student-qwen3-1.7b-v8-a1-gpt0611-semantic-2026-11-22-seed42/checkpoints/Qwen3-1.7B_sem_v8_A1_e3_261121-192256Z",
      "bytes": 89260232,
      "files": [
        "README.md",
        "adapter_config.json",
        "adapter_model.safetensors",
        "added_tokens.json",
        "chat_template.jinja",
        "checkpoint_metadata.json",
        "head.pt",
        "merges.txt",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json"
      ]
    }
  },
  "files": {
    "data/beer-com-reviews_train.csv": {
      "bytes": 3955849,
      "sha256": "719b679bffe5d88874bbeab461b5670117c40347c519c4f4d8aa7f9cd013be7d"
    },
    "data/beer-com-reviews_validation.csv": {
      "bytes": 492532,
      "sha256": "97a12b9037c0082e977d37475c0d3320ee436c8516b3690663da8abfda4b95fa"
    },
    "data/beer-com-reviews_test.csv": {
      "bytes": 525801,
      "sha256": "abdeeb7d718ca88322814c0f750744210a1196b65a5b2866aa0b90b157fed485"
    },
    "rag/sudo-rag-v34-index.json": {
      "bytes": 566516,
      "sha256": "f7e66cc32dba9993c752e600ad7bddda289f2922e6fcec1a65f50e00da7df342"
    }
  }
}
```
</details>

---

## Nhóm D — Deleted Checkpoints of 23 Weak Runs (`< 0.66` Standard Macro F1)

> Chỉ xóa thư mục trọng số/adapter/cache; toàn bộ `metrics`, `predictions`, `manifest`, `training_audit`, `logs` trong mỗi thư mục run vẫn được giữ nguyên.

| # | Run Folder | Size | Test F1 (std) | Val F1 | Deleted Dirs | MB | Files | Kaggle Kernel Slug | Version ID | Adapter Config |
|---:|---|---|---:|---:|---|---:|---:|---|---|---|
| 1 | `student-qwen3-1.7b-v3.10-peraspect-gpt0611-semantic-2026-11-28-seed42` | 1.7B | 0.5725 | 0.5777 | `checkpoints` | 645.1 | 36 | `nguyentwinhter/sudo-student-v3-10-independent-per-aspect-labels` | `—` | `r=16, alpha=32, drop=0.05, base=Qwen/Qwen3-1.7B` |
| 2 | `student-qwen3-1.7b-v9.3-spancompare-btd-gpt0611-semantic-2026-11-28-seed42` | 1.7B | 0.6324 | 0.6562 | `reader_B2/checkpoints`, `reader_cache`, `student/checkpoints` | 445.1 | 32 | `nguynnguynhung/sudo-student-v9-3-spancomparebtd` | `—` | `r=16, alpha=32, drop=0.05, base=Qwen/Qwen3-1.7B` |
| 3 | `student-qwen3-1.7b-v7.1-evidence-first-clean-gpt0611-semantic-2026-11-28-seed42-sv375127128` | 1.7B | 0.6478 | 0.6550 | `checkpoints` | 245.2 | 36 | `twinhter/sudo-student-evidence-first-v7-1-clean` | `—` | `r=16, alpha=32, drop=0.05, base=Qwen/Qwen3-1.7B` |
| 4 | `student-qwen3-1.7b-v8-a0-gpt0611-semantic-2026-11-15-sv369605900` | 1.7B | 0.6415 | 0.6492 | `checkpoints` | 83.1 | 11 | `nguyentwinhter/v8-15-11` | `369605900` | `r=16, alpha=32, drop=0.05, base=Qwen/Qwen3-1.7B` |
| 5 | `student-qwen3-1.7b-v8-a1-gpt0611-semantic-2026-11-15-sv369610164` | 1.7B | 0.6506 | 0.6509 | `checkpoints` | 83.1 | 11 | `nguyentwinhter/v8-15-11` | `369610164` | `r=16, alpha=32, drop=0.05, base=Qwen/Qwen3-1.7B` |
| 6 | `student-qwen3-1.7b-v9-b0-gpt0611-semantic-2026-11-15-sv369604342` | 1.7B | 0.6523 | 0.6637 | `checkpoints` | 82.7 | 11 | `twinhter/v9-15-11` | `369604342` | `r=16, alpha=32, drop=0.05, base=Qwen/Qwen3-1.7B` |
| 7 | `student-qwen3-1.7b-v3.2-rationale-runa-gpt0611-semantic-2026-11-20-seed123-sv371676060` | 1.7B | 0.6539 | 0.6761 | `checkpoint-best-e3` | 83.9 | 13 | `nguyentwinhter/v3-2-runa` | `371676060` | `r=16, alpha=32, drop=0.05, base=Qwen/Qwen3-1.7B` |
| 8 | `student-qwen3-1.7b-v3.2-rationale-runa-gpt0611-semantic-2026-11-20-seed42-sv371604995` | 1.7B | 0.6550 | 0.6820 | `checkpoint-best-e2` | 83.9 | 13 | `nguyentwinhter/v3-2-runa` | `371604995` | `r=16, alpha=32, drop=0.05, base=Qwen/Qwen3-1.7B` |
| 9 | `student-qwen3-1.7b-v3.2-rationale-runb-gpt0611-semantic-2026-11-20-seed123-sv371874073` | 1.7B | 0.6567 | 0.6720 | `checkpoint-best-e3` | 83.9 | 13 | `nguyentwinhter/v3-2-runb` | `371874073` | `r=16, alpha=32, drop=0.05, base=Qwen/Qwen3-1.7B` |
| 10 | `student-qwen3-1.7b-v7-evidence-first-teacher8b-v4-p6-semantic-2026-10-28-trained-test-incomplete-f70-l8-a1-sv362900747` | 1.7B | N/A (incomplete) | 0.6531 | `checkpoint-best-e3` | 81.9 | 12 | `twinhter/v7-27-10-1-7b` | `362900747` | `r=16, alpha=32, drop=0.05, base=Qwen/Qwen3-1.7B` |
| 11 | `student-qwen3-1.7b-v1-hard-distillation-semantic-2026-09-25-complete-legacy` | 1.7B | 0.4354 | 0.4505 | `sudo_student_hard/checkpoints`, `sudo_student_hard/semantic/hard/adapter` | 163.4 | 20 | `— (legacy/local; retrain from preserved manifest)` | `—` | `r=16, alpha=32, drop=0.05, base=Qwen/Qwen3-1.7B` |
| 12 | `student-qwen3-1.7b-v1-label-first-teacher8b-explanation-semantic-2026-09-19-complete-legacy` | 1.7B | 0.5148 (corr) / 0.6073 (legacy) | 0.6158 | `checkpoints`, `semantic/label_first/adapter` | 163.4 | 20 | `— (legacy/local; retrain from preserved manifest)` | `—` | `r=16, alpha=32, drop=0.05, base=Qwen/Qwen3-1.7B` |
| 13 | `student-qwen3-1.7b-v1-rationale-teacher8b-explanation-semantic-2026-09-19-complete-legacy` | 1.7B | 0.6183 (corr) / 0.6915 (legacy) | — | `checkpoints`, `semantic/rationale/adapter` | 163.4 | 20 | `— (legacy/local; retrain from preserved manifest)` | `—` | `r=16, alpha=32, drop=0.05, base=Qwen/Qwen3-1.7B` |
| 14 | `student-qwen3-1.7b-v3.1.0-label-first-teacher8b-v4-p6-semantic-2026-11-14-complete-k1200-w1` | 1.7B | 0.6593 | 0.6815 | `checkpoints` | 116.1 | 17 | `— (legacy/local; retrain from preserved manifest)` | `—` | `r=16, alpha=32, drop=0.05, base=Qwen/Qwen3-1.7B` |
| 15 | `student-qwen3-1.7b-v2-label-first-teacher14b-evidence-semantic-2026-10-12-complete` | 1.7B | 0.6547 | — | `checkpoint-best-e3` | 81.7 | 11 | `nguynnguynhung/student-qwen1-7b-v2-1110-labelfirst` | `357736270` | `r=16, alpha=32, drop=0.05, base=Qwen/Qwen3-1.7B` |
| 16 | `student-qwen3-1.7b-v7.1-evidence-first-teacher8b-v4-p6-semantic-2026-10-28-complete-k900-w0p4-sv362896393` | 1.7B | 0.6588 | — | `checkpoint-best-e2` | 81.8 | 12 | `nguyentwinhter/v7-1-23-07` | `362896393` | `r=16, alpha=32, drop=0.05, base=Qwen/Qwen3-1.7B` |
| 17 | `student-qwen3-0.6b-v2-rationale-teacher14b-evidence-semantic-2026-10-11-complete` | 0.6B | 0.6536 | — | `checkpoint-best-e5` | 53.7 | 11 | `nguyentwinhter/student-qwen0-6b-v2-1110-rat` | `—` | `r=16, alpha=32, drop=0.05, base=Qwen/Qwen3-0.6B` |
| 18 | `student-qwen3-0.6b-v2-rationale-teacher8b-evidence-semantic-2026-10-12-complete` | 0.6B | 0.6509 | — | `checkpoint-best-e4` | 53.7 | 11 | `nguyentwinhter/student-qwen0-6b-v2-1110-rat` | `—` | `r=16, alpha=32, drop=0.05, base=Qwen/Qwen3-0.6B` |
| 19 | `student-qwen3-0.6b-v3.1-label-first-teacher14b-v3-evidence-semantic-2026-10-17-complete` | 0.6B | 0.6410 | — | `checkpoint-best-e4` | 53.8 | 10 | `twinhter/student-0-6b-v3-1-teacher-8b` | `—` | `r=16, alpha=32, drop=0.05, base=Qwen/Qwen3-0.6B` |
| 20 | `student-qwen3-0.6b-v3.1-label-first-teacher8b-v4-p6-evidence-semantic-2026-10-22-complete-sv360859349` | 0.6B | 0.6469 | — | `checkpoint-best-e5` | 53.8 | 10 | `twinhter/labelfirst-v3-1-8b-2110` | `360859349` | `r=16, alpha=32, drop=0.05, base=Qwen/Qwen3-0.6B` |
| 21 | `student-qwen3-0.6b-v3.1-label-first-teacher8b-v4-p6-evidence-semantic-2026-10-23-complete-sv361196551` | 0.6B | 0.6555 | — | `checkpoint-best-e5` | 53.8 | 10 | `twinhter/labelfirst-v3-1-8b-2110` | `361196551` | `r=16, alpha=32, drop=0.05, base=Qwen/Qwen3-0.6B` |
| 22 | `student-qwen3-0.6b-v3.1-rationale-teacher8b-v4-p6-evidence-semantic-2026-10-22-complete-sv360859152` | 0.6B | 0.6307 | — | `checkpoint-best-e5` | 53.8 | 10 | `nguyentwinhter/rationale-v3-1-8b-2110` | `360859152` | `r=16, alpha=32, drop=0.05, base=Qwen/Qwen3-0.6B` |
| 23 | `student-qwen3-0.6b-v3.1-rationale-teacher8b-v4-p6-evidence-semantic-2026-10-23-complete-sv361196416` | 0.6B | 0.6573 | — | `checkpoint-best-e5` | 53.8 | 10 | `nguyentwinhter/rationale-v3-1-8b-2110` | `361196416` | `r=16, alpha=32, drop=0.05, base=Qwen/Qwen3-0.6B` |

### Quick Rollback Commands (Group D runs with Kaggle slugs)
```bash
kaggle kernels output nguyentwinhter/sudo-student-v3-10-independent-per-aspect-labels -p /tmp/restore_sudo-student-v3-10-independent-per-aspect-labels
kaggle kernels output nguynnguynhung/sudo-student-v9-3-spancomparebtd -p /tmp/restore_sudo-student-v9-3-spancomparebtd
kaggle kernels output twinhter/sudo-student-evidence-first-v7-1-clean -p /tmp/restore_sudo-student-evidence-first-v7-1-clean
kaggle kernels output nguyentwinhter/v8-15-11 -p /tmp/restore_v8-15-11
kaggle kernels output twinhter/v9-15-11 -p /tmp/restore_v9-15-11
kaggle kernels output nguyentwinhter/v3-2-runa -p /tmp/restore_v3-2-runa
kaggle kernels output nguyentwinhter/v3-2-runb -p /tmp/restore_v3-2-runb
kaggle kernels output twinhter/v7-27-10-1-7b -p /tmp/restore_v7-27-10-1-7b
kaggle kernels output — (legacy/local; retrain from preserved manifest) -p /tmp/restore_local; retrain from preserved manifest)
kaggle kernels output nguynnguynhung/student-qwen1-7b-v2-1110-labelfirst -p /tmp/restore_student-qwen1-7b-v2-1110-labelfirst
kaggle kernels output nguyentwinhter/v7-1-23-07 -p /tmp/restore_v7-1-23-07
kaggle kernels output nguyentwinhter/student-qwen0-6b-v2-1110-rat -p /tmp/restore_student-qwen0-6b-v2-1110-rat
kaggle kernels output twinhter/student-0-6b-v3-1-teacher-8b -p /tmp/restore_student-0-6b-v3-1-teacher-8b
kaggle kernels output twinhter/labelfirst-v3-1-8b-2110 -p /tmp/restore_labelfirst-v3-1-8b-2110
kaggle kernels output nguyentwinhter/rationale-v3-1-8b-2110 -p /tmp/restore_rationale-v3-1-8b-2110
```

---

## Nhóm A — Deleted Caches & Resume States

### `encoded_pairs*.json` (4 files, `875.59 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.2-rationale-runa-gpt0611-semantic-2026-11-20-seed42-sv371874300/encoded_pairs.json` (`194.42 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.2-rationale-runb-gpt0611-semantic-2026-11-20-seed123-sv371874073/encoded_pairs.json` (`194.42 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.3-rationale-runc-gpt0611-semantic-2026-11-21-seed123-v2/encoded_pairs.json` (`243.38 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.3-rationale-rund-gpt0611-semantic-2026-11-21-seed123-v2/encoded_pairs.json` (`243.38 MB`)

### `optimizer.pt` / `training_state.pt` / `scheduler.pt` / `rng_rank*.pt` (41 files, `947.45 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3-label-first-teacher-chatgpt-evidence-semantic-2026-11-01-complete/checkpoints/Qwen3-1.7B_sem_lf_e3_261101-220659Z/optimizer.pt` (`34.21 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3-label-first-teacher-chatgpt-evidence-semantic-2026-11-01-complete/checkpoints/Qwen3-1.7B_sem_lf_e3_261101-220659Z/scheduler.pt` (`0.00 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3-label-first-teacher-chatgpt-evidence-semantic-2026-11-01-complete-source-rat-slug/checkpoints/Qwen3-1.7B_sem_lf_e3_261101-212736Z/optimizer.pt` (`34.21 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3-label-first-teacher-chatgpt-evidence-semantic-2026-11-01-complete-source-rat-slug/checkpoints/Qwen3-1.7B_sem_lf_e3_261101-212736Z/scheduler.pt` (`0.00 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3-label-first-teacher-chatgpt-evidence-semantic-2026-11-03-complete-f60-l8-a1/checkpoints/Qwen3-1.7B_sem_lf_e3_261103-115837Z/optimizer.pt` (`34.21 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3-label-first-teacher-chatgpt-evidence-semantic-2026-11-03-complete-f60-l8-a1/checkpoints/Qwen3-1.7B_sem_lf_e3_261103-115837Z/scheduler.pt` (`0.00 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3-rationale-teacher-chatgpt-evidence-semantic-2026-11-02-complete/checkpoints/Qwen3-1.7B_sem_rat_e3_261102-233116Z/optimizer.pt` (`34.21 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3-rationale-teacher-chatgpt-evidence-semantic-2026-11-02-complete/checkpoints/Qwen3-1.7B_sem_rat_e3_261102-233116Z/scheduler.pt` (`0.00 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.0.0-label-first-teacher-gpt0611-semantic-2026-11-14-complete-k2213/checkpoints/Qwen3-1.7B_sem_lf_e3_261114-011906Z/optimizer.pt` (`34.21 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.0.0-label-first-teacher-gpt0611-semantic-2026-11-14-complete-k2213/checkpoints/Qwen3-1.7B_sem_lf_e3_261114-011906Z/scheduler.pt` (`0.00 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.0.0-label-first-teacher8b-v4-p6-semantic-2026-11-14-complete-k1275/checkpoints/Qwen3-1.7B_sem_lf_e3_261114-002527Z/optimizer.pt` (`34.21 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.0.0-label-first-teacher8b-v4-p6-semantic-2026-11-14-complete-k1275/checkpoints/Qwen3-1.7B_sem_lf_e3_261114-002527Z/scheduler.pt` (`0.00 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.1-label-first-teacher-chatgpt-evidence-semantic-2026-11-01-complete-k900-w1/checkpoints/Qwen3-1.7B_sem_v31_lf_e3_261101-192412Z/optimizer.pt` (`34.21 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.1-label-first-teacher-chatgpt-evidence-semantic-2026-11-01-complete-k900-w1/checkpoints/Qwen3-1.7B_sem_v31_lf_e3_261101-192412Z/scheduler.pt` (`0.00 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.1-rationale-ordinal-gpt0611-semantic-2026-11-23-seed42/checkpoint-best-e2/rng_rank0.pt` (`0.01 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.1-rationale-ordinal-gpt0611-semantic-2026-11-23-seed42/checkpoint-best-e2/rng_rank1.pt` (`0.01 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.1-rationale-teacher-chatgpt-evidence-semantic-2026-11-01-complete-k900-w1/checkpoints/Qwen3-1.7B_sem_v31_rat_e3_261101-194603Z/optimizer.pt` (`34.21 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.1-rationale-teacher-chatgpt-evidence-semantic-2026-11-01-complete-k900-w1/checkpoints/Qwen3-1.7B_sem_v31_rat_e3_261101-194603Z/scheduler.pt` (`0.00 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.1-rationale-teacher-chatgpt-evidence-semantic-2026-11-03-complete-k1660-w1/checkpoints/Qwen3-1.7B_sem_v31_rat_e3_261103-111215Z/optimizer.pt` (`34.21 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.1-rationale-teacher-chatgpt-evidence-semantic-2026-11-03-complete-k1660-w1/checkpoints/Qwen3-1.7B_sem_v31_rat_e3_261103-111215Z/scheduler.pt` (`0.00 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.1.0-label-first-teacher-gpt0611-semantic-2026-11-14-complete-k1200-w1/checkpoints/Qwen3-1.7B_sem_v31_lf_e3_261113-204843Z/optimizer.pt` (`34.21 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.1.0-label-first-teacher-gpt0611-semantic-2026-11-14-complete-k1200-w1/checkpoints/Qwen3-1.7B_sem_v31_lf_e3_261113-204843Z/scheduler.pt` (`0.00 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.1.0-label-first-teacher8b-v4-p6-semantic-2026-11-14-complete-k1200-w1/checkpoints/Qwen3-1.7B_sem_v31_lf_e3_261113-230356Z/optimizer.pt` (`34.21 MB`) *(inside Group D ckpt dir)*
- `distillation/results/student/student-qwen3-1.7b-v3.1.0-label-first-teacher8b-v4-p6-semantic-2026-11-14-complete-k1200-w1/checkpoints/Qwen3-1.7B_sem_v31_lf_e3_261113-230356Z/scheduler.pt` (`0.00 MB`) *(inside Group D ckpt dir)*
- `distillation/results/student/student-qwen3-1.7b-v3.1.0-rationale-teacher-gpt0611-semantic-2026-11-14-complete-k1660-w1/checkpoints/Qwen3-1.7B_sem_v31_rat_e3_261113-223326Z/optimizer.pt` (`34.21 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.1.0-rationale-teacher-gpt0611-semantic-2026-11-14-complete-k1660-w1/checkpoints/Qwen3-1.7B_sem_v31_rat_e3_261113-223326Z/scheduler.pt` (`0.00 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.1.0-rationale-teacher8b-v4-p6-semantic-2026-11-14-complete-k1275-w1/checkpoints/Qwen3-1.7B_sem_v31_rat_e3_261113-235701Z/optimizer.pt` (`34.21 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.1.0-rationale-teacher8b-v4-p6-semantic-2026-11-14-complete-k1275-w1/checkpoints/Qwen3-1.7B_sem_v31_rat_e3_261113-235701Z/scheduler.pt` (`0.00 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.10-peraspect-gpt0611-semantic-2026-11-28-seed42/checkpoints/epoch_1_0/training_state.pt` (`133.32 MB`) *(inside Group D ckpt dir)*
- `distillation/results/student/student-qwen3-1.7b-v3.10-peraspect-gpt0611-semantic-2026-11-28-seed42/checkpoints/epoch_1_5/training_state.pt` (`133.32 MB`) *(inside Group D ckpt dir)*
- `distillation/results/student/student-qwen3-1.7b-v3.10-peraspect-gpt0611-semantic-2026-11-28-seed42/checkpoints/epoch_2_0/training_state.pt` (`133.32 MB`) *(inside Group D ckpt dir)*
- `distillation/results/student/student-qwen3-1.7b-v3.3-rationale-4ch-ordinal-gpt0611-semantic-2026-11-23-seed42/checkpoint-best-e3/rng_rank0.pt` (`0.01 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.3-rationale-4ch-ordinal-gpt0611-semantic-2026-11-23-seed42/checkpoint-best-e3/rng_rank1.pt` (`0.01 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.5-rationale-rag2-csls-4ch-gpt0611-semantic-2026-11-23-seed42/checkpoint-best-e2/rng_rank0.pt` (`0.01 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.5-rationale-rag2-csls-4ch-gpt0611-semantic-2026-11-23-seed42/checkpoint-best-e2/rng_rank1.pt` (`0.01 MB`)
- `distillation/results/student/student-qwen3-1.7b-v6.1-label-first-teacher-chatgpt-evidence-semantic-2026-11-01-partial/checkpoints/Qwen3-1.7B_sem_lf_e2_261101-211658Z/optimizer.pt` (`34.21 MB`)
- `distillation/results/student/student-qwen3-1.7b-v6.1-label-first-teacher-chatgpt-evidence-semantic-2026-11-01-partial/checkpoints/Qwen3-1.7B_sem_lf_e2_261101-211658Z/scheduler.pt` (`0.00 MB`)
- `distillation/results/student/student-qwen3-1.7b-v6.1-rationale-teacher-chatgpt-evidence-semantic-2026-11-01-complete/checkpoints/Qwen3-1.7B_sem_rat_e3_261101-222056Z/optimizer.pt` (`34.21 MB`)
- `distillation/results/student/student-qwen3-1.7b-v6.1-rationale-teacher-chatgpt-evidence-semantic-2026-11-01-complete/checkpoints/Qwen3-1.7B_sem_rat_e3_261101-222056Z/scheduler.pt` (`0.00 MB`)
- `distillation/results/student/student-qwen3-1.7b-v6.1-rationale-teacher-chatgpt-evidence-semantic-2026-11-03-complete-f60-bridge512-s0p1/checkpoints/Qwen3-1.7B_sem_rat_e3_261103-115342Z/optimizer.pt` (`34.21 MB`)
- `distillation/results/student/student-qwen3-1.7b-v6.1-rationale-teacher-chatgpt-evidence-semantic-2026-11-03-complete-f60-bridge512-s0p1/checkpoints/Qwen3-1.7B_sem_rat_e3_261103-115342Z/scheduler.pt` (`0.00 MB`)

### `__pycache__` (2 dirs) & `.DS_Store` (8 files)
- `distillation/experiments/resources/__pycache__/` (13 files, `0.97 MB`)
- `tools/web_oracle/__pycache__/` (1 files, `0.05 MB`)
- `.DS_Store` (`6148 B`)
- `distillation/.DS_Store` (`6148 B`)
- `distillation/experiments/.DS_Store` (`6148 B`)
- `distillation/experiments/training/.DS_Store` (`6148 B`)
- `distillation/results/.DS_Store` (`6148 B`)
- `distillation/results/reports/.DS_Store` (`6148 B`)
- `tools/web_oracle/.DS_Store` (`6148 B`)
- `tools/web_oracle/batches/.DS_Store` (`6148 B`)

---

## Nhóm B — Deleted `train_examples.json` Raw Dumps (13 files, `130.62 MB`)

- `distillation/results/student/student-qwen3-0.6b-v3-rationale-teacher14b-evidence-semantic-2026-10-09-complete/train_examples.json` (`9.76 MB`)
- `distillation/results/student/student-qwen3-1.7b-v1-hard-distillation-semantic-2026-09-25-complete-legacy/sudo_student_hard/semantic/hard/train_examples.json` (`4.45 MB`)
- `distillation/results/student/student-qwen3-1.7b-v1-label-first-teacher8b-explanation-semantic-2026-09-19-complete-legacy/semantic/label_first/train_examples.json` (`8.78 MB`)
- `distillation/results/student/student-qwen3-1.7b-v1-rationale-teacher8b-explanation-semantic-2026-09-19-complete-legacy/semantic/label_first/train_examples.json` (`8.78 MB`)
- `distillation/results/student/student-qwen3-1.7b-v1-rationale-teacher8b-explanation-semantic-2026-09-19-complete-legacy/semantic/rationale/train_examples.json` (`15.63 MB`)
- `distillation/results/student/student-qwen3-1.7b-v2-label-first-teacher8b-evidence-semantic-2026-10-03-complete/train_examples.json` (`10.29 MB`)
- `distillation/results/student/student-qwen3-1.7b-v2-rationale-teacher8b-evidence-semantic-2026-09-29-complete/train_examples.json` (`9.21 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3-label-first-teacher14b-evidence-semantic-2026-10-09-complete/train_examples.json` (`11.91 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3-label-first-teacher8b-evidence-semantic-2026-10-03-complete/train_examples.json` (`11.93 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3-rationale-teacher14b-evidence-semantic-2026-10-09-complete/train_examples.json` (`9.76 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3-rationale-teacher8b-evidence-semantic-2026-10-03-complete/train_examples.json` (`9.78 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.4-rationale-rag2-gpt0611-semantic-2026-11-20-complete-k1200-w1-seed42-sv371873480/train_examples.json` (`9.60 MB`)
- `distillation/results/student/student-qwen3-1.7b-v3.4-rationale-rag2-gpt0611-semantic-2026-11-20-complete-k1660-w1-seed42-sv371870728/train_examples.json` (`10.76 MB`)
