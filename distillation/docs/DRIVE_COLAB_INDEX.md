# Google Drive & Colab Index (SUDO)

> Tài khoản Google Drive đang kết nối (`gdrive` CLI): **`nhdnguyen05@gmail.com`**
> Cập nhật cấu trúc chuẩn: **2026-12-08** — toàn bộ file SUDO đã gom gọn vào `MyDrive/SUDO/` (giữ nguyên toàn bộ File ID / link Colab và giữ nguyên path runtime `colab_runs/`, `student_v7/`, `selections/`).

## 0. Cấu trúc thư mục chuẩn trên Google Drive (`MyDrive/SUDO/`)
- **`MyDrive/SUDO/`** (`12iXh5kI92d4loI9bvBtru4MnTK91vRGu`)
  - **`colab_notebooks/`** (`1kIgnOknQ-ULOpDENYGf7JdaIJV_K6EyO`)
    - `best_student/` (`1WqNO1NvWyJ0jpBml9bgtAt4DzrmwdDA4`) — Bộ chốt V3.9 Simple (Full + 3 Ablations: Sym-TTA, NoSameMargin, No1Token) + `README_ABLATIONS.md`
    - `v3_v6_suite_17b/` (`1C_9uwCp7sOltG_fnQh_9GArMhYCeh2Hh`) — 5 notebook 1-GPU Colab (`V3.1/V6.2/V3.7/V3.9`) + `COLAB_17B_POTENTIAL_SETTINGS.md`
    - `v7_large/` (`1l1C03AYGAwJaaErr3Leagy9MS_7hLkdY`) — 3 notebook V7.1 Large (`4B 3ep`, `4B Continue`, `8B 4ep`)
  - **`colab_runs/`** (`1VPZb7nHtn8k1bHlUnzHBpaH3SpM4IMP3`) — Output runtime của bộ 5 notebook 1-GPU *(không đổi path)*
  - **`student_v7/`** (`1_YqjqZKOw6ho0H-RaFRKT6hAONvGtgSc`) — Output runtime của bộ 3 notebook V7.1 Large *(không đổi path)*
  - **`selections/`** (`1aDyCyTUyKAIEx6C2edyQGZ5eFWIyboOO`) — Cache selection IDs *(không đổi path)*
  - **`docs/`** (`1ZEYRPa1YEbkCgpLb0htQP1z090ucu0JM`) — Tài liệu / slide bàn giao SUDO
  - **`archive_checkpoints/`** (`1zPLoBKnc2Ds17c_07_uBq3puOiX3-mvu`) — Checkpoints đã offload từ máy local theo từng đợt
    - `2026-12-05_v0_v10_initial/` (`1HTPJmfD6oVsDoJC29XJo8CYRJAwZR6rV`) — Đợt 1 (`546` files, `8.725 GiB` gốc)
    - `2026-12-08_qwen06b_5ep/` (`1orizjWeQK2BXBjOvgoFVu-3GMPlrIhPk`) — Đợt 2 (`11` runs `Qwen3-0.6B` 5ep, `60` files, `705.97 MiB` gốc)
    - `2026-12-10_v39_wave1_wave2_and_v31/` (`1-h_OL8CLl4AjcM0W-oQABzL2Ef0L1GpT`) — Đợt 3 (`14` runs `V3.9 Wave 1–2` + `V3.1 0.6B/1.7B`, `56` files, `1,087.60 MiB` gốc)
    - *(Trực tiếp trong `archive_checkpoints/`)* — Đợt 4 (`2026-12-12`, `22` runs `V3.9 Wave 3–8 / Run 13–34`, `88` files nặng, `1.755 GiB` gốc)
    - *(Trực tiếp trong `archive_checkpoints/`)* — Đợt 5 (`2026-12-17`, `17` runs `V3.9 Wave 9–13 / Run 35–41, 46–55`, `5` gói `.tar.gz`, `68` files nặng, `1.329 GiB` gốc)
    - *(Trực tiếp trong `archive_checkpoints/`)* — Đợt 6 (`2026-12-17`, `12` runs `V3.9 Wave 14–15 / Run 56–67`, `3` gói `.tar.gz`, `54` files nặng, `0.805 GiB` gốc)
    - *(Trực tiếp trong `archive_checkpoints/`)* — Đợt 7 (`2026-12-18`, `12` runs `V3.9 Wave 16–17 / Run68–79`, `4` gói `.tar.gz`, `60` file nặng, `0.811 GiB` gốc)
    - *(Trực tiếp trong `archive_checkpoints/`)* — Đợt 8 (`2026-12-18`, `6` runs `V3.9 Wave18 / Run80–85`, `2` gói `.tar.gz`, `24` file nặng, `435.42 MiB` gốc)
    - *(Trực tiếp trong `archive_checkpoints/`)* — Đợt 9 (`2026-12-23`, `12` runs `V3.9 Wave19–20 / Run86–97`, `4` gói `.tar.gz`, `42` file nặng, `858.80 MiB` gốc)
    - *(Trực tiếp trong `archive_checkpoints/`)* — Đợt 10 (`2026-12-23`, `12` runs `V3.9 Wave21–22 / Run98–109`, `4` gói `.tar.gz`, `49` file nặng, `891.09 MiB` gốc)
    - *(Trực tiếp trong `archive_checkpoints/`)* — Đợt 11 (`2026-12-24`, `6` runs `V3.9 Wave22–23 / Run110–115`, `3` gói `.tar.gz`, `24` file nặng, `367.65 MiB` gốc)
    - *(Trực tiếp trong `archive_checkpoints/`)* — Đợt 12 (`2026-12-24`, `5` runs `V3.9 Wave23 / Run116–120`, `2` gói `.tar.gz`, `20` file nặng, `371.97 MiB` gốc)
    - *(Trực tiếp trong `archive_checkpoints/`)* — Đợt 13 (`2026-12-24`, `1` run `V3.9 Wave23 / Run121`, `1` gói `.tar.gz`, `3` file nặng, `61.45 MiB` gốc)
    - *(Trực tiếp trong `archive_checkpoints/`)* — Đợt 14 (`2026-12-24`, `1` run `V3.9 Wave23 / Run122`, `1` gói `.tar.gz`, `2` file nặng, `59.44 MiB` gốc)
    - *(Trực tiếp trong `archive_checkpoints/`)* — Đợt 15 (`2026-12-25`, `3` runs `V3.9 Wave23 / Run123–125`, `1` gói `.tar.gz`, `14` file nặng, `163.07 MiB` gốc)
    - *(Trực tiếp trong `archive_checkpoints/`)* — Đợt 16 (`2026-12-30`, FastText SVM và XGBoost, phase 1–2, 4 ZIP, 33.30 MiB gốc)
    - *(Trực tiếp trong `archive_checkpoints/`)* — Đợt 17 (`2026-12-30`, `5` runs `V3.9 Wave24 / Run126–130`, `1` gói `.tar.gz`, `25` file nặng, `273.47 MiB` gốc)

## 1. Colab Notebooks (`MyDrive/SUDO/colab_notebooks/`)
### 1.0 Bộ Chốt Chạy & Ablation Study `best_student/` (ID: `1WqNO1NvWyJ0jpBml9bgtAt4DzrmwdDA4`)
> `V3.9 Simple` (`ENABLE_K5_GATING=False`, `ENABLE_SOUP=False`, `Qwen3-1.7B` mặc định, hỗ trợ `0.6B/1.7B/4B/8B`, output vào `MyDrive/SUDO/colab_runs/best_student/`):
- **Full Model (Đối chứng — Anti-Dilution + 1-Token + 4-Logit + Sym-TTA):** `1m3nBIsOBS2aXO8LCtG98Dea3JQk3KK73` — https://colab.research.google.com/drive/1m3nBIsOBS2aXO8LCtG98Dea3JQk3KK73
- **Ablation 1 — Sym-TTA (`Set 1A`: Sym-TTA OFF | `Set 1B`: + Train Swap OFF):** `1xxafPUVXwx9pIs6iCF52cHnhfO1EalrO` — https://colab.research.google.com/drive/1xxafPUVXwx9pIs6iCF52cHnhfO1EalrO
- **Ablation 2 — Bỏ SAME Margin (`Set 2A`: `m=0.0` | `Set 2B`: `m=0.0` + Hard CE):** `1uKYivlQ3MG1Hw6JHm8e7YKx4pw7O-5w1` — https://colab.research.google.com/drive/1uKYivlQ3MG1Hw6JHm8e7YKx4pw7O-5w1
- **Ablation 3 — Mã hóa 1-Token (`Set 3A`: Multi-Token + Vocab CE | `Set 3B`: 1-Token + Vocab CE):** `1ac5iluRJi1oGCjCScEo7xdbBRNjQrve5` — https://colab.research.google.com/drive/1ac5iluRJi1oGCjCScEo7xdbBRNjQrve5
- **Hướng dẫn 3×2 cấu hình (`README_ABLATIONS.md`):** `1ftN2pq8Xvm30iK2iJUt829BZomYcvFEi` — https://drive.google.com/file/d/1ftN2pq8Xvm30iK2iJUt829BZomYcvFEi/view
- **V3.1 New 1-GPU Colab (`seed=42`, `Qwen3-1.7B`, 3ep, `K=1,660`, `w=1.0`, `GPT0611`, Pure-PyTorch FP16 Merge + Swap Consistency):** `1a_UCPRij9cPjZ6EC9w_I7buk91BV6Mj3` — https://colab.research.google.com/drive/1a_UCPRij9cPjZ6EC9w_I7buk91BV6Mj3
- **V3.9 Run 13 `epoch_3.0` Test-Only (`1token_semantic`, `s42`, Standard T4, Pure-PyTorch FP16 + Lockstep Sym-TTA):** `1YlvFS_suU2VxClNOzE-v-APBwJ9bxTo4` — https://colab.research.google.com/drive/1YlvFS_suU2VxClNOzE-v-APBwJ9bxTo4 *(adapter + outputs: `MyDrive/SUDO/colab_runs/run13_e3_test_eval/`, ID `14At2NXMrUHqAR4HoAbTpEbEVqUXkgN8o`)*
- **V3.9 Sem1Tok Gold-Only 1-GPU Colab (`seed=2026`, `K=0, EW=0.0`, `1.7B`, 3ep, `eff_batch=8`, Tie-break Val Exact):** `1E8_Q-nfp_6WvtitSRdfBTq8Iu6DdPBwv` — https://colab.research.google.com/drive/1E8_Q-nfp_6WvtitSRdfBTq8Iu6DdPBwv *(output: `MyDrive/SUDO/colab_runs/wave4_r23_sem1tok_goldonly_s2026`)*
- **V3.1 New Test-Only (`Run 11 s123` + `Run 12 s2026`, Standard T4, Pure-PyTorch FP16 Merge — không dùng `peft`/`torchao`):** `1DrykzHKTySqyCEODyEtvo__iHzgaeGPn` — https://colab.research.google.com/drive/1DrykzHKTySqyCEODyEtvo__iHzgaeGPn
  - Thư mục data & adapters trên Drive: `MyDrive/SUDO/colab_runs/v31_new_test_eval/` (`1hSfSnaB8sMR6cn3HdsEVlb8inacFl4mu`) → `data/beer-com-reviews_test.csv` (`1EbUf7bcejpz5lGBVhdAW21kVXoAQHPLo`), `adapters/run11_s123/` (`1Y4cPkkzPWU9sAb8Rg4JBzXRuN-o5X-3J`), `adapters/run12_s2026/` (`1LMho-TuFzTrU0ATJJUZEe_75_3471xmR`), `outputs/` (`1kxD_Fw2wlA28vpVRdwiSyvHgnguaDoYr`)

### 1.1 Bộ 5 Notebook 1-GPU Colab (`v3_v6_suite_17b/`, ID: `1C_9uwCp7sOltG_fnQh_9GArMhYCeh2Hh`)
> `Qwen3-1.7B` mặc định, 3ep, hỗ trợ `0.6B/1.7B/4B/8B`, output vào `MyDrive/SUDO/colab_runs/`:
- **Baseline 1 (`V3.1 Rationale`, `K=1660, w=1.0`):** `1pRHln4Um8Lhrj5EMG9P-SvS0KQYYVr6H` — https://colab.research.google.com/drive/1pRHln4Um8Lhrj5EMG9P-SvS0KQYYVr6H
- **Baseline 2 (`V3.1 Label-First`, `K=900, w=1.0`):** `1otFqNikb0bbdn1qVchk6SQxsuPjtKXmM` — https://colab.research.google.com/drive/1otFqNikb0bbdn1qVchk6SQxsuPjtKXmM
- **Bridge (`V6.2 Bridge 512×0.1`, Swap/Soup ON):** `1apxXOLB-a42IJcFctZlqwgF2WLs4_mSH` — https://colab.research.google.com/drive/1apxXOLB-a42IJcFctZlqwgF2WLs4_mSH
- **Token Localization 4-ch (`V3.7 / V3.3`, `λ=0.1`, Swap/Soup OFF):** `1avjMcc8Gqyd-9WTXY86vHDGCBRPyReUs` — https://colab.research.google.com/drive/1avjMcc8Gqyd-9WTXY86vHDGCBRPyReUs
- **Sym-TTA + Anti-Dilution (`V3.9` gốc, có K5 & Soup):** `1Kd4kTWULdMzoA52x5z-vyXCZsjkI-2Dj` — https://colab.research.google.com/drive/1Kd4kTWULdMzoA52x5z-vyXCZsjkI-2Dj
- **V3.9 Simple (Anti-Dilution + Sym-TTA, KHÔNG K5, KHÔNG Soup — bản chốt gọn):** `1F25nZhewZiAo_lbcT8lziXpZnCOhupPK` — https://colab.research.google.com/drive/1F25nZhewZiAo_lbcT8lziXpZnCOhupPK
- **Hướng dẫn & 10 cấu hình tiềm năng (`COLAB_17B_POTENTIAL_SETTINGS.md`):** `1KQPgVlxHMRWxmNZShQKEvK0dH-waaZta` — https://drive.google.com/file/d/1KQPgVlxHMRWxmNZShQKEvK0dH-waaZta/view

### 1.2 Bộ 3 Notebook V7.1 Large (`v7_large/`, ID: `1l1C03AYGAwJaaErr3Leagy9MS_7hLkdY`)
- **V7.1 Qwen3-4B (3 epochs gốc — T4 FP16):**
  - File: `SUDO_Student_EvidenceFirst_V7_1_Large_Colab.ipynb`
  - Drive ID: `1rWkKqD8ImK7s7Chp6EJ2iu2sbQUjZkR8`
  - Colab URL: https://colab.research.google.com/drive/1rWkKqD8ImK7s7Chp6EJ2iu2sbQUjZkR8
- **V7.1 Qwen3-4B Continuation (Epoch 3 → 5, +2 epochs, `lr=5e-5`, `warmup=0.05`):**
  - File: `SUDO_Student_EvidenceFirst_V7_1_Large_Colab_Continue.ipynb`
  - Drive ID: `1uAGqQjar7ZHmxcizmPMvKGGGSRDJE3LP`
  - Colab URL: https://colab.research.google.com/drive/1uAGqQjar7ZHmxcizmPMvKGGGSRDJE3LP
- **V7.1 Qwen3-8B (4 epochs — L4 BF16, `r=8/alpha=16`, `dropout=0.10`, `lr=1e-4`, `warmup=0.05`, `train_bs=2/acc=4`, `eval_bs=4`):**
  - File: `SUDO_Student_EvidenceFirst_V7_1_Large_Colab_8B_4ep.ipynb`
  - Drive ID: `16ddP3A9hj68vGdhq7f1rv5FXfz3t0v1s`
  - Colab URL: https://colab.research.google.com/drive/16ddP3A9hj68vGdhq7f1rv5FXfz3t0v1s

## 2. Output & Checkpoints trên Drive (`MyDrive/SUDO/student_v7/`)
- **Run 3-epoch gốc (`v71_qwen3-4b_gpt0611_k1200_seed42`):**
  - Drive Folder ID: `132SgXu66Ap7HGo7QEW3CGY1Fv2pqsHGn`
  - Path trong Colab: `/content/drive/MyDrive/SUDO/student_v7/v71_qwen3-4b_gpt0611_k1200_seed42`
  - Cấu trúc chính: `preflight.json`, `resume_latest.json`, `resume/`, `epoch_checkpoints.json`, `checkpoints/`, `evaluation_*/`, `training_history.json`, `best_checkpoint.json`, `best_checkpoint_and_results.zip`
- **Run Continuation Epoch 3 → 5 (`v71_qwen3-4b_gpt0611_k1200_seed42_cont_e3_to_e5`):**
  - Drive Folder ID: `1pRBx-wOTV36zJMXaTx4EYaD0xheysguA`
  - Path trong Colab: `/content/drive/MyDrive/SUDO/student_v7/v71_qwen3-4b_gpt0611_k1200_seed42_cont_e3_to_e5`
- **Run Qwen3-8B 4 epochs (`v71_qwen3-8b_gpt0611_k1200_seed42_4ep_r16_lr1e4`):**
  - Drive Folder ID: `13WEjtZgmXnn4X2Wyymts6aE6TS4Dikt5`
  - Path trong Colab: `/content/drive/MyDrive/SUDO/student_v7/v71_qwen3-8b_gpt0611_k1200_seed42_4ep_r16_lr1e4`

## 3. Tài liệu & Slide (`MyDrive/SUDO/docs/`, ID: `1ZEYRPa1YEbkCgpLb0htQP1z090ucu0JM`)
- **Slide bàn giao tổng quan (`SUDO_Distillation_Handover_2026-12-01`):**
  - Presentation ID: `14F92x8xDiU9mRwyiDnC6mXy8Qe439LHA-6FoTH5oyMU`
  - URL: https://docs.google.com/presentation/d/14F92x8xDiU9mRwyiDnC6mXy8Qe439LHA-6FoTH5oyMU/edit
- **Slide trình bày gọn V3.9 (`SUDO_V3_9_AntiDilution_SymTTA_Slides`, 8 slides — bản chốt 09/12: bỏ K5/Soup/Ordinal/SAME, đủ 6/6 Ablation):**
  - Presentation ID: `1-JKdqthJso203cCs6SrlyUd1TRy2oMG4RtrNXsoNjCY`
  - URL: https://docs.google.com/presentation/d/1-JKdqthJso203cCs6SrlyUd1TRy2oMG4RtrNXsoNjCY/edit
- **Hướng dẫn & Hyperparams Wave 2 — 6 Runs Kaggle (`KAGGLE_WAVE2_6_RUNS_2026-12-09.md`):**
  - File ID: `1zmJIg7saqgFDt7bfB4KWDbjdPGt52UBs`
  - URL: https://drive.google.com/file/d/1zmJIg7saqgFDt7bfB4KWDbjdPGt52UBs/view
- **Slide kỹ thuật chi tiết V3.9 (`SUDO_V3_9_AntiDilution_SymTTA_DeepDive`, 10 slides, bản tham khảo đầy đủ):**
  - Presentation ID: `14FxqNZzqbEn5tAvz9mIq_wQFU0_uNWUyWAD0vBTUj7U`
  - URL: https://docs.google.com/presentation/d/14FxqNZzqbEn5tAvz9mIq_wQFU0_uNWUyWAD0vBTUj7U/edit

## 4. Lệnh kiểm tra nhanh cho Agent
```bash
gdrive readonly ls 12iXh5kI92d4loI9bvBtru4MnTK91vRGu --json
gdrive readonly ls 1zPLoBKnc2Ds17c_07_uBq3puOiX3-mvu --json
```

## 5. Archive Checkpoints đã offload (`MyDrive/SUDO/archive_checkpoints/`, ID: `1zPLoBKnc2Ds17c_07_uBq3puOiX3-mvu`)
- **Tool tái sử dụng:** `distillation/tools/offload_checkpoints_to_drive.py` (`--pack`, `--upload`, `--prune`)
- **Khôi phục tại repo root:** `tar -xzf <bundle>.tar.gz` (giữ nguyên relative path `distillation/results/student/...`)

### 5.1 Đợt 1 — `2026-12-05_v0_v10_initial/` (ID: `1HTPJmfD6oVsDoJC29XJo8CYRJAwZR6rV`)
> Đã xác minh byte-size trên Drive (2026-12-05); tổng `546` files (`8.725 GiB` gốc đã xoá cục bộ):
- `sudo_student_ckpts_v0_v2.tar.gz` — ID: `1bQ0ujiCc_ygmZNPuAuvaUf7P4-ppn1M0` (`292,295,242` bytes / `0.272 GiB`, 20 files)
- `sudo_student_ckpts_v3.tar.gz` — ID: `1hW_MmD9Ii8rMAwtQvJy21RIzd3iKbMsS` (`4,409,830,688` bytes / `4.107 GiB`, 313 files)
- `sudo_student_ckpts_v4_v7.tar.gz` — ID: `18SC5ApJ0O8KQd8G6mD3WMXsnQCm6IwGs` (`1,985,594,348` bytes / `1.849 GiB`, 153 files)
- `sudo_student_ckpts_v8_v10_other.tar.gz` — ID: `1hEguBsXxUIGQUW2X1fqbo9lNaidTJH8N` (`916,462,751` bytes / `0.854 GiB`, 60 files)
- `SHA256SUMS.txt` — ID: `1jzm09rkCmBcSNZ-5322lpK-GEMr4q_Ta` (`442` bytes)
- `OFFLOAD_MANIFEST.json` — ID: `1MRAci8Pk8fIpFOSyN3ku6YUGRwINdAAL` (`144,439` bytes)

### 5.2 Đợt 2 — `2026-12-08_qwen06b_5ep/` (ID: `1orizjWeQK2BXBjOvgoFVu-3GMPlrIhPk`)
> Đã xác minh byte-size 100% trên Drive (2026-12-08); tổng `11` runs `Qwen3-0.6B` 5-epoch (`60` files binary/tokenizer, `705.97 MiB` gốc đã xoá cục bộ; toàn bộ JSON metrics, predictions, configs giữ nguyên trên máy):
- `sudo_student_ckpts_2026-12-08_v3_7_loc4ch.tar.gz` — ID: `1ydbxKkA_03WCtHq5iShv3lnstNnrgvIS` (`172,445,534` bytes / `164.46 MiB`, 20 files — 4 runs `sv379457530`, `sv379624270`, `sv379457951`, `sv379623787`, SHA-256: `37dcc4e69633...`)
- `sudo_student_ckpts_2026-12-08_v3_9_antidilution.tar.gz` — ID: `1XiicK_OuDdUv2bacpVlmENjO_GHnsQGO` (`210,727,492` bytes / `200.97 MiB`, 20 files — 3 runs `sv379620552`, `sv379459252`, `sv379459589`, SHA-256: `49f391f2103a...`)
- `sudo_student_ckpts_2026-12-08_v6_2_bridge.tar.gz` — ID: `1r-CnPK9Nz0dltztXMcm8AmhDY2oLfYf6` (`171,888,246` bytes / `163.93 MiB`, 20 files — 4 runs `sv379663214`, `sv379457197`, `sv379638634`, `sv379454405`, SHA-256: `f77f69f191fd...`)
- `SHA256SUMS.txt` — ID: `1Yb7hOPOYabAktih-Gd1lneJIIdGA1mqG` (`384` bytes)
- `OFFLOAD_MANIFEST.json` — ID: `1PKPernAg1ndQ2vXZdqSOoibpZQ5kv9cS` (`17,955` bytes)

### 5.3 Đợt 3 — `2026-12-10_v39_wave1_wave2_and_v31/` (ID: `1-h_OL8CLl4AjcM0W-oQABzL2Ef0L1GpT`)
> Đã xác minh byte-size 100% trên Drive (2026-12-10); tổng `14` runs (`56` files binary/tokenizer, `1,087.60 MiB` gốc đã xoá cục bộ; toàn bộ JSON metrics, predictions, configs, CSVs giữ nguyên trên máy):
- `sudo_student_ckpts_2026-12-10_v3_9_wave1_ablations.tar.gz` — ID: `1G3zGkrVaYAL1aifNZvi56KCNGP3Fl7j5` (`416,107,564` bytes / `396.83 MiB`, 24 files — 6 runs `V3.9` Wave 1 `Run 1–6`, SHA-256: `eaa1929ecc06...`)
- `sudo_student_ckpts_2026-12-10_v3_9_wave2.tar.gz` — ID: `12SPpwIchlSBrkMtzu8_VliGyAj2YU3s2` (`277,399,792` bytes / `264.55 MiB`, 16 files — 4 runs `V3.9` Wave 2 `Run 7–10`, SHA-256: `29a437837389...`)
- `sudo_student_ckpts_2026-12-10_v3_1_baseline.tar.gz` — ID: `1MvzJ4zVtcoiIlg_NX8wgloqFGZzq8Y8e` (`222,883,255` bytes / `212.56 MiB`, 16 files — 2 runs `0.6B V3.1 s123` + 2 runs `1.7B V3.1 New s123/s2026`, SHA-256: `b6d8e947cd8c...`)
- `SHA256SUMS.txt` — ID: `1bNcAeDXw1vSHzDiQvlc85aMQ83yJeEoa` (`388` bytes)
- `OFFLOAD_MANIFEST.json` — ID: `17nELSFDVvSVNwIYONRkUe4DQwjVurrJ7` (`17,192` bytes)

### 5.4 Đợt 4 — 12/12/2026: V3.9 Wave3–Wave8 (Run13–34)

Upload trực tiếp vào thư mục `archive_checkpoints` đã có
([mở Drive](https://drive.google.com/drive/folders/1zPLoBKnc2Ds17c_07_uBq3puOiX3-mvu));
không tạo folder mới.

- **22 checkpoint**, đủ **242 file** adapter/tokenizer/config; giữ nguyên relative path repo.
- Đã đọc kiểm tra SHA-256 từng file trong archive, tải lại cả ba file từ Drive và
  đối chiếu SHA-256 với bản local trước khi prune.
- Đã xoá **88 file nặng**, giải phóng **1,797.09 MiB (1.755 GiB)**;
  metadata, metrics và predictions giữ local. (Đơn vị GiB chính xác xem receipt.)

| File | Drive | Bytes | SHA-256 |
|---|---|---:|---|
| `sudo_student_ckpts_2026-12-12_v39_wave3_wave8.tar.gz` | [Tải](https://drive.google.com/file/d/1QdNYGAOOlJ1F77yHu-9fjNRv3Ws6ZbSN/view) | 1,526,225,086 | `e62052e1e4549c23fd78051f7c291d9c1091e2182115ba6776145e23dace9b5f` |
| `OFFLOAD_MANIFEST_2026-12-12_v39_wave3_wave8.json` | [Tải](https://drive.google.com/file/d/1YwZ-94Kd9oQnsv_PSyjz-HKpbHxoZ7cZ/view) | 84,276 | `3d65cf451b6a5035e34ef19dcee307454721fc5c835bb631184cc9cc665b8193` |
| `SHA256SUMS_2026-12-12_v39_wave3_wave8.txt` | [Tải](https://drive.google.com/file/d/1pdB_NN5xwerGcMEqIH8L_x5sn5o2CnTc/view) | 234 | `847450e9e2ede143f9bf8055a45a291533c86a71b12a3df74e3768e54fda10e5` |

Receipt đã xác minh và danh sách SHA-256 theo từng file:
[`2026-12-12_checkpoint_offload.json`](../results/reports/runs/2026-12-12_checkpoint_offload.json).

Khôi phục từ repo root:

```bash
tar -xzf sudo_student_ckpts_2026-12-12_v39_wave3_wave8.tar.gz
```

### 5.5 Đợt 5 — 17/12/2026: V3.9 Wave9–Wave13 (Run35–41, 46–55)

Upload trực tiếp vào thư mục `archive_checkpoints` đã có
([mở Drive](https://drive.google.com/drive/folders/1zPLoBKnc2Ds17c_07_uBq3puOiX3-mvu)),
chia thành **5 gói theo wave/nhóm run** (`198–265 MiB`/gói) để tránh ngắt chunk khi Drive API giới hạn request/phút.

- **17 checkpoint** (`16× Qwen3-1.7B` `r35–r41, r46–r48, r50–r55` + `1× Qwen3-0.6B` `r49`), đủ **187 file** adapter/tokenizer/config; giữ nguyên relative path repo.
- Đã kiểm tra SHA-256 bit-exact `187/187` tệp trong các gói `.tar.gz` cục bộ, đối chiếu khớp byte-size 100% trên Drive cho cả 7 tệp (và round-trip SHA-256 cho 3/5 gói đầu theo yêu cầu dừng sớm kiểm tra tải ngược).
- Đã xoá **68 file nặng**, giải phóng **1,360.66 MiB (1.329 GiB)**; toàn bộ metadata, config, metrics và predictions giữ local.

| File | Runs | Drive | Bytes | SHA-256 |
|---|---|---|---:|---|
| `sudo_student_ckpts_2026-12-17_v39_wave9_11_noformat.tar.gz` | `r35–r37` (3) | [Tải](https://drive.google.com/file/d/1DseyhhaUpMieKhd9Goi6pIdjw8SHVBAw/view) | 208,116,855 | `7d9277e364b7d9b4e59e062b5505dd9839ae384642092369df827713f739be3b` |
| `sudo_student_ckpts_2026-12-17_v39_wave9_11_main.tar.gz` | `r38–r41` (4) | [Tải](https://drive.google.com/file/d/1yzaqfy9LLHNWpJJbKwG_YWRud7nQDDQ7/view) | 277,491,791 | `538b863a6a027f833318124428c4dc02d08d0736df5156df0157bc32453d62c9` |
| `sudo_student_ckpts_2026-12-17_v39_wave12_ldw35_06b.tar.gz` | `r46–r49` (4) | [Tải](https://drive.google.com/file/d/1E1cikTEFQEio7jI9hUcOmHuQ5_3_YeU2/view) | 250,224,684 | `e19feacfadacd8ed52b21c0c6b921ad573f35ee4c51032bd0909f358678b5fe4` |
| `sudo_student_ckpts_2026-12-17_v39_wave13_mainclean.tar.gz` | `r50–r52` (3) | [Tải](https://drive.google.com/file/d/1eGiisLtbHN17WHfrzZGmbA4JLQ10Dod5/view) | 208,122,225 | `970b89e016cdeb1e6d0e478f544a56ba5023aab48eca18e7eaeed26684e20f64` |
| `sudo_student_ckpts_2026-12-17_v39_wave13_goldonlyclean.tar.gz` | `r53–r55` (3) | [Tải](https://drive.google.com/file/d/1R6A5zdswDzy6H1yr7eVwBcn_RLC6Q9HJ/view) | 208,105,544 | `56fe7578e68b90faf7e3688b8b3b03c94f2ae91986017967539f5d4419bb1b75` |
| `OFFLOAD_MANIFEST_2026-12-17_v39_wave9_wave13.json` | 17 runs | [Tải](https://drive.google.com/file/d/1X0uovLgnwjDWMGQVA09Wn7MtU5hOCIyz/view) | 86,765 | `5ca0be751bbc0a572115e6b576f4043f8d867231a051d5d610794fe68cbe31d2` |
| `SHA256SUMS_2026-12-17_v39_wave9_wave13.txt` | checksums | [Tải](https://drive.google.com/file/d/1nqPFbDwTcRZFMZeIZZ0gq4scFz19-Z76/view) | 738 | `95ed47fd07bf4ad572492cfa36fb2da1302aac12e7301f978cec9bf78e7f0c4a` |

Receipt đã xác minh và danh sách SHA-256 theo từng file:
[`2026-12-17_checkpoint_offload.json`](../results/reports/runs/2026-12-17_checkpoint_offload.json).

Khôi phục từ repo root (giải nén gói tương ứng cần dùng):

```bash
tar -xzf sudo_student_ckpts_2026-12-17_v39_wave13_mainclean.tar.gz
```

### 5.6 Đợt 6 — 17/12/2026: V3.9 Wave14–Wave15 (Run56–67)

Upload trực tiếp vào thư mục `archive_checkpoints` đã có
([mở Drive](https://drive.google.com/drive/folders/1zPLoBKnc2Ds17c_07_uBq3puOiX3-mvu)),
chia thành **3 gói theo wave/nhóm run** (`204–241 MiB`/gói).

- **12 checkpoint** (`6× Qwen3-0.6B` Wave 14 `r56–r61` + `6× Qwen3-1.7B` Wave 15 `Loc03 r62–r64` & `Loc08 r65–r67` gồm cả `loc_head.pt`), đủ **138 file** adapter/loc_head/tokenizer/config; giữ nguyên relative path repo.
- Đã đối chiếu khớp byte-size 100% trên Drive cho cả 5 tệp trước khi prune (không tải ngược về theo yêu cầu).
- Đã xoá **54 file nặng**, giải phóng **824.27 MiB (0.805 GiB)**; toàn bộ metadata, config, metrics và predictions giữ local.

| File | Runs | Drive | Bytes | SHA-256 |
|---|---|---|---:|---|
| `sudo_student_ckpts_2026-12-17_v39_wave14_06b_r56_r61.tar.gz` | `r56–r61` (6) | [Tải](https://drive.google.com/file/d/1F7ZfFboB1VjAd94OTJm2KVrfzk_C8QsE/view) | 252,604,243 | `642207039c272cc52cbc95f9abfe243f7710f45c47c67df8782c6853b1016771` |
| `sudo_student_ckpts_2026-12-17_v39_wave15_loc03_r62_r64.tar.gz` | `r62–r64` (3) | [Tải](https://drive.google.com/file/d/1752MeXSmaxb87oqz-iZ7Em_KnkRNNx7P/view) | 213,952,497 | `79b6efc483a6c66edba7d6af21aa2f945c688f18f5a36df835b7b5ad9892a274` |
| `sudo_student_ckpts_2026-12-17_v39_wave15_loc08_r65_r67.tar.gz` | `r65–r67` (3) | [Tải](https://drive.google.com/file/d/17kbpU9UGml9Nif_Z5JDWlZ89TnJFC3fR/view) | 213,964,241 | `47e550f59f9b91e3c9ca5a8edcd907e9bcc3634f432ff38e20f87c2e523ebc35` |
| `OFFLOAD_MANIFEST_2026-12-17_v39_wave14_wave15.json` | 12 runs | [Tải](https://drive.google.com/file/d/1s8wuIAbSjQB4Zi7XktonGOxDE8PwU7an/view) | 53,396 | `2b612d2f7e6c4ad74b90b6aff2804c79b128ebf693931b5dfec5d8b51826ed25` |
| `SHA256SUMS_2026-12-17_v39_wave14_wave15.txt` | checksums | [Tải](https://drive.google.com/file/d/1nBbVxzHVqjxSZHcURMtJ1PAW7Emf00Re/view) | 499 | `7108f890b1645fd1f825c74c61076e2534fd39e1c410492b00006f0b8a66d16f` |

Receipt và danh sách file:
[`2026-12-17_wave14_wave15_checkpoint_offload.json`](../results/reports/runs/2026-12-17_wave14_wave15_checkpoint_offload.json).

Khôi phục từ repo root (giải nén gói tương ứng cần dùng):

```bash
tar -xzf sudo_student_ckpts_2026-12-17_v39_wave15_loc08_r65_r67.tar.gz
```

### 5.7 Đợt 7 — 18/12/2026: V3.9 Wave16–Wave17 (Run68–79)

Đã upload trực tiếp vào [archive_checkpoints cũ](https://drive.google.com/drive/folders/1zPLoBKnc2Ds17c_07_uBq3puOiX3-mvu), không tạo thư mục mới.

- 12 best-epoch checkpoint: Loc08 K1200 Run68–70; Loc15 Run71–73; 0.6B Loc08 TwoStage Run74–76; 0.6B Loc08 VocabCE Run77–79.
- 144 file adapter/localization head/tokenizer/config, giữ nguyên relative path repo; chia 4 gói.
- Cả 4 gói, manifest và checksum đã tải ngược từ Drive và khớp SHA-256. Hash từng file nguồn được ghi trong manifest/receipt.
- Đã xoá 60 file nặng local, giải phóng **830.32 MiB (0.811 GiB)**; giữ metadata/config, metrics và predictions. Một bản archive Run74–76 bị trùng trong quá trình thử lại quota đã đưa vào thùng rác; giữ bản đã xác minh.

| File | Drive | Bytes | SHA-256 |
|---|---|---:|---|
| `sudo_student_ckpts_2026-12-18_v39_wave16_loc08k1200_r68_r70.tar.gz` | [Tải](https://drive.google.com/file/d/1kevx5yp04UYPY-Huc93lkHyk6c6IgoWp/view) | 213,953,137 | `110a9d0bada8d6f8a7b36602aa2aaa9fecea4a0dc8360a82c4cf8fb4e735d317` |
| `sudo_student_ckpts_2026-12-18_v39_wave16_loc15_r71_r73.tar.gz` | [Tải](https://drive.google.com/file/d/1-6xkXU3C2FllPDSkbSAyQd3OsvmbRmL0/view) | 213,959,775 | `69020a4196eafe1a21cbb2b50c6f68c039ab8ca976e5f4047ec1805898a5739f` |
| `sudo_student_ckpts_2026-12-18_v39_wave17_06b_loc08_r74_r76.tar.gz` | [Tải](https://drive.google.com/file/d/1-cs7CqKj1aiNsZHJshpVazNvuVnm5TEK/view) | 129,234,951 | `7d84e6b148af9f1f4c34b42a63c7269be4b9b4313271d3c7d3289d24059c621a` |
| `sudo_student_ckpts_2026-12-18_v39_wave17_06b_loc08vocabce_r77_r79.tar.gz` | [Tải](https://drive.google.com/file/d/1yaEFsskoCb-3t7AkJCLId5PI5q0itMsc/view) | 129,234,563 | `6bb6816f4b49954dea1e51ec81e68bce76ce41eb580823243a67318b4d51ae62` |
| `OFFLOAD_MANIFEST_2026-12-18_v39_wave16_wave17.json` | [Tải](https://drive.google.com/file/d/1x4Cp-w7QtIp0Tx5HH9RXx7txB8f4w6so/view) | 69,837 | `5e71410635bddb86a6825b5f0bb53c368bc22e6964ff361ab2f3ae68840661c8` |
| `SHA256SUMS_2026-12-18_v39_wave16_wave17.txt` | [Tải](https://drive.google.com/file/d/1pMxFq1NVqh-4falX2O8ELPJDOe34Ymlx/view) | 532 | `dcac24b9ec0eb3634d44ec4bb0627323515cadf65025aa057eb80a3bf0bf8d26` |

Receipt: [`2026-12-18_wave16_wave17_checkpoint_offload.json`](../results/reports/runs/2026-12-18_wave16_wave17_checkpoint_offload.json).

Khôi phục: tải gói tương ứng, đối chiếu SHA-256 rồi chạy `tar -xzf <ten-goi.tar.gz>` từ repo root. Các file quay lại đúng checkpoint path ban đầu. `curation_manifest.json` mô tả thời điểm download; sau offload dùng receipt này để tìm binaries trên Drive.

### 5.8 Đợt 8 — 18/12/2026: Wave18 (Run80–85)

Upload vào [archive_checkpoints cũ](https://drive.google.com/drive/folders/1zPLoBKnc2Ds17c_07_uBq3puOiX3-mvu), không tạo thư mục mới.

- Qwen3-1.7B Loc08 Vocab CE Run80–82 và Llama-3.2-1B Loc08 Run83–85, đủ ba seed mỗi nhóm; lưu best-epoch adapter, localization head, tokenizer và config theo relative path repo.
- Theo yêu cầu người dùng: chỉ ghi trạng thái upload thành công và Drive ID; **không tải ngược, không kiểm chứng sau upload**. SHA-256 trong receipt là hash tính từ bản local trước upload.
- Đã xoá 24 file nặng local, giải phóng **435.42 MiB**; giữ metrics, predictions, config và metadata. Các checkpoint Run68–79 trở về trước đã offload ở các đợt trên.

| File | Drive | Bytes | SHA-256 local |
|---|---|---:|---|
| `sudo_student_ckpts_2026-12-18_v39_wave18_qwen17b_vocabce_r80_r82.tar.gz` | [Tải](https://drive.google.com/file/d/1CyKPcK5-pyB3BBDBOrOjSALQR4axcl_y/view) | 213,956,361 | `ce5cbd120f6f219d7df62eac38571b70182d1bdaa26aa0bbf7a877a7c7f772bc` |
| `sudo_student_ckpts_2026-12-18_v39_wave18_llama32_1b_loc08_r83_r85.tar.gz` | [Tải](https://drive.google.com/file/d/1BudFNyTxFqt0GgDyxRpU3pFdeT-r56AY/view) | 140,646,120 | `0ce6368f965986aeb84a56d9f7dae30bcb140612ca766a5efd8fbaca3a212acc` |
| `OFFLOAD_MANIFEST_2026-12-18_v39_wave18.json` | [Tải](https://drive.google.com/file/d/1dHmMO7xIjxk0DssHuRf9_Ganbvf7Ojp8/view) | 29,872 | `e68999addb779964028e4eb9ea3ccbbcef85c8d83c3ffaff8f12776bef048214` |
| `SHA256SUMS_2026-12-18_v39_wave18.txt` | [Tải](https://drive.google.com/file/d/1FU-X_KMFET_ofaoJnY66ZX-NSn2ljBbR/view) | 277 | `50eda2576dac24a3963b3a348cd80362d251e5e41f1a9d8444ee421eee59a96f` |

Receipt: [`2026-12-18_wave18_checkpoint_offload.json`](../results/reports/runs/2026-12-18_wave18_checkpoint_offload.json). Khôi phục bằng cách tải gói tương ứng và chạy `tar -xzf <ten-goi.tar.gz>` từ repo root.

### 5.9 Đợt 9 — 23/12/2026: Wave19–20 (Run86–97)

Upload vào [archive_checkpoints cũ](https://drive.google.com/drive/folders/1zPLoBKnc2Ds17c_07_uBq3puOiX3-mvu). Drive báo cả 6 upload thành công.

- Qwen3-1.7B Flat 4-Logit CE Run86–88 và Gold-Only Clean Run89–91. Llama-3.2-1B Vocab CE Run92–94 và Gold-Only Clean Run95–97.
- Đã xoá 42 file nặng local, giải phóng **858.80 MiB**. Giữ metrics, predictions, config và metadata.
- SHA-256 tính từ file local trước upload. Drive ID và trạng thái thành công làm receipt, không tải ngược.

| File | Drive | Bytes local | SHA-256 local |
|---|---|---:|---|
| `sudo_student_ckpts_2026-12-23_v39_wave19_qwen17b_flat4ce_r86_r88.tar.gz` | [Mở](https://drive.google.com/file/d/1HWcK98zSteoUZD6TXoonwVk4_IssMOf4/view) | 213,029,869 | `87015d44425a588f930d8631d7a2859e0921eb52f1ebdcf4faa31c8a78ffc4e7` |
| `sudo_student_ckpts_2026-12-23_v39_wave19_qwen17b_goldonly_r89_r91.tar.gz` | [Mở](https://drive.google.com/file/d/1LwIX6VJbE_hp3TK6PCiTb4mZeYL95Ma2/view) | 207,175,703 | `ee50bbf1c37f9990b2682ab434bf85f546550eebd2bb388993702d67a312c8bc` |
| `sudo_student_ckpts_2026-12-23_v39_wave20_llama32_1b_vocabce_r92_r94.tar.gz` | [Mở](https://drive.google.com/file/d/1gu2NRD2ZYrQHDfKvXElnFvhFeuoKX3NY/view) | 140,196,810 | `e78c7315d6cca899cd8f14381b569b5298fb4b5f9423e48554b288c79b55181f` |
| `sudo_student_ckpts_2026-12-23_v39_wave20_llama32_1b_goldonly_r95_r97.tar.gz` | [Mở](https://drive.google.com/file/d/1cRAoDkqTBI5tRGjgCx-5Wmv5-iG_FlsN/view) | 134,363,483 | `c75d718e879d308ed5d8ee3a060835d05b6bb55ffe9f79f1d68ea2ce5baa81cb` |
| `OFFLOAD_MANIFEST_2026-12-23_v39_wave19_wave20.json` | [Mở](https://drive.google.com/file/d/1rLJ6g1qEH5p3AG5ssHcWr4SrO31wVpdv/view) | 56,742 | `3b4aff4da4b4e4e270134f6f95bf9f199f1d75e2ec47cd5e90dd888105a3da2e` |
| `SHA256SUMS_2026-12-23_v39_wave19_wave20.txt` | [Mở](https://docs.google.com/document/d/1RJSBWaCTDxpsBsuOWZmxkCrjRUbKK_tAZPaVfCbt_5s/edit) | 677 | `128797e800c75869c1b12c5d6a9da1c87a90d29e844ddf1383dfdd64109ae05f` |

Drive chuyển tệp checksum TXT thành Google Docs. Hash từng archive vẫn có trong manifest JSON và receipt local.

Receipt: [`2026-12-23_wave19_wave20_checkpoint_offload.json`](../results/reports/runs/2026-12-23_wave19_wave20_checkpoint_offload.json). Khôi phục bằng cách tải gói tương ứng rồi chạy `tar -xzf <ten-goi.tar.gz>` từ repo root.


### 5.10 Đợt 10 — 23/12/2026: Wave21–22 (Run98–109)

Upload vào [archive_checkpoints cũ](https://drive.google.com/drive/folders/1zPLoBKnc2Ds17c_07_uBq3puOiX3-mvu). Drive báo thành công 4 archive và 1 manifest; receipt dựa trên trạng thái upload và Drive ID.

- Wave21: Llama-3.2-1B Flat 4-Logit CE Run98–100; Qwen3-1.7B Loc08 pw1.0 Run101–103.
- Wave22: Qwen3-1.7B Run104–107 và Llama-3.2-1B Run108–109, seed7.
- Đã xoá 49 file nặng local, giải phóng **891.09 MiB**; giữ metrics, predictions, config và metadata.
- Manifest Wave21 riêng từ lần upload bị ngắt đã được thay thế về mặt hồ sơ bằng manifest gộp này.

| File | Drive | Bytes local | SHA-256 local |
|---|---|---:|---|
| `sudo_student_ckpts_2026-12-23_v39_wave21_llama32_1b_flat4ce_r98_r100.tar.gz` | [Mở](https://drive.google.com/file/d/1Cl1S6QUUjJ0dnusB8Tk6d-c2Bx4--Cvc/view) | 140,643,410 | `1bf7daa6c237f7e96e8395bc392822ebdb709aa70b9432134a744f6995d3a092` |
| `sudo_student_ckpts_2026-12-23_v39_wave21_qwen17b_loc08_pw10_r101_r103.tar.gz` | [Mở](https://drive.google.com/file/d/1Ks3Zi4MdOwhqyw1sllcbFhiFPGaHWNU5/view) | 213,964,050 | `e835f39afdcbffee56db44dbfabe6f2dc0f0045a2e79edab00f4e240df581917` |
| `sudo_student_ckpts_2026-12-23_v39_wave22_qwen17b_seed7_r104_r107.tar.gz` | [Mở](https://drive.google.com/file/d/1OclgLClnukL7rs4UyWQOpd-URJATxOYu/view) | 283,341,424 | `b6a478f6474d22d5da6bad34c4e94ee6b52204f91534010e209c43c2df32a177` |
| `sudo_student_ckpts_2026-12-23_v39_wave22_llama32_1b_seed7_r108_r109.tar.gz` | [Mở](https://drive.google.com/file/d/1cusZsvJvcS8W8GIfZ3TRkG-IMvqw-Orv/view) | 93,759,983 | `fb86e65fcefdea22347222fb1cd609f23f700700d31f25a977d7119a88683671` |
| `OFFLOAD_MANIFEST_2026-12-23_v39_wave21_wave22_r98_r109.json` | [Mở](https://drive.google.com/file/d/1UAtLhDlIR8QaVwJ1DU34TopkwvAFMqsO/view) | 60,565 | `9db979b3895b7fb113519e6894fd9417250f0d9fbe905a51c3f09a69b78da17e` |

Receipt: [`2026-12-23_wave21_wave22_checkpoint_offload.json`](../results/reports/runs/2026-12-23_wave21_wave22_checkpoint_offload.json). Khôi phục bằng `tar -xzf <ten-goi.tar.gz>` từ repo root.


### 5.11 Đợt 11 — 24/12/2026: Wave22–23 (Run110–115)

Upload vào [archive_checkpoints cũ](https://drive.google.com/drive/folders/1zPLoBKnc2Ds17c_07_uBq3puOiX3-mvu). Drive báo thành công 3 archive và 1 manifest; receipt dựa trên trạng thái upload và Drive ID.

- Wave22: Llama-3.2-1B Run110–111 và Qwen3-0.6B Run112–114, seed7.
- Wave23: Qwen3-1.7B Main Run115, seed999.
- Đã xoá 24 file nặng local, giải phóng **367.65 MiB**; giữ metrics, predictions, config và metadata.

| File | Drive | Bytes local | SHA-256 local |
|---|---|---:|---|
| `sudo_student_ckpts_2026-12-24_v39_wave22_llama32_1b_seed7_r110_r111.tar.gz` | [Mở](https://drive.google.com/file/d/1AD-aRjGFGkag8hXgrVtw-vKlw4Jqq2On/view) | 91,820,671 | `e69e62f453e97d7c1c38fbe2daa2a1f93c83448883ce50bc32f55c714195f4be` |
| `sudo_student_ckpts_2026-12-24_v39_wave22_qwen06b_seed7_r112_r114.tar.gz` | [Mở](https://drive.google.com/file/d/1EGaQ78idoQHqfYcYsGArFYhwTMBSVFG3/view) | 128,263,968 | `d74f08d1530db55cc0f721eb5102eb757e0665a1c71caf066511fe8a34e0e704` |
| `sudo_student_ckpts_2026-12-24_v39_wave23_qwen17b_seed999_r115.tar.gz` | [Mở](https://drive.google.com/file/d/1r-OQWLmByOD3uqzQmhX32zXG3awmnOuV/view) | 71,319,561 | `ef0e5fbf2476ae6d17e48001f544f189c9e47ae651d6ff110911b237ade48458` |
| `OFFLOAD_MANIFEST_2026-12-24_v39_wave22_wave23_r110_r115.json` | [Mở](https://drive.google.com/file/d/147qfncc-CS_CbtngAjoe2G8zJcX1b1fY/view) | 30,521 | `94b1b8ceb30a1b9317503972f7c19b4b57d698f7fe51816e6e222fdb5aef151e` |

Receipt: [`2026-12-24_wave22_wave23_checkpoint_offload_r110_r115.json`](../results/reports/runs/2026-12-24_wave22_wave23_checkpoint_offload_r110_r115.json). Khôi phục bằng `tar -xzf <ten-goi.tar.gz>` từ repo root.

### 5.12 Đợt 12 — 24/12/2026: Wave23 (Run116–120)

Đã upload 2 gói và manifest vào [archive_checkpoints](https://drive.google.com/drive/folders/1zPLoBKnc2Ds17c_07_uBq3puOiX3-mvu). Drive trả ID thành công cho cả 3 file.

- Qwen3-1.7B Run116–118 và Llama-3.2-1B Run119–120, seed 999.
- Đã xoá 20 file nặng local, giải phóng **371.97 MiB**. Giữ metrics, predictions, config và metadata.

| File | Drive | Bytes local | SHA-256 local |
|---|---|---:|---|
| `sudo_student_ckpts_2026-12-24_v39_wave23_qwen17b_seed999_r116_r118.tar.gz` | [Mở](https://drive.google.com/file/d/1eUAKfK1QlGfPwdhj3-UPRq-XXUBzGm-i/view) | 212,008,605 | `8ea295861886bb7e7c36d503d8960deafc6f2dbe325ae6f5e5fcb1cc09e2a380` |
| `sudo_student_ckpts_2026-12-24_v39_wave23_llama32_1b_seed999_r119_r120.tar.gz` | [Mở](https://drive.google.com/file/d/1GPEIm5y-ygCPdMhyBt-ZapZK1t_fhpfr/view) | 93,762,038 | `12efdddd2e70cb8774ca7ab992f0c8e55ea796f8c4738f00433226d262382608` |
| `OFFLOAD_MANIFEST_2026-12-24_v39_wave23_r116_r120.json` | [Mở](https://drive.google.com/file/d/1UrPiCuylHsEBvuKUaV0oW8PDrFeNe6EB/view) | 25,569 | `6a26ed75a80f36d6bd0a1d08eab61d3a2f541a4f9769f72fd2e6fd57a3deb52d` |

Receipt: [`2026-12-24_wave23_checkpoint_offload_r116_r120.json`](../results/reports/runs/2026-12-24_wave23_checkpoint_offload_r116_r120.json). Khôi phục bằng `tar -xzf <ten-goi.tar.gz>` từ repo root.

### 5.13 Đợt 13 — 24/12/2026: Wave23 (Run121)

Đã upload 1 gói và manifest vào [archive_checkpoints](https://drive.google.com/drive/folders/1zPLoBKnc2Ds17c_07_uBq3puOiX3-mvu). Drive trả ID thành công cho cả 2 file.

- Llama-3.2-1B Flat 4-Logit CE Run121, seed 999.
- Đã xoá 3 file nặng local, giải phóng **61.45 MiB**. Giữ metrics, predictions, config và metadata.

| File | Drive | Bytes local | SHA-256 local |
|---|---|---:|---|
| `sudo_student_ckpts_2026-12-24_v39_wave23_llama32_1b_flat4ce_seed999_r121.tar.gz` | [Mở](https://drive.google.com/file/d/1ggOerJMzJaxDboRAoPjwCDKqysAiN9a3/view) | 46,881,437 | `96947a63ff793fbabb6edf80ce3ab81a31495582694b28b613d224554b34b7cc` |
| `OFFLOAD_MANIFEST_2026-12-24_v39_wave23_r121.json` | [Mở](https://drive.google.com/file/d/121mSqWqMiwE1MpmPLPZxK7_0HoYKzANC/view) | 4,976 | `9399eecd0c628dda3cdb65206b2466f40345c487ebf5cb1c2e99fc626ffa3d11` |

Receipt: [`2026-12-24_wave23_checkpoint_offload_r121.json`](../results/reports/runs/2026-12-24_wave23_checkpoint_offload_r121.json). Khôi phục bằng `tar -xzf <ten-goi.tar.gz>` từ repo root.

### 5.14 Đợt 14 — 24/12/2026: Wave23 (Run122)

Đã upload 1 gói và manifest vào [archive_checkpoints](https://drive.google.com/drive/folders/1zPLoBKnc2Ds17c_07_uBq3puOiX3-mvu). Drive trả ID thành công cho cả 2 file.

- Llama-3.2-1B Gold-Only Clean Run122, seed 999.
- Đã xoá 2 file nặng local, giải phóng **59.44 MiB**. Giữ metrics, predictions, config và metadata.

| File | Drive | Bytes local | SHA-256 local |
|---|---|---:|---|
| `sudo_student_ckpts_2026-12-24_v39_wave23_llama32_1b_goldonly_seed999_r122.tar.gz` | [Mở](https://drive.google.com/file/d/1AmJREH1C9KYcKc5gN9FZEO3AuaY5hC4b/view) | 44,938,110 | `835069c33c344ba8336adfe46e5b44477b564c59cc4551b95a4fa156cbeacffd` |
| `OFFLOAD_MANIFEST_2026-12-24_v39_wave23_r122.json` | [Mở](https://drive.google.com/file/d/1AxZIEZUTSmCCxD8ZmKaZTCg-g00dEHWA/view) | 4,464 | `4f17f721f15586581ef2b567401d66e66493c86a7940a15ea0894ef1ff8db879` |

Receipt: [`2026-12-24_wave23_checkpoint_offload_r122.json`](../results/reports/runs/2026-12-24_wave23_checkpoint_offload_r122.json). Khôi phục bằng `tar -xzf <ten-goi.tar.gz>` từ repo root.

### 5.15 Đợt 15 — 25/12/2026: Wave23 (Run123–125)

Đã upload gói checkpoint và manifest vào [archive_checkpoints](https://drive.google.com/drive/folders/1zPLoBKnc2Ds17c_07_uBq3puOiX3-mvu). Drive trả ID cho cả hai file.

- Qwen3-0.6B seed 999, Main Loc08 Run123, Vocab CE Run124 và Gold-Only Clean Run125.
- Đã xoá 14 file nặng local, giải phóng **163.07 MiB**. Giữ metrics, predictions, config và metadata.

| File | Drive | Bytes local | SHA-256 local |
|---|---|---:|---|
| `sudo_student_ckpts_2026-12-25_v39_wave23_qwen06b_seed999_r123_r125.tar.gz` | [Mở](https://drive.google.com/file/d/1cQTdcqAGnsfp4fVUt1B8brOfCxgTiG9F/view) | 128,258,945 | `5b40053ab3431a905ebb75fdb0d80471a41e26152cfaa5520463f4f7beae10f0` |
| `OFFLOAD_MANIFEST_2026-12-25_v39_wave23_r123_r125.json` | [Mở](https://drive.google.com/file/d/1el-X6CTkC-ZAJUyWq9PhRNaIpj0tkhWP/view) | 16,833 | `b0514363457a917cff540f1423dc8d7de68f7d0eb2f459a554db42e9002288ad` |

[Biên nhận upload](../results/reports/runs/2026-12-25_wave23_checkpoint_offload_r123_r125.json). Khôi phục bằng `tar -xzf <ten-goi.tar.gz>` từ repo root.

### 5.16 Đợt 16 — 30/12/2026: checkpoint baseline FastText

Đã upload 4 ZIP của SVM và XGBoost (phase 1–2) trong một gói cùng manifest vào [archive_checkpoints](https://drive.google.com/drive/folders/1zPLoBKnc2Ds17c_07_uBq3puOiX3-mvu). Đã xoá 4 ZIP local, giải phóng **33.30 MiB**.

| File | Drive | Bytes local | SHA-256 local |
|---|---|---:|---|
| `sudo_baseline_ckpts_2026-12-30_fasttext_svm_xgboost_phase1_phase2.tar.gz` | [Mở](https://drive.google.com/file/d/1xTkjS2kBKLyPZ-UG7UljPV1KyS7tHd2q/view) | 34,768,599 | `79dd9ac2948471bad2ceff1a4b6ff5f7557267844c587996826a12dc9205c795` |
| `OFFLOAD_MANIFEST_2026-12-30_baseline_fasttext.json` | [Mở](https://drive.google.com/file/d/1VWOHGpSmCxP_h50zbqeBcNczKh5QOUBq/view) | 2,188 | `54e985b5fb8890dbef45f5fcc6ae02410e70d41d7556a95e1242ba4c3854a12a` |

[Biên nhận upload](../results/reports/runs/2026-12-30_baseline_fasttext_checkpoint_offload.json). Chạy `tar -xzf sudo_baseline_ckpts_2026-12-30_fasttext_svm_xgboost_phase1_phase2.tar.gz` từ repo root để khôi phục 4 ZIP vào đường dẫn gốc.

### 5.17 Đợt 17 — 30/12/2026: Wave24 (Run126–130)

Đã upload gói checkpoint và manifest vào [archive_checkpoints](https://drive.google.com/drive/folders/1zPLoBKnc2Ds17c_07_uBq3puOiX3-mvu). Drive trả ID cho cả hai file.

- Qwen3-0.6B Loc08 Flat 4-Logit CE, seed 42/123/2026/7/999, epoch 3.
- Đã xoá 25 file nặng local, giải phóng **273.47 MiB**. Giữ metrics, predictions, config và metadata.

| File | Drive | Bytes local | SHA-256 local |
|---|---|---:|---|
| `sudo_student_ckpts_2026-12-30_v39_wave24_qwen06b_flat4ce_r126_r130.tar.gz` | [Mở](https://drive.google.com/file/d/1d1rYz-KImNYIuvgAnbFNtuMgCVT3NUGw/view) | 215,404,307 | `55ed8872a25645e05302827098cea867ce079a6cbc5a415d761a534731709e3f` |
| `OFFLOAD_MANIFEST_2026-12-30_v39_wave24_r126_r130.json` | [Mở](https://drive.google.com/file/d/17Ver1YGNaWALi2j4HYO9YN6vCqmj9XJG/view) | 28,573 | `eb28a3cb820d8e1e4266e0307605db1a93e650470c0a6720cd246cd198e4ea0a` |

[Biên nhận upload](../results/reports/runs/2026-12-30_wave24_checkpoint_offload_r126_r130.json). Khôi phục bằng `tar -xzf sudo_student_ckpts_2026-12-30_v39_wave24_qwen06b_flat4ce_r126_r130.tar.gz` từ repo root.

Các link Colab tại phần 1 là bản lưu trên Drive tại thời điểm ghi index;
không tự đổi theo notebook local. Recipe Main mới và sáu Wave9 nằm trong
`experiments/training/best_student/`; dùng README hiện tại khi chuẩn bị run mới.
