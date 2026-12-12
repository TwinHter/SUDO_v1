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

Các link Colab tại phần 1 là bản lưu trên Drive tại thời điểm ghi index;
không tự đổi theo notebook local. Recipe Main mới và sáu Wave9 nằm trong
`experiments/training/best_student/`; dùng README hiện tại khi chuẩn bị run mới.
