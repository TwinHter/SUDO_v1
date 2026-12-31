# Wave 3 — 6 Runs Kaggle (`V3.9 Semantic 1-Token`, `Qwen3-1.7B`)

> Bản lịch sử. Run13–18 đã được lưu trong Git. Xem [cách khôi phục](../NOTEBOOK_RECOVERY.md).

> **Đã xuất sẵn 6 file `.ipynb` điền đủ cấu hình (không cần sửa Cell 2) trong thư mục này:**
> `distillation/experiments/training/best_student/wave3_6_runs/`

## Thiết Lập Chung Trên Kaggle (Cả 6 Runs)
- **Accelerator:** `GPU T4 ×2` (`NUM_GPUS = 2`) · **Internet:** `ON`
- **Datasets gắn qua `+ Add Input` (dùng chung cho cả 6 runs, kể cả Runs 15–16 Gold-only):**
  1. `nhphuoc/data-training` *(Gold Train / Val / Test: `3,320 / 420 / 410` cặp)*
  2. `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126` *(Teacher raw GPT0611 `teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl` — không gắn bản `-k5gated`)*
- **Cấu hình cố định:** `Qwen/Qwen3-1.7B`, `3 epochs` (`1,245` updates), `lr = 2e-4`, `bs = 1`, `grad_accum = 4` (`eff_bs = 8`), LoRA `r = 16 / α = 32 / dropout = 0.05`, `ENABLE_K5_GATING = False`, `ENABLE_SOUP = False`, `SELECTION_SEED = 42`, `LDW = 3.0`, `FTW = 0.05`, **`LABEL_ENCODING = "1token_semantic"`** (`' First'`=`5512`, `' Second'`=`10440`, `' Same'`=`25739`, `' Missing'`=`35264`).
- **Cách chạy:** Upload file `.ipynb` → gắn 2 dataset trên → bật `GPU T4 ×2` + `Internet ON` → bấm **Run All**.

---

## Bảng Tổng Quan 6 Runs Wave 3

| # | File Notebook | Slug Kaggle gợi ý | Seed | Cấu hình khác biệt | `OUTPUT_DIR` | Mục đích khoa học |
|---|---|---|---:|---|---|---|
| **Run 13** | `Run13_V39_Sem1Tok_Main_17B_s42.ipynb` | `v39-w3-r13-sem1tok-main-17b-s42` | `42` | `4logit` (Presence BCE + Hard 3-class CE), `Swap=True`, `Sym-TTA=True`, `K=1660`, `EW=0.5` | `/kaggle/working/best_student_w3_r13_sem1tok_main_s42` | **Mốc chính Semantic 1-Token (`s42`):** kiểm chứng mã hóa 1-token ngữ nghĩa `First/Second/Same/Missing` so với `A/B/C/D` (Abl 2B `0.6940`) |
| **Run 14** | `Run14_V39_Sem1Tok_Main_17B_s123.ipynb` | `v39-w3-r14-sem1tok-main-17b-s123` | `123` | Giống Run 13 (`SEED=123`, `SELECTION_SEED=42`) | `/kaggle/working/best_student_w3_r14_sem1tok_main_s123` | **Đa seed #2 cho Main (`s123`):** đo độ ổn định của Semantic 1-Token + Teacher Evidence |
| **Run 15** | `Run15_V39_Sem1Tok_GoldOnly_17B_s42.ipynb` | `v39-w3-r15-sem1tok-goldonly-17b-s42` | `42` | `EVIDENCE_PAIRS=0`, `EVIDENCE_LOSS_WEIGHT=0.0` (Gold-only, `3,320` cặp nhãn thuần) | `/kaggle/working/best_student_w3_r15_sem1tok_goldonly_s42` | **Ablation Teacher Evidence (`s42`):** so trực tiếp với Run 13 để đo đóng góp thực của `K=1,660` Teacher Evidence trên cùng Semantic 1-Token |
| **Run 16** | `Run16_V39_Sem1Tok_GoldOnly_17B_s123.ipynb` | `v39-w3-r16-sem1tok-goldonly-17b-s123` | `123` | Giống Run 15 (`SEED=123`, `EVIDENCE_PAIRS=0`, `EW=0.0`) | `/kaggle/working/best_student_w3_r16_sem1tok_goldonly_s123` | **Đa seed #2 cho Gold-Only (`s123`):** ghép Run 15 để đối chứng 2-seed với cặp Main (Runs 13–14) |
| **Run 17** | `Run17_V39_Sem1Tok_NoTrainSwap_17B_s42.ipynb` | `v39-w3-r17-sem1tok-noswap-17b-s42` | `42` | `ENABLE_TRAIN_SWAP=False`, `ENABLE_SYM_TTA=True` | `/kaggle/working/best_student_w3_r17_sem1tok_noswap_s42` | **Ablation Train Swap (`s42`):** tách riêng đóng góp của Train Swap khi vẫn giữ Sym-TTA lúc Val/Test |
| **Run 18** | `Run18_V39_Sem1Tok_Flat4CE_17B_s42.ipynb` | `v39-w3-r18-sem1tok-flat4ce-17b-s42` | `42` | `DECISION_LOSS_MODE="4logit_flat"` (flat 4-class CE, cùng Sym-TTA logit-avg với Run 13) | `/kaggle/working/best_student_w3_r18_sem1tok_flat4ce_s42` | **Ablation Presence BCE (`s42`):** so flat 4-class CE thuần với `4logit` phân cấp (`Presence BCE + Hard 3-class CE`) của Run 13 |
