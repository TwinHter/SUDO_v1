# V3.2 localization — downloads 20 November 2026

All four exact Kaggle scriptVersionIds were verified through authenticated download redirects. Each run is complete (3 epochs); only its best-validation checkpoint adapter, localization head and tokenizer are retained. Optimizer/RNG state and other epoch checkpoints are excluded. Predictions, per-epoch metrics, events, training audit, provenance and span alignment metadata are preserved.

| Run | Seed | ScriptVersionId | Best epoch | Validation macro F1 | Test macro F1 |
|---|---:|---:|---:|---:|---:|
| A (Gold-only) | 42 | 371604995 | 2 | 0.682035 | 0.655043 |
| B (+ localization) | 42 | 371605213 | 3 | 0.669646 | 0.682065 |
| A (Gold-only) | 123 | 371676060 | 3 | 0.676062 | 0.653888 |
| B (+ localization) | 123 | 371675089 | 3 | 0.686060 | 0.675109 |

Shared settings: Qwen3-1.7B, Teacher GPT0611, NF4/FP16 + GradScaler, 2 GPUs, 3 epochs, LR2e-4, warmup3%, effective batch8, 3,320 Gold pairs/epoch, frozen1,660 Teacher IDs. V3.2 does not generate auxiliary evidence; A has lambda_loc0, B has lambda_loc0.1 (rho0.1). Original evaluation/MISSING semantics are unchanged. Test has410 pairs,1,640 aspect predictions and zero invalid labels in each run.

- 371604995: `distillation/results/student/student-qwen3-1.7b-v3.2-rationale-runa-gpt0611-semantic-2026-11-20-seed42-sv371604995`; successful updates 1243/1245; scaler skips 2.
- 371605213: `distillation/results/student/student-qwen3-1.7b-v3.2-rationale-runb-gpt0611-semantic-2026-11-20-seed42-sv371605213`; successful updates 1243/1245; scaler skips 2.
- 371676060: `distillation/results/student/student-qwen3-1.7b-v3.2-rationale-runa-gpt0611-semantic-2026-11-20-seed123-sv371676060`; successful updates 1244/1245; scaler skips 1.
- 371675089: `distillation/results/student/student-qwen3-1.7b-v3.2-rationale-runb-gpt0611-semantic-2026-11-20-seed123-sv371675089`; successful updates 1244/1245; scaler skips 1.

B−A test macro F1: +0.027022 (seed42), +0.021222 (seed123). Validation differences are −0.012389 and +0.009997 respectively. Two seeds do not establish statistical significance; test results should not be used to tune settings.

Every curated folder includes download_provenance.json with source version mapping and SHA256 checksums of retained files.

## V3.3 — runs C and D

Latest output versions were identified from authenticated Kaggle redirects. Run C archive transfer was interrupted; its best adapter and report/audit files were then downloaded individually from version1. Its manifest training key matches the verified latest output. No partial archive is retained.

| Run | Seed | ScriptVersionId | Best epoch | Validation macro F1 | Test macro F1 |
|---|---:|---:|---:|---:|---:|
| C | 42 | 371610759 | 2 | 0.680755 | 0.677775 |
| D | 42 | 371610959 | 3 | 0.682897 | 0.686627 |

C: label generation + separate evidence generation, lambda_e1/lambda_loc0. D: same tasks/settings + localization, lambda_e1/lambda_loc0.1/rho0.1. Both retain3,320 Gold pairs and1,660 selected Teacher pairs per epoch; same source hashes, model revision, selection, seed and planned update budget verified. Both finished3epochs.

- C: `distillation/results/student/student-qwen3-1.7b-v3.3-rationale-runc-gpt0611-semantic-2026-11-20-seed42-sv371610759`; successful optimizer updates 1243/1245, scaler skips 2. Zero invalid test labels;410 test pair records checked.
- D: `distillation/results/student/student-qwen3-1.7b-v3.3-rationale-rund-gpt0611-semantic-2026-11-20-seed42-sv371610959`; successful optimizer updates 1243/1245, scaler skips 2. Zero invalid test labels;410 test pair records checked.

D−C: validation macro F1 +0.002142; test macro F1 +0.008852. This is one matched seed comparison; it does not establish statistical significance.

---

## Cập nhật 23/11/2026 — `V3.1_Ordinal` & `V3.3_Ordinal` (Auxiliary CORAL Ordinal Head)

### 1. `V3.1_Ordinal` (`twinhter/v3-1-ord-23-11`) — **COMPLETE**
- **Artifact**: `distillation/results/student/student-qwen3-1.7b-v3.1-rationale-ordinal-gpt0611-semantic-2026-11-23-seed42` (`checkpoint-best-e2`).
- **Cấu hình**: Qwen3-1.7B NF4/FP16, GPT0611 (`K=1660, λ_e=1.0, λ_loc=0.0, λ_ord=0.25`), seed 42, `1.245/1.245` updates (`0` scaler skips).
- **Val Macro-Class F1**: e1 `0.6360` → **e2 `0.6882` (best)** → e3 `0.6862`.
- **Test (best = e2)**: Macro-Class F1 **`0.6843`** (`+0.65 pts` vs `V3.3 Run C` `0.6778`, `-0.88 pts` vs `V3.1 Rationale k1660` `0.6931`), Macro-Aspect `0.6819`, Micro `0.6792`, Exact Match `35.61%`, Invalid `0`, `443.0s`, peak VRAM `1.67 GB`.
  - Per-aspect Test F1: Appearance `0.6762`, **Aroma `0.7515`**, Palate `0.6291`, Taste `0.6710`.
  - Per-class Test F1: R1 `0.7175`, R2 `0.6910`, **SAME `0.6443`** (`same_gap = 0.0600` — thu hẹp gap `SAME` tốt nhất đợt 23/11).
  - Phân rã lỗi (`389` lỗi): `SAME ↔ R1/R2 = 274 (70.4%)` (`R→S: 150`, `S→R: 124`), `R1 ↔ R2` flip `19 (4.88%)`, `MISSING → Real` FP `49`, `Real → MISSING` FN `47`.
- **Audit ordinal (e1→e2)**: `ordinal_loss`: `0.5775 → 0.3614`, `ordinal_active_acc`: `56.5% → 75.5%`, `ordinal_same_recall`: `55.8% → 59.8%`, `polarity_flip_rate`: `3.79% → 1.17%`.

### 2. `V3.3_Ordinal` (`twinhter/v3-3-ord-23-11`) — **COMPLETE**
- **Artifact**: `distillation/results/student/student-qwen3-1.7b-v3.3-rationale-4ch-ordinal-gpt0611-semantic-2026-11-23-seed42` (`checkpoint-best-e3`).
- **Cấu hình**: Qwen3-1.7B NF4/FP16, GPT0611 (`K=1660, λ_e=1.0`, 4-ch localization `λ_loc=0.1, mass_w=0.25` + CORAL `λ_ord=0.25`), seed 42, `1.245/1.245` updates (`0` scaler skips).
- **Val Macro-Class F1**: e1 `0.6383` → e2 `0.6764` → **e3 `0.6793` (best)**.
- **Test (best = e3)**: Macro-Class F1 **`0.6862`** (`-0.67 pts` vs `V3.3 Run D 4-ch` `0.6929`), Macro-Aspect `0.6836`, Micro `0.6780`, Exact Match `35.85%`, Invalid `0`.
  - Per-aspect Test F1: **Appearance `0.7092`** (`+1.85` vs `V3.3 4-ch`), Aroma `0.7258`, Palate `0.6252` (`-2.64`), Taste `0.6740` (`-1.37`).
  - Per-class Test F1: R1 `0.7227`, R2 `0.7118`, SAME `0.6240` (`same_gap = 0.0932`).
  - Phân rã lỗi (`388` lỗi): `SAME ↔ R1/R2 = 278 (71.65%)` (`R→S: 154`, `S→R: 124`), `R1 ↔ R2` flip **`13 (3.35%)`**, `MISSING → Real` FP `41`, `Real → MISSING` FN `56`.
- **Audit localization & ordinal (e3)**:
  - Localization: `positive_score / background_score = 0.886 / 0.106` (`score_separation = 0.7799`), `recall@10% = 74.3%` (`App 81.0% / Aro 84.1% / Pal 80.8% / Tas 61.7%`).
  - Ordinal: `ordinal_loss = 0.2543`, `active_acc = 86.6%`, `same_recall = 77.9%`, `polarity_flip_rate = 0.54%`, `presence_f1 = 99.3%`, `half_gap = 0.769–0.813`.

### 3. `V3.5` RAG-2 CSLS-Oriented + 4-ch Localization (`nguynnguynhung/v3-5-23-11`) — **COMPLETE**
- **Artifact**: `distillation/results/student/student-qwen3-1.7b-v3.5-rationale-rag2-csls-4ch-gpt0611-semantic-2026-11-23-seed42` (`checkpoint-best-e2`).
- **Cấu hình**: Qwen3-1.7B NF4/FP16, GPT0611 (`K=1660, λ_e=1.0`, 4-ch localization `λ_loc=0.1, mass_w=0.25`), RAG `bge_csls_orientation_aligned_v35` (`BAAI/bge-base-en-v1.5`, `n_fewshot=2`, `csls_k=10`, `orientation_align=True`), seed 42, `1.244/1.245` updates (`1` scaler skip).
- **Val Macro-Class F1**: e1 `0.6141` (`2` inv) → **e2 `0.6624` (best, `0` inv)** → e3 `0.6608` (`0` inv).
- **Test (best = e2)**: Macro-Class F1 **`0.6700`** (`-1.97 pts` vs `V3.4 RAG-2 k1660` `0.6897`, `-2.29 pts` vs `V3.3 4-ch` `0.6929`), Macro-Aspect `0.6664`, Micro `0.6651`, Exact Match `32.93%`, **Invalid `1`** (`4` slots), `561.4s`, peak VRAM `2.51 GB`.
  - Per-aspect Test F1: Appearance `0.6633`, Aroma `0.7078`, Palate `0.6276`, Taste `0.6670`.
  - Per-class Test F1: R1 `0.6843`, R2 `0.7030`, SAME `0.6226` (`same_gap = 0.0710`).
  - Phân rã lỗi (`408` lỗi): `SAME ↔ R1/R2 = 271 (66.4%)`, **`R1 ↔ R2` flip = `36 (8.82%)`** (cao gấp >2× so với `V3.3_Ordinal` `13` và `V9 B2` `17`, riêng Taste `17` flips — dấu hiệu nhiễu định hướng R1/R2 từ few-shot orientation-aligned), `MISSING → Real` FP `56`, `Real → MISSING` FN `45`.
- **Audit localization (e3)**: `positive_score / background_score = 0.888 / 0.105` (`score_separation = 0.7826`), `recall@10% = 74.4%` — head localization học khỏe bình thường, suy giảm đến từ ngữ cảnh RAG CSLS-oriented.

---

## Cập nhật 21–22/11/2026 — V3.3 (seed 123 & 4-channel localization) và V3.4 RAG-2

> Bảng tổng hợp chính: [SUMMARY_EXPERIMENT_RESULTS.md](../SUMMARY_EXPERIMENT_RESULTS.md).

### V3.3 Run D — 4-channel aspect-specific + prior-calibrated + softmax mass (`22/11/2026`, **COMPLETE**)
- **Nguồn**: `nguyentwinhter/v3-3-rund-22-11` | **Artifact**: `student-qwen3-1.7b-v3.3-rationale-rund-gpt0611-semantic-2026-11-22-seed42-4ch` (`checkpoint-best-e2`).
- **Cấu hình**: seed 42, `lambda_loc=0.1`, `localization_head_channels=4`, `localization_calibrate_prior=True`, `localization_mass_weight=0.25`, native FP16, 3 epochs (`8832.3s` ≈ 2h 27p).
- **Val Macro-Class F1**: e1 `0.6613` → **e2 `0.6890` (best)** → e3 `0.6862`.
- **Test (best = e2)**: Macro-Class F1 **`0.6929`** | Macro-Aspect `0.6902` | Micro `0.6872` | Exact Match `37.32%` | Invalid `0`.
  - Per-aspect Test F1: Appearance `0.6907`, Aroma `0.7306`, Palate `0.6516`, Taste `0.6877` (`+2.90 pts` ở Taste so với seed42 1-ch cũ).
- **Audit localization (e3)**:
  - `positive_score / background_score`: `0.889 / 0.103` (`score_separation = 0.7862`, `predicted_token_fraction_at_05 = 14.7%`).
  - `positive_bce = 0.0162`, `background_bce = 0.3342`, `softmax_mass_loss = 0.0211`.
  - `score_separation_by_aspect` / `recall@10%`: App `0.849 / 81.3%`, Aro `0.852 / 84.7%`, Pal `0.778 / 81.7%`, Tas `0.697 / 62.3%`.

### V3.3 seed 123 (1-ch, `21/11/2026`) & V3.4 RAG-2 (`20/11/2026`)
- `V3.3 Run C` (seed 123, `nguynnguynhung/v3-3-runc` v2): Val `0.6769` (e3), Test **`0.6782`** (`exact 0.3341`, App `0.6855`, Aro `0.7393`, Pal `0.6100`, Tas `0.6651`).
- `V3.3 Run D` (seed 123, `nguynnguynhung/v3-3-rund` v2): Val `0.6801` (e3), Test **`0.6882`** (`exact 0.3561`, App `0.7246`, Aro `0.7289`, Pal `0.6074`, Tas `0.6728`).
- `V3.4 RAG-2 k1200/w1` (seed 42, `twinhter/v3-4-rag`): Val `0.6799` (e2), Test **`0.6788`** (`exact 0.3537`, App `0.6638`, Aro `0.7116`, Pal `0.6209`, Tas `0.6921`).
- `V3.4 RAG-2 k1660/w1` (seed 42, `twinhter/v3-4-rag`): Val `0.6804` (e3), Test **`0.6897`** (`exact 0.3634`, App `0.6911`, Aro `0.7085`, Pal `0.6355`, Tas `0.6986`).

### Thiết kế, Hyperparams & Ưu/Nhược điểm (`V3.2`, `V3.3`, `V3.4`)
- **V3.2 / V3.3 (Span Localization)**:
  - *Hyperparams*: Qwen3-1.7B NF4/FP16, LoRA `r=16/α=32`, `lr=2e-4`, `warmup=3%`, eff. batch `8` (`1.245` updates/3 ep), `dim=128`, `λ_loc=0.1`, `ρ=0.1`.
  - *Vấn đề ở bản 1-ch (20–21/11) & cách sửa (22/11)*: Head 1 kênh gộp chung 4 aspect vào cùng 1 mask và thiếu cân bằng prior pos/bg → nâng lên **4 kênh riêng theo aspect + prior-calibrated BCE + within-review softmax mass loss (`0.25`)**, đẩy Test F1 lên **`0.6929`** (Taste `+2.90 pts`).
  - *Lưu ý phương sai seed*: Các re-run `V3.2 Run A` (`sv371874300`: `0.6702` vs `0.6550`) và `V3.2 Run B` (`sv371874073`: `0.6567` vs `0.6751`) cho thấy biến động `~1.5–1.8 pts` giữa các lần chạy.
- **V3.4 RAG-2**:
  - *Cơ chế & hyperparams*: Chính sách `bge_precomputed_top3_task_matched_v1`, chèn `n_fewshot=2` ví dụ train gần nhất vào prompt (cả train và eval), fixed `3.320` Gold pairs/ep, `K∈{1200,1660}`, `w=1.0`.
  - *Ưu / Nhược*: Tăng mạnh `Taste` (`0.6986`) và đạt `0.6897` không cần head phụ; nhược là ngữ cảnh dài hơn nhiều (tăng thời gian train/inference) và phụ thuộc chỉ mục retrieval cố định.

---

## Cập nhật 29/11/2026 — `V3.4` RAG-1 (`n_fewshot=1, lr=1.5e-4, k1660/w1`)
- **Kernel**: `nguynnguynhung/sudo-student-rationale-v3-4-retrieval-few-shot` — **COMPLETE (100%)**, `0` invalid.
- **Artifact**: `distillation/results/student/student-qwen3-1.7b-v3.4-rationale-rag1-gpt0611-lr15e5-k1660-w1-2026-11-29-seed42/` (giữ `checkpoint-best-e3`, metrics, predictions, reports, manifests & logs).
- **Cấu hình**: `N_FEWSHOT=1`, `lr=1.5e-4`, `3ep`, `K=1660`, `w=1.0`, `seed=42`, GPT0611 raw + `sudo-rag-v34-index.json`.
- **Val (`420` pairs)**: `e1=0.6240 → e2=0.6525 →` **`e3=0.6911`** (selected, Exact `0.3738`, `Pal=0.6617`).
- **Test (`410` pairs, `e3`)**: **Macro F1 `0.6771`** (`-1.26 pts` vs `V3.4` 2-shot `0.6897`), Exact `0.3317`, Invalid `0` | `R1=0.6995, R2=0.6958, SAME=0.6360` | `App=0.7074, Aro=0.6809, Pal=0.5981, Tas=0.6885`.
