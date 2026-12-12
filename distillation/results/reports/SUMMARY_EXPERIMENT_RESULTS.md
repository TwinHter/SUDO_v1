# Tổng hợp kết quả thí nghiệm SUDO (Main Summary) — cập nhật 12/12/2026

> **Cấu trúc 2 tầng**: File này là nguồn tra cứu chính (Leaderboard + Ma trận kiến trúc/hyperparams/ưu-nhược + bảng 1 dòng/run hoàn tất). Phân tích sâu, audit và trạng thái run lỗi/partial nằm trong [runs/](runs/).
> **Quy ước chung**: Student `Qwen/Qwen3-1.7B` (NF4 4-bit QLoRA `r=16, α=32, dropout=0.05`, 2×T4 DDP, eff. batch `8`, `3` epochs, seed `42`, trừ khi ghi khác). Evaluator chuẩn: `Macro-Class F1` trên 3 lớp `R1/R2/SAME` (`410` test pairs; `MISSING/MISSING` excluded, gold/pred mismatch tính FP/FN; Pair Exact tính cả 4 nhãn).

> **Cấu hình chốt cho các run tiếp theo (12/12/2026):** pw0.90/p_w0.5, semantic 1-token First/Second/Same/Missing, Train Swap OFF, Sym-TTA ON. Wave9 chưa chạy: Run35–37 NoFormat s42/123/2026; Main Run38 s2026 và Run40 s42; Run39 thử EW1.0 s2026. Giữ LR2e-4, ưu tiên ablation/seed còn thiếu thay slot giảm LR. Chưa đủ ablation1.7B ba seed ở recipe NoSwap; chưa ưu tiên scaling0.6B. Main Run20/26/34 và Gold-Only Run33/31/32 lịch sử đều Swap ON, không dùng lấp đối chứng NoSwap. EW1.0 chưa được chốt thay EW0.5 của Main.
>
> **Phạm vi NoFormat sau review:** Wave9 bỏ riêng standalone format-token CE nhóm -1; prompt/target/template, constrained4-label decoding và evidence-line CE giữ nguyên. Không dùng ablation này để kết luận model tự sinh format hoặc loại hết mọi supervision cấu trúc. [Review GPT-6.1-sol Max](../../experiments/training/best_student/wave9_6_ablation_runs/README.md#review-độc-lập--12122026) không phát hiện lỗi runtime mới qua kiểm tra tĩnh; đã sửa phạm vi mô tả/metadata, chưa chạy GPU/tests.
>
> **Lịch sử lựa chọn sau Wave6 (11/12/2026):** Đã đủ hai seed `42/123` cho `pw=0.50/0.70/0.90/1.00`. `pw=0.50` dẫn đầu Val F1 ở cả hai seed (mean `0.7006 ± 0.0043`); `pw=0.70` dẫn đầu Val Exact trung bình (`0.4036`); `pw=0.90` có Val F1 ít dao động nhất trong hai seed (`std=0.0010`). Đề xuất pw0.70 trước Wave6 là tạm thời; bảng grid được giữ làm lịch sử. Main pw0.90 đã đủ ba seed sau Wave8; các notebook/config đã chạy không thay đổi và không chọn cấu hình từ Test cao nhất.
>
> **Ý nghĩa trọng số:** với gold Active (`R1/R2/SAME`), phần Presence loss là `-p_w * pw * log P(Active)`; với gold MISSING là `-p_w * log P(MISSING)`. Giữ `p_w` và logits cố định, tăng `pw` tăng tuyến tính mức phạt/gradient khi bỏ sót gold Active; không trực tiếp tăng trọng số lỗi gold MISSING bị đoán Active. Điều này không bảo đảm FN thực tế giảm đơn điệu sau training.

> **Cập nhật Wave 8 (12/12/2026):** Đã thu Run 33/34; Main `20/26/34` và Gold-Only `33/31/32` đủ ba seed `42/123/2026` tại `pw=0.90, p_w=0.5`. Xem bảng mới nhất ở mục 4; các ghi chú thiếu seed trong các wave trước là trạng thái tại thời điểm đó.

---

## 1. Leaderboard — Mốc tốt nhất theo từng họ phiên bản

| Họ | Run tốt nhất | Teacher / Input | Val F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Chi tiết |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **V3** | Rationale (09/10) | Teacher 14B V3 | — | **0.7053** | 0.3463 | — | — | — | — | [2026-10_v1_to_v7_1](runs/2026-10_v1_to_v7_1_details.md) |
| **V6.1** | Rationale (01/11) | ChatGPT | 0.6655 | **0.7022** | 0.3805 | 0.7230 | 0.7224 | 0.6889 | 0.6791 | [2026-11_v3_v6_1](runs/2026-11_v3_v6_1_gpt_details.md) |
| **V6.2** | Rationale Bridge512×0.1, Swap/Soup (24/11) | GPT0611 K5-gated | 0.6830 | **0.6957** | 0.3585 | 0.6910 | 0.7299 | 0.6561 | 0.6953 | [2026-11_v3_v6_1](runs/2026-11_v3_v6_1_gpt_details.md) |
| **V3.1** | Label-First `k900/w1` (08/11) | GPT0611 | 0.6889 | **0.6965** | 0.3415 | 0.7087 | 0.7217 | 0.6711 | 0.6843 | [2026-11_v3_v6_1](runs/2026-11_v3_v6_1_gpt_details.md) |
| **V7.1** | Evidence-First `k1200/w1` (29/10) | Teacher8B P6 | 0.6583 | **0.6936** | 0.3610 | 0.7307 | 0.6983 | 0.6063 | 0.7017 | [2026-10_v1_to_v7_1](runs/2026-10_v1_to_v7_1_details.md) |
| **V3.3** | Run D `4-ch, λ_loc=0.1` (22/11) | GPT0611 | 0.6890 | **0.6929** | 0.3732 | 0.6907 | 0.7306 | 0.6516 | 0.6877 | [2026-11_v3_2_to_v3_4](runs/2026-11_v3_2_to_v3_4_details.md) |
| **V3.9** | Sem1Tok Run 26 `pw=0.90, p_w=0.5`, e2 + Sym-TTA (11/12; seed 123) | GPT0611, No K5 | 0.6928 | **0.7128** | 0.4049 | 0.7166 | 0.7323 | 0.6125 | 0.7412 | [2026-12_v3_9_best_student](runs/2026-12_v3_9_best_student_ablations.md) |
| **V3.7** | Rationale + 4-ch localization + Swap/Soup (24/11) | GPT0611 K5-gated | 0.6955 | **0.6883** | 0.3415 | 0.6868 | 0.7447 | 0.6612 | 0.6638 | [2026-11_v3_7_v3_8](runs/2026-11_v3_7_v3_8_swapsoup.md) |
| **V3.8** | Label-First + Swap/Soup (24/11) | GPT0611 K5-gated | 0.6975 | **0.6895** | 0.3488 | 0.6994 | 0.7240 | 0.6565 | 0.6727 | [2026-11_v3_7_v3_8](runs/2026-11_v3_7_v3_8_swapsoup.md) |
| **V3.4** | RAG-2 `k1660/w1` (20/11) | GPT0611 | 0.6804 | **0.6897** | 0.3634 | 0.6911 | 0.7085 | 0.6355 | 0.6986 | [2026-11_v3_2_to_v3_4](runs/2026-11_v3_2_to_v3_4_details.md) |
| **V2** | Rationale (29/09) *(0.6B LF 5ep: `0.6839`)* | Teacher 8B V2 | 0.6822 | **0.6848** | 0.3561 | 0.7137 | 0.7153 | 0.6124 | 0.6786 | [2026-10_v1_to_v7_1](runs/2026-10_v1_to_v7_1_details.md) |
| **V3.6** | CompactRAG Label-First, FP16 Soup + Sym-TTA (28/11) | GPT0611 | 0.6830 | **0.6842** | 0.3561 | 0.7080 | 0.7183 | 0.6306 | 0.6707 | [2026-11_v3_6_v7_1_clean](runs/2026-11_v3_6_v7_1_clean.md) |
| **V9** | V9.2 B2 Rao–Kupper, 3ep (24/11) | GPT0611 K5-gated | 0.6917 | **0.6921** | 0.3707 | 0.7113 | 0.7338 | 0.6428 | 0.6742 | [2026-11_v8_v9](runs/2026-11_v8_v9_details.md) |
| **V5.0** | Latent kNN + TTA-Geo trên `V8 A1` (24/11) | Track-B ckpt | 0.6859 | **0.6835** | 0.3561 | 0.7113 | 0.7211 | 0.6220 | 0.6681 | [2026-11_v5_latent_knn](runs/2026-11_v5_latent_knn.md) |
| **V3.2** | Run B `+loc λ=0.1` (20/11) | GPT0611 | 0.6696 | **0.6821** | 0.3463 | 0.6789 | 0.7078 | 0.6372 | 0.6869 | [2026-11_v3_2_to_v3_4](runs/2026-11_v3_2_to_v3_4_details.md) |
| **V4** | Rationale + curriculum (17/10) | Teacher8B P6 | 0.6795 | **0.6722** | 0.3463 | — | — | — | — | [2026-10_v1_to_v7_1](runs/2026-10_v1_to_v7_1_details.md) |
| **V8** | V8.2 A1 Null-Sink + Rao–Kupper (24/11) | GPT0611 K5-gated | 0.6689 | **0.6740** | 0.3439 | 0.6338 | 0.7009 | 0.6632 | 0.6847 | [2026-11_v8_v9](runs/2026-11_v8_v9_details.md) |
| **V3.11** | Evidence-Guided LM Readout `gate_init=0.05`, e2.5 + Sym-TTA (tải 02/12) | GPT0611 K5-gated | 0.6851 | **0.6808** | 0.3512 | 0.6777 | 0.7038 | 0.6275 | 0.6946 | [2026-12_v3_11](runs/2026-12_v3_11_evidence_guided.md) |
| **V6.4** | Rationale Bridge1400×0.2 + chunk dropout40%, Soup (02/12) | GPT0611 K5-gated | 0.6888 | **0.6876** | 0.3537 | 0.6916 | 0.7344 | 0.6600 | 0.6678 | [2026-12_v6_4](runs/2026-12_v6_4_bridge_dropout.md) |
| **Mốc cũ** | V0 Baseline (`0.6363`) · WUP (`0.6287`) · V1 Expl (`0.6183`) · T5 (`0.5733`) · BART (`0.5572`) · FastText+SVM (`0.5105`) | — | — | 0.6363 | — | — | — | — | — | [2026-10_v1_to_v7_1](runs/2026-10_v1_to_v7_1_details.md) |

---

## 2. Kiến trúc, Hyperparameters chính, Ưu / Nhược & Vấn đề theo từng họ

| Họ | Cơ chế chính | Hyperparams đặc trưng | Ưu điểm (Pros) | Nhược điểm & Vấn đề (Cons / Problems) |
|---|---|---|---|---|
| **V1** | Explanation distillation (sinh giải thích dài) | `lr=2e-4`, 2–3 ep | Bước thử đầu tiên | Giải thích tự do dài/nhiễu, F1 thấp (`0.6183`); Hard Stage-2 trên partial target bị lệch `SAME` (50.6%) làm sập F1 (`0.4505`). |
| **V2 / V3** | Grounded evidence (`Rationale` 2 task tách / `Label-First` 1 target); V3 siết contract & priority mix | `lr=2e-4`, `label_fraction≈0.70` (~1.423 aux), 3 ep (`0.6B`: 5 ep) | Đơn giản, giữ kỷ lục `0.7053` (14B V3) & `0.6974` (ChatGPT LF); `0.6B` LF đạt `0.6839` | `Rationale` không ép dùng evidence khi dự đoán nhãn; `Label-First` sinh nhãn trước nên không thấy evidence phía sau; số updates tăng theo aux (không tách được compute confound). |
| **V3.0.0 / V3.1 / V3.1.0** | Giữ cố định `3.320` Gold pair records/epoch (`1.245` updates), kiểm soát quota `K` & `evidence_weight` | `lr=2e-4`, `K∈{900,1200,1275,1328,1660,2213}`, `w=1.0` | Khử confound số updates; chứng minh GPT0611 vượt Teacher8B P6 `+2.0–2.9 pts` (14/11); ổn định `0.693–0.697` | Vẫn tốn thêm token compute cho aux; tăng `K` không tăng F1 đơn điệu (`k1328`/`k1660` có lúc giảm so `k900`). |
| **V3.2 / V3.3** | Auxiliary token-level span localization head trên hidden states (`V3.2`: Gold+loc; `V3.3`: Gold+EvGen+loc) | `lr=2e-4`, `warmup=3%`, `λ_loc=0.1`, `ρ=0.1`, `dim=128`; bản 22/11: **4-ch** + prior-calibrated + `mass_w=0.25` | Không tăng latency inference (bỏ head lúc test); 1-ch vượt baseline `+0.9–2.7 pts`; **4-ch đạt `0.6929`**, Taste `+2.90 pts`, `recall@10%=74.9%` | Bản 1-ch cũ gộp chung 4 aspect vào 1 kênh & mất cân bằng pos/bg; dao động theo seed vẫn đáng kể (`V3.2 Run A/B` re-run lệch `~1.5–1.8 pts`). |
| **V3.4 RAG-2** | Rationale + in-context few-shot retrieval (`BGE` precomputed top-3 task-matched, `n_fewshot=2`) | `K∈{1200,1660}`, `w=1.0`, `n_fewshot=2`, eff. batch `8` | Đạt `0.6897` (`k1660`), Taste rất cao (`0.6986`) | Prompt dài hơn đáng kể (tốn VRAM/thời gian train & inference); phụ thuộc chỉ mục retrieval cố định. |
| **V4 / V6.1** | `V4`: curriculum độ khó + contract V4. `V6.1`: thêm **Bridge** (`reviews+Teacher ev → labels` khi train) | `f∈{0.60,0.65,0.70}`, `bridge∈{256,512}`, `task_scale∈{0.1,0.5}` | Bridge `512×0.1` phục hồi & vượt V4 mạnh (`0.6722 → 0.6931` P6, **`0.7022`** ChatGPT) | `V4` curriculum đơn lẻ làm giảm F1; bridge scale `0.5` phản tác dụng; tăng số updates (`1.779→1.971`) chưa có matched Gold-replay control; train lâu (~8.5h). |
| **V7 / V7.1** | Evidence-First (`reviews → evidence → labels` ngay lúc inference) | `V7`: multi-task; `V7.1`: fixed `1.245` updates, `K∈{900,1200}`, `w∈{0.4,1.0}` | `V7.1 k1200/w1` đạt **`0.6936`** (App `0.7307`, Tas `0.7017`), ép nhãn phụ thuộc evidence thật | `V7` cũ quá chậm lúc test (incomplete); inference dài/chậm hơn nhiều vì phải sinh evidence trước nhãn; dễ lỗi dây chuyền nếu evidence sai. |
| **V8 / V8.1** | Classification head (`EvidencePoolHead` / `NullSinkEvidencePoolHead` + verbalizer) với attention pooling guidance từ Teacher spans | LoRA `2e-4`, head `5e-4`, `verb_lr=1e-4`, `dim=128`, `λ=1.0`, `τ=0.3`, `presence_λ=0.25`, `aux_cls=0.25`, FP16 | 1 forward ra đủ 4 nhãn (`47.3s`, `0` parse error); `V8.1` đạt **`0.6727`** (Palate `+2.86`, Taste `+2.11` vs V8), phục hồi hoàn toàn nhánh `classifier_only` (`0.2899 → 0.6698`), tách `null_missing` mạnh (`0.8429`) | Vẫn kém generative ~2 pts; trên `V8.1` nhánh `verbalizer_only` co lại (`0.1930`, `rms=0.22`), `SAME` vẫn yếu (`0.6202`, `72.5%` lỗi `SAME ↔ R1/R2`). |
| **V9 / V9.1** | Privileged-Reader → frozen feature+logit cache → Reviews-only Student (`QueryHead` / `OrdinalQueryHead` CORAL + Cosine + KL KD) | LoRA `2e-4`, head `5e-4`, `dim=128`, `β=1.0`, `T=2.0`, `w_kl=0.5`, (`V9.1`: `ord_λ=0.25`, `aux_cls=0.25`), FP16 | `V9 B2` giữ kỷ lục Track B **`0.6842`** (Palate `0.6539`, test `47.1s`); `V9.1_Ordinal` đẩy Val lên **`0.6886`** (`+1.66`), giữ thứ tự CORAL `R2(-1.75) < SAME(-0.08) < R1(+1.87)` & ECE tốt hơn (`0.0959`) | Pipeline 2 pha nặng (~2.6h tổng trên 2×T4); `V9.1` tụt Test xuống `0.6741` (Palate `0.6026`) do dải `SAME` của CORAL hẹp (`half_gap≈0.72` → `cls_only SAME=0.1414`), vẫn phụ thuộc verbalizer cho `SAME`. |

**Vấn đề xuyên suốt toàn dự án**:
- Lớp **`SAME`** luôn yếu nhất (~`0.61–0.64` F1 vs `0.71–0.73` ở `R1/R2`), và **`palate`** là aspect khó/nhạy nhất (chỉ `181` gold non-MISSING trên test so với `375` ở `taste`).
- Phần lớn run chỉ có **1 seed (`42`)** trên test `410` cặp; chênh lệch `<0.5–1.0 pt` chưa đủ kết luận ý nghĩa thống kê.

---

## 3. Mục lục báo cáo chi tiết (`runs/`)

| File | Phạm vi & nội dung |
|---|---|
| [runs/2026-12_qwen06b_5ep_v3_1_baseline.md](runs/2026-12_qwen06b_5ep_v3_1_baseline.md) | Hai run baseline `Qwen3-0.6B` 5ep `V3.1` (`Rationale K=1,660` & `Label-First K=900`, `w=1.0`, `seed=123`) từ `nhphuoc` |
| [runs/2026-12_v3_9_best_student_ablations.md](runs/2026-12_v3_9_best_student_ablations.md) | Bộ `V3.9 Best Student` & Ablations (`Qwen3-1.7B`, 3ep, No K5, No Soup): **đủ 6/6 runs** — Abl1 (Symmetry), Abl2 (4-Logit Loss: Hard CE `0.6940` vượt Full `0.6923`), Abl3 (1-Token + 4-Logit vượt 1-Token + Vocab CE `+1.69 pts` và nhanh gấp 3.9× Multi-Token) |
| [runs/2026-12_qwen06b_5ep_v6_2_bridge.md](runs/2026-12_qwen06b_5ep_v6_2_bridge.md) | Bốn run `Qwen3-0.6B` 5ep `V6.2` Bridge `512×0.1` + Swap/Soup (đủ 2×2 `lr∈{2e-4,3e-4}` × `seed∈{42,123}`; Soup thắng 4/4 trên Val) |
| [runs/2026-12_qwen06b_5ep_v3_9_antidilution.md](runs/2026-12_qwen06b_5ep_v3_9_antidilution.md) | Ba run `Qwen3-0.6B` 5ep `V3.9` Anti-Dilution + Sym-TTA (`sv379620552` đạt kỷ lục `0.6926` cho `0.6B`, `sv379459252`, `sv379459589`) |
| [runs/2026-12_qwen06b_5ep_v3_7_loc4ch.md](runs/2026-12_qwen06b_5ep_v3_7_loc4ch.md) | Bốn run `Qwen3-0.6B` 5ep `V3.7/V3.3` 4-ch Token Localization thuần (Swap/Soup OFF): `lr∈{2e-4,3e-4}` × `seed∈{42,123}` |
| [runs/2026-12_v6_4_bridge_dropout.md](runs/2026-12_v6_4_bridge_dropout.md) | Bốn run V6.4: Bridge1024 ×0.1/0.2 dropout25% và Bridge1400 ×0.1/0.2 dropout40%; checkpoint tốt nhất và audit |
| [runs/2026-12_v3_11_evidence_guided.md](runs/2026-12_v3_11_evidence_guided.md) | Hai version V3.11 Evidence-Guided LM Readout: gate0/gate0.05, best e2.5, tải đúng scriptVersionId376773910/376780840 |
| [runs/2026-11-29_cleanup_rollback_manifest.md](runs/2026-11-29_cleanup_rollback_manifest.md) | Nhật ký dọn dẹp 29/11 (`5.31 GB`, Nhóm A+B+C+D) & hướng dẫn rollback (Kaggle CLI + script build offline + manifest/audit gốc) |
| [runs/2026-11_v3_9_v3_10_clean.md](runs/2026-11_v3_9_v3_10_clean.md) | Chi tiết & audit đợt 28/11: `V3.9` Label-First Clean (`0.6925`) và `V3.10` Per-Aspect (`0.5725`) |
| [runs/2026-11_v3_6_v7_1_clean.md](runs/2026-11_v3_6_v7_1_clean.md) | Chi tiết & audit đợt 28/11: `V3.6` CompactRAG Label-First (`sv375126917`) và `V7.1` Evidence-First Clean (`sv375127128`) |
| [runs/2026-11_v3_7_v3_8_swapsoup.md](runs/2026-11_v3_7_v3_8_swapsoup.md) | Hai run hoàn tất V3.7/V3.8 trên K5-gated: 4 epochs, validation-selected soup; metadata và audit tải về |
| [runs/2026-11_v5_latent_knn.md](runs/2026-11_v5_latent_knn.md) | Kết quả tải về `V5.0` Latent-Space kNN + TTA-Geo (`sv373164254`, 4 checkpoint Track B; chờ phân tích sâu) |
| [runs/2026-11_v3_2_to_v3_4_details.md](runs/2026-11_v3_2_to_v3_4_details.md) | Chi tiết, hyperparams, ưu/nhược & audit `V3.2`, `V3.3` (1-ch & 4-ch, seed 42/123) và `V3.4 RAG-2` (20–22/11) |
| [runs/2026-11_v8_v9_details.md](runs/2026-11_v8_v9_details.md) | Audit pipeline/head, hyperparams & bug fixes `V8`/`V9` (15/11 & 22/11, gồm trạng thái lỗi `v9-22-11`) |
| [runs/2026-11_v3_v6_1_gpt_details.md](runs/2026-11_v3_v6_1_gpt_details.md) | Tiến độ & đối chiếu Teacher ChatGPT/GPT0611 vs Teacher8B P6 đợt 01–14/11 (`V3`, `V3.0.0`, `V3.1`, `V3.1.0`, `V6.1`) |
| [runs/2026-10_v1_to_v7_1_details.md](runs/2026-10_v1_to_v7_1_details.md) | Toàn bộ 21 run tháng 10 (`V2`/`V3`/`V4`/`V6.1`/`V7.1`, 0.6B & 1.7B), Teacher corpora, baseline/V1 & phân tích điểm yếu |
| [runs/2026-09_history.md](runs/2026-09_history.md) | Snapshot lịch sử các run tháng 09/2026 (legacy V1, Hard Stage-2 failure analysis, V2 đầu tiên) |

---

## 4. Bảng tổng hợp các run hoàn tất (mới nhất → cũ hơn)

### Tải ngày 12/12/2026 — Wave 8 Run 33/34, hoàn tất đối chứng ba seed `pw=0.90, p_w=0.5`

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 33: V3.9 Sem1Tok GoldOnly, `pw=0.90, p_w=0.5`** | `nguyentwinhter/run33-v39-sem1tok-goldonly-pw09-pweight05-17b-s42` | 42 | 3.0 | 0.6969 *(Ex: 0.3810)* | **0.6903** *(orig: 0.6945; SAME: 0.6386)* | 0.3488 | 0.7190 | 0.7595 | 0.5761 | 0.6817 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r33-sem1tok-goldonly-pw09-p05-3ep-lr2e4-semantic-2026-12-12-seed42` |
| **Run 34: V3.9 Sem1Tok Main, `pw=0.90, p_w=0.5`** | `nguyentwinhter/run34-v39-sem1tok-main-pw09-pweight05-17b-s2026` | 2026 | 3.0 | 0.6986 *(Ex: 0.3976)* | **0.6990** *(orig: 0.6957; SAME: 0.6469)* | 0.3634 | 0.7596 | 0.7414 | 0.6127 | 0.6697 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r34-sem1tok-main-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-12-seed2026` |

Đã đủ hai nhóm với cùng seed `42/123/2026`; mean ± sample std (`ddof=1`), checkpoint chọn bằng Val.

| Nhóm | Runs theo seed 42 / 123 / 2026 | Val F1 | Val Exact | Test F1 | Test Exact |
|---|---|---:|---:|---:|---:|
| Main, K1660/EW0.5 | 20 / 26 / 34 | 0.6943 ± 0.0038 | 0.3937 ± 0.0050 | 0.7009 ± 0.0111 | 0.3724 ± 0.0291 |
| Gold-Only, K0/EW0 | 33 / 31 / 32 | 0.6927 ± 0.0045 | 0.3690 ± 0.0133 | 0.6875 ± 0.0049 | 0.3472 ± 0.0075 |

Chênh lệch Main − Gold-Only theo từng seed:

| Seed | Main / Gold-Only runs | Δ Val F1 (điểm %) | Δ Test F1 (điểm %) | Δ Test Exact (điểm %) |
|---:|---|---:|---:|---:|
| 42 | 20 / 33 | -0.55 | +0.05 | +0.00 |
| 123 | 26 / 31 | +0.49 | +3.08 | +5.12 |
| 2026 | 34 / 32 | +0.54 | +0.86 | +2.44 |

Chênh lệch trung bình Main − Gold-Only trên cùng ba seed: Val F1 `+0.16` điểm phần trăm, Test F1 `+1.33` điểm phần trăm, Test Exact `+2.52` điểm phần trăm. Đọc kèm chênh lệch từng seed ở trên; n=3 chưa đủ khẳng định ý nghĩa thống kê. Main thêm evidence targets trên cùng Gold pairs/updates, nhưng có thêm token compute; kết quả đo đóng góp của cấu hình evidence training này, không tách riêng chất lượng nội dung evidence khỏi compute.

Cả hai run COMPLETE, đúng notebook/source hashes đã chuẩn bị; đủ predictions, 0 invalid; chỉ giữ best checkpoint theo Val. Run 26 vẫn là mốc Test một seed cao nhất của V3.9 (`0.7128`).

### Tải ngày 12/12/2026 — Wave 7 `V3.9 Sem1Tok Gold-Only`, `pw=0.90, p_w=0.5` — Run 31/32 (đủ 2/2 runs)

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 31: V3.9 Sem1Tok Gold-Only (`K=0, EW=0`), `pw=0.90, p_w=0.5`** | `nguyentwinhter/run31-v39-sem1tok-goldonly-pw09-pweight05-17b-s123` | 123 | 2.0 | 0.6879 *(Ex: 0.3714)* | **0.6819** *(orig: 0.6740; SAME: 0.6401)* | 0.3537 | 0.6632 | 0.7270 | 0.6075 | 0.7001 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r31-sem1tok-goldonly-pw09-p05-3ep-lr2e4-semantic-2026-12-12-seed123` |
| **Run 32: V3.9 Sem1Tok Gold-Only (`K=0, EW=0`), `pw=0.90, p_w=0.5`** | `nguyentwinhter/run32-v39-sem1tok-goldonly-pw09-pweight05-17b-s202` | 2026 | 2.0 | 0.6933 *(Ex: 0.3548)* | **0.6904** *(orig: 0.6892; SAME: 0.6232)* | 0.3390 | 0.7245 | 0.7158 | 0.5924 | 0.6943 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r32-sem1tok-goldonly-pw09-p05-3ep-lr2e4-semantic-2026-12-12-seed2026` |

Gold-Only cùng `pw=0.90, p_w=0.5`, hai seed `123/2026`: Val F1 **`0.6906 ± 0.0038`**, Val Exact `0.3631 ± 0.0118`, Test F1 **`0.6861 ± 0.0060`**, Test Exact **`0.3463 ± 0.0103`** (mean ± sample std, `ddof=1`, checkpoint chọn bằng Val). Chưa có Gold-Only seed 42 ở cấu hình này; không gộp Run 28 (`pw=0.70`) hoặc bộ Gold-Only cũ (`p_w=1.0`).

Run 31 Gold-Only so với Main Run 26 cùng seed 123, `pw=0.90, p_w=0.5`: Val F1 `0.6879` vs `0.6928` (Main hơn `0.49` điểm phần trăm); Test F1 `0.6819` vs `0.7128` (Main hơn `3.08` điểm phần trăm); Test Exact `0.3537` vs `0.4049` (Main hơn `5.12` điểm phần trăm). Đây là một cặp seed; Main seed 2026 chưa có, nên chưa kết luận lợi ích Teacher ổn định qua seed. Không so mean hai nhóm như đối chứng cùng seed vì Main dùng `42/123`, Gold-Only dùng `123/2026`.

Cả hai run `COMPLETE`, chọn `epoch_2.0` bằng Val; `0` invalid. Run 32 có seed thực tế **2026** theo manifest dù slug kết thúc `s202`; giữ nguyên URL nguồn. Đã lưu metrics, predictions, audit, provenance và duy nhất checkpoint được chọn; checksum adapter/config khớp metadata.

### Tải ngày 11/12/2026 — Wave 6 `Qwen3-1.7B` 3ep `V3.9 Sem1Tok` — Run 29/30 (đã thu đủ 2/2 runs)

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 29: V3.9 Sem1Tok `pw=0.50, p_w=0.5`** | `nguyentwinhter/run29-v39-sem1tok-pw05-pweight05-17b-s123` | 123 | 2.0 | 0.7036 *(Ex: 0.3929)* | **0.6970** *(orig: 0.6884; SAME: 0.6423)* | 0.3585 | 0.6819 | 0.7314 | 0.6374 | 0.7098 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r29-sem1tok-pw05-p05-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed123` |
| **Run 30: V3.9 Sem1Tok `pw=1.00, p_w=0.5`** | `nguyentwinhter/run30-v39-sem1tok-pw10-pweight05-17b-s123` | 123 | 3.0 | 0.6990 *(Ex: 0.3714)* | **0.6980** *(orig: 0.6995; SAME: 0.6476)* | 0.3659 | 0.7360 | 0.7073 | 0.6155 | 0.7039 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r30-sem1tok-pw10-p05-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed123` |

Bốn mức `pw` tại `p_w=0.5`, cùng hai seed `42/123`; mean ± sample std (`ddof=1`), checkpoint chọn bằng Val:

| `pw` | Runs s42 / s123 | Val F1 | Val Exact | Test F1 | Test Exact |
|---:|---|---:|---:|---:|---:|
| 0.50 | Run 23 / 29 | 0.7006 ± 0.0043 | 0.3940 ± 0.0017 | 0.6992 ± 0.0030 | 0.3598 ± 0.0017 |
| 0.70 | Run 21 / 25 | 0.6928 ± 0.0089 | 0.4036 ± 0.0152 | 0.7051 ± 0.0058 | 0.3756 ± 0.0034 |
| 0.90 | Run 20 / 26 | 0.6921 ± 0.0010 | 0.3917 ± 0.0051 | 0.7018 ± 0.0155 | 0.3768 ± 0.0397 |
| 1.00 | Run 27 / 30 | 0.6971 ± 0.0028 | 0.3738 ± 0.0034 | 0.6920 ± 0.0084 | 0.3561 ± 0.0138 |

Sau Wave 6, `pw=0.50` có Val F1 cao nhất trên cả hai seed trong bốn mức đã chạy (`0.6976/0.7036`, mean `0.7006 ± 0.0043`); `pw=0.70` có Val Exact trung bình cao nhất (`0.4036`); `pw=0.90` có độ lệch chuẩn Val F1 thấp nhất (`0.0010`). Chưa có Main seed 2026 trong grid này; thứ hạng Val và Test khác nhau, không chọn lại cấu hình bằng Test. Run 26 vẫn là mốc Test một seed cao nhất (`0.7128`).

### Tải ngày 11/12/2026 — Wave 5 `Qwen3-1.7B` 3ep `V3.9 Sem1Tok` — Run 23–28 (đã thu đủ 6/6 runs)

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 23: V3.9 Sem1Tok `pw=0.50, p_w=0.5`** | `nguynnguynhung/run23-v39-sem1tok-pw05-pweight05-17b-s42` | 42 | 3.0 | 0.6976 *(Ex: 0.3952)* | **0.7013** *(orig: 0.6941; SAME: 0.6534)* | 0.3610 | 0.7373 | 0.7623 | 0.5925 | 0.6879 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r23-sem1tok-pw05-p05-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed42` |
| **Run 24: V3.9 Sem1Tok `pw=0.70, p_w=0.3`** | `nguynnguynhung/run24-v39-sem1tok-pw07-pweight03-17b-s42` | 42 | 3.0 | 0.6866 *(Ex: 0.3810)* | **0.6978** *(orig: 0.7020; SAME: 0.6498)* | 0.3707 | 0.7041 | 0.7515 | 0.5943 | 0.7109 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r24-sem1tok-pw07-p03-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed42` |
| **Run 25: V3.9 Sem1Tok `pw=0.70, p_w=0.5`** | `twinhter/run25-v39-sem1tok-pw07-pweight05-17b-s123` | 123 | 3.0 | 0.6991 *(Ex: 0.4143)* | **0.7092** *(orig: 0.7016; SAME: 0.6578)* | 0.3780 | 0.7435 | 0.7266 | 0.6033 | 0.7211 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r25-sem1tok-pw07-p05-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed123` |
| **Run 26: V3.9 Sem1Tok `pw=0.90, p_w=0.5`** | `twinhter/run26-v39-sem1tok-pw09-pweight05-17b-s123` | 123 | 2.0 | 0.6928 *(Ex: 0.3881)* | **0.7128** *(orig: 0.7010; SAME: 0.6724)* | 0.4049 | 0.7166 | 0.7323 | 0.6125 | 0.7412 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r26-sem1tok-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed123` |
| **Run 27: V3.9 Sem1Tok `pw=1.00, p_w=0.5`** | `nguyentwinhter/run27-v39-sem1tok-pw10-pweight05-17b-s42` | 42 | 2.0 | 0.6951 *(Ex: 0.3762)* | **0.6861** *(orig: 0.6885; SAME: 0.6387)* | 0.3463 | 0.7209 | 0.7612 | 0.5872 | 0.6645 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r27-sem1tok-pw10-p05-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed42` |
| **Run 28: V3.9 Sem1Tok Gold-Only (`K=0, EW=0.0`), `pw=0.70, p_w=0.5`** | `nguyentwinhter/run28-v39-sem1tok-goldonly-pw07-pweight05-17b-s42` | 42 | 3.0 | 0.6979 *(Ex: 0.3905)* | **0.6999** *(orig: 0.7034; SAME: 0.6545)* | 0.3683 | 0.7335 | 0.7310 | 0.6253 | 0.6902 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r28-sem1tok-goldonly-pw07-p05-3ep-lr2e4-semantic-2026-12-11-seed42` |

Run 26 (`seed=123`) đạt Test Macro F1 `0.7128`, cao nhất trong bảng hiện tại; đây là mốc một seed, chưa chứng minh cấu hình tốt hơn ổn định. Run 23 (`0.7013`) chỉ hơn Run 21 (`0.7010`) khoảng `0.03` điểm phần trăm trên seed 42. Chọn checkpoint bằng Val F1 với tie-band `0.001`, rồi Exact/later epoch; Run 23/24 chọn `epoch_3.0` và không kích hoạt tie-break. Run 27 chọn `epoch_2.0`; Run 28 Gold-Only chọn `epoch_3.0` trong tie-band e2/e3, với Exact cao hơn. Gold-Only Run 28 (`0.6999`) chỉ thấp hơn Main Run 21 cùng `pw=0.70, p_w=0.5` (`0.7010`) khoảng `0.11` điểm phần trăm trên seed 42; chưa đủ kết luận lợi ích của Teacher.

Hai seed `42/123` (mean ± sample std, `ddof=1`): `pw=0.70, p_w=0.5` (`Run 21+25`): Test **`0.7051 ± 0.0058`**, Exact `0.3756 ± 0.0034`; `pw=0.90, p_w=0.5` (`Run 20+26`): Test **`0.7018 ± 0.0155`**, Exact `0.3768 ± 0.0397`. Chưa có seed 2026 cho hai cấu hình này; không chọn cấu hình chỉ từ Test tốt nhất.

### Tải ngày 11/12/2026 — Wave 4 `Qwen3-1.7B` 3ep `V3.9 Sem1Tok` Presence-Loss Grid (`pw` × `p_w`) & Swap Multi-Seed — Đủ 4/4 runs

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 21: V3.9 Sem1Tok `pw=0.70, p_w=0.5`** | `nguynnguynhung/run21-v39-sem1tok-pw07-pweight05-17b-s42` | 42 | 3.0 | 0.6865 *(Ex: 0.3929)* | **0.7010** *(orig: 0.6929; SAME: 0.6481)* | **0.3732** | 0.7265 | **0.7545** | 0.5770 | **0.7074** | 0 | `student-qwen3-1.7b-v3.9-beststudent-r21-sem1tok-pw07-p05-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed42` |
| **Run 20: V3.9 Sem1Tok `pw=0.90, p_w=0.5`** | `twinhter/run20-v39-sem1tok-pweight05-17b-s42` | 42 | 3.0 | **0.6914** *(Ex: 0.3952)* | **0.6908** *(orig: 0.6933; SAME: 0.6471)* | 0.3488 | 0.7227 | 0.7228 | 0.6118 | 0.6853 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r20-sem1tok-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed42` |
| **Run 22: V3.9 Sem1Tok No Train Swap (`Swap=OFF, Sym-TTA=ON`)** | `nguynnguynhung/run22-v39-sem1tok-notrainswap-17b-s123` | 123 | 2.0 | 0.6751 *(Ex: 0.3643)* | **0.6826** *(orig: 0.6814; R1-R2: +3.82)* | 0.3659 | 0.7094 | 0.7044 | 0.5965 | 0.6837 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r22-sem1tok-noswap-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed123` |
| **Run 19: V3.9 Sem1Tok `pw=0.70, p_w=1.0`** | `twinhter/run19-v39-sem1tok-pw07-17b-s42` | 42 | 2.0 | **0.6958** *(orig: 0.6654)* | **0.6822** *(orig: 0.6764)* | 0.3488 | 0.7182 | 0.7228 | 0.5985 | 0.6694 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r19-sem1tok-pw07-p10-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed42` |
| **Trung bình 2-Seed `No Train Swap` (`s42` + `s123`)** | `Run 17` + `Run 22` | 2 seeds | 3.0 / 2.0 | 0.6814 ± 0.0089 | 0.6882 ± 0.0079 *(R1-R2: +4.59 pts)* | 0.3586 ± 0.0104 | 0.7179 | 0.7056 | 0.6104 | 0.6889 | 0 | — |

### Tải ngày 11/12/2026 — Wave 3 `Qwen3-1.7B` 3ep `V3.9` (`1token_semantic`: `' First'/' Second'/' Same'/' Missing'`) — Đủ 6/6 runs

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 17: V3.9 Sem1Tok No Train Swap (`Swap=OFF, Sym-TTA=ON`, `K=1,660`)** | `nguynnguynhung/run17-v39-sem1tok-notrainswap-17b-s42` | 42 | 3.0 | 0.6877 | **0.6938** *(orig: 0.6898)* | 0.3512 | 0.7264 | 0.7067 | 0.6242 | 0.6940 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r17-sem1tok-noswap-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed42` |
| **Run 14: V3.9 Sem1Tok Main (`K=1,660, EW=0.5`, `Swap+SymTTA`, `4logit`)** | `nguyentwinhter/run14-v39-sem1tok-main-17b-s123` | 123 | 3.0 | **0.6895** | **0.6926** *(orig: 0.6942)* | **0.3683** | 0.7070 | 0.7236 | 0.6171 | 0.6973 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r14-sem1tok-main-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed123` |
| **Run 16: V3.9 Sem1Tok Gold-Only (`K=0, EW=0.0`)** | `twinhter/run16-v39-sem1tok-goldonly-17b-s123` | 123 | 2.0 | 0.6875 | **0.6896** *(orig: 0.6775)* | 0.3537 | 0.6830 | 0.7299 | 0.6119 | 0.7011 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r16-sem1tok-goldonly-3ep-lr2e4-semantic-2026-12-11-seed123` |
| **Run 18: V3.9 Sem1Tok Flat 4-Class Softmax CE (bỏ Presence BCE & `pw=0.90`)** | `nguynnguynhung/run18-v39-sem1tok-flat4ce-17b-s42` | 42 | 3.0 | 0.6818 | **0.6773** *(orig: 0.6733)* | 0.3268 | 0.7094 | 0.6801 | 0.6642 | 0.6575 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r18-sem1tok-flat4ce-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed42` |
| **Run 15: V3.9 Sem1Tok Gold-Only (`K=0, EW=0.0`)** | `twinhter/run15-v39-sem1tok-goldonly-17b-s42` | 42 | 2.0 | 0.6859 | **0.6735** *(orig: 0.6729)* | 0.3146 | 0.7454 | 0.7302 | 0.5992 | 0.6230 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r15-sem1tok-goldonly-3ep-lr2e4-semantic-2026-12-11-seed42` |
| **Run 13: V3.9 Sem1Tok Main (`K=1,660, EW=0.5`, `Swap+SymTTA`, `4logit`)** | `nguyentwinhter/run13-v39-sem1tok-main-17b-s42` | 42 | 3.0 *(tie-break Ex: 0.3738 vs 0.3357)* | 0.6853 *(e2: 0.6854)* | **0.6859** *(e2: 0.6700; orig: 0.6784)* | **0.3756** | 0.7298 | 0.7123 | 0.6036 | 0.6735 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r13-sem1tok-main-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed42` |
| **Trung bình 2-Seed `Main` (`s42 e3` + `s123 e3`)** | `Run 13` + `Run 14` | 2 seeds | 3.0 | **0.6874 ± 0.0030** | **0.6893 ± 0.0047** *(orig: 0.6863)* | **0.3720 ± 0.0052** | 0.7184 | 0.7180 | 0.6104 | 0.6854 | 0 | — |
| **V3.9 Sem1Tok Gold-Only (`s2026`, Colab T4, `K=0, EW=0.0`)** | `SUDO_V3_9_Sem1Tok_GoldOnly_Colab_s2026.ipynb` | 2026 | 2.0 | 0.6971 *(orig: 0.6678)* | **0.6667** *(orig: 0.6658; SAME: 0.5775)* | 0.3146 | 0.7005 | 0.6879 | 0.5891 | 0.6650 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r23-sem1tok-goldonly-3ep-lr2e4-semantic-2026-12-11-seed2026` |
| **Trung bình 3-Seed `Gold-Only` (`s42` + `s123` + `s2026`)** | `Run 15` + `Run 16` + Colab `s2026` | 3 seeds | 2.0 | **0.6902 ± 0.0061** | **0.6766 ± 0.0118** *(orig: 0.6721 ± 0.0059)* | **0.3276 ± 0.0226** | 0.7096 | 0.7160 | 0.6001 | 0.6630 | 0 | — |

### Tải ngày 10–11/12/2026 — `Qwen3-1.7B` 3ep `V3.1 New` Multi-Seed Baseline đồng nhất 100% (`s42`, `s123`, `s2026`)

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **V3.1 New Rationale (`s42`, Colab T4)** | `SUDO_V3_1_New_Colab_s42.ipynb` | 42 | 3.0 | 0.6760 | **0.6724** *(swp: 0.6437; pair-incons 54.15%)* | 0.3244 | 0.6910 | 0.6841 | 0.6280 | 0.6729 | 0 | `student-qwen3-1.7b-v3.1-new-rationale-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed42` |
| **Run 11: V3.1 New Rationale (`s123`)** | `nguyentwinhter/run11-v31new-rat-17b-s123` + Colab Test | 123 | 3.0 | 0.6757 | **0.6693** *(swp: 0.6588; pair-incons 56.83%)* | 0.3341 | 0.6859 | 0.6980 | 0.5939 | 0.6736 | 0 | `student-qwen3-1.7b-v3.1-new-rationale-3ep-lr2e4-gpt0611-semantic-2026-12-10-seed123` |
| **Run 12: V3.1 New Rationale (`s2026`)** | `nguyentwinhter/run12-v3-1new-rat-s2026` + Colab Test | 2026 | 3.0 | 0.6763 | **0.6616** *(swp: 0.6547; pair-incons 51.71%)* | 0.3220 | 0.6503 | 0.6762 | 0.6307 | 0.6738 | 0 | `student-qwen3-1.7b-v3.1-new-rationale-3ep-lr2e4-gpt0611-semantic-2026-12-10-seed2026` |
| **Tổng hợp 3-Seed `V3.1 New` đồng nhất (`s42` + `s123` + `s2026`)** | Cùng pipeline `K=1,660, w=1.0, 1,245` updates | 3 seeds | 3.0 | **0.6760 ± 0.0003** | **0.6678 ± 0.0056** *(swp: 0.6524 ± 0.0078; pair-incons 54.23% ± 2.56%)* | **0.3268 ± 0.0065** | 0.6758 ± 0.0222 | 0.6861 ± 0.0110 | 0.6176 ± 0.0205 | 0.6735 ± 0.0005 | 0 | `student-qwen3-1.7b-v3.1-new-rationale-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed42` |

### Tải ngày 10/12/2026 — `Qwen3-0.6B` 5ep `V3.1` Baseline (`nhphuoc`, `seed=123`, `GPT0611`, `w=1.0`)

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **V3.1 Rationale (`Qwen3-0.6B`, 5ep, `K=1,660`, `w=1.0`)** | `nhphuoc/v3-1-rat-gpt-0-6b-07-12` | 123 | 5.0 | 0.6696 | **0.6627** | 0.3390 | 0.6500 | 0.7166 | 0.6061 | 0.6622 | 0 | `student-qwen3-0.6b-v3.1-rationale-5ep-k1660-w1p0-gpt0611-semantic-2026-12-10-seed123` |
| **V3.1 Label-First (`Qwen3-0.6B`, 5ep, `K=900`, `w=1.0`)** | `nhphuoc/v3-1-gpt-lf-07-12` | 123 | 4.0 | 0.6647 | **0.6605** | 0.3244 | 0.6675 | 0.7209 | 0.6220 | 0.6341 | 0 | `student-qwen3-0.6b-v3.1-label-first-5ep-k900-w1p0-gpt0611-semantic-2026-12-10-seed123` |

### Tải ngày 10/12/2026 — Wave 2 `Qwen3-1.7B` 3ep `V3.9` Best Student (Format Loss, Loss Ratio & Evidence Quota)

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 7: V3.9 Drop Format (`LDW=3.0, FTW=0.0, EW=0.5`, `6:1`, `K=1,660`)** | `nguynnguynhung/run07-v39-dropformat-17b-s42` | 42 | 3.0 | 0.6850 | **0.6871** *(orig: 0.6774)* | 0.3537 | 0.7127 | 0.7262 | 0.6059 | 0.6827 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r7-nofmt-3ep-lr2e4-gpt0611-semantic-2026-12-10-seed42` |
| **Run 9: V3.9 Ratio `2:1` + No Format (`LDW=2.0, FTW=0.0, EW=1.0`, `K=1,660`)** | `twinhter/run09-v39-ratio21-nofmt-17b-s42` | 42 | 3.0 | 0.6851 | **0.6829** *(orig: 0.6754)* | 0.3659 | 0.7124 | 0.7058 | 0.6023 | 0.6815 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r9-ratio21-nofmt-3ep-lr2e4-gpt0611-semantic-2026-12-10-seed42` |
| **Run 8: V3.9 Equal Loss `1:1` + No Format (`LDW=1.0, FTW=0.0, EW=1.0`, `K=1,660`)** | `nguynnguynhung/run08-v39-equalloss-nofmt-17b-s42` | 42 | 3.0 | **0.6909** | **0.6818** *(orig: 0.6755)* | 0.3537 | 0.7289 | 0.7134 | 0.6067 | 0.6652 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r8-eq11-nofmt-3ep-lr2e4-gpt0611-semantic-2026-12-10-seed42` |
| **Run 10: V3.9 Evidence `K=2,800` High (`LDW=3.0, FTW=0.05, EW=0.5`, `max_gap=1.0`)** | `twinhter/run10-v39-ev2800-17b-s42` | 42 | 2.0 | 0.6774 | **0.6738** *(orig: 0.6668)* | 0.3317 | 0.7201 | 0.7209 | 0.6021 | 0.6441 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r10-ev2800-3ep-lr2e4-gpt0611-semantic-2026-12-10-seed42` |

### Tải ngày 09/12/2026 — `Qwen3-1.7B` 3ep `V3.9` Best Student & Ablation Suite (No K5, No Soup)

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **V3.9 Abl2B Hard 3-class CE (No Ordinal, No SAME Margin) (`Qwen3-1.7B`, 3ep)** | `twinhter/v39-r3-nosame-17b` (`v4 / sv379969846`) | 42 | 3.0 | 0.6883 | **0.6940** *(orig: 0.6930)* | **0.3805** | 0.6913 | 0.7292 | 0.6361 | 0.6997 | 0 | `student-qwen3-1.7b-v3.9-beststudent-abl2b-hardce-3ep-lr2e4-gpt0611-semantic-2026-12-09-seed42-sv379969846` |
| **V3.9 Abl3A Multi-Token (`=R1/=R2/=SAME/=MISSING`) + Vocab CE 151k (`Qwen3-1.7B`, 3ep)** | `nguynnguynhung/v39-r5-multitok-17b` (`v1 / sv379970455`) | 42 | 3.0 | 0.6935 | **0.6926** *(orig: 0.6889)* | 0.3659 | 0.6926 | 0.7432 | 0.6318 | 0.6876 | 0 | `student-qwen3-1.7b-v3.9-beststudent-abl3a-multitoken-vocabce-3ep-lr2e4-gpt0611-semantic-2026-12-09-seed42-sv379970455` |
| **V3.9 BestStudent Full (`Qwen3-1.7B`, 3ep, No K5/No Soup, Swap+Sym-TTA)** | `nguyentwinhter/v3-9-best-student-09-12` (`v3`) | 42 | 3.0 | 0.6957 | **0.6923** *(orig: 0.6702)* | 0.3707 | 0.6797 | 0.7178 | 0.6563 | 0.6992 | 0 | `student-qwen3-1.7b-v3.9-beststudent-full-3ep-lr2e4-gpt0611-semantic-2026-12-09-seed42-v3` |
| **V3.9 Abl2A No SAME Margin `m=0.0` (`Qwen3-1.7B`, 3ep)** | `twinhter/v39-r3-nosame-17b` (`v2 / sv379968640`) | 42 | 3.0 | **0.6988** | **0.6910** *(orig: 0.6840)* | 0.3659 | 0.7017 | 0.7541 | 0.6349 | 0.6676 | 0 | `student-qwen3-1.7b-v3.9-beststudent-abl2a-nosame-3ep-lr2e4-gpt0611-semantic-2026-12-09-seed42-sv379968640` |
| **V3.9 Abl1B No Sym-TTA + No Train Swap (`Qwen3-1.7B`, 3ep)** | `nguyentwinhter/v39-r2-nosym-noswap-17b` (`v1`) | 42 | 3.0 | 0.6767 | **0.6879** | 0.3659 | 0.7184 | 0.7244 | 0.5967 | 0.6852 | 0 | `student-qwen3-1.7b-v3.9-beststudent-abl1b-nosym-noswap-3ep-lr2e4-gpt0611-semantic-2026-12-09-seed42-v1` |
| **V3.9 Abl3B 1-Token (` A/ B/ C/ D`) + Vocab CE 151k (`Qwen3-1.7B`, 3ep)** | `nguynnguynhung/v39-r5-multitok-17b` (`v2 / sv379970976`) | 42 | 2.0 | 0.6828 | **0.6771** *(orig: 0.6561)* | 0.3317 | 0.7154 | 0.7172 | 0.6678 | 0.6292 | 0 | `student-qwen3-1.7b-v3.9-beststudent-abl3b-1token-vocabce-3ep-lr2e4-gpt0611-semantic-2026-12-09-seed42-sv379970976` |

### Tải ngày 08/12/2026 — `Qwen3-0.6B` 5ep `V6.2` Bridge `512×0.10` + Swap/Soup

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **V6.2 Bridge `512×0.1` (`Qwen3-0.6B`, 5ep, `lr=3e-4`, Swap/Soup)** | `nguyentwinhter/v6-2-gpt-0-6b-07-12` (`sv379663214`) | 123 | Soup e4/e4.5/e5 | 0.6787 | **0.6769** | 0.3561 | 0.6622 | 0.7062 | 0.6256 | 0.6922 | 0 | `student-qwen3-0.6b-v6.2-bridge512-s01-5ep-lr3e4-gpt0611-k5gated-2026-12-08-seed123-sv379663214` |
| **V6.2 Bridge `512×0.1` (`Qwen3-0.6B`, 5ep, `lr=2e-4`, Swap/Soup)** | `nguyentwinhter/v6-2-gpt-0-6b-07-12` (`sv379457197`) | 42 | Soup e4/e4.5/e5 | 0.6727 | **0.6744** | 0.3585 | 0.6805 | 0.7079 | 0.6300 | 0.6684 | 0 | `student-qwen3-0.6b-v6.2-bridge512-s01-5ep-lr2e4-gpt0611-k5gated-2026-12-08-seed42-sv379457197` |
| **V6.2 Bridge `512×0.1` (`Qwen3-0.6B`, 5ep, `lr=2e-4`, Swap/Soup)** | `nguyentwinhter/v6-2-gpt-0-6b-07-12` (`sv379638634`) | 123 | Soup e4/e4.5/e5 | 0.6781 | 0.6624 | 0.3390 | 0.6689 | 0.6883 | 0.5949 | 0.6730 | 0 | `student-qwen3-0.6b-v6.2-bridge512-s01-5ep-lr2e4-gpt0611-k5gated-2026-12-08-seed123-sv379638634` |
| **V6.2 Bridge `512×0.1` (`Qwen3-0.6B`, 5ep, `lr=3e-4`, Swap/Soup)** | `nguyentwinhter/v6-2-gpt-0-6b-07-12` (`sv379454405`) | 42 | Soup e4/e4.5/e5 | 0.6643 | 0.6609 | 0.3268 | 0.6970 | 0.6808 | 0.5978 | 0.6495 | 0 | `student-qwen3-0.6b-v6.2-bridge512-s01-5ep-lr3e4-gpt0611-k5gated-2026-12-08-seed42-sv379454405` |

### Tải ngày 08/12/2026 — `Qwen3-0.6B` 5ep `V3.9` Anti-Dilution + Sym-TTA

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **V3.9 Anti-Dilution (`Qwen3-0.6B`, 5ep, `lr=3e-4`, e5.0 + Sym-TTA)** | `nguynnguynhung/v3-9-gpt-0-6b-07-12` (`sv379620552`) | 123 | 5.0 | 0.6885 | **0.6926** | 0.3707 | 0.7096 | 0.7435 | 0.6683 | 0.6602 | 0 | `student-qwen3-0.6b-v3.9-antidilution-5ep-lr3e4-gpt0611-semantic-2026-12-08-seed123-sv379620552` |
| **V3.9 Anti-Dilution (`Qwen3-0.6B`, 5ep, `lr=2e-4`, e4.0 + Sym-TTA)** | `nguynnguynhung/v3-9-gpt-0-6b-07-12` (`sv379459252`) | 42 | 4.0 | 0.6905 | **0.6727** | 0.3537 | 0.6729 | 0.7151 | 0.6177 | 0.6703 | 0 | `student-qwen3-0.6b-v3.9-antidilution-5ep-lr2e4-gpt0611-semantic-2026-12-08-seed42-sv379459252` |
| **V3.9 Anti-Dilution (`Qwen3-0.6B`, 5ep, `lr=3e-4`, Soup + Sym-TTA)** | `nguynnguynhung/v3-9-gpt-0-6b-07-12` (`sv379459589`) | 42 | Soup e4/e4.5/e5 | 0.6863 | 0.6665 | 0.3000 | 0.6594 | 0.7075 | 0.6163 | 0.6686 | 0 | `student-qwen3-0.6b-v3.9-antidilution-5ep-lr3e4-gpt0611-semantic-2026-12-08-seed42-sv379459589` |

### Tải ngày 08/12/2026 — `Qwen3-0.6B` 5ep `V3.7/V3.3` 4-ch Token Localization (Swap/Soup OFF)

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **V3.7/V3.3 4-ch Loc (`Qwen3-0.6B`, 5ep, `lr=2e-4`, Swap/Soup OFF)** | `twinhter/v3-7-gpt-0-6b-07-12` (`sv379457530`) | 42 | 4 | 0.6585 | **0.6542** | 0.3634 | 0.6409 | 0.6879 | 0.6173 | 0.6609 | 0 | `student-qwen3-0.6b-v3.7-loc4ch-5ep-lr2e4-gpt0611-k5gated-2026-12-08-seed42-sv379457530` |
| **V3.7/V3.3 4-ch Loc (`Qwen3-0.6B`, 5ep, `lr=2e-4`, Swap/Soup OFF)** | `twinhter/v3-7-gpt-0-6b-07-12` (`sv379624270`) | 123 | 5 | 0.6431 | **0.6512** | 0.3415 | 0.6414 | 0.7220 | 0.5953 | 0.6429 | 0 | `student-qwen3-0.6b-v3.7-loc4ch-5ep-lr2e4-gpt0611-k5gated-2026-12-08-seed123-sv379624270` |
| **V3.7/V3.3 4-ch Loc (`Qwen3-0.6B`, 5ep, `lr=3e-4`, Swap/Soup OFF)** | `twinhter/v3-7-gpt-0-6b-07-12` (`sv379457951`) | 42 | 4 | 0.6616 | 0.6456 | 0.3341 | 0.6629 | 0.6914 | 0.5480 | 0.6513 | 0 | `student-qwen3-0.6b-v3.7-loc4ch-5ep-lr3e4-gpt0611-k5gated-2026-12-08-seed42-sv379457951` |
| **V3.7/V3.3 4-ch Loc (`Qwen3-0.6B`, 5ep, `lr=3e-4`, Swap/Soup OFF)** | `twinhter/v3-7-gpt-0-6b-07-12` (`sv379623787`) | 123 | 3 | 0.6626 | 0.6410 | 0.3268 | 0.6453 | 0.6886 | 0.5941 | 0.6278 | 0 | `student-qwen3-0.6b-v3.7-loc4ch-5ep-lr3e4-gpt0611-k5gated-2026-12-08-seed123-sv379623787` |

### Tải ngày 02/12/2026 — V6.4 Bridge1400 / dropout40%

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **V6.4 Rationale Bridge1400×0.1 + chunk dropout40%** | `nguyentwinhter/udo-v6-4-rationale-bridge-evidence-dropout` (`sv376930962`) | 42 | 2 | 0.6902 | **0.6712** | 0.3439 | 0.6768 | 0.7335 | 0.6245 | 0.6479 | 0 | `student-qwen3-1.7b-v6.4-bridge1400-s01-drop40-gpt0611-k5gated-sv376930962` |
| **V6.4 Rationale Bridge1400×0.2 + chunk dropout40%** | `nguyentwinhter/udo-v6-4-rationale-bridge-evidence-dropout` (`sv376931081`) | 42 | Soup e3/e3.5/e4 | 0.6888 | **0.6876** | 0.3537 | 0.6916 | 0.7344 | 0.6600 | 0.6678 | 0 | `student-qwen3-1.7b-v6.4-bridge1400-s02-drop40-gpt0611-k5gated-sv376931081` |

### Tải ngày 02/12/2026 — V6.4 Bridge Evidence Dropout
| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **V6.4 Rationale Bridge1024×0.1 + chunk dropout25%** | `nguyentwinhter/udo-v6-4-rationale-bridge-evidence-dropout` (`sv376771378`) | 42 | Soup e3/e3.5/e4 | 0.6946 | **0.6816** | 0.3488 | 0.6849 | 0.7366 | 0.6259 | 0.6690 | 0 | `student-qwen3-1.7b-v6.4-bridge1024-s01-drop25-gpt0611-k5gated-sv376771378` |
| **V6.4 Rationale Bridge1024×0.2 + chunk dropout25%** | `nguyentwinhter/udo-v6-4-rationale-bridge-evidence-dropout` (`sv376772269`) | 42 | 3 | 0.6983 | **0.6772** | 0.3293 | 0.6572 | 0.7224 | 0.6149 | 0.6892 | 0 | `student-qwen3-1.7b-v6.4-bridge1024-s02-drop25-gpt0611-k5gated-sv376772269` |

### Tải ngày 02/12/2026 — V3.11 Evidence-Guided LM Readout
| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **V3.11 Label-First Evidence-Guided (`gate_init=0.05`, e2.5 + Sym-TTA)** | `twinhter/sudo-v3-11-lf-evidence-guided-lm-readout` (`sv376780840`) | 42 | 2.5 | 0.6851 | 0.6808 | 0.3512 | 0.6777 | 0.7038 | 0.6275 | 0.6946 | 0 | `student-qwen3-1.7b-v3.11-evidence-guided-g005-gpt0611-k5gated-sv376780840` |
| **V3.11 Label-First Evidence-Guided (`gate_init=0.0`, e2.5 + Sym-TTA)** | `twinhter/sudo-v3-11-lf-evidence-guided-lm-readout` (`sv376773910`) | 42 | 2.5 | 0.6787 | 0.6733 | 0.3293 | 0.6676 | 0.7308 | 0.6723 | 0.6413 | 0 | `student-qwen3-1.7b-v3.11-evidence-guided-g000-gpt0611-k5gated-sv376773910` |

### Đợt 29/11/2026 — `V3.9` Tuned/Anti-Dilution, `V6.2` Bridge+Loc, `V9.2` Tuned, `V3.4` RAG-1 & `V3.6` 1-shot
| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **V3.8 Label-First Swap/Soup (`EW=0.35, LS=0.0, r=32, lr=1e-4`, 4ep + Soup)** | `nguynnguynhung/label-first-v3-8-29-11` | 42 | Soup e3.0/e3.5/e4.0 | 0.6946 | **0.6886** | 0.3293 | 0.7170 | 0.7356 | 0.6497 | 0.6564 | 0 | `student-qwen3-1.7b-v3.8-label-first-ew0p35-ls0-lora32-gpt0611-k5gated-2026-11-29-seed42` |
| **V3.9 Label-First Clean Pure Decision (`EW=0.0, FTW=0.05, LDW=3.0, lr=1.5e-4`, e2.5 + Sym-TTA)** | `nguynnguynhung/labelfirst-v3-9-clean-antidilution-29-11` | 42 | 2.5 | 0.6914 | **0.6790** | 0.3268 | 0.6953 | 0.7072 | 0.6108 | 0.6824 | 0 | `student-qwen3-1.7b-v3.9-label-first-clean-pure-decision-ew0-ftw0p05-lr15e5-gpt0611-semantic-2026-11-29-seed42` |
| **V3.9 Label-First Clean LoRA32 WideOrdinal (`r=32, lr=1e-4, LDW=3.0, EW=0.5, τ=1.5, m=0.20`, e3.0 + Sym-TTA)** | `nguyentwinhter/labelfirst-v3-9-clean-lora32-wideordi-29-11` | 42 | 3.0 | 0.6891 | **0.6864** | 0.3488 | 0.7089 | 0.7149 | 0.6209 | 0.6840 | 0 | `student-qwen3-1.7b-v3.9-label-first-clean-lora32-wideord-tau1p5-lr1e4-gpt0611-semantic-2026-11-29-seed42` |
| **V6.2 Rationale Bridge1024×0.20 + LoRA32 (`ew=0.35, lr=1e-4, loc=0`, 3ep + Soup)** | `twinhter/sudo-student-rationale-v6-2-29-11` | 42 | Soup e2.0/e2.5/e3.0 | 0.6996 | **0.6906** | 0.3585 | 0.7082 | 0.7197 | 0.6607 | 0.6713 | 0 | `student-qwen3-1.7b-v6.2-rationale-bridge1024-s0p20-ew0p35-lora32-3ep-gpt0611-k5gated-2026-11-29-seed42` |
| **V9.2 B2 Rao–Kupper NonNone (`dim=256, β=1.5, ord=0.15, pres=0.35, r=32`, 3ep)** | `twinhter/student-featuredistill-v9-2-29-11` | 42 | 3 | 0.6808 | **0.6728** | 0.3561 | 0.6934 | 0.6968 | 0.6076 | 0.6727 | 0 | `student-qwen3-1.7b-v9.2-b2-raokupper-nonnone-dim256-b1p5-lora32-3ep-gpt0611-k5gated-2026-11-29-seed42` |
| **V3.9 Label-First Clean (`LDW=4.0, EW=0.35, FTW=0.10, lr=1.5e-4, m=0.15, pw=0.90`, e2.5 + Sym-TTA)** | `nguyentwinhter/sudo-label-first-v3-9-clean-29-11` | 42 | 2.5 | 0.6986 | **0.6796** | 0.3488 | 0.7038 | 0.7127 | 0.6342 | 0.6628 | 0 | `student-qwen3-1.7b-v3.9-label-first-clean-ldw4-ew0p35-ftw0p1-lr15e5-gpt0611-semantic-2026-11-29-seed42` |
| **V3.9 Label-First Clean Anti-Dilution (`LDW=3.0, EW=0.5, m=0.15, pw=0.90`, e2.5 + Sym-TTA)** | `nguyentwinhter/sudo-label-first-v3-9-clean-antidilution` | 42 | 2.5 | 0.6873 | **0.6995** | 0.3780 | 0.7285 | 0.7314 | 0.6838 | 0.6661 | 0 | `student-qwen3-1.7b-v3.9-label-first-clean-antidilution-ldw3-ew0p5-m0p15-gpt0611-semantic-2026-11-29-seed42` |
| **V3.9 Label-First Clean (`lr=1.5e-4, m=0.15, pw=0.92`, Soup + Sym-TTA)** | `nguyentwinhter/notebookea016a1037` | 42 | Soup e2.0/e2.5/e3.0 | 0.6872 | **0.6977** | 0.3634 | 0.7000 | 0.7261 | 0.6452 | 0.7026 | 0 | `student-qwen3-1.7b-v3.9-label-first-clean-lr15e5-m0p15-pw0p92-gpt0611-semantic-2026-11-29-seed42` |
| **V6.2 Rationale Bridge512×0.15 + Loc 0.1 (`LS=0.0`, 4ep + Soup)** | `twinhter/sudo-student-rationale-v6-2-bridge-512-0-1-swa` | 42 | Soup e3.0/e3.5/e4.0 | 0.6913 | **0.6897** | 0.3488 | 0.6980 | 0.7314 | 0.6385 | 0.6817 | 0 | `student-qwen3-1.7b-v6.2-rationale-bridge512-s0p15-loc0p1-ls0-gpt0611-k5gated-2026-11-29-seed42` |
| **V9.2 B2 Rao–Kupper (`3ep, ord=0.15, lr=1.5e-4, head=3e-4`, Soup)** | `twinhter/notebook391bc8dfb2` (`sv375410074`) | 42 | Soup e2.0/e2.5/e3.0 | 0.6681 | **0.6796** | 0.3561 | 0.7189 | 0.7021 | 0.6281 | 0.6597 | 0 | `student-qwen3-1.7b-v9.2-b2-raokupper-3ep-ord0p15-lr15e5-gpt0611-k5gated-2026-11-29-sv375410074` |
| **V3.4 RAG-1 (`n_fewshot=1, lr=1.5e-4, k1660/w1`, 3ep)** | `nguynnguynhung/sudo-student-rationale-v3-4-retrieval-few-shot` | 42 | 3 | 0.6911 | **0.6771** | 0.3317 | 0.7074 | 0.6809 | 0.5981 | 0.6885 | 0 | `student-qwen3-1.7b-v3.4-rationale-rag1-gpt0611-lr15e5-k1660-w1-2026-11-29-seed42` |
| **V3.6 CompactRAG 1-shot (`w160, min_sim=0.60, lr=1.5e-4`, e2.0 + Sym-TTA)** | `nguynnguynhung/sudo-student-compactrag-v3-6` | 42 | 2.0 | 0.6541 | **0.6641** | 0.3073 | 0.6685 | 0.7257 | 0.5860 | 0.6592 | 0 | `student-qwen3-1.7b-v3.6-compactrag-1shot-w160-lr15e5-gpt0611-semantic-2026-11-29-seed42` |

### Đợt 28/11/2026 — `V3.9` Label-First Clean, `V6.3` Self-Bridge, `V3.6` CompactRAG, `V7.1` Evidence-First Clean, `V9.3` SpanCompareBTD & `V3.10` Per-Aspect
| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **V3.9 Label-First Clean (3ep, e2.5 + Sym-TTA)** | `nguyentwinhter/sudo-label-first-v3-9-clean` | 42 | 2.5 | 0.6887 | **0.6925** | 0.3488 | 0.7220 | 0.7111 | 0.6655 | 0.6722 | 0 | `student-qwen3-1.7b-v3.9-label-first-clean-gpt0611-semantic-2026-11-28-seed42` |
| **V6.3 Self-Bridge Two-Stage (3ep, e3.0 + Sym-TTA)** | `nguynnguynhung/sudo-student-self-bridge-v6-3-two-stage` (`sv375130245`) | 42 | 3.0 | 0.6940 | **0.6863** | 0.3561 | 0.7047 | 0.7270 | 0.6210 | 0.6770 | 0 | `student-qwen3-1.7b-v6.3-selfbridge-twostage-gpt0611-semantic-2026-11-28-seed42-sv375130245` |
| **V3.6 CompactRAG Label-First (3ep + FP16 Soup)** | `twinhter/sudo-student-compactrag-v3-6-label-first-exact` (`sv375126917`) | 42 | Soup e2.0/e2.5/e3.0 | 0.6830 | **0.6842** | 0.3561 | 0.7080 | 0.7183 | 0.6306 | 0.6707 | 0 | `student-qwen3-1.7b-v3.6-compactrag-lf-gpt0611-semantic-2026-11-28-seed42-sv375126917` |
| **V7.1 Evidence-First Clean (3ep, e2.0)** | `twinhter/sudo-student-evidence-first-v7-1-clean` (`sv375127128`) | 42 | 2.0 | 0.6550 | **0.6478** | 0.3293 | 0.6761 | 0.7109 | 0.5229 | 0.6429 | 0 | `student-qwen3-1.7b-v7.1-evidence-first-clean-gpt0611-semantic-2026-11-28-seed42-sv375127128` |
| **V9.3 SpanCompareBTD (Reader B2 + Student, e2.0)** | `nguynnguynhung/sudo-student-v9-3-spancomparebtd` | 42 | 2.0 | 0.6562 | **0.6324** | 0.3195 | 0.6841 | 0.6918 | 0.4912 | 0.6199 | 0 | `student-qwen3-1.7b-v9.3-spancompare-btd-gpt0611-semantic-2026-11-28-seed42` |
| **V3.10 Per-Aspect (2ep, e1.5 + Sym-TTA)** | `nguyentwinhter/sudo-student-v3-10-independent-per-aspect-labels` | 42 | 1.5 | 0.5777 | **0.5725** | 0.2366 | 0.6514 | 0.4861 | 0.5112 | 0.5824 | 0 | `student-qwen3-1.7b-v3.10-peraspect-gpt0611-semantic-2026-11-28-seed42` |

### Đợt 24/11/2026 — V8.2 Pooling & V6.2 Bridge (K5-gated, Swap/Soup)
| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **V8.2 A1 Null-Sink + Rao–Kupper (3ep)** | `nguynnguynhung/sudo-student-evidencepooling-v8-2` (`sv373178271`) | 42 | 3 | 0.6689 | **0.6740** | 0.3439 | 0.6338 | 0.7009 | 0.6632 | 0.6847 | 0 | `student-qwen3-1.7b-v8.2-a1-nullsink-raokupper-gpt0611-k5gated-2026-11-24-sv373178271` |
| **V6.2 Rationale Bridge512×0.1 (4ep)** | `nguynnguynhung/sudo-student-rationale-v6-2-bridge-512-0-1` (`sv373179258`) | 42 | 3 | 0.6830 | **0.6957** | 0.3585 | 0.6910 | 0.7299 | 0.6561 | 0.6953 | 0 | `student-qwen3-1.7b-v6.2-rationale-bridge512-s0p1-gpt0611-k5gated-2026-11-24-sv373179258` |

### Đợt 24/11/2026 — V9.2 B2 Rao–Kupper (chuẩn & 4ep ord0.5)
| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **V9.2 B2 (3ep, ord=0.25)** | `twinhter/normal-sudo-student-featuredistill-v9-2` (`sv373174416`) | 42 | 3 | 0.6917 | **0.6921** | 0.3707 | 0.7113 | 0.7338 | 0.6428 | 0.6742 | 0 | `student-qwen3-1.7b-v9.2-b2-raokupper-3ep-ord0p25-gpt0611-k5gated-2026-11-24-sv373174416` |
| **V9.2 B2 (4ep, ord=0.5)** | `twinhter/sudo-student-featuredistill-v9-2` (`sv373173744`) | 42 | 4 | 0.6750 | **0.6867** | 0.3732 | 0.7040 | 0.7158 | 0.6267 | 0.6813 | 0 | `student-qwen3-1.7b-v9.2-b2-raokupper-4ep-ord0p5-gpt0611-k5gated-2026-11-24-sv373173744` |

### Đợt 24/11/2026 — V3.7 Rationale & V3.8 Label-First (K5-gated, Swap, LoRA Soup)
| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **V3.7 Rationale + 4-ch localization (4ep + Soup)** | `nguyentwinhter/sudo-student-rationale-v3-7-run-e2` (`sv373170267`) | 42 | Soup e3.0/e3.5/e4.0 | 0.6955 | **0.6883** | 0.3415 | 0.6868 | 0.7447 | 0.6612 | 0.6638 | 0 | `student-qwen3-1.7b-v3.7-rationale-gpt0611-k5gated-semantic-2026-11-24-seed42-sv373170267` |
| **V3.8 Label-First (4ep + Soup)** | `nguyentwinhter/sudo-student-label-first-v3-8` (`sv373181043`) | 42 | Soup e3.0/e3.5/e4.0 | 0.6975 | **0.6895** | 0.3488 | 0.6994 | 0.7240 | 0.6565 | 0.6727 | 0 | `student-qwen3-1.7b-v3.8-label-first-gpt0611-k5gated-semantic-2026-11-24-seed42-sv373181043` |

### Đợt 24/11/2026 — `V5.0` Latent-Space kNN + TTA-Geo (Inference-only trên 4 checkpoint Track B)
| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **V5.0 Latent kNN (`v8_a1`, TTA+kNN)** | `nguyentwinhter/sudo-rag-v5-0` (`sv373164254`) | 42 | — | 0.6859 | **0.6835** | 0.3561 | 0.7113 | 0.7211 | 0.6220 | 0.6681 | 0 | `rag-v5.0-latent-knn-2026-11-24-sv373164254` |
| **V5.0 Latent kNN (`v9_b2`, TTA+kNN)** | `nguyentwinhter/sudo-rag-v5-0` (`sv373164254`) | 42 | — | 0.6910 | **0.6826** | 0.3537 | 0.6870 | 0.7101 | 0.6168 | 0.6893 | 0 | `rag-v5.0-latent-knn-2026-11-24-sv373164254` |
| **V5.0 Latent kNN (`v91_ord`, TTA+kNN)** | `nguyentwinhter/sudo-rag-v5-0` (`sv373164254`) | 42 | — | 0.6930 | **0.6772** | 0.3488 | 0.6959 | 0.7159 | 0.6135 | 0.6670 | 0 | `rag-v5.0-latent-knn-2026-11-24-sv373164254` |
| **V5.0 Latent kNN (`v81_a1`, TTA+kNN)** | `nguyentwinhter/sudo-rag-v5-0` (`sv373164254`) | 42 | — | 0.6732 | **0.6766** | 0.3610 | 0.6678 | 0.7030 | 0.6101 | 0.6960 | 0 | `rag-v5.0-latent-knn-2026-11-24-sv373164254` |

### Đợt 23/11/2026 — CORAL Ordinal (`V3.1`, `V3.3`, `V9.1`), Null-Sink (`V8.1`), `V3.5` RAG+Loc & `V9 B1` Control
| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **V3.3_Ordinal (4-ch + CORAL `λ_ord=0.25`)** | `twinhter/v3-3-ord-23-11` | 42 | 3 | 0.6793 | **0.6862** | 0.3585 | 0.7092 | 0.7258 | 0.6252 | 0.6740 | 0 | `student-qwen3-1.7b-v3.3-rationale-4ch-ordinal-gpt0611-semantic-2026-11-23-seed42` |
| **V3.1_Ordinal (Rationale + CORAL `λ_ord=0.25`)** | `twinhter/v3-1-ord-23-11` | 42 | 2 | **0.6882** | **0.6843** | 0.3561 | 0.6762 | 0.7515 | 0.6291 | 0.6710 | 0 | `student-qwen3-1.7b-v3.1-rationale-ordinal-gpt0611-semantic-2026-11-23-seed42` |
| **V9 B1 (no-ev Reader KD, FP16 control)** | `nguynnguynhung/v9-23-11` | 42 | 3 | 0.6638 | **0.6745** | 0.3585 | 0.6991 | 0.7209 | 0.6068 | 0.6608 | 0 | `student-qwen3-1.7b-v9-b1-gpt0611-semantic-2026-11-23-seed42` |
| **V9.1_Ordinal B2 (CORAL + KD, FP16)** | `nguyentwinhter/v9-1-23-11` | 42 | 3 | **0.6886** | **0.6741** | 0.3463 | 0.6971 | 0.6973 | 0.6026 | 0.6732 | 0 | `student-qwen3-1.7b-v9.1-ordinal-b2-gpt0611-semantic-2026-11-23-seed42` |
| **V8.1 A1 (Null-Sink + Presence, FP16)** | `nguyentwinhter/v8-1-23-11` | 42 | 3 | 0.6574 | **0.6727** | 0.3537 | 0.6732 | 0.6845 | 0.6254 | 0.6844 | 0 | `student-qwen3-1.7b-v8.1-a1-gpt0611-semantic-2026-11-23-seed42` |
| **V3.5 (RAG-2 CSLS-oriented + 4-ch loc)** | `nguynnguynhung/v3-5-23-11` | 42 | 2 | 0.6624 | **0.6700** | 0.3293 | 0.6633 | 0.7078 | 0.6276 | 0.6670 | 1 | `student-qwen3-1.7b-v3.5-rationale-rag2-csls-4ch-gpt0611-semantic-2026-11-23-seed42` |

### Đợt 22/11/2026 — Nâng cấp kiến trúc & FP16
| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **V3.3 Run D (4-ch, `λ_loc=0.1`)** | `nguyentwinhter/v3-3-rund-22-11` | 42 | 2 | **0.6890** | **0.6929** | 0.3732 | 0.6907 | 0.7306 | 0.6516 | 0.6877 | 0 | `student-qwen3-1.7b-v3.3-rationale-rund-gpt0611-semantic-2026-11-22-seed42-4ch` |
| **V9 B2 (GPT-ev Reader KD, FP16)** | `nguyentwinhter/v9-22-11` (`sv372602603`) | 42 | 3 | **0.6720** | **0.6842** | 0.3463 | 0.6853 | 0.7149 | 0.6539 | 0.6750 | 0 | `student-qwen3-1.7b-v9-b2-gpt0611-semantic-2026-11-22-seed42-sv372602603` |
| **V8 A1 (GPT guide, FP16)** | `twinhter/v8-22-11` | 42 | 3 | **0.6770** | **0.6719** | 0.3439 | 0.7007 | 0.7077 | 0.5968 | 0.6633 | 0 | `student-qwen3-1.7b-v8-a1-gpt0611-semantic-2026-11-22-seed42` |

### Đợt 20–21/11/2026 — Localization (`V3.2`, `V3.3`) & RAG (`V3.4`) trên Teacher GPT0611
| Run / Phiên bản | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| V3.2 Run A (Gold-only) | 42 | 2 | 0.6820 | 0.6550 | 0.3293 | 0.6647 | 0.7082 | 0.6213 | 0.6243 | 0 | `student-qwen3-1.7b-v3.2-rationale-runa-gpt0611-semantic-2026-11-20-seed42-sv371604995` |
| V3.2 Run A (Gold-only, re-run) | 42 | 3 | 0.6914 | 0.6702 | 0.3317 | 0.6987 | 0.6923 | 0.6019 | 0.6644 | 0 | `student-qwen3-1.7b-v3.2-rationale-runa-gpt0611-semantic-2026-11-20-seed42-sv371874300` |
| V3.2 Run A (Gold-only) | 123 | 3 | 0.6761 | 0.6539 | 0.3341 | 0.6730 | 0.7115 | 0.5653 | 0.6449 | 0 | `student-qwen3-1.7b-v3.2-rationale-runa-gpt0611-semantic-2026-11-20-seed123-sv371676060` |
| V3.2 Run B (+loc `λ=0.1`) | 42 | 3 | 0.6696 | **0.6821** | 0.3463 | 0.6789 | 0.7078 | 0.6372 | 0.6869 | 0 | `student-qwen3-1.7b-v3.2-rationale-runb-gpt0611-semantic-2026-11-20-seed42-sv371605213` |
| V3.2 Run B (+loc `λ=0.1`) | 123 | 3 | 0.6861 | 0.6751 | 0.3585 | 0.6652 | 0.7267 | 0.6115 | 0.6759 | 0 | `student-qwen3-1.7b-v3.2-rationale-runb-gpt0611-semantic-2026-11-20-seed123-sv371675089` |
| V3.2 Run B (+loc `λ=0.1`, re-run) | 123 | 3 | 0.6720 | 0.6567 | 0.3463 | 0.6926 | 0.6818 | 0.5841 | 0.6457 | 0 | `student-qwen3-1.7b-v3.2-rationale-runb-gpt0611-semantic-2026-11-20-seed123-sv371874073` |
| V3.3 Run C (EvGen, `λ_loc=0`) | 42 | 2 | 0.6808 | 0.6778 | 0.3268 | 0.6646 | 0.7431 | 0.6666 | 0.6478 | 0 | `student-qwen3-1.7b-v3.3-rationale-runc-gpt0611-semantic-2026-11-20-seed42-sv371610759` |
| V3.3 Run C (EvGen, `λ_loc=0`) | 123 | 3 | 0.6769 | 0.6782 | 0.3341 | 0.6855 | 0.7393 | 0.6100 | 0.6651 | 0 | `student-qwen3-1.7b-v3.3-rationale-runc-gpt0611-semantic-2026-11-21-seed123-v2` |
| V3.3 Run D (EvGen + loc 1-ch) | 42 | 3 | 0.6829 | 0.6866 | 0.3341 | 0.7055 | 0.7348 | 0.6499 | 0.6587 | 0 | `student-qwen3-1.7b-v3.3-rationale-rund-gpt0611-semantic-2026-11-20-seed42-sv371610959` |
| V3.3 Run D (EvGen + loc 1-ch) | 123 | 3 | 0.6801 | **0.6882** | 0.3561 | 0.7246 | 0.7289 | 0.6074 | 0.6728 | 0 | `student-qwen3-1.7b-v3.3-rationale-rund-gpt0611-semantic-2026-11-21-seed123-v2` |
| V3.4 RAG-2 (k1200, w1) | 42 | 2 | 0.6799 | 0.6788 | 0.3537 | 0.6638 | 0.7116 | 0.6209 | 0.6921 | 0 | `student-qwen3-1.7b-v3.4-rationale-rag2-gpt0611-semantic-2026-11-20-complete-k1200-w1-seed42-sv371873480` |
| V3.4 RAG-2 (k1660, w1) | 42 | 3 | 0.6804 | **0.6897** | 0.3634 | 0.6911 | 0.7085 | 0.6355 | 0.6986 | 0 | `student-qwen3-1.7b-v3.4-rationale-rag2-gpt0611-semantic-2026-11-20-complete-k1660-w1-seed42-sv371870728` |

### Đợt 15/11/2026 — Evidence Classifier (`V8`, `V9`) trước khi fix FP16/verbalizer
| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| V8 A0 (no guide) | `nguyentwinhter/v8-15-11` | 42 | 2 | 0.6492 | 0.6415 | 0.3049 | 0.6707 | 0.6645 | 0.6152 | 0.6145 | 0 | `student-qwen3-1.7b-v8-a0-gpt0611-semantic-2026-11-15-sv369605900` |
| V8 A1 (GPT guide) | `nguyentwinhter/v8-15-11` | 42 | 3 | 0.6509 | 0.6506 | 0.3390 | 0.6316 | 0.7205 | 0.6075 | 0.6369 | 0 | `student-qwen3-1.7b-v8-a1-gpt0611-semantic-2026-11-15-sv369610164` |
| V9 B0 (Gold-only) | `twinhter/v9-15-11` | 42 | 3 | 0.6637 | 0.6523 | 0.3122 | 0.6911 | 0.6660 | 0.6062 | 0.6371 | 0 | `student-qwen3-1.7b-v9-b0-gpt0611-semantic-2026-11-15-sv369604342` |
| V9 B1 (no-ev Reader KD) | `twinhter/v9-15-11` | 42 | 3 | 0.6757 | **0.6733** | 0.3415 | 0.6570 | 0.7112 | 0.6395 | 0.6734 | 0 | `student-qwen3-1.7b-v9-b1-gpt0611-semantic-2026-11-15-sv369614123` |

### Đợt 01–14/11/2026 — `V3`, `V3.0.0`, `V3.1`, `V3.1.0`, `V6.1`
| Ngày | Phiên bản / Cấu hình | Teacher | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 01/11 | V3 Label-First | ChatGPT | 0.6682 | **0.6974** | 0.3732 | 0.7210 | 0.7530 | 0.6219 | 0.6836 | 0 | `student-qwen3-1.7b-v3-label-first-teacher-chatgpt-evidence-semantic-2026-11-01-complete` |
| 01/11 | V3.1 Label-First (k900, w1) | ChatGPT | 0.6816 | 0.6778 | 0.3561 | 0.6896 | 0.7043 | 0.6376 | 0.6710 | 0 | `student-qwen3-1.7b-v3.1-label-first-teacher-chatgpt-evidence-semantic-2026-11-01-complete-k900-w1` |
| 01/11 | V3.1 Rationale (k900, w1) | ChatGPT | 0.6953 | 0.6930 | 0.3634 | 0.6956 | 0.7022 | 0.6804 | 0.6909 | 0 | `student-qwen3-1.7b-v3.1-rationale-teacher-chatgpt-evidence-semantic-2026-11-01-complete-k900-w1` |
| 01/11 | V6.1 Rationale | ChatGPT | 0.6655 | **0.7022** | 0.3805 | 0.7230 | 0.7224 | 0.6889 | 0.6791 | 0 | `student-qwen3-1.7b-v6.1-rationale-teacher-chatgpt-evidence-semantic-2026-11-01-complete` |
| 02/11 | V3 Rationale | ChatGPT | 0.6796 | 0.6803 | 0.3463 | 0.7139 | 0.6946 | 0.6229 | 0.6742 | 0 | `student-qwen3-1.7b-v3-rationale-teacher-chatgpt-evidence-semantic-2026-11-02-complete` |
| 03/11 | V3 Label-First (f60, l8, a1) | ChatGPT | 0.6796 | 0.6843 | 0.3390 | 0.6919 | 0.7238 | 0.6149 | 0.6834 | 0 | `student-qwen3-1.7b-v3-label-first-teacher-chatgpt-evidence-semantic-2026-11-03-complete-f60-l8-a1` |
| 03/11 | V3.1 Rationale (k1660, w1) | ChatGPT | 0.6833 | 0.6846 | 0.3317 | 0.6938 | 0.7128 | 0.6450 | 0.6781 | 0 | `student-qwen3-1.7b-v3.1-rationale-teacher-chatgpt-evidence-semantic-2026-11-03-complete-k1660-w1` |
| 03/11 | V6.1 Rationale (f60, bridge512×0.1) | ChatGPT | 0.6689 | **0.6978** | 0.3366 | 0.7011 | 0.7301 | 0.6324 | 0.7070 | 0 | `student-qwen3-1.7b-v6.1-rationale-teacher-chatgpt-evidence-semantic-2026-11-03-complete-f60-bridge512-s0p1` |
| 07/11 | V3.1 Rationale (k900, w1) | GPT0611 | 0.6941 | 0.6827 | 0.3317 | 0.6891 | 0.7141 | 0.6402 | 0.6764 | 0 | `student-qwen3-1.7b-v3.1-rationale-teacher-gpt0611-evidence-semantic-2026-11-07-complete-k900-w1` |
| 08/11 | V3.1 Label-First (k900, w1) | GPT0611 | 0.6889 | **0.6965** | 0.3415 | 0.7087 | 0.7217 | 0.6711 | 0.6843 | 0 | `student-qwen3-1.7b-v3.1-label-first-teacher-gpt0611-evidence-semantic-2026-11-08-complete-k900-w1` |
| 08/11 | V3.1 Rationale (k1660, w1) | GPT0611 | **0.6975** | 0.6931 | 0.3610 | 0.6858 | 0.7364 | 0.6456 | 0.6915 | 0 | `student-qwen3-1.7b-v3.1-rationale-teacher-gpt0611-evidence-semantic-2026-11-08-complete-k1660-w1` |
| 08/11 | V6.1 Rationale (f65, bridge512×0.1) | GPT0611 | 0.6865 | 0.6754 | 0.3220 | 0.6774 | 0.7390 | 0.6102 | 0.6645 | 0 | `student-qwen3-1.7b-v6.1-rationale-teacher-gpt0611-evidence-semantic-2026-11-08-complete-f65-bridge512-s0p1` |
| 14/11 | V3.0.0 Label-First (k2213) | GPT0611 | 0.6803 | 0.6930 | 0.3488 | 0.7075 | 0.7291 | 0.6369 | 0.6867 | 0 | `student-qwen3-1.7b-v3.0.0-label-first-teacher-gpt0611-semantic-2026-11-14-complete-k2213` |
| 14/11 | V3.0.0 Label-First (k1275) | Teacher8B P6 | 0.6820 | 0.6640 | 0.3341 | 0.6833 | 0.7169 | 0.5974 | 0.6459 | 0 | `student-qwen3-1.7b-v3.0.0-label-first-teacher8b-v4-p6-semantic-2026-11-14-complete-k1275` |
| 14/11 | V3.1.0 Label-First (k1200, w1) | GPT0611 | 0.6928 | 0.6835 | 0.3634 | 0.6727 | 0.7303 | 0.6334 | 0.6840 | 0 | `student-qwen3-1.7b-v3.1.0-label-first-teacher-gpt0611-semantic-2026-11-14-complete-k1200-w1` |
| 14/11 | V3.1.0 Label-First (k1200, w1) | Teacher8B P6 | 0.6815 | 0.6593 | 0.3122 | 0.6493 | 0.7308 | 0.5958 | 0.6496 | 0 | `student-qwen3-1.7b-v3.1.0-label-first-teacher8b-v4-p6-semantic-2026-11-14-complete-k1200-w1` |
| 14/11 | V3.1.0 Rationale (k1660, w1) | GPT0611 | **0.6975** | 0.6931 | 0.3610 | 0.6858 | 0.7364 | 0.6456 | 0.6915 | 0 | `student-qwen3-1.7b-v3.1.0-rationale-teacher-gpt0611-semantic-2026-11-14-complete-k1660-w1` |
| 14/11 | V3.1.0 Rationale (k1275, w1) | Teacher8B P6 | 0.6785 | 0.6730 | 0.3488 | 0.6974 | 0.7090 | 0.6223 | 0.6564 | 0 | `student-qwen3-1.7b-v3.1.0-rationale-teacher8b-v4-p6-semantic-2026-11-14-complete-k1275-w1` |

### Mốc tiêu biểu tháng 09–10/2026 (chi tiết đủ 21 run xem [runs/2026-10_v1_to_v7_1_details.md](runs/2026-10_v1_to_v7_1_details.md))
| Ngày | Phiên bản / Cấu hình | Teacher | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 30/10 | V6.1 Rationale (f65, bridge512×0.1) | Teacher8B P6 | 0.6866 | 0.6776 | — | 0.6739 | 0.7298 | 0.6133 | 0.6756 | `student-qwen3-1.7b-v6.1-rationale-teacher8b-v4-p6-evidence-semantic-2026-10-30-complete-f65-bridge512-s0p1-sv363565632` |
| 30/10 | V3.1 Rationale (k1328, w1) | Teacher8B P6 | 0.6737 | 0.6851 | — | 0.6719 | 0.7286 | 0.6474 | 0.6848 | `student-qwen3-1.7b-v3.1-rationale-teacher8b-v4-p6-evidence-semantic-2026-10-30-complete-k1328-w1p0-sv363571381` |
| 29/10 | V7.1 Evidence-First (k1200, w1) | Teacher8B P6 | 0.6583 | **0.6936** | 0.3610 | 0.7307 | 0.6983 | 0.6063 | 0.7017 | `student-qwen3-1.7b-v7.1-evidence-first-teacher8b-v4-p6-semantic-2026-10-29-complete-k1200-w1p0-sv363219602` |
| 23/10 | V6.1 Rationale (f70, bridge512×0.1) | Teacher8B P6 | 0.6747 | **0.6931** | 0.3707 | 0.7103 | 0.7599 | 0.6337 | 0.6671 | `student-qwen3-1.7b-v6.1-rationale-teacher8b-v4-p6-evidence-semantic-2026-10-23-complete-bridge512-s0p1-sv361206648` |
| 22/10 | V3.1 Rationale (k900, w1) | Teacher8B P6 | 0.6933 | **0.6911** | — | 0.7007 | 0.7404 | 0.5985 | 0.6954 | `student-qwen3-1.7b-v3.1-rationale-teacher8b-v4-p6-evidence-semantic-2026-10-22-complete-k900-w1-sv360865721` |
| 17/10 | V4 Rationale (curriculum) | Teacher8B P6 | 0.6795 | 0.6722 | 0.3463 | — | — | — | — | `student-qwen3-1.7b-v4-rationale-teacher8b-v4-p6-evidence-semantic-2026-10-17-complete-sv359113898` |
| 12/10 | V2 Label-First (**0.6B**, 5 ep) | Teacher 8B V2 | 0.6546 | **0.6839** | 0.3512 | 0.7082 | 0.7227 | 0.5992 | 0.6822 | `student-qwen3-0.6b-v2-label-first-teacher8b-evidence-semantic-2026-10-12-complete` |
| 09/10 | V3 Rationale (**1.7B**, all-time best) | Teacher 14B V3 | — | **0.7053** | 0.3463 | — | — | — | — | `student-qwen3-1.7b-v3-rationale-teacher14b-evidence-semantic-2026-10-09-complete` |
| 03/10 | V3 Label-First (1.7B) | Teacher 8B V3 | — | 0.6928 | 0.3512 | — | — | — | — | `student-qwen3-1.7b-v3-label-first-teacher8b-evidence-semantic-2026-10-03-complete` |
| 29/09 | V2 Rationale (1.7B) | Teacher 8B V2 | 0.6822 | 0.6848 | 0.3561 | 0.7137 | 0.7153 | 0.6124 | 0.6786 | `student-qwen3-1.7b-v2-rationale-teacher8b-evidence-semantic-2026-09-29-complete` |
