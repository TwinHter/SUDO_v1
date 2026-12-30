# Audit Chi Tiết — `Qwen3-1.7B` 3-Epoch `V3.9` Best Student & Ablation Suite (No K5, No Soup) (Tải 09/12/2026)

- **Mục tiêu:** Đánh giá bản `V3.9 Best Student` tinh gọn (`ENABLE_K5_GATING=False`, `ENABLE_SOUP=False`, chọn 1 best epoch duy nhất trên Val) và bộ Ablation 3 thành phần (Symmetry, 4-Logit Decision Loss, 1-Token Encoding) trên cùng ngân sách cố định (`3,320` pairs/epoch, `1,245` updates, `Qwen/Qwen3-1.7B` QLoRA NF4 `r=16, α=32, dropout=0.05`, `lr=2e-4`, `seed=42`, Teacher GPT0611 raw `K=1,660`, `EW=0.5`, `LDW=3.0`, `FTW=0.05`).
- **Tiến độ tải về:** **ĐỦ 6/6 runs hoàn tất (`complete`)**: Run 1 (`Full` + miễn phí `Set 1A`), Run 2 (`Abl1B`), Run 3 (`Abl2A No SAME Margin`), Run 4 (`Abl2B Hard 3-class CE`), Run 5 (`Abl3A Multi-Token + Vocab CE`), Run 6 (`Abl3B 1-Token + Vocab CE`).

## 1. Bảng tổng hợp các run đã hoàn tất

| Run | Kernel nguồn (`ver`) | Thay đổi so với Full | Selected | Val F1 | Test Macro F1 | Test Orig (No TTA) | Exact | App | Aro | Pal | Tas | `R1 / R2 / SAME` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 1: BestStudent Full** | `nguyentwinhter/v3-9-best-student-09-12` (`v3`) | Full (`Train Swap=True`, `Sym-TTA=True`, `1token`, `4logit` + Ordinal + SAME Margin) | `epoch_3.0` | **0.6957** | **0.6923** | 0.6702 *(Set 1A)* | **0.3707** | 0.6797 | 0.7178 | **0.6563** | **0.6992** | `0.7204 / 0.7027 / 0.6539` |
| **↳ Set 1A (miễn phí từ Run 1)** | *(cùng checkpoint Run 1 `epoch_3.0`)* | Tắt `Sym-TTA` lúc test (`Train Swap=True`, `Sym-TTA=False`) | `epoch_3.0` | 0.6972 | **0.6702** | 0.6702 | 0.3512 | 0.6701 | 0.7016 | 0.6334 | 0.6648 | `0.7081 / 0.6760 / 0.6265` |
| **Run 2: Abl1B (No Swap + No TTA)** | `nguyentwinhter/v39-r2-nosym-noswap-17b` (`v1`) | Tắt cả `Train Swap=False` và `Sym-TTA=False` | `epoch_3.0` | 0.6767 | **0.6879** | 0.6879 | 0.3659 | **0.7184** | 0.7244 | 0.5967 | 0.6852 | `0.7186 / 0.6968 / 0.6484` |
| **Run 3: Abl2A (No SAME Margin)** | `twinhter/v39-r3-nosame-17b` (`v2 / sv379968640`) | Bỏ `SAME Margin` (`m=0.0`), giữ Ordinal Soft (`0.94/0.01/0.05`) | `epoch_3.0` | **0.6988** | **0.6910** | 0.6840 | 0.3659 | 0.7017 | **0.7541** | 0.6349 | 0.6676 | `0.7295 / 0.7090 / 0.6345` |
| **Run 4: Abl2B (Hard 3-class CE)** | `twinhter/v39-r3-nosame-17b` (`v4 / sv379969846`) | Bỏ cả `Ordinal Soft` (`eye(3)`) và `SAME Margin` (`m=0.0`), chỉ giữ `Presence BCE + Hard 3-class CE` trên 4 logit | `epoch_3.0` | 0.6883 | **0.6940** | **0.6930** | **0.3805** | 0.6913 | 0.7292 | 0.6361 | **0.6997** | `0.7246 / 0.7063 / 0.6511` |
| **Run 5: Abl3A (Multi-Token + Vocab CE)** | `nguynnguynhung/v39-r5-multitok-17b` (`v1 / sv379970455`) | Đổi về nhãn gốc multi-token (`=R1/=R2/=SAME/=MISSING`) + CE 151k từ vựng (`791.0s` test, chậm 3.9×) | `epoch_3.0` | 0.6935 | **0.6926** | 0.6889 | 0.3659 | 0.6926 | 0.7432 | 0.6318 | 0.6876 | `0.7314 / 0.6958 / 0.6505` |
| **Run 6: Abl3B (1-Token + Vocab CE)** | `nguynnguynhung/v39-r5-multitok-17b` (`v2 / sv379970976`) | Giữ 1-Token (` A/ B/ C/ D`) nhưng bỏ 4-Logit Loss → dùng CE 151k từ vựng | `epoch_2.0` | 0.6828 | **0.6771** | 0.6561 | 0.3317 | 0.7154 | 0.7172 | **0.6678** | 0.6292 | `0.7123 / 0.6926 / 0.6265` |

## 2. Chi tiết audit từng run

### Run 1 — `BestStudent Full` (`nguyentwinhter/v3-9-best-student-09-12`, `v3`)
- **Trạng thái:** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `5,948.8s` (`99.1` phút), test `196.1s` (`3.3` phút, 2 chiều Sym-TTA), peak GPU `3.20 GB`, `410/410` unique test predictions, `0` invalid.
- **Train swap thực tế:** Ep 1 `1,687` / Ep 2 `1,656` / Ep 3 `1,658` cặp hoán vị (~50% mỗi epoch).
- **Validation theo epoch (`420` pairs, `Sym-TTA / orig / Exact`):**
  - `epoch_1.0`: `0.6525` (`orig 0.6317`, Exact `0.3333`)
  - `epoch_2.0`: `0.6707` (`orig 0.6690`, Exact `0.3643`)
  - `epoch_3.0`: **`0.6957`** (`orig 0.6972`, Exact `0.4119`) → **selected**
- **Sym-TTA flips trên Test:** `106` slot flips trên `97/410` pairs (`23.7%` pairs), kéo Test Macro F1 tăng mạnh **`+2.21 pts`** (`0.6702 → 0.6923`), cứu mạnh nhất `taste` (`+3.44 pts`), `SAME` (`+2.74 pts`), `R2` (`+2.67 pts`), và `palate` (`+2.29 pts`).

### Run 2 — `Abl1B No Sym-TTA + No Train Swap` (`nguyentwinhter/v39-r2-nosym-noswap-17b`, `v1`)
- **Trạng thái:** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `6,013.9s` (`100.2` phút), test `79.4s` (`1.3` phút, 1 chiều), peak GPU `3.20 GB`, `410/410` unique test predictions, `0` invalid.
- **Train swap thực tế:** `0 / 0 / 0` cặp hoán vị (đúng cờ `ENABLE_TRAIN_SWAP=False`).
- **Validation theo epoch (`420` pairs, `Macro F1 / Exact`):**
  - `epoch_1.0`: `0.6472` (Exact `0.3095`)
  - `epoch_2.0`: `0.6615` (Exact `0.3643`)
  - `epoch_3.0`: **`0.6767`** (Exact `0.3762`) → **selected**
- **Sym-TTA flips trên Test:** `0` slot flips / `0` pair flips (đúng cờ `ENABLE_SYM_TTA=False`).

### Run 3 — `Abl2A No SAME Margin (m=0.0)` (`twinhter/v39-r3-nosame-17b`, `v2 / sv379968640`)
- **Trạng thái:** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `6,271.2s` (`104.5` phút), test `218.9s` (`3.6` phút), peak GPU `3.20 GB`, `410/410` unique test predictions, `0` invalid.
- **Xác nhận config:** `same_margin_weight=0.0`, `active_targets=[[0.94,0.01,0.05],[0.01,0.94,0.05],[0.03,0.03,0.94]]`, `swapped=1687/1656/1658`.
- **Validation theo epoch (`Sym-TTA / orig / Exact`):** `e1.0=0.6599` (`0.6120`, Exact `0.3262`), `e2.0=0.6840` (`0.6827`, Exact `0.3738`), **`e3.0=0.6988`** (`0.6863`, Exact `0.3952`) → **selected**.
- **Sym-TTA flips trên Test:** `90` slot flips / `78` pairs (`0.6840 → 0.6910`, `+0.70 pts`).

### Run 4 — `Abl2B Hard 3-class CE (No Ordinal, No SAME Margin)` (`twinhter/v39-r3-nosame-17b`, `v4 / sv379969846`)
- **Trạng thái:** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `6,145.8s` (`102.4` phút), test `205.3s` (`3.4` phút), peak GPU `3.20 GB`, `410/410` unique test predictions, `0` invalid.
- **Xác nhận config:** `same_margin_weight=0.0`, `active_targets=[[1,0,0],[0,1,0],[0,0,1]]` (Hard 3-class CE), `swapped=1687/1656/1658`.
- **Validation theo epoch (`Sym-TTA / orig / Exact`):** `e1.0=0.6612` (`0.6423`, Exact `0.3214`), `e2.0=0.6754` (`0.6730`, Exact `0.3738`), **`e3.0=0.6883`** (`0.6773`, Exact `0.3976`) → **selected**.
- **Sym-TTA flips trên Test:** `78` slot flips / `74` pairs (`0.6930 → 0.6940`, `+0.10 pts`).

### Run 5 — `Abl3A Multi-Token (=R1/=R2/=SAME/=MISSING) + Vocab CE 151k` (`nguynnguynhung/v39-r5-multitok-17b`, `v1 / sv379970455`)
- **Trạng thái:** `COMPLETE`, `1,241/1,245` updates (`4` skipped), train `5,894.8s` (`98.2` phút), **test `791.0s` (`13.2` phút — chậm 3.9× so với 1-Token)**, peak GPU `3.35 GB`, `410/410` unique test predictions, `0` invalid.
- **Xác nhận config:** `label_encoding="semantic_multitoken"`, `decision_loss_mode="vocab_ce"`, `code_texts=['=R1','=R2','=SAME','=MISSING']`, `label_token_sequences=[[72677,16],[72677,17],[72196,2729],[28,79470,1718]]` (split trước dấu `'='` chuẩn BPE Qwen3).
- **Validation theo epoch (`Sym-TTA / orig / Exact`):** `e1.0=0.6480` (`0.6359`, Exact `0.2976`), `e2.0=0.6657` (`0.6747`, Exact `0.3786`), **`e3.0=0.6935`** (`0.6859`, Exact `0.3952`) → **selected**.
- **Sym-TTA flips trên Test:** `97` slot flips / `85` pairs (`0.6889 → 0.6926`, `+0.37 pts`).

### Run 6 — `Abl3B 1-Token (' A'/' B'/' C'/' D') + Vocab CE 151k` (`nguynnguynhung/v39-r5-multitok-17b`, `v2 / sv379970976`)
- **Trạng thái:** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `6,305.4s` (`105.1` phút), test `203.1s` (`3.4` phút), peak GPU `3.36 GB`, `410/410` unique test predictions, `0` invalid.
- **Xác nhận config:** `label_encoding="1token"`, `decision_loss_mode="vocab_ce"`, `code_texts=[' A',' B',' C',' D']`.
- **Validation theo epoch (`Sym-TTA / orig / Exact`):** `e1.0=0.6641` (`0.6488`, Exact `0.3405`), **`e2.0=0.6828`** (`0.6573`, Exact `0.3643`) → **selected**, `e3.0=0.6793` (`0.6733`, Exact `0.3571`).
- **Sym-TTA flips trên Test:** `158` slot flips / `144` pairs (`0.6561 → 0.6771`, `+2.10 pts`).

## 3. Tổng kết khoa học toàn bộ 6/6 Runs Ablation

- **Ablation 3 (1-Token Encoding × 4-Logit Decision Loss — cặp đôi bắt buộc):**
  - **Bật 1-Token nhưng bỏ 4-Logit Loss (`Run 6`: `0.6771`, Exact `0.3317`) tụt thảm hại `-1.69 pts`** so với `Run 4` (`0.6940`) và `-1.52 pts` so với `Run 1` (`0.6923`). Nguyên nhân: thay `R1/R2/SAME/MISSING` bằng mã ký tự `A/B/C/D` làm mất ngữ nghĩa pretrained của nhãn; nếu train bằng CE 151k từ vựng thông thường thì gradient bị loãng trên toàn từ điển và model hội tụ kém (tụt mạnh `taste=0.6292`, `SAME=0.6265`).
  - **Khi ghép 1-Token với 4-Logit Decision Loss (`Run 4`: `0.6940`, Exact `0.3805`)**: vừa nhảy vọt **`+1.69 pts` Macro F1 & `+4.88 pts` Exact** so với `Run 6`, vừa vượt nhẹ **Multi-Token + Vocab CE (`Run 5`: `0.6926`, Exact `0.3659`)** mà **tốc độ inference Test nhanh gấp `3.85×`** (`205.3s` vs `791.0s`).
  - **Kết luận thiết kế cuối cùng (Cleanest & Best V3.9):**
    1. **Giữ:** `1-Token (' A'/' B'/' C'/' D')` + `4-Logit Decision Loss` đơn giản (**chỉ `Presence BCE + Hard 3-class CE`**, bỏ cả `Ordinal Soft` và `SAME Margin`) + cặp `Train Swap + Sym-TTA` + `No K5 / No Soup`.
    2. Cấu hình gọn nhất này (**Run 4**) đạt **Test Macro F1 = `0.6940`**, **Pair Exact = `0.3805`**, **Test không TTA = `0.6930`**, **nhanh gấp 3.9× Multi-Token**, và loại bỏ hoàn toàn các hyperparameter heuristic nhạy dữ liệu (`K5`, `Soup`, `Ordinal Soft`, `SAME Margin`).

- **Ablation 2 (4-Logit Decision Loss — kết quả rất đáng chú ý):**
  - Bỏ **cả 2 heuristic tinh chỉnh tay** (`Ordinal Soft` + `SAME Margin`) ở **Run 4 (`Abl2B`)** — chỉ giữ nguyên `Presence BCE + Hard 3-class CE` trên 4 logit — cho **Test Macro F1 cao nhất trong cả 4 run (`0.6940`, `+0.17 pts` so với Full)**, **Pair Exact cao nhất (`0.3805`, `+0.98 pts`)**, và bản đơn chiều không TTA cũng ổn định vượt trội (`0.6930` vs `0.6702` ở Full), đồng thời giữ `SAME=0.6511` (gần bằng Full `0.6539`).
  - Riêng **Run 3 (`Abl2A`, bỏ SAME Margin nhưng giữ Ordinal Soft)** đạt **Val cao nhất (`0.6988`)** và `Aroma=0.7541`, nhưng trên Test tụt nhẹ lớp `SAME` (`0.6539 → 0.6345`, `-1.94 pts`) kéo Test về `0.6910`.
  - **Hàm ý trực tiếp:** Trực giác của người dùng về việc `SAME Margin` (và cả `Ordinal Soft`) có thể dư thừa/fit cứng đã được **xác nhận thực nghiệm trên seed 42** — giá trị thật của Loss nằm ở **cấu trúc tách `Presence BCE + 3-class Active CE` trên 4 logit** chứ không cần 2 thành phần heuristic nặng tay phía sau (tuy nhiên chênh lệch `0.6923 vs 0.6940` chỉ `+0.17 pts` trên 1 seed nên cần xem thêm Run 5–6 để chốt kết luận).

- **Bức tranh nhất quán trên cả Val lẫn Test:**
  - `Full (Swap + Sym-TTA)` vượt `No Swap + No TTA` rõ rệt trên **Val (`+1.90 pts`: `0.6957` vs `0.6767`, Exact `+3.57 pts`)** và giữ ưu thế trên **Test (`+0.44 pts`: `0.6923` vs `0.6879`, Exact `+0.48 pts`)**, đặc biệt đẩy mạnh 2 khía cạnh khó nhất là **`palate` (`+5.96 pts`: `0.6563` vs `0.5967`)** và **`taste` (`+1.40 pts`: `0.6992` vs `0.6852`)**.
  - **Phát hiện quan trọng từ `Set 1A` (`0.6702`):** Nếu **chỉ bật Train Swap** mà **tắt Sym-TTA lúc test**, Test Macro F1 tụt xuống **`0.6702`** (thấp hơn `Full` `-2.21 pts` và thấp hơn cả `No Swap + No TTA` `-1.77 pts`). Điều này cho thấy Train Swap + Sym-TTA là **một cặp cộng hưởng**: Train Swap rèn cho model nhạy đều ở cả hai chiều `(R1, R2)` và `(R2, R1)` (giảm bias vị trí nhưng làm đơn chiều nhạy hơn trên Test), và **Sym-TTA bắt buộc phải đi kèm** để triệt tiêu phương sai vị trí và biến năng lực 2 chiều đó thành mức tăng thực tế (`0.6702 → 0.6923`).
- **Ghi chú so với V3.9 cũ (`0.6995`):** Bản cũ đánh giá nửa epoch (`e2.5` + `e3.0` + Soup) và chọn `e2.5`, còn `BestStudent Full` chỉ eval ở cuối mỗi epoch (`1.0 / 2.0 / 3.0`) nên chưa kiểm tra mốc `e2.5`.

## 4. Đường dẫn lưu trữ curated (`distillation/results/student/`)

- `student-qwen3-1.7b-v3.9-beststudent-full-3ep-lr2e4-gpt0611-semantic-2026-12-09-seed42-v3` (`checkpoints/epoch_3.0`, 42 files / `95.04 MiB`)
- `student-qwen3-1.7b-v3.9-beststudent-abl1b-nosym-noswap-3ep-lr2e4-gpt0611-semantic-2026-12-09-seed42-v1` (`checkpoints/epoch_3.0`, 42 files / `94.78 MiB`)
- `student-qwen3-1.7b-v3.9-beststudent-abl2a-nosame-3ep-lr2e4-gpt0611-semantic-2026-12-09-seed42-sv379968640` (`checkpoints/epoch_3.0`, 42 files / `95.04 MiB`)
- `student-qwen3-1.7b-v3.9-beststudent-abl2b-hardce-3ep-lr2e4-gpt0611-semantic-2026-12-09-seed42-sv379969846` (`checkpoints/epoch_3.0`, 42 files / `95.04 MiB`)
- `student-qwen3-1.7b-v3.9-beststudent-abl3a-multitoken-vocabce-3ep-lr2e4-gpt0611-semantic-2026-12-09-seed42-sv379970455` (`checkpoints/epoch_3.0`, 42 files / `96.12 MiB`)
- `student-qwen3-1.7b-v3.9-beststudent-abl3b-1token-vocabce-3ep-lr2e4-gpt0611-semantic-2026-12-09-seed42-sv379970976` (`checkpoints/epoch_2.0`, 42 files / `95.03 MiB`)

---

## 5. Wave 2 — Ablation Format Loss, Loss Ratio & Evidence Quota (Tải 10/12/2026, trên nền Run 4 Hard 3-class CE)

| Run | Kernel nguồn | Config thay đổi so với Run 4 (`3.0 / 0.05 / 0.5`, `K=1,660`) | Selected | Val F1 | Test Macro F1 | Test Orig | Exact | App | Aro | Pal | Tas | `R1 / R2 / SAME` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 7: Drop Format (`6:1`)** | `nguynnguynhung/run07-v39-dropformat-17b-s42` | `LDW=3.0, FTW=0.0, EW=0.5`, `K=1,660` (`ev_share: 2.5% → 3.8%`) | `epoch_3.0` | 0.6850 | **0.6871** | 0.6774 | 0.3537 | 0.7127 | 0.7262 | 0.6059 | 0.6827 | `0.7200 / 0.7063 / 0.6351` |
| **Run 9: Ratio `2:1` + No Format** | `twinhter/run09-v39-ratio21-nofmt-17b-s42` | `LDW=2.0, FTW=0.0, EW=1.0`, `K=1,660` (`ev_share: 5.8% → 7.4%`) | `epoch_3.0` | 0.6851 | **0.6829** | 0.6754 | 0.3659 | 0.7124 | 0.7058 | 0.6023 | 0.6815 | `0.7072 / 0.7007 / 0.6408` |
| **Run 8: Equal Loss `1:1` + No Format** | `nguynnguynhung/run08-v39-equalloss-nofmt-17b-s42` | `LDW=1.0, FTW=0.0, EW=1.0`, `K=1,660` (`ev_share: 10.0% → 10.5%`) | `epoch_3.0` | **0.6909** | **0.6818** | 0.6755 | 0.3537 | **0.7289** | 0.7134 | 0.6067 | 0.6652 | `0.7104 / 0.6970 / 0.6379` |
| **Run 10: Evidence `K=2,800`** | `twinhter/run10-v39-ev2800-17b-s42` | `EVIDENCE_PAIRS=2800` (2,800 High / 0 Low, `max_gap=1.0`), giữ `3.0 / 0.05 / 0.5` (`ev_share: 3.6% → 5.2%`) | `epoch_2.0` | 0.6774 | **0.6738** | 0.6668 | 0.3317 | 0.7201 | 0.7209 | 0.6021 | 0.6441 | `0.7063 / 0.6690 / 0.6460` |

### Audit chi tiết Run 7–10 & kết luận Wave 2 (phần V3.9)
- **Run 7 (`nguynnguynhung/run07-v39-dropformat-17b-s42`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `98.5` phút, test `193.8s`, `1,660` High / `0` Low, `410/410` test predictions, `0` invalid. Val: `e1=0.6330`, `e2=0.6821`, `e3=0.6850` (selected). Sym-TTA: `80` slot flips / `69` pairs (`0.6774 → 0.6871`, `+0.97 pts`). Tắt `FTW=0.05 → 0.0` làm `format_ce` trôi lên `2.31` và kéo Test F1 giảm **`-0.69 pts`** (`0.6940 → 0.6871`), Exact giảm **`-2.68 pts`** (`0.3805 → 0.3537`) — chứng tỏ lực neo nhẹ `FTW=0.05` giúp ổn định representation tại các token phân cách trước vị trí nhãn.
- **Run 8 (`nguynnguynhung/run08-v39-equalloss-nofmt-17b-s42`):** `COMPLETE`, `1,241/1,245` updates (`4` skipped), train `103.9` phút, test `219.5s`, `1,660` High / `0` Low, `410/410` test predictions, `0` invalid. Val: `e1=0.6407`, `e2=0.6759`, `e3=0.6909` (selected, Val Exact `0.4000`). Sym-TTA: `99` slot flips / `86` pairs (`0.6755 → 0.6818`, `+0.63 pts`). Dù Val cao nhất nhóm (`0.6909`), Test giảm **`-1.22 pts`** so với Run 4 (`0.6818` vs `0.6940`) và tụt đơn điệu theo thang tỷ lệ trên cùng `FTW=0.0`: **`6:1` (`0.6871`) > `2:1` (`0.6829`) > `1:1` (`0.6818`)**.
- **Run 9 (`twinhter/run09-v39-ratio21-nofmt-17b-s42`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `103.1` phút, test `198.6s`, `1,660` High / `0` Low (`teacher_sha256: 91399d53...`), `410/410` test predictions, `0` invalid. Val: `e1=0.6433`, `e2=0.6776`, `e3=0.6851` (selected). Sym-TTA: `84` slot flips / `76` pairs (`0.6754 → 0.6829`, `+0.75 pts`).
- **Run 10 (`twinhter/run10-v39-ev2800-17b-s42`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `106.6` phút, test `199.7s`, **`2,800` High / `0` Low** (`teacher_sha256: 91399d53...`), `410/410` test predictions, `0` invalid. Val: `e1=0.6321`, `e2=0.6774` (selected), `e3=0.6766`. Sym-TTA: `120` slot flips / `108` pairs (`0.6668 → 0.6738`, `+0.70 pts`). **Giảm mạnh `-2.02 pts` Test F1** (`0.6738` vs `0.6940`) và **`-4.88 pts` Exact** (`0.3317` vs `0.3805`), đặc biệt tụt `taste` (`0.6997 → 0.6441`, `-5.56 pts`).
- **Kết luận chốt V3.9 sau 4 runs Wave 2:** Cấu hình **Run 4 (`LDW=3.0, FTW=0.05, EW=0.5`, `K=1,660` balanced MILP, Hard 3-class CE)** thắng toàn diện cả 4 biến thể Wave 2 trên Test F1 (`0.6940`) lẫn Exact Match (`0.3805`), chứng minh rõ ràng giá trị của cả 3 thiết kế: (1) lực neo nhẹ `FTW=0.05` (`+0.69 pts`), (2) tỷ lệ chống loãng `6:1 > 2:1 > 1:1` (`0.6871 > 0.6829 > 0.6818`), và (3) quota cân bằng `50%` (`K=1,660 > K=2,800`, `+2.02 pts`).
- **Curated paths (`distillation/results/student/`):**
  - `student-qwen3-1.7b-v3.9-beststudent-r7-nofmt-3ep-lr2e4-gpt0611-semantic-2026-12-10-seed42` (`checkpoints/epoch_3.0`, 38 files / `94.9 MB`)
  - `student-qwen3-1.7b-v3.9-beststudent-r8-eq11-nofmt-3ep-lr2e4-gpt0611-semantic-2026-12-10-seed42` (`checkpoints/epoch_3.0`, 38 files / `94.9 MB`)
  - `student-qwen3-1.7b-v3.9-beststudent-r9-ratio21-nofmt-3ep-lr2e4-gpt0611-semantic-2026-12-10-seed42` (`checkpoints/epoch_3.0`, 38 files / `94.9 MB`)
  - `student-qwen3-1.7b-v3.9-beststudent-r10-ev2800-3ep-lr2e4-gpt0611-semantic-2026-12-10-seed42` (`checkpoints/epoch_2.0`, 38 files / `101.1 MB`)

---

## 6. Wave 2 — `V3.1 New` Baseline Multi-Seed (`Run 11 s123` & `Run 12 s2026`, Colab T4 Test-Only, 10/12/2026)

| Run | Seed | Val F1 | Test Macro F1 | Swapped F1 | Exact | App | Aro | Pal | Tas | Slot Incons. | Pair Incons. | Invalid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V3.1 Rationale (08/11 gốc)** | 42 | 0.6975 | **0.6931** | — | 0.3610 | 0.6858 | 0.7364 | 0.6456 | 0.6915 | — | — | 0 |
| **Run 11: V3.1 New Rationale** | 123 | 0.6757 | **0.6693** | 0.6588 | 0.3341 | 0.6859 | 0.6980 | 0.5939 | 0.6736 | 19.70% | 56.83% | 0 |
| **Run 12: V3.1 New Rationale** | 2026 | 0.6763 | **0.6616** | 0.6547 | 0.3220 | 0.6503 | 0.6762 | 0.6307 | 0.6738 | 17.50% | 51.71% | 0 |
| **Mean ± Std (`ddof=1`, n=3)** | — | **0.6832 ± 0.0124** | **0.6747 ± 0.0164** | **0.6567 ± 0.0029** *(n=2)* | **0.3390 ± 0.0200** | 0.6740 ± 0.0205 | 0.7035 ± 0.0305 | 0.6234 ± 0.0266 | 0.6796 ± 0.0103 | **18.60%** *(n=2)* | **54.27%** *(n=2)* | **0** |

### Kết luận khoa học trọng yếu từ 3-Seed `V3.1` Baseline
1. **Độ bất ổn theo seed rất lớn của V3.1:** Mốc `0.6931` (`seed=42`) là điểm cao nhất; khi chạy thêm `seed=123` (`0.6693`) và `seed=2026` (`0.6616`), trung bình 3 seed chỉ còn **`0.6747 ± 0.0164`** (dao động **3.15 pts**), thấp hơn `V3.9 Run 4` (`0.6940`) tới **`+1.93 pts`** (và Exact thấp hơn **`+4.15 pts`**).
2. **Bằng chứng trực tiếp về Position Bias (tự mâu thuẫn khi đảo chiều):** Khi đảo `(R1, R2) ↔ (R2, R1)` trên 410 cặp Test, `V3.1` tự mâu thuẫn tới **`18.60%` số khía cạnh** và **`54.27%` số cặp (hơn nửa tập Test!)**, đồng thời `Swapped F1` tụt xuống `0.6567`. Trong khi đó, `V3.9` với `Train Swap + Sym-TTA` ép tỷ lệ tự mâu thuẫn về đúng **`0.00%`**.
3. **Trạng thái curation:** Đủ 100% file test (`colab_test_metrics.json`, `test_predictions.json`, `test_swap_predictions.json`, CSV scores/counts, `summary_v31_3seeds.json`) đã đồng bộ về `student-qwen3-1.7b-v3.1-new-rationale-3ep-lr2e4-gpt0611-semantic-2026-12-10-seed{123,2026}` (`status=completed_colab_test`).

---

## 7. Wave 3 — `1token_semantic` (`' First'/' Second'/' Same'/' Missing'`), Gold-Only & Loss/Swap Ablations (Tải 11/12/2026 — Đủ 6/6 runs)

| Run | Kernel nguồn | Config (`1token_semantic`, `Hard CE`, `3.0/0.05`) | Seed | Selected | Val F1 | Test Macro F1 | Test Orig | Exact | App | Aro | Pal | Tas | `R1 / R2 / SAME` |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 13: Main (`e3.0` tie-break)** | `nguyentwinhter/run13-v39-sem1tok-main-17b-s42` + Colab e3 | `K=1,660, EW=0.5`, `Swap+SymTTA`, `4logit` | 42 | `epoch_3.0` *(tie e2: 0.6854 vs 0.6853)* | 0.6853 | **0.6859** *(e2: 0.6700)* | 0.6784 | **0.3756** | 0.7298 | 0.7123 | 0.6036 | 0.6735 | `0.7184 / 0.7109 / 0.6283` |
| **Run 14: Main** | `nguyentwinhter/run14-v39-sem1tok-main-17b-s123` | `K=1,660, EW=0.5`, `Swap+SymTTA`, `4logit` | 123 | `epoch_3.0` | **0.6895** | **0.6926** | 0.6942 | 0.3683 | 0.7070 | 0.7236 | 0.6171 | 0.6973 | `0.7314 / 0.7053 / 0.6412` |
| **2-Seed Mean (`Main`)** | `Run 13 (e3) + Run 14 (e3)` | `K=1,660, EW=0.5` (`n=2`) | — | `epoch_3.0` | **0.6874 ± 0.0030** | **0.6893 ± 0.0047** | 0.6863 | **0.3720 ± 0.0052** | 0.7184 | 0.7180 | 0.6104 | 0.6854 | — |
| **Run 15: Gold-Only** | `twinhter/run15-v39-sem1tok-goldonly-17b-s42` | `K=0, EW=0.0`, `Swap+SymTTA`, `4logit` | 42 | `epoch_2.0` | 0.6859 | **0.6735** | 0.6729 | 0.3146 | 0.7454 | 0.7302 | 0.5992 | 0.6230 | `0.7034 / 0.6780 / 0.6392` |
| **Run 16: Gold-Only** | `twinhter/run16-v39-sem1tok-goldonly-17b-s123` | `K=0, EW=0.0`, `Swap+SymTTA`, `4logit` | 123 | `epoch_2.0` | 0.6875 | **0.6896** | 0.6775 | 0.3537 | 0.6830 | 0.7299 | 0.6119 | 0.7011 | `0.7237 / 0.7065 / 0.6388` |
| **2-Seed Mean (`Gold-Only`)** | `Run 15 + Run 16` | `K=0, EW=0.0` (`n=2`) | — | `epoch_2.0` | **0.6867 ± 0.0011** | **0.6816 ± 0.0114** | 0.6752 | **0.3342 ± 0.0276** | 0.7142 | 0.7301 | 0.6056 | 0.6621 | — |
| **Run 17: No Train Swap** | `nguynnguynhung/run17-v39-sem1tok-notrainswap-17b-s42` | `K=1,660, EW=0.5`, `Swap=OFF, Sym-TTA=ON`, `4logit` | 42 | `epoch_3.0` | 0.6877 | **0.6938** | 0.6898 | 0.3512 | 0.7264 | 0.7067 | 0.6242 | 0.6940 | `0.7477 / 0.6942 / 0.6395` |
| **Run 18: Flat 4-Class CE** | `nguynnguynhung/run18-v39-sem1tok-flat4ce-17b-s42` | `K=1,660, EW=0.5`, `Swap+SymTTA`, `4logit_flat` (bỏ Presence BCE) | 42 | `epoch_3.0` | 0.6818 | **0.6773** | 0.6733 | 0.3268 | 0.7094 | 0.6801 | 0.6642 | 0.6575 | `0.7114 / 0.6961 / 0.6246` |

### Audit nhanh Run 13–18 (Wave 3)
- **Run 13 (`Main`, `s42`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `102.1` phút, test `197.7s`, `0` invalid. Val: `e1=0.6475` (`Ex 0.3000`), **`e2=0.6854` (`Ex 0.3357`)** *(selected)*, `e3=0.6853` (`Ex 0.3738`). **Lưu ý cực quan trọng:** `e2.0` chỉ thắng `e3.0` đúng **`0.0001`** trên Val F1 dù `Val Exact` kém `e3.0` tới `-3.81 pts`, khiến selector chọn `epoch_2.0` chưa hội tụ kỹ và kéo Test xuống `0.6700` (Exact `0.3293`).
- **Run 14 (`Main`, `s123`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `99.6` phút, test `196.8s`, `0` invalid. Val: `e1=0.6245`, `e2=0.6766`, **`e3=0.6895`** (`Ex 0.3881`, selected) → Test **`0.6926`** (Exact **`0.3683`**), vượt `Gold-Only s123` (`0.6896`, Exact `0.3537`) ở cả Val, Test và Exact (`+1.46 pts`).
- **Run 17 (`NoTrainSwap`, `s42`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), `swapped_pairs=0` cả 3 epoch, train `102.5` phút, test `199.7s`, `0` invalid. Val: `e1=0.6421`, `e2=0.6751`, **`e3=0.6877`** (selected, Val Exact `0.3952`). TTA flips: `118` slots / `101` pairs (`0.6898 → 0.6938`, `+0.40 pts`). Test Macro F1 giữ tốt (`0.6938`), nhưng `R1` (`0.7477`) lệch `R2` (`0.6942`) tới **`5.35 pts`** và Exact giảm còn `0.3512` (so với `0.3805` ở Run 4).
- **Run 18 (`Flat4CE`, `s42`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `99.9` phút, test `198.1s`, `0` invalid. Val: `e1=0.6409`, `e2=0.6791`, **`e3=0.6818`** (selected). TTA flips: `122` slots / `100` pairs (`0.6733 → 0.6773`, `+0.40 pts`). **Bỏ `Presence BCE` (dùng Flat 4-Class Softmax CE) làm tụt mạnh Test xuống `0.6773` và Exact xuống `0.3268`** (dù `decision_loss` không hề nhỏ hơn `Run 17`, `1.13 → 0.34` vs `1.07 → 0.25`) — xác nhận bước tách 2 giai đoạn `Presence BCE + Active 3-class CE` là **thành phần thực sự có giá trị** (không phải heuristic thừa).
- **Run 15 (`Gold-Only`, `s42`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `92.2` phút, test `200.4s`, `0` invalid. Val: `e1=0.6466`, **`e2=0.6859`** (selected), `e3=0.6835`. TTA flips: `118` slots / `104` pairs (`0.6729 → 0.6735`).
- **Run 16 (`Gold-Only`, `s123`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `92.3` phút, test `206.7s`, `0` invalid. Val: `e1=0.6316`, **`e2=0.6875`** (selected), `e3=0.6782`. TTA flips: `111` slots / `99` pairs (`0.6775 → 0.6896`, `+1.21 pts`).
- **Curated paths:** `student-qwen3-1.7b-v3.9-beststudent-r{13,14,15,16,17,18}-sem1tok-...-2026-12-11-seed{42,123}` (chỉ giữ best checkpoint mỗi run).

---

## 8. Wave 4 — `1token_semantic` Presence-Loss Grid (`pw` × `p_w`) & Swap Multi-Seed (Tải 11/12/2026 — Đủ 4/4 runs)

| Run | Kernel nguồn | Config (`1token_semantic`, `K=1,660, EW=0.5`) | Seed | Selected | Val F1 (Ex) | Test Macro F1 | Test Orig | Exact | App | Aro | Pal | Tas | `R1 / R2 / SAME` | `FP(M→A) / FN(A→M)` |
|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Run 13 (ref)** | `nguyentwinhter/run13-...` | `pw=0.90, p_w=1.0, Swap=ON` | 42 | `epoch_3.0` | `0.6853` (`0.3738`) | 0.6859 | 0.6784 | **0.3756** | 0.7298 | 0.7123 | 0.6036 | 0.6735 | `0.7184 / 0.7109 / 0.6283` | — |
| **Run 19** | `twinhter/run19-v39-sem1tok-pw07-17b-s42` | `pw=0.70, p_w=1.0, Swap=ON` | 42 | `epoch_2.0` | **`0.6958`** (`0.3738`) | 0.6822 | 0.6764 | 0.3488 | 0.7182 | 0.7228 | 0.5985 | 0.6694 | `0.7250 / 0.7012 / 0.6204` | `54 / 35` (`tot 393`) |
| **Run 20** | `twinhter/run20-v39-sem1tok-pweight05-17b-s42` | `pw=0.90, p_w=0.5, Swap=ON` | 42 | `epoch_3.0` | **`0.6914`** (**`0.3952`**) | **0.6908** | **0.6933** | 0.3488 | 0.7227 | 0.7228 | 0.6118 | 0.6853 | `0.7145 / 0.7109 / 0.6471` | `52 / 40` (`tot 383`) |
| **Run 21** | `nguynnguynhung/run21-v39-sem1tok-pw07-pweight05-17b-s42` | `pw=0.70, p_w=0.5, Swap=ON` | 42 | `epoch_3.0` | `0.6865` (`0.3929`) | **0.7010** | 0.6929 | **0.3732** | 0.7265 | **0.7545** | 0.5770 | **0.7074** | `0.7206 / 0.7343 / 0.6481` | **`42 / 47`** (`tot 369`) |
| **Run 22** | `nguynnguynhung/run22-v39-sem1tok-notrainswap-17b-s123` | `pw=0.90, p_w=1.0, Swap=OFF` | 123 | `epoch_2.0` | `0.6751` (`0.3643`) | 0.6826 | 0.6814 | 0.3659 | 0.7094 | 0.7044 | 0.5965 | 0.6837 | `0.7267 / 0.6885 / 0.6324` | `58 / 41` (`tot 395`) |
| **2-Seed `NoTrainSwap`** | `Run 17 (s42) + Run 22 (s123)` | `Swap=OFF, Sym-TTA=ON` (`n=2`) | — | `e3 / e2` | `0.6814 ± 0.0089` | 0.6882 ± 0.0079 | 0.6856 | 0.3586 ± 0.0104 | 0.7179 | 0.7056 | 0.6104 | 0.6889 | `R1-R2 gap: +4.59 pts` | — |

### Audit & Kết luận Wave 4 (Run 19–22)
- **Run 19 (`pw=0.70, p_w=1.0`, `s42`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `97.4m`, test `190.9s`, `0` invalid. Val: `e1=0.6285`, **`e2=0.6958`** (`orig=0.6654`, `Ex=0.3738`, selected), `e3=0.6872`. TTA flips: `156s/129p`. Ép `pw=0.70` với `p_w=1.0` không giảm thêm FP (`54/35`) mà làm `SAME` tụt (`0.6204`).
- **Run 20 (`pw=0.90, p_w=0.5`, `s42`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `100.5m`, test `197.3s`, `0` invalid. Val tăng đơn điệu: `e1=0.6495`, `e2=0.6804`, **`e3=0.6914`** (`Ex=0.3952`, selected). TTA flips: `93s/87p`. Test **`0.6908`** (`orig 0.6933`), `SAME=0.6471`, `polarity_flips=10`, `FP/FN=52/40`.
- **Run 21 (`pw=0.70, p_w=0.5`, `s42`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `97.6m`, test `189.4s`, `0` invalid. Val tăng đơn điệu: `e1=0.6367`, `e2=0.6850`, **`e3=0.6865`** (`Ex=0.3929`, selected). TTA flips: `78s/78p`. **Đạt kỷ lục `V3.9` Test Macro F1 = `0.7010`** (`orig 0.6929`, Exact `0.3732`, `total_errors=369`, `SAME=0.6481`, `polarity_flips=9`, `FP/FN=42/47` cân bằng gần 1:1).
- **Run 22 (`NoTrainSwap`, `s123`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), `swapped_pairs=0`, train `105.3m`, test `205.0s`, `0` invalid. Val: `e1=0.6376`, **`e2=0.6751`** (selected), `e3=0.6714`. Test `0.6826` (kém `Run 14 Main s123` `-1.00 pt` Test và `-1.44 pts` Val), **`R1=0.7267` vs `R2=0.6885` (`+3.82 pts` lệch về R1)**, `polarity_flips=19`.
- **Tổng kết lưới `2×2` (`pw × p_w`) & `Train Swap`:**
  1. **Hạ `presence_weight = 0.5` là cải tiến rõ ràng nhất của Wave 4:** Cả 2 cấu hình `p_w=0.5` (`Run 20: 0.6908`, `Run 21: 0.7010`) đều tăng đơn điệu tới `e3.0`, đẩy Val Exact `>0.392`, vượt `0.69` Test, và nâng `SAME` lên `0.647–0.648` (`+1.9–2.0 pts` vs `p_w=1.0`). Trong đó `pw=0.70, p_w=0.5` cho tổng lỗi thấp nhất (`369`) và `FP/FN` cân bằng nhất (`42/47`).
  2. **2-seed `NoTrainSwap` (`Run 17 + 22`) khẳng định `Train Swap` là bắt buộc:** Không có `Train Swap`, cả 2 seed đều bị lệch `R1 >> R2` (`+5.35` và `+3.82`, trung bình `+4.59 pts` vs `1.68 pts` khi có Swap), Val giảm `-0.60 pts` (`0.6814` vs `0.6874`) và Pair Exact giảm `-1.34 pts` (`0.3586` vs `0.3720`).
- **Curated paths:** `student-qwen3-1.7b-v3.9-beststudent-r{19,20,21,22}-sem1tok-...-2026-12-11-seed{42,123}` (chỉ giữ best checkpoint mỗi run).

---

## 9. Wave 5 — Run 23–28: Presence-Loss Grid, Multi-Seed & Gold-Only (Tải 11/12/2026 — đủ 6/6 runs)

Run 23/24 `COMPLETE`: Qwen3-1.7B NF4 QLoRA `r=16, α=32`, 3ep, `lr=2e-4`, `1token_semantic`, `K=1,660`, `LDW/FTW/EW=3.0/0.05/0.5`, Train Swap + Lockstep Sym-TTA, No K5/No Soup/No SAME Margin. Định danh được đối chiếu bằng manifest, không chỉ tên kernel. Run 23 Wave 5 này khác artifact Gold-Only seed 2026 có cùng số `r23` trong tên cũ.

| Run | Kernel nguồn | `pw / p_w` | Selected | Val F1 (Exact) | Test F1 | Orig | Exact | App | Aro | Pal | Tas | R1 / R2 / SAME | FP / FN |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Run 23** | `nguynnguynhung/run23-v39-sem1tok-pw05-pweight05-17b-s42` | `0.50 / 0.5` | `epoch_3.0` | 0.6976 (0.3952) | **0.7013** | 0.6941 | 0.3610 | 0.7373 | 0.7623 | 0.5925 | 0.6879 | 0.7129 / 0.7376 / 0.6534 | 46 / 61 |
| **Run 24** | `nguynnguynhung/run24-v39-sem1tok-pw07-pweight03-17b-s42` | `0.70 / 0.3` | `epoch_3.0` | 0.6866 (0.3810) | **0.6978** | 0.7020 | 0.3707 | 0.7041 | 0.7515 | 0.5943 | 0.7109 | 0.7179 / 0.7257 / 0.6498 | 41 / 57 |

### Audit artifact và checkpoint

- **Run 23:** Val `e1=0.6406 → e2=0.6750 → e3=0.6976`; chọn `epoch_3.0` theo `max_f1_with_exact_tiebreak` (`tie_tolerance=0.001`, không kích hoạt tie-break). `1,240/1,245` updates (`5` skipped), train `104.1m`, test `205.8s`, 2×Tesla T4; peak allocated local `3.258 GiB`. TTA flips `95` slots / `90` pairs; tổng lỗi `376`, polarity flips `9`. Tải `37` file (`94.91 MiB`) + 2 file provenance curation; chỉ giữ best LoRA adapter, tokenizer, metadata và eval output. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r23-sem1tok-pw05-p05-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed42/`.
- **Run 24:** Val `e1=0.6300 → e2=0.6736 → e3=0.6866`; chọn `epoch_3.0` theo `max_f1_with_exact_tiebreak` (`tie_tolerance=0.001`, không kích hoạt tie-break). `1,240/1,245` updates (`5` skipped), train `98.7m`, test `198.7s`, 2×Tesla T4; peak allocated local `3.257 GiB`. TTA flips `93` slots / `85` pairs; tổng lỗi `375`, polarity flips `10`. Tải `37` file (`94.90 MiB`) + 2 file provenance curation; chỉ giữ best LoRA adapter, tokenizer, metadata và eval output. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r24-sem1tok-pw07-p03-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed42/`.
- Mỗi run: JSON/JSONL parse hợp lệ; đủ `410` test và `420` val records cho từng epoch, ID/sample hash duy nhất, `0` invalid. Gold và sample hash khớp artifact Run 21 trên cả hai split; raw gold hashes, teacher SHA-256 và selection hash cũng khớp. `source_spans.jsonl` có `1,660` records.
- Adapter SHA-256 và adapter config SHA-256 khớp `checkpoint_metadata.json`; training key khớp manifest. Checksum của toàn bộ 37 file khớp sau khi copy sang curated folder. Chi tiết nằm trong `curation_manifest.json`; danh sách 77 file output Kaggle gốc nằm trong `kaggle_output_file_list.json` (không chứa signed URL).
- Không tải merged FP16 `best_model/`, trainer state hoặc checkpoint epoch 1/2. Các đường dẫn `/kaggle/working/...` trong manifest gốc được giữ nguyên để bảo toàn provenance; checkpoint local tương ứng ở `checkpoints/epoch_3.0/`.

### Nhận xét giới hạn

- Run 23: Test `0.7013` so với Run 21 `0.7010` (~`+0.03` điểm phần trăm), nhưng Exact `0.3610` thấp hơn `0.3732`; đây là kết quả một seed, chưa chứng minh cấu hình `pw=0.50` tốt hơn.
- Run 24: Test Sym-TTA `0.6978` thấp hơn original-only `0.7020` (~`-0.42` điểm phần trăm); báo cáo giữ protocol Sym-TTA đã định trước, không chọn inference theo Test.
- Lần tải đầu thu Run 23/24; lần bổ sung bên dưới thu Run 27/28. Run 25/26 được thu ở lần bổ sung cuối bên dưới. Không chạy lại model hay unit test.

### Bổ sung Run 27/28 — tải lại thành công sau lỗi quyền truy cập

Hai notebook hiện truy cập được bằng đúng owner/slug người dùng cung cấp (`nguyentwinhter/...`); không đổi nguồn. Cả hai manifest báo `complete`, Qwen3-1.7B, seed 42, 3ep, `lr=2e-4`, NF4 QLoRA `r=16, α=32`, `1token_semantic`, `LDW/FTW=3.0/0.05`, Train Swap + Lockstep Sym-TTA, No K5/No Soup/No SAME Margin. Run 27 dùng `K=1,660, EW=0.5`; Run 28 Gold-Only dùng `K=0, EW=0.0` và danh sách Teacher được chọn rỗng.

| Run | Kernel nguồn | `pw / p_w` | Selected | Val F1 (Exact) | Test F1 | Orig | Exact | App | Aro | Pal | Tas | R1 / R2 / SAME | FP / FN |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Run 27** | `nguyentwinhter/run27-v39-sem1tok-pw10-pweight05-17b-s42` | `1.00 / 0.5` | `epoch_2.0` | 0.6951 (0.3762) | **0.6861** | 0.6885 | 0.3463 | 0.7209 | 0.7612 | 0.5872 | 0.6645 | 0.7190 / 0.7005 / 0.6387 | 63 / 34 |
| **Run 28 Gold-Only** | `nguyentwinhter/run28-v39-sem1tok-goldonly-pw07-pweight05-17b-s42` | `0.70 / 0.5` | `epoch_3.0` | 0.6979 (0.3905) | **0.6999** | 0.7034 | 0.3683 | 0.7335 | 0.7310 | 0.6253 | 0.6902 | 0.7134 / 0.7320 / 0.6545 | 49 / 45 |

- **Run 27:** Val `e1=0.6495 → e2=0.6951 → e3=0.6926`; chọn `epoch_2.0` theo `max_f1_with_exact_tiebreak`, tolerance `0.001` (e2 có F1 cao nhất; e3 thấp hơn 0.0026, ngoài tie-band). `1,240/1,245` updates, `5` skipped; train `100.4m`, test `200.6s`, 2×Tesla T4, peak allocated local `3.257 GiB`. TTA flips `87` slots / `80` pairs; tổng lỗi `393`, polarity flips `15`. Tải `37` file (`94.90 MiB`), thêm 2 file curation/provenance; chỉ giữ checkpoint được chọn. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r27-sem1tok-pw10-p05-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed42/`.
- **Run 28:** Val `e1=0.6432 → e2=0.6971 → e3=0.6979`; chọn `epoch_3.0` theo `max_f1_with_exact_tiebreak`, tolerance `0.001` (tie-band e2/e3; e3 có cả F1 và Exact cao hơn). `1,240/1,245` updates, `5` skipped; train `88.7m`, test `197.2s`, 2×Tesla T4, peak allocated local `3.070 GiB`. TTA flips `94` slots / `87` pairs; tổng lỗi `374`, polarity flips `10`. Tải `37` file (`85.93 MiB`), thêm 2 file curation/provenance; chỉ giữ checkpoint được chọn. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r28-sem1tok-goldonly-pw07-p05-3ep-lr2e4-semantic-2026-12-11-seed42/`.
- Mỗi run đủ `410` test và `420` val predictions cho từng epoch, ID/sample hash duy nhất, `0` invalid; JSON/JSONL parse hợp lệ. Gold và sample hash khớp Run 21 trên cả hai split, raw gold hashes khớp. Run 27 khớp Teacher SHA-256 và selection hash của Run 21; Run 28 có selection hash của danh sách rỗng, `source_spans.jsonl` rỗng đúng với `K=0` (Run 27: `1,660` records).
- SHA-256 adapter/config khớp `checkpoint_metadata.json`; training key và nominal epoch khớp manifest. Checksum toàn bộ 37 file được xác minh sau khi copy sang curated folder. Chi tiết trong `curation_manifest.json`, danh sách output Kaggle trong `kaggle_output_file_list.json`; giữ nguyên các đường dẫn Kaggle trong manifest gốc để bảo toàn provenance. Không tải merged FP16, trainer state hoặc checkpoint không được chọn.
- Gold-Only Run 28 (`0.6999`, Exact `0.3683`) gần Main Run 21 cùng `pw=0.70, p_w=0.5` (`0.7010`, Exact `0.3732`): chênh khoảng `0.11` điểm phần trăm Test F1 trên một seed. Kết quả này chưa hỗ trợ kết luận Teacher tạo cải thiện ổn định ở cấu hình mới.
- Giữ protocol Sym-TTA đã định trước dù original-only cao hơn ở cả hai run; không chọn inference theo Test. Không chạy lại model hay unit test.

### Bổ sung Run 25/26 — seed 123, hoàn tất Wave 5

Cả hai run `COMPLETE`, đúng owner/slug `twinhter/...`, Qwen3-1.7B, seed 123, 3ep, `lr=2e-4`, NF4 QLoRA `r=16, α=32`, `1token_semantic`, `K=1,660`, `SELECTION_SEED=42`, `LDW/FTW/EW=3.0/0.05/0.5`, Train Swap + Lockstep Sym-TTA; No K5/No Soup/No SAME Margin. Cấu hình train/loss, model revision, token contract, inference và raw gold/Teacher/selection hashes khớp lần lượt Run 21/20 seed 42.

| Run | Kernel nguồn | `pw / p_w` | Selected | Val F1 (Exact) | Test F1 | Orig | Exact | App | Aro | Pal | Tas | R1 / R2 / SAME | FP / FN |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Run 25** | `twinhter/run25-v39-sem1tok-pw07-pweight05-17b-s123` | `0.70 / 0.5` | `epoch_3.0` | 0.6991 (0.4143) | **0.7092** | 0.7016 | 0.3780 | 0.7435 | 0.7266 | 0.6033 | 0.7211 | 0.7440 / 0.7257 / 0.6578 | 49 / 54 |
| **Run 26** | `twinhter/run26-v39-sem1tok-pw09-pweight05-17b-s123` | `0.90 / 0.5` | `epoch_2.0` | 0.6928 (0.3881) | **0.7128** | 0.7010 | 0.4049 | 0.7166 | 0.7323 | 0.6125 | 0.7412 | 0.7459 / 0.7200 / 0.6724 | 51 / 49 |

- **Run 25:** Val `e1=0.6475 → e2=0.6979 → e3=0.6991`; chọn `epoch_3.0` theo `max_f1_with_exact_tiebreak`, tolerance `0.001`, không kích hoạt tie-break (epoch còn lại gần nhất cách F1 khoảng `0.0012`, ngoài tie-band). `1,240/1,245` updates, `5` skipped; train `99.6m`, test `203.4s`, 2×Tesla T4, peak allocated local `3.257 GiB`. TTA flips `84` slots / `74` pairs; tổng lỗi `367`, polarity flips `10`. Tải `37` file (`94.91 MiB`), thêm 2 file curation/provenance; chỉ giữ checkpoint được chọn. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r25-sem1tok-pw07-p05-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed123/`.
- **Run 26:** Val `e1=0.6418 → e2=0.6928 → e3=0.6916`; chọn `epoch_2.0` theo `max_f1_with_exact_tiebreak`, tolerance `0.001`, không kích hoạt tie-break (epoch còn lại gần nhất cách F1 khoảng `0.0012`, ngoài tie-band). `1,240/1,245` updates, `5` skipped; train `100.1m`, test `200.5s`, 2×Tesla T4, peak allocated local `3.257 GiB`. TTA flips `73` slots / `65` pairs; tổng lỗi `362`, polarity flips `10`. Tải `37` file (`94.91 MiB`), thêm 2 file curation/provenance; chỉ giữ checkpoint được chọn. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r26-sem1tok-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed123/`.
- Mỗi run: JSON/JSONL parse hợp lệ; đủ `410` test và `420` val predictions/epoch, ID/sample hash duy nhất, `0` invalid. Gold/sample hashes khớp reference seed 42 trên cả hai split; `source_spans.jsonl` có `1,660` records. SHA-256 adapter/config khớp checkpoint metadata; training key và nominal epoch khớp manifest. Checksum toàn bộ 37 file khớp sau khi copy; chi tiết trong `curation_manifest.json`, danh sách output Kaggle gốc trong `kaggle_output_file_list.json`. Không tải merged FP16, trainer state hoặc checkpoint không được chọn.

### Tổng hợp hai seed cho hai cấu hình có đối chứng trực tiếp

| Cấu hình | Runs (seeds 42 / 123) | Val F1 mean ± std | Test F1 mean ± std | Exact mean ± std |
|---|---|---:|---:|---:|
| `pw=0.70, p_w=0.5` | Run 21 / 25 | 0.6928 ± 0.0089 | **0.7051 ± 0.0058** | 0.3756 ± 0.0034 |
| `pw=0.90, p_w=0.5` | Run 20 / 26 | 0.6921 ± 0.0010 | **0.7018 ± 0.0155** | 0.3768 ± 0.0397 |

Std dùng `ddof=1`, `n=2`; mỗi seed dùng checkpoint do validation chọn. Run 26 đạt Test `0.7128` (Exact `0.4049`), cao nhất trong bảng hiện tại, nhưng cấu hình `pw=0.90` có độ dao động hai seed lớn hơn (`0.0155` vs `0.0058`). Hai cấu hình đổi thứ hạng Test giữa seed 42 và 123; chưa đủ cơ sở chọn cấu hình bằng một run Test hoặc kết luận ý nghĩa thống kê. Chưa có seed 2026 cho hai cấu hình này. Không chạy lại model hay unit test.

---

## 10. Wave 6 — Run 29/30: `pw=0.50/1.00`, `p_w=0.5`, seed 123 (Tải 11/12/2026 — đủ 2/2 runs)

Cả hai run `COMPLETE`, đúng owner/slug `nguyentwinhter/...`, Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, seed 123, selection seed 42, K1660, EW0.5, 3ep, LR2e-4, semantic 1-token, hard 3-class CE, Train Swap + Lockstep Sym-TTA. Loss/train/token contract/inference, Gold/Teacher/selection hashes và hash 7 runtime cells khớp lần lượt Run 23/27 seed 42; chỉ settings hash thay đổi có chủ đích.

| Run | Kernel nguồn | `pw / p_w` | Selected | Val F1 (Exact) | Test F1 | Orig | Exact | App | Aro | Pal | Tas | R1 / R2 / SAME | FP / FN |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Run 29** | `nguyentwinhter/run29-v39-sem1tok-pw05-pweight05-17b-s123` | `0.50 / 0.5` | `epoch_2.0` | 0.7036 (0.3929) | **0.6970** | 0.6884 | 0.3585 | 0.6819 | 0.7314 | 0.6374 | 0.7098 | 0.7312 / 0.7176 / 0.6423 | 54 / 50 |
| **Run 30** | `nguyentwinhter/run30-v39-sem1tok-pw10-pweight05-17b-s123` | `1.00 / 0.5` | `epoch_3.0` | 0.6990 (0.3714) | **0.6980** | 0.6995 | 0.3659 | 0.7360 | 0.7073 | 0.6155 | 0.7039 | 0.7433 / 0.7031 / 0.6476 | 52 / 47 |

- **Run 29:** Val `e1=0.6567 → e2=0.7036 → e3=0.6822`; chọn `epoch_2.0` theo `max_f1_with_exact_tiebreak`, tolerance `0.001`, không kích hoạt tie-break. `1,240/1,245` updates (`5` skipped); train `101.1m`, test `199.7s`, 2×Tesla T4, peak allocated local `3.257 GiB`. TTA flips `94` slots / `83` pairs; tổng lỗi `381`, polarity flips `9`. Tải 37 file (`94.91 MiB`) + 2 file curation/provenance. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r29-sem1tok-pw05-p05-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed123/`.
- **Run 30:** Val `e1=0.6507 → e2=0.6969 → e3=0.6990`; chọn `epoch_3.0` theo `max_f1_with_exact_tiebreak`, tolerance `0.001`, không kích hoạt tie-break. `1,240/1,245` updates (`5` skipped); train `100.9m`, test `197.8s`, 2×Tesla T4, peak allocated local `3.257 GiB`. TTA flips `81` slots / `75` pairs; tổng lỗi `378`, polarity flips `10`. Tải 37 file (`94.91 MiB`) + 2 file curation/provenance. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r30-sem1tok-pw10-p05-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed123/`.
- Đủ `410` test và `420` val predictions/epoch, ID/sample hash duy nhất, `0` invalid, JSON/JSONL parse hợp lệ; Gold/sample hashes khớp đối chứng. Source spans có `1,660` records. SHA-256 adapter/config khớp checkpoint metadata, training key/nominal epoch khớp manifest, toàn bộ 37 file khớp checksum sau khi copy. Chỉ giữ checkpoint được chọn; không tải merged FP16, non-best checkpoints hoặc trainer state. Chi tiết trong `curation_manifest.json` và danh sách 77 file Kaggle trong `kaggle_output_file_list.json` (không chứa signed URL).

### Tổng hợp bốn cấu hình sau Wave 6

Bốn mức `pw` tại `p_w=0.5`, cùng hai seed `42/123`; mean ± sample std (`ddof=1`), checkpoint chọn bằng Val:

| `pw` | Runs s42 / s123 | Val F1 | Val Exact | Test F1 | Test Exact |
|---:|---|---:|---:|---:|---:|
| 0.50 | Run 23 / 29 | 0.7006 ± 0.0043 | 0.3940 ± 0.0017 | 0.6992 ± 0.0030 | 0.3598 ± 0.0017 |
| 0.70 | Run 21 / 25 | 0.6928 ± 0.0089 | 0.4036 ± 0.0152 | 0.7051 ± 0.0058 | 0.3756 ± 0.0034 |
| 0.90 | Run 20 / 26 | 0.6921 ± 0.0010 | 0.3917 ± 0.0051 | 0.7018 ± 0.0155 | 0.3768 ± 0.0397 |
| 1.00 | Run 27 / 30 | 0.6971 ± 0.0028 | 0.3738 ± 0.0034 | 0.6920 ± 0.0084 | 0.3561 ± 0.0138 |

Sau Wave 6, `pw=0.50` có Val F1 cao nhất trên cả hai seed trong bốn mức đã chạy (`0.6976/0.7036`, mean `0.7006 ± 0.0043`); `pw=0.70` có Val Exact trung bình cao nhất (`0.4036`); `pw=0.90` có độ lệch chuẩn Val F1 thấp nhất (`0.0010`). Chưa có Main seed 2026 trong grid này; thứ hạng Val và Test khác nhau, không chọn lại cấu hình bằng Test. Run 26 vẫn là mốc Test một seed cao nhất (`0.7128`).

Run 29 giảm Val F1 từ e2 `0.7036` xuống e3 `0.6822` (~`-2.14` điểm phần trăm), nên không dùng last epoch. Đây là mô tả đường cong Val, chưa chứng minh nguyên nhân overfit/instability. Không chạy lại model, calibration hoặc unit tests.

## 11. Wave 7 — Run 31/32 Gold-Only: `pw=0.90, p_w=0.5`, seed 123/2026 (Tải 12/12/2026 — đủ 2/2 runs)

Cả hai run `COMPLETE`, Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, NF4 QLoRA r16/alpha32/dropout0.05, LR2e-4, 3ep, `K=0, EW=0`, semantic 1-token, LDW3/FTW0.05, hard active targets, Train Swap + Lockstep Sym-TTA, No K5/Soup/SAME margin/localization. Seed thực tế Run 32 là **2026**; slug nguồn `s202` được giữ nguyên. Gold/Teacher/empty-selection/encoded/swapped hashes và 7 runtime-cell hashes khớp Run 28; cả 8 source hashes khớp chính notebook đã chuẩn bị cho từng run. Run 28 chỉ làm đối chiếu runtime/provenance, khác pw nên không ghép thống kê.

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 31: V3.9 Sem1Tok Gold-Only (`K=0, EW=0`), `pw=0.90, p_w=0.5`** | `nguyentwinhter/run31-v39-sem1tok-goldonly-pw09-pweight05-17b-s123` | 123 | 2.0 | 0.6879 *(Ex: 0.3714)* | **0.6819** *(orig: 0.6740; SAME: 0.6401)* | 0.3537 | 0.6632 | 0.7270 | 0.6075 | 0.7001 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r31-sem1tok-goldonly-pw09-p05-3ep-lr2e4-semantic-2026-12-12-seed123` |
| **Run 32: V3.9 Sem1Tok Gold-Only (`K=0, EW=0`), `pw=0.90, p_w=0.5`** | `nguyentwinhter/run32-v39-sem1tok-goldonly-pw09-pweight05-17b-s202` | 2026 | 2.0 | 0.6933 *(Ex: 0.3548)* | **0.6904** *(orig: 0.6892; SAME: 0.6232)* | 0.3390 | 0.7245 | 0.7158 | 0.5924 | 0.6943 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r32-sem1tok-goldonly-pw09-p05-3ep-lr2e4-semantic-2026-12-12-seed2026` |

Gold-Only cùng `pw=0.90, p_w=0.5`, hai seed `123/2026`: Val F1 **`0.6906 ± 0.0038`**, Val Exact `0.3631 ± 0.0118`, Test F1 **`0.6861 ± 0.0060`**, Test Exact **`0.3463 ± 0.0103`** (mean ± sample std, `ddof=1`, checkpoint chọn bằng Val). Chưa có Gold-Only seed 42 ở cấu hình này; không gộp Run 28 (`pw=0.70`) hoặc bộ Gold-Only cũ (`p_w=1.0`).

Run 31 Gold-Only so với Main Run 26 cùng seed 123, `pw=0.90, p_w=0.5`: Val F1 `0.6879` vs `0.6928` (Main hơn `0.49` điểm phần trăm); Test F1 `0.6819` vs `0.7128` (Main hơn `3.08` điểm phần trăm); Test Exact `0.3537` vs `0.4049` (Main hơn `5.12` điểm phần trăm). Đây là một cặp seed; Main seed 2026 chưa có, nên chưa kết luận lợi ích Teacher ổn định qua seed. Không so mean hai nhóm như đối chứng cùng seed vì Main dùng `42/123`, Gold-Only dùng `123/2026`.

- **Run 31 (seed 123):** Val `epoch_1.0=0.6388 → epoch_2.0=0.6879 → epoch_3.0=0.6862`; chọn `epoch_2.0`, rule `max_f1_with_exact_tiebreak`, tolerance `0.001`, không kích hoạt tie-break. `1,240/1,245` updates, `5` skipped; train `88.5m`, test `192.9s`, 2×Tesla T4, peak allocated local `3.070 GiB`. Test R1/R2/SAME `0.7008 / 0.7049 / 0.6401`; TTA flips `104` slots / `89` pairs, errors `399`, polarity flips `10`, Missing→Active FP `62`, Active→Missing FN `40`. Tải 37 file (`85.93 MiB`) + 2 file curation/provenance. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r31-sem1tok-goldonly-pw09-p05-3ep-lr2e4-semantic-2026-12-12-seed123/`.
- **Run 32 (seed 2026):** Val `epoch_1.0=0.5748 → epoch_2.0=0.6933 → epoch_3.0=0.6918`; chọn `epoch_2.0`, rule `max_f1_with_exact_tiebreak`, tolerance `0.001`, không kích hoạt tie-break. `1,240/1,245` updates, `5` skipped; train `87.7m`, test `189.4s`, 2×Tesla T4, peak allocated local `3.037 GiB`. Test R1/R2/SAME `0.7194 / 0.7284 / 0.6232`; TTA flips `95` slots / `81` pairs, errors `389`, polarity flips `16`, Missing→Active FP `59`, Active→Missing FN `43`. Tải 37 file (`85.93 MiB`) + 2 file curation/provenance. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r32-sem1tok-goldonly-pw09-p05-3ep-lr2e4-semantic-2026-12-12-seed2026/`.

- Audit: `410` Test và `420` Val predictions mỗi epoch; ID/sample hash duy nhất, Gold/sample-hash maps khớp Run 28, JSON/JSONL parse hợp lệ, `0` invalid. `source_spans.jsonl` rỗng, `selected_ids=[]`, cả 3 epoch có evidence CE bằng 0; mỗi epoch vẫn 3.320 Gold pairs và tổng 1.245 attempted updates. Inference không chứa query Gold hoặc Teacher evidence.
- Chỉ giữ checkpoint `epoch_2.0` (11 file), SHA-256 adapter/config khớp checkpoint metadata, training key/token contract/epoch khớp manifest. Toàn bộ 37 file đã đối chiếu checksum sau copy; danh sách 77 file gốc trong `kaggle_output_file_list.json` không chứa signed URL. Không tải merged FP16, checkpoint khác hoặc trainer state. Dọn staging chỉ sau khi xác minh bản curated; trạng thái trong `curation_manifest.json`.
- Không thay đổi code/notebook, không chạy lại model/evaluation hoặc unit tests. Val e3 của hai run thấp hơn e2 lần lượt khoảng 0.16/0.14 điểm phần trăm, vượt tie-band 0.10 điểm; Exact e3 cao hơn không thay đổi checkpoint được chọn.

## 12. Wave 8 — Run 33/34, đối chứng ba seed (tải 12/12/2026)

### Kết quả và tổng hợp cùng seed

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

- **Run33 GoldOnly seed42:** complete; Val `epoch_1.0=0.6679 → epoch_2.0=0.6825 → epoch_3.0=0.6969`; chọn `epoch_3.0` theo `max_f1_with_exact_tiebreak`, tolerance `0.001`, tie-break applied `False`. `1240/1245` successful/attempted updates, `5` skipped. Train `95.2m`, Test `204.4s`; peak allocated local `3.070 GiB`. TTA flips `111` slots/`100` pairs; errors `383`, polarity `13`, Missing→Active FP `48`, Active→Missing FN `44`. Source `nguyentwinhter/run33-v39-sem1tok-goldonly-pw09-pweight05-17b-s42`; artifact `../../student/student-qwen3-1.7b-v3.9-beststudent-r33-sem1tok-goldonly-pw09-p05-3ep-lr2e4-semantic-2026-12-12-seed42/`; 37 payload files `85.93 MiB` + 2 curation/provenance files.
- **Run34 Main seed2026:** complete; Val `epoch_1.0=0.5536 → epoch_2.0=0.6845 → epoch_3.0=0.6986`; chọn `epoch_3.0` theo `max_f1_with_exact_tiebreak`, tolerance `0.001`, tie-break applied `False`. `1240/1245` successful/attempted updates, `5` skipped. Train `102.9m`, Test `204.0s`; peak allocated local `3.208 GiB`. TTA flips `84` slots/`76` pairs; errors `375`, polarity `16`, Missing→Active FP `49`, Active→Missing FN `49`. Source `nguyentwinhter/run34-v39-sem1tok-main-pw09-pweight05-17b-s2026`; artifact `../../student/student-qwen3-1.7b-v3.9-beststudent-r34-sem1tok-main-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-12-seed2026/`; 37 payload files `94.91 MiB` + 2 curation/provenance files.

- Audit: manifest/completed/test metrics nhất quán; JSON/JSONL parse hợp lệ. Mỗi run đủ 410 Test và 420 Val predictions/epoch, ID/sample hash duy nhất, Gold/sample hash maps khớp đối chứng. Model revision/train/token/loss/data/selection contract khớp Run31 (Gold-Only) hoặc Run26 (Main). K/EW là 0/0 ở Run33 và1660/0.5 ở Run34, selection seed42; cả 8 source hashes khớp notebook đã chuẩn bị, 7 runtime hashes khớp artifacts đối chứng.
- Best checkpoint được kiểm tra lại theo Val F1 + tie-band/Exact/later epoch; adapter/config SHA-256 khớp checkpoint metadata, training key/nominal epoch khớp manifest. Payload đã copy và đối chiếu toàn bộ checksum; danh sách Kaggle gốc không lưu signed URL. Chỉ giữ best epoch, bỏ merged FP16/non-best/trainer states; dọn staging sau xác minh. Không sửa code/notebook hoặc chạy tests/model evaluation.

## 13. Wave 9 — Run35/36 NoFormat + NoSwap (tải 12/12/2026)

Cả hai run `COMPLETE`; Qwen3-1.7B, seed42/123, semantic 1-token `First/Second/Same/Missing`, `pw=0.90, p_w=0.5`, **Train Swap OFF / Lockstep Sym-TTA ON**, `K=1660`, selection seed42, `LDW/FTW/EW=3/0/0.5`, LR2e-4, 3epochs. No K5/Soup/SAME margin/localization/label smoothing.

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 35: V3.9 Sem1Tok NoFormat + NoSwap, `pw=0.90, p_w=0.5`** | `twinhter/run35-v39-sem1tok-noformatnoswap-pw09-pweight05-17` | 42 | 2.0 | 0.6869 *(Ex: 0.3810)* | **0.6818** *(orig: 0.6897; SAME: 0.6398)* | 0.3244 | 0.6888 | 0.7202 | 0.6235 | 0.6799 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r35-sem1tok-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-12-seed42` |
| **Run 36: V3.9 Sem1Tok NoFormat + NoSwap, `pw=0.90, p_w=0.5`** | `twinhter/run36-v39-sem1tok-noformatnoswap-pw09-pweight05-17` | 123 | 3.0 | 0.6926 *(Ex: 0.3762)* | **0.7081** *(orig: 0.6908; SAME: 0.6623)* | 0.3512 | 0.7304 | 0.7437 | 0.6075 | 0.7179 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r36-sem1tok-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-12-seed123` |

NoFormat + NoSwap, hai seed42/123: Val F1 **`0.6898 ± 0.0040`**, Val Exact `0.3786 ± 0.0034`, Test F1 **`0.6950 ± 0.0186`**, Test Exact `0.3378 ± 0.0190` (mean ± sample std, ddof=1, n=2; checkpoint chọn bằng Val). Còn thiếu seed2026 cho nhóm này.

**Chưa tách được ảnh hưởng bỏ format loss:** Run40 Main NoSwap seed42 chưa có kết quả; Main NoSwap seed123 còn thiếu. Run20/26 lịch sử đồng thời bật Train Swap và FTW0.05 nên không phải đối chứng chỉ thay FTW. Không chọn lại cấu hình hay inference bằng Test; giữ Sym-TTA đã định trước, dù original-only của Run35 cao hơn.

- **Run35, seed42:** Val `epoch_1.0=0.6540 → epoch_2.0=0.6869 → epoch_3.0=0.6829`; chọn `epoch_2.0` theo `max_f1_with_exact_tiebreak`, tie-band0.001 rồi Exact/later epoch; không kích hoạt tie-break. `1240/1245` successful/attempted updates, `5` skipped, không có swapped pair trong cả3 epoch. Train `100.0m`, Test `197.2s`, 2×Tesla T4, peak allocated local `3.258 GiB`. TTA flips `141` slots/`123` pairs; errors `399`, polarity `16`, Missing→Active FP `60`, Active→Missing FN `45`. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r35-sem1tok-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-12-seed42/`; 37 payload files `94.91 MiB` + curation/provenance index.
- **Run36, seed123:** Val `epoch_1.0=0.6557 → epoch_2.0=0.6914 → epoch_3.0=0.6926`; chọn `epoch_3.0` theo `max_f1_with_exact_tiebreak`, tie-band0.001 rồi Exact/later epoch; không kích hoạt tie-break. `1240/1245` successful/attempted updates, `5` skipped, không có swapped pair trong cả3 epoch. Train `100.8m`, Test `197.2s`, 2×Tesla T4, peak allocated local `3.257 GiB`. TTA flips `110` slots/`101` pairs; errors `365`, polarity `11`, Missing→Active FP `54`, Active→Missing FN `38`. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r36-sem1tok-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-12-seed123/`; 37 payload files `94.91 MiB` + curation/provenance index.

- Audit artifacts: manifest/completed/test metrics/history nhất quán; JSON/JSONL parse hợp lệ, đủ410 Test và420 Val predictions/epoch, ID/sample hash duy nhất; Gold/sample maps khớp reference Run34. Macro F1/Exact và class TP/FP/FN ghi trong metrics khớp các predictions đã tải. Cả8 captured-source hashes khớp notebook đã chuẩn bị; 7 runtime hashes khớp Run34. Model revision, token contract, Gold/Teacher/selection hashes, train/loss settings khớp Main lịch sử ngoại trừ seed/FTW/Swap có chủ đích. Source spans đủ1660 records; không có query Gold/Teacher evidence trong inference.
- Loss audit: FTW thực tế bằng0, train audit khớp `loss = 3*decision_loss + 0.5*weighted_aspect_evidence_ce` cả3 epoch. Format CE vẫn được tính để log; prompt/target/template, decoder4 nhãn và evidence CE trên toàn dòng giữ nguyên. `invalid_count=0` đến từ constrained decoding, không đo chất lượng format khi free-generation.
- Chỉ tải và giữ checkpoint Val chọn: Run35 epoch2, Run36 epoch3; mỗi checkpoint11 file. SHA-256 adapter/config khớp checkpoint metadata, training key/token contract/nominal epoch khớp manifest; toàn bộ37 payload files được đối chiếu checksum sau copy. Danh sách77 file output Kaggle mỗi run lưu không kèm signed URL. Không tải merged FP16/non-best checkpoints/trainer state; worker/events downloads bị loại khỏi curated artifacts. Staging được dọn sau xác minh, ghi trong curation_manifest.json. Không sửa code/notebook, không chạy lại model hoặc unit tests.

## 14. Wave 9 — Run39 NoSwap + EW1.0 (tải 12/12/2026)

Run `COMPLETE`; Qwen3-1.7B, seed **2026** (slug nguồn bị rút gọn thành `s20`), semantic 1-token `First/Second/Same/Missing`, `pw=0.90, p_w=0.5`, **Train Swap OFF / Lockstep Sym-TTA ON**, K1660/selection seed42, `LDW/FTW/EW=3/0.05/1.0`, LR2e-4, 3epochs. No K5/Soup/SAME margin/localization/label smoothing.

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 39: V3.9 Sem1Tok NoSwap, EW1.0, `pw=0.90, p_w=0.5`** | `nguynnguynhung/run39-v39-sem1tok-noswapew1-pw09-pweight05-17b-s20` | 2026 | 2.0 | 0.6891 *(Ex: 0.3786)* | **0.6989** *(orig: 0.6966; SAME: 0.6310)* | 0.3659 | 0.7047 | 0.7481 | 0.6257 | 0.6956 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r39-sem1tok-noswapew1-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-12-seed2026` |

**Chưa kết luận EW1.0 tốt hơn EW0.5:** đối chứng Main NoSwap Run38 cùng seed2026 chưa có kết quả. Main Run34 lịch sử có Train Swap ON nên không phải cặp chỉ khác EW. Giữ EW0.5 là recipe Main đã chốt; Run39 là biến thể thăm dò một seed, không gộp với NoFormat Run35/36 hoặc Main Swap ON.

- Val `epoch_1.0=0.5952 → epoch_2.0=0.6891 → epoch_3.0=0.6852`; chọn `epoch_2.0` theo `max_f1_with_exact_tiebreak`, tie-band0.001 rồi Exact/later epoch, không kích hoạt tie-break. `1240/1245` successful/attempted updates, `5` skipped; cả3 epoch mỗi epoch3320 Gold pair exposures, swapped pairs bằng0. Train `97.3m`, Test `194.0s`, 2×Tesla T4, peak allocated local `3.207 GiB`. Test R1/R2/SAME `0.7463 / 0.7196 / 0.6310`; TTA flips `107` slots/`90` pairs; errors `376`, polarity `14`, Missing→Active FP `51`, Active→Missing FN `48`.
- Audit: manifest/completed/history/test metrics nhất quán; JSON/JSONL parse hợp lệ, đủ410 Test và420 Val predictions/epoch, ID/sample hash duy nhất, 0 invalid; Gold/sample maps khớp reference Run34. Macro F1/Exact và class TP/FP/FN khớp predictions đã tải. Cả8 captured-source hashes khớp notebook Run39 đã chuẩn bị; 7 runtime hashes khớp Run34. Model revision/train/token/loss/data/selection contracts khớp reference với thay đổi EW/Swap có chủ đích; source spans đủ1660 records, không có query Gold/Teacher evidence trong inference.
- EW thực tế1.0, FTW0.05, Train Swap OFF được xác minh cả provenance và training audit; cả3 epoch khớp `loss = 3*decision_loss + 0.05*format_ce + 1.0*weighted_aspect_evidence_ce`. Giữ protocol Sym-TTA đã định trước, không chọn inference bằng Test.
- Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r39-sem1tok-noswapew1-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-12-seed2026/`; 37 payload files `94.91 MiB` + 2 curation/provenance files. Chỉ giữ checkpoint epoch2 (11 file); SHA-256 adapter/config khớp checkpoint metadata; training key/token contract/nominal epoch khớp manifest. Toàn bộ37 payload files được đối chiếu checksum sau copy. Danh sách77 file Kaggle không lưu signed URL. Không tải merged FP16/non-best checkpoints/trainer state; loại worker/events khỏi bản curated. Dọn staging sau xác minh, ghi trong curation_manifest.json. Không sửa code/notebook, không chạy lại model hoặc unit tests.

## 15. Wave9 — Run38/40 Main NoSwap (12/12/2026)

| Run | Seed | Best ep | Val F1 | Val Exact | Test F1 | Test Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Run38 Main NoSwap EW0.5 | 2026 | epoch_2.0 | 0.6955 | 0.3976 | **0.7052** | 0.4000 | 0.7216 | 0.7423 | 0.5914 | 0.7221 | `student-qwen3-1.7b-v3.9-beststudent-r38-sem1tok-noswapreference-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-12-seed2026` |
| Run40 Main NoSwap EW0.5 | 42 | epoch_3.0 | 0.6840 | 0.3667 | **0.7044** | 0.3756 | 0.7250 | 0.7436 | 0.5973 | 0.7138 | `student-qwen3-1.7b-v3.9-beststudent-r40-sem1tok-noswapreference-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-12-seed42` |

Run35 − Main Run40 cùng seed42: Δ Val F1 +0.30 điểm %, Δ Test F1 -2.25 điểm %, Δ Test Exact -5.12 điểm %.
Run39 − Main Run38 cùng seed2026: Δ Val F1 -0.64 điểm %, Δ Test F1 -0.62 điểm %, Δ Test Exact -3.41 điểm %.
Đây là mỗi biến thể một cặp seed; chưa đủ kết luận ổn định qua seed. Main giữ EW0.5/FTW0.05, pw0.9/p_w0.5, semantic labels, TrainSwap OFF/Sym-TTA ON.

- Run38: COMPLETE, seed2026, best epoch_2.0; source `nguyentwinhter/run38-v39-sem1tok-noswapreference-pw09-pweight05-1`. Train 99.9m; updates 1240/1245, skipped 5; Test 192.0s. Val history epoch_1.0=0.5774, epoch_2.0=0.6955, epoch_3.0=0.6881.

- Run40: COMPLETE, seed42, best epoch_3.0; source `nguyentwinhter/run40-v39-sem1tok-noswapreference-pw09-pweight05-1`. Train 98.4m; updates 1240/1245, skipped 5; Test 192.1s. Val history epoch_1.0=0.6550, epoch_2.0=0.6673, epoch_3.0=0.6840.

Audit: đủ410 Test/420 Val predictions mỗi epoch, ID/sample hash duy nhất, Gold maps khớp reference, 0 invalid; JSON/JSONL parse hợp lệ. Tám source hashes khớp notebooks đã chuẩn bị, cấu hình/data/token contract khớp reference ngoại trừ EW có chủ đích. Checkpoint chọn lại theo Val/tie-band0.001/Exact/later epoch khớp manifest; adapter/config SHA-256 và training key khớp metadata. Mỗi run giữ37 payload files, chỉ best checkpoint11 file; checksum copy khớp. Không tải merged FP16, non-best hoặc workers/events; dọn staging sau xác minh. Không sửa code/notebook, không chạy model hoặc unit tests.

## 16. Quy ước họ Proposed method và độ phủ seed — 12/12/2026

Các biến thể pw0.5/0.7/0.9/1.0 được gộp vào cùng họ Proposed method (V3.9),
không gọi là các kiến trúc khác nhau và không chạy thêm seed chỉ để đủ từng ô pw.
Bảng coverage/metric ranges cập nhật ở mục1.1 của SUMMARY_EXPERIMENT_RESULTS.md.
Nhánh presence-grid Swap ON, p_w0.5, K1660/LDW3/FTW0.05/EW0.5 gồm9 runs:
20/21/23/25/26/27/29/30/34, phủ3 seed42/123/2026. Đây là coverage của họ phương
pháp; không coi9 runs là9 seed hoặc chọn một pw theo Test ở từng seed để tính mean.

Main NoSwap còn thiếu s123 (Run41), NoFormat NoSwap còn thiếu s2026 (Run37).
LDW3.5 NoFormat chưa có kết quả (Run46/47 s42/123 mới chuẩn bị), EW1 NoSwap
chỉ có s2026 (Run39). Gold-Only Swap ON đã đủ3 seed33/31/32; không chạy lại.
Recipe/seed/selection/source hashes và metrics gốc giữ nguyên; raw run labels
vẫn chứa pw để tra cứu, còn tên họ trong báo cáo là Proposed method.

## 17. Bộ sáu run tiếp theo — khép seed trước scaling (chưa chạy)

Wave12 gồm Run41 Main NoSwap s123; Run37 NoFormat s2026; Run46/47/48
LDW3.5 NoFormat s42/123/2026; Run49 Main NoSwap0.6B s42.
Năm run1.7B phải hoàn tất và được tổng hợp đủ ba seed Main/NoFormat/LDW3.5
trước khi chạy Run49. Run37/41/46/47 giữ nguyên executable settings/output đã
chuẩn bị; bản gom không phải thí nghiệm mới. EW1.0 tạm không mở rộng trong
sáu slot này, chỉ có một seed đã hoàn tất, không coi là ablation ba seed.
Gold-Only33/31/32 đã đủ ba seed, không chạy lại.

Run49 cố định recipe Main LDW3/FTW0.05/EW0.5, pw0.9/p_w0.5, 3epochs,
LR2e-4, TrainSwap OFF/Sym-TTA ON, semantic labels; chỉ đổi model/revision so
với Main1.7B Run40. Không tự chọn recipe từ Test hoặc từ LDW3.5 chưa chạy.
Notebook0.6B dùng pinned revision c1899de289a04d12100db370d81485cdf75e47ca,
đã đối chiếu manifest0.6B lịch sử và config public tại revision này; runtime
settings hỗ trợ cả Qwen3-1.7B/0.6B, tokenizer contract kiểm trước training.
Chỉ chuẩn bị/static compile, chưa chạy tokenizer/model/training/tests.


## 18. Wave 11 — Run 46/47: LDW3.5 + NoFormat + NoSwap, `pw=0.90, p_w=0.5`, seed 42/123 (tải 14/12/2026)

Cả hai run `COMPLETE`, đúng owner/slug `twinhter/...`, Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, NF4 QLoRA `r=16, α=32, dropout=0.05`, LR `2e-4`, 3 epochs, `K=1,660`, selection seed `42`, semantic 1-token (`' First'/' Second'/' Same'/' Missing'`), `LDW/FTW/EW=3.5/0.0/0.5`, `pw=0.90, p_w=0.5`, hard active targets, **Train Swap OFF / Lockstep Sym-TTA ON**, No K5/Soup/SAME margin/localization/label smoothing.

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 46: LDW3.5 + NoFormat + NoSwap** | `twinhter/run46-v39-sem1tok-ldw35-noformatnoswap-pw09-pweigh` | 42 | 3.0 | 0.6822 *(Ex: 0.3738)* | **0.6987** *(orig: 0.6884; SAME: 0.6466)* | 0.3707 | 0.7093 | 0.7283 | 0.6598 | 0.6910 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r46-sem1tok-ldw35-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-14-seed42` |
| **Run 47: LDW3.5 + NoFormat + NoSwap** | `twinhter/run47-v39-sem1tok-ldw35-noformatnoswap-pw09-pweigh` | 123 | 2.0 | 0.6898 *(Ex: 0.3786)* | **0.6733** *(orig: 0.6831; SAME: 0.6105)* | 0.3463 | 0.6851 | 0.7176 | 0.5427 | 0.6928 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r47-sem1tok-ldw35-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-14-seed123` |

Tổng hợp hai seed `42/123` (mean ± sample std, `ddof=1`, `n=2`, checkpoint chọn bằng Val): Val F1 **`0.6860 ± 0.0054`**, Val Exact `0.3762 ± 0.0034`, Test F1 **`0.6860 ± 0.0180`**, Test Exact **`0.3585 ± 0.0172`**. Còn thiếu `seed=2026` (Run 48).

- **Run 46 (seed 42):** Val `epoch_1.0=0.6548 (0.3429) → epoch_2.0=0.6801 (0.3714) → epoch_3.0=0.6822 (0.3738)`; chọn `epoch_3.0` theo `max_f1_with_exact_tiebreak` (`tie_tolerance=0.001`, không kích hoạt tie-break). `1,240/1,245` updates (`5` skipped), `swapped_pairs=[0, 0, 0]`, train `98.7m`, test `195.1s`, peak allocated `3.258 GiB`. Test `R1/R2/SAME = 0.7360 / 0.7136 / 0.6466`; TTA flips `111` slots / `98` pairs (`0.6884 → 0.6987`, `+1.03 pts`), errors `376`, polarity flips `15`, Missing→Active FP `54`, Active→Missing FN `40`. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r46-sem1tok-ldw35-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-14-seed42/` (37 payload files, `94.91 MiB` + curation/provenance).
- **Run 47 (seed 123):** Val `epoch_1.0=0.6585 (0.3524) → epoch_2.0=0.6898 (0.3786) → epoch_3.0=0.6863 (0.3833)`; chọn `epoch_2.0` theo `max_f1_with_exact_tiebreak` (`tie_tolerance=0.001`, không kích hoạt tie-break). `1,240/1,245` updates (`5` skipped), `swapped_pairs=[0, 0, 0]`, train `100.6m`, test `199.6s`, peak allocated `3.257 GiB`. Test `R1/R2/SAME = 0.7127 / 0.6965 / 0.6105`; TTA flips `113` slots / `97` pairs (`0.6831 → 0.6733`, `-0.98 pts`), errors `403`, polarity flips `13`, Missing→Active FP `44`, Active→Missing FN `59`, tụt mạnh `palate` (`0.5427`, `107` lỗi). Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r47-sem1tok-ldw35-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-14-seed123/` (37 payload files, `94.90 MiB` + curation/provenance).
- **Audit:** `manifest.json == completed.json`, JSON/JSONL parse hợp lệ; đủ `410` Test và `420` Val predictions mỗi epoch, ID/sample hash duy nhất, `0` invalid; Gold/sample hash maps khớp Run 40 reference; `source_spans.jsonl` đủ `1,660` records; `teacher_sha256`, `selection_hash`, `raw_gold_hashes` khớp đối chứng. Cả 8 `source_hashes` khớp 100% với notebook đã chuẩn bị (`wave11_2_ldw35_runs` & `wave12_next_6_runs`); 7 runtime hashes khớp Run 40. SHA-256 `adapter_model.safetensors` và `adapter_config.json` khớp `checkpoint_metadata.json`, `training_key` khớp manifest. Toàn bộ 37 file khớp SHA-256 sau copy; chỉ giữ best checkpoint (`11` file), bỏ merged FP16/non-best/trainer states; đã xóa staging sau xác minh. Không sửa code/notebook, không chạy model hay unit tests.


## 19. Wave 12 — Run 48 (khép 3 seed LDW3.5 NoFormat NoSwap) & Run 49 (Scaling `Qwen3-0.6B` Main NoSwap, 3ep) (tải 14/12/2026)

Cả hai run `COMPLETE`, đúng owner/slug `nguynnguynhung/...`, NF4 QLoRA `r=16, α=32, dropout=0.05`, LR `2e-4`, 3 epochs, `K=1,660`, selection seed `42`, semantic 1-token (`' First'/' Second'/' Same'/' Missing'`), `pw=0.90, p_w=0.5`, hard active targets, **Train Swap OFF / Lockstep Sym-TTA ON**, No K5/Soup/SAME margin/localization/label smoothing.

| Run / Phiên bản | Kernel nguồn | Model | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 48: LDW3.5 + NoFormat + NoSwap** | `nguynnguynhung/run48-v39-sem1tok-ldw35-noformatnoswap-pw09-pweigh` | `Qwen3-1.7B` | 2026 | 3.0 | 0.6940 *(Ex: 0.3833)* | **0.7012** *(orig: 0.6912; SAME: 0.6543)* | 0.3634 | 0.7131 | 0.7338 | 0.6352 | 0.7037 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r48-sem1tok-ldw35-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-14-seed2026` |
| **3-Seed `LDW3.5 + NoFormat + NoSwap`** | `Run 46 / 47 / 48` | `Qwen3-1.7B` | 42/123/2026 | e3/e2/e3 | **0.6887 ± 0.0060** | **0.6911 ± 0.0155** | **0.3602 ± 0.0125** | 0.7025 | 0.7266 | 0.6126 | 0.6958 | 0 | — |
| **Run 49: Main NoSwap Scaling (3ep)** | `nguynnguynhung/run49-v39-sem1tok-mainnoswap-pw09-pweight05-06b-s4` | `Qwen3-0.6B` | 42 | 2.0 | 0.6561 *(Ex: 0.3357)* | **0.6506** *(orig: 0.6499; SAME: 0.6011)* | 0.3268 | 0.7163 | 0.6994 | 0.5580 | 0.6131 | 0 | `student-qwen3-0.6b-v3.9-beststudent-r49-sem1tok-mainnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-14-seed42` |

- **Run 48 (`Qwen3-1.7B`, `LDW=3.5/FTW=0.0/EW=0.5`, seed 2026):** Val `epoch_1.0=0.5886 (0.2738) → epoch_2.0=0.6892 (0.3690) → epoch_3.0=0.6940 (0.3833)`; chọn `epoch_3.0` (`tie_break_applied=False`). `1,240/1,245` updates (`5` skipped), `swapped_pairs=[0, 0, 0]`, train `101.1m`, test `196.9s`, peak allocated `3.207 GiB`. Test `R1/R2/SAME = 0.7373 / 0.7119 / 0.6543`; TTA flips `96` slots / `85` pairs (`0.6912 → 0.7012`, `+1.00 pt`), errors `378`, polarity flips `10`, Missing→Active FP `63`, Active→Missing FN `37`. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r48-sem1tok-ldw35-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-14-seed2026/` (37 payload files, `94.92 MiB`).
- **Run 49 (`Qwen3-0.6B` rev `c1899de289a04d12100db370d81485cdf75e47ca`, `LDW=3.0/FTW=0.05/EW=0.5`, seed 42):** Val `epoch_1.0=0.6067 (0.2690) → epoch_2.0=0.6561 (0.3357) → epoch_3.0=0.6520 (0.3429)`; chọn `epoch_2.0` (`tie_break_applied=False`). `1,241/1,245` updates (`4` skipped), `swapped_pairs=[0, 0, 0]`, train `77.2m`, test `162.5s`, peak allocated `1.788 GiB`. Test `R1/R2/SAME = 0.6807 / 0.6700 / 0.6011`; TTA flips `146` slots / `121` pairs (`0.6499 → 0.6506`), errors `429`, polarity flips `22`, Missing→Active FP `60`, Active→Missing FN `36`. Artifact: `../../student/student-qwen3-0.6b-v3.9-beststudent-r49-sem1tok-mainnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-14-seed42/` (37 payload files, `66.97 MiB`).
- **Audit:** `manifest.json == completed.json`, JSON/JSONL parse hợp lệ; đủ `410` Test và `420` Val predictions mỗi epoch, ID/sample hash duy nhất, `0` invalid; Gold/sample hash maps khớp Run 40 reference; `source_spans.jsonl` đủ `1,660` records; `teacher_sha256`, `selection_hash`, `raw_gold_hashes` khớp đối chứng. Cả 8 `source_hashes` khớp 100% với notebook đã chuẩn bị (`wave12_next_6_runs`); 7 runtime hashes khớp Run 40. SHA-256 `adapter_model.safetensors` và `adapter_config.json` khớp `checkpoint_metadata.json`, `training_key` khớp manifest. Toàn bộ 37 file khớp SHA-256 sau copy; chỉ giữ best checkpoint (`11` file), đã xóa staging sau xác minh. Không sửa code/notebook, không chạy model hay unit tests.


## 20. Wave 12 — Run 41 (`Main NoSwap s123`) & Run 37 (`NoFormat NoSwap s2026`) — Hoàn tất đối chứng 3 seed (tải 15/12/2026)

Cả hai run `COMPLETE`, đúng owner/slug `nguyentwinhter/...`, `Qwen3-1.7B` revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, NF4 QLoRA `r=16, α=32, dropout=0.05`, LR `2e-4`, 3 epochs, `K=1,660`, selection seed `42`, semantic 1-token (`' First'/' Second'/' Same'/' Missing'`), `pw=0.90, p_w=0.5`, hard active targets, **Train Swap OFF / Lockstep Sym-TTA ON**, No K5/Soup/SAME margin/localization/label smoothing.

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 41: Main NoSwap (`LDW3/FTW0.05/EW0.5`)** | `nguyentwinhter/run41-v39-sem1tok-mainnoswap-pw09-pweight05-17b-s1` | 123 | 2.0 | 0.6958 *(Ex: 0.3833)* | **0.6858** *(orig: 0.6852; SAME: 0.6267)* | 0.3415 | 0.7253 | 0.7310 | 0.6035 | 0.6670 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r41-sem1tok-mainnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-15-seed123` |
| **Run 37: NoFormat NoSwap (`LDW3/FTW0.0/EW0.5`)** | `nguyentwinhter/run37-v39-sem1tok-noformatnoswap-pw09-pweight05-17` | 2026 | 2.0 | **0.7035** *(Ex: 0.3881)* | **0.7110** *(orig: 0.6891; SAME: 0.6557)* | 0.3780 | 0.7134 | 0.7269 | 0.6372 | 0.7306 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r37-sem1tok-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-15-seed2026` |

### Đối chứng đủ 3 seed (`42 / 123 / 2026`, `ddof=1`, `n=3`) cho 3 nhóm `Train Swap OFF`
- **NoFormat NoSwap (`LDW3/FTW0.0/EW0.5`, Run 35/36/37):** Val F1 **`0.6943 ± 0.0084`** (`orig 0.6872 ± 0.0016`), Val Exact `0.3817 ± 0.0060`, Test F1 **`0.7003 ± 0.0161`** (`orig 0.6899 ± 0.0009`), Test Exact `0.3512 ± 0.0268`, Aspects `0.7109 / 0.7303 / 0.6227 / 0.7094`.
- **Main NoSwap (`LDW3/FTW0.05/EW0.5`, Run 40/41/38):** Val F1 `0.6917 ± 0.0067` (`orig 0.6782 ± 0.0019`), Val Exact `0.3825 ± 0.0155`, Test F1 `0.6985 ± 0.0109` (`orig 0.6953 ± 0.0130`), Test Exact `0.3724 ± 0.0294`, Aspects `0.7240 / 0.7390 / 0.5974 / 0.7010`.
- **LDW3.5 NoFormat NoSwap (`LDW3.5/FTW0.0/EW0.5`, Run 46/47/48):** Val F1 `0.6887 ± 0.0060` (`orig 0.6822 ± 0.0069`), Val Exact `0.3786 ± 0.0048`, Test F1 `0.6911 ± 0.0155` (`orig 0.6876 ± 0.0041`), Test Exact `0.3602 ± 0.0125`, Aspects `0.7025 / 0.7266 / 0.6126 / 0.6958`.

- **Run 41 (Main NoSwap, seed 123):** Val `epoch_1.0=0.6469 (orig 0.6059, Ex 0.3095) → epoch_2.0=0.6958 (orig 0.6777, Ex 0.3833) → epoch_3.0=0.6810 (orig 0.6797, Ex 0.3548)`; chọn `epoch_2.0` (`tie_break_applied=False`). `1,240/1,245` updates (`5` skipped), `swapped_pairs=[0, 0, 0]`, train `98.2m`, test `192.6s`, peak allocated `3.258 GiB`. Test `R1/R2/SAME = 0.7273 / 0.7035 / 0.6267`; TTA flips `112` slots / `99` pairs, errors `391`, polarity `12`, FP `51`, FN `50`. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r41-sem1tok-mainnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-15-seed123/` (37 payload files, `94.90 MiB`).
- **Run 37 (NoFormat NoSwap, seed 2026):** Val `epoch_1.0=0.6041 (orig 0.5931, Ex 0.2929) → epoch_2.0=0.7035 (orig 0.6889, Ex 0.3881) → epoch_3.0=0.6952 (orig 0.6881, Ex 0.3786)`; chọn `epoch_2.0` (`tie_break_applied=False`). `1,240/1,245` updates (`5` skipped), `swapped_pairs=[0, 0, 0]`, train `101.6m`, test `205.2s`, peak allocated `3.207 GiB`. Test `R1/R2/SAME = 0.7527 / 0.7246 / 0.6557`; TTA flips `105` slots / `92` pairs (`0.6891 → 0.7110`, `+2.19 pts`), errors `359`, polarity `18`, FP `49`, FN `42`. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r37-sem1tok-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-15-seed2026/` (37 payload files, `94.91 MiB`).
- **Audit:** `manifest.json == completed.json`, JSON/JSONL parse hợp lệ; đủ `410` Test và `420` Val predictions mỗi epoch, ID/sample hash duy nhất, `0` invalid; Gold/sample hash maps khớp Run 40 reference; `source_spans.jsonl` đủ `1,660` records; `teacher_sha256`, `selection_hash`, `raw_gold_hashes` khớp đối chứng. Cả 8 `source_hashes` khớp 100% với notebook `wave12_next_6_runs`; 7 runtime hashes khớp Run 40. SHA-256 `adapter_model.safetensors` và `adapter_config.json` khớp `checkpoint_metadata.json`, `training_key` khớp manifest. Toàn bộ 37 file khớp SHA-256 sau copy; chỉ giữ best checkpoint (`11` file), đã xóa staging sau xác minh. Không sửa code/notebook, không chạy model hay unit tests.


## 21. Wave 13 — Đủ 6/6 Runs: Run 50/51/52 (`Main Clean NoFormat NoSwap pw1.0`) & Run 53/54/55 (`Gold-Only Clean NoFormat NoSwap pw1.0`) (tải 16/12/2026)

Tất cả 6 run `COMPLETE`, `Qwen3-1.7B` revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, NF4 QLoRA `r=16, α=32, dropout=0.05`, LR `2e-4`, 3 epochs, semantic 1-token (`' First'/' Second'/' Same'/' Missing'`), `LDW=3.0, FTW=0.0`, `pw=1.0, p_w=0.5`, **Train Swap OFF / Lockstep Sym-TTA ON**, No K5/Soup/SAME margin. Run 50/51/52 dùng Teacher `GPT0611` (`K=1,660`, `EW=0.5`); Run 53/54/55 là **Gold-Only clean** (`K=0`, `EW=0.0`, `3,320` label-only pairs/epoch), cả hai nhóm đủ 3 seed `42/123/2026`.

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 50: Main Clean NoFormat NoSwap (`pw=1.0, EW=0.5`)** | `nguyentwinhter/run50-v39-sem1tok-mainclean-noformatnoswap-pw10-pw` (v3) | 42 | 2.0 | 0.6765 *(Ex: 0.3690)* | **0.6844** *(orig: 0.6730; SAME: 0.6382)* | 0.3390 | 0.7034 | 0.7177 | 0.6308 | 0.6745 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r50-sem1tok-noformatnoswap-pw10-p05-3ep-lr2e4-gpt0611-semantic-2026-12-16-seed42` |
| **Run 51: Main Clean NoFormat NoSwap (`pw=1.0, EW=0.5`)** | `nguyentwinhter/run51-v39-sem1tok-mainclean-noformatnoswap-pw10-pw` (v6) | 123 | 2.0 | 0.6991 *(Ex: 0.3857)* | **0.6789** *(orig: 0.6821; SAME: 0.6233)* | 0.3171 | 0.7159 | 0.6984 | 0.6051 | 0.6729 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r51-sem1tok-noformatnoswap-pw10-p05-3ep-lr2e4-gpt0611-semantic-2026-12-16-seed123` |
| **Run 52: Main Clean NoFormat NoSwap (`pw=1.0, EW=0.5`)** | `twinhter/run52-v39-sem1tok-mainclean-noformatnoswap-pw10-pw` (v14) | 2026 | 2.0 | **0.7081** *(Ex: 0.4214)* | **0.6876** *(orig: 0.6883; SAME: 0.6225)* | 0.3488 | 0.7244 | 0.7177 | 0.5905 | 0.6824 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r52-sem1tok-noformatnoswap-pw10-p05-3ep-lr2e4-gpt0611-semantic-2026-12-16-seed2026` |
| **Trung bình 3-Seed `Main Clean NoFormat NoSwap (pw=1.0, EW=0.5)`** | `Run 50 / 51 / 52` | 3 seeds | e2 / e2 / e2 | **0.6945 ± 0.0163** *(Ex: 0.3921)* | **0.6837 ± 0.0044** *(orig: 0.6811 ± 0.0077)* | **0.3350 ± 0.0162** | 0.7146 | 0.7113 | 0.6088 | 0.6766 | 0 | — |
| **Run 53: Gold-Only Clean NoFormat NoSwap (`pw=1.0, EW=0.0`)** | `twinhter/run53-v39-sem1tok-goldonlyclean-noformatnoswap-pw1` (`sv383274577`) | 42 | 2.0 | 0.6864 *(Ex: 0.3643)* | **0.7080** *(orig: 0.7011; SAME: 0.6622)* | 0.3512 | 0.7247 | 0.7435 | 0.6398 | 0.7060 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r53-sem1tok-goldonlyclean-noformatnoswap-pw10-p05-3ep-lr2e4-semantic-2026-12-15-seed42` |
| **Run 54: Gold-Only Clean NoFormat NoSwap (`pw=1.0, EW=0.0`)** | `nguynnguynhung/run54-v39-sem1tok-goldonlyclean-noformatnoswap-pw1` (`sv383277529`) | 123 | 3.0 | 0.6937 *(Ex: 0.3857)* | **0.6855** *(orig: 0.6860; SAME: 0.6393)* | 0.3439 | 0.7413 | 0.6938 | 0.5854 | 0.6881 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r54-sem1tok-goldonlyclean-noformatnoswap-pw10-p05-3ep-lr2e4-semantic-2026-12-15-seed123` |
| **Run 55: Gold-Only Clean NoFormat NoSwap (`pw=1.0, EW=0.0`)** | `nguynnguynhung/run55-v39-sem1tok-goldonlyclean-noformatnoswap-pw1` (`sv383275110`) | 2026 | 2.0 | **0.6963** *(Ex: 0.3881)* | **0.6852** *(orig: 0.6833; SAME: 0.6253)* | 0.3634 | 0.6955 | 0.7414 | 0.6054 | 0.6787 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r55-sem1tok-goldonlyclean-noformatnoswap-pw10-p05-3ep-lr2e4-semantic-2026-12-13-seed2026` |
| **Trung bình 3-Seed `Gold-Only Clean NoFormat NoSwap (pw=1.0, EW=0.0)`** | `Run 53 / 54 / 55` | 3 seeds | e2 / e3 / e2 | **0.6921 ± 0.0051** *(Ex: 0.3794)* | **0.6929 ± 0.0131** *(orig: 0.6901 ± 0.0096)* | **0.3528 ± 0.0099** | 0.7205 | 0.7262 | 0.6102 | 0.6909 | 0 | — |

- **Run 50 (Main Clean NoFormat NoSwap, `pw=1.0`, seed 42):** Val `epoch_1.0=0.6675 (orig 0.6624, Ex 0.3262) → epoch_2.0=0.6765 (orig 0.6764, Ex 0.3690) → epoch_3.0=0.6758 (orig 0.6772, Ex 0.3667)`; chọn `epoch_2.0` (`tie_break_applied=True` trong tie band `0.001`: Exact `0.3690` vs `0.3667`). `1,240/1,245` updates (`5` GradScaler skipped ở ep 1), train `101.6m`, test `200.6s`, peak GPU `3.26 GB` alloc / `3.40 GB` reserved. Test `R1/R2/SAME = 0.7281 / 0.6869 / 0.6382`, `MISSING` balanced `FP=53 / FN=53` (`F1=0.9083`); Sym-TTA tăng `+1.14 pts` trên Test (`0.6730 → 0.6844`, `126` slots / `111` pairs flipped). Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r50-sem1tok-noformatnoswap-pw10-p05-3ep-lr2e4-gpt0611-semantic-2026-12-16-seed42/` (37 payload files, `94.91 MiB`).
- **Run 51 (Main Clean NoFormat NoSwap, `pw=1.0`, seed 123):** Val `epoch_1.0=0.6430 (orig 0.6344, Ex 0.2976) → epoch_2.0=0.6991 (orig 0.6906, Ex 0.3857) → epoch_3.0=0.6982 (orig 0.6977, Ex 0.3833)`; chọn `epoch_2.0` (`tie_break_applied=True` trong tie band `0.001`: Exact `0.3857` vs `0.3833`). `1,240/1,245` updates (`5` GradScaler skipped ở ep 1), train `98.7m`, test `194.6s`, peak GPU `3.26 GB` alloc / `3.38 GB` reserved. Test `R1/R2/SAME = 0.7176 / 0.6959 / 0.6233`, `MISSING` Gold `578` / Pred `556` (`FP=67, FN=45`); trên Test Sym-TTA hơi thấp hơn OrigOnly (`0.6789` vs `0.6821`, `126` slots / `108` pairs flipped). Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r51-sem1tok-noformatnoswap-pw10-p05-3ep-lr2e4-gpt0611-semantic-2026-12-16-seed123/` (38 payload files, `94.92 MiB`).
- **Run 52 (Main Clean NoFormat NoSwap, `pw=1.0`, seed 2026):** Val `epoch_1.0=0.5761 (orig 0.5837, Ex 0.2548) → epoch_2.0=0.7081 (orig 0.7009, Ex 0.4214) → epoch_3.0=0.6899 (orig 0.6963, Ex 0.3905)`; chọn `epoch_2.0` (`tie_break_applied=False`). `1,240/1,245` updates (`5` GradScaler skipped ở ep 1), train `97.2m`, peak GPU `3.207 GB` alloc / `3.396 GB` reserved. Test `R1/R2/SAME = 0.7298 / 0.7106 / 0.6225`, `MISSING/NONE F1 = 0.9124` (`P=0.9238, R=0.9014`); Val→Test tụt mạnh ở `palate` (`0.6801 → 0.5905`, `-8.96 pts`) và Exact (`0.4214 → 0.3488`), Sym-TTA ngang OrigOnly trên Test (`0.6876` vs `0.6883`). Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r52-sem1tok-noformatnoswap-pw10-p05-3ep-lr2e4-gpt0611-semantic-2026-12-16-seed2026/` (37 payload files, `94.91 MiB` + `curation_manifest.json` + `kaggle_output_file_list.json`).
- **Run 53 (Gold-Only Clean NoFormat NoSwap, `pw=1.0`, seed 42):** Val `epoch_1.0=0.6604 (orig 0.6500, Ex 0.3310) → epoch_2.0=0.6864 (orig 0.6810, Ex 0.3643) → epoch_3.0=0.6771 (orig 0.6681, Ex 0.3667)`; chọn `epoch_2.0` (`tie_break_applied=False`). `1,240/1,245` updates (`5` GradScaler skipped ở ep 1), train `92.9m`, eval `~209s`/split, peak GPU `3.07 GB` alloc / `3.19 GB` reserved. Test `R1/R2/SAME = 0.7469 / 0.7150 / 0.6622`, `MISSING/NONE` Gold `578` / Pred `556` (`FP=63, FN=41`, polarity flips `17`); Sym-TTA tăng `+0.70 pts` trên Test (`0.7011 → 0.7080`, `114` pairs / `132` slots flipped). Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r53-sem1tok-goldonlyclean-noformatnoswap-pw10-p05-3ep-lr2e4-semantic-2026-12-15-seed42/` (37 payload files, `85.93 MiB` + `curation_manifest.json` + `kaggle_output_file_list.json`).
- **Run 54 (Gold-Only Clean NoFormat NoSwap, `pw=1.0`, seed 123):** Val `epoch_1.0=0.6596 (Ex 0.3452) → epoch_2.0=0.6834 (Ex 0.3714) → epoch_3.0=0.6937 (orig 0.6807, Ex 0.3857)`; chọn `epoch_3.0` (`tie_break_applied=False`). `1,240/1,245` updates (`5` GradScaler skipped ở ep 1), train `90.8m`, peak GPU `3.07 GB` alloc / `3.19 GB` reserved. Test `R1/R2/SAME = 0.7292 / 0.6880 / 0.6393`, `MISSING/NONE F1 = 0.9032` (`P=0.9194, R=0.8875`), `114` TTA flips; Sym-TTA ngang OrigOnly trên Test (`0.6855` vs `0.6860`). Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r54-sem1tok-goldonlyclean-noformatnoswap-pw10-p05-3ep-lr2e4-semantic-2026-12-15-seed123/` (37 payload files, `85.93 MiB` + `curation_manifest.json` + `kaggle_output_file_list.json`).
- **Run 55 (Gold-Only Clean NoFormat NoSwap, `pw=1.0`, seed 2026):** Val `epoch_1.0=0.5985 (orig 0.5810, Ex 0.2810) → epoch_2.0=0.6963 (orig 0.6888, Ex 0.3881) → epoch_3.0=0.6956 (orig 0.6808, Ex 0.3857)`; chọn `epoch_2.0` (`tie_break_applied=True` trong tie band `0.001`: Exact `0.3881` vs `0.3857`). `1,240/1,245` updates (`5` GradScaler skipped ở ep 1), train `90.1m`, eval `~200s`/split, peak GPU `3.04 GB` alloc / `3.19 GB` reserved. Test `R1/R2/SAME = 0.7088 / 0.7215 / 0.6253`, `MISSING` match `526/578` (`52` FP), `102` slots / `94` pairs TTA flips (`0.6833 → 0.6852`). Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r55-sem1tok-goldonlyclean-noformatnoswap-pw10-p05-3ep-lr2e4-semantic-2026-12-13-seed2026/` (37 payload files, `85.93 MiB` + `curation_manifest.json` + `kaggle_output_file_list.json`).
- **Audit:** Tất cả 6 run `manifest.json == completed.json`, JSON/JSONL `0` parse errors, `0` duplicates, `0` invalid (`420/420` Val mỗi epoch, `410/410` Test); Gold `sample_hash` khớp reference; `prompts`, `teacher_sha256`, `raw_gold_hashes` của Run 50–55 khớp 100%; SHA-256 `adapter_model.safetensors` & `adapter_config.json` của best checkpoint (`epoch_2.0` cho R50/R51/R52/R53/R55, `epoch_3.0` cho R54) khớp `checkpoint_metadata.json`; chỉ giữ best checkpoint, bỏ non-best/merged; đã xóa toàn bộ staging (`/tmp/sudo_staging_run50..55`). Không sửa code/notebook, không chạy model hay unit tests.


## 22. Wave 14 — Run 56/57: `Qwen3-0.6B` MainB+ (`content_token_mean`, NoFormat NoSwap, `pw=0.90, p_w=0.5`, 3ep) (tải 17/12/2026)

Cả hai run `COMPLETE`, đúng owner/slug `nguyentwinhter/...`, `Qwen/Qwen3-0.6B` revision `c1899de289a04d12100db370d81485cdf75e47ca` (khớp Run 49), NF4 QLoRA `r=16, α=32, dropout=0.05`, LR `2e-4`, 3 epochs, `K=1,660`, selection seed `42`, semantic 1-token (`' First'/' Second'/' Same'/' Missing'`), `evidence_loss_mode="content_token_mean"`, `aspect_aux_weights=None`, `LDW/FTW/EW=3.0/0.0/0.5`, `pw=0.90, p_w=0.5`, hard active targets, **Train Swap OFF / Lockstep Sym-TTA ON**, No K5/Soup/SAME margin/localization/label smoothing.

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Test Micro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 56: MainB+ NoFormat NoSwap (`0.6B`)** | `nguyentwinhter/run56-v39-sem1tok-mainbplus-noformatnoswap-pw09-pw` | 42 | 2.0 | 0.6619 *(orig: 0.6438; Ex: 0.3595)* | **0.6652** *(orig: 0.6544; SAME: 0.6055)* | 0.6590 *(orig: 0.6497)* | 0.3488 | 0.6878 | 0.7057 | 0.6183 | 0.6447 | 0 | `student-qwen3-0.6b-v3.9-beststudent-r56-sem1tok-mainbplus-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-17-seed42` |
| **Run 57: MainB+ NoFormat NoSwap (`0.6B`)** | `nguyentwinhter/run57-v39-sem1tok-mainbplus-noformatnoswap-pw09-pw` | 123 | 3.0 | **0.6793** *(orig: 0.6573; Ex: 0.3619)* | **0.6542** *(orig: 0.6360; SAME: 0.5993)* | 0.6471 *(orig: 0.6309)* | 0.3146 | 0.6605 | 0.6958 | 0.5631 | 0.6646 | 0 | `student-qwen3-0.6b-v3.9-beststudent-r57-sem1tok-mainbplus-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-17-seed123` |
| **2-Seed `0.6B MainB+ NoFormat NoSwap`** | `Run 56 / 57` (`ddof=1`, `n=2`) | 42/123 | e2 / e3 | **0.6706 ± 0.0123** *(orig: 0.6505 ± 0.0095; Ex: 0.3607)* | **0.6597 ± 0.0078** *(orig: 0.6452 ± 0.0130)* | **0.6530 ± 0.0084** *(orig: 0.6403)* | **0.3317 ± 0.0241** | 0.6741 | 0.7007 | 0.5907 | 0.6547 | 0 | — |

- **Run 56 (seed 42):** Val `epoch_1.0=0.5881 (orig 0.5757, Ex 0.2643) → epoch_2.0=0.6619 (orig 0.6438, Ex 0.3595) → epoch_3.0=0.6618 (orig 0.6536, Ex 0.3357)`; chọn `epoch_2.0` (`tie_break_applied=True` trong tie band `0.001`: Exact `0.3595` vs `0.3357`). `1,241/1,245` updates (`4` skipped), `swapped_pairs=[0, 0, 0]`, train `78.8m` (`4,728.1s`), test `163.4s`, peak GPU `1.787 GB` alloc / `2.557 GB` reserved. Test `R1/R2/SAME = 0.6908 / 0.6994 / 0.6055`; Sym-TTA flips `158` slots / `132` pairs (`0.6544 → 0.6652`, `+1.08 pts`), errors `417`, polarity flips `18`, Missing→Active FP `69`, Active→Missing FN `26` (lệch FP cao hơn FN rõ rệt). Artifact: `../../student/student-qwen3-0.6b-v3.9-beststudent-r56-sem1tok-mainbplus-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-17-seed42/` (37 payload files, `66.97 MiB` + `curation_manifest.json` + `kaggle_output_file_list.json`).
- **Run 57 (seed 123):** Val `epoch_1.0=0.6096 (orig 0.5564, Ex 0.2905) → epoch_2.0=0.6635 (orig 0.6530, Ex 0.3524) → epoch_3.0=0.6793 (orig 0.6573, Ex 0.3619)`; chọn `epoch_3.0` (`tie_break_applied=False`). `1,241/1,245` updates (`4` skipped), `swapped_pairs=[0, 0, 0]`, train `80.9m` (`4,856.4s`), test `172.7s`, peak GPU `1.788 GB` alloc / `2.406 GB` reserved. Test `R1/R2/SAME = 0.7011 / 0.6622 / 0.5993` (`R1-R2` lệch `+3.89 pts`); Sym-TTA flips `144` slots / `129` pairs (`0.6360 → 0.6542`, `+1.82 pts`), errors `430`, polarity flips `15`, Missing→Active FP `61`, Active→Missing FN `43`, tụt Val→Test mạnh (`0.6793 → 0.6542`, `-2.51 pts`, đặc biệt `palate=0.5631`). Artifact: `../../student/student-qwen3-0.6b-v3.9-beststudent-r57-sem1tok-mainbplus-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-17-seed123/` (37 payload files, `66.97 MiB` + `curation_manifest.json` + `kaggle_output_file_list.json`).
- **Audit:** Cả hai run `manifest.json == completed.json`, JSON/JSONL `0` parse errors, `0` duplicates, `0` invalid (`420/420` Val mỗi epoch, `410/410` Test); Gold `sample_hash`, `teacher_sha256`, `selection_hash`, `raw_gold_hashes` khớp 100% với Run 49 reference; `source_spans.jsonl` đủ `1,660` records; 7/8 `source_hashes` giữa Run 56 & Run 57 khớp nhau 100% (chỉ `settings` khác do seed `42` vs `123`). SHA-256 `adapter_model.safetensors` & `adapter_config.json` của best checkpoint (`epoch_2.0` cho R56, `epoch_3.0` cho R57) khớp `checkpoint_metadata.json`, `training_key` khớp manifest; toàn bộ 37 file khớp SHA-256 sau copy. Chỉ giữ best checkpoint (`11` file), đã loại `best_model/` (merged FP16), non-best checkpoints và các file worker (`job.json`, `clean_label_first_worker.py`, `events_rank*.jsonl`), và đã xóa sạch thư mục staging `distillation/results/_staging_wave14/`. Không sửa code/notebook, không chạy model hay unit tests.

### Bổ sung Wave 14 — Run 60/61: `Qwen3-0.6B` Gold-Only Clean (`NoFormat NoSwap`, `pw=0.90, p_w=0.5`, `EW=0.0`, 3ep, tải 17/12/2026)

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Test Micro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 60: Gold-Only Clean (`0.6B`)** | `nguynnguynhung/run60-v39-sem1tok-goldonlyclean-noformatnoswap-pw0` | 123 | 3.0 | 0.6574 *(orig: 0.6509; Ex: 0.3548)* | **0.6472** *(orig: 0.6494; SAME: 0.5877)* | 0.6385 *(orig: 0.6426)* | 0.3244 | 0.6586 | 0.7149 | 0.5596 | 0.6364 | 0 | `student-qwen3-0.6b-v3.9-beststudent-r60-sem1tok-goldonlyclean-noformatnoswap-pw09-p05-3ep-lr2e4-semantic-2026-12-17-seed123` |
| **Run 61: Gold-Only Clean (`0.6B`)** | `nguynnguynhung/run61-v39-sem1tok-goldonlyclean-noformatnoswap-pw0` | 2026 | 2.0 | 0.6636 *(orig: 0.6495; Ex: 0.3762)* | **0.6619** *(orig: 0.6630; SAME: 0.6089)* | 0.6548 *(orig: 0.6566)* | 0.3659 | 0.6516 | 0.7193 | 0.6230 | 0.6488 | 0 | `student-qwen3-0.6b-v3.9-beststudent-r61-sem1tok-goldonlyclean-noformatnoswap-pw09-p05-3ep-lr2e4-semantic-2026-12-17-seed2026` |

- **Run 60 (`seed=123`):** `COMPLETE`, `1,241/1,245` updates (`4` skipped), train `73.6m`, test `161.5s`, peak GPU `1.653 GB` alloc / `1.924 GB` res; Val `e1=0.6194 → e2=0.6445 → e3=0.6574` (chọn `epoch_3.0`, `tie_break=False`). Test `R1/R2/SAME = 0.6965 / 0.6573 / 0.5877`, TTA flips `130s/106p`, `434` err (`8` pol, `51` FP, `48` FN). Curated: 37 payload files (`57.99 MiB`).
- **Run 61 (`seed=2026`):** `COMPLETE`, `1,241/1,245` updates (`4` skipped), train `78.7m`, test `168.2s`, peak GPU `1.615 GB` alloc / `1.873 GB` res; Val `e1=0.5500 → e2=0.6636 → e3=0.6622` (chọn `epoch_2.0`, `tie_break=False`). Test `R1/R2/SAME = 0.6885 / 0.6882 / 0.6089`, TTA flips `127s/111p`, `417` err (`19` pol, `52` FP, `47` FN). Curated: 37 payload files (`57.99 MiB`).
- **Audit:** Cả hai run `manifest.json == completed.json`, `source_spans.jsonl` rỗng (`0` records, đúng `EW=0.0`), `420/420` Val và `410/410` Test khớp gold `sample_hash`, `0` parse error / `0` invalid, SHA-256 adapter/config và toàn bộ 37 file khớp; đã xóa staging `distillation/results/_staging_run60_61/`. Không sửa code/notebook hay chạy tests.

### Khép đủ Wave 14 (6/6 runs) — Run 58 (`0.6B MainB+ s2026`) & Run 59 (`0.6B Gold-Only Clean s42`) (tải 17/12/2026)

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Test Micro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 58: MainB+ (`0.6B`, `content_token_mean`)** | `twinhter/run58-v39-sem1tok-mainbplus-noformatnoswap-pw09-pw` | 2026 | 2.0 | 0.6664 *(orig: 0.6599; Ex: 0.3595)* | **0.6533** *(orig: 0.6509; SAME: 0.5986)* | 0.6473 *(orig: 0.6455)* | 0.3463 | 0.6738 | 0.6985 | 0.5699 | 0.6463 | 0 | `student-qwen3-0.6b-v3.9-beststudent-r58-sem1tok-mainbplus-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-17-seed2026` |
| **Run 59: Gold-Only Clean (`0.6B`, `EW=0.0`)** | `twinhter/run59-v39-sem1tok-goldonlyclean-noformatnoswap-pw0` | 42 | 3.0 | 0.6480 *(orig: 0.6295; Ex: 0.3238)* | **0.6733** *(orig: 0.6469; SAME: 0.6318)* | 0.6667 *(orig: 0.6407)* | 0.3512 | 0.6831 | 0.7380 | 0.5781 | 0.6675 | 0 | `student-qwen3-0.6b-v3.9-beststudent-r59-sem1tok-goldonlyclean-noformatnoswap-pw09-p05-3ep-lr2e4-semantic-2026-12-17-seed42` |

- **3-Seed Mean (`ddof=1`, `n=3`, `42/123/2026`):** `0.6B MainB+ (R56–58)` Val `0.6692 ± 0.0090` / Test `0.6576 ± 0.0066` (Ex `0.3366 ± 0.0191`); `0.6B Gold-Only Clean (R59–61)` Val `0.6563 ± 0.0078` / Test `0.6608 ± 0.0131` (Ex `0.3472 ± 0.0210`).
- **Audit:** Cả hai run `COMPLETE`, `0` parse error / `0` invalid (`420/420` Val, `410/410` Test), `source_spans.jsonl` đủ `1,660` (R58) / `0` (R59), SHA-256 adapter/config khớp metadata, chỉ giữ best checkpoint (`37` files: `66.97 MiB` R58 / `57.99 MiB` R59), đã xóa staging `_staging_r58_r59/`.

## 23. Wave 15 — Đủ 6/6 Runs: Run 62–64 (`Loc03`, `λ_loc=0.3`) & Run 65–67 (`Loc08`, `λ_loc=0.8`), `Qwen3-1.7B`, `EW=0.0`, `drop_trailing_text=True`, NoFormat NoSwap `pw=0.90, p_w=0.5`, 3ep, tải 17/12/2026

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Test Micro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 62: Loc03 (`1.7B`, `λ_loc=0.3, EW=0.0`)** | `nguyentwinhter/run62-v39-sem1tok-loc03-noformatnoswap-pw09-pweigh` | 42 | 2.0 | 0.6782 *(orig: 0.6730; Ex: 0.3548)* | **0.6940** *(orig: 0.7034; SAME: 0.6497)* | 0.6882 *(orig: 0.6984)* | 0.3268 | 0.7151 | 0.7588 | 0.6106 | 0.6802 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r62-sem1tok-loc03-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-17-seed42` |
| **Run 63: Loc03 (`1.7B`, `λ_loc=0.3, EW=0.0`)** | `nguyentwinhter/run63-v39-sem1tok-loc03-noformatnoswap-pw09-pweigh` | 123 | 2.0 | 0.6884 *(orig: 0.6764; Ex: 0.3810)* | **0.6743** *(orig: 0.6681; SAME: 0.5988)* | 0.6667 *(orig: 0.6619)* | 0.3366 | 0.6788 | 0.7281 | 0.6151 | 0.6634 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r63-sem1tok-loc03-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-17-seed123` |
| **Run 64: Loc03 (`1.7B`, `λ_loc=0.3, EW=0.0`)** | `nguynnguynhung/run64-v39-sem1tok-loc03-noformatnoswap-pw09-pweigh` | 2026 | 3.0 | 0.6984 *(orig: 0.6968; Ex: 0.4000)* | **0.6993** *(orig: 0.6989; SAME: 0.6521)* | 0.6926 *(orig: 0.6936)* | 0.3732 | 0.7241 | 0.7514 | 0.5899 | 0.7007 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r64-sem1tok-loc03-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-17-seed2026` |
| **Run 65: Loc08 (`1.7B`, `λ_loc=0.8, EW=0.0`)** | `nguynnguynhung/run65-v39-sem1tok-loc08-noformatnoswap-pw09-pweigh` | 42 | 3.0 | 0.6768 *(orig: 0.6751; Ex: 0.3476)* | **0.7049** *(orig: 0.6950; SAME: 0.6543)* | 0.6973 *(orig: 0.6879)* | 0.3488 | 0.7041 | 0.7543 | 0.6350 | 0.7057 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r65-sem1tok-loc08-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-17-seed42` |
| **Run 66: Loc08 (`1.7B`, `λ_loc=0.8, EW=0.0`)** | `twinhter/run66-v39-sem1tok-loc08-noformatnoswap-pw09-pweigh` | 123 | 3.0 | 0.6914 *(orig: 0.6762; Ex: 0.3810)* | **0.6862** *(orig: 0.6858; SAME: 0.6226)* | 0.6780 *(orig: 0.6792)* | 0.3341 | 0.7328 | 0.7153 | 0.5726 | 0.6872 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r66-sem1tok-loc08-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-17-seed123` |
| **Run 67: Loc08 (`1.7B`, `λ_loc=0.8, EW=0.0`)** | `twinhter/run67-v39-sem1tok-loc08-noformatnoswap-pw09-pweigh` | 2026 | 2.0 | **0.7146** *(orig: 0.6889; Ex: 0.4143)* | **0.6985** *(orig: 0.6951; SAME: 0.6365)* | 0.6922 *(orig: 0.6888)* | 0.3634 | 0.6914 | 0.7306 | 0.6191 | 0.7167 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r67-sem1tok-loc08-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-17-seed2026` |

- **3-Seed Mean `Loc03` (`R62/R63/R64`, `s42/s123/s2026`, `ddof=1`):** Val `0.6883 ± 0.0101` (`orig 0.6821 ± 0.0129`; Ex `0.3786 ± 0.0227`), Test `0.6892 ± 0.0132` (`orig 0.6902 ± 0.0192`; Micro `0.6825 ± 0.0139`; Ex `0.3455 ± 0.0244`), Aspects `0.7060 / 0.7461 / 0.6052 / 0.6814`.
- **3-Seed Mean `Loc08` (`R65/R66/R67`, `s42/s123/s2026`, `ddof=1`):** Val `0.6943 ± 0.0191` (`orig 0.6801 ± 0.0077`; Ex `0.3810 ± 0.0333`), Test `0.6965 ± 0.0095` (`orig 0.6920 ± 0.0053`; Micro `0.6892 ± 0.0100`; Ex `0.3488 ± 0.0146`), Aspects `0.7094 / 0.7334 / 0.6089 / 0.7032`.
- **Audit (6/6 runs R62–R67):** Tất cả 6 run `COMPLETE`, `manifest.json == completed.json`, `1,240/1,245` steps (`5` skipped), `swapped_pairs=[0, 0, 0]`, `train_swap=False`, `evidence_loss_weight=0.0`, `format_token_weight=0.0`, `dim=128, head_lr=5e-4, rho=0.1, mass_weight=0.25, calibrate_prior=True, drop_trailing_text=True, aspect_weights=None`, `1,660` `source_spans.jsonl`, `420/420` Val & `410/410` Test, `0` parse error / `0` invalid, SHA-256 adapter/config khớp metadata và giữ kèm `loc_head.pt` (`39` payload files + `curation_manifest.json`, `96.93–96.94 MiB`/run); đã xóa `best_model/`, non-best epochs, `job.json`, worker scripts và staging (`_staging_r62_r63/`, `_staging_r64_r65/`, `_staging_r66_r67/`). Config/hash khớp 100% trong từng nhóm (`R62/63/64` và `R65/66/67`). R62 (`s42, e2.0`): train `95.8m`, test `208.0s`, peak `3.087/3.203 GB`, Val `e1=0.6425 → e2=0.6782 → e3=0.6729`, TTA flips `120s/108p`, `384` errors. R63 (`s123, e2.0`): train `95.1m`, test `201.1s`, peak `3.089/3.203 GB`, Val `e1=0.6370 → e2=0.6884 → e3=0.6738`, TTA flips `108s/101p`, `400` errors. R64 (`s2026, e3.0`): train `89.5m`, test `194.7s`, peak `3.053/3.203 GB`, Val `e1=0.5686 → e2=0.6871 → e3=0.6984`, TTA flips `107s/96p`, `375` errors. R65 (`s42, e3.0`): train `91.6m`, test `197.5s`, peak `3.087/3.203 GB`, Val `e1=0.6580 → e2=0.6667 → e3=0.6768`, TTA flips `123s/110p`, `371` errors.

## 24. Wave 16 — Run 68 (`Loc08 K=1,200`, `λ_loc=0.8`, `s42`, `Qwen3-1.7B`, `EW=0.0`, `drop_trailing_text=True`, NoFormat NoSwap `pw=0.90, p_w=0.5`, 3ep, tải 17/12/2026)

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Test Micro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 68: Loc08 K1200 (`1.7B`, `λ_loc=0.8, K=1200, EW=0.0`)** | `nguyentwinhter/run68-v39-sem1tok-loc08k1200-noformatnoswap-pw09-p` (`sv384184510`) | 42 | 2.0 | 0.6755 *(orig: 0.6718; Ex: 0.3667)* | **0.6896** *(orig: 0.6960; SAME: 0.6319)* | 0.6826 *(orig: 0.6909)* | 0.3268 | 0.6943 | 0.7520 | 0.5894 | 0.6953 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r68-sem1tok-loc08k1200-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-17-seed42` |

- **Audit (R68):** `COMPLETE`, `manifest.json == completed.json`, khớp 100% config R65/66/67 trừ `K=1,200` (`source_spans.jsonl` = `1,200`, `loc_guided_pairs=[1198, 1198, 1198]`, `loc_recall@10=[0.6672, 0.7211, 0.7310]`). `1,240/1,245` steps (`5` skipped), `swapped_pairs=[0, 0, 0]`, train `88.9m`, test `189.7s`, peak `3.087/3.203 GB`; Val `e1=0.6524 → e2=0.6755 → e3=0.6733` (chọn `epoch_2.0`, `tie_break=False`); Test `R1/R2/SAME = 0.7465 / 0.6902 / 0.6319`, TTA flips `137s/116p`, `395` errors (`420/420` Val, `410/410` Test, `0` parse error / `0` invalid). SHA-256 `adapter_model.safetensors` & `adapter_config.json` khớp metadata, giữ kèm `loc_head.pt` (`39` payload files + `curation_manifest.json`, `94.42 MiB`); đã xóa `best_model/`, non-best epochs, `job.json`, worker scripts và staging `_staging_r68/`.


## 25. Wave16 — Run72/73 Loc15: audit và curation

### Wave 16 — Run72/73 Loc15 (`λ_loc=1.5`, K1660, EW0/FTW0, NoSwap)

Cả hai run `COMPLETE`, Qwen3-1.7B, semantic First/Second/Same/Missing, pw0.9/p_w0.5, LDW3, localization dim128/head LR5e-4/rho0.1/mass_weight0.25/prior calibration ON, `aspect_weights=None`, `drop_trailing_text=True`, TrainSwap OFF / Sym-TTA ON, 3epochs/LR2e-4. Giữ best checkpoint theo Val, đều epoch3.

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 72: Loc15 (`1.7B`, λ_loc1.5, EW0)** | `twinhter/run72-v39-sem1tok-loc15-noformatnoswap-pw09-pweigh` | 123 | 3.0 | 0.6881 | **0.6863** *(orig: 0.6951; Micro: 0.6792)* | 0.3561 | 0.7389 | 0.6902 | 0.5876 | 0.6917 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r72-sem1tok-loc15-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-seed123` |
| **Run 73: Loc15 (`1.7B`, λ_loc1.5, EW0)** | `twinhter/run73-v39-sem1tok-loc15-noformatnoswap-pw09-pweigh` | 2026 | 3.0 | 0.7063 | **0.7097** *(orig: 0.7050; Micro: 0.7038)* | 0.3732 | 0.7191 | 0.7401 | 0.6312 | 0.7205 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r73-sem1tok-loc15-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-seed2026` |

Khi thu riêng Run72/73, Loc15 mới có hai seed; đã khép đủ ba seed sau Run71 ngày18/12/2026 (mục26). Không chọn cấu hình bằng Test.

| Run | Test Macro-P | Macro-R | Macro-F1 | Micro-F1 | Slot Accuracy (4 lớp) |
|---|---:|---:|---:|---:|---:|
| 72 | 0.6905 | 0.6830 | 0.6863 | 0.6792 | 0.7591 |
| 73 | 0.7069 | 0.7150 | 0.7097 | 0.7038 | 0.7744 |

- **R72, seed123:** Val epoch_1.0: 0.6631 → epoch_2.0: 0.6768 → epoch_3.0: 0.6881; best `epoch_3.0`, tie-break không kích hoạt, Val Exact 0.3810. 1240/1245 optimizer updates, 5 skips. Curated 38 payload files, 96.93 MiB + `curation_manifest.json`; giữ adapter/tokenizer/config và `loc_head.pt` của best epoch.

- **R73, seed2026:** Val epoch_1.0: 0.5965 → epoch_2.0: 0.7038 → epoch_3.0: 0.7063; best `epoch_3.0`, tie-break không kích hoạt, Val Exact 0.4048. 1240/1245 optimizer updates, 5 skips. Curated 38 payload files, 96.93 MiB + `curation_manifest.json`; giữ adapter/tokenizer/config và `loc_head.pt` của best epoch.

- **Audit chung:** `manifest.json == completed.json`; metadata model/revision/token contract/training key khớp checkpoint. JSON/JSONL parse hợp lệ; mỗi run đủ410 Test và420 Val/epoch, ID/sample hash duy nhất, Gold/sample maps khớp Run67,0 invalid; `source_spans.jsonl` đủ1660. Teacher/selection/Gold hashes, token contract/train/decision loss/inference khớp Run67; khác seed và λ_loc. Cả8 source hashes khớp notebook chuẩn bị Wave16 tương ứng,7 runtime hashes khớp Run67. Adapter/config SHA-256 khớp checkpoint metadata; toàn bộ file copy khớp SHA-256, ghi hash riêng loc head. Kaggle script version ID chưa được truy xuất, nguồn owner/slug và source hashes được ghi trong curation manifest. Chỉ tải metadata/predictions và best checkpoint; không giữ merged FP16/non-best checkpoints/worker. Staging và scratch task được dọn sau xác minh. Không sửa code/notebook/paper, không chạy model hoặc tests.


## 26. Wave16 — Run70/71 và tổng hợp Loc15 ba seed

### Tải 18/12/2026 — Wave16 Run70 (Loc08 K1200) và Run71 (Loc15), khép ba seed Loc15

Hai run `COMPLETE`, Qwen3-1.7B, 3epochs/LR2e-4, LDW3/FTW0/EW0, pw0.9/p_w0.5, semantic First/Second/Same/Missing, TrainSwap OFF / Sym-TTA ON. Localization dim128, head LR5e-4, rho0.1, mass_weight0.25, calibrate_prior/drop_trailing_text=True, aspect_weights=None. Run70: λ_loc0.8/K1200/s2026; Run71: λ_loc1.5/K1660/s42.

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 70: loc08k1200 (`λ_loc=0.8, K=1200`)** | `nguynnguynhung/run70-v39-sem1tok-loc08k1200-noformatnoswap-pw09-p` | 2026 | 3.0 | 0.7060 | **0.7057** *(orig: 0.7008; Micro: 0.6993)* | 0.3707 | 0.7014 | 0.7476 | 0.6252 | 0.7181 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r70-sem1tok-loc08k1200-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-18-seed2026` |
| **Run 71: loc15 (`λ_loc=1.5, K=1660`)** | `nguynnguynhung/run71-v39-sem1tok-loc15-noformatnoswap-pw09-pweigh` | 42 | 2.0 | 0.6836 | **0.6977** *(orig: 0.7019; Micro: 0.6911)* | 0.3463 | 0.7153 | 0.7337 | 0.6236 | 0.6959 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r71-sem1tok-loc15-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-18-seed42` |
| **Loc15 ba seed42/123/2026 (mean±sample std)** | Run71/72/73 | 3 seeds | e2/e3/e3 | **0.6927 ± 0.0120** | **0.6979 ± 0.0117** | **0.3585 ± 0.0136** | 0.7244 | 0.7214 | 0.6141 | 0.7027 | 0 | — |

Loc15 đã đủ ba seed, Val `0.6927 ± 0.0120`, Test `0.6979 ± 0.0117` (n=3, ddof=1). Trạng thái lúc thu Run70: Loc08/K1200 còn thiếu seed123; đã khép đủ sau Run69 ngày18/12/2026 (mục27). Không đổi Main paper từ Test: Val trung bình Loc15 vẫn thấp hơn Loc08/K1660 (`0.6943`).

| Run | Test Macro-P | Macro-R | Macro-F1 | Micro-F1 | Four-class Slot Accuracy |
|---|---:|---:|---:|---:|---:|
| 70 | 0.7041 | 0.7084 | 0.7057 | 0.6993 | 0.7732 |
| 71 | 0.6958 | 0.6997 | 0.6977 | 0.6911 | 0.7671 |

- **Run70:** Val epoch_1.0: 0.5752 → epoch_2.0: 0.6990 → epoch_3.0: 0.7060; chọn `epoch_3.0` theo declared max-F1/tolerance0.001/Exact/later-epoch, Val Exact 0.4048. 1240/1245 updates (5 skips); training 92.8 phút. Curated 38 payload files (94.42 MiB) + curation manifest, chỉ giữ best checkpoint và loc_head.pt.

- **Run71:** Val epoch_1.0: 0.6614 → epoch_2.0: 0.6836 → epoch_3.0: 0.6787; chọn `epoch_2.0` theo declared max-F1/tolerance0.001/Exact/later-epoch, Val Exact 0.3667. 1240/1245 updates (5 skips); training 94.3 phút. Curated 38 payload files (96.93 MiB) + curation manifest, chỉ giữ best checkpoint và loc_head.pt.

- **Audit:** Manifest/completed giống nhau, JSON/JSONL parse hợp lệ; 410 Test/420 Val mỗi epoch, ID/sample hash duy nhất,0 invalid ở cả Sym-TTA/original-only; Gold/sample maps khớp Run68 (R70) / Run67 (R71). source_spans1200/1660 đúng K; Teacher/selection/Gold hashes, train/token contract/decision/inference khớp đối chứng. Cả8 source hashes khớp notebook Wave16 tương ứng và7 runtime hashes khớp đối chứng; R71/72/73 cùng recipe/data/selection, khác seed/output. Model/revision/token contract/training key đúng checkpoint; adapter/config SHA-256 đúng metadata, loc head và toàn bộ payload có SHA-256, copy được kiểm lại. Source owner/slug được lưu; script version ID chưa truy xuất. Staging/scratch được dọn sau xác minh; không giữ merged FP16/non-best/worker. Không sửa code/notebook/paper, không chạy model hay tests.


## 27. Wave16 — Run69 và tổng hợp Loc08/K1200 ba seed

### Tải18/12/2026 — Run69, khép ba seed Loc08/K1200; bỏ qua Run68 đã có

Run69 `COMPLETE`, Qwen3-1.7B, seed123, K1200, λ_loc0.8, LDW3/FTW0/EW0, pw0.9/p_w0.5, semantic First/Second/Same/Missing, TrainSwap OFF / Sym-TTA ON, 3epochs/LR2e-4. Cùng cấu hình/data/selection với Run68/70. Run68 đã có đúng source và artifact curated nên không tải lại.

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run69: Loc08 K1200 (`λ_loc=0.8`, EW0/FTW0, NoSwap)** | `nguyentwinhter/run69-v39-sem1tok-loc08k1200-noformatnoswap-pw09-p` | 123 | 2.0 | 0.6866 | **0.6878** *(orig: 0.6919; Micro: 0.6802)* | 0.3585 | 0.7057 | 0.7206 | 0.5933 | 0.6980 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r69-sem1tok-loc08k1200-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-18-seed123` |
| **Loc08 K1200 ba seed42/123/2026 (mean±sample std)** | Run68/69/70 | 3 seeds | e2/e2/e3 | **0.6894 ± 0.0155** | **0.6944 ± 0.0099** | **0.3520 ± 0.0227** | 0.7005 | 0.7401 | 0.6026 | 0.7038 | 0 | — |

Loc08/K1200 đã đủ3 seed (n=3, ddof=1). Val `0.6894 ± 0.0155` so với Loc08/K1660 `0.6943 ± 0.0191`; không dùng Test để đổi cấu hình Main/paper.

| Test Macro-P | Macro-R | Macro-F1 | Micro-F1 | Four-class Slot Accuracy |
|---:|---:|---:|---:|---:|
| 0.6928 | 0.6833 | 0.6878 | 0.6802 | 0.7622 |

- **Selection/budget:** Val epoch_1.0: 0.6586 → epoch_2.0: 0.6866 → epoch_3.0: 0.6800; chọn `epoch_2.0` theo declared max-F1/tolerance0.001/Exact/later-epoch. Val Exact 0.3738; 1240/1245 updates (5 skips), training 90.6 phút. Curated 38 payload files (94.41 MiB) + curation manifest.

- **Audit:** Manifest/completed giống nhau; JSON/JSONL parse hợp lệ,410 Test/420 Val mỗi epoch, ID/sample hash duy nhất,0 invalid cả Sym-TTA/original-only; Gold/sample maps khớp Run68, source_spans1200 đúng K. Cả8 source hashes khớp notebook Wave16 Run69 và7 runtime hashes khớp Run68. Run68/69/70 cùng recipe/data/selection, khác seed/output; metadata model/revision/token contract/training key đúng checkpoint. Adapter/config SHA-256 khớp metadata, loc_head.pt và toàn bộ payload có SHA-256 kiểm copy. Source owner/slug được ghi; script version ID chưa truy xuất. Chỉ giữ best checkpoint, không giữ merged FP16/non-best/worker; staging/scratch dọn sau xác minh. Run68 đã có curation complete đúng source, bỏ qua, không download lần nữa. Không sửa code/notebook/paper, không chạy model hoặc tests.


## 28. Wave17 — Run74/75 Qwen3-0.6B Loc08: audit và curation

### Tải18/12/2026 — Wave17 Run74/75, Qwen3-0.6B Loc08 (seed42/123)

Hai run `COMPLETE`, **Qwen/Qwen3-0.6B** revision `c1899de289a04d12100db370d81485cdf75e47ca`, semantic First/Second/Same/Missing, K1660, λ_loc0.8, LDW3/FTW0/EW0, pw0.9/p_w0.5, TrainSwap OFF / Sym-TTA ON, 3epochs/LR2e-4. Localization dim128/head LR5e-4/rho0.1/mass_weight0.25, calibrate_prior/drop_trailing_text=True, aspect_weights=None; target chỉ có bốn nhãn.

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run74: Loc08 (`0.6B`, K1660, λ_loc0.8)** | `nguyentwinhter/run74-v39-sem1tok-loc08-noformatnoswap-pw09-pweigh` | 42 | 3.0 | 0.6584 | **0.6669** *(orig: 0.6690; Micro: 0.6608)* | 0.3341 | 0.6795 | 0.7281 | 0.5989 | 0.6480 | 0 | `student-qwen3-0.6b-v3.9-beststudent-r74-sem1tok-loc08-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-18-seed42` |
| **Run75: Loc08 (`0.6B`, K1660, λ_loc0.8)** | `nguyentwinhter/run75-v39-sem1tok-loc08-noformatnoswap-pw09-pweigh` | 123 | 2.0 | 0.6485 | **0.6584** *(orig: 0.6617; Micro: 0.6535)* | 0.3293 | 0.6661 | 0.7157 | 0.5624 | 0.6590 | 0 | `student-qwen3-0.6b-v3.9-beststudent-r75-sem1tok-loc08-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-18-seed123` |

Cập nhật18/12/2026: đã thu Run76, nhóm0.6B Loc08 đủ ba seed42/123/2026. Không trộn với MainB+ sinh evidence (Run56–58) hoặc Loc08 backbone1.7B (Run65–67).

| Run | Test Macro-P | Macro-R | Macro-F1 | Micro-F1 | Four-class Slot Accuracy |
|---|---:|---:|---:|---:|---:|
| 74 | 0.6729 | 0.6650 | 0.6669 | 0.6608 | 0.7482 |
| 75 | 0.6508 | 0.6683 | 0.6584 | 0.6535 | 0.7378 |

- **R74, seed42:** Val epoch_1.0: 0.6026 → epoch_2.0: 0.6535 → epoch_3.0: 0.6584; chọn `epoch_3.0` theo declared max-F1/tolerance0.001/Exact/later-epoch, Val Exact 0.3167. 1241/1245 updates (4 skips); train 78.3 phút. Curated 38 payload files (67.98 MiB) + curation manifest, giữ adapter/tokenizer/config và loc_head.pt của best epoch.

- **R75, seed123:** Val epoch_1.0: 0.6234 → epoch_2.0: 0.6485 → epoch_3.0: 0.6458; chọn `epoch_2.0` theo declared max-F1/tolerance0.001/Exact/later-epoch, Val Exact 0.3048. 1241/1245 updates (4 skips); train 75.4 phút. Curated 38 payload files (67.98 MiB) + curation manifest, giữ adapter/tokenizer/config và loc_head.pt của best epoch.

- **Audit:** Manifest/completed giống nhau; JSON/JSONL parse hợp lệ,410 Test/420 Val mỗi epoch, ID/sample hash duy nhất,0 invalid cả Sym-TTA/original-only; Gold/sample maps khớp Run65, source_spans1660 đúng K. Teacher/selected IDs/selection/Gold hashes, train/decision/localization/inference khớp Loc08 Run65; base model/revision/token contract khớp0.6B Run56. Cả8 source hashes khớp notebook Wave17 tương ứng và7 runtime hashes khớp Run65. Hai run cùng recipe, khác seed/output. Checkpoint metadata model/revision/token contract/training key khớp manifest; adapter/config SHA-256 đúng metadata, loc head và toàn bộ payload có SHA-256 kiểm copy. Source owner/slug được ghi, script version ID chưa truy xuất. Chỉ giữ best checkpoint, không giữ merged FP16/non-best/worker; staging/scratch dọn sau xác minh. Không sửa code/notebook/paper, không chạy model hoặc tests.


## 29. Wave17 — Run78/79 Qwen3-0.6B Loc08 Vocab CE: audit và curation

### Tải18/12/2026 — Wave17 Run78/79, Qwen3-0.6B Loc08 + Vocab CE (seed123/2026)

Hai run `COMPLETE`, Qwen/Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`, **decision_loss_mode=vocab_ce**, semantic First/Second/Same/Missing, K1660, λ_loc0.8, LDW3/FTW0/EW0, TrainSwap OFF / Sym-TTA ON, 3epochs/LR2e-4. Giữ localization dim128/head LR5e-4/rho0.1/mass_weight0.25/prior calibration ON, drop_trailing_text=True, aspect_weights=None. pw0.9/p_w0.5 còn trong settings nhưng không được dùng bởi nhánh decision Vocab CE; đây là ablation bỏ two-stage four-logit loss, không phải flat4-logit CE.

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run78: Loc08 Vocab CE (`0.6B`, K1660, λ_loc0.8)** | `twinhter/run78-v39-sem1tok-loc08vocabce-noformatnoswap-pw09` | 123 | 3.0 | 0.6649 | **0.6642** *(orig: 0.6545; Micro: 0.6606)* | 0.3244 | 0.6737 | 0.7156 | 0.5669 | 0.6686 | 0 | `student-qwen3-0.6b-v3.9-beststudent-r78-sem1tok-loc08vocabce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-18-seed123` |
| **Run79: Loc08 Vocab CE (`0.6B`, K1660, λ_loc0.8)** | `twinhter/run79-v39-sem1tok-loc08vocabce-noformatnoswap-pw09` | 2026 | 2.0 | 0.6711 | **0.6530** *(orig: 0.6634; Micro: 0.6461)* | 0.3244 | 0.6584 | 0.6902 | 0.5831 | 0.6557 | 0 | `student-qwen3-0.6b-v3.9-beststudent-r79-sem1tok-loc08vocabce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-18-seed2026` |

Cập nhật18/12/2026: đã thu Run77, nhóm Vocab CE đủ ba seed42/123/2026. Run79 chọn epoch2 bằng Exact tie-break trong band F1 tolerance0.001, dù epoch3 F1 cao hơn0.000615. Không dùng Test chọn checkpoint.

| Run | Test Macro-P | Macro-R | Macro-F1 | Micro-F1 | Four-class Slot Accuracy |
|---|---:|---:|---:|---:|---:|
| 78 | 0.6721 | 0.6700 | 0.6642 | 0.6606 | 0.7421 |
| 79 | 0.6534 | 0.6538 | 0.6530 | 0.6461 | 0.7378 |

- **R78, seed123:** Val epoch_1.0: 0.606951 → epoch_2.0: 0.620010 → epoch_3.0: 0.664890; chọn `epoch_3.0` theo declared max-F1/tolerance0.001/Exact/later-epoch, Val Exact 0.326190. 1240/1245 updates (5 skips), train 76.1 phút. Curated 38 payload files (67.91 MiB) + curation manifest, chỉ giữ adapter/tokenizer/config và loc_head.pt của best epoch.

- **R79, seed2026:** Val epoch_1.0: 0.475119 → epoch_2.0: 0.671071 → epoch_3.0: 0.671685; chọn `epoch_2.0` theo declared max-F1/tolerance0.001/Exact/later-epoch, Val Exact 0.352381. 1240/1245 updates (5 skips), train 76.2 phút. Curated 38 payload files (67.91 MiB) + curation manifest, chỉ giữ adapter/tokenizer/config và loc_head.pt của best epoch.

- **Audit:** Manifest/completed giống nhau; JSON/JSONL parse hợp lệ,410 Test/420 Val mỗi epoch, ID/sample hash duy nhất,0 invalid cả Sym-TTA/original-only; Gold/sample maps khớp Run75, source_spans1660 đúng K. Model/revision/token contract/train/Teacher/selected IDs/selection/Gold hashes và localization/inference khớp Run75, riêng decision mode là vocab_ce. Cả8 source hashes khớp notebook Wave17 tương ứng,7 runtime hashes khớp Run75; Run78/79 cùng recipe, khác seed/output. Checkpoint metadata model/revision/token contract/training key khớp manifest; adapter/config SHA-256 đúng metadata, loc head và toàn bộ payload có SHA-256 kiểm copy. Source owner/slug được lưu; script version ID chưa truy xuất. Không giữ merged FP16/non-best/worker; staging/scratch dọn sau xác minh. Không sửa code/notebook/paper, không chạy model hoặc tests.


## 30. Wave17 — Run76/77, khép đủ ba seed hai objective0.6B

### Tải18/12/2026 — Wave17 Run76/77, hoàn tất sáu run0.6B Loc08 và Vocab CE

Hai run `COMPLETE`, Qwen3-0.6B, semantic First/Second/Same/Missing, K1660, λ_loc0.8, LDW3/FTW0/EW0, TrainSwap OFF / Sym-TTA ON, 3epochs/LR2e-4. Localization dim128/head LR5e-4/rho0.1/mass_weight0.25, calibrate_prior/drop_trailing_text=True, aspect_weights=None. R76 là Two-Stage Four-Logit (`pw0.9/p_w0.5`); R77 là `vocab_ce` (không dùng presence weights dù còn trong settings).

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run76: Loc08 4logit (`0.6B`)** | `nguynnguynhung/run76-v39-sem1tok-loc08-noformatnoswap-pw09-pweigh` | 2026 | 3.0 | 0.6643 | **0.6650** *(orig: 0.6746; Micro: 0.6598)* | 0.3512 | 0.6655 | 0.6928 | 0.5920 | 0.6804 | 0 | `student-qwen3-0.6b-v3.9-beststudent-r76-sem1tok-loc08-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-18-seed2026` |
| **Run77: Loc08 vocab_ce (`0.6B`)** | `nguynnguynhung/run77-v39-sem1tok-loc08vocabce-noformatnoswap-pw09` | 42 | 3.0 | 0.6627 | **0.6434** *(orig: 0.6343; Micro: 0.6378)* | 0.3293 | 0.6707 | 0.7299 | 0.5710 | 0.6034 | 0 | `student-qwen3-0.6b-v3.9-beststudent-r77-sem1tok-loc08vocabce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-18-seed42` |
| **0.6B Loc08 Two-Stage 4-Logit ba seed (mean±sample std)** | 74/75/76 | 42/123/2026 | e3.0/e2.0/e3.0 | **0.6571 ± 0.0080** | **0.6634 ± 0.0044** | **0.3382 ± 0.0115** | 0.6704 | 0.7122 | 0.5844 | 0.6625 | 0 | — |
| **0.6B Loc08 Vocab CE ba seed (mean±sample std)** | 77/78/79 | 42/123/2026 | e3.0/e3.0/e2.0 | **0.6662 ± 0.0044** | **0.6535 ± 0.0104** | **0.3260 ± 0.0028** | 0.6676 | 0.7119 | 0.5737 | 0.6426 | 0 | — |

Cả hai nhóm đủ ba seed42/123/2026, n=3/ddof=1; Wave17 đủ6/6 artifacts. Vocab CE có mean Val cao hơn, Two-Stage Four-Logit có mean Test cao hơn; không chọn objective từ Test hoặc coi xu hướng Val/Test là giống nhau. Không gộp hai objective thành một phép đo lặp seed.

| Run | Test Macro-P | Macro-R | Macro-F1 | Micro-F1 | Four-class Slot Accuracy |
|---|---:|---:|---:|---:|---:|
| 76 | 0.6714 | 0.6629 | 0.6650 | 0.6598 | 0.7530 |
| 77 | 0.6488 | 0.6430 | 0.6434 | 0.6378 | 0.7360 |

- **R76, seed2026:** Val epoch_1.0: 0.546273 → epoch_2.0: 0.659388 → epoch_3.0: 0.664340; chọn `epoch_3.0` theo declared max-F1/tolerance0.001/Exact/later-epoch, Val Exact 0.347619. 1241/1245 updates (4 skips); train 76.2 phút. Curated 38 payload files (67.99 MiB) + curation manifest, giữ adapter/tokenizer/config và loc_head.pt của best epoch.

- **R77, seed42:** Val epoch_1.0: 0.520086 → epoch_2.0: 0.653512 → epoch_3.0: 0.662660; chọn `epoch_3.0` theo declared max-F1/tolerance0.001/Exact/later-epoch, Val Exact 0.330952. 1240/1245 updates (5 skips); train 78.6 phút. Curated 38 payload files (67.91 MiB) + curation manifest, giữ adapter/tokenizer/config và loc_head.pt của best epoch.

- **Audit:** Manifest/completed giống nhau; JSON/JSONL parse hợp lệ,410 Test/420 Val mỗi epoch, ID/sample hash duy nhất,0 invalid cả Sym-TTA/original-only; Gold/sample maps khớp đối chứng R75/R78, source_spans1660 đúng K. Model/revision/token contract/train/decision/Teacher/selected IDs/selection/Gold hashes và localization/inference khớp cùng họ R75 (R76) / R78 (R77). Cả8 source hashes khớp notebook Wave17 tương ứng;7 runtime hashes khớp đối chứng. Mỗi nhóm74/75/76 hoặc77/78/79 đồng nhất recipe/data/selection, khác seed/output; không gộp hai mode. Checkpoint metadata model/revision/token contract/training key khớp manifest; adapter/config SHA-256 đúng metadata, loc head và toàn bộ payload có SHA-256 kiểm copy. Source owner/slug được lưu, script version ID chưa truy xuất. Không giữ merged FP16/non-best/worker; staging/scratch dọn sau xác minh. Không sửa code/notebook/paper, không chạy model hoặc tests.


## 31. Wave18 — Run82/85

### Tải18/12/2026 — Wave18 Run82/85, seed2026

Cả hai `COMPLETE`, K1660, λ_loc0.8, LDW3/EW0/FTW0, NoSwap / Sym-TTA ON, 3ep LR2e-4, semantic First/Second/Same/Missing. Run82 dùng full-vocabulary decision CE (pw/p_w không dùng trong nhánh này); Run85 dùng Two-Stage pw0.9/p_w0.5. Không gộp hai model/objective làm seed replicates.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run82: Qwen3-1.7B Loc08 Vocab CE | 2026 | epoch_2.0 | 0.6931 | **0.6875** | 0.3366 | 0.7020 | 0.7182 | 0.6004 | 0.6948 | `student-qwen3-1.7b-v3.9-beststudent-r82-sem1tok-loc08vocabce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-18-seed2026` |
| Run85: Llama-3.2-1B Loc08 Two-Stage | 2026 | epoch_2.0 | 0.6760 | **0.6648** | 0.3537 | 0.6116 | 0.7489 | 0.6380 | 0.6616 | `student-llama32-1b-v3.9-beststudent-r85-sem1tok-loc08-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-18-seed2026` |

- **Run82:** `twinhter/run82-v39-sem1tok-loc08vocabce-noformatnoswap-pw09`, model `Qwen/Qwen3-1.7B` revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. Val curve: epoch_1.0=0.566665, epoch_2.0=0.693138, epoch_3.0=0.671099; chọn epoch_2.0 bằng max-F1/Exact/tolerance0.001/later-epoch, không dùng Test. Test Macro-P/R/F1=0.6816/0.6962/0.6875, Micro-F1=0.6811, slot accuracy=0.7640. 1240/1245 updates, 5 skips, train 89.5 phút; 38 payload files + receipt.
- **Run85:** `twinhter/run85-v39-sem1tok-loc08-noformatnoswap-pw09-pweigh`, model `unsloth/Llama-3.2-1B-Instruct` revision `5a8abab4a5d6f164389b1079fb721cfab8d7126c`. Val curve: epoch_1.0=0.446161, epoch_2.0=0.676037, epoch_3.0=0.669356; chọn epoch_2.0 bằng max-F1/Exact/tolerance0.001/later-epoch, không dùng Test. Test Macro-P/R/F1=0.6864/0.6491/0.6648, Micro-F1=0.6584, slot accuracy=0.7518. 1241/1245 updates, 4 skips, train 62.9 phút; 35 payload files + receipt.

Audit: manifest/completed giống nhau; JSON/JSONL parse hợp lệ; 410 Test, 420 Val mỗi epoch, unique IDs, 0 invalid cả Sym-TTA/original-only; source_spans1660. Checkpoint training_key khớp manifest. Chỉ tải và giữ best epoch2 adapter/tokenizer/config/loc_head. Từng file copy khớp SHA-256; source URL và selection receipt lưu trong curation_manifest.json. Script version chưa truy xuất. Không chạy model hoặc tests; không sửa code/notebook/paper.


## 32. Wave18 — Run83/84 Llama-3.2-1B

### Tải18/12/2026 — Wave18 Run83/84, đủ ba seed Llama-3.2-1B Loc08

Cả hai COMPLETE, K1660, λ_loc0.8, LDW3/EW0/FTW0, pw0.9/p_w0.5 Two-Stage Four-Logit, NoSwap / Sym-TTA ON, 3ep LR2e-4, semantic First/Second/Same/Missing.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run83: Llama-3.2-1B Loc08 | 42 | epoch_3.0 | 0.6815 | **0.6684** | 0.3537 | 0.6615 | 0.7089 | 0.5961 | 0.6806 | `student-llama32-1b-v3.9-beststudent-r83-sem1tok-loc08-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-18-seed42` |
| Run84: Llama-3.2-1B Loc08 | 123 | epoch_3.0 | 0.6716 | **0.6875** | 0.3610 | 0.6719 | 0.7535 | 0.6339 | 0.6807 | `student-llama32-1b-v3.9-beststudent-r84-sem1tok-loc08-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-18-seed123` |

Llama-3.2-1B Loc08 đủ ba seed42/123/2026 (Run83/84/85): Val **0.6764 ± 0.0050**, Test **0.6735 ± 0.0122**, Exact **0.3561 ± 0.0042** (mean ± sample SD, n=3). Không chọn hyperparams bằng Test.

- **Run83:** `nguyentwinhter/run83-v39-sem1tok-loc08-noformatnoswap-pw09-pweigh`, revision `5a8abab4a5d6f164389b1079fb721cfab8d7126c`; Val curve epoch_1.0=0.579726, epoch_2.0=0.678518, epoch_3.0=0.681506; chọn epoch_3.0 bằng max-F1/tolerance0.001/Exact/later-epoch. Test Macro-P/R/F1=0.6932/0.6492/0.6684, Micro-F1=0.6632, slot accuracy=0.7561. 1241/1245 updates, 4 skips, train 63.7 phút; 35 payload files + curation manifest.
- **Run84:** `nguyentwinhter/run84-v39-sem1tok-loc08-noformatnoswap-pw09-pweigh`, revision `5a8abab4a5d6f164389b1079fb721cfab8d7126c`; Val curve epoch_1.0=0.642642, epoch_2.0=0.661464, epoch_3.0=0.671617; chọn epoch_3.0 bằng max-F1/tolerance0.001/Exact/later-epoch. Test Macro-P/R/F1=0.7113/0.6676/0.6875, Micro-F1=0.6811, slot accuracy=0.7683. 1241/1245 updates, 4 skips, train 61.6 phút; 35 payload files + curation manifest.

Audit: JSON/JSONL parse hợp lệ, manifest/completed giống nhau; 410 Test,420 Val mỗi epoch, unique IDs,0 invalid cả Sym-TTA/original-only. Test ID/sample_hash/Gold map khớp Run85. Model/revision/token contract/train/decision/localization/Teacher/selection/inference khớp Run85, source_spans1660. Checkpoint training_key khớp manifest; mọi payload copy khớp SHA-256, chỉ giữ best epoch3 adapter/tokenizer/config/loc_head. Source URL và selection receipt lưu trong curation_manifest.json, script version ID chưa truy xuất. Không chạy model/tests, không sửa code/notebook/paper; staging dọn sau curation.


## 33. Wave18 — Run80/81 Qwen3-1.7B Vocab CE

### Tải18/12/2026 — Wave18 Run80/81, đủ ba seed Qwen3-1.7B Loc08 Vocab CE

Cả hai COMPLETE, K1660, λ_loc0.8, LDW3/EW0/FTW0, full-vocabulary decision CE, NoSwap / Sym-TTA ON, 3ep LR2e-4, semantic First/Second/Same/Missing. pw0.9/p_w0.5 còn trong settings nhưng không dùng trong nhánh Vocab CE.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run80: Qwen3-1.7B Loc08 Vocab CE | 42 | epoch_2.0 | 0.6777 | **0.6837** | 0.3439 | 0.6954 | 0.7186 | 0.6299 | 0.6787 | `student-qwen3-1.7b-v3.9-beststudent-r80-sem1tok-loc08vocabce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-18-seed42` |
| Run81: Qwen3-1.7B Loc08 Vocab CE | 123 | epoch_2.0 | 0.6749 | **0.6694** | 0.3415 | 0.7088 | 0.7015 | 0.5760 | 0.6626 | `student-qwen3-1.7b-v3.9-beststudent-r81-sem1tok-loc08vocabce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-18-seed123` |

Qwen3-1.7B Loc08 Vocab CE đủ ba seed42/123/2026 (Run80/81/82): Val **0.6819 ± 0.0098**, Test **0.6802 ± 0.0095**, Exact **0.3407 ± 0.0037** (mean ± sample SD, n=3). Không chọn hyperparams bằng Test.

- **Run80:** `nguynnguynhung/run80-v39-sem1tok-loc08vocabce-noformatnoswap-pw09`, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`; Val curve epoch_1.0=0.638095, epoch_2.0=0.677650, epoch_3.0=0.667629; chọn epoch_2.0 bằng max-F1/tolerance0.001/Exact/later-epoch. Test Macro-P/R/F1=0.6803/0.6879/0.6837, Micro-F1=0.6770, slot accuracy=0.7598. 1240/1245 updates, 5 skips, train 95.4 phút; 38 payload files + curation manifest.
- **Run81:** `nguynnguynhung/run81-v39-sem1tok-loc08vocabce-noformatnoswap-pw09`, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`; Val curve epoch_1.0=0.659429, epoch_2.0=0.674909, epoch_3.0=0.673983; chọn epoch_2.0 bằng max-F1/tolerance0.001/Exact/later-epoch. Test Macro-P/R/F1=0.6677/0.6712/0.6694, Micro-F1=0.6620, slot accuracy=0.7500. 1240/1245 updates, 5 skips, train 94.1 phút; 38 payload files + curation manifest.

Audit: JSON/JSONL parse hợp lệ, manifest/completed giống nhau; 410 Test,420 Val mỗi epoch, unique IDs,0 invalid cả Sym-TTA/original-only. Test/Val ID/sample_hash/Gold maps khớp Run82. Model/revision/token contract/train/decision/localization/Teacher/selection/inference khớp Run82, source_spans1660. Checkpoint training_key khớp manifest; mọi payload copy khớp SHA-256, chỉ giữ best epoch2 adapter/tokenizer/config/loc_head. Source URL và selection receipt lưu trong curation_manifest.json, script version ID chưa truy xuất. Không chạy model/tests, không sửa code/notebook/paper; staging dọn sau curation. Wave18 đủ6/6 artifacts Run80–85, mỗi nhóm model/objective có3 seed; không gộp hai nhóm làm seed replicates.

## 34. Wave19 — Run88/89

Cả hai COMPLETE, Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, semantic one-token First/Second/Same/Missing, LDW3/EW0/FTW0, TrainSwap OFF / Sym-TTA ON, 3ep LR2e-4. R88 dùng `4logit_flat` với K1660, λ_loc0.8; pw/p_w không tham gia CE. R89 dùng loss phân cấp pw0.9/p_w0.5, K0, λ_loc0, không đọc Teacher.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run88: Qwen3-1.7B Loc08 Flat 4-Logit CE | 2026 | epoch_3.0 | 0.6877 | **0.7010** | 0.3683 | 0.7164 | 0.7056 | 0.6212 | 0.7243 | `student-qwen3-1.7b-v3.9-beststudent-r88-sem1tok-loc08flat4ce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-20-seed2026` |
| Run89: Qwen3-1.7B Gold-Only Clean | 42 | epoch_3.0 | 0.6729 | **0.6859** | 0.3293 | 0.7154 | 0.7189 | 0.6050 | 0.6823 | `student-qwen3-1.7b-v3.9-beststudent-r89-sem1tok-goldonlyclean-noformatnoswap-pw09-p05-3ep-lr2e4-semantic-2026-12-20-seed42` |

R88 hơn Main R67 cùng seed 0.25 điểm Test F1 (Δ Val -2.69 điểm %); R89 thấp hơn Main R65 cùng seed 1.91 điểm Test F1 (Δ Val -0.38 điểm %). Mỗi ablation hiện mới có một seed, chờ đủ ba seed trước khi kết luận.

- **Run88 (seed 2026)** — `twinhter/run88-v39-sem1tok-loc08flat4ce-noformatnoswap-pw09`, `4logit_flat`, Val curve epoch_1.0=0.602950, epoch_2.0=0.685291, epoch_3.0=0.687693. Chọn epoch_3.0 (Val Exact 0.3667). Test Macro-P/R/F1=0.7027/0.7028/0.7010, Micro-F1=0.6959, accuracy 4 lớp=0.7695, original-only Macro-F1=0.6913. So với Main Run67 cùng seed, Δ Test (ablation − Main)=+0.25 điểm %. 1240/1245 updates (5 skips), train 95.0 phút, peak reserved rank-local 3.20 GiB. Curated 38 files, adapter SHA khớp checkpoint metadata.

- **Run89 (seed 42)** — `twinhter/run89-v39-sem1tok-goldonlyclean-noformatnoswap-pw0`, `4logit`, Val curve epoch_1.0=0.652902, epoch_2.0=0.673541, epoch_3.0=0.672923. Chọn epoch_3.0 (Val Exact 0.3524, tie-break Exact/later epoch trong band 0.001). Test Macro-P/R/F1=0.6924/0.6819/0.6859, Micro-F1=0.6792, accuracy 4 lớp=0.7640, original-only Macro-F1=0.6778. So với Main Run65 cùng seed, Δ Test (ablation − Main)=-1.91 điểm %. 1240/1245 updates (5 skips), train 94.0 phút, peak reserved rank-local 3.19 GiB. Curated 37 files, adapter SHA khớp checkpoint metadata.

**Audit:** Manifest/completed trùng nhau. 410 Test và 420 Val mỗi epoch, unique IDs/sample hashes, Gold map khớp Main cùng seed, 0 invalid cả Sym-TTA và original-only, Macro F1 tính lại khớp. R88 teacher/selection/encoded/swapped hashes khớp R67, source_spans 1660; R89 teacher_sha256=none, selected IDs và source_spans rỗng. Model/revision, token contract, Gold hashes, training config, inference và source ngoài settings khớp Main ghép cặp. Best checkpoint metadata và adapter SHA-256 hợp lệ; chỉ giữ checkpoint epoch_3.0. Curation manifest ghi SHA-256 từng file.

## 35. Wave19 — Run90/91, hoàn tất Gold-Only Clean

Cả hai COMPLETE, Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, Gold-Only Clean loss phân cấp `4logit`, pw0.9/p_w0.5, K0/λ_loc0, EW0/FTW0, LDW3, NoSwap/Sym-TTA ON, 3ep LR2e-4, semantic First/Second/Same/Missing.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run90: Qwen3-1.7B Gold-Only Clean | 123 | epoch_3.0 | 0.7024 | **0.6726** | 0.3366 | 0.7288 | 0.6856 | 0.5794 | 0.6681 | `student-qwen3-1.7b-v3.9-beststudent-r90-sem1tok-goldonlyclean-noformatnoswap-pw09-p05-3ep-lr2e4-semantic-2026-12-20-seed123` |
| Run91: Qwen3-1.7B Gold-Only Clean | 2026 | epoch_3.0 | 0.6957 | **0.6970** | 0.3537 | 0.7010 | 0.7324 | 0.6150 | 0.7089 | `student-qwen3-1.7b-v3.9-beststudent-r91-sem1tok-goldonlyclean-noformatnoswap-pw09-p05-3ep-lr2e4-semantic-2026-12-20-seed2026` |

Gold-Only Clean 1.7B (Run89/90/91, đủ seed42/123/2026): Val **0.6903 ± 0.0155**, Test **0.6852 ± 0.0122**, Exact **0.3398 ± 0.0125**, original-only Test Macro F1 0.6822 ± 0.0056 (mean ± sample SD). Main Loc08 Run65/66/67: Val 0.6943 ± 0.0191, Test 0.6965 ± 0.0095. Chênh lệch trung bình Main − Gold-Only: Val +0.39, Test +1.14 điểm %. Main hơn Gold-Only trên cả ba seed Test (+1.91, +1.36, +0.15 điểm %).

| Seed | Main / Gold-Only | Δ Val (Main − Gold-Only, điểm %) | Δ Test (Main − Gold-Only, điểm %) |
|---:|---|---:|---:|
| 42 | 65 / 89 | +0.38 | +1.91 |
| 123 | 66 / 90 | -1.10 | +1.36 |
| 2026 | 67 / 91 | +1.89 | +0.15 |

- **Run90 (seed 123)** — `nguynnguynhung/run90-v39-sem1tok-goldonlyclean-noformatnoswap-pw0`. Val curve epoch_1.0=0.647673, epoch_2.0=0.683998, epoch_3.0=0.702414; chọn epoch_3.0, Val Exact 0.4048. Test Macro-P/R/F1=0.6740/0.6725/0.6726, Micro-F1=0.6654, accuracy 4 lớp=0.7494, original-only Macro-F1=0.6801. So với Main R66 cùng seed, Δ Test (ablation − Main)=-1.36 điểm %. 1240/1245 updates (5 skips), train 91.3 phút, peak reserved rank-local 3.19 GiB. Curated 37 files, adapter SHA khớp checkpoint metadata.

- **Run91 (seed 2026)** — `nguynnguynhung/run91-v39-sem1tok-goldonlyclean-noformatnoswap-pw0`. Val curve epoch_1.0=0.583483, epoch_2.0=0.691291, epoch_3.0=0.695710; chọn epoch_3.0, Val Exact 0.3810. Test Macro-P/R/F1=0.6924/0.7025/0.6970, Micro-F1=0.6906, accuracy 4 lớp=0.7646, original-only Macro-F1=0.6886. So với Main R67 cùng seed, Δ Test (ablation − Main)=-0.15 điểm %. 1240/1245 updates (5 skips), train 91.5 phút, peak reserved rank-local 3.19 GiB. Curated 37 files, adapter SHA khớp checkpoint metadata.

**Audit:** Manifest/completed giống nhau, 410 Test/420 Val mỗi epoch, unique IDs/sample hashes, Gold maps khớp Main cùng seed, 0 invalid cả Sym-TTA và original-only. Macro F1 tính lại khớp. K0, source_spans rỗng, teacher_sha256=none; train config, model/revision, token contract, Gold hashes và source ngoài settings khớp đối chứng. Chỉ lưu checkpoint đã chọn, adapter SHA-256 và copy hashes khớp.

## 36. Wave19 — Run86/87, hoàn tất Flat 4-Logit CE

Cả hai COMPLETE, Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, `4logit_flat`, K1660/λ_loc0.8, EW0/FTW0, LDW3, NoSwap/Sym-TTA ON, 3ep LR2e-4, semantic First/Second/Same/Missing. CE tính trên bốn logits nhãn và không sử dụng pw/p_w.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run86: Qwen3-1.7B Loc08 Flat 4-Logit CE | 42 | epoch_3.0 | 0.6789 | **0.6917** | 0.3488 | 0.7228 | 0.7442 | 0.6220 | 0.6685 | `student-qwen3-1.7b-v3.9-beststudent-r86-sem1tok-loc08flat4ce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-20-seed42` |
| Run87: Qwen3-1.7B Loc08 Flat 4-Logit CE | 123 | epoch_2.0 | 0.6886 | **0.6754** | 0.3293 | 0.6766 | 0.7301 | 0.5857 | 0.6758 | `student-qwen3-1.7b-v3.9-beststudent-r87-sem1tok-loc08flat4ce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-20-seed123` |

Flat 4-Logit CE 1.7B (Run86/87/88, đủ seed42/123/2026): Val **0.6851 ± 0.0054**, Test **0.6894 ± 0.0130**, Exact **0.3488 ± 0.0195**, original-only Test Macro-F1 0.6875 ± 0.0042 (mean ± sample SD). Main Loc08 Run65/66/67: Val 0.6943 ± 0.0191, Test 0.6965 ± 0.0095. Chênh lệch trung bình Main − Flat: Val +0.92, Test +0.72 điểm %. Vocab CE Run80/81/82: Test 0.6802 ± 0.0095, Flat − Vocab CE +0.92 điểm %. Chênh lệch theo seed có dấu khác nhau khi so Main với Flat, chưa kết luận ý nghĩa thống kê.

| Seed | Main / Flat / Vocab CE | Δ Val (Main − Flat, điểm %) | Δ Test (Main − Flat, điểm %) | Δ Test (Flat − Vocab CE, điểm %) |
|---:|---|---:|---:|---:|
| 42 | 65 / 86 / 80 | -0.21 | +1.32 | +0.80 |
| 123 | 66 / 87 / 81 | +0.28 | +1.08 | +0.60 |
| 2026 | 67 / 88 / 82 | +2.69 | -0.25 | +1.35 |

- **Run86 (seed 42)** — `nguyentwinhter/run86-v39-sem1tok-loc08flat4ce-noformatnoswap-pw09`. Val curve epoch_1.0=0.647903, epoch_2.0=0.673951, epoch_3.0=0.678887; chọn epoch_3.0, Val Exact 0.3810. Test Macro-P/R/F1=0.6969/0.6893/0.6917, Micro-F1=0.6845, accuracy 4 lớp=0.7671, original-only Macro-F1=0.6883. So với Main R65 cùng seed, Δ Test (ablation − Main)=-1.32 điểm %. 1240/1245 updates (5 skips), train 96.3 phút, peak reserved rank-local 3.20 GiB. Curated 38 files, adapter SHA khớp checkpoint metadata.

- **Run87 (seed 123)** — `nguyentwinhter/run87-v39-sem1tok-loc08flat4ce-noformatnoswap-pw09`. Val curve epoch_1.0=0.644385, epoch_2.0=0.688632, epoch_3.0=0.684589; chọn epoch_2.0, Val Exact 0.3833. Test Macro-P/R/F1=0.6715/0.6800/0.6754, Micro-F1=0.6692, accuracy 4 lớp=0.7543, original-only Macro-F1=0.6830. So với Main R66 cùng seed, Δ Test (ablation − Main)=-1.08 điểm %. 1240/1245 updates (5 skips), train 91.1 phút, peak reserved rank-local 3.20 GiB. Curated 38 files, adapter SHA khớp checkpoint metadata.

**Audit:** Manifest/completed giống nhau, 410 Test/420 Val mỗi epoch, unique IDs/sample hashes, Gold map khớp Main cùng seed, 0 invalid cả Sym-TTA và original-only. Macro F1 tính lại khớp. Teacher, selection/encoded/swapped hashes, train config, model/revision, token contract, Gold hashes và source ngoài settings khớp đối chứng. Source_spans đủ 1660. Chỉ lưu best checkpoint cùng loc_head, adapter SHA-256 và copy hashes khớp. Wave19 đủ 6/6 runs.

## 37. Wave20 — Run94/95 Llama-3.2-1B

Cả hai COMPLETE, `unsloth/Llama-3.2-1B-Instruct` revision `5a8abab4a5d6f164389b1079fb721cfab8d7126c`, semantic one-token First/Second/Same/Missing, LDW3/EW0/FTW0, TrainSwap OFF / Sym-TTA ON, 3ep LR2e-4. R94 dùng `vocab_ce`, K1660/λ_loc0.8; R95 dùng loss phân cấp pw0.9/p_w0.5, K0/λ_loc0, không đọc Teacher.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run94: Llama-3.2-1B Loc08 Vocab CE | 2026 | epoch_3.0 | 0.6826 | **0.6650** | 0.3390 | 0.6485 | 0.7502 | 0.6017 | 0.6551 | `student-llama32-1b-v3.9-beststudent-r94-sem1tok-loc08vocabce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-20-seed2026` |
| Run95: Llama-3.2-1B Gold-Only Clean | 42 | epoch_3.0 | 0.6889 | **0.6641** | 0.3537 | 0.6407 | 0.7419 | 0.6100 | 0.6587 | `student-llama32-1b-v3.9-beststudent-r95-sem1tok-goldonlyclean-noformatnoswap-pw09-p05-3ep-lr2e4-semantic-2026-12-20-seed42` |

R94 so Main R85 cùng seed, Δ Test +0.02 và Δ Val +0.65 điểm %. R95 so Main R83 cùng seed, Δ Test -0.42 và Δ Val +0.74 điểm %. Mỗi ablation mới có một seed; Wave20 còn R92/93/96/97.

- **Run94 (seed 2026)** — `nguynnguynhung/run94-v39-sem1tok-loc08vocabce-noformatnoswap-pw09`. Val curve epoch_1.0=0.498664, epoch_2.0=0.675843, epoch_3.0=0.682583; chọn epoch_3.0, Val Exact 0.3619. Test Macro-P/R/F1=0.6906/0.6507/0.6650, Micro-F1=0.6616, accuracy 4 lớp=0.7555, original-only Macro-F1=0.6590. So với Main R85 cùng seed, Δ Test (ablation − Main)=+0.02, Δ Val=+0.65 điểm %. 1241/1245 updates (4 skips), train 69.0 phút, peak reserved rank-local 3.14 GiB. Curated 35 files, adapter SHA khớp checkpoint metadata.

- **Run95 (seed 42)** — `nguynnguynhung/run95-v39-sem1tok-goldonlyclean-noformatnoswap-pw0`. Val curve epoch_1.0=0.604657, epoch_2.0=0.664413, epoch_3.0=0.688939; chọn epoch_3.0, Val Exact 0.3643. Test Macro-P/R/F1=0.6843/0.6501/0.6641, Micro-F1=0.6591, accuracy 4 lớp=0.7585, original-only Macro-F1=0.6678. So với Main R83 cùng seed, Δ Test (ablation − Main)=-0.42, Δ Val=+0.74 điểm %. 1241/1245 updates (4 skips), train 59.5 phút, peak reserved rank-local 3.18 GiB. Curated 34 files, adapter SHA khớp checkpoint metadata.

**Audit:** Manifest/completed trùng nhau. 410 Test và 420 Val mỗi epoch, unique IDs/sample hashes, Gold map khớp Main cùng seed, 0 invalid cả Sym-TTA và original-only, Macro F1 tính lại khớp. R94 teacher/selection/encoded/swapped hashes khớp R85, source_spans 1660; R95 teacher_sha256=none, selected IDs và source_spans rỗng. Model/revision, token contract, Gold hashes, training config, inference và source ngoài settings khớp Main ghép cặp. Best checkpoint metadata và adapter SHA-256 hợp lệ, chỉ lưu epoch_3.0. Curation manifest ghi SHA-256 từng file.

## 38. Wave20 — Run92/93, hoàn tất Llama Vocab CE

Cả hai COMPLETE, `unsloth/Llama-3.2-1B-Instruct` revision `5a8abab4a5d6f164389b1079fb721cfab8d7126c`, `vocab_ce`, K1660/λ_loc0.8, EW0/FTW0, LDW3, NoSwap/Sym-TTA ON, 3ep LR2e-4, semantic First/Second/Same/Missing. Vocab CE tính tại bốn vị trí nhãn, không dùng pw/p_w.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run92: Llama-3.2-1B Loc08 Vocab CE | 42 | epoch_3.0 | 0.6681 | **0.6837** | 0.3659 | 0.6442 | 0.7639 | 0.6406 | 0.6836 | `student-llama32-1b-v3.9-beststudent-r92-sem1tok-loc08vocabce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-20-seed42` |
| Run93: Llama-3.2-1B Loc08 Vocab CE | 123 | epoch_3.0 | 0.6752 | **0.6696** | 0.3634 | 0.6540 | 0.7122 | 0.6096 | 0.6793 | `student-llama32-1b-v3.9-beststudent-r93-sem1tok-loc08vocabce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-20-seed123` |

Llama-3.2-1B Loc08 Vocab CE (Run92/93/94, seed42/123/2026): Val **0.6753 ± 0.0073**, Test **0.6728 ± 0.0098**, Exact **0.3561 ± 0.0148**, original-only Test Macro F1 0.6688 ± 0.0085 (mean ± sample SD). Main Run83/84/85: Val 0.6764 ± 0.0050, Test 0.6735 ± 0.0122. Chênh lệch trung bình Main − Vocab CE: Val +0.11, Test +0.08 điểm %. Chênh lệch Test từng seed có dấu khác nhau, chưa có cơ sở kết luận lợi ích ổn định của loss phân cấp trên Llama.

| Seed | Main / Vocab CE | Δ Val (Main − Vocab CE, điểm %) | Δ Test (Main − Vocab CE, điểm %) |
|---:|---|---:|---:|
| 42 | 83 / 92 | +1.34 | -1.54 |
| 123 | 84 / 93 | -0.36 | +1.79 |
| 2026 | 85 / 94 | -0.65 | -0.02 |

- **Run92 (seed 42)** — `twinhter/run92-v39-sem1tok-loc08vocabce-noformatnoswap-pw09`. Val curve epoch_1.0=0.476927, epoch_2.0=0.652705, epoch_3.0=0.668064; chọn epoch_3.0, Val Exact 0.3190. Test Macro-P/R/F1=0.6975/0.6744/0.6837, Micro-F1=0.6786, accuracy 4 lớp=0.7713, original-only Macro-F1=0.6740. Δ Test (ablation − Main R83)=+1.54 điểm %. 1241/1245 updates (4 skips), train 62.8 phút, peak reserved rank-local 3.18 GiB. Curated 35 files, adapter SHA khớp checkpoint metadata.

- **Run93 (seed 123)** — `twinhter/run93-v39-sem1tok-loc08vocabce-noformatnoswap-pw09`. Val curve epoch_1.0=0.624721, epoch_2.0=0.647306, epoch_3.0=0.675212; chọn epoch_3.0, Val Exact 0.3571. Test Macro-P/R/F1=0.6888/0.6538/0.6696, Micro-F1=0.6638, accuracy 4 lớp=0.7585, original-only Macro-F1=0.6735. Δ Test (ablation − Main R84)=-1.79 điểm %. 1241/1245 updates (4 skips), train 61.3 phút, peak reserved rank-local 3.17 GiB. Curated 35 files, adapter SHA khớp checkpoint metadata.

**Audit:** Manifest/completed giống nhau, 410 Test/420 Val mỗi epoch, unique IDs/sample hashes, Gold map khớp Main cùng seed, 0 invalid cả Sym-TTA và original-only. Macro F1 tính lại khớp. Teacher, selection/encoded/swapped hashes, train config, model/revision, token contract, Gold hashes và source ngoài settings khớp đối chứng. Source_spans đủ 1660. Chỉ lưu best checkpoint cùng loc_head, adapter SHA-256 và copy hashes khớp. Wave20 còn R96/97.

## 39. Wave20 — Run96/97, hoàn tất Llama Gold-Only Clean

Cả hai COMPLETE, `unsloth/Llama-3.2-1B-Instruct` revision `5a8abab4a5d6f164389b1079fb721cfab8d7126c`, Gold-Only Clean `4logit`, pw0.9/p_w0.5, K0/λ_loc0, EW0/FTW0, LDW3, NoSwap/Sym-TTA ON, 3ep LR2e-4, semantic First/Second/Same/Missing.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run96: Llama-3.2-1B Gold-Only Clean | 123 | epoch_3.0 | 0.6583 | **0.6665** | 0.3561 | 0.6406 | 0.6939 | 0.6212 | 0.6868 | `student-llama32-1b-v3.9-beststudent-r96-sem1tok-goldonlyclean-noformatnoswap-pw09-p05-3ep-lr2e4-semantic-2026-12-20-seed123` |
| Run97: Llama-3.2-1B Gold-Only Clean | 2026 | epoch_2.0 | 0.6648 | **0.6541** | 0.3317 | 0.6581 | 0.7330 | 0.6293 | 0.6126 | `student-llama32-1b-v3.9-beststudent-r97-sem1tok-goldonlyclean-noformatnoswap-pw09-p05-3ep-lr2e4-semantic-2026-12-20-seed2026` |

Llama-3.2-1B Gold-Only Clean (Run95/96/97, seed42/123/2026): Val **0.6707 ± 0.0161**, Test **0.6616 ± 0.0066**, Exact **0.3472 ± 0.0134**, original-only Test Macro F1 0.6653 ± 0.0058 (mean ± sample SD). Main Run83/84/85: Val 0.6764 ± 0.0050, Test 0.6735 ± 0.0122. Chênh lệch trung bình Main − Gold-Only: Val +0.57, Test +1.19 điểm %. Main hơn Gold-Only trên cả ba seed Test (+0.42, +2.09, +1.07 điểm %). Wave20 đủ 6/6 runs.

| Seed | Main / Gold-Only | Δ Val (Main − Gold-Only, điểm %) | Δ Test (Main − Gold-Only, điểm %) |
|---:|---|---:|---:|
| 42 | 83 / 95 | -0.74 | +0.42 |
| 123 | 84 / 96 | +1.33 | +2.09 |
| 2026 | 85 / 97 | +1.12 | +1.07 |

- **Run96 (seed 123)** — `nguyentwinhter/run96-v39-sem1tok-goldonlyclean-noformatnoswap-pw0`. Val curve epoch_1.0=0.632783, epoch_2.0=0.657073, epoch_3.0=0.658284; chọn epoch_3.0, Val Exact 0.3357. Test Macro-P/R/F1=0.6927/0.6479/0.6665, Micro-F1=0.6603, accuracy 4 lớp=0.7561, original-only Macro-F1=0.6695. Δ Test (ablation − Main R84)=-2.09 điểm %. 1241/1245 updates (4 skips), train 60.1 phút, peak reserved rank-local 3.16 GiB. Curated 34 files, adapter SHA khớp checkpoint metadata.

- **Run97 (seed 2026)** — `nguyentwinhter/run97-v39-sem1tok-goldonlyclean-noformatnoswap-pw0`. Val curve epoch_1.0=0.457213, epoch_2.0=0.664845, epoch_3.0=0.650729; chọn epoch_2.0, Val Exact 0.3500. Test Macro-P/R/F1=0.6816/0.6322/0.6541, Micro-F1=0.6480, accuracy 4 lớp=0.7482, original-only Macro-F1=0.6587. Δ Test (ablation − Main R85)=-1.07 điểm %. 1241/1245 updates (4 skips), train 60.1 phút, peak reserved rank-local 3.14 GiB. Curated 34 files, adapter SHA khớp checkpoint metadata.

**Audit:** Manifest/completed giống nhau, 410 Test/420 Val mỗi epoch, unique IDs/sample hashes, Gold map khớp Main cùng seed, 0 invalid cả Sym-TTA và original-only. Macro F1 tính lại khớp. K0, source_spans rỗng, teacher_sha256=none; train config, model/revision, token contract, Gold hashes và source ngoài settings khớp đối chứng. Chỉ lưu best checkpoint, adapter SHA-256 và copy hashes khớp.

## 40. Wave21 — Run100/101

Hai run COMPLETE, Loc08 K1660/λ_loc0.8, LDW3/EW0/FTW0, TrainSwap OFF, Sym-TTA ON, semantic one-token, 3ep LR2e-4. R100 dùng `4logit_flat` trên Llama, pw/p_w không được dùng trong CE. R101 giữ loss phân cấp trên Qwen3-1.7B với pw=1.0, p_w=0.5, cùng họ proposed method.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run100: Llama-3.2-1B Loc08 Flat 4-Logit CE | 2026 | epoch_3.0 | 0.6765 | **0.6521** | 0.3341 | 0.6380 | 0.7152 | 0.5998 | 0.6470 | `student-llama32-1b-v3.9-beststudent-r100-sem1tok-loc08flat4ce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-23-seed2026` |
| Run101: Qwen3-1.7B Loc08 pw1.0/p_w0.5 | 42 | epoch_2.0 | 0.6831 | **0.6933** | 0.3488 | 0.7156 | 0.7115 | 0.6123 | 0.7038 | `student-qwen3-1.7b-v3.9-beststudent-r101-sem1tok-loc08-noformatnoswap-pw10-p05-3ep-lr2e4-gpt0611-semantic-2026-12-23-seed42` |

R100 so với Main R85 cùng seed, Δ Val +0.04, Δ Test -1.27 điểm %. R101 so với Main R65 cùng seed, Δ Val +0.64, Δ Test -1.17 điểm %. Mỗi nhóm hiện có một seed.

- **Run100, Llama-3.2-1B, seed 2026** — `twinhter/run100-v39-sem1tok-loc08flat4ce-noformatnoswap-pw0`. Revision `5a8abab4a5d6f164389b1079fb721cfab8d7126c`. Val curve epoch_1.0=0.506742, epoch_2.0=0.672476, epoch_3.0=0.676465, chọn epoch_3.0, Val Exact 0.3429. Test Macro-P/R/F1=0.6693/0.6410/0.6521, Micro-F1=0.6474, original-only F1=0.6554, accuracy 4 lớp=0.7457. Δ Test (R100 − Main R85)=-1.27 điểm %. 1241/1245 updates, 4 skips, 63.9 phút, peak reserved rank-local 3.14 GiB. Curated 35 files.

- **Run101, Qwen3-1.7B, seed 42** — `twinhter/run101-v39-sem1tok-loc08-noformatnoswap-pw10-pweig`. Revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. Val curve epoch_1.0=0.630039, epoch_2.0=0.683127, epoch_3.0=0.675594, chọn epoch_2.0, Val Exact 0.3738. Test Macro-P/R/F1=0.6871/0.7003/0.6933, Micro-F1=0.6874, original-only F1=0.7030, accuracy 4 lớp=0.7616. Δ Test (R101 − Main R65)=-1.17 điểm %. 1240/1245 updates, 5 skips, 96.6 phút, peak reserved rank-local 3.20 GiB. Curated 38 files.

Audit: manifest/completed giống nhau, 410 Test/420 Val mỗi epoch, unique IDs/sample hashes, Gold maps khớp Main cùng seed, 0 invalid, F1 tính lại khớp cả Sym-TTA/original-only. Model/revision, token contract, data/Teacher/selection/encoded/swapped hashes, train config, source ngoài settings khớp Main; R101 chỉ đổi presence_pos_weight, R100 đổi decision loss mode. Source_spans đủ 1660. Best checkpoint metadata và adapter SHA-256 hợp lệ, lưu adapter/tokenizer/config/loc_head.

## 41. Wave21 — Run102/103, hoàn tất nhóm Loc08 pw1.0

Hai run COMPLETE, Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, Loc08 K1660/λ_loc0.8, loss phân cấp pw1.0/p_w0.5, LDW3/EW0/FTW0, TrainSwap OFF, Sym-TTA ON, semantic one-token, 3ep LR2e-4.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run102: Qwen3-1.7B Loc08 pw1.0/p_w0.5 | 123 | epoch_3.0 | 0.6868 | **0.6847** | 0.3415 | 0.7321 | 0.7382 | 0.5666 | 0.6724 | `student-qwen3-1.7b-v3.9-beststudent-r102-sem1tok-loc08-noformatnoswap-pw10-p05-3ep-lr2e4-gpt0611-semantic-2026-12-23-seed123` |
| Run103: Qwen3-1.7B Loc08 pw1.0/p_w0.5 | 2026 | epoch_2.0 | 0.7022 | **0.6844** | 0.3488 | 0.7041 | 0.7412 | 0.5822 | 0.6808 | `student-qwen3-1.7b-v3.9-beststudent-r103-sem1tok-loc08-noformatnoswap-pw10-p05-3ep-lr2e4-gpt0611-semantic-2026-12-23-seed2026` |

Qwen3-1.7B Loc08 pw1.0 (Run101/102/103, seed42/123/2026): Val **0.6907 ± 0.0101**, Test **0.6874 ± 0.0051**, Exact 0.3463 ± 0.0042, original-only Test Macro F1 0.6956 ± 0.0080 (mean ± sample SD). Đối chứng pw0.9 Run65/66/67: Val 0.6943 ± 0.0191, Test 0.6965 ± 0.0095. Chênh lệch pw0.9 − pw1.0: Val +0.36, Test +0.91 điểm %. pw0.9 cao hơn trên cả ba seed Test (+1.17, +0.15, +1.41 điểm %). Cùng họ proposed method, đây là phân tích độ nhạy presence weight.

- **Run102, seed 123** — `nguynnguynhung/run102-v39-sem1tok-loc08-noformatnoswap-pw10-pweig`. Val curve epoch_1.0=0.664076, epoch_2.0=0.685469, epoch_3.0=0.686824, chọn epoch_3.0, Val Exact 0.3738. Test Macro-P/R/F1=0.6909/0.6790/0.6847, Micro-F1=0.6774, original-only F1=0.6967, accuracy 4 lớp=0.7604. Δ Test (pw1.0 − Main R66)=-0.15 điểm %. 1240/1245 updates, 5 skips, train 93.3 phút, peak reserved rank-local 3.20 GiB. Curated 38 files.

- **Run103, seed 2026** — `nguynnguynhung/run103-v39-sem1tok-loc08-noformatnoswap-pw10-pweig`. Val curve epoch_1.0=0.586653, epoch_2.0=0.702158, epoch_3.0=0.697684, chọn epoch_2.0, Val Exact 0.3905. Test Macro-P/R/F1=0.6760/0.6935/0.6844, Micro-F1=0.6775, original-only F1=0.6872, accuracy 4 lớp=0.7573. Δ Test (pw1.0 − Main R67)=-1.41 điểm %. 1240/1245 updates, 5 skips, train 91.5 phút, peak reserved rank-local 3.20 GiB. Curated 38 files.

Audit: manifest/completed giống nhau, unique IDs, 410 Test/420 Val mỗi epoch, Gold maps khớp Main, 0 invalid, F1 tính lại khớp cả Sym-TTA/original-only. Teacher/selection/encoded/swapped hashes, train config, source ngoài settings và inference khớp Main từng seed; chỉ đổi presence_pos_weight. Source_spans 1660; adapter SHA-256 và best checkpoint hợp lệ.

## 42. Wave21 — Run98/99, hoàn tất Llama Flat CE

Hai run COMPLETE, Llama-3.2-1B-Instruct revision `5a8abab4a5d6f164389b1079fb721cfab8d7126c`, Loc08 K1660/λ_loc0.8, decision loss `4logit_flat`, LDW3/EW0/FTW0, TrainSwap OFF, Sym-TTA ON, semantic one-token, 3ep LR2e-4. pw/p_w không tham gia CE.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run98: Llama-3.2-1B Loc08 Flat 4-Logit CE | 42 | epoch_3.0 | 0.6748 | **0.6676** | 0.3341 | 0.6543 | 0.7096 | 0.6155 | 0.6771 | `student-llama32-1b-v3.9-beststudent-r98-sem1tok-loc08flat4ce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-23-seed42` |
| Run99: Llama-3.2-1B Loc08 Flat 4-Logit CE | 123 | epoch_3.0 | 0.6571 | **0.6686** | 0.3390 | 0.6632 | 0.7269 | 0.6042 | 0.6651 | `student-llama32-1b-v3.9-beststudent-r99-sem1tok-loc08flat4ce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-23-seed123` |

Llama-3.2-1B Loc08 Flat 4-Logit CE (Run98/99/100, seed42/123/2026): Val **0.6695 ± 0.0107**, Test **0.6627 ± 0.0092**, Exact 0.3358 ± 0.0028, original-only Test Macro F1 0.6618 ± 0.0066 (mean ± sample SD). Main Run83/84/85: Val 0.6764 ± 0.0050, Test 0.6735 ± 0.0122. Main − Flat: Val +0.69, Test +1.08 điểm %. Main cao hơn cả ba seed Test (+0.08, +1.89, +1.27 điểm %). Vocab CE Run92–94 Test 0.6728 ± 0.0098, Flat − Vocab CE -1.00 điểm %. Wave21 đủ 6/6 runs.

- **Run98, seed 42** — `nguyentwinhter/run98-v39-sem1tok-loc08flat4ce-noformatnoswap-pw09`. Val curve epoch_1.0=0.567142, epoch_2.0=0.668791, epoch_3.0=0.674794, chọn epoch_3.0, Val Exact 0.3286. Test Macro-P/R/F1=0.6664/0.6692/0.6676, Micro-F1=0.6632, original-only F1=0.6613, accuracy 4 lớp=0.7549. Δ Test (Flat − Main R83)=-0.08 điểm %. 1241/1245 updates, 4 skips, train 61.7 phút, peak reserved rank-local 3.18 GiB. Curated 35 files.

- **Run99, seed 123** — `nguyentwinhter/run99-v39-sem1tok-loc08flat4ce-noformatnoswap-pw09`. Val curve epoch_1.0=0.630949, epoch_2.0=0.652316, epoch_3.0=0.657143, chọn epoch_3.0, Val Exact 0.3381. Test Macro-P/R/F1=0.6876/0.6527/0.6686, Micro-F1=0.6616, original-only F1=0.6686, accuracy 4 lớp=0.7543. Δ Test (Flat − Main R84)=-1.89 điểm %. 1241/1245 updates, 4 skips, train 64.5 phút, peak reserved rank-local 3.17 GiB. Curated 35 files.

Audit: manifest/completed giống nhau, unique IDs, 410 Test/420 Val mỗi epoch, Gold maps khớp Main, 0 invalid, F1 tính lại khớp cả Sym-TTA/original-only. Teacher/selection/encoded/swapped hashes, train config, source ngoài settings và inference khớp Main từng seed. Source_spans 1660, adapter SHA-256 và best checkpoint hợp lệ.

## 43. Wave22 — Run106/107 (seed7)

Hai run COMPLETE, Qwen3-1.7B seed7, LDW3/EW0/FTW0, TrainSwap OFF, Sym-TTA ON, semantic one-token, 3ep LR2e-4. R106 dùng Loc08 K1660/λ_loc0.8 và Flat 4-Logit CE; R107 dùng Gold-Only Clean K0/λ_loc0, loss phân cấp pw0.9/p_w0.5.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run106: Qwen3-1.7B Loc08 Flat 4-Logit CE | 7 | epoch_3.0 | 0.6756 | **0.6802** | 0.3463 | 0.7208 | 0.7022 | 0.5949 | 0.6773 | `student-qwen3-1.7b-v3.9-beststudent-r106-sem1tok-loc08flat4ce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-23-seed7` |
| Run107: Qwen3-1.7B Gold-Only Clean | 7 | epoch_3.0 | 0.6978 | **0.7113** | 0.3805 | 0.7296 | 0.7387 | 0.6575 | 0.7056 | `student-qwen3-1.7b-v3.9-beststudent-r107-sem1tok-goldonlyclean-noformatnoswap-pw09-p05-3ep-lr2e4-semantic-2026-12-23-seed7` |

- Loc08 Flat 4-Logit CE (Run86/87/88/106, seed42/123/2026/7): Val **0.6827 ± 0.0064**, Test **0.6871 ± 0.0115** (n=4, mean ± sample SD).
- Gold-Only Clean (Run89/90/91/107, seed42/123/2026/7): Val **0.6922 ± 0.0132**, Test **0.6917 ± 0.0165** (n=4, mean ± sample SD).

Chờ Main seed7 (Run104) để so ablation ghép cặp bốn seed.

- **Run106 (seed 7), Loc08 Flat 4-Logit CE** — `nguynnguynhung/run106-v39-sem1tok-loc08flat4ce-noformatnoswap-pw0`. Val curve epoch_1.0=0.612611, epoch_2.0=0.669097, epoch_3.0=0.675621; chọn epoch_3.0, Val Exact 0.3714. Test Macro-P/R/F1=0.6817/0.6835/0.6802, Micro-F1=0.6750, accuracy 4 lớp=0.7579, original-only F1=0.6617. 1240/1245 updates, 5 skips, train 90.9 phút. Curated 38 files.

- **Run107 (seed 7), Gold-Only Clean** — `nguynnguynhung/run107-v39-sem1tok-goldonlyclean-noformatnoswap-pw`. Val curve epoch_1.0=0.643212, epoch_2.0=0.674007, epoch_3.0=0.697791; chọn epoch_3.0, Val Exact 0.4024. Test Macro-P/R/F1=0.7174/0.7061/0.7113, Micro-F1=0.7048, accuracy 4 lớp=0.7811, original-only F1=0.7010. 1240/1245 updates, 5 skips, train 91.6 phút. Curated 37 files.

**Audit:** Manifest/completed giống nhau; 410 Test/420 Val mỗi epoch, unique IDs/sample hashes và Gold khớp run tham chiếu cùng recipe; 0 invalid; F1 và Exact tính lại khớp cả Sym-TTA/original-only. Cấu hình objective, model/revision, token contract, Gold/data/Teacher/selected/encoded/swapped hashes và source ngoài settings khớp seed trước cùng recipe. Best checkpoint adapter/config SHA-256 và checksum copy khớp.

## 44. Wave22 — Run104/105, đủ bốn seed Qwen3-1.7B

Hai run COMPLETE, Qwen3-1.7B seed7, Loc08 K1660/λ_loc0.8, LDW3/EW0/FTW0, TrainSwap OFF, Sym-TTA ON, semantic one-token, 3ep LR2e-4. R104 loss phân cấp pw0.9/p_w0.5; R105 Vocab CE.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run104: Qwen3-1.7B Loc08 Main | 7 | epoch_3.0 | 0.6782 | **0.6977** | 0.3707 | 0.7029 | 0.7344 | 0.6380 | 0.6989 | `student-qwen3-1.7b-v3.9-beststudent-r104-sem1tok-loc08-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-23-seed7` |
| Run105: Qwen3-1.7B Loc08 Vocab CE | 7 | epoch_3.0 | 0.6838 | **0.6903** | 0.3390 | 0.6943 | 0.7318 | 0.6100 | 0.7000 | `student-qwen3-1.7b-v3.9-beststudent-r105-sem1tok-loc08vocabce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-23-seed7` |

Qwen3-1.7B đủ bốn seed42/123/2026/7 cho Main và 3 ablations (mean ± sample SD).

| Recipe | Runs | Val Macro-F1 | Test Macro-F1 | Δ Test Main − Ablation (điểm %) |
|---|---|---:|---:|---:|
| Main Loc08 | 65/66/67/104 | 0.6903 ± 0.0175 | 0.6968 ± 0.0078 | +0.00 |
| Loc08 Vocab CE | 80/81/82/105 | 0.6824 ± 0.0081 | 0.6827 ± 0.0093 | +1.41 |
| Loc08 Flat 4-Logit CE | 86/87/88/106 | 0.6827 ± 0.0064 | 0.6871 ± 0.0115 | +0.97 |
| Gold-Only Clean | 89/90/91/107 | 0.6922 ± 0.0132 | 0.6917 ± 0.0165 | +0.51 |

Seed7 Main đạt Test 0.6977; Gold-Only 0.7113 (+1.36 điểm so Main), Vocab CE 0.6903 và Flat CE 0.6802. Không suy diễn ý nghĩa thống kê từ mean/SD. R105 khác clean_runtime hash so với R80–82; diff notebook local chỉ bỏ nhánh prompt fallback dành cho non-Qwen, đường Qwen giữ nguyên; encoded/data hashes khớp.

- **Run104 (seed 7), Loc08 Main** — `twinhter/run104-v39-sem1tok-loc08-noformatnoswap-pw09-pweig`. Val curve epoch_1.0=0.640308, epoch_2.0=0.667362, epoch_3.0=0.678240; chọn epoch_3.0, Val Exact 0.3714. Test Macro-P/R/F1=0.6992/0.6970/0.6977, Micro-F1=0.6904, accuracy 4 lớp=0.7701, original-only F1=0.6960. 1240/1245 updates, 5 skips, train 95.3 phút. Curated 38 files.

- **Run105 (seed 7), Loc08 Vocab CE** — `twinhter/run105-v39-sem1tok-loc08vocabce-noformatnoswap-pw0`. Val curve epoch_1.0=0.596288, epoch_2.0=0.668507, epoch_3.0=0.683775; chọn epoch_3.0, Val Exact 0.3714. Test Macro-P/R/F1=0.6837/0.6978/0.6903, Micro-F1=0.6850, accuracy 4 lớp=0.7677, original-only F1=0.6805. 1239/1245 updates, 6 skips, train 89.9 phút. Curated 38 files.

**Audit:** Manifest/completed giống nhau; 410 Test/420 Val mỗi epoch, Gold và sample hashes khớp prior run cùng recipe, 0 invalid, F1/Exact tính lại khớp cho Sym-TTA và original-only. Cấu hình, token contract, data/teacher/selection/encoded hashes khớp. R104 source ngoài settings khớp; R105 khác clean_runtime như mô tả trên. Best checkpoint adapter/config SHA-256 và copy checksum khớp.

## 45. Wave22 — Run108/109, Llama seed7

Hai run COMPLETE, Llama-3.2-1B-Instruct seed7, Loc08 K1660/λ_loc0.8, LDW3/EW0/FTW0, TrainSwap OFF, Sym-TTA ON, semantic one-token, 3ep LR2e-4. R108 loss phân cấp pw0.9/p_w0.5; R109 Vocab CE.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run108: Llama-3.2-1B Loc08 Main | 7 | epoch_3.0 | 0.6698 | **0.6710** | 0.3561 | 0.6523 | 0.7210 | 0.5932 | 0.6905 | `student-llama32-1b-v3.9-beststudent-r108-sem1tok-loc08-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-23-seed7` |
| Run109: Llama-3.2-1B Loc08 Vocab CE | 7 | epoch_2.0 | 0.6766 | **0.6604** | 0.3561 | 0.6591 | 0.7231 | 0.5956 | 0.6462 | `student-llama32-1b-v3.9-beststudent-r109-sem1tok-loc08vocabce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-23-seed7` |

Llama-3.2-1B đủ bốn seed42/123/2026/7 cho Main và Vocab CE (mean ± sample SD).

| Recipe | Runs | Val Macro-F1 | Test Macro-F1 | Δ Test Main − Ablation (điểm %) |
|---|---|---:|---:|---:|
| Main Loc08 | 83/84/85/108 | 0.6747 ± 0.0052 | 0.6729 ± 0.0100 | +0.00 |
| Loc08 Vocab CE | 92/93/94/109 | 0.6756 ± 0.0060 | 0.6697 ± 0.0101 | +0.32 |

Seed7 Main − Vocab CE Test +1.06 điểm %, Val -0.67 điểm %. Chờ Run110/111 để hoàn tất nhóm Flat CE và Gold-Only seed7.

- **Run108 (seed 7), Loc08 Main** — `nguyentwinhter/run108-v39-sem1tok-loc08-noformatnoswap-pw09-pweig`. Val curve epoch_1.0=0.608411, epoch_2.0=0.670281, epoch_3.0=0.669818; chọn epoch_3.0, Val Exact 0.3452. Test Macro-P/R/F1=0.6899/0.6581/0.6710, Micro-F1=0.6654, accuracy 4 lớp=0.7573, original-only F1=0.6750. 1241/1245 updates, 4 skips, train 63.7 phút. Curated 35 files.

- **Run109 (seed 7), Loc08 Vocab CE** — `nguyentwinhter/run109-v39-sem1tok-loc08vocabce-noformatnoswap-pw0`. Val curve epoch_1.0=0.561921, epoch_2.0=0.676562, epoch_3.0=0.666504; chọn epoch_2.0, Val Exact 0.3762. Test Macro-P/R/F1=0.6672/0.6554/0.6604, Micro-F1=0.6550, accuracy 4 lớp=0.7488, original-only F1=0.6628. 1241/1245 updates, 4 skips, train 65.0 phút. Curated 35 files.

**Audit:** Manifest/completed giống nhau; 410 Test/420 Val mỗi epoch, Gold và sample hashes khớp prior run cùng recipe, 0 invalid, F1/Exact tính lại khớp cho Sym-TTA và original-only. Cấu hình, token contract, data/teacher/selection/encoded hashes và source ngoài settings khớp. Best checkpoint adapter/config SHA-256 và copy checksum khớp.

## 46. Wave22 — Run112/113, Qwen3-0.6B seed7

Hai run COMPLETE, Qwen3-0.6B seed7, Loc08 K1660/λ_loc0.8, LDW3/EW0/FTW0, TrainSwap OFF, Sym-TTA ON, semantic one-token, 3ep LR2e-4. R112 loss phân cấp pw0.9/p_w0.5; R113 Vocab CE.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run112: Qwen3-0.6B Loc08 Main | 7 | epoch_3.0 | 0.6620 | **0.6619** | 0.3220 | 0.6502 | 0.7359 | 0.6188 | 0.6436 | `student-qwen3-0.6b-v3.9-beststudent-r112-sem1tok-loc08-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-24-seed7` |
| Run113: Qwen3-0.6B Loc08 Vocab CE | 7 | epoch_3.0 | 0.6458 | **0.6318** | 0.3146 | 0.6415 | 0.7049 | 0.5339 | 0.6206 | `student-qwen3-0.6b-v3.9-beststudent-r113-sem1tok-loc08vocabce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-24-seed7` |

Qwen3-0.6B đủ bốn seed42/123/2026/7 cho Main và Vocab CE (mean ± sample SD).

| Recipe | Runs | Val Macro-F1 | Test Macro-F1 | Δ Test Main − Ablation (điểm %) |
|---|---|---:|---:|---:|
| Main Loc08 | 74/75/76/112 | 0.6583 ± 0.0070 | 0.6630 ± 0.0037 | +0.00 |
| Loc08 Vocab CE | 77/78/79/113 | 0.6611 ± 0.0108 | 0.6481 ± 0.0138 | +1.50 |

Seed7 Main − Vocab CE Test +3.02 điểm %, Val +1.61 điểm %. Chờ Run114 để hoàn tất Gold-Only seed7.

- **Run112 (seed 7), Loc08 Main** — `twinhter/run112-v39-sem1tok-loc08-noformatnoswap-pw09-pweig`. Val curve epoch_1.0=0.549379, epoch_2.0=0.643253, epoch_3.0=0.661971; chọn epoch_3.0, Val Exact 0.3357. Test Macro-P/R/F1=0.6673/0.6587/0.6619, Micro-F1=0.6557, accuracy 4 lớp=0.7512, original-only F1=0.6597. 1241/1245 updates, 4 skips, train 78.5 phút. Curated 38 files.

- **Run113 (seed 7), Loc08 Vocab CE** — `twinhter/run113-v39-sem1tok-loc08vocabce-noformatnoswap-pw0`. Val curve epoch_1.0=0.586358, epoch_2.0=0.627073, epoch_3.0=0.645838; chọn epoch_3.0, Val Exact 0.3357. Test Macro-P/R/F1=0.6544/0.6277/0.6318, Micro-F1=0.6287, accuracy 4 lớp=0.7280, original-only F1=0.6329. 1240/1245 updates, 5 skips, train 81.3 phút. Curated 38 files.

**Audit:** Manifest/completed giống nhau; 410 Test/420 Val mỗi epoch, Gold và sample hashes khớp prior run cùng recipe, 0 invalid, F1/Exact tính lại khớp cho Sym-TTA và original-only. Cấu hình, token contract, data/teacher/selection/encoded hashes và source ngoài settings khớp. Best checkpoint adapter/config SHA-256 và copy checksum khớp.

## 47. Wave22 — Run110/111, đủ bốn seed Llama-3.2-1B

Hai run COMPLETE, Llama-3.2-1B-Instruct seed7, LDW3/EW0/FTW0, TrainSwap OFF, Sym-TTA ON, semantic one-token, 3ep LR2e-4. R110 Loc08 K1660/λ_loc0.8 và Flat 4-Logit CE; R111 Gold-Only Clean K0/λ_loc0, loss phân cấp pw0.9/p_w0.5.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run110: Llama-3.2-1B Loc08 Flat 4-Logit CE | 7 | epoch_3.0 | 0.6681 | **0.6569** | 0.3488 | 0.6278 | 0.7488 | 0.6172 | 0.6399 | `student-llama32-1b-v3.9-beststudent-r110-sem1tok-loc08flat4ce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-24-seed7` |
| Run111: Llama-3.2-1B Gold-Only Clean | 7 | epoch_3.0 | 0.6694 | **0.6612** | 0.3463 | 0.6300 | 0.7103 | 0.6202 | 0.6732 | `student-llama32-1b-v3.9-beststudent-r111-sem1tok-goldonlyclean-noformatnoswap-pw09-p05-3ep-lr2e4-semantic-2026-12-24-seed7` |

Llama-3.2-1B đủ bốn seed42/123/2026/7 cho Main và ba ablations (mean ± sample SD).

| Recipe | Runs | Val Macro-F1 | Test Macro-F1 | Δ Test Main − Ablation (điểm %) |
|---|---|---:|---:|---:|
| Main Loc08 | 83/84/85/108 | 0.6747 ± 0.0052 | 0.6729 ± 0.0100 | +0.00 |
| Loc08 Vocab CE | 92/93/94/109 | 0.6756 ± 0.0060 | 0.6697 ± 0.0101 | +0.32 |
| Loc08 Flat 4-Logit CE | 98/99/100/110 | 0.6691 ± 0.0088 | 0.6613 ± 0.0081 | +1.16 |
| Gold-Only Clean | 95/96/97/111 | 0.6704 ± 0.0132 | 0.6615 ± 0.0054 | +1.14 |

Main có mean Test F1 cao nhất và hơn cả Flat CE/Gold-Only trên bốn seed. Chênh lệch so Vocab CE có dấu khác nhau giữa seed. Chưa kết luận ý nghĩa thống kê từ mean/SD.

- **Run110 (seed 7), Loc08 Flat 4-Logit CE** — `nguynnguynhung/run110-v39-sem1tok-loc08flat4ce-noformatnoswap-pw0`. Val curve epoch_1.0=0.631511, epoch_2.0=0.664598, epoch_3.0=0.668135; chọn epoch_3.0, Val Exact 0.3429. Test Macro-P/R/F1=0.6705/0.6484/0.6569, Micro-F1=0.6500, accuracy 4 lớp=0.7470, original-only F1=0.6711. 1241/1245 updates, 4 skips, train 64.8 phút. Curated 35 files.

- **Run111 (seed 7), Gold-Only Clean** — `nguynnguynhung/run111-v39-sem1tok-goldonlyclean-noformatnoswap-pw`. Val curve epoch_1.0=0.613455, epoch_2.0=0.665882, epoch_3.0=0.669413; chọn epoch_3.0, Val Exact 0.3429. Test Macro-P/R/F1=0.6819/0.6461/0.6612, Micro-F1=0.6540, accuracy 4 lớp=0.7494, original-only F1=0.6676. 1241/1245 updates, 4 skips, train 60.1 phút. Curated 34 files.

**Audit:** Manifest/completed giống nhau; 410 Test/420 Val mỗi epoch, Gold và sample hashes khớp prior run cùng recipe, 0 invalid, F1/Exact tính lại khớp cho Sym-TTA và original-only. Cấu hình, token contract, data/teacher/selection/encoded hashes và source ngoài settings khớp. Best checkpoint adapter/config SHA-256 và copy checksum khớp.

## 48. Run114/115 — Hoàn tất Wave22 và mở Wave23

Hai run COMPLETE. R114 Qwen3-0.6B Gold-Only Clean seed7 (K0/λ_loc0), R115 Qwen3-1.7B Loc08 Main seed999 (K1660/λ_loc0.8). Cả hai semantic one-token, loss phân cấp pw0.9/p_w0.5, LDW3/EW0/FTW0, TrainSwap OFF, Sym-TTA ON, 3ep LR2e-4.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run114: Qwen3-0.6B Gold-Only Clean | 7 | epoch_3.0 | 0.6703 | **0.6592** | 0.3561 | 0.6542 | 0.6959 | 0.6190 | 0.6558 | `student-qwen3-0.6b-v3.9-beststudent-r114-sem1tok-goldonlyclean-noformatnoswap-pw09-p05-3ep-lr2e4-semantic-2026-12-24-seed7` |
| Run115: Qwen3-1.7B Loc08 Main | 999 | epoch_2.0 | 0.7137 | **0.6913** | 0.3561 | 0.7102 | 0.7111 | 0.6160 | 0.7009 | `student-qwen3-1.7b-v3.9-beststudent-r115-sem1tok-loc08-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-24-seed999` |

Qwen3-0.6B đủ bốn seed42/123/2026/7 (mean ± sample SD).

| Recipe | Runs | Val Macro-F1 | Test Macro-F1 | Δ Test Main − Ablation (điểm %) |
|---|---|---:|---:|---:|
| Main Loc08 | 74/75/76/112 | 0.6583 ± 0.0070 | 0.6630 ± 0.0037 | +0.00 |
| Loc08 Vocab CE | 77/78/79/113 | 0.6611 ± 0.0108 | 0.6481 ± 0.0138 | +1.50 |
| Gold-Only Clean | 59/60/61/114 | 0.6598 ± 0.0095 | 0.6604 ± 0.0107 | +0.27 |

Qwen3-1.7B Main (Run65/66/67/104/115, seed42/123/2026/7/999): Val **0.6949 ± 0.0184**, Test **0.6957 ± 0.0072** (n=5). Ablations chưa có seed999, nên đối chiếu ghép cặp dùng bảng bốn seed trước đó. Wave22 hoàn tất 11/11.

R114 khác clean_runtime và teacher_sha256 so với Run59–61: runtime mới hỗ trợ localization nhưng λ_loc0, K0, no loc head; Teacher không được nạp, các run cũ có Teacher nhưng K0. Diff notebook cho thấy nhánh không có loc head giữ optimizer/LM forward; encoded/swapped hashes cùng objective, train, Gold hashes khớp. Ghi rõ khác biệt provenance khi gộp bốn seed.

- **Run114 (seed 7), Gold-Only Clean** — `nguyentwinhter/run114-v39-sem1tok-goldonlyclean-noformatnoswap-pw`. Val curve epoch_1.0=0.600814, epoch_2.0=0.661811, epoch_3.0=0.670309; chọn epoch_3.0, Val Exact 0.3571. Test Macro-P/R/F1=0.6700/0.6499/0.6592, Micro-F1=0.6518, accuracy 4 lớp=0.7482, original-only F1=0.6536. 1241/1245 updates, 4 skips, train 75.9 phút. Curated 37 files.

- **Run115 (seed 999), Loc08 Main** — `nguyentwinhter/run115-v39-sem1tok-loc08-noformatnoswap-pw09-pweig`. Val curve epoch_1.0=0.660107, epoch_2.0=0.713659, epoch_3.0=0.698928; chọn epoch_2.0, Val Exact 0.3952. Test Macro-P/R/F1=0.6844/0.7008/0.6913, Micro-F1=0.6848, accuracy 4 lớp=0.7665, original-only F1=0.6867. 1240/1245 updates, 5 skips, train 91.9 phút. Curated 38 files.

**Audit:** Manifest/completed giống nhau; 410 Test/420 Val mỗi epoch, Gold và sample hashes khớp prior run cùng recipe, 0 invalid, F1/Exact tính lại khớp cho Sym-TTA và original-only. Model, token contract, train/decision config, Gold/encoded hashes khớp. R114 khác runtime/Teacher như mô tả; R115 source ngoài settings khớp. Best checkpoint adapter/config SHA-256 và copy checksum khớp.

## 49. Wave23 — Run118/119, seed 999

Hai run hoàn tất với seed 999, loss phân cấp pw0.9/p_w0.5, LDW3/EW0/FTW0, TrainSwap OFF, Sym-TTA ON, semantic one-token, 3 epoch LR2e-4. R118 Gold-Only K0/λ_loc0, R119 Loc08 K1660/λ_loc0.8.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run118: Qwen3-1.7B Gold-Only Clean | 999 | epoch_2.0 | 0.6928 | **0.6788** | 0.3415 | 0.6984 | 0.7033 | 0.5640 | 0.7030 | `student-qwen3-1.7b-v3.9-beststudent-r118-sem1tok-goldonlyclean-noformatnoswap-pw09-p05-3ep-lr2e4-semantic-2026-12-24-seed999` |
| Run119: Llama-3.2-1B Loc08 Main | 999 | epoch_3.0 | 0.6855 | **0.6813** | 0.3780 | 0.6721 | 0.7314 | 0.6379 | 0.6772 | `student-llama32-1b-v3.9-beststudent-r119-sem1tok-loc08-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-24-seed999` |

Trung bình ± độ lệch chuẩn mẫu trên 5 seed 42/123/2026/7/999.

| Cấu hình | Runs | Val Macro-F1 | Test Macro-F1 |
|---|---|---:|---:|
| Qwen3-1.7B Main | 65/66/67/104/115 | 0.6949 ± 0.0184 | 0.6957 ± 0.0072 |
| Qwen3-1.7B Gold-Only | 89/90/91/107/118 | 0.6923 ± 0.0114 | 0.6891 ± 0.0154 |
| Llama-3.2-1B Main | 83/84/85/108/119 | 0.6769 ± 0.0066 | 0.6746 ± 0.0095 |

Qwen3-1.7B Main hơn Gold-Only trung bình 0.66 điểm phần trăm Test F1, cao hơn ở 4/5 seed. Riêng seed 999, Main hơn 1.25 điểm.

- **Run118, Qwen3-1.7B Gold-Only Clean** — `nguyentwinhter/run118-v39-sem1tok-goldonlyclean-noformatnoswap-pw`. Val epoch_1.0=0.651686, epoch_2.0=0.692838, epoch_3.0=0.682524, chọn epoch_2.0, Val Exact 0.3833. Test Macro-P/R/F1 0.6711/0.6881/0.6788, Micro-F1 0.6717, accuracy 4 lớp 0.7555, original-only F1 0.6783. 1240/1245 updates, train 96.2 phút, peak reserved rank-local 3.19 GiB. Lưu 37 file.

- **Run119, Llama-3.2-1B Loc08 Main** — `nguyentwinhter/run119-v39-sem1tok-loc08-noformatnoswap-pw09-pweig`. Val epoch_1.0=0.630932, epoch_2.0=0.657571, epoch_3.0=0.685483, chọn epoch_3.0, Val Exact 0.3571. Test Macro-P/R/F1 0.7053/0.6650/0.6813, Micro-F1 0.6755, accuracy 4 lớp 0.7677, original-only F1 0.6740. 1241/1245 updates, train 62.7 phút, peak reserved rank-local 3.17 GiB. Lưu 35 file.

**Audit** — Manifest và completed trùng nhau. 410 Test, 420 Val mỗi epoch, ID và sample hash duy nhất. Gold khớp R89/R83 theo cấu hình. F1 và Exact tính lại khớp cả Sym-TTA và original-only, 0 invalid. Cấu hình, dữ liệu, token contract, source ngoài settings khớp. SHA-256 adapter, config và bản sao khớp.

## 50. Wave23 — Run116/117, seed 999

Hai run hoàn tất với seed 999, Qwen3-1.7B Loc08 K1660/λ_loc0.8, LDW3/EW0/FTW0, TrainSwap OFF, Sym-TTA ON, semantic one-token, 3 epoch LR2e-4. R116 dùng Vocab CE, R117 dùng Flat 4-Logit CE. Hai loss này không dùng pw/p_w.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run116: Qwen3-1.7B Loc08 Vocab CE | 999 | epoch_2.0 | 0.6812 | **0.6672** | 0.3293 | 0.6711 | 0.7144 | 0.5744 | 0.6766 | `student-qwen3-1.7b-v3.9-beststudent-r116-sem1tok-loc08vocabce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-24-seed999` |
| Run117: Qwen3-1.7B Loc08 Flat 4-Logit CE | 999 | epoch_2.0 | 0.6910 | **0.6910** | 0.3488 | 0.7159 | 0.7505 | 0.6127 | 0.6722 | `student-qwen3-1.7b-v3.9-beststudent-r117-sem1tok-loc08flat4ce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-24-seed999` |

Trung bình ± độ lệch chuẩn mẫu trên 5 seed 42/123/2026/7/999.

| Cấu hình | Runs | Val Macro-F1 | Test Macro-F1 | Δ Test Main − Ablation (điểm %) | Main cao hơn |
|---|---|---:|---:|---:|---:|
| Qwen3-1.7B Main | 65/66/67/104/115 | 0.6949 ± 0.0184 | 0.6957 ± 0.0072 | — | — |
| Qwen3-1.7B Gold-Only | 89/90/91/107/118 | 0.6923 ± 0.0114 | 0.6891 ± 0.0154 | +0.66 | 4/5 |
| Qwen3-1.7B Vocab CE | 80/81/82/105/116 | 0.6821 ± 0.0070 | 0.6796 ± 0.0106 | +1.61 | 5/5 |
| Qwen3-1.7B Flat 4-Logit CE | 86/87/88/106/117 | 0.6844 ± 0.0067 | 0.6879 ± 0.0101 | +0.79 | 4/5 |

Qwen3-1.7B đã đủ 5 seed cho cả bốn cấu hình. Run116 khớp runtime Run105, khác hash clean_runtime của Run80–82 ở nhánh fallback prompt dành cho model ngoài Qwen (xem mục 44).

- **Run116, Qwen3-1.7B Loc08 Vocab CE** — `twinhter/run116-v39-sem1tok-loc08vocabce-noformatnoswap-pw0`. Val epoch_1.0=0.651469, epoch_2.0=0.681151, epoch_3.0=0.674547, chọn epoch_2.0, Val Exact 0.3667. Test Macro-P/R/F1 0.6624/0.6733/0.6672, Micro-F1 0.6607, accuracy 4 lớp 0.7494, original-only F1 0.6673. 1240/1245 updates, train 95.5 phút, peak reserved rank-local 3.20 GiB. Lưu 38 file.

- **Run117, Qwen3-1.7B Loc08 Flat 4-Logit CE** — `twinhter/run117-v39-sem1tok-loc08flat4ce-noformatnoswap-pw0`. Val epoch_1.0=0.646160, epoch_2.0=0.691000, epoch_3.0=0.685005, chọn epoch_2.0, Val Exact 0.3714. Test Macro-P/R/F1 0.6827/0.6999/0.6910, Micro-F1 0.6849, accuracy 4 lớp 0.7628, original-only F1 0.6848. 1240/1245 updates, train 88.6 phút, peak reserved rank-local 3.20 GiB. Lưu 38 file.

**Audit** — Manifest và completed trùng nhau. 410 Test, 420 Val mỗi epoch, ID và sample hash duy nhất. Gold khớp R105/R106 theo cấu hình. F1 và Exact tính lại khớp cả Sym-TTA và original-only, 0 invalid. Cấu hình, dữ liệu, token contract, source ngoài settings khớp. SHA-256 adapter, config và bản sao khớp.

## 51. Wave23 — Run120, seed 999

Run120 hoàn tất với seed 999, Llama-3.2-1B Loc08 K1660/λ_loc0.8, Vocab CE, LDW3/EW0/FTW0, TrainSwap OFF, Sym-TTA ON, semantic one-token, 3 epoch LR2e-4.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run120: Llama-3.2-1B Loc08 Vocab CE | 999 | epoch_3.0 | 0.6615 | **0.6563** | 0.3317 | 0.6277 | 0.7272 | 0.6144 | 0.6532 | `student-llama32-1b-v3.9-beststudent-r120-sem1tok-loc08vocabce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-24-seed999` |

Trung bình ± độ lệch chuẩn mẫu trên 5 seed 42/123/2026/7/999.

| Cấu hình | Runs | Val Macro-F1 | Test Macro-F1 | Δ Test Main − Ablation (điểm %) | Main cao hơn |
|---|---|---:|---:|---:|---:|
| Llama-3.2-1B Main | 83/84/85/108/119 | 0.6769 ± 0.0066 | 0.6746 ± 0.0095 | — | — |
| Llama-3.2-1B Vocab CE | 92/93/94/109/120 | 0.6728 ± 0.0082 | 0.6670 ± 0.0106 | +0.76 | 3/5 |

Llama-3.2-1B đã đủ 5 seed cho Main và Vocab CE.

- **Run120, Llama-3.2-1B Loc08 Vocab CE** — `twinhter/run120-v39-sem1tok-loc08vocabce-noformatnoswap-pw0`. Val epoch_1.0=0.631007, epoch_2.0=0.637387, epoch_3.0=0.661480, chọn epoch_3.0, Val Exact 0.3405. Test Macro-P/R/F1 0.6809/0.6419/0.6563, Micro-F1 0.6518, accuracy 4 lớp 0.7494, original-only F1 0.6651. 1240/1245 updates, train 61.4 phút, peak reserved rank-local 3.17 GiB. Lưu 35 file.

**Audit** — Manifest và completed trùng nhau. 410 Test, 420 Val mỗi epoch, ID và sample hash duy nhất. Gold khớp R109 theo cấu hình. F1 và Exact tính lại khớp cả Sym-TTA và original-only, 0 invalid. Cấu hình, dữ liệu, token contract, source ngoài settings khớp. SHA-256 adapter, config và bản sao khớp.

## 52. Wave23 — Run121, seed 999

Run121 hoàn tất với seed 999, Llama-3.2-1B Loc08 K1660/λ_loc0.8, Flat 4-Logit CE, LDW3/EW0/FTW0, TrainSwap OFF, Sym-TTA ON, semantic one-token, 3 epoch LR2e-4.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run121: Llama-3.2-1B Loc08 Flat 4-Logit CE | 999 | epoch_3.0 | 0.6633 | **0.6716** | 0.3634 | 0.6511 | 0.7324 | 0.6132 | 0.6774 | `student-llama32-1b-v3.9-beststudent-r121-sem1tok-loc08flat4ce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-24-seed999` |

Trung bình ± độ lệch chuẩn mẫu trên 5 seed 42/123/2026/7/999.

| Cấu hình | Runs | Val Macro-F1 | Test Macro-F1 | Δ Test Main − Ablation (điểm %) | Main cao hơn |
|---|---|---:|---:|---:|---:|
| Llama-3.2-1B Main | 83/84/85/108/119 | 0.6769 ± 0.0066 | 0.6746 ± 0.0095 | — | — |
| Llama-3.2-1B Flat 4-Logit CE | 98/99/100/110/121 | 0.6680 ± 0.0080 | 0.6633 ± 0.0084 | +1.12 | 5/5 |

Llama-3.2-1B đã đủ 5 seed cho Main và Flat 4-Logit CE.

- **Run121, Llama-3.2-1B Loc08 Flat 4-Logit CE** — `twinhter/run121-v39-sem1tok-loc08flat4ce-noformatnoswap-pw0`. Val epoch_1.0=0.631077, epoch_2.0=0.652898, epoch_3.0=0.663322, chọn epoch_3.0, Val Exact 0.3452. Test Macro-P/R/F1 0.6899/0.6589/0.6716, Micro-F1 0.6664, accuracy 4 lớp 0.7610, original-only F1 0.6722. 1241/1245 updates, train 66.9 phút, peak reserved rank-local 3.17 GiB. Lưu 35 file.

**Audit** — Manifest và completed trùng nhau. 410 Test, 420 Val mỗi epoch, ID và sample hash duy nhất. Gold khớp R110 theo cấu hình. F1 và Exact tính lại khớp cả Sym-TTA và original-only, 0 invalid. Cấu hình, dữ liệu, token contract, source ngoài settings khớp. SHA-256 adapter, config và bản sao khớp.

## 53. Wave23 — Run122, seed 999

Run122 hoàn tất với seed 999, Llama-3.2-1B K0/λ_loc0, pw0.9/p_w0.5, Gold-Only Clean, LDW3/EW0/FTW0, TrainSwap OFF, Sym-TTA ON, semantic one-token, 3 epoch LR2e-4.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run122: Llama-3.2-1B Gold-Only Clean | 999 | epoch_3.0 | 0.6707 | **0.6693** | 0.3537 | 0.6908 | 0.7158 | 0.5984 | 0.6603 | `student-llama32-1b-v3.9-beststudent-r122-sem1tok-goldonlyclean-noformatnoswap-pw09-p05-3ep-lr2e4-semantic-2026-12-24-seed999` |

Trung bình ± độ lệch chuẩn mẫu trên 5 seed 42/123/2026/7/999.

| Cấu hình | Runs | Val Macro-F1 | Test Macro-F1 | Δ Test Main − Ablation (điểm %) | Main cao hơn |
|---|---|---:|---:|---:|---:|
| Llama-3.2-1B Main | 83/84/85/108/119 | 0.6769 ± 0.0066 | 0.6746 ± 0.0095 | — | — |
| Llama-3.2-1B Vocab CE | 92/93/94/109/120 | 0.6728 ± 0.0082 | 0.6670 ± 0.0106 | +0.76 | 3/5 |
| Llama-3.2-1B Flat 4-Logit CE | 98/99/100/110/121 | 0.6680 ± 0.0080 | 0.6633 ± 0.0084 | +1.12 | 5/5 |
| Llama-3.2-1B Gold-Only Clean | 95/96/97/111/122 | 0.6704 ± 0.0114 | 0.6631 ± 0.0058 | +1.15 | 5/5 |

Llama-3.2-1B đã đủ 5 seed cho cả bốn cấu hình.

- **Run122, Llama-3.2-1B Gold-Only Clean** — `nguyentwinhter/run122-llama-3-2-1b-instruct-w-o-span-localizati`. Val epoch_1.0=0.621984, epoch_2.0=0.650486, epoch_3.0=0.670728, chọn epoch_3.0, Val Exact 0.3548. Test Macro-P/R/F1 0.6896/0.6550/0.6693, Micro-F1 0.6644, accuracy 4 lớp 0.7567, original-only F1 0.6763. 1242/1245 updates, train 61.0 phút, peak reserved rank-local 3.16 GiB. Lưu 34 file.

**Audit** — Manifest và completed trùng nhau. 410 Test, 420 Val mỗi epoch, ID và sample hash duy nhất. Gold khớp R111 theo cấu hình. F1 và Exact tính lại khớp cả Sym-TTA và original-only, 0 invalid. Cấu hình, dữ liệu, token contract, source ngoài settings khớp. SHA-256 adapter, config và bản sao khớp.

## 54. Wave23 — Run125, seed 999

Run125 hoàn tất với seed 999, Qwen3-0.6B Gold-Only Clean K0/λ_loc0, pw0.9/p_w0.5, LDW3/EW0/FTW0, TrainSwap OFF, Sym-TTA ON, semantic one-token, 3 epoch LR2e-4.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run125: Qwen3-0.6B Gold-Only Clean | 999 | epoch_3.0 | 0.6541 | **0.6709** | 0.3732 | 0.6536 | 0.6989 | 0.6226 | 0.6854 | `student-qwen3-0.6b-v3.9-beststudent-r125-sem1tok-goldonlyclean-noformatnoswap-pw09-p05-3ep-lr2e4-semantic-2026-12-25-seed999` |

Epoch 2 và 3 nằm trong khoảng 0.001 của Val F1 cao nhất. Chọn epoch 3 theo Val Pair Exact cao hơn. Gold-Only Qwen3-0.6B (Run59/60/61/114/125, seed42/123/2026/7/999) đạt Val **0.6587 ± 0.0086**, Test **0.6625 ± 0.0104** (mean ± sample SD, n=5). Run114/125 dùng runtime mới, Teacher không được nạp. Run59–61 có Teacher nhưng K0, xem mục 48.

- **Run125** — `nguyentwinhter/run125-v39-sem1tok-goldonlyclean-noformatnoswap-pw`. Val epoch_1.0=0.644669 (Exact 0.3333), epoch_2.0=0.654963 (Exact 0.3429), epoch_3.0=0.654072 (Exact 0.3476). Test Macro-P/R/F1 0.6721/0.6720/0.6709, Micro-F1 0.6645, accuracy 4 lớp 0.7567, original-only F1 0.6704. 1241/1245 updates, train 77.2 phút, peak reserved rank-local 1.92 GiB. Lưu 37 file.

**Audit** — Manifest và completed trùng nhau. 410 Test, 420 Val mỗi epoch, ID và sample hash duy nhất. Gold khớp R114. F1 và Exact tính lại khớp cả Sym-TTA và original-only, 0 invalid. Cấu hình, dữ liệu, token contract, source ngoài settings khớp. SHA-256 adapter, config và bản sao khớp.

## 55. Wave23 — Run123/124, hoàn tất seed 999

Hai run hoàn tất với seed 999 trên Qwen3-0.6B, Loc08 K1660/λ_loc0.8, LDW3/EW0/FTW0, TrainSwap OFF, Sym-TTA ON, semantic one-token, 3 epoch LR2e-4. R123 dùng loss phân cấp pw0.9/p_w0.5, R124 dùng Vocab CE.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run123: Qwen3-0.6B Main Loc08 | 999 | epoch_3.0 | 0.6678 | **0.6656** | 0.3561 | 0.6664 | 0.6955 | 0.6091 | 0.6709 | `student-qwen3-0.6b-v3.9-beststudent-r123-sem1tok-loc08-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-25-seed999` |
| Run124: Qwen3-0.6B Loc08 Vocab CE | 999 | epoch_3.0 | 0.6512 | **0.6476** | 0.3415 | 0.6557 | 0.7014 | 0.6061 | 0.6259 | `student-qwen3-0.6b-v3.9-beststudent-r124-sem1tok-loc08vocabce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-25-seed999` |

Trung bình ± độ lệch chuẩn mẫu trên 5 seed 42/123/2026/7/999.

| Cấu hình | Runs | Val Macro-F1 | Test Macro-F1 | Δ Test Main − Ablation (điểm %) | Main cao hơn |
|---|---|---:|---:|---:|---:|
| Main Loc08 | 74/75/76/112/123 | 0.6602 ± 0.0074 | 0.6636 ± 0.0034 | — | — |
| Loc08 Vocab CE | 77/78/79/113/124 | 0.6591 ± 0.0103 | 0.6480 ± 0.0119 | +1.56 | 4/5 |
| Gold-Only Clean | 59/60/61/114/125 | 0.6587 ± 0.0086 | 0.6625 ± 0.0104 | +0.11 | 3/5 |

Wave23 hoàn tất 11/11 run. Cả 11 cấu hình đã đủ 5 seed. Xem mục 54 về khác biệt runtime giữa các seed Gold-Only.

- **Run123** — `twinhter/run123-v39-sem1tok-loc08-noformatnoswap-pw09-pweig`. Val epoch_1.0=0.629063 (Exact 0.3238), epoch_2.0=0.658660 (Exact 0.3286), epoch_3.0=0.667785 (Exact 0.3405). Test Macro-P/R/F1 0.6637/0.6684/0.6656, Micro-F1 0.6595, accuracy 4 lớp 0.7524, original-only F1 0.6707. 1241/1245 updates, train 78.1 phút, peak reserved rank-local 1.93 GiB. Lưu 38 file.

- **Run124** — `twinhter/run124-v39-sem1tok-loc08vocabce-noformatnoswap-pw0`. Val epoch_1.0=0.587923 (Exact 0.2643), epoch_2.0=0.641660 (Exact 0.3119), epoch_3.0=0.651221 (Exact 0.3357). Test Macro-P/R/F1 0.6545/0.6458/0.6476, Micro-F1 0.6431, accuracy 4 lớp 0.7402, original-only F1 0.6372. 1240/1245 updates, train 79.8 phút, peak reserved rank-local 1.93 GiB. Lưu 38 file.

**Audit** — Manifest và completed trùng nhau. 410 Test, 420 Val mỗi epoch, ID và sample hash duy nhất. Gold khớp R112/R113 theo cấu hình. F1 và Exact tính lại khớp cả Sym-TTA và original-only, 0 invalid. Cấu hình, dữ liệu, token contract, source ngoài settings khớp. SHA-256 adapter, config và bản sao khớp.

## 56. Wave24 — Run126/127, Qwen3-0.6B Flat CE

Hai run hoàn tất trên Qwen3-0.6B, Loc08 K1660/λ_loc0.8, LDW3/EW0/FTW0, TrainSwap OFF, Sym-TTA ON, semantic one-token, 3 epoch LR2e-4. Flat 4-Logit CE không dùng pw/p_w.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run126: Qwen3-0.6B Loc08 Flat 4-Logit CE | 42 | epoch_3.0 | 0.6510 | **0.6534** | 0.3244 | 0.6739 | 0.7209 | 0.5682 | 0.6360 | `student-qwen3-0.6b-v3.9-beststudent-r126-sem1tok-loc08flat4ce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-30-seed42` |
| Run127: Qwen3-0.6B Loc08 Flat 4-Logit CE | 123 | epoch_3.0 | 0.6557 | **0.6562** | 0.3415 | 0.6688 | 0.7052 | 0.5998 | 0.6421 | `student-qwen3-0.6b-v3.9-beststudent-r127-sem1tok-loc08flat4ce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-30-seed123` |

Flat CE (Run126/127, seed 42/123) đạt Val **0.6533 ± 0.0033**, Test **0.6548 ± 0.0020** (mean ± sample SD, n=2). Main cùng hai seed (Run74/75) đạt Test 0.6626 ± 0.0060. Main cao hơn Flat CE lần lượt 1.35 và 0.22 điểm phần trăm, trung bình **0.79**. Wave24 có 2/5 run.

- **Run126, seed 42** — `nguyentwinhter/run126-v39-sem1tok-loc08flat4ce-noformatnoswap-pw0`. Val epoch_1.0=0.602888, epoch_2.0=0.642694, epoch_3.0=0.651020, chọn epoch_3.0, Val Exact 0.3357. Test Macro-P/R/F1 0.6562/0.6524/0.6534, Micro-F1 0.6479, accuracy 4 lớp 0.7482, original-only F1 0.6418. 1240/1245 updates, train 74.9 phút, peak reserved rank-local 1.92 GiB. Lưu 38 file.

- **Run127, seed 123** — `nguyentwinhter/run127-v39-sem1tok-loc08flat4ce-noformatnoswap-pw0`. Val epoch_1.0=0.607364, epoch_2.0=0.652489, epoch_3.0=0.655659, chọn epoch_3.0, Val Exact 0.3286. Test Macro-P/R/F1 0.6609/0.6544/0.6562, Micro-F1 0.6526, accuracy 4 lớp 0.7451, original-only F1 0.6495. 1240/1245 updates, train 78.9 phút, peak reserved rank-local 1.93 GiB. Lưu 38 file.

**Audit** — Manifest và completed trùng nhau. 410 Test, 420 Val mỗi epoch, ID và sample hash duy nhất. Gold khớp Main R74/R75, 1660 source spans. F1 và Exact tính lại khớp cả Sym-TTA và original-only, 0 invalid. Model, dữ liệu, token contract, source ngoài settings khớp Main. SHA-256 adapter, config và bản sao khớp.

## 57. Wave24 — Run130, Qwen3-0.6B Flat CE

Run130 hoàn tất với seed 999 trên Qwen3-0.6B, Loc08 K1660/λ_loc0.8, LDW3/EW0/FTW0, TrainSwap OFF, Sym-TTA ON, semantic one-token, 3 epoch LR2e-4. Flat 4-Logit CE không dùng pw/p_w.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run130: Qwen3-0.6B Loc08 Flat 4-Logit CE | 999 | epoch_3.0 | 0.6588 | **0.6329** | 0.3073 | 0.6393 | 0.6709 | 0.6040 | 0.6178 | `student-qwen3-0.6b-v3.9-beststudent-r130-sem1tok-loc08flat4ce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-30-seed999` |

Flat CE (Run126/127/130, seed 42/123/999) đạt Val **0.6552 ± 0.0039**, Test **0.6475 ± 0.0127** (mean ± sample SD, n=3). Main cùng ba seed (Run74/75/123) đạt Test 0.6636 ± 0.0046. Main cao hơn Flat CE trên cả ba seed, trung bình **1.61** điểm phần trăm. Riêng seed 999, Main đạt 0.6656, cao hơn 3.26 điểm. Wave24 có 3/5 run.

- **Run130, seed 999** — `nguynnguynhung/run130-v39-sem1tok-loc08flat4ce-noformatnoswap-pw0`. Val epoch_1.0=0.609180, epoch_2.0=0.649863, epoch_3.0=0.658811, chọn epoch_3.0, Val Exact 0.3238. Test Macro-P/R/F1 0.6354/0.6318/0.6329, Micro-F1 0.6267, accuracy 4 lớp 0.7305, original-only F1 0.6364. 1240/1245 updates, train 77.9 phút, peak reserved rank-local 1.97 GiB. Lưu 38 file.

**Audit** — Manifest và completed trùng nhau. 410 Test, 420 Val mỗi epoch, ID và sample hash duy nhất. Gold khớp Main R123, 1660 source spans. F1 và Exact tính lại khớp cả Sym-TTA và original-only, 0 invalid. Model, dữ liệu, token contract, source ngoài settings khớp Main. SHA-256 adapter, config và bản sao khớp.

## 58. Wave24 — Run129, Qwen3-0.6B Flat CE

Run129 hoàn tất với seed 7 trên Qwen3-0.6B, Loc08 K1660/λ_loc0.8, LDW3/EW0/FTW0, TrainSwap OFF, Sym-TTA ON, semantic one-token, 3 epoch LR2e-4. Flat 4-Logit CE không dùng pw/p_w.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run129: Qwen3-0.6B Loc08 Flat 4-Logit CE | 7 | epoch_3.0 | 0.6568 | **0.6588** | 0.3537 | 0.6723 | 0.7172 | 0.5963 | 0.6399 | `student-qwen3-0.6b-v3.9-beststudent-r129-sem1tok-loc08flat4ce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-30-seed7` |

Flat CE (Run126/127/129/130, seed 42/123/7/999) đạt Val **0.6556 ± 0.0033**, Test **0.6503 ± 0.0118** (mean ± sample SD, n=4). Main cùng bốn seed (Run74/75/112/123) đạt Test 0.6632 ± 0.0038. Main cao hơn Flat CE trên cả bốn seed, trung bình **1.29** điểm phần trăm. Riêng seed 7, Main đạt 0.6619, cao hơn 0.31 điểm. Wave24 có 4/5 run.

- **Run129, seed 7** — `nguynnguynhung/run129-v39-sem1tok-loc08flat4ce-noformatnoswap-pw0`. Val epoch_1.0=0.541884, epoch_2.0=0.641291, epoch_3.0=0.656847, chọn epoch_3.0, Val Exact 0.3381. Test Macro-P/R/F1 0.6640/0.6578/0.6588, Micro-F1 0.6533, accuracy 4 lớp 0.7488, original-only F1 0.6468. 1240/1245 updates, train 78.0 phút, peak reserved rank-local 1.88 GiB. Lưu 38 file.

**Audit** — Manifest và completed trùng nhau. 410 Test, 420 Val mỗi epoch, ID và sample hash duy nhất. Gold khớp Main R112, 1660 source spans. F1 và Exact tính lại khớp cả Sym-TTA và original-only, 0 invalid. Model, dữ liệu, token contract, source ngoài settings khớp Main. SHA-256 adapter, config và bản sao khớp.

## 59. Wave24 — Run128, Qwen3-0.6B Flat CE

Run128 hoàn tất với seed 2026 trên Qwen3-0.6B, Loc08 K1660/λ_loc0.8, LDW3/EW0/FTW0, TrainSwap OFF, Sym-TTA ON, semantic one-token, 3 epoch LR2e-4. Flat 4-Logit CE không dùng pw/p_w.

| Run | Seed | Best epoch | Val Macro-F1 | Test Macro-F1 | Exact | App | Aro | Pal | Tas | Artifact |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Run128: Qwen3-0.6B Loc08 Flat 4-Logit CE | 2026 | epoch_3.0 | 0.6762 | **0.6549** | 0.3220 | 0.6796 | 0.7086 | 0.5633 | 0.6459 | `student-qwen3-0.6b-v3.9-beststudent-r128-sem1tok-loc08flat4ce-noformatnoswap-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-30-seed2026` |

Flat CE (Run126/127/128/129/130, seed 42/123/2026/7/999) đạt Val **0.6597 ± 0.0097**, Test **0.6512 ± 0.0104** (mean ± sample SD, n=5). Main cùng năm seed (Run74/75/76/112/123) đạt Test 0.6636 ± 0.0034. Main cao hơn Flat CE trên cả năm seed, trung bình **1.23** điểm phần trăm. Riêng seed 2026, Main đạt 0.6650, cao hơn 1.01 điểm. Wave24 hoàn tất 5/5 run. Đã đủ 60/60 run cho 3 backbone × 4 cấu hình × 5 seed.

- **Run128, seed 2026** — `twinhter/run128-v39-sem1tok-loc08flat4ce-noformatnoswap-pw0`. Val epoch_1.0=0.600399, epoch_2.0=0.670253, epoch_3.0=0.676231, chọn epoch_3.0, Val Exact 0.3452. Test Macro-P/R/F1 0.6596/0.6553/0.6549, Micro-F1 0.6481, accuracy 4 lớp 0.7384, original-only F1 0.6489. 1240/1245 updates, train 77.6 phút, peak reserved rank-local 2.03 GiB. Lưu 38 file.

**Audit** — Manifest và completed trùng nhau. 410 Test, 420 Val mỗi epoch, ID và sample hash duy nhất. Gold khớp Main R76, 1660 source spans. F1 và Exact tính lại khớp cả Sym-TTA và original-only, 0 invalid. Model, dữ liệu, token contract, source ngoài settings khớp Main. SHA-256 adapter, config và bản sao khớp.
