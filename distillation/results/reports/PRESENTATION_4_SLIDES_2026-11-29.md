---
marp: true
theme: default
paginate: true
---

# Slide 1: Bài toán & 4 Chiến thuật Distillation Tốt nhất

**Thiết lập**: Student `Qwen3-1.7B` (QLoRA NF4, 2×T4) · `3,320` Train / `420` Val / `410` Test pairs · 4 khía cạnh (`App, Aro, Pal, Tas`) · Metric: **Macro-Class F1** (`R1 / R2 / SAME`).

| # | Chiến thuật (Đơn mô hình) | Cơ chế cốt lõi | Luồng suy luận (Test) | Điểm mạnh chính |
|---|---|---|---|---|
| **1** | **`V3.9` Label-First Anti-Dilution** | Sinh 4 nhãn trước → evidence sau; tăng trọng số nhãn (`LDW=3.0`), giữ nhẹ evidence (`EW=0.5`) + **Sym-TTA** | Chạy 2 chiều `(R1,R2)` & `(R2,R1)`, lấy trung bình xác suất | **Kỷ lục GPT0611 (`0.6995`)**, Exact cao (`0.3780`), khử lệch vị trí |
| **2** | **`V6.1 / V6.2` Rationale + Bridge** | Multi-task thêm `512` mẫu cầu nối *(Reviews + Teacher Ev → 4 Labels)* hệ số `0.1` khi train | Chỉ nhận 2 Reviews (bỏ Teacher Ev) | **Kỷ lục ChatGPT (`0.7022`)**, Val #1 (`0.6996`), nối thẳng Ev → Nhãn |
| **3** | **`V3.3` 4-ch Token Localization** | Gắn đầu phụ 4 kênh định vị token evidence trên hidden states (`λ_loc=0.1`) khi train | **Tháo bỏ đầu phụ** → 0% độ trễ phát sinh | Ổn định đa seed (`0.6874±0.0008` 1-ch; `0.6929` 4-ch), học nhìn đúng chỗ |
| **4** | **`V9.2` Privileged-Reader KD + Rao–Kupper** | Pha 1: Reader đọc *Reviews+Ev* tạo cache; Pha 2: Student chỉ đọc *Reviews* học Cosine+KL KD + **Rao–Kupper** | **1-forward Classifier** (`~47s / 410 cặp`) | **Nhanh ~10×** generative, `0` lỗi format, Test **`0.6921`** |

```mermaid
flowchart LR
    R["2 Reviews (+ Teacher Ev khi Train)"] --> G1["Generative: V3.9 / V6.2 / V3.3<br/>Test F1: 0.693–0.702"]
    R --> G2["Classifier 1-Forward: V9.2<br/>Test F1: 0.692 · ~47s"]
```

> **Speaker note (~45s)**: Từ `V3.1` trở đi, chúng tôi rút ra 4 chiến thuật đơn mô hình tốt nhất đại diện cho 4 cơ chế khác nhau: 3 hướng sinh văn bản (`V3.9`, `V6`, `V3.3`) tối ưu độ chính xác quanh `0.693–0.702`, và 1 hướng phân loại 1 lượt (`V9.2`) nhanh gấp 10 lần vẫn đạt `0.692`.

---

# Slide 2: Kết quả Thực nghiệm & Đối chiếu Teacher (GPT vs Qwen)

### A. Kết quả chọn lọc trên Test (`410` cặp — bộ hyperparams tốt nhất / họ)

| Chiến thuật | Teacher | Seed | Val F1 | **Test Macro F1** | Exact | App | Aro | Pal | Tas |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline `V0` | Không | 1 | — | 0.6363 | — | — | — | — | — |
| `V3.2 Run A` *(Gold-only)* | Không | 2 | 0.6832 ± 0.0077 | 0.6597 ± 0.0091 | 0.3317 | 0.6788 | 0.7040 | 0.5962 | 0.6445 |
| `V3.3 Run D` *(1-ch / **4-ch**)* | GPT0611 | 2 / 1 | 0.6815 / 0.6890 | 0.6874 ± 0.0008 / **0.6929** | 0.3732 | 0.6907 | 0.7306 | 0.6516 | 0.6877 |
| `V9.2` Reader KD + Rao–Kupper | GPT0611 | 1 | 0.6917 | **0.6921** | 0.3707 | 0.7113 | 0.7338 | 0.6428 | 0.6742 |
| `V6.2` / `V6.1` Rationale Bridge | GPT0611 / ChatGPT | 1 | 0.6830 / 0.6655 | **0.6957** / **0.7022** | 0.3585 / **0.3805** | 0.7230 | 0.7224 | **0.6889** | 0.6791 |
| **`V3.9` Label-First Anti-Dilution** | **GPT0611** | 1 | 0.6873 | **0.6995** | **0.3780** | **0.7285** | **0.7314** | 0.6838 | 0.6661 |

### B. Đối chiếu kiểm soát Data Teacher: GPT (`GPT0611`) vs Qwen (`8B P6`)

| Cặp đối chứng (cùng runtime, seed 42) | Teacher GPT0611 | Teacher Qwen 8B P6 | Chênh lệch (Test) |
|---|---:|---:|---:|
| `V3.0.0` Label-First | **0.6930** | 0.6640 | **+2.90 pts** |
| `V3.1.0` Label-First (`k1200/w1` khớp 100%) | **0.6835** | 0.6593 | **+2.42 pts** |
| `V3.1.0` Rationale (`w=1.0`) | **0.6931** | 0.6730 | **+2.01 pts** |

> **Insight**: Data GPT vượt Qwen 8B nhất quán **`+2.0` đến `+2.9 pts`** (đặc biệt ở `palate` và `taste`) vì giữ tốt hơn phủ định, mức độ và ngữ cảnh so sánh. *(Lưu ý: `V5.0` Latent kNN post-hoc kéo `V8 A1` `+1.16 pts` lên `0.6835`, chưa vượt `V9.2`.)*

---

# Slide 3: Các Enhance Có Lợi & So sánh Frontier LLMs (Val `420` cặp)

### A. 5 Enhance đã chứng minh mang lại lợi ích thực
1. **Nâng cấp Teacher sang GPT0611**: **`+2.01` → `+2.90 pts`** trên 3 cặp đối chứng khớp runtime.
2. **Anti-Dilution (`LDW=3.0, EW=0.5`) trong `V3.9`**: **`+0.70 pts`** (`0.6925 → 0.6995`); tắt evidence (`EW=0.0`) làm F1 tụt **`-2.05 pts`** (`0.6790`, Palate `-7.30 pts`) → chứng minh evidence có ích thật.
3. **Evidence–Label Bridge (`512 × 0.1`)**: **`+2.09 pts`** trên P6 (`V4 0.6722 → V6.1 0.6931`) và đạt `0.7022` trên ChatGPT.
4. **4-ch Localization + Sym-TTA**: Localization tăng **`+1.49 pts`** (`V3.3 Run C → 4-ch`, 0% latency); Sym-TTA tăng **`+0.95 pts`** trên `V3.9`.
5. **Track B Upgrade (FP16 + Reader KD + Rao–Kupper)**: `V9 B0 0.6523 → B1 0.6745 → B2 0.6842` (**`+0.97 pts`** từ evidence) → **`V9.2 0.6921`**, train nhanh hơn `2.6×`.

### B. So sánh Zero-shot Frontier LLMs vs Student `1.7B` trên Validation (`420` cặp)

| Mô hình | Chế độ | Val Macro F1 | Exact | R1 / R2 | **SAME** | Lỗi đảo cực `R1↔R2` |
|---|---|---:|---:|---:|---:|---:|
| **Gemini Neon (High)** | Zero-shot LLM | 0.6036 | 0.2571 | 0.660 / 0.662 | 0.4892 | 35 |
| **GPT (`gpt62`, High)** | Zero-shot LLM | 0.6142 | 0.2667 | 0.668 / 0.668 | 0.5074 | 30 |
| **Student `1.7B` (`V3.9` / `V9.2` / `V6.2`)** | **Distilled** | **0.6873 – 0.6996** | **0.369 – 0.400** | **0.71–0.73** | **0.624 – 0.644** | **~4 – 13** |

- **Student `1.7B` thắng GPT & Gemini zero-shot `+7.3` đến `+9.6 pts` Val F1** nhờ hiệu chuẩn lớp `SAME` tốt hơn (~`+13–15 pts`) và giảm lỗi đảo cực `4–10×`.
- **Trần nhiễu dữ liệu (Noise Ceiling)**: Trên `227` slot mà **cả 3 mô hình** (`Gemini` + `GPT` + `V3.9 1.7B`) cùng sai so với Gold, có **`159 / 227` (`70.0%`)** cả 3 chọn **cùng 1 nhãn giống hệt nhau** → mốc `~0.70` đã tiệm cận trần chủ quan của dữ liệu.

---

# Slide 4: Kết luận & Khuyến nghị Triển khai

### 1. Tổng kết hiệu quả Distillation
- Đưa `Qwen3-1.7B` từ **`0.6363`** (`V0`) / **`0.6597`** (Gold-only) lên **`0.692 – 0.702` Test Macro F1** (`+3.5` đến `+6.6 pts`) và vượt xa frontier LLMs zero-shot trên Validation (`+7.3` → `+9.6 pts`).

### 2. Hai cấu hình khuyến nghị theo mục tiêu sử dụng
- **Ưu tiên độ chính xác tối đa**:
  - **`V3.9` Label-First Anti-Dilution** (`0.6995` Test F1, `0.3780` Exact trên GPT0611) hoặc **`V6.1/V6.2` Bridge** (`0.7022` ChatGPT / `0.6957` GPT0611).
- **Ưu tiên tốc độ & độ ổn định production**:
  - **`V9.2` Privileged-Reader KD + Rao–Kupper** (`0.6921` Test F1, `0.3707` Exact, **~47s / 410 cặp**, nhanh ~10×, 0 lỗi parse).

### 3. Bài học thiết kế & Bước tiếp theo
- **Hai trụ cột quyết định**: *(1)* Chất lượng evidence từ Teacher (`GPT0611 > Qwen 8B` `+2–3 pts`) và *(2)* Cơ chế tiêu thụ evidence đúng cách (giữ cân bằng loss `EW=0.5`, Bridge, Localization, hoặc Feature KD).
- **Giới hạn & Next step**: Phần lớn top runs mới chạy **1 seed (`42`)** trên `410` cặp test → chênh lệch `< 0.5–1.0 pt` giữa top 4 nằm trong vùng phương sai seed. Bước tiếp theo nên **chạy đa seed (3–5 seeds)** cho `V3.9`, `V6.2`, `V9.2` để chốt ý nghĩa thống kê thay vì phức tạp hóa thêm kiến trúc đơn lẻ.
