# Kaggle Full Settings Cells — `Qwen/Qwen3-0.6B` (5 Epochs)

> **Cách dùng siêu nhanh (không cần ghép từng dòng):**
> 1. Import đúng file notebook `.ipynb` lên Kaggle, bật **`GPU T4 ×2`** + **`Internet ON`**, attach đúng **2 datasets** ghi ở từng mục.
> 2. Vào **Cell 2 (Settings)** của notebook → **bôi đen toàn bộ (Cmd+A)** → **dán đè trọn khối Python** của run tương ứng bên dưới → bấm **Run All**.
> 3. *(Riêng 2 notebook Baseline `V3.1` đã sửa sẵn trực tiếp trong file `.ipynb` — chỉ cần import thẳng và bấm Run All, không cần dán gì.)*

---

## Tóm tắt nhanh

| Run | Notebook `.ipynb` | Datasets attach trên Kaggle | Ghi chú |
|---|---|---|---|
| **Baseline 1** | `student_v3/SUDO_Student_Rationale_V3_1.ipynb` | `nhphuoc/data-training` + `...061126` *(raw)* | **Import thẳng, không cần sửa** (`K=1660, w=1.0`) |
| **Baseline 2** | `student_v3/SUDO_Student_LabelFirst_V3_1.ipynb` | `nhphuoc/data-training` + `...061126` *(raw)* | **Import thẳng, không cần sửa** (`K=900, w=1.0`) |
| **Run 1 (`Bridge-A`)** | `student_v6/SUDO_Student_Rationale_V6_2_Bridge_SwapSoup.ipynb` | `nhphuoc/data-training` + `...061126-k5gated` | Dán đè trọn Cell 2 (`Bridge 512×0.1`, `lr=2e-4`) |
| **Run 2 (`Bridge-B`)** | `student_v6/SUDO_Student_Rationale_V6_2_Bridge_SwapSoup.ipynb` | `nhphuoc/data-training` + `...061126-k5gated` | Dán đè trọn Cell 2 (`Bridge 512×0.1`, **`lr=3e-4`**) |
| **Run 3 (`Loc-A`)** | `student_v3/SUDO_Student_Rationale_V3_7_SwapSoup.ipynb` | `nhphuoc/data-training` + `...061126-k5gated` | Dán đè trọn Cell 2 (`4-ch λ=0.1`, `lr=2e-4`, Swap/Soup OFF) |
| **Run 4 (`Loc-B`)** | `student_v3/SUDO_Student_Rationale_V3_7_SwapSoup.ipynb` | `nhphuoc/data-training` + `...061126-k5gated` | Dán đè trọn Cell 2 (`4-ch λ=0.1`, **`lr=3e-4`**, Swap/Soup OFF) |
| **Run 5 (`V3.9-A`)** | `student_v3/SUDO_Student_LabelFirst_V3_9_Clean_AntiDilution.ipynb` | `nhphuoc/data-training` + `...061126` *(⚠️ **raw**)* | Dán đè trọn Cell 2 (`EW=0.5, LDW=3.0`, `lr=2e-4`, SHA `0.6B`) |
| **Run 6 (`V3.9-B`)** | `student_v3/SUDO_Student_LabelFirst_V3_9_Clean_AntiDilution.ipynb` | `nhphuoc/data-training` + `...061126` *(⚠️ **raw**)* | Dán đè trọn Cell 2 (`EW=0.5, LDW=3.0`, **`lr=3e-4`**, SHA `0.6B`) |

---

## Run 1 — `Bridge-A` (`Bridge 512×0.1`, `r=16`, `lr=2e-4`, Swap/Soup ON)
- **Notebook:** `distillation/experiments/training/student_v6/SUDO_Student_Rationale_V6_2_Bridge_SwapSoup.ipynb`
- **Datasets:** `nhphuoc/data-training` + `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated`

```python
# Run 1 (Bridge-A) — Qwen3-0.6B, 5ep, Bridge 512x0.10, EW=1.0, LoRA r=16, lr=2e-4, Swap/Soup ON
STUDENT_VERSION = '6.2'
LABEL_FORMAT = ["semantic"]
STUDENT_MODEL = "Qwen/Qwen3-0.6B"
NUM_GPUS = 2                         # DDP train và inference song song trên hai T4
QUANT_4BIT = True                    # 4-bit NF4

DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"
TEACHER_FULL_PATH = '/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated/teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl'
OUTPUT_DIR = '/kaggle/working/student_v6_2_06b_5ep_bridge512_s01_r16_lr2e4'

TEACHER_CONDITION = "gold"
TEACHER_SUPERVISION = "evidence"
TEACHER_DATA_VERSION = 4             # Schema của file GPT; độc lập với Student version
HIGH_PRIORITY_MAX_EVIDENCE_WORDS = 12
MAX_EVIDENCE_WORDS = 14
TEACHER_PRIORITY_POLICY = 'balanced_high_preference_v1'
LOW_PRIORITY_VALIDATION_POLICY = "token_grounded_noncontiguous_balanced_v1"

# Giữ nguyên selection manifest 1.660 pairs đã kiểm toán trên dataset -k5gated.
# Quota dưới đây chỉ là metadata manifest; không chọn lại IDs.
EVIDENCE_PAIRS = 1660
EVIDENCE_BALANCE = {'max_gap': 0.05, 'allow_smaller_quota': False}
EVIDENCE_LOSS_WEIGHT = 1.0

TRAIN = {'epochs': {'rationale': 5},
 'learning_rate': 0.0002,
 'batch_size': 1,
 'gradient_accumulation': 4,
 'lora_r': 16,
 'lora_alpha': 32,
 'lora_dropout': 0.05,
 'lora_targets': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
 'weight_decay': 0.01,
 'max_input_tokens': 2304,
 'max_train_tokens': 2816,
 'max_review_chars': None,
 'gradient_checkpointing': True,
 'logging_steps': 20,
 'warmup_ratio': 0.05}
EVAL = {"batch_size": 1, "max_new_tokens": 40, "loss_samples": 128, "print_samples": 2}
DATA_LIMITS = {"train": None, "val": None, "test": None}
SEED = 42
SELECTION_SEED = 42
INSTALL_DEPS = True

import os

# Trước CUDA/model load; worker mới kế thừa seed hash từ lúc khởi động.
os.environ['PYTHONHASHSEED'] = str(SEED)
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
ACTIVE_LABEL_FORMAT = os.environ.get("SUDO_LABEL_FORMAT", LABEL_FORMAT[0])

# Lưu source các cell để notebook tạo worker DDP độc lập.
WORKER_CELLS = {}
def remember_worker_cell(name):
    source = get_ipython().history_manager.input_hist_raw[-1]
    markers = (f"remember_worker_cell('{name}')", f'remember_worker_cell("{name}")')
    marker = next((item for item in markers if source.rstrip().endswith(item)), None)
    assert marker is not None, f'Không đọc được cell {name}; chạy lại notebook từ đầu.'
    WORKER_CELLS[name] = source[:source.rfind(marker)]

MODEL_REVISION = "main"  # Resolve thành commit SHA trước preflight; reuse SHA khi resume/completed.
LOCALIZATION = {"projection_dim": 128, "lambda_loc": 0.0, "rho": 0.1}
BRIDGE = {"pairs": 512, "task_scale": 0.10, "seed": 42}  # Tăng nhẹ Bridge scale 0.1 -> 0.15, tắt curriculum V4
GOLD_K5_MENTION_GATING = True         # Bước 2.0: chạy trên -k5gated + mask 653 nhãn NONE giả bằng -100
SWAP_AUGMENTATION = True              # Đảo đồng bộ Review 1 <-> Review 2 (50/50 mỗi epoch)
LABEL_SMOOTHING = 0.0                 # Tắt LS để giữ sắc nét biên SAME/MISSING
LORA_SOUP = True                      # Trung bình trọng số LoRA tại e3.0, e3.5, e4.0
SELECTION_MANIFEST_PATH = None        # None: dùng manifest -k5gated đã nhúng
SOURCE_SPANS_PATH = None              # None: build offline sidecar trước khi nạp Qwen weights
RESUME_CHECKPOINT_PATH = None
PREPARE_ONLY = False
MEMORY_SMOKE_ONLY = False
RUN_TEST = True                       # Chọn checkpoint theo Validation, chạy đủ Test ở cuối

# Auto-resolve chuẩn mount Kaggle (/kaggle/input/datasets/... vs /kaggle/input/...) để 1-click Run All.
from pathlib import Path as _Path
def _resolve_kaggle_inputs(dataset_path, teacher_path):
    root = _Path('/kaggle/input')
    dp, tp = _Path(dataset_path), _Path(teacher_path)
    if not dp.exists() and root.is_dir():
        cands = [p for p in sorted(root.rglob(dp.name)) if p.is_dir()]
        if len(cands) != 1:
            cands = sorted({p.parent for p in root.rglob('beer-com-reviews_train.csv')})
        if len(cands) != 1:
            cands = sorted({p.parent for p in root.rglob('dataset_dict.json')})
        if len(cands) == 1:
            dp = cands[0]
    if not tp.is_file() and root.is_dir():
        cands = [p for p in sorted(root.rglob(tp.name)) if p.is_file()]
        if len(cands) == 1:
            tp = cands[0]
    if str(dp) != str(dataset_path) or str(tp) != str(teacher_path):
        print('AUTO-RESOLVED KAGGLE INPUTS:', dp, '|', tp, flush=True)
    return str(dp), str(tp)
if _Path('/kaggle/input').is_dir():
    DATASET_PATH, TEACHER_FULL_PATH = _resolve_kaggle_inputs(DATASET_PATH, TEACHER_FULL_PATH)
remember_worker_cell('settings')
```

---

## Run 2 — `Bridge-B` (`Bridge 512×0.1`, `r=16`, **`lr=3e-4`**, Swap/Soup ON)
- **Notebook:** `distillation/experiments/training/student_v6/SUDO_Student_Rationale_V6_2_Bridge_SwapSoup.ipynb`
- **Datasets:** `nhphuoc/data-training` + `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated`

```python
# Run 2 (Bridge-B) — Qwen3-0.6B, 5ep, Bridge 512x0.10, EW=1.0, LoRA r=16, lr=3e-4, Swap/Soup ON
STUDENT_VERSION = '6.2'
LABEL_FORMAT = ["semantic"]
STUDENT_MODEL = "Qwen/Qwen3-0.6B"
NUM_GPUS = 2                         # DDP train và inference song song trên hai T4
QUANT_4BIT = True                    # 4-bit NF4

DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"
TEACHER_FULL_PATH = '/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated/teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl'
OUTPUT_DIR = '/kaggle/working/student_v6_2_06b_5ep_bridge512_s01_r16_lr3e4'

TEACHER_CONDITION = "gold"
TEACHER_SUPERVISION = "evidence"
TEACHER_DATA_VERSION = 4             # Schema của file GPT; độc lập với Student version
HIGH_PRIORITY_MAX_EVIDENCE_WORDS = 12
MAX_EVIDENCE_WORDS = 14
TEACHER_PRIORITY_POLICY = 'balanced_high_preference_v1'
LOW_PRIORITY_VALIDATION_POLICY = "token_grounded_noncontiguous_balanced_v1"

# Giữ nguyên selection manifest 1.660 pairs đã kiểm toán trên dataset -k5gated.
# Quota dưới đây chỉ là metadata manifest; không chọn lại IDs.
EVIDENCE_PAIRS = 1660
EVIDENCE_BALANCE = {'max_gap': 0.05, 'allow_smaller_quota': False}
EVIDENCE_LOSS_WEIGHT = 1.0

TRAIN = {'epochs': {'rationale': 5},
 'learning_rate': 0.0003,
 'batch_size': 1,
 'gradient_accumulation': 4,
 'lora_r': 16,
 'lora_alpha': 32,
 'lora_dropout': 0.05,
 'lora_targets': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
 'weight_decay': 0.01,
 'max_input_tokens': 2304,
 'max_train_tokens': 2816,
 'max_review_chars': None,
 'gradient_checkpointing': True,
 'logging_steps': 20,
 'warmup_ratio': 0.05}
EVAL = {"batch_size": 1, "max_new_tokens": 40, "loss_samples": 128, "print_samples": 2}
DATA_LIMITS = {"train": None, "val": None, "test": None}
SEED = 42
SELECTION_SEED = 42
INSTALL_DEPS = True

import os

# Trước CUDA/model load; worker mới kế thừa seed hash từ lúc khởi động.
os.environ['PYTHONHASHSEED'] = str(SEED)
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
ACTIVE_LABEL_FORMAT = os.environ.get("SUDO_LABEL_FORMAT", LABEL_FORMAT[0])

# Lưu source các cell để notebook tạo worker DDP độc lập.
WORKER_CELLS = {}
def remember_worker_cell(name):
    source = get_ipython().history_manager.input_hist_raw[-1]
    markers = (f"remember_worker_cell('{name}')", f'remember_worker_cell("{name}")')
    marker = next((item for item in markers if source.rstrip().endswith(item)), None)
    assert marker is not None, f'Không đọc được cell {name}; chạy lại notebook từ đầu.'
    WORKER_CELLS[name] = source[:source.rfind(marker)]

MODEL_REVISION = "main"  # Resolve thành commit SHA trước preflight; reuse SHA khi resume/completed.
LOCALIZATION = {"projection_dim": 128, "lambda_loc": 0.0, "rho": 0.1}
BRIDGE = {"pairs": 512, "task_scale": 0.10, "seed": 42}  # Tăng nhẹ Bridge scale 0.1 -> 0.15, tắt curriculum V4
GOLD_K5_MENTION_GATING = True         # Bước 2.0: chạy trên -k5gated + mask 653 nhãn NONE giả bằng -100
SWAP_AUGMENTATION = True              # Đảo đồng bộ Review 1 <-> Review 2 (50/50 mỗi epoch)
LABEL_SMOOTHING = 0.0                 # Tắt LS để giữ sắc nét biên SAME/MISSING
LORA_SOUP = True                      # Trung bình trọng số LoRA tại e3.0, e3.5, e4.0
SELECTION_MANIFEST_PATH = None        # None: dùng manifest -k5gated đã nhúng
SOURCE_SPANS_PATH = None              # None: build offline sidecar trước khi nạp Qwen weights
RESUME_CHECKPOINT_PATH = None
PREPARE_ONLY = False
MEMORY_SMOKE_ONLY = False
RUN_TEST = True                       # Chọn checkpoint theo Validation, chạy đủ Test ở cuối

# Auto-resolve chuẩn mount Kaggle (/kaggle/input/datasets/... vs /kaggle/input/...) để 1-click Run All.
from pathlib import Path as _Path
def _resolve_kaggle_inputs(dataset_path, teacher_path):
    root = _Path('/kaggle/input')
    dp, tp = _Path(dataset_path), _Path(teacher_path)
    if not dp.exists() and root.is_dir():
        cands = [p for p in sorted(root.rglob(dp.name)) if p.is_dir()]
        if len(cands) != 1:
            cands = sorted({p.parent for p in root.rglob('beer-com-reviews_train.csv')})
        if len(cands) != 1:
            cands = sorted({p.parent for p in root.rglob('dataset_dict.json')})
        if len(cands) == 1:
            dp = cands[0]
    if not tp.is_file() and root.is_dir():
        cands = [p for p in sorted(root.rglob(tp.name)) if p.is_file()]
        if len(cands) == 1:
            tp = cands[0]
    if str(dp) != str(dataset_path) or str(tp) != str(teacher_path):
        print('AUTO-RESOLVED KAGGLE INPUTS:', dp, '|', tp, flush=True)
    return str(dp), str(tp)
if _Path('/kaggle/input').is_dir():
    DATASET_PATH, TEACHER_FULL_PATH = _resolve_kaggle_inputs(DATASET_PATH, TEACHER_FULL_PATH)
remember_worker_cell('settings')
```

---

## Run 3 — `Loc-A` (`4-ch λ_loc=0.1`, `r=16`, `lr=2e-4`, Swap/Soup OFF)
- **Notebook:** `distillation/experiments/training/student_v3/SUDO_Student_Rationale_V3_7_SwapSoup.ipynb`
- **Datasets:** `nhphuoc/data-training` + `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated`

```python
# Run 3 (Loc-A) — Qwen3-0.6B, 5ep, 4-ch Localization (lambda_loc=0.1), EW=1.0, LoRA r=16, lr=2e-4, Swap/Soup OFF
STUDENT_VERSION = '3.7'
LABEL_FORMAT = ["semantic"]
STUDENT_MODEL = "Qwen/Qwen3-0.6B"
NUM_GPUS = 2                         # DDP train và inference song song trên hai T4
QUANT_4BIT = True                    # 4-bit NF4

DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"
TEACHER_FULL_PATH = '/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated/teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl'
OUTPUT_DIR = '/kaggle/working/student_v3_3_06b_5ep_loc01_r16_lr2e4'

TEACHER_CONDITION = "gold"
TEACHER_SUPERVISION = "evidence"
TEACHER_DATA_VERSION = 4             # Schema của file GPT; độc lập với Student version
HIGH_PRIORITY_MAX_EVIDENCE_WORDS = 12
MAX_EVIDENCE_WORDS = 14
TEACHER_PRIORITY_POLICY = 'balanced_high_preference_v1'
LOW_PRIORITY_VALIDATION_POLICY = "token_grounded_noncontiguous_balanced_v1"

# Giữ selection manifest V3.1. V3.2 không sinh evidence; V3.3 có task evidence riêng.
# Quota dưới đây chỉ là metadata V3.1; không chọn lại IDs.
EVIDENCE_PAIRS = 1660
EVIDENCE_BALANCE = {'max_gap': 0.05, 'allow_smaller_quota': False}
EVIDENCE_LOSS_WEIGHT = 1.0

TRAIN = {'epochs': {'rationale': 5},
 'learning_rate': 0.0002,
 'batch_size': 1,
 'gradient_accumulation': 4,
 'lora_r': 16,
 'lora_alpha': 32,
 'lora_dropout': 0.05,
 'lora_targets': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
 'weight_decay': 0.01,
 'max_input_tokens': 2048,
 'max_train_tokens': 2560,
 'max_review_chars': None,
 'gradient_checkpointing': True,
 'logging_steps': 20,
 'warmup_ratio': 0.05}
EVAL = {"batch_size": 1, "max_new_tokens": 40, "loss_samples": 128, "print_samples": 2}
DATA_LIMITS = {"train": None, "val": None, "test": None}
SEED = 42
SELECTION_SEED = 42
INSTALL_DEPS = True

import os

# Trước CUDA/model load; worker mới kế thừa seed hash từ lúc khởi động.
os.environ['PYTHONHASHSEED'] = str(SEED)
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
ACTIVE_LABEL_FORMAT = os.environ.get("SUDO_LABEL_FORMAT", LABEL_FORMAT[0])

# Lưu source các cell để notebook tạo worker DDP độc lập.
WORKER_CELLS = {}
def remember_worker_cell(name):
    source = get_ipython().history_manager.input_hist_raw[-1]
    markers = (f"remember_worker_cell('{name}')", f'remember_worker_cell("{name}")')
    marker = next((item for item in markers if source.rstrip().endswith(item)), None)
    assert marker is not None, f'Không đọc được cell {name}; chạy lại notebook từ đầu.'
    WORKER_CELLS[name] = source[:source.rfind(marker)]

# Defaults thử nghiệm, không phải optimum hoặc một PU loss lý thuyết.
MODEL_REVISION = "main"  # Resolve thành commit SHA trước preflight; reuse SHA khi resume/completed.
LOCALIZATION = {'projection_dim': 128, 'lambda_loc': 0.1, 'rho': 0.1}
GOLD_K5_MENTION_GATING = True  # Step 2.0: lọc span bịa (m_{i,a}=0) và mask nhãn NONE giả (m_{i,a}=1) từ đồ thị Gold K5.
SWAP_AUGMENTATION = False  # Tắt để giữ ablation 4-ch thuần.
LABEL_SMOOTHING = 0.0
LORA_SOUP = False  # Tắt để giữ ablation 4-ch thuần.
SELECTION_MANIFEST_PATH = None  # None: manifest GPT06/11 thực tế đã nhúng; không chọn lại/bù IDs.
SOURCE_SPANS_PATH = None  # None: build offline sidecar trước khi nạp Qwen weights.
RESUME_CHECKPOINT_PATH = None  # Epoch checkpoint của chính run này; giữ nguyên OUTPUT_DIR/settings.
PREPARE_ONLY = False  # True: build spans + full-token targets/caps, chưa nạp weights/train.
MEMORY_SMOKE_ONLY = False  # True: longest selected pair, mọi GPU, forward/backward/update; dừng, không train chính.
RUN_TEST = True  # Chạy đủ Test bằng best Val checkpoint (chọn model theo Val).

# Auto-resolve chuẩn mount Kaggle (/kaggle/input/datasets/... vs /kaggle/input/...) để 1-click Run All.
from pathlib import Path as _Path
def _resolve_kaggle_inputs(dataset_path, teacher_path):
    root = _Path('/kaggle/input')
    dp, tp = _Path(dataset_path), _Path(teacher_path)
    if not dp.exists() and root.is_dir():
        cands = [p for p in sorted(root.rglob(dp.name)) if p.is_dir()]
        if len(cands) != 1:
            cands = sorted({p.parent for p in root.rglob('beer-com-reviews_train.csv')})
        if len(cands) != 1:
            cands = sorted({p.parent for p in root.rglob('dataset_dict.json')})
        if len(cands) == 1:
            dp = cands[0]
    if not tp.is_file() and root.is_dir():
        cands = [p for p in sorted(root.rglob(tp.name)) if p.is_file()]
        if len(cands) == 1:
            tp = cands[0]
    if str(dp) != str(dataset_path) or str(tp) != str(teacher_path):
        print('AUTO-RESOLVED KAGGLE INPUTS:', dp, '|', tp, flush=True)
    return str(dp), str(tp)
if _Path('/kaggle/input').is_dir():
    DATASET_PATH, TEACHER_FULL_PATH = _resolve_kaggle_inputs(DATASET_PATH, TEACHER_FULL_PATH)
remember_worker_cell('settings')
```

---

## Run 4 — `Loc-B` (`4-ch λ_loc=0.1`, `r=16`, **`lr=3e-4`**, Swap/Soup OFF)
- **Notebook:** `distillation/experiments/training/student_v3/SUDO_Student_Rationale_V3_7_SwapSoup.ipynb`
- **Datasets:** `nhphuoc/data-training` + `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated`

```python
# Run 4 (Loc-B) — Qwen3-0.6B, 5ep, 4-ch Localization (lambda_loc=0.1), EW=1.0, LoRA r=16, lr=3e-4, Swap/Soup OFF
STUDENT_VERSION = '3.7'
LABEL_FORMAT = ["semantic"]
STUDENT_MODEL = "Qwen/Qwen3-0.6B"
NUM_GPUS = 2                         # DDP train và inference song song trên hai T4
QUANT_4BIT = True                    # 4-bit NF4

DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"
TEACHER_FULL_PATH = '/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated/teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl'
OUTPUT_DIR = '/kaggle/working/student_v3_3_06b_5ep_loc01_r16_lr3e4'

TEACHER_CONDITION = "gold"
TEACHER_SUPERVISION = "evidence"
TEACHER_DATA_VERSION = 4             # Schema của file GPT; độc lập với Student version
HIGH_PRIORITY_MAX_EVIDENCE_WORDS = 12
MAX_EVIDENCE_WORDS = 14
TEACHER_PRIORITY_POLICY = 'balanced_high_preference_v1'
LOW_PRIORITY_VALIDATION_POLICY = "token_grounded_noncontiguous_balanced_v1"

# Giữ selection manifest V3.1. V3.2 không sinh evidence; V3.3 có task evidence riêng.
# Quota dưới đây chỉ là metadata V3.1; không chọn lại IDs.
EVIDENCE_PAIRS = 1660
EVIDENCE_BALANCE = {'max_gap': 0.05, 'allow_smaller_quota': False}
EVIDENCE_LOSS_WEIGHT = 1.0

TRAIN = {'epochs': {'rationale': 5},
 'learning_rate': 0.0003,
 'batch_size': 1,
 'gradient_accumulation': 4,
 'lora_r': 16,
 'lora_alpha': 32,
 'lora_dropout': 0.05,
 'lora_targets': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
 'weight_decay': 0.01,
 'max_input_tokens': 2048,
 'max_train_tokens': 2560,
 'max_review_chars': None,
 'gradient_checkpointing': True,
 'logging_steps': 20,
 'warmup_ratio': 0.05}
EVAL = {"batch_size": 1, "max_new_tokens": 40, "loss_samples": 128, "print_samples": 2}
DATA_LIMITS = {"train": None, "val": None, "test": None}
SEED = 42
SELECTION_SEED = 42
INSTALL_DEPS = True

import os

# Trước CUDA/model load; worker mới kế thừa seed hash từ lúc khởi động.
os.environ['PYTHONHASHSEED'] = str(SEED)
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
ACTIVE_LABEL_FORMAT = os.environ.get("SUDO_LABEL_FORMAT", LABEL_FORMAT[0])

# Lưu source các cell để notebook tạo worker DDP độc lập.
WORKER_CELLS = {}
def remember_worker_cell(name):
    source = get_ipython().history_manager.input_hist_raw[-1]
    markers = (f"remember_worker_cell('{name}')", f'remember_worker_cell("{name}")')
    marker = next((item for item in markers if source.rstrip().endswith(item)), None)
    assert marker is not None, f'Không đọc được cell {name}; chạy lại notebook từ đầu.'
    WORKER_CELLS[name] = source[:source.rfind(marker)]

# Defaults thử nghiệm, không phải optimum hoặc một PU loss lý thuyết.
MODEL_REVISION = "main"  # Resolve thành commit SHA trước preflight; reuse SHA khi resume/completed.
LOCALIZATION = {'projection_dim': 128, 'lambda_loc': 0.1, 'rho': 0.1}
GOLD_K5_MENTION_GATING = True  # Step 2.0: lọc span bịa (m_{i,a}=0) và mask nhãn NONE giả (m_{i,a}=1) từ đồ thị Gold K5.
SWAP_AUGMENTATION = False  # Tắt để giữ ablation 4-ch thuần.
LABEL_SMOOTHING = 0.0
LORA_SOUP = False  # Tắt để giữ ablation 4-ch thuần.
SELECTION_MANIFEST_PATH = None  # None: manifest GPT06/11 thực tế đã nhúng; không chọn lại/bù IDs.
SOURCE_SPANS_PATH = None  # None: build offline sidecar trước khi nạp Qwen weights.
RESUME_CHECKPOINT_PATH = None  # Epoch checkpoint của chính run này; giữ nguyên OUTPUT_DIR/settings.
PREPARE_ONLY = False  # True: build spans + full-token targets/caps, chưa nạp weights/train.
MEMORY_SMOKE_ONLY = False  # True: longest selected pair, mọi GPU, forward/backward/update; dừng, không train chính.
RUN_TEST = True  # Chạy đủ Test bằng best Val checkpoint (chọn model theo Val).

# Auto-resolve chuẩn mount Kaggle (/kaggle/input/datasets/... vs /kaggle/input/...) để 1-click Run All.
from pathlib import Path as _Path
def _resolve_kaggle_inputs(dataset_path, teacher_path):
    root = _Path('/kaggle/input')
    dp, tp = _Path(dataset_path), _Path(teacher_path)
    if not dp.exists() and root.is_dir():
        cands = [p for p in sorted(root.rglob(dp.name)) if p.is_dir()]
        if len(cands) != 1:
            cands = sorted({p.parent for p in root.rglob('beer-com-reviews_train.csv')})
        if len(cands) != 1:
            cands = sorted({p.parent for p in root.rglob('dataset_dict.json')})
        if len(cands) == 1:
            dp = cands[0]
    if not tp.is_file() and root.is_dir():
        cands = [p for p in sorted(root.rglob(tp.name)) if p.is_file()]
        if len(cands) == 1:
            tp = cands[0]
    if str(dp) != str(dataset_path) or str(tp) != str(teacher_path):
        print('AUTO-RESOLVED KAGGLE INPUTS:', dp, '|', tp, flush=True)
    return str(dp), str(tp)
if _Path('/kaggle/input').is_dir():
    DATASET_PATH, TEACHER_FULL_PATH = _resolve_kaggle_inputs(DATASET_PATH, TEACHER_FULL_PATH)
remember_worker_cell('settings')
```

---

## Run 5 — `V3.9-A` (`Anti-Dilution + Sym-TTA`, `EW=0.5, LDW=3.0`, `r=16`, `lr=2e-4`)
- **Notebook:** `distillation/experiments/training/student_v3/SUDO_Student_LabelFirst_V3_9_Clean_AntiDilution.ipynb`
- **Datasets:** `nhphuoc/data-training` + **`nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126`** *(⚠️ bản **raw**)*

```python
# Run 5 (V3.9-A) — Qwen3-0.6B, 5ep, Anti-Dilution (EW=0.5, LDW=3.0) + Sym-TTA, LoRA r=16, lr=2e-4
STUDENT_VERSION = "3.9"
STUDENT_MODEL = "Qwen/Qwen3-0.6B"
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"  # Pinned official Hub commit (Qwen/Qwen3-0.6B).
RESOLVED_MODEL_REVISION = MODEL_REVISION
LABEL_FORMAT = ["semantic"]
NUM_GPUS = 2
QUANT_4BIT = True
DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"
TEACHER_FULL_PATH = "/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl"
OUTPUT_DIR = "/kaggle/working/student_v3_9_06b_5ep_antidilution_r16_lr2e4"

TEACHER_CONDITION = "gold"
TEACHER_SUPERVISION = "evidence"
TEACHER_DATA_VERSION = 4
HIGH_PRIORITY_MAX_EVIDENCE_WORDS = 12
MAX_EVIDENCE_WORDS = 14
TEACHER_PRIORITY_POLICY = "balanced_high_preference_v1"
LOW_PRIORITY_VALIDATION_POLICY = "token_grounded_noncontiguous_balanced_v1"
EVIDENCE_PAIRS = 1660                  # Frozen High IDs embedded from the prior manifest.
EVIDENCE_BALANCE = {"max_gap": 0.05, "allow_smaller_quota": False}  # Importer contract; no reselection.
EVIDENCE_LOSS_WEIGHT = 0.5
ASPECT_AUX_WEIGHTS = {"appearance": 1.0, "aroma": 1.0, "palate": 0.40, "taste": 0.75}
LABEL_DECISION_WEIGHT = 3.0
FORMAT_TOKEN_WEIGHT = 0.05
DECISION_LOSS = {
    "presence_pos_weight": 0.90,
    "active_targets": [[0.94, 0.01, 0.05], [0.01, 0.94, 0.05], [0.03, 0.03, 0.94]],
    "same_margin_weight": 0.15,
    "same_tau": 1.0,
}
LABEL_SMOOTHING = 0.0                 # No full-vocabulary smoothing.
LOCALIZATION = {"lambda_loc": 0.0}

TRAIN = {
    "epochs": {"rationale": 5},       # Existing setup key; algorithm is Label-First.
    "learning_rate": 2e-4,
    "warmup_ratio": 0.06,
    "batch_size": 1, "gradient_accumulation": 4,  # 8 original pairs/update.
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "weight_decay": 0.02,
    "max_input_tokens": 2048, "max_train_tokens": 2560,
    "max_review_chars": None,
    "gradient_checkpointing": True,
    "logging_steps": 20,
}
EVAL = {"batch_size": 1, "max_new_tokens": 40, "loss_samples": 128, "print_samples": 2}
DATA_LIMITS = {"train": None, "val": None, "test": None}
RUN_TEST = True
PREPARE_ONLY = False                  # True: tokenizer/K5/selection checks; no Qwen weights.
SEED = 42
INSTALL_DEPS = True

import os
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
ACTIVE_LABEL_FORMAT = "semantic"
WORKER_CELLS = {}
def remember_worker_cell(name):
    source = get_ipython().history_manager.input_hist_raw[-1]
    markers = (f"remember_worker_cell('{name}')", f'remember_worker_cell("{name}")')
    marker = next((m for m in markers if source.rstrip().endswith(m)), None)
    assert marker is not None, f"Không đọc được cell {name}; Run All từ đầu."
    WORKER_CELLS[name] = source[:source.rfind(marker)]

# Resolve alternate Kaggle mount forms without substituting another Teacher.
from pathlib import Path as _Path
_root = _Path('/kaggle/input')
if _root.is_dir():
    if not _Path(DATASET_PATH).exists():
        _matches = sorted(p for p in _root.rglob(_Path(DATASET_PATH).name) if p.is_dir())
        if len(_matches) != 1:
            _matches = sorted({p.parent for p in _root.rglob('beer-com-reviews_train.csv')})
        if len(_matches) != 1:
            _matches = sorted({p.parent for p in _root.rglob('dataset_dict.json')})
        if len(_matches) == 1:
            DATASET_PATH = str(_matches[0])
    if not _Path(TEACHER_FULL_PATH).is_file():
        _matches = sorted(_root.rglob(_Path(TEACHER_FULL_PATH).name))
        if len(_matches) == 1:
            TEACHER_FULL_PATH = str(_matches[0])

remember_worker_cell('settings')
```

---

## Run 6 — `V3.9-B` (`Anti-Dilution + Sym-TTA`, `EW=0.5, LDW=3.0`, `r=16`, **`lr=3e-4`**)
- **Notebook:** `distillation/experiments/training/student_v3/SUDO_Student_LabelFirst_V3_9_Clean_AntiDilution.ipynb`
- **Datasets:** `nhphuoc/data-training` + **`nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126`** *(⚠️ bản **raw**)*

```python
# Run 6 (V3.9-B) — Qwen3-0.6B, 5ep, Anti-Dilution (EW=0.5, LDW=3.0) + Sym-TTA, LoRA r=16, lr=3e-4
STUDENT_VERSION = "3.9"
STUDENT_MODEL = "Qwen/Qwen3-0.6B"
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"  # Pinned official Hub commit (Qwen/Qwen3-0.6B).
RESOLVED_MODEL_REVISION = MODEL_REVISION
LABEL_FORMAT = ["semantic"]
NUM_GPUS = 2
QUANT_4BIT = True
DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"
TEACHER_FULL_PATH = "/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl"
OUTPUT_DIR = "/kaggle/working/student_v3_9_06b_5ep_antidilution_r16_lr3e4"

TEACHER_CONDITION = "gold"
TEACHER_SUPERVISION = "evidence"
TEACHER_DATA_VERSION = 4
HIGH_PRIORITY_MAX_EVIDENCE_WORDS = 12
MAX_EVIDENCE_WORDS = 14
TEACHER_PRIORITY_POLICY = "balanced_high_preference_v1"
LOW_PRIORITY_VALIDATION_POLICY = "token_grounded_noncontiguous_balanced_v1"
EVIDENCE_PAIRS = 1660                  # Frozen High IDs embedded from the prior manifest.
EVIDENCE_BALANCE = {"max_gap": 0.05, "allow_smaller_quota": False}  # Importer contract; no reselection.
EVIDENCE_LOSS_WEIGHT = 0.5
ASPECT_AUX_WEIGHTS = {"appearance": 1.0, "aroma": 1.0, "palate": 0.40, "taste": 0.75}
LABEL_DECISION_WEIGHT = 3.0
FORMAT_TOKEN_WEIGHT = 0.05
DECISION_LOSS = {
    "presence_pos_weight": 0.90,
    "active_targets": [[0.94, 0.01, 0.05], [0.01, 0.94, 0.05], [0.03, 0.03, 0.94]],
    "same_margin_weight": 0.15,
    "same_tau": 1.0,
}
LABEL_SMOOTHING = 0.0                 # No full-vocabulary smoothing.
LOCALIZATION = {"lambda_loc": 0.0}

TRAIN = {
    "epochs": {"rationale": 5},       # Existing setup key; algorithm is Label-First.
    "learning_rate": 3e-4,
    "warmup_ratio": 0.06,
    "batch_size": 1, "gradient_accumulation": 4,  # 8 original pairs/update.
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "weight_decay": 0.02,
    "max_input_tokens": 2048, "max_train_tokens": 2560,
    "max_review_chars": None,
    "gradient_checkpointing": True,
    "logging_steps": 20,
}
EVAL = {"batch_size": 1, "max_new_tokens": 40, "loss_samples": 128, "print_samples": 2}
DATA_LIMITS = {"train": None, "val": None, "test": None}
RUN_TEST = True
PREPARE_ONLY = False                  # True: tokenizer/K5/selection checks; no Qwen weights.
SEED = 42
INSTALL_DEPS = True

import os
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
ACTIVE_LABEL_FORMAT = "semantic"
WORKER_CELLS = {}
def remember_worker_cell(name):
    source = get_ipython().history_manager.input_hist_raw[-1]
    markers = (f"remember_worker_cell('{name}')", f'remember_worker_cell("{name}")')
    marker = next((m for m in markers if source.rstrip().endswith(m)), None)
    assert marker is not None, f"Không đọc được cell {name}; Run All từ đầu."
    WORKER_CELLS[name] = source[:source.rfind(marker)]

# Resolve alternate Kaggle mount forms without substituting another Teacher.
from pathlib import Path as _Path
_root = _Path('/kaggle/input')
if _root.is_dir():
    if not _Path(DATASET_PATH).exists():
        _matches = sorted(p for p in _root.rglob(_Path(DATASET_PATH).name) if p.is_dir())
        if len(_matches) != 1:
            _matches = sorted({p.parent for p in _root.rglob('beer-com-reviews_train.csv')})
        if len(_matches) != 1:
            _matches = sorted({p.parent for p in _root.rglob('dataset_dict.json')})
        if len(_matches) == 1:
            DATASET_PATH = str(_matches[0])
    if not _Path(TEACHER_FULL_PATH).is_file():
        _matches = sorted(_root.rglob(_Path(TEACHER_FULL_PATH).name))
        if len(_matches) == 1:
            TEACHER_FULL_PATH = str(_matches[0])

remember_worker_cell('settings')
```
