# Bốn cấu hình cell 1 — V6.4 và V3.11

Ngày chuẩn bị: 01/12/2026. File này chỉ để copy thủ công các giá trị trực tiếp vào cell Settings.

**Cách chạy:** import đúng notebook, thay **toàn bộ cell Settings** bằng đúng một khối Python dưới đây, bật **GPU T4 ×2 + Internet**, attach hai datasets rồi Run All. Giữ cả dòng cuối `remember_worker_cell('settings')`. Mỗi run có OUTPUT_DIR riêng; notebook không còn cơ chế chọn run ghi đè các giá trị đã nhập.

Các cấu hình áp dụng cho hai notebook hiện tại đã hỗ trợ N/weight cấu hình được. Bản V6.4 trước lượt chuẩn bị này còn guard khóa 512×0.1; đổi cell Settings của bản đó sẽ không đủ. Không thay các cell runtime khác khi dùng bản hiện tại.

Datasets cần attach:
- Gold: `nhphuoc/data-training`.
- Teacher: `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated`.

File Teacher đã điền trong cả bốn cell:
`/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated/teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl`.

| Run | Notebook | Tham số so sánh | Ngân sách |
|---|---|---|---|
| B1 | `SUDO_Student_Rationale_V6_4_BridgeDropout.ipynb` | Bridge N=1024, weight=0.1; N×weight=102.4 | 4 epochs; 1660 attempted updates |
| B2 | `SUDO_Student_Rationale_V6_4_BridgeDropout.ipynb` | Bridge N=1024, weight=0.2; N×weight=204.8 | 4 epochs; 1660 attempted updates |
| G1 | `SUDO_Student_LabelFirst_V3_11_EvidenceGuided.ipynb` | gate_init=0.0 | 3 epochs; 1245 attempted updates |
| G2 | `SUDO_Student_LabelFirst_V3_11_EvidenceGuided.ipynb` | gate_init=0.05 | 3 epochs; 1245 attempted updates |

B1/B2 giữ cùng IDs, seed và dropout25%; chỉ đổi Bridge weight. Pool frozen1660 Teacher IDs có1512 pair đủ điều kiện theo phân tích offline; N1024 không cần thêm low. Notebook kiểm tra lại eligibility khi preflight. Mỗi epoch có3320 Gold +1660 evidence-generation +1024 Bridge/replay sequences; effective batch8 original pairs. N×weight chỉ là proxy exposure có trọng số, không phải phần trăm loss/gradient.

G1/G2 chỉ khác gate khởi tạo, giữ decision3/evidence0.5/format0.25, localization0.1, K1660 và cùng LR2e-4. G2 cho label gradient vào pooling ngay từ forward đầu nhưng cũng đưa residual ngẫu nhiên vào quyết định sớm hơn. Gate là tham số học được, không giữ cố định0.05 suốt run.

Đây là cấu hình thử nghiệm có cơ sở từ base runs và ràng buộc dữ liệu, chưa có kết quả bảo đảm F1 tăng. Dùng validation chọn checkpoint; Test để báo cáo.

## B1 — Bridge 1024 × 0.1

Notebook: `distillation/experiments/training/student_v6/SUDO_Student_Rationale_V6_4_BridgeDropout.ipynb`.

```python
STUDENT_VERSION = '6.4'
LABEL_FORMAT = ["semantic"]
STUDENT_MODEL = "Qwen/Qwen3-1.7B"
NUM_GPUS = 2                         # DDP train và inference song song trên hai T4
QUANT_4BIT = True                    # 4-bit NF4

DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"
TEACHER_FULL_PATH = '/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated/teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl'
OUTPUT_DIR = '/kaggle/working/v64_gpt0611_b1024_s01_d25'

TEACHER_CONDITION = "gold"
TEACHER_SUPERVISION = "evidence"
TEACHER_DATA_VERSION = 4             # Schema của file GPT; độc lập với Student version
HIGH_PRIORITY_MAX_EVIDENCE_WORDS = 12
MAX_EVIDENCE_WORDS = 14
TEACHER_PRIORITY_POLICY = 'balanced_high_preference_v1'
LOW_PRIORITY_VALIDATION_POLICY = "token_grounded_noncontiguous_balanced_v1"

EVIDENCE_PAIRS = 1660
EVIDENCE_BALANCE = {'max_gap': 0.05, 'allow_smaller_quota': False}
EVIDENCE_LOSS_WEIGHT = 1.0

TRAIN = {'epochs': {'rationale': 4},
 'learning_rate': 0.00015,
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
 'warmup_ratio': 0.03}
EVAL = {"batch_size": 1, "max_new_tokens": 40, "loss_samples": 128, "print_samples": 2}
DATA_LIMITS = {"train": None, "val": None, "test": None}
SEED = 42
SELECTION_SEED = 42
INSTALL_DEPS = True

import os

os.environ['PYTHONHASHSEED'] = str(SEED)
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
ACTIVE_LABEL_FORMAT = os.environ.get("SUDO_LABEL_FORMAT", LABEL_FORMAT[0])

WORKER_CELLS = {}
def remember_worker_cell(name):
    source = get_ipython().history_manager.input_hist_raw[-1]
    markers = (f"remember_worker_cell('{name}')", f'remember_worker_cell("{name}")')
    marker = next((item for item in markers if source.rstrip().endswith(item)), None)
    assert marker is not None, f'Không đọc được cell {name}; chạy lại notebook từ đầu.'
    WORKER_CELLS[name] = source[:source.rfind(marker)]

MODEL_REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
LOCALIZATION = {'projection_dim': 128, 'lambda_loc': 0.0, 'rho': 0.1}
BRIDGE = {'pairs': 1024, 'task_scale': 0.1, 'seed': 42, 'chunk_dropout': 0.25, 'rotate_ids': False}
GOLD_K5_MENTION_GATING = True         # K5 gating/masking nội bộ; không sửa file Teacher.
SWAP_AUGMENTATION = True
LABEL_SMOOTHING = 0.05
LORA_SOUP = True
SELECTION_MANIFEST_PATH = None        # None: dùng manifest -k5gated đã nhúng
SOURCE_SPANS_PATH = None              # None: build offline sidecar trước khi nạp Qwen weights
RESUME_CHECKPOINT_PATH = None
PREPARE_ONLY = False
MEMORY_SMOKE_ONLY = False
RUN_TEST = True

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

## B2 — Bridge 1024 × 0.2

Notebook: `distillation/experiments/training/student_v6/SUDO_Student_Rationale_V6_4_BridgeDropout.ipynb`.

```python
STUDENT_VERSION = '6.4'
LABEL_FORMAT = ["semantic"]
STUDENT_MODEL = "Qwen/Qwen3-1.7B"
NUM_GPUS = 2                         # DDP train và inference song song trên hai T4
QUANT_4BIT = True                    # 4-bit NF4

DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"
TEACHER_FULL_PATH = '/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated/teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl'
OUTPUT_DIR = '/kaggle/working/v64_gpt0611_b1024_s02_d25'

TEACHER_CONDITION = "gold"
TEACHER_SUPERVISION = "evidence"
TEACHER_DATA_VERSION = 4             # Schema của file GPT; độc lập với Student version
HIGH_PRIORITY_MAX_EVIDENCE_WORDS = 12
MAX_EVIDENCE_WORDS = 14
TEACHER_PRIORITY_POLICY = 'balanced_high_preference_v1'
LOW_PRIORITY_VALIDATION_POLICY = "token_grounded_noncontiguous_balanced_v1"

EVIDENCE_PAIRS = 1660
EVIDENCE_BALANCE = {'max_gap': 0.05, 'allow_smaller_quota': False}
EVIDENCE_LOSS_WEIGHT = 1.0

TRAIN = {'epochs': {'rationale': 4},
 'learning_rate': 0.00015,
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
 'warmup_ratio': 0.03}
EVAL = {"batch_size": 1, "max_new_tokens": 40, "loss_samples": 128, "print_samples": 2}
DATA_LIMITS = {"train": None, "val": None, "test": None}
SEED = 42
SELECTION_SEED = 42
INSTALL_DEPS = True

import os

os.environ['PYTHONHASHSEED'] = str(SEED)
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
ACTIVE_LABEL_FORMAT = os.environ.get("SUDO_LABEL_FORMAT", LABEL_FORMAT[0])

WORKER_CELLS = {}
def remember_worker_cell(name):
    source = get_ipython().history_manager.input_hist_raw[-1]
    markers = (f"remember_worker_cell('{name}')", f'remember_worker_cell("{name}")')
    marker = next((item for item in markers if source.rstrip().endswith(item)), None)
    assert marker is not None, f'Không đọc được cell {name}; chạy lại notebook từ đầu.'
    WORKER_CELLS[name] = source[:source.rfind(marker)]

MODEL_REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
LOCALIZATION = {'projection_dim': 128, 'lambda_loc': 0.0, 'rho': 0.1}
BRIDGE = {'pairs': 1024, 'task_scale': 0.2, 'seed': 42, 'chunk_dropout': 0.25, 'rotate_ids': False}
GOLD_K5_MENTION_GATING = True         # K5 gating/masking nội bộ; không sửa file Teacher.
SWAP_AUGMENTATION = True
LABEL_SMOOTHING = 0.05
LORA_SOUP = True
SELECTION_MANIFEST_PATH = None        # None: dùng manifest -k5gated đã nhúng
SOURCE_SPANS_PATH = None              # None: build offline sidecar trước khi nạp Qwen weights
RESUME_CHECKPOINT_PATH = None
PREPARE_ONLY = False
MEMORY_SMOKE_ONLY = False
RUN_TEST = True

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

## G1 — Readout gate_init = 0.0

Notebook: `distillation/experiments/training/student_v3/SUDO_Student_LabelFirst_V3_11_EvidenceGuided.ipynb`.

```python
# V3.11 Evidence-Guided Label-First: Qwen3-1.7B + GPT0611 k5-gated, fixed K1660.
STUDENT_VERSION = '3.11'
STUDENT_MODEL = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"  # Pinned official Hub commit.
RESOLVED_MODEL_REVISION = MODEL_REVISION
LABEL_FORMAT = ["semantic"]
NUM_GPUS = 2
QUANT_4BIT = True
DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"
TEACHER_FULL_PATH = '/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated/teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl'
OUTPUT_DIR = '/kaggle/working/v311_gpt0611_g000_loc01'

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
FORMAT_TOKEN_WEIGHT = 0.25
DECISION_LOSS = {'presence_pos_weight': 0.9,
 'active_targets': [[0.94, 0.01, 0.05], [0.01, 0.94, 0.05], [0.03, 0.03, 0.94]],
 'same_margin_weight': 0.15,
 'same_tau': 1.0}
LABEL_SMOOTHING = 0.0
LOCALIZATION = {'lambda_loc': 0.1, 'rho': 0.1, 'mass_weight': 0.25}

TRAIN = {'epochs': {'rationale': 3},
 'learning_rate': 0.0002,
 'warmup_ratio': 0.03,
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
 'logging_steps': 20}
EVAL = {'batch_size': 1,
 'max_new_tokens': 40,
 'loss_samples': 128,
 'print_samples': 2,
 'readout_ablation': True}
DATA_LIMITS = {"train": None, "val": None, "test": None}
RUN_TEST = True
PREPARE_ONLY = False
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

GUIDED_READOUT = {'enabled': True, 'projection_dim': 128, 'gate_init': 0.0}

remember_worker_cell('settings')
```

## G2 — Readout gate_init = 0.05

Notebook: `distillation/experiments/training/student_v3/SUDO_Student_LabelFirst_V3_11_EvidenceGuided.ipynb`.

```python
# V3.11 Evidence-Guided Label-First: Qwen3-1.7B + GPT0611 k5-gated, fixed K1660.
STUDENT_VERSION = '3.11'
STUDENT_MODEL = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"  # Pinned official Hub commit.
RESOLVED_MODEL_REVISION = MODEL_REVISION
LABEL_FORMAT = ["semantic"]
NUM_GPUS = 2
QUANT_4BIT = True
DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"
TEACHER_FULL_PATH = '/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated/teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl'
OUTPUT_DIR = '/kaggle/working/v311_gpt0611_g005_loc01'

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
FORMAT_TOKEN_WEIGHT = 0.25
DECISION_LOSS = {'presence_pos_weight': 0.9,
 'active_targets': [[0.94, 0.01, 0.05], [0.01, 0.94, 0.05], [0.03, 0.03, 0.94]],
 'same_margin_weight': 0.15,
 'same_tau': 1.0}
LABEL_SMOOTHING = 0.0
LOCALIZATION = {'lambda_loc': 0.1, 'rho': 0.1, 'mass_weight': 0.25}

TRAIN = {'epochs': {'rationale': 3},
 'learning_rate': 0.0002,
 'warmup_ratio': 0.03,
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
 'logging_steps': 20}
EVAL = {'batch_size': 1,
 'max_new_tokens': 40,
 'loss_samples': 128,
 'print_samples': 2,
 'readout_ablation': True}
DATA_LIMITS = {"train": None, "val": None, "test": None}
RUN_TEST = True
PREPARE_ONLY = False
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

GUIDED_READOUT = {'enabled': True, 'projection_dim': 128, 'gate_init': 0.05}

remember_worker_cell('settings')
```
