"""Build standalone, run-ready 1-GPU Google Colab notebook:
  distillation/experiments/training/best_student/SUDO_V3_1_New_Colab_s42.ipynb

Derived from:
  distillation/experiments/training/best_student/SUDO_V3_1_New_Kaggle.ipynb

Priority 1 configuration:
  - Baseline V3.1 Rationale New: seed=42, SELECTION_SEED=42, Qwen/Qwen3-1.7B,
    3 epochs, K=1,660 (MILP balanced, max_gap=0.05), w=1.0, GPT0611 raw.
  - 1-GPU Colab (T4 15GB / L4 / A100): NUM_GPUS=1, QUANT_4BIT=True,
    batch_size=1 x gradient_accumulation=8 = effective batch 8 pairs
    (1,245 optimizer updates over 3 epochs, exact match to Kaggle 2xT4 1x4x2).
  - Idempotent Google Drive mount (/content/drive) + zero-auth kagglehub
    auto-download of both public Kaggle datasets, with resolved local paths
    propagated via env vars (SUDO_DATASET_PATH / SUDO_TEACHER_FULL_PATH) so
    the training worker subprocess never re-mounts Drive or re-queries Kaggle.
  - Preserves 100% of pure-PyTorch safetensors FP16 LoRA merge (zero PeftModel
    / torchao bug), length-sorted batched eval with KV-cache fix, post-hoc
    Test swap-consistency diagnostic, and full VRAM release between train
    subprocess exit and FP16 Test load.
"""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_NB = ROOT / "experiments/training/best_student/SUDO_V3_1_New_Kaggle.ipynb"
OUT_NB = ROOT / "experiments/training/best_student/SUDO_V3_1_New_Colab_s42.ipynb"


INTRO_MD = """# SUDO — Student Rationale V3.1 New (Google Colab 1-GPU — Priority 1: `seed=42`)

**Cấu hình chạy sẵn (Priority 1 Baseline):** `V3.1 Rationale New` · `Qwen/Qwen3-1.7B` · `3 epochs` · `K = 1,660` (`SELECTION_SEED = 42`, MILP balanced `max_gap = 0.05`) · `EVIDENCE_LOSS_WEIGHT = 1.0` · `SEED = 42` · Teacher `GPT0611` raw.

> **Google Colab 1-GPU (T4 15GB / L4 / A100):**
> - Tự mount Google Drive vào `/content/drive` (idempotent) và lưu toàn bộ artifact vào `/content/drive/MyDrive/SUDO/colab_runs/v31_new_rat_17b_s42`.
> - Tự tải 2 Kaggle datasets public bằng `kagglehub` (không cần Kaggle API key).
> - `NUM_GPUS = 1`, `QUANT_4BIT = True`, `batch_size = 1 × gradient_accumulation = 8` → **effective batch = 8 pairs** (1,245 updates / 3 epochs, khớp toán học 100% với Kaggle `2×T4: 1 × 4 × 2`).
> - Training chạy trong worker subprocess độc lập; khi train xong, subprocess giải phóng 100% VRAM GPU trước khi nạp `Qwen3-1.7B` FP16 thuần + merge LoRA bằng Pure-PyTorch `safetensors` (không gọi `PeftModel.from_pretrained`, không lỗi `torchao`) để chạy Test + Swap-Consistency audit an toàn trong giới hạn 15GB VRAM của T4.

---

### Yêu cầu trước khi bấm **Runtime → Run all** trên Google Colab
- **Runtime type:** `GPU` (`T4`, `L4`, hoặc `A100`)
- **Google Drive:** Cho phép quyền mount `/content/drive` khi Colab hỏi lần đầu.
- **Thư viện:** Cell 6 tự kiểm tra và cài đúng stack `transformers==4.56.2`, `accelerate==1.10.1`, `peft`, `bitsandbytes`, `datasets`, `scipy`, `kagglehub` mà không đụng tới PyTorch/CUDA có sẵn trên Colab (`INSTALL_DEPS = True`).
- **Đổi seed về sau:** Chỉ cần đổi `SEED` (ví dụ `123` hoặc `2026`) và `OUTPUT_DIR` ở Cell 2; luôn giữ `SELECTION_SEED = 42`.
"""


SETTINGS_CODE = '''# V3.1 Rationale New (Colab 1-GPU, Priority 1) — Qwen3-1.7B + Teacher GPT0611 raw; K=1660, w=1.0, 3 epochs, seed=42.
STUDENT_VERSION = "3.1-new"
LABEL_FORMAT = ["semantic"]
STUDENT_MODEL = "Qwen/Qwen3-1.7B"  # @param ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B"]
MODEL_REVISION = "main"              # Auto-resolve sang exact 40-char Hub SHA nếu dùng HuggingFace Hub.
RESOLVED_MODEL_REVISION = MODEL_REVISION
NUM_GPUS = 1                         # Google Colab 1 GPU (T4 15GB / L4 / A100)
QUANT_4BIT = True                    # 4-bit NF4 lúc train; Test tự merge FP16 khi MERGE_FP16_FOR_TEST=True

GOLD_DATASET = "nhphuoc/data-training"
TEACHER_DATASET = "nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126"
TEACHER_FILENAME = "teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl"
DATASET_PATH = None                  # None: tự tải từ Kaggle via kagglehub (public, không cần auth)
TEACHER_FULL_PATH = None             # None: tự tải từ Kaggle via kagglehub (public, không cần auth)
OUTPUT_DIR = "/content/drive/MyDrive/SUDO/colab_runs/v31_new_rat_17b_s42"

TEACHER_CONDITION = "gold"
TEACHER_SUPERVISION = "evidence"
TEACHER_DATA_VERSION = 4             # Schema của file GPT; độc lập với Student version
HIGH_PRIORITY_MAX_EVIDENCE_WORDS = 12
MAX_EVIDENCE_WORDS = 14
TEACHER_PRIORITY_POLICY = "balanced_high_preference_v1"
LOW_PRIORITY_VALIDATION_POLICY = "token_grounded_noncontiguous_balanced_v1"

# Giữ đủ 3,320 Gold pairs; 1,660 pairs (50%) có thêm evidence task (chọn động bằng MILP).
EVIDENCE_PAIRS = 1660
EVIDENCE_BALANCE = {"max_gap": 0.05, "allow_smaller_quota": False}
EVIDENCE_LOSS_WEIGHT = 1.0

TRAIN = {
    "epochs": {"rationale": 3},      # 1.7B: 3 epochs (đổi 5 nếu chạy Qwen3-0.6B).
    "learning_rate": 2e-4,
    "batch_size": 1,
    "gradient_accumulation": 8,      # Effective batch = 1 × 8 × 1 GPU = 8 pairs (khớp Kaggle 2xT4 1×4×2 = 1,245 updates)
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "weight_decay": 0.01,
    "max_input_tokens": 2048,
    "max_train_tokens": 2560,        # Input + target + EOS; không tự truncate
    "max_review_chars": None,
    "gradient_checkpointing": True,
    "logging_steps": 20,
}
# Suy luận nhanh theo batch sắp xếp độ dài; loss_samples=0 bỏ lượt gold_label_ce thừa (~60-80s/lượt).
EVAL = {"batch_size": 2, "max_new_tokens": 32, "loss_samples": 0, "print_samples": 2}
MERGE_FP16_FOR_TEST = True           # Merge LoRA về FP16 chuẩn bằng Pure-PyTorch safetensors lúc Test.
MEASURE_SWAP_CONSISTENCY = True      # Đo tỷ lệ tự mâu thuẫn R1<->R2 của V3.1 trên Test (không đổi dự đoán gốc).
RUN_TEST = True                      # True: chạy Test + Swap-Consistency sau khi train xong.
PREPARE_ONLY = False                 # True: chỉ chuẩn bị dữ liệu & MILP selection, bỏ qua train/test.
DATA_LIMITS = {"train": None, "val": None, "test": None}
SEED = 42                            # Priority 1 baseline seed=42 (giữ SELECTION_SEED = 42).
SELECTION_SEED = 42
INSTALL_DEPS = True

import os
from pathlib import Path as _ColabPath

# Trước CUDA/model load; worker mới kế thừa seed hash & allocator config từ lúc khởi động.
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
ACTIVE_LABEL_FORMAT = os.environ.get("SUDO_LABEL_FORMAT", LABEL_FORMAT[0])

# === Google Colab: Mount Drive & auto-download public Kaggle datasets (idempotent in workers) ===
if not _ColabPath("/content/drive/MyDrive").is_dir():
    try:
        from google.colab import drive as _colab_drive
        _colab_drive.mount("/content/drive", force_remount=False)
    except ImportError as _exc:
        raise RuntimeError("Run on Google Colab with Google Drive mounted at /content/drive.") from _exc
_ColabPath(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

# Worker subprocess kế thừa đường dẫn đã tải từ main process qua env vars để không tải lại.
if DATASET_PATH is None:
    _env_ds = os.environ.get("SUDO_DATASET_PATH", "").strip()
    if _env_ds and _ColabPath(_env_ds).exists():
        DATASET_PATH = _env_ds
if TEACHER_FULL_PATH is None:
    _env_tf = os.environ.get("SUDO_TEACHER_FULL_PATH", "").strip()
    if _env_tf and _ColabPath(_env_tf).is_file():
        TEACHER_FULL_PATH = _env_tf

if DATASET_PATH is None or TEACHER_FULL_PATH is None:
    try:
        import kagglehub as _kagglehub
    except ImportError:
        import subprocess as _sp, sys as _sys
        _sp.check_call([_sys.executable, "-m", "pip", "install", "-q", "kagglehub>=0.3,<1"])
        import kagglehub as _kagglehub
    if DATASET_PATH is None:
        _groot = _ColabPath(_kagglehub.dataset_download(GOLD_DATASET))
        _train_csvs = sorted(_groot.rglob("beer-com-reviews_train.csv"))
        DATASET_PATH = str(_train_csvs[0].parent) if len(_train_csvs) == 1 else str(_groot)
    if TEACHER_FULL_PATH is None:
        _troot = _ColabPath(_kagglehub.dataset_download(TEACHER_DATASET))
        _matches = sorted(_troot.rglob(TEACHER_FILENAME))
        assert len(_matches) == 1, f"Expected 1 {TEACHER_FILENAME} in {TEACHER_DATASET}, got {_matches}"
        TEACHER_FULL_PATH = str(_matches[0])

os.environ["SUDO_DATASET_PATH"] = str(DATASET_PATH)
os.environ["SUDO_TEACHER_FULL_PATH"] = str(TEACHER_FULL_PATH)

# Lưu source các cell để notebook tạo worker subprocess độc lập.
WORKER_CELLS = {}
def remember_worker_cell(name):
    source = get_ipython().history_manager.input_hist_raw[-1]
    markers = (f"remember_worker_cell('{name}')", f'remember_worker_cell("{name}")')
    marker = next((item for item in markers if source.rstrip().endswith(item)), None)
    assert marker is not None, f"Không đọc được cell {name}; chạy lại notebook từ đầu."
    WORKER_CELLS[name] = source[:source.rfind(marker)]
remember_worker_cell('settings')
'''


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Expected 1 occurrence of [{label}], found {count}")
    return text.replace(old, new, 1)


def _to_lines(text: str) -> list[str]:
    if not text:
        return []
    lines = text.splitlines()
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def _patch_cell6(src: str) -> str:
    # Include kagglehub in REQUIRED_PACKAGES without touching Colab's preinstalled PyTorch/CUDA.
    if "('kagglehub'" not in src:
        src = _replace_once(
            src,
            "('scipy', '>=1.15,<2')]",
            "('scipy', '>=1.15,<2'), ('kagglehub', '>=0.3,<1')]",
            "cell6_kagglehub",
        )
    # Expand model whitelist to match Colab suite (0.6B / 1.7B / 4B / 8B).
    src = _replace_once(
        src,
        "assert STUDENT_MODEL in {'Qwen/Qwen3-1.7B','Qwen/Qwen3-0.6B'}",
        "assert STUDENT_MODEL in {'Qwen/Qwen3-0.6B','Qwen/Qwen3-1.7B','Qwen/Qwen3-4B','Qwen/Qwen3-8B'}",
        "cell6_model_whitelist",
    )
    # Colab-friendly runtime error messages.
    src = _replace_once(
        src,
        "assert torch.cuda.is_available(),'Bật GPU trong Kaggle trước.'",
        "assert torch.cuda.is_available(),'Bật GPU (T4/L4/A100) trong Google Colab (Runtime -> Change runtime type) trước.'",
        "cell6_gpu_msg",
    )
    src = _replace_once(
        src,
        "'Bật INSTALL_DEPS=True, bật Internet trên Kaggle và chạy lại từ đầu.'",
        "'Bật INSTALL_DEPS=True và chạy lại từ đầu trên Google Colab.'",
        "cell6_install_msg",
    )
    src = _replace_once(
        src,
        "'Không cài được dependencies training. Kiểm tra lỗi pip và Internet Kaggle.'",
        "'Không cài được dependencies training. Kiểm tra lỗi pip và kết nối mạng Colab.'",
        "cell6_pip_err_msg",
    )
    return src


def _patch_cell12(src: str) -> str:
    # Defensive GPU cache cleanup right before loading unquantized FP16 base model for 1-GPU Test.
    src = _replace_once(
        src,
        "    else:\n"
        "        model,tok=(load_student_merged_fp16(adapter) if merge_fp16 else load_student(adapter,train=False))",
        "    else:\n"
        "        gc.collect(); torch.cuda.empty_cache()\n"
        "        model,tok=(load_student_merged_fp16(adapter) if merge_fp16 else load_student(adapter,train=False))",
        "cell12_eval_pre_cleanup",
    )
    return src


def _patch_cell16(src: str) -> str:
    # Explicitly propagate DATASET_PATH, TEACHER_FULL_PATH, and PYTORCH_CUDA_ALLOC_CONF into worker env.
    src = _replace_once(
        src,
        "    env.update({'CUDA_VISIBLE_DEVICES':','.join(str(gpu) for gpu in range(NUM_GPUS)),\n"
        "                'SUDO_LABEL_FORMAT':ACTIVE_LABEL_FORMAT,\n"
        "                'SUDO_RESOLVED_MODEL_REVISION':str(globals().get('RESOLVED_MODEL_REVISION') or ''),\n"
        "                'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'1','SUDO_REPORTING_WORKER':'1',\n"
        "                'SUDO_RUN_ID':run_id})",
        "    env.update({'CUDA_VISIBLE_DEVICES':','.join(str(gpu) for gpu in range(NUM_GPUS)),\n"
        "                'SUDO_LABEL_FORMAT':ACTIVE_LABEL_FORMAT,\n"
        "                'SUDO_RESOLVED_MODEL_REVISION':str(globals().get('RESOLVED_MODEL_REVISION') or ''),\n"
        "                'SUDO_DATASET_PATH':str(DATASET_PATH),\n"
        "                'SUDO_TEACHER_FULL_PATH':str(TEACHER_FULL_PATH),\n"
        "                'PYTORCH_CUDA_ALLOC_CONF':os.environ.get('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True'),\n"
        "                'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'1','SUDO_REPORTING_WORKER':'1',\n"
        "                'SUDO_RUN_ID':run_id})",
        "cell16_train_env_colab",
    )
    src = _replace_once(
        src,
        "        env.update({'CUDA_VISIBLE_DEVICES':str(gpu),'SUDO_GPU_ID':str(gpu),\n"
        "                    'SUDO_LABEL_FORMAT':ACTIVE_LABEL_FORMAT,\n"
        "                    'SUDO_RESOLVED_MODEL_REVISION':str(globals().get('RESOLVED_MODEL_REVISION') or ''),\n"
        "                    'PYTHONUNBUFFERED':'1','SUDO_REPORTING_WORKER':'1'})",
        "        env.update({'CUDA_VISIBLE_DEVICES':str(gpu),'SUDO_GPU_ID':str(gpu),\n"
        "                    'SUDO_LABEL_FORMAT':ACTIVE_LABEL_FORMAT,\n"
        "                    'SUDO_RESOLVED_MODEL_REVISION':str(globals().get('RESOLVED_MODEL_REVISION') or ''),\n"
        "                    'SUDO_DATASET_PATH':str(DATASET_PATH),\n"
        "                    'SUDO_TEACHER_FULL_PATH':str(TEACHER_FULL_PATH),\n"
        "                    'PYTORCH_CUDA_ALLOC_CONF':os.environ.get('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True'),\n"
        "                    'PYTHONUNBUFFERED':'1','SUDO_REPORTING_WORKER':'1'})",
        "cell16_pred_env_colab",
    )
    # Wire PREPARE_ONLY and RUN_TEST flags cleanly + explicit VRAM cleanup before FP16 Test.
    src = _replace_once(
        src,
        "    adapter = run_training('rationale', examples, validation_task='label')\n"
        "    evaluate_run('rationale', adapter, task='label')",
        "    if globals().get('PREPARE_ONLY', False):\n"
        "        print('PREPARE_ONLY=True: đã xong kiểm tra dữ liệu & chọn MILP; bỏ qua train/test.', flush=True)\n"
        "        return\n"
        "    adapter = run_training('rationale', examples, validation_task='label')\n"
        "    if globals().get('RUN_TEST', True):\n"
        "        gc.collect(); torch.cuda.empty_cache()\n"
        "        evaluate_run('rationale', adapter, task='label')\n"
        "    else:\n"
        "        print('RUN_TEST=False: bỏ qua Test evaluation; best adapter đã lưu tại:', adapter, flush=True)",
        "cell16_prepare_and_run_test",
    )
    return src


def build() -> Path:
    assert SRC_NB.is_file(), f"Source notebook not found: {SRC_NB}"
    nb = copy.deepcopy(json.loads(SRC_NB.read_text(encoding="utf-8")))

    nb["cells"][0]["source"] = _to_lines(INTRO_MD.strip() + "\n")
    nb["cells"][2]["source"] = _to_lines(SETTINGS_CODE.strip() + "\n")
    nb["cells"][6]["source"] = _to_lines(_patch_cell6("".join(nb["cells"][6]["source"])))
    nb["cells"][12]["source"] = _to_lines(_patch_cell12("".join(nb["cells"][12]["source"])))
    nb["cells"][16]["source"] = _to_lines(_patch_cell16("".join(nb["cells"][16]["source"])))

    # Clear outputs & execution counts for a clean repo artifact.
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    # Static syntax verification (ast.parse + compile) on EVERY code cell AND assembled worker script.
    worker_parts = []
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        code = "".join(cell["source"])
        ast.parse(code, filename=f"SUDO_V3_1_New_Colab_s42.ipynb#cell_{idx}")
        compile(code, f"SUDO_V3_1_New_Colab_s42.ipynb#cell_{idx}", "exec")
        if idx in (2, 4, 6, 8, 10, 12):
            marker_pos = code.rfind("remember_worker_cell(")
            assert marker_pos != -1, f"Cell {idx} missing remember_worker_cell"
            worker_parts.append(code[:marker_pos])

    cell16_code = "".join(nb["cells"][16]["source"])
    tree16 = ast.parse(cell16_code)
    worker_entry = None
    for node in tree16.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "STUDENT_WORKER_ENTRY":
                    worker_entry = ast.literal_eval(node.value)
    assert worker_entry is not None, "STUDENT_WORKER_ENTRY not found in Cell 16"
    full_worker = "\n\n".join(worker_parts) + worker_entry
    ast.parse(full_worker, filename="sudo_student_worker_v31_new_colab.py")
    compile(full_worker, "sudo_student_worker_v31_new_colab.py", "exec")

    nb.setdefault("metadata", {})["sudo_notebook_version"] = "3.1-new-colab-s42"
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    code_cells = sum(1 for c in nb["cells"] if c["cell_type"] == "code")
    print(
        f"Built {OUT_NB} ({OUT_NB.stat().st_size:,} bytes) — "
        f"{len(nb['cells'])} total cells ({code_cells} code cells) + worker script parsed & compiled cleanly."
    )
    return OUT_NB


if __name__ == "__main__":
    build()
