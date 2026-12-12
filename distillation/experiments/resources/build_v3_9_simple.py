"""Build V3.9 Simple (No K5 Gating, No Soup) notebooks for Kaggle 2xT4 and Colab 1-GPU.

Leaves all existing V3.9 notebooks untouched. Embeds the updated
`student_label_first_clean.py` with ENABLE_K5_GATING=False and ENABLE_SOUP=False
and the best Anti-Dilution defaults (LDW=3.0, EW=0.5, FTW=0.05, m=0.15, pw=0.90).
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path
import re

from build_colab_suite import convert_notebook

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent / "training" / "student_v3"
PARENT = TRAINING / "SUDO_Student_LabelFirst_V3_8_SwapSoup.ipynb"
OUT_KAGGLE = TRAINING / "SUDO_Student_LabelFirst_V3_9_Simple_Kaggle.ipynb"
OUT_COLAB_REL = "student_v3/SUDO_Student_LabelFirst_V3_9_Simple_Colab.ipynb"
OUT_KAGGLE_REL = "student_v3/SUDO_Student_LabelFirst_V3_9_Simple_Kaggle.ipynb"


def strip_capture(source: str) -> str:
    return re.sub(r"\nremember_worker_cell\(['\"][^'\"]+['\"]\)\s*$", "", source).rstrip() + "\n"


def definitions(path: Path, names: list[str]) -> str:
    source = path.read_text(encoding="utf-8")
    nodes = {n.name: n for n in ast.parse(source).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    return "\n\n".join(ast.get_source_segment(source, nodes[name]) for name in names) + "\n"


SETTINGS_KAGGLE = '''# V3.9 Simple (Anti-Dilution + Sym-TTA, NO K5 Gating, NO Soup) — Kaggle 2xT4.
STUDENT_VERSION = "3.9"
STUDENT_MODEL = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "main"  # Auto-resolve sang exact 40-char Hub SHA cho mọi model (0.6B/1.7B/4B/8B).
RESOLVED_MODEL_REVISION = MODEL_REVISION
LABEL_FORMAT = ["semantic"]
NUM_GPUS = 2
QUANT_4BIT = True
DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"
TEACHER_FULL_PATH = "/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl"
OUTPUT_DIR = "/kaggle/working/student_v3_9_simple_antidilution_gpt0611"

ENABLE_K5_GATING = False              # Tắt Tri-State K5 Gating (dùng trực tiếp raw Teacher evidence).
ENABLE_SOUP = False                   # Tắt LoRA Soup 1/3 (đánh giá từng epoch nguyên 1..E trên Val, chọn best).

TEACHER_CONDITION = "gold"
TEACHER_SUPERVISION = "evidence"
TEACHER_DATA_VERSION = 4
HIGH_PRIORITY_MAX_EVIDENCE_WORDS = 12
MAX_EVIDENCE_WORDS = 14
TEACHER_PRIORITY_POLICY = "balanced_high_preference_v1"
LOW_PRIORITY_VALIDATION_POLICY = "token_grounded_noncontiguous_balanced_v1"
EVIDENCE_PAIRS = 1660                 # Frozen 1,660 High IDs (fixed pair budget = 3,320 pairs/epoch).
EVIDENCE_BALANCE = {"max_gap": 0.05, "allow_smaller_quota": False}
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
LABEL_SMOOTHING = 0.0
LOCALIZATION = {"lambda_loc": 0.0}

TRAIN = {
    "epochs": {"rationale": 3},       # Đổi 5 nếu chạy Qwen3-0.6B.
    "learning_rate": 2e-4,
    "warmup_ratio": 0.03,
    "batch_size": 1, "gradient_accumulation": 4,  # 8 original pairs/update trên 2 GPU.
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "weight_decay": 0.01,
    "max_input_tokens": 2048, "max_train_tokens": 2560,
    "max_review_chars": None,
    "gradient_checkpointing": True,
    "logging_steps": 20,
}
EVAL = {"batch_size": 1, "max_new_tokens": 40, "loss_samples": 128, "print_samples": 2}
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
'''


def build_kaggle() -> None:
    parent = json.loads(PARENT.read_text(encoding="utf-8"))
    sources = {
        role: strip_capture("".join(parent["cells"][index]["source"]))
        for role, index in [("prompts", 4), ("setup", 6), ("data", 8), ("metrics", 10), ("baseline_helpers", 12)]
    }
    sources["prompts"] += (
        "\n# Active V3.9 system prompt (same in train and inference).\n"
        + definitions(HERE / "student_label_first_clean.py", ["clean_system"])
        + "LABEL_SYSTEM = LABEL_FIRST_SYSTEM = RATIONALE_SYSTEM = clean_system(globals())\n"
    )
    sources["setup"] = sources["setup"].replace(
        "if 'LOCAL_RANK' not in os.environ and 'SUDO_GPU_ID' not in os.environ:",
        "if False:  # V3.9 worker owns provenance after checking prior state.",
    )
    sources["setup"] = sources["setup"].replace(
        "assert torch.cuda.is_available(),'Bật GPU trong Kaggle trước.'",
        "assert PREPARE_ONLY or torch.cuda.is_available(),'Bật GPU trong Kaggle trước.'",
    )

    span_path = HERE / "evidence_source_spans.py"
    span_source = span_path.read_text(encoding="utf-8")
    tree = ast.parse(span_source)
    lines = span_source.splitlines(keepends=True)
    for node in reversed(tree.body):
        if (
            (isinstance(node, ast.FunctionDef) and node.name == "infer_gold_k5_review_mentions")
            or (
                isinstance(node, ast.If)
                and isinstance(node.test, ast.Compare)
                and isinstance(node.test.left, ast.Name)
                and node.test.left.id == "__name__"
            )
        ):
            del lines[node.lineno - 1 : node.end_lineno]
    sources["source_spans"] = "".join(lines)
    sources["clean_runtime"] = (
        definitions(HERE / "rationale_localization.py", ["pair_windows", "compute_error_audit"])
        + "\n"
        + (HERE / "student_label_first_clean.py").read_text(encoding="utf-8")
    )
    sources = {"settings": strip_capture(SETTINGS_KAGGLE), **sources}
    hashes = {k: hashlib.sha256(s.encode()).hexdigest() for k, s in sources.items()}
    parent_sha = hashlib.sha256(PARENT.read_bytes()).hexdigest()

    notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": copy.deepcopy(parent["metadata"]), "cells": []}
    notebook["metadata"].update(
        sudo_notebook_version="3.9-simple",
        sudo_experiment={
            "version": "3.9",
            "variant": "simple_no_k5_no_soup",
            "parent": PARENT.name,
            "parent_sha256": parent_sha,
            "purpose": "V3.9 Anti-Dilution Label-First + Lockstep Sym-TTA (NO K5 Gating, NO LoRA Soup)",
            "internal_codes": {" A": "R1", " B": "R2", " C": "SAME", " D": "MISSING"},
            "selected_high_pairs": 1660,
            "enable_k5_gating": False,
            "enable_soup": False,
            "shared_source_hashes": hashes,
            "full_training_verified": False,
        },
    )

    def md(text: str) -> None:
        notebook["cells"].append(
            {"cell_type": "markdown", "id": f"v39s-md-{len(notebook['cells'])}", "metadata": {}, "source": text.splitlines(keepends=True)}
        )

    def code(text: str, role: str) -> None:
        compile(text, f"V3.9-Simple:{role}", "exec")
        notebook["cells"].append(
            {
                "cell_type": "code",
                "execution_count": None,
                "outputs": [],
                "id": "v39s-" + role,
                "metadata": {"sudo_role": role},
                "source": text.splitlines(keepends=True),
            }
        )

    md(
        """# SUDO Label-First V3.9 Simple (Anti-Dilution + Sym-TTA, No K5, No Soup)

Bản V3.9 tinh gọn theo cấu hình chốt chạy:
- **Anti-Dilution Loss:** `LDW = 3.0`, `FTW = 0.05`, `EW = 0.50` trên cố định `3,320` cặp/epoch (`1,660` cặp có Teacher evidence).
- **4-Logit Decision Loss + 1-Token Code:** `' A'=R1, ' B'=R2, ' C'=SAME, ' D'=MISSING` (`Presence BCE pw=0.90 + Ordinal Soft CE + SAME Margin m=0.15`).
- **Lockstep Sym-TTA:** suy luận đối xứng 2 chiều `(r1, r2)` và `(r2, r1)`, dừng sau đúng 4 token nhãn.
- **Đã bỏ Tri-State K5 Gating (`ENABLE_K5_GATING = False`) và bỏ LoRA Soup 1/3 (`ENABLE_SOUP = False`)**: dùng trực tiếp raw GPT0611 Teacher, lưu & đánh giá từng epoch nguyên `1..E` trên Validation ở FP16 rồi chọn best checkpoint chạy Test.
"""
    )
    for role, source in sources.items():
        md("## " + role.replace("_", " "))
        code(source + f"\nremember_worker_cell('{role}')\n", role)
    md("## Preflight → Training → Per-Epoch FP16 Validation → Best Test (Sym-TTA)")
    code("CLEAN_JOB = launch_clean_label_first(globals())\n", "driver")

    OUT_KAGGLE.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Built Kaggle notebook: {OUT_KAGGLE}")


def build_colab() -> None:
    raw_ds = "nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126"
    raw_file = "teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl"
    colab_note = (
        "> **Google Colab (1 GPU — T4 / L4 / A100):** Tự mount Google Drive vào `/content/drive/MyDrive/SUDO/colab_runs/`, "
        "tự tải dataset `nhphuoc/data-training` & Teacher raw GPT0611 qua `kagglehub` "
        "(đặt `KAGGLE_USERNAME`/`KAGGLE_KEY` trong Colab Secrets hoặc upload `kaggle.json`). "
        "Hỗ trợ `Qwen3-0.6B / 1.7B / 4B / 8B`, đổi `batch_size` / `SEED` tự do.\n"
    )
    convert_notebook(
        OUT_KAGGLE_REL,
        OUT_COLAB_REL,
        colab_note,
        [
            (
                "# V3.9 Simple (Anti-Dilution + Sym-TTA, NO K5 Gating, NO Soup) — Kaggle 2xT4.",
                "# V3.9 Simple (Colab 1-GPU — Anti-Dilution + Sym-TTA, NO K5 Gating, NO Soup): Qwen3-1.7B mặc định, hỗ trợ 0.6B/1.7B/4B/8B.",
            ),
            (
                'STUDENT_MODEL = "Qwen/Qwen3-1.7B"',
                'STUDENT_MODEL = "Qwen/Qwen3-1.7B"  # @param ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B"]',
            ),
            (
                "NUM_GPUS = 2",
                "NUM_GPUS = 1                         # Google Colab 1 GPU (T4 / L4 / A100)",
            ),
            (
                'DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"',
                "DATASET_PATH = None                  # None: tự tải từ Kaggle via kagglehub",
            ),
            (
                'TEACHER_FULL_PATH = "/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl"',
                "TEACHER_FULL_PATH = None             # None: tự tải từ Kaggle via kagglehub",
            ),
            (
                'OUTPUT_DIR = "/kaggle/working/student_v3_9_simple_antidilution_gpt0611"',
                'OUTPUT_DIR = "/content/drive/MyDrive/SUDO/colab_runs/v3_9_simple_" + STUDENT_MODEL.rsplit("/", 1)[-1].lower() + "_3ep"',
            ),
            (
                '"batch_size": 1, "gradient_accumulation": 4,  # 8 original pairs/update trên 2 GPU.',
                '"batch_size": 1, "gradient_accumulation": 8,  # 8 original pairs/update trên 1 GPU (có thể đổi batch_size tùy ý).',
            ),
        ],
        "nhphuoc/data-training",
        raw_ds,
        raw_file,
    )


if __name__ == "__main__":
    build_kaggle()
    build_colab()
