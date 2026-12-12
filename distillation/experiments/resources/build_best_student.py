"""Build current V3.9 Best Student templates (semantic labels, no train swap).

Historical wave notebooks and V3.1/checkpoint-only baselines are not rewritten.
Obsolete outer ablation aliases and completed test-only notebooks are not emitted;
historical per-run notebooks remain under wave folders.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent / "training"
PARENT = TRAINING / "student_v3" / "SUDO_Student_LabelFirst_V3_8_SwapSoup.ipynb"
BEST_DIR = TRAINING / "best_student"
BEST_DIR.mkdir(parents=True, exist_ok=True)


def strip_capture(source: str) -> str:
    return re.sub(r"\nremember_worker_cell\(['\"][^'\"]+['\"]\)\s*$", "", source).rstrip() + "\n"


def definitions(path: Path, names: list[str]) -> str:
    source = path.read_text(encoding="utf-8")
    nodes = {n.name: n for n in ast.parse(source).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    return "\n\n".join(ast.get_source_segment(source, nodes[name]) for name in names) + "\n"


def make_settings_kaggle(
    *,
    header_comment: str,
    output_slug: str,
    enable_sym_tta: bool = True,
    enable_train_swap: bool = False,
    label_encoding: str = "1token_semantic",
    decision_loss_mode: str = "4logit",
    same_margin_weight: float = 0.0,
    active_targets: list[list[float]] | None = None,
    alt_set_comment: str = "",
    post_decision_comment: str = "",
) -> str:
    targets = active_targets or [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    return f'''{header_comment}
STUDENT_VERSION = "3.9"
STUDENT_MODEL = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"  # Qwen3-1.7B; đổi model phải chọn revision tương ứng.
RESOLVED_MODEL_REVISION = MODEL_REVISION
LABEL_FORMAT = ["semantic"]
NUM_GPUS = 2
QUANT_4BIT = True
DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"
TEACHER_FULL_PATH = "/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl"
OUTPUT_DIR = "/kaggle/working/{output_slug}"

# === V3.9 Best Student & Ablation Switches (cố định mọi tham số khác để so sánh công bằng) ===
ENABLE_K5_GATING = False              # Bỏ K5 Gating (dùng raw GPT0611 Teacher).
ENABLE_SOUP = False                   # Bỏ LoRA Soup 1/3 (chọn 1 best epoch trên Val).
ENABLE_SYM_TTA = {enable_sym_tta}
ENABLE_TRAIN_SWAP = {enable_train_swap}
LABEL_ENCODING = "{label_encoding}"  # Target: ' First'/' Second'/' Same'/' Missing' (có leading space).
DECISION_LOSS_MODE = "{decision_loss_mode}"       # "4logit" (Presence BCE + Hard 3-class CE), "4logit_flat" (flat 4-class CE), hoặc "vocab_ce" (CE 151k từ vựng)
{alt_set_comment}
TEACHER_CONDITION = "gold"
TEACHER_SUPERVISION = "evidence"
TEACHER_DATA_VERSION = 4
HIGH_PRIORITY_MAX_EVIDENCE_WORDS = 12
MAX_EVIDENCE_WORDS = 14
TEACHER_PRIORITY_POLICY = "balanced_high_preference_v1"
LOW_PRIORITY_VALIDATION_POLICY = "token_grounded_noncontiguous_balanced_v1"
EVIDENCE_SELECTION_MODE = "dynamic"   # Tự chọn động High-priority cân bằng 4 aspect từ Teacher (không hardcode ID).
SELECTION_SEED = 42                   # Seed riêng cho bộ chọn cân bằng MILP (tách khỏi SEED huấn luyện).
EVIDENCE_PAIRS = 1660                 # Số cặp kèm Teacher Evidence (đổi 0 cho Gold-only, hoặc bất kỳ K hợp lệ).
EVIDENCE_BALANCE = {{"max_gap": 0.05, "allow_smaller_quota": False}}
EVIDENCE_LOSS_WEIGHT = 0.5
ASPECT_AUX_WEIGHTS = {{"appearance": 1.0, "aroma": 1.0, "palate": 0.40, "taste": 0.75}}
LABEL_DECISION_WEIGHT = 3.0
FORMAT_TOKEN_WEIGHT = 0.05
DECISION_LOSS = {{
    "presence_pos_weight": 0.90,
    "presence_weight": 0.5,
    "active_targets": {targets!r},
    "same_margin_weight": {same_margin_weight},
    "same_tau": 1.0,
}}
{post_decision_comment}LABEL_SMOOTHING = 0.0
LOCALIZATION = {{"lambda_loc": 0.0}}

TRAIN = {{
    "epochs": {{"rationale": 3}},       # 1.7B: 3 epochs (đổi 5 nếu chạy Qwen3-0.6B).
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
}}
EVAL = {{"batch_size": 1, "max_new_tokens": 40, "loss_samples": 128, "print_samples": 2}}
DATA_LIMITS = {{"train": None, "val": None, "test": None}}
RUN_TEST = True
PREPARE_ONLY = False
SEED = 42
INSTALL_DEPS = True

import os
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
ACTIVE_LABEL_FORMAT = "semantic"
WORKER_CELLS = {{}}
def remember_worker_cell(name):
    source = get_ipython().history_manager.input_hist_raw[-1]
    markers = (f"remember_worker_cell('{{name}}')", f'remember_worker_cell("{{name}}")')
    marker = next((m for m in markers if source.rstrip().endswith(m)), None)
    assert marker is not None, f"Không đọc được cell {{name}}; Run All từ đầu."
    WORKER_CELLS[name] = source[:source.rfind(marker)]

from pathlib import Path as _Path
_root = _Path('/kaggle/input')
if _root.is_dir():
    if not _Path(DATASET_PATH).exists():
        _matches = sorted(p for p in _root.rglob(_Path(DATASET_PATH).name) if p.is_dir())
        if len(_matches) != 1:
            _matches = sorted({{p.parent for p in _root.rglob('beer-com-reviews_train.csv')}})
        if len(_matches) != 1:
            _matches = sorted({{p.parent for p in _root.rglob('dataset_dict.json')}})
        if len(_matches) == 1:
            DATASET_PATH = str(_matches[0])
    if not _Path(TEACHER_FULL_PATH).is_file():
        _matches = sorted(_root.rglob(_Path(TEACHER_FULL_PATH).name))
        if len(_matches) == 1:
            TEACHER_FULL_PATH = str(_matches[0])
remember_worker_cell('settings')
'''


def shared_sources() -> tuple[dict, dict[str, str], str]:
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
    # Strip hardcoded REFERENCE_SELECTION (1,660 frozen IDs & Teacher SHA) from baseline_helpers;
    # best_student notebooks select High-priority balanced evidence dynamically at runtime.
    bh_src = sources["baseline_helpers"]
    bh_tree = ast.parse(bh_src)
    bh_lines = bh_src.splitlines(keepends=True)
    for node in reversed(bh_tree.body):
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "REFERENCE_SELECTION" for t in node.targets)
        ):
            del bh_lines[node.lineno - 1 : node.end_lineno]
    sources["baseline_helpers"] = "".join(bh_lines)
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
    return parent, sources, hashlib.sha256(PARENT.read_bytes()).hexdigest()


KAGGLE_SETUP_NOTE = """
> ### Chuẩn bị trên Kaggle trước khi bấm Run All
> - **GPU:** `GPU T4 ×2` (`NUM_GPUS = 2`) · **Internet:** `ON`
> - **Attach đủ 2 Kaggle Datasets (+ Add Input):**
>   1. `nhphuoc/data-training` *(dữ liệu Train / Val / Test: `3,320 / 420 / 410` cặp)*
>   2. `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126` *(Teacher **raw GPT0611** `teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl` — **không** attach bản `-k5gated`)*
> - Settings đã điền sẵn; sửa trực tiếp assignment nếu cần seed khác. Dùng OUTPUT_DIR mới khi đổi cấu hình; không tái sử dụng cache cũ.
"""


def emit_kaggle(
    *,
    stem: str,
    title_md: str,
    variant: str,
    settings_kaggle: str,
    parent: dict,
    base_sources: dict[str, str],
    parent_sha: str,
) -> None:
    sources = {"settings": strip_capture(settings_kaggle), **base_sources}
    hashes = {k: hashlib.sha256((s + "\n").encode()).hexdigest() for k, s in sources.items()}
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": copy.deepcopy(parent["metadata"]), "cells": []}
    nb["metadata"].update(
        sudo_notebook_version="3.9-best-student-kaggle",
        sudo_experiment={
            "version": "3.9",
            "variant": variant,
            "platform": "kaggle_2xT4",
            "parent": PARENT.name,
            "parent_sha256": parent_sha,
            "shared_source_hashes": hashes,
            "full_training_verified": False,
        },
    )

    def md(text: str) -> None:
        nb["cells"].append(
            {"cell_type": "markdown", "id": f"{variant}-md-{len(nb['cells'])}", "metadata": {}, "source": text.splitlines(keepends=True)}
        )

    def code(text: str, role: str) -> None:
        compile(text, f"{variant}:{role}", "exec")
        nb["cells"].append(
            {"cell_type": "code", "execution_count": None, "outputs": [], "id": f"{variant}-{role}",
             "metadata": {"sudo_role": role}, "source": text.splitlines(keepends=True)}
        )

    md(title_md.rstrip() + "\n" + KAGGLE_SETUP_NOTE)
    for role, src in sources.items():
        md("## " + role.replace("_", " "))
        code(src + f"\nremember_worker_cell('{role}')\n", role)
    md("## Preflight → DDP Training (2×T4) → Per-Epoch Validation → Best Test")
    code("CLEAN_JOB = launch_clean_label_first(globals())\n", "driver")

    kaggle_path = BEST_DIR / f"{stem}_Kaggle.ipynb"
    kaggle_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Built Kaggle: {kaggle_path.name}")


README_MD = """# Best Student — cấu hình hiện tại (12/12/2026)

Các mẫu V3.9 ngay thư mục này đã cập nhật recipe mới. Các file trong `wave*/`
giữ nguyên cấu hình từng run lịch sử; sáu run đang chuẩn bị ở
[wave9_6_ablation_runs](wave9_6_ablation_runs/README.md).

## Cấu hình chung

- Qwen3-1.7B, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
- Target dùng ` First / Second / Same / Missing` (có leading space),
  ứng với `R1 / R2 / SAME / MISSING` trong kết quả chấm.
- `pw=0.9`, `p_w=0.5`; Presence BCE + Hard 3-class CE.
- TrainSwap OFF; K5, Soup, Ordinal Soft, SAME Margin, localization, label smoothing OFF.
- Main: Sym-TTA ON, K1660, EW0.5, LDW3, standalone format CE weight0.05,
  3 epochs, LR2e-4, effective batch8. EW1 chỉ là run thử Wave9 Run39.
- Không tự bỏ format CE khỏi Main. Wave9 Run35–37 ablate riêng term này;
  prompt/target và evidence-line CE vẫn giữ cấu trúc.

## Notebook ngoài thư mục wave

| Notebook | Vai trò hiện tại |
|---|---|
| [Full Kaggle](SUDO_V3_9_BestStudent_Full_Kaggle.ipynb) | Main, seed42, Sym-TTA ON |
| [GoldOnly Colab](SUDO_V3_9_Sem1Tok_GoldOnly_Colab_s2026.ipynb) | GoldOnly seed2026, K0/EW0, 1 GPU × accum8, recipe NoSwap mới |

Các mẫu Abl1/Abl2/Abl3 ngoài đã được bỏ vì không còn trong kế hoạch hiện tại;
Abl2 trùng Main, còn Abl3 không còn là ablation encoding sau khi chốt semantic labels.
Hai notebook TestOnly đã hoàn tất được bỏ khỏi source hoạt động; link Drive và
kết quả lịch sử vẫn ở `distillation/docs/DRIVE_COLAB_INDEX.md`.
Các file `SUDO_V3_1_New_Kaggle.ipynb` và `SUDO_V3_1_New_Colab_s42.ipynb`
là baseline V3.1 riêng để tái lập, không dùng train recipe Main mới.

## Target và dữ liệu

Khối nhãn luôn theo thứ tự `appearance → aroma → palate → taste`, ví dụ:

```text
appearance= First aroma= Second palate= Same taste= Missing
```

Với Main, chỉ K1660 train pairs được thêm evidence Teacher grounded sau khối nhãn;
GoldOnly không có evidence target. Giá trị từng nhãn/evidence phụ thuộc dữ liệu.
Train và inference dùng chung semantic prompt. Decoder chấm bốn token nhãn với
aspect prefix cố định; F1/Exact không đo khả năng tự sinh format tự do.

Kaggle: GPU T4×2 + Internet, attach `nhphuoc/data-training` và
`nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126` bản raw rồi Run All.
Colab: mount Drive, tự tải cùng hai datasets. Mỗi mẫu dùng OUTPUT_DIR mới có
`noswap_pw09_p05` để tránh cache/checkpoint của recipe cũ.

Builder: `../../resources/build_best_student.py`. Đã đọc/kiểm tra tĩnh cell code,
worker capture và hash; chưa chạy tests, GPU hoặc training.
"""


def update_colab_goldonly() -> None:
    """Refresh existing Colab bootstrap without changing its platform logic."""
    path = BEST_DIR / "SUDO_V3_9_Sem1Tok_GoldOnly_Colab_s2026.ipynb"
    nb = json.loads(path.read_text(encoding="utf-8"))
    from pprint import pformat
    changes = {
        "MODEL_REVISION": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "LABEL_ENCODING": "1token_semantic", "ENABLE_TRAIN_SWAP": False,
        "ENABLE_SYM_TTA": True, "EVIDENCE_PAIRS": 0, "EVIDENCE_LOSS_WEIGHT": 0.0,
        "SEED": 2026, "SELECTION_SEED": 42, "DECISION_LOSS_MODE": "4logit",
        "LABEL_DECISION_WEIGHT": 3.0, "FORMAT_TOKEN_WEIGHT": 0.05,
        "OUTPUT_DIR": "/content/drive/MyDrive/SUDO/colab_runs/v39_goldonly_noswap_pw09_p05_s2026",
        "DECISION_LOSS": {"presence_pos_weight": 0.9, "presence_weight": 0.5,
                          "active_targets": [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
                          "same_margin_weight": 0.0, "same_tau": 1.0},
    }
    settings = "".join(nb["cells"][2]["source"])
    lines = settings.splitlines(keepends=True)
    seen, edits = set(), []
    for node in ast.parse(settings).body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)):
            continue
        name = node.targets[0].id
        if name in changes:
            text = "" if name in seen else f"{name} = {pformat(changes[name], sort_dicts=False)}\n"
            edits.append((node.lineno, node.end_lineno, text))
            seen.add(name)
    if seen != set(changes):
        raise ValueError("Missing Colab settings")
    for start, end, text in reversed(edits):
        lines[start - 1:end] = text.splitlines(keepends=True)
    settings = "".join(lines).replace(
        "# === Run 16 Settings Override (đã điền sẵn — không cần sửa) ===",
        "# === GoldOnly seed2026 — recipe hiện tại ===")
    settings = settings.replace("# === GoldOnly seed2026 — recipe hiện tại ===\n", "")
    settings = settings.replace("# 8 original pairs/update trên 2 GPU.",
                                "# 8 original pairs/update trên 1 GPU.")
    settings = settings.replace("# V3.9 Wave 4 — Sem1Tok Gold-Only (K=0, EW=0.0, seed=2026) — Google Colab 1-GPU.",
                                "# V3.9 GoldOnly NoSwap, pw=0.9, p_w=0.5, seed2026 — Colab 1 GPU.")
    settings = re.sub(r'LABEL_ENCODING = [^\n]+',
                      'LABEL_ENCODING = "1token_semantic"  # First / Second / Same / Missing', settings, count=1)
    nb["cells"][2]["source"] = settings.splitlines(keepends=True)
    nb["cells"][0]["source"] = (
        "# SUDO V3.9 GoldOnly — NoSwap, pw0.9/p_w0.5, seed2026 — Colab\n\n"
        "Target semantic 1-token ` First / Second / Same / Missing`; K0/EW0, "
        "TrainSwap OFF, Sym-TTA ON, format0.05, LR2e-4, 3 epochs. "
        "Đây là recipe mới, không phải kết quả GoldOnly lịch sử Swap ON.\n\n"
        "Chọn T4/L4, Run All; tự mount Drive và tải hai datasets raw. "
        "Output mới `v39_goldonly_noswap_pw09_p05_s2026`; không reuse cache cũ.\n"
    ).splitlines(keepends=True)
    hashes = {}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        code = "".join(cell["source"])
        compile(code, str(path), "exec")
        cell["outputs"], cell["execution_count"] = [], None
        role = cell.get("metadata", {}).get("sudo_role")
        if role and role != "driver":
            tree = ast.parse(code)
            hashes[role] = hashlib.sha256("".join(code.splitlines(keepends=True)[:tree.body[-1].lineno - 1]).encode()).hexdigest()
    nb["metadata"]["sudo_notebook_version"] = "3.9-current-goldonly-colab"
    nb["metadata"]["sudo_experiment"] = {
        "version": "3.9", "variant": "goldonly-noswap-pw09-p05-s2026",
        "platform": "colab_1gpu", "train_swap": False,
        "shared_source_hashes": hashes, "full_training_verified": False,
    }
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Updated Colab: {path.name}")


def build() -> None:
    parent, base_sources, parent_sha = shared_sources()
    common = (
        "Target semantic 1-token ` First / Second / Same / Missing`; pw0.9/p_w0.5. "
        "TrainSwap OFF; K5/Soup/Ordinal/SAME Margin/localization OFF. "
        "K1660/EW0.5, LDW3/FTW0.05, LR2e-4, 3 epochs, seed42. "
        "Target và prompt thống nhất train/inference; decoder chấm 4 nhãn với prefix cố định.\n"
    )
    specs = [
        ("SUDO_V3_9_BestStudent_Full", "Main — cấu hình chốt", "main", {},
         "Sym-TTA ON. Mẫu Main hiện tại; không gán metric của recipe cũ cho cấu hình này."),
    ]
    for stem, title, variant, options, note in specs:
        emit_kaggle(
            stem=stem, title_md=f"# SUDO V3.9 — {title} (Kaggle 2×T4)\n\n{common}\n{note}\n",
            variant=f"v39-current-{variant}",
            settings_kaggle=make_settings_kaggle(
                header_comment=f"# V3.9 {title} — semantic targets, NoSwap, pw0.9/p_w0.5.",
                output_slug=f"best_student_v39_{variant.replace('-', '_')}_noswap_pw09_p05_s42",
                **options,
            ), parent=parent, base_sources=base_sources, parent_sha=parent_sha,
        )
    update_colab_goldonly()
    (BEST_DIR / "README_ABLATIONS.md").write_text(README_MD, encoding="utf-8")
    print("Updated README_ABLATIONS.md")


if __name__ == "__main__":
    build()
