"""Build ONLY the standalone V3.9 notebook; never regenerate older versions."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent / 'training/student_v3'
PARENT = TRAINING / 'SUDO_Student_LabelFirst_V3_8_SwapSoup.ipynb'
OUTPUT = TRAINING / 'SUDO_Student_LabelFirst_V3_9_Clean.ipynb'


def strip_capture(source):
    return re.sub(r"\nremember_worker_cell\(['\"][^'\"]+['\"]\)\s*$", '', source).rstrip() + '\n'


def definitions(path, names):
    source = path.read_text()
    nodes = {n.name: n for n in ast.parse(source).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    return '\n\n'.join(ast.get_source_segment(source, nodes[name]) for name in names) + '\n'


SETTINGS = '''# V3.9 Clean Label-First: Qwen1.7B + raw GPT0611, fixed K1660.
STUDENT_VERSION = "3.9"
STUDENT_MODEL = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"  # Pinned official Hub commit.
RESOLVED_MODEL_REVISION = MODEL_REVISION
LABEL_FORMAT = ["semantic"]
NUM_GPUS = 2
QUANT_4BIT = True
DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"
TEACHER_FULL_PATH = "/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl"
OUTPUT_DIR = "/kaggle/working/student_v3_9_labelfirst_clean_gpt0611"

TEACHER_CONDITION = "gold"
TEACHER_SUPERVISION = "evidence"
TEACHER_DATA_VERSION = 4
HIGH_PRIORITY_MAX_EVIDENCE_WORDS = 12
MAX_EVIDENCE_WORDS = 14
TEACHER_PRIORITY_POLICY = "balanced_high_preference_v1"
LOW_PRIORITY_VALIDATION_POLICY = "token_grounded_noncontiguous_balanced_v1"
EVIDENCE_PAIRS = 1660                  # Frozen High IDs embedded from the prior manifest.
EVIDENCE_BALANCE = {"max_gap": 0.05, "allow_smaller_quota": False}  # Importer contract; no reselection.
EVIDENCE_LOSS_WEIGHT = 1.0
ASPECT_AUX_WEIGHTS = {"appearance": 1.0, "aroma": 1.0, "palate": 0.40, "taste": 0.75}
LABEL_DECISION_WEIGHT = 2.0
FORMAT_TOKEN_WEIGHT = 0.25
DECISION_LOSS = {
    "presence_pos_weight": 0.88,
    "active_targets": [[0.94, 0.01, 0.05], [0.01, 0.94, 0.05], [0.03, 0.03, 0.94]],
    "same_margin_weight": 0.25,
    "same_tau": 1.0,
}
LABEL_SMOOTHING = 0.0                 # No full-vocabulary smoothing.
LOCALIZATION = {"lambda_loc": 0.0}

TRAIN = {
    "epochs": {"rationale": 3},       # Existing setup key; algorithm is Label-First.
    "learning_rate": 2e-4,
    "warmup_ratio": 0.03,
    "batch_size": 1, "gradient_accumulation": 4,  # 8 original pairs/update.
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
'''


def build():
    parent = json.loads(PARENT.read_text())
    sources = {role: strip_capture(''.join(parent['cells'][index]['source']))
               for role, index in [('prompts', 4), ('setup', 6), ('data', 8),
                                   ('metrics', 10), ('baseline_helpers', 12)]}
    # Show the effective coded prompt in the prompt cell, too. Keep the parent
    # contract/aspect definitions used by the unchanged Teacher importer.
    sources['prompts'] += ('\n# Active V3.9 system prompt (same in train and inference).\n' +
        definitions(HERE / 'student_label_first_clean.py', ['clean_system']) +
        'LABEL_SYSTEM = LABEL_FIRST_SYSTEM = RATIONALE_SYSTEM = clean_system(globals())\n')
    # Setup provenance is written by the worker after the rank-zero state check.
    sources['setup'] = sources['setup'].replace(
        "if 'LOCAL_RANK' not in os.environ and 'SUDO_GPU_ID' not in os.environ:",
        'if False:  # V3.9 worker owns provenance after checking prior state.')
    sources['setup'] = sources['setup'].replace(
        "assert torch.cuda.is_available(),'Bật GPU trong Kaggle trước.'",
        "assert PREPARE_ONLY or torch.cuda.is_available(),'Bật GPU trong Kaggle trước.'")
    # Do not embed obsolete K5 inference or the historical parameter-soup loop.
    span_path = HERE / 'evidence_source_spans.py'
    span_source = span_path.read_text()
    tree = ast.parse(span_source)
    lines = span_source.splitlines(keepends=True)
    for node in reversed(tree.body):
        if ((isinstance(node, ast.FunctionDef) and node.name == 'infer_gold_k5_review_mentions') or
            (isinstance(node, ast.If) and isinstance(node.test, ast.Compare) and
             isinstance(node.test.left, ast.Name) and node.test.left.id == '__name__')):
            del lines[node.lineno - 1:node.end_lineno]
    sources['source_spans'] = ''.join(lines)
    sources['clean_runtime'] = definitions(HERE / 'rationale_localization.py',
        ['pair_windows', 'compute_error_audit']) + '\n' + (HERE / 'student_label_first_clean.py').read_text()
    sources = {'settings': strip_capture(SETTINGS), **sources}
    hashes = {k: hashlib.sha256(s.encode()).hexdigest() for k, s in sources.items()}
    parent_sha = hashlib.sha256(PARENT.read_bytes()).hexdigest()
    notebook = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': copy.deepcopy(parent['metadata']), 'cells': []}
    notebook['metadata'].update(sudo_notebook_version='3.9', sudo_experiment={
        'version': '3.9', 'parent': PARENT.name, 'parent_sha256': parent_sha,
        'purpose': 'Clean fixed-pair Label-First; metric decisions; tri-state K5; exact merged FP16 soup; synchronized Sym-TTA',
        'internal_codes': {' A': 'R1', ' B': 'R2', ' C': 'SAME', ' D': 'MISSING'},
        'selected_high_pairs': 1660, 'shared_source_hashes': hashes,
        'compute': '2xT4 NF4 double quantization; FP16 GradScaler; FP16 merged candidate evaluation',
        'full_training_verified': False})
    def md(text):
        notebook['cells'].append({'cell_type': 'markdown', 'id': f'v39-md-{len(notebook["cells"])}',
                                 'metadata': {}, 'source': text.splitlines(keepends=True)})
    def code(text, role):
        # Compile emitted Python as part of generation; never execute notebook
        # setup, model calls, a test suite, or training in this builder.
        compile(text, f'V3.9:{role}', 'exec')
        notebook['cells'].append({'cell_type': 'code', 'execution_count': None, 'outputs': [],
                                 'id': 'v39-' + role, 'metadata': {'sudo_role': role},
                                 'source': text.splitlines(keepends=True)})
    md('''# SUDO Label-First V3.9 Clean

Import this notebook; attach **data-training** and the **raw GPT0611 Teacher** dataset; enable Internet and **GPU T4 ×2**, then Run All.

- 3,320 original pairs/epoch; exactly the frozen 1,660 High IDs get a combined label/evidence target. 3 epochs, LR 2e-4; seeded 50/50 pair swap; no localization or vocabulary label smoothing.
- Qwen semantic labels are multi-token. Approved internal one-token codes: **A→R1, B→R2, C→SAME, D→MISSING**, with a leading space. Offsets verify all four decision spans. Artifacts/evaluation use ordinary semantic labels.
- Loss: `2 × mean_4(decision loss) + .25 × mean(format CE) + mean_4(aspect_weight × evidence CE)`. Nonselected pairs have evidence loss zero. The requested decision surrogate is not exact F1 optimization.
- Train uses NF4 QLoRA + FP16 GradScaler. After freeing training weights/optimizer, evaluate each merged checkpoint (e2/e2.5/e3) and the exact merged soup in the **same unquantized FP16** precision. Validation alone selects the winner; test runs once.
- Inference supplies only the two reviews, decodes four synchronized symmetric decisions, and stops before evidence. Validation predictions retain raw logits, probabilities, original-only predictions and TTA flips. Reviewer-paired bootstrap uses B=1000.
- K5 ambiguity is UNKNOWN (-1). Raw evidence is preserved for UNKNOWN; historical gated input is accepted only with a warning because removed quotes cannot be restored.

The 3–4.5h runtime/≤12GB footprint are targets, **not locally verified guarantees**. No pretrained weights/GPU training are executed by the builder. A partially interrupted training run requires a new OUTPUT_DIR; completed training checkpoints can resume candidate evaluation.
''')
    for role, source in sources.items():
        md('## ' + role.replace('_', ' '))
        code(source + f"\nremember_worker_cell('{role}')\n", role)
    md('## Preflight → DDP training → FP16 candidate validation → best test')
    code('CLEAN_JOB = launch_clean_label_first(globals())\n', 'driver')
    OUTPUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    build()
