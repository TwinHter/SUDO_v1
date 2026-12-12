"""Build only V10. Embed the existing SUDO adapters/evaluator unchanged.

This is a notebook builder, not a training or verification/test runner.
"""
import ast
import copy
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / 'training/student_v9/SUDO_Student_FeatureDistill_V9_2_RaoKupper.ipynb'
DESTINATION = HERE.parent / 'training/student_v10/SUDO_Student_PairwiseEvidence_V10.ipynb'

SETTINGS = '''# V10: shared Qwen; one review per branch; evidence is a target, never query input.
STUDENT_VERSION = "10"
STUDENT_MODEL = "Qwen/Qwen3-1.7B"
MODEL_REVISION = None  # Resolve/pin a Hugging Face commit before loading either GPU.
NUM_GPUS = 2
QUANT_4BIT = True
DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"
TEACHER_FULL_PATH = "/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated/teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl"
OUTPUT_DIR = "/kaggle/working/student_v10_pairwise_gpt0611_k5gated_fs2"
SELECTION_MANIFEST_PATH = None  # Embedded, unchanged 1,660 High IDs used in the recent runs.

FEWSHOT_ENABLED = True
N_FEWSHOT = 2  # 0..2; hand-written single-review examples in the next cell.
# Demonstration scores are subjective prompt annotations, NOT extra Gold/MSE targets.
RANKING = {"temperature": 1.0, "initial_tie_width": 1.15}
LOSS = {"evidence_weight": 1.0, "side_presence_weight": 0.25}
TRAIN = {
    "epochs": 3, "learning_rate": 2e-4,
    "head_learning_rate": 5e-4, "threshold_learning_rate": 1e-2,
    "batch_size": 1, "gradient_accumulation": 4,  # 8 ORIGINAL PAIRS/update on 2 GPUs; 16 review sequences.
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "weight_decay": 0.01, "warmup_ratio": 0.05,
    "gradient_checkpointing": True, "max_grad_norm": 1.0,
    "logging_steps": 20, "lm_ce_chunk_size": 64,
}
MAX_INPUT_TOKENS = 2048
MAX_TRAIN_TOKENS = 2560  # EACH branch: full chat + target + EOS; no silent truncation.
EVAL = {"batch_size": 1, "evidence_samples": 2, "evidence_max_new_tokens": 256}
RUN_TEST = True  # Best-validation checkpoint; labels only determine metrics.
SMOKE = {"enabled": False, "train_pairs": 31, "val_pairs": 8}
DATA_LIMITS = {"train": None, "val": None, "test": None}
SEED = 42
INSTALL_DEPS = True

# Existing importer/evaluator contract. Do not change Gold or MISSING semantics.
ACTIVE_LABEL_FORMAT = "semantic"
TEACHER_CONDITION = "gold"
TEACHER_SUPERVISION = "evidence"
TEACHER_DATA_VERSION = 4
MAX_EVIDENCE_WORDS = 14
HIGH_PRIORITY_MAX_EVIDENCE_WORDS = 12
LOW_PRIORITY_VALIDATION_POLICY = "token_grounded_noncontiguous_balanced_v1"
RATIONALE_CONTRACT = "sudo_gold_evidence_v4"
MAX_REVIEW_CHARS = None

import os
from pathlib import Path
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
WORKER_CELLS = {}
def remember_worker_cell(name):
    source = get_ipython().history_manager.input_hist_raw[-1]
    markers = (f"remember_worker_cell('{name}')", f'remember_worker_cell("{name}")')
    marker = next((m for m in markers if source.rstrip().endswith(m)), None)
    assert marker is not None, f"Không đọc được cell {name}; Run All từ đầu."
    WORKER_CELLS[name] = source[:source.rfind(marker)]

# Resolve both Kaggle mount styles by exact file name; never choose an arbitrary Teacher.
root = Path('/kaggle/input')
if not Path(DATASET_PATH).exists() and root.is_dir():
    candidates = sorted({p.parent for p in root.rglob('beer-com-reviews_train.csv')})
    if len(candidates) == 1:
        DATASET_PATH = str(candidates[0])
if not Path(TEACHER_FULL_PATH).is_file() and root.is_dir():
    candidates = [p for p in root.rglob(Path(TEACHER_FULL_PATH).name) if p.is_file()]
    if len(candidates) == 1:
        TEACHER_FULL_PATH = str(candidates[0])
if not Path(DATASET_PATH).exists() or not Path(TEACHER_FULL_PATH).is_file():
    raise FileNotFoundError('Attach nhphuoc/data-training and the GPT0611-k5gated Teacher dataset.')
remember_worker_cell('settings')
'''

PROMPTS = '''# Synthetic demonstrations: manually assigned illustrative scores, not dataset rows.
REVIEW_SYSTEM = f"""Extract source-grounded evidence for appearance, aroma, palate, and taste from ONE review.
Appearance concerns color, clarity, foam and lacing; aroma concerns smell; palate concerns mouthfeel;
taste concerns flavor and finish. Use context to identify aspects. Keep negation, intensity and scope.
Copy short source chunks, separated by semicolons; at most {MAX_EVIDENCE_WORDS} words per aspect. Use NONE only when
the review has no sufficient information for that aspect. Never invent sentiment or preference.
Return four lines: <aspect>: <evidence>. Examples include subjective illustrative scores; these
scores are annotations, not extra evidence or a request to compare against the examples.
For the final review, return evidence only; do not copy the illustrative scores."""

FEWSHOT_EXAMPLES = [
    {
        "review": "An attractive amber color sits beneath a lasting white head. The intense citrus aroma is overpowering and unpleasant. It feels pleasantly silky on the tongue. Roasted coffee and dark chocolate make the taste delightful.",
        "evidence": {
            "appearance": "attractive amber color ; lasting white head",
            "aroma": "intense citrus aroma ; overpowering and unpleasant",
            "palate": "pleasantly silky on the tongue",
            "taste": "Roasted coffee and dark chocolate ; taste delightful",
        },
        "scores": {"appearance": 0.7, "aroma": -0.8, "palate": 0.6, "taste": 0.8},
    },
    {
        "review": "An unappealing cloudy brown color has almost no head. A faint citrus aroma is subtle and delightful. The taste is harsh and unpleasant, with too much sweetness in the finish.",
        "evidence": {
            "appearance": "unappealing cloudy brown color ; almost no head",
            "aroma": "faint citrus aroma ; subtle and delightful",
            "palate": "NONE",
            "taste": "harsh and unpleasant ; too much sweetness in the finish",
        },
        "scores": {"appearance": -0.6, "aroma": 0.7, "palate": None, "taste": -0.8},
    },
]
remember_worker_cell('prompts')
'''

DRIVER = '''# The parent kernel does not load Qwen. Each torchrun worker owns one GPU and whole PAIRS.
import subprocess, sys
roles = ['settings', 'prompts', 'dependencies', 'adapters', 'runtime']
missing = [role for role in roles if role not in WORKER_CELLS]
assert not missing, f'Run the missing cells first: {missing}'
root = Path(OUTPUT_DIR) / 'smoke31' if SMOKE['enabled'] else Path(OUTPUT_DIR)
root.mkdir(parents=True, exist_ok=True)
worker = root / 'student_v10_worker.py'
source = '\\n\\n'.join(WORKER_CELLS[role] for role in roles)
source += "\\n\\nif __name__ == '__main__':\\n    cfg, reference = notebook_config()\\n    worker_v10(cfg, reference)\\n"
worker.write_text(source)
command = [sys.executable, '-u', '-m', 'torch.distributed.run', '--standalone',
           f'--nproc_per_node={NUM_GPUS}', str(worker)]
print('Running:', ' '.join(command), flush=True)
with (root / 'run.log').open('a') as log:
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1, env=dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='2')) as process:
        for line in process.stdout:
            print(line, end='', flush=True)
            log.write(line)
            log.flush()
        code = process.wait()
if code:
    raise RuntimeError(f'torchrun exited {code}; see {root / "run.log"}')
print('Done. Best checkpoint, predictions, evidence samples and audits:', root)
'''


def source(cell):
    value = cell['source']
    return value if isinstance(value, str) else ''.join(value)


def strip_capture(value):
    return re.sub(r"\nremember_worker_cell\(['\"][^'\"]+['\"]\)\s*$", '', value).rstrip() + '\n'


def build():
    parent = json.loads(PARENT.read_text())
    adapters = strip_capture(source(parent['cells'][8]))
    dependencies = source(parent['cells'][6])
    common_source = (HERE / 'student_evidence_classifier.py').read_text()
    required = {
        'digest', 'file_sha', 'dump_json', 'dump_jsonl', 'seeded', 'compute_dtype',
        'distributed_context', 'sync', 'gather', 'unwrapped', 'autocast_context',
        'accumulation_windows', 'epoch_slots', 'prediction_line',
        'infer_gold_k5_review_mentions', 'apply_gold_k5_gating_track_b', 'prepare_data',
    }
    reused = [ast.get_source_segment(common_source, node) for node in ast.parse(common_source).body
              if isinstance(node, ast.FunctionDef) and node.name in required]
    if len(reused) != len(required):
        raise ValueError('A shared SUDO data/evaluation helper is missing; inspect the source before rebuilding.')
    runtime = (HERE / 'student_pairwise_v10.py').read_text() + '\n\n' + '\n\n'.join(reused) + '\n'
    runtime_hash = hashlib.sha256(runtime.encode()).hexdigest()
    adapter_hash = hashlib.sha256(adapters.encode()).hexdigest()
    runtime += f'\nV10_RUNTIME_SHA256 = {runtime_hash!r}\nV10_ADAPTERS_SHA256 = {adapter_hash!r}\n'
    runtime += "remember_worker_cell('runtime')\n"
    cells = []

    def add(kind, text):
        cell = dict(cell_type=kind, metadata={}, source=text.splitlines(keepends=True))
        if kind == 'code':
            ast.parse(text)  # Syntax-only notebook generation; no model/data/test execution.
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add('markdown', '# SUDO Student V10 — Pairwise Evidence + Rao–Kupper\n\n'
        'Two independent review branches share **one Qwen + LoRA**. Each produces four scalar scores '
        'and learns evidence generation. Final labels come from `d1 - d2`; Teacher evidence is '
        '**target-only**. Head readouts occur before target tokens. Synthetic few-shot scores are '
        'context annotations, not added Gold ratings. All four aspects and the existing evaluator '
        '(including MISSING) are preserved.\n\n'
        'Attach the original dataset and GPT0611 **K5-gated** Teacher dataset, enable Internet + '
        '2×T4, then Run All. No helper-file upload is required.\n')
    for title, code in [
        ('0. Settings — ready Kaggle paths; few-shot on/off', SETTINGS),
        ('1. Prompt and two editable synthetic examples', PROMPTS),
        ('2. Training dependencies — existing Kaggle resolver', dependencies),
        ('3. Unchanged data adapter, Teacher importer, evaluator and fixed 1,660 IDs',
         adapters + "\nremember_worker_cell('adapters')\n"),
        ('4. Shared-Qwen pairwise model, target-only evidence loss and DDP worker', runtime),
        ('5. Train; select best on validation; optional test and evidence inspection', DRIVER),
    ]:
        add('markdown', '## ' + title + '\n')
        add('code', code)
    add('markdown', '## Interpretation\n\n'
        '- `FEWSHOT_ENABLED=False` or `N_FEWSHOT=0` removes demonstrations from both branches and every split.\n'
        '- Raw scores are unbounded relative utilities, not calibrated star ratings. A missing aspect has no useful quality score.\n'
        '- Teacher targets supervise evidence CE only. The scalar head cannot attend to those future tokens.\n'
        '- Validation/test use the same single-review prompt as training and score all four labels. '
        'Student-generated evidence samples are inspection artifacts, not part of F1.\n'
        '- Evidence and score share weights but scoring does not consume generated evidence. '
        'This is a GRM-style adaptation, not the sequential Critic-RM architecture.\n'
        '- Only `checkpoint-best/` is saved. No automatic optimizer-state resume is implemented. '
        'Use a new OUTPUT_DIR when changing training settings or demonstrations.\n'
        '- This builder has not run a GPU training, smoke test, or test suite. Runtime preflight validates '
        'both branches before loading Qwen.\n')
    metadata = copy.deepcopy(parent.get('metadata', {}))
    # Parse the exact captured-worker concatenation without executing it.
    ast.parse('\n\n'.join(strip_capture(''.join(c['source'])) for c in cells if c['cell_type'] == 'code')
              + '\nworker_v10(*notebook_config())\n')
    metadata.update(kernelspec={'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                    sudo={'version': '10', 'strategy': 'shared_qwen_pairwise_evidence',
                          'runtime_sha256': runtime_hash, 'adapters_sha256': adapter_hash})
    if 'kaggle' in metadata:
        metadata['kaggle'].update(isGpuEnabled=True, isInternetEnabled=True)
    notebook = dict(cells=cells, metadata=metadata, nbformat=4, nbformat_minor=4)
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n')
    print(f'Built {DESTINATION.relative_to(HERE.parent.parent.parent)} ({len(cells)} cells). No tests/training run.')


if __name__ == '__main__':
    build()
