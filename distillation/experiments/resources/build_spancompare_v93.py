"""Build V9.3 only; preserve all existing notebooks and benchmark/evaluator sources."""
import ast
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent/'training'
PARENT = TRAINING/'student_v9/SUDO_Student_FeatureDistill_V9_2_RaoKupper.ipynb'
POOL_PARENT = TRAINING/'student_v8/SUDO_Student_EvidencePooling_V8_2_NullSink_RaoKupper.ipynb'
OUTPUT = TRAINING/'student_v9/SUDO_Student_SpanCompareBTD_V9_3.ipynb'

SETTINGS = '''# V9.3 — 2×T4, FP16/NF4 QLoRA, fixed1660High, reviews-only Student inference.
STUDENT_VERSION = "9.3"
STUDENT_MODEL = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "44c895567ee7eca2993a98be9664adf7245aa1ee"  # Immutable base/tokenizer revision.
NUM_GPUS = 2
QUANT_4BIT = True
DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"
TEACHER_FULL_PATH = "/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl"
OUTPUT_DIR = "/kaggle/working/student_v9_3_spancompare_btd_gpt0611_seed42"
USE_READER_KD = True  # False: skip Reader + feature cache, retain Student span guide and K5 BCE.
READER_DEV_FRACTION = 0.10  # 33/332 reviewer groups, before filtering to fixed1660 Teacher IDs.
KD_VALIDITY_POLICY = "active_only"  # selected AND not both-NONE; not a Gold-active filter.
ASPECT_AUX_WEIGHTS = {"appearance": 1.0, "aroma": 1.0, "palate": 0.40, "taste": 0.75}
LAMBDA_GUIDE = 0.35
LAMBDA_SIDE = 0.50
LAMBDA_CONF = 0.25  # SAME margin, tau=1.0.
ACTIVE_POS_WEIGHT = 0.88
LAMBDA_KD = 1.0
KD_TEMPERATURE = 2.0
KD_LOGIT_WEIGHT = 0.5
LABEL_SMOOTHING = 0.0  # No vocabulary CE; active 3-class targets are defined explicitly in loss_v93.

STUDENT_TRAIN = {
    "epochs": 3, "learning_rate": 2e-4, "head_learning_rate": 5e-4,
    "batch_size": 1, "gradient_accumulation": 4,  # 2 GPUs × 1 × 4 = 8 original pairs/update.
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "weight_decay": 0.01, "warmup_ratio": 0.05, "max_grad_norm": 1.0, "logging_steps": 20,
}
READER_TRAIN = dict(STUDENT_TRAIN)  # 3 epochs on selected privileged fit pairs only.
MAX_INPUT_TOKENS = 2048  # Full prompt; fail before model load if either orientation exceeds cap.
EVAL = {"batch_size": 4}  # Both directions, sharded across ranks; length bucketing, no text generation.
BOOTSTRAP_B = 1000  # Paired resampling over 42 Val reviewer groups.
RUN_TEST = True  # Exactly one test evaluation, after validation-only checkpoint selection.
SEED = 42
INSTALL_DEPS = True

# Existing supervision/parser/evaluator contract.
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
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
WORKER_CELLS = {}
def remember_worker_cell(name):
    source = get_ipython().history_manager.input_hist_raw[-1]
    markers = (f"remember_worker_cell('{name}')", f'remember_worker_cell("{name}")')
    marker = next((m for m in markers if source.rstrip().endswith(m)), None)
    if marker is None:
        raise RuntimeError(f"Không capture được cell {name}; Run All từ đầu.")
    WORKER_CELLS[name] = source[:source.rfind(marker)]
remember_worker_cell('settings')
'''

PROMPT = '''CLASSIFIER_SYSTEM = (
    "Compare two beer reviews written by the same reviewer.\\n"
    "Appearance: color, clarity, head/foam, lacing. Aroma: smell, nose, aroma notes.\\n"
    "Palate: mouthfeel, body, carbonation, smoothness, texture.\\n"
    "Taste: flavor, sweetness, bitterness, aftertaste, finish.\\n"
    "R1: Review 1 is preferred for that aspect. R2: Review 2 is preferred.\\n"
    "SAME: both reviews contain aspect information and either express similar evaluations "
    "or do not establish a clear preference. Both meanings belong to SAME.\\n"
    "MISSING: at least one review lacks sufficient aspect evidence.\\n"
    "Use only the supplied reviews; preserve negation, degree and context. "
    "Do not infer preference merely from intensity or the amount of quoted evidence.\\n"
    "Decide the four aspects at the query positions at the end."
)
remember_worker_cell('prompts')
'''

CONFIG = '''
def notebook_config_v93():
    if NUM_GPUS != 2 or not QUANT_4BIT:
        raise ValueError('Train contract requires two GPUs and NF4 double quantization.')
    if KD_VALIDITY_POLICY != "active_only" or LABEL_SMOOTHING != 0.0:
        raise ValueError('V9.3 uses active_only KD and no vocabulary label smoothing.')
    if set(ASPECT_AUX_WEIGHTS) != set(ASPECT_ORDER) or any(v < 0 for v in ASPECT_AUX_WEIGHTS.values()):
        raise ValueError('Invalid aspect auxiliary weights.')
    if not isinstance(USE_READER_KD, bool) or not 0 < READER_DEV_FRACTION < 1:
        raise ValueError('Invalid Reader configuration.')
    for train in (READER_TRAIN, STUDENT_TRAIN):
        if train['epochs'] != 3 or train['batch_size']*train['gradient_accumulation']*NUM_GPUS != 8:
            raise ValueError('Keep 3 epochs and effective_pair_batch=8.')
        if (train['lora_r'], train['lora_alpha'], train['lora_dropout']) != (16, 32, .05):
            raise ValueError('Keep the specified QLoRA contract.')
    if EVAL['batch_size'] < 1 or BOOTSTRAP_B != 1000 or MAX_INPUT_TOKENS < 1:
        raise ValueError('Invalid evaluation/input settings.')
    root = Path('/kaggle/input')
    dp, tp = Path(DATASET_PATH), Path(TEACHER_FULL_PATH)
    if not dp.is_dir() and root.is_dir():
        candidates = sorted(p for p in root.rglob(dp.name) if p.is_dir())
        if len(candidates) == 1:
            dp = candidates[0]
    if not tp.is_file() and root.is_dir():
        # Prefer the intact Teacher source; legacy pre-gated input remains supported with an explicit audit warning.
        for name in ('teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl',
                     'teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl'):
            candidates = sorted(p for p in root.rglob(name) if p.is_file())
            if len(candidates) == 1:
                tp = candidates[0]
                break
            if len(candidates) > 1:
                raise ValueError(f'Ambiguous Teacher files for {name}; set TEACHER_FULL_PATH explicitly.')
    if not dp.is_dir() or not tp.is_file():
        raise FileNotFoundError(f'Attach data-training and GPT0611 Teacher datasets: {dp}; {tp}')
    cfg = {'version': STUDENT_VERSION, 'student_model': STUDENT_MODEL, 'model_revision': MODEL_REVISION,
        'num_gpus': NUM_GPUS, 'quant_4bit': QUANT_4BIT, 'dataset_path': str(dp), 'teacher_path': str(tp),
        'output_dir': OUTPUT_DIR, 'seed': SEED, 'run_test': RUN_TEST, 'eval': dict(EVAL),
        'use_reader_kd': USE_READER_KD, 'reader_dev_fraction': READER_DEV_FRACTION,
        'kd_validity_policy': KD_VALIDITY_POLICY, 'aspect_aux_weights': dict(ASPECT_AUX_WEIGHTS),
        'lambda_guide': LAMBDA_GUIDE, 'lambda_side': LAMBDA_SIDE, 'lambda_conf': LAMBDA_CONF,
        'lambda_kd': LAMBDA_KD, 'pos_weight': ACTIVE_POS_WEIGHT,
        'kd_temperature': KD_TEMPERATURE, 'kd_logit_weight': KD_LOGIT_WEIGHT,
        'max_input_tokens': MAX_INPUT_TOKENS, 'bootstrap_b': BOOTSTRAP_B,
        'reader_train': dict(READER_TRAIN), 'student_train': dict(STUDENT_TRAIN), 'train': dict(STUDENT_TRAIN)}
    return cfg, FIXED_SELECTION_REFERENCE
remember_worker_cell('runtime')
'''

DRIVER = '''# The parent owns no CUDA model. Each torchrun process owns exactly one GPU.
import subprocess, sys, tempfile, json, hashlib
from pathlib import Path
roles = ['settings', 'prompts', 'dependencies', 'adapters', 'runtime']
missing = [role for role in roles if role not in WORKER_CELLS]
if missing:
    raise RuntimeError(f'Run missing cells first: {missing}')
source = '\\n\\n'.join(WORKER_CELLS[role] for role in roles)
source += "\\nV93_SOURCE_HASHES = " + repr({role: hashlib.sha256(WORKER_CELLS[role].encode()).hexdigest()
                                        for role in roles if role != 'settings'}) + "\\n"
source += "\\n\\nif __name__ == '__main__':\\n    cfg, reference = notebook_config_v93()\\n    worker_v93(cfg, reference)\\n"
# A unique launch file preserves provenance even when OUTPUT_DIR already has a completed run.
launch = Path(tempfile.mkdtemp(prefix='sudo_v93_launch_', dir='/kaggle/working'))
worker = launch/'student_worker.py'
compile(source, str(worker), 'exec')
worker.write_text(source)
command = [sys.executable, '-u', '-m', 'torch.distributed.run', '--standalone',
           f'--nproc_per_node={NUM_GPUS}', str(worker)]
print('Running:', ' '.join(command), flush=True)
with (launch/'run.log').open('w') as log:
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                          env=dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='0,1')) as process:
        for line in process.stdout:
            print(line, end='', flush=True)
            log.write(line)
            log.flush()
        code = process.wait()
if code:
    raise RuntimeError(f'torchrun exited {code}; launch log: {launch / "run.log"}')
print('Completed. Checkpoints, merged FP16 model, metrics, predictions, history and audits:', OUTPUT_DIR)
'''


def source(cell):
    value = cell['source']
    return value if isinstance(value, str) else ''.join(value)


def strip_capture(text):
    return re.sub(r"\nremember_worker_cell\(['\"][^'\"]+['\"]\)\s*$", '', text).rstrip()+'\n'


def extract(text, names):
    nodes = {n.name: n for n in ast.parse(text).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    missing = set(names)-nodes.keys()
    if missing:
        raise ValueError(f'Missing canonical helpers: {missing}')
    return '\n\n'.join(ast.get_source_segment(text, nodes[name]) for name in names)+'\n'


def build():
    parent = json.loads(PARENT.read_text())
    pool = json.loads(POOL_PARENT.read_text())
    adapters = strip_capture(source(parent['cells'][8]))
    if adapters != strip_capture(source(pool['cells'][8])):
        raise ValueError('V8/V9 benchmark adapters differ; review before building.')
    tree = ast.parse(adapters)
    assignment = next(n for n in tree.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'FIXED_SELECTION_REFERENCE' for t in n.targets))
    reference = ast.literal_eval(assignment.value)
    # The original source hash is recorded in the existing gated selection manifest.
    gated_manifest = HERE.parent/'chatgpt_teacher_enhanced_2026-11-05/k5gated_upload/teacher_priority_selection_k5gated.json'
    manifest = json.loads(gated_manifest.read_text())
    if set(reference['selected_high_ids']) != set(manifest['selected_high_ids']):
        raise ValueError('Parent and gated provenance disagree on fixed IDs.')
    reference['allowed_teacher_sha256'] = sorted({reference['teacher_sha256'], manifest['base_teacher_sha256']})
    reference['selection_policy'] = 'preserve_fixed1660High_then_recompute_K5_UNKNOWN_before_encoding'
    lines = adapters.splitlines(keepends=True)
    lines[assignment.lineno-1:assignment.end_lineno] = ['FIXED_SELECTION_REFERENCE = '+repr(reference)+'\n']
    adapters = ''.join(lines)
    shared = (HERE/'student_evidence_classifier.py').read_text()
    reused = extract(shared, ['digest', 'file_sha', 'dump_json', 'dump_jsonl', 'seeded', 'nfkd_mapped',
        'normalized_chars', 'word_spans', 'locate_chunk', 'evidence_text', 'render_input', 'review_token_mask',
        'align_evidence', 'swap_train_row_track_b', 'group_holdout', 'distributed_context', 'sync', 'gather',
        'unwrapped', 'epoch_slots', 'accumulation_windows', 'prediction_line'])
    canonical_k5 = extract((HERE/'evidence_source_spans.py').read_text(),
                           ['_is_pair_aspect_missing', 'infer_gold_k5_review_mentions'])
    runtime = (HERE/'student_spancompare_v93.py').read_text()+'\n'+reused+'\n'+canonical_k5
    runtime_hash = hashlib.sha256(runtime.encode()).hexdigest()
    adapters_hash = hashlib.sha256(adapters.encode()).hexdigest()
    cells = []
    def add(kind, text, role=None):
        cell = {'cell_type': kind, 'metadata': {}, 'source': text.splitlines(keepends=True)}
        if role:
            cell['metadata']['sudo_role'] = role
        if kind == 'code':
            compile(text, f'v9.3:{role}', 'exec')  # Syntax only; never execute training/data/test code.
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    add('markdown', '''# SUDO Student V9.3 — SpanCompareBTD

Standalone Kaggle notebook: attach `nhphuoc/data-training` and
`nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126`, enable Internet + **2×T4**, then Run All.
The original GPT0611 JSONL is preferred. The legacy gated dataset is accepted with a warning:
removed spans cannot be restored. No helper upload, additional labels, retrieval or query evidence at inference.

**Reader (optional)**: split Gold train by reviewer (10%, seed 42), then restrict both fit and dev
to the fixed 1660 High IDs. Select on **Internal Privileged Dev with Teacher evidence**, freeze,
cache `z_R/logits_R` for both orientations. Approximately 330 held-out Gold pairs does **not** imply
330 selected evidence pairs. With the fixed benchmark/seed this is **155 privileged dev / 1505 privileged fit**;
the manifest records actual eligibility. Reader held-out pairs
remain part of ordinary Student training. `USE_READER_KD=False` skips Reader training/cache.

**Student**: one reviews-only Qwen forward → FP32 null-sink pooling (d=256) → shared bidirectional
cross-attention (4 heads) → odd preference score + pair-symmetric Davidson tie score → analytic
MISSING gate. SAME covers both comparable evaluations and insufficiently established preference.
Head swap equivariance holds for exchanged representations; causal Qwen remains order-sensitive,
so evaluation uses both text orders. Evidence is target-only for the Student.

Train 3 epochs, 50/50 synchronized swaps. Save e2.0/e2.5/e3.0; e2.5 is rounded up to an optimizer
boundary and its actual fraction is recorded. Release NF4/optimizer, evaluate each checkpoint and
uniform soup as **exactly merged, unquantized FP16** models. Select by Val Macro-Class F1;
print paired reviewer bootstrap (B=1000, 42 Val reviewers); evaluate Test once.

The 3–4.5h training and <60s Test TTA budgets are **targets requiring Kaggle measurement**.
Reader adds work; disable its KD for the shorter run. Timings/peak memory and Test timing are saved.

The base/tokenizer revision is pinned to [Qwen3-1.7B 44c8955](https://huggingface.co/Qwen/Qwen3-1.7B/tree/44c895567ee7eca2993a98be9664adf7245aa1ee).
Cross-attention uses the documented [PyTorch MultiheadAttention](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html)
mask contract with `need_weights=False`; the head explicitly disables autocast.
''')
    for title, role, code in [
        ('0. Settings', 'settings', SETTINGS), ('1. Label/aspect contract', 'prompts', PROMPT),
        ('2. Dependencies', 'dependencies', source(parent['cells'][6])),
        ('3. Canonical benchmark/importer/evaluator + fixed High IDs', 'adapters', adapters+"\nremember_worker_cell('adapters')\n"),
        ('4. FP32 heads, losses, privileged Reader, DDP and exact FP16 soup', 'runtime', runtime+'\n'+CONFIG),
    ]:
        add('markdown', '## '+title+'\n')
        add('code', code, role)
    add('markdown', '''## 5. Run

`torchrun --standalone --nproc_per_node=2` owns both GPUs; the parent keeps no model.
Artifacts: root provenance/fixed-selection/K5/internal-split/preprocessing audits;
`reader_B2/history.json`, checkpoints and privileged-dev predictions;
`reader_cache/*.pt` with both directions;
`student/history.json`, adapter + `head.pt` at all three milestones,
`validation_*_metrics.json` / `validation_*_predictions.jsonl`, candidate metrics,
reviewer bootstrap, `best_merged_fp16/`, `test_metrics.json`, `test_predictions.jsonl`, `completed.json`.
A completed directory is reused only with the same provenance. An interrupted directory is preserved;
use a fresh `OUTPUT_DIR` for a new run. No implicit resume or overwrite.
''')
    add('code', DRIVER, 'driver')
    worker = '\n\n'.join(strip_capture(source(c)) for c in cells if c['metadata'].get('sudo_role')
                         in ('settings', 'prompts', 'dependencies', 'adapters', 'runtime'))
    compile(worker+"\nif __name__ == '__main__':\n    cfg, reference = notebook_config_v93()\n    worker_v93(cfg, reference)\n", 'v9.3:worker', 'exec')
    notebook = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'}, 'sudo_notebook_version': '9.3',
        'sudo_experiment': {'family': 'SpanCompareBTD', 'version': '9.3', 'runtime_sha256': runtime_hash,
            'adapters_sha256': adapters_hash, 'parents': {str(p.relative_to(TRAINING)): hashlib.sha256(p.read_bytes()).hexdigest()
                                                       for p in (PARENT, POOL_PARENT)},
            'labels': ['R1', 'R2', 'SAME', 'MISSING'], 'fixed_high_ids': 1660,
            'reader_selection': 'internal_privileged_dev', 'kd_validity_policy': 'active_only',
            'soup': 'exact_merged_fp16', 'tta': 'logit_average', 'default_output_dir': 'student_v9_3_spancompare_btd_gpt0611_seed42'}},
        'nbformat': 4, 'nbformat_minor': 4}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+'\n')
    print(OUTPUT)
    print('Syntax-only build:', len(cells), 'cells;', len(worker), 'worker characters; no training/tests executed.')
    return OUTPUT


if __name__ == '__main__':
    build()
