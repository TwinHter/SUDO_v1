"""Build only V10. Existing V3/V6/V8/V9 notebooks and data are never rewritten."""
import ast
import copy
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent/'training'
PARENT = TRAINING/'student_v9/SUDO_Student_FeatureDistill_V9_2_RaoKupper.ipynb'
OUTPUT = TRAINING/'student_v10/SUDO_Student_PairwiseEvidence_V10.ipynb'

SETTINGS = '''# V10: hai review độc lập, dùng chung Qwen; evidence chỉ là target.
STUDENT_VERSION = "10"
STUDENT_MODEL = "Qwen/Qwen3-1.7B"
NUM_GPUS = 2
QUANT_4BIT = True
DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"
TEACHER_FULL_PATH = "/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated/teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl"
OUTPUT_DIR = "/kaggle/working/student_v10_pairwise_evidence_gpt0611_k5gated_fs2"
SELECTION_MANIFEST_PATH = None  # None: 1660 IDs High đã nhúng, cùng V9.2.
GOLD_K5_MENTION_GATING = True  # Chỉ suy từ Gold train; giữ gating hiện có.

# Few-shot tổng hợp do chúng ta soạn/chấm, không lấy từ val/test.
FEWSHOT = {"enabled": True, "n": 2}  # False hoặc n=0: tắt; hiện có 2 ví dụ.
EVIDENCE_LOSS_WEIGHT = 1.0
RANKING = {"initial_half_gap": 1.15, "side_presence_weight": 0.25}
TRAIN = {
    "epochs": 3, "learning_rate": 2e-4, "head_learning_rate": 5e-4,
    "threshold_learning_rate": 1e-2,
    "batch_size": 1, "gradient_accumulation": 4,  # 8 original pairs/update, 16 reviews.
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "weight_decay": 0.01, "warmup_ratio": 0.05, "max_grad_norm": 1.0,
    "gradient_checkpointing": True, "logging_steps": 20,
    "lm_chunk_tokens": 64,  # Chỉ tạo logits ở target evidence, có recompute backward.
}
MAX_INPUT_TOKENS = 2048  # Mỗi review + system + few-shot; không tự cắt.
MAX_TRAIN_TOKENS = 2560
EVAL = {"batch_size": 1, "print_samples": 1, "generate_evidence_pairs": 8, "max_new_tokens": 256}
RUN_TEST = True  # Dùng best validation; evidence sinh để audit, không tính vào F1.
SMOKE = {"enabled": False, "train_pairs": 31, "val_pairs": 8}
DATA_LIMITS = {"train": None, "val": None, "test": None}
SEED = 42
INSTALL_DEPS = True

# Contract/parser/evaluator kế thừa nguyên bản.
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
    assert marker is not None, f"Không đọc được cell {name}; Run All từ đầu."
    WORKER_CELLS[name] = source[:source.rfind(marker)]
remember_worker_cell('settings')
'''

PROMPTS = '''V10_SYSTEM = f"""Read one review and extract evidence for appearance, aroma, palate, and taste.
Appearance: color, clarity, head/foam, lacing. Aroma: smell. Palate: mouthfeel, body, carbonation.
Taste: flavor and its evaluation. Use only words from this review; separate chunks with semicolons.
Preserve negation, degree, and conditions. Use NONE only when that aspect has no sufficient evidence.
Return four lines: <aspect>: <evidence>. At most {MAX_EVIDENCE_WORDS} words per aspect, excluding semicolon separators.
Demonstrations include manually assigned reference scores: higher means a more favorable evaluation;
these are illustrative, not labels for the new review. For the new review return evidence lines only.
"""
FEWSHOT_EXAMPLES = [
    {
        "id": "synthetic_v10_01",
        "review": "An attractive amber color sits beneath a lasting white head. The intense citrus aroma is overpowering and unpleasant. It feels pleasantly silky on the tongue. Roasted coffee and dark chocolate make the taste delightful.",
        "evidence": {
            "appearance": "attractive amber color ; lasting white head",
            "aroma": "intense citrus aroma ; overpowering and unpleasant",
            "palate": "pleasantly silky on the tongue",
            "taste": "Roasted coffee and dark chocolate ; taste delightful",
        },
        "scores": {"appearance": 0.7, "aroma": -0.8, "palate": 0.6, "taste": 0.8},
        "provenance": "authored synthetic example; manually assigned illustrative scores",
    },
    {
        "id": "synthetic_v10_02",
        "review": "An unappealing cloudy brown color has almost no head. A faint citrus aroma is subtle and delightful. The taste is harsh and unpleasant, with too much sweetness in the finish.",
        "evidence": {
            "appearance": "unappealing cloudy brown color ; almost no head",
            "aroma": "faint citrus aroma ; subtle and delightful",
            "palate": "NONE",
            "taste": "harsh and unpleasant ; too much sweetness in the finish",
        },
        "scores": {"appearance": -0.6, "aroma": 0.7, "palate": None, "taste": -0.8},
        "provenance": "authored synthetic example; manually assigned illustrative scores",
    },
]
remember_worker_cell('prompts')
'''

CONFIG = '''
def v10_config():
    assert NUM_GPUS in (1, 2) and isinstance(QUANT_4BIT, bool)
    assert isinstance(FEWSHOT["n"], int) and 0 <= FEWSHOT["n"] <= len(FEWSHOT_EXAMPLES)
    assert isinstance(FEWSHOT["enabled"], bool) and EVIDENCE_LOSS_WEIGHT >= 0
    assert RANKING["initial_half_gap"] > 0 and RANKING["side_presence_weight"] >= 0
    assert TRAIN["epochs"] > 0 and TRAIN["batch_size"] > 0 and TRAIN["gradient_accumulation"] > 0
    assert TRAIN["lm_chunk_tokens"] > 0 and 0 <= TRAIN["warmup_ratio"] < 1
    assert MAX_INPUT_TOKENS > 0 and MAX_TRAIN_TOKENS >= MAX_INPUT_TOKENS
    assert EVAL["batch_size"] > 0 and EVAL["generate_evidence_pairs"] >= 0
    # Resolve the two Kaggle mount conventions, without downloading/changing inputs.
    root = Path('/kaggle/input'); dp = Path(DATASET_PATH); tp = Path(TEACHER_FULL_PATH)
    if not dp.exists() and root.is_dir():
        candidates = [p for p in root.rglob(dp.name) if p.is_dir()]
        if len(candidates) == 1: dp = candidates[0]
    if not tp.is_file() and root.is_dir():
        candidates = [p for p in root.rglob(tp.name) if p.is_file()]
        if len(candidates) == 1: tp = candidates[0]
    if not dp.exists() or not tp.is_file():
        raise FileNotFoundError(f'Attach data-training và GPT0611-k5gated: {dp}; {tp}')
    for example in FEWSHOT_EXAMPLES:
        if set(example['evidence']) != set(ASPECT_ORDER) or set(example['scores']) != set(ASPECT_ORDER):
            raise ValueError('Few-shot requires all four aspects, including NONE for absent evidence.')
        for a in ASPECT_ORDER:
            ev = example['evidence'][a]; score = example['scores'][a]
            if ev == 'NONE':
                if score is not None: raise ValueError('Absent few-shot aspect must use score=None.')
            elif not isinstance(score, (float, int)) or not math.isfinite(score):
                raise ValueError('Manual example score must be finite.')
            elif sum(len(c.split()) for c in ev.split(';')) > MAX_EVIDENCE_WORDS:
                raise ValueError('Few-shot evidence exceeds configured word cap.')
            elif any(not evidence_chunk_is_grounded(c.strip(), example['review']) for c in ev.split(';')):
                raise ValueError('Few-shot evidence must be grounded in its synthetic review.')
    cfg = {
        'version': STUDENT_VERSION, 'student_model': STUDENT_MODEL, 'num_gpus': NUM_GPUS,
        'quant_4bit': QUANT_4BIT, 'dataset_path': str(dp), 'teacher_path': str(tp),
        'output_dir': str(Path(OUTPUT_DIR)/'smoke31') if SMOKE['enabled'] else OUTPUT_DIR,
        'gold_k5_mention_gating': GOLD_K5_MENTION_GATING, 'seed': SEED, 'run_test': RUN_TEST,
        'fewshot': dict(FEWSHOT), 'fewshot_examples': FEWSHOT_EXAMPLES,
        'evidence_loss_weight': EVIDENCE_LOSS_WEIGHT, 'ranking': dict(RANKING),
        'train': dict(TRAIN), 'eval': dict(EVAL), 'data_limits': dict(DATA_LIMITS),
        'max_input_tokens': MAX_INPUT_TOKENS, 'max_train_tokens': MAX_TRAIN_TOKENS,
        'system_prompt': V10_SYSTEM,
        'source_sha256': hashlib.sha256((WORKER_CELLS['adapters'] + WORKER_CELLS['runtime']).encode()).hexdigest(),
        'teacher_contract': {'version': TEACHER_DATA_VERSION, 'max_words': MAX_EVIDENCE_WORDS,
                            'high_max_words': HIGH_PRIORITY_MAX_EVIDENCE_WORDS,
                            'low_policy': LOW_PRIORITY_VALIDATION_POLICY},
    }
    if SMOKE['enabled']:
        cfg['train']['epochs'] = 1
        cfg['data_limits'].update(train=SMOKE['train_pairs'], val=SMOKE['val_pairs'])
        cfg['run_test'] = False
    reference = json.loads(Path(SELECTION_MANIFEST_PATH).read_text()) if SELECTION_MANIFEST_PATH else FIXED_SELECTION_REFERENCE
    return cfg, reference
remember_worker_cell('runtime')
'''

LAUNCH = '''# Each DDP rank owns a full shared Qwen and processes both reviews of its pair.
import subprocess, sys
from pathlib import Path
roles = ['settings', 'prompts', 'dependencies', 'adapters', 'runtime']
assert all(role in WORKER_CELLS for role in roles), 'Run All từ đầu.'
root = Path(OUTPUT_DIR)/'smoke31' if SMOKE['enabled'] else Path(OUTPUT_DIR)
root.mkdir(parents=True, exist_ok=True)
worker = root/'student_v10_worker.py'
source = (chr(10)*2).join(WORKER_CELLS[role] for role in roles)
# Workers need the captured source for provenance but must not use IPython history.
source += chr(10) + 'WORKER_CELLS = ' + repr(dict(WORKER_CELLS)) + chr(10)
source += chr(10).join(["if __name__ == '__main__':", '    cfg, reference = v10_config()',
                       '    v10_worker(cfg, reference)', ''])
compile(source, str(worker), 'exec')
worker.write_text(source)
command = [sys.executable, '-u', '-m', 'torch.distributed.run', '--standalone',
           f'--nproc_per_node={NUM_GPUS}', str(worker)]
print('V10: two review branches per pair, DDP world_size=', NUM_GPUS, '| artifacts:', root, flush=True)
with (root/'run.log').open('a') as log:
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, env=dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='2')) as process:
        for line in process.stdout:
            print(line, end='', flush=True); log.write(line); log.flush()
        code = process.wait()
if code: raise RuntimeError(f'V10 worker failed ({code}); xem {root / "run.log"}.')
print('V10 completed; best validation checkpoint, metrics and audit saved.', flush=True)
'''


def cell(kind, source):
    c = {'cell_type': kind, 'metadata': {}, 'source': source.splitlines(keepends=True)}
    if kind == 'code': c.update(outputs=[], execution_count=None)
    return c


def build():
    parent = json.loads(PARENT.read_text())
    classifier = (HERE/'student_evidence_classifier.py').read_text()
    helpers = {'digest', 'file_sha', 'dump_json', 'dump_jsonl', 'seeded',
               'infer_gold_k5_review_mentions', 'apply_gold_k5_gating_track_b', 'prepare_data',
               'compute_dtype', 'epoch_slots', 'accumulation_windows', 'distributed_context',
               'sync', 'gather', 'unwrapped', 'autocast_context', 'log1mexp'}
    tree = ast.parse(classifier)
    selected = [ast.get_source_segment(classifier, n) for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name in helpers]
    if len(selected) != len(helpers): raise ValueError('Missing required unchanged SUDO helper.')
    # Preserve the source data mapping, validators and exact MISSING evaluator.
    adapter = ''.join(parent['cells'][8]['source'])
    dependencies = ''.join(parent['cells'][6]['source'])
    runtime = (HERE/'student_pairwise_v10.py').read_text() + '\n\n' + '\n\n'.join(selected) + '\n' + CONFIG
    nb = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': copy.deepcopy(parent['metadata']), 'cells': [
        cell('markdown', '# SUDO Student V10 — Pairwise Evidence + Rao–Kupper\n\n'
             'Two independent reviews → shared Qwen/LoRA → four scores and four evidence lines per review. '
             'Gold loss uses score differences; Teacher text supervises evidence only. '
             'Fixed 1660 High IDs, synthetic few-shot with manual reference scores; no Reader, RAG or Bridge.\n'),
        cell('markdown', '## 1. Settings — import, attach the two datasets, enable 2×T4 and Internet\n'),
        cell('code', SETTINGS), cell('markdown', '## 2. Single-review prompt and synthetic demonstrations\n'),
        cell('code', PROMPTS), cell('markdown', '## 3. Dependencies\n'), cell('code', dependencies),
        cell('markdown', '## 4. Existing SUDO preprocessing, Teacher importer and evaluator (unchanged)\n'),
        cell('code', adapter), cell('markdown', '## 5. Shared scorer, evidence CE, pair-level loss and DDP\n'),
        cell('code', runtime), cell('markdown', '## 6. Run\n\nLabels are evaluated with reviews only. '
             'Generated evidence is a separate qualitative artifact and does not change label metrics. '
             'No full training/GPU verification has been performed while building this notebook.\n'),
        cell('code', LAUNCH),
    ]}
    nb['metadata']['sudo_notebook_version'] = '10'
    nb['metadata']['sudo_experiment'] = {
        'family': 'PairwiseEvidence', 'version': '10', 'backbone': 'Qwen/Qwen3-1.7B',
        'supervision': 'GPT0611 K5-gated evidence; pairwise Gold labels',
        'labels': ['R1', 'R2', 'SAME', 'MISSING'],
        'runtime_sha256': hashlib.sha256(runtime.encode()).hexdigest(),
        'parent_adapter_sha256': hashlib.sha256(adapter.encode()).hexdigest(),
        'synthetic_demonstrations': True, 'fewshot_default': 2,
        'score_readout': 'prompt-only; before query Teacher evidence',
    }
    # Syntax checks are part of notebook construction, not execution of its cells/tests.
    for c in nb['cells']:
        if c['cell_type'] == 'code': ast.parse(''.join(c['source']))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    print(f'Built {OUTPUT} ({OUTPUT.stat().st_size:,} bytes); no tests/training executed.')


if __name__ == '__main__':
    build()
