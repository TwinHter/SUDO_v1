"""Build the standalone original-objective V7.1 notebook for Colab Qwen.

Only emits/compiles the new notebook. Does not import its runtime or run tests.
"""
import ast
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'training/student_v7/SUDO_Student_EvidenceFirst_V7_1.ipynb'
OUTPUT = BASE.with_name('SUDO_Student_EvidenceFirst_V7_1_Large_Colab.ipynb')


def without_capture(text):
    return re.sub(r"\nremember_worker_cell\(['\"][^'\"]+['\"]\)\s*$", '', text).strip() + '\n'


def definitions(source, names, constants=()):
    parts = []
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            parts.append(ast.get_source_segment(source, node))
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in constants:
            parts.append(ast.get_source_segment(source, node))
    return '\n\n'.join(parts) + '\n'


SETTINGS = '''# V7.1 Large Colab — original section-CE, Drive resume + supervision audit.
STUDENT_VERSION = "7.1-large-colab-r2"
STUDENT_MODEL = "Qwen/Qwen3-4B"  # @param ["Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B"]
MODEL_REVISION = None  # Resolve once to an exact Hub commit and record it.
NUM_GPUS = 1
SEED = 42
INSTALL_DEPS = True

GOLD_DATASET = "nhphuoc/data-training"
TEACHER_DATASET = "nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated"
TEACHER_FILENAME = "teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl"
EXPECTED_TEACHER_SHA256 = "0008b038a48d0181c3bbd2c396e6d8c466b5b9139ae5be85b7945dfba286ba71"
DATASET_PATH = None       # None: download the configured Kaggle Gold dataset.
TEACHER_FULL_PATH = None  # None: download the configured Kaggle Teacher dataset.
EVIDENCE_PAIRS = 1200  # Match the original best V7.1 quota, not Clean's 1660.
DRIVE_ROOT = "/content/drive/MyDrive/SUDO"
RUN_NAME = "v71_" + STUDENT_MODEL.rsplit("/", 1)[-1].lower() + f"_gpt0611_k{EVIDENCE_PAIRS}_seed{SEED}"
OUTPUT_DIR = DRIVE_ROOT + "/student_v7/" + RUN_NAME
# Stage-2 continuation (e.g., epoch 3 -> 5): set a new RUN_NAME (append "_cont_e3_to_e5"),
# INIT_ADAPTER_PATH = ".../checkpoints/epoch_3", START_EPOCH_OFFSET = 3,
# TRAIN["epochs"] = 2, TRAIN["learning_rate"] = 5e-5, TRAIN["warmup_ratio"] = 0.05.
INIT_ADAPTER_PATH = None  # Optional Drive dir of saved epoch adapter (e.g. ".../checkpoints/epoch_3") for continuation.
START_EPOCH_OFFSET = 0    # Set to 3 when continuing from epoch 3 so epoch shuffle uses SEED+4, SEED+5.
LOCAL_WORK_DIR = "/content/sudo_v71_work"  # Fast transient staging; committed checkpoints are on Drive.
SELECTION_MANIFEST_PATH = None  # Shared, model-independent selection cache under DRIVE_ROOT/selections.
CHECKPOINT = {"every_updates": 100, "every_minutes": 15, "keep_resume": 2}

EVIDENCE_BALANCE = {"max_gap": 0.05}
EVIDENCE_LOSS_WEIGHT = 1.0
TRAIN = {
    "epochs": 3, "learning_rate": 2e-4,
    "batch_size": 1, "gradient_accumulation": 8,  # Effective original-pair batch8 on ONE GPU.
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "weight_decay": 0.01, "max_grad_norm": 1.0,
    "warmup_ratio": 0.0,  # Preserve original V7.1 zero-warmup schedule for this first larger-model run.
    "max_input_tokens": 2048, "max_train_tokens": 2560, "max_review_chars": None,
    "logging_steps": 20,
}
# Keep eight original pairs/update when changing train batch from 1 to 2.
TRAIN["gradient_accumulation"] = 8 // TRAIN["batch_size"]
EVAL = {"batch_size": 2, "max_new_tokens": 384, "save_every_pairs": 20}
PREPARE_ONLY = False  # Data/tokenizer preflight only; no Student weights.
RUN_TEST = True

# Fixed inherited Teacher/evaluation contract, not additional learning objectives.
ACTIVE_LABEL_FORMAT = "semantic"
TEACHER_CONDITION = "gold"
TEACHER_SUPERVISION = "evidence"
TEACHER_DATA_VERSION = 4
MAX_EVIDENCE_WORDS = 14
HIGH_PRIORITY_MAX_EVIDENCE_WORDS = 12
TEACHER_PRIORITY_POLICY = "balanced_high_preference_v1"
LOW_PRIORITY_VALIDATION_POLICY = "token_grounded_noncontiguous_balanced_v1"
import os
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
'''

DEPENDENCIES = '''# Run in a fresh Colab GPU runtime. No Torch/CUDA/numpy replacement.
import sys
import subprocess
from importlib.metadata import version, PackageNotFoundError
from packaging.specifiers import SpecifierSet
requirements = {
    "transformers": "==4.56.2", "accelerate": "==1.10.1", "peft": "==0.17.1",
    "datasets": ">=3,<5", "bitsandbytes": ">=0.46.1,<1", "scipy": ">=1.13,<2",
    "kagglehub": ">=0.3,<1",
}
missing = []
for package, spec in requirements.items():
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = None
    if installed is None or installed not in SpecifierSet(spec):
        missing.append(package + spec)
if missing:
    if not INSTALL_DEPS:
        raise RuntimeError("Required: " + ", ".join(missing))
    loaded = [p for p in ("transformers", "accelerate", "peft", "datasets", "bitsandbytes")
              if p in sys.modules]
    print("Installing:", missing)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
    changed_stack = any(r.split("=")[0].split(">")[0].split("<")[0] in
                        {"transformers", "accelerate", "peft", "datasets", "bitsandbytes"}
                        for r in missing)
    if loaded and changed_stack:
        raise RuntimeError("Updated a loaded Hugging Face stack: restart runtime, then Run All. Loaded: " + ", ".join(loaded))
for package, spec in requirements.items():
    if version(package) not in SpecifierSet(spec):
        raise RuntimeError(f"Dependency mismatch: {package}{spec}")
print("Dependencies ready. numpy already imported by Colab is not itself a restart condition.")
'''


MANUAL_CHAT_TEACHER_PATCH = '''
def is_complete_manual_chat_evidence(rec):
    # Chat downloads expose no provider EOS. Verify structure; do not invent it.
    if not (rec.get('teacher_provider') == 'chatgpt_chat' and rec.get('generation_transport') == 'manual_chat'
            and rec.get('completion_check') == 'manual_format_complete_v1' and rec.get('finish_reason') is None):
        return False
    lines = str(rec.get('raw_output', '')).splitlines()
    if len(lines) != len(ASPECTS):
        return False
    parsed = {}
    for aspect, line in zip(ASPECTS, lines):
        match = re.fullmatch(re.escape(aspect) + r': Review 1: (.*?) \\| Review 2: (.*)', line)
        if not match:
            return False
        parsed[aspect] = {'review_1': match.group(1), 'review_2': match.group(2)}
    return parsed == rec.get('rationale')


def v4_validated_supervision(rec, row):
    if rec.get('id') != row['id'] or rec.get('sample_hash') != row['sample_hash']:
        return (None, 'id/sample_hash mismatch')
    if rec.get('label_format') != ACTIVE_LABEL_FORMAT:
        return (None, 'label format mismatch')
    if rec.get('teacher_condition') != TEACHER_CONDITION:
        return (None, 'teacher condition mismatch')
    if rec.get('teacher_supervision') != TEACHER_SUPERVISION:
        return (None, 'teacher supervision mismatch')
    if rec.get('rationale_contract') != RATIONALE_CONTRACT:
        return (None, 'contract mismatch')
    if TEACHER_CONDITION == 'gold' and rec.get('gold') != row['gold']:
        return (None, 'gold mismatch')
    manual_chat = is_complete_manual_chat_evidence(rec)
    if rec.get('quality_status') != 'accepted' or (not manual_chat and rec.get('finish_reason') != 'eos'):
        return (None, 'quality/EOS failure')
    expected_policy = 'format_eos_multispan_token_grounded_v5' if TEACHER_SUPERVISION == 'evidence' else 'format_eos_explanation_v2'
    if manual_chat:
        expected_policy = 'format_manual_multispan_token_grounded_v1'
    if rec.get('quality_check') != expected_policy:
        return (None, 'quality policy mismatch')
    value = rec.get('rationale') or rec.get('supervision')
    if not isinstance(value, dict) or set(value) != set(ASPECTS):
        return (None, 'aspect structure mismatch')
    if TEACHER_SUPERVISION != 'evidence':
        return (value, None)
    presence_policy = rec.get('evidence_presence_policy', 'gold_aligned_v1')
    if manual_chat and presence_policy not in {'gold_aligned_v1', 'independent_reviews_v1'}:
        return (None, 'unsupported manual-chat evidence presence policy')
    independent_reviews = manual_chat and presence_policy == 'independent_reviews_v1'
    normalized = {}
    for aspect in ASPECTS:
        if not isinstance(value[aspect], dict) or set(value[aspect]) != {'review_1', 'review_2'}:
            return (None, f'{aspect}: evidence structure')
        side_1, problem = v4_canonical_evidence_side(value[aspect]['review_1'], row['reviewText_1'])
        if problem:
            return (None, f'{aspect}/review_1: {problem}')
        side_2, problem = v4_canonical_evidence_side(value[aspect]['review_2'], row['reviewText_2'])
        if problem:
            return (None, f'{aspect}/review_2: {problem}')
        none_flags = [side_1 == 'NONE', side_2 == 'NONE']
        relation = gold_relation(row['gold'], aspect)
        if not independent_reviews and relation in {'MISSING', 'NULL'} and (not any(none_flags)):
            return (None, f'{aspect}: MISSING requires at least one NONE')
        if not independent_reviews and relation not in {None, 'MISSING', 'NULL'} and any(none_flags):
            return (None, f'{aspect}: non-MISSING requires evidence on both sides')
        normalized[aspect] = {'review_1': side_1, 'review_2': side_2}
    return (normalized, None)


def v4_teacher_priority(rec, row, normalized):
    declared = rec.get('quality_priority')
    if declared not in {None, 'high', 'low'}:
        return (None, None, 'invalid quality priority')
    if is_complete_manual_chat_evidence(rec) and rec.get('priority_policy') == 'teacher_declared_v1':
        if declared not in {'high', 'low'}:
            return (None, None, 'missing declared Teacher priority')
        return (declared, rec.get('priority_reasons') or ['teacher_declared_' + declared], None)
    if TEACHER_SUPERVISION != 'evidence':
        priority = 'low' if declared == 'low' else 'high'
        reasons = rec.get('priority_reasons') or (['declared_low_priority'] if priority == 'low' else ['passes_native_validator'])
        return (priority, reasons, None)
    inferred = v4_inferred_v3_priority_reasons(rec, row, normalized)
    priority = 'low' if declared == 'low' or inferred else 'high'
    if priority == 'high':
        return ('high', ['passes_v3_strict'], None)
    reasons = set(rec.get('priority_reasons') or []) | set(inferred)
    reasons.discard('passes_v3_strict')
    return ('low', sorted(reasons or {'declared_low_priority'}), None)
'''


def build():
    base = json.loads(BASE.read_text())
    sources = {}
    for cell in base['cells']:
        if cell['cell_type'] != 'code':
            continue
        s = ''.join(cell['source'])
        match = re.search(r"remember_worker_cell\(['\"]([^'\"]+)['\"]\)\s*$", s)
        if match:
            sources[match[1]] = without_capture(s)
        if 'def balanced_evidence_ids(' in s:
            sources['balance'] = definitions(s, {'balanced_evidence_ids', 'format_aux'})
    data = definitions(sources['data'], {'numeric_gold', 'render_label', 'gold_line', 'shorten_review', 'make_row'},
                       {'ASPECTS', 'NUM_TO_SEM'})
    data += "\nrequired = {'reviewText_1', 'reviewText_2', *ASPECTS}\n"
    metrics = definitions(sources['metrics'], {'configure_student_metrics', 'parse_labels', 'prf', 'score_predictions'},
                          {'CLASSES', 'SEM_TO_NUM', 'SEM_RE', 'NUM_RE'})
    metrics += '\nconfigure_student_metrics()\n'
    helpers = (sources['teacher_data'] + '\n' + MANUAL_CHAT_TEACHER_PATCH.strip() + '\n\n'
               + sources['balance'] + '\n' + definitions(
                   sources['student_functions'], {'extract_final_labels', 'evidence_layout_valid'}))
    runtime = (HERE / 'student_evidence_first_colab.py').read_text()
    resume = (HERE / 'student_evidence_first_colab_resume.py').read_text()
    sections = [('settings', SETTINGS), ('dependencies', DEPENDENCIES), ('runtime', runtime),
                ('prompts', sources['prompts']), ('data', data), ('metrics', metrics), ('helpers', helpers),
                ('resume_audit', resume)]
    hashes = {name: hashlib.sha256(s.encode()).hexdigest() for name, s in sections if name != 'settings'}
    training_core = definitions(resume, {'response_forward', 'train_colab'})
    hashes['training_core'] = hashlib.sha256(training_core.encode()).hexdigest()
    intro = '''# SUDO — Evidence-First V7.1 Colab: persistent Drive resume + audit

Based on **original V7.1 section CE**, not V7.1 Clean. Select one model in Settings;
the same notebook supports the original dense Qwen3-1.7B/4B/8B on **one A100/L4**.

- Run All in a fresh Colab GPU runtime. Downloads `nhphuoc/data-training` and the exact
  GPT0611 K5-gated dataset from Kaggle. For a private resource, set Colab Secret
  `KAGGLE_API_TOKEN` and grant notebook access, or use existing Kaggle credentials.
  No credential is embedded or printed. Network/access errors are not authentication guarantees.
- Mount Google Drive when prompted. All checkpoints, best model and committed audits are
  saved under `/content/drive/MyDrive/SUDO/student_v7/<RUN_NAME>`. No ephemeral-only checkpoint fallback.
- 3,320 original pairs/epoch, K1200 balanced evidence pairs, three epochs, 415 attempted
  optimizer updates/epoch. Train batch1 (optional2), derived accumulation8 (or4): effective pair batch8.
  Eval batch2 (optional1); no automatic large-batch increase.
- Selected target: `4 evidence lines → <LABELS> → 4 semantic labels`. Nonselected target:
  labels only. Full reviews are always the Student input. No Teacher query evidence/Gold at val/test.
- Validation/test generate **Student evidence and labels**, greedy, thinking off. Original
  semantic tokenizer and LM head, ordinary label CE + 1.0×evidence CE; no new label tokens,
  decision margin, aspect reweighting, swap, Sym-TTA, soup or Bridge.
- Target-only vocab logits, FP32 CE chunks, gradient checkpointing, NF4 double quantization;
  native BF16 on A100/L4 and scaled FP16 fallback. This is not a measured VRAM/time guarantee.
- Preflight checks full train and val/test prompt lengths before weights. Fails on overflow,
  dataset/hash mismatch or changed run identity; never truncates reviews or silently shrinks K.
- Full resume state every100 updates or15min, plus epoch boundary; keep two rolling checkpoints.
  Run All restores latest adapter/optimizer/scheduler/scaler/RNG and skips committed pairs.
  Work since the last committed save can repeat after a hard interruption; no full-run silent restart.
- Validation at every completed epoch publishes the best adapter immediately. Best is selected
  by validation, while continuation uses LATEST full state. Interrupted evaluation resumes saved chunks.
- Pair/aspect label/evidence trajectories, selection/importer catalog, update/gradient/VRAM stats,
  raw evidence grounding/length audits and SAME confusion use existing forwards only.
- Epoch adapters are retained so evaluation settings can change **without retraining**.
  Export ZIP contains only validation-best adapter/tokenizer plus committed results/audit, not all epochs,
  rolling optimizer states or a merged 8B model. Local staging reduces Drive small-file I/O.

Generated notebook: standalone; do not upload repository Python helpers.
'''
    cells = [{'cell_type': 'markdown', 'metadata': {}, 'source': intro.splitlines(keepends=True)}]
    titles = {'settings': 'Settings', 'dependencies': 'Dependencies', 'runtime': 'Portable runtime',
              'prompts': 'Original V7.1 prompts', 'data': 'Gold adapter', 'metrics': 'Unchanged MISSING evaluator',
              'helpers': 'Inherited Teacher validator and balance selection',
              'resume_audit': 'Drive checkpoint/resume and supervision audit'}
    for name, source in sections:
        compile(source, f'{OUTPUT.name}:{name}', 'exec')
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': [f'## {titles[name]}\n']})
        cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                      'source': source.splitlines(keepends=True)})
    run = 'SOURCE_HASHES = ' + repr(hashes) + '\nrun_colab()\n'
    compile(run, f'{OUTPUT.name}:run', 'exec')
    compile('\n'.join(s for _, s in sections) + '\n' + run, OUTPUT.name, 'exec')
    cells += [{'cell_type': 'markdown', 'metadata': {}, 'source': ['## Run / reuse completed training\n']},
              {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': run.splitlines(keepends=True)}]
    for index, cell in enumerate(cells):
        cell['id'] = f'v71-colab-{index:02d}'
    nb = {'cells': cells, 'nbformat': 4, 'nbformat_minor': 5,
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                       'language_info': {'name': 'python'}, 'accelerator': 'GPU',
                       'colab': {'name': OUTPUT.name, 'provenance': []},
                       'sudo': {'version': '7.1-large-colab-r2', 'base_notebook': BASE.name,
                                'base_notebook_sha256': hashlib.sha256(BASE.read_bytes()).hexdigest(),
                                'source_hashes': hashes, 'build_only_no_training_or_tests': True}}}
    OUTPUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    print('Built and compiled only:', OUTPUT)


if __name__ == '__main__':
    build()
