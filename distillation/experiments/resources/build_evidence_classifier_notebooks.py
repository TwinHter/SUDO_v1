"""Build V8/V9 standalone notebooks; retain parent data adapter/validators/metrics."""
import ast
import copy
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent/'training'
PARENT = TRAINING/'student_v3/SUDO_Student_Rationale_V3_1_0.ipynb'
REFERENCE = (HERE.parent/'chatgpt_teacher_enhanced_2026-11-05/k5gated_upload/teacher_priority_selection_k5gated.json')
RUNTIME = HERE/'student_evidence_classifier.py'


def without_capture(source):
    return '\n'.join(line for line in source.splitlines() if not line.startswith('remember_worker_cell(')).strip()+'\n'


def settings(version, overrides=None):
    ov = dict(overrides or {})
    version_str = str(version)
    nullsink = version_str == '8.1'
    nullsink_rk = version_str == '8.2'
    ordinal_q = version_str == '9.1'
    raokupper_q = version_str == '9.2'
    pooling = version_str in ('8', '8.1', '8.2')
    vtag = version_str.replace('.', '_')
    out_slug = ov.get('out_slug') or (
                'nullsink_raokupper_pooling_gpt0611' if nullsink_rk else
                'nullsink_pooling_gpt0611' if nullsink else
                'evidence_pooling_gpt0611_audit2' if pooling else
                'feature_distill_raokupper_gpt0611' if raokupper_q else
                'feature_distill_ordinal_gpt0611' if ordinal_q else
                'feature_distill_gpt0611_audit2')
    epochs_val = int(ov.get('epochs', 3))
    lora_lr = ov.get('learning_rate', 2e-4)
    head_lr = ov.get('head_learning_rate', 5e-4)
    verb_lr = ov.get('verbalizer_learning_rate', 1e-4)
    thresh_lr = ov.get('threshold_learning_rate', 1e-2)
    ord_lam = ov.get('ordinal_lambda', 0.25)
    side_pres_lam = ov.get('side_presence_lambda', 0.25)
    seed_val = int(ov.get('seed', 42))
    options = ('''VARIANTS = ["A1"]  # A0: Gold-only (Null-Sink + Rao-Kupper); A1: GPT span + NONE-side guide + Rao-Kupper; A2: random-span control
GUIDE = {"dimension": 128, "tau": 0.3, "lambda": 1.0, "presence_lambda": 0.25}
''' if (nullsink or nullsink_rk) else '''VARIANTS = ["A1"]  # A0: Gold-only; A1: GPT guidance; A2: random-span control
GUIDE = {"dimension": 128, "tau": 0.3, "lambda": 1.0}
''' if pooling else f'''VARIANTS = ["{"B2" if (ordinal_q or raokupper_q) else "B1"}"]  # B0: Gold-only; B1: no-evidence Reader KD; B2: GPT-evidence Reader KD
STAGES = ["reader", "cache", "student"]  # Chạy tuần tự; có thể chạy từng stage.
FEATURE_KD = {{"dimension": 128, "beta": 1.0}}
KD_VALIDITY_POLICY = "all_selected"  # all_selected / non_none_only
READER_CHECKPOINT_POLICY = "best_validation"  # best_validation / last_epoch; validation reviews-only
READER_CHECKPOINT_PATHS = {{"B1": None, "B2": None}}  # None: selected Reader trong OUTPUT_DIR.
READER_PILOT = {{"enabled": False, "holdout_fraction": 0.2, "epochs": 1}}
''')
    extra_train = (
        f'"threshold_learning_rate": {thresh_lr}, "aux_cls_weight": 0.25, "ordinal_lambda": {ord_lam}, '
        '"swap_augmentation": True, "lora_soup": True,'
        if nullsink_rk else
        f'"threshold_learning_rate": {thresh_lr}, "aux_cls_weight": 0.25, "ordinal_lambda": {ord_lam}, '
        f'"side_presence_lambda": {side_pres_lam}, "swap_augmentation": True, "lora_soup": True,'
        if raokupper_q else
        f'"aux_cls_weight": 0.25, "ordinal_lambda": {ord_lam},' if ordinal_q else
        f'"aux_cls_weight": {0.25 if pooling else 0.0},'
    )
    code = f'''# Student V{version_str}: classification head, đủ 4 labels cùng lúc; không sinh evidence ở inference.
STUDENT_VERSION = "{version_str}"
STUDENT_MODEL = "Qwen/Qwen3-1.7B"
NUM_GPUS = 2
QUANT_4BIT = True
DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"
TEACHER_FULL_PATH = "/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated/teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl"
OUTPUT_DIR = "/kaggle/working/student_v{vtag}_{out_slug}_k5gated"
SELECTION_MANIFEST_PATH = None  # None dùng 1660 IDs/hash đã nhúng từ Rationale GPT audit; không chọn lại.
GOLD_K5_MENTION_GATING = True  # Step 2.0: loc 490 span bia (m_ia=0) va mask 653 nhan NONE gia (m_ia=1) tu do thi Gold K5.
{options}
TRAIN = {{
    "epochs": {epochs_val}, "learning_rate": {lora_lr}, "head_learning_rate": {head_lr}, "verbalizer_learning_rate": {verb_lr},
    {extra_train}
    "batch_size": 1, "gradient_accumulation": 4,  # Effective batch = 8 trên hai GPU
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "weight_decay": 0.01, "gradient_checkpointing": True,
    "warmup_ratio": 0.05, "max_grad_norm": 1.0, "logging_steps": 20,
}}
MAX_INPUT_TOKENS = 2048  # Full chat; vượt cap báo lỗi, không tự cắt reviews/evidence.
EVAL = {{"batch_size": 1, "print_samples": 2}}
RUN_TEST = True  # Chạy đủ Test bằng best Val checkpoint (chọn model theo Val).
CONTROL_RESULTS_PATHS = []  # Có thể attach folder/completed.json từ các control chạy riêng.
SMOKE = {{"enabled": False, "train_pairs": 31, "val_pairs": 8}}  # 1 epoch, OUTPUT_DIR/smoke31.
DATA_LIMITS = {{"train": None, "val": None, "test": None}}  # Chỉ đổi khi smoke; không dùng cho main runs.
SEED = {seed_val}
INSTALL_DEPS = True

# Contract/parser cũ; không phải knobs để thay Gold/evaluation.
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
WORKER_CELLS = {{}}
def remember_worker_cell(name):
    source = get_ipython().history_manager.input_hist_raw[-1]
    markers = (f"remember_worker_cell('{{name}}')", f'remember_worker_cell("{{name}}")')
    marker = next((m for m in markers if source.rstrip().endswith(m)), None)
    assert marker is not None, f"Không đọc được cell {{name}}; Run All từ đầu."
    WORKER_CELLS[name] = source[:source.rfind(marker)]

# Auto-resolve chuẩn mount Kaggle (/kaggle/input/datasets/... vs /kaggle/input/...) để 1-click Run All.
from pathlib import Path as _Path
def _resolve_kaggle_inputs(dataset_path, teacher_path):
    root = _Path('/kaggle/input')
    dp, tp = _Path(dataset_path), _Path(teacher_path)
    if not dp.exists() and root.is_dir():
        cands = [p for p in sorted(root.rglob(dp.name)) if p.is_dir()]
        if len(cands) != 1:
            cands = sorted({{p.parent for p in root.rglob('beer-com-reviews_train.csv')}})
        if len(cands) != 1:
            cands = sorted({{p.parent for p in root.rglob('train.csv')}})
        if len(cands) != 1:
            cands = sorted({{p.parent for p in root.rglob('dataset_dict.json')}})
        if len(cands) == 1:
            dp = cands[0]
    if not tp.is_file() and root.is_dir():
        cands = [p for p in sorted(root.rglob(tp.name)) if p.is_file()]
        if len(cands) == 1:
            tp = cands[0]
    if not dp.exists() or not tp.is_file():
        avail = sorted(str(p) for p in root.iterdir()) if root.is_dir() else []
        raise FileNotFoundError(f'Thiếu input Kaggle (dataset={{dp}}, teacher={{tp}}); /kaggle/input={{avail}}')
    if str(dp) != str(dataset_path) or str(tp) != str(teacher_path):
        print('AUTO-RESOLVED KAGGLE INPUTS:', dp, '|', tp, flush=True)
    return str(dp), str(tp)
DATASET_PATH, TEACHER_FULL_PATH = _resolve_kaggle_inputs(DATASET_PATH, TEACHER_FULL_PATH)
remember_worker_cell('settings')
'''
    if not pooling:
        block=re.search(r'^TRAIN = \{.*?^\}',code,re.M|re.S).group()
        code=code.replace(block,block.replace('TRAIN =','READER_TRAIN =',1)+'\n\n'+block.replace('TRAIN =','STUDENT_TRAIN =',1))
    return code


PROMPT = '''# Shared prompt: giữ nguyên định nghĩa labels/aspects; head nhận bốn query, không generate text.
CLASSIFIER_SYSTEM = (
    "You are an expert beer-review analyst comparing two reviews written by the same person.\\n"
    "Appearance: color, clarity, head/foam, lacing.\\n"
    "Aroma: smell, nose, aroma notes.\\n"
    "Palate: mouthfeel, body, carbonation, smoothness, texture.\\n"
    "Taste: flavor, sweetness, bitterness, aftertaste, finish.\\n"
    "R1: Review 1 is preferred. R2: Review 2 is preferred.\\n"
    "SAME: both contain aspect evidence without a clear preference.\\n"
    "MISSING: at least one review lacks sufficient aspect evidence.\\n"
    "Use explicit aspect-specific information; do not invent information or external beer knowledge.\\n"
    "Decide all four aspects using the four queries at the end."
)
remember_worker_cell('prompts')
'''


DRIVER = '''# Không load backbone trong notebook parent; torchrun sở hữu đúng một GPU/rank.
import subprocess, sys, json
from pathlib import Path
roles = ['settings', 'prompts', 'dependencies', 'adapters', 'runtime']
missing = [role for role in roles if role not in WORKER_CELLS]
assert not missing, f"Chạy lại các cell còn thiếu: {missing}"
root = Path(OUTPUT_DIR) / 'smoke31' if SMOKE['enabled'] else Path(OUTPUT_DIR)
root.mkdir(parents=True, exist_ok=True)
worker = root / 'student_worker.py'
worker_source = '\\n\\n'.join(WORKER_CELLS[role] for role in roles)
worker_source += "\\n\\nif __name__ == '__main__':\\n"
worker_source += "    cfg, reference = notebook_config()\\n    worker_main(cfg, reference, CLASSIFIER_SYSTEM)\\n"
compile(worker_source, str(worker), 'exec')
worker.write_text(worker_source)
command = [sys.executable, '-u', '-m', 'torch.distributed.run', '--standalone',
           f'--nproc_per_node={NUM_GPUS}', str(worker)]
print('Running:', ' '.join(command), flush=True)
print('Progress/loss/metrics/prompt samples hiển thị trực tiếp; artifacts:', root, flush=True)
environment = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='2')
with (root/'run.log').open('a') as log:
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1, env=environment) as process:
        for line in process.stdout:
            print(line, end='', flush=True)
            log.write(line)
            log.flush()
        code = process.wait()
if code:
    raise RuntimeError(f'Torchrun exited {code}; xem log phía trên và {root / "run.log"}.')
print('DONE. Selected checkpoint/policy trong completed.json; RUN_TEST=False không chạy test.')
'''


def build(write=True):
    parent = json.loads(PARENT.read_text())
    runtime = RUNTIME.read_text()
    runtime_hash = hashlib.sha256(runtime.encode()).hexdigest()
    selection = json.loads(REFERENCE.read_text())
    reference = {k: selection[k] for k in ('data_hash','teacher_sha256','selected_high_ids','selected_low_ids')}
    reference.update(source_run=REFERENCE.parent.name, selection_manifest_sha256=hashlib.sha256(REFERENCE.read_bytes()).hexdigest())
    # Dependency resolver includes the numpy-in-RAM fix from the current notebook.
    dependencies = ''.join(parent['cells'][6]['source']).split('import re,gc,json,math')[0]
    dependencies += "\nremember_worker_cell('dependencies')\n"
    data_source = ''.join(parent['cells'][8]['source'])
    data_nodes = ast.parse(data_source).body
    adapter = '\n'.join(ast.get_source_segment(data_source,n) for n in data_nodes
            if not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Call))
            and not (isinstance(n,ast.FunctionDef) and n.name=='configure_student_data'))+'\n'
    metric_source = without_capture(''.join(parent['cells'][10]['source']))
    teacher_source = ''.join(parent['cells'][16]['source'])
    teacher_nodes = ast.parse(teacher_source).body
    validators = '\n'.join(ast.get_source_segment(teacher_source,n) for n in teacher_nodes
                 if isinstance(n,ast.Assign) or (isinstance(n,ast.FunctionDef)
                     and n.name not in {'find_teacher_file','import_full_rationales','import_hard_rationales'}))+'\n'
    common = ('import math, re, gc, json, hashlib, random, time, unicodedata\n'
              'from pathlib import Path\nfrom collections import defaultdict\n'
              'import numpy as np\nimport pandas as pd\n'
              "required = {'reviewText_1','reviewText_2','appearance','aroma','palate','taste'}\n"
              'def signature(obj):\n'
              '    return hashlib.sha256(json.dumps(obj,sort_keys=True,default=str).encode()).hexdigest()[:16]\n'
              'def write_json(path,obj):\n'
              '    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)\n'
              '    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2))\n')
    adapter_source = common+adapter+'\n'+metric_source+'\n'+validators
    names=sorted({name for node in ast.parse(adapter_source).body
                  for name in ([node.name] if isinstance(node,(ast.FunctionDef,ast.ClassDef)) else
                     [target.id for target in node.targets if isinstance(target,ast.Name)] if isinstance(node,ast.Assign) else [])})
    adapter_source += '\nADAPTER_SOURCE_NAMES = '+repr(names)+'\n'
    adapter_source += '\nFIXED_SELECTION_REFERENCE = '+repr(reference)+'\n'
    adapter_source += "remember_worker_cell('adapters')\n"
    config = '''
def notebook_config():
    reference = (json.loads(Path(SELECTION_MANIFEST_PATH).read_text())
                 if SELECTION_MANIFEST_PATH else FIXED_SELECTION_REFERENCE)
    assert NUM_GPUS in (1,2) and isinstance(QUANT_4BIT,bool)
    assert MAX_INPUT_TOKENS > 0
    assert VARIANTS and len(set(VARIANTS)) == len(VARIANTS)
    cfg = {'version': STUDENT_VERSION, 'student_model': STUDENT_MODEL,
           'num_gpus': NUM_GPUS, 'quant_4bit': QUANT_4BIT,
           'dataset_path': DATASET_PATH, 'teacher_path': TEACHER_FULL_PATH,
           'output_dir': str(Path(OUTPUT_DIR)/'smoke31') if SMOKE['enabled'] else OUTPUT_DIR, 'variants': VARIANTS,
           'max_input_tokens': MAX_INPUT_TOKENS, 'eval': EVAL,
           'data_limits': dict(DATA_LIMITS), 'seed': SEED, 'run_test': RUN_TEST,
           'gold_k5_mention_gating': bool(GOLD_K5_MENTION_GATING),
           'control_results_paths': CONTROL_RESULTS_PATHS, 'smoke': SMOKE, 'require_adapter_source': True}
    if STUDENT_VERSION in ('8', '8.1', '8.2'):
        assert GUIDE['dimension'] > 0 and 0 < GUIDE['tau'] < 1 and GUIDE['lambda'] >= 0
        if STUDENT_VERSION == '8.2':
            assert GUIDE.get('presence_lambda', 0.0) >= 0
            cfg.update(family='pooling_nullsink_raokupper', dimension=GUIDE['dimension'], guide=GUIDE, train=dict(TRAIN))
        elif STUDENT_VERSION == '8.1':
            assert GUIDE.get('presence_lambda', 0.0) >= 0
            cfg.update(family='pooling_nullsink', dimension=GUIDE['dimension'], guide=GUIDE, train=dict(TRAIN))
        else:
            cfg.update(family='pooling', dimension=GUIDE['dimension'], guide=GUIDE, train=dict(TRAIN))
    else:
        assert FEATURE_KD['dimension'] > 0 and FEATURE_KD['beta'] >= 0
        assert set(STAGES) <= {'reader','cache','student'} and STAGES
        assert 0 < READER_PILOT['holdout_fraction'] < 1 and READER_PILOT['epochs'] > 0
        assert KD_VALIDITY_POLICY in {'all_selected','non_none_only'}
        assert READER_CHECKPOINT_POLICY in {'last_epoch','best_validation'}
        q_family = ('query_raokupper' if STUDENT_VERSION == '9.2' else
                    'query_ordinal' if STUDENT_VERSION == '9.1' else 'query')
        cfg.update(family=q_family, dimension=FEATURE_KD['dimension'], beta=FEATURE_KD['beta'],
                   stages=STAGES, pilot=READER_PILOT, reader_checkpoint_paths=READER_CHECKPOINT_PATHS,
                   reader_train=dict(READER_TRAIN), student_train=dict(STUDENT_TRAIN),
                   train=dict(STUDENT_TRAIN), kd_validity_policy=KD_VALIDITY_POLICY,
                   reader_checkpoint_policy=READER_CHECKPOINT_POLICY)
    for settings in ([cfg['train']] if STUDENT_VERSION in ('8', '8.1', '8.2') else [cfg['reader_train'],cfg['student_train']]):
        assert settings['epochs']>0 and settings['batch_size']>0 and settings['gradient_accumulation']>0
        if SMOKE['enabled']:settings['epochs']=1
    if SMOKE['enabled']:
        cfg['data_limits'].update(train=SMOKE['train_pairs'],val=SMOKE['val_pairs'])
        cfg['train']['epochs']=1
    return cfg, reference
remember_worker_cell('runtime')
'''
    built = []
    for version, name, suffix, ov in [
        ('8','EvidencePooling','', None),
        ('8.1','EvidencePooling','', None),
        ('8.2','EvidencePooling','_NullSink_RaoKupper', None),
        ('9','FeatureDistill','', None),
        ('9.1','FeatureDistill','_Ordinal', None),
        ('9.2','FeatureDistill','_RaoKupper', None),
        ('9.2','FeatureDistill','_RaoKupper_4ep_ord05', {
            'out_slug': 'feature_distill_raokupper_4ep_ord05',
            'epochs': 4, 'learning_rate': 1.5e-4, 'head_learning_rate': 8e-4,
            'threshold_learning_rate': 5e-3, 'ordinal_lambda': 0.50, 'side_presence_lambda': 0.25,
        }),
    ]:
        vtag = str(version).replace('.', '_')
        title_tag = (' (Null-Sink + Rao-Kupper + Swap + Soup)' if version == '8.2' else
                     ' (4ep, ord=0.50, head_lr=8e-4, thresh_lr=5e-3)' if suffix == '_RaoKupper_4ep_ord05' else
                     ' (Step 2.1: Rao-Kupper + Bounded BTD + Gold-K5 Presence + Swap + Soup)' if version == '9.2' else
                     ' (CORAL Ordinal)' if suffix else '')
        description = (
            'V8.2 (nâng cấp nhánh Pooling trên nền dữ liệu -k5gated): kết hợp Null-Sink Attention Pooling + Conjunctive Unary Presence '
            '(P(MISSING)=1-p1*p2) của V8.1 với đầu ra Rao-Kupper BTD (ngưỡng hòa delta_0=1.15, param group lr=1e-2/wd=0 + phần dư tie_delta bị chặn), '
            'Swap Augmentation 50/50 đồng bộ cả review/gold/evidence spans, và Intra-run LoRA+Head Soup (e2.0, e2.5, e3.0).'
            if version == '8.2' else
            'V8.1: một Qwen forward → Null-Sink Attention Pooling + Conjunctive Unary Presence (P(MISSING)=1-p1*p2) → [B,4,4]. '
            'Giám sát đồng thời 9.695 phía evidence dương (hinge + presence) và 3.483 phía Teacher NONE (null-sink abstention). '
            'A0/A1/A2 giữ kiến trúc, selected IDs và Gold budget.'
            if version == '8.1' else
            'V8: một Qwen forward → aspect/review pooling → [B,4,4]. '
            'A0/A1/A2 giữ kiến trúc, selected IDs và Gold budget; Teacher mask chỉ tính auxiliary loss.'
            if version == '8' else
            'V9.2 (Bước 2.1 Flagship trên nền dữ liệu -k5gated): nâng cấp V9.1 bằng RaoKupperBTDQueryHead '
            '(ngưỡng hòa delta_0=1.15 riêng từng aspect với param group lr=1e-2, wd=0 + phần dư BTD bị chặn delta_a(x)), '
            'giám sát presence cấp review từ đồ thị Gold-K5 kèm bù co tích số xác suất (pres_offset), '
            'Swap Augmentation 50/50 đồng bộ cả Reader/Cache/Student, và Intra-run LoRA+Head Soup (e2.0, e2.5, e3.0).'
            if version == '9.2' else
            'V9.1 Ordinal: nâng cấp trực tiếp từ V9 B2 (Test 0.6842, SAME gap 0.084). '
            'Thay lớp Linear(128,4) phẳng bằng OrdinalQueryHead (Factored Presence + CORAL rank-consistent ordinal R2 < SAME < R1; Cao et al., 2020) '
            'kèm aux_cls_weight=0.25 và ordinal_lambda=0.25 cho cả Reader và Student.'
            if version == '9.1' else
            'V9: Reader training → frozen feature cache → reviews-only Student. '
            'B0/B1/B2 cùng Student initialization và Gold budget. So B2/B1 để kiểm contribution của evidence.')
        cells=[]
        def add(kind, text, role=None):
            cell={'cell_type':kind,'metadata':{},'source':text.splitlines(keepends=True)}
            if kind=='code':cell.update(execution_count=None,outputs=[])
            if role:cell['metadata']['sudo_role']=role
            cells.append(cell)
        def_variant = 'A1' if str(version).startswith('8') else ('B2' if version in ('9.1', '9.2') else 'B1')
        add('markdown',f'# SUDO Student {name} V{version}{title_tag}\n\n{description}\n\n'
            'Standalone Kaggle: attach `nhphuoc/data-training` + `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated`, '
            'bật Internet/2×T4, Run All. '
            f'Default chạy một variant (`{def_variant}`) và `RUN_TEST=True` (chọn checkpoint theo Validation, chạy đủ Test ở cuối).\n')
        for title,role,source in [('0. Settings','settings',settings(version, ov)),
                                  ('1. System prompt','prompts',PROMPT),
                                  ('2. Dependencies','dependencies',dependencies),
                                  ('3. Existing data/parser/evaluator + fixed IDs','adapters',adapter_source),
                                  ('4. Model, alignment, loss, DDP và cache','runtime',
                                   runtime+'\n'+config)]:
            add('markdown','## '+title+'\n')
            add('code',source,role)
        add('markdown','## 5. Chạy\n\nTiến trình train có tqdm; mỗi epoch in loss, validation tổng/per-aspect/per-class và 1–2 predictions kèm prompt. '
            'RUN_TEST=True mặc định (chọn best Val checkpoint rồi chấm Test 1 lần). Checkpoint gồm LoRA + custom head; không tương thích trực tiếp adapter generative V3.\n')
        add('code',DRIVER,'driver')
        for i,c in enumerate(cells):
            if c['cell_type']=='code':compile(''.join(c['source']),f'v{version}:{i}','exec')
        notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
                  'language_info':{'name':'python'},'sudo_notebook_version':str(version),
                  'sudo_experiment':{'family':name,'version':str(version),'supervision':'GPT0611 evidence',
                     'labels':['R1','R2','SAME','MISSING'],
                     'runtime_sha256':runtime_hash,'parent_adapter_sha256':hashlib.sha256(PARENT.read_bytes()).hexdigest(),
                     'fixed_selection_manifest_sha256':reference['selection_manifest_sha256']}},
                  'nbformat':4,'nbformat_minor':4}
        major=str(version).split('.')[0]
        path=TRAINING/f'student_v{major}'/f'SUDO_Student_{name}_V{vtag}{suffix}.ipynb'
        if write:
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
        built.append((path,notebook))
    return built


if __name__=='__main__':
    for path,_ in build():
        print(path)
