"""Build standalone V5 RAG notebooks under distillation/experiments/training/student_v5/:

  1. SUDO_Student_RAG_V5_0_Latent_kNN.ipynb
     - Priority #1: 0h-train Latent-Space kNN-RAG (0 extra prompt tokens) over
       Track B checkpoints (V9, V9.1, V9.2, V8, V8.1), strictly evaluated via
       5-Fold Reviewer-Grouped OOF-CV on Val + 1,000x Reviewer-Clustered Bootstrap.
  2. SUDO_Student_RAG_V5_1_Compressed_Evidence.ipynb
     - Priority #2: Compressed Evidence-Only (~70-90 tokens/demo) + Reviewer-Diverse
       + Contrastive Boundary (SAME vs R1/R2) RAG built on the Gold-K5-gated Public
       dataset, paired with Demo Dropout 0.20, Swap Aug 50/50, Label Smoothing 0.05,
       and Intra-run LoRA Soup (e2.0, e2.5, e3.0).

No existing V3/V8/V9 notebook is modified or overwritten.
"""
import ast
import copy
import hashlib
import json
import pprint
from pathlib import Path

from build_localization_notebooks import (
    HERE,
    K5GATED_TEACHER_PATH,
    PARENT,
    REFERENCE,
    TRAINING,
    embedded_source,
    parent_sources,
)

V5_DIR = TRAINING / 'student_v5'


def build_v50_latent_knn(write=True):
    """Build standalone SUDO_Student_RAG_V5_0_Latent_kNN.ipynb (0h train, Eval-only)."""
    mod_src = embedded_source(HERE / 'rag_v5_latent_knn.py')
    mod_sha = hashlib.sha256(mod_src.encode()).hexdigest()

    intro = (
        '# SUDO RAG V5.0 — Latent-Space kNN-RAG (0h Train, 0 Extra Prompt Tokens)\n\n'
        'Ưu tiên #1 cho nhánh RAG: không nhét thêm văn bản vào prompt (tránh loãng attention như V3.4/V3.5), '
        'không tốn giờ train lại.\n\n'
        '- Trích vector đặc trưng 128 chiều $z_{i,a}$ của toàn bộ `3,320` cặp Train theo cả 2 chiều xuôi + đảo '
        '(`6,640` mục datastore đối xứng).\n'
        '- Hỗ trợ tự động mọi checkpoint Track B: `V9 B2`, `V9.1_Ordinal`, **`V9.2_RaoKupper`**, `V8`, `V8.1`.\n'
        '- Chấm điểm nghiêm ngặt bằng **5-Fold Reviewer-Grouped OOF-CV trên Validation (`420` cặp / `42` reviewers)** '
        '+ **1,000× Reviewer-Clustered Bootstrap** (`EVAL_TEST = False` mặc định).\n\n'
        '**Cách chạy trên Kaggle (2×T4, ~8–12 phút):**\n'
        '1. Attach `nguyentwinhter/track-1-data` (hoặc `nhphuoc/data-training` + output checkpoint `V9.2`).\n'
        '2. Bật GPU **T4 ×2** + **Internet**, bấm **Run All**.\n'
    )

    deps_cell = (
        'INSTALL_DEPS = True\n'
        'if INSTALL_DEPS:\n'
        '    import subprocess, sys\n'
        '    subprocess.check_call([\n'
        '        sys.executable, "-m", "pip", "install", "-q", "--upgrade",\n'
        '        "transformers==4.56.2", "peft==0.21.2", "bitsandbytes==0.50.2",\n'
        '        "accelerate==1.10.1", "datasets>=3.0,<5.0", "safetensors"\n'
        '    ])\n'
    )

    settings_cell = (
        '# V5.0 Latent-Space kNN-RAG Settings (Val-only default, 0h train)\n'
        'OUTPUT_DIR = "/kaggle/working/student_v5_0_latent_knn_rag"\n'
        'DATA_ROOT = None                  # None: tự tìm beer-com-reviews_*.csv hoặc dataset_dict.json trong /kaggle/input\n'
        'EXTRA_CHECKPOINT_PATHS = []       # Thêm đường dẫn folder checkpoint V9.2 nếu attach từ notebook output khác\n'
        'SELECTED_CHECKPOINTS = None       # None: chạy tất cả checkpoint Track B tìm thấy (hoặc list tên cụ thể, vd ["v9_b2", "v91_ord"])\n'
        'NUM_GPUS = 2\n'
        'BATCH_SIZE = 4\n'
        'EVAL_TEST = True                  # Chạy đủ Val OOF-CV + Test (policy chọn trên Val, không tune trên Test)\n'
        'N_FOLDS = 5                       # 5-Fold Reviewer-Grouped OOF-CV\n'
        'N_BOOT = 1000                     # 1,000x Paired Reviewer-Clustered Bootstrap\n'
        'SEED = 42\n'
    )

    module_cell = (
        mod_src + '\n'
        'V50_MODULE_SOURCE = ' + repr(mod_src) + '\n'
    )

    run_cell = (
        'V50_SUMMARY = run_v50_latent_knn_suite(\n'
        '    output_dir=OUTPUT_DIR,\n'
        '    data_root=DATA_ROOT,\n'
        '    extra_checkpoint_paths=EXTRA_CHECKPOINT_PATHS,\n'
        '    selected_checkpoints=SELECTED_CHECKPOINTS,\n'
        '    num_gpus=NUM_GPUS,\n'
        '    batch_size=BATCH_SIZE,\n'
        '    eval_test=EVAL_TEST,\n'
        '    n_folds=N_FOLDS,\n'
        '    n_boot=N_BOOT,\n'
        '    seed=SEED,\n'
        ')\n'
        'print("\\nSaved summary to:", f"{OUTPUT_DIR}/v50_latent_knn_summary.json")\n'
    )

    cells = []
    def add(kind, text):
        c = {'cell_type': kind, 'metadata': {}, 'source': text.splitlines(keepends=True)}
        if kind == 'code':
            c.update(execution_count=None, outputs=[])
        cells.append(c)

    add('markdown', intro)
    add('markdown', '## 0. Dependencies\n')
    add('code', deps_cell)
    add('markdown', '## 1. Settings\n')
    add('code', settings_cell)
    add('markdown', '## 2. Latent-Space kNN-RAG Runtime\n')
    add('code', module_cell)
    add('markdown', '## 3. Run Latent-Space kNN Evaluation (Val 5-Fold Reviewer OOF-CV)\n')
    add('code', run_cell)

    for idx, c in enumerate(cells):
        if c['cell_type'] == 'code':
            compile(''.join(c['source']), f'V5.0-cell{idx}', 'exec')

    nb = {
        'cells': cells,
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python'},
            'sudo_notebook_version': '5.0',
            'sudo_experiment': {
                'version': '5.0',
                'method': 'latent_space_knn_rag_0h_train',
                'module_sha256': mod_sha,
                'eval_test_default': False,
            },
        },
        'nbformat': 4,
        'nbformat_minor': 4,
    }
    path = V5_DIR / 'SUDO_Student_RAG_V5_0_Latent_kNN.ipynb'
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    return path, nb


def v51_settings_source(parent):
    source = parent
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    replacements = {
        'STUDENT_VERSION': repr('5.1'),
        'TEACHER_FULL_PATH': repr(K5GATED_TEACHER_PATH),
        'OUTPUT_DIR': repr('/kaggle/working/student_v5_1_rag_compressed_contrastive_k5gated'),
    }
    original_train = next(
        node.value for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == 'TRAIN'
    )
    train = ast.literal_eval(original_train)
    train['warmup_ratio'] = 0.03
    train['max_input_tokens'] = 4096
    train['max_train_tokens'] = 4608
    replacements['TRAIN'] = pprint.pformat(train, sort_dicts=False, width=100)
    for node in reversed(tree.body):
        if (isinstance(node, ast.Assign)
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in replacements):
            lines[node.lineno - 1:node.end_lineno] = [
                node.targets[0].id + ' = ' + replacements[node.targets[0].id] + '\n'
            ]
    source = ''.join(lines)
    source = source.replace(
        '# Rationale V3.1 — Qwen3-1.7B + Teacher GPT 06/11; preset K1660/weight1.',
        '# RAG V5.1 — Compressed Evidence-Only (-k5gated) + Contrastive Diversity + Swap Aug + LoRA Soup.',
    )
    source = source.replace(
        '# Giữ đủ 3.320 Gold pairs; 1.660 pairs (50%) có thêm evidence task.',
        '# Giữ nguyên selection manifest 1.660 pairs đã kiểm toán trên dataset -k5gated.',
    )
    source = source.replace(
        'EVIDENCE_PAIRS = 1660',
        '# Quota dưới đây chỉ là metadata V3.1; không chọn lại IDs.\nEVIDENCE_PAIRS = 1660',
    )
    source += '''
MODEL_REVISION = "main"  # Resolve thành commit SHA trước preflight; reuse SHA khi resume/completed.
RAG = {
    "n_fewshot": 2,                   # 2 demos nén (~70-90 tokens/demo; tổng prompt ~550 tokens)
    "eval_n_fewshot": None,           # None = giống n_fewshot; đặt 0 để test 0-shot từ cùng checkpoint
    "min_similarity": None,           # None = không lọc ngưỡng
    "similarity_mode": "csls",        # CSLS khử hubness (chỉ tính trên tập Train)
    "csls_k": 10,
    "top_k": 48,                      # Đủ rộng để luôn tìm được 2 demo khác reviewer & tương phản SAME vs R1/R2
    "orientation_align": True,        # Đảo R1<->R2 đồng bộ khi nhánh chéo thắng (tương thích Swap Aug)
    "compress_demos": True,           # Hướng #3: nén mỗi demo thành 4 dòng trích dẫn -k5gated + 4 nhãn vàng
    "distinct_reviewers": True,       # Hướng #4 (CEIL): cấm trùng profileName giữa các demo
    "contrastive_boundary": True,     # Hướng #4 (CEIL): ghép 1 demo chứa SAME + 1 demo chứa R1/R2
    "demo_dropout": 0.20,             # RAFT/RA-IT: bỏ demo ở 20% lượt train để chống lệch format demo vs query
    "retriever_model": "BAAI/bge-base-en-v1.5",
    "index_path": None,               # None: tự build sudo-rag-v51-index.json trong subprocess riêng (~10s trên T4)
}
LOCALIZATION = {"projection_dim": 128, "lambda_loc": 0.1, "rho": 0.1}
GOLD_K5_MENTION_GATING = True         # Bước 2.0: chạy trên dataset -k5gated + mask 653 nhãn NONE giả
SWAP_AUGMENTATION = True              # Bước 2.2: đảo đồng bộ Review 1 <-> Review 2 (50/50 mỗi epoch)
LABEL_SMOOTHING = 0.05                # Bước 2.2: làm mượt xác suất trên token nhãn
LORA_SOUP = True                      # Bước 2.2: trung bình trọng số LoRA+Head tại e2.0, e2.5, e3.0
SELECTION_MANIFEST_PATH = None        # None: dùng manifest -k5gated đã nhúng
SOURCE_SPANS_PATH = None              # None: build offline sidecar trước khi nạp Qwen weights
RESUME_CHECKPOINT_PATH = None
PREPARE_ONLY = False
MEMORY_SMOKE_ONLY = False
RUN_TEST = True                       # Chạy đủ Test bằng best Val checkpoint (chọn model theo Val).

# Auto-resolve chuẩn mount Kaggle (/kaggle/input/datasets/... vs /kaggle/input/...) để 1-click Run All.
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
'''
    return source


def build_v51_compressed_rag(write=True):
    """Build standalone SUDO_Student_RAG_V5_1_Compressed_Evidence.ipynb."""
    parent, sources = parent_sources()
    reference = json.loads(REFERENCE.read_text())
    spans = embedded_source(HERE / 'evidence_source_spans.py')
    rag_src = embedded_source(HERE / 'rag_v5_compressed.py')
    runtime = embedded_source(HERE / 'rationale_localization.py')

    helpers = sources['baseline_helpers']
    old_msg = "def messages(system, user): return [{'role':'system','content':system},{'role':'user','content':user}]"
    new_msg = "def messages(system, user): return rag_v35_messages(system, user)"
    if old_msg not in helpers:
        raise ValueError('Could not locate messages() definition in parent baseline_helpers.')
    helpers = helpers.replace(old_msg, new_msg, 1)

    parent_sha = hashlib.sha256(PARENT.read_bytes()).hexdigest()
    hashes = {
        name: hashlib.sha256(value.encode()).hexdigest()
        for name, value in [
            ('spans', spans),
            ('rag_v35', rag_src),
            ('localization', runtime),
            ('baseline_helpers', helpers),
            ('prompts', sources['prompts']),
            ('data', sources['data']),
            ('metrics', sources['metrics']),
            ('setup', sources['setup']),
        ]
    }

    nb = copy.deepcopy(parent)
    nb['metadata'].update(
        sudo_notebook_version='5.1',
        sudo_experiment={
            'version': '5.1',
            'parent': PARENT.name,
            'parent_sha256': parent_sha,
            'purpose': 'Compressed Evidence-Only (-k5gated) + Contrastive Diversity RAG + Swap Aug + LoRA Soup',
            'preset_defaults': {
                'n_fewshot': 2,
                'similarity_mode': 'csls',
                'compress_demos': True,
                'distinct_reviewers': True,
                'contrastive_boundary': True,
                'demo_dropout': 0.20,
                'lambda_loc': 0.1,
                'swap_augmentation': True,
                'label_smoothing': 0.05,
                'lora_soup': True,
            },
            'shared_source_hashes': hashes,
            'method': 'compressed_evidence_contrastive_rag_plus_localization',
        },
    )

    cell_sources = [
        ('settings', v51_settings_source(sources['settings'])),
        ('prompts', sources['prompts'] + "remember_worker_cell('prompts')\n"),
        ('setup', sources['setup'] + "remember_worker_cell('setup')\n"),
        ('data', sources['data'] + "remember_worker_cell('data')\n"),
        ('metrics', sources['metrics'] + "remember_worker_cell('metrics')\n"),
        ('rag_v35', rag_src + "remember_worker_cell('rag_v35')\n"),
        ('baseline_helpers', helpers +
            '\nREFERENCE_SELECTION = ' + repr(reference) + '\n' +
            'PARENT_NOTEBOOK_SHA256 = ' + repr(parent_sha) + '\n' +
            'LOCALIZATION_SOURCE_HASHES = ' + repr(hashes) + '\n' +
            "remember_worker_cell('baseline_helpers')\n"),
        ('source_spans', spans + "remember_worker_cell('source_spans')\n"),
        ('localization', runtime + "remember_worker_cell('localization')\n"),
    ]

    nb['cells'] = [{
        'cell_type': 'markdown',
        'metadata': {},
        'source': [
            '# SUDO Student RAG V5.1 — Compressed Evidence-Only + Contrastive Diversity (-k5gated)\n\n',
            'Ưu tiên #2 cho nhánh RAG (hướng #3 + #4 trên nền dữ liệu public `-k5gated`):\n',
            '- **Nén demo `~4×`** (~70–90 tokens/demo thay vì ~350 tokens) dùng trực tiếp 4 dòng bằng chứng sạch `-k5gated` + 4 nhãn vàng.\n',
            '- **Chặn trùng `profileName`** giữa các demo & **tương phản biên** (1 demo chứa `SAME` + 1 demo chứa `R1/R2`).\n',
            '- **CSLS + Orientation Align** tương thích hoàn toàn với **Swap Augmentation 50/50** + **Demo Dropout `0.20`**.\n',
            '- Kèm **Label Smoothing `0.05`** + **Intra-run LoRA Soup (`e2.0, e2.5, e3.0`)** + 4-ch localization (`lambda_loc=0.1`).\n\n',
            '**Cách chạy trên Kaggle (2×T4):** Attach `nhphuoc/data-training` và `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated`, '
            'bật Internet/2×T4, bấm **Run All**. (`RUN_TEST = False` mặc định — chỉ đánh giá Validation.)\n',
        ],
    }]
    for role, source in cell_sources:
        nb['cells'].append({'cell_type': 'markdown', 'metadata': {}, 'source': [f'## {role.replace("_", " ")}\n']})
        nb['cells'].append({
            'cell_type': 'code',
            'metadata': {},
            'execution_count': None,
            'outputs': [],
            'source': source.splitlines(keepends=True),
        })
    nb['cells'].append({
        'cell_type': 'markdown',
        'metadata': {},
        'source': [
            '## Preflight (BGE+CSLS index + compressed demo audit) → training → validation + LoRA Soup\n',
        ],
    })
    nb['cells'].append({
        'cell_type': 'code',
        'metadata': {},
        'execution_count': None,
        'outputs': [],
        'source': ['LOCALIZATION_JOB = launch_localization(globals())\n'],
    })

    for idx, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), f'V5.1-cell{idx}', 'exec')

    path = V5_DIR / 'SUDO_Student_RAG_V5_1_Compressed_Evidence.ipynb'
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    return path, nb


def build(write=True):
    return [build_v50_latent_knn(write=write), build_v51_compressed_rag(write=write)]


if __name__ == '__main__':
    for path, _ in build():
        print(path)
