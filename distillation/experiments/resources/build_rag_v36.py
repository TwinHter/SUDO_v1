"""Build only the new self-contained CompactRAG V3.6 notebook.

The V3.5 notebook owns the frozen original GPT0611 manifest and unchanged
data/metrics/importer. Source-span and localization utility definitions are
embedded directly; no dependency on repository files remains on Kaggle.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path
import pprint

from build_localization_notebooks import HERE, TRAINING, embedded_source, extract_definition, strip_capture

PARENT = TRAINING / 'student_v3/SUDO_Student_Rationale_V3_5.ipynb'
LEGACY_K5 = TRAINING / 'student_v3/SUDO_Student_LabelFirst_V3_8_SwapSoup.ipynb'
OUTPUT = TRAINING / 'student_v3/SUDO_Student_CompactRAG_V3_6.ipynb'
UTILITIES = {'native_compute_dtype', 'full_sequence_encoding', 'apply_gold_k5_gating_track_a',
             'mask_false_none_in_auxiliary', 'format_evidence_lines', 'swap_track_a_pair',
             'pair_windows', 'tokenizer_identity', 'resolve_model_revision', 'verify_loaded_identity'}


def assignment(source, name):
    return next(ast.literal_eval(node.value) for node in ast.parse(source).body
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets))


def replace_assignments(source, values):
    lines = source.splitlines(keepends=True)
    for node in reversed(ast.parse(source).body):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in values:
            name = node.targets[0].id
            lines[node.lineno - 1:node.end_lineno] = [name + ' = ' + pprint.pformat(values[name], sort_dicts=False) + '\n']
    return ''.join(lines)


def settings_source(source):
    # Retain the original settings/worker capture through its first MODEL_REVISION.
    source = source[:source.index('MODEL_REVISION =')]
    train = assignment(source, 'TRAIN')
    train.update(epochs={'rationale': 3}, learning_rate=2e-4, max_input_tokens=3072,
                 max_train_tokens=3328, warmup_ratio=.03)
    source = replace_assignments(source, {'STUDENT_VERSION': '3.6', 'TRAIN': train,
        'OUTPUT_DIR': '/kaggle/working/student_v3_6_compactrag_lf_gpt0611_seed42'})
    source = source.replace(source.splitlines()[0], '# V3.6 CompactRAG — Label-First fixed-pair, exact merged FP16 soup.')
    source = source.replace('# Giữ selection manifest V3.1 (3.320 Gold pairs + 1.660 evidence pairs, 1.245 updates).',
                            '# 3.320 fixed pairs/epoch; 1.660 pairs có evidence trong cùng chuỗi (không task phụ).')
    source += '''MODEL_REVISION = "main"  # Resolve một lần; tái dùng SHA đã pin khi chạy lại OUTPUT_DIR.
LABEL_SMOOTHING = 0.0
LABEL_DECISION_WEIGHT = 2.0
FORMAT_LOSS_WEIGHT = 0.25
ASPECT_AUX_WEIGHTS = {"appearance": 1.0, "aroma": 1.0, "palate": 0.40, "taste": 0.75}
METRIC_LOSS = {"pos_weight": 0.88, "lambda_conf": 0.25, "tau": 1.0}
SWAP_AUGMENTATION = True  # Chính xác 50% query IDs mỗi epoch; demo orientation theo query.
RAG = {
    "retriever_model": "BAAI/bge-base-en-v1.5",
    "n_fewshot": 2,
    "top_k": 32,
    "min_similarity": 0.55,
    "max_demo_words": 120,        # Tổng cả hai review của một demo, không phải mỗi phía.
}
# Đổi n_fewshot ở trên: caps được đặt tương ứng, không cần sửa TRAIN riêng.
if RAG["n_fewshot"] not in (1, 2):
    raise ValueError("CompactRAG hỗ trợ n_fewshot = 1 hoặc 2.")
_INPUT_CAP = {1: 2048, 2: 3072}[RAG["n_fewshot"]]
RAG["target_prompt_tokens"] = {1: 1792, 2: 2048}[RAG["n_fewshot"]]
RAG["max_prompt_tokens"] = _INPUT_CAP
TRAIN["max_input_tokens"] = _INPUT_CAP
TRAIN["max_train_tokens"] = _INPUT_CAP + 256  # Target + EOS; preflight báo lỗi nếu không vừa.
PREPARE_ONLY = False
RUN_TEST = True  # Chỉ best-validation candidate; Sym-TTA, không Teacher evidence của query.

# Resolve cả hai kiểu mount Kaggle; ưu tiên GPT0611 gốc, chấp nhận legacy -k5gated.
from pathlib import Path as _Path
if _Path('/kaggle/input').is_dir():
    if not _Path(DATASET_PATH).exists():
        _dirs = sorted(p for p in _Path('/kaggle/input').rglob('data-training') if p.is_dir())
        if len(_dirs) != 1:
            raise FileNotFoundError('Attach data-training; không tìm được mount duy nhất.')
        DATASET_PATH = str(_dirs[0])
    if not _Path(TEACHER_FULL_PATH).is_file():
        _files = sorted(_Path('/kaggle/input').rglob(_Path(TEACHER_FULL_PATH).name))
        if not _files:
            _files = sorted(_Path('/kaggle/input').rglob('teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl'))
        if len(_files) != 1:
            raise FileNotFoundError('Attach đúng GPT0611 gốc hoặc legacy k5gated.')
        TEACHER_FULL_PATH = str(_files[0])
remember_worker_cell('settings')
'''
    return source


PROMPTS = '''# Một hợp đồng Label-First cho mọi pair; evidence chỉ là target train.
def configure_student_prompts():
    global RATIONALE_CONTRACT, LABEL_FIRST_SYSTEM, LABEL_SYSTEM, LABEL_INSTRUCTION
    RATIONALE_CONTRACT = f"sudo_{TEACHER_CONDITION}_evidence_v{TEACHER_DATA_VERSION}"
    LABEL_FIRST_SYSTEM = (
        "Compare two beer reviews by the same writer using explicit aspect evidence. "
        "appearance: color, clarity, foam; aroma: smell; palate: body, carbonation, texture; "
        "taste: flavor, bitterness, sweetness, finish. "
        "A=R1: Review 1 preferred. B=R2: Review 2 preferred. "
        "C=SAME: both have evidence, with equivalent evaluations or no clear preference between them. "
        "D=MISSING: at least one side lacks sufficient aspect evidence. "
        "Do not infer missing details. For appearance, aroma, palate, taste in order, "
        "output the aspect name, colon, newline, then one code A/B/C/D. "
        "Optional training evidence follows <EVIDENCE>; classification uses only reviews."
    )
    LABEL_SYSTEM = LABEL_FIRST_SYSTEM
    LABEL_INSTRUCTION = "Classify all four aspects."
configure_student_prompts()
'''


def build(write=True):
    parent = json.loads(PARENT.read_text())
    sources = {role: strip_capture(''.join(parent['cells'][index]['source']))
               for role, index in [('settings', 2), ('setup', 6), ('data', 8), ('metrics', 10),
                                   ('baseline_helpers', 14)]}
    helpers = sources['baseline_helpers']
    reference = assignment(helpers, 'REFERENCE_SELECTION')
    legacy = json.loads(LEGACY_K5.read_text())
    legacy_ref = next(assignment(''.join(c['source']), 'REFERENCE_SELECTION')
                      for c in legacy['cells'] if 'REFERENCE_SELECTION = ' in ''.join(c['source']))
    ref = reference.get('fixed_pair_budget', reference)
    k5_ref = legacy_ref.get('fixed_pair_budget', legacy_ref)
    if ref['selected_high_ids'] != k5_ref['selected_high_ids']:
        raise ValueError('Original/legacy Teacher artifacts must share the exact frozen High IDs.')
    # Keep the actual importer and model loader, omit the old RAG/generation paths.
    keep_helpers = {'load_student', 'find_teacher_file', 'normalize_grounding_text', 'evidence_chunk_is_grounded',
        'evidence_chunk_words_are_grounded', 'canonical_evidence_side', 'gold_relation',
        'validated_v3_supervision', 'v3_teacher_priority', 'v4_evidence_chunk_is_grounded',
        'v4_evidence_contains_target_label', 'v4_canonical_evidence_side', 'is_complete_manual_chat_evidence',
        'v4_validated_supervision', 'v4_evidence_chunk_is_v3_grounded', 'v4_inferred_v3_priority_reasons',
        'v4_teacher_priority', 'validated_supervision', 'teacher_priority', 'import_full_rationales'}
    teacher_constants = {'TEACHER_LABEL_RE', 'TEACHER_NUMERIC_RELATION_RE', 'EVIDENCE_TARGET_RELATION_RE'}
    helpers = '\n'.join(extract_definition(helpers, node) for node in ast.parse(helpers).body
                       if (isinstance(node, ast.FunctionDef) and node.name in keep_helpers)
                       or (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                           and node.targets[0].id in teacher_constants))
    helpers += '\nREFERENCE_SELECTION = ' + repr(reference) + '\n'
    helpers += 'V36_TEACHER_ARTIFACTS = ' + repr({ref['teacher_sha256']: 'original_gpt0611',
                                                k5_ref['teacher_sha256']: 'legacy_k5gated'}) + '\n'
    # Source utilities only: no old selective loss, LoRA averaging or 1D ordinal head.
    loc_source = (HERE / 'rationale_localization.py').read_text()
    utilities = 'from contextlib import nullcontext\nimport torch\nimport torch.nn.functional as F\n'
    utilities += '\n'.join(extract_definition(loc_source, node) for node in ast.parse(loc_source).body
                           if isinstance(node, ast.FunctionDef) and node.name in UTILITIES)
    setup = sources['setup']
    # Defer persistent provenance to rank 0 AFTER its broadcast ownership guard.
    start = setup.index("if 'LOCAL_RANK' not in os.environ and 'SUDO_GPU_ID' not in os.environ:")
    end = setup.index('PREP_SPLITS=', start)
    setup = setup[:start] + setup[end:]
    cells = [('settings', settings_source(sources['settings'])), ('prompts', PROMPTS), ('setup', setup),
             ('data', sources['data']), ('metrics', sources['metrics']), ('baseline_helpers', helpers),
             ('source_spans', embedded_source(HERE / 'evidence_source_spans.py')),
             ('localization_utilities', utilities), ('rag_v36', embedded_source(HERE / 'rag_v36.py')),
             ('compact_training', embedded_source(HERE / 'compact_rag_v36_training.py'))]
    nb = copy.deepcopy(parent)
    hashes = {role: hashlib.sha256(strip_capture(source).encode()).hexdigest() for role, source in cells}
    nb['metadata'].update(sudo_notebook_version='3.6', sudo_experiment={
        'version': '3.6', 'parent': PARENT.name, 'parent_sha256': hashlib.sha256(PARENT.read_bytes()).hexdigest(),
        'method': 'compact_cosine_relation_balanced_label_first_exact_fp16_soup_sym_tta',
        'shared_source_hashes': hashes, 'fixed_high_ids': 1660,
        'effective_pair_batch': 8, 'label_smoothing': 0., 'soup_epochs': [2., 2.5, 3.]})
    intro = '''# SUDO Student CompactRAG V3.6 — Label-First + Exact FP16 Soup + Sym-TTA

Dựa trên V3.5, `rag_v35.py` và tiện ích từ `rationale_localization.py`; notebook độc lập, không sửa notebook cũ.

- **Retrieval**: BGE CLS chuẩn hóa; cosine `max((S11+S22)/2, (S12+S21)/2)`; top-32 sau loại cùng reviewer/shared review. Ngưỡng **0.55**, không bù demo yếu. Demo thắng/thua ≥2 `R1/R2`; demo SAME-rich ≥2 `SAME`, ưu tiên palate/taste active. Có thể chỉ 1/0 demo.
- **Orientation**: nhánh chéo thắng thì đảo cả review, evidence hai vế và `R1↔R2`; đảo query làm tính lại orientation tương ứng. Audit mọi query ở `rag_manifest.json`.
- **Compact**: chỉ demo thuộc 1.660 Teacher IDs; giữ mọi chunk grounded trong demo, dùng câu đầy đủ hoặc source excerpts. Nếu không giữ đủ trong **120 từ/demo**, bỏ candidate và thử candidate tiếp theo; không cắt phần đầu review rồi giữ nhãn cho aspect đã mất. Soft cap **2,048**, hard cap **3,072 tokens**, total cap **3,328** (1-shot: **2,048 / 2,304**); ưu tiên 2 demo, giữ 1 demo khi vượt soft cap nhưng còn vừa hard cap. Query nguyên văn, không truncate.
- **Label-First fixed-pair**: 3,320 pair/epoch, 1,660 fixed High IDs có evidence trong cùng chuỗi. Không task evidence riêng, không selective token loss, không vocab label smoothing. Evidence weights appearance/aroma/palate/taste=**1/1/.40/.75**. K5 UNKNOWN=-1 không xóa/mask evidence; input gốc ưu tiên, legacy k5gated có cảnh báo dữ liệu đã mất không khôi phục được.
- **Bốn lớp LM**: `A/B/C/D ↔ R1/R2/SAME/MISSING` là token nội bộ sẵn có, kiểm tra atomic và causal offsets. Tránh lỗi BPE `=R`/`MISSING` nhiều token. Scorer, Gold và predictions lưu ra giữ nguyên semantic labels. Loss=label/format CE (LS=0) + weighted evidence CE + asymmetric presence BCE (.88) + restricted smoothing 3 lớp + SAME penalty (.25, τ=1).
- **Train**: Qwen3-1.7B NF4 double quant, LoRA16/32/.05 đủ7 projections; FP16+GradScaler; checkpointing non-reentrant; 2×T4 DDP, pair batch8, seed42, 3epochs, LR2e-4. Chính xác 50% query swap mỗi epoch. 1,245 planned updates.
- **Soup/eval**: lưu adapters e2.0/e2.5/e3.0; giữa epoch làm tròn lên update gần nhất (415 updates/epoch). Giải phóng NF4+optimizer; cả ba mốc và Soup được đánh giá bằng base FP16 + delta BA chính xác. Không trung bình A/B. Chọn Val Macro-Class F1, reviewer-clustered paired bootstrap B=1000/42reviewers; chỉ winner chạy Test. Hai chiều Sym-TTA trung bình raw logits và dùng cùng quyết định đã fuse tại từng aspect.

**Kaggle:** attach `nhphuoc/data-training` + `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126`, bật Internet và T4×2, Run All. Không cần upload index/Python helpers. Output riêng `/kaggle/working/student_v3_6_compactrag_lf_gpt0611_seed42/semantic/label_first/`.

`PREPARE_ONLY=True` chỉ dựng index, K5, prompts và audit; mặc định False. `RUN_TEST=True` là cấu hình cho Kaggle, không phải đã chạy test local. Chưa benchmark thời gian/VRAM trên T4; mục tiêu 3–4.5h chưa được xác nhận. Giữ checkpoint + `best_candidate.json` để dựng lại winner FP16; không giả adapter Soup. Run gián đoạn giữ artifacts và yêu cầu OUTPUT_DIR mới; chưa hỗ trợ resume optimizer.
'''
    nb['cells'] = [{'cell_type': 'markdown', 'metadata': {}, 'source': intro.splitlines(keepends=True)}]
    for role, source in cells:
        source = strip_capture(source) + f"remember_worker_cell('{role}')\n"
        nb['cells'].extend([
            {'cell_type': 'markdown', 'metadata': {}, 'source': [f'## {role.replace("_", " ")}\n']},
            {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
             'source': source.splitlines(keepends=True)}])
    nb['cells'].append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                        'source': ['COMPACT_RAG_JOB = launch_v36(globals())\n']})
    # Compilation is part of notebook generation, never an execution/test suite.
    for i, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), f'V3.6-cell-{i}', 'exec')
    compile('\n\n'.join(strip_capture(''.join(c['source'])) for c in nb['cells'][1:-1]
                         if c['cell_type'] == 'code'), 'V3.6-standalone-worker', 'exec')
    if write:
        OUTPUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    return OUTPUT, nb


if __name__ == '__main__':
    out, _ = build()
    print(out)
