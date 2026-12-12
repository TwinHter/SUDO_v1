"""Build only V7.1 Clean from V3.8 fixed-pair definitions, never old V7 code.

Run this builder to refresh the self-contained notebook after runtime changes.
No parent notebook or shared runtime is modified.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path
import pprint
import re

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / 'training/student_v3/SUDO_Student_LabelFirst_V3_8_SwapSoup.ipynb'
OUTPUT = HERE.parent / 'training/student_v7/SUDO_Student_EvidenceFirst_V7_1_Clean.ipynb'


def strip_capture(source):
    return re.sub(r"\nremember_worker_cell\(['\"][^'\"]+['\"]\)\s*$", '', source).rstrip() + '\n'


def replace_assignments(source, replacements):
    lines = source.splitlines(keepends=True)
    for node in reversed(ast.parse(source).body):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in replacements:
                lines[node.lineno - 1:node.end_lineno] = [name + ' = ' + pprint.pformat(
                    replacements[name], sort_dicts=False, width=100) + '\n']
    return ''.join(lines)


def build():
    parent = json.loads(PARENT.read_text())
    sources = {}
    for cell in parent['cells']:
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        match = re.search(r"remember_worker_cell\(['\"]([^'\"]+)['\"]\)\s*$", source)
        if match:
            sources[match[1]] = strip_capture(source)
    tree = ast.parse(sources['settings'])
    settings_values = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
                       if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                       and n.targets[0].id in ('TRAIN',)}
    train = settings_values['TRAIN']
    train.update(epochs={'rationale': 3}, learning_rate=2e-4)
    settings = sources['settings']
    settings = settings[:settings.index('MODEL_REVISION =')]
    settings = replace_assignments(settings, {
        'STUDENT_VERSION': '7.1-clean',
        'TEACHER_FULL_PATH': '/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl',
        'OUTPUT_DIR': '/kaggle/working/student_v7_1_clean_gpt0611_k1660_e3',
        'TRAIN': train, 'EVAL': {'batch_size': 8, 'max_new_tokens': 224},
    })
    settings = settings.replace(settings.splitlines()[0], '# V7.1 Clean: causal evidence -> labels, fixed1660High, exact merged FP16 soup.')
    settings = settings.replace('# Giữ nguyên selection manifest 1.660 pairs đã kiểm toán trên dataset -k5gated.',
                                '# Giữ nguyên 1.660 High IDs của V3.8; ưu tiên GPT0611 gốc để K5-gating sạch.')
    settings += '''
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"  # Same fixed Qwen base as V3.9.
LABEL_SMOOTHING = 0.0
ASPECT_AUX_WEIGHTS = {"appearance": 1.0, "aroma": 1.0, "palate": 0.40, "taste": 0.75}
LABEL_DECISION_WEIGHT = 3.0
FORMAT_LOSS_WEIGHT = 0.25
PRESENCE_POS_WEIGHT = 0.88
ORDINAL_TARGETS = [[0.94, 0.01, 0.05], [0.01, 0.94, 0.05], [0.03, 0.03, 0.94]]
SAME_MARGIN_WEIGHT = 0.25
SAME_MARGIN_TAU = 1.0
SWAP_AUGMENTATION = True
SELECTED_DIRECT_DROPOUT = 0.0  # Replace selected pair mode; never append extra Gold pairs.
SOUP_MILESTONES = [2.0, 2.5, 3.0]
BOOTSTRAP_REPLICATES = 1000
PREPARE_ONLY = False
RUN_TEST = True  # Held-out 410-pair evaluation after selection by Val only.

# Resolve either Kaggle mount style. Prefer original GPT0611; old k5gated gets an explicit warning.
from pathlib import Path as _Path
if _Path('/kaggle/input').is_dir():
    _root = _Path('/kaggle/input')
    if not _Path(DATASET_PATH).exists():
        _dirs = [p for p in sorted(_root.rglob('data-training')) if p.is_dir()]
        if len(_dirs) != 1:
            _dirs = sorted({p.parent for p in _root.rglob('dataset_dict.json') if p.parent.name == 'data-training'})
        if len(_dirs) == 1:
            DATASET_PATH = str(_dirs[0])
    if not _Path(TEACHER_FULL_PATH).is_file():
        _candidates = sorted(_root.rglob(_Path(TEACHER_FULL_PATH).name))
        if not _candidates:
            _candidates = sorted(_root.rglob('teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl'))
        if len(_candidates) == 1:
            TEACHER_FULL_PATH = str(_candidates[0])
'''
    # Keep the parent's dataset adapter, dependency setup and benchmark evaluator.
    # Provenance is written only after the main/Rank-0 guard, never during worker setup.
    setup = sources['setup']
    setup = setup.replace("if 'LOCAL_RANK' not in os.environ and 'SUDO_GPU_ID' not in os.environ:\n    (ROOT/'reproducibility.json').write_text(json.dumps(REPRODUCIBILITY,ensure_ascii=False,indent=2))\n", '')
    data = sources['data'].replace("row={'id':i,**{key:raw[key] for key in required}}",
        "row={'id':i,**{key:raw[key] for key in required}}\n    row['profileName']=str(raw.get('profileName') or raw.get('reviewer') or '').strip()")
    prompts = '''# Single causal target; evaluation always uses EVIDENCE_THEN_LABEL.
RATIONALE_CONTRACT = 'sudo_gold_evidence_v4'
CLEAN_SYSTEM = (
    "Compare two beer reviews by the same reviewer using only explicit aspect evidence.\\n"
    "appearance: color, clarity, head, foam, lacing.\\n"
    "aroma: smell, nose, aroma notes.\\n"
    "palate: mouthfeel, body, carbonation, smoothness, texture.\\n"
    "taste: flavor, sweetness, bitterness, aftertaste, finish.\\n"
    "R1: Review 1 preferred. R2: Review 2 preferred. "
    "SAME: both contain evidence with similar evaluations OR no clear preference. "
    "MISSING: at least one review lacks sufficient evidence.\\n"
    "[MODE: EVIDENCE_THEN_LABEL]: first write <EVIDENCE> on its own line, then exactly four lines "
    "in order appearance, aroma, palate, taste. Each line must be: "
    "aspect: Review 1: <evidence or NONE> | Review 2: <evidence or NONE>. "
    "Select source-word chunks preserving meaning, negation, intensity and evaluation; "
    "separate chunks with semicolons. At most 14 words per review/aspect. "
    "Use NONE only when that review lacks aspect evidence. Do not output labels inside evidence. "
    "Then write <LABELS> on its own line and the four labels in the format below.\\n"
    "[MODE: LABEL_DIRECT]: omit the evidence block; write <LABELS> and the labels only.\\n"
    "Label line: appearance=<R1|R2|SAME|MISSING> aroma=<R1|R2|SAME|MISSING> "
    "palate=<R1|R2|SAME|MISSING> taste=<R1|R2|SAME|MISSING>. "
    "Output only the requested blocks."
)
'''
    helper_source = sources['baseline_helpers']
    # Importer/validators and chat renderer only. No old training, generation, localization or soup.
    selected_definitions = []
    reference = None
    helper_tree = ast.parse(helper_source)
    importer_start = next(n.lineno for n in helper_tree.body
                          if isinstance(n, ast.FunctionDef) and n.name == 'find_teacher_file')
    for node in helper_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ('messages', 'chat_prompt'):
            selected_definitions.append(ast.get_source_segment(helper_source, node))
        elif (isinstance(node, ast.FunctionDef) and node.lineno >= importer_start
              and node.name not in ('checked_selection', 'import_hard_rationales')):
            selected_definitions.append(ast.get_source_segment(helper_source, node))
        elif (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
              and node.targets[0].id in {'TEACHER_LABEL_RE', 'TEACHER_NUMERIC_RELATION_RE',
                                        'EVIDENCE_TARGET_RELATION_RE'}):
            selected_definitions.append(ast.get_source_segment(helper_source, node))
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'REFERENCE_SELECTION':
            reference = ast.literal_eval(node.value)
    if reference is None:
        raise ValueError('V3.8 fixed1660High reference not found.')
    helpers = '\n\n'.join(selected_definitions) + '\nREFERENCE_SELECTION = ' + repr(reference) + '\n'
    spans = (HERE / 'evidence_source_spans.py').read_text()
    # Remove command-line main only; all alignment and UNKNOWN logic remains embedded verbatim.
    spans = spans[:spans.index('\ndef main():')]
    runtime = (HERE / 'evidence_first_clean.py').read_text()
    sections = [('settings', settings), ('prompts', prompts), ('setup', setup), ('data', data),
                ('metrics', sources['metrics']), ('baseline_helpers', helpers),
                ('source_spans', spans), ('evidence_first_clean', runtime)]
    intro = '''# SUDO Student Evidence-First V7.1 Clean

Một chuỗi nhân quả `reviews → 4 dòng evidence → 4 labels`, giữ cả 28 tầng attention giữa hai review
và điều kiện hóa tuần tự giữa các aspect. Xây từ adapter dữ liệu, importer, evaluator và lịch fixed-pair
V3.8; runtime mới, không dùng vòng eval V7 cũ hay pipeline Bridge.

- Attach `nhphuoc/data-training` + `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126`, bật Internet và **2×T4**, Run All.
- GPT0611 gốc được K5-gating trong bộ nhớ. Có thể dùng bản k5gated cũ với cảnh báo số cụm UNKNOWN và mất span cũ.
- Mỗi epoch đúng **3.320 Gold pairs**; fixed **1.660 High IDs** học evidence trước labels, không dropout selected sang LABEL_DIRECT;
  non-selected chỉ LABEL_DIRECT. Swap đúng 50/50 theo epoch, đồng bộ Gold/evidence/spans.
- 3 epochs, LR2e-4, NF4 double quant, LoRA16/32/0.05 ×7 targets, FP16+GradScaler, checkpointing non-reentrant, effective pair batch8.
- Evidence CE mean từng nhóm aspect/side hợp lệ, rồi weighted mean; appearance1/aroma1/palate0.40/taste0.75.
  UNKNOWN=-1 giữ nguyên Teacher; chỉ mask false-NONE khi K5 chắc chắn mentioned=True. Không có side_presence head.
- Đúng 4 quyết định: presence BCE pos_weight0.88 + restricted 3-class smoothing + SAME margin0.25; nhân3.0.
  Formatting CE riêng ×0.25; vocab label smoothing0.0. Không áp CE toàn vocab lên bốn token quyết định.
- Qwen BPE tách R1/R2/MISSING: đăng ký literal semantic labels thành token nguyên tử; học đúng bốn hàng tied embedding/LM-head,
  khởi tạo từ trung bình subwords gốc, lưu `head.pt`. Target và báo cáo vẫn là R1/R2/SAME/MISSING.
- Lưu e2.0/e2.5/e3.0 (e2.5 tại ranh giới optimizer gần nửa epoch nhất: 208/415), giải phóng NF4+optimizer rồi
  nạp FP16 gốc. Soup cộng mean((alpha/r)×B@A) ở FP32; không lấy tích mean(A),mean(B). Bốn label rows được lấy trung bình.
- Val cả bốn ứng viên bằng Sym-TTA batch8/GPU, chọn Macro-Class F1; reviewer-clustered paired bootstrap B1000/42reviewers.
  Test410 chỉ đánh giá ứng viên thắng. Export `merged_fp16_best/`.
- Evidence greedy tối đa224 tokens/nhánh; giữ KV cache tới labels. EOS sớm được mask trước khi repair delimiter. Mỗi bước nhãn lấy raw-logit average sau đổi R1/R2,
  rồi đưa cùng quyết định vào hai cache theo đúng chiều. Grammar aspect/`=` được cố định.
  Nếu R1/R2 đồng hạng tuyệt đối ở mức cao nhất, chọn SAME để giữ đối xứng và ghi số tie vào audit.
  Nhánh chạm cap/kết thúc sớm được ghi rõ, chỉ nối delimiter trước nhãn; payload suy luận chỉ gồm hai review.
- Artifacts: `history.json`, `enhancement_manifest.json`, K5/source spans/selection audits, `*_metrics.json`,
  `*_predictions.jsonl`, `*_generated_evidence.jsonl`, bootstrap, checkpoints/head và FP16 export.
- `PREPARE_ONLY=True` chỉ tạo CPU token/preflight artifacts. Run All với `RUN_TEST=True` sẽ train rồi đánh giá benchmark Test.
  Không tự nối tiếp optimizer sau run dở; giữ artifacts và dùng OUTPUT_DIR mới. Eval có thể khởi chạy lại sau training hoàn tất.

**Giới hạn:** chưa chạy GPU hoặc đo thời gian. Mục tiêu 3–4.5h/run và ~2 phút/Test cần xác nhận trên Kaggle;
không coi evidence sinh trước label là bằng chứng thực nghiệm về faithfulness. Mọi cap/format failure được audit.

API tham chiếu: [Qwen3/Transformers 4.56.2](https://huggingface.co/docs/transformers/v4.56.2/en/model_doc/qwen3),
[KV cache](https://huggingface.co/docs/transformers/v4.56.2/en/kv_cache),
[LoRA delta và scaling](https://huggingface.co/docs/peft/en/package_reference/lora).
'''
    nb = copy.deepcopy(parent)
    nb['metadata'].update(sudo_notebook_version='7.1-clean', sudo_experiment={
        'version': '7.1-clean', 'parent': str(PARENT.relative_to(HERE.parent)),
        'parent_sha256': hashlib.sha256(PARENT.read_bytes()).hexdigest(),
        'method': 'causal_evidence_first_fixed1660_exact_fp16_soup_step_synchronized_symtta',
        'shared_source_hashes': {name: hashlib.sha256(source.encode()).hexdigest() for name, source in sections},
        'benchmark': {'train': 3320, 'val': 420, 'test': 410, 'fixed_high_ids': 1660},
        'runtime_sources': ['evidence_first_clean.py', 'evidence_source_spans.py'],
        'validation': 'static compilation only; no training, inference or test suite executed',
    })
    nb['cells'] = [{'cell_type': 'markdown', 'metadata': {}, 'source': intro.splitlines(keepends=True)}]
    for name, source in sections:
        nb['cells'].append({'cell_type': 'markdown', 'metadata': {}, 'source': [f'## {name.replace("_", " ")}\n']})
        text = source.rstrip() + f"\nremember_worker_cell('{name}')\n"
        compile(text, name, 'exec')
        nb['cells'].append({'cell_type': 'code', 'metadata': {}, 'execution_count': None,
                            'outputs': [], 'source': text.splitlines(keepends=True)})
    nb['cells'].append({'cell_type': 'markdown', 'metadata': {},
                        'source': ['## Preflight → torchrun 2×T4 → exact FP16 candidates → Val → Test\n']})
    nb['cells'].append({'cell_type': 'code', 'metadata': {}, 'execution_count': None,
                        'outputs': [], 'source': ['CLEAN_JOB = launch_evidence_first_clean(globals())\n']})
    # Compile the actual concatenated worker without importing/executing any ML code.
    worker = '\n\n'.join(source for _, source in sections)
    compile(worker, 'evidence_first_clean_worker', 'exec')
    OUTPUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    build()
