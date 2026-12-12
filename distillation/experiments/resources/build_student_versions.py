"""Build standalone evidence/semantic Student notebooks. No Kaggle-side dependencies here."""
import ast
import copy
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / 'training'
RUNTIME = Path(__file__).with_name('student_enhancements.py')


def drop_definitions(source,names):
    lines=source.splitlines(keepends=True)
    spans=[(x.lineno-1,x.end_lineno) for x in ast.parse(source).body
           if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name in names]
    for start,end in sorted(spans,reverse=True):del lines[start:end]
    return ''.join(lines)


def without_swap(source):
    """V6.1 no longer exposes or performs review-order augmentation."""
    source=drop_definitions(source,{'swap_label_row'})
    source='\n'.join(line for line in source.split('\n') if not line.startswith('SWAP_FRACTION ='))
    source=source.replace(' and 0<=SWAP_FRACTION<=1','')
    source=source.replace("rows=prepared['train'];rng=random.Random(SEED)","rows=prepared['train']")
    source=source.replace("    swap_ids=set(rng.sample([r['id'] for r in rows],round(len(rows)*SWAP_FRACTION)))\n",'')
    source=source.replace("        view=swap_label_row(row) if row['id'] in swap_ids else row\n",'')
    source=source.replace('label_example(view)','label_example(row)')
    source=source.replace("orientation='swapped' if row['id'] in swap_ids else 'original'","orientation='original'")
    # Preserve historical diagnostic fields with constant zero; these are not options.
    source=source.replace('SWAP_FRACTION','0.0').replace('len(swap_ids)','0').replace('sorted(swap_ids)','[]')
    return source


PROMPTS='''# System prompts ngay sau settings; chỉ evidence + semantic.
def configure_student_prompts():
    global RATIONALE_CONTRACT, ASPECT_DEFINITIONS, LABEL_DEFINITIONS, LABEL_PATTERN
    global STUDENT_CONTEXT, LABEL_SYSTEM, LABEL_FIRST_SYSTEM, RATIONALE_SYSTEM, BRIDGE_SYSTEM
    global LABEL_INSTRUCTION, RATIONALE_INSTRUCTION, AUX_MARKER
    RATIONALE_CONTRACT='sudo_gold_evidence_v4'
    AUX_MARKER='<EVIDENCE>'
    ASPECT_DEFINITIONS=(
        'appearance: color, clarity, head/foam, lacing\\n'
        'aroma: smell, nose, and aroma notes\\n'
        'palate: mouthfeel, body, carbonation, smoothness, texture\\n'
        'taste: flavor, sweetness, bitterness, aftertaste, finish')
    LABEL_PATTERN='R1|R2|SAME|MISSING'
    LABEL_DEFINITIONS=(
        'R1 = Review 1 is preferred for the aspect.\\n'
        'R2 = Review 2 is preferred for the aspect.\\n'
        'SAME = both reviews contain aspect evidence, but their evaluations are similar or the text does not establish a preference.\\n'
        'MISSING = at least one review lacks sufficient aspect evidence.')
    STUDENT_CONTEXT=(
        'You are an expert beer-review analyst comparing two reviews written by the same person.\\n'
        '### ASPECTS\\n'+ASPECT_DEFINITIONS+'\\n### LABELS\\n'+LABEL_DEFINITIONS+'\\n### RULES\\n'
        'Identify aspects from context; use only source-supported evidence. Do not invent information, '
        'sentiment or preference, or use external knowledge. If either review lacks sufficient aspect '
        'evidence, choose MISSING.\\n')
    line='appearance=<R1|R2|SAME|MISSING> aroma=<R1|R2|SAME|MISSING> palate=<R1|R2|SAME|MISSING> taste=<R1|R2|SAME|MISSING>'
    direct=STUDENT_CONTEXT+'Return exactly one line, without explanation:\\n'+line
    evidence=(
        'Use explicit source words only; shortened evidence must preserve meaning. Separate chunks '
        'with semicolons. Every word must occur in its corresponding review; no synonyms or added '
        'grammar words. Use NONE only where that review lacks sufficient evidence. '
        f'At most {MAX_EVIDENCE_WORDS} total words per review/aspect. No verdicts or repeated labels. '
        'Evidence format: aspect: Review 1: <chunks or NONE> | Review 2: <chunks or NONE>. '
        'Return four lines in appearance, aroma, palate, taste order.')
    LABEL_FIRST_SYSTEM=(STUDENT_CONTEXT+'Return the full four-label line first:\\n'+line+
                        '\\nIf auxiliary evidence follows, write <EVIDENCE> on its own line. '+evidence)
    LABEL_SYSTEM=LABEL_FIRST_SYSTEM if STRATEGY=='label_first' else direct
    RATIONALE_SYSTEM='Extract auxiliary aspect evidence from the two reviews.\\n'+ASPECT_DEFINITIONS+'\\nIdentify aspects from context without inventing information. '+evidence
    BRIDGE_SYSTEM=direct+'\\nTeacher evidence, when supplied, is supporting context; classify all four aspects using the reviews and relevant evidence. Do not output evidence.'
    LABEL_INSTRUCTION='Classify appearance, aroma, palate, and taste. Return the complete label line first.'
    RATIONALE_INSTRUCTION='Provide auxiliary supervision for these aspects in order: {aspects}.'
configure_student_prompts()
remember_worker_cell('prompts')
'''


def settings(version,strategy):
    method='label_first' if strategy=='label_first' else 'rationale'
    independent_bridge=version=='6.1'
    version_tag=str(version).replace('.','_')
    options=("SECTION_LOSS = True                  # H1: False = weighted-token control\n"
             "SECTION_ALPHA = None                 # None = mean coefficient từ selected train targets\n"
             "LABEL_TOKEN_WEIGHT = 8.0\nAUX_TOKEN_WEIGHT = 1.0\n" if strategy=='label_first' else '')
    if version in (5,6):
        options+='CLEANING = {"mode": "score", "retain_fraction": 0.6}  # H3: score / random / off\n'
    if version in (6,'6.1'):
        bridge_pairs = 512 if independent_bridge else 256
        options+=f'BRIDGE = {{"mode": "evidence", "pairs": {bridge_pairs}, "task_scale": 0.1}}  # H5: evidence / replay / off\n'
    if independent_bridge:
        options='EVIDENCE_BALANCE = {"max_gap": 0.05, "allow_smaller_quota": False}  # Theo từng aspect; giữ quota/fraction\n'+options
    priority_policy='balanced_high_preference_v1' if independent_bridge else 'high_then_low_v1'
    reference_note=('None dùng base như V4; không cần checkpoint V4/V5' if independent_bridge else
                    'H4: None dùng base; H3 cần best adapter cùng model/strategy từ V4')
    teacher_note=('Teacher contract V4: P6 hoặc V3 đã revalidate' if independent_bridge else
                  'Bắt buộc trỏ đúng Teacher V4/P6 full JSONL')
    teacher_default=("'/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl'"
                     if independent_bridge else 'None')
    output_default=(f"'/kaggle/working/{'rat' if method=='rationale' else 'lf'}_v61_gpt0611_s17_f65_b512_s01'"
                    if independent_bridge else f'"/kaggle/working/student_v{version_tag}_{method}"')
    label_fraction=0.65 if independent_bridge else 0.7
    return f'''# Evidence + semantic. Chỉnh paths rồi chạy từ trên xuống; notebook tự tạo workers.
STUDENT_VERSION = {version!r}
STRATEGY = {method!r}
STUDENT_MODEL = "Qwen/Qwen3-1.7B"
DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"
TEACHER_FULL_PATH = {teacher_default}              # {teacher_note}
OUTPUT_DIR = {output_default}
NUM_GPUS = 2
QUANT_4BIT = True
LABEL_FRACTION = {label_fraction}                 # Rat: label/aux; LF: label-only/combined examples
SWAP_FRACTION = 0.0                  # H6: [0,1], thay thế tỷ lệ label-only slots; không thêm steps
CURRICULUM = {{"enabled": True, "start_strength": 0.6}}  # H4: epochs>1 decay về random; 1 epoch giữ start_strength
REFERENCE_CHECKPOINT_PATH = None      # {reference_note}
SCORING_CACHE_PATH = None             # Optional: reuse artifact khi fingerprint khớp hoàn toàn
{options}
TRAIN = {{
    "epochs": {{{method!r}: 3}}, "learning_rate": 2e-4,
    "batch_size": 1, "gradient_accumulation": 4,
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "weight_decay": 0.01, "max_input_tokens": 2048, "max_train_tokens": 2560,
    "max_review_chars": None, "gradient_checkpointing": True, "logging_steps": 20,
}}
EVAL = {{"batch_size": 1, "max_new_tokens": 40, "loss_samples": 128, "print_samples": 2}}
DATA_LIMITS = {{"train": None, "val": None, "test": None}}
SEED = 42
SELECTION_SEED = 42
INSTALL_DEPS = True

import os

# Trước CUDA/model load; worker mới kế thừa seed hash từ lúc khởi động.
os.environ['PYTHONHASHSEED'] = str(SEED)
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
LABEL_FORMAT = ["semantic"]
ACTIVE_LABEL_FORMAT = os.environ.get("SUDO_LABEL_FORMAT", "semantic")
TEACHER_CONDITION = "gold"
TEACHER_SUPERVISION = "evidence"
MAX_EVIDENCE_WORDS = 14
HIGH_PRIORITY_MAX_EVIDENCE_WORDS = 12
TEACHER_PRIORITY_POLICY = {priority_policy!r}
WORKER_CELLS = {{}}
def remember_worker_cell(name):
    source=get_ipython().history_manager.input_hist_raw[-1]
    markers=(f"remember_worker_cell('{{name}}')", f'remember_worker_cell("{{name}}")')
    marker=next((m for m in markers if source.rstrip().endswith(m)),None)
    assert marker is not None, f'Không đọc được cell {{name}}; chạy notebook từ đầu.'
    WORKER_CELLS[name]=source[:source.rfind(marker)]
remember_worker_cell('settings')
'''


def patch_functions(source):
    source=source.replace("fp16=not torch.cuda.is_bf16_supported(),\n         bf16=torch.cuda.is_bf16_supported(),",
        "fp16=not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()),\n"
        "         bf16=(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()),")
    if 'load_enhancement_payload(examples)' in source:return source
    source=drop_definitions(source,{'load_student','ResponseCollator','PerExampleMeanTrainer'})
    source=source.replace("'loss_policy':'per_example_mean_v1' if name=='rationale' else 'per_token_mean_v1'",
                          "'loss_policy':'grouped_evidence_v1','enhancement_payload':payload_fingerprint()")
    a=source.index('    encoded=[]\n',source.index('def train_run('));b=source.index('    assert encoded',a)
    source=source[:a]+"    encoded=load_enhancement_payload(examples)\n    if signature(tok.get_vocab())!=SUDO_CONTEXT['tokenizer_hash']:raise ValueError('Worker tokenizer mismatch.')\n"+source[b:]
    source=source.replace("lr=TRAIN['pgkd_learning_rate'] if name=='pgkd' else TRAIN['learning_rate']","lr=TRAIN['learning_rate']")
    if 'seed=SEED,data_seed=SEED' not in source:
        source=source.replace("save_strategy='epoch',save_total_limit=None", "seed=SEED,data_seed=SEED,accelerator_config={'use_seedable_sampler':False},\n         save_strategy='epoch',save_total_limit=None")
    source=source.replace("trainer_class=PerExampleMeanTrainer if name=='rationale' else Trainer",'trainer_class=EnhancementTrainer')
    source=source.replace("callback=ValidationCallback(tok,adapter_path,validation_task)","callback=ValidationCallback(tok,adapter_path,validation_task)\n    callback.experiment_key=key")
    source=source.replace("'checkpoint_policy':'every_epoch_output_root_v2',\n                      'checkpoint_type'", "'experiment_signature':getattr(self.validation_callback,'experiment_key',None),\n                      'enhancement_manifest':SUDO_CONTEXT,\n                      'checkpoint_policy':'every_epoch_output_root_v2',\n                      'checkpoint_type'")
    return source


def patch_review_callbacks(source):
    """Keep the established callbacks; add missing adapter provenance and window diagnostics."""
    if "student_checkpoint_metadata(state,'best'" not in source:
        old='                self.best=score;model.save_pretrained(self.adapter_path)'
        assert old in source,'Cannot locate best adapter save.'
        source=source.replace(old,"""                self.best=score;model.save_pretrained(self.adapter_path)
                self.tok.save_pretrained(self.adapter_path)
                metadata=student_checkpoint_metadata(state,'best',getattr(self,'experiment_key',None),
                    self.history[-1],getattr(self,'initialization',None))
                metadata['path']=str(self.adapter_path)
                write_json(self.adapter_path/'checkpoint_metadata.json',metadata)""")
    if "student_checkpoint_metadata(state,'epoch'" not in source:
        a=source.index("            metadata={'path':str(destination)")
        b=source.index("            write_json(destination/'checkpoint_metadata.json',metadata)",a)
        source=source[:a]+"""            metadata=student_checkpoint_metadata(state,'epoch',
                getattr(self.validation_callback,'experiment_key',None),validation,
                getattr(self.validation_callback,'initialization',None))
            metadata.update(path=str(destination),saved_at=saved_at.isoformat())
"""+source[b:]
    if 'callback.initialization=' not in source:
        source=source.replace('    callback.experiment_key=key',
            "    callback.experiment_key=key\n    callback.initialization={'base_model':STUDENT_MODEL,'adapter':str(init_adapter) if init_adapter else None,'adapter_hash':init_key}")
    if "'diagnostic_end_step' in logs" not in source:
        source=source.replace("        if logs and 'loss' in logs:\n            self.last_log={'loss':logs['loss'],'learning_rate':logs.get('learning_rate')}",
            "        if logs and ('loss' in logs or 'diagnostic_end_step' in logs):\n            self.last_log={'loss':logs.get('loss',logs.get('train_loss')),\n                           'learning_rate':logs.get('learning_rate',self.last_log.get('learning_rate'))}")
    source=source.replace("'epoch':float(state.epoch),'gold_label_ce':loss,'metrics':metric,'samples':samples}",
                          "'epoch':float(state.epoch),'global_step':int(state.global_step),'gold_label_ce':loss,'metrics':metric,'samples':samples}")
    source=source.replace("self.history.append({'epoch':float(state.epoch),'accuracy'",
                          "self.history.append({'epoch':float(state.epoch),'global_step':int(state.global_step),'accuracy'")
    return source


def notebook(base,version,strategy):
    n=copy.deepcopy(base)
    codes={c.get('metadata',{}).get('sudo_role'):c for c in n['cells'] if c['cell_type']=='code'}
    if 'student_functions' not in codes:
        codes={role:n['cells'][i] for role,i in {'settings':2,'prompts':4,'setup':6,'data':8,'metrics':10,'student_functions':12,'teacher_data':14,'driver':16}.items()}
    sources={role:''.join(cell['source']) for role,cell in codes.items()}
    sources['settings']=settings(version,strategy);sources['prompts']=PROMPTS
    setup=sources['setup']
    v31_nb=json.loads((BASE/'student_v3/SUDO_Student_Rationale_V3_1.ipynb').read_text())
    v31_setup=''.join(v31_nb['cells'][6]['source'])
    dep_header=v31_setup.split('import re,gc,json,math',1)[0]
    setup=dep_header+'import re,gc,json,math'+setup.split('import re,gc,json,math',1)[1]
    # Resolve only features available in this version; inactive branches have no extra settings.
    resolved='''RUN_STRATEGIES=[STRATEGY]
if STRATEGY=='rationale':
    SECTION_LOSS=False;SECTION_ALPHA=None;LABEL_TOKEN_WEIGHT=8.0;AUX_TOKEN_WEIGHT=1.0
if STUDENT_VERSION<5:CLEANING={'mode':'off','retain_fraction':1.0}
if STUDENT_VERSION<6:BRIDGE={'mode':'off','pairs':0,'task_scale':0.1}
assert LABEL_FORMAT==['semantic'] and ACTIVE_LABEL_FORMAT=='semantic'
assert TEACHER_CONDITION=='gold' and TEACHER_SUPERVISION=='evidence'
assert 0<LABEL_FRACTION<1 and 0<=SWAP_FRACTION<=1
assert 0<=CURRICULUM['start_strength']<=1
assert CLEANING['mode'] in {'off','score','random'} and 0<=CLEANING['retain_fraction']<=1
assert BRIDGE['mode'] in {'off','evidence','replay'} and BRIDGE['pairs']>=0 and BRIDGE['task_scale']>0
assert LABEL_TOKEN_WEIGHT>0 and AUX_TOKEN_WEIGHT>0
assert SECTION_ALPHA is None or 0<=SECTION_ALPHA<=1
'''
    if version=='6.1':
        resolved=resolved.replace(
            "if STUDENT_VERSION<5:CLEANING={'mode':'off','retain_fraction':1.0}\n"
            "if STUDENT_VERSION<6:BRIDGE={'mode':'off','pairs':0,'task_scale':0.1}\n",
            "# V6.1 inherits V4 + bridge; H3 is disabled, not an exposed option.\n"
            "assert STUDENT_VERSION=='6.1'\n"
            "CLEANING={'mode':'off','retain_fraction':1.0}\n")
        resolved+='''assert set(EVIDENCE_BALANCE)=={'max_gap','allow_smaller_quota'}
assert 0<=EVIDENCE_BALANCE['max_gap']<=1
assert isinstance(EVIDENCE_BALANCE['allow_smaller_quota'],bool)
'''
    if 'RUN_STRATEGIES=[STRATEGY]' in setup:
        a=setup.index('RUN_STRATEGIES=[STRATEGY]');b=setup.index('assert torch.cuda.is_available()',a)
        setup=setup[:a]+resolved+'\n'+setup[b:]
    else:setup=setup.replace("assert torch.cuda.is_available()",resolved+"\nassert torch.cuda.is_available()",1)
    if version=='6.1':
        if "('scipy'," not in setup:
            setup=setup.replace('REQUIRED_PACKAGES = [', "REQUIRED_PACKAGES = [('scipy', '>=1.15,<2'), ",1)
        setup=setup.replace(
            "assert TEACHER_PRIORITY_POLICY=='high_then_low_v1', 'Chỉ hỗ trợ priority high trước low.'",
            "assert TEACHER_PRIORITY_POLICY=='balanced_high_preference_v1', 'V6.1 dùng balanced selection, ưu tiên High.'")
    sources['setup']=setup
    sources['teacher_data']=drop_definitions(sources['teacher_data'],{'import_hard_rationales'})
    sources['student_functions']=patch_review_callbacks(patch_functions(sources['student_functions']))
    if "expected_steps=SUDO_CONTEXT['budget']['total_optimizer_steps']" not in sources['student_functions']:
        sources['student_functions']=sources['student_functions'].replace(
            '    train_output=trainer.train()\n',
            "    train_output=trainer.train()\n"
            "    expected_steps=SUDO_CONTEXT['budget']['total_optimizer_steps']\n"
            "    actual_steps=trainer.state.global_step\n"
            "    assert actual_steps==expected_steps, f'Optimizer budget mismatch: {actual_steps} != {expected_steps}'\n"
            "    if trainer.is_world_process_zero():print('OPTIMIZER BUDGET: actual=',actual_steps,'expected=',expected_steps,flush=True)\n")
        sources['student_functions']=sources['student_functions'].replace(
            "'training_examples':len(encoded),'completed_epochs'",
            "'enhancement_manifest':SUDO_CONTEXT,'actual_optimizer_steps':actual_steps,\n                             'training_examples':len(encoded),'completed_epochs'")
    sources['enhancements']=RUNTIME.read_text()+"\nremember_worker_cell('enhancements')\n"
    if version=='6.1':
        for role in ('settings','setup','enhancements'):
            sources[role]=without_swap(sources[role])
    driver=sources['driver']
    # Keep established DDP, reporting and inference orchestration; replace only experiment builder.
    driver=driver[:driver.index('def run_student_format():')]
    driver=drop_definitions(driver,{'baseline_checkpoint'})
    driver=driver.replace("'metrics','student_functions']","'metrics','student_functions','enhancements']")
    sources['driver']=driver+'''def run_student_format():
    supervision=import_full_rationales()
    tok=AutoTokenizer.from_pretrained(STUDENT_MODEL,use_fast=True)
    records,info=build_training_records(supervision,tok)
    payload=prepare_enhancement_payload(tok,records,info)
    write_json(ROOT/'teacher_priority_selection.json',info)
    examples=[r['example'] for r in records]
    print_examples('TRAIN PREVIEW',examples,tok)
    for split in PREP_SPLITS:
        report_prompt_lengths(split,tok,prepared[split],task=STRATEGY if STRATEGY=='label_first' else 'label')
    del tok;gc.collect()
    adapter=run_training(STRATEGY,examples,validation_task=STRATEGY if STRATEGY=='label_first' else 'label')
    evaluate_run(STRATEGY,adapter,task=STRATEGY if STRATEGY=='label_first' else 'label')

for ACTIVE_LABEL_FORMAT in LABEL_FORMAT:
    ROOT=BASE_ROOT/ACTIVE_LABEL_FORMAT;ROOT.mkdir(parents=True,exist_ok=True)
    configure_student_prompts();configure_student_data();configure_student_metrics()
    run_student_format()
'''
    titles={'settings':'0. Settings','prompts':'1. System prompts','setup':'2. Setup và dataset',
            'data':'3. Review pairs và Gold','metrics':'4. Evaluation theo baseline',
            'student_functions':'5. Training, validation, checkpoints và inference',
            'teacher_data':'6. Revalidate Teacher V4 JSONL','enhancements':'7. Loss, curriculum, swap và enhancements',
            'driver':'8. Chạy experiment'}
    lineage=('V6.1: kế thừa trực tiếp V4 + H5 bridge/replay; chọn evidence cân bằng theo aspect, ưu tiên High; không có H3 Token Cleaning, không cần V5.\n'
             if version=='6.1' else
             'V4: H1 (Label-First), H4, H6; V5 kế thừa và thêm H3; V6 kế thừa và thêm H5.\n')
    cells=[{'cell_type':'markdown','metadata':{},'source':[f'# SUDO — Student {strategy} V{version}\n\n',
            'Evidence + semantic, joint four-label prediction. Standalone Kaggle notebook: chỉ upload file này.\n',
            lineage,
            'Mọi scoring chỉ dùng train. Validation/test vẫn reviews-only; evaluation giữ nguyên.\n']}]
    for role in titles:
        cells.append({'cell_type':'markdown','metadata':{},'source':['## '+titles[role]+'\n']})
        cells.append({'cell_type':'code','execution_count':None,'metadata':{'sudo_role':role},'outputs':[],
                      'source':sources[role].splitlines(keepends=True)})
    n['cells']=cells
    for i,c in enumerate(cells):
        if c['cell_type']=='code':compile(''.join(c['source']),f'{strategy}V{version}:cell{i}','exec')
    return n


def main():
    original=BASE/'student_v4/SUDO_Student_Distillation_V4.ipynb'
    canonical=BASE/'student_v4/SUDO_Student_Rationale_V4.ipynb'
    source=canonical if canonical.exists() else original
    base=json.loads(source.read_text())
    for version in (4,6,'6.1'):
        for strategy,title in (('rationale','Rationale'),('label_first','LabelFirst')):
            version_tag=str(version).replace('.','_')
            major=str(version).split('.')[0]
            folder=BASE/('student_v'+major)
            folder.mkdir(exist_ok=True)
            path=folder/f'SUDO_Student_{title}_V{version_tag}.ipynb'
            n=notebook(base,version,strategy)
            path.write_text(json.dumps(n,ensure_ascii=False,indent=1)+'\n')
            print(path.name)
    if original.exists():original.unlink()  # Replaced by the clearly named Rationale V4.


if __name__=='__main__':main()
