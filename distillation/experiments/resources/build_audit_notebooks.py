"""Generate standalone audit copies; preserve parent prompts, objective and sampling."""
import ast
import copy
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent/'training'
SPECS = [
    ('SUDO_Student_Rationale_V3_1', 'SUDO_Student_Rationale_V3_1_0', 'rationale31', '3.1.0', 'rationale'),
    ('SUDO_Student_LabelFirst_V3_1', 'SUDO_Student_LabelFirst_V3_1_0', 'label31', '3.1.0', 'label_first'),
    ('SUDO_Student_LabelFirst_V3', 'SUDO_Student_LabelFirst_V3_0_0', 'label30', '3.0.0', 'label_first'),
]
TEACHER = '/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl'
GPT_REFERENCE_QUOTAS = {'rationale31':1660,'label31':1200,'label30':2213}


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Expected exactly one occurrence, found {text.count(old)}: {old[:90]}')
    return text.replace(old, new, 1)


def change_function(source, name, transform):
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
    lines = source.splitlines(keepends=True)
    lines[node.lineno-1:node.end_lineno] = [transform(''.join(lines[node.lineno-1:node.end_lineno]))]
    return ''.join(lines)


def build(write=True):
    runtime = (HERE/'supervision_audit.py').read_text()
    v4_names={'v4_validated_supervision','v4_evidence_chunk_is_v3_grounded',
              'v4_inferred_v3_priority_reasons','v4_teacher_priority'}
    support={}
    donor=json.loads((TRAINING/'student_v3/SUDO_Student_LabelFirst_V3_1.ipynb').read_text())
    for cell in donor['cells']:
        if cell['cell_type']!='code':continue
        source=''.join(cell['source'])
        for node in ast.parse(source).body:
            if isinstance(node,ast.FunctionDef) and node.name in v4_names:
                support[node.name]=ast.get_source_segment(source,node)
    if set(support)!=v4_names:raise ValueError('Missing shared V4 importer definitions.')
    built = []
    for parent, child, mode, version, strategy in SPECS:
        path = next(TRAINING.rglob(parent+'.ipynb'))
        original = json.loads(path.read_text()); nb = copy.deepcopy(original)
        for cell in nb['cells']:
            if cell['cell_type'] != 'code': continue
            s = ''.join(cell['source'])
            if "remember_worker_cell('settings')" in s:
                tree = ast.parse(s); lines = s.splitlines(keepends=True)
                replacements = {'TEACHER_FULL_PATH':repr(TEACHER),
                                'OUTPUT_DIR':repr('/kaggle/working/'+child.lower()+'_gpt0611_high'),
                                'STUDENT_VERSION':repr(version),'MAX_EVIDENCE_WORDS':'14',
                                'HIGH_PRIORITY_MAX_EVIDENCE_WORDS':'12'}
                if mode == 'label30':replacements['LABEL_ONLY_FRACTION']='0.60'
                else:
                    replacements.update(TEACHER_DATA_VERSION='4',
                        EVIDENCE_PAIRS='1660' if mode=='rationale31' else '1200',
                        EVIDENCE_BALANCE=repr({'max_gap':0.05,'allow_smaller_quota':False}))
                for node in reversed(tree.body):
                    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in replacements:
                        lines[node.lineno-1:node.end_lineno] = [node.targets[0].id+' = '+replacements[node.targets[0].id]+'\n']
                s = ''.join(lines)
                quota_name='LABEL_ONLY_FRACTION' if mode=='label30' else 'EVIDENCE_PAIRS'
                quota=next(n for n in ast.parse(s).body if isinstance(n,ast.Assign)
                           and isinstance(n.targets[0],ast.Name) and n.targets[0].id==quota_name)
                lines=s.splitlines(keepends=True)
                lines.insert(quota.end_lineno,
                    'HIGH_PRIORITY_ONLY = True  # Chỉ High; thiếu quota thì lấy hết High, không dùng Low hoặc lặp mẫu.\n'
                    'MIN_EVIDENCE_PAIRS = 1  # Cho phép ít hơn 1200 theo yêu cầu High-only; vẫn cần ít nhất một High.\n')
                s=''.join(lines)
                if s.startswith('#'):s=s.split('\n',1)[1]
                if mode == 'label30':
                    s = 'STUDENT_VERSION = "3.0.0"\nTEACHER_DATA_VERSION = 4\nHIGH_PRIORITY_MAX_EVIDENCE_WORDS = 12\nSELECTION_SEED = 42\n'+s
                s = '# Teacher GPT 06/11 preset: High gồm contiguous evidence tối đa 12 từ/review/aspect; cân bằng nhãn max_gap=0.05.\n'+s
                s = s.replace("remember_worker_cell('settings')", f'''AUDIT_PARENT_VERSION = {'3.0' if mode=='label30' else '3.1'!r}
AUDIT_MODE = {mode!r}
AUDIT_STRATEGY = {strategy!r}
# comparison_* is postprocessing-only; it never changes the training cache key.
SUPERVISION_AUDIT = {{"enabled": True, "sample_batches": 2, "comparison_predictions_path": None,
    "comparison_split": "validation", "comparison_current_checkpoint": "best",
    "comparison_baseline_checkpoint": "from_file"}}
remember_worker_cell('settings')''')
            if mode=='label30' and 'def configure_student_prompts():' in s:
                s=change_function(s,'configure_student_prompts',lambda f:once(f,
                    '    RATIONALE_CONTRACT = f"sudo_{TEACHER_CONDITION}_evidence_v3"',
                    '    assert TEACHER_DATA_VERSION in {3,4}\n'
                    '    RATIONALE_CONTRACT = f"sudo_{TEACHER_CONDITION}_evidence_v{TEACHER_DATA_VERSION}"'))
            if 'class ResponseCollator:' in s:
                s = change_function(s, 'ResponseCollator', lambda f:once(f,'        return out','        return audit_collate(out, items)'))
                if mode != 'label30':
                    # Observe the already calculated unreduced loss, with no change to its reduction.
                    s = change_function(s, 'fixed_pair_loss', lambda f:once(f,'    valid=targets.ne(-100);main=',
                        '    audit_loss_observe(ce,targets,groups=groups)\n    valid=targets.ne(-100);main=')
                        if mode=='label31' else once(f,'    main=(valid & group.eq(1)).any(1);',
                        '    audit_loss_observe(ce,targets,groups=group)\n    main=(valid & group.eq(1)).any(1);'))
                else:
                    s = change_function(s,'LabelFirstWeightedTrainer',lambda f:once(f,'        mask=targets.ne(-100); weighted=weights*mask',
                        '        audit_loss_observe(loss_tok,targets,weights=weights)\n        mask=targets.ne(-100); weighted=weights*mask'))
                s = change_function(s, 'train_run', lambda f:once(once(once(f,
                    '    assert encoded and all(any(t!=-100 for t in x[\'labels\']) for x in encoded)',
                    '    assert encoded and all(any(t!=-100 for t in x[\'labels\']) for x in encoded)\n    audit_prepare_training(tok,examples,encoded,folder,name)'),
                    '    train_output=trainer.train()', '    audit_attach_trainer(trainer)\n    train_output=trainer.train()'),
                    '    return adapter_path','    audit_flush()\n    return adapter_path'))
                s = change_function(s,'EpochCheckpointCallback',lambda f:once(f,
                    "            write_json(destination/'checkpoint_metadata.json',metadata)",
                    "            metadata.update({'student_version':STUDENT_VERSION,'parent_student_version':AUDIT_PARENT_VERSION,\n"
                    "                'audit_revision':AUDIT_REVISION,'minimum_evidence_pairs':MIN_EVIDENCE_PAIRS})\n"
                    "            write_json(destination/'checkpoint_metadata.json',metadata)"))
                if mode == 'rationale31':
                    s = change_function(s,'predict_labels',lambda f:once(f,
                        "            outputs.extend(tok.batch_decode(generated[:,ids['input_ids'].shape[1]:],skip_special_tokens=True))",
                        "            decoded=tok.batch_decode(generated[:,ids['input_ids'].shape[1]:],skip_special_tokens=True)\n            outputs.extend(decoded)"))
                s = change_function(s,'predict_labels',lambda f:once(once(f,
                    "            decoded=tok.batch_decode(generated[:,ids['input_ids'].shape[1]:],skip_special_tokens=True)",
                    "            decoded=tok.batch_decode(generated[:,ids['input_ids'].shape[1]:],skip_special_tokens=True)\n            audit_capture_generation(batch,decoded,generated[:,ids['input_ids'].shape[1]:],tok.eos_token_id,MAX_LABEL_NEW_TOKENS)"),
                    '    return outputs', '    audit_flush_generation()\n    return outputs'))
                s = change_function(s,'inference_report',lambda f:once(f,'    return pred,metric,loss',
                    '    audit_inference(name,rows,pred,metric)\n    return pred,metric,loss'))
                s = change_function(s,'evaluate_run',lambda f:once(f,'    return metric','    audit_finalize()\n    return metric'))
                # Training-event semantics remain revision 1.1; revision 1.2 only changes postprocessing.
                # Keep no-audit adapters separate, but never invalidate training for comparison settings.
                s = s.replace("'student_review_revision':STUDENT_REVIEW_REVISION", "'supervision_audit_revision':'1.1', 'supervision_audit_config':audit_training_config(),'student_review_revision':STUDENT_REVIEW_REVISION")
                def training_cache(f):
                    node=next(n for n in ast.parse(f).body[0].body if isinstance(n,ast.Assign)
                              and any(isinstance(t,ast.Name) and t.id=='key' for t in n.targets))
                    if not isinstance(node.value,ast.Call) or not isinstance(node.value.args[0],ast.Dict):
                        raise ValueError('Expected the parent training-key dictionary.')
                    config=ast.get_source_segment(f,node.value.args[0])
                    lines=f.splitlines(keepends=True)
                    lines[node.lineno-1:node.end_lineno]=['    key_config='+config+'\n    key=signature(key_config)\n']
                    f=once(''.join(lines),"json.loads(manifest.read_text()).get('key')==key",
                           "json.loads(manifest.read_text()).get('key') in audit_compatible_training_keys(key_config)")
                    return once(f,"'key':key,","'key':key,'training_cache_config':key_config,"
                        "'student_version':STUDENT_VERSION,'strategy':AUDIT_STRATEGY,'audit_revision':AUDIT_REVISION,"
                        "'minimum_evidence_pairs':MIN_EVIDENCE_PAIRS,")
                s = change_function(s,'train_run',training_cache)
            if 'def import_full_rationales():' in s:
                if mode=='label30':
                    s=change_function(s,'validated_manual_chat_supervision',lambda f:support['v4_validated_supervision'])
                    priority_support='\n\n'.join(support[name] for name in (
                        'v4_evidence_chunk_is_v3_grounded','v4_inferred_v3_priority_reasons','v4_teacher_priority'))
                    s=change_function(s,'manual_chat_teacher_priority',lambda f:priority_support)
                    s=s.replace('validated_manual_chat_supervision(rec,row)','v4_validated_supervision(rec,row)')
                    s=s.replace('manual_chat_teacher_priority(rec,row,normalized)','v4_teacher_priority(rec,row,normalized)')
                    s=change_function(s,'validated_supervision',lambda f:once(f,
                        'def validated_supervision(rec,row):',
                        'def validated_supervision(rec,row):\n'
                        '    if TEACHER_DATA_VERSION==4:return v4_validated_supervision(rec,row)'))
                    s=change_function(s,'teacher_priority',lambda f:once(f,
                        'def teacher_priority(rec,row,normalized):',
                        'def teacher_priority(rec,row,normalized):\n'
                        '    if TEACHER_DATA_VERSION==4:return v4_teacher_priority(rec,row,normalized)'))
                s=change_function(s,'v4_teacher_priority',lambda f:once(f,
                    '    inferred = v4_inferred_v3_priority_reasons(rec, row, normalized)',
                    '''    inferred = v4_inferred_v3_priority_reasons(rec, row, normalized)
    # Reclassify only the native 13-14-word records whose sole source Low reason is length.
    # Inferred checks still reject noncontiguous chunks, repaired layout and recovered data.
    source_reasons = set(rec.get('priority_reasons') or [])
    max_side_words = max((sum(len(chunk.split()) for chunk in value.split(';'))
        for sides in normalized.values() for value in sides.values() if value != 'NONE'), default=0)
    if (not is_complete_manual_chat_evidence(rec) and rec.get('quality_status') == 'accepted'
            and declared == 'low' and source_reasons == {'evidence_words_over_v3_limit'}
            and not inferred and 12 < max_side_words <= min(14, HIGH_PRIORITY_MAX_EVIDENCE_WORDS, MAX_EVIDENCE_WORDS)):
        return ('high', ['passes_contiguous_evidence_max14', 'promoted_length_only_13_14'], None)'''))
                def instrument_import(f):
                    f = once(f,'    path=find_teacher_file(TEACHER_FULL_PATH)',
                             "    path=find_teacher_file(TEACHER_FULL_PATH)\n    audit_import_begin(path,{r['id']:r for r in prepared['train']})")
                    # Observe exactly the existing rejection/priority resolution, without new validation calls.
                    f = once(f,'normalized,problem=validated_supervision(rec,row)\n'+('            ' if mode!='label30' else '        ')+'if problem:rejected[problem]+=1;continue',
                        'normalized,problem=validated_supervision(rec,row)\n'+('            ' if mode!='label30' else '        ')+
                        "if problem:audit_import_rejected(rec,row,line_number,problem,'validation');rejected[problem]+=1;continue")
                    f = once(f,'priority,reasons,problem=teacher_priority(rec,row,normalized)\n'+('            ' if mode!='label30' else '        ')+'if problem:rejected[problem]+=1;continue',
                        'priority,reasons,problem=teacher_priority(rec,row,normalized)\n'+('            ' if mode!='label30' else '        ')+
                        "if problem:audit_import_rejected(rec,row,line_number,problem,'priority');rejected[problem]+=1;continue")
                    indent='                ' if mode!='label30' else '            '
                    f = once(f,indent+"result[row['id']]=candidate",indent+"result[row['id']]=candidate\n"+indent+'audit_import_chosen(rec,row,candidate,line_number)')
                    return once(f,"else:rejected['duplicate ID lower/equal priority']+=1",
                                "else:audit_import_duplicate(rec,row,line_number);rejected['duplicate ID lower/equal priority']+=1")
                s = change_function(s,'import_full_rationales',instrument_import)
            if 'def select_combined_examples(' in s:
                def high_only_selection(f):
                    if mode=='label30':
                        return once(f,'    high = list(high); low = list(low)',
                            '    high = list(high); low = list(low)\n'
                            '    if HIGH_PRIORITY_ONLY:\n'
                            '        low=[]; desired=min(desired,len(high))')
                    f=once(f,'    entries={','    if HIGH_PRIORITY_ONLY:low=[]\n    entries={')
                    return once(f,'    return [(entries[i][0],i,entries[i][1]) for i in ids],audit',
                        "    audit['high_priority_only']=HIGH_PRIORITY_ONLY\n"
                        "    audit['balance_constraint_enforced']=EVIDENCE_BALANCE['max_gap']<1.0\n"
                        "    if HIGH_PRIORITY_ONLY and len(ids)<desired:audit['status']='all_available_high_under_requested_quota'\n"
                        '    return [(entries[i][0],i,entries[i][1]) for i in ids],audit')
                s=change_function(s,'select_combined_examples',high_only_selection)
            if "names=['settings','prompts','setup','data','metrics','student_functions']" in s:
                s = s.replace("names=['settings','prompts','setup','data','metrics','student_functions']",
                              "names=['settings','prompts','setup','data','metrics','student_functions','supervision_audit']")
                if mode == 'label30':
                    s=change_function(s,'build_label_first_examples',lambda f:once(f,
                        "    assert abs(info['actual_label_only_fraction']-LABEL_ONLY_FRACTION) <= 1/max(1, len(examples))",
                        "    info.update(high_priority_only=HIGH_PRIORITY_ONLY,evidence_pairs_requested=desired,\n"
                        "                quota_reduced=len(selected)<desired)\n"
                        "    if HIGH_PRIORITY_ONLY and len(selected)<desired:\n"
                        "        assert len(selected)==len(high) and not repeated and not low_ids\n"
                        "    else:\n"
                        "        assert abs(info['actual_label_only_fraction']-LABEL_ONLY_FRACTION) <= 1/max(1,len(examples))"))
                    s = change_function(s,'build_label_first_examples',lambda f:once(f,
                        '    random.Random(SEED).shuffle(examples)',
                        "    global AUDIT_ORDERED_PAIR_IDS\n    audit_ids=[row['id'] for row in prepared['train']]+[row_id for _,row_id,_ in selected]\n    audit_tagged=list(zip(audit_ids,examples))\n    random.Random(SEED).shuffle(audit_tagged)\n    AUDIT_ORDERED_PAIR_IDS=[row_id for row_id,_ in audit_tagged]\n    examples=[example for _,example in audit_tagged]"))
                    s = change_function(s,'run_training',lambda f:once(f,
                        "write_json(spec_path,{'name':name,'examples_path':str(examples_path),",
                        "write_json(spec_path,{'name':name,'examples_path':str(examples_path),'audit_ordered_pair_ids':AUDIT_ORDERED_PAIR_IDS,"))
                    s = once(s,"        examples=json.loads(Path(spec['examples_path']).read_text())",
                        "        AUDIT_ORDERED_PAIR_IDS=spec['audit_ordered_pair_ids']\n        examples=json.loads(Path(spec['examples_path']).read_text())")
                build_name='build_paired_examples' if mode=='rationale31' else 'build_label_first_examples'
                def minimum_evidence(f):
                    line=next(line for line in f.splitlines() if 'selected' in line and '=select_combined_examples(' in line.replace(' ',''))
                    return once(f,line,line+'\n    require_minimum_evidence_pairs(selected)')
                s = change_function(s,build_name,minimum_evidence)
                s = change_function(s,'run_student_format',lambda f:once(f,
                    '    examples, mix_info, preview = ', '    audit_write_import_metadata(supervision)\n    examples, mix_info, preview = '))
                s = change_function(s,'run_training',lambda f:once(f,
                    "write_json(spec_path,{'name':name,'examples_path':str(examples_path),",
                    "write_json(spec_path,{'name':name,'examples_path':str(examples_path),'audit_teacher_metadata_path':globals().get('AUDIT_TEACHER_METADATA_PATH'),"))
                s = once(s,"        examples=json.loads(Path(spec['examples_path']).read_text())",
                    "        AUDIT_TEACHER_METADATA_PATH=spec.get('audit_teacher_metadata_path')\n        examples=json.loads(Path(spec['examples_path']).read_text())")
            compile(s, child, 'exec')
            cell['source'] = s.splitlines(keepends=True); cell['outputs'] = [];cell['execution_count'] = None
        index = next(i for i,c in enumerate(nb['cells']) if c['cell_type']=='code' and "remember_worker_cell('student_functions')" in ''.join(c['source']))
        audit_cell = {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],
                      'id':'supervision-audit','source':(runtime+"\nremember_worker_cell('supervision_audit')\n").splitlines(keepends=True)}
        nb['cells'].insert(index+1, audit_cell)
        nb['cells'].insert(index+1,{'cell_type':'markdown','metadata':{},'id':'audit-description','source':[
            '### Supervision audit (no extra model calls)\n',
            'Bật sẵn trong cell settings. Giữ nguyên objective; selection theo priority/quota trong Settings. '
            'Sau test, tải `semantic/'+strategy+'/supervision_audit_bundle.zip`. '
            'CE là teacher-forced trên train; không phải chất lượng evidence tự sinh hay attribution.\n']})
        nb['metadata']['supervision_audit'] = {'version':version,'parent':path.name,
            'parent_sha256':hashlib.sha256(path.read_bytes()).hexdigest(), 'mode':mode,'audit_revision':'1.2',
            'training_instrumentation_revision':'1.1','teacher_family':'gpt','teacher_contract_version':4,
            'reference_gpt_evidence_pairs':GPT_REFERENCE_QUOTAS[mode]}
        settings_source=next(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'
                             and "remember_worker_cell('settings')" in ''.join(c['source']))
        preset_names={'STUDENT_MODEL','DATASET_PATH','TEACHER_FULL_PATH','OUTPUT_DIR',
                      'EVIDENCE_PAIRS','MIN_EVIDENCE_PAIRS','LABEL_ONLY_FRACTION',
                      'TEACHER_DATA_VERSION','MAX_EVIDENCE_WORDS','HIGH_PRIORITY_MAX_EVIDENCE_WORDS',
                      'HIGH_PRIORITY_ONLY','EVIDENCE_BALANCE'}
        defaults={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(settings_source).body
                  if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in preset_names}
        objective={'rationale31':'fixed_pair_dual_task_ce_v31','label31':'fixed_pair_additive_section_ce_v31',
                   'label30':'label_first_full_target_offset_alignment_v3'}[mode]
        nb['metadata']['sudo_notebook_version']=child.lower()+'_supervision_audit'
        nb['metadata']['sudo_experiment']={'version':version,'strategy':strategy,'objective':objective,
            'parent':path.name,'parent_version':'3.0' if mode=='label30' else '3.1',
            'preset_defaults':defaults,'teacher_model':'gpt-0611',
            'native_high_priority_policy':'contiguous_max14_length_only_promotion_v1',
            'teacher_contract':'sudo_gold_evidence_v4','reference_gpt_evidence_pairs':GPT_REFERENCE_QUOTAS[mode]}
        nb['cells'][0]['source'] = [f'# {child}\n',f'Audit copy of `{parent}`. '
            'Teacher GPT 06/11 preset (also compatible with Qwen3-8B V4/P6). Same objective and GPT Student prompts; '
            'current preset overrides are in Settings.\n']
        nb['cells'].append({'cell_type':'markdown','metadata':{},'id':'comparison-only-help','source':[
            '### Comparison only — run separately after training\n',
            'Change `comparison_*` in `SUPERVISION_AUDIT`, then run `audit_compare_saved(...)` below. '
            'It reads saved predictions/manifest only; it does not train, infer, scan events or rebuild the bundle. '
            'Use a writable `output_dir` when the run is attached under `/kaggle/input/`. '
            'The example is commented out so Run All keeps its normal training flow.\n']})
        nb['cells'].append({'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],
            'id':'comparison-only-example','source':[
                '# After setting comparison_predictions_path/split/checkpoint selectors:\n',
                '# audit_compare_saved(\n',
                '#     Path(OUTPUT_DIR) / "semantic" / AUDIT_STRATEGY / "supervision_audit",\n',
                '#     output_dir=Path(OUTPUT_DIR) / "comparison_only",\n',
                '# )\n']})
        output = TRAINING/'student_v3'/(child+'.ipynb')
        output.parent.mkdir(exist_ok=True)
        if write: output.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
        built.append((output,nb))
    return built


if __name__ == '__main__':
    for path,_ in build():print(path.name)
