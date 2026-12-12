"""Embedded into the six standalone Student notebooks; no external Kaggle import."""

TASK_IDS={'label':0,'evidence':1,'combined':2,'bridge':3,'replay':4}
DIAGNOSTIC_NAMES=('main_label_ce','aux_ce','bridge_loss_unscaled','replay_loss_unscaled',
    'objective','main_label_contribution','aux_contribution','bridge_contribution','replay_contribution')

def load_student(adapter=None,train=False):
    tok=AutoTokenizer.from_pretrained(STUDENT_MODEL,use_fast=True)
    if tok.pad_token is None:tok.pad_token=tok.eos_token
    if adapter:reference_identity(adapter)
    dtype=torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    quant=(BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype) if QUANT_4BIT else None)
    model=AutoModelForCausalLM.from_pretrained(STUDENT_MODEL,quantization_config=quant,
                                             dtype=dtype,device_map={'':LOCAL_RANK})
    model.config.use_cache=not train
    if train:
        if QUANT_4BIT:
            model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=TRAIN['gradient_checkpointing'],
                                                 gradient_checkpointing_kwargs={'use_reentrant':False})
        if adapter:model=PeftModel.from_pretrained(model,str(adapter),is_trainable=True)
        else:
            model=get_peft_model(model,LoraConfig(r=LORA_R,lora_alpha=LORA_ALPHA,lora_dropout=LORA_DROPOUT,
                bias='none',task_type='CAUSAL_LM',target_modules=TRAIN['lora_targets']))
        model.enable_input_require_grads()
    elif adapter:model=PeftModel.from_pretrained(model,str(adapter))
    return model,tok


def label_example(row):
    if STRATEGY=='label_first':return LABEL_FIRST_SYSTEM,label_first_user(row),row['gold']
    return LABEL_SYSTEM,label_user(row),row['gold']

def format_evidence(supervision):
    return '\n'.join(f'{a}: Review 1: {supervision[a]["review_1"]} | Review 2: {supervision[a]["review_2"]}' for a in ASPECTS)

def format_bridge_evidence(supervision):
    return '\n'.join(f'{a}: Review 1: {"[unquoted]" if supervision[a]["review_1"]=="NONE" else supervision[a]["review_1"]} | '
                     f'Review 2: {"[unquoted]" if supervision[a]["review_2"]=="NONE" else supervision[a]["review_2"]}' for a in ASPECTS)


def swap_label_row(row):
    result=dict(row)
    result['reviewText_1'],result['reviewText_2']=row['reviewText_2'],row['reviewText_1']
    for a in ASPECTS:
        value=numeric_gold(row[a]);result[a]=-value if value in (-1,1) else value
    result['input']=f'Review 1:\n{shorten_review(result["reviewText_1"])}\n\nReview 2:\n{shorten_review(result["reviewText_2"])}'
    result['gold']=gold_line(result)
    return result  # Keep parent id/hash; orientation is separate metadata.


def make_record(row,task,system,user,target,priority=None,orientation='original',scale=1.0):
    return {'source_id':row['id'],'sample_hash':row['sample_hash'],'task':task,
            'priority':priority,'orientation':orientation,'task_scale':scale,
            'example':[system,user,target]}


def balanced_evidence_ids(rows, candidates, quota, seed, max_gap=0.03, allow_smaller_quota=True):
    import hashlib
    import json
    import math
    import random
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    import scipy

    aspects = ('appearance', 'aroma', 'palate', 'taste')
    labels = ('R1', 'R2', 'SAME', 'MISSING')
    if not 0 <= max_gap <= 1 or type(quota) is not int or quota < 0:
        raise ValueError('Invalid balance tolerance/quota.')
    by_id = {r['id']: r for r in rows}
    if len(by_id) != len(rows) or not set(candidates).issubset(by_id):
        raise ValueError('Duplicate train IDs or unknown Teacher IDs.')
    ids = sorted(candidates)
    if any(candidates[i]['priority'] not in {'high', 'low'} for i in ids):
        raise ValueError('Unknown Teacher priority.')
    gold = {i: dict(part.split('=', 1) for part in r['gold'].split()) for i, r in by_id.items()}
    if any(set(gold[i]) != set(aspects) or any(v not in labels for v in gold[i].values()) for i in gold):
        raise ValueError('Expected four semantic Gold labels.')
    n = len(rows)
    cells = [(a, label) for a in aspects for label in labels]
    totals = np.array([sum(gold[i][a] == label for i in by_id) for a, label in cells])
    matrix = np.array([[gold[i][a] == label for i in ids] for a, label in cells], dtype=float)
    if not ids:
        matrix = np.zeros((16, 0), dtype=float)

    def distribution(selected):
        selected = set(selected)
        result = []
        for (aspect, label), total in zip(cells, totals):
            count = sum(gold[i][aspect] == label for i in selected)
            with_rate = count / len(selected) if selected else None
            without_rate = (int(total) - count) / (n - len(selected)) if n > len(selected) else None
            result.append({'aspect': aspect, 'label': label, 'all_count': int(total),
                           'with_evidence_count': count, 'without_evidence_count': int(total) - count,
                           'with_evidence_fraction': with_rate, 'without_evidence_fraction': without_rate,
                           'absolute_gap': abs(with_rate - without_rate)
                           if with_rate is not None and without_rate is not None else None})
        return result

    # Reference reproduces old high-first policy, for an honest before/after audit.
    rng = random.Random(seed)
    high = [i for i in ids if candidates[i]['priority'] == 'high']
    low = [i for i in ids if candidates[i]['priority'] == 'low']
    rng.shuffle(high)
    rng.shuffle(low)
    requested = min(quota, n, len(ids))
    before = distribution((high + low)[:requested])
    if requested == 0 or requested == n:
        selected = ids[:requested]
        status = 'no_two_nonempty_groups'
        attempts = []
    else:
        # One low example costs more than all tie-break terms combined. Quality is
        # preferred *subject to* the marginal constraints, not ahead of balance.
        rng = random.Random(seed)
        costs = np.array([(n + 1 if candidates[i]['priority'] == 'low' else 0) + rng.random()
                          for i in ids])
        available = matrix.sum(axis=1)
        selected = None
        attempts = []
        k = requested
        while k > 0:
            center = totals * k / n
            # Exact bounds for |s/k - (total-s)/(n-k)| <= max_gap.
            slack = max_gap * k * (n - k) / n
            lower = np.maximum(0, np.ceil(center - slack - 1e-9))
            upper = np.minimum(available, np.floor(center + slack + 1e-9))
            impossible = bool(np.any(lower > upper) or np.any(lower > available))
            if impossible:
                attempts.append({'quota': k, 'status': 'marginal_capacity_infeasible'})
            else:
                constraint = LinearConstraint(np.vstack([np.ones(len(ids)), matrix]),
                                              np.r_[k, lower], np.r_[k, upper])
                result = milp(costs, integrality=np.ones(len(ids)), bounds=Bounds(0, 1),
                              constraints=constraint,
                              options={'presolve': True, 'mip_rel_gap': 0.0, 'node_limit': 2000})
                attempts.append({'quota': k, 'status': int(result.status), 'message': result.message})
                # Accept an integral feasible incumbent even if quality minimization
                # reaches its deterministic node budget. Validate all constraints.
                if result.x is not None and np.max(np.abs(result.x - np.rint(result.x))) < 1e-6:
                    chosen = [i for i, x in zip(ids, result.x) if x > 0.5]
                    measured = distribution(chosen)
                    if len(chosen) == k and max(r['absolute_gap'] for r in measured) <= max_gap + 1e-9:
                        selected = chosen
                        status = 'optimal_quality_within_tolerance' if result.success else 'feasible_node_budget'
                        break
                elif result.status != 2:
                    raise ValueError('Balance solver found no feasible incumbent; do not silently change quota: '
                                     + result.message)
            if not allow_smaller_quota:
                raise ValueError(f'Evidence quota {requested} cannot satisfy max_gap={max_gap}; '
                                 'add compatible valid Teacher data or explicitly allow a smaller quota.')
            # Capacity checks are cheap: retain the largest quota passing those.
            # If joint constraints fail, shrink deterministically by 5%; no claim
            # that the resulting quota is the mathematically largest feasible one.
            k = k - 1 if impossible else max(0, math.floor(k * .95))
        if selected is None:
            raise ValueError('No nonempty balanced evidence subset; more compatible Teacher data required.')
    after = distribution(selected)
    valid_gaps = [r['absolute_gap'] for r in after if r['absolute_gap'] is not None]
    if valid_gaps and max(valid_gaps) > max_gap + 1e-9:
        raise AssertionError('Selected evidence composition exceeds tolerance.')
    audit = {'policy': 'four_aspect_gold_marginals_v1', 'seed': seed, 'scipy_version': scipy.__version__,
             'requested_quota': quota, 'available_candidates': len(ids), 'selected_quota': len(selected),
             'quota_reduced': len(selected) < min(quota, n), 'max_gap_allowed': max_gap,
             'max_gap_before': max((r['absolute_gap'] or 0) for r in before),
             'max_gap_after': max(valid_gaps, default=None), 'status': status,
             'quality_preference': 'minimize_low_subject_to_balance',
             'attempt_count': len(attempts), 'solver_attempts': [a for a in attempts if isinstance(a['status'], int)],
             'before': before, 'after': after,
             'selected_ids_sha256': hashlib.sha256(json.dumps(sorted(selected)).encode()).hexdigest()}
    return sorted(selected), audit

def balanced_evidence_mix(labels, high_rationales, low_rationales, label_fraction, seed, rows):
    """V6.1: unique evidence IDs, balanced against source pairs without evidence."""
    if not 0 < label_fraction <= 1:
        raise ValueError('LABEL_FRACTION phải trong (0, 1].')
    entries={}
    for priority,pool in (('high',high_rationales),('low',low_rationales)):
        for row_id,example in pool:
            if row_id in entries:raise ValueError(f'Duplicate Teacher auxiliary ID: {row_id}')
            entries[row_id]=(priority,example)
    if len(labels)!=len(rows):
        raise ValueError('Balanced V6.1 requires one main Gold example per source pair.')
    desired=round(len(labels)*(1-label_fraction)/label_fraction)
    balance_cfg=globals().get('EVIDENCE_BALANCE',{'max_gap':0.05,'allow_smaller_quota':False})
    allow_smaller=balance_cfg['allow_smaller_quota']
    if not allow_smaller and desired>len(entries):
        raise ValueError(f'Cần {desired} unique Teacher pairs nhưng chỉ có {len(entries)} hợp lệ. '
                         'Tăng LABEL_FRACTION hoặc cho phép giảm quota; không lặp evidence pair.')
    candidates={row_id:{'priority':priority} for row_id,(priority,_) in entries.items()}
    selection_seed=globals().get('SELECTION_SEED',seed)
    selected_ids,audit=balanced_evidence_ids(rows,candidates,desired,selection_seed,
        max_gap=balance_cfg['max_gap'],allow_smaller_quota=allow_smaller)
    audit['quota_reduced']=len(selected_ids)<desired
    if not allow_smaller and len(selected_ids)!=desired:
        raise ValueError(f'Balanced evidence quota mismatch: {len(selected_ids)} != {desired}')
    assert len(selected_ids)==len(set(selected_ids))
    high_ids=[i for i in selected_ids if entries[i][0]=='high']
    low_ids=[i for i in selected_ids if entries[i][0]=='low']
    mixed=list(labels)+[entries[i][1] for i in selected_ids]
    random.Random(seed).shuffle(mixed)
    info={'priority_policy':'balanced_high_preference_v1','target_auxiliary':desired,
        'available_high':len(high_rationales),'available_low':len(low_rationales),
        'selected_high_slots':len(high_ids),'selected_low_slots':len(low_ids),
        'selected_high_unique':len(high_ids),'selected_low_unique':len(low_ids),
        'repeated_slots_after_all_unique_exhausted':0,
        'selected_high_ids':high_ids,'selected_low_ids':low_ids,
        'label_examples':len(labels),'total_examples':len(mixed),
        'actual_label_fraction':len(labels)/len(mixed) if mixed else 1.0,
        'evidence_balance_settings':dict(balance_cfg),'evidence_balance':audit}
    print('V6.1 BALANCED TEACHER MIX:',{key:value for key,value in info.items()
          if key not in {'selected_high_ids','selected_low_ids','evidence_balance'}})
    print('EVIDENCE BALANCE:',{key:audit[key] for key in
          ('requested_quota','selected_quota','max_gap_before','max_gap_after','status')})
    print(pd.DataFrame(audit['after']).to_string(index=False))
    return mixed,info


def build_training_records(supervision,tok):
    rows=prepared['train'];rng=random.Random(SEED)
    swap_ids=set(rng.sample([r['id'] for r in rows],round(len(rows)*SWAP_FRACTION)))
    records=[]
    for row in rows:
        view=swap_label_row(row) if row['id'] in swap_ids else row
        system,user,target=label_example(view)
        records.append(make_record(row,'label',system,user,target,
                                   orientation='swapped' if row['id'] in swap_ids else 'original'))
    high=[];low=[]
    for row in rows:
        item=supervision.get(row['id'])
        if item is None:continue
        if STRATEGY=='label_first':
            ex=[LABEL_FIRST_SYSTEM,label_first_user(row),row['gold']+'\n'+AUX_MARKER+'\n'+format_evidence(item['supervision'])]
            task='combined'
        else:
            ex=list(rationale_example(row,item['supervision']));task='evidence'
        record=make_record(row,task,*ex,priority=item['priority'])
        (high if item['priority']=='high' else low).append(record)
    # Only V6.1 changes selection; V4/V5/V6 retain their existing high-first mix.
    if STUDENT_VERSION=='6.1':
        mixed,info=balanced_evidence_mix(records,[(r['source_id'],r) for r in high],
            [(r['source_id'],r) for r in low],LABEL_FRACTION,SEED,rows)
    else:
        mixed,info=sample_mix(records,[(r['source_id'],r) for r in high],
                             [(r['source_id'],r) for r in low],LABEL_FRACTION,SEED)
    # Quota repetition can reuse a source record: every occurrence needs its own slot identity.
    records=[dict(record) for record in mixed]
    bridge_info={'mode':BRIDGE['mode'],'requested_pairs':BRIDGE['pairs'],'selected_ids':[],
                 'skipped_input_ids':[]}
    if BRIDGE['mode']!='off':
        candidates=list({r['source_id']:r for r in records if r['task'] in ('combined','evidence')}.values())
        rng=random.Random(SEED+31);rng.shuffle(candidates)
        by_id={r['id']:r for r in rows}
        for item in candidates:
            if len(bridge_info['selected_ids'])>=BRIDGE['pairs']:break
            row=by_id[item['source_id']]
            evidence_user=('[BRIDGE]\n'+row['input']+'\n\nTeacher evidence:\n'+
                           format_bridge_evidence(supervision[row['id']]['supervision'])+'\n\n'+LABEL_INSTRUCTION)
            replay_user='[BRIDGE]\n'+row['input']+'\n\n'+LABEL_INSTRUCTION
            # Both arms use the same eligible IDs; never drop main Gold examples.
            try:
                tokenized_example(tok,BRIDGE_SYSTEM,evidence_user,row['gold'])
                tokenized_example(tok,BRIDGE_SYSTEM,replay_user,row['gold'])
            except ValueError:
                bridge_info['skipped_input_ids'].append(row['id']);continue
            user=evidence_user if BRIDGE['mode']=='evidence' else replay_user
            records.append(make_record(row,'bridge' if BRIDGE['mode']=='evidence' else 'replay',
                BRIDGE_SYSTEM,user,row['gold'],scale=BRIDGE['task_scale']))
            bridge_info['selected_ids'].append(row['id'])
        if BRIDGE['pairs'] and not bridge_info['selected_ids']:
            raise ValueError('Không có bridge ID vừa input/target cap cho cả evidence/replay arms.')
    random.Random(SEED+7).shuffle(records)
    for index,record in enumerate(records):
        record['slot_id']=f'{index}:{record["source_id"]}:{record["task"]}:{record["orientation"]}'
    info.update({'swap_fraction':SWAP_FRACTION,'swapped_label_count':len(swap_ids),
                 'swapped_source_ids':sorted(swap_ids),'bridge':bridge_info,
                 'total_training_examples':len(records),'teacher_path':str(find_teacher_file(TEACHER_FULL_PATH)),
                 'teacher_sha256':file_digest(find_teacher_file(TEACHER_FULL_PATH)),
                 'student_version':STUDENT_VERSION,'strategy':STRATEGY,'seed':SEED})
    return records,info


def file_digest(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def reference_identity(path,require_provenance=False):
    if not path:return {'base_model':STUDENT_MODEL}
    path=Path(path)
    if not path.is_dir():raise ValueError(f'Không tìm thấy reference checkpoint: {path}')
    config=path/'adapter_config.json'
    if config.exists():
        declared=json.loads(config.read_text()).get('base_model_name_or_path')
        if declared!=STUDENT_MODEL:raise ValueError(f'Reference base {declared} khác {STUDENT_MODEL}.')
    else:
        raise ValueError('Reference phải là LoRA adapter/best checkpoint của cùng Student model.')
    if not any((path/name).is_file() for name in ('adapter_model.safetensors','adapter_model.bin')):
        raise ValueError('Reference checkpoint thiếu adapter weights.')
    meta={};metadata_source=None
    metadata=path/'checkpoint_metadata.json'
    if metadata.exists():
        meta=json.loads(metadata.read_text());metadata_source=str(metadata)
    elif (path.parent/'manifest.json').exists():
        metadata=path.parent/'manifest.json';manifest=json.loads(metadata.read_text())
        context=manifest.get('enhancement_manifest',{})
        meta={**manifest,'strategy':manifest.get('strategy') or context.get('strategy')}
        metadata_source=str(metadata)
    expected={'student_model':STUDENT_MODEL,'label_format':'semantic','strategy':STRATEGY}
    missing=[name for name in expected if meta.get(name) is None]
    for name,value in expected.items():
        if meta.get(name) is not None and meta[name]!=value:
            raise ValueError(f'Reference checkpoint {name}={meta[name]!r} khác {value!r}.')
    if missing:
        message='Chưa xác minh provenance checkpoint; thiếu '+', '.join(missing)+'.'
        if require_provenance:raise ValueError(message+' Cần checkpoint_metadata.json hoặc run manifest đúng nguồn.')
        print('WARNING:',message)
    files=[p for p in path.iterdir() if p.name in ('adapter_config.json','adapter_model.safetensors',
            'adapter_model.bin','tokenizer.json','tokenizer_config.json','chat_template.jinja','checkpoint_metadata.json')]
    return {'path':str(path),'files':{p.name:file_digest(p) for p in sorted(files)},
            'provenance_status':'unverified' if missing else 'verified_model_strategy_format',
            'metadata_source':metadata_source,'metadata_hash':file_digest(metadata) if metadata_source else None,
            'provenance':{name:meta.get(name) for name in ('student_model','label_format','strategy',
                'data_hash','teacher_identity','experiment_signature','epoch','global_step','selection','initialization')}}


def student_checkpoint_metadata(state,kind,experiment_signature,validation=None,initialization=None):
    from datetime import datetime,timezone
    validation=validation or {}
    mix=SUDO_CONTEXT.get('mix',{})
    return {'student_model':STUDENT_MODEL,'label_format':ACTIVE_LABEL_FORMAT,'strategy':STRATEGY,
        'student_version':STUDENT_VERSION,'data_hash':DATA_HASH,'seed':SEED,
        'epoch':float(state.epoch or 0),'global_step':int(state.global_step),
        'saved_at':datetime.now(timezone.utc).isoformat(),'timezone':'UTC',
        'run_id':os.environ.get('SUDO_RUN_ID'),'experiment_signature':experiment_signature,
        'teacher_identity':{'path':mix.get('teacher_path'),'sha256':mix.get('teacher_sha256'),
                            'condition':TEACHER_CONDITION,'supervision':TEACHER_SUPERVISION},
        'initialization':initialization or {'base_model':STUDENT_MODEL,'adapter':None},
        'selection':{'kind':kind,'metric':'validation_macro_class_f1','split':'val','direction':'max',
                     'score':validation.get('macro_class_f1')},
        'validation_macro_class_f1':validation.get('macro_class_f1'),
        'validation_gold_label_ce':validation.get('gold_label_ce'),
        'checkpoint_type':'lora_adapter' if kind=='best' else 'lora_adapter_with_trainer_state',
        'checkpoint_policy':'best_validation_v1' if kind=='best' else 'every_epoch_output_root_v2',
        'quant_4bit':QUANT_4BIT,'num_gpus':NUM_GPUS,'train_settings':TRAIN,
        'enhancement_manifest':SUDO_CONTEXT}


def encode_record(tok,record):
    system,user,target=record['example']
    item=tokenized_example(tok,system,user,target)
    if not getattr(tok,'is_fast',False):raise ValueError('Cần fast tokenizer cho offsets/masks.')
    full=target+(tok.eos_token or '')
    enc=tok(full,add_special_tokens=False,return_offsets_mapping=True)
    prompt_length=sum(x==-100 for x in item['labels'])
    assert enc['input_ids']==item['input_ids'][prompt_length:],'Target alignment mismatch.'
    marker='\n'+AUX_MARKER+'\n'
    combined=record['task']=='combined'
    label_end=target.index(marker) if combined else len(target)
    spans=[]
    # Only source-content intervals are lexical; structure, NONE, labels and EOS are protected.
    for match in re.finditer(r'(?m)^(?:appearance|aroma|palate|taste): Review 1: (.*?) \| Review 2: (.*)$',target):
        for group in (1,2):
            start,end=match.span(group)
            if target[start:end].strip().upper()!='NONE':spans.append((start,end))
    groups=[];lexical=[]
    for start,end in enc['offset_mapping']:
        if combined and start<label_end<end:
            raise ValueError(f'Token crosses four-label boundary: {(start,end)} / {label_end}')
        if record['task']=='evidence':group=2
        elif STRATEGY=='label_first':group=1 if end>start and end<=label_end else 2
        else:group=1
        is_lexical=False
        if group==2 and end>start:
            for left,right in spans:
                overlap=full[max(start,left):min(end,right)] if max(start,left)<min(end,right) else ''
                outside=full[start:min(end,left)]+full[max(start,right):end]
                if re.search(r'[A-Za-z0-9]',overlap) and not outside.strip():
                    is_lexical=True;break
        groups.append(group);lexical.append(int(is_lexical))
    item.update(group_ids=[0]*prompt_length+groups,
                lexical_mask=[0]*prompt_length+lexical,
                keep_mask=[0]*prompt_length+[1]*len(groups),
                task_scale=record['task_scale'],task_id=TASK_IDS[record['task']],is_combined=int(combined),
                is_auxiliary=int(record['task'] in ('evidence','combined')),
                difficulty=None,slot_id=record['slot_id'])
    return item


def cleaning_mask(lexical,scores,fraction,mode,seed):
    positions=[i for i,value in enumerate(lexical) if value]
    count=math.ceil(len(positions)*fraction)
    if mode=='random':
        order=positions[:];random.Random(seed).shuffle(order)
    else:order=sorted(positions,key=lambda i:(-scores[i],i))
    selected=set(order[:count])
    return [int(not lexical[i] or i in selected) for i in range(len(lexical))]


def valid_score_phase(entry,phase,target_count):
    values=entry.get(phase) if isinstance(entry,dict) else None
    return (isinstance(values,list) and len(values)==target_count and
            all(isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) and x>=0 for x in values))


def score_records(tok,records,encoded):
    aux=[i for i,item in enumerate(encoded) if item['is_auxiliary'] and any(item['lexical_mask'])]
    needs_reference=CLEANING['mode']!='off'
    if needs_reference and not REFERENCE_CHECKPOINT_PATH:
        raise ValueError('V5/V6 Token Cleaning cần REFERENCE_CHECKPOINT_PATH: best adapter cùng model/strategy từ V4. Đặt CLEANING["mode"]="off" để đối chứng.')
    if not aux or (not CURRICULUM['enabled'] and not needs_reference):return {},{'scoring':'not_required'}
    ref_id=reference_identity(REFERENCE_CHECKPOINT_PATH,require_provenance=True)
    if REFERENCE_CHECKPOINT_PATH:
        ref_tok=AutoTokenizer.from_pretrained(REFERENCE_CHECKPOINT_PATH,use_fast=True)
        if ref_tok.get_vocab()!=tok.get_vocab():raise ValueError('Reference checkpoint tokenizer khác Student.')
        del ref_tok
    key=signature({'seed':SEED,'reproducibility_policy':'seed_cpu_cuda_deterministic_warn_v1','model':STUDENT_MODEL,'reference':ref_id,'quant_4bit':QUANT_4BIT,
                   'tokenizer':signature(tok.get_vocab()),'policy':'base_minus_reference_nll_v1',
                   'versions':{p:version(p) for p in ('transformers','peft','bitsandbytes') if p!='bitsandbytes' or QUANT_4BIT},
                   'examples':[(records[i]['slot_id'],encoded[i]['input_ids'],encoded[i]['labels'],encoded[i]['lexical_mask']) for i in aux]})
    cache=Path(SCORING_CACHE_PATH) if SCORING_CACHE_PATH else ROOT/'scoring_cache.json'
    phases=([('base',None)] if needs_reference else [])+[('reference',REFERENCE_CHECKPOINT_PATH)]
    expected={records[i]['slot_id']:sum(x!=-100 for x in encoded[i]['labels']) for i in aux}
    results={}
    if cache.exists():
        try:payload=json.loads(cache.read_text())
        except (OSError,ValueError):payload={}
        if payload.get('key')==key and isinstance(payload.get('scores'),dict):
            for slot,count in expected.items():
                entry=payload['scores'].get(slot)
                results[slot]={phase:entry[phase] for phase in ('base','reference')
                               if valid_score_phase(entry,phase,count)}
    missing={phase:[i for i in aux if phase not in results.get(records[i]['slot_id'],{})] for phase,_ in phases}
    cache_hit=all(not indices for indices in missing.values())
    if cache_hit:print('Reuse validated scoring cache:',cache)
    from tqdm.auto import tqdm
    started=time.perf_counter()
    for phase,path in phases:
        if not missing[phase]:continue
        model,loaded_tok=load_student(path,train=False);model.eval();model.config.use_cache=False
        if loaded_tok.get_vocab()!=tok.get_vocab():raise ValueError('Scoring tokenizer mismatch.')
        try:
            with torch.inference_mode():
                for i in tqdm(missing[phase],desc=f'Offline scoring {phase}',unit='example'):
                    item=encoded[i];start=sum(x==-100 for x in item['labels'])
                    ids=torch.tensor([item['input_ids']],device=model.device)
                    logits=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits
                    target=ids[0,start:]
                    nll=torch.nn.functional.cross_entropy(logits[0,start-1:-1].float(),target,reduction='none').cpu().tolist()
                    entry=results.setdefault(records[i]['slot_id'],{})
                    entry[phase]=nll
                    if not valid_score_phase(entry,phase,expected[records[i]['slot_id']]):
                        raise ValueError(f'Invalid {phase} scores for {records[i]["slot_id"]}.')
                    del ids,logits,target
        finally:
            del model,loaded_tok;gc.collect();torch.cuda.empty_cache()
    if not cache_hit:write_json(ROOT/'scoring_cache.json',{'key':key,'reference':ref_id,'scores':results})
    canonical={slot:{phase:results[slot][phase] for phase,_ in phases} for slot in expected}
    return canonical,{'key':key,'reference':ref_id,'required_phases':[p for p,_ in phases],
        'cache_hit':cache_hit,'seconds':round(time.perf_counter()-started,3)}


def apply_scores(records,encoded,scores):
    counts={'lexical_tokens':0,'retained_lexical_tokens':0,'scored_examples':0}
    for record,item in zip(records,encoded):
        start=sum(x==-100 for x in item['labels']);lex=item['lexical_mask'][start:]
        entry=scores.get(record['slot_id'])
        if entry is None:
            if item['is_auxiliary'] and any(lex) and (CURRICULUM['enabled'] or CLEANING['mode']!='off'):
                raise ValueError(f'Missing frozen scores for {record["slot_id"]}.')
            continue
        ref=entry['reference']
        if len(ref)!=len(lex):raise ValueError('Reference score/token alignment mismatch.')
        if not all(math.isfinite(x) for x in ref):raise ValueError('Nonfinite reference scores.')
        positions=[i for i,x in enumerate(lex) if x]
        if not positions:continue
        item['difficulty']=sum(ref[i] for i in positions)/len(positions)
        if not math.isfinite(item['difficulty']):raise ValueError('Nonfinite difficulty.')
        counts['scored_examples']+=1;counts['lexical_tokens']+=len(positions)
        if CLEANING['mode']!='off':
            base=entry['base']
            if len(base)!=len(ref):raise ValueError('Base/reference token alignment mismatch.')
            if not all(math.isfinite(x) for x in base):raise ValueError('Nonfinite base scores.')
            delta=[a-b for a,b in zip(base,ref)]
            seed=SEED+int(hashlib.sha256(record['slot_id'].encode()).hexdigest()[:8],16)
            keep=cleaning_mask(lex,delta,CLEANING['retain_fraction'],CLEANING['mode'],seed)
            item['keep_mask']=[0]*start+keep
        counts['retained_lexical_tokens']+=sum(item['keep_mask'][start+i] for i in positions)
    return counts


def section_alpha(encoded):
    coefficients=[]
    for item in encoded:
        if not item['is_combined']:continue
        groups=item['group_ids'];ny=groups.count(1);ne=groups.count(2)
        if not ny or not ne:raise ValueError('Combined target thiếu label/evidence group.')
        coefficients.append(LABEL_TOKEN_WEIGHT*ny/(LABEL_TOKEN_WEIGHT*ny+AUX_TOKEN_WEIGHT*ne))
    alpha=(float(SECTION_ALPHA) if SECTION_ALPHA is not None else
           sum(coefficients)/len(coefficients) if coefficients else 1.0)
    return alpha,{'alpha':alpha,'combined_count':len(coefficients),
                  'min_alpha_i':min(coefficients,default=None),'max_alpha_i':max(coefficients,default=None)}


def exposure_summary(records,encoded,block,epochs):
    def summarize(indices):
        tasks={}
        for i in indices:
            row,item=records[i],encoded[i];task=row['task']
            part=tasks.setdefault(task,{'examples':0,'input_tokens':0,'label_tokens':0,'aux_tokens':0,
                'retained_aux_tokens':0,'lexical_aux_tokens':0,'retained_lexical_aux_tokens':0,
                'task_scale_sum':0.,'swapped_examples':0})
            part['examples']+=1;part['input_tokens']+=item['labels'].count(-100)
            part['label_tokens']+=item['group_ids'].count(1);part['aux_tokens']+=item['group_ids'].count(2)
            part['retained_aux_tokens']+=sum(k for k,g in zip(item['keep_mask'],item['group_ids']) if g==2)
            part['lexical_aux_tokens']+=sum(item['lexical_mask'])
            part['retained_lexical_aux_tokens']+=sum(k for k,m in zip(item['keep_mask'],item['lexical_mask']) if m)
            part['task_scale_sum']+=item['task_scale'];part['swapped_examples']+=int(row['orientation']=='swapped')
        gold=sum(part['examples'] for task,part in tasks.items() if task!='evidence')
        return {'total_examples':sum(p['examples'] for p in tasks.values()),'gold_target_examples':gold,
                'gold_aspect_targets':4*gold,'by_task':tasks}
    indices,padding=curriculum_order(encoded,0,SEED,0.,block)
    nominal=summarize(range(len(records)));padded=summarize(indices)
    run={'total_examples':padded['total_examples']*epochs,
         'gold_target_examples':padded['gold_target_examples']*epochs,
         'gold_aspect_targets':padded['gold_aspect_targets']*epochs,
         'by_task':{task:{k:value*epochs for k,value in part.items()} for task,part in padded['by_task'].items()}}
    return {'nominal':nominal,'per_epoch_with_padding':padded,'planned_run':run,
            'unique_gold_source_ids':len({r['source_id'] for r in records if r['task']!='evidence'}),
            'unique_aux_source_ids':len({r['source_id'] for r in records if r['task'] in ('evidence','combined')}),
            'padding_slots':[{'slot_id':records[i]['slot_id'],'source_id':records[i]['source_id'],
                              'task':records[i]['task'],'orientation':records[i]['orientation']} for i in indices[len(records):]],
            'padding_count':padding,'note':'Counts and example weights are exposure, not gradient percentages.'}


def paired_control_spec(records,encoded,context):
    if BRIDGE['mode']=='off':return {'applicable':False}
    main=[i for i,r in enumerate(records) if r['task'] not in ('bridge','replay')]
    extra=[i for i,r in enumerate(records) if r['task'] in ('bridge','replay')]
    spec={'student_model':STUDENT_MODEL,'strategy':STRATEGY,'seed':SEED,'initialization':'fresh_base','data_hash':DATA_HASH,
        'train':TRAIN,'eval':EVAL,'num_gpus':NUM_GPUS,'quant_4bit':QUANT_4BIT,
        'teacher_sha256':context['mix']['teacher_sha256'],
        'main_examples_hash':signature([records[i] for i in main]),
        'main_tensors_hash':signature([encoded[i] for i in main]),
        'extra_ids_and_gold':[(records[i]['source_id'],records[i]['sample_hash'],records[i]['example'][2]) for i in extra],
        'selected_bridge_ids':context['mix']['bridge']['selected_ids'],'task_scale':BRIDGE['task_scale'],
        'bridge_system_hash':signature(BRIDGE_SYSTEM),'label_fraction':LABEL_FRACTION,
        'section_loss':SECTION_LOSS,'alpha':context['alpha'],
        'label_weight':LABEL_TOKEN_WEIGHT,'aux_weight':AUX_TOKEN_WEIGHT,
        'curriculum':CURRICULUM,'difficulty_fingerprint':context['curriculum_source']['fingerprint'],
        'cleaning':CLEANING,'budget':{k:v for k,v in context['budget'].items() if k not in ('bridge','replay')}}
    if 'evidence_balance' in context['mix']:
        spec['evidence_selection']={key:context['mix'][key] for key in
            ('priority_policy','evidence_balance_settings','evidence_balance')}
    return {'applicable':True,'arm':BRIDGE['mode'],'fingerprint':signature(spec),'shared':spec,
            'allowed_differences':['supplied Teacher evidence in extra inputs','bridge/replay task name']}


def prepare_enhancement_payload(tok,records,info):
    encoded=[encode_record(tok,r) for r in records]
    scores,scoring=score_records(tok,records,encoded)
    cleaning=apply_scores(records,encoded,scores)
    alpha,alpha_info=section_alpha(encoded)
    reference=scoring.get('reference',{'base_model':STUDENT_MODEL})
    source={'policy':'frozen_reference_mean_lexical_nll_v1','reference':reference,
            'values':[(r['slot_id'],item['difficulty']) for r,item in zip(records,encoded) if item['is_auxiliary']]}
    difficulty_fingerprint=signature({'policy':source['policy'],'values':source['values'],
        'reference_content':reference.get('files',reference.get('base_model'))})
    context={'implementation_revision':'review-fixes-20261016','alpha':alpha,'version':STUDENT_VERSION,'strategy':STRATEGY,
             'tokenizer_hash':signature(tok.get_vocab()),
             'installed_versions':{p:version(p) for p in
                 ('torch','transformers','accelerate','peft')+(('bitsandbytes',) if QUANT_4BIT else ())},
             'section_loss':SECTION_LOSS,'curriculum':CURRICULUM,'cleaning':CLEANING,
             'bridge':BRIDGE,'swap_fraction':SWAP_FRACTION,'scoring':scoring,
             'alpha_info':alpha_info,'cleaning_counts':cleaning,'mix':info,
             'curriculum_source':{'policy':source['policy'],'reference':reference,'fingerprint':difficulty_fingerprint}}
    block=NUM_GPUS*TRAIN_BATCH_SIZE*GRAD_ACCUM_STEPS
    padded=math.ceil(len(records)/block)*block
    per_epoch=padded//block
    context['budget']={'examples':len(records),'gold_only':sum(r['task']=='label' for r in records),
        'combined':sum(r['task']=='combined' for r in records),'evidence':sum(r['task']=='evidence' for r in records),
        'bridge_or_replay':sum(r['task'] in ('bridge','replay') for r in records),
        'padding_slots_per_epoch':padded-len(records),'batches_per_rank_per_epoch':padded//(NUM_GPUS*TRAIN_BATCH_SIZE),
        'optimizer_steps_per_epoch':per_epoch,'total_optimizer_steps':per_epoch*TRAIN['epochs'][STRATEGY]}
    context['exposure']=exposure_summary(records,encoded,block,TRAIN['epochs'][STRATEGY])
    context['paired_control']=paired_control_spec(records,encoded,context)
    payload={'records':records,'encoded':encoded,'context':context,
             'examples_hash':signature([r['example'] for r in records])}
    write_json(ROOT/'enhancement_payload.json',payload)
    write_json(ROOT/'enhancement_manifest.json',context)
    print('Enhancements:',{k:context[k] for k in ('version','strategy','alpha','section_loss','curriculum','cleaning','bridge','swap_fraction')})
    print('EXPOSURE / BUDGET:',context['exposure']['nominal'],context['budget'])
    if context['paired_control']['applicable']:
        print('BRIDGE/REPLAY shared fingerprint:',context['paired_control']['fingerprint'])
    # Check representative decoded masks, independently of numeric weights (8:1 or 1:1).
    for item in [x for x in encoded if x['is_combined']][:2]:
        label_ids=[t for t,g in zip(item['input_ids'],item['group_ids']) if g==1]
        aux_ids=[t for t,g in zip(item['input_ids'],item['group_ids']) if g==2]
        print('LABEL GROUP:',tok.decode(label_ids),'\nAUX GROUP:',tok.decode(aux_ids))
        if AUX_MARKER in tok.decode(label_ids):raise ValueError('Aux marker leaked into label group.')
    return payload


def payload_fingerprint():
    payload=json.loads((ROOT/'enhancement_payload.json').read_text())
    context=dict(payload['context']);scoring=dict(context['scoring'])
    scoring.pop('seconds',None);scoring.pop('cache_hit',None);context['scoring']=scoring
    return signature({'records':payload['records'],'encoded':payload['encoded'],'context':context})


def load_enhancement_payload(examples):
    payload=json.loads((ROOT/'enhancement_payload.json').read_text())
    if signature(examples)!=payload['examples_hash']:raise ValueError('Worker examples/payload mismatch.')
    SUDO_CONTEXT.clear();SUDO_CONTEXT.update(payload['context'])
    return payload['encoded']


def curriculum_order(items,epoch,seed,strength,block):
    rng=random.Random(seed+epoch*1009);order=list(range(len(items)));rng.shuffle(order)
    positions=[j for j,index in enumerate(order) if items[index]['is_auxiliary'] and items[index].get('difficulty') is not None]
    candidates=[order[j] for j in positions]
    ranking=sorted(candidates,key=lambda i:(items[i]['difficulty'],items[i]['slot_id']))
    ranks={index:j/max(1,len(ranking)-1) for j,index in enumerate(ranking)}
    priorities={index:strength*ranks[index]+(1-strength)*rng.random() for index in candidates}
    arranged=sorted(candidates,key=lambda i:priorities[i])
    for position,index in zip(positions,arranged):order[position]=index
    # Fixed padding slots avoid epoch-dependent duplicate exposure; Accelerate shards once.
    padding=(-len(order))%block
    fixed=list(range(len(items)));random.Random(seed+991).shuffle(fixed)
    order.extend(fixed[j%len(fixed)] for j in range(padding))
    return order,padding


try:
    from accelerate.data_loader import BatchSamplerShard
    if not hasattr(BatchSamplerShard, 'sampler'):
        BatchSamplerShard.sampler = property(lambda self: getattr(self.batch_sampler, 'sampler', None))
except ImportError:
    pass


class CurriculumSampler(torch.utils.data.Sampler):
    def __init__(self,items,seed,epochs,folder):
        self.items=items;self.seed=seed;self.epochs=epochs;self.epoch=0;self.folder=Path(folder)
        self.block=NUM_GPUS*TRAIN_BATCH_SIZE*GRAD_ACCUM_STEPS
    def set_epoch(self,epoch):self.epoch=int(epoch)
    def __len__(self):return math.ceil(len(self.items)/self.block)*self.block
    def __iter__(self):
        strength=(CURRICULUM['start_strength']*(1-min(self.epoch,self.epochs-1)/max(1,self.epochs-1))
                  if CURRICULUM['enabled'] else 0.0)
        order,padding=curriculum_order(self.items,self.epoch,self.seed,strength,self.block)
        if int(os.environ.get('RANK','0'))==0:
            write_json(self.folder/f'curriculum_epoch_{self.epoch+1}.json',
                {'epoch':self.epoch+1,'strength':strength,'global_order':order,
                 'slot_ids':[self.items[i]['slot_id'] for i in order],
                 'padding_slots':padding,'sharding':'global sampler then Accelerate once'})
        return iter(order)


class ResponseCollator:
    def __init__(self,tok):self.pad=tok.pad_token_id
    def __call__(self,items):
        size=max(len(x['input_ids']) for x in items);out={}
        fields=[('input_ids',self.pad,torch.long),('attention_mask',0,torch.long),('labels',-100,torch.long)]
        if 'group_ids' in items[0]:fields += [('group_ids',0,torch.long),('keep_mask',0,torch.float)]
        for key,pad,dtype in fields:
            out[key]=torch.tensor([x[key]+[pad]*(size-len(x[key])) for x in items],dtype=dtype)
        if 'group_ids' in items[0]:
            out['task_scale']=torch.tensor([x['task_scale'] for x in items],dtype=torch.float)
            out['task_id']=torch.tensor([x['task_id'] for x in items],dtype=torch.long)
            out['is_combined']=torch.tensor([x['is_combined'] for x in items],dtype=torch.bool)
        return out


def enhanced_loss(logits,labels,groups,keep,is_combined,scales,strategy,section_enabled,alpha,label_weight,aux_weight,task_ids=None):
    targets=labels[...,1:];groups=groups[...,1:];keep=keep[...,1:]
    token_rows,token_cols=targets.ne(-100).nonzero(as_tuple=True)
    token_ce=torch.nn.functional.cross_entropy(
        logits[token_rows,token_cols,:].float(),targets[token_rows,token_cols],reduction='none')
    ce=token_ce.new_zeros(targets.shape)
    ce[token_rows,token_cols]=token_ce
    active=targets.ne(-100);y=(groups==1)&active;e=(groups==2)&active
    # Coefficients use original groups, never the cleaned token count.
    ny=y.sum(1);ne=e.sum(1)
    ey=e*keep;yy=y.to(ce.dtype)
    ly=(ce*yy).sum(1)/ny.clamp_min(1)
    le=(ce*ey).sum(1)/ey.sum(1).clamp_min(1)
    if strategy=='label_first':
        ai=label_weight*ny/(label_weight*ny+aux_weight*ne).clamp_min(1)
        coeff=torch.where(is_combined,torch.full_like(ai,alpha),ai) if section_enabled else ai
        values=coeff*ly+(1-coeff)*le
        label_piece=coeff*ly;aux_piece=(1-coeff)*le
    else:
        mask=active*keep
        values=(ce*mask).sum(1)/mask.sum(1).clamp_min(1)
        label_piece=values*(ny>0);aux_piece=values*(ne>0)
    has_label=ny>0;has_aux=ey.sum(1)>0
    label_mean=(ly*has_label).sum()/has_label.sum().clamp_min(1)
    aux_mean=(le*has_aux).sum()/has_aux.sum().clamp_min(1)
    with torch.no_grad():
        if task_ids is None:task_ids=torch.where(is_combined,2,torch.where(ny>0,0,1))
        main=(task_ids==TASK_IDS['label'])|(task_ids==TASK_IDS['combined'])
        auxiliary=(task_ids==TASK_IDS['evidence'])|(task_ids==TASK_IDS['combined'])
        bridge=task_ids==TASK_IDS['bridge'];replay=task_ids==TASK_IDS['replay']
        masks=(main&(ny>0),auxiliary&(ne>0),bridge,replay,torch.ones_like(main),
               torch.ones_like(main),torch.ones_like(main),torch.ones_like(main),torch.ones_like(main))
        measurements=(ly.detach(),le.detach(),values.detach(),values.detach(),values.detach()*scales,
            torch.where(task_ids==TASK_IDS['label'],values.detach(),label_piece.detach())*scales*main,
            aux_piece.detach()*scales*auxiliary,
            values.detach()*scales*bridge,values.detach()*scales*replay)
        sums=torch.stack([(v*m).sum() for v,m in zip(measurements,masks)])
        counts=torch.stack([m.sum() for m in masks]).to(sums.dtype)
        statistics=torch.stack((sums,counts)).detach()
    return (values*scales).mean(),{'label_ce':label_mean.detach(),'aux_ce':aux_mean.detach(),
                                 'diagnostics':statistics}


def diagnostic_logs(statistics):
    # Each numerator is a sum of per-example means/contributions, not a token-weighted sum.
    sums,counts=statistics.cpu().tolist();logs={}
    for name,total,count in zip(DIAGNOSTIC_NAMES,sums,counts):
        logs[name+'_sum']=total;logs[name+'_examples']=int(count)
        if count:logs[name]=total/count
    return logs


class EnhancementTrainer(Trainer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.model_accepts_loss_kwargs=False
        self._diagnostic_window=torch.zeros((2,len(DIAGNOSTIC_NAMES)),device=self.args.device,dtype=torch.float64)
        self._diagnostic_start_step=0
    def _get_train_sampler(self,train_dataset=None):
        dataset=train_dataset if train_dataset is not None else self.train_dataset
        return CurriculumSampler(dataset,SEED,TRAIN['epochs'][STRATEGY],Path(self.args.output_dir).parent)
    def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
        groups=inputs.pop('group_ids');keep=inputs.pop('keep_mask')
        scales=inputs.pop('task_scale');tasks=inputs.pop('task_id')
        combined=inputs.pop('is_combined');labels=inputs.pop('labels')
        outputs=model(**inputs)
        loss,parts=enhanced_loss(outputs.logits,labels,groups,keep,combined,scales,STRATEGY,
                                SECTION_LOSS,SUDO_CONTEXT['alpha'],LABEL_TOKEN_WEIGHT,AUX_TOKEN_WEIGHT,tasks)
        if model.training and torch.is_grad_enabled():
            self._diagnostic_window.add_(parts['diagnostics'].to(dtype=torch.float64))
        return (loss,outputs) if return_outputs else loss
    def log(self,logs,start_time=None):
        logs=dict(logs)
        if 'loss' in logs or 'train_loss' in logs:
            statistics=self._diagnostic_window.clone()
            # Trainer calls log on every rank at the same optimizer-step boundary.
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(statistics,op=torch.distributed.ReduceOp.SUM)
            self._diagnostic_window.zero_()
            if statistics[1,DIAGNOSTIC_NAMES.index('objective')].item():
                logs.update(diagnostic_logs(statistics))
                logs['diagnostic_start_step']=self._diagnostic_start_step
                logs['diagnostic_end_step']=self.state.global_step
            self._diagnostic_start_step=self.state.global_step
        return super().log(logs,start_time)


SUDO_CONTEXT={}
