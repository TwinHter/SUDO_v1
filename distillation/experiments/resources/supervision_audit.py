"""Embedded in the three audit notebooks. Observers only; no model calls or RNG use."""
import collections
import zipfile

AUDIT_COMPONENTS = ('label', 'content', 'format', 'NONE', 'boundary')
AUDIT_REVISION = '1.2'
AUDIT_ASPECTS = ('appearance', 'aroma', 'palate', 'taste', '__shared__')
AUDIT_RUNTIME = None
AUDIT_BATCH_CONTEXT = None
AUDIT_GENERATION_BUFFER = []
AUDIT_TEACHER_IMPORT = None


def audit_enabled():
    return SUPERVISION_AUDIT['enabled']


def audit_training_config():
    """Only settings that affect the recorded training instrumentation enter its key."""
    return {key:SUPERVISION_AUDIT[key] for key in ('enabled','sample_batches')}


def audit_compatible_training_keys(config):
    """Reuse revision-1.1 runs with default comparison settings, without guessing old keys."""
    legacy = {**config, 'supervision_audit_config':{**config['supervision_audit_config'],
        'comparison_predictions_path':None, 'comparison_split':'validation',
        'comparison_current_checkpoint':'best', 'comparison_baseline_checkpoint':'from_file'}}
    return {signature(config), signature(legacy)}


def audit_comparison_config():
    return {key:value for key,value in SUPERVISION_AUDIT.items() if key.startswith('comparison_')}


def require_minimum_evidence_pairs(selected):
    """A quota floor counts source IDs, never repeated training slots."""
    minimum=MIN_EVIDENCE_PAIRS
    if isinstance(minimum,bool) or not isinstance(minimum,int) or minimum<0:
        raise ValueError('MIN_EVIDENCE_PAIRS must be a nonnegative integer.')
    unique=len({row_id for _,row_id,_ in selected})
    if unique<minimum:
        raise ValueError(f'Chỉ chọn được {unique} unique evidence pairs; cần tối thiểu '
                         f'MIN_EVIDENCE_PAIRS={minimum}. Kiểm tra quota, Teacher pool, '
                         'DATA_LIMITS và balance; không tính các slots lặp để bù minimum.')
    return unique


def audit_folder():
    return Path(ROOT) / AUDIT_STRATEGY / 'supervision_audit'


def audit_jsonl(path, rows, mode='a'):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode, encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def audit_iter(path):
    """Stream large event files instead of holding an additional full history in memory."""
    if not Path(path).exists():
        return
    with Path(path).open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip(): yield json.loads(line)


def audit_read(path):
    return list(audit_iter(path))


def audit_import_begin(path, rows):
    """Observe the real importer; never independently select/revalidate raw records."""
    global AUDIT_TEACHER_IMPORT
    if not audit_enabled(): return
    path = Path(path)
    AUDIT_TEACHER_IMPORT = {'schema':'actual_importer_selection_v1','teacher_path':str(path),
        'teacher_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'pairs':{str(i):{'import_status':'missing','rejection_reasons':[], 'attempts':[]} for i in rows}}


def audit_import_rejected(rec, row, line_number, reason, stage):
    if not audit_enabled(): return
    item = AUDIT_TEACHER_IMPORT['pairs'][str(row['id'])]
    item['attempts'].append({'line_number':line_number,'decision':'rejected','stage':stage,'reason':reason})
    item['rejection_reasons'].append(reason)
    if item['import_status'] != 'accepted': item['import_status']='rejected'


def audit_import_chosen(rec, row, candidate, line_number):
    if not audit_enabled(): return
    item = AUDIT_TEACHER_IMPORT['pairs'][str(row['id'])]
    item['attempts'].append({'line_number':line_number,'decision':'chosen','effective_priority':candidate['priority']})
    item.update({'import_status':'accepted','priority':candidate['priority'],
        'priority_reasons':candidate.get('priority_reasons',[]),'supervision':candidate['supervision'],
        'source_line_number':line_number,
        'source_record_sha256':hashlib.sha256(json.dumps(rec,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
        'raw_priority':rec.get('quality_priority'),'raw_status':rec.get('quality_status'),
        'raw_priority_reasons':rec.get('priority_reasons',[]),
        'teacher_source':{k:rec.get(k) for k in ('teacher_provider','teacher_model','rationale_contract','priority_policy','prompt_revision')},
        'metadata_origin':'actual_chosen_importer_candidate'})


def audit_import_duplicate(rec, row, line_number):
    if not audit_enabled(): return
    AUDIT_TEACHER_IMPORT['pairs'][str(row['id'])]['attempts'].append(
        {'line_number':line_number,'decision':'ignored_duplicate_lower_or_equal_priority'})


def audit_write_import_metadata(supervision):
    """Export exact importer choices before creating the standalone training workers."""
    global AUDIT_TEACHER_METADATA_PATH
    if not audit_enabled():
        AUDIT_TEACHER_METADATA_PATH = None
        return
    snapshot = AUDIT_TEACHER_IMPORT
    if snapshot is None:
        if supervision: raise ValueError('Missing actual-importer metadata for nonempty supervision.')
        snapshot = {'schema':'actual_importer_selection_v1','teacher_path':None,'teacher_sha256':None,
                    'pairs':{str(r['id']):{'import_status':'not_requested','rejection_reasons':[], 'attempts':[]}
                             for r in prepared['train']}}
    accepted={int(i):v for i,v in snapshot['pairs'].items() if v['import_status']=='accepted'}
    if set(accepted) != set(supervision): raise ValueError('Audit importer snapshot IDs disagree with returned supervision.')
    for i,candidate in supervision.items():
        if accepted[i]['priority']!=candidate['priority'] or accepted[i]['supervision']!=candidate['supervision']:
            raise ValueError(f'Audit importer snapshot differs from actual chosen candidate: ID {i}')
    path=audit_folder()/'importer_metadata.json'
    write_json(path,snapshot)
    AUDIT_TEACHER_METADATA_PATH=str(path)


def audit_import_snapshot():
    path=globals().get('AUDIT_TEACHER_METADATA_PATH')
    if path:
        if not Path(path).is_file(): raise ValueError('Actual importer metadata file is missing: '+str(path))
        snapshot=json.loads(Path(path).read_text())
    else: snapshot=AUDIT_TEACHER_IMPORT
    if snapshot is None:
        return {'teacher_path':None,'teacher_sha256':None,'pairs':{},'metadata_origin':'unavailable; not inferred from raw JSONL'}
    if snapshot.get('schema')!='actual_importer_selection_v1': raise ValueError('Unknown importer metadata schema.')
    return snapshot


def audit_teacher_decisions(catalog, snapshot, folder):
    by_id=collections.defaultdict(list)
    for record in catalog:by_id[record['pair_id']].append(record)
    decisions=[]
    for pair_id,records in sorted(by_id.items()):
        imported=snapshot.get('pairs',{}).get(str(pair_id),{})
        selected=[r for r in records if r['auxiliary_selected']]
        status=imported.get('import_status','unavailable')
        reason=('selected_for_auxiliary' if selected else
            {'accepted':'valid_but_not_selected','rejected':'rejected_by_importer',
             'missing':'teacher_id_missing','not_requested':'auxiliary_not_requested'}.get(status,'importer_metadata_unavailable'))
        if not selected and status=='accepted' and imported.get('priority')=='low' and globals().get('HIGH_PRIORITY_ONLY',False):
            reason='excluded_by_high_priority_only'
        decisions.append({'pair_id':pair_id,'sample_hash':records[0]['sample_hash'],
            'import_status':status,'rejection_reasons':imported.get('rejection_reasons',[]),
            'effective_priority':imported.get('priority'),'priority_reasons':imported.get('priority_reasons',[]),
            'selected':bool(selected),'selection_reason':reason,
            'selected_sequence_slots':[r['slot'] for r in selected],
            'auxiliary_loss_coefficient':globals().get('EVIDENCE_LOSS_WEIGHT',globals().get('AUX_TOKEN_WEIGHT')),
            'source_line_number':imported.get('source_line_number'),
            'source_record_sha256':imported.get('source_record_sha256'),
            'raw_priority':imported.get('raw_priority'),'raw_status':imported.get('raw_status'),
            'raw_priority_reasons':imported.get('raw_priority_reasons',[]),
            'metadata_origin':imported.get('metadata_origin','unavailable')})
    audit_jsonl(Path(folder)/'teacher_decisions.jsonl',decisions,'w')


def audit_target_codes(tok, target, item):
    """Exact full-target offsets. Crossing tokens get a separate boundary bin."""
    suffix = tok.eos_token or ''
    text = target + suffix
    full = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    start = next(i for i, y in enumerate(item['labels']) if y != -100)
    if full['input_ids'] != item['input_ids'][start:]:
        raise ValueError('Audit offsets do not match actual full-target tokenization.')
    # Character regions cover the entire target, including markers/EOS. No retokenizing chunks.
    regions = [(4, 2)] * len(text)
    for m in re.finditer(r'(appearance|aroma|palate|taste)=(R1|R2|SAME|MISSING|1|-1|0|null)', target):
        regions[m.start():m.end()] = [(AUDIT_ASPECTS.index(m[1]), 0)] * (m.end()-m.start())
    for m in re.finditer(r'(?m)^(appearance|aroma|palate|taste): Review 1: (.*?) \| Review 2: (.*?)$', target):
        a = AUDIT_ASPECTS.index(m[1])
        regions[m.start():m.end()] = [(a, 2)] * (m.end()-m.start())
        for side in (2, 3):
            value = m[side]
            if value.strip() == 'NONE':
                regions[m.start(side):m.end(side)] = [(a, 3)] * len(value)
            else:
                for chunk in re.finditer(r'[^;]+', value):
                    left, right = chunk.span()
                    while left < right and value[left].isspace(): left += 1
                    while right > left and value[right-1].isspace(): right -= 1
                    regions[m.start(side)+left:m.start(side)+right] = [(a, 1)] * (right-left)
    codes = [0] * start
    for j, (left, right) in enumerate(full['offset_mapping']):
        while left < right and text[left].isspace(): left += 1
        while right > left and text[right-1].isspace(): right -= 1
        values = set(regions[left:right])
        a, c = next(iter(values)) if len(values) == 1 else (4, 4)
        pos = start+j
        if full['offset_mapping'][j][0] >= len(target):
            # EOS attribution follows the existing objective, not a new rule.
            main = (item.get('group_ids', [])[pos] == 1 if 'group_ids' in item
                    else item['loss_weights'][pos] == LABEL_TOKEN_WEIGHT)
            a, c = (4, 0) if main else (4, 2)
        codes.append(1 + 5*a+c)
    assert len(codes) == len(item['input_ids'])
    return codes


def audit_prepare_training(tok, examples, encoded, folder, name):
    global AUDIT_RUNTIME
    if not audit_enabled(): return
    rows = prepared['train']
    by_user = collections.defaultdict(list)
    by_id = {r['id']:r for r in rows}
    hints = (globals().get('FIXED_BUDGET_CONTEXT') or {}).get('ordered_pair_ids')
    if hints is None: hints = globals().get('AUDIT_ORDERED_PAIR_IDS')
    if hints is not None and len(hints) != len(examples): raise ValueError('Audit ordered ID count mismatch.')
    for row in rows:
        for user in (label_user(row), label_first_user(row), rationale_user(row, ASPECTS)):
            if not any(r['id']==row['id'] for r in by_user[user]): by_user[user].append(row)
    snapshot=audit_import_snapshot()
    teacher_path=snapshot.get('teacher_path')
    imported=snapshot.get('pairs',{})
    catalog = []; samples = []; lookup = {}; target_by_slot = {}
    for index, (example, item) in enumerate(zip(examples, encoded)):
        if AUDIT_MODE != 'rationale31':
            has_evidence = ('\n'+AUX_MARKER+'\n') in example[2]
            seqs = [(example, item, 'combined' if has_evidence else 'label')]
        else:
            seqs = [(example['label'], item, 'label')]
            if item.get('auxiliary') is not None: seqs.append((example['evidence'], item['auxiliary'], 'evidence'))
        for ex, seq, task in seqs:
            candidates = by_user.get(ex[1], [])
            row = by_id[hints[index]] if hints is not None else candidates[0] if len(candidates)==1 else None
            if row is not None and not any(r['id']==row['id'] for r in candidates):
                raise ValueError('Audit source ID disagrees with actual training input.')
            if row is None: raise ValueError('Cannot map actual training sequence to a source pair.')
            teacher = imported.get(str(row['id']), {})
            slot = len(catalog); seq['_audit_slot'] = slot
            seq['_audit_codes'] = audit_target_codes(tok, ex[2], seq)
            target_by_slot[slot] = ex[2]
            gold = parse_labels(row['gold'])
            target_start = next(i for i, y in enumerate(seq['labels']) if y != -100)
            counts = collections.Counter(seq['_audit_codes'][target_start:])
            assert all(code > 0 for code, y in zip(seq['_audit_codes'], seq['labels']) if y != -100)
            # EOS can retain AUX_TOKEN_WEIGHT in the V3.0 objective without being evidence.
            aux = task in ('combined','evidence')
            if aux and teacher.get('import_status')=='accepted':
                expected='\n'.join(f'{a}: Review 1: {teacher["supervision"][a]["review_1"]} | Review 2: {teacher["supervision"][a]["review_2"]}' for a in ASPECTS)
                actual=ex[2].split('\n'+AUX_MARKER+'\n',1)[1] if task=='combined' else ex[2]
                if actual!=expected:raise ValueError(f'Audit chosen Teacher record disagrees with actual target: ID {row["id"]}')
            attrs = {}
            for a in ASPECTS:
                ev = teacher.get('supervision', {}).get(a)
                sides = [ev[k] for k in ('review_1','review_2')] if isinstance(ev,dict) and all(k in ev for k in ('review_1','review_2')) else []
                pattern = ('both_evidence' if all(v.strip() != 'NONE' for v in sides) else
                           'both_NONE' if all(v.strip() == 'NONE' for v in sides) else 'one_NONE') if len(sides) == 2 else 'unavailable'
                words = sum(sum(len(ch.split()) for ch in v.split(';')) for v in sides if v.strip() != 'NONE')
                ai = AUDIT_ASPECTS.index(a)
                attrs[a] = {'gold': gold[a], 'evidence_words': words,
                    'evidence_length_bin': '0' if not words else '1-12' if words <= 12 else '13-24' if words <= 24 else '25+',
                    'presence': pattern, 'tokens': {c: counts[1+5*ai+k] for k, c in enumerate(AUDIT_COMPONENTS)}}
            raw_lengths = [len(str(row.get(k, '')).split()) for k in ('reviewText_1','reviewText_2')]
            record = {'slot': slot, 'dataset_index': index, 'pair_id': row['id'], 'sample_hash': row['sample_hash'],
                'task': task, 'auxiliary_selected': aux, 'mask_reason': 'selected_full_target' if aux else 'not_selected_auxiliary',
                'prefix_condition': ('reviews + previous correct target tokens; evidence task has no Gold-label prefix'
                    if AUDIT_MODE=='rationale31' else 'reviews + previous correct target tokens; auxiliary follows four Gold labels'),
                'aspect_mask': 'none; all four aspects retained by parent',
                'priority': teacher.get('priority', 'unavailable'),
                'teacher_status': teacher.get('import_status', 'unavailable'),
                'teacher_raw_status':teacher.get('raw_status'), 'teacher_raw_priority':teacher.get('raw_priority'),
                'teacher_raw_priority_reasons':teacher.get('raw_priority_reasons',[]),
                'teacher_priority_reasons':teacher.get('priority_reasons',[]),
                'teacher_rejection_reasons':teacher.get('rejection_reasons',[]),
                'teacher_record_line':teacher.get('source_line_number'),
                'teacher_record_sha256':teacher.get('source_record_sha256'),
                'teacher_metadata_origin':teacher.get('metadata_origin','unavailable'),
                'teacher_source': teacher.get('teacher_source',{}),
                'aux_weight_token_count':seq['aux_token_count'],
                'aux_weight_count_is_evidence_selection':False,
                'review_words': sum(raw_lengths), 'input_tokens': target_start,
                'target_tokens': len(seq['labels'])-target_start, 'truncation': {'token_truncation': False,
                    'review_char_limit': MAX_REVIEW_CHARS, 'review_char_shortening_possible': MAX_REVIEW_CHARS is not None,
                    'review_char_shortened': [shorten_review(row[k]) != row[k] for k in ('reviewText_1','reviewText_2')]},
                'aspects': attrs, 'shared_tokens': {c: counts[21+k] for k,c in enumerate(AUDIT_COMPONENTS)}}
            catalog.append(record); lookup[slot] = record
    selected_pairs = {r['pair_id'] for r in catalog if r['auxiliary_selected']}
    for rec in catalog:
        rec['pair_auxiliary_selected'] = rec['pair_id'] in selected_pairs
        if not rec['auxiliary_selected']:
            rec['mask_reason'] = ('auxiliary_in_other_sequence' if rec['pair_auxiliary_selected'] else
                {'accepted':'valid_but_not_selected','rejected':'rejected_by_importer','missing':'teacher_id_missing',
                 'not_requested':'auxiliary_not_requested'}.get(rec['teacher_status'],'importer_metadata_unavailable'))
            if not rec['pair_auxiliary_selected'] and rec['teacher_status']=='accepted' and rec['priority']=='low' and globals().get('HIGH_PRIORITY_ONLY',False):
                rec['mask_reason']='excluded_by_high_priority_only'
    bundle = Path(folder)/'supervision_audit'; bundle.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ.get('RANK', '0'))
    # A fresh training run starts its own event stream; no accidental append to a previous run.
    (bundle/f'events_rank{rank}.jsonl').write_text('')
    (bundle/f'batch_checks_rank{rank}.jsonl').write_text('')
    (bundle/f'generation_rank{rank}.jsonl').write_text('')
    if rank == 0:
        audit_jsonl(bundle/'catalog.jsonl', catalog, 'w')
        audit_teacher_decisions(catalog,snapshot,bundle)
        if snapshot.get('schema'):write_json(bundle/'importer_metadata.json',snapshot)
        write_json(bundle/'provenance.json', {'teacher_path':str(teacher_path) if teacher_path else None,
            'teacher_sha256': snapshot.get('teacher_sha256'),
            'train_settings':TRAIN,'seed':SEED,'student_model':STUDENT_MODEL,
            'student_version':STUDENT_VERSION,'strategy':AUDIT_STRATEGY,
            'label_format':ACTIVE_LABEL_FORMAT,'data_hash':DATA_HASH,
            'minimum_evidence_pairs':MIN_EVIDENCE_PAIRS,'actual_evidence_pairs':len(selected_pairs),
            'train_pairs':len(rows),'sequence_slots':len(catalog),
            'selection_settings':{key:globals()[key] for key in ('EVIDENCE_PAIRS','EVIDENCE_BALANCE',
                'EVIDENCE_LOSS_WEIGHT','LABEL_ONLY_FRACTION','LABEL_TOKEN_WEIGHT','AUX_TOKEN_WEIGHT',
                'TEACHER_PRIORITY_POLICY','HIGH_PRIORITY_ONLY','TEACHER_DATA_VERSION',
                'HIGH_PRIORITY_MAX_EVIDENCE_WORDS','MAX_EVIDENCE_WORDS') if key in globals()},
            'audit_mode':AUDIT_MODE,'parent_version':AUDIT_PARENT_VERSION,'audit_revision':AUDIT_REVISION,
            'training_audit_config':audit_training_config()})
        for slot in range(len(catalog)):
            rec = catalog[slot]
            if any(s['task'] == rec['task'] for s in samples): continue
            if len(samples) >= SUPERVISION_AUDIT['sample_batches']: break
            seq = next(sq for it in encoded for sq in ([it]+([it['auxiliary']] if it.get('auxiliary') else [])) if sq['_audit_slot'] == slot)
            token_spans = []
            for code in sorted(set(seq['_audit_codes'])-{0}):
                ids = [v for v, c in zip(seq['input_ids'], seq['_audit_codes']) if c == code]
                a, c = divmod(code-1, 5)
                token_spans.append({'aspect': AUDIT_ASPECTS[a], 'component': AUDIT_COMPONENTS[c],
                    'tokens': len(ids), 'decoded': tok.decode(ids, skip_special_tokens=False)})
            samples.append({'slot': slot, 'pair_id': rec['pair_id'], 'task': rec['task'],
                'target': target_by_slot[slot], 'decoded_spans': token_spans,
                'prompt_loss_masked_but_attention_visible': True})
        write_json(bundle/'alignment_samples.json', samples)
    AUDIT_RUNTIME = {'folder': bundle, 'rank': rank, 'catalog': lookup, 'buffer': [], 'sample_batches': 0,
                     'microbatch': 0, 'epoch': 0, 'step': 0}


def audit_collate(out, items):
    if not audit_enabled() or not items or '_audit_slot' not in items[0]: return out
    seqs = []
    for it in items:
        seqs.append(it)
        if it.get('auxiliary') is not None: seqs.append(it['auxiliary'])
    size = out['labels'].shape[1]
    out['_audit_codes'] = torch.tensor([s['_audit_codes']+[0]*(size-len(s['_audit_codes'])) for s in seqs], dtype=torch.long)
    out['_audit_slots'] = torch.tensor([s['_audit_slot'] for s in seqs], dtype=torch.long)
    return out


def audit_loss_observe(ce, targets, groups=None, weights=None):
    """Reduce existing unreduced CE to small scalar tensors, detached from the graph."""
    ctx = AUDIT_BATCH_CONTEXT
    if not audit_enabled() or ctx is None: return
    with torch.no_grad():
        values = ce.detach(); valid = targets.ne(-100)
        codes = ctx['codes'][:, 1:]
        if codes.shape != values.shape: raise ValueError('Audit shifted-mask alignment mismatch.')
        if weights is not None:
            w = weights.detach()*valid
            denom = w.sum(1, keepdim=True).clamp_min(1e-8)
            contribution = values*w/denom
            main_denom = denom[:, 0]; aux_denom = main_denom
            main_weight = float(LABEL_TOKEN_WEIGHT); aux_weight = float(AUX_TOKEN_WEIGHT)
        else:
            main = valid & groups.eq(1); aux = valid & groups.eq(2)
            main_denom = main.sum(1); aux_denom = aux.sum(1)
            contribution = values*(main/main_denom[:,None].clamp_min(1) +
                EVIDENCE_LOSS_WEIGHT*aux/aux_denom[:,None].clamp_min(1))
            main_weight = 1.0; aux_weight = float(EVIDENCE_LOSS_WEIGHT)
        # 25 bins: aspect (including shared) x component. No full-logit copy to CPU.
        counts = values.new_zeros((len(values), 26)).scatter_add_(1, codes, valid.to(values.dtype))
        sums = values.new_zeros((len(values), 26)).scatter_add_(1, codes, values*valid)
        obj = values.new_zeros((len(values), 26)).scatter_add_(1, codes, contribution)
        packed = torch.stack((counts[:,1:], sums[:,1:], obj[:,1:]), dim=-1)
        masked_context = ((~valid) & ctx['attention'][:,1:].bool()).sum(1)
        extra = torch.stack((ctx['slots'].to(values.dtype), main_denom.to(values.dtype),
            aux_denom.to(values.dtype), masked_context.to(values.dtype)), dim=1)
        AUDIT_RUNTIME['buffer'].append((packed, extra, ctx['epoch'], ctx['step'], ctx['microbatch'],
            ctx['batch_pairs'], main_weight, aux_weight))
        if AUDIT_RUNTIME['sample_batches'] < SUPERVISION_AUDIT['sample_batches']:
            # A few real batches only; tensor transfer is once per batch, never per token.
            summary = {'rank': AUDIT_RUNTIME['rank'], 'epoch': ctx['epoch'], 'step': ctx['step'],
                'slots': ctx['slots'].detach().cpu().tolist(),
                'attention_counts': ctx['attention'].sum(1).detach().cpu().tolist(),
                'supervised_counts': valid.sum(1).cpu().tolist(),
                'audit_bin_counts': counts[:,1:].cpu().tolist(),
                'unassigned_supervised_tokens': 0,
                'masked_tokens_remain_in_context': masked_context.cpu().tolist()}
            audit_jsonl(AUDIT_RUNTIME['folder']/f'batch_checks_rank{AUDIT_RUNTIME["rank"]}.jsonl', [summary])
            AUDIT_RUNTIME['sample_batches'] += 1


def audit_flush():
    if AUDIT_RUNTIME is None or not AUDIT_RUNTIME['buffer']: return
    buf = AUDIT_RUNTIME['buffer']; AUDIT_RUNTIME['buffer'] = []
    sizes = [len(x[0]) for x in buf]
    packed = torch.cat([x[0] for x in buf]).cpu().tolist()
    extras = torch.cat([x[1] for x in buf]).cpu().tolist()
    rows = []; at = 0
    for entry, size in zip(buf, sizes):
        _, _, epoch, step, micro, batch_pairs, main_weight, aux_weight = entry
        for _ in range(size):
            bins = packed[at]; slot, dy, de, context = extras[at]; at += 1
            parts = {}
            for ai, aspect in enumerate(AUDIT_ASPECTS):
                parts[aspect] = {component: {'tokens': int(bins[5*ai+ci][0]),
                    'ce_sum': bins[5*ai+ci][1], 'objective_numerator': bins[5*ai+ci][2]}
                    for ci, component in enumerate(AUDIT_COMPONENTS)}
            rows.append({'slot': int(slot), 'epoch': epoch, 'step_before_update': step,
                'microbatch': micro, 'rank': AUDIT_RUNTIME['rank'], 'parts': parts,
                'label_denominator': dy, 'aux_denominator': de,
                'label_weight': main_weight, 'aux_weight': aux_weight,
                'batch_pair_denominator': batch_pairs, 'masked_context_tokens': int(context),
                'local_batch_objective_contribution': sum(x[2] for x in bins)/batch_pairs})
    audit_jsonl(AUDIT_RUNTIME['folder']/f'events_rank{AUDIT_RUNTIME["rank"]}.jsonl', rows)


class SupervisionAuditCallback(TrainerCallback):
    def on_epoch_begin(self, args, state, control, **kwargs):
        if AUDIT_RUNTIME is not None: AUDIT_RUNTIME['epoch'] = int(round(state.epoch or 0))+1

    def on_log(self, args, state, control, **kwargs):
        audit_flush()

    def on_epoch_end(self, args, state, control, **kwargs):
        # Persist every epoch, but aggregate the full history only once in audit_finalize().
        # Each rank writes its own file; no cross-rank read/barrier is needed here.
        audit_flush()

    def on_train_end(self, args, state, control, **kwargs):
        audit_flush()


def audit_attach_trainer(trainer):
    if not audit_enabled(): return
    trainer.add_callback(SupervisionAuditCallback())
    cb = trainer.callback_handler.callbacks.pop()
    trainer.callback_handler.callbacks.insert(1, cb)  # Flush before existing validation callback.
    original = trainer.compute_loss
    def observed(model, inputs, return_outputs=False, num_items_in_batch=None):
        global AUDIT_BATCH_CONTEXT
        codes = inputs.pop('_audit_codes', None); slots = inputs.pop('_audit_slots', None)
        active = codes is not None and model.training and torch.is_grad_enabled()
        if active:
            AUDIT_RUNTIME['microbatch'] += 1
            AUDIT_BATCH_CONTEXT = {'codes': codes, 'slots': slots,
                'attention': inputs['attention_mask'], 'epoch': AUDIT_RUNTIME['epoch'],
                'step': int(trainer.state.global_step), 'microbatch': AUDIT_RUNTIME['microbatch'],
                'batch_pairs': len(inputs['pair_index']) if 'pair_index' in inputs else len(slots)}
        try:
            return original(model, inputs, return_outputs, num_items_in_batch)
        finally:
            AUDIT_BATCH_CONTEXT = None
    trainer.compute_loss = observed


def audit_capture_generation(rows, decoded, generated_ids, eos_id, cap):
    if not audit_enabled(): return
    token_rows = generated_ids.detach().cpu().tolist()
    for row, raw, ids in zip(rows, decoded, token_rows):
        eos_at = ids.index(eos_id) if eos_id in ids else None
        length = eos_at+1 if eos_at is not None else len(ids)
        AUDIT_GENERATION_BUFFER.append({'sample_hash': row['sample_hash'], 'raw_output': raw,
            'generated_tokens': length, 'ended_eos': eos_at is not None,
            'hit_generation_cap_without_eos': eos_at is None and length >= cap})


def audit_flush_generation():
    if not audit_enabled() or not AUDIT_GENERATION_BUFFER: return
    rank = os.environ.get('SUDO_GPU_ID', os.environ.get('RANK', '0'))
    audit_jsonl(audit_folder()/f'generation_rank{rank}.jsonl', AUDIT_GENERATION_BUFFER)
    AUDIT_GENERATION_BUFFER.clear()


def audit_label_name(value):
    return {1:'R1', -1:'R2', 0:'SAME', None:'MISSING'}.get(value, 'INVALID')


def audit_paired_trajectories(records, folder):
    """Join existing per-task sums on the same TRAIN pair/aspect/epoch; no attribution."""
    profiles={}
    for r in records:
        if r['aspect']=='__shared__':continue
        key=(r['pair_id'],r['aspect'],r['epoch'])
        p=profiles.setdefault(key,{'pair_id':r['pair_id'],'aspect':r['aspect'],'epoch':r['epoch'],
            'gold':audit_label_name(r['attributes'].get('gold')),
            'auxiliary_selected':r.get('pair_auxiliary_selected'),
            'label_ce_sum':0.0,'label_tokens':0,'aux_ce_sum':0.0,'aux_tokens':0,
            'label_exposures':0,'aux_exposures':0,'label_objective_numerator':0.0,'aux_objective_numerator':0.0})
        label=r['parts']['label']
        if label['tokens']:
            p['label_ce_sum']+=label['ce_sum'];p['label_tokens']+=label['tokens']
            p['label_exposures']+=r['exposures'];p['label_objective_numerator']+=label['objective_numerator']
        if r['task'] in ('combined','evidence'):
            parts=[r['parts'][c] for c in ('content','format','NONE')]
            p['aux_ce_sum']+=sum(c['ce_sum'] for c in parts);p['aux_tokens']+=sum(c['tokens'] for c in parts)
            p['aux_exposures']+=r['exposures'];p['aux_objective_numerator']+=sum(c['objective_numerator'] for c in parts)
    series=collections.defaultdict(list)
    for (pair,aspect,epoch),p in profiles.items():
        p['label_ce']=p['label_ce_sum']/p['label_tokens'] if p['label_tokens'] else None
        p['aux_ce']=p['aux_ce_sum']/p['aux_tokens'] if p['aux_tokens'] else None
        series[(pair,aspect)].append(p)
    joined=[]
    for (pair,aspect),values in sorted(series.items()):
        values.sort(key=lambda p:p['epoch']);first,last=values[0],values[-1]
        dy=last['label_ce']-first['label_ce'] if first['label_ce'] is not None and last['label_ce'] is not None else None
        de=last['aux_ce']-first['aux_ce'] if first['aux_ce'] is not None and last['aux_ce'] is not None else None
        if len(values)<2:category='insufficient_epochs'
        elif first['auxiliary_selected'] is None:category='selection_unknown'
        elif first['auxiliary_selected'] is False:category='no_auxiliary_selected'
        elif dy is None or de is None:category='insufficient_supervised_tokens'
        elif de < -0.01 and dy < -0.01:category='aux_and_label_decrease'
        elif de < -0.01 and abs(dy)<=0.01:category='aux_decreases_label_within_0.01'
        elif de < -0.01 and dy>0.01:category='aux_decreases_label_increases'
        elif abs(de)<=0.01 and abs(dy)<=0.01:category='both_within_0.01'
        else:category='other'
        joined.append({'pair_id':pair,'aspect':aspect,'gold':first['gold'],
            'auxiliary_selected':first['auxiliary_selected'],'first_epoch':first['epoch'],'last_epoch':last['epoch'],
            'aux_ce_first':first['aux_ce'],'aux_ce_last':last['aux_ce'],'delta_aux_ce':de,
            'label_ce_first':first['label_ce'],'label_ce_last':last['label_ce'],'delta_label_ce':dy,
            'token_counts':{'label_first':first['label_tokens'],'label_last':last['label_tokens'],
                'aux_first':first['aux_tokens'],'aux_last':last['aux_tokens']},
            'exposure_count':{'label_total':sum(p['label_exposures'] for p in values),
                'aux_total':sum(p['aux_exposures'] for p in values)},
            'trajectory':category,'epochs':values})
    audit_jsonl(Path(folder)/'paired_trajectories.jsonl',joined,'w')
    counts=collections.Counter(r['trajectory'] for r in joined)
    examples={c:[{'pair_id':r['pair_id'],'aspect':r['aspect'],'first_epoch':r['first_epoch'],'last_epoch':r['last_epoch'],
                 'delta_aux_ce':r['delta_aux_ce'],'delta_label_ce':r['delta_label_ce'],
                 'token_counts':r['token_counts'],'exposure_count':r['exposure_count']}
                for r in joined if r['trajectory']==c][:8] for c in counts}
    return {'pair_aspect_series':len(joined),'selected_pair_aspect_series':sum(r['auxiliary_selected'] is True for r in joined),
        'category_counts':dict(counts),'representative_ids':examples,'descriptive_delta_threshold':0.01,
        'limits':'Train teacher forcing at changing model states. Same-ID co-movement is not causal utility. '
            'Aspect CE excludes shared markers/EOS/boundary tokens, which remain in existing events/trajectories. '
            'CE uses token sums/counts; exposure and different label distributions must be considered.'}


def audit_inference(name, rows, predictions, metric):
    if not audit_enabled() or metric is None or int(os.environ.get('RANK', '0')) != 0: return
    folder = audit_folder(); raw = {}
    for p in sorted(folder.glob('generation_rank*.jsonl')):
        for record in audit_read(p): raw[record['sample_hash']] = record
    epoch_match = re.search(r'validation epoch (\d+)', name)
    split = 'validation' if epoch_match else 'test' if 'test' in name.lower() else 'other'
    epoch = int(epoch_match[1]) if epoch_match else None
    checkpoint = 'epoch_'+str(epoch) if epoch is not None else 'validation_selected_best'
    events = []; confusion = collections.Counter(); transitions = collections.Counter()
    for row, prediction in zip(rows, predictions):
        gold = parse_labels(row['gold']); parsed = parse_labels(prediction)
        meta = raw.get(row['sample_hash'], {})
        for a in ASPECTS:
            y, p = audit_label_name(gold[a]), audit_label_name(parsed[a])
            confusion[(a,y,p)] += 1
            if y in ('R1','R2') and p == 'SAME': transitions['preference_to_SAME'] += 1
            if y == 'SAME' and p in ('R1','R2'): transitions['SAME_to_preference'] += 1
            if y == 'MISSING' and p in ('R1','R2','SAME'): transitions['MISSING_to_nonMISSING'] += 1
            if y in ('R1','R2','SAME') and p == 'MISSING': transitions['nonMISSING_to_MISSING'] += 1
            events.append({'pair_id': row['id'], 'sample_hash': row['sample_hash'], 'aspect': a,
                'split': split, 'epoch': epoch, 'checkpoint': checkpoint, 'gold': y, 'prediction': p,
                'parser_input': str(prediction), 'raw_output': meta.get('raw_output'),
                'parse_failure': p == 'INVALID', 'parser_fallback': False,
                'evaluation_invalid_as_missing': p == 'INVALID',
                'generated_tokens': meta.get('generated_tokens'),
                'generation_truncated': meta.get('hit_generation_cap_without_eos'),
                'generation_cap_scope': 'full_response; does not imply label-section truncation',
                'teacher_attributes': 'not_joined; Teacher available only on train'})
    # Separate split/epoch paths prevent duplicate reports if called again.
    audit_jsonl(folder/f'predictions_{split}_{epoch if epoch is not None else "best"}.jsonl', events, 'w')
    write_json(folder/f'prediction_summary_{split}_{epoch if epoch is not None else "best"}.json', {
        'split':split,'epoch':epoch,'checkpoint':checkpoint,'pairs':len(rows),
        'macro_class_f1':metric.get('f1_macro_class'), 'transitions':dict(transitions),
        'confusion':[{'aspect':a,'gold':y,'prediction':p,'count':n} for (a,y,p),n in sorted(confusion.items())],
        'existing_metrics': 'See existing metrics.json / manifest.json validation_history; evaluator unchanged.'})


def audit_summarize(folder):
    """One CPU history pass at finalization (or explicit manual rebuild); sums before means."""
    folder = Path(folder); catalog = {r['slot']:r for r in audit_read(folder/'catalog.jsonl')}
    agg = {}; seen = set(); detail_count = 0; exposure = collections.defaultdict(collections.Counter)
    for path in sorted(folder.glob('events_rank*.jsonl')):
        for event in audit_iter(path):
            identity = (event['rank'],event['epoch'],event['microbatch'],event['slot'])
            if identity in seen: raise ValueError('Duplicate audit event identity: '+str(identity))
            seen.add(identity); detail_count += 1
            exposure[event['epoch']][event['slot']] += 1
            meta = catalog[event['slot']]
            for a, components in event['parts'].items():
                key = (event['epoch'],meta['pair_id'],a,meta['task'])
                item = agg.setdefault(key, {'epoch':key[0],'pair_id':key[1],'aspect':a,'task':meta['task'],
                    'pair_auxiliary_selected':meta.get('pair_auxiliary_selected'),
                    'sequence_auxiliary_selected':meta.get('auxiliary_selected'),
                    'exposures':0,'steps':[], 'parts':{c:{'tokens':0,'ce_sum':0.0,'objective_numerator':0.0} for c in AUDIT_COMPONENTS},
                    'attributes':meta['aspects'].get(a,{}), 'priority':meta['priority'],
                    'teacher_status':meta['teacher_status'], 'teacher_source':meta['teacher_source'],
                    'review_words':meta['review_words'], 'truncation':meta['truncation']})
                item['exposures'] += 1;item['steps'].append(event['step_before_update'])
                for c, vals in components.items():
                    for k,v in vals.items():item['parts'][c][k] += v
    records = sorted(agg.values(),key=lambda x:(x['epoch'],str(x['pair_id']),x['aspect'],x['task']))
    for r in records:
        steps = r.pop('steps')
        r['step_before_update_min'],r['step_before_update_max'] = min(steps),max(steps)
        # Individual exact steps remain in rank event files; only ranges in trajectories.
        for vals in r['parts'].values(): vals['ce'] = vals['ce_sum']/vals['tokens'] if vals['tokens'] else None
    groups = {}
    for r in records:
        if r['aspect'] == '__shared__': continue
        attrs = r['attributes']
        dimensions = {'aspect_gold':r['aspect']+'|'+audit_label_name(attrs.get('gold')),
            'presence':attrs.get('presence','unavailable'),'evidence_length':attrs.get('evidence_length_bin','unavailable'),
            'priority':r['priority'],'auxiliary': 'full' if r['task'] in ('combined','evidence') else 'none',
            'pair_auxiliary': 'selected' if r['pair_auxiliary_selected'] is True else 'not_selected' if r['pair_auxiliary_selected'] is False else 'unknown',
            'aspect_gold_pair_auxiliary':r['aspect']+'|'+audit_label_name(attrs.get('gold'))+'|'+
                ('selected' if r['pair_auxiliary_selected'] is True else 'not_selected' if r['pair_auxiliary_selected'] is False else 'unknown'),
            'review_length': '<100' if r['review_words']<100 else '100-299' if r['review_words']<300 else '300+',
            'teacher_status':r['teacher_status'],'teacher_source':json.dumps(r['teacher_source'],sort_keys=True),
            'review_shortening':str(r['truncation']['review_char_shortening_possible'])}
        for dimension,value in dimensions.items():
            key = (r['epoch'],r['task'],dimension,value)
            g = groups.setdefault(key,{'epoch':key[0],'task':key[1],'dimension':dimension,'value':value,
                'pair_ids':set(),'aspect_targets':0,'exposures':0,'gold_distribution':collections.Counter(),
                'parts':{c:{'tokens':0,'ce_sum':0.0,'objective_numerator':0.0} for c in AUDIT_COMPONENTS}})
            g['pair_ids'].add(r['pair_id']);g['aspect_targets']+=1;g['exposures']+=r['exposures']
            g['gold_distribution'][audit_label_name(attrs.get('gold'))] += 1
            for c,vals in r['parts'].items():
                for k in ('tokens','ce_sum','objective_numerator'):g['parts'][c][k]+=vals[k]
    output = []
    for _,g in sorted(groups.items()):
        g['unique_pairs']=len(g['pair_ids']);g['representative_ids']=sorted(g.pop('pair_ids'))[:8]
        for vals in g['parts'].values():vals['ce']=vals['ce_sum']/vals['tokens'] if vals['tokens'] else None
        output.append(g)
    # First-vs-last observed epoch, per same pair/aspect/task (not semantic quality labels).
    series = collections.defaultdict(list)
    for r in records:
        if r['aspect'] != '__shared__':series[(r['pair_id'],r['aspect'],r['task'])].append(r)
    changes = []
    for key,values in series.items():
        values.sort(key=lambda r:r['epoch']);first,last=values[0],values[-1]
        for component in AUDIT_COMPONENTS:
            before,after=first['parts'][component],last['parts'][component]
            if before['ce'] is None or after['ce'] is None:continue
            ces=[r['parts'][component]['ce'] for r in values if r['parts'][component]['ce'] is not None]
            delta=after['ce']-before['ce']
            nonmonotonic=any(b-a>0.01 for a,b in zip(ces,ces[1:])) and any(b-a < -0.01 for a,b in zip(ces,ces[1:]))
            changes.append({'pair_id':key[0],'aspect':key[1],'task':key[2],'component':component,
                'first_epoch':first['epoch'],'last_epoch':last['epoch'],
                'first_tokens':before['tokens'],'last_tokens':after['tokens'],
                'first_ce':before['ce'],'last_ce':after['ce'],'delta_ce':delta,'epoch_ce':ces,
                'trajectory': 'single_epoch' if len(ces)<2 else 'nonmonotonic' if nonmonotonic else 'decreasing' if delta < -0.01 else 'increasing' if delta > 0.01 else 'within_0.01',
                'initial_ce_below_0p1':before['ce']<0.1})
    changes.sort(key=lambda r:r['delta_ce'])
    audit_jsonl(folder/'trajectories.jsonl',records,'w')
    write_json(folder/'group_trajectories.json',output)
    paired=audit_paired_trajectories(records,folder)
    write_json(folder/'learning_changes.json',{'series_count':len(series),'component_trajectories':len(changes),
        'paired_auxiliary_label':paired,
        'trajectory_counts':dict(collections.Counter(r['trajectory'] for r in changes)),
        'descriptive_thresholds':{'epoch_ce_change':0.01,'initially_low_ce':0.1},
        'largest_ce_decreases':changes[:20],'smallest_improvements_or_increases':list(reversed(changes[-20:])),
        'initially_lowest_ce':sorted(changes,key=lambda r:r['first_ce'])[:20],
        'limits':'Within-train teacher-forced trajectories, not free generation or causal usefulness.'})
    write_json(folder/'index.json',{'student_version':STUDENT_VERSION,'parent_version':AUDIT_PARENT_VERSION,'audit_revision':AUDIT_REVISION,
        'mode':AUDIT_MODE,'event_count':detail_count,'sequence_slots':len(catalog),
        'epochs':sorted({r['epoch'] for r in records}),'seed':SEED,
        'exposure_by_epoch':{str(epoch):{'expected_sequence_slots':len(catalog),
            'observed_sequence_exposures':sum(counts.values()),'observed_unique_slots':len(counts),
            'missing_slots':sorted(set(catalog)-set(counts)),
            'extra_exposures':sum(n-1 for n in counts.values() if n>1),
            'repeated_slots':[{'slot':slot,'exposures':n,'pair_id':catalog[slot]['pair_id']} for slot,n in counts.items() if n>1],
            'interpretation':'Distinct slots from one pair are intentional V3 append records; repeated slots may be DDP padding. Nothing silently deduplicated.'}
            for epoch,counts in sorted(exposure.items())},
        'data_hash':DATA_HASH,'teacher_path':TEACHER_FULL_PATH,
        'no_extra_model_calls':True,'per_token_offset_boundaries_separate':True,
        'objective':'Per-component objective_numerator sums are before local batch mean. '
            'local_batch_objective_contribution includes local batch denominator. '
            'Gradient accumulation, DDP and AMP scaling are outside this decomposition. '
            'Loss share is not gradient share or F1 attribution.',
        'existing_artifacts':['../training_audit.json (3.1 parents)','../train_metrics.jsonl',
            '../manifest.json','../metrics.json','../../teacher_priority_selection.json'],
        'limits':['No semantic evidence labels','No held-out/free-generation evidence evaluation',
            'No train-to-validation sample attribution','Teacher Phase2 details only if already exported; not invented',
            'Generation cap is for the full response; label-first may have complete labels before a capped evidence tail',
            'Online CE sampled at changing model states; epoch-mean trajectories are not fixed-checkpoint scoring']})


def audit_comparison_split(value):
    if value in ('validation','val'): return 'validation'
    if value == 'test': return 'test'
    raise ValueError('comparison_split must be validation (or val), or test.')


def audit_comparison_manifest(location):
    base=location if location.is_dir() else location.parent
    for path in (base/'manifest.json',base.parent/'manifest.json',base/'existing/manifest.json'):
        if path.is_file():return json.loads(path.read_text())
    return {}


def audit_comparison_records(location, split):
    """Read an explicit split; legacy JSON needs hashes, never positional/ID-only joining."""
    if not location.exists(): raise ValueError('Comparison predictions do not exist: '+str(location))
    if location.is_dir():
        if (location/'supervision_audit').is_dir():location=location/'supervision_audit'
        files=sorted(location.glob(f'predictions_{split}_*.jsonl'))
        if split=='validation':files+=sorted(location.glob('predictions_val_*.jsonl'))
        if not files:
            files=[p for p in (location/(split+'_predictions.json'),) if p.is_file()]
    else:files=[location]
    records=[]
    for file in files:
        if file.suffix=='.json':
            old=json.loads(file.read_text())
            declared=old.get('split')
            if declared and audit_comparison_split(declared)!=split:raise ValueError('Baseline JSON split disagrees with comparison_split.')
            if split=='validation' and 'test' in file.stem.lower():raise ValueError('Test predictions cannot be used for validation comparison.')
            pred=old.get('predictions');hashes=old.get('sample_hashes')
            if not isinstance(pred,list) or not isinstance(hashes,list) or not pred or len(pred)!=len(hashes):
                raise ValueError('Baseline JSON requires nonempty full predictions and sample_hashes; metric/sample previews are insufficient.')
            by_hash={r['sample_hash']:r for r in prepared['val' if split=='validation' else 'test']}
            converted=[]
            for h,text in zip(hashes,pred):
                if not isinstance(text,str):raise ValueError('Baseline predictions must be decoded strings.')
                if h not in by_hash:continue
                row=by_hash[h];gold=parse_labels(row['gold']);parsed=parse_labels(text)
                converted.extend({'pair_id':row['id'],'sample_hash':h,'aspect':a,'split':split,
                    'epoch':old.get('epoch'),'checkpoint':old.get('checkpoint','explicit_file'),
                    'gold':audit_label_name(gold[a]),'prediction':audit_label_name(parsed[a])} for a in ASPECTS)
        else:converted=audit_read(file)
        for row in converted:
            if 'split' not in row:raise ValueError('Audit prediction records must declare their split.')
            if audit_comparison_split(row['split'])!=split:continue
            if any(k not in row for k in ('sample_hash','aspect','gold','prediction')):
                raise ValueError('Comparison record missing hash/aspect/Gold/prediction.')
            records.append({**row,'_comparison_file':str(file)})
    if not records:raise ValueError(f'No {split} prediction records at {location}; refusing a zero-match comparison.')
    return records,location


def audit_choose_comparison_checkpoint(records, split, selector, manifest, location):
    """Never pool multiple checkpoints and never select a checkpoint using test F1."""
    selector=str(selector)
    epoch=None;selection_source=None
    if selector=='from_file':
        if not location.is_file():raise ValueError('from_file requires an explicit prediction file; select best or an epoch for a directory.')
        scopes={(r.get('epoch'),r.get('checkpoint')) for r in records}
        if len(scopes)!=1:raise ValueError('Prediction file contains multiple checkpoints; choose an epoch explicitly.')
        epoch=next(iter(scopes))[0];selection_source='explicit_prediction_file'
        chosen=records
    elif selector=='best' and split=='test':
        scopes={(r.get('epoch'),r.get('checkpoint')) for r in records}
        if len(scopes)!=1:raise ValueError('Multiple test checkpoints found; select an epoch explicitly, not by test F1.')
        chosen=records;epoch=next(iter(scopes))[0];selection_source='single_exported_test_checkpoint; not selected by test F1'
    else:
        if selector=='best':
            scores=[]
            for r in manifest.get('validation_history',[]):
                score=r.get('macro_class_f1',r.get('metrics',{}).get('f1_macro_class'))
                if score is not None and r.get('epoch') is not None:
                    scores.append((float(score),float(r['epoch'])))
            selection_source='manifest.validation_history'
            if not scores:
                base=location if location.is_dir() else location.parent
                for p in base.glob('prediction_summary_validation_*.json'):
                    r=json.loads(p.read_text())
                    if r.get('epoch') is not None and r.get('macro_class_f1') is not None:
                        scores.append((float(r['macro_class_f1']),float(r['epoch'])))
                selection_source='exported_validation_summaries'
            if not scores:raise ValueError('Cannot resolve best validation checkpoint: supply an epoch or from_file with an explicit file.')
            # Parent callback uses strict >: earliest epoch wins a tie.
            epoch=sorted(scores,key=lambda x:(-x[0],x[1]))[0][1]
        else:
            value=selector.removeprefix('epoch_')
            try:epoch=float(value)
            except ValueError:raise ValueError('Checkpoint selector must be best, from_file, or a positive epoch.')
            if epoch<=0 or not math.isfinite(epoch):raise ValueError('Checkpoint epoch must be positive and finite.')
            selection_source='explicit_epoch'
        chosen=[r for r in records if r.get('epoch') is not None and float(r['epoch'])==epoch]
    if not chosen:raise ValueError(f'No {split} predictions for requested checkpoint {selector} (epoch={epoch}).')
    indexed={}
    for r in chosen:
        key=(r['sample_hash'],r['aspect'])
        if key in indexed:raise ValueError('Duplicate comparison hash/aspect within one checkpoint; refusing ambiguous join.')
        indexed[key]=r
    return indexed,{'selector':selector,'epoch':epoch,'selection_source':selection_source,
                    'checkpoints':sorted({str(r.get('checkpoint')) for r in chosen}),
                    'files':sorted({r['_comparison_file'] for r in chosen})}


def audit_compare(folder, output_folder=None):
    path=SUPERVISION_AUDIT.get('comparison_predictions_path')
    if not path:return {'status':'not_provided','reason':'No compatible baseline predictions attached.',
                        'comparison_config':audit_comparison_config()}
    split=audit_comparison_split(SUPERVISION_AUDIT.get('comparison_split','validation'))
    folder=Path(folder);path=Path(path)
    output_folder=Path(output_folder) if output_folder is not None else folder
    previous_records,location=audit_comparison_records(path,split)
    current_records,current_location=audit_comparison_records(folder,split)
    previous_config=audit_comparison_manifest(location);current_config=audit_comparison_manifest(folder)
    previous,previous_scope=audit_choose_comparison_checkpoint(previous_records,split,
        SUPERVISION_AUDIT.get('comparison_baseline_checkpoint','from_file'),previous_config,location)
    current,current_scope=audit_choose_comparison_checkpoint(current_records,split,
        SUPERVISION_AUDIT.get('comparison_current_checkpoint','best'),current_config,current_location)
    counts=collections.Counter();changed=[];unmatched=[]
    for key,r in current.items():
        old=previous.get(key)
        if old is None:
            unmatched.append({'pair_id':r.get('pair_id'),'sample_hash':r['sample_hash'],'aspect':r['aspect']});continue
        if old['gold']!=r['gold']:raise ValueError('Comparison Gold mismatch; refusing join.')
        a,b=old['prediction']==r['gold'],r['prediction']==r['gold']
        counts['both_correct' if a and b else 'both_wrong' if not a and not b else 'fixed' if b else 'regressed']+=1
        if old['prediction']!=r['prediction']:changed.append({**r,'previous_prediction':old['prediction']})
    matched=sum(counts.values())
    if not matched:raise ValueError(f'Zero matched {split} targets; check split, sample hashes and checkpoints.')
    audit_jsonl(output_folder/'comparison_changes.jsonl',changed,'w')
    config_fields=('student_model','data_hash','label_format','effective_batch_size','completed_epochs','training_examples','actual_optimizer_steps','loss_policy')
    return {'status':'joined_by_sample_hash_and_aspect' if not unmatched else 'partial_join_by_sample_hash_and_aspect',
        'split':split,'current_checkpoint':current_scope,'baseline_checkpoint':previous_scope,
        'counts':dict(counts),'current_targets':len(current),'matched_targets':matched,
        'matched_fraction':matched/len(current),'unmatched_current_targets':unmatched,
        'unused_baseline_targets':len(set(previous)-set(current)),'comparison_path':str(path),
        'comparison_config':audit_comparison_config(),
        'config_comparison':{k:{'previous':previous_config.get(k),'current':current_config.get(k)} for k in config_fields},
        'limits':'Exact label match counts include MISSING, not F1. Not a causal matched experiment. Use validation for next-run decisions; test is final reporting only.'}


def audit_compare_saved(current_path, output_dir=None):
    """Comparison-only entry point: no training, inference, event aggregation or ZIP rebuild."""
    folder=Path(current_path)
    if (folder/'supervision_audit').is_dir():folder=folder/'supervision_audit'
    output=Path(output_dir) if output_dir is not None else folder
    output.mkdir(parents=True,exist_ok=True)
    try:
        result=audit_compare(folder,output_folder=output)
    except ValueError as exc:
        write_json(output/'comparison.json',{'status':'error','error':str(exc),
            'comparison_config':audit_comparison_config(),'current_path':str(folder)})
        raise
    write_json(output/'comparison.json',result)
    print('SAVED-PREDICTION COMPARISON:',output/'comparison.json',flush=True)
    return result


def audit_finalize():
    if not audit_enabled():return
    folder=audit_folder()
    if not (folder/'catalog.jsonl').exists():return
    audit_summarize(folder)
    comparison_error=None
    try:comparison=audit_compare(folder)
    except ValueError as exc:
        comparison_error=exc
        comparison={'status':'error','error':str(exc),'split':SUPERVISION_AUDIT.get('comparison_split','validation'),
                    'comparison_config':audit_comparison_config()}
    write_json(folder/'comparison.json',comparison)
    index=json.loads((folder/'index.json').read_text())
    predictions=[json.loads(p.read_text()) for p in sorted(folder.glob('prediction_summary_*.json'))]
    findings=['# Student supervision audit', '',
        'Teacher-forced training-token fit, supervision exposure and deployed label prediction are separate measurements.', '',
        f"- Sequence slots: {index['sequence_slots']}; actual sequence exposures: {index['event_count']}; epochs: {index['epochs']}.",
        '- See catalog + rank events for exact pair/aspect IDs, steps, masks, weights and denominators.',
        '- See trajectories/group_trajectories/learning_changes for token sums, counts and first/last CE; shared/boundary tokens remain separate.',
        '- No semantic quality, causal sample utility, gradient share or new Teacher validation has been inferred.', '',
        '## Observed fit by component (sums/counts, not gradient shares)']
    catalog=audit_read(folder/'catalog.jsonl')
    all_pairs={r['pair_id'] for r in catalog}
    auxiliary_pairs={r['pair_id'] for r in catalog if r['auxiliary_selected']}
    selected_priorities=collections.Counter(r['priority'] for r in catalog if r['auxiliary_selected'])
    findings.insert(4,f"- Coverage: {len(auxiliary_pairs)}/{len(all_pairs)} unique train pairs have auxiliary supervision; selected auxiliary sequence slots by exported priority={dict(selected_priorities)}. See events for actual repeated exposures.")
    decisions=audit_read(folder/'teacher_decisions.jsonl')
    if decisions:
        reasons=collections.Counter(r['selection_reason'] for r in decisions)
        findings.insert(5,f"- Actual importer/selection decisions: {dict(reasons)}; denominator={len(decisions)} train pairs. Source lines and effective priorities are in teacher_decisions/importer_metadata, not inferred from the last raw record.")
    for epoch,exposure in index['exposure_by_epoch'].items():
        findings.insert(5,f"- Epoch {epoch} exposure: {exposure['observed_unique_slots']}/{exposure['expected_sequence_slots']} unique sequence slots, {exposure['observed_sequence_exposures']} exposures, {len(exposure['missing_slots'])} missing slots, {exposure['extra_exposures']} repeated-slot exposures (see index IDs; padding is not silently removed).")
    trajectories=audit_read(folder/'trajectories.jsonl')
    for epoch in index['epochs']:
        current=[r for r in trajectories if r['epoch']==epoch]
        totals={c:{'tokens':sum(r['parts'][c]['tokens'] for r in current),
            'sum':sum(r['parts'][c]['ce_sum'] for r in current)} for c in AUDIT_COMPONENTS}
        text=[]
        for component,v in totals.items():
            if v['tokens']:text.append(f"{component}: CE={v['sum']/v['tokens']:.6f} over {v['tokens']} supervised token exposures")
        findings.append(f"- Epoch {epoch}: "+'; '.join(text)+'.')
    changes=json.loads((folder/'learning_changes.json').read_text())
    findings.append(f"- Teacher-forced trajectory categories: {changes['trajectory_counts']}; denominator={changes['component_trajectories']} pair/aspect/task/component trajectories; descriptive thresholds={changes['descriptive_thresholds']}.")
    paired=changes['paired_auxiliary_label']
    findings += ['', '## Same-ID/aspect auxiliary and label fit',
        f"- Categories: {paired['category_counts']}; denominator={paired['pair_aspect_series']} pair/aspect series, selected={paired['selected_pair_aspect_series']}. Full epoch sums/counts and exposures: paired_trajectories.jsonl.",
        '- Gold-label loss by pair-level evidence selection is in group_trajectories with dimension=pair_auxiliary and task=label; aspect_gold_pair_auxiliary adds aspect/Gold conditioning. Sequence task remains a separate field.',
        '- '+paired['limits']]
    for category,examples in paired['representative_ids'].items():
        for r in examples[:3]:
            findings.append(f"- {category}: ID {r['pair_id']}/{r['aspect']}, epoch {r['first_epoch']}→{r['last_epoch']}; delta aux CE={r['delta_aux_ce']}, delta label CE={r['delta_label_ce']}; tokens={r['token_counts']}, exposures={r['exposure_count']}.")
    for title,key in [('Largest CE decreases','largest_ce_decreases'),('Smallest improvements/increases','smallest_improvements_or_increases')]:
        findings.append(f"- {title} (illustrative numeric changes, not utility attribution):")
        for r in changes[key][:5]:
            findings.append(f"  - ID {r['pair_id']}/{r['aspect']}/{r['task']}/{r['component']}, epoch {r['first_epoch']}→{r['last_epoch']}: CE {r['first_ce']:.6f}→{r['last_ce']:.6f}; token counts {r['first_tokens']}→{r['last_tokens']}.")
    findings += ['', '## Existing label evaluation alongside training trajectories']
    for p in predictions:
        findings.append(f"- {p['split']} epoch={p['epoch']} checkpoint={p['checkpoint']}: macro-class F1={p['macro_class_f1']}, pairs={p['pairs']}, aspect targets={4*p['pairs']}; transitions={p['transitions']}.")
    findings += ['',f'Comparison: {comparison}', '',
        '## Limits', *['- '+x for x in index['limits']],
        '- Rationale evidence CE has no Gold-label prefix. Label-First evidence CE conditions on four Gold labels. Label CE itself conditions on previous correct label tokens. All are teacher-forced, not free generation.',
        '- Evidence content/format/NONE use exact character regions aligned to full-target offsets. A token crossing regions is boundary, not guessed content.',
        '- Corpus formatting and presence correctness are not semantic comparative sufficiency.',
        '- Gold preprocessing, validation order, checkpointing and parent objective are unchanged. Selection follows the logged priority/quota settings. No extra forward/backward/generation.',
        '- Retain the accompanying parent metrics/manifest; evidence CE decreasing alongside F1 does not establish causation.']
    (folder/'SUMMARY.md').write_text('\n'.join(findings)+'\n',encoding='utf-8')
    archive=folder.parent/'supervision_audit_bundle.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(folder.iterdir()):
            if path.is_file():z.write(path,path.name)
        for filename in ('manifest.json','metrics.json','training_audit.json'):
            path=folder.parent/filename
            if path.exists():z.write(path,'existing/'+filename)
    print('SUPERVISION AUDIT BUNDLE:',archive,flush=True)
    if comparison_error is not None:
        raise ValueError(f'Audit comparison failed; training artifacts and audit bundle were saved: {comparison_error}') from comparison_error
