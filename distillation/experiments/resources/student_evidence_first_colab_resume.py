"""Persistent Drive checkpoints and audit for the original V7.1 Colab objective.

Embedded after student_evidence_first_colab.py; no external helpers needed in Colab.
Only committed optimizer boundaries are resumable; best-validation is an export,
never substituted for latest optimizer state when continuing the same run.
"""
CHECKPOINT_OWNER = 'sudo_v71_drive_v2'


def local_root(identity):
    path = Path(LOCAL_WORK_DIR) / identity['training_key']
    path.mkdir(parents=True, exist_ok=True)
    return path


def capture_rng():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'cuda0': torch.cuda.get_rng_state(0)}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state(state['cuda0'], device=0)


def to_cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: to_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(to_cpu(v) for v in value)
    return value


def publish_directory(local, relative, identity, metadata=None):
    """Copy from fast local storage; READY is written only after all files close."""
    local = Path(local)
    destination = Path(OUTPUT_DIR) / relative
    if destination.exists():
        raise FileExistsError(f'Immutable checkpoint already exists: {destination}')
    destination.mkdir(parents=True)
    files = {}
    for source in sorted(local.rglob('*')):
        if not source.is_file():
            continue
        rel = source.relative_to(local)
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = target.with_name(target.name + '.partial')
        shutil.copyfile(source, staging)
        if staging.stat().st_size != source.stat().st_size:
            raise IOError('Incomplete Drive checkpoint copy.')
        staging.replace(target)
        files[str(rel)] = {'bytes': source.stat().st_size, 'sha256': file_sha(source)}
    manifest = {'owner': CHECKPOINT_OWNER, 'training_key': identity['training_key'],
                'files': files, 'metadata': metadata or {}}
    write_json(destination / 'READY.json', manifest)
    return str(relative)


def localize_directory(relative, identity):
    """Verify committed bytes while copying once, then read the local cache."""
    remote = Path(OUTPUT_DIR) / relative
    manifest = json.loads((remote / 'READY.json').read_text())
    if manifest['owner'] != CHECKPOINT_OWNER or manifest['training_key'] != identity['training_key']:
        raise ValueError('Checkpoint owner/training identity mismatch.')
    local = local_root(identity) / 'checkpoints' / Path(relative).name
    local.mkdir(parents=True, exist_ok=True)
    for rel, expected in manifest['files'].items():
        if Path(rel).is_absolute() or '..' in Path(rel).parts:
            raise ValueError('Unsafe checkpoint-relative path.')
        target = local / rel
        if target.is_file() and target.stat().st_size == expected['bytes'] and file_sha(target) == expected['sha256']:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(remote / rel, target)
        if target.stat().st_size != expected['bytes'] or file_sha(target) != expected['sha256']:
            raise IOError(f'Checkpoint checksum failed: {relative}/{rel}')
    return local


def find_latest_resume(identity):
    pointer_path = Path(OUTPUT_DIR) / 'resume_latest.json'
    candidates = []
    if pointer_path.exists():
        try:
            pointer = json.loads(pointer_path.read_text())
        except (OSError, ValueError):
            pointer = {'training_key': identity['training_key'], 'paths': []}
        if pointer['training_key'] != identity['training_key']:
            raise ValueError('Resume pointer belongs to another training run.')
        candidates.extend(pointer['paths'])
    # Also recover a complete checkpoint if interruption happened before pointer publication.
    for ready in (Path(OUTPUT_DIR) / 'resume').glob('*/READY.json'):
        if str(ready.parent.relative_to(OUTPUT_DIR)) not in candidates:
            candidates.append(str(ready.parent.relative_to(OUTPUT_DIR)))
    ranked = []
    for relative in candidates:
        try:
            meta = json.loads((Path(OUTPUT_DIR) / relative / 'READY.json').read_text())
            if meta['owner'] == CHECKPOINT_OWNER and meta['training_key'] == identity['training_key']:
                ranked.append((meta['metadata']['attempted_updates'], relative))
        except (OSError, ValueError, KeyError):
            continue
    for _, relative in sorted(ranked, reverse=True):
        try:
            local = localize_directory(relative, identity)
            # Own checkpoint only, verified against READY. RNG numpy state requires pickle.
            payload = torch.load(local / 'training_state.pt', map_location='cpu', weights_only=False)
            if payload['training_key'] != identity['training_key']:
                raise ValueError('Resume payload identity mismatch.')
            return local, payload, relative
        except (OSError, ValueError, RuntimeError, EOFError, KeyError) as exc:
            print('Skipping incomplete/corrupt resume checkpoint:', relative, type(exc).__name__, flush=True)
    if ranked or pointer_path.exists() or candidates:
        raise RuntimeError('No complete resume state could be recovered; refusing to restart all training silently.')
    return None, None, None


def commit_training_audit(progress, pair_events, update_events, identity):
    if not update_events:
        return
    name = f"audit/train_chunks/u{update_events[0]['attempted_update']:06d}_{update_events[-1]['attempted_update']:06d}_{uuid.uuid4().hex[:8]}.json"
    local = local_root(identity) / 'audit_chunk.json'
    write_json(local, {'training_key': identity['training_key'], 'pair_events': pair_events,
                      'update_events': update_events})
    destination = Path(OUTPUT_DIR) / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix('.partial')
    shutil.copyfile(local, temp)
    temp.replace(destination)
    progress['audit_chunks'].append({'path': name, 'sha256': file_sha(local)})
    pair_events.clear()
    update_events.clear()


def save_resume(model, optimizer, scheduler, scaler, dtype, progress, pair_events, update_events, identity):
    started = time.perf_counter()
    commit_training_audit(progress, pair_events, update_events, identity)
    local = local_root(identity) / 'resume_staging'
    if local.exists():
        shutil.rmtree(local)
    local.mkdir()
    model.save_pretrained(local, safe_serialization=True, selected_adapters=['default'])
    payload = {'training_key': identity['training_key'], 'precision': str(dtype),
               'progress': copy.deepcopy(progress), 'rng': capture_rng(),
               'optimizer': to_cpu(optimizer.state_dict()), 'scheduler': scheduler.state_dict(),
               'scaler': scaler.state_dict(),
               'parameter_names': [n for n, p in model.named_parameters() if p.requires_grad]}
    torch.save(payload, local / 'training_state.pt')
    write_json(local / 'checkpoint_metadata.json', {
        'training_key': identity['training_key'], 'epoch': progress['epoch'], 'next_pair_cursor': progress['cursor'],
        'attempted_updates': progress['attempted_updates'], 'successful_updates': progress['successful_updates'],
        'checkpoint_kind': 'latest_full_training_state', 'precision': str(dtype),
        'batch_size': TRAIN['batch_size'], 'gradient_accumulation': TRAIN['gradient_accumulation']})
    relative = f"resume/step_{progress['attempted_updates']:06d}_{uuid.uuid4().hex[:8]}"
    publish_directory(local, relative, identity, {'attempted_updates': progress['attempted_updates']})
    old_pointer = Path(OUTPUT_DIR) / 'resume_latest.json'
    try:
        previous = json.loads(old_pointer.read_text()).get('paths', []) if old_pointer.exists() else []
    except (OSError, ValueError):
        previous = []
    if progress.get('resume_parent'):
        previous = [progress['resume_parent']] + [p for p in previous if p != progress['resume_parent']]
    retained = [relative] + [p for p in previous if p != relative][:CHECKPOINT['keep_resume'] - 1]
    write_json(old_pointer, {'training_key': identity['training_key'], 'paths': retained})
    progress['resume_parent'] = relative
    # Only prune this notebook's committed rolling resume artifacts, never epoch/best checkpoints.
    for ready in (Path(OUTPUT_DIR) / 'resume').glob('*/READY.json'):
        folder = ready.parent
        try:
            meta = json.loads(ready.read_text())
        except (OSError, ValueError):
            continue
        if (str(folder.relative_to(OUTPUT_DIR)) not in retained and meta.get('owner') == CHECKPOINT_OWNER
                and meta.get('training_key') == identity['training_key']):
            shutil.rmtree(folder)
    shutil.rmtree(local)
    seconds = time.perf_counter() - started
    progress['checkpoint_io_seconds'] += seconds
    print(f"SAVED Drive step={progress['attempted_updates']} cursor={progress['cursor']} ({seconds:.1f}s)", flush=True)
    return time.monotonic()


def save_epoch_adapter(model, epoch, progress, identity):
    index_path = Path(OUTPUT_DIR) / 'epoch_checkpoints.json'
    entries = json.loads(index_path.read_text()) if index_path.exists() else []
    previous = next((e for e in entries if e['epoch'] == epoch), None)
    if previous:
        prev_local = localize_directory(previous['path'], identity)
        if file_sha(prev_local / 'adapter_model.safetensors') != previous['sha256']:
            raise RuntimeError('Committed epoch adapter checksum mismatch on Drive.')
        return previous
    local = local_root(identity) / 'epoch_staging'
    if local.exists():
        shutil.rmtree(local)
    local.mkdir()
    model.save_pretrained(local, safe_serialization=True, selected_adapters=['default'])
    write_json(local / 'checkpoint_metadata.json', {'epoch': epoch, 'training_key': identity['training_key'],
                'attempted_updates': progress['attempted_updates'], 'successful_updates': progress['successful_updates']})
    relative = publish_directory(local, f'checkpoints/epoch_{epoch}_{uuid.uuid4().hex[:8]}', identity)
    entry = {'epoch': epoch, 'path': relative, 'sha256': file_sha(local / 'adapter_model.safetensors')}
    entries.append(entry)
    write_json(index_path, entries)
    shutil.rmtree(local)
    return entry


def response_forward(model, items, pad_token_id=0):
    """True microbatch1/2, response-only shifted projection, unchanged pair mean."""
    width = max(len(item['input_ids']) for item in items)
    device = next(model.parameters()).device
    ids = torch.tensor([x['input_ids'] + [pad_token_id] * (width - len(x['input_ids'])) for x in items], device=device)
    mask = torch.tensor([[1] * len(x['input_ids']) + [0] * (width - len(x['input_ids'])) for x in items], device=device)
    prediction_positions = torch.tensor(sorted({p-1 for x in items for p in x['positions']}), device=device)
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False,
                   logits_to_keep=prediction_positions).logits
    objectives, diagnostics = [], []
    for bi, item in enumerate(items):
        positions = torch.tensor(item['positions'], device=device)
        chosen = torch.searchsorted(prediction_positions, positions - 1)
        values = logits[bi].index_select(0, chosen)
        targets = ids[bi, positions]
        def ce_block(z, y):
            return F.cross_entropy(z.float(), y, reduction='none')
        ce = torch.cat([checkpoint(ce_block, values[i:i+32], targets[i:i+32], use_reentrant=False)
                        for i in range(0, len(targets), 32)])
        groups = torch.tensor(item['groups'], device=device)
        label = ce[groups.eq(1)].mean()
        evidence = ce[groups.eq(2)].mean() if groups.eq(2).any() else label * 0
        objective = label + EVIDENCE_LOSS_WEIGHT * evidence
        objectives.append(objective)
        label_a = torch.tensor(item['label_aspects'], device=device)
        evidence_s = torch.tensor(item['evidence_sides'], device=device)
        sums, count_tensors = [], []
        for a in range(4):
            active = label_a.eq(a)
            sums.append(ce[active].detach().sum())
            count_tensors.append(active.sum())
        for side in range(8):
            active = evidence_s.eq(side)
            sums.append(ce[active].detach().sum())
            count_tensors.append(active.sum())
        detached = torch.stack([objective.detach(), label.detach(), evidence.detach(), *sums,
                                *count_tensors]).float().cpu().tolist()
        counts = [int(c) for c in detached[15:]]
        diagnostics.append({'id': item['id'], 'selected': item['selected'], 'objective': detached[0],
             'label_section_ce': detached[1], 'evidence_section_ce': detached[2],
             'label_value_nll_sum': detached[3:7], 'label_value_tokens': counts[:4],
             'side_evidence_nll_sum': detached[7:15], 'side_evidence_tokens': counts[4:],
             'input_tokens': item['input_tokens'], 'sequence_tokens': len(item['input_ids']),
             'microbatch_padding_tokens': width - len(item['input_ids'])})
    return torch.stack(objectives).mean(), diagnostics


def evaluation_key(identity):
    # Export/checkpoint intervals are not learning or evaluation knobs.
    return signature({'training_key': identity['training_key'],
                      'eval': {k: v for k, v in EVAL.items() if k != 'save_every_pairs'},
                      'policy': 'original_v71_greedy_evidence_then_labels_v2'})


def evidence_diagnostics(text, row):
    block = str(text).split(LABEL_MARKER, 1)[0]
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    result = {}
    for aspect in ASPECTS:
        matched = [re.fullmatch(re.escape(aspect) + r': Review 1: (.*?) \| Review 2: (.*?)', line)
                   for line in lines if line.startswith(aspect + ':')]
        matched = [m for m in matched if m]
        if len(matched) != 1:
            result[aspect] = {'format_valid': False, 'sides': []}
            continue
        sides = []
        for side in (1, 2):
            value = matched[0].group(side).strip()
            source = row[f'reviewText_{side}']
            chunks = [v.strip() for v in value.split(';') if v.strip()]
            none = value.upper() == 'NONE'
            words = [] if none else normalize_grounding_text(value).split()
            source_words = set(normalize_grounding_text(source).split())
            absent = sorted(set(words) - source_words)
            sides.append({'side': side, 'none': none, 'words': 0 if none else sum(len(v.split()) for v in chunks),
                          'chunks': 0 if none else len(chunks), 'word_cap': MAX_EVIDENCE_WORDS,
                          'over_word_cap': not none and sum(len(v.split()) for v in chunks) > MAX_EVIDENCE_WORDS,
                          'token_grounded': bool(none or (words and not absent)),
                          'contiguous_chunks': 0 if none else sum(evidence_chunk_is_grounded(v, source) for v in chunks),
                          'words_absent_from_review': absent[:20]})
        result[aspect] = {'format_valid': True, 'sides': sides}
    return result


def confusion_audit(rows, predictions):
    label_names = ['R1', 'R2', 'SAME', 'MISSING', 'INVALID']
    def semantic(value):
        return 'INVALID' if value == 'INVALID' else render_label(value)
    tables, errors = {}, {}
    for aspect in ASPECTS:
        matrix = {g: {p: 0 for p in label_names} for g in label_names[:-1]}
        for row, prediction in zip(rows, predictions):
            g, p = semantic(parse_labels(row['gold'])[aspect]), semantic(parse_labels(prediction)[aspect])
            matrix[g][p] += 1
        tables[aspect] = matrix
        errors[aspect] = {
            'preference_to_same': sum(matrix[g]['SAME'] for g in ('R1', 'R2')),
            'same_to_preference': sum(matrix['SAME'][p] for p in ('R1', 'R2')),
            'preference_polarity_flip': matrix['R1']['R2'] + matrix['R2']['R1'],
            'active_to_missing_or_invalid': sum(matrix[g][p] for g in ('R1', 'R2', 'SAME') for p in ('MISSING', 'INVALID')),
            'missing_to_active': sum(matrix['MISSING'][p] for p in ('R1', 'R2', 'SAME'))}
    return {'confusion_by_aspect': tables, 'errors_by_aspect': errors,
            'errors_overall': {k: sum(e[k] for e in errors.values()) for k in next(iter(errors.values()))}}


def cached_eval(path, snapshot, key):
    if not Path(path).exists():
        return None
    result = json.loads(Path(path).read_text())
    if result['evaluation_key'] != key or result['adapter_sha256'] != snapshot['sha256']:
        raise ValueError('Evaluation cache checkpoint/policy mismatch.')
    predictions = Path(path).with_name(Path(path).name.replace('_metrics.json', '_predictions.jsonl'))
    if not predictions.exists() or file_sha(predictions) != result.get('predictions_sha256'):
        return None
    return result


@torch.inference_mode()
def evaluate_colab(model, tok, rows, split, snapshot, identity):
    """Resume committed prediction chunks; no complete val/test regeneration on rerun."""
    key, epoch = evaluation_key(identity), snapshot['epoch']
    folder = Path(OUTPUT_DIR) / f'evaluation_{key}'
    folder.mkdir(exist_ok=True)
    metrics_path = folder / f'{split}_epoch_{epoch}_metrics.json'
    cached = cached_eval(metrics_path, snapshot, key)
    if cached:
        return cached
    partial = folder / f'{split}_epoch_{epoch}_parts'
    partial.mkdir(exist_ok=True)
    records, seconds = [], 0.0
    for path in sorted(partial.glob('part_*.json')):
        part = json.loads(path.read_text())
        if (part['evaluation_key'] != key or part['adapter_sha256'] != snapshot['sha256']
                or part['offset'] != len(records)):
            raise ValueError('Partial evaluation identity/order mismatch.')
        records.extend(part['records'])
        seconds += part['seconds']
    if [r['sample_hash'] for r in records] != [r['sample_hash'] for r in rows[:len(records)]]:
        raise ValueError('Partial predictions do not align with the requested split.')
    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    tok.padding_side = 'left'
    config = GenerationConfig.from_model_config(model.config)
    config.do_sample, config.num_beams = False, 1
    config.max_new_tokens = EVAL['max_new_tokens']
    config.pad_token_id, config.eos_token_id = tok.pad_token_id, tok.eos_token_id
    buffer, committed, part_started = [], len(records), time.perf_counter()
    for start in tqdm(range(len(records), len(rows), EVAL['batch_size']), desc=f'{split} epoch {epoch}'):
        batch = rows[start:start + EVAL['batch_size']]
        prompts = [chat_prompt(tok, EVIDENCE_FIRST_SYSTEM, evidence_first_user(r)) for r in batch]
        inputs = tok(prompts, add_special_tokens=False, padding=True, truncation=False, return_tensors='pt').to('cuda')
        with torch.autocast('cuda', dtype=native_compute_dtype()):
            generated = model.generate(**inputs, generation_config=config, use_cache=True)
        completions = generated[:, inputs.input_ids.shape[1]:].tolist()
        for row, tokens in zip(batch, completions):
            ended = tok.eos_token_id in tokens
            tokens = tokens[:tokens.index(tok.eos_token_id)] if ended else tokens
            text = tok.decode(tokens, skip_special_tokens=True)
            prediction = extract_final_labels(text)
            buffer.append({'id': row['id'], 'sample_hash': row['sample_hash'], 'reviewer': row['reviewer'],
                           'gold': row['gold'], 'prediction': prediction, 'raw_output': text,
                           'generated_tokens': len(tokens) + int(ended),
                           'generation_cap_reached': not ended and len(tokens) >= EVAL['max_new_tokens'],
                           'evidence_layout_valid': evidence_layout_valid(text),
                           'evidence_audit': evidence_diagnostics(text, row)})
        if len(buffer) >= EVAL['save_every_pairs'] or start + len(batch) == len(rows):
            elapsed = time.perf_counter() - part_started
            part = {'evaluation_key': key, 'adapter_sha256': snapshot['sha256'],
                    'offset': committed, 'records': buffer, 'seconds': elapsed}
            write_json(partial / f'part_{committed:06d}.json', part)
            records.extend(buffer)
            committed = len(records)
            seconds += elapsed
            buffer = []
            part_started = time.perf_counter()
        del inputs, generated
    predictions = [r['prediction'] for r in records]
    metrics = score_predictions(rows, predictions)
    groups = {'all_token_grounded': [], 'has_ungrounded_words': [], 'invalid_evidence_layout': []}
    for i, rec in enumerate(records):
        if not rec['evidence_layout_valid']:
            groups['invalid_evidence_layout'].append(i)
        elif any(not side['token_grounded'] for a in rec['evidence_audit'].values() for side in a['sides']):
            groups['has_ungrounded_words'].append(i)
        else:
            groups['all_token_grounded'].append(i)
    group_metrics = {g: {'pairs': len(ids), 'metrics': score_predictions([rows[i] for i in ids],
                     [predictions[i] for i in ids]) if ids else None} for g, ids in groups.items()}
    result = {'split': split, 'epoch': epoch, 'evaluation_key': key, 'adapter_sha256': snapshot['sha256'],
              'metrics': metrics, 'prediction_seconds': seconds,
              'evidence_cap_pairs': sum(r['generation_cap_reached'] for r in records),
              'evidence_layout_invalid_pairs': sum(not r['evidence_layout_valid'] for r in records),
              'evidence_word_cap_sides': sum(s['over_word_cap'] for r in records for a in r['evidence_audit'].values() for s in a['sides']),
              'lexical_evidence_groups': group_metrics, 'label_error_audit': confusion_audit(rows, predictions),
              'input_contains_teacher_evidence': False, 'evidence_semantics_verified': False,
              'confidence_scores_available': False, 'extra_audit_model_calls': 0}
    predictions_path = folder / f'{split}_epoch_{epoch}_predictions.jsonl'
    write_jsonl(predictions_path, records)
    result['predictions_sha256'] = file_sha(predictions_path)
    write_json(metrics_path, result)
    print(split, epoch, 'macro F1', metrics['f1_macro_class'], flush=True)
    return result


def consider_best(snapshot, validation, identity):
    """Publish best independently; rolling optimizer checkpoints never replace it."""
    pointer = Path(OUTPUT_DIR) / 'best_checkpoint.json'
    previous = json.loads(pointer.read_text()) if pointer.exists() else None
    score = validation['metrics']['f1_macro_class']
    if previous and previous['evaluation_key'] == evaluation_key(identity):
        if (previous['validation_macro_f1'] > score or
                (previous['validation_macro_f1'] == score and previous['epoch'] <= snapshot['epoch'])):
            return previous
    local = localize_directory(snapshot['path'], identity)
    export = local_root(identity) / 'best_export'
    if export.exists():
        shutil.rmtree(export)
    shutil.copytree(local, export)
    shutil.copytree(local_root(identity) / 'tokenizer', export, dirs_exist_ok=True)
    selected = {'training_key': identity['training_key'], 'evaluation_key': evaluation_key(identity),
                'epoch': snapshot['epoch'], 'validation_macro_f1': score,
                'criterion': 'highest_validation_macro_class_f1_earliest_tie',
                'base_model': STUDENT_MODEL, 'base_revision': identity['revision'],
                'adapter_sha256': snapshot['sha256']}
    write_json(export / 'selection_metadata.json', selected)
    relative = publish_directory(export, f'best/epoch_{snapshot["epoch"]}_{uuid.uuid4().hex[:8]}', identity)
    selected['path'] = relative
    write_json(pointer, selected)
    # Only after the new best is committed and pointed to, remove obsolete owned best exports.
    for ready in (Path(OUTPUT_DIR) / 'best').glob('*/READY.json'):
        try:
            meta = json.loads(ready.read_text())
        except (OSError, ValueError):
            continue
        if (str(ready.parent.relative_to(OUTPUT_DIR)) != relative and meta.get('owner') == CHECKPOINT_OWNER
                and meta.get('training_key') == identity['training_key']):
            shutil.rmtree(ready.parent)
    shutil.rmtree(export)
    return selected


def validate_snapshot(model, tok, snapshot, identity, live_default=False):
    path = Path(OUTPUT_DIR) / f'evaluation_{evaluation_key(identity)}' / f'val_epoch_{snapshot["epoch"]}_metrics.json'
    result = cached_eval(path, snapshot, evaluation_key(identity))
    if result is None:
        rng, was_training = capture_rng(), model.training
        try:
            if not live_default:
                local = localize_directory(snapshot['path'], identity)
                model.load_adapter(str(local), adapter_name='audit_eval', is_trainable=False)
                model.set_adapter('audit_eval')
            result = evaluate_colab(model, tok, prepared['val'], 'val', snapshot, identity)
        finally:
            if not live_default and 'audit_eval' in model.peft_config:
                model.set_adapter('default')
                model.delete_adapter('audit_eval')
            model.config.use_cache = not was_training
            if was_training:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
                model.train()
            restore_rng(rng)
    consider_best(snapshot, result, identity)
    return result


def fresh_progress(identity):
    return {'training_key': identity['training_key'], 'epoch': 1, 'cursor': 0,
            'attempted_updates': 0, 'successful_updates': 0, 'epoch_sums': [0.0, 0.0, 0.0],
            'epoch_selected': 0, 'history': [], 'audit_chunks': [], 'train_compute_seconds': 0.0,
            'checkpoint_io_seconds': 0.0, 'resume_parent': None, 'sessions': []}


def train_colab(tok, encoded, identity):
    output = Path(OUTPUT_DIR)
    complete = output / 'training_complete.json'
    if complete.exists():
        record = json.loads(complete.read_text())
        if record['training_key'] != identity['training_key']:
            raise ValueError('Training cache identity mismatch.')
        print('Training already complete. No optimizer updates will be repeated.', flush=True)
        return record
    local, payload, resumed_from = find_latest_resume(identity)
    seed_everything()
    init_adapter = local
    init_source = identity.get('init_adapter_path')
    if init_adapter is None and init_source:
        init_local = local_root(identity) / 'init_adapter'
        if init_local.exists():
            shutil.rmtree(init_local)
        shutil.copytree(Path(init_source), init_local)
        if file_sha(init_local / 'adapter_model.safetensors') != identity['init_adapter_sha256']:
            raise IOError('Init adapter checksum failed after copying to local staging.')
        init_adapter = init_local
        print(f"Fresh continuation from {init_source} (sha256={identity['init_adapter_sha256'][:12]}...)", flush=True)
    model, dtype = load_model(identity, adapter=init_adapter, train=True)
    import bitsandbytes as bnb
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.PagedAdamW8bit(parameters, lr=TRAIN['learning_rate'], weight_decay=TRAIN['weight_decay'])
    steps = len(encoded) // 8
    total = steps * TRAIN['epochs']
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(total * TRAIN['warmup_ratio']), total)
    scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
    progress = fresh_progress(identity)
    if payload:
        if payload['precision'] != str(dtype):
            raise ValueError('Resume precision differs; do not silently change BF16/FP16 mid-run.')
        progress = payload['progress']
        if payload['parameter_names'] != [n for n, p in model.named_parameters() if p.requires_grad]:
            raise ValueError('Trainable parameter order changed; optimizer state cannot be mapped safely.')
        expected = (progress['epoch'] - 1) * steps + progress['cursor'] // 8
        if progress['cursor'] % 8 or expected != progress['attempted_updates']:
            raise ValueError('Resume data cursor/update count is inconsistent.')
        optimizer.load_state_dict(payload['optimizer'])
        scheduler.load_state_dict(payload['scheduler'])
        scaler.load_state_dict(payload['scaler'])
        if scheduler.last_epoch != progress['successful_updates']:
            raise ValueError('Scheduler does not match successful optimizer updates.')
        restore_rng(payload['rng'])
        progress['resume_parent'] = resumed_from
        print(f"RESUME latest step={progress['attempted_updates']} epoch={progress['epoch']} next_pair={progress['cursor']}", flush=True)
    else:
        print('Fresh run: no committed optimizer state exists.', flush=True)
    del payload
    session_id = uuid.uuid4().hex
    progress['sessions'].append({'id': session_id, 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
             'gpu': torch.cuda.get_device_name(), 'compute_dtype': str(dtype),
             'vram_gb': torch.cuda.get_device_properties(0).total_memory / 2**30,
             'resume_from_update': progress['attempted_updates'], 'resume_path': resumed_from})
    optimizer.zero_grad(set_to_none=True)
    pair_events, update_events = [], []
    saved_at = time.monotonic()
    last_saved_attempt = progress['attempted_updates'] if resumed_from else -1
    if not resumed_from:
        saved_at = save_resume(model, optimizer, scheduler, scaler, dtype, progress, pair_events, update_events, identity)
        last_saved_attempt = 0
    torch.cuda.reset_peak_memory_stats()
    # If evaluation settings changed, score existing epoch snapshots without repeating SGD.
    index = output / 'epoch_checkpoints.json'
    if index.exists():
        for snapshot in json.loads(index.read_text()):
            if snapshot['epoch'] < progress['epoch']:
                validate_snapshot(model, tok, snapshot, identity)
    write_json(output / 'training_started.json', {'training_key': identity['training_key'], 'planned_updates': total,
               'resume_from_step': progress['attempted_updates'], 'resume_from_path': resumed_from,
               'init_adapter_sha256': identity.get('init_adapter_sha256'),
               'gpu': torch.cuda.get_device_name(), 'compute_dtype': str(dtype)})
    try:
        for epoch in range(progress['epoch'], TRAIN['epochs'] + 1):
            progress['epoch'] = epoch
            order = list(range(len(encoded)))
            random.Random(SEED + START_EPOCH_OFFSET + epoch).shuffle(order)
            if progress['cursor'] < 0 or progress['cursor'] > len(order):
                raise ValueError('Resume pair cursor out of range.')
            model.train()
            model.config.use_cache = False
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            for offset in tqdm(range(progress['cursor'], len(order), 8), desc=f'Train epoch {epoch}'):
                tick = time.perf_counter()
                window_events = []
                for micro in range(offset, offset + 8, TRAIN['batch_size']):
                    items = [encoded[i] for i in order[micro:micro + TRAIN['batch_size']]]
                    with torch.autocast('cuda', dtype=dtype):
                        loss, diagnostics = response_forward(model, items, pad_token_id=tok.pad_token_id)
                    scaler.scale(loss / TRAIN['gradient_accumulation']).backward()
                    window_events.extend(diagnostics)
                    del loss, diagnostics
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(parameters, TRAIN['max_grad_norm'])
                lr_used = optimizer.param_groups[0]['lr']
                if scaler.is_enabled():
                    before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    updated = scaler.get_scale() >= before
                elif torch.isfinite(norm):
                    optimizer.step()
                    updated = True
                else:
                    raise FloatingPointError('Non-finite BF16 gradients: latest committed state remains available.')
                if updated:
                    scheduler.step()
                    progress['successful_updates'] += 1
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - tick
                progress['train_compute_seconds'] += seconds
                progress['attempted_updates'] += 1
                progress['cursor'] = offset + 8
                for event in window_events:
                    event.update(epoch=epoch, attempted_update=progress['attempted_updates'], optimizer_updated=updated)
                    pair_events.append(event)
                    progress['epoch_sums'] = [x+y for x, y in zip(progress['epoch_sums'],
                        (event['objective'], event['label_section_ce'], event['evidence_section_ce']))]
                    progress['epoch_selected'] += int(event['selected'])
                update_events.append({'epoch': epoch, 'attempted_update': progress['attempted_updates'],
                    'session_id': session_id,
                    'successful_updates': progress['successful_updates'], 'optimizer_updated': updated,
                    'lr_used': lr_used, 'next_lr': scheduler.get_last_lr()[0],
                    'grad_norm_preclip': float(norm) if torch.isfinite(norm) else None,
                    'grad_scaler_scale': scaler.get_scale(), 'step_seconds': seconds,
                    'pairs': 8, 'sequence_tokens': sum(e['sequence_tokens'] for e in window_events),
                    'padding_tokens': sum(e['microbatch_padding_tokens'] for e in window_events),
                    'peak_allocated_gb': torch.cuda.max_memory_allocated() / 2**30,
                    'peak_reserved_gb': torch.cuda.max_memory_reserved() / 2**30})
                attempted = progress['attempted_updates']
                if attempted % TRAIN['logging_steps'] == 0:
                    print(f"step={attempted}/{total} successful={progress['successful_updates']} lr={scheduler.get_last_lr()[0]:.3g}", flush=True)
                due = attempted % CHECKPOINT['every_updates'] == 0 or time.monotonic() - saved_at >= 60 * CHECKPOINT['every_minutes']
                if due:
                    saved_at = save_resume(model, optimizer, scheduler, scaler, dtype, progress, pair_events, update_events, identity)
                    last_saved_attempt = attempted
            if progress['cursor'] != 3320 or progress['epoch_selected'] != EVIDENCE_PAIRS:
                raise RuntimeError('Original-pair/evidence exposure count failed.')
            # Save full boundary FIRST: validation interruption cannot force this epoch's SGD to repeat.
            if last_saved_attempt != progress['attempted_updates']:
                saved_at = save_resume(model, optimizer, scheduler, scaler, dtype, progress, pair_events, update_events, identity)
                last_saved_attempt = progress['attempted_updates']
            snapshot = save_epoch_adapter(model, epoch, progress, identity)
            validation = validate_snapshot(model, tok, snapshot, identity, live_default=True)
            summary = {'epoch': epoch, 'pairs_seen': progress['cursor'], 'selected_pairs': progress['epoch_selected'],
                       'label_section_ce': progress['epoch_sums'][1] / 3320,
                       'evidence_section_ce_selected': progress['epoch_sums'][2] / EVIDENCE_PAIRS,
                       'objective': progress['epoch_sums'][0] / 3320,
                       'attempted_updates': progress['attempted_updates'], 'successful_updates': progress['successful_updates'],
                       'validation_macro_f1': validation['metrics']['f1_macro_class']}
            summary['auxiliary_loss_share'] = (EVIDENCE_LOSS_WEIGHT * progress['epoch_sums'][2] /
                progress['epoch_sums'][0] if progress['epoch_sums'][0] > 0 else None)
            progress['history'] = [r for r in progress['history'] if r['epoch'] != epoch] + [summary]
            write_json(output / 'training_history.json', progress['history'])
            if epoch < TRAIN['epochs']:
                progress['epoch'], progress['cursor'] = epoch + 1, 0
                progress['epoch_sums'], progress['epoch_selected'] = [0.0, 0.0, 0.0], 0
    except BaseException:
        print('Stopped. Rerun Run All to restore the latest COMMITTED Drive state; uncommitted work may repeat.', flush=True)
        raise
    finally:
        del optimizer, scheduler, scaler, parameters, model
        gc.collect()
        torch.cuda.empty_cache()
    record = {'training_key': identity['training_key'], 'checkpoints': json.loads(index.read_text()),
              'attempted_updates': progress['attempted_updates'], 'successful_updates': progress['successful_updates'],
              'skipped_updates': progress['attempted_updates'] - progress['successful_updates'],
              'history': progress['history'], 'audit_chunks': progress['audit_chunks'],
              'sessions': progress['sessions'],
              'train_compute_seconds': progress['train_compute_seconds'],
              'checkpoint_io_seconds': progress['checkpoint_io_seconds']}
    write_json(complete, record)
    return record


def summarize_learning(training):
    """One CPU pass over committed events at completion; no repeated per-epoch history scans."""
    output = Path(OUTPUT_DIR)
    key = signature(training['audit_chunks'])
    summary_path = output / 'audit/learning_summary.json'
    if summary_path.exists() and json.loads(summary_path.read_text()).get('audit_key') == key:
        return
    catalog = {r['id']: r for r in (json.loads(line) for line in (output / 'training_catalog.jsonl').open())}
    trajectories, label_groups, update_totals, exposures = {}, defaultdict(list), [], Counter()
    for reference in training['audit_chunks']:
        path = output / reference['path']
        if file_sha(path) != reference['sha256']:
            raise IOError('Committed training audit chunk changed.')
        chunk = json.loads(path.read_text())
        if chunk['training_key'] != training['training_key']:
            raise ValueError('Audit training identity mismatch.')
        update_totals.extend(chunk['update_events'])
        for event in chunk['pair_events']:
            exposures[event['epoch'], event['id']] += 1
            for ai, aspect in enumerate(ASPECTS):
                token_count = event['label_value_tokens'][ai]
                label_ce = event['label_value_nll_sum'][ai] / token_count if token_count else None
                count = sum(event['side_evidence_tokens'][2*ai:2*ai+2])
                aux_ce = sum(event['side_evidence_nll_sum'][2*ai:2*ai+2]) / count if count else None
                row = {'epoch': event['epoch'], 'attempted_update': event['attempted_update'],
                       'label_value_ce': label_ce, 'label_value_tokens': token_count,
                       'evidence_value_ce': aux_ce, 'evidence_value_tokens': count,
                       'optimizer_updated': event['optimizer_updated']}
                record = trajectories.setdefault((event['id'], aspect), {'id': event['id'], 'aspect': aspect,
                    'gold_label': gold_relation(catalog[event['id']]['gold'], aspect),
                    'auxiliary_selected': event['selected'], 'effective_priority': catalog[event['id']]['effective_priority'],
                    'trajectory': []})
                record['trajectory'].append(row)
                if label_ce is not None:
                    group = f"epoch{event['epoch']}/{aspect}/{record['gold_label']}/selected={event['selected']}"
                    label_groups[group].append(label_ce)
    if len(exposures) != 3320 * TRAIN['epochs'] or any(n != 1 for n in exposures.values()):
        raise RuntimeError('Committed audit is missing/duplicating original-pair exposures.')
    if len(update_totals) != training['attempted_updates']:
        raise RuntimeError('Optimizer audit count does not match training progress.')
    write_json(output / 'audit/COMMITTED_CHUNKS.json', {'training_key': training['training_key'],
               'chunks': training['audit_chunks'], 'note': 'Only these chunks belong to the committed training lineage.'})
    records = []
    quadrants = Counter()
    for record in trajectories.values():
        observations = record['trajectory']
        first, last = observations[0], observations[-1]
        record.update(exposure_count=len(observations), successful_exposures=sum(r['optimizer_updated'] for r in observations),
                      label_ce_first=first['label_value_ce'], label_ce_last=last['label_value_ce'],
                      evidence_ce_first=first['evidence_value_ce'], evidence_ce_last=last['evidence_value_ce'])
        record['delta_label_ce'] = last['label_value_ce'] - first['label_value_ce'] if first['label_value_ce'] is not None and last['label_value_ce'] is not None else None
        record['delta_evidence_ce'] = last['evidence_value_ce'] - first['evidence_value_ce'] if first['evidence_value_ce'] is not None and last['evidence_value_ce'] is not None else None
        if record['delta_label_ce'] is not None and record['delta_evidence_ce'] is not None:
            quadrants[f"evidence_decreased={record['delta_evidence_ce'] < 0}/label_decreased={record['delta_label_ce'] < 0}"] += 1
        records.append(record)
    write_jsonl(output / 'audit/learning_trajectories.jsonl', records)
    write_json(summary_path, {'audit_key': key, 'pair_aspect_count': len(records),
        'joint_change_counts': dict(quadrants),
        'label_value_ce_groups': {g: {'count': len(v), 'mean': float(np.mean(v))} for g, v in label_groups.items()},
        'attempted_updates_logged': len(update_totals),
        'skipped_updates_logged': sum(not r['optimizer_updated'] for r in update_totals),
        'compute_seconds_logged': sum(r['step_seconds'] for r in update_totals),
        'peak_allocated_gb': max((r['peak_allocated_gb'] for r in update_totals), default=0),
        'interpretation': 'Teacher-forced train trajectories, not causal evidence utility or inference accuracy. Label-value CE excludes format; objective label-section CE includes format/EOS.'})


def run_colab():
    tok, encoded, identity = prepare_colab()
    if PREPARE_ONLY:
        print('PREPARE_ONLY: persistent data/tokenizer audit written; no Student weights loaded.')
        return
    training = train_colab(tok, encoded, identity)
    summarize_learning(training)
    results, model = [], None
    try:
        for snapshot in training['checkpoints']:
            path = Path(OUTPUT_DIR) / f'evaluation_{evaluation_key(identity)}' / f'val_epoch_{snapshot["epoch"]}_metrics.json'
            cached = cached_eval(path, snapshot, evaluation_key(identity))
            if cached:
                consider_best(snapshot, cached, identity)
                results.append(cached)
                continue
            if model is None:
                local = localize_directory(snapshot['path'], identity)
                model, _ = load_model(identity, local)
                result = validate_snapshot(model, tok, snapshot, identity, live_default=True)
            else:
                result = validate_snapshot(model, tok, snapshot, identity)
            results.append(result)
        selected = json.loads((Path(OUTPUT_DIR) / 'best_checkpoint.json').read_text())
        best_snapshot = next(s for s in training['checkpoints'] if s['epoch'] == selected['epoch'])
        test_path = Path(OUTPUT_DIR) / f'evaluation_{evaluation_key(identity)}' / f'test_epoch_{selected["epoch"]}_metrics.json'
        if RUN_TEST and cached_eval(test_path, best_snapshot, evaluation_key(identity)) is None:
            local = localize_directory(selected['path'], identity)
            if model is None:
                model, _ = load_model(identity, local)
            else:
                model.load_adapter(str(local), adapter_name='test_best', is_trainable=False)
                model.set_adapter('test_best')
            evaluate_colab(model, tok, prepared['test'], 'test', best_snapshot, identity)
        write_json(Path(OUTPUT_DIR) / 'completed.json', {**selected, 'test_evaluated': RUN_TEST and test_path.exists(),
                   'validation_candidates': results, 'training_updates': training['attempted_updates']})
    finally:
        if model is not None:
            del model
            gc.collect()
            torch.cuda.empty_cache()
    # Build on local disk, then copy one file to Drive. No repeated compression on unchanged reruns.
    bundle_key = signature({'best': selected, 'eval': evaluation_key(identity),
                            'audit': signature(training['audit_chunks']), 'test': RUN_TEST})
    bundle = Path(OUTPUT_DIR) / 'best_checkpoint_and_results.zip'
    bundle_meta = bundle.with_suffix('.json')
    if not bundle_meta.exists() or json.loads(bundle_meta.read_text()).get('key') != bundle_key or not bundle.exists():
        local_zip = local_root(identity) / bundle.name
        best_local = localize_directory(selected['path'], identity)
        eval_folder = Path(OUTPUT_DIR) / f'evaluation_{evaluation_key(identity)}'
        committed_audit = {r['path'] for r in training['audit_chunks']}
        with zipfile.ZipFile(local_zip, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for p in best_local.rglob('*'):
                if p.is_file():
                    archive.write(p, str(Path('best_checkpoint') / p.relative_to(best_local)))
            for p in Path(OUTPUT_DIR).rglob('*'):
                if not p.is_file():
                    continue
                relative = p.relative_to(OUTPUT_DIR)
                include = (relative.parts[0] in ('audit', eval_folder.name) or
                           (len(relative.parts) == 1 and p.suffix in ('.json', '.jsonl') and p != bundle_meta))
                if relative.parts[:2] == ('audit', 'train_chunks') and str(relative) not in committed_audit:
                    include = False
                if include:
                    archive.write(p, str(relative))
        shutil.copyfile(local_zip, bundle.with_suffix('.partial'))
        bundle.with_suffix('.partial').replace(bundle)
        write_json(bundle_meta, {'key': bundle_key, 'bytes': bundle.stat().st_size, 'sha256': file_sha(local_zip)})
    print('BEST ON DRIVE:', selected['path'], '\nBUNDLE:', bundle, flush=True)
