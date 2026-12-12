"""V6.4 extensions, embedded after the V6.2 fixed-pair runtime by the builder.

No Teacher/Gold files are changed. Eligibility and dropout are prepared on Train
only, at aspect/side/chunk granularity, before any Qwen weights are loaded.
"""
V64_POLICY = 'grounded_aspect_eligibility_chunk_dropout_v3'
_V64_STATE = {}


def v64_validate_config(api):
    bridge = api['BRIDGE']
    if type(bridge['pairs']) is not int or not 1 <= bridge['pairs'] <= int(api['EVIDENCE_PAIRS']):
        raise ValueError('BRIDGE.pairs must be a positive integer within the frozen Teacher pool; '
                         'pairs=0 is unsupported. Use chunk_dropout=0 for a no-dropout control.')
    if not math.isfinite(float(bridge['task_scale'])) or float(bridge['task_scale']) <= 0:
        raise ValueError('BRIDGE.task_scale must be finite and positive.')
    if not math.isfinite(float(bridge['chunk_dropout'])) or not 0 <= float(bridge['chunk_dropout']) <= 1:
        raise ValueError('BRIDGE.chunk_dropout must be finite and in [0,1].')
    if not isinstance(bridge['rotate_ids'], bool):
        raise ValueError('BRIDGE.rotate_ids must be bool.')


def v64_grounded_chunks(text, evidence):
    """Keep whole source-grounded chunks; repeated occurrences are text-grounded.

    A repeated quote is usable as Bridge text even when its token-localization
    position is ambiguous. NONE and absent/invalid evidence are not assertions.
    """
    if not isinstance(evidence, str) or evidence.strip().upper() == 'NONE':
        return []
    chunks = []
    for chunk in re.split(r'\s*;\s*', evidence.strip()):
        if not chunk or chunk.upper() == 'NONE':
            continue
        match = align_chunk(text, chunk)
        if match['status'] == 'valid' or (match['status'] == 'ambiguous' and match.get('candidates')):
            if chunk not in chunks:
                chunks.append(chunk)
    return chunks


def select_bridge_ids(rows, selected, count=512, seed=42, *, api, supervision, sidecars):
    v64_validate_config(api)
    if int(count) != api['BRIDGE']['pairs']:
        raise ValueError('Bridge selection count differs from the requested configuration.')
    catalog, eligible, content = [], [], {}
    for row in rows:
        pid = int(row['id'])
        if pid not in selected:
            continue
        cand = supervision[pid]['supervision']
        sides = {a: {f'review_{s}': v64_grounded_chunks(row[f'reviewText_{s}'], cand[a][f'review_{s}'])
                     for s in (1, 2)} for a in ASPECT_ORDER}
        supported = [a for a in ASPECT_ORDER if f'{a}=MISSING' not in row['gold']
                     and sides[a]['review_1'] and sides[a]['review_2']]
        false_none = sum(sidecars[pid]['aspects'][a][f'review_{s}'].get('ignore_reason')
                         == 'gold_k5_mentioned_teacher_false_none' for a in ASPECT_ORDER for s in (1, 2))
        catalog.append({'pair_id': pid, 'eligible': bool(supported), 'supported_aspects': supported,
                        'grounded_chunks': sum(len(v) for a in sides.values() for v in a.values()),
                        'known_presence_without_evidence_sides': false_none})
        content[pid] = sides
        if supported:
            eligible.append(pid)
    eligible = sorted(eligible)
    if len(eligible) < count:
        raise ValueError(f'Only {len(eligible)} eligible Bridge pairs; need {count}. Gold pairs are never dropped.')
    random.Random(int(seed) + 64003).shuffle(eligible)
    epochs = int(api['TRAIN']['epochs']['rationale'])
    schedule = []
    for epoch in range(epochs):
        if api['BRIDGE'].get('rotate_ids', False):
            # Cyclic, seeded permutation: no repeat until the eligible pool is
            # exhausted, and no within-epoch duplicates even across the wrap.
            ids = [eligible[(epoch * count + j) % len(eligible)] for j in range(count)]
        else:
            ids = eligible[:count]
        schedule.append(sorted(ids))
    union = sorted(set().union(*(set(v) for v in schedule)))
    _V64_STATE.clear()
    _V64_STATE.update(content=content, ids_by_epoch=[set(v) for v in schedule], rows={r['id']: r for r in rows},
                      catalog=catalog, schedule=schedule, seed=int(seed), api=api, views=[])
    return union


def v64_epoch_examples(row, api, *, swapped=False):
    pid = int(row['id'])
    result = []
    for epoch, chosen in enumerate(_V64_STATE['ids_by_epoch']):
        if pid not in chosen:
            result.append(None)
            continue
        original = _V64_STATE['content'][pid]
        kept, before, dropped = {}, 0, 0
        for a in ASPECT_ORDER:
            kept[a] = {}
            for side in (1, 2):
                values = original[a][f'review_{side}']
                remaining = []
                for ci, chunk in enumerate(values):
                    # Same physical chunk gets the same decision in both views.
                    digest = hashlib.sha256(f'{_V64_STATE["seed"]}:{epoch}:{pid}:{a}:{side}:{ci}'.encode()).digest()
                    drop = int.from_bytes(digest[:8], 'big') / 2**64 < float(api['BRIDGE']['chunk_dropout'])
                    before += 1
                    dropped += int(drop)
                    if not drop:
                        remaining.append(chunk)
                dest = 3 - side if swapped else side
                kept[a][f'review_{dest}'] = remaining
        lines = []
        for a in ASPECT_ORDER:
            sides = [f'Review {s}: ' + ' ; '.join(kept[a][f'review_{s}'])
                     for s in (1, 2) if kept[a][f'review_{s}']]
            if sides:
                lines.append(a + ': ' + ' | '.join(sides))
        if lines:
            system = api['LABEL_SYSTEM'] + (
                '\nAdditional evidence may be incomplete. Use the full reviews to classify all four aspects. '
                'An omitted evidence side or aspect does not mean that the review lacks that aspect. '
                'Do not output evidence.')
            user = (api['label_user'](row) + '\n\nAdditional source evidence (possibly incomplete):\n'
                    + '\n'.join(lines))
            example = (system, user, row['gold'])
        else:
            example = api['label_example'](row)  # Exact main-task prompt, not an empty Bridge template.
        audit = {'pair_id': pid, 'epoch': epoch + 1, 'chunks_before': before, 'chunks_dropped': dropped,
                 'chunks_kept': before - dropped, 'label_only_fallback': not bool(lines), 'swapped': swapped}
        _V64_STATE['views'].append(audit)
        result.append({'example': example, 'audit': audit})
    return result


_v64_encode_base = encode_localization_pair


def encode_localization_pair(tok, row, paired_record, sidecar, api, version, max_input, max_total,
                             selective_cfg=None, ordinal_enabled=False):
    result = _v64_encode_base(tok, row, paired_record, sidecar, api, version, max_input, max_total,
                              selective_cfg=selective_cfg, ordinal_enabled=ordinal_enabled)
    views = []
    for view in paired_record.get('bridge_views', []):
        if view is None:
            views.append(None)
            continue
        try:
            enc = full_sequence_encoding(tok, *view['example'], api['chat_prompt'], max_input, max_total, 1)
        except ValueError as exc:
            raise ValueError(f'Bridge pair {row["id"]}, view {view["audit"]}: {exc}') from exc
        views.append({k: v for k, v in enc.items() if k not in ('rendered', 'offsets', 'prompt', 'prefix_end_index')})
    result['bridge_epoch_views'] = views
    result['bridge'] = next((v for v in views if v is not None), None)
    if float(api['LOCALIZATION']['lambda_loc']) == 0.0:
        result.pop('localization_targets')  # Disabled task: no dense zero matrix on disk/in worker RAM.
    return result


_v64_collator_base = LocalizationCollator


class LocalizationCollator(_v64_collator_base):
    def __call__(self, items):
        # The disabled localization branch still expects a batch-shaped target.
        # Materialize it only for the current microbatch, preserving all masks.
        ready = [{**item, 'localization_targets': item['localization_targets']}
                 if 'localization_targets' in item else
                 {**item, 'localization_targets': [[0.0] * 4 for _ in item['input_ids']]}
                 for item in items]
        return super().__call__(ready)


def v64_write_transport(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':')))
    tmp.replace(path)


def memory_smoke_pair(encoded, version):
    """Choose a real Bridge pair/view and run the same split tasks as training."""
    candidates = []
    for item in encoded:
        if not item.get('selected_for_auxiliary') or item.get('auxiliary') is None:
            continue
        for view in item.get('bridge_epoch_views', []):
            if view is not None:
                lengths = [len(item['input_ids']), len(item['auxiliary']['input_ids']), len(view['input_ids'])]
                candidates.append(((max(lengths), sum(lengths)), item, view))
    if not candidates:
        raise ValueError('V6.4 memory smoke requires a selected pair with evidence and a Bridge view.')
    _, item, view = max(candidates, key=lambda value: value[0])
    return {**item, 'bridge': view, 'bridge_epoch_views': [view] * 3}


def v64_select_epoch_view(item, epoch):
    views = item.get('bridge_epoch_views')
    return {**item, 'bridge': views[epoch]} if views else item


def v64_configuration(api):
    return {**api['BRIDGE'], 'policy': V64_POLICY,
            'exposure_weight_proxy': int(api['BRIDGE']['pairs']) * float(api['BRIDGE']['task_scale']),
            'proxy_interpretation': 'N x scale; not measured loss or gradient share',
            'ids_by_epoch': _V64_STATE['schedule'], 'union_ids': sorted(set().union(*_V64_STATE['ids_by_epoch'])),
            'eligibility_catalog_hash': content_hash(_V64_STATE['catalog']),
            'dropout_views_hash': content_hash(_V64_STATE['views']),
            'teacher_evidence_input_at_inference': False, 'new_output_labels': False}


def v64_write_audit(api, output, encoded, encoded_swp):
    views = _V64_STATE['views']
    summary = []
    for epoch in range(int(api['TRAIN']['epochs']['rationale'])):
        chosen = _V64_STATE['ids_by_epoch'][epoch]
        records = [v for v in views if v['epoch'] == epoch + 1 and not v['swapped']]
        if len(records) != int(api['BRIDGE']['pairs']):
            raise ValueError('Bridge/replay sequence count differs from BRIDGE.pairs in this epoch.')
        gold_counts = {a: dict(Counter(dict(p.split('=') for p in _V64_STATE['rows'][pid]['gold'].split())[a]
                                       for pid in sorted(chosen))) for a in ASPECT_ORDER}
        supported = {a: sum(v['pair_id'] in chosen and a in v['supported_aspects']
                            for v in _V64_STATE['catalog']) for a in ASPECT_ORDER}
        summary.append({'epoch': epoch + 1, 'pairs': len(chosen), 'gold_counts': gold_counts,
                        'supported_active_aspect_pairs': supported,
                        **{k: sum(v[k] for v in records) for k in
                           ('chunks_before', 'chunks_dropped', 'chunks_kept', 'label_only_fallback')}})
    path = Path(output)
    with (path / 'bridge_eligibility.jsonl').open('w') as handle:
        for row in _V64_STATE['catalog']:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    with (path / 'bridge_dropout_views.jsonl').open('w') as handle:
        for row in views:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    api['write_json'](path / 'bridge_audit.json', {'policy': V64_POLICY, 'config': v64_configuration(api),
        'eligible_pairs': sum(v['eligible'] for v in _V64_STATE['catalog']), 'epochs': summary,
        'new_model_labels': [], 'no_teacher_files_modified': True})
    lengths = [len(v['input_ids']) for pool in (encoded, encoded_swp or []) for item in pool
               for v in item.get('bridge_epoch_views', []) if v is not None]
    api['write_json'](path / 'bridge_length_audit.json', {'encoded_views': len(lengths),
        'max_total_tokens': max(lengths), 'total_cap': api['MAX_TRAIN_TOKENS'],
        'all_views_preflighted': True, 'no_truncation': True})
    print('V6.4 BRIDGE AUDIT:', json.dumps(summary), flush=True)
