"""V3.11 extensions to the V3.9 Clean runtime; no new output labels.

All pooling uses Student predictions from the input prefix, in train AND eval.
Teacher spans are auxiliary targets only, never pooling inputs or eval masks.
"""
READOUT_SCHEMA = 'student_aspect_side_soft_pool_gated_lm_readout_v2'


def guided_source_features(tok, row, prompt, ids, input_tokens, candidate=None):
    """Reuse V3.3's offset/alignment masks without adding a second tokenizer convention."""
    prefix = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    if prefix['input_ids'] != ids[:input_tokens]:
        raise ValueError('Readout input prefix differs from the full-target tokenization.')
    user = row['input'] + '\n\nReturn appearance, aroma, palate, and taste codes first.'
    regions = rendered_review_regions(prompt, user, row)
    sidecar = {'selected_for_auxiliary': candidate is not None,
        'aspects': {a: {f'review_{s}': align_side(row[f'reviewText_{s}'],
        candidate['supervision'][a][f'review_{s}'] if candidate else 'NONE') for s in (1, 2)} for a in ASPECT_ORDER}}
    enc = {'input_ids': prefix['input_ids'], 'offsets': prefix['offset_mapping'],
           'prefix_end_index': input_tokens - 1, 'rendered': prompt}
    masks = source_token_targets(enc, regions, sidecar, row, tok.all_special_ids)
    if any(not any(s == side for s in masks['review_side_ids']) for side in (1, 2)):
        raise ValueError('Both complete source reviews must have token positions for pooling.')
    return masks


_guided_encode_base = clean_encode


def clean_encode(api, tok, row, candidate, false_none, contract):
    item = _guided_encode_base(api, tok, row, candidate, false_none, contract)
    item.update(guided_source_features(tok, row, clean_prompt(api, tok, row), item['input_ids'],
                                       item['input_tokens'], candidate))
    # Store only positive positions; reconstruct a single pair's dense targets
    # on its GPU, rather than duplicating 6,640 mostly-zero matrices in workers.
    targets = item.pop('localization_targets')
    item['localization_positive_indices'] = [
        [i for i, values in enumerate(targets) if values[a]] for a in range(4)]
    return item


_guided_prepare_base = clean_prepare


def clean_prepare(api):
    loc, readout = api['LOCALIZATION'], api['GUIDED_READOUT']
    if any(not math.isfinite(float(loc[k])) or float(loc[k]) < 0
           for k in ('lambda_loc', 'rho', 'mass_weight')):
        raise ValueError('Localization coefficients must be finite and nonnegative.')
    if (not isinstance(readout['enabled'], bool) or int(readout['projection_dim']) <= 0
            or not math.isfinite(float(readout['gate_init']))):
        raise ValueError('Invalid guided readout configuration.')
    # BCE's prior shift already centers the constant-score optimum at raw zero.
    # Adding it again only to token-vs-null pooling would change the null prior,
    # not repair an algebraic inconsistency. Keep the original learned null.
    api['GUIDED_READOUT'] = {**readout,
        'pooling_score_policy': 'raw_logits_learned_length_corrected_null',
        'relation_policy': 'bias_free_linear_preserves_null_amplitude'}
    job = _guided_prepare_base(api)
    valid = [[sum(item['localization_valid'][s][a] for item in job['encoded'])
              for a in range(4)] for s in (0, 1)]
    job['guided_audit'] = {'schema': READOUT_SCHEMA, 'valid_groups_by_side_aspect': valid,
        'guided_pairs': sum(any(any(v) for v in item['localization_valid']) for item in job['encoded']),
        'selected_pairs': sum(item['selected'] for item in job['encoded']),
        'new_output_labels': [], 'pooling_reads_teacher_masks': False,
        'context_readout': 'last input-prefix token, before Gold response',
        'missing_span_policy': 'ignore localization target; retain Gold task and predicted pooling'}
    print('GUIDED READOUT PREFLIGHT:', json.dumps(job['guided_audit']), flush=True)
    return job


class EvidenceGuidedReadout(nn.Module):
    def __init__(self, hidden_size, configuration):
        super().__init__()
        self.configuration = copy.deepcopy(configuration)
        self.hidden_size = hidden_size
        dim = int(configuration['projection_dim'])
        self.localizer = EvidenceLocalizationHead(hidden_size, dim)
        self.null_bias = nn.Parameter(torch.zeros(4))
        # Do not normalize away the shrinkage induced by null pooling. A zero
        # pooled value must also remain zero after the relation projection.
        self.relation = nn.Linear(dim * 4, hidden_size, bias=False)
        self.gates = nn.Parameter(torch.full((4,), float(configuration['gate_init'])))

    def summarize(self, prefix_hidden, sides):
        """No response hidden states or Teacher masks can enter this API."""
        with torch.autocast(device_type=prefix_hidden.device.type, enabled=False):
            h = prefix_hidden.float()
            scores = self.localizer(h[None], torch.tensor([h.size(0) - 1], device=h.device))[0]
            values = self.localizer.token_projection(h)
            pooled, nulls = [], []
            for side in (1, 2):
                mask = sides.eq(side)
                side_scores = scores.T.masked_fill(~mask[None], -torch.inf)
                # Length-corrected null: duplicating background tokens must not
                # make absence impossible solely through the softmax denominator.
                null = self.null_bias + mask.sum().float().clamp_min(1).log()
                weights = torch.softmax(torch.cat([side_scores, null[:, None]], dim=1), dim=1)
                pooled.append(weights[:, :-1] @ values)
                nulls.append(weights[:, -1])  # Null value itself is the zero vector.
            e1, e2 = pooled
            residual = self.relation(torch.cat([e1, e2, e1 - e2, e1 * e2], dim=-1))
            return residual, scores, torch.stack(nulls)

    def fuse(self, states, residual, aspect_indices, *, enabled=True):
        gates = self.gates.tanh()[aspect_indices]
        if not enabled:
            gates = gates * 0.0  # Matched control keeps every trainable branch in the graph.
        return states.float() + gates[:, None] * residual[aspect_indices]


def guided_decoder(lm):
    base = lm.get_base_model() if hasattr(lm, 'get_base_model') else lm
    return (base.get_decoder() if hasattr(base, 'get_decoder') else base.model), base.get_output_embeddings()


class CleanDecisionModel(nn.Module):
    """Keep V3.9 LM decisions/format/evidence CE; add a task-connected localizer."""
    def __init__(self, lm, cfg):
        super().__init__()
        self.lm, self.cfg = lm, cfg
        self.readout = EvidenceGuidedReadout(lm.config.hidden_size, cfg['guided_readout']).to(
            device=next(lm.parameters()).device, dtype=torch.float32)
        self.latest_guided_audit = None

    def forward(self, item):
        decoder, head = guided_decoder(self.lm)
        device = next(self.lm.parameters()).device
        ids = torch.tensor([item['input_ids']], device=device)
        hidden = decoder(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                         return_dict=True).last_hidden_state[0]
        positions = torch.tensor(item['response_positions'], device=device)
        decision_indices = torch.tensor(item['decision_indices'], device=device)
        prefix_len = item['input_tokens']
        sides = torch.tensor(item['review_side_ids'], device=device)
        residual, loc_scores, nulls = self.readout.summarize(hidden[:prefix_len], sides)
        idx = torch.arange(4, device=device)
        states = hidden[positions[decision_indices] - 1]
        with torch.autocast(device_type=device.type, enabled=False):
            fused = self.readout.fuse(states, residual, idx, enabled=self.cfg['guided_readout']['enabled'])
            label_ids = torch.tensor(self.cfg['token_contract']['token_ids'], device=device)
            sub = F.linear(fused, head.weight[label_ids].float())
            gold = torch.tensor(item['gold_classes'], device=device)
            decision = metric_decision_loss(sub, gold, self.cfg['decision_loss']).mean()
        groups = torch.tensor(item['groups'], device=device)
        ce = hidden.new_zeros(len(positions), dtype=torch.float32)
        valid = (groups != -2).nonzero(as_tuple=True)[0]
        # Retain no full-input/full-vocabulary logits or large softmax graphs.
        from torch.utils.checkpoint import checkpoint
        def head_ce(h, y):
            return F.cross_entropy(head(h).float(), y, reduction='none', label_smoothing=0.0)
        chunks = [checkpoint(head_ce, hidden[positions[c] - 1], ids[0, positions[c]],
                             use_reentrant=False) for c in valid.split(32)]
        if chunks:
            ce = ce.index_copy(0, valid, torch.cat(chunks))
        zero = sub.sum() * 0.0
        fmt = groups.eq(-1)
        formatting = ce[fmt].mean() if fmt.any() else zero
        evidence = torch.stack([ce[groups.eq(ai)].mean() * float(self.cfg['aspect_aux_weights'][a])
                                if groups.eq(ai).any() else zero for ai, a in enumerate(ASPECT_ORDER)]).mean()
        loc_cfg = self.cfg['localization']
        targets = loc_scores.new_zeros(loc_scores.shape)
        for ai, positive_indices in enumerate(item['localization_positive_indices']):
            if positive_indices:
                targets[torch.tensor(positive_indices, device=device), ai] = 1.0
        loc, stats = localization_pair_loss(loc_scores[None], targets[None], sides[None],
            torch.tensor(item['localization_valid'], device=device)[None],
            torch.tensor([item['selected']], device=device), rho=loc_cfg['rho'],
            mass_weight=loc_cfg['mass_weight'], calibrate_prior=True)
        loss = (self.cfg['label_decision_weight'] * decision + self.cfg['format_token_weight'] * formatting
                + self.cfg['evidence_loss_weight'] * evidence + loc_cfg['lambda_loc'] * loc.mean())
        with torch.no_grad():
            hits = stats['recall_at_10pct_hits']
            positives = stats['recall_at_10pct_positives']
            self.latest_guided_audit = torch.stack([loc.mean(), nulls.mean(), residual.norm(dim=-1).mean(),
                self.readout.gates.tanh().abs().mean(), hits, positives,
                stats['valid_groups']]).detach()
        return loss, torch.stack([loss.detach(), decision.detach(), formatting.detach(), evidence.detach()])


def guided_optimizer_groups(model, weight_decay):
    """Keep the prescribed LR; exempt scalar gates, biases and norms from decay."""
    norm_names = {name for name, module in model.named_modules() if isinstance(module, nn.LayerNorm)}
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        exempt = (parameter.ndim < 2 or name.endswith('bias')
                  or any(name.startswith(n + '.') for n in norm_names))
        (no_decay if exempt else decay).append(parameter)
    return [{'params': decay, 'weight_decay': float(weight_decay)},
            {'params': no_decay, 'weight_decay': 0.0}]


def guided_write_job(path, job):
    """Compact internal transport only; human-facing reports retain indentation."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(job, ensure_ascii=False, separators=(',', ':')))
    tmp.replace(path)


def guided_spec(module):
    return {'schema': READOUT_SCHEMA, 'hidden_size': module.hidden_size, 'configuration': module.configuration}


def guided_save(module, path):
    from safetensors.torch import save_file
    path = Path(path)
    save_file({k: v.detach().float().cpu().contiguous() for k, v in module.state_dict().items()},
              str(path / 'evidence_readout.safetensors'))
    clean_write_json(path / 'evidence_readout_config.json', guided_spec(module))
    return {name: file_hash(path / name) for name in ('evidence_readout.safetensors', 'evidence_readout_config.json')}


_guided_save_adapter_base = clean_save_adapter


def clean_save_adapter(model, tok, path, metadata):
    _guided_save_adapter_base(model, tok, path, metadata)
    core = model.module if hasattr(model, 'module') else model
    hashes = guided_save(core.readout, path)
    meta = json.loads((Path(path) / 'checkpoint_metadata.json').read_text())
    clean_write_json(Path(path) / 'checkpoint_metadata.json', {**meta, 'guided_readout': guided_spec(core.readout),
                                                             'readout_hashes': hashes})


_guided_load_merged_base = clean_load_merged


def clean_load_merged(api, adapters, weights, device):
    from safetensors.torch import load_file
    specs, states, keys = [], [], set()
    for path in map(Path, adapters):
        meta = json.loads((path / 'checkpoint_metadata.json').read_text())
        for name, digest in meta['readout_hashes'].items():
            if file_hash(path / name) != digest:
                raise ValueError('Guided-readout checkpoint content changed.')
        specs.append(json.loads((path / 'evidence_readout_config.json').read_text()))
        states.append(load_file(str(path / 'evidence_readout.safetensors'), device='cpu'))
        keys.add(meta['training_key'])
    if len(keys) != 1 or any(s != specs[0] for s in specs):
        raise ValueError('Cannot soup different readout architectures/training runs.')
    if specs[0]['schema'] != READOUT_SCHEMA or any(set(s) != set(states[0]) for s in states):
        raise ValueError('Readout schema/state mismatch.')
    module = EvidenceGuidedReadout(specs[0]['hidden_size'], specs[0]['configuration'])
    averaged = {k: sum(float(w) * s[k].float() for w, s in zip(weights, states)) for k in states[0]}
    module.load_state_dict(averaged, strict=True)
    lm = _guided_load_merged_base(api, adapters, weights, device)
    # Do not register custom weights into a vanilla HF CausalLM export: save
    # the readout alongside it and restore explicitly, including Test-only runs.
    object.__setattr__(lm, '_guided_readout', module.to(device=device, dtype=torch.float32).eval())
    return lm


def guided_save_export(lm, path):
    hashes = guided_save(lm._guided_readout, path)
    clean_write_json(Path(path) / 'evidence_readout_manifest.json', hashes)


def guided_restore_export(lm, path):
    from safetensors.torch import load_file
    path = Path(path)
    for name, digest in json.loads((path / 'evidence_readout_manifest.json').read_text()).items():
        if file_hash(path / name) != digest:
            raise ValueError('Best-model readout content differs from export manifest.')
    spec = json.loads((path / 'evidence_readout_config.json').read_text())
    if spec['schema'] != READOUT_SCHEMA:
        raise ValueError('Wrong readout export schema.')
    module = EvidenceGuidedReadout(spec['hidden_size'], spec['configuration'])
    module.load_state_dict(load_file(str(path / 'evidence_readout.safetensors'), device='cpu'), strict=True)
    object.__setattr__(lm, '_guided_readout', module.to(next(lm.parameters()).device, dtype=torch.float32).eval())


def guided_inference_state(api, tok, row, prompt):
    ids = tok.encode(prompt, add_special_tokens=False)
    masks = guided_source_features(tok, row, prompt, ids, len(ids))  # No Gold or Teacher argument.
    return {'prefix_len': len(ids), 'sides': masks['review_side_ids']}


def guided_effective_gate(lm, aspect_index):
    module = lm._guided_readout
    enabled = module.configuration['enabled'] and not getattr(lm, '_guided_ablation', False)
    return float(module.gates[aspect_index].tanh()) if enabled else 0.0


def guided_step(lm, state, ai, label_ids, **kwargs):
    from types import SimpleNamespace
    decoder, head = guided_decoder(lm)
    kwargs.pop('logits_to_keep', None)
    out = decoder(**kwargs)
    h = out.last_hidden_state[0]
    module = lm._guided_readout
    if 'residual' not in state:
        if kwargs.get('past_key_values') is not None or h.size(0) < state['prefix_len']:
            raise ValueError('Evidence readout must be initialized on the full review prefix.')
        residual, _, nulls = module.summarize(h[:state['prefix_len']],
            torch.tensor(state['sides'], device=h.device))
        state['residual'], state['nulls'] = residual, nulls
    enabled = module.configuration['enabled'] and not getattr(lm, '_guided_ablation', False)
    fused = module.fuse(h[-1:], state['residual'], torch.tensor([ai], device=h.device), enabled=enabled)
    with torch.autocast(device_type=h.device.type, enabled=False):
        logits = F.linear(fused, head.weight[label_ids].float())
    return SimpleNamespace(logits=logits[None], past_key_values=out.past_key_values)
