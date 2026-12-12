"""V3.10 runtime, embedded in the standalone notebook by build_peraspect_v310.py.

The notebook supplies the unchanged SUDO importer, parser/metrics and pair helpers.
No model or data are loaded merely by defining this cell.
"""
import copy
from contextlib import nullcontext
from datetime import timedelta
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from safetensors.torch import load_file as load_safetensors

PERASPECT_REVISION = 'peraspect_v310_atomic_codes_exact_fp16_v1'
ORDINAL_TARGETS = [[0.94,0.01,0.05], [0.01,0.94,0.05], [0.03,0.03,0.94]]


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
    temporary.replace(path)


def atomic_label_ids(tok):
    ids = [tok.encode(code, add_special_tokens=False) for code in LABEL_CODES]
    if any(len(x) != 1 for x in ids) or len({x[0] for x in ids}) != 4:
        raise ValueError(f'Codes must be distinct native single tokens: {ids}')
    if any(tok.decode(x) != code for x,code in zip(ids,LABEL_CODES)):
        raise ValueError('Code tokenizer round-trip mismatch.')
    return [x[0] for x in ids]


def aspect_prompt(tok, row, aspect):
    """Identical token prefix for all four suffixes; no labels/Teacher in input."""
    marker = f'\n\nTarget aspect: {aspect} ({ASPECT_DESCRIPTIONS[aspect]})\nLabel:'
    review_text = f'Review 1:\n{row["reviewText_1"]}\n\nReview 2:\n{row["reviewText_2"]}'
    rendered = tok.apply_chat_template(
        [{'role':'system','content':PER_ASPECT_SYSTEM},
         {'role':'user','content':review_text + marker}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    # Keep the review separator in the common prefix. No cross-boundary BPE merges.
    left, right = rendered.rsplit(marker, 1)
    prefix = left + '\n\n'
    suffix = marker[2:] + right
    prefix_ids = tok.encode(prefix, add_special_tokens=False)
    suffix_ids = tok.encode(suffix, add_special_tokens=False)
    if prefix_ids + suffix_ids != tok.encode(rendered, add_special_tokens=False):
        raise ValueError('Unsafe BPE prefix/suffix boundary; do not reuse a mismatched KV cache.')
    if len(prefix_ids) + len(suffix_ids) > TRAIN['max_input_tokens']:
        raise ValueError(f'Input overflow: pair={row["id"]}, aspect={aspect}; reviews are never truncated.')
    return prefix_ids, suffix_ids


def gate_peraspect_supervision(rows, supervision, sidecars, selected, mentions):
    """UNKNOWN=-1 is preserved explicitly; there is no side-presence BCE here."""
    active, records = copy.deepcopy(supervision), copy.deepcopy(sidecars)
    audit = {'cleared':0, 'masked_false_none':0, 'unknown_selected_sides':0,
             'side_presence_bce':'absent', 'by_aspect':{a:Counter() for a in ASPECTS}}
    for row in rows:
        pid, prof = row['id'], row['profileName']
        for aspect in ASPECTS:
            for side in (1,2):
                state = mentions.get((prof,str(row[f'reviewText_{side}']),aspect), -1)
                group = records[pid]['aspects'][aspect][f'review_{side}']
                group['gold_k5_mentioned'] = state
                if state == -1:
                    if pid in selected:
                        audit['unknown_selected_sides'] += 1
                    continue
                if pid not in active:
                    continue
                evidence = active[pid]['supervision'][aspect][f'review_{side}']
                if state == 0 and evidence.strip().upper() != 'NONE':
                    active[pid]['supervision'][aspect][f'review_{side}'] = 'NONE'
                    group.update(alignment_status='NONE', spans=[], merged_spans=[],
                                 canonical_evidence='NONE', ignore_reason='gold_k5_unmentioned_teacher_hallucination')
                    if pid in selected:
                        audit['cleared'] += 1
                        audit['by_aspect'][aspect]['cleared'] += 1
                elif state == 1 and evidence.strip().upper() == 'NONE':
                    group['ignore_reason'] = 'gold_k5_mentioned_teacher_false_none'
                    if pid in selected:
                        audit['masked_false_none'] += 1
                        audit['by_aspect'][aspect]['masked_false_none'] += 1
    return active, records, audit


def encode_aspect(tok, row, aspect, candidate, sidecar, label_ids):
    prefix, suffix = aspect_prompt(tok,row,aspect)
    prompt_ids = prefix + suffix
    semantic = gold_relation(row['gold'],aspect)
    cls = CLASS_NAMES.index(semantic)
    code = LABEL_CODES[cls]
    ids = prompt_ids + [label_ids[cls]]
    rendered = tok.apply_chat_template(
        [{'role':'system','content':PER_ASPECT_SYSTEM},
         {'role':'user','content':f'Review 1:\n{row["reviewText_1"]}\n\nReview 2:\n{row["reviewText_2"]}'
          + f'\n\nTarget aspect: {aspect} ({ASPECT_DESCRIPTIONS[aspect]})\nLabel:'}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if tok.encode(rendered + code, add_special_tokens=False) != ids:
        raise ValueError('Unsafe prompt/class-code BPE boundary.')
    evidence_labels = [-100] * len(ids)
    target = code
    masked = 0
    if candidate is not None:
        ev = candidate['supervision'][aspect]
        line = f'{aspect}: Review 1: {ev["review_1"]} | Review 2: {ev["review_2"]}'
        tail = '\n<EVIDENCE>\n' + line
        encoded = tok(tail,add_special_tokens=False,return_offsets_mapping=True)
        tail_labels = list(encoded['input_ids'])
        match = re.search(re.escape(aspect) + r': Review 1: (.*?) \| Review 2: (.*)',tail)
        for side in (1,2):
            group = sidecar['aspects'][aspect][f'review_{side}']
            if (group.get('gold_k5_mentioned',-1) == 1
                    and group.get('ignore_reason') == 'gold_k5_mentioned_teacher_false_none'
                    and match.group(side).strip().upper() == 'NONE'):
                start,end = match.span(side)
                for i,(s,e) in enumerate(encoded['offset_mapping']):
                    if s < end and e > start:
                        tail_labels[i] = -100
                        masked += 1
        if tok.encode(code+tail,add_special_tokens=False) != [label_ids[cls]]+encoded['input_ids']:
            raise ValueError('Unsafe code/evidence token boundary.')
        ids += encoded['input_ids'] + [tok.eos_token_id]
        evidence_labels += tail_labels + [tok.eos_token_id]
        target += tail
    if len(ids) > TRAIN['max_train_tokens']:
        raise ValueError(f'Total token overflow: pair={row["id"]}, aspect={aspect}.')
    return {'input_ids':ids, 'evidence_labels':evidence_labels, 'readout':len(prompt_ids)-1,
            'class':cls,'aspect':aspect,'pair_id':row['id'],'target':target,
            'masked_false_none_tokens':masked}


def prepare_peraspect(api):
    rows = api['prepared']['train']
    teacher = Path(TEACHER_FULL_PATH)
    if not teacher.is_file():
        matches = list(Path('/kaggle/input').rglob(teacher.name))
        if len(matches) != 1:
            raise FileNotFoundError(f'Attach GPT0611 Teacher: {teacher}')
        teacher = matches[0]
    api['TEACHER_FULL_PATH'] = str(teacher)
    supervision = api['import_full_rationales']()
    sha = file_hash(teacher)
    references = [RAW_REFERENCE_SELECTION,GATED_REFERENCE_SELECTION]
    selection = next((s for s in references if s['teacher_sha256']==sha),None)
    if selection is None:
        raise ValueError('Teacher checksum differs from the fixed GPT0611 raw/gated artifacts.')
    selected = set(checked_selection(selection,rows,teacher,supervision))
    if len(selected) != EVIDENCE_PAIRS or selection['selected_low_ids']:
        raise ValueError('Exactly 1660 fixed High IDs required; never reselect or backfill.')
    snapshots = teacher_source_snapshots(api,rows,teacher,supervision)
    spans, span_meta = build_source_spans(rows,supervision,sorted(selected),sha,selection,snapshots)
    sidecars = {s['pair_id']:s for s in spans}
    mentions, k5_audit = infer_gold_k5_review_mentions(rows)
    active, sidecars, gating = gate_peraspect_supervision(rows,supervision,sidecars,selected,mentions)
    old_gated = bool(selection.get('gold_k5_version'))
    print('K5 UNKNOWN clusters:', k5_audit['unknown_cluster_count'], '| selected UNKNOWN sides:',gating['unknown_selected_sides'],flush=True)
    if old_gated:
        print('WARNING: legacy k5gated input; UNKNOWN clusters =',k5_audit['unknown_cluster_count'],
              '. Previously deleted Teacher evidence cannot be restored. Prefer raw GPT0611.',flush=True)
    # The manifest pair order controls the fixed-pair budget. Do not use HF sampler padding.
    order = selection.get('ordered_pair_ids') or sorted(r['id'] for r in rows)
    if len(order)!=len(rows) or set(order)!={r['id'] for r in rows}:
        raise ValueError('Invalid fixed pair order.')
    by_id = {r['id']:r for r in rows}
    rows = [by_id[i] for i in order]
    all_sources = {k:hashlib.sha256(v.encode()).hexdigest() for k,v in api['WORKER_CELLS'].items() if k!='settings'}
    cfg = {'revision':PERASPECT_REVISION, 'student_model':STUDENT_MODEL,
           'model_revision_requested':MODEL_REVISION, 'train':TRAIN, 'seed':SEED,
           'teacher_sha256':sha,'selected_ids':sorted(selected),'data_hash':DATA_HASH,
           'pair_order_hash':content_hash(order),
           'heldout_hashes':{s:content_hash([(r['sample_hash'],r['profileName']) for r in prepared[s]]) for s in ('val','test')},
           'reviewer_hash':content_hash([r['profileName'] for r in rows]),
           'source_hashes':all_sources,'label_codes':CODE_TO_LABEL,
           'label_smoothing':LABEL_SMOOTHING,'aspect_aux_weights':ASPECT_AUX_WEIGHTS,
           'evidence_weight':EVIDENCE_LOSS_WEIGHT,'presence_pos_weight':PRESENCE_POS_WEIGHT,
           'same_margin_weight':SAME_MARGIN_WEIGHT,'same_margin_tau':SAME_MARGIN_TAU,
           'ordinal_targets':ORDINAL_TARGETS,'snapshot_epochs':SNAPSHOT_EPOCHS,
           'swap':SWAP_AUGMENTATION, 'world_size':NUM_GPUS, 'quant_4bit':QUANT_4BIT,
           'vram_budget_gb':VRAM_BUDGET_GB, 'bootstrap_samples':BOOTSTRAP_SAMPLES}
    cfg['training_key'] = content_hash(cfg)  # No dynamically resolved Hub SHA in the key.
    output = Path(OUTPUT_DIR)/'semantic'/'peraspect'
    if MEMORY_SMOKE_ONLY:
        output = output/'memory_smoke'
    return {'config':cfg,'output_dir':str(output),'teacher_path':str(teacher),
            'rows':rows, 'supervision':active,'sidecars':sidecars,
            'selection':selection,'span_metadata':span_meta,
            'k5_audit':k5_audit,'gating_audit':gating,'legacy_gated':old_gated}


def preencode_peraspect(tok, job):
    label_ids = atomic_label_ids(tok)
    encoded = [[],[]]
    selected = set(job['config']['selected_ids'])
    records = {int(k):v for k,v in job['sidecars'].items()}
    supervision = {int(k):v for k,v in job['supervision'].items()}
    for row in job['rows']:
        candidate = supervision.get(row['id']) if row['id'] in selected else None
        sidecar = records[row['id']]
        swapped = swap_track_a_pair(row,candidate,sidecar)
        for direction,(r,c,s) in enumerate([(row,candidate,sidecar),swapped]):
            group = [encode_aspect(tok,r,a,c,s,label_ids) for a in ASPECTS]
            encoded[direction].append(group)
    lengths = {}
    for split in ('train','val','test'):
        lengths[split] = {'max_prompt_tokens':0,'max_total_tokens':0,'sequences':0}
        for row in prepared[split]:
            for r in (row,swap_review_row(row)):
                common = None
                for aspect in ASPECTS:
                    prefix,suffix = aspect_prompt(tok,r,aspect)
                    if common is not None and prefix != common:
                        raise ValueError('Aspect prefixes are not identical.')
                    common = prefix
                    lengths[split]['max_prompt_tokens'] = max(lengths[split]['max_prompt_tokens'],len(prefix)+len(suffix))
                    lengths[split]['sequences'] += 1
    lengths['train']['max_total_tokens'] = max(len(e['input_ids']) for d in encoded for g in d for e in g)
    lengths['train']['gold_sequences_per_epoch'] = len(encoded[0])*4
    lengths['train']['combined_sequences_per_epoch'] = len(selected)*4
    return encoded,label_ids,lengths


def swap_review_row(row):
    # Eval only needs review text and ID; do not read Teacher or Gold labels.
    return {'id':row['id'],'reviewText_1':row['reviewText_2'],'reviewText_2':row['reviewText_1']}


def collate_aspects(examples,pad,device):
    length = max(len(e['input_ids']) for e in examples)
    return {'input_ids':torch.tensor([e['input_ids']+[pad]*(length-len(e['input_ids'])) for e in examples],device=device),
            'attention_mask':torch.tensor([[1]*len(e['input_ids'])+[0]*(length-len(e['input_ids'])) for e in examples],device=device),
            'evidence_labels':torch.tensor([e['evidence_labels']+[-100]*(length-len(e['input_ids'])) for e in examples],device=device),
            'readout':torch.tensor([e['readout'] for e in examples],device=device),
            'classes':torch.tensor([e['class'] for e in examples],device=device),
            'aux_weights':torch.tensor([ASPECT_AUX_WEIGHTS[e['aspect']] for e in examples],device=device)}


def metric_aligned_loss(z,classes):
    z = z.float()
    active = classes.ne(3)
    # sigmoid(logsumexp(real logits)-missing) == 1-softmax(z)[MISSING].
    presence_logit = torch.logsumexp(z[:,:3],dim=-1)-z[:,3]
    presence = F.binary_cross_entropy_with_logits(
        presence_logit,active.float(),pos_weight=z.new_tensor(PRESENCE_POS_WEIGHT),reduction='none')
    restricted = -(z.new_tensor(ORDINAL_TARGETS)[classes.clamp_max(2)]*F.log_softmax(z[:,:3],dim=-1)).sum(-1)
    # SAME remains its own class; no scalar preference axis or fixed tie threshold.
    margin = torch.logsumexp(torch.stack([torch.zeros_like(z[:,2]),
        (z[:,0]-z[:,2])/SAME_MARGIN_TAU,(z[:,1]-z[:,2])/SAME_MARGIN_TAU],dim=-1),dim=-1)
    ordinal = restricted*active
    same = SAME_MARGIN_WEIGHT*margin*classes.eq(2)
    return presence+ordinal+same, {'presence':presence,'restricted_ordinal':ordinal,'same_margin':same}


def base_causal_lm(lm):
    return lm.get_base_model() if hasattr(lm,'peft_config') else lm


class PerAspectObjective(nn.Module):
    """Decoder + original LM head; never materialize [batch, full sequence, vocab]."""
    def __init__(self,lm,label_ids):
        super().__init__()
        self.lm = lm
        self.register_buffer('label_ids',torch.tensor(label_ids,dtype=torch.long,
                             device=next(lm.parameters()).device),persistent=False)

    def forward(self,input_ids,attention_mask,evidence_labels,readout,classes,aux_weights):
        causal = base_causal_lm(self.lm)
        hidden = causal.model(input_ids=input_ids,attention_mask=attention_mask,
                              use_cache=False,return_dict=True).last_hidden_state
        h = hidden[torch.arange(hidden.size(0),device=hidden.device),readout]
        z = F.linear(h,causal.lm_head.weight.index_select(0,self.label_ids)).float()
        gold,parts = metric_aligned_loss(z,classes)
        target = evidence_labels[:,1:]
        owners,positions = target.ne(-100).nonzero(as_tuple=True)
        sums = hidden.new_zeros(hidden.size(0),dtype=torch.float32)
        counts = torch.bincount(owners,minlength=hidden.size(0)).clamp_min(1)
        # Checkpoint this head-only CE to avoid retaining vocab-sized softmax tensors.
        def evidence_ce(states, labels):
            return F.cross_entropy(causal.lm_head(states).float(),labels,reduction='none',label_smoothing=0.0)
        chunk = TRAIN['ce_chunk_tokens']
        for start in range(0,len(owners),chunk):
            own,pos = owners[start:start+chunk],positions[start:start+chunk]
            ce = checkpoint(evidence_ce,hidden[own,pos],target[own,pos],use_reentrant=False)
            sums = sums.index_add(0,own,ce)
        evidence = sums/counts
        weighted_evidence = EVIDENCE_LOSS_WEIGHT*aux_weights*evidence
        loss = gold+weighted_evidence
        # No FP16 hidden.sum()*0 path: gold always connects every sequence to LoRA.
        stats = {k:v.detach().sum() for k,v in parts.items()}
        stats.update(gold=gold.detach().sum(),evidence=evidence.detach().sum(),
                     evidence_contribution=weighted_evidence.detach().sum(),objective=loss.detach().sum())
        return loss.sum(),stats


def load_peraspect_model(revision,rank,train):
    kwargs = {'revision':revision,'torch_dtype':torch.float16,
              'device_map':{'':rank},'attn_implementation':'sdpa','low_cpu_mem_usage':True}
    if train:
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16)
    lm = AutoModelForCausalLM.from_pretrained(STUDENT_MODEL,**kwargs)
    lm.config.use_cache = not train
    if train:
        lm = prepare_model_for_kbit_training(lm,use_gradient_checkpointing=True,
                                             gradient_checkpointing_kwargs={'use_reentrant':False})
        lm = get_peft_model(lm,LoraConfig(r=TRAIN['lora_r'],lora_alpha=TRAIN['lora_alpha'],
            lora_dropout=TRAIN['lora_dropout'],target_modules=TRAIN['lora_targets'],
            bias='none',task_type='CAUSAL_LM'))
        for param in lm.parameters():
            if param.requires_grad:
                param.data = param.data.float()  # FP32 optimizer masters + native FP16 autocast.
    return lm


@torch.inference_mode()
def orientation_logits(lm,tok,row,label_ids):
    causal = base_causal_lm(lm)
    device = next(causal.parameters()).device
    prefixes,suffixes = zip(*(aspect_prompt(tok,row,a) for a in ASPECTS))
    if any(p!=prefixes[0] for p in prefixes):
        raise ValueError('Cannot share a nonidentical token prefix.')
    prefix = torch.tensor([prefixes[0]],device=device)
    n = prefix.size(1)
    prefill = causal.model(input_ids=prefix,attention_mask=torch.ones_like(prefix),
        cache_position=torch.arange(n,device=device),use_cache=True,return_dict=True)
    cache = prefill.past_key_values
    del prefill
    if not hasattr(cache,'crop'):
        raise RuntimeError('Pinned Transformers DynamicCache with crop() required.')
    weights = causal.lm_head.weight[torch.tensor(label_ids,device=device)]
    logits = []
    for suffix in suffixes:
        if cache.get_seq_length()!=n:
            raise RuntimeError('Cache contains tokens from a previous aspect.')
        ids = torch.tensor([suffix],device=device)
        size = ids.size(1)
        out = causal.model(input_ids=ids,attention_mask=torch.ones((1,n+size),dtype=torch.long,device=device),
            past_key_values=cache,cache_position=torch.arange(n,n+size,device=device),
            position_ids=torch.arange(n,n+size,device=device).unsqueeze(0),use_cache=True,return_dict=True)
        logits.append(F.linear(out.last_hidden_state[:,-1],weights).float().squeeze(0).cpu())
        cache = out.past_key_values
        cache.crop(n)  # Remove this suffix before scoring the next independent aspect.
        del out
    return torch.stack(logits)


def distributed_evaluate(lm,tok,rows,label_ids,output,tag):
    rank,world = torch.distributed.get_rank(),torch.distributed.get_world_size()
    lm.eval()
    records = []
    started = time.perf_counter()
    for index in range(rank,len(rows),world):
        row = rows[index]
        with torch.autocast('cuda',dtype=torch.float16):
            z12 = orientation_logits(lm,tok,row,label_ids)
            z21 = orientation_logits(lm,tok,swap_review_row(row),label_ids)
        z = 0.5*(z12+z21[:,[1,0,2,3]])
        labels = [CLASS_NAMES[i] for i in z.argmax(-1).tolist()]
        prediction = ' '.join(f'{a}={label}' for a,label in zip(ASPECTS,labels))
        records.append({'index':index,'id':row['id'],'reviewer':row['profileName'],
                        'sample_hash':row['sample_hash'],'gold':row['gold'],
                        'prediction':prediction,'logits':z.tolist(),
                        'logits_12':z12.tolist(),'logits_21':z21.tolist(),
                        'class_order':CLASS_NAMES, 'probabilities':z.softmax(-1).tolist(),
                        'r1_minus_r2_logit':(z[:,0]-z[:,1]).tolist(),
                        'original_only_prediction':' '.join(f'{a}={CLASS_NAMES[i]}' for a,i in zip(ASPECTS,z12.argmax(-1).tolist())),
                        'tta_slot_flips':int(z.argmax(-1).ne(z12.argmax(-1)).sum())})
        if len(records)%50==0:
            print(f'[{tag}] rank{rank}: {len(records)} pairs',flush=True)
    gathered = [None]*world
    torch.distributed.all_gather_object(gathered,records)
    result = None
    if rank==0:
        flat = sorted([x for group in gathered for x in group],key=lambda x:x['index'])
        if [x['index'] for x in flat] != list(range(len(rows))):
            raise RuntimeError('Evaluation coverage mismatch.')
        metrics = score_predictions(rows,[x['prediction'] for x in flat])
        result = {'tag':tag,'metrics':metrics,'seconds':time.perf_counter()-started,
                  'original_only_metrics':score_predictions(rows,[x['original_only_prediction'] for x in flat]),
                  'tta_slot_flips':sum(x['tta_slot_flips'] for x in flat),
                  'tta_pair_flips':sum(x['tta_slot_flips']>0 for x in flat),
                  'error_audit':compute_error_audit(rows,[x['prediction'] for x in flat],parse_labels,metrics),
                  'inference':'one_prefill_per_orientation_four_independent_suffixes_raw_logit_sym_tta'}
        write_jsonl(Path(output)/f'{tag}_predictions.jsonl',flat)
        write_json(Path(output)/f'{tag}_metrics.json',result)
        print(tag,'Macro-Class F1:',metrics['f1_macro_class'],flush=True)
    payload = [result]
    torch.distributed.broadcast_object_list(payload,src=0)
    return payload[0]


def reviewer_bootstrap(rows,predictions,baseline,seed):
    """Paired resampling of whole reviewers; recompute the nonlinear benchmark F1."""
    clusters = defaultdict(list)
    for i,row in enumerate(rows):
        clusters[row['profileName']].append(i)
    reviewers = sorted(clusters)
    if len(reviewers)!=42:
        raise ValueError(f'Expected 42 validation reviewers, found {len(reviewers)}.')
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(BOOTSTRAP_SAMPLES):
        indices = [i for reviewer in rng.choice(reviewers,len(reviewers),replace=True) for i in clusters[reviewer]]
        sample = [rows[i] for i in indices]
        candidate = score_predictions(sample,[predictions[i] for i in indices])['f1_macro_class']
        reference = score_predictions(sample,[baseline[i] for i in indices])['f1_macro_class']
        deltas.append(candidate-reference)
    return {'reviewers':len(reviewers),'B':BOOTSTRAP_SAMPLES,'seed':seed,
            'delta_f1':score_predictions(rows,predictions)['f1_macro_class']-score_predictions(rows,baseline)['f1_macro_class'],
            'percentile_95_ci':np.quantile(deltas,[0.025,0.975]).tolist(),
            'fraction_delta_gt_zero':float(np.mean(np.asarray(deltas)>0)),
            'selection_bias_corrected':False}


def exact_merge_adapters(lm,paths,weights):
    """Accumulate sum(w * alpha/r * B@A) in FP32 per layer, then add to W0_fp16."""
    if len(paths)!=len(weights) or not math.isclose(sum(weights),1.0):
        raise ValueError('Invalid exact soup weights.')
    adapters = []
    for path,weight in zip(paths,weights):
        config = json.loads((Path(path)/'adapter_config.json').read_text())
        if (config.get('use_dora') or config.get('use_rslora') or config.get('fan_in_fan_out')
                or config.get('modules_to_save') or config.get('bias','none')!='none'
                or config.get('rank_pattern') or config.get('alpha_pattern')):
            raise ValueError('This merge accepts only the requested plain bias-free linear LoRA.')
        state = load_safetensors(str(Path(path)/'adapter_model.safetensors'),device='cpu')
        adapters.append((config,state,float(weight)))
    keys = sorted(k for k in adapters[0][1] if k.endswith('.lora_A.weight'))
    expected = lm.config.num_hidden_layers*len(TRAIN['lora_targets'])
    if len(keys)!=expected or any(set(s)!=set(adapters[0][1]) for _,s,_ in adapters):
        raise ValueError('Adapter coverage differs from the seven-target Qwen3 contract.')
    for key in keys:
        base = key.removesuffix('.lora_A.weight')
        bkey = base+'.lora_B.weight'
        layer = lm.get_submodule(base.removeprefix('base_model.model.'))
        if layer.weight.dtype!=torch.float16:
            raise ValueError('Exact merged candidates require the original unquantized FP16 base.')
        with torch.no_grad():
            delta = torch.zeros_like(layer.weight,dtype=torch.float32)
            for config,state,weight in adapters:
                a,b = state[key],state[bkey]
                if config['r']!=a.shape[0]:
                    raise ValueError('LoRA rank metadata mismatch.')
                delta.addmm_(b.to(layer.weight.device,dtype=torch.float32),
                             a.to(layer.weight.device,dtype=torch.float32),
                             alpha=weight*float(config['lora_alpha'])/float(config['r']))
            # A single final cast/add avoids sequential rounding of the three deltas.
            layer.weight.copy_((layer.weight.float() + delta).to(dtype=torch.float16))
        del delta
    return len(keys)*len(adapters)


def memory_probe(model,encoded,tok,device):
    """No optimizer update; restore RNG so dropout probe cannot steer training."""
    state_cpu,state_cuda = torch.get_rng_state(),torch.cuda.get_rng_state(device)
    longest = sorted((e for direction in encoded for group in direction for e in group),
                     key=lambda e:len(e['input_ids']),reverse=True)[:TRAIN['batch_size']]
    batch = collate_aspects(longest,tok.pad_token_id,device)
    model.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    scaler = torch.amp.GradScaler('cuda')
    started = time.perf_counter()
    with torch.autocast('cuda',dtype=torch.float16):
        loss,_ = model(**batch)
    scaler.scale(loss/len(longest)).backward()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device)/1024**3
    free_bytes,total_bytes = torch.cuda.mem_get_info(device)
    driver_used = (total_bytes-free_bytes)/1024**3
    # Driver usage includes idle cached allocator blocks. Subtract the CURRENT
    # reservation to estimate non-allocator/device-other-process overhead, then
    # add that to live peak tensors (not peak cached reservations).
    overhead = max(0., driver_used - torch.cuda.memory_reserved(device)/1024**3)
    # AdamW exp_avg/exp_avg_sq, plus conservative temporary buffer allowance.
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    allowance = trainable*12/1024**3
    result = {'peak_allocated_gb':peak,'peak_reserved_gb':torch.cuda.max_memory_reserved(device)/1024**3,
              'driver_used_gb':driver_used,'optimizer_allowance_gb':allowance,
              'non_allocator_driver_overhead_gb':overhead,
              'estimated_training_peak_gb':peak+overhead+allowance,
              'seconds':time.perf_counter()-started,'lengths':[len(e['input_ids']) for e in longest]}
    model.zero_grad(set_to_none=True)
    torch.set_rng_state(state_cpu)
    torch.cuda.set_rng_state(state_cuda,device)
    del loss,batch,scaler
    torch.cuda.empty_cache()
    results = [None]*torch.distributed.get_world_size()
    torch.distributed.all_gather_object(results,result)
    return results


def collective_rank0(action):
    """Broadcast rank-0 I/O errors before any barrier to avoid divergent branches."""
    payload = [None]
    if torch.distributed.get_rank()==0:
        try:
            payload[0] = {'ok':True,'value':action()}
        except Exception as exc:
            payload[0] = {'ok':False,'error':f'{type(exc).__name__}: {exc}'}
    torch.distributed.broadcast_object_list(payload,src=0)
    if not payload[0]['ok']:
        raise RuntimeError(payload[0]['error'])
    return payload[0]['value']


def save_snapshot(core,tok,optimizer,scheduler,scaler,output,tag,metadata):
    path = Path(output)/'checkpoints'/tag
    def save():
        path.mkdir(parents=True,exist_ok=True)
        core.lm.save_pretrained(path,safe_serialization=True,save_embedding_layers=False)
        tok.save_pretrained(path)
        write_json(path/'checkpoint_metadata.json',metadata)
        torch.save({'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
                    'scaler':scaler.state_dict()},path/'training_state.pt')
        return str(path)
    result = collective_rank0(save)
    torch.distributed.barrier()
    return result


def train_peraspect(model,encoded,tok,label_ids,job,device):
    rank,world = torch.distributed.get_rank(),torch.distributed.get_world_size()
    core = model.module
    trainable = [p for p in core.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable,lr=TRAIN['learning_rate'],weight_decay=TRAIN['weight_decay'],foreach=False)
    windows_per_epoch = len(pair_windows(len(encoded[0]),world,1,TRAIN['gradient_accumulation'],SEED,0))
    total = windows_per_epoch*TRAIN['epochs']
    warmup = max(1,math.ceil(total*TRAIN['warmup_ratio']))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:
        step/warmup if step<warmup else max(0.0,(total-step)/max(1,total-warmup)))
    scaler = torch.amp.GradScaler('cuda')
    history,snapshots = [],{}
    global_step,skips = 0,0
    output = Path(job['output_dir'])
    started = time.perf_counter()
    for epoch in range(TRAIN['epochs']):
        windows = pair_windows(len(encoded[0]),world,1,TRAIN['gradient_accumulation'],SEED,epoch)
        # Exactly half the original pairs swap each epoch; one shared decision per pair.
        swap_ids = set(random.Random(SEED+10007*(epoch+1)).sample(range(len(encoded[0])),len(encoded[0])//2)) if SWAP_AUGMENTATION else set()
        exposure = torch.zeros(len(encoded[0]),device=device,dtype=torch.long)
        totals = Counter()
        model.train()
        torch.cuda.reset_peak_memory_stats(device)
        for w_index,window in enumerate(windows):
            real_pairs = sum(len(indices) for indices in window)
            optimizer.zero_grad(set_to_none=True)
            for micro_index,indices in enumerate(window):
                local = indices[rank:rank+1]
                real = bool(local)
                pair_index = local[0] if real else 0
                direction = int(pair_index in swap_ids)
                group = encoded[direction][pair_index]
                if real:
                    exposure[pair_index] += 1
                chunks = [group[s:s+TRAIN['batch_size']] for s in range(0,4,TRAIN['batch_size'])]
                for c_index,chunk in enumerate(chunks):
                    sync = micro_index==len(window)-1 and c_index==len(chunks)-1
                    batch = collate_aspects(chunk,tok.pad_token_id,device)
                    with (nullcontext() if sync else model.no_sync()):
                        with torch.autocast('cuda',dtype=torch.float16):
                            raw_loss,stats = model(**batch)
                            loss = raw_loss*(world/(real_pairs*4) if real else 0.0)
                        scaler.scale(loss).backward()
                    if real:
                        for key,value in stats.items():
                            totals[key] += float(value)
                    del batch,loss,raw_loss,stats
            scaler.unscale_(optimizer)
            # All ranks must either step or skip together when AMP encounters a bad gradient.
            finite = torch.stack([torch.isfinite(p.grad).all() for p in trainable if p.grad is not None]).all().to(torch.long)
            torch.distributed.all_reduce(finite,op=torch.distributed.ReduceOp.MIN)
            if finite.item():
                torch.nn.utils.clip_grad_norm_(trainable,TRAIN['max_grad_norm'])
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
            else:
                scaler.update(new_scale=max(1.0,scaler.get_scale()/2))
                skips += 1
            global_step += 1
            if global_step%TRAIN['logging_steps']==0 or global_step==1:
                elapsed = time.perf_counter()-started
                projection = elapsed/global_step*total/3600
                if rank==0:
                    print(f'epoch {epoch+1} window {w_index+1}/{len(windows)} step {global_step}/{total} '
                          f'projected train {projection:.2f}h (target {TARGET_TRAIN_HOURS}h), skips={skips}',flush=True)
            # With 415 updates, e1.5 lies between steps; take first boundary >= halfway.
            mid = epoch==1 and w_index+1==math.ceil(len(windows)/2)
            end = w_index+1==len(windows)
            if mid or end:
                tag = 'epoch_1_5' if mid else f'epoch_{epoch+1}_0'
                nominal = 1.5 if mid else float(epoch+1)
                if nominal in SNAPSHOT_EPOCHS:
                    metadata = {'training_key':job['config']['training_key'],'tag':tag,
                        'epoch':nominal,'actual_epoch':epoch+(w_index+1)/len(windows),
                        'global_step':global_step,'optimizer_steps':global_step-skips,'amp_skipped_updates':skips,
                        'model_revision':job['model_revision'],'label_codes':CODE_TO_LABEL,
                        'quantization':'NF4-double','precision':'FP16-autocast-FP32-LoRA-GradScaler'}
                    snapshots[tag] = save_snapshot(core,tok,optimizer,scheduler,scaler,output,tag,metadata)
        torch.distributed.all_reduce(exposure)
        if not bool(exposure.eq(1).all()):
            raise RuntimeError('Each Gold pair must occur exactly once per epoch across ranks.')
        keys = sorted(totals)
        values = torch.tensor([totals[k] for k in keys],device=device,dtype=torch.float64)
        torch.distributed.all_reduce(values)
        rank_memory = [None]*world
        allocated = torch.cuda.max_memory_allocated(device)/1024**3
        free_bytes,total_bytes = torch.cuda.mem_get_info(device)
        driver_used = (total_bytes-free_bytes)/1024**3
        torch.distributed.all_gather_object(rank_memory,{
            'rank':rank,'peak_allocated_gb':allocated,
            'peak_reserved_gb':torch.cuda.max_memory_reserved(device)/1024**3,
            'driver_used_gb':driver_used})
        epoch_log = {'epoch':epoch+1,'global_step':global_step,'amp_skipped_updates':skips,
                     'gold_pairs':len(encoded[0]),'gold_sequences':len(encoded[0])*4,
                     'swapped_pairs':len(swap_ids),'loss':{k:float(v)/(len(encoded[0])*4) for k,v in zip(keys,values)},
                     'seconds_total':time.perf_counter()-started,
                     'rank_memory':rank_memory}
        history.append(epoch_log)
        collective_rank0(lambda:write_json(output/'history.json',{'training':history,'validation':[]}))
    # Drop gradients and optimizer references before loading any FP16 candidate.
    optimizer.zero_grad(set_to_none=True)
    del optimizer,scheduler,scaler,trainable
    return snapshots,history


def run_peraspect_worker(api,job):
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.distributed.init_process_group('nccl',timeout=timedelta(minutes=90))
    device = torch.device('cuda',rank)
    output = Path(job['output_dir'])
    key = job['config']['training_key']
    def inspect_and_claim():
        # Only rank 0 reads these markers. Check first, then write provenance.
        manifest_path = output/'manifest.json'
        prior = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
        if prior and prior['config']['training_key']!=key:
            raise ValueError('OUTPUT_DIR belongs to different inputs/code/settings; choose a new directory.')
        completed_path,started_path = output/'completed.json',output/'training_started.json'
        completed = json.loads(completed_path.read_text()) if completed_path.exists() else None
        started = json.loads(started_path.read_text()) if started_path.exists() else None
        for marker in (completed,started):
            if marker and marker['training_key']!=key:
                raise ValueError('Training marker key mismatch; refusing overwrite.')
        if completed:
            return {'completed':completed,'revision':prior['model_revision']}
        if started and not MEMORY_SMOKE_ONLY:
            raise ValueError('Interrupted training directory is protected; use a new OUTPUT_DIR. Saved adapters remain available.')
        from huggingface_hub import HfApi
        revision = prior['model_revision'] if prior else MODEL_REVISION if re.fullmatch(r'[0-9a-f]{40}',MODEL_REVISION) else HfApi().model_info(STUDENT_MODEL,revision=MODEL_REVISION).sha
        output.mkdir(parents=True,exist_ok=True)
        info = {'config':job['config'],'model_revision':revision,'teacher_path':job['teacher_path'],
                'reproducibility':REPRODUCIBILITY,'selection':job['selection']}
        write_json(manifest_path,info)
        write_json(output/'training_started.json',{'training_key':key,'model_revision':revision})
        write_json(output/'gold_k5_audit.json',{'graph':job['k5_audit'],'gating':job['gating_audit'],'legacy_gated':job['legacy_gated']})
        write_json(output/'teacher_priority_selection.json',job['selection'])
        write_jsonl(output/'source_spans.jsonl',job['sidecars'].values())
        return {'completed':None,'revision':revision}
    status = collective_rank0(inspect_and_claim)
    job['model_revision'] = status['revision']
    torch.distributed.barrier()
    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL,revision=job['model_revision'],use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = 'right'
    label_ids = atomic_label_ids(tok)
    if status['completed']:
        completed = status['completed']
        need_test = collective_rank0(lambda:bool(RUN_TEST and not (output/'test_metrics.json').exists()))
        if need_test:
            # A completed training can acquire its benchmark test once, without retraining.
            candidate = completed['winner']
            lm = load_peraspect_model(job['model_revision'],rank,False)
            exact_merge_adapters(lm,candidate['paths'],candidate['weights'])
            distributed_evaluate(lm,tok,prepared['test'],label_ids,output,'test')
            del lm
        return
    encoded,label_ids,lengths = preencode_peraspect(tok,job)
    collective_rank0(lambda:write_json(output/'token_preflight.json',{'lengths':lengths,'label_token_ids':dict(zip(LABEL_CODES,label_ids)),
        'vocab_size':tok.vocab_size,'tokenizer_length':len(tok),'tokens_added':0}))
    configure_reproducibility(SEED)
    lm = load_peraspect_model(job['model_revision'],rank,True)
    core = PerAspectObjective(lm,label_ids)
    del lm
    probe = memory_probe(core,encoded,tok,device)
    collective_rank0(lambda:write_json(output/'memory_probe.json',{'ranks':probe,'budget_gb':VRAM_BUDGET_GB}))
    if any(r['estimated_training_peak_gb']>VRAM_BUDGET_GB for r in probe):
        raise RuntimeError(f'VRAM probe exceeds {VRAM_BUDGET_GB} GB: {probe}. Reduce TRAIN batch_size to 1 in a fresh OUTPUT_DIR.')
    if MEMORY_SMOKE_ONLY:
        collective_rank0(lambda:write_json(output/'memory_smoke_completed.json',{'training_key':key,'ranks':probe}))
        return
    model = torch.nn.parallel.DistributedDataParallel(core,device_ids=[rank],output_device=rank,
        broadcast_buffers=False,find_unused_parameters=False)
    snapshots,training_history = train_peraspect(model,encoded,tok,label_ids,job,device)
    del model,core,encoded
    gc.collect()
    torch.cuda.empty_cache()
    torch.distributed.barrier()
    candidates = [{'tag':tag,'paths':[path],'weights':[1.0]} for tag,path in snapshots.items()]
    expected = ['epoch_1_0','epoch_1_5','epoch_2_0']
    if set(snapshots)!=set(expected):
        raise RuntimeError('Missing exact-soup checkpoints.')
    candidates.append({'tag':'soup_fp16','paths':[snapshots[tag] for tag in expected],'weights':[1/3]*3})
    validation = []
    for candidate in candidates:
        lm = load_peraspect_model(job['model_revision'],rank,False)
        count = exact_merge_adapters(lm,candidate['paths'],candidate['weights'])
        result = distributed_evaluate(lm,tok,prepared['val'],label_ids,output,'val_'+candidate['tag'])
        validation.append({**candidate,'metrics':result['metrics'],'seconds':result['seconds'],'merged_linear_updates':count})
        del lm
        gc.collect()
        torch.cuda.empty_cache()
    winner = max(validation,key=lambda x:x['metrics']['f1_macro_class'])
    def save_selection():
        baseline = [json.loads(line)['prediction'] for line in (output/'val_epoch_2_0_predictions.jsonl').read_text().splitlines()]
        bootstraps = {}
        for candidate in validation:
            predictions = [json.loads(line)['prediction'] for line in (output/f'val_{candidate["tag"]}_predictions.jsonl').read_text().splitlines()]
            bootstraps[candidate['tag']] = reviewer_bootstrap(prepared['val'],predictions,baseline,SEED)
        write_json(output/'reviewer_paired_bootstrap.json',{'reference':'epoch_2_0','candidates':bootstraps})
        print('Reviewer-clustered paired bootstrap:',json.dumps(bootstraps),flush=True)
        write_json(output/'validation_selection.json',{'winner':winner,'candidates':validation,
            'criterion':'validation_f1_macro_class','test_used_for_selection':False})
        write_json(output/'history.json',{'training':training_history,'validation':validation})
        tok.save_pretrained(output/'tokenizer')
    collective_rank0(save_selection)
    lm = load_peraspect_model(job['model_revision'],rank,False)
    exact_merge_adapters(lm,winner['paths'],winner['weights'])
    def save_winner():
        merged_path = output/'merged_fp16_best'
        lm.save_pretrained(merged_path,safe_serialization=True,max_shard_size='2GB')
        tok.save_pretrained(merged_path)
        write_json(merged_path/'peraspect_recipe.json',{'label_codes':CODE_TO_LABEL,
            'label_token_ids':dict(zip(LABEL_CODES,label_ids)),'winner':winner,
            'model_revision':job['model_revision'],'training_key':key})
        write_json(output/'completed.json',{'training_key':key,'model_revision':job['model_revision'],
            'winner':winner,'candidates':validation,'training_history':training_history,
            'merged_fp16_best':str(merged_path),
            'inference_recipe':'load saved FP16 model/tokenizer; independent cached aspect suffixes; raw-logit sym-TTA'})
    collective_rank0(save_winner)
    if RUN_TEST:
        distributed_evaluate(lm,tok,prepared['test'],label_ids,output,'test')
    del lm


def launch_peraspect(api):
    roles = ('settings','prompts','setup','data','metrics','teacher_importer','source_spans','fixed_pair_helpers','peraspect')
    if not all(role in api['WORKER_CELLS'] for role in roles):
        raise ValueError('Run All from Settings to capture the standalone worker.')
    if (STUDENT_MODEL!='Qwen/Qwen3-1.7B' or not QUANT_4BIT or NUM_GPUS!=2
            or TRAIN['epochs']!=2 or TRAIN['pairs_per_gpu']!=1
            or TRAIN['batch_size'] not in (1,2) or TRAIN['gradient_accumulation']!=4
            or LABEL_SMOOTHING!=0.0 or not TRAIN['gradient_checkpointing']):
        raise ValueError('V3.10 requires the declared Qwen/NF4/2GPU/2epoch/8pair-update contract.')
    job = prepare_peraspect(api)
    if PREPARE_ONLY:
        # Token preflight uses the tokenizer only; no Qwen weights or CUDA job.
        from huggingface_hub import HfApi
        revision = MODEL_REVISION if re.fullmatch(r'[0-9a-f]{40}',MODEL_REVISION) else HfApi().model_info(STUDENT_MODEL,revision=MODEL_REVISION).sha
        tok = AutoTokenizer.from_pretrained(STUDENT_MODEL,revision=revision,use_fast=True)
        _,ids,lengths = preencode_peraspect(tok,job)
        print('PREPARE_ONLY:',json.dumps({'model_revision':revision,'label_ids':ids,'lengths':lengths}),flush=True)
        return {'training_key':job['config']['training_key'],'lengths':lengths}
    if torch.cuda.device_count()<NUM_GPUS:
        raise RuntimeError('Enable Kaggle GPU T4 x2.')
    output = Path(job['output_dir'])
    output.mkdir(parents=True,exist_ok=True)
    # Unique launch files never overwrite a previous run's worker/job provenance.
    import tempfile
    launch_dir = Path(tempfile.mkdtemp(prefix='launch_',dir=output))
    worker = launch_dir/'worker.py'
    job_path = launch_dir/'job.json'
    source = '\n\n'.join(api['WORKER_CELLS'][role] for role in roles)
    source += "\nif __name__ == '__main__':\n    try:\n        run_peraspect_worker(globals(),json.loads(Path(sys.argv[1]).read_text()))\n    finally:\n        if torch.distributed.is_initialized():\n            torch.distributed.destroy_process_group()\n"
    compile(source,str(worker),'exec')
    worker.write_text(source)
    write_json(job_path,job)
    env = os.environ.copy()
    for key in ('LOCAL_RANK','RANK','WORLD_SIZE','MASTER_ADDR','MASTER_PORT'):
        env.pop(key,None)
    env.update(CUDA_VISIBLE_DEVICES='0,1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1')
    command = [sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=2',str(worker),str(job_path)]
    print('Launching:',' '.join(command),flush=True)
    with (launch_dir/'train.log').open('a') as log:
        process = subprocess.Popen(command,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in process.stdout:
            print(line,end='',flush=True)
            log.write(line)
            log.flush()
        code = process.wait()
    if code:
        raise RuntimeError(f'Worker failed (exit {code}); see {launch_dir}/train.log')
    return {'training_key':job['config']['training_key'],'output_dir':str(output),'launch_dir':str(launch_dir)}
