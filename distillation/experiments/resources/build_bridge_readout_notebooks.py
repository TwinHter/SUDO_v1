"""Build ONLY V6.4 and V3.11; preserve both parent notebooks and their settings.

Generation compiles emitted cells/worker text but never imports model runtimes,
runs setup, executes tests, or loads model weights.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path
import pprint
import re

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent / 'training'
GATED = ('/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated/'
         'teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl')


def strip_capture(s):
    return re.sub(r"\nremember_worker_cell\(['\"][^'\"]+['\"]\)\s*$", '', s).rstrip() + '\n'


def sources_from(path):
    nb = json.loads(path.read_text())
    result = {}
    for cell in nb['cells']:
        if cell['cell_type'] != 'code':
            continue
        s = ''.join(cell['source'])
        match = re.search(r"remember_worker_cell\(['\"]([^'\"]+)['\"]\)\s*$", s)
        if match:
            result[match[1]] = strip_capture(s)
    return nb, result


def assignment(s, name):
    n = next(n for n in ast.parse(s).body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
    return ast.literal_eval(n.value)


def replace_assignments(s, values):
    lines = s.splitlines(keepends=True)
    found = set()
    for n in reversed(ast.parse(s).body):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            name = n.targets[0].id
            if name in values:
                lines[n.lineno - 1:n.end_lineno] = [name + ' = ' + pprint.pformat(values[name], width=105, sort_dicts=False) + '\n']
                found.add(name)
    if found != set(values):
        raise ValueError(f'Cannot locate settings: {set(values) - found}')
    return ''.join(lines)


def replace_once(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f'Expected exactly one generation anchor: {old[:90]!r}; got {s.count(old)}')
    return s.replace(old, new, 1)


def function_source(s, name):
    n = next(n for n in ast.parse(s).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
    start = min([n.lineno] + [d.lineno for d in n.decorator_list])
    return ''.join(s.splitlines(keepends=True)[start - 1:n.end_lineno])


def edit_function(s, name, edit):
    old = function_source(s, name)
    return replace_once(s, old, edit(old))


def span_source():
    s = (HERE / 'evidence_source_spans.py').read_text()
    n = next(n for n in ast.parse(s).body if isinstance(n, ast.If) and ast.unparse(n.test).startswith('__name__'))
    lines = s.splitlines(keepends=True)
    del lines[n.lineno - 1:n.end_lineno]
    return ''.join(lines)


def assemble(parent, parent_path, sources, version, output_name, intro, driver):
    hashes = {k: hashlib.sha256(strip_capture(s).encode()).hexdigest() for k, s in sources.items()}
    nb = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': copy.deepcopy(parent['metadata']), 'cells': []}
    nb['metadata'].update(sudo_notebook_version=version, sudo_experiment={
        'version': version, 'parent': parent_path.name,
        'parent_sha256': hashlib.sha256(parent_path.read_bytes()).hexdigest(),
        'shared_source_hashes': hashes, 'teacher': 'GPT0611 historical k5gated, immutable',
        'gold_pairs_per_epoch': 3320, 'teacher_selected_pairs': 1660,
        'new_model_output_labels': [], 'full_training_verified': False})
    nb['cells'].append({'cell_type': 'markdown', 'metadata': {}, 'id': 'intro',
                        'source': intro.splitlines(keepends=True)})
    for role, s in sources.items():
        text = strip_capture(s) + f"\nremember_worker_cell('{role}')\n"
        compile(text, f'V{version}:{role}', 'exec')
        nb['cells'].append({'cell_type': 'markdown', 'metadata': {}, 'id': role + '-title',
                            'source': ['## ' + role.replace('_', ' ') + '\n']})
        nb['cells'].append({'cell_type': 'code', 'metadata': {'sudo_role': role}, 'id': role,
                            'execution_count': None, 'outputs': [], 'source': text.splitlines(keepends=True)})
    compile(driver, f'V{version}:driver', 'exec')
    compile('\n\n'.join(strip_capture(s) for s in sources.values()) + '\n' + driver, f'V{version}:worker', 'exec')
    nb['cells'].append({'cell_type': 'code', 'metadata': {'sudo_role': 'driver'}, 'id': 'driver',
                        'execution_count': None, 'outputs': [], 'source': [driver]})
    out = TRAINING / output_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    print(out)


def patch_v64_runtime(runtime):
    """Fix only the emitted V6.4 runtime; do not alter historical baselines."""
    runtime = edit_function(runtime, 'prepare_localization_run', lambda s: replace_once(s,
        "    version = str(api['STUDENT_VERSION'])",
        "    v64_validate_config(api)\n    version = str(api['STUDENT_VERSION'])"))
    for filename, value in (('encoded_pairs.json', 'encoded'),
                            ('encoded_pairs_swp.json', 'encoded_swp'), ('job.json', 'job')):
        runtime = replace_once(runtime, f"api['write_json'](output / '{filename}', {value})",
                               f"v64_write_transport(output / '{filename}', {value})")
    def patch_smoke(s):
        s = replace_once(s, "split_tasks=(cfg.get('version') in ('3.5', '5.1')),",
            "split_tasks=(cfg.get('version') in ('3.5', '5.1', '6.4')),\n"
            "                bridge_scale=float(cfg['bridge']['task_scale']),\n"
            "                label_smoothing=float(cfg.get('label_smoothing', 0.0)),")
        s = replace_once(s, "    report = {'status': 'running'",
            "    if item.get('bridge') is not None:\n"
            "        lengths.append(len(item['bridge']['input_ids']))\n"
            "    report = {'status': 'running'")
        s = s.replace("'padded_tokens_per_pair': len(lengths) * max(lengths)",
                      "'split_task_peak_sequence_tokens': max(lengths), 'total_task_tokens_per_pair': sum(lengths)")
        return s
    runtime = edit_function(runtime, 'run_memory_smoke', patch_smoke)
    runtime = edit_function(runtime, 'train_localization_epoch', lambda s: replace_once(s,
        "        norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],\n"
        "                                              1., error_if_nonfinite=not scaler.is_enabled())\n"
        "        old_scale = scaler.get_scale()\n"
        "        scaler.step(optimizer)\n"
        "        scaler.update()\n"
        "        overflow = scaler.get_scale() < old_scale",
        "        norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],\n"
        "                                              1., error_if_nonfinite=False)\n"
        "        nonfinite = (~torch.isfinite(norm)).to(device=device, dtype=torch.int32)\n"
        "        if distributed:\n"
        "            torch.distributed.all_reduce(nonfinite, op=torch.distributed.ReduceOp.MAX)\n"
        "        overflow = bool(nonfinite.item())\n"
        "        if overflow:\n"
        "            if not scaler.is_enabled():\n"
        "                raise FloatingPointError('Nonfinite gradients detected on at least one rank.')\n"
        "            scaler.update(new_scale=scaler.get_scale() * .5)\n"
        "        else:\n"
        "            scaler.step(optimizer)\n"
        "            scaler.update()"))
    def patch_worker(s):
        s = replace_once(s, 'run_memory_smoke(api, job, model, encoded, optimizer,',
            'run_memory_smoke(api, job, model, encoded + (encoded_swp or []), optimizer,')
        s = replace_once(s, '    soup_snapshots = []',
            "    soup_snapshots, soup_snapshot_tags = [], []\n"
            "    expected_soup_tags = [f'e{total_epochs - 1}.0', f'e{total_epochs - 1}.5', f'e{total_epochs}.0']\n"
            "    # An epoch-boundary resume at e(N-1) already loaded those exact weights.\n"
            "    if lora_soup_enabled and total_epochs >= 3 and start_epoch == total_epochs - 1:\n"
            "        soup_snapshots.append(snapshot_localization_weights(model))\n"
            "        soup_snapshot_tags.append(expected_soup_tags[0])")
        s = replace_once(s, '            soup_snapshots.append(snapshot_localization_weights(core_m))',
            "            soup_snapshots.append(snapshot_localization_weights(core_m))\n"
            "            soup_snapshot_tags.append(f'e{total_epochs - 1}.5')")
        s = replace_once(s, '            soup_snapshots.append(snapshot_localization_weights(model))',
            "            soup_snapshots.append(snapshot_localization_weights(model))\n"
            "            soup_snapshot_tags.append(f'e{epoch + 1}.0')")
        s = replace_once(s, '    if lora_soup_enabled and len(soup_snapshots) >= 2:',
            "    if lora_soup_enabled and soup_snapshot_tags != expected_soup_tags:\n"
            "        if rank == 0:\n"
            "            print('SOUP SKIPPED: missing exact snapshot set after resume:', soup_snapshot_tags, flush=True)\n"
            "    if lora_soup_enabled and soup_snapshot_tags == expected_soup_tags:")
        s = replace_once(s,
            "'soup_checkpoints': [f'e{total_epochs - 1}.0', f'e{total_epochs - 1}.5', f'e{total_epochs}.0'][:len(soup_snapshots)],",
            "'soup_checkpoints': list(soup_snapshot_tags),")
        s = replace_once(s, "            'soup_validation': soup_validation,",
            "            'soup_validation': soup_validation, 'soup_snapshot_tags': list(soup_snapshot_tags),\n"
            "            'soup_status': ('evaluated' if soup_validation is not None else\n"
            "                            'disabled' if not lora_soup_enabled else 'skipped_missing_snapshots'),")
        return s
    return edit_function(runtime, 'run_localization_worker', patch_worker)


def build_v64():
    path = TRAINING / 'student_v6/SUDO_Student_Rationale_V6_2_Bridge_SwapSoup.ipynb'
    nb, sources = sources_from(path)
    train = assignment(sources['settings'], 'TRAIN')
    train.update(epochs={'rationale': 4}, learning_rate=1.5e-4, warmup_ratio=.03,
                 lora_r=16, lora_alpha=32, lora_dropout=.05, weight_decay=.01,
                 batch_size=1, gradient_accumulation=4, max_input_tokens=2304, max_train_tokens=2816)
    sources['settings'] = replace_assignments(sources['settings'], {
        'STUDENT_VERSION': '6.4', 'OUTPUT_DIR': '/kaggle/working/v64_gpt0611_b1024_s01_d25',
        'TEACHER_FULL_PATH': GATED, 'TRAIN': train, 'EVIDENCE_LOSS_WEIGHT': 1.0,
        'MODEL_REVISION': '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e',
        'BRIDGE': {'pairs': 1024, 'task_scale': .1, 'seed': 42, 'chunk_dropout': .25, 'rotate_ids': False},
        'LOCALIZATION': {'projection_dim': 128, 'lambda_loc': 0.0, 'rho': .1},
        'LABEL_SMOOTHING': .05, 'SWAP_AUGMENTATION': True, 'LORA_SOUP': True,
        'PREPARE_ONLY': False, 'MEMORY_SMOKE_ONLY': False, 'RUN_TEST': True})
    # Strip stale copied prose; preserve every effective executable assignment.
    sources['settings'] = '\n'.join(line for line in sources['settings'].splitlines()
        if not line.startswith('#')) + '\n'
    sources['setup'] = replace_once(sources['setup'],
        "assert torch.cuda.is_available(),'Bật GPU trong Kaggle trước.'",
        "assert PREPARE_ONLY or torch.cuda.is_available(),'Bật GPU trong Kaggle trước.'")
    sources['source_spans'] = span_source()
    runtime = (HERE / 'rationale_localization.py').read_text()
    runtime = runtime.replace("'6.2'", "'6.4'")
    runtime = replace_once(runtime,
        "seed=int(bridge_cfg.get('seed', api['SEED'])),\n    ))", 
        "seed=int(bridge_cfg.get('seed', api['SEED'])), api=api, supervision=active_supervision, sidecars=active_by_id,\n    ))")
    runtime = replace_once(runtime,
        "'bridge': bridge_example(row, active_supervision[row['id']]['supervision'], api)\n                    if version == '6.4' and row['id'] in bridge_ids else None",
        "'bridge': None, 'bridge_views': v64_epoch_examples(row, api)\n                    if version == '6.4' and row['id'] in bridge_ids else []")
    runtime = replace_once(runtime,
        "'bridge': (bridge_example(row_swp, sup_swp['supervision'], api)\n                           if version == '6.4' and pid in bridge_ids and sup_swp is not None else None)",
        "'bridge': None, 'bridge_views': (v64_epoch_examples(row_swp, api, swapped=True)\n                           if version == '6.4' and pid in bridge_ids and sup_swp is not None else [])")
    runtime = replace_once(runtime, '            sync = micro_index == len(window) - 1',
        '            micro_items = [v64_select_epoch_view(item, epoch) for item in micro_items]\n'
        '            sync = micro_index == len(window) - 1')
    # Include the full policy/schedule BEFORE hashing/checking any cached run.
    runtime = replace_once(runtime, "    cfg['training_key'] = content_hash(cfg)",
        "    cfg['bridge'] = v64_configuration(api)\n"
        "    cfg['soup_policy'] = 'inherited_V6.2_LoRA_factor_average_not_exact_merged_soup'\n"
        "    cfg['localization_target_storage'] = 'omitted_when_disabled_microbatch_zero_only'\n"
        "    cfg['transport_format'] = 'compact_json_v2'\n"
        "    budget['task_sequences_per_epoch'] = n + token_coverage['evidence_generation_sequences'] + int(bridge_cfg['pairs'])\n"
        "    cfg['training_key'] = content_hash(cfg)")
    runtime = replace_once(runtime, "    api['write_json'](output / 'preflight.json', preflight_payload)",
        "    v64_write_audit(api, output, encoded, encoded_swp)\n"
        "    api['write_json'](output / 'preflight.json', preflight_payload)")
    runtime = replace_once(runtime, "        on_log({'event': 'train_epoch', **record})",
        "        record['bridge_policy'] = cfg['bridge']['policy']\n"
        "        record['bridge_ids_hash'] = content_hash(cfg['bridge']['ids_by_epoch'][epoch])\n"
        "        on_log({'event': 'train_epoch', **record})")
    runtime = patch_v64_runtime(runtime)
    sources['localization'] = runtime + '\n' + (HERE / 'student_bridge_dropout.py').read_text()
    intro = '''# SUDO V6.4 — Rationale + Bridge Evidence Dropout

Attach **nhphuoc/data-training** and **nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated**.
Enable Internet and **GPU T4 ×2**, then Run All. No helper/manifest/checkpoint upload is needed.

- Keeps the best V6.2 backbone preset: 4 epochs, LR1.5e-4, LoRA16/32/.05,
  fixed 3,320 Gold pairs and 1,660 evidence-generation pairs/epoch.
- Edit BRIDGE and OUTPUT_DIR directly in Settings. Default: N=1,024, task_scale=.1.
  The two manual run cells are in training/V6_4_V3_11_RUN_SETTINGS.md;
  they keep the same eligible IDs/dropout views and vary only task scale (.1/.2).
  N×scale is not a measured gradient share.
- Eligible Bridge pair: at least one Gold-active aspect with grounded evidence on both sides;
  no requirement that all four aspects are complete. Other grounded sides remain usable.
- Missing/unreliable evidence is omitted from Bridge context, never serialized as a new label
  or as proof of MISSING. Whole chunks drop with probability .25, keyed by seed/pair/epoch.
  Both swap directions share the same physical chunk decisions. Empty context uses the exact label-only prompt.
- `BRIDGE['chunk_dropout']=0` is the matched no-dropout setting. `rotate_ids=False` keeps the
  same eligible seeded N IDs every epoch; optional rotation changes coverage, not steps.
- No Teacher evidence at Val/Test. Original label format/parser/MISSING semantics are unchanged.
- Historical gated quotes are not restored. All selection/masking is in memory; Teacher files stay immutable.
- Budget: 415 updates/epoch, 1,660 attempted over 4 epochs; 6,004 sequences/epoch for N=1,024.
  Count/scale are configurable; preflight rejects quotas exceeding the eligible frozen pool.
- Retains V6.2's optional LoRA-factor-average soup (not an exact merged-weight soup);
  epoch checkpoints and that candidate are validation-selected. This differs from V3.11 exact FP16 soup.
- Epoch-boundary resume before the final epoch recaptures its starting snapshot; soup uses
  explicit actual tags and is skipped with an audit reason if required snapshots are unavailable.
- Disabled localization targets are not stored; encoded transport is compact JSON.
  PREPARE_ONLY permits CPU preparation. The optional memory probe includes Bridge and split tasks;
  it is off by default. Nonfinite optimizer skips are synchronized across both ranks.
- Training/runtime/VRAM have not been exercised by this builder. Partial optimizer resume requires a full saved epoch checkpoint.
'''
    assemble(nb, path, sources, '6.4', 'student_v6/SUDO_Student_Rationale_V6_4_BridgeDropout.ipynb',
             intro, 'LOCALIZATION_JOB = launch_localization(globals())\n')


def build_v311():
    path = TRAINING / 'student_v3/SUDO_Student_LabelFirst_V3_9_Clean_AntiDilution.ipynb'
    nb, sources = sources_from(path)
    train = assignment(sources['settings'], 'TRAIN')
    train.update(epochs={'rationale': 3}, learning_rate=2e-4, warmup_ratio=.03,
                 lora_r=16, lora_alpha=32, lora_dropout=.05, weight_decay=.01,
                 batch_size=1, gradient_accumulation=4, max_input_tokens=2048, max_train_tokens=2560)
    sources['settings'] = replace_assignments(sources['settings'], {
        'STUDENT_VERSION': '3.11', 'OUTPUT_DIR': '/kaggle/working/v311_gpt0611_g000_loc01',
        'TEACHER_FULL_PATH': GATED, 'TRAIN': train, 'EVIDENCE_LOSS_WEIGHT': .5,
        'LABEL_DECISION_WEIGHT': 3.0, 'FORMAT_TOKEN_WEIGHT': .25,
        'DECISION_LOSS': {'presence_pos_weight': .90,
            'active_targets': [[.94, .01, .05], [.01, .94, .05], [.03, .03, .94]],
            'same_margin_weight': .15, 'same_tau': 1.0},
        'LOCALIZATION': {'lambda_loc': .1, 'rho': .1, 'mass_weight': .25},
        'EVAL': {**assignment(sources['settings'], 'EVAL'), 'readout_ablation': True},
        'LABEL_SMOOTHING': 0.0, 'PREPARE_ONLY': False, 'RUN_TEST': True})
    sources['settings'] += ("\nGUIDED_READOUT = {'enabled': True, 'projection_dim': 128, 'gate_init': 0.0}\n")
    sources['source_spans'] = span_source()
    shared = (HERE / 'rationale_localization.py').read_text()
    runtime = '\n\n'.join(function_source(shared, name) for name in ('pair_windows', 'compute_error_audit'))
    runtime += '\n' + (HERE / 'student_label_first_clean.py').read_text()
    runtime = runtime.replace("CLEAN_REVISION = 'v3_9_metric_decisions_v1'", "CLEAN_REVISION = 'v3_11_guided_readout_v1'")
    runtime = edit_function(runtime, 'clean_prepare', lambda s: s.replace("!= '3.9'", "!= '3.11'")
        .replace("api['LOCALIZATION']['lambda_loc'] != 0.0", "api['LOCALIZATION']['lambda_loc'] < 0.0")
        .replace("'version': '3.9'", "'version': '3.11'")
        .replace("'lambda_loc': 0.0", "'lambda_loc': api['LOCALIZATION']['lambda_loc']")
        .replace("Use raw GPT0611 for the clean experiment.", "Historical gated input is intentional for this experiment.")
        .replace("    train_key_cfg = copy.deepcopy(cfg)",
                 "    cfg['localization'] = copy.deepcopy(api['LOCALIZATION'])\n"
                 "    cfg['guided_readout'] = copy.deepcopy(api['GUIDED_READOUT'])\n"
                 "    cfg['readout_schema'] = READOUT_SCHEMA\n"
                 "    cfg['localization_target_storage'] = 'positive_index_lists_v1'\n"
                 "    cfg['optimizer_grouping'] = 'same_lr_decay_matrix_weights_no_decay_scalar_bias_norm'\n"
                 "    train_key_cfg = copy.deepcopy(cfg)"))
    def patch_decode(s):
        s = replace_once(s, '    caches, lengths = [None, None], [0, 0]',
            "    states = [guided_inference_state(api, tok, r, p) for r, p in\n"
            "              zip((row, clean_swap(row)[0]), prefixes)]\n"
            '    caches, lengths = [None, None], [0, 0]')
        s = s.replace('out = lm(input_ids=ids, attention_mask=mask,',
                      'out = guided_step(lm, states[branch], ai, codes, input_ids=ids, attention_mask=mask,')
        s = s.replace("out = lm(input_ids=ids, attention_mask=torch.ones", "out = guided_step(lm, states[0], ai, codes, input_ids=ids, attention_mask=torch.ones")
        s = s.replace('.index_select(0, codes).float()', '.float()')
        s = replace_once(s, "'tta_flip': winner != plain_winner}",
            "'tta_flip': winner != plain_winner,\n"
            "                      'raw_readout_gate': float(lm._guided_readout.gates[ai].tanh()),\n"
            "                      'readout_gate': guided_effective_gate(lm, ai),\n"
            "                      'null_mass_12': states[0]['nulls'][:, ai].cpu().tolist(),\n"
            "                      'teacher_used_for_readout': False}")
        return s
    runtime = edit_function(runtime, 'clean_decode_pair', patch_decode)
    def patch_train(s):
        s = replace_once(s, "bnb.optim.PagedAdamW8bit(params, lr=cfg['train']['learning_rate'],",
            "bnb.optim.PagedAdamW8bit(guided_optimizer_groups(model, cfg['train']['weight_decay']),\n"
            "                                  lr=cfg['train']['learning_rate'],")
        s = replace_once(s, '        sums = torch.zeros(6, dtype=torch.float64, device=device)',
            '        sums = torch.zeros(6, dtype=torch.float64, device=device)\n'
            '        guided_sums = torch.zeros(7, dtype=torch.float64, device=device)')
        s = replace_once(s, '                    sums[5] += int(swapped_choice)',
            '                    sums[5] += int(swapped_choice)\n'
            '                    guided_sums += core.latest_guided_audit.double()')
        s = replace_once(s, '            torch.distributed.all_reduce(sums)',
            '            torch.distributed.all_reduce(sums)\n'
            '            torch.distributed.all_reduce(guided_sums)')
        s = replace_once(s, '        history.append(record)',
            "        record['guided_readout'] = {\n"
            "            'localization_loss': float(guided_sums[0] / sums[4]),\n"
            "            'mean_null_mass': float(guided_sums[1] / sums[4]),\n"
            "            'mean_residual_norm': float(guided_sums[2] / sums[4]),\n"
            "            'mean_absolute_gate': float(guided_sums[3] / sums[4]),\n"
            "            'train_teacher_recall_at_10pct': float(guided_sums[4] / guided_sums[5].clamp_min(1)),\n"
            "            'valid_localization_groups': int(guided_sums[6]),\n"
            "            'interpretation': 'train agreement, not independent semantic quality'}\n"
            '        history.append(record)')
        return s
    runtime = edit_function(runtime, 'clean_train', patch_train)
    def patch_worker(s):
        s = replace_once(s, "        tok = api['AutoTokenizer'].from_pretrained(output / 'best_model', use_fast=True)",
            "        tok = api['AutoTokenizer'].from_pretrained(output / 'best_model', use_fast=True)\n"
            "        guided_restore_export(lm, output / 'best_model')")
        s = replace_once(s, '        tok.save_pretrained(path)',
            '        tok.save_pretrained(path)\n        guided_save_export(lm, path)')
        s = replace_once(s, "                         'token_contract': cfg['token_contract'],",
            "                         'token_contract': cfg['token_contract'],\n"
            "                         'guided_readout_required': True, 'guided_readout': cfg['guided_readout'],\n"
            "                         'readout_export_manifest': 'evidence_readout_manifest.json',")
        s = replace_once(s, "('budget', 'k5_audit', 'gating_audit', 'alignment_examples', 'lengths')",
            "('budget', 'k5_audit', 'gating_audit', 'alignment_examples', 'lengths', 'guided_audit')")
        s = replace_once(s, "    clean_rank0_action(save_best)\n    test = None",
            "    clean_rank0_action(save_best)\n"
            "    if api['EVAL'].get('readout_ablation', False):\n"
            "        object.__setattr__(lm, '_guided_ablation', True)\n"
            "        try:\n"
            "            clean_eval(api, lm, tok, cfg, 'val', 'best_gate_off_diagnostic', output)\n"
            "        finally:\n"
            "            object.__setattr__(lm, '_guided_ablation', False)\n"
            "    test = None")
        return s
    runtime = edit_function(runtime, 'clean_worker', patch_worker)
    runtime = edit_function(runtime, 'launch_clean_label_first', lambda s: replace_once(s,
        "    clean_write_json(output / 'job.json', job)", "    guided_write_job(output / 'job.json', job)"))
    runtime += '\n\n' + '\n\n'.join(function_source(shared, name) for name in
        ('rendered_review_regions', 'source_token_targets', 'EvidenceLocalizationHead', 'localization_pair_loss'))
    runtime += '\n' + (HERE / 'student_guided_readout.py').read_text()
    sources['clean_runtime'] = runtime
    intro = '''# SUDO V3.11 — Label-First + Evidence-Guided LM Readout

Attach **nhphuoc/data-training** and **nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated**.
Enable Internet and **GPU T4 ×2**, then Run All. No Reader, extra checkpoint, helper or RAG dataset is required.

- Base: V3.9 Anti-Dilution code, restored LDW3.0/EW0.5/format.25, LR2e-4, 3epochs,
  LoRA16/32/.05, fixed 3,320 original pairs and frozen K1660 combined targets; no vocab smoothing.
- Four-channel Student localizer reads only the complete input prefix. Soft pooling creates
  separate review/aspect summaries plus a null option. A learned tanh gate adds
  a relation projection to the label readout; the pretrained LM head still predicts the four labels.
- Edit GUIDED_READOUT and OUTPUT_DIR directly in Settings. Default: gate_init=0.0.
  The two manual run cells are in training/V6_4_V3_11_RUN_SETTINGS.md;
  gate_init=.05 enables the label-to-pooling gradient immediately.
  All data, objectives, LR, steps and evaluation are otherwise identical. This is a gate
  warm-start experiment, not a fixed residual scale or a guaranteed F1 improvement.
- The relation projection is bias-free and has no post-pooling LayerNorm: null-induced shrinkage
  is preserved. Raw pooling scores use a learned length-corrected null, without another BCE prior shift.
- Main label loss backpropagates through pooling/localization. Teacher spans provide an additional
  lambda_loc.1 loss (rho.1, mass_weight.25), only where aligned supervision is valid.
  Missing/ambiguous evidence is masked internally, not a new model label or an all-negative target.
- Train and inference BOTH use Student-predicted pooling. No Teacher masks/quotes/Gold are used
  in Val/Test input or pooling; cached summaries never read response tokens.
- `GUIDED_READOUT['enabled']=False` is a matched gate-off control; set lambda_loc=0 too for a
  no-localization-loss control. Neither switch changes the 3,320-pair/update budget.
- Preserve atomic A/B/C/D internal codes, semantic output, MISSING evaluator, exact merged FP16
  LoRA soup (e2/e2.5/e3) and step-synchronized Sym-TTA. Readout weights are averaged in FP32
  across those same snapshots and exported alongside the HF model; standalone generate alone
  is NOT the full guided inference implementation.
- Report gate/null mass/localization agreement alongside label metrics, not as proof of causality.
- Sparse positive span indices and compact job JSON avoid storing dense zero target matrices.
  All trainable parameters retain LR2e-4; scalar gates, biases and norms have no weight decay.
  Gate audit reports both the learned parameter and the effective (zero under ablation) gate.
- Best-only validation gate-off diagnostic runs after selection (disable with `EVAL['readout_ablation']=False`).
  It neither selects another checkpoint nor uses Test for tuning.
- Historical gated quotes cannot be restored; Teacher JSONL stays immutable. No model calls,
  tests or GPU training have been executed by this builder; runtime/VRAM remain unmeasured.
'''
    assemble(nb, path, sources, '3.11', 'student_v3/SUDO_Student_LabelFirst_V3_11_EvidenceGuided.ipynb',
             intro, 'CLEAN_JOB = launch_clean_label_first(globals())\n')


if __name__ == '__main__':
    build_v64()
    build_v311()
