"""V3.1: run the notebook's actual builder/loss/validator on CPU, without downloads."""
import ast
import contextlib
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
import time
from types import SimpleNamespace
import unicodedata
import unittest
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'experiments' / 'training' / 'SUDO_Student_LabelFirst_V3_1.ipynb'
PARENT = ROOT / 'experiments' / 'training' / 'SUDO_Student_LabelFirst_V3.ipynb'
TEACHER = ROOT / 'results' / 'teacher' / 'teacher-qwen3-8b-v4-p6-evidence-semantic-2026-10-16-complete.jsonl'


class CharTokenizer:
    is_fast = True
    eos_token = '§'
    pad_token_id = 0

    def __call__(self, text, return_offsets_mapping=False, **kwargs):
        result = {'input_ids': [ord(c) for c in text]}
        if return_offsets_mapping:
            result['offset_mapping'] = [(i, i + 1) for i in range(len(text))]
        return result

    def apply_chat_template(self, messages, **kwargs):
        return '\n'.join(m['content'] for m in messages) + '\nASSISTANT:\n'

    def decode(self, ids, **kwargs):
        return ''.join(chr(i) for i in ids)


class TrainerStub:
    def __init__(self, *args, **kwargs):
        self.args = SimpleNamespace(device=torch.device('cpu'))
        self.state = SimpleNamespace(global_step=0)
        self.logged = []

    def log(self, logs, start_time=None):
        self.logged.append(dict(logs))


def load_namespace(notebook=NOTEBOOK):
    nb = json.loads(notebook.read_text())
    settings = ast.parse(''.join(nb['cells'][2]['source']))
    literal_assignments = [n for n in settings.body if isinstance(n, ast.Assign)
                           and isinstance(n.value, (ast.Constant, ast.List, ast.Dict))]
    ns = dict(torch=torch, Trainer=TrainerStub, TrainerCallback=object, np=np, pd=pd,
              json=json, hashlib=hashlib, random=random, re=re, math=math, os=os, Path=Path,
              defaultdict=defaultdict, unicodedata=unicodedata, time=time)
    exec(compile(ast.Module(body=literal_assignments, type_ignores=[]), 'settings', 'exec'), ns)
    ns.update(ACTIVE_LABEL_FORMAT='semantic', MAX_REVIEW_CHARS=None,
              ASPECTS=['appearance', 'aroma', 'palate', 'taste'],
              NUM_TO_SEM={1: 'R1', -1: 'R2', 0: 'SAME', None: 'MISSING'},
              required={'reviewText_1', 'reviewText_2', 'appearance', 'aroma', 'palate', 'taste'},
              MAX_INPUT_TOKENS=10000, MAX_TRAIN_TOKENS=20000,
              TRAIN_BATCH_SIZE=1, GRAD_ACCUM_STEPS=4, DATA_HASH='test-data',
              FIXED_BUDGET_CONTEXT={},
              FIXED_PAIR_DIAGNOSTICS=('main_label_ce', 'aux_ce', 'aux_contribution', 'objective'))
    # No setup, driver execution, package installation or GPU code is executed.
    for i in (4, 6, 8, 12, 14, 16):
        nodes = [n for n in ast.parse(''.join(nb['cells'][i]['source'])).body
                 if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                 or (i == 14 and isinstance(n, ast.Assign))
                 or (i == 12 and isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'AUDIT_COUNT_NAMES' for t in n.targets))]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), f'cell-{i}', 'exec'), ns)
    ns['configure_student_prompts']()
    return ns


def synthetic_rows(ns, count=16):
    raw = dict(reviewText_1='attractive amber. unpleasant citrus. silky body. sweet taste.',
               reviewText_2='pale gold. delightful citrus. thin body. bitter flavor.',
               appearance=1, aroma=-1, palate=0, taste=None)
    rows = [ns['make_row'](i, raw) for i in range(count)]
    evidence = dict(appearance=dict(review_1='attractive amber', review_2='pale gold'),
                    aroma=dict(review_1='unpleasant citrus', review_2='delightful citrus'),
                    palate=dict(review_1='silky body', review_2='thin body'),
                    taste=dict(review_1='NONE', review_2='bitter flavor'))
    sup = {r['id']: dict(priority='high' if r['id'] < 10 else 'low',
                         supervision=copy.deepcopy(evidence)) for r in rows}
    ns['prepared'] = dict(train=rows)
    ns['EVIDENCE_PAIRS'] = 12
    return rows, sup


class V31Tests(unittest.TestCase):
    def test_all_cells_worker_and_defaults(self):
        import nbformat
        nbformat.validate(nbformat.read(str(NOTEBOOK), as_version=4))
        nb = json.loads(NOTEBOOK.read_text())
        parent = json.loads(PARENT.read_text())
        parts = []
        for i, cell in enumerate(nb['cells']):
            if cell['cell_type'] != 'code':
                continue
            source = ''.join(cell['source'])
            compile(source, f'cell-{i}', 'exec')
            self.assertEqual(cell['outputs'], [])
            if i in (2, 4, 6, 8, 10, 12):
                parts.append(re.sub(r'remember_worker_cell\([\'\"][^\'\"]+[\'\"]\)\s*$', '', source))
        driver = ast.parse(''.join(nb['cells'][16]['source']))
        entry = next(ast.literal_eval(n.value) for n in driver.body if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'STUDENT_WORKER_ENTRY' for t in n.targets))
        compile('\n\n'.join(parts) + '\n' + entry, 'standalone-ddp-worker', 'exec')
        self.assertIn("FIXED_BUDGET_CONTEXT=spec['fixed_budget_context']", entry)
        self.assertIn("'--nproc_per_node=2'", ''.join(nb['cells'][16]['source']))
        # Preprocessing and evaluation stay byte-identical; prompts/validator explicitly support V4.
        for i in (8, 10):
            self.assertEqual(nb['cells'][i]['source'], parent['cells'][i]['source'])
        ns = load_namespace()
        self.assertEqual(ns['STUDENT_VERSION'], '3.1')
        self.assertEqual(ns['EVIDENCE_PAIRS'], 1423)
        self.assertEqual(ns['EVIDENCE_LOSS_WEIGHT'], .4)
        self.assertEqual(ns['TRAIN']['epochs'], {'label_first': 3})
        self.assertEqual(ns['TRAIN']['max_input_tokens'], 2048)
        self.assertEqual(ns['TRAIN']['max_train_tokens'], 2560)
        budget = ns['fixed_training_budget'](3320)
        self.assertEqual(budget['optimizer_steps_per_epoch'], 415)
        self.assertEqual(budget['effective_total_optimizer_steps'], 1245)
        with self.assertRaisesRegex(ValueError, 'không duplicate/drop'):
            ns['fixed_training_budget'](17)

    def test_unique_builder_priority_missing_teacher_and_determinism(self):
        ns = load_namespace()
        rows, sup = synthetic_rows(ns)
        before = copy.deepcopy(sup)
        with tempfile.TemporaryDirectory() as directory:
            teacher = Path(directory) / 'teacher.jsonl'
            teacher.write_text('{}\n')
            ns['TEACHER_FULL_PATH'] = str(teacher)
            with contextlib.redirect_stdout(io.StringIO()):
                examples, info, _ = ns['build_label_first_examples'](sup)
                repeated, info2, _ = ns['build_label_first_examples'](dict(reversed(list(sup.items()))))
            self.assertEqual(examples, repeated)
            self.assertEqual(info, info2)
            self.assertEqual(len(examples), len(rows))
            self.assertEqual(info['selected_high_ids'], list(range(10)))
            self.assertEqual(info['selected_low_unique'], 2)
            self.assertEqual(len(set(info['ordered_pair_ids'])), len(rows))
            self.assertEqual(info['combined_target_count'], 12)
            self.assertEqual(info['label_only_target_count'], 4)
            gold = {r['id']: r['gold'] for r in rows}
            for row_id, example in zip(info['ordered_pair_ids'], examples):
                self.assertEqual(example[2].splitlines()[0], gold[row_id])
            ns['EVIDENCE_PAIRS'] = 100
            with contextlib.redirect_stdout(io.StringIO()):
                examples, info, _ = ns['build_label_first_examples']({0: sup[0]})
            self.assertEqual(len(examples), 16)
            self.assertEqual(info['combined_target_count'], 1)
            self.assertEqual(info['duplicate_pair_count'], 0)
        self.assertEqual(before, sup)

    def test_zero_quota_needs_no_teacher(self):
        ns = load_namespace()
        rows, _ = synthetic_rows(ns)
        ns.update(EVIDENCE_PAIRS=0, TEACHER_FULL_PATH=None)
        with contextlib.redirect_stdout(io.StringIO()):
            examples, info, _ = ns['build_label_first_examples']({})
        self.assertEqual(len(examples), len(rows))
        self.assertEqual(info['combined_target_count'], 0)
        self.assertIsNone(info['teacher_sha256'])

    def test_full_target_alignment_and_collator_prompt_mask(self):
        ns = load_namespace()
        rows, sup = synthetic_rows(ns)
        tok = CharTokenizer()
        label = rows[0]['gold']
        target = label + '\n<EVIDENCE>\n' + ns['format_aux'](sup[0]['supervision'])
        item = ns['tokenized_example'](tok, 'system', 'reviews', target)
        decoded = tok.decode([t for t, g in zip(item['input_ids'], item['group_ids']) if g == 1])
        self.assertEqual(decoded, label)
        aux = tok.decode([t for t, g in zip(item['input_ids'], item['group_ids']) if g == 2])
        self.assertTrue(aux.startswith('\n<EVIDENCE>\n'))
        self.assertTrue(aux.endswith(tok.eos_token))
        self.assertTrue(all(g == 0 for g, y in zip(item['group_ids'], item['labels']) if y == -100))
        solo = ns['tokenized_example'](tok, 'system', 'reviews', label)
        self.assertEqual(solo['aux_token_count'], 0)
        self.assertEqual(tok.decode([t for t, g in zip(solo['input_ids'], solo['group_ids']) if g == 1]), label + tok.eos_token)
        batch = ns['ResponseCollator'](tok)([item, solo])
        self.assertTrue(bool((batch['group_ids'][1, len(solo['input_ids']):] == 0).all()))
        self.assertTrue(bool((batch['labels'][1, len(solo['input_ids']):] == -100).all()))

        class CrossingTokenizer(CharTokenizer):
            def __call__(self, text, **kwargs):
                return {'input_ids': [1, 2], 'offset_mapping': [(0, len(label) + 1), (len(label) + 1, len(text))]}

        with self.assertRaisesRegex(ValueError, 'crosses label/aux boundary'):
            ns['aligned_target_groups'](CrossingTokenizer(), target)
        ns['MAX_INPUT_TOKENS'] = 1
        with self.assertRaisesRegex(ValueError, 'max_input_tokens'):
            ns['tokenized_example'](tok, 'system', 'reviews', label)

    def test_loss_is_additive_length_normalized_and_zero_control_has_no_aux_gradient(self):
        ns = load_namespace()
        torch.manual_seed(42)
        logits = torch.randn(2, 8, 7, requires_grad=True)
        labels = torch.tensor([[-100, 1, 2, 3, 4, 5, 6, 1], [-100, 2, 3, 4, -100, -100, -100, -100]])
        groups = torch.tensor([[0, 1, 1, 1, 2, 2, 2, 2], [0, 1, 1, 1, 0, 0, 0, 0]])
        token_ce = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 7),
            labels[:, 1:].reshape(-1), ignore_index=-100, reduction='none').view(2, 7)
        expected_main = token_ce[:, :3].mean(1).mean()
        expected_aux = token_ce[0, 3:].mean() / 2
        loss, _ = ns['fixed_pair_loss'](logits, labels, groups, .3)
        torch.testing.assert_close(loss, expected_main + .3 * expected_aux)
        zero, _ = ns['fixed_pair_loss'](logits, labels, groups, 0.)
        torch.testing.assert_close(zero, expected_main)
        zero.backward()
        self.assertTrue(bool((logits.grad[0, 3:] == 0).all()))
        self.assertTrue(bool((logits.grad[0, :3].abs().sum() > 0)))
        # Repeating the same auxiliary token CE does not increase its section weight.
        constant = torch.zeros(1, 9, 7)
        short, _ = ns['fixed_pair_loss'](constant[:, :5], torch.tensor([[-100, 1, 2, 3, 4]]),
                                        torch.tensor([[0, 1, 1, 2, 2]]), .3)
        long, _ = ns['fixed_pair_loss'](constant, torch.tensor([[-100, 1, 2, 3, 4, 5, 6, 1, 2]]),
                                       torch.tensor([[0, 1, 1, 2, 2, 2, 2, 2, 2]]), .3)
        torch.testing.assert_close(short, long)

    def test_accumulated_gradients_and_loss_logs(self):
        ns = load_namespace()
        trainer = ns['LabelFirstWeightedTrainer']()
        self.assertFalse(trainer.model_accepts_loss_kwargs)
        torch.manual_seed(5)
        layer = torch.nn.Linear(3, 5, bias=False)
        x = torch.randn(4, 7, 3)
        labels = torch.tensor([[-100, 1, 2, 3, 4, 1, 2]] * 4)
        groups = torch.tensor([[0, 1, 1, 1, 2, 2, 2]] * 4)
        full, _ = ns['fixed_pair_loss'](layer(x), labels, groups, .3)
        full.backward()
        expected = layer.weight.grad.clone()
        layer.zero_grad()
        for i in range(4):
            micro, stats = ns['fixed_pair_loss'](layer(x[i:i+1]), labels[i:i+1], groups[i:i+1], .3)
            (micro / 4).backward()
            trainer._diagnostics += stats
        torch.testing.assert_close(layer.weight.grad, expected)
        trainer.log({'loss': float(full.detach())})
        logged = trainer.logged[-1]
        self.assertAlmostEqual(logged['objective'], logged['main_label_ce'] + logged['aux_contribution'], places=5)
        self.assertEqual(logged['main_label_ce_examples'], 4)
        self.assertEqual(logged['aux_ce_examples'], 4)

    def test_forward_audit_preserves_loss_and_does_not_count_eval(self):
        ns = load_namespace()
        trainer = ns['LabelFirstWeightedTrainer'](audit_pair_count=2)
        torch.manual_seed(7)
        layer = torch.nn.Linear(3, 5, bias=False)
        features = torch.randn(2, 7, 3)
        labels = torch.tensor([[-100, 1, 2, 3, 4, 1, 2], [-100, 1, 2, 3, -100, -100, -100]])
        groups = torch.tensor([[0, 1, 1, 1, 2, 2, 2], [0, 1, 1, 1, 0, 0, 0]])
        attention = torch.tensor([[1]*7, [1]*4+[0]*3])
        batch = dict(input_ids=torch.ones(2, 7, dtype=torch.long), attention_mask=attention,
                     labels=labels, group_ids=groups, pair_index=torch.tensor([0, 1]))

        class Model:
            training = True
            calls = 0

            def __call__(self, input_ids, attention_mask):
                self.calls += 1
                return SimpleNamespace(logits=layer(features))

        model = Model()
        expected, _ = ns['fixed_pair_loss'](layer(features), labels, groups, ns['EVIDENCE_LOSS_WEIGHT'])
        expected.backward()
        expected_gradient = layer.weight.grad.clone()
        layer.zero_grad()
        actual = trainer.compute_loss(model, dict(batch))
        actual.backward()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(layer.weight.grad, expected_gradient)
        self.assertEqual(model.calls, 1)  # Audit adds no forward pass.
        self.assertEqual(trainer._pair_exposure.tolist(), [1, 1])
        self.assertEqual(trainer._epoch_counts.tolist(), [2, 1, 6, 3, 2, 11, 3, 1])
        model.training = False
        trainer.compute_loss(model, dict(batch))
        self.assertEqual(trainer._pair_exposure.tolist(), [1, 1])
        with torch.no_grad():
            model.training = True
            trainer.compute_loss(model, dict(batch))
        self.assertEqual(trainer._pair_exposure.tolist(), [1, 1])
        trainer.log({'loss': float(actual.detach())})
        logs = trainer.logged[-1]
        self.assertAlmostEqual(logs['aux_loss_share'], logs['aux_contribution_sum']/logs['objective_sum'])
        self.assertEqual(logs['combined_pair_fraction'], .5)
        self.assertEqual(logs['aux_supervised_token_fraction'], 1/3)
        self.assertEqual(logs['padding_token_fraction'], 3/14)
        self.assertEqual(logs['pairs_seen'], 2)
        self.assertEqual(trainer._audit_counts.tolist(), [0]*8)

    def test_two_rank_epoch_audit_reduces_numerators_and_detects_duplicates(self):
        ns = load_namespace()
        parts = [dict(rank=0, statistics=[[4., 3., .9, 4.9], [2, 1, 2, 2]],
                      counts=[2, 1, 6, 3, 2, 11, 3, 1], exposure=[1, 0, 1, 0],
                      train_epoch_seconds=2., pairs_seen=2, microbatches=1),
                 dict(rank=1, statistics=[[6., 8., 2.4, 8.4], [2, 2, 2, 2]],
                      counts=[2, 2, 6, 6, 2, 14, 0, 1], exposure=[0, 1, 0, 1],
                      train_epoch_seconds=4., pairs_seen=2, microbatches=1)]
        budget = dict(unique_pairs_per_epoch=4, optimizer_steps_per_epoch=1)
        record = ns['summarize_training_epoch'](parts, 1., 0, 1, budget)
        self.assertTrue(record['budget_pass'])
        self.assertEqual(record['main_label_ce'], 2.5)
        self.assertAlmostEqual(record['aux_ce'], 11/3)
        self.assertAlmostEqual(record['aux_loss_share'], 3.3/13.3)
        self.assertEqual(record['combined_pairs_seen'], 3)
        self.assertEqual(record['pairs_per_train_second'], 1.)
        bad = copy.deepcopy(parts)
        bad[1]['exposure'] = [1, 1, 0, 0]
        record = ns['summarize_training_epoch'](bad, 1., 0, 1, budget)
        self.assertFalse(record['budget_pass'])
        self.assertEqual(record['missing_pairs'], 1)
        self.assertEqual(record['duplicate_pair_exposures'], 1)
        record = ns['summarize_training_epoch'](parts, 1., 0, 2, budget)
        self.assertFalse(record['budget_pass'])

    def test_collator_pair_metadata_and_zero_weight_audit(self):
        ns = load_namespace()
        rows, _ = synthetic_rows(ns)
        tok = CharTokenizer()
        item = ns['tokenized_example'](tok, 'system', 'reviews', rows[0]['gold'])
        batch = ns['ResponseCollator'](tok)([{**item, 'pair_index': 7}, {**item, 'pair_index': 4}])
        self.assertEqual(batch['pair_index'].tolist(), [7, 4])
        plain = ns['ResponseCollator'](tok)([item])
        self.assertNotIn('pair_index', plain)
        with self.assertRaisesRegex(AssertionError, 'Mixed train/eval'):
            ns['ResponseCollator'](tok)([item, {**item, 'pair_index': 4}])
        labels = torch.tensor([[-100, 1, 2, 3]])
        groups = torch.tensor([[0, 1, 1, 2]])
        _, stats = ns['fixed_pair_loss'](torch.zeros(1, 4, 5), labels, groups, 0.)
        counts = ns['batch_audit_counts'](labels, groups, torch.ones(1, 4, dtype=torch.long))
        logs = ns['training_audit_logs'](stats, counts)
        self.assertEqual(logs['aux_loss_share'], 0.)
        self.assertEqual(logs['aux_to_main_loss_ratio'], 0.)
        self.assertEqual(logs['aux_supervised_token_fraction'], 1/3)

    def test_epoch_callback_persists_audit_before_validation(self):
        ns = load_namespace()
        ns['notebook_reporting'] = lambda: False
        ns['gpu_metrics'] = lambda: dict(gpu_peak_allocated_gb=1., gpu_peak_reserved_gb=2., cpu_rss_gb=.1)
        trainer = ns['LabelFirstWeightedTrainer'](audit_pair_count=8)
        encoded = []
        for i in range(8):
            encoded.append(dict(input_ids=[1, 1, 2, 3], attention_mask=[1]*4,
                                labels=[-100, 1, 2, 3], group_ids=[0, 1, 1, 2],
                                label_token_count=2, aux_token_count=1, pair_index=i))
        context = dict(selected_high_unique=8, selected_low_unique=0)
        preflight = ns['preflight_training_audit'](encoded, context)
        callback = ns['TrainingAuditCallback']()
        callback.trainer = trainer
        callback.report = dict(run_id='unit-test', preflight=preflight, epochs=[])
        state = SimpleNamespace(global_step=0, epoch=0., is_world_process_zero=True)

        class Model:
            training = True

            def __call__(self, input_ids, attention_mask):
                return SimpleNamespace(logits=torch.zeros(input_ids.size(0), 4, 5, requires_grad=True))

        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(output_dir=str(Path(folder)/'trainer'))
            callback.on_epoch_begin(args, state, None)
            trainer.compute_loss(Model(), ns['ResponseCollator'](CharTokenizer())(encoded))
            state.global_step = 1
            state.epoch = 1.
            with contextlib.redirect_stdout(io.StringIO()):
                callback.on_epoch_end(args, state, None)
            saved = json.loads((Path(folder)/'training_audit.json').read_text())
            epoch = saved['epochs'][0]
            self.assertEqual(epoch['unique_pairs_seen'], 8)
            self.assertEqual(epoch['combined_pairs_seen'], 8)
            self.assertTrue(epoch['budget_pass'])
            self.assertTrue(epoch['token_budget_pass'])
            self.assertEqual(epoch['gpu_per_device'][0]['pairs_seen'], 8)
            self.assertEqual(epoch['gpu_per_device'][0]['gpu_peak_allocated_gb'], 1.)
            log = json.loads((Path(folder)/'train_metrics.jsonl').read_text())
            self.assertEqual(log['event'], 'train_epoch')
            # Exposures remain recorded for inspection until the next epoch starts.
            self.assertEqual(trainer._pair_exposure.tolist(), [1]*8)
            callback.on_epoch_begin(args, state, None)
            self.assertEqual(trainer._pair_exposure.tolist(), [0]*8)

    @unittest.skipUnless(TEACHER.exists(), 'Local inference-only Teacher corpus unavailable')
    def test_real_3320_pairs_inference_teacher_and_balanced_selection(self):
        ns = load_namespace()
        csv = ROOT.parent / 'data' / 'sudo' / 'data' / 'reviews' / 'beer-com-reviews_train.csv'
        data = pd.read_csv(csv).to_dict('records')
        rows = [ns['make_row'](i, raw) for i, raw in enumerate(data)]
        ns['prepared'] = dict(train=rows)
        ns['DATA_HASH'] = ns['signature']([r['sample_hash'] for r in rows])
        ns['TEACHER_FULL_PATH'] = str(TEACHER)
        before_hash = hashlib.sha256(TEACHER.read_bytes()).hexdigest()
        with contextlib.redirect_stdout(io.StringIO()):
            sup = ns['import_full_rationales']()
            examples, info, preview = ns['build_label_first_examples'](sup)
        self.assertEqual(len(sup), 1802)
        self.assertEqual(len(examples), 3320)
        self.assertGreater(info['selected_high_unique'], 0)
        self.assertGreater(info['selected_low_unique'], 0)
        self.assertEqual(info['label_only_target_count'], 3320-info['combined_target_count'])
        self.assertLessEqual(info['combined_target_count'], 1423)
        self.assertLessEqual(info['evidence_balance']['max_gap_after'], .03 + 1e-9)
        self.assertEqual(info['effective_total_optimizer_steps'], 1245)
        self.assertEqual(len(preview), 2)
        self.assertEqual(info['teacher_sha256'], before_hash)
        self.assertEqual(hashlib.sha256(TEACHER.read_bytes()).hexdigest(), before_hash)

    def test_real_qwen_tokenizer_preflight_all_targets_and_splits(self):
        folder = (ROOT / 'results' / 'student' /
                  'student-qwen3-1.7b-v3-rationale-teacher8b-evidence-semantic-2026-10-03-complete' /
                  'checkpoint-best-e2')
        if not TEACHER.exists() or not (folder / 'tokenizer.json').exists():
            self.skipTest('Local Teacher/Qwen tokenizer unavailable')
        from tokenizers import Tokenizer
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        raw = json.loads((folder / 'tokenizer.json').read_text())
        # tokenizers0.15 uses strings for merges; recent versions accept pairs.
        # Convert only the serialization in memory, preserving vocab/merge order.
        self.assertFalse(raw['model'].get('ignore_merges', False))
        if isinstance(raw['model']['merges'][0], list):
            raw['model']['merges'] = [' '.join(pair) for pair in raw['model']['merges']]
        backend = Tokenizer.from_str(json.dumps(raw))
        template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
            (folder / 'chat_template.jinja').read_text())

        class LocalQwenTokenizer:
            is_fast = True
            eos_token = '<|im_end|>'
            pad_token_id = backend.token_to_id('<|endoftext|>')

            def __call__(self, text, return_offsets_mapping=False, **kwargs):
                enc = backend.encode(text, add_special_tokens=False)
                result = {'input_ids': enc.ids}
                if return_offsets_mapping:
                    result['offset_mapping'] = enc.offsets
                return result

            def decode(self, ids, skip_special_tokens=False):
                return backend.decode(ids, skip_special_tokens=skip_special_tokens)

            def apply_chat_template(self, messages, **kwargs):
                return template.render(messages=messages, add_generation_prompt=True, enable_thinking=False)

        tok = LocalQwenTokenizer()
        ns = load_namespace()
        ns.update(MAX_INPUT_TOKENS=2048, MAX_TRAIN_TOKENS=2560, TEACHER_FULL_PATH=str(TEACHER))
        rows = {}
        for split, suffix in [('train', 'train'), ('val', 'validation'), ('test', 'test')]:
            csv = ROOT.parent / 'data' / 'sudo' / 'data' / 'reviews' / f'beer-com-reviews_{suffix}.csv'
            rows[split] = [ns['make_row'](i, row) for i, row in enumerate(pd.read_csv(csv).to_dict('records'))]
        ns['prepared'] = rows
        ns['DATA_HASH'] = ns['signature']([r['sample_hash'] for r in rows['train']])
        with contextlib.redirect_stdout(io.StringIO()):
            sup = ns['import_full_rationales']()
            examples, info, _ = ns['build_label_first_examples'](sup)
        maximum_input = maximum_total = maximum_target = 0
        for system, user, target in examples:
            item = ns['tokenized_example'](tok, system, user, target)
            first_line = tok.decode([t for t, g in zip(item['input_ids'], item['group_ids']) if g == 1])
            self.assertEqual(first_line.removesuffix(tok.eos_token), target.splitlines()[0])
            maximum_input = max(maximum_input, sum(y == -100 for y in item['labels']))
            maximum_total = max(maximum_total, len(item['input_ids']))
            maximum_target = max(maximum_target, sum(y != -100 for y in item['labels']))
        for split in ('val', 'test'):
            for row in rows[split]:
                ns['tokenized_example'](tok, ns['LABEL_FIRST_SYSTEM'], ns['label_first_user'](row),
                                        row['gold'], add_eos=False)
        self.assertEqual(info['total_training_examples'], 3320)
        self.assertLessEqual(maximum_input, 2048)
        self.assertLessEqual(maximum_total, 2560)
        print(f'\nQwen V3.1 preflight: 3320 train + 420 val + 410 test passed; '
              f'train max input={maximum_input}, target={maximum_target}, total={maximum_total}.')


if __name__ == '__main__':
    unittest.main()
