"""CPU/static tests of the standalone Rationale V3.1 notebook, including real Teacher data."""
import ast
import contextlib
import copy
import io
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest

import pandas as pd
import torch

from distillation.tests.test_student_v31 import (
    ROOT, TEACHER, CharTokenizer, load_namespace, synthetic_rows,
)

NOTEBOOK = ROOT/'experiments'/'training' / 'SUDO_Student_Rationale_V3_1.ipynb'
PARENT = ROOT/'experiments'/'training' / 'SUDO_Student_Distillation_V3.ipynb'


def load():
    return load_namespace(notebook=NOTEBOOK)


def local_qwen_tokenizer():
    from tokenizers import Tokenizer
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    folder = (ROOT/'results'/'student'/
              'student-qwen3-1.7b-v3-rationale-teacher8b-evidence-semantic-2026-10-03-complete'/
              'checkpoint-best-e2')
    if not (folder/'tokenizer.json').exists():
        raise unittest.SkipTest('Local Qwen tokenizer unavailable')
    raw = json.loads((folder/'tokenizer.json').read_text())
    assert not raw['model'].get('ignore_merges', False)
    if isinstance(raw['model']['merges'][0], list):
        raw['model']['merges'] = [' '.join(pair) for pair in raw['model']['merges']]
    backend = Tokenizer.from_str(json.dumps(raw))
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
        (folder/'chat_template.jinja').read_text())

    class TokenizerAdapter:
        is_fast = True
        eos_token = '<|im_end|>'
        pad_token_id = backend.token_to_id('<|endoftext|>')

        def __call__(self, text, **kwargs):
            return {'input_ids': backend.encode(text, add_special_tokens=False).ids}

        def decode(self, ids, skip_special_tokens=False):
            return backend.decode(ids, skip_special_tokens=skip_special_tokens)

        def apply_chat_template(self, messages, **kwargs):
            return template.render(messages=messages, add_generation_prompt=True, enable_thinking=False)

    return TokenizerAdapter()


class RationaleV31Tests(unittest.TestCase):
    def test_standalone_worker_schema_defaults_and_preserved_v3_semantics(self):
        import nbformat
        nbformat.validate(nbformat.read(str(NOTEBOOK), as_version=4))
        nb = json.loads(NOTEBOOK.read_text())
        parent = json.loads(PARENT.read_text())
        for i in (8, 10):
            self.assertEqual(nb['cells'][i]['source'], parent['cells'][i]['source'])
        parts = []
        for i, cell in enumerate(nb['cells']):
            if cell['cell_type'] != 'code':
                continue
            source = ''.join(cell['source'])
            compile(source, f'rationale-v31-cell-{i}', 'exec')
            self.assertEqual(cell['outputs'], [])
            if i in (2, 4, 6, 8, 10, 12):
                parts.append(re.sub(r'remember_worker_cell\([\'\"][^\'\"]+[\'\"]\)\s*$', '', source))
        driver = ast.parse(''.join(nb['cells'][16]['source']))
        entry = next(ast.literal_eval(node.value) for node in driver.body if isinstance(node, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'STUDENT_WORKER_ENTRY' for t in node.targets))
        compile('\n\n'.join(parts)+'\n'+entry, 'rationale-v31-worker', 'exec')
        ns = load()
        self.assertEqual(ns['TRAIN']['epochs'], {'rationale': 3})
        self.assertEqual(ns['STUDENT_MODEL'], 'Qwen/Qwen3-1.7B')
        self.assertEqual(ns['EVIDENCE_PAIRS'], 1423)
        self.assertEqual(ns['EVIDENCE_LOSS_WEIGHT'], .4)
        self.assertEqual(ns['fixed_training_budget'](3320)['effective_total_optimizer_steps'], 1245)
        self.assertIn("'--nproc_per_node=2'", ''.join(nb['cells'][16]['source']))
        self.assertEqual(ns['fixed_budget_metadata']()['strategy'], 'rationale')
        self.assertNotIn('<EVIDENCE>', ns['LABEL_SYSTEM'])
        self.assertIn('without explanation', ns['LABEL_SYSTEM'])

    def test_builder_one_pair_record_distinct_tasks_and_priority(self):
        ns = load()
        rows, sup = synthetic_rows(ns)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'teacher.jsonl'
            path.write_text('{}\n')
            ns['TEACHER_FULL_PATH'] = str(path)
            with contextlib.redirect_stdout(io.StringIO()):
                records, info, _ = ns['build_paired_examples'](sup)
                again, again_info, _ = ns['build_paired_examples'](dict(reversed(list(sup.items()))))
            self.assertEqual(records, again)
            self.assertEqual(info, again_info)
            self.assertEqual(len(records), 16)
            self.assertEqual(info['selected_high_unique'], 10)
            self.assertEqual(info['selected_low_unique'], 2)
            self.assertEqual(info['task_sequences_per_epoch'], 28)
            self.assertEqual(len(set(info['ordered_pair_ids'])), 16)
            by_id = {r['id']: r for r in rows}
            for pair_id, record in zip(info['ordered_pair_ids'], records):
                self.assertEqual(record['label'], ns['label_example'](by_id[pair_id]))
                self.assertNotIn('<EVIDENCE>', record['label'][2])
                if record['evidence'] is not None:
                    self.assertEqual(record['evidence'], ns['rationale_example'](by_id[pair_id], sup[pair_id]['supervision']))
                    self.assertTrue(record['evidence'][1].startswith('[RATIONALE]'))
                    self.assertNotIn(by_id[pair_id]['gold'], record['evidence'][1])
            ns['EVIDENCE_PAIRS'] = 100
            with contextlib.redirect_stdout(io.StringIO()):
                records, info, _ = ns['build_paired_examples']({0: sup[0]})
            self.assertEqual(len(records), 16)
            self.assertEqual(info['evidence_task_sequences'], 1)

    def test_collator_maps_three_independent_sequences_to_two_pairs(self):
        ns = load()
        tok = CharTokenizer()
        rows, sup = synthetic_rows(ns)
        record = {'label': ns['label_example'](rows[0]),
                  'evidence': ns['rationale_example'](rows[0], sup[0]['supervision'])}
        first = ns['encode_pair'](tok, record, 7)
        second = ns['encode_pair'](tok, {'label': ns['label_example'](rows[1]), 'evidence': None}, 3)
        batch = ns['ResponseCollator'](tok)([first, second])
        self.assertEqual(batch['pair_index'].tolist(), [7, 3])
        self.assertEqual(batch['owner_index'].tolist(), [0, 0, 1])
        self.assertEqual(batch['input_ids'].size(0), 3)
        self.assertTrue(bool((batch['group_ids'][0] != 2).all()))
        self.assertTrue(bool((batch['group_ids'][1] != 1).all()))
        self.assertEqual(first['aux_token_count'], 0)
        self.assertEqual(first['auxiliary']['label_token_count'], 0)
        ns['MAX_INPUT_TOKENS'] = 1
        with self.assertRaisesRegex(ValueError, 'max_input_tokens'):
            ns['encode_pair'](tok, record, 7)

    def test_loss_averages_pairs_not_sequences_and_zero_control_has_no_aux_gradient(self):
        ns = load()
        torch.manual_seed(1)
        logits = torch.randn(3, 5, 7, requires_grad=True)
        labels = torch.tensor([[-100, 1, 2, 3, 4], [-100, 2, 3, 4, 5], [-100, 3, 4, -100, -100]])
        groups = torch.tensor([[0, 1, 1, 1, 1], [0, 2, 2, 2, 2], [0, 1, 1, 0, 0]])
        owners = torch.tensor([0, 0, 1])
        ce = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 7), labels[:, 1:].reshape(-1),
            ignore_index=-100, reduction='none').view(3, 4)
        expected = (ce[0].mean()+ce[2, :2].mean()+.3*ce[1].mean())/2
        loss, stats = ns['fixed_pair_loss'](logits, labels, groups, owners, 2, .3)
        torch.testing.assert_close(loss, expected)
        self.assertEqual(stats[1].tolist(), [2., 1., 2., 2.])
        zero, _ = ns['fixed_pair_loss'](logits, labels, groups, owners, 2, 0.)
        zero.backward()
        self.assertTrue(bool((logits.grad[1] == 0).all()))
        self.assertTrue(bool(logits.grad[0].abs().sum() > 0))
        bad = groups.clone(); bad[1] = groups[0]
        with self.assertRaisesRegex(ValueError, 'exactly one Gold'):
            ns['fixed_pair_loss'](logits, labels, bad, owners, 2, .3)

    def test_one_forward_and_pair_exposure_audit_with_unequal_task_counts(self):
        ns = load()
        trainer = ns['RationaleFixedPairTrainer'](audit_pair_count=2)
        labels = torch.tensor([[-100, 1, 2, 3], [-100, 2, 3, 4], [-100, 3, 4, -100]])
        groups = torch.tensor([[0, 1, 1, 1], [0, 2, 2, 2], [0, 1, 1, 0]])
        inputs = dict(input_ids=torch.ones(3, 4, dtype=torch.long),
                      attention_mask=torch.tensor([[1]*4, [1]*4, [1]*3+[0]]),
                      labels=labels, group_ids=groups, owner_index=torch.tensor([0, 0, 1]),
                      pair_index=torch.tensor([0, 1]))

        class Model:
            training = True
            calls = 0

            def __call__(self, input_ids, attention_mask):
                self.calls += 1
                return SimpleNamespace(logits=torch.zeros(3, 4, 5, requires_grad=True))

        model = Model()
        loss = trainer.compute_loss(model, dict(inputs))
        loss.backward()
        self.assertEqual(model.calls, 1)
        self.assertEqual(trainer._pair_exposure.tolist(), [1, 1])
        self.assertEqual(trainer._epoch_counts.tolist(), [2, 1, 5, 3, 3, 11, 1, 1, 3])
        model.training = False
        trainer.compute_loss(model, dict(inputs))
        self.assertEqual(trainer._pair_exposure.tolist(), [1, 1])
        trainer.log({'loss': float(loss.detach())})
        self.assertEqual(trainer.logged[-1]['pairs_seen'], 2)
        self.assertEqual(trainer.logged[-1]['sequence_examples_seen'], 3)
        self.assertFalse(trainer.model_accepts_loss_kwargs)

    def test_two_rank_and_gradient_accumulation_match_global_pair_mean(self):
        ns = load()
        torch.manual_seed(4)
        layer = torch.nn.Linear(2, 5, bias=False)
        x = torch.randn(3, 4, 2)
        labels = torch.tensor([[-100, 1, 2, 3], [-100, 2, 3, 4], [-100, 3, 4, 1]])
        groups = torch.tensor([[0, 1, 1, 1], [0, 2, 2, 2], [0, 1, 1, 1]])
        loss, _ = ns['fixed_pair_loss'](layer(x), labels, groups, torch.tensor([0, 0, 1]), 2, .3)
        loss.backward()
        expected = layer.weight.grad.clone()
        layer.zero_grad()
        first, _ = ns['fixed_pair_loss'](layer(x[:2]), labels[:2], groups[:2], torch.tensor([0, 0]), 1, .3)
        second, _ = ns['fixed_pair_loss'](layer(x[2:]), labels[2:], groups[2:], torch.tensor([0]), 1, .3)
        (first/2).backward(); (second/2).backward()
        torch.testing.assert_close(layer.weight.grad, expected)

    def test_zero_quota_and_preflight_do_not_require_teacher(self):
        ns = load()
        rows, _ = synthetic_rows(ns)
        ns.update(EVIDENCE_PAIRS=0, TEACHER_FULL_PATH=None)
        with contextlib.redirect_stdout(io.StringIO()):
            records, info, _ = ns['build_paired_examples']({})
        self.assertEqual(len(records), 16)
        self.assertTrue(all(r['evidence'] is None for r in records))
        encoded = [ns['encode_pair'](CharTokenizer(), r, i) for i, r in enumerate(records)]
        audit = ns['preflight_training_audit'](encoded, info)
        self.assertEqual(audit['sequence_examples_per_epoch'], 16)
        self.assertEqual(audit['by_task']['evidence']['sequences'], 0)
        self.assertEqual(audit['token_lengths']['auxiliary']['sum'], 0)

    def test_nullable_auxiliary_survives_arrow_serialization(self):
        import pyarrow as pa
        ns = load()
        tok = CharTokenizer()
        rows, sup = synthetic_rows(ns)
        encoded = [ns['encode_pair'](tok, {'label': ns['label_example'](rows[i]),
                   'evidence': ns['rationale_example'](rows[i], sup[i]['supervision']) if i % 2 else None}, i)
                   for i in range(4)]
        # Dataset.from_list stores the same nullable nested dictionary in Arrow.
        restored = pa.Table.from_pylist(encoded).to_pylist()
        expected = ns['ResponseCollator'](tok)(encoded)
        actual = ns['ResponseCollator'](tok)(restored)
        for key in expected:
            torch.testing.assert_close(expected[key], actual[key])

    def test_epoch_audit_checks_pair_sequence_token_and_update_counts(self):
        ns = load()
        ns['notebook_reporting'] = lambda: False
        ns['gpu_metrics'] = lambda: dict(gpu_peak_allocated_gb=1., gpu_peak_reserved_gb=2., cpu_rss_gb=.1)
        trainer = ns['RationaleFixedPairTrainer'](audit_pair_count=8)
        encoded = []
        for i in range(8):
            row = dict(input_ids=[1, 1, 2, 3], attention_mask=[1]*4,
                       labels=[-100, 1, 2, 3], group_ids=[0, 1, 1, 1],
                       label_token_count=3, aux_token_count=0, pair_index=i, auxiliary=None)
            if i % 2:
                row['auxiliary'] = dict(input_ids=[1, 1, 2, 3], attention_mask=[1]*4,
                                        labels=[-100, 1, 2, 3], group_ids=[0, 2, 2, 2],
                                        label_token_count=0, aux_token_count=3)
            encoded.append(row)
        callback = ns['TrainingAuditCallback']()
        callback.trainer = trainer
        callback.report = dict(run_id='test', preflight=ns['preflight_training_audit'](
            encoded, dict(selected_high_unique=4, selected_low_unique=0)), epochs=[])
        state = SimpleNamespace(global_step=0, epoch=0., is_world_process_zero=True)

        class Model:
            training = True

            def __call__(self, input_ids, attention_mask):
                return SimpleNamespace(logits=torch.zeros(input_ids.size(0), 4, 5, requires_grad=True))

        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(output_dir=str(Path(folder)/'trainer'))
            callback.on_epoch_begin(args, state, None)
            trainer.compute_loss(Model(), ns['ResponseCollator'](CharTokenizer())(encoded))
            state.global_step = 1; state.epoch = 1.
            with contextlib.redirect_stdout(io.StringIO()):
                callback.on_epoch_end(args, state, None)
            record = json.loads((Path(folder)/'training_audit.json').read_text())['epochs'][0]
            self.assertTrue(record['budget_pass'])
            self.assertTrue(record['token_budget_pass'])
            self.assertEqual(record['pairs_seen'], 8)
            self.assertEqual(record['sequence_examples_seen'], 12)
            self.assertEqual(record['label_tokens_seen'], 24)
            self.assertEqual(record['aux_tokens_seen'], 12)
            callback.report['preflight']['sequence_examples_per_epoch'] = 13
            with self.assertRaisesRegex(RuntimeError, 'audit failed'), contextlib.redirect_stdout(io.StringIO()):
                callback.on_epoch_end(args, state, None)

    def test_gold_loss_only_uses_original_label_task_and_strips_collator_metadata(self):
        ns = load()
        rows, _ = synthetic_rows(ns)
        tok = CharTokenizer()

        class Model:
            device = torch.device('cpu')
            training = True
            calls = 0

            def eval(self): self.training = False
            def train(self): self.training = True

            def __call__(self, input_ids, attention_mask, labels):
                self.calls += 1
                self.assertions = bool((labels != -100).any())
                return SimpleNamespace(loss=torch.tensor(2.))

        model = Model()
        total, tokens = ns['gold_label_loss'](model, tok, rows[:2], task='label', return_counts=True)
        expected_tokens = sum(len(tok(r['gold']+tok.eos_token)['input_ids']) for r in rows[:2])
        self.assertEqual(tokens, expected_tokens)
        self.assertEqual(total, 2.*expected_tokens)
        self.assertEqual(model.calls, 2)
        self.assertTrue(model.training)

    @unittest.skipUnless(TEACHER.exists(), 'Local Teacher unavailable')
    def test_real_teacher_and_token_preflight_all_sequences_and_splits(self):
        ns = load()
        tok = local_qwen_tokenizer()
        prepared = {}
        for split, suffix in [('train', 'train'), ('val', 'validation'), ('test', 'test')]:
            csv = ROOT.parent/'data'/'sudo'/'data'/'reviews'/f'beer-com-reviews_{suffix}.csv'
            prepared[split] = [ns['make_row'](i, row) for i, row in enumerate(pd.read_csv(csv).to_dict('records'))]
        ns.update(prepared=prepared, TEACHER_FULL_PATH=str(TEACHER), MAX_INPUT_TOKENS=2048, MAX_TRAIN_TOKENS=2560)
        ns['DATA_HASH'] = ns['signature']([r['sample_hash'] for r in prepared['train']])
        with contextlib.redirect_stdout(io.StringIO()):
            sup = ns['import_full_rationales']()
            records, info, _ = ns['build_paired_examples'](sup)
        self.assertEqual(len(sup), 1802)  # Teacher 8B P6 inference-only fixture.
        self.assertGreater(info['selected_high_unique'], 0)
        self.assertGreater(info['selected_low_unique'], 0)
        self.assertLessEqual(info['evidence_balance']['max_gap_after'], .03 + 1e-9)
        encoded = [ns['encode_pair'](tok, record, i) for i, record in enumerate(records)]
        audit = ns['preflight_training_audit'](encoded, info)
        self.assertEqual(audit['pair_count'], 3320)
        self.assertEqual(audit['sequence_examples_per_epoch'], 3320 + info['combined_target_count'])
        self.assertEqual(audit['by_task']['label']['sequences'], 3320)
        self.assertEqual(audit['by_task']['evidence']['sequences'], info['combined_target_count'])
        self.assertEqual(audit['expected_budget']['effective_total_optimizer_steps'], 1245)
        self.assertFalse(audit['compute_matched_to_gold_only'])
        for split in ('val', 'test'):
            for row in prepared[split]:
                ns['tokenized_example'](tok, *ns['label_example'](row))
        print('\nRationale V3.1 full preflight:', audit['by_task'])


if __name__ == '__main__':
    unittest.main()
