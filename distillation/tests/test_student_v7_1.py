"""Evidence-first V7.1: actual notebook functions, CPU only, no downloads or training."""
import ast
import contextlib
import copy
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from distillation.tests.test_student_v31 import CharTokenizer, load_namespace, synthetic_rows

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT/'experiments/training/SUDO_Student_EvidenceFirst_V7_1.ipynb'
PARENT = ROOT/'experiments/training/SUDO_Student_LabelFirst_V3_1.ipynb'
TEACHER = ROOT/'results/teacher/teacher-qwen3-8b-v4-p6-evidence-semantic-2026-10-16-complete.jsonl'


def load():
    ns = load_namespace(NOTEBOOK)
    source = ''.join(json.loads(NOTEBOOK.read_text())['cells'][10]['source'])
    nodes = [n for n in ast.parse(source).body if isinstance(n, (ast.FunctionDef, ast.Assign))]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'v7-metrics', 'exec'), ns)
    ns['configure_student_metrics']()
    ns.update(GENERATED_OUTPUTS={}, EVAL_BATCH_SIZE=2, MAX_GENERATION_TOKENS=384)
    return ns


def real_tokenizer():
    """Use the saved Qwen tokenizer locally, adapting old/new tokenizers merge formats."""
    from tokenizers import Tokenizer
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    folder = (ROOT/'results/student/'
              'student-qwen3-1.7b-v3-rationale-teacher8b-evidence-semantic-2026-10-03-complete/'
              'checkpoint-best-e2')
    if not (folder/'tokenizer.json').exists():
        raise unittest.SkipTest('Local Qwen tokenizer unavailable')
    raw = json.loads((folder/'tokenizer.json').read_text())
    if isinstance(raw['model']['merges'][0], list):
        raw['model']['merges'] = [' '.join(pair) for pair in raw['model']['merges']]
    backend = Tokenizer.from_str(json.dumps(raw))
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
        (folder/'chat_template.jinja').read_text())

    class Adapter:
        is_fast = True
        eos_token = '<|im_end|>'
        pad_token_id = backend.token_to_id('<|endoftext|>')

        def __call__(self, text, return_offsets_mapping=False, **kwargs):
            if isinstance(text, list):
                return {'input_ids': [backend.encode(t, add_special_tokens=False).ids for t in text]}
            enc = backend.encode(text, add_special_tokens=False)
            result = {'input_ids': enc.ids}
            if return_offsets_mapping:
                result['offset_mapping'] = enc.offsets
            return result

        def decode(self, ids, skip_special_tokens=False):
            return backend.decode(ids, skip_special_tokens=skip_special_tokens)

        def apply_chat_template(self, messages, **kwargs):
            return template.render(messages=messages, add_generation_prompt=True, enable_thinking=False)

    return Adapter()


class Batch(dict):
    def to(self, device):
        return Batch({k: v.to(device) for k, v in self.items()})


class GenerationTokenizer(CharTokenizer):
    padding_side = 'right'
    eos_token_id = ord(CharTokenizer.eos_token)

    def __call__(self, text, return_tensors=None, **kwargs):
        if not isinstance(text, list):
            return super().__call__(text, **kwargs)
        ids = [[ord(c) for c in t] for t in text]
        if return_tensors is None:
            return {'input_ids': ids}
        size = max(map(len, ids))
        return Batch(input_ids=torch.tensor([[0]*(size-len(x))+x for x in ids]),
                     attention_mask=torch.tensor([[0]*(size-len(x))+[1]*len(x) for x in ids]))

    def batch_decode(self, ids, **kwargs):
        return [''.join(chr(int(c)) for c in row if c not in (0, self.eos_token_id)) for row in ids]


class V71Tests(unittest.TestCase):
    def test_notebook_worker_defaults_and_unchanged_evaluation(self):
        import nbformat
        nbformat.validate(nbformat.read(str(NOTEBOOK), as_version=4))
        nb = json.loads(NOTEBOOK.read_text()); parent = json.loads(PARENT.read_text())
        roles = {}; entry = None
        for i, c in enumerate(nb['cells']):
            if c['cell_type'] != 'code':
                continue
            s = ''.join(c['source']); compile(s, f'v7-cell-{i}', 'exec')
            self.assertEqual(c['outputs'], [])
            marker = re.search(r'remember_worker_cell\([\'"]([^\'"]+)[\'"]\)\s*$', s)
            if marker:
                roles[marker[1]] = s[:marker.start()]
            for node in ast.parse(s).body:
                if isinstance(node, ast.Assign) and any(getattr(t, 'id', '') == 'STUDENT_WORKER_ENTRY' for t in node.targets):
                    entry = ast.literal_eval(node.value)
        compile('\n\n'.join(roles[r] for r in ('settings', 'prompts', 'setup', 'data', 'metrics', 'student_functions'))+entry,
                'v7-ddp-worker', 'exec')
        self.assertEqual(nb['cells'][8]['source'], parent['cells'][8]['source'])
        self.assertEqual(nb['cells'][10]['source'], parent['cells'][10]['source'])
        # The only Teacher-loader text change is the disabled hard-mode error label.
        self.assertEqual(''.join(nb['cells'][14]['source']).replace('Evidence-First', 'Label-First'),
                         ''.join(parent['cells'][14]['source']))
        ns = load()
        self.assertEqual(ns['STUDENT_VERSION'], '7.1')
        self.assertEqual(ns['TRAIN']['epochs'], {'evidence_first': 3})
        self.assertEqual(ns['TRAIN']['max_input_tokens'], 2048)
        self.assertEqual(ns['TRAIN']['max_train_tokens'], 2560)
        self.assertEqual(ns['EVAL']['max_new_tokens'], 384)
        self.assertEqual(ns['EVIDENCE_PAIRS'], 900)
        self.assertEqual(ns['EVIDENCE_LOSS_WEIGHT'], 1.)
        self.assertEqual(ns['NUM_GPUS'], 2)
        self.assertIn("'--nproc_per_node=2'", ''.join(nb['cells'][16]['source']))
        self.assertIn("'generations':[generation_record(r) for r in shard_rows]", entry)
        self.assertEqual(ns['fixed_training_budget'](3320)['effective_total_optimizer_steps'], 1245)

    def test_builder_keeps_all_gold_and_separates_prompt_contracts(self):
        ns = load(); rows, sup = synthetic_rows(ns); original = copy.deepcopy(sup)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'teacher.jsonl'; path.write_text('{}\n')
            ns['TEACHER_FULL_PATH'] = str(path)
            with contextlib.redirect_stdout(io.StringIO()):
                examples, info, _ = ns['build_evidence_first_examples'](sup)
                again, audit, _ = ns['build_evidence_first_examples'](dict(reversed(list(sup.items()))))
            self.assertEqual(examples, again); self.assertEqual(info, audit)
            self.assertEqual(len(examples), 16); self.assertEqual(info['combined_target_count'], 12)
            self.assertFalse(info['zero_evidence_weight_is_no_teacher_control'])
            by_id = {r['id']: r for r in rows}
            for row_id, (system, user, target) in zip(info['ordered_pair_ids'], examples):
                self.assertEqual(target.splitlines()[-1], by_id[row_id]['gold'])
                self.assertNotIn(by_id[row_id]['gold'], user)
                self.assertNotIn('<LABELS>', user)
                if '<LABELS>' in target:
                    self.assertEqual(system, ns['EVIDENCE_FIRST_SYSTEM'])
                    self.assertEqual(target.split('\n<LABELS>\n')[0], ns['format_aux'](sup[row_id]['supervision']))
                else:
                    self.assertEqual(system, ns['LABEL_SYSTEM'])
                    self.assertEqual(target, by_id[row_id]['gold'])
            with self.assertRaisesRegex(ValueError, 'needs accepted evidence'):
                with contextlib.redirect_stdout(io.StringIO()):
                    ns['build_evidence_first_examples']({})
        self.assertEqual(sup, original)

    def test_offsets_and_eos_group_after_evidence(self):
        ns = load(); rows, sup = synthetic_rows(ns); tok = CharTokenizer()
        prefix = ns['format_aux'](sup[0]['supervision'])+'\n<LABELS>\n'
        target = prefix+rows[0]['gold']
        item = ns['tokenized_example'](tok, ns['EVIDENCE_FIRST_SYSTEM'], ns['evidence_first_user'](rows[0]), target)
        self.assertEqual(tok.decode([t for t, g in zip(item['input_ids'], item['group_ids']) if g == 1]), rows[0]['gold']+tok.eos_token)
        self.assertEqual(tok.decode([t for t, g in zip(item['input_ids'], item['group_ids']) if g == 2]), prefix)
        self.assertTrue(all(g == 0 for g, y in zip(item['group_ids'], item['labels']) if y == -100))
        self.assertEqual(item['group_ids'][-1], 1)
        ns['MAX_INPUT_TOKENS'] = 1
        with self.assertRaisesRegex(ValueError, 'max_input_tokens'):
            ns['tokenized_example'](tok, 'system', 'reviews', target)

    def test_pair_loss_section_means_and_two_rank_equivalence(self):
        ns = load(); torch.manual_seed(7)
        layer = torch.nn.Linear(2, 6, bias=False); x = torch.randn(2, 7, 2)
        labels = torch.tensor([[-100, 1, 2, 3, 4, 5, 1], [-100, 3, 2, 1, -100, -100, -100]])
        groups = torch.tensor([[0, 2, 2, 2, 1, 1, 1], [0, 1, 1, 1, 0, 0, 0]])
        ce = torch.nn.functional.cross_entropy(layer(x)[:, :-1].reshape(-1, 6), labels[:, 1:].reshape(-1),
                                               ignore_index=-100, reduction='none').view(2, 6)
        expected = (ce[0, 3:].mean()+.4*ce[0, :3].mean()+ce[1, :3].mean())/2
        loss, _ = ns['fixed_pair_loss'](layer(x), labels, groups, .4)
        torch.testing.assert_close(loss, expected); loss.backward(); grad = layer.weight.grad.clone()
        layer.zero_grad()
        for i in range(2):
            local, _ = ns['fixed_pair_loss'](layer(x[i:i+1]), labels[i:i+1], groups[i:i+1], .4)
            (local/2).backward()
        torch.testing.assert_close(layer.weight.grad, grad)

    def test_parser_no_fallback_and_evidence_does_not_change_metric_policy(self):
        ns = load(); rows, sup = synthetic_rows(ns)
        prefix = ns['format_aux'](sup[0]['supervision']); gold = rows[0]['gold']
        valid = prefix+'\n<LABELS>\n'+gold
        self.assertEqual(ns['extract_final_labels'](valid), gold)
        spaced = gold.replace('=', ' : ').replace(' ', '  ').lower()
        self.assertEqual(ns['extract_final_labels'](prefix+'\n<LABELS>\n'+spaced), gold)
        for bad in [gold, prefix, valid+'\nextra', valid+'\n<LABELS>\n'+gold,
                    prefix+'\n<LABELS>\n'+' '.join(gold.split()[:-1])]:
            self.assertEqual(ns['extract_final_labels'](bad), '')
        # Content/layout of evidence is a diagnostic, not a new criterion in label PRF.
        self.assertEqual(ns['extract_final_labels']('bad evidence\n<LABELS>\n'+gold), gold)
        self.assertFalse(ns['evidence_layout_valid']('bad evidence\n<LABELS>\n'+gold))
        self.assertEqual(ns['score_predictions'](rows[:1], [gold])['f1_macro_class'], 1.)
        self.assertEqual(ns['score_predictions'](rows[:1], [''])['invalid_count'], 1)

    def test_free_running_generation_and_cap_reached_are_auditable(self):
        ns = load(); rows, sup = synthetic_rows(ns); tok = GenerationTokenizer()
        text = ns['format_aux'](sup[0]['supervision'])+'\n<LABELS>\n'+rows[0]['gold']
        ns['MAX_GENERATION_TOKENS'] = len(text)+1

        class Model:
            training = True
            device = torch.device('cpu')

            def eval(self): self.training = False
            def train(self): self.training = True
            def generate(self, input_ids, attention_mask, **kwargs):
                self.prompt = tok.decode(input_ids[0].tolist())
                self.settings = kwargs
                tail = torch.tensor([[ord(c) for c in text+tok.eos_token]]*len(input_ids))
                return torch.cat([input_ids, tail], 1)

        model = Model()
        result = ns['predict_labels'](model, tok, rows[:2], 'evidence_first')
        self.assertEqual(result, [r['gold'] for r in rows[:2]])
        self.assertNotIn(rows[0]['gold'], model.prompt)
        self.assertNotIn('attractive amber | Review 2:', model.prompt)
        self.assertEqual(tok.padding_side, 'right'); self.assertTrue(model.training)
        self.assertFalse(model.settings['do_sample'])
        self.assertEqual(ns['generation_summary'](rows[:2])['valid_final_label_count'], 2)
        ns['GENERATED_OUTPUTS'][rows[0]['sample_hash']] = {'raw_output': text[:80], 'generated_tokens': 80,
                                                         'generation_cap_reached': True}
        self.assertEqual(ns['generation_summary'](rows[:1])['generation_cap_reached_count'], 1)
        self.assertEqual(ns['extract_final_labels'](ns['generation_record'](rows[0])['raw_output']), '')

    def test_gold_ce_is_explicit_reviews_only_diagnostic(self):
        ns = load(); rows, _ = synthetic_rows(ns); tok = CharTokenizer()

        class Model:
            training = True
            device = torch.device('cpu')
            def eval(self): self.training = False
            def train(self): self.training = True
            def __call__(self, input_ids, attention_mask, labels):
                self.prompt = tok.decode(input_ids[0][labels[0].eq(-100)].tolist())
                return SimpleNamespace(loss=torch.tensor(2.))

        m = Model(); total, count = ns['gold_label_loss'](m, tok, rows[:1], 'evidence_first', return_counts=True)
        self.assertEqual(total, 2*count); self.assertNotIn('<LABELS>', m.prompt)
        self.assertNotIn(rows[0]['gold'], m.prompt); self.assertTrue(m.training)

    @unittest.skipUnless(TEACHER.exists(), 'Local Teacher unavailable')
    def test_real_teacher_selection_full_token_preflight_and_no_data_rewrite(self):
        ns = load(); tok = real_tokenizer(); prepared = {}
        for split, suffix in [('train', 'train'), ('val', 'validation'), ('test', 'test')]:
            csv = ROOT.parent/f'data/sudo/data/reviews/beer-com-reviews_{suffix}.csv'
            prepared[split] = [ns['make_row'](i, row) for i, row in enumerate(pd.read_csv(csv).to_dict('records'))]
        ns.update(prepared=prepared, TEACHER_FULL_PATH=str(TEACHER), EVIDENCE_PAIRS=900,
                  MAX_INPUT_TOKENS=2048, MAX_TRAIN_TOKENS=2560)
        import hashlib
        before = hashlib.sha256(TEACHER.read_bytes()).hexdigest()
        with contextlib.redirect_stdout(io.StringIO()):
            supervision = ns['import_full_rationales']()
            examples, info, _ = ns['build_evidence_first_examples'](supervision)
        self.assertEqual(len(supervision), 1802)
        self.assertEqual((info['selected_high_unique'], info['selected_low_unique']), (857, 43))
        self.assertLessEqual(info['evidence_balance']['max_gap_after'], .05+1e-9)
        encoded = [ns['tokenized_example'](tok, *ex) for ex in examples]
        for row in encoded:
            decoded = tok.decode([t for t, g in zip(row['input_ids'], row['group_ids']) if g == 1])
            self.assertNotIn('<LABELS>', decoded)
        for split in ['val', 'test']:
            ns['report_prompt_lengths']('V7 '+split, tok, prepared[split], task='evidence_first')
        target_max = max(x['label_token_count']+x['aux_token_count'] for x in encoded)
        self.assertLessEqual(target_max, ns['EVAL']['max_new_tokens'])
        self.assertEqual(hashlib.sha256(TEACHER.read_bytes()).hexdigest(), before)
        print('\nV7.1 real preflight:', len(encoded), 'records;', info['combined_target_count'],
              'evidence pairs; max input', max(x['labels'].count(-100) for x in encoded),
              'max target', target_max, 'max total', max(len(x['input_ids']) for x in encoded))


if __name__ == '__main__':
    unittest.main()
