"""CPU regression tests for the single-generation Teacher and Student import."""
import ast
import contextlib
import copy
import io
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

DISTILL = Path(__file__).resolve().parents[1]


def notebook_functions(filename, names, namespace):
    notebook = json.loads((DISTILL / filename).read_text())
    code = '\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code')
    functions = [f for f in ast.parse(code).body if isinstance(f, ast.FunctionDef) and f.name in names]
    assert {f.name for f in functions} == set(names)
    for f in functions:
        f.decorator_list = []
    exec(compile(ast.Module(body=functions, type_ignores=[]), filename, 'exec'), namespace)
    return namespace


class TeacherTests(unittest.TestCase):
    def setUp(self):
        self.ns = notebook_functions('experiments/training/SUDO_Teacher_Legacy.ipynb',
            ['numeric_gold', 'shorten_review', 'gold_label_map',
             'inferred_rationale_conclusion', 'rationale_problem', 'parse_rationales',
             'read_jsonl', 'teacher_worker_main'],
            {'re': re, 'json': json, 'math': math, 'MAX_REVIEW_CHARS': None,
             'MAX_RATIONALE_WORDS': 14,
             'RATIONALE_LABEL_RE': re.compile(
                 r'(?<![A-Za-z0-9_])(R1|R2|SAME|MISSING)(?![A-Za-z0-9_])', re.I),
             'RATIONALE_CONCLUSION_RE': re.compile(
                 r'\b(?:better|best|preferred|preferable|preference|equal|equally|same|superior|inferior|wins?|winner|advantage|outperforms?|stronger|weaker)\b', re.I)})
        self.aspects = ['appearance', 'aroma', 'palate', 'taste']
        self.row = {'id': 0, 'reviewText_1': 'Golden head. Fresh nose. Smooth body. Sweet flavor.',
                    'reviewText_2': 'Pale head. Weak nose. Thin body. Bitter flavor.',
                    **{a: 1 for a in self.aspects}, 'sample_hash': 'test',
                    'gold': 'appearance=R1 aroma=R1 palate=R1 taste=R1'}
        self.row['input'] = 'Review 1:\n' + self.row['reviewText_1'] + '\n\nReview 2:\n' + self.row['reviewText_2']
        self.req = {'id': 0, 'sample_hash': 'test', 'prompt_hash': 'prompt',
                    'row': self.row, 'aspects': self.aspects, 'request_key': None, 'prompt': self.row['input']}
        self.rationales = {a: 'Review 1 has explicit aspect evidence compared with Review 2.' for a in self.aspects}
        self.raw = '\n'.join(f'{a}: {v}' for a, v in self.rationales.items())

    def test_full_review_is_preserved(self):
        text = 'start' + 'EVIDENCE IN THE MIDDLE' * 100 + 'end'
        self.assertEqual(self.ns['shorten_review'](text), text)

    def test_explicit_character_cap_still_works(self):
        self.ns['MAX_REVIEW_CHARS'] = 800
        self.assertEqual(len(self.ns['shorten_review']('x' * 1000)), 799)

    def test_valid_four_lines(self):
        self.assertEqual(self.ns['parse_rationales'](self.raw, self.aspects), self.rationales)

    def test_cut_last_sentence_is_rejected(self):
        self.assertIsNone(self.ns['parse_rationales'](self.raw[:-1], self.aspects))

    def test_extra_lines_and_wrong_order_are_rejected(self):
        self.assertIsNone(self.ns['parse_rationales'](self.raw + '\nextra commentary', self.aspects))
        self.assertIsNone(self.ns['parse_rationales']('\n'.join(reversed(self.raw.splitlines())), self.aspects))

    def test_hard_mode_accepts_only_requested_aspects(self):
        self.assertEqual(self.ns['parse_rationales']('palate: Explicit body evidence is present.', ['palate']),
                         {'palate': 'Explicit body evidence is present.'})
        self.assertIsNone(self.ns['parse_rationales'](self.raw, ['palate']))

    def test_rationale_must_be_under_fifteen_words(self):
        sentence = 'One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen.'
        raw = '\n'.join(f'{aspect}: {sentence}' for aspect in self.aspects)
        self.assertIsNone(self.ns['parse_rationales'](raw, self.aspects))

    def test_label_and_comparative_conclusion_are_rejected(self):
        for sentence in ['R1 has clearer evidence.', 'Review 1 is better for appearance.']:
            raw = '\n'.join(f'{aspect}: {sentence}' for aspect in self.aspects)
            self.assertIsNone(self.ns['parse_rationales'](raw, self.aspects, self.row['gold']))

    def test_wrong_conclusion_is_detected_deterministically(self):
        problem = self.ns['rationale_problem'](
            'Review 2 is preferred for its persistent foam.', 'R1'
        )
        self.assertIn('contradicts gold', problem)
        numeric_problem = self.ns['rationale_problem'](
            'Review 1 is preferred for its persistent foam.', '-1'
        )
        self.assertIn('contradicts gold R2', numeric_problem)

    def generation(self, text, finish='eos'):
        return text, .1, 100, {'input_tokens': 500, 'output_tokens': 100, 'finish_reason': finish}

    def run_worker(self, responses, retries=1):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            inp, out = base / 'requests.jsonl', base / 'teacher_test.jsonl'
            inp.write_text(json.dumps(self.req) + '\n')
            responses = iter(responses); self.calls = []
            def generate(*args, **kwargs):
                self.calls.append((args, kwargs)); return next(responses)
            self.ns.update({'os': os, 'Path': Path, 'time': __import__('time'),
                'gc': __import__('gc'), 'np': SimpleNamespace(mean=lambda x: sum(x)/len(x)), 'random': random,
                'MODE': 'full', 'ACTIVE_LABEL_FORMAT': 'semantic', 'TEACHER_MODEL': 'fake',
                'RATIONALE_CONTRACT': 'aspect_specific_v4', 'QUANT_4BIT': True,
                'MAX_RATIONALE_WORDS': 14,
                'RETRIES': retries, 'SEED': 42, 'PRINT_SAMPLES': 0,
                'TEACHER_FULL_SYSTEM': 'generate', 'TEACHER_HARD_SYSTEM': 'hard generate',
                'torch': SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None,
                    reset_peak_memory_stats=lambda: None, empty_cache=lambda: None)),
                'load_teacher': lambda: ('fake-model', 'fake-tokenizer', True),
                'generate_one': generate, 'active_start_from': lambda: None, 'cpu_rss_gb': lambda: 1.,
                'gpu_metrics': lambda: {'gpu_peak_allocated_gb': 1., 'gpu_peak_reserved_gb': 1., 'cpu_rss_gb': 1.}})
            env = {'SUDO_GPU_ID': '0', 'SUDO_SHARD_INPUT': str(inp), 'SUDO_SHARD_OUTPUT': str(out),
                   'SUDO_SHARD_STATUS': str(base/'status.txt'), 'SUDO_SHARD_METRICS': str(base/'metrics.json')}
            with patch.dict(os.environ, env), contextlib.redirect_stdout(io.StringIO()):
                self.ns['teacher_worker_main']()
            accepted = [json.loads(l) for l in out.read_text().splitlines()]
            rejected = [json.loads(l) for l in (base/'quality_review_teacher_test.jsonl').read_text().splitlines()]
            return accepted, rejected

    def test_one_generation_per_valid_sample_and_no_verifier_metadata(self):
        accepted, rejected = self.run_worker([self.generation(self.raw)], retries=2)
        self.assertEqual(len(self.calls), 1); self.assertEqual(len(accepted), 1); self.assertFalse(rejected)
        self.assertEqual(accepted[0]['quality_check'], 'format_eos_evidence_v2')
        self.assertNotIn('quality_verification', accepted[0])
        self.assertEqual(accepted[0]['generated_tokens'], 100)

    def test_token_budget_stop_is_rejected(self):
        accepted, rejected = self.run_worker([self.generation(self.raw, 'length')])
        self.assertFalse(accepted); self.assertEqual(len(rejected), 1)

    def test_unsupported_is_not_a_training_target(self):
        why = copy.deepcopy(self.rationales); why['palate'] = 'UNSUPPORTED: Gold conflicts with evidence.'
        raw = '\n'.join(f'{a}: {v}' for a, v in why.items())
        accepted, rejected = self.run_worker([self.generation(raw)], retries=2)
        self.assertFalse(accepted); self.assertEqual(len(rejected), 1); self.assertEqual(len(self.calls), 1)

    def test_retry_only_after_format_or_eos_failure(self):
        accepted, rejected = self.run_worker([self.generation(self.raw, 'length'), self.generation(self.raw)], retries=2)
        self.assertEqual(len(accepted), 1); self.assertFalse(rejected); self.assertEqual(len(self.calls), 2)
        self.assertIn('did not reach EOS', self.calls[1][0][3])

    def test_teacher_input_overflow_is_rejected_without_truncation(self):
        ns = notebook_functions('experiments/training/SUDO_Teacher_Legacy.ipynb', ['tokenize_teacher_prompt'],
             {'MAX_INPUT_TOKENS': 4096, 'full_chat_prompt': lambda *args: 'full prompt'})
        class Tokenizer:
            size = 2400
            def __call__(self, text, **kwargs):
                self.kwargs = kwargs
                return {'input_ids': SimpleNamespace(shape=(1, self.size))}
        tok = Tokenizer()
        self.assertEqual(ns['tokenize_teacher_prompt'](tok, True, 'input')['input_ids'].shape[-1], 2400)
        self.assertFalse(tok.kwargs['truncation']); tok.size = 4097
        with self.assertRaises(ValueError):ns['tokenize_teacher_prompt'](tok, True, 'input')

    def test_student_imports_valid_output_without_audit(self):
        accepted, _ = self.run_worker([self.generation(self.raw)])
        ns = notebook_functions('experiments/training/SUDO_Student_Legacy.ipynb',
            ['gold_label_map', 'inferred_rationale_conclusion', 'rationale_problem',
             'teacher_record_problem', 'accepted_teacher_record'],
            {'re': re, 'RATIONALE_CONTRACT': 'aspect_specific_v4',
             'ACTIVE_LABEL_FORMAT': 'semantic', 'MAX_RATIONALE_WORDS': 14,
             'RATIONALE_LABEL_RE': self.ns['RATIONALE_LABEL_RE'],
             'RATIONALE_CONCLUSION_RE': self.ns['RATIONALE_CONCLUSION_RE']})
        self.assertTrue(ns['accepted_teacher_record'](accepted[0], self.row, self.aspects))
        for key, value in [('finish_reason', 'length'), ('quality_status', 'needs_review'),
                           ('sample_hash', 'different'), ('rationale_contract', 'aspect_specific_v3')]:
            bad = copy.deepcopy(accepted[0]); bad[key] = value
            self.assertFalse(ns['accepted_teacher_record'](bad, self.row, self.aspects))
        bad = copy.deepcopy(accepted[0]); bad['rationale']['palate'] = 'UNSUPPORTED: No evidence.'
        self.assertFalse(ns['accepted_teacher_record'](bad, self.row, self.aspects))

    def test_no_audit_call_or_config_remains_in_teacher_code(self):
        n = json.loads((DISTILL/'experiments/training/SUDO_Teacher_Legacy.ipynb').read_text())
        code = '\n'.join(''.join(c['source']) for c in n['cells'] if c['cell_type'] == 'code')
        for token in ['TEACHER_VERIFY_SYSTEM', 'VERIFY_MAX_NEW_TOKENS', 'verification_user', 'validate_verification']:
            self.assertNotIn(token, code)


if __name__ == '__main__':
    unittest.main()
