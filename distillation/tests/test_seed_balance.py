"""CPU smoke tests for reproducibility, real Teacher validation and marginal selection."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

from distillation.experiments.resources.evidence_balance import balanced_evidence_ids
from distillation.experiments.resources.reproducibility import configure_reproducibility
from distillation.tests.test_student_v31 import ROOT, TEACHER, load_namespace


class SeedBalanceTests(unittest.TestCase):
    def test_cpu_rngs_and_hash_environment(self):
        prior = torch.are_deterministic_algorithms_enabled()
        warn = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            info = configure_reproducibility(123)
            first = (random.random(), np.random.rand(), torch.rand(3))
            configure_reproducibility(123)
            second = (random.random(), np.random.rand(), torch.rand(3))
            self.assertEqual(first[:2], second[:2])
            torch.testing.assert_close(first[2], second[2], rtol=0, atol=0)
            self.assertEqual(info['seed'], 123)
            self.assertFalse(info['bitwise_across_hardware_or_versions_guaranteed'])
            self.assertEqual(os.environ['CUBLAS_WORKSPACE_CONFIG'], ':4096:8')
            command = [sys.executable, '-c', "print(hash('SUDO reproducibility'))"]
            self.assertEqual(subprocess.check_output(command, env=os.environ.copy()),
                             subprocess.check_output(command, env=os.environ.copy()))
            with patch('torch.cuda.is_available', return_value=True), \
                 patch('torch.cuda.manual_seed') as cuda_one, \
                 patch('torch.cuda.manual_seed_all') as cuda_all:
                configure_reproducibility(123)
                cuda_one.assert_called_with(123)
                cuda_all.assert_called_with(123)
        finally:
            torch.use_deterministic_algorithms(prior, warn_only=warn)

    def test_all_maintained_notebooks_seed_and_compile_workers(self):
        import ast
        import re
        count = 0
        for path in (ROOT/'experiments/training').glob('*.ipynb'):
            if 'Legacy' in path.name:
                continue
            nb = json.loads(path.read_text())
            sources = [''.join(c.get('source', [])) for c in nb['cells'] if c['cell_type'] == 'code']
            if not any('configure_reproducibility(SEED)' in s for s in sources):
                continue
            count += 1
            roles = {}
            for source in sources:
                compile(source, str(path), 'exec')
                marker = re.search(r'remember_worker_cell\([\'"]([^\'"]+)[\'"]\)\s*$', source)
                if marker:
                    roles[marker.group(1)] = source[:marker.start()]
                if 'args=TrainingArguments(' in source:
                    self.assertIn('seed=SEED,data_seed=SEED', source)
            self.assertIn("os.environ['PYTHONHASHSEED'] = str(SEED)", roles['settings'])
            self.assertIn("os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'", roles['settings'])
            for source in sources:
                for node in ast.parse(source).body:
                    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and
                            t.id in {'STUDENT_WORKER_ENTRY', 'TEACHER_WORKER_ENTRY'} for t in node.targets):
                        entry = ast.literal_eval(node.value)
                        compile('\n\n'.join(roles[r] for r in
                                ('settings', 'prompts', 'setup', 'data', 'metrics', 'student_functions') if r in roles)
                                + '\n' + entry, 'embedded-worker', 'exec')
        self.assertEqual(count, 21)

    def test_balance_reordered_input_quality_preference_and_no_duplicates(self):
        labels = ('R1', 'R2', 'SAME', 'MISSING')
        rows = [{'id': i, 'gold': ' '.join(f'{a}={labels[(i+j)%4]}' for j, a in enumerate(
                    ('appearance', 'aroma', 'palate', 'taste')))} for i in range(64)]
        candidates = {i: {'priority': 'low' if i % 4 == 0 else 'high'} for i in range(64)}
        ids, audit = balanced_evidence_ids(rows, candidates, 32, 42, max_gap=.03)
        again, _ = balanced_evidence_ids(list(reversed(rows)), dict(reversed(list(candidates.items()))),
                                         32, 42, max_gap=.03)
        self.assertEqual(ids, again)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), 32)
        self.assertEqual(sum(candidates[i]['priority'] == 'low' for i in ids), 8)
        self.assertLessEqual(audit['max_gap_after'], .03)
        biased = {i: candidates[i] for i in candidates if i % 4 != 0}
        with self.assertRaisesRegex(ValueError, 'cannot satisfy'):
            balanced_evidence_ids(rows, biased, 32, 42, max_gap=.03, allow_smaller_quota=False)

    @unittest.skipUnless(TEACHER.exists(), 'Inference-only Teacher not available')
    def test_native_v3_validation_preserved_and_v4_checks_sources(self):
        import pandas as pd
        ns = load_namespace()
        rows = [ns['make_row'](i, row) for i, row in enumerate(pd.read_csv(
            ROOT.parent/'data/sudo/data/reviews/beer-com-reviews_train.csv').to_dict('records'))]
        ns['prepared'] = {'train': rows}
        ns.update(TEACHER_DATA_VERSION=3, MAX_EVIDENCE_WORDS=12,
                  TEACHER_FULL_PATH=str(ROOT/'results/teacher/teacher-qwen3-14b-v3-evidence-semantic-2026-09-30-complete-strict.jsonl'))
        ns['configure_student_prompts']()
        with contextlib.redirect_stdout(io.StringIO()):
            native = ns['import_full_rationales']()
        self.assertEqual(len(native), 1313)
        ns.update(TEACHER_DATA_VERSION=4, MAX_EVIDENCE_WORDS=14, TEACHER_FULL_PATH=str(TEACHER))
        ns['configure_student_prompts']()
        with TEACHER.open() as handle:
            rec = json.loads(next(handle))
        normalized, error = ns['validated_supervision'](rec, rows[rec['id']])
        self.assertIsNone(error)
        bad = copy.deepcopy(rec)
        bad['rationale']['appearance']['review_1'] = 'nonexistentzzzzz'
        self.assertIn('ungrounded', ns['validated_supervision'](bad, rows[rec['id']])[1])
        other = copy.deepcopy(rec)
        other['teacher_model'] = 'Qwen/Qwen3-14B'
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'mixed.jsonl'
            path.write_text(json.dumps(rec)+'\n'+json.dumps(other)+'\n')
            ns['TEACHER_FULL_PATH'] = str(path)
            with self.assertRaisesRegex(ValueError, 'Mixed Teacher model'):
                ns['import_full_rationales']()


if __name__ == '__main__':
    unittest.main()
