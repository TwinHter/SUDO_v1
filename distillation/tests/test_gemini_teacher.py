"""Offline generation-only tests: no real key, network, GPU or content validator."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('gemini_teacher', ROOT / 'tools/generate_gemini_teacher.py')
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


def response(text='unvalidated free text', finish='STOP'):
    return dict(candidates=[dict(finishReason=finish, content={'parts': [{'text': text}]})],
                modelVersion='offline-test-version', usageMetadata={'promptTokenCount': 10})


class GeminiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.input = self.folder / 'input.jsonl'
        self.input.write_text(json.dumps(dict(id=123, review_1='amber beer', review_2='pale beer',
            gold_labels=dict(appearance='R1', aroma='MISSING', palate='MISSING', taste='SAME'))) + '\n')
        self.output = self.folder / 'output'

    def args(self, *extra):
        return g.parse_args(['--input', str(self.input), '--output', str(self.output),
                             '--rpm', '1000000000', *extra])

    def job(self, call, *extra):
        with patch.dict(os.environ, {'GEMINI_API_KEY': 'synthetic-test-key'}), contextlib.redirect_stdout(io.StringIO()):
            return g.run(self.args(*extra), call=call)

    def test_input_rows_hashes_match_manual_batches(self):
        self.assertEqual(g.load_rows(g.DEFAULT_INPUT)[:50],
                         g.load_rows(ROOT / 'experiments/chatgpt_teacher_batch1/batch1_input.jsonl'))

    def test_every_output_saved_once_without_validation_or_retry(self):
        calls = []
        def call(*args):
            calls.append(args[2])
            return response('not four aspect lines; longer or ungrounded is still saved', 'MAX_TOKENS')
        self.assertEqual(self.job(call), 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(calls[0]['contents']), 5)
        rows = g.read_jsonl(self.output / 'teacher_generated.jsonl')
        self.assertEqual(rows[0]['finish_reason'], 'MAX_TOKENS')
        self.assertNotIn('quality_status', rows[0])
        self.assertNotIn('rationale', rows[0])
        self.assertEqual(rows[0]['raw_output'], 'not four aspect lines; longer or ungrounded is still saved')
        self.job(lambda *a: self.fail('Saved ID must not be called again'))
        self.assertEqual(len(g.read_jsonl(self.output / 'raw_responses.jsonl')), 1)
        self.assertFalse((self.output / 'teacher_accepted.jsonl').exists())
        self.assertFalse((self.output / 'rejected.jsonl').exists())

    def test_quota_error_stops_and_can_resume(self):
        def quota(*args):
            raise HTTPError('https://example.invalid', 429, 'quota', {}, None)
        self.assertEqual(self.job(quota), 2)
        self.assertEqual(g.read_jsonl(self.output / 'teacher_generated.jsonl'), [])
        self.assertEqual(self.job(lambda *a: response()), 0)
        self.assertEqual(len(g.read_jsonl(self.output / 'teacher_generated.jsonl')), 1)

    def test_local_cap_and_signature_mismatch(self):
        self.job(lambda *a: response())
        with self.assertRaisesRegex(ValueError, 'another model/prompt/input/config'):
            self.job(lambda *a: self.fail(), '--model', 'other-model')
        # Simulate a previous API error so the pair is still pending, but cap is consumed.
        journal = self.output / 'raw_responses.jsonl'
        event = g.read_jsonl(journal)[0]
        event.pop('response')
        event['api_error'] = 'HTTP 429'
        journal.write_text(json.dumps(event) + '\n')
        self.assertEqual(self.job(lambda *a: self.fail(), '--daily-request-cap', '1'), 2)

    def test_dry_run_no_key_no_files(self):
        with patch.dict(os.environ, {}, clear=True), contextlib.redirect_stdout(io.StringIO()):
            g.run(self.args('--dry-run'), call=lambda *a: self.fail())
        self.assertFalse(self.output.exists())

    def test_key_file_environment_precedence_and_invalid_keys(self):
        keyfile = self.folder / '.env.gemini'
        keyfile.write_text('# local\nGEMINI_API_KEY="synthetic-file-key"\n')
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(g.read_api_key(keyfile), 'synthetic-file-key')
        with patch.dict(os.environ, {'GEMINI_API_KEY': 'synthetic-env-key'}):
            self.assertEqual(g.read_api_key(keyfile), 'synthetic-env-key')
        with patch.dict(os.environ, {}, clear=True):
            for text in ['GEMINI_API_KEY=\n', 'GEMINI_API_KEY=YOUR_API_KEY\n',
                         'GEMINI_API_KEY=secret\nOTHER=extra\n']:
                keyfile.write_text(text)
                with self.assertRaises(ValueError):
                    g.read_api_key(keyfile)

    def test_no_candidates_and_thought_parts_do_not_trigger_regeneration(self):
        self.job(lambda *a: {'candidates': [], 'promptFeedback': {'blockReason': 'SAFETY'}})
        row = g.read_jsonl(self.output / 'teacher_generated.jsonl')[0]
        self.assertEqual(row['raw_output'], '')
        self.assertIsNone(row['finish_reason'])
        r = response('final text')
        r['candidates'][0]['content']['parts'].insert(0, {'thought': True, 'text': 'analysis'})
        self.assertEqual(g.response_text(r)[0], 'final text')


if __name__ == '__main__':
    unittest.main()
