import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
spec = importlib.util.spec_from_file_location('gemini_job', TOOLS / 'run_gemini_job.py')
job = importlib.util.module_from_spec(spec)
spec.loader.exec_module(job)


class CronTests(unittest.TestCase):
    def test_failure_classification(self):
        for status in (400, 401, 403, 404, 429):
            self.assertIsNotNone(job.stop_reason([{'http_status': status}]))
        for event in ({'http_status': 503}, {'api_error': 'TimeoutError'}, {'response': {}}):
            self.assertIsNone(job.stop_reason([event]))

    def test_stopped_job_makes_no_api_call(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / 'summary.json').write_text('{}')
            (folder / '.job-stopped.json').write_text('{"reason":"quota"}')
            with patch.object(sys, 'argv', ['job', '--output', temp]), patch.object(job.teacher, 'run') as run:
                self.assertEqual(job.main(), 0)
                run.assert_not_called()

    def test_resume_does_not_call_api(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / 'summary.json').write_text('{}')
            marker = folder / '.job-stopped.json'
            marker.write_text('{}')
            with patch.object(sys, 'argv', ['job', '--output', temp, '--resume']), patch.object(job.teacher, 'run') as run:
                self.assertEqual(job.main(), 0)
                self.assertFalse(marker.exists())
                run.assert_not_called()

    def test_completion_disables_future_calls(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / 'summary.json').write_text(json.dumps({'generated': 20, 'total_input': 3320}))
            (folder / 'raw_responses.jsonl').write_text('{"response":{}}\n')
            with patch.object(sys, 'argv', ['job', '--output', temp]), patch.object(job.teacher, 'run', return_value=0):
                self.assertEqual(job.main(), 0)
            self.assertTrue((folder / '.job-stopped.json').exists())


if __name__ == '__main__':
    unittest.main()
