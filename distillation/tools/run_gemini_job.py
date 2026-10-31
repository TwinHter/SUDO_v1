#!/usr/bin/env python3
"""One cron tick. Resume raw Gemini generations; never edit evidence or print keys."""
import argparse
import fcntl
import json
from pathlib import Path

import generate_gemini_teacher as teacher


def stop_reason(events):
    if not events:
        return None
    last = events[-1]
    code = last.get('http_status')
    if code in (400, 401, 403, 404, 429):
        return f'HTTP {code}: key/access/config/quota requires review; automatic calls disabled.'
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=teacher.ROOT / 'distillation/results/teacher/gemini-flash-cap12-pilot20-2026-10-31')
    parser.add_argument('--limit', type=int, default=20, help='20=original pilot; 0=all input pairs')
    parser.add_argument('--status', action='store_true', help='Offline; no key read or API request')
    parser.add_argument('--resume', action='store_true', help='Clear stop marker after fixing key/quota/config; no API call')
    args = parser.parse_args()
    if args.limit < 0:
        parser.error('--limit must be nonnegative')
    output = args.output.resolve()
    if not (output / 'summary.json').is_file():
        parser.error('Use an existing generation output folder with summary.json')
    with (output / '.job.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Previous job still running; skipped.')
            return 0
        marker = output / '.job-stopped.json'
        if args.resume:
            marker.unlink(missing_ok=True)
            print('Stop marker cleared; next cron tick may resume.')
            return 0
        if marker.exists():
            print(marker.read_text())
            return 0
        if args.status:
            summary = json.loads((output / 'summary.json').read_text())
            print(json.dumps({k: summary.get(k) for k in ('generated', 'pending', 'api_attempts')}))
            return 0
        config = teacher.parse_args([
            '--model', 'gemini-3.8-flash', '--limit', str(args.limit),
            '--rpm', '2', '--daily-request-cap', '100', '--timeout', '120',
            '--output', str(output),
        ])
        try:
            code = teacher.run(config)
        except (ValueError, KeyError, FileNotFoundError, json.JSONDecodeError):
            teacher.atomic_json(marker, {'at': teacher.utc_now(), 'reason': 'Local key/input/config error; inspect locally before resuming.'})
            print('Stopped: local key/input/config error. No secret logged.')
            return 1
        reason = stop_reason(teacher.read_jsonl(output / 'raw_responses.jsonl'))
        if reason:
            teacher.atomic_json(marker, {'at': teacher.utc_now(), 'reason': reason})
            print(reason)
        else:
            summary = json.loads((output / 'summary.json').read_text())
            selected = min(args.limit, summary['total_input']) if args.limit else summary['total_input']
            if summary['generated'] >= selected:
                teacher.atomic_json(marker, {'at': teacher.utc_now(), 'reason': 'Requested generation scope completed.'})
                print('Completed requested scope; automatic calls disabled.')
        return code


if __name__ == '__main__':
    raise SystemExit(main())
