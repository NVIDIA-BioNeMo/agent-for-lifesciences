# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Readiness and progress checks without pulling images or starting containers."""
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('nim_start', ROOT / 'scripts/nim-start.py')
start = importlib.util.module_from_spec(spec)
spec.loader.exec_module(start)


class NIMStartupTests(unittest.TestCase):
    def test_log_phases_never_include_log_contents(self):
        self.assertEqual(start.phase_from_logs('Downloading manifest profile: secret'), 'model')
        self.assertEqual(start.phase_from_logs('Downloading file: secret'), 'download')
        self.assertEqual(start.phase_from_logs('Downloading file\nStarting NIM inference server'), 'loading')
        self.assertEqual(start.phase_from_logs('sensitive token'), 'starting')

    def test_compose_owns_progress_while_reporter_updates_ui(self):
        import tempfile
        command = ['docker', 'compose']
        def output(args, **kwargs):
            if args[:2] == ['docker', 'inspect']:
                return json.dumps({'Status': 'running', 'Health': {'Status': 'starting'}})
            return 'container-id'
        def run(args, **kwargs):
            if args[:2] == ['docker', 'logs']:
                return Mock(returncode=0, stdout='Downloading file: secret', stderr='')
            self.assertEqual(args, command + ['up', '-d', '--wait', '--wait-timeout', '7200'])
            self.assertNotIn('capture_output', kwargs)
            return Mock(returncode=0)
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(start, 'STATUS_DIR', Path(tmp)), \
             patch.object(start, 'selected_config', return_value={'openfold3': {}}), \
             patch.object(start.subprocess, 'check_output', side_effect=output), \
             patch.object(start.subprocess, 'run', side_effect=run), \
             patch.dict('os.environ', {'NIM_STARTUP_TIMEOUT': '7200'}), \
             patch('builtins.print') as log:
            start.observe({'openfold3': {}}, command)
            record = json.loads((Path(tmp) / 'openfold3.json').read_text())
            self.assertEqual(record['phase'], 'download')
            self.assertNotIn('secret', str(record))
            self.assertEqual(start.main('start', command), 0)
            self.assertEqual(json.loads((Path(tmp) / 'openfold3.json').read_text())['phase'], 'ready')
            self.assertEqual(log.call_count, 1)  # command only; Compose owns progress

    def test_compose_failure_records_failure(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(start, 'STATUS_DIR', Path(tmp)), \
             patch.object(start, 'selected_config', return_value={'openfold3': {}}), \
             patch.object(start, 'observe'), \
             patch.object(start.subprocess, 'run', return_value=Mock(returncode=1)), \
             patch('builtins.print'):
            self.assertEqual(start.main('start', ['docker', 'compose']), 1)
            self.assertEqual(json.loads((Path(tmp) / 'openfold3.json').read_text())['phase'], 'failed')

    def test_compose_health_checks_require_explicit_readiness(self):
        command = ['docker', 'compose', '--env-file', '/dev/null', '-f', 'docker-compose.yml',
                   '-f', 'docker-compose.nims.yml', '--profile', 'rfd4', '--profile', 'boltz2',
                   '--profile', 'openfold3', 'config', '--format', 'json']
        try:
            config = json.loads(subprocess.check_output(command, cwd=ROOT, text=True))
        except FileNotFoundError:
            self.skipTest('Docker Compose is unavailable')
        for name in ('rfd4-proteina', 'boltz2', 'openfold3'):
            code = config['services'][name]['healthcheck']['test'][-1]
            for body, ready in [(True, True), (False, False), ({'status': 'ready'}, True),
                                ({'status': 'starting'}, False), ({}, False)]:
                with self.subTest(service=name, body=body):
                    with patch('urllib.request.urlopen', return_value=io.BytesIO(json.dumps(body).encode())):
                        if ready:
                            exec(code, {})
                        else:
                            with self.assertRaises(AssertionError):
                                exec(code, {})


    def test_msa_health_uses_http_readiness(self):
        command = ['docker', 'compose', '--env-file', '/dev/null', '-f', 'docker-compose.yml',
                   '-f', 'docker-compose.nims.yml', '--profile', 'msa-search', 'config', '--format', 'json']
        try:
            config = json.loads(subprocess.check_output(command, cwd=ROOT, text=True))
        except FileNotFoundError:
            self.skipTest('Docker Compose is unavailable')
        code = config['services']['msa-search']['healthcheck']['test'][-1]
        for body in ({'status': 'ready'}, {'object': 'health.response', 'message': 'ready'}):
            with patch('urllib.request.urlopen', return_value=io.BytesIO(json.dumps(body).encode())):
                exec(code, {})
        from urllib.error import HTTPError
        with patch('urllib.request.urlopen', side_effect=HTTPError('url', 503, 'not ready', {}, None)):
            with self.assertRaises(HTTPError):
                exec(code, {})


if __name__ == '__main__':
    unittest.main()
