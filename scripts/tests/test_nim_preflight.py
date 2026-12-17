# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise shared NIM cache preparation and MSA disk preflight without Docker."""
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


start = load('nim_start_preflight', 'nim-start.py')
prepare = load('nim_prepare', 'prepare-predictors.py')


class CachePreparationTests(unittest.TestCase):
    def services(self):
        return {'services': {name: {'environment': {'NGC_API_KEY': 'key'}} for name in
                ('rfd4-proteina', 'boltz2', 'openfold3', 'msa-search')}}

    def test_existing_writable_caches_are_not_chowned(self):
        with patch.object(prepare.subprocess, 'check_output', return_value=json.dumps(self.services())), \
             patch.object(prepare.subprocess, 'run', return_value=Mock(returncode=0)) as run:
            self.assertEqual(prepare.main(['docker', 'compose']), 0)
        self.assertEqual(run.call_count, 3)  # RFD4 manages its cache itself
        assert all('--user' not in call.args[0] for call in run.call_args_list)

    def test_nonwritable_cache_is_prepared_only_if_empty_and_root_owned(self):
        config = {'services': {'boltz2': {'environment': {'NGC_API_KEY': 'key'}}}}
        with patch.object(prepare.subprocess, 'check_output', return_value=json.dumps(config)), \
             patch.object(prepare.subprocess, 'run', side_effect=[Mock(returncode=1), Mock(returncode=0), Mock(returncode=0)]) as run:
            self.assertEqual(prepare.main(['docker', 'compose']), 0)
        assert '--user' in run.call_args_list[1].args[0]
        assert 'not an empty root-owned directory' in prepare.PREPARE_EMPTY_ROOT

    def test_denied_cache_is_reported_without_further_mutation(self):
        config = {'services': {'msa-search': {'environment': {'NGC_API_KEY': 'key'}}}}
        with patch.object(prepare.subprocess, 'check_output', return_value=json.dumps(config)), \
             patch.object(prepare.subprocess, 'run', side_effect=[Mock(returncode=1), Mock(returncode=1)]) as run:
            with self.assertRaisesRegex(RuntimeError, 'not writable'):
                prepare.main(['docker', 'compose'])
        self.assertEqual(run.call_count, 2)


class MsaDiskPreflightTests(unittest.TestCase):
    def service(self, profile=None):
        return {'image': 'nvcr.io/nim/colabfold/msa-search:3.0.0',
                'environment': {'NIM_MODEL_PROFILE': profile or next(iter(start.MSA_PROFILES))}}

    def test_cold_cache_without_space_fails_before_download(self):
        with patch.object(start.subprocess, 'check_output', return_value=json.dumps({'free': 1e9, 'cached': 0})):
            with self.assertRaisesRegex(RuntimeError, 'Insufficient space'):
                start.msa_preflight(self.service(), ['docker', 'compose'])

    def test_unknown_profile_needs_explicit_override(self):
        service = self.service('unknown')
        with self.assertRaisesRegex(RuntimeError, 'Unknown MSA'):
            start.msa_preflight(service, ['docker', 'compose'])
        service['environment']['MSA_SEARCH_SKIP_DISK_CHECK'] = '1'
        with patch.object(start.subprocess, 'check_output', side_effect=OSError), \
             patch.object(start.os, 'cpu_count', return_value=24):
            start.msa_preflight(service, ['docker', 'compose'])

    def test_warm_cache_counts_towards_profile_size(self):
        with patch.object(start.subprocess, 'check_output', side_effect=[
                json.dumps({'free': 10e9, 'cached': 500e9}), OSError]), \
             patch.object(start.os, 'cpu_count', return_value=24):
            start.msa_preflight(self.service(), ['docker', 'compose'])


if __name__ == '__main__':
    unittest.main()
