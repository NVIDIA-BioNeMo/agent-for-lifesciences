#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare selected NIM cache mounts without changing existing owned data."""
import json
import subprocess
import sys


# Run on the Docker host's actual bind mount, including under Docker-outside-of-Docker.
CHECK_WRITABLE = """\
import os, tempfile
fd, path = tempfile.mkstemp(prefix='.aevom-write-test-', dir='/opt/nim/.cache')
os.close(fd)
os.unlink(path)
"""
PREPARE_EMPTY_ROOT = """\
import os
from pathlib import Path
path = Path('/opt/nim/.cache')
if path.stat().st_uid != 0 or any(path.iterdir()):
    raise SystemExit('Cache is not writable and is not an empty root-owned directory')
os.chown(path, 1000, 1000)
"""


def main(command):
    config = json.loads(subprocess.check_output(command + ['config', '--format', 'json'], text=True))
    for name in ('rfd4-proteina', 'boltz2', 'openfold3', 'msa-search'):
        service = config.get('services', {}).get(name)
        if not service:
            continue
        if not service.get('environment', {}).get('NGC_API_KEY'):
            raise RuntimeError('Set NGC_API_KEY for predictor model downloads.')
        if name == 'rfd4-proteina':
            continue
        run = command + ['run', '--rm', '--no-deps', '--entrypoint', 'python']
        probe = subprocess.run(run + [name, '-c', CHECK_WRITABLE], capture_output=True, text=True)
        if probe.returncode:
            prepared = subprocess.run(
                run + ['--user', '0', name, '-c', PREPARE_EMPTY_ROOT],
                capture_output=True, text=True,
            )
            if prepared.returncode == 0:
                probe = subprocess.run(
                    run + [name, '-c', CHECK_WRITABLE], capture_output=True, text=True,
                )
            else:
                probe = prepared
            if probe.returncode:
                raise RuntimeError(f'{name} cache is not writable by the container user. Prepare a writable cache directory on the Docker host and retry.')
        print(f'{name}: persistent cache is writable.', flush=True)
    return 0


if __name__ == '__main__':
    command = sys.argv[1:]
    if command and command[0] == '--':
        command = command[1:]
    if not command:
        sys.exit('Usage: prepare-predictors.py -- docker compose [options]')
    try:
        sys.exit(main(command))
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f'Predictor preflight failed: {error}')
