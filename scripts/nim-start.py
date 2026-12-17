#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Start selected NIMs and report only sanitized startup phases to Aevom."""
import json
import os
import shlex
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
STATUS_DIR = ROOT / '.build-stamps/nim-status'
KEYS = {'rfd4-proteina': 'rfd4', 'boltz2': 'boltz2', 'openfold3': 'openfold3', 'msa-search': 'msa-search'}
SERVICES = tuple(KEYS)

def write_status(service, phase):
    STATUS_DIR.mkdir(parents=True, exist_ok=True)
    target = STATUS_DIR / (KEYS[service] + '.json')
    temp = target.with_suffix(f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps({'phase': phase, 'updated': time.time()}))
    os.replace(temp, target)


def phase_from_logs(logs):
    """Classify recent lines; never publish raw logs, URLs, tokens or paths."""
    phase = 'starting'
    for line in logs.splitlines():
        line = line.lower()
        if any(x in line for x in ('starting nim inference server', 'materializing workspace',
                                    'loading openfold3 from local', 'processor built',
                                    'starting http inference server', 'worker for gpu',
                                    'model loaded', 'loading model', 'gpuserver is starting')):
            phase = 'loading'
        elif any(x in line for x in ('downloading file', 'downloading model file', 'download progress',
                                     'downloading artifact', 'downloading blob', 'downloaded filename', 'fetching filemap')):
            phase = 'download'
        elif any(x in line for x in ('downloading manifest profile', 'extracting', 'indexing database')):
            phase = 'model'
        elif 'found in cache' in line or 'using cached copy' in line:
            phase = 'model'
    return phase


def selected_config(command):
    config = json.loads(subprocess.check_output(command + ['config', '--format', 'json'], text=True))
    services = {name: config['services'][name] for name in SERVICES if name in config['services']}
    for name, config in services.items():
        if not config.get('environment', {}).get('NGC_API_KEY'):
            raise RuntimeError(f'Set NGC_API_KEY for {name} model downloads.')
    return services



# NIM 3.0.0 profile estimates in decimal GB; profile IDs change with releases.
MSA_PROFILES = {
    '029cf32ae4c55071a6164ae4d0db24d2de89a4c8629449c3da8f4dd737df2662': 500,
    'd162e718a3ae5835c73cf3bff52166b3e095e29c7fd30605debf8280159beab2': 700,
    'ec07cc00ef6a1312066f94f29d33b121d71e6572c6ed1d1f4385f3b7b1879848': 1200,
    '5cd29d2ee35b65b24a7b6e04905be2f6970896a641d991d4a0a68db42591c69f': 1300,
    'a60d3de82ada0810080d4d8acc500464faae466313cf39374033d7da5c3f9b00': 94,
    'ad5086cc67393792e71fa57444f13eaff8425658e8fb5feea07070ca3b2d34bb': 0.1,
}

# Inspect the actual bind mount on the Docker host; count each inode once.
DISK_PROBE = """\
import json, os
root = '/opt/nim/.cache'
seen = set()
size = 0
def onerror(error):
    raise error
for directory, dirs, files in os.walk(root, onerror=onerror):
    for name in files:
        stat = os.stat(os.path.join(directory, name), follow_symlinks=False)
        key = (stat.st_dev, stat.st_ino)
        if key not in seen:
            size += stat.st_blocks * 512
            seen.add(key)
fs = os.statvfs(root)
print(json.dumps({'free': fs.f_bavail * fs.f_frsize, 'cached': size}))
"""


def msa_preflight(service, command):
    """Check the Docker host's cache mount before downloading databases."""
    env = service.get('environment', {})
    profile = env.get('NIM_MODEL_PROFILE', '')
    skip = str(env.get('MSA_SEARCH_SKIP_DISK_CHECK', '0')).lower() in ('1', 'true', 'yes')
    estimate = MSA_PROFILES.get(profile) if service.get('image') == 'nvcr.io/nim/colabfold/msa-search:3.0.0' else None
    if estimate is None and not skip:
        raise RuntimeError('Unknown MSA image/profile storage requirement. Set MSA_SEARCH_SKIP_DISK_CHECK=1 after checking disk space.')
    if skip:
        print('Warning: MSA Search disk capacity check skipped.', flush=True)
    else:
        try:
            output = subprocess.check_output(command + ['run', '--rm', '--no-deps',
                '--entrypoint', 'python', 'msa-search', '-c', DISK_PROBE], text=True)
            disk = json.loads(output)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise RuntimeError('Cannot check the MSA cache on the Docker host; check the mount or set MSA_SEARCH_SKIP_DISK_CHECK=1.') from exc
        free, cached = disk['free'] / 1e9, disk['cached'] / 1e9
        print(f'MSA Search: profile ~{estimate:g} GB, cache filesystem {free:.0f} GB free, cache {cached:.0f} GB.', flush=True)
        if free + cached < estimate:
            raise RuntimeError('Insufficient space for the selected MSA profile. Choose a larger cache filesystem or set MSA_SEARCH_SKIP_DISK_CHECK=1 to bypass.')
        print('Cache size is an estimate and may include files from other profiles; allow additional headroom.', flush=True)
    if (os.cpu_count() or 0) < 24:
        print('Warning: NVIDIA lists 24 CPU cores as the general MSA Search minimum.', flush=True)
    try:
        meminfo = Path('/proc/meminfo').read_text().splitlines()
        memory_kb = int(next(line for line in meminfo if line.startswith('MemTotal:')).split()[1])
        if memory_kb < 64 * 1000 * 1000:
            print('Warning: NVIDIA lists 64 GB RAM as the general MSA Search minimum.', flush=True)
    except (OSError, ValueError, StopIteration):
        print('Warning: could not check system memory for MSA Search.', flush=True)
    try:
        rows = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,name,memory.total,memory.free', '--format=csv,noheader,nounits'],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).splitlines()
        devices = service.get('deploy', {}).get('resources', {}).get('reservations', {}).get('devices', [])
        selected = str((devices[0].get('device_ids') or ['0'])[0]) if devices else '0'
        match = next((row.split(',') for row in rows if row.split(',')[0].strip() == selected), None)
        if match and len(match) >= 4:
            name, total, free = match[1].strip(), float(match[2]), float(match[3])
            print(f'MSA Search GPU: {name}, {free / 1024:.1f} GiB free of {total / 1024:.1f} GiB.', flush=True)
            if total < 48e9 / (1024 * 1024):
                print('Warning: NVIDIA lists 48 GB GPU memory minimum; support also depends on GPU model.', flush=True)
            if free < 48e9 / (1024 * 1024):
                print('Warning: GPU has less than 48 GB currently free; other workloads may affect startup.', flush=True)
        else:
            print('Warning: could not identify the selected MSA Search GPU; check device selection and memory.', flush=True)
    except (OSError, ValueError, subprocess.SubprocessError):
        print('Warning: could not inspect MSA Search GPU memory; check NVIDIA GPU availability.', flush=True)


def warn_shared_gpus(services):
    assignments = {}
    for name, service in services.items():
        devices = service.get('deploy', {}).get('resources', {}).get('reservations', {}).get('devices', [])
        for device in devices:
            for gpu in device.get('device_ids') or []:
                assignments.setdefault(str(gpu), []).append(name)
    for gpu, names in assignments.items():
        if len(names) > 1:
            print(f"Warning: GPU {gpu} is shared by {', '.join(names)}; check available memory.", flush=True)
    if 'msa-search' in services:
        print('GPU-enabled Aevom services may also share these devices.', flush=True)

def observe(services, command):
    """Publish fixed UI phases while Compose owns the terminal progress display."""
    for name in services:
        try:
            cid = subprocess.check_output(command + ['ps', '-a', '-q', name], text=True, timeout=3,
                                          stderr=subprocess.DEVNULL).strip()
            if not cid:
                write_status(name, 'starting')
                continue
            state = json.loads(subprocess.check_output(
                ['docker', 'inspect', '--format', '{{json .State}}', cid], text=True, timeout=3,
                stderr=subprocess.DEVNULL,
            ))
            if state.get('Status') in ('exited', 'dead', 'restarting'):
                phase = 'failed'
            elif state.get('Health', {}).get('Status') == 'healthy':
                phase = 'ready'
            elif state.get('Health', {}).get('Status') == 'unhealthy':
                phase = 'unhealthy'
            else:
                logs = subprocess.run(['docker', 'logs', '--tail', '200', cid],
                                      capture_output=True, text=True, timeout=3)
                phase = phase_from_logs(logs.stdout + '\n' + logs.stderr)
            write_status(name, phase)
        except (OSError, ValueError, subprocess.SubprocessError):
            # Compose may still be creating the container or Docker may briefly
            # be unavailable; retry on the next poll without exposing logs.
            write_status(name, 'starting')


def watch(services, command, stop):
    while not stop.is_set():
        observe(services, command)
        stop.wait(5)


def main(mode, command):
    services = selected_config(command)
    if not services:
        return 0
    if mode == 'init':
        for name in services:
            write_status(name, 'waiting')
        # Image pulls happen in the terminal before Aevom starts.
        for name, service in services.items():
            exists = subprocess.run(['docker', 'image', 'inspect', service['image']],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
            if not exists:
                print(f'{name}: pulling container image…', flush=True)
                subprocess.run(command + ['pull', name], check=True)
        warn_shared_gpus(services)
        subprocess.run([sys.executable, str(ROOT / 'scripts/prepare-predictors.py'), '--', *command], check=True)
        if 'msa-search' in services:
            msa_preflight(services['msa-search'], command)
        return 0

    timeout = int(os.getenv('NIM_STARTUP_TIMEOUT', '21600' if 'msa-search' in services else '7200'))
    if timeout <= 0:
        raise ValueError('NIM_STARTUP_TIMEOUT must be a positive number of seconds.')
    for name in services:
        write_status(name, 'starting')
    up_command = command + ['up', '-d', '--wait', '--wait-timeout', str(timeout)]
    print(shlex.join(up_command), flush=True)
    stop = threading.Event()
    watcher = threading.Thread(target=watch, args=(services, command, stop), daemon=True)
    watcher.start()
    try:
        # Inherit the terminal streams: Compose renders all services together.
        result = subprocess.run(up_command, check=False)
    except (OSError, subprocess.SubprocessError):
        for name in services:
            write_status(name, 'failed')
        raise
    finally:
        stop.set()
        watcher.join()
    if result.returncode:
        observe(services, command)
        for name in services:
            status_path = STATUS_DIR / (KEYS[name] + '.json')
            try:
                phase = json.loads(status_path.read_text())['phase']
            except (OSError, ValueError, KeyError):
                phase = 'failed'
            if phase != 'ready':
                write_status(name, 'failed')
        return result.returncode
    for name in services:
        write_status(name, 'ready')
    return 0


if __name__ == '__main__':
    args = sys.argv[1:]
    mode = args.pop(0) if args else ''
    if args and args[0] == '--':
        args.pop(0)
    if mode not in ('init', 'start') or not args:
        sys.exit('Usage: nim-start.py {init|start} -- docker compose [options]')
    try:
        sys.exit(main(mode, args))
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f'NIM startup failed: {exc}')
