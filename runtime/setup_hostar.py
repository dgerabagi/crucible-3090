#!/usr/bin/env python3
'''Build and qualify the opt-in raw mapped-host TP2 all-reduce used by HOST_ALLREDUCE=raw.

build  compiles and probes the extension inside the pinned image with networking unshared and
       every NVIDIA device hidden; no GPU is touched.
smoke  runs the pinned two-GPU smoke on the selected idle RTX 3090 pair and writes a receipt.
'''

import argparse
import csv
import errno
import hashlib
import importlib.machinery
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time

from setup_vllm import IMAGE_COMMIT, IMAGE_PIN, PACKAGE, json_file, sha256, verify_bundle, write_json

HERE = Path(__file__).resolve().parent
SOURCE_DIR = HERE / 'hostar'
# Exact bytes of the qualified raw backend. See hostar/NOTICE for provenance and licenses.
SOURCES = {
    'hostar.py': '5eae6808066e9028a702562d1d3604068395d3bbb7af133bc4cccdf96a6fa558',
    'control.py': 'abf6156857caaa07098c6b0d5c9f92cabe7542791c8bb96edf2d87507fad6bec',
    'torch_gloo.py': '5d983d0054528d3312a3ccff5df42726addbfa1a84b948125aadca82980b9b72',
    'cuda_communicator.py': 'a39ac57d0f930a55923ef0b4211e14ada13ce25b7158a87da4abfb9b111b128a',
    'build_probe.py': '8efecd61c1a7c22c2bdb73435956ddd5085a1afa44668a384a65361a7d860316',
    'gpu_smoke.py': '9753221c74b7b77146d5db2b4c11f973c84de8487494f0d1ce4aa83590c6f008',
}
RUNTIME_MODULES = ('hostar.py', 'control.py', 'torch_gloo.py')
COMMUNICATOR = PACKAGE / 'distributed/device_communicators/cuda_communicator.py'
STOCK_COMMUNICATOR_SHA = 'f6e3f9c0fa2c4d63179feb8f6e5a606fd77306d7080dbe986cc23f8daffb46a2'
TORCH_VERSION = '2.14.0+cu132'
CUDA_VERSION = '13.2'
MODULE_DIR = '/run/hostar'
BUILD_DIR = '/run/hostar-build'
PROGRESS_DIR = '/run/hostar-progress'
# Reviewed raw defaults: 262144-byte cap, 4 CTAs, 256 threads. The integration has no
# low-latency, copy-engine or all-gather path; the extension compiler is capped at two jobs.
RAW_ENV = {
    'PYTHONPATH': MODULE_DIR, 'HOSTAR_BUILD_DIR': BUILD_DIR, 'MAX_JOBS': '2',
    'VLLM_HOST_ALLREDUCE': '1', 'VLLM_HOST_ALLREDUCE_MAX_BYTES': '262144',
    'VLLM_HOST_ALLREDUCE_BLOCKS': '4', 'VLLM_HOST_ALLREDUCE_THREADS': '256',
}
BUILD_ENV = {
    'PATH': '/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin',
    'LD_LIBRARY_PATH': '/run/host-driver:/usr/local/cuda/lib64', 'CUDA_HOME': '/usr/local/cuda',
    'HOME': '/run/hostar-home', 'USER': 'vllm', 'LOGNAME': 'vllm', 'LANG': 'C.UTF-8', 'TERM': 'dumb',
    'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1',
    'TORCH_CUDA_ARCH_LIST': '8.6', 'CUDA_VISIBLE_DEVICES': '',
    'PYTHONPATH': MODULE_DIR, 'HOSTAR_BUILD_DIR': BUILD_DIR, 'MAX_JOBS': '2',
}
# Files the JIT loader or ninja may touch on a no-op load. Every other build file is pinned
# read-only at load time, so an attempted rebuild fails instead of compiling silently.
MUTABLE = {'lock', '.ninja_log', '.ninja_deps'}
NAME = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.+-]{0,127}')
MAX_BUILD_FILES = 32
PROBE_TIMEOUT = 1800
SMOKE_TIMEOUT = 330
RELEASE_TIMEOUT = 30
# Every nvidia-smi query is bounded; a failed or timed-out query never counts as idle or released.
QUERY_TIMEOUT = 20
SMOKE_PHASES = {
    (None, 'passed'),
    (0, 'graph_replay_passed'), (1, 'graph_replay_passed'),
    (0, 'one_rank_constructor_failure_nccl_passed'), (1, 'one_rank_constructor_failure_nccl_passed'),
}
CONTROL_DEVICES = ('/dev/nvidiactl', '/dev/nvidia-uvm', '/dev/nvidia-uvm-tools')
GPU_UUID = re.compile(r'GPU-[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}')
DRIVER_VERSION = re.compile(r'[0-9]{2,4}(?:[.][0-9]{1,3}){1,2}')


def identity():
    return {'format': 1, 'image_pin': IMAGE_PIN, 'image_commit': IMAGE_COMMIT, 'torch': TORCH_VERSION,
            'cuda': CUDA_VERSION, 'stock_communicator_sha256': STOCK_COMMUNICATOR_SHA,
            'sources': dict(SOURCES), 'raw_env': dict(RAW_ENV)}


def version_dir(cache):
    data = json.dumps(identity(), sort_keys=True).encode('ascii')
    return cache / 'hostar' / f'v1-{hashlib.sha256(data).hexdigest()[:16]}'


def regular_file(path):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f'Expected a regular file, not a link or special file: {path}')
    return path


def plain_dir(path):
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise ValueError(f'Expected a directory, not a link or file: {path}')
    return path


def verify_sources(source_dir=SOURCE_DIR):
    plain_dir(source_dir)
    for name, expected in SOURCES.items():
        if sha256(regular_file(source_dir / name)) != expected:
            raise ValueError(f'hostAR source differs from its pinned bytes: {name}')
    return source_dir


def verify_stock(bundle):
    if sha256(regular_file(bundle / 'rootfs' / COMMUNICATOR)) != STOCK_COMMUNICATOR_SHA:
        raise ValueError('The image communicator differs from the pinned stock file.')


def build_files(build):
    plain_dir(build)
    files = {}
    with os.scandir(build) as entries:
        for entry in entries:
            if entry.name in MUTABLE and entry.is_file(follow_symlinks=False):
                continue
            if not (NAME.fullmatch(entry.name) and entry.is_file(follow_symlinks=False)):
                raise ValueError(f'Unexpected entry in the hostAR build directory: {entry.name}')
            files[entry.name] = sha256(Path(entry.path))
    if not files or len(files) > MAX_BUILD_FILES:
        raise ValueError('Unexpected hostAR build directory size.')
    return dict(sorted(files.items()))


def check_probe(probe, mode, files):
    name = str(probe.get('module', '')).rsplit('/', 1)[-1]
    expected = {
        'mode': mode, 'torch': TORCH_VERSION, 'cuda': CUDA_VERSION, 'module': f'{BUILD_DIR}/{name}',
        'sha256': files.get(name), 'cuda_visible_devices': '', 'nvidia_device_nodes': [],
        'network_interfaces': ['lo'], 'communicator_sha256': SOURCES['cuda_communicator.py'],
    }
    cubins = probe.get('cubin')
    if (name not in files or {key: probe.get(key) for key in expected} != expected
            or not isinstance(cubins, list) or not any('.sm_86.cubin' in str(line) for line in cubins)):
        raise ValueError(f'hostAR build probe does not match the pinned runtime: {probe}')
    return name


def build_record(probe, files):
    return {**identity(), 'probe': probe, 'files': files}


def verify_build(version):
    record_path = version / 'build.json'
    if not record_path.exists():
        raise ValueError('hostAR is not built for this source and image; run setup_hostar.py build.')
    plain_dir(version.parent)
    plain_dir(version)
    record = json_file(regular_file(record_path))
    files = build_files(version / 'build')
    if not isinstance(record, dict) or record != build_record(record.get('probe'), files):
        raise ValueError(f'The hostAR build is stale or modified; move {version} aside and rebuild.')
    check_probe(record['probe'], 'build', files)
    return sha256(record_path), list(files)


def env_args(environment):
    return [arg for key, value in environment.items() for arg in ('--setenv', key, value)]


def module_mounts(source_dir, names):
    # A private tmpfs holding only allowlisted files, remounted read-only.
    args = ['--tmpfs', MODULE_DIR]
    for name in names:
        args.extend(['--ro-bind', str(source_dir / name), f'{MODULE_DIR}/{name}'])
    args.extend(['--remount-ro', MODULE_DIR,
                 '--ro-bind', str(source_dir / 'cuda_communicator.py'), '/' + COMMUNICATOR.as_posix()])
    return args


def build_mounts(build, protected):
    args = ['--bind', str(build), BUILD_DIR]
    for name in protected:
        args.extend(['--ro-bind', str(build / name), f'{BUILD_DIR}/{name}'])
    return args


def build_command(bundle, source_dir, stage, libraries, mode, protected=()):
    return [
        'bwrap', '--unshare-user', '--unshare-pid', '--unshare-ipc', '--unshare-net', '--disable-userns',
        '--die-with-parent', '--cap-drop', 'ALL', '--clearenv', '--ro-bind', str(bundle / 'rootfs'), '/',
        '--dev', '/dev', '--proc', '/proc', '--perms', '1777', '--tmpfs', '/tmp', '--tmpfs', '/run',
        '--dir', '/run/host-driver', '--bind', str(stage / 'home'), '/run/hostar-home',
        '--chdir', '/run/hostar-home', *module_mounts(source_dir, (*RUNTIME_MODULES, 'build_probe.py')),
        *build_mounts(stage / 'build', protected), *env_args(BUILD_ENV), *libraries,
        '--', 'python3', f'{MODULE_DIR}/build_probe.py', mode,
    ]


def run_probe(command):
    result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True,
                            check=True, timeout=PROBE_TIMEOUT)
    lines = [line for line in result.stdout.splitlines() if line.startswith('{')]
    if not lines:
        raise ValueError('hostAR build probe printed no result.')
    return json.loads(lines[-1])


def build(cache, libraries):
    bundle = cache / 'bundle'
    verify_bundle(bundle)
    source_dir = verify_sources()
    verify_stock(bundle)
    version = version_dir(cache)
    if version.exists():
        verify_build(version)
        print(f'Ready: {version}')
        return
    stage = Path(tempfile.mkdtemp(prefix='.stage-', dir=version.parent))
    try:
        for name in ('build', 'home'):
            (stage / name).mkdir()
        probe = run_probe(build_command(bundle, source_dir, stage, libraries, 'build'))
        files = build_files(stage / 'build')
        check_probe(probe, 'build', files)
        # Reload exactly as serving does, with every pinned build file read-only.
        check_probe(run_probe(build_command(bundle, source_dir, stage, libraries, 'verify', files)),
                    'verify', files)
        if build_files(stage / 'build') != files:
            raise ValueError('The verification load changed the hostAR build.')
        write_json(stage / 'build.json', build_record(probe, files))
        stage.rename(version)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    verify_build(version)
    print(f'Ready: {version}')


def nvidia_output(command, timeout=QUERY_TIMEOUT):
    '''Run one read-only nvidia-smi query with a finite timeout; a timeout or failure raises.'''
    label = ' '.join(command[:2])
    try:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        raise ValueError(f'{label} timed out after {timeout:g} s; GPU state is unknown.') from None
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or '').strip()[:300] or 'no output'
        raise ValueError(f'{label} failed with exit code {result.returncode}: {detail}')
    return result.stdout


def nvidia_rows(*query, timeout=QUERY_TIMEOUT):
    output = nvidia_output(['nvidia-smi', *query, '--format=csv,noheader,nounits'], timeout)
    lines = [line for line in output.splitlines() if line.strip()]
    return [[field.strip() for field in row] for row in csv.reader(lines, skipinitialspace=True)]


def positive_number(value):
    try:
        number = float(value)
    except ValueError:
        return False
    return math.isfinite(number) and number > 0


def gpu_state(uuids, timeout=QUERY_TIMEOUT):
    '''Driver and power state of the selected GPUs; missing or unusable state raises.'''
    rows = {}
    for row in nvidia_rows('--query-gpu=uuid,driver_version,power.limit', timeout=timeout):
        if len(row) != 3 or not GPU_UUID.fullmatch(row[0]) or row[0] in rows:
            raise ValueError(f'nvidia-smi reported an unusable GPU state row: {row}')
        rows[row[0]] = row[1:]
    missing = [uuid for uuid in uuids if uuid not in rows]
    if missing:
        raise ValueError(f'nvidia-smi did not report the selected GPUs: {missing}')
    state = {}
    for uuid in uuids:
        driver, power = rows[uuid]
        if not DRIVER_VERSION.fullmatch(driver):
            raise ValueError(f'nvidia-smi reported no usable driver version for {uuid}: {driver!r}')
        if not positive_number(power):
            raise ValueError(f'nvidia-smi reported no usable power limit for {uuid}: {power!r}')
        state[uuid] = {'driver_version': driver, 'power_limit': power}
    return state


def driver_version(state):
    versions = {entry['driver_version'] for entry in state.values()}
    if len(versions) != 1:
        raise ValueError('The selected GPUs report different driver versions.')
    return versions.pop()


def compute_apps(uuids, timeout=QUERY_TIMEOUT):
    '''[uuid, pid] of compute apps on the selected GPUs; only an empty successful query is idle.'''
    apps = []
    for row in nvidia_rows('--query-compute-apps=gpu_uuid,pid', timeout=timeout):
        if len(row) != 2 or not GPU_UUID.fullmatch(row[0]) or not re.fullmatch(r'[0-9]+', row[1]):
            raise ValueError(f'nvidia-smi reported a compute-app row without GPU UUID and PID evidence: {row}')
        if row[0] in uuids:
            apps.append([row[0], row[1]])
    return sorted(apps)


def receipt_path(version, uuids):
    pair = hashlib.sha256(','.join(uuids).encode('ascii')).hexdigest()[:16]
    return version / f'smoke-{pair}.json'


def smoke_identity(build_sha, uuids, driver):
    return {**identity(), 'build_json_sha256': build_sha, 'devices': list(uuids), 'driver_version': driver}


def write_receipt(path, data):
    '''Replace a receipt atomically via an exclusive temporary file in the same directory.'''
    payload = (json.dumps(data, indent=2, sort_keys=True) + chr(10)).encode('utf-8')
    descriptor, name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.part', dir=path.parent)
    temporary = Path(name)
    try:
        try:
            view = memoryview(payload)
            while view:
                view = view[os.write(descriptor, view):]
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.replace(temporary, path)
    except BaseException:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise


def verify_receipt(version, build_sha, uuids, state):
    path = receipt_path(version, uuids)
    if not path.exists():
        raise ValueError('No hostAR smoke receipt for these GPUs in this order; '
                         'run setup_hostar.py smoke during an idle window.')
    receipt = json_file(regular_file(path))
    expected = smoke_identity(build_sha, uuids, driver_version(state))
    if not isinstance(receipt, dict) or {key: receipt.get(key) for key in expected} != expected:
        raise ValueError('The hostAR smoke receipt is stale; rerun setup_hostar.py smoke.')
    release = receipt.get('release')
    if receipt.get('result') != 'passed' or not isinstance(release, dict) or release.get('released') is not True:
        raise ValueError('The latest hostAR smoke did not pass; raw serving is refused.')


def progress_dir(version):
    root = version / 'progress'
    root.mkdir(exist_ok=True)
    plain_dir(root)
    stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    path = root / f'{stamp}-{os.getpid()}-{os.urandom(4).hex()}'
    path.mkdir()
    return path


def raw_mounts(source_dir, version, protected, progress, modules=RUNTIME_MODULES):
    return [*module_mounts(source_dir, modules), *build_mounts(version / 'build', protected),
            '--bind', str(progress), PROGRESS_DIR,
            *env_args({**RAW_ENV, 'HOSTAR_PROGRESS_DIR': PROGRESS_DIR})]


def qualified(cache, bundle):
    source_dir = verify_sources()
    verify_stock(bundle)
    version = version_dir(cache)
    build_sha, protected = verify_build(version)
    return source_dir, version, build_sha, protected


def raw_serving_args(cache, bundle, devices):
    '''Return extra bwrap arguments for raw serving, or raise before any GPU model launch.'''
    uuids = [uuid for uuid, _ in devices]
    source_dir, version, build_sha, protected = qualified(cache, bundle)
    verify_receipt(version, build_sha, uuids, gpu_state(uuids))
    progress = progress_dir(version)
    print(f'Raw hostAR GPU progress: {progress}', file=sys.stderr, flush=True)
    return raw_mounts(source_dir, version, protected, progress)


def load_runtime():
    '''Load runtime/vllm (no .py suffix) to reuse its device, driver and isolation helpers.'''
    loader = importlib.machinery.SourceFileLoader('qwen4_runtime_vllm', str(HERE / 'vllm'))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module


def smoke_phases(output):
    phases = set()
    decoder = json.JSONDecoder()
    for line in output.splitlines():
        line = line.strip()
        line_phases = set()
        # Concurrent ranks can write complete objects before either writes its newline.
        while line.startswith('{'):
            try:
                record, end = decoder.raw_decode(line)
            except (ValueError, RecursionError):
                break
            rank, phase = record.get('rank'), record.get('phase')
            if ('rank' not in record or not isinstance(phase, str)
                    or (rank is not None and (type(rank) is not int or rank not in (0, 1)))):
                break
            line_phases.add((rank, phase))
            line = line[end:].lstrip()
        # Keep only complete marker lines. A truncated object or a non-JSON suffix is not evidence.
        if not line:
            phases.update(line_phases)
    return phases


def wait_released(uuids, timeout=RELEASE_TIMEOUT):
    '''Poll for no compute apps; query time counts against the deadline and failures never release.'''
    deadline = time.monotonic() + timeout
    polls, apps, error = 0, None, 'No compute-app query completed before the release deadline.'
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        polls += 1
        try:
            apps, error = compute_apps(uuids, timeout=min(QUERY_TIMEOUT, remaining)), None
        except (ValueError, OSError) as failure:
            apps, error = None, str(failure)
        if apps == []:
            return {'released': True, 'polls': polls, 'compute_apps': [], 'private_dev_shm': True}
        time.sleep(max(0.0, min(1.0, deadline - time.monotonic())))
    release = {'released': False, 'polls': polls, 'compute_apps': apps, 'private_dev_shm': True}
    if error is not None:
        release['error'] = error
    return release


def smoke(cache, runtime, libraries):
    bundle = cache / 'bundle'
    verify_bundle(bundle)
    source_dir, version, build_sha, protected = qualified(cache, bundle)
    selection = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not selection:
        raise ValueError('Set CUDA_VISIBLE_DEVICES to the two idle RTX 3090 cards to qualify.')
    if os.environ.get('NCCL_P2P_DISABLE', '1') != '1':
        raise ValueError('The raw hostAR smoke requires NCCL_P2P_DISABLE=1.')
    devices = runtime.select_devices(runtime.gpu_inventory(), selection)
    uuids = [uuid for uuid, _ in devices]
    for device in [*(path for _, path in devices), *CONTROL_DEVICES]:
        if not Path(device).is_char_device():
            raise ValueError(f'Missing NVIDIA character device: {device}')
    busy = compute_apps(uuids)
    if busy:
        raise ValueError(f'The selected GPUs are not idle: {busy}. Free them first; this tool stops nothing.')
    before = gpu_state(uuids)
    fields = smoke_identity(build_sha, uuids, driver_version(before))
    state = cache / 'state'
    state.mkdir(exist_ok=True)
    plain_dir(state)
    model = version / 'smoke-model'
    model.mkdir(exist_ok=True)
    plain_dir(model)
    progress = progress_dir(version)
    args = runtime.isolation_args(bundle, state, model, None, cache / 'dflash-overlay', devices,
                                  libraries, '1')
    args += raw_mounts(source_dir, version, protected, progress, (*RUNTIME_MODULES, 'gpu_smoke.py'))
    path = receipt_path(version, uuids)
    started = time.time_ns()
    # An interrupted run leaves a non-passing receipt, so serving fails closed.
    write_receipt(path, {**fields, 'result': 'running', 'started_epoch_ns': started})
    try:
        finished = subprocess.run([*args, '--', 'python3', f'{MODULE_DIR}/gpu_smoke.py'],
                                  stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                  timeout=SMOKE_TIMEOUT, check=False)
        returncode, output = finished.returncode, finished.stdout
    except subprocess.TimeoutExpired as error:
        returncode, output = None, error.stdout or ''
    if isinstance(output, bytes):
        output = output.decode('utf-8', 'surrogateescape')
    phases = smoke_phases(output)
    release = wait_released(uuids)
    try:
        after, after_error = gpu_state(uuids), None
    except (ValueError, OSError) as error:
        after, after_error = None, str(error)
    try:
        build_intact = verify_build(version)[0] == build_sha
    except (ValueError, OSError):
        build_intact = False
    passed = (returncode == 0 and SMOKE_PHASES <= phases and release['released']
              and after is not None and after == before and build_intact)
    record = {
        **fields, 'result': 'passed' if passed else 'failed', 'returncode': returncode,
        'phases': sorted(f'{rank}:{phase}' for rank, phase in phases), 'release': release,
        'gpu_state_before': before, 'gpu_state_after': after, 'build_intact': build_intact,
        'progress_dir': progress.name, 'started_epoch_ns': started, 'finished_epoch_ns': time.time_ns(),
    }
    if after_error is not None:
        record['diagnostic'] = f'Post-run GPU state query failed: {after_error}'
    if not passed:
        # Existing private, atomic receipt storage preserves the full child stdout on failure.
        record['stdout'] = output
    write_receipt(path, record)
    if not passed:
        raise ValueError(f'hostAR smoke failed; see {path}')
    print(f'Qualified: {path}')


def open_lock(path):
    '''Open and exclusively lock the setup lock without following links (Linux only).'''
    nofollow = getattr(os, 'O_NOFOLLOW', None)
    if nofollow is None:
        raise ValueError('setup_hostar.py needs O_NOFOLLOW and flock (Linux).')
    import fcntl

    flags = os.O_RDWR | os.O_CREAT | os.O_NONBLOCK | nofollow | getattr(os, 'O_CLOEXEC', 0)
    try:
        descriptor = os.open(path, flags, 0o600)
    except OSError as error:
        if error.errno in (errno.ELOOP, errno.EMLINK):
            raise ValueError(f'Refusing a symlinked hostAR lock: {path}') from None
        if error.errno in (errno.EISDIR, errno.ENXIO):
            raise ValueError(f'The hostAR lock is not a regular file: {path}') from None
        raise
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError(f'The hostAR lock is not a regular file: {path}')
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('Another hostAR build or smoke is using this cache.') from None
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('build', 'smoke'))
    parser.add_argument('--cache-dir', type=Path, default=os.environ.get('VLLM_RUNTIME_CACHE'))
    args = parser.parse_args()
    if args.cache_dir is None:
        parser.error('Set VLLM_RUNTIME_CACHE or pass --cache-dir.')
    for command in ('bwrap', *(['nvidia-smi'] if args.command == 'smoke' else [])):
        if shutil.which(command) is None:
            parser.error(f'Missing required command: {command}')
    os.umask(0o077)
    cache = Path(args.cache_dir).resolve(strict=True)
    root = cache / 'hostar'
    root.mkdir(exist_ok=True)
    plain_dir(root)
    runtime = load_runtime()
    ldconfig = shutil.which('ldconfig') or '/sbin/ldconfig'
    libraries = runtime.driver_mounts(subprocess.check_output([ldconfig, '-p'], text=True))
    lock = open_lock(root / '.lock')
    try:
        if args.command == 'build':
            build(cache, libraries)
        else:
            smoke(cache, runtime, libraries)
    finally:
        os.close(lock)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        raise SystemExit(str(error)) from None
