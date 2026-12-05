#!/usr/bin/env python3
'''CPU-only checks for the opt-in raw hostAR route. No GPU, network or image is used.'''

import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import setup_hostar as hostar  # noqa: E402

RUNTIME = hostar.load_runtime()
UUID_A = 'GPU-00000000-0000-4000-8000-00000000000a'
UUID_B = 'GPU-00000000-0000-4000-8000-00000000000b'
UUID_C = 'GPU-00000000-0000-4000-8000-00000000000c'
INVENTORY = [('0', UUID_A, '2', 'NVIDIA GeForce RTX 3090'),
             ('1', UUID_B, '0', 'NVIDIA GeForce RTX 3090'),
             ('2', UUID_C, '1', 'NVIDIA GeForce GTX 1080')]
SMI_INDEX = ''.join(f'{index}, {uuid}\n' for index, uuid, _, _ in INVENTORY)
SMI_XML = ('<?xml version="1.0" ?>\n<!DOCTYPE nvidia_smi_log SYSTEM "nvsmi_device_v12.dtd">\n'
           '<nvidia_smi_log><attached_gpus>3</attached_gpus>' + ''.join(
               f'<gpu><uuid>{uuid}</uuid><minor_number>{minor}</minor_number>'
               f'<product_name>{name}</product_name></gpu>' for _, uuid, minor, name in reversed(INVENTORY)
           ) + '</nvidia_smi_log>')
DEVICES = [(UUID_A, '/dev/nvidia2'), (UUID_B, '/dev/nvidia0')]
PAIR = [UUID_A, UUID_B]
DRIVER = '600.10'
STATE = {uuid: {'driver_version': DRIVER, 'power_limit': '350.00'} for uuid in PAIR}
STOCK_PATH = '/' + hostar.COMMUNICATOR.as_posix()
GPU_STATE = chr(10).join([f'{UUID_B}, {DRIVER}, 350.00', f'{UUID_A}, {DRIVER}, 350.00',
                          f'{UUID_C}, {DRIVER}, [N/A]', ''])
COMMAND = ['vllm', 'serve', '/run/local-model', '--tensor-parallel-size', '2',
           '--host', '127.0.0.1', '--port', '8000']


def completed(stdout='', returncode=0, stderr=''):
    return subprocess.CompletedProcess(['nvidia-smi'], returncode, stdout, stderr)


def patch_run(module, outcome):
    '''Patch subprocess.run, as used by module, to return or raise outcome.'''
    key = 'side_effect' if isinstance(outcome, BaseException) else 'return_value'
    return mock.patch.object(module.subprocess, 'run', **{key: outcome})


def symlink_or_skip(test, link, target, directory=False):
    '''Create a test symlink; skip only when Windows lacks the privilege (WinError 1314).'''
    try:
        link.symlink_to(target, target_is_directory=directory)
    except OSError as error:
        if getattr(error, 'winerror', None) == 1314:
            test.skipTest('Creating symlinks needs a privilege this account lacks (WinError 1314).')
        raise


def digest(data):
    return hashlib.sha256(data).hexdigest()


def environment(command):
    end = command.index('--') if '--' in command else len(command)
    return {command[i + 1]: command[i + 2] for i in range(end) if command[i] == '--setenv'}


def binds(command):
    return [tuple(command[i:i + 3]) for i in range(len(command))
            if command[i] in ('--bind', '--ro-bind', '--dev-bind')]


def probe_for(mode):
    return {
        'mode': mode, 'torch': hostar.TORCH_VERSION, 'cuda': hostar.CUDA_VERSION, 'python': '3.14.0',
        'module': hostar.BUILD_DIR + '/hostar_ag_ext.so', 'sha256': digest(b'elf'),
        'cubin': ['ELF file    1: hostar_ag_ext.1.sm_86.cubin'], 'cuda_visible_devices': '',
        'nvidia_device_nodes': [], 'network_interfaces': ['lo'],
        'communicator_sha256': hostar.SOURCES['cuda_communicator.py'],
    }


class Fixture(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.cache = self.root / 'cache'
        self.cache.mkdir()
        self.version = hostar.version_dir(self.cache)
        self.version.mkdir(parents=True)

    def make_build(self):
        build = self.version / 'build'
        build.mkdir()
        (build / 'hostar_ag_ext.so').write_bytes(b'elf')
        (build / 'build.ninja').write_bytes(b'rule')
        (build / 'lock').write_bytes(b'')
        files = hostar.build_files(build)
        hostar.write_json(self.version / 'build.json', hostar.build_record(probe_for('build'), files))
        return hostar.verify_build(self.version)[0]

    def make_receipt(self, build_sha, **changes):
        receipt = {**hostar.smoke_identity(build_sha, PAIR, DRIVER), 'result': 'passed',
                   'release': {'released': True}, **changes}
        hostar.write_json(hostar.receipt_path(self.version, PAIR), receipt)

    def patch_host(self):
        for patch in (mock.patch.object(hostar, 'verify_sources', return_value=self.root),
                      mock.patch.object(hostar, 'verify_stock'),
                      mock.patch.object(hostar, 'gpu_state', return_value=STATE)):
            patch.start()
            self.addCleanup(patch.stop)


class Drift(Fixture):
    def test_pinned_sources_verify_and_drift_is_refused(self):
        copy = self.root / 'hostar'
        copy.mkdir()
        for name in hostar.SOURCES:
            shutil.copyfile(hostar.SOURCE_DIR / name, copy / name)
        hostar.verify_sources(copy)
        with (copy / 'control.py').open('ab') as stream:
            stream.write(b'# drift')
        with self.assertRaisesRegex(ValueError, 'pinned bytes'):
            hostar.verify_sources(copy)

    def test_special_source_entry_is_refused(self):
        copy = self.root / 'hostar'
        copy.mkdir()
        for name in hostar.SOURCES:
            shutil.copyfile(hostar.SOURCE_DIR / name, copy / name)
        (copy / 'control.py').unlink()
        (copy / 'control.py').mkdir()
        with self.assertRaisesRegex(ValueError, 'regular file'):
            hostar.verify_sources(copy)

    def test_symlinked_source_is_refused(self):
        copy = self.root / 'hostar'
        copy.mkdir()
        for name in hostar.SOURCES:
            shutil.copyfile(hostar.SOURCE_DIR / name, copy / name)
        target = self.root / 'target-control.py'
        shutil.copyfile(hostar.SOURCE_DIR / 'control.py', target)
        (copy / 'control.py').unlink()
        symlink_or_skip(self, copy / 'control.py', target)
        with self.assertRaisesRegex(ValueError, 'regular file'):
            hostar.verify_sources(copy)
        symlink_or_skip(self, self.root / 'linked', copy, directory=True)
        with self.assertRaisesRegex(ValueError, 'Expected a directory'):
            hostar.verify_sources(self.root / 'linked')

    def test_stock_communicator_drift_is_refused(self):
        path = self.root / 'bundle/rootfs' / hostar.COMMUNICATOR
        path.parent.mkdir(parents=True)
        path.write_bytes(b'stock')
        with mock.patch.object(hostar, 'STOCK_COMMUNICATOR_SHA', digest(b'stock')):
            hostar.verify_stock(self.root / 'bundle')
            path.write_bytes(b'patched')
            with self.assertRaisesRegex(ValueError, 'pinned stock'):
                hostar.verify_stock(self.root / 'bundle')

    def test_build_pins_non_mutable_files(self):
        self.make_build()
        self.assertEqual(hostar.verify_build(self.version)[1], ['build.ninja', 'hostar_ag_ext.so'])

    def test_missing_build_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'not built'):
            hostar.verify_build(self.version)

    def test_modified_artifact_is_refused(self):
        self.make_build()
        (self.version / 'build/hostar_ag_ext.so').write_bytes(b'other')
        with self.assertRaisesRegex(ValueError, 'stale or modified'):
            hostar.verify_build(self.version)

    def test_unexpected_build_entries_are_refused(self):
        self.make_build()
        build = self.version / 'build'
        (build / 'nested').mkdir()
        with self.assertRaisesRegex(ValueError, 'Unexpected entry'):
            hostar.verify_build(self.version)
        (build / 'nested').rmdir()
        (build / '.hidden').write_bytes(b'x')
        with self.assertRaisesRegex(ValueError, 'Unexpected entry'):
            hostar.verify_build(self.version)

    def test_symlinked_build_entry_is_refused(self):
        self.make_build()
        outside = self.root / 'outside'
        outside.write_bytes(b'secret')
        symlink_or_skip(self, self.version / 'build' / 'escape', outside)
        with self.assertRaisesRegex(ValueError, 'Unexpected entry'):
            hostar.verify_build(self.version)

    def test_source_pin_change_moves_version_and_invalidates_record(self):
        self.make_build()
        with mock.patch.dict(hostar.SOURCES, {'hostar.py': '0' * 64}):
            self.assertNotEqual(hostar.version_dir(self.cache), self.version)
            with self.assertRaisesRegex(ValueError, 'stale or modified'):
                hostar.verify_build(self.version)

    def test_probe_mismatch_is_refused(self):
        files = {'hostar_ag_ext.so': digest(b'elf')}
        hostar.check_probe(probe_for('build'), 'build', files)
        for key, value in (('torch', '2.13.0+cu130'), ('mode', 'verify'),
                           ('nvidia_device_nodes', ['/dev/nvidia0']), ('network_interfaces', ['eth0', 'lo']),
                           ('cubin', ['x.sm_80.cubin']), ('sha256', digest(b'other')),
                           ('communicator_sha256', hostar.STOCK_COMMUNICATOR_SHA)):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, 'build probe'):
                    hostar.check_probe({**probe_for('build'), key: value}, 'build', files)


class Qualification(Fixture):
    def test_missing_receipt_is_refused(self):
        build_sha = self.make_build()
        with self.assertRaisesRegex(ValueError, 'No hostAR smoke receipt'):
            hostar.verify_receipt(self.version, build_sha, PAIR, STATE)

    def test_matching_receipt_passes(self):
        build_sha = self.make_build()
        self.make_receipt(build_sha)
        hostar.verify_receipt(self.version, build_sha, PAIR, STATE)

    def test_failed_running_or_unreleased_receipt_is_refused(self):
        build_sha = self.make_build()
        for changes in ({'result': 'failed'}, {'result': 'running'}, {'release': {'released': False}}):
            with self.subTest(changes=changes):
                self.make_receipt(build_sha, **changes)
                with self.assertRaisesRegex(ValueError, 'did not pass'):
                    hostar.verify_receipt(self.version, build_sha, PAIR, STATE)

    def test_stale_receipts_are_refused(self):
        build_sha = self.make_build()
        for changes in ({'build_json_sha256': '0' * 64}, {'driver_version': '599.00'}, {'sources': {}},
                        {'devices': [UUID_B, UUID_A]}, {'image_pin': {}}):
            with self.subTest(changes=changes):
                self.make_receipt(build_sha, **changes)
                with self.assertRaisesRegex(ValueError, 'stale'):
                    hostar.verify_receipt(self.version, build_sha, PAIR, STATE)

    def test_driver_update_and_device_order_invalidate_receipt(self):
        build_sha = self.make_build()
        self.make_receipt(build_sha)
        updated = {uuid: {**entry, 'driver_version': '601.00'} for uuid, entry in STATE.items()}
        with self.assertRaisesRegex(ValueError, 'stale'):
            hostar.verify_receipt(self.version, build_sha, PAIR, updated)
        with self.assertRaisesRegex(ValueError, 'No hostAR smoke receipt'):
            hostar.verify_receipt(self.version, build_sha, [UUID_B, UUID_A], STATE)

    def test_raw_serving_refuses_without_receipt_before_progress(self):
        self.make_build()
        self.patch_host()
        with self.assertRaisesRegex(ValueError, 'No hostAR smoke receipt'):
            hostar.raw_serving_args(self.cache, self.root / 'bundle', DEVICES)
        self.assertFalse((self.version / 'progress').exists())

    def test_raw_serving_mounts_and_environment(self):
        self.make_receipt(self.make_build())
        self.patch_host()
        first = hostar.raw_serving_args(self.cache, self.root / 'bundle', DEVICES)
        second = hostar.raw_serving_args(self.cache, self.root / 'bundle', DEVICES)
        env = environment(first)
        self.assertEqual(env, {**hostar.RAW_ENV, 'HOSTAR_PROGRESS_DIR': hostar.PROGRESS_DIR})
        self.assertEqual([env[key] for key in ('VLLM_HOST_ALLREDUCE', 'VLLM_HOST_ALLREDUCE_MAX_BYTES',
                                               'VLLM_HOST_ALLREDUCE_BLOCKS', 'VLLM_HOST_ALLREDUCE_THREADS',
                                               'MAX_JOBS', 'PYTHONPATH')],
                         ['1', '262144', '4', '256', '2', '/run/hostar'])
        mounts = binds(first)
        modules = [mount for mount in mounts if mount[2].startswith('/run/hostar/')]
        self.assertEqual(sorted(mount[2] for mount in modules),
                         sorted('/run/hostar/' + name for name in hostar.RUNTIME_MODULES))
        self.assertTrue(all(mount[0] == '--ro-bind' for mount in modules))
        self.assertLess(first.index('--tmpfs'), first.index('--remount-ro'))
        self.assertEqual(first[first.index('--remount-ro') + 1], '/run/hostar')
        self.assertIn(('--ro-bind', str(self.root / 'cuda_communicator.py'), STOCK_PATH), mounts)
        self.assertIn(('--bind', str(self.version / 'build'), '/run/hostar-build'), mounts)
        self.assertIn(('--ro-bind', str(self.version / 'build/hostar_ag_ext.so'),
                       '/run/hostar-build/hostar_ag_ext.so'), mounts)
        self.assertNotIn('--dev-bind', first)
        progress = [[mount for mount in binds(args) if mount[2] == hostar.PROGRESS_DIR] for args in (first, second)]
        self.assertEqual([len(found) for found in progress], [1, 1])
        self.assertNotEqual(progress[0][0][1], progress[1][0][1])

    def test_smoke_phases_ignore_logs(self):
        output = chr(10).join(['INFO vllm log line', '{broken', json.dumps({'rank': None, 'phase': 'passed'}),
                               json.dumps({'rank': 0, 'phase': 'graph_replay_passed'})])
        self.assertEqual(hostar.smoke_phases(output), {(None, 'passed'), (0, 'graph_replay_passed')})


class Selection(unittest.TestCase):
    def test_stock_is_default(self):
        self.assertEqual(RUNTIME.allreduce_mode({}, None), 'stock')
        self.assertEqual(RUNTIME.allreduce_mode({'HOST_ALLREDUCE': 'stock'}, None), 'stock')
        self.assertEqual(RUNTIME.allreduce_mode({'HOST_ALLREDUCE': 'raw'}, None), 'raw')

    def test_unsupported_raw_combinations_are_refused(self):
        for env, draft in (({'HOST_ALLREDUCE': 'raw'}, Path('/draft')),
                           ({'HOST_ALLREDUCE': 'raw', 'NCCL_P2P_DISABLE': '0'}, None),
                           ({'HOST_ALLREDUCE': 'fast'}, None)):
            with self.subTest(env=env):
                with self.assertRaises(ValueError):
                    RUNTIME.allreduce_mode(env, draft)

    def test_device_selection(self):
        inventory = RUNTIME.parse_gpu_inventory(SMI_INDEX, SMI_XML)
        self.assertEqual(inventory, INVENTORY)
        self.assertEqual(RUNTIME.select_devices(inventory, '0,1'), DEVICES)
        self.assertEqual(RUNTIME.select_devices(inventory, UUID_A + ',' + UUID_B), DEVICES)
        self.assertEqual(RUNTIME.select_devices(inventory, UUID_B + ',0'), DEVICES[::-1])
        for selection in ('0,' + UUID_A, '0,0', '0', '0,2', '0,1,2', '0,7'):
            with self.subTest(selection=selection):
                with self.assertRaises(ValueError):
                    RUNTIME.select_devices(inventory, selection)

    def test_malformed_or_conflicting_inventory_is_refused(self):
        for index, xml in (
            (SMI_INDEX + f'3, {UUID_A[:-1]}A\n', SMI_XML),
            (SMI_INDEX.replace('1, ', '0, '), SMI_XML),
            (SMI_INDEX.replace('1, ', '-1, '), SMI_XML),
            (SMI_INDEX.replace(UUID_B, 'unknown'), SMI_XML),
            (SMI_INDEX.replace(UUID_B, '"' + UUID_B), SMI_XML),
            (SMI_INDEX.replace(UUID_B, UUID_B[:-1] + 'd'), SMI_XML),
            (SMI_INDEX, SMI_XML.replace(UUID_B, UUID_A[:-1] + 'A')),
            (SMI_INDEX, SMI_XML.replace('<minor_number>0', '<minor_number>2')),
            (SMI_INDEX, SMI_XML.replace('<minor_number>0', '<minor_number>N/A')),
            (SMI_INDEX, SMI_XML.replace('<minor_number>0', '<minor_number>00')),
            (SMI_INDEX, SMI_XML.replace('<minor_number>0</minor_number>', '')),
            (SMI_INDEX, SMI_XML.replace('<minor_number>0', '<minor_number>0</minor_number><minor_number>0')),
            (SMI_INDEX, SMI_XML.replace('NVIDIA GeForce RTX 3090', '')),
            (SMI_INDEX, SMI_XML.replace('NVIDIA GeForce RTX 3090', '[N/A]')),
            (SMI_INDEX, SMI_XML.replace('<attached_gpus>3', '<attached_gpus>2')),
            (SMI_INDEX, SMI_XML[:-1]),
        ):
            with self.subTest(index=index, xml=xml), self.assertRaises(ValueError):
                RUNTIME.parse_gpu_inventory(index, xml)


class RuntimeMain(Fixture):
    '''Drive the real runtime/vllm main with host effects mocked; nothing is executed.'''

    def run_main(self, env, draft=None, raw=None):
        names = ('verify_bundle', 'verify_overlay', 'server_args', 'gpu_inventory', 'driver_mounts',
                 'check_devices')
        mocks = {name: mock.Mock(name=name) for name in (*names, 'check_output', 'execvp')}
        mocks['server_args'].return_value = (self.root / 'model', draft, list(COMMAND))
        mocks['gpu_inventory'].return_value = INVENTORY
        mocks['driver_mounts'].return_value = []
        mocks['check_output'].return_value = ''
        mocks['raw_serving_args'] = mock.Mock(wraps=hostar.raw_serving_args)
        if raw is not None:
            mocks['raw_serving_args'].return_value = raw
        error = None
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.dict(os.environ, {'VLLM_RUNTIME_CACHE': str(self.cache), **env},
                                                clear=True))
            for name in names:
                stack.enter_context(mock.patch.object(RUNTIME, name, mocks[name]))
            stack.enter_context(mock.patch.object(RUNTIME.subprocess, 'check_output', mocks['check_output']))
            stack.enter_context(mock.patch.object(RUNTIME.subprocess, 'run',
                                                  side_effect=AssertionError('unexpected subprocess')))
            stack.enter_context(mock.patch.object(RUNTIME.os, 'execvp', mocks['execvp']))
            stack.enter_context(mock.patch.object(RUNTIME.os, 'umask'))
            stack.enter_context(mock.patch.object(hostar, 'raw_serving_args', mocks['raw_serving_args']))
            try:
                RUNTIME.main()
            except ValueError as caught:
                error = caught
        return mocks, error

    def test_stock_argv_is_preserved(self):
        mocks, error = self.run_main({})
        self.assertIsNone(error)
        mocks['raw_serving_args'].assert_not_called()
        program, argv = mocks['execvp'].call_args.args
        self.assertEqual((program, argv[0]), ('bwrap', 'bwrap'))
        self.assertEqual(argv[argv.index('--'):], ['--', *COMMAND])
        env = environment(argv)
        self.assertNotIn('VLLM_HOST_ALLREDUCE', env)
        self.assertEqual((env['NCCL_P2P_DISABLE'], env['CUDA_VISIBLE_DEVICES']), ('1', ','.join(PAIR)))

    def test_raw_refusals_happen_before_queries_and_exec(self):
        for env, draft, message in (
                ({'HOST_ALLREDUCE': 'raw'}, self.root / 'draft', 'DFlash2'),
                ({'HOST_ALLREDUCE': 'raw', 'NCCL_P2P_DISABLE': '0'}, None, 'NCCL_P2P_DISABLE=1')):
            with self.subTest(message=message):
                mocks, error = self.run_main(env, draft)
                self.assertRegex(str(error), message)
                for name in ('verify_overlay', 'gpu_inventory', 'check_output', 'driver_mounts',
                             'check_devices', 'raw_serving_args', 'execvp'):
                    mocks[name].assert_not_called()

    def test_unqualified_raw_is_refused_before_exec(self):
        self.patch_host()
        raw = {'HOST_ALLREDUCE': 'raw', 'CUDA_VISIBLE_DEVICES': '0,1'}
        steps = [(*self.run_main(raw), 'not built')]
        build_sha = self.make_build()
        steps.append((*self.run_main(raw), 'No hostAR smoke receipt'))
        self.make_receipt(build_sha, result='failed')
        steps.append((*self.run_main(raw), 'did not pass'))
        self.make_receipt(build_sha)
        timeout = ValueError('nvidia-smi --query-gpu timed out after 20 s; GPU state is unknown.')
        with mock.patch.object(hostar, 'gpu_state', side_effect=timeout):
            steps.append((*self.run_main(raw), 'timed out'))
        for mocks, error, message in steps:
            with self.subTest(message=message):
                self.assertRegex(str(error), message)
                mocks['gpu_inventory'].assert_called_once()
                mocks['raw_serving_args'].assert_called_once()
                mocks['execvp'].assert_not_called()
        self.assertFalse((self.version / 'progress').exists())

    def test_qualified_raw_adds_args_before_exec(self):
        raw = ['--setenv', 'VLLM_HOST_ALLREDUCE', '1']
        mocks, error = self.run_main({'HOST_ALLREDUCE': 'raw', 'CUDA_VISIBLE_DEVICES': '0,1'}, raw=raw)
        self.assertIsNone(error)
        cache = self.cache.resolve()
        mocks['raw_serving_args'].assert_called_once_with(cache, cache / 'bundle', DEVICES)
        program, argv = mocks['execvp'].call_args.args
        separator = argv.index('--')
        self.assertEqual(program, 'bwrap')
        self.assertEqual(argv[separator - len(raw):separator], raw)
        self.assertEqual(argv[separator + 1:], COMMAND)

    def test_inventory_query_is_bounded_and_fails_closed(self):
        with mock.patch.object(RUNTIME.subprocess, 'run', side_effect=[completed(SMI_INDEX), completed(SMI_XML)]) as run:
            self.assertEqual(RUNTIME.gpu_inventory(), INVENTORY)
        self.assertEqual([call.args[0] for call in run.call_args_list], [
            ['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader,nounits'], ['nvidia-smi', '-q', '-x'],
        ])
        for call in run.call_args_list:
            self.assertTrue(0 < call.kwargs['timeout'] <= RUNTIME.QUERY_TIMEOUT)
        for outcome, message in ((subprocess.TimeoutExpired(['nvidia-smi'], 20), 'timed out'),
                                 (completed('', 9, 'NVML: Driver Not Loaded'), 'exit code 9.*Driver Not Loaded')):
            with self.subTest(message=message):
                with patch_run(RUNTIME, outcome):
                    with self.assertRaisesRegex(ValueError, message):
                        RUNTIME.gpu_inventory()


class Queries(unittest.TestCase):
    def test_queries_are_bounded_and_keep_selected_gpus(self):
        with patch_run(hostar, completed(GPU_STATE)) as run:
            self.assertEqual(hostar.gpu_state(PAIR), STATE)
            self.assertEqual(list(hostar.gpu_state([UUID_B, UUID_A])), [UUID_B, UUID_A])
        with patch_run(hostar, completed('')) as apps:
            self.assertEqual(hostar.compute_apps(PAIR), [])
        for call in (*run.call_args_list, *apps.call_args_list):
            self.assertEqual(call.args[0][0], 'nvidia-smi')
            self.assertTrue(0 < call.kwargs['timeout'] <= hostar.QUERY_TIMEOUT)

    def test_compute_apps_are_idle_only_on_successful_empty_output(self):
        for output in ('', chr(10), '  ' + chr(10)):
            with patch_run(hostar, completed(output)):
                self.assertEqual(hostar.compute_apps(PAIR), [])
        busy = chr(10).join([f'{UUID_C}, 17', f'{UUID_B}, 4242', f'{UUID_A}, 99', ''])
        with patch_run(hostar, completed(busy)):
            self.assertEqual(hostar.compute_apps(PAIR), [[UUID_A, '99'], [UUID_B, '4242']])

    def test_malformed_or_failed_compute_queries_fail_closed(self):
        for output in ('No running processes found', f'{UUID_A}, [N/A]', UUID_A, f'{UUID_A}, ', ', ',
                       'gpu0, 12', f'{UUID_A}, 1, extra', f'{UUID_C}, [Not Supported]'):
            with self.subTest(output=output):
                with patch_run(hostar, completed(output + chr(10))):
                    with self.assertRaisesRegex(ValueError, 'compute-app row'):
                        hostar.compute_apps(PAIR)
        for outcome, message in ((subprocess.TimeoutExpired(['nvidia-smi'], 20), 'timed out'),
                                 (completed('', 15, 'Unable to determine the device handle'), 'exit code 15'),
                                 (completed(f'{UUID_A}, 12', 1), 'exit code 1')):
            with self.subTest(message=message):
                with patch_run(hostar, outcome):
                    with self.assertRaisesRegex(ValueError, message):
                        hostar.compute_apps(PAIR)

    def test_missing_or_unusable_gpu_state_fails_closed(self):
        def rows(driver=DRIVER, power='350.00', extra=()):
            return chr(10).join([f'{UUID_A}, {driver}, {power}', f'{UUID_B}, {DRIVER}, 350.00', *extra, ''])
        cases = {
            'missing': f'{UUID_B}, {DRIVER}, 350.00', 'power n/a': rows(power='[N/A]'),
            'power zero': rows(power='0.00'), 'power negative': rows(power='-1'),
            'power nan': rows(power='nan'), 'power inf': rows(power='inf'),
            'driver n/a': rows(driver='[N/A]'), 'driver empty': rows(driver=''), 'driver word': rows(driver='unknown'),
            'duplicate': rows(extra=[f'{UUID_A}, {DRIVER}, 350.00']), 'malformed': rows(extra=['NVIDIA-SMI has failed']),
        }
        for name, output in cases.items():
            with self.subTest(name=name):
                with patch_run(hostar, completed(output)):
                    with self.assertRaises(ValueError):
                        hostar.gpu_state(PAIR)
        for outcome in (subprocess.TimeoutExpired(['nvidia-smi'], 20), completed(GPU_STATE, 9, 'NVML error')):
            with self.subTest(outcome=type(outcome).__name__):
                with patch_run(hostar, outcome):
                    with self.assertRaises(ValueError):
                        hostar.gpu_state(PAIR)

    def fake_release(self, outcome, cost=10):
        clock, timeouts = [0.0], []

        def query(uuids, timeout):
            timeouts.append(timeout)
            clock[0] += cost
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        def sleep(seconds):
            clock[0] += seconds

        with mock.patch.object(hostar, 'compute_apps', side_effect=query):
            with mock.patch.object(hostar.time, 'monotonic', side_effect=lambda: clock[0]):
                with mock.patch.object(hostar.time, 'sleep', side_effect=sleep):
                    return hostar.wait_released(PAIR), timeouts

    def test_release_needs_an_empty_successful_query(self):
        release, timeouts = self.fake_release([])
        self.assertEqual(release, {'released': True, 'polls': 1, 'compute_apps': [], 'private_dev_shm': True})
        self.assertEqual(timeouts, [hostar.QUERY_TIMEOUT])

    def test_release_deadline_counts_query_time(self):
        release, timeouts = self.fake_release([[UUID_A, '7']])
        self.assertEqual((release['released'], release['polls'], release['compute_apps']),
                         (False, 3, [[UUID_A, '7']]))
        self.assertNotIn('error', release)
        self.assertEqual(timeouts, [hostar.QUERY_TIMEOUT, 19, 8])

    def test_query_failures_never_count_as_released(self):
        release, _ = self.fake_release(ValueError('nvidia-smi --query-compute-apps timed out after 20 s'))
        self.assertFalse(release['released'])
        self.assertIsNone(release['compute_apps'])
        self.assertIn('timed out', release['error'])
        with patch_run(hostar, completed('No running processes found' + chr(10))):
            release = hostar.wait_released(PAIR, timeout=0.05)
        self.assertFalse(release['released'])
        self.assertIn('compute-app row', release['error'])


class Receipts(Fixture):
    def test_receipt_is_replaced_and_fixed_tmp_is_untouched(self):
        path = hostar.receipt_path(self.version, PAIR)
        fixed = path.with_name(path.name + '.tmp')
        fixed.write_bytes(b'decoy')
        hostar.write_receipt(path, {'result': 'running'})
        hostar.write_receipt(path, {'result': 'failed', 'release': {'released': False}})
        self.assertEqual(json.loads(path.read_text(encoding='utf-8')),
                         {'result': 'failed', 'release': {'released': False}})
        self.assertEqual(fixed.read_bytes(), b'decoy')
        self.assertEqual(sorted(entry.name for entry in self.version.iterdir()), sorted([path.name, fixed.name]))

    def test_receipt_write_does_not_follow_links(self):
        path = hostar.receipt_path(self.version, PAIR)
        fixed = path.with_name(path.name + '.tmp')
        outside = self.root / 'outside'
        outside.write_bytes(b'keep')
        symlink_or_skip(self, fixed, outside)
        symlink_or_skip(self, path, outside)
        hostar.write_receipt(path, {'result': 'running'})
        self.assertEqual(outside.read_bytes(), b'keep')
        self.assertTrue(fixed.is_symlink())
        self.assertFalse(path.is_symlink())
        self.assertEqual(json.loads(path.read_text(encoding='utf-8')), {'result': 'running'})

    def test_failed_write_or_replace_leaves_no_temporary(self):
        path = hostar.receipt_path(self.version, PAIR)
        hostar.write_receipt(path, {'result': 'running'})
        before = sorted(entry.name for entry in self.version.iterdir())
        for step in ('write', 'replace'):
            with self.subTest(step=step):
                with mock.patch.object(hostar.os, step, side_effect=OSError(f'injected {step} failure')):
                    with self.assertRaisesRegex(OSError, 'injected'):
                        hostar.write_receipt(path, {'result': 'passed'})
                self.assertEqual(sorted(entry.name for entry in self.version.iterdir()), before)
                self.assertEqual(json.loads(path.read_text(encoding='utf-8')), {'result': 'running'})


@unittest.skipUnless(sys.platform.startswith('linux'), 'O_NOFOLLOW and flock lock checks run on Linux.')
class Lock(Fixture):
    def open_descriptors(self):
        return len(os.listdir('/proc/self/fd'))

    def test_lock_is_private_exclusive_and_reports_contention(self):
        path = self.root / '.lock'
        held = hostar.open_lock(path)
        try:
            mode = os.fstat(held).st_mode
            self.assertTrue(stat.S_ISREG(mode))
            self.assertEqual(stat.S_IMODE(mode) & 0o077, 0)
            count = self.open_descriptors()
            with self.assertRaisesRegex(ValueError, 'Another hostAR build or smoke'):
                hostar.open_lock(path)
            self.assertEqual(self.open_descriptors(), count)
        finally:
            os.close(held)
        os.close(hostar.open_lock(path))

    def test_symlinked_lock_is_refused(self):
        target = self.root / 'target'
        target.write_bytes(b'keep')
        for name, destination in (('.lock', target), ('dangling.lock', self.root / 'missing')):
            with self.subTest(name=name):
                (self.root / name).symlink_to(destination)
                count = self.open_descriptors()
                with self.assertRaisesRegex(ValueError, 'symlinked'):
                    hostar.open_lock(self.root / name)
                self.assertEqual(self.open_descriptors(), count)
        self.assertEqual(target.read_bytes(), b'keep')
        self.assertFalse((self.root / 'missing').exists())

    def test_special_lock_files_are_refused(self):
        fifo = self.root / 'fifo.lock'
        os.mkfifo(fifo)
        directory = self.root / 'dir.lock'
        directory.mkdir()
        for path in (fifo, directory):
            with self.subTest(path=path.name):
                count = self.open_descriptors()
                with self.assertRaisesRegex(ValueError, 'not a regular file'):
                    hostar.open_lock(path)
                self.assertEqual(self.open_descriptors(), count)


class Smoke(Fixture):
    def run_smoke(self, after=STATE, release=None, output=None):
        build_sha = self.make_build()
        self.patch_host()
        if output is None:
            output = chr(10).join(['INFO vllm log line', *(json.dumps({'rank': rank, 'phase': phase})
                                                           for rank, phase in sorted(hostar.SMOKE_PHASES, key=str))])
        finished = subprocess.CompletedProcess(['bwrap'], 0, output)
        error = None
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0,1', 'NCCL_P2P_DISABLE': '1'}))
            stack.enter_context(mock.patch.object(hostar, 'verify_bundle'))
            stack.enter_context(mock.patch.object(RUNTIME, 'gpu_inventory', return_value=INVENTORY))
            stack.enter_context(mock.patch.object(hostar, 'compute_apps', return_value=[]))
            stack.enter_context(mock.patch.object(hostar, 'gpu_state', side_effect=[STATE, after]))
            stack.enter_context(mock.patch.object(Path, 'is_char_device', return_value=True))
            if release is not None:
                stack.enter_context(mock.patch.object(hostar, 'wait_released', return_value=release))
            run = stack.enter_context(mock.patch.object(hostar.subprocess, 'run', return_value=finished))
            try:
                hostar.smoke(self.cache, RUNTIME, [])
            except ValueError as caught:
                error = caught
        self.assertEqual(run.call_args.kwargs['timeout'], hostar.SMOKE_TIMEOUT)
        receipt = json.loads(hostar.receipt_path(self.version, PAIR).read_text(encoding='utf-8'))
        return build_sha, receipt, error

    def test_smoke_pass_writes_passing_receipt(self):
        build_sha, receipt, error = self.run_smoke()
        self.assertIsNone(error)
        self.assertEqual((receipt['result'], receipt['release']['released'], receipt['build_intact']),
                         ('passed', True, True))
        self.assertNotIn('diagnostic', receipt)
        self.assertNotIn('stdout', receipt)
        hostar.verify_receipt(self.version, build_sha, PAIR, STATE)

    def test_adjacent_rank_marker_objects_qualify_without_synthesizing_phases(self):
        graph = [json.dumps({'rank': rank, 'phase': 'graph_replay_passed', 'epoch_ns': 1796481714501430114 + rank,
                             'monotonic_ns': 1 + rank, 'replays': 12, 'flags_delta': [24, 24],
                             'flags_before': [16, 16], 'flags_after': [40, 40]}) for rank in (0, 1)]
        fallback = [json.dumps({'rank': rank, 'phase': 'one_rank_constructor_failure_nccl_passed',
                                'epoch_ns': 1796481714501430120 + rank, 'monotonic_ns': 7 + rank}) for rank in (0, 1)]
        final = json.dumps({'rank': None, 'phase': 'passed', 'epoch_ns': 1796481714501430124, 'monotonic_ns': 11})
        output = '\n'.join(['INFO vllm log line', ''.join(graph), f'  {fallback[0]} \t{fallback[1]}', '', final, ''])
        build_sha, receipt, error = self.run_smoke(output=output.encode('utf-8'))
        self.assertIsNone(error)
        self.assertEqual(hostar.smoke_phases(output), hostar.SMOKE_PHASES)
        self.assertEqual(receipt['result'], 'passed')
        hostar.verify_receipt(self.version, build_sha, PAIR, STATE)

    def test_truncated_or_garbage_marker_line_cannot_qualify(self):
        graph = [json.dumps({'rank': rank, 'phase': 'graph_replay_passed'}) for rank in (0, 1)]
        others = '\n'.join(json.dumps({'rank': rank, 'phase': phase}) for rank, phase in
                           ((0, 'one_rank_constructor_failure_nccl_passed'),
                            (1, 'one_rank_constructor_failure_nccl_passed'), (None, 'passed')))
        output = ('\n'.join([graph[0] + graph[1][:-1], graph[1] + 'garbage', others, ''])
                  .encode('utf-8') + b'raw log bytes: \xff\r\n')
        build_sha, receipt, error = self.run_smoke(output=output)
        self.assertRegex(str(error), 'hostAR smoke failed')
        self.assertEqual(receipt['returncode'], 0)
        self.assertTrue(receipt['release']['released'])
        self.assertNotIn('0:graph_replay_passed', receipt['phases'])
        self.assertNotIn('1:graph_replay_passed', receipt['phases'])
        self.assertEqual(receipt['stdout'].encode('utf-8', 'surrogateescape'), output)
        with self.assertRaisesRegex(ValueError, 'did not pass'):
            hostar.verify_receipt(self.version, build_sha, PAIR, STATE)

    def test_post_run_query_failure_writes_failed_receipt(self):
        failure = ValueError('nvidia-smi --query-gpu timed out after 20 s; GPU state is unknown.')
        build_sha, receipt, error = self.run_smoke(after=failure)
        self.assertRegex(str(error), 'hostAR smoke failed')
        self.assertEqual(receipt['result'], 'failed')
        self.assertIsNone(receipt['gpu_state_after'])
        self.assertIn('timed out', receipt['diagnostic'])
        with self.assertRaisesRegex(ValueError, 'did not pass'):
            hostar.verify_receipt(self.version, build_sha, PAIR, STATE)

    def test_missing_release_evidence_writes_failed_receipt(self):
        release = {'released': False, 'polls': 3, 'compute_apps': None, 'private_dev_shm': True,
                   'error': 'nvidia-smi --query-compute-apps timed out after 8 s; GPU state is unknown.'}
        build_sha, receipt, error = self.run_smoke(release=release)
        self.assertRegex(str(error), 'hostAR smoke failed')
        self.assertEqual((receipt['result'], receipt['release']), ('failed', release))
        with self.assertRaisesRegex(ValueError, 'did not pass'):
            hostar.verify_receipt(self.version, build_sha, PAIR, STATE)


class Commands(unittest.TestCase):
    def test_build_is_gpu_hidden_and_offline(self):
        libraries = ['--ro-bind', '/usr/lib/libcuda.so.1', '/run/host-driver/libcuda.so.1']
        for mode, protected in (('build', ()), ('verify', ['hostar_ag_ext.so'])):
            command = hostar.build_command(Path('/c/bundle'), Path('/src'), Path('/stage'), libraries,
                                           mode, protected)
            self.assertIn('--unshare-net', command)
            self.assertNotIn('--dev-bind', command)
            self.assertNotIn('/sys', command)
            self.assertFalse(any('/dev/nvidia' in part for part in command))
            env = environment(command)
            self.assertEqual((env['CUDA_VISIBLE_DEVICES'], env['MAX_JOBS']), ('', '2'))
            self.assertNotIn('VLLM_HOST_ALLREDUCE', env)
            self.assertEqual(command[-4:], ['--', 'python3', '/run/hostar/build_probe.py', mode])
        self.assertIn(('--ro-bind', str(Path('/stage') / 'build' / 'hostar_ag_ext.so'),
                       '/run/hostar-build/hostar_ag_ext.so'), binds(command))

    def test_stock_and_dflash_isolation_carry_no_raw_state(self):
        common = (Path('/c/bundle'), Path('/c/state'), Path('/m'))
        stock = RUNTIME.isolation_args(*common, None, Path('/c/dflash-overlay'), DEVICES, [], '1')
        dflash = RUNTIME.isolation_args(*common, Path('/d'), Path('/c/dflash-overlay'), DEVICES, [], '1')
        for args in (stock, dflash):
            text = ' '.join(args)
            for marker in ('hostar', 'PYTHONPATH', 'VLLM_HOST_ALLREDUCE', STOCK_PATH):
                self.assertNotIn(marker, text)
        self.assertEqual(environment(stock)['NCCL_P2P_DISABLE'], '1')


if __name__ == '__main__':
    unittest.main()
