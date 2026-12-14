import io
import json
from pathlib import Path
import tarfile
import tempfile
import subprocess
import sys
import unittest
import importlib.util
import hashlib
from unittest.mock import patch

from ultrafast_bench import cli
from ultrafast_bench.modal import trial as launcher
from ultrafast_bench.modal import trial_worker as worker


class Trial(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.task = self.root / 'task'
        self.runtime = self.task / 'starter/runtime'
        self.runtime.mkdir(parents=True)
        (self.runtime / 'kernel.py').write_text('print("candidate")\n')
        self.enterContext(patch.object(worker, 'TASK', self.task))

    def test_thirty_minute_cloud_reservation_fits_budget_without_gpu_verifier(self):
        total = 3 + launcher.reservation('run', 1800) + launcher.reservation('preflight', 1800)
        self.assertLess(total, 35)
        self.assertEqual(launcher.limits('run', 1800)['timeout'], 2100)
        self.assertNotIn('gpu', launcher.limits('preflight', 1800))

    def test_submission_archive_contains_contract_only(self):
        (self.task / 'NOTES.md').write_text('Measurements')
        (self.task / 'auth.json').write_text('private fixture')
        cache = self.runtime / '__pycache__'
        cache.mkdir()
        (cache / 'kernel.pyc').write_bytes(b'compiled')
        archive = self.root / 'submission.tar.gz'
        worker.pack_submission(archive, [])
        with tarfile.open(archive) as source:
            self.assertEqual(set(source.getnames()), {'starter/runtime/kernel.py', 'NOTES.md'})

    def test_submission_symlink_cannot_escape_into_credentials(self):
        secret = self.root / 'auth.json'
        secret.write_text('private fixture')
        (self.runtime / 'leak.py').symlink_to(secret)
        with self.assertRaisesRegex(RuntimeError, 'symlink'):
            worker.pack_submission(self.root / 'submission.tar.gz', [])

    def test_submission_copy_of_a_credential_is_rejected(self):
        secret = 'fixture-private-token-123456789'
        (self.runtime / 'kernel.py').write_text(secret)
        with self.assertRaisesRegex(RuntimeError, 'Credential'):
            worker.pack_submission(self.root / 'submission.tar.gz', [secret])
        self.assertFalse((self.root / 'submission.tar.gz').exists())

    def test_detached_agent_child_stops_before_export(self):
        code = '''
import os, subprocess, sys, time
from ultrafast_bench.modal.trial_worker import become_subreaper, stop_descendants
become_subreaper()
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)
stop_descendants()
try:
    os.kill(child.pid, 0)
except ProcessLookupError:
    pass
else:
    raise AssertionError('Detached child survived')
'''
        subprocess.run([sys.executable, '-c', code], check=True, timeout=5)

    def test_sessions_export_only_new_bytes_and_redacts(self):
        home = self.root / 'codex'
        session = home / 'sessions/2026/rollout.jsonl'
        session.parent.mkdir(parents=True)
        session.write_bytes(b'old-private-session\nnew-fixture-secret\n')
        output = self.root / 'output'
        output.mkdir()
        with patch.dict('os.environ', {'CODEX_HOME': str(home)}), patch.object(worker, 'OUT', output):
            worker.export_sessions({str(session): len(b'old-private-session\n')}, ['fixture-secret'])
        self.assertEqual((output / 'sessions/rollout.jsonl').read_bytes(), b'new-[REDACTED]\n')

    def test_parallel_vendor_check_keeps_missing_and_corrupt_file_verdicts(self):
        spec = importlib.util.spec_from_file_location('cubin_fixture', launcher.TASK / 'tests/cubin_store.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        directory = self.root / 'vendor'
        directory.mkdir()
        (directory / 'good').write_bytes(b'valid')
        (directory / 'bad').write_bytes(b'changed')
        wanted = hashlib.sha256(b'valid').hexdigest()
        manifest = directory / 'checksums.txt'
        manifest.write_text(''.join(f'{wanted} {name}\n' for name in ('good', 'bad', 'missing')))
        pin = hashlib.sha256(manifest.read_bytes()).hexdigest()
        with patch.object(module, '_pins', return_value=('fixture', {'vendor/': pin})):
            serial = module.check(self.root)
            parallel = module.check(self.root, workers=4)
        self.assertEqual(serial, parallel)
        self.assertFalse(parallel['ok'])
        self.assertEqual(parallel['files'], 1)
        self.assertEqual(parallel['problems'], ['checksum mismatch vendor/bad', 'missing vendor/missing'])

    def test_default_image_matches_pinned_task_image(self):
        image = cli.agents_image(cli.load('targets', 'dsv41f'))
        self.assertRegex(image, r'^ghcr\.io/[^@]+@sha256:[0-9a-f]{64}$')
        self.assertEqual(launcher.BASE_IMAGE, image)

    def test_image_inputs_supports_custom_image_without_local_nsys(self):
        inputs = launcher.image_inputs(base_image='ghcr.io/example/ufb:v1', nsys_dir=None, include_payload=False)
        self.assertEqual(inputs['base'], 'ghcr.io/example/ufb:v1')
        self.assertEqual(inputs['nsys'], {})
        self.assertIsNone(inputs['payload_sha256'])
        self.assertIn('src/ultrafast_bench/modal/trial_worker.py', inputs['files'])

    def test_unified_volume_prepare_inputs_checks_data_dirs(self):
        data = self.root / 'data'
        for name in ('reference_data', 'weights_cache', 'flashinfer_cubins'):
            (data / name).mkdir(parents=True)
        out = self.root / 'out'
        out.mkdir()
        real_path = Path
        with patch.dict('os.environ', {'MODAL_UNIFIED_DATA': '1'}), \
                patch.object(worker, 'OUT', out), \
                patch.object(worker, 'Path', side_effect=lambda p: data / p.removeprefix('/data/') if str(p).startswith('/data/') else real_path(p)):
            worker.prepare_inputs(full_hash=True)
        report = json.loads((out / 'inputs.json').read_text())
        self.assertTrue(report['passed'])
        self.assertEqual(report['layout'], 'unified')


if __name__ == '__main__':
    unittest.main()
