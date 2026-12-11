"""Container steps for CPU admission, a bounded Codex solve, and source export."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import signal
import sys
import tarfile
import time
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor

from ultrafast_bench.modal.inputs import digest, prepare, write_json

TASK = Path('/task')
OUT = Path('/artifacts')
REFERENCE = Path('/data/full-reference')
SKIP = {'__pycache__', '.git', 'build'}


def prepare_inputs(full_hash=False):
    if os.environ.get('MODAL_UNIFIED_DATA') == '1':
        for req in ('/data/reference_data', '/data/weights_cache', '/data/flashinfer_cubins'):
            if not Path(req).is_dir():
                raise RuntimeError(f'Missing unified data directory: {req}')
        write_json(OUT / 'inputs.json', dict(passed=True, layout='unified', root='/data'))
        return
    prepare(SimpleNamespace(root='/data/inputs', manifest_sha256=os.environ['MODAL_INPUT_SHA256'],
                            runtime='/task/starter/runtime', alias_root='/data/weights_cache',
                            report=str(OUT / 'inputs.json')))
    link = Path('/data/reference_data')
    link.unlink()  # Created above; the original smoke Volume remains untouched.
    link.symlink_to(REFERENCE / 'reference_data', target_is_directory=True)
    manifest_path = REFERENCE / 'manifest.json'
    if digest(manifest_path) != os.environ['MODAL_REFERENCE_SHA256']:
        raise RuntimeError('Full reference manifest mismatch')
    manifest = json.loads(manifest_path.read_text())
    def check_reference(item):
        relative, expected = item
        path = REFERENCE / relative
        if path.stat().st_size != expected['size'] or (full_hash and digest(path) != expected['sha256']):
            raise RuntimeError(f'Reference data mismatch: {relative}')
    with ThreadPoolExecutor(max_workers=4 if full_hash else 1) as pool:
        list(pool.map(check_reference, manifest['files'].items()))
    write_json(OUT / 'reference-check.json', dict(passed=True, full_hash=full_hash,
               manifest_sha256=os.environ['MODAL_REFERENCE_SHA256'], files=len(manifest['files'])))


def run_logged(argv, path, timeout, *, env=None, cwd=None):
    from ultrafast_bench.runners.command_runtime import stop
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as output:
        process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                   start_new_session=True, env=env, cwd=cwd)
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return 124
        finally:
            stop(process)


def preflight():
    prepare_inputs(full_hash=True)
    commands = []
    if Path('/opt/nsight-systems/bin/nsys').exists():
        commands.append(['nsys', '--version'])
    commands += [
        ['python3', '/tests/trust.py', 'check-trusted', '/tests'],
        [os.environ['NMB_PY'], '/tests/cubin_store.py', 'check'],
        ['bash', '/task/starter/runtime/run_all.sh', '--dry-run', '/artifacts/dry/all'],
    ]
    results = []
    for index, command in enumerate(commands):
        status = run_logged(command, OUT / f'preflight-{index}.log', 900,
                            env=dict(os.environ, FLASHINFER_CUBIN_CHECK_THREADS='32'))
        results.append(dict(command=command, exit_code=status))
        if status:
            write_json(OUT / 'preflight.json', dict(passed=False, checks=results))
            raise RuntimeError(f'CPU preflight failed at step {index}')
    write_json(OUT / 'preflight.json', dict(passed=True, checks=results))


def credential_values():
    """Private runtime-only read. No credential is returned to the host or results Volume."""
    values = []
    def walk(item):
        if isinstance(item, dict):
            for value in item.values():
                walk(value)
        elif isinstance(item, str) and len(item) >= 16:
            values.append(item)
    walk(json.loads((Path(os.environ['CODEX_HOME']) / 'auth.json').read_text()))
    return values


def safe_files(root):
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root)
        if any(part in SKIP for part in relative.parts) or path.suffix == '.pyc':
            continue
        if path.is_symlink():
            raise RuntimeError(f'Submission contains a symlink: {relative}')
        if path.is_file():
            yield path


def pack_submission(destination, secrets):
    """Export only the task contract, without following links into private mounts."""
    paths = list(safe_files(TASK / 'starter/runtime'))
    notes = TASK / 'NOTES.md'
    if notes.is_symlink():
        raise RuntimeError('NOTES.md cannot be a symlink')
    if notes.is_file():
        paths.append(notes)
    if sum(p.stat().st_size for p in paths) > 512 * 2**20:
        raise RuntimeError('Submission exceeds 512 MiB; retained in the Sandbox until cleanup')
    records = {}
    for path in paths:
        data = path.read_bytes()
        if any(value.encode() in data for value in secrets):
            raise RuntimeError('Credential detected in submission; refusing export')
        records[path.relative_to(TASK).as_posix()] = dict(size=len(data), sha256=hashlib.sha256(data).hexdigest())
    temporary = destination.with_suffix('.partial')
    with tarfile.open(temporary, 'w:gz') as archive:
        for path in paths:
            relative = path.relative_to(TASK).as_posix()
            archive.add(path, arcname=relative, recursive=False)
    temporary.replace(destination)
    write_json(destination.with_suffix('.manifest.json'), records)


def become_subreaper():
    # Codex tools can start independent sessions; a process-group kill alone
    # does not stop their background engines. Adopt orphaned descendants here.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), 'Cannot supervise detached agent processes')


def stop_descendants():
    def children():
        parents = {}
        for path in Path('/proc').glob('[0-9]*/stat'):
            try:
                parents[int(path.parent.name)] = int(path.read_text().rsplit(')', 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                continue
        owned = {os.getpid()}
        while True:
            more = {pid for pid, parent in parents.items() if parent in owned} - owned
            if not more:
                return owned - {os.getpid()}
            owned.update(more)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in children():
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        if sig == signal.SIGTERM:
            time.sleep(1)
    while True:
        try:
            if os.waitpid(-1, os.WNOHANG)[0] == 0:
                break
        except ChildProcessError:
            break


def export_sessions(offsets, secrets):
    root = Path(os.environ['CODEX_HOME']) / 'sessions'
    target = OUT / 'sessions'
    target.mkdir(exist_ok=True)
    for path in sorted(root.rglob('*.jsonl')):
        offset = offsets.get(str(path), 0)
        if path.stat().st_size <= offset:
            continue
        with path.open('rb') as source:
            source.seek(offset)
            data = source.read(128 * 2**20 + 1)
        if len(data) > 128 * 2**20:
            raise RuntimeError('Native session exceeds export size limit')
        for value in secrets:
            data = data.replace(value.encode(), b'[REDACTED]')
        (target / path.name).write_bytes(data)


def agent(seconds, model, effort):
    import shlex
    from ultrafast_bench.runners.command_runtime import run
    prepare_inputs()
    become_subreaper()
    secrets = credential_values()
    offsets_path = Path('/tmp/usb-subscription-usage-offsets.json')
    offsets = json.loads(offsets_path.read_text())
    deadline = time.time() + seconds
    prompt = TASK / 'instruction.md'
    complete = OUT / 'prompt.txt'
    complete.write_text(prompt.read_text() + '\n\nYour active solve budget for this run is ' + str(seconds) +
        ' seconds. Keep iterating until the budget expires; save your final candidate in /task/starter/runtime and update /task/NOTES.md before finishing.'
        '\nData uses the read-only processed TP4 weight cache; raw safetensors are not present in this environment. '
        'Full public references, prefill snapshots, and prompts for all context tiers are provided.'
        '\nYour final source code will be evaluated by the official full verifier in a separate offline environment.'
        f'\nAgent deadline (Unix timestamp): {deadline:.0f}.\n')
    argv = ['usb-codex', 'exec', '--dangerously-bypass-approvals-and-sandbox', '--json',
            '-m', model, '-c', f'model_reasoning_effort="{effort}"',
            '-c', 'analytics.enabled=false', '-c', 'otel.metrics_exporter="none"',
            '-C', '/task', '-']
    spec = dict(run=shlex.join(argv) + ' < "$UFB_PROMPT_FILE"', resume=None, tty=False,
                required_env=[], quota_exit_codes=[])
    try:
        with open(os.devnull, 'wb') as sink:
            status = run(spec, complete, '/task', OUT / 'codex', seconds, destination=sink,
                         redact_values=secrets)
    finally:
        stop_descendants()
        secrets.extend(credential_values())  # Include any refreshed credential values.
        log = OUT / 'codex/command.log'
        if log.exists():
            data = log.read_bytes()
            for value in secrets:
                data = data.replace(value.encode(), b'[REDACTED]')
            log.write_bytes(data)
        export_sessions(offsets, secrets)
        pack_submission(OUT / 'submission.tar.gz', secrets)
        # Export experiment notes/reports, not tensor dumps or compilation caches.
        records = {}
        for directory in ('runs', 'work'):
            root = TASK / directory
            if not root.exists():
                continue
            for path in safe_files(root):
                if path.suffix not in {'.json', '.jsonl', '.md', '.txt', '.log', '.py', '.cu', '.cuh', '.h', '.cpp', '.sh'}:
                    continue
                if path.stat().st_size > 16 * 2**20:
                    continue
                data = path.read_bytes()
                for value in secrets:
                    data = data.replace(value.encode(), b'[REDACTED]')
                relative = path.relative_to(TASK)
                dest = OUT / 'experiments' / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
                records[str(relative)] = len(data)
        write_json(OUT / 'experiment-export.json', records)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['preflight', 'agent'])
    parser.add_argument('--seconds', type=int, default=1800)
    parser.add_argument('--model', default='gpt-6-astra')
    parser.add_argument('--effort', default='high')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    status = 1
    try:
        if args.mode == 'preflight':
            preflight()
            status = 0
        else:
            status = agent(args.seconds, args.model, args.effort)
        return status
    finally:
        write_json(OUT / 'worker.json', dict(mode=args.mode, started_at=started, finished_at=time.time(),
                                            exit_code=status))
        os.sync()


if __name__ == '__main__':
    sys.exit(main())
