"""Codex GPU solve on Modal, durable export, and a separate CPU admission check.

The cloud run has no GPU verifier. Exported submissions are verified on the
development host under its shared GPU queue.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time
from uuid import uuid4

from ultrafast_bench.modal import config as modal_config
from ultrafast_bench.modal.inputs import digest, write_json
from ultrafast_bench.modal import network
from ultrafast_bench.modal import subscription_agent as subscription
from ultrafast_bench.modal import subscription_login as login

ROOT = network.ROOT
STATE = ROOT / 'dist/modal-trials'
TASK = ROOT / 'tasks/dpsk-v41f-single-stream-decode'
BASE_IMAGE = 'ghcr.io/a-suozhang/ultraspeed-bench-modal@sha256:e07716c8dfc04bcb29fec2d6688c61fd1d94030d9f238a9eba799cd479af8982'
WEIGHTS_VOLUME = 'ufb-data'
WEIGHTS_SHA256 = '507fc6f220d7564b130ea70c9aade72a5abac417fe7d73df75f2b379e761696d'
RESULTS_VOLUME = 'ultraspeed-modal-trial-results'
NSYS = Path('/opt/nvidia/nsight-systems-cli/2026.2.1')
# Current public GPU price, with higher non-preemptible CPU/RAM rates as an upper bound.
# https://modal.com/pricing, checked 2026-12-02 Asia/Shanghai. Old smoke ledgers are unchanged.
RATES = dict(gpu=0.002497, cpu=0.00003942, memory_gib=0.00000667)
ENV = dict(NMB_PY='/opt/nmb/venv/bin/python', NMB_CKPT='/data/ckpt', NMB_REF='/data/reference_data',
           NMB_WCACHE='/data/weights_cache', FLASHINFER_CUBIN_DIR='/data/flashinfer_cubins',
           HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONUNBUFFERED='1',
           OMP_NUM_THREADS='1', MAX_JOBS='8', PYTHONPATH='/opt/ultraspeed/src')
FILES = ['src/ultrafast_bench/__init__.py', 'src/ultrafast_bench/modal/__init__.py',
         'src/ultrafast_bench/modal/trial_worker.py', 'src/ultrafast_bench/modal/inputs.py',
         'src/ultrafast_bench/modal/subscription_check.py', 'src/ultrafast_bench/modal/subscription_usage.py',
         'src/ultrafast_bench/runners/__init__.py', 'src/ultrafast_bench/runners/command_runtime.py',
         'src/ultrafast_bench/usage/__init__.py', 'src/ultrafast_bench/usage/llm_usage.py',
         'scripts/run/codex_stdio.sh', 'configs/model-prices.json']


def limits(mode, seconds):
    if mode == 'preflight':
        return dict(cpu=(0.125, 4), memory=(128, 8192), timeout=1500)
    return dict(cpu=(16, 16), memory=(524288, 524288), gpu=modal_config.GPU, timeout=seconds + 300)


def reservation(mode, seconds):
    resources = limits(mode, seconds)
    rate = RATES['cpu'] * resources['cpu'][1] + RATES['memory_gib'] * resources['memory'][1] / 1024
    if resources.get('gpu'):
        rate += 4 * RATES['gpu']
    return resources['timeout'] * rate


def stage(args):
    """Upload public data only; no Sandbox, GPU, or model request is created."""
    import modal
    root = args.reference.resolve()
    manifest = dict(schema=1, kind='full-public-reference', files={})
    for path in sorted(root.rglob('*')):
        if not path.is_file():
            continue
        before = path.stat()
        relative = 'reference_data/' + path.relative_to(root).as_posix()
        manifest['files'][relative] = dict(size=before.st_size, sha256=digest(path))
        if (before.st_size, before.st_mtime_ns) != (path.stat().st_size, path.stat().st_mtime_ns):
            raise RuntimeError(f'Reference changed during hashing: {relative}')
    if not manifest['files'] or 'reference_data/prompt_131072.json' not in manifest['files']:
        raise ValueError('Incomplete public reference source')
    local = STATE / 'reference-manifest.json'
    write_json(local, manifest)
    checksum = digest(local)
    name = 'ultraspeed-full-reference-' + checksum[:16]
    volume = modal.Volume.from_name(name, environment_name=args.env, create_if_missing=True, version=2)
    volume.hydrate()
    existing = {f.path.lstrip('/'): f.size for f in volume.listdir('/', recursive=True)}
    with volume.batch_upload() as batch:
        for relative, record in manifest['files'].items():
            if relative in existing:
                if existing[relative] != record['size']:
                    raise RuntimeError(f'Existing reference size mismatch: {relative}')
                continue
            batch.put_file(root / Path(relative).relative_to('reference_data'), '/' + relative)
        if 'manifest.json' not in existing:
            batch.put_file(local, '/manifest.json')
    receipt = dict(volume=name, volume_id=volume.object_id, manifest_sha256=checksum,
                   bytes=sum(item['size'] for item in manifest['files'].values()), files=len(manifest['files']))
    write_json(STATE / 'reference.json', receipt)
    print(json.dumps(receipt), flush=True)


def image_inputs(*, base_image=BASE_IMAGE, nsys_dir=None, include_payload=False):
    paths = [ROOT / name for name in FILES] + [network.POLICY, *network.PROXY_FILES]
    paths += [ROOT / name for name in ('src/ultrafast_bench/modal/network.py', 'src/ultrafast_bench/network/routes.py',
                                      'configs/harnesses/codex.toml', 'configs/llms/gpt-6-astra-chatgpt.toml')]
    paths += [TASK / 'task.toml']
    paths += [path for path in (TASK / 'tests').rglob('*') if path.is_file() and
              '__pycache__' not in path.parts and path.suffix != '.pyc']
    nsys_hashes = {}
    if nsys_dir is not None and Path(nsys_dir).is_dir():
        nsys_path = Path(nsys_dir)
        nsys_hashes = {str(p.relative_to(nsys_path)): digest(p) for p in sorted(nsys_path.rglob('*'))
                       if p.is_file() and 'documentation' not in p.relative_to(nsys_path).parts}
    payload_sha = None
    if include_payload:
        manifest_path = TASK / 'tests/trusted_manifest.json'
        payload_sha = digest(manifest_path) if manifest_path.is_file() else digest(TASK / 'instruction.md')
    return dict(base=base_image, recipe_sha256=digest(Path(__file__)),
                nsys=nsys_hashes, payload_sha256=payload_sha,
                files={str(p.relative_to(ROOT)): digest(p) for p in sorted(set(paths))})


def build_images(app, inputs, *, base_image=BASE_IMAGE, ghcr_secret=None, nsys_dir=None, include_payload=False):
    import modal
    cache = STATE / 'images.json'
    if cache.exists():
        previous = json.loads(cache.read_text())
        if previous.get('inputs') == inputs:
            return previous
    pull = (modal.Secret.from_name(ghcr_secret, required_keys=['REGISTRY_USERNAME', 'REGISTRY_PASSWORD'])
            if ghcr_secret else None)
    image = modal.Image.from_registry(base_image, secret=pull)
    if include_payload:
        payload_dir = TASK / 'environment/payload'
        if not (payload_dir / 'starter/runtime').is_dir():
            raise RuntimeError('Missing task payload; run `bash scripts/build/build_harbor_task.sh` first')
        image = image.add_local_dir(payload_dir, '/task', copy=True)
    has_nsys = nsys_dir is not None and Path(nsys_dir).is_dir()
    if has_nsys:
        image = image.add_local_dir(nsys_dir, '/opt/nsight-systems', copy=True, ignore=['documentation/**'])
    for relative in FILES:
        image = image.add_local_file(ROOT / relative, '/opt/ultraspeed/' + relative, copy=True)
    setup_cmd = ('mkdir -p /opt/usb-network; '
                 'ln -sf /opt/ultraspeed/scripts/run/codex_stdio.sh /usr/local/bin/usb-codex; '
                 'chmod 755 /opt/ultraspeed/scripts/run/codex_stdio.sh')
    if has_nsys:
        setup_cmd += ('; ln -sfn ../target-linux-x64/nsys /opt/nsight-systems/bin/nsys'
                      '; ln -sf /opt/nsight-systems/bin/nsys /usr/local/bin/nsys'
                      '; nsys --version')
    if include_payload:
        setup_cmd += ('; cd /task && if [ ! -d .git ]; then git init -q && git add -A && '
                      'git -c user.name=bench -c user.email=bench@localhost commit -qm base; fi')
    image = image.run_commands(setup_cmd).env(ENV)
    # Only the CPU preflight image contains the trusted verifier files.
    admission = image.add_local_dir(TASK / 'tests', '/tests', copy=True,
                                    ignore=['**/__pycache__/**', '**/*.pyc'])
    manifest = dict(inputs=inputs, agent=image.build(app=app).object_id,
                    preflight=admission.build(app=app).object_id,
                    proxy=network.proxy_image(app).object_id)
    write_json(cache, manifest)
    return manifest


def collect(volume, remote, target):
    from modal.volume import FileEntryType
    entries = [e for e in volume.listdir('/' + remote, recursive=True) if e.type == FileEntryType.FILE]
    if sum(e.size for e in entries) > 2 * 2**30:
        raise RuntimeError('Export exceeds 2 GiB; artifacts remain in the results Volume')
    for entry in entries:
        relative = Path(entry.path.lstrip('/')).relative_to(remote)
        if '..' in relative.parts:
            raise RuntimeError('Unsafe results path')
        path = target / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('wb') as destination:
            for chunk in volume.read_file(entry.path):
                destination.write(chunk)
    write_json(target / 'export-manifest.json', {
        str(path.relative_to(target)): dict(size=path.stat().st_size, sha256=digest(path))
        for path in sorted(target.rglob('*')) if path.is_file() and path.name != 'export-manifest.json'})


def exec_checked(box, argv, timeout):
    process = box.exec(*argv, timeout=timeout)
    process.stdin.write_eof()
    process.stdin.drain()
    status = process.wait()
    stdout, stderr = process.stdout.read(), process.stderr.read()
    if status:
        raise RuntimeError(f'Pre-agent command failed ({status}): {stderr[-1500:]}')
    return stdout


def execute(args):
    import modal
    from ultrafast_bench.modal.agent_smoke import NETWORK_CHECK, CLI_CHECK
    from ultrafast_bench.cli import load
    login.require_sdk()
    unified_volume = getattr(args, 'volume', None)
    base_image = getattr(args, 'image', None) or BASE_IMAGE
    ghcr_secret = getattr(args, 'ghcr_secret', None)
    results_volume_name = getattr(args, 'results_volume', None) or RESULTS_VOLUME
    nsys_dir = getattr(args, 'nsys', None)
    if nsys_dir is None and NSYS.is_dir():
        nsys_dir = NSYS
    include_payload = bool(getattr(args, 'copy_task', False) or unified_volume)
    reference = (dict(volume=unified_volume, layout='unified') if unified_volume
                 else json.loads((STATE / 'reference.json').read_text()))
    inputs = image_inputs(base_image=base_image, nsys_dir=nsys_dir, include_payload=include_payload)
    if args.mode == 'run':
        prior = json.loads((STATE / 'preflight.json').read_text())
        if not (prior.get('passed') and prior.get('cleanup_verified') and prior.get('inputs') == inputs and
                prior.get('reference') == reference and prior.get('model') == args.model and
                prior.get('reasoning_effort') == args.effort and prior.get('network', {}).get('direct_ip_blocked')):
            raise ValueError('Current images and inputs require a passing V1 CPU preflight')
    credential = args.credential or login.default_credential('codex', args.env)
    auth = modal.Volume.from_name(credential, environment_name=args.env, version=2)
    auth.hydrate()
    app = modal.App.lookup(subscription.APP_NAME, environment_name=args.env, create_if_missing=True)
    results = modal.Volume.from_name(results_volume_name, environment_name=args.env, version=2, create_if_missing=True)
    if unified_volume:
        data_vol = modal.Volume.from_name(unified_volume, environment_name=args.env, version=2)
        mount_volumes = {'/data': data_vol.with_mount_options(read_only=True),
                         subscription.CODEX_DIR: auth,
                         '/artifacts': results.with_mount_options(sub_path='/' + '{run_id}')}
        extra_env = {'MODAL_UNIFIED_DATA': '1'}
    else:
        weight = modal.Volume.from_name(WEIGHTS_VOLUME, environment_name=args.env, version=2)
        ref = modal.Volume.from_name(reference['volume'], environment_name=args.env, version=2)
        mount_volumes = {'/data/inputs': weight.with_mount_options(read_only=True),
                         '/data/full-reference': ref.with_mount_options(read_only=True),
                         subscription.CODEX_DIR: auth,
                         '/artifacts': results.with_mount_options(sub_path='/' + '{run_id}')}
        extra_env = {'MODAL_INPUT_SHA256': WEIGHTS_SHA256,
                     'MODAL_REFERENCE_SHA256': reference['manifest_sha256']}
    resources = limits(args.mode, args.seconds)
    run_id = 'codex-' + args.mode + '-' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '-' + uuid4().hex[:6]
    mount_volumes['/artifacts'] = results.with_mount_options(sub_path='/' + run_id)
    directory = STATE / run_id
    directory.mkdir(parents=True)
    record = dict(run_id=run_id, mode=args.mode, inputs=inputs, reference=reference,
                  weights_volume=unified_volume or WEIGHTS_VOLUME,
                  weights_sha256=None if unified_volume else WEIGHTS_SHA256,
                  resources=resources,
                  agent_seconds=args.seconds, model=args.model, reasoning_effort=args.effort,
                  reserved_usd=reservation(args.mode, args.seconds), budget_usd=args.budget_usd,
                  passed=False, cleanup_verified=True, started_at=time.time(), verify='deferred-to-development-host',
                  pricing_source='https://modal.com/pricing', pricing_upper_per_second=RATES)
    ledger_path = STATE / 'ledger.json'
    with (STATE / 'ledger.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else dict(reserve_usd=3.0, runs=[])
        if any(not r.get('cleanup_verified') for r in ledger['runs']):
            raise RuntimeError('Previous cloud cleanup is unresolved')
        if args.mode == 'run' and any(r['mode'] == 'run' for r in ledger['runs']):
            raise RuntimeError('A GPU trial is already recorded; no automatic paid rerun')
        if ledger['reserve_usd'] + sum(r['reserved_usd'] for r in ledger['runs']) + record['reserved_usd'] > args.budget_usd:
            raise ValueError('Trial would exceed the cumulative budget')
        ledger['runs'].append(record)
        def save():
            write_json(ledger_path, ledger)
            write_json(directory / 'run.json', record)
        save()
        box = sidecar = None
        try:
            images = build_images(app, inputs, base_image=base_image, ghcr_secret=ghcr_secret,
                                  nsys_dir=nsys_dir, include_payload=include_payload)
            record['images'] = images
            # Initialize this run's isolated results subdirectory before mounting it.
            with results.batch_upload() as batch:
                batch.put_file(directory / 'run.json', '/' + run_id + '/launch.json')
            record['cleanup_verified'] = False
            record['create_requested_at'] = time.time()
            save()
            box = modal.Sandbox.create('sleep', 'infinity', app=app,
                name='codex-' + auth.object_id, tags={'project': 'ultraspeed-trial', 'run_id': run_id},
                image=modal.Image.from_id(images['preflight' if args.mode == 'preflight' else 'agent']),
                runtime='gvisor', workdir='/task', outbound_cidr_allowlist=[],
                volumes=mount_volumes,
                env={**ENV, **network.ENV, 'CODEX_HOME': subscription.CODEX_DIR, **extra_env}, **resources)
            record.update(sandbox_id=box.object_id, created_at=time.time())
            save()
            routes = network.model_routes(load('llms', 'gpt-6-astra-chatgpt')['allow_hosts'], [])
            sidecar = network.attach(box, modal.Image.from_id(images['proxy']), routes)
            record['network'] = json.loads(exec_checked(box, ['python3', '-c', NETWORK_CHECK], 90))
            exec_checked(box, ['python3', '/opt/ultraspeed/src/ultrafast_bench/modal/subscription_check.py', 'codex'], 60)
            exec_checked(box, subscription.USAGE_COMMAND + ['snapshot', 'codex'], 30)
            if args.mode == 'preflight':
                exec_checked(box, ['python3', '-c',
                    'from ultrafast_bench.modal.trial_worker import become_subreaper; become_subreaper()'], 15)
                expected_tree = json.loads((TASK / 'tests/trusted_manifest.json').read_text())['payload_tree_sha256']
                actual_tree = exec_checked(box, ['python3', '/tests/trust.py', 'tree-hash', '/task/starter/runtime'], 30).strip()
                if actual_tree != expected_tree:
                    raise RuntimeError('GPU image starter differs from the trusted task payload')
                record['starter_tree_sha256'] = actual_tree
                reply = exec_checked(box, ['python3', '-c', CLI_CHECK, 'codex', 'usb-codex', 'exec',
                    '--ephemeral', '-m', args.model, '-c', f'model_reasoning_effort="{args.effort}"',
                    'Reply exactly OK.'], 120)
                record['model_preflight'] = json.loads(reply)
                save()
                if not record['model_preflight']['reply_ok']:
                    raise RuntimeError('Selected Codex model failed CPU admission: ' +
                                       record['model_preflight']['diagnostic'])
            argv = ['bash', '-c', 'source /task/starter/runtime/env.sh; exec "$@"', 'bash',
                    ENV['NMB_PY'], '/opt/ultraspeed/src/ultrafast_bench/modal/trial_worker.py',
                    'preflight' if args.mode == 'preflight' else 'agent',
                    '--seconds', str(args.seconds), '--model', args.model, '--effort', args.effort]
            record['worker_started_at'] = time.time()
            save()
            print(json.dumps(dict(event='worker_started', run_id=run_id, sandbox_id=box.object_id,
                                  mode=args.mode, seconds=args.seconds)), flush=True)
            process = box.exec(*argv, timeout=resources['timeout'] - 120)
            process.stdin.write_eof()
            process.stdin.drain()
            record['exit_code'] = process.wait()
            record['worker_finished_at'] = time.time()
            (directory / 'worker.stdout').write_text(process.stdout.read())
            (directory / 'worker.stderr').write_text(process.stderr.read())
            record['passed'] = record['exit_code'] in ((0,) if args.mode == 'preflight' else (0, 124))
            usage = exec_checked(box, subscription.USAGE_COMMAND + ['collect', 'codex'], 30)
            write_json(directory / 'usage-summary.json', json.loads(usage))
            exec_checked(box, ['sync'], 30)
        except BaseException as error:
            record['error'] = f'{type(error).__name__}: {error}'
            raise
        finally:
            try:
                if sidecar is not None:
                    try:
                        network.save_audit(sidecar, directory / 'network', routes)
                    except Exception as error:
                        record['audit_error'] = f'{type(error).__name__}: {error}'
                        record['passed'] = False
            finally:
                if box is None and record.get('create_requested_at'):
                    # An ambiguous create can still have allocated resources.
                    matches = list(modal.Sandbox.list(app_id=app.object_id, tags={'run_id': run_id}))
                    for match in matches:
                        match.terminate(wait=True)
                    record['cleanup_verified'] = not list(modal.Sandbox.list(app_id=app.object_id, tags={'run_id': run_id}))
                elif box is not None:
                    box.terminate(wait=True)
                    record['cleanup_verified'] = box.poll() is not None
                record['finished_at'] = time.time()
                save()
                try:
                    if record.get('create_requested_at'):
                        collect(results, run_id, directory / 'artifacts')
                finally:
                    save()
        if args.mode == 'preflight':
            evidence = json.loads((directory / 'artifacts/preflight.json').read_text())
            record['passed'] = bool(record['passed'] and evidence['passed'])
            save()
            write_json(STATE / 'preflight.json', record)
        elif not (directory / 'artifacts/submission.tar.gz').is_file():
            record['passed'] = False
            save()
            raise RuntimeError('Agent did not export a submission; inspect saved cloud artifacts')
        print(json.dumps(dict(event='exported', directory=str(directory), passed=record['passed'],
                              cleanup_verified=record['cleanup_verified'])), flush=True)
        return 0 if record['passed'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['plan', 'stage', 'preflight', 'run', 'export'], default='plan', nargs='?')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--seconds', type=int, default=1800)
    parser.add_argument('--budget-usd', type=float, default=35)
    parser.add_argument('--model', default='gpt-6-astra')
    parser.add_argument('--effort', choices=['low', 'medium', 'high', 'max'], default='high')
    parser.add_argument('--credential')
    parser.add_argument('--env', default='main')
    parser.add_argument('--volume', help='Unified Modal Volume (created by stage-hf) mounted read-only at /data')
    parser.add_argument('--results-volume', default=RESULTS_VOLUME, help='Modal Volume storing run artifacts')
    parser.add_argument('--image', default=BASE_IMAGE, help='Base task container image ref')
    parser.add_argument('--ghcr-secret', default=None, help='Optional Modal Secret name for private GHCR pulls')
    parser.add_argument('--nsys', type=Path, default=None, help='Optional host Nsight Systems directory to copy into image')
    parser.add_argument('--copy-task', action='store_true', help='Copy local tasks/.../environment/payload into /task')
    parser.add_argument('--reference', type=Path, default=Path('/data/ufb/reference_data'))
    parser.add_argument('--run-id', help='Existing run to re-export; allocates no Sandbox')
    args = parser.parse_args()
    if not 1 <= args.seconds <= 28800 or args.budget_usd <= 0:
        parser.error('Invalid runtime or budget')
    STATE.mkdir(parents=True, exist_ok=True)
    # CPU admission must exercise the same V1 Sidecar path used by GPU Sandboxes.
    os.environ['MODAL_SANDBOX_V2'] = '0'
    if args.mode == 'export':
        import modal
        if not args.run_id or Path(args.run_id).name != args.run_id:
            parser.error('--run-id must identify an existing run')
        volume = modal.Volume.from_name(args.results_volume, environment_name=args.env, version=2)
        collect(volume, args.run_id, STATE / args.run_id / 'artifacts')
        return 0
    if args.mode == 'plan' or not args.execute:
        print(json.dumps(dict(agent_seconds=args.seconds, cloud_verify=False, resources=limits('run', args.seconds),
            model=args.model, reasoning_effort=args.effort, budget_usd=args.budget_usd,
            planned_upper_usd=3 + reservation('preflight', args.seconds) + reservation('run', args.seconds),
            pricing_source='https://modal.com/pricing'), indent=2))
        return 0
    return stage(args) if args.mode == 'stage' else execute(args)


if __name__ == '__main__':
    sys.exit(main())
