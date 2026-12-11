"""Bounded Modal launcher. Default plan mode allocates no cloud resources."""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

from ultrafast_bench.modal import config
from ultrafast_bench.modal.inputs import digest, write_json


def helper_hashes():
    return {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("modal_*.py"))}


def billing_snapshot():
    data = subprocess.check_output([sys.executable, "-m", "modal", "billing", "summary", "--json"],
                                   text=True, timeout=40)
    return json.loads(data)


def billed_upper(snapshot):
    # The breakdown can update before the headline. Do not interpret a stale 0 as free usage.
    return max(float(snapshot.get("metered_cost", 0)), float(snapshot.get("billed_cost", 0)),
               sum(float(v) for v in snapshot.get("metered_cost_breakdown", {}).values()))


def preflight_gpu(args, manifest_sha):
    if not args.local_report or not args.cpu_report:
        raise RuntimeError("gpu-smoke requires local rehearsal and cloud CPU preflight reports")
    local = json.loads(args.local_report.read_text())
    cpu_run = json.loads(args.cpu_report.read_text())
    cpu = json.loads((args.cpu_report.parent / "artifacts" / "smoke.json").read_text())
    for kind, report, prepare_only in [("local", local, False), ("cloud CPU", cpu, True)]:
        if not (report.get("passed") and report.get("prepared_only") is prepare_only and
                not report.get("jit_preparation") and report.get("jit_preflight", {}).get("no_rebuild") and
                report.get("image") == args.image and report.get("manifest_sha256") == manifest_sha and
                report.get("helpers") == helper_hashes()):
            raise RuntimeError(f"Stale or unsuccessful {kind} preflight")
    if not (cpu_run.get("passed") and cpu_run.get("cleanup_verified") and cpu_run.get("mode") == "cpu-smoke"):
        raise RuntimeError("Cloud CPU cleanup has not been verified")
    measured = local["initial_resources"]
    memory_limit = measured.get("memory.max", measured.get("memory/memory.limit_in_bytes"))
    if memory_limit != str(config.MEMORY_LIMIT_MIB * 2**20):
        raise RuntimeError("Local rehearsal did not measure the required memory limit")
    if local.get("cpu_topology", {}).get("physical_cores") != config.CPU_LIMIT:
        raise RuntimeError("Local rehearsal did not use the required physical CPU count")
    local_inputs = json.loads((args.local_report.parent / "local-inputs.json").read_text())
    if not local_inputs.get("cold_page_cache") or local_inputs.get("method") != "private-reflink-inodes":
        raise RuntimeError("Local rehearsal lacks cold input evidence")
    inputs = json.loads((args.cpu_report.parent / "artifacts" / "inputs.json").read_text())
    # Conservatively add a full cloud hash/read pass to the measured local duration.
    projected = local["elapsed_seconds"] + inputs["verification"]["weights_read_seconds"]
    if projected > config.WORK_SECONDS - 60:
        raise RuntimeError(f"Projected cold startup/job ({projected:.0f}s) exceeds the work window")
    return dict(local_seconds=local["elapsed_seconds"], projected_seconds=projected)


async def collect(volume, run_id, target):
    from modal.volume import FileEntryType
    downloaded = 0
    for entry in await volume.listdir.aio("/" + run_id, recursive=True):
        if entry.type != FileEntryType.FILE:
            continue
        relative = Path(entry.path.lstrip("/")).relative_to(run_id)
        path = target / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        downloaded += entry.size
        if downloaded > 64 << 20:
            raise RuntimeError("Artifact limit exceeded; preserve the output Volume for inspection")
        with path.open("wb") as f:
            async for chunk in volume.read_file.aio(entry.path):
                f.write(chunk)


async def execute(args, manifest_sha, ledger, ledger_path, billing_before):
    import modal
    mode = args.mode
    run_id = f"{mode}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
    run_dir = args.state / run_id
    run_dir.mkdir()
    limits = config.resources(mode)
    maximum_cost = config.per_second(mode) * limits["timeout"]
    used = sum(r["reserved_or_upper_usd"] for r in ledger["runs"])
    accounted = max(used, billed_upper(billing_before))
    if accounted + maximum_cost + config.RESERVE_USD > config.BUDGET_USD:
        raise RuntimeError(f"Insufficient budget: used/reserved {accounted:.4f}, next maximum {maximum_cost:.4f}")
    fingerprint = hashlib.sha256(json.dumps(dict(image=args.image, manifest=manifest_sha,
                                                 resources=limits), sort_keys=True).encode()).hexdigest()
    for old in ledger["runs"]:
        if not old.get("cleanup_verified"):
            raise RuntimeError(f"Previous run has unresolved cleanup: {old['run_id']}")
        if mode == "gpu-smoke" and old["mode"] == mode and not old.get("passed") and old["fingerprint"] == fingerprint:
            raise RuntimeError("Same failed GPU configuration cannot be retried; fix and revalidate it first")
    record = dict(run_id=run_id, mode=mode, image=args.image, manifest_sha256=manifest_sha,
                  resources=limits, fingerprint=fingerprint, reserved_or_upper_usd=maximum_cost,
                  started_at=time.time(), passed=False, cleanup_verified=True, billing_before=billing_before)
    ledger["runs"].append(record)
    write_json(ledger_path, ledger)
    write_json(run_dir / "run.json", record)
    inputs = modal.Volume.from_name(args.volume, environment_name=config.ENVIRONMENT, version=2)
    outputs = modal.Volume.from_name(args.output_volume, environment_name=config.ENVIRONMENT,
                                     version=2, create_if_missing=True)
    app = modal.App("ultraspeed-modal-smoke")
    sandbox = None
    logs = []
    creation_started = time.monotonic()
    create_requested = False
    error = None
    try:
        await inputs.hydrate.aio()
        await outputs.hydrate.aio()
        with modal.enable_output():
            async with app.run.aio(environment_name=config.ENVIRONMENT):
                record["app_id"] = app.app_id
                write_json(run_dir / "run.json", record)
                image = modal.Image.from_registry(args.image, secret=modal.Secret.from_name(
                    "ghcr-pull", environment_name=config.ENVIRONMENT,
                    required_keys=["REGISTRY_USERNAME", "REGISTRY_PASSWORD"]))
                command = 'source /task/starter/runtime/env.sh; exec /opt/nmb/venv/bin/python -u '
                if mode == "verify-inputs":
                    command += '/opt/ultraspeed-modal/modal_inputs.py verify --root /data/inputs --manifest-sha256 "$MODAL_INPUT_SHA256"'
                else:
                    command += '/opt/ultraspeed-modal/modal_smoke.py --out /artifacts'
                    if mode == "cpu-smoke":
                        command += ' --prepare-only'
                try:
                    create_requested = True
                    record["cleanup_verified"] = False
                    write_json(ledger_path, ledger)
                    write_json(run_dir / "run.json", record)
                    sandbox = await asyncio.wait_for(modal.Sandbox.create.aio(
                        "bash", "-c", command, app=app, image=image, runtime="gvisor", block_network=True,
                        tags={"project": "ultraspeed-smoke", "run_id": run_id, "mode": mode},
                        env={"MODAL_INPUT_SHA256": manifest_sha, "MODAL_IMAGE_REF": args.image,
                             "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
                        volumes={"/data/inputs": inputs.with_mount_options(read_only=mode != "verify-inputs"),
                                 "/artifacts": outputs.with_mount_options(sub_path="/" + run_id)},
                        **limits), timeout=600)
                    record["sandbox_id"] = sandbox.object_id
                    record["created_at"] = time.time()
                    write_json(run_dir / "run.json", record)

                    async def stream(reader, path):
                        with path.open("w", buffering=1) as f:
                            async for line in reader:
                                f.write(line)
                                print(line, end="", flush=True)

                    logs = [asyncio.create_task(stream(sandbox.stdout, run_dir / "stdout.log")),
                            asyncio.create_task(stream(sandbox.stderr, run_dir / "stderr.log"))]
                    await asyncio.wait_for(sandbox.wait.aio(raise_on_termination=False), timeout=limits["timeout"] + 30)
                    record["exit_code"] = await sandbox.poll.aio()
                    if record["exit_code"] != 0:
                        raise RuntimeError(f"Sandbox exited {record['exit_code']}")
                finally:
                    # Resolve ambiguous create outcomes by tag; never issue a second create.
                    owned = [sandbox] if sandbox is not None else [s async for s in modal.Sandbox.list.aio(
                        app_id=app.app_id, tags={"run_id": run_id})]
                    for owned_sandbox in owned:
                        await asyncio.wait_for(owned_sandbox.terminate.aio(wait=True), timeout=60)
                        if await owned_sandbox.poll.aio() is None:
                            raise RuntimeError(f"Sandbox still running: {owned_sandbox.object_id}")
                    record["cleanup_verified"] = bool(owned)
                    if not owned:
                        record["cleanup_note"] = "Creation outcome unknown; no matching Sandbox visible yet"
                    record["terminated_at"] = time.time()
                    for task in logs:
                        try:
                            await asyncio.wait_for(task, timeout=10)
                        except asyncio.TimeoutError:
                            task.cancel()
                            record.setdefault("log_errors", []).append("Log stream did not close in time")
                        except Exception as log_error:
                            record.setdefault("log_errors", []).append(str(log_error))
                    if record["cleanup_verified"]:
                        record["reserved_or_upper_usd"] = min(
                            time.monotonic() - creation_started, limits["timeout"]) * config.per_second(mode)
        await collect(outputs, run_id, run_dir / "artifacts")
        if mode == "verify-inputs":
            raw = b"".join([b async for b in inputs.read_file.aio("/VERIFIED.json")])
            verified = json.loads(raw)
            if verified["manifest_sha256"] != manifest_sha:
                raise RuntimeError("Wrong cloud verification marker")
            write_json(run_dir / "verified.json", verified)
        else:
            smoke = json.loads((run_dir / "artifacts" / "smoke.json").read_text())
            if not smoke["passed"]:
                raise RuntimeError("Smoke result is unsuccessful")
        record["passed"] = True
    except BaseException as exc:
        error = exc
        record["error"] = f"{type(exc).__name__}: {exc}"
        if not create_requested:
            record["reserved_or_upper_usd"] = 0.0
        # Retrieval is CPU-side and happens after termination, including error runs.
        try:
            await collect(outputs, run_id, run_dir / "artifacts")
        except Exception as retrieval_error:
            record["artifact_error"] = str(retrieval_error)
    finally:
        record["finished_at"] = time.time()
        try:
            record["billing_after"] = await asyncio.to_thread(billing_snapshot)
        except Exception as billing_error:
            record["billing_error"] = str(billing_error)
        write_json(run_dir / "run.json", record)
        write_json(ledger_path, ledger)
        print(f"Run report: {run_dir / 'run.json'}", flush=True)
    if error:
        raise error


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["plan", "verify-inputs", "cpu-smoke", "gpu-smoke"], default="plan")
    p.add_argument("--image", help="GHCR digest reference; tags are rejected")
    p.add_argument("--volume")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--output-volume", default="ultraspeed-modal-smoke-results")
    p.add_argument("--state", type=Path, default=Path(__file__).resolve().parents[3] / "dist" / "modal-runs")
    p.add_argument("--local-report", type=Path)
    p.add_argument("--cpu-report", type=Path)
    args = p.parse_args()
    if args.mode == "plan":
        print(json.dumps(dict(budget_usd=config.BUDGET_USD, reserve_usd=config.RESERVE_USD,
                              resources=config.resources("gpu-smoke"), work_seconds=config.WORK_SECONDS,
                              maximum_gpu_run_usd=config.per_second("gpu-smoke") * config.GPU_TIMEOUT_SECONDS,
                              image=args.image, volume=args.volume), indent=2))
        return
    if importlib.metadata.version("modal") != config.SDK_VERSION:
        p.error(f"This entry point is validated with Modal {config.SDK_VERSION}")
    if not args.image or not re.fullmatch(r"ghcr\.io/[a-z0-9_./-]+@sha256:[0-9a-f]{64}", args.image):
        p.error("--image must be a pinned GHCR digest reference")
    if not args.volume or not args.manifest:
        p.error("--volume and --manifest are required")
    manifest_sha = digest(args.manifest)
    if args.mode == "gpu-smoke":
        print(json.dumps(preflight_gpu(args, manifest_sha)), flush=True)
    args.state.mkdir(parents=True, exist_ok=True)
    with (args.state / "ledger.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = args.state / "ledger.json"
        ledger = json.loads(path.read_text()) if path.exists() else dict(budget_usd=config.BUDGET_USD, runs=[])
        before = billing_snapshot()
        asyncio.run(execute(args, manifest_sha, ledger, path, before))


if __name__ == "__main__":
    main()
