"""One resident TP4 startup and one A/B job; shared by local and Modal runs."""
from __future__ import annotations

import argparse
from contextlib import suppress
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from types import SimpleNamespace

from ultrafast_bench.modal import config
from ultrafast_bench.modal.inputs import digest, prepare, write_json

RT = Path("/task/starter/runtime")


def helper_hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(__file__).parent.glob("modal_*.py"))}


def memory_sample():
    out = dict(time=time.time())
    for name in ("memory.current", "memory.peak", "memory.max", "memory.stat", "memory.events",
                 "cpu.stat", "cpu.pressure", "memory.pressure",
                 "memory/memory.usage_in_bytes", "memory/memory.max_usage_in_bytes",
                 "memory/memory.limit_in_bytes", "memory/memory.stat", "memory/memory.failcnt"):
        try:
            out[name] = (Path("/sys/fs/cgroup") / name).read_text().strip()
        except OSError:
            pass
    return out


def cpu_topology():
    try:
        cpus = sorted(os.sched_getaffinity(0))
    except OSError:
        return dict(logical_cpus=None, physical_cores=None)
    try:
        physical = set()
        for cpu in cpus:
            root = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
            physical.add(((root / "physical_package_id").read_text().strip(),
                          (root / "core_id").read_text().strip()))
        return dict(logical_cpus=cpus, physical_cores=len(physical))
    except OSError:
        return dict(logical_cpus=cpus, physical_cores=None)


def jit_preflight(input_root, cache_root, metadata_path):
    metadata = json.loads(metadata_path.read_text())
    actual = str(input_root.resolve())
    if metadata.get("input_realpath") != actual:
        raise RuntimeError(f"JIT input path differs: baked={metadata.get('input_realpath')}, actual={actual}")
    builds = metadata.get("builds", {})
    if not builds:
        raise RuntimeError("Image has no verified JIT builds")
    for relative, expected in builds.items():
        path = cache_root / relative
        if digest(path) != expected:
            raise RuntimeError(f"JIT build specification changed: {relative}")
        check = subprocess.run(["ninja", "-n", "-C", str(path.parent)],
                               text=True, capture_output=True, timeout=15, check=True)
        if "ninja: no work to do." not in check.stdout:
            raise RuntimeError(f"JIT cache would rebuild {relative}: {check.stdout[-2000:]}")
    return dict(input_realpath=actual, builds_checked=len(builds), no_rebuild=True)


def reject_runtime_compilation(seen):
    # Allow tiny driver/launcher builds; stop an unexpected cold CUDA build early.
    live = set()
    now = time.monotonic()
    for path in Path("/proc").glob("[0-9]*/comm"):
        try:
            name = path.read_text().strip()
        except OSError:
            continue
        if name in {"nvcc", "cicc", "ptxas", "cc1plus"}:
            pid = path.parent.name
            live.add(pid)
            started = seen.setdefault(pid, now)
            if now - started > config.MAX_RUNTIME_COMPILE_SECONDS:
                raise RuntimeError(f"Runtime compiler {name} exceeded {config.MAX_RUNTIME_COMPILE_SECONDS}s "
                                   f"(PID {pid}); rebuild locally")
    for pid in set(seen) - live:
        del seen[pid]


def verify_result(out, first_token, vocab_size):
    ranks = [json.loads((out / f"iter1.rank{r}.json").read_text()) for r in range(4)]
    sequences = [r["samples"][0]["tokens"] for r in ranks[0]]
    for rank, records in enumerate(ranks):
        if [r["variant"] for r in records] != ["base", "cand", "cand", "base"]:
            raise RuntimeError(f"Unexpected rank {rank} visit sequence")
        for visit, rec in enumerate(records):
            if rec["kind"] != "time" or rec["context"] != 1242 or len(rec["samples"]) != 1:
                raise RuntimeError(f"Unexpected rank {rank} sample")
            if rec["n_nodes"] <= 0:
                raise RuntimeError(f"Empty rank {rank} CUDA graph")
            s = rec["samples"][0]
            if not all(math.isfinite(s[k]) and s[k] > 0 for k in ("ms", "ms_per_round")):
                raise RuntimeError(f"Invalid rank {rank} timing")
            tokens = s["tokens"]
            if not (0 < s["rounds"] <= 6 and 1 < len(tokens) <= 32 and tokens[0] == first_token and
                    all(type(t) is int and 0 <= t < vocab_size for t in tokens)):
                raise RuntimeError(f"Invalid rank {rank} decode")
            if tokens != sequences[visit] or s["rounds"] != ranks[0][visit]["samples"][0]["rounds"]:
                raise RuntimeError("Cross-rank output differs within the same visit")
    for name in ("iter1.json", "iter1.md", "iter1.manifest.json"):
        if not (out / name).stat().st_size:
            raise RuntimeError(f"Missing result artifact: {name}")
    responses = list((out / "abd" / "outbox").glob("*.json"))
    if len(responses) != 1 or json.loads(responses[0].read_text())["error"] is not None:
        raise RuntimeError("Expected exactly one successful resident A/B job")
    # Free-running trajectories can diverge; report this instead of treating an
    # infrastructure smoke as the formal T1.2/T1.3/T1.4 correctness evaluation.
    return dict(ranks=4, visits_per_rank=4, jobs=1, token_sequences=sequences,
                cross_rank_tokens_equal=True,
                tokens_equal_across_visits=all(s == sequences[0] for s in sequences),
                correctness_scope="startup_and_one_ab_job; formal_verifier_not_run")


def cache_load_evidence(log):
    # Engine intentionally suppresses detailed cache logs on ranks 1..3. Its
    # unmodified loader can complete only through the cache: prepare() checks
    # every indexed cache file and proves that raw fallback shards are absent.
    if not any("[rank0] all weights loaded" in line and "from cache" in line for line in log.splitlines()):
        raise RuntimeError("Rank 0 did not confirm a processed cache hit")
    for rank in range(4):
        if len(re.findall(rf"\[rank{rank} \d{{2}}:\d{{2}}:\d{{2}}\] weights \d+s", log)) != 1:
            raise RuntimeError(f"Expected exactly one completed weight load on rank {rank}")
    return dict(ranks=4, loads_per_rank=1, rank0_explicit_cache_hit=True,
                other_ranks="Completed the unchanged loader with no raw checkpoint fallback available")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work-seconds", type=int, default=config.WORK_SECONDS)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--warmup", action="store_true", help="Local JIT preparation; never a GPU admission report")
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "smoke.json").exists():
        raise RuntimeError("Refusing to reuse a previous output directory")
    started = time.monotonic()
    deadline = started + a.work_seconds
    server = client = None
    compilers = {}
    stop_monitor = threading.Event()
    report = dict(passed=False, prepared_only=a.prepare_only, jit_preparation=a.warmup, started_at=time.time(),
                  manifest_sha256=os.environ["MODAL_INPUT_SHA256"], helpers=helper_hashes(),
                  image=os.environ.get("MODAL_IMAGE_REF"),
                  initial_resources=memory_sample(), cpu_topology=cpu_topology(), phases={})

    def remaining():
        value = deadline - time.monotonic()
        if value <= 0:
            raise TimeoutError("Work deadline reached; stop and release resources")
        return value

    def monitor():
        with (out / "resources.jsonl").open("w", buffering=1) as f:
            while not stop_monitor.is_set():
                f.write(json.dumps(memory_sample()) + "\n")
                stop_monitor.wait(2)

    def interrupted(signum, _frame):
        raise InterruptedError(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()
    try:
        prepare(SimpleNamespace(root="/data/inputs", manifest_sha256=report["manifest_sha256"], runtime=str(RT),
                                alias_root="/data/weights_cache", report=str(out / "inputs.json")))
        os.environ.update(NMB_CKPT="/data/ckpt", NMB_WCACHE="/data/weights_cache",
                          NMB_REF="/data/reference_data", FLASHINFER_CUBIN_DIR="/data/flashinfer_cubins",
                          OMP_NUM_THREADS="1", MAX_JOBS="8", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        if not a.warmup:
            report["jit_preflight"] = jit_preflight(
                Path("/data/inputs"), Path("/task/cache"), Path(__file__).with_name("modal-jit-cache.json"))
        subprocess.run([sys.executable, "dev/variant.py", "new", "modal_smoke"], cwd=RT,
                       check=True, timeout=remaining())
        candidate = (RT / "../../work/modal_smoke").resolve()
        report["candidate_source_sha256"] = {}
        for name in ("blocks.py", "kern.py"):
            expected = digest(RT / "engine" / name)
            if digest(candidate / name) != expected:
                raise RuntimeError(f"Candidate is not an unchanged baseline copy: {name}")
            report["candidate_source_sha256"][name] = expected
        sys.path.insert(0, str(RT / "dev"))
        import ab
        findings = ab.static_findings([("base", "engine"), ("cand", "../../work/modal_smoke")])
        if findings:
            raise RuntimeError(f"T0.4 static findings: {findings}")
        # The resident Gloo group uses loopback TCP even with cloud egress blocked.
        with socket.socket() as listener:
            listener.settimeout(5)
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            with socket.create_connection(listener.getsockname(), timeout=5) as client_socket:
                connection, _ = listener.accept()
                with connection:
                    connection.settimeout(5)
                    client_socket.sendall(b"modal-loopback")
                    if connection.recv(64) != b"modal-loopback":
                        raise RuntimeError("Loopback TCP preflight failed")
        report["loopback_tcp"] = True
        report["phases"]["prepared_seconds"] = time.monotonic() - started
        if a.prepare_only:
            report["passed"] = True
            print("CPU_PREFLIGHT_OK", flush=True)
            return
        gpu_info = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"],
            text=True, timeout=min(30, remaining()))
        (out / "gpus.txt").write_text(gpu_info)
        if len(gpu_info.strip().splitlines()) != 4:
            raise RuntimeError(f"Expected four GPUs: {gpu_info}")
        print(gpu_info, flush=True)
        serve_dir = out / "abd"
        server = subprocess.Popen(
            [sys.executable, "-u", "dev/ab.py", "--serve", str(serve_dir), "--max-ctx", "2048",
             "--max-rounds", "6", "--idle-timeout", "120"], cwd=RT,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)

        def stream():
            with (out / "engine.log").open("w", buffering=1) as f:
                for line in server.stdout:
                    f.write(line)
                    print(line, end="", flush=True)

        stream_thread = threading.Thread(target=stream, daemon=True)
        stream_thread.start()
        ready_path = serve_dir / "READY"
        while not ready_path.exists():
            remaining()
            if not a.warmup:
                reject_runtime_compilation(compilers)
            if server.poll() is not None:
                raise RuntimeError(f"Engine exited before READY: {server.returncode}")
            time.sleep(0.5)
        ready = json.loads(ready_path.read_text())
        rank0_stat = Path(f"/proc/{ready['pid']}/stat").read_text().split()[21]
        engine_log = (out / "engine.log").read_text()
        report["cache_load_evidence"] = cache_load_evidence(engine_log)
        report["ready"] = ready
        report["phases"]["ready_seconds"] = time.monotonic() - started
        print("RESIDENT_READY", json.dumps(ready), flush=True)
        with (out / "client.log").open("w", buffering=1) as client_log:
            client = subprocess.Popen(
                [sys.executable, "-u", "dev/ab.py", "--server", str(serve_dir), "--out", str(out / "iter1"),
                 "--variants", "base=engine,cand=../../work/modal_smoke", "--contexts", "1242", "--tf", "0",
                 "--repeats", "1", "--cycles", "1", "--budget", "32", "--max-rounds", "6",
                 "--timeout", str(max(1, int(remaining()) - 10))], cwd=RT,
                stdout=client_log, stderr=subprocess.STDOUT, start_new_session=True)
            while client.poll() is None:
                remaining()
                if not a.warmup:
                    reject_runtime_compilation(compilers)
                if server.poll() is not None:
                    raise RuntimeError("Resident engine exited during its only job")
                time.sleep(0.5)
            if client.returncode:
                raise RuntimeError(f"A/B client failed: {client.returncode}; see client.log")
        print((out / "client.log").read_text(), flush=True)
        reference = json.loads(Path("/data/reference_data/ref_1242_L300.json").read_text())
        model_config = json.loads(Path("/data/ckpt/config.json").read_text())
        report["result"] = verify_result(out, reference["output_ids"][0], model_config["text_config"]["vocab_size"])
        if json.loads(ready_path.read_text()) != ready or Path(f"/proc/{ready['pid']}/stat").read_text().split()[21] != rank0_stat:
            raise RuntimeError("Resident rank 0 changed during the job")
        report["phases"]["iteration_seconds"] = time.monotonic() - started
        write_json(serve_dir / "inbox" / "shutdown.json", dict(kind="shutdown"))
        server.wait(timeout=min(30, remaining()))
        stream_thread.join(timeout=3)
        if server.returncode or json.loads((serve_dir / "STOPPED").read_text())["n_jobs"] != 1:
            raise RuntimeError("Resident engine did not finish exactly one job")
        report["passed"] = True
        print("ONE_ITER_OK", flush=True)
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        for proc in (client, server):
            if proc is not None and proc.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5)
        stop_monitor.set()
        monitor_thread.join(timeout=3)
        report.update(elapsed_seconds=time.monotonic() - started, final_resources=memory_sample())
        write_json(out / "smoke.json", report)


if __name__ == "__main__":
    main()
