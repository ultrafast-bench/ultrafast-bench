"""Run development measurements from the Git sources recorded in the Harbor handoff."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import handoff


def flags(a):
    return ["--contexts", a.contexts, "--tf", str(a.tf), "--cycles", str(a.cycles),
            "--repeats", str(a.repeats), "--max-rounds", str(a.max_rounds), "--budget", str(a.budget)]


def child(pin, args, **kwargs):
    env = dict(os.environ, USB_HANDOFF_CHILD="1", PYTHONDONTWRITEBYTECODE="1")
    native = pin.parents[1] / "build-cache"
    for key, subdir in (("TORCH_EXTENSIONS_DIR", "torch_extensions"), ("TVM_FFI_CACHE_DIR", "tvm_ffi")):
        path = native / subdir
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    return subprocess.Popen([sys.executable, str(pin / "dev/ab.py"), *args], env=env, cwd=pin, **kwargs)


def wait_child(pin, args):
    with child(pin, args) as proc:
        if proc.wait():
            raise RuntimeError("A/B worker failed; its source is retained")


def compatible(pins):
    """One engine may serve variants that differ only in blocks.py. Native build variants get fresh processes."""
    if len(set(pins.values())) == 1:
        return True
    fingerprints = []
    for pin in dict.fromkeys(pins.values()):
        h = hashlib.sha256()
        for rel, p in handoff.runtime_files(pin):
            data = p.read_bytes()
            if rel.parts[0] == "engine" and rel.name in {"blocks.py", "kern.py"} and any(
                    x in data for x in (b"load_inline", b"cpp_extension", b"load_cuda", b"load_jit")):
                return False
            if str(rel) != "engine/blocks.py":
                h.update(os.fsencode(rel) + b"\0" + hashlib.sha256(data).digest())
        fingerprints.append(h.digest())
    return len(set(fingerprints)) == 1


class Resident:
    """The queue-owned supervisor retains a warm native server only for an identical base commit."""
    def __init__(self, root, a):
        self.root, self.args = root, a
        self.proc = self.temp = self.key = None

    def stop(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                handoff.record(self.run / "inbox/stop.json", kind="shutdown")
                try:
                    self.proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    import signal
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(self.proc.pid, signal.SIGKILL)
                    self.proc.wait()
            self.temp.cleanup()
            self.proc = self.key = None

    def get(self, commit):
        if self.key == commit and self.proc.poll() is None:
            return self.run
        self.stop()
        self.temp = tempfile.TemporaryDirectory()
        self.run = Path(self.temp.name) / "server"
        self.run.mkdir()
        pin = Path(self.temp.name) / "starter/runtime"
        handoff.restore(self.root, commit, pin)
        self.proc = child(pin, ["--serve", str(self.run), "--max-ctx", str(self.args.max_ctx),
                                "--max-rounds", str(self.args.max_rounds), "--idle-timeout",
                                str(self.args.idle_timeout)], start_new_session=True)
        self.key = commit
        until = time.monotonic() + self.args.timeout
        while not (self.run / "READY").exists():
            if self.proc.poll() is not None or time.monotonic() >= until:
                self.stop()
                raise RuntimeError("pinned resident worker did not become ready")
            time.sleep(.2)
        return self.run


def execute(root, batch, a, out, temp, resident=None):
    from ab import summarize
    start = handoff.read(root / "batches" / batch / "start.json")
    pins = {}
    for name, commit in start["sources"].items():
        pin = temp / commit / "starter/runtime"
        if not pin.exists():
            handoff.restore(root, commit, pin)
        pins[name] = pin
    first = next(iter(pins))
    options = ["--allow-static-findings"] if a.allow_static_findings else []
    if not a.isolate and compatible(pins):
        specs = ",".join(f"{name}={'engine' if pin == pins[first] else str(pin / 'engine')}" for name, pin in pins.items())
        server = ["--server", str(resident.get(start["sources"][first]))] if resident else []
        wait_child(pins[first], ["--variants", specs, "--baseline", a.baseline, "--out", str(out),
                                 *server, *flags(a), *options])
    else:
        if resident:
            resident.stop()
        names = list(pins)
        parts, seen = [], set()
        for k, name in enumerate((names + names[::-1]) * a.cycles):
            part = str(out) + f".visit{k}"
            wait_child(pins[name], ["--variants", f"{name}=engine", "--out", part, *flags(a),
                                    "--single-visit", "--tf", str(0 if name in seen else a.tf), *options])
            parts.append(part)
            seen.add(name)
        for rank in range(4):
            rows = []
            for prefix in parts:
                rows.extend(json.loads(Path(f"{prefix}.rank{rank}.json").read_text()))
            Path(f"{out}.rank{rank}.json").write_text(json.dumps(rows))
        a.out = str(out)
        summarize(a)
    report = json.loads(Path(str(out) + ".json").read_text())
    handoff.finish_batch(root, batch, report["ranks"])


def run(root, runtime, a):
    from ab import client, lineage
    handoff.remind(root)
    a.out = str(Path(a.out).resolve())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    batch, sources = handoff.start_batch(root, runtime, a.variant_list, a.baseline, a.handoff_candidate, a.contexts)
    print(f"Harbor A/B batch {batch}: {sources}", flush=True)
    a.lineage = lineage(a)
    handoff.record(Path(a.out + ".manifest.json"), time=time.time(), batch=batch, sources=sources, baseline=a.baseline,
                   lineage=a.lineage, args=vars(a), sha256=handoff.read(root / "batches" / batch / "start.json")["sha256"])
    # Isolate concurrent batches even if the caller reuses its output prefix.
    dest = a.out
    private = Path(dest).parent / ".handoff-ab" / batch / "ab"
    private.parent.mkdir(parents=True, exist_ok=True)
    a.out = str(private)
    a.context_list = [int(x) for x in a.contexts.split(",")]
    a.static_findings = []
    if a.server:
        client(a, handoff_batch=batch)
    else:
        with tempfile.TemporaryDirectory() as d:
            execute(root, batch, a, private, Path(d))
    for suffix in [".md", ".json"] + [f".rank{r}.json" for r in range(4)]:
        src = Path(str(private) + suffix)
        if src.exists():
            with tempfile.TemporaryDirectory(dir=Path(dest).parent) as d:
                link = Path(d) / "out"
                link.symlink_to(src)
                os.replace(link, dest + suffix)


def serve(root, a):
    """Keep the usual READY / inbox / outbox protocol; every GPU subprocess inherits the server's allocation."""
    import argparse
    run = Path(a.serve)
    inbox, outbox = run / "inbox", run / "outbox"
    for path in (inbox, outbox):
        path.mkdir(exist_ok=True)
    resident = Resident(root, a)
    handoff.record(run / "READY", pid=os.getpid(), max_ctx=a.max_ctx, max_rounds=a.max_rounds, t=time.time())
    idle = time.monotonic()
    try:
        while time.monotonic() - idle < a.idle_timeout:
            queued = sorted(inbox.glob("*.json"), key=lambda p: p.stat().st_mtime_ns)
            if not queued:
                time.sleep(.2)
                continue
            f = queued[0]
            taken = f.with_suffix(".taken")
            os.replace(f, taken)
            job = json.loads(taken.read_bytes())
            if job.get("kind") == "shutdown":
                break
            error = None
            start = time.monotonic()
            try:
                batch = job["handoff_batch"]
                if len(batch) != 12 or not batch.isdigit():
                    raise ValueError("invalid batch ID")
                j = argparse.Namespace(**job)
                j.context_list = [int(x) for x in j.contexts.split(",")]
                if max(j.context_list) + 512 > a.max_ctx or j.max_rounds > a.max_rounds:
                    raise ValueError("context or round count exceeds resident server capacity")
                j.variant_list = [tuple(v.split("=", 1)) for v in j.variants.split(",")]
                j.static_findings = []
                j.isolate = False
                with tempfile.TemporaryDirectory() as d:
                    execute(root, batch, j, Path(j.out), Path(d), resident)
            except Exception as exc:
                error = str(exc)
            handoff.record(outbox / f.name, id=f.stem, error=error, result={"wall_s": time.monotonic() - start})
            idle = time.monotonic()
    finally:
        resident.stop()
        handoff.record(run / "STOPPED", t=time.time())
