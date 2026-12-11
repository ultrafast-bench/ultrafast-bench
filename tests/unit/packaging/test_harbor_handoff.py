"""CPU lifecycle regression tests. Stub only GPU computation; exercise Git, shell entry points and verifier selection."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[3]
RT = REPO / "starter/runtime"
TESTS = REPO / "tasks/dpsk-v41f-single-stream-decode/tests"
sys.path.insert(0, str(RT / "dev"))
import handoff

spec = importlib.util.spec_from_file_location("verify_handoff", TESTS / "verify_handoff.py")
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data)


def rank_times(times):
    return [[dict(kind="time", context=1242, variant=name, samples=[dict(ms_per_round=t)]) for name, t in times.items()]
            for _ in range(4)]


def suite_report(passing):
    d = {f"T{major}.{i}": {"passed": passing} for major, n in ((0, 5), (1, 4)) for i in range(1, n + 1)}
    d["timing"] = {"per_context": {k: {"ms_per_round": 4} for k in ("1242", "8192", "32768", "131072")}}
    return json.dumps(d)


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.task = self.base / "task"
        self.runtime = self.task / "starter/runtime"
        self.work = self.task / "work"
        self.root = self.base / "artifacts/handoff"
        self.logs = self.base / "logs"
        self.runtime.mkdir(parents=True)
        for name in ["run_all.sh", "env.sh", "dev/handoff.py", "dev/handoff_ab.py", "dev/ab.py", "tests/result_cache.py"]:
            p = self.runtime / name
            p.parent.mkdir(exist_ok=True)
            shutil.copy2(RT / name, p)
        put(self.runtime / "engine/blocks.py", "ms = 5\n")
        put(self.runtime / "engine/kern.py", "helper = 1\n")
        put(self.runtime / "csrc/common.cuh", "initial header\n")
        put(self.task / "NOTES.md", "unfinished at timeout\n")
        self.env = dict(USB_HANDOFF_DIR=str(self.root), NMB_RUNS=str(self.task / "runs"), NMB_PY=sys.executable)
        self.patch = patch.dict(os.environ, self.env)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def variant(self, name, ms):
        path = self.work / name
        put(path / "blocks.py", f"ms = {ms}\n")
        return name, str(path)

    def start(self, *variants, primary=None):
        return handoff.start_batch(self.root, self.runtime, [("control", "engine"), *variants], "control", primary, "1242")

    def test_timeout_replay_untracked_sources_and_incomplete_batch(self):
        v = self.variant("v12_all", 3.8)
        put(self.work / "v12_all/csrc/new.cuh", "untracked local header\n")
        put(self.work / "v12_all/sub/new.py", "local = 1\n")
        self.suite(True)
        stable = handoff.read(self.root / "stable.json")["commit"]
        batch, ids = self.start(v, self.variant("slower", 4.1), primary="slower")
        handoff.finish_batch(self.root, batch, rank_times({"control": 3.1, "v12_all": 3.8, "slower": 4.1}))
        pending, last = self.start(self.variant("next", 3.6), primary="next")
        put(self.runtime / "csrc/common.cuh", "edited while benchmark runs\n")
        put(self.work / "v12_all/blocks.py", "unfinished edit\n")
        put(self.work / "v12_all/csrc/new.cuh", "edited header\n")
        put(self.work / "notes.patch", "diff\n")
        put(self.work / "weights.pt", "excluded")
        handoff.collect(self.root, self.task)
        self.assertEqual((self.work / "v12_all/csrc/new.cuh").read_text(), "edited header\n")
        archive = self.base / "uploaded"
        shutil.copytree(self.runtime, archive / "starter/runtime")
        shutil.rmtree(self.task)
        pins = handoff.latest_inputs(self.root)
        self.assertEqual(pins, [("stable", stable), (f"ab-pending:{pending}:next", last["next"]),
                                (f"ab:{batch}:v12_all", ids["v12_all"])])
        restored = self.base / "recovered"
        handoff.restore(self.root, pins[-1][1], restored)
        self.assertEqual((restored / "engine/blocks.py").read_text(), "ms = 3.8\n")
        self.assertEqual((restored / "engine/kern.py").read_text(), "helper = 1\n")
        self.assertEqual((restored / "csrc/common.cuh").read_text(), "initial header\n")
        self.assertEqual((restored / "csrc/new.cuh").read_text(), "untracked local header\n")
        self.assertTrue((restored / "engine/sub/new.py").is_file())
        with tarfile.open(self.root / "work.tar.gz") as tar:
            self.assertEqual(tar.extractfile("work/v12_all/blocks.py").read(), b"unfinished edit\n")
            self.assertIn("work/notes.patch", tar.getnames())
            self.assertNotIn("work/weights.pt", tar.getnames())
        evaluated = []
        def fake(task, logs, scratch):
            text = (task / "starter/runtime/engine/blocks.py").read_text().strip()
            score = {"ms = 5": 1.3, "ms = 3.8": 1.6, "ms = 3.6": 0.0}[text]
            evaluated.append((handoff.read(logs / "source.json")["commit"], scratch))
            put(logs / "all.report.json", json.dumps({"T0.5": {"passed": bool(score)}}))
            return dict(qualified=int(bool(score)), reward=score, speedup_geomean=score, round_ms_1242=float(text[5:])), None
        self.assertEqual(verifier.evaluate(archive, self.root, self.logs, fake), 0)
        report = handoff.read(self.logs / "handoff.json")
        self.assertTrue(report["complete"], report["issues"])
        self.assertEqual(len(evaluated), 4)
        self.assertEqual(len(set(p for _, p in evaluated)), 4)
        self.assertEqual(handoff.read(self.logs / report["selected"] / "source.json")["commit"], ids["v12_all"])
        self.assertEqual(json.loads((self.logs / "reward.json").read_text())["round_ms_1242"], 3.8)

    def suite(self, passing, flags=()):
        # Public run_all.sh with a CPU-only full-suite fixture; no CUDA imports.
        put(self.runtime / "tests/run_suite.sh", 'echo PREFLIGHT\n')
        put(self.runtime / "tests/trust_check.py", 'print("{}")\n')
        put(self.runtime / "tests/report.py",
            'import os,pathlib,sys\npathlib.Path(sys.argv[1]+".report.json").write_text('
            + repr(suite_report(passing)) + ')\n')
        return subprocess.run(["bash", str(self.runtime / "run_all.sh"), "--force", *flags,
                               str(self.task / "runs/suite")], cwd=self.runtime, capture_output=True)

    def test_failed_incomplete_and_dry_suite_leave_passing_checkpoint(self):
        result = self.suite(True)
        self.assertEqual(result.returncode, 0, result.stderr)
        checkpoint = (self.root / "stable.json").read_bytes()
        self.assertNotEqual(self.suite(False).returncode, 0)
        self.assertEqual(self.suite(True, ["--dry-run"]).returncode, 0)
        put(self.runtime / "run_all.sh", 'echo "{}" > "$2.report.json"\n')
        self.assertEqual(handoff.suite(self.root, self.runtime, ["--force", str(self.task / "runs/suite")]), 0)
        self.assertEqual((self.root / "stable.json").read_bytes(), checkpoint)

    def test_corrupt_object_keeps_passing_fallback_and_retries_use_fresh_logs(self):
        result = self.suite(True)
        self.assertEqual(result.returncode, 0, result.stderr)
        b, ids = self.start(self.variant("late", 3))
        handoff.finish_batch(self.root, b, rank_times({"late": 3}))
        handoff.collect(self.root, self.task)
        (self.root / "objects" / (ids["late"] + ".bundle")).write_bytes(b"broken")
        def good(task, logs, scratch):
            return {"qualified": 1, "reward": 1.4, "speedup_geomean": 1.4}, None
        self.assertEqual(verifier.evaluate(self.task, self.root, self.logs, good), 0)
        first = handoff.read(self.logs / "handoff.json")
        self.assertFalse(first["complete"])
        self.assertEqual(first["candidates"][0]["roles"], ["stable", "final", "raw"])
        self.assertIn(ids["late"], str(first["issues"]))
        self.assertEqual(verifier.evaluate(self.task, self.root, self.logs, lambda *a: (None, "fixture outage")), 3)
        self.assertFalse((self.logs / "reward.json").exists())
        self.assertNotEqual(first["candidates"][0]["logs"], handoff.read(self.logs / "handoff.json")["candidates"][0]["logs"])

    def test_public_ab_executes_pinned_bytes_before_recording_medians(self):
        # CLI and summary are real. Only mp.spawn is replaced with a CPU rank writer.
        mock_path = self.base / "mocks"
        put(mock_path / "torch/__init__.py", "")
        put(mock_path / "torch/multiprocessing.py", MP_FIXTURE)
        put(self.runtime / "tests/trust_check.py", "def _py_findings(s): return []\n"
            "def static_rules(root): return {'findings':[]}\ndef forbidden_imports(root): return {'findings':[]}\n")
        for isolate in (False, True):
            name, variant = self.variant("candidate", 3.81)
            out = self.task / "runs" / str(isolate)
            env = dict(os.environ, PYTHONPATH=str(mock_path), LIVE_ENTRY=str(Path(variant) / "blocks.py"))
            args = [sys.executable, str(self.runtime / "dev/ab.py"), "--out", str(out),
                    "--variants", f"base=engine,{name}={variant}", "--contexts", "1242"]
            proc = subprocess.run(args + (["--isolate"] if isolate else []), env=env, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stderr.decode())
            self.assertEqual(Path(env["LIVE_ENTRY"]).read_text(), "ms = 999\n")
            report = json.loads(Path(str(out) + ".json").read_text())
            self.assertEqual(report["summary"]["1242/candidate"]["median_ms"], 3.84)
            manifest = handoff.read(Path(str(out) + ".manifest.json"))
            self.assertEqual(manifest["sha256"][str(Path(variant) / "blocks.py")], hashlib.sha256(b"ms = 3.81\n").hexdigest())
            self.assertEqual(handoff.latest_inputs(self.root)[-1][1], manifest["sources"]["candidate"])

    def test_recovery_detects_wrong_bundle_and_keeps_prior_winner(self):
        b, ids = self.start(self.variant("a", 3))
        handoff.finish_batch(self.root, b, rank_times({"a": 3}))
        n, pending = self.start(self.variant("b", 2))
        handoff.finish_batch(self.root, n, rank_times({}))  # job completed, but did not time 1242
        self.assertEqual([c for _, c in handoff.latest_inputs(self.root)], [pending["b"], ids["a"]])
        objs = self.root / "objects"
        shutil.copyfile(objs / (ids["a"] + ".bundle"), objs / (pending["b"] + ".bundle"))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            handoff.restore(self.root, pending["b"], self.base / "pin")

    def test_lone_candidate_rank_medians_and_legacy_dispatch(self):
        variant = self.variant("only", 3)
        b, ids = handoff.start_batch(self.root, self.runtime, [variant], "only", None, "1242")
        ranks = rank_times({"only": 3.0})
        ranks[3][0]["samples"][0]["ms_per_round"] = 5.0
        handoff.finish_batch(self.root, b, ranks)
        self.assertEqual(handoff.batch_medians(self.root / "batches" / b / "complete.json"), {"only": 5.0})
        self.assertEqual(handoff.latest_inputs(self.root), [(f"ab:{b}:only", ids["only"])])
        # An archived pre-feature trial still enters the original single-submission verifier.
        legacy = self.base / "legacy"
        put(legacy / "starter/runtime/engine/blocks.py", "ms = 4\n")
        logs = self.base / "legacy-logs"
        env = dict(os.environ, TASK_DIR=str(legacy), LOGS_DIR=str(logs), NMB_PY="/bin/false",
                   USB_HANDOFF_EXPECTED="1", USB_HANDOFF_DIR=str(self.base / "unavailable"))
        ret = subprocess.run(["bash", str(TESTS / "test.sh")], env=env, capture_output=True)
        self.assertEqual(ret.returncode, 3)
        self.assertTrue((logs / "cubin_store.json").is_file())
        self.assertFalse((logs / "handoff.json").exists())

    def test_resident_uses_pinned_modules_and_restarts_on_shared_source_change(self):
        mocks = self.base / "mocks"
        put(mocks / "torch/__init__.py", "")
        put(mocks / "torch/multiprocessing.py", MP_FIXTURE)
        put(self.runtime / "tests/trust_check.py", "def _py_findings(s): return []\n"
            "def static_rules(root): return {'findings':[]}\ndef forbidden_imports(root): return {'findings':[]}\n")
        name, variant = self.variant("fast", 3.8)
        server = self.base / "server"
        env = dict(os.environ, PYTHONPATH=str(mocks), LIVE_ENTRY=str(Path(variant) / "blocks.py"),
                   CPU_SERVER_STARTS=str(self.base / "starts"))
        cmd = [sys.executable, str(self.runtime / "dev/ab.py")]
        with (self.base / "serve.log").open("w") as log, subprocess.Popen(
                cmd + ["--serve", str(server)], stdout=log, stderr=log, env=env) as proc:
            try:
                deadline = time.monotonic() + 8
                while not (server / "READY").exists() and time.monotonic() < deadline:
                    time.sleep(.05)
                self.assertTrue((server / "READY").is_file())
                for i in range(3):
                    self.variant(name, 3.8 + i)
                    if i == 2:
                        put(self.runtime / "csrc/common.cuh", "recompiled for third job")
                    out = self.task / "runs" / str(i)
                    result = subprocess.run(cmd + ["--server", str(server), "--variants",
                                            f"base=engine,fast={variant}", "--out", str(out)],
                                            env=env, capture_output=True, timeout=15)
                    self.assertEqual(result.returncode, 0, result.stderr.decode())
                    report = json.loads(Path(str(out) + ".json").read_text())
                    self.assertEqual(report["summary"]["1242/fast"]["median_ms"], round(3.83 + i, 2))
            finally:
                handoff.record(server / "inbox/stop.json", kind="shutdown")
                proc.wait(timeout=10)
        self.assertEqual(len((self.base / "starts").read_text().splitlines()), 2)


MP_FIXTURE = """
import json, os, time
from pathlib import Path
def spawn(function,args,nprocs):
    a, port = args
    pin = function.__globals__["RT"]
    assert not str(pin).startswith(os.environ["LIVE_ENTRY"][:-9])
    if function.__name__ == "serve_worker":
        run = Path(a.serve)
        inbox, outbox = run/"inbox",run/"outbox"
        inbox.mkdir(exist_ok=True); outbox.mkdir(exist_ok=True)
        (run/"READY").write_text(json.dumps({"pid":os.getpid()}))
        with open(os.environ["CPU_SERVER_STARTS"],"a") as f: print(pin, file=f)
        while True:
            files = list(inbox.glob("*.json"))
            if not files:
                time.sleep(.03)
                continue
            p=files[0]; job=json.loads(p.read_bytes());p.unlink()
            if job.get("kind")=="shutdown": return
            write(pin,function.__globals__["job_args"](a,job),nprocs)
            (outbox/p.name).write_text(json.dumps({"error":None,"result":{}}))
    write(pin,a,nprocs)
def write(pin,a,nprocs):
    Path(os.environ["LIVE_ENTRY"]).write_text("ms = 999\\n")
    for rank in range(nprocs):
        rows = []
        visits = a.variant_list if a.single_visit else (a.variant_list + a.variant_list[::-1]) * a.cycles
        for ctx in a.context_list:
            for name, spec in visits:
                entry = (pin / spec / "blocks.py")
                ms = float(entry.read_text().split("=")[1])
                rows.append(dict(kind="time", context=ctx, variant=name, samples=[dict(ms_per_round=round(ms + rank/100,2))]))
        Path(a.out+f".rank{rank}.json").write_text(json.dumps(rows))
"""

if __name__ == "__main__":
    unittest.main()
