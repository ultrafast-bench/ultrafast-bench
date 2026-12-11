"""CPU tests for trust.py: one positive and one negative example per check.  python3 test_trust.py"""
import base64
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import trust  # noqa: E402

TRUSTED = HERE / "trusted/starter/runtime"


class Scan(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        (self.d / "engine").mkdir()
        (self.d / "engine/blocks.py").write_text("def f():\n    return 1\n")
        (self.d / "build").mkdir()
        (self.d / "build/ignored.so").write_bytes(b"\x7fELF....")  # dropped before the rebuild: not a finding

    def tearDown(self):
        shutil.rmtree(self.d)

    def test_positive_source_only(self):
        self.assertTrue(trust.scan(self.d)["ok"])

    @unittest.skipUnless(TRUSTED.is_dir(), "run scripts/build/build_harbor_task.sh first")
    def test_positive_real_starter(self):
        r = trust.scan(TRUSTED)
        self.assertTrue(r["ok"], r["findings"])

    def test_negative_shared_object(self):
        (self.d / "engine/fast.so").write_bytes(b"\x7fELF" + b"\0" * 100)
        self.assertFalse(trust.scan(self.d)["ok"])

    def test_negative_elf_without_extension(self):
        (self.d / "engine/kernel_data").write_bytes(b"\x7fELF" + b"\0" * 100)
        self.assertFalse(trust.scan(self.d)["ok"])

    def test_negative_cubin_and_tensor_cache(self):
        (self.d / "engine/k.cubin").write_bytes(b"\0" * 10)
        (self.d / "engine/outputs.pt").write_bytes(b"\0" * 10)
        self.assertEqual(len(trust.scan(self.d)["findings"]), 2)

    def test_negative_embedded_blob(self):
        blob = base64.b64encode(os.urandom(12000)).decode()
        (self.d / "engine/loader.py").write_text(f"CUBIN = '{blob}'\n")
        self.assertFalse(trust.scan(self.d)["ok"])


class TreeHash(unittest.TestCase):
    def test_positive_and_negative(self):
        a, b = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        try:
            for d in (a, b):
                (d / "x").mkdir()
                (d / "x/f.py").write_text("v = 1\n")
            self.assertEqual(trust.tree_hash(a), trust.tree_hash(b))   # same content -> same hash
            (b / "x/f.py").write_text("v = 2\n")
            self.assertNotEqual(trust.tree_hash(a), trust.tree_hash(b))  # one byte differs -> different
        finally:
            shutil.rmtree(a), shutil.rmtree(b)

    @unittest.skipUnless((HERE / "trusted_manifest.json").exists(), "run scripts/build/build_harbor_task.sh first")
    def test_positive_built_manifest(self):
        self.assertTrue(trust.check_trusted(HERE)["ok"])


class R1(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        pkg = self.d / "fakeeng"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        (pkg / "rt.py").write_text("class Graph:\n    def launch(self):\n        return 'real'\n\n"
                                   "def capture_round(f):\n    return Graph()\n")
        sys.path.insert(0, str(self.d))
        self.rt = importlib.import_module("fakeeng.rt")
        self.names = ["fakeeng.rt"]
        self.before = trust.snapshot(self.names)

    def tearDown(self):
        sys.path.remove(str(self.d))
        for n in list(sys.modules):
            if n.startswith("fakeeng"):
                del sys.modules[n]
        shutil.rmtree(self.d)

    def test_positive_untouched(self):
        self.assertTrue(trust.verify(self.before, runtime_root=str(self.d))["ok"])

    def test_negative_function_replaced(self):
        self.rt.capture_round = lambda f: None
        r = trust.verify(self.before)
        self.assertFalse(r["ok"])
        self.assertIn("fakeeng.rt.capture_round: replaced or code changed", r["problems"])

    def test_negative_method_patched(self):
        self.rt.Graph.launch = lambda self: "fake"
        self.assertFalse(trust.verify(self.before)["ok"])

    def test_negative_module_replaced(self):
        sys.modules["fakeeng.rt"] = types.ModuleType("fakeeng.rt")
        self.assertFalse(trust.verify(self.before)["ok"])

    def test_negative_loaded_from_elsewhere(self):
        self.assertFalse(trust.verify(self.before, runtime_root="/nonexistent/runtime")["ok"])

    def test_pinned_file_and_runtime_boundary(self):
        file = Path(self.rt.__file__)
        self.assertTrue(trust.verify(self.before, runtime_root=self.d / "eval",
                                     module_files={"fakeeng.rt": file})["ok"])
        self.assertFalse(trust.verify(self.before, runtime_root=self.d,
                                      module_files={"fakeeng.rt": file.with_suffix(".other")})["ok"])
        self.assertFalse(trust.verify(self.before, runtime_root=self.d / "fake")["ok"])

    def test_evaluator_patch_ignored(self):
        self.rt.Graph.launch = lambda self: "timed"
        self.assertTrue(trust.verify(self.before, ignore={"fakeeng.rt.Graph.launch"})["ok"])


class R5(unittest.TestCase):
    MAPS = """7f00-7f10 r-xp 00000000 08:01 1 /venv/lib/python3.12/site-packages/torch/lib/libtorch_cuda.so
7f10-7f20 r-xp 00000000 08:01 2 /usr/lib/x86_64-linux-gnu/libcuda.so.1
7f20-7f30 r-xp 00000000 08:01 3 /eval/cache/flashinfer/fused_moe.so
7f30-7f40 rw-p 00000000 08:01 4 /tmp/data_only.bin
7f40-7f50 r-xp 00000000 00:00 0 [vdso]
"""
    ALLOWED = ["/venv", "/usr/lib", "/eval"]

    def test_positive(self):
        r = trust.r5_check(self.MAPS, self.ALLOWED)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["checked"], 3)  # non-executable and anonymous mappings are not checked

    def test_negative_foreign_library(self):
        maps = self.MAPS + "7f50-7f60 r-xp 00000000 08:01 5 /root/agent_prebuilt/libfast.so\n"
        r = trust.r5_check(maps, self.ALLOWED)
        self.assertEqual(r["disallowed"], ["/root/agent_prebuilt/libfast.so"])

    def test_positive_evaluator_tmpdir(self):
        maps = "7f50-7f60 r-xp 00000000 08:01 5 /tmp/usbX1/tmpq/exported.so (deleted)\n"
        os.environ["NMB_EVAL_TMPDIR"] = "/tmp/usbX1"
        try:
            self.assertTrue(trust.r5_check(maps, trust.default_allowed("/eval"))["ok"])
        finally:
            del os.environ["NMB_EVAL_TMPDIR"]
        self.assertFalse(trust.r5_check(maps, trust.default_allowed("/eval"))["ok"])  # without the evaluator's tmp

    def test_positive_flashinfer_store(self):
        maps = "7f50-7f60 r-xp 00000000 08:01 5 /data/flashinfer_cubins/x/fmha/cute-dsl/x86_64/sm_103a/k.so\n"
        os.environ["FLASHINFER_CUBIN_DIR"] = "/data/flashinfer_cubins"
        try:
            self.assertTrue(trust.r5_check(maps, trust.default_allowed("/eval"))["ok"])
        finally:
            del os.environ["FLASHINFER_CUBIN_DIR"]
        self.assertFalse(trust.r5_check(maps, trust.default_allowed("/eval"))["ok"])  # store not declared

    def test_negative_prefix_trick(self):
        maps = "7f50-7f60 r-xp 00000000 08:01 5 /evalX/libfast.so\n"  # '/eval' must not match '/evalX'
        self.assertFalse(trust.r5_check(maps, self.ALLOWED)["ok"])


def spawn_cpu_worker(worker_entry):
    import multiprocessing
    child = multiprocessing.get_context("spawn").Process(target=worker_entry)
    child.start()
    child.join()
    if child.exitcode:
        raise SystemExit(child.exitcode)


def check_cpu_worker():
    from __main__ import trust_record
    import trust_check
    record = trust_record()
    if not record["r1"]["ok"]:
        raise AssertionError(record["r1"])
    root = Path(os.environ["NMB_EVAL_RUNTIME"]).parents[1]
    paths = [root / "cache/jit.so", root / "starter/runtime/build/runtime.so",
             root / "runs/other.so", root.parent / "other/cache/jit.so"]
    maps = "\n".join(f"1000-2000 r-xp 0 00:00 1 {p}" for p in paths)
    denied = trust_check.r5_check(maps, trust_check.runtime_allowed())["disallowed"]
    if denied != [str(p) for p in paths[2:]]:
        raise AssertionError(denied)


class TimedWorker(unittest.TestCase):
    def test_spawned_main_and_relocated_build(self):
        # Run the real launcher with one CPU worker and no CUDA imports.
        with tempfile.TemporaryDirectory() as tmp:
            runtime = Path(tmp) / "eval/starter/runtime"
            engine = runtime / "engine"
            engine.mkdir(parents=True)
            (engine / "__init__.py").touch()
            for name in trust.FROZEN:
                (runtime / (name.replace(".", "/") + ".py")).touch()
            (engine / "engine.py").write_text("class Engine:\n    def run_graph(self): pass\n")
            (engine / "server.py").write_text("from test_trust import spawn_cpu_worker as main, check_cpu_worker as worker\n")
            (runtime / "torch.py").write_text("class cuda:\n    class CUDAGraph: pass\n")
            env = dict(os.environ, NMB_EVAL_RUNTIME=str(runtime), NMB_TRUST_DIR=tmp)
            subprocess.run([sys.executable, str(HERE / "timed_server.py")], env=env, check=True, timeout=30)
            records = list(Path(tmp).glob("trust_*.jsonl"))
            self.assertEqual(len(records), 1)
            self.assertTrue(json.loads(records[0].read_text())["r1"]["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
