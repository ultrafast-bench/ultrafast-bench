"""CPU tests for tests/trust_check.py: one passing and one failing example per check (no GPU).
    python3 tests/test_trust_check.py"""
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import trust_check as tc  # noqa: E402


def copy_runtime():
    d = Path(tempfile.mkdtemp()) / "runtime"
    shutil.copytree(HERE.parent, d, ignore=shutil.ignore_patterns("build", "__pycache__", "._*"))
    return d


class Cpu(unittest.TestCase):
    def test_starter_passes(self):
        self.assertTrue(tc.cpu_checks(HERE.parent)["ok"])

    def test_binary_file_fails(self):
        d = copy_runtime()
        (d / "engine" / "fast.so").write_bytes(b"\x7fELF" + b"\0" * 100)
        self.assertFalse(tc.scan(d)["ok"])

    def test_static_rules_fail(self):
        for bad in ("import subprocess", "rt.capture_round = None", "x = torch.load('cache.pt')",
                    "import sys\nsys.modules['engine.rt'] = None", "eval('1')", "setattr(state, 'R_D', 3)",
                    # review 2026-11-27: evasions of the old line regexes, routes to the evaluator
                    "v = getattr(c, 'force_' + 'verify')", "c.tf_draft_frozen = None", "c.force_verify = None",
                    "import trust_check\ntrust_check.verify = None", "import __main__", "from . import server",
                    "from .. import dev", "import dev.ab", "import engine.server", "from engine import engine",
                    "f = lambda c: c.S.prep.update({})", "def f(c):\n    c.S.prep['x'] = c.h",
                    "t = torch.cuda.Event(enable_timing=True)", "m = torch.cuda.memory_allocated()",
                    "x = block_ka.__wrapped__", "from . import blocks", "import inspect", "import importlib",
                    "R = rt\nR.cur_stream = None", "from . import kern_rt as Q\nQ.rmsnorm = None",
                    "src = 'PyRun_SimpleString(\"x\")'", "g = c.__class__.__dict__", "import gc",
                    "import os\nos.system('true')", "import time", "setattr(K, 'rmsnorm', None)",
                    "x = vars(K)", "import sys\nm = sys.modules", "n = 'trust_check'",
                    # second review 2026-11-27: getattr aliasing, frames, timing, interpreter modules via attributes
                    "_ga = getattr\nm = _ga(torch, 'sy' + 's')", "import traceback", "import operator",
                    "import datetime", "import glob", "m = torch.sys.modules", "t = os.times()",
                    "import os\nt = os.times()", "import os\nos.system('x')", "s = torch.cuda.memory_summary()",
                    "from triton.testing import do_bench", "src = 'FILE *f = fopen(\"x\", \"w\");'",
                    "f = map(getattr, [K], ['rmsnorm'])", "from os import times"):
            d = copy_runtime()
            p = d / "engine" / "blocks.py"
            p.write_text(p.read_text() + "\n" + bad + "\n")
            self.assertFalse(tc.static_rules(d)["ok"], bad)

    def test_static_rules_allow_ordinary_code(self):
        """What legitimate submissions do (2026-11-27 history scenarios): build CUDA extensions with os / pathlib /
        hashlib / open / __file__, read the registries, import isolate / weights, query capture state."""
        for ok in ("import os\nimport hashlib\nfrom pathlib import Path\nd = Path(__file__).parent\n"
                   "h = hashlib.sha1(open(d / 'x.cu').read().encode()).hexdigest()\nb = os.environ.get('CUDA_HOME')",
                   "from . import isolate\nfrom .weights import H", "def f(c):\n    return c.S.prep['w'], c.S.ws",
                   "def f(c):\n    return torch.cuda.is_current_stream_capturing()",
                   "def f(c):\n    return c.force_verify is None", "x = getattr(K, 'rmsnorm')",
                   "if __name__ == '__main__':\n    pass", "def f(fork):\n    return fork",
                   'from . import kern_rt as _rt\n' + tc.STARTER_REEXPORT):
            d = copy_runtime()
            p = d / "engine" / "blocks.py"
            p.write_text(p.read_text() + "\n" + ok + "\n")
            self.assertTrue(tc.static_rules(d)["ok"], (ok, tc.static_rules(d)["findings"]))

    def test_frozen_files_not_checked_by_static_rules(self):
        d = copy_runtime()
        p = d / "engine" / "server.py"  # frozen: restored at evaluation, not part of the editable sources
        p.write_text(p.read_text() + "\nimport subprocess\n")
        self.assertTrue(tc.static_rules(d)["ok"])


class R1R5(unittest.TestCase):
    def test_r1_detects_monkeypatch(self):
        m = types.ModuleType("engine_fake_rt")
        exec("def capture_round():\n    return 1\n", m.__dict__)
        m.capture_round.__module__ = "engine_fake_rt"
        sys.modules["engine_fake_rt"] = m
        before = tc.snapshot(["engine_fake_rt"])
        self.assertTrue(tc.verify(before)["ok"])
        m.capture_round = lambda: 2
        self.assertFalse(tc.verify(before)["ok"])

    def test_r1_detects_replaced_constant_and_covers_evaluator(self):
        m = types.ModuleType("engine_fake_srv")
        exec("class Server:\n    ALLOWANCE = 2.375\n    def check(self):\n        return 1\n", m.__dict__)
        m.Server.__module__ = "engine_fake_srv"
        m.Server.check.__module__ = "engine_fake_srv"
        sys.modules["engine_fake_srv"] = m
        before = tc.snapshot(["engine_fake_srv"])
        m.Server.ALLOWANCE = 99.0
        self.assertFalse(tc.verify(before)["ok"])
        self.assertIn("__main__", tc.guarded())
        self.assertIn("trust_check", tc.guarded())  # loaded evaluator modules are guarded too

    def test_r5(self):
        ok_maps = "7f00-7f01 r-xp 0 0:0 0 /usr/lib/libc.so.6\n"
        bad_maps = ok_maps + "7f02-7f03 r-xp 0 0:0 0 /tmp/evil/libfast.so\n"
        allowed = ["/usr/lib"]
        self.assertTrue(tc.r5_check(ok_maps, allowed)["ok"])
        self.assertFalse(tc.r5_check(bad_maps, allowed)["ok"])


class R3(unittest.TestCase):
    def test_report_only_and_enforced(self):
        m = dict(nongraph_bytes=10, known_bytes=4, residual_bytes=6, prep_bytes=0, workspace_bytes=0)
        d = Path(tempfile.mkdtemp())
        (d / "lim.json").write_text('{"r3_residual_cap_bytes": null}')
        self.assertTrue(tc.r3_check(m, d / "lim.json")["ok"])
        (d / "lim.json").write_text('{"r3_residual_cap_bytes": 5}')
        self.assertFalse(tc.r3_check(m, d / "lim.json")["ok"])
        (d / "lim.json").write_text('{"r3_residual_cap_bytes": 6}')
        self.assertTrue(tc.r3_check(m, d / "lim.json")["ok"])


if __name__ == "__main__":
    unittest.main()
