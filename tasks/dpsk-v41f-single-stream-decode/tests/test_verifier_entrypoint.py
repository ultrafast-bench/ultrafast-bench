"""Exercise verifier failure reporting with CPU-only stand-ins for the GPU suite."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


HERE = Path(__file__).resolve().parent


class VerifierEvidence(unittest.TestCase):
    def test_reports_survive_failed_and_successful_evaluations(self):
        for failed in (False, True):
            with self.subTest(failed=failed), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                tests = root / "tests"
                tests.mkdir()
                shutil.copy2(HERE / "test.sh", tests / "test.sh")
                for name in ("cubin_store.py", "trust.py", "frozen_diff.py"):
                    (tests / name).write_text('print(\'{"ok": true}\')\n')
                for name in ("task/starter/runtime", "tests/trusted/starter/runtime", "weights", "ref", "ckpt"):
                    (root / name).mkdir(parents=True, exist_ok=True)
                (root / "ref/ref_short.json").write_text("{}")
                (root / "ckpt/config.json").write_text("{}")
                (tests / "evaluate.py").write_text(
                    "import json, os, pathlib, sys\n"
                    "runs = pathlib.Path(os.environ['NMB_RUNS'])\n"
                    "runs.mkdir(parents=True)\n"
                    "(runs / 'all.server').mkdir()\n"
                    "(runs / 'all.server/server.log').write_text('engine diagnostic')\n"
                    "(runs / 'all.analysis.log').write_text('analysis diagnostic')\n"
                    "(runs / 'all.report.json').write_text(json.dumps({'T1.3': {'passed': "
                    + repr(not failed) + "}}))\n"
                    "(runs / 'all.report.md').write_text('gate verdict')\n"
                    f"sys.exit({int(failed)})\n"
                )
                (tests / "score.py").write_text('print(\'{"reward": 1, "qualified": 1}\')\n')
                logs = root / "logs"
                env = dict(os.environ, TASK_DIR=str(root / "task"), LOGS_DIR=str(logs),
                           NMB_REF=str(root / "ref"), NMB_CKPT=str(root / "ckpt"),
                           NMB_WCACHE=str(root / "weights"), NMB_PY="python3",
                           VERIFIER_TMP=str(root / "tmp"), VERIFIER_EVAL_FLAGS="", USB_FLASHINFER_AOT="0")
                result = subprocess.run(["bash", str(tests / "test.sh")], env=env,
                                        capture_output=True, text=True, timeout=20)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads((logs / "reward.json").read_text())["qualified"], int(not failed))
                self.assertEqual(json.loads((logs / "all.report.json").read_text())["T1.3"]["passed"], not failed)
                self.assertEqual((logs / "all.report.md").read_text(), "gate verdict")
                self.assertEqual((logs / "all.server.log").read_text(), "engine diagnostic")
                self.assertEqual((logs / "all.analysis.log").read_text(), "analysis diagnostic")


if __name__ == "__main__":
    unittest.main()
