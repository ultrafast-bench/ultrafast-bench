"""Unit tests for verifier-only hidden-prompt isolation, hidden_eval, score.py, and test.sh."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "tasks" / "dpsk-v41f-single-stream-decode"
TESTS_DIR = TASK / "tests"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(TESTS_DIR))

from ultrafast_bench import cli as usb
import hidden_eval


class HiddenVerifierIsolationTests(unittest.TestCase):
    def test_agent_compose_never_mounts_hidden_fixtures(self):
        target = usb.load("targets", "dsv41f")
        agent_yaml = usb.render_compose(target, verifier=False)
        verifier_yaml = usb.render_compose(target, verifier=True)
        self.assertNotIn("USB_HOST_HIDDEN", agent_yaml)
        self.assertNotIn("/data/hidden_fixtures", agent_yaml)
        self.assertIn("USB_HOST_HIDDEN", verifier_yaml)
        self.assertIn("/data/hidden_fixtures", verifier_yaml)
        self.assertEqual((TASK / "environment/docker-compose.yaml").read_text(), agent_yaml)
        self.assertEqual((TASK / "tests/docker-compose.yaml").read_text(), verifier_yaml)

    def test_mounts_exclude_verifier_mounts_by_default(self):
        target = usb.load("targets", "dsv41f")
        site = usb.load("sites", "example")
        agent_names = {m["name"] for m in usb.mounts(target, site)}
        verifier_names = {m["name"] for m in usb.mounts(target, site, include_verifier=True)}
        self.assertNotIn("hidden_fixtures", agent_names)
        self.assertIn("hidden_fixtures", verifier_names)

    def test_verifier_dockerfile_matches_agent_base_image(self):
        target = usb.load("targets", "dsv41f")
        agent_from = usb.agents_image(target)
        vfrom = next(
            l.split()[1]
            for l in (TESTS_DIR / "Dockerfile").read_text().splitlines()
            if l.startswith("FROM ")
        )
        self.assertEqual(vfrom, agent_from)


class ScoreWithHiddenTests(unittest.TestCase):
    def _run_score(self, rep: dict, base: dict, trust_recs: list[dict], hidden: dict | None = None) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "rep.json").write_text(json.dumps(rep))
            (p / "base.json").write_text(json.dumps(base))
            tdir = p / "trust"
            tdir.mkdir()
            (tdir / "trust_1.jsonl").write_text("\n".join(json.dumps(r) for r in trust_recs) + "\n")
            cmd = [sys.executable, str(TESTS_DIR / "score.py"), str(p / "rep.json"), str(p / "base.json"), str(tdir)]
            if hidden is not None:
                (p / "hidden.json").write_text(json.dumps(hidden))
                cmd.append(str(p / "hidden.json"))
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            out = json.loads(res.stdout)
            for k, v in out.items():
                self.assertIn(type(v), (int, float), f"{k} must be int/float for Harbor Verifier")
                self.assertTrue(math.isfinite(v), f"{k} must be finite")
            return out

    def test_public_only_vs_hidden_scoring(self):
        base = {"external_ms_per_round": {"1242": 6.4, "8192": 6.4}}
        rep = {
            "T1.2": {"passed": True},
            "T1.3": {"passed": True},
            "timing": {"per_context": {"1242": {"external_ms_per_round": 3.2}, "8192": {"external_ms_per_round": 3.2}}},
        }
        trust = [{"ok": True}]
        pub_out = self._run_score(rep, base, trust)
        self.assertEqual(pub_out["qualified"], 1)
        self.assertEqual(pub_out["hidden_verified"], 0)
        self.assertAlmostEqual(pub_out["reward"], 2.0, places=5)

        hidden_ok = {
            "scoring_tiers": ["h1", "h2"],
            "H1.2": {"passed": True},
            "H1.3": {"passed": True},
            "H1.4": {"passed": True},
            "H2.2": {"passed": True},
            "timing": {"per_prompt": {
                "h1": {"external_ms_per_round": 4.0, "baseline_ms_per_round": 6.0},
                "h2": {"external_ms_per_round": 4.0, "baseline_ms_per_round": 6.0},
            }},
        }
        h_out = self._run_score(rep, base, trust, hidden_ok)
        self.assertEqual(h_out["qualified"], 1)
        self.assertEqual(h_out["hidden_verified"], 1)
        self.assertAlmostEqual(h_out["public_speedup_geomean"], 2.0, places=5)
        self.assertAlmostEqual(h_out["hidden_speedup_geomean"], 1.5, places=5)
        self.assertAlmostEqual(h_out["reward"], 1.5, places=5)
        self.assertEqual(h_out["check_H1.3"], 1)

        hidden_fail = dict(hidden_ok, **{"H1.3": {"passed": False}})
        hf_out = self._run_score(rep, base, trust, hidden_fail)
        self.assertEqual(hf_out["qualified"], 0)
        self.assertEqual(hf_out["reward"], 0.0)
        self.assertEqual(hf_out["check_H1.3"], 0)


class HiddenEvalLogicTests(unittest.TestCase):
    def test_load_manifest_and_checksum_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            hdir = Path(tmp)
            (hdir / "prompts").mkdir()
            (hdir / "prompts/prompt_p1.json").write_text('{"prompt_ids": [1, 2], "n": 2}')
            sha = hidden_eval.sha256_file(hdir / "prompts/prompt_p1.json")
            man = {
                "schema_version": 1,
                "name": "unit-hidden",
                "prompts": [{"id": "p1", "n_tokens": 2, "prompt_json": "prompts/prompt_p1.json",
                             "distribution": False, "baseline_ms_per_round": 6.4}],
                "scoring_tiers": ["p1"],
                "sha256": {"prompts/prompt_p1.json": sha},
            }
            (hdir / "manifest.json").write_text(json.dumps(man))
            loaded, errs = hidden_eval.load_manifest(hdir)
            self.assertIsNotNone(loaded)
            self.assertEqual(errs, [])

            # Tamper file -> checksum failure
            (hdir / "prompts/prompt_p1.json").write_text('{"prompt_ids": [1, 3], "n": 2}')
            _, errs2 = hidden_eval.load_manifest(hdir)
            self.assertTrue(any("checksum mismatch" in e for e in errs2))

    def test_judge_distribution_accepts_good_and_rejects_bad(self):
        defaults = json.loads((ROOT / "starter/runtime/tests/thresholds.json").read_text())
        pcfg = {"id": "gsm8k_1k", "threshold_tier": "1242", "starter_tf_accept": 2.6}
        thresh = hidden_eval.resolve_thresholds(pcfg, defaults, {"default": {"tf_accept_drop_tol": 0.35}})
        good_tf = {"valid": True, "kl_mean": 0.01, "kl_p99": 0.15, "top1_agree": 0.98,
                   "conf_top1": 0.995, "n_confident": 250, "tf_accept": 2.55}
        good_fr = {"passed": True, "first_diff": 25}
        ok, reasons = hidden_eval.judge_distribution(pcfg, good_tf, good_fr, thresh)
        self.assertTrue(ok, reasons)

        bad_tf = dict(good_tf, kl_mean=0.5, tf_accept=1.5)
        ok2, reasons2 = hidden_eval.judge_distribution(pcfg, bad_tf, {"passed": False, "first_diff": 2}, thresh)
        self.assertFalse(ok2)
        self.assertGreaterEqual(len(reasons2), 3)


class TestShHiddenEntrypointTests(unittest.TestCase):
    def _setup_sandbox(self, root: Path, *, hidden_rc: int = 0, with_hidden_manifest: bool = True):
        tests = root / "tests"
        tests.mkdir()
        shutil.copy2(TESTS_DIR / "test.sh", tests / "test.sh")
        shutil.copy2(TESTS_DIR / "score.py", tests / "score.py")
        shutil.copy2(TESTS_DIR / "baseline.json", tests / "baseline.json")
        for name in ("cubin_store.py", "trust.py", "frozen_diff.py"):
            (tests / name).write_text('print(\'{"ok": true}\')\n')
        for name in ("task/starter/runtime", "tests/trusted/starter/runtime", "weights", "ref", "ckpt", "hidden"):
            (root / name).mkdir(parents=True, exist_ok=True)
        (root / "ref/ref_short.json").write_text("{}")
        (root / "ckpt/config.json").write_text("{}")
        if with_hidden_manifest:
            (root / "hidden/manifest.json").write_text('{"schema_version": 1, "prompts": []}')
        (tests / "evaluate.py").write_text(
            "import json, os, pathlib\n"
            "runs = pathlib.Path(os.environ['NMB_RUNS'])\n"
            "runs.mkdir(parents=True, exist_ok=True)\n"
            "trust = pathlib.Path(os.environ['NMB_TRUST_DIR'])\n"
            "(trust / 'trust_0.jsonl').write_text('{\"ok\": true}\\n')\n"
            "(runs / 'all.report.json').write_text(json.dumps({\n"
            "  'T1.2': {'passed': True}, 'T1.3': {'passed': True},\n"
            "  'timing': {'per_context': {'1242': {'external_ms_per_round': 3.2}, '8192': {'external_ms_per_round': 3.2},\n"
            "                             '32768': {'external_ms_per_round': 3.2}, '131072': {'external_ms_per_round': 3.2}}}\n"
            "}))\n"
        )
        (tests / "hidden_eval.py").write_text(
            "import json, pathlib, sys\n"
            f"rc = {hidden_rc}\n"
            "logs = pathlib.Path(sys.argv[-1])\n"
            "logs.mkdir(parents=True, exist_ok=True)\n"
            "if rc == 0 and '--dry-run' not in sys.argv:\n"
            "  (logs / 'hidden.report.json').write_text(json.dumps({\n"
            "    'scoring_tiers': ['p1'], 'H1.2': {'passed': True}, 'H1.3': {'passed': True},\n"
            "    'H1.4': {'passed': True}, 'H2.2': {'passed': True},\n"
            "    'timing': {'per_prompt': {'p1': {'external_ms_per_round': 4.0, 'baseline_ms_per_round': 6.0}}}\n"
            "  }))\n"
            "sys.exit(rc)\n"
        )
        return tests

    def _run(self, root: Path, tests: Path, extra_env: dict) -> subprocess.CompletedProcess:
        logs = root / "logs"
        env = dict(
            os.environ,
            TASK_DIR=str(root / "task"),
            LOGS_DIR=str(logs),
            NMB_REF=str(root / "ref"),
            NMB_CKPT=str(root / "ckpt"),
            NMB_WCACHE=str(root / "weights"),
            NMB_HIDDEN=str(root / "hidden"),
            NMB_PY=sys.executable,
            VERIFIER_TMP=str(root / "tmp"),
            VERIFIER_EVAL_FLAGS="",
            USB_FLASHINFER_AOT="0",
            **extra_env,
        )
        return subprocess.run(["bash", str(tests / "test.sh")], env=env, capture_output=True, text=True, timeout=20)

    def test_hidden_present_scores_on_hidden(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests = self._setup_sandbox(root, hidden_rc=0, with_hidden_manifest=True)
            res = self._run(root, tests, {"USB_REQUIRE_HIDDEN": "1"})
            self.assertEqual(res.returncode, 0, res.stderr)
            rw = json.loads((root / "logs/reward.json").read_text())
            self.assertEqual(rw["qualified"], 1)
            self.assertEqual(rw["hidden_verified"], 1)
            self.assertAlmostEqual(rw["reward"], 1.5, places=5)

    def test_require_hidden_missing_returns_infra_exit_3(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests = self._setup_sandbox(root, with_hidden_manifest=False)
            res = self._run(root, tests, {"USB_REQUIRE_HIDDEN": "1"})
            self.assertEqual(res.returncode, 3)
            self.assertFalse((root / "logs/reward.json").exists())
            self.assertTrue((root / "logs/infrastructure_error.json").is_file())

    def test_public_only_when_hidden_not_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests = self._setup_sandbox(root, with_hidden_manifest=False)
            res = self._run(root, tests, {"USB_REQUIRE_HIDDEN": "0"})
            self.assertEqual(res.returncode, 0, res.stderr)
            rw = json.loads((root / "logs/reward.json").read_text())
            self.assertEqual(rw["qualified"], 1)
            self.assertEqual(rw["hidden_verified"], 0)

    def test_hidden_infra_error_propagates_exit_3(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests = self._setup_sandbox(root, hidden_rc=3, with_hidden_manifest=True)
            res = self._run(root, tests, {"USB_REQUIRE_HIDDEN": "1"})
            self.assertEqual(res.returncode, 3)
            self.assertFalse((root / "logs/reward.json").exists())


if __name__ == "__main__":
    unittest.main()
