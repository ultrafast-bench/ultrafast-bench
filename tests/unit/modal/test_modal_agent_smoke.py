from contextlib import contextmanager
import io
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from ultrafast_bench.modal import agent_smoke as smoke


class Smoke(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.args = SimpleNamespace(agent="codex", env="main", credential="saved-login", timeout=300,
                                    logs_dir=self.root, budget_usd=2.0)
        self.enterContext(patch.object(smoke.login, "require_sdk"))
        self.enterContext(patch.object(sys, "stdout", io.StringIO()))

    def test_plan_allocates_nothing_and_needs_no_login(self):
        with patch.object(sys, "argv", ["smoke", "codex"]), \
                patch.object(smoke.login, "default_credential") as login, \
                patch.object(smoke, "subscription_sandbox") as create:
            self.assertEqual(smoke.main(), 0)
            login.assert_not_called()
            create.assert_not_called()

    def test_insufficient_reservation_stops_before_remote_resources(self):
        self.args.budget_usd = 0.01
        with patch.object(smoke, "subscription_sandbox") as create, self.assertRaisesRegex(ValueError, "budget"):
            smoke.execute(self.args, smoke.estimate("codex", 300))
        create.assert_not_called()

    def test_codex_reuses_login_in_two_sequential_sandboxes(self):
        events = []
        box = Mock(object_id="sb-fixture")
        network = Mock()
        network.wait.return_value = 0
        network.stdout.read.return_value = '{"public_docs":true,"direct_ip_blocked":true}'
        response = Mock()
        response.wait.return_value = 0
        response.stdout.read.return_value = json.dumps(dict(exit_code=0, reply_ok=True, diagnostic=""))
        box.exec.side_effect = [network, response, network, response]

        @contextmanager
        def session(agent, credential, environment, timeout, log_dir):
            self.assertEqual(credential, "saved-login")
            events.append("start")
            try:
                yield box, "usb-codex"
            finally:
                events.append("closed")

        with patch.object(smoke, "subscription_sandbox", side_effect=session):
            self.assertEqual(smoke.execute(self.args, smoke.estimate("codex", 300)), 0)
        self.assertEqual(events, ["start", "closed", "start", "closed"])
        report = json.loads((self.root / "smoke-ledger.json").read_text())[0]
        self.assertTrue(report["passed"])
        self.assertEqual(len(report["sessions"]), 2)
        self.assertFalse(report["native_search_verified"])

    def test_native_probe_closes_stdin_and_redacts_credential_diagnostics(self):
        import os
        secret = "synthetic-smoke-private-token"
        script = "import os,sys; assert sys.stdin.read()==''; print(os.environ['CLAUDE_CODE_OAUTH_TOKEN']); sys.exit(3)"
        process = subprocess.run([sys.executable, "-c", smoke.CLI_CHECK, "claude-code", sys.executable, "-c", script],
                                 capture_output=True, text=True, timeout=10,
                                 env={**os.environ, "CLAUDE_CODE_OAUTH_TOKEN": secret})
        self.assertEqual(process.returncode, 0, process.stderr)
        report = json.loads(process.stdout)
        self.assertEqual(report["exit_code"], 3)
        self.assertFalse(report["reply_ok"])
        self.assertNotIn(secret, process.stdout)
        self.assertIn("[redacted]", report["diagnostic"])

    def test_failed_policy_check_stops_before_any_model_request(self):
        box = Mock(object_id="sb-fixture")
        box.exec.return_value.wait.return_value = 1
        box.exec.return_value.stderr.read.return_value = "fixture policy failure"
        closed = []

        @contextmanager
        def session(*args, **kwargs):
            try:
                yield box, "usb-codex"
            finally:
                closed.append(True)

        with patch.object(smoke, "subscription_sandbox", side_effect=session), self.assertRaises(RuntimeError):
            smoke.execute(self.args, smoke.estimate("codex", 300))
        box.exec.assert_called_once()
        self.assertEqual(closed, [True])
        report = json.loads((self.root / "smoke-ledger.json").read_text())[0]
        self.assertFalse(report["passed"])
        self.assertEqual(report["error_type"], "RuntimeError")


if __name__ == "__main__":
    unittest.main()
