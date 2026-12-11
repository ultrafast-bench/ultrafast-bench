import io
from contextlib import chdir
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from ultrafast_bench.modal import command


class ModalCommand(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict("os.environ", {"USB_OPENAI_MODEL": "gpt-6.2-sol", "OPENAI_API_KEY": "host-key-must-not-cross"}))
        self.harness, self.llm, self.meter, self.routes = command.resolve("codex-command", "openai-api")
        self.sdk = Mock()
        self.box = self.sdk.Sandbox.create.return_value
        self.box.poll.return_value = None
        self.box.exec.return_value.wait.return_value = 0
        self.enterContext(patch.dict(sys.modules, {"modal": self.sdk}))
        self.enterContext(patch.object(command.network, "proxy_image", return_value=Mock()))
        self.attach = self.enterContext(patch.object(command.network, "attach", return_value=Mock()))
        self.audit = self.enterContext(patch.object(command.network, "save_audit"))

    def session(self):
        return command.sandbox(self.harness, self.llm, self.meter, self.routes, "my-secret", "main", 420, "image", "logs")

    def test_provider_secret_stays_in_sidecar_and_agent_has_only_ephemeral_key(self):
        with self.session():
            options = self.sdk.Sandbox.create.call_args.kwargs
            self.assertNotIn("secrets", options)
            self.assertNotIn("gpu", options)
            self.assertEqual(options["outbound_cidr_allowlist"], [])
            self.assertNotIn("outbound_domain_allowlist", options)
            self.assertNotIn("host-key-must-not-cross", str(options))
            self.assertEqual(options["env"]["OPENAI_API_KEY"], self.attach.call_args.kwargs["token"])
            self.assertEqual(self.attach.call_args.kwargs["credential"], "my-secret")
        self.audit.assert_called_once()
        self.box.terminate.assert_called_once_with(wait=True)

    def test_filter_or_audit_failure_still_terminates(self):
        for failing in (self.attach, self.audit):
            self.box.terminate.reset_mock()
            failing.side_effect = RuntimeError("fixture failure")
            with self.assertRaises(RuntimeError), self.session():
                pass
            self.box.terminate.assert_called_once_with(wait=True)
            failing.side_effect = None

    def test_state_directories_get_dedicated_volumes_and_single_writer_name(self):
        self.harness["state_dirs"] = ["~/.example-cli", "/root/.second-state"]
        with self.session():
            options = self.sdk.Sandbox.create.call_args.kwargs
            self.assertEqual(set(options["volumes"]), {"/root/.example-cli", "/root/.second-state"})
            self.assertTrue(options["name"].startswith("command-state-"))
            calls = self.sdk.Volume.from_name.call_args_list
            self.assertNotEqual(calls[0].args[0], calls[1].args[0])
        self.box.exec.assert_called_once_with("sync", "/root/.example-cli", "/root/.second-state", timeout=30)

    def test_plan_needs_neither_credentials_nor_cloud_allocations(self):
        with patch.object(sys, "argv", ["run", "--harness", "codex-command", "--llm", "openai-api"]), \
                patch.object(sys, "stdout", io.StringIO()) as output, \
                patch.object(command.login, "default_credential") as credential:
            self.assertEqual(command.main(), 0)
            self.assertEqual(json.loads(output.getvalue())["mode"], "plan")
            credential.assert_not_called()
        self.sdk.App.lookup.assert_not_called()
        self.sdk.Sandbox.create.assert_not_called()

    def test_existing_gateway_env_file_resolves_model_without_forwarding_real_key(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "private.env"
            path.write_text("export ANTHROPIC_BASE_URL=https://gateway.example\n"
                            "export ANTHROPIC_MODEL=claude-example\n"
                            "export ANTHROPIC_AUTH_TOKEN=synthetic-private-key\n"
                            "export KEY_ALIAS=synthetic-private-key\n")
            with patch.dict("os.environ", {"USB_CLAUDE_ENV_FILE": str(path)}):
                harness, llm, meter, _ = command.resolve("claude-command", "claude-gateway")
                harness["agent_env"] = {"EXAMPLE_ALIAS": "${KEY_ALIAS}"}
                env = command.runtime_env(harness, llm, meter, "ephemeral-token")
            self.assertEqual(meter["model"], "claude-example")
            self.assertEqual(meter["base_url"], "https://gateway.example")
            self.assertNotIn("synthetic-private-key", json.dumps(env))
            self.assertEqual(env["EXAMPLE_ALIAS"], "ephemeral-token")

    def test_external_harness_directory_is_relative_to_repo_not_callers_directory(self):
        harness = {"source": "dir", "dir": "scripts/harness"}
        with tempfile.TemporaryDirectory() as directory, chdir(directory), \
                patch("ultrafast_bench.cli.check_harness_dir", return_value=[]):
            self.assertEqual(command.directory(harness), command.network.ROOT / "scripts/harness")


if __name__ == "__main__":
    unittest.main()
