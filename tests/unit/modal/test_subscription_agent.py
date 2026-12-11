"""CPU-only regression tests for subscription selection, exclusive use and credential persistence."""
import asyncio
from contextlib import nullcontext
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, call, patch

from ultrafast_bench.modal import subscription_agent as agent
from ultrafast_bench.modal import subscription_check as check


class SandboxLifecycle(unittest.TestCase):
    def setUp(self):
        class AlreadyExistsError(Exception):
            pass

        self.sdk = Mock()
        self.sdk.exception.AlreadyExistsError = AlreadyExistsError
        self.volume = self.sdk.Volume.from_name.return_value
        self.volume.object_id = "vo-private"
        self.box = self.sdk.Sandbox.create.return_value
        self.box.exec.return_value.wait.return_value = 0
        self.box.poll.return_value = None
        self.modules = patch.dict(sys.modules, {"modal": self.sdk, "modal.stream_type": Mock()})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.enterContext(patch.object(agent.network, "proxy_image", return_value=Mock()))
        self.images = self.enterContext(patch.object(agent, "build_images", return_value=(
            Mock(object_id="im-agent"), Mock(object_id="im-proxy"))))
        self.attach = self.enterContext(patch.object(agent.network, "attach", return_value=Mock()))

    def session(self, provider="codex"):
        return agent.subscription_sandbox(provider, "my-login", "private-env", 120)

    def test_codex_has_one_writer_and_commits_even_if_command_fails(self):
        with self.assertRaisesRegex(ValueError, "CLI failed"), self.session() as (_, binary):
            self.assertEqual(binary, "usb-codex")
            options = self.sdk.Sandbox.create.call_args.kwargs
            self.assertEqual(options["volumes"], {options["env"]["CODEX_HOME"]: self.volume})
            self.assertNotEqual(options["env"]["CODEX_HOME"], "/root/.codex",
                                "The image's version probe can populate the default home before the Volume mounts")
            self.assertNotIn("secrets", options)
            self.assertEqual(options["outbound_cidr_allowlist"], [])
            self.assertNotIn("outbound_domain_allowlist", options)
            self.assertIn("auth.openai.com", {route["host"] for route in self.attach.call_args.args[2]})
            self.sdk.Volume.from_name.assert_called_once_with("my-login", environment_name="private-env", version=2)

            self.sdk.Sandbox.create.side_effect = self.sdk.exception.AlreadyExistsError()
            with self.assertRaisesRegex(RuntimeError, "already using"), self.session():
                self.fail("The second writer was admitted")
            self.assertEqual(options["name"], "codex-vo-private")
            self.assertEqual(self.sdk.Sandbox.create.call_args.kwargs["name"], options["name"])
            self.assertEqual(self.sdk.Sandbox.create.call_args.kwargs["app"], options["app"])
            self.box.terminate.assert_not_called()
            raise ValueError("CLI failed")
        self.assertIn(call.exec("sync", agent.CODEX_DIR, timeout=30), self.box.mock_calls)
        self.assertEqual(self.box.mock_calls[-1], call.terminate(wait=True))

    def test_new_claude_sandbox_mounts_only_its_named_secret(self):
        with self.session("claude-code") as (_, binary):
            self.assertEqual(binary, "claude")
            options = self.sdk.Sandbox.create.call_args.kwargs
            self.assertNotIn("volumes", options)
            self.assertNotIn("gpu", options)
            self.assertEqual(options["secrets"], [self.sdk.Secret.from_name.return_value])
            self.sdk.Secret.from_name.assert_called_once_with("my-login", environment_name="private-env",
                                                             required_keys=["CLAUDE_CODE_OAUTH_TOKEN"])
            self.assertEqual(options["outbound_cidr_allowlist"], [])
            self.assertNotIn("outbound_domain_allowlist", options)
            self.assertNotIn("ENABLE_CLAUDEAI_MCP_SERVERS", options["env"])
            self.assertIn("api.anthropic.com", {route["host"] for route in self.attach.call_args.args[2]})
        self.assertEqual(self.box.exec.call_count, 1)
        self.box.terminate.assert_called_once_with(wait=True)

    def test_cached_images_never_build_and_changed_inputs_are_rejected(self):
        manifest = dict(inputs=agent.image_inputs("codex"), agent_image="im-agent", proxy_image="im-proxy")
        with agent.subscription_sandbox("codex", "my-login", "private-env", 120, images=manifest):
            pass
        self.images.assert_not_called()
        self.assertEqual(self.sdk.Image.from_id.call_args_list, [call("im-agent"), call("im-proxy")])
        manifest["inputs"]["version"] = "old"
        self.sdk.Sandbox.create.reset_mock()
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            with agent.subscription_sandbox("codex", "my-login", "private-env", 120, images=manifest):
                pass
        self.sdk.Sandbox.create.assert_not_called()

    def test_unavailable_source_filter_never_reaches_credentials_or_agent(self):
        self.attach.side_effect = RuntimeError("filter unavailable")
        with self.assertRaisesRegex(RuntimeError, "filter unavailable"), self.session():
            self.fail("agent admitted without its source filter")
        self.box.exec.assert_called_once_with("sync", agent.CODEX_DIR, timeout=30)
        self.box.terminate.assert_called_once_with(wait=True)

    def test_audit_failure_still_commits_login_and_terminates(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(agent.network, "save_audit", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                with agent.subscription_sandbox("codex", "my-login", "private-env", 120, log_dir=Path(directory) / "audit"):
                    pass
        self.assertIn(call.exec("sync", agent.CODEX_DIR, timeout=30), self.box.mock_calls)
        self.assertEqual(self.box.mock_calls[-1], call.terminate(wait=True))

    def test_failed_check_and_failed_flush_both_terminate(self):
        for results, message in [([1, 0], "Invalid codex"), ([0, 1], "commit")]:
            with self.subTest(message=message):
                self.box.terminate.reset_mock()
                self.box.exec.return_value.wait.side_effect = results
                with self.assertRaisesRegex(RuntimeError, message), self.session():
                    self.assertEqual(results[0], 0, "invalid credentials reached the CLI")
                self.box.terminate.assert_called_once_with(wait=True)


class Credentials(unittest.TestCase):
    def test_rotated_file_survives_next_start_without_reseeding(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"CODEX_HOME": directory}), \
                patch.object(check.subprocess, "run", return_value=Mock(returncode=0, stdout=b"Logged in using ChatGPT")) as cli:
            path = Path(directory) / "auth.json"
            seed = {"auth_mode": "chatgpt", "tokens": {"access_token": "access", "refresh_token": "first"}}
            path.write_text(json.dumps(seed))
            self.assertTrue(check.codex_subscription())
            seed["tokens"]["refresh_token"] = "renewed"
            replacement = path.with_suffix(".tmp")
            replacement.write_text(json.dumps(seed))
            replacement.replace(path)
            self.assertTrue(check.codex_subscription())
            self.assertEqual(json.loads(path.read_text())["tokens"]["refresh_token"], "renewed")
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            cli.return_value.stdout = b"Logged in using an API key"
            self.assertFalse(check.codex_subscription())
            for invalid in [{"OPENAI_API_KEY": "synthetic"}, {"tokens": {"access_token": "only"}}]:
                path.write_text(json.dumps(invalid))
                self.assertFalse(check.codex_subscription())

    def test_claude_rejects_gateway_api_key_or_another_login_method(self):
        status = dict(loggedIn=True, authMethod="oauth_token", apiProvider="firstParty")
        with patch.dict(os.environ, {"CLAUDE_CODE_OAUTH_TOKEN": "synthetic"}, clear=True), \
                patch.object(check.subprocess, "check_output", return_value=json.dumps(status)) as cli:
            self.assertTrue(check.claude_subscription())
            for field, value in [("loggedIn", False), ("authMethod", "api_key"), ("apiProvider", "bedrock")]:
                cli.return_value = json.dumps({**status, field: value})
                self.assertFalse(check.claude_subscription())
            with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "other"}):
                cli.reset_mock()
                self.assertFalse(check.claude_subscription())
                cli.assert_not_called()


class Command(unittest.TestCase):
    def test_saved_resource_is_used_by_default_and_explicit_override_still_works(self):
        for override in ([], ["--credential", "manual-login"]):
            with self.subTest(override=override), \
                    patch.object(sys, "argv", ["launcher", *override, "codex", "exec", "reply"]), \
                    patch.object(sys, "stdin", Mock(isatty=Mock(return_value=True))), \
                    patch.object(sys, "stdout", Mock()), patch.object(sys, "stderr", Mock()), \
                    patch.object(agent.login, "require_sdk"), \
                    patch.object(agent.login, "default_credential", return_value="saved-login") as saved, \
                    patch.object(agent, "subscription_sandbox", return_value=nullcontext((Mock(), "codex"))) as create, \
                    patch.object(agent, "run_cli", new=AsyncMock(return_value=0)):
                self.assertEqual(agent.main(), 0)
                self.assertEqual(create.call_args.args[1], "manual-login" if override else "saved-login")
                if override:
                    saved.assert_not_called()
                else:
                    saved.assert_called_once_with("codex", agent.config.ENVIRONMENT)

    def test_print_mode_and_codex_exec_remain_headless_in_a_terminal(self):
        for provider, cli, args in [("claude-code", "claude", ["-p", "reply"]), ("codex", "codex", ["exec", "-"])]:
            with self.subTest(provider=provider):
                box = Mock(object_id="sb-test")
                argv = ["launcher", "--credential", "only-a-name", provider, *args]
                with patch.object(sys, "argv", argv), patch.object(sys, "stdin", Mock()), \
                        patch.object(sys, "stdout", Mock()), patch.object(sys, "stderr", Mock()), \
                        patch.object(agent.login.importlib.metadata, "version", return_value=agent.config.SDK_VERSION), \
                        patch.object(agent, "subscription_sandbox", return_value=nullcontext((box, cli))), \
                        patch.object(agent, "run_cli", new=AsyncMock(return_value=0)) as run:
                    self.assertEqual(agent.main(), 0)
                    run.assert_awaited_once_with(box, [cli, *args], False, b"")

    def test_interactive_cli_attaches_a_pty_and_propagates_its_status(self):
        box, process = Mock(), Mock()
        process.attach.aio = AsyncMock()
        process.wait.aio = AsyncMock(return_value=3)
        box.exec.aio = AsyncMock(return_value=process)
        self.assertEqual(asyncio.run(agent.run_cli(box, ["claude"], True, b"")), 3)
        box.exec.aio.assert_awaited_once_with("claude", pty=True, text=False)
        process.attach.aio.assert_awaited_once()

    def test_batch_forwards_stdin_both_streams_and_exit_code(self):
        async def stream(data):
            yield data

        box = Mock()
        process = Mock(stdout=stream(b"reply"), stderr=stream(b"diagnostic"))
        process.wait.aio = AsyncMock(return_value=17)
        process.stdin.drain.aio = AsyncMock()
        box.exec.aio = AsyncMock(return_value=process)
        with patch.object(sys, "stdout", Mock(buffer=io.BytesIO())) as out, \
                patch.object(sys, "stderr", Mock(buffer=io.BytesIO())) as err:
            status = asyncio.run(agent.run_cli(box, ["codex", "exec", "-"], False, b"prompt"))
        self.assertEqual((out.buffer.getvalue(), err.buffer.getvalue(), status), (b"reply", b"diagnostic", 17))
        box.exec.aio.assert_awaited_once_with("codex", "exec", "-", pty=False, text=False)
        process.stdin.write.assert_called_once_with(b"prompt")
        process.stdin.write_eof.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
