"""CPU-only tests: isolated authorization, resource ownership, and secret-free receipts."""
from contextlib import nullcontext
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from ultrafast_bench.modal import subscription_login as login


AUTH = json.dumps({"auth_mode": "chatgpt", "tokens": {
    "access_token": "synthetic-access", "refresh_token": "synthetic-refresh"}}).encode()
TOKEN = "synthetic-claude-token"


class LocalAuthorization(unittest.TestCase):
    def test_api_key_uses_profile_variable_and_never_enters_cli_arguments(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-api-key"}, clear=True), \
                patch.object(login.subprocess, "run") as run:
            self.assertEqual(login.api_login("openai-api"), {"OPENAI_API_KEY": "synthetic-api-key"})
            run.assert_not_called()

    def test_api_without_interactive_input_reports_only_the_variable_name(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(sys, "stdin", io.StringIO()), \
                self.assertRaisesRegex(login.LoginError, "OPENAI_API_KEY"):
            login.api_login("openai-api")

    def test_api_key_can_come_from_existing_gateway_env_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gateway.env"
            path.write_text("export ANTHROPIC_AUTH_TOKEN=synthetic-gateway-key\n")
            with patch.dict(os.environ, {"USB_CLAUDE_ENV_FILE": str(path)}, clear=True):
                self.assertEqual(login.api_login("claude-gateway"), {"ANTHROPIC_AUTH_TOKEN": "synthetic-gateway-key"})

    def test_env_file_failure_does_not_echo_credential_diagnostics(self):
        from ultrafast_bench.cli import UsageError
        with patch("ultrafast_bench.cli.llm_env", side_effect=UsageError("synthetic-private-key")), \
                self.assertRaises(login.LoginError) as error:
            login.api_login("claude-gateway")
        self.assertNotIn("synthetic-private-key", str(error.exception))

    def test_codex_uses_a_dedicated_login_and_removes_temporary_material(self):
        directories = []

        def authorize(command, env):
            self.assertEqual(command, ["/bin/codex", "-c", 'cli_auth_credentials_store="file"',
                                       "login", "--device-auth"])
            directory = Path(env["CODEX_HOME"])
            directories.append(directory)
            self.assertNotEqual(str(directory), "/existing-codex-home")
            self.assertFalse((directory / "auth.json").exists())
            self.assertNotIn("OPENAI_API_KEY", env)
            self.assertNotIn("CODEX_API_KEY", env)
            (directory / "auth.json").write_bytes(AUTH)
            return Mock(returncode=0)

        with patch.dict(os.environ, {"CODEX_HOME": "/existing-codex-home", "OPENAI_API_KEY": "synthetic-key"}), \
                patch.object(login.shutil, "which", return_value="/bin/codex"), \
                patch.object(login.subprocess, "run", side_effect=authorize):
            self.assertEqual(login.codex_login(device_auth=True), AUTH)
            self.assertEqual(os.environ["CODEX_HOME"], "/existing-codex-home")
        self.assertFalse(directories[0].exists())

    def test_codex_rejects_api_keys_missing_refresh_tokens_and_invalid_json(self):
        invalid = [b'{"OPENAI_API_KEY":"synthetic-key"}', b'{"tokens":{"access_token":"only"}}',
                   b'{"tokens":[]}', b'null', b'not-json']
        directories = []
        for material in invalid:
            def authorize(command, env):
                directories.append(Path(env["CODEX_HOME"]))
                (directories[-1] / "auth.json").write_bytes(material)
                return Mock(returncode=0)
            with self.subTest(material=material), \
                    patch.object(login.shutil, "which", return_value="/bin/codex"), \
                    patch.object(login.subprocess, "run", side_effect=authorize), \
                    self.assertRaises(login.LoginError):
                login.codex_login()
        self.assertTrue(all(not directory.exists() for directory in directories))

    def test_claude_reads_existing_token_without_a_cli_or_token_argv(self):
        with patch.dict(os.environ, {"CLAUDE_CODE_OAUTH_TOKEN": TOKEN}, clear=True), \
                patch.object(login.subprocess, "run") as run:
            self.assertEqual(login.claude_login(), TOKEN)
            with patch.object(sys, "stdin", io.StringIO("stdin-token\n")):
                self.assertEqual(login.claude_login(token_stdin=True), "stdin-token")
            run.assert_not_called()

    def test_claude_interactive_authorization_uses_hidden_input(self):
        directories = []

        def authorize(command, env):
            self.assertEqual(command, ["/bin/claude", "setup-token"])
            self.assertNotIn("ANTHROPIC_API_KEY", env)
            self.assertNotIn("ANTHROPIC_AUTH_TOKEN", env)
            self.assertNotIn("ANTHROPIC_BASE_URL", env)
            directories.append(Path(env["CLAUDE_CONFIG_DIR"]))
            self.assertTrue(directories[-1].is_dir())
            return Mock(returncode=0)

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "synthetic-key"}, clear=True), \
                patch.object(sys, "stdin", Mock(isatty=Mock(return_value=True))), \
                patch.object(login.shutil, "which", return_value="/bin/claude"), \
                patch.object(login.subprocess, "run", side_effect=authorize), \
                patch.object(login.getpass, "getpass", return_value=TOKEN) as hidden:
            self.assertEqual(login.claude_login(), TOKEN)
            hidden.assert_called_once()
        self.assertFalse(directories[0].exists())

    def test_claude_without_terminal_or_with_empty_input_cannot_start_auth(self):
        with patch.dict(os.environ, {}, clear=True), \
                patch.object(sys, "stdin", io.StringIO("")), \
                patch.object(login.shutil, "which", return_value="/bin/claude"), \
                patch.object(login.subprocess, "run") as run:
            with self.assertRaisesRegex(login.LoginError, "interactive terminal"):
                login.claude_login()
            with self.assertRaisesRegex(login.LoginError, "empty"):
                login.claude_login(token_stdin=True)
            run.assert_not_called()


class Provisioning(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(login, "STATE_DIR", Path(self.directory) / "receipts"))
        self.sdk = Mock()
        self.enterContext(patch.dict(sys.modules, {"modal": self.sdk}))
        self.upload = Mock()
        self.sdk.Volume.from_name.return_value.batch_upload.return_value = nullcontext(self.upload)
        self.addCleanup(self.sdk.Sandbox.create.assert_not_called)
        self.addCleanup(self.sdk.Image.from_registry.assert_not_called)

    def provision(self, agent="codex"):
        return login.provision(agent, "main", "profile-a", AUTH if agent == "codex" else TOKEN, "new-login")

    def test_codex_creates_v2_volume_and_uploads_a_private_auth_file(self):
        uploaded = []
        self.upload.put_file.side_effect = lambda source, path, mode: uploaded.append((source.read(), path, mode))
        self.assertEqual(self.provision(), "new-login")
        self.sdk.Volume.objects.create.assert_called_once_with("new-login", environment_name="main",
                                                               version=2, allow_existing=False)
        self.sdk.Volume.from_name.return_value.batch_upload.assert_called_once_with(force=False)
        self.assertEqual(uploaded, [(AUTH, "/auth.json", 0o600)])
        self.sdk.Secret.objects.create.assert_not_called()
        self.sdk.Volume.objects.delete.assert_not_called()

    def test_api_provision_creates_one_secret_and_saves_only_its_reference(self):
        login.provision("api-openai-api", "main", "profile-a", {"OPENAI_API_KEY": TOKEN}, "api-login")
        self.sdk.Secret.objects.create.assert_called_once_with("api-login", {"OPENAI_API_KEY": TOKEN},
                                                               environment_name="main", allow_existing=False)
        path = login.reference_path("api-openai-api", "profile-a", "main")
        self.assertNotIn(TOKEN, path.read_text())
        with patch.object(login, "active_profile", return_value="profile-a"):
            self.assertEqual(login.default_credential("api-openai-api", "main"), "api-login")

    def test_claude_only_stores_token_in_the_secret_not_the_receipt(self):
        self.provision("claude-code")
        self.sdk.Secret.objects.create.assert_called_once_with("new-login", {"CLAUDE_CODE_OAUTH_TOKEN": TOKEN},
                                                               environment_name="main", allow_existing=False)
        path = login.reference_path("claude-code", "profile-a", "main")
        self.assertEqual(json.loads(path.read_text()), dict(agent="claude-code", profile="profile-a",
                                                          environment="main", credential="new-login"))
        self.assertNotIn(TOKEN, path.read_text())
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(path.parent.stat().st_mode & 0o777, 0o700)
        self.sdk.Volume.objects.create.assert_not_called()

    def test_receipts_are_scoped_to_both_profile_and_environment(self):
        self.provision()
        with patch.object(login, "active_profile", return_value="profile-a"):
            self.assertEqual(login.default_credential("codex", "main"), "new-login")
            with self.assertRaises(login.LoginError):
                login.default_credential("codex", "other-env")
        with patch.object(login, "active_profile", return_value="profile-b"), self.assertRaises(login.LoginError):
            login.default_credential("codex", "main")

    def test_resource_collision_never_deletes_or_overwrites_existing_credentials(self):
        for agent, manager in [("codex", self.sdk.Volume.objects), ("claude-code", self.sdk.Secret.objects)]:
            with self.subTest(agent=agent):
                login.save_reference(agent, "profile-a", "main", "old-login")
                manager.create.side_effect = RuntimeError(TOKEN)
                with self.assertRaises(login.LoginError) as error:
                    self.provision(agent)
                self.assertNotIn(TOKEN, str(error.exception))
                manager.delete.assert_not_called()
                path = login.reference_path(agent, "profile-a", "main")
                self.assertEqual(json.loads(path.read_text())["credential"], "old-login")

    def test_failed_upload_deletes_only_new_resource_and_retains_old_receipt(self):
        login.save_reference("codex", "profile-a", "main", "old-login")
        self.upload.put_file.side_effect = RuntimeError(TOKEN)
        with self.assertRaises(login.LoginError) as error:
            self.provision()
        self.assertNotIn(TOKEN, str(error.exception))
        self.sdk.Volume.objects.delete.assert_called_once_with("new-login", environment_name="main")
        path = login.reference_path("codex", "profile-a", "main")
        self.assertEqual(json.loads(path.read_text())["credential"], "old-login")

    def test_failed_atomic_receipt_update_retains_old_file_and_rolls_back_resource(self):
        login.save_reference("claude-code", "profile-a", "main", "old-login")
        path = login.reference_path("claude-code", "profile-a", "main")
        with patch.object(Path, "replace", side_effect=OSError("disk full")), self.assertRaises(login.LoginError):
            self.provision("claude-code")
        self.assertEqual(json.loads(path.read_text())["credential"], "old-login")
        self.assertEqual(list(path.parent.glob("*.tmp")), [])
        self.sdk.Secret.objects.delete.assert_called_once_with("new-login", environment_name="main")

    def test_failed_cleanup_reports_only_resource_name_and_no_raw_sdk_error(self):
        self.upload.put_file.side_effect = RuntimeError(TOKEN)
        self.sdk.Volume.objects.delete.side_effect = RuntimeError(TOKEN)
        with self.assertRaises(login.LoginError) as error:
            self.provision()
        self.assertIn("new-login", str(error.exception))
        self.assertNotIn(TOKEN, str(error.exception))
        self.assertFalse(login.reference_path("codex", "profile-a", "main").exists())

    def test_failed_authorization_creates_no_cloud_credential(self):
        with patch.object(sys, "argv", ["login", "codex"]), \
                patch.object(login, "require_sdk"), \
                patch.object(login, "active_profile", return_value="profile-a"), \
                patch.object(login, "codex_login", side_effect=login.LoginError("authorization incomplete")), \
                patch.object(sys, "stderr", io.StringIO()):
            self.assertEqual(login.main(), 1)
        self.sdk.Volume.objects.create.assert_not_called()
        self.sdk.Secret.objects.create.assert_not_called()


if __name__ == "__main__":
    unittest.main()
