"""CPU-only account failover checks with fake CLI replies and temporary credentials."""
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import call, patch

from harbor.agents.installed.base import NonZeroAgentExitCodeError
from harbor.models.agent.context import AgentContext

from ultrafast_bench import cli as usb
from . import test_rate_limit as fixtures
from ultrafast_bench.agents.rate_limit import _is_account_unavailable, terminal_quota


class KeyFallbackTests(unittest.IsolatedAsyncioTestCase):
    setUp = fixtures.RateLimitTests.setUp
    agent = fixtures.RateLimitTests.agent
    environment = fixtures.RateLimitTests.environment

    def enable_backup(self, agent, *, value="offline-backup"):
        agent._fallback_key_env = "ARK_API_KEY_BACKUP"
        self.enterContext(patch.dict(os.environ, ARK_API_KEY="offline-primary", ARK_API_KEY_BACKUP=value))

    async def test_each_ark_cli_switches_and_resumes_without_waiting(self):
        cases = (
            ("dsh", "test", "ARK_API_KEY", {"type": "final", "sessionId": "original", "reason": {
                "kind": "error", "error": {"status": 401, "message": "invalid API key"}}}, "--session-id original"),
            ("zcode", "test", "ARK_API_KEY", {"type": "turn.failed", "sessionId": "original", "payload": {
                "error": {"attribution": {"source": "provider", "statusCode": 403}}}}, "--resume original"),
            ("kimi-code", "kimi/test", "KIMI_MODEL_API_KEY",
             "error: failed to run prompt: HTTP 402 insufficient balance", "kimi --continue"),
        )
        for profile, model, key, error, resume in cases:
            with self.subTest(profile=profile):
                agent = self.agent(profile, model)
                self.enable_backup(agent)
                env, commands = self.environment(agent, [(1, error), (0, {"type": "turn.completed"})])
                await agent.run("original objective", env, AgentContext())
                self.assertNotEqual(commands[0][1].get(key), "offline-backup")
                self.assertEqual(commands[1][1][key], "offline-backup")
                self.assertIn(resume, commands[1][0])
                self.sleep.assert_not_awaited()
                self.assertTrue(any(".key-fallback-" in c.kwargs["command"] for c in env.exec.await_args_list))
                if profile == "zcode":
                    configs = [c for c in env.exec.await_args_list if "cfg.write_text" in c.kwargs["command"]]
                    self.assertEqual(configs[-1].kwargs["env"][key], "offline-backup")
                for c in env.exec.await_args_list:
                    self.assertNotIn("offline-backup", c.kwargs["command"])
                    self.assertNotIn("offline-primary", c.kwargs["command"])

    async def test_primary_success_never_uses_backup(self):
        agent = self.agent("dsh", "test")
        self.enable_backup(agent)
        env, commands = self.environment(agent, [(0, {"type": "final", "reason": {"kind": "success"}})])
        await agent.run("original objective", env, AgentContext())
        self.assertEqual(len(commands), 1)
        self.assertFalse(agent._fallback_overrides)

    async def test_fallback_overrides_launch_scope_and_restores_it(self):
        agent = self.agent('zcode', 'glm-5.4')
        self.enable_backup(agent)
        error = {'type': 'turn.failed', 'sessionId': 'original',
                 'payload': {'error': {'statusCode': 401}}}
        env, commands = self.environment(agent, [(1, error), (0, {'type': 'turn.completed'})])
        with env.scoped_exec_env({'ARK_API_KEY': 'launch-key', 'UNRELATED': 'preserved'}):
            await agent.run('original objective', env, AgentContext())
            self.assertEqual(env._merge_env(None)['ARK_API_KEY'], 'launch-key')
        self.assertEqual([e['ARK_API_KEY'] for _, e in commands], ['launch-key', 'offline-backup'])
        self.assertTrue(all(e['UNRELATED'] == 'preserved' for _, e in commands))
        self.sleep.assert_not_awaited()

    async def test_both_accounts_limited_switch_once_then_wait(self):
        agent = self.agent("kimi-code", "kimi/test")
        self.enable_backup(agent)
        error = "error: failed to run prompt: HTTP 429 Too Many Requests"
        env, commands = self.environment(agent, [(1, error), (1, error), (0, {"type": "turn.completed"})])
        await agent.run("original objective", env, AgentContext())
        self.assertEqual(self.sleep.await_args_list, [call(600)])
        self.assertEqual([v["KIMI_MODEL_API_KEY"] for _, v in commands],
                         ["offline-fixture", "offline-backup", "offline-backup"])

    async def test_backup_auth_failure_does_not_loop(self):
        cases = (
            ("kimi-code", "kimi/test", 1, "error: failed to run prompt: HTTP 401 Invalid API key"),
            ("dsh", "test", 0, {"type": "final", "reason": {"kind": "error", "error": {"status": 401}}}),
            ("zcode", "test", 0, {"type": "turn.failed", "payload": {"error": {"status": 401}}}),
        )
        for profile, model, rc, error in cases:
            with self.subTest(profile=profile):
                agent = self.agent(profile, model)
                self.enable_backup(agent)
                env, commands = self.environment(agent, [(rc, error), (rc, error)])
                with self.assertRaisesRegex(NonZeroAgentExitCodeError, "no unused backup key"):
                    await agent.run("original objective", env, AgentContext())
                self.assertEqual(len(commands), 2)
                self.sleep.assert_not_awaited()

    async def test_missing_session_keeps_original_instruction(self):
        agent = self.agent("kimi-code", "kimi/test")
        self.enable_backup(agent)
        env, commands = self.environment(agent, [
            (1, "error: failed to run prompt: connection error"), (0, {"type": "turn.completed"}),
        ], saved=False)
        await agent.run("original objective", env, AgentContext())
        self.assertIn("original objective", commands[1][1].values())
        self.assertNotIn("kimi --continue", commands[1][0])
        self.sleep.assert_not_awaited()

    def test_duplicate_key_has_no_fallback(self):
        agent = self.agent("kimi-code", "kimi/test")
        self.enable_backup(agent, value="offline-fixture")
        self.assertFalse(agent._pending_fallback())

    def test_only_provider_failures_trigger_fallback(self):
        for error in ({"status": 400, "message": "invalid request parameter"},
                      {"status": 422, "message": "context length exceeded"},
                      {"attribution": {"source": "tool", "statusCode": 403}, "message": "permission denied"}):
            with self.subTest(error=error):
                self.assertFalse(_is_account_unavailable(error))
        for error in ({"status": 503}, {"code": "insufficient_quota"}, "Connection error", "HTTP 401 Invalid API key"):
            self.assertTrue(_is_account_unavailable(error))
        log = json.dumps({"role": "tool", "content": "HTTP 401 Invalid API key"})
        self.assertIsNone(terminal_quota("kimi-code.txt", log, failed=True, classify=_is_account_unavailable))

    def profile(self):
        primary, backup = self.logs / "primary.key", self.logs / "backup.key"
        primary.write_text("offline-primary\n")
        backup.write_text("offline-backup\n")
        return dict(name="offline", model="test", api="openai_chat_completions", base_url="https://example.invalid/v1",
                    api_key_env="ARK_API_KEY", key_file=str(primary), fallback_api_key_env="ARK_API_KEY_BACKUP",
                    fallback_key_file=str(backup), _file="offline.toml")

    def test_key_loading_priority_and_optional_backup(self):
        profile = self.profile()
        self.assertEqual(usb.llm_env(profile), {"ARK_API_KEY": "offline-primary", "ARK_API_KEY_BACKUP": "offline-backup"})
        with patch.dict(os.environ, ARK_API_KEY="host-primary", ARK_API_KEY_BACKUP="host-backup"):
            self.assertEqual(usb.llm_env(profile), {})
        (self.logs / "primary.key").unlink()
        self.assertEqual(usb.llm_env(profile)["ARK_API_KEY"], "offline-backup")
        (self.logs / "backup.key").unlink()
        self.assertEqual(usb.llm_env(profile), {})

    def test_launch_passes_only_variable_names_in_argv_and_records(self):
        profile = self.profile()
        a = SimpleNamespace(install_only=False, mode="full", budget_hours=None, verify="full",
                            jobs_dir=str(self.logs), job_name="offline", extra=[])
        target = dict(name="offline", _file="target.toml", task="offline")
        harness = dict(name="dsh", apis=[profile["api"]], agent="ultrafast_bench.agents.ark_clis:DeepSeekHarness",
                       version="test", source="image", endpoint="kwargs", _file="harness.toml")
        with patch.object(usb, "task_toml", return_value={"agent": {"timeout_sec": 300}}), \
             patch.object(usb, "harness_dir", return_value=None), \
             patch.object(usb, "git_head", return_value="offline"), \
             patch.object(usb, "file_sha256", return_value="offline"):
            argv, env, record, _ = usb.build_run(a, target, harness, profile, None)
        self.assertIn("fallback_key_env=ARK_API_KEY_BACKUP", argv)
        self.assertIn("ARK_API_KEY_BACKUP=${ARK_API_KEY_BACKUP}", argv)
        self.assertEqual(env["ARK_API_KEY_BACKUP"], "offline-backup")
        for value in ("offline-primary", "offline-backup"):
            self.assertNotIn(value, json.dumps(argv))
            self.assertNotIn(value, json.dumps(record))


if __name__ == "__main__":
    unittest.main()
