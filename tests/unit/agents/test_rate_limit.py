"""Run `python -m unittest ultrafast_bench.agents.test_rate_limit` in the Harbor venv."""
import asyncio
import json
import os
import tempfile
import tomllib
import unittest
from contextlib import nullcontext
from contextvars import ContextVar
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import AsyncMock, Mock, call, patch

from harbor.agents.factory import AgentFactory
from harbor.agents.installed.base import ApiRateLimitError, NonZeroAgentExitCodeError
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.models.agent.context import AgentContext
from harbor.models.environment_type import EnvironmentType
from harbor.models.trial.config import AgentConfig
from harbor.trial.errors import AgentTimeoutError, VerifierTimeoutError
from harbor.trial.trial import Trial

from ultrafast_bench.agents.rate_limit import CONTINUE_TASK, terminal_malformed_tool_call, terminal_quota


PROFILES = Path(__file__).resolve().parents[3] / "configs/harnesses"
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
KIMI_QUOTA_EXHAUSTED = (FIXTURES / 'kimi_quota_exhausted.jsonl').read_text()
DSH_MALFORMED = (FIXTURES / 'dsh_malformed_response.jsonl').read_text()
# Synthetic Claude Code 429 rate-limit result event.
CLAUDE_QUOTA_EXHAUSTED = (FIXTURES / 'claude_quota_exhausted.jsonl').read_text()
CLAUDE_409 = {"type": "result", "subtype": "success", "is_error": True, "session_id": "saved-session",
              "result": "API Error: 409 Account quota limit reached; please retry after window reset"}
CODEX_429 = {"type": "turn.failed", "error": {"message": "unexpected status 429 Too Many Requests"}}
KIMI_RESUME_429 = (Path(__file__).resolve().parents[2] / "fixtures/kimi_resume_429.txt").read_text()


class RateLimitTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.logs = Path(temp.name)
        keys = {k: "offline-fixture" for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "KIMI_MODEL_API_KEY")}
        keys["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
        self.enterContext(patch.dict(os.environ, keys, clear=True))
        self.sleep = self.enterContext(patch("ultrafast_bench.agents.rate_limit.sleep", new_callable=AsyncMock))
        self.enterContext(patch("harbor.trial.sync_trajectory.sync_trajectory", return_value=nullcontext()))

    def agent(self, profile, model, **kwargs):
        descriptor = tomllib.loads((PROFILES / f"{profile}.toml").read_text())
        cls = AgentFactory.get_agent_class_from_config(AgentConfig(name=descriptor["agent"]))
        return cls(logs_dir=self.logs, model_name=model, logger=Mock(), **kwargs)

    def key_files(self, values=('primary-fixture', 'backup-fixture')):
        paths = []
        for i, value in enumerate(values):
            path = self.logs / f'key-{i}'
            path.write_text(value)
            path.chmod(0o600)
            paths.append(str(path))
        return paths

    async def test_backup_key_precedes_wait_and_preserves_each_native_session(self):
        for profile, model, variable, quota, flag in (
            ('kimi-code-max', 'openai/kimi-k3.1-pro', 'KIMI_MODEL_API_KEY', KIMI_QUOTA_EXHAUSTED,
             'kimi --continue'),
            ('zcode', 'glm-5.4', 'ARK_API_KEY', {'type': 'turn.failed', 'sessionId': 'original',
                'payload': {'error': {'statusCode': 429}}}, '--resume original'),
            ('dsh', 'deepseek-v4.1-flash', 'ARK_API_KEY', {'type': 'final', 'sessionId': 'original',
                'reason': {'kind': 'error', 'error': {'statusCode': 429}}}, '--session-id original'),
        ):
            with self.subTest(profile=profile):
                self.sleep.reset_mock()
                agent = self.agent(profile, model, quota_key_files=self.key_files(), quota_key_env=variable,
                                   **({'base_url': 'http://localhost/v1'} if profile == 'kimi-code-max' else {}))
                agent._upload_config_text = AsyncMock()
                env, commands = self.environment(agent, [(1, quota), (0, {'type': 'turn.completed'})])
                await agent.run('original objective', env, AgentContext())
                self.sleep.assert_not_awaited()
                self.assertEqual([e[variable] for _, e in commands], ['primary-fixture', 'backup-fixture'])
                self.assertIn(flag, commands[1][0])
                for secret in ('primary-fixture', 'backup-fixture'):
                    self.assertNotIn(secret, '\n'.join(c for c, _ in commands))
                    self.assertNotIn(secret, str(agent.logger.mock_calls))
                    self.assertNotIn(secret, str(agent._upload_config_text.await_args_list))

    async def test_rotation_overrides_harbor_agent_env_and_restores_its_scope(self):
        agent = self.agent('zcode', 'glm-5.4', quota_key_files=self.key_files(), quota_key_env='ARK_API_KEY')
        quota = {'type': 'turn.failed', 'sessionId': 'original', 'payload': {'error': {'statusCode': 429}}}
        env, commands = self.environment(agent, [(1, quota), (0, {'type': 'turn.completed'})])
        with env.scoped_exec_env({'ARK_API_KEY': 'fixed-launch-key', 'UNRELATED': 'preserved'}):
            await agent.run('original objective', env, AgentContext())
            self.assertEqual(env._merge_env(None)['ARK_API_KEY'], 'fixed-launch-key')
        self.assertNotIn('ARK_API_KEY', env._merge_env(None) or {})
        self.assertEqual([e['ARK_API_KEY'] for _, e in commands], ['primary-fixture', 'backup-fixture'])
        self.assertTrue(all(e['UNRELATED'] == 'preserved' for _, e in commands))

    async def test_wait_only_after_all_keys_rejected_and_exclude_wait_from_budget(self):
        self.sleep.side_effect = self.virtual_clock()
        quota = {'type': 'turn.failed', 'sessionId': 'original', 'payload': {'error': {'statusCode': 429}}}
        agent = self.agent('zcode', 'glm-5.4', quota_key_files=self.key_files(), quota_key_env='ARK_API_KEY')
        env, commands = self.environment(agent, [(1, quota), (1, quota), (0, {'type': 'turn.completed'})])
        await self.phase(agent, env, 30)
        self.sleep.assert_awaited_once_with(600)
        self.assertEqual([e['ARK_API_KEY'] for _, e in commands],
                         ['primary-fixture', 'backup-fixture', 'primary-fixture'])
        self.assertTrue(all('--resume original' in c for c, _ in commands[1:]))

    async def test_expired_key_cooldown_allows_switch_without_another_wait(self):
        advance = self.virtual_clock()
        quota = {'type': 'turn.failed', 'sessionId': 'original', 'payload': {'error': {'statusCode': 429}}}
        agent = self.agent('zcode', 'glm-5.4', quota_key_files=self.key_files(), quota_key_env='ARK_API_KEY')
        env, commands = self.environment(agent, [(1, quota), (1, quota), (0, {'type': 'turn.completed'})])
        native = agent._run_native

        async def elapsed(*args):
            if len(commands) == 1:
                await advance(601)
            return await native(*args)

        agent._run_native = elapsed
        await self.phase(agent, env, 1000)
        self.sleep.assert_not_awaited()
        self.assertEqual([e['ARK_API_KEY'] for _, e in commands],
                         ['primary-fixture', 'backup-fixture', 'primary-fixture'])

    async def test_duplicate_credentials_do_not_count_as_a_backup(self):
        agent = self.agent('zcode', 'glm-5.4', quota_key_files=self.key_files(('same', 'same')),
                           quota_key_env='ARK_API_KEY')
        quota = {'type': 'turn.failed', 'sessionId': 'original', 'payload': {'error': {'statusCode': 429}}}
        env, commands = self.environment(agent, [(1, quota), (0, {'type': 'turn.completed'})])
        await agent.run('original objective', env, AgentContext())
        self.sleep.assert_awaited_once_with(600)
        self.assertEqual([e['ARK_API_KEY'] for _, e in commands], ['same', 'same'])

    async def test_authentication_failure_does_not_rotate_credentials(self):
        agent = self.agent('zcode', 'glm-5.4', quota_key_files=self.key_files(), quota_key_env='ARK_API_KEY')
        error = {'type': 'turn.failed', 'sessionId': 'original', 'payload': {'error': {'statusCode': 401}}}
        env, commands = self.environment(agent, [(1, error)])
        with self.assertRaises(NonZeroAgentExitCodeError):
            await agent.run('original objective', env, AgentContext())
        self.sleep.assert_not_awaited()
        self.assertEqual(len(commands), 1)
        self.assertEqual(agent._quota_key_index, 0)

    def environment(self, agent, replies, *, saved=True):
        commands = []
        outputs = iter(replies)

        async def execute(command, **kwargs):
            if f"tee {agent.environment_logs_dir / agent.quota_log}" in command:
                commands.append((command, env._merge_env(kwargs.get("env")) or {}))
                rc, event = next(outputs)
                return ExecResult(return_code=rc, stdout=event if isinstance(event, str) else json.dumps(event))
            if "CODEX_RUNTIME_ID" in command:
                return ExecResult(return_code=0, stdout="CODEX_RUNTIME_ID 1000 1000")
            if " -print -quit" in command:
                return ExecResult(return_code=0, stdout="saved-session-file" if saved else "")
            return ExecResult(return_code=0)

        env = Mock(default_user=None, exec=AsyncMock(side_effect=execute), upload_file=AsyncMock())
        env._persistent_env = {}
        env._exec_env_overlays = ContextVar('fixture_exec_env', default=())
        env.scoped_exec_env = MethodType(BaseEnvironment.scoped_exec_env, env)
        env._merge_env = MethodType(BaseEnvironment._merge_env, env)
        env.type.return_value = EnvironmentType.DOCKER
        return env, commands

    def phase(self, agent, env, seconds, *, metadata=None, mode="full", **options):
        # Exercise the installed Trial's real phase and timeout handling, with no container.
        task = SimpleNamespace(config=SimpleNamespace(metadata=metadata or {}))
        config = SimpleNamespace(agent=SimpleNamespace(env={"USB_RUN_MODE": mode}))
        trial = Mock(task=task, config=config, agent=agent, user_agent=None, agent_environment=env,
                     _emit=AsyncMock(), _now=Trial._now,
                     _configure_web_tools=AsyncMock())
        for method in (env.with_default_user, trial._phase_network_policy, trial._log_context):
            method.return_value = nullcontext()
        if isinstance(env.scoped_exec_env, Mock):
            env.scoped_exec_env.return_value = nullcontext()
        return Trial._run_agent_phase(trial, target=SimpleNamespace(), instruction="original objective",
                                      timeout_sec=seconds, user=None, **options)

    def virtual_clock(self):
        loop = asyncio.get_running_loop()
        real_time = loop.time
        offset = 0
        self.enterContext(patch.object(loop, "slow_callback_duration", float("inf")))
        self.enterContext(patch.object(loop, "time", lambda: real_time() + offset))

        async def advance(seconds):
            nonlocal offset
            offset += seconds
            # Let the loop dispatch due timers and deliver any cancellation.
            await asyncio.sleep(0)
            await asyncio.sleep(0)

        return advance

    async def test_each_registered_cli_retries_and_resumes(self):
        dsh = {"type": "final", "sessionId": "original", "reason": {"kind": "error", "error": {"code": "RATE_LIMIT"}}}
        zcode = {"type": "turn.failed", "sessionId": "original", "payload": {"error": {
            "attribution": {"source": "provider", "statusCode": 429}, "code": "AccountQuotaExceeded"}}}
        cases = (
            ("claude-code", "anthropic/test", 0, CLAUDE_409, "--resume saved-session"),
            ("codex", "openai/test", 1, CODEX_429, "exec resume --last"),
            ("kimi-code", "kimi/test", 1, "error: failed to run prompt: provider.rate_limit: usage quota", "kimi --continue"),
            ("dsh", "test", 1, dsh, "--session-id original"),
            ("zcode", "test", 0, zcode, "--resume original"),
        )
        for profile, model, rc, event, resume in cases:
            with self.subTest(profile=profile):
                self.sleep.reset_mock()
                agent = self.agent(profile, model)
                env, commands = self.environment(agent, [(rc, event), (rc, event), (0, {"type": "turn.completed"})])
                await agent.run("original objective", env, AgentContext())
                self.assertEqual(self.sleep.await_args_list, [call(600), call(600)])
                first, second, third = [cmd for cmd, _ in commands]
                self.assertNotIn(resume, first)
                self.assertIn(resume, second)
                self.assertIn(resume, third)
                self.assertFalse(agent._resume)
                self.assertEqual(sum("mv -- " in c.kwargs["command"] for c in env.exec.await_args_list), 2)

    async def test_quota_before_session_reuses_original_instruction(self):
        agent = self.agent("codex", "openai/test")
        env, commands = self.environment(agent, [(1, CODEX_429), (0, {"type": "turn.completed"})], saved=False)
        await agent.run("original objective", env, AgentContext())
        second = commands[1][0]
        self.assertIn("original objective", second)
        self.assertNotIn("resume --last", second)
        self.sleep.assert_awaited_once_with(600)

    async def test_kimi_real_resume_failure_keeps_retrying_same_session(self):
        for rc in (0, 1):
            with self.subTest(exit_code=rc):
                self.sleep.reset_mock()
                agent = self.agent("kimi-code", "kimi/test")
                env, commands = self.environment(agent, [
                    (1, "error: failed to run prompt: provider.rate_limit: usage quota"),
                    (rc, KIMI_RESUME_429), (0, {"type": "turn.completed"}),
                ])
                await agent.run("original objective", env, AgentContext())
                self.assertEqual(self.sleep.await_args_list, [call(600), call(600)])
                self.assertEqual(len(commands), 3)
                for command, variables in commands[1:]:
                    self.assertIn("kimi --continue", command)
                    self.assertIn(CONTINUE_TASK, variables.values())

    async def test_native_typed_rate_limit_is_also_resumed(self):
        agent = self.agent("kimi-code", "kimi/test")
        env, _ = self.environment(agent, [])
        agent._run_native = AsyncMock(side_effect=[ApiRateLimitError("provider throttle"), None])
        await agent.run("original objective", env, AgentContext())
        self.sleep.assert_awaited_once_with(600)
        self.assertEqual(agent._run_native.await_args_list[1].args[0], CONTINUE_TASK)

    async def test_kimi_old_retry_does_not_hide_a_later_failure(self):
        retry = {"role": "meta", "type": "turn.step.retrying", "status_code": 429,
                 "error_name": "rate_limit", "error_message": "usage quota"}
        generic = "error: failed to run prompt: Prompt turn ended with reason: failed"
        cases = [
            json.dumps(retry),  # intermediate notice without a terminal failure
            json.dumps(retry) + '\n' + json.dumps({"role": "assistant", "content": "recovered"}) + '\n' + generic,
            json.dumps(retry) + '\nerror: failed to run prompt: HTTP 401 Invalid API key',
            json.dumps(retry) + '\n' + json.dumps({**retry, "status_code": 500, "error_name": "server_error"}) + '\n' + generic,
            json.dumps({"role": "tool", "content": "provider.rate_limit HTTP 429"}) + '\n' + generic,
        ]
        for output in cases:
            with self.subTest(output=output):
                self.sleep.reset_mock()
                agent = self.agent("kimi-code", "kimi/test")
                env, _ = self.environment(agent, [(1, output)])
                with self.assertRaises(NonZeroAgentExitCodeError) as raised:
                    await agent.run("original objective", env, AgentContext())
                self.assertNotIsInstance(raised.exception, ApiRateLimitError)
                self.sleep.assert_not_awaited()

    async def test_real_claude_quota_resumes_with_one_eight_hour_budget(self):
        advance = self.virtual_clock()
        self.sleep.side_effect = advance
        session = json.loads(CLAUDE_QUOTA_EXHAUSTED)['session_id']
        submitted = dict(type='result', subtype='success', is_error=False,
                         stop_reason='end_turn', session_id=session)
        for exitcode in (0, 1):
            with self.subTest(exitcode=exitcode):
                self.sleep.reset_mock()
                agent = self.agent('claude-code', 'anthropic/test', reasoning_effort='high')
                env, commands = self.environment(agent, [(exitcode, CLAUDE_QUOTA_EXHAUSTED),
                    (exitcode, CLAUDE_QUOTA_EXHAUSTED), (0, submitted), (0, submitted)])
                execute = env.exec.side_effect
                durations = iter((8509, 300, 1000, 18992))  # 28801 active seconds, plus two waits.

                async def elapsed(command, **kwargs):
                    result = await execute(command, **kwargs)
                    if '--print 2>&1 | tee ' in command:
                        await advance(next(durations))
                    return result

                env.exec.side_effect = elapsed
                with self.assertRaisesRegex(AgentTimeoutError, '28800 seconds'):
                    await self.phase(agent, env, 28800, metadata={'sol_budget_reminder': 'Keep optimizing.'})
                self.assertEqual(len(commands), 4)
                self.assertEqual(self.sleep.await_args_list, [call(600), call(600)])
                self.assertIn(f'--resume {session} --print', commands[1][0])
                self.assertIn(f'--resume {session} --print', commands[2][0])
                self.assertIn(f'--resume {session} --print', commands[3][0])
                self.assertTrue(all('--effort high' in c for c, _ in commands))
                for (_, variables), remaining in zip(commands[1:], (20291, 19991, 18991), strict=True):
                    self.assertTrue(any(f'{remaining} seconds remain' in text for text in variables.values()))
                self.assertEqual(sum('.rate-limit-' in c.kwargs['command'] for c in env.exec.await_args_list), 2)
                self.assertFalse(agent._resume)
                self.assertIsNone(agent._phase_budget_sec)

    def test_claude_structured_quota_fields_and_terminal_boundaries(self):
        original = json.loads(CLAUDE_QUOTA_EXHAUSTED)
        for event in (original, {**original, 'result': '', 'api_error_type': None},
                      {**original, 'api_error_status': '429'},
                      {**original, 'api_error_status': None, 'result': ''}):
            for failed in (False, True):
                with self.subTest(event=event, failed=failed):
                    stop = terminal_quota('claude-code.txt', json.dumps(event), failed=failed)
                    self.assertIsNotNone(stop)
                    self.assertEqual(stop.session_id, original['session_id'])
        for event in ({**original, 'is_error': False},
                      {**original, 'api_error_status': 401},
                      {**original, 'api_error_status': 403},
                      {**original, 'api_error_type': 'insufficient_quota', 'result': 'insufficient_quota'},
                      {'type': 'user', 'message': {'content': [{'type': 'tool_result',
                          'content': CLAUDE_QUOTA_EXHAUSTED}]}}):
            self.assertIsNone(terminal_quota('claude-code.txt', json.dumps(event), failed=True))
        success = json.dumps(dict(type='result', subtype='success', is_error=False))
        self.assertIsNone(terminal_quota('claude-code.txt', CLAUDE_QUOTA_EXHAUSTED + success, failed=True))

    async def test_real_kimi_quota_repeats_until_recovery_with_one_budget(self):
        advance = self.virtual_clock()
        self.sleep.side_effect = advance
        for last_attempt, timed_out in ((21200, False), (21301, True)):
            with self.subTest(last_attempt=last_attempt):
                agent = self.agent('kimi-code', 'kimi/test')
                env, commands = self.environment(agent, [(1, KIMI_QUOTA_EXHAUSTED),
                    (1, KIMI_QUOTA_EXHAUSTED), (0, {'role': 'assistant', 'content': 'recovered'})])
                native = agent._run_native
                durations = iter((7200, 300, last_attempt))

                async def elapsed(*args):
                    await advance(next(durations))
                    return await native(*args)

                agent._run_native = elapsed
                self.sleep.reset_mock()
                if timed_out:
                    with self.assertRaisesRegex(AgentTimeoutError, '28800 seconds'):
                        await self.phase(agent, env, 28800)
                else:
                    await self.phase(agent, env, 28800)
                    self.assertEqual(len(commands), 3)
                self.assertEqual(self.sleep.await_args_list, [call(600), call(600)])
                for command, _ in commands[1:]:
                    self.assertIn('kimi --continue', command)

    async def test_dsh_malformed_tool_arguments_resume_same_session(self):
        for exitcode in (0, 1):
            with self.subTest(exitcode=exitcode):
                agent = self.agent('dsh', 'test')
                quota = {'type': 'final', 'sessionId': 'native-session',
                         'reason': {'kind': 'error', 'error': {'code': 'RATE_LIMIT'}}}
                env, commands = self.environment(agent, [(exitcode, DSH_MALFORMED), (1, quota),
                    (exitcode, DSH_MALFORMED), (0, {'type': 'final', 'reason': {'kind': 'completed'}})])
                self.sleep.reset_mock()
                await agent.run('original objective', env, AgentContext())
                self.assertEqual(self.sleep.await_args_list, [call(1), call(600), call(2)])
                for command, _ in commands[1:]:
                    self.assertIn('--session-id native-session', command)
                archives = [c.kwargs['command'] for c in env.exec.await_args_list if 'mv --' in c.kwargs['command']]
                self.assertEqual(sum('.malformed-response-' in c for c in archives), 2)
                self.assertEqual(sum('.rate-limit-' in c for c in archives), 1)

    async def test_dsh_persistent_malformed_output_stops_after_bounded_retries(self):
        agent = self.agent('dsh', 'test')
        env, commands = self.environment(agent, [(1, DSH_MALFORMED)] * 4)
        with self.assertRaisesRegex(NonZeroAgentExitCodeError, 'malformed tool-call arguments'):
            await agent.run('original objective', env, AgentContext())
        self.assertEqual(len(commands), 4)
        self.assertEqual(self.sleep.await_args_list, [call(1), call(2), call(4)])

    async def test_dsh_successful_tools_reset_malformed_failure_streak(self):
        agent = self.agent('dsh', 'test')
        progress = json.dumps({'type': 'tool_result', 'status': 'completed', 'result': 'file read'})
        env, commands = self.environment(agent, [(1, progress + '\n' + DSH_MALFORMED)] * 5
                                        + [(0, {'type': 'final', 'reason': {'kind': 'completed'}})])
        await agent.run('original objective', env, AgentContext())
        self.assertEqual(len(commands), 6)
        self.assertEqual(self.sleep.await_args_list, [call(1)] * 5)

    async def test_dsh_parser_recovery_does_not_extend_budget_or_change_session(self):
        agent = self.agent('dsh', 'test')
        env, commands = self.environment(agent, [(1, DSH_MALFORMED)])
        self.sleep.side_effect = self.virtual_clock()
        with self.assertRaisesRegex(AgentTimeoutError, '0.5 seconds'):
            await self.phase(agent, env, 0.5)
        self.assertEqual(len(commands), 1)
        self.sleep.reset_mock()
        agent._quota_session_id = 'different-session'
        env, _ = self.environment(agent, [(1, DSH_MALFORMED)])
        with self.assertRaisesRegex(RuntimeError, 'different native session'):
            await agent.run('original objective', env, AgentContext())
        self.sleep.assert_not_awaited()

    async def test_plain_provider_error_can_resume_from_zcode_session_header(self):
        agent = self.agent("zcode", "test")
        header = json.dumps({"type": "turn.started", "sessionId": "session-from-cli"})
        env, commands = self.environment(agent, [(1, header + "\nHTTP 429 Too Many Requests"), (0, {"type": "turn.completed"})])
        await agent.run("original objective", env, AgentContext())
        self.assertIn("--resume session-from-cli", commands[1][0])
        self.sleep.assert_awaited_once_with(600)

    async def test_existing_load_resumes_without_reseeding(self):
        agent = self.agent("claude-code", "anthropic/test")
        agent.load_trajectory = self.logs / "previous-session.jsonl"
        agent._seed_load_trajectory = AsyncMock(return_value="previous-session")
        env, commands = self.environment(agent, [(1, {**CLAUDE_409, 'session_id': 'previous-session'}),
                                                (0, {"type": "result", "is_error": False})])
        self.sleep.side_effect = self.virtual_clock()
        await self.phase(agent, env, 30, load=True)
        agent._seed_load_trajectory.assert_awaited_once()
        self.assertIn("--resume previous-session", commands[0][0])
        self.assertIn("--resume previous-session", commands[1][0])
        self.assertIn(CONTINUE_TASK, commands[1][1].values())
        self.assertFalse(agent._load)

    async def test_native_claude_import_and_quota_resume_use_the_same_explicit_id(self):
        session = json.loads(CLAUDE_QUOTA_EXHAUSTED)['session_id']
        path = self.logs / (session + '.jsonl')
        path.write_text(json.dumps({'type': 'user', 'sessionId': session, 'message': 'original objective'}))
        agent = self.agent('claude-code', 'anthropic/test', load_trajectory=path)
        env, commands = self.environment(agent, [(1, CLAUDE_QUOTA_EXHAUSTED),
                                                (0, {'type': 'result', 'is_error': False})])
        self.sleep.side_effect = self.virtual_clock()
        with patch.object(agent, '_seed_load_trajectory', wraps=agent._seed_load_trajectory) as load:
            await self.phase(agent, env, 30, load=True)
        load.assert_awaited_once()
        self.assertEqual(len(commands), 2)
        self.assertTrue(all(f'--resume {session} --print' in command for command, _ in commands))
        self.assertTrue(all('--continue' not in command for command, _ in commands))
        self.sleep.assert_awaited_once_with(600)

    async def test_early_claude_submissions_resume_to_deadline_across_quota(self):
        task = PROFILES.parents[1] / "tasks/dpsk-v41f-single-stream-decode/task.toml"
        metadata = tomllib.loads(task.read_text())["metadata"]
        agent = self.agent("claude-code", "anthropic/test")
        submitted = dict(type="result", subtype="success", is_error=False, stop_reason="end_turn", session_id="original")
        env, commands = self.environment(agent, [(0, submitted), (0, CLAUDE_409), (0, submitted), (0, submitted)])
        table = "| KA (per layer) | 41.0 | 0 | 5.1 | 47.7 | 9.3x |"
        execute = env.exec.side_effect
        advance = self.virtual_clock()
        self.sleep.side_effect = advance
        durations = iter([14248, 300, 1000, 13253])

        async def elapsed(command, **kwargs):
            if "awk " in command:
                return ExecResult(return_code=0, stdout=table)
            result = await execute(command, **kwargs)
            if "--print 2>&1 | tee " in command:
                await advance(next(durations))
            return result

        env.exec.side_effect = elapsed
        with self.assertRaisesRegex(AgentTimeoutError, "28800 seconds"):
            await self.phase(agent, env, 28800, metadata=metadata)
        self.assertEqual(len(commands), 4)
        self.assertNotIn("--resume ", commands[0][0])
        self.assertTrue(any("original objective" in s and "28800" in s for s in commands[0][1].values()))
        for (cmd, variables), remaining in zip(commands[1:], (14552, 14252, 13252), strict=True):
            self.assertIn("--resume original --print", cmd)
            prompt = next(v for v in variables.values() if table in v)
            self.assertIn(f"{remaining} seconds remain", prompt)
            self.assertIn("dev/sol.py --contexts 1242 --measured", prompt)
            self.assertIn("A/B", prompt)
        self.assertEqual(sum(".early-submit-" in c.kwargs["command"] for c in env.exec.await_args_list), 2)
        self.sleep.assert_awaited_once_with(600)
        self.assertFalse(agent._resume)
        self.assertIsNone(agent._submitted_session)
        self.assertIsNone(agent._sol_budget_reminder)

    async def test_smoke_or_unconfigured_claude_can_finish(self):
        for metadata, mode in (({"sol_budget_reminder": "SOL"}, "smoke"), ({}, "full")):
            with self.subTest(metadata=metadata, mode=mode):
                agent = self.agent("claude-code", "anthropic/test")
                env, commands = self.environment(agent, [(0, {"type": "result", "subtype": "success"})])
                await self.phase(agent, env, 28800, metadata=metadata, mode=mode)
                self.assertEqual(len(commands), 1)
                self.assertIn("original objective", commands[0][1].values())

    async def test_failed_or_incomplete_claude_output_is_not_an_early_submission(self):
        success = dict(type="result", subtype="success", is_error=False, session_id="original")
        error = dict(type="result", subtype="error_during_execution", is_error=True, result="API Error: 401")
        for final in ({"type": "assistant"}, error):
            with self.subTest(final=final):
                agent = self.agent("claude-code", "anthropic/test")
                output = "\n".join(map(json.dumps, (success, final)))
                env, commands = self.environment(agent, [(0, output)])
                with self.assertRaises(NonZeroAgentExitCodeError):
                    await self.phase(agent, env, 28800, metadata={"sol_budget_reminder": "SOL"})
                self.assertEqual(len(commands), 1)
                self.sleep.assert_not_awaited()

    async def test_explicit_key_pool_takes_precedence_over_profile_fallback(self):
        self.enterContext(patch.dict(os.environ, ARK_API_KEY_BACKUP='profile-backup'))
        for status in (429, 401):
            with self.subTest(status=status):
                agent = self.agent('zcode', 'glm-5.4', quota_key_files=self.key_files(),
                                   quota_key_env='ARK_API_KEY', fallback_key_env='ARK_API_KEY_BACKUP')
                error = {'type': 'turn.failed', 'sessionId': 'original',
                         'payload': {'error': {'statusCode': status}}}
                env, commands = self.environment(agent, [(1, error), (0, {'type': 'turn.completed'})])
                if status == 401:
                    with self.assertRaises(NonZeroAgentExitCodeError):
                        await agent.run('original objective', env, AgentContext())
                    self.assertEqual(len(commands), 1)
                else:
                    await agent.run('original objective', env, AgentContext())
                    self.assertEqual([e['ARK_API_KEY'] for _, e in commands],
                                     ['primary-fixture', 'backup-fixture'])
                self.assertFalse(agent._fallback_overrides)
                self.sleep.assert_not_awaited()

    async def test_early_submission_stays_in_the_main_claude_session(self):
        agent = self.agent("claude-code", "anthropic/test")
        success = dict(type="result", subtype="success", is_error=False, stop_reason="end_turn")
        main = dict(success, session_id="main-session")
        child = dict(success, session_id="child-session", parent_tool_use_id="tool-id")
        original = "\n".join(map(json.dumps, (main, child)))
        env, commands = self.environment(agent, [(0, original), (0, dict(success, session_id="other-session"))])

        with self.assertRaisesRegex(RuntimeError, "resumed a different session"):
            await self.phase(agent, env, 28800, metadata={"sol_budget_reminder": "SOL"})
        self.assertEqual(len(commands), 2)
        self.assertIn("--resume main-session --print", commands[1][0])
        self.sleep.assert_not_awaited()

    async def test_external_cancellation_during_wait(self):
        agent = self.agent("claude-code", "anthropic/test")
        env, commands = self.environment(agent, [(1, CLAUDE_409)])
        waiting = asyncio.Event()

        async def park(seconds):
            waiting.set()
            await asyncio.Event().wait()

        self.sleep.side_effect = park
        task = asyncio.create_task(self.phase(agent, env, 30))
        await asyncio.wait_for(waiting.wait(), 5)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(len(commands), 1)
        self.assertFalse(any("mv -- " in c.kwargs["command"] for c in env.exec.await_args_list))
        self.assertIsNone(agent._phase_budget_sec)

    async def test_cumulative_eight_hour_budget_across_two_cooldowns(self):
        advance = self.virtual_clock()
        self.sleep.side_effect = advance
        for last_attempt, timed_out in ((3000, False), (3601, True)):
            with self.subTest(last_attempt=last_attempt):
                agent = self.agent("codex", "openai/test")
                env, commands = self.environment(agent, [(1, CODEX_429), (1, CODEX_429), (0, {"type": "turn.completed"})])
                turns = iter((10800, 14400, last_attempt))
                native = agent._run_native

                async def run_turn(*args):
                    await advance(next(turns))
                    return await native(*args)

                agent._run_native = run_turn
                self.sleep.reset_mock()
                phase = self.phase(agent, env, 28800)
                if timed_out:
                    with self.assertRaisesRegex(AgentTimeoutError, "28800 seconds"):
                        await phase
                else:
                    await phase
                    self.assertEqual(len(commands), 3)
                self.assertEqual(self.sleep.await_args_list, [call(600), call(600)])
                self.assertIsNone(agent._phase_budget_sec)

    async def test_handoff_notice_excludes_quota_cooldown(self):
        from ultrafast_bench.agents.rate_limit import _handoff_notice
        advance = self.virtual_clock()
        loop = asyncio.get_running_loop()
        env = Mock(exec=AsyncMock(return_value=ExecResult(return_code=0)))
        delivered = Mock()
        agent = self.agent("codex", "openai/test")
        async with asyncio.timeout(1200) as budget:
            async with _handoff_notice(env, budget.when, 600, delivered):
                await advance(350)
                self.sleep.side_effect = advance
                await agent._wait_for_quota(budget, 1)
                await advance(249)
                delivered.assert_not_called()
                await advance(2)
                await advance(0)  # dispatch the callback woken by the rescheduled timer
                delivered.assert_called_once()
                self.assertIn("deadline /task", env.exec.await_args.kwargs["command"])

    async def test_other_trial_and_verifier_keep_their_deadlines_during_cooldown(self):
        advance = self.virtual_clock()
        waiting, release = asyncio.Event(), asyncio.Event()

        async def park(seconds):
            waiting.set()
            await release.wait()

        self.sleep.side_effect = park
        agent = self.agent("claude-code", "anthropic/test")
        env, _ = self.environment(agent, [(1, CLAUDE_409), (0, {"type": "result", "is_error": False})])
        task = asyncio.create_task(self.phase(agent, env, 20))
        try:
            await asyncio.wait_for(waiting.wait(), 5)
            other_agent = Mock(run=lambda **kw: advance(61), extra_env={})
            with self.assertRaisesRegex(AgentTimeoutError, "60 seconds"):
                await self.phase(other_agent, Mock(), 60)
            verifier = Mock(verify=lambda: advance(16))
            with self.assertRaisesRegex(VerifierTimeoutError, "15 seconds"):
                await Trial._verify_with_timeout(None, verifier, 15)
        finally:
            release.set()
            await task

    async def test_authentication_failure_is_propagated(self):
        agent = self.agent("claude-code", "anthropic/test")
        env, _ = self.environment(agent, [(1, {**CLAUDE_409, "result": "API Error: 401 Invalid API key"})])
        with self.assertRaises(NonZeroAgentExitCodeError):
            await agent.run("original objective", env, AgentContext())
        self.sleep.assert_not_awaited()

    def test_only_terminal_provider_quota_triggers_retry(self):
        cases = (
            ("claude-code.txt", [{**CLAUDE_409, "is_error": False}]),
            ("claude-code.txt", [{**CLAUDE_409, "result": "API Error: 409 concurrent update conflict"}]),
            ("codex.txt", [CODEX_429, {"type": "turn.completed"}]),
            ("codex.txt", [{"type": "item.completed", "item": {"output": "HTTP 429 Too Many Requests"}}]),
            ("codex.txt", [{"type": "turn.failed", "error": {"status": 429, "code": "insufficient_quota"}}]),
            ("kimi-code.txt", [{"type": "turn.step.retrying", "status_code": 429}]),
            ("zcode.jsonl", [{"type": "turn.failed", "payload": {"error": {"attribution": {"source": "tool", "statusCode": 429}}}}]),
        )
        for name, events in cases:
            with self.subTest(name=name, events=events):
                self.assertIsNone(terminal_quota(name, "\n".join(map(json.dumps, events)), failed=True))

    def test_kimi_generic_failure_needs_latest_native_quota_cause(self):
        self.assertIsNotNone(terminal_quota('kimi-code.txt', KIMI_QUOTA_EXHAUSTED, failed=True))
        # A native terminal failure remains authoritative when the CLI exits zero.
        self.assertIsNotNone(terminal_quota('kimi-code.txt', KIMI_QUOTA_EXHAUSTED, failed=False))
        retry = json.dumps({'role': 'meta', 'type': 'turn.step.retrying', 'status_code': 429})
        failed = 'error: failed to run prompt: Prompt turn ended with reason: failed'
        for tail in (json.dumps({'role': 'assistant', 'content': 'done'}),
                     json.dumps({'role': 'tool', 'content': 'HTTP 429'}),
                     json.dumps({'role': 'meta', 'type': 'turn.step.retrying', 'status_code': 401}),
                     json.dumps({'type': 'turn.completed'})):
            self.assertIsNone(terminal_quota('kimi-code.txt', '\n'.join((retry, tail, failed)), failed=True))
        auth = 'error: failed to run prompt: HTTP 401 invalid API key'
        self.assertIsNone(terminal_quota('kimi-code.txt', retry + '\n' + auth, failed=True))
        self.assertIsNone(terminal_quota('kimi-code.txt', retry, failed=True))

    def test_only_terminal_dsh_tool_parser_failure_is_recoverable(self):
        self.assertEqual(terminal_malformed_tool_call(DSH_MALFORMED).session_id, 'native-session')
        original = json.loads(DSH_MALFORMED)
        for event in ({**original, 'sessionId': ''},
                      {**original, 'reason': {'kind': 'completed'}},
                      {**original, 'reason': {'kind': 'error', 'error': {'code': 'AUTHENTICATION_ERROR'}}},
                      {**original, 'reason': {'kind': 'error', 'error': {'code': 'MALFORMED_RESPONSE', 'message': 'unknown API body'}}},
                      {'type': 'tool_result', 'result': original}):
            self.assertIsNone(terminal_malformed_tool_call(json.dumps(event)))
        for event in ({'type': 'final', 'reason': {'kind': 'completed'}},
                      {'type': 'status', 'phase': 'turn_start'}, {'type': 'session', 'sessionId': 'new'}):
            self.assertIsNone(terminal_malformed_tool_call(DSH_MALFORMED + json.dumps(event)))


if __name__ == "__main__":
    unittest.main()
