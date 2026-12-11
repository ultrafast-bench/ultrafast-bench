import asyncio
import json
import os
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import AsyncMock, Mock, patch
from types import SimpleNamespace

from harbor.agents.factory import AgentFactory
from harbor.agents.installed.base import NonZeroAgentExitCodeError
from harbor.environments.base import ExecResult
from harbor.models.agent.context import AgentContext
from harbor.models.environment_type import EnvironmentType
from harbor.models.trial.config import AgentConfig

from ultrafast_bench import cli as usb
from ultrafast_bench.network.run import read_args
from ultrafast_bench.agents.long_run import DeepSeekHarness, KimiCode, ZCode, submitted_session
from ultrafast_bench.agents.network import NetworkGuard
from . import test_rate_limit as fixture


def success(kind, session='original'):
    if kind == 'zcode':
        return json.dumps({'type': 'turn.completed', 'sessionId': session,
                           'payload': {'resultType': 'success', 'response': 'OK'}}) + '\n' + json.dumps(
                               {'type': 'result', 'sessionId': session, 'response': 'OK'})
    if kind == 'dsh':
        return json.dumps({'type': 'final', 'sessionId': session, 'reason': {'kind': 'completed'}, 'text': 'OK'})
    return json.dumps({'role': 'assistant', 'content': 'OK'}) + '\n' + json.dumps(
        {'role': 'meta', 'type': 'session.resume_hint', 'session_id': session})


class LongRunTests(unittest.IsolatedAsyncioTestCase):
    virtual_clock = fixture.RateLimitTests.virtual_clock

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.logs = Path(temp.name)
        self.enterContext(patch.dict(os.environ, {'KIMI_MODEL_API_KEY': 'offline-fixture',
            'OPENAI_API_KEY': 'offline-fixture', 'LITELLM_LOCAL_MODEL_COST_MAP': 'True'}))

    def agent(self, kind):
        common = dict(logs_dir=self.logs, logger=Mock(), continue_until_timeout=True)
        if kind == 'kimi':
            return KimiCode(model_name='openai/kimi-k3.1-pro',
                            base_url='https://ark.cn-beijing.volces.com/api/plan/v3', **common)
        if kind == 'zcode':
            return ZCode(model_name='glm-5.4', reasoning_effort='max', **common)
        return DeepSeekHarness(model_name='deepseek-v4.1-flash', reasoning_effort='max',
                               max_tokens=131072, **common)

    async def test_same_session_continuation_quota_and_single_deadline(self):
        advance = self.virtual_clock()
        for kind in ('kimi', 'dsh', 'zcode'):
            agent = self.agent(kind)
            agent._phase_budget_sec = 0.08
            agent._upload_config_text = AsyncMock()
            commands = []

            async def execute(command, **kwargs):
                if f'tee {agent.environment_logs_dir / agent.quota_log}' in command:
                    commands.append(command)
                    if len(commands) == 2:
                        quota = (fixture.KIMI_QUOTA_EXHAUSTED if kind == 'kimi'
                                 else json.dumps({'type': 'final', 'sessionId': 'original',
                                      'reason': {'kind': 'error', 'error': {'code': 'RATE_LIMIT'}}}))
                        if kind == 'zcode':
                            quota = json.dumps({'type': 'turn.failed', 'sessionId': 'original',
                                                'payload': {'error': {'code': 'RATE_LIMIT'}}})
                        return ExecResult(return_code=1, stdout=quota)
                    if len(commands) >= 4:
                        await asyncio.Event().wait()
                    return ExecResult(return_code=0, stdout=success(kind))
                return ExecResult(return_code=0, stdout='saved-session-file' if ' -print -quit' in command else '')

            env = Mock(default_user=None, exec=AsyncMock(side_effect=execute), upload_file=AsyncMock())
            env.type.return_value = EnvironmentType.DOCKER
            context = AgentContext()
            with patch('ultrafast_bench.agents.rate_limit.sleep', side_effect=advance) as sleep:
                with self.assertRaises(TimeoutError):
                    await agent.run('original objective', env, context)
                sleep.assert_awaited_once_with(600)
            self.assertEqual(len(commands), 4)
            flag = 'kimi -r original' if kind == 'kimi' else '--session-id original'
            if kind == 'zcode':
                flag = '--resume original'
            self.assertNotIn(flag, commands[0])
            for cmd in commands[1:]:
                self.assertIn(flag, cmd)
            self.assertEqual(context.metadata['completed_turns'], 2)
            self.assertFalse(agent._resume)

    def test_terminal_errors_and_missing_session_are_not_submissions(self):
        for output, log in [('{}', 'dsh.jsonl'), ('{"type":"final","sessionId":"x","reason":{"kind":"error"}}', 'dsh.jsonl'),
                            ('{"type":"turn.completed","sessionId":"x","payload":{"resultType":"cancelled"}}', 'zcode.jsonl'),
                            ('{"role":"assistant","content":"OK"}', 'kimi-code.txt')]:
            with self.assertRaises(NonZeroAgentExitCodeError):
                submitted_session(output, log)

    async def test_model_configuration_expresses_max_without_logging_secrets(self):
        for kind in ('kimi', 'dsh'):
            agent = self.agent(kind)
            agent._upload_config_text = AsyncMock()
            agent.continue_until_timeout = False
            env = Mock(default_user=None, exec=AsyncMock(return_value=ExecResult(return_code=0)), upload_file=AsyncMock())
            env.type.return_value = EnvironmentType.DOCKER
            await agent.run('test', env, AgentContext())
            configs = [c.kwargs['content'] for c in agent._upload_config_text.await_args_list]
            self.assertTrue(configs)
            self.assertNotIn('offline-fixture', ''.join(configs))
            if kind == 'kimi':
                config = tomllib.loads(configs[0])
                self.assertEqual(config['models']['kimi-k3.1-pro']['support_efforts'], ['low', 'high', 'max'])
                self.assertEqual(agent._runtime_env()['KIMI_MODEL_NAME'], '')
                self.assertEqual(agent._runtime_env()['KIMI_MODEL_THINKING_EFFORT'], 'max')
            else:
                self.assertIn('reasoningEffort: max', configs[0])
                self.assertIn('maxTokens: 131072', configs[0])
                self.assertIn('max: max', configs[0])

    async def test_missing_network_guard_fails_before_native_setup(self):
        for kind in ('kimi', 'dsh', 'zcode'):
            agent = self.agent(kind)
            self.assertIs(type(agent).setup, NetworkGuard.setup)
            env = Mock(exec=AsyncMock(return_value=ExecResult(return_code=1)))
            agent.install = AsyncMock()
            with self.assertRaisesRegex(RuntimeError, 'Mandatory host network policy unavailable'):
                await agent.setup(env)
            agent.install.assert_not_awaited()
            self.assertFalse(agent._network_policy_ready)

    def test_usb_profiles_pass_real_network_and_harbor_preflight(self):
        args = SimpleNamespace(install_only=False, mode='full', budget_hours=8, verify='full',
                               jobs_dir=str(self.logs), job_name='preflight',
                               extra=['--agent-kwarg', 'continue_until_timeout=true'])
        for harness, llm in [('kimi-code-max', 'ark-kimi-k3.1-pro-max'),
                             ('zcode-max', 'ark-glm-5.4'),
                             ('dsh-max', 'ark-deepseek-v4.1-flash-max')]:
            with patch.object(usb, 'llm_env', return_value={'ARK_API_KEY': 'offline-fixture'}):
                argv, _, record, _ = usb.build_run(args, usb.load('targets', 'dsv41f'),
                    usb.load('harnesses', harness), usb.load('llms', llm), usb.load('sites', 'example'))
            options = read_args(argv)
            kwargs = {}
            for item in options.agent_kwarg:
                key, value = item.split('=', 1)
                try:
                    kwargs[key] = json.loads(value)
                except ValueError:
                    kwargs[key] = value
            cls = AgentFactory.get_agent_class_from_config(AgentConfig(name=options.agent))
            cls.preflight(kwargs=kwargs)
            self.assertEqual(record['agent_seconds'], 28800)
            self.assertIs(kwargs['continue_until_timeout'], True)
            if harness == 'kimi-code-max':
                self.assertIs(cls.parse_options(kwargs).continue_until_timeout, True)
                with self.assertRaises(ValueError):
                    cls.preflight(kwargs={**kwargs, 'unknown_option': True})


if __name__ == '__main__':
    unittest.main()
