import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

from harbor.agents.installed.base import NonZeroAgentExitCodeError
from harbor.environments.base import ExecResult
from harbor.models.agent.context import AgentContext

from ultrafast_bench.agents.long_run import Codex, submitted_session
from .test_rate_limit import RateLimitTests


def success(session="original"):
    return '\n'.join(json.dumps(event) for event in [
        {"type": "thread.started", "thread_id": session},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "x" * 270000}},
        {"type": "turn.completed"}])


class CodexContinuationTests(unittest.IsolatedAsyncioTestCase):
    virtual_clock = RateLimitTests.virtual_clock

    def test_submission_requires_completed_turn_and_thread(self):
        self.assertEqual(submitted_session(success(), "codex.txt"), "original")
        for output in ['{"type":"turn.completed"}', success() + '\n{"type":"turn.failed"}']:
            with self.assertRaises(NonZeroAgentExitCodeError):
                submitted_session(output, "codex.txt")

    async def test_resume_after_quota_keeps_thread_effort_and_budget(self):
        advance = self.virtual_clock()
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "fixture", "LITELLM_LOCAL_MODEL_COST_MAP": "True"}))
        agent = Codex(logs_dir=directory, model_name="openai/gpt-6.2-astra", reasoning_effort="high",
                      continue_until_timeout=True, logger=Mock())
        agent._phase_budget_sec = 0.08
        commands = []

        async def execute(command, **kwargs):
            if 'tee /logs/agent/codex.txt' not in command:
                return ExecResult(return_code=0, stdout="saved-session-file")
            commands.append(command)
            if len(commands) == 2:
                return ExecResult(return_code=1, stdout=json.dumps(
                    {"type": "turn.failed", "error": {"message": "HTTP 429 rate limit"}}))
            if len(commands) >= 4:
                await asyncio.Event().wait()
            return ExecResult(return_code=0, stdout=success())

        environment = Mock(default_user=None, exec=AsyncMock(side_effect=execute))

        async def native(instruction, environment, context):
            resume = 'resume --last ' if agent._resume else ''
            await agent.exec_as_agent(environment, f'codex exec {resume}--json -- prompt '
                                      '2>&1 </dev/null | tee /logs/agent/codex.txt')

        agent._run_native = native
        context = AgentContext()
        with patch('ultrafast_bench.agents.rate_limit.sleep', side_effect=advance) as sleep:
            with self.assertRaises(TimeoutError):
                await agent.run('continue from seed', environment, context)
        sleep.assert_awaited_once_with(600)
        self.assertEqual(len(commands), 4)
        for command in commands[1:]:
            self.assertIn('codex exec resume original ', command)
        self.assertEqual(context.metadata['completed_turns'], 2)
        self.assertEqual(context.metadata['reasoning_effort'], 'high')


if __name__ == '__main__':
    unittest.main()
