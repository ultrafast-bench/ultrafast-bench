"""Source restrictions must not become blanket tool bans during Harbor startup."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import yaml

from harbor.trial.trial import NetworkMode, Trial
from ultrafast_bench.agents.preinstalled import Codex, ClaudeCode
from ultrafast_bench.agents.ark_clis import DeepSeekHarness, ZCode


class NativeToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.logs = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"LITELLM_LOCAL_MODEL_COST_MAP": "True",
                                                  "OPENAI_API_KEY": "fixture", "ANTHROPIC_API_KEY": "fixture"}))

    def agent(self, cls, **kwargs):
        return cls(logs_dir=self.logs, model_name="test", logger=Mock(), **kwargs)

    async def configure_web_tools(self, agent):
        trial = SimpleNamespace(agent=agent, user_agent=None, agent_environment=Mock())
        await Trial._configure_web_tools(trial, SimpleNamespace(network_mode=NetworkMode.NO_NETWORK))

    async def test_verified_proxy_preserves_tools_in_actual_harbor_policy_hook(self):
        for cls in [Codex, ClaudeCode]:
            with self.subTest(agent=cls.__name__):
                agent = self.agent(cls)
                agent._network_policy_ready = True
                await self.configure_web_tools(agent)
                self.assertFalse(agent.options.disable_web_search)
                if cls is Codex:
                    self.assertNotEqual(agent.options.web_search, "disabled")
                else:
                    self.assertNotIn("WebSearch", agent.options.disallowed_tools or "")

    async def test_proxy_exception_does_not_override_explicit_user_tool_settings(self):
        agent = self.agent(Codex, disable_web_search=True)
        agent._network_policy_ready = True
        await self.configure_web_tools(agent)
        self.assertTrue(agent.options.disable_web_search)
        self.assertEqual(agent.options.web_search, "disabled")

    async def test_unverified_environment_keeps_harbor_restriction(self):
        agent = self.agent(Codex)
        agent._refresh_web_tool_config = AsyncMock()
        await self.configure_web_tools(agent)
        self.assertTrue(agent.options.disable_web_search)

    async def test_dsh_profile_keeps_native_research_plugins(self):
        agent = self.agent(DeepSeekHarness)
        agent._require_key = AsyncMock()
        agent.exec_as_agent = AsyncMock()
        agent._upload_config_text = AsyncMock()
        await agent._prepare_dsh_profile(Mock())
        entries = yaml.safe_load(agent._upload_config_text.await_args.kwargs["content"])
        disabled = {entry["id"] for entry in entries if entry.get("disabled")}
        self.assertFalse(disabled & {"web-search-deepseek", "web-deepseek-api", "web-fetch-http", "tool-web"})

    async def test_zcode_keeps_research_tools_on_initial_and_resumed_turns(self):
        for session in [None, "existing-session"]:
            agent = self.agent(ZCode)
            agent._quota_session_id = session
            agent._require_key = AsyncMock()
            agent.exec_as_agent = AsyncMock()
            agent._upload_config_text = AsyncMock()
            await agent._run_native("read public documentation", Mock(), Mock())
            commands = "\n".join(call.kwargs["command"] for call in agent.exec_as_agent.await_args_list)
            self.assertNotIn("--disallowed-tools", commands)
            self.assertNotIn('"mcp": False', commands)
            self.assertNotIn('"plugins": {"enabled": False}', commands)
            self.assertNotIn('read public documentation', commands)
            self.assertEqual(agent._upload_config_text.await_args.kwargs['content'], 'read public documentation')


if __name__ == "__main__":
    unittest.main()
