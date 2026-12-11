import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock

from harbor.trial.errors import AgentTimeoutError
from ultrafast_bench.agents.command import Command


class CommandAdapter(unittest.IsolatedAsyncioTestCase):
    async def test_native_prompt_never_enters_process_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            agent = Command(profile="codex-command", logs_dir=Path(directory), model_name="openai/gpt-6.2-sol",
                            endpoint_url="https://api.example/v1", key_env="OPENAI_API_KEY")
            uploaded = []
            agent._upload_config_text = AsyncMock(side_effect=lambda *a, **kw: uploaded.append(kw))
            agent.exec_as_agent = AsyncMock()
            agent._phase_budget_sec = 90
            await agent.run("private prompt with `shell syntax`", Mock(), Mock())
            call = agent.exec_as_agent.call_args
            self.assertNotIn("private prompt", str(call))
            self.assertIn("--budget 90", call.args[1])
            self.assertEqual(call.kwargs["env"]["UFB_MODEL"], "gpt-6.2-sol")
            spec = json.loads(next(item["content"] for item in uploaded if item["filename"].endswith(".json")))
            self.assertEqual(spec["required_env"], ["OPENAI_API_KEY"])
            self.assertEqual(agent.parse_version("WARNING: warning\ncodex-cli 0.172.0"), "0.172.0")
            self.assertIsInstance(agent._classify_exec_error("command", SimpleNamespace(return_code=124)), AgentTimeoutError)


if __name__ == "__main__":
    unittest.main()
