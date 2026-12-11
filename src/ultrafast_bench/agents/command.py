"""Harbor adapter for TOML command harnesses; installation happens before the trial."""
import json
from pathlib import Path
import re
import shlex
from uuid import uuid4

from harbor.agents.installed.base import with_prompt_template

from ultrafast_bench.runners.command_harness import specification
from ultrafast_bench.cli import load
from .template import PreinstalledCli
from . import rate_limit  # Install Harbor's active-budget hook.


class Command(PreinstalledCli):
    manages_active_budget = True
    _phase_budget_sec = None

    def __init__(self, *args, profile, budget_seconds=600, max_wait_seconds=0, **kwargs):
        self.profile = load("harnesses", profile)
        self.spec = specification(self.profile)
        self.budget_seconds = float(budget_seconds)
        self.max_wait_seconds = float(max_wait_seconds)
        kwargs.setdefault("version", self.profile["version"])
        super().__init__(*args, **kwargs)

    @staticmethod
    def name():
        return "ultraspeed-command"

    def get_version_command(self):
        return self.profile["check"]

    def parse_version(self, stdout):
        if self._version and re.search(r"(?<![\w.])v?" + re.escape(self._version) + r"(?![\w.])", stdout):
            return self._version
        return super().parse_version(stdout)

    def _classify_exec_error(self, command, result):
        if result.return_code == 124:
            from harbor.trial.errors import AgentTimeoutError
            return AgentTimeoutError("Command harness exhausted its active execution budget")
        return super()._classify_exec_error(command, result)

    async def install(self, environment):
        if not await self.is_requested_version_installed(environment):
            raise RuntimeError("Command harness version check failed; prepare its image or directory before running")

    @with_prompt_template
    async def run(self, instruction, environment, context):
        prefix = f"/tmp/usb-command-{uuid4().hex}"
        spec = {**self.spec, "required_env": sorted(set(self.spec["required_env"]) | ({self.key_env} if self.key_env else set()))}
        for suffix, content in [(".prompt", instruction), (".json", json.dumps(spec)),
                                (".py", Path(__file__).parents[1].joinpath("runners", "command_runtime.py").read_text())]:
            await self._upload_config_text(environment, content=content, remote_path=prefix + suffix,
                                           filename="command" + suffix)
        budget = self._phase_budget_sec or self.budget_seconds
        command = shlex.join(["python3", prefix + ".py", "--spec", prefix + ".json", "--prompt", prefix + ".prompt",
                              "--workdir", "/workspace", "--logs", str(self.environment_logs_dir),
                              "--budget", str(budget), "--max-wait", str(self.max_wait_seconds)])
        setup = ('f="${USB_TASK_ENV_SH:-/task/starter/runtime/env.sh}"; '
                 'if [ -f "$f" ]; then source "$f"; fi; '
                 'test -e /workspace || ln -s /task /workspace; ')
        cleanup = "rm -f -- " + shlex.join([prefix + suffix for suffix in (".py", ".json", ".prompt")])
        await self.exec_as_agent(environment, "bash -c " + shlex.quote(f"trap {shlex.quote(cleanup)} EXIT; {setup}{command}"),
                                 env={"UFB_MODEL": self.model(), "UFB_MODEL_URL": self.base_url})
