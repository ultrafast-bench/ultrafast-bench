"""Template for plugging a new harness into the task (Harbor 0.27 installed agent, run inside the task container).

Harbor runs `install()` inside the agent container, whose only egress is the host policy proxy, so a
harness cannot be downloaded at setup. It must already be there: one of the reference harnesses preinstalled in the
image (docker/Dockerfile), or a directory mounted read-only at /opt/harness (USB_HOST_HARNESS;
tools/harbor_agents/pack_node_harness.sh packs an npm CLI into one).  /opt/harness/bin comes first on PATH.
See docs/profiles.md.

To add a harness: subclass PreinstalledCli, set BINARY / DEFAULT_MODEL / KEY_ENV, give it a name(), write run().  Then

    USB_HOST_HARNESS=<dir> bash scripts/run/harbor_run.sh --jobs-dir <dir> --job-name install_mycli \
      --agent ultrafast_bench.agents.template:ExampleCli -m <provider>/<model> --agent-kwarg version=<pinned> --install-only

must pass (setup without a download, Harbor records the pinned version) before a real run.
"""
from __future__ import annotations

import shlex
from typing import override
from uuid import uuid4

from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.models.agent.context import AgentContext
from .network import NetworkGuard


class PreinstalledCli(NetworkGuard, BaseInstalledAgent):
    """A harness CLI already on PATH in the container (image or /opt/harness mount).  `install()` never downloads."""

    capabilities = AgentCapabilities()
    BINARY = ""             # executable on PATH inside the container
    DEFAULT_MODEL = ""      # used when -m is not given
    DEFAULT_BASE_URL = ""   # used when no base_url kwarg is given ("" = the CLI's own default)
    KEY_ENV = ""            # default API key variable the CLI reads ("" = no check)
    LOG_NAME = "agent.log"  # written under /logs/agent, which Harbor keeps with the trial

    def __init__(self, *args, endpoint_url: str | None = None, key_env: str | None = None, **kwargs):
        # The endpoint comes from the llm profile: tools/usb.py passes --agent-kwarg endpoint_url=... key_env=... and
        # --agent-env <key_env>='${<key_env>}' for harness profiles with endpoint = "kwargs".
        super().__init__(*args, **kwargs)
        self.base_url = endpoint_url or self.DEFAULT_BASE_URL
        self.key_env = key_env or self.KEY_ENV

    def model(self) -> str:
        """Model name without Harbor's provider prefix (anthropic/..., openai/...)."""
        name = self.model_name or self.DEFAULT_MODEL
        return name.split("/", 1)[-1]

    @override
    def get_version_command(self) -> str | None:
        return f"{self.BINARY} --version"

    @override
    def parse_version(self, stdout: str) -> str:
        # Last token of the first non-empty line ("mycli 1.2.3" or "v1.2.3").  Override when the CLI prints warnings
        # first (see preinstalled.py:Codex).
        line = next((l.strip() for l in stdout.splitlines() if l.strip()), "")
        return line.split()[-1].lstrip("v") if line else ""

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        if await self.is_requested_version_installed(environment):
            return
        raise RuntimeError(f"{self.BINARY} is not on PATH at the requested version; the agent container cannot "
                           "download harnesses (mount one at /opt/harness with USB_HOST_HARNESS, docs/profiles.md)")

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        pass

    async def require_key(self, environment: BaseEnvironment) -> None:
        if not self.key_env:
            return
        r = await environment.exec(command=f'test -n "${self.key_env}"')
        if r.return_code != 0:
            raise RuntimeError(f"{self.key_env} is not set (pass --agent-env {self.key_env}=...)")

    async def run_cli(self, environment: BaseEnvironment, instruction: str, cli_args: str) -> ExecResult:
        """Run `BINARY <cli_args>` with the task text on stdin, in the task's runtime environment, logged.

        The task text goes through a file, not argv: a cleanup such as `pkill -f dev/ab.py` inside the task would
        otherwise match the harness's own command line.
        """
        prompt_path = f"/tmp/task-{uuid4().hex}.txt"
        await self._upload_config_text(environment, content=instruction, remote_path=prompt_path,
                                       filename="task.txt")
        command = (
            f"trap 'rm -f -- {shlex.quote(prompt_path)}' EXIT; "
            # The task's environment script (target profile task_env_sh -> USB_TASK_ENV_SH), if it has one.
            'f="${USB_TASK_ENV_SH:-/task/starter/runtime/env.sh}"; if [ -f "$f" ]; then source "$f"; fi; '
            f"{self.BINARY} {cli_args} < {shlex.quote(prompt_path)} "
            f"2>&1 | stdbuf -oL tee /logs/agent/{self.LOG_NAME}"
        )
        return await self.exec_as_agent(environment, command="bash -o pipefail -c " + shlex.quote(command))


class ExampleCli(PreinstalledCli):
    """Example only: a CLI `mycli` that reads the task on stdin and talks to an OpenAI-compatible endpoint
    (base URL and key variable from the llm profile; the CLI reads the key from that variable).

    Copy this class into your own module, change the constants and the flags, and keep the rules of docs/profiles.md
    (research uses the mandatory proxy; no host-side helper processes).
    """

    BINARY = "mycli"
    DEFAULT_MODEL = "my-model"
    KEY_ENV = "MYCLI_API_KEY"
    LOG_NAME = "mycli.log"

    @staticmethod
    @override
    def name() -> str:
        return "ultraspeed-example-cli"

    @override
    @with_prompt_template
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        await self.require_key(environment)
        endpoint = f"--base-url {shlex.quote(self.base_url)} " if self.base_url else ""
        key = f"--api-key-env {shlex.quote(self.key_env)} " if self.key_env else ""
        await self.run_cli(environment, instruction,
                           f"--model {shlex.quote(self.model())} {endpoint}{key}--headless --workdir /task")
