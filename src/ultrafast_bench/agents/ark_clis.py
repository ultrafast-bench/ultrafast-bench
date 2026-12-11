"""Harbor installed agents for the vendor CLIs Harbor does not ship: DeepSeek Harness (dsh) and ZCode (GLM).

Both are preinstalled in the task base image (docker/Dockerfile); `install` only checks they are there, so a
trial downloads nothing.  Models are served by Volcano Ark Agent Plan; the configuration mirrors the smoke-tested
native runner, with the Ark endpoint called directly instead
of through the host broker.

    harbor run ... --agent ultrafast_bench.agents.ark_clis:DeepSeekHarness --model deepseek-v4.1-flash \
      --agent-env ARK_API_KEY=<per-trial key> --allow-agent-host ark.cn-beijing.volces.com
    harbor run ... --agent ultrafast_bench.agents.ark_clis:ZCode --model glm-5.4 ...

Endpoint: Ark by default; any other OpenAI-compatible (dsh) or Anthropic-compatible (ZCode) endpoint with
--agent-kwarg endpoint_url=<url> --agent-kwarg key_env=<VAR> --agent-env <VAR>='${<VAR>}' (tools/usb.py does this from
an llm profile; harness profiles say endpoint = "kwargs").
(Kimi Code uses Harbor's built-in `kimi-code` agent: KIMI_MODEL_BASE_URL=<ARK_OPENAI_BASE>, KIMI_MODEL_API_KEY.)
The key travels only in the exec environment and in a 0600 config file the CLI reads; it never appears in a command.
Research tools keep their native settings; the mandatory host proxy checks observable sources.
"""
from __future__ import annotations

import shlex
from typing import override
from uuid import uuid4

from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.environment_type import EnvironmentType

from .rate_limit import RetryOnRateLimit
from .network import NetworkGuard

ARK_HOST = "ark.cn-beijing.volces.com"
ARK_OPENAI_BASE = f"https://{ARK_HOST}/api/plan/v3"      # + /chat/completions, /responses
ARK_ANTHROPIC_BASE = f"https://{ARK_HOST}/api/plan"      # + /v1/messages
KEY_ENV = "ARK_API_KEY"


class _ArkCli(NetworkGuard, RetryOnRateLimit, BaseInstalledAgent):
    """Common part: preinstalled binary, Ark key from the exec environment, output teed to /logs/agent."""

    capabilities = AgentCapabilities()
    BINARY = ""
    DEFAULT_MODEL = ""
    DEFAULT_BASE_URL = ""

    def __init__(self, *args, endpoint_url: str | None = None, key_env: str | None = None, **kwargs):
        # Harbor passes every --agent-kwarg to the constructor; these two select the endpoint and the key variable.
        # (Not `base_url`: Harbor reserves that name for agents with the base_url capability.)
        super().__init__(*args, **kwargs)
        self._base_url = endpoint_url or self.DEFAULT_BASE_URL
        self._key_env = key_env or KEY_ENV

    def _model(self) -> str:
        name = self.model_name or self.DEFAULT_MODEL
        return name.split("/", 1)[-1]

    @override
    def get_version_command(self) -> str | None:
        return f"{self.BINARY} --version"

    @override
    def parse_version(self, stdout: str) -> str:
        line = next((l.strip() for l in stdout.splitlines() if l.strip()), "")
        return line.split()[-1].lstrip("v") if line else ""

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        if await self.is_requested_version_installed(environment):
            return
        raise RuntimeError(f"{self.BINARY} is not preinstalled at the requested version in this image "
                           "(docker/Dockerfile); the agent sandbox does not download harnesses")

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        pass

    async def _require_key(self, environment: BaseEnvironment) -> None:
        r = await environment.exec(command=f'test -n "${self._key_env}"')
        if r.return_code != 0:
            raise RuntimeError(f"{self._key_env} is not set (pass --agent-env {self._key_env}=...)")


class DeepSeekHarness(_ArkCli):
    """DeepSeek Harness (`dsh`, npm @deepseek-ai/dsh) headless profile against Ark's OpenAI-compatible API."""

    capabilities = AgentCapabilities(reasoning_effort=True)
    BINARY = "dsh"
    quota_log = "dsh.jsonl"
    DEFAULT_MODEL = "deepseek-v4.1-flash"
    DEFAULT_BASE_URL = ARK_OPENAI_BASE

    def __init__(self, *args, context_window: int | str = 1024000, max_tokens: int | str = 65536,
                 thinking_format: str = "deepseek", input_types: str = "text,image",
                 reasoning_effort: str | None = None, **kwargs):
        # Model description for dsh's provider entry; per model through the llm profile's [harness.dsh.kwargs].
        super().__init__(*args, **kwargs)
        self._context_window = int(context_window)
        self._max_tokens = int(max_tokens)
        self._thinking_format = thinking_format
        self._input_types = [t.strip() for t in str(input_types).split(",") if t.strip()]
        if reasoning_effort not in (None, "low", "high", "max"):
            raise ValueError("DeepSeek V4.1 effort must be low, high or max")
        self._reasoning_effort = reasoning_effort

    @staticmethod
    @override
    def name() -> str:
        return "ultraspeed-dsh"

    async def _prepare_dsh_profile(self, environment: BaseEnvironment) -> None:
        await self._require_key(environment)
        model = self._model()
        efforts = ""
        selected = ""
        if self._reasoning_effort:
            efforts = "\n            reasoningEfforts:\n              low: low\n              high: high\n              max: max"
            selected = f"\n    reasoningEffort: {self._reasoning_effort}"
        patch = f"""
- id: llm-pi-ai
  config:
    providers:
      ark:
        displayName: Ark Agent Plan
        apiKeyEnv: {self._key_env}
        api: openai-completions
        baseURL: {self._base_url}
        compat:
          thinkingFormat: {self._thinking_format}
        models:
          - id: {model}
            name: {model}
            contextWindow: {self._context_window}
            maxTokens: {self._max_tokens}
            input: [{", ".join(self._input_types)}]{efforts}
- id: agent-default-model
  config:
    provider: ark
    model: {model}{selected}
- id: session-log-deepseek
  disabled: true
- id: session-telemetry-otel
  disabled: true
"""
        await self.exec_as_agent(environment, command='mkdir -p "$HOME/.dsh/profiles/headless"')
        await self._upload_config_text(environment, content=patch, remote_path="/root/.dsh/cordis.patch.yml",
                                       filename="cordis.patch.yml")
    async def _run_dsh_turn(
        self,
        instruction: str,
        environment: BaseEnvironment,
        *,
        native_session_id: str | None = None,
        append_log: bool = False,
        process_timeout_sec: int | None = None,
    ) -> None:
        # Keep task text out of argv. A benchmark cleanup such as pkill -f
        # dev/ab.py would otherwise match the harness's own task argument.
        prompt_path = f"/tmp/dsh-task-{uuid4().hex}.txt"
        await self._upload_config_text(
            environment, content=instruction, remote_path=prompt_path, filename="task.txt",
        )
        # The CUDA driver names worker threads through /proc/self/task/<tid>/comm.
        gpu_dirs = ""
        if environment.type() == EnvironmentType.DOCKER:
            gpu_dirs = "--add-dir /dev --add-dir /dev/shm --add-dir /proc "
        session = f"--session-id {shlex.quote(native_session_id)} " if native_session_id else ""
        limit = f"timeout --signal=INT --kill-after=5s {int(process_timeout_sec)}s " if process_timeout_sec else ""
        tee_flag = "-a " if append_log else ""
        command = (
            f"trap 'rm -f -- {shlex.quote(prompt_path)}' EXIT; "
            # The task's environment script (target profile task_env_sh -> USB_TASK_ENV_SH), if it has one.
            'f="${USB_TASK_ENV_SH:-/task/starter/runtime/env.sh}"; if [ -f "$f" ]; then source "$f"; fi; '
            'export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$XDG_CACHE_HOME/cuda}" && mkdir -p "$CUDA_CACHE_PATH" && '
            f'DSH_HOME="$HOME/.dsh" {limit}dsh --profile headless --permission-mode workspace-write '
            f"{session}{gpu_dirs}--add-dir /logs/artifacts --json - < {shlex.quote(prompt_path)} "
            f"2>&1 | stdbuf -oL tee {tee_flag}{self.environment_logs_dir / self.quota_log}"
        )
        await self.exec_as_agent(environment, command="bash -o pipefail -c " + shlex.quote(command))

    @override
    @with_prompt_template
    async def _run_native(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        await self._prepare_dsh_profile(environment)
        await self._run_dsh_turn(instruction, environment, native_session_id=self._quota_session_id)


class ZCode(_ArkCli):
    """ZCode 4.0.0 headless CLI (`zcode` wrapper around resources/glm/zcode.cjs) against Ark's Anthropic API."""

    BINARY = "zcode"
    quota_log = "zcode.jsonl"
    DEFAULT_MODEL = "glm-5.4"
    DEFAULT_BASE_URL = ARK_ANTHROPIC_BASE

    capabilities = AgentCapabilities(reasoning_effort=True)

    def __init__(self, *args, reasoning_effort: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        if reasoning_effort not in (None, "low", "high", "max"):
            raise ValueError("GLM-5.4 effort must be low, high or max")
        if reasoning_effort and self._model() != "glm-5.4":
            raise ValueError("Explicit ZCode effort is configured for GLM-5.4 only")
        self._reasoning_effort = reasoning_effort

    @staticmethod
    @override
    def name() -> str:
        return "ultraspeed-zcode"

    @override
    @with_prompt_template
    async def _run_native(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        await self._require_key(environment)
        model = self._model()
        # Written inside the container from the exec environment, so the key is never part of a logged command.
        write_config = f"""python3 - <<'PY'
import json, os
from pathlib import Path
home = Path(os.environ["HOME"])
model = {model!r}
effort = {self._reasoning_effort!r}
selection = {{"providerId": "ark", "modelId": model}}
rules = []
if effort:
    # The pinned ZCode catalog predates GLM-5.4. Explicit maps avoid silently
    # falling back to provider-default reasoning and a 4096-token output limit.
    selection["options"] = {{"reasoningLevel": effort}}
    rules = [{{"providerId": "ark", "modelId": model, "config": {{
        "properties": {{"contextWindow": 1024000,
                       "inputFormat": {{"supportsImage": True}}}},
        "optionSpecs": {{
            "reasoningLevel": {{"values": ["low", "high", "max"],
                "map": '{{"thinking":{{"type":"enabled"}},"output_config":{{"effort":reasoningLevel}}}}'}},
            "maxOutputTokens": {{"max": 128000, "map": '{{"max_tokens":maxOutputTokens}}'}}
        }}
    }}}}]
cfg = home / ".zcode/v2/provider_config.json"
cfg.parent.mkdir(parents=True, exist_ok=True)
cfg.write_text(json.dumps({{"schemaVersion": 1, "config": {{
    "providerConfigRules": {{"providerRules": [{{"providerId": "ark", "providerName": "Ark Agent Plan", "config": {{
        "group": "standard-personal",
        "access": {{"type": "api-key", "apiKey": os.environ[{self._key_env!r}]}},
        "api": {{"type": "anthropic-messages", "baseUrl": {self._base_url!r}}},
        "personalModelIds": [model]}}}}]}},
    "modelConfigRules": {{"providerModelRules": rules, "manualProviderModelRules": []}},
    "defaultModelSelection": selection}}}}, indent=2))
cfg.chmod(0o600)
cli = home / ".zcode/cli/config.json"
cli.parent.mkdir(parents=True, exist_ok=True)
cli.write_text(json.dumps({{"features": {{"memory": False}}, "memory": {{"use": False}}}}, indent=2))
PY"""
        await self.exec_as_agent(environment, command=write_config)
        session = f"--resume {shlex.quote(self._quota_session_id)} " if self._quota_session_id else ""
        prompt_path = f"/tmp/zcode-task-{uuid4().hex}.txt"
        await self._upload_config_text(environment, content=instruction, remote_path=prompt_path, filename="task.txt")
        # ZCode only exposes --prompt. Populate its in-process argv from a file so
        # benchmark cleanup (pkill -f dev/ab.py) cannot match the task text.
        bootstrap = (
            'const fs=require("node:fs");'
            'const prompt=fs.readFileSync(process.argv.pop(),"utf8");'
            'process.execArgv=[];'
            'process.argv=[process.execPath,"/opt/zcode/resources/glm/zcode.cjs",'
            '...process.argv.slice(1),"--prompt",prompt];require(process.argv[1]);'
        )
        command = (
            f"trap 'rm -f -- {shlex.quote(prompt_path)}' EXIT; "
            'ZCODE_DATA_BASE_DIR="$HOME" ZCODE_PERSONAL_PROVIDER_CONFIG_FILE="$HOME/.zcode/v2/provider_config.json" '
            'ZCODE_NO_PROXY=127.0.0.1,localhost '
            f'/opt/node/bin/node -e {shlex.quote(bootstrap)} -- {session}--mode yolo --output-format stream-json '
            f'{shlex.quote(prompt_path)} 2>&1 | stdbuf -oL tee {self.environment_logs_dir / self.quota_log}'
        )
        await self.exec_as_agent(
            environment,
            command='bash -o pipefail -c ' + shlex.quote(command),
            # Avoid spending minutes in native 429 retries before key rotation.
            env={"ZCODE_MODEL_RETRY_MAX_RETRIES": "1"} if self._quota_keys else None,
        )
