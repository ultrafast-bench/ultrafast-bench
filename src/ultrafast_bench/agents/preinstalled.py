"""Harbor's Claude Code, Codex and Kimi Code agents with account-limit recovery (Harbor 0.27.0).

The native CLIs handle configuration, trajectories and model routing. Two need installation fixes:
- KimiCode: Harbor's `install()` always runs nvm + `npm install` and never checks for an existing install, so in a
  sandbox without package-registry access setup fails.  Here it uses the preinstalled `kimi` when present.
- Codex: `codex --version` prints "WARNING: failed to clean up stale arg0 temp dirs: Cross-device link" before
  "codex-cli X"; Harbor takes the first line as the version, so a pinned version never matches and setup tries to
  download.  Here the version is read from the `codex-cli` line.

    harbor run ... --agent ultrafast_bench.agents.preinstalled:Codex -m openai/<model>
    harbor run ... --agent ultrafast_bench.agents.preinstalled:KimiCode -m kimi-k3.1-pro \
      --agent-env KIMI_MODEL_BASE_URL=https://ark.cn-beijing.volces.com/api/plan/v3 --agent-env KIMI_MODEL_API_KEY=<key> \
      --allow-agent-host ark.cn-beijing.volces.com
"""
from __future__ import annotations

import asyncio
import json
import math
import shlex
from typing import override
from uuid import uuid4

from harbor.agents.installed.base import NonZeroAgentExitCodeError
from harbor.agents.installed.claude_code import ClaudeCode as _HarborClaudeCode
from harbor.agents.installed.codex import Codex as _HarborCodex
from harbor.agents.installed.kimi_code import KimiCode as _HarborKimiCode
from harbor.environments.base import BaseEnvironment

from .rate_limit import RetryOnRateLimit
from .network import NetworkGuard


class ClaudeCode(NetworkGuard, RetryOnRateLimit, _HarborClaudeCode):
    """Resume successful submissions through the task's active solve budget when configured."""

    quota_log = "claude-code.txt"
    session_files = ("sessions/projects", "*.jsonl")
    _submitted_session: str | None = None

    async def exec_as_agent(self, environment, command, env=None, cwd=None, timeout_sec=None):
        native = "--output-format=stream-json " in command and (
            f"--print 2>&1 | tee {self.environment_logs_dir / self.quota_log}" in command
        )
        solve = self._sol_budget_reminder and native
        session = self._submitted_session or self._quota_session_id
        if native and self._resume and session:
            # Harbor's --continue selects the most recent session in the working directory.
            # Imported sessions may live under another project directory. Resume the
            # explicit parent ID after quota pauses as well as early submissions.
            if "--continue --print " not in command:
                raise RuntimeError("Missing Claude Code resume flag during recovery")
            resume = f"--resume {shlex.quote(session)} --print "
            command = command.replace("--continue --print ", resume, 1)
        result = await super().exec_as_agent(environment, command, env=env, cwd=cwd, timeout_sec=timeout_sec)
        if solve:
            event = self._last_main_event(result.stdout or "")
            subtype = event.get("subtype", "")
            if event.get("type") == "error" or event.get("is_error") or str(subtype).startswith("error"):
                raise self._classify_exec_error(command, result)
            if (event.get("type") != "result" or subtype != "success" or event.get("is_error") is not False
                    or event.get("stop_reason") not in ("end_turn", "stop_sequence", None)):
                raise NonZeroAgentExitCodeError("Claude Code exited without a successful terminal submission")
            session = event.get("session_id")
            if not isinstance(session, str) or not session:
                raise RuntimeError("Missing Claude Code session ID at submission")
            if self._submitted_session and session != self._submitted_session:
                raise RuntimeError("Claude Code resumed a different session after submission")
            self._submitted_session = session
        return result

    @staticmethod
    def _last_main_event(output):
        # A single --print invocation can emit intermediate results and later run tools.
        for line in reversed(output.splitlines()):
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and not event.get("parent_tool_use_id"):
                return event
        return {}

    async def _run_with_retries(self, instruction, environment, context, budget):
        if not self._sol_budget_reminder or budget.when() is None:
            return await super()._run_with_retries(instruction, environment, context, budget)

        # Read only the public starter table, before the solver changes its working tree.
        reference = await self.exec_as_agent(environment, (
            "if test -r /task/starter/runtime/BLOCKS.md; then "
            "awk '/^## / {sol = /^## SOL:/} sol && /^\\|/ {print}' /task/starter/runtime/BLOCKS.md; fi"
        ))
        reminder = self._sol_budget_reminder.strip()
        if reference.stdout:
            reminder += "\n\nPublic starter and SOL reference table:\n" + reference.stdout.strip()
        loop = asyncio.get_running_loop()

        def remaining_seconds():
            seconds = math.ceil(budget.when() - loop.time())
            if seconds <= 0:
                raise TimeoutError
            return seconds

        def resume_prompt():
            return f"{remaining_seconds()} seconds remain in the active Harbor solve budget.\n{reminder}"

        instruction += f"\n\n{remaining_seconds()} seconds remain in the active Harbor solve budget. Submitting early within the budget will resume the same session to keep optimizing."
        log = self.environment_logs_dir / self.quota_log
        try:
            while True:
                await super()._run_with_retries(instruction, environment, context, budget, resume_prompt=resume_prompt)
                if not self._submitted_session:
                    raise RuntimeError("Claude Code returned without a resumable submission")
                # The next native invocation opens its stdout log with tee. Archive this completed turn first.
                archive = f"{log}.early-submit-{uuid4().hex}"
                await self.exec_as_agent(environment, f"cp -- {shlex.quote(str(log))} {shlex.quote(archive)}")
                self.logger.info("Continuing early submission in Claude Code session %s, %d active seconds left. Log: %s",
                                 self._submitted_session, remaining_seconds(), archive)
                self._resume, self._load = True, False
                instruction = resume_prompt()
        finally:
            self._submitted_session = None


class Codex(NetworkGuard, RetryOnRateLimit, _HarborCodex):
    quota_log = "codex.txt"
    session_files = ("sessions", "rollout-*.jsonl")

    async def exec_as_agent(self, environment, command, env=None, cwd=None, timeout_sec=None):
        if "codex exec " in command and command.endswith(
            f"2>&1 </dev/null | tee {self.environment_logs_dir / self.quota_log}"
        ):
            # Node 24's env-proxy bootstrap makes inherited pipe descriptors nonblocking.
            # The npm launcher execve()s native Codex with those descriptors; large JSONL
            # events then panic with EAGAIN. Restore blocking writes after Node bootstrap,
            # before loading the original launcher. Keep its argv, env and execve behavior.
            bootstrap = (
                "process.stdout._handle?.setBlocking(true); "
                "process.stderr._handle?.setBlocking(true); "
                "import(require('node:url').pathToFileURL(process.argv[1]).href);"
            )
            command = (
                "codex() { local codex_launcher; "
                'codex_launcher="$(readlink -f "$(type -P codex)")" || return; '
                'case "$codex_launcher" in *.js) '
                f"exec node -e {shlex.quote(bootstrap)} \"$codex_launcher\" \"$@\" ;; "
                '*) exec "$codex_launcher" "$@" ;; esac; }; ' + command
            )
        return await super().exec_as_agent(environment, command, env=env, cwd=cwd, timeout_sec=timeout_sec)

    @override
    def parse_version(self, stdout: str) -> str:
        for line in stdout.splitlines():
            line = line.strip()
            if line.startswith("codex-cli"):
                return line.removeprefix("codex-cli").strip()
        return super().parse_version(stdout)


class KimiCode(NetworkGuard, RetryOnRateLimit, _HarborKimiCode):
    quota_log = "kimi-code.txt"
    session_files = (".kimi-code/sessions", "wire.jsonl")

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        if await self.is_requested_version_installed(environment):
            return
        await super().install(environment)
