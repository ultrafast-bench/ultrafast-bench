"""Recover native quota pauses and malformed dsh tool calls within one solve budget."""
from __future__ import annotations

import asyncio
import json
import re
import shlex
from asyncio import sleep
from contextlib import asynccontextmanager, nullcontext, suppress
from functools import wraps
from pathlib import Path
from uuid import uuid4

from harbor.agents.installed.base import ApiRateLimitError, NonZeroAgentExitCodeError
from harbor.trial.errors import AgentTimeoutError
from harbor.trial.trial import Trial


RETRY_SECONDS = 600
MALFORMED_RETRIES = 3
CONTINUE_TASK = "Continue the original task from this session and its current workspace."
HANDOFF_PROMPT = "The solve budget is in its last ten minutes. Read /task/HANDOFF.md and preserve the final A/B candidate now."


@asynccontextmanager
async def _handoff_notice(environment, deadline, seconds, due):
    async def warn():
        while True:
            end = deadline()
            delay = end - asyncio.get_running_loop().time() - seconds if end is not None else 1
            if delay <= 0:
                break
            await asyncio.sleep(delay)
        due()
        result = await environment.exec(command="USB_HANDOFF_DIR=/logs/artifacts/handoff python3 -I "
                                               "/opt/ultraspeed/handoff.py deadline /task", timeout_sec=30)
        if result.return_code:
            raise RuntimeError(f"handoff notice failed with exit {result.return_code}")

    timer = asyncio.create_task(warn()) if seconds else None
    try:
        yield
    finally:
        if timer is not None:
            timer.cancel()
            try:
                with suppress(asyncio.CancelledError):
                    await timer
            except Exception as exc:
                # A notice failure must not replace the solve result or prevent artifact collection.
                import logging
                logging.getLogger(__name__).warning("Could not deliver solve deadline notice: %s", exc)
_HTTP = re.compile(
    r"(?:^\s*|\b(?:HTTP(?:/[\d.]+)?|(?:API )?error(?: code)?|(?:response[_ ]?)?status(?:[_ ]?code)?)"
    r"(?:\s*[:=]\s*|\s+))([45]\d\d)\b", re.I,
)
_LIMIT = re.compile(
    r"rate[ _.-]?limit|too[ _]?many[ _]?requests|AccountQuotaExceeded|usage_limit_reached|"
    r"you(?:'ve| have) hit your usage limit", re.I,
)
_CLI_ERROR = re.compile(r"^(?:error:|API error:|HTTP[ /]|429\b|(?:Api)?RateLimitError\b|dsh:|zcode:)", re.I)


def _error_details(error):
    if isinstance(error, dict):
        attribution = error.get("attribution")
        attribution = attribution if isinstance(attribution, dict) else {}
        if attribution.get("source") not in (None, "provider"):
            return "", ""
        statuses = (error.get("status_code"), error.get("statusCode"), error.get("http_status_code"),
                    error.get("status"), error.get("code"), attribution.get("statusCode"))
        status = next((str(value) for value in statuses if re.fullmatch(r"[45]\d\d", str(value))), None)
        message = " ".join(str(error.get(k) or "") for k in ("message", "code", "type", "reason")).strip()
    else:
        status, message = None, str(error or "")
    match = _HTTP.search(message)
    status = str(status or (match[1] if match else ""))
    return status, message


def _is_quota(error) -> bool:
    if isinstance(error, list):
        return any(_is_quota(item) for item in error)
    status, message = _error_details(error)
    if re.search(r"insufficient_quota|insufficient.balance|unpaid invoice|billing_hard_limit", message, re.I):
        return False
    if status == "409":
        return bool(_LIMIT.search(message) or re.search(r"quota|account.{0,30}limit|额度|配额|限额|账号.{0,20}上限",
                                                       message, re.I))
    if status:
        return status == "429"
    return bool(_LIMIT.search(message))


def _is_account_unavailable(error) -> bool:
    if isinstance(error, list):
        return any(_is_account_unavailable(item) for item in error)
    if _is_quota(error):
        return True
    status, message = _error_details(error)
    if status in {"401", "402", "403", "404", "408"} or (status and 500 <= int(status) <= 599):
        return True
    return bool(re.search(
        r"invalid[ _.-]?(?:api[ _.-]?)?key|authentication[ _.-]?(?:error|failed)|unauthorized|"
        r"permission[ _.-]?denied|insufficient[ _.-]?(?:quota|balance)|unpaid invoice|billing_hard_limit|"
        r"connection[ _.-]?(?:error|failed|reset)|connect[ _.-]?error|timeout|timed[ _.-]?out|"
        r"ECONNRESET|ECONNREFUSED|ETIMEDOUT|service[ _.-]?unavailable", message, re.I,
    ))


class _QuotaStop(ApiRateLimitError):
    def __init__(self, session_id=None):
        super().__init__("Model account rate limit")
        self.session_id = session_id if isinstance(session_id, str) and session_id else None


class _MalformedToolCall(NonZeroAgentExitCodeError):
    def __init__(self, session_id):
        super().__init__('Native dsh returned malformed tool-call arguments')
        self.session_id = session_id
        self.had_tool_progress = False


def terminal_malformed_tool_call(output):
    """Only dsh's terminal parser error authorizes retry; tool output does not."""
    failure = None
    for line in reversed(output.splitlines()):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get('type') == 'session' or (event.get('type') == 'status' and event.get('phase') == 'turn_start'):
            return failure
        if failure:
            if event.get('type') == 'tool_result' and event.get('status') == 'completed':
                failure.had_tool_progress = True
                return failure
            if event.get('type') == 'final':
                return failure
            continue
        if event.get('type') != 'final':
            continue
        reason = event.get('reason') or {}
        if not isinstance(reason, dict):
            return None
        error = reason.get('error') or {}
        if not isinstance(error, dict):
            return None
        session = event.get('sessionId')
        message = error.get('message', '')
        if (reason.get('kind') == 'error' and error.get('code') == 'MALFORMED_RESPONSE'
                and isinstance(message, str) and message.startswith('Tool call ')
                and '\n\nReceived arguments:\n' in message and isinstance(session, str) and session):
            failure = _MalformedToolCall(session)
            continue
        return None
    return failure


def terminal_quota(log_name, output, *, failed, classify=_is_quota):
    """Read the terminal outcome; a generic Kimi failure may need its last retry cause."""
    end = len(output)
    plain_error = None
    kimi_generic_failure = False
    while end:
        start = output.rfind("\n", 0, end) + 1
        line = output[start:end].strip()
        end = max(0, start - 1)
        if log_name == "kimi-code.txt" and line.startswith("error: failed to run prompt:"):
            message = line.removeprefix("error: failed to run prompt:").strip()
            if classify(message):
                return _QuotaStop()
            # Kimi 2.7.3 sometimes drops the final provider detail after exhausting
            # native retries. Use only the immediately preceding structured cause,
            # and only after this explicit failed terminal outcome.
            if message == 'Prompt turn ended with reason: failed':
                kimi_generic_failure = True
                continue
            return None
        if not line.startswith("{"):
            if kimi_generic_failure and _CLI_ERROR.match(line):
                return None
            if failed and plain_error is None and _CLI_ERROR.match(line):
                plain_error = line
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kimi_generic_failure:
            if event.get('role') == 'meta' and kind == 'turn.step.retrying':
                error = {'status_code': event.get('status_code'), 'code': event.get('error_name'),
                         'message': event.get('error_message')}
                return _QuotaStop() if classify(error) else None
            return None
        if kind in ("turn.completed", "turn.succeeded"):
            return None
        if kind == "turn.started":
            break
        if log_name == "claude-code.txt" and kind == "result":
            if not (event.get("is_error") is True or str(event.get("subtype", "")).startswith("error")):
                return None
            error = event.get("result") or event.get("errors")
            # Claude can report subtype=success with is_error=true. The native
            # status/type fields remain authoritative when the message is localized.
            if event.get("api_error_status") or event.get("api_error_type"):
                error = {"status_code": event.get("api_error_status"),
                         "type": event.get("api_error_type"), "message": error}
        elif log_name == "dsh.jsonl" and kind == "final":
            reason = event.get("reason") or {}
            if not isinstance(reason, dict) or reason.get("kind") != "error":
                return None
            error = reason.get("error")
        elif log_name in ("codex.txt", "zcode.jsonl") and kind == "turn.failed":
            payload = event.get("payload") or event
            error = payload.get("error") if isinstance(payload, dict) else None
        elif log_name in ("codex.txt", "claude-code.txt") and kind == "error" and failed:
            error = event.get("error") or event.get("message")
        else:
            continue
        return _QuotaStop(event.get("session_id") or event.get("sessionId")) if classify(error) else None
    return _QuotaStop() if classify(plain_error) else None


class RetryOnRateLimit:
    """Recover known native failures. Harbor still owns setup, cancellation and verification."""

    quota_log: str
    manages_active_budget = True
    # Harbor's built-ins resume their saved session for the current working directory.
    # DSH and ZCode take the session ID from their terminal event instead.
    session_files: tuple[str, str] | None = None
    _quota_session_id: str | None = None
    _phase_budget_sec: float | None = None
    _sol_budget_reminder: str | None = None
    _handoff_warning: float = 0
    _handoff_due = False

    def _pending_fallback(self) -> dict[str, str]:
        if self._quota_keys or not self._fallback_key_env or self._fallback_overrides:
            return {}
        backup = self._get_env(self._fallback_key_env)
        if not backup:
            return {}
        if key_env := getattr(self, "_key_env", None):
            return {key_env: backup} if backup != self._get_env(key_env) else {}
        connection = self.model_connection
        if not connection.api_key or backup == connection.api_key:
            return {}
        return {name: backup for name, value in connection.env.items() if value == connection.api_key}

    def __init__(self, *args, quota_key_files=None, quota_key_env=None, fallback_key_env=None, **kwargs):
        self._fallback_key_env = fallback_key_env
        self._fallback_overrides: dict[str, str] = {}
        if bool(quota_key_files) != bool(quota_key_env):
            raise ValueError('quota_key_files and quota_key_env must be configured together')
        if quota_key_env and not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', quota_key_env):
            raise ValueError('quota_key_env must be an environment variable name')
        if quota_key_files is not None and (
            not isinstance(quota_key_files, list) or not all(isinstance(p, str) for p in quota_key_files)
        ):
            raise ValueError('quota_key_files must be a list of credential file paths')
        self._quota_keys = []
        for filename in quota_key_files or []:
            key = Path(filename).expanduser().read_text().strip()
            if not key or '\n' in key or '\r' in key:
                raise ValueError('Quota credential files must contain one nonempty key')
            if key not in self._quota_keys:
                self._quota_keys.append(key)
        self._quota_key_env = quota_key_env
        self._quota_key_index = 0
        self._quota_key_failed_at = {}
        if quota_key_files and self.options_model is not None:
            kwargs.update(quota_key_files=quota_key_files, quota_key_env=quota_key_env)
        super().__init__(*args, **kwargs)

    def _recovery_stop(self, command, result):
        log = self.environment_logs_dir / self.quota_log
        if f"tee {log}" in command or f"tee -a {log}" in command:
            # Each pinned CLI merges stderr into the JSONL stream before tee.
            output = result.stdout or ""
            stop = terminal_malformed_tool_call(output) if self.quota_log == 'dsh.jsonl' else None
            stop = stop or terminal_quota(self.quota_log, output, failed=result.return_code != 0)
            if stop is None and self._fallback_key_env and not self._quota_keys:
                stop = terminal_quota(self.quota_log, output, failed=result.return_code != 0,
                                      classify=_is_account_unavailable)
                if stop and not self._pending_fallback():
                    return NonZeroAgentExitCodeError("Model account unavailable; no unused backup key remains")
            # Some early provider errors follow the session header but omit the ID in the terminal event.
            if stop and not stop.session_id and not self.session_files:
                for line in output[:65536].splitlines():
                    try:
                        header = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(header, dict) and isinstance(header.get("sessionId"), str) and header["sessionId"]:
                        stop.session_id = header["sessionId"]
                        break
            return stop
        return None

    def _classify_exec_error(self, command, result):
        stop = self._recovery_stop(command, result)
        if stop:
            return stop
        error = super()._classify_exec_error(command, result)
        # Harbor scans the entire transcript for free-text needles. A past retry or quoted tool output
        # must not override the native terminal outcome and turn an unrelated failure into a retry loop.
        if isinstance(error, ApiRateLimitError):
            return NonZeroAgentExitCodeError(str(error))
        return error

    async def exec_as_agent(self, environment, command, env=None, cwd=None, timeout_sec=None):
        # An explicit key pool takes precedence over a profile's optional fallback.
        selected = ({self._quota_key_env: self._quota_keys[self._quota_key_index]}
                    if self._quota_keys else self._fallback_overrides)
        scope = nullcontext()
        if selected:
            # Override native config writers too; never place keys in argv or logs.
            env = {**(env or {}), **selected}
            # Harbor's AgentConfig.env scope overrides per-exec env. Nest the
            # selected credential inside that scope so a launch-time key cannot
            # silently override rotation. Restore the outer scope after exec.
            scope = environment.scoped_exec_env(selected)
        with scope:
            result = await super().exec_as_agent(environment, command, env=env, cwd=cwd, timeout_sec=timeout_sec)
        # Some CLIs print an error result and exit zero.
        stop = self._recovery_stop(command, result)
        if stop:
            raise stop
        return result

    async def _run_native(self, instruction, environment, context):
        if self._handoff_due:
            instruction += "\n\n" + HANDOFF_PROMPT
        return await super().run(instruction, environment, context)

    async def _wait_for_quota(self, budget: asyncio.Timeout, attempt: int):
        now = asyncio.get_running_loop().time
        deadline = budget.when()
        remaining = "unlimited" if deadline is None else f"{max(0, deadline - now()):.3f}s"
        self.logger.warning("Model account rate limit after attempt %d. Retrying in %d seconds. "
                            "Agent budget remaining: %s.", attempt, RETRY_SECONDS, remaining)
        started = now()
        if deadline is not None and started >= deadline:
            raise TimeoutError
        budget.reschedule(None)
        try:
            await sleep(RETRY_SECONDS)
        finally:
            waited = now() - started
            if deadline is not None:
                budget.reschedule(deadline + waited)
            self.logger.info("Excluded %.3fs of account rate-limit waiting from the agent budget.", waited)

    async def _recover_quota(self, budget, attempt):
        if not self._quota_keys:
            await self._wait_for_quota(budget, attempt)
            return
        now = asyncio.get_running_loop().time()
        self._quota_key_failed_at[self._quota_key_index] = now
        count = len(self._quota_keys)
        candidates = [(self._quota_key_index + offset) % count for offset in range(1, count + 1)]
        available = next((i for i in candidates
                          if now - self._quota_key_failed_at.get(i, float('-inf')) >= RETRY_SECONDS), None)
        if available is None:
            self.logger.warning('All %d configured credentials are rate-limited; waiting before retry.', count)
            await self._wait_for_quota(budget, attempt)
            available = candidates[0]
        self._quota_key_index = available
        self.logger.info('Retrying native session with credential slot %d/%d.', available + 1, count)

    async def run(self, instruction, environment, context):
        original = self._resume, self._load, self._quota_session_id
        try:
            async with asyncio.timeout(self._phase_budget_sec) as budget:
                async with _handoff_notice(environment, budget.when, self._handoff_warning,
                                           lambda: setattr(self, "_handoff_due", True)):
                    return await self._run_with_retries(instruction, environment, context, budget)
        finally:
            self._resume, self._load, self._quota_session_id = original

    async def _run_with_retries(self, instruction, environment, context, budget, *, resume_prompt=None):
        log = shlex.quote(str(self.environment_logs_dir / self.quota_log))
        attempt = 1
        malformed_attempts = 0
        while True:
            try:
                return await self._run_native(instruction, environment, context)
            except ApiRateLimitError as stop:
                session_id = getattr(stop, "session_id", None)
                fallback = self._pending_fallback()
                if fallback:
                    self._fallback_overrides = fallback
                    self.logger.warning("Primary model account unavailable. Switching to the backup key in the same trial.")
                    archive = 'key-fallback'
                else:
                    await self._recover_quota(budget, attempt)
                    archive = 'rate-limit'
            except _MalformedToolCall as stop:
                session_id = stop.session_id
                if self._quota_session_id and session_id != self._quota_session_id:
                    raise RuntimeError('dsh returned a different native session on parser failure') from stop
                if stop.had_tool_progress:
                    malformed_attempts = 0
                malformed_attempts += 1
                if malformed_attempts > MALFORMED_RETRIES:
                    raise
                self.logger.warning('Malformed dsh tool arguments; retry %d/%d in native session %s.',
                                    malformed_attempts, MALFORMED_RETRIES, session_id)
                # This recovery uses active solve time. Only account quota waits
                # extend the deadline; repeated bad model output is bounded.
                await sleep(2 ** (malformed_attempts - 1))
                archive = 'malformed-response'
            # Keep the interrupted log in place if the job is cancelled during the wait.
            await self.exec_as_agent(environment, f"if test -f {log}; then mv -- {log} {log}.{archive}-{uuid4().hex}; fi")
            self._quota_session_id = session_id or self._quota_session_id
            if self.session_files:
                directory, pattern = self.session_files
                path = shlex.quote(str(self.environment_logs_dir / directory))
                saved = await self.exec_as_agent(
                    environment,
                    f"if test -d {path}; then find {path} -type f -name {shlex.quote(pattern)} "
                    "! -path '*/subagents/*' -size +0c -print -quit; fi",
                )
                resume = bool((saved.stdout or "").strip())
            else:
                resume = bool(self._quota_session_id)
            if resume:
                self._resume, self._load = True, False
                instruction = resume_prompt() if resume_prompt else CONTINUE_TASK
            attempt += 1


def _use_active_agent_budget(run_phase):
    """Harbor 0.27.0 wraps run/load/resume in a fixed wait_for and has no pause hook.

    Move that one deadline into the selected adapter. Harbor still resolves each
    phase's timeout (including overrides and multipliers) and handles its result.
    """
    @wraps(run_phase)
    async def run(trial, *, timeout_sec, **phase):
        agent = trial.agent if phase.get("load") else trial.user_agent or trial.agent
        if timeout_sec is None or timeout_sec <= 0:
            return await run_phase(trial, timeout_sec=timeout_sec, **phase)
        meta = trial.task.config.metadata
        full = trial.config.agent.env.get("USB_RUN_MODE") != "smoke"
        warning = meta.get("handoff_warning_sec", 0) if full else 0
        if getattr(agent, "manages_active_budget", False) is not True:
            if not warning:
                return await run_phase(trial, timeout_sec=timeout_sec, **phase)
            end = asyncio.get_running_loop().time() + timeout_sec
            async with _handoff_notice(trial.agent_environment, lambda: end, warning, lambda: None):
                return await run_phase(trial, timeout_sec=timeout_sec, **phase)
        agent._phase_budget_sec = timeout_sec
        agent._handoff_warning = warning
        reminder = trial.task.config.metadata.get("sol_budget_reminder")
        if isinstance(reminder, str) and trial.config.agent.env.get("USB_RUN_MODE") != "smoke":
            agent._sol_budget_reminder = reminder
        try:
            return await run_phase(trial, timeout_sec=None, **phase)
        except AgentTimeoutError as exc:
            raise AgentTimeoutError(f"Agent execution timed out after {timeout_sec} seconds") from exc.__cause__
        finally:
            agent._phase_budget_sec = None
            agent._handoff_warning = 0
            agent._handoff_due = False
            agent._sol_budget_reminder = None

    return run


Trial._run_agent_phase = _use_active_agent_budget(Trial._run_agent_phase)
