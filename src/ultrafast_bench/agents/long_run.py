"""Native runs with explicit effort and same-session budget continuation."""
import asyncio
import json
import math
import shlex

from harbor.agents.installed.base import NonZeroAgentExitCodeError
from harbor.agents.installed.codex import CodexOptions
from harbor.agents.options import InstalledAgentOptions

from .ark_clis import DeepSeekHarness as _DeepSeekHarness
from .ark_clis import ZCode as _ZCode
from .preinstalled import KimiCode as _KimiCode
from .preinstalled import Codex as _Codex


def submitted_session(output, log_name):
    events = []
    for line in output.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            events.append(event)
    if not events:
        raise NonZeroAgentExitCodeError('Native CLI returned without a terminal event')
    terminal = events[-1]
    if log_name == 'codex.txt':
        good = terminal.get('type') == 'turn.completed'
        session = next((e.get('thread_id') for e in events if e.get('type') == 'thread.started'), None)
    elif log_name == 'dsh.jsonl':
        good = terminal.get('type') == 'final' and terminal.get('reason', {}).get('kind') == 'completed'
        session = terminal.get('sessionId')
    elif log_name == 'zcode.jsonl':
        # ZCode appends a projected `result` after the terminal turn event.
        terminal = next((e for e in reversed(events) if e.get('type') in
                         ('turn.completed', 'turn.failed')), {})
        good = (terminal.get('type') == 'turn.completed'
                and terminal.get('payload', {}).get('resultType') == 'success')
        session = terminal.get('sessionId')
    else:
        good = terminal.get('type') == 'session.resume_hint' and any(
            e.get('role') == 'assistant' and e.get('content') and not e.get('tool_calls') for e in events)
        session = terminal.get('session_id')
    if not good or not isinstance(session, str) or not session:
        raise NonZeroAgentExitCodeError('Native CLI returned without a successful resumable submission')
    return session


class ContinueUntilTimeout:
    def __init__(self, *args, continue_until_timeout=False, **kwargs):
        if not isinstance(continue_until_timeout, bool):
            raise ValueError('continue_until_timeout must be a boolean')
        self.continue_until_timeout = continue_until_timeout
        self._submitted_session = None
        self._last_native_output = ''
        if self.options_model is not None:
            kwargs['continue_until_timeout'] = continue_until_timeout
        super().__init__(*args, **kwargs)

    async def exec_as_agent(self, environment, command, env=None, cwd=None, timeout_sec=None):
        native = f'tee {self.environment_logs_dir / self.quota_log}' in command
        if native and self.quota_log == 'kimi-code.txt' and self._submitted_session:
            if 'kimi --continue ' not in command:
                raise RuntimeError('Kimi continuation flag missing')
            command = command.replace('kimi --continue ', f'kimi -r {shlex.quote(self._submitted_session)} ', 1)
        if native and self.quota_log == 'codex.txt' and self._submitted_session:
            if 'codex exec resume --last ' not in command:
                raise RuntimeError('Codex continuation flag missing')
            command = command.replace('codex exec resume --last ',
                                      f'codex exec resume {shlex.quote(self._submitted_session)} ', 1)
        result = await super().exec_as_agent(environment, command, env=env, cwd=cwd, timeout_sec=timeout_sec)
        if native:
            output = result.stdout or ''
            # Codex identifies the thread at the start, potentially far before the terminal event.
            self._last_native_output = output if self.quota_log == 'codex.txt' else output[-262144:]
        return result

    async def _run_with_retries(self, instruction, environment, context, budget, **kwargs):
        if not self.continue_until_timeout:
            return await super()._run_with_retries(instruction, environment, context, budget, **kwargs)
        if budget.when() is None:
            raise RuntimeError('Continuation requires a finite Harbor agent budget')

        def reminder():
            remaining = math.ceil(budget.when() - asyncio.get_running_loop().time())
            if remaining <= 0:
                raise TimeoutError
            return (f'Continue the original task, current session, and checkpoint. {remaining} seconds remain in the active Harbor optimization budget. '
                    'Keep optimizing based on measurements and save full verification results and NOTES.md until Harbor stops the run.')

        turns = 0
        try:
            while True:
                self._last_native_output = ''
                await super()._run_with_retries(instruction, environment, context, budget, resume_prompt=reminder)
                session = submitted_session(self._last_native_output, self.quota_log)
                if self._submitted_session and session != self._submitted_session:
                    raise RuntimeError('Native CLI resumed a different session')
                self._submitted_session = session
                self._quota_session_id = session
                turns += 1
                context.metadata = {**(context.metadata or {}), 'native_session_id': session,
                                    'completed_turns': turns,
                                    'reasoning_effort': getattr(self, '_reasoning_effort', None) or
                                    getattr(getattr(self, 'options', None), 'reasoning_effort', 'max')}
                log = self.environment_logs_dir / self.quota_log
                archive = f'{log}.turn-{turns:04d}'
                await self.exec_as_agent(environment, f'mv -- {shlex.quote(str(log))} {shlex.quote(archive)}')
                self.logger.info('Continuing native session %s after turn %d; log: %s', session, turns, archive)
                self._resume, self._load = True, False
                instruction = reminder()
        finally:
            self._submitted_session = None


class KimiLongRunOptions(InstalledAgentOptions):
    continue_until_timeout: bool = False
    quota_key_files: list[str] | None = None
    quota_key_env: str | None = None


class KimiCode(ContinueUntilTimeout, _KimiCode):
    options_model = KimiLongRunOptions

    def _runtime_env(self):
        env = super()._runtime_env()
        # The env-only alias lacks supportEfforts and silently normalizes max to on.
        # Select the explicit catalog entry written below; keep the API key in env.
        env['KIMI_MODEL_NAME'] = ''
        env['KIMI_MODEL_THINKING_EFFORT'] = 'max'
        return env

    async def _run_native(self, instruction, environment, context):
        if not getattr(self, '_max_model_configured', False):
            env = self._runtime_env()
            model = self.model_name.split('/', 1)[-1]
            base = self.model_connection.execution_base_url
            if not base:
                raise ValueError('Kimi max run requires an explicit API endpoint')
            config = f'''default_model = {json.dumps(model)}
[providers.ark]
type = "openai"
base_url = {json.dumps(base)}
api_key_env = "KIMI_MODEL_API_KEY"
[models.{json.dumps(model)}]
provider = "ark"
model = {json.dumps(model)}
max_context_size = 1024000
capabilities = ["thinking", "always_thinking", "image_in", "tool_use"]
support_efforts = ["low", "high", "max"]
default_effort = "max"
[thinking]
effort = "max"
'''
            if self._quota_keys:
                # Surface quota failures promptly to the shared key pool. Keep
                # one short native retry for transient failures and its cause event.
                config += '\n[loop_control]\nmax_attempts_per_step = 2\n'
            await self.exec_as_agent(environment, 'umask 077; mkdir -p ' + shlex.quote(env['KIMI_CODE_HOME']))
            await self._upload_config_text(environment, content=config,
                remote_path=env['KIMI_CODE_HOME'] + '/config.toml', filename='kimi-max.toml')
            self._max_model_configured = True
        return await super()._run_native(instruction, environment, context)


class DeepSeekHarness(ContinueUntilTimeout, _DeepSeekHarness):
    pass


class ZCode(ContinueUntilTimeout, _ZCode):
    pass


class CodexLongRunOptions(CodexOptions):
    continue_until_timeout: bool = False


class Codex(ContinueUntilTimeout, _Codex):
    options_model = CodexLongRunOptions
