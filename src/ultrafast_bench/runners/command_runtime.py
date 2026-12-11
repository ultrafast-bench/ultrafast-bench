"""Run a prepared command harness. No downloads, cloud SDK, or provider-specific tool changes."""
import argparse
import errno
import json
import os
from pathlib import Path
import pty
import re
import selectors
import signal
import subprocess
import sys
import time


class Redactor:
    """Keep incomplete credentials between chunks before releasing any output."""
    def __init__(self, values):
        values = sorted({v.encode() for v in values if v}, key=len, reverse=True)
        self.pattern = re.compile(b"|".join(map(re.escape, values))) if values else None
        self.keep = max(map(len, values), default=1) - 1
        self.pending = b""

    def feed(self, chunk, final=False):
        self.pending += chunk
        cut = len(self.pending) if final else max(0, len(self.pending) - self.keep)
        if self.pattern:
            for match in self.pattern.finditer(self.pending):
                if match.start() < cut < match.end():
                    cut = match.start()
                    break
        output, self.pending = self.pending[:cut], self.pending[cut:]
        return self.pattern.sub(b"[REDACTED]", output) if self.pattern else output


def stop(process):
    # Kill the group even when the shell exited but a child retained its output fd.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def attempt(command, *, tty, environment, workdir, seconds, output, redact_values=()):
    master = slave = None
    process = None
    redact = Redactor([environment[name] for name in environment.pop("_UFB_REDACT_NAMES").split(":") if name]
                      + list(redact_values))
    started = time.monotonic()
    try:
        if tty:
            master, slave = pty.openpty()
        process = subprocess.Popen(["bash", "-c", command], cwd=workdir, env=environment,
                                   stdin=slave if tty else subprocess.DEVNULL,
                                   stdout=slave if tty else subprocess.PIPE,
                                   stderr=slave if tty else subprocess.STDOUT, start_new_session=True)
        if slave is not None:
            os.close(slave)
            slave = None
        fd = master if tty else process.stdout.fileno()
        with selectors.DefaultSelector() as selector:
            selector.register(fd, selectors.EVENT_READ)
            while True:
                remaining = seconds - (time.monotonic() - started)
                if remaining <= 0:
                    return 124
                if not selector.select(min(remaining, 0.2)):
                    continue
                try:
                    chunk = os.read(fd, 65536)
                except OSError as error:
                    if error.errno != errno.EIO or not tty:
                        raise
                    chunk = b""
                if not chunk:
                    try:
                        return process.wait(timeout=max(0.001, seconds - (time.monotonic() - started)))
                    except subprocess.TimeoutExpired:
                        return 124
                output(redact.feed(chunk))
    finally:
        if process is not None:
            stop(process)
            if process.stdout is not None:
                process.stdout.close()
        for fd in (master, slave):
            if fd is not None:
                os.close(fd)
        output(redact.feed(b"", final=True))


def run(spec, prompt, workdir, logs, budget, max_wait=0, retry_seconds=600, destination=None, redact_values=(),
        *, env=None):
    if budget <= 0 or max_wait < 0 or retry_seconds <= 0:
        raise ValueError("Invalid execution budget")
    logs = Path(logs)
    logs.mkdir(parents=True, exist_ok=True, mode=0o700)
    environment = dict(os.environ if env is None else env, UFB_PROMPT_FILE=str(Path(prompt).resolve()))
    required = spec["required_env"]
    if any(not environment.get(name) for name in required):
        raise ValueError("A required harness environment variable is missing")
    started = time.monotonic()
    active = waiting = 0.0
    turns = 0
    status = 127
    error_type = None
    destination = sys.stdout.buffer if destination is None else destination
    try:
        with open(logs / "command.log", "xb") as log:
            os.chmod(log.name, 0o600)
            def output(chunk):
                if log.tell() + len(chunk) > 64 << 20:
                    raise ValueError("Harness log exceeded the 64 MiB collection limit")
                log.write(chunk)
                log.flush()
                destination.write(chunk)
                destination.flush()
            while active < budget:
                remaining = budget - active
                environment["UFB_BUDGET_SECONDS"] = str(remaining)
                environment["UFB_ATTEMPT"] = str(turns + 1)
                environment["_UFB_REDACT_NAMES"] = ":".join(required)
                before = time.monotonic()
                try:
                    status = attempt(spec["run"] if turns == 0 else spec["resume"], tty=spec["tty"],
                                     environment=dict(environment), workdir=workdir, seconds=remaining, output=output,
                                     redact_values=redact_values)
                finally:
                    active += time.monotonic() - before
                turns += 1
                if status not in spec["quota_exit_codes"] or not spec.get("resume"):
                    break
                if active >= budget or waiting + retry_seconds > max_wait:
                    break
                before = time.monotonic()
                try:
                    time.sleep(retry_seconds)
                finally:
                    waiting += time.monotonic() - before
    except BaseException as error:
        error_type = type(error).__name__
        raise
    finally:
        record = dict(exit_code=status, attempts=turns, active_seconds=active, wait_seconds=waiting,
                      wall_seconds=time.monotonic() - started, budget_seconds=budget,
                      timed_out=status == 124, error_type=error_type)
        (logs / "execution.json").write_text(json.dumps(record, indent=2) + "\n")
    return status if status >= 0 else 128 - status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--prompt", required=True, type=Path)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--logs", required=True)
    parser.add_argument("--budget", type=float, required=True)
    parser.add_argument("--max-wait", type=float, default=0)
    args = parser.parse_args()
    return run(json.loads(args.spec.read_text()), args.prompt, args.workdir, args.logs, args.budget, args.max_wait)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as error:
        print(f"Harness execution failed ({type(error).__name__}).", file=sys.stderr)
        sys.exit(127)
