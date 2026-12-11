"""Run the real image's npm launcher against a CPU-only stdout fixture.

USB_TEST_DOCKER=1 python -m unittest ultrafast_bench.agents.test_codex_stdio -v
No image is modified; only the native payload is replaced by a read-only mount.
"""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from ultrafast_bench.agents.preinstalled import Codex


PAYLOAD = r'''#!/opt/nmb/venv/bin/python3 -S
import fcntl, json, os, signal, sys
metadata = dict(flags=[fcntl.fcntl(fd, fcntl.F_GETFL) for fd in (1, 2)], args=sys.argv[1:],
                proxy=os.environ.get("HTTPS_PROXY"), proxy_mode=os.environ.get("NODE_USE_ENV_PROXY"),
                managed=os.environ.get("CODEX_MANAGED_BY_NPM"))
os.write(1, (json.dumps(metadata) + "\n").encode())
if "exit37" in sys.argv:
    sys.exit(37)
if "sigterm" in sys.argv:
    os.kill(os.getpid(), signal.SIGTERM)
data = (json.dumps(dict(type="item.completed", output="x" * (2 * 1024 * 1024))) + "\n" +
        json.dumps(dict(type="turn.completed")) + "\n").encode()
try:
    while data:
        data = data[os.write(1, data):]
except BlockingIOError:
    sys.exit(101)
'''

# Leave the pipe full long enough to expose short writes and EAGAIN. Compare the
# streamed bytes against tee's file, then report only sizes and fixture metadata.
READER = r'''
import hashlib, json, sys, time
time.sleep(0.2)
data = sys.stdin.buffer.read()
events, invalid = [], 0
for line in data.splitlines():
    try: events.append(json.loads(line))
    except ValueError: invalid += 1
print(json.dumps(dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), invalid=invalid,
                     metadata=events[0], types=[event.get("type") for event in events[1:]],
                     output_sizes=[len(event.get("output", "")) for event in events[1:]])))
'''


class AdapterTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"LITELLM_LOCAL_MODEL_COST_MAP": "True", "OPENAI_API_KEY": "fixture"}))
        self.agent = Codex(logs_dir=self.directory, model_name="test", logger=Mock())

    async def command(self, command):
        environment = Mock(exec=AsyncMock(return_value=SimpleNamespace(return_code=0, stdout="", stderr="")))
        await self.agent.exec_as_agent(environment, command, env={"FIXTURE": "kept"}, cwd="/task", timeout_sec=9)
        args = environment.exec.await_args.kwargs
        self.assertEqual((args["env"], args["cwd"], args["timeout_sec"]), ({"FIXTURE": "kept"}, "/task", 9))
        return args["command"]

    async def test_setup_commands_are_unchanged(self):
        command = "codex --version"
        actual = await self.command(command)
        self.assertEqual(actual, "(set -o pipefail) 2>/dev/null && set -o pipefail; " + command)


@unittest.skipUnless(os.getenv("USB_TEST_DOCKER") == "1", "set USB_TEST_DOCKER=1 for the CPU-only image regression")
class DockerStdioTests(AdapterTests):
    IMAGE = "ultraspeed-bench/dsv4flash-agents:0.3.0"
    NATIVE = "/opt/node/lib/node_modules/@openai/codex/node_modules/@openai/codex-linux-x64/vendor/x86_64-unknown-linux-musl/bin/codex"

    def run_fixture(self, command, *, standalone=False):
        payload = self.directory / "payload"
        payload.write_text(PAYLOAD)
        payload.chmod(0o755)
        target = "/opt/stdio-fixture/bin/codex" if standalone else self.NATIVE
        docker = ["docker", "run", "--rm", "--runtime=runc", "--network=none", "--entrypoint", "bash",
                  "--mount", f"type=bind,source={payload},target={target},readonly",
                  "--mount", f"type=bind,source={self.directory},target=/logs/agent",
                  "-e", "NODE_USE_ENV_PROXY=1", "-e", "HTTPS_PROXY=http://127.0.0.1:3128",
                  "-e", "HTTP_PROXY=http://127.0.0.1:3128", self.IMAGE, "-o", "pipefail", "-lc"]
        # Bash login setup resets PATH, so select the standalone fixture afterwards.
        if standalone:
            command = "export PATH=/opt/stdio-fixture/bin:$PATH; " + command
        result = subprocess.run(docker + [command + " | python3 -S -c " + shlex.quote(READER)],
                                capture_output=True, text=True, timeout=30)
        self.assertTrue(result.stdout.strip(), result.stderr)
        report = json.loads(result.stdout)
        logged = (self.directory / "codex.txt").read_bytes()
        self.assertEqual(report["sha256"], hashlib.sha256(logged).hexdigest())
        self.assertEqual(report["bytes"], len(logged))
        return result.returncode, report

    async def test_large_output_reproduces_failure_then_streams_completely(self):
        prompt = "spaces, 'quotes', $literal and\na newline"
        command = "codex exec resume --last --json -- " + shlex.quote(prompt) + " 2>&1 </dev/null | tee /logs/agent/codex.txt"
        before_code, before = self.run_fixture(command)
        self.assertEqual(before_code, 101)
        self.assertTrue(all(flags & os.O_NONBLOCK for flags in before["metadata"]["flags"]))
        self.assertGreater(before["invalid"], 0)
        code, report = self.run_fixture(await self.command(command))
        self.assertEqual(code, 0)
        self.assertFalse(any(flags & os.O_NONBLOCK for flags in report["metadata"]["flags"]))
        self.assertEqual(report["invalid"], 0)
        self.assertEqual(report["output_sizes"], [2 * 1024 * 1024, 0])
        self.assertEqual(report["types"], ["item.completed", "turn.completed"])
        self.assertEqual(report["metadata"]["args"], ["exec", "resume", "--last", "--json", "--", prompt])
        self.assertEqual(report["metadata"]["proxy"], "http://127.0.0.1:3128")
        self.assertEqual(report["metadata"]["proxy_mode"], "1")
        self.assertEqual(report["metadata"]["managed"], "1")

    async def test_failure_and_signal_exit_status_are_preserved(self):
        for argument, expected in [("exit37", 37), ("sigterm", 143)]:
            with self.subTest(argument=argument):
                command = f"codex exec {argument} 2>&1 </dev/null | tee /logs/agent/codex.txt"
                code, _ = self.run_fixture(await self.command(command))
                self.assertEqual(code, expected)

    async def test_standalone_executable_still_runs(self):
        command = "codex exec --json 2>&1 </dev/null | tee /logs/agent/codex.txt"
        code, report = self.run_fixture(await self.command(command), standalone=True)
        self.assertEqual(code, 0)
        self.assertEqual(report["invalid"], 0)
        self.assertEqual(report["output_sizes"], [2 * 1024 * 1024, 0])


if __name__ == "__main__":
    unittest.main()
