import io
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
import unittest
from unittest.mock import patch

from ultrafast_bench.runners.command_harness import AGENT, specification
from ultrafast_bench.runners import command_runtime as runtime
from ultrafast_bench.runners.harness_image import prepare_task, version_check


class Runtime(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.prompt = self.root / "prompt"
        self.prompt.write_text('literal $HOME; `printf unexpected`\n')
        self.logs = self.root / "logs"
        self.output = io.BytesIO()

    def execute(self, command, **options):
        spec = specification(dict(agent=AGENT, version="1", check="echo 1", run=command, **options.pop("profile", {})))
        status = runtime.run(spec, self.prompt, str(self.root), self.logs, options.pop("budget", 2),
                             destination=self.output, **options)
        return status, json.loads((self.logs / "execution.json").read_text())

    def python(self, code):
        return shlex.join([sys.executable, "-c", code])

    def test_prompt_is_a_file_and_exit_status_and_log_are_preserved(self):
        status, report = self.execute(self.python("import os,pathlib,sys; print(pathlib.Path(os.environ['UFB_PROMPT_FILE']).read_text()); sys.exit(7)"))
        self.assertEqual(status, 7)
        self.assertIn(self.prompt.read_bytes(), self.output.getvalue())
        self.assertEqual(self.output.getvalue(), (self.logs / "command.log").read_bytes())
        self.assertEqual(report["attempts"], 1)

    def test_pty_is_visible_to_a_native_cli(self):
        status, _ = self.execute(self.python("import os; print(os.isatty(0), os.isatty(1), os.isatty(2))"), profile=dict(tty=True))
        self.assertEqual(status, 0)
        self.assertIn(b"True True True", self.output.getvalue())

    def test_timeout_stops_background_children(self):
        marker = self.root / "must-not-exist"
        command = self.python("import time,pathlib; time.sleep(0.5); pathlib.Path('must-not-exist').touch()") + " & wait"
        status, report = self.execute(command, budget=0.05)
        self.assertEqual(status, 124)
        self.assertTrue(report["timed_out"])
        # The next process acts as a timer; it has no GPU or network dependencies.
        import time
        time.sleep(0.55)
        self.assertFalse(marker.exists())

    def test_quota_retry_resumes_and_records_wait_separately(self):
        status, report = self.execute("exit 42", max_wait=0.1, retry_seconds=0.02,
                                      profile=dict(quota_exit_codes=[42], resume="printf resumed"))
        self.assertEqual(status, 0)
        self.assertEqual(report["attempts"], 2)
        self.assertGreaterEqual(report["wait_seconds"], 0.02)
        self.assertEqual(self.output.getvalue(), b"resumed")

    def test_redaction_covers_chunk_boundaries_and_saved_logs(self):
        value = "fixture-secret-value"
        for split in range(len(value) + 1):
            redact = runtime.Redactor([value])
            result = redact.feed(value[:split].encode()) + redact.feed(value[split:].encode()) + redact.feed(b"", final=True)
            self.assertEqual(result, b"[REDACTED]")
        with patch.dict(os.environ, {"FIXTURE_TOKEN": value}):
            status, _ = self.execute('printf "%s" "$FIXTURE_TOKEN"', profile=dict(env=["FIXTURE_TOKEN"]))
        self.assertEqual(status, 0)
        self.assertEqual(self.output.getvalue(), b"[REDACTED]")
        self.assertNotIn(value, (self.logs / "command.log").read_text())

    def test_preparing_derived_task_preserves_original(self):
        source, destination = self.root / "source", self.root / "derived"
        (source / "environment").mkdir(parents=True)
        dockerfile = source / "environment/Dockerfile"
        original = "FROM original-image\nCOPY payload/ /task/\n"
        dockerfile.write_text(original)
        prepare_task(source, destination, "derived-image")
        self.assertEqual(dockerfile.read_text(), original)
        self.assertIn("FROM derived-image", (destination / "environment/Dockerfile").read_text())

    def test_private_redaction_values_are_not_added_to_child_environment(self):
        value = 'fixture-private-subscription-credential'
        code = "import os; assert not any('fixture-private' in v for v in os.environ.values()); print('fixture-' + 'private-subscription-credential')"
        status, _ = self.execute(self.python(code), redact_values=[value])
        self.assertEqual(status, 0)
        self.assertEqual(self.output.getvalue(), b'[REDACTED]\n')

    def test_build_check_requires_the_exact_profile_version(self):
        import subprocess
        for printed, expected in [("tool 1.2.3", 0), ("tool 1.2.30", 1)]:
            command = version_check(dict(check="printf " + shlex.quote(printed), version="1.2.3"))
            result = subprocess.run(["bash", "-c", command], capture_output=True)
            self.assertEqual(result.returncode, expected)


if __name__ == "__main__":
    unittest.main()
