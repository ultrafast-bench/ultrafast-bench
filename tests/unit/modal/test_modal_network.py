"""Local checks for the trust boundary; real Modal egress still requires a smoke."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from ultrafast_bench.modal import network


class Network(unittest.TestCase):
    def setUp(self):
        self.box = Mock()
        self.sidecar = self.box._experimental_sidecars.create.return_value
        self.sidecar.exec.return_value.wait.return_value = 0
        self.box.exec.return_value.wait.return_value = 0
        self.bundle = "-----BEGIN CERTIFICATE-----\nfixture public certificate\n-----END CERTIFICATE-----\n"
        self.sidecar.filesystem.read_text.return_value = self.bundle
        self.enterContext(patch.dict("sys.modules", {"modal.stream_type": Mock()}))

    def test_only_public_ca_crosses_into_agent_after_policy_health_check(self):
        routes = network.model_routes(["chatgpt.com"], [])
        self.assertIs(network.attach(self.box, Mock(), routes), self.sidecar)
        self.sidecar.filesystem.read_text.assert_called_once_with("/run/usb-network/ca.pem")
        self.box.filesystem.write_text.assert_called_once_with(self.bundle, network.CA_PATH)
        self.assertIn(network.policy_hash(), self.box.exec.call_args.args)
        self.assertIn(network.PROXY, self.box.exec.call_args.args)
        self.assertNotIn("secrets", self.box._experimental_sidecars.create.call_args.kwargs)
        self.assertNotIn("volumes", self.box._experimental_sidecars.create.call_args.kwargs)

    def test_proxy_failure_stops_before_agent_certificate_setup(self):
        self.sidecar.exec.return_value.wait.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "did not become ready"):
            network.attach(self.box, Mock(), [])
        self.box.filesystem.write_text.assert_not_called()
        self.box.exec.assert_not_called()

    def test_missing_ca_and_agent_route_failure_are_fatal(self):
        self.sidecar.filesystem.read_text.return_value = "not a certificate"
        with self.assertRaisesRegex(RuntimeError, "no public CA"):
            network.attach(self.box, Mock(), [])
        self.box.filesystem.write_text.assert_not_called()
        self.sidecar.filesystem.read_text.return_value = self.bundle
        self.box.exec.return_value.wait.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "cannot reach"):
            network.attach(self.box, Mock(), [])

    def test_audit_snapshot_records_policy_and_known_limits_without_credentials(self):
        self.sidecar.filesystem.read_text.return_value = '{"verdict":"deny","reason":"sglang-low-latency"}\n'
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "run"
            network.save_audit(self.sidecar, directory, [])
            self.assertEqual((directory / "blocklist.yaml").read_bytes(), network.POLICY.read_bytes())
            manifest = json.loads((directory / "manifest.json").read_text())
            self.assertEqual(manifest["outbound_cidr_allowlist"], [])
            self.assertFalse(manifest["harness_tool_overrides"])
            self.assertIn("Modal DNS resolver remains available", manifest["known_limits"])
            self.assertEqual(set(path.name for path in directory.iterdir()),
                             {"audit.jsonl", "manifest.json", "blocklist.yaml"})
            with self.assertRaises(FileExistsError):
                network.save_audit(self.sidecar, directory, [])
        self.assertEqual(self.sidecar.filesystem.read_text.call_args.args, ("/run/usb-network/audit.jsonl",))

    def test_proxy_files_bundle_is_self_contained_for_imports(self):
        import shutil
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for path in [network.POLICY, *network.PROXY_FILES]:
                dest = root / path.relative_to(network.ROOT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
            proc = subprocess.run(
                [sys.executable, "-c",
                 "import sys, types; sys.modules.setdefault('yaml', types.ModuleType('yaml')); "
                 "from ultrafast_bench import ROOT; "
                 "from ultrafast_bench.network import metering, policy, public_reader, usage; "
                 "from ultrafast_bench.usage import llm_usage; "
                 "assert llm_usage.PRICES.is_file()"],
                env={"PYTHONPATH": str(root / "src")},
                capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
