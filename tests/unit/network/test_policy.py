"""Adversarial policy tests: routes, encodings, body controls and response contents."""
import json
import base64
from pathlib import Path
import unittest
import tomllib

from ultrafast_bench.network.policy import Denied, Policy, public_address
from ultrafast_bench.network.run import model_routes, read_args


ROOT = Path(__file__).resolve().parents[3]


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = Policy(ROOT / "configs/blocklist.yaml", model_routes(
            ["chatgpt.com", "daily-cloudcode-pa.googleapis.com"], ["https://gateway.example/v1"]))

    def test_banned_sources_all_common_encodings_and_hosts(self):
        urls = [
            "https://github.com/sgl-project/sgl-nvidia-mega/blob/main/kernel.cu",
            "https://raw.githubusercontent.com/sgl-project/sgl_nvidia_mega/main/kernel.cu",
            "https://api.github.com/repos/sgl-project/sgl-nvidia-mega/contents",
            "https://codeload.github.com/sgl-project/sgl-nvidia-mega/zip/main",
            "https://pypi.org/simple/sgl-nvidia-mega/",
            "https://github.com/NVIDIA/cutlass/issues/1?query=sgl%252dnvidia%252dmega",
            "https://docs.sglang.ai/advanced_features/low_latency_mode.html",
            "https://github.com/naiveai-labs/NaiveRT/blob/main/a.cu",
            "https://github.com/NVIDIA/cutlass/../sgl-nvidia-mega",
            "https://github.com/NVIDIA/cutlass/%252e%252e/secret",
            "https://github.com@127.0.0.1/secret",
            "http://github.com/NVIDIA/cutlass/",
        ]
        for url in urls:
            with self.subTest(url=url), self.assertRaises((Denied, ValueError)):
                self.policy.request("GET", url, {}, b"")

    def test_generic_references_are_still_allowed(self):
        for url in ["https://docs.nvidia.com/cuda/parallel-thread-execution/",
                    "https://raw.githubusercontent.com/flashinfer-ai/flashinfer/main/README.md",
                    "https://api.github.com/repos/deepseek-ai/DeepGEMM/contents/README.md",
                    "https://arxiv.org/html/2501.00001v1",
                    "https://raw.githubusercontent.com/psf/requests/main/README.md",
                    "https://api.github.com/repos/new-owner/public-fork/contents/kernel.cu",
                    "https://github.com/someone/a-new-library/releases/tag/v1",
                    "https://gitlab.com/another-owner/kernel-demo/-/raw/main/demo.cu",
                    "https://docs.rs/", "https://kernel-tutorial.example/lesson.html"]:
            self.assertEqual(self.policy.request("GET", url, {}, b""), "public")

    def test_private_network_and_url_credentials_are_not_public_reads(self):
        for url in ["https://127.0.0.1/", "https://10.2.1.251/", "https://169.254.169.254/",
                    "https://[::1]/", "https://[::ffff:127.0.0.1]/", "https://localhost/",
                    "https://host.local/", "https://[64:ff9b::a00:1]/",
                    "https://github.com/new/repo?access_token=secret",
                    "https://storage.example/file?X-Amz-Signature=secret"]:
            with self.subTest(url=url), self.assertRaises(Denied):
                self.policy.request("GET", url, {}, b"")
        for address in ["10.0.0.1", "127.0.0.1", "169.254.169.254", "::1", "224.0.0.1"]:
            with self.subTest(address=address), self.assertRaises(Denied):
                public_address(address)

    def test_unknown_model_paths_are_denied(self):
        for path in ["/backend-api/codex/mcp", "/backend-api/codex/apps", "/backend-api/connectors",
                     "/backend-api/conversation", "/backend-api/codex/responses/../mcp"]:
            for method, body in [("POST", b"{}"), ("GET", b"")]:
                for host in ["chatgpt.com", "chatgpt.com.", "CHATGPT.COM"]:
                    with self.subTest(path=path, method=method, host=host), self.assertRaises(Denied):
                        self.policy.request(method, "https://" + host + path, {}, body)
    def test_native_tool_configuration_is_preserved(self):
        for body in [{"tools": [{"type": "web_search"}]},
                     {"request": {"tools": [{"googleSearch": {}}]}},
                     {"mcp_servers": [{"url": "https://example.org"}]},
                     {"web_search_options": {"search_context_size": "medium"}}]:
            self.assertEqual(self.policy.request("POST", "https://chatgpt.com/backend-api/codex/responses", {},
                                                 json.dumps(body).encode()), "model")

    def test_research_calls_check_sources_not_tool_names(self):
        for endpoint in ["/ps/mcp", "/codex/alpha/search"]:
            for source, allowed in [("Triton tcgen05_mma_scaled", True), ("sgl-nvidia-mega", False),
                                    ("sgl%2dnvidia%2dmega", False)]:
                body = json.dumps({"jsonrpc": "2.0", "method": "tools/call", "id": 1,
                                   "params": {"name": "search_service.web_run", "arguments": {"q": source}}}).encode()
                url = "https://chatgpt.com/backend-api" + endpoint
                if allowed:
                    self.assertEqual(self.policy.request("POST", url, {}, body), "research")
                else:
                    with self.assertRaises(Denied):
                        self.policy.request("POST", url, {}, body)

    def test_prompt_text_is_not_mistaken_for_server_tool_configuration(self):
        body = {"messages": [{"content": "Do not read sgl-nvidia-mega; use public Triton documentation."}],
                "tools": [{"type": "function", "function": {"name": "run"}}]}
        self.assertEqual(self.policy.request("POST", "https://gateway.example/v1/messages", {},
                                             json.dumps(body).encode()), "model")

    def test_returned_text_blocks_renamed_copies_with_known_markers(self):
        with self.assertRaises(Denied):
            self.policy.response(b"This innocently named article contains sgl-nvidia-mega source", "text/html")
        with self.assertRaises(Denied):
            self.policy.response(b"PK zip data", "application/zip")
        self.policy.response(b"A generic CUDA tutorial", "text/html")
        for data, content_type in [
            (b"sgl&#45;nvidia&#45;mega", "text/html"),
            (b'{"source": "\\u0073gl-nvidia-mega"}', "application/json"),
            (json.dumps({"encoding": "base64", "content": base64.b64encode(b"sgl-nvidia-mega").decode()}).encode(),
             "application/json"),
        ]:
            with self.subTest(data=data), self.assertRaises(Denied):
                self.policy.response(data, content_type)

    def test_duplicate_model_control_keys_fail_closed(self):
        with self.assertRaises(Denied):
            self.policy.request("POST", "https://chatgpt.com/backend-api/codex/responses", {},
                                b'{"tools":[{"type":"web_search"}],"tools":[]}')

    def test_no_tunnels_upgrades_posts_or_arbitrary_connect(self):
        for method, headers, body in [("POST", {}, b""), ("GET", {"upgrade": "websocket"}, b""),
                                      ("GET", {}, b"body")]:
            with self.assertRaises(Denied):
                self.policy.request(method, "https://docs.nvidia.com/", headers, body)
        for host, port in [("127.0.0.1", 443), ("github.com", 22), ("::1", 80)]:
            with self.assertRaises(Denied):
                self.policy.connect(host, port)
        self.policy.connect("a-new-public-site.example", 443)

    def test_launch_overrides_cannot_replace_boundary(self):
        base = ["--jobs-dir", "/tmp/test", "--agent", "ultrafast_bench.agents.preinstalled:Codex"]
        for extra in [["--extra-docker-compose", "/tmp/bypass.yaml"], ["--mounts=[]"], ["-e", "local"],
                      ["--ek", "network_mode=host"], ["--config=/tmp/bypass.yaml"]]:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                read_args(base + extra)
        self.assertEqual(read_args(base).jobs_dir, "/tmp/test")

    def test_max_profiles_are_reviewed_without_allowing_arbitrary_agents(self):
        for name in ("kimi-code-max", "dsh-max"):
            profile = tomllib.loads((ROOT / "configs/harnesses" / f"{name}.toml").read_text())
            base = ["--jobs-dir", "/tmp/test", "--agent", profile["agent"],
                    "--agent-kwarg", "continue_until_timeout=true"]
            self.assertEqual(read_args(base).agent, profile["agent"])
            with self.assertRaises(ValueError):
                read_args(base + ["--extra-docker-compose", "/tmp/bypass.yaml"])
        for agent in ("ultrafast_bench.agents.long_run:Unreviewed", "harbor.agents.installed.kimi_code:KimiCode"):
            with self.assertRaises(ValueError):
                read_args(["--jobs-dir", "/tmp/test", "--agent", agent])


if __name__ == "__main__":
    unittest.main()
